"""Shared PS/Ring training step and offline test on synthetic data.
OpenAI Codex assisted with the shared interface and correctness check.
Main prompt: "修改train_ring_ps.py，将它改编成接口student3和student4的形式"
"""

import argparse
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


def load_synchronizer(method):
    if method == "ps":
        from parameter_server import synchronize_gradients
    else:
        from ring_allreduce import synchronize_gradients
    return synchronize_gradients


def train_step(model, optimizer, inputs, targets, rank, world_size, synchronize_gradients):
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(model(inputs), targets)
    loss.backward()
    seconds = synchronize_gradients(model, rank, world_size)
    optimizer.step()
    return loss.item(), seconds


def _worker(rank, world_size, url, sync, steps):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        # A tiny CNN and full-batch reference for testing both algorithms offline.
        model = nn.Sequential(
            nn.Conv2d(1, 4, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(4 * 3 * 3, 10),
        )
        reference = deepcopy(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        baseline = torch.optim.SGD(reference.parameters(), lr=0.05)
        local = slice(rank * 8, (rank + 1) * 8)

        dist.barrier()
        for step in range(1, steps + 1):
            x = torch.randn(8 * world_size, 1, 8, 8)
            y = torch.randint(10, (8 * world_size,))
            loss, seconds = train_step(model, optimizer, x[local], y[local], rank, world_size, sync)

            baseline.zero_grad()
            nn.functional.cross_entropy(reference(x), y).backward()
            baseline.step()
            for p, expected in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p.grad, expected.grad, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(p, expected, atol=1e-6, rtol=1e-5)

            timing = "n/a" if seconds is None else f"{seconds * 1000:.3f} ms"
            print(f"PASS rank={rank} step={step} local_loss={loss:.4f} communication={timing}")
    finally:
        dist.destroy_process_group()


def main(sync=None):
    parser = argparse.ArgumentParser(description="Check PS or Ring with a synthetic batch.")
    if sync is None:
        parser.add_argument("--method", choices=["ps", "ring"], required=True)
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if args.world_size < 1 or args.steps < 1:
        parser.error("--world_size and --steps must be positive.")
    if sync is None:
        try:
            sync = load_synchronizer(args.method)
        except ImportError as exc:
            parser.error(f"{exc}. Provide synchronize_gradients(model, rank, world_size).")

    with TemporaryDirectory() as tmp:
        url = (Path(tmp).resolve() / "gloo").as_uri()
        mp.spawn(_worker, args=(args.world_size, url, sync, args.steps), nprocs=args.world_size)


if __name__ == "__main__":
    main()
