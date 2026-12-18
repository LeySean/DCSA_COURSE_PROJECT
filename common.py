"""Shared building blocks for every training script (Student 1).

All scripts (train_single.py, train_ddp.py, train_ring_ps.py) import from here so
that they use the same data, model, hyper-parameters, timing rules and result
format. That is what makes the 1 / 2 / 4 process comparison fair.

Conventions shared by the whole group
-------------------------------------
* Batch size: ``--batch_size`` is the GLOBAL batch size. With N workers each
  worker uses ``batch_size // N`` samples per step (see ``per_worker_batch``).
  After gradient averaging every update then matches the single-process update,
  so loss/accuracy curves are directly comparable (strong scaling).
* Threads: ``--threads`` is the number of PyTorch threads PER PROCESS
  (default 1). With the default, N processes use N cores, which isolates the
  effect of data parallelism from PyTorch's own intra-op multithreading.
* Seeds: call ``set_seed`` BEFORE ``build_model`` in every process, so every
  rank starts from identical weights (needed by the manual PS / Ring code).
* Epoch time: wall-clock time of the training loop only (forward, backward,
  gradient synchronization, optimizer step). Evaluation is NOT included.
* Communication time: total time spent inside the gradient-sync callback
  passed to ``train_one_epoch`` (0 for the single-process baseline).
* Results: one JSON file per run in ``results/`` written by ``RunLogger``
  (schema documented in ``RunLogger``), used later for plots and the table.

GenAI notice: this file was co-developed with Claude (Anthropic, via Claude
Code). See GENAI.md for scope and prompts.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler, TensorDataset

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Standard MNIST normalisation constants (mean / std of the training pixels).
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


# --------------------------------------------------------------------------
# Training configuration
# --------------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 128          # global batch size (split across workers)
    lr: float = 0.01
    momentum: float = 0.9
    seed: int = 42
    threads: int = 1               # PyTorch threads per process
    test_batch_size: int = 1000
    train_subset: int = 0          # 0 = full 60k training set; >0 for quick tests


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the shared hyper-parameter flags to a script's argument parser."""
    d = TrainConfig()
    g = parser.add_argument_group("shared training configuration (common.py)")
    g.add_argument("--epochs", type=int, default=d.epochs)
    g.add_argument("--batch_size", type=int, default=d.batch_size,
                   help="global batch size, split evenly across workers")
    g.add_argument("--lr", type=float, default=d.lr)
    g.add_argument("--momentum", type=float, default=d.momentum)
    g.add_argument("--seed", type=int, default=d.seed)
    g.add_argument("--threads", type=int, default=d.threads,
                   help="PyTorch intra-op threads per process")
    g.add_argument("--test_batch_size", type=int, default=d.test_batch_size)
    g.add_argument("--train_subset", type=int, default=d.train_subset,
                   help="use only the first N training images (0 = all)")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    cfg = TrainConfig(**{k: getattr(args, k) for k in asdict(TrainConfig())})
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.threads < 1:
        raise ValueError("--epochs, --batch_size and --threads must be positive")
    return cfg


def per_worker_batch(global_batch: int, world_size: int) -> int:
    """Batch size each worker uses so that the global batch stays the same."""
    if global_batch % world_size != 0:
        raise ValueError(
            f"batch_size={global_batch} is not divisible by world_size={world_size}")
    return global_batch // world_size


# --------------------------------------------------------------------------
# Reproducibility and CPU setup
# --------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def configure_threads(threads: int) -> None:
    """Pin the number of PyTorch CPU threads for this process."""
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # can only be set once per process; ignore if already set


def get_device() -> torch.device:
    return torch.device("cpu")  # the project is CPU-only


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def download_mnist(data_dir: Path = DATA_DIR) -> None:
    """Download MNIST once. Call this in the main process BEFORE spawning
    workers, so several processes never download into the same folder."""
    from torchvision import datasets
    datasets.MNIST(data_dir, train=True, download=True)
    datasets.MNIST(data_dir, train=False, download=True)


def _to_tensor_dataset(raw) -> TensorDataset:
    # Pre-process the whole split once: uint8 [N,28,28] -> normalised float
    # [N,1,28,28]. Keeping everything in memory removes per-sample PIL
    # transforms, so data loading does not distort the timing measurements.
    x = raw.data.float().div_(255.0).sub_(MNIST_MEAN).div_(MNIST_STD).unsqueeze(1)
    return TensorDataset(x, raw.targets.clone())


def load_mnist(data_dir: Path = DATA_DIR, download: bool = True,
               train_subset: int = 0) -> tuple[TensorDataset, TensorDataset]:
    """Return (train_set, test_set) as pre-processed in-memory TensorDatasets."""
    from torchvision import datasets
    train_raw = datasets.MNIST(data_dir, train=True, download=download)
    test_raw = datasets.MNIST(data_dir, train=False, download=download)
    train_set, test_set = _to_tensor_dataset(train_raw), _to_tensor_dataset(test_raw)
    if train_subset > 0:
        train_set = TensorDataset(*(t[:train_subset] for t in train_set.tensors))
    return train_set, test_set


def make_train_loader(dataset, batch_size: int, seed: int,
                      sampler: Optional[Sampler] = None) -> DataLoader:
    """Training loader. Pass a DistributedSampler for multi-process training
    (then call ``sampler.set_epoch(epoch)`` at the start of every epoch)."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=sampler is None, sampler=sampler,
                      generator=generator if sampler is None else None,
                      num_workers=0, drop_last=False)


def make_test_loader(dataset, batch_size: int = 1000) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class MnistCNN(nn.Module):
    """Small CNN: 2 conv blocks + 2 fully connected layers (~421k parameters).

    No BatchNorm on purpose: BatchNorm keeps running statistics (buffers) that
    the manual PS / Ring code would also have to synchronise; without it, the
    gradients are the only state that has to be shared between workers.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 32 x 14 x 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 64 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model() -> nn.Module:
    return MnistCNN()


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------
SyncFn = Callable[[nn.Module], Optional[float]]


def train_one_epoch(model: nn.Module, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    sync_grads: Optional[SyncFn] = None) -> dict:
    """Train for one epoch on this process's data.

    ``sync_grads(model)`` is called after ``backward()`` and before
    ``optimizer.step()``; this is where the manual Parameter Server / Ring
    All-Reduce plugs in, e.g.
    ``sync_grads=lambda m: synchronize_gradients(m, rank, world_size)``.
    If it returns a number, that is taken as the communication time in
    seconds; if it returns None, the wall time of the call is used instead.
    For DDP leave it as None (DDP synchronises inside ``backward()``).

    Returns local (this process only) statistics:
    {"loss", "accuracy", "samples", "epoch_time", "comm_time"}.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, seen, comm_time = 0.0, 0, 0, 0.0

    start = perf_counter()
    for inputs, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()

        if sync_grads is not None:
            t0 = perf_counter()
            reported = sync_grads(model)
            comm_time += reported if reported is not None else perf_counter() - t0

        optimizer.step()

        n = targets.size(0)
        loss_sum += loss.item() * n
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        seen += n
    epoch_time = perf_counter() - start

    return {
        "loss": loss_sum / max(seen, 1),
        "accuracy": correct / max(seen, 1),
        "samples": seen,
        "epoch_time": epoch_time,
        "comm_time": comm_time,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """Return (average loss, accuracy) of ``model`` on ``loader``."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum, correct, seen = 0.0, 0, 0
    for inputs, targets in loader:
        outputs = model(inputs)
        loss_sum += criterion(outputs, targets).item()
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        seen += targets.size(0)
    return loss_sum / seen, correct / seen


# --------------------------------------------------------------------------
# Result logging (one JSON file per run)
# --------------------------------------------------------------------------
class RunLogger:
    """Collect per-epoch metrics and write them to ``results/<name>.json``.

    JSON schema (identical for every method):
    {
      "method": "single" | "ddp" | "ps" | "ring",
      "world_size": int,
      "config": {TrainConfig fields},
      "environment": {"torch": str, "python": str, "platform": str},
      "num_parameters": int,
      "epochs": [
        {"epoch": int, "train_loss": float, "train_accuracy": float,
         "test_loss": float, "test_accuracy": float,
         "epoch_time": float, "comm_time": float},
        ...
      ],
      "total_train_time": float,     # sum of epoch_time
      "total_comm_time": float,      # sum of comm_time
      "final_test_accuracy": float
    }
    In multi-process runs only rank 0 should log/save. Its train_loss /
    train_accuracy should be averaged over all ranks first, and epoch_time /
    comm_time should be the maximum over ranks (the slowest worker decides).
    """

    def __init__(self, method: str, world_size: int, cfg: TrainConfig,
                 model: Optional[nn.Module] = None):
        self.record = {
            "method": method,
            "world_size": world_size,
            "config": asdict(cfg),
            "environment": {
                "torch": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            "num_parameters": count_parameters(model) if model is not None else None,
            "epochs": [],
        }

    def log_epoch(self, epoch: int, train_stats: dict,
                  test_loss: float, test_accuracy: float, verbose: bool = True) -> None:
        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_accuracy": train_stats["accuracy"],
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "epoch_time": train_stats["epoch_time"],
            "comm_time": train_stats.get("comm_time", 0.0),
        }
        self.record["epochs"].append(row)
        if verbose:
            r = self.record
            print(f"[{r['method']} ws={r['world_size']}] epoch {epoch}/{r['config']['epochs']} | "
                  f"train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f} | "
                  f"test loss {row['test_loss']:.4f} acc {row['test_accuracy']:.4f} | "
                  f"time {row['epoch_time']:.2f}s comm {row['comm_time']:.2f}s", flush=True)

    def save(self, path: Optional[Path] = None) -> Path:
        epochs = self.record["epochs"]
        self.record["total_train_time"] = sum(e["epoch_time"] for e in epochs)
        self.record["total_comm_time"] = sum(e["comm_time"] for e in epochs)
        self.record["final_test_accuracy"] = epochs[-1]["test_accuracy"] if epochs else None
        if path is None:
            path = RESULTS_DIR / f"{self.record['method']}_ws{self.record['world_size']}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.record, indent=2), encoding="utf-8")
        print(f"Saved results to {path}", flush=True)
        return path


def load_result(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
