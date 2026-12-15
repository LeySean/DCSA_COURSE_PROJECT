
from time import perf_counter

import torch
import torch.distributed as dist


@torch.no_grad()
def synchronize_gradients(model, rank, world_size):
    """Average equal-batch gradients in place. Return blocking send/recv seconds."""
    if dist.is_initialized() and (rank, world_size) != (dist.get_rank(), dist.get_world_size()):
        raise ValueError("rank and world_size must match the Gloo group.")
    if world_size == 1 and rank == 0:
        return 0.0

    # Pack all layers into one message per worker.
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    if not grads or any(g is None for g in grads):
        raise RuntimeError("Run backward() for all trainable parameters first.")
    flat = torch.cat([g.flatten() for g in grads])

    if rank == 0:
        # The server's own gradients are already in flat.
        incoming = torch.empty_like(flat)
        seconds = 0.0
        for worker in range(1, world_size):
            start = perf_counter()
            dist.recv(incoming, src=worker)
            seconds += perf_counter() - start
            flat.add_(incoming)
        flat.div_(world_size)

        start = perf_counter()
        for worker in range(1, world_size):
            dist.send(flat, dst=worker)
        seconds += perf_counter() - start
    else:
        start = perf_counter()
        dist.send(flat, dst=0)
        dist.recv(flat, src=0)
        seconds = perf_counter() - start

    chunks = flat.split([g.numel() for g in grads])
    for grad, chunk in zip(grads, chunks):
        grad.copy_(chunk.view_as(grad))
    return seconds


if __name__ == "__main__":
    from train_ring_ps import main

    main(synchronize_gradients)
