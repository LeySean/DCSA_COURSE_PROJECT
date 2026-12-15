"""CPU training with PyTorch DDP. Starter code by OpenAI Codex."""

import argparse


def train_ddp(world_size):
    # TODO: Launch workers with torch.multiprocessing.spawn and initialize Gloo.
    # TODO: Use DistributedSampler and wrap the CNN with DistributedDataParallel.
    print(f"DDP setup only | world_size={world_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world_size", type=int, default=2)
    train_ddp(parser.parse_args().world_size)
