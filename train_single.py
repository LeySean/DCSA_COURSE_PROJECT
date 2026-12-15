"""Single-process CPU baseline. Starter code by OpenAI Codex."""

import torch


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")
    # TODO: Load MNIST or CIFAR-10 and create the CNN.
    # TODO: Train and record epoch time, loss and accuracy.
    print(f"Baseline setup only | device={device}")


if __name__ == "__main__":
    main()
