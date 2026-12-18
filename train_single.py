"""Single-process CPU baseline (Student 1).

Trains the shared MNIST CNN from common.py in one process and writes
results/single_ws1.json. This is the "1 process (baseline)" row of the
performance table.

    python train_single.py                 # 5 epochs, 1 thread
    python train_single.py --threads 4     # same, but 4 PyTorch threads

GenAI notice: co-developed with Claude (Anthropic, via Claude Code).
See GENAI.md for scope and prompts.
"""

import argparse

from common import (RunLogger, add_common_args, build_model, build_optimizer,
                    config_from_args, configure_threads, count_parameters,
                    evaluate, load_mnist, make_test_loader, make_train_loader,
                    set_seed, train_one_epoch)


def main():
    parser = argparse.ArgumentParser(description="Single-process CPU baseline on MNIST.")
    add_common_args(parser)
    parser.add_argument("--output", default=None,
                        help="result JSON path (default: results/single_ws1.json)")
    cfg = config_from_args(args := parser.parse_args())

    configure_threads(cfg.threads)
    set_seed(cfg.seed)

    train_set, test_set = load_mnist(download=True, train_subset=cfg.train_subset)
    train_loader = make_train_loader(train_set, cfg.batch_size, seed=cfg.seed)
    test_loader = make_test_loader(test_set, cfg.test_batch_size)

    model = build_model()
    optimizer = build_optimizer(model, cfg)
    print(f"Training on {len(train_set)} images, {count_parameters(model)} parameters, "
          f"batch {cfg.batch_size}, {cfg.threads} thread(s)", flush=True)

    logger = RunLogger("single", world_size=1, cfg=cfg, model=model)
    for epoch in range(1, cfg.epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer)
        test_loss, test_acc = evaluate(model, test_loader)
        logger.log_epoch(epoch, stats, test_loss, test_acc)
    logger.save(args.output)


if __name__ == "__main__":
    main()
