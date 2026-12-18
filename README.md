# DCSA · Distributed Deep Learning on Multi-Core CPU

Data-parallel training of a small CNN on **MNIST**, CPU only, with:

| Script | What it does | Status |
|---|---|---|
| `train_single.py` | Single-process baseline | done |
| `train_ddp.py` | PyTorch `DistributedDataParallel`, Gloo backend | to do |
| `train_ring_ps.py` | Manual Parameter Server (`parameter_server.py`) and Ring All-Reduce (`ring_allreduce.py`) | in progress |
| `common.py` | Shared data, model, config, training/eval loop and result logging | done |

## 1. Setup

Tested with Python 3.11, PyTorch 2.11 and torchvision 0.26 on Windows 11.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

MNIST (about 12 MB) is downloaded automatically into `data/` the first time
you run `train_single.py`. Multi-process scripts must call
`common.download_mnist()` in the main process before spawning workers.

## 2. Run

```bash
# Single-process baseline (5 epochs, 1 CPU thread) -> results/single_ws1.json
python train_single.py

# Quick smoke test on 5000 images, 1 epoch
python train_single.py --epochs 1 --train_subset 5000

# Distributed versions
python train_ddp.py --world_size 4
python train_ring_ps.py --method ps --world_size 4
python train_ring_ps.py --method ring --world_size 4
```

Every script accepts the same shared flags (defined in `common.py`):

| Flag | Default | Meaning |
|---|---|---|
| `--epochs` | 5 | training epochs |
| `--batch_size` | 128 | **global** batch size; each of N workers uses `batch_size / N` |
| `--lr` | 0.01 | SGD learning rate |
| `--momentum` | 0.9 | SGD momentum |
| `--seed` | 42 | random seed (data order and weight init) |
| `--threads` | 1 | PyTorch CPU threads **per process** |
| `--test_batch_size` | 1000 | evaluation batch size |
| `--train_subset` | 0 | use only the first N training images (0 = all 60 000) |

## 3. Shared conventions (read before writing a training script)

These keep the 1 / 2 / 4 process results comparable.

- **Model**: `common.build_model()`, a 2-conv + 2-FC CNN with 421 642 parameters
  and no BatchNorm, so gradients are the only state workers must share.
- **Same start weights**: call `set_seed(cfg.seed)` before `build_model()` in
  every process.
- **Global batch**: use `per_worker_batch(cfg.batch_size, world_size)` with a
  `DistributedSampler`. Call `sampler.set_epoch(epoch)` every epoch.
- **Threads**: call `configure_threads(cfg.threads)` at the start of every process.
- **Training loop**: `train_one_epoch(model, loader, optimizer, sync_grads=...)`.
  The manual methods pass
  `sync_grads=lambda m: synchronize_gradients(m, rank, world_size)`.
  DDP leaves it as `None`.
- **Epoch time** counts the training loop only (forward, backward, sync and
  step), not evaluation. **Communication time** is the time spent in `sync_grads`.
- **Results**: rank 0 writes one JSON file per run to `results/` with
  `RunLogger`. The schema is in the `RunLogger` docstring. In multi-process
  runs, average train loss and accuracy over ranks, and take the maximum
  epoch time and communication time over ranks before logging.

## 4. Results

| Configuration | Epoch time (s) | Final test accuracy | Speedup | Communication overhead |
|---|---|---|---|---|
| 1 process (baseline) | 25.1 | 98.62 % | 1.00× | – |
| 2 processes | | | | |
| 4 processes | | | | |

Baseline: `python train_single.py`, 5 epochs, 1 thread, mean epoch time over 5 epochs.

## 5. AI use

Parts of the code were co-developed with generative AI. Each such file says so
in its header, and [GENAI.md](GENAI.md) lists the tool, scope and main prompts.
