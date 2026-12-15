# DCSA · Distributed Deep Learning on Multi-Core CPU

The three starter scripts only display their configuration. Training and gradient synchronization are still to be implemented.

## Run the entry points

Use Python 3 with PyTorch installed.

```bash
python train_single.py
python train_ddp.py --world_size 4
python train_ring_ps.py --method ps --world_size 4
python train_ring_ps.py --method ring --world_size 4
```

## Remaining deliverables

- Compare 1, 2 and 4 processes using epoch time, final accuracy, speedup and communication overhead.
- Plot loss and accuracy against epochs.
- Submit all source files, this README with final run instructions and a 2–3 page report.

## AI use

OpenAI Codex generated the initial script skeletons and README. The request was to create the required project files with minimal starter code. No report text was generated.
