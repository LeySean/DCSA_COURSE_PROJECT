# Acknowledgment of Generative AI Use

As required by the project rules, this file lists every part of the code
that was co-developed with generative AI. Each group member adds their own
section. The report itself was not written with AI, except for paraphrasing.

## Student 1: baseline and shared infrastructure

- **Tool**: Claude (Anthropic), model Claude Opus 5.5, used through Claude Code
  (desktop app), December 2026.
- **Scope**:
  - `common.py`: whole file (data loading, CNN, configuration,
    training/evaluation loop, result logging).
  - `train_single.py`: whole file.
  - `README.md`: setup, run and conventions sections.
  - `requirements.txt` and `.gitignore`.
- **How it was generated**: Claude read the assignment PDF and the existing
  repository (including the `synchronize_gradients(model, rank, world_size)`
  interface in `parameter_server.py`). It then proposed and wrote the shared
  module and the baseline so they fit that interface. It ran the baseline,
  checked that two runs with the same seed give identical results, and checked
  that `train_one_epoch` works with `parameter_server.py` on 2 Gloo processes.
- **How it was added**: the generated files were reviewed, run locally and
  committed on the `student1-baseline` branch. Design choices (global batch
  size, 1 thread per process, no BatchNorm, what epoch time includes) are
  explained in the docstring of `common.py`, and the student must be able to
  explain them.
- **Main prompts** (originally in Chinese, translated):
  1. "We are doing a course project. First read the PDF in the workspace folder, just read it, don't start yet."
  2. "I am responsible for the Student 1 part [screenshot of the task split]. Is this division of work right?"
  3. "Use MNIST as the dataset."
  4. "Before you start, look at our GitHub repository; I will create my own branch and push to it."

## Student 2: DDP and performance analysis

_To be filled in._

## Student 3: Parameter Server

_To be filled in._

## Student 4: Ring All-Reduce

_To be filled in._
