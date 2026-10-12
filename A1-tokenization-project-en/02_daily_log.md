# Daily Experiment Log

## First entry — 2026-10-09
- Work completed today: I created the folders, saved my first version, and uploaded the project to GitHub.

## 2026-10-10

- Read the assignment description and reviewed it with Claude (task 02, in progress).
- Reviewed my checklist; added three notes to tasks 04, 19 and 20.
- Worked through two core concepts: (1) tokens and the word/character/subword trade-off, (2) how BPE learns merges from frequency.
- Wrote my first prediction (see 05_checkpoint_template.md).
- Next step: concept 3 — what a language model does.



- Goal: prepare a manageable workflow, checklist, and tracking files.
- Work completed: reviewed the assignment; created and then reviewed the project guide, checklist, daily log, AI-use log, report outline, and checkpoint template with ChatGPT.
- Duration/focus: prepared across several short sessions; exact time was not recorded.
- What I learned: the assignment compares three tokenizers and three same-architecture models; comparisons across tokenizers should use a text-normalized measure such as BPC.
- Project decision: keep the Persian planning files for personal use and write the course report and submitted AI-use log in English.
- Related files: `README.md` and `01_checklist.md` through `05_checkpoint_template.md`.
- Suggested next task: Checklist task 01 — list the required submission items and report format in Canvas.

---

## 2026-10-12

### Task 03: Server and GPU check

Connected to `mltgpu.flov.gu.se` via SSH (port 62266).

Commands and results:

- `hostname` → `mltgpu.flov.gu.se`
- `python3 --version` → `Python 3.12.15`
- `python3 -c "import torch; ..."` →
  - torch: `2.4.1+cu121`
  - cuda available: `True`
  - cuda version (PyTorch build): `12.1`
  - gpu count: `4`
  - gpu name: `NVIDIA GeForce GTX 1080 Ti` (11 GB memory each)
- `nvidia-smi` → driver `580.178.04`, supports CUDA up to `13.0`. At the time of checking, GPU 0 was partly in use by other users (~1.9 GB); GPUs 1–3 were free.

Notes:

- PyTorch is available on the system Python with GPU support.
- The driver's CUDA version (13.0) is the maximum it supports; PyTorch's CUDA (12.1) is lower, so they are compatible.
- The server is shared: check `nvidia-smi` before each training run and choose a free GPU.
- GTX 1080 Ti does not support bf16; keep training in fp32.



## Daily entry template (copy once for each day you work on the project)

### YYYY-MM-DD — [short title]
- Energy/focus before work (1–5):
- Session duration:
- Checklist task:
- Small, visible goal:
- What did I do?
- Related files/commands/commits:
- Result or what I learned (in my own words):
- What was difficult or unclear?
- Hypothesis/decision changed today and why:
- Did I use AI? If yes, row number in the AI log:
- Exact next step (one small action):
- Energy/mood after work (1–5):
- Note to make tomorrow's start easier:

---

## Entries

(Add each project workday above using the local date in YYYY-MM-DD format. You do not need to invent activity for days when you did not work. If useful for tracking a habit, write only: “No project work today; next step is …”.)
