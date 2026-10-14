# A1 Project — Multilingual Tokenization

## Project goal
I will run a reproducible experiment on how three tokenization approaches (character-level, small BPE, and large BPE) affect small Transformer language models for English, Turkish, and Mandarin Chinese. AI may help explain concepts, debug errors, and review my work. I will understand and verify my experimental choices, code, results, and conclusions myself.

## Submission instructions
Check Canvas for the required submission items and formats. The final report and AI-use log submitted for the course must be in English.

## Files in this folder
- `01_checklist.md`: the complete workflow broken into 72 tasks, each under one hour.
- `02_daily_log.md`: dated records of work, decisions, energy, and next steps.
- `03_ai_use_log.md`: a transparent record of AI use.
- `04_final_report_outline.md`: prompts and tables for the final report; I write the analysis and conclusions myself.
- `05_checkpoint_template.md`: a template for recording checkpoint predictions and preliminary evidence.

## Language for submission
The final assignment, report, checkpoint (if required), and AI-use log submitted for the course must be in **English**. These files are the English project-planning versions; Persian copies are retained separately for personal use.

## How to use the checklist
Choose just **one task** per session. A task is complete when its stated output is saved. If 60 minutes are up, note where you stopped and split the remaining work into a smaller task. No stage needs to be completed in one sitting.

## Start-of-session routine (2 minutes)
1. Add today's date to the daily log.
2. Rate energy/focus from 1 to 5.
3. Choose one unchecked task.
4. Set a 25-minute timer; if focus is good, do another round. Keep the session to 60 minutes or less.
5. Before stopping, write three lines: What did I do? What got stuck? What is the exact next step?
6. On each project workday, update the dated daily log and, if AI influenced the work, the AI-use log.

## If I get stuck
- Describe the problem in one sentence.
- Separate what I expected from what actually happened.
- Spend 10 minutes making the problem smaller. Then ask AI for an explanation or step-by-step guidance, not a completed assignment.
- Check any AI suggestion against my own code and data, and record relevant use in the AI log.

## Suggested repository layout
```text
A1-tokenization-project/
  README.md
  requirements.txt
  configs/
  src/
  scripts/
  outputs/       # reproducible tables and figures
  checkpoints/   # representative models only, when permitted and manageable
  report/
```





The course data is on `mltgpu` and `mltgpu-2` at `/srv/data/lt2326-h26/a1/`. Use `train/` to train tokenizers and models, `valid/` to monitor progress and make choices, and `test/` only for final evaluation. The assignment requires Python, PyTorch, execution on `mltgpu` or `mltgpu-2`, and GPU use for model training.

## Environment

All experiments were run on `mltgpu.flov.gu.se` using the server's system Python (no virtual environment), since all required packages were already installed.

| Component | Version |
|---|---|
| Python | 3.12.15 |
| PyTorch | 2.4.1+cu121 |
| CUDA (PyTorch build) | 12.1 |
| NVIDIA driver | 580.178.04 |
| GPU | NVIDIA GeForce GTX 1080 Ti (11 GB) |
| numpy | 1.26.4 |
| pandas | 2.2.2 |
| matplotlib | 3.9.2 |
| sentencepiece | 0.2.1 |
| tokenizers | 0.19.1 |
| tqdm | 4.66.5 |
Exact package versions are also listed in `requirements.txt`.

To check the environment:

    python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"