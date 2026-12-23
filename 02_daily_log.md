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

### Task 04: Data structure

Path: `/srv/data/lt2326-h26/a1/`

Structure: `train/`, `valid/`, `test/` (each with `en.txt`, `tr.txt`, `zh.txt`, one sentence per line), `tokenizer/` (`balanced.txt`, `imbalanced_10-1-1.txt`), `metadata.json`, `README.txt`.

Findings from README.txt and metadata.json (test statistics not opened):

- Source: Leipzig Corpora Collection, Wikipedia 2021, 100K sentences per language. **English is Simple English Wikipedia**; Turkish and Chinese are standard Wikipedia (possible confound).
- Preprocessing (already done): NFC normalization, whitespace collapsed, empty sentences removed, exact deduplication within each language, fixed-seed shuffle (seed 2326), balancing by Unicode code-point count.
- Split ratio ≈ 80/10/10 by characters.
- `tokenizer/balanced.txt` has exactly the same character counts per language as `train/` (en 2,946,215; tr 2,946,140; zh 2,946,177) → it appears to be the combined training data. To verify directly in task 27.
- `tokenizer/imbalanced_10-1-1.txt` is for the optional imbalance experiment only.

| Split | Lang | Sentences | Characters | Chars/sentence |
|---|---|---|---|---|
| train | en | 36,004 | 2,946,215 | ~82 |
| train | tr | 30,379 | 2,946,140 | ~97 |
| train | zh | 75,962 | 2,946,177 | ~39 |
| valid | en | 4,540 | 368,269 | ~81 |
| valid | tr | 3,735 | 368,383 | ~99 |
| valid | zh | 9,554 | 368,266 | ~39 |

Observation: equal characters, but Chinese has about twice as many sentences. "Tokens per sentence" will partly reflect sentence length, so "characters per token" is the fairer comparison across languages.


## 2026-10-13

### Task 06: Runtime environment

Decision: use the server's system Python 3.12.15 on `mltgpu` (no virtual environment).

Reason: all required packages are already installed with GPU support, and installing PyTorch with CUDA in a venv would take several GB in my home directory.

Limitation: the server's packages are managed by the admins and could change during the assignment. To reduce this risk, exact versions are recorded in `README.md` and `requirements.txt`. If an extra package is needed later, I can create a venv with `--system-site-packages`, which keeps the server's PyTorch.

Installed versions:

- torch 2.4.1+cu121
- numpy 1.26.4
- pandas 2.2.2
- matplotlib 3.9.2
- sentencepiece 0.2.1
- tokenizers 0.19.1
- tqdm 4.66.5

Output: `requirements.txt` added; Environment section added to `README.md`.

## 2026-10-14

### Repository setup on mltgpu

- Set up an SSH key on mltgpu and added it to GitHub (HTTPS password login is not supported by GitHub).
- Cloned the repo to `~/A1-tokenization-project-en` on mltgpu using the SSH URL.
- Flattened the repository: removed the extra nested `A1-tokenization-project-en/` folder so that `README.md` is at the repo root.
- Learned: Git does not track empty folders; files are identified by their path, so moving them shows as "renamed".
- Workflow from now on: edit and push on my computer, then `git pull` on mltgpu.

## 2026-11-08

### Task 07: Seeds and config

- Seed: 1360.
- `configs/base.json`: seed, data directory, output directory, languages (en, tr, zh), tokenizer training corpus (`tokenizer/balanced.txt`). Tested on mltgpu: loads without errors.
- `src/seed.py`: `set_seed()` fixes four random generators: Python `random`, numpy, PyTorch CPU, PyTorch GPU. Tested on mltgpu: same seed gives the same random numbers in two runs (CPU only; GPU will be checked during training).
- Where settings are recorded:
  1. `configs/` is versioned in Git, so every change is in the history.
  2. Each training run will save a copy of its exact config in its own folder in `outputs/` (to be implemented in `src/config.py` in task 41).
- Model and tokenizer settings are not in the config yet; they are decisions for tasks 11–13.

### Task 09: Main experimental question

- Wrote one measurable question (in 04_final_report_outline.md): what we change = tokenizer; what we measure = test BPC; on what = English, Turkish and Chinese separately.


### Task 10: Predictions

- Wrote three dated predictions in 05_checkpoint_template.md:
  1. Chinese will receive the smallest share of the shared BPE vocabulary (2026-10-10).
  2. Under large BPE, Turkish will have the most characters per token.
  3. The small-BPE model will get the lowest overall test BPC.
- Each prediction has a reason, what would support/contradict it, and a counter-argument.

## 2026-11-09

### Task 11: BPE vocabulary sizes (tentative)

- Counted distinct characters in train: en 679, tr 509, zh 9,216, all 9,443.
- Tentative sizes: small BPE 2,000, large BPE 10,000 (as suggested). Problem: if BPE must include every character, 10,000 leaves only ~557 merges. To revisit in task 24 (e.g. byte-level BPE).

### Task 12: Training-control policy

- Chose equal number of epochs. Limitation: the character model gets more updates. Mitigation: also compare at equal updates using validation curves.


### Task 13: Shared architecture (draft config)

- Added a `model` section to `configs/base.json`: 2 layers, hidden size 256, 4 heads, feed-forward 1024, dropout 0.1, context length 256. Tested on mltgpu: loads correctly.
- Chose context length 256 instead of 128: with 128, the character model sees only about one sentence (en ~82, tr ~97 characters per sentence); with 256, about 2.5–3 sentences. The same context length is used for all three models.
- Vocabulary size is not in the base config, because it is the only thing that differs between the models.
- Training hyperparameters (optimizer, learning rate, batch size, number of epochs) will be fixed in task 40.

## 2026-11-10

### Task 14: Planned report outputs

- Listed 7 tables and 1 figure with columns, data source and producing task in 04_final_report_outline.md.
- Added three missing outputs: data statistics, vocabulary allocation, error analysis.
- Learning curves will use number of updates on the x-axis (supports the equal-updates comparison from task 12).


### Task 15: Sanity check of training files

| Lang | Encoding | Newline | Lines (= metadata) | Empty | Min chars | Max chars | Chars (= metadata) |
|---|---|---|---:|---:|---:|---:|---:|
| en | UTF-8 OK | LF | 36,004 | 0 | 15 | 255 | 2,946,215 |
| tr | UTF-8 OK | LF | 30,379 | 0 | 15 | 255 | 2,946,140 |
| zh | UTF-8 OK | LF | 75,962 | 0 | 12 | 255 | 2,946,177 |

- All counts match metadata.json exactly. Metadata character counts exclude newlines (relevant for the BPC denominator).
- Maximum sentence length is 255 characters in all languages (probably a filter in the source data). With context length 256, even the longest sentence plus an end-of-sentence token fits in one context for the character model.

## 2026-11-10
### Task 16: Data policy

- Decided to use the full training data, no subsampling. First considered half the data, but a rough estimate (~550 updates per epoch for the character model) showed computation is not a problem.
- Policy written in 04_final_report_outline.md.

### Task 17: Data loader

- Added `src/data.py` with `load_sentences(data_dir, lang, split)`: builds the path from the config's `data_dir`, reads the file as UTF-8, splits on "\n", removes the final empty line.
- Tested on mltgpu for train and valid in all three languages: sentence counts match metadata.json exactly (en 36,004 / 4,540; tr 30,379 / 3,735; zh 75,962 / 9,554). Test was not read.

| Asked Claude to guide me in writing a data loader function that takes a language and a split. | To read data from one place only and avoid mistakes. | tested sentence counts on mltgpu. |

### Task 18: Leakage guard

- `load_sentences` now checks the split and language (`assert`), and blocks the test split unless `allow_test=True` is passed (only for final evaluation, task 53).
- Every read prints a log line: `[load] <split> <lang> <n> sentences from <path>`.
- Tested on mltgpu: (1) valid loads with a log line; (2) test is blocked with a clear error; (3) a typo in the split name is caught.
- The log lines will be used in task 27 to check that tokenizer and model training read only train.

## 2026-11-13

### Task 19: Train/validation statistics

- Added `scripts/data_stats.py` (uses `load_sentences`, so the test lock is active). Run: `python3 -m scripts.data_stats`.
- Output: `outputs/tables/data_stats.csv` (report table T1).

| Split | Lang | Sentences | Characters | Chars/sentence | Distinct chars |
|---|---|---:|---:|---:|---:|
| train | en | 36,004 | 2,946,215 | 81.8 | 678 |
| train | tr | 30,379 | 2,946,140 | 97.0 | 508 |
| train | zh | 75,962 | 2,946,177 | 38.8 | 9,215 |
| valid | en | 4,540 | 368,269 | 81.1 | 227 |
| valid | tr | 3,735 | 368,383 | 98.6 | 234 |
| valid | zh | 9,554 | 368,266 | 38.5 | 5,843 |

- Distinct characters are one lower than my earlier count (679/509/9,216): the earlier count included the newline character. The new numbers exclude it.
- Open question for task 23: how many validation characters never appear in train?


### Task 20: Text conventions

- Chose packing over one sentence per sequence (less padding). Asked whether seeing the previous sentence is a problem: no, because sentences are shuffled and EOS marks sentence boundaries.
- Spaces/punctuation count as characters; EOS after each sentence; padding excluded from loss. EOS in BPC: to decide in task 50.

## 2026-11-15

### Task 21: Character tokenizer design

- Decisions: train-only vocabulary; special tokens <pad>=0, <unk>=1, <eos>=2; characters sorted from ID 3; unseen characters → <unk>; BPC uses original text.
- Expected vocabulary ≈ 9,445, larger than small BPE.

### Task 22: Character tokenizer

- Added `src/char_tokenizer.py` (`CharTokenizer` with build/encode/decode/save/load) and `scripts/build_char_tokenizer.py`. Run: `python3 -m scripts.build_char_tokenizer`.
- Vocabulary saved to `outputs/tokenizers/char_vocab.json` on mltgpu.
- Results: vocabulary size 9,445 (= 9,442 characters + 3 special tokens, as expected); round-trip errors on all 142,345 training sentences: 0; unseen character (🦜) → <unk> (ID 1); reloaded vocabulary identical.
- Observation: the Chinese example uses traditional characters (沒, 親, 過, 國). Chinese Wikipedia mixes traditional and simplified forms, which may partly explain the large number of distinct Chinese characters (hypothesis, not tested). 


## 2026-11-21

### Task 23: Character tokenizer OOV rate on validation

- Added `scripts/char_oov.py`. Run: `python3 -m scripts.char_oov`. Output: `outputs/tables/char_oov_valid.csv`. Character counts use the original text.

| Lang | Valid chars | <unk> chars | <unk> rate | Distinct unseen chars |
|---|---:|---:|---:|---:|
| en | 368,269 | 49 | 0.013% | 36 |
| tr | 368,383 | 15 | 0.004% | 14 |
| zh | 368,266 | 258 | 0.070% | 211 |

- My prediction: Chinese highest, over 5%. Chinese was highest (correct), but the rate is about 100× lower than I guessed.
- Unseen characters in English and Turkish are mostly from other scripts (Kannada, Thai, Armenian, Greek, Korean), probably names. In Chinese they are rare Chinese characters (most common appears 8 times).
- Conclusion: <unk> makes the character model's job slightly easier, but the effect is negligible (≤ 0.07%).

## 2026-11-23

### Task 24: Trial byte-level BPE

- Added `scripts/try_bpe.py`: Hugging Face `ByteLevelBPETokenizer`, vocab 2,000, trained on the first 3,000 train sentences per language. Run: `python3 -m scripts.try_bpe`.
- My guess: common Chinese characters become one token, rare ones stay split. Supported.
- Example (train sentence 5): en 30 chars → 11 tokens; tr 85 → 35; zh 90 → 87.
- English: frequent words whole (" the", " was"), rarer words split (pop|ul|ation).
- Turkish: BPE found suffixes without knowing grammar (ödül|leri, futbolcu|ları, seç|mektedir).
- Chinese: frequent characters are one token; many characters remain byte fragments (shown as �); no multi-character merges.
- Data observation: the word "citation" appears inside a Chinese sentence (likely leftover Wikipedia markup).
- Caution: small sample only; full training in task 25.

## 2026-11-27

### Task 25: Small BPE tokenizer

- Added `scripts/train_bpe.py` (same script will be used for the large BPE). Run: `python3 -m scripts.train_bpe --vocab-size 2000 --name bpe_small`.
- Byte-level BPE (Hugging Face tokenizers 0.19.1), min_frequency 2, trained on train/{en,tr,zh}.txt through `load_sentences` (142,345 sentences; log shows only train files were read).
- Actual vocabulary: 2,000 = 256 bytes + 3 special tokens + 1,741 merges (I calculated 1,741 before running).
- Special tokens <pad>=0, <unk>=1, <eos>=2 (same IDs as the character tokenizer).
- Round-trip errors on all training sentences: 0.
- Saved on mltgpu: `outputs/tokenizers/bpe_small.json` and `bpe_small_settings.json`.

### Task 26: Large BPE tokenizer

- Same script and settings as the small BPE. Run: `python3 -m scripts.train_bpe --vocab-size 10000 --name bpe_large`.
- Actual vocabulary: 10,000 = 256 bytes + 3 special tokens + 9,741 merges (I calculated 9,741 before running). Special tokens 0/1/2. Round-trip errors on training sentences: 0.
- Saved on mltgpu: `outputs/tokenizers/bpe_large.json` and `bpe_large_settings.json`.
- All three tokenizers are ready: character 9,445; small BPE 2,000; large BPE 10,000. Note: the character vocabulary is larger than the small BPE vocabulary.

### Task 27: Leakage check

- Added `scripts/check_leakage.py`. Run: `python3 -m scripts.check_leakage`.
- Evidence that vocabularies were learned from train only:
  1. Code: every `load_sentences` call in `build_char_tokenizer.py` and `train_bpe.py` uses "train"; no data files are opened directly.
  2. Logs: tokenizer runs only print `[load] train ...` lines.
  3. Guard: `load_sentences` blocks test unless `allow_test=True` (task 18).
- "test" appears in `build_char_tokenizer.py` only in a printed label ("Unseen character test"), not as a data split.
- `tokenizer/balanced.txt` contains exactly the same 142,345 sentences as train/{en,tr,zh}.txt (order ignored). Open question from task 04 resolved.
- Tokenizer paths on mltgpu: `outputs/tokenizers/char_vocab.json`, `bpe_small.json`, `bpe_large.json` (+ `_settings.json` files).

## 2026-11-29

### Task 28: Tokenizer statistics on validation

- Added `scripts/tokenizer_stats.py`. Run: `python3 -m scripts.tokenizer_stats`. Output: `outputs/tables/tokenizer_stats.csv` (table copied to the checkpoint template).
- Prediction 2 (Turkish highest characters per token under large BPE): supported, but only barely (tr 3.223 vs en 3.210, zh 1.25). Before running I changed my guess to English; English and Turkish are practically tied.
- Surprise: Chinese with small BPE has more tokens than characters (0.897 characters per token), probably because rare Chinese characters are split into several byte tokens.
- Under large BPE, Chinese still needs ~2.6× as many tokens as English for the same number of characters (supports prediction 1, to be tested in task 56).

### Task 29: Tokenization examples

- Added `scripts/show_examples.py` (shows 4 short validation sentences per language with all three tokenizers). Run: `python3 -m scripts.show_examples`.
- Chosen for the checkpoint: en line 0, tr line 2, zh line 1 (copied into 05_checkpoint_template.md).
- Quick observations: large BPE keeps longer English words (championship) and whole Turkish word forms (uzaklıktadır), while small BPE splits Turkish into suffix-like pieces (uz|ak|lık|tadır). Large BPE learns two-character Chinese words (藝術, 作品, 控制); small BPE leaves several Chinese characters as byte fragments.
- Numbers are split by frequency, not by meaning (e.g. 1299 → 1 | 29 | 9 under large BPE, valid/en line 7).

## 2026-11-30
### Task 31: How a decoder-only LM predicts the next token

- Worked through the model as a five-station pipeline with guiding questions (position embedding, attention with causal mask, output layer, softmax, loss). Notes in 06_concept_notes.md.

## 2026-12-05

### Task 32: Embedding layer and shape test

- Added `src/model.py` with `Embeddings`: token embedding (`nn.Embedding(vocab_size, 256)`) + position embedding (`nn.Embedding(256, 256)`), added element-wise.
- Added `scripts/test_shapes.py`. Run: `python3 -m scripts.test_shapes`.
- Result: input (2, 5) → output (2, 5, 256) for all three vocabulary sizes (as I predicted); full context (2, 256) → (2, 256, 256). All tests passed.
- Learned: nn.Embedding is a row lookup; the two tables are weights, while their sum is recomputed for every input; broadcasting adds the same position rows to every chunk in the batch.

### Task 33: Causal self-attention and mask test

- Added `CausalSelfAttention` to `src/model.py`: `nn.MultiheadAttention` (4 heads, batch_first) with a triangular mask (`torch.triu(..., diagonal=1)`; True = hidden future positions).
- Added `scripts/test_causal_mask.py`. Run: `python3 -m scripts.test_causal_mask`.
- Test: two inputs that differ only in the last token. With the mask, outputs at positions 0–2 are identical and only position 3 differs (as I predicted). Control without the mask: all positions differ.
- Attention weights with the mask form a lower triangle (first row 100%, zeros above the diagonal). The last row is the same with and without the mask, because the last token sees all tokens anyway.
- Weights are from an untrained model, so the percentages have no meaning yet.

### Task 34: Full decoder block

- Added `FeedForward` (256 → 1024 → 256 with GELU and dropout) and `DecoderBlock` (LayerNorm → attention → dropout → residual; LayerNorm → feed-forward → residual) to `src/model.py`.
- Added `scripts/test_block.py`. Run: `python3 -m scripts.test_block`.
- Results with 2 stacked blocks: shape kept (2, 5, 256) and (2, 256, 256); dropout active only in train mode; causal mask still holds (positions 0–2 SAME, position 3 DIFFERENT).
- Reason the mask still holds: feed-forward and LayerNorm process each token alone; only attention mixes tokens.


## 2026-12-06

### Task 35: Output layer and logits

- Added `LanguageModel` to `src/model.py`: embeddings → 2 decoder blocks → final LayerNorm → `nn.Linear(hidden_size, vocab_size)`.
- Added `scripts/test_logits.py`. Run: `python3 -m scripts.test_logits`.
- Results: logits shape (2, 5, vocab_size) for all three models (9,445 / 2,000 / 10,000); softmax probabilities sum to 1.
- First mistake: I said 256 scores; corrected: 256 numbers go IN, vocab_size scores come OUT. Also: nn.Linear(in, out) — the order matters.
- The model is complete but untrained.

## 2026-12-13

### Task 36: Target shift and padding-free loss

- Added `src/loss.py`: `make_inputs_and_targets` (inputs = chunk[:, :-1], targets = chunk[:, 1:]) and `lm_loss` (cross-entropy with `ignore_index=0` for <pad>).
- Added `scripts/test_loss.py`. Run: `python3 -m scripts.test_loss`.
- Results: (1) shift correct; (2) untrained loss 7.538 vs. random guessing ln(2000) = 7.601; (3) loss with PAD targets = loss on real targets only (7.4739), so padding is excluded.
- To get 256 inputs, chunks of 257 tokens are cut from the packed text.
- I first answered that PAD should be penalized; corrected: PAD positions are ignored completely (a penalty would also train on them).


### Task 37: Weight tying

- Decision: tie the input embedding and the output layer (one shared V × 256 table), for all three models. Added `"tie_weights": true` to `configs/base.json` and a `tie_weights` option in `LanguageModel`.
- Reasons: small training data; many rare tokens (e.g. Chinese characters) get learning signal from both input and output; fewer parameters; smaller size differences between the three models. Research on LMs (Press & Wolf, 2017) reports that tying usually helps or does not hurt.
- Limitation: less flexibility, because one table must serve both reading and predicting.
- Parameter formula (shared weights counted once): total = V × 257 + 1,645,568 (V × 256 shared table + V output bias + identical non-vocabulary part). To verify with code in task 38.

### Task 38: Parameter counts

- Added `scripts/param_counts.py`. Run: `python3 -m scripts.param_counts`. Output: `outputs/tables/param_counts.csv`.
- Results: character 4,072,933; small BPE 2,159,568; large BPE 4,215,568. The formula from task 37 matched all three.
- Vocabulary-dependent share: character 59.6%, small BPE 23.8%, large BPE 61.0%.
- Interpretation note: the character model is ~1.9× the small-BPE model (because of ~9,200 Chinese characters), but the Transformer part is identical in all models; extra parameters are only in the token table.
- My estimate before running: first only the embedding (512,000); with the fixed part ≈ 2.2 million.

## 2026-12-14
### Task 39: GPU smoke test

- Added `src/batching.py` (`encode_and_pack`: encode, add EOS, pack, cut into 257-token chunks overlapping by one token, pad the last chunk) and `scripts/smoke_test.py` (small BPE, 1,000 train sentences per language, batch 16, AdamW lr 3e-4, 100 updates).
- Checked GPUs with `nvidia-smi` (all four free); ran with `CUDA_VISIBLE_DEVICES=2 python3 -m scripts.smoke_test`.
- Device: cuda, NVIDIA GeForce GTX 1080 Ti. 100 updates in 4.9 s; max GPU memory 0.37 GB.
- **Problem found:** first run started at loss 175 instead of ≈ ln(2000) = 7.6. Cause: after weight tying (task 37), the output layer used the embedding table, which nn.Embedding initializes with large values (std 1), so the untrained model was very confident and wrong. **Fix:** initialize token and position embeddings with std 0.02 (as in GPT models).
- After the fix: loss 7.650 at step 1 → about 6.0 at step 100. Small ups and downs come from random batches.
### Task 40: Locked training config

- Added a `training` section to `configs/base.json`: AdamW, learning rate 0.0003, batch size 32, 10 epochs, gradient clipping 1.0, model selection by lowest validation loss. Locked in commit `2c703f4`.
- Budget estimate (train ≈ 8× validation tokens, 256 new tokens per chunk, batch 32): character ~1,100 updates/epoch, small BPE ~740, large BPE ~530. From the smoke test, ~10 s per 100 updates → about 2 minutes per epoch for the character model.
- Overfitting is controlled by evaluating on validation after every epoch and keeping the best epoch (same rule for all models). Test is not used for this choice.

### Task 41: Training loop

- Added `src/tokenizer_io.py` (same interface for all three tokenizers) and `scripts/train.py`. Run: `CUDA_VISIBLE_DEVICES=<free GPU> python3 -m scripts.train --tokenizer {char,bpe_small,bpe_large}`.
- Each epoch: shuffle train chunks (seed + epoch number), batches of 32, loss → backward → gradient clipping → step; train loss logged every 100 updates; after the epoch: validation loss on all validation chunks (token-weighted average, padding excluded), a row in `metrics.csv`, a resumable checkpoint (epoch, updates, model, optimizer, best valid loss), and `best_model.pt` if validation loss improved. The exact config is saved as `config.json` in the run folder.
- Output folder: `outputs/runs/<tokenizer>/` (log.txt, metrics.csv, config.json, checkpoint.pt, best_model.pt).
- Test run (small BPE, 2,000 sentences per language): epoch 1 → valid loss 6.505; resumed for epoch 2 → valid loss 6.232, updates continued from 31 to 62.
- Fixes during testing: `torch.load(..., weights_only=True)` (removes a FutureWarning); per-epoch shuffle seed, so a resumed run uses the same order as an uninterrupted run.

## 2026-12-19

### Tasks 42–45: Training the three models

- Trained all three models at the same time on three identical GPUs (GTX 1080 Ti, GPUs 1–3) with `nohup` (training continues if SSH disconnects). The GPU only changes speed, not results.
  - `CUDA_VISIBLE_DEVICES=<gpu> nohup python3 -m scripts.train --tokenizer <name> > outputs/nohup_<name>.txt 2>&1 &`
- All three: 10 epochs, locked config (commit 2c703f4).
- Character: 10,970 updates (~1,097/epoch; my estimate was ~1,093), final valid loss 2.493, ~68 s/epoch.
- Small BPE: 7,420 updates (~742/epoch), final valid loss 3.734.
- Large BPE: 5,260 updates (~526/epoch), final valid loss 5.011.
- Validation loss improved in every epoch for all three models, so the best model is epoch 10 in all cases.
- Loss per token is not comparable across tokenizers (larger tokens are harder to predict per token, but there are fewer of them); BPC is needed.

### Task 46: Learning curves

- Added `scripts/plot_curves.py` → `outputs/figures/learning_curves.png` (one panel per model, x = number of updates).
- Observations: (1) all curves still decreasing at the end, especially large BPE → models are probably undertrained; equal epochs give large BPE the fewest updates (limitation from task 12). (2) Validation loss is below training loss for character and small BPE, because training loss is an average over the whole epoch (including early, worse steps) and dropout is on during training. (3) In large BPE, training loss falls below validation loss after ~4,200 updates: possibly an early sign of overfitting in the model with the most parameters (uncertain).
### Task 47: Checkpoint completed

- Filled in the Details section (commit 928fe29; no test data read; no BPC yet) and updated the evidence status table. Fixed duplicated headings and numbering.
- All eight checkpoint items are complete.


## 2026-12-24

### Task 50: BPC definition

- Worked out the formula with a small example ("the cat"): total loss / characters, then nats → bits (÷ ln 2). Lower is better.
- Decision: EOS targets excluded from the numerator (not a character of the original text; consistent with task 28 and the metadata character counts). Padding never included. Overall BPC = total bits / total characters.
- Definition written in 04_final_report_outline.md.

### Task 51: BPC on validation

- Added `scripts/evaluate_bpc.py` (loads `best_model.pt` of each run; per-language and overall BPC; EOS and PAD targets excluded; test only with `--split test --allow-test`). Run: `CUDA_VISIBLE_DEVICES=<gpu> python3 -m scripts.evaluate_bpc --split valid`. Output: `outputs/tables/bpc_valid.csv`.
- Checks: (1) denominator equals metadata.json character counts (assert); (2) scored tokens = tokenizer token count from task 28 minus 1 (the first token of each language stream has no context), so EOS targets were excluded correctly; (3) character-model overall BPC 3.648, close to my estimate from the training loss (2.49 / ln 2 ≈ 3.6).

| Model | English | Turkish | Chinese | Overall |
|---|---:|---:|---:|---:|
| character | 2.250 | 2.281 | 6.413 | 3.648 |
| small BPE | 2.120 | 2.168 | 6.820 | 3.703 |
| large BPE | 2.052 | 2.122 | 6.438 | 3.537 |

- Preliminary (validation only): small BPE is better than character for English and Turkish but worse for Chinese → the direction of the tokenizer effect differs between languages. Consistent with the checkpoint observation, but not a proven cause.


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
