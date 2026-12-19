# A1 Tokenization Experiment Checkpoint Template

> The checkpoint should document expectations and preliminary observations before final analysis. Record the actual preparation/update date and include only results that were available at that stage.

## Details
- Actual preparation/update date: 2026-12-19
- Submission status and any instructor guidance: prepared after the official checkpoint date (2026-09-30); submitted late together with the course's revised schedule. No instructor feedback received.
- Code version / commit: `928fe29` (training config locked in `2c703f4`)
- Data or experiments actually run by this date: three tokenizers trained on train only (character 9,445; small BPE 2,000; large BPE 10,000; leakage check passed); tokenizer statistics and examples on validation; three language models trained for 10 epochs each with identical architecture and config. **No test data has been read.** No BPC evaluation yet.

## Current choices

| Tokenizer | Chosen vocabulary size | Reason for choice | Status |
|---|---:|---|---|
| character | 9,445 (9,442 train characters + 3 special) | One token per character seen in train | Built (task 22) |
| small BPE | 2,000 (256 bytes + 3 special + 1,741 merges) | Suggested by the assignment; byte-level BPE leaves almost all slots for merges | Built (task 25) |
| large BPE | 10,000 (256 bytes + 3 special + 9,741 merges) | Suggested by the assignment; about 5.6× more merges than small BPE | Built (task 26) |

Note (2026-11-27): The vocabulary-size problem from task 11 (9,442 distinct characters) was solved with byte-level BPE, which starts from 256 bytes instead of all characters.

## Predictions before final results
1. Expectation (2026-10-10): In the shared BPE vocabulary, Chinese will receive a smaller share of tokens than English and Turkish.
   - Reason: Chinese has a very large number of distinct characters, so each character pair occurs less often, and BPE merges the most frequent pairs first. English should benefit most, because frequent words like "the" have few forms and repeat often.
   - What result would support or contradict it? Supported if the vocabulary-allocation analysis assigns fewer tokens to Chinese than to English and Turkish, in both BPE sizes. Contradicted if Chinese gets a similar or larger share.
   - Note: Vocabulary share and sequence length may not point in the same direction. Chinese sentences contain fewer characters, so they might still be short in tokens.
   
2. Expectation (2026-11-08): With the large BPE tokenizer, Turkish will have the highest average number of characters per token.
   - Reason: Turkish words are long because suffixes attach to the stem (similar to compounding in Swedish), so there is room for long tokens.
   - What result would support or contradict it? Supported if Turkish has the highest "Unicode characters per token" on validation under large BPE (task 28). Contradicted if English or Chinese is higher.
   - Note: Turkish words have many different forms, so each full form is rare. BPE may learn suffixes like "ler" instead of whole words, which would make Turkish tokens shorter.

3. Expectation (2026-11-08): The small-BPE model will get the lowest (best) test BPC overall.
   - Reason: With a smaller vocabulary, the model chooses among fewer possible tokens at each step (e.g. 2,000 instead of 10,000), so each prediction is easier.
   - What result would support or contradict it? Supported if the small-BPE model has the lowest overall test BPC (task 54). Contradicted if the character or large-BPE model is lower.
   -  Note: A smaller vocabulary also means shorter tokens, so the model must make more predictions per sentence. I expect the easier individual steps to matter more than the larger number of steps.

## Preliminary model parameter counts
| Model | Total parameters | Input embedding | Output vocabulary layer | Tied weights? | Exact or estimated? |
|---|---:|---:|---:|---|---|
| character | 4,072,933 | 2,417,920 | shared weights + 9,445 bias | Yes | Exact (counted in code) |
| small BPE | 2,159,568 | 512,000 | shared weights + 2,000 bias | Yes | Exact (counted in code) |
| large BPE | 4,215,568 | 2,560,000 | shared weights + 10,000 bias | Yes | Exact (counted in code) |

Total = V × 257 + 1,645,568. The non-vocabulary part (position table, 2 Transformer blocks, final LayerNorm: 1,645,568) is identical in all three models. Shared weights are counted once. Source: `outputs/tables/param_counts.csv`.


## Tokenization examples
Validation sentences, chosen from short candidates (30–60 characters) shown by `python3 -m scripts.show_examples`. Tokens are separated by " | "; a leading space belongs to the token. "�" is a byte fragment of a Chinese character that was not merged.

### English
- Sentence (valid/en.txt line 0): She played in two matches at this championship.
- character (47 tokens): one token per character
- small BPE (18 tokens): `She | play | ed | in | two | m | at | c | he | s | at | this | ch | amp | ions | h | ip | .`
- large BPE (11 tokens): `She | played | in | two | mat | ches | at | this | ch | ampionship | .`

### Turkish
- Sentence (valid/tr.txt line 2): Kayseri iline 54 km, Bünyan ilçesine 19 km uzaklıktadır.
- character (56 tokens): one token per character
- small BPE (25 tokens): `K | ay | s | eri | il | ine | 5 | 4 | km | , | B | ün | y | an | il | ç | es | ine | 19 | km | uz | ak | lık | tadır | .`
- large BPE (16 tokens): `K | ays | eri | iline | 5 | 4 | km | , | B | ün | yan | ilçesine | 19 | km | uzaklıktadır | .`

### Chinese
- Sentence (valid/zh.txt line 1): 藝術家會在作品中控制灰分的百分比，若降低灰的比例，控制的程度更高 Ford & Impey, 46-50 。
- character (54 tokens): one token per character
- small BPE (50 tokens): `� | � | 術 | 家 | 會 | 在 | 作 | 品 | 中 | 控 | 制 | � | � | 分 | 的 | 百 | 分 | 比 | ， | � | � | 降 | 低 | � | � | 的 | 比 | 例 | ， | 控 | 制 | 的 | 程 | 度 | 更 | 高 | F | ord | & | I | m | p | ey | , | 4 | 6 | - | 50 | 。`
- large BPE (36 tokens): `藝術 | 家 | 會在 | 作品 | 中 | 控制 | 灰 | 分 | 的 | 百 | 分 | 比 | ， | 若 | 降低 | 灰 | 的 | 比例 | ， | 控制 | 的 | 程度 | 更 | 高 | F | ord | & | I | mp | ey | , | 4 | 6 | - | 50 | 。`

## Preliminary tokenizer statistics
| Language | Method | Vocabulary size | Total tokens | Mean tokens/sentence | Unicode characters/token |
|---|---|---:|---:|---:|---:|
| English | character | 9,445 | 368,269 | 81.12 | 1.000 |
| English | small BPE | 2,000 | 163,815 | 36.08 | 2.248 |
| English | large BPE | 10,000 | 114,717 | 25.27 | 3.210 |
| Turkish | character | 9,445 | 368,383 | 98.63 | 1.000 |
| Turkish | small BPE | 2,000 | 168,838 | 45.20 | 2.182 |
| Turkish | large BPE | 10,000 | 114,292 | 30.60 | 3.223 |
| Chinese | character | 9,445 | 368,266 | 38.55 | 1.000 |
| Chinese | small BPE | 2,000 | 410,358 | 42.95 | 0.897 |
| Chinese | large BPE | 10,000 | 294,663 | 30.84 | 1.250 |

Validation set. Characters counted in the original text (spaces included); no EOS added. Source: `outputs/tables/tokenizer_stats.csv`.



## Preliminary curve
- Curve type (training/validation loss): training loss (epoch average) and validation loss vs. number of updates, one panel per model
- Figure file path: `outputs/figures/learning_curves.png`
- Run settings and number of updates at this point: locked config (commit 2c703f4), 10 epochs each; character 10,970 updates, small BPE 7,420, large BPE 5,260. All validation losses still decreasing at epoch 10.


## An interesting observation so far
- Direct observation: with small BPE, Chinese needs more tokens (410,358) than with the character tokenizer (368,266); characters per token is 0.897, below 1.
- Why it interests me: BPE is supposed to make sequences shorter, but for Chinese the small BPE makes them longer.
- Preliminary interpretation (uncertain): byte-level BPE splits rare Chinese characters into 2–3 byte tokens; with only 1,741 merges, many Chinese characters are not merged back into one token.

## Question for the final experiments
- Question: Small BPE makes Chinese sequences longer than the character tokenizer (0.897 characters per token). Does this make the small-BPE model worse than the character model on Chinese BPC?
- What result would help answer it? Chinese test BPC of the character vs. small-BPE models (task 53), together with the vocabulary allocation for Chinese (task 56).

## Changes after this checkpoint
| Date | Change in hypothesis/method | Why did it change? | Evidence/help that influenced it |
|---|---|---|---|
| | | | |

## Required evidence for the checkpoint

| Template section | Produced by task(s) | Status |
|---|---|---|
| Current choices (vocabulary sizes) | 11, 25, 26 | Done |
| Predictions | 10 | Done (3 predictions) |
| Parameter counts | 37, 38 | Done |
| Tokenization examples | 29 | Done |
| Tokenizer statistics | 28 | Done |
| Preliminary curve | 46 | Done |
| Interesting observation | 28, 30 | Done (Chinese small BPE) |
| Question for final experiments | 30 | Done |

