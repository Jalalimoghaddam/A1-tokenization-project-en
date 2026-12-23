# Final Report Outline — A1 Tokenization

> This is a writing guide. Complete the analytical sections with your actual results and your own explanations. Do not enter numbers until they come from your experiment. The submitted report must be in English.

## Title and abstract
- Experimental question:
- Three tokenization conditions and languages:
- Most important actual result:

## 1. Introduction and questions
**Main experimental question:** How does the choice of tokenizer (character-level, small BPE, large BPE) affect the bits per character (BPC) of a small Transformer language model on held-out test data, and does this effect differ between English, Turkish and Chinese?

- Why might the number/type of tokens matter?
- Research question and predictions recorded before running experiments:
- The checkpoint template is in `05_checkpoint_template.md`; refer in the final analysis to the version that records your preliminary observations.

## 2. Data and methods
### BPE tokenizers (tasks 24-26)

- Byte-level BPE (Hugging Face tokenizers 0.19.1): starts from 256 byte units instead of all 9,442 training characters, so almost all vocabulary slots are available for merges (small BPE: 1,741 merges). No character becomes <unk>.
- Both BPE tokenizers use the same script, data and settings (min_frequency 2); only the vocabulary size differs.

### Data
### Data policy 

- **No subsampling.** All models and tokenizers use the full training data (about 2.95M characters per language, ~8.8M in total). A rough estimate gives about 550 updates per epoch for the character model, which is cheap on a GTX 1080 Ti.
- **Language shares** are kept exactly as provided: the three languages are balanced by Unicode character count (not by sentences).
- **Tokenizers:** the character vocabulary is built from `train/{en,tr,zh}.txt`; both BPE tokenizers are trained on `tokenizer/balanced.txt` (same character counts as `train/`; to be verified line by line in task 27).
- **Language models:** all three models are trained on the same combined English, Turkish and Chinese training text.
- **Validation** is used only for monitoring and decisions; **test** is used only for final evaluation after the models are locked.
- **Fallback:** if subsampling ever becomes necessary, the same fixed-seed subset (same fraction of characters per language) will be used for all tokenizers and models, and documented here.

- Leakage check (task 27): all tokenizer scripts read only the train split (code, logs and the loader guard); `balanced.txt` was verified to contain exactly the training sentences.

### Character tokenizer design (task 21)

- Vocabulary is built from the training files only (`train/{en,tr,zh}.txt`, read with `load_sentences`).
- Special tokens: `<pad>` = 0, `<unk>` = 1, `<eos>` = 2. Characters get IDs from 3, in sorted (Unicode) order, so IDs are the same in every run.
- Characters not seen in train are encoded as `<unk>`. Decoding cannot restore them, so character counts for BPC always use the original text, not decoded text.
- `encode`: text → list of IDs; `decode`: list of IDs → text.
- Expected vocabulary size: ~9,442 characters + 3 special tokens ≈ 9,445 — much larger than the small BPE vocabulary (2,000), because of Chinese.
- The vocabulary is saved to a file so that the same mapping is used for training and evaluation.

- Source and splits:
- Amount used and any subsampling:
- How validation/test leakage was prevented:

### Text conventions (task 20)

- Spaces and punctuation count as characters (as in metadata.json); newline characters do not.
- An end-of-sentence token (EOS) is added after every sentence.
- **Packing:** sentences (with EOS) are concatenated and cut into chunks of 256 tokens, instead of one padded sentence per sequence. Reason: sentences are much shorter than 256 (e.g. Chinese ~39 characters), so one sentence per sequence would waste most of each sequence on padding.
- Sentences in the data are already shuffled, so the previous sentence in a chunk is usually unrelated; EOS marks where a new sentence starts. Some sentences are split across two chunks; this affects all models equally.
- Padding (only possible in the last chunk) is excluded from the loss.
- Whether EOS is included in the BPC numerator will be decided in task 50.


### Training-control policy

- Rule: all three models are trained for the **same number of epochs** (complete passes over the same training text). The exact number will be fixed in task 40.
- Why: every model sees exactly the same underlying text, and each model gets as many updates as its tokenization needs.
- Limitation: the character model has many more tokens, so it gets many more updates and more computation. If it achieves the best BPC, this may be due to extra computation rather than the tokenizer.
- Mitigation: log validation BPC and the number of updates during training, and also compare the models at an equal number of updates using the learning curves.

### Tokenizers
- all tokenizers are built from `train/{en,tr,zh}.txt` read through `load_sentences` (test locked, every read logged). `tokenizer/balanced.txt` has the same character counts as `train/` and was not used directly.

### Interpretation of segmentations (task 30) — observations, not proven causes

- One rule seems to explain most patterns: BPE merges the most frequent pairs first, and the number of merges is limited (1,741 small, 9,741 large).
- Turkish: small BPE splits words at suffix-like boundaries (uz | ak | lık | tadır). Suffixes such as "lık" and "tadır" occur attached to many different stems, so they are more frequent than any single stem or full word form and are merged early. Large BPE has enough merges left to reach less frequent full forms (uzaklıktadır as one token).
- Chinese: frequent characters (e.g. 家) are single tokens even in small BPE, while less frequent characters (e.g. 藝) remain split into byte fragments. Large BPE also learns frequent two-character words (藝術, 作品, 控制).
- Possible factor (uncertain): Chinese Wikipedia mixes traditional and simplified forms (藝 / 艺), which may split the frequency of one character between two forms.
- Numbers are split by frequency, not by value (1299 → 1 | 29 | 9 under large BPE).

### Models and training
- Shared architecture:
- Were input/output embeddings tied? If so, how did parameter counting avoid counting shared weights twice?
- Vocabulary-dependent embedding/output size differences:
- Training-control policy and rationale:
- One limitation of that policy:
- Optimizer, LR, batch size, context, dropout, seed, updates/epochs:
- Hardware and confirmation of GPU use:
- Failed runs or changes and why:

## Planned report outputs (task 14)

| # | Output | Columns / content | Data source | Produced by task |
|---|---|---|---|---|
| T1 | Data statistics | split, language, sentences, characters, chars/sentence, distinct characters | train/valid files + metadata.json (no test) | 04, 19 |
| T2 | Tokenizer statistics (9 rows: 3 languages × 3 tokenizers) | language, tokenizer, vocabulary size, total tokens, tokens/sentence, characters/token | validation set → `outputs/tables/tokenizer_stats.csv` | 28 |
| T3 | Tokenization examples (3 × 3) | sentence ID, sentence, character / small BPE / large BPE segmentation | validation set | 29 |
| T4 | Parameter counts | model, total, input embedding, output layer, tied weights? | model code → `outputs/tables/param_counts.csv` | 37, 38 |
| F1 | Learning curves | train and validation loss vs. number of updates, one line per model | training logs in `outputs/<run>/` | 46 |
| T5 | Test BPC | model, English, Turkish, Chinese, overall (total bits / total characters) | test set, after models are locked → `outputs/tables/test_bpc.csv` | 53, 54 |
| T6 | Vocabulary allocation (small and large BPE) | category (English / Turkish / Chinese / shared), number of tokens, % of vocabulary | token counts on train text → `outputs/tables/vocab_allocation.csv` | 55, 56 |
| T7 | Error analysis | sentence, language, tokenization per model, sentence-level BPC per model | selected test sentences | 60 |


### Weight tying (task 37)

- Input and output embeddings are tied in all three models. Shared weights are counted once: total parameters = V × 257 + 1,645,568.

### Training setup (task 40, config commit 2c703f4)

- AdamW (lr 3e-4), batch size 32, gradient clipping 1.0, dropout 0.1, seed 1360, context length 256.
- Budget: 10 epochs for each model (equal epochs). Validation loss is computed after every epoch; the epoch with the lowest validation loss is kept for evaluation. Test data is not used for model selection.
- Identical for all three models except the vocabulary size.

### BPC definition (task 50)

BPC = (sum of negative log-likelihood, in nats, over all scored target tokens) / (ln 2 × number of Unicode code points in the original text)

- Numerator: the model's loss on every target token that is part of the text. **Targets equal to <eos> are excluded**, because EOS is not a character of the original text. Predictions made *from* an EOS (the first token of the next sentence) are included. Padding targets are never included.
- Denominator: number of Unicode code points in the original sentences, spaces and punctuation included, newlines not included (the same counting as metadata.json and the tokenizer statistics).
- Overall BPC = total bits over all three languages / total characters over all three languages (not the mean of the three language BPCs).
- Why it is fair: the denominator is the same text for all three models, so BPC does not depend on how many tokens a tokenizer produces.
- Limitation: the models are not scored on predicting sentence ends; all three models have exactly the same number of EOS targets, so the comparison is not affected.
- Example: "the cat" (7 characters). Character model 7 tokens × 2 nats = 14; BPE 2 tokens × 5 nats = 10. Per character: 2.0 vs 1.43 nats → 2.89 vs 2.06 bits. The BPE model is better although its loss per token is higher.

## 3. Tokenization results
| Language | Tokenizer | Vocabulary size | Total validation tokens | Tokens/sentence | Unicode characters/token |
|---|---|---:|---:|---:|---:|
| | | | | | |

- One English example tokenized by each method:
- One Turkish example tokenized by each method:
- One Chinese example tokenized by each method:
- Patterns and possible interpretations:

## 4. Model results
- Parameters: total / input embedding / output vocabulary layer for each model.
- Training/validation loss curves:
- Exact loss and BPC definition: NLL in bits divided by the number of Unicode code points in the original text. State whether spaces were counted and whether EOS was included in the numerator; exclude padding from loss.
- Was overall BPC calculated as total bits divided by total characters? State any alternative clearly.
- Overall and per-language BPC:

| Model / tokenizer | English BPC | Turkish BPC | Chinese BPC | Overall |
|---|---:|---:|---:|---:|
| character | | | | |
| small BPE | | | | |
| large BPE | | | | |

## 5. Return to predictions and checkpoint
For at least two hypotheses/questions:


1. What did I expect?
2. Which number, figure, or example is the relevant evidence?
3. Did the result support or contradict the expectation?
4. What may explain it, and what is not established?

## 6. Allocation of the shared vocabulary
- Method for assigning tokens to a language or the shared category: count each token's occurrences in the training text of each language and define the classification threshold before interpreting the results.
- How were special tokens and byte-level tokens handled?
- Statistics for each BPE vocabulary and comparison by size:
- Informative examples:
- Do the patterns help explain token-count differences? Be cautious:

## 7. Analysis of one selected pattern
- Pattern selected from the checkpoint:
- At least two types of evidence considered together:
- My interpretation:
- Limitation or alternative explanation:

## 8. Error analysis
| Test sentence / ID | Language | Tokenizations | Model score / loss contribution | Observation |
|---|---|---|---|---|
| | | | | |

- For sentence comparisons, report a score per Unicode character (for example, sentence BPC); raw token-level perplexity is not directly comparable across tokenizers.
- What do these examples show?
- What cannot be concluded from these examples?

## 9. Limitations

- English data comes from Simple English Wikipedia, while Turkish and Chinese come from standard Wikipedia. Differences in English results may partly reflect simpler text, not only tokenization.

- Data size and balance:
- Compute budget and training-control policy:
- Number of seeds/uncertainty:
- Parameter differences due to vocabulary size:
- Metric or error-analysis limitations:

- Equal epochs give the character model more updates and more computation than the BPE models.
- Context length is fixed in tokens (256), so BPE models see more underlying text per sequence than the character model.

- Character tokenizer: unseen characters become <unk>, which slightly simplifies prediction. On validation the <unk> rate is negligible (en 0.013%, tr 0.004%, zh 0.070%).

## Problems and changes
- Initialization bug after weight tying: the initial loss was 175 instead of ≈ 7.6, because the tied output layer used the large default embedding initialization. Fixed by initializing embeddings with std 0.02. Found with a GPU smoke test (task 39).

## 10. Conclusion
- One supported expectation + evidence:
- One unsupported expectation or surprising result + evidence:
- Evidence-based, limited conclusion about a shared English/Turkish/Chinese tokenizer:
- Which approach I would choose and why:

## Reproducibility
- GitHub repository:
- Tokenizer-training command:
- Model-training command:
- Evaluation command:
- Locations of configs, tables, figures, and representative checkpoint:

## AI use
- Attach or refer to the final `03_ai_use_log.md`.
- If AI helped with code/debugging/analysis, describe its actual role and how suggestions were checked or adapted.

## References 
- Data: Leipzig Corpora Collection, Wikipedia sentence corpora (2021, 100K). Cite: Goldhahn, Eckart & Quasthoff (LREC 2012).

## My notes
- The corpus is balanced by Unicode character count, not by sentences or information content. A Chinese character carries more information than a Latin letter, so Chinese contributes more sentences/content for the same character count. This also means BPC is not directly comparable across languages; comparisons between models within one language are safer.