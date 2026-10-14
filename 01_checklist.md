# Complete A1 Checklist

**How to work:** Choose one task per session and use a timer. Every task is planned for 15–50 minutes. Split long training into 30–40 minute sessions and save resumable checkpoints; decide the total training budget in advance so the models do not receive unequal training. If a task approaches 60 minutes, stop, record your progress, and split the remaining work into a new task.

## Phase 0 — Submission requirements and setup
- [ ] **01 (15 min):** Check Canvas for the required submission items and report format. Output: a list of requirements in the daily log.
- [ ] **02 (20 min):** Review the assignment and summarize its requirements under “must do,” “experimental choices,” and “submission.” Output: a short note in your own words.
- [ ] **03 (30 min):** Connect to `mltgpu` or `mltgpu-2` and check Python, PyTorch, CUDA, and visible GPU. Output: commands and results in the daily log.
- [ ] **04 (30 min):** Read `README.txt` and the train/validation information in `metadata.json`; inspect the folder structure, but leave test text and test-derived statistics untouched until final evaluation. Output: a brief description of the data structure and path.
- [x] **05 (30 min):** Create a Git repository and the folders `src/`, `scripts/`, `configs/`, `outputs/`, and `report/`. Output: initial structure and first commit.
- [ ] **06 (30 min):** Check or set up the runtime environment and minimum dependencies; record versions in the README. Output: working Python/PyTorch environment.
- [ ] **07 (25 min):** Set random seeds and create an initial config file. Decide where experiment settings will be recorded. Output: versioned config.
- [ ] **08 (15 min):** Review the checkpoint template and mark what must be ready by then: hypotheses, tokenizer statistics, example sentences, parameter counts, an early curve, an observation, and a question. Output: a list of required evidence.

## Phase 1 — Research question and predictions (before running tokenizers)
- [ ] **09 (25 min):** Write the main experimental question in your own words. Output: one measurable question.
- [ ] **10 (30 min):** Write 3–5 predictions about sequence length, BPE units, language differences, or model performance, with a reason for each. Output: numbered, dated hypotheses.
- [ ] **11 (25 min):** Choose the two BPE vocabulary sizes and record the expected trade-off. Output: sizes and rationale.
- [ ] **12 (30 min):** Choose how to control the training budget (for example, number of updates or amount of original text) and write one limitation. Output: a rule that can be applied to all three models.
- [ ] **13 (30 min):** Choose the shared architecture and initial hyperparameters. Keep the architecture the same apart from vocabulary-dependent dimensions. Output: draft config.
- [ ] **14 (20 min):** Decide the columns and data source for each planned report table/figure. Output: blank tables or a list of outputs.

## Phase 2 — Data and leakage prevention
- [ ] **15 (35 min):** Read one training file and check encoding, newlines, line length, and Unicode code-point counts. Output: a short sanity-check note or script.
- [ ] **16 (35 min):** Decide how to keep language shares and any subsampling consistent. Output: one documented data policy for all tokenizers and models.
- [ ] **17 (35 min):** Write a loader that explicitly takes a language and split. Output: correctly counted sample lines.
- [ ] **18 (30 min):** Add a guard/assertion so tokenizer and model training use only train, while validation is used for monitoring/choices. Output: a clear log or leakage check.
- [ ] **19 (40 min):** Count sentences and Unicode characters per language in train and validation. Do not read test content or test-derived statistics until final evaluation. Output: descriptive train/validation CSV.
- [ ] **20 (30 min):** Define text conventions: whether spaces and punctuation count, how EOS is added, and how padding is excluded from loss. Output: a short methods note.

## Phase 3 — Three tokenizers
- [ ] **21 (30 min):** Design the character tokenizer: vocabulary from train only, an UNK ID for unseen characters, and encode/decode mappings. Output: documented decision.
- [ ] **22 (40 min):** Implement the character tokenizer and check round-trip encoding on a few training sentences. Output: code and saved vocabulary.
- [ ] **23 (30 min):** Test characters outside the vocabulary using UNK and count the validation OOV rate. Preserve the original text for character counting. Output: test and OOV rate.
- [ ] **24 (40 min):** Try an allowed BPE library on a small multilingual training sample. Output: trial tokenizer and runnable command.
- [ ] **25 (40 min):** Train the small BPE tokenizer on combined English, Turkish, and Chinese training text. Output: tokenizer, config, and actual vocabulary.
- [ ] **26 (40 min):** Train the large BPE tokenizer on the same data and with the same method, but a larger vocabulary. Output: tokenizer and config.
- [ ] **27 (25 min):** Check files and commands to confirm that no validation/test lines were used to learn the vocabulary. Output: leakage-check note and tokenizer paths.
- [ ] **28 (45 min):** Using validation, calculate actual vocabulary size (explain special tokens), total text-token count, mean tokens per sentence, and original Unicode characters per token for each language/method. Include spaces in character counts; exclude added EOS and keep special-token counts separate from text-token statistics. Output: CSV.
- [ ] **29 (30 min):** Show one validation sentence from each language tokenized by all three methods. Output: a 3-by-3 example table.
- [ ] **30 (30 min):** Interpret the segmentations in your own words: words/subwords, Turkish suffixes, multi-character Chinese sequences, or surprising cases. Output: observation notes without claiming a definite cause.

## Phase 4 — Model and training
- [ ] **31 (30 min):** Draw or explain how a decoder-only language model predicts the next token from earlier tokens. Output: an explanation you can present yourself.
- [ ] **32 (40 min):** Implement embeddings and positional representation; check input/output shapes. Output: shape test.
- [ ] **33 (45 min):** Build one decoder block with self-attention and a causal mask. Output: a test showing that future positions cannot be seen.
- [ ] **34 (45 min):** Add feed-forward layers, residual connections, normalization, and dropout. Output: block with a successful forward test.
- [ ] **35 (40 min):** Add the vocabulary output layer and next-token logits; check a small batch. Output: logits with the expected shape.
- [ ] **36 (40 min):** Shift targets by one position and correctly exclude padding/special targets from loss. Output: sample batch and computable loss.
- [ ] **37 (25 min):** Decide whether input and output embeddings are tied. If tied, avoid double-counting the shared weights. Output: decision and parameter-counting formula.
- [ ] **38 (30 min):** Calculate total parameters, input-embedding parameters, and output-vocabulary-layer parameters for each vocabulary. Output: three-model table and note on weight tying.
- [ ] **39 (30 min):** Run a short GPU smoke test and confirm the `device` in the log. Output: loss, time, and GPU recorded.
- [ ] **40 (35 min):** Finalize optimizer, learning rate, batch size, context length, dropout, seed, and total training budget. Keep the config identical except for vocabulary size. Output: locked config.
- [ ] **41 (45 min):** Build the training/validation loop with loss, learning rate, update count, save/resume, and logging. Output: short test run and log.
- [ ] **42 (up to 40 min):** Train one portion of the preselected budget for the character model and save a resumable checkpoint. Output: log and checkpoint.
- [ ] **43 (up to 40 min):** Run the same portion of the budget for the small-BPE model. Output: log and checkpoint.
- [ ] **44 (up to 40 min):** Run the same portion of the budget for the large-BPE model. Output: log and checkpoint.
- [ ] **45 (up to 40 min per session):** If training needs more than one session, continue all three models to the preselected update target; save after each session and leave a note. Output: all models reach the same target budget.
- [ ] **46 (35 min):** Plot training and validation loss and mark trends or divergence. Output: figure and preliminary observation.
- [ ] **47 (up to 45 min):** After tokenizer statistics and a preliminary curve are ready, complete the checkpoint template with chosen vocabulary sizes and reasons, hypotheses, parameter counts, tokenized examples, preliminary statistics, a curve, an interesting observation, and a question. Include only results that exist at that stage. Output: a completed checkpoint before final analysis.
- [ ] **48 (20 min):** Submit the checkpoint in Canvas as instructed for the course and record the submission date/receipt in the daily log. Output: submission recorded.
- [ ] **49 (30 min):** Record each code/config change or failed run, its reason, and its effect. Output: daily-log entry and related commit.

## Phase 5 — Evaluation and analysis
- [ ] **50 (30 min):** Define BPC: convert total NLL from nats to bits (`/ ln 2`) and divide by the number of Unicode code points in the original text. State whether EOS is in the numerator; never include padding in loss. Output: precise definition.
- [ ] **51 (40 min):** Test the BPC implementation on validation for all languages and manually check the denominator on one example. Output: verified validation evaluation.
- [ ] **52 (30 min):** Finalize/lock configs and model selection. Do not use test for tuning or selection before this point. Output: lock date and config/hash recorded.
- [ ] **53 (40 min):** After locking the models, score each model on English, Turkish, and Chinese test data. Do not tune again on test. Output: BPC for all nine model-language pairs.
- [ ] **54 (30 min):** Report language-level and overall BPC. Compute overall as total bits divided by total characters, not as a simple mean of the three language BPCs unless that is separately labeled. Output: final table.
- [ ] **55 (40 min):** Before interpreting results, define a vocabulary-allocation method: count each token's occurrences when encoding each language's training text and state the threshold for language-specific/shared tokens. Output: reproducible definition.
- [ ] **56 (40 min):** Apply the allocation method to small and large BPE; explain how special or byte-level tokens are handled. Output: counts and table for each category.
- [ ] **57 (30 min):** Review several informative tokens from English, Turkish, Chinese, and shared groups. Output: examples and notes.
- [ ] **58 (40 min):** Evaluate at least two checkpoint hypotheses/questions using the original expectation, final evidence, outcome, and possible explanation. Output: two analysis paragraphs.
- [ ] **59 (40 min):** Investigate one important pattern with at least two kinds of evidence: token counts, characters/token, vocabulary allocation, parameters, curves, BPC, or examples. Output: analysis connecting tokenization and model behavior.
- [ ] **60 (40 min):** Select test sentences for error analysis. Report sentence-level BPC or another normalized score, not raw token-level perplexity across tokenizers. Output: table and interpretation.
- [ ] **61 (30 min):** Label what is direct observation versus interpretation/hypothesis, and give one alternative explanation for an important result. Output: appropriately cautious claims.

## Phase 6 — Writing and submission
- [ ] **62 (40 min):** Fill in the data and methods sections using your actual decisions and commands. Write the submitted report in English. Output: methods draft.
- [ ] **63 (40 min):** Add final tokenizer/model tables and figures to the report; write your own explanatory captions. Output: results draft.
- [ ] **64 (40 min):** Write the analysis of hypotheses, vocabulary allocation, selected pattern, and errors. Output: analysis draft.
- [ ] **65 (30 min):** Write limitations, including training budget, parameter counts, OOV, and computational differences. Output: limitations section.
- [ ] **66 (30 min):** Write a conclusion with one supported expectation and one rejected/surprising result, each backed by evidence. Output: conclusion.
- [ ] **67 (30 min):** Update the AI log for every relevant use through the end and make the submitted log English. Output: complete log.
- [ ] **68 (40 min):** Re-run the main tokenizer-training, model-training, and evaluation commands from the README as far as possible. Output: a tested reproduction path.
- [ ] **69 (25 min):** Keep only representative checkpoints; exclude unnecessarily large/temporary files from Git and document their location. Output: tidy repository.
- [ ] **70 (30 min):** Compare report values against CSVs/logs and confirm test was used only after the experiment was locked. Output: completed final review.
- [ ] **71 (30 min):** Make a clear commit after each project milestone; use this task to finish or review the commit history. Output: understandable history.
- [ ] **72 (30 min):** Submit the GitHub URL and the English report/AI log in Canvas; record the receipt. Output: submission confirmation.

## A successful workday
One completed checkbox + a saved output + a short daily-log note is enough. On a hard day, spend just 10 minutes opening the project and clarifying the next step. Do not invent an entry for a day when no work was done.

- **04 (addition):** Find out what `tokenizer/balanced.txt` and `tokenizer/imbalanced_10-1-1.txt` are for (check README.txt). This may affect tasks 16 and 25.
- **19 (addition):** Also count the number of unique characters per language. Relevant for BPE vocabulary size and character coverage (Chinese).
- **20 (addition):** Decide between packing sentences into fixed-length sequences vs. one sentence per sequence with padding.