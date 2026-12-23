# AI Use Log

This log records what I asked AI, why I asked, and how I used or checked the response.


## First entry — 2026-10-09
| Date | Prompt/topic (summary) | Why did I ask? | Guidance received | What did I incorporate? | How did I check/adapt it? | Related file/section |
|---|---|---|---|---|---|---|
| 2026-10-09 | Asked for a plain-language Persian explanation of the assignment. | I wanted to understand what I need to build and submit before starting. | Received a summary of the three assignment parts, data, evaluation, split rules, and submission requirements. | I used it to understand and plan the work; no AI-generated experiment result or data was added. | I will compare the summary with the original assignment and check Canvas for any unclear submission requirements. | `README.md`; `04_final_report_outline.md` |
| 2026-10-09 | Asked for planning files, a dated daily log and AI log, and a checklist broken into tasks of at most one hour so I could do the work and learn it myself. | I needed small steps and did not want a ready-made assignment to submit. | Received planning templates and short-session focus suggestions; a second review further split complex tasks and clarified checkpoint, BPC, test isolation, vocabulary analysis, and resumable training. 
 Asked AI to clarify the repository structure, including which folders to create and what to include in .gitignore. | To organize the project files for GitHub. | Received suggestions for project folders and .gitignore entries. | Used the suggestions to set up the folders and .gitignore. | Checked that the project files were visible on GitHub. | Repository structure and .gitignore |


## 2026-10-10
 | Prompt(s) | Why? | Incorporated as... |
|---|---|---|
| Asked Claude to explain the assignment requirements in Persian. | I did not understand the assignment description well. | Used the explanation to understand the three parts; wrote my own summary of the requirements. |
| Asked Claude to review my task checklist against the assignment. | To check that I had not missed any requirements. | Added three notes to tasks 04, 19 and 20 (tokenizer files, unique character counts, packing vs. padding). |
| Asked Claude to explain tokenization and BPE step by step, using small examples that I worked through by hand. | I needed to understand the core concepts before designing the experiment. | Wrote concept notes in my own words; formed my first prediction about vocabulary allocation myself. |
## 2026-10-12
| Asked Claude which commands to use to check Python, PyTorch, CUDA and GPUs on mltgpu, and how to interpret the output.
| Asked Claude how to read README.txt and metadata.json without seeing test statistics, and to help interpret the output. | To understand the data without leaking test information. | Ran the commands myself; recorded the data structure, split sizes and the Simple English Wikipedia confound in the daily log. |

## 2026-10-13
| Asked Claude how to check which Python packages are installed on mltgpu, and whether to use the system Python or a virtual environment. | To set up a reproducible environment for the experiments. | Ran the check myself; chose the system Python after weighing the trade-offs; recorded versions in README.md and requirements.txt. |

## 2026-10-14
| Asked Claude how to clone a private repo on mltgpu, set up an SSH key, and fix a nested folder structure. | Cloning with HTTPS failed, and the repo had an extra nested folder. | Followed the steps myself; set up SSH, cloned the repo, and flattened the structure. |

## 2026-11-08
| Asked Claude to explain random seeds and JSON config files, and to guide me step by step in writing them. | To make the experiments reproducible. | Chose the seed and wrote `configs/base.json` myself; completed `src/seed.py` with guidance; tested both on mltgpu; decided where run settings are recorded. |

## 2026-11-09
| Asked Claude to explain the problem of many Chinese characters for BPE vocabulary sizes. | To choose sensible vocabulary sizes. | Counted distinct characters myself on mltgpu; kept 2,000 and 10,000 as tentative sizes with a note to revisit. |
| Asked Claude to explain epochs vs. updates for a fair comparison. | To choose a training-control policy. | Chose equal epochs myself and identified the limitation; my idea to relate BPC to updates was turned into comparing validation curves at equal updates. |

| Asked Claude to explain the suggested architecture parameters and how to add a nested "model" section to the JSON config. | To prepare the shared model architecture. | Chose context length 256 myself by comparing it with sentence lengths; wrote the model section with corrections from Claude (quotes, naming). |

## 2026-11-10
| Asked Claude to compare my report outline with the assignment and list the planned tables and figures with their data sources. | To plan all report outputs before running experiments. | Kept my existing outline; added three missing tables and a source/task column for each output. |


| Asked Claude for a script to check encoding, newlines, line lengths and character counts of the training files. | Sanity check before using the data. | Ran it myself on mltgpu; all checks passed; noted the 255-character maximum. |

| Asked Claude how to block the test split in the data loader. | To prevent test-data leakage by mistake. | My idea (stop if split is test) was extended with an allow_test switch for final evaluation and a log line; tested all three cases myself. |

## 2026-11-11
| Asked Claude for a script that writes train/valid statistics to a CSV using my data loader. | To produce report table T1 reproducibly. | Ran it on mltgpu; checked counts against earlier results and found the newline difference in distinct characters. |

## 2026-11-15
| Asked Claude to guide me in implementing the character tokenizer and a round-trip test. | To build the first tokenizer.
## 2026-11-21
| Asked Claude why the OOV rate matters and for a script to count unseen characters in validation. | To check whether <unk> could make the character model look unfairly good. | Made my own prediction first, ran the script on mltgpu, and recorded the results and my wrong guess. |
## 2026-11-23
| Asked Claude for a script to try byte-level BPE on a small sample and to help interpret the segmentations. | To see how BPE splits each language before training the real tokenizers. | Made my own prediction first; ran it on mltgpu; interpreted the output with Claude. |

## 2026-11-27
| Asked Claude for a reusable script to train byte-level BPE on the training data. | To build the small BPE tokenizer (and later the large one with the same method). | Chose to train through my guarded loader instead of balanced.txt; calculated the number of merges myself; ran it on mltgpu. |

| Reused the BPE training script for the large tokenizer. | To train both BPE tokenizers with the same method. | Calculated the number of merges myself before running; ran it on mltgpu. |

| Asked Claude what evidence shows the tokenizers used only train, and for a script to collect it. | To document that no validation/test data leaked into the vocabularies. | Ran the check on mltgpu; investigated the "mentions test" flag and found it was only a printed label. |

## 2026-11-29

| Asked Claude for a script to compute tokenizer statistics on validation and to help interpret them. | To fill the 9-row statistics table and check prediction 2. | Made a guess before running; ran it on mltgpu; found the Chinese small-BPE result (more tokens than characters) with Claude's help. |

| Asked Claude for a script to show validation sentences with all three tokenizers, and asked it to choose the checkpoint examples. | Reading the long terminal output was hard for me. | Claude chose one sentence per language and formatted the examples; I copied them into the checkpoint template. |

## 2026-11-30
| Asked Claude to guide me with questions to interpret the tokenizations. | To explain the segmentations myself before the checkpoint. | Answered the questions myself (with a shopping-list analogy for limited merges); Claude formatted my answers as report notes and suggested the traditional/simplified hypothesis. |

| Asked Claude to explain step by step how a decoder-only Transformer predicts the next token. | To be able to explain the model myself before implementing it. | Answered guiding questions (word order → position, first token in a chunk, size of the output layer, direction of training); wrote concept notes. |

## 2026-12-05
| Asked Claude to explain tensor shapes, nn.Embedding and adding position embeddings with small examples. | To implement station 2 of the model. | Predicted the output shape myself; asked follow-up questions (row lookup, element-wise addition, weights vs. results); ran the shape test on mltgpu. |

| Asked Claude to explain attention and the causal mask step by step, and for a test showing future tokens are hidden. | To implement and verify the attention part of the decoder block. | Filled in the mask table and predicted the test result myself; ran the test (with a no-mask control) on mltgpu. |


| Asked Claude to explain residual connections, feed-forward, LayerNorm and dropout, and for a forward test of a full block. | To complete the decoder block. | Reasoned about residuals (post-editing analogy) and the feed-forward output size myself; ran the tests on mltgpu. |

## 2026-12-06
| Asked Claude to guide me in adding the output layer and testing the logits. | To complete the model (stations 4 and 5). | Worked out the nn.Linear sizes myself (corrected the order); ran the logits test on mltgpu. |

## 2026-12-13
| Asked Claude to explain the target shift and padding in the loss, and for a test. | To make the loss computable and correct. | Worked out the shift and the 257-token chunk size myself (after one wrong try); corrected my idea about penalizing PAD; ran the tests on mltgpu. |

| Asked Claude to explain weight tying, what "flexibility" means, how a shared table is used in two places, and whether it hurts training. | To decide whether to tie the embeddings. | Asked follow-up questions until I understood; chose tied weights myself; Claude provided the parameter formula, to be verified in task 38. |

| Asked Claude for a script to count parameters and check the formula. | To fill the parameter table for the checkpoint. | Estimated the small-BPE total first; ran the script on mltgpu; formula matched for all three models. |
## 2026-12-14
| Asked Claude for a GPU smoke test and why the initial loss was 175 instead of 7.6. | To check that training works on the GPU before the real runs. | I identified that weight tying was the change since the last correct test; Claude explained the initialization cause and the fix; I re-ran the test on mltgpu. |

| Asked Claude to help finalize the training settings and estimate the training budget. | To lock one config for all three models. | Calculated updates per epoch and time myself (with help on units); wrote the training section of the config myself; locked it in commit 2c703f4. |

| Asked Claude for a training loop with validation, logging and resumable checkpoints, and to explain what a checkpoint must contain. | To train the three models with the locked config. | Ran a short test and a resume test on mltgpu; Claude found and fixed a shuffle-on-resume issue and a torch.load warning. |

## 2026-12-19
| Asked Claude how to run training in the background, whether parallel training on different GPUs is fair, and for a learning-curve plot. | To train the three models and plot the curves. | Decided myself that the GPU only affects speed; started and monitored the runs on mltgpu; explained myself why validation loss is below training loss. |
| Asked Claude to review my completed checkpoint template. | To check that all required items are present and correctly formatted. | Fixed formatting issues and an approximate number myself; checkpoint contains only results available before final evaluation. |

## 2026-12-24
| Asked Claude to explain BPC step by step with a small example and to help decide how to treat EOS. | To define the evaluation measure precisely before testing. | Calculated the example myself; chose to exclude EOS targets; Claude helped word the formal definition. |

| I worked out the BPC formula from a small example and decided to exclude EOS targets; I used Claude to explain nats vs. bits and to help word the formal definition. | To define the evaluation measure before testing. | My own definition and EOS decision in 04_final_report_outline.md. |

| I used Claude to draft the BPC evaluation script from my definition. | I needed help with the PyTorch implementation. | Before running, I estimated the character-model BPC (~3.6) from the training loss; I ran it on mltgpu, compared the result with my estimate, and interpreted the Chinese result in relation to my checkpoint question. |

## Rules for future entries
- Add a row whenever AI affects understanding, debugging, coding, analysis, or writing.
- If AI suggests code, record what you actually used, changed, or rejected.
- Do not report generated output as an experiment result without running it, checking it, or comparing it with the source.
- If an AI response was wrong or unused, record that honestly too.
