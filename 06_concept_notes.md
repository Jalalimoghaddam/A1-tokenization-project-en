<div dir="rtl">

## کارهای اجباری (Must do)

- ساختن سه tokenizer: کاراکتری، BPE کوچک، BPE بزرگ.
- آموزش BPEها روی داده‌ی train هر سه زبان با هم، با یک vocabulary مشترک.
- استفاده از train برای آموزش، validation برای تصمیم‌ها، و test فقط برای ارزیابی نهایی.
- نوشتن پیش‌بینی‌ها قبل از اجرای آزمایش.
- گزارش آمار هر tokenizer روی validation، برای هر زبان: اندازه‌ی vocabulary، تعداد کل tokenها، میانگین token در جمله، میانگین کاراکتر در token.
- بررسی چند جمله‌ی نمونه و توضیح الگوهای tokenization.
- آموزش سه مدل Transformer از صفر، با معماری یکسان، با PyTorch و GPU روی mltgpu.
- گزارش تعداد پارامترها: کل، embedding ورودی، لایه‌ی خروجی.
- ثبت loss روی train و validation و کشیدن نمودار.
- تحویل checkpoint میانی.
- ارزیابی هر مدل روی test هر سه زبان با BPC، به صورت کلی و جداگانه.
- بررسی حداقل دو فرضیه از checkpoint.
- تحلیل سهم هر زبان از vocabulary.
- ربط دادن tokenization به رفتار مدل، با حداقل دو نوع شواهد.
- تحلیل خطا با چند جمله‌ی test.
- نتیجه‌گیری بر اساس شواهد آزمایش.

## انتخاب‌های آزمایشی (Experimental choices)

- اندازه‌ی دو BPE، با دلیل.
- کتابخانه‌ی BPE، مثلاً SentencePiece یا Hugging Face.
- نحوه‌ی برخورد با کاراکترهای ناشناخته در tokenizer کاراکتری.
- سیاست کنترل مقدار آموزش، با دلیل و یک محدودیت.
- هایپرپارامترها، مثل learning rate و batch size و context length.
- استفاده از بخشی از داده، اگر لازم شد. باید برای همه یکسان باشد.
- معیار تعیین اینکه هر token مال کدام زبان است.
- معیار ارزیابی: BPC یا معیار نرمال‌شده‌ی دیگر، با توضیح.
- انتخاب جمله‌ها برای تحلیل خطا.

## تحویل (Submission)

- لینک GitHub با کد و commitهای منظم.
- فایل README که نشان بدهد چطور tokenizerها و مدل‌ها آموزش داده می‌شوند، ارزیابی چطور انجام می‌شود، و جدول‌ها و نمودارها چطور بازتولید می‌شوند.
- گزارش در Canvas. قالب ACL پیشنهاد شده.
- فایل AI log.
- مدل‌های نمونه، در مخزن یا در `/scratch`.
- آمادگی برای نشان دادن کد و توضیح تصمیم‌ها بعد از تحویل.


## 3. What a language model does

- A language model has one job: given the previous tokens, predict the next token.
- It does not give one answer. It gives a **probability for every token in the vocabulary** (e.g. "coffee" 60%, "tea" 35%, ...).
- Training data creates the questions automatically: a sentence of 8 tokens gives 7 "predict the next token" questions.
- Training = guess, compare with the real next token, adjust the weights (like the rice example), repeat millions of times.
- The model must never see future tokens, otherwise it would just copy the answer. This is done with a **causal mask**.
- **Decoder-only Transformer** = a model that reads left to right and only sees the past. The assignment requires this type (like GPT).

## 4. How a decoder-only language model predicts the next token (task 31)

```text
 ① tokenizer      →  text → IDs
 ② embedding      →  ID → 256 numbers  +  position (0–255) → 256 numbers, added
 ③ Transformer ×2 →  each token gathers info from tokens on its LEFT (attention + causal mask)
 ④ output layer   →  one score for every token in the vocabulary
 ⑤ softmax        →  scores → probabilities (sum = 100%)
    training      →  loss = how far the probability of the correct next token is from 100%
```
## 5. Attention and the causal mask (task 33)

- Attention table: each row = a token that looks; each column = a token that is seen. Causal mask: only itself and earlier tokens (✓), never later ones (✗) → a lower triangle.
- Within the allowed tokens, each token gives percentages (sum 100%); its new 256 numbers are a mix of the others' numbers. The first token can only give 100% to itself.
- Implementation: hidden scores are set to −∞ before softmax, so they get 0%.
- Multi-head: 4 attention calculations in parallel, each with its own percentages, then combined.
- Test idea: change only the last token; earlier outputs must stay the same.


## 6. The rest of the decoder block (task 34)

- Residual: x = x + change, like post-editing (original text + suggested changes) instead of rewriting from scratch; protects the original information while weights are still random.
- Feed-forward: each token "thinks alone": 256 → 1024 → 256. It must return 256 numbers because the residual adds it element-wise to x.
- LayerNorm: keeps each token's numbers at a reasonable scale (like setting the volume before recording).
- Dropout: randomly zeros 10% in training only; off in evaluation.

## 7. Targets and loss (task 36)

- Shift: targets are the inputs moved one step left. A chunk of N tokens gives N−1 prediction questions; for 256 inputs, cut chunks of 257.
- Padding is ignored completely (not penalized, not rewarded), like unprinted exam questions removed from the exam.
- An untrained model has loss ≈ ln(vocab size) (random guessing): ln(2000) ≈ 7.6.

## 8. Training loop and checkpoints (task 41)

- A checkpoint is like a bookmark: epoch and update count (where I am), model weights (what I learned), optimizer state (AdamW's memory of recent directions, like a runner's speed), and the best validation loss so far.
- Overfitting: training loss keeps going down while validation loss goes up (memorizing instead of learning). Validation loss after each epoch shows it; we keep the epoch with the lowest validation loss.
- GPU vs CPU: many small independent multiplications can run at the same time on a GPU (thousands of students grading one exam each), while a CPU has a few fast workers.

- Position embedding: without it, "the cat ate the mouse" and "the mouse ate the cat" have the same tokens. A second table (256 rows, one per position, because context length = 256) is added to the token embedding. It is the same size in all three models.
- Attention: like students in a row who can only ask the students on their LEFT; each token decides which earlier tokens to listen to most. The first token in a chunk can only see itself, so it is the hardest to predict. With packing, the first token of a sentence can see the previous sentence if it is in the same chunk.
- Output layer: one score per vocabulary token (character 9,445; small BPE 2,000; large BPE 10,000), so a bigger vocabulary means a bigger output layer (parameter counts in task 38).
- Loss: training pushes the probability of the correct next token towards 100%. BPC (later) is built from this loss, normalised per character.

## 9. BPC (task 50)

- Loss per token is not comparable across tokenizers (short steps vs. long steps). BPC = total loss on a text / number of characters of that text: the "total time for the whole route".
- PyTorch loss is in nats (natural log). bits = nats / ln 2 (≈ 0.693). One bit = one yes/no question.
- EOS targets are excluded from the numerator, because EOS is not a character of the original text.


</div>
