"""Task 22: build the character tokenizer from train and check round-trip encoding."""
import json
import os

from src.data import load_sentences
from src.char_tokenizer import CharTokenizer

config = json.load(open("configs/base.json"))

# 1. Collect training sentences from all three languages
train = []
for lang in config["languages"]:
    train += load_sentences(config["data_dir"], lang, "train")

# 2. Build and save the vocabulary
tok = CharTokenizer.build(train)
os.makedirs("outputs/tokenizers", exist_ok=True)
tok.save("outputs/tokenizers/char_vocab.json")
print("Vocabulary size:", tok.vocab_size())

# 3. Round-trip check: decode(encode(text)) must give back the same text
errors = sum(1 for s in train if tok.decode(tok.encode(s)) != s)
print("Round-trip errors on all training sentences:", errors)

# 4. Show one example per language
for lang in config["languages"]:
    s = load_sentences(config["data_dir"], lang, "train")[0][:20]
    print(lang, repr(s), "->", tok.encode(s))

# 5. Unseen character -> <unk> (ID 1)
print("Unseen character test:", tok.encode("a🦜b"))

# 6. Saved file gives the same tokenizer
tok2 = CharTokenizer.load("outputs/tokenizers/char_vocab.json")
print("Reloaded vocabulary is identical:", tok2.id_to_char == tok.id_to_char)