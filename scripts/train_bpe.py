"""Tasks 25-26: train a byte-level BPE tokenizer on the training data only.

Example:  python3 -m scripts.train_bpe --vocab-size 2000 --name bpe_small
"""
import argparse
import json
import os

import tokenizers
from tokenizers import ByteLevelBPETokenizer

from src.data import load_sentences

SPECIALS = ["<pad>", "<unk>", "<eos>"]
MIN_FREQUENCY = 2

parser = argparse.ArgumentParser()
parser.add_argument("--vocab-size", type=int, required=True)
parser.add_argument("--name", required=True)
args = parser.parse_args()

config = json.load(open("configs/base.json"))

# 1. Training text: train split of all three languages (through the guarded loader)
train = []
for lang in config["languages"]:
    train += load_sentences(config["data_dir"], lang, "train")

# 2. Train the tokenizer
tok = ByteLevelBPETokenizer()
tok.train_from_iterator(train, vocab_size=args.vocab_size,
                        min_frequency=MIN_FREQUENCY, special_tokens=SPECIALS)

# 3. Save the tokenizer and its settings
os.makedirs("outputs/tokenizers", exist_ok=True)
tok_path = "outputs/tokenizers/" + args.name + ".json"
tok.save(tok_path)
settings = {
    "name": args.name,
    "type": "byte-level BPE (Hugging Face tokenizers)",
    "library_version": tokenizers.__version__,
    "requested_vocab_size": args.vocab_size,
    "actual_vocab_size": tok.get_vocab_size(),
    "min_frequency": MIN_FREQUENCY,
    "special_tokens": {s: tok.token_to_id(s) for s in SPECIALS},
    "training_data": "train/{en,tr,zh}.txt via load_sentences",
    "training_sentences": len(train),
}
with open("outputs/tokenizers/" + args.name + "_settings.json", "w", encoding="utf-8") as f:
    json.dump(settings, f, indent=2, ensure_ascii=False)
print(json.dumps(settings, indent=2, ensure_ascii=False))

# 4. Round-trip check on all training sentences
encoded = tok.encode_batch(train)
errors = sum(1 for s, e in zip(train, encoded) if tok.decode(e.ids) != s)
print("Round-trip errors on training sentences:", errors)