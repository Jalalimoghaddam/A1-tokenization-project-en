"""Task 24 (part 1): try byte-level BPE on a small multilingual training sample."""
import json

from tokenizers import ByteLevelBPETokenizer

from src.data import load_sentences

config = json.load(open("configs/base.json"))

# 1. A small sample: the first 3,000 training sentences of each language
sample = []
for lang in config["languages"]:
    sample += load_sentences(config["data_dir"], lang, "train")[:3000]

# 2. Train a byte-level BPE with 2,000 tokens
tok = ByteLevelBPETokenizer()
tok.train_from_iterator(sample, vocab_size=2000, min_frequency=2,
                        special_tokens=["<pad>", "<unk>", "<eos>"])
print("Vocabulary size:", tok.get_vocab_size())

# 3. Show how one sentence per language is split
for lang in config["languages"]:
    s = load_sentences(config["data_dir"], lang, "train")[5]
    ids = tok.encode(s).ids
    pieces = [tok.decode([i]) for i in ids]
    print()
    print(lang, "|", len(s), "characters ->", len(ids), "tokens")
    print(" | ".join(pieces))