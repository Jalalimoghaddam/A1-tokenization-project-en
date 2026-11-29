"""Task 28: tokenizer statistics on validation (3 languages x 3 tokenizers).

Writes outputs/tables/tokenizer_stats.csv.
Characters are counted in the ORIGINAL text (spaces included). No EOS is added here.
"""
import csv
import json

from tokenizers import Tokenizer

from src.data import load_sentences
from src.char_tokenizer import CharTokenizer

config = json.load(open("configs/base.json"))

# The three tokenizers: name -> (vocab size, function that turns one sentence into token IDs)
char_tok = CharTokenizer.load("outputs/tokenizers/char_vocab.json")
bpe_small = Tokenizer.from_file("outputs/tokenizers/bpe_small.json")
bpe_large = Tokenizer.from_file("outputs/tokenizers/bpe_large.json")

tokenizers = {
    "character": (char_tok.vocab_size(), char_tok.encode),
    "small BPE": (bpe_small.get_vocab_size(), lambda s: bpe_small.encode(s).ids),
    "large BPE": (bpe_large.get_vocab_size(), lambda s: bpe_large.encode(s).ids),
}

rows = []
for lang in config["languages"]:
    sentences = load_sentences(config["data_dir"], lang, "valid")
    n_sentences = len(sentences)
    n_chars = sum(len(s) for s in sentences)
    for name, (vocab_size, encode) in tokenizers.items():
        n_tokens = sum(len(encode(s)) for s in sentences)
        rows.append({
            "language": lang,
            "tokenizer": name,
            "vocab_size": vocab_size,
            "total_tokens": n_tokens,
            "tokens_per_sentence": round(n_tokens / n_sentences, 2),
            "chars_per_token": round(n_chars / n_tokens, 3),
        })
        print(rows[-1])

with open("outputs/tables/tokenizer_stats.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)