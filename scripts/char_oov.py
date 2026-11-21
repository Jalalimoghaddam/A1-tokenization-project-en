"""Task 23: count unseen (<unk>) characters in validation for the character tokenizer."""
import csv
import json
from collections import Counter

from src.data import load_sentences
from src.char_tokenizer import CharTokenizer

config = json.load(open("configs/base.json"))
tok = CharTokenizer.load("outputs/tokenizers/char_vocab.json")

rows = []
for lang in config["languages"]:
    sentences = load_sentences(config["data_dir"], lang, "valid")
    total_chars = sum(len(s) for s in sentences)          # from the ORIGINAL text
    unseen = Counter(ch for s in sentences for ch in s
                     if ch not in tok.char_to_id)
    n_unk = sum(unseen.values())
    rows.append({
        "lang": lang,
        "valid_chars": total_chars,
        "unk_chars": n_unk,
        "unk_rate_percent": round(100 * n_unk / total_chars, 4),
        "distinct_unseen_chars": len(unseen),
    })
    print(rows[-1])
    print("   most common unseen:", unseen.most_common(10))

with open("outputs/tables/char_oov_valid.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)