"""Task 19: count sentences and characters per language in train and valid.

Writes outputs/tables/data_stats.csv. The test split is never read.
"""
import csv
import json
import os

from src.data import load_sentences

config = json.load(open("configs/base.json"))
rows = []

for split in ["train", "valid"]:
    for lang in config["languages"]:
        sentences = load_sentences(config["data_dir"], lang, split)
        n_sentences = len(sentences)
        n_chars = sum(len(s) for s in sentences)
        distinct = len(set("".join(sentences)))
        rows.append({
            "split": split,
            "lang": lang,
            "sentences": n_sentences,
            "characters": n_chars,
            "chars_per_sentence": round(n_chars / n_sentences, 1),
            "distinct_chars": distinct,
        })

os.makedirs("outputs/tables", exist_ok=True)
with open("outputs/tables/data_stats.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

for r in rows:
    print(r)