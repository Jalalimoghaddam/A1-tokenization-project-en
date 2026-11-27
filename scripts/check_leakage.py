"""Task 27: evidence that tokenizer vocabularies were learned from train only."""
import json
import re

from src.data import load_sentences

config = json.load(open("configs/base.json"))

# 1. Which data does each tokenizer script read?
print("=== 1. Data reads in tokenizer scripts ===")
for script in ["scripts/build_char_tokenizer.py", "scripts/train_bpe.py"]:
    code = open(script, encoding="utf-8").read()
    calls = re.findall(r"load_sentences\([^)]*\)", code)
    opens = re.findall(r"open\([^)]*\)", code)
    print(script)
    for c in calls:
        print("   ", c)
    for o in opens:
        print("    other file:", o)
    print("    mentions 'valid':", "valid" in code, "| mentions 'test':", "test" in code)

# 2. Is balanced.txt the same sentences as the training files?
print("=== 2. balanced.txt vs train ===")
train = []
for lang in config["languages"]:
    train += load_sentences(config["data_dir"], lang, "train")
with open(config["tokenizer_corpus"], encoding="utf-8") as f:
    balanced = f.read().split("\n")
if balanced[-1] == "":
    balanced = balanced[:-1]
print("train sentences:", len(train), "| balanced sentences:", len(balanced))
print("same sentences (ignoring order):", sorted(train) == sorted(balanced))