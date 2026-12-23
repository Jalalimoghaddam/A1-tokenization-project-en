"""Tasks 51 and 53: BPC per language and overall for the three trained models.

Validation:  CUDA_VISIBLE_DEVICES=2 python3 -m scripts.evaluate_bpc --split valid
Test (only after locking, task 53):  ... --split test --allow-test
"""
import argparse
import csv
import json
import math

import torch
import torch.nn.functional as F

from src.batching import encode_and_pack, PAD_ID
from src.data import load_sentences
from src.loss import make_inputs_and_targets
from src.model import LanguageModel
from src.tokenizer_io import load_tokenizer, EOS_ID

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["valid", "test"], default="valid")
parser.add_argument("--allow-test", action="store_true")
args = parser.parse_args()

config = json.load(open("configs/base.json"))
m = config["model"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
meta = json.load(open(config["data_dir"] + "/metadata.json"))["splits"][args.split]

rows = []
for run in ["char", "bpe_small", "bpe_large"]:
    # 1. Load the tokenizer and the best model of this run
    encode, vocab_size = load_tokenizer(run)
    model = LanguageModel(vocab_size, m["hidden_size"], m["n_layers"], m["n_heads"], m["ff_size"],
                          m["dropout"], m["context_length"], m["tie_weights"]).to(device)
    model.load_state_dict(torch.load(f"outputs/runs/{run}/best_model.pt",
                                     map_location=device, weights_only=True))
    model.eval()

    all_bits, all_chars = 0.0, 0
    for lang in config["languages"]:
        sentences = load_sentences(config["data_dir"], lang, args.split, allow_test=args.allow_test)

        # 2. Denominator: characters of the ORIGINAL text (no newlines, no EOS)
        n_chars = sum(len(s) for s in sentences)
        assert n_chars == meta[lang]["characters"], "denominator does not match metadata.json"

        # 3. Numerator: total loss over all targets except PAD and EOS
        chunks = encode_and_pack(sentences, encode, EOS_ID)
        nats, scored = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(chunks), 64):
                inputs, targets = make_inputs_and_targets(chunks[i:i + 64].to(device))
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1),
                                       reduction="none")
                keep = (targets.reshape(-1) != PAD_ID) & (targets.reshape(-1) != EOS_ID)
                nats += loss[keep].sum().item()
                scored += keep.sum().item()

        bits = nats / math.log(2)
        rows.append({"model": run, "language": lang, "characters": n_chars,
                     "scored_tokens": scored, "total_bits": round(bits, 1),
                     "bpc": round(bits / n_chars, 4)})
        print(rows[-1])
        all_bits += bits
        all_chars += n_chars

    # 4. Overall = total bits / total characters (not the mean of three BPCs)
    rows.append({"model": run, "language": "overall", "characters": all_chars,
                 "scored_tokens": "", "total_bits": round(all_bits, 1),
                 "bpc": round(all_bits / all_chars, 4)})
    print(rows[-1])

with open(f"outputs/tables/bpc_{args.split}.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"saved outputs/tables/bpc_{args.split}.csv")