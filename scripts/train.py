"""Task 41: train one language model with the locked config.

Example:  CUDA_VISIBLE_DEVICES=2 python3 -m scripts.train --tokenizer bpe_small
Test run: CUDA_VISIBLE_DEVICES=2 python3 -m scripts.train --tokenizer bpe_small --epochs 1 --max-train-sentences 2000
"""
import argparse
import csv
import json
import os
import time

import torch
import torch.nn.functional as F

from src.batching import encode_and_pack, PAD_ID
from src.data import load_sentences
from src.loss import make_inputs_and_targets, lm_loss
from src.model import LanguageModel
from src.seed import set_seed
from src.tokenizer_io import load_tokenizer, EOS_ID

parser = argparse.ArgumentParser()
parser.add_argument("--tokenizer", required=True, choices=["char", "bpe_small", "bpe_large"])
parser.add_argument("--epochs", type=int, default=None, help="override (only for test runs)")
parser.add_argument("--max-train-sentences", type=int, default=None, help="per language (only for test runs)")
parser.add_argument("--run-name", default=None)
args = parser.parse_args()

config = json.load(open("configs/base.json"))
m, t = config["model"], config["training"]
epochs = args.epochs or t["epochs"]
run_dir = os.path.join(config["output_dir"], "runs", args.run_name or args.tokenizer)
os.makedirs(run_dir, exist_ok=True)
set_seed(config["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(msg):
    print(msg)
    with open(os.path.join(run_dir, "log.txt"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ---------- 1. Data ----------
encode, vocab_size = load_tokenizer(args.tokenizer)
train_sents, valid_sents = [], []
for lang in config["languages"]:
    train_sents += load_sentences(config["data_dir"], lang, "train")[:args.max_train_sentences]
    valid_sents += load_sentences(config["data_dir"], lang, "valid")
train_chunks = encode_and_pack(train_sents, encode, EOS_ID)
valid_chunks = encode_and_pack(valid_sents, encode, EOS_ID)
log(f"device {device} | tokenizer {args.tokenizer} | vocab {vocab_size} | "
    f"train chunks {len(train_chunks)} | valid chunks {len(valid_chunks)}")

# ---------- 2. Model and optimizer ----------
model = LanguageModel(vocab_size, m["hidden_size"], m["n_layers"], m["n_heads"], m["ff_size"],
                      m["dropout"], m["context_length"], m["tie_weights"]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"])

# ---------- 3. Resume from a checkpoint if one exists ----------
ckpt_path = os.path.join(run_dir, "checkpoint.pt")
start_epoch, updates, best_valid = 1, 0, float("inf")
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_epoch, updates, best_valid = ckpt["epoch"] + 1, ckpt["updates"], ckpt["best_valid"]
    log(f"resumed after epoch {ckpt['epoch']} ({updates} updates)")

# save the exact config used for this run next to its results (decision from task 07)
with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump({**config, "tokenizer": args.tokenizer, "epochs_run": epochs}, f, indent=2)


# ---------- 4. Validation loss (average per target token, padding excluded) ----------
@torch.no_grad()
def validation_loss():
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(valid_chunks), t["batch_size"]):
        inputs, targets = make_inputs_and_targets(valid_chunks[i:i + t["batch_size"]].to(device))
        logits = model(inputs)
        total += F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1),
                                 ignore_index=PAD_ID, reduction="sum").item()
        count += (targets != PAD_ID).sum().item()
    model.train()
    return total / count


# ---------- 5. Training loop ----------
metrics_path = os.path.join(run_dir, "metrics.csv")
if not os.path.exists(metrics_path):
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "updates", "train_loss", "valid_loss", "lr", "seconds"])


model.train()
for epoch in range(start_epoch, epochs + 1):
    start = time.time()
    generator = torch.Generator().manual_seed(config["seed"] + epoch)    # same order per epoch, even after resume
    order = torch.randperm(len(train_chunks), generator=generator)       # shuffle
    epoch_loss, epoch_batches, window = 0.0, 0, []
    for i in range(0, len(order), t["batch_size"]):
        batch = train_chunks[order[i:i + t["batch_size"]]].to(device)
        inputs, targets = make_inputs_and_targets(batch)
        loss = lm_loss(model(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"])   # safety belt
        optimizer.step()
        updates += 1
        epoch_loss += loss.item()
        epoch_batches += 1
        window.append(loss.item())
        if updates % 100 == 0:
            log(f"  epoch {epoch} | update {updates} | train loss (last 100) {sum(window) / len(window):.4f}")
            window = []

    train_loss = epoch_loss / epoch_batches
    valid_loss = validation_loss()
    seconds = time.time() - start
    log(f"epoch {epoch} done | updates {updates} | train loss {train_loss:.4f} | "
        f"valid loss {valid_loss:.4f} | {seconds:.0f} s")
    with open(metrics_path, "a", newline="") as f:
        csv.writer(f).writerow([epoch, updates, round(train_loss, 4), round(valid_loss, 4),
                                t["learning_rate"], round(seconds)])

    # this epoch's model is the best so far -> keep it for evaluation
    if valid_loss < best_valid:
        best_valid = valid_loss
        torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
        log(f"  new best model (valid loss {valid_loss:.4f})")

    torch.save({"epoch": epoch, "updates": updates, "best_valid": best_valid,
                "model": model.state_dict(), "optimizer": optimizer.state_dict()}, ckpt_path)

log("training finished")