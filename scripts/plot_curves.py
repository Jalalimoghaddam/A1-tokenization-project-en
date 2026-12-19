"""Task 46: learning curves (train and validation loss vs. number of updates)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")            # draw to a file; the server has no screen
import matplotlib.pyplot as plt

RUNS = [("char", "character"), ("bpe_small", "small BPE"), ("bpe_large", "large BPE")]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (run, title) in zip(axes, RUNS):
    with open(os.path.join("outputs", "runs", run, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    updates = [int(r["updates"]) for r in rows]
    ax.plot(updates, [float(r["train_loss"]) for r in rows], marker="o", label="train (epoch average)")
    ax.plot(updates, [float(r["valid_loss"]) for r in rows], marker="s", label="validation")
    ax.set_title(title)
    ax.set_xlabel("number of updates")
    ax.set_ylabel("loss per token")
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle("Learning curves (loss per token is NOT comparable across tokenizers)")
fig.tight_layout()
os.makedirs("outputs/figures", exist_ok=True)
fig.savefig("outputs/figures/learning_curves.png", dpi=150)
print("saved outputs/figures/learning_curves.png")