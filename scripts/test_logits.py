"""Task 35: the full model returns one score per vocabulary token."""
import json

import torch

from src.model import LanguageModel
from src.seed import set_seed

config = json.load(open("configs/base.json"))
set_seed(config["seed"])
m = config["model"]

for name, vocab_size in [("character", 9445), ("small BPE", 2000), ("large BPE", 10000)]:
    model = LanguageModel(vocab_size, m["hidden_size"], m["n_layers"], m["n_heads"],
                          m["ff_size"], m["dropout"], m["context_length"])
    model.eval()
    ids = torch.randint(0, vocab_size, (2, 5))
    with torch.no_grad():
        logits = model(ids)
    probs = torch.softmax(logits, dim=-1)                       # station 5
    print(f"{name:<10} | input {tuple(ids.shape)} -> logits {tuple(logits.shape)}"
          f" | probabilities sum to {probs[0, 0].sum().item():.4f}")
    assert logits.shape == (2, 5, vocab_size)

print("All logits tests passed.")