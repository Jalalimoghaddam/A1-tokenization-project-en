"""Task 32: shape test for the embedding layer (station 2)."""
import json

import torch

from src.model import Embeddings
from src.seed import set_seed

config = json.load(open("configs/base.json"))
set_seed(config["seed"])
m = config["model"]

for name, vocab_size in [("character", 9445), ("small BPE", 2000), ("large BPE", 10000)]:
    emb = Embeddings(vocab_size, m["hidden_size"], m["context_length"])
    ids = torch.randint(0, vocab_size, (2, 5))                  # a fake batch: 2 chunks × 5 tokens
    out = emb(ids)
    print(name, "| input", tuple(ids.shape), "-> output", tuple(out.shape))
    assert out.shape == (2, 5, m["hidden_size"])

# The longest allowed chunk: context_length tokens
ids = torch.randint(0, 2000, (2, m["context_length"]))
print("full context | input", tuple(ids.shape), "-> output", tuple(emb(ids).shape))
print("All shape tests passed.")