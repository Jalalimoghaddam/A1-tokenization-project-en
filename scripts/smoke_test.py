"""Task 39: short GPU smoke test (small BPE, small data sample, 100 updates)."""
import json
import time

import torch
from tokenizers import Tokenizer

from src.batching import encode_and_pack
from src.data import load_sentences
from src.loss import make_inputs_and_targets, lm_loss
from src.model import LanguageModel
from src.seed import set_seed

config = json.load(open("configs/base.json"))
set_seed(config["seed"])
m = config["model"]

# 1. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "no GPU")

# 2. A small sample of training data, packed into 257-token chunks
tok = Tokenizer.from_file("outputs/tokenizers/bpe_small.json")
sentences = []
for lang in config["languages"]:
    sentences += load_sentences(config["data_dir"], lang, "train")[:1000]
chunks = encode_and_pack(sentences, lambda s: tok.encode(s).ids, eos_id=2)
print("chunks:", tuple(chunks.shape))

# 3. Model and optimizer on the GPU
model = LanguageModel(tok.get_vocab_size(), m["hidden_size"], m["n_layers"], m["n_heads"],
                      m["ff_size"], m["dropout"], m["context_length"], m["tie_weights"]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# 4. 100 training updates
model.train()
start = time.time()
for step in range(1, 101):
    batch = chunks[torch.randint(0, len(chunks), (16,))].to(device)
    inputs, targets = make_inputs_and_targets(batch)
    loss = lm_loss(model(inputs), targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step == 1 or step % 10 == 0:
        print(f"step {step:>3} | loss {loss.item():.3f}")

print(f"time for 100 updates: {time.time() - start:.1f} s")
if device.type == "cuda":
    print(f"max GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")