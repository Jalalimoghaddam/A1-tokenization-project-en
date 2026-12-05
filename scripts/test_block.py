"""Task 34: forward test for a full decoder block."""
import json

import torch

from src.model import Embeddings, DecoderBlock
from src.seed import set_seed

config = json.load(open("configs/base.json"))
set_seed(config["seed"])
m = config["model"]

emb = Embeddings(2000, m["hidden_size"], m["context_length"])
blocks = torch.nn.Sequential(*[DecoderBlock(m["hidden_size"], m["n_heads"], m["ff_size"], m["dropout"])
                               for _ in range(m["n_layers"])])

# 1. Shape: the block must keep (batch, seq_len, 256)
for shape in [(2, 5), (2, m["context_length"])]:
    ids = torch.randint(0, 2000, shape)
    out = blocks(emb(ids))
    print("1. shape | input", shape, "-> output", tuple(out.shape))
    assert out.shape == (*shape, m["hidden_size"])

# 2. Dropout: ON in training mode (two runs differ), OFF in eval mode (two runs equal)
ids = torch.randint(0, 2000, (1, 5))
blocks.train()
print("2. train mode, two runs equal:", torch.allclose(blocks(emb(ids)), blocks(emb(ids))))
blocks.eval()
print("2. eval mode,  two runs equal:", torch.allclose(blocks(emb(ids)), blocks(emb(ids))))

# 3. The causal mask still works through 2 full blocks
A = torch.tensor([[10, 20, 30, 40]])
B = torch.tensor([[10, 20, 30, 99]])
with torch.no_grad():
    out_a, out_b = blocks(emb(A)), blocks(emb(B))
for pos in range(4):
    same = torch.allclose(out_a[0, pos], out_b[0, pos])
    print(f"3. position {pos}: {'SAME' if same else 'DIFFERENT'}")

print("Done.")