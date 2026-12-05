"""Task 33: test that the causal mask hides future tokens."""
import json

import torch

from src.model import Embeddings, CausalSelfAttention
from src.seed import set_seed

config = json.load(open("configs/base.json"))
set_seed(config["seed"])
m = config["model"]

emb = Embeddings(2000, m["hidden_size"], m["context_length"])
attn = CausalSelfAttention(m["hidden_size"], m["n_heads"], m["dropout"])
emb.eval()
attn.eval()          # turn off dropout, so the comparison is exact

A = torch.tensor([[10, 20, 30, 40]])   # "the cat sat on"
B = torch.tensor([[10, 20, 30, 99]])   # "the cat sat dog"  (only the last token differs)

with torch.no_grad():
	for use_mask in [True, False]:
		out_a, weights = attn(emb(A), use_mask)
		out_b, _ = attn(emb(B), use_mask)
		print("=== mask ON ===" if use_mask else "=== mask OFF (control) ===")
		for pos in range(4):
			same = torch.allclose(out_a[0, pos], out_b[0, pos])
			print(f"  position {pos}: output {'SAME' if same else 'DIFFERENT'}")
		print("  attention weights (sentence A, average over heads):")
		print((weights[0] * 100).round().int())

print("Done.")
