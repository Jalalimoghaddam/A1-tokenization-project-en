"""Task 38: parameter counts for the three models (tied weights counted once)."""
import csv
import json
import os

from src.model import LanguageModel

config = json.load(open("configs/base.json"))
m = config["model"]
d = m["hidden_size"]

rows = []
for name, V in [("character", 9445), ("small BPE", 2000), ("large BPE", 10000)]:
    model = LanguageModel(V, d, m["n_layers"], m["n_heads"], m["ff_size"],
                          m["dropout"], m["context_length"], m["tie_weights"])
    total = sum(p.numel() for p in model.parameters())   # PyTorch counts shared weights once
    input_emb = model.embeddings.token_emb.weight.numel()          # V x 256
    output_bias = model.output.bias.numel()                         # V (own parameters)
    tied = model.output.weight is model.embeddings.token_emb.weight
    formula = V * (d + 1) + 1_645_568
    rows.append({
        "model": name,
        "vocab_size": V,
        "total_params": total,
        "input_embedding": input_emb,
        "output_layer_weight": "shared with input embedding" if tied else model.output.weight.numel(),
        "output_layer_bias": output_bias,
        "vocab_dependent_share_percent": round(100 * (input_emb + output_bias) / total, 1),
        "formula_matches": total == formula,
    })
    print(rows[-1])

os.makedirs("outputs/tables", exist_ok=True)
with open("outputs/tables/param_counts.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)