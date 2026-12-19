"""Task 36: shift targets and check that padding is excluded from the loss."""
import json

import torch

from src.model import LanguageModel
from src.loss import make_inputs_and_targets, lm_loss
from src.seed import set_seed

config = json.load(open("configs/base.json"))
set_seed(config["seed"])
m = config["model"]
model = LanguageModel(2000, m["hidden_size"], m["n_layers"], m["n_heads"],
                      m["ff_size"], m["dropout"], m["context_length"])
model.eval()

# 1. Shift: a chunk of 5 tokens -> 4 inputs and 4 targets
chunk = torch.tensor([[11, 22, 33, 44, 55]])
inputs, targets = make_inputs_and_targets(chunk)
print("1. chunk  ", chunk.tolist())
print("   inputs ", inputs.tolist())
print("   targets", targets.tolist())

# 2. Loss is a normal number for an untrained model
with torch.no_grad():
    loss = lm_loss(model(inputs), targets)
print("2. loss (untrained, vocab 2000):", round(loss.item(), 3),
      "| random guessing would be ln(2000) =", round(torch.log(torch.tensor(2000.)).item(), 3))

# 3. Padding is ignored: changing what follows PAD must not change the loss
a = torch.tensor([[11, 22, 33, 0, 0]])     # last real target is 33, then PAD
b = torch.tensor([[11, 22, 33, 0, 0]])
with torch.no_grad():
    ia, ta = make_inputs_and_targets(a)
    loss_a = lm_loss(model(ia), ta)
    # same real targets, but we only keep the first 2 positions (no PAD at all)
    loss_real_only = lm_loss(model(ia)[:, :2], ta[:, :2])
print("3. loss with PAD targets:", round(loss_a.item(), 4),
      "| loss on real targets only:", round(loss_real_only.item(), 4),
      "| equal:", torch.allclose(loss_a, loss_real_only))