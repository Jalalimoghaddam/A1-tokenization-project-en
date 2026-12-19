import torch.nn.functional as F

PAD_ID = 0


def make_inputs_and_targets(chunk):
    """chunk: (batch, 257) token IDs -> inputs and targets, each (batch, 256)."""
    return chunk[:, :-1], chunk[:, 1:]


def lm_loss(logits, targets):
    """Average loss over all non-padding target positions."""
    # logits: (batch, seq_len, vocab_size); targets: (batch, seq_len)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           targets.reshape(-1),
                           ignore_index=PAD_ID)