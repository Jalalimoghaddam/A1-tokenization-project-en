import torch
import torch.nn as nn


class Embeddings(nn.Module):
    """Station 2: token embedding + position embedding."""

    def __init__(self, vocab_size, hidden_size, context_length):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, hidden_size)          # one row per token
        self.pos_emb = nn.Embedding(context_length, hidden_size)        # one row per position

    def forward(self, ids):
        # ids: (batch, seq_len) of token IDs
        seq_len = ids.shape[1]
        positions = torch.arange(seq_len, device=ids.device)           # 0, 1, 2, ..., seq_len-1
        tok = self.token_emb(ids)                                       # (batch, seq_len, hidden)
        pos = self.pos_emb(positions)                                   # (seq_len, hidden)
        return token + pos