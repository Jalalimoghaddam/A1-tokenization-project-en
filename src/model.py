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
        return tok + pos


class CausalSelfAttention(nn.Module):
    """Station 3 (part 1): multi-head self-attention with a causal mask."""

    def __init__(self, hidden_size, n_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, n_heads,
                                          dropout=dropout, batch_first=True)

    def forward(self, x, use_mask=True):
        # x: (batch, seq_len, hidden)
        seq_len = x.shape[1]
        # True above the diagonal = the ✗ cells (future tokens are hidden)
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
                          diagonal=1)
        out, weights = self.attn(x, x, x, attn_mask=mask if use_mask else None)
        return out, weights          # out: (batch, seq_len, hidden); weights: (batch, seq_len, seq_len)
