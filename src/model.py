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
class FeedForward(nn.Module):
    """Station 3 (part 2): each token 'thinks alone': 256 -> 1024 -> 256."""

    def __init__(self, hidden_size, ff_size, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, ff_size),    # expand: 256 -> 1024
            nn.GELU(),                          # a non-linear "bend"
            nn.Linear(ff_size, hidden_size),    # shrink back: 1024 -> 256
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    """One Transformer block: attention + feed-forward, each with LayerNorm and a residual."""

    def __init__(self, hidden_size, n_heads, ff_size, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = CausalSelfAttention(hidden_size, n_heads, dropout)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ff = FeedForward(hidden_size, ff_size, dropout)

    def forward(self, x):
        attn_out, _ = self.attn(self.norm1(x))
        x = x + self.drop(attn_out)        # residual 1: original + changes from attention
        x = x + self.ff(self.norm2(x))     # residual 2: original + changes from feed-forward
        return x
    
class LanguageModel(nn.Module):
    """The full decoder-only LM: stations 2, 3 and 4."""

    def __init__(self, vocab_size, hidden_size, n_layers, n_heads, ff_size, dropout,
                 context_length, tie_weights=True):
        super().__init__()
        self.embeddings = Embeddings(vocab_size, hidden_size, context_length)      # station 2
        self.blocks = nn.Sequential(*[DecoderBlock(hidden_size, n_heads, ff_size, dropout)
                                      for _ in range(n_layers)])                     # station 3
        self.norm = nn.LayerNorm(hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)                            # station 4
        if tie_weights:
            # one shared table: the output layer uses the input embedding table
            self.output.weight = self.embeddings.token_emb.weight

        if tie_weights:
            # one shared table: the output layer uses the input embedding table
            self.output.weight = self.embeddings.token_emb.weight
        # start embeddings with small numbers (std 0.02, as in GPT models)
        nn.init.normal_(self.embeddings.token_emb.weight, std=0.02)
        nn.init.normal_(self.embeddings.pos_emb.weight, std=0.02)

    def forward(self, ids):
        # ids: (batch, seq_len)  ->  logits: (batch, seq_len, vocab_size)
        x = self.embeddings(ids)
        x = self.blocks(x)
        x = self.norm(x)
        return self.output(x)