"""Spatio-temporal transformer in the style of STAEformer (Liu et al., CIKM 2023, https://arxiv.org/abs/2308.10425).

Written from the paper's text and equations only; the authors' code has no licence and was not used.

From the paper (Sections 3.1, 3.2 and 4.1): the input embedding (24), time-of-day embedding (24), day-of-week
embedding (24) and a learned embedding per (input step, sensor) (80) are concatenated to 152 features; then come
3 temporal and 3 spatial attention layers with 4 heads, residual connections and layer normalisation; one linear
layer maps all input steps of a sensor to the 12 forecast steps.

Not stated in the paper, so chosen here: feed-forward width 256, dropout 0.1, normalisation after the residual sum
(as in the original transformer), ReLU, and embeddings initialised from N(0, 0.02).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """Self-attention and feed-forward block over the second axis of (batch, tokens, dim)."""

    def __init__(self, dim, heads, ff_dim, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x):
        b, n, dim = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        a = self.out(a.transpose(1, 2).reshape(b, n, dim))
        x = self.norm1(x + F.dropout(a, self.dropout, self.training))
        return self.norm2(x + F.dropout(self.ff(x), self.dropout, self.training))


class STTransformer(nn.Module):
    def __init__(self, num_nodes, in_dim=1, out_dim=12, steps=12, embed_dim=24, adaptive_dim=80,
                 layers=3, heads=4, ff_dim=256, dropout=0.1, slots_per_day=288):
        super().__init__()
        dim = 3 * embed_dim + adaptive_dim
        self.input = nn.Linear(in_dim, embed_dim)
        self.time_of_day = nn.Embedding(slots_per_day, embed_dim)
        self.day_of_week = nn.Embedding(7, embed_dim)
        self.adaptive = nn.Parameter(torch.empty(steps, num_nodes, adaptive_dim))
        for w in (self.time_of_day.weight, self.day_of_week.weight, self.adaptive):
            nn.init.normal_(w, std=0.02)
        self.temporal = nn.ModuleList(AttentionLayer(dim, heads, ff_dim, dropout) for _ in range(layers))
        self.spatial = nn.ModuleList(AttentionLayer(dim, heads, ff_dim, dropout) for _ in range(layers))
        self.head = nn.Linear(steps * dim, out_dim)

    def forward(self, x, slot, day):
        """x: (B, T, N, in_dim); slot, day: (B, T) integers. Returns (B, N, out_dim)."""
        b, t, n, _ = x.shape
        calendar = torch.cat([self.time_of_day(slot), self.day_of_week(day)], -1)            # (B, T, 2E)
        h = torch.cat([self.input(x), calendar[:, :, None].expand(-1, -1, n, -1),
                       self.adaptive.expand(b, -1, -1, -1)], -1)                             # (B, T, N, D)
        h = h.transpose(1, 2).flatten(0, 1)                                                  # (B*N, T, D)
        for layer in self.temporal:
            h = layer(h)
        h = h.view(b, n, t, -1).transpose(1, 2).flatten(0, 1)                                # (B*T, N, D)
        for layer in self.spatial:
            h = layer(h)
        h = h.view(b, t, n, -1).transpose(1, 2).flatten(2)                                   # (B, N, T*D)
        with torch.autocast(h.device.type, enabled=False):     # 16-bit outputs would be rounded to about 0.1 mph
            return self.head(h.float())
