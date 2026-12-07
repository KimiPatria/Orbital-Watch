"""The risk forecaster in torch: a causal transformer over an event's warnings.
backend/app/ml/risk_forecast.py mirrors this forward pass in numpy."""
from __future__ import annotations

import torch
from torch import nn

MAX_LEN = 32
QUANTILES = (0.1, 0.5, 0.9)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5
        future = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1)
        att = att.masked_fill(future | pad[:, None, None], -1e9).softmax(-1)
        x = x + self.drop(self.out((att @ v).transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.f2(nn.functional.relu(self.f1(self.n2(x)))))


class RiskNet(nn.Module):
    """[B,n,F] warnings (left-aligned, pad True after the end) -> per position:
    high-risk logit, and the 10/50/90% quantiles of the final risk / 10."""

    def __init__(self, n_in: int, d: int = 64, layers: int = 3, heads: int = 4, drop: float = 0.1):
        super().__init__()
        self.cfg = {"d": d, "layers": layers, "heads": heads}
        self.inp, self.pos = nn.Linear(n_in, d), nn.Embedding(MAX_LEN, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1 + len(QUANTILES))
        self.next = nn.Linear(d + 2, 2)       # pretraining: the next warning's risk and spread

    def encode(self, x, pad):
        h = self.inp(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            h = b(h, pad)
        return self.norm(h)

    @staticmethod
    def split(raw):
        """Logit, and quantiles made monotone by construction."""
        q = torch.cat([raw[..., 1:2], raw[..., 1:2] + torch.cumsum(nn.functional.softplus(raw[..., 2:]), -1)], -1)
        return raw[..., 0], q

    def forward(self, x, pad):
        return self.split(self.head(self.encode(x, pad)))


def pinball(q, y):
    taus = torch.tensor(QUANTILES, device=q.device)
    e = y[..., None] - q
    return torch.maximum(taus * e, (taus - 1) * e).sum(-1)
