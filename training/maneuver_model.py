"""The sequence detector in torch: a small pre-norm transformer over TLE steps
with a learned relative-position bias. `backend/app/ml/maneuver_seq.py` mirrors
this forward pass in numpy, so keep the two in step."""
from __future__ import annotations

import torch
from torch import nn

from app.ml.maneuver_features import N_INPUTS, RESIDUALS, WINDOW


class Block(nn.Module):
    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.rel = nn.Parameter(torch.zeros(heads, 2 * WINDOW - 1))
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        i = torch.arange(n, device=x.device)
        att = q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5 + self.rel[:, i[None] - i[:, None] + WINDOW - 1]
        att = att.masked_fill(pad[:, None, None], -1e9).softmax(-1)
        x = x + self.drop(self.out((att @ v).transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.f2(nn.functional.relu(self.f1(self.n2(x)))))


class SeqDetector(nn.Module):
    """[B,n,N_INPUTS], pad [B,n] (True = padding) -> one logit per step."""

    def __init__(self, d: int = 48, layers: int = 3, heads: int = 4, drop: float = 0.15):
        super().__init__()
        self.cfg = {"d": d, "layers": layers, "heads": heads}
        self.inp = nn.Linear(N_INPUTS, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 1)
        self.mask_token = nn.Parameter(torch.zeros(d))           # pretraining only
        self.recon = nn.Linear(d, 2 * len(RESIDUALS))            # pretraining only
        nn.init.constant_(self.head.bias, -3.0)

    def encode(self, x, pad, masked=None):
        if masked is not None:   # hide the residuals, keep the time gap and the orbit
            k = 2 * len(RESIDUALS)
            x = torch.cat([x[..., :k] * ~masked[..., None], x[..., k:]], -1)
        h = self.inp(x)
        if masked is not None:
            h = h + masked[..., None] * self.mask_token
        for b in self.blocks:
            h = b(h, pad)
        return self.norm(h)

    def forward(self, x, pad):
        return self.head(self.encode(x, pad))[..., 0]


def burn_loss(logit, group, pad):
    """Every quiet step is a negative; a burn needs *some* step of its group to
    fire (noisy-or), because a TLE shows a burn up to two days late."""
    quiet = (group == -1) & ~pad
    loss = nn.functional.softplus(logit)[quiet].sum()
    g = (group >= 0) & ~pad
    if g.any():
        row = torch.arange(len(group), device=group.device)[:, None].expand_as(group)
        _, idx = torch.unique(row[g] * 100000 + group[g], return_inverse=True)
        log_none = torch.zeros(int(idx.max()) + 1, device=logit.device).index_add(
            0, idx, -nn.functional.softplus(logit[g]))
        loss = loss - torch.log(-torch.expm1(log_none.clamp(max=-1e-7))).sum()
    return loss / (quiet.sum() + g.sum()).clamp(min=1)
