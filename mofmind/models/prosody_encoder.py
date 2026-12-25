"""Branch 1: ProsodyEncoder mapping 128-D voice tone onto S^63 (PRD Sec 5.5)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ProsodyEncoder(nn.Module):
    """[B, 128] -> LayerNorm -> ResMLP(128->256->256) -> proj [B, 64] -> L2 norm on S^63."""

    def __init__(
        self, in_dim: int = 128, hidden_dim: int = 256, out_dim: int = 64, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = _ResMLPBlock(hidden_dim, dropout=dropout)
        self.block2 = _ResMLPBlock(hidden_dim, dropout=dropout)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.in_norm(x))
        h = self.block1(h)
        h = self.block2(h)
        z = self.out_proj(h)
        return F.normalize(z, p=2.0, dim=-1, eps=1e-8)