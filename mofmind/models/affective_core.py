"""Branch 2: Cross-Modal Affective Core (Conv1d + 4-Head Cross-Attention + GRU, PRD Sec 5.5)."""

from __future__ import annotations

import torch
import torch.nn as nn


class AffectiveCore(nn.Module):
    """Fuses [B, S, 64, 64] touch frames with [B, S, 4] context into 96-D GRU state."""

    def __init__(self, d_model: int = 64, gru_hidden: int = 96, n_events: int = 9) -> None:
        super().__init__()
        self.d_model = d_model
        self.gru_hidden = gru_hidden

        # Frame encoder: Conv1d(64 -> 64, k=5) x2 over 64 time steps
        self.touch_conv = nn.Sequential(
            nn.Conv1d(64, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 64, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        # 4 context tokens: {light, posture, familiarity, time-of-day} -> [B*S, 4, 64]
        self.ctx_projs = nn.ModuleList([nn.Linear(1, d_model) for _ in range(4)])

        # Multi-head cross-attention: query = touch tokens, key/value = context tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=4, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.event_emb = nn.Embedding(n_events, d_model)

        # Episode sequence GRU
        self.gru = nn.GRU(input_size=d_model, hidden_size=gru_hidden, batch_first=True)

    def encode_touch_only(self, touch_frames: torch.Tensor) -> torch.Tensor:
        """Encode [N, 64, 64] touch frames -> [N, 64, d_model] tokens."""
        # Conv1d expects [N, C=64, L=64]
        x = touch_frames.transpose(1, 2)
        h = self.touch_conv(x).transpose(1, 2)
        return h + self.pos_emb

    def forward(
        self,
        touch_frames: torch.Tensor,
        context_vals: torch.Tensor,
        event_ids: torch.Tensor,
        h_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            touch_frames: [B, S, 64, 64]
            context_vals: [B, S, 4] (light_norm, posture_norm, familiarity, time_norm)
            event_ids: [B, S] int64
            h_prev: [1, B, 96] optional initial GRU hidden state
        Returns:
            h_seq [B, S, 96], h_last [1, B, 96], touch_pooled [B, S, 64]
        """
        B, S, T, C = touch_frames.shape
        t_flat = touch_frames.reshape(B * S, T, C)
        touch_tokens = self.encode_touch_only(t_flat)  # [B*S, 64, 64]
        touch_pooled = touch_tokens.mean(dim=1)  # [B*S, 64]

        c_flat = context_vals.reshape(B * S, 4)
        ctx_tokens = torch.stack(
            [proj(c_flat[:, i : i + 1]) for i, proj in enumerate(self.ctx_projs)],
            dim=1,
        )  # [B*S, 4, 64]

        attn_out, _ = self.cross_attn(
            query=touch_tokens, key=ctx_tokens, value=ctx_tokens, need_weights=False
        )
        fused = self.norm(touch_tokens + attn_out).mean(dim=1)  # [B*S, 64]
        ep_emb = fused.reshape(B, S, self.d_model) + self.event_emb(event_ids)

        h_seq, h_last = self.gru(ep_emb, h_prev)
        return h_seq, h_last, touch_pooled.reshape(B, S, self.d_model)