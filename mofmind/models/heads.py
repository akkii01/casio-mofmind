"""MofBrain-Net Prediction Heads: Emotion VA, Gated Personality, Policy & Tactile (PRD Sec 5.5)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MofBrainHeads(nn.Module):
    """Multi-task heads driven by 96-D GRU hidden state + 64-D touch embedding."""

    def __init__(self, gru_hidden: int = 96, touch_dim: int = 64, n_gestures: int = 12) -> None:
        super().__init__()
        self.emotion_head = nn.Linear(gru_hidden, 2)
        self.persona_gate = nn.Linear(gru_hidden, 1)
        self.persona_target = nn.Linear(gru_hidden, 4)
        self.policy_head = nn.Linear(gru_hidden + 2 + 4, n_gestures)
        self.tactile_head = nn.Linear(touch_dim, 6)

    def forward(
        self,
        h_seq: torch.Tensor,
        touch_pooled: torch.Tensor,
        pi_prev: torch.Tensor,
        day: torch.Tensor,
        tau: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            h_seq: [B, S, 96]
            touch_pooled: [B, S, 64]
            pi_prev: [B, 4] initial personality simplex
            day: [B, S] float day index (1..50)
            tau: [B, S, 1] or scalar temperature
        """
        va = torch.tanh(self.emotion_head(h_seq))  # [B, S, 2]
        tactile_logits = self.tactile_head(touch_pooled)  # [B, S, 6]

        # Age-shrinking personality gate: g_max(day) = 0.08 * exp(-day / 30)
        B, S, _ = h_seq.shape
        g_raw = torch.sigmoid(self.persona_gate(h_seq))  # [B, S, 1]
        g_max = 0.08 * torch.exp(-day.unsqueeze(-1) / 30.0)
        g = g_raw * g_max
        pi_cand = F.softmax(self.persona_target(h_seq), dim=-1)  # [B, S, 4]

        pi_steps: list[torch.Tensor] = []
        curr_pi = pi_prev
        for t in range(S):
            curr_pi = (1.0 - g[:, t, :]) * curr_pi + g[:, t, :] * pi_cand[:, t, :]
            curr_pi = curr_pi / curr_pi.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pi_steps.append(curr_pi)
        pi_seq = torch.stack(pi_steps, dim=1)  # [B, S, 4]

        pol_in = torch.cat([h_seq, va, pi_seq], dim=-1)
        logits = self.policy_head(pol_in) / tau.clamp(min=0.5, max=1.5)
        return {
            "va": va,
            "pi": pi_seq,
            "logits": logits,
            "tactile_logits": tactile_logits,
        }