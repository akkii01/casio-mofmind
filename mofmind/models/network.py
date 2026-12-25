"""Unified MofBrain-Net (Branch 1 + Branch 2 + 3 Heads) & Single-Step ONNX Wrapper."""

from __future__ import annotations

import torch
import torch.nn as nn

from mofmind.models.affective_core import AffectiveCore
from mofmind.models.heads import MofBrainHeads
from mofmind.models.prosody_encoder import ProsodyEncoder


class MofBrainNet(nn.Module):
    """Full multimodal affective neural network (~0.45M params)."""

    def __init__(self) -> None:
        super().__init__()
        self.prosody_encoder = ProsodyEncoder(in_dim=128, hidden_dim=256, out_dim=64)
        self.affective_core = AffectiveCore(d_model=64, gru_hidden=96, n_events=9)
        self.heads = MofBrainHeads(gru_hidden=96, touch_dim=64, n_gestures=12)

    def forward_sequence(
        self,
        touch_frames: torch.Tensor,
        context_vals: torch.Tensor,
        event_ids: torch.Tensor,
        pi_prev: torch.Tensor,
        day: torch.Tensor,
        tau: torch.Tensor,
        h_prev: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_seq, h_last, touch_pooled = self.affective_core(
            touch_frames, context_vals, event_ids, h_prev
        )
        out = self.heads(h_seq, touch_pooled, pi_prev, day, tau)
        out["h_last"] = h_last
        return out

    def forward(
        self,
        touch: torch.Tensor,
        context_base: torch.Tensor,
        prosody: torch.Tensor,
        owner_centroid: torch.Tensor,
        event_id: torch.Tensor,
        h_prev: torch.Tensor,
        pi_prev: torch.Tensor,
        day: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward for ONNX export (PRD Sec 5.5).
        Inputs:
            touch: [1, 64, 64]
            context_base: [1, 3] (light_norm, posture_norm, time_norm)
            prosody: [1, 128]
            owner_centroid: [1, 64]
            event_id: [1] int64
            h_prev: [1, 1, 96]
            pi_prev: [1, 4]
            day: [1] float32
            tau: [1] float32
        Returns:
            (va [1,2], pi [1,4], logits [1,12], h_next [1,1,96], familiarity [1,1])
        """
        z = self.prosody_encoder(prosody)  # [1, 64]
        familiarity = (z * owner_centroid).sum(dim=-1, keepdim=True)  # [1, 1]
        # Assemble [1, 1, 4] context = {light, posture, familiarity, time}
        ctx = torch.cat(
            [context_base[:, 0:2], familiarity, context_base[:, 2:3]], dim=-1
        ).unsqueeze(1)
        out = self.forward_sequence(
            touch_frames=touch.unsqueeze(1),
            context_vals=ctx,
            event_ids=event_id.unsqueeze(1),
            pi_prev=pi_prev,
            day=day.unsqueeze(1),
            tau=tau.view(1, 1, 1),
            h_prev=h_prev,
        )
        return (
            out["va"][:, 0, :],
            out["pi"][:, 0, :],
            out["logits"][:, 0, :],
            out["h_last"],
            familiarity,
        )