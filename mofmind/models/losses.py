"""Multi-task losses: Online Semi-Hard Triplet, KL Budget & Reward-Weighted CE (PRD Sec 5)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def online_semi_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.3,
) -> tuple[torch.Tensor, float]:
    """Batch-all / semi-hard triplet loss on L2-normalised embeddings + collapse cosine check."""
    # Pairwise Euclidean distance matrix [B, B]
    dist = torch.cdist(embeddings, embeddings, p=2.0)
    B = embeddings.size(0)
    eye = torch.eye(B, dtype=torch.bool, device=embeddings.device)

    same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos_mask = same_label & (~eye)
    neg_mask = ~same_label

    # Collapse monitor: mean off-diagonal cosine similarity
    sim = embeddings @ embeddings.T
    mean_cos = float(sim[~eye].mean().item()) if B > 1 else 0.0

    # Broadcast [B, B, B]: (a, p, n)
    d_ap = dist.unsqueeze(2)
    d_an = dist.unsqueeze(1)
    triplet_loss = F.relu(d_ap - d_an + margin)

    valid = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)
    # Focus on active (semi-hard + hard) triplets
    active = valid & (triplet_loss > 1e-6)
    if active.any():
        loss = triplet_loss[active].mean()
    elif valid.any():
        loss = triplet_loss[valid].mean()
    else:
        loss = embeddings.sum() * 0.0
    return loss, mean_cos


def kl_budget_loss(
    p_curr: torch.Tensor,
    p_prev: torch.Tensor,
    kappa: float = 0.02,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KL(P_t || P_{t-1}) penalty charged only above budget kappa (PRD Sec 5.4)."""
    p = p_curr.clamp(min=eps, max=1.0)
    q = p_prev.clamp(min=eps, max=1.0)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    kl = (p * torch.log(p / q)).sum(dim=-1)
    penalty = F.relu(kl - kappa).mean()
    return penalty, kl.mean()


def reward_weighted_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    rewards: torch.Tensor,
    eta: float = 0.5,
) -> torch.Tensor:
    """Reward-weighted cross-entropy: w_n = exp(r_n / eta) / mean(exp(r / eta))."""
    ce_per = F.cross_entropy(logits, targets, reduction="none")
    w = torch.exp((rewards / eta).clamp(-4.0, 4.0))
    w = w / w.mean().clamp(min=1e-6)
    return (w * ce_per).mean()