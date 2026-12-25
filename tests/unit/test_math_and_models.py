"""Unit tests for Section 5 Maths Prototypes & MofBrain-Net Tensor Shapes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mofmind.core.math_ops import (
    homeostasis_decay,
    kl_divergence_simplex,
    l2_normalize,
    softmax_temperature,
    triplet_margin_loss_np,
)
from mofmind.models.network import MofBrainNet


def test_l2_normalize_zero_vector_safe() -> None:
    """Zero vector must not produce NaN."""
    z = l2_normalize(np.zeros((2, 64), dtype=np.float64))
    assert np.isfinite(z).all()
    v = l2_normalize(np.array([[3.0, 4.0]], dtype=np.float64))
    assert np.allclose(np.linalg.norm(v, axis=-1), 1.0, atol=1e-6)


def test_triplet_loss_edge_cases() -> None:
    """Loss == 0 when d(a,n) >= d(a,p) + m; equals m when a == p == n."""
    a = np.array([[1.0, 0.0]], dtype=np.float64)
    p = np.array([[1.0, 0.0]], dtype=np.float64)
    n_far = np.array([[-1.0, 0.0]], dtype=np.float64)
    assert triplet_margin_loss_np(a, p, n_far, margin=0.3) == pytest.approx(0.0, abs=1e-7)
    assert triplet_margin_loss_np(a, a, a, margin=0.3) == pytest.approx(0.3, abs=1e-7)


def test_softmax_temperature_extremes() -> None:
    """Low tau -> near one-hot; high tau -> near uniform log(12); always sums to 1."""
    logits = np.linspace(-1.0, 2.0, 12, dtype=np.float64)
    p_sharp = softmax_temperature(logits, tau=0.05)
    p_flat = softmax_temperature(logits, tau=50.0)
    assert p_sharp.sum() == pytest.approx(1.0, abs=1e-6)
    assert p_flat.sum() == pytest.approx(1.0, abs=1e-6)
    assert p_sharp.max() > 0.99
    ent_flat = float(-np.sum(p_flat * np.log(p_flat)))
    assert ent_flat > 2.40  # approaches log(12) = 2.48


def test_homeostasis_decay_and_kl_zero_safe() -> None:
    """dt=0 unchanged; large dt -> attractor; KL(P||P)==0 and handles zeros safely."""
    e0 = np.array([0.8, 0.9], dtype=np.float64)
    att = np.array([0.2, 0.1], dtype=np.float64)
    assert np.allclose(homeostasis_decay(e0, att, dt_min=0.0), e0)
    assert np.allclose(homeostasis_decay(e0, att, dt_min=500.0), att, atol=1e-4)

    p = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float64)
    assert kl_divergence_simplex(p, p) == pytest.approx(0.0, abs=1e-6)


def test_mofbrain_net_single_step_shapes() -> None:
    """Verify PRD Section 5.5 ONNX single-step input/output tensor shapes."""
    net = MofBrainNet().eval()
    with torch.inference_mode():
        va, pi, logits, h_next, fam = net(
            torch.rand(1, 64, 64),
            torch.rand(1, 3),
            torch.randn(1, 128),
            torch.nn.functional.normalize(torch.randn(1, 64), dim=-1),
            torch.tensor([0], dtype=torch.int64),
            torch.zeros(1, 1, 96),
            torch.full((1, 4), 0.25),
            torch.tensor([12.0]),
            torch.tensor([0.85]),
        )
    assert va.shape == (1, 2)
    assert pi.shape == (1, 4)
    assert logits.shape == (1, 12)
    assert h_next.shape == (1, 1, 96)
    assert fam.shape == (1, 1)