"""NumPy Mathematical Prototypes: Hypersphere, Triplet, Softmax Tau, Homeostasis & KL (PRD Sec 5)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def l2_normalize(x: npt.NDArray[np.float64], eps: float = 1e-8) -> npt.NDArray[np.float64]:
    """Project vectors onto the unit hypersphere S^{d-1} safely (zero-vector safe)."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def triplet_margin_loss_np(
    anchor: npt.NDArray[np.float64],
    positive: npt.NDArray[np.float64],
    negative: npt.NDArray[np.float64],
    margin: float = 0.3,
) -> float:
    """L_triplet = mean(max(0, ||a-p||_2 - ||a-n||_2 + m))."""
    d_ap = np.linalg.norm(anchor - positive, axis=-1)
    d_an = np.linalg.norm(anchor - negative, axis=-1)
    return float(np.mean(np.maximum(0.0, d_ap - d_an + margin)))


def softmax_temperature(
    logits: npt.NDArray[np.float64], tau: float = 1.0
) -> npt.NDArray[np.float64]:
    """Numerically stable softmax(z / tau) supporting extreme tau -> 0+."""
    safe_tau = max(float(tau), 1e-6)
    scaled = logits / safe_tau
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def homeostasis_decay(
    e_curr: npt.NDArray[np.float64],
    attractor: npt.NDArray[np.float64],
    dt_min: float,
    tau_v: float = 20.0,
    tau_a: float = 6.0,
) -> npt.NDArray[np.float64]:
    """Exponential decay e(t+dt) = a(pi) + (e(t) - a(pi)) * exp(-dt / tau_e)."""
    dt = max(float(dt_min), 0.0)
    taus = np.array([tau_v, tau_a], dtype=np.float64)
    factor = np.exp(-dt / taus)
    return attractor + (e_curr - attractor) * factor


def kl_divergence_simplex(
    p_curr: npt.NDArray[np.float64], p_prev: npt.NDArray[np.float64], eps: float = 1e-6
) -> float:
    """KL(P_t || P_{t-1}) = sum_k P_t(k) * log(P_t(k) / P_{t-1}(k)), zero-safe."""
    p = np.clip(p_curr, eps, 1.0)
    q = np.clip(p_prev, eps, 1.0)
    p = p / np.sum(p)
    q = q / np.sum(q)
    return float(np.sum(p * np.log(p / q)))


def js_divergence_simplex(
    p: npt.NDArray[np.float64], q: npt.NDArray[np.float64], eps: float = 1e-6
) -> float:
    """Jensen-Shannon divergence between two personality distributions."""
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence_simplex(p, m, eps) + 0.5 * kl_divergence_simplex(q, m, eps)