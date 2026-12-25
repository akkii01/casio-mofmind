"""Latency SLA Test: Single-thread ONNX CPU step <= 15 ms (PRD Sec 2.4 & 6.5)."""

from __future__ import annotations

import numpy as np

from mofmind.core.decorators import latency_budget_ms
from mofmind.runtime.onnx_engine import OnnxEngine


def test_onnx_single_step_under_15ms_sla() -> None:
    engine = OnnxEngine()
    rng = np.random.default_rng(50)
    touch = rng.random((1, 64, 64), dtype=np.float32)
    ctx = rng.random((1, 3), dtype=np.float32)
    pros = rng.normal(0.0, 1.0, size=(1, 128)).astype(np.float32)
    cent = rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32)
    cent /= np.linalg.norm(cent, axis=-1, keepdims=True)
    h = np.zeros((1, 1, 96), dtype=np.float32)
    pi = np.full((1, 4), 0.25, dtype=np.float32)

    # Warm-up
    engine.step(touch, ctx, pros, cent, 0, h, pi, day=10.0)

    @latency_budget_ms(budget_ms=15.0, strict=True)
    def _timed_step() -> dict[str, object]:
        return engine.step(touch, ctx, pros, cent, 1, h, pi, day=11.0)

    res = _timed_step()
    assert "gesture" in res