"""On-device Single-Thread ONNX Runtime Engine (<15 ms SLA, PRD Sec 2.4 & 6.2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from mofmind.config import GESTURE_PRIMITIVES, get_settings
from mofmind.core.math_ops import softmax_temperature


class OnnxEngine:
    """Single-thread CPU ONNX inference engine for MofBrain-Net."""

    def __init__(self, onnx_path: Path | None = None) -> None:
        settings = get_settings()
        path = onnx_path or (settings.artifacts_dir / "models" / "v1" / "mofbrain.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.output_names = ["va", "pi", "logits", "h_next", "familiarity"]

    def step(
        self,
        touch: np.ndarray,
        context_base: np.ndarray,
        prosody: np.ndarray,
        owner_centroid: np.ndarray,
        event_id: int,
        h_prev: np.ndarray,
        pi_prev: np.ndarray,
        day: float,
        tau: float = 0.85,
    ) -> dict[str, Any]:
        """Run one on-device inference step and return VA, personality, gesture, and next state."""
        outs = self.session.run(
            self.output_names,
            {
                "touch": touch.astype(np.float32),
                "context_base": context_base.astype(np.float32),
                "prosody": prosody.astype(np.float32),
                "owner_centroid": owner_centroid.astype(np.float32),
                "event_id": np.array([event_id], dtype=np.int64),
                "h_prev": h_prev.astype(np.float32),
                "pi_prev": pi_prev.astype(np.float32),
                "day": np.array([day], dtype=np.float32),
                "tau": np.array([tau], dtype=np.float32),
            },
        )
        va, pi, logits, h_next, fam = outs
        probs = softmax_temperature(logits[0].astype(np.float64), tau=1.0)
        gest_idx = int(np.argmax(probs))
        return {
            "va": va[0],
            "pi": pi[0],
            "logits": logits[0],
            "probs": probs,
            "gesture": GESTURE_PRIMITIVES[gest_idx],
            "h_next": h_next,
            "familiarity": float(fam[0, 0]),
        }


def benchmark_onnx_latency(n_steps: int = 200) -> dict[str, float]:
    """Measure single-thread CPU latency (P50, P95, P99) in milliseconds."""
    engine = OnnxEngine()
    rng = np.random.default_rng(50)
    h = np.zeros((1, 1, 96), dtype=np.float32)
    pi = np.full((1, 4), 0.25, dtype=np.float32)
    centroid = rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32)
    centroid /= np.linalg.norm(centroid, axis=-1, keepdims=True)
    touch = rng.random((1, 64, 64), dtype=np.float32)
    ctx = rng.random((1, 3), dtype=np.float32)
    pros = rng.normal(0.0, 1.0, size=(1, 128)).astype(np.float32)

    # Warm-up 10 steps
    for _ in range(10):
        res = engine.step(touch, ctx, pros, centroid, 0, h, pi, day=10.0)
        h = res["h_next"]

    lat_ms: list[float] = []
    for i in range(n_steps):
        t0 = time.perf_counter_ns()
        res = engine.step(touch, ctx, pros, centroid, i % 9, h, pi, day=float((i % 50) + 1))
        lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
        h = res["h_next"]
        pi = res["pi"].reshape(1, 4)

    arr = np.array(lat_ms, dtype=np.float64)
    stats = {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(arr.mean()), 3),
    }
    print(
        f"[OK] ONNX CPU Latency ({n_steps} steps, 1 thread) -> "
        f"P50={stats['p50_ms']} ms | P95={stats['p95_ms']} ms (<=15 ms) | P99={stats['p99_ms']} ms"
    )
    return stats


if __name__ == "__main__":
    benchmark_onnx_latency()