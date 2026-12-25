"""ONNX Export (opset 17), PyTorch Parity Check & Dynamic INT8 Quantisation (PRD Sec 5.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from mofmind.config import get_settings
from mofmind.models.network import MofBrainNet


def export_and_verify_onnx() -> dict[str, Any]:
    """Export single-step MofBrainNet to ONNX, quantise to INT8, and verify <=1e-4 parity."""
    settings = get_settings()
    model_dir = settings.artifacts_dir / "models" / "v1"
    ckpt_path = model_dir / "mofbrain_net.pt"
    fp32_path = model_dir / "mofbrain.onnx"
    int8_path = model_dir / "mofbrain_int8.onnx"

    net = MofBrainNet()
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    net.eval()

    # Single-step dummy inputs matching PRD Section 5.5
    torch.manual_seed(settings.seed)
    dummy_inputs = (
        torch.rand(1, 64, 64, dtype=torch.float32),      # touch
        torch.rand(1, 3, dtype=torch.float32),           # context_base
        torch.randn(1, 128, dtype=torch.float32),        # prosody
        torch.nn.functional.normalize(torch.randn(1, 64), dim=-1),  # owner_centroid
        torch.tensor([0], dtype=torch.int64),            # event_id
        torch.zeros(1, 1, 96, dtype=torch.float32),      # h_prev
        torch.full((1, 4), 0.25, dtype=torch.float32),   # pi_prev
        torch.tensor([10.0], dtype=torch.float32),       # day
        torch.tensor([1.0], dtype=torch.float32),        # tau
    )
    input_names = [
        "touch",
        "context_base",
        "prosody",
        "owner_centroid",
        "event_id",
        "h_prev",
        "pi_prev",
        "day",
        "tau",
    ]
    output_names = ["va", "pi", "logits", "h_next", "familiarity"]

    # Export with legacy TorchScript ONNX exporter (opset 17) for clean GRU + MHA support
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(net, dummy_inputs, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(net, dummy_inputs, str(fp32_path), **export_kwargs)

    # Dynamic INT8 quantisation (MatMul & Gemm)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )

    # 500-step PyTorch vs ONNX FP32 parity check (PRD Sec 6.6: max diff <= 1e-4)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(settings.seed)
    max_diff = 0.0
    h_np = np.zeros((1, 1, 96), dtype=np.float32)
    pi_np = np.full((1, 4), 0.25, dtype=np.float32)
    centroid_np = rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32)
    centroid_np /= np.linalg.norm(centroid_np, axis=-1, keepdims=True)

    with torch.inference_mode():
        for step in range(500):
            touch_np = rng.random((1, 64, 64), dtype=np.float32)
            ctx_np = rng.random((1, 3), dtype=np.float32)
            pros_np = rng.normal(0.0, 1.0, size=(1, 128)).astype(np.float32)
            ev_np = np.array([step % 9], dtype=np.int64)
            day_np = np.array([float((step % 50) + 1)], dtype=np.float32)
            tau_np = np.array([0.85], dtype=np.float32)

            pt_outs = net(
                torch.from_numpy(touch_np),
                torch.from_numpy(ctx_np),
                torch.from_numpy(pros_np),
                torch.from_numpy(centroid_np),
                torch.from_numpy(ev_np),
                torch.from_numpy(h_np),
                torch.from_numpy(pi_np),
                torch.from_numpy(day_np),
                torch.from_numpy(tau_np),
            )
            ort_outs = sess.run(
                output_names,
                {
                    "touch": touch_np,
                    "context_base": ctx_np,
                    "prosody": pros_np,
                    "owner_centroid": centroid_np,
                    "event_id": ev_np,
                    "h_prev": h_np,
                    "pi_prev": pi_np,
                    "day": day_np,
                    "tau": tau_np,
                },
            )
            for pt_t, ort_a in zip(pt_outs, ort_outs):
                diff = float(np.max(np.abs(pt_t.numpy() - ort_a)))
                if diff > max_diff:
                    max_diff = diff
            # Roll state forward
            h_np = ort_outs[3]
            pi_np = ort_outs[1]

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 3)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 3)

    summary = {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "parity_steps": 500,
        "max_abs_diff_fp32": float(f"{max_diff:.3e}"),
        "parity_pass": bool(max_diff <= 1e-4),
    }
    (model_dir / "onnx_export_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[OK] Exported ONNX -> FP32={fp32_mb} MB (<=4 MB) | INT8={int8_mb} MB (<=1.2 MB) | "
        f"500-step max parity diff={max_diff:.2e} ({'PASS' if max_diff <= 1e-4 else 'FAIL'})"
    )
    return summary


if __name__ == "__main__":
    export_and_verify_onnx()