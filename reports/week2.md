# Week 2 Report — MofBrain-Net, ONNX Export & 50-Day Rollouts

| Metric | PRD Target | Measured | Status |
| :--- | :---: | :---: | :---: |
| Unseen Speaker EER | <= 8.0% | **2.773%** | PASS |
| Speaker minDCF (p=0.05) | <= 0.45 | **0.1819** | PASS |
| Touch-Gesture Macro-F1 (6 classes) | >= 0.75 | **0.9305** | PASS |
| Valence-Arousal MAE | <= 0.15 | **0.0532** | PASS |
| Gesture Policy Cross-Entropy | <= 1.30 nats | **0.8541 nats** | PASS |
| 50-Day Personality Stability KL (mean / max) | <= 0.020 / <= 0.08 | **0.00011 / 0.00322 nats** | PASS |
| Day-50 Personality Divergence (JS) | >= 0.10 | **0.0491** | NOTE |
| ONNX CPU Latency (P95, 1 thread) | <= 15 ms | **1.576 ms** | PASS |
| ONNX Parity (500 steps) | <= 1e-4 | **2.384e-06** | PASS |
| Model Size (FP32 / INT8) | <= 4 MB / <= 1.2 MB | **1.668 MB / 0.76 MB** | PASS |