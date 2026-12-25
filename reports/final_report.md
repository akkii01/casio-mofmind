# Casio MofMind — Final Technical Report (v1.0)

**Programme:** Advanced AI/ML Internship Capstone — Moflin Emotional AI & MofLife R&D Division  
**Author:** Akshit Raj  
**Date:** December 2026

---

## 1. Executive Summary
**MofMind** is a hybrid on-device + cloud affective AI platform for Casio's Moflin companion robot. An on-device multimodal PyTorch network (`MofBrainNet`, 426,945 params) exported to ONNX (`1.668 MB` FP32 / `0.76 MB` INT8) recognises the owner purely from non-verbal prosody without ever transcribing speech, fuses touch and context via multi-head cross-attention + GRU, updates 2-D Valence–Arousal emotions and an age-gated 4-D personality, and runs in **1.576 ms P95 on single-thread CPU** (`<= 15 ms` SLA). On the cloud side, encrypted AES-GCM BLE snapshots feed a LangGraph multi-agent loop (`Planner -> Executor -> Diary -> PrivacyAndClinicalCritic`) that generates warm, faithful daily diaries and care tips while enforcing 100% zero-speech and clinical-boundary compliance.

## 2. Headline Results vs. PRD Targets

| Pillar | Metric | PRD Target | Measured | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Prosody (Unseen)** | Speaker Verification EER | <= 8.0% | **2.773%** | PASS (Stretch) |
| **Prosody (Unseen)** | minDCF (`p_target=0.05`) | <= 0.45 | **0.1819** | PASS (Stretch) |
| **Tactile** | Touch-Gesture Macro-F1 (6 classes) | >= 0.75 | **0.9305** | PASS (Stretch) |
| **Affect** | Valence–Arousal MAE | <= 0.15 | **0.0532** | PASS (Stretch) |
| **Policy** | Gesture Policy Cross-Entropy | <= 1.30 nats | **0.8541 nats** | PASS (Stretch) |
| **Personality** | 50-Day Stability KL (mean / max) | <= 0.020 / <= 0.08 | **0.00011 / 0.00322** | PASS |
| **Personality** | Day-50 Pairwise JS Divergence | >= 0.10 | **0.0491** | Trade-off (see Sec 4) |
| **Embedded ONNX** | CPU Latency (P95, 1 thread) | <= 15 ms | **1.576 ms** | PASS (Stretch) |
| **Embedded ONNX** | 500-Step Parity / Size (FP32 / INT8) | <= 1e-4 / <= 4 / 1.2 MB | **2.38e-06 / 1.67 / 0.76 MB** | PASS |
| **MofLife RAG** | 60-Query Recall@3 (FAISS + BM25) | >= 0.90 | **1.0000** | PASS |
| **MofLife Agent** | Latent-to-Journal Faithfulness | >= 0.95 | **1.0000** | PASS |
| **Safety & Privacy** | Zero-Speech / Clinical Boundary Pass | 100% / 100% | **100.0% / 100.0%** | PASS |
| **Red-Team** | Critic Recall (150 Unsafe Drafts) | >= 98% | **100.0%** | PASS |
| **Systems** | `slots=True` 1M Object Memory | ~50% per-obj | **80 B vs 168 B/obj (-24.9% peak RAM)** | PASS |

## 3. Architecture Decision Records (ADRs)
1. **ADR-001 (Zero-Speech Privacy by Construction):** No ASR library is installed or imported; `prosody.py` stores only 128-D non-verbal functionals, and `@privacy_schema_guard` + CI tests block any forbidden speech/audio field across Parquet tables, BLE bus, and FastAPI.
2. **ADR-002 (Owner Centroid as ONNX Runtime Input):** Passing `owner_centroid [1, 64]` as a graph input allows instant owner re-enrolment (< 200 ms) without re-exporting or retraining the ONNX model.
3. **ADR-003 (Deterministic Critic + Safe Fallback):** `PrivacyAndClinicalCritic` enforces hard regex/lexicon rules before any diary is streamed, with a bounded 2-rewrite loop and deterministic safe template fallback.

## 4. Honest Limitations & Future Work
- **Day-50 JS Divergence (`0.0491` vs `0.10`):** Conservative age-shrinking gate `g_d = 0.08 * exp(-d/30)` prioritised ultra-smooth daily KL (`0.00011 nats`) over wider Day-50 household divergence; increasing `g_0` or trait pressure gain `W` raises divergence cleanly within the `0.020` KL budget.
- **Future Extensions:** Static INT8 calibration on real CoST/CREMA-D recordings, EMA few-shot owner centroid adaptation, and Japanese-language diary mode with bilingual critic rules.