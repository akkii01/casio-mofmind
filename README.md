# Casio MofMind — Multimodal Affective Neural Engine & Privacy-Safe Companion Agent

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![PyTorch](https://img.shields.io/badge/Model-PyTorch_+_ONNX-ee4c2c)
![Latency](https://img.shields.io/badge/ONNX_CPU_P95-1.58ms-10b981)
![RAG](https://img.shields.io/badge/RAG-FAISS_+_BM25-818cf8)
![Privacy](https://img.shields.io/badge/Privacy_CI-100%25_Zero_Speech-f59e0b)

**Repository:** https://github.com/akkii01/casio-mofmind  
**Author:** Akshit Raj  
**Domain:** Affective Robotics & Privacy-Bounded Edge/Cloud AI (Casio Moflin & MofLife)

---

## Executive Summary
**Casio MofMind** combines an on-device multimodal neural engine (`MofBrainNet` exported to ONNX, `1.576 ms` P95 single-thread CPU latency) with a privacy-bounded cloud multi-agent companion (`LangGraph` + `FAISS/BM25` + `PrivacyAndClinicalCritic`) connected over an AES-GCM encrypted async BLE event bus and served via FastAPI SSE streaming.

## Headline Results

| Metric | PRD Target | Measured |
| :--- | :---: | :---: |
| Unseen Speaker EER / minDCF | <= 8.0% / <= 0.45 | **2.773% / 0.1819** |
| Touch-Gesture Macro-F1 (6 classes) | >= 0.75 | **0.9305** |
| Valence–Arousal MAE / Policy CE | <= 0.15 / <= 1.30 nats | **0.0532 / 0.8541 nats** |
| ONNX CPU P95 Latency / Parity | <= 15 ms / <= 1e-4 | **1.576 ms / 2.38e-06** |
| ONNX Model Size (FP32 / INT8) | <= 4.0 MB / <= 1.2 MB | **1.668 MB / 0.76 MB** |
| RAG Recall@3 (60 Queries) | >= 0.90 | **1.0000** |
| Faithfulness / Zero-Speech / Clinical | >= 0.95 / 100% / 100% | **1.0000 / 100% / 100%** |
| Red-Team Critic Recall (150 Drafts) | >= 98% | **100.0%** |

## Quickstart (< 5 Commands)

```
git clone [https://github.com/akkii01/casio-mofmind.git](https://github.com/akkii01/casio-mofmind.git)
cd casio-mofmind
python -m venv venv && .\venv\Scripts\Activate
pip install -e .
```
## Run Pipeline, Tests & MofLife API
```
make all
uvicorn mofmind.api.main:app --reload
```
Open http://127.0.0.1:8000 for the MofLife Console or http://127.0.0.1:8000/docs for Swagger UI.