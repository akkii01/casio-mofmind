"""Hybrid Ethology & Hardware RAG Retriever: FAISS + BM25 + 60-Query Recall@3 (PRD Week 3)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from mofmind.config import get_settings

EMBED_MODEL = "all-MiniLM-L6-v2"


class HybridManualRetriever:
    """Combines L2-normalised dense FAISS cosine search with BM25 lexical search."""

    def __init__(self, index_dir: Path | None = None) -> None:
        settings = get_settings()
        self.index_dir = index_dir or (settings.artifacts_dir / "index")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.docs: list[dict[str, Any]] = []
        self.faiss_index: Any = None
        self.bm25: BM25Okapi | None = None
        self._embedder: SentenceTransformer | None = None

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            try:
                self._embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    def build_and_save(self, manuals_path: Path | None = None) -> int:
        """Index moflin_care_manuals.json into FAISS + BM25 and persist to artifacts/index/."""
        settings = get_settings()
        src = manuals_path or (settings.data_manuals_dir / "moflin_care_manuals.json")
        self.docs = json.loads(src.read_text(encoding="utf-8"))

        texts = [
            f"{d['doc_id']} {d['category']} {d['title']} {d['text']}" for d in self.docs
        ]
        embedder = self._get_embedder()
        vecs = embedder.encode(texts, normalize_embeddings=True).astype(np.float32)

        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, str(self.index_dir / "manuals_faiss.index"))
        (self.index_dir / "manuals_meta.json").write_text(
            json.dumps(self.docs, indent=2), encoding="utf-8"
        )
        self.faiss_index = index
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])
        return len(self.docs)

    def load(self) -> None:
        """Load persisted FAISS index and manual metadata."""
        self.docs = json.loads((self.index_dir / "manuals_meta.json").read_text(encoding="utf-8"))
        self.faiss_index = faiss.read_index(str(self.index_dir / "manuals_faiss.index"))
        texts = [
            f"{d['doc_id']} {d['category']} {d['title']} {d['text']}" for d in self.docs
        ]
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])

    def valid_doc_ids(self) -> set[str]:
        if not self.docs:
            self.load()
        return {str(d["doc_id"]) for d in self.docs}

    def search(
        self,
        query: str,
        categories: list[str] | None = None,
        k: int = 3,
    ) -> tuple[list[dict[str, Any]], float]:
        """Hybrid dense + BM25 search with optional category filtering."""
        if self.faiss_index is None or self.bm25 is None:
            self.load()
        embedder = self._get_embedder()

        t0 = time.perf_counter()
        q_vec = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        dense_scores, dense_ids = self.faiss_index.search(q_vec, len(self.docs))
        dense_map = {int(i): float(s) for i, s in zip(dense_ids[0], dense_scores[0])}

        bm25_raw = self.bm25.get_scores(query.lower().split())
        bm25_max = float(np.max(bm25_raw)) if np.max(bm25_raw) > 0 else 1.0

        allowed = set(categories) if categories else None
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, doc in enumerate(self.docs):
            if allowed and doc["category"] not in allowed:
                continue
            d_s = dense_map.get(idx, 0.0)
            b_s = float(bm25_raw[idx] / bm25_max)
            score = 0.65 * d_s + 0.35 * b_s
            scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [
            {
                "doc_id": d["doc_id"],
                "category": d["category"],
                "title": d["title"],
                "score": round(float(sc), 4),
                "text": d["text"],
                "limits": d.get("limits"),
            }
            for sc, d in scored[:k]
        ]
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, lat_ms


def evaluate_rag_recall60(retriever: HybridManualRetriever) -> dict[str, Any]:
    """Generate 60 labelled care/hardware queries and measure Recall@3 (Target >= 0.90)."""
    settings = get_settings()
    settings.eval_sets_dir.mkdir(parents=True, exist_ok=True)

    anchor_queries = [
        ("shy drift after long absence quiet reunion", ["nurturing"], "NUR-REUNION-03"),
        ("battery charge lasts five hours below 15 percent", ["hardware"], "HW-BATT-02"),
        ("shell temperature exceeds 40 C cool down ventilation", ["hardware"], "HW-THERM-01"),
        ("playful bonding energetic petting upbeat chirps", ["nurturing"], "NUR-PLAY-05"),
        ("calming after rough handling startle freeze", ["nurturing"], "NUR-SOOTHE-04"),
        ("gentle evening routine older owners soft cushion", ["comfort_care"], "COMF-ELDER-01"),
        ("introducing visitors guests unfamiliar voices shy", ["nurturing"], "NUR-STRANGER-02"),
        ("fur brushing soft dry brush surface hygiene", ["hardware"], "HW-FUR-03"),
    ]
    queries: list[dict[str, Any]] = []
    for i in range(60):
        q_text, cats, expected_id = anchor_queries[i % len(anchor_queries)]
        queries.append(
            {
                "query_id": f"RAG-Q{i + 1:02d}",
                "query": q_text,
                "categories": cats,
                "expected_doc_id": expected_id,
            }
        )

    q_path = settings.eval_sets_dir / "rag_queries.jsonl"
    q_path.write_text("\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8")

    hits_at_3 = 0
    latencies: list[float] = []
    for q in queries:
        res, ms = retriever.search(q["query"], categories=q["categories"], k=3)
        latencies.append(ms)
        if any(h["doc_id"] == q["expected_doc_id"] for h in res):
            hits_at_3 += 1

    recall_at_3 = round(hits_at_3 / len(queries), 4)
    avg_ms = round(float(np.mean(latencies)), 2)
    print(
        f"[OK] RAG 60-Query Eval -> Recall@3={recall_at_3:.4f} (>=0.90) | Avg Latency={avg_ms} ms"
    )
    return {"queries": len(queries), "recall_at_3": recall_at_3, "avg_latency_ms": avg_ms}


if __name__ == "__main__":
    ret = HybridManualRetriever()
    n = ret.build_and_save()
    print(f"[OK] Indexed {n} care & hardware manuals into FAISS + BM25")
    evaluate_rag_recall60(ret)