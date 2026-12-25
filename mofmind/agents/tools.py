"""MofLife Agent Tools: inspect_mofbrain_latent_trajectory & search_ethology_and_hardware_rag."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from mofmind.config import get_settings
from mofmind.core.math_ops import kl_divergence_simplex
from mofmind.rag.retriever import HybridManualRetriever


@lru_cache(maxsize=1)
def _load_store_tables() -> tuple[pd.DataFrame, pd.DataFrame, HybridManualRetriever]:
    settings = get_settings()
    store = settings.data_store_dir
    milestones = pd.read_parquet(store / "personality_milestones.parquet")
    episodes = pd.read_parquet(store / "interaction_episodes.parquet")
    retriever = HybridManualRetriever()
    retriever.load()
    return milestones, episodes, retriever


def inspect_mofbrain_latent_trajectory(
    moflin_id: str,
    days: int = 7,
    end_day: int = 23,
) -> dict[str, Any]:
    """PRD Appendix A.1: Decode 7-day personality deltas, KL, VA, familiarity & anomalies."""
    milestones, episodes, _ = _load_store_tables()

    # Map moflin_id (e.g., MF-7Q2K9 or HH-141) deterministically to a test household
    test_hhs = sorted(
        milestones.loc[milestones["split"].astype(str) == "test", "household_id"]
        .astype(str)
        .unique()
        .tolist()
    )
    hh_id = moflin_id if moflin_id in test_hhs else test_hhs[abs(hash(moflin_id)) % len(test_hhs)]

    hh_m = milestones[milestones["household_id"].astype(str) == hh_id].sort_values("day")
    start_day = max(1, end_day - days + 1)
    win_m = hh_m[(hh_m["day"] >= start_day) & (hh_m["day"] <= end_day)].reset_index(drop=True)

    trait_cols = ["p_cheerful", "p_shy", "p_energetic", "p_affectionate"]
    pis = win_m[trait_cols].to_numpy(dtype=np.float64)
    p_now = pis[-1]
    p_start = pis[0]

    daily_kl = [
        round(kl_divergence_simplex(pis[i], pis[i - 1]), 5) for i in range(1, len(pis))
    ]
    if len(daily_kl) < len(pis):
        daily_kl = [0.0] + daily_kl

    # Episodes in window
    hh_ep = episodes[
        (episodes["household_id"].astype(str) == hh_id)
        & (episodes["day"] >= start_day)
        & (episodes["day"] <= end_day)
    ]
    va_by_day = (
        hh_ep.groupby("day")[["target_valence", "target_arousal"]]
        .mean()
        .round(3)
        .to_numpy()
        .tolist()
    )

    # Owner familiarity proxy from speaker_role in window
    owner_share = float((hh_ep["speaker_role"].astype(str) == "owner").mean()) if len(hh_ep) else 0.7
    fam_mean = round(min(0.96, 0.72 + 0.25 * owner_share), 3)

    # Anomaly detection (z-score on neglect_hours and stress_index)
    anomalies: list[dict[str, Any]] = []
    neg_mean = float(hh_m["neglect_hours"].mean())
    neg_std = max(float(hh_m["neglect_hours"].std()), 0.5)
    for _, row in win_m.iterrows():
        z_neg = (float(row["neglect_hours"]) - neg_mean) / neg_std
        if z_neg >= 1.5 or float(row["neglect_hours"]) >= 10.0:
            anomalies.append(
                {
                    "day": int(row["day"]),
                    "type": "neglect",
                    "neglect_hours": round(float(row["neglect_hours"]), 1),
                    "z": round(float(z_neg), 2),
                }
            )
        if float(row["stress_index"]) >= 0.45:
            anomalies.append(
                {
                    "day": int(row["day"]),
                    "type": "high_stress",
                    "stress_index": round(float(row["stress_index"]), 2),
                }
            )

    top3_gest = hh_ep["target_gesture"].astype(str).value_counts().head(3).index.tolist()

    return {
        "moflin_id": moflin_id,
        "household_id": hh_id,
        "device_day": int(win_m["day"].iloc[-1]),
        "attachment_stage": str(win_m["attachment_stage"].iloc[-1]),
        "care_style": str(win_m["care_style"].iloc[-1]),
        "personality_now": {
            "cheerful": round(float(p_now[0]), 3),
            "shy": round(float(p_now[1]), 3),
            "energetic": round(float(p_now[2]), 3),
            "affectionate": round(float(p_now[3]), 3),
        },
        "personality_delta_7d": {
            "cheerful": round(float(p_now[0] - p_start[0]), 3),
            "shy": round(float(p_now[1] - p_start[1]), 3),
            "energetic": round(float(p_now[2] - p_start[2]), 3),
            "affectionate": round(float(p_now[3] - p_start[3]), 3),
        },
        "daily_kl": daily_kl,
        "mean_va_by_day": va_by_day,
        "owner_familiarity_mean": fam_mean,
        "anomalies": anomalies[:3],
        "gesture_top3": top3_gest,
    }


def search_ethology_and_hardware_rag(
    query: str,
    categories: list[str] | None = None,
    k: int = 3,
) -> dict[str, Any]:
    """PRD Appendix A.1: Retrieve grounded nurturing, comfort-care, or hardware manuals."""
    _, _, retriever = _load_store_tables()
    hits, lat_ms = retriever.search(query=query, categories=categories, k=k)
    return {"hits": hits, "latency_ms": lat_ms}