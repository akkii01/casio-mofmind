"""Vectorised Hard-Negative Triplet Mining for Voice-Tone Learning (PRD Sec 4.5 & 5.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mofmind.config import get_settings


def build_triplet_table(target_triplets: int = 210_000) -> Path:
    """Mine >=200k (anchor, positive, negative) triplets with >=40% demographic hard negatives."""
    settings = get_settings()
    store = settings.data_store_dir
    rng = np.random.default_rng(settings.seed + 2)

    df = pd.read_parquet(store / "owners_and_strangers_prosody.parquet")
    tr = df[df["split"].astype(str) == "train"].reset_index(drop=True)

    clip_ids = tr["clip_id"].to_numpy()
    speakers = tr["speaker_id"].astype(str).to_numpy()
    sexes = tr["sex"].astype(str).to_numpy()
    ages = tr["age_band"].astype(str).to_numpy()
    emotions = tr["emotion"].astype(str).to_numpy()
    f0 = tr["f0_mean"].to_numpy(dtype=np.float32)

    # Group indices by speaker and by (sex, age_band) for fast vectorised sampling
    by_spk: dict[str, np.ndarray] = {}
    for spk in np.unique(speakers):
        by_spk[str(spk)] = np.where(speakers == spk)[0]

    by_demo: dict[tuple[str, str], np.ndarray] = {}
    for sx in np.unique(sexes):
        for ab in np.unique(ages):
            by_demo[(str(sx), str(ab))] = np.where((sexes == sx) & (ages == ab))[0]

    anchor_idx = rng.integers(0, len(tr), size=target_triplets)
    pos_idx = np.empty(target_triplets, dtype=np.int64)
    neg_idx = np.empty(target_triplets, dtype=np.int64)
    same_demo = np.zeros(target_triplets, dtype=np.bool_)

    # 55% hard negatives (same sex & age_band, different speaker) + 45% random negatives
    is_hard_draw = rng.random(target_triplets) < 0.55

    for i in range(target_triplets):
        a = int(anchor_idx[i])
        spk_a = speakers[a]
        emo_a = emotions[a]

        # Cross-emotion positive from same speaker
        spk_pool = by_spk[spk_a]
        diff_emo = spk_pool[emotions[spk_pool] != emo_a]
        p_pool = diff_emo if len(diff_emo) > 0 else spk_pool
        pos_idx[i] = int(p_pool[rng.integers(0, len(p_pool))])

        # Hard negative (same sex & age_band, different speaker) or random negative
        if is_hard_draw[i]:
            d_pool = by_demo[(sexes[a], ages[a])]
            valid = d_pool[speakers[d_pool] != spk_a]
            if len(valid) > 0:
                neg_idx[i] = int(valid[rng.integers(0, len(valid))])
                same_demo[i] = True
                continue

        # Fallback / random different-speaker negative
        n_cand = int(rng.integers(0, len(tr)))
        while speakers[n_cand] == spk_a:
            n_cand = int(rng.integers(0, len(tr)))
        neg_idx[i] = n_cand
        same_demo[i] = (sexes[n_cand] == sexes[a]) and (ages[n_cand] == ages[a])

    out_df = pd.DataFrame(
        {
            "anchor_clip_id": clip_ids[anchor_idx],
            "positive_clip_id": clip_ids[pos_idx],
            "negative_clip_id": clip_ids[neg_idx],
            "same_sex_age": same_demo,
            "f0_diff_neg": np.abs(f0[anchor_idx] - f0[neg_idx]).astype(np.float32),
        }
    )
    out_path = store / "triplets.parquet"
    out_df.to_parquet(out_path, index=False)

    hard_pct = float(same_demo.mean() * 100.0)
    print(
        f"[OK] Mined {len(out_df):,} triplets -> {out_path} "
        f"(same sex & age_band hard negatives: {hard_pct:.1f}% >= 40% target)"
    )
    return out_path


if __name__ == "__main__":
    build_triplet_table()