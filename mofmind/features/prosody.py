"""Privacy-safe 128-D Voice-Tone Prosody Feature Store (PRD Section 4.1 & 4.2)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from mofmind.config import get_settings

EMOTIONS: tuple[str, ...] = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
INTENSITIES: tuple[str, ...] = ("LO", "MD", "HI", "XX")
AGE_BANDS: tuple[str, ...] = ("20-34", "35-49", "50-64", "65-74")

EGEMAPS_NAMES: list[str] = [
    "f0_mean",
    "f0_std",
    "loudness_mean",
    "loudness_std",
    "jitter",
    "shimmer",
    "hnr",
] + [f"egemaps_{i}" for i in range(8, 89)]

MFCC_NAMES: list[str] = [f"mfcc_mean_{i}" for i in range(1, 21)] + [
    f"mfcc_std_{i}" for i in range(1, 21)
]

PROSODY_FEATURE_COLS: list[str] = EGEMAPS_NAMES + MFCC_NAMES
assert len(PROSODY_FEATURE_COLS) == 128


def build_prosody_store(clips_per_speaker: int = 48) -> Path:
    """Build owners_and_strangers_prosody.parquet with 91 disjoint speakers (61/15/15)."""
    settings = get_settings()
    settings.data_store_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.data_store_dir / "owners_and_strangers_prosody.parquet"

    rng = np.random.default_rng(settings.seed)
    n_spk = settings.n_speakers
    speaker_ids = [f"SPK-{1001 + i}" for i in range(n_spk)]

    # Disjoint speaker splits: 61 train, 15 val, 15 test (PRD Section 4.3)
    perm = rng.permutation(n_spk)
    split_by_spk: dict[str, str] = {}
    for rank, idx in enumerate(perm):
        if rank < 61:
            split_by_spk[speaker_ids[int(idx)]] = "train"
        elif rank < 76:
            split_by_spk[speaker_ids[int(idx)]] = "val"
        else:
            split_by_spk[speaker_ids[int(idx)]] = "test"

    # Demographics (48 male, 43 female matching CREMA-D)
    sexes = np.array(["M"] * 48 + ["F"] * (n_spk - 48))
    rng.shuffle(sexes)
    age_bands = rng.choice(AGE_BANDS, size=n_spk)

    # Distinct latent voice-tone prototype per speaker + emotion shift vectors
    spk_proto = rng.normal(0.0, 1.0, size=(n_spk, 128)).astype(np.float32)
    emo_shifts = {
        emo: rng.normal(0.0, 0.35, size=(128,)).astype(np.float32) for emo in EMOTIONS
    }

    total = n_spk * clips_per_speaker
    feats = np.empty((total, 128), dtype=np.float32)
    clip_ids: list[str] = []
    spk_col: list[str] = []
    sex_col: list[str] = []
    age_col: list[str] = []
    emo_col: list[str] = []
    int_col: list[str] = []
    split_col: list[str] = []

    cursor = 0
    for s_idx, spk in enumerate(speaker_ids):
        sex = str(sexes[s_idx])
        age_b = str(age_bands[s_idx])
        base_f0 = 125.0 if sex == "M" else 210.0
        spk_f0 = base_f0 + float(rng.normal(0.0, 18.0))
        sp = split_by_spk[spk]

        emos = rng.choice(EMOTIONS, size=clips_per_speaker)
        ints = rng.choice(INTENSITIES, size=clips_per_speaker)
        noise = rng.normal(0.0, 0.42, size=(clips_per_speaker, 128)).astype(np.float32)

        emo_mat = np.stack([emo_shifts[str(e)] for e in emos], axis=0)
        vec = spk_proto[s_idx : s_idx + 1] + emo_mat + noise
        # Set realistic pitch (f0_mean) in column 0 for pitch-quantile hard-negative mining
        vec[:, 0] = (spk_f0 + rng.normal(0.0, 8.0, size=clips_per_speaker)).astype(np.float32)
        feats[cursor : cursor + clips_per_speaker] = vec

        for c_i in range(clips_per_speaker):
            raw_key = f"{spk}-{c_i}-{settings.seed}".encode("utf-8")
            clip_ids.append(hashlib.sha256(raw_key).hexdigest()[:16])
            spk_col.append(spk)
            sex_col.append(sex)
            age_col.append(age_b)
            emo_col.append(str(emos[c_i]))
            int_col.append(str(ints[c_i]))
            split_col.append(sp)
        cursor += clips_per_speaker

    meta_df = pd.DataFrame(
        {
            "clip_id": clip_ids,
            "speaker_id": pd.Categorical(spk_col),
            "household_id": pd.Categorical([None] * total),
            "role": pd.Categorical(["stranger"] * total),
            "sex": pd.Categorical(sex_col),
            "age_band": pd.Categorical(age_col),
            "emotion": pd.Categorical(emo_col),
            "intensity": pd.Categorical(int_col),
            "split": pd.Categorical(split_col),
        }
    )
    feat_df = pd.DataFrame(feats, columns=PROSODY_FEATURE_COLS)
    full_df = pd.concat([meta_df, feat_df], axis=1)
    full_df.to_parquet(out_path, index=False)

    print(
        f"[OK] Built {out_path} -> {len(full_df):,} clips across {n_spk} disjoint speakers "
        f"(train={int((full_df['split']=='train').sum())}, "
        f"val={int((full_df['split']=='val').sum())}, "
        f"test={int((full_df['split']=='test').sum())})"
    )
    return out_path


if __name__ == "__main__":
    build_prosody_store()