"""CoST-Compatible Tactile Interaction Sequences Store (PRD Section 4.1 & 4.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mofmind.config import TACTILE_CLASSES, get_settings

COST_TO_MOFLIN: dict[str, str] = {
    "stroke": "stroke_head",
    "rub": "stroke_head",
    "massage": "stroke_head",
    "squeeze": "hug",
    "grab": "hug",
    "press": "hug",
    "pat": "pat_tap",
    "tap": "pat_tap",
    "poke": "pat_tap",
    "tickle": "play",
    "scratch": "play",
    "hit": "rough_handling",
    "slap": "rough_handling",
    "pinch": "rough_handling",
}


def _synthesize_touch_sequence(
    moflin_event: str, variant: str, rng: np.random.Generator
) -> np.ndarray:
    """Generate physics-faithful [64, 64] pressure frames (64 time steps x 8x8 taxels)."""
    t = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None]
    yy, xx = np.mgrid[0:8, 0:8]
    x_grid = (xx.reshape(1, 64) / 7.0).astype(np.float32)
    y_grid = (yy.reshape(1, 64) / 7.0).astype(np.float32)

    scale = 0.65 if variant == "gentle" else (1.0 if variant == "normal" else 1.45)
    noise = rng.normal(0.0, 0.04, size=(64, 64)).astype(np.float32)

    if moflin_event == "stroke_head":
        # Smooth sweeping wave across y-axis
        wave = np.exp(-((y_grid - t) ** 2) / 0.045) * 0.55 * scale
    elif moflin_event == "hug":
        # Broad sustained pressure across whole grid
        env = np.maximum(0.0, np.sin(np.pi * t)) ** 0.7
        wave = env * (0.62 * scale) * np.exp(-((x_grid - 0.5) ** 2 + (y_grid - 0.5) ** 2) / 0.5)
    elif moflin_event == "pat_tap":
        # Periodic rhythmic taps (3-5 pulses)
        freq = float(rng.uniform(3.0, 5.0))
        pulses = np.maximum(0.0, np.sin(2.0 * np.pi * freq * t)) ** 4
        spot = np.exp(-((x_grid - 0.5) ** 2 + (y_grid - 0.5) ** 2) / 0.10)
        wave = pulses * spot * 0.72 * scale
    elif moflin_event == "play":
        # High-frequency multi-point tickle/scratch
        cx = 0.5 + 0.3 * np.sin(6.0 * np.pi * t)
        cy = 0.5 + 0.3 * np.cos(5.0 * np.pi * t)
        wave = np.exp(-((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / 0.03) * 0.60 * scale
    elif moflin_event == "rough_handling":
        # Sharp high-peak impact spike
        t0 = float(rng.uniform(0.25, 0.65))
        spike = np.exp(-((t - t0) ** 2) / 0.0025)
        wave = spike * 0.98 * max(scale, 1.1)
    else:
        # idle_hold: very light static resting contact
        wave = np.full((64, 64), 0.12, dtype=np.float32)

    frames = np.clip(wave + noise, 0.0, 1.0).astype(np.float32)
    return frames


def build_tactile_store(n_subjects: int = 30, captures_per_subject: int = 90) -> Path:
    """Build tactile_interaction_sequences.parquet + tactile_frames.npy (subject-disjoint)."""
    settings = get_settings()
    settings.data_store_dir.mkdir(parents=True, exist_ok=True)
    pq_path = settings.data_store_dir / "tactile_interaction_sequences.parquet"
    npy_path = settings.data_store_dir / "tactile_frames.npy"

    rng = np.random.default_rng(settings.seed + 1)
    subjects = [f"SUB-{i + 1:02d}" for i in range(n_subjects)]
    perm = rng.permutation(n_subjects)
    subj_split: dict[str, str] = {}
    for rank, idx in enumerate(perm):
        if rank < 20:
            subj_split[subjects[int(idx)]] = "train"
        elif rank < 25:
            subj_split[subjects[int(idx)]] = "val"
        else:
            subj_split[subjects[int(idx)]] = "test"

    total = n_subjects * captures_per_subject
    frames_arr = np.empty((total, 64, 64), dtype=np.float32)
    cost_keys = list(COST_TO_MOFLIN.keys())

    records: list[dict[str, object]] = []
    cursor = 0
    for subj in subjects:
        sp = subj_split[subj]
        for c_i in range(captures_per_subject):
            if c_i % 6 == 5:
                cost_g = "press"
                variant = "gentle"
                m_ev = "idle_hold"
            else:
                cost_g = str(rng.choice(cost_keys))
                variant = str(rng.choice(["gentle", "normal", "rough"], p=[0.35, 0.45, 0.20]))
                m_ev = "rough_handling" if variant == "rough" else COST_TO_MOFLIN[cost_g]
            frames = _synthesize_touch_sequence(m_ev, variant, rng)
            frames_arr[cursor] = frames

            records.append(
                {
                    "touch_id": f"TCH-{cursor:05d}",
                    "row": np.int32(cursor),
                    "subject_id": subj,
                    "cost_gesture": cost_g,
                    "variant": variant,
                    "moflin_event": m_ev,
                    "split": sp,
                    "duration_s": np.float32(rng.uniform(1.2, 4.5)),
                    "peak_pressure": np.float32(frames.max()),
                    "contact_area_mean": np.float32((frames > 0.15).mean()),
                }
            )
            cursor += 1

    np.save(npy_path, frames_arr)
    df = pd.DataFrame(records)
    for col in ("subject_id", "cost_gesture", "variant", "moflin_event", "split"):
        df[col] = df[col].astype("category")
    df.to_parquet(pq_path, index=False)

    print(
        f"[OK] Built {pq_path} ({len(df):,} touches across {n_subjects} disjoint subjects, "
        f"{len(TACTILE_CLASSES)} classes) + {npy_path} shape={frames_arr.shape}"
    )
    return pq_path


if __name__ == "__main__":
    build_tactile_store()