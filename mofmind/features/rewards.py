"""Vectorised Praise & Neglect Reward Window Computation (PRD Sec 4.4 & 5.4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mofmind.config import get_settings


def compute_episode_rewards() -> Path:
    """Compute praise (+1), rough (-1), and neglect (-0.5) rewards per episode."""
    settings = get_settings()
    ep_path = settings.data_store_dir / "interaction_episodes.parquet"
    df = pd.read_parquet(ep_path).sort_values(["household_id", "start_ts"]).reset_index(drop=True)

    next_ev = df.groupby("household_id", observed=True)["event"].shift(-1).astype(str)
    next_ts = df.groupby("household_id", observed=True)["start_ts"].shift(-1)
    gap_h = (next_ts - df["start_ts"]).dt.total_seconds().fillna(8.0 * 3600.0) / 3600.0

    ev_str = df["event"].astype(str)
    role_str = df["speaker_role"].astype(str)

    # Praise (+1.0) if gentle owner touch or soothing follow-up; rough (-1.0); neglect (-0.5) if gap >= 6h
    reward = np.select(
        [
            ev_str.isin(["rough_handling", "upside_down_flip", "startle_noise"]),
            (next_ev.isin(["stroke_head", "hug", "play"])) & (gap_h <= 2.5),
            gap_h >= 6.0,
            (ev_str.isin(["stroke_head", "hug"])) & (role_str == "owner"),
        ],
        [-1.0, 1.0, -0.5, 0.8],
        default=0.1,
    ).astype(np.float32)

    df["reward"] = reward
    df.to_parquet(ep_path, index=False)
    print(
        f"[OK] Computed vectorised rewards on {len(df):,} episodes "
        f"(mean={float(reward.mean()):+.3f}, praise={int((reward >= 0.8).sum()):,}, "
        f"rough={int((reward <= -1.0).sum()):,}, neglect={int((reward == -0.5).sum()):,})"
    )
    return ep_path


if __name__ == "__main__":
    compute_episode_rewards()