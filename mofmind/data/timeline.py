"""Vectorised 50-Day Household Timeline Builder (Moflin Rulebook, PRD Sec 4.4)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from mofmind.config import (
    CARE_STYLES,
    GESTURE_PRIMITIVES,
    MOFLIN_EVENTS,
    get_settings,
)

# Emotion deltas: event -> (delta_valence, delta_arousal)
EVENT_VA_DELTA: dict[str, tuple[float, float]] = {
    "stroke_head": (0.20, 0.05),
    "hug": (0.25, -0.05),
    "pat_tap": (0.12, 0.15),
    "play": (0.22, 0.30),
    "rough_handling": (-0.35, 0.45),
    "startle_noise": (-0.25, 0.55),
    "upside_down_flip": (-0.30, 0.50),
    "picked_up": (0.05, 0.15),
    "set_down": (0.02, -0.08),
}

# Care style profiles: (base_praise_rate, neglect_hours_mean, rough_rate, play_rate)
CARE_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "attentive": (0.75, 2.5, 0.02, 0.35),
    "busy_evenings": (0.45, 9.5, 0.03, 0.25),
    "playful_family": (0.65, 3.5, 0.16, 0.65),
    "inconsistent": (0.35, 11.0, 0.12, 0.30),
    "elderly_calm": (0.80, 3.0, 0.01, 0.15),
}

# W matrix mapping [praise_norm, neglect_norm, rough_norm, play_norm] -> [cheerful, shy, energetic, affectionate]
W_TRAIT = np.array(
    [
        [1.4, -0.8, -0.9, 0.8],  # cheerful
        [-0.6, 1.8, 0.9, -0.7],  # shy
        [0.4, -0.9, 0.3, 1.9],  # energetic
        [1.7, -0.5, -1.2, 0.2],  # affectionate
    ],
    dtype=np.float32,
)


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=-1, keepdims=True)


def build_household_timelines() -> dict[str, Path]:
    """Build 160 households (120 train / 20 val / 20 test) x 50 days."""
    t0 = time.perf_counter()
    settings = get_settings()
    store = settings.data_store_dir
    rng = np.random.default_rng(settings.seed)

    prosody_df = pd.read_parquet(store / "owners_and_strangers_prosody.parquet")
    tactile_df = pd.read_parquet(store / "tactile_interaction_sequences.parquet")

    n_tr = settings.n_households_train
    n_va = settings.n_households_val
    n_te = settings.n_households_test
    n_hh = n_tr + n_va + n_te
    n_days = settings.days_per_household
    eps_per_day = 6  # 6 episodes/day -> 300 episodes/household -> 48,000 total episodes

    hh_ids = [f"HH-{i + 1:03d}" for i in range(n_hh)]
    hh_splits = ["train"] * n_tr + ["val"] * n_va + ["test"] * n_te
    hh_styles = [CARE_STYLES[i % len(CARE_STYLES)] for i in range(n_hh)]

    # Assign speakers from matching split so test speakers appear ONLY in test households
    spk_by_split: dict[str, list[str]] = {}
    for sp in ("train", "val", "test"):
        spk_by_split[sp] = sorted(
            prosody_df.loc[prosody_df["split"].astype(str) == sp, "speaker_id"]
            .astype(str)
            .unique()
            .tolist()
        )

    clips_by_spk: dict[str, np.ndarray] = {
        str(spk): grp["clip_id"].to_numpy()
        for spk, grp in prosody_df.groupby("speaker_id", observed=True)
    }

    # Touch IDs grouped by (split, moflin_event)
    touch_pool: dict[tuple[str, str], np.ndarray] = {}
    for (sp, ev), grp in tactile_df.groupby(["split", "moflin_event"], observed=True):
        touch_pool[(str(sp), str(ev))] = grp["touch_id"].to_numpy()

    # 1. Daily personality milestones (vectorised over households for each day 1..50)
    pi = np.full((n_hh, 4), 0.25, dtype=np.float32)
    style_params = np.array([CARE_PROFILES[s] for s in hh_styles], dtype=np.float32)
    praise_base = style_params[:, 0]
    neglect_base = style_params[:, 1]
    rough_base = style_params[:, 2]
    play_base = style_params[:, 3]

    milestone_frames: list[pd.DataFrame] = []
    episode_frames: list[pd.DataFrame] = []
    base_ts = pd.Timestamp("2026-10-01 08:00:00", tz="Asia/Tokyo")

    ev_names = np.array(MOFLIN_EVENTS)
    ev_v_delta = np.array([EVENT_VA_DELTA[e][0] for e in MOFLIN_EVENTS], dtype=np.float32)
    ev_a_delta = np.array([EVENT_VA_DELTA[e][1] for e in MOFLIN_EVENTS], dtype=np.float32)
    gest_names = np.array(GESTURE_PRIMITIVES)

    # Pre-assign owner speaker per household
    hh_owner_spk: list[str] = []
    for i in range(n_hh):
        sp = hh_splits[i]
        pool = spk_by_split[sp]
        hh_owner_spk.append(pool[i % len(pool)])

    for day in range(1, n_days + 1):
        # Daily summary signals per household
        praise_d = np.clip(praise_base + rng.normal(0.0, 0.12, n_hh), 0.0, 1.0)
        neglect_h = np.clip(neglect_base + rng.normal(0.0, 2.0, n_hh), 0.5, 18.0)
        rough_d = np.clip(rough_base + rng.normal(0.0, 0.04, n_hh), 0.0, 1.0)
        play_d = np.clip(play_base + rng.normal(0.0, 0.10, n_hh), 0.0, 1.0)
        stress_d = np.clip(0.5 * rough_d + 0.04 * neglect_h, 0.0, 1.0)

        # Daily personality update: pi_d = (1 - g_d)*pi_{d-1} + g_d*softmax(W @ s_d)
        s_mat = np.column_stack([praise_d, neglect_h / 12.0, rough_d * 2.0, play_d])
        target_pi = _softmax_rows(s_mat @ W_TRAIT.T)
        g_d = float(0.08 * np.exp(-day / 30.0))
        pi = (1.0 - g_d) * pi + g_d * target_pi
        pi = pi / pi.sum(axis=1, keepdims=True)

        stage = (
            "newborn"
            if day <= 9
            else ("bonding" if day <= 24 else ("familiar" if day <= 49 else "mature"))
        )

        milestone_frames.append(
            pd.DataFrame(
                {
                    "household_id": hh_ids,
                    "split": hh_splits,
                    "care_style": hh_styles,
                    "day": np.int16(day),
                    "p_cheerful": pi[:, 0].astype(np.float32),
                    "p_shy": pi[:, 1].astype(np.float32),
                    "p_energetic": pi[:, 2].astype(np.float32),
                    "p_affectionate": pi[:, 3].astype(np.float32),
                    "attachment_stage": stage,
                    "stress_index": stress_d.astype(np.float32),
                    "neglect_hours": neglect_h.astype(np.float32),
                }
            )
        )

        # Build eps_per_day episodes per household for this day (vectorised)
        n_ep = n_hh * eps_per_day
        hh_idx_rep = np.repeat(np.arange(n_hh), eps_per_day)
        seq_idx = np.tile(np.arange(1, eps_per_day + 1), n_hh)
        hour_offsets = np.tile(np.array([8, 10, 13, 17, 19, 21]), n_hh) + rng.uniform(
            0.0, 0.8, size=n_ep
        )
        ep_ts = base_ts + pd.to_timedelta((day - 1) * 24.0 + hour_offsets, unit="h")

        # Sample event index conditioned on rough_d & play_d
        u = rng.random(n_ep)
        r_prob = rough_d[hh_idx_rep]
        p_prob = play_d[hh_idx_rep]
        ev_idx = np.select(
            [
                u < r_prob * 0.6,
                u < r_prob,
                u < r_prob + p_prob * 0.45,
                u < r_prob + p_prob * 0.70,
                u < 0.72,
                u < 0.88,
            ],
            [4, 6, 3, 2, 0, 1],
            default=7,
        )

        # Speaker role: 65% owner, 15% family, 10% stranger, 10% none
        u_role = rng.random(n_ep)
        roles = np.select(
            [u_role < 0.65, u_role < 0.80, u_role < 0.90],
            ["owner", "family", "stranger"],
            default="none",
        )
        role_v_boost = np.select(
            [roles == "owner", roles == "family", roles == "stranger"],
            [0.12, 0.05, -0.08],
            default=0.0,
        )
        role_a_boost = np.where(roles == "stranger", 0.12, 0.0)

        # Valence-Arousal target from personality attractor + event delta + role
        pi_rep = pi[hh_idx_rep]
        base_v = 0.4 * pi_rep[:, 0] + 0.3 * pi_rep[:, 3] - 0.3 * pi_rep[:, 1]
        base_a = 0.4 * pi_rep[:, 2] - 0.2 * pi_rep[:, 1]
        val_t = np.clip(
            base_v + ev_v_delta[ev_idx] + role_v_boost + rng.normal(0.0, 0.04, n_ep), -1.0, 1.0
        ).astype(np.float32)
        aro_t = np.clip(
            base_a + ev_a_delta[ev_idx] + role_a_boost + rng.normal(0.0, 0.04, n_ep), -1.0, 1.0
        ).astype(np.float32)

        # Rulebook preferred gesture index (0..11) from VA quadrant & event
        gest_idx = np.select(
            [
                (ev_idx == 4) | (ev_idx == 5) | (ev_idx == 6),
                (val_t > 0.35) & (aro_t > 0.20),
                (val_t > 0.35) & (aro_t <= 0.20),
                (val_t > 0.0) & (roles == "owner"),
                (val_t < -0.15) & (aro_t > 0.20),
                (val_t < -0.15) & (aro_t <= 0.20),
                roles == "stranger",
            ],
            [11, 8, 3, 9, 7, 5, 6],
            default=0,
        )

        # Assign clip_id & touch_id
        clip_ids_ep: list[str | None] = []
        touch_ids_ep: list[str | None] = []
        for k in range(n_ep):
            hi = int(hh_idx_rep[k])
            sp = hh_splits[hi]
            role_k = str(roles[k])
            if role_k == "none":
                clip_ids_ep.append(None)
            elif role_k == "owner":
                spk_k = hh_owner_spk[hi]
                pool_c = clips_by_spk[spk_k]
                clip_ids_ep.append(str(pool_c[(day * 7 + k) % len(pool_c)]))
            else:
                pool_s = spk_by_split[sp]
                spk_k = pool_s[(hi + 1 + (k % 3)) % len(pool_s)]
                pool_c = clips_by_spk[spk_k]
                clip_ids_ep.append(str(pool_c[(day * 5 + k) % len(pool_c)]))

            ev_k = str(ev_names[ev_idx[k]])
            t_key = (sp, ev_k) if (sp, ev_k) in touch_pool else (sp, "idle_hold")
            t_arr = touch_pool[t_key]
            touch_ids_ep.append(str(t_arr[(day * 13 + k) % len(t_arr)]))

        lux_vals = np.where(
            (hour_offsets >= 7) & (hour_offsets <= 18),
            rng.uniform(200.0, 700.0, n_ep),
            rng.uniform(15.0, 120.0, n_ep),
        ).astype(np.float32)

        posture_vals = np.where(
            ev_idx == 6,
            "upside_down",
            np.where((ev_idx == 1) | (ev_idx == 7), "held", "upright"),
        )

        episode_frames.append(
            pd.DataFrame(
                {
                    "episode_id": [
                        f"{hh_ids[int(h)]}-D{day:02d}-{int(s):02d}"
                        for h, s in zip(hh_idx_rep, seq_idx)
                    ],
                    "household_id": [hh_ids[int(h)] for h in hh_idx_rep],
                    "split": [hh_splits[int(h)] for h in hh_idx_rep],
                    "day": np.int16(day),
                    "start_ts": ep_ts,
                    "event": ev_names[ev_idx],
                    "touch_id": touch_ids_ep,
                    "clip_id": clip_ids_ep,
                    "speaker_role": roles,
                    "posture": posture_vals,
                    "lux": lux_vals,
                    "target_valence": val_t,
                    "target_arousal": aro_t,
                    "target_gesture": gest_names[gest_idx],
                    "p_cheerful": pi_rep[:, 0].astype(np.float32),
                    "p_shy": pi_rep[:, 1].astype(np.float32),
                    "p_energetic": pi_rep[:, 2].astype(np.float32),
                    "p_affectionate": pi_rep[:, 3].astype(np.float32),
                }
            )
        )

    milestones_df = pd.concat(milestone_frames, ignore_index=True)
    for c in ("household_id", "split", "care_style", "attachment_stage"):
        milestones_df[c] = milestones_df[c].astype("category")

    episodes_df = pd.concat(episode_frames, ignore_index=True)
    for c in ("household_id", "split", "event", "speaker_role", "posture", "target_gesture"):
        episodes_df[c] = episodes_df[c].astype("category")

    m_path = store / "personality_milestones.parquet"
    e_path = store / "interaction_episodes.parquet"
    milestones_df.to_parquet(m_path, index=False)
    episodes_df.to_parquet(e_path, index=False)

    elapsed = time.perf_counter() - t0
    print(
        f"[OK] Built timelines in {elapsed:.2f}s -> milestones={len(milestones_df):,} "
        f"| episodes={len(episodes_df):,} across {n_hh} households"
    )
    return {"milestones": m_path, "episodes": e_path}


if __name__ == "__main__":
    build_household_timelines()