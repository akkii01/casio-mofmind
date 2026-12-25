"""Multi-task Trainer for MofBrain-Net (Branch 1 Prosody + Branch 2 Affective Core)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_curve
import torch
import torch.nn.functional as F

from mofmind.config import (
    GESTURE_PRIMITIVES,
    MOFLIN_EVENTS,
    TACTILE_CLASSES,
    get_settings,
)
from mofmind.features.prosody import PROSODY_FEATURE_COLS
from mofmind.models.losses import (
    kl_budget_loss,
    online_semi_hard_triplet_loss,
    reward_weighted_ce,
)
from mofmind.models.network import MofBrainNet


def _atomic_save_torch(state_dict: dict[str, Any], path: Path) -> None:
    """Atomic checkpoint write (temp -> fsync -> os.replace, PRD Sec 6.5)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(state_dict, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def compute_eer_and_mindcf(
    scores: np.ndarray, labels: np.ndarray, p_target: float = 0.05
) -> tuple[float, float]:
    """Compute Equal Error Rate (%) and minDCF (p_target=0.05)."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)
    # minDCF with C_miss=1, C_fa=1
    dcf = p_target * fnr + (1.0 - p_target) * fpr
    min_dcf = float(np.min(dcf) / min(p_target, 1.0 - p_target))
    return round(eer, 3), round(min_dcf, 4)


def train_mofbrain(
    prosody_epochs: int = 18,
    core_epochs: int = 14,
) -> dict[str, Any]:
    """Train Branch 1 (ProsodyEncoder) and Branch 2 (AffectiveCore + Heads) on CPU."""
    t0 = time.perf_counter()
    settings = get_settings()
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)

    store = settings.data_store_dir
    model_dir = settings.artifacts_dir / "models" / "v1"
    model_dir.mkdir(parents=True, exist_ok=True)

    prosody_df = pd.read_parquet(store / "owners_and_strangers_prosody.parquet")
    tactile_df = pd.read_parquet(store / "tactile_interaction_sequences.parquet")
    tactile_frames = np.load(store / "tactile_frames.npy")
    episodes_df = pd.read_parquet(store / "interaction_episodes.parquet")

    device = torch.device("cpu")
    net = MofBrainNet().to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[INFO] MofBrainNet initialized ({n_params:,} params) on {device}")

    # =========================================================================
    # 1. TRAIN BRANCH 1: ProsodyEncoder (Online Semi-Hard Triplet Loss)
    # =========================================================================
    tr_p = prosody_df[prosody_df["split"].astype(str) == "train"].reset_index(drop=True)
    te_p = prosody_df[prosody_df["split"].astype(str) == "test"].reset_index(drop=True)

    X_tr_p = tr_p[PROSODY_FEATURE_COLS].to_numpy(dtype=np.float32)
    p_mean = X_tr_p.mean(axis=0, keepdims=True)
    p_std = np.maximum(X_tr_p.std(axis=0, keepdims=True), 1e-5)
    X_tr_p_sc = (X_tr_p - p_mean) / p_std
    X_te_p_sc = (te_p[PROSODY_FEATURE_COLS].to_numpy(dtype=np.float32) - p_mean) / p_std

    spk_codes_tr = pd.Categorical(tr_p["speaker_id"]).codes.astype(np.int64)
    opt_p = torch.optim.AdamW(net.prosody_encoder.parameters(), lr=2e-3, weight_decay=1e-4)

    print("[INFO] Training Branch 1 (ProsodyEncoder)...")
    rng = np.random.default_rng(settings.seed)
    unique_tr_spks = np.unique(spk_codes_tr)
    by_spk_idx = {int(s): np.where(spk_codes_tr == s)[0] for s in unique_tr_spks}

    last_cos = 0.0
    for ep in range(1, prosody_epochs + 1):
        net.prosody_encoder.train()
        losses_ep: list[float] = []
        for _ in range(25):
            # Sample 24 speakers x 4 clips = 96 batch
            chosen_spks = rng.choice(unique_tr_spks, size=24, replace=False)
            batch_idx = np.concatenate(
                [rng.choice(by_spk_idx[int(s)], size=4, replace=False) for s in chosen_spks]
            )
            bx = torch.from_numpy(X_tr_p_sc[batch_idx]).to(device)
            by = torch.from_numpy(spk_codes_tr[batch_idx]).to(device)
            opt_p.zero_grad()
            emb = net.prosody_encoder(bx)
            loss, mean_cos = online_semi_hard_triplet_loss(emb, by, margin=0.3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.prosody_encoder.parameters(), 2.0)
            opt_p.step()
            losses_ep.append(float(loss.item()))
            last_cos = mean_cos
        if ep in (1, 6, 12, prosody_epochs):
            print(
                f"  [Prosody] Epoch {ep:02d}/{prosody_epochs} | "
                f"TripletLoss={np.mean(losses_ep):.4f} | MeanCos={last_cos:.3f}"
            )

    # Evaluate Speaker Verification EER & minDCF on UNSEEN test speakers (10 clips enrolment)
    net.prosody_encoder.eval()
    with torch.inference_mode():
        te_embs = net.prosody_encoder(torch.from_numpy(X_te_p_sc).to(device)).cpu().numpy()

    te_spks = te_p["speaker_id"].astype(str).to_numpy()
    pair_scores: list[float] = []
    pair_labels: list[int] = []
    for spk in np.unique(te_spks):
        idx_s = np.where(te_spks == spk)[0]
        enrol_idx = idx_s[:10]
        probe_pos = idx_s[10:]
        centroid = te_embs[enrol_idx].mean(axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-8)

        pos_sc = te_embs[probe_pos] @ centroid
        neg_idx = np.where(te_spks != spk)[0]
        neg_sc = te_embs[neg_idx] @ centroid
        pair_scores.extend(pos_sc.tolist())
        pair_labels.extend([1] * len(pos_sc))
        pair_scores.extend(neg_sc.tolist())
        pair_labels.extend([0] * len(neg_sc))

    eer_pct, min_dcf = compute_eer_and_mindcf(
        np.array(pair_scores, dtype=np.float64), np.array(pair_labels, dtype=np.int32)
    )
    print(f"[OK] Unseen Speaker Verification -> EER={eer_pct:.3f}% (<=8%) | minDCF={min_dcf:.4f}")

    # =========================================================================
    # 2. TRAIN BRANCH 2: AffectiveCore + Heads (Multi-Task Sequence Training)
    # =========================================================================
    ev_to_idx = {e: i for i, e in enumerate(MOFLIN_EVENTS)}
    gest_to_idx = {g: i for i, g in enumerate(GESTURE_PRIMITIVES)}
    tac_to_idx = {t: i for i, t in enumerate(TACTILE_CLASSES)}
    posture_map = {"upright": 0.0, "held": 0.5, "tilted": -0.5, "upside_down": -1.0}
    role_fam_map = {"owner": 0.90, "family": 0.65, "stranger": 0.15, "none": 0.0}

    touch_id_to_row = dict(
        zip(tactile_df["touch_id"].astype(str), tactile_df["row"].to_numpy(dtype=np.int64))
    )
    touch_id_to_cls = dict(
        zip(
            tactile_df["touch_id"].astype(str),
            [tac_to_idx[str(c)] for c in tactile_df["moflin_event"]],
        )
    )

    def _build_hh_tensors(split_name: str, seq_len: int = 36) -> dict[str, torch.Tensor]:
        sub = episodes_df[episodes_df["split"].astype(str) == split_name].sort_values(
            ["household_id", "start_ts"]
        )
        hh_list = sorted(sub["household_id"].astype(str).unique().tolist())
        n_h = len(hh_list)
        t_arr = np.zeros((n_h, seq_len, 64, 64), dtype=np.float32)
        ctx_arr = np.zeros((n_h, seq_len, 4), dtype=np.float32)
        ev_arr = np.zeros((n_h, seq_len), dtype=np.int64)
        va_arr = np.zeros((n_h, seq_len, 2), dtype=np.float32)
        pi_arr = np.zeros((n_h, seq_len, 4), dtype=np.float32)
        g_arr = np.zeros((n_h, seq_len), dtype=np.int64)
        tac_arr = np.zeros((n_h, seq_len), dtype=np.int64)
        rew_arr = np.zeros((n_h, seq_len), dtype=np.float32)
        day_arr = np.zeros((n_h, seq_len), dtype=np.float32)

        for i, hh in enumerate(hh_list):
            g = sub[sub["household_id"].astype(str) == hh].iloc[:seq_len]
            rows = [touch_id_to_row[str(tid)] for tid in g["touch_id"]]
            t_arr[i] = tactile_frames[rows]
            lux_n = (g["lux"].to_numpy(dtype=np.float32) / 700.0).clip(0.0, 1.0)
            pos_n = np.array([posture_map.get(str(p), 0.0) for p in g["posture"]], dtype=np.float32)
            fam_n = np.array(
                [role_fam_map.get(str(r), 0.0) for r in g["speaker_role"]], dtype=np.float32
            )
            tod_n = (g["start_ts"].dt.hour.to_numpy(dtype=np.float32) / 24.0)
            ctx_arr[i] = np.column_stack([lux_n, pos_n, fam_n, tod_n])
            ev_arr[i] = [ev_to_idx[str(e)] for e in g["event"]]
            va_arr[i] = np.column_stack(
                [
                    g["target_valence"].to_numpy(dtype=np.float32),
                    g["target_arousal"].to_numpy(dtype=np.float32),
                ]
            )
            pi_arr[i] = g[["p_cheerful", "p_shy", "p_energetic", "p_affectionate"]].to_numpy(
                dtype=np.float32
            )
            g_arr[i] = [gest_to_idx[str(x)] for x in g["target_gesture"]]
            tac_arr[i] = [touch_id_to_cls[str(tid)] for tid in g["touch_id"]]
            rew_arr[i] = g["reward"].to_numpy(dtype=np.float32)
            day_arr[i] = g["day"].to_numpy(dtype=np.float32)

        return {
            "touch": torch.from_numpy(t_arr),
            "ctx": torch.from_numpy(ctx_arr),
            "ev": torch.from_numpy(ev_arr),
            "va": torch.from_numpy(va_arr),
            "pi": torch.from_numpy(pi_arr),
            "gest": torch.from_numpy(g_arr),
            "tac": torch.from_numpy(tac_arr),
            "rew": torch.from_numpy(rew_arr),
            "day": torch.from_numpy(day_arr),
        }

    tr_b = _build_hh_tensors("train", seq_len=36)
    va_b = _build_hh_tensors("val", seq_len=36)
    te_b = _build_hh_tensors("test", seq_len=36)

    params_b2 = list(net.affective_core.parameters()) + list(net.heads.parameters())
    opt_b2 = torch.optim.AdamW(params_b2, lr=3e-3, weight_decay=1e-4)
    sched_b2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b2, T_max=core_epochs)

    print("[INFO] Training Branch 2 (AffectiveCore + Multi-Task Heads)...")
    n_tr_hh = tr_b["touch"].size(0)
    batch_hh = 24
    for ep in range(1, core_epochs + 1):
        net.train()
        perm = torch.randperm(n_tr_hh)
        ep_loss = 0.0
        n_steps = 0
        for s_i in range(0, n_tr_hh, batch_hh):
            idx = perm[s_i : s_i + batch_hh]
            B = idx.size(0)
            pi0 = torch.full((B, 4), 0.25, device=device)
            tau = torch.ones((B, 36, 1), device=device)

            opt_b2.zero_grad()
            out = net.forward_sequence(
                tr_b["touch"][idx].to(device),
                tr_b["ctx"][idx].to(device),
                tr_b["ev"][idx].to(device),
                pi0,
                tr_b["day"][idx].to(device),
                tau,
            )
            l_va = F.huber_loss(out["va"], tr_b["va"][idx].to(device), delta=0.2)
            l_pol = reward_weighted_ce(
                out["logits"].reshape(-1, 12),
                tr_b["gest"][idx].reshape(-1).to(device),
                tr_b["rew"][idx].reshape(-1).to(device),
            )
            l_tac = F.cross_entropy(
                out["tactile_logits"].reshape(-1, 6), tr_b["tac"][idx].reshape(-1).to(device)
            )
            l_pi = F.mse_loss(out["pi"], tr_b["pi"][idx].to(device))
            l_kl, _ = kl_budget_loss(out["pi"][:, 1:, :], out["pi"][:, :-1, :], kappa=0.02)

            loss = 2.0 * l_va + l_pol + 1.0 * l_tac + 5.0 * l_pi + 1.0 * l_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_b2, 2.0)
            opt_b2.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched_b2.step()

        if ep in (1, 5, 10, core_epochs):
            net.eval()
            with torch.inference_mode():
                B_v = va_b["touch"].size(0)
                v_out = net.forward_sequence(
                    va_b["touch"].to(device),
                    va_b["ctx"].to(device),
                    va_b["ev"].to(device),
                    torch.full((B_v, 4), 0.25, device=device),
                    va_b["day"].to(device),
                    torch.ones((B_v, 36, 1), device=device),
                )
                v_va_mae = float(torch.abs(v_out["va"] - va_b["va"]).mean().item())
                v_pol_ce = float(
                    F.cross_entropy(v_out["logits"].reshape(-1, 12), va_b["gest"].reshape(-1)).item()
                )
                v_tac_f1 = float(
                    f1_score(
                        va_b["tac"].reshape(-1).numpy(),
                        v_out["tactile_logits"].argmax(dim=-1).reshape(-1).numpy(),
                        average="macro",
                        zero_division=0,
                    )
                )
            print(
                f"  [Core] Epoch {ep:02d}/{core_epochs} | Loss={ep_loss/n_steps:.4f} | "
                f"Val VA_MAE={v_va_mae:.4f} | Pol_CE={v_pol_ce:.3f} | Touch_F1={v_tac_f1:.4f}"
            )

    # Final Held-Out Test Evaluation
    net.eval()
    with torch.inference_mode():
        B_t = te_b["touch"].size(0)
        t_out = net.forward_sequence(
            te_b["touch"].to(device),
            te_b["ctx"].to(device),
            te_b["ev"].to(device),
            torch.full((B_t, 4), 0.25, device=device),
            te_b["day"].to(device),
            torch.ones((B_t, 36, 1), device=device),
        )
        test_va_mae = float(torch.abs(t_out["va"] - te_b["va"]).mean().item())
        test_pol_ce = float(
            F.cross_entropy(t_out["logits"].reshape(-1, 12), te_b["gest"].reshape(-1)).item()
        )
        test_tac_f1 = float(
            f1_score(
                te_b["tac"].reshape(-1).numpy(),
                t_out["tactile_logits"].argmax(dim=-1).reshape(-1).numpy(),
                average="macro",
                zero_division=0,
            )
        )
        _, test_mean_kl = kl_budget_loss(t_out["pi"][:, 1:, :], t_out["pi"][:, :-1, :])

    # Save checkpoints atomically + prosody scaler stats
    _atomic_save_torch(net.state_dict(), model_dir / "mofbrain_net.pt")
    np.savez(model_dir / "prosody_scaler.npz", mean=p_mean, std=p_std)

    metrics = {
        "n_params": n_params,
        "speaker_eer_pct": eer_pct,
        "speaker_mindcf": min_dcf,
        "prosody_batch_mean_cos": round(last_cos, 4),
        "test_touch_macro_f1": round(test_tac_f1, 4),
        "test_va_mae": round(test_va_mae, 4),
        "test_policy_ce_nats": round(test_pol_ce, 4),
        "test_step_kl_nats": round(float(test_mean_kl.item()), 6),
        "train_time_s": round(time.perf_counter() - t0, 2),
    }
    (model_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("  MOFMIND — DAY 2 MOFBRAIN-NET TRAINING & HELD-OUT TEST METRICS")
    print("=" * 72)
    for k, v in metrics.items():
        print(f"  {k:<28}: {v}")
    print("=" * 72 + "\n")
    return metrics


if __name__ == "__main__":
    train_mofbrain()