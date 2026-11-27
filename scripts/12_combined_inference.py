#!/usr/bin/env python3
"""
STEP 12 — Combined Inference: Model 1 (overall activity) + Model 2 (genuine
simultaneous-event detector).

Model 1 (CrossAttn_Transformer) reads a 20-minute GPS+image sequence and
predicts the primary activity (Harvesting/Unloading/Idle). Its multi-label
training signal (20-window distribution threshold) mostly captures speed
TRANSITIONS within a window, not genuinely simultaneous activity — this is
why Model 1 alone tends to output pairs like "Harvesting + Idle" rather
than the interesting "Harvesting + Unloading".

Model 2 is a single-window binary classifier trained directly against the
instantaneous proximity rule (combine at harvest speed + another vehicle
within 15m RIGHT NOW). It does not suffer from the transition-blending
problem because it never averages over a window.

This script combines them: for each test sequence, Model 1's prediction
is the primary output. If Model 2 fires on the sequence's last (current)
window, the appropriate complementary label is added based on vehicle type:
  - Combine + Model 2 fires  -> ensure Unloading bit is set (transferring out)
  - Grain Kart + Model 2 fires -> ensure Harvesting bit is set (pacing a combine)

The output answers the question we owe Dr. Zhang: does fixing the label
source (single-instant proximity, not window-average) actually produce
genuine Harvesting+Unloading pairs instead of the X+Idle artifact?

Usage:
  python scripts/12_combined_inference.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils.gpu_utils import get_device, set_seeds
from src.data.feature_engineering import FEATURE_COLS

set_seeds(42)
device = get_device()

ACT_NAMES = ["Harvesting", "Loading", "Idle"]
N_CLASSES = 3
GPS_FEATURES = [c for c in FEATURE_COLS if c != "infield_ratio"]
N_GPS = len(GPS_FEATURES)
IMG_FEAT_DIM = 512
SEQ_LEN = 20
THRESH_M1 = 0.40
HARV, UNLD, IDLE = 0, 1, 2


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — CrossAttn_Transformer (must match 08_train_multiarch.py exactly)
# ═══════════════════════════════════════════════════════════════════════════════

class FullFusionTransformer(nn.Module):
    def __init__(self, n_gps, d_model=128, nhead=4, dropout=0.2):
        super().__init__()
        self.gps_proj = nn.Linear(n_gps, d_model)
        self.img_proj = nn.Linear(IMG_FEAT_DIM, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, 256, dropout=dropout, batch_first=True)
        self.gps_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cross   = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm    = nn.LayerNorm(d_model)
        self.head    = nn.Sequential(nn.Linear(d_model*2, 128), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(128, 3))

    def forward(self, gps, imgs):
        g = self.gps_enc(self.gps_proj(gps))
        v = self.img_proj(imgs)
        ctx, _ = self.cross(g, v, v)
        ctx = self.norm(ctx)
        return self.head(torch.cat([g.mean(dim=1), ctx.mean(dim=1)], dim=1))


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — SimultaneousDetector (must match 10_train_simultaneous_detector.py)
# ═══════════════════════════════════════════════════════════════════════════════

class SimultaneousDetector(nn.Module):
    def __init__(self, n_gps, img_dim=IMG_FEAT_DIM, hidden=128, dropout=0.3):
        super().__init__()
        self.img_proj = nn.Sequential(nn.Linear(img_dim, 128), nn.ReLU(), nn.Dropout(dropout))
        self.net = nn.Sequential(
            nn.Linear(n_gps + 128, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1))

    def forward(self, gps, img):
        i = self.img_proj(img)
        return self.net(torch.cat([gps, i], dim=1)).squeeze(-1)


def label_str(vec):
    acts = [ACT_NAMES[i] for i, v in enumerate(vec) if v == 1]
    return " + ".join(acts) if acts else "None"


def main():
    print("=" * 70)
    print("  STEP 12 — Combined Inference: Model 1 (activity) + Model 2 (proximity)")
    print("=" * 70)

    df = pd.read_csv("data/processed/activity_features.csv")
    mask = (
        ((df.activity_name == "Harvesting") & (
            (df.gt_ratio > 0) |
            ((df.is_combine == 1) & (df.infield_ratio > 0.8) &
             (df.speed_mean > 0.045) & (df.speed_mean < 5.0))
        )) |
        ((df.activity_name == "Loading") & (df.gt_ratio > 0)) |
        ((df.activity_name == "Idle")      & (df.gt_ratio > 0.3))
    )
    df_use = df[mask].reset_index(drop=True)
    print(f"  GT-filtered windows: {len(df_use):,}")

    for col in GPS_FEATURES:
        if col not in df_use.columns: df_use[col] = 0.0
        df_use[col] = df_use[col].fillna(df_use[col].median())

    # ── Model 1's GPS scaler (fit on all filtered windows, same as 08) ────────
    sc_m1 = StandardScaler()
    Xg_m1 = sc_m1.fit_transform(df_use[GPS_FEATURES].values.astype(np.float32))

    # ── Image features (cached) ───────────────────────────────────────────────
    img_feat_cache = Path("data/processed/img_features.npy")
    idx_cache      = Path("data/processed/img_features_idx.npy")
    all_img_feats  = np.load(str(img_feat_cache))
    cached_idx     = np.load(str(idx_cache))
    idx_to_pos = {idx: pos for pos, idx in enumerate(cached_idx)}
    Xi = np.zeros((len(df_use), IMG_FEAT_DIM), dtype=np.float32)
    for i, orig_idx in enumerate(df_use.index):
        if orig_idx in idx_to_pos:
            Xi[i] = all_img_feats[idx_to_pos[orig_idx]]

    # ── Model 1's training labels (20-window distribution threshold) ─────────
    ML_GT_FRAC = 0.10
    LABEL_MAP = {0: 0, 1: 1, 3: 2}
    per_win_label = np.full(len(df_use), -1, dtype=np.int8)
    for i, lab in enumerate(df_use.activity_label.values):
        if lab in LABEL_MAP:
            per_win_label[i] = LABEL_MAP[lab]

    def make_ml_label(window_indices):
        counts = np.zeros(N_CLASSES, np.float32); valid = 0
        for lab in per_win_label[window_indices]:
            if lab >= 0: counts[lab] += 1; valid += 1
        if valid == 0: return counts
        return (counts / valid >= ML_GT_FRAC).astype(np.float32)

    # ── Build sequences (same grouping/stride as 08) — track LAST window index
    group_cols = ["file_idx", "vehicle_id"] if "vehicle_id" in df_use.columns else ["file_idx"]
    gps_seqs, img_seqs, labs, last_win_idx = [], [], [], []
    for gkey, grp in df_use.groupby(group_cols):
        idxs = grp.index.values
        n, sl = len(idxs), SEQ_LEN
        if n < sl:
            pad_g = np.zeros((sl, N_GPS), np.float32); pad_i = np.zeros((sl, IMG_FEAT_DIM), np.float32)
            pad_g[-n:] = Xg_m1[idxs]; pad_i[-n:] = Xi[idxs]
            gps_seqs.append(pad_g); img_seqs.append(pad_i)
            labs.append(make_ml_label(idxs)); last_win_idx.append(idxs[-1])
        else:
            stride = max(1, round(sl * 0.15))
            for s in range(0, n - sl + 1, stride):
                wi = idxs[s:s+sl]
                gps_seqs.append(Xg_m1[wi]); img_seqs.append(Xi[wi])
                labs.append(make_ml_label(wi)); last_win_idx.append(wi[-1])

    gps_seqs = np.array(gps_seqs, np.float32)
    img_seqs = np.array(img_seqs, np.float32)
    labs     = np.array(labs, np.float32)
    last_win_idx = np.array(last_win_idx)
    print(f"  Sequences: {len(labs):,}")

    # ── Reproduce the EXACT same test split used in 08_train_multiarch.py ────
    y_single = labs.argmax(axis=1)
    idx = np.arange(len(labs))
    from collections import Counter
    counts_check = Counter(y_single.tolist())
    can_strat = all(v >= 2 for v in counts_check.values())
    strat = y_single if can_strat else None
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, stratify=strat, random_state=42)
    strat_tmp = y_single[idx_tmp] if can_strat else None
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, stratify=strat_tmp, random_state=42)
    print(f"  Test sequences: {len(idx_te):,}")

    # ── Model 2's GPS scaler (re-fit identically to 10_train_simultaneous_detector.py)
    speed = df_use["speed_mean"].values.astype(np.float32)
    min_dist = df_use["min_dist"].values.astype(np.float32) if "min_dist" in df_use.columns else np.full(len(df_use), 9999.0, np.float32)
    n_combine_nearby = df_use["n_combine_nearby"].values.astype(np.float32) if "n_combine_nearby" in df_use.columns else np.zeros(len(df_use), np.float32)
    is_combine = df_use["is_combine"].values.astype(bool) if "is_combine" in df_use.columns else np.zeros(len(df_use), bool)
    is_kart    = df_use["is_kart"].values.astype(bool) if "is_kart" in df_use.columns else np.zeros(len(df_use), bool)
    harvest_pace = (speed >= 0.5) & (speed <= 4.5)
    close_by = min_dist <= 15.0
    combine_transferring = is_combine & harvest_pace & close_by
    kart_pacing_combine  = is_kart & harvest_pace & close_by & (n_combine_nearby >= 1)

    sc_m2 = StandardScaler()
    Xg_m2_full = sc_m2.fit_transform(df_use[GPS_FEATURES].values.astype(np.float32))

    # ── Load models ────────────────────────────────────────────────────────────
    m1 = FullFusionTransformer(N_GPS).to(device)
    ck1 = torch.load("outputs/checkpoints/multiarch/CrossAttn_Transformer.pth",
                      map_location=device, weights_only=False)
    m1.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck1.items()}, strict=False)
    m1.eval()

    m2 = SimultaneousDetector(N_GPS).to(device)
    ck2 = torch.load("outputs/checkpoints/simultaneous_detector.pth",
                      map_location=device, weights_only=True)
    m2.load_state_dict(ck2)
    m2.eval()

    m2_results_path = Path("outputs/metrics/simultaneous_detector_results.json")
    m2_thresh = 0.5
    if m2_results_path.exists():
        with open(m2_results_path) as f:
            m2_meta = json.load(f)
        m2_thresh = m2_meta.get("selected_threshold", 0.5)
    print(f"  Model 2 threshold: {m2_thresh:.2f}")

    # ── Run combined inference on the test set ────────────────────────────────
    print(f"\n{'='*70}")
    print("  COMBINED PREDICTIONS (test set)")
    print(f"{'='*70}")

    m1_only_pairs, combined_pairs = [], []
    n_m2_fired = 0
    rows_out = []

    with torch.no_grad():
        for idx_i in idx_te:
            gps_t = torch.from_numpy(gps_seqs[idx_i]).float().unsqueeze(0).to(device)
            img_t = torch.from_numpy(img_seqs[idx_i]).float().unsqueeze(0).to(device)
            logits1 = m1(gps_t, img_t)
            probs1 = logits1.sigmoid().cpu().numpy()[0]
            pred1 = (probs1 > THRESH_M1).astype(int)

            last_idx = last_win_idx[idx_i]
            gps2 = torch.from_numpy(Xg_m2_full[last_idx]).float().unsqueeze(0).to(device)
            img2 = torch.from_numpy(Xi[last_idx]).float().unsqueeze(0).to(device)
            prob2 = m2(gps2, img2).sigmoid().item()
            fired = prob2 > m2_thresh

            combined = pred1.copy()
            added = None
            if fired:
                n_m2_fired += 1
                # Model 2 confirms genuine activity is happening RIGHT NOW at
                # this instant — that directly contradicts "Idle" for the same
                # moment, so clear Idle rather than stacking it on top.
                if is_combine[last_idx] and combined[UNLD] == 0:
                    combined[UNLD] = 1; combined[IDLE] = 0
                    added = "Unloading (combine transferring), Idle cleared"
                elif is_kart[last_idx] and combined[HARV] == 0:
                    combined[HARV] = 1; combined[IDLE] = 0
                    added = "Harvesting (kart pacing combine), Idle cleared"

            if pred1.sum() >= 2:
                m1_only_pairs.append(label_str(pred1))
            if combined.sum() >= 2:
                combined_pairs.append(label_str(combined))

            rows_out.append({
                "vehicle": "Combine" if is_combine[last_idx] else ("Grain Kart" if is_kart[last_idx] else "Truck"),
                "model1_label": label_str(pred1),
                "model2_prob": round(float(prob2), 3),
                "model2_fired": bool(fired),
                "combined_label": label_str(combined),
                "label_changed": added is not None,
                "added": added,
            })

    print(f"\n  Model 2 fired on {n_m2_fired} / {len(idx_te)} test sequences ({n_m2_fired/len(idx_te)*100:.1f}%)")
    n_changed = sum(1 for r in rows_out if r["label_changed"])
    print(f"  Combined output differs from Model 1 alone on {n_changed} sequences")

    print(f"\n  Model 1 ALONE — multi-label pair distribution:")
    from collections import Counter as C
    for pair, cnt in C(m1_only_pairs).most_common():
        print(f"    {pair:<30} {cnt}")

    print(f"\n  COMBINED (Model 1 + Model 2) — multi-label pair distribution:")
    for pair, cnt in C(combined_pairs).most_common():
        print(f"    {pair:<30} {cnt}")

    n_harv_unld_m1 = sum(1 for p in m1_only_pairs if p == "Harvesting + Unloading")
    n_harv_unld_combined = sum(1 for p in combined_pairs if "Harvesting" in p and "Loading" in p)
    print(f"\n  'Harvesting + Unloading' pairs — Model 1 alone: {n_harv_unld_m1}  |  Combined: {n_harv_unld_combined}")

    print(f"\n  Sample of changed predictions:")
    shown = 0
    for r in rows_out:
        if r["label_changed"] and shown < 10:
            print(f"    [{r['vehicle']:<10}] Model1={r['model1_label']:<25} "
                  f"M2_prob={r['model2_prob']:.2f} -> Combined={r['combined_label']:<30} ({r['added']})")
            shown += 1

    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
    with open("outputs/metrics/combined_inference_results.json", "w") as f:
        json.dump({
            "n_test": len(idx_te),
            "n_model2_fired": n_m2_fired,
            "n_label_changed": n_changed,
            "model1_pair_distribution": dict(C(m1_only_pairs)),
            "combined_pair_distribution": dict(C(combined_pairs)),
            "harvesting_unloading_pairs_model1": n_harv_unld_m1,
            "harvesting_unloading_pairs_combined": n_harv_unld_combined,
            "rows": rows_out,
        }, f, indent=2)
    print(f"\n  Saved -> outputs/metrics/combined_inference_results.json")


if __name__ == "__main__":
    main()
