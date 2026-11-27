#!/usr/bin/env python3
"""
STEP 9 — Show real multi-label predictions from CrossAttn_BiLSTM.

Loads the trained best model, runs inference on the test set,
and prints a table of interesting multi-label examples:
  - Pure single-label predictions
  - Multi-label (2 or 3 simultaneous activities)
  - Misclassifications

Usage:
  python scripts/09_show_multilabel_examples.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from PIL import Image

from src.utils.gpu_utils import get_device, set_seeds
from src.data.feature_engineering import FEATURE_COLS

set_seeds(42)
device = get_device()

ACT_NAMES = ["Harvesting", "Loading", "Idle"]  # Transporting excluded — no GT annotations
IMG_DIR   = Path("data/images")
IMG_FEAT_DIM = 512
THRESH       = 0.40  # lower than 0.5 to capture co-occurring activities
ML_GT_FRAC   = 0.10   # must match 08_train_multiarch.py

GPS_FEATURES = [c for c in FEATURE_COLS if c != "infield_ratio"]
N_GPS = len(GPS_FEATURES)
SEQ_LEN = 20   # must match 08_train_multiarch.py --seq_len default


# ── same model classes as 08 ─────────────────────────────────────────────────

class CrossAttentionModel(nn.Module):
    def __init__(self, n_gps, hidden=256, n_heads=4, dropout=0.35):
        super().__init__()
        self.lstm   = nn.LSTM(n_gps, hidden, 2, batch_first=True,
                              bidirectional=True, dropout=dropout)
        d = hidden * 2
        self.q_proj = nn.Linear(d, d)
        self.kv_proj= nn.Linear(IMG_FEAT_DIM, d)
        self.attn   = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm   = nn.LayerNorm(d)
        self.head   = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d*2, 256), nn.ReLU(),
            nn.Dropout(dropout*0.5), nn.Linear(256, 3))

    def forward(self, gps, imgs):
        h, _   = self.lstm(gps)
        h_last = h[:, -1:, :]
        kv     = self.kv_proj(imgs)
        q      = self.q_proj(h_last)
        ctx, _ = self.attn(q, kv, kv)
        ctx    = self.norm(ctx.squeeze(1))
        return self.head(torch.cat([h_last.squeeze(1), ctx], dim=1))


class MultiArchDS(Dataset):
    def __init__(self, gps_seqs, img_seqs, labels):
        self.gps  = torch.from_numpy(gps_seqs).float()
        self.imgs = torch.from_numpy(img_seqs).float()
        self.y    = torch.from_numpy(labels).float()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.gps[i], self.imgs[i], self.y[i]


# ── load & prepare data (mirrors 08_train_multiarch exactly) ─────────────────

def load_data():
    df = pd.read_csv("data/processed/activity_features.csv")
    print(f"  Windows loaded: {len(df):,}")

    # Same GT filter as step 08 — Transporting excluded (no GT annotations)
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

    # Image features — re-align with df_use original index
    img_feat_cache = Path("data/processed/img_features.npy")
    idx_cache      = Path("data/processed/img_features_idx.npy")
    if not img_feat_cache.exists():
        print("ERROR: run 08_train_multiarch.py first to cache img_features.npy")
        sys.exit(1)
    all_img_feats = np.load(str(img_feat_cache))
    if idx_cache.exists():
        cached_idx = np.load(str(idx_cache))
        idx_to_pos = {int(idx): pos for pos, idx in enumerate(cached_idx)}
        Xi = np.zeros((len(df_use), IMG_FEAT_DIM), dtype=np.float32)
        for i, orig_idx in enumerate(df_use.index):
            if int(orig_idx) in idx_to_pos:
                Xi[i] = all_img_feats[idx_to_pos[int(orig_idx)]]
    else:
        Xi = all_img_feats[:len(df_use)]
    print(f"  Image features aligned: {Xi.shape}")

    # Per-window label mapped to 3-class (Harvesting=0, Unloading=1, Idle=2; Transporting dropped)
    LABEL_MAP = {0: 0, 1: 1, 3: 2}
    win_label = np.full(len(df_use), -1, dtype=np.int8)
    for i, lab in enumerate(df_use.activity_label.values):
        if lab in LABEL_MAP:
            win_label[i] = LABEL_MAP[int(lab)]

    # GPS scaling
    sc = StandardScaler()
    Xg_all = df_use[GPS_FEATURES].values.astype(np.float32)

    # Build sequences per file.
    # TRUE multi-label GT: a sequence carries ALL activity labels that appear
    # in its 20-window history (activity transitions within the window = multi-label).
    # Group by vehicle within each file so sequences never mix vehicles.
    # Use (file_idx, machine_id) if available, else (file_idx, veh_combine, veh_truck, veh_kart).
    if "machine_id" in df_use.columns:
        group_cols = ["file_idx", "machine_id"]
    elif "vehicle_id" in df_use.columns:
        group_cols = ["file_idx", "vehicle_id"]
    else:
        # Derive a vehicle key from one-hot vehicle flags
        def _veh_key(row):
            if row.get("veh_combine", 0): return "combine"
            if row.get("veh_truck",   0): return "truck"
            return "kart"
        df_use = df_use.copy()
        df_use["_veh"] = df_use.apply(_veh_key, axis=1)
        group_cols = ["file_idx", "_veh"]

    print(f"  Building sequences (seq_len={SEQ_LEN}, grouped by {group_cols})...")
    gps_seqs, img_seqs, labs, meta_rows = [], [], [], []
    for _, grp in df_use.groupby(group_cols):
        idxs = grp.index.values
        n, sl = len(idxs), SEQ_LEN
        def make_ml(window_indices):
            """Label is 1 only if it appears in ≥ML_GT_FRAC of windows."""
            counts = np.zeros(3, np.float32)
            valid  = 0
            for lab in win_label[window_indices]:
                if lab >= 0:
                    counts[lab] += 1
                    valid += 1
            if valid == 0:
                return counts
            return (counts / valid >= ML_GT_FRAC).astype(np.float32)

        if n < sl:
            pad_g = np.zeros((sl, N_GPS),       np.float32)
            pad_i = np.zeros((sl, IMG_FEAT_DIM), np.float32)
            pad_g[-n:] = Xg_all[idxs]; pad_i[-n:] = Xi[idxs]
            gps_seqs.append(pad_g); img_seqs.append(pad_i)
            labs.append(make_ml(idxs)); meta_rows.append(idxs[-1])
        else:
            for s in range(0, n - sl + 1, max(1, sl // 6)):
                wi = idxs[s:s+sl]
                gps_seqs.append(Xg_all[wi]); img_seqs.append(Xi[wi])
                labs.append(make_ml(wi)); meta_rows.append(wi[-1])

    gps_seqs = np.array(gps_seqs, np.float32)
    img_seqs = np.array(img_seqs, np.float32)
    labs     = np.array(labs,     np.float32)
    print(f"  Total sequences: {len(labs):,}")

    # Scale GPS — fit on train, apply to all
    y_single = labs.argmax(axis=1)
    idx      = np.arange(len(labs))
    # stratify only when every class has >= 2 members
    from collections import Counter
    counts = Counter(y_single.tolist())
    can_stratify = all(v >= 2 for v in counts.values())
    strat = y_single if can_stratify else None
    if not can_stratify:
        print(f"  Warning: rare classes {[k for k,v in counts.items() if v<2]} — skipping stratify")
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30,
                                        stratify=strat, random_state=42)
    strat_tmp = y_single[idx_tmp] if can_stratify else None
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50,
                                        stratify=strat_tmp, random_state=42)
    sc.fit(gps_seqs[idx_tr].reshape(-1, N_GPS))
    shape = gps_seqs.shape
    gps_seqs = sc.transform(gps_seqs.reshape(-1, N_GPS)).reshape(shape)

    print(f"  Test set: {len(idx_te):,} sequences")
    df_meta = df_use.iloc[[meta_rows[i] for i in idx_te]].reset_index(drop=True)
    return (gps_seqs[idx_te], img_seqs[idx_te],
            labs[idx_te], df_meta)


# ── run inference ─────────────────────────────────────────────────────────────

def run_inference(gps_te, img_te, lab_te):
    ckpt_path = Path("outputs/checkpoints/multiarch/CrossAttn_BiLSTM.pth")
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found at {ckpt_path}")
        print("  Run: python scripts/08_train_multiarch.py --no_wandb")
        sys.exit(1)

    model = CrossAttentionModel(N_GPS).to(device)
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    # handle possible compile wrapper
    raw = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(raw, strict=False)
    model.eval()
    print(f"  Loaded checkpoint: {ckpt_path}")

    ds = MultiArchDS(gps_te, img_te, lab_te)
    dl = DataLoader(ds, batch_size=256, shuffle=False)

    all_logits, all_y = [], []
    with torch.no_grad():
        for gps, imgs, yb in dl:
            logits = model(gps.to(device), imgs.to(device))
            all_logits.append(logits.cpu())
            all_y.append(yb)

    logits = torch.cat(all_logits)
    probs  = torch.sigmoid(logits).numpy()
    y_true = torch.cat(all_y).numpy()
    y_pred = (probs >= THRESH).astype(int)

    return probs, y_pred, y_true


# ── print results ─────────────────────────────────────────────────────────────

def label_str(arr):
    acts = [ACT_NAMES[i] for i, v in enumerate(arr) if v == 1]
    return " + ".join(acts) if acts else "None"


def prob_str(p):
    return "  ".join(f"{ACT_NAMES[i][0]}={p[i]:.2f}" for i in range(3))


def print_table(title, rows, df_meta):
    print(f"\n{'═'*95}")
    print(f"  {title}")
    print(f"{'═'*95}")
    print(f"  {'#':<4} {'Vehicle':<12} {'In-field':<10} {'Speed(m/s)':<12} "
          f"{'Ground Truth':<30} {'Predicted':<30} {'Match'}")
    print(f"  {'─'*4} {'─'*12} {'─'*10} {'─'*12} {'─'*30} {'─'*30} {'─'*5}")
    for i, idx in enumerate(rows):
        row  = df_meta.iloc[idx]
        veh  = "Combine" if row.get("veh_combine", 0) else \
               "Truck"   if row.get("veh_truck", 0)   else "Grain Kart"
        inf  = "In-field"  if row.get("infield_ratio", 0) >= 0.5 else "Off-field"
        spd  = f"{row.get('speed_mean', 0):.2f}"
        gt   = label_str(y_true[idx])
        pr   = label_str(y_pred[idx])
        match = "✓" if np.array_equal(y_true[idx], y_pred[idx]) else "✗"
        print(f"  {i+1:<4} {veh:<12} {inf:<10} {spd:<12} {gt:<30} {pr:<30} {match}")
        # print raw probs on next line
        print(f"       probs: {prob_str(probs[idx])}")
    print()


def main():
    print("="*60)
    print("  STEP 9 — Multi-label Prediction Examples")
    print(f"  Model: CrossAttn-BiLSTM  |  Threshold: {THRESH}")
    print("="*60)

    gps_te, img_te, lab_te, df_meta = load_data()
    global probs, y_pred, y_true
    probs, y_pred, y_true = run_inference(gps_te, img_te, lab_te)

    # overall metrics
    exact = np.mean(np.all(y_pred == y_true, axis=1))
    f1s   = f1_score(y_true, y_pred, average="samples", zero_division=0)
    print(f"\n  Test set: {len(y_true)} windows")
    print(f"  Exact-match accuracy : {exact*100:.2f}%")
    print(f"  F1-samples           : {f1s:.4f}")
    per_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for name, f in zip(ACT_NAMES, per_f1):
        print(f"    {name:<15}: F1={f:.4f}")

    # ── find interesting examples ─────────────────────────────────────────────

    n_active = y_true.sum(axis=1)       # number of active labels per window
    n_pred   = y_pred.sum(axis=1)
    correct  = np.all(y_pred == y_true, axis=1)

    # 1. Correct SINGLE-label examples (one from each class)
    single_correct = []
    for cls in range(3):
        mask = correct & (n_active == 1) & (y_true[:, cls] == 1)
        idxs = np.where(mask)[0]
        if len(idxs) > 0:
            single_correct.append(idxs[0])
    print_table("Table A · Correct Single-Label Predictions", single_correct, df_meta)

    # 2. Correct MULTI-label examples (2+ simultaneous activities)
    multi_correct = np.where(correct & (n_active >= 2))[0]
    print_table("Table B · Correct Multi-Label Predictions (2+ simultaneous activities)",
                multi_correct[:min(10, len(multi_correct))], df_meta)

    # 2b. Save ALL correct multi-label examples (all vehicle types) to CSV for paper
    import csv
    csv_rows = []
    for idx in multi_correct:
        row = df_meta.iloc[idx]
        veh = "Combine" if row.get("veh_combine", 0) else \
              "Truck"   if row.get("veh_truck", 0)   else "Grain Kart"
        csv_rows.append({
            "vehicle_type": veh,
            "in_field": "In-field" if row.get("infield_ratio", 0) >= 0.5 else "Off-field",
            "speed_mean_mps": round(float(row.get("speed_mean", 0)), 3),
            "gt_labels": label_str(y_true[idx]),
            "pred_labels": label_str(y_pred[idx]),
            "harvesting_prob": round(float(probs[idx][0]), 3),
            "unloading_prob": round(float(probs[idx][1]), 3),
            "idle_prob": round(float(probs[idx][2]), 3),
        })
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
    with open("outputs/metrics/multilabel_examples_full.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()) if csv_rows else
                                 ["vehicle_type","in_field","speed_mean_mps","gt_labels","pred_labels",
                                  "harvesting_prob","unloading_prob","idle_prob"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\n  Saved {len(csv_rows)} correct multi-label examples (all vehicle types) "
          f"→ outputs/metrics/multilabel_examples_full.csv")
    vt_counts = {}
    for r in csv_rows:
        vt_counts[r["vehicle_type"]] = vt_counts.get(r["vehicle_type"], 0) + 1
    print(f"  Vehicle-type breakdown of correct multi-label examples: {vt_counts}")

    # 3. Triple-label examples (all classes)
    triple = np.where(n_active >= 3)[0]
    if len(triple):
        print_table("Table C · Triple-Label Windows (≥3 simultaneous activities)",
                    triple[:min(8, len(triple))], df_meta)
    else:
        print("\n  (No triple-label windows in test set)")

    # 4. Misclassifications
    wrong = np.where(~correct)[0]
    print_table("Table D · Misclassifications (errors — for honest reporting)",
                wrong[:min(8, len(wrong))], df_meta)

    # 5. Summary breakdown: how many windows had N active labels
    print(f"\n{'═'*60}")
    print("  Label-count distribution in test set")
    print(f"{'═'*60}")
    print(f"  {'Active labels':<18} {'GT windows':>12} {'Pred windows':>14}")
    for k in range(5):
        gt_n = int((n_active == k).sum())
        pr_n = int((n_pred   == k).sum())
        bar  = "█" * min(40, gt_n // max(1, len(y_true) // 40))
        print(f"  {k} label(s)         {gt_n:>12,}   {pr_n:>12,}   {bar}")

    # 6. Save results to JSON
    out = {
        "n_test": int(len(y_true)),
        "exact_match_pct": float(exact * 100),
        "f1_samples": float(f1s),
        "per_class_f1": {n: float(f) for n, f in zip(ACT_NAMES, per_f1)},
        "multi_label_windows_gt": int((n_active >= 2).sum()),
        "multi_label_windows_pred": int((n_pred >= 2).sum()),
        "correct_multi_label": int((correct & (n_active >= 2)).sum()),
    }
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
    with open("outputs/metrics/multilabel_examples.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved summary → outputs/metrics/multilabel_examples.json")


if __name__ == "__main__":
    main()
