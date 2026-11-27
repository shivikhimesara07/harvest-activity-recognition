#!/usr/bin/env python3
"""
STEP 5 — In-field / Off-field classifier using GPS features only.

Replaces the paper's rule-based in-field classification with ML.
Uses the 32 kinematic window features — no images needed.

Models trained (both reported):
  1. Random Forest  — fast baseline, interpretable
  2. XGBoost        — gradient boosted trees, usually best on tabular GPS
  3. MLP (PyTorch)  — GPU-accelerated neural net

Why GPS-only first?
  The in-field label is defined by field boundary polygons (stored in the
  MAT file). The GPS features (speed pattern, bearing variance, proximity
  to other vehicles) capture whether a vehicle is working inside a field
  without needing satellite imagery — and give us a strong baseline before
  adding the CNN image stream.

Usage:
  python scripts/05_train_infield_gps.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from src.data.feature_engineering import FEATURE_COLS
from src.utils.gpu_utils import get_device, set_seeds

set_seeds(42)
device = get_device()
Path("outputs/plots").mkdir(parents=True, exist_ok=True)
Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
Path("outputs/checkpoints/infield_mlp").mkdir(parents=True, exist_ok=True)


# ── MLP models ────────────────────────────────────────────────────────────────
class InfieldMLP(nn.Module):
    def __init__(self, n_feat, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2), nn.ReLU(),
            nn.Linear(hidden//2, 2),
        )
    def forward(self, x): return self.net(x)


class ImageMLP(nn.Module):
    """Image-only in-field classifier using cached ResNet18 features."""
    def __init__(self, img_dim=512, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Dropout(dropout*0.5),
            nn.Linear(hidden//2, 2),
        )
    def forward(self, x): return self.net(x)


class GPSImageMLP(nn.Module):
    """GPS + Image fusion in-field classifier."""
    def __init__(self, n_gps, img_dim=512, hidden=256, dropout=0.3):
        super().__init__()
        self.gps_enc = nn.Sequential(
            nn.Linear(n_gps, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.img_enc = nn.Sequential(
            nn.Linear(img_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(
            nn.Linear(hidden*2, hidden), nn.ReLU(), nn.Dropout(dropout*0.5),
            nn.Linear(hidden, 2))
    def forward(self, gps, img):
        return self.head(torch.cat([self.gps_enc(gps), self.img_enc(img)], dim=1))


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred)
    cm_n = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontweight="bold")
    for ax, data, fmt, t in zip(axes, [cm_n, cm], [".1%", "d"],
                                  ["Row % (normalised)", "Raw counts"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=["Off-field", "In-field"],
                    yticklabels=["Off-field", "In-field"],
                    ax=ax, linewidths=0.5, square=True, annot_kws={"size": 12})
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(t)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {path}")


def print_metrics(name, y_true, y_pred, y_prob):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc  = roc_auc_score(y_true, y_prob)
    print(f"\n  [{name}]")
    print(f"    Accuracy : {acc*100:.2f}%")
    print(f"    F1 (wtd) : {f1:.4f}")
    print(f"    ROC-AUC  : {auc:.4f}")
    print(classification_report(y_true, y_pred,
          target_names=["Off-field", "In-field"], zero_division=0))
    return dict(accuracy=acc, f1_weighted=f1, roc_auc=auc)


def main():
    feat_csv = Path("data/processed/activity_features.csv")
    if not feat_csv.exists():
        print("ERROR: run step 1b first: python scripts/01b_build_features.py")
        sys.exit(1)

    print("="*60)
    print("  STEP 5 — In-field / Off-field (GPS features)")
    print("="*60)

    df = pd.read_csv(str(feat_csv))
    print(f"  Windows loaded: {len(df):,}")

    # Build binary in-field label from infield_ratio
    # A window is "in-field" if the majority of GPS points in it are in-field
    df["label_infield"] = (df["infield_ratio"] >= 0.5).astype(int)
    print(f"  In-field windows : {df['label_infield'].sum():,}  "
          f"({df['label_infield'].mean()*100:.1f}%)")
    print(f"  Off-field windows: {(df['label_infield']==0).sum():,}")

    # Remove infield_ratio — it IS the label (direct leak → fake 100% accuracy)
    FEAT = [c for c in FEATURE_COLS if c != "infield_ratio"]
    for col in FEAT:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = df[col].fillna(df[col].median())

    X = df[FEAT].values.astype(np.float32)
    y = df["label_infield"].values.astype(np.int64)

    all_idx = np.arange(len(y))
    tr_idx, tmp_idx, y_tr, y_tmp = train_test_split(all_idx, y, test_size=0.30,
                                                      stratify=y, random_state=42)
    va_idx, te_idx, y_va, y_te   = train_test_split(tmp_idx, y_tmp, test_size=0.50,
                                                      stratify=y_tmp, random_state=42)
    X_tr = X[tr_idx]; X_va = X[va_idx]; X_te = X[te_idx]
    print(f"\n  Split: train={len(y_tr):,}  val={len(y_va):,}  test={len(y_te):,}")

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_va_s = sc.transform(X_va)
    X_te_s = sc.transform(X_te)

    results = {}

    # ── 1. Random Forest ──────────────────────────────────────────────────────
    print("\n  Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=20,
                                 class_weight="balanced",
                                 n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    y_pred_rf = rf.predict(X_te)
    y_prob_rf = rf.predict_proba(X_te)[:, 1]
    results["random_forest"] = print_metrics("Random Forest", y_te, y_pred_rf, y_prob_rf)
    plot_confusion(y_te, y_pred_rf, "In-field Classifier — Random Forest",
                   "outputs/plots/infield_rf_confusion.png")

    # Feature importance
    imp = pd.Series(rf.feature_importances_, index=FEAT).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    imp.head(15).plot(kind="bar", ax=ax, color="#3B82F6")
    ax.set_title("Top-15 GPS Feature Importances (Random Forest)", fontweight="bold")
    ax.set_ylabel("Importance"); plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig("outputs/plots/infield_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Feature importance → outputs/plots/infield_feature_importance.png")

    # Try XGBoost if available
    try:
        from xgboost import XGBClassifier
        print("\n  Training XGBoost...")
        scale_pos = float((y_tr == 0).sum()) / float((y_tr == 1).sum() + 1e-6)
        xgb = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
                             scale_pos_weight=scale_pos,
                             tree_method="hist", device="cuda" if device.type=="cuda" else "cpu",
                             random_state=42, eval_metric="logloss",
                             early_stopping_rounds=20)
        xgb.fit(X_tr_s, y_tr, eval_set=[(X_va_s, y_va)], verbose=False)
        y_pred_xgb = xgb.predict(X_te_s)
        y_prob_xgb = xgb.predict_proba(X_te_s)[:, 1]
        results["xgboost"] = print_metrics("XGBoost", y_te, y_pred_xgb, y_prob_xgb)
        plot_confusion(y_te, y_pred_xgb, "In-field Classifier — XGBoost",
                       "outputs/plots/infield_xgb_confusion.png")
    except ImportError:
        print("  XGBoost not installed — skipping (pip install xgboost)")

    # ── 2. MLP on GPU ─────────────────────────────────────────────────────────
    print(f"\n  Training MLP on {device}...")
    AMP = device.type == "cuda"
    try:
        from torch.amp import GradScaler, autocast
        scaler = GradScaler("cuda", enabled=AMP)
        cast   = lambda: autocast("cuda", enabled=AMP)
    except ImportError:
        from torch.cuda.amp import GradScaler, autocast
        scaler = GradScaler(enabled=AMP)
        cast   = lambda: autocast(enabled=AMP)

    def to_dl(Xs, ys, shuffle):
        t = TensorDataset(torch.from_numpy(Xs).float(),
                          torch.from_numpy(ys).long())
        return DataLoader(t, batch_size=512, shuffle=shuffle,
                          num_workers=4 if AMP else 0, pin_memory=AMP)

    tr_dl = to_dl(X_tr_s, y_tr, True)
    va_dl = to_dl(X_va_s, y_va, False)
    te_dl = to_dl(X_te_s, y_te, False)

    # Class weight for imbalance
    pos_w = float((y_tr == 0).sum()) / float((y_tr == 1).sum() + 1e-6)
    cw = torch.tensor([1.0, pos_w], dtype=torch.float32).to(device)

    model = InfieldMLP(len(FEAT), hidden=512, dropout=0.3).to(device)
    try: model = torch.compile(model)
    except Exception: pass

    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
    crit  = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    best_va = 0.0; best_ep = 0; stale = 0
    ckpt = "outputs/checkpoints/infield_mlp/best.pth"
    hist = {"tr": [], "va": []}

    for ep in range(1, 101):
        model.train(); tc = tt = 0
        for Xb, yb in tr_dl:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            with cast(): out = model(Xb); loss = crit(out, yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tc += (out.argmax(1) == yb).sum().item(); tt += len(yb)
        sched.step()
        ta = tc / tt

        model.eval(); vc = vt = 0
        with torch.no_grad():
            for Xb, yb in va_dl:
                out = model(Xb.to(device))
                vc += (out.argmax(1) == yb.to(device)).sum().item(); vt += len(yb)
        va = vc / vt
        hist["tr"].append(ta); hist["va"].append(va)
        if ep % 10 == 0:
            print(f"    ep{ep:3d}  train={ta:.4f}  val={va:.4f}")

        if va > best_va:
            best_va = va; best_ep = ep; stale = 0
            torch.save({"state": model.state_dict(), "scaler": sc}, ckpt)
        else:
            stale += 1
            if stale >= 15:
                print(f"    Early stop at ep{best_ep}  best_val={best_va:.4f}"); break

    # Test evaluation
    ckpt_data = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_data["state"])
    model.eval()
    all_p, all_y, all_prob = [], [], []
    with torch.no_grad():
        for Xb, yb in te_dl:
            out  = model(Xb.to(device))
            prob = F.softmax(out, dim=1).cpu().numpy()
            all_p.extend(out.argmax(1).cpu().numpy())
            all_y.extend(yb.numpy())
            all_prob.extend(prob[:, 1])
    results["mlp"] = print_metrics("MLP (GPU)", np.array(all_y),
                                    np.array(all_p), np.array(all_prob))
    plot_confusion(np.array(all_y), np.array(all_p),
                   "In-field Classifier — MLP (GPU)",
                   "outputs/plots/infield_mlp_confusion.png")

    # Training curve
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hist["tr"], label="Train", lw=2, color="#3B82F6")
    ax.plot(hist["va"], label="Val",   lw=2, color="#EF4444", ls="--")
    ax.set_title("MLP Training — In-field / Off-field", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig("outputs/plots/infield_mlp_training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── 3. Image-based models ──────────────────────────────────────────────────
    img_feat_cache = Path("data/processed/img_features.npy")
    idx_cache      = Path("data/processed/img_features_idx.npy")
    if not img_feat_cache.exists():
        print("\n  Skipping image models — run step 8 first to cache img_features.npy")
    else:
        print("\n  Loading cached image features...")
        all_img = np.load(str(img_feat_cache))
        IMG_DIM = all_img.shape[1]

        # Re-align image features to full df rows (same logic as step 08)
        Xi_full = np.zeros((len(df), IMG_DIM), dtype=np.float32)
        if idx_cache.exists():
            cached_idx = np.load(str(idx_cache))
            idx_to_pos = {int(ci): pos for pos, ci in enumerate(cached_idx)}
            for i, orig_idx in enumerate(df.index):
                if int(orig_idx) in idx_to_pos:
                    Xi_full[i] = all_img[idx_to_pos[int(orig_idx)]]
        else:
            Xi_full[:len(all_img)] = all_img[:len(df)]
        print(f"  Image features aligned: {Xi_full.shape}")

        Xi_tr = Xi_full[tr_idx]; Xi_va = Xi_full[va_idx]; Xi_te = Xi_full[te_idx]

        def train_image_model(model, name, tr_g, va_g, te_g,
                               tr_i, va_i, te_i, use_gps=True):
            """Train an image (or GPS+Image) model and return test metrics."""
            opt_i  = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched_i= torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=60, eta_min=1e-5)
            best_va_i = 0.0; stale_i = 0
            ckpt_i = f"outputs/checkpoints/infield_mlp/{name}.pth"

            for ep in range(1, 81):
                model.train(); tc = tt = 0
                idx_b = np.random.permutation(len(tr_g))
                for start in range(0, len(idx_b), 512):
                    b = idx_b[start:start+512]
                    gi = torch.from_numpy(tr_g[b]).float().to(device)
                    ii = torch.from_numpy(tr_i[b]).float().to(device)
                    yb = torch.from_numpy(y_tr[b]).long().to(device)
                    opt_i.zero_grad()
                    with cast():
                        out = model(gi, ii) if use_gps else model(ii)
                        loss = crit(out, yb)
                    scaler.scale(loss).backward(); scaler.step(opt_i); scaler.update()
                    tc += (out.argmax(1) == yb).sum().item(); tt += len(yb)
                sched_i.step()

                model.eval(); vc = vt = 0
                with torch.no_grad():
                    vi = torch.from_numpy(va_g).float().to(device)
                    vii= torch.from_numpy(va_i).float().to(device)
                    vyb= torch.from_numpy(y_va).long().to(device)
                    out_v = model(vi, vii) if use_gps else model(vii)
                    vc = (out_v.argmax(1) == vyb).sum().item(); vt = len(vyb)
                va_acc = vc / vt
                if ep % 20 == 0:
                    print(f"    ep{ep:3d}  train={tc/tt:.4f}  val={va_acc:.4f}")
                if va_acc > best_va_i:
                    best_va_i = va_acc; stale_i = 0
                    torch.save(model.state_dict(), ckpt_i)
                else:
                    stale_i += 1
                    if stale_i >= 15: break

            model.load_state_dict(torch.load(ckpt_i, map_location=device, weights_only=True))
            model.eval()
            with torch.no_grad():
                ti = torch.from_numpy(te_g).float().to(device)
                tii= torch.from_numpy(te_i).float().to(device)
                out_t = model(ti, tii) if use_gps else model(tii)
                prob_t = torch.softmax(out_t, dim=1).cpu().numpy()
            y_pred_t = prob_t.argmax(axis=1)
            return print_metrics(name, y_te, y_pred_t, prob_t[:, 1]), y_pred_t

        # Scale GPS for image models too (reuse sc)
        X_tr_s2 = sc.transform(df[FEAT].values[tr_idx].astype(np.float32))
        X_va_s2 = sc.transform(df[FEAT].values[va_idx].astype(np.float32))
        X_te_s2 = sc.transform(df[FEAT].values[te_idx].astype(np.float32))

        # Image-only MLP
        print(f"\n  Training Image-only MLP on {device}...")
        img_model = ImageMLP(IMG_DIM, hidden=256, dropout=0.3).to(device)
        results["image_mlp"], y_pred_img = train_image_model(
            img_model, "Image_MLP",
            X_tr_s2, X_va_s2, X_te_s2,
            Xi_tr, Xi_va, Xi_te, use_gps=False)
        plot_confusion(y_te, y_pred_img, "In-field — Image MLP",
                       "outputs/plots/infield_image_confusion.png")

        # GPS + Image fusion MLP
        print(f"\n  Training GPS+Image Fusion MLP on {device}...")
        fusion_model = GPSImageMLP(len(FEAT), IMG_DIM, hidden=256, dropout=0.3).to(device)
        results["gps_image_fusion"], y_pred_fus = train_image_model(
            fusion_model, "GPS_Image_Fusion",
            X_tr_s2, X_va_s2, X_te_s2,
            Xi_tr, Xi_va, Xi_te, use_gps=True)
        plot_confusion(y_te, y_pred_fus, "In-field — GPS+Image Fusion",
                       "outputs/plots/infield_fusion_confusion.png")

    # Summary
    print(f"\n{'='*60}")
    print("  SUMMARY — In-field / Off-field Classification")
    print(f"{'='*60}")
    for name, m in results.items():
        print(f"  {name:<15}  Acc={m['accuracy']*100:.2f}%  "
              f"F1={m['f1_weighted']:.4f}  AUC={m['roc_auc']:.4f}")

    with open("outputs/metrics/infield_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n  Results → outputs/metrics/infield_results.json")
    print("  Plots   → outputs/plots/infield_*.png")
    print("  Model   → outputs/checkpoints/infield_mlp/best.pth")


if __name__ == "__main__":
    main()
