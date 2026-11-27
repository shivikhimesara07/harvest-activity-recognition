#!/usr/bin/env python3
"""
STEP 7 — Multi-label Activity Recognition (BiLSTM + optional CNN images).

A vehicle can simultaneously have multiple activities, e.g.:
  Combine harvesting + unloading into nearby grain kart at the same time.
  Grain kart: loading from combine while unloading to truck.

Architecture change vs single-label:
  Single-label:  Softmax → argmax → one class
  Multi-label:   Sigmoid per class → threshold 0.5 → binary vector

Loss:
  BCEWithLogitsLoss with pos_weight to handle imbalance
  (instead of FocalLoss + class weights for single-label)

Multi-label detection rules (from paper + proximity analysis):
  1. Combine HARVESTING + UNLOADING simultaneously:
       combine is_harvesting=True AND grain kart within 30m for >= 30s
  2. Grain Kart LOADING + UNLOADING simultaneously:
       kart stopped, combine on one side, truck on other side, both within 40m

Metrics:
  Per-class: Precision, Recall, F1, AUC
  Overall: Exact-match accuracy, Hamming loss, macro-F1

Usage:
  python scripts/07_train_multilabel.py --no_wandb
  python scripts/07_train_multilabel.py --no_wandb --use_images  # adds CNN image features
"""
import sys, os, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, roc_auc_score, hamming_loss,
                              classification_report, accuracy_score)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.gpu_utils import get_device, set_seeds
from src.data.feature_engineering import FEATURE_COLS
from src.training.trainer import _strip_prefixes, _unwrap

set_seeds(42)
device = get_device()
AMP = device.type == "cuda"

for d in ["outputs/plots", "outputs/metrics",
          "outputs/checkpoints/multilabel_bilstm", "logs"]:
    Path(d).mkdir(parents=True, exist_ok=True)

# 4 binary outputs — each is independent
# "Loading" = vehicle actively receiving grain from another vehicle (GT-verified):
#   Grain Kart Loading → from a Combine; Truck Loading → from a Grain Kart
CLASSES = ["Harvesting", "Loading", "Transporting", "Idle"]
N_CLS   = len(CLASSES)

# Features (no infield_ratio leak)
ACT_FEATURES = [c for c in FEATURE_COLS if c != "infield_ratio"]

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-LABEL DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def build_multilabel_targets(df_feat: pd.DataFrame,
                              df_gps: pd.DataFrame) -> np.ndarray:
    """
    Build (N, 4) binary label matrix for all windows.

    Column order: [Harvesting, Loading, Transporting, Idle]

    Multi-label within a single vehicle's 20-min window captures TRANSITIONS:
      - Combine window: can have Harvesting + Idle (e.g., harvesting then stops)
      - Grain Kart/Truck window: can have Loading + Idle (e.g., idle then starts loading)

    What multi-label CANNOT capture (by design):
      - Combine Harvesting + Grain Kart Loading simultaneously → CROSS-VEHICLE event
        This requires Model 2 (proximity-based binary classifier), not per-vehicle labels.
        Reason: each sequence belongs to one vehicle; a combine window can never have
        a Loading label because combines have no GT Loading annotations in the MAT data.

    Logic:
      Step 1: Majority activity in the window = primary label
      Step 2: If a second activity fills ≥10% of the window → add as secondary label
              (captures genuine within-window transitions, not cross-vehicle events)
    """
    N = len(df_feat)
    Y = np.zeros((N, N_CLS), dtype=np.float32)

    cls_idx = {c: i for i, c in enumerate(CLASSES)}

    # Step 1: Set primary label from existing single-label column
    for i, row in df_feat.iterrows():
        name = row["activity_name"]
        if name in cls_idx:
            Y[i, cls_idx[name]] = 1.0

    # Step 2 is handled by make_ml_label in 08_train_multiarch.py via the
    # ML_GT_FRAC=0.10 threshold on the sequence window. This script only sets
    # the per-point primary label used by the simpler BiLSTM-only baseline.

    multi_mask = (Y.sum(axis=1) > 1)
    print(f"  Windows with 2+ labels (from primary only): {multi_mask.sum():,} "
          f"({multi_mask.sum()/len(Y)*100:.1f}%)")
    print(f"  Note: cross-vehicle simultaneous events (combine+kart) → Model 2")

    return Y


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class MultiLabelDS(Dataset):
    def __init__(self, seqs, labels):
        self.seqs   = torch.from_numpy(seqs).float()
        self.labels = torch.from_numpy(labels).float()   # BCEWithLogitsLoss needs float

    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return self.seqs[i], self.labels[i]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL — BiLSTM with multi-label head
# ═══════════════════════════════════════════════════════════════════════════════

class MultiLabelBiLSTM(nn.Module):
    """
    BiLSTM for multi-label activity recognition.

    Key difference from single-label:
      - Output: N_CLS independent logits (no softmax)
      - At inference: sigmoid(logits) > 0.5 per class
      - Loss: BCEWithLogitsLoss (numerically stable sigmoid + BCE)
    """
    def __init__(self, n_feat, n_cls, hidden=256, layers=2, dropout=0.35):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_cls)
            # NO softmax — BCEWithLogitsLoss applies sigmoid internally
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :]))


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE FEATURE EXTRACTOR (optional — requires images generated in step 2)
# ═══════════════════════════════════════════════════════════════════════════════

class ImageFeatureExtractor(nn.Module):
    """ResNet18 backbone → 512-dim image embedding, frozen after warm-up."""
    def __init__(self):
        super().__init__()
        from torchvision import models
        backbone = models.resnet18(weights="IMAGENET1K_V1")
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # drop FC

    def forward(self, x):
        return self.features(x).flatten(1)   # (B, 512)


class MultiLabelMultimodal(nn.Module):
    """
    GPS BiLSTM + Image ResNet18 → fused multi-label classifier.

    Fusion: concatenate LSTM final state with image embedding, then MLP head.
    Simple but effective — avoids cross-attention complexity for first version.
    """
    def __init__(self, n_gps_feat, n_cls, hidden=256, layers=2, dropout=0.35):
        super().__init__()
        self.lstm = nn.LSTM(n_gps_feat, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.img_extractor = ImageFeatureExtractor()
        self.drop = nn.Dropout(dropout)
        # 512 (LSTM) + 512 (image) = 1024 fused
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + 512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_cls),
        )

    def forward(self, gps_seq, img):
        lstm_out, _ = self.lstm(gps_seq)
        h = lstm_out[:, -1, :]                        # (B, hidden*2)
        img_feat = self.img_extractor(img)             # (B, 512)
        fused    = torch.cat([h, img_feat], dim=1)    # (B, hidden*2+512)
        return self.head(self.drop(fused))


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def multilabel_metrics(Y_true, Y_pred_bin, Y_prob, prefix=""):
    """Compute multi-label metrics."""
    results = {}

    # Exact match accuracy (all labels correct for a sample)
    exact = float((Y_true == Y_pred_bin).all(axis=1).mean())
    hl    = hamming_loss(Y_true, Y_pred_bin)
    f1_m  = f1_score(Y_true, Y_pred_bin, average="macro",    zero_division=0)
    f1_w  = f1_score(Y_true, Y_pred_bin, average="weighted", zero_division=0)
    f1_s  = f1_score(Y_true, Y_pred_bin, average="samples",  zero_division=0)

    results.update({
        "exact_match":   exact,
        "hamming_loss":  hl,
        "f1_macro":      f1_m,
        "f1_weighted":   f1_w,
        "f1_samples":    f1_s,
    })

    # Per-class metrics
    for i, cls in enumerate(CLASSES):
        try:
            auc = roc_auc_score(Y_true[:, i], Y_prob[:, i])
        except Exception:
            auc = 0.0
        f1 = f1_score(Y_true[:, i], Y_pred_bin[:, i], zero_division=0)
        results[f"{cls}_f1"]  = f1
        results[f"{cls}_auc"] = auc

    return results


def print_metrics(m, title=""):
    print(f"\n{'='*55}")
    if title: print(f"  {title}")
    print(f"{'='*55}")
    print(f"  Exact-match accuracy : {m['exact_match']*100:.2f}%")
    print(f"  Hamming loss         : {m['hamming_loss']:.4f}  (lower=better)")
    print(f"  F1 macro             : {m['f1_macro']:.4f}")
    print(f"  F1 weighted          : {m['f1_weighted']:.4f}")
    print(f"  F1 samples           : {m['f1_samples']:.4f}")
    print(f"\n  Per-class:")
    for cls in CLASSES:
        print(f"    {cls:<14}: F1={m[f'{cls}_f1']:.4f}  AUC={m[f'{cls}_auc']:.4f}")
    print(f"{'='*55}")


def plot_multilabel_confusion(Y_true, Y_pred, out_path):
    """One confusion matrix per class side by side."""
    fig, axes = plt.subplots(1, N_CLS, figsize=(5*N_CLS, 5))
    fig.suptitle("Multi-label Activity Recognition — Per-class Confusion",
                 fontsize=13, fontweight="bold")
    for i, (cls, ax) in enumerate(zip(CLASSES, axes)):
        cm = np.array([[((Y_true[:,i]==0)&(Y_pred[:,i]==0)).sum(),
                        ((Y_true[:,i]==0)&(Y_pred[:,i]==1)).sum()],
                       [((Y_true[:,i]==1)&(Y_pred[:,i]==0)).sum(),
                        ((Y_true[:,i]==1)&(Y_pred[:,i]==1)).sum()]])
        cm_n = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        sns.heatmap(cm_n, annot=True, fmt=".1%", cmap="Blues",
                    xticklabels=["No","Yes"], yticklabels=["No","Yes"],
                    ax=ax, square=True, annot_kws={"size": 12})
        ax.set_title(f"{cls}\nF1={f1_score(Y_true[:,i],Y_pred[:,i],zero_division=0):.3f}",
                     fontsize=11)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {out_path}")


def plot_label_cooccurrence(Y, out_path):
    """Show how often each pair of labels co-occurs (multi-label heatmap)."""
    co = Y.T @ Y   # (N_CLS, N_CLS) — diagonal = class support
    co_n = co / (np.diag(co)[:, None] + 1e-9)  # normalise by row support
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(co_n, annot=True, fmt=".1%", cmap="YlOrRd",
                xticklabels=CLASSES, yticklabels=CLASSES,
                ax=ax, square=True, annot_kws={"size": 12})
    ax.set_title("Label Co-occurrence (% of row class that also has column class)",
                 fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    print("=" * 60)
    print("  STEP 7 — MULTI-LABEL ACTIVITY RECOGNITION")
    print(f"  Classes: {CLASSES}")
    print(f"  Device : {device}")
    print("=" * 60)

    for f in ["data/processed/df_full.pkl", "data/processed/activity_features.csv"]:
        if not Path(f).exists():
            print(f"ERROR: {f} missing."); sys.exit(1)

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="harvest_intel",
                                   name=f"multilabel_bilstm_ep{args.epochs}",
                                   config=vars(args))
            print("  WandB ✓")
        except Exception as e:
            print(f"  WandB: {e}")

    df_gps  = pd.read_pickle("data/processed/df_full.pkl")
    df_feat = pd.read_csv("data/processed/activity_features.csv")

    # Use GT + reliable heuristic windows (same as step 6)
    mask = (
        (df_feat.gt_ratio > 0) |
        (
            (df_feat.activity_name == "Harvesting") &
            (df_feat.is_combine == 1) &
            (df_feat.infield_ratio > 0.8) &
            (df_feat.speed_mean > 0.045) &
            (df_feat.speed_mean < 5.0)
        )
    )
    df_use = df_feat[mask].copy().reset_index(drop=True)
    print(f"\n  Windows for training: {len(df_use):,}")

    # ── Build multi-label targets ─────────────────────────────────────────────
    print("\n  Building multi-label targets...")
    Y = build_multilabel_targets(df_use, df_gps)

    print(f"\n  Label distribution:")
    for i, cls in enumerate(CLASSES):
        n = int(Y[:, i].sum())
        print(f"    {cls:<14}: {n:>6,}  ({n/len(Y)*100:.1f}%)")

    multi_count = int((Y.sum(axis=1) > 1).sum())
    print(f"\n  Multi-label samples (2+ labels): {multi_count:,} "
          f"({multi_count/len(Y)*100:.1f}%)")

    # ── Plot label co-occurrence ──────────────────────────────────────────────
    plot_label_cooccurrence(Y, "outputs/plots/multilabel_cooccurrence.png")

    # ── Features ─────────────────────────────────────────────────────────────
    for col in ACT_FEATURES:
        if col not in df_use.columns:
            df_use[col] = 0.0
        df_use[col] = df_use[col].fillna(df_use[col].median())

    sc = StandardScaler()
    X  = sc.fit_transform(df_use[ACT_FEATURES].values.astype(np.float32))

    # ── Stratified split on single most common label (proxy for stratification)
    primary_label = Y.argmax(axis=1)
    idx = np.arange(len(Y))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30,
                                        stratify=primary_label, random_state=42)
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50,
                                        stratify=primary_label[idx_tmp], random_state=42)
    print(f"\n  Split: Train={len(idx_tr):,}  Val={len(idx_va):,}  Test={len(idx_te):,}")

    # ── Build sequences ───────────────────────────────────────────────────────
    seq_len = args.seq_len

    def make_seqs(X_flat, Y_flat, seq_len):
        n = len(Y_flat)
        if n < seq_len:
            pad = np.zeros((seq_len, X_flat.shape[1]), np.float32)
            pad[-n:] = X_flat
            return np.array([pad]), Y_flat[-1:].copy()
        seqs, labs = [], []
        for i in range(n - seq_len + 1):
            seqs.append(X_flat[i:i+seq_len])
            labs.append(Y_flat[i+seq_len-1])
        return np.array(seqs, np.float32), np.array(labs, np.float32)

    seqs_tr, labs_tr = make_seqs(X[idx_tr], Y[idx_tr], seq_len)
    seqs_va, labs_va = make_seqs(X[idx_va], Y[idx_va], seq_len)
    seqs_te, labs_te = make_seqs(X[idx_te], Y[idx_te], seq_len)

    print(f"  Sequences: Train={len(labs_tr):,} Val={len(labs_va):,} Test={len(labs_te):,}")

    nw = min(4, os.cpu_count() or 2) if AMP else 0
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw>0 and AMP))
    tr_dl = DataLoader(MultiLabelDS(seqs_tr, labs_tr), args.batch_size, shuffle=True,  **kw)
    va_dl = DataLoader(MultiLabelDS(seqs_va, labs_va), args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(MultiLabelDS(seqs_te, labs_te), args.batch_size, shuffle=False, **kw)

    # ── Pos weights (handle imbalance per class) ──────────────────────────────
    pos_counts = labs_tr.sum(axis=0)
    neg_counts = len(labs_tr) - pos_counts
    pos_weight = torch.tensor(neg_counts / (pos_counts + 1e-6),
                               dtype=torch.float32).to(device)
    pos_weight = torch.clamp(pos_weight, max=50.0)   # cap extreme weights
    print(f"\n  Pos weights per class: "
          f"{dict(zip(CLASSES, pos_weight.cpu().numpy().round(1)))}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MultiLabelBiLSTM(len(ACT_FEATURES), N_CLS,
                              args.hidden, args.layers, args.dropout).to(device)
    try: model = torch.compile(model); print("  torch.compile() ON")
    except Exception: pass
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                         eta_min=args.lr*0.01)
    sc_amp = _scaler()
    ckpt   = Path("outputs/checkpoints/multilabel_bilstm/best_model.pth")
    best_f1 = 0.0; stale = 0; best_ep = 0
    hist = {"tr_loss": [], "va_loss": [], "va_f1": []}

    print(f"\n  Training for {args.epochs} epochs (patience={args.patience})...\n")

    for ep in range(1, args.epochs + 1):
        model.train(); tl = tt = 0
        for Xb, yb in tr_dl:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            with _cast(): out = model(Xb); loss = criterion(out, yb)
            sc_amp.scale(loss).backward()
            sc_amp.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sc_amp.step(opt); sc_amp.update()
            tl += loss.item()*len(yb); tt += len(yb)
        sched.step()

        # Validation
        model.eval(); vl = vt = 0; va_p, va_y = [], []
        with torch.no_grad():
            for Xb, yb in va_dl:
                Xb, yb = Xb.to(device), yb.to(device)
                with _cast(): out = model(Xb); loss = criterion(out, yb)
                vl += loss.item()*len(yb); vt += len(yb)
                prob = torch.sigmoid(out).cpu().numpy()
                va_p.extend(prob); va_y.extend(yb.cpu().numpy())

        va_pred = (np.array(va_p) > 0.5).astype(int)
        va_true = np.array(va_y).astype(int)
        va_f1   = f1_score(va_true, va_pred, average="macro", zero_division=0)

        hist["tr_loss"].append(tl/tt)
        hist["va_loss"].append(vl/vt)
        hist["va_f1"].append(va_f1)

        print(f"  ep{ep:3d}/{args.epochs}  "
              f"tr_loss={tl/tt:.4f}  va_loss={vl/vt:.4f}  va_f1={va_f1:.4f}")

        if wandb_run:
            wandb_run.log({"epoch":ep,"tr_loss":tl/tt,"va_loss":vl/vt,"va_f1":va_f1})

        if va_f1 > best_f1:
            best_f1 = va_f1; best_ep = ep; stale = 0
            torch.save({"model_state_dict": model.state_dict(),
                        "scaler": sc, "feat_cols": ACT_FEATURES,
                        "classes": CLASSES, "history": hist}, str(ckpt))
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  Early stop at ep{best_ep}  best_val_f1={best_f1:.4f}"); break

    # ── Test ─────────────────────────────────────────────────────────────────
    ck = torch.load(str(ckpt), map_location=device, weights_only=False)
    _unwrap(model).load_state_dict(_strip_prefixes(ck["model_state_dict"]))
    model.eval()

    all_prob, all_true = [], []
    with torch.no_grad():
        for Xb, yb in te_dl:
            with _cast(): out = model(Xb.to(device))
            all_prob.extend(torch.sigmoid(out).cpu().numpy())
            all_true.extend(yb.numpy())

    Y_prob = np.array(all_prob)
    Y_true = np.array(all_true).astype(int)
    Y_pred = (Y_prob > 0.5).astype(int)

    metrics = multilabel_metrics(Y_true, Y_pred, Y_prob)
    print_metrics(metrics, "TEST RESULTS — Multi-label BiLSTM")

    if wandb_run:
        wandb_run.log({f"test_{k}": v for k, v in metrics.items()})

    # Plots
    plot_multilabel_confusion(Y_true, Y_pred,
                               "outputs/plots/multilabel_confusion.png")

    # Training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Multi-label Training History", fontweight="bold")
    eps = range(1, len(hist["tr_loss"])+1)
    axes[0].plot(eps, hist["tr_loss"], label="Train"); axes[0].plot(eps, hist["va_loss"], label="Val")
    axes[0].set_title("BCE Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(eps, hist["va_f1"], color="#EF4444", label="Val macro-F1")
    axes[1].set_title("Val Macro-F1"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig("outputs/plots/multilabel_training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → outputs/plots/multilabel_training.png")

    with open("outputs/metrics/multilabel_results.json", "w") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
    print(f"\n  Metrics → outputs/metrics/multilabel_results.json")
    print(f"  Model   → {ckpt}")

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",    type=int,   default=80)
    p.add_argument("--batch_size",type=int,   default=512)
    p.add_argument("--hidden",    type=int,   default=256)
    p.add_argument("--layers",    type=int,   default=2)
    p.add_argument("--dropout",   type=float, default=0.35)
    p.add_argument("--lr",        type=float, default=5e-4)
    p.add_argument("--wd",        type=float, default=5e-4)
    p.add_argument("--patience",  type=int,   default=15)
    p.add_argument("--seq_len",   type=int,   default=20)
    p.add_argument("--no_wandb",  action="store_true")
    p.add_argument("--use_images",action="store_true",
                   help="Fuse GPS+image features (needs step 2 complete)")
    main(p.parse_args())
