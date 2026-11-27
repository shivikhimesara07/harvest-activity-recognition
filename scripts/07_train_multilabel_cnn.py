#!/usr/bin/env python3
"""
STEP 7 — Multi-label Image CNN: a vehicle can simultaneously be
          Harvesting AND Unloading (on-the-go unloading).

Architecture:
  ResNet18 backbone (ImageNet pretrained)
  → 3-head sigmoid output: [Harvesting, Unloading, Idle]
  → BCEWithLogitsLoss (each class independent, not mutually exclusive)

Multi-label detection rule (GPS-based, no hard rules for classification):
  A window gets BOTH Harvesting + Unloading labels if:
    - Primary activity = Harvesting (combine in-field, slow speed)
    - A grain kart is within 30 m during that window
  This is the "on-the-go unloading" event described in the paper.

Labels per image (binary vector length 3):
  [1, 0, 0] = Harvesting only
  [0, 1, 0] = Unloading only
  [0, 0, 1] = Idle only
  [1, 1, 0] = Harvesting + Unloading simultaneously  ← multi-label case
  [0, 1, 1] = Unloading + Idle (transition)

Metrics reported:
  - Per-class: Precision, Recall, F1, AUC
  - Exact match accuracy (all labels correct)
  - Hamming accuracy (fraction of labels correct)
  - Subset accuracy

Usage:
  python scripts/07_train_multilabel_cnn.py
  python scripts/07_train_multilabel_cnn.py --no_wandb --epochs 30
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
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                              recall_score, hamming_loss, classification_report)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from src.utils.gpu_utils import get_device, set_seeds
from src.training.trainer import _strip_prefixes, _unwrap

set_seeds(42)
device = get_device()
AMP = device.type == "cuda"

for d in ["outputs/plots", "outputs/metrics",
          "outputs/checkpoints/multilabel_cnn"]:
    Path(d).mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Harvesting", "Loading", "Idle"]
N_CLASSES   = 3

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-LABEL BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def build_multilabel_vectors(df_feat: pd.DataFrame,
                              df_gps:  pd.DataFrame) -> pd.DataFrame:
    """
    For each window in df_feat, build a binary label vector [H, U, I].
    Detects on-the-go unloading: combine harvesting + kart within 30 m.
    """
    print("\n  Building multi-label vectors...")

    # Start from single-label activity (0=Harv, 1=Unld, 3=Idle)
    label_map = {0: [1,0,0], 1: [0,1,0], 2: [0,0,1], 3: [0,0,1]}
    df = df_feat.copy()

    # Default binary vector from primary activity label
    def _default(row):
        orig = int(row.activity_label)
        return label_map.get(orig, [0, 0, 1])

    df["lbl_vec"] = df.apply(_default, axis=1)

    # Detect on-the-go unloading events from GPS
    karts = df_gps[df_gps.vehicle_type.isin(["Grain Kart", "Grain Cart"])]
    n_multi = 0

    for idx, row in df.iterrows():
        # Only Combine windows labeled as Harvesting
        if row.vehicle_type != "Combine" or row.activity_label != 0:
            continue

        ts, te = float(row.t_start_ms), float(row.t_end_ms)
        comb_sub = df_gps[
            (df_gps.file_idx == row.file_idx) &
            (df_gps.gps_time_ms >= ts) &
            (df_gps.gps_time_ms < te)
        ]
        if len(comb_sub) == 0:
            continue

        lat_c = float(comb_sub.lat.mean())
        lon_c = float(comb_sub.lon.mean())

        # Grain karts active in same window
        kart_win = karts[
            (karts.gps_time_ms >= ts) & (karts.gps_time_ms < te)
        ]
        if len(kart_win) == 0:
            continue

        # Check distance to any kart
        for _, kg in kart_win.groupby("file_idx"):
            klat = float(kg.lat.mean())
            klon = float(kg.lon.mean())
            dlat = abs(klat - lat_c) * 111_000
            dlon = abs(klon - lon_c) * 111_000 * abs(np.cos(np.radians(lat_c)))
            dist = (dlat**2 + dlon**2)**0.5
            if dist < 30:
                # On-the-go unloading: Harvesting AND Unloading
                df.at[idx, "lbl_vec"] = [1, 1, 0]
                n_multi += 1
                break

    print(f"  On-the-go unloading events detected: {n_multi:,}")

    # Expand to columns
    df[["lbl_H", "lbl_U", "lbl_I"]] = pd.DataFrame(
        df["lbl_vec"].tolist(), index=df.index)
    df = df.drop(columns=["lbl_vec"])

    # Summary
    print(f"  Label distribution:")
    for combo, cnt in df[["lbl_H","lbl_U","lbl_I"]].value_counts().items():
        names = [n for n, v in zip(CLASS_NAMES, combo) if v]
        print(f"    {'+'.join(names) if names else 'None':<30}: {cnt:>6,}")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class MultiLabelImageDS(Dataset):
    def __init__(self, df, img_dir, transform):
        self.df      = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.tf      = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row     = self.df.iloc[i]
        img_path = self.img_dir / row.filename
        try:
            img = Image.open(str(img_path)).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (80, 80, 80))
        lbl = torch.tensor([row.lbl_H, row.lbl_U, row.lbl_I], dtype=torch.float32)
        return self.tf(img), lbl


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class MultiLabelResNet(nn.Module):
    """ResNet18 backbone + single multi-label head (sigmoid output)."""
    def __init__(self, n_classes=3, dropout=0.4):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, n_classes),
            # No sigmoid here — BCEWithLogitsLoss expects raw logits
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ═══════════════════════════════════════════════════════════════════════════════
# WEIGHTED BCE — handles class imbalance per-class
# ═══════════════════════════════════════════════════════════════════════════════

def pos_weights(df_train: pd.DataFrame) -> torch.Tensor:
    """
    BCEWithLogitsLoss pos_weight = neg_count / pos_count per class.
    Tells the model how much more to penalise missing a positive.
    """
    weights = []
    for col in ["lbl_H", "lbl_U", "lbl_I"]:
        pos = df_train[col].sum()
        neg = len(df_train) - pos
        w   = neg / max(pos, 1)
        weights.append(float(w))
    print(f"  Pos weights per class: "
          f"Harvesting={weights[0]:.1f}  "
          f"Unloading={weights[1]:.1f}  "
          f"Idle={weights[2]:.1f}")
    return torch.tensor(weights, dtype=torch.float32).to(device)


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(model, loader, threshold=0.5):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            with _cast():
                logits = model(imgs.to(device))
            all_logits.append(logits.cpu())
            all_labels.append(lbls)
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy().astype(int)
    probs  = 1 / (1 + np.exp(-logits))   # sigmoid
    preds  = (probs >= threshold).astype(int)
    return logits, probs, preds, labels


def print_metrics(probs, preds, labels, split="Test"):
    print(f"\n{'='*55}")
    print(f"  {split} RESULTS — Multi-label Classification")
    print(f"{'='*55}")
    exact = (preds == labels).all(axis=1).mean()
    ham   = 1 - hamming_loss(labels, preds)
    print(f"  Exact match accuracy  : {exact*100:.2f}%")
    print(f"  Hamming accuracy      : {ham*100:.2f}%")
    print(f"\n  Per-class metrics:")
    for i, name in enumerate(CLASS_NAMES):
        p  = precision_score(labels[:,i], preds[:,i], zero_division=0)
        r  = recall_score(labels[:,i],    preds[:,i], zero_division=0)
        f1 = f1_score(labels[:,i],        preds[:,i], zero_division=0)
        try:
            auc = roc_auc_score(labels[:,i], probs[:,i])
        except Exception:
            auc = float("nan")
        pos_gt  = labels[:,i].sum()
        pos_pred = preds[:,i].sum()
        print(f"    {name:<14}: P={p:.3f}  R={r:.3f}  F1={f1:.3f}  "
              f"AUC={auc:.3f}  (GT={pos_gt} Pred={pos_pred})")

    # Multi-label specific: how often did we correctly catch H+U together?
    both_gt   = ((labels[:,0]==1) & (labels[:,1]==1)).sum()
    both_pred = ((preds[:,0]==1)  & (preds[:,1]==1)).sum()
    both_ok   = ((preds[:,0]==1)  & (preds[:,1]==1) &
                 (labels[:,0]==1) & (labels[:,1]==1)).sum()
    print(f"\n  On-the-go unloading (H+U simultaneously):")
    print(f"    GT windows : {both_gt}")
    print(f"    Predicted  : {both_pred}")
    print(f"    Correct    : {both_ok}")
    if both_gt > 0:
        print(f"    Recall     : {both_ok/both_gt:.3f}")
    print(f"{'='*55}")

    return dict(exact_match=float(exact), hamming_acc=float(ham),
                f1_macro=float(f1_score(labels, preds, average="macro", zero_division=0)),
                f1_weighted=float(f1_score(labels, preds, average="weighted", zero_division=0)),
                multi_label_gt=int(both_gt), multi_label_pred=int(both_pred),
                multi_label_correct=int(both_ok))


def plot_per_class_roc(probs, labels, out_path):
    from sklearn.metrics import roc_curve, auc
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#F59E0B", "#EF4444", "#6B7280"]
    for i, (name, col) in enumerate(zip(CLASS_NAMES, colors)):
        if labels[:,i].sum() == 0: continue
        fpr, tpr, _ = roc_curve(labels[:,i], probs[:,i])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=col, label=f"{name} (AUC={a:.3f})")
    ax.plot([0,1],[0,1], ls="--", color="grey", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Multi-label ROC — One class at a time", fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {out_path}")


def plot_label_cooccurrence(labels, out_path):
    """Show how often classes co-occur — reveals multi-label patterns."""
    n = len(CLASS_NAMES)
    co = np.zeros((n, n), int)
    for i in range(n):
        for j in range(n):
            co[i, j] = ((labels[:,i]==1) & (labels[:,j]==1)).sum()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(co, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title("Label Co-occurrence Matrix\n(diagonal = single-class count)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {out_path}")


def plot_history(hist, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Multi-label CNN Training History", fontweight="bold")
    eps = range(1, len(hist["tr_loss"]) + 1)
    for ax, (tk, vk), yl in zip(axes,
            [("tr_loss","va_loss"),("tr_ham","va_ham")], ["BCE Loss","Hamming Acc"]):
        ax.plot(eps, hist[tk], label="Train", lw=2, color="#3B82F6")
        ax.plot(eps, hist[vk], label="Val",   lw=2, color="#EF4444", ls="--")
        ax.set_title(yl); ax.legend(); ax.grid(True, alpha=0.3); ax.set_xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    print("=" * 60)
    print("  STEP 7 — MULTI-LABEL IMAGE CNN")
    print("  Classes: Harvesting | Unloading | Idle (non-exclusive)")
    print(f"  Device: {device}")
    print("=" * 60)

    img_dir = Path("data/images")
    labels_csv = img_dir / "labels.csv"
    for f in ["data/processed/df_full.pkl",
              "data/processed/activity_features.csv",
              str(labels_csv)]:
        if not Path(f).exists():
            print(f"ERROR: {f} missing. Run steps 1, 1b, 2 first.")
            sys.exit(1)

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="harvest_intel",
                                   name=f"multilabel_cnn_ep{args.epochs}",
                                   config=vars(args))
            print("  WandB ✓")
        except Exception as e:
            print(f"  WandB unavailable: {e}")

    # ── Load data ─────────────────────────────────────────────────────────────
    df_gps  = pd.read_pickle("data/processed/df_full.pkl")
    df_feat = pd.read_csv("data/processed/activity_features.csv")
    df_imgs = pd.read_csv(str(labels_csv))

    print(f"\n  Images available: {len(df_imgs):,}")

    # Merge window features onto image labels
    df_imgs = df_imgs.merge(
        df_feat[["file_idx", "t_start_ms", "activity_label",
                 "activity_name", "vehicle_type", "gt_ratio"]],
        on=["file_idx", "t_start_ms"], how="left")

    # ── Build multi-label vectors ─────────────────────────────────────────────
    df_ml = build_multilabel_vectors(df_imgs, df_gps)

    # Keep only GT-quality windows (same rule as activity script)
    df_ml = df_ml[df_ml.gt_ratio > 0.3].reset_index(drop=True)
    print(f"\n  GT-quality image windows: {len(df_ml):,}")

    # ── Stratified split (stratify on combined label string) ──────────────────
    df_ml["_strat"] = (df_ml[["lbl_H","lbl_U","lbl_I"]]
                        .astype(str).agg("".join, axis=1))
    idx = np.arange(len(df_ml))
    try:
        idx_tr, idx_tmp = train_test_split(
            idx, test_size=0.30, stratify=df_ml["_strat"].values, random_state=42)
        idx_va, idx_te  = train_test_split(
            idx_tmp, test_size=0.50,
            stratify=df_ml["_strat"].values[idx_tmp], random_state=42)
    except ValueError:
        # Fall back if stratification impossible (very rare combos)
        idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, random_state=42)
        idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50, random_state=42)

    df_tr = df_ml.iloc[idx_tr].reset_index(drop=True)
    df_va = df_ml.iloc[idx_va].reset_index(drop=True)
    df_te = df_ml.iloc[idx_te].reset_index(drop=True)
    print(f"  Train={len(df_tr):,}  Val={len(df_va):,}  Test={len(df_te):,}")

    # ── Transforms ────────────────────────────────────────────────────────────
    mean = [0.485, 0.456, 0.406]; std = [0.229, 0.224, 0.225]
    tf_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    nw = min(4, os.cpu_count() or 2)
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw > 0 and AMP))
    tr_dl = DataLoader(MultiLabelImageDS(df_tr, img_dir, tf_train),
                       args.batch_size, shuffle=True,  **kw)
    va_dl = DataLoader(MultiLabelImageDS(df_va, img_dir, tf_val),
                       args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(MultiLabelImageDS(df_te, img_dir, tf_val),
                       args.batch_size, shuffle=False, **kw)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MultiLabelResNet(N_CLASSES, dropout=args.dropout).to(device)
    try: model = torch.compile(model); print("  torch.compile() ON")
    except Exception: pass
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    pw        = pos_weights(df_tr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    sc_amp = _scaler()
    ckpt   = Path("outputs/checkpoints/multilabel_cnn/best.pth")
    best   = 0.0; stale = 0; best_ep = 0
    hist   = {"tr_loss":[], "va_loss":[], "tr_ham":[], "va_ham":[]}

    print(f"\n  Training for up to {args.epochs} epochs (patience={args.patience})...\n")

    for ep in range(1, args.epochs + 1):
        model.train(); tl = tt = 0; tr_ham = 0
        for imgs, lbls in tr_dl:
            imgs, lbls = imgs.to(device), lbls.to(device)
            opt.zero_grad()
            with _cast():
                logits = model(imgs)
                loss   = criterion(logits, lbls)
            sc_amp.scale(loss).backward()
            sc_amp.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sc_amp.step(opt); sc_amp.update()
            tl += loss.item() * len(lbls); tt += len(lbls)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            tr_ham += (preds == lbls).all(dim=1).float().sum().item()
        sched.step()

        # Val
        _, vp, vpr, vl_arr = evaluate(model, va_dl)
        vl = F.binary_cross_entropy_with_logits(
            torch.tensor(vp), torch.tensor(vl_arr.astype(np.float32))).item()
        v_ham = (vpr == vl_arr).all(axis=1).mean()

        hist["tr_loss"].append(tl/tt); hist["tr_ham"].append(tr_ham/tt)
        hist["va_loss"].append(float(vl)); hist["va_ham"].append(float(v_ham))

        # Use macro-F1 on val as the metric to save best model
        val_f1 = f1_score(vl_arr, vpr, average="macro", zero_division=0)
        print(f"  ep{ep:3d}/{args.epochs}  "
              f"tr_loss={tl/tt:.4f}  tr_ham={tr_ham/tt:.4f}  "
              f"val_f1={val_f1:.4f}  val_ham={v_ham:.4f}")

        if wandb_run:
            wandb_run.log({"epoch":ep, "train_loss":tl/tt,
                           "val_f1":val_f1, "val_hamming":v_ham})

        if val_f1 > best:
            best = val_f1; best_ep = ep; stale = 0
            torch.save(model.state_dict(), str(ckpt))
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  Early stop ep{best_ep}  best_val_f1={best:.4f}"); break

    # ── Test evaluation ────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True))
    _, te_probs, te_preds, te_labels = evaluate(model, te_dl)
    metrics = print_metrics(te_probs, te_preds, te_labels, split="Test")

    if wandb_run:
        wandb_run.log({f"test_{k}": v for k, v in metrics.items()})

    plot_per_class_roc(te_probs, te_labels,
                       "outputs/plots/multilabel_roc.png")
    plot_label_cooccurrence(te_labels,
                             "outputs/plots/multilabel_cooccurrence_gt.png")
    plot_label_cooccurrence(te_preds,
                             "outputs/plots/multilabel_cooccurrence_pred.png")
    plot_history(hist, "outputs/plots/multilabel_training.png")

    with open("outputs/metrics/multilabel_results.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics → outputs/metrics/multilabel_results.json")
    print(f"  Model   → {ckpt}")

    if wandb_run: wandb_run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",    type=int,   default=30)
    p.add_argument("--batch_size",type=int,   default=32)
    p.add_argument("--dropout",   type=float, default=0.4)
    p.add_argument("--lr",        type=float, default=1e-4)
    p.add_argument("--wd",        type=float, default=1e-4)
    p.add_argument("--patience",  type=int,   default=8)
    p.add_argument("--no_wandb",  action="store_true")
    main(p.parse_args())
