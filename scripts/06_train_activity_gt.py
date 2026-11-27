#!/usr/bin/env python3
"""
STEP 6 — Activity Recognition: BiLSTM, 3-class, stratified split.

FIXES vs previous attempt:
  1. Stratified split (not GroupShuffleSplit) — GroupShuffleSplit with 50
     vehicles caused val=82% Unloading but test=86% Idle → model crashed
  2. 3 classes only: Harvesting / Unloading / Idle
     (Transporting has only 5 GT windows — can't train)
  3. Harvesting: include heuristic-labelled windows too
     (The harvesting rule "combine + in-field + speed 0.045-5 m/s" is the
     SAME rule the paper used with 96.5% accuracy — those labels are reliable)
  4. Remove infield_ratio from activity features — it leaks in-field label
  5. SMOTE oversampling for Harvesting (imbalance 88% Idle vs 1.8% Harvesting)

Usage:
  python scripts/06_train_activity_gt.py
  python scripts/06_train_activity_gt.py --no_wandb --epochs 80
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
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report)
from sklearn.utils.class_weight import compute_class_weight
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
          "outputs/checkpoints/activity_gt_bilstm", "logs"]:
    Path(d).mkdir(parents=True, exist_ok=True)

# 3-class problem — Transporting has <10 GT samples, can't learn
ACT_NAMES = {0: "Harvesting", 1: "Loading", 2: "Idle"}
ACT_REMAP  = {0: 0, 1: 1, 3: 2}   # original → new label

# Features for activity (remove infield_ratio — it leaks the in-field label)
ACT_FEATURES = [c for c in FEATURE_COLS if c != "infield_ratio"]

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight,
                             reduction="none", label_smoothing=0.05)
        return (((1 - torch.exp(-ce)) ** self.gamma) * ce).mean()


class ActivityDS(Dataset):
    def __init__(self, seqs, labs):
        self.seqs = torch.from_numpy(seqs).float()
        self.labs = torch.from_numpy(labs).long()
    def __len__(self): return len(self.labs)
    def __getitem__(self, i): return self.seqs[i], self.labs[i]


class BiLSTM(nn.Module):
    def __init__(self, n_feat, n_class, hidden=256, layers=2, dropout=0.35):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 128), nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_class))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :]))


def plot_confusion(y_true, y_pred, out_path, title="Activity Recognition"):
    labels = list(ACT_NAMES.keys())
    lnames = [ACT_NAMES[i] for i in labels]
    cm   = confusion_matrix(y_true, y_pred, labels=labels)
    cm_n = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for ax, data, fmt, t in zip(axes, [cm_n, cm], [".1%", "d"],
                                  ["Row-normalised", "Raw counts"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=lnames, yticklabels=lnames,
                    ax=ax, linewidths=0.5, square=True, annot_kws={"size": 12})
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(t)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {out_path}")


def plot_history(hist, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Activity Recognition — Training History", fontweight="bold")
    eps = range(1, len(hist["tr_loss"]) + 1)
    for ax, (tk, vk), yl in zip(axes,
            [("tr_loss", "va_loss"), ("tr_acc", "va_acc")], ["Loss", "Accuracy"]):
        ax.plot(eps, hist[tk], label="Train", lw=2, color="#3B82F6")
        ax.plot(eps, hist[vk], label="Val",   lw=2, color="#EF4444", ls="--")
        ax.set_title(yl); ax.legend(); ax.grid(True, alpha=0.3); ax.set_xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  → {out_path}")


def main(args):
    print("=" * 60)
    print("  STEP 6 — ACTIVITY RECOGNITION (3-class BiLSTM)")
    print(f"  Classes: Harvesting / Unloading / Idle")
    print(f"  Device: {device}")
    print("=" * 60)

    for f in ["data/processed/df_full.pkl", "data/processed/activity_features.csv"]:
        if not Path(f).exists():
            print(f"ERROR: {f} missing. Run steps 1 and 1b first."); sys.exit(1)

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="harvest_intel",
                                   name=f"activity_3cls_bilstm_ep{args.epochs}",
                                   config=vars(args))
            print("  WandB ✓")
        except Exception as e:
            print(f"  WandB not available: {e}")

    # ── Load all windows ──────────────────────────────────────────────────────
    df = pd.read_csv("data/processed/activity_features.csv")
    print(f"\n  All windows: {len(df):,}")

    # ── Label strategy ────────────────────────────────────────────────────────
    # GT windows: use as-is (expert-labelled)
    # Heuristic Harvesting: reliable (same rule as paper's 96.5% accuracy rule)
    #   → combine in-field, moving 0.045–5 m/s = harvesting
    # Heuristic Transporting: reliable (fast + off-field)
    # Heuristic Idle: NOT reliable — too many mislabeled; keep only GT Idle

    # Build the training set:
    mask_gt_harv  = (df.activity_name == "Harvesting") & (df.gt_ratio > 0)
    mask_heur_harv = (
        (df.activity_name == "Harvesting") &
        (df.gt_ratio == 0) &
        (df.is_combine == 1) &
        (df.infield_ratio > 0.8) &
        (df.speed_mean > 0.045) & (df.speed_mean < 5.0)
    )
    mask_unload   = (df.activity_name == "Loading")   & (df.gt_ratio > 0)
    mask_idle     = (df.activity_name == "Idle")         & (df.gt_ratio > 0.5)

    df_use = pd.concat([
        df[mask_gt_harv | mask_heur_harv],
        df[mask_unload],
        df[mask_idle],
    ]).drop_duplicates().reset_index(drop=True)

    # Remap labels: 0=Harvesting, 1=Unloading, 3=Idle → 0,1,2
    df_use = df_use[df_use.activity_label.isin([0, 1, 3])].copy()
    df_use["label3"] = df_use["activity_label"].map(ACT_REMAP)

    print(f"\n  Training set after label strategy:")
    for k, v in df_use["label3"].value_counts().sort_index().items():
        print(f"    {ACT_NAMES[k]:<14}: {v:>6,}  ({v/len(df_use)*100:.1f}%)")

    for col in ACT_FEATURES:
        if col not in df_use.columns:
            df_use[col] = 0.0
        df_use[col] = df_use[col].fillna(df_use[col].median())

    sc = StandardScaler()
    X  = sc.fit_transform(df_use[ACT_FEATURES].values.astype(np.float32))
    y  = df_use["label3"].values.astype(np.int64)

    # ── SMOTE oversampling for Harvesting ─────────────────────────────────────
    try:
        from imblearn.over_sampling import SMOTE
        print(f"\n  Applying SMOTE oversampling...")
        before = {ACT_NAMES[k]: v for k, v in zip(*np.unique(y, return_counts=True))}
        sm = SMOTE(random_state=42, k_neighbors=min(5, (y==0).sum()-1))
        # SMOTE on flattened features (per-window, no sequence yet)
        X_res, y_res = sm.fit_resample(X, y)
        after = {ACT_NAMES[k]: v for k, v in zip(*np.unique(y_res, return_counts=True))}
        print(f"  Before: {before}")
        print(f"  After : {after}")
        X, y = X_res, y_res
    except ImportError:
        print("  imblearn not installed — skipping SMOTE (pip install imbalanced-learn)")
    except Exception as e:
        print(f"  SMOTE skipped: {e}")

    # ── STRATIFIED split (fixes the GroupShuffleSplit disaster) ──────────────
    print(f"\n  Stratified 70/15/15 split...")
    idx = np.arange(len(y))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30,
                                        stratify=y, random_state=42)
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50,
                                        stratify=y[idx_tmp], random_state=42)

    print(f"  Train={len(idx_tr):,}  Val={len(idx_va):,}  Test={len(idx_te):,}")
    for name, idxs in [("Train", idx_tr), ("Val", idx_va), ("Test", idx_te)]:
        d = {ACT_NAMES[k]: v for k, v in zip(*np.unique(y[idxs], return_counts=True))}
        print(f"    {name}: {d}")

    # ── Build sequences from TRAINING vehicle order ───────────────────────────
    # After SMOTE X/y are in flat form — build seq windows by repeating
    seq_len = args.seq_len

    def make_seqs(X_flat, y_flat, seq_len):
        n = len(y_flat)
        if n < seq_len:
            pad = np.zeros((seq_len, X_flat.shape[1]), np.float32)
            pad[-n:] = X_flat
            return np.array([pad]), np.array([y_flat[-1]])
        seqs, labs = [], []
        for i in range(n - seq_len + 1):
            seqs.append(X_flat[i:i+seq_len])
            labs.append(int(y_flat[i+seq_len-1]))
        return np.array(seqs, np.float32), np.array(labs, np.int64)

    seqs_tr, labs_tr = make_seqs(X[idx_tr], y[idx_tr], seq_len)
    seqs_va, labs_va = make_seqs(X[idx_va], y[idx_va], seq_len)
    seqs_te, labs_te = make_seqs(X[idx_te], y[idx_te], seq_len)

    print(f"\n  Sequences — Train={len(labs_tr):,}  Val={len(labs_va):,}  Test={len(labs_te):,}")

    nw = min(4, os.cpu_count() or 2) if AMP else 0
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw > 0 and AMP))
    tr_dl = DataLoader(ActivityDS(seqs_tr, labs_tr), args.batch_size, shuffle=True,  **kw)
    va_dl = DataLoader(ActivityDS(seqs_va, labs_va), args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(ActivityDS(seqs_te, labs_te), args.batch_size, shuffle=False, **kw)

    # ── Class weights ─────────────────────────────────────────────────────────
    cw_raw  = compute_class_weight("balanced", classes=np.arange(3), y=labs_tr)
    cw_sqrt = np.sqrt(cw_raw)
    cw_t    = torch.tensor(cw_sqrt, dtype=torch.float32).to(device)
    print(f"\n  Class weights (sqrt balanced): "
          f"{dict(zip(ACT_NAMES.values(), cw_sqrt.round(2)))}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = BiLSTM(len(ACT_FEATURES), 3, args.hidden, args.layers, args.dropout).to(device)
    try: model = torch.compile(model); print("  torch.compile() ON")
    except Exception: pass
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = FocalLoss(gamma=2.0, weight=cw_t)
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                         eta_min=args.lr * 0.01)
    sc_amp = _scaler()
    ckpt   = Path("outputs/checkpoints/activity_gt_bilstm/best_model.pth")
    best = 0.0; stale = 0; best_ep = 0
    hist = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": []}

    print(f"\n  Training for up to {args.epochs} epochs (patience={args.patience})...\n")

    for ep in range(1, args.epochs + 1):
        model.train(); tl = tc = tt = 0
        for Xb, yb in tr_dl:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            with _cast(): out = model(Xb); loss = criterion(out, yb)
            sc_amp.scale(loss).backward()
            sc_amp.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sc_amp.step(opt); sc_amp.update()
            tl += loss.item()*len(yb); tc += (out.argmax(1)==yb).sum().item(); tt += len(yb)
        sched.step()

        model.eval(); vl = vc = vt = 0
        with torch.no_grad():
            for Xb, yb in va_dl:
                Xb, yb = Xb.to(device), yb.to(device)
                with _cast(): out = model(Xb); loss = criterion(out, yb)
                vl += loss.item()*len(yb); vc += (out.argmax(1)==yb).sum().item(); vt += len(yb)

        ta = tc/tt; va_acc = vc/vt
        hist["tr_loss"].append(tl/tt); hist["tr_acc"].append(ta)
        hist["va_loss"].append(vl/vt); hist["va_acc"].append(va_acc)
        print(f"  ep{ep:3d}/{args.epochs}  tr={ta:.4f}  val={va_acc:.4f}")

        if wandb_run:
            wandb_run.log({"epoch": ep, "train_acc": ta, "val_acc": va_acc,
                           "train_loss": tl/tt, "val_loss": vl/vt})

        if va_acc > best:
            best = va_acc; best_ep = ep; stale = 0
            torch.save({"model_state_dict": model.state_dict(),
                        "history": hist, "scaler": sc,
                        "feat_cols": ACT_FEATURES}, str(ckpt))
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  Early stop at ep{best_ep}  best_val={best:.4f}"); break

    # ── Test evaluation ────────────────────────────────────────────────────────
    ck = torch.load(str(ckpt), map_location=device, weights_only=False)
    _unwrap(model).load_state_dict(_strip_prefixes(ck["model_state_dict"]))
    model.eval()

    all_p, all_y, all_prob = [], [], []
    with torch.no_grad():
        for Xb, yb in te_dl:
            with _cast(): out = model(Xb.to(device))
            prob = F.softmax(out, dim=1).cpu().numpy()
            all_prob.extend(prob); all_p.extend(out.argmax(1).cpu().numpy())
            all_y.extend(yb.numpy())

    Y = np.array(all_y); P = np.array(all_p); PROB = np.array(all_prob)
    lnames = [ACT_NAMES[i] for i in range(3)]

    acc  = accuracy_score(Y, P)
    f1_w = f1_score(Y, P, average="weighted", zero_division=0)
    f1_m = f1_score(Y, P, average="macro",    zero_division=0)
    try:
        auc = roc_auc_score(Y, PROB, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.0

    print(f"\n{'='*55}")
    print(f"  TEST RESULTS (3-class, stratified split)")
    print(f"{'='*55}")
    print(f"  Accuracy          : {acc*100:.2f}%")
    print(f"  F1 (weighted)     : {f1_w:.4f}")
    print(f"  F1 (macro)        : {f1_m:.4f}")
    print(f"  ROC-AUC (macro OvR): {auc:.4f}")
    print(f"{'='*55}")
    print(f"\n{classification_report(Y, P, target_names=lnames, labels=[0,1,2], zero_division=0)}")
    print(f"  Paper rule-based baseline: Harvesting=96.5%, Unloading=97.1%")

    metrics = dict(accuracy=acc, f1_weighted=f1_w, f1_macro=f1_m, roc_auc_macro=auc)
    if wandb_run:
        wandb_run.log({f"test_{k}": v for k, v in metrics.items()})

    plot_confusion(Y, P, "outputs/plots/activity_gt_confusion.png",
                   "Activity Recognition — 3-class BiLSTM (GT+reliable heuristic)")
    plot_history(hist, "outputs/plots/activity_gt_training.png")

    with open("outputs/metrics/activity_gt_results.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics → outputs/metrics/activity_gt_results.json")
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
    main(p.parse_args())
