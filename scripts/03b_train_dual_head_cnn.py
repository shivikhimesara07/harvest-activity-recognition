#!/usr/bin/env python3
"""
STEP 3b — Dual-Head CNN: In-field classifier + Activity classifier.

Same ResNet18 backbone, two output heads trained jointly:
  Head 1 (infield):   Off-field / In-field              (binary,  2 classes)
  Head 2 (activity):  Harvesting/Unloading/Transporting/Idle (4 classes)

Why two heads on one backbone?
  The shared backbone is forced to learn spatial features useful for BOTH
  tasks simultaneously — it can't overfit to just field boundaries or just
  speed patterns. In practice this gives both heads better generalisation
  than two separate single-head CNNs, and the 512-dim backbone output
  becomes a rich multi-task embedding fed into the BiLSTM (step 4b).

Joint loss:
  total_loss = infield_loss + act_weight * activity_loss
  (act_weight default 0.5 — activity labels are noisier, so downweighted)

Usage:
  python scripts/03b_train_dual_head_cnn.py
  python scripts/03b_train_dual_head_cnn.py --no_wandb
  python scripts/03b_train_dual_head_cnn.py --epochs 30 --act_weight 0.7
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
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from src.utils.gpu_utils import get_device, set_seeds, maybe_wrap_ddp
from src.training.trainer import _strip_prefixes, _unwrap

set_seeds(42)
device = get_device()
AMP = device.type == "cuda"

for d in ["outputs/plots", "outputs/metrics",
          "outputs/checkpoints/dual_head_cnn"]:
    Path(d).mkdir(parents=True, exist_ok=True)

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)

ACT_NAMES = {0: "Harvesting", 1: "Loading", 2: "Transporting", 3: "Idle"}


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class DualLabelDataset(Dataset):
    """Returns (image_tensor, infield_label, activity_label) per window."""
    def __init__(self, df, img_dir, transform):
        self.df      = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.tf      = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(str(self.img_dir / row.filename)).convert("RGB")
        return (self.tf(img),
                torch.tensor(int(row.infield),         dtype=torch.long),
                torch.tensor(int(row.activity_label),  dtype=torch.long))


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL — Dual-Head ResNet18
# ═══════════════════════════════════════════════════════════════════════════════

class DualHeadResNet(nn.Module):
    """
    ResNet18 backbone shared between two task-specific heads.

    Architecture:
      Image (3×224×224)
        → ResNet18 backbone (all layers except final FC)
        → GlobalAvgPool
        → 512-dim feature vector
            ├── infield_head  → 2 logits  (Off-field / In-field)
            └── activity_head → 4 logits  (Harvesting / Unloading / Transporting / Idle)

    extract_features() returns the 512-dim vector directly —
    used by step 02b to build the image attention inputs for the BiLSTM.
    """
    def __init__(self, dropout: float = 0.4):
        super().__init__()
        try:
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            print("  ResNet18: ImageNet pretrained weights loaded ✓")
        except Exception:
            base = models.resnet18(weights=None)
            print("  ResNet18: random init (no internet)")

        # Everything up to (but not including) the original FC layer
        # Output shape after forward: (B, 512, 1, 1) → flatten → (B, 512)
        self.backbone = nn.Sequential(*list(base.children())[:-1])

        def _head(n_out):
            return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(512, 256), nn.ReLU(),
                nn.Dropout(dropout / 2),
                nn.Linear(256, n_out),
            )

        self.infield_head  = _head(2)   # binary
        self.activity_head = _head(4)   # 4-class

    def forward(self, x):
        feat = self.backbone(x).flatten(1)          # (B, 512)
        return self.infield_head(feat), self.activity_head(feat)

    def extract_features(self, x):
        """Return raw 512-dim backbone embeddings — no head applied."""
        return self.backbone(x).flatten(1)          # (B, 512)


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS & PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def _plot_training_history(hist, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    fig.suptitle("Dual-Head CNN — Training History", fontweight="bold")
    eps = range(1, len(hist["tr_loss"]) + 1)

    axes[0].plot(eps, hist["tr_loss"], lw=2, color="#6366F1", label="Train loss")
    axes[0].set_title("Total Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(eps, hist["tr_if_acc"], lw=2, color="#3B82F6", label="Train")
    axes[1].plot(eps, hist["va_if_acc"], lw=2, color="#EF4444", ls="--", label="Val")
    axes[1].set_title("Head 1 — In-field Accuracy")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].plot(eps, hist["tr_act_acc"], lw=2, color="#10B981", label="Train")
    axes[2].plot(eps, hist["va_act_acc"], lw=2, color="#F59E0B", ls="--", label="Val")
    axes[2].set_title("Head 2 — Activity Accuracy")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    for ax in axes: ax.set_xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Training history → {out_path}")


def _plot_confusion(y_true, y_pred, lnames, title, out_path):
    cm   = confusion_matrix(y_true, y_pred, labels=list(range(len(lnames))))
    cm_n = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontweight="bold")
    for ax, data, fmt, sub_title in zip(
            axes, [cm_n, cm], [".1%", "d"], ["Row % correct", "Raw counts"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=lnames, yticklabels=lnames,
                    ax=ax, linewidths=0.5, square=True, annot_kws={"size": 11})
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True",      fontsize=11)
        ax.set_title(sub_title,    fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def train(args, wandb_run=None):
    IMG_DIR = Path(args.img_dir)
    if not (IMG_DIR / "labels.csv").exists():
        print(f"ERROR: {IMG_DIR}/labels.csv not found. Run step 2 first.")
        sys.exit(1)

    df = pd.read_csv(str(IMG_DIR / "labels.csv"))
    df = df[df.filename.apply(lambda f: (IMG_DIR / f).exists())].reset_index(drop=True)
    print(f"\n  Images loaded : {len(df):,}")
    print(f"  In-field dist : {df.infield.value_counts().to_dict()}")
    print(f"  Activity dist : {df.activity_label.value_counts().to_dict()}")

    # ── 70 / 15 / 15 GROUP split by vehicle sequence (file_idx) ──────────────
    # Random per-image splits leak: consecutive GPS points produce nearly
    # identical satellite tiles, so train and test share the same fields and
    # accuracy measures memorisation. Grouping by file_idx keeps every image
    # from one vehicle sequence on the same side of the split, so the test
    # set contains fields the model has never seen.
    from sklearn.model_selection import GroupShuffleSplit
    y      = df.infield.values
    groups = df.file_idx.values
    idx    = np.arange(len(df))

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    idx_tr, idx_tmp = next(gss1.split(idx, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_rel, te_rel  = next(gss2.split(idx_tmp, y[idx_tmp], groups[idx_tmp]))
    idx_va, idx_te  = idx_tmp[va_rel], idx_tmp[te_rel]

    n_seq = lambda ii: len(np.unique(groups[ii]))
    print(f"  GROUP split by file_idx (70/15/15 approx) → "
          f"Train:{len(idx_tr):,} ({n_seq(idx_tr)} seqs)  "
          f"Val:{len(idx_va):,} ({n_seq(idx_va)} seqs)  "
          f"Test:{len(idx_te):,} ({n_seq(idx_te)} seqs)")
    assert not (set(groups[idx_tr]) & set(groups[idx_te])), "group leakage!"
    print(f"  Test in-field dist: {np.bincount(y[idx_te]).tolist()}")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    nw = min(8, os.cpu_count() or 4) if AMP else 0
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw > 0 and AMP))
    tr_dl = DataLoader(DualLabelDataset(df.iloc[idx_tr], IMG_DIR, train_tf),
                       args.batch_size, shuffle=True,  **kw)
    va_dl = DataLoader(DualLabelDataset(df.iloc[idx_va], IMG_DIR, val_tf),
                       args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(DualLabelDataset(df.iloc[idx_te], IMG_DIR, val_tf),
                       args.batch_size, shuffle=False, **kw)

    # ── Class weights for both heads ──────────────────────────────────────────
    cw_if  = compute_class_weight("balanced",
                                   classes=np.unique(y[idx_tr]), y=y[idx_tr])
    cw_if_t = torch.tensor(cw_if, dtype=torch.float32).to(device)

    y_act   = df.activity_label.values
    cw_act  = compute_class_weight("balanced",
                                    classes=np.arange(4), y=y_act[idx_tr])
    cw_act_t = torch.tensor(cw_act, dtype=torch.float32).to(device)

    print(f"  In-field weights : {cw_if.round(3)}")
    print(f"  Activity weights : {cw_act.round(3)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model  = DualHeadResNet(dropout=0.4)
    model  = maybe_wrap_ddp(model, device)
    try:   model = torch.compile(model); print("  torch.compile() ON")
    except Exception: pass
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    crit_if  = nn.CrossEntropyLoss(weight=cw_if_t,  label_smoothing=0.05)
    crit_act = nn.CrossEntropyLoss(weight=cw_act_t, label_smoothing=0.05)
    opt      = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched    = torch.optim.lr_scheduler.CosineAnnealingLR(
                   opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler   = _scaler()

    ckpt_path = Path("outputs/checkpoints/dual_head_cnn/best_model.pth")
    best_va   = 0.0; stale = 0
    hist = {"tr_loss": [], "tr_if_acc": [], "tr_act_acc": [],
            "va_loss": [], "va_if_acc": [], "va_act_acc": []}

    print(f"\n  Training for up to {args.epochs} epochs (patience={args.patience})")
    print(f"  Activity loss weight: {args.act_weight}\n")

    for ep in range(1, args.epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        tl = tif_c = tact_c = tt = 0
        for imgs, if_lbl, act_lbl in tr_dl:
            imgs    = imgs.to(device)
            if_lbl  = if_lbl.to(device)
            act_lbl = act_lbl.to(device)
            opt.zero_grad()
            with _cast():
                if_out, act_out = model(imgs)
                loss = crit_if(if_out, if_lbl) + args.act_weight * crit_act(act_out, act_lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl     += loss.item() * len(imgs)
            tif_c  += (if_out.argmax(1) == if_lbl).sum().item()
            tact_c += (act_out.argmax(1) == act_lbl).sum().item()
            tt     += len(imgs)
        sched.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        vl = vif_c = vact_c = vt = 0
        with torch.no_grad():
            for imgs, if_lbl, act_lbl in va_dl:
                imgs    = imgs.to(device)
                if_lbl  = if_lbl.to(device)
                act_lbl = act_lbl.to(device)
                with _cast():
                    if_out, act_out = model(imgs)
                    loss = crit_if(if_out, if_lbl) + args.act_weight * crit_act(act_out, act_lbl)
                vl     += loss.item() * len(imgs)
                vif_c  += (if_out.argmax(1) == if_lbl).sum().item()
                vact_c += (act_out.argmax(1) == act_lbl).sum().item()
                vt     += len(imgs)

        tif_a  = tif_c  / tt;  tact_a = tact_c / tt
        vif_a  = vif_c  / vt;  vact_a = vact_c / vt
        va_avg = (vif_a + vact_a) / 2

        hist["tr_loss"].append(tl / tt)
        hist["tr_if_acc"].append(tif_a); hist["tr_act_acc"].append(tact_a)
        hist["va_loss"].append(vl / vt)
        hist["va_if_acc"].append(vif_a); hist["va_act_acc"].append(vact_a)

        print(f"  ep{ep:3d}/{args.epochs}  "
              f"infield tr={tif_a:.3f} va={vif_a:.3f}  |  "
              f"activity tr={tact_a:.3f} va={vact_a:.3f}")

        if wandb_run:
            wandb_run.log({"epoch": ep,
                           "if_train_acc": tif_a, "if_val_acc": vif_a,
                           "act_train_acc": tact_a, "act_val_acc": vact_a,
                           "train_loss": tl / tt,  "val_loss": vl / vt})

        if va_avg > best_va:
            best_va = va_avg; stale = 0
            torch.save({"model_state_dict": model.state_dict(), "history": hist,
                        "idx_tr": idx_tr, "idx_va": idx_va, "idx_te": idx_te},
                       str(ckpt_path))
            print(f"           ✓ saved (avg_val={best_va:.4f})")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  [Early stop] best avg_val={best_va:.4f}"); break

    # ── Load best checkpoint and evaluate ─────────────────────────────────────
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    _unwrap(model).load_state_dict(_strip_prefixes(ckpt["model_state_dict"]))
    model.eval()

    all_if_y,   all_if_p,   all_if_prob  = [], [], []
    all_act_y,  all_act_p,  all_act_prob = [], [], []

    with torch.no_grad():
        for imgs, if_lbl, act_lbl in te_dl:
            imgs = imgs.to(device)
            with _cast(): if_out, act_out = model(imgs)
            all_if_prob.extend(F.softmax(if_out, dim=1)[:, 1].cpu().numpy())
            all_if_p.extend(if_out.argmax(1).cpu().numpy())
            all_if_y.extend(if_lbl.numpy())
            all_act_prob.extend(F.softmax(act_out, dim=1).cpu().numpy())
            all_act_p.extend(act_out.argmax(1).cpu().numpy())
            all_act_y.extend(act_lbl.numpy())

    IF_Y  = np.array(all_if_y);  IF_P  = np.array(all_if_p);  IF_PROB  = np.array(all_if_prob)
    ACT_Y = np.array(all_act_y); ACT_P = np.array(all_act_p); ACT_PROB = np.array(all_act_prob)

    if_acc  = accuracy_score(IF_Y,  IF_P)
    if_f1   = f1_score(IF_Y,  IF_P,  average="weighted", zero_division=0)
    act_acc = accuracy_score(ACT_Y, ACT_P)
    act_f1  = f1_score(ACT_Y, ACT_P, average="weighted", zero_division=0)

    try:    if_auc  = roc_auc_score(IF_Y,  IF_PROB)
    except: if_auc  = 0.0
    try:    act_auc = roc_auc_score(ACT_Y, ACT_PROB, multi_class="ovr", average="macro")
    except: act_auc = 0.0

    lnames = [ACT_NAMES[i] for i in range(4)]
    print(f"\n{'='*58}")
    print(f"  TEST RESULTS — DUAL-HEAD CNN")
    print(f"{'='*58}")
    print(f"  Head 1 — In-field / Off-field")
    print(f"    Accuracy : {if_acc*100:.2f}%   F1: {if_f1:.4f}   AUC: {if_auc:.4f}")
    print(f"  Head 2 — Activity Recognition")
    print(f"    Accuracy : {act_acc*100:.2f}%   F1: {act_f1:.4f}   AUC: {act_auc:.4f}")
    print(f"{'='*58}")
    print(f"\n  Activity detail:")
    present_labels = sorted(set(ACT_Y) | set(ACT_P))
    present_names  = [lnames[i] for i in present_labels]
    print(classification_report(ACT_Y, ACT_P, labels=present_labels,
                                 target_names=present_names, zero_division=0))

    if wandb_run:
        wandb_run.log({"test_if_acc": if_acc, "test_if_f1": if_f1, "test_if_auc": if_auc,
                       "test_act_acc": act_acc, "test_act_f1": act_f1, "test_act_auc": act_auc})

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_training_history(hist, "outputs/plots/dual_cnn_training_history.png")
    _plot_confusion(ACT_Y, ACT_P, lnames,
                    "Dual-Head CNN — Activity Confusion Matrix (Head 2)",
                    "outputs/plots/dual_cnn_activity_confusion.png")
    _plot_confusion(IF_Y, IF_P, ["Off-field", "In-field"],
                    "Dual-Head CNN — In-field Confusion Matrix (Head 1)",
                    "outputs/plots/dual_cnn_infield_confusion.png")

    metrics = {"infield_accuracy": if_acc, "infield_f1": if_f1, "infield_auc": if_auc,
               "activity_accuracy": act_acc, "activity_f1": act_f1, "activity_auc": act_auc}
    with open("outputs/metrics/dual_cnn_results_groupsplit.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  Checkpoint → {ckpt_path}")
    print(f"  Metrics    → outputs/metrics/dual_cnn_results_groupsplit.json")
    print(f"  Plots      → outputs/plots/dual_cnn_*.png")
    print(f"\n  ➜  Next: python scripts/02b_extract_cnn_features.py")
    return metrics


def main(args):
    print("=" * 60)
    print("  STEP 3b — DUAL-HEAD CNN")
    print("  Head 1 : In-field / Off-field  (binary)")
    print("  Head 2 : Activity recognition  (4-class)")
    print("  Backbone: ResNet18 (shared, ImageNet pretrained)")
    print("=" * 60)

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="harvest_intel",
                                   name=f"dual_head_cnn_ep{args.epochs}",
                                   config=vars(args))
            print("  WandB logging enabled ✓")
        except Exception as e:
            print(f"  WandB not available ({e})")

    train(args, wandb_run)
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train dual-head CNN")
    p.add_argument("--img_dir",    default="data/images")
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--batch_size", type=int,   default=64)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--wd",         type=float, default=1e-4)
    p.add_argument("--patience",   type=int,   default=12)
    p.add_argument("--act_weight", type=float, default=0.5,
                   help="Weight for activity loss relative to infield loss (default 0.5)")
    p.add_argument("--no_wandb",   action="store_true")
    main(p.parse_args())
