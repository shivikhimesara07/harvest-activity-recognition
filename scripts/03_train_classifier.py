#!/usr/bin/env python3
"""
STEP 3 — Train in-field / off-field CNN classifier on satellite images.

Metrics reported:
  - Accuracy
  - F1 score (weighted and per-class)
  - ROC-AUC
  - Confusion matrix
  - Misclassification analysis

Split: 70% train / 15% val / 15% test
Model: ResNet18 pretrained on ImageNet (fine-tuned for binary classification)
WandB: logs training curves, metrics, sample images (optional)

Usage:
  python scripts/03_train_classifier.py
  python scripts/03_train_classifier.py --no_wandb      # skip WandB logging
  python scripts/03_train_classifier.py --epochs 30
"""
import sys, os, json, argparse, time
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
                              confusion_matrix, classification_report,
                              roc_curve)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from src.utils.gpu_utils import get_device, set_seeds, maybe_wrap_ddp

set_seeds(42)
device = get_device()
AMP = device.type == "cuda"

Path("outputs/plots").mkdir(parents=True, exist_ok=True)
Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class InFieldDataset(Dataset):
    def __init__(self, df, img_dir, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.tf = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(str(self.img_dir / row.filename)).convert("RGB")
        return self.tf(img), torch.tensor(int(row.infield), dtype=torch.long)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class InFieldResNet(nn.Module):
    """ResNet18 fine-tuned for binary in-field / off-field classification."""
    def __init__(self, dropout=0.4):
        super().__init__()
        try:
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            print("  ResNet18: ImageNet pretrained weights loaded ✓")
        except Exception:
            base = models.resnet18(weights=None)
            print("  ResNet18: random init (no internet access)")
        feat = base.fc.in_features
        base.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, 2)   # 2 outputs: [Off-field, In-field]
        )
        self.model = base

    def forward(self, x):
        return self.model(x)


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS & PLOTS (no paper comparison — just your results)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_all_metrics(y_true, y_pred, y_prob):
    """Compute accuracy, F1, ROC-AUC."""
    acc   = accuracy_score(y_true, y_pred)
    f1_w  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_m  = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    f1_c  = f1_score(y_true, y_pred, average=None,       zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.0
    return dict(accuracy=acc, f1_weighted=f1_w, f1_macro=f1_m,
                f1_off_field=float(f1_c[0]), f1_in_field=float(f1_c[1]),
                roc_auc=auc)


def plot_confusion_matrix(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    lnames = ["Off-field", "In-field"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("In-Field / Off-Field Classifier — Confusion Matrix",
                 fontsize=13, fontweight="bold")
    cm_n = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    for ax, data, fmt, title in zip(
            axes, [cm_n, cm], [".1%", "d"],
            ["Row % (how often each class is correct)", "Raw counts"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=lnames, yticklabels=lnames,
                    ax=ax, linewidths=0.5, square=True, annot_kws={"size": 13})
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True", fontsize=11)
        ax.set_title(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix → {out_path}")


def plot_roc_curve(y_true, y_prob, auc, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2.5, color="#3B82F6", label=f"ROC curve (AUC = {auc:.4f})")
    ax.plot([0,1],[0,1], ls="--", color="grey", lw=1)
    ax.fill_between(fpr, tpr, alpha=0.12, color="#3B82F6")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — In-Field Classifier", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ROC curve → {out_path}")


def plot_training_history(hist, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Training History — In-Field Classifier", fontweight="bold")
    eps = range(1, len(hist["tr_loss"])+1)
    for ax, (tk, vk), ylabel in zip(
            axes, [("tr_loss","va_loss"),("tr_acc","va_acc")], ["Loss","Accuracy"]):
        ax.plot(eps, hist[tk], label="Train", lw=2, color="#3B82F6")
        ax.plot(eps, hist[vk], label="Val",   lw=2, color="#EF4444", ls="--")
        ax.set_title(ylabel); ax.legend(); ax.grid(True, alpha=0.3)
        ax.set_xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Training history → {out_path}")


def plot_misclassification_grid(df_errors, img_dir, out_path, n=16):
    """
    Show a grid of misclassified images with:
    - What the true label was
    - What the model predicted
    - The model's confidence
    This helps understand WHY it went wrong.
    """
    df_show = df_errors.head(n)
    cols = min(4, len(df_show))
    rows = (len(df_show) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*3.8))
    fig.suptitle(f"Misclassified Images — {len(df_errors)} total errors",
                 fontsize=13, fontweight="bold", y=1.01)
    axes = np.array(axes).flatten() if rows > 1 or cols > 1 else [axes]
    lnames = ["Off-field", "In-field"]
    for i, (_, row) in enumerate(df_show.iterrows()):
        ax = axes[i]
        img_path = Path(img_dir) / row.filename
        if img_path.exists():
            img = Image.open(str(img_path)).convert("RGB")
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "Image\nnot found", ha="center", va="center",
                    transform=ax.transAxes)
        true_lbl = lnames[int(row.true_label)]
        pred_lbl = lnames[int(row.pred_label)]
        conf     = float(row.confidence)
        ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl}  (conf={conf:.2f})",
                     fontsize=8, color="red")
        ax.axis("off")
    for j in range(i+1, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Misclassification grid → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MISCLASSIFICATION DEBUGGING
# ═══════════════════════════════════════════════════════════════════════════════

def debug_misclassifications(model, te_dl, df_test, img_dir):
    """
    Analyse every misclassified image and explain why it likely went wrong.
    """
    model.eval()
    errors = []
    with torch.no_grad():
        idx = 0
        for imgs, labels in te_dl:
            imgs = imgs.to(device)
            with _cast(): logits = model(imgs)
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (probs > 0.5).astype(int)
            for j, (p, t, c) in enumerate(zip(preds, labels.numpy(), probs)):
                if p != t:
                    row = df_test.iloc[idx + j]
                    errors.append({
                        "filename":    row.filename,
                        "true_label":  int(t),
                        "pred_label":  int(p),
                        "confidence":  float(c),
                        "vehicle_type": row.vehicle_type,
                        "activity_name": row.activity_name,
                    })
            idx += len(labels)

    df_errors = pd.DataFrame(errors)
    if len(df_errors) == 0:
        print("  No misclassifications!")
        return df_errors

    print(f"\n{'─'*60}")
    print(f"  MISCLASSIFICATION ANALYSIS  ({len(df_errors)} errors)")
    print(f"{'─'*60}")

    # False positives: predicted In-field but actually Off-field
    fp = df_errors[df_errors.true_label == 0]
    fn = df_errors[df_errors.true_label == 1]
    print(f"\n  False positives (Off-field → predicted In-field): {len(fp)}")
    print(f"    Likely cause: vehicle parked at field boundary, or")
    print(f"    low-speed movement that looks like field activity")
    if len(fp):
        print(f"    Most common vehicle type: {fp.vehicle_type.mode().iloc[0]}")
        print(f"    Average confidence: {fp.confidence.mean():.3f}")

    print(f"\n  False negatives (In-field → predicted Off-field): {len(fn)}")
    print(f"    Likely cause: vehicle moving fast in field (harvest end)")
    print(f"    or field edge overlapping with road tile")
    if len(fn):
        print(f"    Most common vehicle type: {fn.vehicle_type.mode().iloc[0]}")
        print(f"    Average confidence: {1-fn.confidence.mean():.3f}")

    print(f"\n  By vehicle type:")
    for vt, vdf in df_errors.groupby("vehicle_type"):
        print(f"    {vt:<12}: {len(vdf)} errors")

    print(f"\n  By activity:")
    for act, adf in df_errors.groupby("activity_name"):
        print(f"    {act:<14}: {len(adf)} errors")

    print(f"\n  WHAT TO DO ABOUT IT:")
    print(f"    1. Field boundary confusion → increase bounding box size (HALF_M > 150m)")
    print(f"       so the model sees more context around the vehicle")
    print(f"    2. Speed confusion → add vehicle-type-specific speed thresholds")
    print(f"       as additional features alongside the CNN")
    print(f"    3. Low-confidence errors (conf 0.4-0.6) → use a confidence threshold")
    print(f"       and fall back to GPS-feature model for uncertain predictions")
    print(f"    4. High-confidence errors (conf >0.8) → the satellite background")
    print(f"       is misleading; consider adding speed coloring weight")

    return df_errors


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def train(args, wandb_run=None):
    IMG_DIR = Path(args.img_dir)
    if not (IMG_DIR / "labels.csv").exists():
        print(f"ERROR: {IMG_DIR}/labels.csv not found. Run step 2 first.")
        sys.exit(1)

    df = pd.read_csv(str(IMG_DIR / "labels.csv"))
    df = df[df.filename.apply(lambda f: (IMG_DIR/f).exists())].reset_index(drop=True)
    print(f"\n  Images: {len(df):,}  In-field: {df.infield.sum():,}  Off-field: {(df.infield==0).sum():,}")

    # ── 70/15/15 split ────────────────────────────────────────────────────────
    y = df.infield.values
    idx = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50,
                                        stratify=y[idx_tmp], random_state=42)
    print(f"  Split 70/15/15 — Train: {len(idx_tr):,}  Val: {len(idx_va):,}  Test: {len(idx_te):,}")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    nw = min(8, os.cpu_count() or 4) if AMP else 0
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw>0 and AMP))
    tr_dl = DataLoader(InFieldDataset(df.iloc[idx_tr], IMG_DIR, train_tf), args.batch_size, shuffle=True,  **kw)
    va_dl = DataLoader(InFieldDataset(df.iloc[idx_va], IMG_DIR, val_tf),   args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(InFieldDataset(df.iloc[idx_te], IMG_DIR, val_tf),   args.batch_size, shuffle=False, **kw)

    # Class weights (balanced)
    cw   = compute_class_weight("balanced", classes=np.unique(y[idx_tr]), y=y[idx_tr])
    cw_t = torch.tensor(cw, dtype=torch.float32).to(device)
    print(f"  Class weights: off={cw[0]:.3f}  in={cw[1]:.3f}")

    model  = InFieldResNet(dropout=0.4)
    model  = maybe_wrap_ddp(model, device)
    try:   model = torch.compile(model); print("  torch.compile() ON")
    except Exception: pass
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    crit   = nn.CrossEntropyLoss(weight=cw_t, label_smoothing=0.05)
    opt    = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr*0.01)
    scaler = _scaler()

    ckpt_path = Path("outputs/checkpoints/infield_resnet/best_model.pth")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_va=0.0; stale=0; hist={"tr_loss":[],"tr_acc":[],"va_loss":[],"va_acc":[]}

    print(f"\n  Training for up to {args.epochs} epochs (patience={args.patience})...")
    for ep in range(1, args.epochs+1):
        model.train(); tl=tc=tt=0
        for imgs, labels in tr_dl:
            imgs=imgs.to(device); labels=labels.to(device)
            opt.zero_grad()
            with _cast(): out=model(imgs); loss=crit(out,labels)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt); scaler.update()
            tl+=loss.item()*len(labels); tc+=(out.argmax(1)==labels).sum().item(); tt+=len(labels)
        sched.step()

        model.eval(); vl=vc=vt=0
        with torch.no_grad():
            for imgs,labels in va_dl:
                imgs=imgs.to(device); labels=labels.to(device)
                with _cast(): out=model(imgs); loss=crit(out,labels)
                vl+=loss.item()*len(labels); vc+=(out.argmax(1)==labels).sum().item(); vt+=len(labels)

        ta=tc/tt; va=vc/vt
        hist["tr_loss"].append(tl/tt); hist["tr_acc"].append(ta)
        hist["va_loss"].append(vl/vt); hist["va_acc"].append(va)
        print(f"  ep{ep:3d}/{args.epochs}  tr={ta:.4f}  val={va:.4f}")

        if wandb_run:
            wandb_run.log({"epoch":ep,"train_acc":ta,"val_acc":va,
                           "train_loss":tl/tt,"val_loss":vl/vt})

        if va > best_va:
            best_va=va; stale=0
            torch.save({"model_state_dict":model.state_dict(),"history":hist}, str(ckpt_path))
        else:
            stale+=1
            if stale >= args.patience:
                print(f"  [Early stop] best val={best_va:.4f}"); break

    # ── Load best and evaluate ────────────────────────────────────────────────
    from src.training.trainer import _strip_prefixes, _unwrap
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    _unwrap(model).load_state_dict(_strip_prefixes(ckpt["model_state_dict"]))
    model.eval()

    all_p, all_y, all_prob = [], [], []
    with torch.no_grad():
        for imgs, labels in te_dl:
            imgs=imgs.to(device)
            with _cast(): out=model(imgs)
            prob = F.softmax(out, dim=1)[:,1].cpu().numpy()
            all_prob.extend(prob)
            all_p.extend(out.argmax(1).cpu().numpy())
            all_y.extend(labels.numpy())

    Y=np.array(all_y); P=np.array(all_p); PROB=np.array(all_prob)
    metrics = compute_all_metrics(Y, P, PROB)

    print(f"\n{'='*55}")
    print(f"  TEST RESULTS")
    print(f"{'='*55}")
    print(f"  Accuracy  : {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"  F1 (macro)   : {metrics['f1_macro']:.4f}")
    print(f"  F1 Off-field : {metrics['f1_off_field']:.4f}")
    print(f"  F1 In-field  : {metrics['f1_in_field']:.4f}")
    print(f"  ROC-AUC      : {metrics['roc_auc']:.4f}")
    print(f"{'='*55}")
    print(f"\n{classification_report(Y, P, target_names=['Off-field','In-field'], zero_division=0)}")

    if wandb_run:
        wandb_run.log({f"test_{k}": v for k, v in metrics.items()})

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_confusion_matrix(Y, P, "outputs/plots/infield_confusion_matrix.png")
    plot_roc_curve(Y, PROB, metrics["roc_auc"], "outputs/plots/infield_roc_curve.png")
    plot_training_history(hist, "outputs/plots/infield_training_history.png")

    # ── Misclassification debugging ───────────────────────────────────────────
    df_test = df.iloc[idx_te].reset_index(drop=True)
    df_errors = debug_misclassifications(model, te_dl, df_test, IMG_DIR)
    if len(df_errors):
        df_errors.to_csv("outputs/metrics/infield_errors.csv", index=False)
        plot_misclassification_grid(df_errors, IMG_DIR,
                                     "outputs/plots/infield_misclassifications.png")

    # ── Save metrics ──────────────────────────────────────────────────────────
    with open("outputs/metrics/infield_results.json","w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics → outputs/metrics/infield_results.json")
    print(f"  Plots   → outputs/plots/")
    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main(args):
    print("="*60)
    print("  STEP 3 — IN-FIELD / OFF-FIELD CNN CLASSIFIER")
    print("  Model: ResNet18  |  Split: 70/15/15")
    print("  Metrics: Accuracy + F1 + ROC-AUC + Confusion Matrix")
    print("="*60)

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project="harvest_intel",
                name=f"infield_resnet18_ep{args.epochs}",
                config=vars(args))
            print("  WandB logging enabled ✓")
        except Exception as e:
            print(f"  WandB not available ({e}) — continuing without it")

    train(args, wandb_run)

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train in-field/off-field CNN classifier")
    p.add_argument("--img_dir",   default="data/images")
    p.add_argument("--epochs",    type=int,   default=50)
    p.add_argument("--batch_size",type=int,   default=64)
    p.add_argument("--lr",        type=float, default=3e-4)
    p.add_argument("--wd",        type=float, default=1e-4)
    p.add_argument("--patience",  type=int,   default=12)
    p.add_argument("--no_wandb",  action="store_true")
    main(p.parse_args())
