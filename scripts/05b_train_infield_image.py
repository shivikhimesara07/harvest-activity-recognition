#!/usr/bin/env python3
"""
STEP 5b — In-field / Off-field classifier: fine-tuned ResNet18 on satellite images.

Frozen ResNet18 features (step 05) gave 47% because ImageNet features don't
understand field boundaries. This script fine-tunes ResNet18 end-to-end with
in-field/off-field labels so the CNN learns field-specific visual features.

Models:
  1. Fine-tuned ResNet18 (last 2 layers unfrozen)
  2. Fine-tuned ResNet18 (all layers unfrozen)
  3. GPS + Fine-tuned ResNet18 fusion

Usage:
  python scripts/05b_train_infield_image.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from src.data.feature_engineering import FEATURE_COLS
from src.utils.gpu_utils import get_device, set_seeds

set_seeds(42)
device = get_device()
Path("outputs/plots").mkdir(parents=True, exist_ok=True)
Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
Path("outputs/checkpoints/infield_image").mkdir(parents=True, exist_ok=True)

IMG_DIR  = Path("data/images")
IMG_SIZE = 224
FEAT     = [c for c in FEATURE_COLS if c != "infield_ratio"]

AMP = device.type == "cuda"
try:
    from torch.amp import GradScaler, autocast
    scaler = GradScaler("cuda", enabled=AMP)
    cast   = lambda: autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    scaler = GradScaler(enabled=AMP)
    cast   = lambda: autocast(enabled=AMP)

TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TEST_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ── Dataset ───────────────────────────────────────────────────────────────────

class InfieldImageDS(Dataset):
    def __init__(self, rows, labels, gps=None, transform=None):
        self.rows  = rows       # list of (file_idx, t_start_ms)
        self.y     = labels
        self.gps   = gps        # optional GPS features (N, n_feat)
        self.tf    = transform
        self._cache = {}

    def __len__(self): return len(self.y)

    def _load(self, file_idx, t_ms):
        fname = f"f{int(file_idx):02d}_t{int(t_ms):015d}.png"
        path  = IMG_DIR / fname
        if path.exists():
            try:
                return Image.open(str(path)).convert("RGB")
            except Exception:
                pass
        return Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))

    def __getitem__(self, i):
        fi, tm = self.rows[i]
        img = self._load(fi, tm)
        if self.tf:
            img = self.tf(img)
        y = torch.tensor(self.y[i], dtype=torch.long)
        if self.gps is not None:
            g = torch.from_numpy(self.gps[i]).float()
            return img, g, y
        return img, y


# ── Models ────────────────────────────────────────────────────────────────────

def make_resnet(unfreeze="layer4"):
    """ResNet18 fine-tuned for binary in-field classification."""
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # Freeze all first
    for p in net.parameters():
        p.requires_grad = False
    if unfreeze == "layer4":
        for p in net.layer4.parameters():
            p.requires_grad = True
    elif unfreeze == "last2":
        for p in net.layer3.parameters():
            p.requires_grad = True
        for p in net.layer4.parameters():
            p.requires_grad = True
    elif unfreeze == "all":
        for p in net.parameters():
            p.requires_grad = True
    net.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(net.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128, 2)
    )
    return net


class GPSImageFusion(nn.Module):
    """Fine-tuned ResNet18 + GPS MLP fusion."""
    def __init__(self, n_gps):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for p in base.parameters():
            p.requires_grad = False
        for p in base.layer4.parameters():
            p.requires_grad = True
        self.img_enc = nn.Sequential(*list(base.children())[:-1])  # (B,512,1,1)
        self.gps_enc = nn.Sequential(
            nn.Linear(n_gps, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 256), nn.ReLU())
        self.head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(512 + 256, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, img, gps):
        f = self.img_enc(img).flatten(1)
        g = self.gps_enc(gps)
        return self.head(torch.cat([f, g], dim=1))


# ── Helpers ───────────────────────────────────────────────────────────────────

def plot_confusion(y_true, y_pred, title, path):
    cm   = confusion_matrix(y_true, y_pred)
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
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    print(f"\n  [{name}]")
    print(f"    Accuracy : {acc*100:.2f}%")
    print(f"    F1 (wtd) : {f1:.4f}")
    print(f"    ROC-AUC  : {auc:.4f}")
    print(classification_report(y_true, y_pred,
          target_names=["Off-field", "In-field"], zero_division=0))
    return dict(accuracy=acc, f1_weighted=f1, roc_auc=auc)


def train_model(model, tr_dl, va_dl, ckpt_path, epochs=60, use_gps=False):
    pos_w = float(sum(1 for *_, y in tr_dl.dataset if y == 0)) / \
            max(1, float(sum(1 for *_, y in tr_dl.dataset if y == 1)))
    cw   = torch.tensor([1.0, pos_w], dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    opt   = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best_va = 0.0; stale = 0
    for ep in range(1, epochs + 1):
        model.train(); tc = tt = 0
        for batch in tr_dl:
            if use_gps:
                imgs, gps, yb = batch
                imgs, gps, yb = imgs.to(device), gps.to(device), yb.to(device)
            else:
                imgs, yb = batch
                imgs, yb = imgs.to(device), yb.to(device)
            opt.zero_grad()
            with cast():
                out  = model(imgs, gps) if use_gps else model(imgs)
                loss = crit(out, yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tc += (out.argmax(1) == yb).sum().item(); tt += len(yb)
        sched.step()

        model.eval(); vc = vt = 0
        with torch.no_grad():
            for batch in va_dl:
                if use_gps:
                    imgs, gps, yb = batch
                    out = model(imgs.to(device), gps.to(device))
                else:
                    imgs, yb = batch
                    out = model(imgs.to(device))
                vc += (out.argmax(1) == yb.to(device)).sum().item(); vt += len(yb)
        va = vc / vt
        if ep % 10 == 0 or ep == 1:
            print(f"    ep{ep:3d}  train={tc/tt:.4f}  val={va:.4f}")
        if va > best_va:
            best_va = va; stale = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            stale += 1
            if stale >= 12:
                print(f"    Early stop  best_val={best_va:.4f}"); break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model


def evaluate(model, te_dl, use_gps=False):
    model.eval()
    all_pred, all_true, all_prob = [], [], []
    with torch.no_grad():
        for batch in te_dl:
            if use_gps:
                imgs, gps, yb = batch
                out = model(imgs.to(device), gps.to(device))
            else:
                imgs, yb = batch
                out = model(imgs.to(device))
            prob = F.softmax(out, dim=1).cpu().numpy()
            all_pred.extend(out.argmax(1).cpu().numpy())
            all_true.extend(yb.numpy())
            all_prob.extend(prob[:, 1])
    return np.array(all_true), np.array(all_pred), np.array(all_prob)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    feat_csv = Path("data/processed/activity_features.csv")
    df = pd.read_csv(str(feat_csv))
    print(f"  Windows loaded: {len(df):,}")

    df["label_infield"] = (df["infield_ratio"] >= 0.5).astype(int)
    print(f"  In-field : {df['label_infield'].sum():,}  ({df['label_infield'].mean()*100:.1f}%)")
    print(f"  Off-field: {(df['label_infield']==0).sum():,}")

    for col in FEAT:
        if col not in df.columns: df[col] = 0.0
        df[col] = df[col].fillna(df[col].median())

    # Check how many images exist
    n_imgs = sum(1 for _, row in df.iterrows()
                 if (IMG_DIR / f"f{int(row.file_idx):02d}_t{int(row.t_start_ms):015d}.png").exists())
    print(f"  Images found: {n_imgs:,} / {len(df):,}")
    if n_imgs < 100:
        print("ERROR: Very few images found. Run step 2 first (02_generate_images.py)")
        sys.exit(1)

    rows  = [(int(r.file_idx), int(r.t_start_ms)) for r in df.itertuples()]
    y     = df["label_infield"].values.astype(np.int64)
    gps_X = df[FEAT].values.astype(np.float32)

    # File-based split — avoids leakage from consecutive windows with near-identical images
    file_ids = df["file_idx"].values
    unique_files = sorted(df["file_idx"].unique())
    np.random.seed(42); np.random.shuffle(unique_files)
    n_te = max(1, int(len(unique_files) * 0.15))
    n_va = max(1, int(len(unique_files) * 0.15))
    te_files = set(unique_files[:n_te])
    va_files = set(unique_files[n_te:n_te + n_va])
    tr_files = set(unique_files[n_te + n_va:])

    tr_idx = np.where(np.isin(file_ids, list(tr_files)))[0]
    va_idx = np.where(np.isin(file_ids, list(va_files)))[0]
    te_idx = np.where(np.isin(file_ids, list(te_files)))[0]
    y_tr, y_va, y_te = y[tr_idx], y[va_idx], y[te_idx]

    print(f"  File-based split: {len(tr_files)} train files, {len(va_files)} val files, {len(te_files)} test files")

    sc = StandardScaler()
    gps_tr = sc.fit_transform(gps_X[tr_idx])
    gps_va = sc.transform(gps_X[va_idx])
    gps_te = sc.transform(gps_X[te_idx])

    rows_tr = [rows[i] for i in tr_idx]
    rows_va = [rows[i] for i in va_idx]
    rows_te = [rows[i] for i in te_idx]

    print(f"  Split: train={len(y_tr):,}  val={len(y_va):,}  test={len(y_te):,}")

    NW = 4 if AMP else 0
    BS = 64

    results = {}

    # ── 1. Fine-tuned ResNet18 (last 2 layers) ────────────────────────────────
    print(f"\n  Training Fine-tuned ResNet18 (layer3+4 unfrozen) on {device}...")
    ds_tr = InfieldImageDS(rows_tr, y_tr, transform=TRAIN_TF)
    ds_va = InfieldImageDS(rows_va, y_va, transform=TEST_TF)
    ds_te = InfieldImageDS(rows_te, y_te, transform=TEST_TF)
    tr_dl = DataLoader(ds_tr, batch_size=BS, shuffle=True,  num_workers=NW, pin_memory=AMP)
    va_dl = DataLoader(ds_va, batch_size=BS, shuffle=False, num_workers=NW, pin_memory=AMP)
    te_dl = DataLoader(ds_te, batch_size=BS, shuffle=False, num_workers=NW, pin_memory=AMP)

    model1 = make_resnet("last2").to(device)
    model1 = train_model(model1, tr_dl, va_dl,
                          "outputs/checkpoints/infield_image/resnet_last2.pth", epochs=60)
    y_true, y_pred1, y_prob1 = evaluate(model1, te_dl)
    results["resnet_finetune_last2"] = print_metrics("ResNet18 (layer3+4 unfrozen)",
                                                       y_true, y_pred1, y_prob1)
    plot_confusion(y_true, y_pred1, "In-field — ResNet18 Fine-tuned (last 2 layers)",
                   "outputs/plots/infield_resnet_last2_confusion.png")

    # ── 2. Fine-tuned ResNet18 (all layers) ──────────────────────────────────
    print(f"\n  Training Fine-tuned ResNet18 (all layers) on {device}...")
    model2 = make_resnet("all").to(device)
    model2 = train_model(model2, tr_dl, va_dl,
                          "outputs/checkpoints/infield_image/resnet_all.pth", epochs=60)
    y_true, y_pred2, y_prob2 = evaluate(model2, te_dl)
    results["resnet_finetune_all"] = print_metrics("ResNet18 (all layers unfrozen)",
                                                     y_true, y_pred2, y_prob2)
    plot_confusion(y_true, y_pred2, "In-field — ResNet18 Fine-tuned (all layers)",
                   "outputs/plots/infield_resnet_all_confusion.png")

    # ── 3. GPS + Fine-tuned ResNet18 fusion ──────────────────────────────────
    print(f"\n  Training GPS + Fine-tuned ResNet18 Fusion on {device}...")
    ds_tr_g = InfieldImageDS(rows_tr, y_tr, gps=gps_tr, transform=TRAIN_TF)
    ds_va_g = InfieldImageDS(rows_va, y_va, gps=gps_va, transform=TEST_TF)
    ds_te_g = InfieldImageDS(rows_te, y_te, gps=gps_te, transform=TEST_TF)
    tr_dl_g = DataLoader(ds_tr_g, batch_size=BS, shuffle=True,  num_workers=NW, pin_memory=AMP)
    va_dl_g = DataLoader(ds_va_g, batch_size=BS, shuffle=False, num_workers=NW, pin_memory=AMP)
    te_dl_g = DataLoader(ds_te_g, batch_size=BS, shuffle=False, num_workers=NW, pin_memory=AMP)

    model3 = GPSImageFusion(len(FEAT)).to(device)
    model3 = train_model(model3, tr_dl_g, va_dl_g,
                          "outputs/checkpoints/infield_image/gps_resnet_fusion.pth",
                          epochs=60, use_gps=True)
    y_true, y_pred3, y_prob3 = evaluate(model3, te_dl_g, use_gps=True)
    results["gps_resnet_fusion"] = print_metrics("GPS + ResNet18 Fusion",
                                                   y_true, y_pred3, y_prob3)
    plot_confusion(y_true, y_pred3, "In-field — GPS + ResNet18 Fusion",
                   "outputs/plots/infield_gps_resnet_fusion_confusion.png")

    # ── 4. Image Sequence Transformer (cached features, seq_len=20) ──────────
    img_feat_cache = Path("data/processed/img_features.npy")
    idx_cache      = Path("data/processed/img_features_idx.npy")
    if img_feat_cache.exists():
        print(f"\n  Training Image Sequence Transformer on {device}...")
        all_img = np.load(str(img_feat_cache))
        IMG_DIM = all_img.shape[1]

        Xi_full = np.zeros((len(df), IMG_DIM), dtype=np.float32)
        if idx_cache.exists():
            cached_idx = np.load(str(idx_cache))
            idx_to_pos = {int(ci): pos for pos, ci in enumerate(cached_idx)}
            for i, orig_idx in enumerate(df.index):
                if int(orig_idx) in idx_to_pos:
                    Xi_full[i] = all_img[idx_to_pos[int(orig_idx)]]
        else:
            Xi_full[:len(all_img)] = all_img[:len(df)]

        SEQ_LEN = 20
        STRIDE  = max(1, SEQ_LEN // 6)

        # Build sequences grouped by (file_idx, vehicle_id)
        group_col = "vehicle_id" if "vehicle_id" in df.columns else "file_idx"
        group_cols = ["file_idx", group_col] if group_col != "file_idx" else ["file_idx"]

        img_seqs, seq_labels, seq_file = [], [], []
        for gkey, grp in df.groupby(group_cols):
            fidx = gkey[0] if isinstance(gkey, tuple) else gkey
            idxs = grp.index.values
            n = len(idxs)
            if n < SEQ_LEN:
                pad = np.zeros((SEQ_LEN, IMG_DIM), np.float32)
                pad[-n:] = Xi_full[idxs]
                lab = int(y[idxs[-1]])
                img_seqs.append(pad); seq_labels.append(lab); seq_file.append(fidx)
            else:
                for s in range(0, n - SEQ_LEN + 1, STRIDE):
                    wi = idxs[s:s+SEQ_LEN]
                    lab = int(np.round(y[wi].mean()))
                    img_seqs.append(Xi_full[wi])
                    seq_labels.append(lab); seq_file.append(fidx)

        img_seqs   = np.array(img_seqs,   np.float32)
        seq_labels = np.array(seq_labels, np.int64)
        seq_file   = np.array(seq_file)
        print(f"  Sequences: {len(seq_labels):,}  "
              f"(in-field={seq_labels.sum():,}, off-field={(seq_labels==0).sum():,})")

        s_tr = np.where(np.isin(seq_file, list(tr_files)))[0]
        s_va = np.where(np.isin(seq_file, list(va_files)))[0]
        s_te = np.where(np.isin(seq_file, list(te_files)))[0]

        class SeqDS(Dataset):
            def __init__(self, seqs, labels):
                self.x = torch.from_numpy(seqs).float()
                self.y = torch.from_numpy(labels).long()
            def __len__(self): return len(self.y)
            def __getitem__(self, i): return self.x[i], self.y[i]

        class ImgSeqTransformer(nn.Module):
            def __init__(self, img_dim=512, n_heads=4, n_layers=2, dropout=0.3):
                super().__init__()
                self.proj = nn.Linear(img_dim, 256)
                enc_layer = nn.TransformerEncoderLayer(256, n_heads, 512,
                                                        dropout=dropout, batch_first=True)
                self.enc  = nn.TransformerEncoder(enc_layer, n_layers)
                self.head = nn.Sequential(
                    nn.Dropout(dropout), nn.Linear(256, 128), nn.ReLU(),
                    nn.Dropout(dropout*0.5), nn.Linear(128, 2))
            def forward(self, x):
                x = self.proj(x)
                x = self.enc(x)
                return self.head(x.mean(dim=1))

        s_tr_dl = DataLoader(SeqDS(img_seqs[s_tr], seq_labels[s_tr]),
                              batch_size=128, shuffle=True,  num_workers=NW, pin_memory=AMP)
        s_va_dl = DataLoader(SeqDS(img_seqs[s_va], seq_labels[s_va]),
                              batch_size=128, shuffle=False, num_workers=NW, pin_memory=AMP)
        s_te_dl = DataLoader(SeqDS(img_seqs[s_te], seq_labels[s_te]),
                              batch_size=128, shuffle=False, num_workers=NW, pin_memory=AMP)

        seq_model = ImgSeqTransformer().to(device)
        pos_w = float((seq_labels[s_tr] == 0).sum()) / max(1, float((seq_labels[s_tr] == 1).sum()))
        cw    = torch.tensor([1.0, pos_w], dtype=torch.float32).to(device)
        crit  = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
        opt   = torch.optim.AdamW(seq_model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-6)

        best_va = 0.0; stale = 0
        ckpt_s  = "outputs/checkpoints/infield_image/img_seq_transformer.pth"
        for ep in range(1, 81):
            seq_model.train(); tc = tt = 0
            for xb, yb in s_tr_dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                with cast():
                    out  = seq_model(xb)
                    loss = crit(out, yb)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tc += (out.argmax(1) == yb).sum().item(); tt += len(yb)
            sched.step()
            seq_model.eval(); vc = vt = 0
            with torch.no_grad():
                for xb, yb in s_va_dl:
                    out = seq_model(xb.to(device))
                    vc += (out.argmax(1) == yb.to(device)).sum().item(); vt += len(yb)
            va = vc / vt
            if ep % 10 == 0 or ep == 1:
                print(f"    ep{ep:3d}  train={tc/tt:.4f}  val={va:.4f}")
            if va > best_va:
                best_va = va; stale = 0
                torch.save(seq_model.state_dict(), ckpt_s)
            else:
                stale += 1
                if stale >= 15:
                    print(f"    Early stop  best_val={best_va:.4f}"); break

        seq_model.load_state_dict(torch.load(ckpt_s, map_location=device, weights_only=True))
        seq_model.eval()
        all_pred, all_true, all_prob = [], [], []
        with torch.no_grad():
            for xb, yb in s_te_dl:
                out  = seq_model(xb.to(device))
                prob = F.softmax(out, dim=1).cpu().numpy()
                all_pred.extend(out.argmax(1).cpu().numpy())
                all_true.extend(yb.numpy())
                all_prob.extend(prob[:, 1])
        results["img_seq_transformer"] = print_metrics(
            "Image Sequence Transformer", np.array(all_true),
            np.array(all_pred), np.array(all_prob))
        plot_confusion(np.array(all_true), np.array(all_pred),
                       "In-field — Image Sequence Transformer",
                       "outputs/plots/infield_img_seq_transformer_confusion.png")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  SUMMARY — In-field Image Models")
    print(f"{'='*60}")
    for name, m in results.items():
        print(f"  {name:<30}  Acc={m['accuracy']*100:.2f}%  "
              f"F1={m['f1_weighted']:.4f}  AUC={m['roc_auc']:.4f}")
    print()
    print("  Compare with GPS-only (step 05):")
    print("    random_forest                   Acc=95.62%  F1=0.9551  AUC=0.9831")

    with open("outputs/metrics/infield_image_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n  Results → outputs/metrics/infield_image_results.json")
    print("  Plots   → outputs/plots/infield_resnet_*.png")


if __name__ == "__main__":
    main()
