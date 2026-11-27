#!/usr/bin/env python3
"""
STEP 8 — Multi-architecture Activity Recognition: GPS + Images.

Trains and compares 4 architectures for PER-WINDOW (frame-level) activity
recognition:
  1. BiLSTM + Image        — Bidirectional LSTM on GPS, fused with each
                              window's own image at every timestep
  2. Transformer + Image    — Transformer encoder on GPS, same per-timestep fusion
  3. Image + GPS concat     — same fusion, simplest classifier head
  4. Cross-Attention        — GPS Transformer attends over the image sequence
                              at every timestep (paper-style, most expressive)

4 classes: Harvesting / Loading / Unloading / Idle  (Transporting has no GT,
excluded — see mat_loader.py).

WHY FRAME-LEVEL, NOT ONE LABEL PER 20-MINUTE WINDOW (design history):
  The original design predicted ONE multi-label checklist per 20-minute
  sequence, built by voting: an activity counted if it filled >=10% of the
  sequence's 40 windows. This drew direct, well-founded criticism in review:
    - The 10% vote threshold was arbitrary, with no principled justification.
    - A 20-minute answer is not useful for an activity (e.g. Unloading) that
      only lasts a few minutes — "it happened sometime in this 20-min block"
      barely tells you anything actionable.
    - The vote threshold structurally BIASES AGAINST short activities: an
      event lasting ~4 windows sits right at the 10%-of-40 cutoff by
      construction, so ordinary GPS noise can flip the whole block's label.
  The fix: every window already has its own real per-second ground truth
  (see mat_loader._decode_activity). Instead of voting them into one blurry
  label, the model now predicts EVERY window's own activity directly. The
  20-minute sequence is kept only as CONTEXT (so e.g. the model can see a
  kart approaching before Loading starts) — never as the unit being labeled.
  This deletes the vote threshold entirely (nothing left to vote on) and
  produces a genuinely useful output: a full activity timeline, not one
  blurry checkbox per 20 minutes.

GPS features: per-window (60s window, 30s stride) engineered features.
Image features: extracted from pretrained ResNet18 backbone (frozen).
Sequence: 40 windows = 20 real minutes of CONTEXT (30s apart, so
40*30s = 1200s); the model outputs one prediction per window in that context.

Usage:
  python scripts/08_train_multiarch.py --no_wandb
  python scripts/08_train_multiarch.py --no_wandb --kfold 5 --seeds 3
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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from src.utils.gpu_utils import get_device, set_seeds
from src.data.feature_engineering import FEATURE_COLS

set_seeds(42)
device = get_device()
AMP = device.type == "cuda"

for d in ["outputs/plots", "outputs/metrics", "logs",
          "outputs/checkpoints/multiarch"]:
    Path(d).mkdir(parents=True, exist_ok=True)

# Transporting has NO ground-truth annotations in the MAT file — all
# Transporting points are rule-based heuristics, not human labels. Excluded,
# same as before.
#
# Label semantics (see src/data/mat_loader.py for the full derivation):
#   Loading   = vehicle actively RECEIVING grain from another vehicle
#   Unloading = vehicle actively GIVING grain to another vehicle
#   Harvesting = combine, in-field, at typical harvesting speed (no direct
#                GT column exists for this — verified empirically; see
#                mat_loader.py's ACT_MAP comment for the full investigation)
ACT_NAMES  = ["Harvesting", "Loading", "Unloading", "Idle"]
N_CLASSES  = len(ACT_NAMES)
IMG_DIR    = Path("data/images")
IMG_FEAT_DIM = 512   # ResNet18 backbone output

# infield_ratio included (directly diagnostic of the Harvesting/Idle boundary
# for combines); n_kart_nearby / n_truck_nearby excluded — those exist only
# as Model 2's coordination-target ingredients.
GPS_FEATURES = [c for c in FEATURE_COLS
                if c not in ("n_kart_nearby", "n_truck_nearby")]
N_GPS = len(GPS_FEATURES)

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_image_features(df_windows: pd.DataFrame) -> np.ndarray:
    """Extract 512-dim ResNet18 features for every window image."""
    print("\n  Extracting image features with ResNet18 backbone...")
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()   # remove classifier → 512-dim output
    backbone = backbone.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    feats = np.zeros((len(df_windows), IMG_FEAT_DIM), dtype=np.float32)
    batch_imgs, batch_idx = [], []

    def flush():
        if not batch_imgs: return
        t = torch.stack(batch_imgs).to(device)
        with torch.no_grad(), _cast():
            out = backbone(t).cpu().numpy()
        for ii, f in zip(batch_idx, out):
            feats[ii] = f
        batch_imgs.clear(); batch_idx.clear()

    for i, row in enumerate(df_windows.itertuples()):
        fname = f"f{int(row.file_idx):02d}_t{int(row.t_start_ms):015d}.png"
        path  = IMG_DIR / fname
        if path.exists():
            try:
                img = Image.open(str(path)).convert("RGB")
                batch_imgs.append(tf(img))
                batch_idx.append(i)
            except Exception:
                pass
        if len(batch_imgs) >= 128:
            flush()
        if i % 2000 == 0:
            print(f"    {i}/{len(df_windows)}", flush=True)

    flush()
    print(f"  Done. Feature shape: {feats.shape}")
    return feats


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class MultiArchDS(Dataset):
    """Each item is one 40-window CONTEXT sequence, but the TARGET is a
    per-window (frame-level) label array — one activity per window, not one
    label for the whole sequence. step_mask marks which of the 40 positions
    are real windows vs. zero-padding (for vehicles with <40 windows total)."""
    def __init__(self, gps_seqs, img_seqs, step_labels, step_mask, augment=False):
        self.gps  = torch.from_numpy(gps_seqs).float()     # (N, T, G)
        self.imgs = torch.from_numpy(img_seqs).float()     # (N, T, 512)
        self.lbl  = torch.from_numpy(step_labels).long()   # (N, T)
        self.msk  = torch.from_numpy(step_mask).float()    # (N, T)
        self.augment = augment
    def __len__(self): return len(self.lbl)
    def __getitem__(self, i):
        g, im, lb, m = self.gps[i], self.imgs[i], self.lbl[i], self.msk[i]
        if self.augment:
            # GPS features are z-scored, so sigma=0.05 is a gentle jitter.
            g = g + torch.randn_like(g) * 0.05
            # Random time-span mask: hide a short stretch of the sequence so
            # the model can't rely on any single window being present.
            if torch.rand(1).item() < 0.5:
                T = g.shape[0]
                w = int(torch.randint(1, max(2, T // 8), (1,)).item())
                s = int(torch.randint(0, T - w + 1, (1,)).item())
                g[s:s + w] = 0.0
        return g, im, lb, m


# ═══════════════════════════════════════════════════════════════════════════════
# MODELS — every model outputs (B, T, N_CLASSES): one classification PER
# WINDOW, fusing that window's own GPS state with that window's own image.
# No pooling over time anywhere — the whole point of the redesign is that
# the sequence is context, not the unit being labeled.
# ═══════════════════════════════════════════════════════════════════════════════

class GPSBiLSTM(nn.Module):
    """Bidirectional LSTM on GPS + per-window image, fused at every timestep."""
    def __init__(self, n_gps, hidden=256, layers=2, dropout=0.35):
        super().__init__()
        self.lstm     = nn.LSTM(n_gps, hidden, layers, batch_first=True,
                                bidirectional=True,
                                dropout=dropout if layers > 1 else 0.0)
        self.img_proj = nn.Linear(IMG_FEAT_DIM, 128)
        self.head     = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden*2 + 128, 256),
            nn.ReLU(), nn.Dropout(dropout*0.5), nn.Linear(256, N_CLASSES))

    def forward(self, gps, imgs):
        h, _   = self.lstm(gps)                      # (B, T, hidden*2)
        i_feat = F.relu(self.img_proj(imgs))          # (B, T, 128) — every window's own image
        return self.head(torch.cat([h, i_feat], dim=2))   # (B, T, N_CLASSES)


class GPSTransformer(nn.Module):
    """Transformer on GPS + per-window image, fused at every timestep."""
    def __init__(self, n_gps, d_model=128, nhead=4, layers=2, dropout=0.2):
        super().__init__()
        self.proj     = nn.Linear(n_gps, d_model)
        enc_layer     = nn.TransformerEncoderLayer(d_model, nhead, 256,
                                                   dropout=dropout, batch_first=True)
        self.enc      = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.img_proj = nn.Linear(IMG_FEAT_DIM, 128)
        self.head     = nn.Sequential(
            nn.Linear(d_model + 128, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, N_CLASSES))

    def forward(self, gps, imgs):
        x      = self.enc(self.proj(gps))             # (B, T, d_model)
        i_feat = F.relu(self.img_proj(imgs))           # (B, T, 128)
        return self.head(torch.cat([x, i_feat], dim=2))


class ImageGPSConcat(nn.Module):
    """The deliberately SIMPLE baseline: unidirectional LSTM (no backward
    pass) + a raw linear image projection (no extra nonlinearity), just
    concatenated and classified. Distinguishes it from GPSBiLSTM (which
    sees future context via bidirectionality and has a ReLU-activated image
    branch) — otherwise the two collapse to the same model, which is exactly
    what happened before this fix (they trained to identical weights)."""
    def __init__(self, n_gps, hidden=256, dropout=0.35):
        super().__init__()
        self.lstm = nn.LSTM(n_gps, hidden, 2, batch_first=True,
                            bidirectional=False, dropout=dropout)
        self.img_proj = nn.Linear(IMG_FEAT_DIM, 128)   # no ReLU — stays linear
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden + 128, 256), nn.ReLU(),
            nn.Dropout(dropout*0.5), nn.Linear(256, N_CLASSES))

    def forward(self, gps, imgs):
        h, _   = self.lstm(gps)                        # (B, T, hidden) — unidirectional
        i_feat = self.img_proj(imgs)                    # (B, T, 128) — plain linear, no ReLU
        return self.head(torch.cat([h, i_feat], dim=2))


class FullFusionTransformer(nn.Module):
    """
    Full fusion: Transformer on GPS + cross-attention to the image sequence.
    At every timestep, the GPS representation attends over ALL 40 images to
    build context, then that timestep is classified — most expressive model.
    """
    def __init__(self, n_gps, d_model=128, nhead=4, dropout=0.2):
        super().__init__()
        self.gps_proj = nn.Linear(n_gps, d_model)
        self.img_proj = nn.Linear(IMG_FEAT_DIM, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, 256,
                                               dropout=dropout, batch_first=True)
        self.gps_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cross   = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                             batch_first=True)
        self.norm    = nn.LayerNorm(d_model)
        self.head    = nn.Sequential(
            nn.Linear(d_model * 2, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, N_CLASSES))

    def forward(self, gps, imgs):
        g = self.gps_enc(self.gps_proj(gps))    # (B, T, d)
        v = self.img_proj(imgs)                  # (B, T, d)
        ctx, _ = self.cross(g, v, v)            # (B, T, d) — every timestep attends over all 40 images
        ctx = self.norm(ctx)
        return self.head(torch.cat([g, ctx], dim=2))   # (B, T, N_CLASSES) — no pooling


ARCH_REGISTRY = {
    "BiLSTM+Image":           lambda g: GPSBiLSTM(g),
    "Transformer+Image":      lambda g: GPSTransformer(g),
    "CrossAttn_Transformer":  lambda g: FullFusionTransformer(g),
    "Image+GPS_Concat":       lambda g: ImageGPSConcat(g),
}


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_one(name, model, tr_dl, va_dl, te_dl, args, class_w, va_allowed=None):
    print(f"\n{'─'*55}")
    print(f"  [{name}]  params={sum(p.numel() for p in model.parameters()):,}")
    print(f"{'─'*55}")

    model = model.to(device)
    try: model = torch.compile(model)
    except Exception: pass

    class_w_dev = class_w.to(device).float()
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                        eta_min=args.lr*0.01)
    sc_amp = _scaler()
    ckpt  = Path(f"outputs/checkpoints/multiarch/{name.replace(' ','_')}.pth")
    best_f1 = 0.0; stale = 0
    hist = {"tr": [], "va": [], "acc": [], "f1_macro": []}

    def masked_ce(out, lbl, msk):
        B, T, C = out.shape
        loss_per = F.cross_entropy(out.reshape(B*T, C), lbl.reshape(B*T),
                                   weight=class_w_dev, reduction="none")
        m = msk.reshape(B*T)
        return (loss_per * m).sum() / m.sum().clamp(min=1.0)

    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; tt = 0
        for gps, imgs, lbl, msk in tr_dl:
            gps, imgs = gps.to(device), imgs.to(device)
            lbl, msk  = lbl.to(device), msk.to(device)
            opt.zero_grad()
            with _cast():
                out  = model(gps, imgs)
                loss = masked_ce(out, lbl, msk)
            sc_amp.scale(loss).backward()
            sc_amp.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sc_amp.step(opt); sc_amp.update()
            n_valid = msk.sum().item()
            tl += loss.item() * n_valid; tt += n_valid
        sched.step()

        model.eval(); vl = 0; vt = 0; all_logits = []; all_lbl = []; all_msk = []
        with torch.no_grad():
            for gps, imgs, lbl, msk in va_dl:
                gps, imgs = gps.to(device), imgs.to(device)
                lblg, mskg = lbl.to(device), msk.to(device)
                with _cast(): out = model(gps, imgs)
                loss = masked_ce(out.float(), lblg, mskg)
                n_valid = mskg.sum().item()
                vl += loss.item() * n_valid; vt += n_valid
                all_logits.append(out.float().cpu().numpy())
                all_lbl.append(lbl.numpy()); all_msk.append(msk.numpy())

        logits = np.concatenate(all_logits, axis=0)
        lblv   = np.concatenate(all_lbl,    axis=0)
        mskv   = np.concatenate(all_msk,    axis=0).astype(bool)
        if va_allowed is not None:
            # va_allowed: (N, N_CLASSES) — broadcast over T since vehicle
            # type is constant across a whole sequence.
            logits = logits + (1 - va_allowed[:, None, :]) * -1e9
        pred = logits.argmax(axis=-1)
        y_true = lblv[mskv]; y_pred = pred[mskv]
        va_acc   = accuracy_score(y_true, y_pred)
        va_macro = f1_score(y_true, y_pred, average="macro",
                            labels=list(range(N_CLASSES)), zero_division=0)
        hist["tr"].append(tl/max(tt,1)); hist["va"].append(vl/max(vt,1))
        hist["acc"].append(va_acc); hist["f1_macro"].append(va_macro)
        print(f"  ep{ep:3d}/{args.epochs}  tr={tl/max(tt,1):.4f}  "
              f"va_acc={va_acc:.4f}  va_macro_f1={va_macro:.4f}")

        if va_macro > best_f1:
            best_f1 = va_macro; stale = 0
            torch.save(model.state_dict(), str(ckpt))
        else:
            stale += 1
            # Early stopping optional (off by default): small k-fold validation
            # folds make a stale-epoch counter fire on noise. Best-checkpoint
            # selection (above) always applies regardless.
            if args.patience > 0 and stale >= args.patience:
                print(f"  Early stop — best macro-F1={best_f1:.4f}"); break

    # ── Final logits from the best checkpoint (val + test) ────────────────────
    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True))
    model.eval()

    def _logits(dl):
        ls, lbs, ms = [], [], []
        with torch.no_grad():
            for gps, imgs, lbl, msk in dl:
                gps, imgs = gps.to(device), imgs.to(device)
                with _cast(): out = model(gps, imgs)
                ls.append(out.float().cpu().numpy())
                lbs.append(lbl.numpy()); ms.append(msk.numpy())
        return np.concatenate(ls, 0), np.concatenate(lbs, 0), np.concatenate(ms, 0)

    va_logits, va_lbl, va_msk = _logits(va_dl)
    te_logits, te_lbl, te_msk = _logits(te_dl)
    return va_logits, va_lbl, va_msk, te_logits, te_lbl, te_msk, hist


def evaluate_test(name, te_logits, te_lbl, te_msk, te_allowed, hist,
                  te_vtype=None, te_groups=None):
    """Apply the structural vehicle-type mask and report per-window metrics."""
    logits = te_logits + (1 - te_allowed[:, None, :]) * -1e9
    pred = logits.argmax(axis=-1)          # (N, T)
    valid = te_msk.astype(bool)

    y = te_lbl[valid]; p = pred[valid]
    acc      = accuracy_score(y, p)
    f1_macro = f1_score(y, p, average="macro",    labels=list(range(N_CLASSES)), zero_division=0)
    f1_w     = f1_score(y, p, average="weighted", labels=list(range(N_CLASSES)), zero_division=0)
    f1_pc    = f1_score(y, p, average=None,       labels=list(range(N_CLASSES)), zero_division=0)
    cm       = confusion_matrix(y, p, labels=list(range(N_CLASSES)))

    print(f"\n  TEST — {name}  (per-window accuracy, structural vehicle-type mask applied)")
    print(f"    Accuracy      : {acc*100:.2f}%")
    print(f"    F1 macro      : {f1_macro:.4f}")
    print(f"    F1 weighted   : {f1_w:.4f}")
    for cls, f in zip(ACT_NAMES, f1_pc):
        print(f"    {cls:<12}: F1={f:.4f}")

    result = {
        "accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_w,
        "per_class": {c: float(f) for c, f in zip(ACT_NAMES, f1_pc)},
        "confusion_matrix": cm.tolist(),
        "n_windows": int(valid.sum()),
        "history": hist,
    }

    # ── Error breakdown by vehicle type ────────────────────────────────────────
    if te_vtype is not None:
        vtype_b = np.broadcast_to(te_vtype[:, None], te_lbl.shape)[valid]
        for vt in np.unique(te_vtype):
            sel = vtype_b == vt
            if sel.sum() > 0:
                em = accuracy_score(y[sel], p[sel])
                print(f"    Accuracy [{vt:<10}]: {em*100:.2f}%  (n={int(sel.sum())})")
                result.setdefault("per_vtype", {})[str(vt)] = float(em)
        for c, cls in enumerate(ACT_NAMES):
            fp = int(((p == c) & (y != c)).sum())
            fn = int(((p != c) & (y == c)).sum())
            print(f"    {cls:<12}: FP={fp:<6} FN={fn}")

    if te_groups is not None:
        groups_b = np.broadcast_to(te_groups[:, None], te_lbl.shape)[valid]
        per_veh = {}
        for g in np.unique(groups_b):
            sel = groups_b == g
            per_veh[g] = accuracy_score(y[sel], p[sel])
        worst = sorted(per_veh.items(), key=lambda x: x[1])[:3]
        print("    Worst vehicles: " +
              ", ".join(f"{g}={em*100:.0f}%" for g, em in worst))

    Path("outputs/metrics/preds").mkdir(parents=True, exist_ok=True)
    np.savez(f"outputs/metrics/preds/{name.replace(' ', '_')}.npz",
             logits=te_logits, y=te_lbl, mask=te_msk,
             vtype=(te_vtype if te_vtype is not None else np.array([])),
             groups=(te_groups if te_groups is not None else np.array([])))

    plot_training_curve(name, hist)
    return result


def plot_training_curve(name, hist):
    plt.rcParams.update({"font.size": 18})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    epochs = range(1, len(hist["tr"]) + 1)

    axes[0].plot(epochs, hist["tr"], label="Train", linewidth=2)
    axes[0].plot(epochs, hist["va"], label="Val", linewidth=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-entropy Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, hist["f1_macro"], color="#10B981", linewidth=2, label="Val Macro-F1")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation Macro-F1 (per-window)")
    axes[1].set_title("Macro-F1 (checkpoint-selection metric)"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.suptitle(f"{name} — Training History", fontsize=18, fontweight="bold")
    plt.tight_layout()
    safe_name = name.replace(" ", "_")
    fig.savefig(f"outputs/plots/training_curve_{safe_name}.png", dpi=800, bbox_inches="tight")
    plt.close(fig)
    print(f"  → outputs/plots/training_curve_{safe_name}.png")
    plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"]})


def plot_comparison(all_results):
    plt.rcParams.update({"font.size": 18})
    names  = list(all_results.keys())
    accs   = [all_results[n]["accuracy"]*100 for n in names]
    f1s    = [all_results[n]["f1_macro"]     for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Architecture Comparison — Per-window Activity Recognition",
                 fontsize=18, fontweight="bold")

    colors = ["#6B7280","#3B82F6","#8B5CF6","#F59E0B","#EF4444","#10B981"]
    for ax, vals, ylabel, fmt in zip(
            axes, [accs, f1s],
            ["Per-window Accuracy (%)", "F1 Score (macro)"],
            [".2f", ".2f"]):
        bars = ax.barh(names, vals, color=colors[:len(names)])
        ax.set_xlabel(ylabel); ax.set_title(ylabel, fontsize=18)
        for bar, v in zip(bars, vals):
            ax.text(v + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{v:{fmt}}", va="center", fontsize=14)
        ax.set_xlim(0, max(vals)*1.15)
        ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    fig.savefig("outputs/plots/arch_comparison.png", dpi=800, bbox_inches="tight")
    plt.close(fig)
    print("  → outputs/plots/arch_comparison.png")
    plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"]})


def plot_per_class(all_results):
    plt.rcParams.update({"font.size": 18})
    fig, axes = plt.subplots(1, N_CLASSES, figsize=(20, 6))
    fig.suptitle("Per-class F1 by Architecture", fontsize=18, fontweight="bold")
    names  = list(all_results.keys())
    colors = ["#6B7280","#3B82F6","#8B5CF6","#F59E0B","#EF4444","#10B981"]
    for ax, cls in zip(axes, ACT_NAMES):
        vals = [all_results[n]["per_class"][cls] for n in names]
        bars = ax.barh(names, vals, color=colors[:len(names)])
        for bar, v in zip(bars, vals):
            ax.text(v + 0.01, bar.get_y() + bar.get_height()/2,
                    f"{v:.2f}", va="center", fontsize=13)
        ax.set_title(cls, fontsize=18); ax.set_xlim(0, 1.1)
        ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    fig.savefig("outputs/plots/arch_per_class_f1.png", dpi=800, bbox_inches="tight")
    plt.close(fig)
    print("  → outputs/plots/arch_per_class_f1.png")
    plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"]})


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    print("=" * 60)
    print("  STEP 8 — MULTI-ARCHITECTURE ACTIVITY RECOGNITION (per-window)")
    print("  GPS + Satellite Images, 4 architectures, 4 classes")
    print(f"  Device: {device}  |  AMP: {AMP}")
    print("=" * 60)

    for f in ["data/processed/activity_features.csv"]:
        if not Path(f).exists():
            print(f"ERROR: {f} missing. Run steps 1 and 1b first."); sys.exit(1)

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="harvest_intel",
                                   name="multiarch_activity", config=vars(args))
            print("  WandB ✓")
        except Exception as e:
            print(f"  WandB not available: {e}")

    # ── Load data ─────────────────────────────────────────────────────────────
    df = pd.read_csv("data/processed/activity_features.csv")
    print(f"\n  Windows: {len(df):,}")

    # ── Label strategy ─────────────────────────────────────────────────────────
    # Harvesting has no direct GT column (see mat_loader.py) — it is ALWAYS
    # heuristic (in-field + typical harvesting speed). Loading and Unloading
    # are both directly GT-derived (col0/col1 in the raw MAT data).
    mask = (
        ((df.activity_name == "Harvesting") &
             (df.is_combine == 1) & (df.infield_ratio > 0.8) &
             (df.speed_mean > 0.045) & (df.speed_mean < 5.0)) |
        ((df.activity_name == "Loading")   & (df.gt_ratio > 0)) |
        ((df.activity_name == "Unloading") & (df.gt_ratio > 0)) |
        ((df.activity_name == "Idle")      & (df.gt_ratio > 0.3))
    )
    df_use = df[mask].reset_index(drop=True)
    print(f"  Training windows: {len(df_use):,}")
    raw_label_indices = {0: 0, 1: 1, 2: 2, 3: 4}  # Harvesting=0, Loading=1, Unloading=2, Idle=4 (skip Transporting=3)
    for i, cls in enumerate(ACT_NAMES):
        n = (df_use.activity_label == raw_label_indices[i]).sum()
        print(f"    {cls:<12}: {n:,}")

    # ── GPS features ──────────────────────────────────────────────────────────
    for col in GPS_FEATURES:
        if col not in df_use.columns: df_use[col] = 0.0
        df_use[col] = df_use[col].fillna(df_use[col].median())

    sc  = StandardScaler()
    Xg  = sc.fit_transform(df_use[GPS_FEATURES].values.astype(np.float32))

    # ── Per-window single-class targets ────────────────────────────────────────
    # raw activity_label: 0=Harvesting, 1=Loading, 2=Unloading, 3=Transporting(no GT), 4=Idle
    # model class index:  0=Harvesting, 1=Loading, 2=Unloading, 3=Idle
    LABEL_MAP = {0: 0, 1: 1, 2: 2, 4: 3}   # skip 3 (Transporting)
    per_win_label = np.full(len(df_use), -1, dtype=np.int8)
    for i, lab in enumerate(df_use.activity_label.values):
        if lab in LABEL_MAP:
            per_win_label[i] = LABEL_MAP[lab]

    # ── Image features ────────────────────────────────────────────────────────
    img_feat_cache = Path("data/processed/img_features.npy")
    idx_cache      = Path("data/processed/img_features_idx.npy")

    if img_feat_cache.exists() and idx_cache.exists():
        print("\n  Loading cached image features...")
        all_img_feats = np.load(str(img_feat_cache))
        cached_idx    = np.load(str(idx_cache))
        idx_to_pos = {idx: pos for pos, idx in enumerate(cached_idx)}
        Xi = np.zeros((len(df_use), IMG_FEAT_DIM), dtype=np.float32)
        for i, orig_idx in enumerate(df_use.index):
            if orig_idx in idx_to_pos:
                Xi[i] = all_img_feats[idx_to_pos[orig_idx]]
    else:
        print("\n  Extracting image features (first time — ~5 min)...")
        Xi = extract_image_features(df_use)
        np.save(str(img_feat_cache), Xi)
        np.save(str(idx_cache), df_use.index.values)
        print(f"  Cached → {img_feat_cache}")

    # ── Build CONTEXT sequences with PER-WINDOW targets ────────────────────────
    print(f"\n  Building sequences (seq_len={args.seq_len}, per-window frame-level targets)...")
    gps_seqs, img_seqs, step_labs, step_masks = [], [], [], []

    group_cols = ["file_idx", "vehicle_id"] if "vehicle_id" in df_use.columns else ["file_idx"]
    group_ids   = []
    seq_vtype   = []   # "Combine" / "Grain Kart" / "Truck" per sequence

    def make_step_arrays(window_indices, sl, offset=0):
        lab = np.zeros(sl, np.int64)
        msk = np.zeros(sl, np.float32)
        wl  = per_win_label[window_indices]
        valid = wl >= 0
        lab[offset:offset + len(wl)][valid] = wl[valid]
        msk[offset:offset + len(wl)][valid] = 1.0
        return lab, msk

    for gkey, grp in df_use.groupby(group_cols):
        idxs  = grp.index.values[::args.row_stride]
        vtype = grp["vehicle_type"].iloc[0] if "vehicle_type" in grp.columns else (
                "Combine" if grp["is_combine"].iloc[0] == 1 else "Grain Kart")
        n  = len(idxs)
        sl = args.seq_len
        if n < sl:
            pad_g = np.zeros((sl, N_GPS),       np.float32)
            pad_i = np.zeros((sl, IMG_FEAT_DIM), np.float32)
            pad_g[-n:] = Xg[idxs]; pad_i[-n:] = Xi[idxs]
            lab, msk = make_step_arrays(idxs, sl, offset=sl - n)
            gps_seqs.append(pad_g); img_seqs.append(pad_i)
            step_labs.append(lab); step_masks.append(msk)
            group_ids.append(str(gkey)); seq_vtype.append(vtype)
        else:
            stride = max(1, round(sl * 0.15))
            for s in range(0, n - sl + 1, stride):
                wi = idxs[s:s+sl]
                lab, msk = make_step_arrays(wi, sl)
                gps_seqs.append(Xg[wi]); img_seqs.append(Xi[wi])
                step_labs.append(lab); step_masks.append(msk)
                group_ids.append(str(gkey)); seq_vtype.append(vtype)

    gps_seqs   = np.array(gps_seqs,   np.float32)
    img_seqs   = np.array(img_seqs,   np.float32)
    step_labs  = np.array(step_labs,  np.int64)
    step_masks = np.array(step_masks, np.float32)
    group_ids  = np.array(group_ids)
    seq_vtype  = np.array(seq_vtype)

    n_windows_total = int(step_masks.sum())
    print(f"  Sequences: {len(step_labs):,}  (context length {args.seq_len})")
    print(f"  Real (non-padded) windows across all sequences: {n_windows_total:,}")

    # ── Structural label mask (vehicle-type prior) ─────────────────────────────
    # Combines never Load (they never receive). Karts/Trucks never Harvest.
    # Trucks never Unload (end of the grain-transfer chain — verified: Truck's
    # col1 is always NaN in the raw MAT data). Applied at EVAL time only (as a
    # hard mask on logits); can only remove impossible predictions.
    ALLOWED = np.ones((len(step_labs), N_CLASSES), np.float32)
    ALLOWED[seq_vtype == "Combine", 1] = 0.0            # combines never Loading
    ALLOWED[seq_vtype != "Combine", 0] = 0.0            # karts/trucks never Harvesting
    ALLOWED[seq_vtype == "Truck",   2] = 0.0            # trucks never Unloading

    # Sanity check: GT must never violate this mask (only check real windows)
    flat_lab = step_labs[step_masks.astype(bool)]
    flat_allowed = np.repeat(ALLOWED[:, None, :], args.seq_len, axis=1)[step_masks.astype(bool)]
    viol = flat_allowed[np.arange(len(flat_lab)), flat_lab] == 0
    assert not viol.any(), f"GT violates vehicle-type mask! {viol.sum()} windows"
    print(f"  Vehicle-type mask verified against {len(flat_lab):,} real windows — no violations")

    idx  = np.arange(len(step_labs))
    # y_single used only for stratifying the split (majority class per sequence)
    y_single = np.array([
        np.bincount(step_labs[i][step_masks[i].astype(bool)],
                    minlength=N_CLASSES).argmax() if step_masks[i].sum() > 0 else 0
        for i in idx
    ])
    n_seq = lambda ii: len(np.unique(group_ids[ii]))
    archs_to_run = args.archs.split(",") if args.archs else list(ARCH_REGISTRY.keys())

    nw = min(4, os.cpu_count() or 2)
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw > 0 and AMP))

    def make_dl(idxs, shuffle, augment=False):
        ds = MultiArchDS(gps_seqs[idxs], img_seqs[idxs], step_labs[idxs], step_masks[idxs],
                         augment=augment and not args.no_aug)
        return DataLoader(ds, args.batch_size, shuffle=shuffle, **kw)

    def class_weight_for(idx_tr):
        lab_tr = step_labs[idx_tr][step_masks[idx_tr].astype(bool)]
        counts = np.bincount(lab_tr, minlength=N_CLASSES).astype(np.float64)
        w = counts.sum() / (N_CLASSES * np.clip(counts, 1, None))
        return torch.tensor(w, dtype=torch.float32).clamp(0.3, 10.0)

    from sklearn.model_selection import GroupShuffleSplit

    def carve_val_from_train(idx_pool, val_frac=0.176, seed=42):
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        tr_rel, va_rel = next(gss.split(idx_pool, y_single[idx_pool], group_ids[idx_pool]))
        return idx_pool[tr_rel], idx_pool[va_rel]

    fold_splits = []
    if args.kfold <= 1:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
        idx_tr, idx_tmp = next(gss1.split(idx, y_single, group_ids))
        idx_va, idx_te = carve_val_from_train(idx_tmp, val_frac=0.5, seed=42)
        assert not (set(group_ids[idx_tr]) & set(group_ids[idx_te])), "group leakage!"
        print(f"  GROUP split → Train={len(idx_tr):,} ({n_seq(idx_tr)} vehicles)  "
              f"Val={len(idx_va):,} ({n_seq(idx_va)})  "
              f"Test={len(idx_te):,} ({n_seq(idx_te)})")
        fold_splits.append(("single", idx_tr, idx_va, idx_te))
    else:
        try:
            from sklearn.model_selection import StratifiedGroupKFold
            skf = StratifiedGroupKFold(n_splits=args.kfold, shuffle=True, random_state=42)
            splitter = skf.split(idx, y_single, group_ids)
        except ImportError:
            from sklearn.model_selection import GroupKFold
            gkf = GroupKFold(n_splits=args.kfold)
            splitter = gkf.split(idx, y_single, group_ids)

        for k, (idx_trval, idx_te) in enumerate(splitter, 1):
            idx_tr, idx_va = carve_val_from_train(idx_trval, val_frac=0.176, seed=42)
            assert not (set(group_ids[idx_tr]) & set(group_ids[idx_te])), "group leakage!"
            assert not (set(group_ids[idx_va]) & set(group_ids[idx_te])), "group leakage!"
            print(f"  Fold {k}/{args.kfold} → Train={len(idx_tr):,} ({n_seq(idx_tr)} veh)  "
                  f"Val={len(idx_va):,} ({n_seq(idx_va)})  "
                  f"Test={len(idx_te):,} ({n_seq(idx_te)})")
            fold_splits.append((f"fold{k}", idx_tr, idx_va, idx_te))

    per_fold_results = {name: [] for name in archs_to_run}

    for fold_name, idx_tr, idx_va, idx_te in fold_splits:
        tr_dl = make_dl(idx_tr, True, augment=True)
        va_dl = make_dl(idx_va, False)
        te_dl = make_dl(idx_te, False)
        class_w = class_weight_for(idx_tr)
        if len(fold_splits) > 1:
            print(f"\n{'#'*60}\n  {fold_name.upper()}\n{'#'*60}")
            print(f"  Class weights: {dict(zip(ACT_NAMES, class_w.numpy().round(2)))}")

        for name in archs_to_run:
            if name not in ARCH_REGISTRY:
                print(f"  Unknown arch: {name} — skipping"); continue
            run_name = name if len(fold_splits) == 1 else f"{name}_{fold_name}"
            va_allowed = ALLOWED[idx_va]; te_allowed = ALLOWED[idx_te]

            # Seed ensemble: train N models, average their softmax probabilities.
            va_probs_l, te_probs_l, hists = [], [], []
            va_lbl = va_msk = te_lbl = te_msk = None
            for s in range(args.seeds):
                torch.manual_seed(1000 + s); np.random.seed(1000 + s)
                model = ARCH_REGISTRY[name](N_GPS)
                seed_name = run_name if args.seeds == 1 else f"{run_name}_s{s+1}"
                va_logits, va_lbl, va_msk, te_logits, te_lbl, te_msk, hist = train_one(
                    seed_name, model, tr_dl, va_dl, te_dl, args, class_w,
                    va_allowed=va_allowed)
                va_probs_l.append(F.softmax(torch.from_numpy(va_logits), dim=-1).numpy())
                te_probs_l.append(F.softmax(torch.from_numpy(te_logits), dim=-1).numpy())
                hists.append(hist)
            va_probs = np.mean(va_probs_l, axis=0)
            te_probs = np.mean(te_probs_l, axis=0)
            # Convert averaged probabilities back to logit-like scores (log)
            # so evaluate_test's additive -1e9 masking still works correctly.
            te_logits_ens = np.log(np.clip(te_probs, 1e-12, None))

            result = evaluate_test(run_name, te_logits_ens, te_lbl, te_msk, te_allowed,
                                   hists[0], te_vtype=seq_vtype[idx_te],
                                   te_groups=group_ids[idx_te])
            per_fold_results[name].append(result)
            if wandb_run:
                wandb_run.log({f"{run_name}/accuracy": result["accuracy"],
                               f"{run_name}/f1_macro": result["f1_macro"]})

    # ── Aggregate across folds (mean ± std) ───────────────────────────────────
    all_results = {}
    for name, results in per_fold_results.items():
        if not results:
            continue
        metrics = ["accuracy", "f1_macro", "f1_weighted"]
        agg = {}
        for m in metrics:
            vals = np.array([r[m] for r in results])
            agg[m]          = float(vals.mean())
            agg[m + "_std"] = float(vals.std())
        agg["per_class"] = {
            cls: float(np.mean([r["per_class"][cls] for r in results]))
            for cls in ACT_NAMES
        }
        agg["n_folds"] = len(results)
        agg["history"] = results[0]["history"]
        all_results[name] = agg

    n_folds = len(fold_splits)
    print(f"\n{'='*60}")
    print(f"  FINAL COMPARISON" + (f"  ({n_folds}-fold CV, mean ± std)" if n_folds > 1 else ""))
    print(f"{'='*60}")
    print(f"  {'Architecture':<28} {'Accuracy':>16}  {'F1-macro':>16}")
    print(f"  {'-'*64}")
    best_name = max(all_results, key=lambda n: all_results[n]["f1_macro"])
    for name, r in sorted(all_results.items(),
                          key=lambda x: x[1]["f1_macro"], reverse=True):
        star = " ←best" if name == best_name else ""
        if n_folds > 1:
            print(f"  {name:<28} {r['accuracy']*100:>7.2f}±{r['accuracy_std']*100:<6.2f}  "
                  f"{r['f1_macro']:>7.3f}±{r['f1_macro_std']:<6.3f}{star}")
        else:
            print(f"  {name:<28} {r['accuracy']*100:>15.2f}%  {r['f1_macro']:>16.3f}{star}")

    plot_comparison(all_results)
    plot_per_class(all_results)

    out_name = "multiarch_results.json" if n_folds == 1 else f"multiarch_results_{n_folds}fold.json"
    with open(f"outputs/metrics/{out_name}", "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "history"}
                   for k, v in all_results.items()}, f, indent=2)
    print(f"\n  Results → outputs/metrics/{out_name}")
    print(f"  Plots   → outputs/plots/arch_comparison.png")
    print(f"            outputs/plots/arch_per_class_f1.png")

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",    type=int,   default=60)
    p.add_argument("--batch_size",type=int,   default=256)
    p.add_argument("--seq_len",   type=int,   default=40,
                   help="Context length in windows (30s apart). 40*30s = 1200s "
                        "= 20 minutes of CONTEXT around each predicted window.")
    p.add_argument("--row_stride",type=int,   default=1,
                   help="Take every k-th 30s feature row. Leave at 1 to use "
                        "all available data.")
    p.add_argument("--kfold",     type=int,   default=1,
                   help="1 = single 70/15/15 group split (fast). "
                        ">1 = group K-fold CV: every vehicle takes a turn as "
                        "held-out test, final numbers are mean +/- std across folds.")
    p.add_argument("--lr",        type=float, default=5e-4)
    p.add_argument("--wd",        type=float, default=5e-4)
    p.add_argument("--patience",  type=int,   default=0,
                   help="Early-stopping patience in epochs; 0 disables early "
                        "stopping (default). Best-checkpoint selection always applies.")
    p.add_argument("--seeds",     type=int,   default=1,
                   help="Train N seeds per arch/fold and average their softmax "
                        "probabilities (ensemble).")
    p.add_argument("--no_aug",    action="store_true",
                   help="Disable train-time augmentation (feature jitter + "
                        "random time-span masking).")
    p.add_argument("--no_wandb",  action="store_true")
    p.add_argument("--archs",     type=str,   default="",
                   help="Comma-separated list of archs to run (default=all)")
    main(p.parse_args())
