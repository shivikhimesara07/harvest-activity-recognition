#!/usr/bin/env python3
"""
STEP 4b — Multimodal Activity Recognition: BiLSTM + Image Cross-Attention.

Architecture:
  GPS sequence (T × 32 features)
    → Linear projection → hidden
    → Bidirectional LSTM
    → final hidden state  h_T  (B, hidden×2)
           │
           │  Cross-Attention  ← image sequence (T × 512 CNN embeddings)
           │
           │  Q = Linear(h_T)             ← "what am I looking for?"
           │  K = Linear(img_seq)         ← "what does each image contain?"
           │  V = Linear(img_seq)         ← "what should I attend to?"
           │
           │  attn = softmax(Q·Kᵀ / √d)  ← focus on most relevant timestep
           │  ctx  = attn · V             ← attended image context
           │
           └─ cat(h_T, ctx) → MLP → 4 activity classes

Why cross-attention instead of simple concatenation?
  The LSTM final state learns to ask a question ("is this vehicle unloading?")
  and the attention mechanism finds which image window in the 20-step sequence
  best answers it — e.g., it might focus on the one moment the combine was
  close to the grain kart, even if most of the sequence looks like idle.
  The attention weights are saved and can be visualised to understand
  which timestep the model found most informative.

Multi-head variant: --n_heads > 1 runs multiple parallel attention heads
  so the model can simultaneously attend for different cues
  (e.g., one head for "near other vehicle" and one for "field boundary").

Usage:
  python scripts/04b_activity_multimodal.py
  python scripts/04b_activity_multimodal.py --no_wandb
  python scripts/04b_activity_multimodal.py --n_heads 4 --epochs 100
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

from src.utils.gpu_utils import get_device, set_seeds, maybe_wrap_ddp
from src.data.feature_engineering import FEATURE_COLS
from src.training.trainer import _strip_prefixes, _unwrap

set_seeds(42)
device = get_device()
AMP = device.type == "cuda"

for d in ["outputs/plots", "outputs/metrics",
          "outputs/checkpoints/multimodal_bilstm", "logs"]:
    Path(d).mkdir(parents=True, exist_ok=True)

ACT_NAMES = {0: "Harvesting", 1: "Loading", 2: "Transporting", 3: "Idle"}
IMG_FEAT_DIM = 512   # ResNet18 backbone output dim

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)


# ═══════════════════════════════════════════════════════════════════════════════
# FOCAL LOSS
# ═══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight,
                             reduction="none", label_smoothing=0.05)
        return (((1 - torch.exp(-ce)) ** self.gamma) * ce).mean()


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class MultimodalDS(Dataset):
    """
    Each sample is a sequence of seq_len windows.
    Returns:
      gps_seq  : (seq_len, n_gps_feat)  — normalised kinematic features
      img_seq  : (seq_len, 512)         — CNN backbone embeddings
      label    : int                    — activity label of final window
    """
    def __init__(self, gps_seqs, img_seqs, labels):
        self.gps  = torch.from_numpy(gps_seqs).float()
        self.imgs = torch.from_numpy(img_seqs).float()
        self.labs = torch.from_numpy(labels).long()

    def __len__(self): return len(self.labs)

    def __getitem__(self, i):
        return self.gps[i], self.imgs[i], self.labs[i]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL — BiLSTM + Image Cross-Attention
# ═══════════════════════════════════════════════════════════════════════════════

class ImageCrossAttention(nn.Module):
    """
    Multi-head cross-attention.

    Query  : GPS LSTM final hidden state  (B, lstm_out_dim)
    Key/Val: CNN image sequence           (B, T, img_feat_dim)

    Steps:
      1. Project query into n_heads × d_head query vectors
      2. Project each image timestep into key and value vectors
      3. Compute scaled dot-product attention per head
      4. Concatenate heads → linear out → (B, d_out)

    With n_heads=1 this reduces to standard single-head cross-attention.
    With n_heads>1 each head can specialise on a different visual cue
    (e.g., proximity, field colour, trail shape).
    """
    def __init__(self, query_dim: int, img_dim: int,
                 d_head: int = 64, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head  = d_head
        self.scale   = d_head ** -0.5
        d_total      = n_heads * d_head

        self.q_proj  = nn.Linear(query_dim, d_total, bias=False)
        self.k_proj  = nn.Linear(img_dim,   d_total, bias=False)
        self.v_proj  = nn.Linear(img_dim,   d_total, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(d_total, d_total),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_total)

    @property
    def out_dim(self):
        return self.n_heads * self.d_head

    def forward(self, query, img_seq):
        """
        query   : (B, query_dim)   — LSTM final hidden state
        img_seq : (B, T, img_dim)  — CNN embeddings per timestep

        Returns:
          ctx          : (B, n_heads × d_head)  — attended image context
          attn_weights : (B, n_heads, T)         — interpretable attention map
        """
        B, T, _ = img_seq.shape
        H, D    = self.n_heads, self.d_head

        # Project → (B, H, 1, D)  for query, (B, H, T, D) for keys/values
        Q = self.q_proj(query).view(B, H, 1, D)
        K = self.k_proj(img_seq).view(B, T, H, D).permute(0, 2, 1, 3)   # (B,H,T,D)
        V = self.v_proj(img_seq).view(B, T, H, D).permute(0, 2, 1, 3)

        # Scaled dot-product attention
        attn_logits  = torch.matmul(Q, K.transpose(-1, -2)) * self.scale  # (B,H,1,T)
        attn_weights = torch.softmax(attn_logits, dim=-1)                  # (B,H,1,T)

        ctx = torch.matmul(attn_weights, V)          # (B, H, 1, D)
        ctx = ctx.squeeze(2).reshape(B, H * D)       # (B, H*D)
        ctx = self.norm(self.out_proj(ctx))

        return ctx, attn_weights.squeeze(2)          # weights: (B, H, T)


class MultimodalBiLSTM(nn.Module):
    """
    Bidirectional LSTM over GPS features, augmented with image cross-attention.

    Forward pass:
      1. GPS features (B, T, n_gps) → linear proj → BiLSTM → h_T (B, hidden×2)
      2. h_T as query → cross-attend over CNN image sequence (B, T, 512)
      3. Fuse: cat(h_T, img_ctx) → dropout → MLP → logits (B, n_class)

    The attention weights (returned during eval) reveal which image timestep
    mattered most for each prediction.
    """
    def __init__(self,
                 n_gps:    int,
                 n_class:  int = 4,
                 hidden:   int = 256,
                 layers:   int = 2,
                 dropout:  float = 0.35,
                 d_head:   int = 64,
                 n_heads:  int = 4):
        super().__init__()

        # ── GPS encoder ───────────────────────────────────────────────────────
        self.gps_proj = nn.Sequential(
            nn.Linear(n_gps, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(hidden, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        lstm_out_dim = hidden * 2   # bidirectional

        # ── Image cross-attention ─────────────────────────────────────────────
        self.img_attn = ImageCrossAttention(
            query_dim=lstm_out_dim,
            img_dim=IMG_FEAT_DIM,
            d_head=d_head,
            n_heads=n_heads,
            dropout=dropout * 0.5,
        )

        # ── Fusion + classification head ──────────────────────────────────────
        fused_dim = lstm_out_dim + self.img_attn.out_dim
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, n_class),
        )

    def forward(self, gps_seq, img_seq, return_attn=False):
        """
        gps_seq  : (B, T, n_gps)
        img_seq  : (B, T, 512)
        """
        # GPS → BiLSTM
        x        = self.gps_proj(gps_seq)        # (B, T, hidden)
        lstm_out, _ = self.lstm(x)               # (B, T, hidden×2)
        h_T      = lstm_out[:, -1, :]            # (B, hidden×2)

        # Image cross-attention
        img_ctx, attn_w = self.img_attn(h_T, img_seq)  # (B, d_total), (B, H, T)

        # Fuse & classify
        fused  = torch.cat([self.drop(h_T), img_ctx], dim=-1)
        logits = self.head(fused)

        if return_attn:
            return logits, attn_w
        return logits


# ═══════════════════════════════════════════════════════════════════════════════
# SEQUENCE BUILDING
# ═══════════════════════════════════════════════════════════════════════════════

def build_sequences(df_gps_feat, cnn_feats, cnn_meta, seq_len, n_gps_feat):
    """
    Align GPS feature windows with CNN image embeddings, then build
    sliding sequences of length seq_len for each vehicle.

    Alignment key: (file_idx, t_start_ms) — identical across both DataFrames.

    Returns:
      gps_seqs  : (N, seq_len, n_gps_feat)  float32
      img_seqs  : (N, seq_len, 512)          float32
      labels    : (N,)                        int64
      meta_rows : (N,)                        row indices into df_gps_feat
    """
    # Build a lookup: (file_idx, t_start_ms) → CNN feature row index
    cnn_lookup = {}
    for _, row in cnn_meta.iterrows():
        key = (int(row.file_idx), int(row.t_start_ms))
        cnn_lookup[key] = int(row.feat_row)

    gps_seqs, img_seqs, labels, meta_rows = [], [], [], []
    missing_img = 0

    for fid, grp in df_gps_feat.groupby("file_idx"):
        grp   = grp.sort_values("t_start_ms").reset_index(drop=True)
        idxs  = grp.index.values   # row indices into df_gps_feat (already reset)
        n     = len(idxs)

        if n < seq_len:
            # Pad shorter vehicles
            pad_gps = np.zeros((seq_len, n_gps_feat), np.float32)
            pad_img = np.zeros((seq_len, IMG_FEAT_DIM), np.float32)
            for j, xi in enumerate(idxs):
                row = grp.iloc[j]
                key = (int(row.file_idx), int(row.t_start_ms))
                fi  = cnn_lookup.get(key)
                if fi is not None:
                    pad_img[seq_len - n + j] = cnn_feats[fi]
                else:
                    missing_img += 1
            # GPS features filled below after normalisation

            # Store raw GPS for later normalisation
            gps_raw = grp[FEATURE_COLS].values.astype(np.float32)
            pad_gps[seq_len - n:] = gps_raw

            gps_seqs.append(pad_gps)
            img_seqs.append(pad_img)
            labels.append(int(grp.activity_label.iloc[-1]))
            meta_rows.append(idxs[-1])
        else:
            for i in range(n - seq_len + 1):
                win    = grp.iloc[i: i + seq_len]
                win_gps = win[FEATURE_COLS].values.astype(np.float32)

                win_img = np.zeros((seq_len, IMG_FEAT_DIM), np.float32)
                for j, (_, wrow) in enumerate(win.iterrows()):
                    key = (int(wrow.file_idx), int(wrow.t_start_ms))
                    fi  = cnn_lookup.get(key)
                    if fi is not None:
                        win_img[j] = cnn_feats[fi]
                    else:
                        missing_img += 1

                gps_seqs.append(win_gps)
                img_seqs.append(win_img)
                labels.append(int(win.activity_label.iloc[-1]))
                meta_rows.append(idxs[i + seq_len - 1])

    if missing_img:
        pct = missing_img / (len(gps_seqs) * seq_len) * 100
        print(f"  ⚠  {missing_img:,} image embeddings missing ({pct:.1f}% of slots) "
              f"→ zero-filled (window not in labels.csv)")

    return (np.array(gps_seqs,  np.float32),
            np.array(img_seqs,  np.float32),
            np.array(labels,    np.int64),
            np.array(meta_rows, np.int64))


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS & PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob):
    acc  = accuracy_score(y_true, y_pred)
    f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_m = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.0
    return dict(accuracy=acc, f1_weighted=f1_w, f1_macro=f1_m, roc_auc_macro=auc)


def plot_confusion(y_true, y_pred, out_path, title="Multimodal BiLSTM — Activity Confusion"):
    lnames = [ACT_NAMES[i] for i in range(4)]
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    cm_n   = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for ax, data, fmt, sub in zip(axes, [cm_n, cm], [".1%", "d"],
                                   ["Row % correct", "Raw counts"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=lnames, yticklabels=lnames,
                    ax=ax, linewidths=0.5, square=True, annot_kws={"size": 11})
        ax.set_xlabel("Predicted", fontsize=11); ax.set_ylabel("True", fontsize=11)
        ax.set_title(sub, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Confusion matrix → {out_path}")


def plot_training_history(hist, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Multimodal BiLSTM — Training History", fontweight="bold")
    eps = range(1, len(hist["tr_loss"]) + 1)
    for ax, (tk, vk), ylabel in zip(
            axes, [("tr_loss","va_loss"), ("tr_acc","va_acc")], ["Loss","Accuracy"]):
        ax.plot(eps, hist[tk], label="Train", lw=2, color="#3B82F6")
        ax.plot(eps, hist[vk], label="Val",   lw=2, color="#EF4444", ls="--")
        ax.set_title(ylabel); ax.legend(); ax.grid(True, alpha=0.3)
        ax.set_xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Training history → {out_path}")


def plot_attention_heatmap(attn_weights, labels, n_heads, seq_len, out_path, n_samples=6):
    """
    Visualise which image timestep (1..seq_len) the model attends to most
    for a sample of test sequences, broken out by attention head.

    attn_weights: (N, n_heads, seq_len) averaged over the test set grouped by class.
    """
    lnames   = [ACT_NAMES[i] for i in range(4)]
    per_class = {c: [] for c in range(4)}
    for w, lbl in zip(attn_weights, labels):
        per_class[int(lbl)].append(w)   # w: (n_heads, seq_len)

    fig, axes = plt.subplots(4, n_heads, figsize=(n_heads * 3.5, 4 * 2.5))
    fig.suptitle("Image Cross-Attention — Per-Class, Per-Head Heatmap\n"
                 "(brighter = timestep the model focused on most)",
                 fontsize=11, fontweight="bold")

    for cls_i in range(4):
        ws = per_class[cls_i]
        if not ws:
            for h in range(n_heads):
                axes[cls_i][h].axis("off")
            continue
        mean_w = np.mean(ws, axis=0)   # (n_heads, seq_len)
        for h in range(n_heads):
            ax = axes[cls_i][h]
            data = mean_w[h:h+1, :]    # (1, seq_len)
            sns.heatmap(data, ax=ax, cmap="YlOrRd", vmin=0,
                        xticklabels=range(1, seq_len+1),
                        yticklabels=[f"H{h+1}"],
                        cbar=(h == n_heads - 1),
                        linewidths=0.3, annot=True, fmt=".2f",
                        annot_kws={"size": 7})
            if h == 0:
                ax.set_ylabel(lnames[cls_i], fontsize=9, rotation=0,
                              labelpad=55, va="center")
            if cls_i == 0:
                ax.set_title(f"Head {h+1}", fontsize=9)
            ax.set_xlabel("Timestep" if cls_i == 3 else "")

    plt.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  Attention heatmap → {out_path}")


def plot_roc_multiclass(y_true, y_prob, out_path):
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc
    y_bin  = label_binarize(y_true, classes=[0, 1, 2, 3])
    colors = ["#F59E0B", "#EF4444", "#3B82F6", "#6B7280"]
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, (name, col) in enumerate(zip(ACT_NAMES.values(), colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.5, color=col, label=f"{name} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC — Multimodal BiLSTM (One-vs-Rest)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  ROC curves → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    print("=" * 65)
    print("  STEP 4b — MULTIMODAL BiLSTM + IMAGE CROSS-ATTENTION")
    print("  GPS features (32) + CNN image embeddings (512)")
    print(f"  Attention: {args.n_heads} head(s) × {args.d_head}-dim  |  seq_len={args.seq_len}")
    print("=" * 65)

    # ── Check prerequisites ───────────────────────────────────────────────────
    required = ["data/processed/df_full.pkl",
                "data/processed/activity_features.csv",
                "data/processed/cnn_features.npy",
                "data/processed/cnn_features_meta.csv"]
    for f in required:
        if not Path(f).exists():
            print(f"ERROR: {f} missing.")
            if "cnn_features" in f:
                print("  Run: python scripts/02b_extract_cnn_features.py")
            else:
                print("  Run steps 1, 2, 3b, 2b first.")
            sys.exit(1)

    # ── WandB ─────────────────────────────────────────────────────────────────
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="harvest_intel",
                                   name=f"multimodal_bilstm_h{args.n_heads}_ep{args.epochs}",
                                   config=vars(args))
            print("  WandB logging enabled ✓")
        except Exception as e:
            print(f"  WandB not available ({e})")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n  Loading GPS features…")
    df_feat   = pd.read_csv("data/processed/activity_features.csv")
    print(f"  Loading CNN features…  ", end="", flush=True)
    cnn_feats = np.load("data/processed/cnn_features.npy")         # (N_img, 512)
    cnn_meta  = pd.read_csv("data/processed/cnn_features_meta.csv")
    print(f"shape={cnn_feats.shape}")

    # ── Fill missing GPS feature columns ─────────────────────────────────────
    for col in FEATURE_COLS:
        if col not in df_feat.columns:
            df_feat[col] = 0.0
        df_feat[col] = df_feat[col].fillna(df_feat[col].median())

    # ── Normalise GPS features ────────────────────────────────────────────────
    sc = StandardScaler()
    df_feat[FEATURE_COLS] = sc.fit_transform(
        df_feat[FEATURE_COLS].values.astype(np.float32))

    # ── Build multimodal sequences ─────────────────────────────────────────────
    print(f"\n  Building sequences (seq_len={args.seq_len})…")
    df_feat = df_feat.sort_values(["file_idx", "t_start_ms"]).reset_index(drop=True)

    gps_seqs, img_seqs, labs, meta_rows = build_sequences(
        df_feat, cnn_feats, cnn_meta, args.seq_len, len(FEATURE_COLS))

    print(f"  Sequences built: {len(labs):,}")
    print(f"  GPS shape: {gps_seqs.shape}  |  Image shape: {img_seqs.shape}")
    uniq, cnts = np.unique(labs, return_counts=True)
    print(f"  Class dist: {dict(zip([ACT_NAMES[u] for u in uniq], cnts.tolist()))}")

    # ── L2-normalise CNN embeddings (stabilises attention dot-products) ───────
    norms = np.linalg.norm(img_seqs, axis=-1, keepdims=True)
    img_seqs = img_seqs / np.clip(norms, 1e-6, None)

    # ── 70 / 15 / 15 stratified split ────────────────────────────────────────
    idx = np.arange(len(labs))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, stratify=labs, random_state=42)
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50,
                                        stratify=labs[idx_tmp], random_state=42)
    print(f"\n  Train={len(idx_tr):,}  Val={len(idx_va):,}  Test={len(idx_te):,}")

    nw = min(4, os.cpu_count() or 2) if AMP else 0
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw > 0 and AMP))

    tr_dl = DataLoader(MultimodalDS(gps_seqs[idx_tr], img_seqs[idx_tr], labs[idx_tr]),
                       args.batch_size, shuffle=True,  **kw)
    va_dl = DataLoader(MultimodalDS(gps_seqs[idx_va], img_seqs[idx_va], labs[idx_va]),
                       args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(MultimodalDS(gps_seqs[idx_te], img_seqs[idx_te], labs[idx_te]),
                       args.batch_size, shuffle=False, **kw)

    # ── Class weights (sqrt — avoids over-predicting rare classes) ────────────
    cw_raw  = compute_class_weight("balanced", classes=np.arange(4), y=labs[idx_tr])
    cw_sqrt = np.sqrt(cw_raw)
    cw_t    = torch.tensor(cw_sqrt, dtype=torch.float32).to(device)
    print(f"  Class weights (√balanced): {cw_sqrt.round(3)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MultimodalBiLSTM(
        n_gps   = len(FEATURE_COLS),
        n_class = 4,
        hidden  = args.hidden,
        layers  = args.layers,
        dropout = args.dropout,
        d_head  = args.d_head,
        n_heads = args.n_heads,
    )
    model = maybe_wrap_ddp(model, device)
    try: model = torch.compile(model); print("  torch.compile() ON")
    except Exception: pass
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = FocalLoss(gamma=2.0, weight=cw_t)
    opt    = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(
                 opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = _scaler()

    ckpt_path = Path("outputs/checkpoints/multimodal_bilstm/best_model.pth")
    best = 0.0; stale = 0; best_ep = 0
    hist = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": []}

    print(f"\n  Training for up to {args.epochs} epochs (patience={args.patience})")
    print(f"  Checkpoint → {ckpt_path}\n")

    for ep in range(1, args.epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        tl = tc = tt = 0
        for gps_b, img_b, yb in tr_dl:
            gps_b, img_b, yb = gps_b.to(device), img_b.to(device), yb.to(device)
            opt.zero_grad()
            with _cast():
                out  = model(gps_b, img_b)
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(yb)
            tc += (out.argmax(1) == yb).sum().item()
            tt += len(yb)
        sched.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        vl = vc = vt = 0
        with torch.no_grad():
            for gps_b, img_b, yb in va_dl:
                gps_b, img_b, yb = gps_b.to(device), img_b.to(device), yb.to(device)
                with _cast():
                    out  = model(gps_b, img_b)
                    loss = criterion(out, yb)
                vl += loss.item() * len(yb)
                vc += (out.argmax(1) == yb).sum().item()
                vt += len(yb)

        ta = tc / tt; va = vc / vt
        hist["tr_loss"].append(tl / tt); hist["tr_acc"].append(ta)
        hist["va_loss"].append(vl / vt); hist["va_acc"].append(va)
        print(f"  ep{ep:3d}/{args.epochs}  tr={ta:.4f}  val={va:.4f}")

        if wandb_run:
            wandb_run.log({"epoch": ep, "train_acc": ta, "val_acc": va,
                           "train_loss": tl/tt, "val_loss": vl/vt})

        if va > best:
            best = va; best_ep = ep; stale = 0
            torch.save({"model_state_dict": model.state_dict(),
                        "history": hist,
                        "scaler": sc,
                        "feat_cols": FEATURE_COLS,
                        "n_heads": args.n_heads,
                        "d_head": args.d_head},
                       str(ckpt_path))
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  [Early stop] best ep{best_ep} val={best:.4f}"); break

    # ── Load best & evaluate ──────────────────────────────────────────────────
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    _unwrap(model).load_state_dict(_strip_prefixes(ckpt["model_state_dict"]))
    model.eval()

    all_p, all_y, all_prob = [], [], []
    all_attn = []   # collect attention weights for visualisation

    with torch.no_grad():
        for gps_b, img_b, yb in te_dl:
            gps_b, img_b = gps_b.to(device), img_b.to(device)
            with _cast():
                logits, attn_w = model(gps_b, img_b, return_attn=True)
            prob = F.softmax(logits, dim=1).cpu().numpy()
            all_prob.extend(prob)
            all_p.extend(logits.argmax(1).cpu().numpy())
            all_y.extend(yb.numpy())
            all_attn.extend(attn_w.cpu().numpy())   # (B, n_heads, T) per batch

    Y    = np.array(all_y);    P    = np.array(all_p)
    PROB = np.array(all_prob); ATTN = np.array(all_attn)

    metrics = compute_metrics(Y, P, PROB)
    lnames  = [ACT_NAMES[i] for i in range(4)]

    print(f"\n{'='*58}")
    print(f"  TEST RESULTS — MULTIMODAL BiLSTM + IMAGE CROSS-ATTENTION")
    print(f"{'='*58}")
    print(f"  Accuracy          : {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted)     : {metrics['f1_weighted']:.4f}")
    print(f"  F1 (macro)        : {metrics['f1_macro']:.4f}")
    print(f"  ROC-AUC (macro)   : {metrics['roc_auc_macro']:.4f}")
    print(f"{'='*58}")
    print(f"\n{classification_report(Y, P, target_names=lnames, labels=[0,1,2,3], zero_division=0)}")

    if wandb_run:
        wandb_run.log({f"test_{k}": v for k, v in metrics.items()})

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_confusion(Y, P, "outputs/plots/multimodal_confusion_matrix.png")
    plot_training_history(hist, "outputs/plots/multimodal_training_history.png")
    plot_roc_multiclass(Y, PROB, "outputs/plots/multimodal_roc_curves.png")

    # Attention heatmap — average per true class
    plot_attention_heatmap(ATTN, Y, args.n_heads, args.seq_len,
                           "outputs/plots/multimodal_attention_heatmap.png")

    # ── Save metrics ──────────────────────────────────────────────────────────
    with open("outputs/metrics/multimodal_results.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save per-test-sample attention weights for offline analysis
    np.save("outputs/metrics/test_attention_weights.npy", ATTN)
    print(f"\n  Metrics          → outputs/metrics/multimodal_results.json")
    print(f"  Attention weights→ outputs/metrics/test_attention_weights.npy")
    print(f"  Plots            → outputs/plots/multimodal_*.png")
    print(f"  Model checkpoint → {ckpt_path}")

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Multimodal BiLSTM + image cross-attention")
    p.add_argument("--epochs",     type=int,   default=80)
    p.add_argument("--batch_size", type=int,   default=256)
    p.add_argument("--hidden",     type=int,   default=256,
                   help="BiLSTM hidden size (output = hidden×2)")
    p.add_argument("--layers",     type=int,   default=2)
    p.add_argument("--dropout",    type=float, default=0.35)
    p.add_argument("--lr",         type=float, default=5e-4)
    p.add_argument("--wd",         type=float, default=5e-4)
    p.add_argument("--patience",   type=int,   default=15)
    p.add_argument("--seq_len",    type=int,   default=20,
                   help="Number of GPS windows per sequence (= attention context length)")
    p.add_argument("--n_heads",    type=int,   default=4,
                   help="Number of attention heads (1=single-head, 4=multi-head)")
    p.add_argument("--d_head",     type=int,   default=64,
                   help="Dimension per attention head")
    p.add_argument("--no_wandb",   action="store_true")
    main(p.parse_args())
