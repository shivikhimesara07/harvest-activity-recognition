#!/usr/bin/env python3
"""
STEP 2b — Extract CNN backbone features for every image window.

Uses the trained Dual-Head ResNet18 (step 3b) to extract 512-dim
embeddings for each GPS window image.

These embeddings become the image-attention inputs to the
Multimodal BiLSTM (step 4b):
  - At each of the 20 timesteps in a sequence, the BiLSTM's GPS hidden
    state cross-attends over the CNN embeddings of those 20 images.

Falls back to the single-head checkpoint (step 3) if step 3b hasn't
been run yet.

Usage:
  python scripts/02b_extract_cnn_features.py
  python scripts/02b_extract_cnn_features.py --checkpoint outputs/checkpoints/dual_head_cnn/best_model.pth
  python scripts/02b_extract_cnn_features.py --batch_size 128

Output:
  data/processed/cnn_features.npy       — float32 array (N, 512)
  data/processed/cnn_features_meta.csv  — file_idx, t_start_ms, t_end_ms, … per row
"""
import sys, os, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

from src.utils.gpu_utils import get_device, set_seeds
from src.training.trainer import _strip_prefixes, _unwrap

set_seeds(42)
device = get_device()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL (mirrors 03b so we can load its checkpoint without importing the script)
# ═══════════════════════════════════════════════════════════════════════════════

class DualHeadResNet(nn.Module):
    def __init__(self, dropout: float = 0.4):
        super().__init__()
        base           = models.resnet18(weights=None)
        self.backbone  = nn.Sequential(*list(base.children())[:-1])
        def _head(n): return nn.Sequential(
            nn.Dropout(dropout), nn.Linear(512, 256), nn.ReLU(),
            nn.Dropout(dropout / 2), nn.Linear(256, n))
        self.infield_head  = _head(2)
        self.activity_head = _head(4)

    def extract_features(self, x):
        return self.backbone(x).flatten(1)   # (B, 512)


class _SingleHeadAdapter(nn.Module):
    """Wraps original InFieldResNet checkpoint so we can reuse the backbone."""
    def __init__(self):
        super().__init__()
        base          = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        # mirror the original head so the state_dict keys match
        self.model    = nn.Sequential(
            *list(base.children())[:-1],
            nn.Flatten(),
            nn.Dropout(0.4), nn.Linear(512, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 2))

    def extract_features(self, x):
        return self.backbone(x).flatten(1)   # (B, 512)


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class _ImgDS(Dataset):
    def __init__(self, df, img_dir, tf):
        self.df      = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.tf      = tf

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        try:
            img = Image.open(str(self.img_dir / self.df.iloc[i].filename)).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), 0)
        return self.tf(img), i   # return row-index for correct placement


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    print("=" * 60)
    print("  STEP 2b — EXTRACT CNN BACKBONE FEATURES")
    print("  Dual-Head ResNet18 backbone → 512-dim per image window")
    print("=" * 60)

    # ── Pick checkpoint ───────────────────────────────────────────────────────
    ckpt_path      = Path(args.checkpoint)
    use_dual_head  = True

    if not ckpt_path.exists():
        alt = Path("outputs/checkpoints/infield_resnet/best_model.pth")
        if alt.exists():
            print(f"  Dual-head checkpoint not found → falling back to: {alt}")
            ckpt_path     = alt
            use_dual_head = False
        else:
            print(f"ERROR: No checkpoint at {ckpt_path}")
            print("  Run step 3b first:  python scripts/03b_train_dual_head_cnn.py")
            sys.exit(1)

    # ── Load labels ───────────────────────────────────────────────────────────
    img_dir = Path(args.img_dir)
    if not (img_dir / "labels.csv").exists():
        print(f"ERROR: {img_dir}/labels.csv not found. Run step 2 first.")
        sys.exit(1)

    df = pd.read_csv(str(img_dir / "labels.csv"))
    df = df[df.filename.apply(lambda f: (img_dir / f).exists())].reset_index(drop=True)
    print(f"  Images: {len(df):,}")

    # ── Build model ───────────────────────────────────────────────────────────
    if use_dual_head:
        model = DualHeadResNet()
        ckpt  = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        _unwrap(model).load_state_dict(_strip_prefixes(ckpt["model_state_dict"]), strict=True)
        print(f"  Dual-head checkpoint loaded ✓  ({ckpt_path})")
    else:
        # Single-head fallback: load backbone weights only
        model = _SingleHeadAdapter()
        ckpt  = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        sd    = _strip_prefixes(ckpt["model_state_dict"])
        # keys are like "model.layer1.0.conv1.weight" → map to backbone
        bb_keys = set(model.backbone.state_dict().keys())
        remapped = {}
        for k, v in sd.items():
            # original InFieldResNet wraps everything as self.model.*
            bare = k.replace("model.", "")
            if bare in bb_keys:
                remapped[bare] = v
        missing = model.backbone.load_state_dict(remapped, strict=False)
        print(f"  Single-head backbone loaded ✓  (missing={len(missing.missing_keys)} keys)")

    model = model.to(device)
    model.eval()

    # ── DataLoader ────────────────────────────────────────────────────────────
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    nw = min(4, os.cpu_count() or 2)
    dl = DataLoader(_ImgDS(df, img_dir, tf),
                    batch_size=args.batch_size, shuffle=False,
                    num_workers=nw, pin_memory=(device.type == "cuda"))

    # ── Extract ───────────────────────────────────────────────────────────────
    print(f"\n  Extracting 512-dim embeddings for {len(df):,} images…")
    all_feats = np.zeros((len(df), 512), dtype=np.float32)
    done = 0

    with torch.no_grad():
        for imgs, row_idxs in dl:
            feats = model.extract_features(imgs.to(device))   # (B, 512)
            all_feats[row_idxs.numpy()] = feats.cpu().float().numpy()
            done += len(imgs)
            if done % 2000 == 0 or done == len(df):
                print(f"    {done:>6}/{len(df)}  ({done/len(df)*100:.1f}%)")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    feat_path = out_dir / "cnn_features.npy"
    np.save(str(feat_path), all_feats)
    print(f"\n  ✓ Features → {feat_path}  shape={all_feats.shape}  "
          f"dtype={all_feats.dtype}")

    # Metadata: one row per image, with the row index into cnn_features.npy
    meta_cols = ["file_idx", "t_start_ms", "t_end_ms",
                 "vehicle_type", "activity_label", "activity_name",
                 "infield", "filename"]
    meta_df = df[[c for c in meta_cols if c in df.columns]].copy()
    meta_df["feat_row"] = np.arange(len(meta_df))
    meta_path = out_dir / "cnn_features_meta.csv"
    meta_df.to_csv(str(meta_path), index=False)
    print(f"  ✓ Metadata → {meta_path}  ({len(meta_df):,} rows)")

    # Quick sanity check
    sample = all_feats[0]
    print(f"\n  Sanity check — row 0:")
    print(f"    mean={sample.mean():.4f}  std={sample.std():.4f}  "
          f"min={sample.min():.4f}  max={sample.max():.4f}")

    print(f"\n  ➜  Next: python scripts/04b_activity_multimodal.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Extract CNN backbone embeddings")
    p.add_argument("--checkpoint", default="outputs/checkpoints/dual_head_cnn/best_model.pth")
    p.add_argument("--img_dir",    default="data/images")
    p.add_argument("--batch_size", type=int, default=128)
    main(p.parse_args())
