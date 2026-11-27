#!/usr/bin/env python3
"""
Re-extract image features with a CLEAN, ImageNet-pretrained ResNet-18.

WHY THIS EXISTS
  data/processed/img_features.npy was produced by 02b_extract_cnn_features.py,
  which defaults to outputs/checkpoints/dual_head_cnn/best_model.pth -- a
  DualHeadResNet carrying an in-field head AND a 4-class ACTIVITY head, trained
  on these same images (dual_cnn_results.json: activity_accuracy 0.942).

  03b trains that CNN on ONE fixed 70/15/15 vehicle split, while the downstream
  models run 5-fold CV. So the vehicles in a downstream test fold were mostly in
  the CNN's TRAINING set, and their embeddings were produced by a network that
  had already seen those vehicles' activity labels. Any "imagery helps" result
  computed on those features is inflated by label leakage of unknown size.

  This script produces embeddings from a backbone that has never seen this
  dataset, so the imagery gain it yields is attributable to image content.

  Run BOTH and report the pair: the gap between them is a direct estimate of
  how much the leak was worth, which is worth reporting in its own right.

Output ordering matches data/images/labels.csv row-for-row, same as the original
img_features.npy, so downstream joins on (file_idx, t_start_ms) are unchanged.

Usage:
  python scripts/17_extract_imagenet_features.py
  python scripts/17_extract_imagenet_features.py --batch_size 256
Output:
  data/processed/img_features_imagenet.npy   (N, 512) float32
"""
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision
from torchvision import transforms

from src.utils.gpu_utils import get_device, set_seeds

IMG_DIR = Path("data/images")
OUT = Path("data/processed/img_features_imagenet.npy")


class ImgDS(Dataset):
    def __init__(self, files):
        self.files = files
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = IMG_DIR / self.files[i]
        try:
            return self.tf(Image.open(p).convert("RGB")), i
        except Exception:
            return torch.zeros(3, 224, 224), i


def main(args):
    set_seeds(42)
    device = get_device()

    man = pd.read_csv(IMG_DIR / "labels.csv")
    print("=" * 70)
    print("  CLEAN IMAGE FEATURES — ImageNet ResNet-18 (never trained on this data)")
    print("=" * 70)
    print(f"  device : {device}")
    print(f"  images : {len(man):,}  (order matches labels.csv)")

    missing = [f for f in man.filename.values[:200] if not (IMG_DIR / f).exists()]
    if missing:
        print(f"  WARNING: {len(missing)}/200 sampled files missing — check {IMG_DIR}")

    net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Identity()          # 512-d penultimate features
    net = net.to(device).eval()

    dl = DataLoader(ImgDS(man.filename.values), batch_size=args.batch_size,
                    shuffle=False, num_workers=args.workers, pin_memory=True)

    feats = np.zeros((len(man), 512), dtype=np.float32)
    done = 0
    with torch.no_grad():
        for x, idx in dl:
            feats[idx.numpy()] = net(x.to(device, non_blocking=True)).cpu().numpy()
            done += len(idx)
            if done % (args.batch_size * 20) < args.batch_size:
                print(f"    {done:,}/{len(man):,}")

    np.save(OUT, feats)
    print(f"\n  saved → {OUT}   shape {feats.shape}")
    print("  Use it with:  --image_feats data/processed/img_features_imagenet.npy")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args())
