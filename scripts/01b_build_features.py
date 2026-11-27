#!/usr/bin/env python3
"""
STEP 1b — Build windowed GPS features → data/processed/activity_features.csv

Extracts 32 kinematic + inter-vehicle features per 60-second GPS window.
Only windows with gt_ratio > 0 (at least one manually labelled point) are kept
for training, but ALL windows are saved so image generation has timestamps.

Usage:
  python scripts/01b_build_features.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from src.data.feature_engineering import build_window_features_parallel, FEATURE_COLS

def main():
    pkl = Path("data/processed/df_full.pkl")
    if not pkl.exists():
        print("ERROR: run step 1 first: python scripts/01_load_and_preprocess.py")
        sys.exit(1)

    print("Loading GPS data...")
    df = pd.read_pickle(str(pkl))
    print(f"  {len(df):,} GPS points  |  {df['file_idx'].nunique()} vehicles")

    label_dist = df['activity_name'].value_counts()
    print(f"\nRaw label distribution (includes heuristic Idle):")
    for name, cnt in label_dist.items():
        print(f"  {name:<14}: {cnt:>8,}  ({cnt/len(df)*100:.1f}%)")

    gt_only = df[df['gt_labeled'] == 1]
    print(f"\nGT-labeled only ({len(gt_only):,} pts = {len(gt_only)/len(df)*100:.1f}% of data):")
    for name, cnt in gt_only['activity_name'].value_counts().items():
        print(f"  {name:<14}: {cnt:>8,}  ({cnt/len(gt_only)*100:.1f}%)")

    print("\nBuilding windowed features (60s windows, 30s stride)...")
    df_feat = build_window_features_parallel(df, window_sec=60, stride_sec=30, n_workers=8)

    # Mark GT-quality windows
    df_feat['is_gt_window'] = (df_feat['gt_ratio'] > 0.3).astype(int)
    print(f"\nTotal windows    : {len(df_feat):,}")
    print(f"GT-quality windows (gt_ratio>0.3): {df_feat['is_gt_window'].sum():,}")

    act_dist = df_feat[df_feat['is_gt_window'] == 1]['activity_name'].value_counts()
    print(f"\nActivity label distribution (GT windows only):")
    for name, cnt in act_dist.items():
        print(f"  {name:<14}: {cnt:>6,}  ({cnt/act_dist.sum()*100:.1f}%)")

    out = Path("data/processed/activity_features.csv")
    df_feat.to_csv(str(out), index=False)
    print(f"\nSaved: {out}  shape={df_feat.shape}")
    print("Columns:", list(df_feat.columns[:10]), "...")

if __name__ == "__main__":
    main()
