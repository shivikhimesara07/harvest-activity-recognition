"""
Show per-vehicle-type label distribution + multi-label combos from df_full.pkl
"""
import pandas as pd
import numpy as np
from pathlib import Path
import pickle

df = pd.read_pickle("data/processed/df_full.pkl")

print("=" * 65)
print("LABEL DIRECTION (what 'Loading' means per vehicle type)")
print("=" * 65)
direction = {
    "Combine":    "Harvesting from field only. Never Loading (GT doesn't capture combine→kart transfer).",
    "Grain Kart": "Loading FROM Combine  (receives grain from combine alongside)",
    "Truck":      "Loading FROM Grain Kart (receives grain from kart at field edge)",
}
for vt, note in direction.items():
    print(f"  {vt:<12}: {note}")

print()
print("=" * 65)
print("LABEL COUNTS PER VEHICLE TYPE (GT-labeled rows only)")
print("=" * 65)
gt = df[df["gt_labeled"] == 1].copy()
for vt in ["Combine", "Grain Kart", "Truck"]:
    sub = gt[gt["vehicle_type"] == vt]
    counts = sub["activity_name"].value_counts()
    total = len(sub)
    print(f"\n  {vt}  (n={total:,} GT rows, {sub['vehicle_id'].nunique()} vehicles)")
    for act, cnt in counts.items():
        pct = 100 * cnt / total
        print(f"    {act:<14} {cnt:>7,}  ({pct:.1f}%)")

print()
print("=" * 65)
print("MULTI-LABEL COMBOS PER 20-MIN WINDOW  (from 08_train_multiarch.py logic)")
print("=" * 65)

# Replicate window multi-label logic from 08_train_multiarch.py
WINDOW_SEC = 20 * 60
STEP_SEC   = 5 * 60
CLASSES    = ["Harvesting", "Loading", "Idle"]
ACT_TO_IDX = {a: i for i, a in enumerate(CLASSES)}

gt_only = df[df["gt_labeled"] == 1].copy()
gt_only = gt_only[gt_only["activity_name"].isin(CLASSES)]
gt_only = gt_only.sort_values(["vehicle_id", "time_sec"])

combo_counts = {}  # vtype -> {frozenset(labels) -> count}

for vid, grp in gt_only.groupby("vehicle_id"):
    vtype = grp["vehicle_type"].iloc[0]
    times = grp["time_sec"].values
    acts  = grp["activity_name"].values
    t_min, t_max = times[0], times[-1]
    t = t_min
    while t + WINDOW_SEC <= t_max + STEP_SEC:
        mask = (times >= t) & (times < t + WINDOW_SEC)
        if mask.sum() >= 10:
            labels_in_window = frozenset(acts[mask])
            combo_counts.setdefault(vtype, {})
            combo_counts[vtype][labels_in_window] = \
                combo_counts[vtype].get(labels_in_window, 0) + 1
        t += STEP_SEC

for vt in ["Combine", "Grain Kart", "Truck"]:
    combos = combo_counts.get(vt, {})
    total  = sum(combos.values())
    print(f"\n  {vt}  ({total:,} windows total)")
    for combo, cnt in sorted(combos.items(), key=lambda x: -x[1]):
        label_str = " + ".join(sorted(combo))
        pct = 100 * cnt / total
        print(f"    {label_str:<30} {cnt:>6,}  ({pct:.1f}%)")

print()
print("=" * 65)
print("SUMMARY: which vehicle can have which label")
print("=" * 65)
print(f"  {'Vehicle':<12} {'Harvesting':>12} {'Loading':>10} {'Idle':>8}  Loading direction")
print(f"  {'-'*12} {'-'*12} {'-'*10} {'-'*8}  {'-'*30}")
rows = [
    ("Combine",    "YES", "NO",  "YES", "N/A (never loading)"),
    ("Grain Kart", "NO",  "YES", "YES", "FROM Combine"),
    ("Truck",      "NO",  "YES", "YES", "FROM Grain Kart"),
]
for vt, h, lo, i, d in rows:
    print(f"  {vt:<12} {h:>12} {lo:>10} {i:>8}  {d}")
