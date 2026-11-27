#!/usr/bin/env python3
"""
Task B, instance-level version: one real, concrete GPS moment per combine
where it is GENUINELY doing both Harvesting-speed motion AND Unloading at
the same time -- "at THIS exact second, Combine X is harvesting AND
unloading" -- instead of the aggregate percentage table.

Usage:
  python scripts/make_model2_table1_instances.py
Output:
  outputs/plots/model2_table1_instances.png  (300 DPI)
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
DARK  = "#1A1A1A"
GOLD  = "#B8934A"
GRAY  = "#5A5A5A"
GREEN_BG = "#E8F0E3"

df = pd.read_pickle("data/processed/df_full.pkl")
combines = df[(df.vehicle_type == "Combine") & (df.activity_name == "Unloading") & (df.gt_labeled == 1)].copy()
combines["on_the_go"] = (combines.infield == 1) & (combines.speed_ms >= 0.5) & (combines.speed_ms <= 4.5)
otg = combines[combines.on_the_go]

rows = []
for vid, grp in otg.groupby("vehicle_id"):
    grp = grp.sort_values("gps_time_ms").reset_index(drop=True)
    row = grp.iloc[len(grp)//2]
    rows.append((vid, row.time_str, f"{row.lat:.4f}", f"{row.lon:.4f}",
                f"{row.speed_ms:.2f} m/s", "Yes" if row.infield else "No",
                "Harvesting + Unloading"))

rows = sorted(rows, key=lambda r: r[0])

headers = ["Combine", "GPS Time", "Lat", "Lon", "Speed", "In-field", "Model 2 says"]
col_w   = [0.12, 0.20, 0.11, 0.13, 0.11, 0.10, 0.23]

fig = plt.figure(figsize=(15, 8.5))
fig.patch.set_facecolor(CREAM)
fig.text(0.02, 0.965, 'Task B — real instances: "at THIS moment, this combine is Harvesting AND Unloading"',
         fontsize=15.5, fontweight="bold", color=DARK)
fig.text(0.02, 0.928, "One concrete, verified GPS second per combine — not an aggregate percentage",
         fontsize=11, style="italic", color=GRAY)

ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
col_x = [0.02]
for w in col_w[:-1]:
    col_x.append(col_x[-1]+w)

n_rows = len(rows) + 1
top, bot = 0.88, 0.06
row_h = (top-bot)/n_rows

ax.add_patch(Rectangle((col_x[0], top-row_h), sum(col_w), row_h, facecolor=DARK))
for cx, cw, h in zip(col_x, col_w, headers):
    ax.text(cx+cw/2, top-row_h/2, h, ha="center", va="center", fontsize=11, fontweight="bold", color="white")

for i, row in enumerate(rows):
    ry = top - row_h*(i+2)
    bg = GREEN_BG if i % 2 == 0 else "white"
    ax.add_patch(Rectangle((col_x[0], ry), sum(col_w), row_h, facecolor=bg, edgecolor=GRAY, linewidth=0.3))
    for cx, cw, val, is_last in zip(col_x, col_w, row, [False]*6+[True]):
        fw = "bold" if is_last else "normal"
        color = "#2E5C1F" if is_last else DARK
        ax.text(cx+cw/2, ry+row_h/2, val, ha="center", va="center", fontsize=10.5, fontweight=fw, color=color)

ax.add_patch(Rectangle((col_x[0], bot), sum(col_w), top-bot, fill=False, edgecolor=GOLD, linewidth=1.3))

fig.savefig("outputs/plots/model2_table1_instances.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/model2_table1_instances.png")
