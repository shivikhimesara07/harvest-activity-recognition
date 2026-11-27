#!/usr/bin/env python3
"""
Real, specific test-set instances for Task B: at this exact GPS window, was
this combine ACTUALLY doing Harvesting+Unloading simultaneously (ground
truth), and what did the trained model predict? Includes real correct
examples from both classes AND the model's actual errors (all 4 of them),
not just aggregate metrics.

Each row is one 60-second window; date/time/lat/lon are shown as real
start->end ranges pulled from the raw GPS points inside that window (same
format as the Task A events table), not a single instant.

Requires:
  outputs/metrics/task_b_test_predictions.csv (from
  `python scripts/10_train_simultaneous_detector.py --task dual`)
  data/processed/df_full.pkl (raw GPS, for the real lat/lon/time ranges)

Usage:
  python scripts/make_task_b_instances_table.py
Output:
  outputs/plots/task_b_instances_table.png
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
GREEN_BG = "#E1EEDA"
RED_BG   = "#F4DCD8"

pred = pd.read_csv("outputs/metrics/task_b_test_predictions.csv")
raw  = pd.read_pickle("data/processed/df_full.pkl")

otg = pred[(pred.gt_on_the_go==1) & (pred.correct)].sample(4, random_state=1)
stop = pred[(pred.gt_on_the_go==0) & (pred.correct)].sample(3, random_state=1)
errors = pred[~pred.correct]

def fmt_gt(v): return "Harvesting + Unloading" if v==1 else "Unloading only (stopped)"
def fmt_pred(row):
    label = "Harvesting + Unloading" if row.pred_on_the_go==1 else "Unloading only (stopped)"
    return f"{label}  (p={row.pred_prob:.3f})"

def window_range(row):
    t0 = int(row.t_start_ms); t1 = t0 + 60000
    sub = raw[(raw.vehicle_id==row.vehicle_id) & (raw.gps_time_ms>=t0) & (raw.gps_time_ms<=t1)].sort_values("gps_time_ms")
    if len(sub) == 0:
        return row.time_str, "—", "—"
    d0, d1 = sub.time_str.iloc[0][:10], sub.time_str.iloc[-1][:10]
    tstr = (f"{d0}  {sub.time_str.iloc[0][11:]} → {sub.time_str.iloc[-1][11:]}" if d0 == d1
           else f"{sub.time_str.iloc[0]} → {sub.time_str.iloc[-1]}")
    latstr = f"{sub.lat.iloc[0]:.5f} → {sub.lat.iloc[-1]:.5f}"
    lonstr = f"{sub.lon.iloc[0]:.5f} → {sub.lon.iloc[-1]:.5f}"
    return tstr, latstr, lonstr

rows = []
for _, r in otg.iterrows():
    tstr, latstr, lonstr = window_range(r)
    rows.append((r.vehicle_id, tstr, latstr, lonstr, fmt_gt(r.gt_on_the_go), fmt_pred(r), "✓"))
for _, r in stop.iterrows():
    tstr, latstr, lonstr = window_range(r)
    rows.append((r.vehicle_id, tstr, latstr, lonstr, fmt_gt(r.gt_on_the_go), fmt_pred(r), "✓"))
for _, r in errors.iterrows():
    tstr, latstr, lonstr = window_range(r)
    rows.append((r.vehicle_id, tstr, latstr, lonstr, fmt_gt(r.gt_on_the_go), fmt_pred(r), "✗"))

fig = plt.figure(figsize=(21, 9.5))
fig.patch.set_facecolor(CREAM)
fig.text(0.015, 0.965, "Task B — Real test-set instances: ground truth vs. what the model predicted",
        fontsize=16, fontweight="bold", color=DARK)
fig.text(0.015, 0.933, "Each row = one real 60-second window; date/time/lat/lon are the actual start→end range from raw GPS, not a single instant",
        fontsize=10.5, style="italic", color=GRAY)

headers = ["Combine", "Date & Time (start → end)", "Lat (start → end)", "Lon (start → end)",
          "Ground truth", "Model prediction", "Correct?"]
col_w = [0.075, 0.20, 0.135, 0.14, 0.155, 0.20, 0.06]  # sums to 0.965
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
col_x = [0.015]
for w in col_w[:-1]: col_x.append(col_x[-1]+w)

n_rows = len(rows) + 2  # header + 2 section breaks
top, bot = 0.90, 0.03
row_h = (top-bot)/n_rows

ax.add_patch(Rectangle((col_x[0], top-row_h), sum(col_w), row_h, facecolor=DARK))
for cx, cw, h in zip(col_x, col_w, headers):
    ax.text(cx+cw/2, top-row_h/2, h, ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")

y = top - row_h
section_labels = {0: "Correctly detected — genuinely on-the-go", 7: "Model's actual errors (all 4, near-zero speed boundary)"}
for i, row in enumerate(rows):
    if i in section_labels:
        y -= row_h*0.7
        ax.add_patch(Rectangle((col_x[0], y), sum(col_w), row_h*0.7, facecolor=GOLD, alpha=0.3))
        ax.text(col_x[0]+0.01, y+row_h*0.35, section_labels[i], fontsize=10.5, fontweight="bold", va="center")
        y -= row_h
    else:
        y -= row_h
    bg = RED_BG if row[6]=="✗" else GREEN_BG
    ax.add_patch(Rectangle((col_x[0], y), sum(col_w), row_h, facecolor=bg, edgecolor=GRAY, linewidth=0.3))
    for cx, cw, val in zip(col_x, col_w, row):
        ax.text(cx+cw/2, y+row_h/2, val, ha="center", va="center", fontsize=9.5, color=DARK)

ax.add_patch(Rectangle((col_x[0], y), sum(col_w), top-row_h-y, fill=False, edgecolor=GOLD, linewidth=1.3))

fig.savefig("outputs/plots/task_b_instances_table.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/task_b_instances_table.png")
