#!/usr/bin/env python3
"""
Two real-data tables for Model 2:
  Table 1 (dual-activity / "Task B"): every combine, how many of its
    Unloading-labeled points are simultaneously Harvesting-speed + in-field
    ("on-the-go") vs stopped.
  Table 2 (pairing / "Task A"): every real vehicle pair linked by the exact
    decoded partner-vehicle-ID (Combine->Kart receiving, Kart->Truck receiving).

All numbers pulled directly from df_full.pkl -- nothing here is illustrative.

Usage:
  python scripts/make_model2_two_tables.py
Output:
  outputs/plots/model2_table1_dual_activity.png
  outputs/plots/model2_table2_pairs.png
"""
from pathlib import Path
import pandas as pd
import numpy as np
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


def draw_table(title, subtitle, headers, rows, out_path, col_w, figsize, highlight_col=None):
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(CREAM)
    fig.text(0.02, 0.965, title, fontsize=16, fontweight="bold", color=DARK)
    fig.text(0.02, 0.925, subtitle, fontsize=11, style="italic", color=GRAY)

    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    col_x = [0.02]
    for w in col_w[:-1]:
        col_x.append(col_x[-1] + w)

    n_rows = len(rows) + 1
    top, bot = 0.88, 0.06
    row_h = (top - bot) / n_rows

    ax.add_patch(Rectangle((col_x[0], top-row_h), sum(col_w), row_h, facecolor=DARK))
    for cx, cw, h in zip(col_x, col_w, headers):
        ax.text(cx+cw/2, top-row_h/2, h, ha="center", va="center", fontsize=11,
               fontweight="bold", color="white")

    for i, row in enumerate(rows):
        ry = top - row_h*(i+2)
        bg = "white"
        if highlight_col is not None:
            try:
                v = float(str(row[highlight_col]).replace("%",""))
                if v >= 70: bg = GREEN_BG
            except Exception:
                pass
        if i % 2 == 1 and bg == "white":
            bg = "#00000008"
        ax.add_patch(Rectangle((col_x[0], ry), sum(col_w), row_h, facecolor=bg,
                               edgecolor=GRAY, linewidth=0.3))
        for cx, cw, val in zip(col_x, col_w, row):
            ax.text(cx+cw/2, ry+row_h/2, str(val), ha="center", va="center", fontsize=10.5, color=DARK)

    ax.add_patch(Rectangle((col_x[0], bot), sum(col_w), top-bot, fill=False,
                           edgecolor=GOLD, linewidth=1.3))
    fig.savefig(out_path, dpi=300, facecolor=CREAM)
    print(f"Saved -> {out_path}")
    plt.close(fig)


# ── Table 1: dual-activity (on-the-go vs stopped unloading), per combine ────────
combines = df[(df.vehicle_type=="Combine") & (df.activity_name=="Unloading") & (df.gt_labeled==1)].copy()
combines["on_the_go"] = (combines.infield==1) & (combines.speed_ms>=0.5) & (combines.speed_ms<=4.5)
t1 = combines.groupby("vehicle_id").agg(total=("on_the_go","size"), otg=("on_the_go","sum")).reset_index()
t1["stopped"] = t1.total - t1.otg
t1["pct"] = (t1.otg/t1.total*100).round(1)
t1 = t1.sort_values("total", ascending=False)

rows1 = [(r.vehicle_id, f"{r.total:,}", f"{r.otg:,}", f"{r.stopped:,}", f"{r.pct}%")
         for r in t1.itertuples()]
draw_table(
    "Task B — Which combines show Harvesting + Unloading simultaneously (\"on-the-go\")",
    "Every GT-labeled Unloading point per combine, split by whether it was ALSO at harvesting speed + in-field",
    ["Combine", "Total Unloading pts", "On-the-go pts", "Stopped pts", "% On-the-go"],
    rows1, "outputs/plots/model2_table1_dual_activity.png",
    col_w=[0.16, 0.22, 0.20, 0.20, 0.20], figsize=(13, 7.5), highlight_col=4,
)

# ── Table 2: real vehicle pairs (exact decoded partner-ID links) ────────────────
kart_recv = df[(df.vehicle_type=="Grain Kart") & (df.partner_receiving_from.notna())].copy()
combine_by_idx = df[df.vehicle_type=="Combine"].drop_duplicates("file_idx").set_index("file_idx").vehicle_id
kart_recv["partner_id"] = kart_recv.partner_receiving_from.map(combine_by_idx)
pair1 = kart_recv.groupby(["vehicle_id","partner_id"]).size().reset_index(name="linked_pts")
pair1["pair_type"] = "Combine → Kart"
pair1 = pair1.rename(columns={"vehicle_id":"A","partner_id":"B"})

truck_recv = df[(df.vehicle_type=="Truck") & (df.partner_receiving_from.notna())].copy()
kart_by_idx = df[df.vehicle_type=="Grain Kart"].drop_duplicates("file_idx").set_index("file_idx").vehicle_id
truck_recv["partner_id"] = truck_recv.partner_receiving_from.map(kart_by_idx)
pair2 = truck_recv.groupby(["vehicle_id","partner_id"]).size().reset_index(name="linked_pts")
pair2["pair_type"] = "Kart → Truck"
pair2 = pair2.rename(columns={"vehicle_id":"A","partner_id":"B"})

allpairs = pd.concat([pair1, pair2], ignore_index=True)
allpairs = allpairs[allpairs.B.notna()].sort_values(["pair_type","linked_pts"], ascending=[True,False])

rows2 = [(r.pair_type, r.B, r.A, f"{r.linked_pts:,}") for r in allpairs.itertuples()]
draw_table(
    "Task A — Which vehicles actually work together (exact decoded partner-ID link)",
    "Every real Combine→Kart and Kart→Truck pairing found in the raw GPS data — not a distance guess",
    ["Pair type", "Giving vehicle", "Receiving vehicle", "Linked GPS points"],
    rows2, "outputs/plots/model2_table2_pairs.png",
    col_w=[0.20, 0.24, 0.24, 0.22], figsize=(13, 13),
)
