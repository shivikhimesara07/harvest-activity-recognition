#!/usr/bin/env python3
"""
Rebuilds 'SECOND MODEL: DETECTING VEHICLE COORDINATION' with the real,
current Model 2 design (two tasks using exact decoded vehicle-ID ground
truth) and real metrics from the actual training run, replacing the old
proximity-rule description and stale numbers (125/148, F1=0.708).

Usage:
  python scripts/make_slide14_model2_overview.py
Output:
  outputs/plots/slide14_model2_overview.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
GOLD  = "#B8934A"
GREEN = "#5C7A4A"
RED   = "#B0483C"
ORANGE= "#D89A3E"
GRAY  = "#5A5A5A"

fig = plt.figure(figsize=(16, 9.0))
fig.patch.set_facecolor(CREAM)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


def box(x, y, w, h, edge=GOLD, fill="white"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.03",
                        linewidth=1.4, edgecolor=edge, facecolor=fill, zorder=3)
    ax.add_patch(b)
    return b


# ── Left: Model 1 ──────────────────────────────────────────────────────────────
box(0.02, 0.55, 0.28, 0.36)
ax.text(0.16, 0.855, "MODEL 1", ha="center", fontsize=14, fontweight="bold", color=ORANGE)
ax.text(0.16, 0.815, "One label per 60-sec window\n(mutually exclusive, per vehicle)",
       ha="center", fontsize=10.5, color=BLACK, linespacing=1.4)

b1 = FancyBboxPatch((0.045, 0.72), 0.1, 0.05, boxstyle="round,pad=0.008,rounding_size=0.02",
                    facecolor="#E8CE9E", edgecolor="none")
ax.add_patch(b1)
ax.text(0.095, 0.745, "Combine", ha="center", va="center", fontsize=10.5, fontweight="bold")
ax.text(0.23, 0.745, "→ Harvesting", ha="left", fontsize=10.5)

b2 = FancyBboxPatch((0.045, 0.65), 0.1, 0.05, boxstyle="round,pad=0.008,rounding_size=0.02",
                    facecolor="#C9DDBB", edgecolor="none")
ax.add_patch(b2)
ax.text(0.095, 0.675, "Grain Kart", ha="center", va="center", fontsize=10.5, fontweight="bold")
ax.text(0.23, 0.675, "→ Loading", ha="left", fontsize=10.5)

b3 = FancyBboxPatch((0.045, 0.565), 0.235, 0.055, boxstyle="round,pad=0.01,rounding_size=0.02",
                    facecolor="#F3D6D2", edgecolor="none")
ax.add_patch(b3)
ax.text(0.16, 0.5925, "Cannot say WHICH specific vehicle,\nor if 2 things happen at once",
       ha="center", va="center", fontsize=9.5, color=RED, fontweight="bold", linespacing=1.3)

# ── Middle: question (explicit fixed line positions — no overlap possible) ────
box(0.335, 0.62, 0.24, 0.22)
ax.text(0.455, 0.805, "We need to know:", ha="center", fontsize=12, fontweight="bold")
q_lines = ["Which SPECIFIC vehicle", "is this one working with —",
           "and is it doing 2 things", "at once?"]
for i, line in enumerate(q_lines):
    ax.text(0.455, 0.755 - i*0.032, line, ha="center", fontsize=10.5, color=BLACK)

arrow = FancyArrowPatch((0.30, 0.73), (0.335, 0.73), arrowstyle="-|>",
                        mutation_scale=16, linewidth=1.6, color=BLACK)
ax.add_patch(arrow)
arrow2 = FancyArrowPatch((0.575, 0.73), (0.615, 0.73), arrowstyle="-|>",
                         mutation_scale=16, linewidth=1.6, color=BLACK)
ax.add_patch(arrow2)

# ── Right: Model 2 ──────────────────────────────────────────────────────────────
box(0.615, 0.55, 0.365, 0.36)
ax.text(0.7975, 0.865, "MODEL 2", ha="center", fontsize=14, fontweight="bold", color=GOLD)
ax.text(0.7975, 0.828, "Two tasks, using the EXACT decoded vehicle-ID\n(not a distance guess)",
       ha="center", fontsize=10, color=BLACK, linespacing=1.4)

bA = FancyBboxPatch((0.635, 0.70), 0.155, 0.10, boxstyle="round,pad=0.008,rounding_size=0.02",
                    facecolor="#DCEBD5", edgecolor=GREEN, linewidth=1.2)
ax.add_patch(bA)
ax.text(0.7125, 0.775, "Task A: Pairing", ha="center", fontsize=10.5, fontweight="bold", color=GREEN)
ax.text(0.7125, 0.735, "Is THIS candidate the\nreal transfer partner?",
       ha="center", fontsize=9, linespacing=1.3)

bB = FancyBboxPatch((0.81, 0.70), 0.155, 0.10, boxstyle="round,pad=0.008,rounding_size=0.02",
                    facecolor="#DCEBD5", edgecolor=GREEN, linewidth=1.2)
ax.add_patch(bB)
ax.text(0.8875, 0.775, "Task B: Dual-activity", ha="center", fontsize=10.5, fontweight="bold", color=GREEN)
ax.text(0.8875, 0.735, "Harvesting AND\nUnloading at once?",
       ha="center", fontsize=9, linespacing=1.3)

ax.text(0.7975, 0.665, "• Uses the exact receiving-from / giving-to vehicle ID decoded from raw GPS data",
       ha="center", fontsize=9.5)
ax.text(0.7975, 0.635, "• Catches real transfers a distance cutoff would miss (verified example: 196m apart)",
       ha="center", fontsize=9.5)
ax.text(0.7975, 0.605, "• Covers Combine↔Kart and Kart↔Truck pairs, plus combine on-the-go unloading",
       ha="center", fontsize=9.5)

# ── Bottom: real metrics ────────────────────────────────────────────────────────
metrics = [
    ("Task A: Pairing", [("Precision", "94.3%"), ("Recall", "98.0%"), ("F1", "0.961"), ("ROC-AUC", "0.980")]),
    ("Task B: Dual-Activity", [("Precision", "99.2%"), ("Recall", "97.5%"), ("F1", "0.983"), ("ROC-AUC", "0.998")]),
]

box(0.05, 0.06, 0.90, 0.40, edge=GOLD)
ax.text(0.5, 0.44, "Real results — 5-fold group-based split, held-out vehicles never seen in training",
       ha="center", fontsize=12, fontweight="bold", color=BLACK)

for row_i, (task_name, vals) in enumerate(metrics):
    y0 = 0.36 - row_i*0.15
    ax.text(0.09, y0, task_name, fontsize=13, fontweight="bold", color=GOLD, va="center")
    for i, (label, val) in enumerate(vals):
        x = 0.30 + i*0.17
        ax.text(x, y0+0.025, val, fontsize=17, fontweight="bold", ha="center", color=BLACK)
        ax.text(x, y0-0.03, label, fontsize=10, ha="center", color=GRAY)

fig.savefig("outputs/plots/slide14_model2_overview.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/slide14_model2_overview.png")
