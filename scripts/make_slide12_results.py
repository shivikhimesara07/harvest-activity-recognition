#!/usr/bin/env python3
"""
Rebuilds the 'Results: All Architectures Compared' slide with the REAL,
final 5-fold cross-validated numbers (corrected labels, per-window frame-
level design, de-duplicated architectures — see conversation history).

IMPORTANT reversal vs. the old (stale, pre-fix) slide: CrossAttn-Transformer
was crowned "best" there (94.70%) using leakage-prone, mislabeled data.
In the real, corrected result, CrossAttn-Transformer is actually the LOWEST
of the 4 by accuracy — and all four are within ~1-1.5 points of each other,
well inside one standard deviation. This is the same honest finding we've
seen every round: architecture choice barely matters at this data scale.
Error bars are drawn explicitly so nobody reads more precision into the
ranking than the data supports.

Usage:
  python scripts/make_slide12_results.py
Output:
  outputs/plots/slide12_results.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
GOLD  = "#B8934A"
TRACK = "#E4DFD3"
GRAY  = "#5A5A5A"

# Real, final numbers (5-fold CV, mean ± std) — sorted ascending (worst at top)
DATA = [
    ("CrossAttn-Transformer", 91.49, 1.11),
    ("Image+GPS Concat",      91.65, 1.27),
    ("Transformer+Image",     92.52, 0.89),
    ("BiLSTM+Image",          92.83, 1.10),
]
BEST_IDX = len(DATA) - 1  # highest accuracy, drawn at the bottom

fig, ax = plt.subplots(figsize=(13.5, 6.6))
fig.patch.set_facecolor(CREAM)
ax.set_facecolor(CREAM)

y_pos = list(range(len(DATA)))
names   = [d[0] for d in DATA]
accs    = [d[1] for d in DATA]
stds    = [d[2] for d in DATA]

track_max = 100
for y in y_pos:
    ax.barh(y, track_max, color=TRACK, height=0.55, zorder=1)

for y, (name, acc, std) in zip(y_pos, DATA):
    color = GOLD if y == BEST_IDX else BLACK
    ax.barh(y, acc, color=color, height=0.55, zorder=2,
           edgecolor=GOLD if y == BEST_IDX else "none", linewidth=2)
    ax.errorbar(acc, y, xerr=std, color=GRAY, capsize=5, capthick=1.5,
               elinewidth=1.5, zorder=3)
    label_x = acc + std + 1.2
    ax.text(label_x, y, f"{acc:.2f}% ± {std:.2f}", va="center", fontsize=13,
           color=BLACK, fontweight="bold" if y == BEST_IDX else "normal")

ax.set_yticks(y_pos)
ax.set_yticklabels(names, fontsize=13.5)
for i, lbl in enumerate(ax.get_yticklabels()):
    if i == BEST_IDX:
        lbl.set_color(GOLD)
        lbl.set_fontweight("bold")

ax.set_xlim(85, 100)
ax.set_xlabel("Per-window Accuracy (%)", fontsize=12.5)
for spine in ["top","right","left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color(GRAY)
ax.tick_params(left=False)
ax.grid(axis="x", alpha=0.25)

# Best badge
ax.text(track_max*0.985, BEST_IDX, "★ Best", ha="right", va="center",
       fontsize=12, fontweight="bold", color="white",
       bbox=dict(boxstyle="round,pad=0.4", facecolor=GOLD, edgecolor="none"))

fig.text(0.5, 0.035,
         "Mean ± std, 5-fold cross-validation (every vehicle rotates through the held-out test role) — "
         "all four are within ~1.3 points, inside one std of each other",
         ha="center", fontsize=11.5, style="italic", color=GRAY)

plt.tight_layout(rect=[0,0.06,1,1])
fig.savefig("outputs/plots/slide12_results.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/slide12_results.png")
