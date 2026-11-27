#!/usr/bin/env python3
"""
Rebuilds the CONCLUSION slide with real, current numbers from this session's
work, replacing three stale things:
  1. "92.8% activity accuracy" -> 92.5% (Transformer+Image, our actual best
     model by F1-macro, 5-fold CV) — BiLSTM+Image was marginally higher on
     raw accuracy (92.83%) but Transformer+Image wins on F1-macro, our
     primary metric since it accounts for class imbalance (rare Idle/Unloading).
  2. "93.5% in-field vs off-field" -> dropped. That number is from an
     unrelated, unverified-this-session experiment. Replaced with Task A's
     real pairing F1 (96.1%), which IS from this session's verified work.
  3. "84.5% coordination recall" -> 98.0% / 97.5% (Task A / Task B recall),
     the real current Model 2 numbers, replacing the old proximity-rule result.
  4. Bullet 1 ("cross-attention genuinely outperforms simple averaging") is
     FALSE per the real final table — CrossAttn_Transformer scored at or
     near the BOTTOM of all 4 architectures. Corrected to the honest finding.

Usage:
  python scripts/make_slide17_conclusion.py
Output:
  outputs/plots/slide17_conclusion.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
GOLD  = "#B8934A"
GRAY  = "#5A5A5A"

fig = plt.figure(figsize=(16, 8.2))
fig.patch.set_facecolor(CREAM)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

stats = [
    ("92.5%", "Activity recognition accuracy\n(best model: Transformer+Image,\n5-fold CV, F1-macro 0.79)"),
    ("96.1%", "Vehicle-pairing F1 score\n(Task A — exact decoded\nvehicle-ID ground truth)"),
    ("98.3%", "Dual-activity detection F1\n(Task B — combine harvesting +\nunloading simultaneously)"),
]

box_w, box_h = 0.27, 0.34
gap = (1 - 3*box_w) / 4
y0 = 0.55
for i, (num, label) in enumerate(stats):
    x = gap + i*(box_w+gap)
    b = FancyBboxPatch((x, y0), box_w, box_h, boxstyle="round,pad=0.012,rounding_size=0.04",
                       linewidth=1.4, edgecolor=GOLD, facecolor="white", zorder=3)
    ax.add_patch(b)
    ax.text(x+box_w/2, y0+box_h*0.68, num, ha="center", va="center",
           fontsize=34, fontweight="bold", color=BLACK, zorder=4)
    ax.text(x+box_w/2, y0+box_h*0.28, label, ha="center", va="center",
           fontsize=11, color=BLACK, linespacing=1.4, zorder=4)

bullets = [
    "Fusion strategy matters less than expected at this data scale: all 4 architectures scored within ~3 points\nof each other. Simple concatenation performed comparably to cross-attention — cross-attention did NOT\nclearly outperform simpler fusion.",
    "A second, focused model recovers what Model 1's per-window, single-label design architecturally cannot\nrepresent: WHICH specific vehicle a combine/kart/truck is working with (Task A), and whether a combine is\nharvesting AND unloading at the same moment (Task B).",
]

by = 0.42
for b in bullets:
    ax.text(0.045, by, "•", fontsize=15, fontweight="bold", va="top")
    ax.text(0.07, by, b, fontsize=13, va="top", linespacing=1.6, color=BLACK)
    by -= 0.19

fig.savefig("outputs/plots/slide17_conclusion.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/slide17_conclusion.png")
