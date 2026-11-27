#!/usr/bin/env python3
"""
Simple, single-row pipeline block diagram for the ASABE AIM 2026 presentation.

Usage:
  python scripts/make_block_diagram.py
Output:
  outputs/plots/pipeline_block_diagram.png  (300 DPI, white background)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

Path("outputs/plots").mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(16, 4.2))
ax.set_ylim(0, 4.2)
ax.axis("off")

EDGE = "#1B4F72"
FILL = "#D6EAF8"
EDGE_FINAL = "#145A32"
FILL_FINAL = "#D5F5E3"

steps = [
    ("Raw GPS",           "1 Hz",                EDGE, FILL),
    ("60 s window",       "28,473 windows",      EDGE, FILL),
    ("+ satellite image", "512-dim, ResNet-18",  EDGE, FILL),
    ("20-min sequence",   "40 windows",          EDGE, FILL),
    ("Neural network",    "GPS + image fusion",  EDGE, FILL),
    ("Activity labels",   "Harvest / Load / Idle", EDGE_FINAL, FILL_FINAL),
]

n = len(steps)
w, h = 2.1, 1.5
gap = 0.55
total_w = n * w + (n - 1) * gap
margin = 0.3
ax.set_xlim(0, total_w + 2 * margin)
x0 = margin
y0 = 1.6

boxes = []
for i, (title, sub, edge, fill) in enumerate(steps):
    x = x0 + i * (w + gap)
    b = FancyBboxPatch((x, y0), w, h,
                        boxstyle="round,pad=0.02,rounding_size=0.1",
                        linewidth=2.0, edgecolor=edge, facecolor=fill, zorder=3)
    ax.add_patch(b)
    ax.text(x + w/2, y0 + h/2 + 0.22, title, ha="center", va="center",
            fontsize=13.5, fontweight="bold", color=edge, zorder=4)
    ax.text(x + w/2, y0 + h/2 - 0.28, sub, ha="center", va="center",
            fontsize=10.5, color=edge, zorder=4)
    boxes.append((x, y0, w, h))

for i in range(n - 1):
    x1, y1, w1, h1 = boxes[i]
    x2, y2, w2, h2 = boxes[i + 1]
    a = FancyArrowPatch((x1 + w1, y1 + h1/2), (x2, y2 + h2/2),
                        arrowstyle="-|>", mutation_scale=18,
                        linewidth=1.8, color="#333333", zorder=2)
    ax.add_patch(a)

fig.suptitle("GPS + satellite activity recognition pipeline",
             fontsize=18, fontweight="bold", y=0.97)

fig.savefig("outputs/plots/pipeline_block_diagram.png", dpi=300,
            bbox_inches="tight", facecolor="white")
print("Saved -> outputs/plots/pipeline_block_diagram.png")
