#!/usr/bin/env python3
"""
Replaces 'ALLOWING MORE THAN ONE ANSWER: Multi-Labeling' — that slide
described the >=10%-of-window voting rule we REMOVED (the exact mechanism
Yaguang criticized: "counting is a weird decision... favors 'not happening'
because of the long 20-min window"). This version shows what the model
ACTUALLY does now: every 60-second window gets its own independent label,
no voting, no threshold. The 20-minute span is context only.

Usage:
  python scripts/make_slide13_per_window.py
Output:
  outputs/plots/slide13_per_window.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
GOLD  = "#B8934A"
GRAY_BG = "#D8D5CC"
GREEN = "#5C7A4A"
GREEN_BG = "#C9DDBB"

# 40 windows, 30s apart -> 20 min. Combine harvests all 40; Grain Cart is
# Idle for the first 30 windows then Loading for the last 10 (real-shaped
# example, not from one specific run — illustrative but structurally honest:
# each window independently labeled, no aggregation).
N = 40
combine_labels = ["Harvesting"] * N
kart_labels = ["Idle"] * 30 + ["Loading"] * 10

fig = plt.figure(figsize=(15.5, 7.6))
fig.patch.set_facecolor(CREAM)
ax = fig.add_axes([0.12, 0.24, 0.84, 0.60])
ax.set_xlim(0, N); ax.set_ylim(0, 2.6)
ax.axis("off")

fig.text(0.5, 0.945, "What happens inside one 20-minute CONTEXT span: 40 independent windows",
         fontsize=15, fontweight="bold", ha="center", color=BLACK)

row_h = 0.8
combine_y = 1.5
kart_y = 0.3

for i in range(N):
    c = GOLD if combine_labels[i] == "Harvesting" else GRAY_BG
    ax.add_patch(Rectangle((i, combine_y), 0.96, row_h, facecolor=c, edgecolor="white", linewidth=0.6))
    c2 = GREEN if kart_labels[i] == "Loading" else GRAY_BG
    ax.add_patch(Rectangle((i, kart_y), 0.96, row_h, facecolor=c2, edgecolor="white", linewidth=0.6))

ax.text(-2.2, combine_y + row_h/2, "Combine", ha="right", va="center", fontsize=13, fontweight="bold", color=BLACK)
ax.text(-2.2, kart_y + row_h/2, "Grain Cart", ha="right", va="center", fontsize=13, fontweight="bold", color=BLACK)

ax.text(N/2, combine_y + row_h/2, "each of these 40 boxes = its own window = its own label: Harvesting",
       ha="center", va="center", fontsize=10.5, fontweight="bold", color=BLACK)
ax.text(15, kart_y + row_h/2, "Idle (windows 1–30, independently labeled)",
       ha="center", va="center", fontsize=10, fontweight="bold", color=BLACK)
ax.text(35, kart_y + row_h/2, "Loading\n(31–40)",
       ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")

# time axis
for m in [0, 10, 20, 30, 40]:
    ax.plot([m, m], [-0.15, -0.05], color=BLACK, linewidth=1)
    label = f"{m*0.5:.0f}m"
    ax.text(m, -0.35, label, ha="center", fontsize=10, color=BLACK)
ax.plot([0, N], [-0.05, -0.05], color=BLACK, linewidth=1)

ax.annotate("", xy=(30, kart_y - 0.25), xytext=(40, kart_y - 0.25),
           arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.5))
ax.text(35, kart_y - 0.45, "5-min loading event\n(10 windows, each labeled Loading on its own)",
       ha="center", fontsize=9.5, color=GREEN, fontweight="bold")

fig.text(0.5, 0.055,
        "No voting, no % threshold, no combined label for the whole span —\n"
        "each 60-sec window is classified independently. The 20 minutes is CONTEXT the model sees, not a unit being labeled.",
         fontsize=11.5, color=BLACK, ha="center", va="center", linespacing=1.6)

fig.savefig("outputs/plots/slide13_per_window.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/slide13_per_window.png")
