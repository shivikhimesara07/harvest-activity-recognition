#!/usr/bin/env python3
"""
Rebuilds slide 7 ("Now add more metadata") around Combine_45's real 28-minute
lawnmower segment instead of the ambiguous 99-second Combine_01 clip.

Per the professor's actual feedback: the old example was too short/ambiguous
(likely captured right at harvesting START, hence messy GPS) and even with
every metadata field added, it still wasn't obviously "harvesting" to a
general audience. This segment is long, clean, and its GPS track visibly
follows the same row direction as the field in the satellite image — making
the answer unambiguous, exactly as requested.

Usage:
  python scripts/make_slide7_combine45.py
Output:
  outputs/plots/slide7_combine45.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
GREEN = "#1E7A3D"
GOLD  = "#B8934A"

fig = plt.figure(figsize=(15.6, 8.2))
fig.patch.set_facecolor(CREAM)

# ── Left: the real satellite image (already rendered) ─────────────────────────
ax_img = fig.add_axes([0.02, 0.04, 0.53, 0.92])
img = mpimg.imread("outputs/plots/hero_lawnmower_combine45.png")
ax_img.imshow(img)
ax_img.axis("off")

# ── Right: metadata text panel, matching the slide's existing style ──────────
ax_txt = fig.add_axes([0.58, 0.04, 0.40, 0.92])
ax_txt.set_xlim(0, 1)
ax_txt.set_ylim(0, 1)
ax_txt.axis("off")

LINE_H = 0.052   # fixed line height in axes coords — verified to fit ~18 lines in [0,1]

lines = [
    ("Combine_45", 17, "bold", 0.09),
    ("2014-07-14   20:21:02 – 20:49:12  (28 min)", 13, "normal", 0.11),
    ("•  Speed: ~1.78 m/s, steady (std 0.18)", 13.5, "normal", 0.045),
    ("•  In-field: 100% of the window", 13.5, "normal", 0.045),
    ("•  Nearest other vehicle: ~440 m away,", 13.5, "normal", 0.0),
    ("    typically (no coordination)", 13.5, "normal", 0.045),
    ("•  7 long straight passes, alternating", 13.5, "normal", 0.0),
    ("    direction — matches the field's row", 13.5, "normal", 0.0),
    ("    orientation visible in the image", 13.5, "normal", 0.10),
]

y = 0.97
for text, size, weight, extra_gap_after in lines:
    ax_txt.text(0.0, y, text, fontsize=size, fontweight=weight, color=BLACK,
               va="top", ha="left")
    y -= LINE_H + extra_gap_after

ax_txt.text(0.0, y, "Steady speed + in-field + long, row-following",
           fontsize=14, fontweight="bold", color=GREEN, va="top", ha="left")
y -= LINE_H
ax_txt.text(0.0, y, "back-and-forth pattern = Harvesting", fontsize=14,
           fontweight="bold", color=GREEN, va="top", ha="left")

fig.savefig("outputs/plots/slide7_combine45.png", dpi=300,
            facecolor=CREAM)
print("Saved -> outputs/plots/slide7_combine45.png")
