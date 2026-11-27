#!/usr/bin/env python3
"""
Rebuilds the 'How We Split The Data' slide with corrected numbers:
  - 40 images 30s apart (not 20 images 1-min apart)
  - 300m x 300m crop (not 260m x 260m)
  - "sequence" (20 min) vs "window" (60 sec) terminology fixed
  - Real 5-fold CV numbers instead of a stale single 70/15/15 split
  - Uses Combine_45 (the same running example) instead of Combine_01

Usage:
  python scripts/make_slide9_data_split.py
Output:
  outputs/plots/slide9_data_split.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, Circle

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
GOLD  = "#B8934A"
GRAY  = "#5A5A5A"

IMG_FILES = [
    ("data/images/f45_t001405369289795.png", "t = 0 min"),
    ("data/images/f45_t001405369709795.png", "t = 7 min"),
    ("data/images/f45_t001405370129795.png", "t = 14 min"),
    ("data/images/f45_t001405370549795.png", "t = 21 min"),
    ("data/images/f45_t001405370939795.png", "t = 28 min"),
]

fig = plt.figure(figsize=(15.6, 9.2))
fig.patch.set_facecolor(CREAM)

# ── Caption ─────────────────────────────────────────────────────────────────────
fig.text(0.04, 0.94, "Example: 5 of the 40 real satellite images fed into the model "
                     "for one 20-min sequence (Combine_45, Harvesting)",
         fontsize=13, style="italic", color=BLACK)

# ── 5 image thumbnails ──────────────────────────────────────────────────────────
n = len(IMG_FILES)
img_w = 0.176
gap = 0.012
x0 = 0.04
y0 = 0.56
img_h = 0.32
for i, (path, label) in enumerate(IMG_FILES):
    x = x0 + i * (img_w + gap)
    ax = fig.add_axes([x, y0, img_w, img_h])
    img = mpimg.imread(path)
    ax.imshow(img)
    ax.axis("off")
    for spine in ax.spines.values():
        spine.set_visible(False)
    # black label bar
    ax.text(0.03, 0.94, label, transform=ax.transAxes, fontsize=11,
            color="white", va="top", ha="left",
            bbox=dict(boxstyle="square,pad=0.3", facecolor="black", edgecolor="none"))

# ── Bullets ───────────────────────────────────────────────────────────────────────
by = 0.50
fig.text(0.04, by, "•  The vehicle (orange circle) stays centred in every image — the model always sees a "
                   "300m × 300m crop around the vehicle of interest",
         fontsize=13, color=BLACK)
fig.text(0.04, by - 0.045, "•  Each architecture receives all 40 of these images (30 seconds apart), not just the 5 shown here",
         fontsize=13, color=BLACK)
fig.text(0.04, by - 0.09, "•  Each image pairs with its own 60-second GPS window — the model predicts one activity "
                          "label PER WINDOW, not one label for the whole sequence",
         fontsize=13, color=BLACK)

# ── Table: real per-fold numbers ──────────────────────────────────────────────────
fig.text(0.04, 0.335, "5-fold cross-validation — every vehicle rotates through the test role once",
         fontsize=15, fontweight="bold", color=BLACK)

FOLD_DATA = [
    ("Fold 1", "1,139", "67.9", "189", "11.3", "349", "20.8"),
    ("Fold 2", "1,165", "69.5", "189", "11.3", "323", "19.3"),
    ("Fold 3", "1,070", "63.8", "286", "17.1", "321", "19.1"),
    ("Fold 4", "1,253", "74.7", "89",  "5.3",  "335", "20.0"),
    ("Fold 5", "1,109", "66.1", "219", "13.1", "349", "20.8"),
]

table_y0 = 0.10
table_h = 0.21
ax_tbl = fig.add_axes([0.04, table_y0, 0.92, table_h])
ax_tbl.set_xlim(0, 1); ax_tbl.set_ylim(0, 1); ax_tbl.axis("off")

col_x = [0.0, 0.14, 0.37, 0.60, 0.83]
col_w = [0.14, 0.23, 0.23, 0.23, 0.17]
headers = ["", "Train\n(sequences, % of fold)", "Val\n(sequences, % of fold)",
           "Test\n(sequences, % of fold)", ""]
n_rows = len(FOLD_DATA) + 1  # header + 5 folds
row_h = 1.0 / n_rows

# header row background
ax_tbl.add_patch(FancyBboxPatch((0, 1 - row_h), 1, row_h,
                  boxstyle="square,pad=0", facecolor=GOLD, edgecolor="none", alpha=0.25))
for cx, cw, htext in zip(col_x, col_w, headers):
    if not htext:
        continue
    ax_tbl.text(cx + cw/2, 1 - row_h/2, htext, ha="center", va="center",
               fontsize=12.5, fontweight="bold", color=BLACK)

for i, (fold, tr_n, tr_p, va_n, va_p, te_n, te_p) in enumerate(FOLD_DATA):
    ry = 1 - row_h*(i+2)
    if i % 2 == 1:
        ax_tbl.add_patch(FancyBboxPatch((0, ry), 1, row_h, boxstyle="square,pad=0",
                          facecolor=GRAY, edgecolor="none", alpha=0.06))
    ax_tbl.text(col_x[0]+col_w[0]/2, ry+row_h/2, fold, ha="center", va="center",
               fontsize=13, fontweight="bold", color=BLACK)
    ax_tbl.text(col_x[1]+col_w[1]/2, ry+row_h/2, f"{tr_n}  ({tr_p}%)", ha="center", va="center",
               fontsize=13, color=BLACK)
    ax_tbl.text(col_x[2]+col_w[2]/2, ry+row_h/2, f"{va_n}  ({va_p}%)", ha="center", va="center",
               fontsize=13, color=BLACK)
    ax_tbl.text(col_x[3]+col_w[3]/2, ry+row_h/2, f"{te_n}  ({te_p}%)", ha="center", va="center",
               fontsize=13, color=BLACK)

# outer border + row separators
ax_tbl.add_patch(plt.Rectangle((0,0), 1, 1, fill=False, edgecolor=GOLD, linewidth=1.6))
for i in range(1, n_rows):
    ax_tbl.axhline(1 - row_h*i, color=GOLD, linewidth=0.8, alpha=0.5)

# ── Bottom captions ───────────────────────────────────────────────────────────────
fig.text(0.5, 0.06, "1,677 total sequences — every vehicle appears in the test role in exactly one fold  |  "
                    "split by vehicle (not GPS point or sequence) to prevent data leakage",
         fontsize=12.5, ha="center", color=BLACK)

fig.savefig("outputs/plots/slide9_data_split.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/slide9_data_split.png")
