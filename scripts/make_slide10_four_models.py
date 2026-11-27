#!/usr/bin/env python3
"""
Rebuilds the 'Six Models, Tested Head-to-Head' slide for the current 4
architectures (2 were dropped as redundant — plain LSTM was a strictly weaker
BiLSTM, CrossAttn-BiLSTM duplicated the cross-attention idea with the weaker
encoder). Also fixes two stale claims:
  - "20 matching satellite photos" -> 40 (seq_len=40, 30s apart)
  - "averages all 20 photos into one" -> per-window frame-level design means
    every model reads all 40 windows and answers EACH one separately, never
    pooling down to a single verdict for the whole 20 minutes.

Usage:
  python scripts/make_slide10_four_models.py
Output:
  outputs/plots/slide10_four_models.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
DARK  = "#1A1A1A"
GRAY  = "#4A4A4A"

ROWS = [
    ("BiLSTM + Image",
     "Reads GPS both forward AND backward for context;\npairs each of the 40 windows with its own photo",
     "Tests whether “future” context helps tell a\nturn from a stop"),
    ("Transformer + Image",
     "Looks at all 40 windows at once, not step-by-step;\npairs each window with its own photo",
     "Tests whether non-sequential attention finds\npatterns a step-by-step reader misses"),
    ("Image + GPS Concat",
     "Simplest baseline: forward-only GPS reader, plain\nlinear join with each window's photo (no extra\nnonlinearity)",
     "Simplest possible fusion — tests whether fancy\nattention beats plain concatenation"),
    ("CrossAttn-Transformer",
     "Transformer GPS reader that cross-attends over ALL\n40 photos at every window — picks out which images\nmatter most for that moment",
     "Tests whether the most flexible GPS reader\nbenefits most from targeted image attention"),
]

fig = plt.figure(figsize=(15.6, 7.6))
fig.patch.set_facecolor(CREAM)

fig.text(0.02, 0.955,
         "All four read the same 20-minute GPS history plus 40 matching satellite photos — "
         "and each gives ONE ANSWER PER WINDOW\n(40 answers, not one for the whole 20 minutes). "
         "They differ in HOW they read and combine that evidence.",
         fontsize=13, style="italic", color=BLACK, va="top")

col_x = [0.02, 0.235, 0.635]
col_w = [0.215, 0.40, 0.345]
n_rows = len(ROWS) + 1
table_top = 0.82
table_bot = 0.20
row_h = (table_top - table_bot) / n_rows

ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# header row
ax.add_patch(Rectangle((col_x[0], table_top - row_h), sum(col_w), row_h,
                       facecolor=DARK, edgecolor="none"))
headers = ["Architecture", "How it reads the evidence", "Why we tried it"]
for cx, cw, h in zip(col_x, col_w, headers):
    ax.text(cx + cw/2, table_top - row_h/2, h, ha="center", va="center",
           fontsize=13.5, fontweight="bold", color="white")

for i, (arch, how, why) in enumerate(ROWS):
    ry_top = table_top - row_h*(i+2)
    if i % 2 == 1:
        ax.add_patch(Rectangle((col_x[0], ry_top), sum(col_w), row_h,
                               facecolor=GRAY, edgecolor="none", alpha=0.07))
    ax.text(col_x[0]+0.01, ry_top + row_h/2, arch, ha="left", va="center",
           fontsize=12.5, fontweight="bold", color=BLACK)
    ax.text(col_x[1]+0.01, ry_top + row_h/2, how, ha="left", va="center",
           fontsize=11.5, color=BLACK, linespacing=1.5)
    ax.text(col_x[2]+0.01, ry_top + row_h/2, why, ha="left", va="center",
           fontsize=11.5, style="italic", color=GRAY, linespacing=1.5)

# borders
ax.add_patch(Rectangle((col_x[0], table_bot), sum(col_w), table_top-table_bot,
                       fill=False, edgecolor=DARK, linewidth=1.2))
for i in range(1, n_rows):
    ax.axhline(table_top - row_h*i, xmin=col_x[0], xmax=col_x[0]+sum(col_w),
              color=DARK, linewidth=0.6, alpha=0.4)
for cx in col_x[1:]:
    ax.axvline(cx, ymin=table_bot, ymax=table_top, color=DARK, linewidth=0.6, alpha=0.4)

# citations
cites = [
    "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780",
    "Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing, 45(11), 2673–2681",
    "Vaswani, A., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems (NeurIPS), 30",
    "Baltrušaitis, T., et al. (2019). Multimodal machine learning: A survey and taxonomy. IEEE Transactions on Pattern Analysis and Machine Intelligence, 41(2), 423–443",
]
cy = 0.13
for c in cites:
    ax.text(0.04, cy, c, fontsize=9, color=GRAY, va="top")
    cy -= 0.028

fig.savefig("outputs/plots/slide10_four_models.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/slide10_four_models.png")
