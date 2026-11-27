#!/usr/bin/env python3
"""
Redraws the 'two sources of evidence' diagram for slide 8, showing the REAL
pipeline on both sides instead of a one-line summary box:

  GPS branch:   1 row/sec -> 60-sec window averaged into 31 features
                -> repeated every 30 s, x40 -> 20-min sequence (40x31)
  Image branch: satellite crop (256x256 RGB) -> resized/normalized (224x224x3)
                -> frozen ResNet-18 -> 512 numbers, x40 windows -> (40x512)

Both branches converge into the model circle, which outputs 3 probabilities.

Styled to match the existing slide: cream background, gold/olive accents,
white boxes with thin gold borders, bold black labels.

Usage:
  python scripts/make_slide8_diagram.py
Output:
  outputs/plots/slide8_two_sources_diagram.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

Path("outputs/plots").mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans"})

GOLD  = "#B8934A"
CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
WHITE = "#FFFFFF"

# ── Layout constants — all x positions computed up front ──────────────────────
mini_w, mini_h = 2.75, 1.5
row_gap = 0.55
gx = 0.4
ix = gx + mini_w + 3.0
circ_r = 1.0
circ_x = ix + mini_w + 1.6
out_w, out_h = 2.35, 0.85
out_x = circ_x + circ_r + 1.3
FIG_W = out_x + out_w + 0.6

my1 = 5.15
my2 = my1 - mini_h - row_gap
my3 = my2 - mini_h - row_gap
circ_y = (my1 + mini_h + my3) / 2

fig, ax = plt.subplots(figsize=(FIG_W, 7.4))
fig.patch.set_facecolor(CREAM)
ax.set_facecolor(CREAM)
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, 7.4)
ax.axis("off")

# ── Header labels ───────────────────────────────────────────────────────────────
ax.text(0.4, 7.05, "INPUT:", fontsize=13, fontweight="bold", color=BLACK)
ax.text(1.35, 7.05,
        "one vehicle's 20-min history = 40 GPS window-summaries + 40 matching satellite images",
        fontsize=12, color=BLACK)
ax.text(0.4, 6.72,
        "(each pair covers the same 30-second-spaced moment in time)",
        fontsize=10.5, color="#5A5A5A", style="italic")

ax.text(out_x - 0.1, 7.05, "OUTPUT:", fontsize=13, fontweight="bold", color=BLACK)
ax.text(out_x - 0.1, 6.68,
        "one of 4 labels PER WINDOW\n(40 separate answers, not 1)",
        fontsize=10.5, color="#5A5A5A", style="italic", va="top")


def box(x, y, w, h, lines, fontsizes=None, bold_first=True):
    b = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.015,rounding_size=0.06",
                        linewidth=1.4, edgecolor=GOLD, facecolor=WHITE, zorder=3)
    ax.add_patch(b)
    n = len(lines)
    if fontsizes is None:
        fontsizes = [12] * n
    total_h = h * 0.82
    step = total_h / max(n, 1)
    top = y + h - h * 0.14
    for i, (text, fs) in enumerate(zip(lines, fontsizes)):
        weight = "bold" if (i == 0 and bold_first) else "normal"
        ax.text(x + w/2, top - i * step, text, ha="center", va="top",
                fontsize=fs, fontweight=weight, color=BLACK)
    return (x, y, w, h)


def arrow(p1, p2, lw=1.8, color=BLACK, mutation=15):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=mutation,
                        linewidth=lw, color=color, zorder=2)
    ax.add_patch(a)


# ── Left column: GPS branch ────────────────────────────────────────────────────
box(gx, my1, mini_w, mini_h,
    ["1 row every second", "lat, lon, speed, heading"],
    fontsizes=[13, 10.5])
box(gx, my2, mini_w, mini_h,
    ["60-sec window → average", "32 features (speed, turning,", "nearby vehicles, …)"],
    fontsizes=[12, 10, 10])
box(gx, my3, mini_w, mini_h,
    ["repeat every 30 s, × 40", "= 20-min CONTEXT window", "(40 rows × 32 features)"],
    fontsizes=[12.5, 12, 10])

arrow((gx + mini_w/2, my1), (gx + mini_w/2, my2 + mini_h))
arrow((gx + mini_w/2, my2), (gx + mini_w/2, my3 + mini_h))

# ── Right column: image branch ────────────────────────────────────────────────
box(ix, my1, mini_w, mini_h,
    ["Satellite image / window", "256×256 px, 3 color channels (RGB)", "ESRI imagery + GPS path drawn on top"],
    fontsizes=[12.5, 10, 9.5])
box(ix, my2, mini_w, mini_h,
    ["Resize + normalize", "224×224×3", "pixels rescaled 0–1, channel-adjusted"],
    fontsizes=[12.5, 11, 9.5])
box(ix, my3, mini_w, mini_h,
    ["Frozen ResNet-18", "image → 512 numbers", "repeat × 40 windows → 40×512"],
    fontsizes=[12.5, 11.5, 10])

arrow((ix + mini_w/2, my1), (ix + mini_w/2, my2 + mini_h))
arrow((ix + mini_w/2, my2), (ix + mini_w/2, my3 + mini_h))

# ── Plus sign — placed in the row2/row3 GAP, clear of both convergence arrows ──
plus_x = (gx + mini_w + ix) / 2
plus_y = my2 - row_gap / 2
ax.text(plus_x, plus_y, "+", fontsize=30, fontweight="bold",
        color=BLACK, ha="center", va="center", zorder=5)

# ── Model circle — both finished sequences converge here ──────────────────────
arrow((gx + mini_w, my3 + mini_h * 0.15), (circ_x - circ_r * 0.75, circ_y - circ_r * 0.55),
      mutation=13)
arrow((ix + mini_w, my3 + mini_h * 0.85), (circ_x - circ_r * 0.75, circ_y + circ_r * 0.25),
      mutation=13)

c = Circle((circ_x, circ_y), circ_r, facecolor=GOLD, edgecolor=GOLD, zorder=3)
ax.add_patch(c)
ax.text(circ_x, circ_y + 0.20, "Deep Learning", ha="center", va="center",
        fontsize=13, fontweight="bold", color=BLACK, zorder=4)
ax.text(circ_x, circ_y - 0.06, "Models", ha="center", va="center",
        fontsize=13, fontweight="bold", color=BLACK, zorder=4)
ax.text(circ_x, circ_y - 0.34, "(reads all 40,", ha="center", va="center",
        fontsize=9, color=BLACK, zorder=4)
ax.text(circ_x, circ_y - 0.52, "answers each)", ha="center", va="center",
        fontsize=9, color=BLACK, zorder=4)

# Small callout making the ×40 explicit, sitting in the gap above the circle
ax.text(circ_x, circ_y + circ_r + 0.35, "× 40 (once per window)",
        ha="center", va="center", fontsize=11, fontweight="bold",
        color=GOLD, zorder=4)

# ── Outputs — 4 classes now (Unloading added after the label-decoding fix) ────
out_ys = [circ_y + 1.425, circ_y + 0.475, circ_y - 0.475, circ_y - 1.425]
out_labels = ["Harvesting", "Loading", "Unloading", "Idle"]
for oy, lab in zip(out_ys, out_labels):
    b = FancyBboxPatch((out_x, oy - out_h/2), out_w, out_h,
                        boxstyle="round,pad=0.01,rounding_size=0.05",
                        linewidth=1.2, edgecolor=GOLD, facecolor=WHITE, zorder=3)
    ax.add_patch(b)
    ax.text(out_x + out_w/2, oy, lab, ha="center", va="center",
            fontsize=13, fontweight="bold", color=BLACK, zorder=4)
    arrow((circ_x + circ_r, circ_y), (out_x, oy), mutation=14)

fig.savefig("outputs/plots/slide8_two_sources_diagram.png", dpi=300,
            bbox_inches="tight", facecolor=CREAM)
print("Saved -> outputs/plots/slide8_two_sources_diagram.png")
