#!/usr/bin/env python3
"""
Redraws the 'two sources of evidence' diagram for slide 8 with an EXPLICIT
matched-pairs section in the middle, so it's visually obvious that:
  - window 1's 32 GPS numbers travel WITH window 1's own 512 image numbers
  - all 40 such pairs go into the model TOGETHER (not one at a time)
  - the model gives back 40 separate answers, one per window

Layout uses a strict top-down cursor (y_cursor decreases as each section is
placed) so nothing can overlap by construction.

Usage:
  python scripts/make_slide8_paired_diagram.py
Output:
  outputs/plots/slide8_paired_diagram.png  (300 DPI)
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
GRAY  = "#8A8A8A"

FIG_W = 12.0


def box(ax, x, y, w, h, lines, fontsizes=None, bold_first=True):
    b = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.015,rounding_size=0.06",
                        linewidth=1.4, edgecolor=GOLD, facecolor=WHITE, zorder=3)
    ax.add_patch(b)
    n = len(lines)
    if fontsizes is None:
        fontsizes = [12] * n
    total_h = h * 0.8
    step = total_h / max(n, 1)
    top = y + h - h * 0.16
    for i, (text, fs) in enumerate(zip(lines, fontsizes)):
        weight = "bold" if (i == 0 and bold_first) else "normal"
        ax.text(x + w/2, top - i * step, text, ha="center", va="top",
                fontsize=fs, fontweight=weight, color=BLACK)


def arrow(ax, p1, p2, lw=1.7, mutation=14):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=mutation,
                        linewidth=lw, color=BLACK, zorder=2)
    ax.add_patch(a)


# ═══ Build with a top-down cursor — each block reserves its own space ═════════
elements = []   # collected drawing instructions, executed after canvas sized
y = 0.0         # cursor, counts UP from 0 as we go (we'll flip at the end)


def reserve(h):
    global y
    y0 = y
    y += h
    return y0


GAP = 0.35

# ── Section A: two parallel branches (GPS steps / Image steps) ────────────────
sec_label_h = 0.4
box_h = 1.15
branch_gap = 0.3
mini_w = 2.55
col_gap = 0.35
gx = 0.5
ix = gx + 3*mini_w + 2*col_gap + 1.1   # second branch starts after first branch's 3 boxes + a gap

y_gps_label = reserve(sec_label_h)
y_gps_box   = reserve(box_h)
y_mid_gap   = reserve(branch_gap)
y_img_label = reserve(sec_label_h)
y_img_box   = reserve(box_h)

# Dedicated ARROW-ONLY gap (converging arrows from both branches) — no text here
y_conv_gap = reserve(1.0)

# ── Section B: matched pairs (TEXT-ONLY band, then pair rows, no arrows through either) ─
pair_label_h = 0.75
y_pair_label = reserve(pair_label_h)
pair_row_h  = 0.55
pair_row_gap = 0.2
n_pair_rows = 4  # window1, window2, dots, window40
y_pairs = []
for i in range(n_pair_rows):
    y_pairs.append(reserve(pair_row_h))
    if i < n_pair_rows - 1:
        reserve(pair_row_gap)

# Dedicated ARROW-ONLY gap (single vertical arrow down to caption)
y_arrow_to_caption1 = reserve(0.4)
y_after_pairs_label = reserve(0.55)   # "all 40 pairs go in together" caption — TEXT ONLY
# Dedicated ARROW-ONLY gap (single vertical arrow down to circle)
y_arrow_to_circ = reserve(0.35)

# ── Section C: model circle ──────────────────────────────────────────────────────
circ_r = 0.95
y_circ = reserve(2*circ_r)

# Dedicated ARROW-ONLY gap (single vertical arrow down from circle)
y_arrow_from_circ = reserve(0.35)
y_after_circ_label = reserve(0.55)   # "40 separate answers" caption — TEXT ONLY
# Dedicated ARROW-ONLY gap (fan-out arrows to the 4 boxes)
y_fanout_gap = reserve(0.55)

# ── Section D: outputs ────────────────────────────────────────────────────────────
out_h = 0.7
y_out = reserve(out_h)

TOTAL_H = y + 0.4  # top margin

# Flip cursor: everything above was measured bottom-up; convert to top-down
def flip(yb, h=0):
    return TOTAL_H - yb - h

fig, ax = plt.subplots(figsize=(FIG_W, TOTAL_H))
fig.patch.set_facecolor(CREAM)
ax.set_facecolor(CREAM)
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, TOTAL_H)
ax.axis("off")

# ── Draw Section A ──────────────────────────────────────────────────────────────
gps_y = flip(y_gps_box, box_h)
ax.text(gx, flip(y_gps_label) + 0.05, "how each window's GPS numbers are made",
        fontsize=12, fontweight="bold", color=BLACK, va="bottom")
box(ax, gx, gps_y, mini_w, box_h, ["1 row / second", "lat, lon, speed, heading"], fontsizes=[11.5, 9.5])
box(ax, gx + mini_w + col_gap, gps_y, mini_w, box_h,
    ["60-sec window", "→ average → 32 features"], fontsizes=[11.5, 9.5])
box(ax, gx + 2*(mini_w + col_gap), gps_y, mini_w, box_h,
    ["repeat every 30s, × 40", "= 40 rows × 32 features"], fontsizes=[11, 9.5])
arrow(ax, (gx + mini_w, gps_y + box_h/2), (gx + mini_w + col_gap, gps_y + box_h/2))
arrow(ax, (gx + 2*mini_w + col_gap, gps_y + box_h/2), (gx + 2*(mini_w + col_gap), gps_y + box_h/2))
gps_final_box_cx = gx + 2*(mini_w + col_gap) + mini_w/2

img_y = flip(y_img_box, box_h)
ax.text(gx, flip(y_img_label) + 0.05, "how each window's image numbers are made",
        fontsize=12, fontweight="bold", color=BLACK, va="bottom")
box(ax, gx, img_y, mini_w, box_h, ["Satellite image / window", "256×256 px RGB"], fontsizes=[11, 9.5])
box(ax, gx + mini_w + col_gap, img_y, mini_w, box_h,
    ["Resize + normalize", "224×224×3"], fontsizes=[11.5, 9.5])
box(ax, gx + 2*(mini_w + col_gap), img_y, mini_w, box_h,
    ["Frozen ResNet-18", "→ 512 numbers × 40"], fontsizes=[11.5, 9.5])
arrow(ax, (gx + mini_w, img_y + box_h/2), (gx + mini_w + col_gap, img_y + box_h/2))
arrow(ax, (gx + 2*mini_w + col_gap, img_y + box_h/2), (gx + 2*(mini_w + col_gap), img_y + box_h/2))
img_final_box_cx = gx + 2*(mini_w + col_gap) + mini_w/2

# ── Converging arrows (dedicated arrow-only band, no text) ─────────────────────
conv_y = flip(y_conv_gap, 1.0)   # bottom of the arrow-only gap
conv_pt = (FIG_W/2, conv_y)
arrow(ax, (gps_final_box_cx, gps_y), conv_pt, mutation=12)
arrow(ax, (img_final_box_cx, img_y + box_h), conv_pt, mutation=12)

# ── Draw Section B: matched pairs (text-only, sits BELOW the arrow convergence) ─
pair_label_y = flip(y_pair_label, pair_label_h)
ax.text(FIG_W/2, pair_label_y + pair_label_h - 0.05, "these are MATCHED UP, window by window, into 40 pairs",
        fontsize=13, fontweight="bold", color=BLACK, ha="center", va="top")
ax.text(FIG_W/2, pair_label_y + pair_label_h - 0.4,
        "(window 3's GPS numbers always travel with window 3's own image — never mixed up)",
        fontsize=9.5, color="#5A5A5A", style="italic", ha="center", va="top")

pair_labels = ["window 1", "window 2", "⋮", "window 40"]
pw = 8.6
px = FIG_W/2 - pw/2
for i, y_pb in enumerate(y_pairs):
    py = flip(y_pb, pair_row_h)
    label = pair_labels[i]
    if label == "⋮":
        ax.text(FIG_W/2, py + pair_row_h/2, "⋮", fontsize=15, color=GRAY, ha="center", va="center")
        continue
    ax.text(px - 0.15, py + pair_row_h/2, label, fontsize=10, color="#5A5A5A",
            ha="right", va="center", family="monospace")
    b1 = FancyBboxPatch((px, py), pw*0.45, pair_row_h, boxstyle="round,pad=0.01,rounding_size=0.04",
                        linewidth=1.1, edgecolor=GOLD, facecolor=WHITE, zorder=3)
    ax.add_patch(b1)
    ax.text(px + pw*0.225, py + pair_row_h/2, "32 GPS numbers", fontsize=10, ha="center", va="center", family="monospace")
    ax.text(px + pw*0.475, py + pair_row_h/2, "+", fontsize=13, fontweight="bold", ha="center", va="center", color=BLACK)
    b2 = FancyBboxPatch((px + pw*0.5, py), pw*0.45, pair_row_h, boxstyle="round,pad=0.01,rounding_size=0.04",
                        linewidth=1.1, edgecolor=GOLD, facecolor=WHITE, zorder=3)
    ax.add_patch(b2)
    ax.text(px + pw*0.725, py + pair_row_h/2, "512 image numbers", fontsize=10, ha="center", va="center", family="monospace")

pairs_bottom_y = flip(y_pairs[-1])

# ── Arrow-only gap: pairs -> caption ────────────────────────────────────────────
caption1_arrow_bottom = flip(y_arrow_to_caption1, 0.4)
arrow(ax, (FIG_W/2, pairs_bottom_y), (FIG_W/2, caption1_arrow_bottom), mutation=14)

# ── Caption (text-only) ──────────────────────────────────────────────────────────
caption_y = flip(y_after_pairs_label, 0.55)
ax.text(FIG_W/2, caption_y + 0.28, "all 40 pairs go IN TOGETHER, at once",
        fontsize=12.5, color=BLACK, ha="center", fontweight="bold", va="center")

# ── Arrow-only gap: caption -> circle ────────────────────────────────────────────
circ_arrow_top_y = flip(y_arrow_to_circ, 0.35)
circ_top = flip(y_circ, 2*circ_r) + 2*circ_r
circ_cy = circ_top - circ_r
circ_cx = FIG_W/2
arrow(ax, (FIG_W/2, circ_arrow_top_y), (circ_cx, circ_top), mutation=15)

# ── Draw Section C: model circle ─────────────────────────────────────────────────
c = Circle((circ_cx, circ_cy), circ_r, facecolor=GOLD, edgecolor=GOLD, zorder=3)
ax.add_patch(c)
ax.text(circ_cx, circ_cy + 0.20, "Deep Learning", ha="center", va="center", fontsize=12.5, fontweight="bold", color=BLACK, zorder=4)
ax.text(circ_cx, circ_cy - 0.02, "Models", ha="center", va="center", fontsize=12.5, fontweight="bold", color=BLACK, zorder=4)
ax.text(circ_cx, circ_cy - 0.28, "(answers each", ha="center", va="center", fontsize=8.5, color=BLACK, zorder=4)
ax.text(circ_cx, circ_cy - 0.44, "window separately)", ha="center", va="center", fontsize=8.5, color=BLACK, zorder=4)

# ── Arrow-only gap: circle -> caption2 ────────────────────────────────────────────
circ_bottom_y = flip(y_arrow_from_circ, 0.35) + 0.35
arrow(ax, (circ_cx, circ_cy - circ_r), (circ_cx, circ_bottom_y), mutation=14)

# ── Caption (text-only) ──────────────────────────────────────────────────────────
out_label_y = flip(y_after_circ_label, 0.55)
ax.text(FIG_W/2, out_label_y + 0.28, "40 separate answers come OUT, one per window",
        fontsize=12.5, color=BLACK, ha="center", fontweight="bold", va="center")

# ── Draw Section D: outputs (fan-out arrows in their own dedicated gap) ─────────
fanout_top_y = flip(y_fanout_gap, 0.55) + 0.55
out_w = 2.5
out_labels = ["Harvesting", "Loading", "Unloading", "Idle"]
out_y = flip(y_out, out_h)
total_out_w = 4*out_w + 3*0.3
out_x0 = FIG_W/2 - total_out_w/2
for i, lab in enumerate(out_labels):
    ox = out_x0 + i*(out_w + 0.3)
    b = FancyBboxPatch((ox, out_y), out_w, out_h,
                        boxstyle="round,pad=0.01,rounding_size=0.05",
                        linewidth=1.2, edgecolor=GOLD, facecolor=WHITE, zorder=3)
    ax.add_patch(b)
    ax.text(ox + out_w/2, out_y + out_h/2, lab, ha="center", va="center", fontsize=12, fontweight="bold", color=BLACK, zorder=4)
    arrow(ax, (FIG_W/2, fanout_top_y), (ox + out_w/2, out_y + out_h), mutation=12)

fig.savefig("outputs/plots/slide8_paired_diagram.png", dpi=300,
            bbox_inches="tight", facecolor=CREAM)
print("Saved -> outputs/plots/slide8_paired_diagram.png")
