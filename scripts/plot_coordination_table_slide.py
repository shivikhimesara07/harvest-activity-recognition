import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os
os.makedirs("outputs/plots", exist_ok=True)

fig, ax = plt.subplots(figsize=(16, 9))
fig.patch.set_facecolor("#F5F0E8")
ax.set_facecolor("#F5F0E8")
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

GOLD   = "#C9AA70"
DGOLD  = "#8B6914"
GREEN  = "#3D6B41"
LGREEN = "#EAF2EB"
RED    = "#7B2020"
DARK   = "#1C1710"
GRAY   = "#6B7280"
WHITE  = "#FFFFFF"
CREAM  = "#FAF5EC"
LGOLD  = "#FFF8E8"
AMBER  = "#854F0B"
LAMBER = "#FAEEDA"

def box(ax, x, y, w, h, fc, ec, lw=1.2, radius=0.15):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, zorder=3))

def txt(ax, x, y, s, **kw):
    ax.text(x, y, s, zorder=4, **kw)

# ── Title ──────────────────────────────────────────────────────────────────────
txt(ax, 8, 8.65, "Model 2: What Gets Detected at Each Second",
    ha="center", va="center", fontsize=18, fontweight="bold", color=DARK)

# ── Legend chips (top right) ──────────────────────────────────────────────────
legend_items = [
    ("#185FA5", "#E6F1FB", "Combine ↔ Kart"),
    (AMBER,     LAMBER,    "Kart ↔ Truck"),
    ("#5F5E5A", "#F1EFE8", "No coordination"),
]
lx = 11.5
for col_dark, col_light, label in legend_items:
    box(ax, lx, 8.3, 0.28, 0.22, col_light, col_dark, lw=1, radius=0.05)
    txt(ax, lx + 0.38, 8.42, label, ha="left", va="center", fontsize=9, color=DARK)
    lx += 1.6

# ── Table setup ───────────────────────────────────────────────────────────────
# Columns: Time | Event type | Vehicle A | Vehicle B | Score | Notes
col_x   = [0.25, 2.3,  4.45, 6.6,  8.75, 10.2,  15.75]  # left edges + sentinel
col_w   = [c2 - c1 - 0.08 for c1, c2 in zip(col_x[:-1], col_x[1:])]
headers = ["Time (GPS)", "Event type", "Vehicle A", "Vehicle B", "Score", "Notes"]

# Header row
header_y = 7.85
box(ax, 0.2, header_y - 0.06, 15.6, 0.52, DGOLD, DGOLD, lw=0, radius=0.12)
for i, (hdr, cx) in enumerate(zip(headers, col_x[:-1])):
    txt(ax, cx + col_w[i]/2, header_y + 0.2, hdr,
        ha="center", va="center", fontsize=10, fontweight="bold", color=WHITE)

# ── Row data ──────────────────────────────────────────────────────────────────
rows = [
    # (bg_fc, bg_ec, badge_fc, badge_ec, badge_txt,
    #  time, veh_a, veh_a_sub, veh_b, veh_b_sub, score, score_fc, notes)
    ("#E6F1FB", "#185FA5", "#185FA5", "#185FA5", "Combine → Kart",
     "14:03:22", "Combine C1", "Harvesting  3.1 m/s", "Kart G2", "Loading  3.0 m/s",
     "0.91 ✓", GREEN, "12 m apart, parallel heading"),

    ("#E6F1FB", "#185FA5", "#185FA5", "#185FA5", "Combine → Kart",
     "14:04:01", "Combine C1", "Harvesting  2.9 m/s", "Kart G2", "Loading  2.8 m/s",
     "0.88 ✓", GREEN, "9 m apart, ongoing transfer"),

    (LAMBER, AMBER, AMBER, AMBER, "Kart → Truck",
     "15:17:44", "Kart G2", "Loading  0.1 m/s", "Truck T1", "Loading  0.0 m/s",
     "0.84 ✓", GREEN, "6 m apart, both near-idle"),

    (LAMBER, AMBER, AMBER, AMBER, "Kart → Truck",
     "15:19:10", "Kart G2", "Loading  0.2 m/s", "Truck T1", "Loading  0.0 m/s",
     "0.79 ✓", GREEN, "7 m apart, still unloading"),

    ("#F1EFE8", "#B4B2A9", "#5F5E5A", "#5F5E5A", "No event",
     "14:22:05", "Combine C1", "Harvesting  3.4 m/s", "Kart G2", "Idle  0.0 m/s",
     "0.12 ✗", RED, "210 m apart — not coordinating"),

    ("#F1EFE8", "#B4B2A9", "#5F5E5A", "#5F5E5A", "No event",
     "16:05:30", "Kart G1", "Transporting  8 m/s", "Truck T2", "Idle  0.0 m/s",
     "0.08 ✗", RED, "Kart in transit, not unloading"),
]

row_h   = 0.9
start_y = 7.6

for ri, row in enumerate(rows):
    (bg_fc, bg_ec, b_fc, b_ec, badge,
     time, va, va_sub, vb, vb_sub, score, score_fc, notes) = row
    y = start_y - (ri + 1) * row_h
    mid_y = y + row_h / 2

    # Row background
    box(ax, 0.2, y + 0.04, 15.6, row_h - 0.08, bg_fc, bg_ec, lw=0.7, radius=0.1)

    # Time
    txt(ax, col_x[0] + col_w[0]/2, mid_y + 0.08, time,
        ha="center", va="center", fontsize=9.5, color=DARK,
        fontfamily="monospace", fontweight="bold")

    # Badge (event type)
    bw, bh = col_w[1] - 0.1, 0.3
    bx = col_x[1] + 0.05
    by = mid_y - bh/2
    box(ax, bx, by, bw, bh, b_fc, b_ec, lw=0, radius=0.08)
    txt(ax, bx + bw/2, mid_y, badge,
        ha="center", va="center", fontsize=8.5, fontweight="bold", color=WHITE)

    # Vehicle A
    txt(ax, col_x[2] + col_w[2]/2, mid_y + 0.15, va,
        ha="center", va="center", fontsize=9.5, fontweight="bold", color=DARK)
    txt(ax, col_x[2] + col_w[2]/2, mid_y - 0.15, va_sub,
        ha="center", va="center", fontsize=8, color=GRAY)

    # Vehicle B
    txt(ax, col_x[3] + col_w[3]/2, mid_y + 0.15, vb,
        ha="center", va="center", fontsize=9.5, fontweight="bold", color=DARK)
    txt(ax, col_x[3] + col_w[3]/2, mid_y - 0.15, vb_sub,
        ha="center", va="center", fontsize=8, color=GRAY)

    # Score
    txt(ax, col_x[4] + col_w[4]/2, mid_y, score,
        ha="center", va="center", fontsize=11, fontweight="bold", color=score_fc)

    # Notes
    txt(ax, col_x[5] + 0.05, mid_y, notes,
        ha="left", va="center", fontsize=8.8, color=DARK)

# ── Footer note ───────────────────────────────────────────────────────────────
box(ax, 0.2, 0.1, 15.6, 0.42, LGOLD, GOLD, lw=0.8, radius=0.1)
txt(ax, 8, 0.32, "Score = model output probability (0–1) at that GPS second.  "
    "Threshold = 0.50 for binary detection.  "
    "Kart → Kart / Combine → Combine: not labeled in ground truth — no such coordination exists.",
    ha="center", va="center", fontsize=8.5, color=DGOLD)

plt.tight_layout(pad=0.2)
out = "outputs/plots/slide_coordination_table.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#F5F0E8")
plt.close()
print(f"Saved → {out}")
