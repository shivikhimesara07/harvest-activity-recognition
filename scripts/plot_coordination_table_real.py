import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
LRED   = "#FFF3F3"
DARK   = "#1C1710"
GRAY   = "#6B7280"
WHITE  = "#FFFFFF"
LBLUE  = "#E6F1FB"
DBLUE  = "#185FA5"
LAMBER = "#FAEEDA"
DAMBER = "#854F0B"
LGRAY  = "#F1EFE8"
DGRAY  = "#5F5E5A"

def box(ax, x, y, w, h, fc, ec, lw=1.2, radius=0.13):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, zorder=3))

def txt(ax, x, y, s, **kw):
    ax.text(x, y, s, zorder=4, **kw)

# ── Title ──────────────────────────────────────────────────────────────────────
txt(ax, 8, 8.65, "Model 2 Output: Real Coordination Events (Per GPS Second)",
    ha="center", va="center", fontsize=17, fontweight="bold", color=DARK)

# ── Legend ────────────────────────────────────────────────────────────────────
for lx, (fc, ec, label) in zip([1.5, 5.8, 10.2], [
    (DBLUE,  DBLUE,  "Combine ↔ Grain Kart"),
    (DAMBER, DAMBER, "Grain Kart ↔ Truck"),
    (DGRAY,  DGRAY,  "No coordination (negative)"),
]):
    box(ax, lx, 8.22, 0.26, 0.2, fc, ec, lw=0, radius=0.04)
    txt(ax, lx + 0.35, 8.33, label, ha="left", va="center", fontsize=9, color=DARK)

# ── Column layout ─────────────────────────────────────────────────────────────
# GPS Time | Vehicle A | Label A | Vehicle B | Label B | Joint Label | Dist | Model 2
COL_X = [0.18, 2.15, 4.05, 5.85, 7.65, 9.45, 11.75, 13.1, 15.82]
HDRS  = ["GPS Time", "Vehicle A", "Activity", "Vehicle B", "Activity",
         "Joint Label\n(Model 1+2)", "Dist (m)", "Model 2\nDetected?"]

header_y = 7.9
box(ax, 0.15, header_y - 0.08, 15.7, 0.58, DGOLD, DGOLD, lw=0, radius=0.12)
for i, hdr in enumerate(HDRS):
    cx = (COL_X[i] + COL_X[i+1]) / 2
    txt(ax, cx, header_y + 0.21, hdr,
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=WHITE,
        linespacing=1.2)

# ── Rows ──────────────────────────────────────────────────────────────────────
# Real data from GPS logs (ground truth labeled seconds)
rows = [
    # section header
    ("SECTION", "Combine ↔ Grain Kart coordination (Harvesting + Loading)", DBLUE),

    # Real: 2014-07-06, Combine_01 + Grain Kart_03, dist ~7m, both at harvest speed
    (LBLUE, DBLUE,
     "20:08:43", "Combine_01", "Harvesting", "Grain Kart_03", "Loading",
     "Harvesting\n+ Loading", "7.1 m", True),
    (LBLUE, DBLUE,
     "20:08:52", "Combine_01", "Harvesting", "Grain Kart_03", "Loading",
     "Harvesting\n+ Loading", "5.8 m", True),

    ("SECTION", "Grain Kart ↔ Truck coordination (Loading + Loading)", DAMBER),

    # Real: 2014-07-09, Grain Kart_19 + Truck_21, both stationary at field edge
    (LAMBER, DAMBER,
     "23:57:36", "Grain Kart_19", "Loading", "Truck_21", "Loading",
     "Loading\n+ Loading", "15.5 m", True),
    (LAMBER, DAMBER,
     "23:57:42", "Grain Kart_19", "Loading", "Truck_21", "Loading",
     "Loading\n+ Loading", "15.5 m", True),

    ("SECTION", "No coordination (negatives — Model 2 correctly outputs 0)", DGRAY),

    # Real: Combine_02 Idle + Grain Kart_03 Loading but 520m apart
    (LGRAY, DGRAY,
     "20:43:11", "Combine_02", "Idle", "Grain Kart_03", "Loading",
     "—", "522 m", False),
    (LGRAY, DGRAY,
     "20:43:13", "Combine_02", "Idle", "Grain Kart_03", "Loading",
     "—", "517 m", False),
]

row_h   = 0.72
start_y = 7.78
ri = 0

for row in rows:
    if row[0] == "SECTION":
        _, label, ec = row
        y = start_y - ri * row_h - 0.12
        box(ax, 0.15, y - 0.04, 15.7, 0.34, ec + "22", ec, lw=0.6, radius=0.08)
        txt(ax, 8, y + 0.13, label, ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=ec)
        ri += 0.55
        continue

    bg_fc, bg_ec, time, va, la, vb, lb, joint, dist, detected = row
    y = start_y - ri * row_h
    mid_y = y - row_h/2 + 0.05

    box(ax, 0.15, y - row_h + 0.06, 15.7, row_h - 0.1, bg_fc, bg_ec, lw=0.7, radius=0.1)

    def cx(col): return (COL_X[col] + COL_X[col+1]) / 2

    # GPS time
    txt(ax, cx(0), mid_y, time, ha="center", va="center",
        fontsize=9, color=DARK, fontfamily="monospace", fontweight="bold")

    # Vehicle A
    txt(ax, cx(1), mid_y, va, ha="center", va="center", fontsize=9, fontweight="bold", color=DARK)

    # Activity A badge
    a_fc = DBLUE if "Combine" in va else DAMBER if "Kart" in va else DGRAY
    a_bg = LBLUE if "Combine" in va else LAMBER if "Kart" in va else LGRAY
    bx2 = COL_X[2] + 0.05; bw2 = COL_X[3] - COL_X[2] - 0.1
    box(ax, bx2, mid_y - 0.14, bw2, 0.28, a_bg, a_fc, lw=0.7, radius=0.07)
    txt(ax, cx(2), mid_y, la, ha="center", va="center", fontsize=8.5, color=a_fc, fontweight="bold")

    # Vehicle B
    txt(ax, cx(3), mid_y, vb, ha="center", va="center", fontsize=9, fontweight="bold", color=DARK)

    # Activity B badge
    b_fc = DBLUE if "Combine" in vb else DAMBER if "Kart" in vb or "Truck" in vb else DGRAY
    b_bg = LBLUE if "Combine" in vb else LAMBER if "Kart" in vb or "Truck" in vb else LGRAY
    bx4 = COL_X[4] + 0.05; bw4 = COL_X[5] - COL_X[4] - 0.1
    box(ax, bx4, mid_y - 0.14, bw4, 0.28, b_bg, b_fc, lw=0.7, radius=0.07)
    txt(ax, cx(4), mid_y, lb, ha="center", va="center", fontsize=8.5, color=b_fc, fontweight="bold")

    # Joint label
    j_fc = DBLUE if detected and "Harv" in joint else DAMBER if detected and "Load\n+ Load" in joint else DGRAY
    j_bg = LBLUE if detected and "Harv" in joint else LAMBER if detected and "Load\n+ Load" in joint else LGRAY
    if detected:
        box(ax, COL_X[5]+0.05, mid_y-0.18, COL_X[6]-COL_X[5]-0.1, 0.36, j_bg, j_fc, lw=1, radius=0.08)
    txt(ax, cx(5), mid_y, joint, ha="center", va="center",
        fontsize=8.5, fontweight="bold", color=j_fc if detected else DGRAY, linespacing=1.2)

    # Distance
    txt(ax, cx(6), mid_y, dist, ha="center", va="center", fontsize=9, color=DARK)

    # Detected?
    if detected:
        box(ax, COL_X[7]+0.1, mid_y-0.16, COL_X[8]-COL_X[7]-0.2, 0.32, LGREEN, GREEN, lw=0.8, radius=0.08)
        txt(ax, cx(7), mid_y, "Yes ✓", ha="center", va="center", fontsize=9.5, fontweight="bold", color=GREEN)
    else:
        box(ax, COL_X[7]+0.1, mid_y-0.16, COL_X[8]-COL_X[7]-0.2, 0.32, LRED, RED, lw=0.8, radius=0.08)
        txt(ax, cx(7), mid_y, "No ✗", ha="center", va="center", fontsize=9.5, fontweight="bold", color=RED)

    ri += 1

# ── Footer ────────────────────────────────────────────────────────────────────
box(ax, 0.15, 0.08, 15.7, 0.4, "#FFF8E8", GOLD, lw=0.8, radius=0.1)
txt(ax, 8, 0.29,
    "Real GPS timestamps from Harvest Ballet 2018 dataset.  "
    "Joint label = Model 1 activity labels for both vehicles, shown only when Model 2 detects coordination.  "
    "Model 2 threshold = 0.50.",
    ha="center", va="center", fontsize=8.2, color=DGOLD)

plt.tight_layout(pad=0.2)
out = "outputs/plots/slide_coordination_table_real.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#F5F0E8")
plt.close()
print(f"Saved → {out}")
