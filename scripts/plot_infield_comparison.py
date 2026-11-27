import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os
os.makedirs("outputs/plots", exist_ok=True)

fig, ax = plt.subplots(figsize=(14, 5.6))
fig.patch.set_facecolor("#F5F0E8")
ax.set_facecolor("#F5F0E8")
ax.set_xlim(0, 14)
ax.set_ylim(0, 5.6)
ax.axis("off")

CREAM  = "#F5F0E8"
GOLD   = "#C9AA70"
DGOLD  = "#8B6914"
GREEN  = "#3D6B41"
LGREEN = "#EAF2EB"
DARK   = "#1C1710"
GRAY   = "#6B7280"
WHITE  = "#FFFFFF"

def box(x, y, w, h, fc, ec, lw=1.5, radius=0.18):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, zorder=3))

def txt(x, y, s, **kw):
    ax.text(x, y, s, zorder=4, **kw)

# ── Left card: Rule-based baseline ──────────────────────────────────────────
box(0.3, 0.55, 6.3, 4.6, WHITE, GOLD, lw=2)
txt(3.45, 4.75, "Rule-based baseline", ha="center", fontsize=15, fontweight="bold", color=DGOLD)
txt(3.45, 4.32, "Zhang et al., 2017", ha="center", fontsize=10.5, color=GRAY, style="italic")

txt(3.45, 3.35, "96.5%", ha="center", va="center", fontsize=54, fontweight="bold", color=DGOLD)
txt(3.45, 2.65, "harvesting accuracy", ha="center", fontsize=11, color=DARK)

box(0.6, 0.85, 5.7, 1.45, "#FFF3F3", "#B5453F", lw=1)
txt(3.45, 1.95, "Requires pre-drawn field-boundary", ha="center",
    fontsize=10, color="#7B2020", fontweight="bold")
txt(3.45, 1.62, "polygons for every new field", ha="center",
    fontsize=10, color="#7B2020", fontweight="bold")
txt(3.45, 1.15, "Rule: vehicle = combine AND in-field AND", ha="center", fontsize=9, color=GRAY)
txt(3.45, 0.90, "speed in harvesting range", ha="center", fontsize=9, color=GRAY)

# ── Right card: our model ────────────────────────────────────────────────────
box(6.9, 0.55, 6.8, 4.6, LGREEN, GREEN, lw=2)
txt(10.3, 4.75, "Our model", ha="center", fontsize=15, fontweight="bold", color=GREEN)
txt(10.3, 4.32, "Dual-head CNN (ResNet-18 backbone)", ha="center", fontsize=10.5, color=GRAY, style="italic")

txt(10.3, 3.35, "93.5%", ha="center", va="center", fontsize=54, fontweight="bold", color=GREEN)
txt(10.3, 2.65, "in-field accuracy", ha="center", fontsize=11, color=DARK)

box(7.2, 0.85, 6.2, 1.45, WHITE, GREEN, lw=1)
txt(10.3, 1.95, "Learned directly from satellite imagery", ha="center",
    fontsize=10, color=GREEN, fontweight="bold")
txt(10.3, 1.62, "— no field boundaries needed", ha="center",
    fontsize=10, color=GREEN, fontweight="bold")
txt(10.3, 1.15, "Tested on fields never seen during training", ha="center", fontsize=9, color=GRAY)
txt(10.3, 0.90, "(held-out vehicle sequences, same protocol as Model 1)", ha="center", fontsize=9, color=GRAY)

plt.tight_layout(pad=0.2)
out = "outputs/plots/infield_comparison_v2.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=CREAM)
plt.close()
print(f"Saved → {out}")
