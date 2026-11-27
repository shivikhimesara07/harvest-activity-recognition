import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os
os.makedirs("outputs/plots", exist_ok=True)

fig, ax = plt.subplots(figsize=(16, 8))
fig.patch.set_facecolor("#F5F0E8")
ax.set_facecolor("#F5F0E8")
ax.set_xlim(0, 16)
ax.set_ylim(0, 8)
ax.axis("off")

GOLD   = "#C9AA70"
DGOLD  = "#8B6914"
GREEN  = "#3D6B41"
LGREEN = "#EAF2EB"
RED    = "#8B2020"
LRED   = "#FAF0F0"
DARK   = "#1C1710"
GRAY   = "#6B7280"
WHITE  = "#FFFFFF"

def box(ax, x, y, w, h, fc, ec, lw=1.5, radius=0.25):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, zorder=3))

def txt(ax, x, y, s, **kw):
    ax.text(x, y, s, zorder=4, **kw)

# ── Title ─────────────────────────────────────────────────────────────────────
txt(ax, 8, 7.6, "A Second Model for a Different Question",
    ha="center", va="center", fontsize=18, fontweight="bold", color=DARK)

# ══════════════════════════════════════════════════════════════════════════════
# LEFT BOX — Model 1
# ══════════════════════════════════════════════════════════════════════════════
box(ax, 0.3, 2.8, 4.8, 4.2, WHITE, GOLD, lw=2)
txt(ax, 2.7, 6.7, "Model 1", ha="center", fontsize=13, fontweight="bold", color=DGOLD)
txt(ax, 2.7, 6.3, "Multi-label activity", ha="center", fontsize=11, color=GRAY)

# per-vehicle rows
for i, (vtype, col, labels) in enumerate([
    ("Combine",    GOLD,  "Harvesting + Idle"),
    ("Grain Cart", GREEN, "Loading + Idle"),
]):
    yy = 5.4 - i * 1.35
    box(ax, 0.6, yy, 1.5, 0.55, col, "none", lw=0)
    txt(ax, 1.35, yy+0.27, vtype, ha="center", va="center",
        fontsize=9, fontweight="bold", color=WHITE)
    txt(ax, 3.0, yy+0.27, f"→  {labels}", ha="left", va="center",
        fontsize=9.5, color=DARK)

txt(ax, 2.7, 3.25, "Answers: what is each vehicle\ndoing in its 20-min window?",
    ha="center", va="center", fontsize=9.5, color=GRAY, style="italic")

# ══════════════════════════════════════════════════════════════════════════════
# MIDDLE — Gap / question
# ══════════════════════════════════════════════════════════════════════════════
# Arrow
ax.annotate("", xy=(8.0, 4.9), xytext=(5.3, 4.9),
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.8), zorder=4)

box(ax, 5.4, 5.5, 5.2, 1.7, "#FFF8E8", GOLD, lw=1.5)
txt(ax, 8.0, 6.75, "But Model 1 can't answer:", ha="center",
    fontsize=11, fontweight="bold", color=DGOLD)
txt(ax, 8.0, 6.3, "Are combine + grain cart working", ha="center",
    fontsize=11, color=DARK)
txt(ax, 8.0, 5.95, "TOGETHER at this exact moment?", ha="center",
    fontsize=11, fontweight="bold", color=RED)
txt(ax, 8.0, 5.6, "(cross-vehicle coordination)", ha="center",
    fontsize=9.5, color=GRAY, style="italic")

ax.annotate("", xy=(10.9, 4.9), xytext=(10.6, 4.9),
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.8), zorder=4)

# ══════════════════════════════════════════════════════════════════════════════
# RIGHT BOX — Model 2
# ══════════════════════════════════════════════════════════════════════════════
box(ax, 11.0, 2.8, 4.7, 4.2, WHITE, GREEN, lw=2)
txt(ax, 13.35, 6.7, "Model 2", ha="center", fontsize=13, fontweight="bold", color=GREEN)
txt(ax, 13.35, 6.3, "Proximity detector", ha="center", fontsize=11, color=GRAY)

# Model 2 question box
box(ax, 11.2, 5.25, 4.3, 0.9, LGREEN, GREEN, lw=1.2)
txt(ax, 13.35, 5.7, "At this 60-second instant:", ha="center",
    fontsize=9, color=GRAY)
txt(ax, 13.35, 5.35, "Combine at harvest speed", ha="center",
    fontsize=9.5, fontweight="bold", color=GREEN)
txt(ax, 13.35, 5.05, "AND within 15 m of grain cart?", ha="center",
    fontsize=9.5, fontweight="bold", color=GREEN)

# How it works
for i, line in enumerate([
    "• Checks every GPS second (not 20-min window)",
    "• Trained on real proximity examples",
    "• Not a hard rule — learned from data",
]):
    txt(ax, 11.3, 4.7 - i*0.38, line, ha="left", va="center",
        fontsize=9.2, color=DARK)

txt(ax, 13.35, 3.25, "Answers: are these two vehicles\ncoordinating right now?",
    ha="center", va="center", fontsize=9.5, color=GRAY, style="italic")

# ══════════════════════════════════════════════════════════════════════════════
# BOTTOM — Result
# ══════════════════════════════════════════════════════════════════════════════
box(ax, 3.5, 0.3, 9.0, 2.1, WHITE, GOLD, lw=1.5)

# Before
box(ax, 3.8, 0.55, 2.8, 1.55, "#FAF5EC", GOLD, lw=1)
txt(ax, 5.2, 1.75, "Before Model 2", ha="center", fontsize=10, color=GRAY)
txt(ax, 5.2, 1.15, "0", ha="center", fontsize=36, fontweight="bold", color=RED)

# Arrow
ax.annotate("", xy=(8.2, 1.3), xytext=(6.8, 1.3),
            arrowprops=dict(arrowstyle="->", color=GOLD, lw=2.5), zorder=4)

# After
box(ax, 8.4, 0.55, 3.8, 1.55, LGREEN, GREEN, lw=1)
txt(ax, 10.3, 1.75, "After Model 2", ha="center", fontsize=10, color=GRAY)
txt(ax, 10.3, 1.15, "36", ha="center", fontsize=36, fontweight="bold", color=GREEN)

txt(ax, 8.0, 0.38,
    "genuine simultaneous harvesting + loading events correctly detected (test set)",
    ha="center", va="center", fontsize=9, color=GRAY, style="italic")

plt.tight_layout(pad=0.3)
out = "outputs/plots/slide11_model2.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#F5F0E8")
plt.close()
print(f"Saved → {out}")
