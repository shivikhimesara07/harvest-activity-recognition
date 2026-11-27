import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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
RED    = "#7B2020"
DARK   = "#1C1710"
GRAY   = "#6B7280"
WHITE  = "#FFFFFF"

def box(ax, x, y, w, h, fc, ec, lw=1.5, radius=0.22):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, zorder=3))

def txt(ax, x, y, s, **kw):
    ax.text(x, y, s, zorder=4, **kw)

# ── Title
txt(ax, 8, 7.65, "A Second Model for a Different Question",
    ha="center", va="center", fontsize=18, fontweight="bold", color=DARK)

# ══════════ LEFT — Model 1 ══════════
box(ax, 0.25, 2.6, 4.9, 4.6, WHITE, GOLD, lw=2)
txt(ax, 2.7, 6.9, "Model 1", ha="center", fontsize=13, fontweight="bold", color=DGOLD)
txt(ax, 2.7, 6.5, "Multi-label activity (per vehicle)", ha="center", fontsize=10, color=GRAY)

for i, (vtype, col, labels) in enumerate([
    ("Combine",    GOLD,  "Harvesting + Idle"),
    ("Grain Cart", GREEN, "Loading + Idle"),
]):
    yy = 5.55 - i * 1.35
    box(ax, 0.55, yy, 1.6, 0.58, col, "none", lw=0)
    txt(ax, 1.35, yy+0.29, vtype, ha="center", va="center",
        fontsize=9, fontweight="bold", color=WHITE)
    txt(ax, 3.05, yy+0.29, f"→  {labels}", ha="left", va="center",
        fontsize=9.5, color=DARK)

txt(ax, 2.7, 3.5, "What is each vehicle doing\nin its 20-min window?",
    ha="center", va="center", fontsize=9.5, color=GRAY, style="italic")

box(ax, 0.55, 2.75, 4.3, 0.6, "#FFF3F3", RED, lw=1)
txt(ax, 2.7, 3.05, "Cannot detect cross-vehicle coordination",
    ha="center", va="center", fontsize=9.5, color=RED, fontweight="bold")

# ══════════ ARROW + GAP QUESTION ══════════
ax.annotate("", xy=(7.85, 5.0), xytext=(5.35, 5.0),
            arrowprops=dict(arrowstyle="->", color=DGOLD, lw=2.2), zorder=4)

box(ax, 5.4, 5.5, 5.2, 1.75, "#FFF8E8", GOLD, lw=1.5)
txt(ax, 8.0, 6.95, "But we need to know:", ha="center",
    fontsize=11, fontweight="bold", color=DGOLD)
txt(ax, 8.0, 6.55, "Are combine + grain cart working", ha="center",
    fontsize=11, color=DARK)
txt(ax, 8.0, 6.15, "TOGETHER at this exact moment?", ha="center",
    fontsize=12, fontweight="bold", color=RED)
txt(ax, 8.0, 5.65, "(cross-vehicle coordination — operationally critical)",
    ha="center", fontsize=9, color=GRAY, style="italic")

ax.annotate("", xy=(10.85, 5.0), xytext=(10.55, 5.0),
            arrowprops=dict(arrowstyle="->", color=DGOLD, lw=2.2), zorder=4)

# ══════════ RIGHT — Model 2 ══════════
box(ax, 10.9, 2.6, 4.85, 4.6, WHITE, GREEN, lw=2)
txt(ax, 13.35, 6.9, "Model 2", ha="center", fontsize=13, fontweight="bold", color=GREEN)
txt(ax, 13.35, 6.5, "Proximity detector (per second)", ha="center", fontsize=10, color=GRAY)

box(ax, 11.1, 5.6, 4.45, 1.0, LGREEN, GREEN, lw=1.2)
txt(ax, 13.35, 6.25, "At this 60-second instant:", ha="center", fontsize=9, color=GRAY)
txt(ax, 13.35, 5.95, "Combine at harvest speed", ha="center",
    fontsize=10, fontweight="bold", color=GREEN)
txt(ax, 13.35, 5.68, "AND within 15 m of grain cart?", ha="center",
    fontsize=10, fontweight="bold", color=GREEN)

for i, line in enumerate([
    "• Checks every GPS second (not 20-min window)",
    "• Trained on real proximity-labeled examples",
    "• Not a hard rule — learned from data",
    "• ROC-AUC = 0.955 on test set",
]):
    txt(ax, 11.1, 5.2 - i*0.38, line, ha="left", va="center",
        fontsize=9.2, color=DARK)

txt(ax, 13.35, 2.9, "Answers: are these two specific\nvehicles coordinating right now?",
    ha="center", va="center", fontsize=9.5, color=GRAY, style="italic")

# ══════════ BOTTOM — Results bar ══════════
box(ax, 1.5, 0.2, 13.0, 2.15, WHITE, GOLD, lw=1.5)

# Stat 1 — Model 1 alone
box(ax, 1.8, 0.4, 2.8, 1.7, "#FAF5EC", GOLD, lw=1)
txt(ax, 3.2, 1.75, "Model 1 alone", ha="center", fontsize=9.5, color=GRAY)
txt(ax, 3.2, 1.1, "0", ha="center", fontsize=38, fontweight="bold", color=RED)
txt(ax, 3.2, 0.52, "events detected", ha="center", fontsize=8.5, color=GRAY)

ax.annotate("", xy=(6.5, 1.3), xytext=(4.8, 1.3),
            arrowprops=dict(arrowstyle="->", color=GOLD, lw=2.5), zorder=4)
txt(ax, 5.65, 1.55, "+ Model 2", ha="center", fontsize=9, color=DGOLD, fontweight="bold")

# Stat 2 — Detected
box(ax, 6.7, 0.4, 3.0, 1.7, LGREEN, GREEN, lw=1)
txt(ax, 8.2, 1.75, "Correctly detected", ha="center", fontsize=9.5, color=GRAY)
txt(ax, 8.2, 1.05, "190", ha="center", fontsize=38, fontweight="bold", color=GREEN)
txt(ax, 8.2, 0.52, "of 242 true events", ha="center", fontsize=8.5, color=GRAY)

# Stat 3 — Recall
box(ax, 9.9, 0.4, 2.2, 1.7, "#EAF2EB", GREEN, lw=1)
txt(ax, 11.0, 1.75, "Recall", ha="center", fontsize=9.5, color=GRAY)
txt(ax, 11.0, 1.05, "78.5%", ha="center", fontsize=28, fontweight="bold", color=GREEN)
txt(ax, 11.0, 0.52, "on test set", ha="center", fontsize=8.5, color=GRAY)

# Stat 4 — AUC
box(ax, 12.3, 0.4, 1.95, 1.7, "#EAF2EB", GREEN, lw=1)
txt(ax, 13.28, 1.75, "ROC-AUC", ha="center", fontsize=9.5, color=GRAY)
txt(ax, 13.28, 1.05, "0.955", ha="center", fontsize=28, fontweight="bold", color=GREEN)
txt(ax, 13.28, 0.52, "on test set", ha="center", fontsize=8.5, color=GRAY)

plt.tight_layout(pad=0.3)
out = "outputs/plots/slide11_model2_v2.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#F5F0E8")
plt.close()
print(f"Saved → {out}")
