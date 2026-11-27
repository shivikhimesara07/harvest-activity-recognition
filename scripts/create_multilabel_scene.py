"""
GPS-style visualization: combine + grain cart moving together.
Matches real app style: vertical crop rows, blue->red speed dots,
red square + orange circle for combine, green diamond for grain cart.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import os

os.makedirs("outputs/plots", exist_ok=True)

W, H = 10, 10
fig, ax = plt.subplots(figsize=(8, 8))
BG = "#C9AA70"
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")

# ── Field: subtle VERTICAL crop row stripes (light/dark alternating) ──────────
for x in np.arange(0, W, 0.25):
    shade = "#C2A265" if int(x / 0.25) % 2 == 0 else "#D1B278"
    ax.axvspan(x, x + 0.15, color=shade, alpha=0.55, zorder=0)

# ── Tracks: S-curved paths moving upward, side by side ───────────────────────
n = 40
t = np.linspace(0, 1, n)

# Combine: moving the full 20 min window (S-curve upward)
cx_all = 3.8 + 0.55 * np.sin(t * np.pi * 1.3)
cy_all = 1.8 + 6.2 * t

# Grain cart: IDLE for first half (clustered at start), then moves with combine
idle_end = 18  # dots 0-17 = idle (clustered), dots 18-39 = moving

# Idle position: grain cart sits still at its starting spot
gx_idle = cx_all[0] + 0.7
gy_idle = cy_all[0]

# Moving phase: parallel to combine from the midpoint onward
gx_move = cx_all[idle_end:] + 0.7
gy_move = cy_all[idle_end:]

# Speed color: blue → red
def speed_color(frac):
    r = int(26  + frac * 178)
    g = int(62  - frac * 45)
    b = int(204 - frac * 187)
    return (max(0,min(255,r))/255,
            max(0,min(255,g))/255,
            max(0,min(255,b))/255)

dot_s = 28

# ── Combine: full track, blue→red ─────────────────────────────────────────────
for i in range(n - 1):
    col = speed_color(i / (n - 1))
    ax.scatter(cx_all[i], cy_all[i], s=dot_s, color=col, zorder=3, edgecolors="none")

# ── Grain cart idle phase: grey clustered dots at start position ──────────────
for i in range(idle_end):
    # slight jitter so they don't all overlap perfectly
    jx = gx_idle + np.random.uniform(-0.06, 0.06)
    jy = gy_idle + np.random.uniform(-0.06, 0.06)
    ax.scatter(jx, jy, s=dot_s, color="#888888", zorder=3, edgecolors="none", alpha=0.7)

# ── Grain cart moving phase: colored dots alongside combine ───────────────────
for i, (gx, gy) in enumerate(zip(gx_move, gy_move)):
    frac = (idle_end + i) / (n - 1)
    col = speed_color(frac)
    ax.scatter(gx, gy, s=dot_s, color=col, zorder=3, edgecolors="none")

# ── "Idle" label over the grey cluster ────────────────────────────────────────
ax.text(gx_idle + 0.5, gy_idle + 0.2, "Idle", color="#555555", fontsize=8,
        ha="center", va="bottom", zorder=11,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="#AAAAAA", linewidth=0.5))

# ── Dashed divider line showing when grain cart starts moving ─────────────────
start_x = cx_all[idle_end]
start_y = cy_all[idle_end]
ax.axhline(y=start_y, xmin=0.0, xmax=1.0, color="#AAAAAA", linewidth=0.8,
           linestyle="--", zorder=2, alpha=0.6)
ax.text(0.3, start_y + 0.12, "Grain cart starts\nmoving here", color="#555555",
        fontsize=7, va="bottom", zorder=11)

# ── Start markers: green circle for combine only ──────────────────────────────
ax.scatter(cx_all[0], cy_all[0], s=160, color="#33DD66", zorder=6,
           edgecolors="white", linewidths=1.2)

# ── Combine current position: red square + orange circle ─────────────────────
ex, ey = cx_all[-1], cy_all[-1]
ring = Circle((ex, ey), 0.38, fill=False, edgecolor="#FF8C00",
              linewidth=3.2, zorder=8)
ax.add_patch(ring)
ax.scatter(ex, ey, s=240, color="#DD1111", marker="s", zorder=9,
           edgecolors="white", linewidths=1.2)

# ── Grain cart current position: green diamond ────────────────────────────────
dx, dy = gx_move[-1], gy_move[-1]
ax.scatter(dx, dy, s=280, color="#22BB44", marker="D", zorder=9,
           edgecolors="white", linewidths=1.2)

# ── Header bar ────────────────────────────────────────────────────────────────
hbar = plt.Rectangle((0, 9.35), W, 0.65, color="#1C1710", zorder=10)
ax.add_patch(hbar)
ax.text(0.22, 9.67, "Combine", color="#D4A030", fontsize=13,
        fontweight="bold", fontfamily="monospace", zorder=11, va="center")
ax.text(5.8, 9.67, "Grain Cart", color="#55CC77", fontsize=13,
        fontweight="bold", fontfamily="monospace", zorder=11, va="center")

# ── Orange circle top-right ───────────────────────────────────────────────────
ax.scatter(9.72, 9.67, s=160, color="#FF8C00", zorder=12,
           edgecolors="white", linewidths=0.8)

# ── Labels at vehicle heads ───────────────────────────────────────────────────
ax.text(ex - 0.6, ey + 0.5, "Combine\n(Harvesting)",
        color="white", fontsize=7.5, va="bottom", ha="center", zorder=11,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#1C1710", alpha=0.8, edgecolor="none"))
ax.text(dx + 0.9, dy + 0.4, "Grain Cart\n(Unloading)",
        color="white", fontsize=7.5, va="bottom", ha="center", zorder=11,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#1C3020", alpha=0.8, edgecolor="none"))

plt.tight_layout(pad=0)
out = "outputs/plots/multilabel_scene.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#BEA06A")
plt.close(fig)
print(f"Saved → {out}")
