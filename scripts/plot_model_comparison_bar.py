import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os
os.makedirs("outputs/plots", exist_ok=True)

CREAM   = "#F5F0E8"
TRACK   = "#E8E2D2"
DARK    = "#2B2822"
GOLD    = "#BF9B2F"
GOLD_TXT= "#8B6914"
GRAY    = "#4A4A45"

# Corrected numbers at seq_len = 20 min (from retrained models, "Loading" fixed)
data = [
    ("Transformer+Image",     92.26),
    ("CrossAttn-BiLSTM",      92.46),
    ("LSTM+Image",            92.87),
    ("Image+GPS Concat",      93.08),
    ("BiLSTM+Image",          93.89),
    ("CrossAttn-Transformer", 94.70),
]

n = len(data)
track_max = 78
XLIM = 108

fig, ax = plt.subplots(figsize=(13, 7.2))
fig.patch.set_facecolor(CREAM)
ax.set_facecolor(CREAM)
ax.set_xlim(0, XLIM)
ax.set_ylim(-0.9, n - 0.4)
ax.axis("off")

bar_h = 0.62

for i, (name, val) in enumerate(data):
    y = n - 1 - i
    is_best = (name == "CrossAttn-Transformer")

    track_fc = "#F3E7C0" if is_best else TRACK
    track_ec = GOLD if is_best else "none"
    ax.add_patch(FancyBboxPatch((0, y - bar_h/2), track_max, bar_h,
        boxstyle="round,pad=0,rounding_size=0.28",
        fc=track_fc, ec=track_ec, lw=1.5 if is_best else 0, zorder=2))

    bar_len = (val - 90) / (96 - 90) * track_max
    bar_len = max(bar_len, 6)
    bar_fc = GOLD if is_best else DARK
    bar_ec = "#1C1710" if is_best else "none"
    ax.add_patch(FancyBboxPatch((0, y - bar_h/2), bar_len, bar_h,
        boxstyle="round,pad=0,rounding_size=0.28",
        fc=bar_fc, ec=bar_ec, lw=1.3 if is_best else 0, zorder=3))

    name_color = GOLD_TXT if is_best else "#1C1710"
    name_weight = "bold" if is_best else "normal"
    ax.text(-2, y, name, ha="right", va="center", fontsize=15,
            color=name_color, fontweight=name_weight)

    txt_color = GOLD_TXT if is_best else GRAY
    val_x = bar_len + 2.5
    ax.text(val_x, y, f"{val:.2f} %", ha="left", va="center",
            fontsize=15, color=txt_color, fontweight="bold" if is_best else "normal")

    if is_best:
        badge_x = track_max + 3
        ax.add_patch(FancyBboxPatch((badge_x, y - 0.28), 11.5, 0.56,
            boxstyle="round,pad=0,rounding_size=0.28",
            fc=GOLD, ec="none", zorder=4))
        ax.text(badge_x + 5.75, y, "★ Best", ha="center", va="center",
                fontsize=13, color="#1C1710", fontweight="bold", zorder=5)

ax.text(0, -0.8,
        "Model accuracies on held-out test data, all vehicle types combined — CrossAttn-Transformer wins",
        ha="left", va="center", fontsize=13.5, color="#1C1710")

plt.subplots_adjust(left=0.22, right=0.98, top=0.98, bottom=0.08)
out = "outputs/plots/model_comparison_bar_v2.png"
fig.savefig(out, dpi=200, facecolor=CREAM)
plt.close()
print(f"Saved -> {out}")
