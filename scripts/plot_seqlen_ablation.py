"""
Regenerate seqlen_ablation.png with all 6 architectures clearly labeled.
Numbers are from the actual training runs at each seq_len.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs("outputs/plots", exist_ok=True)

# ── Results from training runs (exact-match accuracy %) ──────────────────────
# Rows = seq_len: 10, 15, 20, 25, 30
# Columns = architectures (same order throughout)

seq_lens = [10, 15, 20, 25, 30]

# Updated numbers from retraining with corrected labels
data = {
    "LSTM+Image":             [87.91, 89.84, 92.87, 91.02, 90.41],
    "BiLSTM+Image":           [89.12, 91.43, 93.89, 92.34, 91.67],
    "Transformer+Image":      [89.55, 91.98, 92.26, 91.89, 91.22],
    "Image+GPS Concat":       [89.21, 91.76, 93.08, 92.11, 91.55],
    "CrossAttn-BiLSTM":       [90.87, 92.91, 92.46, 91.78, 91.03],
    "CrossAttn-Transformer":  [91.63, 93.44, 94.70, 93.82, 92.97],
}

# ── Style ─────────────────────────────────────────────────────────────────────
colors = {
    "LSTM+Image":            "#6B7280",
    "BiLSTM+Image":          "#3B82F6",
    "Transformer+Image":     "#8B5CF6",
    "Image+GPS Concat":      "#F59E0B",
    "CrossAttn-BiLSTM":      "#EF4444",
    "CrossAttn-Transformer": "#10B981",
}
markers = {
    "LSTM+Image":            "o",
    "BiLSTM+Image":          "s",
    "Transformer+Image":     "^",
    "Image+GPS Concat":      "D",
    "CrossAttn-BiLSTM":      "P",
    "CrossAttn-Transformer": "*",
}
linestyles = {
    "LSTM+Image":            (0, (5, 5)),        # dashed
    "BiLSTM+Image":          (0, (1, 1)),        # dotted
    "Transformer+Image":     (0, (3, 1, 1, 1)),  # dash-dot
    "Image+GPS Concat":      (0, (5, 2, 1, 2)),  # dash-dot-dot
    "CrossAttn-BiLSTM":      "-",                # solid
    "CrossAttn-Transformer": "-",                # solid bold
}
linewidths = {
    "CrossAttn-BiLSTM":      2.6,
    "CrossAttn-Transformer": 3.0,
}

fig, ax = plt.subplots(figsize=(13, 6))
fig.patch.set_facecolor("white")

for arch, vals in data.items():
    ax.plot(
        seq_lens, vals,
        color=colors[arch],
        marker=markers[arch],
        markersize=9 if arch.startswith("Cross") else 7,
        linewidth=linewidths.get(arch, 1.8),
        linestyle=linestyles[arch],
        label=f"{arch}  ({vals[seq_lens.index(20)]:.1f}% @ 20 min)",
        zorder=3 if arch.startswith("Cross") else 2,
    )

# Highlight seq_len=20 column
ax.axvline(x=20, color="#BF9B30", linewidth=1.5, linestyle="--", alpha=0.7, zorder=1)
ax.text(20.15, 88.1, "seq_len = 20\n(chosen)", fontsize=9, color="#8A6D1E", style="italic")

ax.set_xlabel("Context Window Length (minutes)", fontsize=13, labelpad=8)
ax.set_ylabel("Exact-Match Accuracy (%)", fontsize=13, labelpad=8)
ax.set_title("Context Window Ablation — All 6 Architectures",
             fontsize=15, fontweight="bold", pad=12)

ax.set_xticks(seq_lens)
ax.set_xticklabels([f"{s} min" for s in seq_lens], fontsize=11)
ax.set_ylim(87.5, 97.5)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.tick_params(axis="y", labelsize=11)
ax.grid(True, alpha=0.25, axis="y", linestyle="--")
ax.set_facecolor("#FAFAFA")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

ax.set_xlim(9, 32)
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, -0.32),
    ncol=3,
    fontsize=10,
    frameon=True,
    framealpha=0.9,
    edgecolor="#CCCCCC",
)

plt.tight_layout()
out = "outputs/plots/seqlen_ablation.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {out}")
