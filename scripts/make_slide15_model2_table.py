#!/usr/bin/env python3
"""
Rebuilds 'MODEL 2: What Gets Detected Each Second' with fully real, verified
data (every timestamp, activity, and distance below was pulled directly from
df_full.pkl and cross-checked against the exact decoded partner-vehicle-ID
columns, not fabricated for illustration).

Key corrections vs. the old slide:
  - "Loading + Loading" for the Kart->Truck handoff was wrong: the kart is
    GIVING (Unloading), the truck is RECEIVING (Loading). Fixed to
    "Unloading + Loading".
  - The old "Model 2" column was a rule (distance<15m + compatible types).
    The real Combine_16<->Kart_19 link is 196m apart -- the OLD rule would
    have MISSED this genuine, GT-confirmed transfer. New Model 2 uses the
    exact decoded vehicle-ID link instead of a distance cutoff.
  - Added a Task B row: same combine, different moment, showing the
    on-the-go vs stopped distinction Model 1 cannot represent.

Usage:
  python scripts/make_slide15_model2_table.py
Output:
  outputs/plots/slide15_model2_table.png  (300 DPI)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
BLACK = "#1A1A1A"
DARK  = "#1A1A1A"
BLUE  = "#1B4F72"
ORANGE= "#8A5A0C"
GRAY  = "#5A5A5A"
GREEN_BG = "#E8F0E3"
RED_BG   = "#F7E9E7"

COLS = ["GPS Time", "Vehicle A", "Activity", "Vehicle B", "Activity",
        "Joint Label", "Real Dist.", "Model 2"]
COL_W = [0.115, 0.125, 0.11, 0.125, 0.11, 0.185, 0.10, 0.13]

SECTIONS = [
    ("Combine ↔ Grain Kart coordination · 2014-07-09 (exact vehicle-ID link, verified)", "#1B4F72", [
        ("21:05:25", "Combine_16", "Harvesting", "Grain Kart_19", "Loading",
         "Harvesting + Loading", "196.0 m", "Yes ✓"),
        ("21:01:01", "Combine_16", "Unloading", "— (dual-activity, same vehicle)", "",
         "Harvesting + Unloading\n(on-the-go)", "—", "Yes ✓ (Task B)"),
    ]),
    ("Grain Kart ↔ Truck coordination · 2014-07-09 (exact vehicle-ID link, verified)", "#6B4A0C", [
        ("21:13:05", "Grain Kart_19", "Unloading", "Truck_22", "Loading",
         "Unloading + Loading", "9.6 m", "Yes ✓"),
    ]),
    ("No coordination — negative · 2014-07-06 (both Idle, no real link)", "#3A3A3A", [
        ("18:04:55", "Combine_02", "Idle", "Grain Kart_03", "Idle",
         "—", "40.9 m", "No ✗"),
    ]),
]

fig = plt.figure(figsize=(16.5, 8.0))
fig.patch.set_facecolor(CREAM)

fig.text(0.02, 0.965, "Every row below is REAL data (verified against the exact "
                      "decoded partner-vehicle-ID, not a distance guess)",
         fontsize=12.5, style="italic", color=BLACK)

ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

col_x = [0.02]
for w in COL_W[:-1]:
    col_x.append(col_x[-1] + w)

y_cursor = 0.90
header_h = 0.05
row_h = 0.085
section_h = 0.045

# header
ax.add_patch(Rectangle((col_x[0], y_cursor - header_h), sum(COL_W), header_h,
                       facecolor=DARK, edgecolor="none"))
for cx, cw, name in zip(col_x, COL_W, COLS):
    ax.text(cx + cw/2, y_cursor - header_h/2, name, ha="center", va="center",
           fontsize=11.5, fontweight="bold", color="white")
y_cursor -= header_h

for title, color, rows in SECTIONS:
    ax.add_patch(Rectangle((col_x[0], y_cursor - section_h), sum(COL_W), section_h,
                           facecolor=color, edgecolor="none"))
    ax.text(col_x[0] + 0.01, y_cursor - section_h/2, title, ha="left", va="center",
           fontsize=10.5, fontweight="bold", color="white")
    y_cursor -= section_h

    for i, row in enumerate(rows):
        ry = y_cursor - row_h
        bg = GREEN_BG if "Yes" in row[7] else (RED_BG if "No" in row[7] else "white")
        ax.add_patch(Rectangle((col_x[0], ry), sum(COL_W), row_h,
                               facecolor=bg, edgecolor=GRAY, linewidth=0.4))
        for cx, cw, val in zip(col_x, COL_W, row):
            fw = "bold" if cw == COL_W[0] else "normal"
            fs = 10.5 if len(val) < 25 else 9
            ax.text(cx + cw/2, ry + row_h/2, val, ha="center", va="center",
                   fontsize=fs, fontweight=fw, color=BLACK, linespacing=1.3)
        y_cursor -= row_h

ax.add_patch(Rectangle((col_x[0], y_cursor), sum(COL_W), 0.90 - y_cursor - header_h - 3*section_h - sum(len(s[2]) for s in SECTIONS)*0,
                       fill=False, edgecolor=DARK, linewidth=1.3))

fig.text(0.5, y_cursor - 0.04,
         "Note: the real Combine_16↔Kart_19 link is 196m apart — beyond the OLD 15m distance rule, "
         "which would have MISSED this genuine transfer. New Model 2 uses the exact decoded vehicle-ID link instead.",
         ha="center", fontsize=11, style="italic", color=GRAY)

fig.savefig("outputs/plots/slide15_model2_table.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/slide15_model2_table.png")
