#!/usr/bin/env python3
"""
Task A — real continuous coordination EVENTS (time range + lat/lon range),
not single instants. Combine<->Kart events are enriched with Task B's
on-the-go signal, so a combine that was harvesting while unloading gets the
3-way "Unloading + Harvesting + Loading" label instead of just 2.

All events are found by grouping consecutive real (exact-vehicle-ID-linked)
GPS points into continuous runs (gap tolerance 5s, minimum duration 2 min).

Usage:
  python scripts/make_task_a_events_table.py
Output:
  outputs/plots/task_a_events_table.png
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

CREAM = "#F0EBE1"
DARK  = "#1A1A1A"
GOLD  = "#B8934A"
GRAY  = "#5A5A5A"
BLUE_BG  = "#DCE6F0"
BROWN_BG = "#EFE3CC"

df = pd.read_pickle("data/processed/df_full.pkl")


def find_events(link_df, gap_tolerance_s=5, min_duration_s=120):
    link_df = link_df.sort_values("gps_time_ms").reset_index(drop=True)
    events, start = [], 0
    if len(link_df) == 0:
        return events
    for i in range(1, len(link_df)):
        gap = (link_df.gps_time_ms.iloc[i] - link_df.gps_time_ms.iloc[i-1]) / 1000.0
        if gap > gap_tolerance_s:
            events.append((start, i-1)); start = i
    events.append((start, len(link_df)-1))
    out = []
    for s, e in events:
        dur = (link_df.gps_time_ms.iloc[e] - link_df.gps_time_ms.iloc[s]) / 1000.0
        if dur >= min_duration_s:
            out.append(link_df.iloc[s:e+1])
    return out


# ── Combine -> Kart events, enriched with Task B on-the-go ──────────────────────
kart_recv = df[(df.vehicle_type=="Grain Kart") & (df.partner_receiving_from.notna())].copy()
combine_by_idx = df[df.vehicle_type=="Combine"].drop_duplicates("file_idx").set_index("file_idx").vehicle_id

ck_rows = []
for (kart_id, partner_fid), grp in kart_recv.groupby(["vehicle_id","partner_receiving_from"]):
    for ev in find_events(grp):
        combine_id = combine_by_idx.get(partner_fid)
        if combine_id is None: continue
        t0, t1 = ev.gps_time_ms.iloc[0], ev.gps_time_ms.iloc[-1]
        c_rows = df[(df.vehicle_id==combine_id) & (df.gps_time_ms>=t0) & (df.gps_time_ms<=t1)]
        if len(c_rows)==0: continue
        otg_frac = ((c_rows.infield==1)&(c_rows.speed_ms>=0.5)&(c_rows.speed_ms<=4.5)).mean()
        activity = "Unloading + Harvesting + Loading" if otg_frac >= 0.5 else "Unloading + Loading"
        d0, d1 = ev.time_str.iloc[0][:10], ev.time_str.iloc[-1][:10]
        time_str = (f"{d0}  {ev.time_str.iloc[0][11:]} → {ev.time_str.iloc[-1][11:]}" if d0 == d1
                   else f"{ev.time_str.iloc[0]} → {ev.time_str.iloc[-1]}")
        ck_rows.append((
            time_str,
            f"{ev.lat.iloc[0]:.4f} → {ev.lat.iloc[-1]:.4f}",
            f"{ev.lon.iloc[0]:.4f} → {ev.lon.iloc[-1]:.4f}",
            combine_id, kart_id, activity, f"{(t1-t0)/60000:.1f} min",
        ))
ck_rows = sorted(ck_rows, key=lambda r: -float(r[6].split()[0]))[:5]

# ── Kart -> Truck events ──────────────────────────────────────────────────────
truck_recv = df[(df.vehicle_type=="Truck") & (df.partner_receiving_from.notna())].copy()
kart_by_idx = df[df.vehicle_type=="Grain Kart"].drop_duplicates("file_idx").set_index("file_idx").vehicle_id

kt_rows = []
for (truck_id, partner_fid), grp in truck_recv.groupby(["vehicle_id","partner_receiving_from"]):
    for ev in find_events(grp):
        kart_id = kart_by_idx.get(partner_fid)
        if kart_id is None: continue
        t0, t1 = ev.gps_time_ms.iloc[0], ev.gps_time_ms.iloc[-1]
        d0, d1 = ev.time_str.iloc[0][:10], ev.time_str.iloc[-1][:10]
        time_str = (f"{d0}  {ev.time_str.iloc[0][11:]} → {ev.time_str.iloc[-1][11:]}" if d0 == d1
                   else f"{ev.time_str.iloc[0]} → {ev.time_str.iloc[-1]}")
        kt_rows.append((
            time_str,
            f"{ev.lat.iloc[0]:.4f} → {ev.lat.iloc[-1]:.4f}",
            f"{ev.lon.iloc[0]:.4f} → {ev.lon.iloc[-1]:.4f}",
            kart_id, truck_id, "Unloading + Loading", f"{(t1-t0)/60000:.1f} min",
        ))
kt_rows = sorted(kt_rows, key=lambda r: -float(r[6].split()[0]))[:5]

# ── Draw ──────────────────────────────────────────────────────────────────────
headers = ["Date & Time (start → end)", "Lat (start → end)", "Lon (start → end)",
          "Vehicle 1", "Vehicle 2", "Combined activity", "Duration"]
col_w = [0.215, 0.13, 0.14, 0.115, 0.115, 0.175, 0.07]  # sums to 0.96, leaves margin to x=1

fig = plt.figure(figsize=(18.5, 9.5))
fig.patch.set_facecolor(CREAM)
fig.text(0.02, 0.97, "Task A — Real continuous coordination events (time + location range, not single instants)",
        fontsize=15.5, fontweight="bold", color=DARK)
fig.text(0.02, 0.94, "Combine↔Kart activity includes Task B's on-the-go signal — 3-way label when the combine was harvesting AND unloading",
        fontsize=10.5, style="italic", color=GRAY)

ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
col_x = [0.015]
for w in col_w[:-1]: col_x.append(col_x[-1]+w)

top, bot = 0.90, 0.03
n_data_rows = len(ck_rows) + len(kt_rows)
n_rows = n_data_rows + 3  # header + 2 section labels
row_h = (top-bot)/n_rows

ax.add_patch(Rectangle((col_x[0], top-row_h), sum(col_w), row_h, facecolor=DARK))
for cx, cw, h in zip(col_x, col_w, headers):
    ax.text(cx+cw/2, top-row_h/2, h, ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")
y = top - row_h

def section(label, color):
    global y
    y -= row_h*0.75
    ax.add_patch(Rectangle((col_x[0], y), sum(col_w), row_h*0.75, facecolor=color))
    ax.text(col_x[0]+0.01, y+row_h*0.375, label, fontsize=11, fontweight="bold", va="center", color=DARK)

def data_row(row, bg):
    global y
    y -= row_h
    ax.add_patch(Rectangle((col_x[0], y), sum(col_w), row_h, facecolor=bg, edgecolor=GRAY, linewidth=0.3))
    for cx, cw, val in zip(col_x, col_w, row):
        ax.text(cx+cw/2, y+row_h/2, val, ha="center", va="center", fontsize=9.5, color=DARK)

section("Combine ↔ Grain Kart — top 5 longest real events", "#B8934A55")
for r in ck_rows: data_row(r, BROWN_BG)
section("Grain Kart ↔ Truck — top 5 longest real events", "#6B4A0C55")
for r in kt_rows: data_row(r, BLUE_BG)

ax.add_patch(Rectangle((col_x[0], y), sum(col_w), top-row_h-y, fill=False, edgecolor=GOLD, linewidth=1.3))

fig.savefig("outputs/plots/task_a_events_table.png", dpi=300, facecolor=CREAM)
print("Saved -> outputs/plots/task_a_events_table.png")
