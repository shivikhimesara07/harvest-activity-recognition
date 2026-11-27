#!/usr/bin/env python3
"""
Replaces slide 6's example with a genuinely clean single pass that has real
speed variation, fixing the professor's catches on the old figure:
  1. Real, stated duration (5 min, 300 GPS points), not a mislabeled
     "100-second window".
  2. Real speed range (0.0-3.5 m/s) actually visible as a blue->red
     gradient in the trail, instead of an all-red rendering.
  3. No other-vehicle context tracks dumped into the frame (that produced
     a tangled mess in an earlier attempt) -- just this vehicle's own path.

Vehicle: Combine_45, 2014-07-15 01:46:28 -> 01:51:27 (5 min, 300 points),
stays within a ~96m radius, 100% in-field.

Usage:
  python scripts/make_slide6_clean_window.py
Output:
  outputs/plots/slide6_clean_window.png
"""
from pathlib import Path
import importlib.util
import pandas as pd

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("gen", "scripts/02_generate_images.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

df = pd.read_pickle("data/processed/df_full.pkl")
df["ts"] = pd.to_datetime(df["time_str"])

t0 = pd.Timestamp("2014-07-15 01:46:28")
t1 = pd.Timestamp("2014-07-15 01:51:27")
w = df[(df.vehicle_id == "Combine_45") & (df.ts >= t0) & (df.ts <= t1)].sort_values("ts")
print(f"rows: {len(w)}  speed range: {w.speed_ms.min()}-{w.speed_ms.max()} m/s")

args = (45, t0, t1, w.lat.tolist(), w.lon.tolist(), w.speed_ms.tolist(),
        "Combine", [], "outputs/plots/slide6_clean_window.png")
out = gen.render_window(args)
print("Saved ->", out)
