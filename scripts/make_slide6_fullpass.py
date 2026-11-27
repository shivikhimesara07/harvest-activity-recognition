#!/usr/bin/env python3
"""
Slide 6 example (option A): one real single straight pass, capturing genuine
slowdowns at BOTH ends (turn-exit and turn-entry), not just one end.

Vehicle: Combine_25, 2014-07-11 00:03:43 -> 00:08:03 (260s, 261 real GPS
points). Real speed profile: 0.75 m/s at start (accelerating out of a turn)
-> steady 2.0 m/s cruise (harvesting) -> drops to 0.0 m/s near the end
(slowing into the next turn). Spans ~425m, rendered in a 460x460m crop.

Usage:
  python scripts/make_slide6_fullpass.py
Output:
  outputs/plots/slide6_fullpass_bothends.png
"""
from pathlib import Path
import importlib.util
import pandas as pd

Path("outputs/plots").mkdir(parents=True, exist_ok=True)
Path("/tmp").mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("hero", "scripts/plot_hero_satellite_images.py")
hero = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hero)

df = pd.read_pickle("data/processed/df_full.pkl")
df["ts"] = pd.to_datetime(df["time_str"])

t0 = pd.Timestamp("2014-07-11 00:03:43")
t1 = pd.Timestamp("2014-07-11 00:08:03")
w = df[(df.vehicle_id == "Combine_25") & (df.ts >= t0) & (df.ts <= t1)].sort_values("ts")
print(f"rows: {len(w)}  speed range: {w.speed_ms.min()}-{w.speed_ms.max()}")

track_csv = "/tmp/combine25_bothends.csv"
w[["lat", "lon", "speed_ms"]].to_csv(track_csv, index=False)

hero.render_single(track_csv, "slide6_fullpass_bothends.png", "Combine harvesting",
                    half_m=230, vehicle_label="Combine_25  -  Harvesting")
