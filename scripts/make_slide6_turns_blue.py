#!/usr/bin/env python3
"""
Same exact slide 6/7 image (Combine_45, same field box, same 1,000 GPS
points, same crop) as make_slide6_parallel_rows.py -- the only change is
how the trail is colored: instead of a binary speed-median split, the
row-end turning loops are colored dashed blue and the straight row passes
are colored solid red, based on actual GPS heading change (curvature),
not speed. Nothing else about the image changes.

Usage:
  python scripts/make_slide6_turns_blue.py
Output:
  outputs/plots/slide6_turns_blue.png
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

lat_min, lat_max = 40.75208, 40.75343
lon_min, lon_max = -102.38763, -102.38407
w = df[(df.vehicle_id == "Combine_45") &
       (df.lat >= lat_min) & (df.lat <= lat_max) &
       (df.lon >= lon_min) & (df.lon <= lon_max)].sort_values("ts").reset_index(drop=True)
w = w.iloc[:1000]

track_csv = "/tmp/combine45_parallel.csv"
w[["lat", "lon", "speed_ms"]].to_csv(track_csv, index=False)

hero.render_single(track_csv, "slide6_turns_blue.png", "Combine harvesting",
                    half_m=150, vehicle_label="Combine_45  -  Harvesting",
                    color_by="curvature")
