#!/usr/bin/env python3
"""
Slide 6 final example: clean parallel-row harvesting pattern for Combine_45
(the real vehicle at this field location -- there is no "Combine_43" in the
dataset, only Grain Kart_43), rendered in the same framed style as the
original figure (lat/lon axes, scale bar, "Image area" label, dashed-blue/
solid-red legend) via plot_hero_satellite_images.render_single.

Speed is binary-split at the track's own midpoint (not a smooth gradient),
so slow row-end turns render as dashed blue and fast straight passes render
as solid red -- matching how render_single already draws hero images
elsewhere in this project.

Vehicle: Combine_45, first 1,000 of 1,788 real GPS points in this field box
(lat 40.75208-40.75343, lon -102.38763--102.38407), dropping the tangled
loop tail. Speed range 1.25-2.0 m/s.

Usage:
  python scripts/make_slide6_parallel_rows.py
Output:
  outputs/plots/slide6_parallel_rows.png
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
print(f"rows: {len(w)}  speed range: {w.speed_ms.min()}-{w.speed_ms.max()}  median: {w.speed_ms.median()}")

track_csv = "/tmp/combine45_parallel.csv"
w[["lat", "lon", "speed_ms"]].to_csv(track_csv, index=False)

hero.render_single(track_csv, "slide6_parallel_rows.png", "Combine harvesting",
                    half_m=150, vehicle_label="Combine_45  -  Harvesting",
                    color_by="curvature",
                    center_override=(40.753425, -102.38585))
