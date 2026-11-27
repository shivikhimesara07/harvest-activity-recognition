#!/usr/bin/env python3
"""
Per-second inter-vehicle geometry, aggregated per 60 s window.

WHY
  feature_engineering.py computes proximity from each vehicle's MEAN position
  over the window, against the mean position of every other vehicle, and calls
  anything within 200 m "nearby". A grain cart that pulls alongside for 20 s of
  a 60 s window is averaged away, and speed similarity is diluted across every
  vehicle in a 200 m radius. A transfer IS that brief alongside-and-matching
  manoeuvre, so the existing features describe it only weakly.

  This script computes distances at every GPS second using the UTM coordinates
  already in df_full, keeps the nearest vehicle OF EACH TYPE separately, and
  summarises the window by closest approach and dwell time rather than by an
  average. Those are the quantities that physically distinguish a transfer:
  how close did they actually get, for how long, and were they moving together.

FEATURES per window, for T in {combine, kart, truck}:
  min_dist_T        closest approach to any vehicle of type T during the window
  p10_dist_T        10th percentile distance (robust version of the above)
  frac_within_20_T  fraction of the window spent within 20 m of a type-T vehicle
  frac_within_50_T  same at 50 m
  dspeed_near_T     mean |speed difference| to the nearest type-T vehicle
  dbear_near_T      mean heading difference to the nearest type-T vehicle
  closing_T         mean rate of change of distance (negative = approaching)
plus min_dist_any / frac_within_20_any over all other vehicles.

Output keys (file_idx, t_start_ms) so it merges onto activity_features.csv.

Usage:
  python scripts/20_build_pair_features.py
Output:
  data/processed/pair_features.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

RAW_PKL = "data/processed/df_full.pkl"
FEATS_CSV = "data/processed/activity_features.csv"
OUT = "data/processed/pair_features.csv"
WINDOW_MS = 60_000
TYPES = {"Combine": "combine", "Grain Kart": "kart", "Truck": "truck"}


def main():
    print("=" * 70)
    print("  PER-SECOND INTER-VEHICLE GEOMETRY → per-window features")
    print("=" * 70)
    df = pd.read_pickle(RAW_PKL)
    need = ["file_idx", "vehicle_type", "gps_time_ms", "utm_x", "utm_y",
            "speed_ms", "bearing_deg"]
    df = df[need].dropna(subset=["utm_x", "utm_y"]).copy()
    df["sec"] = (df.gps_time_ms // 1000).astype("int64")
    print(f"  GPS rows {len(df):,}   seconds {df.sec.nunique():,}")

    # one row per (vehicle, second): several samples can share a second
    g = df.groupby(["file_idx", "sec"], sort=False).agg(
        vtype=("vehicle_type", "first"), x=("utm_x", "mean"), y=("utm_y", "mean"),
        spd=("speed_ms", "mean"), brg=("bearing_deg", "mean")).reset_index()
    print(f"  vehicle-seconds {len(g):,}")

    cols = {}
    for t in TYPES.values():
        for p in ["min_dist", "d_near", "dspd_near", "dbrg_near", "w20", "w50"]:
            cols[f"{p}_{t}"] = np.full(len(g), np.nan, dtype=np.float32)
    cols["min_dist_any"] = np.full(len(g), np.nan, dtype=np.float32)

    pos = {k: i for i, k in enumerate(zip(g.file_idx.values, g.sec.values))}
    tcode = g.vtype.map(TYPES).values
    xs, ys, sp, br = g.x.values, g.y.values, g.spd.values, g.brg.values
    fid = g.file_idx.values

    # per second: pairwise distances among vehicles present
    order = np.argsort(g.sec.values, kind="stable")
    sec_sorted = g.sec.values[order]
    bounds = np.flatnonzero(np.diff(sec_sorted)) + 1
    groups = np.split(order, bounds)
    print(f"  distinct seconds to process: {len(groups):,}")

    for n, idx in enumerate(groups):
        if len(idx) < 2:
            continue
        X, Y = xs[idx], ys[idx]
        d = np.hypot(X[:, None] - X[None, :], Y[:, None] - Y[None, :])
        np.fill_diagonal(d, np.inf)
        cols["min_dist_any"][idx] = d.min(1)
        tc = tcode[idx]
        for t in TYPES.values():
            m = tc == t
            if not m.any():
                continue
            dt = d[:, m]
            j = dt.argmin(1)
            dmin = dt[np.arange(len(idx)), j]
            src = np.flatnonzero(m)[j]
            cols[f"min_dist_{t}"][idx] = dmin
            cols[f"dspd_near_{t}"][idx] = np.abs(sp[idx] - sp[idx[src]])
            bd = np.abs(br[idx] - br[idx[src]])
            cols[f"dbrg_near_{t}"][idx] = np.where(bd > 180, 360 - bd, bd)
            cols[f"w20_{t}"][idx] = (dmin < 20).astype(np.float32)
            cols[f"w50_{t}"][idx] = (dmin < 50).astype(np.float32)
        if n % 20000 == 0:
            print(f"    {n:,}/{len(groups):,}")

    for k, v in cols.items():
        g[k] = v

    # ── aggregate vehicle-seconds onto the 60 s windows ──────────────────
    w = pd.read_csv(FEATS_CSV)[["file_idx", "t_start_ms"]].copy()
    w["sec0"] = (w.t_start_ms // 1000).astype("int64")
    g = g.sort_values(["file_idx", "sec"])

    out = {c: [] for c in ["file_idx", "t_start_ms"]}
    agg_names = []
    for t in TYPES.values():
        agg_names += [f"min_dist_{t}", f"p10_dist_{t}", f"frac_within_20_{t}",
                      f"frac_within_50_{t}", f"dspeed_near_{t}", f"dbear_near_{t}",
                      f"closing_{t}"]
    agg_names += ["min_dist_any", "frac_within_20_any"]
    for a in agg_names:
        out[a] = []

    by_file = {k: v.reset_index(drop=True) for k, v in g.groupby("file_idx")}
    FAR = 5000.0
    for fi, s0 in zip(w.file_idx.values, w.sec0.values):
        sub = by_file.get(fi)
        out["file_idx"].append(fi)
        out["t_start_ms"].append(s0 * 1000)
        if sub is None:
            for a in agg_names:
                out[a].append(FAR if "dist" in a else 0.0)
            continue
        lo = np.searchsorted(sub.sec.values, s0)
        hi = np.searchsorted(sub.sec.values, s0 + WINDOW_MS // 1000)
        seg = sub.iloc[lo:hi]
        if len(seg) == 0:
            for a in agg_names:
                out[a].append(FAR if "dist" in a else 0.0)
            continue
        for t in TYPES.values():
            d = seg[f"min_dist_{t}"].values.astype(float)
            ok = np.isfinite(d)
            if ok.sum() == 0:
                out[f"min_dist_{t}"].append(FAR)
                out[f"p10_dist_{t}"].append(FAR)
                out[f"frac_within_20_{t}"].append(0.0)
                out[f"frac_within_50_{t}"].append(0.0)
                out[f"dspeed_near_{t}"].append(0.0)
                out[f"dbear_near_{t}"].append(0.0)
                out[f"closing_{t}"].append(0.0)
                continue
            dv = d[ok]
            out[f"min_dist_{t}"].append(float(dv.min()))
            out[f"p10_dist_{t}"].append(float(np.percentile(dv, 10)))
            out[f"frac_within_20_{t}"].append(float(np.nanmean(seg[f"w20_{t}"].values[ok])))
            out[f"frac_within_50_{t}"].append(float(np.nanmean(seg[f"w50_{t}"].values[ok])))
            out[f"dspeed_near_{t}"].append(float(np.nanmean(seg[f"dspd_near_{t}"].values[ok])))
            out[f"dbear_near_{t}"].append(float(np.nanmean(seg[f"dbrg_near_{t}"].values[ok])))
            out[f"closing_{t}"].append(float(np.mean(np.diff(dv))) if len(dv) > 1 else 0.0)
        da = seg["min_dist_any"].values.astype(float)
        ok = np.isfinite(da)
        out["min_dist_any"].append(float(da[ok].min()) if ok.any() else FAR)
        out["frac_within_20_any"].append(float((da[ok] < 20).mean()) if ok.any() else 0.0)

    res = pd.DataFrame(out)
    res.to_csv(OUT, index=False)
    print(f"\n  saved → {OUT}   {res.shape}")
    print(res[["min_dist_kart", "frac_within_20_kart", "min_dist_truck",
               "frac_within_20_truck"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
