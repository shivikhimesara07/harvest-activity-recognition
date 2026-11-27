"""
Script 06 — Activity Recognition Video Generator
=================================================
Generates one MP4 per field/location showing all vehicles moving across
that field over time, coloured by activity.

Field detection: clusters in-field GPS points spatially using DBSCAN
to find distinct field locations automatically.

Usage:
    python scripts/06_generate_activity_video.py
    python scripts/06_generate_activity_video.py --zoom 17 --stride_sec 30 --size_px 768
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import cv2
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pyproj import Transformer
import contextily as cx
from datetime import datetime, timezone
from sklearn.cluster import DBSCAN
from rich.console import Console
from rich.progress import track

console = Console()

# ── Colours & markers ────────────────────────────────────────────────────────
VEHICLE_COLORS = {
    "Combine":    "#FF8C00",
    "Truck":      "#1E90FF",
    "Grain Kart": "#32CD32",
    "Grain Cart": "#32CD32",
    "Unknown":    "#AAAAAA",
}
VEHICLE_MARKERS = {
    "Combine":    "*",
    "Truck":      "^",
    "Grain Kart": "D",
    "Grain Cart": "D",
    "Unknown":    "o",
}
ACTIVITY_COLORS = {
    "Harvesting":       "#28A745",
    "Loading":        "#FFC107",
    "Transporting":     "#17A2B8",
    "Idle":             "#6C757D",
    "Field_Entry_Exit": "#DC3545",
    "Unknown":          "#AAAAAA",
}

def hex_to_mpl(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16)/255 for i in (0, 2, 4))

_tr = None
def get_tr():
    global _tr
    if _tr is None:
        _tr = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    return _tr


# ── Field detection ───────────────────────────────────────────────────────────

def detect_fields(df: pd.DataFrame, eps_m: float = 200.0, min_samples: int = 50):
    """
    Use DBSCAN on in-field GPS points (UTM coords) to find distinct fields.
    Returns df with 'field_id' column (-1 = noise/off-field).
    """
    console.print("[cyan]Detecting field locations with DBSCAN...[/cyan]")
    df = df.copy()
    df["field_id"] = -1

    in_field = df[df["infield"] == 1].copy()
    if len(in_field) == 0:
        console.print("  [yellow]No in-field points found — using all points as one field[/yellow]")
        df["field_id"] = 0
        return df

    coords = in_field[["utm_x", "utm_y"]].values
    db = DBSCAN(eps=eps_m, min_samples=min_samples, n_jobs=-1).fit(coords)
    labels = db.labels_

    df.loc[in_field.index, "field_id"] = labels

    n_fields = len(set(labels)) - (1 if -1 in labels else 0)
    console.print(f"  Found {n_fields} distinct field(s)")
    for fid in sorted(set(labels)):
        if fid >= 0:
            cnt = (labels == fid).sum()
            console.print(f"    Field {fid}: {cnt:,} in-field GPS points")

    return df


def get_field_extent(df_field: pd.DataFrame, margin_m: float = 100.0):
    """Compute fixed bounding box for a field."""
    if "x3857" in df_field.columns:
        all_x = df_field["x3857"].values
        all_y = df_field["y3857"].values
    else:
        tr = get_tr()
        all_x, all_y = tr.transform(df_field["lon"].values, df_field["lat"].values)

    x_c = (all_x.min() + all_x.max()) / 2
    y_c = (all_y.min() + all_y.max()) / 2
    span = max(all_x.max()-all_x.min(), all_y.max()-all_y.min(), 100) + 2*margin_m
    half = span / 2
    return x_c-half, x_c+half, y_c-half, y_c+half


def fetch_basemap(minx, maxx, miny, maxy, zoom):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        img_rgb, extent = cx.bounds2img(
            minx, miny, maxx, maxy,
            zoom=zoom,
            source=cx.providers.Esri.WorldImagery,
        )
    if img_rgb.shape[-1] == 4:
        img_rgb = img_rgb[:,:,:3]
    return img_rgb, extent


# ── Frame rendering ───────────────────────────────────────────────────────────

def render_frame(df_window, activity_map, basemap, extent,
                 t_start, t_end, trail_df=None, size_px=768):
    tr = get_tr()
    fig, ax = plt.subplots(figsize=(8, 8), dpi=size_px//8)
    fig.patch.set_facecolor("black")
    ax.imshow(basemap, extent=extent, origin="upper", aspect="auto")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=0.91, bottom=0)
    span = extent[1] - extent[0]

    # Draw faded trail
    if trail_df is not None and len(trail_df):
        for vid, tdf in trail_df.groupby("vehicle_id"):
            if len(tdf) < 2:
                continue
            activity = activity_map.get(str(vid), "Unknown")
            color = hex_to_mpl(ACTIVITY_COLORS.get(activity, "#AAAAAA"))
            if "x3857" in tdf.columns:
                xs, ys = tdf["x3857"].values, tdf["y3857"].values
            else:
                xs, ys = tr.transform(tdf["lon"].values, tdf["lat"].values)
            n = len(xs)
            for i in range(1, n):
                alpha = 0.1 + 0.65*(i/n)
                ax.plot(xs[i-1:i+1], ys[i-1:i+1], color=color,
                        linewidth=1.8, alpha=alpha, zorder=2)
            if n >= 2:
                dx, dy = xs[-1]-xs[-2], ys[-1]-ys[-2]
                if abs(dx)+abs(dy) > 0.5:
                    ax.annotate("", xy=(xs[-1], ys[-1]),
                        xytext=(xs[-1]-dx*2, ys[-1]-dy*2),
                        arrowprops=dict(arrowstyle="-|>", color=color,
                                        lw=2, mutation_scale=18), zorder=4)

    # Draw current vehicle positions
    if len(df_window):
        for vid, gdf in df_window.groupby("vehicle_id"):
            vtype    = gdf["vehicle_type"].iloc[0]
            activity = activity_map.get(str(vid), "Unknown")
            color    = hex_to_mpl(ACTIVITY_COLORS.get(activity, "#AAAAAA"))
            marker   = VEHICLE_MARKERS.get(vtype, "o")
            msize    = {"Combine":400,"Truck":300,"Grain Kart":280}.get(vtype, 200)

            if "x3857" in gdf.columns:
                px = float(np.clip(gdf["x3857"].median(), extent[0], extent[1]))
                py = float(np.clip(gdf["y3857"].median(), extent[2], extent[3]))
            else:
                xs, ys = tr.transform(gdf["lon"].values, gdf["lat"].values)
                px = float(np.clip(np.median(xs), extent[0], extent[1]))
                py = float(np.clip(np.median(ys), extent[2], extent[3]))

            ax.scatter(px, py, s=msize*1.8, c=["white"], marker=marker, zorder=5, alpha=0.35)
            ax.scatter(px, py, s=msize, c=[color], marker=marker,
                       edgecolors="white", linewidths=2, zorder=6)
            ax.text(px, py + span*0.032, f"{vtype}\n{activity}",
                    color="white", fontsize=6.5, ha="center", va="bottom",
                    fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc=color,
                              ec="white", alpha=0.85, lw=0.7))

    # Legend
    act_handles = [
        mpatches.Patch(facecolor=hex_to_mpl(c), edgecolor="white", label=act, linewidth=0.5)
        for act, c in ACTIVITY_COLORS.items() if act != "Unknown"
    ]
    shape_handles = [
        Line2D([0],[0], marker=m, color="w", markerfacecolor="white",
               markersize=7, label=vt, linestyle="None")
        for vt, m in VEHICLE_MARKERS.items() if vt not in ("Unknown","Grain Cart")
    ]
    leg1 = ax.legend(handles=act_handles, loc="lower left", fontsize=6.5,
                     framealpha=0.8, facecolor="black", labelcolor="white",
                     title="Activity", title_fontsize=7)
    leg1.get_title().set_color("white")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=shape_handles, loc="lower right", fontsize=6.5,
                     framealpha=0.8, facecolor="black", labelcolor="white",
                     title="Vehicle", title_fontsize=7)
    leg2.get_title().set_color("white")

    # Title
    try:
        ts = datetime.fromtimestamp(t_start, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        te = datetime.fromtimestamp(t_end,   tz=timezone.utc).strftime("%H:%M:%S")
    except Exception:
        ts, te = str(t_start), str(t_end)
    n_active = df_window["vehicle_id"].nunique() if len(df_window) else 0
    ax.set_title(
        f"Field Activity  |  {n_active} vehicle(s)  |  {ts} → {te} UTC",
        fontsize=9, color="white", fontweight="bold",
        backgroundcolor="#000000CC", pad=5,
    )

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    frame = frame.reshape(h_px, w_px, 3)
    plt.close(fig)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


# ── Per-field video generation ────────────────────────────────────────────────

def generate_field_video(df_field, field_id, out_path, act_feat,
                         window_sec=60, stride_sec=30, trail_sec=120,
                         fps=4, zoom=17, size_px=768):
    console.print(f"\n[cyan]Generating video for Field {field_id}[/cyan]")
    console.print(f"  GPS points: {len(df_field):,} | "
                  f"vehicles: {df_field['vehicle_id'].nunique()} | "
                  f"time span: {(df_field['time_sec'].max()-df_field['time_sec'].min())/3600:.1f}h")

    minx, maxx, miny, maxy = get_field_extent(df_field)
    console.print(f"  Fetching basemap (zoom={zoom})...")
    try:
        basemap, extent = fetch_basemap(minx, maxx, miny, maxy, zoom)
    except Exception as e:
        console.print(f"  [red]Basemap failed: {e}[/red]")
        return False, []

    # Include nearby vehicles (trucks transporting to/from field) in video
    # by expanding the time range but keeping the spatial extent fixed
    t_min = int(df_field["time_sec"].min())
    t_max = int(df_field["time_sec"].max())

    # Load full df to also show off-field vehicles near this field
    full_pkl = Path("data/processed/df_full.pkl")
    if full_pkl.exists():
        df_all = pd.read_pickle(full_pkl)
        # Filter to same time range
        df_context = df_all[
            (df_all["time_sec"] >= t_min) &
            (df_all["time_sec"] <= t_max)
        ].copy()
    else:
        df_context = df_field.copy()

    if "x3857" not in df_context.columns:
        from src.data.mat_loader import add_web_mercator
        df_context = add_web_mercator(df_context)

    # Build activity lookup: {(vehicle_id, window_t) → activity}
    act_lookup = {}
    if len(act_feat):
        for _, row in act_feat.iterrows():
            vid = str(row.get("vehicle_id",""))
            st  = int(row.get("start_time", 0))
            act = row.get("activity_name","Unknown")
            act_lookup[(vid, st)] = act

    def get_activity_map(t, vids):
        result = {}
        for vid in vids:
            best_act, best_dist = "Unknown", 9999999
            for (v, st), act in act_lookup.items():
                if v == str(vid):
                    dist = abs(st - t)
                    if dist < best_dist:
                        best_dist, best_act = dist, act
            result[str(vid)] = best_act
        return result

    time_arr = df_context.sort_values("time_sec")["time_sec"].values
    df_sorted = df_context.sort_values("time_sec").reset_index(drop=True)

    frames = []
    frame_timestamps = []
    t = t_min

    console.print(f"  Rendering frames (stride={stride_sec}s)...")
    total_steps = max(1, (t_max - t_min - window_sec) // stride_sec)

    for _ in track(range(total_steps), description="  Frames..."):
        if t + window_sec > t_max:
            break

        lo = int(np.searchsorted(time_arr, t))
        hi = int(np.searchsorted(time_arr, t + window_sec))
        tlo = int(np.searchsorted(time_arr, t - trail_sec))

        df_window = df_sorted.iloc[lo:hi]
        df_trail  = df_sorted.iloc[tlo:hi]

        if len(df_window) == 0:
            t += stride_sec
            continue

        activity_map = get_activity_map(t, df_window["vehicle_id"].unique())

        frame = render_frame(
            df_window, activity_map, basemap, extent,
            t, t + window_sec,
            trail_df=df_trail,
            size_px=size_px,
        )
        frames.append(frame)
        frame_timestamps.append(t)
        t += stride_sec

    if not frames:
        console.print("  [yellow]No frames generated[/yellow]")
        return False, []

    console.print(f"  Encoding {len(frames)} frames at {fps} fps...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()

    duration = len(frames) / fps
    console.print(f"  [green]✓ Saved: {out_path}  ({len(frames)} frames, {duration:.1f}s video)[/green]")
    return True, frame_timestamps


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    df_path = Path("data/processed/df_full.pkl")
    if not df_path.exists():
        console.print("[red]Run script 01 first: data/processed/df_full.pkl not found[/red]")
        return

    df = pd.read_pickle(df_path)

    if "utm_x" not in df.columns or "utm_y" not in df.columns:
        console.print("[yellow]UTM coords not found — recomputing...[/yellow]")
        from src.data.mat_loader import add_utm_coords
        df = add_utm_coords(df)

    if "x3857" not in df.columns:
        from src.data.mat_loader import add_web_mercator
        df = add_web_mercator(df)

    # Detect fields
    df = detect_fields(df, eps_m=args.field_eps_m, min_samples=50)

    field_ids = sorted([f for f in df["field_id"].unique() if f >= 0])
    console.print(f"\nGenerating videos for {len(field_ids)} field(s): {field_ids}")

    # Load activity features
    feat_path = Path("data/processed/activity_features.csv")
    act_feat = pd.read_csv(feat_path) if feat_path.exists() else pd.DataFrame()

    out_dir = Path("outputs/activity_videos")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for fid in field_ids:
        df_field = df[df["field_id"] == fid].copy()

        # Also include vehicles that are off-field but near this field's time window
        t_min = int(df_field["time_sec"].min())
        t_max = int(df_field["time_sec"].max())
        lat_c  = df_field["lat"].median()
        lon_c  = df_field["lon"].median()

        out_path = out_dir / f"field_{fid:02d}_lat{lat_c:.3f}_lon{lon_c:.3f}.mp4"

        # Filter features to this field's time range
        if len(act_feat) and "start_time" in act_feat.columns:
            day_feat = act_feat[
                (act_feat["start_time"] >= t_min) &
                (act_feat["start_time"] <= t_max)
            ]
        else:
            day_feat = act_feat

        ok, timestamps = generate_field_video(
            df_field, fid, out_path, day_feat,
            window_sec=args.window_sec,
            stride_sec=args.stride_sec,
            trail_sec=args.trail_sec,
            fps=args.fps,
            zoom=args.zoom,
            size_px=args.size_px,
        )
        if ok:
            summary.append({
                "field_id": fid,
                "lat_center": round(lat_c, 4),
                "lon_center": round(lon_c, 4),
                "n_points": len(df_field),
                "n_frames": len(timestamps),
                "video_path": str(out_path),
            })

    # Save summary CSV for Streamlit to read
    if summary:
        pd.DataFrame(summary).to_csv(out_dir / "video_index.csv", index=False)
        console.print(f"\n[bold green]Done! {len(summary)} video(s) saved to {out_dir}/[/bold green]")
        console.print("Launch Streamlit: streamlit run streamlit_app/app.py")
    else:
        console.print("[yellow]No videos generated.[/yellow]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate per-field activity videos")
    parser.add_argument("--window_sec",   type=int,   default=60,    help="Window size in seconds")
    parser.add_argument("--stride_sec",   type=int,   default=30,    help="Stride between frames")
    parser.add_argument("--trail_sec",    type=int,   default=120,   help="Trail history in seconds")
    parser.add_argument("--fps",          type=int,   default=4,     help="Default FPS for saved video")
    parser.add_argument("--zoom",         type=int,   default=17,    help="Satellite tile zoom level")
    parser.add_argument("--size_px",      type=int,   default=768,   help="Frame size in pixels")
    parser.add_argument("--field_eps_m",  type=float, default=200.0, help="DBSCAN epsilon in meters for field detection")
    main(parser.parse_args())
