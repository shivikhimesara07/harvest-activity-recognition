#!/usr/bin/env python3
"""
STEP 2 — Generate satellite images from GPS windows.

Each 256×256 image shows:
  - Real satellite aerial photo (Esri World Imagery) of the Colorado wheat field
  - Vehicle GPS track for a 60-second window drawn on top
  - Vehicle CENTRED in the image (bounding box always centered on this vehicle)
  - Speed-coloured trail: BLUE=slow → YELLOW → RED=fast
  - Direction arrows showing heading
  - Other active vehicles shown as thin lines (context)

Vehicle markers (so human and model can distinguish types):
  Combine    → hollow orange circle   (⭕ orange ring, no fill)
  Truck      → solid blue triangle    (▲ blue filled)
  Grain Kart → solid green diamond    (◆ green filled)

Usage:
  python scripts/02_generate_images.py                        # all ~28k windows
  python scripts/02_generate_images.py --max_windows 500     # quick test
  python scripts/02_generate_images.py --skip_existing        # resume after interrupt
"""
import sys, os, math, time, io, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import urllib.request
import multiprocessing as mp

try:
    import mercantile
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "mercantile", "-q"])
    import mercantile

# ── Directories ───────────────────────────────────────────────────────────────
IMG_DIR   = Path("data/images")
CACHE_DIR = Path("data/tile_cache")   # satellite tiles cached — never re-downloaded
IMG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Settings ──────────────────────────────────────────────────────────────────
ZOOM      = 17          # ~0.9 m/pixel — field rows clearly visible
IMG_SIZE  = 256
HALF_M    = 150.0       # bounding box half-width → 300m × 300m per image
EARTH_R   = 6_371_000.0
HEADERS   = {"User-Agent": "Mozilla/5.0 (HarvestIntel Research)"}

WINDOW_SEC = 60
STRIDE_SEC = 30
GPS_PER_MS = 1.0 / 1000.0

# Vehicle marker styles — matches Figure 1 of paper exactly
# Combine = hollow orange circle, Truck = solid blue triangle, Grain Kart = solid green diamond
VEHICLE_STYLES = {
    "Combine":    {"color": (255, 140,   0), "fill": False, "shape": "circle",   "size": 14, "width": 3},
    "Truck":      {"color": (30,  100, 255), "fill": True,  "shape": "triangle", "size": 13, "width": 2},
    "Grain Kart": {"color": (50,  205,  50), "fill": True,  "shape": "diamond",  "size": 11, "width": 2},
    "Grain Cart": {"color": (50,  205,  50), "fill": True,  "shape": "diamond",  "size": 11, "width": 2},
    "Unknown":    {"color": (200, 200, 200), "fill": True,  "shape": "circle",   "size":  8, "width": 2},
}

# Tile sources (tried in order)
TILE_SOURCES = [
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
    "https://mt0.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
    "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}",
]
ACTIVE_TILE_URL = None   # set after connectivity check


# ═══════════════════════════════════════════════════════════════════════════════
# GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════════

def metres_to_deg(m, lat_ref):
    ld  = m / EARTH_R * (180 / math.pi)
    lod = m / (EARTH_R * math.cos(math.radians(lat_ref))) * (180 / math.pi)
    return ld, lod


def ll_to_world_px(lat, lon, zoom):
    """Lat/lon → world pixel coordinates (not tile-relative)."""
    n = 2 ** zoom
    px = (lon + 180) / 360 * n * 256
    py = ((1 - math.log(math.tan(math.radians(lat)) +
           1 / math.cos(math.radians(lat))) / math.pi) / 2) * n * 256
    return px, py


# ═══════════════════════════════════════════════════════════════════════════════
# TILE FETCHING
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_tile(z, x, y):
    """Fetch one satellite tile. Uses disk cache."""
    cache = CACHE_DIR / f"{z}_{x}_{y}.jpg"
    if cache.exists():
        try:
            return Image.open(str(cache)).convert("RGB")
        except Exception:
            cache.unlink(missing_ok=True)
    url = ACTIVE_TILE_URL.format(z=z, x=x, y=y)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=12) as r:
                data = r.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.save(str(cache), "JPEG", quality=88)
            return img
        except Exception:
            if attempt < 2:
                time.sleep(0.5)
    return Image.new("RGB", (256, 256), (70, 70, 70))   # grey fallback


def build_satellite_bg(lat_c, lon_c, half_m, zoom):
    """Fetch and stitch tiles covering the bounding box."""
    half_lat, half_lon = metres_to_deg(half_m, lat_c)
    tiles = list(mercantile.tiles(
        lon_c - half_lon, lat_c - half_lat,
        lon_c + half_lon, lat_c + half_lat,
        zooms=zoom))
    if not tiles:
        return Image.new("RGB", (256, 256), (50, 50, 50)), 0, 0
    xs = [t.x for t in tiles]; ys = [t.y for t in tiles]
    x0, y0 = min(xs), min(ys)
    canvas = Image.new("RGB", ((max(xs)-x0+1)*256, (max(ys)-y0+1)*256))
    for t in tiles:
        canvas.paste(fetch_tile(t.z, t.x, t.y),
                     ((t.x-x0)*256, (t.y-y0)*256))
    return canvas, x0, y0


# ═══════════════════════════════════════════════════════════════════════════════
# MARKER DRAWING
# ═══════════════════════════════════════════════════════════════════════════════

def draw_marker(draw, cx, cy, style, alpha=255):
    """Draw vehicle-type marker at (cx, cy) — matches paper Figure 1."""
    r       = style["size"]
    lw      = style.get("width", 2)
    color   = style["color"] + (alpha,)
    white   = (255, 255, 255, alpha)
    fill    = color if style["fill"] else None
    outline = color

    if style["shape"] == "circle":
        # Hollow circle with white inner ring for contrast (like paper figure)
        draw.ellipse([cx-r-1, cy-r-1, cx+r+1, cy+r+1],
                     fill=None, outline=white, width=1)
        draw.ellipse([cx-r, cy-r, cx+r, cy+r],
                     fill=None, outline=outline, width=lw)

    elif style["shape"] == "triangle":
        pts = [(cx, cy-r), (cx-r, cy+r), (cx+r, cy+r)]
        draw.polygon(pts, fill=fill, outline=white)
        draw.polygon(pts, fill=fill, outline=outline)

    elif style["shape"] == "diamond":
        pts = [(cx, cy-r), (cx+r, cy), (cx, cy+r), (cx-r, cy)]
        draw.polygon(pts, fill=fill, outline=white)
        draw.polygon(pts, fill=fill, outline=outline)


def speed_rgba(norm):
    """Blue (slow) → yellow → red (fast)."""
    n = float(np.clip(norm, 0, 1))
    if n < 0.5:
        return (int(n*2*255), int(n*2*200), 255, 210)
    else:
        return (255, int((1-n)*2*200), 0, 210)


# ═══════════════════════════════════════════════════════════════════════════════
# RENDER ONE WINDOW
# ═══════════════════════════════════════════════════════════════════════════════

def render_window(args):
    """
    Render one 60-second GPS window as a satellite image.
    The target vehicle is CENTRED in the image.
    """
    (fi, t_start, t_end,
     lats, lons, speeds, vtype,
     others,          # list of (lats, lons, vtype) for other vehicles
     out_path) = args

    lats   = np.array(lats,   dtype=np.float64)
    lons   = np.array(lons,   dtype=np.float64)
    speeds = np.array(speeds, dtype=np.float32)
    if len(lats) < 5:
        return None

    # Centre of image = median position of this vehicle
    lat_c = float(np.median(lats))
    lon_c = float(np.median(lons))

    # Build satellite background
    try:
        bg, tx0, ty0 = build_satellite_bg(lat_c, lon_c, HALF_M, ZOOM)
    except Exception:
        bg = Image.new("RGB", (512, 512), (50, 50, 50)); tx0 = ty0 = 0

    # Crop to exact bbox centred on vehicle
    half_lat, half_lon = metres_to_deg(HALF_M, lat_c)

    def ll_to_canvas(la, lo):
        wx, wy = ll_to_world_px(la, lo, ZOOM)
        return wx - tx0*256, wy - ty0*256

    tl_x, tl_y = ll_to_canvas(lat_c + half_lat, lon_c - half_lon)
    br_x, br_y = ll_to_canvas(lat_c - half_lat, lon_c + half_lon)
    tl_x = max(0, int(tl_x)); tl_y = max(0, int(tl_y))
    br_x = min(bg.width,  int(br_x)+1)
    br_y = min(bg.height, int(br_y)+1)
    if br_x <= tl_x or br_y <= tl_y:
        tl_x, tl_y, br_x, br_y = 0, 0, min(bg.width,512), min(bg.height,512)

    crop_w = max(br_x - tl_x, 1)
    crop_h = max(br_y - tl_y, 1)
    sat = bg.crop((tl_x, tl_y, br_x, br_y)).resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    draw = ImageDraw.Draw(sat, "RGBA")

    def to_px(la, lo):
        cx, cy = ll_to_canvas(la, lo)
        ix = np.clip((cx - tl_x) / crop_w * IMG_SIZE, 0, IMG_SIZE-1)
        iy = np.clip((cy - tl_y) / crop_h * IMG_SIZE, 0, IMG_SIZE-1)
        return float(ix), float(iy)

    # ── Other vehicles (context) — faint trail + small marker ────────────────
    for o_lats, o_lons, o_vtype in others:
        o_style = VEHICLE_STYLES.get(o_vtype, VEHICLE_STYLES["Unknown"])
        o_px    = [to_px(la, lo) for la, lo in zip(o_lats, o_lons)]
        for i in range(1, len(o_px)):
            draw.line([o_px[i-1], o_px[i]], fill=o_style["color"]+(70,), width=1)
        if o_px:
            mid = len(o_px) // 2
            mx, my = o_px[mid]
            draw_marker(draw, mx, my,
                        {**o_style, "size": max(4, o_style["size"]-5)},
                        alpha=140)

    # ── Main vehicle GPS trail (blue=slow → red=fast, matching paper figure) ──
    spd_n   = (speeds - speeds.min()) / (speeds.max() - speeds.min() + 1e-6)
    px_list = [to_px(la, lo) for la, lo in zip(lats, lons)]

    for i in range(1, len(px_list)):
        draw.line([px_list[i-1], px_list[i]], fill=speed_rgba(spd_n[i]), width=3)

    # ── Vehicle-type marker at image CENTRE (vehicle is always centred) ───────
    # The image is built centred on the vehicle's median position, so the
    # marker sits at (IMG_SIZE//2, IMG_SIZE//2) — matching paper Figure 1.
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    style  = VEHICLE_STYLES.get(vtype, VEHICLE_STYLES["Unknown"])
    draw_marker(draw, cx, cy, style, alpha=255)

    # ── Label: vehicle type in top-left, coloured text on dark band ──────────
    draw.rectangle([0, 0, IMG_SIZE, 20], fill=(0, 0, 0, 150))
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/liberation/LiberationSans-Bold.ttf", 11)
        except Exception:
            font = ImageFont.load_default()
    draw.text((4, 3), vtype, fill=style["color"] + (255,), font=font)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sat.save(str(out_path), "PNG")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def check_connectivity():
    """Find a working satellite tile server using real field coordinates."""
    global ACTIVE_TILE_URL
    # Use real tile from the Colorado wheat field area
    test_z, test_y, test_x = 17, 49300, 28327
    print("\nChecking satellite tile server access...")
    for url_template in TILE_SOURCES:
        url = url_template.format(z=test_z, x=test_x, y=test_y)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=10) as r:
                data = r.read()
            img = Image.open(io.BytesIO(data))
            if img.size[0] >= 100:
                ACTIVE_TILE_URL = url_template
                print(f"  ✓ Connected: {url_template[:60]}")
                # Save test tile so user can visually verify
                test_tile = IMG_DIR / "test_tile_field_view.png"
                img.save(str(test_tile))
                print(f"  ✓ Test tile saved → {test_tile}")
                print(f"    Open this file — it should show Colorado wheat fields from above.")
                return True
        except Exception as e:
            print(f"  ✗ {url_template[:55]}: {str(e)[:40]}")
    return False


def generate_all(df_windows, df_gps, n_workers=4, max_windows=0, skip_existing=True):
    print(f"\nGrouping {len(df_gps):,} GPS points by vehicle...")
    by_file = {fi: grp.sort_values("gps_time_ms")
               for fi, grp in df_gps.groupby("file_idx")}

    rows = df_windows.copy()
    if max_windows > 0:
        rows = rows.sample(n=min(max_windows, len(rows)), random_state=42)
    rows = rows.reset_index(drop=True)

    tasks, meta = [], []
    for _, row in rows.iterrows():
        fi     = int(row.file_idx)
        ts     = float(row.t_start_ms)
        te     = float(row.t_end_ms)
        vtype  = str(row.vehicle_type)
        fname  = f"f{fi:02d}_t{int(ts):015d}.png"
        out    = IMG_DIR / fname

        if skip_existing and out.exists() and out.stat().st_size > 500:
            meta.append(_meta(row, fname)); continue

        grp = by_file.get(fi)
        if grp is None: continue
        sub = grp[(grp.gps_time_ms >= ts) & (grp.gps_time_ms < te)]
        if len(sub) < 5: continue

        # Other vehicles active in same window
        others = []
        for fi2, g2 in by_file.items():
            if fi2 == fi: continue
            o = g2[(g2.gps_time_ms >= ts) & (g2.gps_time_ms < te)]
            if len(o) >= 3:
                others.append((o["lat"].tolist(), o["lon"].tolist(),
                                str(o["vehicle_type"].iloc[0])))

        tasks.append((fi, ts, te,
                      sub["lat"].tolist(), sub["lon"].tolist(),
                      sub["speed_ms"].tolist(), vtype,
                      others, str(out)))
        meta.append(_meta(row, fname))

    already = len(rows) - len(tasks)
    print(f"  {already:,} already exist, rendering {len(tasks):,} new images")
    print(f"  Workers: {n_workers}  |  Tile cache: {CACHE_DIR}/")

    if tasks:
        t0 = time.time()
        ctx = mp.get_context("fork")
        with ctx.Pool(n_workers) as pool:
            done = 0
            for _ in pool.imap_unordered(render_window, tasks, chunksize=20):
                done += 1
                if done % 200 == 0 or done == len(tasks):
                    elapsed = time.time()-t0; rate=done/max(elapsed,0.1)
                    print(f"    {done:>5}/{len(tasks)}  "
                          f"{rate:.1f} img/s  "
                          f"~{(len(tasks)-done)/max(rate,0.1)/60:.1f} min left")
        print(f"  Done in {(time.time()-t0)/60:.1f} min")

    df_labels = pd.DataFrame(meta)
    df_labels = df_labels[df_labels.filename.apply(
        lambda f: (IMG_DIR/f).exists())].reset_index(drop=True)
    df_labels.to_csv(str(IMG_DIR/"labels.csv"), index=False)
    print(f"\n  ✓ {len(df_labels):,} images → {IMG_DIR}/")
    print(f"  ✓ labels.csv saved")
    return df_labels


def _meta(row, fname):
    return {
        "filename":       fname,
        "file_idx":       int(row.file_idx),
        "t_start_ms":     float(row.t_start_ms),
        "t_end_ms":       float(row.t_end_ms),
        "activity_label": int(row.activity_label),
        "activity_name":  row.activity_name,
        "infield":        int(float(row.infield_ratio) >= 0.5),
        "vehicle_type":   row.vehicle_type,
    }


def main(args):
    print("="*60)
    print("  STEP 2 — SATELLITE IMAGE GENERATION")
    print("  GPS windows → real aerial imagery + track overlay")
    print("="*60)
    print("""
  What each image shows:
    - Real satellite photo of Colorado wheat field (300m × 300m)
    - Vehicle GPS track: BLUE=slow, YELLOW=medium, RED=fast
    - Green dot   = start of 60-second window
    - Red square  = end of 60-second window
    - Combine     = hollow ORANGE circle     (distinguishes from others)
    - Truck       = solid BLUE triangle      (road vehicles)
    - Grain Kart  = solid GREEN diamond      (field support vehicle)
    - Other vehicles shown as faint lines (context)
    - Vehicle is always centred in the image
    """)

    for f in ["data/processed/df_full.pkl",
              "data/processed/activity_features.csv"]:
        if not Path(f).exists():
            print(f"ERROR: {f} missing. Run step 1 first: python scripts/01_load_and_preprocess.py")
            sys.exit(1)

    ok = check_connectivity()
    if not ok:
        print("""
  No satellite tile source accessible from this server.
  Your server's network blocks external tile APIs.

  To fix this, either:
  1. Run from a machine with open internet (your laptop or a cloud VM)
  2. Pre-download tiles to data/tile_cache/ then copy to the GPU server

  Pre-download command (run on machine with internet):
    pip install mercantile requests
    python -c "
    import mercantile, requests, time
    from pathlib import Path
    Path('data/tile_cache').mkdir(exist_ok=True)
    tiles = list(mercantile.tiles(-102.4, 40.5, -101.9, 40.8, zooms=17))
    print(f'Downloading {len(tiles)} tiles...')
    for i, t in enumerate(tiles):
        p = Path(f'data/tile_cache/17_{t.x}_{t.y}.jpg')
        if p.exists(): continue
        r = requests.get(f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/17/{t.y}/{t.x}', headers={'User-Agent':'Mozilla/5.0'}, timeout=10)
        p.write_bytes(r.content)
        if i % 100 == 0: print(f'  {i}/{len(tiles)}')
        time.sleep(0.05)
    print('Done — copy data/tile_cache/ to your GPU server')
    "
        """)
        sys.exit(0)

    df_gps     = pd.read_pickle("data/processed/df_full.pkl")
    df_windows = pd.read_csv("data/processed/activity_features.csv")
    print(f"\n  GPS points: {len(df_gps):,}  |  Windows: {len(df_windows):,}")

    if args.needed_only:
        # Same training-mask filter as 08_train_multiarch.py — Harvesting is
        # heuristic-only, Loading/Unloading/Idle are GT-derived. Skips
        # rendering the ~60% of windows that never enter training.
        mask = (
            ((df_windows.activity_name == "Harvesting") &
                 (df_windows.is_combine == 1) & (df_windows.infield_ratio > 0.8) &
                 (df_windows.speed_mean > 0.045) & (df_windows.speed_mean < 5.0)) |
            ((df_windows.activity_name == "Loading")   & (df_windows.gt_ratio > 0)) |
            ((df_windows.activity_name == "Unloading") & (df_windows.gt_ratio > 0)) |
            ((df_windows.activity_name == "Idle")      & (df_windows.gt_ratio > 0.3))
        )
        df_windows = df_windows[mask].reset_index(drop=True)
        print(f"  --needed_only: filtered to {len(df_windows):,} training windows")

    df_labels = generate_all(
        df_windows, df_gps,
        n_workers    = args.workers,
        max_windows  = args.max_windows,
        skip_existing= not args.no_skip,
    )

    print(f"\n  Activity: {df_labels.activity_name.value_counts().to_dict()}")
    print(f"  In-field: {df_labels.infield.value_counts().to_dict()}")
    print(f"  Vehicle types: {df_labels.vehicle_type.value_counts().to_dict()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate satellite GPS images")
    p.add_argument("--max_windows", type=int, default=0,
                   help="Max images (0=all ~28k)")
    p.add_argument("--workers",     type=int, default=4,
                   help="Parallel download workers")
    p.add_argument("--no_skip",     action="store_true",
                   help="Re-render images that already exist")
    p.add_argument("--needed_only", action="store_true",
                   help="Only render windows that survive the training-mask "
                        "filter (~11k instead of ~28k) — much faster for "
                        "local/laptop runs where network fetch is the bottleneck")
    main(p.parse_args())
