#!/usr/bin/env python3
"""
STEP 11 — Qualitative sanity check on UNLABELED 2018 data.

IMPORTANT: 2018 has NO manually-verified ground truth (confirmed by checking
the dataset's own readme.md — only 2014 has a "_ManuallyLabeled" folder /
"_ref" MAT files). This script therefore does NOT compute accuracy. It only
runs the trained CrossAttn_Transformer model on real, unseen 2018 GPS tracks
and saves the predicted labels + satellite images for visual inspection.

Use this to sanity-check that predictions look physically reasonable on a
year/farm setup the model never trained on — NOT as an accuracy benchmark.

Expects three raw CKT GPS .txt files placed at:
  data_2018_test/combine.txt
  data_2018_test/kart.txt
  data_2018_test/truck.txt

(these are 2018-07-11 files for combine "p&e 8240", grain kart "p&e 290",
and truck "p&e maroon Kenworth" — chosen because their GPS timestamps
overlap 17:28:59-19:09:23, giving genuine multi-vehicle proximity context)

Usage:
  python scripts/11_test_on_2018.py
"""
import sys, json, math, io, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from sklearn.preprocessing import StandardScaler
from PIL import Image, ImageDraw, ImageFont
import urllib.request
import mercantile

from src.utils.gpu_utils import get_device, set_seeds
from src.data.feature_engineering import FEATURE_COLS, extract_window_features

set_seeds(42)
device = get_device()

GPS_FEATURES = [c for c in FEATURE_COLS if c != "infield_ratio"]
N_GPS = len(GPS_FEATURES)
IMG_FEAT_DIM = 512
ACT_NAMES = ["Harvesting", "Unloading", "Idle"]
SEQ_LEN = 20
THRESH = 0.40

IN_DIR  = Path("data_2018_test")
OUT_DIR = Path("outputs/test_2018")
IMG_DIR = OUT_DIR / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

ZOOM, IMG_SIZE, HALF_M = 17, 256, 150.0
EARTH_R = 6_371_000.0
HEADERS = {"User-Agent": "Mozilla/5.0 (HarvestIntel Research)"}
TILE_SOURCES = [
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
]
ACTIVE_TILE_URL = None
CACHE_DIR = Path("data/tile_cache")

VEHICLE_STYLES = {
    "Combine":    {"color": (255, 140,   0), "fill": False, "shape": "circle",   "size": 14, "width": 3},
    "Truck":      {"color": (30,  100, 255), "fill": True,  "shape": "triangle", "size": 13, "width": 2},
    "Grain Kart": {"color": (50,  205,  50), "fill": True,  "shape": "diamond",  "size": 11, "width": 2},
}


# ═══════════════════════════════════════════════════════════════════════════════
# RAW GPS TXT PARSER (matches CKT format used in 2017+ datasets)
# ═══════════════════════════════════════════════════════════════════════════════

def parse_ckt_gps_txt(path, vehicle_id, vehicle_type):
    """Parse a raw CKT gps_*.txt file into a clean DataFrame.
    Header: Time, GPS time, lat, lon, altitude, speed, bearing, accuracy[, systemTime, sysTime-gpsTime]"""
    rows = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            try:
                gps_time_ms = float(parts[1])
                lat   = float(parts[2])
                lon   = float(parts[3])
                speed = float(parts[5])
                brg   = float(parts[6])
            except ValueError:
                continue
            rows.append((gps_time_ms, lat, lon, speed, brg))
    df = pd.DataFrame(rows, columns=["gps_time_ms", "lat", "lon", "speed_ms", "bearing_deg"])
    df["vehicle_id"]   = vehicle_id
    df["vehicle_type"] = vehicle_type
    return df.sort_values("gps_time_ms").reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SATELLITE IMAGE RENDERING (same approach as scripts/02_generate_images.py)
# ═══════════════════════════════════════════════════════════════════════════════

def check_connectivity():
    global ACTIVE_TILE_URL
    test_z, test_y, test_x = 17, 49300, 28327
    for url_template in TILE_SOURCES:
        url = url_template.format(z=test_z, x=test_x, y=test_y)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=10) as r:
                data = r.read()
            Image.open(io.BytesIO(data))
            ACTIVE_TILE_URL = url_template
            return True
        except Exception:
            continue
    return False


def metres_to_deg(m, lat_ref):
    ld  = m / EARTH_R * (180 / math.pi)
    lod = m / (EARTH_R * math.cos(math.radians(lat_ref))) * (180 / math.pi)
    return ld, lod


def ll_to_world_px(lat, lon, zoom):
    n = 2 ** zoom
    px = (lon + 180) / 360 * n * 256
    py = ((1 - math.log(math.tan(math.radians(lat)) +
           1 / math.cos(math.radians(lat))) / math.pi) / 2) * n * 256
    return px, py


def fetch_tile(z, x, y):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
            if attempt < 2: time.sleep(0.5)
    return Image.new("RGB", (256, 256), (70, 70, 70))


def build_satellite_bg(lat_c, lon_c, half_m, zoom):
    half_lat, half_lon = metres_to_deg(half_m, lat_c)
    tiles = list(mercantile.tiles(lon_c - half_lon, lat_c - half_lat,
                                   lon_c + half_lon, lat_c + half_lat, zooms=zoom))
    if not tiles:
        return Image.new("RGB", (256, 256), (50, 50, 50)), 0, 0
    xs = [t.x for t in tiles]; ys = [t.y for t in tiles]
    x0, y0 = min(xs), min(ys)
    canvas = Image.new("RGB", ((max(xs)-x0+1)*256, (max(ys)-y0+1)*256))
    for t in tiles:
        canvas.paste(fetch_tile(t.z, t.x, t.y), ((t.x-x0)*256, (t.y-y0)*256))
    return canvas, x0, y0


def draw_marker(draw, cx, cy, style, alpha=255):
    r, lw = style["size"], style.get("width", 2)
    color = style["color"] + (alpha,)
    white = (255, 255, 255, alpha)
    fill = color if style["fill"] else None
    if style["shape"] == "circle":
        draw.ellipse([cx-r-1, cy-r-1, cx+r+1, cy+r+1], fill=None, outline=white, width=1)
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=None, outline=color, width=lw)
    elif style["shape"] == "triangle":
        pts = [(cx, cy-r), (cx-r, cy+r), (cx+r, cy+r)]
        draw.polygon(pts, fill=fill, outline=white); draw.polygon(pts, fill=fill, outline=color)
    elif style["shape"] == "diamond":
        pts = [(cx, cy-r), (cx+r, cy), (cx, cy+r), (cx-r, cy)]
        draw.polygon(pts, fill=fill, outline=white); draw.polygon(pts, fill=fill, outline=color)


def speed_rgba(norm):
    n = float(np.clip(norm, 0, 1))
    if n < 0.5: return (int(n*2*255), int(n*2*200), 255, 210)
    return (255, int((1-n)*2*200), 0, 210)


def render_window_2018(sub, others, vtype, out_path):
    lats = sub["lat"].values.astype(np.float64)
    lons = sub["lon"].values.astype(np.float64)
    speeds = sub["speed_ms"].values.astype(np.float32)
    if len(lats) < 3:
        return None
    lat_c, lon_c = float(np.median(lats)), float(np.median(lons))
    try:
        bg, tx0, ty0 = build_satellite_bg(lat_c, lon_c, HALF_M, ZOOM)
    except Exception:
        bg = Image.new("RGB", (512, 512), (50, 50, 50)); tx0 = ty0 = 0

    half_lat, half_lon = metres_to_deg(HALF_M, lat_c)
    def ll_to_canvas(la, lo):
        wx, wy = ll_to_world_px(la, lo, ZOOM)
        return wx - tx0*256, wy - ty0*256

    tl_x, tl_y = ll_to_canvas(lat_c + half_lat, lon_c - half_lon)
    br_x, br_y = ll_to_canvas(lat_c - half_lat, lon_c + half_lon)
    tl_x, tl_y = max(0, int(tl_x)), max(0, int(tl_y))
    br_x = min(bg.width, int(br_x)+1); br_y = min(bg.height, int(br_y)+1)
    if br_x <= tl_x or br_y <= tl_y:
        tl_x, tl_y, br_x, br_y = 0, 0, min(bg.width, 512), min(bg.height, 512)
    crop_w, crop_h = max(br_x-tl_x, 1), max(br_y-tl_y, 1)
    sat = bg.crop((tl_x, tl_y, br_x, br_y)).resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    draw = ImageDraw.Draw(sat, "RGBA")

    def to_px(la, lo):
        cx, cy = ll_to_canvas(la, lo)
        ix = np.clip((cx-tl_x)/crop_w*IMG_SIZE, 0, IMG_SIZE-1)
        iy = np.clip((cy-tl_y)/crop_h*IMG_SIZE, 0, IMG_SIZE-1)
        return float(ix), float(iy)

    for o_lats, o_lons, o_vtype in others:
        o_style = VEHICLE_STYLES.get(o_vtype, VEHICLE_STYLES["Combine"])
        o_px = [to_px(la, lo) for la, lo in zip(o_lats, o_lons)]
        for i in range(1, len(o_px)):
            draw.line([o_px[i-1], o_px[i]], fill=o_style["color"]+(70,), width=1)
        if o_px:
            mx, my = o_px[len(o_px)//2]
            draw_marker(draw, mx, my, {**o_style, "size": max(4, o_style["size"]-5)}, alpha=140)

    spd_n = (speeds - speeds.min()) / (speeds.max() - speeds.min() + 1e-6)
    px_list = [to_px(la, lo) for la, lo in zip(lats, lons)]
    for i in range(1, len(px_list)):
        draw.line([px_list[i-1], px_list[i]], fill=speed_rgba(spd_n[i]), width=3)

    cx, cy = IMG_SIZE//2, IMG_SIZE//2
    style = VEHICLE_STYLES.get(vtype, VEHICLE_STYLES["Combine"])
    draw_marker(draw, cx, cy, style, alpha=255)
    draw.rectangle([0, 0, IMG_SIZE, 20], fill=(0, 0, 0, 150))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
    draw.text((4, 3), vtype, fill=style["color"]+(255,), font=font)
    sat.save(str(out_path), "PNG")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL (must exactly match CrossAttn_Transformer in 08_train_multiarch.py)
# ═══════════════════════════════════════════════════════════════════════════════

class FullFusionTransformer(nn.Module):
    def __init__(self, n_gps, d_model=128, nhead=4, dropout=0.2):
        super().__init__()
        self.gps_proj = nn.Linear(n_gps, d_model)
        self.img_proj = nn.Linear(IMG_FEAT_DIM, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, 256, dropout=dropout, batch_first=True)
        self.gps_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cross   = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm    = nn.LayerNorm(d_model)
        self.head    = nn.Sequential(nn.Linear(d_model*2, 128), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(128, 3))

    def forward(self, gps, imgs):
        g = self.gps_enc(self.gps_proj(gps))
        v = self.img_proj(imgs)
        ctx, _ = self.cross(g, v, v)
        ctx = self.norm(ctx)
        return self.head(torch.cat([g.mean(dim=1), ctx.mean(dim=1)], dim=1))


def main():
    print("=" * 70)
    print("  STEP 11 — Qualitative sanity check on UNLABELED 2018 GPS data")
    print("  NO ground truth exists for 2018 — predictions only, no accuracy")
    print("=" * 70)

    for fn in ["combine.txt", "kart.txt", "truck.txt"]:
        if not (IN_DIR / fn).exists():
            print(f"ERROR: {IN_DIR/fn} missing.")
            print(f"  Copy the three 2018 GPS .txt files there (see script docstring).")
            sys.exit(1)

    df_combine = parse_ckt_gps_txt(IN_DIR/"combine.txt", "2018_combine_8240", "Combine")
    df_kart    = parse_ckt_gps_txt(IN_DIR/"kart.txt",    "2018_kart_290",     "Grain Kart")
    df_truck   = parse_ckt_gps_txt(IN_DIR/"truck.txt",   "2018_truck_kenworth", "Truck")
    print(f"\n  Combine pts: {len(df_combine):,}  Kart pts: {len(df_kart):,}  Truck pts: {len(df_truck):,}")

    df_all = pd.concat([df_combine, df_kart, df_truck], ignore_index=True)

    # Use the overlap window where all three vehicles are simultaneously active
    t_start = max(df_combine.gps_time_ms.min(), df_kart.gps_time_ms.min(), df_truck.gps_time_ms.min())
    t_end   = min(df_combine.gps_time_ms.max(), df_kart.gps_time_ms.max(), df_truck.gps_time_ms.max())
    print(f"  Overlap window: {(t_end-t_start)/60000:.1f} minutes")
    if t_end <= t_start:
        print("ERROR: no time overlap between the three vehicles."); sys.exit(1)

    # ── Build 60-second windows (30s stride) for the target (combine) ────────
    WINDOW_MS, STRIDE_MS = 60_000, 30_000
    window_starts = np.arange(t_start, t_end - WINDOW_MS, STRIDE_MS)
    n_windows = min(len(window_starts), 40)   # enough for ~6 overlapping 20-step sequences
    window_starts = window_starts[:n_windows]
    print(f"  Building {n_windows} windows for the target Combine...")

    window_rows = []
    for ts in window_starts:
        te = ts + WINDOW_MS
        sub = df_combine[(df_combine.gps_time_ms >= ts) & (df_combine.gps_time_ms < te)]
        if len(sub) < 5:
            continue
        all_same_time = df_all[(df_all.gps_time_ms >= ts) & (df_all.gps_time_ms < te)].copy()
        feat = extract_window_features(sub, all_same_time, "Combine")
        feat["t_start_ms"] = ts
        feat["t_end_ms"]   = te
        window_rows.append(feat)

    df_win = pd.DataFrame(window_rows)
    print(f"  Valid windows: {len(df_win)}")
    if len(df_win) < SEQ_LEN:
        print(f"ERROR: only {len(df_win)} valid windows, need at least {SEQ_LEN}."); sys.exit(1)

    for col in GPS_FEATURES:
        if col not in df_win.columns: df_win[col] = 0.0
        df_win[col] = df_win[col].fillna(0.0)

    # ── Fit scaler on the ORIGINAL 2014 training data (same filter as training) ─
    print("\n  Fitting GPS scaler on 2014 training distribution (for consistent normalisation)...")
    df_train = pd.read_csv("data/processed/activity_features.csv")
    mask = (
        ((df_train.activity_name == "Harvesting") & (
            (df_train.gt_ratio > 0) |
            ((df_train.is_combine == 1) & (df_train.infield_ratio > 0.8) &
             (df_train.speed_mean > 0.045) & (df_train.speed_mean < 5.0))
        )) |
        ((df_train.activity_name == "Unloading") & (df_train.gt_ratio > 0)) |
        ((df_train.activity_name == "Idle")      & (df_train.gt_ratio > 0.3))
    )
    df_train_use = df_train[mask]
    for col in GPS_FEATURES:
        if col not in df_train_use.columns: df_train_use[col] = 0.0
    sc = StandardScaler()
    sc.fit(df_train_use[GPS_FEATURES].fillna(0.0).values.astype(np.float32))

    Xg = sc.transform(df_win[GPS_FEATURES].values.astype(np.float32))

    # ── Render satellite images + extract ResNet18 features ──────────────────
    print("\n  Checking satellite tile connectivity...")
    if not check_connectivity():
        print("ERROR: no satellite tile server reachable from this machine."); sys.exit(1)
    print(f"  Connected via: {ACTIVE_TILE_URL[:50]}...")

    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    print(f"\n  Rendering {len(df_win)} satellite images + extracting ResNet18 features...")
    Xi = np.zeros((len(df_win), IMG_FEAT_DIM), dtype=np.float32)
    img_paths = []
    for i, row in df_win.reset_index(drop=True).iterrows():
        ts, te = row["t_start_ms"], row["t_end_ms"]
        sub = df_combine[(df_combine.gps_time_ms >= ts) & (df_combine.gps_time_ms < te)]
        others = []
        for odf, otype in [(df_kart, "Grain Kart"), (df_truck, "Truck")]:
            o = odf[(odf.gps_time_ms >= ts) & (odf.gps_time_ms < te)]
            if len(o) >= 2:
                others.append((o["lat"].tolist(), o["lon"].tolist(), otype))
        out_path = IMG_DIR / f"win_{i:03d}_t{int(ts)}.png"
        render_window_2018(sub, others, "Combine", out_path)
        img_paths.append(str(out_path))
        try:
            img = Image.open(str(out_path)).convert("RGB")
            with torch.no_grad():
                Xi[i] = backbone(tf(img).unsqueeze(0).to(device)).cpu().numpy()[0]
        except Exception as e:
            print(f"    Warning: image feature extraction failed for window {i}: {e}")
        if (i+1) % 10 == 0:
            print(f"    {i+1}/{len(df_win)}")

    # ── Build sliding 20-window sequences (stride 3, same as training) ───────
    n = len(df_win)
    sequences, seq_times = [], []
    for s in range(0, n - SEQ_LEN + 1, 3):
        sequences.append((Xg[s:s+SEQ_LEN], Xi[s:s+SEQ_LEN]))
        seq_times.append((df_win.iloc[s]["t_start_ms"], df_win.iloc[s+SEQ_LEN-1]["t_end_ms"]))
    print(f"\n  Built {len(sequences)} sequences of {SEQ_LEN} windows each")

    # ── Load trained model and run inference ──────────────────────────────────
    ckpt_path = Path("outputs/checkpoints/multiarch/CrossAttn_Transformer.pth")
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found at {ckpt_path}"); sys.exit(1)
    model = FullFusionTransformer(N_GPS).to(device)
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    raw = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(raw, strict=False)
    model.eval()
    print(f"  Loaded checkpoint: {ckpt_path}")

    print(f"\n{'='*70}")
    print("  PREDICTIONS ON 2018 DATA (qualitative only — no ground truth exists)")
    print(f"{'='*70}")
    results = []
    with torch.no_grad():
        for i, (gps_seq, img_seq) in enumerate(sequences):
            gps_t = torch.from_numpy(gps_seq).float().unsqueeze(0).to(device)
            img_t = torch.from_numpy(img_seq).float().unsqueeze(0).to(device)
            logits = model(gps_t, img_t)
            probs = logits.sigmoid().cpu().numpy()[0]
            pred = (probs > THRESH).astype(int)
            labels = " + ".join(ACT_NAMES[k] for k in range(3) if pred[k]) or "None"
            ts, te = seq_times[i]
            t_str = pd.Timestamp(ts, unit="ms").strftime("%H:%M:%S")
            speed_at_end = df_win.iloc[min(i*3 + SEQ_LEN - 1, n-1)]["speed_mean"]
            print(f"  Seq {i:2d}  [{t_str}]  speed={speed_at_end:.2f} m/s  "
                  f"H={probs[0]:.2f} U={probs[1]:.2f} I={probs[2]:.2f}  -> {labels}")
            results.append({
                "seq_idx": i, "time": t_str,
                "harvesting_prob": float(probs[0]), "unloading_prob": float(probs[1]),
                "idle_prob": float(probs[2]), "predicted": labels,
                "speed_mean_mps": float(speed_at_end),
            })

    with open(OUT_DIR / "predictions_2018.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved predictions -> {OUT_DIR/'predictions_2018.json'}")
    print(f"  Saved {len(img_paths)} satellite images -> {IMG_DIR}/")
    print(f"\n  REMINDER: 2018 has no manual ground truth. These predictions are")
    print(f"  for visual/qualitative sanity-checking only — not an accuracy claim.")


if __name__ == "__main__":
    main()
