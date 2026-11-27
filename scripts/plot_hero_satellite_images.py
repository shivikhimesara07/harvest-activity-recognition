"""
Generate two real satellite hero images for the presentation:
  A) Single combine harvesting — with scale bar (map ruler)
  B) Combine + Grain Kart coordinating — with distance annotation, scale bar, legend
Reuses the tile-fetching + rendering approach from scripts/02_generate_images.py.
"""
import sys, os, math, io, ssl, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import certifi
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import mercantile

SSL_CTX = ssl.create_default_context(cafile=certifi.where())

OUT_DIR = Path("outputs/plots")
CACHE_DIR = Path("data/tile_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ZOOM = 17
IMG_SIZE = 900          # larger canvas for a presentation hero image
HALF_M = 130.0          # bounding box half-width -> 260m x 260m real-world area
EARTH_R = 6_371_000.0
HEADERS = {"User-Agent": "Mozilla/5.0 (HarvestIntel Research)"}
TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

VEHICLE_STYLES = {
    "Combine":    {"color": (255, 140,   0), "fill": False, "shape": "circle",   "size": 26, "width": 6},
    "Grain Kart": {"color": (50,  205,  50), "fill": True,  "shape": "diamond",  "size": 22, "width": 4},
}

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
    cache = CACHE_DIR / f"{z}_{x}_{y}.jpg"
    if cache.exists():
        return Image.open(str(cache)).convert("RGB")
    url = TILE_URL.format(z=z, x=x, y=y)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=12, context=SSL_CTX) as r:
                data = r.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.save(str(cache), "JPEG", quality=90)
            return img
        except Exception:
            pass
    return Image.new("RGB", (256, 256), (70, 70, 70))

def build_bg(lat_c, lon_c, half_m, zoom):
    half_lat, half_lon = metres_to_deg(half_m, lat_c)
    tiles = list(mercantile.tiles(lon_c-half_lon, lat_c-half_lat, lon_c+half_lon, lat_c+half_lat, zooms=zoom))
    xs = [t.x for t in tiles]; ys = [t.y for t in tiles]
    x0, y0 = min(xs), min(ys)
    canvas = Image.new("RGB", ((max(xs)-x0+1)*256, (max(ys)-y0+1)*256))
    for t in tiles:
        canvas.paste(fetch_tile(t.z, t.x, t.y), ((t.x-x0)*256, (t.y-y0)*256))
    return canvas, x0, y0

def get_font(size, bold=True):
    paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()

def draw_marker(draw, cx, cy, style, alpha=255):
    r, lw = style["size"], style["width"]
    color = style["color"] + (alpha,)
    white = (255, 255, 255, alpha)
    fill = color if style["fill"] else None
    if style["shape"] == "circle":
        draw.ellipse([cx-r-2, cy-r-2, cx+r+2, cy+r+2], outline=white, width=2)
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], outline=color, width=lw)
    elif style["shape"] == "diamond":
        pts = [(cx, cy-r), (cx+r, cy), (cx, cy+r), (cx-r, cy)]
        draw.polygon(pts, fill=fill, outline=white)

def speed_rgba(norm, alpha=230):
    n = float(np.clip(norm, 0, 1))
    if n < 0.5:
        return (int(n*2*255), int(n*2*200), 255, alpha)
    return (255, int((1-n)*2*200), 0, alpha)

def draw_scale_bar(draw, img_size, half_m, font):
    """Map ruler bottom-left: shows real-world meters per this image."""
    total_m = half_m * 2
    px_per_m = img_size / total_m
    bar_m = 50 if total_m > 150 else 20
    bar_px = bar_m * px_per_m
    x0, y0 = 24, img_size - 46
    draw.rectangle([x0-8, y0-8, x0+bar_px+8, y0+34], fill=(0,0,0,150))
    draw.line([x0, y0+14, x0+bar_px, y0+14], fill=(255,255,255,255), width=4)
    draw.line([x0, y0+6, x0, y0+22], fill=(255,255,255,255), width=4)
    draw.line([x0+bar_px, y0+6, x0+bar_px, y0+22], fill=(255,255,255,255), width=4)
    font_s = get_font(18)
    draw.text((x0, y0+18), f"{bar_m} m", fill=(255,255,255,255), font=font_s)

def draw_footprint_label(draw, img_size, half_m, font):
    total_m = int(half_m * 2)
    txt = f"Image area: {total_m} m x {total_m} m"
    font_s = get_font(16)
    tw = draw.textlength(txt, font=font_s)
    draw.rectangle([img_size-tw-28, 10, img_size-10, 38], fill=(0,0,0,150))
    draw.text((img_size-tw-18, 14), txt, fill=(255,255,255,255), font=font_s)

def add_latlon_axes(sat_rgba, lat_c, lon_c, half_lat, half_lon):
    """Wrap the image in a frame with lat (left) / lon (bottom) tick axes, like a map plot."""
    MARGIN_L, MARGIN_B, PAD_T, PAD_R = 130, 90, 20, 60
    img_size = sat_rgba.size[0]
    canvas_w = img_size + MARGIN_L + PAD_R
    canvas_h = img_size + MARGIN_B + PAD_T
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    canvas.paste(sat_rgba.convert("RGB"), (MARGIN_L, PAD_T))
    draw = ImageDraw.Draw(canvas)

    ox, oy = MARGIN_L, PAD_T  # top-left of the photo within the canvas
    font = get_font(17)
    font_axis = get_font(19)
    tick_col = (30, 30, 30)

    # Border around photo
    draw.rectangle([ox, oy, ox+img_size, oy+img_size], outline=tick_col, width=2)

    # Latitude ticks (left edge): top = lat_c+half_lat, bottom = lat_c-half_lat
    lat_vals = [lat_c+half_lat, lat_c, lat_c-half_lat]
    lat_ys = [oy, oy+img_size//2, oy+img_size]
    for lv, ly in zip(lat_vals, lat_ys):
        draw.line([ox-10, ly, ox, ly], fill=tick_col, width=2)
        txt = f"{lv:.5f}"
        tw = draw.textlength(txt, font=font)
        draw.text((ox-18-tw, ly-9), txt, fill=tick_col, font=font)
    # Axis label
    lat_lbl = "Latitude"
    draw.text((14, oy+img_size//2-40), lat_lbl, fill=tick_col, font=font_axis)

    # Longitude ticks (bottom edge): left = lon_c-half_lon, right = lon_c+half_lon
    lon_vals = [lon_c-half_lon, lon_c, lon_c+half_lon]
    lon_xs = [ox, ox+img_size//2, ox+img_size]
    lon_aligns = ["left", "center", "right"]
    for lv, lx, align in zip(lon_vals, lon_xs, lon_aligns):
        draw.line([lx, oy+img_size, lx, oy+img_size+10], fill=tick_col, width=2)
        txt = f"{lv:.5f}"
        tw = draw.textlength(txt, font=font)
        if align == "left":
            tx = lx
        elif align == "right":
            tx = lx - tw
        else:
            tx = lx - tw/2
        draw.text((tx, oy+img_size+16), txt, fill=tick_col, font=font)
    draw.text((ox+img_size//2-30, oy+img_size+46), "Longitude", fill=tick_col, font=font_axis)

    return canvas

def _draw_dashed_polyline(draw, pts, color, width=6, dash=10, gap=8):
    """Draw a dashed polyline: pen toggles every `dash`/`gap` pixels of arc length."""
    import math as _m
    cum = 0.0
    for i in range(1, len(pts)):
        x0, y0 = pts[i-1]; x1, y1 = pts[i]
        seg_len = _m.hypot(x1-x0, y1-y0)
        if seg_len < 1e-9:
            continue
        # walk along the segment in dash-phase space
        pos = 0.0
        while pos < seg_len:
            phase = (cum + pos) % (dash + gap)
            if phase < dash:                       # pen down
                run = min(dash - phase, seg_len - pos)
                t0 = pos / seg_len; t1 = (pos + run) / seg_len
                draw.line([(x0 + (x1-x0)*t0, y0 + (y1-y0)*t0),
                           (x0 + (x1-x0)*t1, y0 + (y1-y0)*t1)],
                          fill=color, width=width)
                pos += run
            else:                                  # pen up
                pos += (dash + gap) - phase
        cum += seg_len


def _turn_mask(lats, lons, win=8, thresh_deg=45):
    """Flag points sitting inside a turn (net heading change across a window),
    not a straight pass. Using the NET change end-to-end of the window (not
    the sum of point-to-point diffs) keeps ordinary GPS jitter on a straight
    row from being misread as a turn."""
    n = len(lats)
    bearing = np.zeros(n)
    for i in range(n-1):
        dlat = lats[i+1]-lats[i]
        dlon = (lons[i+1]-lons[i]) * math.cos(math.radians(lats[i]))
        bearing[i] = math.degrees(math.atan2(dlon, dlat))
    bearing[-1] = bearing[-2] if n > 1 else 0

    turning = np.zeros(n, dtype=bool)
    for i in range(n):
        lo, hi = max(0, i-win), min(n, i+win+1)
        net = ((bearing[hi-1]-bearing[lo]+180) % 360) - 180
        turning[i] = abs(net) > thresh_deg
    return turning


def render_single(track_csv, out_name, title,
                  half_m=HALF_M, vehicle_label="Combine_01  -  Harvesting",
                  color_by="speed", center_override=None):
    seg = pd.read_csv(track_csv)
    lats, lons, spds = seg.lat.values, seg.lon.values, seg.speed_ms.values
    if center_override is not None:
        lat_c, lon_c = center_override
    else:
        lat_c = float((lats.min()+lats.max())/2)
        lon_c = float((lons.min()+lons.max())/2)

    bg, tx0, ty0 = build_bg(lat_c, lon_c, half_m, ZOOM)
    half_lat, half_lon = metres_to_deg(half_m, lat_c)

    def ll_to_canvas(la, lo):
        wx, wy = ll_to_world_px(la, lo, ZOOM)
        return wx - tx0*256, wy - ty0*256

    tl_x, tl_y = ll_to_canvas(lat_c+half_lat, lon_c-half_lon)
    br_x, br_y = ll_to_canvas(lat_c-half_lat, lon_c+half_lon)
    tl_x, tl_y = max(0,int(tl_x)), max(0,int(tl_y))
    br_x, br_y = min(bg.width,int(br_x)+1), min(bg.height,int(br_y)+1)
    crop_w, crop_h = max(br_x-tl_x,1), max(br_y-tl_y,1)
    sat = bg.crop((tl_x,tl_y,br_x,br_y)).resize((IMG_SIZE,IMG_SIZE), Image.LANCZOS).convert("RGBA")
    draw = ImageDraw.Draw(sat, "RGBA")

    def to_px(la, lo):
        cx, cy = ll_to_canvas(la, lo)
        return (np.clip((cx-tl_x)/crop_w*IMG_SIZE,0,IMG_SIZE-1),
                np.clip((cy-tl_y)/crop_h*IMG_SIZE,0,IMG_SIZE-1))

    px_list = [to_px(la,lo) for la,lo in zip(lats,lons)]

    # B&W-printable styling: slow = DASHED blue, fast = SOLID red.
    # Binary split at the midpoint of this track's speed range, then draw
    # contiguous runs of same-speed-class points as one polyline.
    BLUE = (40, 90, 230, 235); RED = (230, 40, 30, 235)
    if color_by == "curvature":
        # blue dashed = inside a turn (row-end loop), red solid = straight pass
        fast = ~_turn_mask(lats, lons)
    else:
        spd_mid = (spds.min() + spds.max()) / 2
        fast = spds >= spd_mid
    run_start = 0
    for i in range(1, len(px_list)+1):
        if i == len(px_list) or fast[i] != fast[run_start]:
            pts = px_list[max(run_start-1,0):i]   # overlap 1 pt so runs connect
            if len(pts) >= 2:
                if fast[run_start]:
                    for j in range(1, len(pts)):
                        draw.line([pts[j-1], pts[j]], fill=RED, width=6)
                else:
                    _draw_dashed_polyline(draw, pts, BLUE, width=6)
            run_start = i

    style = VEHICLE_STYLES["Combine"]
    cx, cy = px_list[-1]
    draw_marker(draw, cx, cy, style)

    font_lbl = get_font(24)
    draw.rectangle([0,0,320,44], fill=(0,0,0,160))
    draw.text((12,8), vehicle_label, fill=style["color"]+(255,), font=font_lbl)

    # Legend: dashed blue = slow, solid red = fast (line STYLE carries the
    # meaning too, so the figure still reads when printed in black & white)
    font_sm = get_font(18)
    draw.rectangle([0,50,430,82], fill=(0,0,0,150))
    draw.text((12,56), "Trail = speed:", fill=(255,255,255,255), font=font_sm)
    _draw_dashed_polyline(draw, [(145,66),(195,66)], BLUE, width=5)
    draw.text((202,56), "slow (dashed)", fill=(255,255,255,255), font=font_sm)
    draw.line([322,66,352,66], fill=RED, width=5)
    draw.text((358,56), "fast", fill=(255,255,255,255), font=font_sm)

    draw_scale_bar(draw, IMG_SIZE, half_m, font_lbl)
    draw_footprint_label(draw, IMG_SIZE, half_m, font_lbl)

    framed = add_latlon_axes(sat, lat_c, lon_c, half_lat, half_lon)
    out = OUT_DIR / out_name
    framed.save(str(out), "PNG")
    print(f"Saved -> {out}")

def haversine(lat1,lon1,lat2,lon2):
    R=6371000.0
    p1,p2=np.radians(lat1),np.radians(lat2)
    dp=np.radians(lat2-lat1); dl=np.radians(lon2-lon1)
    a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return R*2*np.arcsin(np.sqrt(a))

def render_pair(combine_csv, kart_csv, out_name):
    comb = pd.read_csv(combine_csv).iloc[-90:].reset_index(drop=True)
    kart = pd.read_csv(kart_csv).iloc[-90:].reset_index(drop=True)
    # Centre the frame on the convergence point (final positions), not the
    # whole trajectory median -- keeps the meeting point in the middle.
    lat_c = float((comb.lat.iloc[-1] + kart.lat.iloc[-1]) / 2)
    lon_c = float((comb.lon.iloc[-1] + kart.lon.iloc[-1]) / 2)

    half_m = HALF_M
    bg, tx0, ty0 = build_bg(lat_c, lon_c, half_m, ZOOM)
    half_lat, half_lon = metres_to_deg(half_m, lat_c)

    def ll_to_canvas(la, lo):
        wx, wy = ll_to_world_px(la, lo, ZOOM)
        return wx - tx0*256, wy - ty0*256

    tl_x, tl_y = ll_to_canvas(lat_c+half_lat, lon_c-half_lon)
    br_x, br_y = ll_to_canvas(lat_c-half_lat, lon_c+half_lon)
    tl_x, tl_y = max(0,int(tl_x)), max(0,int(tl_y))
    br_x, br_y = min(bg.width,int(br_x)+1), min(bg.height,int(br_y)+1)
    crop_w, crop_h = max(br_x-tl_x,1), max(br_y-tl_y,1)
    sat = bg.crop((tl_x,tl_y,br_x,br_y)).resize((IMG_SIZE,IMG_SIZE), Image.LANCZOS).convert("RGBA")
    draw = ImageDraw.Draw(sat, "RGBA")

    def to_px(la, lo):
        cx, cy = ll_to_canvas(la, lo)
        return (np.clip((cx-tl_x)/crop_w*IMG_SIZE,0,IMG_SIZE-1),
                np.clip((cy-tl_y)/crop_h*IMG_SIZE,0,IMG_SIZE-1))

    # Combine track = RED, Grain Kart track = BLUE (per prof's request)
    RED = (220, 40, 40, 230)
    BLUE = (40, 110, 230, 230)

    comb_px = [to_px(la,lo) for la,lo in zip(comb.lat.values, comb.lon.values)]
    for i in range(1,len(comb_px)):
        draw.line([comb_px[i-1], comb_px[i]], fill=RED, width=6)

    kart_px = [to_px(la,lo) for la,lo in zip(kart.lat.values, kart.lon.values)]
    for i in range(1,len(kart_px)):
        draw.line([kart_px[i-1], kart_px[i]], fill=BLUE, width=6)

    # End markers (current position = last point of window).
    # The two vehicles are genuinely only ~9-10m apart, which at this zoom
    # makes the marker glyphs overlap almost completely -- nudge them apart
    # perpendicular to the track heading purely for marker legibility. The
    # distance number and connecting line still use the real coordinates.
    style_c = VEHICLE_STYLES["Combine"]
    style_k = VEHICLE_STYLES["Grain Kart"]
    cxy_real = comb_px[-1]
    kxy_real = kart_px[-1]

    dx, dy = kxy_real[0]-cxy_real[0], kxy_real[1]-cxy_real[1]
    seg_len = max((dx**2+dy**2)**0.5, 1e-6)
    perp = (-dy/seg_len, dx/seg_len)
    nudge = 22
    cxy = (cxy_real[0]-perp[0]*nudge, cxy_real[1]-perp[1]*nudge)
    kxy = (kxy_real[0]+perp[0]*nudge, kxy_real[1]+perp[1]*nudge)

    draw.line([cxy, kxy], fill=(255,255,255,255), width=3)
    draw_marker(draw, cxy[0], cxy[1], style_c)
    draw_marker(draw, kxy[0], kxy[1], style_k)

    # Distance annotation between real (unnudged) final positions
    dist_m = haversine(comb.lat.iloc[-1], comb.lon.iloc[-1], kart.lat.iloc[-1], kart.lon.iloc[-1])
    mid = ((cxy[0]+kxy[0])/2, (cxy[1]+kxy[1])/2)
    font_dist = get_font(26)
    dist_txt = f"{dist_m:.1f} m"
    tw = draw.textlength(dist_txt, font=font_dist)
    draw.rectangle([mid[0]-tw/2-10, mid[1]-16, mid[0]+tw/2+10, mid[1]+16], fill=(0,0,0,180))
    draw.text((mid[0]-tw/2, mid[1]-13), dist_txt, fill=(255,255,255,255), font=font_dist)

    # Legend top-left
    font_lbl = get_font(22)
    draw.rectangle([0,0,430,88], fill=(0,0,0,165))
    draw.line([16,20,50,20], fill=RED, width=6)
    draw.text((58,10), "Combine_01 - Harvesting", fill=(255,120,120,255), font=font_lbl)
    draw.line([16,52,50,52], fill=BLUE, width=6)
    draw.text((58,42), "Grain Kart_03 - Loading", fill=(140,180,255,255), font=font_lbl)

    draw_scale_bar(draw, IMG_SIZE, half_m, font_lbl)
    draw_footprint_label(draw, IMG_SIZE, half_m, font_lbl)

    framed = add_latlon_axes(sat, lat_c, lon_c, half_lat, half_lon)
    out = OUT_DIR / out_name
    framed.save(str(out), "PNG")
    print(f"Saved -> {out}  (real distance at final frame: {dist_m:.1f} m)")

if __name__ == "__main__":
    render_single("/tmp/combine_track.csv", "hero_combine_harvesting.png", "Combine harvesting")
    # Better demo example: 12 min of back-and-forth harvesting passes with
    # 3 direction reversals (Combine_24, 2014-07-10 19:02:54-19:15:01).
    # Frame sized to the ~815 m track extent.
    render_single("/tmp/combine24_track.csv", "hero_combine24_harvesting.png",
                  "Combine harvesting (passes)", half_m=480,
                  vehicle_label="Combine_24  -  Harvesting")
    render_pair("/tmp/combine_pair_track.csv", "/tmp/kart_pair_track.csv", "hero_combine_kart_coordination.png")
