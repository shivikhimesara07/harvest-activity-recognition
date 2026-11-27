import ssl, urllib.request, math, io
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.patheffects as pe
import os

os.makedirs("outputs/plots", exist_ok=True)
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

def deg2num(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    xtile = (lon + 180.0) / 360.0 * n
    ytile = (1.0 - math.log(math.tan(lat_rad) + 1/math.cos(lat_rad)) / math.pi) / 2.0 * n
    return xtile, ytile

def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    return math.degrees(lat_rad), lon

def fetch_tile(z, x, y):
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15, context=ctx) as r:
        return Image.open(io.BytesIO(r.read())).convert("RGB")

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1); dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlmb/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def build_mosaic(center_lat, center_lon, zoom, grid=3):
    xf, yf = deg2num(center_lat, center_lon, zoom)
    x0, y0 = int(xf), int(yf)
    half = grid // 2
    tile_w, tile_h = 256, 256
    mosaic = Image.new("RGB", (tile_w*grid, tile_h*grid))
    for dx in range(-half, half+1):
        for dy in range(-half, half+1):
            im = fetch_tile(zoom, x0+dx, y0+dy)
            mosaic.paste(im, ((dx+half)*tile_w, (dy+half)*tile_h))
    lat_top, lon_left = num2deg(x0-half, y0-half, zoom)
    lat_bot, lon_right = num2deg(x0+half+1, y0+half+1, zoom)
    return mosaic, (lat_top, lon_left, lat_bot, lon_right)

def latlon_to_px(lat, lon, bounds, size):
    lat_top, lon_left, lat_bot, lon_right = bounds
    w, h = size
    x = (lon - lon_left) / (lon_right - lon_left) * w
    y = (lat_top - lat) / (lat_top - lat_bot) * h
    return x, y

def crop_and_scale(mosaic, bounds, center_lat, center_lon, half_width_m, out_size=800):
    """Crop a half_width_m-radius square around center point, upscale to out_size."""
    lat_top, lon_left, lat_bot, lon_right = bounds
    full_w_m = haversine_m(lat_top, lon_left, lat_top, lon_right)
    m_per_px = full_w_m / mosaic.width
    half_px = half_width_m / m_per_px
    cx, cy = latlon_to_px(center_lat, center_lon, bounds, mosaic.size)
    left, top = cx - half_px, cy - half_px
    right, bot = cx + half_px, cy + half_px
    crop = mosaic.crop((int(left), int(top), int(right), int(bot)))
    crop_w_m = (right - left) * m_per_px
    scale_factor = out_size / crop.width
    crop_up = crop.resize((out_size, out_size), Image.LANCZOS)
    return crop_up, crop_w_m, (left, top), scale_factor

def stroke(lw=3, fg="black"):
    return [pe.withStroke(linewidth=lw, foreground=fg)]

def add_scale_bar(ax, area_w_m, img_w_px, img_h_px, bar_m=None):
    m_per_px = area_w_m / img_w_px
    if bar_m is None:
        for target in [2, 5, 10, 20, 25, 50, 100]:
            if target / m_per_px < img_w_px * 0.28:
                bar_m = target
    bar_px = bar_m / m_per_px
    margin = 22
    y = img_h_px - margin - 8
    x0 = margin
    ax.plot([x0, x0+bar_px], [y, y], color="white", lw=3, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0], [y-7, y+7], color="white", lw=3, zorder=10)
    ax.plot([x0+bar_px, x0+bar_px], [y-7, y+7], color="white", lw=3, zorder=10)
    ax.text(x0+bar_px/2, y-16, f"{bar_m} m", color="white", ha="center", va="bottom",
            fontsize=13, fontweight="bold", zorder=10, path_effects=stroke())
    ax.text(img_w_px - margin, margin+16, f"Visible area: {area_w_m:.0f} m x {area_w_m:.0f} m",
            color="white", ha="right", va="top", fontsize=12, fontweight="bold", zorder=10, path_effects=stroke())

# ══════════════════════════════════════════════════════════════
# Combine + Grain Kart coordination — tight crop, zoom 19
# ══════════════════════════════════════════════════════════════
ZOOM = 19
lat_c1, lon_c1 = 40.575870513916016, -102.349853515625
lat_k1, lon_k1 = 40.57592010498047, -102.34990692138672
lat_mid, lon_mid = (lat_c1+lat_k1)/2, (lon_c1+lon_k1)/2
dist_m = haversine_m(lat_c1, lon_c1, lat_k1, lon_k1)
print(f"Real distance: {dist_m:.2f} m")

mosaic, bounds = build_mosaic(lat_mid, lon_mid, ZOOM, grid=3)
crop, crop_w_m, (crop_left_px, crop_top_px), scale_factor = crop_and_scale(
    mosaic, bounds, lat_mid, lon_mid, half_width_m=35, out_size=800)

full_w_m = haversine_m(bounds[0], bounds[1], bounds[0], bounds[3])
m_per_px_full = full_w_m / mosaic.width

def to_crop_px(lat, lon):
    px, py = latlon_to_px(lat, lon, bounds, mosaic.size)
    cx = (px - crop_left_px) * scale_factor
    cy = (py - crop_top_px) * scale_factor
    return cx, cy

px_c = to_crop_px(lat_c1, lon_c1)
px_k = to_crop_px(lat_k1, lon_k1)

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(crop)
ax.axis("off")
ax.set_xlim(0, 800); ax.set_ylim(800, 0)

# Distance line
ax.plot([px_c[0], px_k[0]], [px_c[1], px_k[1]], color="white", lw=2, linestyle="--", zorder=4)

# Markers
ax.add_patch(Circle(px_c, 16, facecolor="none", edgecolor="#F5A623", linewidth=4, zorder=6))
ax.add_patch(Circle(px_c, 4, facecolor="#F5A623", edgecolor="white", linewidth=1, zorder=7))
ax.plot(px_k[0], px_k[1], marker="D", markersize=15, markerfacecolor="#3DBE5C",
        markeredgecolor="white", markeredgewidth=2, zorder=7)

# Distance label at line midpoint, offset perpendicular
mid = ((px_c[0]+px_k[0])/2, (px_c[1]+px_k[1])/2)
dx, dy = px_k[0]-px_c[0], px_k[1]-px_c[1]
norm = (dx**2+dy**2)**0.5
perp = (-dy/norm, dx/norm)
label_pt = (mid[0] + perp[0]*95, mid[1] + perp[1]*95)
ax.annotate(f"{dist_m:.1f} m apart", xy=mid, xytext=label_pt,
            color="white", fontsize=15, fontweight="bold", ha="center", va="center",
            path_effects=stroke(4), zorder=8,
            arrowprops=dict(arrowstyle="-", color="white", lw=1.5, alpha=0.8, shrinkA=0, shrinkB=0))

# Vehicle labels with leader lines pointing away from cluster
ax.annotate("Combine_01\nHarvesting", xy=px_c, xytext=(px_c[0]-160, px_c[1]-120),
            color="white", fontsize=13, fontweight="bold", ha="center", va="center",
            path_effects=stroke(4), zorder=8,
            arrowprops=dict(arrowstyle="->", color="#F5A623", lw=2, shrinkA=5, shrinkB=22))
ax.annotate("Grain Kart_03\nLoading", xy=px_k, xytext=(px_k[0]+160, px_k[1]+120),
            color="white", fontsize=13, fontweight="bold", ha="center", va="center",
            path_effects=stroke(4), zorder=8,
            arrowprops=dict(arrowstyle="->", color="#3DBE5C", lw=2, shrinkA=5, shrinkB=22))

# Re-draw markers on top so they are never obscured by arrow/annotation lines
ax.add_patch(Circle(px_c, 16, facecolor="none", edgecolor="#F5A623", linewidth=4, zorder=12))
ax.add_patch(Circle(px_c, 4, facecolor="#F5A623", edgecolor="white", linewidth=1, zorder=13))
ax.plot(px_k[0], px_k[1], marker="D", markersize=16, markerfacecolor="#3DBE5C",
        markeredgecolor="white", markeredgewidth=2.5, zorder=13)

add_scale_bar(ax, crop_w_m, 800, 800)
plt.tight_layout(pad=0)
fig.savefig("outputs/plots/real_combine_kart_coordination.png", dpi=150, bbox_inches="tight", pad_inches=0)
plt.close()
print(f"Saved real_combine_kart_coordination.png, crop width ~{crop_w_m:.0f} m")
