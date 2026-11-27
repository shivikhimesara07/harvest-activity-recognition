import ssl, urllib.request, math, io
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import os

os.makedirs("outputs/plots", exist_ok=True)
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

ZOOM = 18  # tile zoom level (higher = more detail, smaller ground footprint per tile)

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
    lat = math.degrees(lat_rad)
    return lat, lon

def fetch_tile(z, x, y):
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15, context=ctx) as r:
        return Image.open(io.BytesIO(r.read())).convert("RGB")

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlmb/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def build_mosaic(center_lat, center_lon, zoom, grid=3):
    """Fetch a grid x grid tile mosaic centered on the given lat/lon."""
    xf, yf = deg2num(center_lat, center_lon, zoom)
    x0, y0 = int(xf), int(yf)
    half = grid // 2
    tiles = {}
    for dx in range(-half, half+1):
        for dy in range(-half, half+1):
            tiles[(dx, dy)] = fetch_tile(zoom, x0+dx, y0+dy)
    tile_w, tile_h = 256, 256
    mosaic = Image.new("RGB", (tile_w*grid, tile_h*grid))
    for (dx, dy), im in tiles.items():
        px = (dx+half) * tile_w
        py = (dy+half) * tile_h
        mosaic.paste(im, (px, py))
    # Compute lat/lon bounds of mosaic
    lat_top, lon_left = num2deg(x0-half, y0-half, zoom)
    lat_bot, lon_right = num2deg(x0+half+1, y0+half+1, zoom)
    # pixel position of center point within mosaic
    px_x = (xf - (x0-half)) * tile_w
    px_y = (yf - (y0-half)) * tile_h
    return mosaic, (lat_top, lon_left, lat_bot, lon_right), (px_x, px_y)

def latlon_to_px(lat, lon, bounds, mosaic_size):
    lat_top, lon_left, lat_bot, lon_right = bounds
    w, h = mosaic_size
    x = (lon - lon_left) / (lon_right - lon_left) * w
    y = (lat_top - lat) / (lat_top - lat_bot) * h
    return x, y

def add_scale_bar(ax, mosaic_w_m, img_w_px, img_h_px):
    """Add a scale bar + width/height annotation."""
    m_per_px = mosaic_w_m / img_w_px
    # choose a round scale bar length
    for target in [10, 20, 25, 50, 100, 200]:
        if target / m_per_px < img_w_px * 0.3:
            bar_m = target
    bar_px = bar_m / m_per_px
    margin = 20
    y = img_h_px - margin - 10
    x0 = margin
    ax.plot([x0, x0+bar_px], [y, y], color="white", lw=3, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0], [y-6, y+6], color="white", lw=3, zorder=10)
    ax.plot([x0+bar_px, x0+bar_px], [y-6, y+6], color="white", lw=3, zorder=10)
    ax.text(x0+bar_px/2, y-14, f"{bar_m} m", color="white", ha="center", va="bottom",
            fontsize=11, fontweight="bold", zorder=10,
            path_effects=[__import__("matplotlib.patheffects", fromlist=["withStroke"]).withStroke(linewidth=3, foreground="black")])
    height_m = mosaic_w_m * (img_h_px/img_w_px)
    ax.text(img_w_px - margin, margin+14, f"Visible area: {mosaic_w_m:.0f} m x {height_m:.0f} m",
            color="white", ha="right", va="top", fontsize=11, fontweight="bold", zorder=10,
            path_effects=[__import__("matplotlib.patheffects", fromlist=["withStroke"]).withStroke(linewidth=3, foreground="black")])

# ══════════════════════════════════════════════════════════════
# IMAGE 1 — Solo Combine harvesting
# ══════════════════════════════════════════════════════════════
lat_c, lon_c = 40.574238, -102.344315
mosaic, bounds, center_px = build_mosaic(lat_c, lon_c, ZOOM, grid=3)
mosaic_w_m = haversine_m(bounds[0], bounds[1], bounds[0], bounds[3])

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(mosaic)
ax.axis("off")
cx, cy = center_px
ax.add_patch(Circle((cx, cy), 14, facecolor="none", edgecolor="#F5A623", linewidth=4, zorder=5))
ax.add_patch(Circle((cx, cy), 4, facecolor="#F5A623", edgecolor="white", linewidth=1, zorder=6))
ax.text(cx, cy-28, "Combine_01 — Harvesting", color="white", ha="center", fontsize=13, fontweight="bold",
        path_effects=[__import__("matplotlib.patheffects", fromlist=["withStroke"]).withStroke(linewidth=3, foreground="black")])
add_scale_bar(ax, mosaic_w_m, mosaic.width, mosaic.height)
plt.tight_layout(pad=0)
fig.savefig("outputs/plots/real_combine_harvesting.png", dpi=150, bbox_inches="tight", pad_inches=0)
plt.close()
print("Saved real_combine_harvesting.png, mosaic width ~%.0f m" % mosaic_w_m)

# ══════════════════════════════════════════════════════════════
# IMAGE 2 — Combine + Grain Kart coordination (harvesting + loading)
# ══════════════════════════════════════════════════════════════
lat_c1, lon_c1 = 40.575870513916016, -102.349853515625      # Combine_01
lat_k1, lon_k1 = 40.57592010498047, -102.34990692138672     # Grain Kart_03
lat_mid, lon_mid = (lat_c1+lat_k1)/2, (lon_c1+lon_k1)/2
dist_m = haversine_m(lat_c1, lon_c1, lat_k1, lon_k1)

mosaic2, bounds2, _ = build_mosaic(lat_mid, lon_mid, ZOOM, grid=3)
mosaic2_w_m = haversine_m(bounds2[0], bounds2[1], bounds2[0], bounds2[3])
px_c = latlon_to_px(lat_c1, lon_c1, bounds2, (mosaic2.width, mosaic2.height))
px_k = latlon_to_px(lat_k1, lon_k1, bounds2, (mosaic2.width, mosaic2.height))

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(mosaic2)
ax.axis("off")
# Combine marker (orange circle)
ax.add_patch(Circle(px_c, 12, facecolor="none", edgecolor="#F5A623", linewidth=4, zorder=5))
ax.add_patch(Circle(px_c, 3.5, facecolor="#F5A623", edgecolor="white", linewidth=1, zorder=6))
# Grain Kart marker (green diamond)
ax.plot(px_k[0], px_k[1], marker="D", markersize=13, markerfacecolor="#3DBE5C",
        markeredgecolor="white", markeredgewidth=2, zorder=6)
# Distance line
ax.plot([px_c[0], px_k[0]], [px_c[1], px_k[1]], color="white", lw=2, linestyle="--", zorder=4)
mid_px = ((px_c[0]+px_k[0])/2, (px_c[1]+px_k[1])/2)
ax.text(mid_px[0], mid_px[1]-16, f"{dist_m:.1f} m", color="white", ha="center", fontsize=13, fontweight="bold",
        path_effects=[__import__("matplotlib.patheffects", fromlist=["withStroke"]).withStroke(linewidth=3, foreground="black")])
ax.text(px_c[0], px_c[1]+24, "Combine_01\nHarvesting", color="white", ha="center", va="top", fontsize=11, fontweight="bold",
        path_effects=[__import__("matplotlib.patheffects", fromlist=["withStroke"]).withStroke(linewidth=3, foreground="black")])
ax.text(px_k[0], px_k[1]+24, "Grain Kart_03\nLoading", color="white", ha="center", va="top", fontsize=11, fontweight="bold",
        path_effects=[__import__("matplotlib.patheffects", fromlist=["withStroke"]).withStroke(linewidth=3, foreground="black")])
add_scale_bar(ax, mosaic2_w_m, mosaic2.width, mosaic2.height)
plt.tight_layout(pad=0)
fig.savefig("outputs/plots/real_combine_kart_coordination.png", dpi=150, bbox_inches="tight", pad_inches=0)
plt.close()
print(f"Saved real_combine_kart_coordination.png, distance={dist_m:.1f}m, mosaic width ~{mosaic2_w_m:.0f} m")
