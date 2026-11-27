"""Generate 3 small real satellite thumbnails: Combine, Grain Kart, Truck -- for slide 4."""
import sys, math, io, ssl, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import certifi, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
import mercantile

OUT_DIR = Path("outputs/plots"); OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("data/tile_cache"); CACHE_DIR.mkdir(parents=True, exist_ok=True)
ZOOM, IMG_SIZE, HALF_M, EARTH_R = 17, 400, 60.0, 6_371_000.0
HEADERS = {"User-Agent": "Mozilla/5.0 (HarvestIntel Research)"}
TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

STYLES = {
    "Combine":    {"color": (255, 140, 0), "fill": False, "shape": "circle",   "size": 16, "width": 5},
    "Grain Kart": {"color": (50, 205, 50),  "fill": True,  "shape": "diamond",  "size": 14, "width": 3},
    "Truck":      {"color": (30, 100, 255), "fill": True,  "shape": "triangle", "size": 14, "width": 3},
}

def metres_to_deg(m, lat_ref):
    return m/EARTH_R*(180/math.pi), m/(EARTH_R*math.cos(math.radians(lat_ref)))*(180/math.pi)

def ll_to_world_px(lat, lon, zoom):
    n = 2**zoom
    px = (lon+180)/360*n*256
    py = ((1 - math.log(math.tan(math.radians(lat)) + 1/math.cos(math.radians(lat)))/math.pi)/2)*n*256
    return px, py

def fetch_tile(z, x, y):
    cache = CACHE_DIR / f"{z}_{x}_{y}.jpg"
    if cache.exists(): return Image.open(str(cache)).convert("RGB")
    url = TILE_URL.format(z=z, x=x, y=y)
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=12, context=SSL_CTX) as r:
                data = r.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.save(str(cache), "JPEG", quality=90)
            return img
        except Exception: pass
    return Image.new("RGB", (256, 256), (70, 70, 70))

def build_bg(lat_c, lon_c, half_m, zoom):
    half_lat, half_lon = metres_to_deg(half_m, lat_c)
    tiles = list(mercantile.tiles(lon_c-half_lon, lat_c-half_lat, lon_c+half_lon, lat_c+half_lat, zooms=zoom))
    xs=[t.x for t in tiles]; ys=[t.y for t in tiles]; x0,y0=min(xs),min(ys)
    canvas = Image.new("RGB", ((max(xs)-x0+1)*256,(max(ys)-y0+1)*256))
    for t in tiles: canvas.paste(fetch_tile(t.z,t.x,t.y), ((t.x-x0)*256,(t.y-y0)*256))
    return canvas, x0, y0

def draw_marker(draw, cx, cy, style):
    r, lw = style["size"], style["width"]
    color = style["color"]+(255,); white=(255,255,255,255)
    if style["shape"]=="circle":
        draw.ellipse([cx-r-2,cy-r-2,cx+r+2,cy+r+2], outline=white, width=2)
        draw.ellipse([cx-r,cy-r,cx+r,cy+r], outline=color, width=lw)
    elif style["shape"]=="diamond":
        pts=[(cx,cy-r),(cx+r,cy),(cx,cy+r),(cx-r,cy)]
        draw.polygon(pts, fill=color, outline=white)
    elif style["shape"]=="triangle":
        pts=[(cx,cy-r),(cx-r,cy+r),(cx+r,cy+r)]
        draw.polygon(pts, fill=color, outline=white)

def get_font(size):
    for p in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        try: return ImageFont.truetype(p, size)
        except Exception: continue
    return ImageFont.load_default()

def render_thumb(track_csv, vtype, out_name, label):
    seg = pd.read_csv(track_csv)
    lat_c, lon_c = float(seg.lat.median()), float(seg.lon.median())
    bg, tx0, ty0 = build_bg(lat_c, lon_c, HALF_M, ZOOM)
    half_lat, half_lon = metres_to_deg(HALF_M, lat_c)
    def ll_to_canvas(la,lo):
        wx,wy = ll_to_world_px(la,lo,ZOOM); return wx-tx0*256, wy-ty0*256
    tl_x,tl_y = ll_to_canvas(lat_c+half_lat, lon_c-half_lon)
    br_x,br_y = ll_to_canvas(lat_c-half_lat, lon_c+half_lon)
    tl_x,tl_y = max(0,int(tl_x)), max(0,int(tl_y))
    br_x,br_y = min(bg.width,int(br_x)+1), min(bg.height,int(br_y)+1)
    cw,ch = max(br_x-tl_x,1), max(br_y-tl_y,1)
    sat = bg.crop((tl_x,tl_y,br_x,br_y)).resize((IMG_SIZE,IMG_SIZE), Image.LANCZOS).convert("RGBA")
    draw = ImageDraw.Draw(sat, "RGBA")
    cx, cy = IMG_SIZE//2, IMG_SIZE//2
    draw_marker(draw, cx, cy, STYLES[vtype])
    font = get_font(20)
    draw.rectangle([0,0,IMG_SIZE,32], fill=(0,0,0,160))
    draw.text((8,4), label, fill=STYLES[vtype]["color"]+(255,), font=font)
    out = OUT_DIR/out_name
    sat.convert("RGB").save(str(out), "PNG")
    print(f"Saved -> {out}")

if __name__ == "__main__":
    render_thumb("/tmp/combine_track.csv", "Combine", "thumb_combine.png", "Combine")
    render_thumb("/tmp/kart_pair_track.csv", "Grain Kart", "thumb_grainkart.png", "Grain Kart")
    render_thumb("/tmp/truck_track.csv", "Truck", "thumb_truck.png", "Truck")
