"""Viewer layout for the quadtree mosaic: ``bae viewer``.

Renders a quadtree plan in a 16:9 "viewer" layout: the mosaic on the left
(4:3), and on the right the original frame, the regions the tiles of the
current frame come from (area share per region, smoothed over time) and a
world map with the location of every tile in the frame. The footer shows
tile/scene/region counts, the tile sizes in use, time code and frame number.

``--scale 1`` renders 1920x1080, ``--scale 1.3333`` renders 2560x1440 (all
layout constants, line widths, circle radii and font sizes scale; the mosaic
is rendered natively at the scaled size). For 1440p, build the hi-res cache
with ``bae quadtree hires --hires-size 256`` (or larger) first, so the
biggest tiles are not upscaled.

Examples::

    bae viewer --frames 400,1500,3000            stills to $BAE_DATA/out/viewer/
    bae viewer --video --scale 1.3333            full 1440p master (x264, CRF 16)
    bae viewer --video --start 900 --limit 300   a 10 s clip
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from badapple_earth import paths

ASSETS = Path(__file__).resolve().parent / "assets"
FPS = 30

# Base layout at 1920x1080 (scale 1); everything is multiplied by --scale.
BASE = dict(
    VW=1920, VH=1080,
    MX=20, MY=64, MW=1280, MH=960,          # mosaic
    PX=1324, PW=576,                        # right panel
    OY=84, OH=432,                          # original frame
    RY=552, RROW=24,                        # "regions in this frame" rows
    MAPY=766,                               # world map (to the bottom of the mosaic)
)
REGION_ROWS = 7
BAR_FULL = 0.5          # a bar spans the full width at this share
SMOOTH = 7              # centred moving average over +-SMOOTH frames
REORDER_MARGIN = 0.002  # small hysteresis so near-equal regions do not swap every frame
LAT0, LAT1 = 75.0, -60.0  # world map latitude range (Miller projection)

BG = (12, 11, 10)                            # BGR
AMBER = (64, 190, 255)
AMBER_RGB = (255, 190, 64)
MAP_BG, MAP_GRID, MAP_LAND, MAP_SCENE = (20, 18, 16), (34, 31, 28), (52, 48, 44), (95, 90, 85)
TILE_DOT = (60, 150, 230)

REGION = {
    "mekong_delta": "Mekong Delta", "danube_delta": "Danube Delta",
    "straight_coast": "Straight Coast", "desert_wadis": "Desert Wadis",
    "pannonian_fields": "Pannonian Fields", "great_salt_lake": "Great Salt Lake",
    "mesopotamia_canals": "Mesopotamia", "fjord_coast": "Fjord Coast",
    "river_delta": "Nile Delta", "urban_grid": "Urban Grid",
    "mississippi_braid": "Mississippi", "florida_everglades": "Everglades",
    "louisiana_marsh": "Louisiana Marsh", "atacama_salars": "Atacama Salars",
    "amazon_braid": "Amazon", "tuscany_parcels": "Tuscany",
    "california_central": "Central Valley", "arabian_pivots": "Arabian Pivots",
    "netherlands_polders": "Dutch Polders", "sahel_wadis": "Sahel Wadis",
    "okavango_fan": "Okavango Delta", "tropical_confluence": "Tropical Confluence",
    "kimberley_coast": "Kimberley Coast", "yellow_river_fan": "Yellow River",
    "patagonia_steppe": "Patagonia", "murray_irrigation": "Murray Irrigation",
    "ganges_braid": "Ganges", "ukraine_fields": "Ukrainian Fields",
    "namib_coast": "Namib Coast", "mountain_ridges": "Mountain Ridges",
    "parcel_landscape": "Parcel Landscape", "po_delta": "Po Delta", "volga_delta": "Volga Delta",
    "texas_pivots": "Texas Pivots", "yangtze_delta": "Yangtze Delta",
    "punjab_canals": "Punjab Canals", "iceland_sands": "Iceland Sandur",
    "sahara_erg": "Sahara Erg",
}


def region_name(key: str) -> str:
    return REGION.get(key, key.replace("_", " ").title())


# -------------------------------------------------------------------- fonts --
FONT_DIRS = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
             Path.home() / ".local/share/fonts", Path.home() / ".fonts",
             Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
# style -> (Noto file, fontconfig pattern, DejaVu file)
FONT_STYLES = {
    "sans-bold": ("NotoSans-Bold.ttf", "Noto Sans:style=Bold", "DejaVuSans-Bold.ttf"),
    "sans-semibold": ("NotoSans-SemiBold.ttf", "Noto Sans:style=SemiBold", "DejaVuSans-Bold.ttf"),
    "sans-black": ("NotoSans-Black.ttf", "Noto Sans:style=Black", "DejaVuSans-Bold.ttf"),
    "sans-regular": ("NotoSans-Regular.ttf", "Noto Sans:style=Regular", "DejaVuSans.ttf"),
    "mono-regular": ("NotoSansMono-Regular.ttf", "Noto Sans Mono:style=Regular",
                     "DejaVuSansMono.ttf"),
    "mono-medium": ("NotoSansMono-Medium.ttf", "Noto Sans Mono:style=Medium", "DejaVuSansMono.ttf"),
    "mono-semibold": ("NotoSansMono-SemiBold.ttf", "Noto Sans Mono:style=SemiBold",
                      "DejaVuSansMono-Bold.ttf"),
    "mono-bold": ("NotoSansMono-Bold.ttf", "Noto Sans Mono:style=Bold", "DejaVuSansMono-Bold.ttf"),
}


@functools.lru_cache(maxsize=1)
def _font_index() -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for d in FONT_DIRS:
        if d.is_dir():
            for p in d.rglob("*.[ot]tf"):
                idx.setdefault(p.name, p)
    return idx


def _fc_match(pattern: str, want: str) -> Path | None:
    try:
        r = subprocess.run(["fc-match", "-f", "%{file}", pattern], capture_output=True,
                           text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    p = Path(r.stdout.strip())
    return p if r.returncode == 0 and p.name == want and p.is_file() else None


@functools.lru_cache(maxsize=None)
def find_font(style: str) -> Path:
    """Noto Sans / Noto Sans Mono in ``style``, falling back to DejaVu."""
    noto, pattern, dejavu = FONT_STYLES[style]
    idx = _font_index()
    dejavu_pattern = (("DejaVu Sans Mono" if "Mono" in dejavu else "DejaVu Sans")
                      + (":style=Bold" if "Bold" in dejavu else ""))
    for want, pat in ((noto, pattern), (dejavu, dejavu_pattern)):
        p = idx.get(want) or _fc_match(pat, want)
        if p is not None:
            return p
    raise SystemExit(f"no font found for '{style}': install Noto Sans + Noto Sans Mono "
                     f"(e.g. google-noto-sans-fonts / fonts-noto-core) or DejaVu fonts")


def font(style: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(find_font(style)), max(6, int(round(size))))


# ------------------------------------------------------------------- layout --
class Layout:
    """All layout constants at a given scale (``L.MW`` etc.), plus scaled fonts."""

    def __init__(self, scale: float):
        self.s = scale
        for k, v in BASE.items():
            setattr(self, k, int(round(v * scale)))
        self.VW, self.VH = self.VW + self.VW % 2, self.VH + self.VH % 2   # even for yuv420p
        self.MAPH = self.MY + self.MH - self.MAPY
        self.lw = max(1, int(round(scale)))
        self.f_title = font("sans-bold", 26 * scale)
        self.f_label = font("mono-semibold", 13 * scale)
        self.f_small = font("mono-regular", 14 * scale)
        self.f_med = font("mono-medium", 15 * scale)
        self.f_region = font("sans-semibold", 16 * scale)
        self.f_pct = font("mono-medium", 15 * scale)

    def px(self, v: float) -> int:
        return int(round(v * self.s))


# ---------------------------------------------------------------- world map --
def _miller(lat: np.ndarray) -> np.ndarray:
    return 1.25 * np.log(np.tan(np.pi / 4 + 0.4 * np.radians(lat)))


def map_xy(lay: Layout, lat: Any, lon: Any) -> tuple[np.ndarray, np.ndarray]:
    y0, y1 = _miller(np.float64(LAT0)), _miller(np.float64(LAT1))
    x = (np.asarray(lon, np.float64) + 180.0) / 360.0 * lay.PW
    y = (y0 - _miller(np.asarray(lat, np.float64))) / (y0 - y1) * lay.MAPH
    return x, y


def world_map(lay: Layout, scene_ll: np.ndarray) -> np.ndarray:
    img = np.full((lay.MAPH, lay.PW, 3), MAP_BG, np.uint8)
    for lon in range(-180, 181, 30):
        x = int(round(float(map_xy(lay, 0, lon)[0])))
        cv2.line(img, (x, 0), (x, lay.MAPH), MAP_GRID, lay.lw)
    for lat in range(-60, 76, 30):
        y = int(round(float(map_xy(lay, lat, 0)[1])))
        cv2.line(img, (0, y), (lay.PW, y), MAP_GRID, lay.lw)
    gj = json.loads((ASSETS / "ne_110m_land.geojson").read_text(encoding="utf-8"))
    for f in gj["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            r = np.array(poly[0], np.float64)
            x, y = map_xy(lay, np.clip(r[:, 1], -85, 85), r[:, 0])
            pts = np.stack([x, y], 1).round().astype(np.int32)
            cv2.fillPoly(img, [pts], MAP_LAND, lineType=cv2.LINE_AA)
    for lat, lon in scene_ll:
        x, y = map_xy(lay, lat, lon)
        cv2.circle(img, (int(x), int(y)), lay.px(2), MAP_SCENE, -1, cv2.LINE_AA)
    return img


# ------------------------------------------------------------- index helpers --
def window_latlon(meta: Sequence[dict]) -> np.ndarray:
    """Window centres ``[N, 2]`` (lat, lon): ``index/latlon.npy`` or computed from the meta."""
    p = paths.INDEX / "latlon.npy"
    if p.exists():
        ll = np.load(p)
        if len(ll) == len(meta):
            return ll
    from rasterio.warp import transform as warp_transform

    print("index/latlon.npy missing, computing window centres from meta.json", flush=True)
    ll = np.zeros((len(meta), 2), np.float64)
    by_crs: dict[str, list[int]] = {}
    for k, m in enumerate(meta):
        by_crs.setdefault(m["crs"], []).append(k)
    for crs, ks in by_crs.items():
        xs, ys = [], []
        for k in ks:
            t, size = meta[k]["transform"], meta[k]["window"][2]
            # the window transform's origin is the window's top-left corner
            xs.append(t[2] + t[0] * size / 2)
            ys.append(t[5] + t[4] * size / 2)
        lon, lat = warp_transform(crs, "EPSG:4326", xs, ys)
        ll[ks, 0], ll[ks, 1] = lat, lon
    return ll.astype(np.float32)


def scene_items(ids: Sequence[str]) -> dict[str, dict]:
    items = {}
    for sid in ids:
        try:
            items[sid] = json.loads((paths.SCENES / sid / "item.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            items[sid] = {}
    return items


def find_plan(name: str) -> Path:
    p = Path(name).expanduser()
    if p.is_absolute() or p.parent != Path("."):
        if not p.exists():
            raise SystemExit(f"plan not found: {p}")
        return p.resolve()
    found = sorted(paths.RUNS.glob(f"qt_*/{name}"))
    if not found:
        raise SystemExit(f"plan '{name}' not found under {paths.RUNS}/qt_*/ "
                         f"(run `bae quadtree plan` first)")
    pref = [f for f in found if f.parent.name == "qt_8x6_d4"]
    return (pref or found)[0]


# ------------------------------------------------------------ region panel --
class RegionTrack:
    """Smoothed area share per region and a stable display order for every frame."""

    def __init__(self, pl: Any, win_region: np.ndarray, n_regions: int):
        n = len(pl)
        counts = np.diff(pl.ptr)
        frame = np.repeat(np.arange(n), counts)
        L = np.searchsorted(pl.off, pl.node, side="right") - 1
        area = 0.25 ** L.astype(np.float64)
        reg = win_region[pl.cand >> 3]
        raw = np.bincount(frame * n_regions + reg, weights=area,
                          minlength=n * n_regions).reshape(n, n_regions)
        raw /= np.maximum(raw.sum(1, keepdims=True), 1e-9)
        cs = np.concatenate([np.zeros((1, n_regions)), np.cumsum(raw, 0)])
        lo = np.clip(np.arange(n) - SMOOTH, 0, n)
        hi = np.clip(np.arange(n) + SMOOTH + 1, 0, n)
        self.share = ((cs[hi] - cs[lo]) / (hi - lo)[:, None]).astype(np.float32)
        # stable order: adjacent swaps only when the lower one leads by a margin
        order = list(np.argsort(-self.share[0], kind="stable"))
        self.order = np.empty((n, n_regions), np.int16)
        for i in range(n):
            s = self.share[i]
            for _ in range(n_regions):
                moved = False
                for k in range(n_regions - 1):
                    if s[order[k + 1]] > s[order[k]] + REORDER_MARGIN:
                        order[k], order[k + 1] = order[k + 1], order[k]
                        moved = True
                if not moved:
                    break
            self.order[i] = order


# ------------------------------------------------------------------- viewer --
class Viewer:
    def __init__(self, plan: Path, lay: Layout, grout: float, hires_size: int | None,
                 use_hires: bool):
        from badapple_earth.mosaic import build_frames
        from badapple_earth.quadtree import Plan, TileCache

        self.lay = lay
        self.grout = grout
        self.pl = Plan(plan, lay.MW, lay.MH)
        self.n = len(self.pl)
        self.tc = TileCache.for_plan(plan, hires_size, use_hires)
        self.frames = build_frames()
        self.meta = json.loads((paths.INDEX / "meta.json").read_text(encoding="utf-8"))
        self.ll = window_latlon(self.meta)
        src_ids = sorted({m["source_id"] for m in self.meta})
        self.items = scene_items(src_ids)
        self.regions = sorted({m["region"] for m in self.meta})
        rix = {r: k for k, r in enumerate(self.regions)}
        self.win_region = np.array([rix[m["region"]] for m in self.meta], np.int32)
        sidx = {s: k for k, s in enumerate(src_ids)}
        self.win_scene = np.array([sidx[m["source_id"]] for m in self.meta], np.int32)
        t0 = time.time()
        self.track = RegionTrack(self.pl, self.win_region, len(self.regions))
        print(f"region shares: {time.time() - t0:.1f}s", flush=True)
        scene_ll = []
        for s in src_ids:
            bb = self.items[s].get("bbox")
            if bb:
                scene_ll.append([(bb[1] + bb[3]) / 2, (bb[0] + bb[2]) / 2])
            else:
                k = int(np.flatnonzero(self.win_scene == sidx[s])[0])
                scene_ll.append(list(self.ll[k]))
        self.base = self._background(world_map(lay, np.array(scene_ll)))

    def _years(self) -> str:
        ys = sorted({str(it.get("datetime", ""))[:4] for it in self.items.values()
                     if it.get("datetime")})
        if not ys:
            return ""
        return ys[0] if ys[0] == ys[-1] else f"{ys[0]}–{ys[-1]}"

    def _background(self, wmap: np.ndarray) -> np.ndarray:
        lay = self.lay
        img = Image.new("RGB", (lay.VW, lay.VH), BG[::-1])
        d = ImageDraw.Draw(img)
        d.text((lay.MX, lay.px(10)), "BAD APPLE!!  /  EARTH QUADTREE", font=lay.f_title,
               fill=(238, 238, 238))
        gsd = float(self.meta[0].get("gsd_m", 10.0))
        d.text((lay.MX + lay.px(2), lay.px(44)),
               f"SENTINEL-2 L2A   ·   {gsd:g} M/PX   ·   TRUE COLOR   ·   "
               f"{len(self.meta):,} WINDOWS FROM {len(self.items)} SCENES",
               font=lay.f_small, fill=(110, 110, 110))
        d.text((lay.VW - lay.px(20), lay.px(18)),
               f"CONTAINS MODIFIED COPERNICUS SENTINEL DATA {self._years()}".rstrip(),
               font=lay.f_label, fill=AMBER_RGB, anchor="ra")
        for y, t in ((lay.OY, "ORIGINAL"), (lay.RY, "REGIONS IN THIS FRAME"),
                     (lay.MAPY, "WHERE THE TILES COME FROM")):
            d.text((lay.PX, y - lay.px(18)), t, font=lay.f_label, fill=(150, 150, 150))
        y = lay.MY + lay.MH + lay.px(4)
        d.line([(0, y), (lay.VW, y)], fill=(32, 32, 32), width=lay.lw)
        arr = np.array(img)[..., ::-1].copy()
        arr[lay.MAPY:lay.MAPY + lay.MAPH, lay.PX:lay.PX + lay.PW] = wmap
        return arr

    def mosaic(self, i: int) -> np.ndarray:
        from badapple_earth.quadtree import render_frame
        return render_frame(self.tc, self.pl, i, self.grout)

    def frame(self, i: int) -> np.ndarray:
        lay, pl = self.lay, self.pl
        out = self.base.copy()
        out[lay.MY:lay.MY + lay.MH, lay.MX:lay.MX + lay.MW] = self.mosaic(i)
        g = np.asarray(self.frames[i])
        out[lay.OY:lay.OY + lay.OH, lay.PX:lay.PX + lay.PW] = cv2.cvtColor(
            cv2.resize(g, (lay.PW, lay.OH), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)

        L, _, _, cand, _, _ = pl.leaves(i)
        wins = cand >> 3
        area = 1.0 / (4.0 ** L)

        # world map: every tile of the frame, circle size by tile area (big ones on top)
        mx, my = map_xy(lay, self.ll[wins, 0], self.ll[wins, 1])
        for k in np.argsort(area, kind="stable"):
            rad = lay.s * (2 + 5 * np.sqrt(area[k] / area.max()))
            cv2.circle(out, (lay.PX + int(mx[k]), lay.MAPY + int(my[k])), int(round(rad)),
                       TILE_DOT, lay.lw, cv2.LINE_AA)

        # region bars
        share = self.track.share[i]
        order = [int(r) for r in self.track.order[i] if share[r] >= 0.0005]
        shown, rest = order[:REGION_ROWS], order[REGION_ROWS:]
        bx0 = lay.PX + lay.px(196)
        bx1 = lay.PX + lay.PW - lay.px(72)
        bh = lay.px(10)
        for k, r in enumerate(shown):
            yc = lay.RY + k * lay.RROW + lay.RROW // 2
            cv2.rectangle(out, (bx0, yc - bh // 2), (bx1, yc + bh // 2), (30, 28, 26), -1)
            frac = min(1.0, float(share[r]) / BAR_FULL)
            xe = bx0 + int(round((bx1 - bx0) * frac))
            if xe > bx0:
                cv2.rectangle(out, (bx0, yc - bh // 2), (xe, yc + bh // 2), AMBER, -1)

        pim = Image.fromarray(out[..., ::-1])
        d = ImageDraw.Draw(pim)
        for k, r in enumerate(shown):
            yc = lay.RY + k * lay.RROW + lay.RROW // 2
            d.text((lay.PX, yc), region_name(self.regions[r]), font=lay.f_region,
                   fill=(235, 235, 235), anchor="lm")
            d.text((lay.PX + lay.PW, yc), f"{100 * share[r]:4.1f} %", font=lay.f_pct,
                   fill=AMBER_RGB, anchor="rm")
        if rest:
            yc = lay.RY + len(shown) * lay.RROW + lay.RROW // 2
            d.text((lay.PX, yc), f"+{len(rest)} more   ·   {100 * share[rest].sum():.1f} %",
                   font=lay.f_small, fill=(130, 130, 130), anchor="lm")

        scenes = np.unique(self.win_scene[wins])
        regions = np.unique(self.win_region[wins])
        d.text((lay.PX + lay.PW, lay.MAPY - lay.px(18)), f"{len(scenes)} SCENES IN FRAME",
               font=lay.f_label, fill=(150, 150, 150), anchor="ra")
        lv = np.bincount(L, minlength=pl.depth)
        fy0 = lay.MY + lay.MH + lay.px(16)
        white = (235, 235, 235)
        d.text((lay.MX, fy0), f"TILES {len(cand):4d}", font=lay.f_med, fill=white)
        d.text((lay.MX + lay.px(170), fy0), f"SCENES {len(scenes):3d}", font=lay.f_med, fill=white)
        d.text((lay.MX + lay.px(320), fy0), f"REGIONS {len(regions):2d}", font=lay.f_med,
               fill=white)
        sizes = "  ".join(f"{int(round(lay.MW / (pl.bc << k)))}px×{lv[k]}" for k in range(pl.depth))
        d.text((lay.MX + lay.px(500), fy0 + lay.px(2)), "TILE SIZES  " + sizes,
               font=lay.f_small, fill=(140, 140, 140))
        ts = i / FPS
        d.text((lay.VW - lay.px(20), fy0),
               f"{int(ts // 60):02d}:{ts % 60:05.2f}   ·   FRAME {i + 1:4d} / {self.n}",
               font=lay.f_med, fill=(150, 150, 150), anchor="ra")
        return np.array(pim)[..., ::-1]


# ------------------------------------------------------------------ encoding --
SETPARAMS = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-color_range", "tv"]


def video_encoder_args(enc: str, crf: int, preset: str) -> list[str]:
    """Encoder options; RGB -> YUV uses the BT.709 matrix and the output is tagged BT.709."""
    if enc == "x264":
        return ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p," + SETPARAMS,
                "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high",
                "-pix_fmt", "yuv420p"] + BT709
    codec = "hevc_vaapi" if enc == "hevc_vaapi" else "h264_vaapi"
    return ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=nv12," + SETPARAMS + ",hwupload",
            "-c:v", codec, "-qp", str(crf)] + BT709


_V: dict[str, Any] = {}


def _one(i: int) -> bytes:
    return _V["v"].frame(i).tobytes()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bae viewer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default="qt_v2.npz",
                   help="plan file name under $BAE_DATA/runs/qt_*/ or a path")
    p.add_argument("--scale", type=float, default=1.0,
                   help="1 = 1920x1080, 1.3333 = 2560x1440")
    p.add_argument("--grout", type=float, default=0.65, help="brightness of tile borders")
    p.add_argument("--hires-size", type=int, default=0,
                   help="hi-res cache to use (0 = the largest one found)")
    p.add_argument("--no-hires", action="store_true", help="use 128 px tiles only")
    p.add_argument("--frames", default="400,1500,3000,4500", help="stills: frame indices")
    p.add_argument("--video", action="store_true", help="render a video instead of stills")
    p.add_argument("--start", type=int, default=0, help="video: first frame")
    p.add_argument("--limit", type=int, default=0, help="video: number of frames (0 = to the end)")
    p.add_argument("--encoder", choices=["x264", "vaapi", "hevc_vaapi"], default="x264")
    p.add_argument("--crf", type=int, default=16, help="x264 CRF (or VAAPI QP)")
    p.add_argument("--preset", default="slow", help="x264 preset")
    p.add_argument("--vaapi-device", default="/dev/dri/renderD128")
    p.add_argument("--jobs", type=int, default=0, help="worker processes (0 = cores - 1)")
    p.add_argument("--out", default="", help="output file (video) or directory (stills)")
    a = p.parse_args(argv)
    paths.ensure_dirs()

    plan = find_plan(a.plan)
    lay = Layout(a.scale)
    print(f"plan {plan}  ->  {lay.VW}x{lay.VH}", flush=True)
    v = Viewer(plan, lay, a.grout, a.hires_size or None, not a.no_hires)

    if not a.video:
        od = Path(a.out) if a.out else paths.OUT / "viewer"
        od.mkdir(parents=True, exist_ok=True)
        for i in [int(x) for x in a.frames.split(",") if x.strip()]:
            f = od / f"{plan.stem}_viewer_{lay.VH}p_{i:05d}.png"
            cv2.imwrite(str(f), v.frame(i))
            print(f)
        return

    start = max(0, min(a.start, v.n - 1))
    n = v.n - start if not a.limit else min(a.limit, v.n - start)
    out = Path(a.out) if a.out else paths.OUT / f"bad_apple_{plan.stem}_viewer_{lay.VH}p.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    hw = ["-vaapi_device", a.vaapi_device] if "vaapi" in a.encoder else []
    if paths.VIDEO.exists():
        aud = (["-ss", f"{start / FPS:.3f}"] if start else []) + ["-i", str(paths.VIDEO)]
        amap = ["-map", "1:a?", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"]
    else:
        print(f"warning: {paths.VIDEO} not found, rendering without audio", flush=True)
        aud, amap = [], []
    cmd = (["ffmpeg", "-y", "-v", "error"] + hw +
           ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{lay.VW}x{lay.VH}",
            "-framerate", str(FPS), "-i", "-"] + aud + ["-map", "0:v"] +
           video_encoder_args(a.encoder, a.crf, a.preset) + amap +
           ["-r", str(FPS), "-t", f"{n / FPS:.3f}", "-movflags", "+faststart", str(out)])
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None
    _V["v"] = v
    jobs = a.jobs or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    with mp.get_context("fork").Pool(jobs) as pool:
        for k, buf in enumerate(pool.imap(_one, range(start, start + n), chunksize=4)):
            ff.stdin.write(buf)
            if k % 300 == 0:
                el = time.time() - t0
                print(f"  viewer {k}/{n}  {el:.0f}s  ETA {el / max(1, k) * (n - k):.0f}s",
                      flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"done: {out}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
