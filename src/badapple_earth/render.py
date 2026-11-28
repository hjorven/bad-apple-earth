"""Fast renderer for grid plans (``bae grid-render``).

Reads the 128 px windows from ``index/bgr128.npy`` through a memory map (no
image decoding per cell), applies the D4 orientation and the tone parameters
``(a, b)`` stored in the plan, and pipes raw frames straight into ffmpeg (no
intermediate image folder). The audio track is taken from the source video.

Layouts:
  clean  mosaic only (cols*cell x rows*cell)
  split  mosaic plus a small original in the bottom-right corner
  still  single PNGs for ``--frames`` (preview)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from . import paths
from .mosaic import build_frames, d4

_LUMA_BGR = np.array([0.114, 0.587, 0.299], np.float32)
DEFAULT_VAAPI_DEVICE = "/dev/dri/renderD128"


class TileCache:
    """LRU cache of oriented, resized tiles (float32 BGR, ``cell x cell``),
    keyed by candidate index ``window*8 + orientation``."""

    def __init__(self, bgr: np.ndarray, cell: int, size: int = 20000):
        self.bgr, self.cell, self.size = bgr, cell, size
        self.lru: OrderedDict[int, np.ndarray] = OrderedDict()

    def get(self, cand: int) -> np.ndarray:
        t = self.lru.get(cand)
        if t is not None:
            self.lru.move_to_end(cand)
            return t
        img = np.ascontiguousarray(d4(np.asarray(self.bgr[cand >> 3]), cand & 7))
        t = cv2.resize(img, (self.cell, self.cell), interpolation=cv2.INTER_AREA)
        t = t.astype(np.float32)
        self.lru[cand] = t
        if len(self.lru) > self.size:
            self.lru.popitem(last=False)
        return t


def tone_apply(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply ``y = a*x + 255*b`` to a BGR float image.

    Channel overflow is not clipped (that would turn bright yellow/orange
    into a hue shift); instead the pixel is scaled down until its largest
    channel is 255 and the luminance lost by that is added back uniformly to
    all channels, i.e. the colour desaturates towards white with its hue
    preserved."""
    return tone_apply_map(x, a, b)


def tone_apply_map(x: np.ndarray, a, b) -> np.ndarray:
    """Like :func:`tone_apply`, but ``a``/``b`` may be per-pixel arrays
    (broadcastable to ``x[..., :1]``)."""
    y = x * a + 255.0 * b
    m = y.max(-1, keepdims=True)
    over = m > 255.0
    if not over.any():
        return y
    lum = y @ _LUMA_BGR
    ys = y * np.where(over, 255.0 / np.maximum(m, 1e-3), 1.0)
    lum_s = ys @ _LUMA_BGR
    lost = np.clip(lum - lum_s, 0, None)[..., None]
    # add the lost luminance uniformly (= desaturate towards white)
    t = np.clip(lost / np.maximum(255.0 - lum_s[..., None], 1e-3), 0, 1)
    return ys + (255.0 - ys) * t


def render_mosaic(tc: TileCache, cand: np.ndarray, ga: np.ndarray, gb: np.ndarray,
                  cols: int, rows: int, grid: bool = False) -> np.ndarray:
    """Assemble one frame from per-cell candidates and tone parameters
    (same model as the search: ``y = a*x + 255*b`` per channel)."""
    cs = tc.cell
    raw = np.empty((rows * cs, cols * cs, 3), np.float32)
    for k in range(cols * rows):
        r, c = divmod(k, cols)
        raw[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs] = tc.get(int(cand[k]))
    am = np.repeat(np.repeat(np.asarray(ga, np.float32).reshape(rows, cols), cs, 0), cs, 1)
    bm = np.repeat(np.repeat(np.asarray(gb, np.float32).reshape(rows, cols), cs, 0), cs, 1)
    out = np.clip(tone_apply_map(raw, am[..., None], bm[..., None]), 0, 255).astype(np.uint8)
    if grid:
        out[::cs, :] = (out[::cs, :] * 0.6).astype(np.uint8)
        out[:, ::cs] = (out[:, ::cs] * 0.6).astype(np.uint8)
    return out


def add_inset(img: np.ndarray, gray: np.ndarray, frac: float = 0.22) -> np.ndarray:
    """Draw the original frame (``frac`` of the width) in the bottom-right corner."""
    h, w = img.shape[:2]
    iw = int(w * frac)
    ih = int(iw * gray.shape[0] / gray.shape[1])
    small = cv2.cvtColor(cv2.resize(gray, (iw, ih), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_GRAY2BGR)
    m = max(6, w // 160)
    y0, x0 = h - ih - m, w - iw - m
    img[y0 - 2:y0 + ih + 2, x0 - 2:x0 + iw + 2] = 20
    img[y0:y0 + ih, x0:x0 + iw] = small
    return img


def encoder_args(enc: str, crf: int) -> list[str]:
    """ffmpeg video encoder options. ``crf`` is the x264 CRF or the VAAPI QP.

    VAAPI encoders also need ``vaapi_input_args`` before the inputs."""
    if enc == "vaapi":      # GPU H.264 encoder: leaves the CPU free for rendering
        return ["-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-qp", str(crf)]
    if enc == "hevc_vaapi":
        return ["-vf", "format=nv12,hwupload", "-c:v", "hevc_vaapi", "-qp", str(crf)]
    # yuv420p needs even dimensions (e.g. 9 rows x 45 px = 405): pad by one pixel if odd
    return ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "medium",
            "-crf", str(crf), "-pix_fmt", "yuv420p"]


def vaapi_input_args(enc: str, device: str = DEFAULT_VAAPI_DEVICE) -> list[str]:
    """``-vaapi_device`` option for VAAPI encoders (empty for x264). Exits
    with a hint if the render node does not exist."""
    if "vaapi" not in enc:
        return []
    if not Path(device).exists():
        raise SystemExit(f"VAAPI device {device} not found. Use --encoder x264 (works "
                         "everywhere), or pass --vaapi-device /dev/dri/renderD129 etc.")
    return ["-vaapi_device", device]


# --- parallel workers (fork: memory maps and the plan are shared) ----------
_W: dict = {}


def _render_one(i: int) -> bytes:
    w = _W
    img = render_mosaic(w["tc"], w["cand"][i], w["ga"][i], w["gb"][i],
                        w["cols"], w["rows"], w["grid"])
    if w["layout"] == "split":
        img = add_inset(img, np.asarray(w["frames"][i]))
    return img.tobytes()


def resolve_run(run: str) -> Path:
    """A run directory given as a path, or as a name below ``$BAE_DATA/runs``."""
    p = Path(run).expanduser()
    if not p.is_absolute() and not p.exists():
        p = paths.RUNS / run
    return p


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bae grid-render", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="grid_12x9_F16_g1",
                   help="run directory containing the plan, or its name under $BAE_DATA/runs")
    p.add_argument("--plan", default="plan.npz")
    p.add_argument("--cell", type=int, default=45, help="pixels per cell")
    p.add_argument("--layout", choices=["clean", "split", "still"], default="split")
    p.add_argument("--grid", action="store_true", help="darken the cell borders")
    p.add_argument("--frames", default="400,1200",
                   help="still: comma-separated frame indices")
    p.add_argument("--limit", type=int, default=0, help="only the first N frames (0 = all)")
    p.add_argument("--crf", type=int, default=18, help="quality (x264 CRF or VAAPI QP)")
    p.add_argument("--encoder", choices=["x264", "vaapi", "hevc_vaapi"], default="x264",
                   help="x264 (CPU, works everywhere), vaapi = h264_vaapi, hevc_vaapi")
    p.add_argument("--vaapi-device", default=DEFAULT_VAAPI_DEVICE)
    p.add_argument("--jobs", type=int, default=0, help="render processes (0 = all cores - 1)")
    p.add_argument("--out", default="",
                   help="output file (video) or directory (stills); default under $BAE_DATA/out")
    a = p.parse_args(argv)

    run = resolve_run(a.run)
    plan_file = run / a.plan
    if not plan_file.exists():
        raise SystemExit(f"plan not found: {plan_file}")
    P = np.load(plan_file)
    meta = json.loads(str(P["meta"]))
    cand = P["cand"]
    ga, gb = P["a"].astype(np.float32), P["b"].astype(np.float32)
    cols, rows = meta["cols"], meta["rows"]
    n = len(cand) if not a.limit else min(a.limit, len(cand))
    tc = TileCache(np.load(paths.INDEX / "bgr128.npy", mmap_mode="r"), a.cell)
    frames = build_frames()
    tag = f"{run.name}_{Path(a.plan).stem}"

    if a.layout == "still":
        ids = [int(x) for x in a.frames.split(",") if x.strip()]
        out_dir = Path(a.out) if a.out else paths.OUT / "stills"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in ids:
            if not 0 <= i < len(cand):
                raise SystemExit(f"frame {i} outside the plan (0..{len(cand) - 1})")
            img = render_mosaic(tc, cand[i], ga[i], gb[i], cols, rows, a.grid)
            img = add_inset(img, np.asarray(frames[i]))
            path = out_dir / f"{tag}_frame{i:05d}.png"
            cv2.imwrite(str(path), img)
            print(path)
        return

    W, H = cols * a.cell, rows * a.cell
    out = Path(a.out) if a.out else paths.OUT / f"bad_apple_{tag}_{a.layout}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = (["ffmpeg", "-y", "-v", "error"] + vaapi_input_args(a.encoder, a.vaapi_device) +
           ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-framerate", "30",
            "-i", "-", "-i", str(paths.VIDEO), "-map", "0:v", "-map", "1:a?"] +
           encoder_args(a.encoder, a.crf) +
           ["-c:a", "aac", "-t", f"{n / 30.0:.3f}", str(out)])
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    jobs = a.jobs or max(1, (os.cpu_count() or 2) - 1)
    _W.update(tc=tc, cand=cand, ga=ga, gb=gb, cols=cols, rows=rows, grid=a.grid,
              layout=a.layout, frames=frames)
    t0 = time.time()
    try:
        with mp.get_context("fork").Pool(jobs) as pool:
            for i, buf in enumerate(pool.imap(_render_one, range(n), chunksize=8)):
                ff.stdin.write(buf)
                if i % 300 == 0:
                    el = time.time() - t0
                    print(f"  render {i}/{n}  {el:.0f}s  ETA {el / max(1, i) * (n - i):.0f}s",
                          flush=True)
        ff.stdin.close()
    except BrokenPipeError:
        pass
    if ff.wait() != 0:
        hint = " (try --encoder x264)" if "vaapi" in a.encoder else ""
        raise SystemExit(f"ffmpeg failed{hint}")
    print(f"done: {out}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
