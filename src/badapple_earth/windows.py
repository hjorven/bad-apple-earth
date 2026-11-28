"""Cut the tile index: square windows from every downloaded scene.

Every scene ``$BAE_DATA/scenes/<id>/visual.tif`` (10980 x 10980 px at 10 m)
is read at full resolution in horizontal strips. Windows of ``--size`` px
(default 384 px = 3.84 km) are placed on a ``--stride`` grid (default 256 px)
over the whole scene. Each window is styled at source resolution
(:func:`apply_natural`), downsampled to 128 px with ``INTER_AREA`` and kept
only if it passes :func:`window_valid` (no no-data, clouds or blank water and
at least one straight line segment).

Outputs in ``$BAE_DATA/index/`` (all in the same order):

* ``bgr128.npy``      uint8 ``[N, 128, 128, 3]`` styled windows, BGR
* ``meta.json``       list of dicts: tile_id, source_id, region, window,
                      crs, transform, gsd_m, datetime, cloud_cover
* ``latlon.npy``      float32 ``[N, 2]`` latitude/longitude of window centres
* ``nodata_frac.npy`` float32 ``[N]`` share of near-black pixels per window

:func:`read_window` re-reads a single window at any output size with the same
style, which is how the hi-res quadtree cache gets sharper tiles.
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

from badapple_earth import paths

CANON = 128            # stored window size in px
WINDOW = 384           # default window size in scene px
STRIDE = 256           # default window stride in scene px
LSD_LEN = 12.0         # minimum line segment length on the 128 px preview
NODATA_LEVEL = 8       # max(BGR) below this counts as no-data
STRIP_ROWS = 8         # window rows read per strip (memory vs. re-reads)

REJECT_REASONS = ("dark", "bright", "flat", "white", "black", "no_lines")


# --------------------------------------------------------------------------
# Style and validity
# --------------------------------------------------------------------------

def apply_natural(bgr: np.ndarray) -> np.ndarray:
    """The 'natural' look: gentle CLAHE on Lab lightness plus +12 % saturation.

    Applied at source resolution before any downsampling, exactly as during
    rendering, so index previews and rendered tiles look identical.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.12, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


@functools.lru_cache(maxsize=1)
def _lsd(pid: int) -> cv2.LineSegmentDetector:
    """One line segment detector per process."""
    return cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)


def has_line(gray: np.ndarray, min_len: float = LSD_LEN) -> bool:
    """True if LSD finds at least one segment of ``min_len`` px or longer."""
    segs = _lsd(os.getpid()).detect(gray)[0]
    if segs is None:
        return False
    s = np.asarray(segs, np.float32).reshape(-1, 4)
    return bool((np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) >= min_len).any())


def window_reject(raw: np.ndarray) -> str | None:
    """Reason to reject an unstyled 128 px BGR window, or None if it is valid.

    Rejects no-data black and cloud/salt white, dull or flat windows and
    windows without any straight structure (LSD segment of >= 12 px).
    """
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if mean < 45.0:
        return "dark"
    if mean > 195.0:
        return "bright"
    if float(gray.std()) < 12.0:
        return "flat"
    if float((gray > 248).mean()) > 0.08:
        return "white"
    if float((gray < 12).mean()) > 0.12:
        return "black"
    if not has_line(gray):
        return "no_lines"
    return None


def window_valid(raw: np.ndarray) -> bool:
    """Boolean form of :func:`window_reject`."""
    return window_reject(raw) is None


# --------------------------------------------------------------------------
# Single-window access (used by the hi-res quadtree cache)
# --------------------------------------------------------------------------

@functools.lru_cache(maxsize=16)
def _open(path: str, pid: int) -> rasterio.io.DatasetReader:
    """Cached dataset handle; keyed by pid so forked workers reopen."""
    return rasterio.open(path)


def read_rgb_as_bgr(ds: rasterio.io.DatasetReader, win: Window) -> np.ndarray:
    """Read bands 1-3 of ``win`` and return a contiguous HxWx3 BGR array."""
    arr = ds.read([3, 2, 1], window=win)
    return np.ascontiguousarray(arr.transpose(1, 2, 0))


def read_window(meta_entry: dict[str, Any], out_px: int) -> np.ndarray:
    """Read one index window at full resolution and return it styled at ``out_px``.

    ``meta_entry`` is an entry of ``meta.json``. The window is read from the
    scene's ``visual.tif``, styled with :func:`apply_natural` at source
    resolution and resized to ``out_px`` x ``out_px`` (``INTER_AREA`` when
    shrinking, ``INTER_CUBIC`` when enlarging). Returns uint8 BGR.
    """
    path = paths.SCENES / meta_entry["source_id"] / "visual.tif"
    x, y, w, h = (int(v) for v in meta_entry["window"])
    crop = read_rgb_as_bgr(_open(str(path), os.getpid()), Window(x, y, w, h))
    styled = apply_natural(crop)
    if (out_px, out_px) == (w, h):
        return styled
    interp = cv2.INTER_AREA if out_px < max(w, h) else cv2.INTER_CUBIC
    return cv2.resize(styled, (out_px, out_px), interpolation=interp)


# --------------------------------------------------------------------------
# Scene processing
# --------------------------------------------------------------------------

def window_starts(n: int, size: int, stride: int) -> list[int]:
    """Start offsets of complete windows along one axis."""
    return list(range(0, n - size + 1, stride))


def scene_records() -> list[dict[str, Any]]:
    """Local scenes with their records, in scene-list order then by id.

    A scene is included if ``visual.tif`` exists. Fields come from the
    scene's ``item.json`` and fall back to ``scenes/scenes.json``.
    """
    listed: dict[str, dict[str, Any]] = {}
    if paths.SCENE_LIST.exists():
        for r in json.loads(paths.SCENE_LIST.read_text(encoding="utf-8")):
            listed[r["id"]] = r
    local = sorted(p.parent.name for p in paths.SCENES.glob("*/visual.tif"))
    order = [i for i in listed if i in set(local)] + [i for i in local if i not in listed]
    out = []
    for sid in order:
        rec = dict(listed.get(sid, {"id": sid}))
        try:
            item = json.loads((paths.SCENES / sid / "item.json").read_text(encoding="utf-8"))
            rec.update({k: v for k, v in item.items() if v is not None})
        except (OSError, ValueError):
            pass
        rec["id"] = sid
        out.append(rec)
    return out


def process_scene(job: tuple[dict[str, Any], int, int]) -> dict[str, Any]:
    """Cut, filter and style all windows of one scene (runs in a worker)."""
    rec, size, stride = job
    sid = rec["id"]
    t0 = time.time()
    path = paths.SCENES / sid / "visual.tif"
    bgr: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    centers: list[tuple[float, float]] = []
    nodata: list[float] = []
    rejects = dict.fromkeys(REJECT_REASONS, 0)
    with rasterio.Env(GDAL_CACHEMAX=128), rasterio.open(path) as ds:
        crs = ds.crs.to_string()
        xs = window_starts(ds.width, size, stride)
        ys = window_starts(ds.height, size, stride)
        for i in range(0, len(ys), STRIP_ROWS):
            rows = ys[i:i + STRIP_ROWS]
            y0 = rows[0]
            strip = read_rgb_as_bgr(ds, Window(0, y0, ds.width, rows[-1] + size - y0))
            for y in rows:
                for x in xs:
                    crop = strip[y - y0:y - y0 + size, x:x + size]
                    raw = cv2.resize(crop, (CANON, CANON), interpolation=cv2.INTER_AREA)
                    reason = window_reject(raw)
                    if reason is not None:
                        rejects[reason] += 1
                        continue
                    bgr.append(cv2.resize(apply_natural(crop), (CANON, CANON),
                                          interpolation=cv2.INTER_AREA))
                    nodata.append(float((raw.max(axis=2) < NODATA_LEVEL).mean()))
                    tr = ds.window_transform(Window(x, y, size, size))
                    meta.append({
                        "tile_id": f"{sid}:{x}:{y}",
                        "source_id": sid,
                        "region": rec.get("region"),
                        "window": [x, y, size, size],
                        "crs": crs,
                        "transform": [float(v) for v in tuple(tr)[:6]],
                        "gsd_m": abs(float(tr.a)),
                        "datetime": rec.get("datetime"),
                        "cloud_cover": rec.get("cloud_cover"),
                    })
                    centers.append(tr * (size / 2, size / 2))
        if centers:
            cx, cy = zip(*centers)
            lon, lat = warp_transform(ds.crs, "EPSG:4326", list(cx), list(cy))
            latlon = np.stack([lat, lon], axis=1).astype(np.float32)
        else:
            latlon = np.zeros((0, 2), np.float32)
    return {
        "id": sid,
        "candidates": len(xs) * len(ys),
        "bgr": np.stack(bgr) if bgr else np.zeros((0, CANON, CANON, 3), np.uint8),
        "meta": meta,
        "latlon": latlon,
        "nodata": np.asarray(nodata, np.float32),
        "rejects": rejects,
        "seconds": time.time() - t0,
    }


def _worker_init() -> None:
    cv2.setNumThreads(1)


def finalize_npy(tmp: Path, offset: int, shape: tuple[int, ...], dest: Path) -> None:
    """Shrink a preallocated uint8 ``.npy`` file to ``shape`` in place.

    ``offset`` is the data offset of the original file. The header is
    rewritten with the real shape (numpy pads headers, so its length normally
    stays the same), the file is truncated and renamed to ``dest``. Close any
    memmap of ``tmp`` first.
    """
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf, {"descr": "|u1", "fortran_order": False, "shape": shape})
    header = buf.getvalue()
    if len(header) == offset:
        with tmp.open("r+b") as fh:
            fh.write(header)
            fh.truncate(offset + int(np.prod(shape)))
        tmp.replace(dest)
        return
    # Fallback: header length changed, copy the rows into a fresh file.
    n = shape[0]
    src = np.load(tmp, mmap_mode="r")
    out = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint8, shape=shape)
    for i in range(0, n, 4096):
        out[i:i + 4096] = src[i:i + 4096]
    out.flush()
    del out, src
    tmp.unlink()


def run(args: argparse.Namespace) -> None:
    records = scene_records()
    if args.scenes:
        wanted = {s.strip() for s in args.scenes.split(",") if s.strip()}
        records = [r for r in records if r["id"] in wanted]
    if args.limit_scenes:
        records = records[: args.limit_scenes]
    if not records:
        raise SystemExit(f"no scenes with visual.tif found in {paths.SCENES}")

    # Upper bound on the window count for the preallocated output.
    n_max = 0
    for r in records:
        with rasterio.open(paths.SCENES / r["id"] / "visual.tif") as ds:
            n_max += (len(window_starts(ds.width, args.size, args.stride))
                      * len(window_starts(ds.height, args.size, args.stride)))
    procs = max(1, min(args.processes, len(records)))
    paths.INDEX.mkdir(parents=True, exist_ok=True)
    print(f"{len(records)} scenes, up to {n_max} windows of {args.size} px "
          f"(stride {args.stride}), {procs} processes -> {paths.INDEX}", flush=True)

    tmp = paths.INDEX / "bgr128.npy.tmp"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                    shape=(n_max, CANON, CANON, 3))
    meta: list[dict[str, Any]] = []
    latlon: list[np.ndarray] = []
    nodata: list[np.ndarray] = []
    rejects = dict.fromkeys(REJECT_REASONS, 0)
    n = cand = 0
    t0 = time.time()
    jobs = [(r, args.size, args.stride) for r in records]
    with mp.get_context("fork").Pool(procs, initializer=_worker_init) as pool:
        for i, res in enumerate(pool.imap(process_scene, jobs), 1):
            k = len(res["meta"])
            out[n:n + k] = res["bgr"]
            n += k
            cand += res["candidates"]
            meta += res["meta"]
            latlon.append(res["latlon"])
            nodata.append(res["nodata"])
            for key, v in res["rejects"].items():
                rejects[key] += v
            print(f"[{i}/{len(records)}] {res['id']}: {k}/{res['candidates']} valid "
                  f"({res['seconds']:.1f} s)  total {n}  {time.time() - t0:.0f} s",
                  flush=True)

    out.flush()
    offset = out.offset
    del out
    finalize_npy(tmp, offset, (n, CANON, CANON, 3), paths.INDEX / "bgr128.npy")
    np.save(paths.INDEX / "latlon.npy",
            np.concatenate(latlon) if latlon else np.zeros((0, 2), np.float32))
    np.save(paths.INDEX / "nodata_frac.npy",
            np.concatenate(nodata) if nodata else np.zeros(0, np.float32))
    (paths.INDEX / "meta.json").write_text(
        json.dumps(meta, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    rej = ", ".join(f"{k} {v}" for k, v in rejects.items())
    print(f"done in {time.time() - t0:.0f} s: {n} valid of {cand} windows "
          f"({100 * n / max(cand, 1):.1f} %) from {len(records)} scenes; "
          f"rejected: {rej}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bae windows",
        description="Cut styled 128 px windows from all scenes into $BAE_DATA/index.")
    p.add_argument("--size", type=int, default=WINDOW,
                   help="window size in scene pixels (default: %(default)s)")
    p.add_argument("--stride", type=int, default=STRIDE,
                   help="window stride in scene pixels (default: %(default)s)")
    p.add_argument("--processes", type=int,
                   default=max(1, min(15, (os.cpu_count() or 2) - 1)),
                   help="worker processes, one scene each (default: %(default)s)")
    p.add_argument("--scenes", default="", help="comma-separated scene ids (testing)")
    p.add_argument("--limit-scenes", type=int, default=0,
                   help="only the first N scenes (testing)")
    return p


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()
