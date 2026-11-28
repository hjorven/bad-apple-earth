"""Uniform-grid luminance mosaic: every video cell becomes a satellite window.

Pipeline (``bae prep``, then ``bae grid search|assign|all``):

``prep``
    Decode the video to 480x360 grayscale frames and compute a feature
    vector for every window of the tile index in all 8 D4 orientations
    (4 rotations x mirror).
``search``
    For every non-flat cell of every frame, find the K best windows on the
    GPU by brute force against *all* candidates (``opencl.GainTopK``).
``assign``
    Walk through the frames and pick one window per cell, trading match
    quality against temporal stability and repetition -> ``plan.npz``.

Matching
--------
Cells and windows are compared as ``F x F`` grayscale thumbnails plus their
forward-difference gradients (``feat_vec``), so the position of edges counts,
not just brightness. The cost is the exact squared error after the best
allowed tone adjustment ``y = a*x + b`` (contrast + lift towards white,
bounded and penalised; see ``opencl``), optionally plus a colour-saturation
penalty. Video black/white are mapped to ``--target-lo``/``--target-hi``
so that pure white never has to be faked by over-exposing a tile.

Because the gradients are linear in the pixels, the 3F^2-dimensional dot
product folds exactly into an F^2-dimensional one (``grad_fold_matrix``):
candidates are uploaded as pixels only and targets are pre-multiplied by a
fixed matrix, which cuts the GPU work by 3x.

Flat cells (nearly uniform black or white, ~80 % of Bad Apple) skip the GPU:
for a constant target the cost depends only on a candidate's pixel sum and
norm, so one pre-sorted pool per brightness level serves them all
(``flat_pools``).

Run outputs live in ``$BAE_DATA/runs/grid_<cols>x<rows>_F<F>_g<grad_w>/``;
render them with ``bae grid-render``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from . import paths

if TYPE_CHECKING:
    from .opencl import Tone

# Compatibility aliases for modules ported from the research scripts.
IDX = paths.INDEX
VIDEO = paths.VIDEO
VW, VH = 480, 360           # working resolution of the decoded video


# ---------------------------------------------------------------- features --
def d4(img: np.ndarray, o: int) -> np.ndarray:
    """D4 orientation 0..7: rotate ``o % 4`` times by 90 deg counter-clockwise,
    then mirror horizontally if ``o >= 4``. Candidate index = window*8 + o."""
    img = np.rot90(img, o % 4)
    return img[:, ::-1] if o >= 4 else img


def feat_vec(thumb: np.ndarray, grad_w: float) -> np.ndarray:
    """``thumb`` float32 ``[F, F]`` in 0..1 -> ``[pixels, w*dx, w*dy]`` (length 3F^2).

    ``dx``/``dy`` are forward differences (zero in the last column/row);
    ``grad_w`` weights edge placement against plain brightness."""
    gx = np.zeros_like(thumb)
    gy = np.zeros_like(thumb)
    gx[:, :-1] = thumb[:, 1:] - thumb[:, :-1]
    gy[:-1, :] = thumb[1:, :] - thumb[:-1, :]
    return np.concatenate([thumb.ravel(), grad_w * gx.ravel(), grad_w * gy.ravel()])


def thumb_of(gray: np.ndarray, F: int) -> np.ndarray:
    """Area-downsample a uint8 grayscale image to ``F x F`` floats in 0..1."""
    return cv2.resize(gray, (F, F), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def feat_path(F: int, grad_w: float) -> Path:
    return paths.INDEX / f"feat_F{F}_g{grad_w:g}.npy"


def build_features(F: int, grad_w: float) -> np.ndarray:
    """Feature matrix ``[windows*8, 3F^2]`` (memory-mapped, cached in the index).

    Built from ``index/bgr128.npy`` (128 px BGR windows); row ``w*8 + o`` is
    window ``w`` in D4 orientation ``o``."""
    out = feat_path(F, grad_w)
    if out.exists():
        return np.load(out, mmap_mode="r")
    bgr = np.load(paths.INDEX / "bgr128.npy", mmap_mode="r")
    W = len(bgr)
    D = 3 * F * F
    tmp = Path(str(out) + ".tmp.npy")
    arr = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.float32, shape=(W * 8, D))
    t0 = time.time()
    for w in range(W):
        th = thumb_of(cv2.cvtColor(np.asarray(bgr[w]), cv2.COLOR_BGR2GRAY), F)
        for o in range(8):
            arr[w * 8 + o] = feat_vec(np.ascontiguousarray(d4(th, o)), grad_w)
        if w % 20000 == 0:
            print(f"  features {w}/{W}  {time.time() - t0:.0f}s", flush=True)
    arr.flush()
    del arr
    tmp.replace(out)
    return np.load(out, mmap_mode="r")


def build_frames() -> np.ndarray:
    """All video frames as uint8 ``[n, 360, 480]`` (decoded once with ffmpeg,
    cached as ``index/frames_gray_480x360.npy``)."""
    out = paths.INDEX / f"frames_gray_{VW}x{VH}.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    if not paths.VIDEO.exists():
        raise SystemExit(f"video not found: {paths.VIDEO} (set BAE_VIDEO)")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-i", str(paths.VIDEO), "-vf", f"scale={VW}:{VH}",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, VH, VW)
    np.save(out, arr)
    print(f"frames: {arr.shape}", flush=True)
    return np.load(out, mmap_mode="r")


# -------------------------------------------------------------------- grid --
def cell_rects(cols: int, rows: int) -> list[tuple[int, int, int, int]]:
    """Cell rectangles ``(x0, y0, x1, y1)`` in row-major order (480x360 frame)."""
    return [(int(c * VW / cols), int(r * VH / rows),
             int((c + 1) * VW / cols), int((r + 1) * VH / rows))
            for r in range(rows) for c in range(cols)]


def _resample_matrix(n_in: int, F: int) -> np.ndarray:
    """``cv2.INTER_AREA`` downsampling is linear and separable; return it as
    an ``[F, n_in]`` matrix so many cells can be resized with one matmul."""
    eye = np.eye(n_in, dtype=np.float32)
    return np.stack([cv2.resize(eye[:, j:j + 1].T, (F, 1), interpolation=cv2.INTER_AREA)[0]
                     for j in range(n_in)], 1)


def grad_fold_matrix(F: int, grad_w: float) -> np.ndarray:
    """Matrix ``M`` with ``<feat(c), feat(t)> = c_pix . (M @ t_pix)``.

    With ``Gx``/``Gy`` the forward-difference operators on the flattened
    ``F x F`` thumbnail, ``feat(x) = [x, w Gx x, w Gy x]`` and therefore
    ``feat(c).feat(t) = c^T (I + w^2 (Gx^T Gx + Gy^T Gy)) t``. The 3F^2 comparison
    folds exactly onto F^2 dimensions (3x less GPU work). Squared norms of the
    full features must then be passed separately (``GainTopK(cc=...)``)."""
    P = F * F
    I = np.eye(P, dtype=np.float64).reshape(P, F, F)
    gx = np.zeros_like(I)
    gy = np.zeros_like(I)
    gx[:, :, :-1] = I[:, :, 1:] - I[:, :, :-1]
    gy[:, :-1, :] = I[:, 1:, :] - I[:, :-1, :]
    Gx, Gy = gx.reshape(P, P).T, gy.reshape(P, P).T
    return (np.eye(P) + grad_w ** 2 * (Gx.T @ Gx + Gy.T @ Gy)).astype(np.float32)


def batch_targets(frames: np.ndarray, cols: int, rows: int, F: int, grad_w: float,
                  lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised targets for many frames -> ``(features [n,C,3F^2], mean [n,C], flat [n,C])``.

    Requires equal-sized cells (``480 % cols == 0`` and ``360 % rows == 0``);
    the INTER_AREA resize is done with ``_resample_matrix``. Intensities are
    mapped to ``lo + (hi - lo) * x``. A cell is *flat* if its thumbnail range
    is below 12 % of the tone range."""
    cw, ch = VW // cols, VH // rows
    Rx, Ry = _resample_matrix(cw, F), _resample_matrix(ch, F)
    x = np.asarray(frames, np.float32).reshape(len(frames), rows, ch, cols, cw) / 255.0
    t1 = x @ Rx.T                                    # [n,rows,ch,cols,F]
    th = np.matmul(Ry, t1.transpose(0, 1, 3, 2, 4))  # [n,rows,cols,F,F]
    th = lo + (hi - lo) * th.reshape(len(frames), rows * cols, F, F)
    gx = np.zeros_like(th)
    gy = np.zeros_like(th)
    gx[..., :, :-1] = th[..., :, 1:] - th[..., :, :-1]
    gy[..., :-1, :] = th[..., 1:, :] - th[..., :-1, :]
    n, C = th.shape[:2]
    feats = np.concatenate([th.reshape(n, C, -1), grad_w * gx.reshape(n, C, -1),
                            grad_w * gy.reshape(n, C, -1)], -1)
    flat = (th.max((2, 3)) - th.min((2, 3))) < 0.12 * (hi - lo)
    return feats, th.mean((2, 3)), flat


def frame_targets(gray: np.ndarray, rects, F: int, grad_w: float,
                  lo: float = 0.0, hi: float = 1.0
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame fallback of :func:`batch_targets` for arbitrary rectangles
    -> ``(features [C,D], mean [C], flat [C])``.

    ``lo``/``hi``: target tone range (video black -> lo, video white -> hi)."""
    feats, means, flat = [], [], []
    for x0, y0, x1, y1 in rects:
        th = lo + (hi - lo) * thumb_of(gray[y0:y1, x0:x1], F)
        feats.append(feat_vec(th, grad_w))
        means.append(th.mean())
        flat.append(th.max() - th.min() < 0.12 * (hi - lo))
    return np.stack(feats), np.array(means, np.float32), np.array(flat)


def nodata_mask(thr: float) -> np.ndarray | None:
    """Windows whose no-data fraction (``index/nodata_frac.npy``, black scene
    borders) exceeds ``thr``, or None if the file does not exist."""
    f = paths.INDEX / "nodata_frac.npy"
    if not f.exists():
        return None
    return np.load(f) > thr


class CandStats:
    """Per-candidate scalars: squared feature norm ``cc``, pixel sum ``cs``
    and additive penalty ``bias`` (``sat_w`` x mean colour saturation).

    ``nodata``: if given and ``index/nodata_frac.npy`` exists, windows with a
    larger no-data fraction get a prohibitive bias (+100, scaled by the target
    brightness like every bias, so they effectively drop out of the top-K and
    the flat pools) -- the same rule the quadtree uses."""

    def __init__(self, feats: np.ndarray, P: int, sat_w: float, nodata: float | None = None):
        n = feats.shape[0]
        self.cc = np.empty(n, np.float32)
        self.cs = np.empty(n, np.float32)
        for s in range(0, n, 65536):
            x = np.asarray(feats[s:s + 65536])
            self.cc[s:s + 65536] = (x * x).sum(1)
            self.cs[s:s + 65536] = x[:, :P].sum(1)
        self.bias = sat_w * np.repeat(window_saturation(), 8).astype(np.float32)
        self.n_nodata = 0
        bad = nodata_mask(nodata) if nodata is not None else None
        if bad is not None:
            self.n_nodata = int(bad.sum())
            self.bias = self.bias + np.repeat(np.where(bad, 100.0, 0.0), 8).astype(np.float32)


def window_saturation() -> np.ndarray:
    """Mean HSV-style saturation ``(max - min) / max`` per window (0..1),
    cached as ``index/sat_mean.npy``."""
    out = paths.INDEX / "sat_mean.npy"
    if out.exists():
        return np.load(out)
    bgr = np.load(paths.INDEX / "bgr128.npy", mmap_mode="r")
    sat = np.empty(len(bgr), np.float32)
    for s in range(0, len(bgr), 4096):
        x = np.asarray(bgr[s:s + 4096, ::4, ::4]).astype(np.float32)
        mx, mn = x.max(-1), x.min(-1)
        sat[s:s + 4096] = ((mx - mn) / np.maximum(mx, 1)).mean((1, 2))
    np.save(out, sat)
    return sat


def costs_exact(feats: np.ndarray, st_: CandStats, cand: np.ndarray, targets: np.ndarray,
                tone: Tone, P: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(cost, a, b)`` for the pairs ``(targets[i], cand[i])`` on the CPU,
    identical to the GPU kernel."""
    c = np.asarray(feats[cand])
    return tone.solve(st_.cc[cand], np.einsum("ij,ij->i", c, targets), st_.cs[cand],
                      targets[:, :P].sum(1), np.einsum("ij,ij->i", targets, targets),
                      P, targets.shape[1], st_.bias[cand])


# -------------------------------------------------------------- flat pools --
def flat_pools(st_: CandStats, F: int, D: int, levels: int, pool: int, tone: Tone
               ) -> tuple[np.ndarray, np.ndarray]:
    """Best candidates for constant targets -> ``(index [levels, pool], cost [levels, pool])``.

    For a constant target ``t = v`` (zero gradients) we have ``c.t = v*sum(c_pix)``,
    ``sum(t_pix) = v*P`` and ``t.t = v^2*P``, so the tone-fitted cost needs only
    each candidate's ``cc`` and ``cs``. For each of ``levels`` brightness
    levels ``v = L/(levels-1)`` this evaluates all candidates on the CPU,
    keeps the best orientation per window and returns the ``pool`` cheapest
    windows, sorted by cost."""
    P = F * F
    W = len(st_.cc) // 8
    idx = np.empty((levels, pool), np.int32)
    cst = np.empty((levels, pool), np.float32)
    for L in range(levels):
        v = L / (levels - 1)
        cost, _, _ = tone.solve(st_.cc, v * st_.cs, st_.cs, v * P, v * v * P, P, D, st_.bias)
        cost = cost.reshape(W, 8)
        o = cost.argmin(1)
        wc = cost[np.arange(W), o]
        top = np.argpartition(wc, pool)[:pool]
        top = top[np.argsort(wc[top])]
        idx[L] = top * 8 + o[top]
        cst[L] = wc[top]
    return idx, cst


# ---------------------------------------------------------------- commands --
def tone_of(a: argparse.Namespace) -> Tone:
    from .opencl import Tone
    return Tone(a.amin, a.amax, a.bmax, a.lam, a.lamb)


def search_name(a: argparse.Namespace) -> str:
    """File name of the search result; encodes every parameter that affects it."""
    nd = f"_nd{a.nodata:g}" if (paths.INDEX / "nodata_frac.npy").exists() else ""
    return (f"search_a{a.amin:g}-{a.amax:g}_b{a.bmax:g}_lb{a.lamb:g}_l{a.lam:g}"
            f"_s{a.sat_w:g}_t{a.target_lo:g}-{a.target_hi:g}_k{a.k}{nd}_n{a.limit}.npz")


def run_dir(a: argparse.Namespace) -> Path:
    d = paths.RUNS / f"grid_{a.cols}x{a.rows}_F{a.F}_g{a.grad_w:g}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_prep(a: argparse.Namespace) -> None:
    t0 = time.time()
    build_frames()
    build_features(a.F, a.grad_w)
    print(f"prep done in {time.time() - t0:.0f}s", flush=True)


def iter_targets(a: argparse.Namespace, frames: np.ndarray, n: int, chunk: int = 256
                 ) -> Iterator[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Yield ``(first_frame, (features, means, flat))`` in blocks of ``chunk``
    frames. Block k+1 is prepared in a worker thread while the caller works on
    block k (the GPU query releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor

    even = VW % a.cols == 0 and VH % a.rows == 0
    rects = cell_rects(a.cols, a.rows)

    def make(s0: int):
        fr = np.asarray(frames[s0:min(n, s0 + chunk)])
        if even:
            return s0, batch_targets(fr, a.cols, a.rows, a.F, a.grad_w,
                                     a.target_lo, a.target_hi)
        res = [frame_targets(g, rects, a.F, a.grad_w, a.target_lo, a.target_hi) for g in fr]
        return s0, tuple(np.stack(x) for x in zip(*res))

    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(make, 0)
        for s0 in range(0, n, chunk):
            res = fut.result()
            if s0 + chunk < n:
                fut = ex.submit(make, s0 + chunk)
            yield res


def cmd_search(a: argparse.Namespace) -> None:
    """GPU top-K for every non-flat cell -> ``search_*.npz`` with ``flat``,
    ``means`` ([frames, cells]) and ``top_cost``/``top_idx`` ([non-flat cells, K],
    rows in frame-major order)."""
    from .opencl import GainTopK

    frames = build_frames()
    feats = build_features(a.F, a.grad_w)
    P = a.F * a.F
    n = len(frames) if not a.limit else a.limit
    C = a.cols * a.rows
    t0 = time.time()
    st_ = CandStats(feats, P, a.sat_w, a.nodata)
    # gradient folding: candidates carry only pixels (D = F^2), targets get multiplied by M
    M = grad_fold_matrix(a.F, a.grad_w)
    pix = np.ascontiguousarray(np.asarray(feats[:, :P]))
    gpu = GainTopK(pix, P, tone_of(a), st_.bias, k=a.k, cc=st_.cc)
    del pix
    print(f"GPU {gpu.device_name}: {gpu.N} candidates x {gpu.D} (folded) "
          f"loaded in {time.time() - t0:.0f}s, {st_.n_nodata} no-data windows excluded",
          flush=True)
    flat = np.zeros((n, C), bool)
    means = np.zeros((n, C), np.float32)
    tops, topi = [], []
    t1 = time.time()
    total = 0
    for s0, (f, m, fl) in iter_targets(a, frames, n):
        flat[s0:s0 + len(f)], means[s0:s0 + len(f)] = fl, m
        T = f[~fl]
        total += len(T)
        if len(T):
            tp = T[:, :P]
            cs, ci = gpu.query(np.ascontiguousarray(tp @ M), tt=(T * T).sum(1), ts=tp.sum(1))
            tops.append(cs)
            topi.append(ci)
        done = s0 + len(f)
        el = time.time() - t1
        print(f"  {done}/{n} frames  {total} targets  {el:.0f}s  "
              f"ETA {el / done * (n - done):.0f}s", flush=True)
    print(f"targets: {n} x {C}, non-flat {total} ({total / (n * C):.1%}), "
          f"search {time.time() - t1:.0f}s", flush=True)
    d = run_dir(a)
    np.savez(d / search_name(a), flat=flat, means=means,
             top_cost=np.concatenate(tops) if tops else np.zeros((0, a.k), np.float32),
             top_idx=np.concatenate(topi) if topi else np.zeros((0, a.k), np.int32))
    print(f"search done: {d / search_name(a)}  total {time.time() - t0:.0f}s", flush=True)


def cmd_assign(a: argparse.Namespace) -> None:
    """Temporal assignment of one window per cell and frame -> ``plan.npz``.

    Each frame, every cell either *stays* with its current window or gets a
    new one:

    * Options: the GPU top-K for non-flat cells, the first ``--flat-opts``
      entries of the brightness-level pool for flat cells.
    * Stay test: the exact cost of the current window against the new target
      (``costs_exact``), minus the ``--switch`` bonus, is compared with the
      best alternative (estimated from the two best options; for flat cells
      the pool rank that the k-th cell of the same level would realistically
      get). Holding is only allowed while the cell brightness stays within
      ``--hold-dmean`` of the value at selection time (otherwise a re-toned
      old tile would drag the motion behind), and flat cells are forced to
      change after ``--max-hold`` frames (with random initial ages so they
      don't all switch at once).
    * Uniqueness: no window appears twice in a frame, and at most
      ``--region-cap`` x cells come from the same region.
    * The remaining cells are filled greedily in order of *regret* (gap
      between their best and second-best option), so cells with only one
      good match choose first. Option costs include the usage penalty
      ``--usage * ln(1 + times_used)`` against repetition across the video;
      the current window is excluded for switching cells. If all options are
      taken, the cell falls back to the full flat pool.

    The plan stores the window/orientation (``cand``), the tone parameters
    (``a``, ``b``) and the cost for each frame and cell."""
    frames = build_frames()
    feats = build_features(a.F, a.grad_w)
    d = run_dir(a)
    sf = d / search_name(a)
    if not sf.exists():
        raise SystemExit(f"search result not found: {sf}\n"
                         "run `bae grid search` with the same options first")
    S = np.load(sf)
    flat, means = S["flat"], S["means"]
    top_cost, top_idx = S["top_cost"], S["top_idx"]
    n, C = flat.shape
    t0 = time.time()
    P, tone = a.F * a.F, tone_of(a)
    st_ = CandStats(feats, P, a.sat_w, a.nodata)
    pool_i, pool_c = flat_pools(st_, a.F, feats.shape[1], a.levels, a.pool, tone)
    print(f"pools: {a.levels} levels x {a.pool}  {time.time() - t0:.0f}s", flush=True)

    meta_w = json.loads((paths.INDEX / "meta.json").read_text(encoding="utf-8"))
    regions = sorted({m.get("region") or "?" for m in meta_w})
    reg_of = np.array([regions.index(m.get("region") or "?") for m in meta_w], np.int32)
    cap = max(1, int(round(a.region_cap * C))) if a.region_cap > 0 else 10 ** 9
    rng = np.random.default_rng(1)
    cur = np.full(C, -1, np.int64)                # current candidate (window*8 + o)
    age = rng.integers(0, max(1, a.max_hold), C)  # staggered so flat cells don't switch in sync
    uses = np.zeros(feats.shape[0] // 8, np.int32)
    chosen_mean = np.zeros(C, np.float32)         # cell brightness when the tile was chosen
    max_dm = a.hold_dmean * (a.target_hi - a.target_lo)
    plan_c = np.empty((n, C), np.int32)
    plan_a = np.empty((n, C), np.float16)
    plan_b = np.empty((n, C), np.float16)
    plan_cost = np.empty((n, C), np.float32)
    switches = np.zeros(n, np.int32)
    row_ptr = np.concatenate([[0], np.cumsum((~flat).sum(1))])
    stay_bonus, mu = a.switch, a.usage
    t0 = time.time()
    tgen = iter_targets(a, frames, n)
    tblock, tb0 = None, 0
    for i in range(n):
        if tblock is None or i >= tb0 + len(tblock):
            tb0, (tblock, _, _) = next(tgen)
        tf = tblock[i - tb0]
        nf = np.flatnonzero(~flat[i])
        nf_row = {int(c): row_ptr[i] + k for k, c in enumerate(nf)}
        lv = np.clip(np.rint(means[i] * (a.levels - 1)).astype(int), 0, a.levels - 1)

        def options(c: int) -> tuple[np.ndarray, np.ndarray]:
            r = nf_row.get(c)
            if r is not None:
                ok = top_idx[r] >= 0
                return top_idx[r][ok].astype(np.int64), top_cost[r][ok]
            return (pool_i[lv[c], :a.flat_opts].astype(np.int64),
                    pool_c[lv[c], :a.flat_opts])

        def pen_options(c: int) -> tuple[np.ndarray, np.ndarray]:
            ci, cs = options(c)
            pc = cs + mu * np.log1p(uses[ci >> 3])
            if cur[c] >= 0:
                pc = np.where((ci >> 3) == (cur[c] >> 3), np.float32(1e9), pc)
            order = np.argsort(pc, kind="stable")
            return ci[order], pc[order]

        # Best alternative: a cheap estimate from the two best entries instead
        # of sorting all options of every cell -- only switching cells need that.
        best_alt = np.full(C, 1e9, np.float32)
        # Flat cells: realistically reachable is not pool rank 1 but roughly the
        # rank the k-th cell of the same brightness level will get.
        fl_c = np.flatnonzero(flat[i])
        cnt = np.bincount(lv[fl_c], minlength=a.levels)
        rank = np.minimum(cnt[lv[fl_c]], a.flat_opts - 1)
        best_alt[fl_c] = pool_c[lv[fl_c], rank]
        best_alt[cur < 0] = 1e9
        for c in nf:
            if cur[c] < 0:
                continue
            ci, cs = options(c)
            for x, v in zip(ci[:2], cs[:2]):
                if (x >> 3) != (cur[c] >> 3):
                    best_alt[c] = v + mu * np.log1p(uses[x >> 3])
                    break
        # Staying: exact cost of the current tile against the new target.
        has = cur >= 0
        stay_cost = np.full(C, np.inf, np.float32)
        if has.any():
            stay_cost[has] = costs_exact(feats, st_, cur[has], tf[has], tone, P)[0]
        # Only hold while the cell has barely changed -- otherwise a re-toned
        # old tile would drag the motion behind.
        hold_ok = (has & ~(flat[i] & (age >= a.max_hold))
                   & (np.abs(means[i] - chosen_mean) <= max_dm))
        stay = hold_ok & (stay_cost - stay_bonus <= best_alt)
        taken: set[int] = set()
        reg_n = np.zeros(len(regions), np.int32)
        for c in np.flatnonzero(stay):
            w = int(cur[c] >> 3)
            if w in taken or reg_n[reg_of[w]] >= cap:
                stay[c] = False
            else:
                taken.add(w)
                reg_n[reg_of[w]] += 1
        # The rest: greedy in order of regret (gap between best and second-best option).
        free = np.flatnonzero(~stay)
        pen_opts = {int(c): pen_options(int(c)) for c in free}
        regret = np.array([(pen_opts[int(c)][1][1] - pen_opts[int(c)][1][0])
                           if len(pen_opts[int(c)][1]) > 1 else 1e9 for c in free])
        new_c = cur.copy()
        for c in free[np.argsort(-regret, kind="stable")]:
            ci, _ = pen_opts[c]
            pick = -1
            for x in ci:
                w = int(x >> 3)
                if w not in taken and reg_n[reg_of[w]] < cap:
                    pick = int(x)
                    break
            if pick < 0:  # all options taken: fall back to the flat pool
                for x in pool_i[lv[c]]:
                    w = int(x >> 3)
                    if w not in taken and reg_n[reg_of[w]] < cap:
                        pick = int(x)
                        break
            if pick < 0:
                pick = int(ci[0]) if len(ci) else int(pool_i[lv[c], 0])
            taken.add(pick >> 3)
            reg_n[reg_of[pick >> 3]] += 1
            new_c[c] = pick
        changed = new_c != cur
        chosen_mean[changed] = means[i][changed]
        age = np.where(changed, 0, age + 1)
        uses[(new_c[changed] >> 3)] += 1
        cur = new_c
        cost_now, a_now, b_now = costs_exact(feats, st_, cur, tf, tone, P)
        plan_c[i], plan_a[i], plan_b[i], plan_cost[i] = cur, a_now, b_now, cost_now
        switches[i] = int(changed.sum())
        if i % 250 == 0 or i == n - 1:
            el = time.time() - t0
            print(f"  assign {i + 1}/{n}  switches/frame {switches[max(0, i - 249):i + 1].mean():.1f}"
                  f"  cost {plan_cost[i].mean():.4f}  {el:.0f}s", flush=True)
    meta = dict(cols=a.cols, rows=a.rows, F=a.F, grad_w=a.grad_w, k=a.k,
                amin=a.amin, amax=a.amax, bmax=a.bmax, lam=a.lam, lamb=a.lamb,
                sat_w=a.sat_w, target_lo=a.target_lo, target_hi=a.target_hi,
                nodata=a.nodata, region_cap=a.region_cap, hold_dmean=a.hold_dmean,
                switch=a.switch, usage=a.usage, max_hold=a.max_hold, frames=int(n),
                distinct_windows=int((uses > 0).sum()),
                mean_cost=float(plan_cost.mean()),
                mean_switches=float(switches.mean()))
    np.savez(d / a.plan, cand=plan_c, a=plan_a, b=plan_b, cost=plan_cost,
             switches=switches, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))
    print(f"assign done: {d / a.plan}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bae grid", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Defaults are the 'natural' preset (tiles keep their real colours). "
               "The older 'toned' preset, which re-tones tiles much more strongly, is: "
               "--cols 32 --rows 24 --amin 0.35 --amax 1.4 --bmax 0.1 --lam 0.02 "
               "--lamb 0.25 --sat-w 0.08 --target-lo 0.05 --target-hi 0.75")
    p.add_argument("cmd", choices=["prep", "search", "assign", "all"])
    p.add_argument("--cols", type=int, default=12, help="grid columns (toned: 32)")
    p.add_argument("--rows", type=int, default=9, help="grid rows (toned: 24)")
    p.add_argument("--F", type=int, default=16, help="feature thumbnail size per cell (F x F)")
    p.add_argument("--grad-w", type=float, default=1.0, help="weight of the gradient features")
    p.add_argument("--k", type=int, default=16, help="GPU top-K per cell")
    p.add_argument("--amin", type=float, default=0.85, help="min. contrast factor a (toned: 0.35)")
    p.add_argument("--amax", type=float, default=1.2, help="max. contrast factor a (toned: 1.4)")
    p.add_argument("--bmax", type=float, default=0.02,
                   help="max. lift towards white b, 0 = gain only (toned: 0.1)")
    p.add_argument("--lam", type=float, default=0.3, help="penalty on ln(a)^2 (toned: 0.02)")
    p.add_argument("--lamb", type=float, default=1.0, help="penalty on b^2 (toned: 0.25)")
    p.add_argument("--sat-w", type=float, default=0.0,
                   help="penalty per unit of window colour saturation (0..1) (toned: 0.08)")
    p.add_argument("--nodata", type=float, default=0.002,
                   help="exclude windows whose no-data fraction exceeds this "
                        "(needs index/nodata_frac.npy; 1 = keep all)")
    p.add_argument("--plan", default="plan.npz", help="output file name in the run directory")
    p.add_argument("--target-lo", type=float, default=0.2,
                   help="brightness that video black maps to (toned: 0.05)")
    p.add_argument("--target-hi", type=float, default=0.64,
                   help="brightness that video white maps to (toned: 0.75)")
    p.add_argument("--region-cap", type=float, default=0.08,
                   help="max. fraction of cells per frame from the same region (0 = off)")
    p.add_argument("--switch", type=float, default=0.004,
                   help="bonus for keeping the current tile (cost units, MSE scale)")
    p.add_argument("--usage", type=float, default=0.002,
                   help="penalty per ln(1 + uses) of a window")
    p.add_argument("--hold-dmean", type=float, default=0.15,
                   help="switch tile when the cell brightness changed by more than this "
                        "fraction of the tone range since the tile was chosen")
    p.add_argument("--max-hold", type=int, default=20,
                   help="flat cells switch after at most N frames")
    p.add_argument("--levels", type=int, default=64, help="brightness levels of the flat pools")
    p.add_argument("--pool", type=int, default=6000, help="windows per flat pool")
    p.add_argument("--flat-opts", type=int, default=400,
                   help="pool entries considered per flat cell")
    p.add_argument("--limit", type=int, default=0, help="only the first N frames (0 = all)")
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    if a.cmd in ("prep", "all"):
        cmd_prep(a)
    if a.cmd in ("search", "all"):
        cmd_search(a)
    if a.cmd in ("assign", "all"):
        cmd_assign(a)


if __name__ == "__main__":
    main()
