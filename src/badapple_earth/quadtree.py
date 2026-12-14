"""Adaptive quadtree mosaic: ``bae quadtree plan|hires|still|render``.

Every video frame is drawn as a mosaic of real Sentinel-2 windows. Where the
frame is flat (large black or white areas) the mosaic uses big tiles, so the
satellite images stay recognisable as landscapes; only along sharp edges of
the silhouette are tiles split into quarters, down to ``depth - 1`` times
(8x6 -> 16x12 -> 32x24 -> 64x48 with the defaults).

Commands
--------
``plan``    run the temporal tile assignment and write ``$BAE_DATA/runs/qt_<cols>x<rows>_d<depth>/<plan>``
``hires``   build the high-resolution cache for the big tiles (levels 0..``hires-levels``-1),
            read straight from the scene COGs
``still``   render PNG stills of ``--frames`` to ``$BAE_DATA/out/quadtree/``
``render``  render the whole plan to an MP4 (with the Bad Apple!! audio track)

Algorithm
---------
**Working frame and node features.** Each 480x360 frame is resized to a
working resolution where a finest-level node is ``--finest`` px wide
(``U = finest * 2^(depth-1)`` px per base cell). For every node of every level
a ``F x F`` thumbnail is computed with an exact area-resampling matrix. Target
grey values are mapped into ``[target-lo, target-hi]``: video black becomes a
dark landscape and video white a bright one, so pure white never has to be
faked by overexposing satellite imagery. A node feature is the thumbnail plus
its horizontal and vertical gradients (weight ``--grad-w``), so the cost also
rewards edges in the right place.

**Split criterion: sharp edges only.** A pixel is an edge pixel when the grey
step to its left or upper neighbour exceeds ``--edge-thr``. The number of
edge pixels in a node divided by the node width approximates the length of
sharp edges inside the node, measured in node widths. Soft gradients (the
moonlit sky scenes) contain no sharp steps, so they stay large tiles that are
matched by a window with a similar gradient instead of being shattered.

**Hysteresis and minimum lifetime.** The tree structure is temporal: a node
splits when its edge length exceeds ``--split-hi`` and, once split, stays
split while it is above ``--split-lo``. In addition a node that changed its
split state keeps the new state for at least ``--min-life`` frames. Together
this removes the flicker of tiles that would otherwise split and merge on
alternate frames.

**Per-node GPU top-k.** Leaves that are not flat (grey range >= 12 % of the
target range) are matched on the GPU (``opencl.GainTopK``) against every
window in all 8 D4 orientations (4 rotations x mirror). The gradient part of
the feature is folded into the pixel comparison exactly (a fixed ``P x P``
matrix), so the GPU only compares ``F^2`` values per candidate and returns
the ``--k`` best candidates per leaf. Flat leaves need no GPU: for a constant
target the cost only depends on candidate statistics, so a pre-sorted pool
per brightness level (``--levels``, ``--pool``) is used.

**Tone model.** The cost is the exact squared error after the best allowed
tone adjustment ``y = a*x + b`` per tile (contrast ``a`` in
``[amin, amax]``, brightening ``b`` up to ``bmax``, with regularisation
``lam`` and ``lamb`` pulling towards ``a = 1, b = 0``). Windows with
no-data corners (fraction above ``--nodata``) get a prohibitive bias and are
never chosen. The defaults are a "natural" preset: only small tone changes,
so the satellite colours stay believable.

**Temporal assignment.** Per frame, leaves are assigned greedily (biggest
level first, then by regret = gap between best and second best option);
no window is used twice in the same frame (uniqueness):

* *Stay bonus.* A leaf keeps its current window while the stay cost is at
  most ``(1 + stay-rel) * best_alternative + switch``: relative to the cost
  level, so detailed tiles are not swapped for marginal gains. Flat leaves
  are held for at most ``--max-hold`` frames (staggered start ages) and while
  their brightness does not drift by more than ``--hold-dmean`` of the range.
* *Inheritance from parent tiles.* A node that appears because its parent
  split (or its children merged) inherits from its predecessor tile: up to
  ``--inherit-max`` neighbouring windows of the same scene around the
  predecessor window are added as extra options with a bonus ``--inherit``.
  A splitting tile therefore looks like it breaks into pieces of the same
  landscape rather than being replaced by unrelated imagery.
* *Colour coherence penalty.* Small tiles (level >= 1) pay
  ``chroma-w * |ab - ref|^2 / chroma-scale^2``, the distance of their mean
  Lab a/b chroma to the area-weighted chroma of the 3x3 base-cell
  neighbourhood (already placed tiles of this frame, plus half weight from the
  previous frame). This avoids confetti of unrelated colours along edges.
* *Usage penalty.* ``usage * log1p(uses[w])`` where ``uses`` counts how
  often a window was newly placed, decayed by ``--usage-decay`` per frame.
  This spreads the ~147k windows over the whole video instead of reusing the
  same favourites.

**Rendering.** Big tiles (levels below ``--hires-levels``) come from a
high-resolution cache read directly from the scene COGs; its colours are
matched per channel (mean/std) to the 128 px index thumbnails the plan was
computed on, so hi-res and low-res tiles look the same. Each tile gets its
tone ``a, b`` applied; a thin darkened border (``--grout``) separates tiles.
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
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from badapple_earth import paths
from badapple_earth.mosaic import (CandStats, build_features, build_frames, costs_exact, d4,
                                   flat_pools, grad_fold_matrix)
from badapple_earth.render import add_inset, encoder_args, tone_apply

# Defaults of the final v2 plan (qt_v2.npz).
DEFAULT_PLAN = "qt_v2.npz"
OUT_SUBDIR = "quadtree"


# ------------------------------------------------------------------ helpers --
def resample_matrix(n_in: int, F: int) -> np.ndarray:
    """``cv2.INTER_AREA`` is linear and separable -> express it as a matrix ``[F, n_in]``."""
    eye = np.eye(n_in, dtype=np.float32)
    return np.stack([cv2.resize(eye[:, j:j + 1].T, (F, 1), interpolation=cv2.INTER_AREA)[0]
                     for j in range(n_in)], 1)


class Geo:
    """Quadtree geometry of the working frame."""

    def __init__(self, base_cols: int, base_rows: int, depth: int, finest: int, F: int):
        self.bc, self.br, self.depth, self.F = base_cols, base_rows, depth, F
        self.U = finest * 2 ** (depth - 1)            # node size of level 0 in working px
        self.W, self.H = self.bc * self.U, self.br * self.U
        self.cols = [self.bc << L for L in range(depth)]
        self.rows = [self.br << L for L in range(depth)]
        self.cs = [self.U >> L for L in range(depth)]
        n = [c * r for c, r in zip(self.cols, self.rows)]
        self.off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)   # node id offsets
        self.R = [resample_matrix(s, F) for s in self.cs]

    def work(self, gray: np.ndarray) -> np.ndarray:
        return cv2.resize(np.asarray(gray), (self.W, self.H),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0

    def thumbs(self, x: np.ndarray, L: int) -> np.ndarray:
        """Working frame -> ``F x F`` thumbnails of all level-``L`` nodes ``[rows, cols, F, F]``."""
        cs, R = self.cs[L], self.R[L]
        b = x.reshape(self.rows[L], cs, self.cols[L], cs)
        t1 = b @ R.T                                         # [r, cs, c, F]
        return np.matmul(R, t1.transpose(0, 2, 1, 3))        # [r, c, F, F]


def feats_of(th: np.ndarray, grad_w: float) -> np.ndarray:
    """Thumbnails ``[N, F, F]`` -> features ``[N, 3F^2]`` (pixels, w*dx, w*dy)."""
    gx = np.zeros_like(th)
    gy = np.zeros_like(th)
    gx[:, :, :-1] = th[:, :, 1:] - th[:, :, :-1]
    gy[:, :-1, :] = th[:, 1:, :] - th[:, :-1, :]
    n = len(th)
    return np.concatenate([th.reshape(n, -1), grad_w * gx.reshape(n, -1),
                           grad_w * gy.reshape(n, -1)], 1)


def tone_of(a: argparse.Namespace) -> Any:
    from badapple_earth.opencl import Tone
    return Tone(a.amin, a.amax, a.bmax, a.lam, a.lamb)


def run_dir(base_cols: int, base_rows: int, depth: int) -> Path:
    d = paths.RUNS / f"qt_{base_cols}x{base_rows}_d{depth}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def plan_path(a: argparse.Namespace) -> Path:
    """``--plan`` as a bare file name lives in the run directory; anything else is a path."""
    p = Path(a.plan).expanduser()
    if p.is_absolute() or p.parent != Path("."):
        return p.resolve()
    return run_dir(a.base_cols, a.base_rows, a.depth) / p


def hires_path(plan: Path, size: int) -> Path:
    return plan.parent / f"hires{size}_{plan.stem}.npy"


def edge_len(e: np.ndarray, rows: int, cols: int, cs: int) -> np.ndarray:
    """Edge pixels per node divided by the node width (~ edge length in node widths)."""
    return e.reshape(rows, cs, cols, cs).sum((1, 3)) / cs


def load_meta() -> list[dict]:
    return json.loads((paths.INDEX / "meta.json").read_text(encoding="utf-8"))


def window_chroma() -> np.ndarray:
    """Mean Lab a/b chroma per window (cached as ``index/lab_ab_mean.npy``)."""
    out = paths.INDEX / "lab_ab_mean.npy"
    if out.exists():
        return np.load(out)
    bgr = np.load(paths.INDEX / "bgr128.npy", mmap_mode="r")
    ab = np.empty((len(bgr), 2), np.float32)
    for s in range(0, len(bgr), 4096):
        x = np.asarray(bgr[s:s + 4096, ::4, ::4])
        lab = cv2.cvtColor(x.reshape(-1, 32, 3), cv2.COLOR_BGR2LAB).reshape(len(x), -1, 3)
        ab[s:s + 4096] = lab[..., 1:].astype(np.float32).mean(1) - 128.0
    np.save(out, ab)
    return ab


class SceneNeighbours:
    """Windows of the same scene near a given window (for tile inheritance).

    The neighbourhood is a square of ``radius`` scene pixels around the window
    centre (the default 1024 px matches the 2048 px source tiles of the
    original research code), sorted by distance.
    """

    def __init__(self, meta: Sequence[dict], usable: np.ndarray, radius: float, limit: int):
        self.radius, self.limit = radius, limit
        xy = np.array([[m["window"][0] + m["window"][2] / 2, m["window"][1] + m["window"][3] / 2]
                       for m in meta], np.float32)
        src = np.array([m["source_id"] for m in meta])
        _, self.scene = np.unique(src, return_inverse=True)
        order = np.argsort(self.scene, kind="stable")
        starts = np.searchsorted(self.scene[order], np.arange(self.scene.max() + 2))
        self.members = [order[starts[s]:starts[s + 1]] for s in range(len(starts) - 1)]
        self.members = [w[usable[w]] for w in self.members]
        self.xy = xy
        self.cache: dict[int, np.ndarray] = {}

    def __call__(self, w: int) -> np.ndarray:
        r = self.cache.get(w)
        if r is None:
            m = self.members[self.scene[w]]
            d = np.abs(self.xy[m] - self.xy[w]).max(1)
            ok = (d <= self.radius) & (m != w)
            m, d = m[ok], d[ok]
            r = m[np.argsort(d, kind="stable")][:self.limit]
            self.cache[w] = r
        return r


# --------------------------------------------------------------------- plan --
def cmd_plan(a: argparse.Namespace) -> None:
    from badapple_earth.opencl import GainTopK

    g = Geo(a.base_cols, a.base_rows, a.depth, a.finest, a.F)
    frames = build_frames()
    feats = build_features(a.F, a.grad_w)
    n = len(frames) if not a.limit else min(a.limit, len(frames))
    P, D = a.F * a.F, feats.shape[1]
    lo, hi = a.target_lo, a.target_hi
    tone = tone_of(a)
    t0 = time.time()
    st_ = CandStats(feats, P, a.sat_w)
    bad = np.load(paths.INDEX / "nodata_frac.npy") > a.nodata
    st_.bias = st_.bias + np.repeat(np.where(bad, 100.0, 0.0), 8).astype(np.float32)
    M = grad_fold_matrix(a.F, a.grad_w)
    pix = np.ascontiguousarray(np.asarray(feats[:, :P]))
    gpu = GainTopK(pix, P, tone, st_.bias, k=a.k, cc=st_.cc)
    del pix
    pool_i, pool_c = flat_pools(st_, a.F, D, a.levels, a.pool, tone)
    chroma = window_chroma()
    neigh = SceneNeighbours(load_meta(), ~bad, a.inherit_radius, a.inherit_max)
    print(f"ready in {time.time() - t0:.0f}s ({gpu.device_name}), "
          f"{len(neigh.members)} scenes, {int(bad.sum())} no-data windows excluded", flush=True)

    NN = int(g.off[-1])
    lvl_of = np.repeat(np.arange(g.depth), np.diff(g.off))
    pos_in = np.arange(NN) - g.off[lvl_of]
    node_r = pos_in // np.array(g.cols)[lvl_of]
    node_c = pos_in % np.array(g.cols)[lvl_of]
    node_br = (node_r >> lvl_of).astype(np.int64)      # base cell of every node
    node_bc = (node_c >> lvl_of).astype(np.int64)
    area = (0.25 ** lvl_of).astype(np.float32)
    cols_arr = np.array(g.cols)

    def parent(nd: np.ndarray) -> np.ndarray:
        L = lvl_of[nd]
        Lp = np.maximum(L - 1, 0)
        return np.where(L > 0, g.off[Lp] + (node_r[nd] >> 1) * cols_arr[Lp] + (node_c[nd] >> 1), -1)

    split_st = [np.zeros((g.rows[L], g.cols[L]), bool) for L in range(g.depth)]
    since = [np.full((g.rows[L], g.cols[L]), 10 ** 6, np.int64) for L in range(g.depth)]
    rng = np.random.default_rng(1)
    cur = np.full(NN, -1, np.int64)          # current candidate per node (-1: not a leaf)
    last = np.full(NN, -1, np.int64)         # last candidate per node, kept after it stops being a leaf
    age = rng.integers(0, max(1, a.max_hold), NN)   # staggered hold ages
    chosen_mean = np.zeros(NN, np.float32)
    uses = np.zeros(feats.shape[0] // 8, np.float32)
    max_dm = a.hold_dmean * (hi - lo)
    mu = a.usage
    bR, bC = g.rows[0], g.cols[0]
    prev_map = np.zeros((bR, bC, 3), np.float32)       # per base cell: sum w*a, w*b, w

    out_ptr = [0]
    out_node: list[np.ndarray] = []
    out_cand: list[np.ndarray] = []
    out_a: list[np.ndarray] = []
    out_b: list[np.ndarray] = []
    out_cost: list[np.ndarray] = []
    switches = np.zeros(n, np.int32)
    nleaves = np.zeros(n, np.int32)
    newnodes = np.zeros(n, np.int32)
    t1 = time.time()
    for s0 in range(0, n, a.chunk):
        fr = np.asarray(frames[s0:min(n, s0 + a.chunk)])
        # --- 1. trees and targets of all frames in the chunk ---
        blk = []
        for gray in fr:
            x0 = g.work(gray)
            e = np.zeros_like(x0, bool)
            e[:, 1:] |= np.abs(np.diff(x0, axis=1)) > a.edge_thr
            e[1:, :] |= np.abs(np.diff(x0, axis=0)) > a.edge_thr
            x = lo + (hi - lo) * x0
            active = np.ones((bR, bC), bool)
            nodes_l, ths = [], []
            for L in range(g.depth):
                th = g.thumbs(x, L)
                if L < g.depth - 1:
                    el = edge_len(e, g.rows[L], g.cols[L], g.cs[L])
                    st, sn = split_st[L], since[L]
                    want = (el > a.split_hi) | (st & (el > a.split_lo))   # hysteresis
                    want |= st & (sn < a.min_life)                       # minimum lifetime
                    sp = active & want
                    since[L] = np.where(sp != st, 0, sn + 1)
                    split_st[L] = sp
                    leaf = active & ~sp
                    active = np.repeat(np.repeat(sp, 2, 0), 2, 1)
                else:
                    leaf = active
                rr, cc = np.nonzero(leaf)
                nodes_l.append(g.off[L] + rr * g.cols[L] + cc)
                ths.append(th[rr, cc])
            nodes = np.concatenate(nodes_l)
            th = np.concatenate(ths)
            tf = feats_of(th, a.grad_w)
            flat = (th.max((1, 2)) - th.min((1, 2))) < 0.12 * (hi - lo)
            blk.append((nodes, tf, th.mean((1, 2)), flat))
        # --- 2. GPU top-k for all non-flat leaves of the chunk ---
        T = np.concatenate([b[1][~b[3]] for b in blk])
        tc_ = ti_ = None
        if len(T):
            tp = T[:, :P]
            tc_, ti_ = gpu.query(np.ascontiguousarray(tp @ M), tt=(T * T).sum(1), ts=tp.sum(1))
        tptr = 0
        # --- 3. temporal assignment per frame ---
        for j, (nodes, tf, means, flat) in enumerate(blk):
            i = s0 + j
            C = len(nodes)
            Ls = lvl_of[nodes]
            lv = np.clip(np.rint(means * (a.levels - 1)).astype(int), 0, a.levels - 1)
            nf = np.flatnonzero(~flat)
            nf_row = {int(c): tptr + k for k, c in enumerate(nf)}
            tptr += len(nf)
            alive = np.zeros(NN, bool)
            alive[nodes] = True
            prev_leaf = cur >= 0
            cur[~alive] = -1
            ccur = cur[nodes]
            isnew = ccur < 0
            newnodes[i] = int(isnew.sum())

            # predecessor tile of new nodes: the parent (split) or first child (merge)
            pred = np.full(C, -1, np.int64)
            par = parent(nodes)
            for c in np.flatnonzero(isnew):
                p_ = par[c]
                if p_ >= 0 and prev_leaf[p_]:
                    pred[c] = last[p_]
                elif Ls[c] < g.depth - 1:
                    L = Ls[c]
                    ch = g.off[L + 1] + (node_r[nodes[c]] * 2) * g.cols[L + 1] + node_c[nodes[c]] * 2
                    if prev_leaf[ch]:
                        pred[c] = last[ch]

            def base_options(c: int) -> tuple[np.ndarray, np.ndarray]:
                r = nf_row.get(c)
                if r is not None:
                    ok = ti_[r] >= 0
                    return ti_[r][ok].astype(np.int64), tc_[r][ok]
                return pool_i[lv[c], :a.flat_opts].astype(np.int64), pool_c[lv[c], :a.flat_opts]

            extras: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for c in np.flatnonzero(pred >= 0):
                pw = int(pred[c] >> 3)
                wins = neigh(pw)
                if len(wins):
                    ec = wins.astype(np.int64) * 8 + (pred[c] & 7)    # same orientation
                    cost = costs_exact(feats, st_, ec, np.repeat(tf[c:c + 1], len(ec), 0),
                                       tone, P)[0]
                    extras[int(c)] = (ec, cost.astype(np.float32) - a.inherit)

            def options(c: int) -> tuple[np.ndarray, np.ndarray]:
                ci, cs = base_options(c)
                ex = extras.get(c)
                if ex is not None:
                    ci, cs = np.concatenate([ci, ex[0]]), np.concatenate([cs, ex[1]])
                return ci, cs

            # best alternative (different window) per leaf, for the stay decision
            best_alt = np.full(C, 1e9, np.float32)
            fl_c = np.flatnonzero(flat)
            cnt = np.bincount(lv[fl_c], minlength=a.levels)
            rank = np.minimum(cnt[lv[fl_c]], a.flat_opts - 1)
            best_alt[fl_c] = pool_c[lv[fl_c], rank]
            for c in nf:
                ci, cs = base_options(int(c))
                for xx, v in zip(ci[:2], cs[:2]):
                    if ccur[c] < 0 or (xx >> 3) != (ccur[c] >> 3):
                        best_alt[c] = v + mu * np.log1p(uses[xx >> 3])
                        break
            has = ~isnew
            stay_cost = np.full(C, np.inf, np.float32)
            if has.any():
                stay_cost[has] = costs_exact(feats, st_, ccur[has], tf[has], tone, P)[0]
            nage = age[nodes]
            # flat: max hold + brightness drift; detailed: stay bonus relative to the cost level
            hold_flat = flat & (nage < a.max_hold) & (np.abs(means - chosen_mean[nodes]) <= max_dm)
            stay = has & np.where(flat, hold_flat & (stay_cost - a.switch <= best_alt),
                                  stay_cost <= best_alt * (1 + a.stay_rel) + a.switch)

            cmap = np.zeros((bR, bC, 3), np.float32)
            taken: set[int] = set()

            def put(c: int, cand: int) -> None:
                w = cand >> 3
                ar = area[nodes[c]]
                cmap[node_br[nodes[c]], node_bc[nodes[c]]] += (ar * chroma[w, 0], ar * chroma[w, 1], ar)

            for c in np.flatnonzero(stay):
                w = int(ccur[c] >> 3)
                if w in taken:
                    stay[c] = False
                else:
                    taken.add(w)
                    put(int(c), int(ccur[c]))
            free = np.flatnonzero(~stay)
            reg = []
            for c in free:
                _, cs = base_options(int(c))
                reg.append(cs[1] - cs[0] if len(cs) > 1 else 1e9)
            ordr = free[np.lexsort((-np.array(reg), Ls[free]))]   # big tiles first, then by regret
            new = ccur.copy()
            pad_prev = np.pad(prev_map, ((1, 1), (1, 1), (0, 0)))
            for c in ordr:
                c = int(c)
                ci, cs = options(c)
                pc = cs + mu * np.log1p(uses[ci >> 3])
                if Ls[c] >= 1 and a.chroma_w > 0:
                    br, bc = node_br[nodes[c]], node_bc[nodes[c]]
                    cm = np.pad(cmap, ((1, 1), (1, 1), (0, 0)))[br:br + 3, bc:bc + 3].sum((0, 1))
                    cm = cm + 0.5 * pad_prev[br:br + 3, bc:bc + 3].sum((0, 1))
                    if cm[2] > 0:
                        ref = cm[:2] / cm[2]
                        d2 = ((chroma[ci >> 3] - ref) ** 2).sum(1)
                        pc = pc + a.chroma_w * d2 / (a.chroma_scale ** 2)
                if ccur[c] >= 0:   # a leaf that did not stay must change its window
                    pc = np.where((ci >> 3) == (ccur[c] >> 3), np.float32(1e9), pc)
                pick = -1
                for k in np.argsort(pc, kind="stable"):
                    if int(ci[k] >> 3) not in taken:
                        pick = int(ci[k])
                        break
                if pick < 0:
                    for xx in pool_i[lv[c]]:
                        if int(xx >> 3) not in taken:
                            pick = int(xx)
                            break
                taken.add(pick >> 3)
                new[c] = pick
                put(c, pick)
            prev_map = cmap
            changed = new != ccur
            chosen_mean[nodes[changed]] = means[changed]
            age[nodes] = np.where(changed, 0, nage + 1)
            uses *= a.usage_decay
            np.add.at(uses, new[changed] >> 3, 1.0)
            cur[nodes] = new
            last[nodes] = new
            cost, av, bv = costs_exact(feats, st_, new, tf, tone, P)
            out_node.append(nodes.astype(np.int32))
            out_cand.append(new.astype(np.int32))
            out_a.append(av.astype(np.float16))
            out_b.append(bv.astype(np.float16))
            out_cost.append(cost.astype(np.float32))
            out_ptr.append(out_ptr[-1] + C)
            switches[i] = int(changed.sum())
            nleaves[i] = C
        el = time.time() - t1
        done = min(n, s0 + a.chunk)
        if (s0 // a.chunk) % 8 == 0 or done == n:
            print(f"  {done}/{n}  leaves {nleaves[s0:done].mean():.0f}  "
                  f"switches {switches[s0:done].mean():.1f} (new {newnodes[s0:done].mean():.1f})  "
                  f"{el:.0f}s  ETA {el / done * (n - done):.0f}s", flush=True)
    meta = {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str)) and k != "func"}
    meta.update(n_frames=int(n), mean_leaves=float(nleaves.mean()),
                mean_switches=float(switches.mean()), mean_new=float(newnodes.mean()),
                distinct_windows=int(len(np.unique(np.concatenate(out_cand) >> 3))),
                mean_cost=float(np.concatenate(out_cost).mean()))
    out = plan_path(a)
    np.savez(out, ptr=np.array(out_ptr, np.int64), node=np.concatenate(out_node),
             cand=np.concatenate(out_cand), a=np.concatenate(out_a), b=np.concatenate(out_b),
             cost=np.concatenate(out_cost), switches=switches, newnodes=newnodes,
             meta=json.dumps(meta))
    print(json.dumps({k: meta[k] for k in ("n_frames", "mean_leaves", "mean_switches",
                                           "mean_new", "distinct_windows", "mean_cost")}))
    print(f"plan written: {out}  ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------- hi-res --
def _read_window_fallback(entry: dict, out_px: int) -> np.ndarray:
    """Local stand-in for ``windows.read_window`` (same contract and styling)."""
    import rasterio
    from rasterio.windows import Window

    x, y, w, h = entry["window"]
    with rasterio.open(paths.SCENES / entry["source_id"] / "visual.tif") as ds:
        rgb = ds.read((1, 2, 3), window=Window(x, y, w, h), boundless=True, fill_value=0)
    bgr = np.ascontiguousarray(rgb.transpose(1, 2, 0)[..., ::-1])
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.12, 0, 255)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return cv2.resize(bgr, (out_px, out_px), interpolation=cv2.INTER_AREA)


def window_reader() -> Callable[[dict, int], np.ndarray]:
    try:
        from badapple_earth.windows import read_window
        return read_window
    except ImportError:
        print("note: badapple_earth.windows.read_window not available, using local fallback",
              flush=True)
        return _read_window_fallback


def color_match(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Match per-channel mean/std of ``img`` to ``ref`` (the 128 px index thumbnail)."""
    lr = cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    lr = lr.reshape(-1, 3).astype(np.float32)
    rf = ref.reshape(-1, 3).astype(np.float32)
    m1, s1 = lr.mean(0), lr.std(0) + 1e-3
    m2, s2 = rf.mean(0), rf.std(0)
    return np.clip((img.astype(np.float32) - m1) * (s2 / s1) + m2, 0, 255).astype(np.uint8)


_H: dict[str, Any] = {}


def _hires_job(job: tuple[str, list[int]]) -> list[tuple[int, np.ndarray]]:
    _, wins = job
    meta, bgr, S, read = _H["meta"], _H["bgr"], _H["S"], _H["read"]
    return [(w, color_match(read(meta[w], S), np.asarray(bgr[w]))) for w in wins]


def cmd_hires(a: argparse.Namespace) -> None:
    t0 = time.time()
    plan = plan_path(a)
    Z = np.load(plan)
    m = json.loads(str(Z["meta"]))
    off = np.concatenate([[0], np.cumsum([(m["base_cols"] << L) * (m["base_rows"] << L)
                                          for L in range(m["depth"])])])
    L = np.searchsorted(off, Z["node"], side="right") - 1
    wins = np.unique(Z["cand"][L <= a.hires_levels - 1] >> 3)
    meta_w = load_meta()
    by_scene: dict[str, list[int]] = {}
    for w in wins.tolist():
        by_scene.setdefault(meta_w[w]["source_id"], []).append(w)
    # split big scenes into chunks so that all workers stay busy
    jobs = [(s, ws[k:k + 64]) for s, ws in by_scene.items() for k in range(0, len(ws), 64)]
    S = a.hires_size
    out = hires_path(plan, S)
    tmp = out.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.uint8, shape=(len(wins), S, S, 3))
    pos = {w: k for k, w in enumerate(wins.tolist())}
    _H.update(meta=meta_w, bgr=np.load(paths.INDEX / "bgr128.npy", mmap_mode="r"), S=S,
              read=window_reader())
    with mp.get_context("fork").Pool(a.jobs or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for k, res in enumerate(pool.imap_unordered(_hires_job, jobs)):
            for w, im in res:
                arr[pos[w]] = im
            if k % 100 == 0:
                print(f"  hires {k}/{len(jobs)} jobs  {time.time() - t0:.0f}s", flush=True)
    arr.flush()
    del arr
    tmp.replace(out)
    np.save(out.with_name(out.stem + "_ids.npy"), wins.astype(np.int32))
    print(f"hires cache: {len(wins)} windows from {len(by_scene)} scenes -> {out}  "
          f"({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------- render --
class TileCache:
    """Resized, oriented tiles (LRU); big tiles come from the hi-res cache when present."""

    def __init__(self, bgr: np.ndarray, hires: np.ndarray | None = None,
                 hires_ids: np.ndarray | None = None, size: int = 6000, hires_min: int = 64):
        self.bgr, self.size, self.hires, self.hires_min = bgr, size, hires, hires_min
        self.hpos = {int(w): k for k, w in enumerate(hires_ids)} if hires_ids is not None else {}
        self.lru: OrderedDict = OrderedDict()

    @classmethod
    def for_plan(cls, plan: Path, hires_size: int | None = None, use_hires: bool = True,
                 **kw: Any) -> "TileCache":
        """Cache for ``plan``; uses ``hires<size>_<plan>.npy`` (largest found if size is None)."""
        bgr = np.load(paths.INDEX / "bgr128.npy", mmap_mode="r")
        hp: Path | None = None
        if use_hires:
            if hires_size:
                hp = hires_path(plan, hires_size)
            else:
                found = sorted(plan.parent.glob(f"hires*_{plan.stem}.npy"),
                               key=lambda p: int(p.name[5:].split("_")[0]) if
                               p.name[5:].split("_")[0].isdigit() else 0)
                found = [p for p in found if not p.name.endswith("_ids.npy")]
                hp = found[-1] if found else None
        if hp is not None and hp.exists():
            print(f"hi-res cache: {hp.name}", flush=True)
            return cls(bgr, np.load(hp, mmap_mode="r"),
                       np.load(hp.with_name(hp.stem + "_ids.npy")), **kw)
        if use_hires:
            print("no hi-res cache found (run `bae quadtree hires`), using 128 px tiles", flush=True)
        return cls(bgr, **kw)

    def get(self, cand: int, w: int, h: int) -> np.ndarray:
        key = (cand, w, h)
        t = self.lru.get(key)
        if t is not None:
            self.lru.move_to_end(key)
            return t
        k = self.hpos.get(cand >> 3)
        src = self.hires[k] if (k is not None and max(w, h) > self.hires_min) else self.bgr[cand >> 3]
        img = np.ascontiguousarray(d4(np.asarray(src), cand & 7))
        interp = cv2.INTER_AREA if max(w, h) <= img.shape[0] else cv2.INTER_CUBIC
        t = cv2.resize(img, (w, h), interpolation=interp).astype(np.float32)
        self.lru[key] = t
        if len(self.lru) > self.size:
            self.lru.popitem(last=False)
        return t


class Plan:
    """A quadtree plan: per frame the leaves (level, row, col, candidate, tone a/b).

    ``W x H`` is the output size; tile edges are rounded, so any size works.
    """

    def __init__(self, path: Path, W: int, H: int):
        Z = np.load(path)
        self.path = path
        self.meta = m = json.loads(str(Z["meta"]))
        self.ptr, self.node, self.cand = Z["ptr"], Z["node"], Z["cand"]
        self.a, self.b = Z["a"].astype(np.float32), Z["b"].astype(np.float32)
        self.bc, self.br, self.depth = m["base_cols"], m["base_rows"], m["depth"]
        self.W, self.H = W, H
        self.cols = np.array([self.bc << L for L in range(self.depth)])
        rows = [self.br << L for L in range(self.depth)]
        self.off = np.concatenate([[0], np.cumsum(self.cols * np.array(rows))])
        self.xe = [np.rint(np.arange(c + 1) * W / c).astype(int) for c in self.cols]
        self.ye = [np.rint(np.arange(r + 1) * H / r).astype(int) for r in rows]

    def __len__(self) -> int:
        return len(self.ptr) - 1

    def node_ids(self, i: int) -> np.ndarray:
        return self.node[self.ptr[i]:self.ptr[i + 1]]

    def leaves(self, i: int) -> tuple[np.ndarray, ...]:
        s, e = self.ptr[i], self.ptr[i + 1]
        nd = self.node[s:e]
        L = np.searchsorted(self.off, nd, side="right") - 1
        k = nd - self.off[L]
        cols = self.cols[L]
        return L, k // cols, k % cols, self.cand[s:e], self.a[s:e], self.b[s:e]


def render_frame(tc: TileCache, pl: Plan, i: int, grout: float) -> np.ndarray:
    """Render frame ``i`` of the plan at ``pl.W x pl.H`` (BGR uint8)."""
    out = np.empty((pl.H, pl.W, 3), np.float32)
    for L, r, c, cand, av, bv in zip(*pl.leaves(i)):
        x0, x1 = pl.xe[L][c], pl.xe[L][c + 1]
        y0, y1 = pl.ye[L][r], pl.ye[L][r + 1]
        t = tone_apply(tc.get(int(cand), x1 - x0, y1 - y0), float(av), float(bv))
        if grout < 1.0:
            t = t.copy()
            t[0, :] *= grout
            t[:, 0] *= grout
        out[y0:y1, x0:x1] = t
    return np.clip(out, 0, 255).astype(np.uint8)


def audio_input(start_s: float = 0.0) -> list[str]:
    """ffmpeg input args for the Bad Apple!! audio track (empty if the video is missing)."""
    if not paths.VIDEO.exists():
        print(f"warning: {paths.VIDEO} not found, rendering without audio", flush=True)
        return []
    return (["-ss", f"{start_s:.3f}"] if start_s > 0 else []) + ["-i", str(paths.VIDEO)]


_W: dict[str, Any] = {}


def _render_one(i: int) -> bytes:
    w = _W
    img = render_frame(w["tc"], w["pl"], i, w["grout"])
    if w["layout"] == "split":
        img = add_inset(img, np.asarray(w["frames"][i]))
    return img.tobytes()


def cmd_render(a: argparse.Namespace, still: bool) -> None:
    W = a.width
    H = int(round(a.width * a.base_rows / a.base_cols))
    plan = plan_path(a)
    pl = Plan(plan, W, H)
    tc = TileCache.for_plan(plan, a.hires_size, not a.no_hires)
    frames = build_frames()
    out_dir = paths.OUT / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if still:
        for i in [int(x) for x in a.frames.split(",") if x.strip()]:
            img = render_frame(tc, pl, i, a.grout)
            if a.layout == "split":
                img = add_inset(img, np.asarray(frames[i]))
            p = out_dir / f"{plan.stem}{a.tag}_frame{i:05d}.png"
            cv2.imwrite(str(p), img)
            print(p)
        return
    n = len(pl) if not a.limit else min(a.limit, len(pl))
    out = Path(a.out) if a.out else out_dir / f"bad_apple_{plan.stem}_{a.layout}.mp4"
    hw = ["-vaapi_device", a.vaapi_device] if "vaapi" in a.encoder else []
    aud = audio_input()
    cmd = (["ffmpeg", "-y", "-v", "error"] + hw +
           ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-framerate", "30",
            "-i", "-"] + aud + ["-map", "0:v"] + (["-map", "1:a?"] if aud else []) +
           encoder_args(a.encoder, a.crf) + ["-c:a", "aac", "-b:a", "256k",
                                             "-t", f"{n / 30.0:.3f}", str(out)])
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None
    _W.update(tc=tc, pl=pl, grout=a.grout, layout=a.layout, frames=frames)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.jobs or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for i, buf in enumerate(pool.imap(_render_one, range(n), chunksize=8)):
            ff.stdin.write(buf)
            if i % 500 == 0:
                el = time.time() - t0
                print(f"  render {i}/{n}  {el:.0f}s  ETA {el / max(1, i) * (n - i):.0f}s",
                      flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"done: {out}  ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------- CLI --
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bae quadtree", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["plan", "hires", "still", "render"])
    g = p.add_argument_group("tree")
    g.add_argument("--base-cols", type=int, default=8, help="tiles per row at level 0")
    g.add_argument("--base-rows", type=int, default=6, help="tile rows at level 0")
    g.add_argument("--depth", type=int, default=4, help="number of levels (4: 8x6 .. 64x48)")
    g.add_argument("--finest", type=int, default=10, help="working px of a finest-level node")
    g.add_argument("--edge-thr", type=float, default=0.2,
                   help="grey step per pixel (0..1) that counts as a sharp edge")
    g.add_argument("--split-hi", type=float, default=0.45,
                   help="split when the edge length (in node widths) exceeds this")
    g.add_argument("--split-lo", type=float, default=0.15,
                   help="stay split while the edge length exceeds this (hysteresis)")
    g.add_argument("--min-life", type=int, default=6,
                   help="frames a node keeps a new split state at least")
    g = p.add_argument_group("matching and tone")
    g.add_argument("--F", type=int, default=16, help="thumbnail size for matching")
    g.add_argument("--grad-w", type=float, default=1.0, help="weight of the gradient features")
    g.add_argument("--k", type=int, default=32, help="GPU top-k candidates per leaf")
    g.add_argument("--amin", type=float, default=0.85, help="minimum tone contrast a")
    g.add_argument("--amax", type=float, default=1.2, help="maximum tone contrast a")
    g.add_argument("--bmax", type=float, default=0.02, help="maximum brightening b")
    g.add_argument("--lam", type=float, default=0.3, help="regularisation of a towards 1")
    g.add_argument("--lamb", type=float, default=1.0, help="regularisation of b towards 0")
    g.add_argument("--sat-w", type=float, default=0.0, help="penalty on colour saturation")
    g.add_argument("--target-lo", type=float, default=0.2, help="target grey of video black")
    g.add_argument("--target-hi", type=float, default=0.64, help="target grey of video white")
    g.add_argument("--nodata", type=float, default=0.002,
                   help="exclude windows with a larger fraction of no-data pixels")
    g.add_argument("--levels", type=int, default=64, help="brightness levels of the flat pools")
    g.add_argument("--pool", type=int, default=6000, help="candidates per flat pool")
    g.add_argument("--flat-opts", type=int, default=600, help="pool options per flat leaf")
    g = p.add_argument_group("temporal assignment")
    g.add_argument("--switch", type=float, default=0.004, help="switching cost")
    g.add_argument("--stay-rel", type=float, default=0.5,
                   help="stay while cost <= (1 + x) * best alternative + switch")
    g.add_argument("--inherit", type=float, default=0.003,
                   help="bonus for windows next to the predecessor tile (split/merge)")
    g.add_argument("--inherit-max", type=int, default=64, help="inherited options per new node")
    g.add_argument("--inherit-radius", type=float, default=1024.0,
                   help="neighbourhood (scene px) around the predecessor window")
    g.add_argument("--chroma-w", type=float, default=0.006, help="colour coherence penalty weight")
    g.add_argument("--chroma-scale", type=float, default=12.0,
                   help="Lab a/b distance that costs the full penalty")
    g.add_argument("--usage", type=float, default=0.004, help="usage penalty weight")
    g.add_argument("--usage-decay", type=float, default=0.999, help="usage decay per frame")
    g.add_argument("--hold-dmean", type=float, default=0.2,
                   help="flat leaves: max brightness drift (fraction of range) while held")
    g.add_argument("--max-hold", type=int, default=60, help="flat leaves: max frames held")
    g.add_argument("--chunk", type=int, default=64, help="frames per GPU batch")
    g.add_argument("--limit", type=int, default=0, help="only the first N frames (0 = all)")
    g.add_argument("--plan", default=DEFAULT_PLAN,
                   help="plan file name in the run directory (or a path)")
    g = p.add_argument_group("hi-res cache and rendering")
    g.add_argument("--hires-size", type=int, default=192,
                   help="px of cached hi-res tiles (use >= 256 for 1440p output)")
    g.add_argument("--hires-levels", type=int, default=2, help="levels 0..n-1 use the hi-res cache")
    g.add_argument("--no-hires", action="store_true", help="render from 128 px tiles only")
    g.add_argument("--width", type=int, default=1440, help="output width (height follows 4:3)")
    g.add_argument("--grout", type=float, default=0.65, help="brightness of tile borders (1 = off)")
    g.add_argument("--frames", default="400,1500,3000,4500", help="still: frame indices")
    g.add_argument("--tag", default="", help="still: file name suffix")
    g.add_argument("--layout", choices=["clean", "split"], default="split",
                   help="split = with the original frame as inset")
    g.add_argument("--crf", type=int, default=18, help="x264 CRF / VAAPI QP")
    g.add_argument("--encoder", choices=["x264", "vaapi", "hevc_vaapi"], default="x264")
    g.add_argument("--vaapi-device", default="/dev/dri/renderD128")
    g.add_argument("--jobs", type=int, default=0, help="worker processes (0 = cores - 1)")
    g.add_argument("--out", default="", help="render: output file")
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    paths.ensure_dirs()
    if a.cmd == "plan":
        cmd_plan(a)
    elif a.cmd == "hires":
        cmd_hires(a)
    else:
        cmd_render(a, a.cmd == "still")


if __name__ == "__main__":
    main()
