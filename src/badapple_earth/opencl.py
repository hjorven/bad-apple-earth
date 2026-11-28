"""GPU tile matching with OpenCL, called through ctypes (no PyOpenCL/PyTorch).

One call to :meth:`GainTopK.query` scores every target vector against *all*
candidate vectors (every window in each of its 8 D4 orientations) and returns
only the K best, keeping at most one orientation per window.

Cost model
----------
Each target ``t`` and candidate ``c`` is a feature vector of ``P`` pixels,
optionally followed by gradient components (see ``mosaic.feat_vec``). The
candidate is allowed an affine tone adjustment before it is compared::

    y = a * c + b      a: contrast/gain, clamped to [amin, amax]
                       b: lift towards white, clamped to [0, bmax]
                          (b is added to the pixels only, not to gradients)

``(a, b)`` is the closed-form least-squares fit of ``a*c + b`` to ``t``,
computed from five scalars per pair -- ``c.c``, ``c.t``, ``sum(c_pix)``,
``sum(t_pix)`` and ``t.t`` -- so the only O(D) work is the dot product
``c.t``, i.e. one big matrix multiplication. If the unconstrained optimum
violates a bound, the bound is applied and the other parameter is refitted
(b first, then a). The cost is the exact squared error after that tone
adjustment, plus regularisers::

    cost = |a*c + b - t|^2 / D + lam * ln(a)^2 + lamb * b^2 + bias[c] * mean(t)

This is precisely the error the renderer produces when it applies (a, b).
``bias`` is a per-candidate penalty (colour saturation, no-data windows)
scaled by the target brightness, so it matters for bright targets and fades
out for black ones.

GPU pipeline (per target batch, per candidate chunk)
----------------------------------------------------
1. ``cost_gemm``  tiled SGEMM (64x64 tiles, 4x4 register blocking) whose
   epilogue turns each dot product into the tone-fitted cost above.
2. ``topk_seg``   splits every cost row into S strided segments and keeps a
   private insertion-sorted top-K per segment.
3. ``topk_merge`` merges the segment lists into the running top-K of the row,
   de-duplicating by window (index >> 3).

Only ``[batch x K]`` values travel back to the host.

The OpenCL library is loaded lazily, so this module imports fine on machines
without a GPU; :func:`cpu_reference` gives the same results in NumPy.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_void_p

import numpy as np

_GPU = 1 << 2                                    # CL_DEVICE_TYPE_GPU
_RW, _WO, _RO, _COPY = 1 << 0, 1 << 1, 1 << 2, 1 << 5   # CL_MEM_* flags
_INF = 3.4e38

_SIGNATURES = [
    ("clGetPlatformIDs", [c_uint, POINTER(c_void_p), POINTER(c_uint)], c_int),
    ("clGetDeviceIDs", [c_void_p, c_uint, c_uint, POINTER(c_void_p), POINTER(c_uint)], c_int),
    ("clGetDeviceInfo", [c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_size_t)], c_int),
    ("clCreateContext", [c_void_p, c_uint, POINTER(c_void_p), c_void_p, c_void_p, POINTER(c_int)], c_void_p),
    ("clCreateCommandQueue", [c_void_p, c_void_p, c_uint, POINTER(c_int)], c_void_p),
    ("clCreateBuffer", [c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_int)], c_void_p),
    ("clReleaseMemObject", [c_void_p], c_int),
    ("clCreateProgramWithSource", [c_void_p, c_uint, POINTER(c_char_p), POINTER(c_size_t), POINTER(c_int)], c_void_p),
    ("clBuildProgram", [c_void_p, c_uint, POINTER(c_void_p), c_char_p, c_void_p, c_void_p], c_int),
    ("clGetProgramBuildInfo", [c_void_p, c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_size_t)], c_int),
    ("clCreateKernel", [c_void_p, c_char_p, POINTER(c_int)], c_void_p),
    ("clSetKernelArg", [c_void_p, c_uint, c_size_t, c_void_p], c_int),
    ("clEnqueueNDRangeKernel", [c_void_p, c_void_p, c_uint, POINTER(c_size_t), POINTER(c_size_t),
                                POINTER(c_size_t), c_uint, c_void_p, POINTER(c_void_p)], c_int),
    ("clEnqueueWriteBuffer", [c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p, c_uint,
                              c_void_p, POINTER(c_void_p)], c_int),
    ("clEnqueueReadBuffer", [c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p, c_uint,
                             c_void_p, POINTER(c_void_p)], c_int),
    ("clFinish", [c_void_p], c_int),
]

_NO_GPU_HELP = """\
No usable OpenCL GPU was found ({why}).

The tile search needs an OpenCL driver (an "ICD") for your GPU:
  * AMD, Mesa (simplest):  install Mesa's rusticl OpenCL (e.g. mesa-libOpenCL,
                           mesa-opencl-icd) and run with RUSTICL_ENABLE=radeonsi
                           (iris for Intel, nouveau for NVIDIA via Mesa)
  * AMD, ROCm:             install rocm-opencl / rocm-opencl-runtime
  * NVIDIA:                the proprietary driver ships libnvidia-opencl
  * Intel:                 install intel-compute-runtime (intel-opencl)
plus the ICD loader (ocl-icd / ocl-icd-libopencl1). Check with `clinfo -l`;
it must list a GPU device."""

_lib: ctypes.CDLL | None = None


def _cl() -> ctypes.CDLL:
    """Load libOpenCL on first use and declare the function signatures."""
    global _lib
    if _lib is None:
        names = ["libOpenCL.so.1", ctypes.util.find_library("OpenCL") or "libOpenCL.so"]
        err: OSError | None = None
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as e:
                err = e
        else:
            raise RuntimeError(_NO_GPU_HELP.format(why=f"cannot load libOpenCL: {err}"))
        for fname, args, res in _SIGNATURES:
            f = getattr(lib, fname)
            f.argtypes, f.restype = args, res
        _lib = lib
    return _lib


KERNELS = r"""
#ifndef TS
#define TS 64
#endif
#ifndef TK
#define TK 16
#endif
#define WPT (TS / 16)
#define LOADS (TS * TK / 256)
#define INF 3.4e38f

/* C[r, lc] = tone-fitted cost of target r vs candidate n0+lc.
   A: targets [T,D], B: candidates [N,D]; tt/tsum: target norm^2 / pixel sum,
   cc/csum: candidate norm^2 / pixel sum, cbias: per-candidate penalty. */
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void cost_gemm(__global const float* A,  __global const float* B,
               __global const float* tt, __global const float* tsum,
               __global const float* cc, __global const float* csum,
               __global const float* cbias, __global float* C,
               const int T, const int N, const int D, const int n0, const int Nc,
               const float P, const float amin, const float amax, const float bmax,
               const float lam, const float lamb, const float invD)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int lid = ty * 16 + tx;
    const int row0 = get_group_id(1) * TS;
    const int col0 = get_group_id(0) * TS;
    __local float As[TK][TS + 1];
    __local float Bs[TK][TS + 1];
    float acc[WPT][WPT];
    for (int i = 0; i < WPT; ++i) for (int j = 0; j < WPT; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < D; k0 += TK) {
        for (int l = 0; l < LOADS; ++l) {
            int idx = lid + l * 256;
            int r = idx / TK, k = idx % TK;
            int gr = row0 + r;
            As[k][r] = (gr < T) ? A[(size_t)gr * D + k0 + k] : 0.0f;
            int lc = col0 + r, gc = n0 + lc;
            Bs[k][r] = (lc < Nc && gc < N) ? B[(size_t)gc * D + k0 + k] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < TK; ++k) {
            float a[WPT], b[WPT];
            for (int i = 0; i < WPT; ++i) { a[i] = As[k][ty + i * 16]; b[i] = Bs[k][tx + i * 16]; }
            for (int i = 0; i < WPT; ++i)
                for (int j = 0; j < WPT; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < WPT; ++i) {
        int r = row0 + ty + i * 16;
        if (r >= T) continue;
        float t2 = tt[r], st = tsum[r];
        for (int j = 0; j < WPT; ++j) {
            int lc = col0 + tx + j * 16, gc = n0 + lc;
            if (lc >= Nc) continue;
            float cost = INF;
            if (gc < N) {
                float c2 = fmax(cc[gc], 1e-6f), ct = acc[i][j], sc = csum[gc];
                /* tone model y = a*x + b (b on pixels only, not on gradients) */
                float det = c2 * P - sc * sc;
                float a = det > 1e-6f ? (ct * P - sc * st) / det : ct / c2;
                float b = (st - a * sc) / P;
                if (b < 0.0f) { b = 0.0f; a = ct / c2; }
                else if (b > bmax) { b = bmax; a = (ct - b * sc) / c2; }
                if (a < amin || a > amax) {
                    a = clamp(a, amin, amax);
                    b = clamp((st - a * sc) / P, 0.0f, bmax);
                }
                float la = log(a);
                cost = (a * a * c2 - 2.0f * a * ct + t2 + 2.0f * a * b * sc
                        + b * b * P - 2.0f * b * st) * invD
                       + lam * la * la + lamb * b * b + cbias[gc] * (st / P);
            }
            C[(size_t)r * Nc + lc] = cost;
        }
    }
}

/* Segmented top-K. Candidate index = window*8 + orientation; since S is a
   multiple of 8, a segment sees only one orientation of any window. */
__kernel void topk_seg(__global const float* C, const int Nc, const int S, const int n0,
                       __global float* ps, __global int* pi)
{
    const int s = get_global_id(0), r = get_global_id(1);
    if (s >= S) return;
    float bs[KK]; int bi[KK];
    for (int t = 0; t < KK; ++t) { bs[t] = INF; bi[t] = -1; }
    __global const float* row = C + (size_t)r * Nc;
    for (int c = s; c < Nc; c += S) {
        float v = row[c];
        if (v >= bs[KK - 1]) continue;
        int p = KK - 1;
        while (p > 0 && bs[p - 1] > v) { bs[p] = bs[p - 1]; bi[p] = bi[p - 1]; --p; }
        bs[p] = v; bi[p] = n0 + c;
    }
    size_t o = ((size_t)r * S + s) * KK;
    for (int t = 0; t < KK; ++t) { ps[o + t] = bs[t]; pi[o + t] = bi[t]; }
}

/* Merge segment results into the running top-K, keeping only the best entry
   per window (idx >> 3). */
__kernel void topk_merge(__global const float* ps, __global const int* pi, const int S,
                         __global float* best_s, __global int* best_i, const int R)
{
    const int r = get_global_id(0);
    if (r >= R) return;
    float bs[KK]; int bi[KK];
    for (int t = 0; t < KK; ++t) { bs[t] = best_s[(size_t)r * KK + t]; bi[t] = best_i[(size_t)r * KK + t]; }
    size_t base = (size_t)r * S * KK;
    for (int e = 0; e < S * KK; ++e) {
        float v = ps[base + e];
        int id = pi[base + e];
        if (id < 0 || v >= bs[KK - 1]) continue;
        int w = id >> 3, dup = -1;
        for (int t = 0; t < KK; ++t) if (bi[t] >= 0 && (bi[t] >> 3) == w) { dup = t; break; }
        if (dup >= 0) {
            if (bs[dup] <= v) continue;
            for (int t = dup; t < KK - 1; ++t) { bs[t] = bs[t + 1]; bi[t] = bi[t + 1]; }
            bs[KK - 1] = INF; bi[KK - 1] = -1;
        }
        int p = KK - 1;
        while (p > 0 && bs[p - 1] > v) { bs[p] = bs[p - 1]; bi[p] = bi[p - 1]; --p; }
        bs[p] = v; bi[p] = id;
    }
    for (int t = 0; t < KK; ++t) { best_s[(size_t)r * KK + t] = bs[t]; best_i[(size_t)r * KK + t] = bi[t]; }
}
"""


def _chk(err: int, what: str) -> None:
    if err != 0:
        raise RuntimeError(f"OpenCL {what}: error {err}")


class GainTopK:
    """Brute-force top-K matcher; candidates stay resident in VRAM.

    ``cands`` is ``[N, D]`` float32 with ``N = windows * 8`` (index
    ``window*8 + orientation``) and the first ``P`` columns being pixels.
    Targets are uploaded in batches of ``batch`` rows; candidates are scored
    in chunks of ``chunk`` columns so the cost matrix fits in memory.
    """

    def __init__(self, cands: np.ndarray, P: int, tone: Tone, bias: np.ndarray | None = None,
                 k: int = 16, chunk: int = 65536, batch: int = 1024, segments: int = 256,
                 cc: np.ndarray | None = None, tile: int = 64):
        """``cc``: optional precomputed squared norms of the candidates. Needed
        with folded gradients (``mosaic.grad_fold_matrix``), where the uploaded
        vectors contain only pixels but the norm must include the gradients.
        ``tile``: SGEMM tile size (64, or 32 for small GPUs)."""
        assert cands.ndim == 2 and cands.shape[1] % 16 == 0
        assert segments % 8 == 0 and chunk % 128 == 0
        self.N, self.D = cands.shape
        self.k, self.chunk, self.batch, self.S = k, chunk, batch, segments
        self.P, self.tone = P, tone
        self._setup()
        self.ts, tk = tile, (16 if tile == 64 else 8)
        self._prog = self._build(KERNELS, f"-DKK={k} -DTS={tile} -DTK={tk} "
                                 "-cl-mad-enable -cl-fast-relaxed-math")
        self.k_gemm = self._kernel("cost_gemm")
        self.k_seg = self._kernel("topk_seg")
        self.k_merge = self._kernel("topk_merge")
        c = np.ascontiguousarray(cands, np.float32)
        self.b_B = self._buf(c.nbytes, _RO, c)
        cc = np.ascontiguousarray((c * c).sum(1) if cc is None else cc, np.float32)
        self.b_cc = self._buf(cc.nbytes, _RO, cc)
        cs = np.ascontiguousarray(c[:, :P].sum(1), np.float32)
        self.b_cs = self._buf(cs.nbytes, _RO, cs)
        bias = np.zeros(self.N, np.float32) if bias is None else np.ascontiguousarray(bias, np.float32)
        self.b_bias = self._buf(bias.nbytes, _RO, bias)
        self.b_A = self._buf(batch * self.D * 4, _RO)
        self.b_tt = self._buf(batch * 4, _RO)
        self.b_ts = self._buf(batch * 4, _RO)
        self.b_C = self._buf(batch * chunk * 4, _RW)
        self.b_ps = self._buf(batch * segments * k * 4, _RW)
        self.b_pi = self._buf(batch * segments * k * 4, _RW)
        self.b_bs = self._buf(batch * k * 4, _RW)
        self.b_bi = self._buf(batch * k * 4, _RW)

    # -- OpenCL plumbing -----------------------------------------------------
    def _setup(self) -> None:
        cl = _cl()
        n = c_uint()
        err = cl.clGetPlatformIDs(0, None, byref(n))
        if err != 0 or n.value == 0:
            raise RuntimeError(_NO_GPU_HELP.format(why=f"no OpenCL platform, error {err}"))
        plats = (c_void_p * n.value)()
        _chk(cl.clGetPlatformIDs(n.value, plats, None), "platforms")
        for p in plats:
            nd = c_uint()
            if cl.clGetDeviceIDs(p, _GPU, 0, None, byref(nd)) == 0 and nd.value:
                devs = (c_void_p * nd.value)()
                cl.clGetDeviceIDs(p, _GPU, nd.value, devs, None)
                self.dev = c_void_p(devs[0])
                break
        else:
            raise RuntimeError(_NO_GPU_HELP.format(
                why=f"{n.value} OpenCL platform(s), but none exposes a GPU device"))
        buf = ctypes.create_string_buffer(256)
        cl.clGetDeviceInfo(self.dev, 0x102B, 256, buf, None)  # CL_DEVICE_NAME
        self.device_name = buf.value.decode(errors="replace")
        err_ = c_int()
        self._devs = (c_void_p * 1)(self.dev)
        self.ctx = cl.clCreateContext(None, 1, self._devs, None, None, byref(err_))
        _chk(err_.value, "context")
        self.q = cl.clCreateCommandQueue(self.ctx, self.dev, 0, byref(err_))
        _chk(err_.value, "queue")

    def _build(self, src: str, opts: str) -> c_void_p:
        cl = _cl()
        err = c_int()
        s = c_char_p(src.encode())
        ln = c_size_t(len(src))
        prog = cl.clCreateProgramWithSource(self.ctx, 1, byref(s), byref(ln), byref(err))
        _chk(err.value, "program")
        if cl.clBuildProgram(prog, 1, self._devs, opts.encode(), None, None) != 0:
            sz = c_size_t()
            cl.clGetProgramBuildInfo(prog, self.dev, 0x1183, 0, None, byref(sz))  # BUILD_LOG
            log = ctypes.create_string_buffer(sz.value)
            cl.clGetProgramBuildInfo(prog, self.dev, 0x1183, sz.value, log, None)
            raise RuntimeError("OpenCL kernel build failed:\n" + log.value.decode(errors="replace"))
        return prog

    def _kernel(self, name: str) -> c_void_p:
        err = c_int()
        k = _cl().clCreateKernel(self._prog, name.encode(), byref(err))
        _chk(err.value, name)
        return k

    def _buf(self, nbytes: int, flags: int, host: np.ndarray | None = None) -> c_void_p:
        err = c_int()
        ptr = host.ctypes.data_as(c_void_p) if host is not None else None
        b = _cl().clCreateBuffer(self.ctx, flags | (_COPY if host is not None else 0),
                                 nbytes, ptr, byref(err))
        _chk(err.value, f"buffer {nbytes / 1e6:.0f} MB")
        return c_void_p(b)

    @staticmethod
    def _args(kern, *vals) -> None:
        cl = _cl()
        for i, v in enumerate(vals):
            if isinstance(v, c_void_p):
                _chk(cl.clSetKernelArg(kern, i, 8, byref(v)), f"arg{i}")
            elif isinstance(v, float):
                x = c_float(v)
                _chk(cl.clSetKernelArg(kern, i, 4, byref(x)), f"arg{i}")
            else:
                x = c_int(int(v))
                _chk(cl.clSetKernelArg(kern, i, 4, byref(x)), f"arg{i}")

    def _run(self, kern, gsz: tuple[int, ...], lsz: tuple[int, ...] | None = None) -> None:
        g = (c_size_t * len(gsz))(*gsz)
        l = (c_size_t * len(lsz))(*lsz) if lsz else None
        _chk(_cl().clEnqueueNDRangeKernel(self.q, kern, len(gsz), None, g, l, 0, None, None),
             "enqueue")

    def _write(self, buf: c_void_p, arr: np.ndarray) -> None:
        _chk(_cl().clEnqueueWriteBuffer(self.q, buf, 1, 0, arr.nbytes,
                                        arr.ctypes.data_as(c_void_p), 0, None, None), "write")

    def _read(self, buf: c_void_p, arr: np.ndarray) -> None:
        _chk(_cl().clEnqueueReadBuffer(self.q, buf, 1, 0, arr.nbytes,
                                       arr.ctypes.data_as(c_void_p), 0, None, None), "read")

    # -- query ---------------------------------------------------------------
    def query(self, targets: np.ndarray, tt: np.ndarray | None = None,
              ts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``targets [T, D]`` -> ``(cost [T, K], index [T, K])``, ascending.

        ``tt``/``ts``: optional target squared norms / pixel sums. Pass them
        when the targets were folded (``t_pix @ M``), because then they can no
        longer be derived from the uploaded vectors. Unused slots (fewer than
        K windows) have index -1."""
        T = targets.shape[0]
        out_s = np.empty((T, self.k), np.float32)
        out_i = np.empty((T, self.k), np.int32)
        for b0 in range(0, T, self.batch):
            a = np.ascontiguousarray(targets[b0:b0 + self.batch], np.float32)
            R = a.shape[0]
            self._write(self.b_A, a)
            sl = slice(b0, b0 + R)
            self._write(self.b_tt, np.ascontiguousarray(
                (a * a).sum(1) if tt is None else tt[sl], np.float32))
            self._write(self.b_ts, np.ascontiguousarray(
                a[:, :self.P].sum(1) if ts is None else ts[sl], np.float32))
            self._write(self.b_bs, np.full((R, self.k), _INF, np.float32))
            self._write(self.b_bi, np.full((R, self.k), -1, np.int32))
            for n0 in range(0, self.N, self.chunk):
                nc = min(self.chunk, self.N - n0)
                tl = self.ts
                nc_pad = (nc + tl - 1) // tl * tl
                tn = self.tone
                self._args(self.k_gemm, self.b_A, self.b_B, self.b_tt, self.b_ts, self.b_cc,
                           self.b_cs, self.b_bias, self.b_C, R, self.N, self.D, n0, nc_pad,
                           float(self.P), float(tn.amin), float(tn.amax), float(tn.bmax),
                           float(tn.lam), float(tn.lamb), float(1.0 / self.D))
                self._run(self.k_gemm, (nc_pad // tl * 16, (R + tl - 1) // tl * 16), (16, 16))
                self._args(self.k_seg, self.b_C, nc_pad, self.S, n0, self.b_ps, self.b_pi)
                self._run(self.k_seg, (self.S, R), (64, 1))
                self._args(self.k_merge, self.b_ps, self.b_pi, self.S, self.b_bs, self.b_bi, R)
                self._run(self.k_merge, ((R + 63) // 64 * 64,), (64,))
            s = np.empty((R, self.k), np.float32)
            i = np.empty((R, self.k), np.int32)
            self._read(self.b_bs, s)
            self._read(self.b_bi, i)
            out_s[b0:b0 + R], out_i[b0:b0 + R] = s, i
        return out_s, out_i


class Tone:
    """Parameters of the tone model ``y = a*x + b``.

    ``a`` in ``[amin, amax]`` with penalty ``lam * ln(a)^2``;
    ``b`` in ``[0, bmax]`` with penalty ``lamb * b^2`` (b only lifts towards
    white, so a dark tile can stand in for grey but never get darker).
    """

    def __init__(self, amin: float = 0.35, amax: float = 1.4, bmax: float = 0.6,
                 lam: float = 0.02, lamb: float = 0.03):
        self.amin, self.amax, self.bmax, self.lam, self.lamb = amin, amax, bmax, lam, lamb

    def solve(self, c2, ct, sc, st, tt, P: int, D: int, bias=0.0
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised copy of the kernel epilogue -> ``(cost, a, b)``.

        Inputs (broadcastable): ``c2 = c.c``, ``ct = c.t``, ``sc = sum(c_pix)``,
        ``st = sum(t_pix)``, ``tt = t.t``; ``P`` pixels, ``D`` total length.
        Unconstrained least squares::

            a = (P*ct - sc*st) / (P*c2 - sc^2),   b = (st - a*sc) / P

        then: b < 0 -> b = 0, a = ct/c2;  b > bmax -> b = bmax, a = (ct - b*sc)/c2;
        finally a is clamped to [amin, amax] and b refitted and clamped."""
        c2 = np.maximum(np.asarray(c2, np.float64), 1e-6)
        ct, sc, st, tt = (np.asarray(x, np.float64) for x in (ct, sc, st, tt))
        with np.errstate(divide="ignore", invalid="ignore"):
            det = c2 * P - sc * sc
            a = np.where(det > 1e-6, (ct * P - sc * st) / np.where(det > 1e-6, det, 1), ct / c2)
            b = (st - a * sc) / P
            neg, big = b < 0, b > self.bmax
            a = np.where(neg, ct / c2, np.where(big, (ct - self.bmax * sc) / c2, a))
            b = np.clip(b, 0, self.bmax)
            out = (a < self.amin) | (a > self.amax)
            a = np.clip(a, self.amin, self.amax)
            b = np.where(out, np.clip((st - a * sc) / P, 0, self.bmax), b)
        cost = ((a * a * c2 - 2 * a * ct + tt + 2 * a * b * sc + b * b * P - 2 * b * st) / D
                + self.lam * np.log(a) ** 2 + self.lamb * b * b + bias * (st / P))
        return cost.astype(np.float32), a.astype(np.float32), b.astype(np.float32)


def cpu_reference(cands: np.ndarray, targets: np.ndarray, k: int, P: int, tone: Tone,
                  bias: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Same costs and per-window de-duplication as :class:`GainTopK`, in NumPy
    (for tests and small problems)."""
    D = cands.shape[1]
    cost, _, _ = tone.solve((cands * cands).sum(1)[None], targets @ cands.T,
                            cands[:, :P].sum(1)[None], targets[:, :P].sum(1)[:, None],
                            (targets * targets).sum(1)[:, None], P, D,
                            0.0 if bias is None else bias[None])
    W = cands.shape[0] // 8
    per_w = cost.reshape(len(targets), W, 8)
    o = per_w.argmin(2)
    wc = np.take_along_axis(per_w, o[..., None], 2)[..., 0]
    order = np.argsort(wc, 1)[:, :k]
    return (np.take_along_axis(wc, order, 1),
            (order * 8 + np.take_along_axis(o, order, 1)).astype(np.int32))


def self_test(n_windows: int = 3000, n_targets: int = 300, F: int = 16, k: int = 16,
              seed: int = 0) -> bool:
    """Compare the GPU top-K against :func:`cpu_reference` on random data."""
    rng = np.random.default_rng(seed)
    P = F * F
    base = rng.random((n_windows, P), dtype=np.float32)
    cands = np.repeat(base, 8, 0) * rng.uniform(0.6, 1.0, (n_windows * 8, 1)).astype(np.float32)
    targets = (cands[rng.integers(0, len(cands), n_targets)]
               + 0.05 * rng.standard_normal((n_targets, P)).astype(np.float32))
    bias = rng.uniform(0, 0.01, len(cands)).astype(np.float32)
    tone = Tone(0.85, 1.2, 0.02, 0.3, 1.0)
    gpu = GainTopK(cands, P, tone, bias, k=k, chunk=8192, batch=128)
    gs, gi = gpu.query(targets)
    cs, ci = cpu_reference(cands, targets, k, P, tone, bias)
    top1 = float((gi[:, 0] == ci[:, 0]).mean())
    overlap = float(np.mean([len(set(gi[r] >> 3) & set(ci[r] >> 3)) / k for r in range(n_targets)]))
    err = float(np.abs(gs - cs).max() / max(1e-9, float(np.abs(cs).max())))
    ok = top1 > 0.98 and overlap > 0.98 and err < 1e-3
    print(f"OpenCL self-test on {gpu.device_name}: {n_targets} targets x {len(cands)} candidates, "
          f"top-1 agreement {top1:.1%}, top-{k} window overlap {overlap:.1%}, "
          f"max rel. cost error {err:.1e} -> {'OK' if ok else 'FAILED'}")
    return ok


def main(argv: list[str] | None = None) -> None:
    """``python -m badapple_earth.opencl``: run :func:`self_test`."""
    import argparse

    p = argparse.ArgumentParser(description="OpenCL GPU vs NumPy self-test")
    p.add_argument("--windows", type=int, default=3000)
    p.add_argument("--targets", type=int, default=300)
    a = p.parse_args(argv)
    raise SystemExit(0 if self_test(a.windows, a.targets) else 1)


if __name__ == "__main__":
    main()
