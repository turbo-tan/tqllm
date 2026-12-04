"""TQT codec for the quantiser (tqv12_quant.py --format tqt): the c2 trellis code, packing, an independent decoder, and
BlockLDLQ (GPTQ with one 128-column block per step) with a Viterbi encoder. The format is in docs/reference/formats.md
("TQT"); the engine side is src/formats/weight/tqt.cpp / tqt.cu.

Per 128 weights of a row (TQ4's rotated basis): FP16 scale + 64 stream bytes B_0..B_63. Weight pair p reads the 18-bit
window w = (B_p | B_{p+1} << 8 | B_{p+2} << 16) & 0x3FFFF (indices mod 64) and decodes it with code c2 (CODE_TAG) into
two FP16 values (weights 2p, 2p+1); the weight is scale * value. The encoder finds the stream with a tail-biting Viterbi
search (tqt_viterbi.cu, built with nvcc on first use) of the targets w / scale; the scale per row and block is chosen
from a few candidates by the block's H-weighted error. The 128 columns of a block are quantised together (one trellis),
the block's exact error is fed forward to the later columns (GPTQ / LDLQ).

numpy for the codec; the encoder needs PyTorch with CUDA and nvcc."""
import ctypes
import hashlib
import math
import os
import subprocess
from pathlib import Path

import numpy as np

import tqv12  # rotation helpers (same basis as TQ4 / TQV-12)

GGUF_TYPE = 306
CODE_KEY = "tqllm.tqt.code"
CODE_TAG = "tqt-c2-v1"
BLOCK = 128
BLOCK_BYTES = 66
STREAM_BYTES = 64
L = 18  # window bits of tqt-c2-v1
HA, HB = 0x9E3779B1, 0x7F4A7C15
C1, D1, C2, D2 = 0x2C1B3C6D, 0x9E3779B9, 0x297A2D39, 0x7F4A7C15
GAMMAS = (0.935, 1.01, 1.1, 1.19, 1.28)  # scale candidates x block RMS / code RMS (all five: best accuracy)
PASS1 = (16, 12)  # tail-biting first pass: steps before / after the wrap point


def gammas(n):
    """the n (1..5) central scale candidates"""
    order = (2, 1, 3, 0, 4)  # 1.1 first, then outwards
    return tuple(sorted(GAMMAS[i] for i in order[:max(1, min(5, n))]))

rot_last, rot_last_np, rot_matrix_np, rotate_h, rel_err = (tqv12.rot_last, tqv12.rot_last_np, tqv12.rot_matrix_np,
                                                          tqv12.rotate_h, tqv12.rel_err)


# ---------------- the code ----------------
def code_values(w):
    """windows (uint, < 2^L) -> float32 [..., 2] FP16-exact values of code c2"""
    m32 = np.uint64(0xFFFFFFFF)
    w = np.asarray(w).astype(np.uint64)
    x = ((w * np.uint64(HA) + np.uint64(HB)) << np.uint64(32 - L)) & m32
    y = ((x << np.uint64(16)) | (x >> np.uint64(16))) & m32
    z = (y * np.uint64(C1) + np.uint64(D1)) & m32
    z2 = (z * np.uint64(C2) + np.uint64(D2)) & m32
    h1 = ((z & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)).astype(np.uint32)
    h2 = ((z2 & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)).astype(np.uint32)
    a = h1.view(np.uint16).reshape(*h1.shape, 2).view(np.float16).astype(np.float32)  # [lo, hi] little-endian
    b = h2.view(np.uint16).reshape(*h2.shape, 2).view(np.float16).astype(np.float32)
    return (a + b).astype(np.float16).astype(np.float32)  # FP16 add: exact in FP32, one rounding (HADD2)


_TABLE = None


def table():
    """float32 [2^L, 2]: the value pair of every window"""
    global _TABLE
    if _TABLE is None:
        _TABLE = code_values(np.arange(1 << L, dtype=np.uint32))
    return _TABLE


def code_rms():
    return float(np.sqrt((table().astype(np.float64) ** 2).mean()))


def windows(stream):
    """stream bytes uint8 [..., 64] -> windows [..., 64]"""
    b = stream.astype(np.uint32)
    return (b | np.roll(b, -1, -1) << 8 | np.roll(b, -2, -1) << 16) & ((1 << L) - 1)


# ---------------- packing / decoding (numpy) ----------------
def pack(scales, stream):
    """scales fp16 [N, nb], stream uint8 [N, nb, 64] -> uint8 [N, nb * 66]"""
    scales, stream = np.asarray(scales), np.asarray(stream, np.uint8)
    N, nb = scales.shape
    sb = scales.astype("<f2").view(np.uint8).reshape(N, nb, 2)
    return np.concatenate([sb, stream], axis=2).reshape(N, nb * BLOCK_BYTES)


def decode(raw, N, K):
    """TQT rows -> float32 [N, K] in the rotated basis: value * scale in FP32 (the matvec's product; tqt_dequant_h rounds
    it to FP16). Written from the format description, not from gptq()."""
    nb = K // BLOCK
    b = np.frombuffer(raw, np.uint8).reshape(N, nb, BLOCK_BYTES)
    s = b[:, :, :2].copy().view("<f2")[..., 0].astype(np.float32)
    v = table()[windows(b[:, :, 2:])]  # [N, nb, 64, 2]
    return (v * s[:, :, None, None]).reshape(N, K)


# ---------------- encoder (CUDA) ----------------
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        src = Path(__file__).with_name("tqt_viterbi.cu")
        tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tqllm"
        so = cache / f"tqt_viterbi_{tag}_L{L}.so"
        if not so.exists():
            cache.mkdir(parents=True, exist_ok=True)
            nvcc = os.environ.get("NVCC", "nvcc")
            arch = os.environ.get("TQT_ARCH", "native")
            tmp = so.with_suffix(".tmp.so")
            subprocess.run([nvcc, "-O3", f"-arch={arch}", f"-DTQT_L={L}", "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(tmp)],
                           check=True)
            os.replace(tmp, so)
        _LIB = ctypes.CDLL(str(so))
        _LIB.tqt_viterbi.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _LIB.tqt_viterbi_stream.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    return _LIB


def viterbi_async(X, wt=None):
    """Stream-ordered Viterbi: X [n, 128] float32 CUDA tensor -> (stream uint8 [n, 64], cost float32 [n]), zero sync."""
    import torch  # noqa: PLC0415
    X = X.contiguous().float()
    n = X.shape[0]
    if wt is not None:
        wt = wt.float().expand(n, BLOCK).contiguous()
    out = torch.empty(n, 64, dtype=torch.uint8, device=X.device)
    cost = torch.empty(n, dtype=torch.float32, device=X.device)
    stream = torch.cuda.current_stream(X.device).cuda_stream
    with torch.cuda.device(X.device):
        r = _lib().tqt_viterbi_stream(ctypes.c_void_p(X.data_ptr()), n, ctypes.c_float(1.0), ctypes.c_void_p(out.data_ptr()),
                                      ctypes.c_void_p(cost.data_ptr()), *PASS1,
                                      ctypes.c_void_p(wt.data_ptr() if wt is not None else 0), ctypes.c_void_p(stream))
    if r != 0:
        raise RuntimeError(f"tqt_viterbi_stream: CUDA error {r}")
    return out, cost


def viterbi(X, wt=None):
    """X [n, 128] float32 CUDA tensor in code-value units -> stream bytes uint8 [n, 64] (CUDA tensor).
    wt: optional [128] or [n, 128] weights of the squared errors in the search metric."""
    out, cost = viterbi_async(X, wt)
    if not bool((cost > -1e38).all()):
        raise RuntimeError("tqt_viterbi: tail-biting path inconsistent")
    return out


_TT = {}


def _table_t(dev):
    import torch  # noqa: PLC0415
    if dev not in _TT:
        _TT[dev] = torch.from_numpy(table()).to(dev)
    return _TT[dev]


DAMP_FORMS = tqv12.DAMP_FORMS


def gptq(W, H, damp=0.01, gammas=GAMMAS, damp_form="mean", order=False, refit=False, codec=None):
    """BlockLDLQ in the rotated basis with one trellis per 128-weight block of a row.
    W [N, K] float32 (rotated weights), H [K, K] float32 (rotated, undamped) on one CUDA device.
    Options (the format is the same for all):
      gammas     scale candidates (x block RMS / code RMS); with several, each (row, block) keeps the one with the lowest
                 error under GPTQ's block metric (one Viterbi pass per candidate)
      damp_form  unit of `damp`: "mean" (GPTQ) or "median" of diag(H) (median, 0.1 mix / out, 0.3 gu / down
                 generalised best to held-out inputs on Qwen3.8-27B)
      order      process the 128-blocks in descending tr(H_bb) (block act-order)
      refit      closed-form FP16 scale refit per (row, block) under GPTQ's block metric (U_bb^T U_bb)^-1
      codec      the code (default: this module's c2); another module with viterbi, windows_t, _table_t, code_rms, STREAM_BYTES
                 (tools/convert/inkling2/tqt2.py)
    Returns scales fp16 [N, K/128], stream uint8 [N, K/128, 64], Q float32 [N, K] (decoded weights, FP32 products)."""
    import sys  # noqa: PLC0415
    import torch  # noqa: PLC0415
    codec = codec or sys.modules[__name__]
    N, K = W.shape
    assert K % BLOCK == 0
    nb = K // BLOCK
    dev = W.device
    tab = codec._table_t(dev)  # noqa: SLF001
    crms = codec.code_rms()
    W = W.clone()
    H, dead = tqv12._damped(H, damp, damp_form)  # noqa: SLF001 (same dampening as the TQV-12 encoder)
    W[:, dead] = 0
    if order:
        bo = torch.diag(H).reshape(nb, BLOCK).sum(1).argsort(descending=True)
        perm = (bo[:, None] * BLOCK + torch.arange(BLOCK, device=dev)).reshape(-1)
        W = W[:, perm].contiguous()
        H = H[perm][:, perm].contiguous()
    U = tqv12._chol_u(H)  # noqa: SLF001
    del H
    scales = torch.empty(N, nb, dtype=torch.float16, device=dev)
    stream = torch.empty(N, nb, codec.STREAM_BYTES, dtype=torch.uint8, device=dev)
    Q = torch.empty_like(W)
    for i1 in range(0, K, BLOCK):
        i2 = i1 + BLOCK
        W0 = W[:, i1:i2]
        Ui = U[i1:i2, i1:i2]
        Mb = torch.cholesky_inverse(Ui, upper=True)  # GPTQ's effective metric of the block's error, (Ui^T Ui)^-1
        rms = W0.pow(2).mean(1).sqrt()
        best = None
        for g in gammas:
            sc = (rms * (g / crms)).half().float()
            sc = torch.where(sc > 0, sc, torch.full_like(sc, 2.0 ** -24))
            st = codec.viterbi(W0 / sc[:, None])
            v = tab[codec.windows_t(st)].reshape(N, BLOCK)
            if refit:
                vM = v @ Mb
                num, den = (vM * W0).sum(1), (vM * v).sum(1)
                s2 = (num / den.clamp_min(1e-30)).half().float()
                sc = torch.where((den > 1e-20) & (s2 > 0) & torch.isfinite(s2), s2, sc)
            q = v * sc[:, None]
            if len(gammas) == 1:
                bs, bst, bq = sc, st, q
                break
            d = W0 - q
            e = ((d @ Mb) * d).sum(1)
            if best is None:
                best, bs, bst, bq = e, sc, st, q
            else:
                k = e < best
                best = torch.where(k, e, best)
                bs = torch.where(k, sc, bs)
                bst = torch.where(k[:, None], st, bst)
                bq = torch.where(k[:, None], q, bq)
        scales[:, i1 // BLOCK] = bs.half()
        stream[:, i1 // BLOCK] = bst
        Q[:, i1:i2] = bq
        if i2 < K:
            E1 = torch.linalg.solve_triangular(Ui, W0 - bq, upper=True, left=False)
            W[:, i2:] -= E1 @ U[i1:i2, i2:]
    if order:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(K, device=dev)
        binv = torch.empty_like(bo)
        binv[bo] = torch.arange(nb, device=dev)
        Q, scales, stream = Q[:, inv].contiguous(), scales[:, binv].contiguous(), stream[:, binv].contiguous()
    return scales, stream, Q


def _damped_batched(H, damp, form="mean"):
    import torch  # noqa: PLC0415
    H = H.clone()
    K = H.shape[-1]
    idx = torch.arange(K, device=H.device)
    diag = torch.diagonal(H, dim1=1, dim2=2)
    dead = diag == 0
    H[:, idx, idx] = torch.where(dead, 1.0, diag)
    diag = torch.diagonal(H, dim1=1, dim2=2)
    m = diag.median(dim=1).values if form == "median" else diag.mean(dim=1)
    H[:, idx, idx] += damp * m[:, None]
    return H, dead


def _chol_u_batched(H):
    import torch  # noqa: PLC0415
    L, info = torch.linalg.cholesky_ex(H)
    if (info != 0).any():
        bad = info != 0
        L = L.clone()
        L[bad] = torch.linalg.cholesky(H[bad].double()).float()
    Hinv = torch.cholesky_inverse(L)
    del L
    U, info = torch.linalg.cholesky_ex(Hinv, upper=True)
    if (info != 0).any():
        bad = info != 0
        U = U.clone()
        U[bad] = torch.linalg.cholesky(Hinv[bad].double(), upper=True).float()
    return U


def _refit_scales_batched(v, W0_b, Mb, sc):
    import torch  # noqa: PLC0415
    vM = torch.bmm(v, Mb)
    num = (vM * W0_b).sum(-1)
    den = (vM * v).sum(-1)
    s2 = (num / den.clamp_min(1e-30)).half().float()
    return torch.where((den > 1e-20) & (s2 > 0) & torch.isfinite(s2), s2, sc)


def gptq_batched(W, H, damp=0.01, gammas=GAMMAS, damp_form="mean", order=False, refit=False, wt_metric=True,
                 iters=0, codec=None):
    """Batched BlockLDLQ over E experts: W [E, N, K] float32, H [E, K, K] float32 on one CUDA device.
    Returns scales fp16 [E, N, K/128], stream uint8 [E, N, K/128, STREAM_BYTES], Q float32 [E, N, K]."""
    import sys  # noqa: PLC0415
    import torch  # noqa: PLC0415
    assert W.ndim == 3 and H.ndim == 3
    codec = codec or sys.modules[__name__]
    E, N, K = W.shape
    assert K % BLOCK == 0
    nb = K // BLOCK
    G = len(gammas)
    dev = W.device
    tab = codec._table_t(dev)  # noqa: SLF001
    crms = codec.code_rms()
    v_async = getattr(codec, "viterbi_async", None)
    W = W.clone()
    H, dead = _damped_batched(H, damp, damp_form)
    W.masked_fill_(dead[:, None, :], 0)
    if order:
        bo = torch.diagonal(H, dim1=1, dim2=2).reshape(E, nb, BLOCK).sum(2).argsort(dim=1, descending=True)
        perm = (bo[:, :, None] * BLOCK + torch.arange(BLOCK, device=dev)).reshape(E, K)
        W = torch.gather(W, 2, perm[:, None, :].expand(E, N, K)).contiguous()
        H = torch.gather(H, 1, perm[:, :, None].expand(E, K, K))
        H = torch.gather(H, 2, perm[:, None, :].expand(E, K, K)).contiguous()
    U = _chol_u_batched(H)
    del H
    scales = torch.empty(E, N, nb, dtype=torch.float16, device=dev)
    stream = torch.empty(E, N, nb, codec.STREAM_BYTES, dtype=torch.uint8, device=dev)
    Q = torch.empty_like(W)
    g_t = torch.tensor(gammas, device=dev, dtype=torch.float32)
    costs = []
    for i1 in range(0, K, BLOCK):
        i2 = i1 + BLOCK
        W0 = W[:, :, i1:i2]
        Ui = U[:, i1:i2, i1:i2]
        Mb = torch.cholesky_inverse(Ui, upper=True)
        wt = None
        if wt_metric:
            wt = torch.diagonal(Mb, dim1=1, dim2=2)
            wt = (wt / wt.mean(dim=1, keepdim=True).clamp_min(1e-30)).clamp(0.1, 10.0)
        rms = W0.pow(2).mean(2).sqrt()
        sc_all = (rms[:, None, :] * (g_t[None, :, None] / crms)).half().float()
        sc_all = torch.where(sc_all > 0, sc_all, torch.full_like(sc_all, 2.0 ** -24))
        X_in = (W0[:, None, :, :] / sc_all[:, :, :, None]).reshape(E * G * N, BLOCK)
        wt_in = wt[:, None, None, :].expand(E, G, N, BLOCK).reshape(E * G * N, BLOCK) if wt is not None else None
        if v_async is not None:
            st_all, cost = v_async(X_in, wt=wt_in)
            costs.append(cost)
        else:
            st_all = codec.viterbi(X_in, wt=wt_in)
        v = tab[codec.windows_t(st_all)].reshape(E, G, N, BLOCK)
        if refit:
            W0_gn = W0[:, None, :, :].expand(E, G, N, BLOCK).reshape(E, G * N, BLOCK)
            sc_all = _refit_scales_batched(v.reshape(E, G * N, BLOCK), W0_gn, Mb, sc_all.reshape(E, G * N)).reshape(E, G, N)
        q = v * sc_all[:, :, :, None]
        if G == 1:
            bs = sc_all[:, 0]
            bst = st_all.reshape(E, N, codec.STREAM_BYTES)
            bq = q[:, 0]
            if iters > 0:
                d = W0 - bq
                best_err = (torch.bmm(d, Mb) * d).sum(-1)
        else:
            d = W0[:, None, :, :] - q
            e_all = (torch.bmm(d.reshape(E, G * N, BLOCK), Mb).reshape(E, G, N, BLOCK) * d).sum(-1)
            best_err, idx = e_all.min(dim=1)
            bs = torch.gather(sc_all, 1, idx[:, None, :]).squeeze(1)
            bst = torch.gather(st_all.reshape(E, G, N, codec.STREAM_BYTES), 1,
                               idx[:, None, :, None].expand(E, 1, N, codec.STREAM_BYTES)).squeeze(1)
            bq = torch.gather(q, 1, idx[:, None, :, None].expand(E, 1, N, BLOCK)).squeeze(1)
        for _ in range(iters):
            wt_1 = wt[:, None, :].expand(E, N, BLOCK).reshape(E * N, BLOCK) if wt is not None else None
            X2 = (W0 / bs[:, :, None]).reshape(E * N, BLOCK)
            if v_async is not None:
                st2, cost2 = v_async(X2, wt=wt_1)
                costs.append(cost2)
            else:
                st2 = codec.viterbi(X2, wt=wt_1)
            v2 = tab[codec.windows_t(st2)].reshape(E, N, BLOCK)
            sc2 = _refit_scales_batched(v2, W0, Mb, bs) if refit else bs
            q2 = v2 * sc2[:, :, None]
            d2 = W0 - q2
            e2 = (torch.bmm(d2, Mb) * d2).sum(-1)
            keep = e2 < best_err
            best_err = torch.where(keep, e2, best_err)
            bs = torch.where(keep, sc2, bs)
            bst = torch.where(keep[:, :, None], st2.reshape(E, N, codec.STREAM_BYTES), bst)
            bq = torch.where(keep[:, :, None], q2, bq)
        scales[:, :, i1 // BLOCK] = bs.half()
        stream[:, :, i1 // BLOCK] = bst
        Q[:, :, i1:i2] = bq
        if i2 < K:
            E1 = torch.linalg.solve_triangular(Ui, W0 - bq, upper=True, left=False)
            W[:, :, i2:] -= torch.bmm(E1, U[:, i1:i2, i2:])
    if order:
        inv = torch.empty_like(perm)
        inv.scatter_(1, perm, torch.arange(K, device=dev).expand(E, K))
        binv = torch.empty_like(bo)
        binv.scatter_(1, bo, torch.arange(nb, device=dev).expand(E, nb))
        Q = torch.gather(Q, 2, inv[:, None, :].expand(E, N, K)).contiguous()
        scales = torch.gather(scales, 2, binv[:, None, :].expand(E, N, nb)).contiguous()
        stream = torch.gather(stream, 2, binv[:, None, :, None].expand(E, N, nb, codec.STREAM_BYTES)).contiguous()
    if costs and not bool((torch.cat(costs) > -1e38).all()):
        raise RuntimeError("tqt_viterbi: tail-biting path inconsistent")
    return scales, stream, Q


def windows_t(st):
    """torch version of windows()"""
    import torch  # noqa: PLC0415
    b = st.long()
    return (b | torch.roll(b, -1, -1) << 8 | torch.roll(b, -2, -1) << 16) & ((1 << L) - 1)
