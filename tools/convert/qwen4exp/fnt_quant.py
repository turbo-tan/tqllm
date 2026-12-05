#!/usr/bin/env python3
"""FNT / TQT quantiser for qwen4exp routed experts: Qwen3.8-Flash-Next, Qwen4 MoE (docs/guides/fnt.md; formats:
docs/reference/formats.md "FNT", "TQT").

  alloc     print the per-layer FNT rate chosen from a template GGUF's expert types (the match-or-beat map)
  encode    one layer: BlockLDLQ + tail-biting Viterbi from the BF16 safetensors and a TQLLM_DEBUG=moe_dump capture
            (resumable per chunk of experts; writes OUT/L<layer>/e<a>-<b>.npz, then OUT/L<layer>/done)
  assemble  the template GGUF (ISTA-DASLab GSQ-RCO IQ3_XXS shard 1) with every encoded layer's ffn_{gate,up,down}_exps
            replaced by FNT tensors and tqllm.fnt.code = fnt-c2w16-v1; every other tensor and key copied byte for byte
  verify    decode every FNT tensor of an assembled file with this file's numpy decoder and compare with the encoder's
            streams (byte-identical) and the BF16 source (relative error per tensor)

Format summary: per group of SEG weights of a row (640: types 330-333; 512: types 334-337, k = 8: 342) an FP16 scale +
SEG / 128 tail-biting trellis streams of KB * 8 bytes (128 weights each; KB = 4..7 stream bits per weight pair, 8 with 512-groups); weight
pair p of a stream reads the 16-bit window at bit p * KB and decodes it with code c2; values in TQ4's 128-Hadamard basis.
--codec tqt writes the experts as TQT (type 306, 66 B per 128 weights, qwen35/tqt.py) instead.
Model sizes (hidden, expert FF, experts, top-k) come from the template GGUF's qwen4exp keys; without a template the
Flash-Next sizes below apply. The encoder needs PyTorch with CUDA and nvcc (the Viterbi kernel
fnt_viterbi.cu is compiled on first use into ~/.cache/tqllm)."""
import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HID, FF, NE, TOPK = 2560, 640, 512, 10  # Flash-Next; configure() sets them from a template
T, SEG, L16 = 128, 640, 16
FNT_GROUPS = (640, 512)
FNT8_G512 = 342  # k = 8 with 512-weight groups
FNT_BASE = {640: 330, 512: 334}  # FNT4..FNT7 type ids per group size (FNT-kX mixed: 338-341, 640 only)
CODE_TAG = "fnt-c2w16-v1"
HA, HB = 0x9E3779B1, 0x7F4A7C15
C1, D1, C2, D2 = 0x2C1B3C6D, 0x9E3779B9, 0x297A2D39, 0x7F4A7C15
S1 = [0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9]  # TQ4 rotation signs (tq4k::S1)
# template (ISTA GSQ-RCO IQ3_XXS) expert type -> FNT KB: smallest rate whose held-out output error is <= the template's
# (median <= 0.85x, max <= 1.3x over 16 experts; docs/guides/fnt.md)
GU_KB = {16: 4, 17: 4, 22: 4, 18: 6, 21: 6}  # IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
DN_KB = {302: 4, 42: 4, 20: 7}  # GSQ Q2_0 (tqLLM id / file id), IQ4_NL


# ---------------- code, packing, rotation (numpy, independent of the encoder) ----------------
def code_values(w, L=L16):
    """windows (< 2^L) -> float32 [..., 2]: code c2 with an L-bit window"""
    m32 = np.uint64(0xFFFFFFFF)
    w = np.asarray(w).astype(np.uint64)
    x = ((w * np.uint64(HA) + np.uint64(HB)) << np.uint64(32 - L)) & m32
    y = ((x << np.uint64(16)) | (x >> np.uint64(16))) & m32
    z = (y * np.uint64(C1) + np.uint64(D1)) & m32
    z2 = (z * np.uint64(C2) + np.uint64(D2)) & m32
    h1 = ((z & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)).astype(np.uint32)
    h2 = ((z2 & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)).astype(np.uint32)
    a = h1.view(np.uint16).reshape(*h1.shape, 2).view(np.float16).astype(np.float32)
    b = h2.view(np.uint16).reshape(*h2.shape, 2).view(np.float16).astype(np.float32)
    return (a + b).astype(np.float16).astype(np.float32)


_TAB = {}


def table(L=L16):
    if L not in _TAB:
        _TAB[L] = np.ascontiguousarray(code_values(np.arange(1 << L, dtype=np.uint32), L))
    return _TAB[L]


def code_rms(L=L16):
    return float(np.sqrt((table(L).astype(np.float64) ** 2).mean()))


def decode_stream(stream, KB, L=L16):
    """stream bytes uint8 [..., KB*8] -> unscaled values [..., 128]"""
    stream = np.asarray(stream, np.uint8)
    nbits = stream.shape[-1] * 8
    P = nbits // KB
    bits = np.unpackbits(stream, axis=-1, bitorder="little").astype(np.uint32)
    idx = (np.arange(P)[:, None] * KB + np.arange(L)[None, :]) % nbits
    w = (bits[..., idx] << np.arange(L, dtype=np.uint32)).sum(-1).astype(np.uint32)
    v = table(L)[w]
    return v.reshape(*v.shape[:-2], -1)


def sign_vec():
    return np.array([-1.0 if (S1[i // 32] >> (i % 32)) & 1 else 1.0 for i in range(128)], np.float32)


def unrot_np(y):
    """rotated rows [..., K] -> plain basis (x = D H y / sqrt(128) per 128)"""
    sh = y.shape
    v = y.reshape(*sh[:-1], sh[-1] // 128, 128).astype(np.float32)
    h = 1
    while h < 128:
        z = v.reshape(*v.shape[:-1], 128 // (2 * h), 2, h)
        v = np.stack((z[..., 0, :] + z[..., 1, :], z[..., 0, :] - z[..., 1, :]), axis=-2).reshape(*v.shape[:-1], 128)
        h *= 2
    return (v / math.sqrt(128) * sign_vec()).reshape(sh)


# ---------------- BF16 safetensors (memory-mapped, per expert) ----------------
class Safetensors:
    def __init__(self, d):
        self.d = Path(d)
        self.idx = json.load(open(self.d / "model.safetensors.index.json"))["weight_map"]
        self.hdr = {}

    def tensor(self, name):
        f = self.idx[name]
        if f not in self.hdr:
            with open(self.d / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.hdr[f] = (json.loads(fh.read(n)), 8 + n)
        h, base = self.hdr[f]
        m = h[name]
        if m["dtype"] != "BF16":
            raise ValueError(f"{name}: {m['dtype']}, expected BF16")
        return np.memmap(self.d / f, dtype=np.uint16, mode="r", offset=base + m["data_offsets"][0], shape=tuple(m["shape"]))

    def experts(self, layer):
        """fused expert banks [NE, 2 FF, HID] (gate rows first), [NE, HID, FF]; any prefix (Flash-Next / Qwen4 names)"""
        suf = f".layers.{layer}.mlp.experts.gate_up_proj"
        names = [n for n in self.idx if n.endswith(suf) and ".mtp." not in n and not n.startswith("mtp.")]
        if len(names) != 1:
            raise ValueError(f"layer {layer}: {len(names)} tensors named *{suf}")
        pre = names[0][:-len("gate_up_proj")]
        gu, dn = self.tensor(pre + "gate_up_proj"), self.tensor(pre + "down_proj")
        if gu.shape != (NE, 2 * FF, HID) or dn.shape != (NE, HID, FF):
            raise ValueError(f"layer {layer}: expert shapes {gu.shape} / {dn.shape}, expected {(NE, 2 * FF, HID)} / {(NE, HID, FF)}")
        return gu, dn


# ---------------- GGUF (minimal reader / writer for the template copy) ----------------
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_parse(path):
    f = open(path, "rb")

    def u32():
        return struct.unpack("<I", f.read(4))[0]

    def u64():
        return struct.unpack("<Q", f.read(8))[0]

    def skip(t):
        if t in _SIZES:
            b = f.read(_SIZES[t])
            return struct.unpack("<" + _FMT[t], b)[0]
        if t == 8:
            return f.read(u64()).decode("utf-8", "replace")
        if t == 9:
            it, n = u32(), u64()
            if n > 64:  # long arrays (vocabulary): skipped, not kept
                for _ in range(n):
                    skip(it)
                return None
            return [skip(it) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")
    if f.read(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF")
    ver = u32()
    nt, nkv = u64(), u64()
    kv0, align, kvs = f.tell(), 32, {}
    for _ in range(nkv):
        k = f.read(u64()).decode()
        kvs[k] = skip(u32())
        if k == "general.alignment":
            align = kvs[k]
    kv1 = f.tell()
    tensors = []
    for _ in range(nt):
        name = f.read(u64()).decode()
        ne = [u64() for _ in range(u32())]
        typ, off = u32(), u64()
        tensors.append(dict(name=name, ne=ne, type=typ, off=off))
    base = (f.tell() + align - 1) // align * align
    return dict(ver=ver, nkv=nkv, kv=(kv0, kv1), kvs=kvs, tensors=tensors, align=align, base=base, size=os.path.getsize(path))


def configure(template=None, group=None):
    """model sizes from a template GGUF's qwen4exp keys (default: Flash-Next) and the FNT group size"""
    global HID, FF, NE, TOPK, SEG
    if template is not None:
        kv = (template if isinstance(template, dict) else gguf_parse(template))["kvs"]
        a = kv.get("general.architecture", "qwen4exp")
        HID, FF = int(kv[f"{a}.embedding_length"]), int(kv[f"{a}.expert_feed_forward_length"])
        NE, TOPK = int(kv[f"{a}.expert_count"]), int(kv[f"{a}.expert_used_count"])
    if group is not None:
        if group not in FNT_GROUPS:
            raise ValueError(f"FNT group {group}: one of {FNT_GROUPS}")
        SEG = group
    for k in (HID, FF):
        if k % T:
            raise ValueError(f"row length {k} is not a multiple of {T}")
    return HID, FF, NE, TOPK, SEG


def fnt_type(KB, mix=False, seg=None):
    seg = seg or SEG
    if mix and seg != 640:
        raise ValueError("FNT-kX (5-block mix) exists only for 640-weight groups")
    if KB == 8:  # 4 bits per weight: only with 512-weight groups (type 342; contributed by Scoobylolo, PR #135)
        if seg != 512:
            raise ValueError("FNT8 (k = 8) exists only for 512-weight groups")
        return FNT8_G512
    if not 4 <= KB <= 7:
        raise ValueError(f"FNT k = {KB}: 4..7 (8 with 512-weight groups)")
    return FNT_BASE[seg] + (KB - 4) + (8 if mix else 0)


def fnt_kind(typ):
    """GGUF type -> (KB, mix, group) for FNT types, else None"""
    if 330 <= typ <= 333 or 338 <= typ <= 341:
        return (typ - 330) % 4 + 4, typ >= 338, 640
    if 334 <= typ <= 337:
        return typ - 334 + 4, False, 512
    if typ == FNT8_G512:
        return 8, False, 512
    return None


def fnt_row_bytes(K, KB, seg=None):
    seg = seg or SEG
    return K // seg * (2 + seg // T * 8 * KB)


def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def template_types(g):
    t = {}
    for x in g["tensors"]:
        p = x["name"].split(".")
        if len(p) == 4 and p[0] == "blk" and p[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            t[(int(p[1]), p[2].split("_")[1])] = x["type"]
    return t


def layer_kb(types, layer):
    return GU_KB[types[(layer, "gate")]], DN_KB[types[(layer, "down")]]


# ---------------- encoder (PyTorch + CUDA) ----------------
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        src = Path(__file__).with_name("fnt_viterbi.cu")
        tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tqllm"
        so = cache / f"fnt_viterbi_{tag}.so"
        if not so.exists():
            cache.mkdir(parents=True, exist_ok=True)
            tmp = so.with_suffix(".tmp.so")
            subprocess.run([os.environ.get("NVCC", "nvcc"), "-O3", f"-arch={os.environ.get('TQT_ARCH', 'native')}", "-shared",
                            "-Xcompiler", "-fPIC", str(src), "-o", str(tmp)], check=True)
            os.replace(tmp, so)
        _LIB = ctypes.CDLL(str(so))
        _LIB.fnt_viterbi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    return _LIB


def viterbi(X, KB, ab=(16, 12)):
    """X float32 CUDA [n, 128] (code units) -> chunks uint8 CUDA [n, 64]; ab = tail-biting warm-up pairs (A, B)"""
    import torch
    X = X.contiguous().float()
    n = X.shape[0]
    out = torch.empty(n, T // 2, dtype=torch.uint8, device=X.device)
    cost = torch.empty(n, dtype=torch.float32, device=X.device)
    torch.cuda.synchronize()
    r = _lib().fnt_viterbi(X.data_ptr(), 0, n, L16, KB, T, out.data_ptr(), cost.data_ptr(), ab[0], ab[1])
    if r:
        raise RuntimeError(f"fnt_viterbi: CUDA error {r}")
    if not bool((cost > -1e38).all()):
        raise RuntimeError("fnt_viterbi: tail-biting path inconsistent")
    return out


def rot_t(x):
    import torch
    sv = torch.from_numpy(sign_vec()).to(x.device)
    sh = x.shape
    y = x.reshape(*sh[:-1], sh[-1] // 128, 128) * sv
    h = 1
    while h < 128:
        z = y.reshape(*y.shape[:-1], 128 // (2 * h), 2, h)
        y = torch.stack((z[..., 0, :] + z[..., 1, :], z[..., 0, :] - z[..., 1, :]), dim=-2).reshape(*y.shape[:-1], 128)
        h *= 2
    return (y * (1.0 / 128 ** 0.5)).reshape(sh)


def windows_t(lo, KB):
    import torch
    w = torch.zeros_like(lo, dtype=torch.int64)
    for i in range((L16 + KB - 1) // KB):
        w |= torch.roll(lo.long(), -i, -1) << (i * KB)
    return w & ((1 << L16) - 1)


def pack_t(ch, KB):
    import torch
    bits = ((ch.long()[..., :, None] >> torch.arange(KB, device=ch.device)) & 1).reshape(*ch.shape[:-1], 64 * KB)
    return (bits.reshape(*ch.shape[:-1], KB * 8, 8) << torch.arange(8, device=ch.device)).sum(-1).to(torch.uint8)


def chol_u_inv(H):
    import torch
    Lc, info = torch.linalg.cholesky_ex(H)
    if bool((info != 0).any()):
        Lc = torch.linalg.cholesky(H.double()).float()
    Hi = torch.cholesky_inverse(Lc)
    U, info = torch.linalg.cholesky_ex(Hi, upper=True)
    if bool((info != 0).any()):
        U = torch.linalg.cholesky(Hi.double(), upper=True).float()
    return U


def ldlq(W, H, KB, gamma, ab=(16, 12), s0=None):
    """batched BlockLDLQ: W [E, N, K] rotated, H [E, K, K] damped -> chunks [E, N, K/128, 64], scales [E, N, K/SEG],
    unscaled code values [E, N, K]; s0: start scales (instead of gamma x group RMS)"""
    import torch
    E, N, K = W.shape
    nb, G = K // T, K // SEG
    tab = torch.from_numpy(table()).to(W.device)
    W = W.clone()
    U = chol_u_inv(H)
    if s0 is None:
        s = (W.reshape(E, N, G, SEG).pow(2).mean(3).sqrt() * (gamma / code_rms())).half().float().clamp_min(2.0 ** -24)
    else:
        s = s0.clone()
    chunks = torch.empty(E, N, nb, T // 2, dtype=torch.uint8, device=W.device)
    V = torch.empty_like(W)
    for b in range(nb):
        i1, i2 = b * T, (b + 1) * T
        W0 = W[:, :, i1:i2]
        sb = s[:, :, i1 // SEG]
        lo = viterbi((W0 / sb[..., None]).reshape(E * N, T), KB, ab)
        chunks[:, :, b] = lo.view(E, N, T // 2)
        v = tab[windows_t(lo, KB)].reshape(E, N, T)
        V[:, :, i1:i2] = v
        if i2 < K:
            E1 = torch.linalg.solve_triangular(U[:, i1:i2, i1:i2], W0 - v * sb[..., None], upper=True, left=False)
            W[:, :, i2:] -= E1 @ U[:, i1:i2, i2:]
    return chunks, s, V


def refit(V, Wt, H):
    """closed-form group scales per row under the H metric (G x G solve)"""
    import torch
    E, N, K = V.shape
    G = K // SEG
    out = []
    for e in range(E):
        B = torch.zeros(N, G, K, device=V.device)
        for g in range(G):
            B[:, g, g * SEG:(g + 1) * SEG] = V[e, :, g * SEG:(g + 1) * SEG]
        C = B @ H[e]
        A = C @ B.transpose(1, 2)
        A = A + 1e-12 * torch.eye(G, device=V.device) * A.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
        out.append(torch.linalg.solve(A, (C @ Wt[e][:, :, None]))[..., 0])
    return torch.stack(out)


def out_err(Q, W, H):
    D = Q - W
    return ((D @ H) * D).sum((1, 2)) / ((W @ H) * W).sum((1, 2)).clamp_min(1e-30)


def load_dump(d, layer):
    """TQLLM_DEBUG=moe_dump files -> x FP16 [N, 2560] (memmap), ids [N, 10]; rows before start.json's offsets skipped"""
    st = json.load(open(f"{d}/start.json")) if os.path.exists(f"{d}/start.json") else {}
    x = np.memmap(f"{d}/L{layer}.x16", dtype=np.float16, mode="r", offset=st.get(f"L{layer}.x16", 0)).reshape(-1, HID)
    raw = open(f"{d}/L{layer}.rt", "rb").read()[st.get(f"L{layer}.rt", 0):]
    ids, i = [], 0
    while i < len(raw):
        n = struct.unpack_from("<i", raw, i)[0]
        ids.append(np.frombuffer(raw, np.int32, n * TOPK, i + 4).reshape(n, TOPK))
        i += 4 + 4 * n * (2 * TOPK + 1)
    ids = np.concatenate(ids)
    if len(ids) != len(x):
        raise ValueError(f"layer {layer}: {len(ids)} routed rows, {len(x)} input rows")
    return x, ids


def hartley5():
    a = 2 * np.pi * np.outer(np.arange(5), np.arange(5)) / 5
    return (np.cos(a) + np.sin(a)) / np.sqrt(5)


def basis_np(kind, K):
    """orthogonal input basis M (x' = M x, W' = W M^T): 'h128' = FNT v1 (128-block Hadamard with TQ4's signs);
    'g5' / 'x5' = FNT-kX (GGUF types 338-341): then the 5-point Hartley transform (FP32 constants, as the kernels) across
    the 5 blocks of each 640-group"""
    h = np.zeros((128, 128))
    h[:] = 1
    n = 1
    while n < 128:
        h[:2 * n, :2 * n] = np.block([[h[:n, :n], h[:n, :n]], [h[:n, :n], -h[:n, :n]]])
        n *= 2
    M = np.kron(np.eye(K // 128), h / math.sqrt(128) * sign_vec()[None, :])
    if kind in ("x5", "g5"):  # FNT-kX: the 5 blocks of each 640-group mixed (any K)
        M = np.kron(np.eye(K // 640), np.kron(hartley5().astype(np.float32).astype(np.float64), np.eye(128))) @ M
    elif kind != "h128":
        raise ValueError(kind)
    return M


def parse_rates(spec):
    """'gu=<48 digits>,dn=<48 digits>' (digit = KB per layer) -> {layer: (kb_gu, kb_dn)}"""
    d = dict(kv.split("=") for kv in spec.split(","))
    return {l: (int(d["gu"][l]), int(d["dn"][l])) for l in range(len(d["gu"]))}


def quant_mat(Wt, H, Hd, KB, gamma, ab, grid, iters):
    """encode Wt [E, N, K] (rotated target): BlockLDLQ under Hd (damped) per start gamma of `grid` (best per row under
    H), closed-form scale refit, then `iters` re-searches from the refit scales (kept per row when better)
    -> chunks [E, N, K/128, 64], scales [E, N, K/SEG], unscaled codes [E, N, K]"""
    import torch

    def run(g, s0):
        ch, s, V = ldlq(Wt, Hd, KB, g, ab, s0)
        s2 = refit(V, Wt, H).half().float()
        s = torch.where((s2 > 0) & torch.isfinite(s2), s2, s)
        D = V * s.repeat_interleave(SEG, -1) - Wt
        return ch, s, V, ((D @ H) * D).sum(-1)
    best = None
    for g in grid or [gamma]:
        r = run(g, None)
        if best is None:
            best = r
        else:
            m = r[3] < best[3]
            best = tuple(torch.where(m.reshape(*m.shape, *([1] * (x.dim() - 2))), x, y) for x, y in zip(r[:3], best[:3])) + \
                (torch.minimum(r[3], best[3]),)
    for _ in range(iters):
        r = run(None, best[1])
        m = r[3] < best[3]
        best = tuple(torch.where(m.reshape(*m.shape, *([1] * (x.dim() - 2))), x, y) for x, y in zip(r[:3], best[:3])) + \
            (torch.minimum(r[3], best[3]),)
    return best[:3]


def _tqt():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen35"))
    import tqt  # noqa: PLC0415
    return tqt


def cmd_encode(a):
    """v1 recipe by default; options: --rates (per-layer KB), --rot-gu g5 / --rot-dn x5 (FNT-kX bases), --ab 32,32 (tail-biting
    warm-up), --grid / --iters (start-scale search); --codec tqt: TQT experts (qwen35/tqt.py BlockLDLQ per expert)"""
    import torch
    dev = torch.device("cuda")
    t_start = time.time()
    tmpl = gguf_parse(a.template) if a.template else None
    configure(tmpl, a.group)
    st = Safetensors(a.bf16)
    l = a.layer
    use_tqt = a.codec == "tqt"
    if use_tqt:
        kgu = kdn = 0
        if a.rot_gu != "h128" or a.rot_dn != "h128":
            raise SystemExit("--codec tqt: TQT is in the h128 basis")
    elif a.rates:
        kgu, kdn = parse_rates(a.rates)[l]
    else:
        kgu, kdn = (a.kb_gu, a.kb_dn) if a.kb_gu else layer_kb(template_types(tmpl), l)
    if SEG != 640 and (a.rot_gu != "h128" or a.rot_dn != "h128"):
        raise SystemExit(f"FNT-kX bases need 640-weight groups (group {SEG})")
    for K in (HID, FF):
        if not use_tqt and K % SEG:
            raise SystemExit(f"row length {K} is not a multiple of the FNT group {SEG}: use --group 512 or --codec tqt")
    ab = tuple(int(v) for v in a.ab.split(","))
    grid = [float(v) for v in a.grid.split(",")] if a.grid else None
    Mg = torch.from_numpy(basis_np(a.rot_gu, HID).astype(np.float32)).to(dev)
    Md = torch.from_numpy(basis_np(a.rot_dn, FF).astype(np.float32)).to(dev)
    rg = (lambda x: rot_t(x)) if a.rot_gu == "h128" else (lambda x: x @ Mg.T)  # noqa: E731
    rd = (lambda x: rot_t(x)) if a.rot_dn == "h128" else (lambda x: x @ Md.T)  # noqa: E731
    od = Path(a.out) / f"L{l}"
    od.mkdir(parents=True, exist_ok=True)
    x, ids = load_dump(a.dump, l)
    N = len(x)
    flat = ids.reshape(-1)
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(NE + 1))
    keep = (np.arange(N) // 2048) % 4 != 0 if a.holdout else np.ones(N, bool)

    def tok_of(e):
        t = order[bounds[e]:bounds[e + 1]] // TOPK
        t = np.sort(t[keep[t]])
        return t[np.linspace(0, len(t) - 1, a.max_tokens).astype(np.int64)] if a.max_tokens and len(t) > a.max_tokens else t
    rng = np.random.default_rng(l)
    prior = np.sort(rng.choice(np.flatnonzero(keep), size=min(a.prior_tokens, int(keep.sum())), replace=False))
    Xp = rg(torch.from_numpy(np.asarray(x[prior], np.float32)).to(dev))
    Hp = Xp.T @ Xp / len(prior)
    gu, dn = st.experts(l)
    bf = lambda arr: torch.from_numpy(np.ascontiguousarray(arr).astype(np.int32) << 16).to(dev).view(torch.float32)  # noqa: E731
    silu = torch.nn.functional.silu
    meta = dict(L=L16, kb_gu=kgu, kb_dn=kdn, gamma=a.gamma, tau=a.tau, damp=a.damp, code=CODE_TAG,
                rot_gu=a.rot_gu, rot_dn=a.rot_dn, ab=list(ab), grid=grid, iters=a.iters, group=SEG, codec=a.codec,
                dims=[HID, FF, NE, TOPK])
    if use_tqt:
        tqt = _tqt()
        meta.update(code=tqt.CODE_TAG, tqt_scales=a.tqt_scales, damp_form=a.damp_form, refit=a.refit, order=a.order,
                    wt_metric=not a.no_tqt_wt)

        def quant(Wt, H, Hd):  # Hd unused: tqt.gptq_batched damps H itself
            sc, stm, Q = tqt.gptq_batched(Wt, H, damp=a.damp, gammas=tqt.gammas(a.tqt_scales),
                                          damp_form=a.damp_form, order=a.order, refit=a.refit,
                                          wt_metric=not a.no_tqt_wt, iters=a.iters)
            return stm, sc, Q
    for b0 in range(0, NE, a.batch):
        b1 = min(NE, b0 + a.batch) - 1
        fn = od / f"e{b0:03d}-{b1:03d}.npz"
        if fn.exists():
            continue
        if time.time() - t_start > a.time_limit:
            print(f"time limit: stop before experts {b0}-{b1}", flush=True)
            return 3
        t0 = time.time()
        es = list(range(b0, b1 + 1))
        Wg_p, Wd_p = bf(gu[b0:b1 + 1]), bf(dn[b0:b1 + 1])  # plain [E, 2 FF, HID], [E, HID, FF]
        toks = [tok_of(e) for e in es]
        ns = [len(t) for t in toks]
        Wgu, Wdn = rg(Wg_p), rd(Wd_p)
        Hs, Hr = [], []
        Xr = [rg(torch.from_numpy(np.asarray(x[t], np.float32)).to(dev)) if len(t) else torch.zeros(0, HID, device=dev)
              for t in toks]
        for X in Xr:
            G = X.T @ X
            Hr.append(G / max(1, len(X)))
            Hs.append((G + a.tau * Hp) / (len(X) + a.tau))
        Hr = torch.stack(Hr)
        H = torch.stack(Hs)
        if use_tqt:
            ch_gu, s_gu, Qgu = quant(Wgu, H, None)
        else:
            md = torch.diagonal(H, dim1=1, dim2=2).mean(1)
            ch_gu, s_gu, V_gu = quant_mat(Wgu, H, H + a.damp * md[:, None, None] * torch.eye(HID, device=dev), kgu, a.gamma, ab, grid, a.iters)
            Qgu = V_gu * s_gu.repeat_interleave(SEG, -1)
        del H
        e_gu = out_err(Qgu, Wgu, Hr)
        del Hr
        Hd, Hdr = [], []
        for k in range(len(es)):
            def act(Xq):
                return rd(silu(Xq @ Qgu[k, :FF].T) * (Xq @ Qgu[k, FF:].T))
            Ap = act(Xp)
            G = Ap.T @ Ap
            Aq = act(Xr[k])
            Hdr.append(Aq.T @ Aq / max(1, len(Aq)))
            Hd.append((Aq.T @ Aq + a.tau * G / len(prior)) / (len(Aq) + a.tau))
        Hd, Hdr = torch.stack(Hd), torch.stack(Hdr)
        if use_tqt:
            ch_dn, s_dn, Qdn = quant(Wdn, Hd, None)
            e_dn = out_err(Qdn, Wdn, Hdr)
            packed = dict(st_gu=ch_gu.cpu().numpy(), s_gu=s_gu.half().cpu().numpy(),
                          st_dn=ch_dn.cpu().numpy(), s_dn=s_dn.half().cpu().numpy())
            Hdd = None
        else:
            md = torch.diagonal(Hd, dim1=1, dim2=2).mean(1)
            Hdd = Hd + a.damp * md[:, None, None] * torch.eye(FF, device=dev)
            ch_dn, s_dn, V_dn = quant_mat(Wdn, Hd, Hdd, kdn, a.gamma, ab, grid, a.iters)
            e_dn = out_err(V_dn * s_dn.repeat_interleave(SEG, -1), Wdn, Hdr)
            packed = dict(st_gu=pack_t(ch_gu, kgu).cpu().numpy(), s_gu=s_gu.half().cpu().numpy(),
                          st_dn=pack_t(ch_dn, kdn).cpu().numpy(), s_dn=s_dn.half().cpu().numpy())
        tmp = str(fn) + ".tmp.npz"
        np.savez(tmp, experts=np.array(es), n_tok=np.array(ns), err_gu_raw=e_gu.cpu().numpy(), err_dn_raw=e_dn.cpu().numpy(),
                 meta=json.dumps(meta), **packed)
        os.replace(tmp, fn)
        name = (lambda kb: "TQT") if use_tqt else (lambda kb: f"FNT{kb}/{SEG}")  # noqa: E731
        print(f"L{l} e{b0}-{b1} {time.time() - t0:.1f}s tokens min {min(ns)} median {int(np.median(ns))} | "
              f"gate/up {name(kgu)} out {e_gu.mean():.4f} | down {name(kdn)} out {e_dn.mean():.4f}", flush=True)
        del Xr, Hd, Hdr, Hdd
    (od / "done").touch()
    return 0


def layer_npz(enc, l):
    zs = [np.load(f) for f in sorted(glob.glob(f"{enc}/L{l}/e*.npz"))]
    if not zs or not (np.concatenate([z["experts"] for z in zs]) == np.arange(NE)).all():
        raise ValueError(f"layer {l}: experts incomplete in {enc}")
    return zs


def fnt_rows(st, sc, seg=None):
    """streams [R, nb, KB*8], scales [R, nb/g] -> GGUF rows [R, nb/g * (2 + g * 8 KB)], g = SEG / 128 blocks per group"""
    R, nb, w = st.shape
    g = (seg or SEG) // T
    s2 = np.ascontiguousarray(sc.astype("<f2")).view(np.uint8).reshape(R, nb // g, 2)
    return np.concatenate([s2, st.reshape(R, nb // g, g * w)], axis=2).reshape(R, -1)


def _streams(z, key):
    """packed streams [E, R, nb, KB*8]; early encoder outputs kept one KB-bit chunk per byte ("ch_*", [E, R, nb, 64])"""
    if "st_" + key in z:
        return z["st_" + key]
    ch = z["ch_" + key]
    KB = json.loads(str(z["meta"]))["kb_dn" if key == "dn" else "kb_gu"]
    bits = ((ch[..., :, None] >> np.arange(KB, dtype=np.uint8)) & 1).reshape(*ch.shape[:-1], 64 * KB)
    return np.packbits(bits, axis=-1, bitorder="little")


def role_rows(z, role):
    if role == "down":
        return _streams(z, "dn"), z["s_dn"]
    sl = slice(0, FF) if role == "gate" else slice(FF, 2 * FF)
    return _streams(z, "gu")[:, sl], z["s_gu"][:, sl]


def parse_overrides(specs):
    """--override DIR:gu=L,L:dn=L,L (repeatable) -> {(layer, "gu" / "dn"): DIR}"""
    over = {}
    for o in specs:
        d, *parts = o.split(":")
        for part in parts:
            k, ls = part.split("=")
            if k not in ("gu", "dn"):
                raise ValueError(f"--override {o}: role {k} (gu or dn)")
            for v in ls.split(","):
                over[(int(v), k)] = d
    return over


def tensor_plan(meta, role):
    """encoder meta of a layer -> (GGUF type, bytes per row of K weights as a function)"""
    if meta.get("codec", "fnt") == "tqt":
        return 306, (lambda K: K // T * 66)
    KB = meta["kb_dn" if role == "down" else "kb_gu"]
    rot = meta.get("rot_dn" if role == "down" else "rot_gu", "h128")
    if rot not in ("h128", "g5", "x5"):
        raise ValueError(f"basis {rot} has no FNT tensor type")
    seg = meta.get("group", 640)
    return fnt_type(KB, rot != "h128", seg), (lambda K: fnt_row_bytes(K, KB, seg))


def role_raw(z, role, meta):
    """GGUF bytes of one role for the experts of an encoder chunk: [E * R, row bytes]"""
    st, sc = role_rows(z, role)
    E, R = st.shape[:2]
    if meta.get("codec", "fnt") == "tqt":
        return _tqt().pack(sc.reshape(E * R, -1), st.reshape(E * R, *st.shape[2:]))
    return fnt_rows(st.reshape(E * R, *st.shape[2:]), sc.reshape(E * R, -1), meta.get("group", 640))


def cmd_assemble(a):
    g = gguf_parse(a.template)
    configure(g)
    src = open(a.template, "rb")
    over = parse_overrides(a.override)
    plan, codes = {}, {}
    for l in range(1000):
        if not (Path(a.enc) / f"L{l}" / "done").exists():
            continue
        for role in ("gate", "up", "down"):
            enc = over.get((l, "dn" if role == "down" else "gu"), a.enc)
            meta = json.loads(str(np.load(sorted(glob.glob(f"{enc}/L{l}/e*.npz"))[0])["meta"]))
            typ, rowb = tensor_plan(meta, role)
            codes["tqllm.tqt.code" if typ == 306 else "tqllm.fnt.code"] = meta["code"]
            plan[f"blk.{l}.ffn_{role}_exps.weight"] = (l, role, typ, rowb, enc, meta)
    print(f"{len(plan) // 3} layers encoded ({', '.join(sorted(codes))})", flush=True)
    new_keys = {k: v for k, v in codes.items() if k not in g["kvs"]}
    for k, v in codes.items():
        if k in g["kvs"] and g["kvs"][k] != v:
            raise SystemExit(f"template has {k} = {g['kvs'][k]}, the encoder wrote {v}")
    infos, off = [], 0
    for t in g["tensors"]:
        if t["name"] in plan:
            typ, rowb = plan[t["name"]][2:4]
            nbytes = int(np.prod(t["ne"][1:])) * rowb(t["ne"][0])
        else:
            nxt = [u["off"] for u in g["tensors"] if u["off"] > t["off"]]
            nbytes, typ = (min(nxt) if nxt else g["size"] - g["base"]) - t["off"], t["type"]
        infos.append((t, typ, off, nbytes))
        off = (off + nbytes + g["align"] - 1) // g["align"] * g["align"]
    tmp = a.out + ".tmp"
    with open(tmp, "wb") as o:
        o.write(b"GGUF" + struct.pack("<IQQ", g["ver"], len(infos), g["nkv"] + len(new_keys)))
        src.seek(g["kv"][0])
        o.write(src.read(g["kv"][1] - g["kv"][0]))
        for k, v in sorted(new_keys.items()):
            o.write(gstr(k) + struct.pack("<I", 8) + gstr(v))
        for t, typ, toff, _ in infos:
            o.write(gstr(t["name"]) + struct.pack("<I", len(t["ne"])) + b"".join(struct.pack("<Q", v) for v in t["ne"]))
            o.write(struct.pack("<IQ", typ, toff))
        pos = o.tell()
        base = (pos + g["align"] - 1) // g["align"] * g["align"]
        o.write(b"\0" * (base - pos))
        cache = {}
        for t, typ, toff, nbytes in infos:
            o.seek(base + toff)
            if t["name"] not in plan:
                src.seek(g["base"] + t["off"])
                left = nbytes
                while left:
                    b = src.read(min(left, 1 << 26))
                    o.write(b)
                    left -= len(b)
                continue
            l, role, _, _, enc, meta = plan[t["name"]]
            if cache.get("k") != (l, enc):
                cache = dict(k=(l, enc), z=layer_npz(enc, l))
            for z in cache["z"]:
                o.write(role_raw(z, role, meta).tobytes())
            if o.tell() != base + toff + nbytes:
                raise RuntimeError(f"{t['name']}: wrote {o.tell() - base - toff} bytes, expected {nbytes}")
        o.truncate(base + off)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB (template {g['size'] / 1e9:.2f} GB)")


def decode_rows(raw, typ, R, K):
    """GGUF rows of an FNT / TQT tensor -> float32 [R, K] in the plain basis"""
    if typ == 306:
        return unrot_np(_tqt().decode(raw, R, K))
    KB, mix, seg = fnt_kind(typ)
    g = seg // T
    b = np.frombuffer(raw, np.uint8).reshape(R, K // seg, 2 + g * 8 * KB)
    sc = b[:, :, :2].copy().view("<f2")[..., 0].astype(np.float32)
    v = decode_stream(b[:, :, 2:].reshape(R, K // T, KB * 8), KB).reshape(R, K) * np.repeat(sc, seg, 1)
    if mix:  # FNT-kX: undo the 5-block Hartley mix (FP32 constants, symmetric orthogonal)
        v = np.einsum("bc,rgcj->rgbj", hartley5().astype(np.float32).astype(np.float64), v.reshape(R, K // seg, 5, 128)).reshape(R, K)
    return unrot_np(v)


def cmd_verify(a):
    g = gguf_parse(a.file)
    configure(g)
    st = Safetensors(a.bf16)
    f = open(a.file, "rb")
    bad, n = 0, 0
    for t in g["tensors"]:
        if not (t["type"] == 306 or fnt_kind(t["type"])) or "_exps" not in t["name"]:
            continue
        l, role = int(t["name"].split(".")[1]), t["name"].split(".")[2].split("_")[1]
        K, R = t["ne"][0], t["ne"][1]
        rowb = K // T * 66 if t["type"] == 306 else fnt_row_bytes(K, *fnt_kind(t["type"])[::2])
        zs = layer_npz(parse_overrides(a.override).get((l, "dn" if role == "down" else "gu"), a.enc), l)
        meta = json.loads(str(zs[0]["meta"]))
        gu, dn = st.experts(l)
        for e in a.experts if a.experts is not None else [0, NE - 1]:
            f.seek(g["base"] + t["off"] + e * R * rowb)
            raw = f.read(R * rowb)
            z = next(z for z in zs if e in z["experts"])
            k = int(np.flatnonzero(z["experts"] == e)[0])
            ref = role_raw({kk: (z[kk][k:k + 1] if kk in ("st_gu", "s_gu", "st_dn", "s_dn") else z[kk]) for kk in z.files}, role, meta)
            if raw != ref.tobytes():
                bad += 1
            Wp = decode_rows(raw, t["type"], R, K)
            src = (dn[e] if role == "down" else gu[e, :FF] if role == "gate" else gu[e, FF:])
            W = (np.asarray(src).astype(np.uint32) << 16).view(np.float32)
            rel = float(((Wp - W) ** 2).sum() / (W ** 2).sum())
            n += 1
            print(f"{t['name']} expert {e}: type {t['type']}, relative weight error {rel:.4f}", flush=True)
    print(f"{n} matrices checked, {bad} differ from the encoder output")
    return 1 if bad or not n else 0


def cmd_alloc(a):
    types = template_types(gguf_parse(a.template))
    tot = 0.0
    for l in range(max(k[0] for k in types) + 1):
        kg, kd = layer_kb(types, l)
        tot += (2 * kg + kd) / 6
        print(f"layer {l}: gate/up FNT{kg} ({kg / 2} bpw), down FNT{kd} ({kd / 2} bpw)")
    print(f"experts: {tot / (len(types) // 3) + 16 / SEG:.3f} bits per weight incl. the {SEG}-group scales")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("alloc")
    p.add_argument("--template", required=True)
    p = sub.add_parser("encode")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--bf16", required=True, help="the Hugging Face BF16 directory")
    p.add_argument("--dump", required=True, help="TQLLM_DEBUG=moe_dump directory holding this layer")
    p.add_argument("--out", required=True)
    p.add_argument("--template", help="template GGUF: the model sizes (qwen4exp keys) and, for Flash-Next's ISTA file, "
                   "the per-layer FNT rate from its expert types")
    p.add_argument("--codec", choices=["fnt", "tqt"], default="fnt", help="tqt: TQT experts (type 306)")
    p.add_argument("--group", type=int, choices=FNT_GROUPS, default=None,
                   help="FNT scale group: 640 (types 330-333, Flash-Next) or 512 (types 334-337, k = 8: 342); default 640")
    p.add_argument("--kb-gu", type=int, default=0)
    p.add_argument("--kb-dn", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gamma", type=float, default=1.05, help="start scale x group RMS / code RMS")
    p.add_argument("--tau", type=float, default=512.0, help="shrinkage toward the layer prior, in tokens")
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--prior-tokens", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=0, help="at most this many routed tokens per expert (evenly spaced; 0 = all): "
                   "bounds GPU memory for heavily routed experts")
    p.add_argument("--holdout", action="store_true", help="leave out every 4th 2048-row chunk (allocation checks)")
    p.add_argument("--time-limit", type=float, default=1e9, help="seconds; exit 3 before the next chunk past it")
    p.add_argument("--rates", default="", help="per-layer rates 'gu=<digit per layer>,dn=<digit per layer>' (digit = KB)")
    p.add_argument("--rot-gu", default="h128", choices=["h128", "g5"], help="g5: FNT-kX basis (5-block mix)")
    p.add_argument("--rot-dn", default="h128", choices=["h128", "x5"], help="x5: FNT-kX basis (5-block mix)")
    p.add_argument("--ab", default="16,12", help="tail-biting warm-up pairs A,B of the Viterbi search")
    p.add_argument("--grid", default="", help="start gammas, best per row (e.g. 0.95,1.05,1.15)")
    p.add_argument("--iters", type=int, default=0, help="re-searches from the refit scales")
    p.add_argument("--tqt-scales", type=int, default=3, help="TQT: scale candidates per block (1..5)")
    p.add_argument("--damp-form", choices=["mean", "median"], default="mean", help="TQT: unit of --damp")
    p.add_argument("--refit", action="store_true", help="TQT: closed-form block-scale refit")
    p.add_argument("--order", action="store_true", help="TQT: block act-order")
    p.add_argument("--no-tqt-wt", action="store_true", help="TQT: disable diag(Mb) metric weighting in Viterbi")
    p = sub.add_parser("assemble")
    p.add_argument("--template", required=True)
    p.add_argument("--enc", required=True)
    p.add_argument("--override", action="append", default=[],
                   help="DIR:gu=L,L:dn=L,L takes those layers' gate / up or down from another encoder output (repeatable)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--file", required=True)
    p.add_argument("--enc", required=True)
    p.add_argument("--override", action="append", default=[], help="as for assemble")
    p.add_argument("--bf16", required=True)
    p.add_argument("--experts", type=lambda s: [int(v) for v in s.split(",")], default=None, help="default: first and last")
    a = ap.parse_args(argv)
    if a.cmd == "encode" and a.codec == "fnt" and not a.kb_gu and not a.template and not a.rates:
        ap.error("encode needs --template or --kb-gu / --kb-dn")
    return {"alloc": cmd_alloc, "encode": cmd_encode, "assemble": cmd_assemble, "verify": cmd_verify}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
