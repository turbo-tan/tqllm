#!/usr/bin/env python3
"""FNT quantiser for qwen4exp routed experts: Qwen3.8-Flash-Next and Qwen4-35B-A3B (docs/guides/fnt.md; format:
docs/reference/formats.md "FNT").

  alloc     print the per-layer FNT rates of a template GGUF (the match-or-beat map, a named --plan or --rates), with
            bits per weight and expert bytes against the template's
  encode    one layer: BlockLDLQ + tail-biting Viterbi from the BF16 safetensors and a TQLLM_DEBUG=moe_dump capture
            (resumable per chunk of experts; writes OUT/L<layer>/e<a>-<b>.npz, then OUT/L<layer>/done)
  assemble  the template GGUF (Flash-Next: ISTA-DASLab GSQ-RCO IQ3_XXS shard 1; Qwen4: the Q4_K_M file with its fused
            tensors split, docs/guides/fnt.md) with every encoded layer's ffn_{gate,up,down}_exps replaced by FNT tensors
            (or the template's down kept) and tqllm.fnt.code = fnt-c2w16-v1; every other tensor and key copied byte for byte
  verify    decode every FNT tensor of an assembled file with this file's numpy decoder and compare with the encoder's
            streams (byte-identical) and the BF16 source (relative error per tensor)

Format summary: per scale group of a row (640 weights = 5 blocks, or 512 = 4 blocks: FNT-k G4) an FP16 scale + one
tail-biting trellis stream of KB * 8 bytes per 128 weights (KB = 4..7 stream bits per weight pair; 4..8 for G4); weight
pair p of a stream reads the 16-bit window at bit p * KB and decodes it with code c2; values in TQ4's 128-Hadamard basis.
The group is chosen per matrix from its row length (--group auto: 640 when it divides the row, else 512). Model sizes
(hidden, expert FFN, experts, top-k) come from the BF16 checkpoint (encode) or the template (alloc / assemble / verify).
The encoder needs PyTorch with CUDA and nvcc (the Viterbi kernel fnt_viterbi.cu is compiled on first use into
~/.cache/tqllm)."""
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

HID, FF, NE, TOPK = 2560, 640, 512, 10  # Qwen3.8-Flash-Next; encode sets them from the BF16 checkpoint (set_dims)
T, L16 = 128, 16
GROUPS = (640, 512)  # weights per FP16 scale: FNT-k / FNT-kX (5 blocks), FNT-k G4 (4 blocks)
CODE_TAG = "fnt-c2w16-v1"
HA, HB = 0x9E3779B1, 0x7F4A7C15
C1, D1, C2, D2 = 0x2C1B3C6D, 0x9E3779B9, 0x297A2D39, 0x7F4A7C15
S1 = [0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9]  # TQ4 rotation signs (tq4k::S1)
# template (ISTA GSQ-RCO IQ3_XXS) expert type -> FNT KB: smallest rate whose held-out output error is <= the template's
# (median <= 0.85x, max <= 1.3x over 16 experts; docs/guides/fnt.md)
GU_KB = {16: 4, 17: 4, 22: 4, 18: 6, 21: 6}  # IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
DN_KB = {302: 4, 42: 4, 20: 7}  # GSQ Q2_0 (tqLLM id / file id), IQ4_NL
# Named plans for a Q4_K_M template (Qwen4-35B-A3B: gate / up Q4_K in every layer, down Q6_K in half the layers and Q4_K
# in the rest): template type -> KB; down KB 0 keeps the template tensor. Measured on Qwen4 (docs/guides/fnt.md): FNT8
# beats Q4_K on every gate / up and Q4_K down tensor, Q6_K down only stays ahead when kept (B+).
Q4_K, Q5_K, Q6_K = 12, 13, 14
PLANS = {
    "A": ({Q4_K: 6}, {Q4_K: 7, Q6_K: 7}),    # 3.20 bpw on Qwen4: gate / up FNT6, down FNT7
    "A-": ({Q4_K: 6}, {Q4_K: 6, Q6_K: 7}),   # 3.12 bpw
    "B7": ({Q4_K: 7}, {Q4_K: 7, Q6_K: 7}),   # 3.53 bpw: FNT7 everywhere
    "B": ({Q4_K: 8}, {Q4_K: 8, Q6_K: 8}),    # 4.03 bpw: FNT8 everywhere
    "B+": ({Q4_K: 8}, {Q4_K: 8, Q6_K: 0}),   # 4.45 bpw: FNT8, the Q6_K down tensors kept
    "B7+": ({Q4_K: 7}, {Q4_K: 8, Q6_K: 0}),  # 4.12 bpw: gate / up FNT7, down as B+
}


def set_dims(hid, ff, ne, topk=None):
    global HID, FF, NE, TOPK
    HID, FF, NE = int(hid), int(ff), int(ne)
    if topk:
        TOPK = int(topk)


def fnt_type(kb, group, mix=False):
    """GGUF tensor type of FNT-k (group 640, KB 4..7: 330-333, FNT-kX 338-341) or FNT-k G4 (group 512, KB 4..7: 334-337, KB 8: 342)"""
    if group == 640 and 4 <= kb <= 7:
        return 330 + kb - 4 + (8 if mix else 0)
    if group == 512 and 4 <= kb <= 8 and not mix:
        return 342 if kb == 8 else 334 + kb - 4
    raise ValueError(f"FNT{kb}{'X' if mix else ''} with {group}-weight groups has no tensor type "
                     "(KB 4..7 for 640, 4..8 for 512; the X basis needs 640)")


def fnt_type_info(t):
    """tensor type -> (KB, group, mix), None for a non-FNT type"""
    if 330 <= t <= 333 or 338 <= t <= 341:
        return (t - 330) % 4 + 4, 640, t >= 338
    if 334 <= t <= 337:
        return t - 334 + 4, 512, False
    if t == 342:
        return 8, 512, False
    return None


def pick_group(cols, mode="auto"):
    """scale group for rows of `cols` weights: 'auto' = 640 when it divides the row (the Flash-Next files), else 512"""
    for g in (GROUPS if mode == "auto" else (int(mode),)):
        if cols % g == 0:
            return g
    raise ValueError(f"rows of {cols} weights: not a multiple of {'640 or 512' if mode == 'auto' else mode}")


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
        pre = f"model.language_model.layers.{layer}.mlp.experts."
        gu, dn = self.tensor(pre + "gate_up_proj"), self.tensor(pre + "down_proj")  # [NE, 2 FF, HID] (gate rows first), [NE, HID, FF]
        if gu.shape != (NE, 2 * FF, HID) or dn.shape != (NE, HID, FF):
            raise ValueError(f"layer {layer}: expert shapes {gu.shape} / {dn.shape}, expected {(NE, 2 * FF, HID)} / {(NE, HID, FF)}")
        return gu, dn

    def dims(self):
        """(hidden, expert FFN, experts, top-k) from layer 0's expert tensors and config.json (text_config first)"""
        gu = self.tensor("model.language_model.layers.0.mlp.experts.gate_up_proj")
        cfg = json.load(open(self.d / "config.json")) if (self.d / "config.json").exists() else {}
        topk = cfg.get("text_config", cfg).get("num_experts_per_tok")
        return gu.shape[2], gu.shape[1] // 2, gu.shape[0], topk


# ---------------- GGUF (minimal reader / writer for the template copy) ----------------
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_parse(path):
    f = open(path, "rb")

    def u32():
        return struct.unpack("<I", f.read(4))[0]

    def u64():
        return struct.unpack("<Q", f.read(8))[0]

    def skip(t):
        if t in _SIZES:
            f.read(_SIZES[t])
        elif t == 8:
            f.read(u64())
        elif t == 9:
            it, n = u32(), u64()
            for _ in range(n):
                skip(it)
        else:
            raise ValueError(f"GGUF value type {t}")
    if f.read(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF")
    ver = u32()
    nt, nkv = u64(), u64()
    kv0, align = f.tell(), 32
    for _ in range(nkv):
        k = f.read(u64()).decode()
        t = u32()
        if k == "general.alignment":
            align = u32()
        else:
            skip(t)
    kv1 = f.tell()
    tensors = []
    for _ in range(nt):
        name = f.read(u64()).decode()
        ne = [u64() for _ in range(u32())]
        typ, off = u32(), u64()
        tensors.append(dict(name=name, ne=ne, type=typ, off=off))
    base = (f.tell() + align - 1) // align * align
    f.close()
    return dict(ver=ver, nkv=nkv, kv=(kv0, kv1), tensors=tensors, align=align, base=base, size=os.path.getsize(path))


def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def template_types(g):
    return {k: x["type"] for k, x in template_layers(g).items()}


def template_layers(g):
    """expert tensors of a GGUF -> {(layer, "gate" / "up" / "down"): tensor dict}"""
    out = {}
    for x in g["tensors"]:
        p = x["name"].split(".")
        if len(p) == 4 and p[0] == "blk" and p[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            out[(int(p[1]), p[2].split("_")[1])] = x
    return out


def tensor_bytes(g, t):
    nxt = [u["off"] for u in g["tensors"] if u["off"] > t["off"]]
    return (min(nxt) if nxt else g["size"] - g["base"]) - t["off"]


def layer_kb(types, layer, plan=None):
    """(KB gate / up, KB down) of a layer: the match-or-beat map of the ISTA types without a plan, else a named plan
    (down KB 0 = keep the template tensor)"""
    if plan is None:
        tg, td = types[(layer, "gate")], types[(layer, "down")]
        if tg not in GU_KB or td not in DN_KB:
            raise ValueError(f"layer {layer}: no default FNT rate for template types gate {tg} / down {td} "
                             f"(the default map is for the ISTA IQ files): pass --plan or --rates")
        return GU_KB[tg], DN_KB[td]
    gmap, dmap = PLANS[plan]
    tg, tu, td = types[(layer, "gate")], types[(layer, "up")], types[(layer, "down")]
    if tg != tu or tg not in gmap or td not in dmap:
        raise ValueError(f"layer {layer}: template types gate {tg} / up {tu} / down {td} not covered by plan {plan}")
    return gmap[tg], dmap[td]


def template_experts(path, layer, b0, b1):
    """the template's experts b0..b1 of a layer, dequantised on the CPU with the gguf package (pip install gguf)
    -> gate / up [E, 2 FF, HID], down [E, HID, FF] float32 (the reference of encode --ref-template)"""
    from gguf import GGMLQuantizationType, quants
    g = _TPL.get(path) or _TPL.setdefault(path, gguf_parse(path))
    out = []
    with open(path, "rb") as f:
        for role, rows, cols in (("gate", FF, HID), ("up", FF, HID), ("down", HID, FF)):
            t = next(t for t in g["tensors"] if t["name"] == f"blk.{layer}.ffn_{role}_exps.weight")
            qt = GGMLQuantizationType(t["type"])
            bs, ts = quants.GGML_QUANT_SIZES[qt]
            per = rows * cols // bs * ts
            f.seek(g["base"] + t["off"] + b0 * per)
            raw = np.frombuffer(f.read(per * (b1 - b0 + 1)), np.uint8).reshape(-1, cols // bs * ts)
            out.append(quants.dequantize(raw, qt).reshape(b1 - b0 + 1, rows, cols).astype(np.float32))
    return np.concatenate(out[:2], axis=1), out[2]


_TPL = {}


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
            # NVCC_FLAGS: extra nvcc arguments, e.g. "-ccbin g++-14" when the default host compiler is too new for CUDA
            subprocess.run([os.environ.get("NVCC", "nvcc"), *os.environ.get("NVCC_FLAGS", "").split(), "-O3",
                            f"-arch={os.environ.get('TQT_ARCH', 'native')}", "-shared", "-Xcompiler", "-fPIC", str(src),
                            "-o", str(tmp)], check=True)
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


def ldlq(W, H, KB, gamma, ab=(16, 12), s0=None, seg=640):
    """batched BlockLDLQ: W [E, N, K] rotated, H [E, K, K] damped -> chunks [E, N, K/128, 64], scales [E, N, K/seg],
    unscaled code values [E, N, K]; s0: start scales (instead of gamma x group RMS); seg: weights per scale"""
    import torch
    E, N, K = W.shape
    nb, G = K // T, K // seg
    tab = torch.from_numpy(table()).to(W.device)
    W = W.clone()
    U = chol_u_inv(H)
    if s0 is None:
        s = (W.reshape(E, N, G, seg).pow(2).mean(3).sqrt() * (gamma / code_rms())).half().float().clamp_min(2.0 ** -24)
    else:
        s = s0.clone()
    chunks = torch.empty(E, N, nb, T // 2, dtype=torch.uint8, device=W.device)
    V = torch.empty_like(W)
    for b in range(nb):
        i1, i2 = b * T, (b + 1) * T
        W0 = W[:, :, i1:i2]
        sb = s[:, :, i1 // seg]
        lo = viterbi((W0 / sb[..., None]).reshape(E * N, T), KB, ab)
        chunks[:, :, b] = lo.view(E, N, T // 2)
        v = tab[windows_t(lo, KB)].reshape(E, N, T)
        V[:, :, i1:i2] = v
        if i2 < K:
            E1 = torch.linalg.solve_triangular(U[:, i1:i2, i1:i2], W0 - v * sb[..., None], upper=True, left=False)
            W[:, :, i2:] -= E1 @ U[:, i1:i2, i2:]
    return chunks, s, V


def refit(V, Wt, H, seg=640):
    """closed-form group scales per row under the H metric (G x G solve)"""
    import torch
    E, N, K = V.shape
    G = K // seg
    out = []
    for e in range(E):
        B = torch.zeros(N, G, K, device=V.device)
        for g in range(G):
            B[:, g, g * seg:(g + 1) * seg] = V[e, :, g * seg:(g + 1) * seg]
        C = B @ H[e]
        A = C @ B.transpose(1, 2)
        A = A + 1e-12 * torch.eye(G, device=V.device) * A.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
        out.append(torch.linalg.solve(A, (C @ Wt[e][:, :, None]))[..., 0])
    return torch.stack(out)


def out_err(Q, W, H):
    D = Q - W
    return ((D @ H) * D).sum((1, 2)) / ((W @ H) * W).sum((1, 2)).clamp_min(1e-30)


def load_dump(d, layer):
    """TQLLM_DEBUG=moe_dump files -> x FP16 [N, HID] (memmap), ids [N, TOPK]; rows before start.json's offsets skipped"""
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
    """'gu=<digit per layer>,dn=<digit per layer>' (digit = KB; down 0 = keep the template tensor) -> {layer: (kb_gu, kb_dn)}"""
    d = dict(kv.split("=") for kv in spec.split(","))
    r = {l: (int(g), int(k)) for l, (g, k) in enumerate(zip(d["gu"], d["dn"]))}
    if len(d["gu"]) != len(d["dn"]) or any(not 4 <= g <= 8 or (k != 0 and not 4 <= k <= 8) for g, k in r.values()):
        raise ValueError(f"--rates {spec}: gate / up digits 4-8, down digits 0 or 4-8, one per layer")
    return r


def quant_mat(Wt, H, Hd, KB, gamma, ab, grid, iters, seg=640):
    """encode Wt [E, N, K] (rotated target): BlockLDLQ under Hd (damped) per start gamma of `grid` (best per row under
    H), closed-form scale refit, then `iters` re-searches from the refit scales (kept per row when better)
    -> chunks [E, N, K/128, 64], scales [E, N, K/seg], unscaled codes [E, N, K]"""
    import torch

    def run(g, s0):
        ch, s, V = ldlq(Wt, Hd, KB, g, ab, s0, seg)
        s2 = refit(V, Wt, H, seg).half().float()
        s = torch.where((s2 > 0) & torch.isfinite(s2), s2, s)
        D = V * s.repeat_interleave(seg, -1) - Wt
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


def cmd_encode(a):
    """v1 recipe by default; options: --rates / --plan (per-layer KB), --rot-gu g5 / --rot-dn x5 (FNT-kX bases), --ab 32,32
    (tail-biting warm-up), --grid / --iters (start-scale search), --group (scale group), --ref-template (the template's
    output error beside FNT's)"""
    import torch
    dev = torch.device("cuda")
    t_start = time.time()
    st = Safetensors(a.bf16)
    hid, ff, ne, topk = st.dims()
    if not (a.topk or topk):
        raise ValueError(f"{a.bf16}/config.json has no num_experts_per_tok: pass --topk")
    set_dims(hid, ff, ne, a.topk or topk)
    l = a.layer
    if a.rates:
        kgu, kdn = parse_rates(a.rates)[l]
    else:
        kgu, kdn = (a.kb_gu, a.kb_dn) if a.kb_gu else layer_kb(template_types(gguf_parse(a.template)), l, a.plan)
    seg_gu, seg_dn = pick_group(HID, a.group), pick_group(FF, a.group)
    fnt_type(kgu, seg_gu, a.rot_gu != "h128")  # refuse a rate / group / basis without a tensor type before any work
    if kdn:
        fnt_type(kdn, seg_dn, a.rot_dn != "h128")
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
        return np.sort(t[keep[t]])
    rng = np.random.default_rng(l)
    prior = np.sort(rng.choice(np.flatnonzero(keep), size=min(a.prior_tokens, int(keep.sum())), replace=False))
    Xp = rg(torch.from_numpy(np.asarray(x[prior], np.float32)).to(dev))
    Hp = Xp.T @ Xp / len(prior)
    gu, dn = st.experts(l)
    bf = lambda arr: torch.from_numpy(np.ascontiguousarray(arr).astype(np.int32) << 16).to(dev).view(torch.float32)  # noqa: E731
    silu = torch.nn.functional.silu
    meta = dict(L=L16, kb_gu=kgu, kb_dn=kdn, gamma=a.gamma, tau=a.tau, damp=a.damp, code=CODE_TAG,
                rot_gu=a.rot_gu, rot_dn=a.rot_dn, ab=list(ab), grid=grid, iters=a.iters, seg_gu=seg_gu, seg_dn=seg_dn)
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
        Xs = [torch.from_numpy(np.asarray(x[t], np.float32)).to(dev) if len(t) else torch.zeros(0, HID, device=dev) for t in toks]
        Wgu, Wdn = rg(Wg_p), rd(Wd_p)
        Hs, Hr = [], []
        Xr = [rg(X) for X in Xs]
        for X in Xr:
            G = X.T @ X
            Hr.append(G / max(1, len(X)))
            Hs.append((G + a.tau * Hp) / (len(X) + a.tau))
        Hr = torch.stack(Hr)
        H = torch.stack(Hs)
        md = torch.diagonal(H, dim1=1, dim2=2).mean(1)
        ch_gu, s_gu, V_gu = quant_mat(Wgu, H, H + a.damp * md[:, None, None] * torch.eye(HID, device=dev), kgu, a.gamma, ab,
                                      grid, a.iters, seg_gu)
        del H
        Qgu = V_gu * s_gu.repeat_interleave(seg_gu, -1)
        e_gu = out_err(Qgu, Wgu, Hr)
        tpl, extra, rt_gu, rt_dn = None, {}, "", ""
        if a.ref_template:  # the template's output error under the same Hessians: the ratio FNT / template
            tg, td = template_experts(a.ref_template, l, b0, b1)
            tpl = (out_err(rg(torch.from_numpy(tg).to(dev)), Wgu, Hr), torch.from_numpy(td).to(dev))
            extra["err_gu_tpl"] = tpl[0].cpu().numpy()
            rt_gu = f" (template {tpl[0].mean():.4f}, ratio median {(e_gu / tpl[0]).median():.2f})"
        del Hr
        tmp = str(fn) + ".tmp.npz"
        if kdn == 0:  # down kept from the template (assemble copies it): gate / up only
            np.savez(tmp, experts=np.array(es), st_gu=pack_t(ch_gu, kgu).cpu().numpy(), s_gu=s_gu.half().cpu().numpy(),
                     n_tok=np.array(ns), err_gu_raw=e_gu.cpu().numpy(), meta=json.dumps(meta), **extra)
            os.replace(tmp, fn)
            print(f"L{l} e{b0}-{b1} {time.time() - t0:.1f}s tokens min {min(ns)} median {int(np.median(ns))} | "
                  f"gate/up FNT{kgu} out {e_gu.mean():.4f}{rt_gu} | down kept", flush=True)
            del Xs, Xr
            torch.cuda.empty_cache()
            continue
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
        md = torch.diagonal(Hd, dim1=1, dim2=2).mean(1)
        Hdd = Hd + a.damp * md[:, None, None] * torch.eye(FF, device=dev)
        ch_dn, s_dn, V_dn = quant_mat(Wdn, Hd, Hdd, kdn, a.gamma, ab, grid, a.iters, seg_dn)
        e_dn = out_err(V_dn * s_dn.repeat_interleave(seg_dn, -1), Wdn, Hdr)
        if tpl:  # under the FNT gate / up activation Hessian: an approximation for the template's own down inputs
            e_dn_t = out_err(rd(tpl[1]), Wdn, Hdr)
            extra["err_dn_tpl"] = e_dn_t.cpu().numpy()
            rt_dn = f" (template {e_dn_t.mean():.4f}, ratio median {(e_dn / e_dn_t).median():.2f})"
        np.savez(tmp, experts=np.array(es), st_gu=pack_t(ch_gu, kgu).cpu().numpy(), s_gu=s_gu.half().cpu().numpy(),
                 st_dn=pack_t(ch_dn, kdn).cpu().numpy(), s_dn=s_dn.half().cpu().numpy(), n_tok=np.array(ns),
                 err_gu_raw=e_gu.cpu().numpy(), err_dn_raw=e_dn.cpu().numpy(), meta=json.dumps(meta), **extra)
        os.replace(tmp, fn)
        print(f"L{l} e{b0}-{b1} {time.time() - t0:.1f}s tokens min {min(ns)} median {int(np.median(ns))} | "
              f"gate/up FNT{kgu} out {e_gu.mean():.4f}{rt_gu} | down FNT{kdn} out {e_dn.mean():.4f}{rt_dn}", flush=True)
        del Xs, Xr, Hd, Hdr, Hdd
        torch.cuda.empty_cache()
    (od / "done").touch()
    return 0


def layer_npz(enc, l, ne):
    zs = [np.load(f) for f in sorted(glob.glob(f"{enc}/L{l}/e*.npz"))]
    if not zs or not (np.concatenate([z["experts"] for z in zs]) == np.arange(ne)).all():
        raise ValueError(f"layer {l}: experts incomplete in {enc}")
    return zs


def fnt_rows(st, sc, gb=5):
    """streams [R, nb, KB*8], scales [R, nb/gb] -> GGUF rows [R, nb/gb * (2 + gb * 8 KB)] (gb = 128-blocks per scale)"""
    R, nb, w = st.shape
    s2 = np.ascontiguousarray(sc.astype("<f2")).view(np.uint8).reshape(R, nb // gb, 2)
    return np.concatenate([s2, st.reshape(R, nb // gb, gb * w)], axis=2).reshape(R, -1)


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
    gu = _streams(z, "gu")
    ff = gu.shape[1] // 2  # gate rows first
    sl = slice(0, ff) if role == "gate" else slice(ff, 2 * ff)
    return gu[:, sl], z["s_gu"][:, sl]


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


def cmd_assemble(a):
    g = gguf_parse(a.template)
    src = open(a.template, "rb")
    over = parse_overrides(a.override)
    keep_dn = {int(v) for v in a.keep_down.split(",") if v}
    ne = {t["name"]: t["ne"] for t in g["tensors"]}
    plan = {}
    for l in range(1000):
        if not (Path(a.enc) / f"L{l}" / "done").exists():
            continue
        for role in ("gate", "up", "down"):
            name, k = f"blk.{l}.ffn_{role}_exps.weight", "dn" if role == "down" else "gu"
            enc = over.get((l, k), a.enc)
            z = np.load(sorted(glob.glob(f"{enc}/L{l}/e*.npz"))[0])
            meta = json.loads(str(z["meta"]))
            rot, kb = meta.get("rot_" + k, "h128"), meta["kb_" + k]
            if rot not in ("h128", "g5", "x5"):
                raise ValueError(f"layer {l}: basis {rot} has no FNT tensor type")
            if kb == 0 or (role == "down" and l in keep_dn):  # the template tensor is copied
                continue
            seg = ne[name][0] // z["s_" + k].shape[-1]  # the scales per row give the group (also for older outputs)
            if seg not in GROUPS or ne[name][0] % seg:
                raise ValueError(f"{name}: rows of {ne[name][0]} weights, {z['s_' + k].shape[-1]} scales per row in {enc}")
            plan[name] = (l, role, kb, rot != "h128", enc, seg, ne[name][2])
    ndn = sum(v[1] == "down" for v in plan.values())
    print(f"{len(plan)} expert tensors to FNT ({(len(plan) - ndn) // 2} layers' gate / up, {ndn} down)", flush=True)
    infos, off = [], 0
    for t in g["tensors"]:
        if t["name"] in plan:
            KB, mix, _, seg = plan[t["name"]][2:6]
            nbytes, typ = int(np.prod(t["ne"])) // seg * (2 + seg // T * 8 * KB), fnt_type(KB, seg, mix)
        else:
            nbytes, typ = tensor_bytes(g, t), t["type"]
        infos.append((t, typ, off, nbytes))
        off = (off + nbytes + g["align"] - 1) // g["align"] * g["align"]
    tmp = a.out + ".tmp"
    with open(tmp, "wb") as o:
        o.write(b"GGUF" + struct.pack("<IQQ", g["ver"], len(infos), g["nkv"] + 1))
        src.seek(g["kv"][0])
        o.write(src.read(g["kv"][1] - g["kv"][0]))
        o.write(gstr("tqllm.fnt.code") + struct.pack("<I", 8) + gstr(CODE_TAG))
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
            l, role, KB, _, enc, seg, nexp = plan[t["name"]]
            if cache.get("k") != (l, enc):
                cache = dict(k=(l, enc), z=layer_npz(enc, l, nexp))
            for z in cache["z"]:
                st, sc = role_rows(z, role)
                E, R = st.shape[:2]
                o.write(fnt_rows(st.reshape(E * R, *st.shape[2:]), sc.reshape(E * R, -1), seg // T).tobytes())
            if o.tell() != base + toff + nbytes:
                raise RuntimeError(f"{t['name']}: wrote {o.tell() - base - toff} bytes, expected {nbytes}")
        o.truncate(base + off)
    src.close()
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB (template {g['size'] / 1e9:.2f} GB)")


def cmd_verify(a):
    g = gguf_parse(a.file)
    st = Safetensors(a.bf16)
    f = open(a.file, "rb")
    bad, n = 0, 0
    for t in g["tensors"]:
        info = fnt_type_info(t["type"])
        if info is None:
            continue
        KB, seg, mix = info
        gb = seg // T
        l, role = int(t["name"].split(".")[1]), t["name"].split(".")[2].split("_")[1]
        K, R, nexp = t["ne"]
        set_dims(*((K, R) if role != "down" else (R, K)), nexp)
        rowb = K // seg * (2 + gb * 8 * KB)
        zs = layer_npz(parse_overrides(a.override).get((l, "dn" if role == "down" else "gu"), a.enc), l, nexp)
        gu, dn = st.experts(l)
        for e in (a.experts if a.experts is not None else [0, nexp - 1]):
            f.seek(g["base"] + t["off"] + e * R * rowb)
            raw = np.frombuffer(f.read(R * rowb), np.uint8).reshape(R, K // seg, 2 + gb * 8 * KB)
            z = next(z for z in zs if e in z["experts"])
            k = int(np.flatnonzero(z["experts"] == e)[0])
            c_ref, s_ref = role_rows(z, role)
            if not (np.array_equal(raw[:, :, 2:].reshape(R, -1), c_ref[k].reshape(R, -1)) and
                    np.array_equal(raw[:, :, :2].copy().view("<u2")[..., 0], s_ref[k].view("<u2"))):
                bad += 1
            sc = raw[:, :, :2].copy().view("<f2")[..., 0].astype(np.float32)
            v = decode_stream(raw[:, :, 2:].reshape(R, K // T, KB * 8), KB).reshape(R, K) * np.repeat(sc, seg, 1)
            if mix:  # FNT-kX: undo the 5-block Hartley mix (FP32 constants, symmetric orthogonal)
                v = np.einsum("bc,rgcj->rgbj", hartley5().astype(np.float32).astype(np.float64), v.reshape(R, K // seg, 5, 128)).reshape(R, K)
            Wp = unrot_np(v)
            src = (dn[e] if role == "down" else gu[e, :FF] if role == "gate" else gu[e, FF:])
            W = (np.asarray(src).astype(np.uint32) << 16).view(np.float32)
            rel = float(((Wp - W) ** 2).sum() / (W ** 2).sum())
            n += 1
            print(f"{t['name']} expert {e}: FNT{KB}{'G4' if seg == 512 else 'X' if mix else ''}, relative weight error {rel:.4f}",
                  flush=True)
    f.close()
    print(f"{n} matrices checked, {bad} differ from the encoder output")
    return 1 if bad else 0


def cmd_alloc(a):
    """per layer: FNT rate and scale group of gate / up and down; in all: bits per weight and bytes against the template's"""
    g = gguf_parse(a.template)
    types, ts = template_types(g), template_layers(g)
    nl = max(k[0] for k in types) + 1
    r = parse_rates(a.rates) if a.rates else {l: layer_kb(types, l, a.plan) for l in range(nl)}
    new = old = nw = 0
    for l in sorted(r):
        kg, kd = r[l]
        hid, ff = ts[(l, "gate")]["ne"][:2]
        sg, sd = pick_group(hid, a.group), pick_group(ff, a.group)
        fnt_type(kg, sg)
        tb = {k: tensor_bytes(g, ts[(l, k)]) for k in ("gate", "up", "down")}
        w = {k: int(np.prod(ts[(l, k)]["ne"])) for k in ("gate", "up", "down")}
        bg = (w["gate"] + w["up"]) * (kg / 2 + 16 / sg) / 8
        bd = w["down"] * (kd / 2 + 16 / sd) / 8 if kd else tb["down"]
        if kd:
            fnt_type(kd, sd)
        new, old, nw = new + bg + bd, old + sum(tb.values()), nw + sum(w.values())
        if not a.quiet:
            dn = f"FNT{kd}{'G4' if sd == 512 else ''}" if kd else "template kept"
            print(f"layer {l}: gate/up FNT{kg}{'G4' if sg == 512 else ''} ({kg / 2 + 16 / sg:.3f} bpw), down {dn} "
                  f"({8 * bd / w['down']:.3f} bpw); template types gate {types[(l, 'gate')]} down {types[(l, 'down')]}")
    print(f"rates: gu={''.join(str(r[l][0]) for l in sorted(r))},dn={''.join(str(r[l][1]) for l in sorted(r))}")
    print(f"experts: {8 * new / nw:.3f} bits per weight incl. the group scales, {new / 1e9:.2f} GB "
          f"(template {8 * old / nw:.3f}, {old / 1e9:.2f} GB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    plan_help = "named rates for a Q4_K_M template (default: the ISTA match-or-beat map)"
    group_help = "weights per FP16 scale: auto = 640 when it divides the row, else 512 (FNT-k G4); or force 640 / 512"
    p = sub.add_parser("alloc")
    p.add_argument("--template", required=True)
    p.add_argument("--plan", choices=sorted(PLANS), help=plan_help)
    p.add_argument("--rates", default="", help="instead of --plan: 'gu=<digit per layer>,dn=<digit per layer>'")
    p.add_argument("--group", default="auto", choices=["auto", "640", "512"], help=group_help)
    p.add_argument("--quiet", action="store_true", help="totals only")
    p = sub.add_parser("encode")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--bf16", required=True, help="the Hugging Face BF16 directory")
    p.add_argument("--dump", required=True, help="TQLLM_DEBUG=moe_dump directory holding this layer")
    p.add_argument("--out", required=True)
    p.add_argument("--template", help="template GGUF (the per-layer FNT rate from its expert types)")
    p.add_argument("--plan", choices=sorted(PLANS), help=plan_help)
    p.add_argument("--group", default="auto", choices=["auto", "640", "512"], help=group_help)
    p.add_argument("--topk", type=int, default=0, help="routed experts per token (default: config.json num_experts_per_tok)")
    p.add_argument("--kb-gu", type=int, default=0)
    p.add_argument("--kb-dn", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gamma", type=float, default=1.05, help="start scale x group RMS / code RMS")
    p.add_argument("--tau", type=float, default=512.0, help="shrinkage toward the layer prior, in tokens")
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--prior-tokens", type=int, default=4096)
    p.add_argument("--holdout", action="store_true", help="leave out every 4th 2048-row chunk (allocation checks)")
    p.add_argument("--time-limit", type=float, default=1e9, help="seconds; exit 3 before the next chunk past it")
    p.add_argument("--rates", default="", help="per-layer rates 'gu=<digit per layer>,dn=<digit per layer>' (digit = KB, "
                   "down 0 = keep the template tensor)")
    p.add_argument("--rot-gu", default="h128", choices=["h128", "g5"], help="g5: FNT-kX basis (5-block mix)")
    p.add_argument("--rot-dn", default="h128", choices=["h128", "x5"], help="x5: FNT-kX basis (5-block mix)")
    p.add_argument("--ab", default="16,12", help="tail-biting warm-up pairs A,B of the Viterbi search")
    p.add_argument("--grid", default="", help="start gammas, best per row (e.g. 0.95,1.05,1.15)")
    p.add_argument("--iters", type=int, default=0, help="re-searches from the refit scales")
    p.add_argument("--ref-template", default="", help="GGUF whose experts' output error is printed beside FNT's (needs gguf)")
    p = sub.add_parser("assemble")
    p.add_argument("--template", required=True)
    p.add_argument("--enc", required=True)
    p.add_argument("--override", action="append", default=[],
                   help="DIR:gu=L,L:dn=L,L takes those layers' gate / up or down from another encoder output (repeatable)")
    p.add_argument("--out", required=True)
    p.add_argument("--keep-down", default="", help="L,L,...: keep the template's down tensor in these layers")
    p = sub.add_parser("verify")
    p.add_argument("--file", required=True)
    p.add_argument("--enc", required=True)
    p.add_argument("--override", action="append", default=[], help="as for assemble")
    p.add_argument("--bf16", required=True)
    p.add_argument("--experts", type=lambda s: [int(v) for v in s.split(",")], default=None, help="default: first and last")
    a = ap.parse_args()
    if a.cmd == "encode" and not a.kb_gu and not a.template and not a.rates:
        ap.error("encode needs --template or --kb-gu / --kb-dn")
    if a.cmd == "encode" and a.plan and not a.template:
        ap.error("encode --plan needs --template (the plan maps the template's expert types)")
    return {"alloc": cmd_alloc, "encode": cmd_encode, "assemble": cmd_assemble, "verify": cmd_verify}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
