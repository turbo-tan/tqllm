"""FITQ reference decoder, transcribed statement by statement from the C99 code of FORMAT.md section 6.6.

This is NOT the oracle. The oracle is upstream `reader2` (reader2/fitq_read.py, fitq_codec.py) at the
pinned commit; it produces the golden files. This module cross-checks the oracle on the real checkpoint
with a second implementation that follows the normative C code literally, in pure Python integers
(no NumPy vectorisation, no shared code with reader2), so that a disagreement means one of the two is
wrong. Where the C code has no statement (tile order, table rows, sign bits, the Hadamard definition)
the helper cites the section of FORMAT.md it follows.

The transcribed code is Apache-2.0, Copyright 2026 Morrowmake.
FORMAT.md itself is CC BY 4.0. Reference: Morrowmake/fitq b2f7e38d469f0c1752982ed5d3cee2c77318778f.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MASK32 = 0xFFFFFFFF


# ---- section 6.6 reference code (normative; C99), one Python line per C statement ----

def stream_bit(w, B, x):
    """Stream bit x of a stream of B bits: bit 31 - (x mod 32) of word x / 32, circular (tail-biting) modulo B."""
    x %= B
    if x < 0:
        x += B
    return (w[x >> 5] >> (31 - (x & 31))) & 1


def window(w, B, e, L):
    """The L-bit state window ending before stream bit e: bits e-L .. e-1, oldest bit most significant."""
    s = 0
    for i in range(L):
        s = ((s << 1) | stream_bit(w, B, e - L + i)) & MASK32
    return s


def word_syav(x, t):
    """6.2: unified low-bit SyAv family (t2, t2p5, t3)."""
    K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
    r1 = (x * K[t & 3]) & MASK32
    return (((r1 & 0x87878787) * 0x11) + r1) & MASK32


FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


def fitq_coarse_q2(x, phase):
    A = (x * FITQ_K0[phase & 3]) & MASK32
    return ((A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)) & MASK32


def fitq_coarse_q3(x, phase):
    A = (x * FITQ_K0[phase & 3]) & MASK32
    B = (x * FITQ_K1[phase & 3]) & MASK32
    return ((A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)) & MASK32


def fitq_fine_word(wf, t, f_bits):
    if f_bits == 2:
        return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303
    if f_bits == 3:
        g, s = t >> 3, t & 7
        if s == 0:
            return wf[3 * g + 0] & 0x07070707
        if s == 1:
            return (wf[3 * g + 0] >> 3) & 0x07070707
        if s == 2:
            return wf[3 * g + 1] & 0x07070707
        if s == 3:
            return (wf[3 * g + 1] >> 3) & 0x07070707
        if s == 4:
            return wf[3 * g + 2] & 0x07070707
        if s == 5:
            return (wf[3 * g + 2] >> 3) & 0x07070707
        if s == 6:
            return ((wf[3 * g + 0] >> 6) & 0x03030303) | ((wf[3 * g + 1] >> 4) & 0x04040404)
        return ((wf[3 * g + 1] >> 7) & 0x01010101) | ((wf[3 * g + 2] >> 5) & 0x06060606)
    if f_bits == 4:
        u = wf[t >> 1]
        return ((u >> 4) & 0x0F0F0F0F) if (t & 1) else (u & 0x0F0F0F0F)
    return 0


@dataclass(frozen=True)
class CodeType:
    """The `code_type` struct of section 6.6."""
    name: str
    bits: float
    V: int
    L: int
    kS: int
    W: int
    centre256: int
    monolithic: bool
    kS_c: int
    f_bits: int
    is_q2: int
    sc: int
    delta: int

    @property
    def centre(self) -> float:
        return self.centre256 / 256.0


CODE_TYPES = {
    "t2": CodeType("t2", 2, 4, 32, 8, 16, 32347, True, 0, 0, 0, 0, 0),
    "t2p5": CodeType("t2p5", 2.5, 4, 32, 10, 20, 32347, True, 0, 0, 0, 0, 0),
    "t3": CodeType("t3", 3, 4, 32, 12, 24, 32347, True, 0, 0, 0, 0, 0),
    "t3p5": CodeType("t3p5", 3.5, 4, 24, 14, 28, 5376, False, 6, 2, 1, 1, 4),
    "t4": CodeType("t4", 4, 4, 32, 16, 32, 7296, False, 8, 2, 0, 1, 4),
    "t5": CodeType("t5", 5, 4, 32, 20, 40, 29312, False, 8, 3, 0, 4, 7),
    "t6": CodeType("t6", 6, 4, 32, 24, 48, 28800, False, 8, 4, 0, 4, 3),
}


def check_pad_bits(c: CodeType, w, nvals: int) -> int:
    """Return 0 iff nvals is a positive multiple of 32 and all pad bits of the ring are zero (5.6, 6.3)."""
    if nvals <= 0 or (nvals & 31):
        return 3
    n_steps = nvals // c.V
    if c.f_bits:
        B_c = n_steps * c.kS_c
        W_c = (B_c + 31) // 32
        cpad = 32 * W_c - B_c
        return 1 if (cpad and (w[W_c - 1] & ((1 << cpad) - 1))) else 0
    B = n_steps * c.kS
    nw = (B + 31) // 32
    pad = 32 * nw - B
    return 1 if (pad and (w[nw - 1] & ((1 << pad) - 1))) else 0


def decode_ring(c: CodeType, w, nvals: int) -> list:
    """Decode one ring of nvals values (nvals = 32*m; 256 for a 16x16 tile) -> list of uint8 q."""
    n_steps = nvals // c.V
    q = [0] * nvals
    if c.f_bits:
        B_c = n_steps * c.kS_c
        W_c = (B_c + 31) // 32
        wf = w[W_c:]
        for t in range(n_steps):
            x = window(w, B_c, (t + 1) * c.kS_c, c.L)
            cv = fitq_coarse_q2(x, t) if c.is_q2 else fitq_coarse_q3(x, t)
            fv = fitq_fine_word(wf, t, c.f_bits)
            r = (c.sc * cv + c.delta * fv) & MASK32
            for v in range(4):
                q[4 * t + v] = (r >> (8 * v)) & 255
        return q
    B = n_steps * c.kS
    for t in range(n_steps):
        r = word_syav(window(w, B, (t + 1) * c.kS, c.L), t)
        for v in range(c.V):
            q[t * c.V + v] = (r >> (8 * v)) & 255
    return q


def decode_packedrow_row(c: CodeType, w, d: int) -> list:
    """Section 5.6: one table row of d values = floor(d / 256) full pieces plus an optional tail piece."""
    nfull, r = divmod(d, 256)
    q = []
    for p in range(nfull):
        q += decode_ring(c, w[c.W * p:c.W * (p + 1)], 256)
    if r:
        q += decode_ring(c, w[c.W * nfull:], r)
    return q


def f16_bits(bits) -> np.float32:
    """fp16 bits -> fp32 (exact, subnormals included), section 6.6 bit manipulation."""
    h = int(bits)
    s = (h >> 15) << 31
    e = (h >> 10) & 31
    m = h & 1023
    if e == 31:
        f = s | 0x7F800000 | (m << 13)
    elif e:
        f = s | ((e + 112) << 23) | (m << 13)
    elif not m:
        f = s
    else:
        e = 113
        while not (m & 1024):
            m <<= 1
            e -= 1
        f = s | (e << 23) | ((m & 1023) << 13)
    return np.array([f], dtype="<u4").view("<f4")[0]


def packed_weight(c: CodeType, q: int, unit, s_row_bits) -> np.float32:
    """Rotated-basis weight of one packed value (6.7), evaluated left to right in fp32."""
    v = (np.float32(q) - np.float32(c.centre256 / 256.0)) * np.float32(unit)
    return v * f16_bits(s_row_bits)


# ---- pieces the C code does not spell out: section and rule cited per function ----

def decode_packed_matrix(c: CodeType, words, N: int, K: int, row0: int = 0, row1: int | None = None) -> np.ndarray:
    """Section 5.1 / 6.1: tiles of streams words -> q [row1-row0, K] uint8 in matrix order."""
    row1 = N if row1 is None else row1
    if row0 % 16 or row1 % 16 or not (0 <= row0 < row1 <= N):
        raise ValueError(f"row range [{row0}, {row1}) is not made of 16-row tiles of [0, {N})")
    tj = K // 16
    out = np.empty((row1 - row0, K), dtype=np.uint8)
    for i in range(row0 // 16, row1 // 16):
        for j in range(tj):
            base = (i * tj + j) * c.W
            q = decode_ring(c, words[base:base + c.W], 256)
            tile = np.array(q, dtype=np.uint8).reshape(16, 16)
            out[16 * i - row0:16 * i - row0 + 16, 16 * j:16 * j + 16] = tile
    return out


def plain8_weight(u: np.ndarray, s_row_bits: np.ndarray) -> np.ndarray:
    """Sections 5.2 / 5.3: fl32(fl32(scale[r]) * fl32(u[r, c] - 128))."""
    s = np.array([f16_bits(b) for b in s_row_bits], dtype=np.float32)
    return s[:, None] * (u.astype(np.float32) - np.float32(128.0))


def int8row_value(u: np.ndarray, scale_bits: np.ndarray) -> np.ndarray:
    """Section 5.3: same arithmetic as plain8_weight."""
    return plain8_weight(u, scale_bits)


def sign_values(raw_words, n: int) -> np.ndarray:
    """Section 5.5: sign i is bit (i mod 32) of word i // 32; bit 1 means -1, bit 0 means +1."""
    out = np.empty(n, dtype=np.int8)
    for i in range(n):
        out[i] = -1 if ((raw_words[i // 32] >> (i % 32)) & 1) else 1
    return out


@lru_cache(maxsize=None)
def hadamard(b: int) -> np.ndarray:
    """Section 7.1: H_b[i, j] = (-1)^popcount(i & j) / sqrt(b) (Sylvester order), dense fp64 matrix."""
    H = np.ones((1, 1), dtype=np.float64)
    while H.shape[0] < b:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(np.float64(b))


def unrotate_direct(wt: np.ndarray, sig_in: np.ndarray, b_in: int, sig_out: np.ndarray, b_out: int,
                    row0: int = 0) -> np.ndarray:
    """Section 7.2: W = diag(s_out) * had_out * W~ * had_in * diag(s_in) via dense fp64 products."""
    x = wt.astype(np.float64)
    if b_in > 1:
        H = hadamard(b_in)
        y = np.empty_like(x)
        for k in range(0, x.shape[1], b_in):
            y[:, k:k + b_in] = x[:, k:k + b_in] @ H
        x = y * np.where(sig_in, -1.0, 1.0)[None, :]
    if b_out > 1:
        H = hadamard(b_out)
        y = np.empty_like(x)
        for k in range(0, x.shape[0], b_out):
            y[k:k + b_out] = H @ x[k:k + b_out]
        x = y * np.where(sig_out[row0:row0 + x.shape[0]], -1.0, 1.0)[:, None]
    return x.astype(np.float32)
