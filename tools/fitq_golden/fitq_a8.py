"""A8 expected outputs: FORMAT.md sections 9.2 and 9.3, evaluated in fp64 and rounded once.

The checkpoint is made for the A8 route (`meta.activation_route` = "a8"): INT8 activations, each matrix
multiplied through its stored values. For one deterministic activation vector this module computes every
quantity a fused kernel produces, with one convention throughout:

  * a quantity the reference route forms in fp32 is evaluated here in fp64 and rounded once to fp32
    (nearest, ties to even): the rotated activation x~, the integer dot product with its epilogue y~, and
    y after the inverse output rotation;
  * a bf16 value is cast (nearest, ties to even) from the fp32 value, as section 9.2 says ("cast to bf16");
  * amax is taken over the whole rotated vector (section 9.2). Every matrix of the cases has K equal to
    its rot_in, so the rotated vector is one rotation block and the per-block amax an engine may take
    (section 9.4) is the same number.

NumPy only.
"""
from __future__ import annotations

import numpy as np

import fitq_golden_spec as spec

F32, F64, I8, I32, I64 = np.float32, np.float64, np.int8, np.int32, np.int64
SEG = 128          # column segments of the stored partial sums of the int8 activations


def signs(neg) -> np.ndarray:
    """The sign vector as +1 / -1 in fp64, from an 'is negative' array."""
    return np.where(neg, -1.0, 1.0)


def bf16_to_f32(bits) -> np.ndarray:
    """bfloat16 bit patterns (uint16) -> fp32 values (exact)."""
    return (np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(F32)


def bf16_bits(x32) -> np.ndarray:
    """fp32 -> bfloat16 bit patterns (uint16), round to nearest, ties to even. Finite input only."""
    x32 = np.ascontiguousarray(x32, dtype=F32)
    if not np.isfinite(x32).all():
        raise ValueError("bf16_bits: not finite")
    u = x32.view(np.uint32).astype(np.uint64)
    return ((u + np.uint64(0x7FFF) + ((u >> 16) & np.uint64(1))) >> 16).astype(np.uint16)


def f32_json(v) -> dict:
    """An fp32 scalar for JSON: its shortest decimal and its exact bit pattern."""
    v = F32(v)
    return {"value": float(v), "bits": f"{int(v.view(np.uint32)):08x}"}


def hadamard(x64, b: int) -> np.ndarray:
    """had_b along the last axis (FORMAT.md 7.1): fp64 butterflies, then one scaling by 1/sqrt(b)."""
    x64 = np.asarray(x64, dtype=F64)
    if b == 1:
        return x64.copy()
    lead, n = x64.shape[:-1], x64.shape[-1]
    y = x64.reshape(*lead, n // b, b).copy()
    h = 1
    while h < b:
        y = y.reshape(*lead, n // b, b // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        c = y[..., 1, :]
        y[..., 0, :] = a + c
        y[..., 1, :] = a - c
        h *= 2
    return y.reshape(*lead, n) / np.sqrt(F64(b))


def r_in(x32, neg_in, b: int) -> np.ndarray:
    """R_in(x) = had_b(sigma_in * x) of section 7.1, in fp64 (unrounded)."""
    return hadamard(np.asarray(x32, dtype=F64) * signs(neg_in), b)


def r_out_inverse(y32, neg_out, b: int) -> np.ndarray:
    """R_out^-1(y) = sigma_out * had_b(y) of section 7.1: fp64, rounded once to fp32."""
    if b == 1:
        return np.array(y32, dtype=F32, copy=True)
    return (hadamard(y32, b) * signs(neg_out)).astype(F32)


def rot_out_weights(wt32, neg_out, b: int) -> np.ndarray:
    """R_out applied to the rows of a matrix (section 9.2 step 1): fp64, rounded once to fp32."""
    if b == 1:
        return np.array(wt32, dtype=F32, copy=True)
    return (hadamard(np.asarray(wt32, dtype=F64).T, b).T * signs(neg_out)[:, None]).astype(F32)


def quantize(x32, neg_in, b: int) -> dict:
    """Section 9.2 step 2 for one token: rotated activation, amax, s, int8 activations, and scale."""
    xr = r_in(x32, neg_in, b).astype(F32)
    amax = F32(max(float(np.abs(xr).max()), float(F32(1e-8))))
    s = F32(F64(127) / F64(amax))
    t = (xr.astype(F64) * F64(s)).astype(F32)
    a = np.clip(np.rint(t), -127, 127).astype(I8)
    return {"x": np.asarray(x32, dtype=F32), "x_rotated": xr, "amax": amax, "s": s, "a": a,
            "scale": F32(F64(amax) / F64(127)), "sum_a": int(a.astype(I64).sum()),
            "sum_a_seg": a.astype(I32).reshape(-1, SEG).sum(axis=1, dtype=I32)}


def numerator(acc, kind: str, c256: int, sum_a: int) -> np.ndarray:
    """The integer the epilogue scales: 256*acc_r - c256*sum(a) (packed), acc_r - 128*sum(a) (plain8)."""
    if kind == "packed":
        return 256 * acc - c256 * sum_a
    return acc - 128 * sum_a


def matmul(a, rec: dict, stored, srow32, amax, sum_a: int) -> dict:
    """Section 9.3 integer dot products (exact) and fp64 epilogue rounded once to fp32."""
    acc = stored.astype(I64) @ a.astype(I64)
    if int(np.abs(acc).max()) > 2 ** 31 - 1:
        raise ValueError("acc exceeds int32: section 9.3 promises an int32 accumulator")
    c256 = spec.CODE_CENTRE256[rec["code"]] if rec["kind"] == "packed" else 0
    num = numerator(acc, rec["kind"], c256, sum_a)
    y = num.astype(F64) * (F64(amax) / F64(127))
    if rec["kind"] == "packed":
        y = y * F64(F32(rec["unit"])) * srow32.astype(F64) / 256.0
    else:
        y = y * srow32.astype(F64)
    return {"acc": acc.astype(I32), "numerator": num, "y_tilde": y.astype(F32)}


def route_9_2(wt32, a, neg_out, rot_out: int, amax) -> np.ndarray:
    """Section 9.2 as written, for information: W_c split into bf16 hi and lo."""
    wc = rot_out_weights(wt32, neg_out, rot_out)
    hi = bf16_to_f32(bf16_bits(wc))
    lo = bf16_to_f32(bf16_bits(wc - hi))
    a64 = a.astype(F64)
    s1 = (hi.astype(F64) @ a64).astype(F32)
    s2 = (lo.astype(F64) @ a64).astype(F32)
    return ((s1 + s2) * F32(F64(amax) / F64(127))).astype(F32)


def swiglu(gu32, I: int) -> np.ndarray:
    """SwiGLU expert activation: gate = rows 0..I-1, up = rows I..2I-1 (FORMAT.md 8.2)."""
    g = bf16_to_f32(bf16_bits(gu32[:I])).astype(F64)
    u = bf16_to_f32(bf16_bits(gu32[I:])).astype(F64)
    return (g / (1.0 + np.exp(-g)) * u).astype(F32)


def token_activation(K: int) -> np.ndarray:
    """Deterministic bf16 token hidden state."""
    j = np.arange(K, dtype=F64)
    return bf16_bits((0.5 * np.sin(0.37 * j + 0.125) + 0.25 * np.cos(0.91 * j + 0.5)
                      + 0.125 * np.sin(2.3 * j + 0.25)).astype(F32))


def positive_activation(neg_in, b: int) -> np.ndarray:
    """bf16 vector whose rotated form is strictly positive, so sum(a) is far from zero."""
    j = np.arange(b, dtype=F64)
    return bf16_bits((signs(neg_in) * hadamard(1.0 + 0.5 * np.sin(0.13 * j + 0.375), b)).astype(F32))


def step(name: str, rec: dict, stored, wt32, srow32, neg_out, quant: dict) -> dict:
    """One matrix step from an already quantized activation."""
    if rec["rot_in"] <= 1:
        raise ValueError(f"{name}: rot_in must be greater than 1 on the A8 route")
    mm = matmul(quant["a"], rec, stored, srow32, quant["amax"], quant["sum_a"])
    y = r_out_inverse(mm["y_tilde"], neg_out, rec["rot_out"])
    return {**mm, "y": y, "y_bf16": bf16_bits(y),
            "y_9_2": route_9_2(wt32, quant["a"], neg_out, rec["rot_out"], quant["amax"])}


def rel_dev(a, ref) -> float:
    """max |a - ref| / max |ref|."""
    a, ref = np.asarray(a, dtype=F64), np.asarray(ref, dtype=F64)
    return float(np.abs(a - ref).max() / np.abs(ref).max())


FORMULA = [
    "Route: FORMAT.md 9.2 and 9.3, A8 (INT8 activations, weights through their stored values). amax over the",
    "whole rotated vector. Every fp32 quantity is evaluated in fp64 and rounded once to fp32 (RNE); every bf16",
    "value is cast once from the fp32 value. Input x is the stored bf16 vector.",
    "1. x_f = fp32(x);  x~ = R_in(x_f) = had_b(sigma_in * x_f) (7.1), b = rot_in, in fp64, rounded to fp32.",
    "2. amax = max(max_j |x~_j|, fl32(1e-8));  s = fl32(127 / amax);  a_j = clamp(RNE(fl32(x~_j * s)), -127, 127);",
    "   scale = amax / 127 (kept in fp64 inside the formulas; its fp32 rounding is recorded as scale_f32).",
    "3. acc_r = sum_j a_j * q[r, j] (packed) or a_j * u[r, j] (plain8): exact integers (file acc.i32.bin).",
    "4. packed:  y~_r = ((256*acc_r - c256*sum_a) * (amax/127) * unit * s_row[r]) / 256, left to right in fp64,",
    "   rounded once to fp32 (file y_tilde.f32.bin).  plain8: y~_r = ((acc_r - 128*sum_a) * (amax/127)) * s_row[r].",
    "   c256 is the code type's centre times 256, unit the record's, s_row the stored fp16 scale as fp32.",
    "   The exact integer the epilogue scales is kept as numerator.i64.bin: 256*acc_r - c256*sum_a (packed),",
    "   acc_r - 128*sum_a (plain8). An engine using the signed-int8 form of the implementer note (q ^ 0x80) gets",
    "   the same integer from 256*acc'_r - (c256 - 32768)*sum_a, resp. acc'_r, with "
    "acc' = sum_j a_j * (q[r,j] ^ 0x80).",
    "5. y = R_out^-1(y~) = sigma_out * had_b(y~), b = rot_out, in fp64 from the fp32 y~, rounded once to fp32",
    "   (file y.f32.bin);  y_bf16 = bf16(y) (file y.bf16.bin, bit patterns as uint16).",
    "6. For information only, y_9_2.f32.bin is section 9.2 as written: W_c = R_out(W~) in fp64 rounded to fp32,",
    "   split into bf16 hi and lo; each dot product accumulated in fp64 and rounded to fp32;",
    "   y = fl32((fl32(a.hi) + fl32(a.lo)) * fl32(amax/127)). It differs from y by float rounding only.",
]
TOLERANCE = {rule: spec.TOLERANCE[rule] for rule in spec.A8_RULES}
ITEMS = {
    "x": "the bf16 activation vector a step starts from, bit patterns as uint16",
    "in": "the bf16 activation vector this step starts from (the SwiGLU output of its expert), bit patterns",
    "x_rotated": "R_in(x) in fp32 (section 9.2 step 2)",
    "a": "the int8 activations, one per column",
    "sum_a_seg128": "sum of the int8 activations over consecutive 128-column segments; their total is sum_a",
    "acc": "acc_r = sum_j a_j * stored[r, j], exact, int32",
    "numerator": "the exact integer the epilogue scales (see formula step 4), int64",
    "y_tilde": "the integer dot product with its epilogue, fp32 (section 9.3), before the inverse output rotation",
    "y": "y.f32.bin is the section 9.3 value after inverse output rotation; y.bf16.bin its bf16 cast",
    "y_9_2": "information: section 9.2 as written (bf16 hi/lo of the input-rotated weight)",
}
