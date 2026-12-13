#!/usr/bin/env python3
"""Generate the FITQ golden oracle directory consumed by fitq-golden, fitq-kernels, and fitq-expert-bank.

The oracle is the upstream reference reader `reader2` (Apache-2.0) from a clean clone of
Morrowmake/fitq at the pinned commit. Every decoded value is cross-checked by `fitq_c99.py`,
a literal transcription of FORMAT.md section 6.6 that shares no code with `reader2`. The script
exits non-zero on any disagreement.

Besides the selected checkpoint tensors, it writes the A8 expected outputs (`fitq_a8.py`), the
synthetic edge fixture and its goldens (`fitq_fixtures.py`), and `manifest.json`.

Usage:
    python3 tools/fitq_golden/make_golden.py \\
        --model-dir /path/to/Qwen4-35B-A3B-FITQ-4.0bpw \\
        --upstream-fitq /path/to/Morrowmake-fitq \\
        --out-dir /path/to/fitq-oracle

Requires NumPy. All generated binary arrays and fixtures are deterministic and byte-identical
across runs; `manifest.json` also records the local Python and NumPy versions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fitq_a8 as A8
import fitq_c99
import fitq_fixtures as FX
import fitq_golden_spec as spec


def load_oracle(upstream: Path):
    """Import the pinned upstream reader after verifying commit and clean working tree."""
    upstream = upstream.resolve()
    if not (upstream / "reader2" / "fitq_read.py").is_file():
        raise SystemExit(f"{upstream}: reader2/fitq_read.py not found; pass --upstream-fitq DIR")
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(upstream), *a], capture_output=True, text=True,
                                        check=True).stdout.strip()
        top = Path(git("rev-parse", "--show-toplevel")).resolve()
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=normal")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(f"{upstream}: cannot verify git checkout ({exc})") from exc
    if top != upstream or head != spec.UPSTREAM_COMMIT or dirty:
        raise SystemExit("upstream-fitq is not a clean clone at the pinned commit "
                         f"(want {spec.UPSTREAM_COMMIT})")
    reader2 = str(upstream / "reader2")
    if reader2 not in sys.path:
        sys.path.insert(0, reader2)
    import fitq_codec
    import fitq_read
    return fitq_read, fitq_codec, fitq_c99


def rowwise_margin(a, ref) -> tuple:
    """FORMAT.md 7.4: max_j |a - ref| <= 2^-22 * max_j |ref[r, j]| per row."""
    a, ref = np.asarray(a, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    d, m = np.abs(a - ref).max(axis=1), np.abs(ref).max(axis=1)
    if np.any(d[m == 0] > 0):
        return False, float("inf")
    nz = m > 0
    margin = float((d[nz] / (2.0 ** -22 * m[nz])).max()) if nz.any() else 0.0
    return margin <= 1.0, margin


def same_bits(a, b) -> bool:
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


class CrossChecks:
    """Every comparison of two decodings or evaluations; the first disagreement stops the run."""

    def __init__(self, quiet=False):
        self.items, self.quiet = [], quiet

    def add(self, tensor, check, ok, result):
        self.items.append({"tensor": tensor, "check": check, "result": result if ok else "DIFFERENT: " + result})
        if not ok:
            print(f"MISMATCH {tensor}: {check}: {result}", flush=True)
            raise SystemExit(f"MISMATCH {tensor}: {check}: {result}")
        if not self.quiet:
            print(f"  ok  {tensor}: {check}: {result}", flush=True)


class GoldenWriter:
    """Writes golden/<name>.bin and checks identical contents on repeated keys."""

    def __init__(self, directory: Path):
        self.directory, self.files = directory, {}

    def put(self, owner, fname, dtype, data, row_range=None, meaning="") -> str:
        data = np.ascontiguousarray(data)
        if dtype != "raw" and data.itemsize != spec.ITEMSIZE[dtype]:
            raise ValueError(f"{fname}: a {data.dtype} array under the {dtype} tag")
        raw = data.tobytes()
        digest = hashlib.sha256(raw).hexdigest()
        if fname in self.files:
            if digest != self.files[fname]["sha256"] or len(raw) != self.files[fname]["bytes"]:
                raise ValueError(f"golden file {fname} written twice with different contents")
            return fname
        self.files[fname] = {"owner": owner, "path": f"golden/{fname}", "dtype": spec.DTYPES[dtype],
                             "dtype_tag": dtype, "itemsize": data.itemsize, "shape": list(data.shape),
                             "bytes": len(raw), "row_range": row_range, "sha256": digest, "meaning": meaning}
        (self.directory / fname).write_bytes(raw)
        return fname


def oracle_rows(fq, name, lo, hi, C):
    """Rows [lo, hi) of a packed / plain8 matrix via reader2: (stored, rotated fp32, original fp32)."""
    rec = fq.tensors[name]
    kind, (R, d) = rec["kind"], rec["shape"]
    srow = C.f16_bits_to_f32(fq.part(name, "s_row").view("<u2"))
    sig_in = fq._signs(rec["sign_in"]) if rec["sign_in"] is not None else None
    sig_out = C.sign_bits(fq.part(name, "out_signs"), R) if rec["rot_out"] > 1 else None
    if kind == "packed":
        ct = C.code_type_for_record(rec)
        wd = fq.part(name, "streams").view("<u4").reshape(R // 16, d // 16, ct.W)
        q = C.tiles_to_matrix(C.decode_rings(wd[lo // 16:hi // 16].reshape(-1, ct.W), 256, ct), hi - lo, d)
        rot = C.q_to_weight(q, ct, rec["unit"], srow[lo:hi])
    else:
        q = fq.part(name, "u8").reshape(R, d)[lo:hi]
        rot = srow[lo:hi, None] * (q.astype(C.F32) - C.F32(128.0))
    so = sig_out[lo:hi] if sig_out is not None else None
    return q, rot, C.unrotate(rot, sig_in, rec["rot_in"], so, rec["rot_out"])


def code_constants_agree(rec, ct) -> bool:
    """Section 5.1: record's redundant fields equal its code type's constants."""
    return (ct.L, ct.kS, ct.V, ct.centre) == (rec["L"], rec["kS"], rec["V"], rec["centre"])


def signs_of_part(fq, name, part, n, C, c99, checks):
    """Decode a sign vector via both oracle and C99 transcription."""
    oracle = fq._signs(name) if part == "bits" else C.sign_bits(fq.part(name, part), n)
    mine = c99.sign_values(fq.part(name, part).view("<u4").tolist(), n)
    checks.add(name, f"{part}: C99 transcription vs oracle",
               np.array_equal(mine, np.where(oracle, -1, 1).astype(np.int8)), "identical")
    return mine < 0, mine


def golden_arrays(fq, name, rows, C, c99, checks, group=None) -> dict:
    """Every golden file of tensor `name` for `rows`, decoded by the oracle and confirmed by C99."""
    rec, kind = fq.tensors[name], fq.tensors[name]["kind"]
    group = group or name
    N = rec["shape"][0]
    kept = list(range(N)) if rows == spec.ALL else list(rows)
    index = {r: i for i, r in enumerate(kept)}
    segs = spec.segments(rows, rec)
    out = {}

    def put(part, dtype, data):
        fname = spec.golden_name(group, part, dtype)
        if fname in out:
            raise ValueError(f"{fname} produced twice for one tensor")
        out[fname] = (np.ascontiguousarray(data), dtype, None)

    def put_rows(part, dtype, data):
        data = np.ascontiguousarray(data)
        if data.shape[0] != len(index):
            raise ValueError(f"{name}: {part} has {data.shape[0]} rows for {len(index)} kept rows")
        if segs is None:
            put(part, dtype, data)
            return
        for lo, hi in segs:
            fname = spec.golden_name(group, part, dtype, [lo, hi])
            out[fname] = (np.ascontiguousarray(data[index[lo]:index[hi] + 1]), dtype, [lo, hi])

    neg_in = None
    if rec.get("sign_in") is not None:
        neg_in = signs_of_part(fq, rec["sign_in"], "bits", fq.tensors[rec["sign_in"]]["n"], C, c99, checks)[0]
    neg_out = None
    if kind in ("packed", "plain8") and rec["rot_out"] > 1:
        neg_out = signs_of_part(fq, name, "out_signs", rec["shape"][0], C, c99, checks)[0]

    if kind in ("packed", "plain8"):
        K = rec["shape"][1]
        parts = [oracle_rows(fq, name, lo, hi, C) for lo, hi in spec.runs(kept)]
        q, rot, orig = (np.concatenate([p[i] for p in parts]) for i in range(3))
        srow_bits = np.array(fq.part(name, "s_row").view("<u2")[kept], dtype="<u2")
        if kind == "packed":
            ct = c99.CODE_TYPES[rec["code"]]
            if not code_constants_agree(rec, ct):
                raise SystemExit(f"{name}: redundant code fields differ from the {rec['code']} constants")
            sw = fq.part(name, "streams").view("<u4")
            if rows == spec.ALL:
                put("streams", "u32", sw)
            else:
                tile_rows = sorted({r // 16 for r in kept})
                put("streams", "u32", sw.reshape(N // 16, K // 16, ct.W)[tile_rows])
            words = sw.tolist()
            mine = np.concatenate([c99.decode_packed_matrix(ct, words, N, K, lo, hi) for lo, hi in spec.runs(kept)])
            checks.add(name, f"q, {ct.name}, {q.size} values: C99 transcription vs oracle", same_bits(mine, q),
                       "identical")
            mine = np.empty_like(rot)
            for i in range(len(kept)):
                for v in np.unique(q[i]):
                    mine[i, q[i] == v] = c99.packed_weight(ct, int(v), rec["unit"], int(srow_bits[i]))
            tag = "rotated weights, C99 packed_weight vs oracle"
        else:
            mine, tag = c99.plain8_weight(q, srow_bits), "rotated weights, 5.2 arithmetic vs oracle"
        checks.add(name, tag, same_bits(mine.view("<u4"), rot.view("<u4")), "identical bits")
        s32 = C.f16_bits_to_f32(srow_bits)
        checks.add(name, "row scales fp16 to fp32: C99 f16 bits vs oracle",
                   same_bits(np.array([c99.f16_bits(b) for b in srow_bits], dtype=np.float32), s32),
                   "identical bits")
        put_rows("s_row", "f16", srow_bits)
        put_rows("s_row32", "f32", s32)
        if neg_out is not None:
            put("out_signs", "raw", fq.part(name, "out_signs"))
            put_rows("sign_out", "i8", np.where(neg_out[kept], -1, 1).astype(np.int8))
        put_rows("rotated", "f32", rot)
        worst, exact, off = 0.0, 0, 0
        for lo, hi in spec.runs(kept):
            mine = c99.unrotate_direct(rot[off:off + hi - lo], neg_in, rec["rot_in"], neg_out, rec["rot_out"], lo)
            ok, margin = rowwise_margin(mine, orig[off:off + hi - lo])
            if not ok:
                checks.add(name, "original basis by the 7.4 row rule", False, f"margin {margin:g}")
            worst = max(worst, margin)
            exact += int((mine.view("<u4") == orig[off:off + hi - lo].view("<u4")).sum())
            off += hi - lo
        checks.add(name, "original basis, 7.2 dense formula vs oracle by the 7.4 row rule", True,
                   f"worst margin {worst:.3g} of 1.0; {exact} of {orig.size} values also bit-identical")
        if kind == "packed":
            put_rows("q", "u8", q)
        else:
            put_rows("u8", "u8", q)
        put_rows("orig", "f32", orig)
    elif kind == "exact":
        if not (len(rec["shape"]) == 2 or (len(rec["shape"]) == 1 and rows == spec.ALL)):
            raise SystemExit(f"{name}: only 2-D exact tensors, or a whole 1-D one, are golden candidates")
        raw = fq.part(name, "data").view(C.DTYPES[rec["dtype"]][1]).reshape(rec["shape"])
        vals = C.exact_to_f32(rec["dtype"], raw)[kept]
        if rec["dtype"] == "BF16":
            mine = (np.asarray(raw[kept], dtype="<u2").astype("<u4") << np.uint32(16)).view("<f4")
            how = "bf16 bits shifted into the top half of an fp32"
        else:
            mine = np.asarray(raw[kept]).astype(np.float32)
            how = "numpy astype(float32)"
        checks.add(name, f"exact {rec['dtype']} to fp32: {how} vs oracle", same_bits(mine, vals), "identical bits")
        put_rows("data", "raw", raw[kept])
        put_rows("values", "f32", vals)
    elif kind == "int8row":
        d = rec["shape"][1]
        u = fq.part(name, "u8").reshape(N, d)[kept]
        sb = np.array(fq.part(name, "scale").view("<u2")[kept], dtype="<u2")
        vals = C.f16_bits_to_f32(sb)[:, None] * (u.astype(C.F32) - C.F32(128.0))
        checks.add(name, "int8row values: C99 transcription vs oracle", same_bits(c99.int8row_value(u, sb), vals),
                   "identical bits")
        put_rows("u8", "u8", u)
        put_rows("scale", "f16", sb)
        put_rows("scale32", "f32", C.f16_bits_to_f32(sb))
        put_rows("values", "f32", vals)
    elif kind == "packedrow":
        d = rec["shape"][1]
        ct, ct_oracle = c99.CODE_TYPES[rec["code"]], C.code_type_for_record(rec)
        if not code_constants_agree(rec, ct):
            raise SystemExit(f"{name}: redundant code fields differ from the {rec['code']} constants")
        wr = np.array(fq.part(name, "streams").view("<u4").reshape(N, C.row_words(d, ct_oracle))[kept])
        sb = np.array(fq.part(name, "scale").view("<u2")[kept], dtype="<u2")
        q = C.packed_rows_q(wr, d, ct_oracle)
        vals = C.q_to_weight(q, ct_oracle, rec["unit"], C.f16_bits_to_f32(sb))
        rows_py = [list(r) for r in wr.tolist()]
        nfull = d // 256
        checks.add(name, f"packedrow q, {ct.name}, {len(kept)} rows of {d} values: C99 transcription vs oracle",
                   same_bits(np.array([c99.decode_packedrow_row(ct, r, d) for r in rows_py], dtype=np.uint8), q),
                   "identical")
        if d % 256:
            checks.add(name, "packedrow tail pad bits are zero (5.6)",
                       all(c99.check_pad_bits(ct, r[ct.W * nfull:], d - 256 * nfull) == 0 for r in rows_py), "zero")
        mine = np.array([[c99.packed_weight(ct, int(x), rec["unit"], int(b)) for x in row] for row, b in zip(q, sb)],
                        dtype=np.float32)
        checks.add(name, "packedrow values, C99 packed_weight vs oracle", same_bits(mine, vals), "identical bits")
        put_rows("row_streams", "u32", wr)
        put_rows("scale", "f16", sb)
        put_rows("scale32", "f32", C.f16_bits_to_f32(sb))
        put_rows("q", "u8", q)
        put_rows("values", "f32", vals)
    elif kind == "signs":
        neg = signs_of_part(fq, name, "bits", rec["n"], C, c99, checks)[0]
        put("bits", "raw", fq.part(name, "bits"))
        put_rows("sign", "i8", np.where(neg, -1, 1).astype(np.int8))
    else:
        raise SystemExit(f"{name}: kind {kind} is not handled")
    return out


def basis_of(rec) -> dict:
    out = {}
    for role, part in spec.BASIS[rec["kind"]].items():
        if part == "sign_out" and rec["rot_out"] == 1:
            continue
        out[role] = part
    return out


def parts_of(arrays, group) -> dict:
    seen = {}
    for fname, (_, dtype, _) in sorted(arrays.items()):
        part, _, _ = spec.file_part(fname, group)
        seen.setdefault(part, {"dtype": dtype, "meaning": spec.MEANING[part]})
    return seen


# ---- A8 expected outputs ----

A8_REQUIRED_CHECKS = ("section 9.2", "signed-int8 XOR lowering", "acc fits the int32", "unquantized product")


def require_a8_checks(checks: CrossChecks, mat: str) -> None:
    done = [c["check"] for c in checks.items if c["tensor"] == mat and c["check"].startswith("A8:")]
    missing = [r for r in A8_REQUIRED_CHECKS if not any(r in d for d in done)]
    if missing:
        raise SystemExit(f"MISMATCH {mat}: A8 confirmations not run: {missing}")


STEP_ITEMS = (("acc", "i32"), ("numerator", "i64"), ("y_tilde", "f32"), ("y", "f32"), ("y", "bf16"),
              ("y_9_2", "f32"))
ACT_ITEMS = (("x_rotated", "f32"), ("a", "i8"), ("sum_a_seg128", "i32"))
DENSE_ITEMS = (("x", "bf16"),) + ACT_ITEMS + STEP_ITEMS


def put_quant(emit, quant):
    emit("x_rotated", "f32", quant["x_rotated"])
    emit("a", "i8", quant["a"])
    emit("sum_a_seg128", "i32", quant["sum_a_seg"])


def put_step(emit, st):
    for item, dtype in STEP_ITEMS:
        emit(item, dtype, st["y_bf16"] if (item, dtype) == ("y", "bf16") else st[item])


def a8_put(files, group, item, dtype, arr):
    fname = spec.golden_name(group, item, dtype)
    if fname in files:
        raise ValueError(f"{fname} produced twice")
    files[fname] = (np.ascontiguousarray(arr), dtype, item)


def _ulp_dist(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum IEEE-754 float32 ULP distance, handling sign changes across zero."""
    def ordered(x: np.ndarray) -> np.ndarray:
        i = np.ascontiguousarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, (1 << 31) - i, i)
    return int(np.abs(ordered(a) - ordered(b)).max())


def a8_step_checks(checks, mat, rec, st, quant, stored, x32, orig, c99, neg_in, neg_out) -> tuple:
    dev = A8.rel_dev(st["y_9_2"], st["y"])
    checks.add(mat, "A8: section 9.2 (bf16 hi/lo) against section 9.3 (exact integers)", dev < 2.0 ** -14,
               f"max relative difference {dev:.2e}")
    a64 = quant["a"].astype(np.int64)
    acc_s8 = (stored.astype(np.uint8) ^ 0x80).view(np.int8).astype(np.int64) @ a64
    if rec["kind"] == "packed":
        want = 256 * acc_s8 - (spec.CODE_CENTRE256[rec["code"]] - 32768) * quant["sum_a"]
        how = "packed: 256*acc' - (c256 - 32768)*sum_a"
    else:
        want = acc_s8
        how = "plain8: acc' itself"
    if np.array_equal(st["numerator"], want):
        result = "identical integers"
    else:
        bad = np.flatnonzero(st["numerator"] != want)
        r = int(bad[0])
        result = (f"{bad.size} of {want.size} integers differ, the first at row {r}: "
                  f"numerator {int(st['numerator'][r])} != {int(want[r])}")
    checks.add(mat, f"A8: integer form under the signed-int8 XOR lowering of section 9.3 ({how}, with "
                    f"acc' = sum_j a_j * i8(stored[r,j] ^ 0x80))", result == "identical integers", result)
    checks.add(mat, "A8: acc fits the int32 the file format promises",
               st["acc"].dtype == np.int32 and int(np.abs(st["acc"].astype(np.int64)).max()) <= 2 ** 31 - 1,
               "acc int32")
    y_ref = orig.astype(np.float64) @ x32.astype(np.float64)
    err = float(np.linalg.norm(st["y"].astype(np.float64) - y_ref) / np.linalg.norm(y_ref))
    checks.add(mat, "A8: y against the unquantized product W x", err < 0.05, f"relative RMS error {err:.2e}")
    b = rec["rot_in"]
    if b > 1:
        xr_dense = (c99.hadamard(b) @ (x32.astype(np.float64) * A8.signs(neg_in))).astype(np.float32)
        t = (xr_dense.astype(np.float64) * np.float64(quant["s"])).astype(np.float32)
        ulps = _ulp_dist(xr_dense, quant["x_rotated"])
        checks.add(mat, "A8: input rotation by butterflies against the dense Hadamard product",
                   np.array_equal(np.clip(np.rint(t), -127, 127).astype(np.int8), quant["a"]),
                   f"identical int8 activations; x~ within {ulps} ulps")
    if rec["rot_out"] > 1:
        y_dense = c99.unrotate_direct(st["y_tilde"][:, None], None, 1, neg_out, rec["rot_out"], 0)[:, 0]
        ulps = _ulp_dist(y_dense, st["y"])
        checks.add(mat, "A8: output rotation by butterflies against the dense Hadamard product", ulps <= 2,
                   f"y within {ulps} ulps")
    return dev, err


def a8_moe(fq, C, c99, checks, case, layer, experts) -> tuple:
    T = fq.tensors
    gu = {e: f"{layer}mlp.experts.{e}.gate_up" for e in experts}
    dn = {e: f"{layer}mlp.experts.{e}.down" for e in experts}
    sign_in = {T[n]["sign_in"] for n in gu.values()}
    if len(sign_in) != 1:
        raise SystemExit(f"{case}: the gate_up matrices must share one input sign record")
    sname = sign_in.pop()
    K = T[gu[experts[0]]]["shape"][1]
    if any(T[n]["rot_in"] != K or T[n]["shape"][1] != K for n in gu.values()):
        raise SystemExit(f"{case}: every gate_up must have rot_in equal to its width")
    neg_in = signs_of_part(fq, sname, "bits", T[sname]["n"], C, c99, checks)[0]
    files = {}

    def put(scope, item, dtype, arr):
        a8_put(files, f"a8__{case}__{scope}", item, dtype, arr)

    x_bits = A8.token_activation(K)
    shared = A8.quantize(A8.bf16_to_f32(x_bits), neg_in, K)
    put("shared", "x", "bf16", x_bits)
    put("shared", "x_rotated", "f32", shared["x_rotated"])
    put("shared", "a", "i8", shared["a"])
    put("shared", "sum_a_seg128", "i32", shared["sum_a_seg"])
    g = lambda scope: f"a8__{case}__{scope}"
    info = {
        "description": f"One token, one input rotation and one int8 activation, multiplied by the gate_up of "
                       f"routed experts {experts} of layer {layer.split('.')[-2]} in a single grouped dispatch "
                       "(they share the input sign record), then each expert's SwiGLU activation and its down "
                       "projection with the expert's own input rotation.",
        "route": "FORMAT.md 9.2 and 9.3, A8. amax over the whole rotated vector. fp64, rounded once.",
        "formula": A8.FORMULA,
        "tolerance": A8.TOLERANCE,
        "activation": "shared.x.bf16.bin by formula: x_j = bf16(fl32(0.5 sin(0.37 j + 0.125) + "
                      "0.25 cos(0.91 j + 0.5) + 0.125 sin(2.3 j + 0.25))); the stored bits are the authority",
        "activation_function": "SwiGLU (the checkpoint's config has hidden_act = silu): gate = rows 0..I-1 and "
                               "up = rows I..2I-1 of the bf16 gate_up output (FORMAT.md 8.2); "
                               "z = bf16(fl32(gate * sigmoid(gate) * up)) with the product in fp64",
        "shared": {"input_sign_record": sname, "K": K, "rot_in": K, "amax": A8.f32_json(shared["amax"]),
                   "s": A8.f32_json(shared["s"]), "scale_f32": A8.f32_json(shared["scale"]),
                   "sum_a": shared["sum_a"],
                   "files": {f"{item}.{dtype}": spec.golden_name(g("shared"), item, dtype)
                             for item, dtype in (("x", "bf16"),) + ACT_ITEMS}},
        "experts": {},
    }
    for e in experts:
        z, info["experts"][str(e)] = None, {}
        for part_name, mat in (("gate_up", gu[e]), ("down", dn[e])):
            rec = T[mat]
            stored, wt, orig = fq.decode(mat)
            srow32 = C.f16_bits_to_f32(fq.part(mat, "s_row").view("<u2"))
            neg_out = signs_of_part(fq, mat, "out_signs", rec["shape"][0], C, c99, checks)[0]
            scope, group = f"e{e}.{part_name}", g(f"e{e}.{part_name}")

            def emit(item, dtype, arr, scope=scope):
                put(scope, item, dtype, arr)

            if part_name == "gate_up":
                quant, x32, neg_step = shared, shared["x"], neg_in
                input_file = spec.golden_name(g("shared"), "x", "bf16")
            else:
                z_bits = A8.bf16_bits(z)
                x32 = A8.bf16_to_f32(z_bits)
                neg_step = signs_of_part(fq, rec["sign_in"], "bits", T[rec["sign_in"]]["n"], C, c99, checks)[0]
                quant = A8.quantize(x32, neg_step, rec["rot_in"])
                put(scope, "in", "bf16", z_bits)
                put_quant(emit, quant)
                input_file = spec.golden_name(group, "in", "bf16")
            own = ((("in", "bf16"),) + ACT_ITEMS) if part_name == "down" else ()
            st = A8.step(mat, rec, stored, wt, srow32, neg_out, quant)
            dev, err = a8_step_checks(checks, mat, rec, st, quant, stored, x32, orig, c99, neg_step, neg_out)
            require_a8_checks(checks, mat)
            put_step(emit, st)
            info["experts"][str(e)][part_name] = {
                "tensor": mat, "kind": rec["kind"], "code": rec.get("code"), "shape": rec["shape"],
                "centre": rec.get("centre"), "c256": spec.CODE_CENTRE256.get(rec.get("code")),
                "unit": rec.get("unit"), "rot_in": rec["rot_in"], "rot_out": rec["rot_out"],
                "sign_in": rec["sign_in"], "N": rec["shape"][0], "input": input_file,
                "amax": A8.f32_json(quant["amax"]), "s": A8.f32_json(quant["s"]),
                "scale_f32": A8.f32_json(quant["scale"]), "sum_a": quant["sum_a"],
                "route_9_2_max_rel_dev": dev, "unquantized_rel_rms_error": err,
                "files": {f"{item}.{dtype}": spec.golden_name(group, item, dtype)
                          for item, dtype in own + STEP_ITEMS},
            }
            if part_name == "gate_up":
                z = A8.swiglu(st["y"], rec["shape"][0] // 2)
    return files, info


def a8_dense(fq, C, c99, checks, case, name) -> tuple:
    T, rec = fq.tensors, fq.tensors[name]
    K = rec["shape"][1]
    if rec["rot_in"] != K:
        raise SystemExit(f"{case}: {name} has rot_in {rec['rot_in']} for width {K}")
    neg_in = signs_of_part(fq, rec["sign_in"], "bits", T[rec["sign_in"]]["n"], C, c99, checks)[0]
    neg_out = signs_of_part(fq, name, "out_signs", rec["shape"][0], C, c99, checks)[0]
    files = {}

    def put(item, dtype, arr):
        a8_put(files, f"a8__{case}", item, dtype, arr)

    x_bits = A8.positive_activation(neg_in, K)
    quant = A8.quantize(A8.bf16_to_f32(x_bits), neg_in, K)
    if quant["sum_a"] == 0 or not (quant["a"] > 0).all():
        raise SystemExit(f"{case}: the activation was built to have a positive int8 sum")
    stored, wt, orig = fq.decode(name)
    srow32 = C.f16_bits_to_f32(fq.part(name, "s_row").view("<u2"))
    st = A8.step(name, rec, stored, wt, srow32, neg_out, quant)
    dev, err = a8_step_checks(checks, name, rec, st, quant, stored, quant["x"], orig, c99, neg_in, neg_out)
    require_a8_checks(checks, name)
    put("x", "bf16", x_bits)
    put_quant(put, quant)
    put_step(put, st)
    step_info = {
        "tensor": name, "kind": rec["kind"], "code": rec.get("code"), "shape": rec["shape"],
        "centre": rec.get("centre"), "c256": spec.CODE_CENTRE256.get(rec.get("code")), "unit": rec.get("unit"),
        "rot_in": rec["rot_in"], "rot_out": rec["rot_out"], "sign_in": rec["sign_in"], "K": K, "N": rec["shape"][0],
        "amax": A8.f32_json(quant["amax"]), "s": A8.f32_json(quant["s"]), "scale_f32": A8.f32_json(quant["scale"]),
        "sum_a": quant["sum_a"],
        "route_9_2_max_rel_dev": dev, "unquantized_rel_rms_error": err,
        "files": {f"{item}.{dtype}": spec.golden_name(f"a8__{case}", item, dtype) for item, dtype in DENSE_ITEMS},
    }
    info = {
        "description": f"{name}: a plain8 matrix with rot_in {K}, multiplied with an activation built so that "
                       "every rotated coordinate is positive: sum(a) is far from zero and the "
                       "128 * sum(a) term of section 9.3 matters.",
        "route": "FORMAT.md 9.2 and 9.3, A8. amax over the whole rotated vector. fp64, rounded once.",
        "formula": A8.FORMULA, "tolerance": A8.TOLERANCE,
        "activation": "x.bf16.bin by construction: x = bf16(fl32(R^-1(t))) with t_j = 1 + 0.5 sin(0.13 j + 0.375) "
                      "and R^-1(t) = sigma_in * had_K(t); the stored bits are the authority",
        "step": step_info,
    }
    return files, info


A8_CASES = ("moe_l0_experts_0_160", "dense_l0_out_proj")


def a8_case(fq, C, c99, checks, case) -> tuple:
    if case == "moe_l0_experts_0_160":
        return a8_moe(fq, C, c99, checks, case, spec.LAYER_LINEAR, [0, 160])
    if case == "dense_l0_out_proj":
        return a8_dense(fq, C, c99, checks, case, spec.LAYER_LINEAR + "linear_attn.out_proj.weight")
    raise KeyError(f"unknown A8 case {case!r}")


# ---- main ----

def _require_path(arg: str | None, env_key: str, flag: str) -> Path:
    val = arg or os.environ.get(env_key)
    if not val:
        raise SystemExit(f"missing {flag}: pass {flag} DIR or set {env_key}")
    return Path(val).expanduser().resolve()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate the FITQ golden oracle directory with the upstream reader.")
    ap.add_argument("--model-dir", help="FITQ checkpoint folder (default: $FITQ_MODEL_DIR)")
    ap.add_argument("--upstream-fitq", help="clean Morrowmake/fitq clone at pinned commit (default: $FITQ_UPSTREAM_DIR)")
    ap.add_argument("--out-dir", help="output oracle directory for FITQ_GOLDEN_DIR (default: $FITQ_GOLDEN_DIR)")
    a = ap.parse_args(argv)

    t_start = time.time()
    model_dir = _require_path(a.model_dir, "FITQ_MODEL_DIR", "--model-dir")
    upstream_dir = _require_path(a.upstream_fitq, "FITQ_UPSTREAM_DIR", "--upstream-fitq")
    out_dir = _require_path(a.out_dir, "FITQ_GOLDEN_DIR", "--out-dir")
    for parent, label in ((REPO_ROOT, "repository"), (upstream_dir, "--upstream-fitq"), (model_dir, "--model-dir")):
        if out_dir == parent or parent in out_dir.parents:
            raise SystemExit(f"--out-dir ({out_dir}) must lie outside {label} ({parent})")

    fitq_read, C, c99 = load_oracle(upstream_dir)
    model_file = spec.model_file(model_dir)
    if not model_file.is_file():
        raise SystemExit(f"{model_file} not found: pass --model-dir DIR or set FITQ_MODEL_DIR")
    if model_file.stat().st_size != spec.MODEL_BYTES:
        raise SystemExit(f"{model_file} is {model_file.stat().st_size} bytes, want {spec.MODEL_BYTES}")

    golden_dir = out_dir / "golden"
    fixture_dir = out_dir / "fixtures"
    manifest_path = out_dir / "manifest.json"
    if golden_dir.exists() and any(golden_dir.iterdir()):
        if not manifest_path.is_file():
            raise SystemExit(f"{golden_dir} is non-empty without {manifest_path}; refusing to overwrite")
        try:
            prev_fmt = json.loads(manifest_path.read_text(encoding="utf-8")).get("format")
        except (OSError, ValueError) as exc:
            raise SystemExit(f"{manifest_path}: unreadable existing manifest ({exc})") from exc
        if prev_fmt != spec.MANIFEST_FORMAT:
            raise SystemExit(f"{out_dir} is not an existing FITQ golden directory (format={prev_fmt!r}); refusing to overwrite")

    timing, checks = {}, CrossChecks()
    t = time.time()
    fq = fitq_read.FitqFile(str(model_dir))
    if fq.weights_sha256 != spec.MODEL_WEIGHTS_SHA256:
        raise SystemExit(f"{model_file}: weights_sha256 {fq.weights_sha256} != {spec.MODEL_WEIGHTS_SHA256}")
    timing["oracle_open_s"] = time.time() - t
    print(f"oracle open OK: {fq.size} bytes, H = {fq.H}, {len(fq.tensors)} tensors, {len(fq.source_files)} "
          f"source files, all checks passed in {timing['oracle_open_s']:.1f} s", flush=True)

    golden_dir.mkdir(parents=True, exist_ok=True)
    for old in golden_dir.iterdir():
        if old.suffix == ".bin" and old.is_file() and not old.is_symlink():
            old.unlink()
    fixture_dir.mkdir(parents=True, exist_ok=True)
    T, w, tensors = fq.tensors, GoldenWriter(golden_dir), {}

    t = time.time()
    for name, rows in spec.select_tensors(T):
        rec = T[name]
        arrays = golden_arrays(fq, name, rows, C, c99, checks)
        entry = {k: rec[k] for k in spec.RECORD_KEYS if k in rec}
        segs = spec.segments(rows, rec)
        entry.update({"kind": rec["kind"], "shape": rec["shape"], "file_group": name,
                      "rows": rows if rows == spec.ALL else list(rows), "basis": basis_of(rec),
                      "parts": parts_of(arrays, name), "files": sorted(arrays)})
        if segs is not None:
            entry["segments"] = segs
        if rec["kind"] == "packed" and rows != spec.ALL:
            entry["tile_rows"] = sorted({r // 16 for r in rows})
        for fname, (arr, dtype, rr) in arrays.items():
            w.put(name, fname, dtype, arr, rr, spec.MEANING[spec.file_part(fname, name)[0]])
        entry["fitq_golden"] = fq.summary(name, diag=False)
        tensors[name] = entry
    timing["tensors_s"] = time.time() - t

    t = time.time()
    a8_cases = {}
    for case in A8_CASES:
        files, info = a8_case(fq, C, c99, checks, case)
        for fname, (arr, dtype, item) in sorted(files.items()):
            w.put(case, fname, dtype, arr, None, A8.ITEMS[item])
        info["files"] = sorted(files)
        a8_cases[case] = info
    timing["a8_s"] = time.time() - t

    t = time.time()
    fixture_path = fixture_dir / f"{FX.FIXTURE}.fitq"
    construction = FX.build(fixture_path)
    fqx = fitq_read.FitqFile(str(fixture_path))
    fx_tensors = {}
    for name in sorted(fqx.tensors):
        rec = fqx.tensors[name]
        group = f"fixture_{FX.FIXTURE}.{name}"
        arrays = golden_arrays(fqx, name, spec.ALL, C, c99, checks, group=group)
        entry = {k: rec[k] for k in spec.RECORD_KEYS if k in rec}
        entry.update({"kind": rec["kind"], "shape": rec["shape"], "file_group": group, "rows": spec.ALL,
                      "basis": basis_of(rec), "parts": parts_of(arrays, group), "files": sorted(arrays),
                      "fitq_golden": fqx.summary(name, diag=False)})
        for fname, (arr, dtype, rr) in arrays.items():
            w.put(f"fixtures.{FX.FIXTURE}:{name}", fname, dtype, arr, rr,
                  spec.MEANING[spec.file_part(fname, group)[0]])
        fx_tensors[name] = entry
    fixture = {"path": f"fixtures/{FX.FIXTURE}.fitq", "bytes": fixture_path.stat().st_size,
               "sha256": spec.sha256_file(fixture_path), "construction": construction,
               "records": spec.header_records(fixture_path, sorted(fqx.tensors)), "tensors": fx_tensors}
    timing["fixture_s"] = time.time() - t

    file_groups = {name: name for name in tensors}
    file_groups.update({f"fixtures.{FX.FIXTURE}:{n}": t["file_group"] for n, t in fx_tensors.items()})
    for fname, ent in w.files.items():
        ent["rule"] = (spec.tolerance_rule("a8", fname) if ent["owner"] in a8_cases
                       else spec.tolerance_rule("tensor", fname, file_groups[ent["owner"]]))

    names = sorted(tensors)
    records = spec.header_records(model_file, names)
    records["source"] = spec.model_source()
    (out_dir / "header_records.json").write_text(spec.canonical_json(records), encoding="utf-8")
    text = fq.text.decode("latin-1")
    spans = fitq_read.object_spans(text, fitq_read.object_spans(text, 0)["tensors"][0])
    for name in names:
        if text[slice(*spans[name])] != records["tensors"][name]["raw_json"]:
            raise SystemExit(f"raw_json of {name} differs from the oracle's header span")
    if fq.weights_sha256 != records["meta"]["weights_sha256"]:
        raise SystemExit("weights_sha256 computed here differs from the oracle's")

    total = sum(f["bytes"] for f in w.files.values())
    manifest = {
        "format": spec.MANIFEST_FORMAT,
        "note": "Golden values of selected tensors of the real FITQ checkpoint, of a synthetic edge fixture, and "
                "the expected outputs of the A8 route, decoded by the upstream reference reader (the oracle) and "
                "confirmed by a second decoder (fitq_c99.py). Each file under golden/ is one raw little-endian "
                "array without a header; `dtype`, `itemsize`, `shape`, `row_range` and `rule` are listed per file in "
                "`files`. No machine path is recorded: the model is identified by repository, revision, bytes, and "
                "SHA-256.",
        "model": {**spec.model_source(), "weights_sha256": records["meta"]["weights_sha256"],
                  "signature": records["meta"]["signature"]},
        "oracle": {"repo": spec.UPSTREAM_REPO, "commit": spec.UPSTREAM_COMMIT, "path": "reader2",
                   "python": sys.version.split()[0], "numpy": np.__version__},
        "dtypes": spec.DTYPES, "tolerance": spec.TOLERANCE,
        "selection": {
            "rule": spec.selection_rule(),
            "rows": "a tensor's `rows` ('all', or the ascending list of the record rows it keeps) says what is "
                    "golden; every row-major file holds exactly those rows in that order",
            "segments": "when a tensor's row-major parts would exceed one file of 4,194,304 bytes, every "
                        "row-major part is split the same way (`segments`: inclusive [lo, hi] ranges covering "
                        "`rows`), and each file is named <part>.r<lo>-<hi>.<dtype>.bin with that `row_range`",
            "basis": "`basis` names the part (see `parts`) that holds each form of a tensor; exact, int8row, "
                     "packedrow and signs records are stored in the original basis (FORMAT.md 5), so they have "
                     "no rotated form",
            "fitq_golden": "the oracle's digest of the WHOLE tensor in its fitq-golden/1 spelling: "
                           "rotated_f32_sha256, values_f32_sha256, neg_sha256 and raw_sha256 are bit-exact "
                           "targets for the complete tensor; orig_f32_sha256 and first16_orig follow the 7.4 "
                           "tolerance",
        },
        "tensors": tensors,
        "fixtures": {FX.FIXTURE: fixture},
        "a8_cases": a8_cases,
        "file_sha256": {fname: f["sha256"] for fname, f in sorted(w.files.items())},
        "files": dict(sorted(w.files.items())),
        "totals": {"files": len(w.files), "bytes": total,
                   "tensors": len(tensors), "fixture_tensors": len(fx_tensors), "a8_cases": len(a8_cases)},
    }
    manifest_path.write_text(spec.canonical_json(manifest), encoding="utf-8")
    (out_dir / "upstream_expected.json").write_text(spec.canonical_json(spec.upstream_expected(manifest, records)),
                                                    encoding="utf-8")
    (fixture_dir / f"{FX.FIXTURE}_EXPECTED.json").write_text(spec.canonical_json(FX.official_expectations(fqx)),
                                                             encoding="utf-8")
    timing["total_s"] = time.time() - t_start
    t_ = manifest["totals"]
    print(f"wrote {t_['files']} golden files, {total} bytes ({total / 1e6:.1f} MB): {t_['tensors']} model tensors, "
          f"{t_['fixture_tensors']} fixture tensors, {t_['a8_cases']} A8 cases; {len(checks.items)} cross-checks "
          f"passed; manifest.json {manifest_path.stat().st_size} bytes; oracle open "
          f"{timing['oracle_open_s']:.1f} s, tensors {timing['tensors_s']:.1f} s, A8 {timing['a8_s']:.1f} s, "
          f"fixture {timing['fixture_s']:.1f} s, total {timing['total_s']:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
