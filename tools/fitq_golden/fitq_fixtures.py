"""Synthetic edge fixtures: small FITQ files built here, decoded by the oracle and by the C99 transcription.

`fixtures/edge.fitq` exercises non-default unit, small Hadamard blocks, an unrotated trellis
matrix, and packedrow rows made of one 256-value piece plus a 160-value tail piece in all seven codes.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

import fitq_golden_spec as spec

FIXTURE = "edge"
SEED = 0x12345678
UNIT_TENTH = 0.10000000149011612
D = 416
ROW_STRIDE = 8
SPLIT_KC = {"t3p5": 6, "t4": 8, "t5": 8, "t6": 8}


def xorshift32(seed: int):
    """FORMAT.md 6.8 generator: x ^= x << 13; x ^= x >> 17; x ^= x << 5; output x."""
    x = seed
    while True:
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        yield x


def take(gen, n: int) -> list:
    return [next(gen) for _ in range(n)]


def zero_pad(w: list, code: str, nvals: int) -> list:
    """Zero unused pad bits of a ring of nvals values (FORMAT.md 5.6, 6.3)."""
    steps = nvals // 4
    if code in SPLIT_KC:
        wc, bits = -(-(steps * SPLIT_KC[code]) // 32), steps * SPLIT_KC[code]
        pad = 32 * wc - bits
        if pad:
            w[wc - 1] &= 0xFFFFFFFF << pad
    else:
        nw, bits = -(-(steps * spec.CODE_KS[code]) // 32), steps * spec.CODE_KS[code]
        pad = 32 * nw - bits
        if pad:
            w[nw - 1] &= 0xFFFFFFFF << pad
    return w


def u32(words: list) -> bytes:
    return b"".join(struct.pack("<I", x & 0xFFFFFFFF) for x in words)


def fp16_scales(n: int) -> bytes:
    """fp16 bits of 1 + r / 8 for r < n: finite, non-zero, exactly representable."""
    return np.array([1.0 + r / 8 for r in range(n)], dtype="<f2").tobytes()


def sign_bits(gen, n: int) -> bytes:
    """n sign bits packed per section 5.5, with high unused bits of the last word zeroed."""
    w = take(gen, (n + 31) // 32)
    if n % 32:
        w[-1] &= (1 << (n % 32)) - 1
    return u32(w)


def definitions() -> dict:
    d = {
        "edge.in.matrix_t3_unit": ("signs", {"n": 64, "block": 64}),
        "edge.in.matrix_t6_unit": ("signs", {"n": 32, "block": 32}),
        "edge.matrix_t3_unit": ("packed", {"code": "t3", "shape": [32, 64], "rot_in": 64, "rot_out": 32,
                                            "sign_in": "edge.in.matrix_t3_unit", "unit": 0.0625}),
        "edge.matrix_t4_unrotated": ("packed", {"code": "t4", "shape": [16, 16], "rot_in": 1, "rot_out": 1,
                                                 "sign_in": None, "unit": UNIT_TENTH}),
        "edge.matrix_t6_unit": ("packed", {"code": "t6", "shape": [48, 32], "rot_in": 32, "rot_out": 16,
                                            "sign_in": "edge.in.matrix_t6_unit", "unit": 0.203125}),
    }
    for code in sorted(spec.CODE_WORDS):
        d[f"edge.rows_{code}_d{D}"] = ("packedrow", {"code": code, "shape": [ROW_STRIDE, D], "unit": UNIT_TENTH})
    for kind, p in d.values():
        if kind != "signs" and float(np.float32(p["unit"])) != p["unit"]:
            raise ValueError(f"unit {p['unit']!r} is not exactly an fp32 value")
    return d


def build(path: Path) -> dict:
    """Write the fixture to `path` and return its construction record."""
    gen = xorshift32(SEED)
    tensors, payload, construction = {}, {}, {"records": {}}
    for name in sorted(definitions()):
        kind, p = definitions()[name]
        code = p.get("code")
        common = {"kind": kind, "layer": -1, "role": {"packed": "mlp", "packedrow": "table"}.get(kind, "signs")}
        c = {"kind": kind, "code": code}
        if kind == "signs":
            rec = {**common, "shape": [p["n"]], "n": p["n"], "block": p["block"]}
            payload[name] = {"bits": sign_bits(gen, p["n"])}
            c.update(shape=rec["shape"], n=p["n"], block=p["block"])
        elif kind == "packed":
            N, K = p["shape"]
            W = spec.CODE_WORDS[code]
            ntiles = (N // 16) * (K // 16)
            w = take(gen, ntiles * W)
            if name == "edge.matrix_t6_unit":
                w[:W] = [0] * W
            parts = {"streams": u32(w), "s_row": fp16_scales(N)}
            if p["rot_out"] > 1:
                parts["out_signs"] = sign_bits(gen, N)
            rec = {**common, "shape": [N, K], "code": code, "effort": "fixture",
                   "unit": p["unit"], "centre": spec.CODE_CENTRE256[code] / 256.0,
                   "L": spec.CODE_L[code], "kS": spec.CODE_KS[code], "V": 4,
                   "rot_in": p["rot_in"], "rot_out": p["rot_out"], "sign_in": p["sign_in"]}
            payload[name] = parts
            S = ntiles * W
            c.update(shape=[N, K], rot_in=p["rot_in"], rot_out=p["rot_out"], sign_in=p["sign_in"],
                     unit=p["unit"], centre=rec["centre"], stream_words=S,
                     zero_tile="(0, 0)" if name == "edge.matrix_t6_unit" else None)
        else:
            R, d = p["shape"]
            S, W = spec.row_words(d, code), spec.CODE_WORDS[code]
            rows = []
            for r in range(R):
                w = take(gen, S)
                rows.append([0] * S if r == 0 else w[:W] + zero_pad(w[W:], code, d - 256))
            rec = {**common, "shape": [R, d], "code": code, "effort": "fixture",
                   "unit": p["unit"], "centre": spec.CODE_CENTRE256[code] / 256.0,
                   "L": spec.CODE_L[code], "kS": spec.CODE_KS[code], "V": 4}
            payload[name] = {"scale": fp16_scales(R), "streams": u32([x for row in rows for x in row])}
            nfull, tail = divmod(d, 256)
            c.update(shape=[R, d], unit=p["unit"], centre=rec["centre"], full_pieces=nfull, tail_values=tail,
                     words_per_row=S, tail_words=-(-(tail // 4 * spec.CODE_KS[code]) // 32),
                     pad_bits_zeroed="tail" if tail else None, zero_row=0)
        tensors[name] = rec
        construction["records"][name] = c
    end, first = 0, True
    for name in sorted(tensors):
        rec = tensors[name]
        rec["parts"] = {}
        for pn in sorted(payload[name]):
            data = payload[name][pn]
            off = 0 if first else (end + 63) // 64 * 64
            first = False
            rec["parts"][pn] = [off, len(data)]
            end = off + len(data)
    body = bytearray(end)
    for name in sorted(tensors):
        for pn, (off, n) in tensors[name]["parts"].items():
            body[off:off + n] = payload[name][pn]
    sha = {name: hashlib.sha256(b"".join(payload[name][pn] for pn in sorted(payload[name]))).hexdigest()
           for name in sorted(tensors)}

    def canon(obj) -> str:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

    meta = {"golden": "tqllm fitq-oracle synthetic edge fixture: non-default unit, small Hadamard "
                      "blocks, an unrotated trellis matrix, packedrow rows of 256 + 160 values in every code "
                      "type; pseudo-random streams",
            "names": {"embedding": "edge.embed_tokens", "experts": "edge.experts", "head": "edge.lm_head",
                      "layers": "edge.layers."},
            "partial": None, "snapshot": "1.0",
            "tensor_sha256": sha, "weights_sha256": "", "signature": "0" * 64}
    header = {"format": "FITQ", "meta": meta, "tensors": tensors, "version": 1}
    meta["weights_sha256"] = hashlib.sha256(canon({"tensor_sha256": sha, "tensors": tensors}).encode()).hexdigest()
    text = canon(header).encode("ascii")
    meta["signature"] = hashlib.sha256(text).hexdigest()
    text = canon(header).encode("ascii")
    H = -(-(len(text) + 16) // 64) * 64 - 16
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = b"FITQ" + struct.pack("<I", 1) + struct.pack("<Q", H)
    path.write_bytes(prefix + text + b" " * (H - len(text)) + bytes(body))
    construction.update(
        generator=f"xorshift32 started at {SEED:#010x} (x ^= x << 13; x ^= x >> 17; x ^= x << 5; output x): the "
                  "stream words of every record in code-point order of record names, the output signs of a "
                  "matrix right after its streams",
        row_scales="fp16 value of 1 + r / 8 for row r: finite, non-zero, exactly representable",
        zero="tile (0, 0) of edge.matrix_t6_unit and row 0 of every edge.rows_* record are all-zero: an all-zero "
             "ring decodes to q == 0 (FORMAT.md 6.2, 6.3)",
        units="units are exactly representable in fp32 (section 5.1); 0.10000000149011612 is the fp32 value "
              "nearest to 0.1, so a header writer that stored 0.1 would be refused",
        header_form="canonical JSON of section 3.2 as Python's json.dumps(sort_keys=True, separators=(',', ':')) "
                    "writes it; signature and weights_sha256 over the header bytes as stored",
    )
    return construction


def official_expectations(fq) -> dict:
    """Fixture as a `fitq-golden/1` expectations file for upstream reader2/fitq_golden.py --check."""
    return {"format": "fitq-golden/1",
            "files": {f"{FIXTURE}.fitq": fq.golden_entry()}}
