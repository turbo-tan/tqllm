"""What the FITQ goldens cover, and how a FITQ header is read. Standard library only.

Shared by make_golden.py so header parsing and selection rules live in one place.
Everything here follows FORMAT.md sections 3-9 of Morrowmake/fitq at the pinned
commit; no weight value is decoded in this module.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

UPSTREAM_REPO = "https://github.com/Morrowmake/fitq"
UPSTREAM_COMMIT = "b2f7e38d469f0c1752982ed5d3cee2c77318778f"
MODEL_REPO = "needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw"
MODEL_NAME = MODEL_REPO.split("/")[-1]
MODEL_REVISION = "f95562f7a7fd7381e006d26960396bc09fdd8cde"
MODEL_SHA256 = "ef91c387f3003f36cdcaab18b8b9fbcbb5e8ffcf02da825b2d0b9f2c6a135955"
MODEL_WEIGHTS_SHA256 = "9a1f14674c343f6890ce5dd451fd6837e11181b5076f1fd68d2943d6a237b525"
MODEL_BYTES = 30174578560
MODEL_FILE_NAME = "model.fitq"
UPSTREAM_EXPECTED_KEY = MODEL_NAME
MANIFEST_FORMAT = "tqllm-fitq-golden-manifest/2"
ALL = "all"


def model_file(model_dir: Path) -> Path:
    return Path(model_dir) / MODEL_FILE_NAME


# ---- selection rules written into manifest.json ----
LAYER_LINEAR = "model.language_model.layers.0."       # linear-attention layer
LAYER_ATTENTION = "model.language_model.layers.11."   # full-attention layer (self_attn)
LAYER_LATER = "model.language_model.layers.20."       # later layer whose out_proj is t6, rot_in 4096
EDGE_ROWS = 128                                       # sliced tensors keep first and last 128 rows
LM_HEAD_ROWS = [(0, 255), (65520, 65551)]             # start of vocab and a high block
EMBED_TOKEN_IDS = [0, 1, 11, 220, 9707, 248044, 248046, 248319]
PLE_ROWS = [(0, 3), (625014, 625014), (1250025, 1250027)]
PLE_LAST_SHARD_ROWS = [(0, 3), (625014, 625014), (1250024, 1250027)]
IN_PROJ_INTERIOR = [(1920, 2175), (3968, 4223)]       # straddle rows 2048 and 4096 of in_proj_qkv
OUT_PROJ_INTERIOR = [(896, 1151)]                     # straddles row 1024 of out_proj
FILE_LIMIT = 1 << 22                                  # 4,194,304 bytes max per golden file


def rows_of(*ranges) -> list:
    """Sorted row indices of inclusive ranges [(lo, hi), ...]."""
    out = set()
    for lo, hi in ranges:
        out.update(range(lo, hi + 1))
    return sorted(out)


def edge_rows(n: int, *interior: tuple) -> list:
    """First and last EDGE_ROWS rows of an n-row record, plus interior inclusive ranges."""
    return rows_of((0, EDGE_ROWS - 1), (n - EDGE_ROWS, n - 1), *interior)


def select_tensors(T: dict) -> list:
    """Selection as (name, rows) pairs; rows is ALL or a sorted list of record rows.
    Every record appears once: matrices of one input group share a signs record (FORMAT.md 7.3)."""
    def rows(name, *interior):
        return (name, edge_rows(T[name]["shape"][0], *interior))

    sel = [(LAYER_LINEAR + "mlp.experts.0.gate_up", ALL),
           (LAYER_LINEAR + "mlp.experts.0.down", ALL)]
    sel += [rows(LAYER_LINEAR + "linear_attn.in_proj_qkv.weight", *IN_PROJ_INTERIOR),
            rows(LAYER_LINEAR + "linear_attn.out_proj.weight"),
            rows(LAYER_LINEAR + "mlp.shared_expert.gate_proj.weight"),
            rows(LAYER_LINEAR + "mlp.shared_expert.up_proj.weight"),
            rows(LAYER_LINEAR + "mlp.shared_expert.down_proj.weight"),
            rows(LAYER_ATTENTION + "self_attn.q_proj.weight"),
            rows(LAYER_ATTENTION + "self_attn.k_proj.weight"),
            rows(LAYER_ATTENTION + "self_attn.v_proj.weight"),
            rows(LAYER_ATTENTION + "self_attn.o_proj.weight"),
            rows(LAYER_ATTENTION + "self_attn.indexer.index_qk_proj.weight"),
            rows(LAYER_LATER + "linear_attn.out_proj.weight", *OUT_PROJ_INTERIOR)]
    # Every code type the routed experts use: first expert record not covered yet (code-point order).
    have = {T[n]["code"] for n, _ in sel if T[n]["role"] == "experts"}
    for code in sorted({r["code"] for r in T.values() if r["role"] == "experts"} - have):
        sel.append(rows(min(n for n in T if T[n]["role"] == "experts" and T[n]["code"] == code)))
    sel.append(("lm_head.weight", rows_of(*LM_HEAD_ROWS)))
    sel.append(("model.language_model.embed_tokens.weight", list(EMBED_TOKEN_IDS)))
    shards = [n for n in T if T[n]["role"] == "table"]
    first = min(shards)
    last = max(shards, key=lambda n: int(n.rsplit("shard_", 1)[1].split(".")[0]))
    sel.append((first, rows_of(*PLE_ROWS)))
    sel.append((last, rows_of(*PLE_LAST_SHARD_ROWS)))
    for name in sorted(T):
        if T[name]["role"] == "table_const":
            sel.append((name, ALL))
    for name, _ in list(sel):
        si = T[name].get("sign_in")
        if si is not None:
            sel.append((si, ALL))
    out, first_rows = [], {}
    for name, rws in sel:
        if name in first_rows:
            if first_rows[name] != rws:
                raise ValueError(f"{name} is selected twice with different rows")
            continue
        first_rows[name] = rws
        out.append((name, rws))
    return out


def selection_rule() -> list:
    return [
        f"layer {LAYER_LINEAR}: routed expert 0 gate_up and down, whole matrices",
        f"layer {LAYER_LINEAR}: linear_attn.in_proj_qkv (first and last {EDGE_ROWS} rows, and rows "
        f"{IN_PROJ_INTERIOR[0][0]}-{IN_PROJ_INTERIOR[0][1]} and {IN_PROJ_INTERIOR[1][0]}-"
        f"{IN_PROJ_INTERIOR[1][1]}, which straddle rows 2048 and 4096), linear_attn.out_proj, the shared "
        "expert's gate, up and down",
        f"layer {LAYER_ATTENTION} (full attention): self_attn q, k, v, o projections and indexer.index_qk_proj",
        f"layer {LAYER_LATER.split('.')[-2]}: linear_attn.out_proj, a packed matrix with rot_in 4096 (first and "
        f"last {EDGE_ROWS} rows, and rows {OUT_PROJ_INTERIOR[0][0]}-{OUT_PROJ_INTERIOR[0][1]} around the "
        "middle row 1024)",
        "one routed-expert record per code type the experts use that the above does not already cover "
        "(the first such record in code-point order)",
        f"lm_head.weight: rows {LM_HEAD_ROWS[0][0]}-{LM_HEAD_ROWS[0][1]} and {LM_HEAD_ROWS[1][0]}-"
        f"{LM_HEAD_ROWS[1][1]}",
        f"model.language_model.embed_tokens.weight: the rows of token ids {EMBED_TOKEN_IDS}",
        f"the PLE n-gram table's first shard in code-point order: rows {rows_of(*PLE_ROWS)}",
        f"the PLE n-gram table's last shard: rows {rows_of(*PLE_LAST_SHARD_ROWS)}",
        "the PLE table's three hash-constant records (exact I64), whole: the only exact dtype in the file "
        "besides BF16",
        "every signs record the selected matrices name in sign_in, whole; a record shared by several matrices "
        "of one input group (FORMAT.md 7.3) is emitted once",
    ]


# ---- files ----

DTYPES = {
    "u8": "uint8", "u16": "uint16", "u32": "uint32", "i8": "int8", "i32": "int32", "i64": "int64",
    "f16": "IEEE binary16 bits stored as uint16", "bf16": "bfloat16 bits stored as uint16",
    "f32": "float32", "raw": "raw bytes exactly as stored in the file",
}
ITEMSIZE = {"u8": 1, "u16": 2, "u32": 4, "i8": 1, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "raw": 1}
MEANING = {
    "q": "stored values q of the rotated-basis matrix, row-major [rows, K] (FORMAT.md 5.1, 6.1)",
    "u8": "stored bytes u, row-major [rows, K]; q = u - 128 (FORMAT.md 5.2, 5.3)",
    "streams": "raw `streams` words of a packed matrix: the whole part for a whole tensor; for a sliced one the "
               "tiles of the kept tile rows, each tile row left to right, each tile its code type's W words "
               "(FORMAT.md 5.1)",
    "row_streams": "raw `streams` words of the kept table rows, [rows, words per row] (FORMAT.md 5.6)",
    "s_row": "fp16 row scales of the kept rows (FORMAT.md 5.1, 5.2)",
    "s_row32": "the same row scales converted exactly to fp32 (FORMAT.md 6.6 f16_to_f32)",
    "scale": "fp16 row scales of the kept rows (FORMAT.md 5.3, 5.6)",
    "scale32": "the same row scales converted exactly to fp32 (FORMAT.md 6.6 f16_to_f32)",
    "sign_out": "output-side signs of the kept rows, +1 or -1, decoded from `out_signs` (FORMAT.md 5.5, 7.2)",
    "out_signs": "the whole `out_signs` part as stored (FORMAT.md 5.1)",
    "rotated": "rotated-basis weights in fp32, row-major [rows, K]; bit-exact (FORMAT.md 5.2, 5.3, 5.6, 6.7)",
    "orig": "original-basis weights in fp32, row-major [rows, K]; FORMAT.md 7.4, compare with the per-row rule "
            "max_j |W[r,j] - ref[r,j]| <= 2^-22 * max_j |ref[r,j]|",
    "data": "raw `data` bytes of the kept rows (FORMAT.md 5.4); the dtype is in the record",
    "values": "fp32 values of the kept rows (FORMAT.md 5.3, 5.4, 5.6); exact tensors are converted with RNE",
    "bits": "the whole `bits` part as stored (FORMAT.md 5.5)",
    "sign": "the sign vector, +1 or -1, one per coordinate (FORMAT.md 5.5)",
}
BASIS = {
    "packed": {"stored_values": "q", "stored_streams": "streams", "row_scales": "s_row32",
               "row_scales_f16": "s_row", "output_signs": "sign_out", "rotated_f32": "rotated",
               "original_f32": "orig"},
    "plain8": {"stored_values": "u8", "row_scales": "s_row32", "row_scales_f16": "s_row",
               "output_signs": "sign_out", "rotated_f32": "rotated", "original_f32": "orig"},
    "exact": {"stored_values": "data", "original_f32": "values"},
    "int8row": {"stored_values": "u8", "row_scales": "scale32", "original_f32": "values"},
    "packedrow": {"stored_values": "q", "stored_streams": "row_streams", "row_scales": "scale32",
                  "original_f32": "values"},
    "signs": {"stored_values": "sign"},
}
RECORD_KEYS = ("code", "dtype", "role", "layer", "rot_in", "rot_out", "sign_in", "unit", "centre", "effort",
               "L", "kS", "V", "n", "block")
CODE_WORDS = {"t2": 16, "t2p5": 20, "t3": 24, "t3p5": 28, "t4": 32, "t5": 40, "t6": 48}
CODE_KS = {"t2": 8, "t2p5": 10, "t3": 12, "t3p5": 14, "t4": 16, "t5": 20, "t6": 24}
CODE_CENTRE256 = {"t2": 32347, "t2p5": 32347, "t3": 32347, "t3p5": 5376, "t4": 7296, "t5": 29312, "t6": 28800}
CODE_L = {"t2": 32, "t2p5": 32, "t3": 32, "t3p5": 24, "t4": 32, "t5": 32, "t6": 32}
TOLERANCE = {
    "bit_exact": "every tensor file whose part is not `orig` (q, u8, streams, row_streams, s_row, s_row32, "
                 "scale, scale32, sign_out, out_signs, bits, sign, data, rotated, values): compare byte for byte",
    "orig": "the part `orig`, whole (orig.f32.bin) or split (orig.r<lo>-<hi>.f32.bin): FORMAT.md 7.4. The "
            "original-basis weight is derived, so readers that sum in a different order may differ on rare "
            "elements. A row W[r] conforms when max_j |W[r,j] - ref[r,j]| <= 2^-22 * max_j |ref[r,j]| with ref "
            "the golden row (an all-zero golden row must match exactly).",
    "a8_input": "A8 x.bf16.bin and in.bf16.bin: the bf16 input a step starts from: compare for equality",
    "a8_exact": "A8 acc.i32.bin, numerator.i64.bin, a.i8.bin and sum_a_seg128.i32.bin: exact integers, compare "
                "for equality",
    "a8_rotated": "A8 x_rotated.f32.bin: the reference route forms it in fp32; an fp32 evaluation may differ by "
                  "a few ulps",
    "a8_reference": "A8 y_tilde.f32.bin and y.f32.bin: an fp64 reference rounded once to fp32. An "
                    "implementation passes when max_j |y_j - ref_j| <= 2^-20 * max_j |ref_j|",
    "a8_cast": "A8 y.bf16.bin: cast from the fp32 reference. An implementation inside the a8_reference rule may "
               "differ by one bf16 ulp on an element next to a rounding boundary",
    "a8_information": "A8 y_9_2.f32.bin: information (section 9.2 as written); never a target",
}
A8_RULES = ("a8_input", "a8_exact", "a8_rotated", "a8_reference", "a8_cast", "a8_information")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def slug(name: str) -> str:
    return name.replace(".", "__")


def golden_name(group: str, part: str, dtype: str, row_range=None) -> str:
    """File name of a golden array."""
    rr = "" if row_range is None else f".r{row_range[0]}-{row_range[1]}"
    return f"{slug(group)}.{part}{rr}.{dtype}.bin"


_ROW_RANGE = re.compile(r"r(\d+)-(\d+)")


def file_part(fname: str, group: str) -> tuple:
    """(part, row range or None, dtype tag) of a golden file name."""
    bits = fname[len(slug(group)) + 1:-len(".bin")].split(".")
    dtype = bits.pop()
    row_range = None
    m = _ROW_RANGE.fullmatch(bits[-1])
    if m:
        bits.pop()
        row_range = [int(m.group(1)), int(m.group(2))]
    return ".".join(bits), row_range, dtype


def row_block(rec: dict) -> int:
    """Alignment for split row-major golden files: output rotation block of a matrix, else 1."""
    return max(16, rec["rot_out"]) if rec["kind"] in ("packed", "plain8") else 1


def segments(rows, rec: dict) -> list | None:
    """[lo, hi] record-row ranges for split row-major parts, or None when one file holds all rows."""
    shape = rec["shape"]
    if len(shape) != 2:
        return None
    K = shape[1]
    n = shape[0] if rows == ALL else len(rows)
    if n * K * 4 <= FILE_LIMIT:
        return None
    block = row_block(rec)
    max_rows = max(block, FILE_LIMIT // (4 * K) // block * block)
    out = []
    for lo, hi in runs(range(shape[0]) if rows == ALL else rows):
        start = lo
        while start < hi:
            end = min(hi, start + max_rows)
            out.append([start, end - 1])
            start = end
    return out


def runs(rows) -> list:
    """[[lo, hi_exclusive), ...]: runs of consecutive integers in a sorted list."""
    out, lo, prev = [], None, None
    for r in rows:
        if lo is not None and r == prev + 1:
            prev = r
            continue
        if lo is not None:
            out.append([lo, prev + 1])
        lo = prev = r
    return out + [[lo, prev + 1]] if lo is not None else out


def row_words(d: int, code: str) -> int:
    """Section 5.6: u32 words of one packedrow row of d values."""
    nfull, r = divmod(d, 256)
    return nfull * CODE_WORDS[code] + (-(-(r // 4 * CODE_KS[code]) // 32) if r else 0)


# ---- header parser (FORMAT.md 3, 4.2.1) ----

def read_header(path: Path):
    """Section 3.1: container prefix and header bytes of a FITQ version 1 file."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        pre = f.read(16)
        if pre[:4] != b"FITQ" or struct.unpack("<I", pre[4:8])[0] != 1:
            raise ValueError(f"{path}: not a FITQ version 1 file (prefix {pre!r})")
        (H,) = struct.unpack("<Q", pre[8:16])
        if (16 + H) % 64 or 16 + H > size:
            raise ValueError(f"{path}: header length {H} breaks section 3.1")
        raw = f.read(H)
    text = raw.rstrip(b" ")
    if (16 + len(text) + 63) // 64 * 64 != 16 + H or not text.endswith(b"}"):
        raise ValueError(f"{path}: header padding is not the minimal number of spaces (section 3.1)")
    return pre, H, raw, text


_JUMP = re.compile(rb'["\\]')
_STRUCT = re.compile(rb'["{}\[\]]')
_ATOM_END = re.compile(rb'[,}\]\s]')


def _skip_ws(text: bytes, i: int) -> int:
    while text[i] in b" \t\n\r":
        i += 1
    return i


def _string_end(text: bytes, i: int) -> int:
    i += 1
    while True:
        m = _JUMP.search(text, i)
        if m is None:
            raise ValueError("header: unterminated string")
        if m.group() == b'"':
            return m.end()
        i = m.end() + 1


def _value_end(text: bytes, i: int) -> int:
    c = text[i]
    if c == 0x22:
        return _string_end(text, i)
    if c in b"{[":
        depth, pos = 0, i
        while True:
            m = _STRUCT.search(text, pos)
            if m is None:
                raise ValueError("header: unterminated container")
            d, pos = m.group(), m.end()
            if d == b'"':
                pos = _string_end(text, m.start())
            elif d in (b"{", b"["):
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return pos
    m = _ATOM_END.search(text, i)
    if m is None:
        raise ValueError("header: unterminated value")
    return m.start()


def _members(text: bytes, i: int) -> dict:
    i = _skip_ws(text, i)
    if text[i] != 0x7B:
        raise ValueError("header: JSON object expected")
    out, i = {}, _skip_ws(text, i + 1)
    if text[i] == 0x7D:
        return out
    while True:
        a, i = i, _string_end(text, i)
        key = json.loads(text[a:i])
        i = _skip_ws(text, i)
        if text[i] != 0x3A:
            raise ValueError("header: ':' expected")
        a = _skip_ws(text, i + 1)
        b = _value_end(text, a)
        if key in out:
            raise ValueError(f"header: duplicate member {key!r}")
        out[key] = [a, b]
        i = _skip_ws(text, b)
        if text[i] == 0x7D:
            return out
        if text[i] != 0x2C:
            raise ValueError("header: ',' or '}' expected")
        i = _skip_ws(text, i + 1)


def verify_header_integrity(text: bytes) -> dict:
    """Section 4.2.1 over the stored header bytes: `signature` and `weights_sha256`."""
    hdr = json.loads(text.decode("utf-8"))
    top = _members(text, 0)
    meta = _members(text, top["meta"][0])
    a, b = meta["signature"]
    if not re.fullmatch(rb'"[0-9a-f]{64}"', text[a:b]):
        raise ValueError("header: meta.signature is not 64 lowercase hex digits")
    if text.count(b'"signature":"') != 1:
        raise ValueError('header: the 13 bytes `"signature":"` do not occur exactly once (section 3.2)')
    want = hashlib.sha256(text[:a + 1] + b"0" * 64 + text[b - 1:]).hexdigest()
    if hdr["meta"]["signature"] != want:
        raise ValueError(f"header: meta.signature {hdr['meta']['signature']} != computed {want}")
    (t0, t1), (r0, r1) = meta["tensor_sha256"], top["tensors"]
    weights = hashlib.sha256(b'{"tensor_sha256":' + text[t0:t1] + b',"tensors":' + text[r0:r1] + b"}").hexdigest()
    if hdr["meta"]["weights_sha256"] != weights:
        raise ValueError(f"header: meta.weights_sha256 {hdr['meta']['weights_sha256']} != computed {weights}")
    return {"signature": want, "weights_sha256": weights}


def header_records(path: Path, names: list) -> dict:
    """Metadata of the selected records of a FITQ file, read from the header bytes alone."""
    pre, H, raw, text = read_header(path)
    hdr = json.loads(text.decode("utf-8"))
    integ = verify_header_integrity(text)
    tensors = hdr["tensors"]
    spans = _members(text, _members(text, 0)["tensors"][0])
    out = {}
    for name in names:
        if name not in tensors:
            raise ValueError(f"{name!r} is not a record of this file")
        a, b = spans[name]
        rec = tensors[name]
        out[name] = {
            "record": rec,
            "raw_json": text[a:b].decode("utf-8"),
            "tensor_sha256": hdr["meta"]["tensor_sha256"][name],
            "part_file_offsets": {p: 16 + H + off for p, (off, _) in sorted(rec["parts"].items())},
        }
    meta = hdr["meta"]
    return {
        "format": "tqllm-fitq-header-records/1",
        "note": "Record metadata of selected tensors, read from the header bytes alone (FORMAT.md sections 3-5). "
                "`record` is the header's tensor object verbatim; its `parts` are [offset, nbytes] from the start "
                "of the payload and `part_file_offsets` adds the payload start. `raw_json` is the record's exact "
                "header text. The header's own `signature` and `weights_sha256` are verified before anything is "
                "read from it.",
        "container": {
            "magic": "FITQ", "version": struct.unpack("<I", pre[4:8])[0], "header_bytes": H,
            "header_json_bytes": len(text), "pad_spaces": len(raw) - len(text),
            "payload_offset": 16 + H, "tensor_count": len(tensors),
        },
        "meta": {
            "snapshot": meta.get("snapshot"), "activation_route": meta.get("activation_route"),
            "names": meta["names"], "num_experts": meta.get("num_experts"),
            "experts_per_token": meta.get("experts_per_token"),
            "signature": integ["signature"], "weights_sha256": integ["weights_sha256"],
            "rotation": meta.get("rotation"), "converter": meta.get("converter"),
            "source_files": meta.get("source_files"),
        },
        "tensors": out,
    }


def model_source() -> dict:
    """Portable identity of the model: no machine path."""
    return {"repo_id": MODEL_REPO, "revision": MODEL_REVISION, "bytes": MODEL_BYTES,
            "sha256": MODEL_SHA256, "upstream_fitq_commit": UPSTREAM_COMMIT}


def upstream_expected(manifest: dict, records: dict) -> dict:
    """Whole-tensor digests of manifest.json as a `fitq-golden/1` expectations file."""
    names = [n for n in sorted(manifest["tensors"]) if manifest["tensors"][n]["kind"] not in ("packed", "plain8")]
    return {
        "format": "fitq-golden/1",
        "note": "Whole-tensor digests of the selected exact, int8row, packedrow and signs records of the real "
                "checkpoint, written by make_golden.py from the upstream reader's own summary(). Matrices are "
                "not listed: this format needs their complete original-basis tensor as orig_f32_b64.",
        "files": {UPSTREAM_EXPECTED_KEY: {
            "file_sha256": MODEL_SHA256, "bytes": MODEL_BYTES,
            "source_files": records["meta"]["source_files"],
            "tensors": {name: manifest["tensors"][name]["fitq_golden"] for name in names},
        }},
    }


A8_ITEMS = {
    "x": ("K", {"bf16": "a8_input"}), "in": ("K", {"bf16": "a8_input"}),
    "x_rotated": ("K", {"f32": "a8_rotated"}), "a": ("K", {"i8": "a8_exact"}),
    "sum_a_seg128": ("K/128", {"i32": "a8_exact"}), "acc": ("N", {"i32": "a8_exact"}),
    "numerator": ("N", {"i64": "a8_exact"}), "y_tilde": ("N", {"f32": "a8_reference"}),
    "y": ("N", {"f32": "a8_reference", "bf16": "a8_cast"}), "y_9_2": ("N", {"f32": "a8_information"}),
}


def tolerance_rule(kind: str, fname: str, group: str = "") -> str:
    """Comparison rule key in TOLERANCE for a golden file."""
    if kind == "a8":
        item, tag = fname[:-len(".bin")].rsplit(".", 2)[-2:]
        rules = A8_ITEMS[item][1] if item in A8_ITEMS else {}
        if tag not in rules:
            raise ValueError(f"{fname}: not the file of an A8 item with a rule")
        return rules[tag]
    part, _, _ = file_part(fname, group)
    if part not in MEANING:
        raise ValueError(f"{fname}: not a golden part with a rule")
    return "orig" if part == "orig" else "bit_exact"
