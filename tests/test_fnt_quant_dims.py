"""tools/convert/qwen4exp/fnt_quant.py on toy data (CPU, numpy only): model sizes from a template's qwen4exp keys, the FNT
type ids and row bytes per group size (640: 330-333, 512: 334-337 and 342 for k = 8), the 512-group row layout written by fnt_rows and read
back by decode_rows, TQT expert rows (type 306), and the Flash-Next 640 layout unchanged."""
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "convert" / "qwen4exp"))
sys.path.insert(0, str(ROOT / "tools" / "convert" / "qwen35"))
import fnt_quant as Q  # noqa: E402
import tqt  # noqa: E402


def kv_u32(k, v):
    return Q.gstr(k) + struct.pack("<II", 4, v)


def write_template(path, hid, ff, ne, topk):
    kvs = [Q.gstr("general.architecture") + struct.pack("<I", 8) + Q.gstr("qwen4exp"),
           kv_u32("qwen4exp.embedding_length", hid), kv_u32("qwen4exp.expert_feed_forward_length", ff),
           kv_u32("qwen4exp.expert_count", ne), kv_u32("qwen4exp.expert_used_count", topk),
           Q.gstr("qwen4exp.attention.compress_ratios") + struct.pack("<IIQ", 9, 4, 3) + struct.pack("<3I", 0, 0, 4)]
    t = Q.gstr("blk.0.ffn_down_exps.weight") + struct.pack("<I", 3) + struct.pack("<3Q", ff, hid, ne) + struct.pack("<IQ", 8, 0)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs) + t)
        f.write(b"\0" * 64)


def check_configure():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.gguf"
        write_template(p, 2048, 512, 256, 8)
        g = Q.gguf_parse(p)
        assert g["kvs"]["qwen4exp.attention.compress_ratios"] == [0, 0, 4]
        assert Q.configure(g, 512) == (2048, 512, 256, 8, 512)
        assert (Q.HID, Q.FF, Q.NE, Q.TOPK, Q.SEG) == (2048, 512, 256, 8, 512)
    Q.HID, Q.FF, Q.NE, Q.TOPK, Q.SEG = 2560, 640, 512, 10, 640


def check_types():
    assert [Q.fnt_type(k, seg=640) for k in (4, 5, 6, 7)] == [330, 331, 332, 333]
    assert [Q.fnt_type(k, True, seg=640) for k in (4, 7)] == [338, 341]
    assert [Q.fnt_type(k, seg=512) for k in (4, 5, 6, 7, 8)] == [334, 335, 336, 337, 342]
    assert Q.fnt_kind(342) == (8, False, 512) and Q.fnt_row_bytes(2048, 8, 512) == 4 * (2 + 4 * 64)
    for bad in (lambda: Q.fnt_type(8, seg=640), lambda: Q.fnt_type(3, seg=512), lambda: Q.fnt_type(9, seg=512)):
        try:
            bad(); raise AssertionError("no error")
        except ValueError:
            pass
    try:
        Q.fnt_type(4, True, seg=512)
        raise AssertionError("FNT-kX accepted for 512 groups")
    except ValueError:
        pass
    assert Q.fnt_kind(331) == (5, False, 640) and Q.fnt_kind(340) == (6, True, 640) and Q.fnt_kind(336) == (6, False, 512)
    assert Q.fnt_kind(306) is None and Q.fnt_kind(18) is None
    assert Q.fnt_row_bytes(2560, 6, 640) == 4 * (2 + 40 * 6)  # Flash-Next gate / up row
    assert Q.fnt_row_bytes(2048, 4, 512) == 4 * (2 + 32 * 4)  # Qwen4-35B gate / up row
    assert Q.fnt_row_bytes(512, 7, 512) == 2 + 32 * 7  # Qwen4-35B down row
    assert Q.tensor_plan(dict(codec="fnt", kb_gu=6, kb_dn=7, group=512), "down")[0] == 337
    assert Q.tensor_plan(dict(kb_gu=4, kb_dn=7), "gate")[0] == 330  # Flash-Next meta (no group / codec)
    typ, rowb = Q.tensor_plan(dict(codec="tqt", kb_gu=0, kb_dn=0, group=640), "up")
    assert typ == 306 and rowb(2048) == 16 * 66


def check_rows(seg, K, KB, rng):
    Q.SEG = seg
    R, nb = 3, K // 128
    st = rng.integers(0, 256, (R, nb, KB * 8), dtype=np.uint8)
    sc = rng.uniform(0.5, 2, (R, K // seg)).astype(np.float16)
    rows = Q.fnt_rows(st, sc)
    assert rows.shape == (R, Q.fnt_row_bytes(K, KB, seg))
    g = seg // 128
    b = rows.reshape(R, K // seg, 2 + g * 8 * KB)
    assert np.array_equal(b[:, :, :2].copy().view("<f2")[..., 0], sc)  # scale first, then the group's streams in order
    assert np.array_equal(b[:, :, 2:].reshape(R, nb, KB * 8), st)
    v = Q.decode_rows(rows.tobytes(), Q.fnt_type(KB, seg=seg), R, K)
    ref = Q.unrot_np(Q.decode_stream(st, KB).reshape(R, K) * np.repeat(sc.astype(np.float32), seg, 1))
    assert np.allclose(v, ref)
    Q.SEG = 640


def check_tqt_rows(rng):
    E, R, K = 2, 4, 512
    st = rng.integers(0, 256, (E, 2 * R, K // 128, 64), dtype=np.uint8)
    sc = rng.uniform(0.5, 2, (E, 2 * R, K // 128)).astype(np.float16)
    z = dict(st_gu=st, s_gu=sc, st_dn=st[:, :R], s_dn=sc[:, :R])
    Q.FF = R
    up = Q.role_raw(z, "up", dict(codec="tqt"))
    assert up.shape == (E * R, K // 128 * 66)
    assert np.array_equal(up, tqt.pack(sc[:, R:].reshape(E * R, -1), st[:, R:].reshape(E * R, K // 128, 64)))
    v = Q.decode_rows(up[:R].tobytes(), 306, R, K)
    assert np.allclose(v, Q.unrot_np(tqt.decode(up[:R].tobytes(), R, K)))
    Q.FF = 640


def write_toy_model(path, hid, ff, ne):
    """qwen4exp toy GGUF: one layer of Q8_0 routed experts (34 B per 32) + one F32 norm"""
    kvs = [Q.gstr("general.architecture") + struct.pack("<I", 8) + Q.gstr("qwen4exp"),
           kv_u32("qwen4exp.embedding_length", hid), kv_u32("qwen4exp.expert_feed_forward_length", ff),
           kv_u32("qwen4exp.expert_count", ne), kv_u32("qwen4exp.expert_used_count", 2)]
    ts, blobs, off = [], [], 0
    for name, ne_, typ, nbytes in [("blk.0.ffn_gate_exps.weight", (hid, ff, ne), 8, hid * ff * ne // 32 * 34),
                                   ("blk.0.ffn_up_exps.weight", (hid, ff, ne), 8, hid * ff * ne // 32 * 34),
                                   ("blk.0.ffn_down_exps.weight", (ff, hid, ne), 8, hid * ff * ne // 32 * 34),
                                   ("blk.0.attn_norm.weight", (hid,), 0, hid * 4)]:
        ts.append(Q.gstr(name) + struct.pack("<I", len(ne_)) + b"".join(struct.pack("<Q", v) for v in ne_) + struct.pack("<IQ", typ, off))
        blobs.append((off, bytes([len(ts)]) * nbytes))
        off = (off + nbytes + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(ts), len(kvs)) + b"".join(kvs) + b"".join(ts))
        base = (f.tell() + 31) // 32 * 32
        for o, b in blobs:
            f.seek(base + o)
            f.write(b)


def check_assemble_fnt512(rng):
    """assemble writes 512-group FNT rows with the group from the encoder meta (the module default stays 640)"""
    hid, ff, ne, kg, kd = 512, 512, 2, 6, 7
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_toy_model(d / "t.gguf", hid, ff, ne)
        (d / "enc" / "L0").mkdir(parents=True)
        st_gu = rng.integers(0, 256, (ne, 2 * ff, hid // 128, kg * 8), dtype=np.uint8)
        s_gu = rng.uniform(0.5, 2, (ne, 2 * ff, hid // 512)).astype(np.float16)
        st_dn = rng.integers(0, 256, (ne, hid, ff // 128, kd * 8), dtype=np.uint8)
        s_dn = rng.uniform(0.5, 2, (ne, hid, ff // 512)).astype(np.float16)
        meta = '{"codec": "fnt", "code": "fnt-c2w16-v1", "kb_gu": 6, "kb_dn": 7, "group": 512}'
        np.savez(d / "enc" / "L0" / "e000-001.npz", experts=np.arange(ne), st_gu=st_gu, s_gu=s_gu, st_dn=st_dn, s_dn=s_dn, meta=meta)
        (d / "enc" / "L0" / "done").touch()
        assert Q.main(["assemble", "--template", str(d / "t.gguf"), "--enc", str(d / "enc"), "--out", str(d / "o.gguf")]) == 0
        g = Q.gguf_parse(d / "o.gguf")
        assert g["kvs"]["tqllm.fnt.code"] == "fnt-c2w16-v1"
        t = {t["name"]: t for t in g["tensors"]}
        assert t["blk.0.ffn_gate_exps.weight"]["type"] == 336 and t["blk.0.ffn_down_exps.weight"]["type"] == 337
        with open(d / "o.gguf", "rb") as f:
            f.seek(g["base"] + t["blk.0.ffn_down_exps.weight"]["off"])
            raw = f.read(ne * hid * Q.fnt_row_bytes(ff, kd, 512))
        v = Q.decode_rows(raw[:hid * Q.fnt_row_bytes(ff, kd, 512)], 337, hid, ff)
        ref = Q.unrot_np(Q.decode_stream(st_dn[0], kd).reshape(hid, ff) * np.repeat(s_dn[0].astype(np.float32), 512, 1))
        assert np.allclose(v, ref)
    Q.HID, Q.FF, Q.NE, Q.TOPK, Q.SEG = 2560, 640, 512, 10, 640


def check_assemble_tqt(rng):
    """assemble takes the expert count from the template (Qwen4 256, not Flash-Next's 512) and writes TQT rows"""
    hid, ff, ne = 256, 128, 4
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_toy_model(d / "t.gguf", hid, ff, ne)
        (d / "enc" / "L0").mkdir(parents=True)
        st_gu = rng.integers(0, 256, (ne, 2 * ff, hid // 128, 64), dtype=np.uint8)
        s_gu = rng.uniform(0.5, 2, (ne, 2 * ff, hid // 128)).astype(np.float16)
        st_dn = rng.integers(0, 256, (ne, hid, ff // 128, 64), dtype=np.uint8)
        s_dn = rng.uniform(0.5, 2, (ne, hid, ff // 128)).astype(np.float16)
        meta = '{"codec": "tqt", "code": "tqt-c2-v1", "kb_gu": 0, "kb_dn": 0, "group": 640}'
        np.savez(d / "enc" / "L0" / "e000-003.npz", experts=np.arange(ne), st_gu=st_gu, s_gu=s_gu, st_dn=st_dn, s_dn=s_dn, meta=meta)
        (d / "enc" / "L0" / "done").touch()
        assert Q.main(["assemble", "--template", str(d / "t.gguf"), "--enc", str(d / "enc"), "--out", str(d / "o.gguf")]) == 0
        g = Q.gguf_parse(d / "o.gguf")
        assert g["kvs"]["tqllm.tqt.code"] == "tqt-c2-v1"
        types = {t["name"]: t["type"] for t in g["tensors"]}
        assert types["blk.0.ffn_up_exps.weight"] == 306 and types["blk.0.attn_norm.weight"] == 0
        t = next(t for t in g["tensors"] if t["name"] == "blk.0.ffn_up_exps.weight")
        with open(d / "o.gguf", "rb") as f:
            f.seek(g["base"] + t["off"])
            raw = f.read(ne * ff * hid // 128 * 66)
        ref = tqt.pack(s_gu[:, ff:].reshape(ne * ff, -1), st_gu[:, ff:].reshape(ne * ff, hid // 128, 64))
        assert raw == ref.tobytes()
    Q.HID, Q.FF, Q.NE, Q.TOPK, Q.SEG = 2560, 640, 512, 10, 640


def main():
    rng = np.random.default_rng(0)
    check_configure()
    check_types()
    check_rows(640, 1280, 6, rng)  # Flash-Next layout
    check_rows(512, 2048, 4, rng)
    check_rows(512, 512, 7, rng)
    check_rows(512, 2048, 8, rng)  # k = 8: 64-byte streams, the window of pair 63 wraps to the stream's first byte
    check_tqt_rows(rng)
    check_assemble_tqt(rng)
    check_assemble_fnt512(rng)
    print("ok")


if __name__ == "__main__":
    main()
