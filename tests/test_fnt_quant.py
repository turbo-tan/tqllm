"""tools/convert/qwen4exp/fnt_quant.py (the FNT expert quantiser) on synthetic data, CPU and numpy only.

- code_values() / decode_stream() equal a literal reading of docs/reference/formats.md "FNT" for k = 4..8.
- Tensor types and scale groups: FNT-k 330-333, FNT-kX 338-341 (640-groups), FNT-k G4 342-346 (512-groups, k up to 8);
  --group auto keeps 640 wherever it divides the row (the Flash-Next files) and takes 512 otherwise (Qwen4-35B-A3B).
- Rates: the ISTA match-or-beat map without a plan (unchanged), the named Q4_K_M plans, --rates validation.
- A numpy tail-biting Viterbi gives a stream whose decoded values are the chosen windows' code values, with the
  Gaussian MSE of the format text (k 8: the measured 0.0052).
- assemble -> verify on tiny models: a G4 model (rows 1024 / 512: FNT8G4 / FNT7G4, a down tensor kept two ways) and a
  640-group model from encoder outputs written before the group key existed (FNT-kX gate / up, FNT7 down): types, byte
  counts, kept and other tensors byte-identical, verify finds every matrix equal to the encoder output.
Runs in a few seconds; the encoder itself (PyTorch + CUDA) is not exercised here."""
import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/convert/qwen4exp"))
import fnt_quant as F  # noqa: E402


def literal_pair(w):
    """docs/reference/formats.md, FNT: one 16-bit window -> (weight 2p, weight 2p+1), Python ints"""
    M = 0xFFFFFFFF
    y = (w * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFF
    z = (y * 0x2C1B3C6D + 0x9E3779B9) & M
    z2 = (z * 0x297A2D39 + 0x7F4A7C15) & M
    h1, h2 = (z & 0x8FFF8FFF) ^ 0x3B603B60, (z2 & 0x8FFF8FFF) ^ 0x3B603B60
    f16 = lambda u: struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]  # noqa: E731
    rnd = lambda v: struct.unpack("<e", struct.pack("<e", v))[0]  # noqa: E731 - FP16 round to nearest even
    return rnd(f16(h1) + f16(h2)), rnd(f16(h1 >> 16) + f16(h2 >> 16))


def viterbi_np(X, KB, s_lo=None):
    """tail-biting Viterbi over the FNT trellis (test stand-in for fnt_viterbi.cu): X [n, 128] code units -> windows
    [n, 64]; s_lo fixes the start window's low 16 - KB bits, which the end window's high bits must repeat"""
    tab = F.table()
    n, P, NS, lo = X.shape[0], 64, 1 << 16, (1 << (16 - KB)) - 1
    Xp = X.reshape(n, P, 2)
    w = np.arange(NS)
    cost = ((Xp[:, 0, None, :] - tab[None]) ** 2).sum(-1).astype(np.float32)
    if s_lo is not None:
        cost = np.where((w[None] & lo) == s_lo[:, None], cost, np.float32(1e30))
    bp = np.empty((n, P, NS >> KB), np.uint16)
    for p in range(1, P):
        c3 = cost.reshape(n, NS >> KB, 1 << KB)  # predecessor of window w: (w & lo) << KB | j
        bp[:, p] = c3.argmin(-1)
        cost = c3.min(-1)[:, w & lo] + ((Xp[:, p, None, :] - tab[None]) ** 2).sum(-1)
    if s_lo is not None:
        cost = np.where((w[None] >> KB) == s_lo[:, None], cost, np.float32(1e30))
    W = np.empty((n, P), np.int64)
    W[:, -1] = cost.argmin(-1)
    for p in range(P - 1, 0, -1):
        W[:, p - 1] = ((W[:, p] & lo) << KB) | bp[np.arange(n), p, W[:, p] & lo]
    return W, cost.min(-1)


class Codec(unittest.TestCase):
    def test_code_literal(self):
        ws = np.concatenate([np.random.default_rng(1).integers(0, 1 << 16, 400), [0, 1, 0xFFFF]])
        for w, g in zip(ws.tolist(), F.code_values(ws)):
            self.assertEqual(tuple(g.tolist()), literal_pair(w), w)

    def test_decode_stream_windows(self):
        rng = np.random.default_rng(2)
        for KB in (4, 5, 6, 7, 8):
            st = rng.integers(0, 256, (2, KB * 8), dtype=np.uint8)
            v = F.decode_stream(st, KB)
            bits = np.unpackbits(st, axis=-1, bitorder="little")
            for r in range(2):
                for p in range(64):
                    w = sum(int(bits[r, (p * KB + i) % (KB * 64)]) << i for i in range(16))
                    self.assertEqual(tuple(v[r, 2 * p:2 * p + 2].tolist()), literal_pair(w), (KB, r, p))

    def test_viterbi_round_trip(self):
        """two passes (free, then the start state fixed to the free pass's end): a valid wrapped stream"""
        gauss = {4: 0.0715, 6: 0.0186, 8: 0.0052}
        rng = np.random.default_rng(3)
        for KB in (4, 6, 8):
            X = rng.standard_normal((16, 128)).astype(np.float32) * F.code_rms()
            W1, _ = viterbi_np(X, KB)
            W, cost = viterbi_np(X, KB, (W1[:, -1] >> KB).astype(np.int64))
            stream = np.packbits(((W[:, :, None] >> np.arange(KB)) & 1).reshape(16, 64 * KB).astype(np.uint8), axis=-1,
                                 bitorder="little")
            dec = F.decode_stream(stream, KB)
            self.assertTrue(np.array_equal(dec, F.table()[W].reshape(16, 128)), KB)
            self.assertTrue(bool((cost < 1e29).all()), KB)
            s = (dec * X).sum(1) / (dec * dec).sum(1)
            mse = float(((dec * s[:, None] - X) ** 2).mean() / F.code_rms() ** 2)
            self.assertLess(mse, 1.35 * gauss[KB], KB)


class TypesAndRates(unittest.TestCase):
    def test_types(self):
        self.assertEqual([F.fnt_type(k, 640) for k in (4, 5, 6, 7)], [330, 331, 332, 333])
        self.assertEqual([F.fnt_type(k, 640, True) for k in (4, 5, 6, 7)], [338, 339, 340, 341])
        self.assertEqual([F.fnt_type(k, 512) for k in (4, 5, 6, 7, 8)], [342, 343, 344, 345, 346])
        for kb, g, mix in ((8, 640, False), (3, 512, False), (6, 512, True)):
            with self.assertRaises(ValueError):
                F.fnt_type(kb, g, mix)
        for t in list(range(330, 334)) + list(range(338, 347)):
            kb, g, mix = F.fnt_type_info(t)
            self.assertEqual(F.fnt_type(kb, g, mix), t)
        self.assertIsNone(F.fnt_type_info(12))

    def test_groups(self):
        self.assertEqual([F.pick_group(c) for c in (2560, 640, 2048, 512, 1024)], [640, 640, 512, 512, 512])
        self.assertEqual(F.pick_group(2560, "512"), 512)
        for c, m in ((640, "512"), (2048, "640"), (300, "auto")):
            with self.assertRaises(ValueError):
                F.pick_group(c, m)

    def test_rates(self):
        ista = {(0, "gate"): 18, (0, "up"): 18, (0, "down"): 20, (1, "gate"): 16, (1, "up"): 16, (1, "down"): 302}
        self.assertEqual([F.layer_kb(ista, l) for l in (0, 1)], [(6, 7), (4, 4)])  # Flash-Next map, unchanged
        q4 = {(0, "gate"): F.Q4_K, (0, "up"): F.Q4_K, (0, "down"): F.Q6_K, (1, "gate"): F.Q4_K, (1, "up"): F.Q4_K,
              (1, "down"): F.Q4_K}
        self.assertEqual([F.layer_kb(q4, l, "B+") for l in (0, 1)], [(8, 0), (8, 8)])
        self.assertEqual([F.layer_kb(q4, l, "A") for l in (0, 1)], [(6, 7), (6, 7)])
        with self.assertRaises(ValueError):
            F.layer_kb(ista, 0, "B")
        self.assertEqual(F.parse_rates("gu=87,dn=08"), {0: (8, 0), 1: (7, 8)})
        for bad in ("gu=93,dn=44", "gu=44,dn=4", "gu=04,dn=44"):
            with self.assertRaises(ValueError):
                F.parse_rates(bad)


def gguf_write(path, tensors):
    """minimal GGUF v3 with one string key: tensors [(name, ne, type, bytes)]"""
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1))
        f.write(F.gstr("general.architecture") + struct.pack("<I", 8) + F.gstr("qwen4exp"))
        off, offs = 0, []
        for name, ne, typ, data in tensors:
            f.write(F.gstr(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", v) for v in ne) + struct.pack("<IQ", typ, off))
            offs.append(off)
            off = (off + len(data) + 31) // 32 * 32
        base = (f.tell() + 31) // 32 * 32
        for (_, _, _, data), o in zip(tensors, offs):
            f.seek(base + o)
            f.write(data)
        f.truncate(base + off)


def toy_model(d, hid, ff, ne, layers, rng):
    """BF16 checkpoint (HF expert names, one shard) and an F32 template GGUF with the same experts"""
    tens, wmap, tpl = {}, {}, [("token_embd.weight", [64], 0, rng.standard_normal(64).astype(np.float32).tobytes())]
    for l in range(layers):
        gu = (rng.standard_normal((ne, 2 * ff, hid)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        dn = (rng.standard_normal((ne, hid, ff)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        tens[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"] = gu
        tens[f"model.language_model.layers.{l}.mlp.experts.down_proj"] = dn
        f32 = lambda a: (a.astype(np.uint32) << 16).view(np.float32)  # noqa: E731
        tpl += [(f"blk.{l}.ffn_gate_exps.weight", [hid, ff, ne], 0, np.ascontiguousarray(f32(gu[:, :ff])).tobytes()),
                (f"blk.{l}.ffn_up_exps.weight", [hid, ff, ne], 0, np.ascontiguousarray(f32(gu[:, ff:])).tobytes()),
                (f"blk.{l}.ffn_down_exps.weight", [ff, hid, ne], 0, f32(dn).tobytes())]
    (d / "bf16").mkdir()
    hdr, off, blobs = {}, 0, []
    for k, v in tens.items():
        hdr[k] = dict(dtype="BF16", shape=list(v.shape), data_offsets=[off, off + v.nbytes])
        blobs.append(v.tobytes())
        off += v.nbytes
        wmap[k] = "model.safetensors"
    h = json.dumps(hdr).encode()
    (d / "bf16/model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    (d / "bf16/model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    (d / "bf16/config.json").write_text(json.dumps({"text_config": {"num_experts_per_tok": 2}}))
    gguf_write(d / "tpl.gguf", tpl)


def fake_encode(d, l, ne, hid, ff, kgu, kdn, rng, seg=None, rot_gu="h128"):
    """an encoder output (npz layout of cmd_encode) with random streams; seg None: the old files without seg_* keys"""
    meta = dict(L=16, kb_gu=kgu, kb_dn=kdn, code=F.CODE_TAG, rot_gu=rot_gu, rot_dn="h128")
    if seg:
        meta.update(seg_gu=seg[0], seg_dn=seg[1])
    sg, sd = seg or (640, 640)
    z = dict(experts=np.arange(ne), meta=json.dumps(meta),
             st_gu=rng.integers(0, 256, (ne, 2 * ff, hid // 128, 8 * kgu), dtype=np.uint8),
             s_gu=rng.uniform(0.5, 2, (ne, 2 * ff, hid // sg)).astype(np.float16))
    if kdn:
        z.update(st_dn=rng.integers(0, 256, (ne, hid, ff // 128, 8 * kdn), dtype=np.uint8),
                 s_dn=rng.uniform(0.5, 2, (ne, hid, ff // sd)).astype(np.float16))
    (d / f"enc/L{l}").mkdir(parents=True)
    np.savez(d / f"enc/L{l}/e000-{ne - 1:03d}.npz", **z)
    (d / f"enc/L{l}/done").touch()


def tensor(g, path, name):
    t = next(t for t in g["tensors"] if t["name"] == name)
    with open(path, "rb") as f:
        f.seek(g["base"] + t["off"])
        return t["type"], f.read(F.tensor_bytes(g, t))


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = fn(*args)
    return rc, out.getvalue()


class AssembleVerify(unittest.TestCase):
    def run_case(self, hid, ff, encs, keep_down, expect):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            toy_model(d, hid, ff, 2, len(encs), rng)
            for l, kw in enumerate(encs):
                fake_encode(d, l, 2, hid, ff, rng=rng, **kw)
            out = str(d / "out.gguf")
            quiet(F.cmd_assemble, SimpleNamespace(template=str(d / "tpl.gguf"), enc=str(d / "enc"), override=[], out=out,
                                                  keep_down=keep_down))
            g, g0 = F.gguf_parse(out), F.gguf_parse(str(d / "tpl.gguf"))
            for name, typ in expect.items():
                t, data = tensor(g, out, name)
                self.assertEqual(t, typ, name)
                n = int(np.prod(next(x["ne"] for x in g["tensors"] if x["name"] == name)))
                info = F.fnt_type_info(t)
                if info:  # FP16 scale + one k * 8 B stream per 128 weights, per group
                    kb, seg, _ = info
                    self.assertGreaterEqual(len(data), n // seg * (2 + seg // 128 * 8 * kb), name)
                else:
                    self.assertEqual(data[:4 * n], tensor(g0, str(d / "tpl.gguf"), name)[1][:4 * n], name)
            self.assertIn(b"tqllm.fnt.code", Path(out).read_bytes()[:4096])
            rc, log = quiet(F.cmd_verify, SimpleNamespace(file=out, enc=str(d / "enc"), override=[], bf16=str(d / "bf16"),
                                                         experts=None))
            nfnt = sum(F.fnt_type_info(t["type"]) is not None for t in g["tensors"])
            self.assertEqual(rc, 0, log)
            self.assertIn(f"{2 * nfnt} matrices checked, 0 differ", log)
            rc, log = quiet(F.cmd_alloc, SimpleNamespace(template=str(d / "tpl.gguf"), plan=None, group="auto", quiet=True,
                                                         rates="gu=" + "".join(str(e["kgu"]) for e in encs) + ",dn=" +
                                                         "".join(str(e["kdn"]) for e in encs)))
            self.assertIn("bits per weight", log)

    def test_g4_model(self):
        """Qwen4-shaped rows (gate / up 1024 = 2 x 512, down 512): FNT8G4 / FNT7G4, down kept by KB 0 and by --keep-down"""
        e = "blk.{}.ffn_{}_exps.weight"
        self.run_case(1024, 512, [dict(kgu=8, kdn=8, seg=(512, 512)), dict(kgu=7, kdn=0, seg=(512, 512)),
                                  dict(kgu=8, kdn=8, seg=(512, 512))], "2",
                      {e.format(0, "gate"): 346, e.format(0, "up"): 346, e.format(0, "down"): 346,
                       e.format(1, "gate"): 345, e.format(1, "up"): 345, e.format(1, "down"): 0,
                       e.format(2, "gate"): 346, e.format(2, "down"): 0, "token_embd.weight": 0})

    def test_640_model_old_outputs(self):
        """Flash-Next-shaped rows (1280 / 640) from encoder outputs without the group key: 640-groups as before"""
        e = "blk.{}.ffn_{}_exps.weight"
        self.run_case(1280, 640, [dict(kgu=4, kdn=7, rot_gu="g5"), dict(kgu=6, kdn=4)], "",
                      {e.format(0, "gate"): 338, e.format(0, "up"): 338, e.format(0, "down"): 333,
                       e.format(1, "gate"): 332, e.format(1, "down"): 330, "token_embd.weight": 0})


if __name__ == "__main__":
    unittest.main()
