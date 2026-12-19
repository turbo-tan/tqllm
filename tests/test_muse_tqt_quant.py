"""Unit tests for Muse-Glimmer-1.5 TQT v2 quantizer (tools/convert/muse/ and tools/convert/nanbeige/tqt_quant.py).

- Config normalization (nested text_config and flat config) and architecture auto-detection.
- MuseRef BF16 forward pass parity: embed_norm, qk_norm * 3.87, NeoX RoPE on SWA vs NoPE on global,
  sliding window mask, sigmoid attention gate before o_proj, post_norm_eps=1e-8, unfolded final norm,
  output_multiplier, final_logit_softcapping, and exact co-quantization hook inputs.
- Standalone GGUF v3 metadata & tensor layout verification: tqllm.tqt.code / tqllm.tqt3.code tags,
  muse-glimmer.* KVs (rope.interleaved=0), folded layer norms (+1.0), unfolded output_norm,
  synthesized attn_q_norm (3.87) & attn_k_norm (1.0), Q8_0 token_embd, and tokenizer eot/add_bos_token (no eom).
- End-to-end CUDA + nvcc quantization round-trip across presets (tqt3-3090, tqt4, tqt3-mix, --head-fmt tqt3)
  plus optional mmproj export (skipped when PyTorch/CUDA/nvcc are unavailable).
"""

import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/convert"))
sys.path.insert(0, str(ROOT / "tools/convert/qwen35"))
sys.path.insert(0, str(ROOT / "tools/convert/inkling2"))
sys.path.insert(0, str(ROOT / "tools/convert/nanbeige"))

import muse  # noqa: E402
from muse import export_gguf as mx  # noqa: E402
from muse import muse_tqt as mt  # noqa: E402
import tqt  # noqa: E402
import tqt3  # noqa: E402
import tqt_quant  # noqa: E402
import tqv12  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def cuda_ok():
    if not HAVE_TORCH or not shutil.which("nvcc"):
        return False
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return False
    ma, mi = torch.cuda.get_device_capability()
    return any(a.split("_")[-1] == f"{ma}{mi}" for a in torch.cuda.get_arch_list() if a.startswith("sm_"))


def read_gguf_full(path):
    """Minimal pure-Python GGUF v3 reader returning (kv_dict, tensors_dict, file_size)."""
    with open(path, "rb") as f:
        data = f.read()

    pos = 0

    def take(fmt):
        nonlocal pos
        sz = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, data, pos)
        pos += sz
        return vals[0] if len(vals) == 1 else vals

    def take_str():
        nonlocal pos
        n = take("<Q")
        s = data[pos:pos + n].decode("utf-8")
        pos += n
        return s

    def take_val(vt):
        if vt == 0:
            return take("<B")
        if vt == 1:
            return take("<b")
        if vt == 2:
            return take("<H")
        if vt == 3:
            return take("<h")
        if vt == 4:
            return take("<I")
        if vt == 5:
            return take("<i")
        if vt == 6:
            return take("<f")
        if vt == 7:
            return bool(take("<B"))
        if vt == 8:
            return take_str()
        if vt == 9:
            et, cnt = take("<IQ")
            return [take_val(et) for _ in range(cnt)]
        if vt == 10:
            return take("<Q")
        if vt == 11:
            return take("<q")
        if vt == 12:
            return take("<d")
        raise ValueError(f"unknown GGUF value type {vt}")

    magic = data[:4]
    pos = 4
    if magic != b"GGUF":
        raise ValueError(f"bad GGUF magic {magic!r}")
    ver, n_tensors, n_kv = take("<IQQ")
    if ver != 3:
        raise ValueError(f"unexpected GGUF version {ver}")

    kvs = {}
    for _ in range(n_kv):
        k = take_str()
        vt = take("<I")
        kvs[k] = (vt, take_val(vt))

    tinfos = []
    for _ in range(n_tensors):
        name = take_str()
        nd = take("<I")
        ne = tuple(take("<Q") for _ in range(nd))
        gtype = take("<I")
        off = take("<Q")
        tinfos.append((name, ne, gtype, off))

    align = kvs.get("general.alignment", (4, 32))[1]
    data_start = (pos + align - 1) // align * align

    def tensor_nbytes(gtype, ne):
        elems = 1
        for d in ne:
            elems *= d
        if gtype == 0:
            return elems * 4
        if gtype in (1, 30):
            return elems * 2
        if gtype == 8:
            return (elems // 32) * 34
        if gtype == 306:
            return (elems // 128) * 66
        if gtype == 308:
            return (elems // 128) * 50
        raise ValueError(f"unsupported ggml type {gtype}")

    tensors = {}
    for name, ne, gtype, off in tinfos:
        nb = tensor_nbytes(gtype, ne)
        raw = data[data_start + off:data_start + off + nb]
        if len(raw) != nb:
            raise ValueError(f"truncated tensor {name}: got {len(raw)} != {nb}")
        tensors[name] = (ne, gtype, raw)

    return kvs, tensors, len(data)


def decode_q8_0(raw, rows, cols):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 32, 34)
    d = b[:, :, :2].copy().view("<f2")[..., 0].astype(np.float32)
    q = b[:, :, 2:].view(np.int8).astype(np.float32)
    return (q * d[:, :, None]).reshape(rows, cols)


def make_synthetic_muse_config(L=4, H=256, NH=2, NKV=1, HD=128, FF=384, V=128, window=4):
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "bos_token_id": 100,
        "eos_token_id": 101,
        "pad_token_id": 102,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": H,
            "intermediate_size": FF,
            "num_hidden_layers": L,
            "num_attention_heads": NH,
            "num_key_value_heads": NKV,
            "head_dim": HD,
            "vocab_size": V,
            "max_position_embeddings": 1048576,
            "sliding_window": window,
            "layer_types": [
                "sliding_attention" if (i % 4) < 3 else "full_attention" for i in range(L)
            ],
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 500000.0},
                "full_attention": {"rope_theta": 0.0},
            },
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 1.0 / math.sqrt(float(H) / float(NKV * HD)),
            "final_logit_softcapping": 20.0,
        },
        "projector_hidden_size": 128,
        "vision_config": {
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0},
        },
    }


def make_synthetic_muse_weights_np(cfg, seed=7):
    rng = np.random.default_rng(seed)
    tc = cfg["text_config"]
    L = tc["num_hidden_layers"]
    H = tc["hidden_size"]
    NH = tc["num_attention_heads"]
    NKV = tc["num_key_value_heads"]
    HD = tc["head_dim"]
    FF = tc["intermediate_size"]
    V = tc["vocab_size"]
    QD = NH * HD
    KD = NKV * HD

    def mat(r, c, std=0.05):
        return (rng.standard_normal((r, c)) * std).astype(np.float32)

    def vec(n, base=0.0, std=0.05):
        return (base + rng.standard_normal((n,)) * std).astype(np.float32)

    W = {
        "model.language_model.embed_tokens.weight": mat(V, H, 0.2),
        "model.language_model.norm.weight": vec(H, 0.75, 0.1),
        "lm_head.weight": mat(V, H, 0.05),
    }
    for l in range(L):
        p = f"model.language_model.layers.{l}."
        W[p + "input_layernorm.weight"] = vec(H, 0.1, 0.05)
        W[p + "post_attention_layernorm.weight"] = vec(H, -0.05, 0.05)
        W[p + "pre_feedforward_layernorm.weight"] = vec(H, 0.05, 0.05)
        W[p + "post_feedforward_layernorm.weight"] = vec(H, 0.12, 0.05)
        W[p + "self_attn.q_proj.weight"] = mat(QD, H)
        W[p + "self_attn.k_proj.weight"] = mat(KD, H)
        W[p + "self_attn.v_proj.weight"] = mat(KD, H)
        W[p + "self_attn.gate_proj.weight"] = mat(QD, H)
        W[p + "self_attn.o_proj.weight"] = mat(H, QD)
        W[p + "mlp.gate_proj.weight"] = mat(FF, H)
        W[p + "mlp.up_proj.weight"] = mat(FF, H)
        W[p + "mlp.down_proj.weight"] = mat(H, FF)
    return W


class MuseConfigAndGgufTests(unittest.TestCase):
    def test_config_normalization_and_detection(self):
        cfg = make_synthetic_muse_config()
        self.assertTrue(mt.is_muse_config(cfg))
        self.assertFalse(mt.is_muse_config({"architectures": ["NanbeigeForCausalLM"], "model_type": "nanbeige"}))

        mc = mt.normalize_muse_config(cfg)
        self.assertEqual(mc["hidden_size"], 256)
        self.assertEqual(mc["num_hidden_layers"], 4)
        self.assertEqual(mc["is_swa_layer"], [True, True, True, False])
        self.assertAlmostEqual(mc["rope_theta_swa"], 500000.0)
        self.assertAlmostEqual(mc["rope_theta_global"], 0.0)
        self.assertAlmostEqual(mc["rms_norm_eps"], 1e-5)
        self.assertAlmostEqual(mc["post_norm_eps"], 1e-8)
        self.assertAlmostEqual(mc["qk_scale_factor"], 3.87)
        self.assertAlmostEqual(mc["final_logit_softcapping"], 20.0)

        # Flat text_config format
        flat_cfg = dict(cfg["text_config"])
        flat_cfg["architectures"] = ["MuseGlimmerForCausalLM"]
        self.assertTrue(mt.is_muse_config(flat_cfg))
        mc2 = mt.normalize_muse_config(flat_cfg)
        self.assertEqual(mc2["is_swa_layer"], [True, True, True, False])

        # Dict layer_rope_theta format (matching arch_muse_glimmer.cpp)
        dict_lrt_cfg = dict(flat_cfg)
        dict_lrt_cfg.pop("rope_parameters", None)
        dict_lrt_cfg["layer_rope_theta"] = {"sliding_attention": 250000.0, "full_attention": 0.0}
        mc3 = mt.normalize_muse_config(dict_lrt_cfg)
        self.assertAlmostEqual(mc3["rope_theta_swa"], 250000.0)
        self.assertAlmostEqual(mc3["rope_theta_global"], 0.0)

        dict_lrt_nested = dict(dict_lrt_cfg)
        dict_lrt_nested["layer_rope_theta"] = {
            "sliding_attention": {"rope_theta": 125000.0},
            "full_attention": {"rope_theta": 0.0},
        }
        mc4 = mt.normalize_muse_config(dict_lrt_nested)
        self.assertAlmostEqual(mc4["rope_theta_swa"], 125000.0)
        self.assertAlmostEqual(mc4["rope_theta_global"], 0.0)

    def test_gguf_metadata_tokenizer_and_code_tags(self):
        cfg = make_synthetic_muse_config()
        mc = mt.normalize_muse_config(cfg)
        V = mc["vocab_size"]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vocab = {f"tok{i}": i for i in range(100)}
            added = [
                {"id": 100, "content": "<|begin_of_text|>", "special": True},
                {"id": 101, "content": "<|end_of_text|>", "special": True},
                {"id": 102, "content": "<|finetune_right_pad|>", "special": True},
                {"id": 103, "content": "<|eom|>", "special": True},
                {"id": 104, "content": "<|eot|>", "special": True},
            ]
            (d / "tokenizer.json").write_text(
                json.dumps({"model": {"vocab": vocab, "merges": ["t o", ["o", "k"]]}, "added_tokens": added}),
                encoding="utf-8",
            )
            (d / "tokenizer_config.json").write_text(
                json.dumps({
                    "bos_token": "<|begin_of_text|>",
                    "eos_token": "<|end_of_text|>",
                    "pad_token": "<|finetune_right_pad|>",
                    "add_bos_token": False,
                }),
                encoding="utf-8",
            )
            (d / "chat_template.jinja").write_text("{{ messages[0].content }}", encoding="utf-8")

            kvs = mx.build_muse_gguf_metadata(mc, [mx.GGML_TQT3, mx.GGML_TQT, mx.GGML_Q8_0, mx.GGML_F32], model_dir=d)
            fake_t = [("dummy.weight", (128, 1), mx.GGML_F32, b"\x00" * (128 * 4))]
            out = d / "meta.gguf"
            mx.write_gguf_file(out, kvs, fake_t)
            rd_kv, rd_t, _ = read_gguf_full(out)

            self.assertEqual(rd_kv["general.architecture"][1], "muse-glimmer")
            self.assertEqual(rd_kv["muse-glimmer.rope.interleaved"][1], 0)
            self.assertEqual(rd_kv["muse-glimmer.attention.sliding_window_pattern"][1], [1, 1, 1, 0])
            self.assertAlmostEqual(rd_kv["muse-glimmer.post_norm_eps"][1], 1e-8, places=12)
            self.assertAlmostEqual(rd_kv["muse-glimmer.final_logit_softcapping"][1], 20.0, places=5)
            self.assertEqual(rd_kv[mx.TQT_CODE_KEY][1], mx.TQT_CODE_TAG)
            self.assertEqual(rd_kv[mx.TQT3_CODE_KEY][1], mx.TQT3_CODE_TAG)
            self.assertEqual(rd_kv["tokenizer.ggml.model"][1], "gpt2")
            self.assertEqual(rd_kv["tokenizer.ggml.pre"][1], "llama4")
            self.assertEqual(len(rd_kv["tokenizer.ggml.tokens"][1]), V)
            self.assertEqual(rd_kv["tokenizer.ggml.merges"][1], ["t o", "o k"])
            self.assertEqual(rd_kv["tokenizer.ggml.bos_token_id"][1], 100)
            self.assertEqual(rd_kv["tokenizer.ggml.eos_token_id"][1], 101)
            self.assertEqual(rd_kv["tokenizer.ggml.padding_token_id"][1], 102)
            self.assertNotIn("tokenizer.ggml.eom_token_id", rd_kv)
            self.assertEqual(rd_kv["tokenizer.ggml.eot_token_id"][1], 104)
            self.assertEqual(rd_kv["tokenizer.ggml.add_bos_token"][1], False)
            self.assertEqual(rd_kv["tokenizer.chat_template"][1], "{{ messages[0].content }}")
            self.assertIn("dummy.weight", rd_t)

    def test_q8_0_and_mmproj_export(self):
        rng = np.random.default_rng(11)
        x = (rng.standard_normal((16, 64)) * 0.5).astype(np.float32)
        raw = mx.q8_0_bytes(x, rows_per_chunk=5)
        rec = decode_q8_0(raw, 16, 64)
        self.assertLess(np.max(np.abs(x - rec)), 0.03)

        self.assertEqual(mx.map_muse_vision_tensor_name("model.vision_tower.patch_embedder.patch_embedding.weight"), "v.patch_embd.weight")
        self.assertEqual(mx.map_muse_vision_tensor_name("vision_tower.layers.3.attn.proj.bias"), "v.blk.3.attn_out.bias")
        self.assertEqual(mx.map_muse_vision_tensor_name("v.blk.0.ffn_up.weight"), "v.blk.0.ffn_up.weight")
        with self.assertRaises(ValueError):
            mx.map_muse_vision_tensor_name("model.vision_tower.unknown_layer.weight")

        cfg = make_synthetic_muse_config()
        vc = cfg["vision_config"]
        D, FF, NL = vc["hidden_size"], vc["intermediate_size"], vc["num_hidden_layers"]
        kk = vc["patch_temporal"] * 3 * vc["patch_size"] * vc["patch_size"]
        pos_n = vc["pos_emb_height"] * vc["pos_emb_width"]
        m2d = D * vc["merge_size"] * vc["merge_size"]
        PH = cfg["projector_hidden_size"]
        P = cfg["text_config"]["hidden_size"]

        def rmat(r, c):
            return (rng.standard_normal((r, c)) * 0.02).astype(np.float32)

        def rvec(n, base=0.0):
            return (base + rng.standard_normal((n,)) * 0.01).astype(np.float32)

        v_tensors = {
            "model.vision_tower.patch_embedder.patch_embedding.weight": rmat(D, kk),
            "model.vision_tower.patch_embedder.position_embedding_table.weight": rmat(pos_n, D),
            "model.vision_tower.ln_pre.weight": rvec(D, 1.0),
            "model.vision_tower.ln_pre.bias": rvec(D, 0.0),
            "model.vision_tower.ln_post.weight": rvec(D, 1.0),
            "model.vision_tower.ln_post.bias": rvec(D, 0.0),
            "model.vision_adapter.fc1.weight": rmat(PH, m2d),
            "model.vision_adapter.fc2.weight": rmat(PH, PH),
            "model.vision_projection.weight": rmat(P, PH),
        }
        for l in range(NL):
            p = f"model.vision_tower.layers.{l}."
            v_tensors[p + "norm1.weight"] = rvec(D, 1.0)
            v_tensors[p + "norm1.bias"] = rvec(D, 0.0)
            v_tensors[p + "attn.q_proj.weight"] = rmat(D, D)
            v_tensors[p + "attn.q_proj.bias"] = rvec(D, 0.0)
            v_tensors[p + "attn.k_proj.weight"] = rmat(D, D)
            v_tensors[p + "attn.k_proj.bias"] = rvec(D, 0.0)
            v_tensors[p + "attn.v_proj.weight"] = rmat(D, D)
            v_tensors[p + "attn.v_proj.bias"] = rvec(D, 0.0)
            v_tensors[p + "attn.proj.weight"] = rmat(D, D)
            v_tensors[p + "attn.proj.bias"] = rvec(D, 0.0)
            v_tensors[p + "norm2.weight"] = rvec(D, 1.0)
            v_tensors[p + "norm2.bias"] = rvec(D, 0.0)
            v_tensors[p + "mlp.fc1.weight"] = rmat(FF, D)
            v_tensors[p + "mlp.fc1.bias"] = rvec(FF, 0.0)
            v_tensors[p + "mlp.fc2.weight"] = rmat(D, FF)
            v_tensors[p + "mlp.fc2.bias"] = rvec(D, 0.0)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_q8 = d / "mmproj-q8.gguf"
            mx.write_muse_mmproj_gguf(p_q8, cfg, v_tensors, dtype="q8_0")
            kv, ts, _ = read_gguf_full(p_q8)
            self.assertEqual(kv["clip.projector_type"][1], "muse_glimmer")
            self.assertEqual(kv["clip.vision.block_count"][1], NL)
            self.assertEqual(kv["clip.vision.patch_temporal"][1], 2)
            self.assertEqual(kv["clip.vision.spatial_merge_size"][1], 2)
            self.assertEqual(kv["clip.vision.pos_emb_height"][1], 4)
            self.assertEqual(kv["clip.vision.pos_emb_width"][1], 4)
            self.assertEqual(kv["clip.vision.projector_hidden_size"][1], PH)
            self.assertAlmostEqual(kv["clip.vision.text_rms_norm_epsilon"][1], 1e-5, places=10)
            self.assertAlmostEqual(kv["clip.vision.rope_theta"][1], 10000.0, places=3)
            self.assertEqual(kv["clip.vision.layer_types"][1], ["window_attention", "full_attention"])

            for req_name in (
                "v.patch_embd.weight", "v.position_embd.weight", "v.pre_ln.weight", "v.pre_ln.bias",
                "v.blk.0.ln1.weight", "v.blk.0.attn_q.weight", "v.blk.0.attn_k.weight", "v.blk.0.attn_v.weight",
                "v.blk.0.attn_out.weight", "v.blk.0.ln2.weight", "v.blk.0.ffn_up.weight", "v.blk.0.ffn_down.weight",
                "v.post_ln.weight", "v.post_ln.bias", "mm.fc1.weight", "mm.fc2.weight", "mm.proj.weight",
            ):
                self.assertIn(req_name, ts, req_name)
            self.assertEqual(ts["mm.proj.weight"][1], mx.GGML_Q8_0)
            self.assertEqual(ts["v.position_embd.weight"][1], mx.GGML_BF16)
            self.assertEqual(ts["v.patch_embd.weight"][1], mx.GGML_BF16)
            self.assertEqual(ts["v.pre_ln.weight"][1], mx.GGML_F32)

            p_bf16 = d / "mmproj-bf16.gguf"
            mx.write_muse_mmproj_gguf(p_bf16, cfg, v_tensors, dtype="bf16")
            _, ts_bf, _ = read_gguf_full(p_bf16)
            self.assertEqual(ts_bf["mm.proj.weight"][1], mx.GGML_BF16)
            self.assertEqual(ts_bf["v.patch_embd.weight"][1], mx.GGML_BF16)

            tqvision_bin = ROOT / "build/tqvision"
            if tqvision_bin.is_file() and cuda_ok():
                # 28x28 24-bit uncompressed BMP
                w, h = 28, 28
                row_bytes = w * 3
                pix = bytes([128] * (row_bytes * h))
                hdr = struct.pack("<2sIHHI", b"BM", 54 + len(pix), 0, 0, 54)
                dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pix), 2835, 2835, 0, 0)
                img_p = d / "test.bmp"
                img_p.write_bytes(hdr + dib + pix)
                for mm_p, tag in ((p_bf16, "bf16"), (p_q8, "q8")):
                    out_bin = d / f"emb_{tag}.bin"
                    res = subprocess.run([str(tqvision_bin), str(mm_p), str(img_p), str(out_bin)],
                                         capture_output=True, text=True, check=False)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    nx, ny, nt, emb_d = struct.unpack("<4i", out_bin.read_bytes()[:16])
                    self.assertEqual((nx, ny, nt, emb_d), (1, 1, 1, P))

    def test_parse_multi_out(self):
        parsed = mt.parse_multi_out("tqt3-3090=/tmp/a.gguf, tqt4=/tmp/b.gguf")
        self.assertEqual(parsed, [("tqt3-3090", Path("/tmp/a.gguf")), ("tqt4", Path("/tmp/b.gguf"))])
        with self.assertRaises(ValueError):
            mt.parse_multi_out("bad_preset=/tmp/a.gguf")
        with self.assertRaises(ValueError):
            mt.parse_multi_out("tqt4=/tmp/a.gguf,tqt4=/tmp/b.gguf")
        with self.assertRaises(ValueError):
            mt.parse_multi_out("tqt4")


@unittest.skipUnless(HAVE_TORCH, "needs PyTorch")
class MuseRefForwardTests(unittest.TestCase):
    def test_muse_ref_forward_math_and_hooks(self):
        import torch  # noqa: PLC0415

        cfg = make_synthetic_muse_config(L=4, H=256, NH=2, NKV=1, HD=128, FF=384, V=128, window=4)
        mc = mt.normalize_muse_config(cfg)
        W_np = make_synthetic_muse_weights_np(cfg, seed=13)
        W = {k: torch.from_numpy(v).to(torch.bfloat16) for k, v in W_np.items()}

        ref = mt.MuseRef(W, mc, exec_device="cpu")
        ids = torch.tensor([[1, 5, 9, 12, 3, 7, 2, 11]], dtype=torch.long)  # T=8 > window=4

        captured = {}

        def hook(l, role, x):
            captured[(l, role)] = x.detach().clone()

        with torch.no_grad():
            logits = ref.forward(ids, hook=hook, return_logits=True)

        self.assertEqual(tuple(logits.shape), (1, 8, 128))
        for l in range(4):
            self.assertEqual(tuple(captured[(l, "qkvg")].shape), (1, 8, 256))
            self.assertEqual(tuple(captured[(l, "o")].shape), (1, 8, 256))
            self.assertEqual(tuple(captured[(l, "gu")].shape), (1, 8, 256))
            self.assertEqual(tuple(captured[(l, "down")].shape), (1, 8, 384))
        self.assertEqual(tuple(captured[(-1, "head")].shape), (1, 8, 256))

        # Verify layer-0 post-gate o_proj input matches manual calculation with sigmoid(gate_proj) and qk_scale=3.87
        with torch.no_grad():
            p0 = "model.language_model.layers.0."
            x0 = W["model.language_model.embed_tokens.weight"][ids]
            x0f = x0.float()
            x0 = (x0f * torch.rsqrt(x0f.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
            h0 = ((1.0 + W[p0 + "input_layernorm.weight"].float()) * (
                x0.float() * torch.rsqrt(x0.float().pow(2).mean(-1, keepdim=True) + 1e-5)
            )).to(torch.bfloat16)
            self.assertTrue(torch.equal(captured[(0, "qkvg")], h0))

            q = (h0 @ W[p0 + "self_attn.q_proj.weight"].T).view(1, 8, 2, 128)
            k = (h0 @ W[p0 + "self_attn.k_proj.weight"].T).view(1, 8, 1, 128)
            v = (h0 @ W[p0 + "self_attn.v_proj.weight"].T).view(1, 8, 1, 128)
            g = h0 @ W[p0 + "self_attn.gate_proj.weight"].T
            q = (mt._rms_scaleless(q, 1e-5).float() * 3.87).to(torch.bfloat16)
            k = mt._rms_scaleless(k, 1e-5)
            pos = torch.arange(8)
            q = mt._apply_neox_rope(q, pos, ref.inv_swa)
            k = mt._apply_neox_rope(k, pos, ref.inv_swa)
            mask = (pos[None, :] <= pos[:, None]) & ((pos[:, None] - pos[None, :]) < 4)
            o_pre_gate = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=mask, scale=1.0 / math.sqrt(128.0), enable_gqa=True,
            ).transpose(1, 2).reshape(1, 8, 256)
            o_post_gate = (o_pre_gate.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
            self.assertTrue(torch.equal(captured[(0, "o")], o_post_gate))
            # Confirm post-gate differs from pre-gate
            self.assertFalse(torch.equal(captured[(0, "o")], o_pre_gate))

            # Verify final logits softcapping bound (-20, 20)
            self.assertLess(float(logits.abs().max()), 20.0)


@unittest.skipUnless(HAVE_TORCH and HAVE_SAFETENSORS and cuda_ok(), "needs PyTorch + CUDA + nvcc + safetensors")
class MuseEndToEndQuantTests(unittest.TestCase):
    def _write_synthetic_hf_folder(self, root, cfg, W_np):
        import torch  # noqa: PLC0415
        from safetensors.torch import save_file  # noqa: PLC0415

        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        tensors = {k: torch.from_numpy(v).to(torch.bfloat16) for k, v in W_np.items()}
        tensors["model.vision_projection.weight"] = torch.randn(256, 64, dtype=torch.bfloat16) * 0.05
        save_file(tensors, str(root / "model-00001-of-00001.safetensors"))
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
            encoding="utf-8",
        )

        V = cfg["text_config"]["vocab_size"]
        vocab = {f"tok{i}": i for i in range(V - 5)}
        added = [
            {"id": V - 5, "content": "<|begin_of_text|>", "special": True},
            {"id": V - 4, "content": "<|end_of_text|>", "special": True},
            {"id": V - 3, "content": "<|finetune_right_pad|>", "special": True},
            {"id": V - 2, "content": "<|eom|>", "special": True},
            {"id": V - 1, "content": "<|eot|>", "special": True},
        ]
        (root / "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": vocab, "merges": []}, "added_tokens": added}),
            encoding="utf-8",
        )
        (root / "tokenizer_config.json").write_text(
            json.dumps({
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|end_of_text|>",
                "pad_token": "<|finetune_right_pad|>",
                "add_bos_token": False,
            }),
            encoding="utf-8",
        )
        (root / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")

        rng = np.random.default_rng(99)
        seqs = rng.integers(0, V, size=(4, 16)).tolist()
        manifest = root / "calib.json"
        manifest.write_text(json.dumps(seqs), encoding="utf-8")
        return manifest

    def test_cli_presets_roundtrip(self):
        cfg = make_synthetic_muse_config(L=4, H=256, NH=2, NKV=1, HD=128, FF=384, V=128, window=4)
        W_np = make_synthetic_muse_weights_np(cfg, seed=21)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "hf"
            model_dir.mkdir()
            manifest = self._write_synthetic_hf_folder(model_dir, cfg, W_np)

            # 1. Default preset tqt3-3090 via nanbeige/tqt_quant.py auto-detect + mmproj
            out_3090 = root / "muse-tqt3-3090.gguf"
            mm_out = root / "muse-mmproj.gguf"
            tqt_quant.main([
                "--model", str(model_dir),
                "--calib-manifest", str(manifest),
                "--out", str(out_3090),
                "--preset", "tqt3-3090",
                "--seqs", "4",
                "--seqlen", "16",
                "--batch", "2",
                "--group", "2",
                "--scales", "2",
                "--mmproj-out", str(mm_out),
                "--mmproj-dtype", "q8_0",
            ])

            kvs, tensors, _ = read_gguf_full(out_3090)
            self.assertEqual(kvs["general.architecture"][1], "muse-glimmer")
            self.assertEqual(kvs["muse-glimmer.rope.interleaved"][1], 0)
            self.assertEqual(kvs[mx.TQT_CODE_KEY][1], mx.TQT_CODE_TAG)
            self.assertEqual(kvs[mx.TQT3_CODE_KEY][1], mx.TQT3_CODE_TAG)
            self.assertEqual(kvs["tokenizer.ggml.eot_token_id"][1], 127)
            self.assertNotIn("tokenizer.ggml.eom_token_id", kvs)
            self.assertEqual(kvs["tokenizer.ggml.add_bos_token"][1], False)

            self.assertEqual(tensors["token_embd.weight"][1], mx.GGML_Q8_0)
            self.assertEqual(tensors["output.weight"][1], mx.GGML_TQT)
            self.assertEqual(tensors["output_norm.weight"][1], mx.GGML_F32)

            # Verify unfolded output_norm vs folded (+1.0) layer norms and synthesized qk_norm
            out_norm_val = np.frombuffer(tensors["output_norm.weight"][2], dtype="<f4")
            self.assertTrue(np.allclose(out_norm_val, W_np["model.language_model.norm.weight"], atol=1e-2))

            l0_attn_norm = np.frombuffer(tensors["blk.0.attn_norm.weight"][2], dtype="<f4")
            self.assertTrue(np.allclose(l0_attn_norm, W_np["model.language_model.layers.0.input_layernorm.weight"] + 1.0, atol=1e-2))

            l0_q_norm = np.frombuffer(tensors["blk.0.attn_q_norm.weight"][2], dtype="<f4")
            l0_k_norm = np.frombuffer(tensors["blk.0.attn_k_norm.weight"][2], dtype="<f4")
            self.assertTrue(np.allclose(l0_q_norm, np.full((128,), 3.87, dtype=np.float32), atol=1e-5))
            self.assertTrue(np.allclose(l0_k_norm, np.ones((128,), dtype=np.float32), atol=1e-5))

            for l in range(4):
                for suffix in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
                    self.assertEqual(tensors[f"blk.{l}.{suffix}.weight"][1], mx.GGML_TQT3)

            # Verify TQT3 and TQT weights decode cleanly and correlate strongly with original BF16 weights
            R = tqv12.rot_matrix_np().astype(np.float32)

            def unrot(dec):
                return (dec.reshape(dec.shape[0], dec.shape[1] // 128, 128) @ R).reshape(dec.shape)

            ne_q, _, raw_q = tensors["blk.0.attn_q.weight"]
            dec_q = unrot(tqt3.decode(raw_q, ne_q[1], ne_q[0]))
            orig_q = W_np["model.language_model.layers.0.self_attn.q_proj.weight"]
            cos_q = float((dec_q * orig_q).sum() / (np.linalg.norm(dec_q) * np.linalg.norm(orig_q)))
            self.assertGreater(cos_q, 0.98)

            ne_h, _, raw_h = tensors["output.weight"]
            dec_h = unrot(tqt.decode(raw_h, ne_h[1], ne_h[0]))
            orig_h = W_np["lm_head.weight"]
            cos_h = float((dec_h * orig_h).sum() / (np.linalg.norm(dec_h) * np.linalg.norm(orig_h)))
            self.assertGreater(cos_h, 0.99)

            self.assertTrue(mm_out.is_file())
            mm_kv, mm_ts, _ = read_gguf_full(mm_out)
            self.assertEqual(mm_kv["clip.projector_type"][1], "muse_glimmer")
            self.assertEqual(mm_ts["mm.proj.weight"][1], mx.GGML_Q8_0)

            # 2. Preset tqt4 (only TQT 306 -> only tqllm.tqt.code)
            out_tqt4 = root / "muse-tqt4.gguf"
            tqt_quant.main([
                "--model", str(model_dir),
                "--arch", "muse_glimmer",
                "--calib-manifest", str(manifest),
                "--out", str(out_tqt4),
                "--preset", "tqt4",
                "--seqs", "4",
                "--seqlen", "16",
                "--batch", "4",
                "--group", "4",
                "--scales", "1",
            ])
            kv4, ts4, _ = read_gguf_full(out_tqt4)
            self.assertIn(mx.TQT_CODE_KEY, kv4)
            self.assertNotIn(mx.TQT3_CODE_KEY, kv4)
            self.assertEqual(ts4["blk.0.ffn_down.weight"][1], mx.GGML_TQT)
            self.assertEqual(ts4["output.weight"][1], mx.GGML_TQT)

            # 3. Preset tqt3-mix (attn in 306, ffn in 308)
            out_mix = root / "muse-tqt3-mix.gguf"
            tqt_quant.main([
                "--model", str(model_dir),
                "--calib-manifest", str(manifest),
                "--out", str(out_mix),
                "--preset", "tqt3-mix",
                "--seqs", "4",
                "--seqlen", "16",
                "--batch", "4",
                "--group", "4",
                "--scales", "1",
            ])
            kvm, tsm, _ = read_gguf_full(out_mix)
            self.assertIn(mx.TQT_CODE_KEY, kvm)
            self.assertIn(mx.TQT3_CODE_KEY, kvm)
            self.assertEqual(tsm["blk.0.attn_q.weight"][1], mx.GGML_TQT)
            self.assertEqual(tsm["blk.0.attn_output.weight"][1], mx.GGML_TQT)
            self.assertEqual(tsm["blk.0.ffn_gate.weight"][1], mx.GGML_TQT3)
            self.assertEqual(tsm["blk.0.ffn_down.weight"][1], mx.GGML_TQT3)
            self.assertEqual(tsm["output.weight"][1], mx.GGML_TQT)

            # 4. --head-fmt tqt3 on tqt3-3090 (only TQT3 308 -> only tqllm.tqt3.code)
            out_all3 = root / "muse-all-tqt3.gguf"
            tqt_quant.main([
                "--model", str(model_dir),
                "--calib-manifest", str(manifest),
                "--out", str(out_all3),
                "--preset", "tqt3-3090",
                "--head-fmt", "tqt3",
                "--seqs", "4",
                "--seqlen", "16",
                "--batch", "4",
                "--group", "4",
                "--scales", "1",
            ])
            kv3, ts3, _ = read_gguf_full(out_all3)
            self.assertNotIn(mx.TQT_CODE_KEY, kv3)
            self.assertIn(mx.TQT3_CODE_KEY, kv3)
            self.assertEqual(ts3["output.weight"][1], mx.GGML_TQT3)

    def test_single_pass_multi_out_bit_identical(self):
        cfg = make_synthetic_muse_config(L=4, H=256, NH=2, NKV=1, HD=128, FF=384, V=128, window=4)
        W_np = make_synthetic_muse_weights_np(cfg, seed=31)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "hf"
            model_dir.mkdir()
            manifest = self._write_synthetic_hf_folder(model_dir, cfg, W_np)

            presets = ("tqt3-3090", "tqt3", "tqt3-mix", "tqt4")
            mg_paths = {p: root / f"mg-{p}.gguf" for p in presets}
            sp_paths = {p: root / f"sp-{p}.gguf" for p in presets}

            # Reference multi-group MuseRef path (--no-single-pass)
            for p in presets:
                tqt_quant.main([
                    "--model", str(model_dir),
                    "--calib-manifest", str(manifest),
                    "--out", str(mg_paths[p]),
                    "--preset", p,
                    "--no-single-pass",
                    "--seqs", "4",
                    "--seqlen", "16",
                    "--batch", "2",
                    "--group", "2",
                    "--scales", "2",
                ])

            # Single-pass --multi-out exporting all 4 presets in one pass
            multi_spec = ",".join(f"{p}={sp_paths[p]}" for p in presets)
            tqt_quant.main([
                "--model", str(model_dir),
                "--calib-manifest", str(manifest),
                "--multi-out", multi_spec,
                "--seqs", "4",
                "--seqlen", "16",
                "--batch", "2",
                "--scales", "2",
            ])

            for p in presets:
                mg_kv, mg_t, _ = read_gguf_full(mg_paths[p])
                sp_kv, sp_t, _ = read_gguf_full(sp_paths[p])
                self.assertEqual(sp_kv, mg_kv, f"KV mismatch for preset {p}")
                self.assertEqual(set(sp_t.keys()), set(mg_t.keys()), f"tensor keys mismatch for preset {p}")
                for name in mg_t:
                    self.assertEqual(sp_t[name][0], mg_t[name][0], f"{p}:{name} shape mismatch")
                    self.assertEqual(sp_t[name][1], mg_t[name][1], f"{p}:{name} type mismatch")
                    self.assertEqual(sp_t[name][2], mg_t[name][2], f"{p}:{name} bytes not bit-identical")
                self.assertTrue((root / f"sp-{p}.gguf.stats.json").is_file())

    def test_add_bos_token_null_respects_post_processor(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tj = {
                "added_tokens": [
                    {"id": 0, "content": "<|begin_of_text|>", "special": True},
                    {"id": 1, "content": "<|end_of_text|>", "special": True},
                    {"id": 2, "content": "<|eot|>", "special": True},
                ],
                "post_processor": {
                    "type": "Sequence",
                    "processors": [
                        {"type": "ByteLevel", "trim_offsets": False},
                        {
                            "type": "TemplateProcessing",
                            "single": [
                                {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                                {"Sequence": {"id": "A", "type_id": 0}},
                            ],
                        },
                    ],
                },
                "model": {"vocab": {"a": 3}, "merges": []},
            }
            tc = {"add_bos_token": None, "bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>"}
            (d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
            (d / "tokenizer_config.json").write_text(json.dumps(tc), encoding="utf-8")
            kvs = dict((k, v) for k, _, v in mx.build_muse_tokenizer_kv(d, 4))
            self.assertTrue(kvs["tokenizer.ggml.add_bos_token"])

    def test_sharded_work_mode_bit_identical(self):
        cfg = make_synthetic_muse_config(L=4, H=256, NH=2, NKV=1, HD=128, FF=384, V=128, window=4)
        W_np = make_synthetic_muse_weights_np(cfg, seed=43)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "hf"
            model_dir.mkdir()
            manifest = self._write_synthetic_hf_folder(model_dir, cfg, W_np)

            presets = ("tqt3-3090", "tqt3", "tqt3-mix", "tqt4")
            sp_paths = {p: root / f"sp-{p}.gguf" for p in presets}
            sh_paths = {p: root / f"sh-{p}.gguf" for p in presets}
            work_dir = root / "work"
            mm_sp = root / "mm-sp.gguf"
            mm_sh = root / "mm-sh.gguf"

            # Baseline single-pass --multi-out
            tqt_quant.main([
                "--model", str(model_dir),
                "--calib-manifest", str(manifest),
                "--multi-out", ",".join(f"{p}={sp_paths[p]}" for p in presets),
                "--seqs", "4",
                "--seqlen", "16",
                "--batch", "2",
                "--scales", "2",
                "--mmproj-out", str(mm_sp),
                "--mmproj-dtype", "bf16",
            ])

            # Step 1: --dump-work
            tqt_quant.main([
                "--model", str(model_dir),
                "--calib-manifest", str(manifest),
                "--dump-work", str(work_dir),
                "--seqs", "4",
                "--seqlen", "16",
                "--batch", "2",
                "--mmproj-out", str(mm_sh),
                "--mmproj-dtype", "bf16",
            ])
            self.assertEqual(mm_sh.read_bytes(), mm_sp.read_bytes())

            # Step 2: --quant-work across 2 disjoint layer shards + separate head worker (no --model!)
            multi_sh = ",".join(f"{p}={sh_paths[p]}" for p in presets)
            tqt_quant.main([
                "--quant-work", str(work_dir),
                "--layers", "0-1",
                "--multi-out", multi_sh,
                "--scales", "2",
            ])
            tqt_quant.main([
                "--quant-work", str(work_dir),
                "--layers", "2-3",
                "--multi-out", multi_sh,
                "--scales", "2",
            ])
            tqt_quant.main([
                "--quant-work", str(work_dir),
                "--quant-head",
                "--multi-out", multi_sh,
                "--scales", "2",
            ])

            # Step 3: --assemble-work (no --model!)
            tqt_quant.main([
                "--assemble-work", str(work_dir),
                "--multi-out", multi_sh,
            ])

            for p in presets:
                self.assertEqual(sh_paths[p].read_bytes(), sp_paths[p].read_bytes(), f"{p} GGUF not byte-identical")
                self.assertEqual(
                    (root / f"sh-{p}.gguf.stats.json").read_text(encoding="utf-8"),
                    (root / f"sp-{p}.gguf.stats.json").read_text(encoding="utf-8"),
                    f"{p} stats.json mismatch",
                )


if __name__ == "__main__":
    unittest.main()
