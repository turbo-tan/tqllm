"""tools/convert/tqsense: tqsense_build.py and tqsense_merge.py on a toy Qwen3.5 (3 GDN layers + 1 full-attention layer)
with a toy causal fine-tune and a toy pplx embedding GGUF; tqsense_format.read_modes on the result."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

try:
    import numpy as np
    import gguf
    from gguf import quants
    import torch  # noqa: F401  (the builder's SVDs)
except ImportError as e:
    print(f"tqsense-format: skipped ({e.name} not installed)")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fmt = load("tqsense_format", "tools/convert/tqsense/tqsense_format.py")
build = load("tqsense_build", "tools/convert/tqsense/tqsense_build.py")
merge = load("tqsense_merge", "tools/convert/tqsense/tqsense_merge.py")

H, I, HD, KD, KH, VH, V = 64, 128, 32, 32, 2, 4, 16
TYPES = ["linear_attention"] * 3 + ["full_attention"]
P = "model.language_model."


def shapes():
    s = {P + "embed_tokens.weight": [V, H], P + "norm.weight": [H], "lm_head.weight": [V, H]}
    conv = 2 * KH * KD + VH * KD
    for l, t in enumerate(TYPES):
        p = f"{P}layers.{l}."
        s.update({p + "input_layernorm.weight": [H], p + "post_attention_layernorm.weight": [H],
                  p + "mlp.gate_proj.weight": [I, H], p + "mlp.up_proj.weight": [I, H], p + "mlp.down_proj.weight": [H, I]})
        if t == "full_attention":
            s.update({p + "self_attn.q_proj.weight": [2 * 2 * HD, H], p + "self_attn.k_proj.weight": [HD, H],
                      p + "self_attn.v_proj.weight": [HD, H], p + "self_attn.o_proj.weight": [H, 2 * HD],
                      p + "self_attn.q_norm.weight": [HD], p + "self_attn.k_norm.weight": [HD]})
        else:
            a = p + "linear_attn."
            s.update({a + "in_proj_qkv.weight": [conv, H], a + "in_proj_z.weight": [VH * KD, H],
                      a + "in_proj_a.weight": [VH, H], a + "in_proj_b.weight": [VH, H], a + "out_proj.weight": [H, VH * KD],
                      a + "A_log": [VH], a + "dt_bias": [VH], a + "conv1d.weight": [conv, 1, 4], a + "norm.weight": [KD]})
    return s


def write_st(path, values):
    header, payload = {}, bytearray()
    for k, v in values.items():
        b = len(payload); payload.extend(np.ascontiguousarray(v, dtype=np.float32).tobytes())
        header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [b, len(payload)]}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def tc():
    return {"hidden_size": H, "intermediate_size": I, "num_hidden_layers": len(TYPES), "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": HD, "rms_norm_eps": 1e-6, "vocab_size": V, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": KD, "linear_value_head_dim": KD, "linear_num_key_heads": KH,
            "linear_num_value_heads": VH, "full_attention_interval": 4, "layer_types": TYPES, "max_position_embeddings": 128,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1]}}


def hf_folder(root, values, causal=False):
    root.mkdir(parents=True)
    write_st(root / "model.safetensors", values)
    cfg = {"architectures": ["Qwen3_5ForCausalLM" if causal else "Qwen3_5ForConditionalGeneration"], "text_config": tc()}
    (root / "config.json").write_text(json.dumps(cfg))
    vocab = {chr(97 + i): i for i in range(V - 4)}  # ids V - 4, V - 3 unused
    added = [{"id": V - 2, "content": "<|im_start|>", "special": True}, {"id": V - 1, "content": "<|im_end|>", "special": True}]
    (root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab, "merges": []}, "added_tokens": added}))
    (root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    (root / "chat_template.jinja").write_text("{{ messages }}")


def low_rank_delta(rng, shape, r, scale=0.05):
    return (rng.standard_normal((shape[0], r)) @ rng.standard_normal((r, shape[1])) * (scale / np.sqrt(r))).astype(np.float32)


def dense(t):
    return merge.dense(t)


class TqSenseFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        rng = np.random.default_rng(1)
        cls.base = {k: rng.standard_normal(s).astype(np.float32) * 0.1 for k, s in shapes().items()}
        # causal fine-tune: rank-3 deltas on every language matrix, one GDN output norm changed, token table and head kept
        cls.dec = dict(cls.base)
        for k, v in cls.base.items():
            if v.ndim == 2 and "embed_tokens" not in k and k != "lm_head.weight":
                cls.dec[k] = v + low_rank_delta(rng, v.shape, 3)
        cls.gn = f"{P}layers.1.linear_attn.norm.weight"
        cls.dec[cls.gn] = cls.base[cls.gn] + 0.01
        hf_folder(d / "base", cls.base)
        hf_folder(d / "decide", {k: v for k, v in cls.dec.items()}, causal=True)
        # embedding model GGUF as pplx_context_to_gguf.py writes it: grouped value heads, norms 1 + w, rank-5 deltas
        lay = build.Layout(tc())
        cls.emb_m, cls.emb_v = {}, {}
        w = gguf.GGUFWriter(str(d / "doc.gguf"), "qwen35")
        for name, (hf, _, _) in lay.mats.items():
            x = (cls.base[hf] + low_rank_delta(rng, cls.base[hf].shape, 5)).astype(np.float32)
            cls.emb_m[name] = x
            w.add_tensor(name, x)
        for name, (hf, kind, _) in lay.vecs.items():
            x = cls.base[hf] + rng.standard_normal(cls.base[hf].shape).astype(np.float32) * 0.01
            x = 1.0 + x if kind == "norm1" else -np.exp(x) if kind == "alog" else x.reshape(x.shape[0], -1) if kind == "conv" else x
            cls.emb_v[name] = x.astype(np.float32)
            w.add_tensor(name, cls.emb_v[name])
        cls.proj = rng.standard_normal((8, H)).astype(np.float32)
        w.add_tensor("contextual.projection.weight", cls.proj)
        # the base's vocabulary plus a control token and a user-defined one at unused ids (pplx's [Q] and <|chunk_sep|>)
        toks = [chr(97 + i) for i in range(V - 4)] + ["[Q] ", "<|chunk_sep|>", "<|im_start|>", "<|im_end|>"]
        w.add_tokenizer_model("gpt2"); w.add_token_list(toks); w.add_token_types([1] * (V - 4) + [3, 4, 3, 3]); w.add_token_merges([])
        w.add_uint32("pplx.embedding_length", 8); w.add_string("pplx.query_prefix", "[Q] ")
        w.add_bool("pplx.attention_causal", False); w.add_uint32("pplx.query_prefix_token_id", 3)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        cls.out = d / "tqsense.gguf"
        build.build(d / "base", cls.out, decide=d / "decide", decide_rank=4, embed=d / "doc.gguf", embed_rank=6, device="cpu",
                    log=lambda s: None)
        cls.rd = gguf.GGUFReader(str(cls.out))
        cls.modes = fmt.read_modes(cls.rd)
        cls.lay = lay
        cls.T = {t.name: t for t in cls.rd.tensors}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_modes_and_metadata(self):
        self.assertEqual(list(self.modes), ["decide", "embed"])
        d, e = self.modes["decide"], self.modes["embed"]
        self.assertEqual((d["kind"], d["rank"], d["scale"]), ("causal", 4, 1.0))
        self.assertEqual((e["kind"], e["rank"]), ("embedding", 6))
        self.assertEqual(len(d["sha256"]), 64)
        self.assertEqual(e["meta"]["pplx.embedding_length"], 8)
        self.assertFalse(any(k.startswith("pplx.") for k in self.rd.fields), "a top-level pplx.* would make it an embedding-only file")
        self.assertEqual(len(self.rd.fields["tqsense.base.sha256"].contents()), 64)

    def test_vocabulary_takes_the_embedding_models_user_defined_tokens(self):
        toks, types = self.rd.fields["tokenizer.ggml.tokens"].contents(), self.rd.fields["tokenizer.ggml.token_type"].contents()
        self.assertEqual((toks[V - 3], types[V - 3]), ("<|chunk_sep|>", 4), "a user-defined token the base lacks joins the vocabulary")
        self.assertEqual(types[V - 4], 5, "a control token the base lacks stays out (the causal modes tokenize as the base)")
        self.assertEqual(toks[V - 1], "<|im_end|>")

    def test_names_parse_back(self):
        a, b = fmt.lora_names("decide", "blk.0.attn_qkv.weight")
        self.assertEqual(fmt.parse_name(a, {"decide"}), ("decide", "blk.0.attn_qkv.weight", "lora_a"))
        self.assertEqual(fmt.parse_name(b, {"decide"}), ("decide", "blk.0.attn_qkv.weight", "lora_b"))
        self.assertEqual(fmt.parse_name("tqsense.embed.blk.1.ssm_a", {"embed"}), ("embed", "blk.1.ssm_a", "value"))
        self.assertIsNone(fmt.parse_name("blk.0.ssm_a", {"embed"}))
        with self.assertRaises(ValueError):
            fmt.parse_name("tqsense.other.blk.0.ssm_a", {"embed"})
        with self.assertRaises(ValueError):
            fmt.check_mode_name("base")

    def test_base_tiled_like_llama_cpp(self):
        # value head j (tiled) is grouped head (j % KH) * (VH / KH) + j // KH: the rows of ssm_a, and the value rows of attn_qkv
        hf = self.base[f"{P}layers.0.linear_attn.A_log"]
        want = -np.exp(hf[[(j % KH) * (VH // KH) + j // KH for j in range(VH)]])
        np.testing.assert_array_equal(dense(self.T["blk.0.ssm_a"]), want.astype(np.float32))
        q = dense(self.T["blk.0.attn_qkv.weight"])
        x = self.base[f"{P}layers.0.linear_attn.in_proj_qkv.weight"]
        np.testing.assert_allclose(q[2 * KH * KD + KD: 2 * KH * KD + 2 * KD], x[2 * KH * KD + 2 * KD: 2 * KH * KD + 3 * KD], atol=2e-3)  # tiled head 1 = grouped head 2
        np.testing.assert_allclose(dense(self.T["blk.0.attn_norm.weight"]), 1.0 + self.base[f"{P}layers.0.input_layernorm.weight"])
        self.assertIn("output.weight", self.T)

    def test_decide_addon_is_the_delta(self):
        lora = self.modes["decide"]["lora"]
        self.assertEqual(len(lora), len(self.lay.mats) - 1)  # every matrix but the unchanged token table
        for name, (a, b) in lora.items():
            hf = self.lay.mats[name][0]
            want = self.lay.matrix(name, self.dec[hf] - self.base[hf])
            got = dense(b) @ dense(a)
            np.testing.assert_allclose(got, want, atol=1e-2 * np.abs(want).max(), err_msg=name)
        self.assertEqual(set(self.modes["decide"]["values"]), {"blk.1.ssm_norm.weight"})
        np.testing.assert_array_equal(dense(self.modes["decide"]["values"]["blk.1.ssm_norm.weight"]), self.dec[self.gn])

    def test_embed_addon_values_and_projection(self):
        e = self.modes["embed"]
        self.assertIn("token_embd.weight", e["lora"])
        name = "blk.2.ssm_out.weight"  # columns tiled
        a, b = e["lora"][name]
        want = self.lay.matrix(name, self.emb_m[name] - self.base[self.lay.mats[name][0]])
        np.testing.assert_allclose(dense(b) @ dense(a), want, atol=1e-2 * np.abs(want).max())
        tiled = [(j % KH) * (VH // KH) + j // KH for j in range(VH)]
        np.testing.assert_array_equal(dense(e["values"]["blk.0.ssm_dt.bias"]), self.emb_v["blk.0.ssm_dt.bias"][tiled])
        np.testing.assert_array_equal(dense(e["values"]["contextual.projection.weight"]), self.proj)
        self.assertEqual(len(e["values"]), len(self.lay.vecs) + 1)

    def test_merge(self):
        with tempfile.TemporaryDirectory() as d:
            plain, merged = Path(d) / "base.gguf", Path(d) / "decide.gguf"
            merge.merge(self.out, "base", plain)
            merge.merge(self.out, "decide", merged, f32=True)
            rb, rm = gguf.GGUFReader(str(plain)), gguf.GGUFReader(str(merged))
            self.assertFalse(any(t.name.startswith("tqsense.") for t in rb.tensors))
            self.assertFalse(any(k.startswith("tqsense.") for k in rb.fields))
            Tb = {t.name: t for t in rb.tensors}
            for t in self.rd.tensors:
                if not t.name.startswith("tqsense."):
                    self.assertEqual(bytes(np.asarray(Tb[t.name].data).tobytes()), bytes(np.asarray(t.data).tobytes()), t.name)
            Tm = {t.name: t for t in rm.tensors}
            a, b = self.modes["decide"]["lora"]["blk.3.attn_q.weight"]
            np.testing.assert_allclose(dense(Tm["blk.3.attn_q.weight"]), dense(self.T["blk.3.attn_q.weight"]) + dense(b) @ dense(a), rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(dense(Tm["blk.1.ssm_norm.weight"]), self.dec[self.gn])
            with self.assertRaises(ValueError):
                merge.merge(self.out, "embed", Path(d) / "x.gguf")


if __name__ == "__main__":
    unittest.main()
