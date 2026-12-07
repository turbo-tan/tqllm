#!/usr/bin/env python3
"""Build a tqSense GGUF (tqsense_format.py): a Qwen3.5 base as the qwen35 GGUF engine reads it, plus one add-on per mode.

  tqsense_build.py BASE_HF OUT.gguf [--decide CKPT [--decide-rank 256]] [--embed TQDOC.gguf [--embed-rank 384]]

BASE_HF is the base's Hugging Face folder (Qwen/Qwen3.5-9B). Its text tower is written with the rules of llama.cpp's Qwen3.5
converter (src/core/hf/arch_qwen35.cpp): RMSNorms as 1 + w except the GDN output norm, A_log -> -exp(A_log), conv1d
[ch][1][k] -> [ch][k], GDN value heads in tiled order; matrices and the token table Q8_0, norms and GDN vectors F32.

--decide CKPT: a causal mode from a merged fine-tune of the base (Qwen3_5ForCausalLM, e.g. tqDecide). Every 2-D language
  matrix becomes the top-R singular part of (CKPT - base), B = U sqrt(S), A = sqrt(S) V^T; a small tensor that differs is
  stored as the mode's own value. The token table and the LM head must equal the base's.
--embed GGUF: an embedding mode from a pplx-embed-v2-context GGUF (tools/convert/pplx/pplx_context_to_gguf.py, e.g. tqDoc):
  its matrices and token table as low-rank add-ons of (GGUF - base), its norms / GDN vectors / conv as the mode's values,
  its contextual projection and pplx.* pooling metadata under the mode.
Run on a GPU box (the SVDs use torch; CPU works, slower). Mode names: --decide-name / --embed-name.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fmt = _load("tqsense_format", HERE / "tqsense_format.py")
pplx = _load("pplx_context_to_gguf", HERE.parent / "pplx" / "pplx_context_to_gguf.py")
P = "model.language_model."


class Layout:
    """GGUF names of the qwen35 text tower <-> Hugging Face names, and the GDN value-head tiling: GGUF head j (tiled,
    j = r * kh + g) is Hugging Face head g * (vh / kh) + r"""

    def __init__(self, tc):
        self.L, self.H = int(tc["num_hidden_layers"]), int(tc["hidden_size"])
        self.kh, self.vh = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"])
        self.kd, self.vd = int(tc["linear_key_head_dim"]), int(tc["linear_value_head_dim"])
        if self.vh % self.kh:
            raise ValueError("GDN value heads must be a multiple of the key heads")
        types = tc.get("layer_types") or ["full_attention" if (l + 1) % int(tc["full_attention_interval"]) == 0 else
                                          "linear_attention" for l in range(self.L)]
        self.full = [t == "full_attention" for t in types]
        self.order = [(j % self.kh) * (self.vh // self.kh) + j // self.kh for j in range(self.vh)]
        qk = 2 * self.kh * self.kd
        self.mats, self.vecs = {"token_embd.weight": (P + "embed_tokens.weight", None, None)}, {}
        self.vecs["output_norm.weight"] = (P + "norm.weight", "norm1", None)
        for l in range(self.L):
            s, d = f"{P}layers.{l}.", f"blk.{l}."
            self.vecs[d + "attn_norm.weight"] = (s + "input_layernorm.weight", "norm1", None)
            self.vecs[d + "post_attention_norm.weight"] = (s + "post_attention_layernorm.weight", "norm1", None)
            for g, h in (("ffn_gate", "gate_proj"), ("ffn_up", "up_proj"), ("ffn_down", "down_proj")):
                self.mats[d + g + ".weight"] = (s + "mlp." + h + ".weight", None, None)
            if self.full[l]:
                for g, h in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
                    self.mats[d + g + ".weight"] = (s + "self_attn." + h + ".weight", None, None)
                self.vecs[d + "attn_q_norm.weight"] = (s + "self_attn.q_norm.weight", "norm1", None)
                self.vecs[d + "attn_k_norm.weight"] = (s + "self_attn.k_norm.weight", "norm1", None)
                continue
            la = s + "linear_attn."
            vd = self.vd
            self.mats[d + "attn_qkv.weight"] = (la + "in_proj_qkv.weight", (vd, qk), None)
            self.mats[d + "attn_gate.weight"] = (la + "in_proj_z.weight", (vd, 0), None)
            self.mats[d + "ssm_alpha.weight"] = (la + "in_proj_a.weight", (1, 0), None)
            self.mats[d + "ssm_beta.weight"] = (la + "in_proj_b.weight", (1, 0), None)
            self.mats[d + "ssm_out.weight"] = (la + "out_proj.weight", None, (vd, 0))
            self.vecs[d + "ssm_a"] = (la + "A_log", "alog", (1, 0))
            self.vecs[d + "ssm_dt.bias"] = (la + "dt_bias", "plain", (1, 0))
            self.vecs[d + "ssm_conv1d.weight"] = (la + "conv1d.weight", "conv", (vd, qk))
            self.vecs[d + "ssm_norm.weight"] = (la + "norm.weight", "plain", None)

    def index(self, n, spec):
        """gather index: tiled[i] = grouped[index[i]] along an axis of n entries ([offset, offset + vh * block) reordered)"""
        idx = np.arange(n)
        if spec is None:
            return idx
        block, offset = spec
        for j, src in enumerate(self.order):
            idx[offset + j * block: offset + (j + 1) * block] = offset + src * block + np.arange(block)
        return idx

    def vector(self, name, x):
        """a Hugging Face small tensor as the GGUF stores it"""
        _, kind, spec = self.vecs[name]
        x = np.asarray(x, dtype=np.float32)
        if kind == "norm1":
            x = 1.0 + x
        elif kind == "alog":
            x = -np.exp(x)
        elif kind == "conv":
            x = x.reshape(x.shape[0], x.shape[-1])
        return np.ascontiguousarray(x[self.index(x.shape[0], spec)])

    def matrix(self, name, x):
        _, rs, cs = self.mats[name]
        x = x[self.index(x.shape[0], rs)]
        return np.ascontiguousarray(x[:, self.index(x.shape[1], cs)])

    def factors(self, name, b, a):
        """B [rows][r], A [r][cols] of a Hugging Face delta, reordered as matrix() reorders the delta"""
        _, rs, cs = self.mats[name]
        return np.ascontiguousarray(b[self.index(b.shape[0], rs)]), np.ascontiguousarray(a[:, self.index(a.shape[1], cs)])


def bf16_bits(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # nearest even


def sha256_files(paths):
    """sha256 of one file, or of "name sha256" lines over several (a sharded checkpoint)"""
    def one(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        return h.hexdigest()
    paths = sorted(Path(p) for p in paths)
    if len(paths) == 1:
        return one(paths[0])
    return hashlib.sha256("".join(f"{p.name} {one(p)}\n" for p in paths).encode()).hexdigest()


def checkpoint_files(snap):
    snap = Path(snap)
    idx = snap / "model.safetensors.index.json"
    if idx.exists():
        return sorted({snap / f for f in json.loads(idx.read_text())["weight_map"].values()})
    return [snap / "model.safetensors"]


class LowRank:
    """top-R singular part of a delta on the GPU (torch), B = U sqrt(S), A = sqrt(S) V^T, with the share of energy kept"""

    def __init__(self, device):
        import torch
        self.torch, self.device = torch, device

    def __call__(self, delta, rank):
        torch = self.torch
        d = torch.from_numpy(np.ascontiguousarray(delta, dtype=np.float32)).to(self.device)
        nrm = float(d.norm())
        if nrm == 0.0:
            return None
        amax = float(d.abs().max())
        if amax > 0: d = d / amax   # unit scale for the randomized SVD (its FP32 power iterations overflowed on BF16 inputs)
        r = min(rank, d.shape[0], d.shape[1])
        torch.manual_seed(0)
        if r >= min(d.shape) - 16:
            U, S, Vh = torch.linalg.svd(d, full_matrices=False)
            V = Vh.T
        else:
            try:
                U, S, V = torch.svd_lowrank(d, q=r + 16, niter=3)
                if not (torch.isfinite(U).all() and torch.isfinite(S).all() and torch.isfinite(V).all()):
                    raise RuntimeError("non-finite factors")
            except RuntimeError:
                # rank-deficient (e.g. a token table whose unused rows are identical): exact eigen-decomposition of the
                # small Gram matrix in FP64; d = U S V^T with V the eigenvectors of d^T d (or of d d^T for wide d)
                dd = d.double()
                tall = dd.shape[0] >= dd.shape[1]
                gram = dd.T @ dd if tall else dd @ dd.T
                ev, vec = torch.linalg.eigh(gram)
                ev, vec = ev.flip(0)[:r].clamp_min(0), vec.flip(1)[:, :r]
                S = ev.sqrt()
                inv = torch.where(S > 0, 1.0 / S, torch.zeros_like(S))
                if tall:
                    V = vec; U = (dd @ V) * inv
                else:
                    U = vec; V = (dd.T @ U) * inv
                U, S, V = U.float(), S.float(), V.float()
        U, S, V = U[:, :r], S[:r], V[:, :r]
        s = (S * amax).sqrt()
        b, a = U * s, (V * s).T
        kept = float(((b @ a).norm() / nrm) ** 2)
        return b.cpu().numpy(), a.contiguous().cpu().numpy(), kept


def shared_vocab(tokens, types, merges, gguf_path):
    """the base vocabulary with an embedding model's user-defined tokens where the base has none (pplx adds <|chunk_sep|>,
    which its document input matches in the text); its control tokens stay out (that input splits control tokens as text and
    takes its query prefix by id), so the causal modes tokenize as the base. Any other difference is an error."""
    import gguf
    f = gguf.GGUFReader(str(gguf_path)).fields
    et, ey = f["tokenizer.ggml.tokens"].contents(), f["tokenizer.ggml.token_type"].contents()
    em = f["tokenizer.ggml.merges"].contents() if "tokenizer.ggml.merges" in f else []
    if len(et) != len(tokens) or list(em) != list(merges):
        raise ValueError(f"{gguf_path}: its vocabulary is not the base's ({len(et)} vs {len(tokens)} tokens, or other merges)")
    added = []
    for i, (a, b) in enumerate(zip(tokens, et)):
        if a == b and types[i] == ey[i]:
            continue
        if types[i] == 5 and ey[i] == 4:  # unused in the base, user-defined in the embedding model
            tokens[i], types[i] = b, 4
            added.append(b)
        elif not (types[i] == 5 and ey[i] == 3):
            raise ValueError(f"{gguf_path}: token {i} is {b!r} (type {ey[i]}), the base's {a!r} (type {types[i]})")
    return added


def write_base(w, lay, st, tc, base_hf, chat_template, embed_gguf=None, log=print):
    """the base model's metadata, tokenizer and tensors (the qwen35 keys hf_map_qwen35 sets)"""
    A = "qwen35."
    u32 = lambda k, v: w.add_uint32(A + k, int(v))
    rope = tc["rope_parameters"]
    u32("block_count", lay.L); u32("nextn_predict_layers", 0)
    u32("context_length", tc["max_position_embeddings"])
    u32("embedding_length", lay.H); u32("feed_forward_length", tc["intermediate_size"])
    u32("attention.head_count", tc["num_attention_heads"]); u32("attention.head_count_kv", tc["num_key_value_heads"])
    u32("attention.key_length", tc["head_dim"]); u32("attention.value_length", tc["head_dim"])
    w.add_float32(A + "attention.layer_norm_rms_epsilon", float(tc["rms_norm_eps"]))
    u32("ssm.conv_kernel", tc["linear_conv_kernel_dim"]); u32("ssm.state_size", lay.vd); u32("ssm.group_count", lay.kh)
    u32("ssm.time_step_rank", lay.vh); u32("ssm.inner_size", lay.vh * lay.vd)
    u32("full_attention_interval", pplx.full_attention_interval(["full_attention" if f else "linear_attention" for f in lay.full]))
    w.add_float32(A + "rope.freq_base", float(rope["rope_theta"]))
    u32("rope.dimension_count", int(tc["head_dim"] * rope["partial_rotary_factor"]))
    w.add_array(A + "rope.dimension_sections", [int(x) for x in rope["mrope_section"]] + [0] * (4 - len(rope["mrope_section"])))
    vocab = int(tc["vocab_size"])
    tokens, types, merges, special, _ = pplx.tokenizer_metadata(Path(base_hf), vocab)
    if embed_gguf:
        added = shared_vocab(tokens, types, merges, embed_gguf)
        log(f"vocabulary: the base's, plus the embedding model's user-defined tokens {added}")
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("qwen35")
    w.add_token_list(tokens); w.add_token_types(types); w.add_token_merges(merges)
    if "eos_token" in special: w.add_eos_token_id(special["eos_token"])
    if "pad_token" in special: w.add_pad_token_id(special["pad_token"])
    if chat_template: w.add_chat_template(chat_template)
    import gguf
    from gguf import quants
    Q8, F32 = gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.F32
    base = {}
    def q8(name, x):
        w.add_tensor(name, quants.quantize(np.ascontiguousarray(x, dtype=np.float32), Q8), raw_dtype=Q8)
    for name, (hf, _, _) in lay.mats.items():
        q8(name, lay.matrix(name, st.f32(hf)))
    # a tied model (Qwen3.5 4B and smaller) gets its token table as output.weight: the engine's multi-token head needs one
    q8("output.weight", st.f32("lm_head.weight" if st.has("lm_head.weight") else P + "embed_tokens.weight"))
    for name, (hf, _, _) in lay.vecs.items():
        base[name] = lay.vector(name, st.f32(hf))
        w.add_tensor(name, base[name], raw_dtype=F32)
    return base


def add_lowrank(w, mode, name, f, stats):
    b, a, kept = f
    na, nb = fmt.lora_names(mode, name)
    w.add_tensor(na, a.astype(np.float16))                        # [r][cols] -> ne [cols, r]
    import gguf
    w.add_tensor(nb, bf16_bits(b), raw_dtype=gguf.GGMLQuantizationType.BF16)  # [rows][r] -> ne [r, rows]
    stats.append(kept)


def mode_meta(w, mode, kind, rank, source, sha, stats):
    w.add_string(fmt.mode_key(mode, "kind"), kind)
    w.add_uint32(fmt.mode_key(mode, "rank"), rank)
    w.add_float32(fmt.mode_key(mode, "scale"), 1.0)
    w.add_string(fmt.mode_key(mode, "source"), str(source))
    w.add_string(fmt.mode_key(mode, "sha256"), sha)
    if stats:
        w.add_float32(fmt.mode_key(mode, "energy_mean"), float(np.mean(stats)))
        w.add_float32(fmt.mode_key(mode, "energy_min"), float(np.min(stats)))


def add_causal_mode(w, mode, lay, st, base, ckpt, rank, lowrank, log):
    """the add-on of a merged fine-tune of the base (same Hugging Face names)"""
    ck = pplx.Checkpoint(ckpt)
    stats, values = [], 0
    for name, (hf, _, _) in lay.mats.items():
        x = ck.f32(hf)
        if name == "token_embd.weight":
            if not np.array_equal(x, st.f32(hf)):
                raise NotImplementedError(f"{mode}: the token table differs from the base (no causal token-table add-on yet)")
            continue
        f = lowrank(x - st.f32(hf), rank)
        if f is not None:
            add_lowrank(w, mode, name, lay.factors(name, f[0], f[1]) + (f[2],), stats)
    if ck.has("lm_head.weight") and st.has("lm_head.weight") and not np.array_equal(ck.f32("lm_head.weight"), st.f32("lm_head.weight")):
        raise NotImplementedError(f"{mode}: the LM head differs from the base (no LM-head add-on yet)")
    for name, (hf, _, _) in lay.vecs.items():
        v = lay.vector(name, ck.f32(hf))
        if not np.array_equal(v, base[name]):
            w.add_tensor(fmt.override_name(mode, name), v)
            values += 1
    mode_meta(w, mode, "causal", rank, Path(ckpt).name, sha256_files(checkpoint_files(ckpt)), stats)
    log(f"{mode}: {len(stats)} low-rank matrices (energy kept mean {np.mean(stats):.4f}, min {np.min(stats):.4f}), {values} own small tensors")


def add_embedding_mode(w, mode, lay, st, base, gguf_path, rank, lowrank, log):
    """the add-on of a pplx-embed-v2-context GGUF (pplx_context_to_gguf.py: grouped GDN value heads, norms 1 + w)"""
    import gguf
    from gguf import quants
    rd = gguf.GGUFReader(str(gguf_path))
    G = {t.name: t for t in rd.tensors}
    def g(name):
        t = G[name]
        x = np.array(t.data) if t.tensor_type == gguf.GGMLQuantizationType.F32 else quants.dequantize(t.data, t.tensor_type)
        return np.asarray(x, dtype=np.float32).reshape([int(v) for v in reversed(t.shape)])
    stats, values = [], 0
    for name, (hf, _, _) in lay.mats.items():
        e, b = g(name), st.f32(hf)
        if e.shape != b.shape or not np.isfinite(e).all() or not np.isfinite(b).all():
            raise ValueError(f"embed {name}: shape {e.shape} vs base {b.shape}, finite {np.isfinite(e).all()} / {np.isfinite(b).all()}")
        try:
            f = lowrank(e - b, rank)  # same (grouped) head order on both sides
        except Exception as ex:
            raise RuntimeError(f"embed {name}: low-rank failed ({ex}); |delta| max {float(np.abs(e - b).max())}") from ex
        if f is not None:
            add_lowrank(w, mode, name, lay.factors(name, f[0], f[1]) + (f[2],), stats)
    for name in lay.vecs:
        v = g(name)
        _, _, spec = lay.vecs[name]
        v = np.ascontiguousarray(v[lay.index(v.shape[0], spec)])  # the GGUF's values, value heads tiled
        if not np.array_equal(v, base[name]):
            w.add_tensor(fmt.override_name(mode, name), v)
            values += 1
    w.add_tensor(fmt.override_name(mode, "contextual.projection.weight"), g("contextual.projection.weight"))
    for k, fld in rd.fields.items():
        if not k.startswith("pplx."):
            continue
        v, key = fld.contents(), fmt.mode_key(mode, k)
        if isinstance(v, bool): w.add_bool(key, v)
        elif isinstance(v, str): w.add_string(key, v)
        elif isinstance(v, int): w.add_uint32(key, v)
        else: raise ValueError(f"{k}: unexpected value {v!r}")
    if not any(k.startswith("pplx.") for k in rd.fields):
        raise ValueError(f"{gguf_path}: no pplx.* pooling metadata (not a pplx_context_to_gguf.py file)")
    mode_meta(w, mode, "embedding", rank, Path(gguf_path).name, sha256_files([gguf_path]), stats)
    log(f"{mode}: {len(stats)} low-rank matrices (energy kept mean {np.mean(stats):.4f}, min {np.min(stats):.4f}), "
        f"{values} own small tensors + the contextual projection")


def build(base_hf, out, decide=None, decide_rank=256, embed=None, embed_rank=384, decide_name="decide", embed_name="embed",
          device=None, name="tqSense", log=print):
    import gguf
    base_hf = Path(base_hf)
    cfg = json.loads((base_hf / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    lay = Layout(tc)
    st = pplx.Checkpoint(base_hf)
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    lowrank = LowRank(device)
    modes = []
    if decide: modes.append(fmt.check_mode_name(decide_name))
    if embed: modes.append(fmt.check_mode_name(embed_name))
    if len(set(modes)) != len(modes):
        raise ValueError("two modes with one name")
    w = gguf.GGUFWriter(str(out), "qwen35", use_temp_file=False)
    w.add_string("general.name", name)
    tmpl = base_hf / "chat_template.jinja"
    if decide and (Path(decide) / "chat_template.jinja").exists():
        tmpl = Path(decide) / "chat_template.jinja"
    base = write_base(w, lay, st, tc, base_hf, tmpl.read_text() if tmpl.exists() else None, embed, log)
    w.add_uint32(f"{fmt.PREFIX}.version", fmt.VERSION)
    w.add_array(f"{fmt.PREFIX}.modes", modes)
    w.add_string(f"{fmt.PREFIX}.base.source", base_hf.name if base_hf.name not in ("", ".") else str(base_hf))
    w.add_string(f"{fmt.PREFIX}.base.sha256", sha256_files(checkpoint_files(base_hf)))
    if decide:
        add_causal_mode(w, decide_name, lay, st, base, decide, decide_rank, lowrank, log)
    if embed:
        add_embedding_mode(w, embed_name, lay, st, base, embed, embed_rank, lowrank, log)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_hf", type=Path, help="the base's Hugging Face folder (Qwen/Qwen3.5-9B)")
    ap.add_argument("output", type=Path)
    ap.add_argument("--decide", type=Path, help="merged causal fine-tune of the base (Hugging Face folder)")
    ap.add_argument("--decide-rank", type=int, default=256)
    ap.add_argument("--decide-name", default="decide")
    ap.add_argument("--embed", type=Path, help="pplx-embed-v2-context GGUF (pplx_context_to_gguf.py)")
    ap.add_argument("--embed-rank", type=int, default=384)
    ap.add_argument("--embed-name", default="embed")
    ap.add_argument("--name", default="tqSense", help="general.name")
    ap.add_argument("--device", default=None, help="torch device for the SVDs (default: cuda when available)")
    a = ap.parse_args(argv)
    build(a.base_hf, a.output, a.decide, a.decide_rank, a.embed, a.embed_rank, a.decide_name, a.embed_name, a.device, a.name,
          log=lambda s: print(s, file=sys.stderr, flush=True))


if __name__ == "__main__":
    main()
