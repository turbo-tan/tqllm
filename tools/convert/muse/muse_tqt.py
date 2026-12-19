"""Muse-Glimmer-1.5 BF16 reference forward pass and TQT v2 quantizer."""

import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

_CONVERT_DIR = Path(__file__).resolve().parents[1]
if str(_CONVERT_DIR) not in sys.path:
    sys.path.insert(0, str(_CONVERT_DIR))
if __name__ == "__main__" and not __package__:
    __package__ = "muse"

for _sub in ("qwen35", "inkling2"):
    _p = str(_CONVERT_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tqt  # noqa: E402
import tqt3  # noqa: E402
import tqv12  # noqa: E402

from .export_gguf import (  # noqa: E402
    GGML_F32,
    GGML_Q8_0,
    MUSE_PRESETS,
    build_muse_gguf_metadata,
    build_muse_tokenizer_kv,
    q8_0_bytes,
    write_gguf_file,
    write_muse_mmproj_gguf,
    write_muse_overlay_gguf,
)

# TQT v2 role damping (median of diag(H))
MUSE_DAMP = {"qkvg": 0.1, "o": 0.1, "gu": 0.3, "down": 0.3, "head": 0.1}

CODECS = {"tqt": tqt, "tqt3": tqt3}

ROLE_MODULES = {
    "qkvg": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"),
    "o": ("self_attn.o_proj",),
    "gu": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}

ENGINE_NAMES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.gate_proj": "attn_gate",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def is_muse_config(cfg):
    """Return True when HF config.json describes Muse-Glimmer."""
    archs = cfg.get("architectures") or []
    if any(a in ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM") for a in archs):
        return True
    tc = cfg.get("text_config", cfg)
    for m in (cfg.get("model_type"), tc.get("model_type")):
        if m in ("muse_glimmer", "muse-glimmer"):
            return True
    return False


def _extract_theta_val(entry):
    if isinstance(entry, (int, float)):
        return float(entry)
    if isinstance(entry, dict) and isinstance(entry.get("rope_theta"), (int, float)):
        return float(entry["rope_theta"])
    return None


def _extract_rope_thetas(tc):
    swa_theta = tc.get("rope_theta_swa")
    global_theta = tc.get("rope_theta_global")

    lrt = tc.get("layer_rope_theta")
    if isinstance(lrt, dict):
        if swa_theta is None:
            swa_theta = _extract_theta_val(lrt.get("sliding_attention"))
        if global_theta is None:
            global_theta = _extract_theta_val(lrt.get("full_attention"))
    elif isinstance(lrt, list) and lrt:
        vals = [v for v in (_extract_theta_val(x) for x in lrt) if v is not None]
        if swa_theta is None:
            pos = [v for v in vals if v > 0.0]
            if pos:
                swa_theta = pos[0]
        if global_theta is None and any(v == 0.0 for v in vals):
            global_theta = 0.0
    elif isinstance(lrt, (int, float)) and float(lrt) > 0.0:
        if swa_theta is None:
            swa_theta = float(lrt)

    rp = tc.get("rope_parameters")
    if isinstance(rp, dict):
        if swa_theta is None and "sliding_attention" in rp:
            swa_theta = _extract_theta_val(rp["sliding_attention"])
        if global_theta is None and "full_attention" in rp:
            global_theta = _extract_theta_val(rp["full_attention"])
        if swa_theta is None:
            swa_theta = _extract_theta_val(rp)

    if swa_theta is None:
        swa_theta = tc.get("rope_theta", 500000.0)
    if global_theta is None:
        global_theta = 0.0
    return float(swa_theta), float(global_theta)


def normalize_muse_config(cfg):
    """Normalize nested or flat Muse-Glimmer HF config.json into a flat parameter dict."""
    tc = dict(cfg.get("text_config", cfg))
    L = int(tc["num_hidden_layers"])
    H = int(tc["hidden_size"])
    NH = int(tc["num_attention_heads"])
    NKV = int(tc["num_key_value_heads"])
    HD = int(tc.get("head_dim", H // NH))
    FF = int(tc["intermediate_size"])
    V = int(tc["vocab_size"])

    if "layer_types" in tc and isinstance(tc["layer_types"], list):
        if len(tc["layer_types"]) != L:
            raise ValueError(f"layer_types length {len(tc['layer_types'])} != {L}")
        is_swa = [t == "sliding_attention" for t in tc["layer_types"]]
    elif "sliding_window_pattern" in tc:
        pat = tc["sliding_window_pattern"]
        if isinstance(pat, list):
            if len(pat) != L:
                raise ValueError(f"sliding_window_pattern length {len(pat)} != {L}")
            is_swa = [bool(v) for v in pat]
        else:
            p = int(pat)
            is_swa = [(i % p) < (p - 1) for i in range(L)]
    else:
        is_swa = [(i % 4) < 3 for i in range(L)]

    rope_swa, rope_global = _extract_rope_thetas(tc)
    default_out_mult = 1.0 / math.sqrt(float(H) / float(NKV * HD))
    out_mult = float(tc.get("output_multiplier", tc.get("logit_scale", default_out_mult)))

    return {
        "model_name": cfg.get("_name_or_path", tc.get("_name_or_path", "Muse-Glimmer-1.5-30B")),
        "hidden_size": H,
        "intermediate_size": FF,
        "num_hidden_layers": L,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "vocab_size": V,
        "max_position_embeddings": int(tc.get("max_position_embeddings", 1048576)),
        "sliding_window": int(tc.get("sliding_window", 2048)),
        "is_swa_layer": is_swa,
        "rope_theta_swa": rope_swa,
        "rope_theta_global": rope_global,
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
        "post_norm_eps": float(tc.get("post_norm_eps", 1e-8)),
        "qk_scale_factor": float(tc.get("qk_scale_factor", 3.87)),
        "output_multiplier": out_mult,
        "final_logit_softcapping": float(tc.get("final_logit_softcapping", 20.0)),
        "bos_token_id": tc.get("bos_token_id", cfg.get("bos_token_id")),
        "eos_token_id": tc.get("eos_token_id", cfg.get("eos_token_id")),
        "pad_token_id": tc.get("pad_token_id", cfg.get("pad_token_id")),
    }


def detect_muse_text_prefix(keys):
    """Detect whether HF keys use 'model.language_model.' (multimodal) or 'model.' (text-only)."""
    for k in keys:
        if k.startswith("model.language_model."):
            return "model.language_model."
    return "model."


def _is_text_weight_key(key):
    if key == "lm_head.weight":
        return True
    if key.startswith("model.language_model."):
        return True
    if key.startswith("model.") and not key.startswith(
        ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
    ):
        return True
    return False


def _is_vision_weight_key(key):
    return key.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."))


def load_muse_weights(model_dir, device="cpu", include_vision=False):
    """Load Muse-Glimmer weights from safetensors shards as BF16 tensors on `device`."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    model_dir = Path(model_dir)
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted({str(model_dir / f) for f in weight_map.values()})
    else:
        shard_files = sorted(glob.glob(str(model_dir / "*.safetensors")))
    if not shard_files:
        raise FileNotFoundError(f"no safetensors shards found in {model_dir}")

    text_w = {}
    vision_w = {}
    for sf in shard_files:
        with safe_open(sf, framework="pt") as s:
            for k in s.keys():  # noqa: SIM118
                if _is_text_weight_key(k):
                    text_w[k] = s.get_tensor(k).to(torch.bfloat16).to(device)
                elif include_vision and _is_vision_weight_key(k):
                    vision_w[k] = s.get_tensor(k).cpu()
    return (text_w, vision_w) if include_vision else text_w


def _rms_scaleless(x, eps):
    import torch  # noqa: PLC0415

    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _rms_weighted(x, w, eps, offset=0.0):
    import torch  # noqa: PLC0415

    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    scale = w.float() + offset if offset != 0.0 else w.float()
    return (scale * (xf * inv)).to(x.dtype)


def _apply_neox_rope(x, pos, inv_freq):
    """Apply NeoX rotate_half RoPE to x [B, T, heads, HD] using pos [T] and inv_freq [HD/2]."""
    import torch  # noqa: PLC0415

    freqs = torch.outer(pos.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, :, None, :]
    sin = emb.sin()[None, :, None, :]
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class MuseRef:
    """Exact BF16 Muse-Glimmer-1.5 forward pass with layer-by-layer input hooks for Hessian collection.

    Supports both resident GPU weights and CPU-resident weights streamed layer-by-layer to `exec_device`
    so 30B calibration runs cleanly on a single 24 GB GPU.
    """

    def __init__(self, weights, mcfg, exec_device="cuda", prefix=None):
        import torch  # noqa: PLC0415

        self.W = weights
        self.c = mcfg
        self.dev = torch.device(exec_device)
        self.prefix = prefix or detect_muse_text_prefix(weights.keys())
        hd = mcfg["head_dim"]
        theta_swa = mcfg["rope_theta_swa"]
        self.inv_swa = 1.0 / (theta_swa ** (torch.arange(0, hd, 2, device=self.dev, dtype=torch.float32) / hd))

    def _w(self, name):
        t = self.W[name]
        return t if t.device == self.dev else t.to(self.dev, non_blocking=True)

    def _layer_w(self, layer_idx):
        p = f"{self.prefix}layers.{layer_idx}."
        names = (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        )
        return {n: self._w(p + n) for n in names}

    def _swa_mask(self, T, device):
        import torch  # noqa: PLC0415

        window = self.c["sliding_window"]
        if window > 0 and T > window:
            pos = torch.arange(T, device=device)
            qi = pos[:, None]
            ki = pos[None, :]
            return (ki <= qi) & ((qi - ki) < window)
        return None

    def _embed(self, ids):
        emb_w = self.W[self.prefix + "embed_tokens.weight"]
        if emb_w.device == ids.device:
            x = emb_w[ids]
        else:
            x = emb_w[ids.cpu()].to(self.dev)
        return _rms_scaleless(x, self.c["rms_norm_eps"])

    def forward_layer(self, x, layer_idx, pos, swa_mask=None, hook=None, lw=None):
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415, N812

        c = self.c
        B, T, _ = x.shape
        NH = c["num_attention_heads"]
        NKV = c["num_key_value_heads"]
        HD = c["head_dim"]
        eps = c["rms_norm_eps"]
        post_eps = c["post_norm_eps"]
        qk_scale = c["qk_scale_factor"]
        attn_scale = 1.0 / math.sqrt(float(HD))
        is_swa = c["is_swa_layer"][layer_idx]

        own_lw = lw is None
        if own_lw:
            lw = self._layer_w(layer_idx)

        h = _rms_weighted(x, lw["input_layernorm.weight"], eps, offset=1.0)
        if hook is not None:
            hook(layer_idx, "qkvg", h)

        q = (h @ lw["self_attn.q_proj.weight"].T).view(B, T, NH, HD)
        k = (h @ lw["self_attn.k_proj.weight"].T).view(B, T, NKV, HD)
        v = (h @ lw["self_attn.v_proj.weight"].T).view(B, T, NKV, HD)
        g = h @ lw["self_attn.gate_proj.weight"].T

        q = (_rms_scaleless(q, eps).float() * qk_scale).to(q.dtype)
        k = _rms_scaleless(k, eps)

        if is_swa:
            q = _apply_neox_rope(q, pos, self.inv_swa)
            k = _apply_neox_rope(k, pos, self.inv_swa)

        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if is_swa and swa_mask is not None:
            o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=swa_mask, scale=attn_scale, enable_gqa=True)
        else:
            o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=attn_scale, enable_gqa=True)
        o = o.transpose(1, 2).reshape(B, T, NH * HD)
        o = (o.float() * torch.sigmoid(g.float())).to(o.dtype)
        if hook is not None:
            hook(layer_idx, "o", o)

        proj = o @ lw["self_attn.o_proj.weight"].T
        x = x + _rms_weighted(proj, lw["post_attention_layernorm.weight"], post_eps, offset=1.0)

        h = _rms_weighted(x, lw["pre_feedforward_layernorm.weight"], eps, offset=1.0)
        if hook is not None:
            hook(layer_idx, "gu", h)

        fg = h @ lw["mlp.gate_proj.weight"].T
        fu = h @ lw["mlp.up_proj.weight"].T
        a = (F.silu(fg.float()) * fu.float()).to(h.dtype)
        if hook is not None:
            hook(layer_idx, "down", a)

        proj = a @ lw["mlp.down_proj.weight"].T
        x = x + _rms_weighted(proj, lw["post_feedforward_layernorm.weight"], post_eps, offset=1.0)
        if own_lw:
            del lw
        return x

    def forward(self, ids, hook=None, return_logits=False):
        import torch  # noqa: PLC0415

        c = self.c
        _, T = ids.shape
        L = c["num_hidden_layers"]
        eps = c["rms_norm_eps"]
        pos = torch.arange(T, device=ids.device)
        swa_mask = self._swa_mask(T, ids.device)

        x = self._embed(ids)
        for l in range(L):
            x = self.forward_layer(x, l, pos, swa_mask=swa_mask, hook=hook)

        # Final norm (MuseGlimmerRMSNorm) is unfolded: offset = 0.0
        h = _rms_weighted(x, self._w(self.prefix + "norm.weight"), eps, offset=0.0)
        if hook is not None:
            hook(-1, "head", h)

        if not return_logits:
            return None
        logits = (h @ self._w("lm_head.weight").T).float() * c["output_multiplier"]
        cap = c["final_logit_softcapping"]
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        return logits


def build_calib_ids_from_sources(tok, wiki_path, srcdir, seqs=256, seqlen=1024, seed=0):
    """Build balanced calibration matrix [seqs, seqlen] from WikiText-2 train + repo code."""
    rng = np.random.RandomState(seed)
    lines = Path(wiki_path).read_text(encoding="utf-8", errors="replace").splitlines()
    passages, cur = [], ""
    for ln in lines:
        s = ln.strip()
        if s.startswith("= ") and not s.startswith("= = "):
            cur = ""
            continue
        if not s or s.startswith("= ="):
            continue
        cur = (cur + "\n" + s).strip()
        if len(cur) > 3500:
            passages.append(cur)
            cur = ""
    if cur:
        passages.append(cur)

    files = sorted(
        p for p in Path(srcdir).rglob("*")
        if p.is_file() and p.suffix in (".cpp", ".cu", ".hpp", ".cuh", ".py", ".md") and p.stat().st_size > 2000
    )
    rng.shuffle(passages)
    rng.shuffle(files)

    need_total = seqs * seqlen
    half = need_total // 2
    wiki_ids, code_ids = [], []
    for p in passages:
        if len(wiki_ids) >= half:
            break
        wiki_ids.extend(tok(p, add_special_tokens=False)["input_ids"])
    for f in files:
        if len(code_ids) >= need_total - min(half, len(wiki_ids)):
            break
        code_ids.extend(tok(f.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)["input_ids"])

    combined = wiki_ids[:half] + code_ids[: need_total - min(half, len(wiki_ids))]
    if len(combined) < need_total:
        raise SystemExit(f"calibration corpus produced {len(combined)} tokens, {need_total} needed")
    return np.array(combined[:need_total], dtype=np.int64).reshape(seqs, seqlen)


def load_muse_calib_ids(model_dir, calib_path="", calib_manifest="", wiki_path="", srcdir="", seqs=256, seqlen=1024):
    """Load calibration token matrix [seqs, seqlen] int64."""
    if calib_manifest:
        raw = json.loads(Path(calib_manifest).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw["sequences"]
        rows = [list(map(int, r[:seqlen])) for r in raw if len(r) >= seqlen]
        if len(rows) < seqs:
            raise SystemExit(f"{calib_manifest}: {len(rows)} sequences of length >= {seqlen}, {seqs} needed")
        return np.array(rows[:seqs], dtype=np.int64)

    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if wiki_path and srcdir:
        return build_calib_ids_from_sources(tok, wiki_path, srcdir, seqs=seqs, seqlen=seqlen)
    if not calib_path:
        raise SystemExit("must specify --calib, --calib-manifest, or both --wiki and --srcdir")
    text = Path(calib_path).read_text(encoding="utf-8", errors="replace")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    need = seqs * seqlen
    if len(ids) < need:
        raise SystemExit(f"{calib_path}: {len(ids)} tokens, {need} needed")
    return np.array(ids[:need], dtype=np.int64).reshape(seqs, seqlen)


def _quantize_matrix_chunked(Wf, Hr, damp, codec, scales, order=True, refit=True, chunk_rows=32768):
    """Quantize Wf [N, K] float32 under rotated Hessian Hr [K, K], chunking rows to bound peak VRAM."""
    import torch  # noqa: PLC0415

    N, K = Wf.shape
    gammas = codec.gammas(scales)
    num_chunks = []
    den_chunks = []
    if N <= chunk_rows:
        Wr = tqv12.rot_last(Wf)
        s, st, Q = tqt.gptq(
            Wr, Hr, damp=damp, gammas=gammas, damp_form="median", order=order, refit=refit, codec=codec
        )
        err = tqv12.rel_err(Q, Wr, Hr)
        raw = codec.pack(s.cpu().numpy(), st.cpu().numpy())
        return raw, err

    Hd = Hr.double()
    nb = K // tqt.BLOCK
    raw_out = np.empty((N, nb * codec.BLOCK_BYTES), dtype=np.uint8)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        Wr = tqv12.rot_last(Wf[r0:r1])
        s, st, Q = tqt.gptq(
            Wr, Hr, damp=damp, gammas=gammas, damp_form="median", order=order, refit=refit, codec=codec
        )
        d = (Q - Wr).double()
        w = Wr.double()
        num_chunks.append(float(((d @ Hd) * d).sum()))
        den_chunks.append(float(((w @ Hd) * w).sum()))
        raw_out[r0:r1] = codec.pack(s.cpu().numpy(), st.cpu().numpy())
        del Wr, Q, s, st, d, w
    err = sum(num_chunks) / max(sum(den_chunks), 1e-30)
    return raw_out, err


def parse_multi_out(spec):
    """Parse '--multi-out PRESET=PATH,...' into [(preset, Path(path)), ...]."""
    if not spec:
        return []
    if isinstance(spec, dict):
        items = list(spec.items())
    elif isinstance(spec, (list, tuple)):
        items = list(spec)
    else:
        items = []
        for entry in str(spec).split(","):
            entry = entry.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(f"invalid --multi-out entry {entry!r}; expected PRESET=PATH")
            k, v = entry.split("=", 1)
            items.append((k.strip(), v.strip()))
    seen = set()
    out = []
    for preset, path in items:
        if preset not in MUSE_PRESETS:
            raise ValueError(f"unknown Muse preset {preset!r} in --multi-out; choose from {sorted(MUSE_PRESETS)}")
        if not str(path):
            raise ValueError(f"empty output path for preset {preset!r} in --multi-out")
        if preset in seen:
            raise ValueError(f"duplicate preset {preset!r} in --multi-out")
        seen.add(preset)
        out.append((preset, Path(path)))
    return out


def _resolve_preset_plan(preset, head_fmt="auto"):
    if preset not in MUSE_PRESETS:
        raise ValueError(f"unknown Muse preset {preset!r}; choose from {sorted(MUSE_PRESETS)}")
    plan = dict(MUSE_PRESETS[preset])
    if head_fmt != "auto":
        if head_fmt not in CODECS:
            raise ValueError(f"unknown head_fmt {head_fmt!r}; choose from ('auto', 'tqt', 'tqt3')")
        plan["head"] = head_fmt
    return plan


def _write_standalone_from_buffers(
    out_path,
    preset,
    mcfg,
    model_dir,
    emb_tensor,
    out_norm_tensor,
    layer_norms,
    qk_q,
    qk_k,
    quant_for_plan,
    stats_for_plan,
    tokenizer_kv=None,
):
    L = mcfg["num_hidden_layers"]
    HD = mcfg["head_dim"]
    tensors = [emb_tensor, out_norm_tensor, quant_for_plan("head", "output.weight")]
    for l in range(L):
        bp = f"blk.{l}."
        for gg_n in ("attn_norm.weight", "attn_post_norm.weight", "ffn_norm.weight", "ffn_post_norm.weight"):
            ne_n, data_n = layer_norms[l][gg_n]
            tensors.append((bp + gg_n, ne_n, GGML_F32, data_n))
        tensors.append((bp + "attn_q_norm.weight", (HD,), GGML_F32, qk_q))
        tensors.append((bp + "attn_k_norm.weight", (HD,), GGML_F32, qk_k))
        for role, suffix in (
            ("qkvg", "attn_q.weight"),
            ("qkvg", "attn_k.weight"),
            ("qkvg", "attn_v.weight"),
            ("qkvg", "attn_gate.weight"),
            ("o", "attn_output.weight"),
            ("gu", "ffn_gate.weight"),
            ("gu", "ffn_up.weight"),
            ("down", "ffn_down.weight"),
        ):
            tensors.append(quant_for_plan(role, bp + suffix))

    kvs = build_muse_gguf_metadata(
        mcfg,
        tensor_types=[t for _, _, t, _ in tensors],
        model_dir=None if tokenizer_kv is not None else (model_dir if model_dir else None),
        interleaved_rope=False,
    )
    if tokenizer_kv is not None:
        kvs.extend(tokenizer_kv)
    out_path = Path(out_path)
    nbytes = write_gguf_file(out_path, kvs, tensors)
    stats_path = out_path.parent / (out_path.name + ".stats.json")
    stats_path.write_text(
        json.dumps({"preset": preset, "mode": "standalone", "layers": stats_for_plan}, indent=1),
        encoding="utf-8",
    )
    log(f"wrote {out_path} ({preset}): {len(tensors)} tensors, {nbytes / 1e9:.2f} GB")
    return nbytes


def _quantize_muse_single_pass(
    model_dir,
    targets,
    mcfg,
    weights,
    owns_weights,
    prefix,
    ids_np,
    batch,
    scales,
    dev,
):
    """Single-pass layer-by-layer forward + Hessian + multi-codec quantization for standalone GGUF(s)."""
    import torch  # noqa: PLC0415

    L = mcfg["num_hidden_layers"]
    H_dim = mcfg["hidden_size"]
    HD = mcfg["head_dim"]
    eps = mcfg["rms_norm_eps"]
    seqs_n, T = int(ids_np.shape[0]), int(ids_np.shape[1])

    ref = MuseRef(weights, mcfg, exec_device=dev, prefix=prefix)
    pos = torch.arange(T, device=dev)
    swa_mask = ref._swa_mask(T, dev)

    # Unique codecs required per role across all requested targets
    needed_codecs = {role: sorted({plan[role] for _, _, plan in targets}) for role in ("qkvg", "o", "gu", "down", "head")}

    # Pack token_embd.weight (Q8_0) and embed ids -> X_all [seqs, T, H] BF16 on CPU
    emb_w = weights[prefix + "embed_tokens.weight"]
    emb_tensor = ("token_embd.weight", (int(emb_w.shape[1]), int(emb_w.shape[0])), GGML_Q8_0, q8_0_bytes(emb_w))
    X_all = torch.empty((seqs_n, T, H_dim), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for b in range(0, seqs_n, batch):
            ids_b = torch.from_numpy(np.asarray(ids_np[b:b + batch], dtype=np.int64)).to(dev)
            X_all[b:b + batch] = ref._embed(ids_b).cpu()
    if owns_weights:
        weights.pop(prefix + "embed_tokens.weight", None)

    out_norm_w = weights[prefix + "norm.weight"]
    out_norm_np = np.ascontiguousarray(out_norm_w.cpu().float().numpy(), dtype="<f4")
    out_norm_tensor = ("output_norm.weight", (int(out_norm_np.shape[0]),), GGML_F32, out_norm_np.tobytes())

    qk_q = np.full((HD,), float(mcfg["qk_scale_factor"]), dtype="<f4").tobytes()
    qk_k = np.full((HD,), 1.0, dtype="<f4").tobytes()

    quant_by_codec = {c: {} for c in CODECS}  # codec_name -> {engine_name: (ne, gtype, bytes)}
    stats_by_codec = {c: {} for c in CODECS}  # codec_name -> {"l:role": {...}}
    layer_norms = {}

    for l in range(L):
        t0 = time.time()
        lw = ref._layer_w(l)
        layer_norms[l] = {}
        for hf_n, gg_n in (
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "attn_post_norm.weight"),
            ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            ("post_feedforward_layernorm.weight", "ffn_post_norm.weight"),
        ):
            arr = np.ascontiguousarray(lw[hf_n].detach().cpu().float().numpy() + 1.0, dtype="<f4")
            layer_norms[l][gg_n] = ((int(arr.shape[0]),), arr.tobytes())

        H_layer = {}

        def layer_hook(_layer_idx, role, x, H_layer=H_layer):
            X = x.reshape(-1, x.shape[-1]).float()
            if role not in H_layer:
                H_layer[role] = torch.zeros(X.shape[1], X.shape[1], device=dev, dtype=torch.float32)
            H_layer[role].addmm_(X.T, X)

        with torch.no_grad():
            for b in range(0, seqs_n, batch):
                x_in = X_all[b:b + batch].to(dev)
                x_out = ref.forward_layer(x_in, l, pos, swa_mask=swa_mask, hook=layer_hook, lw=lw)
                X_all[b:b + batch] = x_out.cpu()
                del x_in, x_out

        log(f"layer {l}/{L - 1}: forward + Hessians over {seqs_n * T} tokens in {time.time() - t0:.1f} s")

        for role in ("qkvg", "o", "gu", "down"):
            t1 = time.time()
            Hn = H_layer.pop(role)
            Hr = tqv12.rotate_h((Hn + Hn.T) * 0.5)
            del Hn
            enames = [f"blk.{l}.{ENGINE_NAMES[m]}.weight" for m in ROLE_MODULES[role]]
            mats = [lw[m + ".weight"] for m in ROLE_MODULES[role]]
            Wf = torch.cat([m.float() for m in mats], dim=0)

            for cname in needed_codecs[role]:
                codec = CODECS[cname]
                raw, err = _quantize_matrix_chunked(
                    Wf, Hr, damp=MUSE_DAMP[role], codec=codec, scales=scales, order=True, refit=True
                )
                r0 = 0
                for m, en in zip(mats, enames):
                    r1 = r0 + m.shape[0]
                    quant_by_codec[cname][en] = (
                        (int(m.shape[1]), int(m.shape[0])),
                        codec.GGUF_TYPE,
                        np.ascontiguousarray(raw[r0:r1]).tobytes(),
                    )
                    r0 = r1
                stats_by_codec[cname][f"{l}:{role}"] = {
                    "rel_err": float(err),
                    "codec": cname,
                    "ggml_type": int(codec.GGUF_TYPE),
                }
                log(f"  L{l} {role} ({cname}) {tuple(Wf.shape)} rel_err {err:.5f} in {time.time() - t1:.1f} s")
                del raw
            del Hr, Wf

        del lw, H_layer
        if owns_weights:
            lp = f"{prefix}layers.{l}."
            for k in list(weights.keys()):
                if k.startswith(lp):
                    del weights[k]
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Final unfolded norm + lm_head Hessian
    t0 = time.time()
    w_out_norm = ref._w(prefix + "norm.weight")
    H_head = torch.zeros(H_dim, H_dim, device=dev, dtype=torch.float32)
    with torch.no_grad():
        for b in range(0, seqs_n, batch):
            h = _rms_weighted(X_all[b:b + batch].to(dev), w_out_norm, eps, offset=0.0)
            Xf = h.reshape(-1, H_dim).float()
            H_head.addmm_(Xf.T, Xf)
            del h, Xf
    del X_all, w_out_norm
    if owns_weights:
        weights.pop(prefix + "norm.weight", None)
    log(f"head: Hessian over {seqs_n * T} tokens in {time.time() - t0:.1f} s")

    Hr = tqv12.rotate_h((H_head + H_head.T) * 0.5)
    del H_head
    lm_w = weights["lm_head.weight"]
    Wf = lm_w.to(dev).float()
    ne_head = (int(lm_w.shape[1]), int(lm_w.shape[0]))
    if owns_weights:
        weights.pop("lm_head.weight", None)
    del lm_w

    for cname in needed_codecs["head"]:
        t1 = time.time()
        codec = CODECS[cname]
        raw, err = _quantize_matrix_chunked(
            Wf, Hr, damp=MUSE_DAMP["head"], codec=codec, scales=scales, order=True, refit=True
        )
        quant_by_codec[cname]["output.weight"] = (ne_head, codec.GGUF_TYPE, np.ascontiguousarray(raw).tobytes())
        stats_by_codec[cname]["-1:head"] = {
            "rel_err": float(err),
            "codec": cname,
            "ggml_type": int(codec.GGUF_TYPE),
        }
        log(f"  L-1 head ({cname}) {tuple(Wf.shape)} rel_err {err:.5f} in {time.time() - t1:.1f} s")
        del raw
    del Hr, Wf
    if owns_weights:
        weights.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    all_stats = {}
    for preset, out_path, plan in targets:
        def get_q(role, ename, plan=plan):
            ne, gtype, data = quant_by_codec[plan[role]][ename]
            return (ename, ne, gtype, data)

        s_map = {}
        for l in range(L):
            for role in ("qkvg", "o", "gu", "down"):
                s_map[f"{l}:{role}"] = stats_by_codec[plan[role]][f"{l}:{role}"]
        s_map["-1:head"] = stats_by_codec[plan["head"]]["-1:head"]

        _write_standalone_from_buffers(
            out_path=out_path,
            preset=preset,
            mcfg=mcfg,
            model_dir=model_dir,
            emb_tensor=emb_tensor,
            out_norm_tensor=out_norm_tensor,
            layer_norms=layer_norms,
            qk_q=qk_q,
            qk_k=qk_k,
            quant_for_plan=get_q,
            stats_for_plan=s_map,
        )
        all_stats[preset] = s_map

    return all_stats


def quantize_muse(
    model_dir,
    out_path="",
    preset="tqt3-3090",
    mode="standalone",
    ids_np=None,
    calib_path="",
    calib_manifest="",
    wiki_path="",
    srcdir="",
    seqs=256,
    seqlen=1024,
    batch=8,
    group=6,
    layers_spec="",
    include_head=True,
    scales=3,
    device="cuda",
    weight_device="auto",
    head_fmt="auto",
    single_pass=None,
    multi_out="",
    mmproj_out="",
    mmproj_dtype="bf16",
    weights=None,
    raw_cfg=None,
):
    """Run Muse-Glimmer-1.5 TQT v2 calibration, quantization, and GGUF export."""
    import torch  # noqa: PLC0415

    if mode not in ("standalone", "overlay"):
        raise ValueError(f"unknown mode {mode!r}; choose 'standalone' or 'overlay'")

    multi_targets = parse_multi_out(multi_out)
    if multi_targets and mode != "standalone":
        raise ValueError("--multi-out requires --mode standalone")
    if not multi_targets and not out_path:
        raise ValueError("must provide out_path or multi_out")

    if raw_cfg is None:
        raw_cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    mcfg = normalize_muse_config(raw_cfg)
    L = mcfg["num_hidden_layers"]
    lo, hi = (int(x) for x in layers_spec.split("-")) if layers_spec else (0, L - 1)
    if mode == "standalone" and (lo != 0 or hi != L - 1 or not include_head):
        raise ValueError("standalone GGUF export requires all layers and lm_head (include_head=True)")

    if single_pass is None:
        use_single_pass = (mode == "standalone" and lo == 0 and hi == L - 1 and include_head)
    else:
        use_single_pass = bool(single_pass)
    if use_single_pass and (mode != "standalone" or lo != 0 or hi != L - 1 or not include_head):
        raise ValueError("--single-pass requires standalone mode over all layers with lm_head")
    if multi_targets and not use_single_pass:
        raise ValueError("--multi-out requires single-pass mode")

    if multi_targets:
        targets = [(p, path, _resolve_preset_plan(p, head_fmt)) for p, path in multi_targets]
    else:
        targets = [(preset, Path(out_path), _resolve_preset_plan(preset, head_fmt))]

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device)

    owns_weights = weights is None
    if owns_weights:
        wdev = weight_device
        if wdev == "auto":
            if dev.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(dev)
                # Keep weights on CPU and stream layer-by-layer unless plenty of VRAM (>64 GiB) is free.
                wdev = "cuda" if free_b > (64 << 30) else "cpu"
            else:
                wdev = "cpu"
        log(f"loading Muse weights on {wdev} (compute device {dev})")
        loaded = load_muse_weights(model_dir, device=wdev, include_vision=bool(mmproj_out))
        weights, vision_w = loaded if mmproj_out else (loaded, {})
    else:
        vision_w = {}

    prefix = detect_muse_text_prefix(weights.keys())
    if ids_np is None:
        ids_np = load_muse_calib_ids(
            model_dir,
            calib_path=calib_path,
            calib_manifest=calib_manifest,
            wiki_path=wiki_path,
            srcdir=srcdir,
            seqs=seqs,
            seqlen=seqlen,
        )

    if use_single_pass:
        all_stats = _quantize_muse_single_pass(
            model_dir=model_dir,
            targets=targets,
            mcfg=mcfg,
            weights=weights,
            owns_weights=owns_weights,
            prefix=prefix,
            ids_np=ids_np,
            batch=batch,
            scales=scales,
            dev=dev,
        )
        if mmproj_out:
            if not vision_w:
                _, vision_w = load_muse_weights(model_dir, device="cpu", include_vision=True)
            mm_bytes = write_muse_mmproj_gguf(mmproj_out, raw_cfg, vision_w, dtype=mmproj_dtype, model_dir=model_dir)
            log(f"wrote mmproj {mmproj_out}: {len(vision_w)} tensors, {mm_bytes / 1e9:.2f} GB ({mmproj_dtype})")
        return all_stats if multi_targets else all_stats[preset]

    seqs_n = int(ids_np.shape[0])
    ids = torch.from_numpy(np.asarray(ids_np, dtype=np.int64)).to(dev)
    ref = MuseRef(weights, mcfg, exec_device=dev, prefix=prefix)
    groups = [list(range(g, min(g + group, hi + 1))) for g in range(lo, hi + 1, group)]
    if include_head:
        groups.append([-1])

    plan = targets[0][2]
    quant_tensors = {}  # engine_name -> (ne_tuple, ggml_type, raw_bytes)
    stats = {}

    for grp in groups:
        t0 = time.time()
        H = {}

        def hook(l, role, x, grp=grp, H=H):
            if l not in grp:
                return
            X = x.reshape(-1, x.shape[-1]).float()
            key = (l, role)
            if key not in H:
                H[key] = torch.zeros(X.shape[1], X.shape[1], device=dev, dtype=torch.float32)
            H[key].addmm_(X.T, X)

        with torch.no_grad():
            for b in range(0, seqs_n, batch):
                ref.forward(ids[b:b + batch], hook=hook, return_logits=False)
        log(f"layers {grp[0]}..{grp[-1]}: Hessians over {seqs_n * ids_np.shape[1]} tokens in {time.time() - t0:.1f} s")

        for (l, role), Hn in sorted(H.items()):
            t1 = time.time()
            codec = CODECS[plan[role]]
            Hr = tqv12.rotate_h((Hn + Hn.T) * 0.5)
            if role == "head":
                enames = ["output.weight"]
                mats = [weights["lm_head.weight"]]
            else:
                names = [f"{prefix}layers.{l}.{m}" for m in ROLE_MODULES[role]]
                enames = [f"blk.{l}.{ENGINE_NAMES[m]}.weight" for m in ROLE_MODULES[role]]
                mats = [weights[n + ".weight"] for n in names]

            Wf = torch.cat([m.to(dev).float() for m in mats], dim=0)
            raw, err = _quantize_matrix_chunked(
                Wf, Hr, damp=MUSE_DAMP[role], codec=codec, scales=scales, order=True, refit=True
            )
            r0 = 0
            for m, en in zip(mats, enames):
                r1 = r0 + m.shape[0]
                quant_tensors[en] = ((int(m.shape[1]), int(m.shape[0])), codec.GGUF_TYPE, np.ascontiguousarray(raw[r0:r1]).tobytes())
                r0 = r1
            stats[f"{l}:{role}"] = {
                "rel_err": float(err),
                "codec": plan[role],
                "ggml_type": int(codec.GGUF_TYPE),
            }
            log(f"  L{l} {role} ({plan[role]}) {tuple(Wf.shape)} rel_err {err:.5f} in {time.time() - t1:.1f} s")
            del Hr, Wf, raw
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del H

    out_path = Path(out_path)
    if mode == "overlay":
        tensors = [(en, ne, gtype, data) for en, (ne, gtype, data) in sorted(quant_tensors.items())]
        nbytes = write_muse_overlay_gguf(out_path, tensors)
        stats_path = out_path.parent / (out_path.name + ".stats.json")
        stats_path.write_text(json.dumps({"preset": preset, "mode": mode, "layers": stats}, indent=1), encoding="utf-8")
        log(f"wrote {out_path}: {len(tensors)} tensors, {nbytes / 1e9:.2f} GB")
    else:
        emb_w = weights[prefix + "embed_tokens.weight"]
        emb_tensor = ("token_embd.weight", (int(emb_w.shape[1]), int(emb_w.shape[0])), GGML_Q8_0, q8_0_bytes(emb_w))
        out_norm = np.ascontiguousarray(weights[prefix + "norm.weight"].cpu().float().numpy(), dtype="<f4")
        out_norm_tensor = ("output_norm.weight", (int(out_norm.shape[0]),), GGML_F32, out_norm.tobytes())
        HD = mcfg["head_dim"]
        qk_q = np.full((HD,), float(mcfg["qk_scale_factor"]), dtype="<f4").tobytes()
        qk_k = np.full((HD,), 1.0, dtype="<f4").tobytes()
        layer_norms = {}
        for l in range(L):
            lp = f"{prefix}layers.{l}."
            layer_norms[l] = {}
            for hf_n, gg_n in (
                ("input_layernorm.weight", "attn_norm.weight"),
                ("post_attention_layernorm.weight", "attn_post_norm.weight"),
                ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
                ("post_feedforward_layernorm.weight", "ffn_post_norm.weight"),
            ):
                arr = np.ascontiguousarray(weights[lp + hf_n].cpu().float().numpy() + 1.0, dtype="<f4")
                layer_norms[l][gg_n] = ((int(arr.shape[0]),), arr.tobytes())
        _write_standalone_from_buffers(
            out_path=out_path,
            preset=preset,
            mcfg=mcfg,
            model_dir=model_dir,
            emb_tensor=emb_tensor,
            out_norm_tensor=out_norm_tensor,
            layer_norms=layer_norms,
            qk_q=qk_q,
            qk_k=qk_k,
            quant_for_plan=lambda _role, ename: (ename, *quant_tensors[ename]),
            stats_for_plan=stats,
        )

    if mmproj_out:
        if not vision_w:
            _, vision_w = load_muse_weights(model_dir, device="cpu", include_vision=True)
        mm_bytes = write_muse_mmproj_gguf(mmproj_out, raw_cfg, vision_w, dtype=mmproj_dtype, model_dir=model_dir)
        log(f"wrote mmproj {mmproj_out}: {len(vision_w)} tensors, {mm_bytes / 1e9:.2f} GB ({mmproj_dtype})")

    return stats


def _atomic_torch_save(obj, path):
    import torch  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _resolve_targets(preset="tqt3-3090", out_path="", multi_out="", head_fmt="auto", require_out=True):
    multi_targets = parse_multi_out(multi_out)
    if multi_targets:
        return [(p, path, _resolve_preset_plan(p, head_fmt)) for p, path in multi_targets], True
    if require_out and not out_path:
        raise ValueError("must provide out_path or multi_out")
    dst = Path(out_path) if out_path else Path(f"{preset}.gguf")
    return [(preset, dst, _resolve_preset_plan(preset, head_fmt))], False


def _parse_work_layers(layers_spec, quant_head, n_layers):
    if layers_spec == "none":
        return [], bool(quant_head)
    if layers_spec:
        if "-" in layers_spec:
            lo_s, hi_s = layers_spec.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
        else:
            lo = hi = int(layers_spec)
        if lo < 0 or hi >= n_layers or lo > hi:
            raise ValueError(f"invalid --layers {layers_spec!r} for {n_layers} layers")
        return list(range(lo, hi + 1)), bool(quant_head)
    if quant_head:
        return [], True
    return list(range(n_layers)), True


def dump_muse_work(
    model_dir,
    work_dir,
    ids_np=None,
    calib_path="",
    calib_manifest="",
    wiki_path="",
    srcdir="",
    seqs=256,
    seqlen=1024,
    batch=8,
    device="cuda",
    weight_device="auto",
    mmproj_out="",
    mmproj_dtype="bf16",
    weights=None,
    raw_cfg=None,
):
    """Step 1 (--dump-work): run Muse BF16 forward once and dump per-layer Hessians + weights for sharding."""
    import torch  # noqa: PLC0415

    if raw_cfg is None:
        raw_cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    mcfg = normalize_muse_config(raw_cfg)
    L = mcfg["num_hidden_layers"]
    H_dim = mcfg["hidden_size"]
    HD = mcfg["head_dim"]
    eps = mcfg["rms_norm_eps"]

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device)

    owns_weights = weights is None
    if owns_weights:
        wdev = weight_device
        if wdev == "auto":
            if dev.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(dev)
                wdev = "cuda" if free_b > (64 << 30) else "cpu"
            else:
                wdev = "cpu"
        log(f"loading Muse weights on {wdev} (compute device {dev})")
        loaded = load_muse_weights(model_dir, device=wdev, include_vision=bool(mmproj_out))
        weights, vision_w = loaded if mmproj_out else (loaded, {})
    else:
        vision_w = {}

    if mmproj_out:
        if not vision_w:
            _, vision_w = load_muse_weights(model_dir, device="cpu", include_vision=True)
        mm_bytes = write_muse_mmproj_gguf(mmproj_out, raw_cfg, vision_w, dtype=mmproj_dtype, model_dir=model_dir)
        log(f"wrote mmproj {mmproj_out}: {len(vision_w)} tensors, {mm_bytes / 1e9:.2f} GB ({mmproj_dtype})")
        del vision_w

    prefix = detect_muse_text_prefix(weights.keys())
    if ids_np is None:
        ids_np = load_muse_calib_ids(
            model_dir,
            calib_path=calib_path,
            calib_manifest=calib_manifest,
            wiki_path=wiki_path,
            srcdir=srcdir,
            seqs=seqs,
            seqlen=seqlen,
        )
    seqs_n, T = int(ids_np.shape[0]), int(ids_np.shape[1])

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    emb_w = weights[prefix + "embed_tokens.weight"]
    emb_tensor = ("token_embd.weight", (int(emb_w.shape[1]), int(emb_w.shape[0])), GGML_Q8_0, q8_0_bytes(emb_w))
    out_norm_w = weights[prefix + "norm.weight"]
    out_norm_np = np.ascontiguousarray(out_norm_w.cpu().float().numpy(), dtype="<f4")
    out_norm_tensor = ("output_norm.weight", (int(out_norm_np.shape[0]),), GGML_F32, out_norm_np.tobytes())
    qk_q = np.full((HD,), float(mcfg["qk_scale_factor"]), dtype="<f4").tobytes()
    qk_k = np.full((HD,), 1.0, dtype="<f4").tobytes()
    tokenizer_kv = build_muse_tokenizer_kv(model_dir, int(mcfg["vocab_size"]), mcfg) if model_dir else []

    _atomic_torch_save(
        {
            "mcfg": mcfg,
            "prefix": prefix,
            "emb_tensor": emb_tensor,
            "out_norm_tensor": out_norm_tensor,
            "qk_q": qk_q,
            "qk_k": qk_k,
            "tokenizer_kv": tokenizer_kv,
        },
        work_dir / "meta.pt",
    )
    log(f"wrote {work_dir / 'meta.pt'}")

    ref = MuseRef(weights, mcfg, exec_device=dev, prefix=prefix)
    pos = torch.arange(T, device=dev)
    swa_mask = ref._swa_mask(T, dev)

    X_all = torch.empty((seqs_n, T, H_dim), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for b in range(0, seqs_n, batch):
            ids_b = torch.from_numpy(np.asarray(ids_np[b:b + batch], dtype=np.int64)).to(dev)
            X_all[b:b + batch] = ref._embed(ids_b).cpu()
    if owns_weights:
        weights.pop(prefix + "embed_tokens.weight", None)

    for l in range(L):
        t0 = time.time()
        lw = ref._layer_w(l)
        norms_l = {}
        for hf_n, gg_n in (
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "attn_post_norm.weight"),
            ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            ("post_feedforward_layernorm.weight", "ffn_post_norm.weight"),
        ):
            arr = np.ascontiguousarray(lw[hf_n].detach().cpu().float().numpy() + 1.0, dtype="<f4")
            norms_l[gg_n] = ((int(arr.shape[0]),), arr.tobytes())

        H_layer = {}

        def layer_hook(_layer_idx, role, x, H_layer=H_layer):
            X = x.reshape(-1, x.shape[-1]).float()
            if role not in H_layer:
                H_layer[role] = torch.zeros(X.shape[1], X.shape[1], device=dev, dtype=torch.float32)
            H_layer[role].addmm_(X.T, X)

        with torch.no_grad():
            for b in range(0, seqs_n, batch):
                x_in = X_all[b:b + batch].to(dev)
                x_out = ref.forward_layer(x_in, l, pos, swa_mask=swa_mask, hook=layer_hook, lw=lw)
                X_all[b:b + batch] = x_out.cpu()
                del x_in, x_out

        H_sym = {}
        mats_cpu = {}
        for role in ("qkvg", "o", "gu", "down"):
            Hn = H_layer.pop(role)
            H_sym[role] = ((Hn + Hn.T) * 0.5).cpu()
            del Hn
            mats_cpu[role] = [lw[m + ".weight"].detach().cpu() for m in ROLE_MODULES[role]]

        _atomic_torch_save(
            {"layer": l, "norms": norms_l, "H": H_sym, "mats": mats_cpu},
            work_dir / f"work_{l:02d}.pt",
        )
        log(f"dumped layer {l}/{L - 1} in {time.time() - t0:.1f} s -> work_{l:02d}.pt")

        del lw, H_layer, H_sym, mats_cpu
        if owns_weights:
            lp = f"{prefix}layers.{l}."
            for k in list(weights.keys()):
                if k.startswith(lp):
                    del weights[k]
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    t0 = time.time()
    w_out_norm = ref._w(prefix + "norm.weight")
    H_head = torch.zeros(H_dim, H_dim, device=dev, dtype=torch.float32)
    with torch.no_grad():
        for b in range(0, seqs_n, batch):
            h = _rms_weighted(X_all[b:b + batch].to(dev), w_out_norm, eps, offset=0.0)
            Xf = h.reshape(-1, H_dim).float()
            H_head.addmm_(Xf.T, Xf)
            del h, Xf
    del X_all, w_out_norm
    if owns_weights:
        weights.pop(prefix + "norm.weight", None)

    H_head_sym = ((H_head + H_head.T) * 0.5).cpu()
    del H_head
    lm_head_cpu = weights["lm_head.weight"].detach().cpu()
    if owns_weights:
        weights.clear()
    _atomic_torch_save({"H": H_head_sym, "weight": lm_head_cpu}, work_dir / "work_head.pt")
    log(f"dumped head in {time.time() - t0:.1f} s -> work_head.pt")
    return work_dir


def quant_muse_work(
    work_dir,
    layers_spec="",
    quant_head=False,
    preset="tqt3-3090",
    multi_out="",
    head_fmt="auto",
    scales=3,
    device="cuda",
):
    """Step 2 (--quant-work): quantize a shard of dumped layer/head work files without loading BF16 model."""
    import torch  # noqa: PLC0415

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device)
    work_dir = Path(work_dir)
    meta = torch.load(work_dir / "meta.pt", map_location="cpu", weights_only=False)
    L = int(meta["mcfg"]["num_hidden_layers"])

    targets, _ = _resolve_targets(preset=preset, out_path="", multi_out=multi_out, head_fmt=head_fmt, require_out=False)
    needed_codecs = {role: sorted({plan[role] for _, _, plan in targets}) for role in ("qkvg", "o", "gu", "down", "head")}
    layer_indices, run_head = _parse_work_layers(layers_spec, quant_head, L)

    for l in layer_indices:
        t0 = time.time()
        wdata = torch.load(work_dir / f"work_{l:02d}.pt", map_location="cpu", weights_only=False)
        q_layer = {c: {} for c in CODECS}
        s_layer = {c: {} for c in CODECS}
        for role in ("qkvg", "o", "gu", "down"):
            t1 = time.time()
            Hr = tqv12.rotate_h(wdata["H"][role].to(dev))
            enames = [f"blk.{l}.{ENGINE_NAMES[m]}.weight" for m in ROLE_MODULES[role]]
            mats = wdata["mats"][role]
            Wf = torch.cat([m.to(dev).float() for m in mats], dim=0)
            for cname in needed_codecs[role]:
                codec = CODECS[cname]
                raw, err = _quantize_matrix_chunked(
                    Wf, Hr, damp=MUSE_DAMP[role], codec=codec, scales=scales, order=True, refit=True
                )
                r0 = 0
                for m, en in zip(mats, enames):
                    r1 = r0 + int(m.shape[0])
                    q_layer[cname][en] = (
                        (int(m.shape[1]), int(m.shape[0])),
                        codec.GGUF_TYPE,
                        np.ascontiguousarray(raw[r0:r1]).tobytes(),
                    )
                    r0 = r1
                s_layer[cname][f"{l}:{role}"] = {
                    "rel_err": float(err),
                    "codec": cname,
                    "ggml_type": int(codec.GGUF_TYPE),
                }
                log(f"  L{l} {role} ({cname}) {tuple(Wf.shape)} rel_err {err:.5f} in {time.time() - t1:.1f} s")
                del raw
            del Hr, Wf
        _atomic_torch_save(
            {"layer": l, "norms": wdata["norms"], "quant": q_layer, "stats": s_layer},
            work_dir / f"quant_{l:02d}.pt",
        )
        log(f"quantized layer {l}/{L - 1} in {time.time() - t0:.1f} s -> quant_{l:02d}.pt")
        del wdata, q_layer, s_layer
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if run_head:
        t0 = time.time()
        hdata = torch.load(work_dir / "work_head.pt", map_location="cpu", weights_only=False)
        Hr = tqv12.rotate_h(hdata["H"].to(dev))
        lm_w = hdata["weight"]
        Wf = lm_w.to(dev).float()
        ne_head = (int(lm_w.shape[1]), int(lm_w.shape[0]))
        del lm_w
        q_head = {c: {} for c in CODECS}
        s_head = {c: {} for c in CODECS}
        for cname in needed_codecs["head"]:
            t1 = time.time()
            codec = CODECS[cname]
            raw, err = _quantize_matrix_chunked(
                Wf, Hr, damp=MUSE_DAMP["head"], codec=codec, scales=scales, order=True, refit=True
            )
            q_head[cname]["output.weight"] = (ne_head, codec.GGUF_TYPE, np.ascontiguousarray(raw).tobytes())
            s_head[cname]["-1:head"] = {
                "rel_err": float(err),
                "codec": cname,
                "ggml_type": int(codec.GGUF_TYPE),
            }
            log(f"  L-1 head ({cname}) {tuple(Wf.shape)} rel_err {err:.5f} in {time.time() - t1:.1f} s")
            del raw
        del Hr, Wf, hdata
        _atomic_torch_save({"quant": q_head, "stats": s_head}, work_dir / "quant_head.pt")
        log(f"quantized head in {time.time() - t0:.1f} s -> quant_head.pt")
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def assemble_muse_work(work_dir, out_path="", preset="tqt3-3090", multi_out="", head_fmt="auto", model_dir=""):
    """Step 3 (--assemble-work): assemble sharded quant_*.pt + meta.pt into standalone GGUFs."""
    import torch  # noqa: PLC0415

    work_dir = Path(work_dir)
    meta = torch.load(work_dir / "meta.pt", map_location="cpu", weights_only=False)
    mcfg = meta["mcfg"]
    L = int(mcfg["num_hidden_layers"])

    targets, is_multi = _resolve_targets(
        preset=preset, out_path=out_path, multi_out=multi_out, head_fmt=head_fmt, require_out=True
    )

    missing = [work_dir / f"quant_{l:02d}.pt" for l in range(L) if not (work_dir / f"quant_{l:02d}.pt").is_file()]
    if not (work_dir / "quant_head.pt").is_file():
        missing.append(work_dir / "quant_head.pt")
    if missing:
        raise FileNotFoundError(f"missing quantized shard files: {[str(p) for p in missing[:8]]}")

    layer_norms = {}
    quant_by_codec = {c: {} for c in CODECS}
    stats_by_codec = {c: {} for c in CODECS}
    for l in range(L):
        qd = torch.load(work_dir / f"quant_{l:02d}.pt", map_location="cpu", weights_only=False)
        layer_norms[l] = qd["norms"]
        for c in CODECS:
            quant_by_codec[c].update(qd["quant"][c])
            stats_by_codec[c].update(qd["stats"][c])
    hd = torch.load(work_dir / "quant_head.pt", map_location="cpu", weights_only=False)
    for c in CODECS:
        quant_by_codec[c].update(hd["quant"][c])
        stats_by_codec[c].update(hd["stats"][c])

    tokenizer_kv = meta.get("tokenizer_kv")
    all_stats = {}
    for preset_i, out_i, plan_i in targets:
        def get_q(role, ename, plan_i=plan_i):
            ne, gtype, data = quant_by_codec[plan_i[role]][ename]
            return (ename, ne, gtype, data)

        s_map = {}
        for l in range(L):
            for role in ("qkvg", "o", "gu", "down"):
                s_map[f"{l}:{role}"] = stats_by_codec[plan_i[role]][f"{l}:{role}"]
        s_map["-1:head"] = stats_by_codec[plan_i["head"]]["-1:head"]

        _write_standalone_from_buffers(
            out_path=out_i,
            preset=preset_i,
            mcfg=mcfg,
            model_dir=model_dir,
            emb_tensor=meta["emb_tensor"],
            out_norm_tensor=meta["out_norm_tensor"],
            layer_norms=layer_norms,
            qk_q=meta["qk_q"],
            qk_k=meta["qk_k"],
            quant_for_plan=get_q,
            stats_for_plan=s_map,
            tokenizer_kv=tokenizer_kv,
        )
        all_stats[preset_i] = s_map

    return all_stats if is_multi else all_stats[preset]


def main(argv=None):
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(description="Muse-Glimmer-1.5 TQT v2 quantizer and GGUF exporter")
    ap.add_argument("--model", default="", help="HF checkpoint dir (not required for --quant-work / --assemble-work)")
    ap.add_argument("--calib", default="", help="calibration text")
    ap.add_argument("--calib-manifest", default="", help="JSON calibration sequence manifest")
    ap.add_argument("--wiki", default="", help="WikiText-2 train text path")
    ap.add_argument("--srcdir", default="", help="repository source dir")
    ap.add_argument("--out", default="", help="output GGUF path")
    ap.add_argument("--multi-out", default="", help="comma-separated PRESET=PATH list for single-pass multi-preset export")
    ap.add_argument("--dump-work", default="", help="step 1: run BF16 forward only and save per-layer work_*.pt to DIR")
    ap.add_argument("--quant-work", default="", help="step 2: quantize dumped work_*.pt in DIR to quant_*.pt")
    ap.add_argument("--assemble-work", default="", help="step 3: assemble quant_*.pt in DIR into GGUF(s)")
    ap.add_argument("--quant-head", action="store_true", help="quantize work_head.pt during --quant-work")
    ap.add_argument("--preset", "--bitrate", dest="preset", choices=tuple(MUSE_PRESETS), default="tqt3-3090")
    ap.add_argument("--mode", choices=("standalone", "overlay"), default="standalone")
    ap.add_argument("--single-pass", dest="single_pass", action="store_true", default=None,
                    help="layer-by-layer single pass (default for full standalone export)")
    ap.add_argument("--no-single-pass", dest="single_pass", action="store_false",
                    help="use multi-group MuseRef forward path instead of single-pass")
    ap.add_argument("--seqs", type=int, default=256)
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--group", type=int, default=6)
    ap.add_argument("--layers", default="")
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--scales", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weight-device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--head-fmt", choices=("auto", "tqt", "tqt3"), default="auto")
    ap.add_argument("--mmproj-out", default="")
    ap.add_argument("--mmproj-dtype", choices=("bf16", "f16", "f32", "q8_0"), default="bf16")
    a = ap.parse_args(argv)

    work_modes = [m for m in (a.dump_work, a.quant_work, a.assemble_work) if m]
    if len(work_modes) > 1:
        ap.error("--dump-work, --quant-work, and --assemble-work are mutually exclusive")
    if a.quant_work:
        quant_muse_work(
            work_dir=a.quant_work,
            layers_spec=a.layers,
            quant_head=a.quant_head,
            preset=a.preset,
            multi_out=a.multi_out,
            head_fmt=a.head_fmt,
            scales=a.scales,
            device=a.device,
        )
        return
    if a.assemble_work:
        out = "" if a.multi_out else (Path(a.out) if a.out else Path(a.assemble_work) / f"muse-glimmer-{a.preset}.gguf")
        assemble_muse_work(
            work_dir=a.assemble_work,
            out_path=out,
            preset=a.preset,
            multi_out=a.multi_out,
            head_fmt=a.head_fmt,
            model_dir=a.model,
        )
        return
    if not a.model:
        ap.error("--model is required")
    if a.dump_work:
        dump_muse_work(
            model_dir=a.model,
            work_dir=a.dump_work,
            calib_path=a.calib,
            calib_manifest=a.calib_manifest,
            wiki_path=a.wiki,
            srcdir=a.srcdir,
            seqs=a.seqs,
            seqlen=a.seqlen,
            batch=a.batch,
            device=a.device,
            weight_device=a.weight_device,
            mmproj_out=a.mmproj_out,
            mmproj_dtype=a.mmproj_dtype,
        )
        return

    out = "" if a.multi_out else (Path(a.out) if a.out else Path(a.model) / f"muse-glimmer-{a.preset}.gguf")
    include_head = True if a.mode == "standalone" else a.head
    quantize_muse(
        model_dir=a.model,
        out_path=out,
        preset=a.preset,
        mode=a.mode,
        calib_path=a.calib,
        calib_manifest=a.calib_manifest,
        wiki_path=a.wiki,
        srcdir=a.srcdir,
        seqs=a.seqs,
        seqlen=a.seqlen,
        batch=a.batch,
        group=a.group,
        layers_spec=a.layers,
        include_head=include_head,
        scales=a.scales,
        device=a.device,
        weight_device=a.weight_device,
        head_fmt=a.head_fmt,
        single_pass=a.single_pass,
        multi_out=a.multi_out,
        mmproj_out=a.mmproj_out,
        mmproj_dtype=a.mmproj_dtype,
    )


if __name__ == "__main__":
    main()
