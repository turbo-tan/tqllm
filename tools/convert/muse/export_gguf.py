"""Standalone GGUF v3 writer and metadata builder for Muse-Glimmer-1.5 and optional mmproj."""

import json
import math
import os
import re
import struct
from pathlib import Path

import numpy as np

# GGUF scalar / array value type tags (src/core/gguf.cpp)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor type ids (src/core/gguf.hpp)
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_BF16 = 30
GGML_TQT = 306
GGML_TQT3 = 308

TQT_CODE_KEY = "tqllm.tqt.code"
TQT_CODE_TAG = "tqt-c2-v1"
TQT3_CODE_KEY = "tqllm.tqt3.code"
TQT3_CODE_TAG = "tqt3-c1-v1"

# Multi-bitrate presets for Muse-Glimmer-1.5-30B:
# - tqt3-3090: text dense in TQT3 (3.125 bpw), lm_head in TQT (4.125 bpw), token_embd in Q8_0 (~11.96 GB)
# - tqt3:      text dense + lm_head in TQT3 (3.125 bpw), token_embd in Q8_0 (~11.79 GB)
# - tqt4:      text dense + lm_head in TQT (4.125 bpw), token_embd in Q8_0 (~15.10 GB)
# - tqt3-mix:  attention + lm_head in TQT (4.125 bpw), FFN in TQT3 (3.125 bpw), token_embd in Q8_0 (~12.51 GB)
MUSE_PRESETS = {
    "tqt3-3090": {
        "qkvg": "tqt3",
        "o": "tqt3",
        "gu": "tqt3",
        "down": "tqt3",
        "head": "tqt",
        "embd": "q8_0",
    },
    "tqt3": {
        "qkvg": "tqt3",
        "o": "tqt3",
        "gu": "tqt3",
        "down": "tqt3",
        "head": "tqt3",
        "embd": "q8_0",
    },
    "tqt4": {
        "qkvg": "tqt",
        "o": "tqt",
        "gu": "tqt",
        "down": "tqt",
        "head": "tqt",
        "embd": "q8_0",
    },
    "tqt3-mix": {
        "qkvg": "tqt",
        "o": "tqt",
        "gu": "tqt3",
        "down": "tqt3",
        "head": "tqt",
        "embd": "q8_0",
    },
}


def q8_0_bytes(x, rows_per_chunk=8192):
    """float32/bfloat16/torch.Tensor [rows, cols] (cols % 32 == 0) -> bytes of GGML Q8_0 blocks (34 B per 32 weights)."""
    is_torch = hasattr(x, "detach")
    if is_torch:
        if x.ndim != 2 or x.shape[1] % 32 != 0:
            raise ValueError(f"q8_0 requires 2D matrix with cols % 32 == 0, got {tuple(x.shape)}")
        rows = int(x.shape[0])
    else:
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] % 32 != 0:
            raise ValueError(f"q8_0 requires 2D matrix with cols % 32 == 0, got {x.shape}")
        rows = x.shape[0]
    chunks = []
    for r0 in range(0, rows, rows_per_chunk):
        r1 = min(rows, r0 + rows_per_chunk)
        if is_torch:
            blk = x[r0:r1].detach().cpu().float().numpy()
        else:
            blk = x[r0:r1]
        xb = np.ascontiguousarray(blk, np.float32).reshape(-1, 32)
        amax = np.abs(xb).max(1)
        d = amax / 127.0
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
        q = np.clip(np.sign(xb) * np.floor(np.abs(xb * inv[:, None]) + 0.5), -127, 127).astype(np.int8)
        chunks.append(np.concatenate([d.astype("<f2").view(np.uint8).reshape(-1, 2), q.view(np.uint8)], 1).tobytes())
    return b"".join(chunks)


def _gstr_bytes(b):
    return struct.pack("<Q", len(b)) + b


def _encode_kv_value(vtype, val):
    if vtype == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(val))
    if vtype == GGUF_TYPE_INT32:
        return struct.pack("<i", int(val))
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(val))
    if vtype == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if val else 0)
    if vtype == GGUF_TYPE_STRING:
        b = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        return _gstr_bytes(b)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, items = val
        out = [struct.pack("<IQ", elem_type, len(items))]
        for item in items:
            out.append(_encode_kv_value(elem_type, item))
        return b"".join(out)
    raise ValueError(f"unsupported GGUF KV value type: {vtype}")


def write_gguf_file(path, kvs, tensors, alignment=32):
    """Write a complete GGUF v3 file atomically.

    kvs:     sequence of (key: str, vtype: int, value)
    tensors: sequence of (name: str, ne: tuple[int, ...], ggml_type: int, raw_bytes_or_buf)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))

    for key, vtype, val in kvs:
        kb = key.encode("utf-8")
        header += _gstr_bytes(kb)
        header += struct.pack("<I", vtype)
        header += _encode_kv_value(vtype, val)

    offset = 0
    pad_sizes = []
    for name, ne, ggml_type, data in tensors:
        nb = name.encode("utf-8")
        header += _gstr_bytes(nb)
        header += struct.pack("<I", len(ne))
        for dim in ne:
            header += struct.pack("<Q", int(dim))
        header += struct.pack("<IQ", int(ggml_type), offset)
        nbytes = len(data)
        pad = (-nbytes) % alignment
        pad_sizes.append(pad)
        offset += nbytes + pad

    hdr_pad = (-len(header)) % alignment
    if hdr_pad:
        header += bytes(hdr_pad)

    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        for (_, _, _, data), pad in zip(tensors, pad_sizes):
            f.write(data)
            if pad:
                f.write(bytes(pad))
    os.replace(tmp, path)
    return len(header) + offset


def _resolve_special_id(tok_cfg, id_by_tok, key, fallback_token=None, fallback_id=None):
    val = tok_cfg.get(key)
    if isinstance(val, dict):
        val = val.get("content")
    if isinstance(val, str) and val in id_by_tok:
        return int(id_by_tok[val])
    if fallback_token and fallback_token in id_by_tok:
        return int(id_by_tok[fallback_token])
    return fallback_id


def _post_processor_adds_bos(pp, bos_str):
    if not isinstance(pp, dict) or not bos_str:
        return False
    tp = pp.get("type")
    if tp == "Sequence":
        procs = pp.get("processors")
        return isinstance(procs, list) and any(_post_processor_adds_bos(p, bos_str) for p in procs)
    if tp == "TemplateProcessing":
        single = pp.get("single")
        if not isinstance(single, list) or not single or not isinstance(single[0], dict):
            return False
        st = single[0].get("SpecialToken")
        return isinstance(st, dict) and st.get("id") == bos_str
    return False


def build_muse_tokenizer_kv(model_dir, vocab_size, cfg=None):
    """Build GGUF tokenizer.* KV entries from an HF folder (matching HfFolder::tokenizer + eot/add_bos)."""
    model_dir = Path(model_dir)
    tj_path = model_dir / "tokenizer.json"
    if not tj_path.is_file():
        return []
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    tc_path = model_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8")) if tc_path.is_file() else {}

    tokens = [""] * vocab_size
    token_types = [5] * vocab_size  # 5 = unused padding

    vocab_map = tj.get("model", {}).get("vocab", {})
    for piece, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            tokens[tid] = piece
            token_types[tid] = 1

    for added in tj.get("added_tokens", []):
        tid = int(added["id"])
        if 0 <= tid < vocab_size:
            tokens[tid] = added["content"]
            token_types[tid] = 3 if added.get("special", False) else 4

    atd = tc.get("added_tokens_decoder")
    if isinstance(atd, dict):
        for k, entry in atd.items():
            tid = int(k)
            if 0 <= tid < vocab_size and isinstance(entry, dict) and isinstance(entry.get("content"), str):
                if not tokens[tid]:
                    tokens[tid] = entry["content"]
                    token_types[tid] = 3 if entry.get("special", False) else 4

    id_by_tok = {}
    for i in range(vocab_size):
        if not tokens[i] and token_types[i] == 5:
            tokens[i] = f"[PAD{i}]"
        id_by_tok.setdefault(tokens[i], i)

    merges = []
    for m in tj.get("model", {}).get("merges", []):
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, list) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")

    kvs = [
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, "llama4"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types)),
        ("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, merges)),
    ]

    cfg = cfg or {}
    eos_id = _resolve_special_id(tc, id_by_tok, "eos_token", None, cfg.get("eos_token_id"))
    bos_id = _resolve_special_id(tc, id_by_tok, "bos_token", None, cfg.get("bos_token_id"))
    pad_id = _resolve_special_id(tc, id_by_tok, "pad_token", "<|finetune_right_pad|>", cfg.get("pad_token_id"))
    eot_id = _resolve_special_id(tc, id_by_tok, "eot_token", "<|eot|>", None)

    if isinstance(eos_id, list):
        eos_id = eos_id[0] if eos_id else None
    if eos_id is not None:
        kvs.append(("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, int(eos_id)))
    if bos_id is not None:
        kvs.append(("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, int(bos_id)))
    if pad_id is not None:
        kvs.append(("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, int(pad_id)))
    # Note: generation_config.json uses [eos, eot] only; omit eom_token_id so <|eom|> does not stop reasoning before <|eot|>.
    if eot_id is not None:
        kvs.append(("tokenizer.ggml.eot_token_id", GGUF_TYPE_UINT32, int(eot_id)))

    ab = tc.get("add_bos_token")
    if isinstance(ab, bool):
        add_bos = ab
    else:
        bos_val = tc.get("bos_token")
        if isinstance(bos_val, dict):
            bos_str = bos_val.get("content", "")
        elif isinstance(bos_val, str):
            bos_str = bos_val
        else:
            bos_str = ""
        if not bos_str and bos_id is not None and 0 <= bos_id < vocab_size:
            bos_str = tokens[bos_id]
        add_bos = _post_processor_adds_bos(tj.get("post_processor"), bos_str)
    kvs.append(("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, add_bos))

    jinja_path = model_dir / "chat_template.jinja"
    if jinja_path.is_file():
        kvs.append(("tokenizer.chat_template", GGUF_TYPE_STRING, jinja_path.read_text(encoding="utf-8")))
    elif isinstance(tc.get("chat_template"), str):
        kvs.append(("tokenizer.chat_template", GGUF_TYPE_STRING, tc["chat_template"]))

    return kvs


def build_muse_gguf_metadata(mcfg, tensor_types, model_dir=None, interleaved_rope=False):
    """Build all required GGUF metadata KVs for standalone Muse-Glimmer-1.5 GGUF."""
    n_layer = int(mcfg["num_hidden_layers"])
    swa_mask = [1 if is_swa else 0 for is_swa in mcfg["is_swa_layer"]]
    if len(swa_mask) != n_layer:
        raise ValueError("is_swa_layer length must match num_hidden_layers")

    kvs = [
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("general.architecture", GGUF_TYPE_STRING, "muse-glimmer"),
        ("general.name", GGUF_TYPE_STRING, str(mcfg.get("model_name", "Muse-Glimmer-1.5-30B"))),
        ("muse-glimmer.block_count", GGUF_TYPE_UINT32, n_layer),
        ("muse-glimmer.vocab_size", GGUF_TYPE_UINT32, int(mcfg["vocab_size"])),
        ("muse-glimmer.context_length", GGUF_TYPE_UINT32, int(mcfg["max_position_embeddings"])),
        ("muse-glimmer.embedding_length", GGUF_TYPE_UINT32, int(mcfg["hidden_size"])),
        ("muse-glimmer.feed_forward_length", GGUF_TYPE_UINT32, int(mcfg["intermediate_size"])),
        ("muse-glimmer.attention.head_count", GGUF_TYPE_UINT32, int(mcfg["num_attention_heads"])),
        ("muse-glimmer.attention.head_count_kv", GGUF_TYPE_UINT32, int(mcfg["num_key_value_heads"])),
        ("muse-glimmer.attention.key_length", GGUF_TYPE_UINT32, int(mcfg["head_dim"])),
        ("muse-glimmer.attention.value_length", GGUF_TYPE_UINT32, int(mcfg["head_dim"])),
        ("muse-glimmer.rope.dimension_count", GGUF_TYPE_UINT32, int(mcfg["head_dim"])),
        ("muse-glimmer.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, float(mcfg["rms_norm_eps"])),
        ("muse-glimmer.post_norm_eps", GGUF_TYPE_FLOAT32, float(mcfg["post_norm_eps"])),
        ("muse-glimmer.attention.sliding_window", GGUF_TYPE_UINT32, int(mcfg["sliding_window"])),
        ("muse-glimmer.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, swa_mask)),
        ("muse-glimmer.rope.freq_base", GGUF_TYPE_FLOAT32, float(mcfg["rope_theta_global"])),
        ("muse-glimmer.rope.freq_base_swa", GGUF_TYPE_FLOAT32, float(mcfg["rope_theta_swa"])),
        ("muse-glimmer.rope.interleaved", GGUF_TYPE_UINT32, 1 if interleaved_rope else 0),
        ("muse-glimmer.logit_scale", GGUF_TYPE_FLOAT32, float(mcfg["output_multiplier"])),
        ("muse-glimmer.final_logit_softcapping", GGUF_TYPE_FLOAT32, float(mcfg["final_logit_softcapping"])),
    ]

    # Mandatory TQT/TQT3 code tags checked by src/core/gguf.cpp:399-410,433-435
    type_set = set(tensor_types)
    if GGML_TQT in type_set:
        kvs.append((TQT_CODE_KEY, GGUF_TYPE_STRING, TQT_CODE_TAG))
    if GGML_TQT3 in type_set:
        kvs.append((TQT3_CODE_KEY, GGUF_TYPE_STRING, TQT3_CODE_TAG))

    if model_dir is not None:
        kvs.extend(build_muse_tokenizer_kv(model_dir, int(mcfg["vocab_size"]), mcfg))

    return kvs


def write_muse_overlay_gguf(path, tensors):
    """Write a TQT/TQT3 overlay GGUF (dense quantized matrices only) with required code tags."""
    type_set = {t for _, _, t, _ in tensors}
    kvs = [
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("general.architecture", GGUF_TYPE_STRING, "muse-glimmer-tqt"),
    ]
    if GGML_TQT in type_set:
        kvs.append((TQT_CODE_KEY, GGUF_TYPE_STRING, TQT_CODE_TAG))
    if GGML_TQT3 in type_set:
        kvs.append((TQT3_CODE_KEY, GGUF_TYPE_STRING, TQT3_CODE_TAG))
    return write_gguf_file(path, kvs, tensors)


_MUSE_VISION_DIRECT_MAP = {
    "vision_tower.patch_embedder.patch_embedding.weight": "v.patch_embd.weight",
    "vision_tower.patch_embedder.position_embedding_table.weight": "v.position_embd.weight",
    "vision_tower.ln_pre.weight": "v.pre_ln.weight",
    "vision_tower.ln_pre.bias": "v.pre_ln.bias",
    "vision_tower.ln_post.weight": "v.post_ln.weight",
    "vision_tower.ln_post.bias": "v.post_ln.bias",
    "vision_adapter.fc1.weight": "mm.fc1.weight",
    "vision_adapter.fc2.weight": "mm.fc2.weight",
    "vision_projection.weight": "mm.proj.weight",
}

_MUSE_VISION_LAYER_SUBMAP = {
    "norm1": "ln1",
    "norm2": "ln2",
    "attn.q_proj": "attn_q",
    "attn.k_proj": "attn_k",
    "attn.v_proj": "attn_v",
    "attn.proj": "attn_out",
    "mlp.fc1": "ffn_up",
    "mlp.fc2": "ffn_down",
}

_MUSE_VISION_LAYER_RE = re.compile(
    r"^vision_tower\.layers\.(\d+)\.(norm1|norm2|attn\.(?:q_proj|k_proj|v_proj|proj)|mlp\.(?:fc1|fc2))\.(weight|bias)$"
)

_MUSE_VISION_GGUF_RE = re.compile(
    r"^(?:v\.(?:patch_embd\.weight|position_embd\.weight|(?:pre_ln|post_ln)\.(?:weight|bias)"
    r"|blk\.\d+\.(?:ln1|ln2|attn_q|attn_k|attn_v|attn_out|ffn_up|ffn_down)\.(?:weight|bias))"
    r"|mm\.(?:fc1|fc2|proj)\.weight)$"
)


def map_muse_vision_tensor_name(name):
    """Map HF Muse vision tensor name to mmproj GGUF tensor name (src/vision/vision_muse.cpp:575-607)."""
    if _MUSE_VISION_GGUF_RE.match(name):
        return name
    s = name[6:] if name.startswith("model.") else name
    if s in _MUSE_VISION_DIRECT_MAP:
        return _MUSE_VISION_DIRECT_MAP[s]
    m = _MUSE_VISION_LAYER_RE.match(s)
    if m:
        layer_idx, sub, wb = m.groups()
        return f"v.blk.{layer_idx}.{_MUSE_VISION_LAYER_SUBMAP[sub]}.{wb}"
    raise ValueError(f"unrecognized Muse vision tensor name: {name!r}")


def write_muse_mmproj_gguf(path, raw_cfg, vision_tensors, dtype="bf16", model_dir=None):
    """Export standalone Muse-Glimmer vision mmproj GGUF (BF16, F16, F32, or Q8_0 for 2D matrices)."""
    vcfg = raw_cfg.get("vision_config", {})
    tcfg = raw_cfg.get("text_config", raw_cfg)
    n_layer = int(vcfg.get("num_hidden_layers", 50))
    n_embd = int(vcfg.get("hidden_size", 1536))
    n_ff = int(vcfg.get("intermediate_size", 8960))
    n_head = int(vcfg.get("num_attention_heads", 16))
    patch_size = int(vcfg.get("patch_size", 14))
    patch_temporal = int(vcfg.get("patch_temporal", vcfg.get("temporal_patch_size", 2)))
    merge_size = int(vcfg.get("merge_size", vcfg.get("spatial_merge_size", 2)))
    pos_emb_height = int(vcfg.get("pos_emb_height", 32))
    pos_emb_width = int(vcfg.get("pos_emb_width", 32))
    eps = float(vcfg.get("layer_norm_eps", 1e-5))
    text_eps = float(tcfg.get("rms_norm_eps", eps))
    proj_dim = int(tcfg.get("hidden_size", 6656))
    proj_hidden = int(raw_cfg.get("projector_hidden_size", 4096))
    sparse_factor = int(vcfg.get("sparse_factor", 4))
    vrp = vcfg.get("rope_parameters")
    rope_theta = float(vrp.get("rope_theta", 10000.0)) if isinstance(vrp, dict) else float(vcfg.get("rope_theta", 10000.0))

    max_image_tokens = int(raw_cfg.get("max_image_tokens", 4096))
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    if model_dir is not None:
        pp_path = Path(model_dir) / "preprocessor_config.json"
        if pp_path.is_file():
            pp = json.loads(pp_path.read_text(encoding="utf-8"))
            if isinstance(pp, dict):
                ip = pp.get("image_processor")
                pcfg = ip if isinstance(ip, dict) else pp
                if "max_image_tokens" in pcfg:
                    max_image_tokens = int(pcfg["max_image_tokens"])
                if isinstance(pcfg.get("image_mean"), list) and len(pcfg["image_mean"]) == 3:
                    image_mean = [float(x) for x in pcfg["image_mean"]]
                if isinstance(pcfg.get("image_std"), list) and len(pcfg["image_std"]) == 3:
                    image_std = [float(x) for x in pcfg["image_std"]]

    kvs = [
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("general.architecture", GGUF_TYPE_STRING, "clip"),
        ("clip.has_vision_encoder", GGUF_TYPE_BOOL, True),
        ("clip.projector_type", GGUF_TYPE_STRING, "muse_glimmer"),
        ("clip.vision.block_count", GGUF_TYPE_UINT32, n_layer),
        ("clip.vision.embedding_length", GGUF_TYPE_UINT32, n_embd),
        ("clip.vision.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("clip.vision.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("clip.vision.patch_size", GGUF_TYPE_UINT32, patch_size),
        ("clip.vision.patch_temporal", GGUF_TYPE_UINT32, patch_temporal),
        ("clip.vision.spatial_merge_size", GGUF_TYPE_UINT32, merge_size),
        ("clip.vision.pos_emb_height", GGUF_TYPE_UINT32, pos_emb_height),
        ("clip.vision.pos_emb_width", GGUF_TYPE_UINT32, pos_emb_width),
        ("clip.vision.sparse_factor", GGUF_TYPE_UINT32, sparse_factor),
        ("clip.vision.projection_dim", GGUF_TYPE_UINT32, proj_dim),
        ("clip.vision.projector_hidden_size", GGUF_TYPE_UINT32, proj_hidden),
        ("clip.vision.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, eps),
        ("clip.vision.text_rms_norm_epsilon", GGUF_TYPE_FLOAT32, text_eps),
        ("clip.vision.rope_theta", GGUF_TYPE_FLOAT32, rope_theta),
        ("clip.vision.max_image_tokens", GGUF_TYPE_UINT32, max_image_tokens),
        ("clip.vision.image_mean", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, image_mean)),
        ("clip.vision.image_std", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, image_std)),
    ]
    if isinstance(vcfg.get("layer_types"), list):
        kvs.append(("clip.vision.layer_types", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [str(x) for x in vcfg["layer_types"]])))

    mapped_items = [(map_muse_vision_tensor_name(name), name, arr) for name, arr in vision_tensors.items()]
    packed = []
    for gguf_name, orig_name, arr in sorted(mapped_items, key=lambda x: x[0]):
        # arr is a torch.Tensor on CPU or numpy ndarray
        if hasattr(arr, "detach"):
            import torch  # noqa: PLC0415
            t = arr.detach().cpu()
            is_2d_mat = (
                t.ndim == 2
                and gguf_name.endswith(".weight")
                and t.shape[1] % 32 == 0
                and gguf_name != "v.position_embd.weight"
                and "position_embedding" not in orig_name
            )
            ne = tuple(reversed(t.shape))
            if dtype == "q8_0" and is_2d_mat:
                raw = q8_0_bytes(t.float().numpy())
                gtype = GGML_Q8_0
            elif dtype == "f32" or t.ndim == 1:
                raw = np.ascontiguousarray(t.float().numpy(), dtype="<f4").tobytes()
                gtype = GGML_F32
            elif dtype == "f16":
                raw = np.ascontiguousarray(t.half().numpy(), dtype="<f2").tobytes()
                gtype = GGML_F16
            else:
                raw = np.ascontiguousarray(t.to(torch.bfloat16).view(torch.uint16).numpy(), dtype="<u2").tobytes()
                gtype = GGML_BF16
        else:
            np_arr = np.asarray(arr)
            ne = tuple(reversed(np_arr.shape))
            is_2d_mat = (
                np_arr.ndim == 2
                and gguf_name.endswith(".weight")
                and np_arr.shape[1] % 32 == 0
                and gguf_name != "v.position_embd.weight"
                and "position_embedding" not in orig_name
            )
            if dtype == "q8_0" and is_2d_mat:
                raw = q8_0_bytes(np_arr.astype(np.float32))
                gtype = GGML_Q8_0
            elif dtype == "f32" or np_arr.ndim == 1:
                raw = np.ascontiguousarray(np_arr, dtype="<f4").tobytes()
                gtype = GGML_F32
            elif dtype == "f16":
                raw = np.ascontiguousarray(np_arr, dtype="<f2").tobytes()
                gtype = GGML_F16
            else:
                # float32 -> bf16 uint16 round-to-nearest-even via truncation+rounding
                u32 = np.ascontiguousarray(np_arr, dtype="<f4").view(np.uint32)
                bf16_u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
                raw = bf16_u16.tobytes()
                gtype = GGML_BF16
        packed.append((gguf_name, ne, gtype, raw))

    return write_gguf_file(path, kvs, packed)
