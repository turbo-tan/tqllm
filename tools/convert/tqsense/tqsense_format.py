"""tqSense GGUF: one qwen35 base model plus named modes (add-ons) that a request selects.

A mode's tensors sit next to the base's, under "tqsense.<mode>.":
  tqsense.<mode>.<base>.lora_a   [rank][cols]  (F16)   low-rank add-on of the 2-D base tensor <base>:
  tqsense.<mode>.<base>.lora_b   [rows][rank]  (BF16)  W_mode = W + B A (the mode's scale folded into B)
  tqsense.<mode>.<name>          the mode's own value of the small tensor <name> (a norm, ssm_a, dt_bias, conv1d), or a
                                 tensor the base does not have (the embedding mode's contextual.projection.weight)
GGUF shapes are innermost first: lora_a ne = [cols, rank], lora_b ne = [rank, rows] (llama.cpp's LoRA order).

Metadata ("tqsense." keys; the base keeps every qwen35.* / tokenizer.* key of a plain qwen35 GGUF):
  tqsense.version            u32   1
  tqsense.modes              [str] mode names, e.g. ["decide", "embed"]
  tqsense.base.source        str   where the base came from;  tqsense.base.sha256  str
  tqsense.<mode>.kind        str   "causal" (chat / completion logits) or "embedding" (pooled vectors)
  tqsense.<mode>.rank        u32   the largest add-on rank
  tqsense.<mode>.scale       f32   the scale a request in this mode runs its add-on at (1)
  tqsense.<mode>.source      str   the checkpoint the add-on was cut from; tqsense.<mode>.sha256 str
  tqsense.<mode>.energy_mean / energy_min  f32  share of ||delta||^2 the rank keeps (mean / min over the matrices)
  tqsense.<mode>.pplx.*      the pooling metadata of an embedding mode (pplx_context_to_gguf.py writes it as pplx.*;
                             here under the mode, since a top-level pplx.* marks a whole file as an embedding model)
"""
PREFIX = "tqsense"
VERSION = 1
KINDS = ("causal", "embedding")
PARTS = ("lora_a", "lora_b")


def mode_key(mode, key):
    return f"{PREFIX}.{mode}.{key}"


def lora_names(mode, base):
    return f"{PREFIX}.{mode}.{base}.lora_a", f"{PREFIX}.{mode}.{base}.lora_b"


def override_name(mode, name):
    return f"{PREFIX}.{mode}.{name}"


def check_mode_name(mode):
    if not mode or not all(c.isalnum() or c == "_" for c in mode) or mode in ("base", "version", "modes"):
        raise ValueError(f"mode name {mode!r}: letters, digits and _ only, not base / version / modes")
    return mode


def parse_name(name, modes):
    """(mode, base or value name, part) of a tqSense tensor name, part "lora_a" / "lora_b" / "value";
    None for a base tensor"""
    if not name.startswith(PREFIX + "."):
        return None
    mode, _, rest = name[len(PREFIX) + 1:].partition(".")
    if mode not in modes or not rest:
        raise ValueError(f"{name}: not a tensor of a listed mode {sorted(modes)}")
    for p in PARTS:
        if rest.endswith("." + p):
            return mode, rest[: -len(p) - 1], p
    return mode, rest, "value"


def read_modes(reader):
    """{mode: {"kind", "rank", "scale", "source", "sha256", "lora": {base: (a, b)}, "values": {name: tensor},
    "meta": {key: value}}} from a gguf.GGUFReader; raises on a missing half of a pair or inconsistent shapes"""
    f = reader.fields
    def val(k, default=None):
        return f[k].contents() if k in f else default
    if val(f"{PREFIX}.version") is None:
        return {}
    if int(val(f"{PREFIX}.version")) != VERSION:
        raise ValueError(f"tqsense.version {val(f'{PREFIX}.version')}, this reader knows {VERSION}")
    names = list(val(f"{PREFIX}.modes", []))
    out = {}
    for m in names:
        check_mode_name(m)
        meta = {k[len(mode_key(m, "")):]: v.contents() for k, v in f.items() if k.startswith(mode_key(m, ""))}
        kind = meta.get("kind")
        if kind not in KINDS:
            raise ValueError(f"mode {m}: kind {kind!r} (one of {KINDS})")
        out[m] = {"kind": kind, "rank": int(meta.get("rank", 0)), "scale": float(meta.get("scale", 1.0)),
                  "source": meta.get("source", ""), "sha256": meta.get("sha256", ""), "lora": {}, "values": {}, "meta": meta}
    halves = {}
    for t in reader.tensors:
        p = parse_name(t.name, out)
        if p is None:
            continue
        m, base, part = p
        if part == "value":
            out[m]["values"][base] = t
        else:
            halves.setdefault((m, base), {})[part] = t
    for (m, base), h in halves.items():
        if set(h) != set(PARTS):
            raise ValueError(f"mode {m}: {base} has only {sorted(h)}")
        a, b = h["lora_a"], h["lora_b"]
        # gguf-py shapes are GGUF ne order: a [cols, rank], b [rank, rows]
        if len(a.shape) != 2 or len(b.shape) != 2 or int(a.shape[1]) != int(b.shape[0]):
            raise ValueError(f"mode {m}: {base} lora_a {list(a.shape)} / lora_b {list(b.shape)} disagree on the rank")
        out[m]["lora"][base] = (a, b)
    return out
