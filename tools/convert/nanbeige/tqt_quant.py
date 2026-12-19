#!/usr/bin/env python3
"""TQT quantiser for the dense matrices of Nanbeige4 (looped, 22 layers x 2 passes share the weights).

One reference forward over calibration text collects, per matrix input, H = sum over BOTH passes of x x^T (the weights are
shared, so both passes' inputs count); BlockLDLQ + tail-biting Viterbi (tools/convert/qwen35/tqt.py, the c2 code) then
quantises each matrix in TQ4's rotated basis, and the result is written as an overlay next to the checkpoint:
<model>/tqt_dense.gguf (GGUF type 306, engine tensor names, tqllm.tqt.code = tqt-c2-v1). The engine uses the overlay's
tensors in place of the BF16 ones (src/core/hf/arch_nanbeige.cpp).

Needs PyTorch with CUDA and nvcc (the Viterbi kernel builds on first use). Run: tqt_quant.py --model <hf folder>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_CONVERT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_CONVERT_DIR / "qwen35"))
sys.path.insert(0, str(_CONVERT_DIR / "inkling2"))
sys.path.insert(0, str(_CONVERT_DIR))
import tqt  # noqa: E402
import tqt3  # noqa: E402, F401
import tqv12  # noqa: E402
from muse import MUSE_PRESETS, is_muse_config, quantize_muse  # noqa: E402
from muse.muse_tqt import assemble_muse_work, dump_muse_work, quant_muse_work  # noqa: E402

DAMP = {"qkv": 0.1, "o": 0.1, "gu": 0.3, "down": 0.3, "head": 0.1}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_weights(model, dev):
    import glob  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    W = {}
    for f in sorted(glob.glob(str(Path(model) / "*.safetensors"))):
        with safe_open(f, "pt") as s:
            for k in s.keys():  # noqa: SIM118
                W[k] = s.get_tensor(k).to(torch.bfloat16).to(dev)
    return W


def calib_tokens(model, path, seqs, seqlen):
    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(model)
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    need = seqs * seqlen
    if len(ids) < need:
        raise SystemExit(f"{path}: {len(ids)} tokens, {need} needed")
    return np.array(ids[:need], dtype=np.int64).reshape(seqs, seqlen)


class Ref:
    """bf16 reference forward (the semantics of tests/nanbeige_torch_ref.py, batched) with input hooks"""

    def __init__(self, W, cfg):
        import torch  # noqa: PLC0415
        self.W, self.c = W, cfg
        hd = cfg["head_dim"]
        self.inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, hd, 2, device=W["model.norm.weight"].device).float() / hd))

    def rms(self, x, w):
        import torch  # noqa: PLC0415
        xf = x.float()
        return (w.float() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.c["rms_norm_eps"]))).to(x.dtype)

    def rope(self, x, pos):
        import torch  # noqa: PLC0415
        f = torch.outer(pos.float(), self.inv)
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos()[None, :, None], emb.sin()[None, :, None]
        h = x.shape[-1] // 2
        r = torch.cat([-x[..., h:], x[..., :h]], -1)
        return (x.float() * cos + r.float() * sin).to(x.dtype)

    def forward(self, ids, hook):
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415, N812
        W, c = self.W, self.c
        B, T = ids.shape
        NH, NKV, HD = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        pos = torch.arange(T, device=ids.device)
        x = W["model.embed_tokens.weight"][ids]
        for _ in range(c["num_loops"]):
            for l in range(c["num_hidden_layers"]):
                p = f"model.layers.{l}."
                h = self.rms(x, W[p + "input_layernorm.weight"])
                hook(l, "qkv", h)
                q = (h @ W[p + "self_attn.q_proj.weight"].T).view(B, T, NH, HD)
                k = (h @ W[p + "self_attn.k_proj.weight"].T).view(B, T, NKV, HD)
                v = (h @ W[p + "self_attn.v_proj.weight"].T).view(B, T, NKV, HD)
                q, k = self.rope(q, pos), self.rope(k, pos)
                o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
                                                   enable_gqa=True).transpose(1, 2).reshape(B, T, NH * HD)
                hook(l, "o", o)
                x = x + o @ W[p + "self_attn.o_proj.weight"].T
                h = self.rms(x, W[p + "post_attention_layernorm.weight"])
                hook(l, "gu", h)
                a = F.silu(h @ W[p + "mlp.gate_proj.weight"].T) * (h @ W[p + "mlp.up_proj.weight"].T)
                hook(l, "down", a)
                x = x + a @ W[p + "mlp.down_proj.weight"].T
            x = self.rms(x, W["model.norm.weight"])
        hook(-1, "head", x)


def gstr(b):
    return np.uint64(len(b)).tobytes() + b


def write_overlay(path, tensors):
    """tensors: [(name, (cols, rows), raw bytes)] -> GGUF v3, alignment 32, type 306"""
    infos, blobs, off = [], [], 0
    for name, ne, b in tensors:
        infos.append((name, ne, off))
        blobs.append(b + bytes((-len(b)) % 32))
        off += len(b) + (-len(b)) % 32
    head = b"GGUF" + np.uint32(3).tobytes() + np.uint64(len(infos)).tobytes() + np.uint64(1).tobytes()
    head += gstr(tqt.CODE_KEY.encode()) + np.uint32(8).tobytes() + gstr(tqt.CODE_TAG.encode())
    for name, ne, o in infos:
        head += gstr(name.encode()) + np.uint32(len(ne)).tobytes() + b"".join(np.uint64(x).tobytes() for x in ne)
        head += np.uint32(tqt.GGUF_TYPE).tobytes() + np.uint64(o).tobytes()
    head += bytes((-len(head)) % 32)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="", help="HF checkpoint dir (not required for --quant-work / --assemble-work)")
    ap.add_argument("--arch", choices=("auto", "nanbeige", "muse_glimmer"), default="auto",
                    help="model architecture (auto-detected from config.json by default)")
    ap.add_argument("--calib", default="", help="calibration text")
    ap.add_argument("--calib-manifest", default="", help="JSON calibration sequence manifest (Muse)")
    ap.add_argument("--wiki", default="", help="WikiText-2 train text path for balanced calibration (Muse)")
    ap.add_argument("--srcdir", default="", help="repository source dir for balanced calibration (Muse)")
    ap.add_argument("--out", default="", help="output GGUF path (default: <model>/tqt_dense.gguf or muse-glimmer-<preset>.gguf)")
    ap.add_argument("--multi-out", default="",
                    help="comma-separated PRESET=PATH list for single-pass multi-preset Muse export")
    ap.add_argument("--dump-work", default="", help="Muse step 1: run BF16 forward only and dump work_*.pt to DIR")
    ap.add_argument("--quant-work", default="", help="Muse step 2: quantize dumped work_*.pt in DIR to quant_*.pt")
    ap.add_argument("--assemble-work", default="", help="Muse step 3: assemble quant_*.pt in DIR into GGUF(s)")
    ap.add_argument("--quant-head", action="store_true", help="quantize work_head.pt during --quant-work")
    ap.add_argument("--preset", "--bitrate", dest="preset", choices=tuple(MUSE_PRESETS), default="tqt3-3090",
                    help="Muse-Glimmer bitrate preset (default: tqt3-3090)")
    ap.add_argument("--mode", choices=("standalone", "overlay"), default="standalone",
                    help="Muse-Glimmer export mode: standalone GGUF or overlay GGUF")
    ap.add_argument("--single-pass", dest="single_pass", action="store_true", default=None,
                    help="Muse layer-by-layer single pass (default for full standalone export)")
    ap.add_argument("--no-single-pass", dest="single_pass", action="store_false",
                    help="use multi-group MuseRef forward path instead of single-pass")
    ap.add_argument("--seqs", type=int, default=None, help="calibration sequences (default: 128 Nanbeige, 256 Muse)")
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=None, help="calibration batch size (default: 8)")
    ap.add_argument("--group", type=int, default=6, help="layers whose Hessians are held at once")
    ap.add_argument("--layers", default="", help="a-b (default: all)")
    ap.add_argument("--head", action="store_true", help="also quantise lm_head (always on for standalone Muse)")
    ap.add_argument("--scales", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weight-device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="where Muse BF16 weights reside during calibration (auto streams from CPU when VRAM < 64 GiB)")
    ap.add_argument("--head-fmt", choices=("auto", "tqt", "tqt3"), default="auto",
                    help="override Muse lm_head format (auto uses preset default: tqt for tqt3-3090/tqt4/tqt3-mix, tqt3 for tqt3)")
    ap.add_argument("--mmproj-out", default="", help="optional standalone Muse vision mmproj GGUF output path")
    ap.add_argument("--mmproj-dtype", choices=("bf16", "f16", "f32", "q8_0"), default="bf16",
                    help="tensor dtype for optional Muse vision mmproj GGUF")
    a = ap.parse_args(argv)
    import torch  # noqa: PLC0415

    work_modes = [m for m in (a.dump_work, a.quant_work, a.assemble_work) if m]
    if len(work_modes) > 1:
        ap.error("--dump-work, --quant-work, and --assemble-work are mutually exclusive")
    if work_modes and a.arch == "nanbeige":
        ap.error("--dump-work / --quant-work / --assemble-work are only supported for muse_glimmer")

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

    cfg = json.loads((Path(a.model) / "config.json").read_text(encoding="utf-8"))
    arch = ("muse_glimmer" if is_muse_config(cfg) else "nanbeige") if a.arch == "auto" else a.arch

    if arch == "muse_glimmer":
        seqs = 256 if a.seqs is None else a.seqs
        batch = 8 if a.batch is None else a.batch
        if a.dump_work:
            dump_muse_work(
                model_dir=a.model,
                work_dir=a.dump_work,
                calib_path=a.calib,
                calib_manifest=a.calib_manifest,
                wiki_path=a.wiki,
                srcdir=a.srcdir,
                seqs=seqs,
                seqlen=a.seqlen,
                batch=batch,
                device=a.device,
                weight_device=a.weight_device,
                mmproj_out=a.mmproj_out,
                mmproj_dtype=a.mmproj_dtype,
                raw_cfg=cfg,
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
            seqs=seqs,
            seqlen=a.seqlen,
            batch=batch,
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
            raw_cfg=cfg,
        )
        return

    if not a.calib:
        ap.error("--calib is required for nanbeige")
    seqs = 128 if a.seqs is None else a.seqs
    batch = 8 if a.batch is None else a.batch
    L = cfg["num_hidden_layers"]
    lo, hi = (int(x) for x in a.layers.split("-")) if a.layers else (0, L - 1)
    dev = a.device
    torch.backends.cuda.matmul.allow_tf32 = False
    log("loading weights")
    W = load_weights(a.model, dev)
    ids = torch.from_numpy(calib_tokens(a.model, a.calib, seqs, a.seqlen)).to(dev)
    ref = Ref(W, cfg)
    out_t = []
    rolls = {"qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "o": ("self_attn.o_proj",),
             "gu": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",)}
    ename = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
             "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
    groups = [list(range(g, min(g + a.group, hi + 1))) for g in range(lo, hi + 1, a.group)]
    if a.head:
        groups.append([-1])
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
                H[key] = torch.zeros(X.shape[1], X.shape[1], device=dev)
            H[key].addmm_(X.T, X)

        with torch.no_grad():
            for b in range(0, seqs, batch):
                ref.forward(ids[b:b + batch], hook)
        log(f"layers {grp[0]}..{grp[-1]}: Hessians over {seqs * a.seqlen} tokens x passes in {time.time() - t0:.0f} s")
        for (l, role), Hn in sorted(H.items()):
            t1 = time.time()
            Hr = tqv12.rotate_h((Hn + Hn.T) / 2)
            if role == "head":
                names, enames = ["lm_head"], ["output.weight"]
                mats = [W["lm_head.weight"]]
            else:
                names = [f"model.layers.{l}.{n}" for n in rolls[role]]
                enames = [f"blk.{l}.{ename[n]}.weight" for n in rolls[role]]
                mats = [W[n + ".weight"] for n in names]
            Wf = torch.cat([m.float() for m in mats], 0)
            Wr = tqv12.rot_last(Wf)
            s, st, Q = tqt.gptq(Wr, Hr, damp=DAMP[role], gammas=tqt.gammas(a.scales), damp_form="median", order=True, refit=True)
            err = tqv12.rel_err(Q, Wr, Hr)
            raw = tqt.pack(s.cpu().numpy(), st.cpu().numpy())
            r0 = 0
            for m, en in zip(mats, enames):
                r1 = r0 + m.shape[0]
                out_t.append((en, (m.shape[1], m.shape[0]), np.ascontiguousarray(raw[r0:r1]).tobytes()))
                r0 = r1
            stats[f"{l}:{role}"] = err
            log(f"  L{l} {role} {tuple(Wr.shape)} output error {err:.5f} in {time.time() - t1:.0f} s")
            del Hr, Wr, Wf, Q, s, st
            torch.cuda.empty_cache()
        del H
    path = Path(a.out) if a.out else Path(a.model) / "tqt_dense.gguf"
    write_overlay(path, out_t)
    (path.parent / (path.name + ".stats.json")).write_text(json.dumps(stats, indent=1))
    log(f"wrote {path}: {len(out_t)} tensors, {sum(len(b) for _, _, b in out_t) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
