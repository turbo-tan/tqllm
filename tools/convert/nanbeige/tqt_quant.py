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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35"))
import tqt  # noqa: E402
import tqv12  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True, help="calibration text")
    ap.add_argument("--out", default="", help="overlay path (default: <model>/tqt_dense.gguf)")
    ap.add_argument("--seqs", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--group", type=int, default=6, help="layers whose Hessians are held at once")
    ap.add_argument("--layers", default="", help="a-b (default: all)")
    ap.add_argument("--head", action="store_true", help="also quantise lm_head")
    ap.add_argument("--scales", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch  # noqa: PLC0415
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    L = cfg["num_hidden_layers"]
    lo, hi = (int(x) for x in a.layers.split("-")) if a.layers else (0, L - 1)
    dev = a.device
    torch.backends.cuda.matmul.allow_tf32 = False
    log("loading weights")
    W = load_weights(a.model, dev)
    ids = torch.from_numpy(calib_tokens(a.model, a.calib, a.seqs, a.seqlen)).to(dev)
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
            for b in range(0, a.seqs, a.batch):
                ref.forward(ids[b:b + a.batch], hook)
        log(f"layers {grp[0]}..{grp[-1]}: Hessians over {a.seqs * a.seqlen} tokens x passes in {time.time() - t0:.0f} s")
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
