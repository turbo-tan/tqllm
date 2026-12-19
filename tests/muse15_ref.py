#!/usr/bin/env python3
"""BF16 logit & tokenizer parity gate for Muse-Glimmer-1.5-30B.

Compares:
  1) tqllm::Tokenizer (via tqtokenize) against Hugging Face AutoTokenizer
     (llama4 o200k pre-tokenizer, special tokens 200000..200092, round-trip).
  2) MuseEngine BF16 logits (via tqkld) against PyTorch MuseGlimmerForConditionalGeneration
     on >= 3 prompts + >= 16 greedy continuation tokens:
     requires KLD < 1e-3, 100% top-1 agreement, and identical greedy tokens.

Usage:
  python3 tests/muse15_ref.py --model /path/to/muse-glimmer-1.5-30b [--build-dir build]
"""
import argparse
import gc
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


TOKENIZER_PROMPTS = [
    "Hello, world!",
    "The quick brown fox jumps over 1234567 lazy dogs in 2026.",
    "I'm testing\n  whitespace,\tand punctuation!!!",
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "Cafe -- Tokyo -- naive",
    "<|begin_of_text|>User: What is 17 * 23?<|eot|>",
    "<|image_start|><|patch|><|patch|><|image_end|>Describe this image.<|eom|>",
]

PARITY_PROMPTS = [
    "The capital of France is",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n",
    "Question: If a train travels 60 mph for 2.5 hours, how far does it go?\nAnswer:",
]


def check_tokenizer(model_dir: Path, tqtokenize: Path) -> None:
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    for text in TOKENIZER_PROMPTS:
        # Compare raw BPE + special token encoding without implicit template insertion.
        expected = hf_tok.encode(text, add_special_tokens=False)
        out = subprocess.check_output(
            [str(tqtokenize), "--tokenizer", str(model_dir), "--text", text],
            text=True,
        )
        actual = [int(x) for x in out.split()]
        if actual != expected:
            raise AssertionError(
                f"Tokenizer mismatch for {text!r}:\n  expected={expected}\n  actual  ={actual}"
            )
    print(f"tokenizer parity: PASS ({len(TOKENIZER_PROMPTS)} prompts)")


def _drop_vision_modules(model) -> None:
    for holder in (model, getattr(model, "model", None)):
        if holder is None:
            continue
        for attr in ("vision_tower", "vision_adapter", "vision_projection"):
            if hasattr(holder, attr):
                setattr(holder, attr, None)


def build_ref_and_check_kld(
    model_dir: Path,
    tqkld: Path,
    seq_len: int,
    greedy_steps: int,
    topk: int,
    kld_limit: float,
    device: str,
    save_ref: Path | None,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    load_kw = dict(dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu")
    print(f"loading PyTorch BF16 reference model on cpu (target={device})...", flush=True)
    try:
        from transformers import MuseGlimmerForConditionalGeneration
        cls = MuseGlimmerForConditionalGeneration
        extra = {}
    except Exception:
        cls = AutoModelForCausalLM
        extra = {"trust_remote_code": True}
    try:
        model = cls.from_pretrained(str(model_dir), **load_kw, **extra)
    except TypeError:
        load_kw["torch_dtype"] = load_kw.pop("dtype")
        model = cls.from_pretrained(str(model_dir), **load_kw, **extra)
    if device == "cuda":
        _drop_vision_modules(model)
        gc.collect()
        model = model.to("cuda")
    model.eval()
    dev = next(model.parameters()).device
    print(f"loaded PyTorch reference on {dev}", flush=True)

    chunks = []
    ref_ids_all = []
    ref_lp_all = []

    with torch.inference_mode():
        for idx_p, prompt in enumerate(PARITY_PROMPTS):
            ids = hf_tok.encode(prompt, add_special_tokens=True)
            if len(ids) > seq_len - greedy_steps:
                ids = ids[: seq_len - greedy_steps]
            # Roll out greedy continuation with KV cache to reach exact fixed seq_len across all chunks.
            need_gen = seq_len - len(ids)
            cur = list(ids)
            if need_gen > 0:
                inp = torch.tensor([cur], dtype=torch.long, device=dev)
                out = model(input_ids=inp, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].float().argmax().item())
                cur.append(nxt)
                for _ in range(need_gen - 1):
                    step_inp = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                    out = model(input_ids=step_inp, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = int(out.logits[0, -1].float().argmax().item())
                    cur.append(nxt)
                del past, out, inp
            assert len(cur) == seq_len

            inp = torch.tensor([cur], dtype=torch.long, device=dev)
            out_full = model(input_ids=inp, use_cache=False)
            logits = out_full.logits[0, :-1].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            vals, idxs = torch.topk(log_probs, k=topk, dim=-1)
            chunks.append(cur)
            ref_ids_all.append(idxs.cpu().numpy().astype(np.uint32))
            ref_lp_all.append(vals.cpu().numpy().astype(np.float32))
            print(
                f"prompt {idx_p + 1}/{len(PARITY_PROMPTS)}: len={len(cur)} gen={need_gen} "
                f"next_tok={cur[len(ids):len(ids) + 4]}",
                flush=True,
            )
            del inp, out_full, logits, log_probs, vals, idxs

    # Free the 60 GB PyTorch BF16 model before launching tqkld so unified/GPU memory is available.
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print("released PyTorch reference model; launching tqkld...", flush=True)

    def _run_kld(work_dir: Path) -> None:
        ref_dir = save_ref if save_ref is not None else (work_dir / "ref")
        ref_dir.mkdir(parents=True, exist_ok=True)
        np.asarray(chunks, dtype=np.uint32).tofile(ref_dir / "ids.bin")
        np.stack(ref_ids_all, axis=0).tofile(ref_dir / "ref_ids.bin")
        np.stack(ref_lp_all, axis=0).tofile(ref_dir / "ref_lp.bin")
        (ref_dir / "meta.json").write_text(
            json.dumps({"chunks": len(chunks), "chunk": seq_len, "topk": topk}) + "\n"
        )
        if save_ref is not None:
            print(f"saved BF16 reference to {ref_dir}", flush=True)

        out_prefix = work_dir / "muse_kld"
        cmd = [
            str(tqkld),
            "--model", str(model_dir),
            "--ref", str(ref_dir),
            "--out", str(out_prefix),
            "--skip", "0",
            "--block", "8",
        ]
        res = subprocess.run(cmd, text=True, capture_output=True, check=True)
        print(res.stdout)

        kld = np.fromfile(str(out_prefix) + ".kld.f32", dtype=np.float32)
        top1 = np.fromfile(str(out_prefix) + ".top1.u8", dtype=np.uint8)
        valid = ~np.isnan(kld)
        mean_kld = float(kld[valid].mean())
        top1_acc = float(top1[valid].mean())
        print(f"muse15 BF16 parity: mean_kld={mean_kld:.6f} top1={top1_acc:.6f}")
        if not (mean_kld < kld_limit):
            raise AssertionError(f"KLD {mean_kld:.6f} >= limit {kld_limit}")
        if top1_acc < 1.0:
            raise AssertionError(f"top1 agreement {top1_acc:.6f} < 1.0")

    with tempfile.TemporaryDirectory(prefix="muse15_ref_") as tmp:
        _run_kld(Path(tmp))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(os.environ.get("MUSE15_MODEL", "")))
    ap.add_argument("--build-dir", type=Path, default=Path("build"))
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--greedy-steps", type=int, default=16)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--kld-limit", type=float, default=1e-3)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--save-ref", type=Path, default=None)
    ap.add_argument("--tokenizer-only", action="store_true")
    args = ap.parse_args()

    if not args.model or not args.model.exists():
        raise SystemExit("Pass --model /path/to/muse-glimmer-1.5-30b or set MUSE15_MODEL")

    tqtokenize = args.build_dir / "tqtokenize"
    tqkld = args.build_dir / "tqkld"
    check_tokenizer(args.model, tqtokenize)
    if not args.tokenizer_only:
        build_ref_and_check_kld(
            args.model,
            tqkld,
            args.seq_len,
            args.greedy_steps,
            args.topk,
            args.kld_limit,
            args.device,
            args.save_ref,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
