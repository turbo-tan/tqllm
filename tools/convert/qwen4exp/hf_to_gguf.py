#!/usr/bin/env python3
"""Qwen4 / Qwen4 MoE / Qwen4-Exp Hugging Face checkpoint -> qwen4exp GGUF in the layout tqLLM loads.

The converter is upstream llama.cpp (MIT): convert_hf_to_gguf.py + conversion/qwen4exp.py, tested at master
1579b0254 (Qwen4 support: ggml-org/llama.cpp #33626). This wrapper changes one thing: upstream writes weights that
read the same input as one merged tensor (blk.N.hc_attn_down_inject, hc_ffn_down_inject, attn_qkv_gate,
ssm_beta_alpha); with --split (the default) they are written as their halves (hc_attn_down + hc_attn_inject,
hc_ffn_down + hc_ffn_inject, attn_qkv + attn_gate, ssm_beta + ssm_alpha), the layout of the Flash-Next GGUFs the
qwen4exp engine reads. Every other argument goes to convert_hf_to_gguf.py unchanged.

    python3 tools/convert/qwen4exp/hf_to_gguf.py --llama-cpp ~/llama.cpp <hf dir> --outtype bf16 --outfile out.gguf
"""
import argparse
import runpy
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--llama-cpp", required=True, type=Path, help="llama.cpp checkout with conversion/qwen4exp.py")
    ap.add_argument("--merged", action="store_true", help="keep upstream's merged shared-input tensors")
    args, rest = ap.parse_known_args()

    root = args.llama_cpp.resolve()
    script = root / "convert_hf_to_gguf.py"
    if not (root / "conversion" / "qwen4exp.py").is_file():
        sys.exit(f"{root}: no conversion/qwen4exp.py (needs llama.cpp with Qwen4 support, #33626)")
    sys.path.insert(0, str(root / "gguf-py"))
    sys.path.insert(0, str(root))

    if not args.merged:
        from conversion.qwen4exp import Qwen4ExpTextModel
        Qwen4ExpTextModel._SHARED_INPUT_MERGES = ()

    sys.argv = [str(script)] + rest
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
