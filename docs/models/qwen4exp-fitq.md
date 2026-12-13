# Qwen4-35B-A3B FITQ (Experimental)

Tested checkpoints: [needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw](https://huggingface.co/needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw)
and [aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (v1.0.3). Other FITQ packs are untested.

Give `tqserve` the folder containing `model.fitq`, `config.json`, and the
tokenizer and chat template sidecars, or the path to `model.fitq` itself.

```sh
tqserve --model /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --context 4096 --np 1
tqserve --model /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --context 4096 --np 1 --mtp
tqserve --model /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --context 4096 --np 1 --mtp --draft-vocab /path/to/qwen4_40960.txt
# Vision: pass the FITQ folder (or model.fitq) or an external mmproj GGUF to --mmproj
tqserve --model /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --mmproj /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --context 4096 --np 1 --mtp
# Two GPUs (--split layer): rank 1 on GPU 1, rank 0 serving on GPU 0
CUDA_VISIBLE_DEVICES=1 tqserve --model /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --context 262144 --np 1 --mtp --split layer --tp-rank 1 --tp-world 2 --tp-peer 127.0.0.1 &
CUDA_VISIBLE_DEVICES=0 tqserve --model /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --mmproj /path/to/Qwen4-35B-A3B-FITQ-4.0bpw --context 262144 --np 1 --mtp --split layer --tp-rank 0 --tp-world 2 --port 8084
```

The FITQ path is experimental and requires CUDA sm_80 or newer. It supports one
slot (`--np 1`) on one GPU or across two GPUs via `--split layer`, with optional
native `--mtp` drafting, `--draft-vocab` sub-head slicing (`--draft-vocab`
without `--mtp` is ignored; non-`plain8` or output-rotated LM heads are refused
when slicing), and `--mmproj` vision encoding (either directly from the FITQ
folder / `model.fitq` or from an external `mmproj` GGUF). External drafters,
DFlash2, `--self-spec`, hot/cold expert manifests, loop adapters, `--np > 1`,
and `--split experts` are outside this scope. The server reports the fitted
context, expert bank size, and active MTP drafter at startup and in `/health`.

Verified on 1x and 2x NVIDIA RTX 3090 (sm_86, Linux, CUDA 13.1). Not run on RTX
40 (sm_89), H100 (sm_90), RTX 50 / GB10 (sm_120), or V100 (sm_70, refused at
load).

## Arithmetic

- Rotated weights use A8. The engine rounds the input to BF16, applies the
  signs and the FP32 Hadamard transform (pre-scaled by `1/sqrt(block)`), and
  takes one absolute maximum over the **whole rotated vector**. The resulting
  signed int8 activations use round-to-nearest-even, with int32 dot products.
- The FP32 epilogue applies the scales and inverse output rotation. Trunk
  projection outputs round to BF16; the plain8 head returns FP32 logits.
  Exactly stored BF16 and F32 tensors use the engine's floating-point paths.
  The tensor view converts the checkpoint's zero-centred RMSNorm weights to
  `1 + weight`; the gated GDN norm already stores its multiplier.
- The loader repacks tiles into kernel order. Resident expert banks contain the
  down-projection signs for each slot; gate and up share one activation
  preparation per layer. The trunk router uses BF16 weights with FP32
  accumulation and lowest-index top-k tie breaking. GDN recurrent state is
  FP32 by default, and the attention cache uses the engine's selected KV format
  (BF16 by default at 4K).
- Token embeddings and the PLE n-gram table are gathered by row on the host.
  The n-gram table is read by file offset across its shards and stays out of
  device memory. Only the gathered rows go to the GPU.
- With `--mtp`, the built-in MTP block loads its split `eh_proj_embd` and
  `eh_proj_hidden` projections independently to preserve their separate A8
  input rotations, and caches static MTP CUDA graphs across requests. With
  `--draft-vocab`, the unrotated-output `plain8` LM head is row-sliced on the
  host before upload while full-vocabulary verification stays unchanged.
