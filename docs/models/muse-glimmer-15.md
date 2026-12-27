# Muse-Glimmer-1.5-30B

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

> **Status:** Validated on **`meta-models/Muse-Glimmer-1.5-30B`** (52-layer text decoder + 50-layer ViT + projector). Verified across BF16 text parity (mean KLD `0.000355`, top1 `1.000`), vision feature parity (`cos_sim 0.999542` vs FP32 reference), GSM8K-200 (`196/200 = 98.0%` across all 4 TQT v2 GGUFs), single RTX 3090 24 GB multimodal `tqserve`, GB10, and Tesla V100 (`sm_70` ctest).

## Overview

`Muse-Glimmer-1.5-30B` is a 52-layer multimodal vision-language model combining a dense hybrid sliding-window / NoPE text decoder with a 50-layer native-resolution ViT and projector:

- **52-layer text decoder:** alternating sliding-window attention (SWA) and NoPE full-attention layers, `qk_scale_factor=3.87`, attention output gating (`self_attn.gate_proj`), sandwich norms, and logit softcapping.
- **50-layer ViT + adapter + projector:** native-resolution `smart_resize` (up to `4096` visual tokens, aligned to `28`), temporal patch duplication (`temporal_patch_size=2`), 32x32 learned grid position interpolation, 448-px windowing + axial 2D RoPE on non-global layers, 2x2 pixel shuffle, bias-free GELU adapter, linear projector (`4096 -> 6656`), and weightless `perception_emb_norm` (`RMSNorm` without scale). Layers stream one at a time on GPU (`~0` idle VRAM) and `<|patch|>` placeholders expand automatically into `<|image_start|>`, `nx * ny` `<|patch|>` tokens, and `<|image_end|>`.
- **Multi-channel output & reasoning controls:** Muse emits `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`. `tqserve` treats `<|eom|>` as non-EOG, routes `to=self` / `to=commentary` into `reasoning_content` and `to=user` into `content` (both streaming SSE and non-streaming), and honours `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) as well as `enable_thinking: false` (`think_off`).

## Supported inputs

1. **Hugging Face BF16 folder (`--model` / `--model-dir`):** loads text weights, embedded 50-layer vision encoder/projector safetensors, tokenizer, and `chat_template.jinja` directly from the model directory.
2. **Standalone TQT v2 GGUFs (`TQ_XS`, `TQ_S`, `TQ_M`, `TQ_L`) + `--mmproj`:** pass any quantized text GGUF with `--mmproj Muse-Glimmer-1.5-30B-mmproj-BF16.gguf` (or keep a sibling `mmproj*.gguf` in the same folder for auto-detection).

3. **[TQX_M, TQX_S and TQX_XS GGUFs](https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQX) (3.8.0), for 16 GB cards and up:** 14.2, 13.3 and 11.9 GB, with the weights for sparse attention inside. The smaller files leave more room for long chats.

## The date in the prompt

Muse Glimmer 1.5's chat template writes today's date into the system prompt (`Current date: ...`) unless the request gives
`current_date`. With temperature 0 the same question can therefore get another answer on another day, and with a drafter
another speed. `tqserve` says so in one line at the start. To keep the date fixed, start the server with
`--chat-template-kwargs '{"current_date":"2026-12-24"}'`, or send `"chat_template_kwargs": {"current_date": "2026-12-24"}`
in a request.

## Very long chats (sparse attention, NVIDIA)

`--qsa-from N` lets a step past N tokens of context read only the positions an indexer picks. It is off by default, works with `--np 1` on one GPU, and is an approximation: the text can differ. The prompt is read as before; only writing gets faster. It pays in long chats only: on an RTX 3090 writing was 4 % slower at 59,000 tokens and faster at 110,000 and 220,000. It needs a file with the indexer, such as `TQX_M`, `TQX_S` or `TQX_XS`:

24 GB card:

```bash
tqserve --model Muse-Glimmer-1.5-30B-TQX_M.gguf -md Muse-Glimmer-1.5-30B-assistant-Q4_0.gguf \
  --context 262144 -ctk q8_0 -ctv q8_0 --qsa-from 131072 --prompt-cache on --port 8080
```

16 GB card, with the smaller file:

```bash
tqserve --model Muse-Glimmer-1.5-30B-TQX_S.gguf -md Muse-Glimmer-1.5-30B-assistant-Q4_0.gguf \
  --context 131072 -ctk q4_0 -ctv q4_0 --qsa-from 100000 --prompt-cache on --port 8080
```

## Memory on a 16 GB card

- **Context above 65536:** add `-ctk q4_0 -ctv q4_0`. The default K/V format does not fit there beside the model and a drafter.
- **Long chats with TQX_M:** with the drafter and `--context 65536`, a chat longer than about 57,000 tokens goes on without drafts (27 tok/s
  at 61,717 tokens on an RTX 5060 Ti). The next short chat loads the drafter again, which takes about 4 seconds.
- **Images (`--mmproj`):** TQX_M starts without the drafter (`-md`), because a large image and the drafter do not fit together. The server
  says so at the start; answers are then written slower.

## Running on a single RTX 3090 (24 GB)

```bash
./build/tqserve \
  --model Muse-Glimmer-1.5-30B-TQ_L.gguf \
  -md Muse-Glimmer-1.5-30B-assistant-Q8_0.gguf \
  --mmproj Muse-Glimmer-1.5-30B-mmproj-BF16.gguf \
  --context 8192 --host 0.0.0.0 --port 8080
```

Query the OpenAI-compatible endpoint with an image and low reasoning effort (or `"enable_thinking": false` to skip `to=self` reasoning):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        {"type": "text", "text": "Describe the image briefly."}
      ]
    }],
    "reasoning_effort": "low",
    "max_tokens": 384
  }'
```

## Verified quality & single-RTX 3090 numbers

Measured on one RTX 3090 (`sm_86`, `--context 8192 --np 1 --mmproj`). Held-out KLD against BF16 is measured across `16,112` positions on GB10 (`BF16 ref` baseline: `0.00385` mean / `0.00012` median KLD, `98.92%` top1, `7.7986` PPL).

| Variant | Size (file bpw) | KLD vs BF16 (mean / med) | Top1 | GSM8K-200 | 3090 warm dec | 5.2K prefill | Peak VRAM (w/ mmproj) |
|---|---|---:|---:|---:|---:|---:|---:|
| `BF16 (ref)` | - | `0.00385 / 0.00012` | `98.92%` | - | - | - | - |
| `TQ_XS` | `11.80 GB` (`3.39`) | `0.10554 / 0.01577` | `89.85%` | `98.0% (196/200)` | `46.9 tok/s` | `2,473.8 tok/s` | `14,606 MiB` |
| `TQ_S` | `11.97 GB` (`3.44`) | `0.10399 / 0.01483` | `89.94%` | `98.0% (196/200)` | `46.8 tok/s` | `2,482.9 tok/s` | `14,726 MiB` |
| `TQ_M` | `12.52 GB` (`3.60`) | `0.07286 / 0.00988` | `92.18%` | `98.0% (196/200)` | `46.4 tok/s` | `2,469.2 tok/s` | `15,248 MiB` |
| `TQ_L` | `15.12 GB` (`4.34`) | `0.03788 / 0.00353` | `95.20%` | `98.0% (196/200)` | `45.5 tok/s` | `2,436.9 tok/s` | `17,744 MiB` |

## Which file to pick

- **`TQ_L` (`15.12 GB`, `4.34` file bpw, `17,744 MiB` snapshot VRAM w/ `--mmproj`):** full 4-bit TQT; best quality (`KLD 0.03788`, `95.20%` top1) and `DFlash2` pairing (`273.9 tok/s` text decode on one 24 GB RTX 3090).
- **`TQ_M` (`12.52 GB`, `3.60` file bpw, `15,248 MiB` snapshot VRAM w/ `--mmproj`):** mixed TQT3 FFN + 4-bit TQT attention/head; reduces held-out KLD by ~30% vs `TQ_XS` (`0.07286` vs `0.10554`, `92.18%` top1) at `+0.72 GB` file size.
- **`TQ_S` (`11.97 GB`, `3.44` file bpw, `14,726 MiB` snapshot VRAM w/ `--mmproj`):** TQT3 body + 4-bit TQT head; for 16 GB cards (`155.9 tok/s` w/ `DFlash2 Q8_0` and `--mmproj` on an RTX 3090).
- **`TQ_XS` (`11.80 GB`, `3.39` file bpw, `14,606 MiB` snapshot VRAM w/ `--mmproj`):** smallest all-TQT3 quantization for maximum KV headroom.

## Exact mode (`--exact on|strict|off`, CUDA)

Under `--exact on` and `--exact strict`, the CUDA engine disables `Int8Gemm` prefill (`n >= 17` on `sm_80/86/89/120`),
`Fp8Gemm` MXFP8 prefill (`n >= 256` on `NVF4` W4A16, `sm_120+`), `NVF4` W4A16 dynamic E2M1 activation quantization
(`n >= 256`), non-native `m.fmt->gemm()` kernels (`TQT` / `TQT3` / `TQ4` / `TQV` `mma_f16acc_k16r` and `TQ3_4S`
`tq3_gemm_h_k<true>` `mma_f16h`), and lossy TP=2 sysmem BFP10/BFP15x8 allreduce staging for `GGML_FQ4` (falling back
to lossless-for-BF16 sysmem staging after rounding each rank's partial `o`/`ffn_down` output from FP32 -> BF16 when
P2P/UVA is off across two GPUs). Prefill routes through `dequant_h` + `cublasGemmEx`
(`CUBLAS_COMPUTE_32F` with `CUDA_R_32F` output converted directly to BF16 via `f32_to_bf16`), while checkpoint-native quantized-activation formats (`FQ4` W4A8 where enabled and MMA-supported
`NVF4` `layout==1` W4A4) keep their native kernels. `--prefill-int8 on|off` and `--prefill-fp8 on|off` (omitted = auto)
override those two prefill paths directly (`on` conflicts with `--exact on` / `--exact strict`, and `off` keeps them
disabled under `--exact off`). When `kv_format` is omitted, per-GPU VRAM on the selected devices is under 48 GiB (or
lacks VMM), compute capability is `sm_80+`, and per-GPU global BF16 KV exceeds 4 GiB, `--exact on` warns about the
automatic Q4-g32 downgrade while `--exact strict` refuses to load. `--prefill-int8 on`, `--prefill-fp8 on`, lossy
`-ctk` / `-ctv` / `--kv`, and `--qsa-from N` remain conflicts. Residual approximations:
FP16 weight dequant (`dequant_h`) and FP16 input conversion (`prep_input`) fed to `cublasGemmEx` (`CUBLAS_COMPUTE_32F`
with direct `FP32 -> BF16` output; in synthetic `tqt4` `n=128` parity tests vs token-by-token `step()` on `sm_86`, this
gives `max=0.03330` vs `0.03990` for `tqt_gemm_h_k`, both `top1=1`), FP32 -> BF16 partial-output rounding before
cross-rank summation on non-P2P TP=2 `GGML_FQ4` (vs FP32 allreduce on P2P/same-device TP=2), `__expf` and BF16 softmax
`P` rounding in FlashAttention, `rsqrtf` in RMSNorm, and `muse_tp.cpp` not forwarding `all_rows` as `exact_verify` into
`linear_prepared`.

Measured on one GB10 (`sm_121`, `--context 8192 --np 1`, no drafter, BF16/BF16 KV, `temperature 0`,
`enable_thinking: false`, `ignore_eos: true`, `Prompt date: 2026-12-24` for chat prompts and `none` for raw `/v1/completions`,
median of 3 chat runs / 5 raw runs). On `sm_121`, `Int8Gemm` is already off by default and `TQT4` / `TQT3` do not use
`NVF4`, so `pt > 128` hits `cublasGemmEx` in both arms; `pt=31` exercises `tqt_gemm_h_k` vs `cublasGemmEx`. RTX 30 / 40 /
50 (`sm_80/86/89/120`, where `--exact off` enables `Int8Gemm`) was not measured here.

| Model | Workload (pt / ct) | Mode | Prefill (tok/s) | Decode (tok/s) | Output match |
|---|---|---|---:|---:|---|
| `TQT4` | chat 177 / 128 | `--exact on` / `off` | `316.1 / 316.9` | `15.90 / 15.85` | identical |
| `TQT4` | chat 305 / 128 | `--exact on` / `off` | `497.8 / 489.7` | `15.90 / 15.82` | identical |
| `TQT4` | chat 3,379 / 128 | `--exact on` / `off` | `1,067.1 / 1,067.5` | `15.67 / 15.64` | identical |
| `TQT4` | raw 31 / 32 | `--exact on` / `off` | `493.0 / 493.4` | `15.88 / 15.89` | identical |
| `TQT3` | chat 177 / 128 | `--exact on` / `off` | `301.8 / 326.4` | `15.72 / 15.72` | identical |
| `TQT3` | chat 305 / 128 | `--exact on` / `off` | `474.7 / 498.0` | `15.71 / 15.69` | identical |
| `TQT3` | chat 3,379 / 128 | `--exact on` / `off` | `1,088.7 / 1,071.3` | `15.52 / 15.53` | identical |
