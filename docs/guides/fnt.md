# Making an FNT file (Qwen3.8-Flash-Next, Qwen4-35B-A3B)

[Documentation](../README.md) / [Project home](../../README.md)

FNT stores Qwen3.8-Flash-Next's routed experts as trellis codes at 2 to 3.5 bits per weight
([format](../reference/formats.md#fnt-trellis-coded-moe-experts-at-2-to-4-bits-per-weight)). This page makes a file
from the original Hugging Face weights: every routed-expert tensor of the ISTA-DASLab GSQ-RCO IQ3_XXS file is encoded
again in FNT, every other tensor (attention, GDN, shared experts, router, embeddings, the n-gram table) is that file's.
The tool is `tools/convert/qwen4exp/fnt_quant.py`. Qwen4-35B-A3B (the same engine) has [its own section](#qwen4-35b-a3b)
below.

## Result (RTX 3090, 59 GiB RAM)

| | ISTA IQ3_XXS | FNT |
|---|---:|---:|
| shard 1 (experts + dense) | 47.04 GB | 41.52 GB |
| routed experts, bits per weight | 2.84 | 2.48 |
| KLD vs the Q8_0-expert reference, mean / median / 99 % | 0.1981 / 0.0155 / 2.82 | 0.1451 / 0.0093 / 2.16 |
| same top token as the reference | 88.98 % | 90.60 % |
| PPL (reference 1.9934) | 2.1578 | 2.0947 |

KLD: WikiText-2 test, 8 x 2048 tokens; the reference is llama.cpp (b12624) on a copy of the ISTA file whose routed
experts are Q8_0 of the BF16 weights (so the number measures the expert quantisation alone; llama.cpp on the ISTA file
gives 0.1960 against it, tqLLM 0.1981); `tqkld --model <manifest> --llama-base <base> --chunks 8`.

Per tensor, FNT's rate is the smallest whose output error on held-out calibration inputs is at most the ISTA tensor's
(median ratio <= 0.85 and no expert above 1.3 over 16 experts): gate / up IQ2_XXS, IQ2_XS and IQ2_S -> FNT4 (2 bits),
IQ3_XXS and IQ3_S -> FNT6 (3 bits); down GSQ Q2_0 -> FNT4, IQ4_NL -> FNT7 (3.5 bits). Measured ratios (FNT / ISTA,
median): IQ2_XS 0.32-0.39, IQ2_XXS 0.31-0.35, IQ2_S 0.82, IQ3_XXS 0.45, IQ3_S 0.45-0.50, Q2_0 0.49-0.52, IQ4_NL 0.69.

## FNT v2: the same size, rates moved to where they count

A second file keeps the v1 encoding and moves bits between tensors: the down projections of the seven deep layers that
v1 left at FNT4 (24, 25, 33, 36, 40, 41, 45) go to FNT7X, paid for by the gate / up projections of the five shallow
FNT6 layers (8, 18, 20, 22, 23), which go to FNT4X (FNT-kX: the 5-block-mixed basis, encoded with `--rot-gu g5`,
`--rot-dn x5 --ab 32,32` on a capture from the v1 FNT file). The shard grows by 0.05 GB (41.57 GB).

| | FNT v1 | FNT v2 |
|---|---:|---:|
| KLD vs the Q8_0-expert reference, mean / 99 % | 0.1451 / 2.16 | 0.1361 / 2.03 |
| paired per token (same 8 x 2048 tokens) | | -0.0090 +- 0.0026, lower in 7 of 8 chunks |
| same top token | 90.60 % | 91.18 % |
| PPL (reference 1.9934) | 2.0947 | 2.0912 |

How the moves were chosen (each row: a file assembled from the two encodings, tqkld against the same reference):
raising every v1 FNT4 down projection to FNT6X / FNT7X costs 4.0 GB and gives KLD 0.1114 (PPL 2.0671); the deep half
of that (+1.4 GB) alone gives 0.1310, the shallow half (+2.6 GB) 0.1306; lowering the deep FNT6 gate / up to FNT4 costs
+0.025 KLD for 2.9 GB, the five shallow FNT6 gate / up +0.004 for 1.0 GB. Lowering every FNT6 gate / up to fund FNT6 /
FNT7 down everywhere (the same size) gives 0.1402 but PPL 2.1355: deep gate / up error is expensive. Encoder changes
measured on held-out captured inputs (whole-expert output error, 8 layers x 16 experts): A32B32 warm-up -1.7 %, the
5-block mix on down -3.4 %, on gate / up -0.4 %; a full-row rotation, unit sorting and a GPTAQ-style down target did not
help (+-0.5 %, +2.5 %).

```sh
python3 $Q assemble --template $ISTA --enc /data/enc --override /data/enc2:gu=8,18,20,22,23:dn=24,25,33,36,40,41,45 \
  --out Qwen3.8-Flash-Next-FNT2-00001-of-00002.gguf
```
`/data/enc2` holds those layers encoded with `--rates` (gate / up KB 4, down KB 7) and the X bases.

## Requirements

An NVIDIA GPU with 24 GB, 64 GB of RAM, `nvcc` on `PATH`, Python 3.10+ with `numpy` and PyTorch (CUDA), a tqLLM build
with CUDA, the BF16 weights (`hf download Qwen/Qwen3.8-Flash-Next`, 360 GB), the ISTA IQ3_XXS shards and the tqLLM
runtime files (`YTan2000/Qwen3.8-Flash-Next-tqLLM`: tokenizer, MTP layer, draft vocabulary), ~45 GB of disk per 12
layers of calibration capture and ~40 GB for the encoder output. Time on an RTX 3090: 4 captures of 25 min, ~5 min of
encoding per layer (4 h for 48 layers).

## 1. Calibration capture

Any representative text works; the file above used 642K tokens in 194 prompts of ~3.3K tokens (English and
multilingual Wikipedia, FineWeb-Edu, source code, GSM8K / MATH solutions, UltraChat dialogues and OpenThoughts
reasoning traces in the chat template). Run the IQ3_XXS file in tqserve with the capture switch and send every prompt
through `/v1/completions` with `max_tokens: 1`:

```sh
TQLLM_DEBUG=moe_dump:0-11:/data/dump/g0 ./build/tqserve --model flashnext-iq3xxs.tqfn --tokenizer flashnext-tokenizer.gguf \
  --context 16384 --max-tokens 1 --np 1 --port 8086
```

The server appends, per layer of the range, the FP16 expert inputs (`L<layer>.x16`) and the routing (`L<layer>.rt`).
Record the file sizes before the first prompt in `start.json` (`{"L0.x16": bytes, "L0.rt": bytes, ...}`) so the load-time
rows are skipped. One capture holds 12 layers (~38 GB); repeat for 12-23, 24-35, 36-47.

## 2. Encode (per layer, resumable)

```sh
Q=tools/convert/qwen4exp/fnt_quant.py
ISTA=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
python3 $Q alloc --template $ISTA          # the per-layer rates (2.476 bits per weight in all)
for l in $(seq 0 11); do python3 $Q encode --layer $l --bf16 Qwen3.8-Flash-Next --dump /data/dump/g0 --out /data/enc --template $ISTA; done
```

Per chunk of 8 experts the encoder builds each expert's Hessian from its routed inputs (shrunk toward its response to
4096 random tokens of the layer: rare experts), runs BlockLDLQ with a tail-biting Viterbi search per 128 weights, refits
the 640-group scales in closed form, and encodes the down projection on the inputs of the already-quantised gate / up.
It prints each chunk's relative output error. `--holdout` leaves out every 4th 2048-row chunk of the capture (for the
allocation checks above).

## 3. Assemble, verify, serve

```sh
python3 $Q assemble --template $ISTA --enc /data/enc --out Qwen3.8-Flash-Next-FNT-00001-of-00002.gguf
python3 $Q verify --file Qwen3.8-Flash-Next-FNT-00001-of-00002.gguf --enc /data/enc --bf16 Qwen3.8-Flash-Next
```

`verify` decodes every FNT tensor with the tool's own decoder, checks it byte for byte against the encoder output and
prints the relative weight error against BF16 (`144 matrices checked, 0 differ`). The manifest lists the FNT shard
instead of the ISTA shard 1 and keeps everything else:

```
gguf=Qwen3.8-Flash-Next-FNT-00001-of-00002.gguf
gguf=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
mtp=mtp-blk48-iq4.gguf
draft_vocab=atx_65536.txt
slots=auto
chunk=8192
```

FNT layers serve their expert cache misses on the GPU (there is no fast CPU decoder for the trellis code), and the
hot / cold expert store (`hot_map`) re-quantises cold FNT experts through the CPU reference decoder (slow at start-up).

## Qwen4-35B-A3B

Qwen4-35B-A3B runs on the Flash-Next engine (arch `qwen4exp`) with 40 layers, 256 experts, top-8, hidden size 2048
and expert FFN 512. Neither 2048 nor 512 is a multiple of 640, so its experts use **FNT-k G4**: the same code with one
FP16 scale per 512 weights, k = 4..8 (GGUF types 334-337 for k = 4..7 as in tqLLM 2.0.0, 342 for k = 8; proposed ids;
[format](../reference/formats.md#fnt-trellis-coded-moe-experts-at-2-to-4-bits-per-weight)). The tool picks the group per
matrix (`--group auto`: 640 where it divides the row, so Flash-Next files are unchanged) and reads the model sizes from
the BF16 `config.json` and tensors.

The template is the ggml-org Q4_K_M GGUF with llama.cpp's four fused tensor pairs split into the tensors tqLLM loads
(`hc_attn_down_inject` / `hc_ffn_down_inject` -> down + inject, `attn_qkv_gate` -> `attn_qkv` + `attn_gate`,
`ssm_beta_alpha` -> `ssm_beta` + `ssm_alpha`; byte slices, no requantisation). A separate change teaches tqLLM to split
them at load; until then the split is done offline. Every tensor other than the routed experts is the template's, byte
for byte. Its experts: gate / up Q4_K in every layer, down Q6_K in 20 layers and Q4_K in the other 20 (4.84 bits per
weight, 19.50 GB). Rates come from a named plan (`--plan`, template type -> FNT k; down 0 keeps the template tensor):

| plan | gate / up | down | bits per weight | experts |
|---|---|---|---:|---:|
| A | FNT6 | FNT7 | 3.20 | 12.88 GB |
| A- | FNT6 | FNT6 (Q4_K layers) / FNT7 (Q6_K layers) | 3.12 | 12.54 GB |
| B7 | FNT7 | FNT7 | 3.53 | 14.22 GB |
| B | FNT8 | FNT8 | 4.03 | 16.23 GB |
| B+ | FNT8 | FNT8 (Q4_K layers) / Q6_K kept | 4.45 | 17.93 GB |
| B7+ | FNT7 | FNT8 (Q4_K layers) / Q6_K kept | 4.12 | 16.59 GB |

Before the full encodes, three layers (0, 20, 39) were encoded with `--ref-template`, which prints the template's
output error under the same Hessians (ratio FNT / template, median over 256 experts): FNT8 gate / up 0.17-0.46, FNT8
down 0.78 on a Q4_K layer but 9.4-9.6 on the Q6_K layers; plan A lost on almost every tensor (FNT6 gate / up up to 1.73,
FNT7 down 1.5 on Q4_K layers). Hence B+, which beats the template on every tensor it replaces.

### Result (RTX 3090)

tqLLM 9a813d9 with this format, `--context 131072`, MTP drafter + draft vocabulary, greedy, prompt cache on, all files
in the same session. KLD: against a reference that is the ggml-org Q4_K_M GGUF with only the routed experts replaced by
Q8_0 of the BF16 weights (so it measures the expert quantisation alone), llama.cpp base logits, WikiText-2 test 8 x 2048
tokens, `tqkld`. GSM8K: the first 50 test items, reasoning effort high. Decode: three short prompts, then one prompt of
~32K and ~121.6K tokens.

| | bits per weight | GGUF | mean KLD | 99 % KLD | same top-1 | PPL | GSM8K-50 | decode tok/s short / 32K / ~121.6K |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Q4_K_M (ggml-org) | 4.84 | 36.0 GB | 0.0475 | 0.570 | 92.08 % | 5.419 | 49/50 | 187.9 / 170.9 / 146.2 |
| FNT B (FNT8 G4 everywhere) | 4.03 | 32.7 GB | 0.0425 | 0.471 | 92.67 % | 5.400 | 48/50 | 216.3 / 197.4 / - |
| **FNT B+** (FNT8 G4, Q6_K down kept) | 4.45 | 34.4 GB | **0.0358** | **0.405** | **92.79 %** | 5.374 | 49/50 | 209.7 / 202.9 / 168.0 |
| FNT B7+ | 4.12 | 33.1 GB | 0.0470 | 0.572 | 92.06 % | 5.369 | 47/50 | 214.6 / 195.5 / - |

The reference PPL is 5.369 (`tqkld`'s base column). All experts stay resident in VRAM with every file; free VRAM after
the expert banks at 128K context: Q4_K_M 1.3 GB, B+ 2.8 GB, B 4.5 GB. With `--context 1048576` the longest prompt that
fits is ~585K tokens with B+ (a 574,026-token needle prompt passes) against ~560K with Q4_K_M. FNT decodes faster than
Q4_K here (fewer expert bytes per token); prefill is unchanged (~2,400 tok/s at 32K and 121.6K). GSM8K differences of
one or two items are within noise.

### Commands

Calibration capture, encoding and timing as for Flash-Next above (the same 194 prompts, 642K tokens): one capture of
layers 0-39 is ~107 GB and takes ~12 min on an RTX 3090; encoding takes ~2 min per layer (~80 min per plan); assemble +
verify ~10 min on the CPU.

```sh
Q=tools/convert/qwen4exp/fnt_quant.py
T=Qwen4-35B-A3B-Q4_K_M-split.gguf        # the Q4_K_M template with the fused tensors split
python3 $Q alloc --template $T --plan B+   # per-layer rates, bits per weight and bytes against the template
TQLLM_DEBUG=moe_dump:0-39:/data/dump ./build/tqserve --model qwen4-q4km.tqfn --tokenizer flashnext-tokenizer.gguf \
  --context 16384 --max-tokens 1 --np 1 --port 8086
for l in $(seq 0 39); do
  python3 $Q encode --layer $l --bf16 Qwen4-35B-A3B --dump /data/dump --out /data/enc --template $T --plan B+ --ab 32,32 \
    --ref-template $T
done
python3 $Q assemble --template $T --enc /data/enc --out Qwen4-35B-A3B-FNT-B+.gguf
python3 $Q verify --file Qwen4-35B-A3B-FNT-B+.gguf --enc /data/enc --bf16 Qwen4-35B-A3B --experts 0,97,255
```

`--ref-template` needs the `gguf` Python package (it dequantises the template's experts on the CPU) and only adds the
ratios to the log. The file above was assembled from the plan B encoding with `--keep-down
0,1,2,3,4,7,10,13,16,19,22,25,28,31,34,35,36,37,38,39` (the Q6_K layers), so one encoding gave both B and B+;
`--plan B+` encodes the same rates and skips the kept down projections. `verify` reports `300 matrices checked, 0 differ`.
Serve it with the Q4_K_M file's manifest, `gguf=` pointing at the FNT file:

```
gguf=Qwen4-35B-A3B-FNT-B+.gguf
mtp=mtp-Qwen4-35B-A3B-Q4_K_M-split.gguf
draft_vocab=atx_65536.txt
slots=auto
chunk=8192
```

The draft vocabulary and the tokenizer are the Flash-Next ones (`YTan2000/Qwen3.8-Flash-Next-tqLLM`): without the
draft vocabulary MTP acceptance drops to ~20 %. Qwen4's GGUF names its pre-tokenizer `qwen4`, which tqLLM does not
accept yet; the Flash-Next tokenizer file has the same tokens and merges, so pass it with `--tokenizer` (and Qwen4's chat
template, taken from its GGUF, with `--chat-template-file`).
