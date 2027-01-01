# Qwen4-35B-A3B MongrelKV (MHSP v2) Sample Fixture

This folder provides a small public prompt and verification script for checking the Qwen4-35B-A3B
`MHSP` v2 hydration path in `tqserve` against stock `Qwen/Qwen4-35B-A3B` weights.

## Why the `.mhsp` file is hosted externally

Even for a short 512-token prompt, a `Qwen/Qwen4-35B-A3B` hybrid state page carries fixed
per-sequence recurrent and indexer state across 40 trunk layers:

- 30 GDN recurrent states (`Int8Group32`, 30 x 32 x 128 x 128): ~15.94 MiB
- 30 GDN conv1d histories (`FP32`, 30 x 3 x 8192): ~2.81 MiB
- 10 QSA indexer 64-entry rings (`FP32`) + PLE conv state (`FP32`): ~0.62 MiB
- 10 QSA K/V caches (`Q8_0`, 512 tokens) + 128 pooled indexer blocks (`FP32`): ~5.94 MiB
- **Total MHSP v2 (`mhsp_v2_int8`) at 512 tokens:** ~25.3 MiB

Because this exceeds the repository's 5 MiB file-size cap (`tests/test_public_tree.py`), git
tracks the exact 512-token prompt (`qwen4_sample_prompt.txt`), its manifest and expected greedy
checks (`qwen4_sample.json`), and the download/verification helper (`check_qwen4_sample.py`).
The `.mhsp` binary is pinned by exact byte size, SHA-256, and `prefix_token_le32_sha256`.

## Files

- `qwen4_sample_prompt.txt`: 512-token synthetic specification ("Helios Archive Service") framed
  with Qwen4's native non-thinking chat template (`reasoning_effort=off`, `enable_thinking=false`)
  containing three unambiguous needles (`KESTREL-742`, `41927`, `0x9D4E2B17`).
- `qwen4_sample.json`: model geometry contract, prompt and page digests, and four greedy checks
  (three short checks plus one long-suffix check adding ~2,600 neutral maintenance-log tokens
  after the 512-token page so total context exceeds Qwen4's 2,048-token QSA sparse-attention
  threshold and exercises `normalized_` block selection from the hydrated page: 0/4 without the
  page, 4/4 with the full prompt, 4/4 with the hydrated MHSP v2 page).
- `check_qwen4_sample.py`: downloads/verifies the `.mhsp` binary and runs the live 3-way check
  against `tqserve`.

## Usage

1. Build `tqserve` with opt-in MongrelKV support:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native \
  -DTQLLM_MONGRELKV=ON
cmake --build build --target tqserve test-mongrelkv -j
```

2. Download and verify the SHA-256-pinned `.mhsp` page:

```sh
python3 tools/mongrelkv/check_qwen4_sample.py --page-dir /tmp/mk_pages --download
```

3. Start `tqserve` on stock `Qwen/Qwen4-35B-A3B` with BF16 KV cache and reasoning off:

```sh
./build/tqserve --model <Qwen4-35B-A3B.gguf> --context 8192 --kv bf16 --reasoning off \
  --enable-mongrel-kv-dir /tmp/mk_pages --port 8086
```

4. Run the 3-way verification (baseline without page vs cold full prompt vs hydrated MHSP v2):

```sh
python3 tools/mongrelkv/check_qwen4_sample.py --page-dir /tmp/mk_pages --url http://127.0.0.1:8086 --also-chat
```

5. Optional CPU parser/planner verification against the downloaded `.mhsp` binary:

```sh
TQLLM_QWEN4_SAMPLE_MHSP=/tmp/mk_pages/qwen4_35b_a3b_sample_v2_int8.mhsp ./build/test-mongrelkv
```
