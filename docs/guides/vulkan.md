# Old AMD cards (Vulkan): RX 580 and friends

Experimental. tqLLM's Vulkan backend (`src/backends/vulkan/`) runs on any Vulkan 1.2 GPU with 8 / 16-bit storage
buffers. It is written for cards that ROCm and CUDA no longer serve, first the AMD RX 580 (Polaris, gfx803) on the Mesa
RADV driver: no FP16 math and no int8 dot product are needed. Mixture-of-experts models keep their routed experts in
system RAM and run them on the CPU (AVX2), with the most used experts copied into the VRAM left over.

## Build (Linux)

```sh
sudo apt install libvulkan-dev glslang-tools cmake g++ ninja-build   # Ubuntu 22.04: glslc is not packaged, glslangValidator is
cmake -S . -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DTQLLM_CUDA=OFF -DTQLLM_VULKAN=ON
cmake --build build-vk
./build-vk/tqserve --model Qwen3.5-9B-Q4_K_M.gguf --context 8192 --port 8086     # OpenAI-compatible API
./build-vk/tqvk-run --model Qwen3.5-9B-Q4_K_M.gguf --prompt "Hello"              # one prompt, greedy, token rates
```

Your user needs the `render` and `video` groups (`sudo usermod -aG render,video $USER`, then log in again).
`TQLLM_VK_DEVICE=N` picks another Vulkan device (vulkaninfo order).

## What runs

| Model (GGUF) | Status |
|---|---|
| Qwen3.5 dense (`qwen35`), Q4_K / Q5_K / Q6_K / Q8_0 / F32 tensors | yes: decode, batched prompt processing, greedy and sampled replies |
| Qwen3.6 MoE (`qwen35moe`), experts Q2_K .. Q6_K | yes: dense part + shared expert on the card, routed experts on 6 CPU threads + hot experts in free VRAM; prompts in 512-token chunks (dense part batched on the card, every expert's rows read once per chunk on the CPU) |
| Inkling-2-Mini (`inkling2_loop`), NVFP4 and Q8_0 experts | One slot, greedy, with prompt lookup; `tqserve` and `tqvk-run`. Validated on the UD-Q4_K_XL GGUF (RX 580 8 GB + 64 GB RAM). |
| MiniMax, GLM, Flash-Next, IQ / TQ formats, MTP / DFlash drafting, several slots, images | Unsupported on Vulkan. |

## Measured (RX 580 8 GB, Ryzen 5 3600, DDR4-3200, PCIe 3.0 x8, 2026-11-28)

| Model | tqLLM Vulkan | llama.cpp b12816 Vulkan, same box |
|---|---|---|
| Qwen3.5-9B Q4_K_M decode | 27.7 tok/s (26.6 at 3.6K context) | 27.2 |
| Qwen3.5-9B Q4_K_M prompt (489 tokens) | 215 tok/s (195 at 3.6K) | 203 (pp512), 197 (pp4096) |
| Qwen3.6-35B-A3B UD-Q4_K_XL decode | 27.9 tok/s (63 hot experts per layer on the card, 75 % of selections) | 22.8 (`-ncmoe 30`) |
| Qwen3.6-35B-A3B UD-Q4_K_XL prompt (489 tokens) | 146 tok/s (189 at 3.6K; resident experts on the card, the rest on the CPU) | 121 (pp512, `-ncmoe 30`) |

Greedy replies were checked token for token against llama.cpp's on the same card.

**The first run after a reboot or another big model is slow**: the 35B's 20 GB of experts are read from disk into the
page cache on first use (46-138 ms a token instead of 23 until they are cached). Keep 24 GB of RAM free for the model,
and expect the speed above from the second prompt on. The hot experts on the card are chosen from what the model has
used so far (re-planned after 16, 64, 256 tokens and every 512), so the first replies are slower too. A prompt shorter than
128 tokens does not wait for that upload: its first token comes in about 0.5-0.7 s, and the new residents are copied in
during the next ~40 decode steps (one layer a step), which run at ~21 tok/s instead of 26-28 meanwhile.


## Inkling-2-Mini on Polaris

Build as above. The dense layers run on the card; the experts are split between VRAM (the most routed ones, ranked from
the prompt) and AVX2 kernels on the CPU. A resident expert and a CPU expert give the same bits (the expert activation
takes the same IEEE steps on both, `tests/vulkan_ops.cpp`), so a reply does not depend on which experts earlier
requests left on the card. Greedy decoding verifies prompt-lookup guesses four tokens at a time: when the last 4-8
tokens occurred before, the 3 tokens that followed are checked in one batch and the matching prefix kept, with the same
text as one-token decoding.

```sh
./build-vk/tqserve --model Inkling-2-Mini-UD-Q4_K_XL.gguf --port 8080 --context 4096
./build-vk/tqvk-run --model Inkling-2-Mini-UD-Q4_K_XL.gguf --prompt "What is the capital of France? Answer in one sentence." --lookup --max-tokens 64
```

RX 580 8 GB, Ryzen 5 3600, 64 GB DDR4, five 44-49-token prompts, 64 greedy tokens each: decode 18.5 tok/s (llama.cpp
b12816 on the same box and GGUF, its fastest placement with the same text: 11.6). Prompt lookup helps repetitive output
(an SVG drawing, 300 tokens: 17.7 -> 26.7 tok/s) and changes little on prose or code (-4 % to +6 %). `tqvk-run --verify-four FILE` checks fixed-token verification and partial
rollback; `TQLLM_DEBUG=profile` prints the decode stage split, `TQLLM_DEBUG=situ_check` compares the card's expert
activations with the CPU's on a real run.
