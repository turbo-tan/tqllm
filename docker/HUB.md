# tqLLM

**Run big open models fast on your own NVIDIA GPU.** An OpenAI-compatible server with a chat page and a live monitor,
for RTX 20 (Qwen4) / 30 / 40 / 50 (x86-64) and DGX Spark / GB10 (arm64). One tag covers both; `docker pull` picks the platform.

Source and docs: [github.com/turbo-tan/tqllm](https://github.com/turbo-tan/tqllm) (Apache-2.0) | [tqllm.com](https://tqllm.com)

## Run

Needs Linux, an NVIDIA driver (580 or newer) and the NVIDIA Container Toolkit. Put a supported GGUF in a folder, then:

```sh
docker run --rm --gpus all -p 127.0.0.1:8086:8086 -v /path/to/models:/models:ro \
  -e MODEL_FILE=/models/model.gguf ytan2000/tqllm:latest
```

Open <http://localhost:8086/> to chat (`/monitor` for the monitor), or point your app at `http://localhost:8086/v1`:

```sh
curl http://localhost:8086/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain a hash map."}],"max_tokens":128}'
```

Settings: `CONTEXT` (16384), `PARALLEL` (1), `MAX_TOKENS` (1024), `REASONING` (off). Other
[server options](https://github.com/turbo-tan/tqllm/blob/main/docs/reference/options.md) go after the image name.

## Models

Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next, Inkling-2-Mini and more:
[which files, which cards, how much memory](https://github.com/turbo-tan/tqllm#readme).

## Tags

`latest` is the newest release; `X.Y.Z` (or `X.Y.Z-cu13`) pins one. The same images are at `ghcr.io/turbo-tan/tqllm`.
