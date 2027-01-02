# Installation and quick start

[Documentation](../README.md) / [Project home](../../README.md)

## pip on Linux (Ubuntu 22.04 / 24.04)

One NVIDIA GPU (RTX 30 / 40 / 50 or GB10) with driver 580 or newer. The wheel is prebuilt (no compiler, no CUDA
toolkit): tqserve comes inside it and NVIDIA's CUDA 13 runtime libraries come as pip packages (about 1 GB).

Check the card before the download: `nvidia-smi --query-gpu=name,compute_cap --format=csv`. GPU code by compute
capability: the x86-64 wheel has 8.6 (RTX 30; RTX 40, 8.9, uses the same code) and 12.0 (RTX 50), the x86-64 image has 7.5
(RTX 20), 8.6, 8.9 and 12.0, the arm64 wheel and image have 12.1 (GB10). RTX 20 runs Qwen4: a contributor tested it
on two RTX 2080 Ti (source build), the release check has not been run on RTX 20; FITQ files need 8.0 or newer. GTX 16 and
T4 (7.5) are not tested. Tesla V100 (7.0) needs a [native build](#native-build); A100 (8.0) is in
none of them and not tested.

```sh
sudo apt install python3-venv                # Ubuntu 22.04 / 24.04
nvidia-smi                                   # driver 580+? Else: sudo ubuntu-drivers install (or nvidia-driver-580), reboot
python3 -m venv ~/tqllm && . ~/tqllm/bin/activate
pip install tqllm
tqllm doctor                                 # driver, libcuda, tqserve, CUDA libraries, disk
tqllm serve                                  # downloads the model on the first run, then serves http://127.0.0.1:8086/v1
```

- `tqserve` is on the venv's PATH too (`tqserve --help`, `tqserve --model FILE.gguf ...`).
- Ubuntu 20.04 and other distributions with glibc older than 2.34 are not supported by the wheel (manylinux_2_34): use
  the Docker image below.
- In a container, start it with `--gpus all` (NVIDIA Container Toolkit); without it `tqllm doctor` reports that
  `libcuda.so.1` does not load.
- Two GPUs (`--split layer`) need NCCL, which only the Docker image has.

## Get the image

The prebuilt image is public on the GitHub container registry and on Docker Hub. One multi-platform tag covers x86-64
(RTX 20 / 30 / 40 / 50) and arm64 (GB10 / DGX Spark); `docker pull` picks the right one.

```sh
docker pull ghcr.io/turbo-tan/tqllm:latest
# or
docker pull ytan2000/tqllm:latest
```

`latest` always points to the newest release; pin a version with its tag (for example `1.5.0`, see the
[changelog](../../CHANGELOG.md)).

## Docker quick start

Requires Linux, an NVIDIA GPU, Docker Compose, and NVIDIA Container Toolkit.
One image tag covers x86-64 PCs with RTX 20 (Qwen4 only), 30, 40 or 50 series GPUs (CUDA architectures 75, 86, 89, 120) and arm64
GB10 / DGX Spark systems (121); `docker pull` picks the right platform and the engine picks its kernels for your GPU at
start. The image does not cover Apple Silicon: on a Mac, install with `brew install turbo-tan/tap/tqllm` ([Mac guide](mac.md)). On Windows, run the image
through WSL 2, or build `tqserve.exe` natively ([Windows guide](windows.md)).

Place a supported model at `models/model.gguf` (the tokenizer is read from the GGUF). Which models and files load, and
which were checked on the current release, is listed in [Supported models](../SUPPORTED.md).

Then run:

```sh
docker compose up            # uses the prebuilt image
docker compose up --build    # or build the image from this source
```

To use an existing models directory and different filenames:

```sh
MODEL_DIR=/path/to/models MODEL_NAME=your-model.gguf docker compose up --build
```

Models are mounted read-only. The API listens at `http://localhost:8086`.
Context defaults to 16384; increase CONTEXT only when the model fits your GPU.

```sh
curl http://localhost:8086/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain a hash map."}],"temperature":0,"max_tokens":128}'
```

## When the GPU context is lost

A request that fails because the GPU ran out of memory fails on its own (HTTP 500, `generation failed: ...`); the next
request runs normally. A request that faults the GPU itself (the log shows an Xid, the reply says "illegal memory
access") leaves the CUDA context unusable: no later request could succeed. tqserve then answers that request (and any
other request in flight) with HTTP 500, logs

```
tqserve: the CUDA context is lost (an illegal memory access was encountered); exiting with status 70 so it can be restarted
```

and exits with status 70 two seconds later. Run it under something that restarts it: `compose.yaml` sets
`restart: on-failure`; with systemd use `Restart=on-failure`.

## Native build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tqserve -j4
./build/tqserve --model models/model.gguf --port 8086
```

`native` builds for the cards in this machine. Tesla V100 needs CUDA 12.9 or older, because CUDA 13 no longer compiles for it:
`-DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc`.

Needs CMake 3.25 or newer (CUDA C++20; `python3 -m pip install cmake` gets one on older distributions) and a recent
CUDA toolkit; CUDA 12.9 and 13.0 were tested on RTX 3090.
Model downloads are not included. Model weights and bundled third-party source
retain their own licenses. tqLLM itself is licensed under Apache-2.0 (see LICENSE and NOTICE).


## Tokenizer conversion

GGUF models need no tokenizer file: tqserve reads it from the GGUF metadata. Only safetensors checkpoints, or a
deliberate override (`--tokenizer FILE`), need a tokenizer.tqtok. Build it from tokenizer.json and
tokenizer_config.json of the SAME original model family/version. Conversion needs Python 3, not PyTorch:

```sh
python3 tools/tqconvert.py --source /path/to/hf-tokenizer --out-dir models --tokenizer-only
```
