FROM nvidia/cuda:13.0.1-devel-ubuntu24.04 AS build
# empty: x86-64 -> RTX 20 / 30 / 40 / 50 series (75-real;86;89;120), arm64 -> GB10 / DGX Spark (121); the engine picks kernels per GPU
# 75-real: machine code only. With plain 75 the driver would translate it for an A100 (8.0) and run kernels made for RTX 20.
ARG CUDA_ARCHITECTURES=
ARG TARGETARCH
ARG BUILD_JOBS=4
# libnccl-dev at the image's own libnccl2 version (the image holds it): multi-GPU (--split layer)
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ ccache \
      libwebp-dev \
      "libnccl-dev=$(dpkg-query -W -f='${Version}' libnccl2)" && rm -rf /var/lib/apt/lists/*
# Stage only the shared libraries tqserve, tqtokenize and tqfn-pack need (direct + transitive DT_NEEDED),
# keeping relative SONAME symlinks under /usr/lib/<multiarch> for both x86_64-linux-gnu and aarch64-linux-gnu.
# Placed before COPY src / CMake so local source rebuilds do not re-copy ~1.2 GB of .so files.
# libcuda.so.1 and libnvidia-ml.so.1 come from the host driver via nvidia-container-toolkit; libwebp7 and
# standard system libraries come from Ubuntu.
RUN set -eu; \
    case "$(dpkg --print-architecture)" in \
      amd64) multiarch=x86_64-linux-gnu ;; \
      arm64) multiarch=aarch64-linux-gnu ;; \
      *) echo "unsupported architecture: $(dpkg --print-architecture)" >&2; exit 1 ;; \
    esac; \
    dest="/out/lib/${multiarch}"; \
    mkdir -p "$dest" /out/licenses; \
    copy_so() { \
      src="$1"; \
      [ -e "$src" ] || { echo "missing required library: $src" >&2; exit 1; }; \
      real="$(readlink -f "$src")"; \
      [ -f "$real" ] || { echo "library target is not a regular file: $src -> $real" >&2; exit 1; }; \
      cp -a "$real" "$dest/$(basename "$real")"; \
      if [ "$(basename "$src")" != "$(basename "$real")" ]; then \
        ln -sfn "$(basename "$real")" "$dest/$(basename "$src")"; \
      fi; \
    }; \
    for lib in \
      /usr/local/cuda/lib64/libcudart.so.13 \
      /usr/local/cuda/lib64/libcublas.so.13 \
      /usr/local/cuda/lib64/libcublasLt.so.13 \
      /usr/local/cuda/lib64/libcusolver.so.12 \
      /usr/local/cuda/lib64/libcusparse.so.12 \
      /usr/local/cuda/lib64/libnvJitLink.so.13 \
      "/usr/lib/${multiarch}/libnccl.so.2"; do \
      copy_so "$lib"; \
    done; \
    if [ -f /usr/local/cuda/EULA.txt ]; then \
      cp -aL /usr/local/cuda/EULA.txt /out/licenses/EULA.txt; \
    elif [ -f /usr/share/doc/cuda-cudart-13-0/copyright ]; then \
      cp -aL /usr/share/doc/cuda-cudart-13-0/copyright /out/licenses/EULA.txt; \
    else \
      echo "missing CUDA EULA (/usr/local/cuda/EULA.txt and /usr/share/doc/cuda-cudart-13-0/copyright)" >&2; exit 1; \
    fi; \
    for lic in /usr/local/cuda/DOCS /usr/local/cuda/README /NGC-DL-CONTAINER-LICENSE; do \
      if [ -f "$lic" ]; then cp -aL "$lic" /out/licenses/; fi; \
    done; \
    if [ -f /usr/share/doc/libnccl2/copyright ]; then \
      cp -aL /usr/share/doc/libnccl2/copyright /out/licenses/NCCL-copyright; \
    else \
      echo "missing libnccl2 copyright notice" >&2; exit 1; \
    fi
WORKDIR /src
COPY CMakeLists.txt ./
COPY src ./src
COPY include ./include
COPY cmake ./cmake
COPY tools ./tools
COPY tests ./tests
COPY third_party ./third_party
# ccache: build.yml persists /root/.cache/ccache across CI runs (buildkit-cache-dance), so a release recompiles only the
# translation units that changed; a plain `docker build` starts with an empty cache and builds as before. The build dir
# stays out of the layer (only the three binaries are kept). A stamped tree (CI) checks `tqserve --version` names the commit.
RUN --mount=type=cache,target=/root/.cache/ccache \
    arch="${CUDA_ARCHITECTURES}"; \
    if [ -z "$arch" ]; then case "${TARGETARCH:-$(dpkg --print-architecture)}" in arm64) arch=121 ;; *) arch="75-real;86;89;120" ;; esac; fi; \
    echo "CUDA architectures: $arch"; \
    export CCACHE_DIR=/root/.cache/ccache CCACHE_MAXSIZE=3G CCACHE_COMPILERCHECK=content; ccache -z; \
    cmake -S . -B /tmp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" -DBUILD_TESTING=OFF \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache && \
    cmake --build /tmp/build --target tqserve tqtokenize tqfn-pack -j "${BUILD_JOBS}" && ccache -s && \
    mkdir -p /out && cp /tmp/build/tqserve /tmp/build/tqtokenize /tmp/build/tqfn-pack /out/ && rm -rf /tmp/build && \
    { C=$(cat src/COMMIT); case "$C" in *Format*|"") ;; *) \
        LD_LIBRARY_PATH=/usr/local/cuda/compat /out/tqserve --version 2>&1 | tee /tmp/version; \
        grep -q "^tqserve $C" /tmp/version || { echo "tqserve --version does not report commit $C"; exit 1; } ;; esac; }

FROM ubuntu:24.04
# Required by nvidia-container-toolkit and host driver mounts to expose libcuda.so.1 and libnvidia-ml.so.1.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_REQUIRE_CUDA="cuda>=13.0" \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
# libwebp7: the runtime half of WebP input; the build stage links against libwebp-dev
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates curl libwebp7 \
      && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/lib/ /usr/lib/
COPY --from=build /out/licenses/ /usr/local/share/tqllm/licenses/nvidia/
COPY --from=build /out/tqserve /usr/local/bin/tqserve
COPY --from=build /out/tqtokenize /usr/local/bin/tqtokenize
COPY --from=build /out/tqfn-pack /usr/local/bin/tqfn-pack
COPY docker/entrypoint.sh /usr/local/bin/tqllm-entrypoint
# Ship the licence and notices with the distributed image (Apache-2.0 requires the licence
# text and third-party notices travel with the binaries). These come from the build context
# directly, not the build stage, because the build stage never copied them in.
COPY LICENSE NOTICE /usr/local/share/tqllm/
COPY licenses/ /usr/local/share/tqllm/licenses/
COPY third_party/jinja/LICENSE /usr/local/share/tqllm/third_party/jinja/LICENSE
COPY third_party/jinja/NOTICE /usr/local/share/tqllm/third_party/jinja/NOTICE
RUN set -eu; \
    ldconfig; \
    chmod +x /usr/local/bin/tqllm-entrypoint; \
    for bin in /usr/local/bin/tqserve /usr/local/bin/tqtokenize /usr/local/bin/tqfn-pack; do \
      out="$(ldd "$bin")"; \
      if printf '%s\n' "$out" | grep '=> not found' | grep -vqE '^[[:space:]]*libcuda\.so\.1 => not found$'; then \
        printf '%s\n' "$out" >&2; exit 1; \
      fi; \
    done
EXPOSE 8086
ENTRYPOINT ["tqllm-entrypoint"]
