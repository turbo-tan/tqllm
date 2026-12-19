FROM nvidia/cuda:13.0.1-devel-ubuntu24.04 AS build
# empty: x86-64 -> RTX 30 / 40 / 50 series (86;89;120), arm64 -> GB10 / DGX Spark (121); the engine picks kernels per GPU
ARG CUDA_ARCHITECTURES=
ARG TARGETARCH
ARG BUILD_JOBS=4
# libnccl-dev at the image's own libnccl2 version (the image holds it): multi-GPU (--split layer)
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ ccache \
      libwebp-dev \
      "libnccl-dev=$(dpkg-query -W -f='${Version}' libnccl2)" && rm -rf /var/lib/apt/lists/*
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
    if [ -z "$arch" ]; then case "${TARGETARCH:-$(dpkg --print-architecture)}" in arm64) arch=121 ;; *) arch="86;89;120" ;; esac; fi; \
    echo "CUDA architectures: $arch"; \
    export CCACHE_DIR=/root/.cache/ccache CCACHE_MAXSIZE=3G CCACHE_COMPILERCHECK=content; ccache -z; \
    cmake -S . -B /tmp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" -DBUILD_TESTING=OFF \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache && \
    cmake --build /tmp/build --target tqserve tqtokenize tqfn-pack -j "${BUILD_JOBS}" && ccache -s && \
    mkdir -p /out && cp /tmp/build/tqserve /tmp/build/tqtokenize /tmp/build/tqfn-pack /out/ && rm -rf /tmp/build && \
    { C=$(cat src/COMMIT); case "$C" in *Format*|"") ;; *) \
        LD_LIBRARY_PATH=/usr/local/cuda/compat /out/tqserve --version 2>&1 | tee /tmp/version; \
        grep -q "^tqserve $C" /tmp/version || { echo "tqserve --version does not report commit $C"; exit 1; } ;; esac; }

FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04
# libwebp7: the runtime half of WebP input; the build stage links against libwebp-dev
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates curl libwebp7 \
      && rm -rf /var/lib/apt/lists/*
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
RUN chmod +x /usr/local/bin/tqllm-entrypoint
EXPOSE 8086
ENTRYPOINT ["tqllm-entrypoint"]
