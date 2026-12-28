#!/usr/bin/env bash
# Rebuilds the cubins of tests/test_kernel_diff.py: VARIANT.sm_ARCH.bin, one per variant of sample.cu and architecture.
# Usage: make_samples.sh NVCC [FOLDER]   (the stored files come from CUDA 13.0, which no longer builds sm_70)
set -euo pipefail
nvcc=$1
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-$here}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
build() { # variant, options
    local name=$1; shift
    mkdir -p "$work/$name"
    cp "$here/sample.cu" "$work/$name/sample.cu"
    if [ "$name" = comment ]; then sed -i '3i // a comment that moves every line' "$work/$name/sample.cu"; fi
    for arch in $archs; do
        mkdir -p "$work/$name/$arch"
        (cd "$work/$name/$arch" && "$nvcc" -O3 -std=c++17 "$@" -gencode "arch=compute_$arch,code=sm_$arch" -c ../sample.cu -o sample.cu.o
         "$(dirname "$nvcc")/cuobjdump" -all -xelf all sample.cu.o > /dev/null
         mv ./*.cubin "$out/$name.sm_$arch.bin")
    done
}
archs="86 120"
build base
build rebuilt
build comment
build order -DORDER
build added -DADDED
build align -DPART_ALIGN=128
build size -DSTATE_SIZE=4
build managed -DMANAGED
archs="86"
build table -DTABLE
build renamed -DRENAMED
build twins -DTWINS
ls -l "$out"
