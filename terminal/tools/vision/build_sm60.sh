#!/usr/bin/env bash
# Build strata-vision (the picture reader) for the Tesla P100 (sm_60) with CUDA 12.8, and check that the result is what a
# Pascal card can run: only sm_60 code and no Tensor Core / integer-dot / BF16 instructions. No GPU is needed to build or check.
#   terminal/tools/vision/build_sm60.sh [BUILD_DIR]        (default: build-vision-sm60 next to this script's repo root)
# The default architecture of tools/vision is "native", which on a host without the P100 picks the wrong card (or none).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
build="${1:-$root/build-vision-sm60}"
cuda="${CUDA_ROOT:-/opt/cuda-12.8}"
host_cxx="${CUDA_HOST_CXX:-/usr/bin/g++-14}"   # nvcc 12.8 rejects GCC 15+
host_cc="${CUDA_HOST_CC:-/usr/bin/gcc-14}"
jobs="${JOBS:-6}"                              # the build host swaps above -j6
for t in "$cuda/bin/nvcc" "$host_cxx" "$host_cc"; do
    [[ -x "$t" ]] || { echo "build_sm60: missing $t" >&2; exit 3; }
done
cmake -S "$here" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER="$host_cxx" -DCMAKE_CXX_COMPILER="$host_cxx" -DCMAKE_C_COMPILER="$host_cc" -DSTRATA_PORTABLE=ON
cmake --build "$build" --target strata-vision -j"$jobs"
exe="$build/bin/strata-vision"
elfs="$("$cuda/bin/cuobjdump" --list-elf "$exe")"
echo "$elfs"
if grep -q . <<<"$elfs" && grep -vq "sm_60" <<<"$(grep -o 'sm_[0-9a-z]*' <<<"$elfs" | sort -u)"; then
    echo "build_sm60: the binary carries code for an architecture other than sm_60" >&2; exit 1
fi
grep -q "sm_60" <<<"$elfs" || { echo "build_sm60: no sm_60 image in $exe" >&2; exit 1; }
bad="$("$cuda/bin/cuobjdump" -sass "$exe" | grep -cE '\b(HMMA|IMMA|BMMA|DMMA|IDP|IDP4A)\b|HFMA2\.BF16' || true)"
if [[ "$bad" != "0" ]]; then echo "build_sm60: $bad Tensor Core / dot-product / BF16 instructions in the sm_60 code" >&2; exit 1; fi
echo "build_sm60: OK ($exe: sm_60 only, no Tensor Core/IDP/BF16 instructions). Runtime needs libcuda.so.1 (driver) and CUDA 12.x libcublas/libcudart."
