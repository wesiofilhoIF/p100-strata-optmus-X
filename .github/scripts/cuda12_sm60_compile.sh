#!/usr/bin/env bash
# Compile the full CUDA 12.x / sm_60 / q4_lite engine (target `strata`), the strata-optmus CLI and the
# host-only tests. No GPU and no model are needed, which also means this proves ONLY that the code compiles and
# links for the Tesla P100 (sm_60 SASS is present in the binary). It says nothing about correctness or speed on a P100.
#
# Used by .github/workflows/optmus-ci.yml inside nvidia/cuda:12.8.1-devel-ubuntu24.04, and runnable on any host with a
# CUDA 12.x toolkit and gcc-14/g++-14 (CUDA 13+ cannot target sm_60; nvcc 12.8 rejects GCC 15+):
#   CUDA_ROOT=/opt/cuda-12.8 JOBS=2 .github/scripts/cuda12_sm60_compile.sh
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cuda_root="${CUDA_ROOT:-/usr/local/cuda-12.8}"
jobs="${JOBS:-2}"
build_dir="build/p100-sm60"
nvcc="${cuda_root}/bin/nvcc"

die() { printf 'cuda12_sm60_compile: %s\n' "$*" >&2; exit 3; }

[[ -x "$nvcc" ]] || die "nvcc not found at ${nvcc} (set CUDA_ROOT to a CUDA 12.x toolkit)"
release="$("$nvcc" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1)"
[[ "$release" == 12.* ]] || die "CUDA ${release:-unknown} cannot target sm_60; a CUDA 12.x toolkit is required"
for tool in /usr/bin/gcc-14 /usr/bin/g++-14; do
  [[ -x "$tool" ]] || die "${tool} is missing (the p100-sm60 preset uses it as the nvcc host compiler)"
done
"$nvcc" --version | tail -n 2
# nvcc 12.8 accepts GCC 6..14 as host compiler: record which one this run uses, and refuse a drift to another major version
# (the distribution package gcc-14 floats with security updates inside 14.x, which is fine; 15+ is not).
host_major="$(/usr/bin/g++-14 -dumpfullversion 2>/dev/null | cut -d. -f1)"
echo "host compiler: $(/usr/bin/g++-14 --version | head -n1)"
[[ "$host_major" == 14 ]] || die "/usr/bin/g++-14 reports major version '${host_major}', expected 14"

launcher=()
if [[ "${USE_CCACHE:-0}" == "1" ]] && command -v ccache >/dev/null 2>&1; then
  launcher=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
  ccache --zero-stats >/dev/null || true
fi

cd "${repo}/engine"

echo "::group::configure (preset p100-sm60, CUDA ${release})"
# -D on the command line overrides the preset's /opt/cuda-12.8, so a toolkit installed elsewhere works unchanged.
cmake --preset p100-sm60 -DCMAKE_CUDA_COMPILER="$nvcc" -DCUDAToolkit_ROOT="$cuda_root" "${launcher[@]}"
echo "::endgroup::"

echo "::group::build strata, strata-optmus, strata-gguf (preset targets)"
cmake --build --preset p100-sm60 --parallel "$jobs"
echo "::endgroup::"

echo "::group::build host-only tests"
cmake --build "$build_dir" --parallel "$jobs" --target strata_optmus_cli_test ksigns_lut_sm60_test h2_expert_layout_test
echo "::endgroup::"

[[ -z "${launcher[*]:-}" ]] || ccache --show-stats || true

echo "::group::verify the binary really carries sm_60 code"
elf_list="$("${cuda_root}/bin/cuobjdump" --list-elf "${build_dir}/strata")"
printf '%s\n' "$elf_list" | head -n 5
sm60_count="$(printf '%s\n' "$elf_list" | grep -c 'sm_60' || true)"
echo "sm_60 ELF images embedded in strata: ${sm60_count}"
[[ "$sm60_count" -gt 0 ]] || die "no sm_60 ELF image found in ${build_dir}/strata"
echo "::endgroup::"

echo "::group::CLI reports the CUDA sm_60 backend"
"${build_dir}/strata-optmus" version --json
echo "::endgroup::"

echo "::group::host-only tests (no GPU)"
ctest --test-dir "$build_dir" --output-on-failure -j2 \
  -R '^(strata_optmus_|ksigns_lut_sm60_test$|h2_expert_layout_test$)'
echo "::endgroup::"

# Informational: the engine links libcuda/libcublas dynamically, so a machine running it needs the NVIDIA driver and the
# CUDA 12 cuBLAS libraries (strata-optmus-engine prepends /opt/cuda-12.8/lib64 to LD_LIBRARY_PATH when present).
ldd "${build_dir}/strata" | grep -E 'libcuda|libcublas|libcudart' || true
echo "cuda12_sm60_compile: OK (compile/link/host tests only; nothing here ran on a GPU)"
