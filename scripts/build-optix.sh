#!/usr/bin/env bash
# Standalone optional Linux driver. Nothing in the normal Blood link needs CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
cuda="${CUDA_HOME:-/usr/local/cuda}"
sdk="${OPTIX_ROOT:-$HOME/.local/opt/optix-9.0}"
src=src/linux/trace/optix
out="$PWD/target/optix"
if [[ ! -f "$sdk/include/optix.h" || ! -x "$cuda/bin/nvcc" ]]; then
  echo "Set OPTIX_ROOT and CUDA_HOME (see docs/optix.md)." >&2
  exit 1
fi
mkdir -p "$out"
work="$(mktemp -d "$out/build.XXXXXXXX")"
trap 'rm -f "$work/trace.optixir" "$work/wf_trace.optixir" "$work/wf_kernels.fatbin" "$work/filter.fatbin" "$work/grade.fatbin" "$work/libbloodshot_optix.so"; rmdir "$work"' EXIT
arch="${OPTIX_ARCH:-compute_89}"
nvcc_flags=(-x cu -arch="$arch" -std=c++17 --use_fast_math)
fat_flags=(-x cu -std=c++17 --use_fast_math -gencode "arch=$arch,code=$arch")
if "$cuda/bin/nvcc" --list-gpu-code 2>/dev/null | grep -qx 'sm_121'; then
  fat_flags+=(-gencode arch=compute_121,code=sm_121)
fi
"$cuda/bin/nvcc" "${nvcc_flags[@]}" --optix-ir -I"$sdk/include" \
  "$src/trace.cu.inc" -o "$work/trace.optixir"
"$cuda/bin/nvcc" "${nvcc_flags[@]}" --optix-ir -I"$sdk/include" \
  "$src/wf_trace.cu.inc" -o "$work/wf_trace.optixir"
"$cuda/bin/nvcc" "${fat_flags[@]}" --fatbin \
  "$src/wavefront.cu.inc" -o "$work/wf_kernels.fatbin"
"$cuda/bin/nvcc" "${fat_flags[@]}" --fatbin \
  "$src/filter.cu.inc" -o "$work/filter.fatbin"
"$cuda/bin/nvcc" "${fat_flags[@]}" --fatbin \
  "$src/grade.cu.inc" -o "$work/grade.fatbin"
"${BLOOD_CC:-clang}" -std=c23 -O3 -Wall -Wextra -Werror -fPIC -shared -DBLOODSHOT_OPTIX_MODULE \
  -isystem "$cuda/include" -isystem "$sdk/include" --embed-dir="$work" \
  "$src/backend.c" -L"$cuda/lib64/stubs" -lcuda -ldl -lm -pthread -Wl,-z,defs \
  -o "$work/libbloodshot_optix.so"
mv -f "$work/libbloodshot_optix.so" "$out/"
printf 'export BLOODSHOT_OPTIX_LIB=%q\n' "$out/libbloodshot_optix.so"
