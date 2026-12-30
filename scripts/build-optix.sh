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
trap 'rm -f "$work/trace.optixir" "$work/wf_trace.optixir" "$work/wf_kernels.ptx" "$work/filter.ptx" "$work/grade.ptx" "$work/libbloodshot_optix.so"; rmdir "$work"' EXIT
arch="${OPTIX_ARCH:-compute_89}"
nvcc_flags=(-x cu -arch="$arch" -std=c++17 --use_fast_math)
"$cuda/bin/nvcc" "${nvcc_flags[@]}" --optix-ir -I"$sdk/include" \
  "$src/trace.cu.inc" -o "$work/trace.optixir"
"$cuda/bin/nvcc" "${nvcc_flags[@]}" --optix-ir -I"$sdk/include" \
  "$src/wf_trace.cu.inc" -o "$work/wf_trace.optixir"
"$cuda/bin/nvcc" "${nvcc_flags[@]}" --ptx \
  "$src/wavefront.cu.inc" -o "$work/wf_kernels.ptx"
"$cuda/bin/nvcc" "${nvcc_flags[@]}" --ptx \
  "$src/filter.cu.inc" -o "$work/filter.ptx"
"$cuda/bin/nvcc" "${nvcc_flags[@]}" --ptx \
  "$src/grade.cu.inc" -o "$work/grade.ptx"
"${BLOOD_CC:-clang}" -std=c23 -O3 -Wall -Wextra -Werror -fPIC -shared -DBLOODSHOT_OPTIX_MODULE \
  -isystem "$cuda/include" -isystem "$sdk/include" --embed-dir="$work" \
  "$src/backend.c" -L"$cuda/lib64/stubs" -lcuda -ldl -lm -pthread -Wl,-z,defs \
  -o "$work/libbloodshot_optix.so"
mv -f "$work/libbloodshot_optix.so" "$out/"
printf 'export BLOODSHOT_OPTIX_LIB=%q\n' "$out/libbloodshot_optix.so"
