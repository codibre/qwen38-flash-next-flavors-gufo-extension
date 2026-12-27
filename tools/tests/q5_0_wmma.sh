#!/usr/bin/env bash
# Build and run the routed Q5_0 WMMA differential test.
#
#   bash tools/tests/q5_0_wmma.sh
#
# Compiles the production kernels with their production HIP flags and the
# harness without -ffast-math so the CPU reference stays strict. Allocates at
# most a few dozen MB on the GPU; touches no model or module store.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$(dirname "$(dirname "$here")")" && pwd)"
out="${OUT_DIR:-$here/bin/q5_0_wmma}"
arch="${GPU_ARCH:-gfx1151}"
hipcc="${HIPCC:-hipcc}"
mkdir -p "$out"

"$hipcc" -O3 -DENGINE_ENABLE_HIP=1 "--offload-arch=$arch" -std=c++20 \
  -ffast-math -fno-finite-math-only -Wno-unused-command-line-argument \
  -I"$repo" -c "$repo/gsq/kernels/routed_wmma.hip.cpp" -o "$out/routed_wmma.o"
"$hipcc" -O3 -DENGINE_ENABLE_HIP=1 "--offload-arch=$arch" -std=c++20 \
  -Wno-unused-command-line-argument \
  -I"$repo" -c "$repo/gsq/kernels/rows.hip.cpp" -o "$out/rows.o"
"$hipcc" -O2 -DENGINE_ENABLE_HIP=1 "--offload-arch=$arch" -std=c++20 \
  -Wno-unused-command-line-argument \
  -I"$repo" -c "$here/q5_0_wmma.hip.cpp" -o "$out/q5_0_wmma.o"
"$hipcc" "--offload-arch=$arch" -o "$out/q5_0_wmma" \
  "$out/q5_0_wmma.o" "$out/routed_wmma.o" "$out/rows.o" -lamdhip64

echo "built $out/q5_0_wmma"
"$out/q5_0_wmma"
