#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build tools/reference/llama_vision.cpp against a CPU-only llama.cpp build tree (b11719).
#   tools/reference/build_llama_vision.sh <llama.cpp build dir> [out binary] [llama.cpp source dir]
# Same layout and toolchain rules as build_llama_capture.sh. Needs libmtmd in <build dir>/bin.
set -euo pipefail
BUILD=$(cd "${1:?llama.cpp build dir}" && pwd)
SRC=$(cd "${3:-$BUILD/../src}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${2:-$BUILD/bin/llama_vision}
if ls "$BUILD"/bin/libggml-{hip,cuda,vulkan,metal,rocm}* >/dev/null 2>&1; then
  echo "refusing: $BUILD contains a GPU backend; the capture must be CPU only" >&2
  exit 1
fi
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra \
  -DLLAMA_VISION_BACKEND_DIR="\"$BUILD/bin\"" \
  -I"$SRC/include" -I"$SRC/ggml/include" -I"$SRC/tools/mtmd" \
  "$HERE/llama_vision.cpp" -o "$OUT" \
  -L"$BUILD/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$BUILD/bin"
echo "built $OUT"
