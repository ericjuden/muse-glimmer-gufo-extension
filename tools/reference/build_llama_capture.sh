#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build tools/reference/llama_capture.cpp against a CPU-only llama.cpp build tree.
#   tools/reference/build_llama_capture.sh <llama.cpp build dir> [out binary] [llama.cpp source dir]
# The source dir defaults to <build dir>/../src (the layout of docs/REFERENCE.md). Run it inside the
# same toolchain shell that built llama.cpp (nix develop <checked-profile> --command ...). Refuses a
# build tree that has a GPU backend library.
set -euo pipefail
BUILD=$(cd "${1:?llama.cpp build dir}" && pwd)
SRC=$(cd "${3:-$BUILD/../src}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${2:-$BUILD/bin/llama_capture}
if ls "$BUILD"/bin/libggml-{hip,cuda,vulkan,metal,rocm}* >/dev/null 2>&1; then
  echo "refusing: $BUILD contains a GPU backend; the capture must be CPU only" >&2
  exit 1
fi
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra \
  -I"$SRC/include" -I"$SRC/ggml/include" \
  "$HERE/llama_capture.cpp" -o "$OUT" \
  -L"$BUILD/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$BUILD/bin"
echo "built $OUT"
