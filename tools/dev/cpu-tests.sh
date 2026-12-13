#!/bin/sh
# All CPU tests in one ctest run, under the reference lock and runtime-test's
# private runtime tree, with no GPU visible and a 16 GiB memory cap.
#   W=<work root> sh tools/dev/cpu-tests.sh [extra ctest args]
# Tests that need weights or captures skip (exit 77) unless
# GUFO_MUSE_GLIMMER_MODEL, GUFO_MUSE_GLIMMER_TOKENIZER, GUFO_MUSE_GLIMMER_REFERENCE,
# GUFO_MUSE_GLIMMER_LENS, GUFO_MUSE_GLIMMER_GGUF_FILE (the main GGUF),
# GUFO_MUSE_GLIMMER_DFLASH, GUFO_MUSE_GLIMMER_MMPROJ or GUFO_MUSE_GLIMMER_GGUF
# (the 0.3.0 directory variable) are set in the environment.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/host-env.sh"
cd "$W"
exec flock -w "${LOCK_WAIT:-3600}" "$LOCKS/ref.lock" \
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop "$SDK_ROOT/checked-profile" --command \
  "$RUNTIME_TEST" -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  GUFO_MUSE_GLIMMER_MODEL="${GUFO_MUSE_GLIMMER_MODEL:-}" \
  GUFO_MUSE_GLIMMER_GGUF="${GUFO_MUSE_GLIMMER_GGUF:-}" \
  GUFO_MUSE_GLIMMER_GGUF_FILE="${GUFO_MUSE_GLIMMER_GGUF_FILE:-}" \
  GUFO_MUSE_GLIMMER_DFLASH="${GUFO_MUSE_GLIMMER_DFLASH:-}" \
  GUFO_MUSE_GLIMMER_MMPROJ="${GUFO_MUSE_GLIMMER_MMPROJ:-}" \
  GUFO_MUSE_GLIMMER_TOKENIZER="${GUFO_MUSE_GLIMMER_TOKENIZER:-}" \
  GUFO_MUSE_GLIMMER_REFERENCE="${GUFO_MUSE_GLIMMER_REFERENCE:-}" \
  GUFO_MUSE_GLIMMER_LENS="${GUFO_MUSE_GLIMMER_LENS:-}" \
  ctest --test-dir "$B" -L cpu -LE 'gpu|hip|npu' -R '^muse_glimmer\.' --output-on-failure "$@"
