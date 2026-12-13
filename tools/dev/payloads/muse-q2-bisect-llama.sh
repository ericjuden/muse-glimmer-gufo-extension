#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# lane: cpu
# Kit payload (package M6, bisect), CPU half 2: llama.cpp b11719 CPU, the residual after each of the 52
# layers (l_out-0 .. l_out-51, every position) for the same ids as the q4v1 capture, with f16 K/V (the
# library default, as q4v1) and again with f32 K/V (llama.cpp's own K/V rounding taken out). CPU only; the
# GGUF is only mapped read-only, so need_GiB is 8. The 0.3.0 capture tool is rebuilt as a second binary,
# llama_capture_layers, so the binary of the q4v1 capture is left alone.
#
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
#     <kit>/gpu_job.sh muse-q2-bisect-llama <kit>/payloads/muse-q2-bisect-llama.sh 2400 8
#
# Variables: MUSE_BISECT_CASES (default "system factual")  MUSE_BISECT_THREADS (default 16)
#            MUSE_BISECT_KVF32=0 skips the f32 K/V run     MUSE_LIBRARY (default $W/weights-local)
# Result: $W/muse-q4.ref/q4layers/llama.safetensors (+ llama-kvf32.safetensors) and llama.DONE.
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
SRC=${MUSE_EXT:-$W/muse-q2-bisect}
LIB=${MUSE_LIBRARY:-$W/weights-local}
LL=$W/muse-q4-llama
BIN=$LL/build/bin
GGUF=$LIB/gufoext-muse-glimmer-30b-unsloth-q4/Muse-Glimmer-30B-UD-Q4_K_XL.gguf
REF=$W/muse-q4.ref
DEST=$REF/q4layers
V1=$W/muse-glimmer-gufo-extension.ref/v1
CASES=${MUSE_BISECT_CASES:-"system factual"}
THREADS=${MUSE_BISECT_THREADS:-16}
PY=$W/muse-glimmer-gufo-extension.pyenv/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)
export PATH=$PATH:/run/current-system/sw/bin:/etc/profiles/per-user/${USER:-user}/bin
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GGML_VK_VISIBLE_DEVICES=
TOOL=$BIN/llama_capture_layers
for f in "$GGUF" "$REF/q4v1/DONE" "$V1/DONE" "$BIN/libllama.so"; do
  [ -e "$f" ] || { echo "missing: $f" | tee -a "$OUT/not-ready.txt"; exit 3; }
done
mkdir -p "$DEST"
if [ -f "$DEST/llama.DONE" ] && [ -z "${MUSE_BISECT_FORCE:-}" ]; then
  echo "llama.safetensors already present (llama.DONE); set MUSE_BISECT_FORCE=1 to redo it" | tee "$OUT/skipped.txt"
  exit 0
fi
rm -f "$DEST/llama.DONE"
if [ ! -x "$TOOL" ] || [ "$SRC/tools/reference/llama_capture.cpp" -nt "$TOOL" ]; then
  flock -w 3600 "$W/locks/build.lock" nix develop "$W/sdk/checked-profile" --command \
    bash "$SRC/tools/reference/build_llama_capture.sh" "$LL/build" "$TOOL" "$LL/src" > "$OUT/build_capture.log" 2>&1 \
    || { echo "capture tool build failed"; cat "$OUT/build_capture.log"; exit 4; }
fi
IN=$OUT/inputs
"$PY" -I "$SRC/tools/reference/make_q4v1.py" prepare --v1 "$V1" --out "$IN" --prompts "$SRC/tools/reference/prompts.json" || exit 5
args=()
for c in $CASES; do args+=(--case "$c=$IN/$c.i32"); done
capture() {  # capture KV FILE
  nice -n 10 "$TOOL" --model "$GGUF" "${args[@]}" --all-layers --greedy 1 --kv "$1" --threads "$THREADS" \
    --output "$2" --meta "$OUT/tool-meta-$1.json" > "$OUT/capture-$1.log" 2>&1
  local rc=$?; echo "capture kv=$1 rc=$rc" >> "$OUT/capture-$1.log"; return $rc
}
capture f16 "$DEST/llama.partial.safetensors"; rc=$?
if [ $rc -eq 0 ] && [ "${MUSE_BISECT_KVF32:-1}" != 0 ]; then
  capture f32 "$DEST/llama-kvf32.partial.safetensors" || echo "f32 K/V run failed (information only)" >> "$OUT/job-steps.txt"
  [ -f "$DEST/llama-kvf32.partial.safetensors" ] && mv "$DEST/llama-kvf32.partial.safetensors" "$DEST/llama-kvf32.safetensors"
fi
if [ $rc -eq 0 ] && [ -f "$DEST/llama.partial.safetensors" ]; then
  mv "$DEST/llama.partial.safetensors" "$DEST/llama.safetensors"
  { echo DONE; echo "cases: $CASES"; echo "sha256: $(sha256sum "$DEST/llama.safetensors" | cut -d' ' -f1)";
    echo "llama.cpp: b11719 $(cat "$LL/COMMIT" 2>/dev/null)"; echo "kv: f16 (and f32 in llama-kvf32.safetensors when present)";
    echo "gguf: $(basename "$GGUF") $(stat -c %s "$GGUF") bytes"; } > "$DEST/llama.DONE"
  cp "$DEST/llama.DONE" "$OUT/"
fi
exit $rc
