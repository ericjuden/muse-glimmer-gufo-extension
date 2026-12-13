#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# lane: cpu
# Kit payload (package M6, bisect), CPU half 1: the exact CPU run of the llama.cpp b11719 graph on
# the real UD-Q4_K_XL file, one layer at a time (tools/reference/exact_layers.cpp: dequantize a layer,
# run every row of every case, free it; FP64 accumulation). CPU only. The GGUF is mapped read-only
# (page cache), the process holds one dequantized layer (about 2.3 GB) plus the residuals: need_GiB 8.
# Stage the source tree as $W/muse-q2-bisect and build the target muse_glimmer_exact_layers in
# $W/muse-q2-bisect.build; launch from the machine you edit on:
#
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
#     <kit>/gpu_job.sh muse-q2-bisect-exact <kit>/payloads/muse-q2-bisect-exact.sh 3000 8
#
# Variables: MUSE_BISECT_CASES   cases of the q4v1 capture, space separated, shortest first
#                                (default "system factual": 46 and 70 tokens)
#            MUSE_BISECT_THREADS threads (default 16)    MUSE_BISECT_BUDGET_S  wall budget (default 2400)
#            MUSE_LIBRARY        weights root (default $W/weights-local)
#            MUSE_BISECT_GGUF    another main file (0.4.0: the Q5 and Q6 files; the ids stay q4v1's, the
#                                chat template is the same) and MUSE_BISECT_DEST its own directory
#                                (default $W/muse-q4.ref/q4layers)
# Cut rule: when the run with every case is not finished after the budget (40 minutes), it is
# stopped and rerun with the first case only; the file then holds that case and the cut is recorded
# in the DONE marker and in $1/cut.txt.
# Result: $W/muse-q4.ref/q4layers/exact.safetensors and exact.DONE.
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
EXT=${MUSE_EXT:-$W/muse-q2-bisect}
B=${MUSE_BUILD:-$W/muse-q2-bisect.build}
LIB=${MUSE_LIBRARY:-$W/weights-local}
GGUF=${MUSE_BISECT_GGUF:-$LIB/gufoext-muse-glimmer-30b-unsloth-q4/Muse-Glimmer-30B-UD-Q4_K_XL.gguf}
REF=$W/muse-q4.ref
DEST=${MUSE_BISECT_DEST:-$REF/q4layers}
CASES=${MUSE_BISECT_CASES:-"system factual"}
THREADS=${MUSE_BISECT_THREADS:-16}
BUDGET=${MUSE_BISECT_BUDGET_S:-2400}
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
TOOL=$(find "$B" -name muse_glimmer_exact_layers -type f | head -1)
for f in "$GGUF" "$REF/q4v1/DONE" "$TOOL"; do
  [ -n "$f" ] && [ -e "$f" ] || { echo "missing: ${f:-muse_glimmer_exact_layers (build it)}" | tee -a "$OUT/not-ready.txt"; exit 3; }
done
mkdir -p "$DEST"
if [ -f "$DEST/exact.DONE" ] && [ -z "${MUSE_BISECT_FORCE:-}" ]; then
  echo "exact.safetensors already present (exact.DONE); set MUSE_BISECT_FORCE=1 to redo it" | tee "$OUT/skipped.txt"
  exit 0
fi
rm -f "$DEST/exact.DONE"
run() {  # run CASES... : writes $DEST/exact.partial.safetensors
  local args=() c
  for c in "$@"; do args+=(--case "$c"); done
  timeout --kill-after=60 "$BUDGET" nice -n 10 "$TOOL" --gguf "$GGUF" --ids-file "$REF/q4v1/capture.safetensors" \
    "${args[@]}" --threads "$THREADS" --out "$DEST/exact.partial.safetensors" > "$OUT/exact.log" 2>&1
}
read -r -a ALL <<< "$CASES"
cut=""
run "${ALL[@]}"; rc=$?
if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
  cut="not finished after ${BUDGET} s with cases: ${ALL[*]}; rerun with ${ALL[0]} only"
  echo "$cut" | tee "$OUT/cut.txt"
  mv "$OUT/exact.log" "$OUT/exact-cut.log"
  run "${ALL[0]}"; rc=$?
fi
echo "exact rc=$rc" >> "$OUT/exact.log"
if [ $rc -eq 0 ] && [ -f "$DEST/exact.partial.safetensors" ]; then
  mv "$DEST/exact.partial.safetensors" "$DEST/exact.safetensors"
  sha=$(sha256sum "$DEST/exact.safetensors" | cut -d' ' -f1)
  { echo DONE; echo "cases: $( [ -n "$cut" ] && echo "${ALL[0]}" || echo "${ALL[*]}")"; echo "sha256: $sha";
    echo "gguf: $(basename "$GGUF") $(stat -c %s "$GGUF") bytes"; echo "head: $(cat "$EXT/staged-head.txt" 2>/dev/null)";
    [ -n "$cut" ] && echo "cut: $cut"; } > "$DEST/exact.DONE"
  cp "$DEST/exact.DONE" "$OUT/"
fi
exit $rc
