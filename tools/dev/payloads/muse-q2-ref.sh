#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# lane: cpu
# Kit payload: the llama.cpp b11719 CPU reference capture of ONE new quantized file of Muse-Glimmer-30B, chosen by
# MUSE_Q2_FILE=q5 (UD-Q5_K_XL, capture "q5v1") or q6 (UD-Q6_K_XL, capture "q6v1"). One file per job. CPU only, never
# opens a GPU. The GGUF is only memory-mapped read-only (page cache), so need_GiB is 8. $1 = kit output dir.
# Made from muse-q4-ref.sh (0.3.0): same 8 prompts, same token ids (the ones stored in the BF16 v1 capture), same taps.
# Stage this file as <kit>/payloads/muse-q2-ref.sh and the source tree as $W/muse-q2-ref; launch (in the background):
#
#   runtime-test -- env MUSE_Q2_FILE=q5 LANE=cpu WAIT=3600 bash --noprofile --norc \
#     <kit>/gpu_job.sh muse-q2-ref-q5 <kit>/payloads/muse-q2-ref.sh 5400 8
#
# Order, so that a capture that is cut still serves gate L-T3: stage A (the three shortest chat prompts: system,
# arithmetic, factual) is written to $REF/<label>/ at once with a PARTIAL marker (no DONE) listing the cases it
# holds; stage B (the other five) is merged into it and replaces PARTIAL by DONE; then the DFlash drafted run
# (prose, toolcall; information only) writes draft_llama.json, whose plain run also gives the CPU decode tokens/s.
# Variables: W (derived), LIB (default $W/weights-local), MUSE_Q2_SRC (default $W/muse-q2-ref),
#   MUSE_Q2_THREADS (default 16), MUSE_Q2_FORCE=1 redo a finished capture, MUSE_Q2_ONLY=draft rerun the drafted run only.
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
LIB=${MUSE_LIBRARY:-$W/weights-local}
SRC=${MUSE_Q2_SRC:-$W/muse-q2-ref}
THREADS=${MUSE_Q2_THREADS:-16}
LL=$W/muse-q4-llama
BIN=$LL/build/bin
REF=$W/muse-q4.ref
V1=$W/muse-glimmer-gufo-extension.ref/v1
PY=$W/muse-glimmer-gufo-extension.pyenv/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)
export PATH=$PATH:/run/current-system/sw/bin:/etc/profiles/per-user/${USER:-user}/bin
unset HF_TOKEN
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GGML_VK_VISIBLE_DEVICES=

case "${MUSE_Q2_FILE:-}" in
  q5) QUANT=UD-Q5_K_XL ;;
  q6) QUANT=UD-Q6_K_XL ;;
  *) echo "set MUSE_Q2_FILE=q5 or q6" | tee "$OUT/not-ready.txt"; exit 2 ;;
esac
LABEL=${MUSE_Q2_FILE}v1
ID=gufoext-muse-glimmer-30b-unsloth-$MUSE_Q2_FILE
Q4DIR=$LIB/gufoext-muse-glimmer-30b-unsloth-q4      # the drafter lives only here
ONLY=${MUSE_Q2_ONLY:-}
if [ -f "$REF/$LABEL/DONE" ] && [ -z "${MUSE_Q2_FORCE:-}" ] && [ -z "$ONLY" ]; then
  echo "$LABEL already present (DONE marker); set MUSE_Q2_FORCE=1 to redo it" | tee "$OUT/skipped.txt"
  cp "$REF/$LABEL/capture.json" "$OUT/" 2>/dev/null
  exit 0
fi

GDIR=$LIB/$ID
GGUF=$GDIR/Muse-Glimmer-30B-$QUANT.gguf
for f in "$GGUF" "$Q4DIR/dflash-kquant.gguf"; do
  if [ ! -f "$f" ]; then echo "weights incomplete: $f is missing" | tee "$OUT/not-ready.txt"; exit 3; fi
done
for b in llama-tokenize llama-server; do
  [ -x "$BIN/$b" ] || { echo "llama.cpp build missing: $BIN/$b (docs/REFERENCE.md has the recipe)" | tee "$OUT/not-ready.txt"; exit 3; }
done
[ -f "$V1/DONE" ] || { echo "v1 capture missing: $V1" | tee "$OUT/not-ready.txt"; exit 3; }
MK="$PY -I $SRC/tools/reference/make_q4v1.py"
COMMIT=$(cat "$LL/COMMIT" 2>/dev/null || echo 5aeac37a35b44fde4bdffaec9159f2fcb253b622)
rc=0

if [ -z "$ONLY" ]; then
if [ ! -x "$BIN/llama_capture" ] || [ "$SRC/tools/reference/llama_capture.cpp" -nt "$BIN/llama_capture" ]; then
  flock -w 3600 "$W/locks/build.lock" nix develop "$W/sdk/checked-profile" --command \
    bash "$SRC/tools/reference/build_llama_capture.sh" "$LL/build" "$BIN/llama_capture" "$LL/src" > "$OUT/build_capture.log" 2>&1 \
    || { echo "capture tool build failed"; cat "$OUT/build_capture.log"; exit 4; }
fi
IN=$OUT/inputs
$MK prepare --v1 "$V1" --out "$IN" --prompts "$SRC/tools/reference/prompts.json" || exit 5
$MK tokcheck --llama-tokenize "$BIN/llama-tokenize" --model "$GGUF" --dir "$IN" --out "$OUT/tokcheck.json"
echo "tokcheck rc=$?" | tee -a "$OUT/job-steps.txt"
SHA=$(sha256sum "$GGUF" | cut -d' ' -f1)
echo "$SHA  $(basename "$GGUF")" > "$OUT/model.sha256"

capture_part() {  # capture_part <part name> <case>...
  local part=$1; shift
  local args=() c
  for c in "$@"; do args+=(--case "$c=$IN/$c.i32"); done
  nice -n 10 "$BIN/llama_capture" --model "$GGUF" "${args[@]}" --taps 1,13,25,37,49,51 --greedy 32 \
    --threads "$THREADS" --output "$OUT/$part.safetensors" --meta "$OUT/$part.meta.json" > "$OUT/capture-$part.log" 2>&1
  local r=$?
  echo "capture $part rc=$r" | tee -a "$OUT/job-steps.txt"
  return $r
}
publish() {  # publish <dir> <parts...> ; writes capture.safetensors and capture.json into <dir>; returns finish's rc
  local dir=$1; shift
  local parts=() metas=() p
  for p in "$@"; do parts+=("$OUT/$p.safetensors"); metas+=("$OUT/$p.meta.json"); done
  rm -rf "$dir"; mkdir -p "$dir"
  $MK merge --parts "${parts[@]}" --meta "${metas[@]}" --out "$dir/capture.safetensors" --out-meta "$OUT/merged.meta.json" || return 6
  $MK finish --out "$dir" --tool-meta "$OUT/merged.meta.json" --tokcheck "$OUT/tokcheck.json" --model "$GGUF" \
    --model-sha256 "$SHA" --llama-commit "$COMMIT" --v1 "$V1" --label "$LABEL" --prompts "$SRC/tools/reference/prompts.json"
}

# Stage A: the three shortest chat prompts, published at once as a partial capture.
capture_part A system arithmetic factual || exit 7
publish "$REF/$LABEL.new" A >> "$OUT/capture.log" 2>&1
echo "stage A publish rc=$? (1 = no DONE, as intended)" | tee -a "$OUT/job-steps.txt"
if [ -f "$REF/$LABEL.new/capture.safetensors" ]; then
  echo "partial: cases system arithmetic factual only; stage B pending" > "$REF/$LABEL.new/PARTIAL"
  rm -rf "$REF/$LABEL.old"; [ -e "$REF/$LABEL" ] && mv "$REF/$LABEL" "$REF/$LABEL.old"
  mv "$REF/$LABEL.new" "$REF/$LABEL"; rm -rf "$REF/$LABEL.old"
fi
# Stage B: the other five; the complete capture replaces the partial one.
capture_part B code french chinese multiturn long
rc=$?
if [ $rc -eq 0 ]; then
  publish "$REF/$LABEL.new" A B >> "$OUT/capture.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f "$REF/$LABEL.new/DONE" ]; then
    rm -rf "$REF/$LABEL.old"; [ -e "$REF/$LABEL" ] && mv "$REF/$LABEL" "$REF/$LABEL.old"
    mv "$REF/$LABEL.new" "$REF/$LABEL"; rm -rf "$REF/$LABEL.old"
  fi
fi
[ -f "$REF/$LABEL/capture.json" ] && cp "$REF/$LABEL/capture.json" "$OUT/"
sha256sum "$REF/$LABEL/capture.safetensors" > "$OUT/capture.sha256" 2>/dev/null
fi  # ONLY

# Information run, never fatal: DFlash drafted run on the two draft prompts (the drafter file is the Q4 directory's).
if [ -z "$ONLY" ] || [ "$ONLY" = draft ]; then
"$PY" -I "$SRC/tools/reference/llama_extras.py" draft --llama-server "$BIN/llama-server" --model "$GGUF" \
  --draft "$Q4DIR/dflash-kquant.gguf" --prompts "$SRC/tools/reference/prompts_draft.json" --threads "$THREADS" \
  --draft-max 15 --out "$OUT/draft_llama.json" > "$OUT/draft.log" 2>&1
echo "draft rc=$?" | tee -a "$OUT/job-steps.txt"
[ -f "$OUT/draft_llama.json" ] && [ -d "$REF/$LABEL" ] && cp "$OUT/draft_llama.json" "$REF/$LABEL/"
fi
exit $rc
