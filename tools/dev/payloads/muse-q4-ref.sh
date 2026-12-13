#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# lane: cpu
# Kit payload: the llama.cpp b11719 CPU reference capture "q4v1" of Muse-Glimmer-30B-UD-Q4_K_XL, the Q-T1
# tokenizer check, and (information only) the drafted and image runs. CPU only, never opens a GPU. The
# main GGUF is only memory-mapped read-only (page cache), so need_GiB is 8. $1 = kit output dir.
# Stage this file as <kit>/payloads/muse-q4-ref.sh and the source tree as $W/muse-q4-ref; launch from the machine you edit on:
#
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
#     <kit>/gpu_job.sh muse-q4-ref <kit>/payloads/muse-q4-ref.sh 3600 8
#
# (exit 75/76: lane busy or production loaded a model: retry in 5 minutes.)
# Layout from this file's own location: <kit> is $W/gpu-kit. Variables:
#   W    work root (derived)           LIB  weights root (default $W/weights-local)
#   MUSE_Q4_ONLY=draft|image  rerun only that information step (capture untouched)
#   MUSE_Q4_SRC  source tree (default $W/muse-q4-ref)   MUSE_Q4_THREADS  threads (default 16)
# Result: $W/muse-q4.ref/q4v1/{capture.safetensors,capture.json,DONE} and, beside it,
# draft_llama.json and image_llama.json when the extras ran.
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
LIB=${MUSE_LIBRARY:-$W/weights-local}
SRC=${MUSE_Q4_SRC:-$W/muse-q4-ref}
THREADS=${MUSE_Q4_THREADS:-16}
LL=$W/muse-q4-llama
BIN=$LL/build/bin
ID=gufoext-muse-glimmer-30b-unsloth-q4
REF=$W/muse-q4.ref
V1=$W/muse-glimmer-gufo-extension.ref/v1
PY=$W/muse-glimmer-gufo-extension.pyenv/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)
export PATH=$PATH:/run/current-system/sw/bin:/etc/profiles/per-user/${USER:-user}/bin
unset HF_TOKEN
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GGML_VK_VISIBLE_DEVICES=

# Idempotent: a finished capture is kept unless MUSE_Q4_FORCE is set.
ONLY=${MUSE_Q4_ONLY:-}   # draft | image: rerun only that information step on a finished capture
rc=0
if [ -f "$REF/q4v1/DONE" ] && [ -z "${MUSE_Q4_FORCE:-}" ] && [ -z "$ONLY" ]; then
  echo "q4v1 already present (DONE marker); set MUSE_Q4_FORCE=1 to redo it" | tee "$OUT/skipped.txt"
  cp "$REF/q4v1/capture.json" "$OUT/" 2>/dev/null
  exit 0
fi

GDIR=$LIB/$ID
[ -f "$W/weights-local/$ID.COMPLETE" ] || [ -f "$LIB/$ID.COMPLETE" ] || [ -d "$LIB/$ID" ] || GDIR=$W/weights-local/$ID
GGUF=$GDIR/Muse-Glimmer-30B-UD-Q4_K_XL.gguf
for f in "$GGUF" "$GDIR/dflash-kquant.gguf" "$GDIR/mmproj-kquant.gguf"; do
  if [ ! -f "$f" ]; then echo "weights incomplete: $f is missing" | tee "$OUT/not-ready.txt"; exit 3; fi
done
for b in llama-tokenize llama-server llama-mtmd-cli llama-cli; do
  [ -x "$BIN/$b" ] || { echo "llama.cpp build missing: $BIN/$b (docs/REFERENCE.md has the recipe)" | tee "$OUT/not-ready.txt"; exit 3; }
done
[ -f "$V1/DONE" ] || { echo "v1 capture missing: $V1" | tee "$OUT/not-ready.txt"; exit 3; }

if [ -z "$ONLY" ]; then
# The capture tool: built against the CPU-only tree; rebuilt when the source is newer.
if [ ! -x "$BIN/llama_capture" ] || [ "$SRC/tools/reference/llama_capture.cpp" -nt "$BIN/llama_capture" ]; then
  flock -w 3600 "$W/locks/build.lock" nix develop "$W/sdk/checked-profile" --command \
    bash "$SRC/tools/reference/build_llama_capture.sh" "$LL/build" "$BIN/llama_capture" "$LL/src" > "$OUT/build_capture.log" 2>&1 \
    || { echo "capture tool build failed" ; cat "$OUT/build_capture.log"; exit 4; }
fi
COMMIT=$(cat "$LL/COMMIT" 2>/dev/null || echo 5aeac37a35b44fde4bdffaec9159f2fcb253b622)

IN=$OUT/inputs
"$PY" -I "$SRC/tools/reference/make_q4v1.py" prepare --v1 "$V1" --out "$IN" --prompts "$SRC/tools/reference/prompts.json" || exit 5
"$PY" -I "$SRC/tools/reference/make_q4v1.py" tokcheck --llama-tokenize "$BIN/llama-tokenize" --model "$GGUF" --dir "$IN" --out "$OUT/tokcheck.json"
echo "tokcheck rc=$?" | tee -a "$OUT/job-steps.txt"

case_args=()
for c in $(cat "$IN/cases.txt"); do case_args+=(--case "$c=$IN/$c.i32"); done
rm -rf "$REF/q4v1.partial"; mkdir -p "$REF/q4v1.partial"
nice -n 10 "$BIN/llama_capture" --model "$GGUF" "${case_args[@]}" --taps 1,13,25,37,49,51 --greedy 32 \
  --threads "$THREADS" --output "$REF/q4v1.partial/capture.safetensors" --meta "$OUT/tool-meta.json" > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
[ $rc -eq 0 ] || exit $rc
SHA=$(sha256sum "$GGUF" | cut -d' ' -f1)
"$PY" -I "$SRC/tools/reference/make_q4v1.py" finish --out "$REF/q4v1.partial" --tool-meta "$OUT/tool-meta.json" \
  --tokcheck "$OUT/tokcheck.json" --model "$GGUF" --model-sha256 "$SHA" --llama-commit "$COMMIT" --v1 "$V1" \
  --prompts "$SRC/tools/reference/prompts.json" >> "$OUT/capture.log" 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -f "$REF/q4v1.partial/DONE" ]; then
  rm -rf "$REF/q4v1"; mv "$REF/q4v1.partial" "$REF/q4v1"
  cp "$REF/q4v1/capture.json" "$OUT/"; sha256sum "$REF/q4v1/capture.safetensors" > "$OUT/capture.sha256"
fi
fi  # ONLY

# Information runs, never fatal: drafted run on the two draft prompts, image run for gate V-Q.
if [ -z "$ONLY" ] || [ "$ONLY" = draft ]; then
"$PY" -I "$SRC/tools/reference/llama_extras.py" draft --llama-server "$BIN/llama-server" --model "$GGUF" \
  --draft "$GDIR/dflash-kquant.gguf" --prompts "$SRC/tools/reference/prompts_draft.json" --threads "$THREADS" \
  --draft-max 15 --out "$OUT/draft_llama.json" > "$OUT/draft.log" 2>&1
echo "draft rc=$?" | tee -a "$OUT/job-steps.txt"
fi
if [ -z "$ONLY" ] || [ "$ONLY" = image ]; then
"$PY" -I "$SRC/tools/reference/llama_extras.py" image --llama-server "$BIN/llama-server" --model "$GGUF" \
  --mmproj "$GDIR/mmproj-kquant.gguf" --image "$SRC/tests/fixtures/reference/synthetic-448.png" --threads "$THREADS" \
  --out "$OUT/image_llama.json" > "$OUT/image.log" 2>&1
echo "image rc=$?" | tee -a "$OUT/job-steps.txt"
fi
for f in draft_llama.json image_llama.json; do [ -f "$OUT/$f" ] && cp "$OUT/$f" "$REF/q4v1/" 2>/dev/null; done
exit $rc
