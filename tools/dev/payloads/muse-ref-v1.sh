#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Kit payload: the Muse-Glimmer-30B transformers reference capture "v1" on the CPU.
# A CPU job, no GPU use: 59.8 GB resident, nearly all of it the mapped weights (free memory fell by
# about 1.5 GiB; 1537 s measured). $1 = kit output dir.
# Stage this file as <kit>/payloads/muse-ref-v1.sh and launch it from the machine you work on:
#
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
#     <kit>/gpu_job.sh muse-ref-v1 <kit>/payloads/muse-ref-v1.sh 4500 16
#
# (exit 75/76: lane busy or production loaded a model: retry in 5 minutes.)
# Layout derived from this file's own location: <kit> is <parity>/gpu-kit.
#   MUSE_SRC      source tree with tools/reference (default <parity>/muse-glimmer-gufo-extension, the staged tree)
#   MUSE_LIBRARY  weights root, the directory that holds the model folders (required)
# Result: <parity>/muse-glimmer-gufo-extension.ref/v1/{capture.safetensors,capture.json,DONE}.
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
SRC=${MUSE_SRC:-$W/muse-glimmer-gufo-extension}
LIB=${MUSE_LIBRARY:?set MUSE_LIBRARY to the directory that holds the model folders}
MODEL=$LIB/gufoext-muse-glimmer-30b
LENS=$LIB/gufoext-muse-glimmer-30b-jacobian-lens
REF=$W/muse-glimmer-gufo-extension.ref
PY=$W/muse-glimmer-gufo-extension.pyenv/bin/python3   # transformers 5.17.0 + torch 2.14.1 + torchvision + Pillow
[ -x "$PY" ] || PY=$W/venv/python/bin/python3          # same versions, no Pillow/torchvision: the image part is recorded as failed
mkdir -p "$REF" "$W/muse-glimmer-gufo-extension.hf-home"

# Idempotent: a finished capture is kept unless MUSE_REF_FORCE is set, so a second
# launch (the night's runner and the hardware unit may both start this) is a no-op.
if [ -f "$REF/v1/DONE" ] && [ -z "${MUSE_REF_FORCE:-}" ]; then
  echo "v1 capture already present (DONE marker); set MUSE_REF_FORCE=1 to redo it" | tee "$OUT/skipped.txt"
  [ -f "$REF/v1/capture.json" ] && cp "$REF/v1/capture.json" "$OUT/"
  exit 0
fi

for shard in model-00001-of-00002.safetensors model-00002-of-00002.safetensors config.json tokenizer.json chat_template.jinja; do
  if [ ! -f "$MODEL/$shard" ]; then
    echo "weights incomplete: $MODEL/$shard is missing (library-fetch has not finished gufoext-muse-glimmer-30b)" | tee "$OUT/not-ready.txt"
    exit 3
  fi
done
# The lens part is skipped, with the reason recorded, when its file is absent.
lens_args=()
[ -f "$LENS/Muse-Glimmer-30B_jacobian_lens.pt" ] && lens_args=(--lens-dir "$LENS")

rm -rf "$REF/v1.partial"
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/muse-glimmer-gufo-extension.hf-home \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=24 \
  nice -n 10 "$PY" -I "$SRC/tools/reference/capture_reference.py" \
  --model-dir "$MODEL" --out-dir "$REF/v1.partial" --prompts "$SRC/tools/reference/prompts.json" \
  --lock "$SRC/models.lock.json" "${lens_args[@]}" > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
if [ $rc -eq 0 ] && [ -f "$REF/v1.partial/DONE" ]; then
  rm -rf "$REF/v1"
  mv "$REF/v1.partial" "$REF/v1"
  cp "$REF/v1/capture.json" "$OUT/"
  sha256sum "$REF/v1/capture.safetensors" > "$OUT/capture.sha256"
fi
exit $rc
