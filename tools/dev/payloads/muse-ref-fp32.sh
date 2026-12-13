#!/usr/bin/env bash
# lane: cpu
# SPDX-License-Identifier: MIT
# Kit payload: FP32 reference taps for the T5 calibration (tools/reference/capture_fp32_taps.py),
# CPU only, after the v1 capture exists. Each decoder layer is widened to FP32 just before it runs,
# and the head is widened per call, so the job holds about 8 GB besides the mapped weights (199 s measured).
# kit: max_s 2400, need_GiB 16. $1 = kit output dir.
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
#     <kit>/gpu_job.sh muse-ref-fp32 <kit>/payloads/muse-ref-fp32.sh 2400 16
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
SRC=${MUSE_SRC:-$W/muse-glimmer-gufo-extension}
LIB=${MUSE_LIBRARY:?set MUSE_LIBRARY to the directory that holds the model folders}
MODEL=$LIB/gufoext-muse-glimmer-30b
REF=$W/muse-glimmer-gufo-extension.ref
PY=$W/muse-glimmer-gufo-extension.pyenv/bin/python3
[ -f "$REF/v1/DONE" ] || { echo "no $REF/v1/DONE" | tee "$OUT/not-ready.txt"; exit 3; }
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/muse-glimmer-gufo-extension.hf-home \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=24 \
  nice -n 10 "$PY" -I "$SRC/tools/reference/capture_fp32_taps.py" \
  --model-dir "$MODEL" --reference "$REF/v1" --out "$REF/fp32-taps.partial.safetensors" > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
if [ $rc -eq 0 ]; then
  mv "$REF/fp32-taps.partial.safetensors" "$REF/fp32-taps.safetensors"
  mv "$REF/fp32-taps.partial.json" "$REF/fp32-taps.json"
  cp "$REF/fp32-taps.json" "$OUT/"
  sha256sum "$REF/fp32-taps.safetensors" > "$OUT/fp32-taps.sha256"
fi
exit $rc
