#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# muse-q2 step S7 (device half of the vision check): gate V-L. gpu.q4_vision with llama.cpp's own pixels
# (--pixels $REF_IMG/llama.safetensors, made by muse-q2-vision on the CPU lane) writes the device projector
# features, then tools/compare_image_features.py prints device-to-llama (V-L, 5e-2), llama-to-BF16,
# device-to-BF16 and the verdict. QUANT is not used (the projector is the same file for all three).
# kit: max_s 600, need_GiB 10 (projector 1.4 GB, official BF16 tower 3.8 GB, headroom). $1 = kit output dir.
#   MUSE_LIBRARY=<library> QUANT=q4 ... gpu_job.sh muse-q2-vl $KIT/payloads/muse-q2-vl.sh 600 10
set -uo pipefail
OUT=${1:?out dir}
QUANT=${QUANT:-q4}
. "$(dirname "$0")/_q2.inc"
record_env "$OUT"
IMG=$W/muse-q4.ref/img
need "$IMG/llama.safetensors" "$MMPROJ" "$MODEL/model.safetensors.index.json" "$V1/capture.safetensors" || exit 3
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
# shellcheck disable=SC2046
ct q4_vision '^muse_glimmer\.gpu\.q4_vision$' GUFO_MUSE_GLIMMER_MMPROJ="$MMPROJ" GUFO_MUSE_GLIMMER_MODEL="$MODEL" \
  GUFO_MUSE_GLIMMER_Q4_REFERENCE="$REF_Q4" GUFO_MUSE_GLIMMER_PIXELS="$IMG/llama.safetensors" \
  GUFO_MUSE_GLIMMER_DUMP_FEATURES="$OUT/device.safetensors"; [ $CTRC -eq 0 ] || rc=$CTRC
if [ -f "$OUT/device.safetensors" ]; then
  "$PY" -I "$EXT/tools/compare_image_features.py" --llama "$IMG/llama.safetensors" --bf16 "$V1/capture.safetensors" \
    --device "$OUT/device.safetensors" --json "$OUT/compare.json" > "$OUT/compare.txt" 2>&1
  crc=$?; echo "compare rc=$crc" >> "$OUT/compare.txt"
  # V-L and the verdict never fail the job: they are reported (the gate lines are in compare.txt)
else
  echo "no device features: V-L did not run" >> "$OUT/not-ready.txt"; [ $rc -eq 0 ] && rc=4
fi
exit $rc
