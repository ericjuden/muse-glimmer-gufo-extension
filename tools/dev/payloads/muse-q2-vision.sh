#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# lane: cpu
# muse-quant-2 package M7: llama.cpp b11719 CPU image oracle for the K-quant projector, and the CPU distance
# llama.cpp-to-BF16. CPU only, never opens a GPU; the text GGUF is only memory-mapped (page cache), so
# need_GiB is 8. $1 = kit output dir. Stage the source tree as $W/muse-q2-vision. Launch:
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
#     $KIT/gpu_job.sh muse-q2-vision $KIT/payloads/muse-q2-vision.sh 900 8
# Result: $W/muse-q4.ref/img/llama.safetensors (pixels_chw.image, pixel_values.image, image_features.image,
# grid.image), $OUT/compare.json and compare.txt (llama-to-BF16 and the pixel distance).
# Hardware round (device lane): gpu.q4_vision --pixels $REF_IMG/llama.safetensors --dump-features
# $OUT/device.safetensors, then tools/compare_image_features.py ... --device $OUT/device.safetensors.
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
LIB=${MUSE_LIBRARY:-$W/weights-local}
SRC=${MUSE_Q2_VISION_SRC:-$W/muse-q2-vision}
LL=$W/muse-q4-llama
BIN=$LL/build/bin
GDIR=$LIB/gufoext-muse-glimmer-30b-unsloth-q4
IMG=$W/muse-q4.ref/img
V1=$W/muse-glimmer-gufo-extension.ref/v1
PY=$W/muse-glimmer-gufo-extension.pyenv/bin/python3
[ -x "$PY" ] && "$PY" -c 'import numpy' 2>/dev/null || PY=$(command -v python3)
export PATH=$PATH:/run/current-system/sw/bin
unset HF_TOKEN
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GGML_VK_VISIBLE_DEVICES=
for f in "$GDIR/Muse-Glimmer-30B-UD-Q4_K_XL.gguf" "$GDIR/mmproj-kquant.gguf" "$V1/capture.safetensors" \
         "$SRC/tests/fixtures/reference/synthetic-448.png" "$BIN/llama_vision"; do
  [ -e "$f" ] || { echo "missing: $f" | tee "$OUT/not-ready.txt"; exit 3; }
done
mkdir -p "$IMG"
"$BIN/llama_vision" --model "$GDIR/Muse-Glimmer-30B-UD-Q4_K_XL.gguf" --mmproj "$GDIR/mmproj-kquant.gguf" \
  --image "$SRC/tests/fixtures/reference/synthetic-448.png" --out "$IMG/llama.safetensors" \
  > "$OUT/llama_vision.log" 2>&1
rc=$?; echo "llama_vision rc=$rc" >> "$OUT/llama_vision.log"
[ $rc -eq 0 ] || exit $rc
sha256sum "$IMG/llama.safetensors" "$SRC/tests/fixtures/reference/synthetic-448.png" > "$OUT/sha256.txt"
"$PY" -I "$SRC/tools/compare_image_features.py" --llama "$IMG/llama.safetensors" \
  --bf16 "$V1/capture.safetensors" --json "$OUT/compare.json" | tee "$OUT/compare.txt"
exit "${PIPESTATUS[0]}"
