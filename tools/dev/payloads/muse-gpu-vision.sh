#!/usr/bin/env bash
# U1 step 5: the device vision tower (V1, V2) and V3 through the text engine, on the real weights
# and the v1 capture's image part. Only after step 3 passed.
# kit: max_s 1500, need_GiB 72. $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
record_env "$OUT"
[ -f "$REF/DONE" ] || { echo "no $REF/DONE" | tee "$OUT/not-ready.txt"; exit 3; }
start_gtt "$OUT"; trap 'kill $SAMP 2>/dev/null' EXIT
rc=0
for t in gpu.vision_tiny gpu.vision gpu.vision_v3; do
  GUFO_MUSE_GLIMMER_MODEL=$MODEL GUFO_MUSE_GLIMMER_REFERENCE=$REF \
    GUFO_MUSE_GLIMMER_DUMP=$OUT/vision-features.f32 \
    "$CTEST" --test-dir "$B" -R "^muse_glimmer\\.${t//./\\.}\$" --output-on-failure -V > "$OUT/ctest-$t.log" 2>&1
  s=$?
  echo "ctest rc=$s" >> "$OUT/ctest-$t.log"
  if [ $s -eq 0 ] && skipped "$OUT/ctest-$t.log"; then echo "test skipped, not run" >> "$OUT/ctest-$t.log"; s=4; fi
  [ $s -eq 0 ] || rc=1
done
exit $rc
