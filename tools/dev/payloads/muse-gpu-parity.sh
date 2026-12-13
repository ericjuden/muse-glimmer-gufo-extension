#!/usr/bin/env bash
# U1 step 3: muse_glimmer.gpu.parity on the real weights (writes the device dump and checks T4),
# then tools/compare_reference.py for T1, T2, T3, T5. Needs the v1 capture ($REF/DONE).
# kit: max_s 2400, need_GiB 60 (measured GTT peak 57.2 GB). $1 = kit output dir.
#   ... gpu_job.sh muse-gpu-parity $KIT/payloads/muse-gpu-parity.sh 2400 70
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
PY=${MUSE_PY:-$W/venv/python/bin/python3}
record_env "$OUT"
[ -f "$REF/DONE" ] || { echo "no $REF/DONE: run the reference capture first (docs/RECIPES.md)" | tee "$OUT/not-ready.txt"; exit 3; }
start_gtt "$OUT"; trap 'kill $SAMP 2>/dev/null' EXIT
GUFO_MUSE_GLIMMER_MODEL=$MODEL GUFO_MUSE_GLIMMER_REFERENCE=$REF \
  GUFO_MUSE_GLIMMER_DUMP=$OUT/parity-dump.safetensors \
  "$CTEST" --test-dir "$B" -R '^muse_glimmer\.gpu\.parity$' --output-on-failure -V > "$OUT/ctest.log" 2>&1
rc=$?
echo "ctest rc=$rc" >> "$OUT/ctest.log"
if [ $rc -eq 0 ] && skipped "$OUT/ctest.log"; then echo "test skipped, not run" >> "$OUT/ctest.log"; rc=4; fi
cp "$B/Testing/Temporary/LastTest.log" "$OUT/" 2>/dev/null || true
if [ -f "$OUT/parity-dump.safetensors" ]; then
  "$PY" -I "$EXT/tools/compare_reference.py" --reference "$REF" --device "$OUT/parity-dump.safetensors" \
    --gates T1,T2,T3,T5 --report "$OUT/report.json" > "$OUT/compare.log" 2>&1
  crc=$?
  echo "compare rc=$crc" >> "$OUT/compare.log"
  [ $rc -eq 0 ] && rc=$crc
fi
exit $rc
