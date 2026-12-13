#!/usr/bin/env bash
# U2 step 3: muse_glimmer.gpu.lens_parity (gate L1) on the real weights and the real lens file,
# against the lens part of the v1 capture. On failure read the "lens math alone" and anchor lines the
# test prints: they separate the engine's drift from the lens math.
# kit: max_s 2400, need_GiB 62 (measured peak GTT 61.3 GB). $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
# The lens payloads work on the lens checkout and its build (sibling directories of the kit's parent).
W0=$(cd "$(dirname "$0")/../.." && pwd)
export MUSE_EXT=${MUSE_EXT:-$W0/muse-glimmer-gufo-extension-lens} MUSE_BUILD=${MUSE_BUILD:-$W0/muse-glimmer-gufo-extension-lens.build}
. "$(dirname "$0")/_common.inc"
record_env "$OUT"
[ -f "$REF/DONE" ] || { echo "no $REF/DONE" | tee "$OUT/not-ready.txt"; exit 3; }
[ -f "$LENS/Muse-Glimmer-30B_jacobian_lens.pt" ] || { echo "no lens file in $LENS" | tee "$OUT/not-ready.txt"; exit 3; }
start_gtt "$OUT"; trap 'kill $SAMP 2>/dev/null' EXIT
GUFO_MUSE_GLIMMER_MODEL=$MODEL GUFO_MUSE_GLIMMER_REFERENCE=$REF GUFO_MUSE_GLIMMER_LENS=$LENS \
  GUFO_MUSE_GLIMMER_LENS_DUMP=$OUT/cells.tsv \
  "$CTEST" --test-dir "$B" -R '^muse_glimmer\.gpu\.lens_parity$' --output-on-failure -V > "$OUT/ctest.log" 2>&1
rc=$?
echo "ctest rc=$rc" >> "$OUT/ctest.log"
if [ $rc -eq 0 ] && skipped "$OUT/ctest.log"; then echo "test skipped, not run" >> "$OUT/ctest.log"; rc=4; fi
cp "$B/Testing/Temporary/LastTest.log" "$OUT/" 2>/dev/null || true
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
exit $rc
