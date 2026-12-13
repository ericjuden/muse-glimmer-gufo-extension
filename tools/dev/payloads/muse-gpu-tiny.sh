#!/usr/bin/env bash
# U1 step 2: muse_glimmer.gpu.tiny (gates G1-G7 on the tiny model; needs no weights).
# kit: max_s 300, need_GiB 8. $1 = kit output dir.
#   runtime-test --allow-gpu /dev/dri/renderD128 -- env WAIT=3600 bash --noprofile --norc \
#     $KIT/gpu_job.sh muse-gpu-tiny $KIT/payloads/muse-gpu-tiny.sh 300 8
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
record_env "$OUT"
"$CTEST" --test-dir "$B" -R '^muse_glimmer\.gpu\.tiny$' --output-on-failure -V > "$OUT/ctest.log" 2>&1
rc=$?
cp "$B/Testing/Temporary/LastTest.log" "$OUT/" 2>/dev/null || true
echo "ctest rc=$rc" >> "$OUT/ctest.log"
if [ $rc -eq 0 ] && skipped "$OUT/ctest.log"; then echo "test skipped, not run" >> "$OUT/ctest.log"; rc=4; fi
exit $rc
