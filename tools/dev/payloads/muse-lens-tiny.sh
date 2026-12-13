#!/usr/bin/env bash
# U2 step 2: muse_glimmer.gpu.lens_tiny (the device J product and read-out on the tiny model).
# kit: max_s 300, need_GiB 8. $1 = kit output dir. Stage next to _common.inc in <kit>/payloads.
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
record_env "$OUT"
"$CTEST" --test-dir "$B" -R '^muse_glimmer\.gpu\.lens_tiny$' --output-on-failure -V > "$OUT/ctest.log" 2>&1
rc=$?
echo "ctest rc=$rc" >> "$OUT/ctest.log"
if [ $rc -eq 0 ] && skipped "$OUT/ctest.log"; then echo "test skipped, not run" >> "$OUT/ctest.log"; rc=4; fi
cp "$B/Testing/Temporary/LastTest.log" "$OUT/" 2>/dev/null || true
exit $rc
