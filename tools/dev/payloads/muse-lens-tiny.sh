#!/usr/bin/env bash
# U2 step 2: muse_glimmer.gpu.lens_tiny (the device J product and read-out on the tiny model).
# kit: max_s 300, need_GiB 8. $1 = kit output dir. Stage next to _common.inc in <kit>/payloads.
set -uo pipefail
OUT=${1:?out dir}
# The lens payloads work on the lens checkout and its build (sibling directories of the kit's parent).
W0=$(cd "$(dirname "$0")/../.." && pwd)
export MUSE_EXT=${MUSE_EXT:-$W0/muse-glimmer-gufo-extension-lens} MUSE_BUILD=${MUSE_BUILD:-$W0/muse-glimmer-gufo-extension-lens.build}
. "$(dirname "$0")/_common.inc"
record_env "$OUT"
"$CTEST" --test-dir "$B" -R '^muse_glimmer\.gpu\.lens_tiny$' --output-on-failure -V > "$OUT/ctest.log" 2>&1
rc=$?
echo "ctest rc=$rc" >> "$OUT/ctest.log"
if [ $rc -eq 0 ] && skipped "$OUT/ctest.log"; then echo "test skipped, not run" >> "$OUT/ctest.log"; rc=4; fi
cp "$B/Testing/Temporary/LastTest.log" "$OUT/" 2>/dev/null || true
exit $rc
