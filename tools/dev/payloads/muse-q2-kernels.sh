#!/usr/bin/env bash
# muse-q2 step 1: gate K2 and the route bits on the real file (gpu.q4_kernels): every (type, shape) class
# of the file in the sixteen-row, grouped and GEMV routes. QUANT=q4|q5|q6 picks the file.
# kit: max_s 900, need_GiB 4. The plan names 22/28/32 for this step, but the test uploads one tensor at a
# time (under 1 GB of device memory and a few hundred MB of host memory; the file is only read), so the
# real peak is declared instead (docs/RECIPES.md, "Q5 and Q6"). $1 = kit output dir.
#   QUANT=q5 MUSE_LIBRARY=<library> ... gpu_job.sh muse-q2-kernels $KIT/payloads/muse-q2-kernels.sh 900 4
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q2.inc"
record_env "$OUT"
need "$GGUF" || exit 3
rc=0
# shellcheck disable=SC2046
ct q4_kernels '^muse_glimmer\.gpu\.q4_kernels$' $(files_env); [ $CTRC -eq 0 ] || rc=$CTRC
grep -E "^file:|^classes:|K2 .*GEMV bits" "$OUT/ctest-q4_kernels.log" > "$OUT/kernels-summary.txt" 2>/dev/null || true
exit $rc
