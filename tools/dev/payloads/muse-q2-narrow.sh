#!/usr/bin/env bash
# muse-q2 steps S1 and S2 (0.4.0): the cost of a drafted round and the narrow launch widths on the file
# QUANT=q4|q5|q6 (default q4).
#   1. gpu.q4_kernels: K2, route bits, "narrow bits same" per class and width, timings at 1/4/8/16 rows.
#   2. gpu.q4_tiny: G-inv with narrow_rows on (the tiny fixture, no weights needed).
#   3. gpu.dflash --narrow both --bench --profile (round profile, prose and tool turn), then --loop served,
#      then --adaptive.
# The flip rule (docs/HARDWARE.md): kNarrowRowsDefault = true only if step 1 prints "narrow bits same" for every
# class, step 2's G-inv narrow lines are bit-identical and D1 passes with narrow on (parity payload with
# MUSE_Q2_NARROW=both).
# kit: max_s 1800, need_GiB 22 (q4), 28 (q5), 32 (q6). $1 = kit output dir.
#   QUANT=q4 MUSE_LIBRARY=<library> ... gpu_job.sh muse-q2-narrow $KIT/payloads/muse-q2-narrow.sh 1800 22
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q2.inc"
record_env "$OUT"
need "$GGUF" "$DFLASH" "$REF_Q4/draft_llama.json" "$REF_Q4/capture.safetensors" "$MODEL/tokenizer.json" || exit 3
TEST=$(find "$B" -name muse_glimmer_gpu_dflash_test -type f | head -1)
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
# shellcheck disable=SC2046
ct q4_kernels '^muse_glimmer\.gpu\.q4_kernels$' $(files_env); [ $CTRC -eq 0 ] || rc=$CTRC
grep -E "narrow bits|K2 .*GEMV bits|per pass" "$OUT/ctest-q4_kernels.log" > "$OUT/narrow-summary.txt" 2>/dev/null || true
ct q4_tiny '^muse_glimmer\.gpu\.q4_tiny$'; [ $CTRC -eq 0 ] || rc=$CTRC
grep -E "G-inv" "$OUT/ctest-q4_tiny.log" > "$OUT/ginv-summary.txt" 2>/dev/null || true
run() {  # name args...
  local name=$1; shift
  GUFO_MUSE_GLIMMER_GGUF_FILE="$GGUF" GUFO_MUSE_GLIMMER_DFLASH="$DFLASH" GUFO_MUSE_GLIMMER_TOKENIZER="$MODEL" \
    "$TEST" --ref-dir "$REF_Q4" "$@" > "$OUT/$name.log" 2>&1
  local r=$?; echo "gpu.dflash rc=$r" >> "$OUT/$name.log"; [ $r -eq 77 ] && r=4; [ $r -eq 0 ] || rc=$r
}
run bench-profile --bench --profile --narrow both --d2 report
run bench-served --bench --profile --loop served --narrow off --d2 report
run bench-adaptive --bench --adaptive --narrow off --d2 report
[ -e "$OUT/overlap" ] && echo "overlap: speed figures are not clean" >> "$OUT/speed-note.txt"
exit $rc
