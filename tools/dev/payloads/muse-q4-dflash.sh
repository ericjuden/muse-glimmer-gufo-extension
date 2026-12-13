#!/usr/bin/env bash
# muse-q4 step 5: gates D1 (drafted greedy ids equal undrafted, 8 prompts x 64 tokens, draft maxima 4 and
# 15) and D2 (tool-calling prompt at 15: mean accepted tokens per round >= 4) through gpu.dflash, then
# the in-process table (prose and tool-calling prompts, maxima 0, 3, 4, 8, 15: tokens/s, rounds, drafted,
# accepted). Needs the q4v1 capture (with draft_llama.json) and the official tokenizer directory.
# If D2 fails, the table is rerun with MUSE_Q4_EMBED=normed (docs/HARDWARE.md, "Q4 drafter").
# kit: max_s 1800, need_GiB 22 (claim 18.1 GB for engine and drafter at context 8192). $1 = kit output dir.
#   ... gpu_job.sh muse-q4-dflash $KIT/payloads/muse-q4-dflash.sh 1800 22
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q4.inc"
record_env "$OUT"
need "$REF/DONE" "$REF/draft_llama.json" "$GGUF/dflash-kquant.gguf" "$MODEL/tokenizer.json" || exit 3
TEST=$(find "$B" -name muse_glimmer_gpu_dflash_test -type f | head -1)
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
export GUFO_MUSE_GLIMMER_GGUF="$GGUF" GUFO_MUSE_GLIMMER_Q4_REFERENCE="$REF" GUFO_MUSE_GLIMMER_TOKENIZER="$MODEL"
extra=(); [ "${MUSE_Q4_EMBED:-}" = normed ] && extra=(--embed normed)
rc=0
# MUSE_Q4_BENCH_ONLY=1 skips the gates (a rerun of the table alone, e.g. without CPU overlap).
if [ "${MUSE_Q4_BENCH_ONLY:-}" != 1 ]; then
  "$TEST" "${extra[@]}" > "$OUT/gates.log" 2>&1
  r=$?; echo "gpu.dflash rc=$r" >> "$OUT/gates.log"; [ $r -eq 77 ] && r=4; [ $r -eq 0 ] || rc=$r
fi
"$TEST" --bench "${extra[@]}" > "$OUT/bench.log" 2>&1
r=$?; echo "gpu.dflash --bench rc=$r" >> "$OUT/bench.log"; [ $r -eq 77 ] && r=4; [ $r -eq 0 ] || rc=$r
exit $rc
