#!/usr/bin/env bash
# muse-q2 step S4 (0.4.0): the fast prompt-reading route on the file QUANT=q4|q5|q6 (default q4).
#   1. gpu.q4_prefill: gates F-1 to F-4 against the llama.cpp capture of the same file, prefill tokens/s of both
#      routes at 512 and 1,925 ids, and the 16-row append bits across two engines.
#   2. the probe with --prefill exact|fast --profile on 1,925 ids (time per stage), and once with
#      --fast-chunk 2048.
# kit: max_s 1500, need_GiB 22 (q4), 28 (q5), 32 (q6); the fast route adds 0.74 GB (1.14 GB at chunk 2048) and
# gpu.q4_prefill opens four engines one after another. $1 = kit output dir.
#   QUANT=q4 MUSE_LIBRARY=<library> ... gpu_job.sh muse-q2-prefill $KIT/payloads/muse-q2-prefill.sh 1500 22
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q2.inc"
record_env "$OUT"
need "$REF/DONE" "$GGUF" || exit 3
PROBE=$(find "$B" -name muse_glimmer_q4_probe -type f | head -1)
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
# MUSE_Q2_PREFILL_OUTPUT=bf16: only the probe, fast route with BF16 product output (the BF16 engine's own
# hipBLASLt plans: BF16 in, BF16 out), at 512 and 1,925 ids by stage; no gates.
if [ -n "${MUSE_Q2_PREFILL_OUTPUT:-}" ]; then
  for n in 512 1925; do
    ids=$("$PY" -I -c "print(','.join(str(1000 + (i * 37) % 50000) for i in range($n)))")
    "$PROBE" --gguf "$GGUF" --ids "$ids" --taps none --greedy 1 --context 8192 --prefill fast \
      --fast-output "$MUSE_Q2_PREFILL_OUTPUT" --profile --out "$OUT/probe$n-fast-$MUSE_Q2_PREFILL_OUTPUT.safetensors" \
      > "$OUT/probe$n-fast-$MUSE_Q2_PREFILL_OUTPUT.log" 2>&1
    x=$?; echo "probe rc=$x" >> "$OUT/probe$n-fast-$MUSE_Q2_PREFILL_OUTPUT.log"; [ $x -eq 0 ] || rc=$x
  done
  exit $rc
fi
# shellcheck disable=SC2046
ct q4_prefill '^muse_glimmer\.gpu\.q4_prefill$' $(files_env) GUFO_MUSE_GLIMMER_Q4_REFERENCE="$REF" \
  GUFO_MUSE_GLIMMER_DUMP="$OUT/prefill-dump"; [ $CTRC -eq 0 ] || rc=$CTRC
IDS=$("$PY" -I -c 'print(",".join(str(1000 + (i * 37) % 50000) for i in range(1925)))')
# S1: the exact route at 512 ids by stage (all new options off), then the fast route at 512
IDS512=$("$PY" -I -c 'print(",".join(str(1000 + (i * 37) % 50000) for i in range(512)))')
for r in exact fast; do
  "$PROBE" --gguf "$GGUF" --ids "$IDS512" --taps none --greedy 1 --context 8192 --prefill "$r" --profile \
    --out "$OUT/probe512-$r.safetensors" > "$OUT/probe512-$r.log" 2>&1
  x=$?; echo "probe rc=$x" >> "$OUT/probe512-$r.log"; [ $x -eq 0 ] || rc=$x
done
for spec in "exact 1024" "fast 1024" "fast 2048"; do
  set -- $spec
  "$PROBE" --gguf "$GGUF" --ids "$IDS" --taps none --greedy 2 --context 8192 --prefill "$1" --fast-chunk "$2" \
    --profile --out "$OUT/probe-$1-$2.safetensors" > "$OUT/probe-$1-$2.log" 2>&1
  r=$?; echo "probe rc=$r" >> "$OUT/probe-$1-$2.log"; [ $r -eq 0 ] || rc=$r
done
[ -e "$OUT/overlap" ] && echo "overlap: speed figures are not clean" >> "$OUT/speed-note.txt"
exit $rc
