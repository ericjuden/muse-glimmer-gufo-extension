#!/usr/bin/env bash
# muse-q2 step 3: the ladder row of the file QUANT=q4|q5|q6, on an idle host:
#   load time (probe), decode tokens/s without the drafter (single-row GEMV, 128 greedy tokens),
#   prefill at 512 tokens (tokens/s), the drafted table (gpu.dflash --bench: prose and tool turn at maxima
#   0, 3, 4, 8, 15, 256 tokens) and the peak GTT. tools/ladder_table.py turns the output directories of the
#   three files into the markdown table.
# The bench prompts are the rendered draft prompts of the q4v1 capture (the chat template is the same in
# all three files); bench mode never reads the capture's ids.
# MUSE_Q2_NARROW=off|on picks the launch widths of the drafted table (default off; set it to the shipped
# kNarrowRowsDefault so the table measures the shipped route: gpu.dflash --bench does not read that default).
# kit: max_s 1500, need_GiB 22 (q4), 28 (q5), 32 (q6). Rerun a job that has an `overlap` file.
#   QUANT=q6 MUSE_LIBRARY=<library> ... gpu_job.sh muse-q2-ladder $KIT/payloads/muse-q2-ladder.sh 1500 32
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q2.inc"
record_env "$OUT"
need "$GGUF" "$DFLASH" "$REF_Q4/draft_llama.json" "$REF_Q4/capture.safetensors" "$MODEL/tokenizer.json" || exit 3
PROBE=$(find "$B" -name muse_glimmer_q4_probe -type f | head -1)
TEST=$(find "$B" -name muse_glimmer_gpu_dflash_test -type f | head -1)
echo "$QUANT $FILE_NAME" > "$OUT/quant.txt"
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
IDS512=$("$PY" -I -c 'print(",".join(str(1000 + (i * 37) % 50000) for i in range(512)))')
rc=0
# load time and decode without the drafter (the default single-row GEMV route)
"$PROBE" --gguf "$GGUF" --ids 200000,9906,11,1219,374,264 --taps none --greedy 128 --context 8192 \
  --out "$OUT/decode128.safetensors" > "$OUT/probe-decode128.log" 2>&1
r=$?; echo "probe rc=$r" >> "$OUT/probe-decode128.log"; [ $r -eq 0 ] || rc=$r
# prefill at 512 tokens (exact route, the default)
"$PROBE" --gguf "$GGUF" --ids "$IDS512" --taps none --greedy 1 --context 8192 \
  --out "$OUT/prefill512.safetensors" > "$OUT/probe-prefill512.log" 2>&1
r=$?; echo "probe rc=$r" >> "$OUT/probe-prefill512.log"; [ $r -eq 0 ] || rc=$r
# the drafted table (prose and tool turn at maxima 0/3/4/8/15); D2 printed, not gated
GUFO_MUSE_GLIMMER_GGUF_FILE="$GGUF" GUFO_MUSE_GLIMMER_DFLASH="$DFLASH" GUFO_MUSE_GLIMMER_TOKENIZER="$MODEL" \
  "$TEST" --bench --narrow "${MUSE_Q2_NARROW:-off}" --ref-dir "$REF_Q4" > "$OUT/bench.log" 2>&1
r=$?; echo "gpu.dflash --bench rc=$r" >> "$OUT/bench.log"; [ $r -eq 77 ] && r=4; [ $r -eq 0 ] || rc=$r
if [ -e "$OUT/overlap" ] || [ -e "$OUT/../overlap" ]; then
  echo "overlap: the other lane was busy; rerun this step alone before quoting speeds" >> "$OUT/speed-note.txt"
fi
exit $rc
