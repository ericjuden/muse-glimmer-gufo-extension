#!/usr/bin/env bash
# muse-q2 step 2: load smoke, then for the file QUANT=q4|q5|q6: the parity dump and Q-T4 (gpu.q4_parity
# --ref-dir the llama.cpp capture of the same file), compare_reference.py --gates L-T2,L-T3 (the gates),
# T5 reported beside them (L-T5, not gated), and D1 (gpu.dflash: drafted ids equal undrafted ids, 8 prompts
# x 64 tokens at maxima 4 and 15; D2 is printed, not gated, for q5 and q6).
# Needs $REF/DONE (q4v1, q5v1, q6v1; package M2 makes q5v1 and q6v1) and the official tokenizer directory.
# kit: max_s 2400, need_GiB 22 (q4), 28 (q5), 32 (q6): engine plus drafter claim plus margin.
#   QUANT=q5 MUSE_LIBRARY=<library> ... gpu_job.sh muse-q2-parity $KIT/payloads/muse-q2-parity.sh 2400 28
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q2.inc"
record_env "$OUT"
need "$REF/DONE" "$GGUF" "$DFLASH" "$MODEL/tokenizer.json" || exit 3
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
# MUSE_Q2_D1_ONLY=1 runs step 4 alone (D1 after a default flip; nothing else is repeated).
if [ "${MUSE_Q2_D1_ONLY:-}" = 1 ]; then
  TEST=$(find "$B" -name muse_glimmer_gpu_dflash_test -type f | head -1)
  d2=report; [ "$QUANT" = q4 ] && d2=gate
  GUFO_MUSE_GLIMMER_GGUF_FILE="$GGUF" GUFO_MUSE_GLIMMER_DFLASH="$DFLASH" GUFO_MUSE_GLIMMER_TOKENIZER="$MODEL" \
    "$TEST" --ref-dir "$REF" --d2 "$d2" --narrow "${MUSE_Q2_NARROW:-off}" > "$OUT/d1.log" 2>&1
  r=$?; echo "gpu.dflash rc=$r" >> "$OUT/d1.log"; [ $r -eq 77 ] && r=4
  # MUSE_Q2_ADAPTIVE=1: D1 with adaptive drafting, then its drafted table (the adaptive flip rule's inputs)
  if [ "${MUSE_Q2_ADAPTIVE:-}" = 1 ]; then
    for mode in d1 bench; do
      extra=(); [ $mode = bench ] && extra=(--bench)
      GUFO_MUSE_GLIMMER_GGUF_FILE="$GGUF" GUFO_MUSE_GLIMMER_DFLASH="$DFLASH" GUFO_MUSE_GLIMMER_TOKENIZER="$MODEL" \
        "$TEST" --ref-dir "$REF" --d2 report --adaptive --narrow "${MUSE_Q2_NARROW:-off}" "${extra[@]}" \
        > "$OUT/$mode-adaptive.log" 2>&1
      a=$?; echo "gpu.dflash rc=$a" >> "$OUT/$mode-adaptive.log"; [ $a -eq 77 ] && a=4; [ $r -eq 0 ] && r=$a
    done
  fi
  exit $r
fi
# 1. load smoke: the claim is printed before any allocation; load time, memory before and after.
PROBE=$(find "$B" -name muse_glimmer_q4_probe -type f | head -1)
"$PROBE" --gguf "$GGUF" --ids 200000,9906,11 --taps none --greedy 8 --out "$OUT/smoke.safetensors" > "$OUT/probe-smoke.log" 2>&1
prc=$?; echo "probe rc=$prc" >> "$OUT/probe-smoke.log"; [ $prc -eq 0 ] || rc=$prc
# 2. parity dump and Q-T4.
# shellcheck disable=SC2046
ct q4_parity '^muse_glimmer\.gpu\.q4_parity$' $(files_env) GUFO_MUSE_GLIMMER_Q4_REFERENCE="$REF" \
  GUFO_MUSE_GLIMMER_DUMP="$OUT/parity-dump.safetensors"; [ $CTRC -eq 0 ] || rc=$CTRC
# 3. scoring (CPU, short). The gates are L-T2 and L-T3; T5 (L-T5) and the drift against the BF16 capture are
#    reported and never change rc.
if [ -f "$OUT/parity-dump.safetensors" ]; then
  "$PY" -I "$EXT/tools/compare_reference.py" --reference "$REF" --device "$OUT/parity-dump.safetensors" \
    --gates L-T2,L-T3 --report "$OUT/report.json" > "$OUT/compare.log" 2>&1
  crc=$?; echo "compare rc=$crc" >> "$OUT/compare.log"
  [ $rc -eq 0 ] && rc=$crc
  drift=(); [ -f "$V1/DONE" ] && drift=(--drift-vs v1 --v1 "$V1")
  "$PY" -I "$EXT/tools/compare_reference.py" --reference "$REF" --device "$OUT/parity-dump.safetensors" \
    --gates T5 "${drift[@]}" --report "$OUT/report-l-t5.json" > "$OUT/compare-l-t5.log" 2>&1
  echo "compare (information) rc=$?" >> "$OUT/compare-l-t5.log"
else
  echo "no parity dump: the gates did not run" >> "$OUT/not-ready.txt"; [ $rc -eq 0 ] && rc=4
fi
# 4. D1 (and the D2 figure, reported). MUSE_Q2_SKIP_D1=1 skips it. MUSE_Q2_NARROW=off|on|both picks the
#    narrow launch widths (0.4.0; default off, the 0.3.0 route; muse-q2-narrow.sh decides the flip).
if [ "${MUSE_Q2_SKIP_D1:-}" != 1 ]; then
  TEST=$(find "$B" -name muse_glimmer_gpu_dflash_test -type f | head -1)
  d2=report; [ "$QUANT" = q4 ] && d2=gate
  GUFO_MUSE_GLIMMER_GGUF_FILE="$GGUF" GUFO_MUSE_GLIMMER_DFLASH="$DFLASH" GUFO_MUSE_GLIMMER_TOKENIZER="$MODEL" \
    "$TEST" --ref-dir "$REF" --d2 "$d2" --narrow "${MUSE_Q2_NARROW:-off}" > "$OUT/d1.log" 2>&1
  r=$?; echo "gpu.dflash rc=$r" >> "$OUT/d1.log"; [ $r -eq 77 ] && r=4; [ $r -eq 0 ] || rc=$r
fi
# 5. (0.4.0) device against the exact CPU run of this file, every layer (rule G of tools/bisect_layers.py):
#    when $W/muse-q4.ref/<quant>layers/exact.DONE exists (muse-q2-bisect-exact.sh with MUSE_BISECT_GGUF),
#    the probe dumps all 52 layers of its cases with an FP32 K/V cache (the exact run keeps K/V unrounded)
#    and tools/device_exact.py prints the distances. Reported; it never changes rc.
XL=$W/muse-q4.ref/${QUANT}layers
if [ -f "$XL/exact.DONE" ]; then
  PROBE=$(find "$B" -name muse_glimmer_q4_probe -type f | head -1)
  xc=(); for c in $(sed -n 's/^cases: //p' "$XL/exact.DONE"); do xc+=(--case "$c"); done
  "$PROBE" --gguf "$GGUF" --ids-file "$REF/capture.safetensors" "${xc[@]}" --taps all --tap-layers all --kv f32 \
    --context 1024 --out "$OUT/taps-all-kvf32.safetensors" > "$OUT/probe-taps-all.log" 2>&1
  echo "probe rc=$?" >> "$OUT/probe-taps-all.log"
  [ -f "$OUT/taps-all-kvf32.safetensors" ] && "$PY" -I "$EXT/tools/device_exact.py" --exact "$XL/exact.safetensors" \
    --device "$OUT/taps-all-kvf32.safetensors" --report "$OUT/device-exact.json" > "$OUT/device-exact.txt" 2>&1
  rm -f "$OUT/taps-all-kvf32.safetensors"
fi
[ -e "$OUT/overlap" ] && echo "overlap: speed figures in the logs are not clean" >> "$OUT/speed-note.txt"
exit $rc
