#!/usr/bin/env bash
# U1 step 3, on failure only: one probe job dumping all 52 taps for one prompt (case from the capture),
# to bisect the first layer over 5e-2. Env MUSE_CASE (default the first chat case in the capture).
# kit: max_s 1800, need_GiB 70. $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
record_env "$OUT"
[ -f "$REF/DONE" ] || { echo "no $REF/DONE" | tee "$OUT/not-ready.txt"; exit 3; }
args=(--model "$MODEL" --ids-file "$REF/capture.safetensors" --taps all --tap-layers all --logits last
      --greedy 0 --out "$OUT/probe-all-taps.safetensors")
[ -n "${MUSE_CASE:-}" ] && args+=(--case "$MUSE_CASE")
start_gtt "$OUT"; trap 'kill $SAMP 2>/dev/null' EXIT
"$B"/muse_glimmer_probe "${args[@]}" > "$OUT/probe.log" 2>&1 || { rc=$?; echo "probe rc=$rc" >> "$OUT/probe.log"; exit $rc; }
echo "probe rc=0" >> "$OUT/probe.log"
echo "compare the dump's taps.<case> to the capture's resid tensors layer by layer (docs/HARDWARE.md, tap bisect)" > "$OUT/next.txt"
