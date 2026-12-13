#!/usr/bin/env bash
# U1 step 3, on failure only: one probe job dumping all 52 taps for one prompt (case from the capture),
# to bisect the first layer over 5e-2. Env MUSE_CASE: space-separated cases (default the two lens cases).
# kit: max_s 1800, need_GiB 60. $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
record_env "$OUT"
[ -f "$REF/DONE" ] || { echo "no $REF/DONE" | tee "$OUT/not-ready.txt"; exit 3; }
args=(--model "$MODEL" --ids-file "$REF/capture.safetensors" --taps all --tap-layers all --logits last
      --greedy 0 --out "$OUT/probe-all-taps.safetensors")
# Default: the two lens cases, the only ones whose capture holds every layer (resid.<case>).
for c in ${MUSE_CASE:-lens-eiffel lens-code}; do args+=(--case "$c"); done
# The in-tree build puts the extension targets under extensions/build/muse_glimmer/build.
PROBE=${MUSE_PROBE:-$B/extensions/build/muse_glimmer/build/muse_glimmer_probe}
[ -x "$PROBE" ] || { echo "no probe binary at $PROBE" | tee "$OUT/not-ready.txt"; exit 3; }
start_gtt "$OUT"; trap 'kill $SAMP 2>/dev/null' EXIT
"$PROBE" "${args[@]}" > "$OUT/probe.log" 2>&1 || { rc=$?; echo "probe rc=$rc" >> "$OUT/probe.log"; exit $rc; }
echo "probe rc=0" >> "$OUT/probe.log"
echo "python3 -I tools/bisect_taps.py --reference <capture dir> --device $OUT/probe-all-taps.safetensors" > "$OUT/next.txt"
