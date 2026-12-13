#!/usr/bin/env bash
# muse-q4 step 3: load figures (probe: claimed and measured device memory, load time), gate K2 on the
# real file (gpu.q4_kernels), the parity dump and Q-T4 (gpu.q4_parity), then compare_reference.py for
# Q-T2, Q-T3, Q-T5 and the drift report against the BF16 capture v1 (information only).
# Needs the q4v1 capture ($REF/DONE). kit: max_s 1500, need_GiB 22 (claim 16.3 GB at context 8192).
#   ... gpu_job.sh muse-q4-parity $KIT/payloads/muse-q4-parity.sh 1500 22
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q4.inc"
record_env "$OUT"
need "$REF/DONE" "$GGUF/Muse-Glimmer-30B-UD-Q4_K_XL.gguf" || exit 3
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
# 1. load smoke: the claim is printed before any allocation; load time, memory before and after.
PROBE=$(find "$B" -name muse_glimmer_q4_probe -type f | head -1)
"$PROBE" --gguf "$GGUF" --ids 200000,9906,11 --taps none --greedy 8 --out "$OUT/smoke.safetensors" > "$OUT/probe-smoke.log" 2>&1
prc=$?; echo "probe rc=$prc" >> "$OUT/probe-smoke.log"; [ $prc -eq 0 ] || rc=$prc
# 2. K2 (and the optional-route bit columns).
#    MUSE_Q4_SKIP_K2=1 skips it on a rerun whose kernels did not change (say so in the docs).
if [ "${MUSE_Q4_SKIP_K2:-}" != 1 ]; then
  ct q4_kernels '^muse_glimmer\.gpu\.q4_kernels$' GUFO_MUSE_GLIMMER_GGUF="$GGUF"; [ $CTRC -eq 0 ] || rc=$CTRC
fi
# 3. parity dump and Q-T4.
ct q4_parity '^muse_glimmer\.gpu\.q4_parity$' GUFO_MUSE_GLIMMER_GGUF="$GGUF" GUFO_MUSE_GLIMMER_Q4_REFERENCE="$REF" \
  GUFO_MUSE_GLIMMER_DUMP="$OUT/parity-dump.safetensors"; [ $CTRC -eq 0 ] || rc=$CTRC
# 4. scoring (CPU, but short): Q-T2, Q-T3, Q-T5 and the drift report.
if [ -f "$OUT/parity-dump.safetensors" ]; then
  drift=(); [ -f "$V1/DONE" ] && drift=(--drift-vs v1 --v1 "$V1")
  "$PY" -I "$EXT/tools/compare_reference.py" --reference "$REF" --device "$OUT/parity-dump.safetensors" \
    --gates Q-T2,Q-T3,Q-T5 "${drift[@]}" --report "$OUT/report.json" > "$OUT/compare.log" 2>&1
  crc=$?; echo "compare rc=$crc" >> "$OUT/compare.log"
  [ $rc -eq 0 ] && rc=$crc
fi
# 5. optional: the same dump against an earlier one, tensor by tensor and bit for bit
#    (MUSE_Q4_PREV_DUMP=<earlier parity-dump.safetensors>, e.g. the run before a decode-route change).
if [ -n "${MUSE_Q4_PREV_DUMP:-}" ] && [ -f "$OUT/parity-dump.safetensors" ]; then
  "$PY" -I - "$MUSE_Q4_PREV_DUMP" "$OUT/parity-dump.safetensors" > "$OUT/same-as-previous.txt" 2>&1 <<'PYEOF'
import json, struct, sys
def load(p):
    b = open(p, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8 + n])
    return {k: b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]] for k, v in h.items() if k != "__metadata__"}
a, b = load(sys.argv[1]), load(sys.argv[2])
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
print("tensors compared:", len(set(a) | set(b)))
print("bit-identical" if not diff else "DIFFER: " + ", ".join(diff))
PYEOF
fi
# 6. optional diagnostic (MUSE_Q4_DIAG_Q8K=1): the parity run again with every projection input rounded
#    through llama.cpp's Q8_K activation format, scored the same way. Information only: it does not change rc.
if [ "${MUSE_Q4_DIAG_Q8K:-}" = 1 ]; then
  ct q4_parity_q8k '^muse_glimmer\.gpu\.q4_parity$' GUFO_MUSE_GLIMMER_GGUF="$GGUF" GUFO_MUSE_GLIMMER_Q4_REFERENCE="$REF" \
    GUFO_MUSE_GLIMMER_DUMP="$OUT/parity-dump-q8k.safetensors" GUFO_MUSE_GLIMMER_Q4_EMULATE_Q8K=1
  if [ -f "$OUT/parity-dump-q8k.safetensors" ]; then
    "$PY" -I "$EXT/tools/compare_reference.py" --reference "$REF" --device "$OUT/parity-dump-q8k.safetensors" \
      --gates Q-T2,Q-T3,Q-T5 --report "$OUT/report-q8k.json" > "$OUT/compare-q8k.log" 2>&1
    echo "compare rc=$?" >> "$OUT/compare-q8k.log"
  fi
fi
exit $rc
