#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# muse-q2 bisect, device half (hardware round; not run in the code round): the device engine's
# residual after each of the 52 layers on the q4v1 ids (muse_glimmer_q4_probe --taps all), the one-layer
# replay on the exact residuals, and tools/bisect_layers.py with the verdict. Needs q4layers/exact.DONE
# and q4layers/llama.DONE (payloads muse-q2-bisect-exact.sh and muse-q2-bisect-llama.sh).
# kit: max_s 900, need_GiB 22 (Q4 claim 16.3 GB at context 8192; the probe uses a small context here).
#   ... gpu_job.sh muse-q2-bisect $KIT/payloads/muse-q2-bisect.sh 900 22
# Variables: MUSE_BISECT_CASES (default: the cases of exact.safetensors)  MUSE_BISECT_REPLAY=all|LIST
# (default "all": 52 single-layer replays per case)  MUSE_BISECT_KV=f16|f32 (default f16, the shipped cache).
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q4.inc"
record_env "$OUT"
LAYERS=$W/muse-q4.ref/q4layers
need "$LAYERS/exact.DONE" "$LAYERS/llama.DONE" "$REF/DONE" "$GGUF/Muse-Glimmer-30B-UD-Q4_K_XL.gguf" || exit 3
PROBE=$(find "$B" -name muse_glimmer_q4_probe -type f | head -1)
[ -n "$PROBE" ] || { echo "missing: muse_glimmer_q4_probe" | tee -a "$OUT/not-ready.txt"; exit 3; }
CASES=${MUSE_BISECT_CASES:-$(sed -n 's/^cases: //p' "$LAYERS/exact.DONE")}
cargs=(); for c in $CASES; do cargs+=(--case "$c"); done
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
# 1. all 52 layers at every position, plus the one-layer replays from the exact residuals.
"$PROBE" --gguf "$GGUF" --ids-file "$REF/capture.safetensors" "${cargs[@]}" --taps all --tap-layers all \
  --kv "${MUSE_BISECT_KV:-f16}" --context 1024 --replay-in "$LAYERS/exact.safetensors" \
  --replay-layers "${MUSE_BISECT_REPLAY:-all}" --out "$OUT/dump.safetensors" > "$OUT/probe.log" 2>&1
prc=$?; echo "probe rc=$prc" >> "$OUT/probe.log"; [ $prc -eq 0 ] || rc=$prc
# 2. scoring on the CPU: the verdict by the rule fixed in tools/bisect_layers.py.
if [ -f "$OUT/dump.safetensors" ]; then
  for rows in last all; do
    "$PY" -I "$EXT/tools/bisect_layers.py" --exact "$LAYERS/exact.safetensors" --llama "$LAYERS/llama.safetensors" \
      --device "$OUT/dump.safetensors" --replay "$OUT/dump.safetensors" --bf16 "$V1" --rows "$rows" \
      --prior-three-way "$EXT/docs/artifacts/q4-taps-three-way.json" --report "$OUT/bisect-$rows.json" > "$OUT/bisect-$rows.txt" 2>&1
    echo "bisect $rows rc=$?" >> "$OUT/bisect-$rows.txt"
  done
  # f32 K/V llama.cpp capture, when the CPU job made it: exact-to-llama again against it.
  if [ -f "$LAYERS/llama-kvf32.safetensors" ]; then
    "$PY" -I "$EXT/tools/bisect_layers.py" --exact "$LAYERS/exact.safetensors" --llama "$LAYERS/llama-kvf32.safetensors" \
      --device "$OUT/dump.safetensors" --bf16 "$V1" --report "$OUT/bisect-kvf32.json" > "$OUT/bisect-kvf32.txt" 2>&1
  fi
fi
exit $rc
