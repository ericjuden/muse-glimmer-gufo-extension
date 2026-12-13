#!/usr/bin/env bash
# muse-q4 step 4, without the drafter: 128 greedy tokens after a short prompt (decode tokens/s after the
# first token), the prefill of a 512-token prompt, load time, peak GTT. Uses the probe on the engine alone.
# kit: max_s 900, need_GiB 22. Rerun alone when the kit wrote an `overlap` file. $1 = kit output dir.
#   ... gpu_job.sh muse-q4-speed $KIT/payloads/muse-q4-speed.sh 900 22
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q4.inc"
record_env "$OUT"
need "$GGUF/Muse-Glimmer-30B-UD-Q4_K_XL.gguf" || exit 3
PROBE=$(find "$B" -name muse_glimmer_q4_probe -type f | head -1)
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
# 512 ids: a fixed pattern of ordinary token ids (the speed does not depend on the text).
IDS512=$("$PY" -I -c 'print(",".join(str(1000 + (i * 37) % 50000) for i in range(512)))')
rc=0
# decode: a 6-token prompt and 128 greedy tokens (the probe prints prefill and decode timing per case)
"$PROBE" --gguf "$GGUF" --ids 200000,9906,11,1219,374,264 --taps none --greedy 128 --context 8192 \
  --out "$OUT/decode128.safetensors" > "$OUT/probe-decode128.log" 2>&1
r=$?; echo "probe rc=$r" >> "$OUT/probe-decode128.log"; [ $r -eq 0 ] || rc=$r
# prefill: 512 ids, one greedy token
"$PROBE" --gguf "$GGUF" --ids "$IDS512" --taps none --greedy 1 --context 8192 \
  --out "$OUT/prefill512.safetensors" > "$OUT/probe-prefill512.log" 2>&1
r=$?; echo "probe rc=$r" >> "$OUT/probe-prefill512.log"; [ $r -eq 0 ] || rc=$r
[ -e "$OUT/../overlap" ] || [ -e "$OUT/overlap" ] && echo "overlap: speed not clean" >> "$OUT/speed-note.txt"
exit $rc
