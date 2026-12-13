#!/usr/bin/env bash
# muse-q2 by-URL smoke (filing): from the module installed by URL from the tagged public commit into an empty
# store (MUSE_MODULES=<dir holding home/ and store/>), `gufo serve llm` for the file QUANT=q4|q5|q6 with the
# drafter at 4 and tools/serving_check.py (drafted requests; greedy texts compared with MUSE_COMPARE, the
# receipt of the SDK-route serve job at the same draft maximum). The install itself runs before the job
# (docs/RELEASING.md); this step only serves from it.
# kit: max_s 900, need_GiB 22 (q4), 28 (q5), 32 (q6). $1 = kit output dir.
#   QUANT=q5 MUSE_LIBRARY=<library> MUSE_MODULES=<dir> ... gpu_job.sh muse-q2-url-smoke $KIT/payloads/muse-q2-url-smoke.sh 900 28
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q2.inc"
M=${MUSE_MODULES:?set MUSE_MODULES to the by-URL install dir}
GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
[ -f "$M/store/installed.json" ] || { echo "no module store in '$M'" | tee "$OUT/not-ready.txt"; exit 3; }
need "$GGUF" "$DFLASH" "$MMPROJ" "$MODEL/tokenizer.json" || exit 3
record_env "$OUT"
cp "$M/store/installed.json" "$OUT/"
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
PORT=$("$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
cmp=(); [ -n "${MUSE_COMPARE:-}" ] && cmp=(--compare-with "$MUSE_COMPARE")
HOME=$M/home "$PY" -I "$EXT/tools/serving_check.py" --gufo-bin "$GUFO" --extensions-dir "$M/store" \
  --model-dir "$GGUF_DIR" --tokenizer-dir "$MODEL" --draft-model "$DFLASH" --mmproj "$MMPROJ" --draft-max 4 \
  --model "$MODEL_ID" --context 8192 --max-tokens 64 --port "$PORT" "${cmp[@]}" \
  --out "$OUT/serving-url-d4" > "$OUT/serving-url-d4.log" 2>&1
rc=$?; echo "serving_check url d4 rc=$rc" >> "$OUT/serving-url-d4.log"
exit $rc
