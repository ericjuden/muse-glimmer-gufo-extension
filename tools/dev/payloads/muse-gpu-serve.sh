#!/usr/bin/env bash
# U1 step 4 (and step 5's image request when MUSE_IMAGE is set): `gufo serve llm` on loopback from an
# SDK-route module install, tools/serving_check.py (non-stream, stream, stop, context-limit error,
# serves after refusal; one image request with MUSE_IMAGE=<png>), peak GTT and RSS, load time.
# The module must be installed first: W=<work root> sh tools/dev/sdk-install.sh prints the store dir;
# pass it as MUSE_MODULES=<that dir> (it holds home/ and store/).
# kit: max_s 1500, need_GiB 60 (64 with an image; measured GTT peak 57.2 GB text). $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
M=${MUSE_MODULES:-$(ls -dt "$W"/muse-glimmer-gufo-extension.modules-* 2>/dev/null | head -1)}
PY=${MUSE_PY:-$W/venv/python/bin/python3}
GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
[ -d "$M/store" ] || { echo "no module store in '$M'" | tee "$OUT/not-ready.txt"; exit 3; }
record_env "$OUT"
cp "$M/store/installed.json" "$OUT/" 2>/dev/null || true
img=()
[ -n "${MUSE_IMAGE:-}" ] && img=(--image "$MUSE_IMAGE")
PORT=$("$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
start_gtt "$OUT"; trap 'kill $SAMP 2>/dev/null' EXIT
HOME=$M/home "$PY" -I "$EXT/tools/serving_check.py" --gufo-bin "$GUFO" --extensions-dir "$M/store" \
  --model-dir "$MODEL" --context "${MUSE_CTX:-8192}" --max-tokens 64 --port "$PORT" "${img[@]}" \
  --out "$OUT/serving" > "$OUT/serving_check.log" 2>&1
rc=$?
echo "serving_check rc=$rc" >> "$OUT/serving_check.log"
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
exit $rc
