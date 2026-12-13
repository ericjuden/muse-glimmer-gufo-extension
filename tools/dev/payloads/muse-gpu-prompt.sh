#!/usr/bin/env bash
# `gufo prompt` from an SDK-route module install, with Gufo's defaults (RAM prompt cache on, which
# `gufo prompt` cannot turn off): one chat-templated prompt, 24 tokens, --verbose for the speeds.
# MUSE_MODULES=<store dir from sdk-install.sh> (default: the newest).
# kit: max_s 600, need_GiB 60. $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_common.inc"
M=${MUSE_MODULES:-$(ls -dt "$W"/muse-glimmer-gufo-extension.modules-* 2>/dev/null | head -1)}
GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
[ -d "$M/store" ] || { echo "no module store in '$M'" | tee "$OUT/not-ready.txt"; exit 3; }
record_env "$OUT"
cp "$M/store/installed.json" "$OUT/" 2>/dev/null || true
start_gtt "$OUT"; trap 'kill $SAMP 2>/dev/null' EXIT
t0=$(date +%s)
HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store timeout 540 "$GUFO" prompt --model "$MODEL" \
  --max-tokens 24 --verbose -p "Name the capital of France in one word." \
  > "$OUT/prompt.stdout" 2> "$OUT/prompt.stderr"
rc=$?
echo "rc=$rc seconds=$(($(date +%s) - t0))" > "$OUT/prompt.rc"
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
exit $rc
