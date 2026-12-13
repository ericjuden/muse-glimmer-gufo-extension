#!/usr/bin/env bash
# muse-q2 step 4: `gufo serve llm` on loopback from an SDK-route module install, for the file QUANT=q4|q5|q6:
# tools/serving_check.py with the drafter off (0), then at the maxima in MUSE_Q2_DRAFTS (default "4") compared
# with the undrafted greedy texts (non-stream, stream, stop sequence, context-limit error, tool-prompt request),
# and one `gufo prompt`. MUSE_Q2_SERVE_BENCH=1 adds tools/bench_decode.py (maxima 0,3,4,8,15). MUSE_IMAGE=<png>
# adds the image request of serving_check (the tower is loaded on the first image: +4 GiB).
# The module must be installed first: W=<work root> NAME=muse-q2-ladder sh tools/dev/sdk-install.sh prints the
# store directory; pass it as MUSE_MODULES=<that dir> (it holds home/ and store/).
# kit: max_s 1800, need_GiB 27 (q4), 33 (q5), 37 (q6): the ladder figure plus 5 for an image. $1 = kit output dir.
#   QUANT=q5 MUSE_LIBRARY=<library> MUSE_MODULES=<dir> ... gpu_job.sh muse-q2-serve $KIT/payloads/muse-q2-serve.sh 1800 33
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q2.inc"
M=${MUSE_MODULES:-$(ls -dt "$W"/muse-q2-ladder.modules-* 2>/dev/null | head -1)}
GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
[ -d "$M/store" ] || { echo "no module store in '$M'" | tee "$OUT/not-ready.txt"; exit 3; }
need "$GGUF" "$DFLASH" "$MMPROJ" "$MODEL/tokenizer.json" || exit 3
record_env "$OUT"
cp "$M/store/installed.json" "$OUT/" 2>/dev/null || true
port() { "$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'; }
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
image=(); [ -n "${MUSE_IMAGE:-}" ] && image=(--image "$MUSE_IMAGE")
# The main file's directory holds the one file; the drafter and projector are passed by option.
common=(--gufo-bin "$GUFO" --extensions-dir "$M/store" --model-dir "$GGUF_DIR" --tokenizer-dir "$MODEL"
        --draft-model "$DFLASH" --mmproj "$MMPROJ" --model "$MODEL_ID" --context "${MUSE_CTX:-8192}")
# draft off first: its receipt is the reference text of the others
HOME=$M/home "$PY" -I "$EXT/tools/serving_check.py" "${common[@]}" --draft-max 0 --max-tokens 64 --port "$(port)" \
  "${image[@]}" --out "$OUT/serving-d0" > "$OUT/serving-d0.log" 2>&1
r=$?; echo "serving_check d0 rc=$r" >> "$OUT/serving-d0.log"; [ $r -eq 0 ] || rc=$r
for d in ${MUSE_Q2_DRAFTS:-4}; do
  HOME=$M/home "$PY" -I "$EXT/tools/serving_check.py" "${common[@]}" --draft-max "$d" --max-tokens 64 --port "$(port)" \
    --compare-with "$OUT/serving-d0/receipt.json" --out "$OUT/serving-d$d" > "$OUT/serving-d$d.log" 2>&1
  r=$?; echo "serving_check d$d rc=$r" >> "$OUT/serving-d$d.log"; [ $r -eq 0 ] || rc=$r
done
if [ "${MUSE_Q2_SERVE_BENCH:-}" = 1 ]; then
  "$PY" -I - "$EXT/tools/reference/prompts_draft.json" "$OUT/bench-prompts.json" <<'PYEOF'
import json, sys
src = json.load(open(sys.argv[1]))
out = []
for p in src["draft_prompts"]:
    msgs = [dict(m) for m in p["messages"]]
    if p.get("tools"):
        text = "\n\nTools you can call (JSON):\n" + json.dumps(p["tools"])
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] += text
        else:
            msgs.insert(0, {"role": "system", "content": text.strip()})
    out.append({"name": p["name"], "messages": msgs})
json.dump(out, open(sys.argv[2], "w"), indent=1)
PYEOF
  HOME=$M/home "$PY" -I "$EXT/tools/bench_decode.py" --prompts "$OUT/bench-prompts.json" --out "$OUT/bench" \
    --gufo-bin "$GUFO" --extensions-dir "$M/store" --model-dir "$GGUF_DIR" --tokenizer-dir "$MODEL" \
    --draft-model "$DFLASH" --mmproj "$MMPROJ" --model "$MODEL_ID" --draft-maxes 0,3,4,8,15 --max-tokens 256 \
    --context "${MUSE_CTX:-8192}" --port "$(port)" > "$OUT/bench.log" 2>&1
  r=$?; echo "bench_decode rc=$r" >> "$OUT/bench.log"; [ $r -eq 0 ] || rc=$r
fi
# gufo prompt, once, with the drafter at its default length
HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store "$GUFO" prompt --model "$GGUF_DIR" --muse-tokenizer "$MODEL" \
  --muse-dflash "$DFLASH" --muse-mmproj "$MMPROJ" -p "Name three rivers in Europe." > "$OUT/gufo-prompt.log" 2>&1
r=$?; echo "gufo prompt rc=$r" >> "$OUT/gufo-prompt.log"; [ $r -eq 0 ] || rc=$r
exit $rc
