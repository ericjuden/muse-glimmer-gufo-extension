#!/usr/bin/env bash
# muse-q4 step 6: `gufo serve llm` on loopback from an SDK-route module install, with the drafter:
# tools/serving_check.py with draft off (0), then 4 and 15 compared with the undrafted greedy texts
# (non-stream, stream, stop sequence, context-limit error, tool-prompt request), tools/bench_decode.py
# (tokens/s and acceptance from usage.draft_tokens*), one `gufo prompt`, and a reasoning-effort request.
# The module must be installed first: W=<work root> NAME=muse-q4 sh tools/dev/sdk-install.sh prints the
# store directory; pass it as MUSE_MODULES=<that dir> (it holds home/ and store/).
# kit: max_s 1200, need_GiB 26 (18.1 GB claim plus the 3.84 GB tower on a first image). $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q4.inc"
M=${MUSE_MODULES:-$(ls -dt "$W"/muse-q4.modules-* 2>/dev/null | head -1)}
GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
[ -d "$M/store" ] || { echo "no module store in '$M'" | tee "$OUT/not-ready.txt"; exit 3; }
need "$GGUF/dflash-kquant.gguf" "$MODEL/tokenizer.json" || exit 3
record_env "$OUT"
cp "$M/store/installed.json" "$OUT/" 2>/dev/null || true
port() { "$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'; }
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
common=(--gufo-bin "$GUFO" --extensions-dir "$M/store" --model-dir "$GGUF" --tokenizer-dir "$MODEL"
        --draft-model "$GGUF/dflash-kquant.gguf" --model muse-glimmer-30b-ud-q4-k-xl --context "${MUSE_CTX:-8192}")
# draft off first: its receipt is the reference text of the other two
HOME=$M/home "$PY" -I "$EXT/tools/serving_check.py" "${common[@]}" --draft-max 0 --max-tokens 64 --port "$(port)" \
  --out "$OUT/serving-d0" > "$OUT/serving-d0.log" 2>&1
r=$?; echo "serving_check d0 rc=$r" >> "$OUT/serving-d0.log"; [ $r -eq 0 ] || rc=$r
for d in 4 15; do
  HOME=$M/home "$PY" -I "$EXT/tools/serving_check.py" "${common[@]}" --draft-max $d --max-tokens 64 --port "$(port)" \
    --compare-with "$OUT/serving-d0/receipt.json" --out "$OUT/serving-d$d" > "$OUT/serving-d$d.log" 2>&1
  r=$?; echo "serving_check d$d rc=$r" >> "$OUT/serving-d$d.log"; [ $r -eq 0 ] || rc=$r
done
# bench: prose and a tool-calling turn (the tool definitions go in the system text; the native field is refused)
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
  --gufo-bin "$GUFO" --extensions-dir "$M/store" --model-dir "$GGUF" --tokenizer-dir "$MODEL" \
  --draft-model "$GGUF/dflash-kquant.gguf" --draft-maxes 0,3,4,8,15 --max-tokens 256 --context "${MUSE_CTX:-8192}" \
  --port "$(port)" > "$OUT/bench.log" 2>&1
r=$?; echo "bench_decode rc=$r" >> "$OUT/bench.log"; [ $r -eq 0 ] || rc=$r
# gufo prompt, once, with the drafter at its default length
HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store "$GUFO" prompt --model "$GGUF" --muse-tokenizer "$MODEL" \
  --muse-dflash "$GGUF/dflash-kquant.gguf" -p "Name three rivers in Europe." > "$OUT/gufo-prompt.log" 2>&1
r=$?; echo "gufo prompt rc=$r" >> "$OUT/gufo-prompt.log"; [ $r -eq 0 ] || rc=$r
exit $rc
