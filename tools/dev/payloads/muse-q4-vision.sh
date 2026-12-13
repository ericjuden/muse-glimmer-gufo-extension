#!/usr/bin/env bash
# muse-q4 step 7: gate V-Q. gpu.q4_vision stage A (mmproj-tower features against the official-tower
# features, relative L2 <= 0.1) and stage B (16 greedy ids through the quantized engine with the features
# as embedding overrides, against llama.cpp's with the same projector, or the first difference at
# reference margin < 0.5); then one image chat request through the served path (the 448 x 448 image).
# Only after steps 3 to 6 passed. kit: max_s 900, need_GiB 26. $1 = kit output dir.
# Stage B needs the capture to hold ids.image, greedy.image and a margin (docs/RECIPES.md, "Q4"); the q4v1
# capture holds none, so stage B reports "not run" and V-Q is the served request compared by text (vq-text.json).
#   ... gpu_job.sh muse-q4-vision $KIT/payloads/muse-q4-vision.sh 900 26
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q4.inc"
record_env "$OUT"
need "$REF/DONE" "$GGUF/mmproj-kquant.gguf" "$MODEL/model.safetensors.index.json" || exit 3
start_gtt "$OUT"; trap 'stop_gtt "$OUT"' EXIT
rc=0
ct q4_vision '^muse_glimmer\.gpu\.q4_vision$' GUFO_MUSE_GLIMMER_GGUF="$GGUF" GUFO_MUSE_GLIMMER_MODEL="$MODEL" \
  GUFO_MUSE_GLIMMER_Q4_REFERENCE="$REF"; [ $CTRC -eq 0 ] || rc=$CTRC
# one image chat request through the served path, when a module store is given
M=${MUSE_MODULES:-}
if [ -n "$M" ] && [ -d "$M/store" ]; then
  GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
  PORT=$("$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
  HOME=$M/home "$PY" -I "$EXT/tools/serving_check.py" --gufo-bin "$GUFO" --extensions-dir "$M/store" \
    --model-dir "$GGUF" --tokenizer-dir "$MODEL" --draft-model "$GGUF/dflash-kquant.gguf" --draft-max 4 --model muse-glimmer-30b-ud-q4-k-xl \
    --context "${MUSE_CTX:-8192}" --max-tokens 32 --port "$PORT" --image "$EXT/tests/fixtures/reference/synthetic-448.png" --image-text-first \
    --out "$OUT/serving-image" > "$OUT/serving-image.log" 2>&1
  r=$?; echo "serving_check image rc=$r" >> "$OUT/serving-image.log"; [ $r -eq 0 ] || rc=$r
  # V-Q by text: the served greedy answer against llama.cpp's 16 ids on the same image and question
  # (image_llama.json from llama-server b11719 CPU, same projector; it holds ids and text, no margins).
  if [ -f "$OUT/serving-image/receipt.json" ] && [ -f "$REF/image_llama.json" ]; then
    "$PY" -I - "$OUT/serving-image/receipt.json" "$REF/image_llama.json" > "$OUT/vq-text.json" 2>&1 <<'PYEOF'
import json, os, sys
served = json.load(open(sys.argv[1])).get("image", {})
llama = json.load(open(sys.argv[2]))
a, b = served.get("text", ""), llama.get("text", "")
common = len(os.path.commonprefix([a.lstrip(), b.lstrip()]))
print(json.dumps({"served_text": a, "llama_text_16_ids": b, "llama_ids": llama.get("tokens"),
                  "served_prompt_tokens": served.get("usage", {}).get("prompt_tokens"),
                  "llama_prompt_tokens": llama.get("usage", {}).get("prompt_tokens"),
                  "common_prefix_chars": common, "llama_text_chars": len(b.lstrip()),
                  "served_starts_with_llama_text": a.lstrip().startswith(b.lstrip())}, indent=1))
PYEOF
  fi
fi
exit $rc
