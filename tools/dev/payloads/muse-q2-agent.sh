#!/usr/bin/env bash
# muse-q2 reuse step (S5): prefix reuse on the device for the file QUANT=q4|q5|q6.
#   1. gpu.q4_reuse: gate R-1 at engine level on the tiny file and on the real file
#      (GUFO_MUSE_GLIMMER_GGUF_FILE), exact prefill route.
#   2. tools/agent_turn.py against `gufo serve llm` from an SDK-route module install, once per setting in
#      MUSE_Q2_AGENT_SETTINGS (default "exact:15"; the full matrix is "exact:0 exact:15 fast:0 fast:15",
#      <prefill>:<draft maximum>): turn 1 cold, turn 2 with the prefix kept, then --fresh-compare (a restarted
#      server given turn 2 directly). R-1 served is a hard gate in exact mode; fast is reported only, and needs
#      the --muse-prefill option (package M3): skip it with MUSE_Q2_AGENT_SETTINGS when the tree has none.
# The module must be installed first: W=<work root> NAME=<tree> sh tools/dev/sdk-install.sh prints the store
# directory; pass it as MUSE_MODULES=<that dir> (it holds home/ and store/).
# kit: max_s 1800 (about 600 per server load and run; two loads per setting), need_GiB 28 for q4 (22 + the
# drafter's second state), 34 for q5, 38 for q6. $1 = kit output dir.
#   QUANT=q5 MUSE_LIBRARY=<library> MUSE_MODULES=<dir> ... gpu_job.sh muse-q2-agent $KIT/payloads/muse-q2-agent.sh 1800 34
set -uo pipefail
OUT=${1:?out dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
EXT=${MUSE_EXT:-$W/muse-q2-reuse}
B=${MUSE_BUILD:-$W/muse-q2-reuse.build}
LIB=${MUSE_LIBRARY:?set MUSE_LIBRARY to the directory that holds the model folders}
QUANT=${QUANT:?set QUANT to q4, q5 or q6}
case $QUANT in
  q4) FILE_NAME=Muse-Glimmer-30B-UD-Q4_K_XL.gguf; MODEL_ID=muse-glimmer-30b-ud-q4-k-xl ;;
  q5) FILE_NAME=Muse-Glimmer-30B-UD-Q5_K_XL.gguf; MODEL_ID=muse-glimmer-30b-ud-q5-k-xl ;;
  q6) FILE_NAME=Muse-Glimmer-30B-UD-Q6_K_XL.gguf; MODEL_ID=muse-glimmer-30b-ud-q6-k-xl ;;
  *) echo "QUANT must be q4, q5 or q6 (got '$QUANT')" >&2; exit 3 ;;
esac
GGUF_DIR=$LIB/gufoext-muse-glimmer-30b-unsloth-$QUANT
GGUF=$GGUF_DIR/$FILE_NAME
DFLASH=$LIB/gufoext-muse-glimmer-30b-unsloth-q4/dflash-kquant.gguf
MODEL=$LIB/gufoext-muse-glimmer-30b
SDK=$W/sdk
PY=${MUSE_PY:-$W/venv/python/bin/python3}
M=${MUSE_MODULES:-$(ls -dt "$W"/muse-q2-reuse.modules-* 2>/dev/null | head -1)}
GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
for f in "$GGUF" "$DFLASH" "$MODEL/tokenizer.json" "$M/store"; do
  [ -e "$f" ] || { echo "missing: $f" | tee -a "$OUT/not-ready.txt"; exit 3; }
done
cp "$EXT/staged-head.txt" "$OUT/" 2>/dev/null || true
{ ls -l /dev/kfd /dev/dri; env | grep -E '^(HIP|ROCR|CUDA|HSA)_' || true; uname -r; echo "QUANT=$QUANT"; echo "file=$GGUF"; } > "$OUT/devices.txt" 2>&1
rc=0

# 1. R-1 at engine level (exact route): tiny file and the real file; exit 77 is a skip, not a pass
TEST=$(find "$B" -name muse_glimmer_gpu_q4_reuse_test -type f | head -1)
GUFO_MUSE_GLIMMER_GGUF_FILE="$GGUF" "$TEST" "$EXT/tests/fixtures/tiny" > "$OUT/gpu-q4-reuse.log" 2>&1
r=$?; echo "gpu.q4_reuse rc=$r" >> "$OUT/gpu-q4-reuse.log"
[ $r -eq 77 ] && r=4
[ $r -eq 0 ] || rc=$r

# 2. served, per setting
port() { "$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'; }
for setting in ${MUSE_Q2_AGENT_SETTINGS:-exact:15}; do
  prefill=${setting%%:*}; draft=${setting##*:}
  HOME=$M/home "$PY" -I "$EXT/tools/agent_turn.py" --gufo-bin "$GUFO" --extensions-dir "$M/store" \
    --model-dir "$GGUF_DIR" --tokenizer-dir "$MODEL" --draft-model "$DFLASH" --model "$MODEL_ID" \
    --context "${MUSE_CTX:-8192}" --prefill "$prefill" --draft-max "$draft" --max-tokens 128 \
    --tokenizer-json "$MODEL/tokenizer.json" --fresh-compare --warmup --port "$(port)" \
    --out "$OUT/agent-$prefill-d$draft" > "$OUT/agent-$prefill-d$draft.log" 2>&1
  r=$?; echo "agent_turn $setting rc=$r" >> "$OUT/agent-$prefill-d$draft.log"; [ $r -eq 0 ] || rc=$r
done
exit $rc
