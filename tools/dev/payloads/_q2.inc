# Sourced by the muse-q2-*.sh payloads (stage this file next to them in <kit>/payloads).
# QUANT=q4|q5|q6 picks the file; nothing here assumes Q4. Paths come only from W (the work root: the
# parent of the kit) and MUSE_LIBRARY (the directory that holds the model folders). Nothing is written
# or linked under a weights directory. Overrides: MUSE_EXT (staged source, default $W/muse-q2-ladder),
# MUSE_BUILD (default $W/muse-q2-ladder.build).
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
EXT=${MUSE_EXT:-$W/muse-q2-ladder}
B=${MUSE_BUILD:-$W/muse-q2-ladder.build}
LIB=${MUSE_LIBRARY:?set MUSE_LIBRARY to the directory that holds the model folders}
QUANT=${QUANT:?set QUANT to q4, q5 or q6}
case $QUANT in
  q4) FILE_NAME=Muse-Glimmer-30B-UD-Q4_K_XL.gguf; MODEL_ID=muse-glimmer-30b-ud-q4-k-xl; NEED_GIB=22 ;;
  q5) FILE_NAME=Muse-Glimmer-30B-UD-Q5_K_XL.gguf; MODEL_ID=muse-glimmer-30b-ud-q5-k-xl; NEED_GIB=28 ;;
  q6) FILE_NAME=Muse-Glimmer-30B-UD-Q6_K_XL.gguf; MODEL_ID=muse-glimmer-30b-ud-q6-k-xl; NEED_GIB=32 ;;
  *) echo "QUANT must be q4, q5 or q6 (got '$QUANT')" >&2; exit 3 ;;
esac
GGUF_DIR=$LIB/gufoext-muse-glimmer-30b-unsloth-$QUANT   # the main file (q5 and q6: that file only)
GGUF=$GGUF_DIR/$FILE_NAME                               # GUFO_MUSE_GLIMMER_GGUF_FILE
Q4_DIR=$LIB/gufoext-muse-glimmer-30b-unsloth-q4         # drafter and projector, the same for all three
DFLASH=$Q4_DIR/dflash-kquant.gguf                       # GUFO_MUSE_GLIMMER_DFLASH
MMPROJ=$Q4_DIR/mmproj-kquant.gguf                       # GUFO_MUSE_GLIMMER_MMPROJ
MODEL=$LIB/gufoext-muse-glimmer-30b                     # official files: tokenizer, vision weights
REF=${MUSE_REF:-$W/muse-q4.ref/${QUANT}v1}              # llama.cpp capture of this file (DONE marker)
REF_Q4=$W/muse-q4.ref/q4v1                              # prompts of the speed tables (same chat template)
V1=$W/muse-glimmer-gufo-extension.ref/v1                # BF16 capture, drift report only
SDK=$W/sdk
PY=${MUSE_PY:-$W/venv/python/bin/python3}
CTEST=${CTEST:-$(command -v ctest || true)}
if [ -z "$CTEST" ]; then
  # ctest is not on a bare kit PATH: take it from the checked profile's cmake.
  CTEST=$(ls -d /nix/store/*-cmake-*/bin/ctest 2>/dev/null | tail -1)
fi
record_env() {
  cp "$EXT/staged-head.txt" "$1/" 2>/dev/null || true
  { ls -l /dev/kfd /dev/dri; env | grep -E '^(HIP|ROCR|CUDA|HSA)_' || true; uname -r; echo "QUANT=$QUANT"; echo "file=$GGUF"; } > "$1/devices.txt" 2>&1
}
# Peak GTT sampler: writes "<epoch> <bytes>" once a second to $1/gtt.tsv; stop with stop_gtt.
start_gtt() {
  GTT=$(ls /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1)
  ( while sleep 1; do echo "$(date +%s) $(cat "$GTT")"; done > "$1/gtt.tsv" ) & SAMP=$!
}
stop_gtt() { kill "$SAMP" 2>/dev/null; sort -k2 -n "$1/gtt.tsv" | tail -1 > "$1/gtt_peak.txt"; }
# ctest exits 0 when a test skips itself (exit 77). A device step that skipped did not run:
# turn that into exit 4 so it is never read as a pass.
skipped() { grep -qE 'Skipped|\*\*\*Skipped|Not Run|No tests were found' "$1"; }
# need: refuse to start (exit 3) when an input is missing.
need() { for f in "$@"; do [ -e "$f" ] || { echo "missing: $f" | tee -a "$OUT/not-ready.txt"; return 3; }; done; }
# ct NAME REGEX [ENV=VALUE ...]: one ctest run into $OUT/ctest-NAME.log; sets CTRC (4 when skipped).
ct() {
  local name=$1 re=$2; shift 2
  env "$@" "$CTEST" --test-dir "$B" -R "$re" --output-on-failure -V > "$OUT/ctest-$name.log" 2>&1
  CTRC=$?
  echo "ctest rc=$CTRC" >> "$OUT/ctest-$name.log"
  if [ $CTRC -eq 0 ] && skipped "$OUT/ctest-$name.log"; then echo "test skipped, not run" >> "$OUT/ctest-$name.log"; CTRC=4; fi
  cp "$B/Testing/Temporary/LastTest.log" "$OUT/LastTest-$name.log" 2>/dev/null || true
}
# The three file variables every test of this family reads.
files_env() { echo GUFO_MUSE_GLIMMER_GGUF_FILE="$GGUF" GUFO_MUSE_GLIMMER_DFLASH="$DFLASH" GUFO_MUSE_GLIMMER_MMPROJ="$MMPROJ"; }
