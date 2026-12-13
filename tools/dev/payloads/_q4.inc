# Sourced by the muse-q4-*.sh payloads (stage this file next to them in <kit>/payloads).
# Paths come only from W (the work root: the parent of the kit), LIB (MUSE_LIBRARY, the directory
# that holds the model folders) and MUSE_LIBRARY. Overrides: MUSE_EXT (staged source, default
# $W/muse-q4), MUSE_BUILD (default $W/muse-q4.build).
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
EXT=${MUSE_EXT:-$W/muse-q4}
B=${MUSE_BUILD:-$W/muse-q4.build}
LIB=${MUSE_LIBRARY:?set MUSE_LIBRARY to the directory that holds the model folders}
GGUF=$LIB/gufoext-muse-glimmer-30b-unsloth-q4       # main GGUF, drafter, projector
MODEL=$LIB/gufoext-muse-glimmer-30b                  # official files: tokenizer, vision weights
REF=$W/muse-q4.ref/q4v1                              # llama.cpp capture (DONE marker)
V1=$W/muse-glimmer-gufo-extension.ref/v1             # BF16 capture, drift report only
SDK=$W/sdk
PY=${MUSE_PY:-$W/venv/python/bin/python3}
CTEST=${CTEST:-$(command -v ctest || true)}
if [ -z "$CTEST" ]; then
  # ctest is not on a bare kit PATH: take it from the checked profile's cmake.
  CTEST=$(ls -d /nix/store/*-cmake-*/bin/ctest 2>/dev/null | tail -1)
fi
record_env() {
  cp "$EXT/staged-head.txt" "$1/" 2>/dev/null || true
  { ls -l /dev/kfd /dev/dri; env | grep -E '^(HIP|ROCR|CUDA|HSA)_' || true; uname -r; } > "$1/devices.txt" 2>&1
}
# Peak GTT sampler: writes "<epoch> <bytes>" once a second to $1/gtt.tsv; stop with kill $SAMP.
start_gtt() {
  GTT=$(ls /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1)
  ( while sleep 1; do echo "$(date +%s) $(cat "$GTT")"; done > "$1/gtt.tsv" ) & SAMP=$!
}
stop_gtt() { kill "$SAMP" 2>/dev/null; sort -k2 -n "$1/gtt.tsv" | tail -1 > "$1/gtt_peak.txt"; }
# ctest exits 0 when a test skips itself (exit 77). A device step that skipped did not run:
# turn that into exit 4 so it is never read as a pass.
skipped() { grep -qE 'Skipped|\*\*\*Skipped|Not Run|No tests were found' "$1"; }
# ready: refuse to start (exit 3) when an input is missing.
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
