# Sourced by the muse-*.sh payloads (stage this file next to them in <kit>/payloads).
# Layout is derived from the payload's own location: <kit> is <work root>/gpu-kit.
# Variables a caller may override: MUSE_EXT (staged source), MUSE_BUILD, MUSE_LIBRARY.
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
EXT=${MUSE_EXT:-$W/muse-glimmer-gufo-extension}
B=${MUSE_BUILD:-$W/muse-glimmer-gufo-extension.build}
LIB=${MUSE_LIBRARY:?set MUSE_LIBRARY to the directory that holds the model folders}
MODEL=$LIB/gufoext-muse-glimmer-30b
LENS=$LIB/gufoext-muse-glimmer-30b-jacobian-lens
REF=$W/muse-glimmer-gufo-extension.ref/v1
SDK=$W/sdk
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
# ctest exits 0 when a test skips itself (exit 77). A device step that skipped did not run:
# turn that into exit 4 so it is never read as a pass.
skipped() { grep -qE 'Skipped|\*\*\*Skipped|Not Run|No tests were found' "$1"; }
