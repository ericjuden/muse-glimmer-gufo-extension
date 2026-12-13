#!/bin/sh
# SDK-route install (what a user runs) into an empty store and an empty HOME,
# with no GPU visible. Compiles the provider; runs nothing on a device.
#   W=<work root> sh tools/dev/sdk-install.sh
# Prints the store directory on the last line. Needs GUFO_BIN and GUFO_SDK_DIR
# (the gufo binary and its SDK; defaults under $SDK_ROOT).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/compute-host-env.sh"
M=${M:-$W/$NAME.modules-$(date +%s)}
GUFO_BIN=${GUFO_BIN:-$SDK_ROOT/gufo-0.41.0/bin/gufo}
GUFO_SDK_DIR=${GUFO_SDK_DIR:-$SDK_ROOT/gufo-0.41.0-sdk/lib/gufo/sdk}
mkdir -p "$M/home" "$M/store"
cd "$W"
flock -w 3600 "$LOCKS/build.lock" \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  "$RUNTIME_TEST" -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=24 \
  HOME="$M/home" CARGO_HOME="$MUSE_CARGO_HOME" \
  GUFO_SDK_DIR="$GUFO_SDK_DIR" GUFO_EXTENSIONS_DIR="$M/store" \
  "$GUFO_BIN" extension install "$EXT" --yes
echo "$M"
