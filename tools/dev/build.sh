#!/bin/sh
# In-tree configure + build of every manifest target (or the named targets) on
# the compute host, under the build lock (one build at a time), 32 GiB memory
# cap, 24 jobs. Run from the staged tree on the compute host:
#   W=<work root> sh tools/dev/build.sh [target ...]
# Needs: the nix profile $SDK_ROOT/checked-profile and the crates fetched into
# $MUSE_CARGO_HOME (docs/RECIPES.md, "Prepare the crates").
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/compute-host-env.sh"
cd "$W"
exec flock -w 3600 "$LOCKS/build.lock" \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop "$SDK_ROOT/checked-profile" --command \
  env JOBS="${JOBS:-24}" MUSE_CARGO_HOME="$MUSE_CARGO_HOME" SDK_ROOT="$SDK_ROOT" \
  bash "$HERE/build-inner.sh" "$EXT" "$B" "$@"
