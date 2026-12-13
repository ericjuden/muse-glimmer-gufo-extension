#!/bin/bash
# Runs inside the nix profile and the build lock; see build.sh.
set -eu
EXT=$1; B=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
# CMAKE_ARGS is word-split on purpose (extra -D options, e.g. -DMUSE_GLIMMER_IMAGE_INPUT=OFF).
# shellcheck disable=SC2086
bash "$HERE/intree.sh" configure "$EXT" "$B" ${CMAKE_ARGS:-}
bash "$HERE/intree.sh" build "$EXT" "$B" "$@"
