#!/usr/bin/env bash
# Muse-Glimmer variant: SDK_ROOT and MUSE_CARGO_HOME come from the environment;
# the tokenizer crates come from MUSE_CARGO_HOME (cargo fetch --locked).
# In-tree (integrated) build of this extension against the Gufo checkout in
# $SDK_ROOT/gufo-src (v0.41.0). The extension SDK builds no tests; this route does.
#
# Adapted from the unlimited-svg extension helper of the same name, which
# follows the `checked` derivation: its $cmakeFlags plus what its preConfigure
# adds (the HIP standard libraries flag, ccache).
#
# Run it inside the cached `checked` development shell:
#   nix develop $SDK_ROOT/checked-profile --command \
#     bash tools/dev/intree.sh SUBCOMMAND ...
#
#   configure EXT_DIR BUILD_DIR [cmake args...]
#   build     EXT_DIR BUILD_DIR [targets...]  default: every target named in
#             EXT_DIR/extension.json that this configuration defines;
#             parallelism ${JOBS:-16}
#   targets   EXT_DIR                         print extension.json's targets
#
# EXT_DIR and BUILD_DIR must be absolute. The Gufo checkout is shared and
# read-only; each agent uses its own BUILD_DIR. C and C++ objects share one
# ccache (HIP objects are not cached on Linux; cmake/CompilerCache.cmake).
set -euo pipefail

ROOT=${SDK_ROOT:?set SDK_ROOT to the SDK work directory (see docs/RECIPES.md)}
GUFO_SRC=$ROOT/gufo-src
# The ccache the checked derivation's preConfigure names.
CCACHE_BIN=${CCACHE_BIN:-/nix/store/j0yrxqvaka4xky3xca88jbnwzbp42lil-ccache-4.14.1/bin/ccache}

die() { echo "intree.sh: $*" >&2; exit 2; }

[ -n "${cmakeFlags:-}" ] || die "not inside the checked dev shell (no \$cmakeFlags)"
[ $# -ge 2 ] || die "usage: intree.sh configure|build EXT_DIR BUILD_DIR [...] | targets EXT_DIR"

cmd=$1
EXT=$2
case "$EXT" in /*) ;; *) die "EXT_DIR must be absolute: $EXT" ;; esac
[ -f "$EXT/extension.json" ] || die "no $EXT/extension.json"

manifest_targets() {
  python3 -I -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["targets"]))' \
    "$EXT/extension.json"
}

if [ "$cmd" = targets ]; then
  manifest_targets
  exit 0
fi

[ $# -ge 3 ] || die "usage: intree.sh $cmd EXT_DIR BUILD_DIR"
B=$3
shift 3
case "$B" in /*) ;; *) die "BUILD_DIR must be absolute: $B" ;; esac

# Private HOME and Cargo config per build directory (the checked
# preConfigure writes the same config.toml under $TMPDIR).
export HOME=$B/home
export CARGO_HOME=${MUSE_CARGO_HOME:?set MUSE_CARGO_HOME to a directory prepared with cargo fetch --locked}
mkdir -p "$HOME" "$CARGO_HOME"

# Shared compiler cache, settings as in the checked preConfigure (no
# world-writable umask: only this user builds here).
export CCACHE_DIR=$ROOT/ccache
export CCACHE_COMPILERCHECK=content
export CCACHE_MAXSIZE=6G
export CCACHE_NOHASHDIR=true
mkdir -p "$CCACHE_DIR"

peak() {
  local cg
  cg=$(cut -d: -f3 /proc/self/cgroup)
  if [ -r "/sys/fs/cgroup$cg/memory.peak" ]; then
    echo "intree.sh: cgroup $cg memory.peak=$(cat "/sys/fs/cgroup$cg/memory.peak") bytes"
  fi
}

case "$cmd" in
configure)
  echo "intree.sh: gufo $(git -C "$GUFO_SRC" rev-parse HEAD) ext $EXT build $B"
  echo "intree.sh: cmake=$(command -v cmake) ($(cmake --version | head -1))"
  # shellcheck disable=SC2086  # $cmakeFlags is a word list by design
  cmake -S "$GUFO_SRC" -B "$B" $cmakeFlags \
    "-DCMAKE_HIP_STANDARD_LIBRARIES=-lstdc++ -lm" \
    "-DGUFO_CCACHE_PROGRAM=$CCACHE_BIN" \
    "-DGUFO_SDK_INSTALL_DIR=$B/outputs/sdk/lib/gufo/sdk" \
    "-DGUFO_EXTENSION_DIRS=$EXT" \
    "$@"
  ;;
build)
  if [ $# -gt 0 ]; then
    wanted="$*"
  else
    wanted=$(manifest_targets)
  fi
  targets=""
  for t in $wanted; do
    if ninja -C "$B" -t query "$t" >/dev/null 2>&1; then
      targets="$targets $t"
    else
      echo "intree.sh: skipping $t (not defined by this configuration)" >&2
    fi
  done
  [ -n "$targets" ] || die "no buildable targets"
  echo "intree.sh: building$targets with -j${JOBS:-16}"
  start=$(date +%s)
  status=0
  # shellcheck disable=SC2086
  cmake --build "$B" --parallel "${JOBS:-16}" --target $targets || status=$?
  echo "intree.sh: build status=$status in $(( $(date +%s) - start )) s"
  "$CCACHE_BIN" --show-stats 2>/dev/null | grep -E 'Hits|Misses|Cache size' || true
  peak
  exit "$status"
  ;;
*)
  die "unknown subcommand: $cmd"
  ;;
esac
