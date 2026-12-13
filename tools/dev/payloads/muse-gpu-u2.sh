#!/usr/bin/env bash
# U1 second device job, after muse-gpu-u1 (tiny and parity ran there): one lane acquisition with
#   bisect muse-gpu-bisect.sh: every layer's residual for the cases whose capture holds every layer
#          (MUSE_CASE, default both lens cases), to read T5's depth curve (tools/bisect_taps.py)
#   vision muse-gpu-vision.sh (vision_tiny, V1/V2, V3)
#   serve  muse-gpu-serve.sh with the image request (the 448 x 448 reference image) when vision
#          passed, text only otherwise (needs MUSE_MODULES=<store dir from sdk-install.sh>)
# Each step writes into its own subdirectory of $1; $1/rc.txt lists each step's rc and seconds.
# Exit: serve's rc, else vision's, else bisect's.
# kit: max_s 3000, need_GiB 60 (text engine 56.8 GB claim, the tower 3.8 GB more on the first image).
set -uo pipefail
OUT=${1:?out dir}
P=$(cd "$(dirname "$0")" && pwd)
. "$P/_common.inc"
step() { # name payload
  local t0 rc
  mkdir -p "$OUT/$1"
  t0=$(date +%s)
  bash --noprofile --norc "$P/$2" "$OUT/$1"
  rc=$?
  echo "$1 rc=$rc seconds=$(($(date +%s) - t0))" >> "$OUT/rc.txt"
  return $rc
}
step bisect muse-gpu-bisect.sh
brc=$?
step vision muse-gpu-vision.sh
vrc=$?
if [ $vrc -eq 0 ]; then
  MUSE_IMAGE=${MUSE_IMAGE:-$EXT/tests/fixtures/reference/synthetic-448.png} step serve muse-gpu-serve.sh
else
  step serve muse-gpu-serve.sh
fi
src=$?
[ $src -ne 0 ] && exit $src
[ $vrc -ne 0 ] && exit $vrc
exit $brc
