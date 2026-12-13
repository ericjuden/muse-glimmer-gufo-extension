#!/usr/bin/env bash
# U1 third device job, after the runner fix: one lane acquisition with
#   vision muse-gpu-vision.sh (vision_tiny, V1/V2 with the device features dumped for the FP32
#          calibration, V3)
#   serve  muse-gpu-serve.sh with the image request (the 448 x 448 reference image); needs
#          MUSE_MODULES=<store dir from sdk-install.sh>
# Each step writes into its own subdirectory of $1; $1/rc.txt lists each step's rc and seconds.
# Exit: serve's rc, else vision's.
# kit: max_s 2400, need_GiB 60 (text engine 56.8 GB claim, the tower 3.8 GB more on the first image).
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
step vision muse-gpu-vision.sh
vrc=$?
MUSE_IMAGE=${MUSE_IMAGE:-$EXT/tests/fixtures/reference/synthetic-448.png} step serve muse-gpu-serve.sh
src=$?
[ $src -ne 0 ] && exit $src
exit $vrc
