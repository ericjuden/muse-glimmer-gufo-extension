#!/usr/bin/env bash
# U1 steps 2-5 in one lane acquisition, so a busy lane is queued for once instead of four times:
#   tiny   muse-gpu-tiny.sh (G1-G7); a failure ends the job here (kernel or graph error, fix first)
#   parity muse-gpu-parity.sh when the v1 capture exists (exit 3 "not ready" otherwise; not a pass)
#   bisect only when parity ran and failed: muse-gpu-bisect.sh on MUSE_BISECT_CASE (default
#          lens-eiffel, a case whose capture holds the residual of every layer)
#   vision only when parity passed: muse-gpu-vision.sh (vision_tiny, V1/V2, V3)
#   serve  muse-gpu-serve.sh (needs MUSE_MODULES=<store dir from sdk-install.sh>); adds the image
#          request (MUSE_IMAGE, the 448 x 448 reference image) only when vision passed
# Each step writes into its own subdirectory of $1; $1/rc.txt lists each step's rc and seconds.
# Exit: the first non-zero rc among tiny, parity (3 = not ready is not counted) and serve.
# kit: max_s 4200, need_GiB 60 (text engine 56.8 GB claim at context 8192, the tower 3.8 GB more
# once an image arrives, plus the host process).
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
step tiny muse-gpu-tiny.sh || exit $?
final=0
step parity muse-gpu-parity.sh
prc=$?
[ $prc -ne 0 ] && [ $prc -ne 3 ] && final=$prc
vrc=9
if [ $prc -ne 0 ] && [ $prc -ne 3 ]; then
  MUSE_CASE=${MUSE_BISECT_CASE:-lens-eiffel} step bisect muse-gpu-bisect.sh
elif [ $prc -eq 0 ]; then
  step vision muse-gpu-vision.sh
  vrc=$?
fi
if [ $vrc -eq 0 ]; then
  MUSE_IMAGE=${MUSE_IMAGE:-$EXT/tests/fixtures/reference/synthetic-448.png} step serve muse-gpu-serve.sh
else
  step serve muse-gpu-serve.sh
fi
rc=$?
[ $final -eq 0 ] && final=$rc
exit $final
