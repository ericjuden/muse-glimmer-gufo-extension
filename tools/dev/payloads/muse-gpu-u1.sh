#!/usr/bin/env bash
# U1 steps 2-4 in one lane acquisition, so a busy lane is queued for once instead of three times:
#   tiny   muse-gpu-tiny.sh (G1-G7); a failure ends the job here (kernel or graph error, fix first)
#   parity muse-gpu-parity.sh when the v1 capture exists (exit 3 "not ready" otherwise; not a pass)
#   serve  muse-gpu-serve.sh (needs MUSE_MODULES=<store dir from sdk-install.sh>)
# Each step writes into its own subdirectory of $1; $1/rc.txt lists each step's rc and seconds.
# Exit: the first non-zero rc among tiny, parity (3 = not ready is not counted) and serve.
# kit: max_s 4200, need_GiB 60 (text engine 56.8 GB claim at context 8192, plus the host process).
set -uo pipefail
OUT=${1:?out dir}
P=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/tiny" "$OUT/parity" "$OUT/serve"
step() { # name payload
  local t0 rc
  t0=$(date +%s)
  bash --noprofile --norc "$P/$2" "$OUT/$1"
  rc=$?
  echo "$1 rc=$rc seconds=$(($(date +%s) - t0))" >> "$OUT/rc.txt"
  return $rc
}
step tiny muse-gpu-tiny.sh || exit $?
final=0
step parity muse-gpu-parity.sh
rc=$?
[ $rc -ne 0 ] && [ $rc -ne 3 ] && final=$rc
step serve muse-gpu-serve.sh
rc=$?
[ $final -eq 0 ] && final=$rc
exit $final
