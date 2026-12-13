#!/usr/bin/env bash
# U2 steps 3-4 in one lane acquisition, so a busy lane is queued for once instead of twice:
#   parity  muse-lens-parity.sh (gate L1 against the lens part of the v1 capture)
#   serve   muse-lens-serve.sh  (`gufo serve decision`, two POST /v1/systemone requests)
# Each step writes into its own subdirectory of $1; $1/rc.txt lists each step's rc and seconds.
# The serve step runs even when parity fails: its load time and memory are needed for the fix round.
# Exit: the first non-zero rc (parity first).
# kit: max_s 3000, need_GiB 62 (computed: text engine 56.0 GB at 2,048 positions, J 4.52 GB binary16,
# 0.23 GB scratch and row buffers = 56.6 GiB, plus the host process; model and lens files are mapped read-only).
set -uo pipefail
OUT=${1:?out dir}
P=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/parity" "$OUT/serve"
step() { # name payload
  local t0 rc
  t0=$(date +%s)
  bash --noprofile --norc "$P/$2" "$OUT/$1"
  rc=$?
  echo "$1 rc=$rc seconds=$(($(date +%s) - t0))" >> "$OUT/rc.txt"
  return $rc
}
final=0
step parity muse-lens-parity.sh
final=$?
step serve muse-lens-serve.sh
rc=$?
[ $final -eq 0 ] && final=$rc
exit $final
