#!/usr/bin/env bash
# muse-q4 step 2: gate K1 (tiny K-quant model against the FP32 capture), G-inv (appends of 1, 5, 16
# rows give the bits of single-token appends), truncate, the DraftHost checks, then gpu.dflash_tiny
# (the device drafter against its CPU reference, and D1 on the tiny pair). Needs no weights.
# kit: max_s 300, need_GiB 4. $1 = kit output dir.
#   runtime-test --allow-gpu /dev/dri/renderD128 -- env WAIT=3600 MUSE_LIBRARY=<library> bash --noprofile --norc \
#     $KIT/gpu_job.sh muse-q4-tiny $KIT/payloads/muse-q4-tiny.sh 300 4
set -uo pipefail
OUT=${1:?out dir}
. "$(dirname "$0")/_q4.inc"
record_env "$OUT"
rc=0
ct q4_tiny '^muse_glimmer\.gpu\.q4_tiny$';     [ $CTRC -eq 0 ] || rc=$CTRC
ct dflash_tiny '^muse_glimmer\.gpu\.dflash_tiny$'; [ $CTRC -eq 0 ] || rc=$CTRC
exit $rc
