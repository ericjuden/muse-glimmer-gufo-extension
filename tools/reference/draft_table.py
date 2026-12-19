#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check --bench --narrow on captures and reproduce the Strix Halo CSV."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import sys

from safetensors import safe_open


HEADER = ("run", "case", "max_draft", "tokens", "tokens_per_s", "prefill_s",
          "rounds", "proposed", "accepted", "single_steps", "prompt_tokens",
          "prompt_i32le_sha256", "output_i32le_sha256")
ROW = re.compile(
    r"\s*(prose|toolcall)\s+max\s+(\d+):\s+(\d+) tokens,\s+([0-9.]+) tokens/s "
    r"\(prefill ([0-9.]+) s\), rounds\s+(\d+), drafted\s+(\d+), "
    r"accepted\s+(\d+) \([0-9.]+ per round\), steps\s+(\d+), ids equal to max 0\s*"
)
PROMPTS = {"prose": 186, "toolcall": 944}


def digest(file, key, length):
    ids = file.get_tensor(key)
    if ids.dtype.name != "int32" or ids.shape != (length,):
        raise ValueError(f"{key} must contain {length} int32 token IDs")
    return hashlib.sha256(ids.astype("<i4", copy=False).tobytes()).hexdigest()


def read_run(log, prompts):
    rows = []
    remaining = set()
    with safe_open(log.with_suffix(".safetensors"), framework="np") as file:
        remaining.update(k for k in file.keys() if k.startswith("greedy.narrow."))
        for line in log.read_text().splitlines():
            if "tokens/s (prefill" not in line:
                continue
            match = ROW.fullmatch(line)
            if not match:
                raise ValueError(f"unrecognized result in {log}: {line}")
            case, width, count = match.group(1, 2, 3)
            key = f"greedy.narrow.{case}.{width}"
            if int(count) != 256 or key not in remaining:
                raise ValueError(f"incomplete, duplicate or missing result {log} {key}")
            remaining.remove(key)
            prompt = digest(file, f"ids.narrow.{case}", PROMPTS[case])
            if prompt != prompts.setdefault(case, prompt):
                raise ValueError(f"{log} uses different {case} prompt IDs")
            output = digest(file, key, 256)
            if output != digest(file, f"greedy.narrow.{case}.0", 256):
                raise ValueError(f"{log} {key} diverged from its undrafted control")
            rows.append((log.stem, *match.groups(), PROMPTS[case], prompt, output))
    if remaining or not rows:
        raise ValueError(f"missing timed results in {log}: {sorted(remaining)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path,
                        help="one .log per run, each beside its .safetensors dump")
    args = parser.parse_args()
    if len({log.stem for log in args.logs}) != len(args.logs):
        parser.error("use distinct log stems as run names")
    prompts = {}
    rows = []
    for log in args.logs:
        rows.extend(read_run(log, prompts))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
