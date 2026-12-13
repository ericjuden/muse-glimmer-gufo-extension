#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Markdown ladder table of the quantized Muse-Glimmer-30B files from the outputs of muse-q2-ladder.

  python3 -I tools/ladder_table.py [--q4 DIR] [--q5 DIR] [--q6 DIR] [--llama 11.65,6.70,7.30]

DIR is the kit output directory of one `muse-q2-ladder` job (QUANT=q4, q5 or q6). A file without a
directory, or a figure the directory does not hold, prints "not run". Nothing is estimated.

Read from each directory:
  probe-decode128.log   "load: X s total", "case probe: ...; N greedy in Z s (R tok/s)" (single-row GEMV,
                        no drafter), "device memory: ... measured B"
  probe-prefill512.log  "case probe: 512 tokens prefill X s (R tok/s)"
  bench.log             gpu.dflash --bench rows: prose and toolcall at draft maxima 0, 3, 4, 8, 15
  gtt_peak.txt          "<epoch> <bytes>", the peak GTT of the job
  overlap, speed-note.txt  the other lane was busy: the speeds are marked "(overlap)"
The llama.cpp decode figures are the article's, in the order q4, q5, q6 (tokens/s; --llama changes them).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MAXIMA = (0, 3, 4, 8, 15)
FILES = {"q4": ("UD-Q4_K_XL", 15_878_222_368), "q5": ("UD-Q5_K_XL", 21_789_618_976),
         "q6": ("UD-Q6_K_XL", 26_265_362_976)}
NOT_RUN = "not run"


def read(directory: Path | None, name: str) -> str | None:
    if directory is None:
        return None
    path = directory / name
    return path.read_text(errors="replace") if path.is_file() else None


def probe_case(text: str | None, tokens: int | None = None):
    """(prefill_s, prefill_tok_s, greedy_n, decode_s, decode_tok_s) of the first `case` line."""
    if not text:
        return None
    pattern = re.compile(r"case \S+: (\d+) tokens prefill ([\d.]+) s \(([\d.]+) tok/s\); (\d+) greedy in ([\d.]+) s \(([\d.]+) tok/s\)")
    for match in pattern.finditer(text):
        if tokens is None or int(match.group(1)) == tokens:
            n, prefill_s, prefill_rate, greedy, decode_s, decode_rate = match.groups()
            return float(prefill_s), float(prefill_rate), int(greedy), float(decode_s), float(decode_rate)
    return None


def bench_rows(text: str | None):
    """{(prompt, max): (tokens_per_s, accepted_per_round, ids_equal)} from gpu.dflash --bench."""
    if not text:
        return {}
    pattern = re.compile(r"^\s+(\w+)\s+max\s+(\d+):\s+\d+ tokens,\s+([\d.]+) tokens/s .*?\(([\d.]+) per round\).*?ids (equal to max 0|DIFFERENT from max 0)", re.M)
    return {(m.group(1), int(m.group(2))): (float(m.group(3)), float(m.group(4)), m.group(5).startswith("equal"))
            for m in pattern.finditer(text)}


def gb(value: float) -> str:
    return f"{value:.2f}"


def collect(directory: Path | None) -> dict:
    out = {"dir": directory}
    decode_log = read(directory, "probe-decode128.log")
    prefill_log = read(directory, "probe-prefill512.log")
    load = re.search(r"load: ([\d.]+) s total", decode_log or "")
    out["load_s"] = float(load.group(1)) if load else None
    case = probe_case(decode_log)
    out["decode_tok_s"] = case[4] if case else None
    pre = probe_case(prefill_log, 512)
    out["prefill_tok_s"] = pre[1] if pre else None
    out["bench"] = bench_rows(read(directory, "bench.log"))
    peak = read(directory, "gtt_peak.txt")
    out["gtt_gb"] = int(peak.split()[1]) / 1e9 if peak and len(peak.split()) >= 2 else None
    out["overlap"] = directory is not None and ((directory / "overlap").exists() or (directory / "speed-note.txt").exists())
    return out


def cell(value, fmt="{:.2f}", overlap=False):
    if value is None:
        return NOT_RUN
    return fmt.format(value) + (" (overlap)" if overlap else "")


def table(dirs: dict[str, Path | None], llama: list[float]) -> str:
    data = {q: collect(dirs.get(q)) for q in FILES}
    lines = ["| Quant | File size (GB) | llama.cpp decode (tok/s, article) | Load (s) | Decode, no drafter, GEMV (tok/s) | Prefill 512 (tok/s) | Peak GTT (GB) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for q, (name, size) in FILES.items():
        d = data[q]
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            name, gb(size / 1e9), f"{llama[list(FILES).index(q)]:.2f}", cell(d["load_s"], "{:.1f}"),
            cell(d["decode_tok_s"], overlap=d["overlap"]), cell(d["prefill_tok_s"], "{:.1f}", d["overlap"]),
            cell(d["gtt_gb"], "{:.1f}")))
    for prompt in ("prose", "toolcall"):
        lines += ["", f"Drafted decode, {prompt} (tokens/s; accepted draft tokens per round in brackets), draft maximum:", "",
                  "| Quant | " + " | ".join(f"max {m}" for m in MAXIMA) + " |", "| --- | " + " | ".join("---:" for _ in MAXIMA) + " |"]
        for q, (name, _) in FILES.items():
            d = data[q]
            cells = []
            for m in MAXIMA:
                row = d["bench"].get((prompt, m))
                if row is None:
                    cells.append(NOT_RUN)
                else:
                    text = f"{row[0]:.2f}" + (f" ({row[1]:.2f})" if m else "")
                    cells.append(text + ("" if row[2] else " IDS DIFFER") + (" (overlap)" if d["overlap"] else ""))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for q in FILES:
        parser.add_argument(f"--{q}", type=Path, help=f"muse-q2-ladder output directory of the {q} file")
    parser.add_argument("--llama", default="11.65,6.70,7.30", help="llama.cpp decode tok/s for q4,q5,q6 (the article's)")
    args = parser.parse_args()
    llama = [float(v) for v in args.llama.split(",")]
    if len(llama) != 3:
        sys.exit("--llama takes three numbers: q4,q5,q6")
    sys.stdout.write(table({q: getattr(args, q) for q in FILES}, llama))
    return 0


if __name__ == "__main__":
    sys.exit(main())
