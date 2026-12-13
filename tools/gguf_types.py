#!/usr/bin/env python3
"""Tensor-type table of a GGUF file, read from the header alone (no tensor data).

usage: gguf_types.py FILE [--title TEXT]

Prints a markdown table: tensor name pattern (layer number replaced by `N`), storage
type, count, and the stored bytes; then the per-type totals. Exit 1 when the file holds
a type other than F32, Q4_K, Q5_K, Q6_K or Q8_0 (the types the engine accepts).
"""
import argparse
import collections
import re
import struct
import sys

NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
         9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
         15: "Q8_K", 30: "BF16"}
# type -> (elements per block, bytes per block)
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 30: (1, 2)}
ACCEPTED = {"F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))


def read_string(f):
    (n,) = read(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, kind):
    if kind == 8:
        read_string(f)
    elif kind == 9:
        (inner,) = read(f, "I")
        (n,) = read(f, "Q")
        if inner == 8:
            for _ in range(n):
                read_string(f)
        else:
            f.seek(SCALAR[inner] * n, 1)
    else:
        f.seek(SCALAR[kind], 1)


def census(path):
    rows = collections.OrderedDict()
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        (_version,) = read(f, "I")
        (tensors,) = read(f, "Q")
        (pairs,) = read(f, "Q")
        for _ in range(pairs):
            read_string(f)
            (kind,) = read(f, "I")
            skip_value(f, kind)
        for _ in range(tensors):
            name = read_string(f)
            (nd,) = read(f, "I")
            dims = read(f, "Q" * nd)
            (kind,) = read(f, "I")
            read(f, "Q")
            elements = 1
            for d in dims:
                elements *= d
            per, size = BLOCK.get(kind, (0, 0))
            stored = elements // per * size if per else 0
            pattern = re.sub(r"\.\d+\.", ".N.", name)
            key = (pattern, NAMES.get(kind, f"type{kind}"))
            count, total = rows.get(key, (0, 0))
            rows[key] = (count + 1, total + stored)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()
    rows = census(args.file)
    name = args.file.rsplit("/", 1)[-1]
    print(f"# {args.title or name}: tensor types\n")
    print(f"Read from the header of `{name}` by `tools/gguf_types.py`; no tensor data is read.\n")
    print("| Name pattern | Type | Count | Stored bytes |")
    print("| --- | --- | ---: | ---: |")
    for (pattern, kind), (count, total) in rows.items():
        print(f"| `{pattern}` | {kind} | {count} | {total:,} |")
    totals = collections.OrderedDict()
    for (_, kind), (count, total) in rows.items():
        c, t = totals.get(kind, (0, 0))
        totals[kind] = (c + count, t + total)
    print("\n| Type | Tensors | Stored bytes |")
    print("| --- | ---: | ---: |")
    for kind in sorted(totals):
        print(f"| {kind} | {totals[kind][0]} | {totals[kind][1]:,} |")
    print(f"| all | {sum(c for c, _ in totals.values())} | {sum(t for _, t in totals.values()):,} |")
    odd = sorted(k for k in totals if k not in ACCEPTED)
    if odd:
        print(f"\nTypes the engine does not accept: {', '.join(odd)}. This file is left out.")
        sys.exit(1)


if __name__ == "__main__":
    main()
