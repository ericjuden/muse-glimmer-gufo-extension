#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sample native Muse Glimmer 1.5 INT4 groups and compare to Q4_K GGUF."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convert_int4 import FILES, source  # noqa: E402
from gguf_types import read, read_string, skip_value  # noqa: E402


def mapping(path):
    with path.open("rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if hasattr(mmap, "MADV_RANDOM"):
        data.madvise(mmap.MADV_RANDOM)
    return data


def native(directory, draft):
    tensors = {}
    files = ["model.safetensors"] if draft else [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 4)]
    for file in files:
        data = mapping(directory / file)
        size, = read(data, "Q")
        for key, spec in json.loads(data.read(size)).items():
            if key.endswith(("_packed", "_offset", "_scale")) or (
                    not draft and key.endswith("norm.weight")):
                dtype = {"U8": "u1", "F16": "<f2", "BF16": "<u2"}[spec["dtype"]]
                start = 8 + size + spec["data_offsets"][0]
                tensors[key] = np.ndarray(spec["shape"], dtype, buffer=data, offset=start)
    return tensors


def gguf(path):
    data = mapping(path)
    if data.read(4) != b"GGUF" or read(data, "I") != (3,):
        raise ValueError(f"{path}: expected GGUFv3")
    count, pairs = read(data, "QQ")
    for _ in range(pairs):
        read_string(data)
        skip_value(data, read(data, "I")[0])
    table, norms = {}, {}
    for _ in range(count):
        name = read_string(data)
        dims = read(data, "Q" * read(data, "I")[0])
        kind, offset = read(data, "I")[0], read(data, "Q")[0]
        if kind == 12:
            width, rows = dims
            table[name] = (rows, width // 256, offset)
        elif kind == 0 and name.endswith("norm.weight"):
            norms[name] = (dims, offset)
    start = (data.tell() + 31) & ~31
    matrices = {key: np.ndarray((n, k, 144), "u1", buffer=data, offset=start + offset)
                for key, (n, k, offset) in table.items()}
    return matrices, {key: np.ndarray(dims, "<f4", buffer=data, offset=start + offset)
                      for key, (dims, offset) in norms.items()}


def bf16(x):
    bits = x.view("<u4")
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def check_norms(tensors, path, norms):
    if len(norms) != 313:
        raise ValueError(f"{path}: unexpected target norm count {len(norms)}")
    for name, actual in norms.items():
        if name.endswith(("attn_q_norm.weight", "attn_k_norm.weight")):
            expected = np.full(128, 3.87 if name.endswith("attn_q_norm.weight") else 1, "<f4")
        else:
            weight = tensors[source("target", name)].astype("<u4") << 16
            expected = weight.view("<f4")
            if name.startswith("blk."):
                expected = (bf16(expected + np.float32(1)) << 16).view("<f4")
        if not np.array_equal(actual.view("<u4"), expected.view("<u4")):
            raise ValueError(f"{path}: mismatched target normalization tensor {name}")
    print(f"{path.name}: norms={len(norms)} values={sum(x.size for x in norms.values())} exact=pass")


def check(tensors, path, draft):
    matrices, norms = gguf(path)
    if not draft:
        check_norms(tensors, path, norms)
    if len(matrices) != (36 if draft else 418):
        raise ValueError(f"{path}: unexpected Q4_K count {len(matrices)}")
    digest = hashlib.sha256()
    rng = np.random.default_rng(20261219)
    values = matches = rotary = same_min = same_scale = same_code = nonunit = 0
    peak = squared = norm = 0.
    for name in sorted(matrices):
        x = matrices[name]
        key = source("draft" if draft else "target", name)
        row = rng.integers(x.shape[0], size=16)
        group = rng.integers(x.shape[1], size=16)
        # Native half-split positions map to adjacent rotary pairs in the target only.
        out = row
        if ".attn_q." in name or ".attn_k." in name:
            rotary += row.size
            if not draft:
                out = (row // 128) * 128 + (row % 64) * 2 + (row % 128) // 64
        blocks = x[out, group]
        digest.update(blocks)
        packed = tensors[key + "_packed"].reshape(*x.shape[:2], 128)[row, group]
        scale = tensors[key + "_scale"][row, group].astype("f")
        offset = tensors[key + "_offset"][row, group].astype("f")
        code = np.stack((packed & 15, packed >> 4), axis=2).reshape(-1, 256)
        ref = (code + offset[:, None]) * scale[:, None]

        # Decode GGML's eight independent 6-bit scale and minimum fields.
        a, b, c = np.split(blocks[:, 4:16], 3, axis=1)
        factors = np.hstack((a & 63, (c & 15) | ((a >> 6) << 4)))
        minima = np.hstack((b & 63, (c >> 4) | ((b >> 6) << 4)))
        d, dmin = blocks[:, :4].view("<f2").astype("f").T
        q = blocks[:, 16:].reshape(-1, 4, 32)
        unpacked = np.concatenate((q & 15, q >> 4), axis=2).reshape(-1, 256)
        if not ((factors == factors[:, :1]).all() and (minima == minima[:, :1]).all()):
            raise ValueError(f"{path}: nonuniform 32-weight subgroups in {name}")
        nonunit += np.count_nonzero(factors[:, 0] != 1)
        same_code += np.count_nonzero(unpacked == code)
        d = d * factors[:, 0]
        same_scale += np.count_nonzero(d == scale)
        minimum = dmin * minima[:, 0]
        same_min += np.count_nonzero(minimum == -scale * offset)
        got = unpacked * d[:, None] - minimum[:, None]
        values += ref.size
        matches += np.count_nonzero(bf16(ref) == bf16(got))
        error = got.astype("d") - ref
        peak = max(peak, np.abs(error).max())
        squared += (error ** 2).sum()
        norm += (ref.astype("d") ** 2).sum()
    print(f"{path.name}: matrices={len(matrices)} groups={values // 256} qk_groups={rotary} "
          f"codes={same_code} scales={same_scale} nonunit={nonunit} uniform=pass exact_minima={same_min} "
          f"bf16={matches}/{values} ({matches / values:.6%}) "
          f"fp32_max_abs={peak:.9g} fp32_rel_l2={np.sqrt(squared / norm):.9g} "
          f"sample_sha256={digest.hexdigest()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("int4_dir", "assistant_dir", "gguf_dir", "unsloth_dir"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    target = native(args.int4_dir, False)
    check(target, args.gguf_dir / FILES["target"][0], False)
    check(target, args.unsloth_dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", False)
    draft = native(args.assistant_dir, True)
    check(draft, args.gguf_dir / FILES["draft"][0], True)
    check(draft, args.unsloth_dir / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", True)


if __name__ == "__main__":
    main()
