#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Repack Meta Muse Glimmer 1.5 INT4 safetensors to Meta's exact GGUF release.

Requires NumPy. Only GGUF headers are needed, fetched by bounded HTTP ranges
unless --headers specifies a local directory. See docs/INT4.md.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_types import read, read_string, skip_value  # noqa: E402


REV = "916bf4e6737f6e99751310a7d4c569f21da516aa"
BASE = f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/{REV}"
# Header size, header SHA-256, full file SHA-256 from the release LFS manifest.
FILES = {
    "target": ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 13124000,
               "84450e88b9e13baac75fa643c7a804c4a0433bdc9de92a013bc3567bf73659c6",
               "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
    "draft": ("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 13077920,
              "d4231f69e0b34899fb204568c9a3fa710250b839b2489159100ed9644b56ae20",
              "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"),
    "vision": ("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 45952,
               "c47ee7b195f5ed67ead9b77cec60b5ecc9619df59b8249967a8b044e37ba98f9",
               "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"),
}
# The pinned headers also fix every safetensors offset, shape, dtype and name.
SHARDS = {
    0: (1750416504, "096f0e6f9858751defece03dfe067e811b4cc0012dcaa0824222385c2c784ada"),
    1: (5365367904, "851566a7d36f917d0d32d6dda8cfe3a6d462171e77d274eda8f1fe1111f2ef2b"),
    2: (5325425088, "02b061db55b2e1a6c39174d7f231d545c8da0fb39cc6e8aa3a5d183216ff4928"),
    3: (3674087016, "f44ab97af13ae3e7794ef139f2969a4812ec3815d3018a6132ad6aecd625b9cd"),
    4: (1655356584, "1672b3ab34eafaf380e066f5230d60b46657c6af6ab26433cb5bbfcc41839407"),
}
DTYPES = {"BF16": "<u2", "F16": "<f2", "U8": "u1", "I8": "i1"}


def get_header(component, headers):
    name, size, digest, _ = FILES[component]
    if headers:
        with (headers / name).open("rb") as f:
            data = f.read(size)
    else:
        request = urllib.request.Request(f"{BASE}/{name}", headers={"Range": f"bytes=0-{size-1}"})
        with urllib.request.urlopen(request, timeout=90) as f:
            if f.status != 206:
                raise ValueError(f"{name}: expected HTTP partial content")
            data = f.read(size)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: unexpected GGUF header")
    return data


def table(header):
    f = io.BytesIO(header)
    f.seek(8)
    count, pairs = read(f, "QQ")
    for _ in range(pairs):
        read_string(f)
        skip_value(f, read(f, "I")[0])
    for _ in range(count):
        name = read_string(f)
        shape = read(f, "Q" * read(f, "I")[0])[::-1]
        kind, offset = read(f, "I")[0], read(f, "Q")[0]
        yield name, shape, kind, offset


def load(directory, component):
    tensors = {}
    for part in {"target": (1, 2, 3), "vision": (4,), "draft": (0,)}[component]:
        file = directory / (f"model-{part:05d}-of-00004.safetensors" if part else "model.safetensors")
        size, digest = SHARDS[part]
        if file.stat().st_size != size:
            raise ValueError(f"{file}: expected {size} bytes")
        data = np.memmap(file, mode="r", dtype="u1")
        n = int.from_bytes(data[:8], "little")
        if n > 1 << 20 or hashlib.sha256(data[8:8+n]).hexdigest() != digest:
            raise ValueError(f"{file}: unexpected safetensors header")
        desc = json.loads(data[8:8+n].tobytes())
        desc.pop("__metadata__", None)
        for name, info in desc.items():
            begin, end = info["data_offsets"]
            body = data[8+n+begin:8+n+end]
            tensors[name] = body.view(DTYPES[info["dtype"]]).reshape(info["shape"])
    return tensors


def interleave(x, head_dim):
    """HF half-split rotary coordinates to adjacent GGML pairs, per head."""
    return x.reshape(-1, 2, head_dim // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)


def nibbles(packed, width):
    """Even/odd input columns to GGML low/high half-blocks."""
    pairs = packed.reshape(-1, 2, width // 2)
    result = np.empty((len(pairs), width), dtype=np.uint8)
    result[:, 0::2] = (pairs[:, 0] & 15) | (pairs[:, 1] << 4)
    result[:, 1::2] = (pairs[:, 0] >> 4) | (pairs[:, 1] & 240)
    return result


def q4_k(packed, scale, offset, draft):
    # Reuse the original 256 codes and scale directly. GGML subtracts a
    # multiple of dmin instead of adding a fractional offset before scaling.
    result = np.empty((scale.size, 144), dtype="u1")
    scales = scale.reshape(-1)
    result[:, :2] = scales.view("u1").reshape(-1, 2)
    minimum = -offset.reshape(-1).astype("f") * scales.astype("f")
    if draft:
        multiplier = np.ones(len(scales), dtype="u1")
    else:
        # Meta's target uses the nearest product FP16 * 6-bit integer.
        # Ties take the smallest multiplier.
        factors = np.arange(1, 64, dtype="f")
        candidate = (minimum[:, None] / factors).astype("<f2").astype("f")
        multiplier = np.abs(candidate * factors - minimum[:, None]).argmin(axis=1).astype("u1") + 1
    dmin = (minimum / multiplier).astype("<f2")
    result[:, 2:4] = dmin.view("u1").reshape(-1, 2)
    result[:, 4:8] = 1
    result[:, 8:12] = (multiplier | ((multiplier & 48) << 2))[:, None]
    result[:, 12:16] = (1 | (multiplier << 4))[:, None]
    result[:, 16:] = nibbles(packed, 32).reshape(-1, 128)
    return result


def vision_blocks(tensors, key, kind, rotary):
    def get(suffix):
        x = tensors[key + suffix]
        return interleave(x, 96) if rotary else x

    scale = get("_scale").reshape(-1, 1).view("u1")
    if kind == 8:  # Q8_0
        return np.hstack((scale, get("").view("u1").reshape(-1, 32)))
    return np.hstack((scale, get("_min").reshape(-1, 1).view("u1"), nibbles(get("_packed"), 16)))


TEXT = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_gate": "self_attn.gate_proj",
    "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "attn_norm": "input_layernorm", "ffn_norm": "pre_feedforward_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj": "attention_conv.kernel_projection",
    "ffn_conv_base": "mlp_conv.base_kernel", "ffn_conv_proj": "mlp_conv.kernel_projection",
}
VISION = {
    "attn_q": "attn.q_proj", "attn_k": "attn.k_proj", "attn_v": "attn.v_proj",
    "attn_out": "attn.proj", "ln1": "norm1", "ln2": "norm2",
    "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2",
}


def source(component, name):
    if name.startswith(("blk.", "v.blk.")):
        layer, role, *suffix = name.split("blk.")[1].split(".")
        prefix = {"vision": "model.vision_tower.", "target": "model.language_model.", "draft": ""}[component]
        module = (VISION if component == "vision" else TEXT)[role]
        if component == "draft" and role == "ffn_norm":
            module = "post_attention_layernorm"
        return prefix + ".".join(["layers", layer, module, *suffix])
    if name.startswith(("v.pre_ln.", "v.post_ln.")):
        return "model.vision_tower." + name[2:].replace("pre_ln", "ln_pre").replace("post_ln", "ln_post")
    if name.startswith("v.patch_embd."):
        return "model.vision_tower.patch_embedder.patch_embedding.weight"
    return {
        "token_embd.weight": "model.language_model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "output_norm.weight": "norm.weight" if component == "draft" else "model.language_model.norm.weight",
        "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
        "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
        "selector_successor.weight": "candidate_selector.successor_codebook",
        "enc.output_norm.weight": "hidden_norm.weight",
        "fc.weight": "fc.weight",
        "v.position_embd.weight": "model.vision_tower.patch_embedder.position_embedding_table.weight",
        "mm.0.weight": "model.vision_adapter.fc1.weight", "mm.1.weight": "model.vision_adapter.fc2.weight",
        "mm.2.weight": "model.vision_projection.weight",
    }[name]


def target_norm(values):
    # Only transformer blocks use zero-centered RMSNorm. Meta rounds 1 + weight to
    # BF16 (ties to even) before storing the resulting vector as F32.
    bits = (values + np.float32(1)).view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view("<f4")


def blocks(tensors, component, name, shape, kind):
    if component == "target" and name.endswith(("attn_q_norm.weight", "attn_k_norm.weight")):
        yield np.full(shape, 3.87 if name.endswith("attn_q_norm.weight") else 1, dtype="<f4")
        return
    key = source(component, name)
    rotary = ".attn_q." in name or ".attn_k." in name
    if kind == 12:  # Q4_K
        parts = [tensors[key + suffix] for suffix in ("_packed", "_scale", "_offset")]
        # Keep the working set bounded, including for the embedding table.
        for start in range(0, shape[0], 1024):
            chunk = [x[start:start+1024] for x in parts]
            if rotary and component == "target":
                chunk = [interleave(x, 128) for x in chunk]
            yield q4_k(*chunk, draft=component == "draft")
    elif kind in (3, 8):
        yield vision_blocks(tensors, key, kind, rotary)
    elif kind == 30:  # BF16
        yield tensors[key]
    elif kind == 0:  # F32
        x = tensors[key]
        if name.startswith("v.patch_embd."):
            x = x.reshape(shape[0], 2, -1)[:, int(name.endswith(".1"))]
        if component == "vision" and rotary:
            x = interleave(x, 96)
        values = (x.astype("<u4") << 16).view("<f4")
        yield target_norm(values) if component == "target" and name.startswith("blk.") else values
    else:
        raise ValueError(f"{name}: unsupported GGML type {kind}")


def convert(component, directory, headers, out):
    name, _, _, expected = FILES[component]
    tensors = load(directory, component)
    header = get_header(component, headers)
    digest = hashlib.sha256(header)
    if out:
        out.write(header)
    pos = 0
    for tensor, shape, kind, offset in table(header):
        if pos != offset:
            raise ValueError(f"{name}: wrong offset for {tensor} ({pos} != {offset})")
        for chunk in blocks(tensors, component, tensor, shape, kind):
            data = np.ascontiguousarray(chunk)
            digest.update(data)
            if out:
                out.write(data)
            pos += data.nbytes
    if digest.hexdigest() != expected:
        raise ValueError(f"{name}: SHA-256 {digest.hexdigest()} differs from Meta's release")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=FILES)
    parser.add_argument("directory", type=Path, help="INT4 directory (INT4-assistant for draft)")
    parser.add_argument("--headers", type=Path, help="offline directory of official GGUF files or header prefixes")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="destination directory for the verified file")
    mode.add_argument("--verify-only", action="store_true", help="hash the converted bytes without storing a file")
    args = parser.parse_args()
    name, _, _, expected = FILES[args.component]
    if args.verify_only:
        convert(args.component, args.directory, args.headers, None)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        destination = args.output / name
        if destination.exists():
            parser.error(f"{destination} already exists")
        with tempfile.NamedTemporaryFile(dir=args.output) as temp:
            convert(args.component, args.directory, args.headers, temp)
            temp.flush()
            os.link(temp.name, destination)
    print(f"{expected}  {name}")


if __name__ == "__main__":
    main()
