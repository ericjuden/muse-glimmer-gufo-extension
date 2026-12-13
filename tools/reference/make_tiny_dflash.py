#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tiny random DFlash drafter GGUF and its FP32 torch captures: the no-weights
oracle of the CPU reference drafter (tests/dflash_reference_tiny_test.cpp) and
the tiny fixture of tests/dflash_files_test.cpp.

  python3 -I tools/reference/make_tiny_dflash.py \
      --gguf-py <llama.cpp checkout>/gguf-py --out tests/fixtures/tiny_dflash

Needs numpy, torch and safetensors, plus gguf-py of llama.cpp b11719 (MIT) to
write the GGUF and to dequantize the packed blocks. The torch graph below is
written from llama.cpp b11719's source, not from this repository's C++:
  src/models/dflash.cpp:856-857   fc, then RMS norm with enc.output_norm
  src/models/dflash.cpp:863-874   per-layer K/V of the context features:
                                  wk, wv, K norm, NEOX RoPE at the position
  src/models/dflash.cpp:947-1038  the block: embedding rows, attn_norm,
                                  q/k/v, q/k norm, RoPE, attention, wo,
                                  residual, ffn_norm, SwiGLU, residual
  src/models/dflash.cpp:1047      output_norm
  src/llama-hparams.h:513-518     the sliding window (q - k >= window masked)
  src/llama-kv-cache.cpp:1672-1707 non-causal: no future mask inside the block
  common/speculative.cpp:1297-1301 block = [anchor, mask * n] at positions
                                  position .. position + n

Tiny model (matches package Q3's tiny muse-glimmer: hidden 256, 2 heads x 128,
1 KV head): 2 blocks, FFN 512, 2 target layers (layer inputs 2 and 6, so the
engine taps layers 1 and 5), block size 4, window 8, mask id 7. The matrices are
valid random packed blocks (Q4_K, with Q6_K for attn_v and ffn_down as in the
real file); the norms are random around 1. The target's embedding table, its
head and the context features are not stored: the C++ test regenerates them
from the splitmix64 streams below, which this script also uses.

Writes into --out: tiny_dflash.gguf and dflash_capture_fp32.safetensors.
"""
import argparse
import hashlib
import json
import platform
import sys
import zlib
from pathlib import Path

import numpy as np

SEED = 20261213
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, FFN = 256, 2, 1, 128, 512
BLOCKS, BLOCK_SIZE, WINDOW, MASK_ID = 2, 4, 8, 7
TARGET_LAYERS = [2, 6]  # GGUF numbering: layer inputs
VOCAB = 512
ROPE_BASE = 500000.0
EPS = 1e-5
# Scenarios: (name, context rows, anchor, n).
SCENARIOS = [
    ("A", 20, 11, 3),
    ("B", 20, 300, 1),
    ("C", 5, 9, 3),
    ("D", 13, 300, 2),
    ("E", 9, 1, 3),
]
STREAM_EMBED, STREAM_HEAD, STREAM_TAPS = 1, 2, 3
SCALE = {STREAM_EMBED: 1.0, STREAM_HEAD: 1.0, STREAM_TAPS: 3.0}


def splitmix64(x):
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def stream(stream_id, count):
    """float32 values (h >> 40 - 2^23) / 2^23 * scale, h = splitmix64(id << 40 | i);
    the C++ test computes the same integers and the same float32 operations."""
    index = np.arange(count, dtype=np.uint64) + (np.uint64(stream_id) << np.uint64(40))
    h = splitmix64(index)
    v = (h >> np.uint64(40)).astype(np.int64) - (1 << 23)
    return (v.astype(np.float32) / np.float32(1 << 23)) * np.float32(SCALE[stream_id])


def rng(name):
    return np.random.RandomState((SEED ^ zlib.crc32(name.encode())) & 0xFFFFFFFF)


def q4k_blocks(name, rows, k):
    """Valid random Q4_K rows: [rows][k/256][144] bytes."""
    r = rng(name)
    nb = k // 256
    out = np.zeros((rows, nb, 144), dtype=np.uint8)
    d = r.uniform(1.2e-4, 1.8e-4, size=(rows, nb)).astype(np.float16)
    dmin = (d.astype(np.float32) * 7.5 * r.uniform(0.8, 1.2, size=(rows, nb))).astype(np.float16)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:4] = dmin.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 4:16] = r.randint(0, 256, size=(rows, nb, 12), dtype=np.uint8)
    out[:, :, 16:144] = r.randint(0, 256, size=(rows, nb, 128), dtype=np.uint8)
    return out.reshape(rows, nb * 144)


def q6k_blocks(name, rows, k):
    """Valid random Q6_K rows: [rows][k/256][210] bytes (ql 128, qh 64, scales 16, d)."""
    r = rng(name)
    nb = k // 256
    out = np.zeros((rows, nb, 210), dtype=np.uint8)
    out[:, :, 0:192] = r.randint(0, 256, size=(rows, nb, 192), dtype=np.uint8)
    scales = r.randint(-12, 13, size=(rows, nb, 16)).astype(np.int8)
    out[:, :, 192:208] = scales.view(np.uint8)
    d = r.uniform(2.5e-4, 3.5e-4, size=(rows, nb)).astype(np.float16)
    out[:, :, 208:210] = d.view(np.uint8).reshape(rows, nb, 2)
    return out.reshape(rows, nb * 210)


def norm_weight(name, width):
    return (1.0 + 0.25 * rng(name).standard_normal(width)).astype(np.float32)


def build_tensors():
    """name -> (kind, array) with kind in {"q4k", "q6k", "f32"}; matrices are
    [out][in] as GGUF stores them."""
    t = {}
    q_w, kv_w = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    feature = len(TARGET_LAYERS) * HIDDEN
    t["fc.weight"] = ("q4k", q4k_blocks("fc.weight", HIDDEN, feature))
    t["enc.output_norm.weight"] = ("f32", norm_weight("enc.output_norm.weight", HIDDEN))
    t["output_norm.weight"] = ("f32", norm_weight("output_norm.weight", HIDDEN))
    for b in range(BLOCKS):
        p = f"blk.{b}."
        t[p + "attn_norm.weight"] = ("f32", norm_weight(p + "attn_norm.weight", HIDDEN))
        t[p + "attn_q.weight"] = ("q4k", q4k_blocks(p + "attn_q.weight", q_w, HIDDEN))
        t[p + "attn_k.weight"] = ("q4k", q4k_blocks(p + "attn_k.weight", kv_w, HIDDEN))
        t[p + "attn_v.weight"] = ("q6k", q6k_blocks(p + "attn_v.weight", kv_w, HIDDEN))
        t[p + "attn_output.weight"] = ("q4k", q4k_blocks(p + "attn_output.weight", HIDDEN, q_w))
        t[p + "attn_q_norm.weight"] = ("f32", norm_weight(p + "attn_q_norm.weight", HEAD_DIM))
        t[p + "attn_k_norm.weight"] = ("f32", norm_weight(p + "attn_k_norm.weight", HEAD_DIM))
        t[p + "ffn_norm.weight"] = ("f32", norm_weight(p + "ffn_norm.weight", HIDDEN))
        t[p + "ffn_gate.weight"] = ("q4k", q4k_blocks(p + "ffn_gate.weight", FFN, HIDDEN))
        t[p + "ffn_up.weight"] = ("q4k", q4k_blocks(p + "ffn_up.weight", FFN, HIDDEN))
        t[p + "ffn_down.weight"] = ("q6k", q6k_blocks(p + "ffn_down.weight", HIDDEN, FFN))
    return t


def write_gguf(path, tensors, gguf):
    w = gguf.GGUFWriter(str(path), "dflash")
    w.add_name("tiny_dflash")
    w.add_uint32("dflash.block_count", BLOCKS)
    w.add_uint32("dflash.context_length", 4096)
    w.add_uint32("dflash.embedding_length", HIDDEN)
    w.add_uint32("dflash.feed_forward_length", FFN)
    w.add_uint32("dflash.attention.head_count", HEADS)
    w.add_uint32("dflash.attention.head_count_kv", KV_HEADS)
    w.add_float32("dflash.rope.freq_base", ROPE_BASE)
    w.add_float32("dflash.attention.layer_norm_rms_epsilon", EPS)
    w.add_uint32("dflash.attention.key_length", HEAD_DIM)
    w.add_uint32("dflash.attention.value_length", HEAD_DIM)
    w.add_uint32("dflash.block_size", BLOCK_SIZE)
    w.add_array("dflash.target_layers", TARGET_LAYERS)
    w.add_uint32("dflash.attention.sliding_window", WINDOW)
    w.add_array("dflash.attention.sliding_window_pattern", [True] * BLOCKS)
    w.add_uint32("general.quantization_version", 2)
    w.add_uint32("tokenizer.ggml.mask_token_id", MASK_ID)
    raw = {"q4k": gguf.GGMLQuantizationType.Q4_K, "q6k": gguf.GGMLQuantizationType.Q6_K}
    for name, (kind, array) in tensors.items():
        if kind == "f32":
            w.add_tensor(name, array)
        else:
            w.add_tensor(name, array, raw_dtype=raw[kind])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()


def dequantize(tensors, gguf):
    """FP32 weights as gguf-py dequantizes the packed blocks."""
    out = {}
    for name, (kind, array) in tensors.items():
        if kind == "f32":
            out[name] = array.astype(np.float32)
        else:
            qt = {"q4k": gguf.GGMLQuantizationType.Q4_K, "q6k": gguf.GGMLQuantizationType.Q6_K}[kind]
            out[name] = np.asarray(gguf.quants.dequantize(array, qt), dtype=np.float32)
    return out


# --- the FP32 torch graph (llama.cpp b11719 semantics) -----------------------

def build_graph(W, torch):
    f32 = torch.float32
    T = {k: torch.from_numpy(np.ascontiguousarray(v)).to(f32) for k, v in W.items()}
    embed = torch.from_numpy(stream(STREAM_EMBED, VOCAB * HIDDEN).reshape(VOCAB, HIDDEN))
    head = torch.from_numpy(stream(STREAM_HEAD, VOCAB * HIDDEN).reshape(VOCAB, HIDDEN))
    feature = len(TARGET_LAYERS) * HIDDEN
    taps_all = torch.from_numpy(stream(STREAM_TAPS, 64 * feature).reshape(64, feature))
    half = HEAD_DIM // 2
    inv_freq = torch.tensor(
        [ROPE_BASE ** (-2.0 * i / HEAD_DIM) for i in range(half)], dtype=torch.float64)

    def rms(x, w=None):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
        return y * w if w is not None else y

    def rope(x, pos):  # x [n, heads, head_dim], NEOX: pairs (i, i + half)
        theta = pos.to(torch.float64)[:, None] * inv_freq[None, :]
        c, s = torch.cos(theta).to(f32)[:, None, :], torch.sin(theta).to(f32)[:, None, :]
        x0, x1 = x[..., :half], x[..., half:]
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)

    def context_kv(n_ctx):
        g = taps_all[:n_ctx] @ T["fc.weight"].T
        g = rms(g, T["enc.output_norm.weight"])
        pos = torch.arange(n_ctx)
        kv = []
        for b in range(BLOCKS):
            p = f"blk.{b}."
            k = (g @ T[p + "attn_k.weight"].T).reshape(n_ctx, KV_HEADS, HEAD_DIM)
            v = (g @ T[p + "attn_v.weight"].T).reshape(n_ctx, KV_HEADS, HEAD_DIM)
            k = rope(rms(k, T[p + "attn_k_norm.weight"]), pos)
            kv.append((k, v))
        return kv

    def propose(n_ctx, anchor, n):
        kv = context_kv(n_ctx)
        position = n_ctx
        ids = torch.tensor([anchor] + [MASK_ID] * n)
        rows = n + 1
        pos = position + torch.arange(rows)
        x = embed[ids]
        for b in range(BLOCKS):
            p = f"blk.{b}."
            h = rms(x, T[p + "attn_norm.weight"])
            q = (h @ T[p + "attn_q.weight"].T).reshape(rows, HEADS, HEAD_DIM)
            k = (h @ T[p + "attn_k.weight"].T).reshape(rows, KV_HEADS, HEAD_DIM)
            v = (h @ T[p + "attn_v.weight"].T).reshape(rows, KV_HEADS, HEAD_DIM)
            q = rope(rms(q, T[p + "attn_q_norm.weight"]), pos)
            k = rope(rms(k, T[p + "attn_k_norm.weight"]), pos)
            keys = torch.cat([kv[b][0], k], dim=0)      # [n_ctx + rows, kv, hd]
            vals = torch.cat([kv[b][1], v], dim=0)
            kpos = torch.cat([torch.arange(n_ctx), pos])
            # q - k >= window is masked; keys after the query stay visible.
            visible = (pos[:, None] - kpos[None, :]) < WINDOW
            group = HEADS // KV_HEADS
            keys_h = keys.repeat_interleave(group, dim=1)  # [K, heads, hd]
            vals_h = vals.repeat_interleave(group, dim=1)
            scores = torch.einsum("qhd,khd->hqk", q, keys_h) * (1.0 / np.float32(np.sqrt(HEAD_DIM)))
            scores = scores.masked_fill(~visible[None], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = torch.einsum("hqk,khd->qhd", attn, vals_h).reshape(rows, HEADS * HEAD_DIM)
            x = x + out @ T[p + "attn_output.weight"].T
            h2 = rms(x, T[p + "ffn_norm.weight"])
            ff = torch.nn.functional.silu(h2 @ T[p + "ffn_gate.weight"].T) * (h2 @ T[p + "ffn_up.weight"].T)
            x = x + ff @ T[p + "ffn_down.weight"].T
        hidden = rms(x[1:], T["output_norm.weight"])   # rows 1..n
        logits = hidden @ head.T
        top2 = torch.topk(logits, 2, dim=-1).values
        margin = float((top2[:, 0] - top2[:, 1]).min())
        return hidden, torch.argmax(logits, dim=-1), margin

    return propose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True, help="gguf-py directory of llama.cpp b11719")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.gguf_py)
    import gguf
    import torch
    from safetensors.numpy import save_file

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tensors = build_tensors()
    path = out / "tiny_dflash.gguf"
    write_gguf(path, tensors, gguf)
    weights = dequantize(tensors, gguf)
    propose = build_graph(weights, torch)

    capture = {}
    margins = {}
    for name, n_ctx, anchor, n in SCENARIOS:
        hidden, ids, margin = propose(n_ctx, anchor, n)
        capture[f"hidden.{name}"] = hidden.numpy().astype(np.float32)
        capture[f"proposals.{name}"] = ids.numpy().astype(np.int64)
        margins[name] = margin
        if margin < 0.05:
            raise SystemExit(f"scenario {name}: top-2 margin {margin:.4f} is too small")
    # Bit-exact checks of the C++ dequantizer against gguf-py: the first two rows
    # of one Q4_K and one Q6_K matrix and the last row of a Q6_K matrix.
    capture["deq.fc.rows01"] = weights["fc.weight"][:2].copy()
    capture["deq.blk0.attn_v.rows01"] = weights["blk.0.attn_v.weight"][:2].copy()
    capture["deq.blk1.ffn_down.row255"] = weights["blk.1.ffn_down.weight"][255:256].copy()
    save_file(capture, str(out / "dflash_capture_fp32.safetensors"))

    meta = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "seed": SEED,
        "margins": margins,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (path, out / "dflash_capture_fp32.safetensors")},
    }
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
