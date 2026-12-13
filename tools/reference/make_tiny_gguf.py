#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tiny K-quant Muse-Glimmer GGUF and its FP32 oracle: the no-weights proof of
the GGUF graph (tests/gguf_reference_tiny_test.cpp).

  python3 -I tools/reference/make_tiny_gguf.py --llama-cpp LLAMA_CPP_B11719 \
      --out tests/fixtures/tiny

LLAMA_CPP_B11719 is a clone of https://github.com/ggml-org/llama.cpp at tag
b11719 (commit 5aeac37a3). Its gguf-py writes the file and dequantizes every
tensor (gguf.quants.dequantize); its src/models/muse-glimmer.cpp is the
specification of the graph below (file:line in docs/MODEL-CONTRACTS.md). This
script does not read the C++ of this repository.

Model: architecture muse-glimmer, hidden 256, 2 heads x 128, 1 KV head, MLP 512,
vocab 512, 8 layers, sliding window 8, pattern 4 (layers 0-2 and 4-6 sliding,
with RoPE; 3 and 7 full attention without position information), eps 1e-5,
logit scale and softcap as in the real header. The real header's keys and
tensors are written one for one (14 tensors per block, F32 q/k norm vectors
included) plus a minimal gpt2 vocabulary of 512 tokens, so that llama.cpp's
loader can open the file (it carries no meaningful text).
Matrices are valid random packed blocks: Q4_K everywhere except output.weight
and attn_output of layers 2 and 5 (Q5_K). F32 norms are random, q/k norms too,
so no term of the graph is a no-op. Block scales are chosen so that every
term of the graph moves the outputs well above the test tolerance (post-norm
inputs are small so that eps 1e-8 vs 1e-5 matters; logits are large so that
the softcap is nonlinear).

Writes into --out:
  tiny_q4.gguf                    the model
  tiny_q4_capture.safetensors     per case in {short (12 tokens), window (24)}:
      ids.<case>     int64 [T]
      taps.<case>    float32 [layers][T][H]   residual after each layer (l_out-<l>)
      logits.<case>  float32 [T][V]           after head, logit scale and softcap
      greedy.<case>  int64 [8]                8 greedy ids after the prompt
    mask.window      uint8 [24][24]           llama_hparams::is_masked_swa, 1 = visible
    sha256.<name>    uint8 [32]               SHA-256 of gguf-py's FP32 dequantization
                                              of every tensor (row-major bytes)
    probe.q6_k.* and probe.q8_0.*             random blocks and gguf-py's dequantization
  tiny_q4_fp32.safetensors        (--fp32-out) every tensor dequantized by gguf-py;
                                  22 MB, regenerable, not committed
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
CASES = {"short": 12, "window": 24}
GREEDY_NEW = 8
MIN_GAP = 0.1
ARCH = "muse-glimmer"
HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 256, 2, 1, 128
MLP, VOCAB, LAYERS, WINDOW, PATTERN = 512, 512, 8, 8, 4
CONTEXT = 256
FREQ_BASE = 500000.0
RMS_EPS = 9.999999747378752e-06  # float32(1e-5), as the real header stores it
POST_EPS = 1e-8                  # hard-coded in llama.cpp muse-glimmer.cpp:63
LOGIT_SCALE = 0.1961161345243454
SOFTCAP = 20.0
Q5_TENSORS = {"output.weight", "blk.2.attn_output.weight", "blk.5.attn_output.weight"}


def rng_for(name):
    return np.random.default_rng(SEED ^ zlib.crc32(name.encode()))


def is_swa(layer):
    # llama_hparams::set_swa_pattern(4, dense_first=false): llama-hparams.cpp:15
    return layer % PATTERN < PATTERN - 1


# ---------------------------------------------------------------- packed blocks

def random_blocks(gguf, qtype, rows, cols, target_std, name):
    """Valid random Q4_K / Q5_K blocks for a [rows, cols] matrix; returns the
    uint8 array [rows, row_bytes] and nothing else (dequantize it afterwards)."""
    q = gguf.GGMLQuantizationType
    rng = rng_for(name)
    nb = rows * cols // 256
    size = {q.Q4_K: 144, q.Q5_K: 176}[qtype]
    blocks = rng.integers(0, 256, size=(nb, size), dtype=np.uint8)
    mid = {q.Q4_K: 7.5, q.Q5_K: 15.5}[qtype]
    spread = rng.uniform(0.5, 1.5, size=nb)
    centre = rng.uniform(0.8, 1.2, size=nb)

    def set_scales(d0):
        d = (d0 * spread).astype(np.float16)
        dmin = (d0 * spread * mid * centre).astype(np.float16)
        blocks[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
        blocks[:, 2:4] = dmin.view(np.uint8).reshape(nb, 2)

    set_scales(1e-3)
    std = float(np.std(gguf.quants.dequantize(blocks, qtype)))
    set_scales(1e-3 * target_std / std)
    return blocks.reshape(rows, nb // rows * size)


def random_blocks_other(gguf, qtype, nb, name):
    """Random Q6_K or Q8_0 blocks with sane scales (probes only)."""
    q = gguf.GGMLQuantizationType
    rng = rng_for(name)
    if qtype == q.Q6_K:
        blocks = rng.integers(0, 256, size=(nb, 210), dtype=np.uint8)
        blocks[:, 208:210] = rng.uniform(0.002, 0.02, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    else:
        blocks = rng.integers(0, 256, size=(nb, 34), dtype=np.uint8)
        blocks[:, 0:2] = rng.uniform(0.005, 0.05, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    return blocks


# ---------------------------------------------------------------------- model

# name -> (kind, out_features, in_features, target_std)
def tensor_plan():
    plan = []  # (name, kind, shape, std)   kind in {"q4", "q5", "f32"}

    def mat(name, rows, cols, std):
        plan.append((name, "q5" if name in Q5_TENSORS else "q4", (rows, cols), std))

    def vec(name, n, centre, spread):
        plan.append((name, "f32", (n,), (centre, spread)))

    mat("output.weight", VOCAB, HIDDEN, 2.0)
    vec("output_norm.weight", HIDDEN, 1.0, 0.2)
    mat("token_embd.weight", VOCAB, HIDDEN, 1.0)
    qw = HEADS * HEAD_DIM
    kw = KV_HEADS * HEAD_DIM
    for l in range(LAYERS):
        b = f"blk.{l}."
        mat(b + "attn_gate.weight", qw, HIDDEN, 0.125)
        mat(b + "attn_k.weight", kw, HIDDEN, 0.0625)
        vec(b + "attn_k_norm.weight", HEAD_DIM, 1.0, 0.2)
        vec(b + "attn_norm.weight", HIDDEN, 1.0, 0.25)
        mat(b + "attn_output.weight", HIDDEN, qw, 0.0016)
        mat(b + "attn_q.weight", qw, HIDDEN, 0.0625)
        vec(b + "attn_q_norm.weight", HEAD_DIM, 3.87, 0.8)
        mat(b + "attn_v.weight", kw, HIDDEN, 0.0625)
        mat(b + "ffn_down.weight", HIDDEN, MLP, 0.0011)
        mat(b + "ffn_gate.weight", MLP, HIDDEN, 0.0625)
        vec(b + "ffn_norm.weight", HIDDEN, 1.0, 0.25)
        mat(b + "ffn_up.weight", MLP, HIDDEN, 0.0625)
        vec(b + "post_attention_norm.weight", HIDDEN, 0.6, 0.2)
        vec(b + "post_ffw_norm.weight", HIDDEN, 0.6, 0.2)
    return plan


def build_tensors(gguf):
    """-> list of (name, qtype, raw uint8 or f32 array, fp32 dequantization)."""
    q = gguf.GGMLQuantizationType
    out = []
    for name, kind, shape, par in tensor_plan():
        if kind == "f32":
            centre, spread = par
            w = (centre + spread * rng_for(name).standard_normal(shape[0])).astype(np.float32)
            out.append((name, q.F32, w, w))
        else:
            qtype = q.Q5_K if kind == "q5" else q.Q4_K
            raw = random_blocks(gguf, qtype, shape[0], shape[1], par, name)
            deq = gguf.quants.dequantize(raw, qtype)
            assert deq.shape == shape and deq.dtype == np.float32 and np.isfinite(deq).all()
            out.append((name, qtype, raw, deq))
    return out


def byte_unicode():
    """GPT-2's byte -> printable unicode map (llama.cpp's gpt2 vocab uses it)."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, n = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + n)
            n += 1
    return table


def add_tokenizer(gguf, w):
    """A minimal gpt2 vocabulary (256 byte tokens, 'ab', fillers, BOS, EOS, one
    merge) so that llama.cpp can open the file; it does not model any text."""
    table = byte_unicode()
    tokens = [table[b] for b in range(256)] + ["ab"]
    tokens += [f"<{i}>" for i in range(len(tokens), VOCAB - 2)] + ["<|bos|>", "<|eos|>"]
    assert len(tokens) == VOCAB and len(set(tokens)) == VOCAB
    types = [gguf.TokenType.NORMAL] * (VOCAB - 2) + [gguf.TokenType.CONTROL] * 2
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("llama4")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(["a b"])
    w.add_bos_token_id(VOCAB - 2)
    w.add_eos_token_id(VOCAB - 1)
    w.add_add_bos_token(False)


def write_gguf(gguf, path, tensors):
    w = gguf.GGUFWriter(str(path), ARCH, use_temp_file=False)
    keys = gguf.Keys
    w.add_type("model")
    w.add_name("Muse-Glimmer-Tiny-Q4")
    w.add_size_label("5M")
    w.add_block_count(LAYERS)
    w.add_context_length(CONTEXT)
    w.add_embedding_length(HIDDEN)
    w.add_feed_forward_length(MLP)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_rope_freq_base(FREQ_BASE)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_final_logit_softcapping(SOFTCAP)
    w.add_logit_scale(LOGIT_SCALE)
    w.add_sliding_window(WINDOW)
    # The real file stores the pattern as one UINT32 (4), not a bool array.
    w.add_uint32(keys.Attention.SLIDING_WINDOW_PATTERN.format(arch=ARCH), PATTERN)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_K_M)
    add_tokenizer(gguf, w)
    for name, qtype, raw, _ in tensors:
        if qtype == gguf.GGMLQuantizationType.F32:
            w.add_tensor(name, raw)
        else:
            w.add_tensor(name, raw, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()


# --------------------------------------------------------------- the FP32 graph
# Written from llama.cpp b11719 src/models/muse-glimmer.cpp (see the line
# numbers in the comments), ggml-cpu/ops.cpp (RoPE, RMS norm) and
# src/llama-hparams.{h,cpp} (sliding window). All arithmetic is float32.

def torch_graph(torch, deq, diag=None):
    f = torch.float32
    W = {k: torch.from_numpy(np.ascontiguousarray(v)).to(f) for k, v in deq.items()}
    eps = float(np.float32(RMS_EPS))
    scale_kq = float(np.float32(1.0 / np.sqrt(np.float32(HEAD_DIM))))  # :76

    def rms(x, e):  # ggml_rms_norm: x * (1 / sqrt(mean(x^2) + eps)), ops.cpp:4217-4218
        return x * (1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + e))

    def rope_norm(x, pos):
        """x [T, heads, 128]; LLAMA_ROPE_TYPE_NORM (interleaved pairs), ops.cpp:6274-6288, 6360-6377."""
        T, H, D = x.shape
        theta_scale = np.power(np.float32(FREQ_BASE), np.float32(-2.0 / D), dtype=np.float32)
        cos = np.zeros((T, D // 2), np.float32)
        sin = np.zeros((T, D // 2), np.float32)
        for t in range(T):
            theta = np.float32(pos + t)
            for i in range(D // 2):
                cos[t, i] = np.cos(theta)
                sin[t, i] = np.sin(theta)
                theta = np.float32(theta * theta_scale)
        c = torch.from_numpy(cos)[:, None, :]
        s = torch.from_numpy(sin)[:, None, :]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x0 * c - x1 * s
        out[..., 1::2] = x0 * s + x1 * c
        return out

    def visible(T, window):  # is_masked_swa STANDARD: masked when p1 - p0 >= n_swa (hparams.h:512)
        p1 = torch.arange(T)[:, None]
        p0 = torch.arange(T)[None, :]
        ok = p0 <= p1
        if window:
            ok = ok & ((p1 - p0) < window)
        return ok

    def forward(ids):
        T = len(ids)
        x = W["token_embd.weight"][torch.as_tensor(ids)]          # :68 build_inp_embd, no scale
        x = rms(x, eps)                                           # :69 weightless embedding norm
        taps = []
        for l in range(LAYERS):
            b = f"blk.{l}."
            inp = x
            h = rms(x, eps) * W[b + "attn_norm.weight"]           # :91
            q = (h @ W[b + "attn_q.weight"].T).view(T, HEADS, HEAD_DIM)
            k = (h @ W[b + "attn_k.weight"].T).view(T, KV_HEADS, HEAD_DIM)
            v = (h @ W[b + "attn_v.weight"].T).view(T, KV_HEADS, HEAD_DIM)
            gate = h @ W[b + "attn_gate.weight"].T                # :102
            q = rms(q, eps) * W[b + "attn_q_norm.weight"]         # :107
            k = rms(k, eps) * W[b + "attn_k_norm.weight"]         # :108
            if is_swa(l):                                         # :88, :112-124
                q = rope_norm(q, 0)
                k = rope_norm(k, 0)
            mask = visible(T, WINDOW if is_swa(l) else 0)
            kk = k.repeat_interleave(HEADS // KV_HEADS, dim=1)
            vv = v.repeat_interleave(HEADS // KV_HEADS, dim=1)
            scores = torch.einsum("qhd,khd->hqk", q, kk) * scale_kq   # :127-129
            scores = scores.masked_fill(~mask[None], float("-inf"))
            att = torch.softmax(scores, dim=-1)
            ctx = torch.einsum("hqk,khd->qhd", att, vv).reshape(T, HEADS * HEAD_DIM)
            ctx = ctx * torch.sigmoid(gate)                       # :132-134
            o = ctx @ W[b + "attn_output.weight"].T               # :137
            if diag is not None:
                diag.setdefault("post_attn_ms", []).append(float((o * o).mean(-1).median()))
            o = rms(o, POST_EPS) * W[b + "post_attention_norm.weight"]  # :141-142
            x1 = o + inp                                          # :150
            h2 = rms(x1, eps) * W[b + "ffn_norm.weight"]          # :154
            g = h2 @ W[b + "ffn_gate.weight"].T
            u = h2 @ W[b + "ffn_up.weight"].T
            m = (torch.nn.functional.silu(g) * u) @ W[b + "ffn_down.weight"].T  # :158-163
            if diag is not None:
                diag.setdefault("post_ffn_ms", []).append(float((m * m).mean(-1).median()))
            m = rms(m, POST_EPS) * W[b + "post_ffw_norm.weight"]  # :166-167
            x = m + x1                                            # :170
            taps.append(x.clone())
        z = rms(x, eps) * W["output_norm.weight"]                 # :180
        z = (z @ W["output.weight"].T) * np.float32(LOGIT_SCALE)  # :185-186
        z = z * np.float32(1.0 / SOFTCAP)                         # :190
        z = torch.tanh(z) * np.float32(SOFTCAP)                   # :191-192
        return torch.stack(taps), z

    return forward


# ------------------------------------------------------------------------ main

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", required=True, help="clone of llama.cpp at tag b11719")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp32-out", default=None, help="write tiny_q4_fp32.safetensors here (default: not written)")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.llama_cpp) / "gguf-py"))
    import gguf  # noqa: E402  (llama.cpp's own gguf-py)
    import torch
    from safetensors.numpy import save_file

    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tensors = build_tensors(gguf)
    gguf_path = out / "tiny_q4.gguf"
    write_gguf(gguf, gguf_path, tensors)

    # Read the file back with gguf-py and dequantize from what is on disk: this
    # is the oracle's weight source, so the written bytes are what is tested.
    reader = gguf.GGUFReader(str(gguf_path))
    deq = {}
    for t in reader.tensors:
        deq[t.name] = np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(
            tuple(int(n) for n in reversed(t.shape)))
    assert set(deq) == {name for name, *_ in tensors} and len(deq) == 2 + 1 + 14 * LAYERS
    for name, _, _, want in tensors:
        assert np.array_equal(deq[name].reshape(want.shape), want), name

    diag = {}
    forward = torch_graph(torch, deq, diag)
    cap = {}
    for case, n in CASES.items():
        # The prompt ids are drawn from a seeded generator; the first draw whose
        # greedy steps all have a top-1 / top-2 gap of at least MIN_GAP (so that
        # a 1e-5 numeric difference cannot flip an id) is kept.
        for attempt in range(200):
            g = np.random.default_rng(SEED ^ zlib.crc32(f"ids.{case}.{attempt}".encode()))
            ids = g.integers(0, VOCAB, size=n).astype(np.int64)
            with torch.no_grad():
                taps, logits = forward(ids)
                seq = list(ids)
                greedy, gaps = [], []
                for step in range(GREEDY_NEW + 1):
                    lg = logits if step == 0 else forward(np.array(seq, dtype=np.int64))[1]
                    top2 = torch.topk(lg[-1], 2).values
                    gaps.append(float(top2[0] - top2[1]))
                    nxt = int(torch.argmax(lg[-1]))
                    if step < GREEDY_NEW:
                        greedy.append(nxt)
                        seq.append(nxt)
            if min(gaps[:GREEDY_NEW]) >= MIN_GAP:
                break
        else:
            raise SystemExit(f"no ids with greedy gaps >= {MIN_GAP} for case {case}")
        cap[f"ids.{case}"] = ids
        cap[f"taps.{case}"] = taps.numpy().astype(np.float32)
        cap[f"logits.{case}"] = logits.numpy().astype(np.float32)
        cap[f"greedy.{case}"] = np.array(greedy, dtype=np.int64)
        print(f"{case}: T={n} attempt={attempt} greedy={greedy} min gap {min(gaps[:GREEDY_NEW]):.3f}")
    n = CASES["window"]
    p1 = np.arange(n)[:, None]
    p0 = np.arange(n)[None, :]
    cap["mask.window"] = ((p0 <= p1) & ((p1 - p0) < WINDOW)).astype(np.uint8)
    for name, arr in deq.items():
        cap[f"sha256.{name}"] = np.frombuffer(hashlib.sha256(arr.tobytes()).digest(), dtype=np.uint8).copy()
    for tag, qtype, nb in (("q6_k", gguf.GGMLQuantizationType.Q6_K, 6), ("q8_0", gguf.GGMLQuantizationType.Q8_0, 6)):
        raw = random_blocks_other(gguf, qtype, nb, "probe." + tag)
        cap[f"probe.{tag}.blocks"] = raw.reshape(-1)
        cap[f"probe.{tag}.fp32"] = np.asarray(gguf.quants.dequantize(raw, qtype), dtype=np.float32).reshape(-1)
    save_file(cap, str(out / "tiny_q4_capture.safetensors"), metadata={"generator": "make_tiny_gguf.py"})
    if args.fp32_out:
        save_file({k: np.ascontiguousarray(v) for k, v in deq.items()}, args.fp32_out)

    # Diagnostics the fixture's sensitivity rests on: median mean-square of the
    # inputs of the two post norms per layer (eps 1e-8 vs 1e-5 matters when small).
    meta = {
        "post_attn_ms_median_per_layer": [f"{v:.2e}" for v in diag["post_attn_ms"][:LAYERS]],
        "post_ffn_ms_median_per_layer": [f"{v:.2e}" for v in diag["post_ffn_ms"][:LAYERS]],
        "llama_cpp_commit": "5aeac37a35b44fde4bdffaec9159f2fcb253b622",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "tensor_types": {t.tensor_type.name: sum(1 for u in reader.tensors if u.tensor_type == t.tensor_type) for t in reader.tensors},
        "sha256": {"tiny_q4.gguf": sha256(gguf_path), "tiny_q4_capture.safetensors": sha256(out / "tiny_q4_capture.safetensors")},
    }
    if args.fp32_out:
        meta["sha256"]["tiny_q4_fp32.safetensors"] = sha256(args.fp32_out)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
