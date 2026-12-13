#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inputs, tokenizer check (Q-T1) and capture.json for the llama.cpp reference capture "q4v1".

Standard library only (run with python3 -I). Four steps, driven by tools/dev/payloads/muse-q4-ref.sh and muse-q2-ref.sh (merge: joins capture parts of disjoint cases):

  make_q4v1.py prepare   --v1 DIR --out DIR
      Writes <case>.i32 (the int32 ids stored in the v1 capture) and <case>.txt (the bridge-rendered
      prompt string, bytes verbatim) for the 8 chat prompts of tools/reference/prompts.json.
  make_q4v1.py tokcheck  --llama-tokenize BIN --model GGUF --dir DIR --out tokcheck.json
      Q-T1: llama-tokenize (special tokens parsed, no extra BOS because the string carries it) on each
      rendered string must equal the v1 ids, 8 of 8.
  make_q4v1.py finish    --dir DIR --out DIR --tool-meta F --tokcheck F --model GGUF --llama-commit SHA ...
      Writes capture.json (llama.cpp commit, file SHA-256, threads, tensor names seen, Q-T1) and DONE.
"""
import argparse
import datetime
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

EXPECTED = ["factual", "code", "arithmetic", "french", "chinese", "system", "multiturn", "long"]
TAPS = [1, 13, 25, 37, 49, 51]


def read_safetensors(path):
    """name -> (dtype, shape, bytes); only I64 and F32 are needed here."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        out[name] = (meta["dtype"], meta["shape"], raw[base + a:base + b])
    return out


def ids_of(tensors, case):
    dtype, shape, data = tensors["ids." + case]
    assert dtype == "I64", dtype
    return list(struct.unpack("<%dq" % shape[0], data))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(args):
    v1 = Path(args.v1)
    meta = json.loads((v1 / "capture.json").read_text())
    tensors = read_safetensors(v1 / "capture.safetensors")
    prompts = json.loads(Path(args.prompts).read_text())
    names = [p["name"] for p in prompts["chat_prompts"]]
    if names != EXPECTED:
        sys.exit("prompts.json chat prompts are %s, expected %s" % (names, EXPECTED))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for case in names:
        ids = ids_of(tensors, case)
        if len(ids) != meta["chat"][case]["n_tokens"]:
            sys.exit("v1 ids for %s disagree with its capture.json" % case)
        (out / (case + ".i32")).write_bytes(struct.pack("<%di" % len(ids), *ids))
        (out / (case + ".txt")).write_bytes(meta["chat"][case]["rendered"].encode("utf-8"))
    (out / "cases.txt").write_text("\n".join(names) + "\n")
    print("prepared %d cases in %s" % (len(names), out))


def tokcheck(args):
    d = Path(args.dir)
    names = (d / "cases.txt").read_text().split()
    result = {"tool": "llama-tokenize", "flags": "-f <rendered> --no-escape --ids --no-bos (special tokens parsed)", "cases": {}}
    for case in names:
        want = list(struct.unpack("<%di" % (len((d / (case + ".i32")).read_bytes()) // 4), (d / (case + ".i32")).read_bytes()))
        run = subprocess.run([args.llama_tokenize, "-m", args.model, "-f", str(d / (case + ".txt")), "--no-escape",
                              "--ids", "--no-bos", "--log-disable"], capture_output=True, text=True, check=False)
        try:
            got = json.loads(run.stdout.strip().splitlines()[-1])
        except Exception:
            got = None
        ok = got == want
        entry = {"ok": ok, "tokens_v1": len(want), "tokens_llama": None if got is None else len(got)}
        if not ok:
            n = min(len(want), len(got or []))
            entry["first_difference"] = next((i for i in range(n) if want[i] != got[i]), n)
            entry["stderr_tail"] = run.stderr[-300:]
        result["cases"][case] = entry
    result["equal"] = sum(1 for c in result["cases"].values() if c["ok"])
    result["of"] = len(names)
    result["Q-T1"] = "pass" if result["equal"] == result["of"] else "fail"
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print("Q-T1 %s: %d of %d equal" % (result["Q-T1"], result["equal"], result["of"]))
    return 0 if result["Q-T1"] == "pass" else 1


def finish(args):
    out = Path(args.out)
    tool = json.loads(Path(args.tool_meta).read_text())
    tok = json.loads(Path(args.tokcheck).read_text())
    cap = out / "capture.safetensors"
    tensors = read_safetensors(cap)
    cases = sorted({k.split(".", 1)[1] for k in tensors if k.startswith("greedy.")})
    model = Path(args.model)
    meta = {
        "schema": "muse-glimmer-reference-capture-" + args.label,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": {
            "implementation": "llama.cpp",
            "tag": "b11719",
            "commit": args.llama_commit,
            "backend": "CPU only (n_gpu_layers 0; build without HIP or Vulkan)",
            "kv_cache": "f16 (library default)",
            "flash_attn": "auto (library default)",
            "threads": tool["threads"],
            "greedy": "own loop on the same context, no EOS stop, argmax lowest index",
            "margin": "top-1 minus top-2 logit at every position (llama.cpp logits, after the model's softcap)",
        },
        "model_file": {"name": model.name, "bytes": model.stat().st_size, "sha256": args.model_sha256 or sha256_file(model)},
        "ids_source": {"capture": "v1 (BF16 transformers capture)", "sha256": sha256_file(Path(args.v1) / "capture.safetensors")},
        "prompts": {"file": "tools/reference/prompts.json", "sha256": sha256_file(Path(args.prompts))},
        "tap_layers": TAPS,
        "tap_note": "taps.<case> row k is the residual stream (l_out-<n>) after layer n = tap_layers[k] at the LAST prompt position; "
                    "layer 51 is the last block, before the final norm. This is not the v1 tap set.",
        "cases": cases,
        "case_info": tool["cases"],
        "tool": {k: tool[k] for k in ("n_vocab", "n_layer", "n_ctx", "n_batch", "n_gpu_layers", "system_info")},
        "tensor_names_seen": {"l_out_layers": tool["l_out_layers_seen"], "families": tool["tensor_name_families"]},
        "tokenizer_check": tok,
        "capture_sha256": sha256_file(cap),
    }
    (out / "capture.json").write_text(json.dumps(meta, indent=1) + "\n")
    expected_taps = [c for c in cases if "taps." + c in tensors]
    if len(cases) == 8 and tok.get("Q-T1") == "pass":
        (out / "DONE").write_text("%s 8 prompts, Q-T1 pass, taps for %d cases\n" % (args.label, len(expected_taps)))
        print("DONE written")
    else:
        print("no DONE: %d cases, Q-T1 %s" % (len(cases), tok.get("Q-T1")))
        return 1
    return 0


def write_safetensors(path, tensors):
    """tensors: name -> (dtype, shape, bytes), written in dict order."""
    header, off = {}, 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((8 - len(blob) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for dtype, shape, data in tensors.values():
            f.write(data)


def merge(args):
    """Join the capture parts (disjoint cases, same tool run settings) into one safetensors and one tool meta."""
    merged = {}
    for part in args.parts:
        for name, t in read_safetensors(part).items():
            if name in merged:
                sys.exit("tensor %s appears in two parts" % name)
            merged[name] = t
    write_safetensors(args.out, merged)
    metas = [json.loads(Path(m).read_text()) for m in args.meta]
    meta = dict(metas[0])
    meta["cases"] = {}
    for m in metas:
        meta["cases"].update(m["cases"])
    Path(args.out_meta).write_text(json.dumps(meta) + "\n")
    print("merged %d parts, %d tensors, cases %s" % (len(args.parts), len(merged), ",".join(meta["cases"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--v1", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompts", default=str(Path(__file__).with_name("prompts.json")))
    g = sub.add_parser("merge")
    g.add_argument("--parts", nargs="+", required=True)
    g.add_argument("--meta", nargs="+", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--out-meta", required=True)
    t = sub.add_parser("tokcheck")
    t.add_argument("--llama-tokenize", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--dir", required=True)
    t.add_argument("--out", required=True)
    f = sub.add_parser("finish")
    f.add_argument("--dir")
    f.add_argument("--out", required=True)
    f.add_argument("--tool-meta", required=True)
    f.add_argument("--tokcheck", required=True)
    f.add_argument("--model", required=True)
    f.add_argument("--model-sha256")
    f.add_argument("--llama-commit", required=True)
    f.add_argument("--label", default="q4v1", help="capture name (q4v1, q5v1, q6v1)")
    f.add_argument("--v1", required=True)
    f.add_argument("--prompts", default=str(Path(__file__).with_name("prompts.json")))
    args = ap.parse_args()
    sys.exit({"prepare": prepare, "tokcheck": tokcheck, "finish": finish, "merge": merge}[args.cmd](args) or 0)


if __name__ == "__main__":
    main()
