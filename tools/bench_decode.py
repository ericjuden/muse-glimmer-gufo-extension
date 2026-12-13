#!/usr/bin/env python3
"""Decode speed and draft acceptance of the quantized Muse-Glimmer-30B over loopback.

Own work (MIT). Measures, for each prompt and each draft maximum, the tokens per
second after the first token (from the timestamps of the streamed events) and,
from the usage counters the host fills (`usage.draft_tokens` and
`usage.draft_tokens_accepted`), the acceptance of the draft tokens. Greedy
sampling, one request at a time; only 127.0.0.1 is ever used.

The draft maximum is a load-time option (--muse-draft-max), so for a list of
maxima the script starts one server per value (and stops it) when it is given
--gufo-bin, --extensions-dir and --model-dir; with --base-url it measures the
one running server and labels the row with --label (default "running").

    bench_decode.py --prompts prompts.json --out OUT_DIR \\
        --gufo-bin GUFO --extensions-dir DIR --model-dir DIR \\
        [--draft-maxes 0,3,4,8,15] [--max-tokens 256] [--repeat 1]

prompts.json is a list of {"name": str, "messages": [...]} (chat messages) or
{"name": str, "prompt": str} (one user message), or a plain text file with one
prompt per line.

Run on the compute host inside runtime-test with the GPU allowed (a hardware
step); it needs no network and no tools besides the Python standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "muse-glimmer-30b-ud-q4-k-xl"
LOOPBACK = "127.0.0.1"
DEFAULT_PORT = 8748


def load_prompts(path: Path) -> list[dict]:
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [line for line in text.splitlines() if line.strip()]
    prompts = []
    for index, item in enumerate(data):
        if isinstance(item, str):
            item = {"name": f"prompt-{index + 1}", "prompt": item}
        messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
        prompts.append({"name": item.get("name", f"prompt-{index + 1}"), "messages": messages})
    if not prompts:
        raise SystemExit(f"{path} holds no prompts")
    return prompts


def wait_ready(base: str, process, timeout: float) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if process is not None and process.poll() is not None:
            raise SystemExit(f"server exited early with status {process.returncode}")
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
                if response.status == 200:
                    return time.monotonic() - start
        except (urllib.error.URLError, OSError):
            time.sleep(2)
    raise SystemExit("server did not become ready")


def stream_once(base: str, model: str, messages: list, max_tokens: int, timeout: float) -> dict:
    """One greedy streamed request: the timestamps of the content events and the usage block."""
    body = {"model": model, "messages": messages, "stream": True, "temperature": 0,
            "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    start = time.monotonic()
    stamps, text, usage, timings, finish = [], [], None, None, None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            for choice in chunk.get("choices", []):
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    stamps.append(time.monotonic() - start)
                    text.append(piece)
                finish = choice.get("finish_reason") or finish
    return {"stamps": stamps, "text": "".join(text), "usage": usage or {}, "timings": timings,
            "finish_reason": finish, "total_s": time.monotonic() - start}


def summarise(run: dict) -> dict:
    usage = run["usage"]
    tokens = usage.get("completion_tokens") or 0
    stamps = run["stamps"]
    row = {"completion_tokens": tokens, "prompt_tokens": usage.get("prompt_tokens"),
           "finish_reason": run["finish_reason"], "ttft_s": round(stamps[0], 3) if stamps else None,
           "events": len(stamps)}
    # Tokens after the first token: the first event carries the first token (or a few under
    # drafting); the rest arrive over the time between the first and the last event.
    if len(stamps) >= 2 and stamps[-1] > stamps[0] and tokens > 1:
        row["tokens_per_s_after_first"] = round((tokens - 1) / (stamps[-1] - stamps[0]), 3)
    drafted = usage.get("draft_tokens") or 0
    accepted = usage.get("draft_tokens_accepted") or 0
    row["draft_tokens"], row["draft_tokens_accepted"] = drafted, accepted
    row["acceptance"] = round(accepted / drafted, 4) if drafted else None
    # Rounds are not in the usage block; tokens per verified round follow from them when known.
    if run["timings"]:
        row["gufo_timings"] = run["timings"]
    return row


def start_server(args, draft_max: int, port: int, out: Path):
    with socket.socket() as probe:
        probe.bind((LOOPBACK, port))
    log = open(out / f"server-draft{draft_max}.log", "wb")
    command = [str(args.gufo_bin), "serve", "llm", "--model", str(args.model_dir),
               "--served-model-name", args.model, "--host", LOOPBACK, "--port", str(port),
               "--sessions", "1", "--cache-ram-bytes", "off", "--muse-ctx", str(args.context),
               "--muse-draft-max", str(draft_max)]
    if args.draft_model:
        command += ["--muse-dflash", str(args.draft_model)]
    if args.mmproj:
        command += ["--muse-mmproj", str(args.mmproj)]
    if args.tokenizer_dir:
        command += ["--muse-tokenizer", str(args.tokenizer_dir)]
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "GUFO_EXTENSIONS_DIR": str(args.extensions_dir)})
    return process, f"http://{LOOPBACK}:{port}"


def stop_server(process) -> None:
    if process is None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draft-maxes", default="0,3,4,8,15",
                        help="comma list of --muse-draft-max values (a server per value)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--model", default=MODEL, help="served model id")
    parser.add_argument("--base-url", help="measure one running loopback server instead")
    parser.add_argument("--label", default="running", help="row label for --base-url")
    parser.add_argument("--gufo-bin", type=Path)
    parser.add_argument("--extensions-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--mmproj", type=Path, help="pass --muse-mmproj FILE (the Q5 and Q6 weights directories hold no projector)")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--load-timeout", type=float, default=1800)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("--out must not exist")
    prompts = load_prompts(args.prompts)
    if args.base_url:
        host = args.base_url.split("//", 1)[-1].split(":")[0].split("/")[0]
        if host not in (LOOPBACK, "localhost", "[::1]"):
            raise SystemExit("loopback only")
        plan = [(args.label, None)]
    else:
        if not (args.gufo_bin and args.extensions_dir and args.model_dir):
            raise SystemExit("need --gufo-bin, --extensions-dir and --model-dir (or --base-url)")
        if not 1024 <= args.port <= 65535 - 16 or args.port <= 8731 < args.port + 16:
            raise SystemExit("use a private port range (a port per draft maximum, not 8731)")
        try:
            maxima = [int(value) for value in args.draft_maxes.split(",") if value.strip()]
        except ValueError:
            raise SystemExit("--draft-maxes is a comma list of integers")
        if not maxima or any(not 0 <= value <= 15 for value in maxima):
            raise SystemExit("draft maxima are 0 to 15")
        plan = [(str(value), value) for value in maxima]
    args.out.mkdir(parents=True)
    receipt = {"schema": "muse_glimmer.bench-decode.v1", "status": "running", "model": args.model,
               "context": args.context, "max_tokens": args.max_tokens, "repeat": args.repeat,
               "prompts": [p["name"] for p in prompts], "rows": []}

    def save():
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    code = 0
    try:
        for index, (label, draft_max) in enumerate(plan):
            process, base = None, (args.base_url or "").rstrip("/")
            if draft_max is not None:
                # a port per server: the previous server's closed connections hold its port in
                # TIME_WAIT, so binding it again fails with "Address already in use"
                process, base = start_server(args, draft_max, args.port + index, args.out)
            try:
                loaded = wait_ready(base, process, args.load_timeout)
                # one short request first: the first request after a load is cold
                stream_once(base, args.model, [{"role": "user", "content": "Say hello."}], 8, args.timeout)
                for prompt in prompts:
                    for repeat in range(args.repeat):
                        run = stream_once(base, args.model, prompt["messages"], args.max_tokens, args.timeout)
                        row = {"draft_max": draft_max, "label": label, "prompt": prompt["name"],
                               "repeat": repeat + 1, "load_s": round(loaded, 2), **summarise(run)}
                        row["text_sha256"] = hashlib.sha256(run["text"].encode()).hexdigest()
                        receipt["rows"].append(row)
                        save()
                        print(f"{label:>8} {prompt['name'][:24]:<24} "
                              f"{row.get('tokens_per_s_after_first', 'n/a')!s:>9} tok/s  "
                              f"drafted {row['draft_tokens']:>5} accepted {row['draft_tokens_accepted']:>5}  "
                              f"acceptance {row['acceptance']}")
            finally:
                stop_server(process)
        # greedy output must not depend on the draft maximum
        by_prompt: dict = {}
        for row in receipt["rows"]:
            by_prompt.setdefault(row["prompt"], set()).add(row["text_sha256"])
        receipt["greedy_text_independent_of_draft_max"] = all(len(v) == 1 for v in by_prompt.values())
        receipt["status"] = "passed" if receipt["greedy_text_independent_of_draft_max"] else "texts-differ"
        code = 0 if receipt["status"] == "passed" else 1
    except (urllib.error.URLError, OSError, SystemExit) as failure:
        receipt["status"] = "failed"
        receipt["failure"] = str(failure)
        code = 1
    finally:
        save()
    print(json.dumps({"status": receipt["status"], "receipt": str(args.out / "receipt.json")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
