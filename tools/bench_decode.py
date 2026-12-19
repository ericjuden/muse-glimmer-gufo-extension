#!/usr/bin/env python3
"""Decode speed and draft acceptance of the quantized Muse-Glimmer-30B over loopback.

Own work (MIT). Measures Gufo's decode rate and draft acceptance with
greedy sampling, one loopback request at a time. A DFlash step can publish
several tokens at once and the stream parser can buffer channel markers.
Version 2 receipts use completion_tokens / (usage.gufo.decode_ms / 1000).
They record server TTFT, first nonempty stream event (reasoning or content)
and first answer content separately. has_answer means non-whitespace content
was streamed. A reasoning-only run measures decode speed, not answer quality.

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

For 1.5, set --model to the matching ID and use --reasoning-effort low.
--adaptive and --w4a8 select settings on a launched server. The receipt
contains separate hashes for streamed content and reasoning, with total wall
time including prompt processing and server overhead for each request.
The warmup and repeated requests can leave a shared prefix on the device.
Use reused/appended from the server log for the actual work. Gufo's prompt
count includes that prefix. With --base-url, supply --server-log to measure it.

Run on the compute host inside runtime-test with the GPU allowed (a hardware
step); it needs no network and no tools besides the Python standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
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
REUSE_LINE = re.compile(rb"muse_glimmer: prefill prompt_tokens=(\d+) reused=(\d+) appended=(\d+)")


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
    if len({p["name"] for p in prompts}) != len(prompts):
        raise SystemExit("prompt names must be unique for output comparison")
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


def request_reuse(log_path: Path, offset: int) -> dict:
    """Only accept the single prefill appended during our own request."""
    with log_path.open("rb") as log:
        log.seek(offset)
        lines = REUSE_LINE.findall(log.read())
    if len(lines) != 1:
        raise ValueError(f"expected one new prefill in {log_path}, saw {len(lines)}")
    prompt, reused, appended = map(int, lines[0])
    if reused + appended != prompt or not appended:
        raise ValueError("inconsistent Muse prefill counters")
    return {"prompt_tokens": prompt, "reused": reused, "appended": appended}


def stream_once(base: str, model: str, messages: list, max_tokens: int, timeout: float,
                effort: str | None = None, log_path: Path | None = None) -> dict:
    """One greedy streamed request: the timestamps of output events and the usage block."""
    body = {"model": model, "messages": messages, "stream": True, "temperature": 0,
            "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
    request = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    offset = log_path.stat().st_size if log_path else 0
    start = time.monotonic()
    reasoning = hashlib.sha256()
    first_content = None
    stamps, text, usage, timings, finish = [], [], {}, {}, None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                raise ValueError("Gufo returned an error in the stream")
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                thought = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if thought:
                    reasoning.update(thought.encode())
                if piece or thought:
                    stamps.append(time.monotonic() - start)
                if piece:
                    if first_content is None:
                        first_content = stamps[-1]
                    text.append(piece)
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("stream ended before [DONE]")
    elapsed = time.monotonic() - start
    reuse = request_reuse(log_path, offset) if log_path else None
    return {"reasoning_sha256": reasoning.hexdigest(), "stamps": stamps, "text": "".join(text),
            "first_content_s": first_content, "usage": usage, "timings": timings, "reuse": reuse,
            "finish_reason": finish, "total_s": elapsed}


def summarise(run: dict) -> dict:
    usage = run["usage"]
    gufo = usage.get("gufo") or {}
    timings = run["timings"]
    reuse = run["reuse"]
    prompt = usage.get("prompt_tokens") or 0
    tokens = usage.get("completion_tokens") or 0
    stamps = run["stamps"]
    if prompt <= 0 or tokens <= 0 or not stamps or run["finish_reason"] not in ("stop", "length"):
        raise ValueError("stream missing token counts, output events or a normal finish")
    if reuse and reuse["prompt_tokens"] != prompt:
        raise ValueError("provider prefill and usage prompt counts disagree")
    if timings.get("predicted_n", tokens) != tokens:
        raise ValueError("Gufo timing and usage completion counts disagree")
    # Use the same numerator and denominator as Gufo's chat usage. SSE event
    # boundaries do not identify how many tokens the first step published.
    decode_ms = gufo.get("decode_ms", timings.get("predicted_ms"))
    rate = usage.get("completion_tokens_per_second")
    if decode_ms is not None and decode_ms > 0:
        rate = 1000 * tokens / decode_ms
    first_content = run["first_content_s"]
    row = {"total_s": round(run["total_s"], 3), "reasoning_sha256": run["reasoning_sha256"],
           "text_sha256": hashlib.sha256(run["text"].encode()).hexdigest(),
           "has_answer": bool(run["text"].strip()),
           "completion_tokens": tokens, "prompt_tokens": prompt, "finish_reason": run["finish_reason"],
           "first_output_event_s": round(stamps[0], 3), "events": len(stamps),
           "first_content_s": round(first_content, 3) if first_content is not None else None,
           "host_ttft_ms": gufo.get("ttft_ms"), "host_decode_ms": decode_ms,
           "host_prefill_ms": gufo.get("prefill_ms", timings.get("prompt_ms")),
           "host_cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", usage.get("cached_tokens")),
           "reused": reuse["reused"] if reuse else None, "appended": reuse["appended"] if reuse else None,
           "decode_tokens_per_s": round(rate, 3) if rate else None,
           "draft_rounds": gufo.get("draft_rounds", timings.get("draft_rounds"))}
    drafted = usage.get("draft_tokens") or 0
    accepted = usage.get("draft_tokens_accepted") or 0
    if not 0 <= accepted <= drafted:
        raise ValueError("invalid Gufo draft counts")
    row["draft_tokens"], row["draft_tokens_accepted"] = drafted, accepted
    row["acceptance"] = round(accepted / drafted, 4) if drafted else None
    if timings:
        row["gufo_timings"] = timings
    return row


def start_server(args, draft_max: int, port: int, out: Path):
    with socket.socket() as probe:
        probe.bind((LOOPBACK, port))
    log = open(out / f"server-draft{draft_max}.log", "wb")
    command = [str(args.gufo_bin), "serve", "llm", "--model", str(args.model_dir),
               "--served-model-name", args.model, "--host", LOOPBACK, "--port", str(port),
               "--sessions", "1", "--cache-ram-bytes", "off", "--muse-ctx", str(args.context),
               "--muse-draft-max", str(draft_max)]
    if args.w4a8:
        command.append("--muse-w4a8")
    if args.adaptive:
        command.append("--muse-draft-adaptive")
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
    parser.add_argument("--server-log", type=Path, help="prefill log of the --base-url server")
    parser.add_argument("--label", default="running", help="row label for --base-url")
    parser.add_argument("--gufo-bin", type=Path)
    parser.add_argument("--extensions-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--w4a8", action="store_true")
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--mmproj", type=Path, help="pass --muse-mmproj FILE (the Q6 weights directory holds no projector)")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--load-timeout", type=float, default=1800)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.repeat < 1 or args.max_tokens < 1:
        parser.error("--repeat and --max-tokens must be positive")
    if args.base_url and (args.w4a8 or args.adaptive):
        parser.error("--adaptive and --w4a8 require a server launched by this script")
    if args.server_log and not args.base_url:
        parser.error("--server-log requires --base-url")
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
        if len(set(maxima)) != len(maxima):
            raise SystemExit("duplicate draft maxima overwrite server logs, use --repeat instead")
        plan = [(str(value), value) for value in maxima]
    args.out.mkdir(parents=True)
    receipt = {"schema": "muse_glimmer.bench-decode.v2", "status": "running", "model": args.model,
               "reasoning_effort": args.reasoning_effort,
               "adaptive": None if args.base_url else args.adaptive,
               "w4a8": None if args.base_url else args.w4a8,
               "context": None if args.base_url else args.context,
               "max_tokens": args.max_tokens, "repeat": args.repeat,
               "prompts": [p["name"] for p in prompts], "rows": []}

    def save():
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    code = 0
    try:
        for index, (label, draft_max) in enumerate(plan):
            process, base = None, (args.base_url or "").rstrip("/")
            log_path = args.server_log
            if draft_max is not None:
                # a port per server: the previous server's closed connections hold its port in
                # TIME_WAIT, so binding it again fails with "Address already in use"
                process, base = start_server(args, draft_max, args.port + index, args.out)
                log_path = args.out / f"server-draft{draft_max}.log"
            try:
                loaded = wait_ready(base, process, args.load_timeout)
                # one short request first: the first request after a load is cold
                stream_once(base, args.model, [{"role": "user", "content": "Say hello."}], 8, args.timeout, args.reasoning_effort)
                for prompt in prompts:
                    for repeat in range(args.repeat):
                        run = stream_once(base, args.model, prompt["messages"], args.max_tokens,
                                          args.timeout, args.reasoning_effort, log_path)
                        row = {"draft_max": draft_max, "label": label, "prompt": prompt["name"],
                               "repeat": repeat + 1, "load_s": round(loaded, 2), **summarise(run)}
                        receipt["rows"].append(row)
                        save()
                        print(f"{label:>8} {prompt['name'][:24]:<24} "
                              f"{row['decode_tokens_per_s']!s:>9} tok/s  "
                              f"has_answer={row['has_answer']}  "
                              f"drafted {row['draft_tokens']:>5} accepted {row['draft_tokens_accepted']:>5}  "
                              f"acceptance {row['acceptance']}")
            finally:
                stop_server(process)
        # greedy output must not depend on the draft maximum
        by_prompt: dict = {}
        for row in receipt["rows"]:
            identity = (row["prompt_tokens"], row["text_sha256"], row["reasoning_sha256"],
                        row["completion_tokens"], row["finish_reason"])
            by_prompt.setdefault(row["prompt"], set()).add(identity)
        same = all(len(v) == 1 for v in by_prompt.values())
        receipt["greedy_text_independent_of_draft_max"] = same if len(plan) > 1 else None
        receipt["status"] = "passed" if same else "outputs-differ"
        code = 0 if receipt["status"] == "passed" else 1
    except (http.client.HTTPException, urllib.error.URLError, OSError, SystemExit, ValueError) as failure:
        receipt["status"] = "failed"
        receipt["failure"] = str(failure)
        code = 1
    finally:
        save()
    print(json.dumps({"status": receipt["status"], "receipt": str(args.out / "receipt.json")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
