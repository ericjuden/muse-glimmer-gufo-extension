#!/usr/bin/env python3
"""Loopback serving check for muse_glimmer through `gufo serve llm`.

Adapted from mecattaf/hy-memory-gufo-extension 8f420cae tools/serving_check.py
(Apache-2.0, same author; MIT here). Changes: no dependency on the Gufo bench
harness; one non-stream request, one stream request, a stop sequence and a
context-limit error, a ~2,000-token prefill request; a JSON receipt with timings
(Gufo's own `timings` object and Server-Timing header per request).

Run on the compute host inside runtime-test with the GPU allowed (hardware
step). Only 127.0.0.1 is ever used. The script starts its own server unless
--base-url names one that is already running.

    serving_check.py --gufo-bin GUFO --extensions-dir DIR --model-dir DIR \
        --out OUT_DIR [--context 8192] [--port 8747]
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

MODEL = "muse-glimmer-30b"
DEFAULT_PORT = 8747
LOOPBACK = "127.0.0.1"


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


def post(base: str, body: dict, timeout: float, stream: bool = False):
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace"), time.monotonic() - start, None
    if not stream:
        with response:
            text = response.read().decode()
        # the 4th value of a non-stream call is the Server-Timing header (Gufo's ttft;dur=...)
        return response.status, text, time.monotonic() - start, response.headers.get("Server-Timing")
    first = None
    events = []
    with response:
        for raw in response:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if first is None:
                first = time.monotonic() - start
            events.append(payload)
            if payload == "[DONE]":
                break
    return response.status, events, time.monotonic() - start, first


def stream_text(events: list[str]) -> tuple[str, str | None]:
    text, finish = [], None
    for payload in events:
        if payload == "[DONE]":
            continue
        choice = json.loads(payload)["choices"][0]
        text.append(choice.get("delta", {}).get("content") or "")
        finish = choice.get("finish_reason") or finish
    return "".join(text), finish


def stream_timings(events: list[str]):
    """Gufo's own `timings` object from the last stream chunk that carries one."""
    found = None
    for payload in events:
        if payload == "[DONE]":
            continue
        chunk = json.loads(payload)
        if isinstance(chunk.get("timings"), dict):
            found = chunk["timings"]
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gufo-bin", type=Path)
    parser.add_argument("--extensions-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--base-url", help="an already running loopback server")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--image", type=Path,
                        help="PNG or JPEG file: adds one image chat request (needs an image-enabled build)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--load-timeout", type=float, default=1800)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("--out must not exist")
    if args.base_url:
        host = args.base_url.split("//", 1)[-1].split(":")[0].split("/")[0]
        if host not in (LOOPBACK, "localhost", "[::1]"):
            raise SystemExit("loopback only")
        base, process = args.base_url.rstrip("/"), None
    else:
        if not (args.gufo_bin and args.extensions_dir and args.model_dir):
            raise SystemExit("need --gufo-bin, --extensions-dir and --model-dir")
        if args.port == 8731 or not 1024 <= args.port <= 65535:
            raise SystemExit("use a private port (not 8731)")
        with socket.socket() as probe:
            probe.bind((LOOPBACK, args.port))
        base = f"http://{LOOPBACK}:{args.port}"
        args.out.mkdir(parents=True)
        log = open(args.out / "server.log", "wb")
        process = subprocess.Popen(
            [str(args.gufo_bin), "serve", "llm", "--model", str(args.model_dir),
             "--served-model-name", args.model, "--host", LOOPBACK,
             "--port", str(args.port), "--sessions", "1",
             # Muse-Glimmer keeps no restorable cache state (runner.cpp), so Gufo 0.41.0's RAM
             # prompt cache would get a zero grant and refuse the load; serve without RAM checkpoints.
             "--cache-ram-bytes", "off",
             "--muse-ctx", str(args.context)],
            stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "GUFO_EXTENSIONS_DIR": str(args.extensions_dir)},
        )
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": "muse_glimmer.serving-check.v1", "status": "running",
               "model": args.model, "context": args.context, "base": base,
               "max_tokens": args.max_tokens, "checks": {}, "timings_s": {}}

    def save():
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def require(ok, label, detail=None):
        receipt["checks"][label] = {"ok": bool(ok), **({"detail": detail} if detail else {})}
        save()
        if not ok:
            raise AssertionError(label)

    try:
        receipt["timings_s"]["load_to_ready"] = round(wait_ready(base, process, args.load_timeout), 3)
        question = [{"role": "user", "content": "Name three primary colours, one per line."}]

        # 1. one non-stream request (greedy, so the text is reproducible)
        status, text, took, server_timing = post(base, {"model": args.model, "messages": question,
                                                         "stream": False, "temperature": 0,
                                                         "max_tokens": args.max_tokens}, args.timeout)
        require(status == 200, "nonstream_status_200", text[:300] if status != 200 else None)
        body = json.loads(text)
        content = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        require(bool(content), "nonstream_has_text")
        receipt["timings_s"]["nonstream_request"] = round(took, 3)
        # the first request is cold (nothing cached): Gufo's timings give prefill, decode and ttft
        receipt["nonstream"] = {"finish_reason": body["choices"][0].get("finish_reason"),
                                "usage": usage, "gufo_timings": body.get("timings"),
                                "server_timing": server_timing,
                                "text": content[:400],
                                "text_sha256": hashlib.sha256(content.encode()).hexdigest()}
        if usage.get("completion_tokens"):
            receipt["nonstream"]["tokens_per_s_end_to_end"] = round(usage["completion_tokens"] / took, 3)

        # 2. one stream request; greedy, so it must equal the non-stream text
        status, events, took, first = post(base, {"model": args.model, "messages": question,
                                                  "stream": True, "temperature": 0,
                                                  "max_tokens": args.max_tokens},
                                           args.timeout, stream=True)
        require(status == 200 and events and events[-1] == "[DONE]", "stream_ends_with_done")
        streamed, finish = stream_text(events)
        require(streamed == content, "stream_equals_nonstream_greedy")
        receipt["timings_s"]["stream_request"] = round(took, 3)
        receipt["timings_s"]["stream_first_event"] = round(first, 3) if first is not None else None
        receipt["stream"] = {"events": len(events), "finish_reason": finish,
                             "gufo_timings": stream_timings(events)}

        # 3. a stop sequence: the text ends before the first "\n"
        status, text, took, _ = post(base, {"model": args.model, "messages": question,
                                            "stream": False, "temperature": 0,
                                            "max_tokens": args.max_tokens, "stop": ["\n"]},
                                     args.timeout)
        require(status == 200, "stop_status_200")
        stopped = json.loads(text)["choices"][0]
        require("\n" not in stopped["message"]["content"], "stop_sequence_cut_the_text")
        require(stopped.get("finish_reason") == "stop", "stop_finish_reason", stopped.get("finish_reason"))
        receipt["timings_s"]["stop_request"] = round(took, 3)

        # 4. context-limit error: a prompt longer than the context is refused
        filler = " ".join(["context"] * (args.context + 512))
        status, text, took, _ = post(base, {"model": args.model, "stream": False,
                                            "messages": [{"role": "user", "content": filler}],
                                            "max_tokens": 8}, args.timeout)
        require(400 <= status < 500, "context_limit_is_a_client_error", f"status {status}")
        require("context" in text.lower() or "fit" in text.lower(), "context_limit_message", text[:300])
        receipt["timings_s"]["context_limit_request"] = round(took, 3)
        receipt["context_limit"] = {"status": status, "message": text[:300]}

        # 5. the server still answers after the refusal
        status, text, _, _ = post(base, {"model": args.model, "messages": question,
                                         "stream": False, "temperature": 0,
                                         "max_tokens": 4}, args.timeout)
        require(status == 200, "serves_after_refusal")
        # 6. prefill speed on a longer prompt (about 2,000 tokens, nothing of it cached), one token out
        words = ("The quick brown fox jumps over the lazy dog while the river runs to the sea "
                 "and the wind turns the old mill on the hill. ").split()
        long_text = " ".join(words[i % len(words)] for i in range(min(1800, args.context // 3)))
        status, text, took, server_timing = post(base, {"model": args.model, "stream": False,
                                                        "temperature": 0, "max_tokens": 1,
                                                        "messages": [{"role": "user", "content": long_text}]},
                                                 args.timeout)
        require(status == 200, "prefill_long_status_200", text[:300] if status != 200 else None)
        body = json.loads(text)
        receipt["timings_s"]["prefill_long_request"] = round(took, 3)
        receipt["prefill_long"] = {"usage": body.get("usage", {}), "gufo_timings": body.get("timings"),
                                   "server_timing": server_timing}
        # 7. optional: one image chat request (image input on)
        if args.image:
            import base64
            mime = "image/jpeg" if args.image.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            data_url = f"data:{mime};base64," + base64.b64encode(args.image.read_bytes()).decode()
            status, text, took, _ = post(base, {"model": args.model, "stream": False,
                "temperature": 0, "max_tokens": args.max_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "Describe this image in one sentence."}]}]},
                args.timeout)
            require(status == 200, "image_status_200", text[:300] if status != 200 else None)
            body = json.loads(text)
            require(bool(body["choices"][0]["message"]["content"]), "image_has_text")
            receipt["timings_s"]["image_request"] = round(took, 3)
            receipt["image"] = {"usage": body.get("usage", {}), "gufo_timings": body.get("timings"),
                                "text": body["choices"][0]["message"]["content"][:400]}
        receipt["status"] = "passed"
        return_code = 0
    except (AssertionError, SystemExit) as failure:
        receipt["status"] = "failed"
        receipt["failure"] = str(failure)
        return_code = 1
    finally:
        save()
        if process is not None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
    print(json.dumps({"status": receipt["status"], "receipt": str(args.out / "receipt.json")}))
    return return_code


if __name__ == "__main__":
    sys.exit(main())
