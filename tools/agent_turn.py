#!/usr/bin/env python3
"""The agent-turn benchmark of the quantized Muse-Glimmer-30B over loopback.

Own work (MIT). A tool-calling agent sends the same long prefix (system prompt,
tool schemas, earlier turns) with every request. This script sends the two
synthetic turns of tests/fixtures/agent to a running `gufo serve llm` (or
starts one) and reports, per turn: time to first token, prompt tokens read,
prompt tokens the provider reused from the previous request, decode tokens per
second after the first token and the draft counters.

  turn 1  cold: the first request of the server (a long prompt, nothing kept)
  turn 2  turn 1 plus the assistant's tool call and a tool result: the
          provider keeps the shared prefix (Session::Prefill) and reads only
          the rest

The provider refuses the native `tools` field and tool messages, so the
fixture is flattened (`flatten`) into plain system, user and assistant text:
the schemas go into the system text, a tool call becomes an assistant
`<tool_call>` block, a tool result a user `<tool_response>` block. The
flattening is per message, so turn 2 starts with exactly turn 1's text.

Where the numbers come from:
  * time to first token: first content event of the stream, from the request.
  * prompt tokens read: usage.prompt_tokens (what the host counted).
  * reused: the provider's one log line per request, `muse_glimmer: prefill
    prompt_tokens=N reused=R appended=A`, read from the server log (the
    script's own server log, or --server-log FILE); the host has no field for
    it (usage.prompt_tokens_details.cached_tokens stays 0 and is reported as
    `host_cached`).
  * decode tokens/s: (completion tokens - 1) over the time between the first
    and the last content event; drafting publishes several tokens per event,
    so the figure is the same as bench_decode.py's.
  * draft counters: usage.draft_tokens and usage.draft_tokens_accepted.

Use --history-records to extend the fixed fixture with archived manifests.
The server log supplies the actual token counts. --adaptive, --q4-kv and --w4a8
select the corresponding provider options when launching Gufo.

`--fresh-compare` (R-1 served): after turn 1 and turn 2 on one server it stops
the server, starts a new one with the same settings, sends turn 2 directly
and compares the generated text with the reused turn 2. A mismatch exits 1.

`--chain-reply` replaces the fixture's fixed assistant tool call in turn 2
by the text the model answered in turn 1 (what a real agent does); the shared
prefix then also covers the generated tokens.

    agent_turn.py --base-url http://127.0.0.1:8748 --out OUT [--draft-max 15]
    agent_turn.py --gufo-bin GUFO --extensions-dir DIR --model-dir DIR \\
        --out OUT --prefill exact --draft-max 15 --fresh-compare
    agent_turn.py --selftest      # scripted local server, no model, no gufo

Loopback only; Python standard library only. Run on the compute host inside
runtime-test with the GPU allowed (a hardware step).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = "muse-glimmer-30b-ud-q4-k-xl"
LOOPBACK = "127.0.0.1"
DEFAULT_PORT = 8760
FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "agent"
REUSE_LINE = re.compile(r"muse_glimmer: prefill prompt_tokens=(\d+) reused=(\d+) appended=(\d+)")

TOOL_INSTRUCTIONS = (
    "\n\n# Tools\n\nYou may call one tool at a time. The tools are described by the JSON "
    "schemas below, one per line. To call a tool, answer with a block\n"
    "<tool_call>{\"name\": <tool name>, \"arguments\": <arguments object>}</tool_call>\n"
    "and nothing after it. The result comes back in a <tool_response> block.\n\n")


def flatten(body: dict) -> list[dict]:
    """The fixture's messages as plain system, user and assistant messages."""
    schemas = "\n".join(json.dumps(tool, separators=(",", ":")) for tool in body.get("tools", []))
    out = []
    for message in body["messages"]:
        role, content = message["role"], message.get("content") or ""
        if role == "system" and schemas:
            content = content + TOOL_INSTRUCTIONS + schemas
        elif role == "assistant" and message.get("tool_calls"):
            blocks = []
            for call in message["tool_calls"]:
                function = call["function"]
                blocks.append("<tool_call>" + json.dumps(
                    {"name": function["name"], "arguments": json.loads(function["arguments"])},
                    separators=(",", ":")) + "</tool_call>")
            content = (content + "\n" if content else "") + "\n".join(blocks)
        elif role == "tool":
            role = "user"
            content = "<tool_response>" + content + "</tool_response>"
        out.append({"role": role, "content": content})
    return out


def load_turns(directory: Path) -> tuple[dict, dict]:
    turns = []
    for name in ("agent_turn1.json", "agent_turn2.json"):
        turns.append(json.loads((directory / name).read_text()))
    return turns[0], turns[1]


def with_history(turn: dict, count: int) -> dict:
    """Add the same earlier archived records to both turns without altering the task."""
    if not count:
        return turn
    if count < 0 or count > 1000:
        raise ValueError("--history-records must be between 0 and 1000")
    messages = list(turn["messages"])
    if messages[0]["role"] != "system":
        raise ValueError("the history fixture needs an initial system message")
    records = [
        f"Archive KF-{10000 + i}: basket BSK-{(17 * i) % 93:02d}, envelope ENV-{(7 * i) % 61:02d}, "
        f"{i % 6 + 2} seats, {i % 23 + 31} minutes, manifest closed."
        for i in range(count)
    ]
    text = messages[0]["content"] + "\n\nArchived flights from 2029, for reference only.\n" + "\n".join(records)
    messages[0] = {**messages[0], "content": text}
    return {**turn, "messages": messages}


def chain_reply(turn1: dict, turn2: dict, reply: str) -> dict:
    """Turn 2 with the model's own answer in place of the fixture's assistant tool call."""
    n1 = len(turn1["messages"])
    messages = list(turn2["messages"])
    # messages[n1] is the fixture's assistant tool call: swap in the model's text.
    messages[n1] = {"role": "assistant", "content": reply}
    return {**turn2, "messages": messages}


def count_tokens(tokenizer_json: Path, messages: list[dict]) -> int:
    """Rough prompt size: the tokenizer over the message texts plus 6 per message."""
    from tokenizers import Tokenizer  # optional dependency, only for --tokenizer-json
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    return sum(len(tokenizer.encode(m["content"]).ids) + 6 for m in messages)


# ---- servers --------------------------------------------------------------------------------------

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
            time.sleep(1 if timeout < 60 else 2)
    raise SystemExit("server did not become ready")


class GufoServer:
    """A `gufo serve llm` started by this script."""

    def __init__(self, args, port: int, tag: str, out: Path):
        with socket.socket() as probe:
            probe.bind((LOOPBACK, port))
        self.log_path = out / f"server-{tag}.log"
        self.log = open(self.log_path, "wb")
        command = [str(args.gufo_bin), "serve", "llm", "--model", str(args.model_dir),
                   "--served-model-name", args.model, "--host", LOOPBACK, "--port", str(port),
                   "--sessions", "1", "--cache-ram-bytes", "off", "--muse-ctx", str(args.context),
                   "--muse-draft-max", str(args.draft_max)]
        if args.adaptive:
            command.append("--muse-draft-adaptive")
        if args.q4_kv:
            command.append("--muse-q4-kv")
        if args.w4a8:
            command.append("--muse-w4a8")
        if args.draft_model:
            command += ["--muse-dflash", str(args.draft_model)]
        if args.tokenizer_dir:
            command += ["--muse-tokenizer", str(args.tokenizer_dir)]
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "GUFO_EXTENSIONS_DIR": str(args.extensions_dir)})
        self.base = f"http://{LOOPBACK}:{port}"

    def stop(self) -> None:
        self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


class ScriptedHandler(BaseHTTPRequestHandler):
    """The self-test server: words are tokens, the reply is a function of the whole prompt, and the
    prefix kept from the previous request is computed as the provider's Session does."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # silence
        pass

    def _send(self, code: int, body: bytes, kind: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self._send(200, json.dumps({"data": [{"id": MODEL}]}).encode())
        else:
            self._send(404, b"{}")

    def do_POST(self):
        state = self.server.state
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        words = [w for m in body["messages"] for w in (m["role"] + " " + m["content"]).split()]
        history = state["history"]
        common = 0
        while common < min(len(history), len(words) - 1) and history[common] == words[common]:
            common += 1
        digest = hashlib.sha256(" ".join(words).encode()).hexdigest()
        reply = [f"w{digest[i:i + 3]}" for i in range(0, 3 * body.get("max_tokens", 16), 3)][:body.get("max_tokens", 16)]
        with open(state["log"], "a") as log:
            log.write(f"muse_glimmer: prefill prompt_tokens={len(words)} reused={common} appended={len(words) - common}\n")
        state["history"] = words + reply[:-1]
        usage = {"prompt_tokens": len(words), "completion_tokens": len(reply),
                 "prompt_tokens_details": {"cached_tokens": 0},
                 "draft_tokens": 3 * len(reply), "draft_tokens_accepted": len(reply)}
        events = [json.dumps({"choices": [{"delta": {"content": f"{t} "}}]}) for t in reply]
        events.append(json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}], "usage": usage}))
        payload = "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"
        time.sleep(0.01 * (len(words) - common) / 100)
        self._send(200, payload.encode(), "text/event-stream")


class ScriptedServer:
    def __init__(self, port: int, tag: str, out: Path, diverge: bool = False):
        self.log_path = out / f"server-{tag}.log"
        self.log_path.write_text("")
        self.httpd = ThreadingHTTPServer((LOOPBACK, port), ScriptedHandler)
        self.httpd.state = {"history": [], "log": str(self.log_path), "diverge": diverge}
        self.process = None
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://{LOOPBACK}:{port}"

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# ---- requests -------------------------------------------------------------------------------------

def stream_once(base: str, model: str, messages: list, max_tokens: int, timeout: float, effort: str | None = None) -> dict:
    body = {"model": model, "messages": messages, "stream": True, "temperature": 0,
            "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
    request = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    start = time.monotonic()
    stamps, text, usage, finish = [], [], None, None
    reasoning_digest, first_content = hashlib.sha256(), None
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
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if piece or reasoning:
                    stamps.append(time.monotonic() - start)
                if reasoning:
                    reasoning_digest.update(reasoning.encode())
                if piece:
                    if first_content is None:
                        first_content = stamps[-1]
                    text.append(piece)
                finish = choice.get("finish_reason") or finish
    return {"first_content_s": first_content, "reasoning_digest": reasoning_digest.hexdigest(),
            "stamps": stamps, "text": "".join(text), "usage": usage or {}, "finish_reason": finish,
            "total_s": time.monotonic() - start}


def read_reuse(log_path: Path | None, skip: int) -> tuple[dict | None, int]:
    """The reuse line of the next request in the server log (lines after the first `skip`)."""
    if log_path is None or not log_path.exists():
        return None, skip
    lines = REUSE_LINE.findall(log_path.read_text(errors="replace"))
    if len(lines) <= skip:
        return None, skip
    prompt, reused, appended = (int(v) for v in lines[skip])
    return {"prompt_tokens": prompt, "reused": reused, "appended": appended}, skip + 1


def summarise(run: dict, reuse: dict | None) -> dict:
    usage = run["usage"]
    tokens = usage.get("completion_tokens") or 0
    stamps = run["stamps"]
    row = {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": tokens,
           "finish_reason": run["finish_reason"], "ttft_s": round(stamps[0], 3) if stamps else None,
           "total_s": round(run["total_s"], 3), "events": len(stamps),
           "host_cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
           "reused": reuse["reused"] if reuse else None, "appended": reuse["appended"] if reuse else None}
    if len(stamps) >= 2 and stamps[-1] > stamps[0] and tokens > 1:
        row["tokens_per_s_after_first"] = round((tokens - 1) / (stamps[-1] - stamps[0]), 3)
    drafted = usage.get("draft_tokens") or 0
    accepted = usage.get("draft_tokens_accepted") or 0
    row["draft_tokens"], row["draft_tokens_accepted"] = drafted, accepted
    row["acceptance"] = round(accepted / drafted, 4) if drafted else None
    if run["first_content_s"] is not None:
        row["first_content_s"] = round(run["first_content_s"], 3)
    row["reasoning_sha256"] = run["reasoning_digest"]
    row["text_sha256"] = hashlib.sha256(run["text"].encode()).hexdigest()
    return row


def show(label: str, row: dict) -> None:
    print(f"{label:<22} prompt {row['prompt_tokens']!s:>6} reused {row['reused']!s:>6}  ttft {row['ttft_s']!s:>8} s  "
          f"decode {row.get('tokens_per_s_after_first', 'n/a')!s:>8} tok/s  "
          f"drafted {row['draft_tokens']:>5} accepted {row['draft_tokens_accepted']:>5}")


# ---- the run --------------------------------------------------------------------------------------

def make_server(args, index: int, tag: str, out: Path):
    if args.selftest:
        return ScriptedServer(args.port + index, tag, out)
    return GufoServer(args, args.port + index, tag, out)


def two_turns(args, base: str, log_path: Path | None, turn1: dict, turn2: dict, receipt: dict) -> dict:
    """Turn 1 then turn 2 on the server at `base`. Returns the rows and the turn 2 messages sent."""
    skip = 0
    if args.warmup:
        stream_once(base, args.model, [{"role": "user", "content": "Say hello."}], 8, args.timeout, args.reasoning_effort)
        skip = len(REUSE_LINE.findall(log_path.read_text(errors="replace"))) if log_path and log_path.exists() else 0
    messages1 = flatten(turn1)
    run1 = stream_once(base, args.model, messages1, args.max_tokens, args.timeout, args.reasoning_effort)
    reuse1, skip = read_reuse(log_path, skip)
    row1 = summarise(run1, reuse1)
    show("turn 1 (cold)", row1)
    second = chain_reply(turn1, turn2, run1["text"]) if args.chain_reply else turn2
    messages2 = flatten(second)
    run2 = stream_once(base, args.model, messages2, args.max_tokens, args.timeout, args.reasoning_effort)
    reuse2, skip = read_reuse(log_path, skip)
    row2 = summarise(run2, reuse2)
    show("turn 2 (reused)", row2)
    if row2["reused"] is None:
        print("  (no `muse_glimmer: prefill` line in the server log: reuse not measured)")
    return {"turn1": row1, "turn2": row2, "messages2": messages2, "text2": run2["text"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="output directory (must not exist)")
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--history-records", type=int, default=0,
                        help="additional archived manifests shared by both turns")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--q4-kv", action="store_true")
    parser.add_argument("--w4a8", action="store_true")
    parser.add_argument("--prefill", choices=("exact",), default="exact")
    parser.add_argument("--draft-max", type=int, default=15, help="--muse-draft-max, 0 to 15")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--fresh-compare", action="store_true",
                        help="restart the server for turn 2 and compare the generated text")
    parser.add_argument("--chain-reply", action="store_true", help="turn 2 carries the model's turn 1 answer")
    parser.add_argument("--warmup", action="store_true", help="a short request before turn 1")
    parser.add_argument("--tokenizer-json", type=Path,
                        help="count the flattened prompt tokens with this tokenizer.json (needs `tokenizers`)")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--model", default=MODEL, help="served model id")
    parser.add_argument("--base-url", help="use one running loopback server (no restart: no --fresh-compare)")
    parser.add_argument("--server-log", type=Path, help="log of the --base-url server, for the reuse lines")
    parser.add_argument("--gufo-bin", type=Path)
    parser.add_argument("--extensions-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--load-timeout", type=float, default=1800)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--selftest", action="store_true",
                        help="run against a scripted in-process server (no model, no gufo)")
    args = parser.parse_args()

    if args.selftest:
        return selftest(args)
    if not args.out:
        raise SystemExit("--out is required")
    if args.out.exists():
        raise SystemExit("--out must not exist")
    if not 0 <= args.draft_max <= 15:
        raise SystemExit("--draft-max is 0 to 15")
    turn1, turn2 = load_turns(args.fixtures)
    if args.base_url:
        if args.adaptive or args.w4a8 or args.q4_kv:
            parser.error("--adaptive, --q4-kv and --w4a8 require a server started by this tool")
        host = args.base_url.split("//", 1)[-1].split(":")[0].split("/")[0]
        if host not in (LOOPBACK, "localhost", "[::1]"):
            raise SystemExit("loopback only")
        if args.fresh_compare:
            raise SystemExit("--fresh-compare restarts the server: use --gufo-bin, not --base-url")
    elif not (args.gufo_bin and args.extensions_dir and args.model_dir):
        raise SystemExit("need --gufo-bin, --extensions-dir and --model-dir (or --base-url)")
    elif not 1024 <= args.port <= 65535 - 4 or args.port <= 8731 < args.port + 4:
        raise SystemExit("use a private port range (two ports are used, not 8731)")
    return run(args, turn1, turn2)


def run(args, turn1: dict, turn2: dict) -> int:
    turn1 = with_history(turn1, args.history_records)
    turn2 = with_history(turn2, args.history_records)
    args.out.mkdir(parents=True)
    receipt = {"schema": "muse_glimmer.agent-turn.v1", "status": "running", "model": args.model,
               "reasoning_effort": args.reasoning_effort,
               "history_records": args.history_records, "adaptive": args.adaptive, "w4a8": args.w4a8, "q4_kv": args.q4_kv,
               "prefill": args.prefill, "draft_max": args.draft_max, "context": args.context,
               "max_tokens": args.max_tokens, "chain_reply": args.chain_reply, "rows": {}}
    if args.tokenizer_json:
        receipt["flattened_tokens_estimate"] = {
            "turn1": count_tokens(args.tokenizer_json, flatten(turn1)),
            "turn2": count_tokens(args.tokenizer_json, flatten(turn2))}
        print("flattened prompt tokens (estimate):", receipt["flattened_tokens_estimate"])

    def save():
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    code, server = 0, None
    try:
        if args.base_url:
            base, log_path = args.base_url.rstrip("/"), args.server_log
        else:
            server = make_server(args, 0, "reused", args.out)
            base, log_path = server.base, server.log_path
        receipt["load_s"] = round(wait_ready(base, server.process if server else None, args.load_timeout), 2)
        done = two_turns(args, base, log_path, turn1, turn2, receipt)
        receipt["rows"] = {"turn1": done["turn1"], "turn2": done["turn2"]}
        save()
        if args.fresh_compare:
            server.stop()
            server = make_server(args, 1, "fresh", args.out)
            wait_ready(server.base, server.process, args.load_timeout)
            run2 = stream_once(server.base, args.model, done["messages2"], args.max_tokens, args.timeout, args.reasoning_effort)
            reuse, _ = read_reuse(server.log_path, 0)
            fresh = summarise(run2, reuse)
            show("turn 2 (fresh server)", fresh)
            same = run2["text"] == done["text2"]
            reasoning_equal = fresh["reasoning_sha256"] == done["turn2"]["reasoning_sha256"]
            receipt["rows"]["turn2_fresh"] = fresh
            receipt["fresh_compare"] = {"text_equal": same, "reasoning_equal": reasoning_equal,
                                        "reused_tokens_turn2": done["turn2"]["reused"],
                                        "gate": "R-1 (hard, exact mode)"}
            print("R-1 served: reused turn 2 text", "EQUAL" if same else "DIFFERS", "to the fresh server's")
            if (not same or not reasoning_equal or not fresh["completion_tokens"] or not run2["text"]
                    or not done["turn2"]["reused"] or fresh["reused"] != 0):
                code = 1
        receipt["status"] = "passed" if code == 0 else "reuse-check-failed"
    except (urllib.error.URLError, OSError, SystemExit) as failure:
        receipt["status"] = "failed"
        receipt["failure"] = str(failure)
        code = 1
    finally:
        if server is not None:
            server.stop()
        save()
    print(json.dumps({"status": receipt["status"], "receipt": str(args.out / "receipt.json")}))
    return code


def selftest(args) -> int:
    """The whole flow against the scripted server: reuse measured from its log, fresh compare equal."""
    import tempfile
    turn1, turn2 = load_turns(args.fixtures)
    args.max_tokens = 24
    args.port = DEFAULT_PORT + 40
    args.fresh_compare = True
    args.base_url = None
    for chain in (False, True):
        args.chain_reply = chain
        with tempfile.TemporaryDirectory() as scratch:
            args.out = Path(scratch) / "out"
            args.load_timeout = 30
            if run(args, turn1, turn2) != 0:
                print("selftest: FAILED")
                return 1
            receipt = json.loads((args.out / "receipt.json").read_text())
            r2 = receipt["rows"]["turn2"]
            r1 = receipt["rows"]["turn1"]
            if not (r1["reused"] == 0 and r2["reused"] and r2["reused"] > 0.5 * r2["prompt_tokens"]
                    and receipt["fresh_compare"]["text_equal"] and receipt["rows"]["turn2_fresh"]["reused"] == 0):
                print("selftest: FAILED (reuse figures)", r1["reused"], r2["reused"])
                return 1
    print("selftest: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
