#!/usr/bin/env python3
"""The agent-turn benchmark of the quantized Muse-Glimmer-30B over loopback.

Own work (MIT). A tool-calling agent sends the same long prefix (system prompt,
tool schemas, earlier turns) with every request. This script sends the two
synthetic turns of tests/fixtures/agent to a running `gufo serve llm` (or
starts one) and reports the server TTFT, first visible stream event, first
answer content, reused and appended positions, decode rate and draft counters.

  turn 1  initial request (a warmup or previous request can leave a prefix)
  turn 2  turn 1 plus the assistant's tool call and a tool result: the
          provider keeps the shared prefix (Session::Prefill) and reads only
          the rest

The provider refuses the native `tools` field and tool messages, so the
fixture is flattened (`flatten`) into plain system, user and assistant text:
the schemas go into the system text, a tool call becomes an assistant
`<tool_call>` block, a tool result a user `<tool_response>` block. The
flattening is per message, so turn 2 starts with exactly turn 1's text.

Where the numbers come from:
  * first_output_event_s includes reasoning. first_content_s starts with
    answer content. Both are measured from the client's request.
  * host_ttft_ms is Gufo's time to the first token before stream parsing.
  * prompt_tokens counts the whole prompt. appended measures new work.
  * reused: the provider's one log line per request, `muse_glimmer: prefill
    prompt_tokens=N reused=R appended=A`, read from the server log (the
    script's own server log, or --server-log FILE); the host has no field for
    it (usage.prompt_tokens_details.cached_tokens stays 0 and is reported as
    `host_cached`).
  * decode_tokens_per_s uses Gufo's full decode time. A DFlash step can
    publish many tokens together, independently of event boundaries.
  * draft counters: usage.draft_tokens and usage.draft_tokens_accepted.

Use --history-records to extend the fixed fixture with archived manifests.
The server log supplies the actual token counts. --adaptive, --q4-kv and --w4a8
select the corresponding provider options when launching Gufo.

`--fresh-compare` (R-1 served): after turn 1 and turn 2 on one server it stops
the server, starts a new one with the same settings, sends turn 2 directly
and compares the content and reasoning hashes, token counts and finish
reason with the reused turn 2. A mismatch exits 1.
The default turn 2 uses a fixed fixture. If turn 1 had no answer, the
receipt flags that and still tests turn 2 prefix reuse. has_answer means
the content channel contained non-whitespace text.

`--chain-reply` replaces the fixture's fixed assistant tool call in turn 2
by the answer content from turn 1. Separate reasoning is never replayed.

    agent_turn.py --base-url http://127.0.0.1:8748 --out OUT [--server-log FILE]
    agent_turn.py --gufo-bin GUFO --extensions-dir DIR --model-dir DIR \\
        --out OUT --prefill exact --draft-max 15 --fresh-compare
    agent_turn.py --selftest      # scripted local server, no model, no gufo

Loopback only; Python standard library only. Run on the compute host inside
runtime-test with the GPU allowed (a hardware step).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import runpy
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

# Use the same stream parser and metric definitions, including under python -I.
bench = runpy.run_path(str(Path(__file__).with_name("bench_decode.py")))
stream_once, summarise = bench["stream_once"], bench["summarise"]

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
        reply = [f"w{digest[i % 64]}" for i in range(body["max_tokens"])]
        with open(state["log"], "a") as log:
            log.write(f"muse_glimmer: prefill prompt_tokens={len(words)} reused={common} appended={len(words) - common}\n")
        state["history"] = words + reply[:-1]
        usage = {"prompt_tokens": len(words), "completion_tokens": len(reply),
                 "prompt_tokens_details": {"cached_tokens": 0},
                 "gufo": {"decode_ms": 10 * len(reply), "ttft_ms": 5, "draft_rounds": 3},
                 "draft_tokens": 3 * len(reply), "draft_tokens_accepted": len(reply)}
        # A reasoning-only first turn, or several tokens in one content event.
        omit = state["omit_initial_answer"] and not history
        events = [json.dumps({"choices": [{"delta": {"reasoning": " ".join(reply) if omit else reply[0]}}]})]
        if not omit:
            events.append(json.dumps({"choices": [{"delta": {"content": " ".join(reply[1:])}}]}))
        events += [json.dumps({"choices": [{"delta": {}, "finish_reason": "stop" if omit else "length"}]}),
                  json.dumps({"choices": [], "usage": usage})]
        payload = "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"
        time.sleep(0.01 * (len(words) - common) / 100)
        self._send(200, payload.encode(), "text/event-stream")


class ScriptedServer:
    def __init__(self, port: int, tag: str, out: Path, omit_initial_answer: bool = False):
        self.log_path = out / f"server-{tag}.log"
        self.log_path.write_text("")
        self.httpd = ThreadingHTTPServer((LOOPBACK, port), ScriptedHandler)
        self.httpd.state = {"history": [], "log": str(self.log_path), "omit_initial_answer": omit_initial_answer}
        self.process = None
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://{LOOPBACK}:{port}"

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# ---- requests -------------------------------------------------------------------------------------

def show(label: str, row: dict) -> None:
    print(f"{label:<22} prompt {row['prompt_tokens']!s:>6} reused {row['reused']!s:>6}  "
          f"first event {row['first_output_event_s']} s  first content {row['first_content_s']} s  "
          f"has_answer={row['has_answer']}  "
          f"decode {row['decode_tokens_per_s']!s:>8} tok/s  "
          f"drafted {row['draft_tokens']:>5} accepted {row['draft_tokens_accepted']:>5}")


# ---- the run --------------------------------------------------------------------------------------

def make_server(args, index: int, tag: str, out: Path):
    if args.selftest:
        return ScriptedServer(args.port + index, tag, out, omit_initial_answer=(index == 0 and not args.chain_reply))
    return GufoServer(args, args.port + index, tag, out)


def two_turns(args, base: str, log_path: Path | None, turn1: dict, turn2: dict, receipt: dict) -> list:
    """Record each turn on completion and return the exact second prompt."""
    if args.warmup:
        stream_once(base, args.model, [{"role": "user", "content": "Say hello."}], 8, args.timeout, args.reasoning_effort)
    messages1 = flatten(turn1)
    run1 = stream_once(base, args.model, messages1, args.max_tokens, args.timeout, args.reasoning_effort, log_path)
    row1 = receipt["rows"]["turn1"] = summarise(run1)
    show("turn 1", row1)
    if not row1["has_answer"]:
        if args.chain_reply:
            raise ValueError("--chain-reply needs answer content from turn 1")
        receipt["warning"] = "Turn 1 had no answer. Turn 2 tests prefix reuse with the fixed fixture."
        print(receipt["warning"])
    second = chain_reply(turn1, turn2, run1["text"]) if args.chain_reply else turn2
    messages2 = flatten(second)
    run2 = stream_once(base, args.model, messages2, args.max_tokens, args.timeout, args.reasoning_effort, log_path)
    row2 = receipt["rows"]["turn2"] = summarise(run2)
    show("turn 2", row2)
    if row2["reused"] is None:
        print("  (no `muse_glimmer: prefill` line in the server log: reuse not measured)")
    return messages2


def compare_outputs(reused: dict, fresh: dict) -> dict:
    return {"text_equal": reused["text_sha256"] == fresh["text_sha256"],
            "reasoning_equal": reused["reasoning_sha256"] == fresh["reasoning_sha256"],
            "prompt_tokens_equal": reused["prompt_tokens"] == fresh["prompt_tokens"],
            "completion_tokens_equal": reused["completion_tokens"] == fresh["completion_tokens"],
            "finish_reason_equal": reused["finish_reason"] == fresh["finish_reason"]}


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
                        help="restart for turn 2 and compare both output channels, counts and finish")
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
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.server_log and not args.base_url:
        parser.error("--server-log requires --base-url")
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
    receipt = {"schema": "muse_glimmer.agent-turn.v2", "status": "running", "model": args.model,
               "reasoning_effort": args.reasoning_effort, "history_records": args.history_records,
               "warmup": args.warmup,
               "max_tokens": args.max_tokens, "chain_reply": args.chain_reply, "rows": {}}
    for setting in ("adaptive", "w4a8", "q4_kv", "prefill", "draft_max", "context"):
        receipt[setting] = None if args.base_url else getattr(args, setting)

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
        messages2 = two_turns(args, base, log_path, turn1, turn2, receipt)
        if args.tokenizer_json:
            receipt["flattened_tokens_estimate"] = {
                "turn1": count_tokens(args.tokenizer_json, flatten(turn1)),
                "turn2": count_tokens(args.tokenizer_json, messages2)}
            print("flattened prompt tokens (estimate):", receipt["flattened_tokens_estimate"])
        save()
        if args.fresh_compare:
            server.stop()
            server = make_server(args, 1, "fresh", args.out)
            wait_ready(server.base, server.process, args.load_timeout)
            run2 = stream_once(server.base, args.model, messages2, args.max_tokens,
                               args.timeout, args.reasoning_effort, server.log_path)
            fresh = summarise(run2)
            show("turn 2 (fresh server)", fresh)
            reused = receipt["rows"]["turn2"]
            checks = compare_outputs(reused, fresh)
            receipt["rows"]["turn2_fresh"] = fresh
            receipt["fresh_compare"] = {**checks,
                                        "reused_tokens_turn2": reused["reused"],
                                        "gate": "R-1 (hard, exact mode)"}
            print("R-1 served turn 2 outputs, counts and finish", "MATCH" if all(checks.values()) else "DIFFER")
            if (not all(checks.values()) or not fresh["has_answer"]
                    or not reused["reused"] or fresh["reused"] != 0):
                code = 1
        receipt["status"] = "passed" if code == 0 else "reuse-check-failed"
    except (http.client.HTTPException, urllib.error.URLError, OSError, SystemExit, ValueError, ImportError) as failure:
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
        args.warmup = chain
        with tempfile.TemporaryDirectory() as scratch:
            args.out = Path(scratch) / "out"
            args.load_timeout = 30
            if run(args, turn1, turn2) != 0:
                print("selftest: FAILED")
                return 1
            receipt = json.loads((args.out / "receipt.json").read_text())
            r2 = receipt["rows"]["turn2"]
            r1 = receipt["rows"]["turn1"]
            if r1["has_answer"] != chain or not r2["has_answer"] or ("warning" in receipt) == chain:
                print("selftest: FAILED (answer flags)")
                return 1
            if not (r2["completion_tokens"] == 24 and r2["events"] == 2 and r2["draft_rounds"] == 3
                    and r2["host_ttft_ms"] == 5 and r2["decode_tokens_per_s"] == 100
                    and r2["first_output_event_s"] <= r2["first_content_s"]):
                print("selftest: FAILED (batched events or host timing)")
                return 1
            for key, changed in (("finish_reason", "stop"), ("completion_tokens", 23), ("reasoning_sha256", "")):
                if all(compare_outputs(r2, {**r2, key: changed}).values()):
                    print("selftest: FAILED (missed mismatch)", key)
                    return 1
            if not (r1["reused"] == 0 and r2["reused"] and r2["reused"] > 0.5 * r2["prompt_tokens"]
                    and receipt["fresh_compare"]["text_equal"] and receipt["rows"]["turn2_fresh"]["reused"] == 0):
                print("selftest: FAILED (reuse figures)", r1["reused"], r2["reused"])
                return 1
    print("selftest: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
