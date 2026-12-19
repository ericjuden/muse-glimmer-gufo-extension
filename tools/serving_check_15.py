#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check Muse Glimmer 1.5 chat channels and error recovery on one local GPU server.

Run with Python -I. Only hashes, counts and HTTP statuses go into the receipt.
The server log stays in the output directory. This exercises an image-enabled
build using the projector and DFlash-2 assistant in the selected GGUF folder.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import runpy

TOOLS = Path(__file__).resolve().parent
serving = runpy.run_path(str(TOOLS / "serving_check.py"))
agent = runpy.run_path(str(TOOLS / "agent_turn.py"))
IMAGE = TOOLS.parent / "tests/fixtures/reference/synthetic-448.png"


def image_message(data, prompt):
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]


def channels(message):
    return (message.get("content") or "",
            message.get("reasoning") or message.get("reasoning_content") or "")


def verify(args, server, rows):
    def request(name, prompt, *, stream=False, reject=False, **kwargs):
        body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                "stream": stream, "temperature": 0, "max_tokens": 256, "reasoning_effort": "low",
                **kwargs}
        if stream:
            body["stream_options"] = {"include_usage": True}
        status, data, _, _ = serving["post"](server.base, body, 240, stream)
        rows[name] = {"status": status}
        if reject:
            if not 400 <= status < 500:
                raise RuntimeError(f"{name} expected a client error, got {status}")
            return
        if status != 200:
            raise RuntimeError(f"{name} expected 200, got {status}")
        if stream:
            if not data or data[-1] != "[DONE]":
                raise RuntimeError(f"{name} missing end of stream")
            chunks = [json.loads(d) for d in data[:-1]]
            choices = [c for chunk in chunks for c in chunk.get("choices", [])]
            parts = [channels(c.get("delta") or {}) for c in choices]
            text, reasoning = ("".join(pair[i] for pair in parts) for i in range(2))
            finish = next((c["finish_reason"] for c in choices if c.get("finish_reason")), None)
            usage = next((c["usage"] for c in reversed(chunks) if c.get("usage")), {})
        else:
            result = json.loads(data)
            choice = result["choices"][0]
            text, reasoning = channels(choice["message"])
            finish = choice["finish_reason"]
            usage = result["usage"]
        rows[name].update(prompt=usage["prompt_tokens"], generated=usage["completion_tokens"],
                          finish=finish, content_bytes=len(text.encode()),
                          reasoning_bytes=len(reasoning.encode()),
                          content_sha256=hashlib.sha256(text.encode()).hexdigest(),
                          reasoning_sha256=hashlib.sha256(reasoning.encode()).hexdigest())
        if any(marker in text + reasoning for marker in ("<|message|>", "<|eom|>", "<|start|>")):
            raise RuntimeError(f"{name} exposed a recipient marker")
        return text, reasoning

    def compare(name, prompt):
        text, reasoning = request(name, prompt)
        request(name + "_stream", prompt, stream=True)
        if rows[name] != rows[name + "_stream"]:
            raise RuntimeError(f"{name} channel, count or finish mismatch")
        if not text.strip() or rows[name]["finish"] != "stop":
            raise RuntimeError(f"{name} expected a finished answer")
        return text, reasoning

    question = "What is 17 times 6? Give only the integer."
    request("tools", question, reject=True, tools=serving["NATIVE_TOOLS"])
    request("budget", question, reject=True, reasoning_budget_tokens=0)
    request("bad_image", image_message(b"bad PNG", "Describe."), reject=True)
    pixels = IMAGE.read_bytes()
    request("oversize", image_message(pixels, " sky" * 800), reject=True)
    text, reasoning = compare("text", question)
    if "102" not in text or not reasoning:
        raise RuntimeError("expected separate reasoning and the answer 102")
    compare("image", image_message(pixels, "Describe this image in one sentence."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gufo-bin", required=True, type=Path)
    parser.add_argument("--extensions-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model", default="muse-glimmer-1.5-30b-ud-q4-k-xl")
    parser.add_argument("--port", type=int, default=19044)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draft-max", type=int, choices=range(16), default=15)
    args = parser.parse_args()
    args.context = 1024
    args.adaptive = args.draft_max > 0
    args.w4a8 = args.q4_kv = False
    args.tokenizer_dir = args.draft_model = None
    args.out.mkdir(parents=True)
    server = None
    receipt = {"schema": "muse_glimmer.serving-check-15.v1", "status": "failed",
               "model": args.model, "context": args.context, "draft_max": args.draft_max,
               "adaptive": args.adaptive, "rows": {}}
    try:
        server = agent["GufoServer"](args, args.port, "check", args.out)
        agent["wait_ready"](server.base, server.process, 180)
        verify(args, server, receipt["rows"])
        receipt["status"] = "passed"
    finally:
        if server:
            server.stop()
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Serving checks passed", args.out / "receipt.json")


if __name__ == "__main__":
    main()
