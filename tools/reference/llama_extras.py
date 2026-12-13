#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Information runs on the pinned llama.cpp CPU build, through llama-server (loopback, random port).

  python3 -I llama_extras.py draft --llama-server BIN --model GGUF --draft GGUF --prompts prompts_draft.json \\
      --out draft_llama.json [--threads 16] [--draft-max 15]
  python3 -I llama_extras.py image --llama-server BIN --model GGUF --mmproj GGUF --image PNG \\
      --out image_llama.json [--threads 16]

draft: for each draft prompt, render messages (+ tools) with the GGUF chat template (POST /apply-template),
  run it greedily for 256 new tokens twice, once with the DFlash drafter (--spec-type draft-dflash,
  --spec-draft-n-max 15) and once without, and save drafted/accepted counts, ids and whether the two id
  lists are equal. Acceptance figures are information, not a gate.
image: one chat request with the synthetic image and the reference image prompt, 16 greedy tokens (gate V-Q
  reference): ids and text. The server applies the template and the multimodal markers itself.
CPU only: -ngl 0, --no-mmproj-offload; the build has no GPU backend.
"""
import argparse
import base64
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, binary, args, log):
        self.port = free_port()
        self.log = open(log, "wb")
        self.proc = subprocess.Popen([binary, "--host", "127.0.0.1", "--port", str(self.port), "-ngl", "0",
                                      "--parallel", "1", "--no-webui", *args],
                                     stdout=self.log, stderr=subprocess.STDOUT)

    def wait(self, timeout=1800):
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited with %s" % self.proc.returncode)
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(3)
        raise RuntimeError("llama-server not ready")

    def post(self, path, body, timeout=3600):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def draft(a):
    prompts = json.loads(Path(a.prompts).read_text())
    out = {"schema": "muse-glimmer-draft-llama-v1", "runner": "llama-server b11719 CPU",
           "flags": {"spec_type": "draft-dflash", "spec_draft_n_max": a.draft_max, "spec_draft_sampling": "greedy",
                     "temperature": 0, "threads": a.threads},
           "prompts_sha256": __import__("hashlib").sha256(Path(a.prompts).read_bytes()).hexdigest(), "runs": {}}
    log = Path(a.out).with_suffix(".server.log")
    for mode in ("drafted", "plain"):
        extra = ["-m", a.model, "-t", str(a.threads), "-c", "2048", "--temp", "0", "--top-k", "1", "--seed", "1"]
        if mode == "drafted":
            extra += ["--spec-type", "draft-dflash", "--spec-draft-model", a.draft, "--spec-draft-n-max",
                      str(a.draft_max), "--spec-draft-ngl", "0"]
        srv = Server(a.llama_server, extra, str(log) + "." + mode)
        try:
            srv.wait()
            for p in prompts["draft_prompts"]:
                body = {"messages": p["messages"]}
                if "tools" in p:
                    body["tools"] = p["tools"]
                rendered = srv.post("/apply-template", body)["prompt"]
                t0 = time.time()
                r = srv.post("/completion", {"prompt": rendered, "n_predict": p["max_new_tokens"], "temperature": 0,
                                             "top_k": 1, "seed": 1, "return_tokens": True, "cache_prompt": False,
                                             "ignore_eos": False})
                t = r.get("timings", {})
                out["runs"].setdefault(p["name"], {"rendered_prompt": rendered})[mode] = {
                    "tokens": r.get("tokens"), "n_generated": r.get("tokens_predicted"),
                    "draft_n": t.get("draft_n", 0), "draft_n_accepted": t.get("draft_n_accepted", 0),
                    "predicted_per_second": t.get("predicted_per_second"), "stop_type": r.get("stop_type"),
                    "wall_s": round(time.time() - t0, 1), "text_head": (r.get("content") or "")[:200]}
        finally:
            srv.close()
    for name, run in out["runs"].items():
        d, pl = run.get("drafted", {}), run.get("plain", {})
        run["ids_equal_drafted_vs_plain"] = d.get("tokens") == pl.get("tokens")
        dn = d.get("draft_n") or 0
        run["acceptance_rate"] = (d.get("draft_n_accepted", 0) / dn) if dn else None
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def image(a):
    b64 = base64.b64encode(Path(a.image).read_bytes()).decode()
    srv = Server(a.llama_server, ["-m", a.model, "--mmproj", a.mmproj, "--no-mmproj-offload", "-t", str(a.threads),
                                  "-c", "2048", "--temp", "0", "--top-k", "1", "--seed", "1"],
                 str(Path(a.out).with_suffix(".server.log")))
    try:
        srv.wait()
        r = srv.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe this image in one sentence."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
            "max_tokens": 16, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False,
            "logprobs": True, "top_logprobs": 1, "reasoning_format": "none"})
    finally:
        srv.close()
    choice = r["choices"][0]
    out = {"schema": "muse-glimmer-image-llama-v1", "runner": "llama-server b11719 CPU, mmproj-kquant.gguf",
           "tokens": [e.get("id") for e in (choice.get("logprobs") or {}).get("content", [])], "text": choice["message"].get("content"),
           "finish_reason": choice.get("finish_reason"), "reasoning_content": choice["message"].get("reasoning_content"), "usage": r.get("usage")}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("draft", "image"):
        p = sub.add_parser(name)
        p.add_argument("--llama-server", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--threads", type=int, default=16)
        if name == "draft":
            p.add_argument("--draft", required=True)
            p.add_argument("--prompts", required=True)
            p.add_argument("--draft-max", type=int, default=15)
        else:
            p.add_argument("--mmproj", required=True)
            p.add_argument("--image", required=True)
    a = ap.parse_args()
    {"draft": draft, "image": image}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
