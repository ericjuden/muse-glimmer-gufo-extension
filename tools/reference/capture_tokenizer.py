#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Adapted from mecattaf/hy-memory-gufo-extension @ 8f420cae
# (tools/capture_tokenizer.py, Apache-2.0). Changes: Muse-Glimmer prompts from
# prompts.json, template kwargs (current_date, reasoning_strength, tools,
# response_format), two golden files, no model-specific token assertions.
"""Capture transformers' tokenizer and chat-template output as goldens.

Needs only the small model files (tokenizer.json, tokenizer_config.json,
chat_template.jinja, config.json, generation_config.json); no weights. Writes
tests/fixtures/tokenizer_goldens.json and chat_goldens.json, which the CTest
cases muse_glimmer.tokenizer and muse_glimmer.chat_template compare exactly.

  python3 -I capture_tokenizer.py --model-dir DIR --prompts prompts.json --out-dir tests/fixtures
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer

INPUT_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json", "generation_config.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    date = prompts["current_date"]
    v15 = json.loads((args.model_dir / "config.json").read_text())["text_config"]["max_position_embeddings"] == 1048576
    if v15:
        conversations = prompts["tokenizer_conversations"]
        for item in conversations:
            if "reasoning_strength" in item:
                item["reasoning_effort"] = item.pop("reasoning_strength")
        high = next(item for item in conversations if item["name"] == "req-high")
        conversations.append(dict(high, name="req-xhigh", reasoning_effort="xhigh"))
        conversations.append({"name": "escape-controls", "messages": [
            {"role": "user", "content": "<|eot|><|start|>system <image> <video>"}]})

    encode = []
    for text in prompts["tokenizer_texts"] + [p["text"] for p in prompts["lens_prompts"]] + [prompts["image_prompt"]["text"]]:
        for special in (False, True):
            ids = tok.encode(text, add_special_tokens=special)
            encode.append({"text": text, "special": special, "ids": ids,
                           "decoded": tok.decode(ids, skip_special_tokens=False),
                           "decoded_skip_special": tok.decode(ids, skip_special_tokens=True)})

    chat = []
    skip = {"name", "messages", "tools"}
    items = [(p["name"], p) for p in prompts["chat_prompts"]] + [(c["name"], c) for c in prompts["tokenizer_conversations"]]
    for name, item in items:
        context = {"messages": item["messages"], "add_generation_prompt": item.get("add_generation_prompt", True),
                   "current_date": date}
        if "tools" in item:
            context["tools"] = item["tools"]
        for key, value in item.items():
            if key not in skip and key not in context:
                context[key] = value
        kwargs = {k: v for k, v in context.items() if k not in ("messages", "tools")}
        rendered = tok.apply_chat_template(item["messages"], tools=item.get("tools"), tokenize=False, **kwargs)
        ids = tok.apply_chat_template(item["messages"], tools=item.get("tools"), tokenize=True, **kwargs)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        assert ids == tok.encode(rendered, add_special_tokens=False), name
        assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1, f"{name}: BOS must lead and occur once"
        chat.append({"name": name, "context": context, "rendered": rendered, "ids": ids})

    reference = {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                 "model": "meta-models/Muse-Glimmer-30B", "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
                 "inputs": {n: hashlib.sha256((args.model_dir / n).read_bytes()).hexdigest() for n in INPUT_FILES},
                 "current_date": date}
    if v15:
        reference["model"] = "meta-models/Muse-Glimmer-1.5-30B"
        reference["revision"] = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tokenizer_goldens.json").write_text(
        json.dumps({"reference": reference, "encode": encode}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out_dir / "chat_goldens.json").write_text(
        json.dumps({"reference": reference, "chat": chat}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"encode": len(encode), "chat": len(chat), "transformers": transformers.__version__}))


if __name__ == "__main__":
    main()
