#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Copy capture.json to docs/artifacts/reference-v1.json with host paths scrubbed.

  python3 -I publish_capture_json.py CAPTURE.json docs/artifacts/reference-v1.json

Drops the "paths" block and replaces any absolute path left in a string by
"<path>/<last component>".
"""
import json
import re
import sys

PATH = re.compile(r"(?<![\w.~$}-])/(?:[\w.@+-]+/)+([\w.@+-]+)")


def scrub(value):
    if isinstance(value, str):
        return PATH.sub(lambda m: "<path>/" + m.group(1), value)
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if k != "paths"}
    return value


def main() -> None:
    source, target = sys.argv[1:3]
    data = scrub(json.load(open(source, encoding="utf-8")))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
