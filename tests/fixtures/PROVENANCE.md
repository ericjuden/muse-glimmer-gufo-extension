# Fixture provenance

Source: `https://huggingface.co/meta-models/Muse-Glimmer-30B/resolve/1297fd7dfeac4598948a5d15886968435c81c2b7/<file>`
(`meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`),
fetched 2026-12-13, committed unmodified.

| Fixture | SHA-256 |
| --- | --- |
| `config.json` | `5a9df2d8a385b3d361ab6ae68d73586f4e775033933bd0cd863fb7f3820e6a14` |
| `generation_config.json` | `1fa51889b1f8d3659802dedaa27e005b81e5c58483f13ecf13f2d97306bc6e35` |
| `processor_config.json` | `97e2a486dd9866b81f40cf4b8bc0c9ced9a7cd8a5bc65aa4cc2f4de0712dae77` |
| `model.safetensors.index.json` | `7d817b4dccb1b123fc6c1939356c65cee3a0ad462a5b821ac88280990a27d1ba` |
| `shard-headers/model-00001-of-00002.header.json` | `87f22c9544db6c223f407654f13c96fc6bef0b399136be3c1ecdba03b682d375` |
| `shard-headers/model-00002-of-00002.header.json` | `669dfd5b997dc1d709f462347731a5fca53d946a1d2b76c2e826d00f339e9b9d` |

The `shard-headers/*.header.json` files are the raw safetensors JSON header
bytes of each shard (the bytes after the 8-byte little-endian length prefix),
read with HTTP range requests (`Range: bytes=8-<8+length-1>`, length from the
first 8 bytes): shard 1 header 170,160 bytes of a 49,950,112,952-byte file,
shard 2 header 11,720 bytes of a 9,603,322,320-byte file. The weight-map test
parses them against the real file sizes, so tiling and shapes are checked
without the weights.

The four JSON files equal the hashes pinned in `models.lock.json`.

## Tokenizer and chat-template goldens (P2)

`tokenizer_goldens.json` and `chat_goldens.json` are written by
`tools/reference/capture_tokenizer.py` from `tools/reference/prompts.json`
(frozen on 2026-12-13 before any model output), run with transformers 5.17.0 and
tokenizers 0.23.2 (Python) on the model's small files at the pinned revision.
Their `reference.inputs` blocks hold the SHA-256 of each input file; all five
equal the values pinned in `models.lock.json` (`tokenizer.json` is 28 MB and is
not committed). Regenerate with:

    python3 -I tools/reference/capture_tokenizer.py --model-dir MODEL_DIR \
        --prompts tools/reference/prompts.json --out-dir tests/fixtures

`reference/synthetic-448.png` is `tools/reference/synthetic_image.py --write`
output (`pattern_v1(448)`); the SHA-256 of its raw RGB bytes is
`4a008388ce9bf03a3a527d15399de9bf9bb5d82d740de330cabd6025709f82a6`.
