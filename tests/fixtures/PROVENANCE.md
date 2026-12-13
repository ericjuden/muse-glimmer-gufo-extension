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

## Tiny fixture (`tiny/`), added by package P3

Generated, not downloaded. Regeneration (CPU, in a Python environment with the versions below):

    python3 -I tools/reference/make_tiny.py --out tests/fixtures/tiny

Environment: Python 3.13.16, torch 2.14.1 (CPU), transformers 5.17.0, safetensors 0.8.0;
seed 20261213 (each parameter is seeded by seed XOR crc32(parameter name)). Model
weights are BF16 as saved by `save_pretrained`; both captures run eager attention.
The weights are deterministic; the BF16 capture can differ in last bits across
torch builds (its test is a loose check). The FP32 capture is what the 1e-5 gate uses.

| Fixture | SHA-256 |
| --- | --- |
| `tiny/model/config.json` | `ee14491c397f7cac4e0bc9baadb07a6e0959534354f2b782b5c2040014eb6f37` |
| `tiny/model/model.safetensors` | `aba71f759d139390b370865751975a126cf6fe02b77f1a035b5e617cff17cdb0` |
| `tiny/capture_fp32.safetensors` | `80621d2d65195f4abae7dc7845aeab61ea389c17e5d84d34ea224c450c1a4e64` |
| `tiny/capture_bf16.safetensors` | `88ab1ccd9e73eb8015ee3ec006039292c8310b0e58e0130054259c6af9c7bd91` |
| `tools/reference/make_tiny.py` (generator) | `fc9fa4f9698050e5f972a808eaca529ea57b5f0650230dd163e15f1dc8e582cb` |

The whole `tiny/` directory is 588 KB. Capture tensors: `ids.<case>`, `taps.<case>`
[8][T][48], `logits.<case>` [T][256], `greedy.<case>` [8] for cases `short` (T=12) and
`window` (T=24), plus `mask.window` [24][24] uint8 in the FP32 file.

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

## Engine numerics tables (`engine_tables.safetensors`), added by package P4

Generated, not downloaded, on the compute host on the CPU (no device), from
the committed `config.json`:

    python -I tools/reference/capture_engine_tables.py \
        --config tests/fixtures/config.json \
        --out tests/fixtures/engine_tables.safetensors

Environment: torch 2.14.1 (CPU), transformers 5.17.0
(`modeling_muse_glimmer.py` SHA-256
`e69eb21d6efd815a48499d4d0e4180afda2f443beb441a734d50efc2cf83f975`, recorded
in the file's metadata), safetensors 0.8.0; random samples seeded with
20261213. Contents: `softcap`, `silu`, `sigmoid` (BF16 result bits for each
of the 65,536 BF16 inputs, computed with the model's own torch operations),
`rope.*` (inverse frequencies and BF16 cos/sin of
`MuseGlimmerTextRotaryEmbedding` for head_dim 128 and 8 at 18 positions),
`round.*` (FP32 to BF16 casts, including exact ties) and `rsqrt.*`,
`pow_half.output` (`torch.rsqrt` and `torch.pow(x, -0.5)`). Read by
`muse_glimmer.engine_numerics` (host) and `muse_glimmer.gpu.tiny` G7 (device).

| Fixture | SHA-256 |
| --- | --- |
| `engine_tables.safetensors` (504,438 bytes) | `56f70392011e280975f09f7cb2afb1fd422b66cdccf7f6ab4ed3bcc7fb161df1` |
| `tools/reference/capture_engine_tables.py` (generator) | `47df5291d61744793743ae4df1aeb363da7dbd0876164c587a9c885635c388ff` |

CPU torch's vectorised transcendental functions can differ by one FP32 ulp
across builds; the tests count such differences separately ("explained") and
cap them.
