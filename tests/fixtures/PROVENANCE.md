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
