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

## Vision goldens (`vision/`, package P6)

Generated, not downloaded: `tools/reference/make_image_goldens.py` (own work,
MIT) run on the compute host, CPU only, with the environment of
`tools/reference/env-vision.nix` (Python 3.13.16, torch 2.14.1, torchvision
0.29.1, Pillow 12.3.0, transformers 5.17.0, numpy 2.5.3; torch CPU capability
AVX512). Inputs are made by `tools/reference/vision_patterns.py` (integer
pattern and LCG noise; no downloaded image). For each case the script runs the
real `MuseGlimmerImageProcessor` (from `processor_config.json` above) and
asserts that its own decomposition (smart_resize, torch uint8 antialiased
Lanczos resize, rescale/normalise, patchify) reproduces the processor's
`pixel_values` exactly before writing anything.

- `image_goldens.json`: per case the target size, grid, image tokens, SHA-256
  of the resized RGB8 image and of `pixel_values` (FP32 little-endian), and
  how far Pillow's LANCZOS would be from the processor's resize.
- `*.png` (inputs) and `resized_*.png` (the processor's resized image, stored
  when under 400 KB) are lossless PNG written by Pillow.
- `pixel_values_gray_45x45.safetensors`: the full `pixel_values` of the
  smallest case.
- `smart_resize.txt`: `smart_resize(h, w, 28, 4096)` for every h, w in 1..64,
  2,500 random sizes and edge cases.
- `resize_sweep.txt`: SHA-256 of the torch uint8 Lanczos resize of LCG noise
  for 60 shapes (including 1-pixel sides and upscales).

| Fixture | SHA-256 |
| --- | --- |
| `vision/gray_45x45.png` | `860c07611488d46b6d1f030b334cdd152178e53a64a9861f775ca4e6f6cb9e73` |
| `vision/image_goldens.json` | `9b68a8eb481880f397723acf05a62b70427142f0598f7b55365475e259b0b7a3` |
| `vision/noise_37x50.png` | `9d1c2b05cc77ef6eb88052b1c6c57177ff6b6c7a78039a954d8125eced667f23` |
| `vision/odd_211x333.png` | `d437c370445833659ea1d7cd145a108649b03f32e07b518521274f5588bfab2d` |
| `vision/pixel_values_gray_45x45.safetensors` | `0120ebbfe6587f697874ae1f8c7c4b1f15839ed9d7a572adf54b6b7ae69df48f` |
| `vision/resized_gray_45x45.png` | `8a9a484bdcf30b674076b91a4a8dfd397127f11f1a97a6c9931981e9e21bb7d3` |
| `vision/resized_noise_37x50.png` | `1d202f674183da5eeddaec373141cc5cbc836ae39668c8d4fc3b9da6d068539f` |
| `vision/resized_odd_211x333.png` | `78a9c54ef3967243a0b75039facc4b4d1b2d042df80219356fff68064fca32a0` |
| `vision/resized_rgba_64x96.png` | `e07620568f90035b499779c99408db4d3e2b3f018b78ab8ad8f811f85f01a9e8` |
| `vision/resized_square_448.png` | `701dc0e26441bea71ea2533b37a65ac5d2c0aa124508c004e6fdf05345ea3ece` |
| `vision/resized_wide_90x700.png` | `4221ceee5faba143e76ef10a9bfc5b742d6eab6d648adee07df5a1a4e10dac60` |
| `vision/resize_sweep.txt` | `922c39e157f6f097a8e11292f4a0d0d9ca3222312848bd6895d6c288e730c056` |
| `vision/rgba_64x96.png` | `760bba18c6f250d4c91b58d44f8c74ab6c71aeacbac1694b9c6dc03ade64581b` |
| `vision/smart_resize.txt` | `b1d128f3430c909af92aec000783767a913e93da12afd28a43150fad8607c3bd` |

## Tiny vision fixture (`tiny/vision_*`, package P6)

Generated, not downloaded: `tools/reference/make_tiny_vision.py` (own work,
MIT), same environment as the vision goldens, CPU only, seed 20261213. A
`MuseGlimmerModel` with a tiny random vision tower (hidden 32, 2 heads of 16,
MLP 48, 5 layers `[window x3, full, full]`, patch 2, temporal 2, merge 2,
position table 4 x 4 so the window is 4 x 4 patches, adapter 128 -> 64,
projection to 48) and a tiny text model (unused here). Parameters are drawn
from a seeded generator and rounded to BF16, so the FP32 and BF16 captures see
the same weights. Eager attention. Cases (grid h x w): `window` 10 x 6
(several and partial windows), `small` 2 x 4 (one window), `square` 8 x 8.

- `vision_config.json`: the geometry the C++ tests read, the cases and the
  transformers config used.
- `vision_model.safetensors`: the vision tower, adapter and projection in BF16
  under the checkpoint's tensor names.
- `vision_capture_fp32.safetensors`: `pixel_values`, `grid` and every stage
  (embeddings, ln_pre, each layer's output in raster order, tower, adapter,
  projection, features) of the FP32 model per case.
- `vision_capture_bf16.safetensors`: tower and features of the BF16 model
  (built as `from_pretrained(dtype=bfloat16)` builds it: BF16 parameters, FP32
  RoPE `inv_freq`).

The generator also asserts that two images packed in one call equal the
separate calls (max abs 1.3e-6).

| Fixture | SHA-256 |
| --- | --- |
| `tiny/vision_capture_bf16.safetensors` | `23ef41bc0243b37e8ca5015f87456729b0756124a3aaf6c8fa7fcb6acd66f225` |
| `tiny/vision_capture_fp32.safetensors` | `d45f173aff429b5fa8918690c52c8e7a72776e2fa792c0f4ca19ebbdecebdc0c` |
| `tiny/vision_config.json` | `69e3a65b206a43e95e03c2c696a2b0597dc644818bcb519657372538f10cc4fa` |
| `tiny/vision_model.safetensors` | `71b9cd43b2a71c1c003dfc73906da153310e4ed3b1786d5db6e1b8cd9eb7df2e` |

## Lens fixtures (`lens/`), added by package P7 (branch `lens`)

Generated, not downloaded. Regeneration (CPU, the compute host reference environment: Python 3.13.16, torch 2.14.1, safetensors
0.8.0, numpy 2.5.3; reads `tests/fixtures/tiny/`):

    python3 -I tools/reference/make_lens_fixtures.py --tiny tests/fixtures/tiny --out tests/fixtures/lens

Seed 20261214 (layer `l` uses seed + `l`). `lens_dict.pt` and `lens_stacked.pt` are `torch.save` files (zip, stored
entries, pickle protocol 2) of 7 binary16 matrices `48 x 48` (source layers 0 to 6 of the 8-layer tiny model) with
`n_prompts` 5: the first in the layout of the real lens file (a dict of matrices), the second with `J` as one
`(7, 48, 48)` tensor. The `neg_*` files are refusal cases: `neg_proto4.pt` was saved with pickle protocol 4,
`neg_global.pt` names `os.system` instead of `torch.HalfStorage`, `neg_float.pt` names `torch.FloatStorage`.
`golden_readout.json` is the card's formula in float64 numpy on `capture_fp32.safetensors` (top 10 ids and
probabilities at positions 0, T/2 and T-1 for every source layer, and the anchor's own top 10).
`torch.save` embeds a serialization id; regenerating may change the `.pt` bytes, not their content.

| Fixture | SHA-256 |
| --- | --- |
| `lens/golden_readout.json` | `4d83013231ba2e742460afd255f3b7b08794ecc9b35a022d3c1b893f83adadc3` |
| `lens/lens_dict.pt` | `7f6d934fdf26b85c4327725d3aaeeac48437d1993dd1fce47032f0687ae4ddc7` |
| `lens/lens_stacked.pt` | `5a0ebd4521730bdbb340f07c5df20ad19e57974edfbd38c6a16bba7d1cc0e6fa` |
| `lens/neg_float.pt` | `cdd68518df7094bd8b5e2c0d58c2651b9f16416e5cc041974ef01492e5a1f1d8` |
| `lens/neg_global.pt` | `da10f1d12963fef8ea5fda1af55a4871b2324fca3b48a402bf4ed5bca1e4c3c5` |
| `lens/neg_proto4.pt` | `585e245a69046f377e09b50c9274f038166ed6ed915f37c768e878e291b55a85` |
| `tools/reference/make_lens_fixtures.py` (generator) | `7be6c706e4ca93ac03f44018d12ab2b1a25a62f995d58c5395a4b47884ca297f` |

## Tiny DFlash drafter fixtures (`tiny_dflash/`), added by package Q4 (branch `q4/draft-core`)

Generated, not downloaded. Regeneration (CPU, reference environment: Python 3.13.16, torch 2.14.1, numpy 2.5.3, gguf-py from
the llama.cpp b11719 tree):

    python3 -I tools/reference/make_tiny_dflash.py --gguf-py <llama.cpp>/gguf-py --out tests/fixtures/tiny_dflash

Seed 20261213. `tiny_dflash.gguf` is a drafter with the real file's layout at a small size (hidden 256, 2 blocks, 2 heads x 128,
1 KV head, FFN 512, target layer inputs [2, 6], block size 4, window 8, mask id 7): the matrices are random valid packed
Q4_K / Q6_K blocks (Q6_K for `attn_v` and `ffn_down`), the norms are random around 1. The target's embedding (512 x 256), its
head and the context features are not stored: both the generator and the tests rebuild them from a splitmix64 stream. The
capture holds the FP32 torch result of the graph in `docs/MODEL-CONTRACTS.md` for five scenarios (hidden rows, proposals; top-2
margin of at least 0.05 enforced) and three bit-exact dequantization checks.

| Fixture | SHA-256 |
| --- | --- |
| `tiny_dflash/tiny_dflash.gguf` | `a139a93e4e6e27c2d06b4f3b8199d88e2c4688a9e45be6891467bf902e48fa9c` |
| `tiny_dflash/dflash_capture_fp32.safetensors` | `a91f5e174b5761107999208304c9c606a4325a032d24055f33a6c18350ee6652` |

## Tiny K-quant GGUF fixture (`tiny/tiny_q4*`), added by package q4/cpuref

Generated, not downloaded. Regeneration (CPU, seconds; needs a clone of
`https://github.com/ggml-org/llama.cpp` at tag `b11719`, commit
`5aeac37a35b44fde4bdffaec9159f2fcb253b622`, of which only `gguf-py/` is used):

    python3 -I tools/reference/make_tiny_gguf.py --llama-cpp LLAMA_CPP_B11719 \
        --out tests/fixtures/tiny --fp32-out tiny_q4_fp32.safetensors

Environment: Python 3.13.16, numpy 2.5.3, torch 2.14.1 (CPU), safetensors; seed
20261213 (each tensor is seeded by seed XOR crc32(name)); the two prompts are the first
seeded draws whose eight greedy steps all have a top-1 / top-2 logit gap of at least
0.1 (draw 2 for `short`, draw 1 for `window`). Two runs gave identical bytes.

| Fixture | Bytes | SHA-256 |
| --- | --- | --- |
| `tiny/tiny_q4.gguf` | 3,187,296 | `0a2ef6b36acef436884230b50fb6007b3e9fdeb05f25b61ad899290d8fec36c3` |
| `tiny/tiny_q4_capture.safetensors` | 393,208 | `763a4b7eff9308fc2a60fb89cc6863b077d790ceecfc401a7c1df5b61e370ab0` |
| `tiny_q4_fp32.safetensors` (not committed, 22 MB, `--fp32-out`) | 22,072,600 | `a12afb95eec7f7279de8efe745ad11a1c4ce4e5ac16008ba18957ee3aa5a098f` |
| `tools/reference/make_tiny_gguf.py` (generator) | | `482a9d5f147fdac6ec9096f24be871aea70513117dadbaf6ee8d1be29545ce97` |

The committed part is 3.58 MB, not under the 1.5 MB the plan asked for: the
dimensions the plan fixes (hidden 256, MLP 512, 8 layers, vocab 512) hold 5.5 million
weights, which is 3.1 MB at 4.5 bits per weight, and random packed blocks do not
compress. The FP32 dequantization is not committed; its per-tensor SHA-256 (of the
row-major float32 bytes gguf-py's `gguf.quants.dequantize` returns) is in the capture
(`sha256.<tensor>`), which is what the test compares the C++ dequantization with.

Contents of `tiny_q4.gguf`: the real header's keys (`muse-glimmer.*`, same values for
eps 9.99999747e-06, logit scale 0.1961161345243454, softcap 20, rope base 500000,
pattern UINT32 4) and its 14 tensors per block (including the F32 `attn_q_norm` and
`attn_k_norm`), `token_embd`, `output_norm`, `output`; 63 Q4_K, 3 Q5_K (`output.weight`,
`blk.2.attn_output.weight`, `blk.5.attn_output.weight`), 49 F32; a minimal gpt2 vocabulary
of 512 tokens so that llama.cpp can open it.

Capture tensors (`tiny_q4_capture.safetensors`): `ids.<case>`, `taps.<case>` [8][T][256],
`logits.<case>` [T][512], `greedy.<case>` [8] for cases `short` (T=12) and `window`
(T=24); `mask.window` [24][24] uint8 (llama.cpp's `is_masked_swa`); `sha256.<tensor>` (115
entries, 32 bytes); `probe.q6_k.{blocks,fp32}` and `probe.q8_0.{blocks,fp32}` (6 random
blocks each, for the two types the real files hold but the fixture does not).

`docs/artifacts/tiny-q4-llama-crosscheck.json` is an informational run of the real
llama.cpp b11719 CPU build on `tiny_q4.gguf` (`tools/reference/check_tiny_llama.py`):
greedy ids equal on both cases (8 of 8 each), top-1 equal at every position, last-position
relative L2 0.010 to 0.029 on the layer residuals and 0.016 / 0.036 on the logits
(llama.cpp quantizes activations to Q8_K and keeps K/V in f16; the FP32 oracle does neither).

## Agent-turn fixtures (`agent/`), added by package M5 (muse-quant-2, branch `q2/reuse`)

Generated, not downloaded. Regeneration (any Python 3, no dependencies, deterministic, a few
milliseconds):

    python3 -I tools/reference/make_agent_fixture.py --out tests/fixtures/agent

`agent_turn1.json` and `agent_turn2.json` are invented text for a made-up hot-air-balloon club:
a system prompt, 12 tool schemas, seven earlier exchanges (flight list, weather, one flight's
record, the pilot list, one pilot's week, the next day's flights, the store stock; tool results
included) and a last user message. Turn 2 is turn 1 plus the assistant's tool call
(`search_manuals`) and a tool result. Every name, number, date (2031) and phone number
(555-0142) is made up by the script; no private, personal or third-party text, no real
organisation. The files use the OpenAI chat-completions shape (`tools`, `tool_calls`, `role:
tool`); `tools/agent_turn.py` flattens them to plain text because the provider refuses the native
field. Size, measured with the model's tokenizer.json over the flattened message texts plus 6
tokens per message (the chat template's markup adds a few tokens more per message): turn 1 about
5,900 tokens (20,209 characters), turn 2 about 6,100 (21,040 characters).

| Fixture | SHA-256 |
| --- | --- |
| `agent/agent_turn1.json` | `8bbfa713d60c01d7dfbc92e151b95fc73b463d7a8c954c2f439c32e4f3f6109d` |
| `agent/agent_turn2.json` | `059609d8d9f3be69f269f26be8339e8cca476ab9331f6ad0915903c82d7f1a7a` |
| `tools/reference/make_agent_fixture.py` (generator) | `9d27503f605d14e4dc3f294b0e0d128793718d89364990962eafcd08d00edc0f` |
