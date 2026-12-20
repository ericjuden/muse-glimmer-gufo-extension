# muse_glimmer

Gufo extension for Meta Muse Glimmer 1.5 and 1.0 on Strix Halo (HIP, gfx1151).
Version 0.5.0 targets extension APIs 0.3.111 through 0.3.117. Build the module
with the SDK that matches your Gufo binary.

## Muse Glimmer 1.5

See [the Strix Halo results](docs/STRIX-HALO.md) for speed, memory use,
answer checks and draft lengths. The 1.5 GGUF profiles include the matching
DFlash-2 assistant, image projector and tokenizer. Choose one profile per
model directory.

| Gufo model ID | Source | When to use it |
| --- | --- | --- |
| `muse-glimmer-1.5-30b-int4-q4-k` | [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) | Official export, also reproducible from [packed INT4](docs/INT4.md) |
| `muse-glimmer-1.5-30b-ud-q4-k-xl` | [Unsloth INT4](docs/UNSLOTH.md) | Closer agreement with [the trained INT4 weights](docs/QAT.md) after BF16 rounding at the same size |
| `muse-glimmer-1.5-30b-q8-0` | [Unsloth Q8_0](docs/UNSLOTH.md) | Try the 8-bit version derived from the BF16 model |

For a local directory with the GGUFs, `tokenizer.json` and
`tokenizer_config.json`, run

```sh
gufo prompt --model /models/muse-glimmer-1.5-30b-int4-q4-k \
  --muse-draft-max 8 --muse-w4a8 --think off -t 0 \
  -p "What is the capital of Australia?"
```

After `gufo model install muse-glimmer-1.5-30b-int4-q4-k`, the installed
ID works in place of the path. The runner checks for a complete tokenizer
pair beside the GGUF, then under `tokenizer/`. An explicit
`--muse-tokenizer /models/tokenizer` takes precedence.
Set `--muse-draft-max 0` to disable speculation. The GGUF engine defaults
to FP32 projection inputs and FP16 KV storage. [Two independent options](docs/W4A8.md)
change the arithmetic and can change generated tokens.

- `--muse-w4a8` quantizes each token's input to INT8 for the target
  projections on either 1.5 INT4 profile. Omit it for Q8_0.
- `--muse-q4-kv` packs keys and values on the 13 global layers. The
  sliding-window layers and drafter keep FP16 storage.

The separate [`muse-glimmer-1.5-30b`](docs/BF16.md) model loads all 12 BF16 shards for text
and still images. Both providers use the 1.5 chat template with low,
medium, high and xhigh reasoning effort. The default is xhigh. On Gufo
without [#2190](https://github.com/gufo-org/gufo/pull/2190), `prompt` and
`chat` forward `--think off` (low effort) but omit the value of
`--reasoning-effort`. Use the HTTP API to select a specific effort on
these builds. For 1.5 chat completions Gufo separates
[reasoning and answer text](docs/RUNNER.md#template-and-reasoning-control).
Raw prompts and terminal output can show the model's channel markers.
Use reasoning effort to guide the model. A separate reasoning token
budget is unsupported on 1.5.

The model's training context is 1,048,576 positions. The extension
allocates 8,192 by default and supports up to 32,768. 1.5 serves native
tool calls (OpenAI `tools`, `tool_calls` and tool results; see
[docs/RUNNER.md](docs/RUNNER.md#tool-calls)). Video remains unsupported.
The Jacobian lens is specific to 1.0.

For extension authors, see the [Gufo extension survey](docs/EXTENSIONS.md)
and [validation criteria](docs/QUALITY.md).

## Muse Glimmer 1.0

The original providers serve Unsloth UD-Q4_K_XL and UD-Q6_K_XL with their
own drafter and projector, the original BF16 model and its Jacobian lens.
The historical results below apply to these files.

**Status of 0.4.0: measured on the device (gfx1151, Gufo 0.41.0).**

- **Faster drafted decoding, same output.** A verify pass of 2 to 8 rows now
  launches the exact kernel at width 4 or 8, not padded to sixteen (narrow
  widths, on by default). Every row keeps the sixteen-row kernel's bits, so
  drafted ids still equal undrafted ids (D1, 8 of 8 prompts at draft maxima 4
  and 15, on both files). Served on UD-Q4_K_XL, prose reaches 24.5 tokens/s at
  draft maximum 3 (0.3.0: 15.6), and a tool-calling turn reaches 25.0 at 15
  (0.3.0: 24.6) and 22.6 at 3 (0.3.0: 15.6).
- **Prefix reuse across agent turns, measured.** In the agent-turn benchmark the
  second turn reuses the first turn's 5,898 cached positions and reads 171 new
  ones. Its time to first token is 6.7 s with the drafter off; a fresh server
  takes 164.1 s on the same prompt. Reused and fresh answers have
  equal ids (gate R-1, passed with the drafter off and at 15).
- **Where the distance to llama.cpp comes from.** Layer by layer on the device,
  this engine agrees with an exact FP64-accumulating CPU run of the same GGUF
  graph to 3.3e-6. llama.cpp's own CPU run drifts away from both (3.5x from
  layer 13 to layer 51). By the rule written before the run, the cause is
  llama.cpp's CPU arithmetic, not this engine.
- **Gates that fail as written** (reported with their numbers, not restated):
  - UD-Q4_K_XL L-T2: 94.8% of all positions agree with llama.cpp, against 97%;
    100% where llama.cpp's margin is at least 1.0.
  - Image features against llama.cpp's (V-L): 0.084, against 5e-2.
  - The fast prompt route's L-T2 (F-1): 94.7%.
- **Not offered:** the fast prompt route (`--muse-prefill`). It failed F-1 and
  was slower than the exact route on the device. A later probe with BF16
  product output read 512 tokens at 225 tokens/s, but its gate was not rerun. Adaptive draft length stays
  off: it was below its speed rule.
- **Long prompts are slow to read**, unchanged from 0.3.0: about 105 tokens/s
  at 512 tokens and 31 to 35 s for 1,925 tokens. A cold 5,877-token agent
  prompt takes 157 s to its first token. Attention is most of that time (57% at
  1,925 tokens); it is the next thing to speed up.

Details: [docs/QUALITY.md](docs/QUALITY.md), [docs/STATUS.md](docs/STATUS.md).

## Releases

- **0.5.0** adds Muse Glimmer 1.5 with Meta and Unsloth INT4, Q8_0, BF16,
  DFlash-2, still images, the 1.5 template and optional INT8 activations.

- **0.4.1** declares the neutral GGUF id for compatible local files outside
  the two released quantization profiles. The runner now calls only the
  exact prefill entry point. The fast path remains in the diagnostic probe.
  Model files and the default execution path are unchanged.
- **0.4.0**:
  - Narrow verify widths 4 and 8, on by default.
  - Prefix reuse checked on the device (R-1).
  - The device half of the layer bisection.
  - Image features compared against llama.cpp's.
  - `--muse-draft-adaptive` (off by default).
  - The fast prompt route stays in the code, but the manifest does not offer it.
- **0.3.1**: model id `muse-glimmer-30b-ud-q6-k-xl` (UD-Q6_K_XL) in the same
  provider, with the same drafter, projector and tokenizer as the Q4 model.
  The one-row Q8_0 product now uses the sixteen-row kernel's accumulation
  order, so its bits match the drafted rows.
- **0.3.0**: provider `muse_glimmer_gguf` (capability
  `text_generation`, model id `muse-glimmer-30b-ud-q4-k-xl`). Four components:
  the main GGUF, the DFlash drafter (`--muse-dflash`), the vision projector
  (`--muse-mmproj`) and the tokenizer (`--muse-tokenizer`). The engine runs the
  packed K-quant blocks as stored (no dequantization at load), with FP32
  activations and a binary16 K/V cache; one arithmetic at every row count, so
  drafted and undrafted decoding give the same ids. The graph follows llama.cpp
  b11719 as a specification.
- **0.2.0**: the Jacobian lens as a second provider, `muse_glimmer_jlens`
  (capability `decision`, model id `muse-glimmer-30b-jlens`, option
  `--muse-lens`).
- **0.1.0**: Muse-Glimmer-30B BF16 text generation with image input on the GPU
  (`muse_glimmer`, model id `muse-glimmer-30b`).

## UD-Q6_K_XL

A second file of the same unsloth release is served by the same provider
(`muse_glimmer_gguf`, key `gguf:muse-glimmer`): `muse-glimmer-30b-ud-q6-k-xl`
(UD-Q6_K_XL, 26.27 GB), at the same revision as the Q4 file (`faa5b025c584`).

- **Components.** The model id has the same four components as the Q4 one: its
  own main GGUF; the same `dflash-kquant.gguf` and `mmproj-kquant.gguf`; the
  tokenizer.
- **Model id.** The id a loaded file is served under follows from its tensor
  types, not from a fixed choice.
- **Tensor types.** The file holds only types the engine already runs
  ([docs/artifacts/gguf-types-q6.md](docs/artifacts/gguf-types-q6.md)): F32
  313, Q8_0 314, Q6_K 104.

**Status: measured on the device; every gate written for it passes** (gates
written before the run, [docs/QUALITY.md](docs/QUALITY.md)):

- **Kernels (K2):** pass, with the same bits from the one-row, sixteen-row and
  grouped launches.
- **Against llama.cpp b11719 on the same file:**
  - teacher-forced top-1: 98.17%, and 401 of 401 where llama.cpp's margin is
    at least 1.0;
  - greedy ids: 8 of 8 prompts identical over 32 tokens.
- **Drafting:** drafted and undrafted ids are identical on 8 of 8 prompts at
  draft maxima 4 and 15.

| File | Device memory at context 8192: claim / measured | Load | `need_GiB` of a kit job |
| --- | ---: | ---: | ---: |
| UD-Q4_K_XL | 16.34 GB / 16.96 GB | 3.1 s | 22 |
| UD-Q6_K_XL | 26.73 GB / 27.18 GB | 5.0 to 5.4 s | 32 |

The drafter adds 1.87 GB and the image tower 3.84 GB on the first image. The
claim line printed at load is computed from the file in use: its weights are
the sum of that file's tensors.

The 0.3.1 ladder, with the launch widths of 0.3.0 (every verify pass padded to sixteen rows). The 0.4.0
figures, with narrow widths, are in "Drafted decoding and agent turns (0.4.0)" below. Q4 comes from the clean 0.3.0
speed job, whose Q4 arithmetic is unchanged in 0.3.1; Q6 from `muse-q2-ladder-20261213T110234Z`. The llama.cpp column is the article's decode figure at depth 0, not our
measurement. Drafted rows are 256-token runs at draft maxima 0 to 15; every drafted run's ids equal the undrafted
ones.

| Quant | File size (GB) | llama.cpp decode (tok/s, article) | Load (s) | Decode, no drafter, GEMV (tok/s) | Prefill 512 (tok/s) | Peak GTT (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 15.88 | 11.65 | 3.1 | 12.28 | 107.6 | 18.7 |
| UD-Q6_K_XL | 26.27 | 7.30 | 5.4 | 8.11 | 100.4 | 28.9 |

Drafted decode, prose (tokens/s; accepted draft tokens per round in brackets), draft maximum:

| Quant | max 0 | max 3 | max 4 | max 8 | max 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 11.38 | 14.93 (1.82) | 15.55 (1.95) | 16.21 (2.22) | 18.12 (2.91) |
| UD-Q6_K_XL | 7.77 | 12.77 (1.89) | 14.09 (2.22) | 14.92 (2.53) | 16.99 (3.31) |

Drafted decode, toolcall (tokens/s; accepted draft tokens per round in brackets), draft maximum:

| Quant | max 0 | max 3 | max 4 | max 8 | max 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 9.37 | 13.52 (2.22) | 14.68 (2.53) | 17.95 (3.81) | 24.36 (6.97) |
| UD-Q6_K_XL | 6.71 | 11.45 (2.17) | 12.43 (2.48) | 15.22 (3.70) | 20.37 (6.47) |

Served with the drafter at 4 (`gufo serve llm`, `muse-q2-serve-20261213T112122Z`): 13.2 tokens/s end to end on a
64-token answer (7.5 with the drafter off). Greedy texts are equal with and without the drafter.

## Drafted decoding and agent turns (0.4.0)

**Served** (`gufo serve llm` from an SDK-route install of 0.4.0, `tools/bench_decode.py`, 256 tokens, greedy,
UD-Q4_K_XL; kit `muse-q2-serve-20261213T120340Z`), against the same measurement in 0.3.0
(`muse-q4-serve-20261213T084026Z`). Tokens/s by draft maximum; acceptance in brackets:

| Prompt | max 0 | max 3 | max 4 | max 8 | max 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| prose, 0.4.0 | 11.27 | **24.47** (0.63) | 23.87 (0.53) | 18.32 (0.31) | 20.90 (0.23) |
| prose, 0.3.0 | 11.07 | 15.55 | 16.79 | 18.12 | 20.88 |
| tool call, 0.4.0 | 10.10 | 22.59 (0.77) | 21.56 (0.62) | 18.62 (0.41) | **24.98** (0.40) |
| tool call, 0.3.0 | 10.12 | 15.59 | 16.08 | 18.34 | 24.60 |

Maxima 3 and 4 gain the most (a round verifies 4 or 5 rows, now at width 4 or 8). Maxima 8 and 15 verify 9 and 16
rows, so they keep the sixteen-row launch. Prose is now fastest at maximum 3; the tool-calling turn is still
fastest at 15. The same serve job passed every serving check with the drafter off (image request included) and at 4.
UD-Q6_K_XL served from the same install (`muse-q2-serve-20261213T122242Z`) passed every serving check, drafter off
and at 4. It answered 64 tokens at 18.63 tokens/s with the drafter at 4 (0.3.1: 13.24) and 7.51 without it.

**Ladder** (`gpu.dflash --bench`, 256 tokens, greedy, narrow widths on; kits `muse-q2-ladder-20261213T121423Z`
(Q4) and `muse-q2-ladder-20261213T121804Z` (Q6), no overlap). Every drafted run's ids equal the run at maximum 0.
The llama.cpp column is the article's decode figure at depth 0, not our measurement. The same table for 0.3.1,
with every verify pass at width sixteen, is in the "UD-Q6_K_XL" section above.

| Quant | File size (GB) | llama.cpp decode (tok/s, article) | Load (s) | Decode, no drafter, GEMV (tok/s) | Prefill 512 (tok/s) | Peak GTT (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 15.88 | 11.65 | 3.1 | 12.26 | 106.6 | 18.7 |
| UD-Q6_K_XL | 26.27 | 7.30 | 5.0 | 8.11 | 100.0 | 28.9 |

Drafted decode, prose (tokens/s; accepted draft tokens per round in brackets), draft maximum:

| Quant | max 0 | max 3 | max 4 | max 8 | max 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 11.31 | 23.32 (1.82) | 22.03 (1.95) | 16.47 (2.22) | 18.30 (2.91) |
| UD-Q6_K_XL | 7.77 | 16.56 (1.89) | 17.03 (2.22) | 15.07 (2.53) | 17.12 (3.31) |

Drafted decode, toolcall (tokens/s; accepted draft tokens per round in brackets), draft maximum:

| Quant | max 0 | max 3 | max 4 | max 8 | max 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 9.25 | 18.52 (2.22) | 18.83 (2.53) | 18.09 (3.81) | 24.54 (6.97) |
| UD-Q6_K_XL | 6.71 | 14.05 (2.17) | 14.34 (2.48) | 15.29 (3.70) | 20.35 (6.47) |

Against 0.3.1 (same bench, width sixteen), prose at maximum 3 rises from 14.93 to 23.32 tokens/s on Q4 and from
12.77 to 16.56 on Q6. The tool-calling turn at 3 rises from 13.52 to 18.52 (Q4) and from 11.45 to 14.05 (Q6).
Undrafted decode, prefill and memory are unchanged.

**Agent turns** (`tools/agent_turn.py`, UD-Q4_K_XL, exact prompt route, kit `muse-q2-agent-20261213T114814Z`).
Turn 1 is a 5,877-token prompt: a system prompt with tool schemas and a user request. Turn 2 adds the
assistant's tool call and a tool result (6,069 tokens). The provider keeps the shared prefix on the device. A
fresh server given turn 2 directly is the reference (gate R-1).

| Drafter maximum | Turn 1, cold: first token | Turn 2, prefix kept: first token (reused / read) | Turn 2, fresh server: first token | Decode after the first token, turn 2 | R-1 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 156.8 s | 6.7 s (5,898 / 171) | 164.1 s | 5.5 tokens/s | equal text |
| 15 | 158.4 s | 7.5 s (5,898 / 171) | 165.6 s | 7.2 tokens/s (102 of 324 drafts accepted) | equal text |

Decode at 6,000 positions is about half the rate at short contexts, because attention reads the whole cache for
every row; on a cold prompt of this length, attention is most of the time to the first token.

**Agent settings.** Use `--muse-draft-max 15` for tool-calling turns and 3 or 4 for prose (see the tables). Prefix
reuse needs no option: the longest prefix shared with the previous request of the session stays on the device. In
0.4.0 the prompt is always read through the exact route. `--muse-prefill` is not offered: the fast route was
slower on the device and failed its gate ([docs/QUALITY.md](docs/QUALITY.md)).

## Results

### Quantized model with the drafter (0.3.0), measured

The gates were written before any result ([docs/QUALITY.md](docs/QUALITY.md),
"Quantized model (release 0.3.0)"). The oracle is llama.cpp b11719 on the CPU
with the same GGUF; the tight gates are against exact CPU dequantization.

| Check | Gate | Result |
| --- | --- | --- |
| K1 tiny K-quant model against its FP32 reference | rel L2 <= 1e-4, greedy equal | pass with an FP32 cache (1.45e-6); **4.97e-4 with the shipped binary16 cache**, greedy equal |
| G-inv appends of 1, 5, 16 rows equal single-token appends; truncate then re-append | bit-identical | pass |
| K2 each (type, shape) class of the real file against exact dequantization | rel L2 <= 1e-5 | pass, worst 2.95e-7 |
| Q-T1 token ids against llama.cpp | 8 of 8 | pass, 8 of 8 (reference side) |
| Q-T2 top-1 on confident positions; last-position logits | >= 99%; rel L2 <= 5e-2 | pass: 415 of 415; worst 3.21e-2 |
| Q-T3 32 greedy ids against llama.cpp | >= 6 of 8 identical | **fails as written: 5 of 8**; each difference at llama.cpp margin < 0.5 (0.18, 0.41, 0.19) |
| Q-T4 two device runs | identical | pass, bit-identical |
| Q-T5 residuals at layers 1, 13, 25, 37, 49, 51 | rel L2 <= 5e-2 | **fails as written** from layer 25: worst 0.247 (layer 51); layers 1 and 13 at most 2.3e-2 |
| Q-T5 restated: distance to BF16 transformers, device against llama.cpp | device <= llama.cpp | pass: ratio 0.95 to 0.99 at layers 13, 25, 37, 51 |
| D1 drafted greedy ids equal undrafted, maxima 4 and 15 | identical | pass, 8 of 8 at both |
| D2 accepted draft tokens per round, tool-calling prompt, maximum 15 | >= 4 | pass, 6.97 |
| V-Q 16 greedy ids on an image prompt (the quantized projector) | identical or first difference at margin < 0.5 | pass, compared as text (the capture holds no margins); projector features 0.138 from the official BF16 tower |

| Measure | Value |
| --- | --- |
| Load time; device memory | 3.1 s from a warm page cache (15.9 GB uploaded in 2.8 s); claim 16.34 GB at context 8192, measured 16.96 GB; drafter 1.87 GB more; image tower 3.84 GB more on the first image; peak GTT 18.9 GB serving with the drafter, 23.5 GB with an image |
| Decode tokens/s without the drafter (llama.cpp reports 11.4 to 13.8 for this file) | 12.28 (probe, 128 tokens); 11.07 served (256 tokens) |
| Decode tokens/s served with the drafter, maxima 0, 3, 4, 8, 15 (256 tokens) | prose 11.07, 15.55, 16.79, 18.12, 20.88 (acceptance 0.63 to 0.23); tool-calling 10.12, 15.59, 16.08, 18.34, 24.60 (acceptance 0.77 to 0.40) |
| Prefill tokens/s | 107.6 at 512 tokens (probe); a 1925-token prompt takes 32.2 s to its first token |

### BF16 model (0.1.0), measured

Gates were fixed before any result ([docs/QUALITY.md](docs/QUALITY.md)). The
oracle is transformers 5.17.0 on the same BF16 weights on the CPU.

| Check | Gate | Result |
| --- | --- | --- |
| T1 token ids equal to transformers, 8 prompts | exact | pass, 8 of 8 |
| T2 teacher-forced top-1 on confident positions; last-position logits | >= 99%; rel L2 <= 5e-2 | pass: 413 of 413 (100%); worst 1.08e-2 |
| T3 32 greedy ids against transformers, 8 prompts | >= 6 of 8 identical | pass, 8 of 8 |
| T4 two device runs | identical | pass, bit-identical |
| T5 residual rel L2 at layers 0, 13, 25, 37, 50, 51 | <= 5e-2 | **fails as written**: worst 0.107 (layer 51); layers 0 to 37 at most 4.6e-2 |
| T5-fp32 (restated): distance to an FP32 run, device against transformers BF16 | device <= 2 x transformers | pass: worst ratio 1.76; 0.71 to 1.27 at the residual taps |
| V1 pixel values | max abs <= 2e-2, mean <= 2e-3 | pass, exact (max abs 0) |
| V2 image features | rel L2 <= 5e-2 | **fails as written**: 0.0557 |
| V2-fp32 (restated) | device <= 2 x transformers | pass: ratio 1.25 (transformers 5.05e-2 from FP32, device 6.29e-2) |
| V3 16 greedy ids on an image prompt | identical (or first difference at a margin < 0.5) | pass, identical |
| `gufo serve llm` end to end | real requests answered | pass: non-stream, stream, stop sequence, context-limit error (400, then still serving), a 1,925-token prompt, an image request |
| L1 lens top-1 agreement over (layer, position) cells (0.2.0) | >= 95%, mean abs prob diff <= 0.02 | measured: 97.3%, 0.0012 over 1,122 cells (first run 91.2% before fix round 1; [LENS.md](docs/LENS.md) section 9) |

| Measure | Value |
| --- | --- |
| Load, 55.7 GB of BF16 text weights from local NVMe, warm page cache | 14.8 s load, 16.0 s from `gufo serve llm` start to ready |
| Device memory | 56.8 GB claimed at context 8192; GTT peak 57.3 GB for text, 61.9 GB once the image tower (3.84 GB) is loaded |
| Decode tokens/s | 3.4 to 3.5 (285 ms per token), single session |
| Prefill tokens/s; time to first token | 171 to 253 on a 65-token prompt, 879 on a 1,925-token prompt; first token after 0.71 s and 4.1 s |

Speeds were measured while unrelated CPU jobs ran on the same host; they are
not idle-host figures.

## Install

For a host with both merged Gufo CLI fixes, see the [1.5 build
instructions](docs/BUILD15.md). Skip extension installation when using
that in-tree binary. Otherwise install from this checkout with the
matching SDK. Choose only the model profiles you need.

    cargo fetch --locked --manifest-path src/muse_glimmer/tokenizer-rs/Cargo.toml
    gufo extension install .
    gufo model install muse-glimmer-1.5-30b-int4-q4-k
    gufo model install muse-glimmer-1.5-30b-ud-q4-k-xl
    gufo model install muse-glimmer-1.5-30b-q8-0
    gufo model install muse-glimmer-1.5-30b         # BF16, 59.6 GB
    gufo model install muse-glimmer-30b-ud-q4-k-xl   # 18.9 GB: main GGUF, drafter, projector and tokenizer files
    gufo model install muse-glimmer-30b-ud-q6-k-xl   # 29.3 GB: the UD-Q6_K_XL file with the same drafter, projector, tokenizer
    gufo model install muse-glimmer-30b              # BF16, 59.6 GB, pinned revision 1297fd7d
    gufo model install muse-glimmer-30b-jlens        # the BF16 files plus the 4.5 GB lens, revision 71d8434f

Use the same Cargo home for the fetch and the offline build.

## Build requirements

- A Linux Gufo SDK for APIs 0.3.111 through 0.3.117. Use 0.4.0 for Gufo 0.41.0.
- ROCm with HIP, **hipBLAS and hipBLASLt** CMake packages (`hip`, `roc::hipblas`,
  `roc::hipblaslt`); configure stops with a message naming a missing one.
- **Rust 1.88 or newer** (`cargo`, `rustc`): the tokenizer (Hugging Face
  tokenizers and MiniJinja) is a locked Rust static library. The crates are not
  vendored. Fetch them once with `cargo fetch --locked --manifest-path
  src/muse_glimmer/tokenizer-rs/Cargo.toml` (into `CARGO_HOME`); the build uses
  `cargo --frozen`, so it never touches the network. Configure prints the command
  when the crates are missing.
- For 1.5, budget 18.2 GB for INT4 or 33.2 GB for Q8 with DFlash-2 at
  8,192 positions, plus runtime overhead and additional room for images.
- For 1.0, a GPU with about 19 GB free for the quantized model with the drafter
  (measured at context 8192: 17.0 GB for the model, 1.9 GB more for the
  drafter, 3.8 GB more for the image tower on the first image; peak GTT 23.5
  GB with all three);
  about 57 GB for BF16 text (61 GB with image input, computed) and about 62 GB
  for the lens (61.5 GB measured).

## Use

The GGUF loader identifies 1.5 by the training context. For the 731-tensor
exports it uses the embedded `general.name` and the types of the 418
matrices to distinguish Meta INT4, Unsloth UD-Q4_K_XL and Unsloth Q8_0.
Renaming the file preserves its served ID. For 1.0, files containing
Q4_K use the Q4 id. Files containing Q6_K and neither Q4_K nor Q5_K use the
Q6 id. Other compatible local files use `muse-glimmer-30b-gguf`. This is a
served id only. It has no downloadable weights or separate quality claim.

The quantized model with the drafter (a directory holding the three GGUF files;
the tokenizer files come from the model's own install or `--muse-tokenizer`):

    gufo serve llm --model <gguf dir> --sessions 1 --muse-tokenizer <tokenizer dir> \
        [--muse-ctx 8192] [--muse-draft-max 4] [--muse-dflash <file>] [--muse-mmproj <file>]
    gufo prompt --model <gguf dir> --muse-tokenizer <tokenizer dir> -p "Hello"

`--muse-draft-max N` (0 to 15) sets the draft length: on 1.0, **15 for tool-calling
turns, 3 to 4 for prose**; 0 turns drafting off and the drafter is not loaded.
Unset, it is 4 when the drafter is present. The optional
[`--muse-draft-adaptive`](docs/DFLASH2.md#adaptive-verification) flag uses
1.5 INT4 proposal confidence to choose how many tokens to verify. Other
paths draft at most min(N, 2a + 3) after a round that accepted a proposals.
The host sampler selects every published token from the target logits.
The tokenizer component is
`tokenizer.json` and `tokenizer_config.json` of the official model repository
(`--muse-tokenizer`); the chat template is the one embedded in the GGUF (the
1.0 Unsloth template differs from the original in two cases, see [docs/RUNNER.md](docs/RUNNER.md)).
Details, host contract and limits: [docs/RUNNER.md](docs/RUNNER.md).

The BF16 model:

    gufo serve llm --model <model dir> --sessions 1 --cache-ram-bytes off [--muse-ctx 8192]
    gufo prompt --model <model dir> -p "Hello"
    gufo chat --model <model dir>

`--cache-ram-bytes off` is recommended: the runner keeps no restorable cache
state, so Gufo's RAM prompt cache would stay empty. The session keeps its own
cache on the device. Without the flag (and in `gufo prompt` and `gufo chat`,
which have no such option) the runner claims a fixed 16 MiB RAM cache so that
Gufo admits the load ([docs/RUNNER.md](docs/RUNNER.md)).

Chat completions are served at `/v1/chat/completions` (streaming and not).
Sampling defaults come from the model's `generation_config.json`
(temperature 1.0, top_p 0.95, top_k 64) and can be overridden per request.
Details: [docs/RUNNER.md](docs/RUNNER.md).

The Jacobian lens (0.2.0), as measured end to end on gfx1151:

    gufo serve decision --model <model dir> --muse-lens <lens dir or .pt>
    curl -s localhost:<port>/v1/systemone -d '{"text": "The Eiffel Tower is located in the city of",
      "layers": "all", "positions": "last", "top_k": 10}'

The answer lists, per layer and position, the tokens the residual is poised to
become, and the model's own top-k (`model_top`). Request and response:
[docs/LENS.md](docs/LENS.md) section 6.

## How it works

The quantized engine (`GgufEngine`, `src/muse_glimmer/gguf/`) uploads Q4_K,
Q5_K, Q6_K and Q8_0 blocks as stored. Its [vendored Gufo kernels](third_party/gufo-qwen-kernels/README.md)
use the same accumulation order for each row across launch widths. Q4_K
projections can verify an anchor plus four or eight proposals at exactly five
or nine rows. Other formats still pad these calls to eight or sixteen rows.

Both drafters read the target’s layer outputs 1, 13, 25, 37 and 49 in one
pass over an anchor and up to 15 mask rows. The [original DFlash](docs/MODEL-CONTRACTS.md)
uses the target’s head for the argmax. [DFlash-2](docs/DFLASH2.md) adds
dynamic filters and a low-rank candidate selector.

The BF16 path: a native HIP engine runs the BF16 weights unchanged: 52 decoder layers (three
sliding-window layers of 2048, then one full-attention layer without position
embedding), gated attention (a sigmoid gate on the attention output before
`o_proj`), centred RMS norms, SwiGLU MLP, a soft-capped head. Activations
follow the rounding points of the transformers BF16 graph. Weights are read in
place by bounded `pread` and uploaded once; no derived weight file is written.
The graph is specified in [docs/MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md);
the device engine is described in [docs/HARDWARE.md](docs/HARDWARE.md).

The oracle is transformers 5.17.0 on the official weights
([docs/REFERENCE.md](docs/REFERENCE.md)); a test-only FP32 CPU implementation
of the graph (never linked into a provider) and a tiny random Muse model check
the semantics without the weights. Credits to the code this was adapted from
are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[UPSTREAM.md](UPSTREAM.md).

## Limits

- **Quantized model (0.3.0 to 0.4.0).** Measured on gfx1151 only. Against
  llama.cpp, Q-T3 and Q-T5 (0.3.0) and the UD-Q4_K_XL L-T2 floor (0.4.0, 94.8%
  of all positions against 97%) fail as written. The device bisection puts the
  distance in llama.cpp's CPU arithmetic (docs/QUALITY.md). Prompt reading is
  slow: about 105 tokens/s at 512 tokens, 31 to 35 s for a 1,925-token prompt,
  157 s for a cold 5,877-token prompt. Attention dominates long prompts; reuse
  of a kept prefix avoids most of it in a conversation. Context default 8192,
  maximum 1,048,576 (measured to 52,941 tokens, section "Long context"); one session; greedy decoding is what was
  measured; no native `tools` field (tool definitions go in the system text);
  the reasoning channel is not split; the GGUF's embedded chat template lacks
  two later changes of the official one (docs/RUNNER.md). Image input for the
  quantized model is on by default (`MUSE_GLIMMER_GGUF_IMAGE_INPUT`): its
  answer on the test image matches llama.cpp's 16 tokens as text, and the
  K-quant projector's features are 0.138 from the official BF16 tower, and
  0.084 from llama.cpp's on the same pixels (V-L fails as written, 0.4.0).
  UD-Q6_K_XL (0.3.1): every gate written for it passes; drafted speeds are
  lower than Q4's (section "UD-Q6_K_XL").
- **BF16 model (0.1.0).** 55.7 GB of weights, served as published.
- **Slow dense decode (BF16).** All 30 billion parameters are read for every
  token: 3.4 to 3.5 tokens/s measured.
- **Context.** Default 8192 tokens (`--muse-ctx`). The GGUF provider takes up
  to 1,048,576, Muse Glimmer 1.5's training context; BF16 stays at 32768.
  Prompt reading slows as the context grows (75 tokens/s averaged over a
  52,941-token prompt), so a long context pays off through prefix reuse
  (docs/RUNNER.md, "Long context").
- **One session** at a time (`--sessions 1`); prefix reuse is the session's own.
- **Tools.** 1.5 serves native tool calls ([docs/RUNNER.md](docs/RUNNER.md#tool-calls));
  1.0 refuses requests with tools, tool messages or tool calls.
- **1.0 reasoning text.** The model's channel markup appears in the reply.
- **No speculative decoding for the BF16 model.** The drafter belongs to the quantized model.
- **Image input.** On by default (`MUSE_GLIMMER_IMAGE_INPUT`). V1 and V3 pass;
  V2 fails as written (0.0557 against 5e-2) and passes restated against FP32
  (docs/QUALITY.md). The 3.84 GB tower is uploaded on the first image request.
  To build text-only, see `docs/RECIPES.md`, "Text-only build".
- **Known limit, with a workaround:** a 60 GB first load over a network file
  system takes minutes (the measured loads above read from local NVMe with a
  warm page cache). Read the files once beforehand (`cat` them to
  `/dev/null`) so the service does not wait on the network while it holds the
  GPU.
- **Lens.** Fitted on raw text at positions 16 and later of 128-token prompts;
  earlier positions, chat markup and image tokens are outside the fit. Gate L1
  is a parity gate (device against transformers) on 2 prompts of 11 tokens, not
  a quality measure of the lens ([docs/LENS.md](docs/LENS.md) section 8). Up to
  2,048 prompt tokens and 4,096 read-out rows per request.

## Gufo compatibility

The 0.5.0 manifest accepts `>= 0.3.111, < 0.3.118`. Gufo is
included only through `<gufo/ext/...>`. One header is outside the promised API,
listed in [docs/HEADERS.md](docs/HEADERS.md).

| Gufo | Commit | API | Date | Result |
| --- | --- | --- | --- | --- |
| main | cf78175 | 0.3.117 | 2026-12-19 | In-tree build of both HIP probes and the DFlash-2 benchmark |
| development | 96fe7e3 | 0.3.116 | 2026-12-19 | 0.5.0 in-tree build and [CPU and GPU tests](docs/STATUS.md) |
| development | d91c00a | 0.3.111 | 2026-12-19 | 0.5.0 SDK installation and [HTTP checks](docs/STATUS.md) with 1.5 BF16 and Q4_K |
| 0.41.0 | 06aea4c2 | 0.3.76 | 2026-12-13 | 0.4.0 SDK-route install; device gates, `gufo serve llm` and `gufo prompt` measured for BF16 and for the quantized model with the drafter (docs/QUALITY.md); lens gate L1 and `gufo serve decision` measured (docs/LENS.md) |

## Tests

Run `tools/dev/check.sh lint` from the extension checkout. For 0.5.0,
follow the [in-tree build and CLI tests](docs/BUILD15.md) and the
[review guide](docs/REVIEW15.md) for CPU checks without weights.
On gfx1151, run the [DFlash-2 tests](docs/DFLASH2.md#reproduce-the-measurement)
and [HTTP serving regressions](docs/STATUS.md#serving-regressions).

The [compute-host recipes](docs/RECIPES.md) and [release notes for
maintainers](docs/RELEASING.md) document earlier releases and their test setup.

## Licence and independence

MIT for this code; the adapted parts carry Apache-2.0 or BSD-3-Clause terms
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The model weights are
Apache-2.0 from the model's own repository and are not part of this repository.
The lens file (`eyes-ml/Muse-Glimmer-30B_jacobian-lens`) is Apache-2.0 from its
own repository and is not part of this repository either.

This is an independent community extension. It is not made, reviewed or
endorsed by Meta or by the Gufo project. It was written with Claude Code.
