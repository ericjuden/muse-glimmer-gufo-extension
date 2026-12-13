# muse_glimmer

Gufo extension for Meta's Muse-Glimmer-30B on the GPU (HIP, gfx1151). Release
0.3.1 adds unsloth's **UD-Q6_K_XL** GGUF (26.3 GB) beside the UD-Q4_K_XL file
of 0.3.0 (15.9 GB). Both run with the **DFlash drafter** (1.6 GB) for
speculative decoding and the K-quant vision projector. The original BF16
safetensors model (0.1.0) and the Jacobian lens (0.2.0) are still in the
extension, unchanged. There is no CPU provider: the CPU code in this repository
is for tests and references only.

**Status of 0.3.1: measured on the device (gfx1151, Gufo 0.41.0).**

- **UD-Q6_K_XL:** passes every parity gate written for it against llama.cpp
  (section "UD-Q6_K_XL" below). Decode is 8.1 tokens/s undrafted and up to
  20.4 tokens/s with the drafter on a tool-calling turn. The model takes
  27.2 GB of device memory.
- **UD-Q4_K_XL (0.3.0):** decode is 12.3 tokens/s undrafted and up to
  24.6 tokens/s served with the drafter on a tool-calling turn (20.9 on prose).
  The model takes 17.0 GB of device memory, and the drafter 1.9 GB more. Two
  of its 0.3.0 parity gates fail as written (Q-T3 5 of 8, Q-T5 from layer 25)
  and are reported with their numbers.
- **Both files:** drafted and undrafted greedy ids are identical. Prefill is
  slow (about 100 to 108 tokens/s at 512 tokens).

Details: [docs/QUALITY.md](docs/QUALITY.md), [docs/STATUS.md](docs/STATUS.md).

## Releases

- **0.3.1** (this tree): model id `muse-glimmer-30b-ud-q6-k-xl` (UD-Q6_K_XL)
  in the same provider, with the same drafter, projector and tokenizer as the
  Q4 model. The one-row Q8_0 product now uses the sixteen-row kernel's
  accumulation order, so its bits match the drafted rows.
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

The ladder (Q4 from the clean 0.3.0 speed job, whose Q4 arithmetic is unchanged in 0.3.1; Q6 from
`muse-q2-ladder-20261213T110234Z`). The llama.cpp column is the article's decode figure at depth 0, not our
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

    gufo extension install https://github.com/mecattaf/muse-glimmer-gufo-extension@v0.3.0
    gufo model install muse-glimmer-30b-ud-q4-k-xl   # 18.9 GB: main GGUF, drafter, projector and tokenizer files
    gufo model install muse-glimmer-30b              # BF16, 59.6 GB, pinned revision 1297fd7d
    gufo model install muse-glimmer-30b-jlens        # the BF16 files plus the 4.5 GB lens, revision 71d8434f

Install runs the explicit Cargo fetch first (see Build requirements); the
build itself then needs no network.

## Build requirements

- A Gufo SDK for API 0.3.76 or later (tested against Gufo 0.41.0), Linux.
- ROCm with HIP, **hipBLAS and hipBLASLt** CMake packages (`hip`, `roc::hipblas`,
  `roc::hipblaslt`); configure stops with a message naming a missing one.
- **Rust 1.88 or newer** (`cargo`, `rustc`): the tokenizer (Hugging Face
  tokenizers and MiniJinja) is a locked Rust static library. The crates are not
  vendored. Fetch them once with `cargo fetch --locked --manifest-path
  src/muse_glimmer/tokenizer-rs/Cargo.toml` (into `CARGO_HOME`); the build uses
  `cargo --frozen`, so it never touches the network. Configure prints the command
  when the crates are missing.
- A GPU with about 19 GB free for the quantized model with the drafter
  (measured at context 8192: 17.0 GB for the model, 1.9 GB more for the
  drafter, 3.8 GB more for the image tower on the first image; peak GTT 23.5
  GB with all three);
  about 57 GB for BF16 text (61 GB with image input, computed) and about 62 GB
  for the lens (61.5 GB measured).

## Use

The quantized model with the drafter (a directory holding the three GGUF files;
the tokenizer files come from the model's own install or `--muse-tokenizer`):

    gufo serve llm --model <gguf dir> --sessions 1 --muse-tokenizer <tokenizer dir> \
        [--muse-ctx 8192] [--muse-draft-max 4] [--muse-dflash <file>] [--muse-mmproj <file>]
    gufo prompt --model <gguf dir> --muse-tokenizer <tokenizer dir> -p "Hello"

`--muse-draft-max N` (0 to 15) sets the draft length: **15 for tool-calling
turns, 3 to 4 for prose**; 0 turns drafting off and the drafter is not loaded.
Unset, it is 4 when the drafter is present. The drafter never changes the
output: every published token is one draw of the host sampler on the same
logits an undrafted run would use. The tokenizer component is
`tokenizer.json` and `tokenizer_config.json` of the official model repository
(`--muse-tokenizer`); the chat template is the one embedded in the GGUF (an
older revision than the official one: [docs/RUNNER.md](docs/RUNNER.md)).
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

The quantized engine (`GgufEngine`, `src/muse_glimmer/gguf/`) uploads the GGUF's
Q4_K, Q5_K, Q6_K and Q8_0 blocks as stored and multiplies them with Gufo's exact
sixteen-row K-quant kernels (vendored, MIT: `third_party/gufo-qwen-kernels/`),
so a row's result does not depend on how many rows share the launch; attention
and norms are written per row in a fixed order. The drafter (`draft/hip/`) is
plain DFlash: five blocks reading the target's layer outputs 1, 13, 25, 37 and
49, one pass over the anchor and up to 15 mask rows, the target's own head for
the argmax. The graph of both is written down, with llama.cpp b11719 file and
line, in [docs/MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md).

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

- **Quantized model (0.3.0).** Measured on gfx1151 only. Q-T3 and Q-T5 fail
  as written against llama.cpp (docs/QUALITY.md); prefill is slow (about 108
  tokens/s at 512 tokens, 32 s for a 1925-token prompt). Context default 8192,
  maximum 32768 (only 8192 measured); one session; greedy decoding is what was
  measured; no native `tools` field (tool definitions go in the system text);
  the reasoning channel is not split; the GGUF's embedded chat template lacks
  two later changes of the official one (docs/RUNNER.md). Image input for the
  quantized model is on by default (`MUSE_GLIMMER_GGUF_IMAGE_INPUT`): its
  answer on the test image matches llama.cpp's 16 tokens as text, and the
  K-quant projector's features are 0.138 from the official BF16 tower.
  UD-Q6_K_XL (0.3.1): every gate written for it passes; drafted speeds are
  lower than Q4's (section "UD-Q6_K_XL").
- **BF16 model (0.1.0).** 55.7 GB of weights, served as published.
- **Slow dense decode (BF16).** All 30 billion parameters are read for every
  token: 3.4 to 3.5 tokens/s measured.
- **Context.** Default 8192 tokens, maximum 32768 (`--muse-ctx`); 131072 is not
  offered. The cache costs 52 KiB per token.
- **One session** at a time (`--sessions 1`); prefix reuse is the session's own.
- **No tools.** Requests with tools, tool messages or tool calls are refused.
- **Reasoning text is not split.** The model's channel markup is returned
  inside the reply.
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

`api_version >= 0.3.76`; the module is rebuilt for each Gufo release. Gufo is
included only through `<gufo/ext/...>`. One header is outside the promised API,
listed in [docs/HEADERS.md](docs/HEADERS.md).

| Gufo | Commit | API | Date | Result |
| --- | --- | --- | --- | --- |
| 0.41.0 | 06aea4c2 | 0.3.76 | 2026-12-13 | SDK-route install; device gates, `gufo serve llm` and `gufo prompt` measured for BF16 and for the quantized model with the drafter (docs/QUALITY.md); lens gate L1 and `gufo serve decision` measured (docs/LENS.md) |

## Tests

    tools/dev/check.sh lint
    W=<work root> sh tools/dev/build.sh          # in-tree build, all targets
    W=<work root> sh tools/dev/cpu-tests.sh      # all CPU tests, one ctest run

Device tests (`muse_glimmer.gpu.*`) and the exact job commands are in
[docs/RECIPES.md](docs/RECIPES.md). The release procedure is
[docs/RELEASING.md](docs/RELEASING.md).

## Licence and independence

MIT for this code; the adapted parts carry Apache-2.0 or BSD-3-Clause terms
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The model weights are
Apache-2.0 from the model's own repository and are not part of this repository.
The lens file (`eyes-ml/Muse-Glimmer-30B_jacobian-lens`) is Apache-2.0 from its
own repository and is not part of this repository either.

This is an independent community extension. It is not made, reviewed or
endorsed by Meta or by the Gufo project. It was written with Claude Code.
