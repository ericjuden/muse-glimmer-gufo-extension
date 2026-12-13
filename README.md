# muse_glimmer

Gufo extension for Meta's Muse-Glimmer-30B on the GPU (HIP, gfx1151). Release
0.3.0 leads with the **quantized model**: unsloth's UD-Q4_K_XL GGUF (15.9 GB)
with the **DFlash drafter** (1.6 GB) for speculative decoding and the K-quant
vision projector. The original BF16 safetensors model (0.1.0) and the Jacobian
lens (0.2.0) are still in the extension, unchanged. There is no CPU provider:
the CPU code in this repository is for tests and references only.

**Status of 0.3.0: written, compiled and tested on the CPU only; no number of
the quantized model has been measured on the device yet.** Every result table
below says "not run yet" until the hardware unit fills it in
([docs/QUALITY.md](docs/QUALITY.md), [docs/STATUS.md](docs/STATUS.md)). Releases
0.1.0 and 0.2.0 were measured on the device; their figures are further down.

## Releases

- **0.3.0** (this tree): provider `muse_glimmer_gguf` (capability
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

## Results

### Quantized model with the drafter (0.3.0): not run yet

The gates were written before any result ([docs/QUALITY.md](docs/QUALITY.md),
"Quantized model (release 0.3.0)"). The oracle is llama.cpp b11719 on the CPU
with the same GGUF; the tight gates are against exact CPU dequantization.

| Check | Gate | Result |
| --- | --- | --- |
| K1 tiny K-quant model against its FP32 reference | rel L2 <= 1e-4, greedy equal | not run yet |
| G-inv appends of 1, 5, 16 rows equal single-token appends; truncate then re-append | bit-identical | not run yet |
| K2 each (type, shape) class of the real file against exact dequantization | rel L2 <= 1e-5 | not run yet |
| Q-T1 token ids against llama.cpp | 8 of 8 | cpu-tested: 8 of 8 (reference side) |
| Q-T2 top-1 on confident positions; last-position logits | >= 99%; rel L2 <= 5e-2 | not run yet |
| Q-T3 32 greedy ids against llama.cpp | >= 6 of 8 identical | not run yet |
| Q-T4 two device runs | identical | not run yet |
| Q-T5 residuals at layers 1, 13, 25, 37, 49, 51 | rel L2 <= 5e-2 | not run yet |
| D1 drafted greedy ids equal undrafted, maxima 4 and 15 | identical | not run yet |
| D2 accepted draft tokens per round, tool-calling prompt, maximum 15 | >= 4 | not run yet |
| V-Q 16 greedy ids on an image prompt (the quantized projector) | identical or first difference at margin < 0.5 | not run yet |

| Measure | Value |
| --- | --- |
| Load time; device memory claimed (computed 16.3 GB at context 8192, 18.1 GB with the drafter) and measured | not run yet |
| Decode tokens/s without the drafter (llama.cpp reports 11.4 to 13.8 for this file) | not run yet |
| Decode tokens/s with the drafter, maxima 0, 3, 4, 8, 15, prose and tool-calling prompts; acceptance | not run yet |
| Prefill tokens/s at 512 tokens | not run yet |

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
- A GPU with about 17 GB free for the quantized model (computed: 16.3 GB at
  context 8192, 18.1 GB with the drafter, about 24 GB with the first image);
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

- **Quantized model (0.3.0): not measured.** Every statement about its speed,
  parity and acceptance waits for the hardware unit. Context default 8192,
  maximum 32768; one session; no native `tools` field (tool definitions go in
  the system text); the reasoning channel is not split; the GGUF's embedded chat
  template lacks two later changes of the official one (docs/RUNNER.md). Image
  input for the quantized model is on by default
  (`MUSE_GLIMMER_GGUF_IMAGE_INPUT`) and is claimed only if V-Q passes.
  UD-Q5_K_XL and UD-Q6_K_XL files open and decode correctly on the CPU, but this
  release names no model id for them.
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
| 0.41.0 | 06aea4c2 | 0.3.76 | 2026-12-13 | SDK-route install; device gates, `gufo serve llm` and `gufo prompt` measured (docs/QUALITY.md); lens gate L1 and `gufo serve decision` measured (docs/LENS.md) |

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
