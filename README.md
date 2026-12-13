# muse_glimmer

Gufo extension for Meta's Muse-Glimmer-30B on the GPU (HIP, gfx1151). Release
0.3.0 leads with the **quantized model**: unsloth's UD-Q4_K_XL GGUF (15.9 GB)
with the **DFlash drafter** (1.6 GB) for speculative decoding and the K-quant
vision projector. The original BF16 safetensors model (0.1.0) and the Jacobian
lens (0.2.0) are still in the extension, unchanged. There is no CPU provider:
the CPU code in this repository is for tests and references only.

**Status of 0.4.0 (this tree, branch `q2-int`): written, compiled and
cpu-tested; none of the new code has run on a device.** The measured results
below are those of 0.3.0 (gfx1151, Gufo 0.41.0): decode 12.3 tokens/s
undrafted and up to 24.6 tokens/s served with the drafter on a tool-calling turn
(20.9 on prose); 17.0 GB of device memory for the model, 1.9 GB more for the
drafter; drafted and undrafted greedy ids identical; two parity gates against
llama.cpp fail as written (Q-T3 5 of 8, Q-T5 from layer 25); prefill about 108
tokens/s at 512 tokens. 0.4.0 adds the Q5 and Q6 files, an optional fast prompt
route, narrow launch widths for drafted rounds, adaptive draft length, prefix
reuse evidence and the checks that decide them; every new option is off (exact
route) until a device run says otherwise. Details:
[docs/QUALITY.md](docs/QUALITY.md), [docs/STATUS.md](docs/STATUS.md).

## Releases

- **0.4.0** (this tree, `q2-int`): model ids `muse-glimmer-30b-ud-q5-k-xl` and
  `muse-glimmer-30b-ud-q6-k-xl` beside the Q4 one; options `--muse-prefill
  exact|fast` and `--muse-draft-adaptive` (both off by default); narrow launch
  widths 4 and 8 for rounds of 2 to 8 rows (code switch `kNarrowRowsDefault`,
  off); image features checked against llama.cpp; a layer-by-layer bisect of the
  distance to llama.cpp (CPU half). Defaults reproduce the 0.3.0 arithmetic.
- **0.3.1** (only if filed before 0.4.0 is ready; branch `q2/ladder`): the Q5
  and Q6 model ids alone.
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

## Q5 and Q6

Two more files of the same unsloth release are served by the same provider
(`muse_glimmer_gguf`, key `gguf:muse-glimmer`): `muse-glimmer-30b-ud-q5-k-xl`
(UD-Q5_K_XL, 21.79 GB) and `muse-glimmer-30b-ud-q6-k-xl` (UD-Q6_K_XL, 26.27
GB), at the same revision as the Q4 file (`faa5b025c584`). Each model id has
the same four components as the Q4 one (its own main GGUF; the same
`dflash-kquant.gguf` and `mmproj-kquant.gguf`; the tokenizer). The model id a
loaded file is served under follows from its tensor types, not from a fixed
choice. Both files hold only types the engine already runs
([docs/artifacts/gguf-types-q5.md](docs/artifacts/gguf-types-q5.md),
[gguf-types-q6.md](docs/artifacts/gguf-types-q6.md)): Q5 = F32 313, Q8_0 164,
Q5_K 104, Q6_K 150; Q6 = F32 313, Q8_0 314, Q6_K 104. The Q8_0 and Q6_K
classes of the main model have not run in the single-row decode route on the
device before.

**Status: written, compiled and cpu-tested; nothing here is measured on the
device.** The CPU checks (file binding, K-quant mirrors on every class,
drafter plan) pass with each of the three files. Every measured cell below is
`not run` until the ladder step has run (`docs/RECIPES.md`, "Q5 and Q6").

| File | Device memory claim at context 8192 (computed) | `need_GiB` of a kit job |
| --- | ---: | ---: |
| UD-Q4_K_XL | 16.34 GB (measured 16.96 GB) | 22 |
| UD-Q5_K_XL | 22.25 GB | 28 |
| UD-Q6_K_XL | 26.73 GB | 32 |

The drafter adds 1.87 GB and the image tower 3.84 GB on the first image. The
claim line printed at load is computed from the file in use: its weights are
the sum of that file's tensors.

The ladder, from `tools/ladder_table.py` (the llama.cpp column is the
article's decode figure, taken in the order Q4, Q5, Q6; every other cell is
`not run`):

| Quant | File size (GB) | llama.cpp decode (tok/s, article) | Load (s) | Decode, no drafter, GEMV (tok/s) | Prefill 512 (tok/s) | Peak GTT (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 15.88 | 11.65 | not run | not run | not run | not run |
| UD-Q5_K_XL | 21.79 | 6.70 | not run | not run | not run | not run |
| UD-Q6_K_XL | 26.27 | 7.30 | not run | not run | not run | not run |

Drafted decode, prose (tokens/s; accepted draft tokens per round in brackets), draft maximum:

| Quant | max 0 | max 3 | max 4 | max 8 | max 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | not run | not run | not run | not run | not run |
| UD-Q5_K_XL | not run | not run | not run | not run | not run |
| UD-Q6_K_XL | not run | not run | not run | not run | not run |

Drafted decode, toolcall (tokens/s; accepted draft tokens per round in brackets), draft maximum:

| Quant | max 0 | max 3 | max 4 | max 8 | max 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | not run | not run | not run | not run | not run |
| UD-Q5_K_XL | not run | not run | not run | not run | not run |
| UD-Q6_K_XL | not run | not run | not run | not run | not run |


## Agent settings and the two prompt routes

For tool-calling agents (long system prompt with tool schemas, then short
turns), the settings to try are:

    --muse-prefill fast --muse-draft-max 15

`--muse-draft-max 15` lets a round verify up to 15 draft tokens (the 0.3.0
figure of 24.6 tokens/s on a tool turn was taken at 15); `--muse-prefill fast`
reads long prompts faster. Prefix reuse (the longest shared prefix of the
previous request is kept on the device, one conversation) needs no option.
The kit step `muse-q2-agent` measures time to first token of turn 1 and turn 2
for each setting. **Nothing below is measured in 0.4.0.**

| Route | Option | What it does | Arithmetic | Status |
| --- | --- | --- | --- | --- |
| exact (**default**) | `--muse-prefill exact` | every prompt row through the same exact K-quant kernels as decoding (FP32 accumulation in the order of the sixteen-row kernel) | the 0.3.0 arithmetic; prompt rows equal decoded rows bit for bit | measured in 0.3.0: 107.6 tokens/s at 512 tokens (probe), 32.2 s to the first token of a 1,925-token prompt (the exact kernel is compute bound) |
| fast | `--muse-prefill fast` | prompts of 96 tokens or more are read in chunks of up to 1,024 rows; each weight matrix is dequantized once per chunk to BF16 and multiplied by hipBLASLt (WMMA); attention, norms, K/V, decode and drafted rounds stay exact; 0.74 GB of extra device memory | BF16 operands: a different rounding from the exact route | written, compiled, cpu-tested (the BF16 rounding of every weight class against the CPU oracle); not run on a device; estimate 340 to 550 tokens/s at 512 tokens (not measured), target at least 300 and 8 s or less for 1,925 tokens |

Why exact stays the default: a route that changes arithmetic is off until the
gates F-1 and F-4 pass on the device (docs/QUALITY.md), and bit identity
between prefilled and decoded rows is what makes a reused-prefix run equal a
fresh run (gate R-1, a hard gate in exact mode only). With `fast` the same
comparison is reported, not gated.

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
        [--muse-ctx 8192] [--muse-draft-max 4] [--muse-dflash <file>] [--muse-mmproj <file>] \
        [--muse-prefill exact|fast]
    gufo prompt --model <gguf dir> --muse-tokenizer <tokenizer dir> -p "Hello"

`--muse-draft-max N` (0 to 15) sets the draft length: **15 for tool-calling
turns, 3 to 4 for prose**; 0 turns drafting off and the drafter is not loaded.
Unset, it is 4 when the drafter is present. `--muse-draft-adaptive` (off)
drafts at most min(N, 2a + 3) after a round that accepted a. The drafter never
changes the output: every published token is one draw of the host sampler on the same
logits an undrafted run would use. The tokenizer component is
`tokenizer.json` and `tokenizer_config.json` of the official model repository
(`--muse-tokenizer`); the chat template is the one embedded in the GGUF (an
older revision than the official one: [docs/RUNNER.md](docs/RUNNER.md)).
Details, host contract and limits: [docs/RUNNER.md](docs/RUNNER.md).

`--muse-prefill fast` (default `exact`) reads prompts of 96 tokens or more
through a BF16 route: per chunk of up to 1,024 tokens each matrix is
dequantized once to BF16 and multiplied by hipBLASLt, with 0.736 GB more
device memory. It changes the arithmetic of the prompt's rows (decoding and
drafted rounds keep the exact route), so a fast run and an exact run need not
give the same tokens, and cached state is not shared between the two. Not yet
run on the device: [docs/MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md) "Fast
prefill", [docs/STATUS.md](docs/STATUS.md) "Package M3".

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
  UD-Q5_K_XL and UD-Q6_K_XL have model ids (section "Q5 and Q6") but are not
  measured on the device.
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
