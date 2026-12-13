# muse_glimmer

Gufo extension for Meta's Muse-Glimmer-30B: the original BF16 safetensors,
text generation on the GPU (HIP, gfx1151), with image input behind a build
switch. There is no CPU provider and no quantisation: the model is served as
published.

**Status: measured on the device** (gfx1151, Gufo 0.41.0, 2026-12-13). Text
generation passes its decision gates against transformers. Two closeness gates
(T5 residuals, V2 image features) fail as written by BF16 drift with depth and
pass when restated against an FP32 run ([docs/QUALITY.md](docs/QUALITY.md)).
[docs/STATUS.md](docs/STATUS.md) names the kit run behind every claim.

**Release 0.2.0** adds `muse_glimmer_jlens`, a decision provider that reads
the Jacobian lens of `eyes-ml/Muse-Glimmer-30B_jacobian-lens` (Apache-2.0) on
the same GPU engine (`gufo serve decision`, `POST /v1/systemone`); see
[docs/LENS.md](docs/LENS.md). Measured on gfx1151: gate L1 passes (top-1
agreement 0.973, mean top-1 probability difference 0.0012, after one fix
round), and `gufo serve decision` answers a 51-layer request in 0.65 s with
about 61.5 GB of device memory (docs/LENS.md section 9).

## Releases

- **0.2.0**: the Jacobian lens as a second provider, `muse_glimmer_jlens`
  (capability `decision`, model id `muse-glimmer-30b-jlens`, option
  `--muse-lens`). The text path is the same as in 0.1.0; the shared engine
  gains an FP32 soft-cap read-out that only the lens uses.
- **0.1.0**: Muse-Glimmer-30B text generation with image input on the GPU
  (`muse_glimmer`, model id `muse-glimmer-30b`).

## Results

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

    gufo extension install https://github.com/mecattaf/muse-glimmer-gufo-extension@v0.2.0
    gufo model install muse-glimmer-30b         # 59.6 GB, pinned revision 1297fd7d
    gufo model install muse-glimmer-30b-jlens   # the same model files plus the 4.5 GB lens, revision 71d8434f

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
- A GPU with about 57 GB free for text (61 GB with image input, computed) and
  about 62 GB for the lens (61.5 GB measured).

## Use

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

A native HIP engine runs the BF16 weights unchanged: 52 decoder layers (three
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

- **BF16 only.** 55.7 GB of weights; no quantised path.
- **Slow dense decode.** All 30 billion parameters are read for every token:
  3.4 to 3.5 tokens/s measured.
- **Context.** Default 8192 tokens, maximum 32768 (`--muse-ctx`); 131072 is not
  offered. The cache costs 52 KiB per token.
- **One session** at a time (`--sessions 1`); prefix reuse is the session's own.
- **No tools.** Requests with tools, tool messages or tool calls are refused.
- **Reasoning text is not split.** The model's channel markup is returned
  inside the reply.
- **No speculative decoding.** The drafter is not part of this release.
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
