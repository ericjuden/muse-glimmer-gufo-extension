# muse_glimmer

Gufo extension for Meta's Muse-Glimmer-30B: the original BF16 safetensors,
text generation on the GPU (HIP, gfx1151), with image input behind a build
switch. There is no CPU provider and no quantisation: the model is served as
published.

**Status: written and compiled; CPU tests pass; nothing has run on a device
yet.** The device results below are "not run yet" and are filled in by the
hardware round. [docs/STATUS.md](docs/STATUS.md) labels every claim as
written, compiled, cpu-tested, reference-captured, measured or assumed.

**Release 0.2.0 (this branch, `lens`)** adds `muse_glimmer_jlens`, a decision
provider that reads the Jacobian lens of
`eyes-ml/Muse-Glimmer-30B_jacobian-lens` on the same GPU engine
(`gufo serve decision`, `POST /v1/systemone`); see [docs/LENS.md](docs/LENS.md).
Measured on gfx1151: gate L1 passes (top-1 agreement 0.973, mean top-1
probability difference 0.0012, after one fix round), and `gufo serve decision`
answers a 51-layer request in 0.65 s with about 61.5 GB of device memory
(docs/LENS.md section 9).

## Results

Nothing in these tables has been measured. Gates are defined, before any
result, in [docs/QUALITY.md](docs/QUALITY.md).

| Check | Gate | Result |
| --- | --- | --- |
| T1 token ids equal to transformers (tokenizer and chat template, CPU) | exact | cpu-tested: 40 tokenizer cases and 22 conversations equal |
| T2 teacher-forced top-1 on confident positions, last-position logits | >= 99%, rel L2 <= 5e-2 | not run yet |
| T3 32 greedy ids against transformers, 8 prompts | >= 6 of 8 identical | not run yet |
| T4 two device runs identical | identical | not run yet |
| T5 residual rel L2 at layers 0, 13, 25, 37, 50, 51 | <= 5e-2 | not run yet |
| L1 lens top-1 agreement over (layer, position) cells (0.2.0) | >= 95%, mean abs prob diff <= 0.02 | measured: 97.3%, 0.0012 over 1,122 cells (first run 91.2% before fix round 1; [LENS.md](docs/LENS.md) section 9) |
| V1 to V3 image input | see QUALITY | V1 cpu-tested (bit-identical pixel values); V2, V3 not run yet |

| Measure | Value |
| --- | --- |
| Load time (about 57 GB over the network file system) | not run yet |
| Time to first token, prefill tokens/s | not run yet |
| Decode tokens/s after the first token | not run yet (the estimate for dense BF16 is 2 to 3, assumed) |
| Peak device memory against the claim printed at load (56.7 GB at context 8192, computed) | not run yet |

## Install

Not yet published. After the release is filed in the registry:

    gufo extension install https://github.com/mecattaf/muse-glimmer-gufo-extension@<commit>
    gufo model install muse-glimmer-30b      # 59.6 GB, pinned revision 1297fd7d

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
- A GPU with about 57 GB free for text (61 GB with image input, computed).

## Use

    gufo serve llm --model <model dir> --sessions 1 [--muse-ctx 8192]
    gufo prompt --model <model dir> "Hello"
    gufo chat --model <model dir>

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
- **Slow dense decode.** All 30 billion parameters are read for every token;
  the estimate is 2 to 3 tokens/s (assumed, not measured).
- **Context.** Default 8192 tokens, maximum 32768 (`--muse-ctx`); 131072 is not
  offered. The cache costs 52 KiB per token.
- **One session** at a time (`--sessions 1`); prefix reuse is the session's own.
- **No tools.** Requests with tools, tool messages or tool calls are refused.
- **Reasoning text is not split.** The model's channel markup is returned
  inside the reply.
- **No speculative decoding.** The drafter is not part of this release.
- **Image input.** Built in by default (`MUSE_GLIMMER_IMAGE_INPUT`); its status
  is in [docs/STATUS.md](docs/STATUS.md). If the device gates do not pass, the
  release is built text-only (`docs/RECIPES.md`, "Text-only build"), and the
  model is then not advertised as vision-capable.
- **Known limit, with a workaround:** a 60 GB first load over a network file
  system takes minutes. Read the files once beforehand (`cat` them to
  `/dev/null`) so the service does not wait on the network while it holds the
  GPU.

## Gufo compatibility

`api_version >= 0.3.76`; the module is rebuilt for each Gufo release. Gufo is
included only through `<gufo/ext/...>`. One header is outside the promised API,
listed in [docs/HEADERS.md](docs/HEADERS.md).

| Gufo | Commit | API | Date | Result |
| --- | --- | --- | --- | --- |
| 0.41.0 | 06aea4c2 | 0.3.76 | 2026-12-13 | in-tree build and SDK-route install compile; device not run |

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

This is an independent community extension. It is not made, reviewed or
endorsed by Meta or by the Gufo project. It was written with Claude Code.
