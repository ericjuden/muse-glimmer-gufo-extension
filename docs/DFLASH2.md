# Muse Glimmer 1.5 with DFlash-2

Use the [Meta GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) for both
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and its companion. Pass
`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` to `--muse-dflash`.
Set `--muse-draft-max` from 1 to 15 for speculation or 0 for ordinary decoding.
The separate INT4 safetensors assistant is unnecessary for this pair.

## What runs on the GPU

The 1.5 drafter reads the same five target layer outputs as the original
DFlash model (zero-based layers 1, 13, 25, 37 and 49). It uses the target's
raw token embeddings and shared output matrix. The 16 positions in a full
block include the anchor. All five drafter layers attend over a 2,048-token
sliding window.

In each layer a BF16 projection of the normalized attention input produces
two sets of two-tap filter coefficients per group of 16 channels. The first
filter acts before the Q/K/V projections and the second after attention's
output projection. The feed-forward branch has its own pair. Each filter uses
the current row and its predecessor within the proposal block. Its first row
has zero left padding.

The selector keeps the 16 highest raw logits at each position. It projects
each normalized hidden row into 256 dimensions. For a candidate token it
adds the sum of elementwise products of that projection, the predecessor
code and the candidate code to the candidate's logit. The greedy walk starts
at the anchor and uses each winner as the next predecessor. The target still
verifies the proposals. See the [llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/f35cbcac1201cf73000ad5ad808ee16d8b1e87ed/src/models/dflash2.cpp)
and [selection loop](https://github.com/ggml-org/llama.cpp/blob/f35cbcac1201cf73000ad5ad808ee16d8b1e87ed/common/speculative.cpp#L1687-L1848).

The loader validates all 81 tensors, including 36 Q4_K matrices, 13 BF16
projections and codebooks, and 32 FP32 tensors. At an 8,192-token context
the drafter's memory plan adds 2,072,093,696 bytes, including 1,870,902,272
bytes of weights and 20 KiB of binary16 K/V per position. The target and
vision projector have separate memory plans.

## Reproduce the measurement

Set `GUFO_MUSE_GLIMMER_GGUF_FILE` and `GUFO_MUSE_GLIMMER_DFLASH` to the two
files above and `GUFO_MUSE_GLIMMER_TOKENIZER` to the 1.5 INT4 tokenizer
directory. From the extension checkout, with test executables on PATH, run

```sh
muse_glimmer_dflash_files_test --real
muse_glimmer_dflash_plan_test --real
muse_glimmer_gpu_dflash_tiny_test tests/fixtures/tiny_dflash tests/fixtures/tiny
GUFO_MUSE_GLIMMER_DRAFT_PROMPTS=tools/reference/prompts_draft.json \
  muse_glimmer_gpu_dflash_test --bench --narrow on --loop served
```

The tiny GPU test checks both convolution sides, the BF16 projection, and a
selector case where candidate 16 wins, candidate 17 is excluded, and the next
winner depends on the first. It also checks the original DFlash fixture
against the existing CPU reference.

## Strix Halo measurements

### Optimized extension

For 1.5 on gfx1151 start with `--muse-draft-max 3` for prose. The tool
fixture had much higher acceptance and benefited from the longest block,
`--muse-draft-max 15`. The built-in default remains 4.

The following [second run](evidence/device/glimmer15-optimized.log) used
[Gufo 0.43.0](https://github.com/gufo-org/gufo/tree/96fe7e386ca04adb0ccfa3f14b4923002385e428)
and the same host, prompts, token limit and served loop as the initial
run below. Rates exclude prefill. Each of the eight drafted sequences
matched all 256 IDs from its corresponding plain run. The accepted and
proposed totals were unchanged from the initial run.

| Draft maximum | Prose tokens/s | Tool prompt tokens/s | Prose prefill (s) | Tool prefill (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 12.34 | 11.60 | 1.38 | 7.24 |
| 3 | **25.16** | 33.16 | 1.44 | 7.38 |
| 4 | 24.32 | 38.79 | 1.44 | 7.39 |
| 8 | 21.90 | 47.03 | 1.44 | 7.39 |
| 15 | 18.10 | **51.66** | 1.45 | 7.40 |

These are single observations. The tool fixture contains a formatted
schema and the model generates text. It never invokes a tool.

### What changed

- Target and drafter attention now read pairs of FP16 values for 128-channel
  heads. The target uses causal attention. The drafter sees the entire
  proposal block. Both preserve the original reduction order and the
  sliding window's left edge for each query.
- Q4_K has [exact five- and nine-row launches](evidence/device/glimmer15-widths.log).
  The corresponding sums of projection and head times were 70.4 and 92.5 ms.
  The padded eight- and sixteen-row equivalents took 77.1 and 122.0 ms.
- The target combines post-normalization and residual addition, preserving
  the FP32 rounding point and saving 104 launches per pass. The drafter
  keeps its output rows on the device until a diagnostic asks for them.

Run `muse_glimmer_gpu_q4_kernels_test --attention` for the
[direct bit comparisons](evidence/device/glimmer15-attention.log) and
`muse_glimmer_gpu_q4_kernels_test` with the real GGUF for projection checks.
The first test covers full and partial tiles, moving windows, draft
verification widths and the two versions of post-normalization.

A separate before/after comparison kept Gufo at `96fe7e3` for both builds.
The Q4 probe ran the same 186- and 944-token inputs as the [BF16
probe](BF16.md) using `--taps last --logits last --greedy 32`.
Both output files, including all 52 layers' final-position residuals,
the last logits and greedy IDs, had SHA-256
`7d9849b65484b055a2d5c924948c340ae57ca732005294c6090c0228f0d94fcf`.
Tool prompt prefill went from 10.492 to 7.055 seconds. Prose prefill
went from 1.487 to 1.377 seconds.

### Initial implementation

The test host was a Ryzen AI Max+ 395 with Radeon 8060S (gfx1151), using
[Gufo 0.42.0](https://github.com/gufo-org/gufo/tree/d91c00ae729c62c8a00d3efc0d1f4a5663368c9b)
with extension API 0.3.111. The benchmark uses the provider's decoding loop
directly, bypassing HTTP. It renders the two [frozen prompts](../tools/reference/prompts_draft.json)
with the 1.5 tokenizer and the fixture date. Each run starts with an empty
context and greedily generates at most 256 tokens, stopping at end of turn.
Decode rates exclude prompt processing and model load. Each cell represents
one run. The tool prompt supplies function definitions as template input and
does not execute any tools.

The measured target allocated 16,148,928,832 bytes by its memory plan.
Combined with DFlash-2 the two plans total 18,221,022,528 bytes at 8,192
positions. Target weight upload took 2.88 seconds and drafter upload took
0.46 seconds from local SSD. The three staged GGUF files matched the SHA-256
digests in `models.lock.json`.

| Prompt | Draft maximum | Decode tokens/s | Prefill seconds | Accepted / proposed | Accepted per round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 0 | 10.62 | 2.20 | — | — |
| Prose | 3 | 19.26 | 1.83 | 156 / 293 | 1.59 |
| Prose | 4 | 17.96 | 1.58 | 157 / 385 | 1.62 |
| Prose | 8 | 14.21 | 1.58 | 170 / 669 | 2.02 |
| Prose | 15 | 13.64 | 1.57 | 178 / 1112 | 2.34 |
| Tool prompt | 0 | 8.65 | 10.76 | — | — |
| Tool prompt | 3 | 18.45 | 10.86 | 184 / 210 | 2.63 |
| Tool prompt | 4 | 21.46 | 10.82 | 199 / 224 | 3.55 |
| Tool prompt | 8 | 23.50 | 13.99 | 220 / 279 | 6.29 |
| Tool prompt | 15 | 21.96 | 11.63 | 231 / 345 | 10.04 |

All eight drafted runs emitted the same 256 token IDs as their respective
undrafted runs. In this initial run the fastest draft maximum was 3 for prose (1.81×)
and 8 for the tool prompt (2.72×). The tool prompt at 15 exceeded the existing
acceptance threshold of four tokens per round. See the [benchmark log](evidence/device/glimmer15-dflash2-bench.log)
for round counts and upload timings.

These short runs measure greedy equivalence and throughput. They do not
establish answer quality, successful tool execution, parity with an external
runtime, or long-context performance.
