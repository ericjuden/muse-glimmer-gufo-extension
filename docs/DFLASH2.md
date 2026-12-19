# Muse Glimmer 1.5 with DFlash-2

Use the [Meta GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) for both
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and its companion. Pass
`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` to `--muse-dflash`.
Set `--muse-draft-max` from 1 to 15 for speculation or 0 for ordinary decoding.
The separate INT4 safetensors assistant is unnecessary for this pair.
For alternative 1.5 targets and their matching drafters, see
[Unsloth UD-Q4_K_XL and Q8_0](UNSLOTH.md).

For current results and suggested settings see [Strix Halo](STRIX-HALO.md).
The built-in draft maximum is 4. A larger maximum helps when many
proposals match. It also makes each verification pass more expensive.
Compare [Meta's own ROCm worker](META-RUNTIME.md) and
[llama.cpp on Vulkan](LLAMA.md) on the same two prompts.

## What runs on the GPU

The 1.5 drafter reads the same five target layer outputs as the original
DFlash model (zero-based layers 1, 13, 25, 37 and 49). It uses the target's
raw token embeddings and shared output matrix. The 16 positions in a full
block include the anchor. All five drafter layers attend over a 2,048-token
sliding window.

In each layer a projection of the normalized attention input produces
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
verifies the proposals. The extension resolves tied scores by lower token
ID and rejects a row if any of its 16 candidate scores is nonfinite.
See Meta's [convolutions and scoring](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/model/dflash2.py),
[path validation](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/engine/dflash2_sampling.h#L15-L69),
the [llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/f35cbcac1201cf73000ad5ad808ee16d8b1e87ed/src/models/dflash2.cpp)
and [selection loop](https://github.com/ggml-org/llama.cpp/blob/f35cbcac1201cf73000ad5ad808ee16d8b1e87ed/common/speculative.cpp#L1687-L1848).

For Meta INT4 the loader validates 81 tensors, including 36 Q4_K matrices, 13 BF16
projections and codebooks, and 32 FP32 tensors. At an 8,192-token context
the drafter's memory plan adds 2,072,093,696 bytes, including 1,870,902,272
bytes of weights and 20 KiB of binary16 K/V per position. The target and
vision projector have separate memory plans.

### How the HIP implementation saves work

- **Input embeddings** come directly from the target's read-only GGUF
  table. The drafter gathers the anchor and repeated mask rows into
  its residual buffer on its own stream. A full block avoids copying
  425,984 bytes of FP32 embeddings to the host and back.
- **Drafter projections** reuse four input rows per wave. The BF16
  convolution projections compute eight output columns together, or four
  at a block width of eight. Each dot product keeps the original FP32
  summation order. The smaller rank-256 projection uses one column.
- **INT4 weights** in the assistant and shared output matrix retain the
  GGUF layout. The target can [repack its layers](INT4.md#compact-fp32-layer-matrices).
  The two models independently check all their Q4_K groups before
  selecting specialized projections.
  Blocks must have finite FP16 parameters, eight identical scale factors
  and eight identical minimum factors. The scale factors can differ from
  one. Unsupported layouts use the generic FP32 decoder. The shared
  output matrix uses the target's check.
  [Dynamic INT8 activations](W4A8.md) are an optional target setting.
  Drafter projections still use FP32 inputs in that mode.
- **Target residuals** use a single kernel for post-normalization and
  addition. The normalized branch rounds to FP32 before the add.
  At the five requested layers this kernel can also store the result in
  the drafter's existing feature buffer, in token, layer, channel order.
  This avoids five transfers to the host, CPU packing and an upload.
  Meta's [native drafter](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/backends/native/llm/dflash/NativeDFlashDrafter.cpp#L125-L165)
  also consumes device-resident target features.
- **Speculative rollback** keeps only the accepted prefix of those
  features. The target finishes its writes before the drafter reuses
  the buffer. The drafter projects the surviving rows before proposing
  again. An append while earlier rows are pending uses host taps so it
  cannot overwrite them. Prompt chunks that use the device buffer fit
  its 64-row capacity and are consumed immediately.
- **Greedy verification** runs the same final norm, head and softcap
  on the target GPU. When Gufo permits plain argmax, a workgroup applies
  the softcap and selects a winner over up to 4,096 vocabulary entries.
  A second pass reduces the tile winners in the space previously used
  for the normalized inputs. Both reductions favor the lowest token ID
  on a tie after rounding. They match the host's strict comparison even
  for NaNs, where only a NaN in the first position wins. Small vocabularies
  and insufficient scratch space use separate softcap and argmax kernels.
  For 16 rows the GPU returns 64 bytes of IDs instead of 12,931,072 bytes
  of FP32 logits. Sampling, penalties, constraints and requested logprobs
  retain the ordinary host path.

### Tiled FP16 attention

The target fuses Q/K normalization, rotary position encoding where used,
and K/V writes for the standard FP16 shape. The drafter keeps its own
NEOX rotation. Both engines can group eight key channels across neighboring
positions in the cache. Lanes scoring neighboring positions then read
adjacent groups directly, saving a repeated copy into shared memory.
Values stay in row order. See [the HIP kernels](../src/muse_glimmer/gguf/hip/gguf_ops.hip).

The target uses 64 positions per storage tile and the drafter uses 16.
This keeps allocation sizes unchanged for the usual context plus the
drafter's extra 16 rows. Capacities with a partial storage tile use
row-major keys. The diagnostic CPU-emulation path, the FP32 cache and
packed Q4 global layers retain their own paths. The online softmax still
reduces 64 scores at a time, starting at each query's left window edge.
Target queries are causal. Draft queries see their whole proposal block.

With at least 255 previous positions and a window of 256 or more
(or no window), short appends can process several 64-key tiles in
parallel for each query head. The target uses eight tiles for one or two
rows and four for three to five rows. The drafter uses four tiles for
two to five rows and keeps the original sequential path for wider
blocks. Each tile uses the running maximum through that tile, then its
contribution is folded in the original order. This preserves the FP32
rounding of the sequential softmax even when the window moves between
queries in the same block.

## Adaptive verification

`--muse-draft-adaptive` is off by default. On 1.5 INT4 it lets the target
verify a shorter prefix of a block. This requires narrow launches and
successful checks of the Q4_K groups in both models. It works with FP32
or INT8 target activations. On other paths the [previous rule](RUNNER.md)
limits the next block to twice the previous accepted count plus three.

The drafter always sees the full requested block within the available
budget. Shortening it before drafting would change the noncausal attention.
After the greedy selector chooses a token it computes the token's softmax
probability over the 16 transition scores for the selected predecessor.
The GPU sends an 18-bit token ID and 13-bit probability in the existing
32-bit result word. The sign bit still signals invalid scores. No extra
device transfer is needed. The fixed path skips the probability calculation.

The [width policy](../src/muse_glimmer/draft/verification.hpp) multiplies
these conditional probabilities along the path to estimate each prefix's
chance of surviving. Its expected output is one token from the anchor
plus the sum of those survival estimates. It chooses the prefix with the
highest expected output per estimated millisecond. These probabilities
are approximations. The target still checks every proposal in the chosen
prefix over the full vocabulary. The host samples only the target.

The cost table reflects physical launch sizes. A verification pass needs
one row for the anchor plus one for each proposal. Up to three proposals
therefore share the smallest launch. For each width we consider the
longest prefix that fits the request budget.

| Target rows | Max proposals | FP32 projection estimate (ms) | INT8 projection estimate (ms) |
| ---: | ---: | ---: | ---: |
| 4 | 3 | 68.18 | 65.86 |
| 5 | 4 | 70.63 | 67.97 |
| 8 | 7 | 81.51 | 73.23 |
| 9 | 8 | 95.67 | 75.27 |
| 16 | 15 | 115.59 | 80.90 |

These are gfx1151 projection timings from the earlier layouts, weighted
by the number of matrices of each shape, including the output head. FP32
used Unsloth UD-Q4_K_XL. INT8 used Meta INT4. To account for drafting and
other work, the policy adds 35 ms to every entry and rounds to 0.1 ms.
In an instrumented run of the UD model drafting 15 tokens, the median
time per round was 102.7 ms at four verification rows and 152.0 ms at
16 rows. Subtracting the FP32 projections leaves 34.5 and 36.4 ms.
Using a common allowance for both precision modes is a heuristic.
The table stays fixed across requests, clock changes and prompt types.
It is a scheduling estimate for this hardware. Measure end-to-end speed
again when layouts or kernels change.

Related implementations include [Gufo Qwen's deterministic width selection](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/families/qwen/qwen4exp_engine/dflash2_policy.hpp#L142-L173),
[Nemotron's conditional probabilities](https://github.com/gufo-extensions/nemotron/blob/e7ab2dac7bd06a6b330485f40220ec712af6f2d8/speculative.cpp#L15-L48)
and [Flint's measured costs](https://github.com/brunobarbosaux-ai/flint-gufo-extension/blob/dcccec1bec9941973c6e6e0e66273b8db1953c89/src/spec/draft_policy.cpp#L9-L64).

## Reproduce the measurement

Set `GUFO_MUSE_GLIMMER_GGUF_FILE` and `GUFO_MUSE_GLIMMER_DFLASH` to the two
files above and `GUFO_MUSE_GLIMMER_TOKENIZER` to the 1.5 INT4 tokenizer
directory. From the extension checkout, with test executables on PATH, run

```sh
muse_glimmer_dflash_files_test --real
muse_glimmer_dflash_plan_test --real
muse_glimmer_gpu_dflash_tiny_test tests/fixtures/tiny_dflash tests/fixtures/tiny
muse_glimmer_gpu_q4_kernels_test --attention
muse_glimmer_gpu_q4_kernels_test --w4a8
export GUFO_MUSE_GLIMMER_DRAFT_PROMPTS=tools/reference/prompts_draft.json
muse_glimmer_gpu_dflash_test --bench --narrow on --loop served
```

The tiny GPU test checks both convolution sides, the BF16 projection, and a
selector case where candidate 16 wins, candidate 17 is excluded, and the next
winner depends on the first. It also checks rejection of a nonfinite
candidate and compares the original DFlash fixture with its CPU reference.
The `--attention` test compares draft and target attention with the
generic kernels at the dispatch boundaries, across sliding windows
and after speculative rollback. It also checks greedy selection against
the post-softcap logits for partial vocabularies, ties and nonfinite values.
The `--w4a8` test includes the uniform FP32 decoder and the 33,280-column
drafter feature projection. Only the FP32 route supports that width.

With `--loop served` the benchmark runs the provider's `Session` and
`SpecDecoder` directly, bypassing the Gufo scheduler and HTTP. It renders
the [frozen prompts](../tools/reference/prompts_draft.json) with the 1.5
tokenizer, the GGUF's embedded template and the fixture date. Only
`tokenizer.json` and `tokenizer_config.json` are needed in the tokenizer
directory. Each run starts empty, generates greedily
up to 256 tokens and stops at end of turn. The tool schema is prompt text.
No tool runs. Timing excludes model load and reports prefill separately.
Each drafted sequence must equal the corresponding draft-maximum-zero
sequence. Add `--profile` for stage timings. Profiling synchronizes the
GPU more frequently, so measure throughput separately.

For adaptive verification, compare the same cap with and without
`--adaptive`. The benchmark's drafted count is the number of proposals
sent to verification. The drafter may have scored a longer block.
Repeat both commands with `--w4a8` to check INT8 activations separately.

```sh
out=$(mktemp -d)
muse_glimmer_gpu_dflash_test --bench --narrow on --loop served \
  --bench-max 15 --dump "$out/fixed.safetensors"
muse_glimmer_gpu_dflash_test --bench --narrow on --loop served \
  --bench-max 15 --adaptive --dump "$out/adaptive.safetensors"
cmp "$out/fixed.safetensors" "$out/adaptive.safetensors"
```

To compare the two tap paths with identical inputs and decoding settings,
use a fresh directory for the two token dumps.

```sh
out=$(mktemp -d)
muse_glimmer_gpu_dflash_test --bench --narrow on --loop served \
  --bench-case toolcall --bench-max 15 --dump "$out/device.safetensors"
muse_glimmer_gpu_dflash_test --bench --narrow on --loop served \
  --bench-case toolcall --bench-max 15 --host-taps --dump "$out/host.safetensors"
cmp "$out/device.safetensors" "$out/host.safetensors"
```

## Kernel measurements on Strix Halo

On 2026-12-19 the [attention test](evidence/device/glimmer15-tiled-attention.log)
compared the generic, paired and tiled paths on a Radeon 8060S. All
outputs matched bit for bit. It also checked the fused query and key
transforms, writes across storage tiles, partial overwrites after a
rejection, moving windows, the last cache position and all five packed
feature rows per token. Times below are HIP event medians of five launches
after one warm-up, in milliseconds per layer for 16 query rows.

| Attention | Start | Window | Paired FP16 | Tiled FP16 |
| --- | ---: | ---: | ---: | ---: |
| Target | 511 | Full | 0.507 | 0.238 |
| Target | 4080 | 2048 | 1.515 | 0.653 |
| Drafter | 511 | Full | 0.348 | 0.138 |
| Drafter | 4080 | 2048 | 0.986 | 0.389 |

These are attention kernel timings with prepared caches. They exclude
the cost of writing keys and all other work in a generation round.
Concurrent CPU activity on the shared-memory system affected absolute
times. Use the [full benchmark](STRIX-HALO.md) for generation rates.

An [earlier verification build](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/85a76cf25c8001c4bbb8d68cfcec976548111ee1)
compared [device taps](evidence/device/glimmer15-r1toolprofile.log) with
[host taps](evidence/device/glimmer15-r1toolhost.log) on the tool prompt
at maximum 15. Both accepted 231 of 345 proposals over 23 rounds. The
prompt and generated ID dumps had identical SHA-256
`bd080605494ce37b0ebc1d03e68186f7fda69917967a048801394203cef479e0`.
Only the device run used profiling. This checks output parity before
tiled attention and device prefill were added.

### 16-row FP32 verification

On gfx1151, the [paired comparison](evidence/device/glimmer15-uniform16.log)
took **96.3% of the previous uniform kernel's projection time** with
bit-identical outputs on all six shapes. Complete 512-column tiles can
skip two bounds checks and alternate FMA operands. Partial tiles fall
back to the generic kernel. This applies to FP32 projection inputs.

The estimate weights five layer-0 matrices by their 416 occurrences and
scales 65,536 head rows to 202,048. For each shape, take the median HIP
event time per launch over ten ABBA cycles. A is the original uniform
decoder and B is the full-tile schedule. The host was under CPU load.
Repeated reads can favor the cache. This measures projections only.

To repeat with the pinned Unsloth target, set `TARGET` to its
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` file and run from the checkout
in a ROCm development environment on gfx1151.

```sh
set -e
printf '%s  %s\n' 638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa "$TARGET" | sha256sum --check
clang++ -std=c++20 -O3 --offload-arch=gfx1151 -x hip -mwavefrontsize64 \
  -gline-tables-only -Xarch_device -mllvm=-amdgpu-sched-strategy=iterative-ilp \
  tools/reference/gfx1151_uniform16.hip -o gfx1151_uniform16 -lamdhip64
./gfx1151_uniform16 "$TARGET"
```

## Historical full-model runs

### Parallel target attention on gfx1151

On a short append the 32 query heads alone leave much of the GPU idle.
For at least 256 visible keys, one or two new rows use eight 64-key
tiles per workgroup. Three through five rows use four tiles. Each tile
computes its scores in parallel. Its softmax uses the running maximum
through that tile. A final sequential fold combines the tile contributions
in the original order. This preserves the FP32 rounding of the single-tile
path, including a partial last tile.

A full 64-row prefill chunk already has enough independent work. Here one
wave handles four adjacent query heads sharing a KV head. It reads each
key and value once for all four heads. Lanes 0–31 handle the two halves
of a tile and combine them in the same order as the reference reduction.
Other widths and the drafter retain the single-head path in this test.
These changes use the existing tiled FP16 cache and require no additional
persistent memory.

On 19 December 2026 we ran `muse_glimmer_gpu_q4_kernels_test --attention`
three times per build, reversing the order in pair two. These are medians
of that test's per-layer HIP event times in milliseconds for the target,
with a prepared cache. [All six runs](evidence/device/glimmer15-attention.csv)
passed the bitwise checks against generic attention. The baseline uses
[the earlier tiled kernel](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/769224340749f470aceef2205b7b301fdaf7af8d).
The two controls at 9 and 16 rows retain the same kernel.

| Rows | Start | Window | Earlier tiled | New tiled | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 511 | Full | 0.0302 | 0.0104 | 2.90× |
| 4 | 511 | Full | 0.0336 | 0.0226 | 1.49× |
| 9 | 511 | Full | 0.0380 | 0.0378 | 1.01× |
| 16 | 511 | Full | 0.0512 | 0.0515 | 0.99× |
| 1 | 4095 | Full | 0.2099 | 0.0444 | 4.73× |
| 4 | 4092 | 2048 | 0.1144 | 0.0619 | 1.85× |
| 16 | 4080 | 2048 | 0.1789 | 0.1788 | 1.00× |
| 64 | 4032 | Full | 1.8176 | 1.0696 | 1.70× |

### Paired attention before tiled keys and device verification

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

### Changes in the paired-attention build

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
[Gufo d91c00a](https://github.com/gufo-org/gufo/tree/d91c00ae729c62c8a00d3efc0d1f4a5663368c9b)
with extension API 0.3.111. Each cell represents one run.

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
