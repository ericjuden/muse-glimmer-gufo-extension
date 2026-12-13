# Quality

## Quantized model (release 0.3.0)

### In short

To be filled by the hardware unit, weakest result first. At the time of this
integration nothing of the quantized model has run on a device: every gate
below is **written before results**, and the "not run" list names what is open.
The CPU side (the reference capture, the tiny model, the file readers, the
tokenizer, the speculation loop on scripted engines) is tested and listed in
[STATUS.md](STATUS.md).

### Gates (written before results; copied from the plan, 2026-12-13)

The oracle is llama.cpp b11719 (`5aeac37a3`) on the CPU with the same GGUF. It
is not an exact oracle for the device: llama.cpp's CPU matmul quantizes
activations to Q8_K before the K-quant dot, and the device uses FP32
activations. Hence two levels: K1 and K2 are tight against exact dequantization,
Q-T2 and Q-T3 are margin-aware against llama.cpp.

| Gate | Statement |
| --- | --- |
| K1 | The tiny K-quant model on the device against its FP32 CPU reference: relative L2 <= 1e-4 on every tap and on the logits, greedy ids equal. |
| G-inv | Appends of 1, 5 and 16 rows are bit-identical to single-token appends; Truncate then re-append is bit-identical to a fresh run. |
| K2 | On the real file, one tensor of each (type, shape) class plus 64 head rows and 64 embedding rows: the device product against exact CPU dequantization for a fixed FP32 input, relative L2 <= 1e-5. |
| Q-T1 | The bridge's token ids equal llama.cpp's tokenization of the rendered prompts, 8 of 8 (CPU). |
| Q-T2 | Teacher-forced top-1 equal at >= 99% of the positions whose reference margin is >= 1.0; last-position logits relative L2 <= 5e-2. |
| Q-T3 | 32 greedy ids identical on >= 6 of 8 prompts, each differing prompt first differing where the reference margin is < 0.5; all listed. |
| Q-T4 | Two device runs identical. |
| Q-T5 | Residual relative L2 <= 5e-2 at the captured layers 1, 13, 25, 37, 49 and 51 (layer 51 before the final norm). |
| D1 | Drafted greedy ids equal undrafted greedy ids, 8 prompts x 64 tokens, at draft maximum 4 and 15, and equality on the tiny pair on CPU and device. |
| D2 | Drafter sanity: on the tool-calling prompt at maximum 15, mean accepted draft tokens per round >= 4 (llama.cpp's own CPU run gave about 5.7; the article implies about 10). Below 4 the drafter graph is treated as wrong. |
| V-Q | An image prompt: 16 greedy ids equal to llama.cpp CPU with the same projector, or the first difference at reference margin < 0.5; image features relative L2 against llama.cpp's <= 1e-1 if they can be captured. |

Information only, never gated: drift of the llama.cpp capture and of the device
against the BF16 transformers capture `v1` (top-1 agreement, greedy agreement).
Measured on the reference side already: top-1 agreement 0.870 over all positions
and 0.978 where the v1 margin is >= 1.0; greedy ids identical on 5 of 8 prompts.
A gate that has to be relaxed is restated with the measured numbers and the
original wording is kept.

### Measured on the device

Not run yet. The tables of [README.md](../README.md) and this section are filled
from the kit output directories of the steps `muse-q4-tiny`, `muse-q4-parity`,
`muse-q4-speed`, `muse-q4-dflash`, `muse-q4-serve` and `muse-q4-vision`
([RECIPES.md](RECIPES.md), "Q4").

### What ran (CPU, no device)

| Check | Result | Label |
| --- | --- | --- |
| `muse_glimmer.gguf_files` (+ `_real` on the UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL files) | every key and all tensors checked or refused | cpu-tested |
| `muse_glimmer.gguf_kquant_cpu` (+ `_real`) | the vendored block decode equals llama.cpp's and Gufo's dequantizer bit for bit; CPU mirrors of the kernel accumulation within 2.1e-8 of a double product | cpu-tested |
| `muse_glimmer.gguf_reference_tiny` | the FP32 CPU graph against the capture of an independent torch graph: worst tap 1.28e-6 (gate 1e-5), 8 negative controls fail | cpu-tested |
| `muse_glimmer.dflash_files`, `dflash_reference_tiny`, `dflash_plan`, `speculation` | the drafter file, its CPU reference (hidden rel L2 under 5e-7) and the round loop on scripted engines equal the undrafted loop | cpu-tested |
| `muse_glimmer.gguf_session`, `chat_template_gguf` | discovery, option errors, draft on/off parity, stop ids; the GGUF's template on the 22 chat goldens (20 equal, two known differences) | cpu-tested |
| `muse_glimmer.mmproj_map_synthetic`, `mmproj_map` | all 809 projector tensors mapped; against the official BF16 tensors cosine 0.9956 to 1.0 | cpu-tested |
| Q-T1 on the reference side | 8 of 8 | cpu-tested |
| llama.cpp CPU against the tiny model | same greedy ids (information) | cpu-tested |

### Not run

- Every device gate: K1, G-inv, K2, Q-T2 to Q-T5, D1, D2, V-Q.
- Any speed, memory or load figure of the quantized model; `gufo serve llm`,
  `gufo prompt` and `gufo chat` with it; a drafted request through the host.
- UD-Q5_K_XL and UD-Q6_K_XL on the device (the files and the engine's accepted
  types are CPU-checked only); model ids for them.
- The vision projector on the device; image features against llama.cpp's (no
  such capture exists).
- Prefill faster than the 64-row chunked path; contexts above 32768.
- The reasoning-channel split; the official chat template (the GGUF carries an
  older one).
- Task-quality benchmarks of any kind.

## BF16 model and lens (releases 0.1.0 and 0.2.0)

## In short

Measured on the device (gfx1151, Gufo 0.41.0, Linux 7.4.0-rc6, 2026-12-13),
weakest result first:

1. **T5 and V2 fail as written, by depth drift, and pass recalibrated.** T5
   (residual rel L2 <= 5e-2 between the device and transformers, both BF16)
   measured 0.055 to 0.107 at layer 50 or 51 on each of the 8 chat prompts. V2
   (image features) measured 0.0557 against 5e-2. Against an FP32 run of the
   same model, transformers' own BF16 path is 0.039 to 0.11 away at those
   layers, and the device's error is 0.71 to 1.27 times transformers' at every
   captured layer (1.76 at most, on the last logits of one prompt; 1.25 for the
   image features). The all-layer bisect finds no step change in any layer.
   Restated gates T5-fp32 and V2-fp32 (below) pass. The original wording is
   kept, and both gates are reported as failed as written.
2. **Decisions agree fully.** T1 token ids 8 of 8. T2: 413 of 413 confident
   positions give the same top-1, and the worst last-position logits rel L2 is
   1.08e-2 (gate 5e-2). T3: 32 greedy ids identical on 8 of 8 prompts. T4: two
   runs bit-identical. V3: 16 greedy ids on the image prompt identical. V1:
   pixel values exact.
3. **Gufo's RAM prompt cache is never used.** The runner keeps no restorable
   state. The measured `gufo serve llm` ran with `--cache-ram-bytes off`, the
   recommended setting. With Gufo's defaults the runner claims a fixed 16 MiB
   RAM cache so that the load is admitted (measured with `gufo prompt`, which
   cannot turn the cache off); `gufo serve llm` without the flag uses the same
   admission but was not run (RUNNER.md).
4. **Slow dense decode:** 3.4 to 3.5 tokens/s through `gufo serve llm` and
   `gufo prompt` (3.4 to 4.0 in the parity test), measured while CPU-only jobs
   ran on the same host (not a clean speed figure).
5. **Lens (release 0.2.0): L1 passes as written, after one fix round**, on
   2 prompts of 11 tokens, all outside the lens's fitted positions (16 and
   later). It shows that the device computes what the reference computes, not
   that the lens is good there. Details in "Lens (release 0.2.0)" below.

## Gates (written before any result)

The oracle is transformers 5.17.0 `MuseGlimmerForConditionalGeneration`,
`dtype=torch.bfloat16`, eager attention, CPU, offline, on the pinned official
weights (`tools/reference/capture_reference.py`; [REFERENCE.md](REFERENCE.md)).
It captures, for 8 frozen chat prompts: input ids, teacher-forced top-1 and
top-2 margin at every position, last-position logits, residuals after layers
0, 13, 25, 37, 50 and 51 at the last position, and 32 greedy ids; for one
synthetic image prompt: pixel values, projected image features and 16 greedy
ids; for 2 lens prompts: residuals at all 51 source layers and the lens top-10.

| Gate | Statement |
| --- | --- |
| **T1** | Token ids equal to transformers for every prompt (CPU, exact). |
| **T2** | Teacher-forced top-1 equal at >= 99% of the positions whose reference top-2 margin is >= 1.0, and last-position logits relative L2 <= 5e-2. |
| **T3** | 32 greedy ids identical on >= 6 of 8 prompts; each differing prompt must first differ where the reference margin is < 0.5; all are listed. |
| **T4** | Two device runs give identical ids. |
| **T5** | Residual relative L2 <= 5e-2 at the six captured layers. |
| **V1** | Image pixel values max abs diff <= 2e-2 and mean <= 2e-3 (exact if achievable). |
| **V2** | Image features relative L2 <= 5e-2. |
| **V3** | 16 greedy ids for the image prompt identical, or the first difference at a reference margin < 0.5. |
| **L1** (lens, release 0.2.0) | Top-1 agreement >= 95% over the captured (layer, position) cells, and mean absolute difference of the top-1 probability <= 0.02. |

A gate that has to be relaxed is restated here with the measured numbers and
the original wording kept. Failures are fixed against the original reference;
the oracle is not changed to accept the candidate. Bit equality with the
reference is not expected on the device (a different BF16 reduction order);
the gates are error bounds and decision-level agreement.

Further gates used during bring-up (`tests/gpu_tiny_test.cpp`, `docs/HARDWARE.md`):
G1 device error on the tiny model at most twice the torch BF16 error, for
every tap layer and the logits; G2 chunked and one-token appends pass G1; G3
truncate and re-append bitwise equal to a fresh run; G4 determinism; G5 head
read-out consistent with the logits; G6 an embedding override is local to its
row; G7 device softcap, SiLU and sigmoid equal the torch tables.

## Gates restated (measured numbers; the original wording above is kept)

**T5 as written fails.** Worst residual rel L2 between the device and the
transformers BF16 reference: 0.107 (prompt `long`, layer 51). Layers 0, 13, 25
and 37 stay at or under 4.6e-2 on every prompt; layer 50 or 51 measures 0.055
to 0.107 on each of the 8 prompts. The gate compared two BF16 computations that round
in a different order, and their gap grows with depth. It was set before any
BF16-to-FP32 noise floor was known.

**T5-fp32 (restated, passes).** The same inputs were run in FP32 on the CPU
(`tools/reference/capture_fp32_taps.py`: each layer's BF16 weights widened to
FP32 before it runs). Per prompt and captured layer, `e_ref` is the
transformers BF16 run against FP32 and `e_dev` the device against FP32. Gate:
`e_dev <= 2 x e_ref` at every captured layer and for the last logits, the
real-weights form of the tiny model's G1. Measured (`tools/calibrate_t5.py`,
`docs/artifacts/t5-fp32.json`):

| Where | e_ref (transformers BF16 vs FP32) | e_dev (device vs FP32) | ratio |
| --- | --- | --- | --- |
| layer 0, 8 prompts | 4.1e-3 to 4.9e-3 | 4.2e-3 to 5.0e-3 | 0.99 to 1.18 |
| layer 37, 8 prompts | 2.6e-2 to 3.7e-2 | 2.3e-2 to 4.1e-2 | 0.76 to 1.27 |
| layer 51, 8 prompts | 4.0e-2 to 1.10e-1 | 4.3e-2 to 1.07e-1 | 0.71 to 1.24 |
| last logits, 8 prompts | 3.7e-3 to 1.13e-2 | 4.1e-3 to 1.07e-2 | 0.61 to 1.76 |
| every layer 0 to 50, every position, 2 lens prompts | at most 1.2e-2 | at most 1.1e-2 | 0.72 to 1.16 |

Worst ratio 1.76 (prompt `system`, last logits: e_ref 3.7e-3, e_dev 6.6e-3).
The device is as close to FP32 as transformers' own BF16 path.

**Bisect.** All 51 layer outputs on both lens prompts, against the reference
(`tools/bisect_taps.py`, `docs/artifacts/bisect-taps.json`): at most 1.7e-2,
rising smoothly, no layer over 5e-2 and no step change of 10x.

**V2 as written fails.** Image features rel L2 0.0557 against the reference
(gate 5e-2), with the reference pixel values and with the extension's own
(identical) pixel values. The tower has 50 BF16 layers.

**V2-fp32 (restated, passes).** The same FP32 calibration for the projected
image features (`capture_fp32_taps.py --image`; the device features dumped by
`gpu.vision`): transformers BF16 is 5.05e-2 from FP32, the device 6.29e-2,
ratio 1.25 against the gate 2 (`docs/artifacts/t5-fp32.json`, key `image`).
V3, which decides what a user sees, passes: 16 of 16 greedy ids on the image
prompt are identical. Image input ships on that basis, with V2 reported as
failed as written.

## Measured on the device

All on gfx1151 with Gufo 0.41.0 under Linux 7.4.0-rc6, 2026-12-13. Kit output
directories are named per row; `overlap` in a directory means a CPU-only job
of another unit ran at the same time.

| Check | Result | Kit output |
| --- | --- | --- |
| `muse_glimmer.gpu.tiny` G1 to G7 | pass. Device error against the FP32 tiny capture equals the torch BF16 error at every tap and the logits; 1-token and 5-token appends bit-identical to one append; device softcap, SiLU and sigmoid exact on 65,282 inputs | `muse-gpu-tiny-20261213T022950Z`, again in `muse-gpu-u1-20261213T034220Z/tiny` |
| T1 | pass, 8 of 8 | `muse-gpu-u1-20261213T034220Z/parity` |
| T2 | pass: 413 of 413 positions agree; worst logits rel L2 1.08e-2 | same |
| T3 | pass: 8 of 8 identical | same |
| T4 | pass: 8 of 8 bit-identical | same |
| T5 | fails as written (0.107); T5-fp32 passes (worst ratio 1.76) | same, plus the FP32 run on the CPU |
| All-layer bisect | no step; at most 1.7e-2 | `muse-gpu-u2-20261213T035702Z/bisect` |
| `gpu.vision_tiny` | pass 6 of 6 (device features rel L2 0.0076 to 0.0117, torch BF16 0.0076 to 0.0117) | `muse-gpu-u2-20261213T035702Z/vision` |
| V1 | pass: pixel values max abs 0 | same |
| V2 | 0.0557, fails as written; V2-fp32 passes (ratio 1.25) | same, and again in `muse-gpu-u3-20261213T042249Z`/vision (same 0.0557, features dumped) |
| V3 | pass: 16 of 16 greedy ids identical | same |
| `gufo serve llm` end to end (`tools/serving_check.py`, `--cache-ram-bytes off`) | pass: non-stream, stream (equal to non-stream, greedy), stop sequence, a context-limit request refused with 400 and the server still serving, a 1,925-token prompt, one image request (the reply describes the test image: a checkerboard gradient, a white circle, a black diagonal line) (`docs/artifacts/serving-receipt.json`) | `muse-gpu-u3-20261213T042249Z`/serve |
| `gufo prompt` with Gufo's defaults (RAM cache on) | pass: 24 tokens, rc 0 | `muse-gpu-u3-20261213T042249Z`/prompt |

| Measure | Value | Kit output |
| --- | --- | --- |
| Load (55.71 GB of text weights, local NVMe, warm page cache) | 13.2 s in the parity test (weights 9.7 s, 5.7 GB/s); 11.9 s in the probe (5.2 GB/s); 16.0 s from server start to ready in `gufo serve llm` (14.8 s of it the load); 14.6 s in `gufo prompt` | `muse-gpu-u1-.../parity`, `muse-gpu-u2-.../bisect`, `muse-gpu-u3-20261213T042249Z` |
| Device memory, text | claim 56.80 GB at context 8192 (kept rows on); free device memory fell by 57.29 GB; GTT peak 57.22 GB | `muse-gpu-u1-.../parity` |
| Device memory, image tower | 3.84 GB uploaded in 1.8 s, 0.18 GB scratch for 1,024 patches; 256 image tokens in 0.52 s | `muse-gpu-u2-.../vision` |
| Decode | 3.41 to 4.03 tokens/s (32 tokens after 46-110-token prompts); 3.51 tokens/s over 64 tokens through `gufo serve llm` (285 ms per token), 3.38 in `gufo prompt`, 3.38 after the image prompt | `muse-gpu-u1-.../parity`, `muse-gpu-u3-20261213T042249Z` (both overlap) |
| Prefill | 112 to 208 tokens/s on 46-110-token prompts; 171 to 253 tokens/s on a 65-token chat prompt and 879 tokens/s on a 1,925-token prompt, as Gufo reports them | the same two |
| Time to first token (Gufo's Server-Timing) | 0.71 s on the 65-token prompt; 4.1 s on the 1,925-token prompt (Gufo counts 2.2 s of prefill and 1.9 s more before the first token) | `muse-gpu-u3-20261213T042249Z`/serve (overlap) |
| Image request end to end | 22.8 s for 321 prompt tokens (256 of them image) and 64 generated, including the first-image tower upload (3.84 GB in 2.1 s); Gufo's prefill time for it (28 ms) leaves the tower out | `muse-gpu-u3-20261213T042249Z`/serve |
| Device memory while serving | GTT peak 61.87 GB with the image tower loaded; 57.31 GB in `gufo prompt` (text only) | `muse-gpu-u3-20261213T042249Z` |

## Lens (release 0.2.0)

**In short (lens):** gate L1 **passes on the device as written**, after one fix
round: top-1 agreement 0.973 (gate 0.95) and mean top-1 probability
difference 0.0012 (gate 0.02) over 1,122 (layer, position) cells. The
weakest part is the reference itself: two prompts of 11 tokens, all
positions below 16, where the lens was not fitted; L1 says the device
computes what the reference computes, not that the lens is good there. The
first run failed (0.912) and showed the cause; nothing in the gate or the
reference was changed. Details and kit output directories:
[LENS.md](LENS.md) section 9.

The reference is the lens part of the v1 capture (residuals at all 51
source layers for 2 prompts, and the lens top-10 from the card's formula in
Python, `docs/artifacts/reference-v1.json`). `muse_glimmer.gpu.lens_parity`
prints, besides the gated numbers, the "lens math alone" agreement (the
reference's own residuals fed to the device J and head), the anchor's top-1
agreement and the agreement split by the reference's own top-1/top-2 margin.

| Gate | Gate value | Run 1 (`out/muse-lens-u2-20261213T034234Z`) | Run 2, after fix round 1 (`out/muse-lens-u2-20261213T040239Z`) |
| --- | --- | --- | --- |
| L1 top-1 agreement, 1,122 cells | >= 0.95 | 0.9118 (fail) | **0.9733** (pass) |
| L1 mean abs top-1 probability difference | <= 0.02 | 0.0027 | **0.0012** (pass) |
| Lens math alone, top-1 agreement (informational) | | 0.9135 | 0.9813 (probability difference 1.3e-5) |
| Anchor `model_top`, top-1 agreement (informational) | | 22 / 22 | 22 / 22 |
| Agreement where the reference's own top two are exactly tied / `0 < z < 0.05` / `z >= 0.05` (informational) | | not printed | 22 of 37 / 95 of 105 / 975 of 980 |

Fix round 1: the device's lens head rounded each step of the soft-cap to
BF16 (the model's own path, right for the model's logits and kept for
them); the reference applies the multiplier and the cap in FP32 to the BF16
head output. The BF16 step near `z` of 5 to 10 is 0.03 to 0.06 and made close
candidates exact ties, broken to the lowest id. The lens read-out now uses
the reference's FP32 order (`Engine::LensHeadReadout`).

Device tests of the lens before L1: `muse_glimmer.gpu.lens_tiny` passed
(D1 worst relative L2 1.63e-7 against a double-accumulating CPU product, gate
1e-5; D3 241 of 252 cells; `out/muse-lens-tiny-20261213T022953Z`). End to end:
`gufo serve decision` answered both `POST /v1/systemone` requests (51 layers
at the last position in 0.65 s, 3 layers x 8 positions in 0.35 s, ready
after 12.0 s, peak GTT 61.48 GB; speeds measured beside other CPU jobs).
CPU results: [LENS.md](LENS.md) section 7 (48 top-10 rows against a float64
read-out, worst probability difference 1.3e-6; the real lens file's
directory and pickle read without loading matrix data).

Lens, not run: prompts in the fitted regime (positions 16 and later of
128-token text), image-token positions, `messages` requests on the device,
`gufo decide`, a clean speed measurement. L1 and the served lens path were
measured on development commit `5708830`; the release merges it with the 0.1.0
tree, and no source on the lens path differs ([LENS.md](LENS.md) section 9).
The install by URL of the tagged commit runs after tagging and is reported in
the registry pull request.

## What ran (CPU, no device)

| Check | Result | Label |
| --- | --- | --- |
| `muse_glimmer.tokenizer`: 40 encode/decode cases | equal to transformers | cpu-tested |
| `muse_glimmer.chat_template`: 22 conversations, ids included | byte-identical | cpu-tested |
| `muse_glimmer.reference_tiny`: FP32 CPU graph against the tiny capture | rel L2 <= 2.1e-6 (gate 1e-5); 7 negative controls fail | cpu-tested |
| `muse_glimmer.engine_numerics`, `engine_plan` | softcap, SiLU, sigmoid equal CPU torch on all 65,282 non-NaN BF16 inputs; 627 tensors and 55,709,561,856 bytes equal an independent sum | cpu-tested |
| `muse_glimmer.image` | pixel values bit-identical to transformers in 8 of 8 cases (V1 max 0) | cpu-tested |
| `muse_glimmer.vision_reference_tiny` | every stage within 4.7e-7 of the FP32 torch capture | cpu-tested |
| `muse_glimmer.session` | prefix reuse, stop ids, cancellation with a scripted engine | cpu-tested |

See [STATUS.md](STATUS.md) for the full list and the evidence logs under
`docs/evidence/`.

## Not run

- `gufo serve llm` with Gufo's default RAM cache (without `--cache-ram-bytes
  off`); `gufo chat`. `gufo prompt` ran with the defaults; the serve check ran
  with the flag.
- Context above 8192 tokens, the 32768 maximum, and any image other than the
  448 x 448 reference image. More than one image per request.
- Tool calls (refused by design), video (refused), speculative decoding (not
  part of this release).
- Speeds on an otherwise idle host; every speed above was measured with
  unrelated CPU jobs running.
- A first load over a network file system (the measured loads read local NVMe
  with a warm page cache).
- Task-quality benchmarks of any kind.

## Known limits and what was not verified (in order of weight)

1. T5 and V2 hold only in their restated, FP32-calibrated form (above).
2. Speeds are not idle-host figures.
3. The reasoning_strength mapping from the host's effort levels is assumed.
4. The model's reasoning-channel markup is returned inside the reply text
   (RUNNER.md, limit 3): the measured replies begin with ` to=self<|message|>`.
5. BF16 against BF16: agreement is at the decision level; this document does
   not claim equal task quality to the makers' showcase.
