# Quality

## In short

*To be filled by the hardware round, weakest result first.* No device run has
happened: every gate below is "not run", and the only measured results are
the CPU ones listed under "What ran" (tokenizer and chat template equal to
transformers, the FP32 CPU reference equal to the tiny-model capture, image
preprocessing bit-identical to the processor). Nothing here says how fast the
model runs or whether the device engine matches the reference.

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

## Lens (release 0.2.0, this branch)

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
`gufo decide`, a clean speed measurement, the install by URL from the tagged
commit (at filing).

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

Everything that needs the device, and the real-weights reference:

- The v1 transformers capture on the real weights (the job is staged; see
  [RECIPES.md](RECIPES.md)). Until it exists, T1 on real prompts, T2, T3, T5,
  V2, V3 and L1 have no reference.
- `muse_glimmer.gpu.tiny`, `muse_glimmer.gpu.parity` (T2 to T5), `gpu.vision*`
  (V2, V3), `gpu.lens_*` (L1, on the `lens` branch).
- Load time, time to first token, prefill and decode speed, peak device memory.
- `gufo serve llm`, `gufo prompt` and `gufo chat` end to end, and
  `tools/serving_check.py`.
- Installing by URL from the tagged public commit.
- Long context (above 8192), the 32768 maximum, and any image larger than the
  448 x 448 reference image.

## Known limits and what was not verified (in order of weight)

1. No device result of any kind.
2. The reasoning_strength mapping from the host's effort levels is assumed.
3. The first layers' behaviour on positions outside the lens fit range is
   described in the lens notes (branch `lens`).
4. BF16 against BF16: agreement is at the decision level; this document does
   not claim equal task quality to the makers' showcase.
