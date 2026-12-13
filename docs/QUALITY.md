# Quality

## Release 0.4.0 (integrated branch `q2-int`): gates written before the runs

Source: plan `muse-quant-2`, section 1.1, copied as written. Nothing here is
measured on a device: every line carries one label, **written** (stated, nothing
built for it), **compiled** (the code that evaluates it is built for gfx1151),
**cpu-tested** (the part that runs on the CPU has passed) or **measured**. No
line is measured in this release round; "device" columns read `not run`.

| Gate | Statement (as written) | Label | Device result |
| --- | --- | --- | --- |
| K2 | per (type, shape) class of each of the three files, kernel against the CPU oracle: 1e-5; grouped, GEMV and narrow bits equal | compiled (`gpu.q4_kernels`); the CPU mirrors of the sixteen-row and the 11 narrow shapes agree bit for bit (45 cases) and every class of the three files passes the CPU file tests: cpu-tested | not run |
| L-T2 | teacher-forced top-1 against llama.cpp on the same file: 100% where llama.cpp's margin is at least 1.0, and at least 97% over all positions | compiled (`gpu.q4_parity`); the rule is cpu-tested on synthetic captures (`tools/test_compare_reference.py`); captures `q5v1`, `q6v1` exist (reference-captured) | not run |
| L-T3 | greedy ids against llama.cpp, 32 tokens, at least 2 prompts (`short`, `toolcall`; all 8 if captured): a prompt passes if identical or if the first difference is at a position where llama.cpp's own margin is below 0.5; all measured prompts must pass. For Q4 the 0.3.0 result (5 of 8, failed as written) stays reported | as L-T2. The captures have no prompts named `short` and `toolcall`: stage A (system, arithmetic, factual) stands for them (plan Deviations, M2) | not run |
| L-T5 | residual distance to llama.cpp at the taps: reported, **not gated**, until the bisect names the cause | compiled; the CPU half of the bisect is cpu-tested (below) | not run |
| D1 (hard) | drafted ids equal undrafted ids, 8 prompts x 64 tokens at maxima 4 and 15 | compiled (`gpu.dflash`, per route with `--narrow`) ; the loops are cpu-tested (`speculation`, `gguf_session`) | not run |
| F-1 | with `--muse-prefill fast`: L-T2 | compiled (`gpu.q4_prefill`) | not run |
| F-2 | greedy ids of fast-prefill runs equal exact runs on at least 6 of 8 prompts, every difference at an exact-route margin below 0.5 (reported) | compiled | not run |
| F-3 | residual distance fast to exact at the taps reported (expected below 3e-2) | compiled | not run |
| F-4 | no NaN or Inf on the 8 prompts and the agent fixture | compiled (the fixture is `tests/fixtures/agent`; the probe runs it) | not run |
| (ship rule) | the fast option ships if F-1 and F-4 pass; its default stays `exact` either way | written | |
| R-1 (hard, exact mode) | second-turn ids with a reused prefix equal the ids of a fresh server given the same second-turn prompt; logits of the first new token equal bitwise in the engine test | engine test on the tiny file: cpu-tested (`session_reuse`: 67 of 77 positions reused, ids and first-token logits equal); real file `gpu.q4_reuse` and served `agent_turn.py --fresh-compare`: compiled | not run |
| V-L | device projector features against llama.cpp's for the same file and the same pixels: 5e-2; the 0.138 against the BF16 tower is reported, not gated. Verdict: if llama.cpp-to-BF16 is 0.138 +/- 0.03 and V-L passes, the distance is the projector file's quantization | llama.cpp-to-BF16 = 0.1432 (inside the band): cpu-tested (llama.cpp b11719 on the CPU); `gpu.q4_vision` V-L: compiled | not run |
| Flip rule, `narrow_rows` | on iff K2 prints "narrow bits same" for every class of all three files and D1 passes with it | written | not run |
| Flip rule, adaptive drafting | on iff D1 passes with it, tool-turn tokens/s at maximum 15 is at least 0.97x non-adaptive, and prose at 15 is at least 0.97x prose at 4 non-adaptive | written | not run |
| Prefill default | `--muse-prefill` stays `exact` | written | |

The ladder, the bisect (CPU half: exact-to-llama.cpp distance grows from 8.4e-3
after layer 0 to 0.159 after layer 49; the quantized file accounts for the
distance to BF16; reading, not the rule's verdict: llama.cpp's CPU arithmetic
and the file, not this engine's kernels) and the vision numbers are in the
sections below. The rule's device half (device-to-exact at most 1e-3 at every
layer) is not run.

## Q5 and Q6 (UD-Q5_K_XL and UD-Q6_K_XL; package M1, branch `q2/ladder`)

Nothing in this section is measured on the device: every measured cell is `not run`.
The gates were written before any run (plan `muse-quant-2`, section 1.1) and are
copied here.

### Gates, per file (Q4, Q5, Q6), on the device

| Gate | Statement | Q4 | Q5 | Q6 |
| --- | --- | --- | --- | --- |
| K2 | kernel check per (type, shape) class against the CPU oracle, 1e-5; grouped and GEMV bits equal to the single launches (`gpu.q4_kernels`) | not run (Q4 passed in 0.3.0) | not run | not run |
| L-T2 | teacher-forced top-1 against llama.cpp on the same file: 100% where llama.cpp's margin is at least 1.0, at least 97% over all positions (`compare_reference.py --gates L-T2`) | not run | not run | not run |
| L-T3 | 32 greedy ids against llama.cpp, at least 2 prompts (`short`, `toolcall`; all 8 if captured): a prompt passes if identical, or if the first difference is at a position where llama.cpp's own margin is below 0.5; every measured prompt must pass (`--gates L-T3`) | not run (0.3.0: 5 of 8, failed as written) | not run | not run |
| L-T5 | residual distance to llama.cpp at the taps; reported, not gated | not run | not run | not run |
| D1 | drafted ids equal undrafted ids, 8 prompts x 64 tokens at maxima 4 and 15 (hard) | not run (Q4 passed in 0.3.0) | not run | not run |
| D2 | accepted draft tokens per round, tool prompt at 15; reported for Q5 and Q6, not a gate there | not run | not run | not run |

### What ran (CPU, no device)

| Check | Result | Label |
| --- | --- | --- |
| Tensor types of the three files read from the header (`tools/gguf_types.py`, `docs/artifacts/gguf-types-q{4,5,6}.md`) | Q4 = F32 313, Q4_K 410, Q5_K 8; Q5 = F32 313, Q8_0 164, Q5_K 104, Q6_K 150; Q6 = F32 313, Q8_0 314, Q6_K 104; no other type in any file, so no file is left out | read from the header |
| `muse_glimmer.gguf_files_real`, `gguf_kquant_cpu_real`, `dflash_plan_real` with each of the three files (`GUFO_MUSE_GLIMMER_GGUF_FILE`, `GUFO_MUSE_GLIMMER_DFLASH`) | pass with each file (`docs/evidence/ctest-m1-real-q{4,5,6}.log`; the drafter claim is 1.806 GB at 8192 for all three) | cpu-tested |
| `muse_glimmer.gguf_session` (model id from the tensor types: Q4_K present gives Q4, else Q5_K gives Q5, else Q6_K gives Q6) | pass | cpu-tested |
| `tools/test_compare_reference.py` (the L-T2 and L-T3 rules on synthetic captures) | ok | cpu-tested |
| Device tests with the file variables, `--ref-dir`, `--d2` | compiled | compiled |

### Not run

- Every device measurement of Q5 and Q6: kernels (the Q8_0 and Q6_K classes of the main model have never run in the
  single-row route), parity against llama.cpp (captures `q5v1` and `q6v1` are package M2), D1, speeds, memory, serving.
- The article's llama.cpp decode figures (11.65 / 6.70 / 7.30 tokens/s) are quoted, in the order Q4, Q5, Q6 as given; their
  mapping to files was not checked here.

## Quantized model (release 0.3.0)

### In short

Measured on the device (gfx1151, Gufo 0.41.0, Linux 7.4.0-rc6, 2026-12-13),
weakest result first:

1. **Q-T5 fails as written from layer 25 on, and passes restated.** The
   last-position residual of the device against llama.cpp's CPU run of the
   same GGUF is 1.1e-2 to 1.3e-2 after layer 1 and 2.2e-2 to 2.3e-2 after
   layer 13 on every prompt, then grows: at most 5.7e-2 after layer 25, 0.104
   after layer 37 and 0.247 after layer 51 (gate 5e-2). Against the
   transformers BF16 capture, at the four layers both captures tap (13, 25,
   37, 51), the device is no farther than llama.cpp is: the ratio of the mean
   distances is 0.96, 0.95, 0.97 and 0.99, and the device is the closer of
   the two on 29 of 32 (layer, prompt) cells. That restated gate was written
   after the result, as 0.1.0's T5-fp32 was. Two diagnostics that emulate
   parts of llama.cpp's CPU arithmetic on the device (its Q8_K rounding of
   every projection input; its binary16 flash-attention accumulator) remove
   40 to 70 percent of the layer-1 distance and none of the deeper one, so
   the cause of the remaining device-to-llama.cpp distance was **not
   attributed** in the device round; the bisect below (package M6) puts an exact
   CPU reference on the same curve. What the restated gate checks is that the device is no
   farther from BF16 than llama.cpp's own CPU arithmetic is.
2. **Q-T3 fails as written: 5 of 8 prompts give identical 32 greedy ids
   (gate 6).** Each of the three differs first where llama.cpp's own margin
   is under 0.5 (code at token 30, margin 0.18; factual at 3, 0.41;
   multiturn at 4, 0.19), as the gate's second clause requires. With
   llama.cpp's Q8_K activation rounding emulated on the device, 6 of 8 are
   identical. Against BF16 the device's greedy ids are identical on 5 of 8
   prompts, the same count as llama.cpp's.
3. **V-Q passes on its main clause, compared as text, and the projector's
   features are 0.138 from the official tower.** The served image request
   (the quantized projector, the question before the image as in llama.cpp's
   capture) has llama.cpp's 321 prompt tokens and its answer begins with
   llama.cpp's 16 greedy tokens exactly (90 characters). The capture holds the
   16 ids and their text but no prompt ids and no margins, and the response
   gives text, so this is a text comparison, a weaker oracle than ids. Image
   features against llama.cpp's were not captured. The test's own check of the
   K-quant projector against the official BF16 tower, through the same device
   tower code, measures 0.138 against its 0.1: the difference is the weights.
   **Settled on the CPU (muse-quant-2, package M7, cpu-tested; device V-L
   not run):** llama.cpp b11719 CPU, run on the same 448 x 448 test image with
   the same `mmproj-kquant.gguf`, produces projector rows that are **0.1432**
   (relative L2, cosine 0.990) from the official BF16 tower's features, inside
   the plan's 0.138 +/- 0.03 band; its pixel tensor equals the processor's to
   2e-8 relative (max 5.9e-8). So an independent implementation of the same
   projector file lands where the device tower does: the distance is the
   projector file's own quantization, not the device tower. The comparison
   needs llama.cpp's input norm: mtmd's raw output is 0.3131 from BF16
   because llama.cpp's text graph applies a parameterless RMS norm to every
   input embedding (`embd_norm`, eps 1e-5) and the official tower ends in the
   same norm; the capture applies it. Capture: `muse-q4.ref/img/llama.safetensors`
   (sha256 68d92a8d...98a1), tool `tools/reference/llama_vision.cpp`, payload
   `tools/dev/payloads/muse-q2-vision.sh`, comparison
   `tools/compare_image_features.py`. The device-to-llama distance (gate V-L
   5e-2 in `gpu.q4_vision --pixels`) still has to be measured on the device;
   the gate on the BF16 distance is retired (plan 1.1, written before the run).
4. **K1 with the shipped binary16 K/V cache is 4.97e-4 against the gate's
   1e-4** on the tiny model; with an FP32 cache it is 1.45e-6 (the gate
   separates kernel and graph error from cache rounding; greedy ids equal in
   both). The real-model gates run with the binary16 cache.
5. **Prefill is slow.** 107.6 tokens/s at 512 tokens (probe); a served
   1925-token prompt takes 32.2 s to its first token (about 60 tokens/s). The
   prefill runs in 64-row chunks with one attention pass per row; nothing
   faster was written for this release.
6. **Everything else passes as written.** K2: every (type, shape) class of
   the file within 2.95e-7 of exact dequantization (gate 1e-5). G-inv: appends
   of 1, 5 and 16 rows and truncate-then-re-append bit-identical. Q-T2: 415 of
   415 confident positions give llama.cpp's top-1, last-position logits within
   3.2e-2 (gate 5e-2). Q-T4: two runs identical, and three parity jobs (two
   decode routes, two prefill launches) give bit-identical dumps. D1: drafted
   greedy ids equal undrafted ones on 8 of 8 prompts at draft maxima 4 and 15
   (and the tool and prose prompts at 3, 4, 8 and 15, 256 tokens). D2: 6.97
   accepted draft tokens per round on the tool-calling prompt at maximum 15
   (gate 4; llama.cpp's own CPU run gave about 5.7).
7. **Serving passes.** From a module installed by the SDK route, `gufo serve
   llm` passes every check of `tools/serving_check.py` with the drafter off, at
   4 and at 15 (non-stream, stream, stop sequence, context-limit 400, long
   prompt, tool prompt, native tools refused, reasoning effort low and high),
   with greedy texts equal across the three; `gufo prompt` answers. Decode:
   **12.28 tokens/s undrafted** on the probe (llama.cpp reports 11.4 to 13.8
   for this file), 11.07 served; with the drafter at 15, **24.6 tokens/s on a
   tool-calling turn and 20.9 on prose** served. Memory: 16.96 GB for the
   model, 1.87 GB more for the drafter, 3.84 GB more for the image tower on
   the first image.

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

gfx1151, Linux 7.4.0-rc6, Gufo 0.41.0, 2026-12-13. "Kit" names the output
directory of the shared GPU kit; logs are in `docs/evidence/device/q4-*` (host
paths replaced). `overlap` marks a job that had a CPU-only job of another unit
beside it: its speeds are not clean, its numerics are unaffected.

| Gate | Result | Kit |
| --- | --- | --- |
| K1 | FP32 cache: worst tap or logits rel L2 1.453e-6, greedy equal: **pass**. Binary16 cache (shipped): 4.966e-4, greedy equal: **over 1e-4 as written**; the excess is the cache rounding, which the FP32 case excludes | `muse-q4-tiny-20261213T074659Z`, `muse-q4-tiny-20261213T075332Z` (`q4-tiny.log`) |
| G-inv | appends of 5 and 16 rows, one append of the whole prompt, and 1/16/5/2 splits bit-identical to single-token appends, both caches; truncate then re-append bit-identical to a fresh run: **pass** | same |
| K2 | 8 (type, shape) classes, worst 2.949e-7; embedding rows bit-equal; a row's result independent of the other rows; the grouped launch and the GEMV give the same bits for every class: **pass** | `muse-q4-parity-20261213T074717Z` (`q4-k2-kernels.log`) |
| Q-T1 | 8 of 8 (reference side, CPU) | `docs/artifacts/reference-q4v1.json` |
| Q-T2 | 415 of 415 positions with reference margin >= 1.0 give llama.cpp's top-1; worst last-position logits rel L2 3.21e-2 (factual): **pass** | `muse-q4-parity-20261213T074717Z` (`q4-parity1-compare.log`) |
| Q-T3 | 5 of 8 prompts give identical 32 greedy ids: **fails as written** (gate 6). The three others first differ at code token 30 (reference margin 0.18), factual token 3 (0.41), multiturn token 4 (0.19), all below 0.5 as the second clause asks | same |
| Q-T4 | two device runs identical: **pass**. The dumps of the three parity jobs (sixteen-row decode; GEMV decode; GEMV decode with the grouped prefill launch) are also bit-identical, 57 tensors each | `muse-q4-parity-20261213T074717Z`, `-075342Z`, `-080140Z` (`q4-parity*-same-as-run1.txt`) |
| Q-T5 | last-position residual against llama.cpp: layer 1 1.1e-2 to 1.3e-2, layer 13 2.2e-2 to 2.3e-2, layer 25 4.2e-2 to 5.7e-2, layer 37 6.9e-2 to 0.104, layer 49 0.129 to 0.242, layer 51 0.115 to 0.247: **fails as written** from layer 25 | `muse-q4-parity-20261213T074717Z` |
| Q-T5, restated after the result | at the layers both captures tap (13, 25, 37, 51), the device is no farther from the transformers BF16 capture `v1` than llama.cpp is: mean distance ratio 0.960, 0.948, 0.970, 0.986 (gate <= 1.0); device the closer on 8, 8, 7 and 6 of 8 prompts: **pass** (`docs/artifacts/q4-taps-three-way.json`) | `muse-q4-parity-20261213T080140Z` dump, compared on the CPU |
| D1 | drafted greedy ids equal undrafted ones on 8 of 8 prompts x 64 tokens at maxima 4 and 15, and on the tiny pair (CPU and device): **pass**. Also every 256-token run of the table below, at maxima 3, 4, 8 and 15, and every served request at maxima 4 and 15 | `muse-q4-dflash-20261213T081056Z` (overlap), `muse-q4-tiny-20261213T075332Z`, `muse-q4-serve-20261213T084026Z` |
| D2 | tool-calling prompt at maximum 15: 6.97 accepted draft tokens per round (32 rounds, 458 drafted, 223 accepted), gate >= 4: **pass** | `muse-q4-dflash-20261213T081056Z`; again in `muse-q4-speed-20261213T084832Z` |
| V-Q | served image request (`gufo serve llm`, drafter at 4, the question before the image as in the capture): 321 prompt tokens, as llama.cpp's; the answer begins with llama.cpp's 16 greedy tokens exactly (90 characters): **pass on the main clause, compared as text** (the capture holds no margins and no prompt ids; the response gives text, not ids). Image features against llama.cpp's: not captured, not run. The test's extra check of the K-quant projector against the official BF16 tower, both through the same device tower code: rel L2 0.138 against its 0.1, **fails**; only the weights differ | `muse-q4-vision-20261213T085448Z` (`q4-vision-*`) |

Information, not gated:

- **Drift against BF16 (`v1`)**: device top-1 agreement 0.882 over all
  positions and 0.978 where the v1 margin is >= 1.0; greedy ids identical on 5
  of 8 prompts. llama.cpp on the CPU with the same file: 0.870, 0.978, 5 of 8.
- **Diagnostics** (`GUFO_MUSE_GLIMMER_Q4_EMULATE_Q8K`,
  `GUFO_MUSE_GLIMMER_Q4_EMULATE_FA16` in the parity test; never set by the
  provider): with llama.cpp's Q8_K rounding of every projection input
  emulated, the layer-1 residual distance drops to 3.6e-3 to 7.6e-3 and Q-T3
  becomes 6 of 8, but layers 13 and later stay as far or farther (worst 0.282);
  emulating llama.cpp's binary16 flash-attention accumulator changes nothing
  by more than 1e-3. The remaining device-to-llama.cpp distance after layer 13
  is not attributed (`muse-q4-parity-20261213T075342Z`,
  `muse-q4-parity-20261213T080140Z`, both overlap).

Speed and memory (clean jobs, no overlap, unless marked):

| Measure | Value | Kit |
| --- | --- | --- |
| Load (probe; local NVMe, warm page cache) | 731 tensors, 15,865,108,480 bytes as stored, uploaded in 2.80 s (5.6 GB/s); open 3.06 to 3.13 s | `muse-q4-speed-20261213T084832Z` |
| Device memory | claim 16.341 GB at context 8192; free device memory down by 16.962 GB. Drafter claim 1.806 GB, down by 1.871 GB more (111.75 GB free of 137.44 after both). Peak GTT 18.72 GB (probe and drafter jobs), 18.90 GB serving with the drafter | same; `muse-q4-serve-20261213T084026Z` |
| Decode, 128 tokens, undrafted (probe) | **12.28 tokens/s** (GEMV route; llama.cpp reports 11.4 to 13.8 for this file); 7.41 on the sixteen-row route, same ids | `muse-q4-speed-20261213T084832Z` |
| Prefill, 512 tokens (probe) | 107.6 tokens/s (grouped launch); 98.5 one launch per sixteen rows | same |
| Drafter table, 256 tokens (`gpu.dflash --bench`) | prose: 11.38 (max 0), 14.93 (3), 15.55 (4), 16.21 (8), 18.12 (15) tokens/s, 1.82 to 2.91 accepted per round; tool-calling: 9.37, 13.52, 14.68, 17.95, **24.36** tokens/s, 2.22 to 6.97 per round. Every run's ids equal the max-0 run | same |
| Served (`gufo serve llm`, `tools/bench_decode.py`, 256 tokens) | prose: 11.07 (draft off), 15.55 (3), 16.79 (4), 18.12 (8), 20.88 (15) tokens/s; tool-calling: 10.12, 15.59, 16.08, 18.34, **24.60** tokens/s; acceptance 0.23 to 0.63 (prose), 0.40 to 0.77 (tool); greedy text independent of the draft maximum | `muse-q4-serve-20261213T084026Z` |
| Served long prompt | 1925 prompt tokens: 32.2 s to the first token (about 60 tokens/s) | same |
| Image tower | the K-quant projector uploaded as 3.84 GB in 6.4 s; 256 image tokens encoded in 0.35 s; peak GTT 23.46 GB with the model, drafter and tower | `muse-q4-vision-20261213T085448Z` |

### Bisect of the distance to llama.cpp (package M6; CPU half measured, device half not run)

Question: the device's residual distance to llama.cpp's CPU run of the same GGUF grows from 2.2e-2 after layer 13
to 0.247 after layer 51. Is that this engine, llama.cpp's CPU arithmetic, or the file? A neutral reference
decides: `tools/reference/exact_layers.cpp` runs the llama.cpp b11719 graph on the real UD-Q4_K_XL file on the CPU,
one layer at a time (a layer dequantized, every row run through it, freed; FP64 accumulation; the graph of
`MODEL-CONTRACTS.md`, validated on the tiny model to 1e-6 against an independent torch graph and to 1e-2..3e-2 against
llama.cpp itself). llama.cpp's own `l_out` of all 52 layers was captured for the same ids
(`llama_capture --all-layers`). Rule, written before the runs (`tools/bisect_layers.py`): device-to-exact at most
1e-3 at every layer and exact-to-llama growing (value after layer 51 at least twice the value after layer 13) is
llama.cpp's CPU arithmetic; device-to-exact growing is this engine, with the first layer named; both small means
the earlier comparison was misaligned; exact-to-BF16 as large as llama.cpp-to-BF16 (ratio at least 0.9) means the
quantized file accounts for the distance to BF16.

Measured (CPU lane, `muse-q2-bisect-exact-20261213T093542Z` and `muse-q2-bisect-llama-20261213T093543Z`; q4v1 ids,
prompts `system` (46 tokens) and `factual` (70); exact run 216 s wall, 1,618 s CPU, 16 threads; not cut):

| Layer | exact to llama.cpp, last position (mean; worst of 2) | all positions (mean) |
| --- | --- | --- |
| 0 | 8.42e-03 (8.64e-03) | 1.07e-02 |
| 1 | 1.27e-02 (1.29e-02) | 1.37e-02 |
| 3 | 1.56e-02 (1.60e-02) | 1.63e-02 |
| 6 | 1.83e-02 (1.83e-02) | 1.86e-02 |
| 9 | 2.05e-02 (2.09e-02) | 2.10e-02 |
| 13 | 2.24e-02 (2.29e-02) | 2.46e-02 |
| 17 | 2.39e-02 (2.42e-02) | 2.80e-02 |
| 21 | 3.22e-02 (3.24e-02) | 3.17e-02 |
| 25 | 4.48e-02 (4.71e-02) | 3.78e-02 |
| 29 | 5.54e-02 (5.65e-02) | 3.96e-02 |
| 33 | 5.65e-02 (6.05e-02) | 3.87e-02 |
| 37 | 8.96e-02 (9.73e-02) | 4.79e-02 |
| 41 | 1.22e-01 (1.33e-01) | 5.50e-02 |
| 45 | 1.53e-01 (1.70e-01) | 6.73e-02 |
| 49 | 1.59e-01 (1.88e-01) | 8.71e-02 |
| 50 | 1.51e-01 (1.81e-01) | 8.93e-02 |
| 51 | 1.33e-01 (1.44e-01) | 8.53e-02 |
Relative L2, ||llama.cpp - exact|| / ||exact||; the full 52-layer curve is `docs/artifacts/bisect-cpu-last.txt` and
`bisect-cpu-all.txt` (with per-prompt values in the `.json` files). Alignment check: exact layer 13 against llama.cpp
layer 13 is 2.2e-2, against layers 12 and 14 it is 0.60 and 0.58, so the two captures are aligned (llama.cpp's
`l_out-n` is the residual after layer n, as the engine's tap n).

What the CPU half shows:

1. **The exact run reproduces the growth.** Exact-to-llama.cpp is 8.4e-3 after layer 0, 2.2e-2 after layer 13,
   4.5e-2 after layer 25, 9.0e-2 after layer 37 and 0.13 to 0.16 after layers 49 to 51: x6.0 from layer 13 to 51 on the
   last position (x3.5 over all positions). The earlier device-to-llama.cpp curve is therefore not specific to the device:
   an FP64-accumulating reference that does not run this engine's kernels or llama.cpp's gives the same curve.
2. **The earlier device distances sit on the exact curve.** At the four taps of the earlier three-way report, the device's
   distance to llama.cpp and the exact run's distance to llama.cpp (same prompts, same denominator) differ by at most
   1.1e-4 (relative):

| After layer | earlier device to llama.cpp | exact to llama.cpp | lower bound on device to exact |
| --- | --- | --- | --- |
| 13 | 2.2350e-02 | 2.2346e-02 | 3.9e-06 |
| 25 | 4.4791e-02 | 4.4757e-02 | 3.4e-05 |
| 37 | 8.9483e-02 | 8.9529e-02 | 4.6e-05 |
| 51 | 1.3676e-01 | 1.3687e-01 | 1.1e-04 |

   This is a lower bound only: equal distances to llama.cpp do not prove that the device equals the exact run (that is
   the device half, device-to-exact at most 1e-3), but a device that departed from the exact run would have to depart
   in a direction that leaves its distance to llama.cpp unchanged to four digits at each tap.
3. **The file accounts for the distance to BF16.** Distance of the last-position residual to the transformers BF16
   capture `v1`:

| After layer | exact to BF16 | llama.cpp to BF16 | ratio |
| --- | --- | --- | --- |
| 0 | 0.065 | 0.065 | 0.990 |
| 13 | 0.074 | 0.078 | 0.957 |
| 25 | 0.145 | 0.152 | 0.956 |
| 37 | 0.250 | 0.252 | 0.990 |
| 50 | 0.493 | 0.490 | 1.005 |
| 51 | 0.714 | 0.687 | 1.040 |
   Mean ratio over the shared taps 13, 25, 37 and 51: 1.013 (rule: at least 0.9). The quantized file alone puts the
   residual as far from BF16 as llama.cpp does; llama.cpp's arithmetic adds about 4 percent at layers 13 and 25 and nothing
   measurable after (at layers 50 and 51 the exact run is the farther of the two, ratios 1.005 and 1.04). The distance to BF16 at layer 51
   is large for both (0.71 mean, 1.04 on `factual`); its cause was not looked into.
4. **llama.cpp's f32 K/V cache changes nothing.** The capture with K and V held as f32 (`--kv f32`; the cache reports f32)
   is bit-identical to the f16 capture (equal SHA-256, `llama-kvf32.safetensors`). The cause (the CPU flash-attention path
   was not read) is not investigated; the result is that the K/V rounding is not part of the distance.

**Verdict, CPU half (CPU data only): the distance is neither a misalignment nor a property of this engine's kernels
alone; it is built into the quantized graph as llama.cpp's CPU arithmetic and the exact one compute it, it grows
at the same rate as the device's, and the file accounts for the distance to BF16.** The fixed rule's two device tests
(device-to-exact at most 1e-3 at every layer; first layer over it) need the device dump: `muse-q2-bisect` (probe
`--taps all`, plus the one-layer replay `--replay-in`, which feeds layer L the exact residual of layer L-1 on the device)
is written and compiled and has not run. Until it runs the statement "llama.cpp's CPU arithmetic" is the CPU-side
reading, label: **cpu-tested, device half not run**. Q-T5 stays reported, not gated (plan 1.1).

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

- Image features against llama.cpp's (no such capture), and V-Q by ids with
  margins (the capture has neither prompt ids nor margins): V-Q was compared
  as text.
- UD-Q5_K_XL and UD-Q6_K_XL on the device (the files and the engine's accepted
  types are CPU-checked only); model ids for them.
- Contexts above 8192 on the device (the engine accepts up to 32768); prompts
  longer than 1925 tokens.
- Sampling at a temperature above 0, with or without the drafter: every
  device measurement is greedy.
- `gufo chat`; more than one session; repeated loads and long-running
  behaviour.
- A prefill faster than the 64-row chunked path.
- The reasoning-channel split; the official chat template (the GGUF carries an
  older one). Reasoning effort was sent at "low" and "high" and both were
  answered; "low" changed the text, "high" equals the default.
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
