# Status

## Muse Glimmer 1.5 on gfx1151

[Strix Halo report](STRIX-HALO.md) covers the follow-up runs on Gufo
`cf78175` (API 0.3.117) with the two CLI fixes. It includes
[Unsloth](UNSLOTH.md), [activation and cache quantization](W4A8.md)
and [answer checks](QUALITY15.md). The updated build on API 0.3.117 passed all 32 selected CPU tests.
The two Unsloth releases each passed 43 real chat-template checks,
including explicit choices for preserving previous assistant thoughts.
Five synthetic GPU tests passed for tiny Q4, W4A8, packed global KV,
attention and DFlash-2. The 0.3.111 SDK install listed all four 1.5
profiles. See the [build recipe](BUILD15.md).

### Serving regressions

On Gufo API 0.3.117 the [1.5 loopback check](../tools/serving_check_15.py)
ran twice with the UD-Q4_K_XL pair, a 1,024-position cache and low effort.
[Target only](evidence/device/glimmer15-serve-off.json) and
[adaptive DFlash-2 at maximum 15](evidence/device/glimmer15-serve-adaptive.json)
returned identical completion counts, finish reasons and SHA-256 digests of
both the reasoning and the answer for buffered and streamed requests.
This included a 417-token image prompt with a 112-token completion.
In each process the valid requests followed four HTTP 400 responses for
unsupported tools, a reasoning token budget, malformed image data and an
image prompt exceeding the context. No model reload was needed.

We also installed the [tokenizer discovery fix](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/198c58d521311f6853d42aad87cb7938164d1531)
from source into a clean Gufo 0.3.111 SDK store. All four 1.5 profiles
appeared. Its adaptive HTTP run produced a byte-identical copy of the
0.3.117 adaptive receipt above. On the linked 0.3.117 build, the
32 selected CPU tests passed again. GPU prompts with the official
INT4 folder and an Unsloth GGUF in a simulated install layout both
returned the correct arithmetic answer with the assistant loaded.
The latter used a nested `tokenizer/` and no companion overrides.
This exercised file discovery without downloading a second copy
through the Gufo model installer.

Repeat with `--draft-max 0` and `--draft-max 15` on different free ports,
using a fresh output directory for each run.

```sh
python3 -I tools/serving_check_15.py --gufo-bin "$B/gufo" \
  --extensions-dir "$EMPTY" --model-dir "$UD" --port 19044 \
  --draft-max 15 --out "$OUT"
```

Here `$EMPTY` is an empty directory for an in-tree build and `$UD` is the
directory containing the [Unsloth components](UNSLOTH.md). The
[review guide](REVIEW15.md) covers the host settings and error paths.

### Initial validation

Tested on 2026-12-19 with a Ryzen AI Max+ 395 and Radeon 8060S. The
extension was installed from source with Gufo `d91c00a` (API 0.3.111).
An in-tree build with `96fe7e3` (API 0.3.116) also compiled the test targets.

### Files and rendering

- The real 12-shard BF16 map contains 1,436 tensors. The real Q4_K model
  contains 418 Q4_K matrices and 313 FP32 tensors. Gufo lists the BF16 and
  GGUF models separately.
- [Repacking the native INT4 files](INT4.md) reproduced the full SHA-256
  digests of all three official GGUF files. The converter passed seven
  offline unit tests. The 1.5 projector passed all 810 checks against the
  native INT4 shard, including a bitwise comparison of all 809 tower roles.
- The [quantization specification](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json)
  identifies the final vision projection as trained with the INT4 language
  model. Its relative L2 distance to the BF16 model is 0.005132. The test
  checks the exact digest against the INT4 checkpoint and reports the BF16
  distance separately.
- Both the embedded 1.5 template and the BF16 template passed 41 checks
  against fixtures from Transformers 5.17.0, including effort levels, media
  placeholders and escaped control tokens. The fixture with tool definitions
  exercises template rendering only.
- Of 35 CPU tests, 34 passed. The original Jacobian lens file test skipped
  because its weights were absent. Eight targeted checks of the 1.0 tokenizer,
  GGUF and drafter also passed. All eight selected GPU tests passed, including
  real Q4_K kernels, paired attention, residual fusion, prefix reuse and the
  DFlash-2 fixture. [BF16 measurements](BF16.md) cover repeated greedy runs
  with the same prompts used for [INT4](DFLASH2.md).

### Serving

The SDK module ran on loopback with one session and RAM checkpoints disabled.
`tools/serving_check.py` covered greedy streaming and non-streaming output,
stop sequences, rejection of oversized prompts and unsupported tool requests,
reasoning effort and a synthetic 224 × 224 image. The test image produced a
225-token prompt. Each HTTP run completed successfully.

| Model | Context | Draft maximum | Longer prompt tokens | Checks passed |
| --- | ---: | ---: | ---: | ---: |
| 1.5 Q4_K | 4,096 | 3 | 1,569 | 18 |
| 1.5 Q4_K | 4,096 | 0 | 1,569 | 20 |
| 1.5 Q4_K | 4,096 | 8 | 1,569 | 20 |
| 1.5 Q4_K | 4,096 | 15 | 1,569 | 20 |
| 1.5 BF16 | 2,048 | off | 860 | 18 |

The initial build covered maxima 0 and 3. The optimized build covered 8
from network storage and 15 from local NVMe, with the tokenizer beside the
GGUF files in the local case. The four Q4_K runs returned the same greedy text for
the plain, tool-prompt
and image requests. See [DFlash-2](DFLASH2.md) for the token-level comparison
and rates. The image check verifies that a request generates text. It does
not assess whether the caption is correct. The tests do not establish parity
with an external engine or validate the full training context.

## Earlier releases

Labels used on every claim: **written** (in the tree, not built), **compiled**
(built for gfx1151 in the in-tree build and through the SDK route; nothing
executed on a device), **cpu-tested** (ran on the compute host's CPU with every
device hidden), **reference-captured** (taken from transformers on the real
weights), **measured** (run on the device), **assumed** (not checked). The
package sections further down were written before the device round and keep
their labels as they were then; the device round below supersedes them.

## Device round of 0.4.0 (unit muse-q2-speed, 2026-12-13): measured

Device: gfx1151 (Radeon 8060S, 128 GiB unified memory), Gufo 0.41.0, each step through the GPU kit. Every figure
names the kit output directory it comes from; the scrubbed logs are in `docs/evidence/device/q2-*`. The 0.4.0
gates and their results are in [QUALITY.md](QUALITY.md), "Release 0.4.0". Speeds from a run that has an
`overlap` file (the CPU lane was busy) are marked as such.

Trees: the first rounds (kernels, narrow, parity, prefill) ran on `q2-int` at 41a84a8 (the Q8_0 fix), with all new
options off unless the run turned one on. The final build is `q2-int` with `narrow_rows` on by default and without
the `--muse-prefill` option (eee48f5, SDK-route store installed from it). It ran D1, the vision step, the agent
turns, the serving checks, the Q6 parity and the ladder. Between that build and the released tree, the only
changes are the dropped UD-Q5_K_XL id (manifest, lock file, the id a Q5_K file is served under), documentation and
payloads. The CPU tests ran again on the released tree (below).

| Step | Kit output | Result |
| --- | --- | --- |
| Kernels Q4 (K2, grouped, GEMV and narrow bits, per-class timings) | `muse-q2-kernels-20261213T104858Z` | pass, 8 classes; one target pass at 1 / 4 / 8 / 16 rows is expected at 67.7 / 68.8 / 78.1 / 124.0 ms (projections and head, sum of single launches) |
| Kernels Q6 | `muse-q2-kernels-20261213T105118Z` | pass, 7 classes, after the Q8_0 one-row fix (41a84a8); 101.2 / 111.9 / 125.4 / 158.5 ms |
| Narrow widths, round profile, adaptive (Q4) | `muse-q2-narrow-20261213T105618Z` (overlap) | tiny G-inv with narrow on: every line bit-identical; bench with narrow off and on (below); round profile; adaptive bench |
| Parity Q4 (L-T2, L-T3, L-T5, D1 off and on, rule G) | `muse-q2-parity-20261213T111613Z` | L-T2 fails as written (94.8% of all positions; 100% confident); L-T3 pass; D1 pass both routes; rule G holds (3.34e-6) |
| Fast prompt route Q4 (F-1 to F-4, speeds by stage) | `muse-q2-prefill-20261213T111645Z` | F-1 fails as written; F-2, F-4 pass; F-3 2.47e-2; slower than exact (below) |
| Vision V-L (Q4 projector) | `muse-q2-vl-20261213T113328Z` | fails as written: 0.0844 against 5e-2 |
| D1 on the final build, narrow on by default; D1 and bench with adaptive drafting | `muse-q2-parity-20261213T113602Z` | D1 8 of 8 at 4 and 15; adaptive: D1 8 of 8; bench tool at 15 23.29, prose at 15 20.33 tokens/s (below the rule, stays off) |
| Agent turns and R-1 (Q4, exact, drafter 0 and 15) | `muse-q2-agent-20261213T114814Z` | R-1 pass (engine and served, drafter 0 and 15). Turn 1 (5,877 prompt tokens, cold): 156.8 s to the first token at drafter 0, 158.4 s at 15. Turn 2 (6,069 tokens, 5,898 reused, 171 read): 6.7 s at 0 and 7.5 s at 15, against 164.1 and 165.6 s on a fresh server. Decode at about 6,000 positions: 5.5 tokens/s at 0, 7.2 at 15 (102 of 324 drafts accepted) |
| Serving checks Q4 with bench and image | `muse-q2-serve-20261213T120340Z` | pass: 18 of 18 checks with the drafter off, image request included (15.1 s); 18 of 18 at 4, greedy texts of the plain and tool prompts equal to the run without the drafter. Ready in 4.0 s and 6.0 s; a 1,925-token prompt in 30.5 s; 64 tokens at 11.0 tokens/s undrafted and 25.9 at 4. Served bench, 256 tokens, prose and tool at maxima 0/3/4/8/15: 11.27, 24.47, 23.87, 18.32, 20.90 and 10.10, 22.59, 21.56, 18.62, 24.98. `gufo prompt` answers. Peak GTT 21.6 GB with the image tower |
| Parity Q6 on the final build | `muse-q2-parity-20261213T120921Z` | L-T2 pass (98.17%, 401 of 401 confident); L-T3 pass (8 of 8 identical); L-T5 worst 0.156; D1 pass with narrow on (max 0 8.03, max 4 18.09, max 15 21.55 tokens/s in the D1 loop); rule G holds on this file too (worst 3.21e-6 at layer 51, FP32 K/V). Load 5.01 s; claim 26.73 GB, measured 27.18 GB; peak GTT 28.9 GB |
| Ladder Q4 and Q6, narrow on | `muse-q2-ladder-20261213T121423Z` (Q4), `muse-q2-ladder-20261213T121804Z` (Q6), no overlap | Q4: load 3.1 s, decode 12.26 tokens/s (GEMV, 128 tokens), prefill 106.6 at 512, peak GTT 18.7 GB; bench prose 11.31, 23.32, 22.03, 16.47, 18.30 and tool 9.25, 18.52, 18.83, 18.09, 24.54 at maxima 0/3/4/8/15. Q6: load 5.0 s, decode 8.11, prefill 100.0, peak GTT 28.9 GB; prose 7.77, 16.56, 17.03, 15.07, 17.12 and tool 6.71, 14.05, 14.34, 15.29, 20.35. Every drafted run's ids equal max 0 |
| Serving checks Q6 | `muse-q2-serve-20261213T122242Z` | pass: 16 of 16 checks with the drafter off, 18 of 18 at 4 with greedy texts equal to the run without it. Ready in 6.0 s and 8.0 s; a 1,925-token prompt in 31.9 s; 64 tokens at 7.51 tokens/s undrafted and 18.63 at 4 (0.3.1: 7.48 and 13.24). `gufo prompt` answers. Peak GTT 29.1 GB |
| Fast route with BF16 product output (probe only) | `muse-q2-prefill-20261213T122541Z` | what was tried after the first run: the BF16 engine's hipBLASLt plans (BF16 in, BF16 out, widened to FP32) instead of FP32-output plans. Each FFN product at 512 rows took 0.15 to 0.17 s instead of 1.25 s, and the route read 512 tokens at 224.9 tokens/s (exact 105.4) and 1,925 tokens at 98.8 (19.5 s), where attention is 15.7 s (81%). F-1 was not rerun with BF16 output. The option stays out: F-1 failed as written, and the exact route itself is at 569 of 600 on this file |

Not run: the `muse-q2-bisect` device step (rule G came from the parity run's dump, so the step was cut); the fast
route on Q6; the agent turns in fast mode (the option is not offered); a served Q6 bench and image.

## Integration of 0.4.0 (package M8): what branch `q2-int` contains

Labels as above. `q2-int` = `q2/ladder` (head 353a2c6) with `q2/ref`, `q2/reuse`, `q2/bisect`, `q2/vision`,
`q2/verify` and `q2/prefill` merged in that order. **No package was left out**: every branch exists and its
tests were green on its own tree. Version 0.4.0 (`extension.json`). Every new option defaults to off or exact.

| Package | Branch head merged | Merge | Label |
| --- | --- | --- | --- |
| M1 ladder (Q6 id, pins, payloads, gates) | 353a2c6 | base | compiled, cpu-tested |
| M2 ref (capture `q6v1`) | 37bd593 | clean | reference-captured |
| M5 reuse (fixtures, `session_reuse`, `gpu.q4_reuse`, `agent_turn.py`) | ff9d0c2 | clean | cpu-tested (CPU test), compiled (device test) |
| M6 bisect (exact layers, `llama_capture_layers`, `bisect_layers.py`, replay hook) | 917591f | docs only | cpu-tested (CPU half), compiled (device half) |
| M7 vision (`llama_vision`, V-L, `compare_image_features.py`) | a796897 | `gpu_q4_vision_test.cpp` (M1's file variables kept, M7's `--pixels`/`--dump-features` kept) | cpu-tested (llama.cpp distance), compiled |
| M4 verify (narrow widths 4 and 8, round profile, drafter seam, adaptive) | 8f75436 | `extension.cmake` (both blocks), `gguf_kquant_cpu_test.cpp`, `gpu_dflash_test.cpp` (M1's `--d2`/`--ref-dir` and M4's `--narrow`/`--profile`/`--loop`/`--adaptive`, D2 gate honours `--d2 report`), `gpu_q4_kernels_test.cpp` | compiled, cpu-tested (mirrors) |
| M3 prefill (`--muse-prefill`, fast route, stage timers) | 7e8c320 | `extension.cmake`, `extension.json` (both options kept), `gguf_engine_hip.{hip,hpp}`, probe | compiled, cpu-tested (BF16 rounding) |

Integration decisions: in `GgufEngineOptions` M3's stage-timer flag `profile` collided with M4's `RoundProfile* profile`;
M3's became `stage_timers` (the probe's `--profile` still sets it). Attention in `Layer` is wrapped by both M3's stage
timer and M4's event span. Projection dispatch (`Project`) is in the order of plan 1.2: (1) fast prefill chunk, (2) one
row and `gemv_decode`: GEMV, (3) `narrow_rows`: widths 4 and 8, (4) sixteen-row groups. The payloads' defaults now name
the tree `muse-q2-int`; `muse-q2-parity.sh` runs D1 with `--narrow off` unless `MUSE_Q2_NARROW` says otherwise, so a
narrow-kernel difference cannot fail the Q6 parity gate; new payloads `muse-q2-prefill.sh` (S4) and
`muse-q2-narrow.sh` (S1, S2, round profile, adaptive).

Build and tests, compute host, tree `muse-q2-int` (the commit in `staged-head.txt`):

| Check | Result | Label |
| --- | --- | --- |
| In-tree build of every manifest target (`tools/dev/build.sh`, `build.lock`, `-j24`) | exit 0, no warnings | compiled |
| All CPU tests (`cpu-tests.sh`, `ref.lock`, no GPU visible), Q4 file, drafter, projector and the tokenizer directory given | 100% of 34 passed, 1 skipped (`lens_file_real`: no lens given), 0 failed | cpu-tested |
| `gguf_files_real`, `gguf_kquant_cpu_real`, `dflash_files_real`, `dflash_plan_real`, `prefill_fast_cpu_real` with the Q6 file | 5 of 5 pass | cpu-tested |
| SDK-route install into an empty store (`tools/dev/sdk-install.sh`) and `gufo diagnose` | see the result file `muse-quant-2-integrate.md` and "SDK install" below | compiled |
| Device execution | see "Device round of 0.4.0" above | measured |
| The released tree (dev commit 1d7b8df: the Q5 id dropped, docs, payloads), rebuilt in place on the compute host after the device round | in-tree build exit 0; all CPU tests with the Q4 file, drafter, projector and tokenizer given: 100% of 34 passed, 0 failed; `gguf_session` (a Q5_K file now gets the neutral id) passes | compiled, cpu-tested |

## Device round (unit U1, release 0.3.1, 2026-12-13): measured

The setup was gfx1151, Linux 7.4.0-rc6 and Gufo 0.41.0, with the tree `q2/ladder`. Every device step ran as a job
of the shared GPU kit. "Kit" names the job's output directory under the kit's `out/`; `overlap` means a CPU-only job
of another unit ran beside it. Logs are in `docs/evidence/device/q2-*`, with host paths replaced. No GPU reset, ring
timeout or page fault appeared in any job's `kernel.txt`.

UD-Q5_K_XL is not part of the release. Its model id and lock entry were removed before release.

| Step | Result | Kit |
| --- | --- | --- |
| `gpu.q4_kernels` (K2) on UD-Q6_K_XL, first run | measured, **fail**: every class within 1.15e-7 to 1.51e-7 (gate 1e-5) and grouped bits the same, but the one-row GEMV bits differed from the sixteen-row kernel on all 5 Q8_0 classes (accumulation order) | `muse-q2-kernels-20261213T104708Z` |
| The fix | the one-row Q8_0 product takes the K-quants' sixteen-element route (`gemv_quant.hip`, `Q8_0Sub16GEMVKernel`), and the CPU mirror test holds Q8_0 to bit equality (`gguf_kquant_cpu` and `_real`, Q6 file: pass) | cpu-tested, then measured below |
| `gpu.q4_kernels` after the fix | measured, pass. Q6: 7 classes plus 64 head and 64 embedding rows, 1.15e-7 to 1.51e-7; Q4: 8 classes plus head and embedding rows, 2.47e-7 to 2.95e-7. Grouped and GEMV bits are the same for every class of both files; embedding rows are bit-equal | `muse-q2-kernels-20261213T105027Z` (Q6), `muse-q2-kernels-20261213T105058Z` (Q4) |
| `muse-q2-parity`, Q6: load smoke, `gpu.q4_parity`, `compare_reference.py --gates L-T2,L-T3`, L-T5 and drift reported, `gpu.dflash` D1 (D2 reported) | measured, every gate passes. L-T2: 98.17% overall, 401 of 401 confident. L-T3: 8 of 8 identical. D1: 8 of 8 at maxima 4 and 15. D2: 6.47 per round. L-T5 worst 0.156. Claim 26.728 GB, measured 27.177 GB; weights 26.25 GB uploaded in 4.58 s. Peak GTT 28.93 GB | `muse-q2-parity-20261213T105606Z` (overlap; parity unaffected) |
| `muse-q2-ladder`, Q6 | measured, clean: load 5.02 to 5.42 s. Decode without the drafter: 8.11 tokens/s (128 tokens, GEMV). Prefill: 100.4 tokens/s at 512 tokens. Prose at maxima 0/3/4/8/15: 7.77, 12.77, 14.09, 14.92, 16.99 tokens/s. Tool-calling turn at the same maxima: 6.71, 11.45, 12.43, 15.22, 20.37 tokens/s. Every drafted run's ids equal the undrafted ones. Peak GTT 28.93 GB | `muse-q2-ladder-20261213T110234Z` |
| `muse-q2-serve`, Q6, from an SDK-route install of this tree | measured, pass. Drafter off: 16 of 16 serving checks; with the drafter at 4: 18 of 18, greedy texts equal to the run without it. 7.48 and 13.24 tokens/s end to end; 1,925-token prompt in 31.8 s to the first token. `gufo prompt` answered. Peak GTT 29.12 GB | `muse-q2-serve-20261213T112122Z` |

The Q4 row of the ladder is the clean 0.3.0 speed job, `muse-q4-speed-20261213T084832Z`. The Q4 arithmetic is
unchanged in 0.3.1.

## Package M1 (ladder: model ids, pins, tests, payloads; branch `q2/ladder`, on `q4-int` 4d65e12)

Labels as above. The version is 0.3.1. The Q5 id that this package first added was removed before release.

| Item | State |
| --- | --- |
| Model id `muse-glimmer-30b-ud-q6-k-xl` (provider `muse_glimmer_gguf`, `model_ids` extended). Its components are as for the Q4 model: the one main GGUF, the same `dflash-kquant.gguf` and `mmproj-kquant.gguf`, and the tokenizer | written, measured (above) |
| `models.lock.json`: the id with size and sha256 of every component (Q6 26,265,362,976 B, fb5f80d1...2739; drafter, projector and tokenizer as for Q4) | written |
| Extension and Q4 model descriptions corrected (they said text only while images are served); `--muse-mmproj` help corrected | written |
| Runner: the served model id follows from the file's tensor types (`ModelIdFor`). A file with Q5_K and no Q4_K gets the neutral id. The weight bytes of the claim and of the runner's accounting are the sum of the file's tensors | written, compiled |
| Tests read the main file from `GUFO_MUSE_GLIMMER_GGUF_FILE`, the drafter from `GUFO_MUSE_GLIMMER_DFLASH` and the projector from `GUFO_MUSE_GLIMMER_MMPROJ` (`tests/support/muse_files_env.hpp`). The 0.3.0 directory variable keeps working. `gpu.q4_parity` and `gpu.dflash` take `--ref-dir`; `gpu.dflash` takes `--d2 gate|report` | compiled, measured |
| `gpu.q4_kernels`: every (type, shape) class of the given file in the sixteen-row, grouped and GEMV routes. Grouped bits, GEMV bits and GEMV K2 are now gates (they were information) | measured (above) |
| `tools/compare_reference.py --gates L-T2,L-T3` (plan 1.1); `tools/test_compare_reference.py` | cpu-tested (synthetic captures), used on the device dumps |
| Payloads `tools/dev/payloads/muse-q2-{kernels,parity,ladder,serve,url-smoke}.sh` with `_q2.inc`, `QUANT=q4|q6`; `tools/ladder_table.py` | measured (kit jobs above) |
| `tools/gguf_types.py` and `docs/artifacts/gguf-types-q{4,6}.md` | read from the headers |

### Package M1: build and tests

All on the compute host, in-tree build under `build.lock` (`tools/dev/build.sh`, `-j24`, MemoryMax 32G), CPU tests under
`ref.lock` through `runtime-test` with no device visible.

| Check | Result | Label |
| --- | --- | --- |
| In-tree build of every manifest target | exit 0 | compiled |
| SDK-route install (`tools/dev/sdk-install.sh`, empty store and HOME) | exit 0; installed muse_glimmer 0.3.0 | compiled |
| `gufo diagnose --section extensions` from that install | provider `muse_glimmer_gguf` of extension `muse_glimmer` listed, available; the diagnose output carries no model ids, so the ids (`muse-glimmer-30b-ud-q4-k-xl`, `-q6-k-xl`) were read from the installed `extension.json` provider entry | measured on the host CLI (no device) |
| All CPU tests, Q4 file variables set | 30 of 30 passed or skipped for lack of inputs (6 skipped: BF16 model, tokenizer, lens and chat-template inputs), none failed | cpu-tested |
| `gguf_files_real`, `gguf_kquant_cpu_real`, `dflash_files_real`, `dflash_plan_real` with the Q4 file | all pass: 731 tensors, claim 16.341 GB at 8192, 8 (type, shape) classes | cpu-tested (`docs/evidence/ctest-m1-real-q4.log`) |
| the same with the Q6 file | all pass: F32 313, Q8_0 314, Q6_K 104, 26,252,249,088 weight bytes, claim 26.728 GB, 6 classes | cpu-tested (`ctest-m1-real-q6.log`) |
| `muse_glimmer.gguf_session` (model id from the tensor types), `speculation` | pass | cpu-tested |
| `tools/dev/check.sh lint` | ok (448 files) | cpu |

`gpu.q4_kernels`, `gpu.q4_parity`, `gpu.dflash` and `gpu.q4_vision` compile with the new variables and options and
were not executed.

## Package M6 (bisect of the distance to llama.cpp, branch `q2/bisect`, 2026-12-13)

- **cpu-tested, measured on the CPU lane**: `tools/reference/exact_layers.cpp` (target `muse_glimmer_exact_layers`, test-only)
  runs the llama.cpp graph on the real Q4 file one layer at a time on `reference_gguf` / `reference_dequant.hpp`
  (`GgufFile::OpenMapped`, `DequantizeRows`, `LoadGgufLayer`, `RunGgufLayer`, `ReferenceEmbedRow`, `SetReferenceParallel`).
  Ctest `muse_glimmer.exact_layers_tiny`: every layer's residual on the tiny model against the fixture capture at 1e-5, three
  threads. Real run: 52 layers, prompts `system` and `factual` of q4v1, 216 s wall, 16 threads; output
  `q4layers/exact.safetensors` (`exact.DONE`). `llama_capture --all-layers --kv f16|f32 --flash auto|off` gave
  `q4layers/llama.safetensors` and `llama-kvf32.safetensors` (`llama.DONE`). `tools/bisect_layers.py` (self-test:
  `--selftest`) prints the curve and the verdict by the fixed rule. Result and curve: `QUALITY.md`, "Bisect".
- **compiled, not run**: probe `--replay-in` / `--replay-layers` and `GgufEngine::ReplayLayer` (one layer alone on given rows;
  additive, nothing else in the engine changed); payload `muse-q2-bisect.sh` (the device half, kit step `muse-q2-bisect`,
  max_s 900, need_GiB 22). `--taps all` of the probe already dumped all 52 layers at every position; it is now documented.
- Not run: the device half (device-to-exact, first layer over 1e-3, the replays); more than two prompts; any toolcall-shaped
  prompt (q4v1 holds none; see the plan's Deviations); Q5 and Q6.

## Package M4 (verify, plan muse-quant-2, 2026-12-13): written, compiled, cpu-tested

Branch `q2/verify` on 0.3.0. A drafted round pays for the rows it has, behind
options that are off, and the round is measured by stage. **No device run:**
nothing below has executed on the GPU. Details: [HARDWARE.md](HARDWARE.md)
"Drafted rounds: narrow widths and the round profile", [RUNNER.md](RUNNER.md)
"Speculative step".

| Item | State |
| --- | --- |
| `third_party/gufo-qwen-kernels/small_batch_rows_wave64.*`: widths 4 and 8 of `SmallBatchKQuantExactFp32GEMMKernel` at the donor's wave64 shapes (`small_batch_wave64.hip`; Q6_K width 4 from `verify_gemm_27b.hip`), `LaunchKQuantRowsWave64` for Q4_K, Q5_K, Q6_K, Q8_0; `-mwavefrontsize64` only | written, compiled |
| `gguf_ops::KQuantMatmul(..., rows, MatmulRoute, ...)`: one row to the GEMV (where allowed), 2-4 rows width 4, 5-8 width 8, else groups of 16 (`gguf_plan::LaunchWidth`) | written, compiled, cpu-tested (`gguf_kquant_cpu`: the rule) |
| `narrow_rows` in `GgufEngineOptions` and `HipDrafterOptions` (`gguf_plan::kNarrowRowsDefault`, **off**): verify append, verify head, `HeadArgmax`, drafter block pass and context rows; with it off every launch is 0.3.0's | written, compiled |
| CPU mirror of every narrow shape's loop nest (staging, compact permutation, tiles, token steps, distributed reduction) against the one-output batch mirror: 45 (type, shape, k) cases bit-identical, the sixteen-row shape included | cpu-tested |
| `gguf/round_profile.hpp` (`RoundProfile`): per drafted round verify forward (projections and attention by device events), verify head, drafter rows, block pass and head, context appends, host; passes by rows and launch width; synchronises only when profiling | written, compiled, cpu-tested (counts, on scripted engines) |
| Audit: one target pass per drafted round in the served loop (`SpecDecoder`) and in the test loop (`Speculator`); no second pass existed. `gguf_session` checks it per step | cpu-tested |
| `gguf/drafter_source.*`: the served drafter seam, moved out of `runner_seams.cpp`; short appends held until the next `Propose`, so the drafter never computes a rejected row | written, compiled, cpu-tested (`gguf_session`: same output, no rejected row, positions) |
| `--muse-draft-adaptive` (boolean, off; `extension.json`): next round drafts min(max, 2a + 3) | written, compiled, cpu-tested (`gguf_session`, `speculation`: same output, limit held) |
| `gpu.q4_kernels`: "narrow bits same" per class and width, output.weight also at the head shape (65,536 rows), timings at 1/4/8/16 rows and the expected pass time | written, compiled, not run |
| `gpu.q4_tiny`: G-inv and truncation with `narrow_rows` on (appends of 1, 2, 3, 4, 5, 8, 16, 24 against single-token appends of the 0.3.0 route), host checks | written, compiled, not run |
| `gpu.dflash`: `--narrow on/off/both` (gates default both), `--profile`, `--loop served`, `--adaptive` | written, compiled, not run |

### M4 build and tests

Compute host, 2026-12-13, build lock, MemoryMax=32G, -j24.

| Check | State |
| --- | --- |
| In-tree build (`tools/dev/build.sh`, every manifest target) | compiled, exit 0, no warning from the extension's files |
| SDK route (`tools/dev/sdk-install.sh`) | compiled, exit 0 (`Installed muse_glimmer 0.3.0`); the module defines `LaunchKQuantRowsWave64` and `gguf::DrafterSource` and leaves no extension symbol undefined |
| CPU tests (runtime-test, GPUs hidden, ref.lock, MemoryMax=16G, Q4 GGUF directory and tokenizer given) | cpu-tested: 27 of 30 passed, 3 skipped (`weight_map_real`, `mmproj_map`, `lens_file_real`: their directories were not given); `gguf_kquant_cpu`(+real), `gguf_session`, `speculation` included |
| lint (`tools/dev/check.sh lint`); clang-format 21 on every changed C++ file | clean |
| Narrow bits on the device, D1 with narrow on, round profile, speeds | not run |

## Device round (unit muse-q4, release 0.3.0, 2026-12-13): measured

gfx1151, Linux 7.4.0-rc6, Gufo 0.41.0. Every device step ran as a job of the
shared GPU kit; "kit" names its output directory under the kit's `out/`. A
job marked `overlap` had a CPU-only job of another unit running beside it, so
its speeds are not clean (parity is unaffected). Logs are in
`docs/evidence/device/q4-*` (host paths replaced). No GPU reset, ring timeout
or page fault appeared in any job's `kernel.txt`.

| Step | Result | Kit |
| --- | --- | --- |
| `gpu.q4_tiny` (K1, G-inv, truncate, DraftHost), `gpu.dflash_tiny` | measured. K1 FP32 cache 1.453e-6 (pass), binary16 cache 4.966e-4 (over 1e-4 as written, greedy equal); G-inv bit-identical (appends of 5, 16, one append, 1/16/5/2; both caches); truncate checked; `EmbedRows` 5.25e-8, `HeadArgmax` 24 of 24. dflash_tiny: device drafter against the CPU reference 2.3e-7 to 2.7e-7 (FP32 cache) and 1.2e-4 to 1.4e-4 (binary16), proposals equal; D1 on the tiny pair (3 prompts, maxima 1 to 3, 40 tokens) equal (the random tiny drafter is never accepted: 672 drafted, 0 accepted) | `muse-q4-tiny-20261213T074659Z` (sixteen-row decode route), `muse-q4-tiny-20261213T075332Z` (GEMV decode route) |
| Load smoke (probe) | measured: 731 tensors uploaded as stored, 15,865,108,480 bytes in 2.79 to 2.86 s; open 3.1 to 3.3 s; claim 16.341 GB at context 8192, free device memory down by 16.96 GB | every parity and speed job (`probe-smoke.log`) |
| `gpu.q4_kernels` (K2) | measured, pass: 8 classes (Q4_K 6656x19968, 6656x4096, 19968x6656, 256x6656, 4096x6656; Q5_K 6656x4096 and 64 head rows; 64 embedding rows) within 2.47e-7 to 2.95e-7 (gate 1e-5); embedding rows bit-equal; row independent; grouped launch and GEMV give the same bits for every class | `muse-q4-parity-20261213T074717Z` |
| `gpu.q4_parity` (Q-T4) and `compare_reference.py` (Q-T2, Q-T3, Q-T5, drift against v1) | measured. Q-T2 pass (415 of 415, worst 3.21e-2); Q-T3 fails as written (5 of 8, every difference at reference margin < 0.5); Q-T4 pass; Q-T5 fails as written (worst 0.247); drift against BF16 v1: top-1 0.882 overall and 0.978 at v1 margin >= 1.0, greedy 5 of 8 (llama.cpp: 0.870, 0.978, 5 of 8) | `muse-q4-parity-20261213T074717Z` (sixteen-row decode route) |
| Parity rerun with the GEMV decode route, and diagnostic `q8k` | measured: dump bit-identical to the first run (57 tensors); `q8k` (Q8_K rounding of every projection input): Q-T3 6 of 8, Q-T5 layer 1 3.6e-3 to 7.6e-3, layer 13 2.2e-2 to 2.3e-2, worst 0.282 | `muse-q4-parity-20261213T075342Z` (overlap) |
| Parity rerun with the grouped prefill launch, diagnostics `fa16` and `both` | measured: dump bit-identical to the first run; `fa16` (llama.cpp's binary16 flash-attention arithmetic) changes no figure by more than 1e-3; `both` Q-T3 6 of 8, Q-T5 worst 0.275, Q-T2 worst 6.0e-2 | `muse-q4-parity-20261213T080140Z` (overlap) |
| Three-way residuals at layers 13, 25, 37, 51 (`tools/compare_taps_three_way.py`, CPU, on the run-3 dump) | device-to-BF16 / llama.cpp-to-BF16 mean distance 0.074/0.077, 0.146/0.155, 0.250/0.258, 0.547/0.555; device closer on 8, 8, 7, 6 of 8 prompts (`docs/artifacts/q4-taps-three-way.json`) | from `muse-q4-parity-20261213T080140Z` |
| Speed, first run (`muse_glimmer_q4_probe`) | measured: decode 128 tokens 12.07 tokens/s (GEMV route) and 7.39 (sixteen-row route), same ids; prefill 512 tokens 98.2 tokens/s (before the grouped launch) | `muse-q4-speed-20261213T075729Z` (overlap) |
| Speed, clean rerun, with the drafter table | measured, no overlap: decode 128 tokens **12.28 tokens/s** (GEMV) and 7.41 (sixteen-row), same ids; prefill 512 tokens 107.6 tokens/s grouped, 98.5 with one launch per sixteen rows; load 3.06 to 3.13 s; drafter table as in the dflash row, now clean: prose 11.38 to 18.12, tool-calling 9.37 to **24.36** tokens/s (maxima 0 to 15) | `muse-q4-speed-20261213T084832Z` |
| `gpu.dflash` (D1, D2) | measured, pass: D1 8 of 8 prompts identical at maxima 4 and 15 (64 tokens); D2 6.97 accepted per round on the tool prompt at 15 (32 rounds, 458 drafted, 223 accepted); drafter claim 1.806 GB, uploaded in 0.48 s | `muse-q4-dflash-20261213T081056Z` (overlap) |
| `gpu.dflash --bench` (prose, tool; 256 tokens; maxima 0, 3, 4, 8, 15) | measured, every run's ids equal to the maximum-0 run. Prose: 10.70, 14.77, 11.01, 11.32, 13.03 tokens/s; 1.82 to 2.91 accepted per round (934 drafted, 189 accepted at 15, llama.cpp CPU: 944, 189). Tool: 8.84, 13.46, 14.59, 17.84, 22.75 tokens/s; 2.22 to 6.97 per round. Peak GTT 18.72 GB | `muse-q4-dflash-20261213T081056Z` (overlap) |
| `gufo serve llm` from an SDK-route install (`tools/serving_check.py` with the drafter off, at 4, at 15; `tools/bench_decode.py`; `gufo prompt`) | first job: every serving check passed (16 with the drafter off, 18 with it on, greedy texts equal across the three), `gufo prompt` answered; the bench stopped after its first server with "Address already in use" (fixed: a port per server) | `muse-q4-serve-20261213T081959Z` |
| The same, after the fix | measured, pass, rc 0, no overlap: serving checks as above, including reasoning effort low and high (both 200; "low" changes the text); ready in 4.0 s (6.0 s with the drafter). Served 256-token decode: prose 11.07 (off), 15.55 (3), 16.79 (4), 18.12 (8), 20.88 (15) tokens/s; tool-calling 10.12, 15.59, 16.08, 18.34, **24.60**; greedy text independent of the draft maximum. 1925-token prompt: 32.2 s to the first token. Peak GTT 18.90 GB | `muse-q4-serve-20261213T084026Z` |
| `gpu.q4_vision` and one served image request (V-Q) | measured: served answer begins with llama.cpp's 16 greedy tokens (text, 90 characters; 321 prompt tokens on both sides): main clause passes as text. Stage A, K-quant projector against the official BF16 tower through the same device code: 0.138 against the test's 0.1, fails. Stage B not run (the capture has no image ids). Tower 3.84 GB, uploaded in 6.4 s; peak GTT 23.46 GB | `muse-q4-vision-20261213T085448Z` |

Fixes and changes made in this round, each found by a device run:

1. **Decode route.** The first parity run decoded at 5.5 to 6.7 tokens/s:
   every one-token product ran on the padded sixteen-row kernel. K2 had shown
   that the vendored GEMV gives the same bits for every class, so one-row
   products now use it (`GgufEngineOptions::gemv_decode`, on): 12.07 tokens/s
   on the same probe (`muse-q4-speed-20261213T075729Z`, overlap), same greedy
   ids as the sixteen-row route over 128 tokens, parity dump bit-identical,
   G-inv bit-identical on the tiny model, D1 equal on the real model.
2. **Grouped prefill launch.** K2 had shown "grouped bits same", so full
   64-row prefill spans run as one four-group launch
   (`GgufEngineOptions::grouped`, on): parity dump bit-identical.
3. **Diagnostics** (`emulate_q8k_activations`, `emulate_llama_cpu_attention`,
   off; the provider never sets them) and `tools/compare_taps_three_way.py`,
   to tell a device error from llama.cpp's own CPU arithmetic for Q-T5.
4. **`tools/serving_check.py`** sends one request at reasoning effort "low"
   and one at "high" and records them; `--image-text-first` asks in the order
   of llama.cpp's image capture (the first order differed from it).
5. **`tools/bench_decode.py`** gives each server its own port (the bench of
   the first serve job stopped after one server: the closed connections held
   the port).
6. **`gpu.q4_vision`** reports stage B as not run when the capture holds no
   image case, instead of failing on the missing record.

Lane time of this unit's device jobs (admission to end): about 34 minutes over
eleven jobs, before the by-URL smoke of the filing.

## Release 0.3.0 integration (package Q8, 2026-12-13): what branch `q4-int` contains

Labels as above. Written before the device round above, which supersedes its
"not run" labels. The package sections below keep the labels they had when
written; this section supersedes them for the integrated tree.

| Item | State |
| --- | --- |
| Base | dev commit `b0d4db9`, whose tree equals the public `v0.2.0` tree (checked: both `cda24bd8`); `results/muse-lens-filing` says 0.2.0 is filed. 0.3.0 therefore carries no lens work of its own beyond what 0.2.0 holds |
| Branches merged | `q4/draft-hip` (itself `q4/engine` + `q4/draft-core` + `q4/runner`), `q4/ref`, `q4/cpuref`, `q4/vision`: all seven packages are in, none was left out |
| Branch name | the integrated branch is `q4-int`: git cannot hold a branch `q4` beside the package branches `q4/ref`, `q4/engine`, ... (Deviations in the plan) |
| Union of manifest and CMake | `extension.json` (version 0.3.0, three providers, the model with four components, 36 targets, 33 tests) and the delimited blocks of `extension.cmake`; `lock.py --check` passes |
| One CPU dequantizer | the three private copies (`reference_dequant.cpp`, `draft/dflash_dequant.cpp`, `vision/kquant_dequant.cpp`) are gone; their headers forward to the vendored Gufo `third_party/gufo-qwen-kernels/ggml_dequant.cpp` (compiled `-ffp-contract=off`). It is also a source of the provider now (the mmproj loader reads Q4_K and Q6_K with it) |
| Stand-ins dropped | `DraftHost` is declared once (`gguf/draft_host.hpp`); the engine/drafter `__has_include` stand-ins of `gguf/runner_seams.cpp` are removed; `CreateGgufRunner` passes the projector to `CreateGgufImageHook` (written, compiled; not run); the V-Q test's stage B calls `CreateGgufEngine` through the provider target (`MUSE_GLIMMER_Q4_VISION_STAGE_A_ONLY` for builds with an image switch OFF) |
| Remaining switch stand-ins | `image_hook_none.cpp` and `vision/gguf_hook_none.cpp` stay: they are the text-only builds of the two image switches, not link stand-ins |
| clang-format 21 | the merged tree is clean over every C++ file outside `third_party/` (the packages' new files were not all formatted before) |
| In-tree build, every manifest target | compiled (HIP gfx1151 included, six GPU tests among them), exit 0 under `build.lock`, 32 GiB cap, 24 jobs: `docs/evidence/build-q4-integrated.log` |
| `tools/dev/cpu-tests.sh`, one ctest run, no device visible, `GUFO_MUSE_GLIMMER_GGUF`, `_MODEL`, `_TOKENIZER` set | cpu-tested: 30 tests, 29 passed, 1 skipped (`lens_file_real`, its variable is unset: the lens file belongs to 0.2.0); the new and merged tests included: `gguf_files(_real)`, `gguf_kquant_cpu(_real)`, `gguf_reference_tiny`, `dflash_files(_real)`, `dflash_reference_tiny`, `dflash_plan(_real)`, `speculation`, `gguf_session`, `chat_template_gguf`, `mmproj_map_synthetic`, `mmproj_map` (`docs/evidence/ctest-q4-integrated.log`) |
| SDK-route install into an empty store and HOME, no GPU visible | compiled: `gufo extension install` of this tree, exit 0, "Installed muse_glimmer 0.3.0"; `gufo diagnose --section extensions --json` lists `muse_glimmer`, `muse_glimmer_jlens` and `muse_glimmer_gguf`, all available (`docs/evidence/sdk-install-q4-integrated.log`, `diagnose-q4-integrated.json`) |
| `tools/dev/check.sh lint` | clean (`docs/evidence/lint-q4-integrated.log`) |
| Kit payloads `muse-q4-{tiny,parity,speed,dflash,serve,vision}.sh` and `_q4.inc` (`bash -n` clean; copied into the kit's payloads directory) | written; not run; their commands are in `docs/RECIPES.md` section 8 |
| Documents | README, QUALITY (gates "written before results", "In short" empty, "not run" list), STATUS, RECIPES section 8, RELEASING (0.3.0 as one commit on `v0.2.0`), HEADERS, THIRD_PARTY_NOTICES, UPSTREAM |
| Scrub of the tree | no host, home, mount or personal name in the tree outside the dev history's commit author (the public history is one commit per release, so the dev history is not published) |
| Q5 and Q6 files (UD-Q5_K_XL, UD-Q6_K_XL) | the engine accepts their tensor types and `gguf_files_real` and `gguf_kquant_cpu_real` pass on them (cpu-tested, package Q2 evidence); no model id, lock entry or device run for them in 0.3.0 (UD-Q6_K_XL got its id in 0.3.1; UD-Q5_K_XL is not released) |
| Known open points for the hardware unit | (1) `EmbedRows` normed against raw: the drafter uses raw rows (`RawEmbedRows`); D2 decides, `MUSE_Q4_EMBED=normed` is the fallback. (2) Two speculation loops exist: the served path uses `gguf/spec_decoder`, the GPU tests use `draft/speculation` (both sample-then-match; D1 in `gpu.dflash` is through `speculation`, the serving check covers `spec_decoder`). (3) The GGUF chat template is an older revision (docs/RUNNER.md). (4) The optional kernel routes (grouped launch, GEMV decode) stay off until `gpu.q4_kernels` reports equal bits. (5) The first build error on a device is more likely in `hip_drafter.hip` and `draft_ops.hip` (never run) than in the engine |

## Quantized reference (package Q1, 2026-12-13)

| Item | State |
| --- | --- |
| llama.cpp b11719 (`5aeac37a3`) CPU build on the compute host: `llama-cli`, `llama-server`, `llama-tokenize`, `llama-mtmd-cli`, libraries | compiled (recipe in `docs/REFERENCE.md`) |
| `tools/reference/llama_capture.cpp`, `build_llama_capture.sh`, `make_q4v1.py` | compiled, cpu-tested (they produced the capture below) |
| Capture `q4v1`: 8 prompts, ids of `v1`, taps at layers 1, 13, 25, 37, 49, 51 (all 52 `l_out-<n>` are exposed), 32 greedy ids each | reference-captured, `DONE` present (`docs/artifacts/reference-q4v1.json`) |
| Q-T1: `llama-tokenize` on the bridge-rendered strings equals the v1 ids | cpu-tested: 8 of 8 equal |
| `tools/compare_reference.py --gates Q-T2,Q-T3,Q-T5 --drift-vs v1 --v1 <v1>` | cpu-tested: the q4v1 capture against itself passes Q-T2, Q-T3, Q-T5; `selftest_compare.py` gained a synthetic alias and drift control |
| Drift of the q4v1 reference against the BF16 `v1` (information) | top-1 agreement 0.870 over all positions, 0.978 where the v1 margin is >= 1.0; greedy ids identical on 5 of 8 prompts (first differences: factual 3, french 26, multiturn 4) |
| `tools/reference/prompts_draft.json` (prose, tool calling; 256 new tokens), `llama_extras.py`, payload `tools/dev/payloads/muse-q4-ref.sh` | written; frozen before any drafter output |
| Drafted llama.cpp CPU run (`--spec-type draft-dflash`, draft max 15, greedy, 256 new tokens; `docs/artifacts/draft_llama-q4.json`) | reference-captured, information only (box under heavy load, speeds not clean): prose 944 drafted / 189 accepted (0.20; about 3.0 accepted per round of 15); tool call 540 / 205 (0.38; about 5.7 per round; ended at EOS after 242 tokens). The drafted ids differ from llama.cpp's own undrafted ids (prose from token 224, tool call from token 6): llama.cpp's CPU batch arithmetic depends on the batch width, so D1 must be judged against the device's own undrafted run, not against these |
| Image run, mmproj-kquant, synthetic 448 image, 16 greedy ids (`docs/artifacts/image_llama-q4.json`; 321 prompt tokens) | reference-captured through `llama-server` (ids from logprobs): 328, 19669, 200023, 51212, 544, 3371, 310, 1085, 17705, 1574, 954, 3371, 5689, 262, 77414, 86958; text " to=self<|message|>Describe this image in one sentence.\n\nThe image shows a colorful checker". No margins were captured, so V-Q's "first difference at margin < 0.5" clause cannot be applied from this file |

Run command (from the machine you edit on), after staging the tree as `<work>/muse-q4-ref` and the payload in the kit:
`runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc <kit>/gpu_job.sh muse-q4-ref <kit>/payloads/muse-q4-ref.sh 3600 8`
(`MUSE_Q4_FORCE=1` redoes a finished capture.)

## Device round (unit U1, 2026-12-13): measured

gfx1151, Linux 7.4.0-rc6, Gufo 0.41.0 (API 0.3.76). Every device step ran as a
job of the shared GPU kit; "kit" names its output directory. A job marked
`overlap` had a CPU-only job of another unit running beside it, so its speeds
are not clean.

| Step | Result | Kit |
| --- | --- | --- |
| Real-weights reference capture `v1` (transformers 5.17.0, BF16, CPU) | reference-captured: 8 chat cases, 2 lens cases, the image case; 1537 s (`docs/artifacts/reference-v1.json`) | `muse-ref-v1-20261213T023113Z` |
| `muse_glimmer.gpu.tiny` G1 to G7 | measured, pass | `muse-gpu-tiny-20261213T022950Z`; again in `muse-gpu-u1-20261213T034220Z/tiny` |
| `muse_glimmer.gpu.parity` (T4) and `compare_reference.py` (T1, T2, T3, T5) | measured: T1, T2, T3, T4 pass; T5 fails as written (0.107 against 5e-2) (`docs/artifacts/parity-report.json`) | `muse-gpu-u1-20261213T034220Z/parity` (overlap) |
| All-layer bisect of the lens cases (`tools/bisect_taps.py`) | measured: no layer over 5e-2, no step (`docs/artifacts/bisect-taps.json`) | `muse-gpu-u2-20261213T035702Z/bisect` |
| FP32 run of the same inputs (CPU, `capture_fp32_taps.py`), T5-fp32 | reference-captured, 199 s; T5-fp32 passes, worst ratio 1.76 against 2 (`docs/artifacts/t5-fp32.json`) | run under the reference lock, outside the kit |
| `gpu.vision_tiny`, `gpu.vision` (V1, V2), `gpu.vision_v3` | measured: vision_tiny 6 of 6, V1 exact, V2 0.0557 (fails as written), V3 16 of 16 ids | `muse-gpu-u2-20261213T035702Z/vision`; `muse-gpu-u3-20261213T042249Z`/vision (V2 again, features dumped; V2-fp32 passes, ratio 1.25) |
| `gufo serve llm` with `tools/serving_check.py` | measured: pass (all 13 checks, image request included); `gufo prompt` with Gufo's defaults also passes | `muse-gpu-u1-20261213T034220Z/serve` (refused: RAM cache), `muse-gpu-u2-20261213T035702Z/serve` (500: reconcile), `muse-gpu-u3-20261213T042249Z`/serve and /prompt (pass) |

Fixes made in this round, each found by a device run:

1. The bisect payload pointed at the probe's old path (rc 127 in u1).
2. `gufo serve llm` refused the load: Gufo 0.41.0's RAM prompt cache gets a
   zero grant from a runner with no restorable state and refuses the load.
   `--cache-ram-bytes off` is now part of the documented command
   (docs/RUNNER.md) and of `tools/serving_check.py`.
3. Every chat request failed with 500 "Muse-Glimmer keeps no restorable cache
   state": Gufo calls `ReconcileComponentState` after every cold start with
   position 0, and the runner threw unconditionally. It now accepts position
   0 and refuses any other (`src/muse_glimmer/runner.cpp`).
4. `gufo prompt` and `gufo chat` cannot turn the RAM cache off, so with a zero
   snapshot claim they could not load the model at all. The runner now claims
   a fixed 16 MiB RAM cache that nothing fills (Gufo commits about 11 MB of
   host pages for it); `gufo prompt` with Gufo's defaults then loads and
   answers (measured).

The code the u3 job measured (vision, serve, prompt) is the released code of
0.1.0: the commits after it changed only documents, evidence files and comments
in the development tools. Release 0.2.0 adds the lens and leaves the text path
as it was (the shared engine gains a read-out that only the lens calls).

No GPU reset, ring timeout or page fault appeared in any job's `kernel.txt`.

## Integration (package P8): what `main` contains

All five work packages were merged into `main`; the floor (P1 + P3 + P4 + P5 +
the tokenizer of P2) and the vision package (P6) are both in. Nothing was left
out.

| Package | Content | In `main` | Acceptance on the CPU side |
| --- | --- | --- | --- |
| P1 scaffold | manifest, config and weight-map contract, engine interface | yes | met |
| P2 reference and tokenizer | tokenizer bridge, chat template, goldens, capture and compare scripts | yes | met except the real-weights capture (see below) |
| P3 CPU reference | FP32 graph, tiny fixture, `muse_glimmer.reference_tiny` | yes (test-only) | met |
| P4 HIP engine | upload plan, native ops, `HipEngine`, probe, GPU tests | yes | met (compiled; CPU parts tested) |
| P5 runner | provider, runner, session, generation, serving check | yes | met |
| P6 vision | image preparation, device tower, session hook, switch | yes, **image input ON by default** | met (CPU); device not run |
| P7 lens | Jacobian lens | release 0.2.0 (merged after 0.1.0) | see "Package P7" below |

Integration changes: P5's tokenizer stand-in (`tokenizer_unavailable.cpp`) is
removed and the provider links P2's `tokenizer.cpp` and the Rust static
library; P2's `tokenizer.hpp` replaced P5's copy (same shape); the V3 vision
test links the provider's engine (`MUSE_GLIMMER_GPU_VISION_ENGINE` is ON by
default); `extension.json` and `extension.cmake` are the union of the package
blocks (one `--muse-ctx` option); all C++ was formatted with `.clang-format`;
`tools/dev/{build,cpu-tests,sdk-install}.sh` and the device payloads
(`tools/dev/payloads/`) were added; `tools/serving_check.py` gained an optional
image request.

**Vision default.** The documented switch is the CMake option
`MUSE_GLIMMER_IMAGE_INPUT` (docs/RECIPES.md, "Text-only build"). It stays ON:
the tower is uploaded lazily on the first image request, so text-only use
holds no vision memory, and the CPU parts of P6 are exact. Device round
decision: image input stays on. V1 and V3 pass; V2 fails as written (0.0557)
and passes restated against FP32 (ratio 1.25), and the serve check's image
request answered (docs/QUALITY.md). The release is filed with
`image_input: true`.

### Integrated build and tests (compute host, commit of this tree)

| Check | State |
| --- | --- |
| In-tree build of all 14 manifest targets (provider, probe, four GPU test binaries, CPU tests) with the checked profile, 24 jobs, 32 GiB cap | compiled; no warning in this extension's files (`docs/evidence/build-main.log`) |
| `ctest -L cpu -R '^muse_glimmer\.'`, one run under `ref.lock` in `runtime-test`, devices hidden: 11 of 11 passed with the model directory given (`weight_map_real` then checks the real shard headers); 10 passed and `weight_map_real` skipped without it | cpu-tested (`docs/evidence/ctest-main.log`, `ctest-main-no-model.log`) |
| SDK-route `gufo extension install` into an empty store and empty HOME, no GPU visible | compiled: `Installed muse_glimmer 0.1.0`; `gufo diagnose --section extensions` lists provider `muse_glimmer` as available (`docs/evidence/sdk-install-main.log`, `diagnose-main.json`) |
| `tools/dev/check.sh lint`; `clang-format --dry-run --Werror` over every C++ source | written; both clean (`docs/evidence/lint-main.log`) |
| Real-weights reference capture (`v1`) | not run at the time of writing; run in the device round (above) |
| Every device step (gpu.tiny, gpu.parity, gpu.vision*, serve, speed, memory) | not run at the time of writing; see the device round (above) |

### Scrub check

No host names, home paths, notes or journal paths, or personal names appear in
the tree (checked with a pattern search over every tracked file before the
push; the author name in `LICENSE` is the maintainer's public GitHub login).
Paths of the compute host in this repository are placeholders (`W`, `HOST`,
`K`); evidence logs carry `<work>`, `<nix-store>`, `<user>` and `<host>`.
**History:** commits are authored by the maintainer's GitHub login and no
commit message or file names a host. Earlier revisions of some files named the
compute host in comments before they were scrubbed, so the history is not
guaranteed clean: **publish from a fresh single-commit history at filing**
(docs/RELEASING.md, check 4).

## Package P1 (scaffold)

| Item | State |
| --- | --- |
| `extension.json`, `models.lock.json` (`tools/models/lock.py --check` passes) | written |
| `src/muse_glimmer/config.*` (every field of config.json and generation_config.json; unknown keys refused) | written, compiled, cpu-tested (`muse_glimmer.config`: official config accepted, 39 config and 5 generation mutations refused) |
| `src/muse_glimmer/safetensors.*`, `model_files.*` (1,436-tensor inventory: 627 text, 806 vision tower, 3 adapter/projection; BF16; shapes; shard and absolute offset; header-only reads) | written, compiled, cpu-tested (`muse_glimmer.weight_map`: committed index and the real shard headers map completely, mutations refused, sparse-file directory discovery) |
| `muse_glimmer.weight_map_real` (real model directory, `GUFO_MUSE_GLIMMER_MODEL`) | written; exits 77 (skipped) when unset |
| `src/muse_glimmer/engine.hpp` (HIP-free engine interface, tap contract) | written, compiled (header only, no implementation yet) |
| `extension.cmake` (ROCm configure checks, targets for P1; delimited blocks for P2-P7) | written, compiled |
| `src/muse_glimmer/provider.cpp` | scaffold: declares the provider; the text provider is added by P5 |
| `tools/dev/check.sh lint | configure | syntax` | written |

## Package P2 (reference tooling and tokenizer)

| Item | State |
| --- | --- |
| `src/muse_glimmer/tokenizer-rs/` (Rust C ABI over HF tokenizers 0.23.1 and MiniJinja 2.12.0, locked crates, `cargo --frozen`, file-only configure check), `tokenizer.{hpp,cpp}`, `tokenizer_bridge.h` | written, compiled, cpu-tested |
| `muse_glimmer.tokenizer`: 40 encode/decode cases (plain, multilingual, emoji, whitespace, special-token spellings) plus ids, decode and raw-byte pieces equal transformers | written, compiled, cpu-tested (passed on the compute host, GPU hidden, `GUFO_MUSE_GLIMMER_TOKENIZER` pointing at the small tokenizer files) |
| `muse_glimmer.chat_template`: 22 conversations (the 8 frozen prompts and 14 extra, with image parts, tools, tool calls, reasoning strength, response format) render byte-identically to transformers, ids equal; request-to-template mapping and refusals | written, compiled, cpu-tested (same run) |
| `tools/reference/prompts.json`, `capture_tokenizer.py`, `synthetic_image.py`, goldens | written, run (transformers 5.17.0) |
| `tools/reference/capture_reference.py` | written; dry run on a random 8-layer model it builds itself (text, image and lens parts, 1.8 GiB RSS) passed; real run see below |
| `tools/compare_reference.py`, `tools/reference/selftest_compare.py` | written, cpu-tested on the dry-run capture: self comparison passes T1, T3, T5, V1-V3, L1; one negative control per gate fails as required (T2 controls are skipped on the random model, whose margins are all below 1.0: T2 is "not run" there) |
| `tools/dev/payloads/muse-ref-v1.sh` | written, staged in the kit |

Real capture (v1): **not run when this was written**. The weights were
complete on the Library at 02:02 on 2026-12-13, the payload was staged in the
kit and launched as a CPU-lane job (`need_GiB` 76, `max_s` 4500, retried on exit
75/76), but the CPU lane was held by other 44-64 GiB reference jobs and the job
was still waiting for it (the lane budget is 104 GiB shared with the device
lane). The launcher keeps retrying in the background; the payload is idempotent
(a present `v1/DONE` is kept unless `MUSE_REF_FORCE=1`). Hardware unit U1 step 1
runs it if it has not finished:

    runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
      <kit>/gpu_job.sh muse-ref-v1 <kit>/payloads/muse-ref-v1.sh 4500 76

When `<parity>/muse-glimmer-gufo-extension.ref/v1/DONE` exists, copy the
scrubbed record into the repository:

    python3 -I tools/reference/publish_capture_json.py <ref>/v1/capture.json docs/artifacts/reference-v1.json

MiniJinja renders the model's unmodified `chat_template.jinja` after one
syntax shim in the bridge: MiniJinja 2.12 does not parse an inline
`a if c else b` as a keyword-argument value, which the template uses once
(`namespace(name=tcid if tcid else '')`). `parenthesise_namespace_kwargs`
wraps such values inside `namespace(...)` calls in parentheses before
compiling; the meaning is unchanged and the tool-message golden exercises it.
No C++ renderer was needed.

Facts the later packages need (all verified on the dry run and the goldens):
- `hidden_states[52]` is the output of the final norm, not the raw residual of
  layer 51; the capture takes layer 51 with a forward hook (see
  `docs/REFERENCE.md`).
- The processor expands one `<|patch|>` into `<|image_start|>` + 256 x
  `<|patch|>` + `<|image_end|>` for the 448 x 448 image (grid 1 x 32 x 32,
  `pixel_values` [1024, 1176]).
- The template needs `current_date` (HF supplies today's date); the bridge
  passes the local date unless the caller gives one.

## Package P4 (HIP text engine)

No HIP code has run. "compiled" means built for gfx1151 in the in-tree
(checked-profile) build, and the module also built through the SDK route
(`gufo extension install`, empty store and HOME). "cpu-tested" means it ran on
the compute host's CPU with no device visible.

| Item | State |
| --- | --- |
| `hip/upload_plan.*`: 627 text tensors (embedding, 52 x 12, final norm, head) with shard, offset, bytes and shape, all checked; the device memory plan | written, compiled, cpu-tested (`muse_glimmer.engine_plan`: real headers on sparse shards give 627 items and 55,709,561,856 bytes, equal to an independent sum over the headers and to discovery; order, extents, single-file and tied-head plans, refused shapes/dtypes/kinds) |
| Memory claim (computed): 56.695 GB at context 8192 (52.80 GiB), 58.145 GB at 32768; printed before any allocation | written, cpu-tested (arithmetic) |
| `hip/kv_layout.hpp`: sliding visibility `k <= q && k > q - W`, per-query and per-chunk key ranges, chunk split, cache offsets, append checks | written, compiled, cpu-tested (all `q < 2600` against an independent signed rule, windows 0-2048; chunk spans hold no dead key) |
| `hip/numerics.hpp`: BF16 rounding, softcap (4 roundings, true division by 20), SiLU, sigmoid, RoPE frequencies and BF16 cos/sin, attention scale, argmax/top-k lowest id on ties | written, compiled, cpu-tested (`muse_glimmer.engine_numerics`: softcap, silu and sigmoid equal CPU torch for all 65,282 non-NaN BF16 inputs; RoPE inv_freq and cos/sin equal at 18 positions for dims 128 and 8; 9,225 FP32 to BF16 casts equal; torch `rsqrt` and `pow(-0.5)` equal `1/sqrt` on 4,096 samples) |
| BF16 softcap against the tiny bf16 capture (all 9,216 logits are softcap outputs) | cpu-tested against P3's fixture @403a1ce (a scratch copy; not in this branch). It runs inside `muse_glimmer.engine_numerics` once `tests/fixtures/tiny/` is merged; until then the test prints "absent" |
| `hip/native_ops.*`: device buffer, norms (centered `1 + w` / plain `w` / weightless + scale), embedding gather, RoPE from tables, K/V append, sigmoid gate, SwiGLU, softcap, FP32 softmax; hipBLASLt Linear and eager attention (QK, scale and sliding mask by absolute position, FP32 softmax, PV; one-query repeated-value PV); bounded plan caches; scratch reserved at load | written, compiled |
| `hip/device_model.*`: allocate all 627 tensors, then upload through `WeightUpload` (bounded `pread`, no mapping), drain on failure | written, compiled |
| `hip/engine_hip.*` (`HipEngine : Engine`): chunked prefill, single-row decode, K/V cache with truncate, sliding/full key ranges, gate before `o_proj`, centered norms (1e-5 pre, 1e-8 post), final norm, head, softcap, 52-bit tap mask with FP32 rows, embedding overrides, `HeadReadout`, context 1..32768 (default 8192) | written, compiled |
| `hip/hip_engine.hpp` `CreateHipEngine(files, context, error)` (P5's factory seam; the P4 block defines `MUSE_GLIMMER_HAVE_HIP_ENGINE`) | written, compiled |
| `muse_glimmer_probe` (ids in; taps, logits, top-1 and greedy ids out in the capture layout; prints load time, device memory, prefill and decode timing) | written, compiled |
| `muse_glimmer.gpu.tiny` (G1 2x gate on taps and logits, G2 incremental, G3 truncate bitwise, G4 determinism, G5 readout, G6 override locality, G7 device tables) | written, compiled; exits 77 without the tiny fixture |
| `muse_glimmer.gpu.parity` (real weights and the v1 capture; writes the dump for `compare_reference.py` T1/T2/T3/T5; checks T4) | written, compiled; exits 77 without `GUFO_MUSE_GLIMMER_MODEL` and `GUFO_MUSE_GLIMMER_REFERENCE` |
| `tools/reference/capture_engine_tables.py` -> `tests/fixtures/engine_tables.safetensors` | written, run (CPU torch 2.14.1, transformers 5.17.0; provenance in `tests/fixtures/PROVENANCE.md`) |
| `docs/HARDWARE.md` (ordered device steps, memory table, failure meanings, tap bisect), `docs/HEADERS.md` | written |
| Device timing, memory actually used, parity T1-T5 | not run (no HIP executed in P4) |

`tools/dev/check.sh lint`: ok (53 files). The experimental `WeightUpload`
header is allow-listed for `hip/device_model.hip` only.

## Package Q2 (GGUF K-quant engine, release 0.3.0)

Branch `q4/engine`. No HIP code of this engine has run. "compiled" means
built for gfx1151 in the in-tree build (every manifest target, 24 jobs,
32 GiB cap) and, for the provider module, through the SDK route
(`gufo extension install` into an empty store and HOME, no GPU visible).
"cpu-tested" means it ran on the compute host's CPU with no device visible.
Details: [MODEL-CONTRACTS.md](MODEL-CONTRACTS.md) "GGUF graph",
[HARDWARE.md](HARDWARE.md) "Q4", `third_party/gufo-qwen-kernels/README.md`.

| Item | State |
| --- | --- |
| `gguf/gguf_config.*`, `gguf/gguf_files.*`: every `muse-glimmer.*` key checked or refused, all 731 tensors by name, shape, type and size; accepted types F32, Q8_0, Q4_K, Q5_K, Q6_K; sliding pattern scalar or array | written, compiled, cpu-tested (`muse_glimmer.gguf_files`: tiny GGUF images built in the test, 18 refused mutations and a truncated file; `gguf_files_real`: the UD-Q4_K_XL file opens with 731 tensors, F32 313, Q4_K 410, Q5_K 8, 15,865,108,480 weight bytes, the official configuration) |
| `gguf/gguf_plan.*`: 64-row chunks in 16-row groups, sliding first key, FP32 RoPE tables, memory claim | written, compiled, cpu-tested (`muse_glimmer.gguf_files`: chunks, `FirstKey` against llama.cpp's STANDARD mask (window 8, positions 0-39; window 2048 end points), RoPE recurrence, memory numbers) |
| Memory claim (computed): Q4 file 16.341 GB at 8192, 17.662 GB at 32768; Q5 file 22.252 GB, Q6 file 26.728 GB at 8192; logged before any allocation | written, cpu-tested (arithmetic) |
| `third_party/gufo-qwen-kernels/` (Gufo v0.41.0 `06aea4c`, MIT): block decode, sixteen-row exact K-quant GEMM (wave64, the donor's options), quant and dense GEMV; test-only `ggml_dequant` | written, compiled, cpu-tested (`muse_glimmer.gguf_kquant_cpu`: the vendored decode equals the llama.cpp transcription and the vendored CPU dequantizer bit for bit on random, all-0xFF and all-zero blocks of Q4_K, Q5_K, Q6_K and Q8_0; CPU mirrors of the kernel's accumulation within 2e-6 of a double product; `gguf_kquant_cpu_real`: the 8 (type, shape) classes of the UD-Q4_K_XL file at the first, middle and last rows, and 64 rows of `token_embd` and `output`, decode bit-exact, mirrors within 2.1e-8 of the double product) |
| `gguf/hip/gguf_ops.*`: embedding decode and norm, RMS and per-head norms, RoPE (NORM), K/V write (binary16 or FP32), attention (per row and head, FP32 online softmax, 64-key tiles), gate, SwiGLU, soft-cap, softmax, argmax, `KQuantMatmul` | written, compiled |
| `gguf/hip/gguf_device_model.*`: 731 tensors allocated first, the claim printed, then uploaded as stored through `WeightUpload` (descriptor only, no mapping); drain on failure | written, compiled |
| `gguf/hip/gguf_engine_hip.*` (`GgufEngine : Engine, DraftHost`, `CreateGgufEngine`): llama.cpp b11719 graph, FP32 residual, binary16 K/V with truncate, 52-bit taps, overrides, `HeadReadout`, `AllLogits` for appends up to 64 rows, `EmbedRows` (normed), `RawEmbedRows` (drafter input), `HeadArgmax` (no norm, scale or cap), context 1..32768 (default 8192) | written, compiled |
| G-inv (one instantiation, 16-row groups, per-row attention and norms) | written, compiled; checked on the device by `gpu.q4_tiny` and `gpu.q4_kernels` (not run) |
| `muse_glimmer_q4_probe` | written, compiled |
| `muse_glimmer.gpu.q4_tiny` (K1 1e-4 with greedy equal, G-inv 1/5/16/24/mixed, truncate, DraftHost checks) | written, compiled; exits 77 without Q3's tiny GGUF fixture |
| `muse_glimmer.gpu.q4_kernels` (K2 1e-5 per class, row independence; grouped and GEMV bits reported) | written, compiled; exits 77 without `GUFO_MUSE_GLIMMER_GGUF` |
| `muse_glimmer.gpu.q4_parity` (dump for `compare_reference.py`, Q-T4 checked in the test) | written, compiled; exits 77 without the GGUF and the q4v1 capture |
| UD-Q5_K_XL and UD-Q6_K_XL: only accepted types (Q5: F32 313, Q8_0 164, Q5_K 104, Q6_K 150, 21,776,505,088 weight bytes; Q6: F32 313, Q8_0 314, Q6_K 104, 26,252,249,088 bytes) | cpu-tested: `gguf_files_real` and `gguf_kquant_cpu_real` pass on each file (9 and 6 (type, shape) classes, decode bit-exact; `docs/evidence/ctest-q4-engine-real-{q4,q5,q6}.log`); the engine itself is not run on them |
| In-tree build of every manifest target | compiled, no warning from the new files (`docs/evidence/build-q4-engine.log`; the last build is incremental after clang-format, `build-q4-engine-full.log` the full one before it) |
| `tools/dev/cpu-tests.sh` (`ctest -L cpu -R '^muse_glimmer\.'`, no device visible, `GUFO_MUSE_GLIMMER_GGUF` = the Q4 directory): 19 of 19 passed (the 15 of 0.2.0 plus `gguf_files`, `gguf_files_real`, `gguf_kquant_cpu`, `gguf_kquant_cpu_real`) | cpu-tested (`docs/evidence/ctest-q4-engine.log`) |
| SDK-route install (provider module with the GGUF engine and the vendored kernels) | compiled (`docs/evidence/sdk-install-q4-engine.log`) |
| `tools/dev/check.sh lint`, clang-format 21 over every C++ file outside `third_party/` | clean (`docs/evidence/lint-q4-engine.log`, `format-q4-engine.log`) |
| Device timing, memory actually used, K1, K2, G-inv, Q-T1 to Q-T5 | not run |

## Package Q7 (DFlash drafter on the device, release 0.3.0)

Branch `q4/draft-hip` = `q4/engine` + `q4/draft-core` + `q4/runner` (Q5 had
landed, so its factory seam is wired here) + this package. **No HIP code of
the drafter has run.** Labels as in "Package Q2" above. Details:
[HARDWARE.md](HARDWARE.md) "Q4 drafter", [MODEL-CONTRACTS.md](MODEL-CONTRACTS.md)
"DFlash drafter".

| Item | State |
| --- | --- |
| `draft/hip/drafter_plan.*`: memory claim (weights as stored, binary16 K/V 20,480 B per position for context + 16 rows, RoPE tables, one 64-row chunk and one 16-row block of activations); 1,806,392,320 B (1.806 GB) at 8192, 2.322 GB at 32768 | written, compiled, cpu-tested (`muse_glimmer.dflash_plan`; `dflash_plan_real` reads the released file's 1,618,131,968 tensor bytes) |
| `draft/hip/hip_drafter.*` (`HipDrafter : Drafter`, `CreateHipDrafter`): 58 tensors allocated first, claim printed, uploaded as stored (`WeightUpload::CopyMapped`); `AppendContext` (fc, enc.output_norm, per-layer K with k norm and NEOX RoPE at the target position, V) with `Truncate`; `Propose` ([anchor, mask x n], 5 layers non-causal over the windowed context, output_norm, `DraftHost::HeadArgmax`); binary16 K/V (FP32 option); input rows raw `token_embd` (`GgufEngine::RawEmbedRows`) by default, the normed rows as an option | written, compiled |
| `draft/hip/draft_ops.*`: NEOX RoPE, non-causal block attention (per row and head, 64-key tiles, FP32 online softmax) | written, compiled |
| Every drafter projection through the vendored sixteen-row kernel (`gguf_ops::KQuantMatmul`, one launch per 16-row group); no hipBLASLt | written, compiled; row independence checked on the device by `gpu.dflash_tiny` (not run) |
| `gguf/runner_seams.cpp` (Q5's seam): `OpenGgufFiles` + `CreateGgufEngine`, `DflashFiles::Open` + `CreateHipDrafter`, tap layers checked against the file, 20 KiB per position reported | written, compiled (both `__has_include` blocks are live in this tree) |
| `DflashFiles::mapped_regions()` (Q4's binder, one accessor) | written, compiled |
| `muse_glimmer.gpu.dflash_tiny` (device vs CPU reference and capture, FP32 and binary16 K/V; bitwise state, chunking, truncation; misuse; D1 on the tiny pair at maxima 1-3 and FP32 device vs CPU reference counters) | written, compiled; part 2 exits 77 without Q3's `tests/fixtures/tiny/tiny_q4.gguf` |
| `muse_glimmer.gpu.dflash` (D1: 8 frozen prompts x 64 tokens at maxima 4 and 15; D2: tool prompt at 15, >= 4 accepted per round; `--bench` maxima 0, 3, 4, 8, 15 on prose and tool; `--embed normed`, `--kv f32`) | written, compiled; exits 77 without `GUFO_MUSE_GLIMMER_GGUF`, `_Q4_REFERENCE` (with `draft_llama.json`) and `_TOKENIZER` |
| In-tree build of every manifest target; CPU tests of Q2, Q4 and Q5 on this branch; SDK route | see "Q7 build and tests" below |
| D1, D2, drafted speed, acceptance, device memory of the drafter | not run |

### Q7 build and tests

Compute host, 2026-12-13, build lock, MemoryMax=32G, -j24; logs in
`docs/evidence/*-q4-draft-hip.*`.

| Check | State |
| --- | --- |
| In-tree build (`tools/dev/build.sh`, every manifest target: 33, incl. `gufo_muse_glimmer_hip`, `muse_glimmer_gpu_dflash_tiny_test`, `muse_glimmer_gpu_dflash_test`, `muse_glimmer_dflash_plan_test`) | compiled, exit 0, no warning from the extension's files |
| SDK route (`tools/dev/sdk-install.sh`, empty store and HOME, no GPU): the provider module with `draft/hip/*` | compiled, exit 0 (`Installed muse_glimmer 0.3.0`); the module defines `CreateHipDrafter` and `DflashFiles::Open` and leaves no extension symbol undefined; `gufo diagnose` lists `muse_glimmer`, `muse_glimmer_jlens`, `muse_glimmer_gguf` available. `gufo extension install` builds no test targets, so the GPU tests are compiled in-tree only |
| CPU tests (runtime-test, GPUs hidden, ref.lock, MemoryMax=16G, Q4 GGUF directory given) | cpu-tested: 25 of 27 passed, 2 skipped (`weight_map_real`, `lens_file_real`: their directories were not given); Q2's `gguf_files`(+real), `gguf_kquant_cpu`(+real), Q4's `dflash_files`(+real), `dflash_reference_tiny`, `speculation`, Q5's `gguf_session`, `chat_template_gguf`, and this package's `dflash_plan`(+real) all pass |
| lint (`tools/dev/check.sh lint`), clang-format 21 on this package's new files | clean |

## Package M3 (fast prefill, muse-quant-2)

Branch `q2/prefill` from `main` (0.3.0). **No HIP code of this package has
run.** Labels as in "Package Q2" above. Details:
[MODEL-CONTRACTS.md](MODEL-CONTRACTS.md) "Fast prefill".

| Item | State |
| --- | --- |
| `GgufEngineOptions::prefill` (`kExact` default, `kFast`), `fast_min_rows` 96, `fast_chunk_rows` 1,024 (multiple of 64 up to 4,096), `fast_float_output` (on), `profile` (off); `GgufLoadReport::fast_output`, `fast_allocated_bytes` | written, compiled |
| Exact route unchanged: with `kExact` the split is `SplitAppend`, no fast scratch, claim line and launches as in 0.3.0 (the projection dispatch's first test is `fast_chunk`, false outside a fast chunk); `gguf_kquant_cpu` and its mirrors untouched | written, compiled, cpu-tested (`gguf_kquant_cpu`(+real) pass; `prefill_fast_cpu`: the claim line is unchanged when the fast part is 0, `ChunkActivationBytes(64)` equals the exact claim's activations) |
| `gguf/gguf_plan.*`: `SplitFastAppend` (fast chunks while >= 96 rows remain, the rest in exact 64-row chunks), `PlanFastPrefill`, `MemoryPlan::fast_prefill` (in the total, printed only when nonzero) | written, compiled, cpu-tested (`prefill_fast_cpu`: 95, 96, 512, 1,024, 1,030, 1,100, 1,120, 1,925, 2,048 rows, chunk 2,048, minimum 16, context overflow, invalid arguments) |
| Fast claim at the official dimensions: 0.736 GB at chunk 1,024 (weight scratch 0.266, input 0.041, output 0.041, chunk activations 0.305, hipBLASLt workspace 0.084), 1.143 GB at chunk 2,048; engine claim with the Q4 file 17.077 GB at 8,192 | cpu-tested (arithmetic) |
| `gguf/hip/prefill_fast_decode.hpp`: per-element BF16 of the dequantized weights (vendored decode, then `RoundBf16`), activation BF16 | written, compiled, cpu-tested (`prefill_fast_cpu`: hand-built Q8_0, Q4_K, Q5_K, Q6_K blocks (random, all-ones, all-zero; widths 256 and 6,656), F32 with signed zeros, infinities, NaN, FP32 max and exact ties, every (type, shape) class of the tiny file at first, middle and last rows: bit-equal to `RoundBf16` of the CPU dequantizer; `prefill_fast_cpu_real`: the same on the 8, 9 and 6 classes of the UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL files) |
| `gguf/hip/prefill_fast.{hpp,hip}`: `DequantToBf16` (one launch per matrix), `ActivationsToBf16`, `FastPrefill` (scratch allocated only with the route on; FP32 output probed per projection shape at open, BF16 output widened otherwise; rows padded to 64) | written, compiled |
| `hip/native_ops.*`: `Blas::LinearFloatOutput`, `Blas::FloatOutputAvailable` (hipBLASLt BF16 in, FP32 out); plan cache keyed by output type; the BF16-output path unchanged | written, compiled |
| `gguf/hip/gguf_engine_hip.*`: fast test first in `Project` (plan 1.2 order); chunk buffers sized for the fast chunk when on; stage timers around every stage of `Layer`, embedding, taps, kept rows and the head; `Profile()`, `ResetProfile()` | written, compiled |
| `gguf/gguf_profile.hpp`: stage timers (exclusive time per stage, scope counts; the stream is waited for at each boundary only when profiling is on; one branch otherwise) | written, compiled, cpu-tested (`prefill_fast_cpu`: scripted clock, nested attribution, no wait when off) |
| `--muse-prefill exact\|fast` (manifest option, provider `muse_glimmer_gguf`; serve, prompt, chat, bench): fast bytes added to the runner's temporary scratch claim, `prefill=fast` added to the compatibility identity; an unknown value is refused | written, compiled, cpu-tested (parser only) |
| `muse_glimmer_q4_probe`: `--prefill exact\|fast`, `--fast-chunk N`, `--fast-min-rows N`, `--fast-output fp32\|bf16`, `--profile` (time per stage of each case's prefill and of its first decode step) | written, compiled |
| `muse_glimmer.gpu.q4_prefill`: F-1 to F-4 with the minimum forced to 16 rows (the capture's prompts are 46 to 110 ids), dumps of both routes for `compare_reference.py`, prefill tokens/s at 512 and 1,925 ids on both routes, 16-row append after a fast 512-row prefill bit-equal across two engines | written, compiled; exits 77 without the GGUF and the q4v1 capture |
| F-1 to F-4, prefill tokens/s, the FP32-output probe's answer, device memory used | not run |

### M3 build and tests

Compute host, 2026-12-13, build lock, MemoryMax=32G, -j24; logs in
`docs/evidence/*-q2-prefill*`.

| Check | State |
| --- | --- |
| In-tree build (`tools/dev/build.sh`, every manifest target incl. `muse_glimmer_prefill_fast_cpu_test`, `muse_glimmer_gpu_q4_prefill_test`, `muse_glimmer_q4_probe`) | compiled, exit 0, no warning from the extension's files |
| CPU tests (`tools/dev/cpu-tests.sh`, runtime-test, GPUs hidden, ref.lock, MemoryMax=16G, Q4 GGUF directory given) | cpu-tested: 32 tests, 26 passed, 6 skipped (their model, tokenizer, projector or lens directories were not given); `prefill_fast_cpu`, `prefill_fast_cpu_real` pass, and on the Q5 and Q6 files through `GUFO_MUSE_GLIMMER_GGUF_FILE` |
| SDK route (`tools/dev/sdk-install.sh`, empty store and HOME, no GPU) | compiled, exit 0 ("Installed muse_glimmer 0.3.0"); the module defines `FastPrefill::Project`, `SplitFastAppend` and `Blas::LinearFloatOutput` and leaves no extension symbol undefined; the installed manifest carries `--muse-prefill`. Run on the tree before clang-format (whitespace only; the in-tree build after it exits 0). `gufo extension install` builds no test targets |
| lint (`tools/dev/check.sh lint`), clang-format 21 on every changed C++ file | clean |

## Model facts used (config.json at revision 1297fd7d)

52 text layers `[sliding x3, full]`, hidden 6656, 32 x 128 query heads, 2 KV
heads, MLP 19968, window 2048, RoPE theta 500000 on sliding layers and none on
full layers, post-norm eps 1e-8, QK scale 3.87, output multiplier
0.19611613513818404, softcap 20, vocab 202048. Vision: 50 layers, hidden 1536.
Text tensors per layer: 12 (the q/k norms are weightless, so no q_norm or
k_norm tensor exists; the plan's "13" counted a tensor that is not in the
checkpoint). Total parameters 29,776,626,688 (59,553,253,376 bytes BF16).

The vision patch embedding is a `[1536, 1176]` matrix (3 x 2 x 14 x 14 flattened
patch, a linear layer, not a convolution); the position table is `[1024, 1536]`.

## Conventions for later packages

- Add targets inside your own delimited block of `extension.cmake` and your
  own entries in `extension.json` `targets`/`tests` (JSON has no comments, so
  keep entries grouped by package and in package order).
- `muse_glimmer::ModelFiles` reads headers only; weights are read by bounded
  `pread` on `TensorLocation::offset` and `bytes` of `shard_paths()[shard]`.
- Engine taps: layer `l` is `hidden_states[l + 1]`; see `engine.hpp`.

## Deviations from the plan

The real-shard check is a second ctest (`muse_glimmer.weight_map_real`) so the
offline weight-map test reports pass, not skipped. Also: tap requests live in
`AppendOptions`; unknown config keys are refused; each text layer has 12
tensors (not 13).

SDK route (`gufo extension install`, empty store and HOME): module built,
`Installed muse_glimmer 0.1.0`. In-tree configure and build of all four
targets: ok. `tools/dev/check.sh lint`, `configure`, `syntax`: ok.

## P3: CPU reference graph and tiny fixture (branch `wp/cpu-reference`)

Test-only FP32 reference of the text graph (`src/muse_glimmer/reference.{hpp,cpp}`),
linked only into `muse_glimmer_reference_tiny_test`, never into a provider.
`docs/MODEL-CONTRACTS.md` holds the graph, mask boundary and tap definition.
Fixture: `tests/fixtures/tiny/` (588 KB), regenerated by `tools/reference/make_tiny.py`.

`muse_glimmer.reference_tiny` on the compute host (CPU, runtime-test, no GPU visible), measured:

| Check | Result |
| --- | --- |
| faithful vs `capture_fp32`, relative L2 (gate 1e-5) | short: worst tap 1.6e-6, logits 1.6e-6; window: worst tap 2.1e-6, logits 2.1e-6; greedy 8/8 both |
| vs `capture_bf16` (loose sanity, < 0.2) | worst tap 0.068, logits 0.068 |
| chunk of 1 / chunk of 5 vs one append (gate 1e-6) | 0 (bit-identical), both cases |
| sliding mask vs `create_sliding_window_causal_mask` (24 x 24) | identical |

Negative controls (worst relative L2 over taps and logits; each must exceed 1e-5):
post-norm eps 1e-5: 0.127; QK scale dropped: 0.881; gate dropped: 0.990; RoPE on a
no-position layer: 0.373; window +1: 0.590; softcap dropped: 0.345 (logits only; taps
are untouched by definition); embedding norm dropped: 1.234; extra, window -1: 0.686.

For P4/P6: image features are `perception_emb_norm(vision_projection(.))` and are
scattered after the embedding norm without passing it again (MODEL-CONTRACTS.md).
The tiny model dir also carries a tiny vision tower (transformers builds only the
conditional-generation class); P6 may extend the generator.

P4 deviations: loading uses Gufo's `WeightUpload` (bounded, unmapped)
instead of a hand-written `pread` loop. "Incremental equals full" is a gate
(1-token and 5-token appends pass the same 2x error gate as the full append),
not bitwise equality, because hipBLASLt may choose different kernels per row
count. Truncate followed by re-append is bitwise. After `Truncate(n <
Length())`, logits throw until the next `Append`. `HeadReadout` rounds its FP32
rows to BF16 first.

## Package P5 (provider, runner, session)

| Item | State |
| --- | --- |
| `provider.cpp` registers provider `muse_glimmer` (probe by config architecture, runner factory) | written, compiled |
| `runner.*` (options, `--muse-ctx`, resource claim, cache adapter with no restorable state, image hook seam, refusals) | written, compiled |
| `session.*`, `generation.*` (prefix reuse by truncation, host sampler, stop ids, cancellation, limit errors) | written, compiled, cpu-tested |
| `engine_factory.*` (HIP engine only; clear failure otherwise; no CPU engine) | written, compiled; the HIP engine itself is package P4 |
| `muse_glimmer.session` (scripted fake engine implementing `engine.hpp`) | cpu-tested |
| `tools/serving_check.py` | written; not run (needs the device) |
| `gufo serve llm`, `gufo prompt`, `gufo chat` end to end | not run |

See [RUNNER.md](RUNNER.md) for use and limits and [HEADERS.md](HEADERS.md).

P5 acceptance (compute host, build and ref/build locks, GPU hidden): in-tree build of all five
targets ok; `muse_glimmer.session` passed (with `config` and `weight_map`; `weight_map_real` skipped);
SDK-route `gufo extension install` into an empty store and HOME built the module and
`gufo diagnose --section extensions --json` lists provider `muse_glimmer` as available.

## Package P6 (image input)

Labels as above. No HIP code ran in this round: "compiled" for device code
means built for gfx1151, nothing more.

| Item | State |
| --- | --- |
| `vision/image.*`: decode through `<gufo/ext/image.hpp>`, smart_resize (CPython set-order ties), torch uint8 antialiased Lanczos-3, fused rescale/normalise, patchify, grid, image tokens; strict `processor_config.json` check | written, compiled, cpu-tested (`muse_glimmer.image`: 8 sizes including non-square, non-multiples of 28, gray, RGBA, an enlargement and the 4,096-token cap; pixel_values bit-identical to transformers 5.17.0 in 8/8, so V1 measured max abs 0; resized images bit-identical; 6,603 smart_resize sizes and 60 resize shapes identical; 12 config mutations refused) |
| `vision/image_prompt.*`: `<|patch|>` expansion to `<|image_start|>` n x `<|patch|>` `<|image_end|>`, feature rows per Append slice; video and pre-framed prompts refused | written, compiled, cpu-tested (`muse_glimmer.image`) |
| `vision/geometry.*`, `vision/plan.*` (window order, 2-D RoPE positions and tables, position-table taps, 2 x 2 merge order) | written, compiled, cpu-tested through the reference (`muse_glimmer.vision_reference_tiny`) |
| `vision/weights.*`: vision tensor names, shapes and BF16 checks; bounded `pread` reader (16 MiB chunks) | written, compiled, cpu-tested (tiny fixture; refuses a wrong shape) |
| `tests/vision/vision_reference.*`: test-only FP32 CPU reference of tower, adapter, projection and feature norm (never in a shipped target) | written, compiled, cpu-tested (`muse_glimmer.vision_reference_tiny`: 3 cases, every stage within rel L2 4.7e-7 of the FP32 torch capture, gate 1e-5; negative controls detected: window attention off 0.52, unflipped RoPE axes 0.32; the RoPE "+ 1" offset changes nothing, 4.5e-7, as RoPE is relative) |
| `vision/vision_ops.{hip,hpp}`, `vision/vision.{hip,hpp}`: BF16 tower on the device from shard 1 (adapter and projection from shard 2), uploaded once by bounded `pread`, FP32 rows out | written, compiled (gfx1151); not executed |
| `vision/session_hook.cpp`: P5's `CreateImageHook` (lazy tower upload on the first image request) | written; compiled in a scratch merge with wp/runner ad95892 (not pushed): with the switch on the provider links `session_hook.cpp` and not `image_hook_none.cpp`, with it off the reverse; both build |
| `muse_glimmer.gpu.vision_tiny` (device vs the tiny FP32 capture), `muse_glimmer.gpu.vision` (V1, V2 on the real model and P2's capture), `muse_glimmer.gpu.vision_v3` (16 greedy ids through the engine) | written, compiled; not run. V3 additionally needs `-DMUSE_GLIMMER_GPU_VISION_ENGINE=ON` and the engine (P4/P8); until then it exits 77 |
| Switch `MUSE_GLIMMER_IMAGE_INPUT` (docs/RECIPES.md, "Text-only build") | compiled both ways: provider and text targets build with it on (7 vision objects in the provider) and off (none) |
| Resize filter and size rule (docs/MODEL-CONTRACTS.md, "Vision input") | read from the processor source and measured against it (goldens) |

Assumed, to be measured on the hardware round: the device tower's error
against the BF16 torch reference (gate: tiny rel L2 <= max(2 x torch BF16
error, 2e-2); V2 rel L2 <= 5e-2 on the real model); V3; the upload time and
the device memory of the tower (3.84 GB of BF16 weights plus 1.6 GB of
scratch at the 4,096-token cap, computed from the shapes, not measured).

CPU acceptance (compute host, `ref.lock`, runtime-test, HIP/ROCm devices
hidden), ctest: `muse_glimmer.config`, `muse_glimmer.weight_map`,
`muse_glimmer.image` (94/94 checks) and `muse_glimmer.vision_reference_tiny`
(32/32 checks) passed. The tiny fixture regenerated under the lock has the
committed hashes (deterministic). `tools/dev/check.sh lint`: ok.

## Package Q6 (image input for the quantized model, release 0.3.0)

Labels: written / compiled / cpu-tested / measured / assumed. Branch `q4/vision`
from `origin/main` (0.2.0). No HIP code ran.

| Item | State |
| --- | --- |
| `vision/mmproj_gguf.{hpp,cpp}`: GGUF v3 header reader, validation of the real facts (architecture clip, projector muse-glimmer, 50 blocks, 1536/8960/16/14/896/2/6656, eps 1e-5, 809 tensors, types Q4_K/Q6_K/F32/BF16, shapes, offsets inside the file), the tensor map, the BF16 weight source | written, compiled, cpu-tested (synthetic) |
| `vision/kquant_dequant.{hpp,cpp}`: private credited copy of Gufo v0.41.0's Q4_K/Q6_K dequantization (replace with Q2's `third_party` copy at integration) | written, compiled, cpu-tested (bit-exact against an independent ggml-style loop on the synthetic file) |
| `vision/weights.*`, `vision.{hpp,hip}`: `VisionWeightSource` seam; the tower's constructor takes the official safetensors (unchanged behaviour) or any source | written, compiled (gfx1151); the released path's CPU tests pass |
| `vision/tower_hook.hpp`, `gguf_hook.{hpp,cpp}`, `gguf_hook_none.cpp`: the gguf provider's image hook, shared with the released hook (`session_hook.cpp` now uses `TowerImageHook`) | written, compiled; not executed (needs the gguf provider of Q5/Q8 to call `CreateGgufImageHook(mmproj_path, &error)`) |
| Switch `MUSE_GLIMMER_GGUF_IMAGE_INPUT` (default ON) | compiled ON and OFF (OFF links `gguf_hook_none.cpp`); also with `MUSE_GLIMMER_IMAGE_INPUT=OFF` |
| `muse_glimmer.mmproj_map_synthetic` (123 checks), `muse_glimmer.mmproj_map` (real files, 2,432 checks) | cpu-tested and measured on the compute host under `ref.lock`, 16G, runtime-test. All 809 tensors map; min cosine per class: 1.0 for every F32/BF16 tensor (relative L2 0, exact), Q4_K attn_q/k/out and ffn_up 0.9956 to 0.9971 (relative L2 mean 0.072 to 0.076, max 0.094), Q6_K attn_v and ffn_down 0.9992 (relative L2 mean 0.027 to 0.032, max 0.040), patch embedding cosine 0.9974 with either frame (frame-sum relative L2 0.002); peak host working set 33.6 MB |
| `muse_glimmer.gpu.q4_vision` (V-Q: stage A features vs the official tower, stage B 16 greedy ids through the quantized engine) | written, compiled; not run. Stage B needs `-DMUSE_GLIMMER_GPU_Q4_ENGINE` and the one adaptation function `MakeQuantizedEngine` once Q2's seam lands |

Integration notes (Q8): add the Q6 block of `extension.cmake` and the two
`extension.json` targets/tests; the gguf provider calls
`CreateGgufImageHook(<mmproj path>, &error)` and feeds the returned `Prompt`
rows as embedding overrides like the released runner; `--muse-mmproj` selects
the file; V-Q needs the q4v1 capture to carry `ids.image`, `greedy.image`,
`greedy_margin.image` (or `margin.image`) and, optionally,
`image_features.image`.

Deviations from the plan: see "Deviations" in `plans/muse-q4.md` (patch
embedding is one summed temporal slice in the file; layer kinds and a few
constants are not in the file).

## Package P7 (Jacobian lens, release 0.2.0)

Details: [LENS.md](LENS.md).

| Item | State |
| --- | --- |
| `src/muse_glimmer/lens/lens_file.*`, `pt_reader.*` (torch zip and restricted pickle reader; dict or stacked `J`; byte ranges) | written, compiled, cpu-tested (`muse_glimmer.lens_file`: both layouts from `torch.save`, five refusals; `lens_file_real`: the real 4.5 GB file's 51 matrices, 900 prompts, no matrix data read) |
| `lens_contract.*`, `schemas/lens.*.schema.json` | written, compiled, cpu-tested (`muse_glimmer.lens_contract`) |
| `lens_service.*` (tokenize, one tapped prompt pass, J, engine head, answer) | written, compiled, cpu-tested on the tiny model through P3's reference engine (`muse_glimmer.lens_reference_tiny`: 48 top-10 rows against a float64 python read-out, worst probability difference 1.3e-6; `J = I` reproduces the model's top-k; `J^T` and no-lens controls differ) |
| `lens_device.hip` (binary16 J on the GPU, FP32 hipBLAS GEMM) | written, compiled, **measured** (`gpu.lens_tiny` D1 1.63e-7; L1) |
| `lens_provider.cpp`, `lens_runtime.cpp` (provider 2, `--muse-lens`, engine and tokenizer through `__has_include`) | written, compiled; the engine and tokenizer paths are compiled only in the integrated tree |
| `muse_glimmer.gpu.lens_tiny`, `muse_glimmer.gpu.lens_parity` (gate L1) | **measured**: both pass (L1 after fix round 1); see "Device round (unit U2, lens)" below |
| `extension.json` 0.2.0, `models.lock.json` lens entry (revision `71d8434f`, every file by size and SHA-256) | written; the lens file's SHA-256 checked against the copy the device round read |

### Lens integration (package P8)

`lens` is `main` plus P7's commits, with the manifest patch (version 0.2.0,
provider 2, `--muse-lens`, model `muse-glimmer-30b-jlens`, lock entry, lens test
targets) as the last commit. The lens target links the integrated provider, so
the engine and tokenizer paths of `lens_runtime.cpp` are compiled in the
integrated build. Device payloads for U2 are `tools/dev/payloads/muse-lens-*.sh`
(`docs/RECIPES.md`, section 4). Build, CPU tests and SDK install of the lens tree
before the merge with 0.1.0: `docs/evidence/*-lens.log`.

| Check (lens tree, 0.2.0 manifest) | State |
| --- | --- |
| In-tree build of every manifest target (20), 24 jobs, 32 GiB cap | compiled (`docs/evidence/build-lens.log`) |
| `ctest -L cpu -R '^muse_glimmer\.'` with the model and lens directories given: 15 of 15 passed (the 11 of `main` plus `lens_file`, `lens_file_real` on the real 4.5 GB lens file, `lens_contract`, `lens_reference_tiny`) | cpu-tested (`docs/evidence/ctest-lens.log`) |
| SDK-route install into an empty store and empty HOME, no GPU visible: `Installed muse_glimmer 0.2.0`; providers `muse_glimmer` and `muse_glimmer_jlens` both listed as available | compiled (`docs/evidence/sdk-install-lens.log`, `diagnose-lens.json`) |
| lint, clang-format | clean (`docs/evidence/lint-lens.log`, `format-lens.log`); lint is run from the checkout, not from a staged copy of a git worktree (its `.git` file names the checkout path) |
| Every device step, gate L1 | measured: see "Device round (unit U2, lens)" below |

### Device round (unit U2, lens), 2026-12-13

gfx1151, Linux 7.4.0-rc6, Gufo 0.41.0 SDK, every step a job of the compute
host's GPU kit; `out/...` names the kit output directory. Details and the
numbers: [LENS.md](LENS.md) section 9; logs under `docs/evidence/device/`,
response bodies and the per-cell L1 table under `docs/artifacts/`.

| Claim | Label | Kit output |
| --- | --- | --- |
| `gpu.lens_tiny` passes (D1 1.63e-7, D2, D3 241/252) | measured | `out/muse-lens-tiny-20261213T022953Z` |
| The v1 capture has its lens part (2 prompts, 11 tokens each, 51 layers) | reference-captured | `out/muse-ref-v1-20261213T023113Z` (`docs/artifacts/reference-v1.json`) |
| L1 run 1 fails: 0.9118 top-1 agreement (math alone 0.9135, anchor 22/22) | measured | `out/muse-lens-u2-20261213T034234Z/parity` |
| Cause: BF16 soft-cap in the lens head; fix `Engine::LensHeadReadout` (FP32 soft-cap on the BF16 head output) | written, compiled, cpu-tested (15/15, `docs/evidence/ctest-lens-fix1.log`) | commit "Lens read-out: soft-cap in FP32 as the lens reference does" |
| L1 run 2 passes: 0.9733 top-1 agreement, 0.0012 mean top-1 probability difference | measured | `out/muse-lens-u2-20261213T040239Z/parity` |
| `gufo serve decision` from an SDK-route install answers two `POST /v1/systemone` requests (51 rows in 0.65 s, 24 rows in 0.35 s), ready after 12.0 s | measured (beside other CPU jobs: speeds not clean) | `out/muse-lens-u2-20261213T040239Z/serve` |
| Peak GTT 61.48 GB (served), 61.31 GB (parity); 63.58 GiB in use on the device after load | measured | both of the above |
| Install by URL from the tagged public commit, one lens and one text request from the installed module | run after tagging; the result is in the registry pull request | |

The measured build is development commit `5708830` (the fix commit, then on
`main` at `4b04da7`). For release 0.2.0, `lens` was merged with `main` at
`1f0c73c` (the 0.1.0 tree, published as `373d39a`); the merged head is
`c42b2de`. Compiled sources that differ between `5708830` and `c42b2de`:
`src/muse_glimmer/hip/engine_hip.hip` (one line break, the same tokens),
`src/muse_glimmer/runner.cpp` (the text runner's RAM-cache claim and cold-start
reconcile from 0.1.0's device round; the lens provider does not call them) and
`tests/vision/gpu_vision_test.cpp` (test only). No source on the lens path
changed, so L1 and the served lens path were not rerun on the merged head
([LENS.md](LENS.md) section 9).


## Package M5 (prefix reuse: evidence and the agent-turn benchmark, muse-quant-2, branch `q2/reuse`)

Prefix reuse already existed (`Session::Prefill`, docs/RUNNER.md "Prefix reuse"); this package adds the evidence and
the measurement, not a mechanism. `Session` is unchanged: no test showed a defect.

| Claim | Label |
| --- | --- |
| `tests/fixtures/agent/agent_turn{1,2}.json`: synthetic tool-calling conversation, 12 tool schemas, about 5,900 and 6,100 tokens (tokenizer count of the flattened texts) | written, generated, counted with the model's tokenizer.json |
| `muse_glimmer.session_reuse`: turn 2 after turn 1 equals a fresh session (ids, first-token logits bitwise) on the tiny file with the reference engine, undrafted and with the reference drafter, four scenarios each | cpu-tested (see the result file for the log) |
| `muse_glimmer.gpu.q4_reuse`: the same on the device engine, tiny file and the file in `GUFO_MUSE_GLIMMER_GGUF_FILE` (gate R-1) | written and compiled; not run |
| `tools/agent_turn.py` (`--fresh-compare`, `--prefill`, `--draft-max`, `--chain-reply`, `--selftest`) and payload `muse-q2-agent.sh` | written; the scripted-server self-test passes; not run against a model |
| One log line per request, `muse_glimmer: prefill prompt_tokens=N reused=R appended=A` (the public runner interface has no field for rows the runner kept) | written, compiled |

## Package M7 (image features against llama.cpp, muse-quant-2)

- `tools/reference/llama_vision.cpp` (+ `build_llama_vision.sh`): llama.cpp b11719 CPU tool (mtmd). Writes
  `pixels_chw.image` (the graph's `inp_raw`, captured through the scheduler's eval callback),
  `pixel_values.image` (the processor's patch layout, input of `--pixels`), `grid.image`,
  `image_features_raw.image` (mtmd output) and `image_features.image` (after llama.cpp's `embd_norm`, a
  parameterless RMS norm, eps from the file).
- `gpu.q4_vision`: `--pixels FILE` (or `GUFO_MUSE_GLIMMER_PIXELS`) runs both device towers on llama.cpp's pixels;
  stage V-L gates the mmproj tower's features against llama.cpp's at 5e-2; the distance to the official tower is
  printed, not gated; `--dump-features FILE` writes the device features for `tools/compare_image_features.py`.
  Written and compiled (in-tree build of the whole manifest, exit 0); **not run** (no GPU in the code round).
- `tools/compare_image_features.py`: device-to-llama, llama-to-BF16, device-to-BF16, verdict of plan 1.1.
- Measured on the CPU: llama-to-BF16 0.1432 (see QUALITY.md, point 3). Hardware round: run
  `muse_glimmer_gpu_q4_vision_test --pixels $W/muse-q4.ref/img/llama.safetensors --dump-features OUT/device.safetensors`
  (env as in `muse-q4-vision.sh`), then the compare tool with `--device`.
