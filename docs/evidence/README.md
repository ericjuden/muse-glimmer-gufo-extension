# Evidence logs

Logs from the integration run on the compute host (CPU side), and under
`device/` the logs of the device round (gfx1151, through the GPU job kit). Host paths are replaced: `<work>` (work root), `<library>`
(weights library), `<nix-store>`, `<home>`, `<user>`, `<uid>`, `<host>`.

| File | What |
| --- | --- |
| `build-main.log`, `build-main-cold-summary.txt` | in-tree build of all 14 manifest targets (final tree, and the cold build before formatting) |
| `ctest-main.log` | `ctest -L cpu -R '^muse_glimmer\.'`, one run, model directory given: 11 of 11 passed |
| `ctest-main-no-model.log` | the same without a model directory: 10 passed, `weight_map_real` skipped |
| `sdk-install-main.log`, `diagnose-main.json` | SDK-route `gufo extension install` into an empty store and empty HOME, no GPU visible; the provider is listed as available |
| `lint-main.log`, `format-main.log` | `tools/dev/check.sh lint`; `clang-format --dry-run --Werror` over every C++ file |
| `build-lens.log`, `ctest-lens.log`, `sdk-install-lens.log`, `diagnose-lens.json`, `lint-lens.log`, `format-lens.log` | the same steps on the lens tree before the device round (release 0.2.0) |
| `ctest-lens-fix1.log`, `sdk-install-lens-fix1.log` | the lens tree after fix round 1: CPU tests 15 of 15, SDK-route install of 0.2.0 |
| `build-q4-engine.log`, `build-q4-engine-full.log`, `ctest-q4-engine.log`, `sdk-install-q4-engine.log`, `lint-q4-engine.log`, `format-q4-engine.log` | package Q2 (branch `q4/engine`, the GGUF K-quant engine): the full in-tree build of every manifest target and the incremental rebuild after formatting; ctest's own log of `cpu-tests.sh` with the Q4 GGUF directory given (19 of 19 passed); SDK-route install; lint; clang-format over every C++ file outside `third_party/`; `ctest-q4-engine-real-{q4,q5,q6}.log`: the two real-file tests, verbose, on the UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL files |
| `build-q4-integrated.log`, `ctest-q4-integrated.log`, `sdk-install-q4-integrated.log`, `diagnose-q4-integrated.json`, `lint-q4-integrated.log`, `format-q4-integrated.log` | the integrated 0.3.0 tree (branch `q4-int`): in-tree build of every manifest target (36), `cpu-tests.sh` with the Q4 GGUF directory, the model directory and the tokenizer directory given (30 tests, 29 passed, `lens_file_real` skipped), SDK-route install (three providers available), lint, clang-format 21 |
| `build-q2-prefill-full.log`, `build-q2-prefill.log`, `ctest-q2-prefill.log`, `ctest-q2-prefill-real-{q4,q5,q6}.log`, `sdk-install-q2-prefill.log`, `lint-q2-prefill.log`, `format-q2-prefill.log` | package M3 (branch `q2/prefill`, the fast prefill route): the in-tree build of every manifest target that compiled the new code, and the incremental rebuild after clang-format; `cpu-tests.sh` with the Q4 GGUF directory (32 tests, 26 passed, 6 skipped: their directories were not given); `prefill_fast_cpu`(+real), verbose, on the UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL files; SDK-route install (of the tree before clang-format, whitespace only); lint; clang-format 21 over the changed C++ files |

Reproduce with `docs/RECIPES.md`, section 1 (and section 8 for the quantized model).

## Device round (`device/`)

Logs from the GPU kit jobs on gfx1151 (same placeholders). Each is named in
docs/STATUS.md, "Device round", with its kit output directory.

| File | What |
| --- | --- |
| `device/gpu-tiny.log` | `muse_glimmer.gpu.tiny`, G1 to G7 |
| `device/gpu-parity.log`, `device/compare-reference.log` | T4 and the load; T1, T2, T3, T5 against the v1 capture |
| `device/bisect-probe.log` | every layer of the two lens prompts (the input of `tools/bisect_taps.py`) |
| `device/gpu-vision_tiny.log`, `device/gpu-vision.log`, `device/gpu-vision_v3.log` | the tower on the tiny model; V1 and V2; V3 |
| `device/serve.log`, `device/serving-check.log` | `gufo serve llm` with `tools/serving_check.py` (pass) |
| `device/prompt.stderr.log`, `device/prompt.stdout.txt` | `gufo prompt` with Gufo's defaults (pass) |
| `device/serve-refused-ram-cache.log`, `device/serve-reconcile-500.log` | the two failed serve runs before the runner fixes |
| `device/lens-tiny.log` | `muse_glimmer.gpu.lens_tiny` (kit `out/muse-lens-tiny-20261213T022953Z`) |
| `device/lens-parity-run1.log`, `device/lens-serve-run1.log`, `device/lens-u2-job-run1.log` | L1 run 1 (failed, 0.912) and the served path before the fix (kit `out/muse-lens-u2-20261213T034234Z`) |
| `device/lens-parity.log`, `device/lens-serve.log`, `device/lens-u2-job.log` | L1 run 2 (passed, 0.973) and the served path after the fix (kit `out/muse-lens-u2-20261213T040239Z`) |
| `device/q4-tiny-run1.log`, `device/q4-tiny.log`, `device/q4-dflash-tiny.log` | release 0.3.0: `gpu.q4_tiny` (K1, G-inv, truncate, DraftHost) on the sixteen-row and on the GEMV decode route; `gpu.dflash_tiny` (kits `out/muse-q4-tiny-20261213T074659Z`, `out/muse-q4-tiny-20261213T075332Z`) |
| `device/q4-k2-kernels.log`, `device/q4-parity1*.log` | K2; the first parity run (Q-T4) and `compare_reference.py` (Q-T2, Q-T3, Q-T5, drift); the load smoke (kit `out/muse-q4-parity-20261213T074717Z`) |
| `device/q4-parity2*` | parity on the GEMV decode route, dump bit-identical to the first (`same-as-run1.txt`), the `q8k` diagnostic (kit `out/muse-q4-parity-20261213T075342Z`, overlap) |
| `device/q4-parity3*` | parity with the grouped prefill launch, dump bit-identical, the `fa16` and `both` diagnostics (kit `out/muse-q4-parity-20261213T080140Z`, overlap) |
| `device/q4-speed1-*` | probe decode on both routes and prefill (kit `out/muse-q4-speed-20261213T075729Z`, overlap) |
| `device/q4-speed2-*` | the clean speed rerun with the drafter table (kit `out/muse-q4-speed-20261213T084832Z`) |
| `device/q4-dflash-*` | `gpu.dflash`: D1, D2 and the drafter table (kit `out/muse-q4-dflash-20261213T081056Z`, overlap) |
| `device/q4-serve1-*` | `gufo serve llm` from an SDK-route install: serving checks with the drafter off, at 4 and at 15, and `gufo prompt` (pass); the bench stopped at the port reuse (kit `out/muse-q4-serve-20261213T081959Z`) |
| `device/q4-serve2-*` | the same after the fix, with the served drafter table (kit `out/muse-q4-serve-20261213T084026Z`) |
| `device/q4-vision-*` | `gpu.q4_vision` stage A, the served image request and its comparison with llama.cpp's answer (`vq-text.json`) (kit `out/muse-q4-vision-20261213T085448Z`) |

JSON records with a schema id are under `docs/artifacts/`: `reference-v1.json`
(the capture), `parity-report.json`, `bisect-taps.json`, `t5-fp32.json` (T5-fp32
and V2-fp32), `fp32-taps-meta.json`, `fp32-image-meta.json`,
`serving-receipt.json`; for release 0.3.0 `reference-q4v1.json`,
`q4-taps-three-way.json` (the restated Q-T5), `draft_llama-q4.json` and
`image_llama-q4.json`.

## Release 0.3.1 (`device/q2-*`)

| File | What |
| --- | --- |
| `device/q2-kernels-q6-run1-*` | release 0.3.1: `gpu.q4_kernels` on UD-Q6_K_XL before the Q8_0 GEMV fix. The 5 Q8_0 classes had GEMV bits different from the sixteen-row kernel (kit `out/muse-q2-kernels-20261213T104708Z`) |
| `device/q2-kernels-q6-*`, `device/q2-kernels-q4-*` | after the fix, the Q6 and Q4 files: K2 passes and the bits are the same for every class (kits `out/muse-q2-kernels-20261213T105027Z` and `out/muse-q2-kernels-20261213T105058Z`) |
| `device/q2-parity-q6-*` | load smoke, `gpu.q4_parity`, `compare_reference.py` (L-T2, L-T3; L-T5 and drift reported), `gpu.dflash` (D1, D2), peak GTT (kit `out/muse-q2-parity-20261213T105606Z`, overlap) |
| `device/q2-parity-lt2-positions.txt` | the positions behind the L-T2 figures, for Q6 and for the 0.3.0 Q4 dump |
| `device/q2-ladder-q6-*` | load, decode without the drafter, prefill 512, `gpu.dflash --bench`, peak GTT (kit `out/muse-q2-ladder-20261213T110234Z`) |
| `device/q2-serve-q6-*` | `gufo serve llm` from the SDK-route install: `serving_check.py` with the drafter off and at 4 (receipts), `gufo prompt`, peak GTT (kit `out/muse-q2-serve-20261213T112122Z`) |
| `device/q2-url-smoke-q6-*` | `gufo serve llm` from the module installed by URL from public `v0.3.1`, drafter at 4, `serving_check.py` receipt (kit `out/muse-q2-url-smoke-20261213T114514Z`) |

## Release 0.4.0 (`device/q2-040-*`)

From the device round of 0.4.0 (unit muse-q2-speed); `staged-head.txt` names the commit each job ran.

| File | What |
| --- | --- |
| `device/q2-040-kernels-q4-*`, `device/q2-040-kernels-q6-*` | `gpu.q4_kernels` on this tree: K2, grouped, GEMV and narrow (widths 4 and 8) bits per class, timings per class at 1, 4, 8 and 16 rows (kits `out/muse-q2-kernels-20261213T104858Z`, `-105118Z`) |
| `device/q2-040-narrow-q4-*` | tiny G-inv with narrow widths (`ginv-summary.txt`), the kernel check, `gpu.dflash --bench --profile --narrow both` (round profile), the served loop, adaptive drafting with narrow off (kit `out/muse-q2-narrow-20261213T105618Z`, overlap) |
| `device/q2-040-parity-q4-*` | load smoke, `gpu.q4_parity`, L-T2 and L-T3 (`compare.log`), L-T5 and drift (`compare-l-t5.log`), D1 with narrow off and on, the device residual of all 52 layers against the exact CPU run (`device-exact.txt`, rule G) (kit `out/muse-q2-parity-20261213T111613Z`) |
| `device/q2-040-prefill-q4-*` | `gpu.q4_prefill` (F-1 to F-4, both routes' speeds), the probe by stage at 512 and 1,925 tokens, `--fast-chunk 2048` (kit `out/muse-q2-prefill-20261213T111645Z`) |
| `device/q2-040-vl-q4-*` | `gpu.q4_vision --pixels` on llama.cpp's pixels and the V-L comparison (`compare.txt`) (kit `out/muse-q2-vl-20261213T113328Z`) |
| `device/q2-040-final-d1-q4-*` | the final build (narrow on by default): D1, D1 and the bench with adaptive drafting (kit `out/muse-q2-parity-20261213T113602Z`) |
| `device/q2-040-agent-q4-*` | `gpu.q4_reuse` (R-1, engine) and `agent_turn.py --fresh-compare` at drafter 0 and 15 with receipts (kit `out/muse-q2-agent-20261213T114814Z`) |
| `device/q2-040-serve-q4-*` | `gufo serve llm` from the SDK-route install of the final build: serving checks with the drafter off (image included) and at 4, the served bench, `gufo prompt` (kit `out/muse-q2-serve-20261213T120340Z`) |
| `device/q2-040-parity-q6-*` | the Q6 parity on the final build: L-T2, L-T3, L-T5, D1 with narrow on, rule G (kit `out/muse-q2-parity-20261213T120921Z`) |
| `device/q2-040-ladder-q4-*`, `device/q2-040-ladder-q6-*` | the ladder on the final build with narrow widths on: load, decode without the drafter, prefill 512, `gpu.dflash --bench`, peak GTT (kits `out/muse-q2-ladder-20261213T121423Z`, `-121804Z`, no overlap) |
| `device/q2-040-serve-q6-*` | `gufo serve llm` with UD-Q6_K_XL from the SDK-route install of the final build: serving checks with the drafter off and at 4, `gufo prompt` (kit `out/muse-q2-serve-20261213T122242Z`) |
| `device/q2-040-prefill-bf16-q4-*` | the fast route's probe with BF16 product output, by stage, at 512 and 1,925 tokens; no gates (kit `out/muse-q2-prefill-20261213T122541Z`) |
| `device/q2-040-url-install-*` | by-URL install of the public commit `007733d975b7` (tag `v0.4.0`) into an empty store and HOME: the `cargo fetch` log, the install log, `gufo diagnose --section extensions` |
| `device/q2-040-url-smoke-q4-*` | `gufo serve llm` from that module with UD-Q4_K_XL and the drafter at 4: `serving_check.py` with the SDK-route receipt for comparison (kit `out/muse-q2-url-smoke-20261213T123219Z`) |
