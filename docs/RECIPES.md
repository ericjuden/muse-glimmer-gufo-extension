# Recipes

These historical recipes cover releases through 0.4.0. Their Gufo 0.41.0
SDK predates the API required by extension 0.5.0. For Muse Glimmer 1.5,
use the [current build instructions](BUILD15.md) and [review guide](REVIEW15.md).

Exact commands for the compute host, from staging to a served request, for
hardware units U1 (text, release 0.1.0) and U2 (lens, release 0.2.0; built
on the `lens` branch of the development history, merged after 0.1.0). Paths are
placeholders:

| Placeholder | Meaning |
| --- | --- |
| `W` | work root on the compute host, outside any directory cleared at boot |
| `HOST` | the compute host (an ssh name) |
| `LIB` | the weights library directory on the compute host (holds `gufoext-muse-glimmer-30b` and `gufoext-muse-glimmer-30b-jacobian-lens`) |
| `K` | the GPU kit directory, `$W/gpu-kit` (its README describes `gpu_job.sh`, the lanes and exit codes 75/76) |
| `SRC` | this checkout on the machine you edit on |

`$W/sdk` holds the Gufo SDK material (`checked-profile`, `gufo-0.41.0`,
`gufo-0.41.0-sdk`, `gufo-src`), `$W/locks` the build and reference locks, and
`$W/muse-glimmer-gufo-extension.cargo-home` the fetched Rust crates.

## 1. Stage, build, CPU tests

Stage (no `.git`; the build directory is a sibling, so `--delete` keeps it):

```sh
ssh HOST "test ! -e $W/gpu-kit/STOP"        # STOP present: start nothing
rsync -a --delete --exclude .git/ SRC/ HOST:$W/muse-glimmer-gufo-extension/
```

Prepare the Rust crates once (the only network step; the build itself is
`cargo --frozen`):

```sh
ssh HOST "cd $W/muse-glimmer-gufo-extension && CARGO_HOME=$W/muse-glimmer-gufo-extension.cargo-home \
  nix develop $W/sdk/checked-profile --command cargo fetch --locked \
  --manifest-path src/muse_glimmer/tokenizer-rs/Cargo.toml"
```

Build every manifest target (under `build.lock`, 32 GiB cap, 24 jobs). Add
`CMAKE_ARGS=-DMUSE_GLIMMER_IMAGE_INPUT=OFF` for the text-only build:

```sh
ssh HOST "cd $W/muse-glimmer-gufo-extension && env W=$W sh tools/dev/build.sh"
```

All CPU tests in one `ctest -L cpu` run (under `ref.lock`, inside
`runtime-test`, no GPU visible, 16 GiB cap). The tokenizer tests read the
model's small files from `GUFO_MUSE_GLIMMER_TOKENIZER` (or `..._MODEL`) and
skip without them:

```sh
ssh HOST "cd $W/muse-glimmer-gufo-extension && env W=$W \
  GUFO_MUSE_GLIMMER_MODEL=$LIB/gufoext-muse-glimmer-30b \
  sh tools/dev/cpu-tests.sh"
```

Expected: 11 tests, all passing; `muse_glimmer.weight_map_real` is skipped
when no model directory is given (release 0.2.0 adds `lens_file`,
`lens_contract`, `lens_reference_tiny` and `lens_file_real`). Lint, and the SDK-route install into an empty store and
an empty HOME (it prints the store directory, called `M` below):

```sh
sh tools/dev/check.sh lint
ssh HOST "cd $W/muse-glimmer-gufo-extension && env W=$W sh tools/dev/sdk-install.sh"
```

After a fix, restage with the same `rsync` and rerun `build.sh`; the build
directory is reused, so only changed files recompile. Rerun `cpu-tests.sh`
before any device step.

## 2. Install the kit payloads

```sh
ssh HOST "cp $W/muse-glimmer-gufo-extension/tools/dev/payloads/{_common.inc,muse-*.sh} $W/gpu-kit/payloads/"
```

Every device step is one kit job from the machine that holds the ssh session:

```sh
K=$W/gpu-kit
ssh HOST "cd $W && ~/.local/bin/runtime-test --allow-gpu /dev/dri/renderD128 -- \
  env WAIT=3600 bash --noprofile --norc $K/gpu_job.sh <step-id> $K/payloads/<payload>.sh <max_s> <need_GiB>"
```

The payloads read the weights from `$MUSE_LIBRARY/gufoext-muse-glimmer-30b`
(and the lens from `$MUSE_LIBRARY/gufoext-muse-glimmer-30b-jacobian-lens`); set
`MUSE_LIBRARY` in the `env` of the job command. Run it in the background and wait for the completion notice. Exit 75 or 76
means the lane was busy or production loaded a model: wait a few minutes and
retry. Output is `$K/out/<step-id>-<utc>/`.

| Step | Payload | max_s | need_GiB | Notes |
| --- | --- | ---: | ---: | --- |
| reference capture (CPU lane) | `muse-ref-v1.sh` | 4500 | 16 | launch with `LANE=cpu`, see 3. The weights are mapped, not counted: the process held 59.8 GB resident including the mapping, and free memory fell by about 1.5 GiB |
| FP32 calibration (CPU lane) | `muse-ref-fp32.sh` | 2400 | 16 | ran under a 16 GiB memory cap (37.6 GB resident counting the mapped weights); 199 s for the 10 cases. Run it under `ref.lock` instead, see 3 |
| `muse-gpu-tiny` | `muse-gpu-tiny.sh` | 300 | 8 | G1-G7 |
| `muse-gpu-parity` | `muse-gpu-parity.sh` | 2400 | 60 | T4, then T1/T2/T3/T5 through `compare_reference.py`; GTT peak 57.2 GB |
| `muse-gpu-bisect` | `muse-gpu-bisect.sh` | 1800 | 60 | every layer of the lens cases; `MUSE_CASE=<cases>`; then `tools/bisect_taps.py` |
| `muse-gpu-serve` | `muse-gpu-serve.sh` | 1500 | 60 | `MUSE_MODULES=<M>`; with `MUSE_IMAGE=<png>` also one image request (64) |
| `muse-gpu-vision` | `muse-gpu-vision.sh` | 1500 | 64 | V1, V2 (dumps the device features to `vision-features.f32`), V3 |
| `muse-gpu-u1` | `muse-gpu-u1.sh` | 4200 | 60 | one lane acquisition: tiny; parity (if the capture exists); the all-tap bisect if parity failed, vision if it passed; serve (with the image request if vision passed). Stops after a tiny failure; `MUSE_MODULES=<M>` |
| `muse-gpu-u2` | `muse-gpu-u2.sh` | 3000 | 60 | bisect, vision, serve |
| `muse-gpu-u3` | `muse-gpu-u3.sh` | 2400 | 64 | vision (with the feature dump), serve with the image request |

A payload exits 3 when a precondition is missing (nothing ran) and 4 when its
ctest skipped (also nothing ran). Neither is a pass.

Read the weights once before a device job, outside the lane, so the job does
not hold the GPU while it reads from the network:

```sh
ssh HOST "cat $LIB/gufoext-muse-glimmer-30b/*.safetensors > /dev/null"
```

## 3. Unit U1 (`main`, release 0.1.0)

1. **Reference capture** (if `$W/muse-glimmer-gufo-extension.ref/v1/DONE` does
   not exist; the night's job may have produced it). CPU lane, about 64 GiB,
   no device:

   ```sh
   ssh HOST "cd $W && ~/.local/bin/runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc \
     $K/gpu_job.sh muse-ref-v1 $K/payloads/muse-ref-v1.sh 4500 76"
   ```

   The capture uses `$W/muse-glimmer-gufo-extension.pyenv/bin/python3`
   (transformers 5.17.0, torch 2.14.1, torchvision, Pillow; built from
   `tools/reference/env-vision.nix`). Without Pillow and torchvision the image
   part fails and V1 to V3 have no reference. Then copy the scrubbed record:
   `python3 -I tools/reference/publish_capture_json.py $W/muse-glimmer-gufo-extension.ref/v1/capture.json docs/artifacts/reference-v1.json`.
2. `muse-gpu-tiny`. A failure is a kernel or graph error: fix against the CPU
   reference (`muse_glimmer.reference_tiny`), not against the fixture.
3. `muse-gpu-parity`. On failure run `muse-gpu-bisect`, find the first layer
   over 5e-2 (docs/HARDWARE.md, "tap bisect"), fix, restage, rebuild, rerun.
   At most three fix rounds; then restate the gate with the measured numbers
   or cut (docs/QUALITY.md).

   When T5 or V2 fails by smooth drift with depth (the bisect finds no step),
   measure how far transformers' own BF16 run is from FP32: the FP32 run on the
   CPU, under the reference lock, no device, within a 16 GiB memory cap
   (199 s for the text cases, 4 s for the image):

   ```sh
   ssh HOST "cd $W && flock -w 3600 locks/ref.lock systemd-run --user --scope -q -p MemoryMax=16G -- \
     ~/.local/bin/runtime-test -- env HIP_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     muse-glimmer-gufo-extension.pyenv/bin/python3 -I muse-glimmer-gufo-extension/tools/reference/capture_fp32_taps.py \
     --model-dir $LIB/gufoext-muse-glimmer-30b --reference muse-glimmer-gufo-extension.ref/v1 \
     --out muse-glimmer-gufo-extension.ref/fp32-taps.safetensors"
   # the same with --image --out muse-glimmer-gufo-extension.ref/fp32-image.safetensors
   python3 -I tools/calibrate_t5.py --reference <ref>/v1 --fp32 <ref>/fp32-taps.safetensors \
     --device <parity out>/parity-dump.safetensors --bisect <bisect out>/probe-all-taps.safetensors \
     --image-fp32 <ref>/fp32-image.safetensors --image-device <vision out>/vision-features.f32 \
     --report t5-fp32.json
   ```

   The restated gates (T5-fp32, V2-fp32: the device no more than twice as far
   from FP32 as transformers BF16) are in docs/QUALITY.md.
4. End to end: install the module (`sdk-install.sh`, no GPU needed), then
   `muse-gpu-serve` with `MUSE_MODULES=<M>`. Record load time, time to first
   token, decode tokens/s after the first token, prefill tokens/s and peak
   device memory (the `gtt_peak.txt` and fdinfo) against the claim printed at
   load. Interactive equivalent:

   ```sh
   GUFO_EXTENSIONS_DIR=$M/store HOME=$M/home gufo serve llm \
     --model $LIB/gufoext-muse-glimmer-30b --sessions 1 --cache-ram-bytes off \
     --muse-ctx 8192 --host 127.0.0.1 --port 18747
   ```
5. Vision, only if step 3 passed and at least 40 lane minutes remain:
   `muse-gpu-vision`, then `muse-gpu-serve` with `MUSE_IMAGE=tests/fixtures/reference/synthetic-448.png`.
   One fix round. If it does not pass, build text-only (below), set
   `image_input: false` in the catalogue entry and list vision as failed with the
   numbers.
6. Fill README, QUALITY ("In short" leads with the weakest result) and STATUS;
   put scrubbed evidence JSON under `docs/artifacts/`; push; file
   (docs/RELEASING.md).

## 4. Unit U2 (`lens`, release 0.2.0)

Starts after U1 step 3 has passed. Rebase `lens` on `main` at U1's head,
restage the `lens` checkout to its own directory name, rebuild, run the CPU
tests (three more: `lens_file`, `lens_contract`, `lens_reference_tiny`). The
lens file is `$LIB/gufoext-muse-glimmer-30b-jacobian-lens`; the
v1 capture needs its lens part (rerun the capture payload otherwise). Lens
payloads are `tools/dev/payloads/muse-lens-*.sh`:
`muse-lens-tiny` (300 s, 8 GiB), `muse-lens-parity` (2400 s, gate L1),
`muse-lens-serve` (1500 s, `gufo serve decision`, `POST /v1/systemone`), and
`muse-lens-u2`, which runs parity and then serve in one lane visit (3000 s,
62 GiB: the measured peak was 61.5 GB of GTT, about 57 GiB, plus the host
process). See `docs/LENS.md`.

The lens checkout is staged as `$W/muse-glimmer-gufo-extension-lens` and built
with `NAME=muse-glimmer-gufo-extension-lens`. Its Cargo.lock is the one on
`main`, so it reuses the crates already fetched for `main`:

```sh
ssh HOST "cd $W/muse-glimmer-gufo-extension-lens && env W=$W NAME=muse-glimmer-gufo-extension-lens \
  MUSE_CARGO_HOME=$W/muse-glimmer-gufo-extension.cargo-home sh tools/dev/build.sh"
ssh HOST "cd $W/muse-glimmer-gufo-extension-lens && env W=$W NAME=muse-glimmer-gufo-extension-lens \
  MUSE_CARGO_HOME=$W/muse-glimmer-gufo-extension.cargo-home M=<store dir> sh tools/dev/sdk-install.sh"
# then, through the kit (background), with the store the install printed:
runtime-test --allow-gpu /dev/dri/renderD128 -- env WAIT=3600 MUSE_MODULES=<store dir> \
  bash --noprofile --norc $K/gpu_job.sh muse-lens-u2 $K/payloads/muse-lens-u2.sh 3000 62
```

Give the SDK store a name outside the `...-lens.modules-*` pattern (or pass
`MUSE_MODULES`): the serve payload otherwise picks the newest such directory,
which may be an install still in progress.

## 5. Text-only build (image input off)

Image input is one CMake option in `extension.cmake` (P6 block):

```cmake
option(MUSE_GLIMMER_IMAGE_INPUT "Muse-Glimmer image input (vision tower on the GPU)" ON)
```

- In-tree build: configure with `-DMUSE_GLIMMER_IMAGE_INPUT=OFF`.
- SDK install (`gufo extension install`, which passes no CMake flags):
  change the `ON` above to `OFF` before installing.

With it off the HIP provider compiles none of `src/muse_glimmer/vision/`.
It keeps P5's `image_hook_none.cpp`, whose `CreateImageHook` returns null, so
the runner reports `supports_vision = false` and refuses a request with an
image part ("Muse-Glimmer image input is not available in this build"). The
text path is untouched: the same sources, the same tests. The vision test
targets are still built, because every target `extension.json` declares must
be defined; they never link into the provider.

With it on (the default) the provider gains the image processor, the device
tower and `vision/session_hook.cpp`, which replaces `image_hook_none.cpp`.
The tower (about 3.8 GB BF16) is uploaded on the first image request, so
text-only use of an image-enabled build holds no vision memory.

Checked: the provider and the text targets build with the option on and off
(docs/STATUS.md).

### Quantized model (`MUSE_GLIMMER_GGUF_IMAGE_INPUT`)

Image input for the quantized model is its own option (Q6 block of
`extension.cmake`, default ON): `-DMUSE_GLIMMER_GGUF_IMAGE_INPUT=OFF`, or change
the `ON` in `option(MUSE_GLIMMER_GGUF_IMAGE_INPUT ...)` before an SDK install.
OFF compiles `vision/gguf_hook_none.cpp` instead of `mmproj_gguf.cpp`,
`ggml_dequant.cpp` and `gguf_hook.cpp`; `CreateGgufImageHook` then returns
null and the gguf provider is text-only. The switch is independent of
`MUSE_GLIMMER_IMAGE_INPUT` (the released BF16 path); if only the latter is OFF
the vision tower is still compiled for the gguf hook.

Tests: `muse_glimmer.mmproj_map_synthetic` (offline) and
`muse_glimmer.mmproj_map` (needs `GUFO_MUSE_GLIMMER_GGUF`, a directory with
`mmproj-kquant.gguf`, and `GUFO_MUSE_GLIMMER_MODEL`; exit 77 otherwise).
`tools/dev/cpu-tests.sh` passes both variables through. The device gate is
`muse_glimmer.gpu.q4_vision`.

## 6. Vision tests

CPU, no GPU visible (both read only committed fixtures):

```sh
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ctest --test-dir BUILD -L cpu -R '^muse_glimmer\.(image|vision_reference_tiny)$' --output-on-failure
```

Device (hardware round; one GPU job at a time, `RESOURCE_LOCK muse_glimmer_gpu`):

```sh
# 1. The device tower on the tiny fixture (no model needed).
ctest --test-dir BUILD -R '^muse_glimmer\.gpu\.vision_tiny$' --output-on-failure
# 2. V1 and V2 on the real model and the reference capture.
GUFO_MUSE_GLIMMER_MODEL=MODEL_DIR GUFO_MUSE_GLIMMER_REFERENCE=CAPTURE_DIR \
  ctest --test-dir BUILD -R '^muse_glimmer\.gpu\.vision$' --output-on-failure
# 3. V3 through the text engine (the integrated build links the provider's
#    engine: MUSE_GLIMMER_GPU_VISION_ENGINE is ON by default; with it OFF the
#    test exits 77, skipped).
GUFO_MUSE_GLIMMER_MODEL=MODEL_DIR GUFO_MUSE_GLIMMER_REFERENCE=CAPTURE_DIR \
  ctest --test-dir BUILD -R '^muse_glimmer\.gpu\.vision_v3$' --output-on-failure
```

`CAPTURE_DIR` holds `capture.safetensors` from
`tools/reference/capture_reference.py` (package P2) with its image part
(`pixel_values.image`, `grid.image`, `image_features.image`, `ids.image`,
`greedy.image`, `greedy_margin.image`). Without the variables, tests 2 and 3
exit 77 (skipped); without a visible GPU all three do.

## 7. Reference Python for the image part

`MuseGlimmerImageProcessor` is a torchvision backend: a Python with torch and
transformers but without torchvision and Pillow cannot run the image part of
the reference capture or the vision fixture generators. Build the CPU-only
environment pinned to the nixpkgs revision Gufo v0.41.0 locks:

```sh
nix build --impure --expr 'import ./tools/reference/env-vision.nix' -o SCRATCH/vision-python
```

It provides Python 3.13, torch 2.14.1, torchvision 0.29.1, Pillow 12.3.0 and
transformers 5.17.0. The goldens pin torchvision >= 0.27: older torchvision
makes the processor resize with BICUBIC instead of Lanczos
(docs/MODEL-CONTRACTS.md, "Vision input").

Regenerate the fixtures (CPU only, deterministic, a few minutes):

```sh
SCRATCH/vision-python/bin/python3 -I tools/reference/make_image_goldens.py \
  --processor-config tests/fixtures/processor_config.json --out tests/fixtures/vision
SCRATCH/vision-python/bin/python3 -I tools/reference/make_tiny_vision.py \
  --out tests/fixtures/tiny
```

Then update the hashes in `tests/fixtures/PROVENANCE.md`.

## 8. Q4: the quantized model with the drafter (release 0.3.0, unit `muse-q4`)

Everything the hardware unit needs, in order, from a checkout of branch `q4-int`
of the development repository. Extra placeholders: `GGUFDIR` is
`$LIB/gufoext-muse-glimmer-30b-unsloth-q4` (holds `Muse-Glimmer-30B-UD-Q4_K_XL.gguf`,
`dflash-kquant.gguf`, `mmproj-kquant.gguf`), `MODEL` is
`$LIB/gufoext-muse-glimmer-30b` (the tokenizer files and the official weights
the vision tests compare with), `REF` is `$W/muse-q4.ref/q4v1` (the llama.cpp
capture: `capture.safetensors`, `capture.json`, `draft_llama.json`, `DONE`).
Weights are never copied; the files are read where they are.

### Stage

```sh
ssh HOST "test ! -e $W/gpu-kit/STOP"                  # STOP present: start nothing
rsync -a --delete --exclude .git/ SRC/ HOST:$W/muse-q4/
git -C SRC rev-parse HEAD | ssh HOST "cat > $W/muse-q4/staged-head.txt"
ssh HOST "cp $W/muse-q4/tools/dev/payloads/{_q4.inc,muse-q4-*.sh} $W/gpu-kit/payloads/"
```

The helper scripts of `tools/dev` take `W` and `NAME` (`NAME=muse-q4` stages
under `$W/muse-q4`, builds in `$W/muse-q4.build`); set `MUSE_CARGO_HOME` to the
fetched crates (the crates of 0.1.0 are the same; section 1, "Prepare the
crates").

### Build and CPU tests

```sh
ssh HOST "cd $W/muse-q4 && W=$W NAME=muse-q4 MUSE_CARGO_HOME=$W/muse-glimmer-gufo-extension.cargo-home sh tools/dev/build.sh"
ssh HOST "cd $W/muse-q4 && W=$W NAME=muse-q4 MUSE_CARGO_HOME=... \
  GUFO_MUSE_GLIMMER_GGUF=$GGUFDIR GUFO_MUSE_GLIMMER_MODEL=$MODEL GUFO_MUSE_GLIMMER_TOKENIZER=$MODEL \
  sh tools/dev/cpu-tests.sh"
```

`build.sh` runs under `build.lock` (one build at a time, 32 GiB cap, 24 jobs)
and builds every manifest target, the HIP provider and the six GPU tests
included. `cpu-tests.sh` runs `ctest -L cpu -R '^muse_glimmer\.'` once under
`ref.lock` (16 GiB cap, runtime-test, no GPU visible); `LOCK_WAIT=<s>` bounds
the wait for the lock (default 3600). Tests that need a file skip (exit 77)
when their variable is unset: do not leave them unset.

SDK route (what a user runs), into an empty store and HOME, no GPU visible:

```sh
ssh HOST "cd $W/muse-q4 && W=$W NAME=muse-q4 MUSE_CARGO_HOME=... sh tools/dev/sdk-install.sh"   # prints the store dir M
```

### Kit jobs

All six are `gpu_job.sh` jobs (section 2 shows the wrapper); put
`MUSE_LIBRARY=<LIB>` in the `env`. Launch each in the background and wait for
its completion notice. They share `_q4.inc` (paths only through `W`, `LIB` and
`MUSE_LIBRARY`); `MUSE_EXT` and `MUSE_BUILD` override the staged tree and build
directory.

| Step | Payload | max_s | need_GiB | What it does and decides |
| --- | --- | ---: | ---: | --- |
| `muse-q4-tiny` | `muse-q4-tiny.sh` | 300 | 4 | `gpu.q4_tiny` (K1, G-inv, truncate, DraftHost) and `gpu.dflash_tiny` (device drafter against its CPU reference; D1 on the tiny pair). A failure is a kernel or graph error: fix against the CPU reference before anything else. |
| `muse-q4-parity` | `muse-q4-parity.sh` | 1500 | 22 | probe load smoke (claim, memory before and after, load time), `gpu.q4_kernels` (K2), `gpu.q4_parity` (parity dump, Q-T4), then `compare_reference.py --gates Q-T2,Q-T3,Q-T5 --drift-vs v1`. Switches: `MUSE_Q4_PREV_DUMP=<earlier parity dump>` compares the new dump bit for bit (`same-as-previous.txt`); `MUSE_Q4_DIAG=q8k,fa16,both` adds diagnostic parity runs that emulate llama.cpp's Q8_K activation rounding and its binary16 flash-attention accumulator (`report-<d>.json`, information only); `MUSE_Q4_SKIP_K2=1` and `MUSE_Q4_DIAG_ONLY=1` skip parts. `tools/compare_taps_three_way.py` compares the dump, the q4v1 taps and the v1 taps at the shared layers. K2 tells kernels from graph; on a parity failure bisect with the probe (`--taps all --logits all`) against the q4v1 taps. At most two fix rounds, then the relaxed-gate rule, or the Q8_0 fallback if K2 is what fails. |
| `muse-q4-speed` | `muse-q4-speed.sh` | 900 | 22 | no drafter: 128 greedy tokens after a 6-token prompt on the default (GEMV) decode route and again with `--gemv 0` (the greedy ids must be equal: `route-compare.txt`, else rc 5), prefill of 512 ids with the grouped launch and with `--grouped 0`, peak GTT (`gtt_peak.txt`). `MUSE_Q4_WITH_BENCH=1` adds the drafter table of `gpu.dflash --bench`. Rerun alone when the kit wrote `overlap`. |
| `muse-q4-dflash` | `muse-q4-dflash.sh` | 1800 | 22 | `gpu.dflash`: D1 at maxima 4 and 15, D2 (`MUSE_Q4_BENCH_ONLY=1` skips them); then `--bench`: prose and tool-calling prompts at maxima 0, 3, 4, 8, 15 (tokens/s, rounds, drafted, accepted). If D2 is below 4, rerun with `MUSE_Q4_EMBED=normed` in the `env`; if that passes, make the normed row the default in `HipDrafterOptions`. One fix round. If D1 fails after it, ship without the drafter (`drafting` stays empty). |
| `muse-q4-serve` | `muse-q4-serve.sh` | 1200 | 26 | `gufo serve llm` from the SDK-route install (`MUSE_MODULES=<M>`): `serving_check.py` with draft 0, then 4 and 15 with `--compare-with` the draft-0 receipt (equal greedy text), `bench_decode.py`, `gufo prompt` once. `serving_check.py` also sends one request at reasoning effort "low" and one at "high". |
| `muse-q4-vision` | `muse-q4-vision.sh` | 900 | 26 | only if steps 3 to 6 passed and 25 lane minutes remain: `gpu.q4_vision` stage A (features against the official tower) and stage B (V-Q; reported as not run when the capture has no image case, as q4v1 has none), then one image request through the served path when `MUSE_MODULES` is given, the question before the image as in llama.cpp's capture, compared with `image_llama.json` as text (`vq-text.json`). One fix round; else the quantized model ships text-only and the catalogue's `image_input` stays as it was. |

Exit 3 means a precondition is missing (nothing ran); 4 means a test skipped
itself (also nothing ran); neither is a pass. Order of the unit: restage and
rebuild, CPU tests, then the six steps as listed (steps 2 to 7 of the plan).
Warm the weights outside the lane first (`cat $GGUFDIR/*.gguf > /dev/null`).

The payloads exit nonzero if any part failed, and keep every log in the kit
output directory (`ctest-*.log`, `gates.log`, `bench.log`, `serving-d*/receipt.json`,
`compare.log` and `report.json`).

### Serve and bench by hand

```sh
M=<store dir printed by sdk-install.sh>
HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store $GUFO serve llm --model $GGUFDIR --sessions 1 \
  --muse-tokenizer $MODEL --muse-draft-max 4 --muse-ctx 8192
python3 -I tools/serving_check.py --gufo-bin $GUFO --extensions-dir $M/store --model-dir $GGUFDIR \
  --tokenizer-dir $MODEL --draft-model $GGUFDIR/dflash-kquant.gguf --model muse-glimmer-30b-ud-q4-k-xl \
  --draft-max 15 --out <new dir>
python3 -I tools/bench_decode.py --prompts <file> --out <new dir> --gufo-bin $GUFO --extensions-dir $M/store \
  --model-dir $GGUFDIR --tokenizer-dir $MODEL --draft-model $GGUFDIR/dflash-kquant.gguf --draft-maxes 0,3,4,8,15
```

### Restage after a fix

Edit in the checkout, commit, then repeat the `rsync`, the `staged-head.txt`
line and the payload copy; the build directory is a sibling, so only changed
files recompile. Rerun `cpu-tests.sh` before any device step, and the failed
step alone (its output directory is new each time).

### Other model files

UD-Q6_K_XL has its own model id and kit payloads: section 9 ("UD-Q6_K_XL").

## 9. UD-Q6_K_XL: the ladder (release 0.3.1, branch `q2/ladder`, unit `muse-q2-ladder`)

Every step below ran on the device for release 0.3.1 (kit directories in
docs/STATUS.md, "Device round (unit U1, release 0.3.1)"). Model ids:
`muse-glimmer-30b-ud-q4-k-xl` and `muse-glimmer-30b-ud-q6-k-xl` (provider
`muse_glimmer_gguf`). The id a loaded
file is served under follows from its tensor types (`ModelIdFor` in
`gguf/components.cpp`).

### Files and variables

Weights directories in the library (never written or linked into):
`gufoext-muse-glimmer-30b-unsloth-q4` (main file, `dflash-kquant.gguf`,
`mmproj-kquant.gguf`) and `-q6` (the one main file). The tests read

| Variable | Meaning |
| --- | --- |
| `GUFO_MUSE_GLIMMER_GGUF_FILE` | the main GGUF (either file) |
| `GUFO_MUSE_GLIMMER_DFLASH` | the drafter, `dflash-kquant.gguf` (the same file for both) |
| `GUFO_MUSE_GLIMMER_MMPROJ` | the projector, `mmproj-kquant.gguf` |
| `GUFO_MUSE_GLIMMER_GGUF` | the 0.3.0 directory variable, still honoured |
| `GUFO_MUSE_GLIMMER_Q4_REFERENCE` or `--ref-dir` | the llama.cpp capture of the same file (`q4v1`, `q6v1`); `gpu.q4_parity` and `gpu.dflash` take `--ref-dir` |

A file variable wins over the directory variable. Without a drafter or projector
variable they are looked up in the directory variable, then beside the main file.

### Build and CPU tests with each file

```sh
W=<work root> NAME=muse-q2-ladder sh tools/dev/build.sh                # under build.lock
for q in q4 q6; do
  W=<work root> NAME=muse-q2-ladder \
  GUFO_MUSE_GLIMMER_GGUF_FILE=<LIB>/gufoext-muse-glimmer-30b-unsloth-$q/Muse-Glimmer-30B-UD-${q^^}_K_XL.gguf \
  GUFO_MUSE_GLIMMER_DFLASH=<LIB>/gufoext-muse-glimmer-30b-unsloth-q4/dflash-kquant.gguf \
  sh tools/dev/cpu-tests.sh -R '^muse_glimmer\.(gguf_files_real|gguf_kquant_cpu_real|dflash_plan_real)$' -V   # under ref.lock
done
W=<work root> NAME=muse-q2-ladder sh tools/dev/sdk-install.sh        # prints the store dir
```

### Kit jobs (`QUANT=q4|q6` in the `env`, with `MUSE_LIBRARY=<LIB>`)

Payloads share `_q2.inc`. Order of the unit: kernels, parity (q6), ladder (q6, then q4 if wanted; idle host; rerun a
job that has `overlap`), serve (q6), then filing.

| Step | Payload | max_s | need_GiB (q4/q6) | What it does and decides |
| --- | --- | ---: | --- | --- |
| `muse-q2-kernels` | `muse-q2-kernels.sh` | 900 | 4 | `gpu.q4_kernels` on the file: K2 (rel L2 <= 1e-5) for every (type, shape) class in the sixteen-row route, and grouped and GEMV bits equal to the single launches (and GEMV K2). The plan names 22/28/32; the test loads one tensor at a time (under 1 GB of device memory), so the real peak is declared (Deviations in the plan). |
| `muse-q2-parity` | `muse-q2-parity.sh` | 2400 | 22 / 32 | load smoke; `gpu.q4_parity --ref-dir <REF>`; `compare_reference.py --gates L-T2,L-T3` (L-T2: 100% where llama.cpp's margin >= 1.0 and >= 97% overall; L-T3: 32 greedy ids, identical or the first difference at llama.cpp margin < 0.5); the residual distance (L-T5) and the drift against v1 reported, not gated; D1 (`gpu.dflash --ref-dir <REF>`, `--d2 report` for q6). Needs `$REF/DONE` (package M2 made `q6v1`). |
| `muse-q2-ladder` | `muse-q2-ladder.sh` | 1500 | 22 / 32 | load time; decode tokens/s without the drafter (128 greedy tokens, single-row GEMV); prefill at 512 tokens; `gpu.dflash --bench` (prose and tool turn at maxima 0, 3, 4, 8, 15); peak GTT. `python3 -I tools/ladder_table.py --q4 <dir> --q6 <dir>` builds the markdown table with the article's llama.cpp decode figures (11.65 / 7.30, in the order q4, q6) beside. |
| `muse-q2-serve` | `muse-q2-serve.sh` | 1800 | 27 / 33 (37 with an image) | `gufo serve llm` from the SDK-route install (`MUSE_MODULES=<store dir>`): `serving_check.py` with the drafter off, then at the maxima of `MUSE_Q2_DRAFTS` (default `4`) against the undrafted texts; `gufo prompt` once; `MUSE_Q2_SERVE_BENCH=1` and `MUSE_IMAGE=<png>` add the bench and an image request. |
| `muse-q2-url-smoke` | `muse-q2-url-smoke.sh` | 900 | 22 / 32 | serve from the module installed by URL from the tagged public commit (`MUSE_MODULES=<dir>`), drafter at 4, `serving_check.py`. |

Launch each as in section 2, in the background. Exit 3 means a precondition is
missing, 4 a skipped test; neither is a pass. Warm the weights outside the lane
(`cat <file> > /dev/null`).

### Tools

- `tools/gguf_types.py FILE`: the tensor-type table of a file from its header (`docs/artifacts/gguf-types-q{4,5,6}.md`).
- `tools/compare_reference.py --gates L-T2,L-T3`: the llama.cpp gates; `tools/test_compare_reference.py` checks the rules on synthetic captures.
- `tools/ladder_table.py`: the ladder table (above).
- `serving_check.py` and `bench_decode.py` take `--mmproj FILE` (`--muse-mmproj`): the q6 directory holds no projector.

## 9a. Bisect of the distance to llama.cpp (package M6, branch `q2/bisect`)

Question: is the device-to-llama.cpp residual distance that grows after layer 13 (worst 0.247) this
engine, llama.cpp's CPU arithmetic, or the file? A neutral exact run of the llama.cpp graph decides
(`docs/QUALITY.md`, "Bisect"). Stage the tree as `$W/muse-q2-bisect` and build it in
`$W/muse-q2-bisect.build` as in section 1 (`NAME=muse-q2-bisect`); the new CPU-only targets are
`muse_glimmer_exact_layers` (test-only) and, in the llama.cpp build tree, `llama_capture_layers`
(built by the payload). Copy the three payloads to `<kit>/payloads`.

| Step | Payload | max_s | need_GiB | What it does |
| --- | --- | --- | --- | --- |
| `muse-q2-bisect-exact` | `muse-q2-bisect-exact.sh` | 3300 | 8 | `# lane: cpu`. The exact CPU run, one layer at a time (a layer dequantized, every row of every case run through it in FP64 accumulation, freed), cases `system` and `factual` (`MUSE_BISECT_CASES`). Cut to the first case if the run passes 2,400 s (`cut.txt`, `exact.DONE`). Writes `$W/muse-q4.ref/q4layers/exact.safetensors` and `exact.DONE`. |
| `muse-q2-bisect-llama` | `muse-q2-bisect-llama.sh` | 2700 | 8 | `# lane: cpu`. llama.cpp b11719 CPU, `l_out` of all 52 layers at every position for the same ids: `llama.safetensors` (f16 K/V, as q4v1) and `llama-kvf32.safetensors`, plus `llama.DONE`. |
| `muse-q2-bisect` | `muse-q2-bisect.sh` | 900 | 22 | Device half (hardware round): the probe with `--taps all` and the one-layer replays on the exact residuals, then `tools/bisect_layers.py` per row set; prints the verdict. |

Launch the CPU steps as in section 8 with `env LANE=cpu WAIT=3600` (two CPU jobs may run at once; they wait for
a slot). Score by hand, on any host with numpy:

    python3 -I tools/bisect_layers.py --exact q4layers/exact.safetensors --llama q4layers/llama.safetensors \
        --bf16 <v1 capture dir> --prior-three-way docs/artifacts/q4-taps-three-way.json [--device dump.safetensors]
    python3 -I tools/bisect_layers.py --selftest

Tiny check (CPU): `muse_glimmer.exact_layers_tiny` runs the layer-at-a-time tool on the tiny GGUF and compares every layer's
residual with the fixture capture at 1e-5.


## 10. Release 0.4.0: the integrated branch `q2-int` (unit `muse-q2-speed`)

Everything the hardware unit needs, from a checkout of branch `q2-int`. These are the steps the 0.4.0 device round
ran (results: `docs/QUALITY.md`, "Release 0.4.0"). Placeholders as above; `LIB` holds `gufoext-muse-glimmer-30b`
(official files, tokenizer), `gufoext-muse-glimmer-30b-unsloth-q4` and `-q6` (staged on the compute host's local
disk; read in place, never copied into a weights directory). Captures: `$W/muse-q4.ref/{q4v1,q6v1,q4layers,img}`.

### Staging paths

| What | Path |
| --- | --- |
| staged source (no `.git`) | `$W/muse-q2-int` (and `staged-head.txt` beside the sources) |
| build directory | `$W/muse-q2-int.build` |
| Rust crates | `$W/muse-glimmer-gufo-extension.cargo-home` (pass `MUSE_CARGO_HOME`) |
| SDK-route store | `$W/muse-q2-int.modules-<epoch>` (holds `home/` and `store/`; printed by `sdk-install.sh`) |
| payloads | copy `tools/dev/payloads/{_q2.inc,muse-q2-*.sh}` to `<kit>/payloads/` |

### Build commands

```sh
ssh HOST "test ! -e $W/gpu-kit/STOP"
rsync -a --delete --exclude .git/ SRC/ HOST:$W/muse-q2-int/
git -C SRC rev-parse HEAD | ssh HOST "cat > $W/muse-q2-int/staged-head.txt"
ssh HOST "env W=$W NAME=muse-q2-int MUSE_CARGO_HOME=$W/muse-glimmer-gufo-extension.cargo-home \
  sh $W/muse-q2-int/tools/dev/build.sh"                       # build.lock, -j24, MemoryMax 32G
for q in q4 q6; do                                             # ref.lock, runtime-test, no GPU visible
  ssh HOST "env W=$W NAME=muse-q2-int GUFO_MUSE_GLIMMER_GGUF_FILE=$LIB/gufoext-muse-glimmer-30b-unsloth-$q/Muse-Glimmer-30B-UD-${q^^}_K_XL.gguf \
    GUFO_MUSE_GLIMMER_DFLASH=$LIB/gufoext-muse-glimmer-30b-unsloth-q4/dflash-kquant.gguf \
    GUFO_MUSE_GLIMMER_MMPROJ=$LIB/gufoext-muse-glimmer-30b-unsloth-q4/mmproj-kquant.gguf \
    GUFO_MUSE_GLIMMER_MODEL=$LIB/gufoext-muse-glimmer-30b \
    sh $W/muse-q2-int/tools/dev/cpu-tests.sh"
done
ssh HOST "env W=$W NAME=muse-q2-int MUSE_CARGO_HOME=... sh $W/muse-q2-int/tools/dev/sdk-install.sh"   # prints the store
```

### Payloads, in the order of the unit (launch each as in section 2, in the background; `QUANT=q4|q6` and
`MUSE_LIBRARY=<LIB>` in the `env`; exit 3 = a precondition is missing, 4 = a test skipped; neither is a pass)

| # | Step | Payload | max_s | need_GiB (q4 / q6) | Decides |
| --- | --- | --- | ---: | --- | --- |
| S1, S2 | `muse-q2-narrow` | `muse-q2-narrow.sh` | 1800 | 22 / 32 | K2 and "narrow bits same" per class and width; tiny G-inv with `narrow_rows` on; the round profile (`--bench --profile --narrow both`), the served loop, adaptive drafting. Flips `kNarrowRowsDefault` by the rule in QUALITY |
| S2 | `muse-q2-kernels` | `muse-q2-kernels.sh` | 900 | 4 | K2, grouped, GEMV and narrow bits on each file |
| S3 | `muse-q2-parity` | `muse-q2-parity.sh` | 2400 | 22 / 32 | L-T2, L-T3, L-T5 (reported), D1; `MUSE_Q2_NARROW=both` repeats D1 with narrow on; with `$W/muse-q4.ref/<q>layers/exact.DONE` present, the device residual of every layer against the exact CPU run (rule G of the bisect, `tools/device_exact.py`). `MUSE_Q2_D1_ONLY=1` runs D1 alone (`MUSE_Q2_ADAPTIVE=1` adds D1 and the bench with adaptive drafting) |
| S4 | `muse-q2-prefill` | `muse-q2-prefill.sh` | 1500 | 22 / 32 (+0.74 GB with fast) | F-1 to F-4, prefill at 512 and 1,925 both routes, `--fast-chunk 2048` once, per-stage profile. `MUSE_Q2_PREFILL_OUTPUT=bf16` runs only the probe with BF16 product output, by stage |
| S5 | `muse-q2-agent` | `muse-q2-agent.sh` | 1800 | 28 / 38 | R-1 (engine and served), time to first token of turns 1 and 2, `MUSE_Q2_AGENT_SETTINGS` (`exact:0 exact:15`) |
| S6 | `muse-q2-ladder` | `muse-q2-ladder.sh` | 1500 | 22 / 32 | the ladder row of each file (idle host; rerun a job that has `overlap`); `MUSE_Q2_NARROW=on` measures the shipped route (`gpu.dflash --bench` defaults to narrow off); `tools/ladder_table.py` builds the table |
| S7 | `muse-q2-bisect` | `muse-q2-bisect.sh` | 900 | 22 | device half of the bisect (needs `q4layers/exact.DONE` and `llama.DONE`, already on the host) |
| S7 | `muse-q2-vision` | `muse-q2-vision.sh` (cpu lane, done) | 900 | 8 | the llama.cpp image capture exists; run `gpu.q4_vision --pixels ... --dump-features` then `tools/compare_image_features.py` (V-L) |
| S8 | `muse-q2-serve` | `muse-q2-serve.sh` | 1800 | 27 / 37 | serving checks of the two ids, drafter off and at 4 (`MUSE_Q2_SERVE_BENCH=1` adds the served bench, `MUSE_IMAGE` an image request) |
| filing | `muse-q2-url-smoke` | `muse-q2-url-smoke.sh` | 900 | 22 / 32 | by-URL install, one drafted request |
| CPU lane | `muse-q2-ref` (q6), `muse-q2-bisect-exact`, `muse-q2-bisect-llama` | | 5400 / 3300 / 2700 | 8 | already run; outputs under `$W/muse-q4.ref` |

The kernels step declares 4 GiB (one tensor on the device at a time), not the plan's 22/32. The figures in the
`need_GiB` column are claims plus margin, not measurements.
