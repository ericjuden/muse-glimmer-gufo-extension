# Evidence logs

Logs from the integration run on the compute host (CPU side only; nothing here
touched a GPU). Host paths are replaced: `<work>` (work root), `<library>`
(weights library), `<nix-store>`, `<home>`, `<user>`, `<uid>`, `<host>`.

| File | What |
| --- | --- |
| `build-main.log`, `build-main-cold-summary.txt` | in-tree build of all 14 manifest targets (final tree, and the cold build before formatting) |
| `ctest-main.log` | `ctest -L cpu -R '^muse_glimmer\.'`, one run, model directory given: 11 of 11 passed |
| `ctest-main-no-model.log` | the same without a model directory: 10 passed, `weight_map_real` skipped |
| `sdk-install-main.log`, `diagnose-main.json` | SDK-route `gufo extension install` into an empty store and empty HOME, no GPU visible; the provider is listed as available |
| `lint-main.log`, `format-main.log` | `tools/dev/check.sh lint`; `clang-format --dry-run --Werror` over every C++ file |

Reproduce with `docs/RECIPES.md`, section 1.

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

JSON records with a schema id are under `docs/artifacts/`: `reference-v1.json`
(the capture), `parity-report.json`, `bisect-taps.json`, `t5-fp32.json` (T5-fp32
and V2-fp32), `fp32-taps-meta.json`, `fp32-image-meta.json`,
`serving-receipt.json`.

