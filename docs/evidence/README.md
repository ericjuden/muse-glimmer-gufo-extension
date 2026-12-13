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

Reproduce with `docs/RECIPES.md`, section 1.
| `ctest-lens-fix1.log`, `sdk-install-lens-fix1.log` | the lens branch after fix round 1: CPU tests 15 of 15, SDK-route install of 0.2.0 |
| `device/lens-tiny.log` | `muse_glimmer.gpu.lens_tiny` (kit `out/muse-lens-tiny-20261213T022953Z`) |
| `device/lens-parity-run1.log`, `device/lens-serve-run1.log`, `device/lens-u2-job-run1.log` | L1 run 1 (failed, 0.912) and the served path before the fix (kit `out/muse-lens-u2-20261213T034234Z`) |
| `device/lens-parity.log`, `device/lens-serve.log`, `device/lens-u2-job.log` | L1 run 2 (passed, 0.973) and the served path after the fix (kit `out/muse-lens-u2-20261213T040239Z`) |

