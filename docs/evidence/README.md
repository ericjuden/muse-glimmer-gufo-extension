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
