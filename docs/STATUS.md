# Status

Labels: written / compiled / cpu-tested / measured / assumed. Nothing here is
measured on a device yet. "cpu-tested" below was run on the compute host on the
CPU (HIP and ROCm devices hidden) at the commit named in the results file.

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

P5 acceptance (compute-host, build and ref/build locks, GPU hidden): in-tree build of all five
targets ok; `muse_glimmer.session` passed (with `config` and `weight_map`; `weight_map_real` skipped);
SDK-route `gufo extension install` into an empty store and HOME built the module and
`gufo diagnose --section extensions --json` lists provider `muse_glimmer` as available.
