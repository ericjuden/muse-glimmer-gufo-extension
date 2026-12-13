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

P4 deviations: loading uses Gufo's `WeightUpload` (bounded, unmapped)
instead of a hand-written `pread` loop. "Incremental equals full" is a gate
(1-token and 5-token appends pass the same 2x error gate as the full append),
not bitwise equality, because hipBLASLt may choose different kernels per row
count. Truncate followed by re-append is bitwise. After `Truncate(n <
Length())`, logits throw until the next `Append`. `HeadReadout` rounds its FP32
rows to BF16 first.
