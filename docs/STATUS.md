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

`muse_glimmer.reference_tiny` on compute-host (CPU, runtime-test, no GPU visible), measured:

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
