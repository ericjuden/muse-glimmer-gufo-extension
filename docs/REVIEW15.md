# Reviewing Muse Glimmer 1.5

## What was reviewed

The registry [approved the source through 0.4.0](https://github.com/gufo-org/gufo-extension/pull/92#pullrequestreview-6333808556)
and [reviewed and approved the 0.4.1 diff](https://github.com/gufo-org/gufo-extension/pull/113#pullrequestreview-6402156050).
Those approvals cover the earlier releases. Version 0.5.0 adds model
support and kernels that need their own review.

On 19 December 2026, 32 of 34 [registry PRs](https://github.com/gufo-org/gufo-extension/pulls?q=is%3Apr+author%3Amecattaf)
through #114 had merged. Of those, 29 recorded an explicit maintainer
approval. In [Gufo core](https://github.com/gufo-org/gufo/pulls?q=is%3Apr+author%3Amecattaf)
through #2195, 14 of 17 had merged and one recorded an explicit approval.
Both searches use the same author filter. Only human reviews marked
`APPROVED` count as approvals. For example, a core maintainer
[requested interface changes](https://github.com/gufo-org/gufo/pull/1869#issuecomment-7599284685)
and later [approved the revised PR](https://github.com/gufo-org/gufo/pull/1869#pullrequestreview-6319695046).
The [diarization review](https://github.com/gufo-org/gufo-extension/pull/69#pullrequestreview-6402469863)
requested a registry update. The [follow-up](https://github.com/gufo-org/gufo-extension/pull/69#issuecomment-7835788240)
documents the update and passing automated checks. That PR was still open.

## Check every consumer of a shared setting

Two earlier reviews illustrate how a change can miss another caller.
[Gufo #1870](https://github.com/gufo-org/gufo/pull/1870#issuecomment-7674688338)
identified the realtime WebSocket path as a second consumer of the upload
sample rate. [Gufo #2129](https://github.com/gufo-org/gufo/pull/2129#issuecomment-7812166912)
called out speculative, constrained and batched generation.

Here the same spelling of a flag can reach the model in different ways.
The server forwarded an explicit request to turn drafting off, while
the CLI collapsed it into the default. [Gufo #2191](https://github.com/gufo-org/gufo/pull/2191)
tests prompt, chat and bench separately. It also checks the driver and
CPU paths. The extension's [session tests](../tests/gguf_session_test.cpp)
cover disabled drafting with an ambiguous or missing assistant. The
[reasoning fix](https://github.com/gufo-org/gufo/pull/2190) checks
the values forwarded by both chat and prompt. For 1.5 chat completions,
exercise both ordinary selection and speculative decoding with streaming
on and off. A successful CLI invocation alone cannot verify the HTTP
response fields.

## What to check in 0.5.0

- **Build and source.** [The manifest](../extension.json) bounds the
  Gufo API to 0.3.111–0.3.117 and declares HIP, hipBLAS, hipBLASLt,
  Cargo and Rust. [Build with the host's SDK](BUILD15.md). Prepare
  crates with `cargo fetch --locked` before the [frozen tokenizer build](../src/muse_glimmer/tokenizer-rs/CMakeLists.txt).
  The [vendored kernel notes](../third_party/gufo-qwen-kernels/README.md)
  now document the image provider's use of the CPU dequantizer.
  The reviewed `s_waitcnt` instruction remains in `SyncKQuantTile` for
  shared-memory synchronization.
- **Model selection.** Compare [pinned files and hashes](../models.lock.json)
  with [component discovery](../src/muse_glimmer/gguf/components.cpp).
  Check the served ID after renaming a target. Both INT4 targets have
  418 Q4_K matrices, so their embedded names distinguish them.
  The manifest declares the fallback ID `muse-glimmer-30b-gguf`.
  Use the [matching assistant and projector](UNSLOTH.md#files) for each
  Unsloth target, including the nested Q8_0 drafter.
- **Options.** The [runner](../src/muse_glimmer/runner.cpp) uses exact
  prefill. The former undeclared `--muse-prefill` option is gone.
  Use `--muse-draft-max 0` for the undrafted control on all supported
  hosts. DFlash-2 is available for the 1.5 GGUF profiles.
  `--muse-w4a8` requires a verified 1.5 INT4 target. Video and native
  tool calls remain unsupported.
- **Recovery.** Following [feedback about malformed requests](https://github.com/gufo-org/gufo-extension/pull/70#pullrequestreview-6402470082),
  [the image test](../tests/vision/image_test.cpp) checks that oversized
  prompts leave the vision tower unloaded and a valid request succeeds
  after corrupt image bytes on the same hook.

With the [in-tree build](BUILD15.md) configured, run these CPU checks
without downloading models.

```sh
cmake --build "$B" --target muse_glimmer_image_test muse_glimmer_gguf_files_test \
  muse_glimmer_gguf_session_test muse_glimmer_session_reuse_test
ctest --test-dir "$B" --output-on-failure \
  -R '^muse_glimmer\.(image|gguf_files|gguf_session|session_reuse)$'
```

For device testing, compare [projection output bits](W4A8.md#verification)
and [drafted versus undrafted token IDs](DFLASH2.md). Evaluate
[answer quality](QUALITY15.md) separately from [throughput](STRIX-HALO.md).
