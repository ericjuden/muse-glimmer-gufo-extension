# Unsloth Muse Glimmer 1.5 on Strix Halo

Start with `muse-glimmer-1.5-30b-ud-q4-k-xl` for the trained INT4 weights
and their DFlash-2 assistant. Choose `muse-glimmer-1.5-30b-q8-0` to try
8-bit weights derived from the BF16 model and its BF16 assistant.
Q8_0 needs about 1.86 times as many bytes for the target and drafter
weights. That matters for decode on a shared-memory GPU. Compare
[measured speeds on Strix Halo](STRIX-HALO.md) with the same prompt and
draft maximum.

## Files

The [pinned Unsloth release](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/1491ead86f7115fd71108463163dbe4382e749d1)
contains multiple drafters. The [lock file](../models.lock.json) records
the exact path, byte count and SHA-256 for each component. Both profiles
use the [Meta 1.5 tokenizer](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa).

| Component | UD-Q4_K_XL | Q8_0 |
| --- | --- | --- |
| Target | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | `Muse-Glimmer-1.5-30B-Q8_0.gguf` |
| DFlash-2 | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` |
| Image projector | `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` |
| Three GGUFs on disk | 17.91 GiB | 32.25 GiB |
| Target + drafter tensor bytes | 17,544,051,712 | 32,546,284,544 |
| Planned device memory for text, 8,192 positions | 16.97 GiB | 30.94 GiB |

The [target](../src/muse_glimmer/gguf/gguf_plan.cpp) and
[drafter](../src/muse_glimmer/draft/hip/drafter_plan.cpp) plans include
the FP16 KV cache and FP32 scratch. Allow additional memory for vision,
the runtime and the system.

After `gufo model install`, pass the installed ID to `--model`. The
[runner](RUNNER.md#components-and-options) looks for `tokenizer.json`
and `tokenizer_config.json` together beside the target, then in the
installed `tokenizer/` subdirectory. Use `--muse-tokenizer` for a separate
directory.

When several local targets share a directory, pass the target
file to `--model`. Gufo prefers the companion filenames above. For the
Q8_0 drafter it checks the published `dflash/` path first and accepts
the same name beside the target. For renamed companions it looks for
a single matching GGUF header beside the target. Explicit paths take
precedence. This example selects all three Q8_0 files.

```sh
dir=/models/Unsloth
export GUFO_MUSE_GLIMMER_GGUF_FILE="$dir/Muse-Glimmer-1.5-30B-Q8_0.gguf"
export GUFO_MUSE_GLIMMER_DFLASH="$dir/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
export GUFO_MUSE_GLIMMER_MMPROJ="$dir/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
export GUFO_MUSE_GLIMMER_TOKENIZER=/models/tokenizer
gufo prompt --model "$GUFO_MUSE_GLIMMER_GGUF_FILE" \
  --muse-dflash "$GUFO_MUSE_GLIMMER_DFLASH" \
  --muse-mmproj "$GUFO_MUSE_GLIMMER_MMPROJ" \
  --muse-tokenizer "$GUFO_MUSE_GLIMMER_TOKENIZER" \
  --muse-draft-max 3 -p "What is the capital of Australia?"
```

## How the weights differ

**UD-Q4_K_XL** keeps the trained 4-bit codes. For a group of 256
weights, [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf)
computes `(code + offset) * scale`. The two Q4_K exports approximate that
with `d * sc * code - dmin * m`. Unsloth searches both products so
that more reconstructed weights round to the same BF16 values. Some
blocks use a common scale multiplier other than one.

[Unsloth's INT4 comparison](https://unsloth.ai/docs/models/muse-glimmer#int4-qat-analysis)
reports 99.90% exact target weight agreement for UD and 96.59% for
Meta's GGUF. The drafter comparison was 99.92% and 77.57%. The impact on
predictions was much smaller. With BF16 matrix multiplies on 27 text
chunks, top-1 agreement was 99.31% and 99.29%. The difference in mean
KL divergence (0.00231 and 0.00247) was within about one standard error.
Our [independent sample](QAT.md) also found higher BF16 agreement
for UD on the target and drafter. Before rounding to BF16, Meta's target
had the smaller FP32 relative L2 error. Gufo's default projections
accumulate in FP32.

We also compared every FP32 normalization tensor by name in the two
INT4 GGUF targets. All 1,404,416 entries across 313 tensors matched
bitwise. The learned block norms agree with the
[converter's](../tools/convert_int4.py) ties-to-even BF16 rounding of
`1 + weight`. The output norm uses the original weight.

**Q8_0** stores a binary16 scale and 32 signed byte codes in each
34-byte block. Gufo multiplies the decoded weights by FP32 activations.
The [dynamic INT8 activation option](W4A8.md) requires a Q4_K target.
[Unsloth's Q8_0 comparison](https://unsloth.ai/docs/models/muse-glimmer#gguf-kld-benchmarks)
reports 98.60% top-1 agreement with the original BF16 model. The INT4
comparison uses the trained INT4 checkpoint as its reference. The two
percentages cannot rank task accuracy across these models.

## Check a pair

Both target files contain 418 packed matrices and 313 FP32 vectors.
The UD drafter uses 36 Q4_K matrices and 13 BF16 projections and
codebooks. The Q8_0 drafter uses Q8_0 for all 49, including the two
selector codebooks. Both keep 32 FP32 tensors. The binder accepts
trailing singleton axes in the Q8_0 drafter and checks every logical
dimension and byte count.

With the test executables on PATH and the four variables above, run
these checks from the extension checkout.

```sh
muse_glimmer_dflash_files_test --real
muse_glimmer_dflash_plan_test --real
muse_glimmer_mmproj_map_test inspect "$GUFO_MUSE_GLIMMER_MMPROJ"
export GUFO_MUSE_GLIMMER_DRAFT_PROMPTS=tools/reference/prompts_draft.json
muse_glimmer_gpu_dflash_test --bench --narrow on --loop served \
  --bench-case toolcall --bench-max 15
```

The projector check passed for both files. It validated geometry and
tensor types and decoded all 27,262,976 final projection weights to
finite values. This check does not evaluate image quality. The UD
projector uses 200 Q4_1, 100 Q8_0, three BF16 and 507 FP32 tensors.
The Q8_0 projector uses 303 Q8_0 and 507 FP32 tensors. For the greedy
verification protocol and separate prefill timings see [DFlash-2](DFLASH2.md).

On Q8_0, try maxima 3, 7 and 15. Including the anchor, these use all
4, 8 and 16 rows of the corresponding verification kernels. A maximum
of 4 already incurs the 8-row cost and 8 incurs the 16-row cost.
Q4_K has additional 5- and 9-row kernels.
