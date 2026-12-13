# Model contracts: the Muse-Glimmer text graph as implemented

Own work (MIT). Specification: transformers 5.17.0
`models/muse_glimmer/modeling_muse_glimmer.py` (line numbers below refer to it)
and `masking_utils.py`. Implemented by `src/muse_glimmer/reference.cpp` (test
only, FP32, scalar) and checked against `tests/fixtures/tiny/capture_fp32.safetensors`
(test `muse_glimmer.reference_tiny`). The device engine must reproduce the same
graph; the reference is the arbiter for semantics, the real-weights capture for
precision.

Evidence labels: **measured** = observed by running transformers or the
reference on the compute host; **read** = taken from the modeling file.

## Graph (per token position; `x` is the residual stream, width hidden)

1. **Input row.** `embed_tokens[id]` (`MuseGlimmerTextNormedEmbedding`, :438-446),
   then a weightless RMS norm `x * (mean(x^2) + eps)^-0.5`, eps = `rms_norm_eps`
   (1e-5), computed in FP32 (:102-120). There is no embedding scale factor.
2. **Layer l** (`MuseGlimmerTextDecoderLayer`, :373-417):
   `x = x + post_attn_norm(attn(input_norm(x)))`, then
   `x = x + post_ff_norm(mlp(pre_ff_norm(x)))`.
   All four are centered norms (:123-140): `x * rsqrt(mean(x^2) + eps) * (1 + w)`
   in FP32 (`w` is the stored weight; zero weight means plain norm).
   eps is `rms_norm_eps` (1e-5) for `input_layernorm` and
   `pre_feedforward_layernorm`, and `post_norm_eps` (1e-8) for
   `post_attention_layernorm` and `post_feedforward_layernorm` (:380-383).
3. **Attention** (:286-370), on `h = input_norm(x)`:
   `q = h Wq^T` (heads x head_dim), `k = h Wk^T`, `v = h Wv^T` (kv_heads x
   head_dim), no bias. Per head, over head_dim: `q = qk_norm(q) * qk_scale_factor`,
   `k = qk_norm(k)`, where `qk_norm` is the weightless RMS norm with eps
   `rms_norm_eps` (:339). V is not normed. If the layer has position
   information, RoPE is applied to q and k (rotate_half convention: element i
   pairs with i + head_dim/2; angle `pos * theta^(-2i/head_dim)`; cos/sin in
   FP32; `theta = rope_parameters.rope_theta`). K/V are cached after norm and
   RoPE. Scores are `q.k * head_dim^-0.5` (:301, :269), masked, softmax in FP32.
   Head `h` reads KV head `h / (heads / kv_heads)` (`repeat_kv`).
   The attention output (heads x head_dim) is multiplied elementwise by
   `sigmoid(h Wgate^T)` (gate_proj of the same normed input, width heads x
   head_dim) **before** `o_proj` (:361-363). The post-attention norm is applied
   to the `o_proj` output.
4. **Position information.** `layer_rope_theta[l] != 0` decides whether the
   layer receives `position_embeddings` (:529-531); a zero entry gives `None`
   and the attention applies no RoPE and no other position term (NoPE). The
   rotation itself always uses the single `rope_parameters.rope_theta`; the
   per-layer list only gates (every non-zero entry equals it in the released
   model). Layers where `(layers - 1 - i) % 4 == 0` are full attention and NoPE,
   the others sliding with RoPE.
5. **MLP** (:143-156): `down(silu(gate(y)) * up(y))`, `y = pre_ff_norm(x)`.
6. **Head.** Final norm `x * (mean(x^2) + rms_norm_eps)^-0.5 * w` (plain `w`,
   not `1 + w`: it is `MuseGlimmerRMSNorm` with scale, :467), untied `lm_head`,
   then `logits * output_multiplier / softcap`, `tanh`, `* softcap` (`ForConditionalGeneration.forward`,
   softcap = `final_logit_softcapping` = 20). The multiplier is applied before the cap.

## Embedding overrides (image features)

In `MuseGlimmerModel.forward` (:1015-1030) `inputs_embeds` comes from
`get_input_embeddings()`, which is the normed embedding, so the embedding norm
has already been applied. Image (and video) features are scattered into
`inputs_embeds` with `masked_scatter` **afterwards**: the feature rows replace
the placeholder rows as they are and do **not** pass the embedding norm. The
placeholder token itself is embedded as id 0 and then overwritten. Features have
their own norm before they are scattered: `get_image_features` applies
`vision_projection` and then `perception_emb_norm`, a weightless RMS norm with
eps `rms_norm_eps` (:916, :939-941, read). That norm belongs to the vision
path (package P6); the engine's `EmbeddingOverride` takes the final row.
The reference inserts overrides after the embedding norm
(`ReferenceEngine::Append`, tested: an override with `EmbeddingRow(t)` equals
feeding token `t`).

## Mask boundary (measured)

`create_sliding_window_causal_mask` builds `kv_idx <= q_idx` (causal) and
`kv_idx > q_idx - sliding_window` (`sliding_window_overlay`, masking_utils.py
:93-102). So a sliding layer lets query position `q` read keys
`q - window + 1 .. q`: exactly `window` keys, **the query itself included**,
the key at `q - window` excluded. With window 8, query 20 sees keys 13..20.
Early positions (`q < window`) see everything up to themselves. Full layers see
`0 .. q`. The positions are absolute, so the rule is the same during chunked
prefill and single-token decode over a cache.

The test reads the 24 x 24 visibility matrix that transformers produced for the
window case (`mask.window` in `capture_fp32.safetensors`, generated by the
transformers function itself, not by us) and requires `AttendsTo` to equal it
at every cell. For the real model, window 2048: query 5000 sees 2953..5000.

## Tap definition

Tap `l` (0-based) is the residual stream after decoder layer `l`, i.e. after
both residual adds of that layer, before the next layer and **before** the
final norm. It equals transformers' `hidden_states[l + 1]` pre-final-norm; the
captures are taken with a forward hook on `model.language_model.layers[l]`
(output of the layer), so the final norm never contaminates tap 51 (7 in the
tiny model). The input of layer 0 (after embedding norm and overrides) is not a
tap. Rows are FP32 (the reference computes in FP32; the BF16 capture is the
rounded version of the same quantity). `TapRows::kLast` delivers the last
appended row, `kAll` every appended row in order.

## Tiny fixture (`tests/fixtures/tiny/`)

Text hidden 48, 4 heads x head_dim 8 (q width 32), 2 KV heads, MLP 96, 8 layers
`[sliding x3, full] x 2`, `layer_rope_theta [t,t,t,0] x 2`, window 8, vocab 256,
the real eps values, qk_scale_factor 3.87, output_multiplier and softcap 20.
Every parameter is random, including all norm weights and the attention gates.
Scales are chosen so each term matters: `lm_head` std 8 keeps logits near
+-50 (softcap nonlinear), `o_proj`/`down_proj` are small so the post norms see
inputs whose mean square is far below 1 (eps 1e-8 vs 1e-5 visible), embeddings
have std 3 (embedding norm visible). The model dir also holds a tiny
vision tower (2 layers, hidden 16) because transformers only builds
`MuseGlimmerForConditionalGeneration`; the text reference ignores those tensors.
Cases: `short` 12 tokens, `window` 24 tokens (longer than the window), 8 greedy
tokens each (FP32 minimum top-1/top-2 logit margin 0.096 over the greedy
steps, so greedy equality is meaningful at 1e-5 precision).
The BF16 capture has exact logit ties in greedy decoding; it is for loose
comparison only and its greedy ids are not asserted.

## Negative controls (test `muse_glimmer.reference_tiny`)

Each single change below makes the comparison with `capture_fp32` fail (worst
relative L2 over taps and logits above 1e-5; measured values are in
`docs/STATUS.md`): post-norm eps 1e-5, QK scale dropped, gate dropped, RoPE on
a no-position layer, window +1 (and, extra, -1), softcap dropped, embedding
norm dropped.

## Vision input (package P6)

Own work (MIT). The text above is package P3's (wp/cpu-reference 1237ed7);
this section is P6's. Specification: transformers 5.17.0
`models/muse_glimmer/{image_processing,processing,modeling}_muse_glimmer.py`,
`vision_utils.py`, `modeling_rope_utils.py`, and torch 2.14.1
`aten/src/ATen/native/cpu/UpSampleKernel.cpp` (all read; no code copied).
Implemented by `src/muse_glimmer/vision/` (image.cpp, plan.cpp, vision.hip)
and the test-only FP32 reference `tests/vision/vision_reference.cpp`.

### Image processor

- **Decoding.** `gufo::core::DecodeImage` (public `<gufo/ext/image.hpp>`):
  PNG, JPEG or WebP to RGB8 with EXIF orientation applied. Alpha is dropped,
  not composited, which is what the processor's `convert_to_rgb`
  (PIL `convert("RGB")`) does with RGBA; gray is replicated to three channels
  (read; checked by the `rgba_64x96` and `gray_45x45` goldens in
  `muse_glimmer.image`).
- **Resize filter (read, measured).** `processor_config.json` has
  `"resample": 1`, PIL's LANCZOS. `MuseGlimmerImageProcessor` is a
  torchvision backend, not a PIL one: with torchvision >= 0.27 on the CPU it
  resizes the uint8 tensor with torch's antialiased Lanczos-3
  (`_upsample_lanczos2d_aa`, `antialias=True`). The algorithm: separable,
  width pass first, then height, uint8 between the passes; per output pixel
  `scale = in/out`, `support = 3 * max(scale, 1)`, centre `scale * (i + 0.5)`,
  taps from `floor(centre - support + 0.5)` to `floor(centre + support + 0.5)`
  clipped to the image, weights `lanczos3((j + xmin - centre + 0.5) / max(scale, 1))`
  normalised to sum 1, then quantised to int16 with the largest precision
  whose biggest weight still fits, accumulated in int32 with a rounding bias
  and clamped to 0..255. This is **not** Pillow: Pillow's LANCZOS on the same
  inputs differs by 1 to 2 levels at 0.1 to 3 % of the samples (measured:
  `image_goldens.json`, `pillow_lanczos_mismatch`). With torchvision < 0.27
  the same processor silently resizes with BICUBIC instead; the goldens pin
  torchvision 0.29.1.
- **Size rule (read, measured).** `smart_resize(h, w, patch_size = 28,
  max_tokens = 4096)`, 28 = patch 14 x merge 2, the cap counting image tokens:
  ideal grid `(h/28, w/28)`; if its area exceeds 4096 it is scaled to area
  4096 at the same aspect ratio; the candidates are the floor/ceil
  combinations with both sides >= 1 and area <= 4096; the winner minimises
  `|gh/gw - h/w|`, ties going to the first candidate in CPython's iteration
  order of the `set` the reference builds (C++ reproduces CPython 3.13's
  tuple hash and the 8-slot set probe; checked on 6,600 sizes). The image is
  resized to `(28 gh, 28 gw)` even when that enlarges it; an image already of
  that size is not resampled.
- **Rescale and normalise.** Fused by the processor:
  `(float(u) - 127.5f) / 127.5f` per byte (mean 0.5 / rescale 1/255 and std
  0.5 / rescale, in FP32), reproduced bit for bit.
- **Patchify.** Raster order over the `gh x gw` grid of 14-pixel patches; each
  row is `[temporal 2][channel 3][14][14]` = 1176 values, the two temporal
  copies equal. `image_grid_thw = [1, gh, gw]`; the image takes
  `gh * gw / 4` `<|patch|>` tokens.

### Prompt

The chat template renders each image part as one `<|patch|>` (200092). The
processor expands the i-th one to `<|image_start|>` (200080), `n_i` x
`<|patch|>`, `<|image_end|>` (200081). The model embeds `<|patch|>` as id 0
and then scatters the features into those rows after the embedding norm (see
"Embedding overrides" above). Text positions stay plain 1-D: the vision
tokens get no special position ids in the text model. `<|video|>` (200091)
is refused.

### Vision tower (read; measured on the tiny fixture)

1. Patch embedding: `Linear(1176 -> 1536)`, no bias, input cast to the weight
   dtype (BF16 on the device).
2. Position table (32 x 32 x 1536) resampled to the grid with
   `grid_sample(bilinear, align_corners=False, padding_mode=zeros)`:
   per axis `src = (i + 0.5) * 32 / size - 0.5` (FP32), taps `floor` and
   `floor + 1` with weights `1 - |src - tap|`, out-of-range taps weigh 0; the
   4 taps are summed in FP32 and cast to the embedding dtype before the add.
3. `ln_pre` (LayerNorm with bias, eps 1e-5), then the window reorder.
4. Windows: 32 x 32 patches (`window_size = pos_emb_height * patch_size` =
   448 px; `spatial_merge_size` is 1 here), row-major over windows and inside
   each window, partial windows at the right and bottom edges.
5. 2-D RoPE: positions `(h, w)` flipped and offset to `(w + 1, h + 1)`
   ("ref implementation's position offset is 1"). The flip matters (axis 0
   rotates with the column); the offset does not, since RoPE only sees
   position differences (measured on the tiny fixture: offset 0 matches the
   capture within 5e-7, unflipped axes miss it by 0.32). `rope_type` is `"default"`
   in `config.json`; `RopeParameters` standardisation rewrites it to the
   class default `"axial"` (`modeling_rope_utils.py`, read; measured: the
   tiny model loads with `rope_type: axial`). `inv_freq = 1 / 10000^(2i/48)`,
   i < 24, in FP32; cos/sin layout `[axis0 x 24, axis1 x 24]` twice, cast to
   the activation dtype, then q and k are rotated in FP32
   (`rotate_half` over 96) and cast back. With `from_pretrained(dtype=bf16)`
   `inv_freq` stays FP32 (a buffer computed in FP32; measured: the BF16 tiny
   twin built through `_from_config(dtype=bfloat16)` holds BF16 parameters
   and an FP32 `inv_freq`). `model.to(bf16)` would round it, which changes
   the result (measured on the tiny model: 1.3e-4 max abs on the features
   after a round trip through BF16, 1.3e-6 without).
6. 50 layers `x + proj(attn(norm1(x)))`, `x + fc2(gelu(fc1(norm2(x))))`,
   q/k/v/proj with bias, exact erf GELU, 16 heads of 96. Window layers attend
   within their window; layers with `(i + 1) % 4 == 0` and the last layer
   attend the whole image. Eager attention: `bf16(bf16(q k^T) * 96^-0.5)`,
   softmax in FP32 cast to BF16, `P V` in BF16.
7. Undo the window order, `ln_post`, then the 2 x 2 pixel shuffle:
   merged row `m` of block `(by, bx)` is
   `out[d * 4 + k] = hidden[(2 by + iy) * gw + 2 bx + ix][d]`, `k = 2 iy + ix`.
8. Adapter `gelu(fc2(gelu(fc1(x))))` (6144 -> 4096 -> 4096, no bias), then
   `vision_projection` (4096 -> 6656, no bias), then `perception_emb_norm`,
   the weightless RMS norm `x * (mean(x^2) + 1e-5)^-0.5` in FP32, cast back.

Several images in one call equal separate calls (measured on the tiny
fixture in FP32: max abs 1.3e-6); the device encodes one image at a time.
Window attention off misses the capture by rel L2 0.52 (measured), so the
window split is load-bearing.

### Where the weights are

`model.vision_tower.*` is in shard 1 (about 3.7 GB BF16);
`model.vision_adapter.fc{1,2}.weight` and `model.vision_projection.weight` are
in shard 2 (about 0.14 GB). The device reads each tensor with `pread` in
chunks of at most 16 MiB and uploads it once, on the first image request.

## GGUF graph (release 0.3.0, the K-quant engine)

Own work (MIT). Specification: llama.cpp tag `b11719` (commit `5aeac37a3`,
MIT). File and line numbers below refer to that tag; nothing is copied into a
provider source. Implemented on the device by `src/muse_glimmer/gguf/hip/`
(`gguf_engine_hip.hip`, `gguf_ops.hip`) over the stored K-quant blocks;
bound by `src/muse_glimmer/gguf/gguf_{config,files}.*`. Evidence label:
**read** (from the source) unless marked **measured**.

### Metadata and tensors

| Item | llama.cpp b11719 | Engine |
| --- | --- | --- |
| Keys read | `src/models/muse-glimmer.cpp:3-19` (rms eps, sliding window, optional soft-cap, logit scale, optional `rope.freq_base_swa`, sliding pattern default 4) plus the common keys of `llama_model_base` | `ParseGgufConfig` accepts exactly these under `muse-glimmer.` (plus `vocab_size`, `rope.dimension_count`); any other `muse-glimmer.*` key or any unknown prefix is refused; `general.*`, `tokenizer.*`, `quantize.*` are accepted |
| Sliding pattern | `src/llama-model.cpp:3905-3912` reads a per-layer bool array first, else a scalar `n`; `src/llama-hparams.cpp:14-15`: `is_swa = n == 0 \|\| il % n < n - 1` | both forms; the unsloth file has the scalar 4 (**measured**), the b11719 converter writes the array (`conversion/muse_glimmer.py:51`); layer `l` is full attention when `l % 4 == 3` |
| Tensors | `src/models/muse-glimmer.cpp:21-55`: `token_embd`, `output_norm`, `output` and 14 per layer | 731 = 3 + 14 x 52 checked by name, dimensions (ggml order), type and byte size; matrices Q4_K, Q5_K, Q6_K or Q8_0, norm weights F32; the UD-Q4_K_XL file is Q4_K 410, Q5_K 8 (`output.weight`, `blk.45-51.attn_output`), F32 313 (**measured**) |
| Norm weights | `conversion/muse_glimmer.py:31-33, 54-56`: the four layer norms are stored as `1 + w`, the final norm as `w` | used as stored: `x * r * w_stored` for every norm |
| Q/K norm weights | `conversion/muse_glimmer.py:64-76`: `attn_q_norm` = `qk_scale_factor` (3.87) in every element, `attn_k_norm` = ones, both synthesized | read from the file and applied as weights (never assumed) |
| Q/K row order | `conversion/muse_glimmer.py:14-23, 58-62`: Q and K rows un-permuted from HF's rotate_half layout to ggml's NORM (interleaved) layout; `src/llama-model.cpp:3461, 3509-3534` (`llama_model_rope_type`) gives MUSE_GLIMMER `LLAMA_ROPE_TYPE_NORM` | RoPE on adjacent pairs `(x[2i], x[2i+1])` |

### Graph (per position; `x` is the FP32 residual stream)

1. **Input row** (`muse-glimmer.cpp:68-70`): the `token_embd` row
   dequantized, then a weightless RMS norm with `f_norm_rms_eps` (1e-5); no
   embedding scale. Embedding overrides replace this normed row.
2. **Attention block** (`:85-150`): `h = rms(x) * attn_norm` (`:91`;
   `llama-graph.cpp:1728, 1741`); `q, k, v = h Wq, h Wk, h Wv` (`:98`) and
   `gate = h Wgate` from the same `h` (`:102`); per head
   `q = rms(q) * attn_q_norm`, `k = rms(k) * attn_k_norm`, eps 1e-5
   (`:107-108`); RoPE on q and k only where `is_swa(il)` (`:87-88,
   112-124`), base `rope_freq_base_train_swa` there (`llama-model.cpp:2748-2750`;
   the file has no `freq_base_swa`, so 500000); scores `q.k * head_dim^-0.5`
   (`:76`), causal, and on sliding layers keys with `p - key >= 2048` masked
   (`llama-hparams.h:513-517`, STANDARD: a query at `p` sees keys
   `max(0, p - 2047)..p`); query head `h` reads KV head
   `h / (heads / kv_heads)`; the attention output is multiplied by
   `sigmoid(gate)` (`:132-134`; `ggml-cpu/vec.h:936`: `1 / (1 + expf(-x))`)
   **before** `Wo` (`:137`); then `rms(o) * attn_post_norm` with eps
   **1e-8 fixed in code** (`:62-63, 141-142`), added to `x` (`:150`).
3. **FFN block** (`:153-170`): `y = rms(x) * ffn_norm` (eps 1e-5),
   `down(silu(gate(y)) * up(y))` (`:158-163`, `LLM_FFN_SILU` + `LLM_FFN_PAR`
   = `ggml_swiglu_split`, `llama-graph.cpp:1988`; `silu(x) = x / (1 + expf(-x))`,
   `ggml-cpu/vec.h:1065-1067`), `rms(.) * ffn_post_norm` with eps 1e-8
   (`:166-167`), added to `x` (`:170`). Tap `l` is this `x` (`l_out`).
4. **Head** (`:177-196`): `rms(x) * output_norm` (eps 1e-5, `:180`),
   `output` (`:185`), `* f_logit_scale` (0.19611613, `:186`), then
   `* (1/20)`, `tanh`, `* 20` (`:189-193`).
5. **RMS norm form** (`ggml-cpu/ops.cpp:4211-4218`): sum of `x*x` products
   (FP32 products) accumulated in double, `mean = (float)(sum / n)`,
   `scale = 1/sqrtf(mean + eps)`, `y = x * scale`; the weight is a separate
   multiply (`llama-graph.cpp:1741`). The engine does the same per row, with a
   fixed tree order for the double sum.
6. **RoPE angles** (`ggml-cpu/ops.cpp:6257-6288`, ext_factor 0, freq_scale
   1, attention factor 1): `theta_scale = powf(base, -2/head_dim)`, `theta`
   starts at the position and is multiplied by `theta_scale` once per pair,
   `cosf`/`sinf` in FP32. The engine builds the same FP32 table on the host
   (`gguf_plan.cpp` `RopeTables`).
7. **K/V cache**: llama.cpp's default cache type is F16 for K and V
   (`common/common.h:348`, `src/llama-context.cpp:4002`); the engine stores
   binary16 (round to nearest even) by default, FP32 as a test option.

`t_layer_inp[il] = inpL` (`:79-80`) is the layer input llama.cpp exposes for
speculative drafts; the engine's taps are layer outputs, so the drafter's
"layer input of layer l + 1" is tap `l`.

### Differences from the transformers graph (`## Graph` above)

| Point | transformers 5.17.0 (BF16) | GGUF graph (llama.cpp, this engine) | Effect |
| --- | --- | --- | --- |
| Weights | BF16 | K-quant blocks (Q4_K, Q5_K; Q6_K, Q8_0 accepted) computed on as stored | quantization error; the drift against `v1` is reported, not gated |
| Activations | BF16 at every rounding point, FP32 inside norms and softmax | FP32 everywhere in this engine (llama.cpp CPU: FP32 activations, F16 K/V, and its matmuls quantize the activation side to the weight's dot type) | the GGUF capture `q4v1` is the reference, not `v1` |
| RoPE layout | rotate_half (`i` with `i + 64`) | interleaved pairs, Q/K rows permuted by the converter | the same function of the same weights |
| Layer norms | `x * r * (1 + w)` | `x * r * w_stored`, `w_stored = 1 + w` folded at conversion | rounding of `1 + w` to F32 once |
| Q scale | weightless norm, then `* qk_scale_factor` | per-element norm weight 3.87 | the same product in FP32 |
| Post-norm eps | `post_norm_eps` from config (1e-8) | 1e-8 fixed in code | none for this model |
| Sliding pattern | `layer_types` | scalar 4 or bool array | none |
| K/V | BF16 | binary16 (FP32 option) | about 1e-3 relative on K/V entries |
| Soft-cap | each step rounded to BF16 | FP32 | ties less likely |
| Embedding | BF16 table, norm in FP32 | Q4_K row dequantized exactly, norm in FP32 | quantization error |

### What the engine adds (not in llama.cpp)

- Every projection runs through the vendored Gufo sixteen-row K-quant kernel
  on groups of sixteen rows (a shorter append is padded); attention is one
  work-group per (row, head) with FP32 online softmax over fixed 64-key tiles
  starting at the row's first visible key; norms are one work-group per row
  with a fixed tree. A row's bits therefore depend only on its position and
  the cached keys and values (G-inv, `docs/HARDWARE.md`).
- `HeadArgmax` (DraftHost) is `output.weight` alone on rows that are already
  normed: no final norm, no logit scale, no soft-cap (both monotonic), lowest
  id on ties.

## Fast prefill (package M3; not offered in release 0.4.0)

**Measured on the device in 0.4.0 (`muse-q2-prefill-20261213T111645Z`).** F-1 fails as written: 568 of 600 over all
positions, the exact route 569. F-2 and F-4 pass, and F-3 is 2.47e-2. The route was slower than the exact one. In the gate test it read 512 tokens at 85.1 tokens/s against
104.4, and in the probe at 84.7 against 105.4. At 1,925 tokens the two were about equal in the gate test (55.7
fast, 55.3 exact), because attention, which both routes share, is 57% of the exact route's time there. Each FFN product took 24 ms at 512 rows through
hipBLASLt with FP32 output. So `extension.json` no longer declares `--muse-prefill`; the code below stays in the
tree, off, and the probe and the tests can still reach it.

**Tried after the first run** (`muse-q2-prefill-20261213T122541Z`, probe only, `--fast-output bf16`): the BF16
engine of 0.1.0 multiplies with BF16 output plans, not FP32 ones. With that output, each FFN product at 512 rows
took 0.15 to 0.17 s instead of 1.25 s, and the route read 512 tokens at 224.9 tokens/s (2.1x the exact route) and
1,925 tokens at 98.8 tokens/s. At 1,925 tokens attention is then 15.7 of 19.5 s. The chunk route keeps the exact
route's attention kernel over the binary16 cache; the BF16 engine's attention (hipBLASLt products over a BF16
cache) was not ported. F-1 was not rerun with BF16 output, and the ship rule's F-1 failed as written, so the
option stays out. The next steps are BF16 output plans and a prompt attention that reads the cache in blocks.

Own work (MIT). Implemented by `src/muse_glimmer/gguf/hip/prefill_fast.{hpp,hip}`
(kernels and the hipBLASLt call), `prefill_fast_decode.hpp` (the per-element
rounding, shared by the device kernel and the CPU test) and
`gguf/gguf_plan.*` (`SplitFastAppend`, `PlanFastPrefill`). The route follows
Gufo v0.41.0's own prefill (`prefill_gemm.hip` dequantizes to BF16,
`hipblaslt_gemm.hip` multiplies with an FP32 output layout); nothing of it is
vendored. Labels: **written**, **compiled**, **cpu-tested** as in
docs/STATUS.md, and the device results above.

### When it is taken

- Only with `GgufEngineOptions::prefill = kFast` (provider: `--muse-prefill
  fast`). With `kExact` (the default) `SplitFastAppend` is not called, no
  scratch is allocated, the claim is the 0.3.0 one and every launch is the
  0.3.0 launch.
- An append of at least `fast_min_rows` (96) rows is cut into chunks of up to
  `fast_chunk_rows` (1,024; a multiple of 64 up to 4,096) while at least 96
  rows remain; a remainder below 96 rows goes through the exact 64-row chunks.
  1,925 rows: 1,024 + 901 fast; 1,100 rows: 1,024 fast, then 64 + 12 exact;
  95 rows: exactly the 0.3.0 split. Decode steps and drafted rounds (1 to 16
  rows) never take it.
- Inside a fast chunk only the eight projections of each layer change (q, k,
  v, gate, attn_output, ffn_gate, ffn_up, ffn_down). Embedding, norms, RoPE,
  the K/V write (binary16), attention, the gate, SwiGLU, residual adds, taps
  and the head (`output.weight`, always the exact kernel) are the 0.3.0 ones.

### What is rounded where

| Step | Input | Output | Rounding |
| --- | --- | --- | --- |
| Weight dequantization (`DequantToBf16`, one launch per matrix and chunk, one thread per 16 values) | stored blocks (Q4_K, Q5_K, Q6_K, Q8_0; F32 accepted) | the whole matrix, BF16, row-major `[out, in]`, in one scratch buffer | the vendored block decode (`quant_blocks.hpp` `DecodeQuantSub16`) gives `scale * q - offset` in FP32 with contraction off, exactly the CPU dequantizer's value (**cpu-tested**, `gguf_kquant_cpu`); then round to nearest even (`numerics.hpp` `RoundBf16`). `muse_glimmer.prefill_fast_cpu` checks every element of hand-built blocks and of every (type, shape) class of the tiny and the three real files against `RoundBf16` of the CPU dequantizer, bit for bit (**cpu-tested**) |
| Activations into a product (`ActivationsToBf16`) | the FP32 rows the exact route would multiply (normed rows, the gated attention output, the SwiGLU output) | BF16 | round to nearest even; NaN stays NaN; values beyond the BF16 range become infinity (so an overflow is seen, not hidden) |
| Product (`native::Blas`, hipBLASLt, BF16 in, compute type FP32) | BF16 rows (padded with zeros to a multiple of 64 rows) and the BF16 matrix | FP32 rows | the summation order is the hipBLASLt solution's (not specified, may differ between row counts). Output layout FP32 when hipBLASLt has a solution for the shape: no rounding after the accumulation. Otherwise (probed per shape when the engine opens, printed as `product output fp32` or `bf16-widened`) the output is rounded to BF16 by hipBLASLt and widened exactly to FP32 |
| Everything after the product | FP32 | FP32 | unchanged (the 0.3.0 route) |

Consequences:

- G-inv does not hold inside a fast chunk: a row's bits can depend on the
  chunk's row count and on the solution hipBLASLt picks for it. The same
  append on the same engine options gives the same bits only if the solution
  is deterministic (an FP32-output split-K solution with atomic adds would
  not be); `muse_glimmer.gpu.q4_prefill` checks a 16-row append after a fast
  512-row prefill across two engines, bit for bit.
- K and V of a fast prefill differ from the exact ones; decode steps after it
  read them. The runner adds `prefill=fast` to the compatibility identity
  (the key of cached state), so the two routes never share cached state. Prefix reuse and a
  fresh run differ in bits when the fast route is on.
- The error added per product is the BF16 rounding of both operands
  (relative 2^-9 per element at most, unbiased) under FP32 accumulation. The
  plan's gates (F-1 to F-4, `plans/muse-quant-2.md` 1.1) judge it against the
  llama.cpp capture and against the exact route.

### Why BF16 and not binary16

- One element type for both operands: `native::Blas` takes one input type,
  and its BF16 route (BF16 weights, FP32 compute) is the one release 0.1.0
  qualified on this device. Gufo's own prefill makes the same choice.
- Range. The activations entering `ffn_down` (SwiGLU output) and
  `attn_output` are not normed; binary16 overflows at 65,504, BF16 has the
  FP32 range. An overflow in binary16 would become an infinity in the
  residual stream; in BF16 the cost is precision only.
- Precision is spent where it is cheap to judge: binary16 would hold the
  dequantized weights about 8 times more precisely (11 against 8 significant
  bits), but the K-quant value `scale * q - offset` is not exact in either
  type, and the official weights the quantizer started from are themselves
  BF16.

### Memory (added to the claim only when the route is on; **cpu-tested** arithmetic)

At the official dimensions and chunk 1,024: 736,235,264 bytes (0.736 GB) =
BF16 weight scratch 265,814,016 (one matrix, the largest: 19,968 x 6,656) +
BF16 chunk input 40,894,464 + BF16 chunk output 40,894,464 (allocated only
for shapes without an FP32 output; counted always) + chunk activations
beyond the exact route's 64 rows 0.305 GB + hipBLASLt workspace 80 MiB.
Chunk 2,048: 1.143 GB. The engine's line ends with `fast prefill 0.736 GB`
(17.077 GB in all at context 8,192 with the UD-Q4_K_XL file); the runner
adds the same bytes to its temporary scratch claim.

## DFlash drafter (release 0.3.0, package Q4 draft-core)

Specification: llama.cpp b11719 (commit `5aeac37a3`, MIT), read from a shallow
clone; every item cites file and line there (`src/models/dflash.cpp` is written
`dflash.cpp`, `common/speculative.cpp` `speculative.cpp`). Cross-read with Gufo
v0.41.0 (`06aea4c`, MIT): `src/models/qwen/dflash_weights.cpp`,
`src/models/qwen/hip/dflash/{batch,executor}.cpp` and
`src/families/qwen/kernels/dflash_kernels.hip`. Implemented by
`src/muse_glimmer/draft/dflash_reference.cpp` (test only, FP32 CPU; double
accumulation inside dot products and norms) and checked against
`tests/fixtures/tiny_dflash/dflash_capture_fp32.safetensors`, an FP32 torch graph
written from the same lines (`tools/reference/make_tiny_dflash.py`; test
`muse_glimmer.dflash_reference_tiny`). The device drafter (package Q7) must
reproduce this graph.

Evidence labels: **read** = taken from the source named; **measured** = run on
the tiny fixture or read from the released file's header; **assumed** = not
checked. No GPU or real-weight drafter run exists yet: everything below about
the released drafter is **read** (source) or **measured** (header only).

### The file (`dflash-kquant.gguf`, measured: header read with gguf-py)

`general.architecture` is `dflash`; 33 metadata keys, 58 tensors, 1,631,205,312
bytes of which 1,618,131,968 are tensors (the rest is header and the tokenizer
copy). Keys the binder checks (`src/muse_glimmer/draft/dflash_files.cpp`):
`dflash.block_count` 5, `embedding_length` 6656, `feed_forward_length` 19968,
`attention.head_count` 32, `head_count_kv` 8, `key_length` = `value_length` 128,
`rope.freq_base` 500000, `attention.layer_norm_rms_epsilon` 1e-5,
`block_size` 16, `target_layers` INT32 [2, 14, 26, 38, 50],
`attention.sliding_window` 2048, `sliding_window_pattern` BOOL [true x 5],
`tokenizer.ggml.mask_token_id` 201818 (the tokenizer arrays are a copy of the
target's). Keys that would change the graph are refused when present
(`conv_kernel_size`, `conv_group_size`, `selector_*`, `attention.scale`,
`attention.value_scale`, `embedding_scale`, `logit_scale`,
`final_logit_softcapping`, `rope.dimension_sections`, `rope.dimension_count`
other than the head size, `hyper_connection.count`, `lilicorr.*`,
`attention.causal` true, `sample_from_anchor` false, `hidden_activation` other
than silu); the released file has none of them.

Tensors (GGUF `ne` = [contraction width, output rows]): `fc.weight` Q4_K
[33280, 6656]; `enc.output_norm.weight` and `output_norm.weight` F32 [6656];
per block `b` in 0..4: `attn_norm`, `ffn_norm` F32 [6656], `attn_q` Q4_K
[6656, 4096], `attn_k` Q4_K [6656, 1024], `attn_v` Q6_K [6656, 1024],
`attn_output` Q4_K [4096, 6656], `attn_q_norm`, `attn_k_norm` F32 [128],
`ffn_gate`, `ffn_up` Q4_K [6656, 19968], `ffn_down` Q6_K [19968, 6656]. There is
no embedding, no head, no convolution, no selector and no post norm: this is
plain DFlash, which borrows the target's embedding and head
(`dflash.cpp:126` and `:246` make both optional; the released file has neither).
Every contraction width is a multiple of 256.

### The graph (read)

All of it is `llama_model_dflash::graph<false>` (`dflash.cpp:806-1065`) and the
driver `common_speculative_impl_draft_dflash` (`speculative.cpp:982-1420`). Two
inputs reach the drafter: context features (the "injection" pass,
`dflash.cpp:845-915`) and the noise block (`dflash.cpp:917-1065`).

1. **What `target_layers` index.** The GGUF values are layer-INPUT indices: the
   converter writes the transformers ids plus one (`conversion/muse_glimmer.py:171-173`,
   comment "refers to the inputs going into the ith layer, which come from the
   (i-1)th layer's output"). The target records them per layer as
   `res->t_layer_inp[il] = inpL` at the top of layer `il`
   (`muse-glimmer.cpp:80`), and the drafter enables them with
   `llama_set_embeddings_layer_inp(ctx_tgt, target_layer_ids[k], true)`
   (`speculative.cpp:1133`). So [2, 14, 26, 38, 50] are the outputs of decoder
   layers 1, 13, 25, 37, 49 = the engine's tap definition (tap l = residual after
   layer l, `engine.hpp`). `DflashConfig::TapLayers()` is `index - 1`. Gufo does
   the same normalization (`dflash_weights.cpp:257-289`, "GGUF target_layers are
   layer-input indices ... normalize N to zero-based N - 1").
2. **Feature fusion.** One row per target position: the five hidden rows
   concatenated in `target_layers` order, `n_embd_enc = 5 * 6656 = 33280` floats
   (`speculative.cpp:1229-1236`, layer `k` at offset `k * n_embd_tgt`;
   `dflash.cpp:54`). Then `inp_g = fc(features)` (`dflash.cpp:856`, no bias, no
   scale in this file) and `inp_g = rms_norm(inp_g) * enc.output_norm.weight`
   with eps `layer_norm_rms_epsilon` (`dflash.cpp:857`; `build_norm` is
   `ggml_rms_norm` then the weight multiply, `llama-graph.cpp:1720-1750`). The
   features are the target's raw residual rows, FP32, with no norm applied
   before `fc` (`norm_before_fc` is not read by this arch).
3. **How context features enter attention.** Per drafter block `il`:
   `K = wk . inp_g`, `V = wv . inp_g` (this file has `attn_v`, so V is separate;
   `dflash.cpp:863-865`), reshaped to [128, 8 KV heads, tokens]; `K` gets the
   per-head RMS norm with `attn_k_norm` (`dflash.cpp:870`); `V` gets no norm
   (the V norm exists only for the shared-KV variant, `dflash.cpp:871-873`); `K`
   gets NEOX RoPE at the TARGET position of the row (`dflash.cpp:874`, positions
   `speculative.cpp:1243-1244`, `{p, p, p, 0}` with `p` the target position);
   K and V are written into the drafter's KV cache at that position
   (`dflash.cpp:884-903`). No query is computed for context rows. The context
   rows are the verified prefix: every target position below the anchor.
   RoPE: type NEOX (`llama-model.cpp:3624-3630`: DFLASH with no `rope.dimension_sections`
   is NEOX), `n_rot` = 128 (full head: `llama-model.cpp:1520-1522`, no
   `rope.dimension_count`), base 500000, scale 1, no YaRN: pairs (i, i + 64),
   `theta_i = position * 500000^(-2 i / 128)`; this applies to every drafter
   layer (unlike the target, which is NoPE on its global layers,
   `muse-glimmer.cpp:87-88`).
4. **Block input.** The noise block is `[anchor, mask x n]`, `n + 1` tokens at
   positions `position .. position + n`, where `position` is the anchor's
   position, the next free target position (`speculative.cpp:1297-1301`;
   `pos0 = slot.prompt.tokens.pos_next()` and `id_last = slot.sampled`,
   `server-context.cpp:3497-3498`, with the comment "slot.prompt is not yet
   expanded with the `id` token"). The mask id is the drafter file's
   `tokenizer.ggml.mask_token_id` (`speculative.cpp:1072`, 201818). The input row
   is `token_embd[id]` of the TARGET (`dflash.cpp:947`; the drafter has no
   embedding) multiplied by `embedding_scale` only if the drafter file carries
   one (`dflash.cpp:948-950`; the released file does not): **no scale and no
   norm**. The target's own layer-0 input is that row after a weightless RMS norm
   (`muse-glimmer.cpp:68-70`); the drafter does not apply it (see Deviations in
   the plan file, and the hypothesis to try if D2 acceptance is low).
   The block length is `n + 1`, not the block size: a proposal of `n` is not a
   prefix of a proposal of `n + 1`, because the block attends to itself.
5. **Mask and window.** The drafter context sets `causal_attn = false`
   (`speculative.cpp:1138`; the optional key `dflash.attention.causal` defaults
   to false, `:1055`). With `non_causal_type` ALL (`llama-hparams.h:192`) the
   cache mask drops only the sliding window and other sequences, never future
   cells (`llama-kv-cache.cpp:1680-1707`; the "mask future tokens" branch is
   `causal` only). A key is masked when `query_position - key_position >=
   sliding_window` (`llama-hparams.h:515`), so the window is 2048 positions on
   every block (`sliding_window_pattern` all true, `dflash.cpp:111-113`) and
   keys after the query are always visible: every block row sees the whole
   block (including later mask rows) plus the context positions in
   `(query - 2048, anchor)`. Gufo's kernel is the same rule
   (`dflash_kernels.hip:116-200`: history from `current_pos + 1 - window`,
   `query_position - position < sliding_window` for history,
   `|distance| < sliding_window` inside the block). Attention scale
   `1/sqrt(128)` (`dflash.cpp:826`, `f_attention_scale` unset); GQA 32 query
   heads over 8 KV heads, consecutive query heads share a KV head.
6. **One block layer** (`dflash.cpp:955-1040`): `h = rms_norm(x) * attn_norm`;
   `q = wq h` [32 x 128], `k = wk h`, `v = wv h` [8 x 128]; `q` and `k` per-head
   RMS norm with `attn_q_norm` / `attn_k_norm` (`:975-976`), `v` not normed;
   NEOX RoPE on `q` and `k` at the block positions (`:981-982`); attention over
   [context K/V in the window, the block's own K/V] with the mask of item 5
   (`:989`; the block's K/V are also written into the cache by `build_attn`, and
   are removed again right after the draft decode,
   `server-context.cpp:3534`, so the drafter's state between rounds is the
   context only); `x = x + wo . attention` (`:1007`, no post norm: the file has
   none, and no `out_scale`); `h2 = rms_norm(x) * ffn_norm` (`:1010`);
   `ffn = down(silu(gate h2) * up h2)` (`:1020-1025`, `hidden_activation`
   default silu `:13`); `x = x + ffn` (`:1038`). RMS eps is the file's 1e-5
   everywhere (Gufo hard-codes 1e-6 for its Qwen drafters; the file's value is
   used here).
7. **Output path.** `x = rms_norm(x) * output_norm.weight` (`dflash.cpp:1047`),
   then the TARGET's `output.weight` (`:1053-1063`), no bias. For plain DFlash
   the target's output multiplier and soft cap are NOT applied (they run only
   for the DFlash-2 selector, `:1067-1074`); both are monotonic, so the argmax
   over the head output is the argmax of the target's logits. The drafter's
   proposal for block row `i` (1 <= i <= n) is the highest-scoring token of that
   row (`speculative.cpp:1396-1420`: a top-k 10 sampler, candidate 0, `p_min`
   default 0 so no confidence cut, `common.h:333`); row 0 (the anchor) is not
   read. `DraftHost::HeadArgmax` is exactly this (lowest id on ties).
8. **Draft length and the accept rule.** Drafts per round are at most
   `block_size - 1 = 15` (`speculative.cpp:1091-1096`, the block is `n_max + 1`
   rows) and at most `n_ctx - n_tokens - 2` and `n_remaining - 1`
   (`server-context.cpp:531-534`). The target runs one batch `[sampled, d1 .. dn]`
   and the sampler picks from each row in turn: row `i` is sampled, the pick is
   accepted into the sampler, and the loop stops at the first row whose pick
   differs from `draft[i]`; after all drafts match, one more pick comes from the
   last row. A draft token is also not accepted after an end-of-generation pick
   (`sampling.cpp:690-722`, the `break` at `:708`; the server uses it for the
   non-rejection path, `server-context.cpp:4543`). The output is the sampler's
   own picks, so it equals undrafted decoding for the same sampler stream. After
   the round the target and drafter caches are cut to the accepted positions
   (`server-context.cpp:4623`); the rejected rows' features are never kept, which
   is what `Drafter::AppendContext` of only the kept rows reproduces.
9. **What this graph does not have** (Gufo's DFlash-2 does, `dflash_weights.cpp`
   and `dflash_kernels.hip`): no grouped dynamic convolution (`dflash_grouped_dynamic_conv_kernel`),
   no selector lattice (`dflash_selector_*`), no draft vocabulary map (`d2t`), no
   Markov or confidence head (DSpark), no LiLiCorr. The binder refuses a file that
   carries any of their keys or tensors.

### Interface and layout

`Drafter::AppendContext(rows, first_position)`: `rows` is `[n][5][6656]` floats
(the engine's FP32 taps of layers 1, 13, 25, 37, 49, row by row, layers in
`target_layers` order); `first_position` must equal the context length.
`Propose(anchor, position, n, host)`: the context must hold exactly the
positions below `position` (the loop appends the accepted rows after every
round); the block has `n + 1` rows; the result has `n` ids. A device drafter
keeps, per layer, K (after norm and RoPE) and V of every context position
(8 x 128 values each; 20 KiB per position in binary16 for the five layers) and
never stores the block's own K/V.

### On the device (package Q7, `src/muse_glimmer/draft/hip/`)

Written and compiled, not run. The device drafter computes the graph above
with these choices, each matching llama.cpp b11719 where it has one:

- matrices stay in their stored Q4_K / Q6_K blocks; every projection is the
  vendored Gufo sixteen-row kernel on FP32 activations (llama.cpp's CPU path
  quantizes the activation side instead, so the two are not bit-equal);
- context K (after `attn_k_norm` and NEOX RoPE at the target position) and V
  are stored as binary16, llama.cpp's default cache type (FP32 as an option);
  the block's own K/V are written into the same cache past the context and
  read back (llama.cpp's `build_attn`, item 6), then overwritten by the next
  round;
- RoPE angles use ggml's FP32 recurrence (`gguf_plan::RopeTables`), shared
  with the engine; NEOX pairs `(i, i + 64)`;
- block row `r` reads keys from `FirstKey(position + r, 2048)` to the last
  block row (item 5), in 64-key tiles with an FP32 online softmax;
- input rows are the target's raw `token_embd` rows (item 4) through
  `GgufEngine::RawEmbedRows`; `DraftEmbedding::kHostContract` switches to the
  normed rows of `DraftHost::EmbedRows` (the hypothesis for a low D2);
- `output_norm` rows 1..n go back to the host and through
  `DraftHost::HeadArgmax` (item 7).

### Tiny fixture (`tests/fixtures/tiny_dflash/`, measured)

Hidden 256, 2 blocks, FFN 512, 2 heads x 128, 1 KV head, 2 target layers (inputs 2
and 6, so the engine taps layers 1 and 5), block size 4, window 8, mask id 7,
rope base 500000, eps 1e-5. The matrices are valid random packed blocks (Q4_K;
Q6_K for `attn_v` and `ffn_down`, as in the real file); the norms are random
around 1. The target's embedding table (512 x 256), its head and the context
features are generated on the fly by a splitmix64 stream shared by the Python
generator and the test, so nothing but the drafter file and the expected outputs
is stored. Scenarios A to E cover a window-engaged context (20 rows, window 8),
a short context, the window edge (query at 9 sees keys from 2), n = 1 to 3, and
truncation. Negative controls (each must miss the capture by more than 100 times
the 1e-5 gate): window ignored, causal mask inside the block, `enc.output_norm`
skipped.

## GGUF chat template (release 0.3.0, written by package Q5)

The quantized model's main GGUF carries the chat template as
`tokenizer.chat_template` (7,167 bytes, SHA-256
`114f55ebdc1804c1af371197b9fdf2d6bb925966c9dfe46b73782a71bc07965e`; the
DFlash drafter file carries the same string). The official
`chat_template.jinja` of meta-models/Muse-Glimmer-30B @ `1297fd7d` is 10,621
bytes (SHA-256 `a76e17585a2ec4f00a4a398a17c9cdf9b9d8a870d5939e21c7ea0b234b92df99`).
**They are not byte-identical.** Differences found by reading both:

1. The official file starts with a `{# ... #}` comment block (template name,
   ATEM protocol summary, whitespace note); the GGUF string has none.
2. The official file is indented over many lines; the GGUF string is the same
   macros and statements minified onto one line (every tag already uses the
   `{%- -%}` stripping markers, so the indentation contributes nothing).
3. The `raise_exception` text in `render_atem` names the template: "Muse
   Glimmer ATEM chat template ..." (official) against "Onyx ATEM chat
   template ..." (GGUF). Only an error message differs.
4. **Two behaviours exist only in the official file (found by the golden
   test, 2026-12-13): the GGUF string is an older revision.**
   a. A system message that carries "Reasoning effort: X" (four casings) is
      rewritten to "Reasoning strength: X" and the template then skips its own
      `Reasoning strength:` line. The GGUF string never rewrites, and always
      appends `Reasoning strength: <kwarg or high>.` after the system text.
      Golden `system-effort-normalised`: official "...Reasoning strength:
      medium.\n\n# Valid recipients", GGUF "...Reasoning effort:
      medium.\n\nReasoning strength: high.\n\n# Valid recipients".
   b. `render_response_format()` (the sentence that states a json_schema
      `response_format` to the model) does not exist in the GGUF string, so a
      `response_format` request renders without it. Golden `response-format`.
   Everything else (the 20 other goldens: text, languages, system,
   multi-turn, images, the three reasoning efforts, consecutive turns, tool
   definitions and calls) renders identically to the captured strings and token
   ids. `muse_glimmer.chat_template_gguf` asserts exactly that: those 20 match,
   and the two named goldens still differ (so a corrected GGUF is noticed).
   The extension serves the GGUF's string (the file the user installs is the
   contract and llama.cpp-style runtimes behave the same); using the
   official file instead would need the tokenizer component to also fetch
   `chat_template.jinja` and is left to the integrator (plans/muse-q4.md,
   Deviations). Effect today: a client that writes "Reasoning effort: X" into
   its own system prompt gets a second, contradictory `Reasoning strength:
   high.` line; requests through the `reasoning` field are unaffected.

Reasoning control (both templates): `reasoning_strength` is read as
`reasoning_strength if defined and truthy else 'high'` and printed as
`Reasoning strength: <value>.` in the system block. Request mapping (shared
with the BF16 provider): minimal, low -> `low`; medium -> `medium`; high,
xhigh, max -> `high`; thinking explicitly off -> `low`; nothing asked -> the
template default. The mapping beyond `low`/`medium`/`high` is this extension's
choice (the card names no other values).

Token ids: the bridge's ids were proven equal to transformers' for the BF16
model; the GGUF vocabulary is the same 202,048 rows. That the GGUF's own
tokenizer (`gpt2`/`llama4`) tokenizes the rendered prompts like the bridge is
package Q1's check (Q-T1) and is not claimed here.

## GGUF graph, as read from llama.cpp b11719

Package `q4/cpuref`. Source: llama.cpp tag `b11719` (commit
`5aeac37a35b44fde4bdffaec9159f2fcb253b622`, MIT), read from a clone made for
this package; this table was written from that source, not from this
repository's C++. `M` = `src/models/muse-glimmer.cpp`, `G` =
`src/llama-graph.cpp`, `H` = `src/llama-hparams.{h,cpp}`, `O` =
`ggml/src/ggml-cpu/ops.cpp`, `C` = `conversion/muse_glimmer.py`, `L` =
`src/llama-model.cpp`. The test-only FP32 engine (`ReferenceGraph::kGguf`,
`reference.cpp` `LayerGguf`) and the torch oracle of
`tools/reference/make_tiny_gguf.py` both follow this table; the oracle's
comments carry the same line numbers. Header facts are from the real
`Muse-Glimmer-30B-UD-Q4_K_XL.gguf` (731 tensors; keys read with gguf-py).

| Item | What the GGUF graph does | Where |
| --- | --- | --- |
| Input row | `tok_embd` row (plain `get_rows`, dequantized to FP32, **no embedding scale**: `f_embedding_scale` is 0 and the arch sets none), then a weightless RMS norm `x / sqrt(mean(x^2) + eps)`. The norm sits after `build_inp_embd`, so it applies to raw embedding inputs (image features) too. | M:68-70, G:2575-2725 (scale only if `f_embedding_scale != 0`), H:238 |
| Norm form and eps | `ggml_rms_norm(x, f_norm_rms_eps)` then `* weight`. The weight is stored as `1 + w` (the converter adds 1 to the four per-layer norms; the final norm keeps `w`), so the graph multiplies by the stored value. `f_norm_rms_eps` is the single header value `layer_norm_rms_epsilon` (float32 9.99999747e-06). RMS sum accumulates in double, `scale = 1 / sqrtf(mean + eps)`. | M:91, M:154, M:180, G:1720-1742, C:31-34, C:54-56, O:4201-4218 |
| Post-norm eps | `ggml_rms_norm(cur, 1e-8f)` then `* weight`, for `attn_post_norm` and `ffn_post_norm`. **The 1e-8 is a constant in the graph, not read from the file** (the header has one eps key). | M:62-63, M:141-142, M:166-167 |
| q/k norm weights | Per head over head_dim: `ggml_rms_norm(eps)` then `* attn_q_norm` / `* attn_k_norm` (128 floats each, applied to every head). The converter writes `attn_q_norm` = `qk_scale_factor` (3.87) in every element and `attn_k_norm` = ones; the graph reads whatever the file holds, so a file with other values changes the model. | M:105-110, M:39-41, C:64-76 |
| Scale | No separate `qk_scale_factor` multiply: it lives in `attn_q_norm`. Scores use `kq_scale = 1 / sqrtf(head_dim)` = 0.0883883. | M:76, M:127-129 |
| RoPE | Only on layers where `hparams.is_swa(il)` (the sliding layers); the full-attention layers get no position information at all. Type `LLAMA_ROPE_TYPE_NORM`: interleaved pairs (2i, 2i+1) over all 128 dims (`n_rot` = key_length, no `rope.dimension_count` key). The converter un-permutes the q/k rows so the interleaved layout is correct. Angle `pos * freq_base^(-2i/128)` built as in `ggml_rope_cache_init`: start at `pos`, multiply by `powf(freq_base, -2/n_dims)` in float per pair; no YaRN, `freq_scale` 1, `attn_factor` 1. `freq_base` 500000 for every layer (`rope_freq_base_train_swa` defaults to the base). | M:87-88, M:112-124, M:9-10, L:2748-2753, L:1498-1527, L:3509-3534 (rope type), O:6274-6288, O:6360-6377, O:6442, O:6506, C:14-23, C:59-62 |
| Window and layer pattern | `sliding_window_pattern` 4 (one UINT32; an array of bools would also be read): layer `il` is sliding when `il % 4 < 3`, so 3, 7, ..., 51 are full attention. Sliding mask `LLAMA_SWA_TYPE_STANDARD`: key position `p0` is masked from query `p1` when `p1 - p0 >= n_swa`: the query sees exactly `n_swa` keys, itself included (keys `p1 - n_swa + 1 .. p1`); all layers are causal. | M:12-13, L:3905-3912, H:11-18, H:506-518, G:495-509 |
| Gate | `gate = attn_gate @ attn_norm_output` (the normed input, width heads x head_dim); after SDPA `cur = cur * sigmoid(gate)`, before `attn_output`. | M:94-102, M:132-137 |
| Attention | GQA (2 KV heads in the real file, 1 in the fixture), softmax in FP32 on the CPU backend, K/V cached after norm and RoPE (f16 by default in llama.cpp; the FP32 oracle keeps FP32). | M:127-130 |
| Residuals and post norms | `ffn_inp = post_norm(o_proj(...)) + layer_input`; `l_out = post_norm(ffn(ffn_norm(ffn_inp))) + ffn_inp`. | M:141-150, M:166-172 |
| MLP | `build_ffn(up, gate, down, SILU, PAR)`: `down(silu(gate(y)) * up(y))`, no bias, `y = ffn_norm(ffn_inp)` (`ffn_norm` is the pre-FFN norm tensor). | M:154-164, G:1943, G:1965-1980 |
| Head | `output_norm` (`rms(eps) * w`), `output.weight`, then `* logit_scale` (0.19611613), then softcap as `tanh(x * (1/cap)) * cap` with cap = `final_logit_softcapping` = 20 (applied only when the key is non-zero). `logit_scale` multiplies before the cap. | M:180-196, M:6-7 |
| Layer taps | `res->t_layer_inp[il] = inpL`: llama.cpp exposes the **input** of layer `il` for speculative drafts (`LLM_KV_TARGET_LAYERS`). Layer input `il` equals this engine's tap `il - 1` (the output of layer `il - 1`); `l_out-<il>` callbacks are the outputs (tap `il`). | M:79-80, M:171-174 |
| Tensor set | Per block 14: `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`, `attn_q_norm`, `attn_k_norm`, `post_attention_norm`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, `post_ffw_norm`; plus `token_embd`, `output_norm`, `output`. Shapes (GGUF order): matrices `{in, out}`, norms `{n}`. | M:21-55 |

### Differences from the transformers graph (section "Graph" above)

1. **Norm weights.** transformers computes `x * rsqrt(ms + eps) * (1 + w)` with
   the checkpoint's `w`; the GGUF holds `1 + w` (already added) and multiplies.
   Same function of the same numbers; a GGUF weight is never `1 + stored`.
2. **Post-norm eps.** Same value (1e-8) in both graphs, but transformers reads
   it from `post_norm_eps` in the config and llama.cpp hard-codes it. The
   header carries only `layer_norm_rms_epsilon` (1e-5), so a reader that took
   one eps for all four norms would be wrong by about `1e-5 / (2 ms)` of the
   post-norm contribution (percent level when `ms` is 1e-4..1e-3, as in the
   tiny fixture, whose test fails with 1e-5; negative control).
3. **q/k normalisation.** transformers: weightless RMS norm, then `q * 3.87`.
   GGUF: RMS norm times `attn_q_norm` (filled with 3.87 by the converter) and
   times `attn_k_norm` (ones). Equal on the real file; a different weight
   changes the GGUF result only, which is why the fixture randomises both.
4. **RoPE layout.** transformers: `rotate_half` (element i pairs with
   i + 64) on the stored rows. GGUF: interleaved pairs on rows the converter
   permuted back. Equivalent on the real file; a GGUF reader that applied
   `rotate_half` to the GGUF rows would be wrong. RoPE angles: transformers
   `1 / theta^(2i/d)` in float with a single `pos * inv_freq`; llama.cpp
   multiplies a running float angle (differences below 1e-6 rad at 24
   positions).
5. **Embedding norm for image features.** transformers scatters image features
   after the embedding norm; llama.cpp norms every input row, features
   included (M:68-70). The perception norm already leaves RMS 1, so the second
   norm changes the features by a factor `1 / sqrt(1 + 1e-5)` (about
   5e-6 relative); an engine that takes features from the vision path may skip
   it, and the difference is within the gates.
6. **Softcap arithmetic.** `tanh(x * (1/cap)) * cap` against
   `tanh(x / cap) * cap`: float rounding only.
7. **K/V precision.** llama.cpp defaults to f16 K/V and quantizes the
   activations of K-quant matmuls to Q8_K on the CPU (assumed, not read in this
   package); the FP32 oracle of this package does neither, so it is the
   oracle for the algebra, not a bit-level model of llama.cpp's CPU run.
8. **Tap meaning.** See the table row "Layer taps": llama.cpp's layer-input
   convention is one layer behind this engine's tap numbering.

### Tiny GGUF fixture (`tests/fixtures/tiny/tiny_q4.gguf`)

`tools/reference/make_tiny_gguf.py` writes it. Dimensions: hidden 256, 2 heads
x 128, 1 KV head, MLP 512, vocab 512, 8 layers, window 8, pattern 4, eps
9.99999747e-06, logit scale 0.1961161345243454, softcap 20, `freq_base`
500000, context 256. Q4_K everywhere except `output.weight`,
`blk.2.attn_output.weight` and `blk.5.attn_output.weight` (Q5_K); F32 norms,
`attn_q_norm` centred on 3.87, the others on 1 or 0.6 with random spread. It
carries a minimal 512-token gpt2 vocabulary (no real text), so llama.cpp b11719
opens it: `tools/reference/check_tiny_llama.py` ran its CPU build on it and got
the same greedy ids (8 of 8 on both cases) and top-1 at every position, with
last-position residual rel L2 0.010-0.029 and logits 0.016 / 0.036
(`docs/artifacts/tiny-q4-llama-crosscheck.json`; Q8_K activations and f16 K/V
explain the gap, and the post-norm eps control moves the taps by 0.009, so this
run cannot resolve that one term: its source is the line cited above). The test
`muse_glimmer.gguf_reference_tiny` reads it with the test-only reader
(`reference_gguf.{hpp,cpp}`); it is described in `docs/REFERENCE.md`.

## Quantized image input (package Q6, release 0.3.0)

The quantized model takes images through `mmproj-kquant.gguf` (unsloth,
`Muse-Glimmer-30B-GGUF` @ `faa5b025`) on the released BF16 tower; the tower,
the CPU preprocessing, the perception norm and the override rows are the ones
of "Vision input" above. Only the weights' source differs.

Header facts (read from the real file; `vision/mmproj_gguf.cpp` refuses any
other): `general.architecture = clip`, `clip.projector_type = muse-glimmer`,
`clip.vision.{block_count 50, embedding_length 1536, feed_forward_length 8960,
attention.head_count 16, patch_size 14, image_size 896, spatial_merge_size 2,
projection_dim 6656, attention.layer_norm_epsilon 1e-5, image_mean/std
[0.5 x3]}`; 809 tensors (16 per block + 9) of types Q4_K (200: attn_q, attn_k,
attn_out, ffn_up), Q6_K (100: attn_v, ffn_down), F32 (506: biases, norms,
patch and position tables) and BF16 (3: mm.0, mm.1, mm.2).

Mapping (GGUF `ne` is innermost first, so `ne = {in, out}` is the tower's
row-major `[out][in]`; every matrix maps without a transpose):

| GGUF | tower |
| --- | --- |
| `v.blk.N.attn_q/k/v/out.{weight,bias}` | `layers.N.attn.{q,k,v}_proj`, `attn.proj` |
| `v.blk.N.ffn_up/ffn_down.{weight,bias}` | `layers.N.mlp.fc1/fc2` |
| `v.blk.N.ln1/ln2.{weight,bias}` | `layers.N.norm1/norm2` |
| `v.pre_ln`, `v.post_ln` | `ln_pre`, `ln_post` |
| `v.position_embd.weight` `(1536, 1024)` | position table `[1024][1536]` (identical to the checkpoint's, measured) |
| `v.patch_embd.weight` `(14, 14, 3, 1536)` | patch embedding `[1536][1176]`, see below |
| `mm.0`, `mm.1`, `mm.2` (no biases) | adapter fc1, adapter fc2, vision projection |

Patch embedding (measured on the real files): the GGUF stores one temporal
slice, laid out `[out][channel][y][x]`; it equals the sum of the checkpoint's
two temporal slices (relative L2 0.0 against `sum_t W[:, t]`; cosine with
either single slice 0.997). An image reaches the tower as two identical
temporal frames, so the sum is equivalent. The loader gives each of the
tower's two slices half of the file's values (division by two is exact in
BF16), which keeps the tensor shape and the device code unchanged. The only
difference from the checkpoint path is that the sum is rounded to BF16 once.

Layer kinds are not in the file: the loader uses the official pattern (full
attention in layers 3, 7, ..., 47 and 49, window attention elsewhere), the
position table side 32, `rope_theta` 10000 and the feature norm eps 1e-5 of
`config.json` as constants (they are checked only indirectly, by V-Q).
F32 tensors are rounded to BF16 (nearest even; the checkpoint's BF16 values
survive F32 exactly). Q4_K and Q6_K are dequantized in FP32 on the CPU
(`vision/kquant_dequant.hpp` over the vendored `ggml_dequant.cpp`) and rounded once to BF16.

The preprocessing of llama.cpp (resize filter, size rule) is not claimed to
equal the torchvision Lanczos path used here; V-Q uses a 448 x 448 image
that needs no resize.
