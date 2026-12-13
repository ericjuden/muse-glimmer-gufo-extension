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
