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
