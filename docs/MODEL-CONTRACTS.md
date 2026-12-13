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
