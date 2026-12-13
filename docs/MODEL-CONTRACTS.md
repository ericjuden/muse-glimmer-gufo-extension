# Model contracts: the Muse-Glimmer text graph as implemented

Own work (MIT). Specification: transformers 5.17.0
`models/muse_glimmer/modeling_muse_glimmer.py` (line numbers below refer to it)
and `masking_utils.py`. Implemented by `src/muse_glimmer/reference.cpp` (test
only, FP32, scalar) and checked against `tests/fixtures/tiny/capture_fp32.safetensors`
(test `muse_glimmer.reference_tiny`). The device engine must reproduce the same
graph; the reference is the arbiter for semantics, the real-weights capture for
precision.

Evidence labels: **measured** = observed by running transformers or the
reference on compute-host; **read** = taken from the modeling file.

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
