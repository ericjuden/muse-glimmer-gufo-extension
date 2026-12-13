# The Jacobian lens (release 0.2.0)

Labels: **written** / **compiled** / **cpu-tested** / **measured** / **assumed**. Nothing on this page is measured on a
GPU yet; section 9 lists what was and was not run.

## 1. What it is

`eyes-ml/Muse-Glimmer-30B_jacobian-lens` (Apache-2.0, pinned at revision
`71d8434fbd38c8b5d70e1ff1ff2095d5da926c34`) is a *Jacobian lens* (J-lens) for Muse-Glimmer-30B: for each of 51 source
layers `l` (0 to 50) one `6656 x 6656` binary16 matrix `J_l` that carries a residual-stream vector from layer `l` into
the basis of the final layer (51). Reading `J_l h_l` through the model's own head shows which tokens the activation
is poised to be verbalized as (the J-space / global-workspace method; reference implementation
`anthropics/jacobian-lens`, fitter `neuronpedia_utils/jlens` at `7724688`).

The provider `muse_glimmer_jlens` (capability `decision`, model id `muse-glimmer-30b-jlens`) runs a prompt through the
same GPU text engine as `muse-glimmer-30b` and answers, for the layers and positions asked for, the lens top-k and
the model's own next-token top-k. It is served by `gufo serve decision` at `POST /v1/systemone` and by `gufo decide`.
There is no CPU provider: the J product and the head run on the GPU, and the scalar CPU code in the repository
(`lens_reference.cpp`, `reference.cpp`) is linked into tests only.

## 2. The read-out (what is computed)

```
prob(token) = softmax( 20 * tanh( c * W_U * norm( J_l h_l ) / 20 ) )      c = 0.19611613513818404 = 1 / sqrt(26)
```

* `h_l` is the residual stream after decoder layer `l`: engine tap `l`, equal to transformers `hidden_states[l + 1]`
  for `l < 51`. The final layer's `h_51` is the **raw** residual, before the final norm.
* `norm` is the model's final RMS norm (plain `x * rsqrt(mean(x^2) + 1e-5) * weight`), `W_U` the untied `lm_head`
  (202,048 x 6,656), `c` the output multiplier and `20 * tanh(./20)` the logit soft-cap of the model's own head. The
  soft-cap is monotone, so rankings are those of `W_U * norm(J_l h_l)`; probabilities need it. `norm`, `W_U`, `c` and
  the cap are the engine's head read-out (`Engine::HeadReadout`), the code path that produces the model's own logits.
* `J_l h_l` means the matrix times the column vector: row `i` of `J_l` is the target coordinate `i`. In memory,
  `y[i] = sum_j J[i][j] * h[j]`; `J^T h` is the wrong orientation (the test `muse_glimmer.lens_reference_tiny` has a
  negative control for it).
* `model_top` is the same softmax of `norm(h_51)`: the model's own next-token distribution at the same positions.
  Layer 51 (the anchor) is accepted in `layers` and is read out with `J = I`.

### Where the facts come from (read, not run)

Read in the fitter source (`hijohnnylin/neuronpedia` @ `7724688`, `jlens/`), recorded 2026-12-13:

| Question | Answer | Source |
| --- | --- | --- |
| Hook point of `h_l` | forward hook on `layers[l]`, the block's **output**; so `hidden_states[l + 1]` for `l < 51`; the target is block 51's output, pre final norm | `hooks.py` `ActivationRecorder`, `lens.py` `record_at`, `fitting.py` (target layer = last) |
| `hidden_states[52]` | transformers ties it to the final-norm output; it is **not** `h_51`: use the hook (this extension's tap 51) | `docs/REFERENCE.md` (`tap_check`) |
| Orientation | `lens_l(h) = unembed(J_l @ h)`; `transport` computes `h @ J.T` | `lens.py` docstring and `transport` |
| Unembed dtype | the residual is cast to the `lm_head` dtype (bf16) before the final norm. The engine's `HeadReadout` rounds its FP32 rows to BF16 the same way | `hf.py` `unembed` |
| BOS | prompts were encoded with the tokenizer's defaults (`add_special_tokens=True`); Muse's `tokenizer.json` post-processor prepends `<|begin_of_text|>` (200000) to a single sequence, so every fit prompt began with BOS. `text` requests are encoded the same way | `hf.py` `encode`; `tokenizer.json` `TemplateProcessing` |
| Fitted positions | the average over positions `16 .. seq_len - 2` only: the first 16 positions (attention sinks) and the last position are excluded. A 128-token prompt gives 111 valid positions, as the card says | `fitting.py` `valid_position_mask`, `SKIP_FIRST_N_POSITIONS = 16` |
| Soft-cap and multiplier | the fitter's own `unembed` applies the soft-cap but not the multiplier `c`; the card's formula, and this extension, apply both (as the model does). The multiplier does not change rankings | `hf.py` `unembed`; card |

The plan assumed `h_l` = tap `l`; the source confirms it, so nothing changed.

**Consequence for use:** the lens is meaningful at positions of about 16 and later, in prompts of the fitted kind
(raw text, 128 tokens). Position 0 (BOS) and the first few tokens are outside the fitted distribution; the response
does not hide them, the reader should. The lens was fitted on text positions only; image-token positions are untested.

## 3. The fit (from the model card)

| | |
| --- | --- |
| Fitter | `neuronpedia_utils/jlens/fit_lens.py` @ `7724688` (the Neuronpedia adaptation of the official `jlens` demo) |
| Checkpoint | `eyes-ml/Muse-Glimmer-30B` @ `97e6fe0` (a clean duplicate of `meta-models/Muse-Glimmer-30B`) |
| Corpus | WikiText-103 (`wikitext-103-raw-v1`, train), re-chunked to about 2000-character prompts |
| Prompts | 900, `max_seq_len` 128, 111 valid positions each |
| Target layer | the final layer |
| Precision | bf16 transformers `a61d9a5` (5.16.0.dev0), J stored as float16 |
| Stop rule | `--stop_at_delta 1e-3` (10-prompt smoothed mean, at least 100 prompts): **not reached**. The run ended at the `--n_prompts` cap with a smoothed change of about 1.5e-3 |
| Final identity distance | `||J - I||_F / sqrt(d)` about 0.2375, flat over the tail |
| Compute | about 109 s per prompt, about 27.5 h on one H100 |
| Artifact | `Muse-Glimmer-30B_jacobian_lens.pt`, 4,518,854,369 bytes, "published as fitted" |

The lens is a working artifact; the card says so. This extension reads it as published and adds no claim about its
quality beyond the parity gate below.

## 4. The file format and the reader

`Muse-Glimmer-30B_jacobian_lens.pt` is a `torch.save` zip: 57 entries, all stored (no compression), a zip64 end
record, `data.pkl` (3,772 bytes, pickle protocol 2) and `data/0 .. data/50`, each 88,604,672 bytes. `data.pkl` is
`{"J": {0: T0, ..., 50: T50}, "n_prompts": 900, "source_layers": [0..50], "d_model": 6656}`; each `T` is
`torch._utils._rebuild_tensor_v2` over a `torch.HalfStorage`, shape `(6656, 6656)`, stride `(6656, 1)`, offset 0
(inspected in this file with Python's `pickletools`, 2026-12-13).

`src/muse_glimmer/lens/lens_file.{hpp,cpp}` reads it without torch and without executing anything. The zip directory
and a pickle reader restricted to 27 opcodes and 3 globals (`torch._utils._rebuild_tensor_v2`, `torch.HalfStorage`,
`collections.OrderedDict`) come from `pt_reader.*` (the same author's `qwen38-jlens-gufo-extension`, Apache-2.0).
Opening the file maps it and reads the directory and `data.pkl` only, never the 4.5 GB of matrices (the real-file test
touches two cache lines of matrix data and took 15 s on the first, cold run over the network mount). It yields `d_model`, `n_prompts`, `source_layers` and per layer
the dtype, shape, entry name and absolute byte range, handles `J` as a dict of matrices or as one stacked `(n, d, d)`
tensor, and refuses: any other opcode (pickle protocol 4 stops at `FRAME`), any other global (`os.system`), any other
storage dtype, a non-contiguous or offset tensor, a duplicated or missing layer, extra top-level members, a
big-endian file, a matrix that ends past the end of the file, and a `d_model` other than the model's.

## 5. The device path

* `J` stays binary16 on the GPU: 51 x 88,604,672 = 4,518,838,272 bytes, copied once at load in 16 MiB steps through a
  pinned staging buffer.
* One layer at a time is widened (binary16 to FP32, exact) into a 177,209,344-byte FP32 scratch and applied by one
  `hipblasSgemm`: `Y = H J^T` for up to 1,024 rows per call. Products of binary16 values are exact in FP32; the only
  rounding is the GEMM's FP32 accumulation (gate D1: relative L2 against a double-accumulating CPU product at most
  1e-5).
* The engine's head read-out then turns all rows of a request into probabilities in one call. The rows travel
  host - device - host between the GEMM and the head (26,624 bytes per row); nothing of the read-out arithmetic runs
  on the CPU.
* Memory (computed): text weights 55.9 GB, K/V for 2,048 positions 0.1 GB, J 4.5 GB, scratch 0.18 GB, row buffers
  0.05 GB: about **61 GB** device memory, **assumed** until measured (the plan's 66 GB figure counted a larger
  context).
* One prompt pass per request, with taps only at the requested layers and at layer 51; only the last row is
  read back when only the last position is asked for.

## 6. The request and response

`POST /v1/systemone` (or `gufo decide`), schemas in `schemas/lens.*.schema.json`, code in `lens_contract.cpp`.

```json
{"text": "The Eiffel Tower is located in the city of", "layers": [10, 30, 50], "positions": "last", "top_k": 10}
```

| Member | Meaning |
| --- | --- |
| `text` / `messages` / `tokens` | exactly one. `text` is raw text, BOS first, no chat template (as fitted). `messages` is `[{role, content}]` (system, user, assistant; content a string or text parts) through the model's chat template, `add_generation_prompt` default false. `tokens` is a list of ids used as given |
| `layers` | `"all"` (default: the 51 source layers) or a list from 0 to 51 (51 = the anchor, read out with `J = I`); returned ascending |
| `positions` | `"last"` (default), `"all"` or a list of positions (0-based); returned ascending |
| `top_k` | 1 to 50, default 10 |
| `op` | `"lens"` (default) or `"info"` (lens metadata and limits) |
| `model` | the host's, ignored |

Limits: layers x positions at most 4,096 rows; prompt at most 2,048 tokens; top_k at most 50. Errors are HTTP 400 with
a message that starts `<code>: ` and says what to change (`too_many_rows: 51 layers x 81 positions = 4131 rows; the
limit is 4096 (ask for fewer layers or positions)`); codes are listed in `schemas/lens.error.schema.json`.

Response:

```json
{"contract": "muse-glimmer-jlens/1", "op": "lens",
 "tokens": [{"index": 0, "id": 200000, "token": "<|begin_of_text|>"}, ...],
 "anchor_layer": 51, "layers": [10, 30, 50], "positions": [10], "top_k": 10,
 "readout": [{"layer": 10, "position": 10, "top": [{"id": 1234, "token": " Paris", "prob": 0.31}, ...]}, ...],
 "model_top": [{"position": 10, "top": [{"id": 1234, "token": " Paris", "prob": 0.74}, ...]}],
 "lens": {"n_prompts": 900, "d_model": 6656}}
```

`readout` is layer-major (layers ascending), then position. `token` is the token as the decoder writes it alone, with
ill-formed UTF-8 (a fragment of a character) replaced by U+FFFD. `prob` is over the whole vocabulary, so the ten
probabilities of a row need not sum to 1.

Field names agree with the sibling `qwen38_jlens` extension (`op`, `text`, `messages`, `tokens`, `layers`,
`positions`, `top_k`, `anchor_layer`, `readout[].layer/position/top[].id/token`); this extension reports `prob` (a
probability, what the engine's head returns) where that one reports logit and log-probability.

Options: `--muse-lens <dir or .pt>` (the lens component of `muse-glimmer-30b-jlens` installs it), plus the host's
`--model` and `--port`. The engine is opened with room for 2,048 positions. Calls are serialised by the host.

## 7. Tests

| Test | What | State |
| --- | --- | --- |
| `muse_glimmer.lens_file` | torch-file reader on tiny files from `torch.save` (dict and stacked layouts, byte ranges, five refusals) | cpu-tested |
| `muse_glimmer.lens_file_real` | the real file's directory and pickle (exit 77 without `GUFO_MUSE_GLIMMER_LENS`) | cpu-tested on the real file |
| `muse_glimmer.lens_contract` | parser, limits, response golden, schemas against the parser | cpu-tested |
| `muse_glimmer.lens_reference_tiny` | tiny model, P3 reference engine, scalar J: top-k ids equal and probabilities within 1e-5 of the python read-out (float64 numpy on transformers captures); `J = I` reproduces the model's own top-k at the final layer; negative controls (`J^T`, no lens) differ | cpu-tested |
| `muse_glimmer.gpu.lens_tiny` | device J product against the scalar one (D1, D2); with the HIP engine in the tree, the whole service on the device (D3) | written, compiled; not run |
| `muse_glimmer.gpu.lens_parity` | gate **L1** against the lens part of the v1 capture: top-1 agreement at least 95% over the captured (layer, position) cells and mean absolute top-1 probability difference at most 0.02; also prints the lens math alone, the anchor and timings | written, compiled; not run |

Fixtures: `tests/fixtures/lens/` (written by `tools/reference/make_lens_fixtures.py` in the compute host reference environment: `torch.save`
files and the golden read-out; provenance in `tests/fixtures/PROVENANCE.md`).

## 8. Limits and honest caveats

* Only text positions were fitted. Image-token positions, tool or reasoning-channel markup and positions before about
  16 are outside the fit.
* The fit's stop rule was not reached; the final identity distance is about 0.2375.
* The lens was fitted on bf16 transformers; the device engine follows the same bf16 rounding points, but drift is
  measured by L1 only on two captured prompts.
* 2,048 tokens per prompt, 4,096 read-out rows per request.

## 9. What was and was not run (code round, 2026-12-13)

Run on the compute host, CPU only, GPU hidden: `muse_glimmer.lens_file`, `lens_file_real` (on the real file),
`lens_contract`, `lens_reference_tiny`; the HIP lens target and both GPU tests were compiled and linked.
**Not run:** anything on a GPU (D1 to D3, L1), the load of the 57 GB model, any request through `gufo serve decision`,
memory and speed.
