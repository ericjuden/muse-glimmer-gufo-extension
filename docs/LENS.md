# The Jacobian lens (release 0.2.0)

Labels: **written** / **compiled** / **cpu-tested** / **measured** / **assumed**. Device results (gfx1151, 2026-12-13)
are in section 9, each with its kit output directory: gate L1 passes after one fix round (top-1 agreement 0.973, mean
top-1 probability difference 0.0012), and `gufo serve decision` answers `POST /v1/systemone`.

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
  soft-cap is monotone, so rankings are those of `W_U * norm(J_l h_l)`; probabilities need it. `norm` and `W_U` are
  the engine's own head (the code path of the model's logits, BF16 output); `c` and the cap are then applied in
  **FP32**, `z = 20 * tanh((c * head) / 20)`, the order and precision of the lens reference
  (`Engine::LensHeadReadout`). The model's own logits instead round every soft-cap step to BF16, as transformers does in
  the model's forward (`Engine::HeadReadout`); near `z` of 5 to 10 that step is 0.03 to 0.06 and turned close lens
  candidates into exact ties (section 9, fix round 1).
* `J_l h_l` means the matrix times the column vector: row `i` of `J_l` is the target coordinate `i`. In memory,
  `y[i] = sum_j J[i][j] * h[j]`; `J^T h` is the wrong orientation (the test `muse_glimmer.lens_reference_tiny` has a
  negative control for it).
* `model_top` is the softmax of the model's own logits from `h_51` (BF16 soft-cap, `HeadReadout`): the model's own
  next-token distribution at the same positions, as generation sees it. Layer 51 (the anchor) is accepted in `layers`
  and is read out with `J = I` through the lens formula, so its `readout` rows and `model_top` can differ in the last
  digits and in the order of near-ties.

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
  0.05 GB: about 61 GB device memory. **Measured** (section 9): peak GTT 61.48 GB in the served process and
  61.31 GB in the parity test; `hipMemGetInfo` reports 63.58 GiB in use on the device after load (device-wide).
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
| `muse_glimmer.gpu.lens_tiny` | device J product against the scalar one (D1, D2); with the HIP engine in the tree, the whole service on the device (D3) | **measured**: passed (D1 worst relative L2 1.6e-7, gate 1e-5; D3 241 of 252 cells) |
| `muse_glimmer.gpu.lens_parity` | gate **L1** against the lens part of the v1 capture: top-1 agreement at least 95% over the captured (layer, position) cells and mean absolute top-1 probability difference at most 0.02; also prints the lens math alone, the anchor, the agreement by the reference's own top-1/top-2 margin and timings; `GUFO_MUSE_GLIMMER_LENS_DUMP` writes every cell | **measured**: passed after fix round 1 (0.973, 0.0012); failed before it (0.912) |

Fixtures: `tests/fixtures/lens/` (written by `tools/reference/make_lens_fixtures.py` in the compute host reference environment: `torch.save`
files and the golden read-out; provenance in `tests/fixtures/PROVENANCE.md`).

## 8. Limits and honest caveats

* Only text positions were fitted. Image-token positions, tool or reasoning-channel markup and positions before about
  16 are outside the fit.
* The fit's stop rule was not reached; the final identity distance is about 0.2375.
* The lens was fitted on bf16 transformers; the device engine follows the same bf16 rounding points, but drift is
  measured by L1 only on two captured prompts of 11 tokens each (1,122 cells). Every one of those positions is below
  16, outside the fitted range; L1 is a parity gate (device against the reference), not a quality measure of the lens.
* 30 of the 1,122 cells differ in their top-1. 29 are a swap of the two leading candidates; in the 30th the
  reference's top-1 is tied for first on the device and the lower id was listed first. In all 30 the reference's top
  two probabilities differ by at most 0.014 (`docs/artifacts/lens-parity-cells.tsv`). 15 of them are cells where the
  reference's own top two are exactly tied, so either order is right.
* 2,048 tokens per prompt, 4,096 read-out rows per request.

## 9. What was and was not run

Code round (CPU only, GPU hidden): `muse_glimmer.lens_file`, `lens_file_real` (on the real file), `lens_contract`,
`lens_reference_tiny`, 15 of 15 with the rest of the CPU suite (`docs/evidence/ctest-lens.log`, and after the fix
below `docs/evidence/ctest-lens-fix1.log`).

Device round, 2026-12-13, gfx1151, Linux 7.4.0-rc6, Gufo 0.41.0 SDK, through the compute
host's GPU job kit. Kit output directories are named below as `out/<step>-<UTC time>`; the logs are copied, host paths
replaced, under `docs/evidence/device/` and the response bodies under `docs/artifacts/`.

| Step | Kit output | Result |
| --- | --- | --- |
| `muse_glimmer.gpu.lens_tiny` | `out/muse-lens-tiny-20261213T022953Z` | **passed**: D1 worst relative L2 1.63e-7 (gate 1e-5) over every layer and 1, 3 and 1030 rows; D2 lazy/eager residency; D3 top-1 agreement with the CPU reference service 241 of 252 cells (gate: half) (`lens-tiny.log`) |
| L1, run 1 (`muse_glimmer.gpu.lens_parity`, real weights and lens) | `out/muse-lens-u2-20261213T034234Z/parity` | **failed**: top-1 agreement 0.9118 (gate 0.95), mean top-1 probability difference 0.0027 (gate 0.02). Lens math alone (the reference's own residuals through the device J and head) 0.9135, anchor 22 of 22: the engine's drift was not the cause (`lens-parity-run1.log`) |
| Fix round 1 | commit "Lens read-out: soft-cap in FP32 as the lens reference does" | every disagreeing cell of run 1 that was checked had the device's top two at exactly the same probability where the reference had a margin of 0.05 to 0.11 in `z`: the device read-out rounded each soft-cap step to BF16 (the model's own path). `Engine::LensHeadReadout` now applies `c` and the cap in FP32 to the head's BF16 output, as the reference does; `HeadReadout` (the model's logits, gate G5) is unchanged |
| L1, run 2 | `out/muse-lens-u2-20261213T040239Z/parity` | **passed**: 1,122 cells (2 prompts x 51 layers x 11 positions), top-1 agreement **0.9733** (gate 0.95), mean top-1 probability difference **0.0012** (gate 0.02), mean top-10 overlap 0.979. By the reference's own margin `z = log(p1/p2)`: exact ties 22 of 37, `0 < z < 0.05` 95 of 105, `z >= 0.05` 975 of 980. Lens math alone 0.9813, probability difference 1.3e-5, and 105 of 105 and 980 of 980 outside exact ties. Anchor (`model_top`) 22 of 22 (`lens-parity.log`, `docs/artifacts/lens-parity-cells.tsv`) |
| `gufo serve decision`, run 2 | `out/muse-lens-u2-20261213T040239Z/serve` | **passed**: SDK-route install of 0.2.0 into an empty store, `--model <model dir> --muse-lens <lens dir>` on loopback; ready (`GET /v1/models`) after **12.0 s** (57 GB of weights from local disk, J uploaded eagerly from page cache). `POST /v1/systemone` with `"The Eiffel Tower is located in the city of"`, `layers: "all"`, `positions: "last"`, `top_k: 10`: HTTP 200, 51 rows, **0.65 s**; the layer-50 top-1 is " Paris" (0.776). The same text with `layers: [10, 30, 50]`, positions 0 to 7: HTTP 200, 24 rows, **0.35 s** (`lens-serve.log`, `docs/artifacts/lens-requests.json`, `lens-response-*.json`) |
| Memory | both runs | peak GTT **61.48 GB** in the served process, 61.31 GB in the parity test; `hipMemGetInfo` in use after load 63.58 GiB (device-wide); the host process held about 4.9 GiB resident when serving |
| Load in the parity test | run 2 | 54.1 s, of which the J upload 31.1 s: the lens file was partly read over the network mount (it had dropped out of page cache); the served process, reading it from page cache, was ready in 12.0 s |

Speed numbers are not clean: the kit marked both device jobs with `overlap` (CPU-only jobs of other models ran beside
them). Run 1 of the served path used the BF16 soft-cap; its requests answered too (1.35 s and 0.42 s), and its
response bodies are kept as `docs/artifacts/lens-run1-*.json` for comparison.

**Measured build and released tree.** The measured build is development commit `5708830` (the fix commit, then on
development `main` at `4b04da7`). Release 0.2.0 is that work merged onto the 0.1.0 tree (development `main` at
`1f0c73c`, published as `373d39a`); the merged development head is `c42b2de`, and the commits after it change
documents and development-tool comments only. Compiled sources that differ between `5708830` and `c42b2de`: `src/muse_glimmer/hip/engine_hip.hip`
(one line break inside the `SoftcapF32` call of the lens read-out; the same tokens), `src/muse_glimmer/runner.cpp`
(the text runner's 16 MiB RAM-cache claim and its cold-start reconcile at position 0, both from 0.1.0's device round;
the lens provider has its own decision runner in `lens_provider.cpp` and calls neither) and
`tests/vision/gpu_vision_test.cpp` (an optional feature dump, test only). No source on the lens path changed (engine
forward pass and taps, head read-out, J product, lens service and runner, weight loader, lens reader, tokenizer,
`extension.cmake`), so L1 and the served path were not rerun on the merged head. The install by URL of the tagged
0.2.0 commit sends one lens request and one text request through the installed module on the GPU; it runs after
tagging (a commit cannot record a check of itself) and its result is in the registry pull request.

**Not run:** prompts in the fitted regime (128-token WikiText prompts, positions 16 and later), image-token positions,
`messages` requests through the chat template on the device, `gufo decide`, prompts longer than 11 tokens on the
device, more than 51 rows per request, repeated-load or long-running behaviour, a speed measurement with the
machine to itself, and `gufo model install muse-glimmer-30b-jlens` followed by serving by name (the runs used local
directories holding the pinned files).
