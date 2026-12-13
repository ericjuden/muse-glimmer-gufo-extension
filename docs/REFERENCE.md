# Reference capture and parity scoring (P2)

The oracle for the device engine is transformers 5.17.0
`MuseGlimmerForConditionalGeneration` on the official BF16 weights: CPU,
`dtype=torch.bfloat16`, eager attention, local files only, no remote code.

## Files

| File | Purpose |
| --- | --- |
| `tools/reference/prompts.json` | Frozen before any model output was seen: 8 chat prompts, 2 raw-text lens prompts, 1 synthetic image prompt, 14 tokenizer/template conversations, tokenizer texts |
| `tools/reference/synthetic_image.py` | `pattern_v1(448)`: the deterministic test image (no download); `tests/fixtures/reference/synthetic-448.png` is the committed copy |
| `tools/reference/capture_tokenizer.py` | Goldens: `tests/fixtures/tokenizer_goldens.json`, `chat_goldens.json` (needs only the small model files) |
| `tools/reference/capture_reference.py` | The v1 capture: `capture.safetensors`, `capture.json`, `DONE` |
| `tools/compare_reference.py` | Scores gates T1, T2, T3, T5, V1, V2, V3, L1 from a device dump in the capture's tensor layout |
| `tools/reference/publish_capture_json.py` | Copies `capture.json` to `docs/artifacts/reference-v1.json` with host paths scrubbed |
| `tools/dev/payloads/muse-ref-v1.sh` | Kit payload that runs the capture as a CPU-lane job |

## Chat template facts (verified against transformers, see the goldens)

- The template starts with `bos_token` (`<|begin_of_text|>`, id 200000); encode a
  rendered chat with `add_special_tokens=False` (BOS appears exactly once).
- With no system message it renders a default system block that includes
  `Knowledge cutoff: 2026-01-04.` and, because HF defines `strftime_now`,
  `Current date: <today>.`. The goldens and the capture fix `current_date` to
  `2026-12-13`; the C++ `RenderChat` passes the local date unless the caller
  gives one, which is what HF does at run time. Every prompt is therefore at
  least about 50 tokens long.
- The template also prints `Reasoning strength: high.` unless a
  `reasoning_strength` variable says otherwise. The mapping from the host's
  effort levels (minimal and low to `low`, medium to `medium`, higher to `high`,
  reasoning off to `low`) is assumed: the model card names no other values.
- An image part renders as the single token `<|patch|>` (id 200092). The
  processor expands it to `<|image_start|>` + N x `<|patch|>` + `<|image_end|>`,
  with N = grid_t * grid_h * grid_w / 4 (256 for the 448 x 448 test image). The
  engine's image path (P6) must do the same expansion.
- Tool definitions and tool calls render too (covered by goldens) but 0.1.0
  refuses tool requests.

## Residual taps

`hidden_states[l + 1]` equals the output of decoder layer `l` for `l < 51`.
transformers ties the last entry `hidden_states[52]` to the **final-norm
output**, so layer 51's residual is taken with a forward hook on the layer, as
the Jacobian lens fit does. The capture checks both facts and records them in
`capture.json` (`tap_check`). Taps are FP32 copies of BF16 layer outputs.

## Greedy generation

The capture uses its own loop with the KV cache (no EOS stop, lowest index on
ties) so that every prompt has exactly 32 (chat) or 16 (image) ids and a
margin per step; `greedy_hits_eos` records whether an EOS id occurs in them.

## Running

The real capture needs about 64 GB of RAM: a kit job on the CPU lane (see the
header of `tools/dev/payloads/muse-ref-v1.sh`). A dry run on a small random
model that the script builds itself needs under 16 GiB:

    python3 -I tools/reference/capture_reference.py --tiny --model-dir TOKENIZER_DIR --out-dir OUT

with `HIP_VISIBLE_DEVICES=`, `ROCR_VISIBLE_DEVICES=` and `CUDA_VISIBLE_DEVICES=`
set to empty (the script refuses otherwise). `--skip-vision` and `--skip-lens`
skip those parts; the lens part is skipped with a recorded reason when the
lens file is absent.

Scoring a device dump:

    python3 -I tools/compare_reference.py --reference REF_DIR --device dump.safetensors --report report.json

Exit 0: all requested gates ran and passed; 1: a gate failed; 2: no failure but
some gate did not run.

## GGUF reference (package q4/cpuref)

A second, test-only oracle for the quantized file: `tools/reference/make_tiny_gguf.py`
builds `tests/fixtures/tiny/tiny_q4.gguf` (random valid Q4_K / Q5_K blocks) and
`tiny_q4_capture.safetensors` (ids, taps, logits, greedy ids of cases `short`
and `window`, the sliding mask, SHA-256 of gguf-py's dequantization of every
tensor, probes of Q6_K and Q8_0 blocks). The graph is written in FP32 torch from
llama.cpp b11719's `muse-glimmer.cpp`, not from this repository's C++
(`docs/MODEL-CONTRACTS.md`, "GGUF graph, as read from llama.cpp b11719").

    python3 -I tools/reference/make_tiny_gguf.py --llama-cpp LLAMA_CPP_B11719 \
        --out tests/fixtures/tiny [--fp32-out tiny_q4_fp32.safetensors]

`LLAMA_CPP_B11719` is a clone of `https://github.com/ggml-org/llama.cpp` at tag
`b11719` (only its `gguf-py/` is used). Environment on the compute host: the
a Python 3.13 environment with torch 2.14.1 (CPU), numpy 2.5.3 and
safetensors, no network. `muse_glimmer.gguf_reference_tiny` runs the C++
`ReferenceEngine` from the GGUF (`LoadGgufReference`, CPU dequantization in
`reference_dequant.cpp`) and checks it against the capture (relative L2 <= 1e-5
on every tap and the logits, greedy ids equal, incremental append equal to one
full append to 1e-6, dequantization equal to gguf-py bit for bit) and runs eight
negative controls (the four named in the plan: q-norm weight ignored, post-norm
eps 1e-5, attention gate dropped, a Q5_K tensor read as Q4_K; plus RoPE on a
full-attention layer, window + 1, softcap dropped, embedding norm dropped),
each of which must break the comparison. `ReferenceEngine` also implements
`DraftHost` (`gguf/draft_host.hpp`: `EmbedRows`, `HeadArgmax`).

`tools/reference/check_tiny_llama.py` runs the real llama.cpp b11719 CPU build
(package q4/ref's `llama_capture`) on the same tiny GGUF and compares last-position
residuals, logits and greedy ids with the oracle: information, not a gate
(`docs/artifacts/tiny-q4-llama-crosscheck.json`).
