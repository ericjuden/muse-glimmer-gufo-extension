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

## The quantized reference: llama.cpp b11719 on the CPU, capture `q4v1`

Release 0.3.0 serves `Muse-Glimmer-30B-UD-Q4_K_XL.gguf` (Q4_K and Q5_K matrices, F32 norms). The oracle for that
file is llama.cpp tag **b11719**, commit `5aeac37a35b44fde4bdffaec9159f2fcb253b622`, CPU backend only, on the same
GGUF. It is a reference for tests and never part of the manifest. llama.cpp quantizes activations to Q8_K before
the K-quant dot on the CPU, so the device (FP32 activations) is compared with the margin-aware gates Q-T2, Q-T3 and
Q-T5, not bit for bit.

Build recipe (clone on one machine, build on the compute host, no nix build, no network at build time):

    git clone --depth 1 --branch b11719 https://github.com/ggml-org/llama.cpp        # commit 5aeac37a3
    rsync -a --exclude .git llama.cpp/ <host>:<work>/muse-q4-llama/src/
    # on the host, inside the checked toolchain shell, under the build lock, MemoryMax=32G, 24 jobs:
    nix develop <work>/sdk/checked-profile --command bash -c '
      cmake -S <work>/muse-q4-llama/src -B <work>/muse-q4-llama/build -DCMAKE_BUILD_TYPE=Release \
        -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF &&
      cmake --build <work>/muse-q4-llama/build -j24 \
        --target llama-cli llama-server llama-tokenize llama-mtmd-cli llama'

Two details of this recipe: (1) without `-DLLAMA_USE_PREBUILT_UI=OFF` the b11719 tree tries to download Web UI
assets from the network at build time and the build stops; the UI is not needed here. (2) The tree was copied
without `.git`, so `--version` prints "build 0, commit unknown": the commit above comes from the tag, and the
payload writes it into `capture.json`. The result has no GPU backend library (the capture tool refuses a build
that does).

The capture tool `tools/reference/llama_capture.cpp` (adapted from the medgemma extension's `llama_logits.cpp`,
same author) is built against that tree by `tools/reference/build_llama_capture.sh <llama.cpp build dir>`. It
reads int32 ids, evaluates each prompt in one batch with logits at every position (n_gpu_layers 0, default f16
K/V cache, flash attention at the library default `auto`), and writes the tensors named as in `v1`:
`ids.<p>`, `top1.<p>`, `margin.<p>` (top-1 minus top-2 logit at every position), `logits_last.<p>`,
`taps.<p>` ([6, 6656], the last-position residual `l_out-<n>` after layers 1, 13, 25, 37, 49 and 51; layer 51 is
the last block before the final norm), `greedy.<p>` (32 ids from its own greedy loop on the same context, no EOS
stop, lowest index on ties) and `greedy_margin.<p>`. The graph of this architecture
(`src/models/muse-glimmer.cpp`) names every layer output `l_out`, so the taps exist. The v1 tap set differs
(`[0, 13, 25, 37, 50, 51]`, with 51 the post-norm output), so T5 is only ever computed against `q4v1`'s rows.

`tools/reference/make_q4v1.py` writes the inputs (the ids stored in the v1 capture and the bridge-rendered prompt
strings of its `capture.json`), runs the **Q-T1** check (`llama-tokenize -f <string> --no-escape --ids --no-bos`,
special tokens parsed, on the 8 rendered strings against the v1 ids) and writes `capture.json` and the `DONE`
marker. `DONE` is written only with all 8 prompts and Q-T1 passing. The kit payload is
`tools/dev/payloads/muse-q4-ref.sh` (CPU lane, `need_GiB` 8: the GGUF is only mapped); the information runs
(`tools/reference/llama_extras.py`: DFlash drafted run on `prompts_draft.json`, image run with the mmproj) follow
the capture and never decide its exit code.

Gate names against `q4v1`: `compare_reference.py --gates Q-T2,Q-T3,Q-T5` (aliases of T2, T3, T5, same
thresholds), and `--drift-vs v1 --v1 <v1 capture>` adds the agreement of the reference and of the device dump
with the BF16 capture (top-1 over all positions and over margin >= 1.0, greedy identical cases and first
difference). The drift is information, not a gate.

## The quantized reference for Q5 and Q6: captures `q5v1` and `q6v1`

Release 0.4.0 also serves `Muse-Glimmer-30B-UD-Q5_K_XL.gguf` (21,789,618,976 B, sha256
`97a66c4b41d9e778af7cdfa43508e08dbf765fb5049b740c69ad815e5191c637`) and `Muse-Glimmer-30B-UD-Q6_K_XL.gguf`
(26,265,362,976 B, sha256 `fb5f80d110c4fa932cc652e70873c0bd12c0954009038aa675e65086104c2739`). Their oracle is the
same llama.cpp b11719 CPU build as for `q4v1` (recipe above), run on the same file the device loads. The captures
use the same 8 prompts, the same token ids (the ones stored in the BF16 `v1` capture; Q-T1 passes 8 of 8 on both
files), the same taps (`l_out` 1, 13, 25, 37, 49, 51, last position), logits, 32 greedy ids with `greedy_margin`
and the same capture tool; only the model file differs. Layout: `<ref>/q5v1/{capture.safetensors,capture.json,DONE,draft_llama.json}`
and the same for `q6v1`. Hashes of the capture files:

| capture | capture.safetensors sha256 |
| --- | --- |
| q5v1 | `4d8caf8864b87f40ae29abf18744a02290a33208b60a4cd045b21303167211b1` |
| q6v1 | `16bcc21fda6233ba4bf4b89235064e0587b03e010d894db15a10bb274aa6c6b6` |

`docs/artifacts/reference-q5v1.json` and `reference-q6v1.json` are the scrubbed `capture.json` files;
`draft_llama-q5.json` and `draft_llama-q6.json` the drafted runs.

Payload: `tools/dev/payloads/muse-q2-ref.sh` (CPU lane, `need_GiB` 8: the GGUF is only mapped), one file per job,
chosen by `MUSE_Q2_FILE=q5|q6`. The capture runs in two stages so that a cut job still leaves something usable: stage A
(`system`, `arithmetic`, `factual`, the three shortest chat prompts) is published at once to `<ref>/<label>/` with a
`PARTIAL` marker and no `DONE`; stage B (the other five) is merged in (`make_q4v1.py merge`), `PARTIAL` goes away and `DONE`
is written (only with all 8 prompts and Q-T1 passing). Then the DFlash drafted run (prose, toolcall, maximum 15) runs
for information. The drafter file is the Q4 directory's `dflash-kquant.gguf`.

    runtime-test -- env MUSE_Q2_FILE=q5 LANE=cpu WAIT=3600 bash --noprofile --norc \
      <kit>/gpu_job.sh muse-q2-ref-q5 <kit>/payloads/muse-q2-ref.sh 5400 8

Checks (measured, on the compute host): `compare_reference.py --gates Q-T2,Q-T3,Q-T5` of each capture against itself
passes all three. Information: the Q5 and Q6 captures against `q4v1`: top-1 agreement over all positions 0.9807 for
both; greedy ids identical on 5 of 8 (`factual` at position 3, `french` at 26, `multiturn` at 4, all at a reference
margin below 0.5); the worst residual distance at the taps is 0.77 (Q5) and 0.73 (Q6), so the three files are
different references and must not be exchanged. Q5 against Q6: top-1 1.0, greedy ids identical 8 of 8.

Drafted run (llama-server, `--spec-type draft-dflash`, maximum 15, greedy, 256 tokens), acceptance rate per drafted
token: Q5 prose 0.21, toolcall 0.33; Q6 prose 0.22, toolcall 0.27 (Q4: 0.20 and 0.38). The drafted ids equal the plain
ids only for Q6 prose; llama.cpp's drafted ids differ from its own undrafted ids (as for Q4), so they are an
acceptance reference, not an id reference.

**CPU decode speed, a CPU number only.** llama.cpp b11719, 16 threads, plain run, prose prompt: Q5 1.30 tokens/s,
Q6 1.28 tokens/s. Both jobs ran at the same time and another lane job overlapped (`overlap` marker in the kit output),
so these figures are measured under CPU and memory-bandwidth load and are not clean; the toolcall prompt (a 658-token
prompt, slower still) gave 0.52 and 0.72 tokens/s. They say nothing about the device. Prompt reading on the CPU
server ran at about 1.5 tokens/s in the drafted run.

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
the vendored `ggml_dequant.cpp`) and checks it against the capture (relative L2 <= 1e-5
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

## Layer-by-layer exact run and llama.cpp's `l_out` of every layer (package M6)

`tools/reference/exact_layers.cpp` (target `muse_glimmer_exact_layers`, test-only, never in a provider) is the
exact CPU run of the GGUF graph for a real file: the file is mapped read-only; for each layer it dequantizes that
layer's tensors (about 2.3 GB of FP32 for the 30B model), runs every row of every prompt through it with the
double-accumulating arithmetic of `reference.cpp`, and frees it; the process stays under 8 GiB. Output per prompt:
`resid.<case>` [52][T][6656] (the residual after each layer at every position) and `ids.<case>`. The matrix product
splits its output rows over a worker pool that the tool provides (`SetReferenceParallel`); every output is one
sequential sum, so the result does not depend on the thread count.

`llama_capture --all-layers` (also `--kv f16|f32`, `--flash auto|off`) writes the same layout from llama.cpp b11719:
`resid.<case>` holds `l_out-0` .. `l_out-51` at every position (the last block's output is not cut to the last
row because logits are requested at every position). It is built as a second binary, `llama_capture_layers`, in the
same CPU-only build tree (`build_llama_capture.sh <build> <binary> <src>`), so the q4v1 tool is not replaced.
Both files and their hashes: `docs/artifacts/exact.DONE.txt`, `llama.DONE.txt`. Payloads
`muse-q2-bisect-exact.sh` and `muse-q2-bisect-llama.sh` (`# lane: cpu`, need 8 GiB) in `docs/RECIPES.md` section 9.

