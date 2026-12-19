# Muse Glimmer 1.5 answer checks on Strix Halo

These checks compare Meta’s [official INT4 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa)
with two [Unsloth targets](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/1491ead86f7115fd71108463163dbe4382e749d1).
All runs used a Radeon 8060S (gfx1151), Gufo cf78175 and the extension’s
exact prefill path on 2026-12-19, without a drafter. All models received
the same input IDs. The initial Unsloth captures used a newer probe that
supports the Q8_0 file’s four-dimensional tensors with trailing singleton axes.
When we reran Meta INT4 on `python01_0` and `reasoning04_2`, both
probe builds produced bit-identical next-token logits across all 202,048
vocabulary entries for each prompt.

The [fixture and scorer](../tools/reference/quality.py) include eight
short-answer prompts and 24 multiple-choice questions. Each set is evenly
split between Python 3.13 outputs and reasoning. The first run used two of
the eight short-answer prompts. We added six separate prompts before
testing Unsloth and kept the original two inputs and scores for Meta.
All prompts and answer keys were fixed before their respective tests.
Model training overlap is unknown.

## Short answers

The model generated freely with the default `<|start|>assistant` prefix,
low reasoning effort and a 192-token budget. Each question requests an
exact result. We compared the first turn’s completed user-facing answer
with the key after trimming whitespace. Missing, truncated or incorrectly
formatted answers fail. The probe continues past the end of turn (EOT).
The scorer discards those later tokens and never prints reasoning or
executes generated code.

| Mode | Python (of 4) | Reasoning (of 4) | Exact (of 8) | Wrong (of 8) | Incomplete (of 8) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Meta INT4 | 4 | 4 | 8 | 0 | 0 |
| Meta INT4 + W4A8 | 3 | 4 | 7 | 0 | 1 |
| Unsloth Q8_0 | 3 | 4 | 7 | 0 | 1 |
| Unsloth UD-Q4_K_XL | 4 | 4 | 8 | 0 | 0 |
| Unsloth UD-Q4_K_XL + W4A8 | 4 | 4 | 8 | 0 | 0 |

All completed answers were correct. On the Python list rotation question,
Q8_0 and Meta W4A8 both exhausted the 192-token budget without finishing.
With FP32 inputs Meta INT4 and UD each finished at token 181. UD with
W4A8 finished at token 187. Eight short prompts cannot establish a
general coding quality ranking.

With FP32 inputs UD and Meta INT4 matched token for token on all eight
prompts through the first EOT (1,083 generated IDs). Against Meta INT4,
Meta W4A8 matched one entire sequence and Q8_0 matched none. These
comparisons include all generated tokens through EOT or the cap. The
later UD W4A8 run used 1,107 tokens through EOT. We compared its final
answers and token counts only.

On the two original prompts (Python / reasoning), token counts through
EOT were 120 / 98 for Meta INT4, 120 / 104 for Meta W4A8, 120 / 98 for
Meta W4A8 with global Q4 KV, 120 / 98 for Unsloth UD, 127 / 98 for UD
W4A8 and 132 / 107 for Q8_0. All six answered both correctly. The
global Q4 KV configuration was only included in this original pair
and the multiple-choice test.

## Multiple choice

Each prompt ends at `<|start|>assistant to=user<|message|>`. This bypasses
free-form reasoning. We select the largest of the four next-token logits
for A–D (IDs 45–48), breaking ties alphabetically. The scorer verifies
that each letter takes one token followed by EOT at this boundary.

Each question appears twice. The second version moves C, D, A, B into
positions A, B, C, D. **Both correct** requires a correct answer in both
orders. **Same answer** counts the same underlying option selected both
times, including consistent mistakes. The rotations are paired observations.
Each order has three correct keys at each letter per topic.

| Mode | Python original / rotated (of 12) | Reasoning original / rotated (of 12) | Total original / rotated (of 24) | Both correct (of 24) | Same answer (of 24) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Meta INT4 | 5 / 8 | 5 / 7 | 10 / 15 | 8 | 9 |
| Meta INT4 + W4A8 | 5 / 7 | 5 / 5 | 10 / 12 | 7 | 9 |
| Meta INT4 + W4A8 + global Q4 KV | 5 / 8 | 5 / 6 | 10 / 14 | 8 | 11 |
| Unsloth Q8_0 | 7 / 6 | 6 / 5 | 13 / 11 | 9 | 11 |
| Unsloth UD-Q4_K_XL | 5 / 8 | 5 / 7 | 10 / 15 | 8 | 9 |
| Unsloth UD-Q4_K_XL + W4A8 | 5 / 8 | 4 / 7 | 9 / 15 | 7 | 8 |

The unrestricted top token was always A–D and there were no tied choice
maxima. With 12 correct B keys per 48 prompts, the six modes chose B
25, 25, 23, 18, 25 and 23 times in table order. With FP32 inputs, Meta
INT4 matched UD on all 48 choices. Meta INT4 matched Q8_0 on 36 and
both Meta W4A8 modes on 44 each.

Q8_0 got three more correct answers than Meta INT4 in the original order
and four fewer in the rotated order. Reordering often changed the answer.
With only 24 distinct questions, one item changes an order's score by 4.2
percentage points. These results do not establish an advantage for Q8_0.

## Comparability

The default path uses FP32 projection inputs and binary16 KV storage.
[W4A8](W4A8.md) quantizes projection inputs to INT8. The global Q4 KV
experiment also packs global KV entries to four bits and keeps binary16
KV storage for sliding-window attention. The initial UD run used FP32
projection inputs and generic Q4_K kernels. In a separate follow-up, we
ran both suites on UD with W4A8 after adding support for its
uniform scales and tiling the 416 layer matrices. That run used the same
input files, checked by SHA-256, and the same 192-token budget. These
[checkpoints differ](QAT.md) in more than bit width, so the results
compare the particular files and settings.

The three GGUF headers had identical vocabularies of 202,048 entries,
token types, 439,802 merges, special token IDs and 17,034-byte chat
templates. Unsloth omits the `add_eos_token` flag that Meta sets to false.
The scorer uses Meta’s chat template with low reasoning effort and the
date 2026-12-19. The probe accepts raw input IDs. The scorer rerenders
every prompt, checks the echoed IDs and verifies the first greedy ID
against finite full-vocabulary logits.

## Reproduce

Set `INT4` to the [native INT4](INT4.md) tokenizer directory containing
`config.json`, `tokenizer.json`, `tokenizer_config.json` and
`chat_template.jinja`. Set `GGUF`, `Q8` and `UD` to the respective Meta
INT4, Unsloth Q8_0 and Unsloth UD-Q4_K_XL GGUF files. The test used
Transformers 5.17.0, NumPy and Safetensors. Run from the extension checkout
with `muse_glimmer_q4_probe` on PATH. It logs each completed row. Keep raw
dumps private because they contain generated IDs.

```bash
set -euo pipefail
work=$(mktemp -d)
quality=(python3 tools/reference/quality.py --model "$INT4" --dir "$work")
"${quality[@]}" prepare
probe=(stdbuf -oL muse_glimmer_q4_probe --context 8192 --taps none)
capture_answers() {
    local mode=$1 model=$2
    shift 2
    "${probe[@]}" --gguf "$model" "$@" --greedy 1 \
        --ids-file "$work/ids.safetensors" --out "$work/$mode.safetensors"
    "${probe[@]}" --gguf "$model" "$@" --greedy 192 \
        --ids-file "$work/free.safetensors" --out "$work/$mode-free.safetensors"
    if [[ $mode != w4a8kv ]]; then
        "${probe[@]}" --gguf "$model" "$@" --greedy 192 \
            --ids-file "$work/extra.safetensors" --out "$work/$mode-extra.safetensors"
    fi
}
capture_answers q4 "$GGUF"
capture_answers w4a8 "$GGUF" --w4a8
capture_answers w4a8kv "$GGUF" --w4a8 --kv q4-global
capture_answers q8 "$Q8"
capture_answers ud "$UD"
capture_answers udw4a8 "$UD" --w4a8
"${quality[@]}" score --runs q4 w4a8 w4a8kv q8 ud udw4a8
"${quality[@]}" score --free --runs q4-free w4a8-free w4a8kv-free q8-free ud-free udw4a8-free
"${quality[@]}" score --extra --runs q4-extra w4a8-extra q8-extra ud-extra udw4a8-extra
```

The two original input files were byte-identical across both rounds.

| File | Rows | Tokens | SHA-256 |
| --- | ---: | ---: | --- |
| `ids.safetensors` | 48 | 11,148 | `fc24f7345b9408acefd62e0af44aa9fe74caf1058f30e9255eeffa19cd76783f` |
| `free.safetensors` | 2 | 409 | `0aa03d25bbe20bf2f698b87cc105dd68c57f58696e164c95298f2581fb15013f` |
| `extra.safetensors` | 6 | 1,240 | `5d5b091da7d1afef28f1794d8ea3f87d392dacf523a3ff2d5b7ae38fcf5db820` |
