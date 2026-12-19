# Muse Glimmer 1.5 INT4 answer checks on Strix Halo

These checks compare model arithmetic on the same short inputs. The
[fixture and scorer](../tools/reference/quality.py) contain 12 Python 3.13
output questions and 12 logic or quantitative reasoning questions. Each
topic has three correct answers at each letter position. All items and
keys were fixed before testing and held out from extension tuning. Model
training overlap is unknown.

## Results

Changing the choice order affected many more answers than changing the
arithmetic. Each pair of modes agreed on **44 of 48** letter choices
for identical inputs. After reordering the options, only **9 to 11 of
24** questions kept the same answer within a given mode.

| Mode | Python original / rotated (of 12) | Reasoning original / rotated (of 12) | Total original / rotated (of 24) | Both correct (of 24) | Same answer (of 24) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 5 / 8 | 5 / 7 | 10 / 15 | 8 | 9 |
| W4A8 | 5 / 7 | 5 / 5 | 10 / 12 | 7 | 9 |
| W4A8 + global Q4 KV | 5 / 8 | 5 / 6 | 10 / 14 | 8 | 11 |

All 144 unconstrained first tokens fell within A–D and there were no
ties. The model favored B, choosing it 25, 25 and 23 times respectively
out of 48. Exactly 12 prompts per mode had B as the correct answer.

All three modes passed **both short-answer checks** under the normal
chat template. These two simpler questions test whether the model
follows an exact output format and completes an answer within 192
tokens. This sample is too small to measure relative quality.

| Mode | Python tokens to first EOT | Reasoning tokens to first EOT |
| --- | ---: | ---: |
| Default | 120 | 98 |
| W4A8 | 120 | 104 |
| W4A8 + global Q4 KV | 120 | 98 |

All runs used Meta’s [official 1.5 INT4 Q4_K target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa)
on a Radeon 8060S (gfx1151), Gufo cf78175 and the extension’s exact
prefill path on 2026-12-19. The default uses FP32 projection inputs and
a binary16 KV cache. [W4A8](W4A8.md) quantizes projection inputs to INT8.
The last configuration also packs global KV entries to four bits.
Sliding-window attention keeps binary16 KV storage in all three modes.

## Method

The tokenizer renders a single user message with the official 1.5
template, low reasoning effort and date 2026-12-19. For multiple choice,
each prompt ends at `<|start|>assistant to=user<|message|>`. The scorer
checks that the template continues with a single token for any of A–D
(IDs 45–48) followed by EOT. It selects the largest of the four logits
at that position and breaks ties alphabetically. The scorer also counts
how often an A–D token wins over the entire vocabulary.
The choice test bypasses free-form reasoning.

Each item runs again with choices C, D, A, B relabeled A, B, C, D.
**Both correct** requires a correct answer in both orders. **Same answer**
counts selection of the same underlying option in both orders, including
consistent mistakes. The rotated items are paired observations. With
only 24 distinct items, a single change moves the original score by 4.2
percentage points. These results cannot rank general coding ability or
predict long-context behavior.

Two separate short-answer prompts use the normal generation prefix
`<|start|>assistant` and 192 greedy tokens. They ask for the distinct
initial letters of a word list in insertion order and the adult ticket
count in a price puzzle. The scorer compares the completed user-facing
answer in the first turn with an exact key after trimming whitespace.
Missing or truncated answers fail. The probe keeps decoding after EOT,
so the scorer discards later tokens. It never prints reasoning or executes
generated code.

## Reproduce

Use the in-tree HIP Q4 probe with an 8,192-token context and no drafter.
Set `INT4` to the [native INT4](INT4.md) tokenizer directory containing
`config.json`, `tokenizer.json`, `tokenizer_config.json` and
`chat_template.jinja`. Set `GGUF` to the INT4 target file.
The test used Transformers 5.17.0, NumPy and Safetensors. Run from the
extension checkout with `muse_glimmer_q4_probe` on PATH. It logs each
completed row. Keep raw dumps private because they contain generated IDs.

```bash
set -euo pipefail
work=$(mktemp -d)
quality=(python3 tools/reference/quality.py --model "$INT4" --dir "$work")
"${quality[@]}" prepare
choice=(--context 8192 --taps none --ids-file "$work/ids.safetensors" --greedy 1)
stdbuf -oL muse_glimmer_q4_probe --gguf "$GGUF" "${choice[@]}" \
    --out "$work/q4.safetensors"
stdbuf -oL muse_glimmer_q4_probe --gguf "$GGUF" "${choice[@]}" \
    --w4a8 --out "$work/w4a8.safetensors"
stdbuf -oL muse_glimmer_q4_probe --gguf "$GGUF" "${choice[@]}" \
    --w4a8 --kv q4-global --out "$work/w4a8kv.safetensors"
"${quality[@]}" score --runs q4 w4a8 w4a8kv
"${quality[@]}" score --runs w4a8 w4a8kv

free=(--context 8192 --taps none --ids-file "$work/free.safetensors" --greedy 192)
stdbuf -oL muse_glimmer_q4_probe --gguf "$GGUF" "${free[@]}" \
    --out "$work/q4-free.safetensors"
stdbuf -oL muse_glimmer_q4_probe --gguf "$GGUF" "${free[@]}" \
    --w4a8 --out "$work/w4a8-free.safetensors"
stdbuf -oL muse_glimmer_q4_probe --gguf "$GGUF" "${free[@]}" \
    --w4a8 --kv q4-global --out "$work/w4a8kv-free.safetensors"
"${quality[@]}" score --free --runs q4-free w4a8-free w4a8kv-free
```

The 48 choice rows contain 11,148 tokens, with 218–271 per input.
The two free prompts contain 219 and 190 tokens. Only input IDs go to
the inference probe. The scorer independently rebuilds each prompt,
checks the echoed IDs and verifies the first greedy ID against finite
full-vocabulary logits. SHA-256 digests of the input files follow.

| File | SHA-256 |
| --- | --- |
| `ids.safetensors` | `fc24f7345b9408acefd62e0af44aa9fe74caf1058f30e9255eeffa19cd76783f` |
| `free.safetensors` | `0aa03d25bbe20bf2f698b87cc105dd68c57f58696e164c95298f2581fb15013f` |
