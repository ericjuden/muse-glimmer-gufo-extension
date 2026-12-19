# Muse Glimmer 1.5 on Strix Halo

These measurements come from a Ryzen AI Max+ 395 with Radeon 8060S
(gfx1151), 128 GB shared memory and local NVMe storage on 19 December
2026. The follow-up build uses Gufo `cf78175` (API 0.3.117) with
[reasoning option forwarding](https://github.com/gufo-org/gufo/pull/2190)
and [explicit draft control](https://github.com/gufo-org/gufo/pull/2191).
The [build instructions](BUILD15.md) cover the standalone SDK and
the patched host. All new GPU work runs inside the existing extension.

## Prefill and decode measure different work

On a lightly loaded Strix Halo, the official Meta INT4 pair with W4A8
processed **353 new tokens/s at 2K** and **312 at 8K**. The two W4A8
runs were within 1% at all three lengths. Decode depends on how
many proposals the target accepts. A fast formatted completion says
little about the speed of an open-ended paragraph.

| New tokens | Meta W4A8, fixed 8 | Time | Unsloth W4A8, adaptive 15 | Time | Unsloth FP32 inputs, adaptive 15 | Time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 365.0 t/s | 1.40 s | 367.4 t/s | 1.39 s | 157.6 t/s | 3.25 s |
| 2,048 | 352.8 t/s | 5.80 s | 351.5 t/s | 5.83 s | 152.0 t/s | 13.47 s |
| 8,192 | 311.5 t/s | 26.30 s | 310.4 t/s | 26.39 s | 142.7 t/s | 57.42 s |

These are single observations on [the paired FFN build](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/14df2a4911ce2db292b2b3eab4ea920a8935e266).
The [prefill CSV](evidence/device/glimmer15-prefill.csv) records the
official pair as `ppmeta` and the Unsloth pair as `pp18`.
On [the preceding build](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/d89d91546eff36261fbf12a0dc8d670135eb66cc)
(`pp16`) the 512-token W4A8 run reached 367.8 t/s. CPU-intensive jobs
then started on this shared APU. The unchanged W4A8 path measured 194.8
and 173.9 t/s at 2K and 8K. At 8K the median sampled GPU clock was
1,208 MHz in the busy run and 2,403 MHz in the quieter run. All
sweeps used the same balanced ACPI profile and automatic GPU clock
management on Linux 7.4.0-rc6. We did not change power limits.

Times in this table are prompt length divided by reported throughput.
The CSV also gives the surrounding cache acquire and teardown timestamps
from the Gufo log. Host busy percentage is estimated from the surrounding
five-second `/proc/stat` samples, counting idle and I/O wait as inactive.
GPU clocks are the median of samples inside that log interval with
at least 80% GPU activity. Short tests sometimes have no such samples.
These samples describe concurrent load. We did not measure power or memory bandwidth.

## Which settings to start with

For speed on the measured workloads, start with the official INT4 file
and the matching DFlash-2 assistant. One set of files supports both modes.
Use `--muse-w4a8 --muse-draft-max 8` for fast prompt processing. Try
`--muse-draft-adaptive --muse-draft-max 15` without W4A8 for highly
predictable continuations. If you have Unsloth’s INT4 pair, the same
kernels apply. Changing input precision can change the generated text.

These [paired FFN build](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/14df2a4911ce2db292b2b3eab4ea920a8935e266)
runs used the same [two fixtures](../tools/reference/prompts_draft.json)
and 256 generated tokens each. The second table gives the undrafted
rate followed by the drafted rate and the number of proposals accepted
out of those verified. The sampler still selects each token on the target.

| File, inputs, DFlash-2 maximum | Prose prefill (186 tokens) | Prose decode | Formatted prefill (944 tokens) | Formatted decode |
| --- | ---: | ---: | ---: | ---: |
| Unsloth INT4, FP32, adaptive 15 | 1.27 s | 31.29 t/s | 6.36 s | 74.18 t/s |
| Meta INT4, FP32, adaptive 15 | 1.27 s | 31.29 t/s | 6.28 s | 75.25 t/s |
| Unsloth INT4, W4A8, fixed 8 | 0.51 s | 28.13 t/s | 2.58 s | 44.48 t/s |
| Meta INT4, W4A8, fixed 8 | 0.51 s | 49.05 t/s | 2.58 s | 43.74 t/s |

| Run | Prose t/s, alone → drafted | Accepted | Rounds | Formatted t/s, alone → drafted | Accepted | Rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ud18` | 13.96 → 31.29 | 174/420 | 80 | 13.75 → 74.18 | 230/306 | 24 |
| `m18` | 13.94 → 31.29 | 174/420 | 80 | 13.75 → 75.25 | 230/306 | 24 |
| `ud18w` | 14.41 → 28.13 | 151/827 | 104 | 14.33 → 44.48 | 192/499 | 63 |
| `m18w` | 14.41 → 49.05 | 195/463 | 60 | 14.34 → 43.74 | 191/510 | 64 |

With FP32 inputs the two files produced identical token IDs and
verification counts. With W4A8 the two targets alone ran at virtually
the same speed. Both generated sequences differed across exports.
On prose, the 60 versus 104 rounds explain why the same GPU kernels
delivered different throughput. On the formatted request Meta's
FP32-input mode had the highest decode rate. Including prefill, Meta
W4A8 at maximum 8 took approximately 8.43 s and FP32 inputs at adaptive
15 took 9.68 s. These estimates add prefill and 256 divided by decode
rate. They exclude loading, tokenization and HTTP.

### Does a smaller draft help?

We repeated the two prompts with W4A8. A cap of seven lets the anchor
and proposals fit in eight rows. On prose it took 66 verification rounds
instead of 60. The extra rounds outweighed the smaller blocks.

| Run | File and maximum | Prose t/s | Formatted t/s |
| --- | --- | ---: | ---: |
| `m18h` | Meta fixed 7 | 45.73 | 44.23 |
| `m18h` | Meta fixed 8 | 48.56 | 43.54 |
| `m18wa` | Meta adaptive 8 | 49.58 | 44.22 |
| `m18wa` | Meta adaptive 15 | 48.52 | 45.84 |
| `ud18wa` | Unsloth adaptive 8 | 28.62 | 44.40 |
| `ud18wa` | Unsloth adaptive 15 | 26.81 | 46.70 |

The 49.58 t/s result came from a single prompt. The two fixed-8
observations on the same prose were 49.05 and 48.56 t/s. A larger
sample would be needed to distinguish a small gain from run variation.

## Which files to install

- [Meta INT4](INT4.md) is the original trained INT4 export. Use this
  for a reproducible baseline or if you already have the packed weights.
- [Unsloth UD-Q4_K_XL](UNSLOTH.md) stores the same 4-bit codes in our
  [sample](QAT.md). Its reconstructed weights more often round to the
  trained BF16 values. This measures file conversion. It cannot tell
  you whether one model answers more questions correctly.
- [Unsloth Q8_0](UNSLOTH.md) comes from a different checkpoint. It
  needs 33.22 GB for the target and draft at 8,192 positions, compared
  with 18.22 GB for either INT4 pair, before image processing, runtime
  allocations and other users of system memory.

Each profile supplies a matching DFlash-2 assistant. Do not select
an assistant by the size of its file. The Q8_0 release also quantizes
the assistant's codebook and other tensors stored at higher precision
in the INT4 release. Use the component names in [the lock file](../models.lock.json).
The [answer checks](QUALITY15.md) test the target without speculation.

## Fresh prompt processing

Set `MODEL` to the [UD-Q4_K_XL directory](UNSLOTH.md) with its matching
DFlash-2 assistant and tokenizer. Run this in Bash with the
[benchmark build](BUILD15.md) on `PATH`. Both modes use FP16 KV.
The standard mode uses FP32 projection inputs. [W4A8](W4A8.md)
quantizes the target’s projection inputs to INT8.

Each measurement starts a new process with one synthetic prompt.
A repeated prompt in the same process can reuse a prefix. Check that
the provider logged exactly one prefill, with zero reuse and the
requested number of new tokens. The CSV preserves run order. The example
groups runs by prompt length.

```bash
set -euo pipefail
logs=$(mktemp -d)
for n in 512 2048 8192; do
  for mode in standard w4a8; do
    flags=()
    if [[ $mode == w4a8 ]]; then flags+=(--muse-w4a8); fi
    log="$logs/$mode-$n.log"
    gufo bench --model "${MODEL:?}/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" \
      --muse-ctx 16384 \
      --muse-draft-max 15 --muse-draft-adaptive "${flags[@]}" \
      -p "$n" -r 1 2>&1 | tee "$log"
    test "$(grep -c 'muse_glimmer: prefill ' "$log")" = 1
    grep -Fq "muse_glimmer: prefill prompt_tokens=$n reused=0 appended=$n" "$log"
  done
done
```

For the official pair, point `MODEL` at the Meta directory and use
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` with
`--muse-w4a8 --muse-draft-max 8` in place of the adaptive and mode
flags. Use the directory containing both tokenizer JSON files for
`--muse-tokenizer`, or omit the option for automatic discovery.

Read the `pp` row in tokens per second. Gufo divides the prompt count
by its prefill time. These lengths fill whole 64-token chunks. The
device path waits for the target and DFlash-2 context updates on every
chunk. This includes preparing the assistant’s cache. Model loading,
prompt construction and the single token Gufo generates after prefill
are outside this timer. Short tails and runs with drafting disabled
can leave GPU work pending when the timer stops.

## Method

The [DFlash-2 benchmark](DFLASH2.md) invokes the extension's serving
code (`Session` and `SpecDecoder`) directly with
two [fixed prompts](../tools/reference/prompts_draft.json), greedy
sampling, an empty prefix and a cap of 256 output tokens. Prose has
186 prompt tokens. The formatted tool request has 944. No tool runs.
Both fixtures use the 1.5 template default of xhigh. The generated IDs
include reasoning and channel markers. The HTTP tests below use low
effort and finish at the stop token.
The decode rate divides all generated IDs by the time from the first
selection through final device synchronization. Loading, tokenization,
the HTTP scheduler and prefill are outside that interval. Prefill counts
already-tokenized input through the end of `Session::Prefill` and a
device synchronization. DFlash-2 can defer processing the final short
block until the first draft. The benchmark checks
each drafted token sequence against the same target running without
drafting. Different weights, activations or cache formats may change
the output and the fraction of proposals accepted.

Set the target, assistant, tokenizer and prompts as in [DFlash-2](DFLASH2.md).
For the Unsloth filenames see [the component table](UNSLOTH.md).
From a build with the extension tests enabled, run

```sh
muse_glimmer_gpu_dflash_test --bench --loop served --narrow on \
  --dump plain.safetensors
muse_glimmer_gpu_dflash_test --bench --loop served --narrow on \
  --w4a8 --dump int8.safetensors
```

Omit the second command on Q8_0. Use repeated `--bench-max` arguments
to select specific draft lengths. The undrafted control runs first.
The [run table](evidence/device/glimmer15-strix.csv) includes SHA-256
digests of the prompt and output IDs as contiguous little-endian int32
arrays. It also records rounds, proposals and accepted tokens. The
CSV uses decimal seconds, tokens per second and integer counts.

To check the results, redirect each command's stdout and stderr to a
`.log` beside its `.safetensors` file with the same base name. Run
`python3 -I tools/reference/draft_table.py plain.log int8.log > runs.csv`
with NumPy and safetensors installed. The [script](../tools/reference/draft_table.py)
checks the token arrays against the undrafted controls, rejects different
prompts across runs and writes the same columns as the published table.

## Comparing the two INT4 pairs

With FP32 inputs, the [answer checks](QUALITY15.md) found identical generated IDs through
end of turn on eight free responses. DFlash-2 made the same number of
proposals and accepted the same number at every tested maximum on the
two speed prompts. This includes the formatted request at maximum 15,
where both assistants got 231 proposals past verification in 23 rounds.
The complete five-width captures had SHA-256
`163d58e7fce1fbef068b96ad07c7491028eb3ae81b7bff62dd299c1688a5df90`.

The [selection criteria](QUALITY.md#selecting-an-int4-pair) use maximum 3
for prose and 15 for the tool request with default FP32 projection inputs.
Both pairs ran on [the same extension build](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/769224340749f470aceef2205b7b301fdaf7af8d).
The initial sweep began under heavy CPU contention. CPU load decreased
over the first pair and had settled before the reverse-order repeat.
The final column sums prefill and generation for both answers, using
the rounded rates and times.

| In run order | Prose tokens/s | Tool tokens/s | Prose prefill (s) | Tool prefill (s) | Both answers (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `udfp` | 18.36 | 55.32 | 2.37 | 7.93 | 28.87 |
| `metafp` | 23.59 | 69.27 | 1.32 | 6.69 | 22.56 |
| `metafp2` | 27.65 | 68.97 | 1.32 | 6.67 | 20.96 |
| `udfp2` | 27.46 | 69.06 | 1.33 | 6.67 | 21.03 |

The quieter pair split the two decode wins by less than one percent.
That is too close to recommend downloading different weights for speed.
**UD-Q4_K_XL was the initial tuning target** because it reconstructs more of
the trained INT4 values after BF16 rounding at the same size. Meta
remains the control. Its official files are reproducible from the
packed checkpoint and its sampled target FP32 relative L2 error is
lower before rounding. Both exports pass the same uniform-block check.

## When INT8 activations change the ranking

The [installed-tokenizer benchmark](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/7560681e1ab5138398c6bfee44d8c1a9997ca263)
reads the chat template from the target GGUF. The prompt hashes match
the earlier tests. The following comparison keeps the draft maximum at
8 on both prompts. The first two rates in each row are the controls
without DFlash-2 and the last two are the drafted rates in tokens/s.

| File, W4A8 enabled | Prose alone | Tool alone | Prose drafted | Tool drafted |
| --- | ---: | ---: | ---: | ---: |
| Unsloth (`udint8`) | 13.76 | 13.27 | 25.66 | 40.74 |
| Meta (`metaint8`) | 13.83 | 13.28 | 44.59 | 40.12 |

**Meta wins this prose comparison.** Its drafter and target accepted
195 of 463 proposed tokens over 60 rounds, compared with Unsloth's
151 of 827 over 104 rounds. The undrafted targets took similar time,
and the tool prompt took 64 vs 63 rounds. The two targets generated
different answers on both prompts with W4A8 enabled. Each matched its
own undrafted control. This is a reason to measure draft acceptance on
your own workloads before changing files.

## Q8 with DFlash-2

On the same benchmark build the Q8_0 pair (`q8fp`) reached its best
observed decode rate on both prompts at maximum 7. Both short CPU
compilations and tests shared the machine during this sweep. Repeat
within your deployment environment before treating small gaps as stable.

| Maximum | Prose tokens/s | Tool tokens/s |
| ---: | ---: | ---: |
| 0 | 7.51 | 7.06 |
| 3 | 17.72 | 20.72 |
| 4 | 18.98 | 23.35 |
| 7 | 19.92 | 27.66 |
| 8 | 17.32 | 24.51 |
| 15 | 18.84 | 25.76 |

The control and every drafted width produced the same IDs per prompt.
Q8 required 50 rounds on the tool prompt at maximum 15, versus 23 for
either INT4 file with FP32 inputs. We found no quality win on the small
[answer set](QUALITY15.md) to offset the slower decode or larger allocation.

## What changed during tuning

The [earlier paired-attention build](DFLASH2.md) with FP32 projection inputs
reached 25.16 tokens/s on prose at maximum 3 and 51.66 on the tool
prompt at maximum 15. The next experiment took Meta's per-token INT8
activation scheme into the HIP kernels. The table follows that change
on **Meta INT4 with draft maximum 8**. Each row is a single run.

| Run | Projection path | Prose tokens/s | Tool tokens/s | Tool prefill (s) |
| --- | --- | ---: | ---: | ---: |
| `prewmma` | INT8 dot products | 35.39 | 26.44 | 7.81 |
| `wmma` | Matrix instructions for wider batches | 35.65 | 30.46 | 3.72 |
| `crop` | Skip unused work in the 8 and 9 row kernels | 42.36 | 36.16 | 3.31 |
| `mixed` | Also compress the 13 global KV layers | 23.90 | 29.02 | 3.40 |

The first three captures are byte-identical across both prompts and
maxima 0, 3, 4, 8 and 15. The complete files share SHA-256
`8b4dc9aca2617257dc2d3b9814fadf96a515d659dbca85f058733218adf194fa`.
The last row generated different responses.
It reduces the target cache by 286 MiB at 32,768 positions. Keep
[cache quantization](W4A8.md) off when optimizing for these short prompts.

The next round moved the target's hidden-state transfers to the GPU
during prompt processing, fused normalization and activation packing,
and reorganized keys for tiled attention. In a separate pair of
profiled runs ([before](evidence/device/glimmer15-r1toolprofile.log), [after](evidence/device/glimmer15-tiledprof.log)) the attention stage went
from 31.19 to 11.57 ms per verification round. The tool response took
23 rounds in both runs and matched a host-transfer control
(`r1toolhost`). These runs shared the machine with heavy CPU workloads.
Profiling itself adds synchronization. See [the kernel measurements](DFLASH2.md)
for individual timings and numerical tests.

### Adaptive draft verification

The [adaptive policy](DFLASH2.md#adaptive-verification) allows a high
draft maximum while doing less target work on uncertain proposals. These
are single runs of the served loop with FP32 inputs. Both INT4 files
use the same optimized Q4_K kernels. In each row the target agreed with
its undrafted control. The last two columns include the matching prompt
processing time for the respective decode run.

| Run | Profile | Prose tokens/s | Tool tokens/s | Prose prefill | Tool prefill |
| --- | --- | ---: | ---: | ---: | ---: |
| `u7a` | UD, adaptive maximum 15 | 29.97 | 72.80 | 1.28 s | 6.42 s |
| `u9a` | UD, grouped projections and device gather, adaptive 15 | 30.85 | 74.77 | 1.28 s | 6.34 s |
| `m9a` | Meta, same build under contention | 18.43 | 42.49 | 2.37 s | 11.93 s |

In `u9a` the target accepted 174 proposals in 80 rounds on prose and
230 in 24 rounds on formatted text. The Meta run agreed on these counts
and both output ID hashes. The different times reflect heavy concurrent
work on this shared APU. They cannot establish a file advantage.
In the [CSV](evidence/device/glimmer15-strix.csv), `u7` and `u9` use the
same respective UD builds without adaptive verification. `u78` uses INT8
activations and fixed widths on the first of those builds. Host load
increased mid-run during both `u78` and `u9`. Two further runs on the grouped and fused build, `udfinal` and
`metafinal`, preserved every output ID and acceptance count. UD reached
30.94 tokens/s on prose before concurrent jobs started and 40.18 on
the formatted request after they began. Meta reached 19.38 and 44.60
during the overlap. An additional policy using
recent acceptance history did not deliver a consistent reduction in
verification rounds. It was left out.

## Additional prompts over HTTP

### Both INT4 pairs with W4A8

We gave each model the same [four prompts](../tools/reference/prompts_holdout.json)
on a quiet machine. Each setting used a separate local server, one warm-up,
one session, low reasoning effort, greedy decoding, 8K context and a
384-token limit. Each request reused 149 template tokens. The first
number is the target alone and the second uses its DFlash-2 assistant
at a fixed maximum of eight proposals.

| Task | Meta tokens | Meta decode t/s | Meta drafted time | UD tokens | UD decode t/s | UD drafted time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Explanation | 201 | 14.26 → 38.06 | 5.38 s | 198 | 14.25 → 37.50 | 5.38 s |
| Python | 208 | 14.21 → 82.46 | 2.69 s | 175 | 14.17 → 55.82 | 3.30 s |
| JSON extraction | 219 | 14.22 → 88.58 | 2.65 s | 163 | 14.16 → 84.07 | 2.12 s |
| Translation | 200 | 14.20 → 43.72 | 4.75 s | 184 | 14.18 → 47.55 | 4.05 s |
| Combined | 828 | 14.22 → 55.76 | 15.47 s | 720 | 14.19 → 50.62 | 14.84 s |

Combined throughput divides total completion tokens by summed host
decode time. Drafted time sums the client timings, including prompt
processing and streaming. Without drafting the requests took 58.29 s
for [Meta](evidence/device/glimmer15-holdout-meta-w4a8.json) and 50.80 s
for [Unsloth](evidence/device/glimmer15-holdout-ud-w4a8.json).
Meta decoded faster overall. Unsloth generated 108 fewer tokens and
finished 0.63 s sooner. Every request stopped normally with a nonempty
answer. Within each export, drafting preserved answer and reasoning
hashes, completion counts and finish reasons. We did not grade the
answers. These four observations cannot predict a typical chat rate.

### Repeatability on the final binary

We repeated the drafted requests twice after the [tokenizer lookup
fix](https://github.com/mecattaf/muse-glimmer-gufo-extension/commit/198c58d521311f6853d42aad87cb7938164d1531).
Each repeat used a new server per export. We ran Unsloth first in
round two and Meta first in rounds one and three. Repeat the commands
below with `--draft-maxes 8` and a new output directory for each round.
The table above shows round one. The links below contain the two repeats.

| Pair | Round 2 | Round 3 | Median combined t/s across all three | Median time |
| --- | ---: | ---: | ---: | ---: |
| Meta | [55.76](evidence/device/glimmer15-holdout-meta-w4a8-2.json) | [55.72](evidence/device/glimmer15-holdout-meta-w4a8-3.json) | 55.76 | 15.473 s |
| Unsloth | [50.74](evidence/device/glimmer15-holdout-ud-w4a8-2.json) | [50.59](evidence/device/glimmer15-holdout-ud-w4a8-3.json) | 50.62 | 14.841 s |

All 24 drafted replies matched their export’s undrafted control on
answer and reasoning hashes, prompt and completion counts, and stop
reason. The four Meta task medians were 38.07, 82.38, 88.61 and
43.72 t/s in table order. Repeats measure timing variation on the
same requests. They add no new tasks to the sample.

Set `META` and `UD` to the corresponding model directories, each with
its matching assistant and tokenizer. The driver uses the model ID as
the served name, so keep each ID paired with the right directory.
Use an empty `$EMPTY` for the linked build and a fresh output directory.

```bash
run_pair() {
  python3 -I tools/bench_decode.py --gufo-bin "$B/gufo" \
    --extensions-dir "$EMPTY" --model-dir "$1" --model "$2" \
    --draft-maxes 0,8 --w4a8 --reasoning-effort low --max-tokens 384 \
    --prompts tools/reference/prompts_holdout.json --out "$OUT/$2"
}
run_pair "$META" muse-glimmer-1.5-30b-int4-q4-k
run_pair "$UD" muse-glimmer-1.5-30b-ud-q4-k-xl
```

### Earlier Unsloth run with competing jobs

An earlier run used the same [four prompts](../tools/reference/prompts_holdout.json)
with a local `gufo serve llm`, UD-Q4_K_XL and FP32 inputs. We
used low effort, greedy selection, one session and at most 384 generated
tokens. A warm-up request left 149 shared template tokens in each
prompt. A fresh server was started for each setting. In this
[run with competing jobs](evidence/device/glimmer15-holdout-loaded.json),
the two runs produced identical text and reasoning hashes, token counts
and finish reasons for each answer. Every answer was nonempty and stopped
within the budget. We checked equivalence only. These answers were unscored.

| Task | Completion tokens | Decode without draft | Decode with adaptive 15 | Total without draft | Total with adaptive 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explanation | 202 | 9.72 t/s | 19.12 t/s | 20.88 s | 11.03 s |
| Python | 193 | 9.59 t/s | 31.52 t/s | 20.14 s | 6.81 s |
| JSON extraction | 163 | 9.50 t/s | 45.14 t/s | 17.17 s | 4.44 s |
| Translation | 240 | 9.73 t/s | 23.24 t/s | 24.68 s | 11.15 s |

The v2 [driver](../tools/bench_decode.py) uses Gufo’s completion count
divided by its reported decode interval. Total time is the client’s
elapsed time from sending the request through the end of the stream,
including prompt processing. Neither measure includes loading the model.
Reasoning counts towards completion tokens. A stream event may contain
more than one token.

```sh
python3 -I tools/bench_decode.py --gufo-bin "$B/gufo" \
  --extensions-dir "$EMPTY" --model-dir "$UD" \
  --model muse-glimmer-1.5-30b-ud-q4-k-xl --draft-maxes 0,15 \
  --reasoning-effort low --max-tokens 384 --adaptive \
  --prompts tools/reference/prompts_holdout.json --out "$OUT"
```

Set `$EMPTY` to an empty directory for the linked build and `$OUT` to
a new directory.

## Reusing an agent conversation

With the Meta INT4 target, INT8 projection inputs, low reasoning effort
and maximum 8, a second turn reused 7,415 of 7,606 tokens. The first streamed output
arrived after 1.874 seconds, compared with 55.641 seconds for an independent
fresh server. Both produced the same 248-token completion. The separate reasoning
field was empty in both responses. This test preceded the new channel
parser, so the first event can contain a protocol marker. The [receipt](evidence/device/glimmer15-context8192.json)
records both responses as hashes. The fixture uses 50 synthetic history
records with [the two-turn driver](../tools/agent_turn.py). To reproduce
the test, set `--history-records 50 --reasoning-effort low --draft-max 8`
and `--w4a8 --max-tokens 384 --context 8192 --fresh-compare`. The provider
limit is 32,768 positions.

### Larger caches with Unsloth INT4

Here the model was already loaded. Each row shows **the same second
request** after a fresh server start and after processing the first
turn. The clients used loopback HTTP, greedy sampling, low effort,
W4A8, FP16 KV, DFlash-2 maximum 8 and a 384-token limit. The two
[fixtures](../tests/fixtures/agent) prescribe the history for turn 2.
In each case just 191 tokens were new. The model's first streamed output
can be reasoning. The first answer is the first nonempty content event.

| Cache | Prompt | Reused | Fresh first output | Reused first output | Fresh first answer | Reused first answer | Fresh total | Reused total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [16,384](evidence/device/glimmer15-context16384.json) | 15,726 | 15,535 | 107.773 s | 1.027 s | 111.092 s | 4.319 s | 115.920 s | 7.842 s |
| [32,768](evidence/device/glimmer15-context32768.json) | 31,966 | 31,775 | 160.022 s | 1.315 s | 166.464 s | 5.273 s | 173.691 s | 9.760 s |

Both server pairs returned matching text and reasoning hashes, completion
counts (241 and 235 tokens respectively) and stop reasons for turn 2.
The 32K first turn stopped after 77 reasoning and protocol tokens with
no visible answer. The saved hashes cannot establish why. Turn 2 uses
fixed history, so this measures prefix reuse and says nothing about the
quality of the first reply. Use `--chain-reply` to test a real dependency.
Version 2 of the driver warns when the first reply is empty and fails
that case in chained mode.

For 16K and 32K use the flags above with the Unsloth model ID and
`--history-records 340 --context 16384` or
`--history-records 920 --context 32768`. These are single runs on a
shared host. Concurrent workloads changed between requests. The v1
receipts' event-based decode estimates can be skewed by the way
speculative tokens are grouped into events. For decode rates use the
synchronized benchmark or the host timings in v2 receipts.

## Other runtimes

[Meta's ROCm worker](META-RUNTIME.md) reached 32.03 tokens/s on prose
and 72.95 on the tool prompt at its best settings. Its fastest observed
tool prefill took about 2.1 seconds. All ten drafted prose sequences
differed from their own undrafted control. Tool sequences agreed within
each cache format. [llama.cpp on Vulkan](LLAMA.md) reached 30.08 and
48.56 tokens/s in the comparison with the paired-attention build. All three
runtimes used the same prompts. The generated continuations and timing
boundaries differ, and the measurements were taken at different times.
