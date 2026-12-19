# Using Meta’s packed INT4 checkpoints

If you already have [Meta’s GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), use it directly. The commands below are for people with [INT4 safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) and optionally the [INT4 DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928).

From the extension checkout, with Python 3 and NumPy installed, run the target command first. Add the other components as needed. Keep the 1.5 tokenizer files in the original INT4 directory.

```sh
python3 tools/convert_int4.py target /models/int4 --output /models/gguf
python3 tools/convert_int4.py vision /models/int4 --output /models/gguf
python3 tools/convert_int4.py draft /models/int4-assistant --output /models/gguf

gufo prompt --model /models/gguf --muse-tokenizer /models/int4 -p "Hello"
```

| Component | Input | Output size |
| --- | --- | ---: |
| Text target | INT4 shards 1–3 | 15.69 GB |
| Vision projector | INT4 shard 4 | 1.66 GB |
| DFlash-2 | INT4-assistant model.safetensors | 1.88 GB |

Each command gets only the corresponding GGUF header from Hugging Face using a bounded HTTP range. Together the three headers are 26.25 MB. They supply the original tokenizer metadata, template, tensor order and dimensions. For offline use, pass `--headers DIR` containing the corresponding official GGUF files or just their header prefixes under the same filenames. The script checks header hashes before interpreting the data. It writes a temporary file in the output directory and publishes the result only when its SHA-256 matches Meta’s full GGUF file. Existing files are never overwritten.

The conversion preserves the trained 4-bit codes and per-256 scales. It packs fractional offsets into the Q4_K minimum fields using Meta’s different target and assistant conventions. It also converts rotary row order where needed and folds the target’s normalization constants into FP32 vectors. The output follows the GGUF engine’s arithmetic. This route does not implement the [training recipe’s](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json) per-token INT8 activations or 4-bit global KV cache.

Run `python3 -I tools/test_convert_int4.py` for offline synthetic tests. Replace `--output /models/gguf` with `--verify-only` for a full conversion and SHA-256 check without storing a second copy.

## Dynamic INT8 activation experiment on gfx1151

[Meta’s ROCm guide](https://github.com/meta-models/muse-inference/blob/57869f069fd28eb961b3b8500c411648e1884f8e/docs/rocm.md)
selects an INT4 PTN export for AMD and lists gfx1151 as untested. The
extension serves GGUF. For a direct look at the arithmetic on Strix Halo,
[the standalone projection benchmark](../tools/reference/gfx1151_w4a8.hip)
uses per-token symmetric INT8 with FP16-rounded scales, nearest-even
rounding and the GPU's unsigned-by-signed dot4 instruction. It runs outside
the provider and leaves its activation precision and cache untouched.

### Reproduce

The six offsets are specific to the pinned 1.5 target. Set `TARGET` to
the main GGUF and run in a ROCm development environment on gfx1151.

```sh
set -e
printf '%s  %s\n' ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91 "$TARGET" | sha256sum --check
clang++ -std=c++20 -O3 --offload-arch=gfx1151 -x hip \
  -fhip-fp32-correctly-rounded-divide-sqrt tools/reference/gfx1151_w4a8.hip \
  -o gfx1151_w4a8 -lamdhip64
./gfx1151_w4a8 "$TARGET"
```

The benchmark verifies the uniform scale and minimum structure of each
tested Q4_K block. This lets each lane sum its activation codes once
and reuse the result for the minimum correction. It checks every generated
activation scale and code and samples 16 output channels per input row
against a scalar FP64 calculation.

### Results on Radeon 8060S

| Rows | Provider FP32 activations (ms) | Experimental INT8 activations (ms) |
| ---: | ---: | ---: |
| 1 | 67.1 | 61.5 |
| 4 | 68.0 | 64.8 |
| 9 | 92.5 | 73.9 |
| 16 | 122.0 | 104.7 |

These are estimated times for 416 linear projections and one head. See the
[provider measurements](evidence/device/glimmer15-widths.log) and
[INT8 measurements](evidence/device/glimmer15-w4a8.log). The experiment
uses seeded Gaussian inputs, one real matrix for each of five layer shapes
and the first 65,536 head rows scaled to 202,048. It takes the median of
seven warm timings and the best of one, two or four output channels per
wave for each shape. The estimate charges activation quantization once per
matrix. Repeated reads can favor the cache. Neither column includes attention,
sampling, the drafter or other serving costs.

The largest relative L2 distance to the quantized oracle was 1.11e-7.
Against unquantized inputs, distances ranged from 0.00647 to 0.01308.
Enabling this path in the provider would change model arithmetic. It needs
full-sequence quality, prefix reuse and speculative verification tests
across prefill, decode and verification widths. The global 4-bit KV recipe
is a separate change. Use [the served-loop measurements](DFLASH2.md)
for actual token rates.
