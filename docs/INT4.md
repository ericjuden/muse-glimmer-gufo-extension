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

The conversion preserves the trained 4-bit codes and per-256 scales. It packs fractional offsets into the Q4_K minimum fields using Meta’s different target and assistant conventions. It also converts rotary row order where needed and folds the target’s normalization constants into FP32 vectors. By default the GGUF engine uses FP32 projection inputs. The [W4A8 option](W4A8.md) enables the training recipe’s per-token INT8 projection inputs for the 1.5 target. Both modes default to binary16 KV. The independent [global Q4 cache](W4A8.md#global-kv-cache) option reduces the target cache allocation.

Run `python3 -I tools/test_convert_int4.py` for offline synthetic tests. Replace `--output /models/gguf` with `--verify-only` for a full conversion and SHA-256 check without storing a second copy.

## Compact FP32 layer matrices

The default exact FP32 route can use the same compact layout for Meta
INT4 and [Unsloth UD-Q4_K_XL](UNSLOTH.md). The loader checks the 1.5
geometry and requires all 418 target matrices in Q4_K. On the GPU it
checks every block for finite FP16 parameters and identical scale and
minimum multipliers across its eight subgroups. The multipliers can vary
between blocks. Mixed, nonuniform and older models keep their generic
readers. Fast prefill, Q8_K activation emulation and starting with narrow
launches disabled retain the original layout. [W4A8](W4A8.md) has its own
layer layout.

A workgroup stages one layer matrix row at a time in shared memory.
For each 256 weights the compact reader needs 128 code bytes plus two
FP32 values, `d * scale` and `dmin * minimum`. The loader writes all code
packets first, followed by those factor pairs. Each row still occupies
144 bytes times the number of blocks. The last eight bytes per block of
capacity go unused at the end of the row. The source
file, embedding, shared output head and assistant stay in the GGUF layout.

The [kernel notes](../third_party/gufo-qwen-kernels/README.md#uniform-15-target-matrices)
give the launch shapes. Each token keeps the original order of operations,
including the 16-term dots and the wave reduction. The reader follows the
stored layout even when a test toggles narrow launches after loading.

To check the synthetic guards and the actual layer shapes, set `TARGET`
to the text GGUF and `BUILD` to a Gufo build containing the device tests.

```sh
export GUFO_MUSE_GLIMMER_GGUF_FILE="$TARGET"
ctest --test-dir "$BUILD" --output-on-failure -V \
  -R '^muse_glimmer[.]gpu[.](w4a8|q4_kernels)$'
```

The synthetic test compares FP32 outputs bit for bit and exercises partial
tiles, an unsupported 33,280-column repack, a second repack attempt and an
incompatible reader. The file test checks one real matrix per layer shape.
Its `FP32 blk.0` lines compare median HIP event times over five warm launches
at 1, 4, 5, 8, 9, 16 and 64 input rows. The canonical control uses the prior
uniform kernel at 16 and 64 rows. Timings exclude loading and repacking,
and repeated reads can benefit from cache.

### Grouped attention projections

The query, attention gate, key and value products share one normalized
input. Issuing them together lets the GPU run the small key and value
products alongside the larger query and gate products. Each output
keeps its own buffer. The FP32 path groups 2–16 rows plus full 64-row
chunks when grouped prefill is enabled. W4A8 groups 1–64 rows. Detailed
stage timing keeps independent calls. Round profiles still count four
logical projections.

The file test’s `attention projections` lines use all four real layer-zero
matrices. Each mode compares four separate launches with a grouped launch
after preparing its weights and input. Both paths use the same arithmetic
and layout. The test compares the output bits, including untouched regions
between buffers. It times separate, grouped, grouped and separate in order.
Each reported time averages the two medians of five warm HIP event samples.
These measurements cover the projections alone and exclude attention over
the cache.

The [paired measurements](evidence/device/glimmer15-grouped.csv)
cover three runs per target on gfx1151. All 96 pairs passed the output
comparison, with lower elapsed time for the grouped calls in each pair.
Here are the median times for one layer at 16 input rows.

| Target | Activations | Separate (ms) | Grouped (ms) | Time saved |
| --- | --- | ---: | ---: | ---: |
| Meta | FP32 | 0.407746 | 0.294633 | 27.7% |
| UD | FP32 | 0.369494 | 0.266381 | 27.9% |
| Meta | W4A8 | 0.141205 | 0.119605 | 15.3% |
| UD | W4A8 | 0.130967 | 0.109726 | 16.2% |

Compare the two launch strategies within each row. Host load and cache
reuse can affect absolute times. A full generation also depends on the
other layer operations and the number of proposals accepted per round.

### Paired FFN projections

The [FP32 kernel](../third_party/gufo-qwen-kernels/README.md#paired-ffn-projections)
reads the gate and up matrices separately, reuses their normalized input
and writes the SwiGLU result directly. It preserves the order of the dot
products and divides the gate by `1 + expf(-gate)` before multiplying
by the up value. This saves two launches per layer for 2–16 rows and
grouped 64-row prefill chunks. Single-token decoding, 17–63 row chunks
and detailed stage timing retain separate calls. W4A8 uses its own path.

The `FP32 SwiGLU rows` lines of the file test above compare the two
first-layer products and standalone SwiGLU with the fused call. We used
the same timing order as for grouped attention, with two runs per model
on a shared Strix Halo. All [24 comparisons](evidence/device/glimmer15-swiglu.csv)
matched every output bit. Each cell below gives the mean percentage
reduction in elapsed time for this operation across the two runs.

| Input rows | Meta INT4 | Unsloth UD |
| ---: | ---: | ---: |
| 4 | 9.24% | 9.25% |
| 5 | 6.08% | 6.07% |
| 8 | 2.80% | 3.40% |
| 9 | 7.17% | 7.45% |
| 16 | 4.37% | 4.07% |
| 64 | 2.28% | 2.16% |

These paired times exclude the FFN down projection and subsequent
layers. Shared load affects absolute times. See [Strix Halo results](STRIX-HALO.md)
for full generations.

### Measured FP32 projection times on Strix Halo

The [six device runs](evidence/device/glimmer15-projections.csv) used
the Meta GGUF above and the [pinned Unsloth release](UNSLOTH.md). All
sampled layer shapes produced bit-identical FP32 outputs. For each
activation mode, target, row count and repeat, multiply each timing by
`matrices` and sum the five shapes. The table shows the median of three
such totals for each layout, in milliseconds.

| Rows | Meta canonical | Meta compact | UD canonical | UD compact |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 63.94 | 56.28 | 64.31 | 56.33 |
| 4 | 65.19 | 62.39 | 65.81 | 62.39 |
| 5 | 67.19 | 64.04 | 67.61 | 64.37 |
| 8 | 76.72 | 75.27 | 76.51 | 75.41 |
| 9 | 91.10 | 87.91 | 91.16 | 88.77 |
| 16 | 110.10 | 107.00 | 110.46 | 108.22 |
| 64 | 400.37 | 383.17 | 400.87 | 383.71 |

Each total estimates 416 individual layer products before grouping the
four attention inputs or pairing gate and up. It excludes the output
head, attention, the assistant and sampling. See [W4A8](W4A8.md)
for the INT8 activation measurements in the same CSV.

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
These projection errors alone cannot establish generation quality or token
rates. See [the opt-in provider path](W4A8.md) for its activation boundaries,
validation and limitations. The [served-loop measurements](DFLASH2.md)
cover full generation on the configurations listed there.
