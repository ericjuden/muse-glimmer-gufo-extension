# Running the HIP text engine on the device

Own work (MIT). The structure follows the hardware notes of
mecattaf/gemmascope-gufo-extension (c4443ed, `docs/HARDWARE.md`; same author).

State at package P4: the engine, the probe and both GPU tests are **written
and compiled** for gfx1151. **No HIP code has run.** Every number below is
arithmetic from the shapes (labelled "computed"), not a measurement.

## What runs where

| Piece | File | Device work |
| --- | --- | --- |
| Upload plan (627 text tensors, shapes, offsets, extents) | `src/muse_glimmer/hip/upload_plan.*` | none (CPU, tested) |
| Device weights | `src/muse_glimmer/hip/device_model.*` | allocates every tensor, then uploads them unchanged (BF16) |
| Kernels and hipBLASLt GEMMs | `src/muse_glimmer/hip/native_ops.*` | norms, RoPE, gate, SwiGLU, softcap, softmax, attention |
| Executor (`Engine`) | `src/muse_glimmer/hip/engine_hip.*` | prefill in chunks, single-row decode, K/V cache, taps, logits |
| Key ranges, chunking, cache offsets | `src/muse_glimmer/hip/kv_layout.hpp` | host and device (CPU-tested) |
| BF16 rounding steps | `src/muse_glimmer/hip/numerics.hpp` | host and device (CPU-tested against torch tables) |

Loading reads each shard with Gufo's `WeightUpload`: 16 MiB `pread`s into
pinned staging buffers, then asynchronous copies to the device. No shard is
mapped, so no DMA reads a file mapping (the cold-NFS stall seen in
unlimited-svg-gufo-extension 8770ca92, `docs/QUALITY.md` section 6), and host
memory stays at the size of the staging buffers. Every device buffer is
allocated before the first read, so an out-of-memory error stops the load
before any file I/O. The vision tensors are never read.

## Ordered device steps (for the GPU lane)

Each step needs the one before it to pass. All steps run through the GPU kit
with `RESOURCE_LOCK muse_glimmer_gpu`. None of them has run yet.

1. **Build.** In-tree build of `gufo_muse_glimmer_hip`, `muse_glimmer_probe`,
   `muse_glimmer_gpu_tiny_test` and `muse_glimmer_gpu_parity_test` (done in
   P4: compiled). The CPU tests `muse_glimmer.engine_plan` and
   `muse_glimmer.engine_numerics` must pass first.
2. **Tiny model, `ctest -R '^muse_glimmer\.gpu\.tiny$'`.** It needs the tiny
   fixture (`tests/fixtures/tiny/`, package P3) and less than 1 GB of device
   memory; it runs in seconds. Gates G1-G7 are listed in
   `tests/gpu_tiny_test.cpp`:
   - G1: device error against `capture_fp32` at most 2 x the torch bf16
     error, for every tap layer and for the logits.
   - G2: appending one token at a time, and in chunks of 5, also passes G1.
   - G3: truncate then re-append is bitwise equal to a fresh run.
   - G4: two runs are deterministic.
   - G5: the head readout is consistent with the logits.
   - G6: an override is local to its own row.
   - G7: device softcap, silu and sigmoid match the torch tables.
3. **Load smoke on the real weights (probe).**

       muse_glimmer_probe --model <weights dir> --ids 200000,9906,11 \
           --taps none --greedy 4 --out smoke.safetensors

   This prints the memory claim, the free device memory before and after
   loading, the load time and the prefill and decode times. Expected:
   claim 56.70 GB at context 8192, and the free memory drops by about that
   much.
4. **Parity, `muse_glimmer.gpu.parity`.** Set `GUFO_MUSE_GLIMMER_MODEL`
   (the weights), `GUFO_MUSE_GLIMMER_REFERENCE` (the v1 capture directory,
   which must hold `DONE`) and `GUFO_MUSE_GLIMMER_DUMP` (where to write the
   device dump). The test checks T4 itself: two complete runs of every chat
   case must give identical greedy ids and bit-identical last logits. Then
   score the dump:

       python3 -I tools/compare_reference.py --reference <v1 dir> \
           --device <dump> --gates T1,T2,T3,T5 --report report.json

5. **If T2, T3 or T5 fails:** bisect by layer (below) before changing any
   kernel.

## Device memory (computed, `PlanDeviceMemory`; GB = 10^9 bytes)

| Part | context 8192 (chunk 512) | context 32768 (chunk 128) |
| --- | ---: | ---: |
| weights (627 tensors, BF16) | 55.710 | 55.710 |
| K/V cache (52 x 2 x 256 x 2 B per position) | 0.436 | 1.745 |
| RoPE cos/sin tables | 0.002 | 0.008 |
| activations (one chunk) | 0.088 | 0.022 |
| attention scores (chunk x 32 heads x context, BF16) | 0.268 | 0.268 |
| one-query repeated values | 0.067 | 0.268 |
| hipBLASLt workspace | 0.084 | 0.084 |
| head batch (32 rows of BF16 and FP32 logits) | 0.040 | 0.040 |
| kept residual rows (last row only) | 0.000 | 0.000 |
| **total** | **56.695** | **58.145** |

At 8192 the total is 52.80 GiB. With `keep_all_rows`, as the parity test and
the probe's `--logits all` use, the kept rows grow to 0.109 GB at 8192
(total 56.804 GB) and to 0.436 GB at 32768. The prefill chunk is the largest
row count whose scores fit in 256 MiB at a full context, capped at 512: 512
rows at 8192, 256 at 16384, 128 at 32768. The engine logs this table before
it allocates anything. Host memory during loading is the uploader's pinned
staging buffers, not the model.

## What a failure most likely means

| Symptom | Most likely cause | First check |
| --- | --- | --- |
| `allocate Muse-Glimmer device buffer` before any read | not enough free device memory (production holds the GPU, or the context is too large) | the logged claim against `device reports ... free`; retry with `--context 4096` |
| `Muse-Glimmer weight upload ...` / `changed size since discovery` | the shard changed, or the path is not the pinned revision, or the file system is unreadable | `muse_glimmer.weight_map_real`; `sha256sum` against `models.lock.json` |
| upload much slower than about 1-2 GB/s | cold network storage or contention on the weights mount | copy timing with `dd` of one shard |
| `hipBLASLt has no algorithm for this shape` | the ROCm hipBLASLt build has no BF16 TN kernel for that GEMM size | the shape in the message; hymemory hit none on gfx1151 |
| G1 fails on the logits only | softcap or head: multiplier/cap order, rounding of the head output | G7 (device softcap table) |
| G1 fails from tap 0 | embedding norm, the QK norm or scale, RoPE tables, the attention scale or mask | bisect (below), then the tiny step-1 run, which checks the decode path |
| G1 fails from the first full layer (tiny tap 3, real tap 3) | a full layer that applies RoPE, or a full layer that gets a window | `layer_rope_theta` and `kinds` in the logged config; `kv::ChunkKeys` |
| G1 fails only on the `window` case (24 > 8 tokens) | sliding window off by one | `muse_glimmer.engine_plan` key-range checks; the `mask.window` fixture |
| G2 fails, G1 passes | the decode path (one-query PV with repeated values) or the chunk key range | compare step 1 with step 5; the hymemory 0.1.1 PV layout |
| G3 fails | `Truncate` left state behind, or cached logits survived it | `rows_valid` / `logits_cached` in `engine_hip.hip` |
| G4 / T4 fails | a nondeterministic kernel choice (hipBLASLt heuristics differing between calls), or a race in a reduction kernel | run twice with `HIPBLASLT_LOG_LEVEL`; check that plan trimming did not run mid-test |
| T2 fails, T5 passes | head-side problem: final norm (plain `w`, not `1 + w`) or softcap | probe `--logits all` on one case |
| T5 worst at layer 51 only | accumulation drift late in the stack; compare its size with the bf16 torch run before treating it as a bug | relative L2 at layers 37 and 50 |
| amdgpu reset, ring timeout or page fault | out-of-bounds access in a kernel, usually a cache offset past the context | the kit's `kernel.txt`; do not create STOP (night rules) |

## Per-layer tap bisect

The engine can copy the residual after any set of layers to the host (FP32
rows, one synchronisation per requested layer). To find the first diverging
layer:

1. Choose one failing case. Capture its residuals in transformers bf16 on the
   CPU at **every** layer and the last position. Take `hidden_states[l + 1]`
   from a run with `output_hidden_states=True`; `capture_reference.py` already
   computes them. Keep them as `taps.<case>` with shape [52][H].
2. Run the probe with every tap:

       muse_glimmer_probe --model <dir> --ids-file <capture> --case <case> \
           --taps last --tap-layers all --out taps.safetensors

3. Compute the relative L2 of the device row against the capture for each
   layer. Healthy bf16 drift grows slowly and smoothly with depth. A step
   change at layer `l` (a jump by 10x or more, or a value above 5e-2) puts
   the bug in layer `l`.
4. Inside layer `l`, the layer type narrows it. It is sliding if
   `l % 4 != 3`, with RoPE and window 2048; it is full if `l % 4 == 3`, with no
   RoPE and all keys. If only sliding layers jump, check RoPE and the window.
   If only full layers jump, check the full key range. If the jump is at layer
   0, check the embedding norm and the input row (overrides).
5. Repeat with `--taps all` on a prompt shorter than 2048 tokens, then on one
   longer than 2048. A difference that appears only past 2048 tokens is the
   sliding window.
6. On the tiny model the same procedure runs against
   `tests/fixtures/tiny/capture_fp32.safetensors`, which holds every layer
   for every row, and against P3's CPU reference engine. That reference is
   the arbiter for graph semantics, so check a fix there first.

## Numerics

The oracle is CPU torch with transformers 5.17.0 in bf16 (the v1 capture).
The device follows its rounding points:

- weights and activations stay BF16;
- each Linear: FP32 accumulation, one BF16 rounding;
- the norms: FP32 inside, `1 / sqrt(mean(x^2) + eps)` with correctly rounded
  division and square root, one rounding. The QK norm is followed by
  `round(q * 3.87)`;
- RoPE: BF16 cos and sin from the same FP32 formula, computed once on the
  host and copied to the device; each product and the sum are rounded;
- scores: `round(round(QK) * 128^-0.5)`. Masked keys get the BF16 lowest
  value. The softmax is FP32, `exp(x - max) * (1 / sum)`, then cast to BF16.
  PV runs in BF16;
- the gate: `round(attn * round(sigmoid(g)))`. SwiGLU:
  `round(round(silu(g)) * u)`. Each residual add is rounded;
- the head: BF16, then the softcap in four BF16 steps: `* multiplier`,
  `/ 20` (true division), `tanh`, `* 20`.

FP contraction is off in every device file (pragma and `-ffp-contract=off`),
so no fused multiply-add appears where the CPU graph has none. FP32 reduction
orders (GEMM, norm sums, softmax sums) differ from CPU torch. That is why the
gates compare errors against the FP32 capture instead of requiring exact bf16
equality. `muse_glimmer.engine_numerics` checks the elementwise steps on the
host against torch tables over all 65,536 BF16 inputs. G7 runs the same check
on the device.

## Design notes

- **K/V cache:** one buffer per layer for keys and one for values,
  `[context][2 x 128]` BF16 each, holding all positions (not a ring). So
  `Truncate(n)` only moves the length; the next append overwrites from `n`.
- **Sliding window:** a key range, not a mask tensor. A sliding-layer query
  at position `p` reads keys `max(0, p - 2047) .. p`. A chunk reads the union
  of its rows' ranges, and the scale-and-mask kernel masks per row by
  absolute position. Full layers read `0 .. p`. The decode cost of a
  sliding layer stops growing at 2048 keys.
- **Decode:** a single row uses hymemory 0.1.1's one-query PV: the values
  are repeated per query head, then one batched GEMM runs.
- **hipBLASLt plans:** cached per shape. The full layers' key count grows
  every decode step, so the cache is cleared (after a stream
  synchronisation) once it passes 8192 plans.
- **Logits are lazy:** `Append` keeps only the last residual row, or every
  row of the append with `keep_all_rows`. `LastLogits` and `AllLogits` run
  the final norm, the head and the softcap on demand, in batches of 32 rows.
  After `Truncate(n < Length())` they throw until the next `Append`.
- **Taps:** after the layer's second residual add; FP32 rows of the BF16
  residual. Only the requested layers synchronise.
- **Head readout:** FP32 rows are rounded to BF16, then the final norm, the
  head, the softcap, an FP32 softmax and the top k (lowest id first on ties).
  A tap of layer 51 therefore reproduces the model's own distribution.

## Q4: the GGUF K-quant engine (release 0.3.0, package Q2)

State at package Q2: the GGUF binding, the vendored kernels, the engine, the
probe and three GPU tests are **written and compiled** for gfx1151; the CPU
tests pass. **No HIP code of this engine has run.** Numbers are computed from
the shapes unless marked measured.

### What runs where

| Piece | File | Device work |
| --- | --- | --- |
| GGUF binding (36 keys, 731 tensors) | `src/muse_glimmer/gguf/gguf_{config,files}.*` | none (CPU-tested) |
| Chunks, key ranges, RoPE tables, memory claim | `src/muse_glimmer/gguf/gguf_plan.*` | none (CPU-tested) |
| Device weights, as stored | `src/muse_glimmer/gguf/hip/gguf_device_model.*` | allocates all 731 tensors, then uploads the packed blocks unchanged through `WeightUpload` (descriptor only, never mapped) |
| K-quant products | `third_party/gufo-qwen-kernels/` (vendored Gufo, MIT) via `gguf_ops::KQuantMatmul` | the sixteen-row exact kernel, wave64 |
| FP32 row kernels | `src/muse_glimmer/gguf/hip/gguf_ops.*` | embedding dequantization, RMS norms, per-head norms, RoPE, K/V write, attention, gate, SwiGLU, soft-cap, softmax, argmax |
| Executor (`Engine`, `DraftHost`) | `src/muse_glimmer/gguf/hip/gguf_engine_hip.*` | chunks of 64 rows, K/V cache, taps, logits, read-outs, `EmbedRows`, `HeadArgmax` |

There is no dequantization at load and no hipBLASLt in this engine.

### One arithmetic at every row count (G-inv)

- Every projection is launched on whole groups of sixteen rows; an append of
  1 to 15 rows (or the tail of a longer one) is padded with rows that are
  computed and ignored. The kernel keeps each row's partial sums apart and
  reduces them in a fixed lane order, so a row's bits do not depend on its
  neighbours or its position in the group (checked on the device by
  `muse_glimmer.gpu.q4_kernels`).
- `GgufEngineOptions::grouped` (probe `--grouped 0|1`) runs full 64-row
  spans as one four-group launch (one pass over the weights instead of four)
  and the rest one launch per group of sixteen. It was off until
  `q4_kernels` reported "grouped bits same" for every class on the device
  (kit `muse-q4-parity-20261213T074717Z`), because a different instantiation
  may contract differently; it is on since then ("Q4: decode route").
- Attention: one work-group per (row, query head), FP32 online softmax over
  tiles of 64 keys starting at the row's first visible key, so the order
  depends only on the position. Norms: one work-group per row, a fixed tree.
- Truncate only moves the length; re-appended positions overwrite the cache
  with the same bits.

### Q4: decode route

The first device run (kit `muse-q4-parity-20261213T074717Z`) decoded at 5.5
to 6.7 tokens/s with every product on the padded sixteen-row kernel: one
token paid for sixteen rows of arithmetic. The same run's
`muse_glimmer.gpu.q4_kernels` reported "GEMV bits same" for all eight (type,
shape) classes of the file, the head and the embedding included: the
vendored single-row GEMV (Gufo's decode kernel) gives the bits of the
sixteen-row kernel. Since then `GgufEngineOptions::gemv_decode` (on by
default; probe `--gemv 0|1`) sends every one-row product (a one-token append
and the one-row head of `LastLogits`) to the GEMV, and keeps the sixteen-row
kernel for every append of two rows or more (prefill chunks, the drafter's
verification block, `AllLogits`). G-inv is therefore now also a statement
about two kernels, and it is checked three ways on the device:
`gpu.q4_tiny` (one-token appends against 5- and 16-row appends, bit for
bit), the parity dump of the rerun against the first run's dump (bit for
bit), and the speed step (128 greedy ids with and without the route). D1
(drafted against undrafted ids on the real file) checks it once more.

The same `q4_kernels` run reported "grouped bits same" for every class, so
`GgufEngineOptions::grouped` (full 64-row prefill spans as one four-group
launch) is on as well; prompts of 64 tokens or more in the parity rerun
use it, and its dump is compared bit for bit with the first run's.

`GgufEngineOptions::emulate_q8k_activations` is a diagnostic, off by default
and never set by the provider: it rounds every projection input through
llama.cpp's Q8_K activation format, which is what llama.cpp's CPU matmul does
before each K-quant dot product. The parity payload runs it with
`MUSE_Q4_DIAG_Q8K=1` to show how much of the distance to the llama.cpp
capture (gate Q-T5) is that rounding. `emulate_llama_cpu_attention` (also
diagnostic, `MUSE_Q4_DIAG=fa16`) runs attention with the arithmetic of
llama.cpp's CPU flash attention on the binary16 cache, which the capture
used (flash attention "auto"): q rounded to binary16, one key at a time,
the value accumulator kept in binary16. `MUSE_Q4_DIAG=both` runs the two
together.

Measured (docs/STATUS.md, "Device round (unit muse-q4 ...)"): the GEMV route
decodes 128 tokens at 12.28 tokens/s against 7.41 on the sixteen-row route,
with the same greedy ids; the grouped launch prefills 512 tokens at 107.6
tokens/s against 98.5 (kit `muse-q4-speed-20261213T084832Z`). The parity dumps
of the three routes are bit-identical. The Q8_K diagnostic brings the layer-1
residual distance to llama.cpp from 1.1e-2 to 1.3e-2 down to 3.6e-3 to 7.6e-3,
leaves layer 13 at 2.2e-2 and does not reduce the deeper layers; the attention
diagnostic changes no figure by more than 1e-3. Where the rest of the distance
comes from is not attributed.

### Ordered device steps (for the GPU lane)

Each step needs the one before it. All run through the GPU kit with
`RESOURCE_LOCK muse_glimmer_gpu`.

1. **Build** (done in Q2: compiled). CPU first: `muse_glimmer.gguf_files`,
   `muse_glimmer.gguf_kquant_cpu`, and with `GUFO_MUSE_GLIMMER_GGUF` set
   their `_real` variants.
2. **Kernels on the real file, `ctest -R '^muse_glimmer\.gpu\.q4_kernels$'`**
   (`GUFO_MUSE_GLIMMER_GGUF` = the directory with the three GGUF files; under
   1 GB of device memory; a CPU double product of every class takes about a
   minute). Gate K2: relative L2 <= 1e-5 per class; row independence must
   hold. Read the "grouped bits" and "GEMV bits" columns: they decide the two
   optional routes, they do not fail the test.
3. **Tiny model, `ctest -R '^muse_glimmer\.gpu\.q4_tiny$'`** (needs Q3's
   `tests/fixtures/tiny/tiny_q4.gguf` and `tiny_q4_capture.safetensors`;
   exit 77 without them). Gates K1 (FP32 or binary16 K/V within 1e-4, greedy
   equal), G-inv (1, 5, 16, all at once, mixed), truncate, and the DraftHost
   checks.
4. **Load smoke (probe).**

       muse_glimmer_q4_probe --gguf <GGUF dir> --ids 200000,9906,11 \
           --taps none --greedy 8 --out smoke.safetensors

   Prints the claim (16.341 GB at 8192 computed, below), free memory before
   and after, load time, prefill and decode speed.
5. **Parity, `muse_glimmer.gpu.q4_parity`** with `GUFO_MUSE_GLIMMER_GGUF`,
   `GUFO_MUSE_GLIMMER_Q4_REFERENCE` (the `q4v1` directory with `DONE`) and
   `GUFO_MUSE_GLIMMER_DUMP`. It checks Q-T4 itself; then score:

       python3 -I tools/compare_reference.py --reference <q4v1 dir> \
           --device <dump> --gates Q-T2,Q-T3,Q-T5 --report report.json

6. If Q-T2/Q-T3/Q-T5 fail: bisect by layer with the probe
   (`--taps all --logits all`) against the q4v1 taps before touching a kernel.

### Device memory (computed, `gguf_plan::PlanMemory`; GB = 10^9 bytes)

| Part | context 8192 | context 32768 |
| --- | ---: | ---: |
| weights (731 tensors as stored, UD-Q4_K_XL) | 15.865 | 15.865 |
| K/V cache, binary16 (52 x 2 x 256 x 2 B per position) | 0.436 | 1.745 |
| RoPE cos/sin tables (FP32) | 0.004 | 0.017 |
| activations (one 64-row chunk, FP32) | 0.020 | 0.020 |
| head batch (16 rows of hidden and vocabulary, FP32) | 0.013 | 0.013 |
| kept residual rows (64) | 0.002 | 0.002 |
| **total** | **16.341** | **17.662** |

The UD-Q5_K_XL and UD-Q6_K_XL files of the same repository hold only types
the engine accepts (cpu-tested: both open in `gguf_files_real`, and their blocks decode bit-exact in
`gguf_kquant_cpu_real`; 731 tensors each):
Q5 is F32 313, Q5_K 104, Q6_K 150, Q8_0 164, 21.777 GB of tensors, total
claim 22.252 GB at 8192; Q6 is F32 313, Q6_K 104, Q8_0 314, 26.252 GB, total
26.728 GB at 8192. Those two need a larger `need_GiB` than the Q4 file's 22.

With `keep_all_rows` (the parity test, the probe's `--logits all`) the kept
rows grow to 0.218 GB at 8192 (total 16.557 GB). FP32 K/V doubles the cache.
The plan's estimate of about 17.3 GB at 8192 included a 1 GB scratch
allowance; the engine needs none (no hipBLASLt workspace, no score matrix).
The kit's `need_GiB` 22 leaves room for the HIP runtime and the drafter.
The engine logs this claim before it allocates anything; the probe prints
the measured difference of free device memory beside it.

### What a failure most likely means

| Symptom | Most likely cause | First check |
| --- | --- | --- |
| `Muse-Glimmer GGUF ...` refusal at open | a key, tensor, type or shape the binding does not know: a different file or a new converter | the message names the key or tensor; `muse_glimmer.gguf_files_real` |
| K2 fails for one type only | the block layout of that type in the vendored decode (scale packing, high bits) | `muse_glimmer.gguf_kquant_cpu_real` on the same bytes (CPU, bit-exact decode) |
| K2 fails for every type | launch geometry or the wave64 build options (the kernel assumes 64-wide waves) | the compile line of `small_batch_quant16_wave64.hip` |
| row independence fails | a cross-row dependency in the kernel or a buffer overlap between groups | rerun with one group; check `KQuantMatmul` offsets |
| K1 fails from tap 0, K2 passes | embedding dequantization or norm, q/k norm weights, RoPE pairing (NORM, interleaved) or the RoPE base | probe taps at layer 0 against the capture; `RopeTables` |
| K1 fails from the first full layer (tiny tap 3) | RoPE applied on a full layer, or a window on a full layer | the sliding pattern in the log |
| K1 fails only on the `window` case | the sliding bound (`FirstKey`, keys `p - 2047..p`) | `muse_glimmer.gguf_files` mask checks |
| K1 passes with FP32 K/V only | binary16 K/V error larger than 1e-4 on the tiny model: expected size, not a bug, if the binary16 distance is about 1e-3 | both distances are printed; Q-T2 decides for the real model |
| G-inv fails | a kernel whose result depends on the row count: the grouped launch (turn `grouped` off), the attention tile start, or padding rows leaking (they must never be read) | the q4_kernels row-independence line; the failing mode in the test output |
| truncate fails | a stale cache row or kept-row bookkeeping | `Truncate`/`kept_first` in `gguf_engine_hip.hip` |
| Q-T4 fails | a race in a reduction kernel (attention LDS, argmax) | run q4_tiny G-inv twice; compute-sanitizer is not available, so add `hipDeviceSynchronize` bisection |
| Q-T2 fails, Q-T5 passes | head side: final norm weight, logit scale before the cap, Q5_K head | probe `--logits all`; K2's `output.weight` line |
| decode far below about 10 tokens/s | the sixteen-row padding costs more than the weight reads at one row | GEMV bits column of q4_kernels; if equal, a GEMV decode route is safe |
| amdgpu reset or page fault | an out-of-bounds read: a cache position past the context or a head-row slice past `output.weight` | the kit's `kernel.txt`; do not create STOP |

## Q4 drafter: DFlash on the device (release 0.3.0, package Q7)

State at package Q7: the device drafter (`src/muse_glimmer/draft/hip/`), the
runner seam that creates it, a CPU test of its memory claim and two GPU tests
are **written and compiled** for gfx1151. **No HIP code of the drafter has
run.** The graph is [MODEL-CONTRACTS.md](MODEL-CONTRACTS.md) "DFlash drafter";
its CPU transcription is `draft/dflash_reference.cpp` (test only).

### What runs where

| Step | Where | Notes |
| --- | --- | --- |
| Load: 58 tensors allocated, then uploaded as stored (Q4_K, Q6_K blocks, F32 norms) | device | `WeightUpload::CopyMapped` from the drafter file's reader; the claim is printed first |
| Target taps of layers 1, 13, 25, 37, 49 for every kept row | device to host | FP32 rows, `[n][5][6656]` (133 KB per position) |
| `AppendContext`: `fc` (Q4_K, 33280 to 6656), `enc.output_norm`, per layer K = wk g (k norm, NEOX RoPE at the target position), V = wv g, into the K/V cache | host to device, device | chunks of 64 rows, each projection on 16-row groups |
| `Propose`: input rows `[anchor, mask 201818 x n]` | host (target engine) | `GgufEngine::RawEmbedRows` (raw `token_embd`, llama.cpp `dflash.cpp:947`) by default; `DraftEmbedding::kHostContract` gives the normed rows |
| Block pass: 5 layers, non-causal inside the block, window 2048 backwards over the context | device | the block's own K/V are written into the cache past the context (binary16, as llama.cpp's cache) and read back by the attention |
| `output_norm` on rows 1..n, then the target's `output.weight` argmax | device to host to device | `DraftHost::HeadArgmax` (no scale, no cap: monotonic) |
| Verification `[anchor, d1..dn]` | device (target engine) | one target append of at most 16 rows; sample-then-match on the host sampler |

Every drafter projection runs through the vendored sixteen-row K-quant kernel
(one launch per group of sixteen rows, `gguf_ops::KQuantMatmul`), so the same
arithmetic serves 1 to 64 context rows and every block length; norms and
attention are one work-group per row (and head) with a fixed order. A chunked
context and a truncate-then-re-append therefore give the bits of one append
(checked by `gpu.dflash_tiny`). No hipBLASLt.

### Ordered device steps (for the GPU lane)

Run after the Q4 engine steps (K1, G-inv and K2 should pass first: D1 rests
on G-inv).

1. `muse_glimmer.gpu.dflash_tiny` (seconds; `need_GiB` 2): part 1 compares the
   device drafter with the FP32 CPU reference and the torch capture (FP32 K/V:
   relative L2 <= 1e-4 and proposals equal; binary16: <= 1e-2, proposals
   equal), state, chunking and truncation bitwise, misuse refused; part 2 is
   D1 on the tiny pair (Q3's `tests/fixtures/tiny/tiny_q4.gguf` with the tiny
   drafter) at draft maxima 1 to 3, plus equal counters for the FP32 device
   drafter and the CPU reference drafter on the same engine. Exit 77 means
   part 1 passed and Q3's fixture is not in the tree.

       ctest --test-dir <build> -R '^muse_glimmer\.gpu\.dflash_tiny$' --output-on-failure

2. `muse_glimmer.gpu.dflash` (gates; `max_s` 1800, `need_GiB` 22): needs
   `GUFO_MUSE_GLIMMER_GGUF` (the directory with the main GGUF and
   `dflash-kquant.gguf`), `GUFO_MUSE_GLIMMER_Q4_REFERENCE` (the `q4v1`
   directory: `capture.safetensors` with the 8 frozen prompts' ids, and
   `draft_llama.json` with the rendered draft prompts) and
   `GUFO_MUSE_GLIMMER_TOKENIZER` (the model's tokenizer directory). D1: 8
   prompts x 64 new tokens, drafted ids at maxima 4 and 15 equal to the
   undrafted ids; prints rounds, drafted, accepted, tokens/s per maximum. D2:
   tool-calling prompt at maximum 15, mean accepted draft tokens per round
   >= 4.

       muse_glimmer_gpu_dflash_test            # D1 + D2
       muse_glimmer_gpu_dflash_test --bench    # prose and tool, maxima 0, 3, 4, 8, 15

3. The bench table (`--bench`, 256 tokens per run, stop at end of turn):
   tokens/s, rounds, drafted, accepted, accepted per round, ids equal to the
   maximum-0 run. Rerun alone if the kit marks `overlap`.
4. If D2 is below 4: rerun step 2 with `--embed normed` (one switch; record
   which one the real file wants, and make it the default in
   `HipDrafterOptions` if it is the normed row). Then see the table below.
5. Served path: the runner (`gguf/runner_seams.cpp`) creates the drafter with
   `CreateHipDrafter` when `--muse-dflash` is given or discovered and
   `--muse-draft-max` is not 0; `tools/serving_check.py --draft-max 0`, then 4
   and 15 with `--compare-with`, and `tools/bench_decode.py`.

For reference (Q1, llama.cpp b11719 CPU, not our device): acceptance at
maximum 15 was about 3.0 per round on the prose prompt and about 5.7 on the
tool prompt; llama.cpp's own drafted ids differ from its undrafted ids
(batch-width dependent arithmetic), ours must not.

### Device memory (computed, `draft_plan::PlanMemory`; GB = 10^9 bytes)

| Part | context 8192 | context 32768 |
| --- | ---: | ---: |
| weights (58 tensors as stored: Q4_K, Q6_K, F32) | 1.618 | 1.618 |
| K/V cache, binary16 (5 x 2 x 1024 x 2 B = 20,480 B per position; context + 16 rows) | 0.168 | 0.671 |
| RoPE cos/sin tables (FP32) | 0.004 | 0.017 |
| activations (a 64-row context chunk and a 16-row block pass, FP32) | 0.016 | 0.016 |
| **total** | **1.806** | **2.322** |

Exact bytes at 8192: 1,618,131,968 + 168,099,840 + 4,202,496 + 15,958,016 =
1,806,392,320 (cpu-tested arithmetic, `muse_glimmer.dflash_plan`). With the
Q4 engine (16.341 GB at 8192) the pair claims 18.147 GB; the kit's
`need_GiB` 22 holds both. FP32 drafter K/V doubles its cache. The drafter
logs this claim before it allocates anything, then the free device memory
before and after.

### What a failure most likely means

| Symptom | Most likely cause | First check |
| --- | --- | --- |
| `DFlash` refusal at open | a key, tensor, type or shape the binder does not know | the message; `muse_glimmer.dflash_files_real` |
| `dflash_tiny` part 1: hidden rows far off with both K/V precisions | a graph step of the device drafter: NEOX pairing (i, i + 64), RoPE at the wrong position, k norm missing on context keys, enc norm, the window bound | compare scenario C (no window) with A (window engaged): only A wrong means the window |
| part 1 passes with FP32 K/V only | binary16 rounding of K/V near a proposal tie; expected size about 1e-3 | both distances are printed; D2 decides for the real file |
| chunked or truncated context differs in bits | a row-count dependence (padding rows read, a stale cache row) | `AppendContext` chunk offsets; the q4_kernels row-independence line |
| `Propose changed the state` | the block K/V overwrote context rows (block written at the wrong start) | `StoreKv(l, rows, position)` |
| part 2 or real D1 fails | **not the drafter**: drafted output equals undrafted output whatever the proposals, as long as the target's 2..16-row verification appends give the bits of single-row appends. A D1 failure means G-inv is broken in the engine, or the engine's `Truncate`/kept-row bookkeeping after a rejected suffix | `gpu.q4_tiny` G-inv and truncate lines first |
| FP32 device drafter and CPU reference counters differ (part 2) | a device graph difference that shows only on real target features | part 1 must pass first; then dump `LastHidden` for the first differing round |
| D2 below 4 (real file) | in order: (1) the input rows (rerun `--embed normed`); (2) the tap convention (`target_layers` are layer inputs, taps `index - 1`; an off-by-one gives plausible but weak drafts); (3) RoPE type (NEOX for the drafter, NORM for the target); (4) the anchor position (the next free target position) | the bench prose and tool rows; llama.cpp reached about 5.7 per round on the tool prompt |
| D2 passes but drafted tokens/s is not above undrafted | the 16-row verification is compute-bound in the sixteen-row kernel, or the drafter's five host round trips per round dominate | compare maxima 3, 4 and 8 in the bench; the GEMV decode route of Q2 for the undrafted baseline |
| amdgpu reset or page fault in a drafter kernel | a cache position past `context + 16` or a head slice past the vocabulary | the kit's `kernel.txt`; do not create STOP |

## Drafted rounds: narrow widths and the round profile (package M4)

### What changes, and what does not

- `GgufEngineOptions::narrow_rows` and `HipDrafterOptions::narrow_rows`
  (one switch, `gguf_plan::kNarrowRowsDefault`, **on since 0.4.0**, after the
  device steps below passed) send products of 2
  to 4 rows to a width-4 launch and 5 to 8 rows to a width-8 launch of the
  same vendored kernel (`third_party/gufo-qwen-kernels/small_batch_rows_wave64.*`)
  instead of a padded group of sixteen; nine rows or more keep the sixteen-row
  groups. The engine's verify append and verify head, `HeadArgmax` and every
  drafter projection (block pass and context rows) use it; with it on,
  `HeadArgmax` and the drafter also send one row of a K-quant format to the
  GEMV (whose order is the batch kernel's; one Q8_0 row takes width 4, since
  the Q8_0 GEMV reduced per 32-value block when this was written; since 0.4.0 it
  follows the sixteen-row order, below). With it off, every launch is the one
  0.3.0 made.
- Every block shape of the kernel keeps an output's accumulation order (a lane
  walks sub-blocks l, l + 32, ...; the same descending butterfly), so the
  narrow widths should give the sixteen-row bits. The CPU mirror
  (`muse_glimmer.gguf_kquant_cpu`) shows it for the order; the device shows it
  for the compiled code (contraction, scheduling) only through
  `muse_glimmer.gpu.q4_kernels`.
- The drafter seam of the served loop (`gguf/drafter_source.*`) now holds a
  short append (up to 16 rows) until the next `Propose` and trims it on a
  truncation, so the drafter never computes a verify row the round rejects.
  Each position's K/V is computed on its own row, so the drafter's state at
  every `Propose` has the bits it had before.

### Ordered device steps (for the GPU lane)

1. `muse_glimmer.gpu.q4_kernels` on every model file: one line "narrow bits
   same" per (type, shape) class and width, for output.weight on a 64-row
   slice and on its first 65,536 rows (the head shape). Then the timing lines
   per class (1, 4, 8, 16 rows) and "expected target pass at N rows".
2. `muse_glimmer.gpu.q4_tiny`: the "G-inv narrow ..." lines (appends of 1, 2,
   3, 4, 5, 8, 16, 24 rows on the narrow route against single-token appends
   of the 0.3.0 route) must all read bit-identical.
3. `muse_glimmer.gpu.dflash` (default `--narrow both`): D1 and D2 per route,
   every drafted run against the undrafted ids of the off route.
4. If 1 to 3 pass, set `gguf_plan::kNarrowRowsDefault = true` (one line) and
   rebuild. If any class or width differs, leave it off and report the class.
5. `muse_glimmer_gpu_dflash_test --bench --profile --narrow both` (and
   `--loop served` once, the provider's own loop): the round profile per run.
   `--adaptive` once at maximum 15 on prose and tool: adaptive drafting
   (`--muse-draft-adaptive`) is worth turning on by default only if both
   prompts are at least as fast.

### Measured on the device (0.4.0)

All on gfx1151, the UD-Q4_K_XL file, through the GPU kit. Logs: `docs/evidence/device/q2-040-*`.

- **Steps 1 to 3 passed**: "narrow bits same" for every class and both widths on every file. The tiny G-inv
  narrow lines are bit-identical. D1 holds with narrow on at maxima 4 and 15. The kit runs are
  `muse-q2-kernels-20261213T104858Z` and `-105118Z`, `muse-q2-narrow-20261213T105618Z` and
  `muse-q2-parity-20261213T111613Z`. The switch is on (`kNarrowRowsDefault = true`), and D1 passed again on the
  rebuilt tree (`muse-q2-parity-20261213T113602Z`).
- **Q8_0 one-row order.** Step 1 first showed that the one-row GEMV and the sixteen-row kernel gave different bits
  for every Q8_0 class (the Q6 file), with values equal to 1.5e-7. The GEMV reduced each 32-value Q8_0 block across
  the warp, while the sixteen-row kernel sums sixteen-value halves per lane. Q8_0 now uses
  `QuantWarpSub16SymmetricDot` (`third_party/gufo-qwen-kernels/quant_ops.hpp`). Lane l owns sub-blocks l, l + 32,
  and so on; each sixteen-term dot is scaled and rounded before it is added; then the same butterfly. One row per
  warp (`gemv_quant.hip`). The CPU mirror test holds Q8_0 to bit equality, like the other types.
- **Round profile, tool prompt at maximum 3** (4 rows per verify pass, context about 1,900; `bench-profile.log`,
  the run had an `overlap` file):

| Stage, ms per round | narrow off (width 16) | narrow on (width 4) |
| --- | ---: | ---: |
| verify forward | 202.1 | 146.1 |
| of which projections | 122.8 | 70.1 |
| of which attention | 71.3 | 68.3 |
| propose forward (drafter) | 19.9 | 15.1 |
| verify head, propose head, appends, host | 19.3 | 14.2 |
| round, wall | 241.4 | 175.4 |

  The projections at 4 rows now cost about what the expected-pass line of step 1 says (64.8 ms plus the head). The
  launch width does not touch **attention, which is now half of a verify pass on a long prompt**. On this prompt it
  costs about the same for 1, 4 or 16 rows: 65.6 of 155 ms in a one-row decode step at context 1,925
  (`muse-q2-prefill-20261213T111645Z`). Reading 1,925 positions of binary16 K/V for 52 layers is about 0.1 GB, so
  the kernel is far from its memory bound. The attention kernel is the next thing to speed up. Prompt reading shows
  the same: attention is 57% of the exact route's 31.1 s profile at 1,925 tokens.
- **Where narrow helps.** Rounds of 2 to 8 rows (maxima 1 to 7) gain the most. Maxima 8 and 15 verify 9 and 16
  rows, so they keep the sixteen-row launch and gain only in the drafter. The bench figures are in
  [QUALITY.md](QUALITY.md) and the README.

### Reading the round profile

`--profile` prints, per drafted run, milliseconds per round for: the verify
forward (with the time of its K-quant projections and of its attention from
device events), the verify head (logits to the host), the drafter's input
rows, block pass and head, the context appends, and "host and other" (the
round's wall time minus the stages: sampling, tap packing, the loop). It
also counts the target passes per round by rows and their launch width.
Every stage synchronises its stream when profiling, so a profiled run is
slower than an unprofiled one; compare stages, not tokens/s.

Expected target pass from the speed model (projections only, the Q4 file):
about 81 ms at one row (GEMV, memory-bound at about 186 GB/s), about 81 to
85 ms at 4 rows, 85 to 95 ms at 8 rows, about 135 ms at 16 rows (the
sixteen-row kernel is compute-bound at about 8.4 ms per row). A 0.3.0 round of
2 to 16 rows always paid the 16-row figure.

| Symptom | Most likely cause | First check |
| --- | --- | --- |
| "narrow bits DIFFER" for one class | the narrow instantiation contracts or schedules that class differently from the sixteen-row file (the order is the same: the CPU mirror passes) | leave `narrow_rows` off; report the class and width |
| narrow on, D1 fails, kernels and tiny pass | a launch reads or writes past the rows the buffers hold (a width above the padded rows) | the engine's chunk and head buffers hold at least 16 rows; the route never launches more than 8 |
| profile: one round shows two verify-forward calls | a second target pass per round; the loops are written to make exactly one | the profile's "calls" column against "rounds" |
| profile: "host and other" above 20% | the logits copy of every verify row (201,818 floats a row) and host sampling | the verify head stage includes the copy; a device argmax for greedy rows is the next lever |
