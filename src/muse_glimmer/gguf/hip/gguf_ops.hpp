// FP32 device operations of the Muse-Glimmer GGUF engine. Own work (MIT),
// except the K-quant products, which call the vendored Gufo kernels
// (third_party/gufo-qwen-kernels). Every kernel here works on one row (or
// one row and head) per work-group with a fixed reduction order, so a row's
// result does not depend on how many rows a launch holds (requirement G-inv,
// docs/HARDWARE.md). The operations follow llama.cpp b11719's CPU forms
// (docs/MODEL-CONTRACTS.md, "GGUF graph"): RMS sums of squares in double,
// mean and scale in FP32, sigmoid and SiLU as 1/(1+exp(-x)) and
// x/(1+exp(-x)), the soft-cap as scale, 1/cap, tanh, cap.
#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"

namespace muse_glimmer::gguf_ops {

// out[r] = weightless RMS norm (eps) of the dequantized row ids[r] of
// `table` (rows of `width` values stored as `type`, `row_bytes` each).
void EmbedRows(QuantType type, const void* table, std::size_t row_bytes,
               const std::uint32_t* ids, float* out, std::size_t rows,
               std::size_t width, float eps, hipStream_t stream);

// The dequantized rows ids[0..rows) without any norm (the drafter's input,
// llama.cpp src/models/dflash.cpp:947).
void GatherRows(QuantType type, const void* table, std::size_t row_bytes,
                const std::uint32_t* ids, float* out, std::size_t rows,
                std::size_t width, hipStream_t stream);

// Gather the raw [anchor, mask, ..., mask] block without uploading IDs.
void GatherDraftRows(const GgufDeviceTensor& table, std::uint32_t anchor,
                     std::uint32_t mask, float* out, std::size_t rows,
                     hipStream_t stream);

// Dequantized rows first..first+rows of a stored matrix (tests: K2).
void DequantizeRows(QuantType type, const void* matrix, std::size_t row_bytes,
                    std::size_t first, std::size_t rows, std::size_t width,
                    float* out, hipStream_t stream);

// out = (x * 1/sqrtf(mean(x^2) + eps)) * weight per row; weight may be null
// (weightless); out may alias in.
void RmsNorm(const float* in, const float* weight, float* out, std::size_t rows,
             std::size_t width, float eps, hipStream_t stream);

// residual += RMSNorm(branch) * weight. Retain the intermediate FP32
// rounding of the separate norm and add launches. When supplied, tap also
// receives the updated residual with tap_stride floats between rows.
void PostNormAdd(const float* branch, const float* weight, float* residual,
                 std::size_t rows, std::size_t width, float eps,
                 hipStream_t stream, float* tap = nullptr,
                 std::size_t tap_stride = 0);

// The same per head of `dim` values, in place: values[row][head][dim] with
// `row_stride` floats between rows; weight [dim].
void HeadRmsNorm(float* values, const float* weight, std::size_t rows,
                 std::size_t heads, std::size_t dim, std::size_t row_stride,
                 float eps, hipStream_t stream);

// llama.cpp NORM RoPE (pairs of adjacent values) on q [rows][q_heads][dim]
// and k [rows][k_heads][dim], positions start..start+rows-1, FP32 tables
// [position][dim/2].
void RopeNorm(float* q, float* k, std::size_t rows, std::size_t q_heads,
              std::size_t k_heads, std::size_t dim, std::size_t start,
              const float* cosines, const float* sines, hipStream_t stream);

// Tiled FP16 keys interleave 8-channel groups across positions. A cache
// keeps one layout for its whole lifetime. Complete tiles keep the same
// allocation as row-major keys, including the drafter's extra block.
inline constexpr unsigned kTargetKeyTile = 64;
inline constexpr unsigned kDraftKeyTile = 16;

// Official target geometry, binary16 cache. Normalize Q and K, rotate
// both when tables are present and store the new K/V rows directly.
void PrepareHeads128(float* q, const float* k, const float* v,
                     const float* q_weight, const float* k_weight,
                     void* k_cache, void* v_cache, std::size_t rows,
                     std::size_t start, float eps, const float* cosines,
                     const float* sines, hipStream_t stream,
                     bool tiled_keys = false);

// Stores rows of k and v ([rows][width]) at positions start.. of the caches
// (binary16, round to nearest even, or FP32).
void WriteKv(const float* k, const float* v, void* k_cache, void* v_cache,
             std::size_t rows, std::size_t width, std::size_t start, bool fp32,
             hipStream_t stream, bool tiled_keys = false);

// Reads tiled binary16 keys and ordinary values. A block end selects the
// eight-KV-head draft graph. Otherwise this is the two-KV-head target.
void TiledAttention128(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       std::size_t window, float scale, hipStream_t stream,
                       std::optional<std::size_t> block_end = std::nullopt);

// Causal attention of q [rows][q_heads][dim] at positions start.. over the
// cache (keys FirstKey(p, window)..p), scores scaled by `scale`, FP32
// online softmax over fixed 64-key tiles, into out [rows][q_heads][dim].
// Query head h reads key/value head h / (q_heads / kv_heads).
void Attention(const float* q, const void* k_cache, const void* v_cache,
               float* out, std::size_t rows, std::size_t start,
               std::size_t q_heads, std::size_t kv_heads, std::size_t dim,
               std::size_t window, float scale, bool fp32, hipStream_t stream);

// Fractional Q4 KV on global attention layers of the 1.5 target only.
// Fixed geometry: two KV heads of 128 and 32 query heads.
void WriteGlobalKv(const float* k, const float* v, void* keys, void* values,
                   std::size_t rows, std::size_t start, hipStream_t stream);
void GlobalKvAttention(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       float scale, hipStream_t stream);

// Shared paired FP16 path for 32 query heads of width 128. A block end
// selects the eight-KV-head DFlash graph, otherwise use the two-KV-head
// causal target. Return false for unaligned caches.
bool TryAttention128(const float* q, const void* k_cache, const void* v_cache,
                     float* out, std::size_t rows, std::size_t start,
                     std::size_t window, float scale, hipStream_t stream,
                     std::optional<std::size_t> block_end = std::nullopt);

// General geometry and FP32 cache fallback. The kernel test also runs
// this implementation on the 128-channel shape as a bitwise reference.
void AttentionGeneric(const float* q, const void* k_cache, const void* v_cache,
                      float* out, std::size_t rows, std::size_t start,
                      std::size_t q_heads, std::size_t kv_heads,
                      std::size_t dim, std::size_t window, float scale,
                      bool fp32, hipStream_t stream);

// Diagnostic only, never on a served path: the same attention with the
// arithmetic of llama.cpp's CPU flash attention on a binary16 cache (q
// rounded to binary16, keys one at a time, the value accumulator kept in
// binary16), to measure how much of the distance to the llama.cpp capture is
// that arithmetic (GgufEngineOptions::emulate_llama_cpu_attention).
// Binary16 caches only; dim a power of two up to 256.
void AttentionLlamaCpuF16(const float* q, const void* k_cache,
                          const void* v_cache, float* out, std::size_t rows,
                          std::size_t start, std::size_t q_heads,
                          std::size_t kv_heads, std::size_t dim,
                          std::size_t window, float scale, hipStream_t stream);

// values *= 1 / (1 + exp(-gate)).
void SigmoidMul(float* values, const float* gate, std::size_t count,
                hipStream_t stream);
// gate = gate / (1 + exp(-gate)) * up.
void SwiGlu(float* gate, const float* up, std::size_t count,
            hipStream_t stream);
// inout += other.
void Add(float* inout, const float* other, std::size_t count,
         hipStream_t stream);
// values = cap * tanh((values * scale) * (1 / cap)); cap 0: values * scale.
void Softcap(float* values, std::size_t count, float scale, float cap,
             hipStream_t stream);
// Row softmax in place: exp(x - max) * (1 / sum).
void SoftmaxRows(float* values, std::size_t rows, std::size_t width,
                 hipStream_t stream);
// Argmax over the first width columns per row, lowest index on ties.
void ArgmaxRows(const float* values, std::size_t rows, std::size_t stride,
                std::size_t width, std::int32_t* out, hipStream_t stream);

// Greedy verification. The inputs may be overwritten. With insufficient
// scratch this falls back to the separate Softcap and ArgmaxRows calls.
void SoftcapArgmaxRows(float* values, std::size_t rows, std::size_t stride,
                       std::size_t width, float scale, float cap, void* scratch,
                       std::size_t bytes, std::int32_t* ids,
                       hipStream_t stream);

// Four independent 1.5 compact projections (Q, gate, K, V) in one
// launch. Input and outputs have room for the entire padded width.
void ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                      const float* input, const std::array<float*, 4>& outputs,
                      std::size_t width, hipStream_t stream);

// Paired FFN projections and SiLU on compact 1.5 weights. Both input and
// output include all padding rows of the physical launch width. The
// input requires 16-byte alignment for vector loads.
void ProjectSwiGlu(const GgufDeviceTensor& gate, const GgufDeviceTensor& up,
                   const float* input, float* output, std::size_t width,
                   hipStream_t stream);

// Only after a complete uniform Q4_K scan. Rewrites a target layer
// matrix in place. The owner marks its layout compact after this call.
void RepackCompact(void* data, const GgufDeviceTensor& t, hipStream_t stream);

// y [rows][m] = x [rows][k] x w^T for a stored block matrix w [m][k], through
// the vendored sixteen-row kernel: `rows` must be a multiple of 16. With
// `grouped`, full 64-row spans run as one four-group launch; otherwise every
// group of sixteen is its own launch. Either way each row's bits are those of
// a single-group launch (checked bit for bit by muse_glimmer.gpu.q4_kernels
// for the grouped form).
void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows, bool grouped,
                  hipStream_t stream, bool uniform_q4 = false,
                  GgufLayout layout = GgufLayout::kCanonical);

// ---- M4 (verify) ----
// Which launch a projection of `rows` real rows takes (plan muse-quant-2,
// section 1.2, below the fast prefill route): gguf_plan::LaunchWidth.
struct MatmulRoute {
  bool gemv = false;     // one row through the single-row GEMV (not Q8_0)
  bool narrow = false;   // widths 4 and 8, plus 5 and 9 for Q4_K
  bool grouped = false;  // full 64-row spans as one four-group launch
  bool uniform_q4 = false;  // 1.5 only, verified by the engine's load scan
  GgufLayout layout = GgufLayout::kCanonical;
};

// y [rows][m] = x [rows][k] x w^T through the launch MatmulRoute picks. x and
// y hold at least PaddedRows(rows) rows (the rows past `rows` up to the launch
// width are computed and ignored). With every field false but `grouped`, this
// is exactly the sixteen-row call above on PaddedRows(rows).
void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows,
                  const MatmulRoute& route, hipStream_t stream);

// One launch of the vendored narrow kernel: `width` rows of x into
// `width` rows of y. Each row's bits are meant to equal the sixteen-row
// launch's (muse_glimmer.gpu.q4_kernels prints "narrow bits same").
void KQuantRows(QuantType type, const void* w, const float* x, float* y,
                std::size_t m, std::size_t k, std::size_t width,
                hipStream_t stream);
// ---- end M4 (verify) ----

// y [m] = w [m][k] x [k] through the vendored single-row GEMV (tests: the
// decode route Gufo uses beside the batch kernel).
void Gemv(QuantType type, const void* w, const float* x, float* y,
          std::size_t m, std::size_t k, hipStream_t stream);

// Diagnostic only, never on a served path: out = the FP32 values of `rows`
// rows of `width` (a multiple of 256) after a round trip through llama.cpp's
// Q8_K activation format (ggml quantize_row_q8_K_ref), which its CPU matmul
// applies before every K-quant dot product. Used to show how much of the
// distance to the llama.cpp CPU reference is that rounding
// (GgufEngineOptions::emulate_q8k_activations).
void Q8KRoundTrip(const float* in, float* out, std::size_t rows,
                  std::size_t width, hipStream_t stream);

}  // namespace muse_glimmer::gguf_ops
