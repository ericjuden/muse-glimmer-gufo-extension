// BF16 device operations of the Muse-Glimmer HIP engine.
// Adapted and modified from mecattaf/hy-memory-gufo-extension 8f420cae
// src/hymemory/native_ops.hpp (same author; Apache-2.0 Granite lineage, MIT
// here). Kept: DeviceBuffer, Check, BF16<->FP32 conversion, residual add,
// SwiGLU, embedding gather, K/V append, the hipBLASLt Blas with its BF16
// affine and eager attention (QK, PV per KV head, the 0.1.1 one-query
// repeated-value PV layout). Changed: RMS norms (FP32 inside, one BF16
// rounding, centered `1 + w`, plain `w` and weightless variants), RoPE from
// host tables, attention masks by absolute key range and sliding window,
// FP32 softmax with a reciprocal epilogue. New: sigmoid gate, softcap, FP32
// row softmax, the FP32-output affine of the GGUF engine's fast prefill.
// Removed: MoE routing, gather/accumulate, layer norm, GELU.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace muse_glimmer::native {

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
  // Grows only. Previous users must be complete; contents are not retained.
  // The old allocation is released first, so live storage never exceeds
  // size(). Failed growth leaves an empty, reusable buffer.
  void Resize(std::size_t bytes);
  void Upload(std::span<const std::byte> bytes);
  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return bytes_; }

private:
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
};

void Check(hipError_t result, const char* operation);

void Bf16ToFloat(const void* input, float* output, std::size_t count,
                 hipStream_t stream);
// output = round(left + right), elementwise (BF16 residual add).
void Add(const void* left, const void* right, void* output, std::size_t count,
         hipStream_t stream);

// Muse-Glimmer centered RMS norm: round(x * r * (1 + w)), r = 1/sqrt(mean
// x^2 + eps) in FP32, one rounding. In place is allowed.
void CenteredRmsNorm(const void* input, const void* weight, void* output,
                     std::size_t rows, std::size_t width, float epsilon,
                     hipStream_t stream);
// The final norm: round(x * r * w).
void ScaledRmsNorm(const void* input, const void* weight, void* output,
                   std::size_t rows, std::size_t width, float epsilon,
                   hipStream_t stream);
// Weightless norm, then a scalar: round(round(x * r) * post_scale). The
// embedding norm and the k norm use post_scale 1 (exactly one rounding); the
// q norm uses the QK scale factor.
void WeightlessRmsNorm(const void* input, void* output, std::size_t rows,
                       std::size_t width, float epsilon, float post_scale,
                       hipStream_t stream);

// output[row] = table[ids[row]] (BF16 rows of `width`).
void Embedding(const void* table, const std::uint32_t* ids, void* output,
               std::size_t rows, std::size_t width, hipStream_t stream);

// Rotary embedding of q [rows][q_heads][dim] and k [rows][k_heads][dim] in
// place, positions start..start+rows-1, BF16 cos/sin tables [pos][dim/2].
void Rope(void* query, void* key, std::size_t rows, std::size_t query_heads,
          std::size_t key_heads, std::size_t dimension, std::size_t start,
          const void* cos_table, const void* sin_table, hipStream_t stream);

void WriteKv(const void* keys, const void* values, void* cache_keys,
             void* cache_values, std::size_t rows, std::size_t width,
             std::size_t start, hipStream_t stream);

// values = round(values * round(sigmoid(gate))), elementwise.
void SigmoidGate(void* values, const void* gate, std::size_t count,
                 hipStream_t stream);
// output = round(round(silu(gate)) * up), elementwise; output may be gate.
void SwiGlu(const void* gate, const void* up, void* output, std::size_t count,
            hipStream_t stream);
// logits = softcap(head) widened to FP32 (numerics.hpp SoftcapBf16).
void Softcap(const void* head, float* logits, std::size_t count,
             float multiplier, float cap, hipStream_t stream);
// logits = cap * tanh(multiplier * head / cap) in FP32 with no intermediate
// rounding (the Jacobian lens read-out; engine.hpp LensHeadReadout).
void SoftcapF32(const void* head, float* logits, std::size_t count,
                float multiplier, float cap, hipStream_t stream);
// Elementwise silu / sigmoid of BF16 values into BF16 (device tests only).
void SiluTable(const void* input, void* output, std::size_t count,
               hipStream_t stream);
void SigmoidTable(const void* input, void* output, std::size_t count,
                  hipStream_t stream);
// FP32 softmax of each row in place: exp(x - max) * (1 / sum).
void SoftmaxRows(float* values, std::size_t rows, std::size_t width,
                 hipStream_t stream);

class Blas {
public:
  Blas();
  ~Blas();
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
  // output[rows][out] = input[rows][in] x weight[out][in]^T, BF16 in and
  // out, FP32 accumulation.
  void Linear(const void* input, const void* weight, void* output,
              std::size_t rows, std::size_t output_width,
              std::size_t input_width, hipStream_t stream);
  // The same product with an FP32 output: BF16 in, FP32 accumulation, no
  // output rounding (the GGUF engine's fast prefill). Throws
  // std::runtime_error when hipBLASLt has no algorithm for this type
  // combination and shape on the device; FloatOutputAvailable asks first.
  void LinearFloatOutput(const void* input, const void* weight, float* output,
                         std::size_t rows, std::size_t output_width,
                         std::size_t input_width, hipStream_t stream);
  // Whether hipBLASLt offers the FP32-output product for this shape (the
  // plan it resolves is kept for LinearFloatOutput).
  bool FloatOutputAvailable(std::size_t rows, std::size_t output_width,
                            std::size_t input_width) noexcept;
  // Eager attention of `queries` rows at absolute positions
  // query_start.. over `keys` cache rows at absolute positions key_start..
  // (key/value point at the cache row of key_start). Scores and
  // probabilities are BF16 as in the bf16 graph; masked keys (kv_layout.hpp
  // Masked with `window`, 0 = full layer) get the BF16 lowest value.
  // Output [queries][heads * dim] BF16. `value_capacity` reserves the
  // one-query repeated-value buffer for that many keys.
  void Attention(const void* query, const void* key, const void* value,
                 void* output, std::size_t queries, std::size_t keys,
                 std::size_t query_heads, std::size_t key_heads,
                 std::size_t head_dim, float scale, std::size_t query_start,
                 std::size_t key_start, std::size_t window, hipStream_t stream,
                 std::size_t value_capacity = 0);
  // Allocates the score and repeated-value scratch up front (the memory
  // claim), so an out-of-memory happens at load and not mid-generation.
  void Reserve(std::size_t score_bytes, std::size_t repeated_value_bytes);
  std::size_t ScratchBytes() const noexcept;
  // Drops cached attention plans (one per key count) once too many exist;
  // the caller synchronises its stream first.
  void TrimPlans(std::size_t keep);
  std::size_t AttentionPlanCount() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace muse_glimmer::native
