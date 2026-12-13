// Device operations of the Muse-Glimmer vision tower (HIP, gfx1151). Own
// work (MIT). The split (simple elementwise and one-block-per-row kernels
// beside library GEMMs) follows mecattaf/unlimited-svg-gufo-extension
// 8770ca92 src/unlimited_svg/vision_ops.{hip,hpp} (MIT); the kernels and the
// BF16 hipBLAS GEMM wrapper here are new (no code copied), so this package
// compiles without the text engine's ops. Internal to vision.hip; included by
// HIP sources only.
//
// All activations are bf16 stored as uint16_t unless a name says f32. Every
// function enqueues on the stream given at construction and throws
// std::runtime_error on a launch or library failure.
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace muse_glimmer::vision::device {

using Bf16 = std::uint16_t;

void Check(hipError_t result, const char* what);

// Owning device allocation; grows, never shrinks, contents not kept.
class Buffer {
public:
  Buffer() = default;
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;
  void Reserve(std::size_t bytes);
  void* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return bytes_; }
  template<typename T>
  T* as() const noexcept {
    return static_cast<T*>(data_);
  }

private:
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
};

// Host round-to-nearest-even float -> bf16 and back.
Bf16 HostToBf16(float value);
float HostFromBf16(Bf16 value);

class Ops {
public:
  explicit Ops(hipStream_t stream);
  ~Ops();
  Ops(const Ops&) = delete;
  Ops& operator=(const Ops&) = delete;
  hipStream_t stream() const noexcept { return stream_; }

  void F32ToBf16(const float* in, Bf16* out, std::size_t count);
  void Bf16ToF32(const Bf16* in, float* out, std::size_t count);

  // out[r][o] = bf16(sum_i in[r][i] * weight[o][i] (+ bias[o])), FP32
  // accumulation, one rounding (bias preloaded into `out`, beta 1).
  void Linear(const Bf16* in, const Bf16* weight, const Bf16* bias, Bf16* out,
              std::size_t rows, std::size_t out_width, std::size_t in_width);

  // values[t][d] = bf16(values[t][d] + bf16(sum_k table[taps[t][k]][d] *
  // w[t][k]))
  void AddPositions(Bf16* values, const Bf16* table, const std::uint32_t* taps,
                    const float* weights, std::size_t rows, std::size_t width);

  // LayerNorm with weight and bias, FP32 inside, bf16 out.
  void LayerNorm(const Bf16* in, const Bf16* weight, const Bf16* bias,
                 Bf16* out, std::size_t rows, std::size_t width, float eps);

  // out[i] = in[rows[i]], `width` bf16 per row.
  void GatherRows(const Bf16* in, const std::uint32_t* rows, Bf16* out,
                  std::size_t count, std::size_t width);

  // In place on [rows][heads][dim]: x = bf16(x * cos + rotate_half(x) * sin),
  // cos and sin [rows][dim] FP32 (already rounded to bf16 values).
  void Rope(Bf16* values, const float* cos, const float* sin, std::size_t rows,
            std::size_t heads, std::size_t dim);

  // Eager attention of the query rows [q_begin, q_end) over the key rows
  // [k_begin, k_end) of q, k, v ([rows][heads][dim], row stride heads*dim),
  // written to out at the query rows. Scores bf16(bf16(qk) * scale), FP32
  // softmax rounded to bf16, bf16 P.V. `scores` and `probs` must hold
  // heads * chunk * keys FP32 / bf16 values; queries go in chunks of `chunk`.
  void Attention(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out,
                 std::size_t q_begin, std::size_t q_end, std::size_t k_begin,
                 std::size_t k_end, std::size_t heads, std::size_t dim,
                 float scale, float* scores, Bf16* probs, std::size_t chunk);

  // x = bf16(x + y)
  void Add(Bf16* x, const Bf16* y, std::size_t count);
  // In place exact (erf) GELU, FP32 inside.
  void Gelu(Bf16* values, std::size_t count);
  // out[r][d * area + s] = in[source[r * area + s]][d]
  void MergeGather(const Bf16* in, const std::uint32_t* source, Bf16* out,
                   std::size_t merged_rows, std::size_t width,
                   std::size_t area);
  // out (FP32) = bf16(x * (mean(x^2) + eps)^-0.5), weightless.
  void RmsNormToF32(const Bf16* in, float* out, std::size_t rows,
                    std::size_t width, float eps);

private:
  void BroadcastRows(const Bf16* row, Bf16* out, std::size_t rows,
                     std::size_t width);
  hipStream_t stream_;
  hipblasHandle_t blas_ = nullptr;
};

}  // namespace muse_glimmer::vision::device
