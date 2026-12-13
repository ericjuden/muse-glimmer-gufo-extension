// Device operations of the Muse-Glimmer vision tower. See vision_ops.hpp.
// Own work (MIT). Written and compiled; not executed in the code round.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "vision_ops.hpp"

namespace muse_glimmer::vision::device {
namespace {

constexpr unsigned kThreads = 256;

__device__ inline Bf16 ToBf16(float f) {
  std::uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((u >> 16) | 0x40U);
  u += 0x7fffU + ((u >> 16) & 1U);
  return static_cast<Bf16>(u >> 16);
}

__device__ inline float FromBf16(Bf16 b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

__device__ inline float RoundBf16(float f) {
  return FromBf16(ToBf16(f));
}

// Block-wide sum over kThreads threads (shared-memory tree; wave size free).
__device__ inline float BlockSum(float value, float* shared) {
  shared[threadIdx.x] = value;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step)
      shared[threadIdx.x] += shared[threadIdx.x + step];
    __syncthreads();
  }
  const float total = shared[0];
  __syncthreads();
  return total;
}

__device__ inline float BlockMax(float value, float* shared) {
  shared[threadIdx.x] = value;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step)
      shared[threadIdx.x] =
          fmaxf(shared[threadIdx.x], shared[threadIdx.x + step]);
    __syncthreads();
  }
  const float total = shared[0];
  __syncthreads();
  return total;
}

__global__ void F32ToBf16Kernel(const float* in, Bf16* out, std::size_t count) {
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = ToBf16(in[i]);
}

__global__ void Bf16ToF32Kernel(const Bf16* in, float* out, std::size_t count) {
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = FromBf16(in[i]);
}

__global__ void BroadcastKernel(const Bf16* row, Bf16* out, std::size_t rows,
                                std::size_t width) {
  const std::size_t count = rows * width;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = row[i % width];
}

__global__ void AddPositionsKernel(Bf16* values, const Bf16* table,
                                   const std::uint32_t* taps,
                                   const float* weights, std::size_t rows,
                                   std::size_t width) {
  const std::size_t count = rows * width;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t t = i / width, d = i % width;
    float sum = 0.0F;
    for (int k = 0; k < 4; ++k)
      sum += FromBf16(
                 table[static_cast<std::size_t>(taps[t * 4 + k]) * width + d]) *
             weights[t * 4 + k];
    values[i] = ToBf16(FromBf16(values[i]) + RoundBf16(sum));
  }
}

__global__ void LayerNormKernel(const Bf16* in, const Bf16* weight,
                                const Bf16* bias, Bf16* out, std::size_t width,
                                float eps) {
  __shared__ float shared[kThreads];
  const Bf16* x = in + blockIdx.x * width;
  Bf16* y = out + blockIdx.x * width;
  float sum = 0.0F;
  for (std::size_t i = threadIdx.x; i < width; i += kThreads)
    sum += FromBf16(x[i]);
  const float mean = BlockSum(sum, shared) / static_cast<float>(width);
  float squares = 0.0F;
  for (std::size_t i = threadIdx.x; i < width; i += kThreads) {
    const float c = FromBf16(x[i]) - mean;
    squares += c * c;
  }
  const float variance = BlockSum(squares, shared) / static_cast<float>(width);
  const float inverse = rsqrtf(variance + eps);
  for (std::size_t i = threadIdx.x; i < width; i += kThreads)
    y[i] = ToBf16((FromBf16(x[i]) - mean) * inverse * FromBf16(weight[i]) +
                  FromBf16(bias[i]));
}

__global__ void GatherKernel(const Bf16* in, const std::uint32_t* rows,
                             Bf16* out, std::size_t count, std::size_t width) {
  const std::size_t total = count * width;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = in[static_cast<std::size_t>(rows[i / width]) * width + i % width];
}

__global__ void RopeKernel(Bf16* values, const float* cos, const float* sin,
                           std::size_t rows, std::size_t heads,
                           std::size_t dim) {
  const std::size_t half = dim / 2;
  const std::size_t total = rows * heads * half;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t j = i % half;
    const std::size_t head = (i / half) % heads;
    const std::size_t row = i / (half * heads);
    Bf16* x = values + (row * heads + head) * dim;
    const float* c = cos + row * dim;
    const float* s = sin + row * dim;
    const float a = FromBf16(x[j]);
    const float b = FromBf16(x[j + half]);
    // rotate_half(x) = cat(-x[half:], x[:half])
    x[j] = ToBf16(a * c[j] + (-b) * s[j]);
    x[j + half] = ToBf16(b * c[j + half] + a * s[j + half]);
  }
}

// One block per score row: s = bf16(bf16(s) * scale); FP32 softmax; bf16 out.
__global__ void SoftmaxKernel(float* scores, Bf16* probs, std::size_t columns,
                              float scale) {
  __shared__ float shared[kThreads];
  float* row = scores + blockIdx.x * columns;
  Bf16* out = probs + blockIdx.x * columns;
  float best = -INFINITY;
  for (std::size_t i = threadIdx.x; i < columns; i += kThreads) {
    const float s = RoundBf16(RoundBf16(row[i]) * scale);
    row[i] = s;
    best = fmaxf(best, s);
  }
  best = BlockMax(best, shared);
  float total = 0.0F;
  for (std::size_t i = threadIdx.x; i < columns; i += kThreads) {
    const float e = expf(row[i] - best);
    row[i] = e;
    total += e;
  }
  total = BlockSum(total, shared);
  for (std::size_t i = threadIdx.x; i < columns; i += kThreads)
    out[i] = ToBf16(row[i] / total);
}

__global__ void AddKernel(Bf16* x, const Bf16* y, std::size_t count) {
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    x[i] = ToBf16(FromBf16(x[i]) + FromBf16(y[i]));
}

__global__ void GeluKernel(Bf16* values, std::size_t count) {
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const float x = FromBf16(values[i]);
    values[i] = ToBf16(0.5F * x * (1.0F + erff(x * 0.70710678118654752F)));
  }
}

__global__ void MergeGatherKernel(const Bf16* in, const std::uint32_t* source,
                                  Bf16* out, std::size_t merged_rows,
                                  std::size_t width, std::size_t area) {
  const std::size_t total = merged_rows * width * area;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t r = i / (width * area);
    const std::size_t rest = i % (width * area);
    const std::size_t d = rest / area, slot = rest % area;
    out[i] = in[static_cast<std::size_t>(source[r * area + slot]) * width + d];
  }
}

__global__ void RmsNormKernel(const Bf16* in, float* out, std::size_t width,
                              float eps) {
  __shared__ float shared[kThreads];
  const Bf16* x = in + blockIdx.x * width;
  float* y = out + blockIdx.x * width;
  float sum = 0.0F;
  for (std::size_t i = threadIdx.x; i < width; i += kThreads) {
    const float v = FromBf16(x[i]);
    sum += v * v;
  }
  const float mean = BlockSum(sum, shared) / static_cast<float>(width);
  const float factor = powf(mean + eps, -0.5F);
  for (std::size_t i = threadIdx.x; i < width; i += kThreads)
    y[i] = RoundBf16(FromBf16(x[i]) * factor);
}

unsigned Blocks(std::size_t count) {
  const std::size_t blocks = (count + kThreads - 1) / kThreads;
  return static_cast<unsigned>(std::clamp<std::size_t>(blocks, 1, 65535));
}

void CheckBlas(hipblasStatus_t status, const char* what) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("Muse-Glimmer vision: hipBLAS ") +
                             what + " failed (" +
                             std::to_string(static_cast<int>(status)) + ")");
}

int Int(std::size_t value, const char* what) {
  if (value > 0x7fffffffU)
    throw std::runtime_error(std::string("Muse-Glimmer vision: ") + what +
                             " too large");
  return static_cast<int>(value);
}

}  // namespace

void Check(hipError_t result, const char* what) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string("Muse-Glimmer vision: ") + what +
                             ": " + hipGetErrorString(result));
}

Buffer::~Buffer() {
  if (data_)
    (void)hipFree(data_);
}

Buffer::Buffer(Buffer&& other) noexcept
    : data_(other.data_), bytes_(other.bytes_) {
  other.data_ = nullptr;
  other.bytes_ = 0;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    if (data_)
      (void)hipFree(data_);
    data_ = other.data_;
    bytes_ = other.bytes_;
    other.data_ = nullptr;
    other.bytes_ = 0;
  }
  return *this;
}

void Buffer::Reserve(std::size_t bytes) {
  if (bytes <= bytes_)
    return;
  if (data_) {
    Check(hipFree(data_), "hipFree");
    data_ = nullptr;
    bytes_ = 0;
  }
  Check(hipMalloc(&data_, bytes), "hipMalloc");
  bytes_ = bytes;
}

Bf16 HostToBf16(float value) {
  std::uint32_t u = 0;
  std::memcpy(&u, &value, 4);
  if ((u & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((u >> 16) | 0x40U);
  u += 0x7fffU + ((u >> 16) & 1U);
  return static_cast<Bf16>(u >> 16);
}

float HostFromBf16(Bf16 value) {
  const std::uint32_t u = static_cast<std::uint32_t>(value) << 16;
  float f = 0;
  std::memcpy(&f, &u, 4);
  return f;
}

Ops::Ops(hipStream_t stream) : stream_(stream) {
  CheckBlas(hipblasCreate(&blas_), "create");
  CheckBlas(hipblasSetStream(blas_, stream_), "set stream");
}

Ops::~Ops() {
  if (blas_)
    (void)hipblasDestroy(blas_);
}

void Ops::F32ToBf16(const float* in, Bf16* out, std::size_t count) {
  F32ToBf16Kernel<<<Blocks(count), kThreads, 0, stream_>>>(in, out, count);
  Check(hipGetLastError(), "F32ToBf16");
}

void Ops::Bf16ToF32(const Bf16* in, float* out, std::size_t count) {
  Bf16ToF32Kernel<<<Blocks(count), kThreads, 0, stream_>>>(in, out, count);
  Check(hipGetLastError(), "Bf16ToF32");
}

void Ops::BroadcastRows(const Bf16* row, Bf16* out, std::size_t rows,
                        std::size_t width) {
  BroadcastKernel<<<Blocks(rows * width), kThreads, 0, stream_>>>(row, out,
                                                                  rows, width);
  Check(hipGetLastError(), "BroadcastRows");
}

void Ops::Linear(const Bf16* in, const Bf16* weight, const Bf16* bias,
                 Bf16* out, std::size_t rows, std::size_t out_width,
                 std::size_t in_width) {
  const float alpha = 1.0F;
  const float beta = bias ? 1.0F : 0.0F;
  if (bias)
    BroadcastRows(bias, out, rows, out_width);
  CheckBlas(
      hipblasGemmEx(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, Int(out_width, "width"),
                    Int(rows, "rows"), Int(in_width, "width"), &alpha, weight,
                    HIP_R_16BF, Int(in_width, "width"), in, HIP_R_16BF,
                    Int(in_width, "width"), &beta, out, HIP_R_16BF,
                    Int(out_width, "width"), HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT),
      "linear");
}

void Ops::AddPositions(Bf16* values, const Bf16* table,
                       const std::uint32_t* taps, const float* weights,
                       std::size_t rows, std::size_t width) {
  AddPositionsKernel<<<Blocks(rows * width), kThreads, 0, stream_>>>(
      values, table, taps, weights, rows, width);
  Check(hipGetLastError(), "AddPositions");
}

void Ops::LayerNorm(const Bf16* in, const Bf16* weight, const Bf16* bias,
                    Bf16* out, std::size_t rows, std::size_t width, float eps) {
  if (!rows)
    return;
  LayerNormKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream_>>>(
      in, weight, bias, out, width, eps);
  Check(hipGetLastError(), "LayerNorm");
}

void Ops::GatherRows(const Bf16* in, const std::uint32_t* rows, Bf16* out,
                     std::size_t count, std::size_t width) {
  GatherKernel<<<Blocks(count * width), kThreads, 0, stream_>>>(in, rows, out,
                                                                count, width);
  Check(hipGetLastError(), "GatherRows");
}

void Ops::Rope(Bf16* values, const float* cos, const float* sin,
               std::size_t rows, std::size_t heads, std::size_t dim) {
  RopeKernel<<<Blocks(rows * heads * dim / 2), kThreads, 0, stream_>>>(
      values, cos, sin, rows, heads, dim);
  Check(hipGetLastError(), "Rope");
}

void Ops::Attention(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out,
                    std::size_t q_begin, std::size_t q_end, std::size_t k_begin,
                    std::size_t k_end, std::size_t heads, std::size_t dim,
                    float scale, float* scores, Bf16* probs,
                    std::size_t chunk) {
  const std::size_t width = heads * dim;
  const std::size_t keys = k_end - k_begin;
  if (!keys || q_end <= q_begin)
    return;
  const float one = 1.0F, zero = 0.0F;
  for (std::size_t q0 = q_begin; q0 < q_end; q0 += chunk) {
    const std::size_t count = std::min(chunk, q_end - q0);
    const auto score_stride = static_cast<hipblasStride>(count * keys);
    // scores[h][q][key] = sum_d q[q0 + q][h][d] * k[k_begin + key][h][d]
    CheckBlas(
        hipblasGemmStridedBatchedEx(
            blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, Int(keys, "keys"),
            Int(count, "queries"), Int(dim, "dim"), &one, k + k_begin * width,
            HIP_R_16BF, Int(width, "width"), static_cast<hipblasStride>(dim),
            q + q0 * width, HIP_R_16BF, Int(width, "width"),
            static_cast<hipblasStride>(dim), &zero, scores, HIP_R_32F,
            Int(keys, "keys"), score_stride, Int(heads, "heads"),
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
        "attention scores");
    SoftmaxKernel<<<static_cast<unsigned>(heads * count), kThreads, 0,
                    stream_>>>(scores, probs, keys, scale);
    Check(hipGetLastError(), "Softmax");
    // out[q0 + q][h][d] = sum_key probs[h][q][key] * v[k_begin + key][h][d]
    CheckBlas(
        hipblasGemmStridedBatchedEx(
            blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, Int(dim, "dim"),
            Int(count, "queries"), Int(keys, "keys"), &one, v + k_begin * width,
            HIP_R_16BF, Int(width, "width"), static_cast<hipblasStride>(dim),
            probs, HIP_R_16BF, Int(keys, "keys"), score_stride, &zero,
            out + q0 * width, HIP_R_16BF, Int(width, "width"),
            static_cast<hipblasStride>(dim), Int(heads, "heads"),
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
        "attention apply");
  }
}

void Ops::Add(Bf16* x, const Bf16* y, std::size_t count) {
  AddKernel<<<Blocks(count), kThreads, 0, stream_>>>(x, y, count);
  Check(hipGetLastError(), "Add");
}

void Ops::Gelu(Bf16* values, std::size_t count) {
  GeluKernel<<<Blocks(count), kThreads, 0, stream_>>>(values, count);
  Check(hipGetLastError(), "Gelu");
}

void Ops::MergeGather(const Bf16* in, const std::uint32_t* source, Bf16* out,
                      std::size_t merged_rows, std::size_t width,
                      std::size_t area) {
  MergeGatherKernel<<<Blocks(merged_rows * width * area), kThreads, 0,
                      stream_>>>(in, source, out, merged_rows, width, area);
  Check(hipGetLastError(), "MergeGather");
}

void Ops::RmsNormToF32(const Bf16* in, float* out, std::size_t rows,
                       std::size_t width, float eps) {
  if (!rows)
    return;
  RmsNormKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream_>>>(
      in, out, width, eps);
  Check(hipGetLastError(), "RmsNorm");
}

}  // namespace muse_glimmer::vision::device
