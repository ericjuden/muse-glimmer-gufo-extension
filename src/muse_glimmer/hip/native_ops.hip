// BF16 primitives of the Muse-Glimmer HIP engine. Adapted and modified from
// mecattaf/hy-memory-gufo-extension 8f420cae src/hymemory/native_ops.hip
// (same author; "BF16 primitives adapted from mecattaf/granite-gufo-
// extension", Apache-2.0 lineage, MIT here); see native_ops.hpp for what was
// kept, changed and added. The hipBLASLt plan code (Resolve,
// ResolveAttention, Linear, the QK/PV batched GEMMs and the one-query
// repeated-value PV of hymemory 0.1.1) is the donor's, with the plan maps
// bounded. The donor's ROCm-torch-matching softmax and RMS reductions are not
// used: the oracle here is CPU torch (transformers 5.17.0, bf16), whose
// rounding points this file follows (numerics.hpp); FP32 reduction orders
// differ and are not matched.
//
// Strict FP32 arithmetic: nothing may be contracted into a fused
// multiply-add (also -ffp-contract=off in extension.cmake), and division and
// sqrt are correctly rounded (-fhip-fp32-correctly-rounded-divide-sqrt), as
// in unlimited-svg-gufo-extension 8770ca92 src/unlimited_svg/text.hip.
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "muse_glimmer/hip/kv_layout.hpp"
#include "muse_glimmer/hip/launch_geometry.hpp"
#include "muse_glimmer/hip/native_ops.hpp"
#include "muse_glimmer/hip/numerics.hpp"

namespace muse_glimmer::native {
namespace {
constexpr unsigned kThreads = 256;
constexpr unsigned kWave = 32;
using Bf16 = std::uint16_t;
using numerics::ReadBf16;
using numerics::RoundBf16;
using numerics::RoundedBf16;

constexpr Bf16 kLowestBf16 = 0xff7fU;  // -3.3895e38, the bf16 finfo.min

// Block-wide FP32 sum or maximum; blockDim.x is a multiple of kWave and at
// most kThreads.
__device__ float Reduce(float value, float* shared, bool maximum = false) {
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const float other = __shfl_xor(value, offset, kWave);
    value = maximum ? fmaxf(value, other) : value + other;
  }
  __syncthreads();
  if (threadIdx.x % kWave == 0)
    shared[threadIdx.x / kWave] = value;
  __syncthreads();
  float result = maximum ? -INFINITY : 0.F;
  for (unsigned i = 0; i < blockDim.x / kWave; ++i)
    result = maximum ? fmaxf(result, shared[i]) : result + shared[i];
  __syncthreads();
  return result;
}

__global__ void ToFloatKernel(const Bf16* input, float* output,
                              std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = ReadBf16(input[i]);
}
__global__ void AddKernel(const Bf16* left, const Bf16* right, Bf16* output,
                          std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = RoundBf16(ReadBf16(left[i]) + ReadBf16(right[i]));
}

enum NormMode : int { kCentered = 0, kScaled = 1, kWeightless = 2 };

// One block per row. Sum of squares in FP32 (a BF16 square is exact in
// FP32), mean = sum / width, r = 1 / sqrt(mean + eps) with correctly rounded
// sqrt and division, which is what CPU torch's rsqrt and pow(-0.5) kernels
// compute. Output rounded once (twice for the weightless norm followed by a
// scalar, as the graph rounds between them).
__global__ void RmsRowsKernel(const Bf16* input, const Bf16* weight,
                              Bf16* output, std::size_t width, float epsilon,
                              float post_scale, int mode) {
  __shared__ float shared[kThreads / kWave];
  const std::size_t offset = std::size_t(blockIdx.x) * width;
  float squares = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float x = ReadBf16(input[offset + i]);
    squares += x * x;
  }
  const float mean = Reduce(squares, shared) / float(width);
  const float inverse = 1.F / sqrtf(mean + epsilon);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float normalized = ReadBf16(input[offset + i]) * inverse;
    float value;
    if (mode == kCentered)
      value = normalized * (1.F + ReadBf16(weight[i]));
    else if (mode == kScaled)
      value = normalized * ReadBf16(weight[i]);
    else
      value = RoundedBf16(normalized) * post_scale;
    output[offset + i] = RoundBf16(value);
  }
}

__global__ void EmbeddingKernel(const Bf16* table, const std::uint32_t* ids,
                                Bf16* output, std::size_t width) {
  const std::size_t row = blockIdx.x;
  const auto* source = table + std::size_t(ids[row]) * width;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    output[row * width + i] = source[i];
}

// q*cos + rotate_half(q)*sin with each product and the sum rounded to BF16;
// rotate_half(q) = cat(-q2, q1).
__global__ void RopeKernel(Bf16* query, Bf16* key, std::size_t query_heads,
                           std::size_t key_heads, std::size_t dimension,
                           std::size_t start, const Bf16* cos_table,
                           const Bf16* sin_table) {
  const std::size_t row = blockIdx.x;
  const std::size_t head = blockIdx.y;
  const std::size_t half = dimension / 2;
  const std::size_t i = threadIdx.x;
  if (i >= half)
    return;
  const float c = ReadBf16(cos_table[(start + row) * half + i]);
  const float s = ReadBf16(sin_table[(start + row) * half + i]);
  Bf16* values = head < query_heads
                     ? query + (row * query_heads + head) * dimension
                     : key + (row * key_heads + head - query_heads) * dimension;
  const float x = ReadBf16(values[i]);
  const float y = ReadBf16(values[i + half]);
  values[i] = RoundBf16(RoundedBf16(x * c) + RoundedBf16(-y * s));
  values[i + half] = RoundBf16(RoundedBf16(y * c) + RoundedBf16(x * s));
}

__global__ void SigmoidGateKernel(Bf16* values, const Bf16* gate,
                                  std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    values[i] = RoundBf16(ReadBf16(values[i]) *
                          ReadBf16(numerics::SigmoidBf16(gate[i])));
}
__global__ void SwiGluKernel(const Bf16* gate, const Bf16* up, Bf16* output,
                             std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] =
        RoundBf16(ReadBf16(numerics::SiluBf16(gate[i])) * ReadBf16(up[i]));
}
__global__ void SoftcapKernel(const Bf16* head, float* logits,
                              std::size_t count, float multiplier, float cap) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    logits[i] = ReadBf16(numerics::SoftcapBf16(head[i], multiplier, cap));
}
// The lens formula in FP32, in the order of its reference
// (tools/reference/capture_reference.py lens_readout): ((m * x) / cap), tanh,
// times cap, with no intermediate rounding.
__global__ void SoftcapF32Kernel(const Bf16* head, float* logits,
                                 std::size_t count, float multiplier,
                                 float cap) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    logits[i] = cap * tanhf((multiplier * ReadBf16(head[i])) / cap);
}
__global__ void SiluTableKernel(const Bf16* input, Bf16* output,
                                std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = numerics::SiluBf16(input[i]);
}
__global__ void SigmoidTableKernel(const Bf16* input, Bf16* output,
                                   std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = numerics::SigmoidBf16(input[i]);
}

// FP32 softmax of one row per block: max, sum of exp(x - max), then
// exp(x - max) * (1 / sum), the order of CPU torch's last-dimension softmax.
template<typename In, typename Out>
__device__ void SoftmaxRow(const In* input, Out* output, std::size_t width,
                           float* shared) {
  const auto load = [&](std::size_t i) {
    if constexpr (sizeof(In) == 2)
      return ReadBf16(input[i]);
    else
      return input[i];
  };
  float maximum = -INFINITY;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    maximum = fmaxf(maximum, load(i));
  maximum = Reduce(maximum, shared, true);
  float sum = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    sum += expf(load(i) - maximum);
  sum = Reduce(sum, shared);
  const float inverse = 1.F / sum;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float p = expf(load(i) - maximum) * inverse;
    if constexpr (sizeof(Out) == 2)
      output[i] = RoundBf16(p);
    else
      output[i] = p;
  }
}
__global__ void ScoreSoftmaxKernel(Bf16* scores, std::size_t keys) {
  __shared__ float shared[kThreads / kWave];
  auto* row = scores + std::size_t(blockIdx.x) * keys;
  SoftmaxRow(row, row, keys, shared);
}
__global__ void FloatSoftmaxKernel(float* values, std::size_t width) {
  __shared__ float shared[kThreads / kWave];
  auto* row = values + std::size_t(blockIdx.x) * width;
  SoftmaxRow(row, row, width, shared);
}

// scores [queries][heads][keys]: round(score * scale), or the lowest BF16 for
// a key the query must not see (kv::Masked at absolute positions).
__global__ void ScaleMaskKernel(Bf16* scores, std::size_t count,
                                std::size_t keys, std::size_t heads,
                                float scale, std::size_t query_start,
                                std::size_t key_start, std::size_t window) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto query_row = i / keys / heads;
    const auto key_row = i % keys;
    scores[i] = kv::Masked(query_start + query_row, key_start + key_row, window)
                    ? kLowestBf16
                    : RoundBf16(ReadBf16(scores[i]) * scale);
  }
}

// One-query PV in hymemory 0.1.1's repeat_kv().contiguous() layout:
// [heads][keys][dim] from the token-major cache.
__global__ void RepeatValueHeadsKernel(const Bf16* input, Bf16* output,
                                       std::size_t count, std::size_t keys,
                                       std::size_t heads, std::size_t key_heads,
                                       std::size_t dimension) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto d = i % dimension;
    const auto key = (i / dimension) % keys;
    const auto head = i / dimension / keys;
    const auto kv_head = head / (heads / key_heads);
    output[i] = input[(key * key_heads + kv_head) * dimension + d];
  }
}

unsigned Blocks(std::size_t count) {
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  if (grid.y != 1)
    throw std::overflow_error(
        "Muse-Glimmer operation exceeds a one-dimensional global axis");
  return grid.x;
}
int Int(std::size_t size) {
  if (size > std::size_t(std::numeric_limits<int>::max()))
    throw std::overflow_error("Muse-Glimmer dimension exceeds int");
  return static_cast<int>(size);
}
// Threads for one row of `width`: a multiple of the wave, at most kThreads.
unsigned RowThreads(std::size_t width) {
  const auto waves =
      (std::min<std::size_t>(width, kThreads) + kWave - 1) / kWave;
  return static_cast<unsigned>(std::max<std::size_t>(waves, 1) * kWave);
}
void LtCheck(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": hipBLASLt status " +
                             std::to_string(int(status)));
}
// Cleanup must not throw while another failure unwinds.
void LogCleanupError(hipError_t error) noexcept {
  if (error != hipSuccess)
    std::fprintf(stderr, "HIP cleanup failed: %s\n", hipGetErrorString(error));
}
void LogCleanupError(hipblasStatus_t error) noexcept {
  if (error != HIPBLAS_STATUS_SUCCESS)
    std::fprintf(stderr, "hipBLASLt cleanup failed: %d\n",
                 static_cast<int>(error));
}
void Norm(const void* input, const void* weight, void* output, std::size_t rows,
          std::size_t width, float epsilon, float post_scale, int mode,
          hipStream_t stream) {
  if (!rows || !width)
    return;
  RmsRowsKernel<<<Int(rows), RowThreads(width), 0, stream>>>(
      static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
      static_cast<Bf16*>(output), width, epsilon, post_scale, mode);
  Check(hipGetLastError(), "launch Muse-Glimmer RMS norm");
}
}  // namespace

void Check(hipError_t result, const char* operation) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(result));
}
DeviceBuffer::DeviceBuffer(std::size_t bytes) {
  Resize(bytes);
}
DeviceBuffer::~DeviceBuffer() {
  if (data_)
    LogCleanupError(hipFree(data_));
}
DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)) {}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    if (data_)
      LogCleanupError(hipFree(data_));
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
  }
  return *this;
}
void DeviceBuffer::Resize(std::size_t bytes) {
  if (bytes <= bytes_)
    return;
  if (data_) {
    Check(hipFree(data_), "release Muse-Glimmer device buffer");
    data_ = nullptr;
    bytes_ = 0;
  }
  void* replacement = nullptr;
  Check(hipMalloc(&replacement, bytes), "allocate Muse-Glimmer device buffer");
  data_ = replacement;
  bytes_ = bytes;
}
void DeviceBuffer::Upload(std::span<const std::byte> bytes) {
  Resize(bytes.size());
  if (!bytes.empty())
    Check(hipMemcpy(data_, bytes.data(), bytes.size(), hipMemcpyHostToDevice),
          "upload Muse-Glimmer buffer");
}

void Bf16ToFloat(const void* input, float* output, std::size_t count,
                 hipStream_t stream) {
  if (count) {
    ToFloatKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), output, count);
    Check(hipGetLastError(), "launch Muse-Glimmer BF16 to F32 conversion");
  }
}
void Add(const void* left, const void* right, void* output, std::size_t count,
         hipStream_t stream) {
  if (count) {
    AddKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(left), static_cast<const Bf16*>(right),
        static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch Muse-Glimmer residual addition");
  }
}
void CenteredRmsNorm(const void* input, const void* weight, void* output,
                     std::size_t rows, std::size_t width, float epsilon,
                     hipStream_t stream) {
  Norm(input, weight, output, rows, width, epsilon, 1.F, kCentered, stream);
}
void ScaledRmsNorm(const void* input, const void* weight, void* output,
                   std::size_t rows, std::size_t width, float epsilon,
                   hipStream_t stream) {
  Norm(input, weight, output, rows, width, epsilon, 1.F, kScaled, stream);
}
void WeightlessRmsNorm(const void* input, void* output, std::size_t rows,
                       std::size_t width, float epsilon, float post_scale,
                       hipStream_t stream) {
  Norm(input, nullptr, output, rows, width, epsilon, post_scale, kWeightless,
       stream);
}
void Embedding(const void* table, const std::uint32_t* ids, void* output,
               std::size_t rows, std::size_t width, hipStream_t stream) {
  if (rows) {
    EmbeddingKernel<<<Int(rows), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(table), ids, static_cast<Bf16*>(output),
        width);
    Check(hipGetLastError(), "launch Muse-Glimmer embedding");
  }
}
void Rope(void* query, void* key, std::size_t rows, std::size_t query_heads,
          std::size_t key_heads, std::size_t dimension, std::size_t start,
          const void* cos_table, const void* sin_table, hipStream_t stream) {
  if (!dimension || dimension % 2 || dimension > 2 * kThreads)
    throw std::invalid_argument(
        "Muse-Glimmer RoPE requires an even head "
        "width of at most 512");
  if (rows) {
    RopeKernel<<<dim3(Int(rows), Int(query_heads + key_heads)),
                 RowThreads(dimension / 2), 0, stream>>>(
        static_cast<Bf16*>(query), static_cast<Bf16*>(key), query_heads,
        key_heads, dimension, start, static_cast<const Bf16*>(cos_table),
        static_cast<const Bf16*>(sin_table));
    Check(hipGetLastError(), "launch Muse-Glimmer rotary embedding");
  }
}
void WriteKv(const void* keys, const void* values, void* cache_keys,
             void* cache_values, std::size_t rows, std::size_t width,
             std::size_t start, hipStream_t stream) {
  Check(hipMemcpyAsync(
            static_cast<Bf16*>(cache_keys) + kv::RowOffset(start, width), keys,
            rows * width * 2, hipMemcpyDeviceToDevice, stream),
        "append Muse-Glimmer keys");
  Check(hipMemcpyAsync(
            static_cast<Bf16*>(cache_values) + kv::RowOffset(start, width),
            values, rows * width * 2, hipMemcpyDeviceToDevice, stream),
        "append Muse-Glimmer values");
}
void SigmoidGate(void* values, const void* gate, std::size_t count,
                 hipStream_t stream) {
  if (count) {
    SigmoidGateKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<Bf16*>(values), static_cast<const Bf16*>(gate), count);
    Check(hipGetLastError(), "launch Muse-Glimmer attention gate");
  }
}
void SwiGlu(const void* gate, const void* up, void* output, std::size_t count,
            hipStream_t stream) {
  if (count) {
    SwiGluKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(gate), static_cast<const Bf16*>(up),
        static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch Muse-Glimmer SwiGLU");
  }
}
void Softcap(const void* head, float* logits, std::size_t count,
             float multiplier, float cap, hipStream_t stream) {
  if (count) {
    SoftcapKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(head), logits, count, multiplier, cap);
    Check(hipGetLastError(), "launch Muse-Glimmer softcap");
  }
}
void SoftcapF32(const void* head, float* logits, std::size_t count,
                float multiplier, float cap, hipStream_t stream) {
  if (count) {
    SoftcapF32Kernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(head), logits, count, multiplier, cap);
    Check(hipGetLastError(), "launch Muse-Glimmer FP32 softcap");
  }
}
void SiluTable(const void* input, void* output, std::size_t count,
               hipStream_t stream) {
  if (count) {
    SiluTableKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch Muse-Glimmer silu table");
  }
}
void SigmoidTable(const void* input, void* output, std::size_t count,
                  hipStream_t stream) {
  if (count) {
    SigmoidTableKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch Muse-Glimmer sigmoid table");
  }
}
void SoftmaxRows(float* values, std::size_t rows, std::size_t width,
                 hipStream_t stream) {
  if (rows && width) {
    FloatSoftmaxKernel<<<Int(rows), kThreads, 0, stream>>>(values, width);
    Check(hipGetLastError(), "launch Muse-Glimmer FP32 softmax");
  }
}

struct Blas::Impl {
  struct Plan {
    hipblasLtMatmulDesc_t operation = nullptr;
    hipblasLtMatrixLayout_t weight = nullptr, input = nullptr, output = nullptr;
    hipblasLtMatmulAlgo_t algorithm{};
    ~Plan() {
      if (operation)
        LogCleanupError(hipblasLtMatmulDescDestroy(operation));
      if (weight)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(weight));
      if (input)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(input));
      if (output)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(output));
    }
  };
  static constexpr std::size_t kWorkspaceBytes = 80ULL << 20;
  hipblasLtHandle_t handle = nullptr;
  DeviceBuffer workspace{kWorkspaceBytes}, scores, repeated_values;
  // (rows, out, in, FP32 output)
  std::map<std::tuple<std::size_t, std::size_t, std::size_t, bool>,
           std::unique_ptr<Plan>>
      plans;
  std::map<std::tuple<bool, std::size_t, std::size_t, std::size_t, std::size_t,
                      std::size_t>,
           std::unique_ptr<Plan>>
      attention_plans;
  Impl() {
    LtCheck(hipblasLtCreate(&handle), "create Muse-Glimmer hipBLASLt handle");
  }
  ~Impl() {
    attention_plans.clear();
    plans.clear();
    if (handle)
      LogCleanupError(hipblasLtDestroy(handle));
  }
  void Select(Plan& plan, const char* what) {
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create Muse-Glimmer matmul preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set Muse-Glimmer matmul workspace");
    }
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan.operation, plan.weight, plan.input, plan.output,
        plan.output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, what);
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(std::string(what) +
                               ": hipBLASLt has no algorithm for this shape");
    plan.algorithm = result.algo;
  }
  Plan& Resolve(std::size_t rows, std::size_t out, std::size_t in,
                bool float_output = false) {
    const auto key = std::make_tuple(rows, out, in, float_output);
    if (auto found = plans.find(key); found != plans.end())
      return *found->second;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create Muse-Glimmer matmul descriptor");
    const hipblasOperation_t transposed = HIPBLAS_OP_T, ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transposed, sizeof(transposed)),
            "set Muse-Glimmer weight transpose");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set Muse-Glimmer input layout");
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->weight, HIP_R_16BF, in, out,
                                        Int(in)),
            "create Muse-Glimmer weight layout");
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->input, HIP_R_16BF, in, rows,
                                        Int(in)),
            "create Muse-Glimmer input layout");
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->output,
                                        float_output ? HIP_R_32F : HIP_R_16BF,
                                        out, rows, Int(out)),
            "create Muse-Glimmer output layout");
    Select(*plan, "select Muse-Glimmer matmul algorithm");
    return *plans.emplace(key, std::move(plan)).first->second;
  }
  Plan& ResolveAttention(bool query_key, std::size_t queries, std::size_t keys,
                         std::size_t heads, std::size_t key_heads,
                         std::size_t dimension) {
    const auto key =
        std::make_tuple(query_key, queries, keys, heads, key_heads, dimension);
    if (auto found = attention_plans.find(key); found != attention_plans.end())
      return *found->second;
    const auto inner = query_key ? dimension : keys;
    const auto out_width = query_key ? keys : dimension;
    const bool repeated_pv = !query_key && queries == 1;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create Muse-Glimmer attention descriptor");
    const auto transpose_a = query_key ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transpose_a, sizeof(transpose_a)),
            "set Muse-Glimmer attention operationA");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set Muse-Glimmer attention operationB");
    LtCheck(hipblasLtMatrixLayoutCreate(
                &plan->weight, HIP_R_16BF, dimension, keys,
                Int(repeated_pv ? dimension : key_heads * dimension)),
            "create Muse-Glimmer attention value layout");
    LtCheck(
        hipblasLtMatrixLayoutCreate(&plan->input, HIP_R_16BF, inner, queries,
                                    Int(repeated_pv ? inner : heads * inner)),
        "create Muse-Glimmer attention probability layout");
    LtCheck(hipblasLtMatrixLayoutCreate(
                &plan->output, HIP_R_16BF, out_width, queries,
                Int(repeated_pv ? out_width : heads * out_width)),
            "create Muse-Glimmer attention output layout");
    const int batch = Int(repeated_pv ? heads : heads / key_heads);
    for (const auto& [layout, stride] :
         {std::pair{plan->weight,
                    repeated_pv ? static_cast<std::int64_t>(keys * dimension)
                                : std::int64_t{0}},
          std::pair{plan->input, static_cast<std::int64_t>(inner)},
          std::pair{plan->output, static_cast<std::int64_t>(out_width)}}) {
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                  sizeof(batch)),
              "set Muse-Glimmer attention batch count");
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                  sizeof(stride)),
              "set Muse-Glimmer attention batch stride");
    }
    Select(*plan, "select Muse-Glimmer attention algorithm");
    return *attention_plans.emplace(key, std::move(plan)).first->second;
  }
};

Blas::Blas() : impl_(std::make_unique<Impl>()) {}
Blas::~Blas() = default;
void Blas::Reserve(std::size_t score_bytes, std::size_t repeated_value_bytes) {
  impl_->scores.Resize(score_bytes);
  impl_->repeated_values.Resize(repeated_value_bytes);
}
std::size_t Blas::ScratchBytes() const noexcept {
  return impl_->workspace.size() + impl_->scores.size() +
         impl_->repeated_values.size();
}
std::size_t Blas::AttentionPlanCount() const noexcept {
  return impl_->attention_plans.size() + impl_->plans.size();
}
void Blas::TrimPlans(std::size_t keep) {
  if (impl_->attention_plans.size() > keep)
    impl_->attention_plans.clear();
  if (impl_->plans.size() > keep)
    impl_->plans.clear();
}
void Blas::Linear(const void* input, const void* weight, void* output,
                  std::size_t rows, std::size_t out, std::size_t in,
                  hipStream_t stream) {
  if (!rows || !out || !in)
    throw std::invalid_argument("empty Muse-Glimmer affine");
  auto& plan = impl_->Resolve(rows, out, in);
  constexpr float alpha = 1.F, beta = 0.F;
  LtCheck(
      hipblasLtMatmul(impl_->handle, plan.operation, &alpha, weight,
                      plan.weight, input, plan.input, &beta, output,
                      plan.output, output, plan.output, &plan.algorithm,
                      impl_->workspace.data(), impl_->workspace.size(), stream),
      "Muse-Glimmer affine");
}
void Blas::LinearFloatOutput(const void* input, const void* weight,
                             float* output, std::size_t rows, std::size_t out,
                             std::size_t in, hipStream_t stream) {
  if (!rows || !out || !in)
    throw std::invalid_argument("empty Muse-Glimmer affine");
  auto& plan = impl_->Resolve(rows, out, in, true);
  constexpr float alpha = 1.F, beta = 0.F;
  LtCheck(
      hipblasLtMatmul(impl_->handle, plan.operation, &alpha, weight,
                      plan.weight, input, plan.input, &beta, output,
                      plan.output, output, plan.output, &plan.algorithm,
                      impl_->workspace.data(), impl_->workspace.size(), stream),
      "Muse-Glimmer affine with FP32 output");
}
bool Blas::FloatOutputAvailable(std::size_t rows, std::size_t out,
                                std::size_t in) noexcept {
  if (!rows || !out || !in)
    return false;
  try {
    (void)impl_->Resolve(rows, out, in, true);
    return true;
  } catch (...) {
    return false;
  }
}
void Blas::Attention(const void* query, const void* key, const void* value,
                     void* output, std::size_t queries, std::size_t keys,
                     std::size_t heads, std::size_t key_heads,
                     std::size_t dimension, float scale,
                     std::size_t query_start, std::size_t key_start,
                     std::size_t window, hipStream_t stream,
                     std::size_t value_capacity) {
  if (!queries || !keys || !key_heads || !heads || heads % key_heads ||
      !dimension || key_start > query_start ||
      key_start + keys != query_start + queries)
    throw std::invalid_argument("invalid Muse-Glimmer attention geometry");
  const auto reserve_keys = value_capacity ? value_capacity : keys;
  if (reserve_keys < keys)
    throw std::invalid_argument("Muse-Glimmer value capacity is below keys");
  impl_->scores.Resize(queries * heads * keys * sizeof(Bf16));
  auto* scores = static_cast<Bf16*>(impl_->scores.data());
  constexpr float alpha = 1.F, beta = 0.F;
  const auto group_heads = heads / key_heads;
  auto& qk =
      impl_->ResolveAttention(true, queries, keys, heads, key_heads, dimension);
  for (std::size_t kv_head = 0; kv_head < key_heads; ++kv_head) {
    const auto head = kv_head * group_heads;
    auto* destination = scores + head * keys;
    LtCheck(
        hipblasLtMatmul(
            impl_->handle, qk.operation, &alpha,
            static_cast<const Bf16*>(key) + kv_head * dimension, qk.weight,
            static_cast<const Bf16*>(query) + head * dimension, qk.input, &beta,
            destination, qk.output, destination, qk.output, &qk.algorithm,
            impl_->workspace.data(), impl_->workspace.size(), stream),
        "Muse-Glimmer eager QK bmm");
  }
  const auto count = queries * heads * keys;
  const auto mask_grid = PointwiseLaunchGrid(count, kThreads);
  ScaleMaskKernel<<<dim3(mask_grid.x, mask_grid.y), kThreads, 0, stream>>>(
      scores, count, keys, heads, scale, query_start, key_start, window);
  Check(hipGetLastError(), "launch Muse-Glimmer attention scale/mask");
  ScoreSoftmaxKernel<<<Int(queries * heads), kThreads, 0, stream>>>(scores,
                                                                    keys);
  Check(hipGetLastError(), "launch Muse-Glimmer attention softmax");
  auto& pv = impl_->ResolveAttention(false, queries, keys, heads, key_heads,
                                     dimension);
  if (queries == 1) {
    const auto values = keys * heads * dimension;
    impl_->repeated_values.Resize(reserve_keys * heads * dimension *
                                  sizeof(Bf16));
    const auto grid = PointwiseLaunchGrid(values, kThreads);
    RepeatValueHeadsKernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(value),
        static_cast<Bf16*>(impl_->repeated_values.data()), values, keys, heads,
        key_heads, dimension);
    Check(hipGetLastError(), "launch Muse-Glimmer repeated value heads");
    LtCheck(hipblasLtMatmul(impl_->handle, pv.operation, &alpha,
                            impl_->repeated_values.data(), pv.weight, scores,
                            pv.input, &beta, output, pv.output, output,
                            pv.output, &pv.algorithm, impl_->workspace.data(),
                            impl_->workspace.size(), stream),
            "Muse-Glimmer eager one-query PV bmm");
    return;
  }
  for (std::size_t kv_head = 0; kv_head < key_heads; ++kv_head) {
    const auto head = kv_head * group_heads;
    // Column-major Y[D,Q] = V[D,K] P[K,Q]; strideA = 0 shares one KV head
    // across its query-head group.
    auto* destination = static_cast<Bf16*>(output) + head * dimension;
    LtCheck(hipblasLtMatmul(
                impl_->handle, pv.operation, &alpha,
                static_cast<const Bf16*>(value) + kv_head * dimension,
                pv.weight, scores + head * keys, pv.input, &beta, destination,
                pv.output, destination, pv.output, &pv.algorithm,
                impl_->workspace.data(), impl_->workspace.size(), stream),
            "Muse-Glimmer eager PV bmm");
  }
}

}  // namespace muse_glimmer::native
