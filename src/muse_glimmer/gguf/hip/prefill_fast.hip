// Own work (MIT); see prefill_fast.hpp. The block decode is the vendored
// Gufo one (third_party/gufo-qwen-kernels quant_blocks.hpp, MIT, Gufo v0.41.0
// 06aea4c) through prefill_fast_decode.hpp; the product is native::Blas.
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "muse_glimmer/gguf/hip/prefill_fast.hpp"
#include "muse_glimmer/gguf/hip/prefill_fast_decode.hpp"
#include "muse_glimmer/hip/launch_geometry.hpp"

namespace muse_glimmer::prefill_fast {
namespace {

constexpr unsigned kThreads = 256;
// hipBLASLt plans kept across appends (5 shapes x the row counts seen).
constexpr std::size_t kKeepPlans = 96;
// Rows of a fast product are padded to this multiple (fewer plans).
constexpr std::size_t kRowQuantum = gguf_plan::kChunkRows;

void CheckLaunch(const char* what) {
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Muse-Glimmer fast prefill ") + what +
                             ": " + hipGetErrorString(status));
}

dim3 Grid(std::size_t count) {
  const auto grid = native::PointwiseLaunchGrid(count, kThreads);
  return dim3(grid.x, grid.y);
}

__device__ std::size_t Index() {
  return (static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x) *
             blockDim.x +
         threadIdx.x;
}

// One thread per 16-value sub-block: sixteen BF16 values, two 16-byte
// stores (rows are whole sub-blocks, so every store is 32-byte aligned).
__global__ void DequantToBf16Kernel(QuantType type, const char* matrix,
                                    std::size_t row_bytes,
                                    std::size_t subs_per_row, std::size_t count,
                                    uint4* out) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / subs_per_row;
  const auto sub = i % subs_per_row;
  numerics::Bf16 values[16];
  DecodeSixteenBf16(type, matrix + row * row_bytes, sub, values);
  uint4 words[2];
  for (int w = 0; w < 2; ++w) {
    const auto* v = values + w * 8;
    words[w].x =
        static_cast<unsigned>(v[0]) | (static_cast<unsigned>(v[1]) << 16);
    words[w].y =
        static_cast<unsigned>(v[2]) | (static_cast<unsigned>(v[3]) << 16);
    words[w].z =
        static_cast<unsigned>(v[4]) | (static_cast<unsigned>(v[5]) << 16);
    words[w].w =
        static_cast<unsigned>(v[6]) | (static_cast<unsigned>(v[7]) << 16);
  }
  out[2 * i] = words[0];
  out[2 * i + 1] = words[1];
}

__global__ void ActivationsToBf16Kernel(const float* in, numerics::Bf16* out,
                                        std::size_t count) {
  const auto i = Index();
  if (i < count)
    out[i] = ActivationBf16(in[i]);
}

std::size_t PaddedRows(std::size_t rows, std::size_t capacity) {
  return std::min((rows + kRowQuantum - 1) / kRowQuantum * kRowQuantum,
                  capacity);
}

}  // namespace

void DequantToBf16(QuantType type, const void* matrix, std::size_t m,
                   std::size_t k, std::size_t row_bytes, void* out,
                   hipStream_t stream) {
  if (!m || !k)
    throw std::invalid_argument("Muse-Glimmer fast prefill: empty matrix");
  if (k % 16 || row_bytes != RowBytes(type, k))
    throw std::invalid_argument(
        "Muse-Glimmer fast prefill: rows must be whole sub-blocks of 16");
  const auto count = m * (k / 16);
  DequantToBf16Kernel<<<Grid(count), kThreads, 0, stream>>>(
      type, static_cast<const char*>(matrix), row_bytes, k / 16, count,
      static_cast<uint4*>(out));
  CheckLaunch("dequantization");
}

void ActivationsToBf16(const float* in, void* out, std::size_t count,
                       hipStream_t stream) {
  if (!count)
    return;
  ActivationsToBf16Kernel<<<Grid(count), kThreads, 0, stream>>>(
      in, static_cast<numerics::Bf16*>(out), count);
  CheckLaunch("activation rounding");
}

FastPrefill::FastPrefill(const GgufTextConfig& t,
                         const gguf_plan::FastPrefillPlan& plan,
                         bool float_output, const Log& log)
    : plan_(plan), log_(log) {
  if (blas_.ScratchBytes() != plan_.blas_workspace)
    throw std::logic_error(
        "Muse-Glimmer fast prefill: hipBLASLt workspace is " +
        std::to_string(blas_.ScratchBytes()) + " bytes, the claim counts " +
        std::to_string(plan_.blas_workspace));
  weights_.Resize(plan_.weight_scratch);
  input_.Resize(plan_.input_bf16);
  // Every projection shape (out, in) at the full chunk.
  const std::size_t h = t.hidden, q = t.q_width(), kv = t.kv_width(), m = t.mlp;
  const std::pair<std::size_t, std::size_t> shapes[] = {
      {q, h}, {kv, h}, {h, q}, {m, h}, {h, m}};
  bool all = float_output;
  for (const auto& [out, in] : shapes)
    all = all && blas_.FloatOutputAvailable(plan_.chunk_rows, out, in);
  mode_ = all ? OutputMode::kFloat : OutputMode::kBf16Widened;
  if (mode_ == OutputMode::kBf16Widened)
    output_.Resize(plan_.output_bf16);
  if (log_)
    log_(std::string("Muse-Glimmer GGUF fast prefill: hipBLASLt ") +
         (mode_ == OutputMode::kFloat
              ? "BF16 x BF16 -> FP32 output (probed on every projection "
                "shape at the full chunk)"
          : float_output ? "has no BF16-in FP32-out product for every "
                           "projection shape here: BF16 output, widened "
                           "to FP32"
                         : "BF16 output, widened to FP32 (FP32 output "
                           "turned off)") +
         "; " + std::to_string(AllocatedBytes()) + " bytes allocated");
}

std::uint64_t FastPrefill::AllocatedBytes() const {
  return weights_.size() + input_.size() + output_.size() +
         blas_.ScratchBytes();
}

void FastPrefill::BeginAppend(hipStream_t stream) {
  if (blas_.AttentionPlanCount() <= kKeepPlans)
    return;
  native::Check(hipStreamSynchronize(stream),
                "wait before dropping Muse-Glimmer hipBLASLt plans");
  blas_.TrimPlans(kKeepPlans);
}

bool FastPrefill::UseFloat(std::size_t rows, std::size_t m, std::size_t k) {
  if (mode_ != OutputMode::kFloat)
    return false;
  const auto key = std::make_tuple(rows, m, k);
  if (no_float_.count(key))
    return false;
  if (blas_.FloatOutputAvailable(rows, m, k))
    return true;
  // A row count the probe did not see has no FP32-output algorithm: this
  // shape takes the BF16 output (inside the claim, which counts the buffer).
  no_float_.insert(key);
  output_.Resize(plan_.output_bf16);
  if (log_)
    log_("Muse-Glimmer GGUF fast prefill: no FP32-output product for " +
         std::to_string(rows) + " x " + std::to_string(m) + " x " +
         std::to_string(k) + "; BF16 output widened for this shape");
  return false;
}

void FastPrefill::Project(const GgufDeviceTensor& w, const float* in,
                          float* out, std::size_t rows, hipStream_t stream,
                          GgufProfiler& profiler) {
  const auto m = w.rows, k = w.cols;
  const auto padded = PaddedRows(rows, plan_.chunk_rows);
  if (!rows || rows > plan_.chunk_rows || m * k * 2 > weights_.size() ||
      padded * k * 2 > input_.size() || padded * m * 2 > plan_.output_bf16)
    throw std::logic_error(
        "Muse-Glimmer fast prefill: product larger than the claimed scratch");
  {
    auto scope = profiler.Time(GgufStage::kDequant);
    DequantToBf16(w.type, w.data, m, k, w.row_bytes, weights_.data(), stream);
  }
  {
    auto scope = profiler.Time(GgufStage::kConvert);
    ActivationsToBf16(in, input_.data(), padded * k, stream);
  }
  if (UseFloat(padded, m, k)) {
    blas_.LinearFloatOutput(input_.data(), weights_.data(), out, padded, m, k,
                            stream);
    return;
  }
  blas_.Linear(input_.data(), weights_.data(), output_.data(), padded, m, k,
               stream);
  auto scope = profiler.Time(GgufStage::kConvert);
  native::Bf16ToFloat(output_.data(), out, padded * m, stream);
}

}  // namespace muse_glimmer::prefill_fast
