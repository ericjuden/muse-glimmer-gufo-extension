// SPDX-License-Identifier: MIT
// Device implementation of muse_glimmer::lens::DeviceJApplier (gfx1151).
//
// y = J_l h for rows h: J (row-major d x d, binary16) is widened exactly into
// an FP32 scratch, and Y(count x d, row-major) = H(count x d) * J^T is one
// hipblasSgemm. In hipBLAS's column-major terms: C(d x count) = op(A) * B with
// A = the scratch buffer read as column-major (that is J^T) and op = T (so
// op(A) = J), B = H read as column-major (that is H^T), C = Y^T. Binary16
// values are exact in FP32, so the only rounding is the GEMM's FP32
// accumulation.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/lens/lens_device.hpp"

namespace muse_glimmer::lens {
namespace {

[[noreturn]] void Fail(const std::string& what) {
  throw std::runtime_error("lens device: " + what);
}

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    Fail(std::string(what) + ": " + hipGetErrorString(e));
}
void CheckBlas(hipblasStatus_t s, const char* what) {
  if (s != HIPBLAS_STATUS_SUCCESS)
    Fail(std::string(what) + ": hipBLAS status " +
         std::to_string(static_cast<int>(s)));
}

__global__ void WidenHalf(const unsigned short* __restrict__ in,
                          float* __restrict__ out, std::size_t n) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += stride) {
    const _Float16 v = __builtin_bit_cast(_Float16, in[i]);
    out[i] = static_cast<float>(v);
  }
}

constexpr std::size_t kStage = std::size_t{16} << 20;
constexpr std::size_t kRowChunk = 1024;  // rows per GEMM

class Impl final : public DeviceJApplier {
public:
  Impl(const LensFile& lens) : lens_(lens), d_(lens.d_model()) {}

  ~Impl() override {
    if (blas_)
      hipblasDestroy(blas_);
    if (stream_)
      (void)hipStreamSynchronize(stream_);
    if (j_)
      (void)hipFree(j_);
    if (scratch_)
      (void)hipFree(scratch_);
    if (in_)
      (void)hipFree(in_);
    if (out_)
      (void)hipFree(out_);
    if (stage_)
      (void)hipHostFree(stage_);
    if (stream_)
      (void)hipStreamDestroy(stream_);
  }

  void Init(bool eager) {
    const auto& ms = lens_.matrices();
    layer_bytes_ = d_ * d_ * sizeof(std::uint16_t);
    Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
          "create stream");
    CheckBlas(hipblasCreate(&blas_), "create hipBLAS handle");
    CheckBlas(hipblasSetStream(blas_, stream_), "set hipBLAS stream");
    Check(hipMalloc(&j_, layer_bytes_ * ms.size()), "allocate J (binary16)");
    Check(hipMalloc(&scratch_, d_ * d_ * sizeof(float)),
          "allocate the FP32 scratch");
    Check(hipMalloc(&in_, kRowChunk * d_ * sizeof(float)),
          "allocate input rows");
    Check(hipMalloc(&out_, kRowChunk * d_ * sizeof(float)),
          "allocate output rows");
    Check(hipHostMalloc(&stage_, kStage), "allocate pinned staging");
    for (std::size_t i = 0; i < ms.size(); ++i)
      slot_[ms[i].layer] = i;
    resident_.assign(ms.size(), false);
    if (eager)
      for (const auto& m : ms)
        Ensure(m.layer);
  }

  std::size_t DeviceBytes() const override {
    return layer_bytes_ * lens_.matrices().size() + d_ * d_ * sizeof(float) +
           2 * kRowChunk * d_ * sizeof(float);
  }
  std::size_t ResidentLayers() const override {
    return static_cast<std::size_t>(
        std::count(resident_.begin(), resident_.end(), true));
  }
  double UploadSeconds() const override { return upload_seconds_; }

  void Apply(std::uint32_t layer, std::span<const float> rows,
             std::size_t count, std::vector<float>* out) override {
    if (rows.size() != count * d_)
      Fail("rows have the wrong size");
    const auto it = slot_.find(layer);
    if (it == slot_.end())
      Fail("layer " + std::to_string(layer) + " has no matrix");
    Ensure(layer);
    char* src = static_cast<char*>(j_) + it->second * layer_bytes_;
    const std::size_t n = d_ * d_;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::size_t>((n + 255) / 256, 65535));
    WidenHalf<<<blocks, 256, 0, stream_>>>(
        reinterpret_cast<const unsigned short*>(src), scratch_, n);
    Check(hipGetLastError(), "launch the binary16 widening");
    out->resize(count * d_);
    const float one = 1.0F, zero = 0.0F;
    for (std::size_t first = 0; first < count; first += kRowChunk) {
      const std::size_t m = std::min(kRowChunk, count - first);
      Check(
          hipMemcpyAsync(in_, rows.data() + first * d_, m * d_ * sizeof(float),
                         hipMemcpyHostToDevice, stream_),
          "upload rows");
      CheckBlas(
          hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(d_),
                       static_cast<int>(m), static_cast<int>(d_), &one,
                       scratch_, static_cast<int>(d_), in_,
                       static_cast<int>(d_), &zero, out_, static_cast<int>(d_)),
          "FP32 GEMM");
      Check(
          hipMemcpyAsync(out->data() + first * d_, out_, m * d_ * sizeof(float),
                         hipMemcpyDeviceToHost, stream_),
          "download rows");
      Check(hipStreamSynchronize(stream_), "wait for the lens GEMM");
    }
  }

private:
  void Ensure(std::uint32_t layer) {
    const std::size_t i = slot_.at(layer);
    if (resident_[i])
      return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto bytes = lens_.J(layer);
    const char* from = reinterpret_cast<const char*>(bytes.data());
    char* to = static_cast<char*>(j_) + i * layer_bytes_;
    for (std::size_t off = 0; off < layer_bytes_; off += kStage) {
      const std::size_t n = std::min(kStage, layer_bytes_ - off);
      std::memcpy(stage_, from + off, n);
      Check(hipMemcpy(to + off, stage_, n, hipMemcpyHostToDevice), "upload J");
    }
    resident_[i] = true;
    upload_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
  }

  LensFile lens_;
  std::size_t d_;
  std::size_t layer_bytes_ = 0;
  hipStream_t stream_ = nullptr;
  hipblasHandle_t blas_ = nullptr;
  void* j_ = nullptr;
  float* scratch_ = nullptr;
  float* in_ = nullptr;
  float* out_ = nullptr;
  void* stage_ = nullptr;
  std::map<std::uint32_t, std::size_t> slot_;
  std::vector<bool> resident_;
  double upload_seconds_ = 0.0;
};

}  // namespace

std::unique_ptr<DeviceJApplier> DeviceJApplier::Create(const LensFile& lens,
                                                       bool eager,
                                                       std::string* error) {
  try {
    auto impl = std::make_unique<Impl>(lens);
    impl->Init(eager);
    return impl;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
  } catch (...) {
    if (error)
      *error = "lens device: unknown failure";
  }
  return nullptr;
}

}  // namespace muse_glimmer::lens
