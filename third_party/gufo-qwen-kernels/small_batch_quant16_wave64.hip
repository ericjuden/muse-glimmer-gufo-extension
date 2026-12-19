// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/kernels/small_batch_quant16_wave64.hip.
// Changes for the Muse-Glimmer extension: verified Q4_K also accepts the
// compact layout, with explicit 32-bit vector indices and a separate
// occupancy hint. Generic launches retain the canonical layout.
// Q6_K and Q8_0 instantiated besides
// Q4_K and Q5_K (same template, same arguments); one generic output schedule
// for every shape (DistributedOutput false, the donor's choice for every shape
// but the Qwen27B FFN and Q5_K ssm_out shapes, which Muse-Glimmer does not
// have); one or four groups per launch (two and three are not instantiated:
// the engine launches single groups, or four for a full 64-row chunk); the
// ragged single-group variant removed. Local SwiGLU uses two compact
// matrices and correctly rounded division. Namespace
// muse_glimmer::gufo_kernels; the ENGINE_ENABLE_HIP guard
// removed. Compiled with the donor's options for this file:
// -mwavefrontsize64 -gline-tables-only -Xarch_device
// -mllvm=-amdgpu-sched-strategy=iterative-ilp (extension.cmake, Q2 block).
#include <cassert>

#include "small_batch_gemm.hpp"
#include "small_batch_quant16_wave64.hpp"

namespace muse_glimmer::gufo_kernels {
namespace {

template<core::GgmlType Type, std::size_t Groups>
void Launch(const void* w, const float* x, float* y, std::size_t m,
            std::size_t k, hipStream_t stream) {
  SmallBatchKQuantExactFp32GEMMKernel<8, 16, 6, Type, 1, 4, Groups, true, 1,
                                      64, 32, false, false>
      <<<((m + 47) / 48) * Groups, 256, 0, stream>>>(w, x, y, m, k);
}

template<core::GgmlType Type>
void LaunchGroups(const void* w, const float* x, float* y, std::size_t m,
                  std::size_t k, hipStream_t stream, std::size_t groups) {
  switch (groups) {
    case 1:
      Launch<Type, 1>(w, x, y, m, k, stream);
      break;
    case 4:
      Launch<Type, 4>(w, x, y, m, k, stream);
      break;
  }
}

}  // namespace

void LaunchKQuantSixteenWave64(core::GgmlType type, const void* w,
                               const float* x, float* y, std::size_t m,
                               std::size_t k, hipStream_t stream,
                               std::size_t groups) {
  assert(groups == 1 || groups == 4);
  switch (type) {
    case core::GgmlType::kQ4_K:
      LaunchGroups<core::GgmlType::kQ4_K>(w, x, y, m, k, stream, groups);
      break;
    case core::GgmlType::kQ5_K:
      LaunchGroups<core::GgmlType::kQ5_K>(w, x, y, m, k, stream, groups);
      break;
    case core::GgmlType::kQ6_K:
      LaunchGroups<core::GgmlType::kQ6_K>(w, x, y, m, k, stream, groups);
      break;
    case core::GgmlType::kQ8_0:
      LaunchGroups<core::GgmlType::kQ8_0>(w, x, y, m, k, stream, groups);
      break;
    default:
      assert(false && "LaunchKQuantSixteenWave64: unsupported type");
      break;
  }
}

// A verified 1.5 target or drafter can decode one scale/minimum pair per
// block. The paired FMA schedule requires complete 32-lane x 16-value tiles.
void LaunchUniformQ4Wave64(const void* w, const float* x, float* y,
                           std::size_t m, std::size_t k, hipStream_t stream,
                           std::size_t groups, bool compact) {
  assert(groups == 1 || groups == 4);
  if (k % 512 != 0) {
    assert(!compact);
    LaunchKQuantSixteenWave64(core::GgmlType::kQ4_K, w, x, y, m, k, stream,
                              groups);
    return;
  }
  auto launch = [&]<std::size_t Groups, bool Compact>() {
    SmallBatchKQuantExactFp32GEMMKernel<
        8, 16, 6, core::GgmlType::kQ4_K, 1, Compact ? 6 : 4, Groups, true, 1,
        64, 32, true, false, false, true, true, Compact>
        <<<((m + 47) / 48) * Groups, 256, 0, stream>>>(w, x, y, m, k);
  };
  if (groups == 4) {
    if (compact)
      launch.operator()<4, true>();
    else
      launch.operator()<4, false>();
  } else if (compact)
    launch.operator()<1, true>();
  else
    launch.operator()<1, false>();
}

// Same compact arithmetic with workgroups from all four projections.
void LaunchAttentionQ4Full(AttentionQ4 a, const float* x, bool four_groups,
                           hipStream_t stream) {
  constexpr unsigned blocks =
      2 * ((AttentionQ4::kQuery + 47) / 48 + (AttentionQ4::kKey + 47) / 48);
  auto launch = [&]<unsigned Groups>() {
    SmallBatchKQuantExactFp32GEMMKernel<8, 16, 6, GgmlType::kQ4_K, 1, 6, Groups,
                                        true, 1, 64, 32, true, false, false,
                                        true, true, true, true>
        <<<blocks * Groups, 256, 0, stream>>>(nullptr, x, nullptr, 0,
                                              AttentionQ4::kInput, a);
  };
  if (four_groups)
    launch.operator()<4>();
  else
    launch.operator()<1>();
}

void LaunchSwiGLUFull(const void* gate, const void* up, const float* x,
                      float* y, bool four_groups, hipStream_t stream) {
  if (four_groups)
    CompactSwiGLU<16, 4>(gate, up, x, y, stream);
  else
    CompactSwiGLU<16>(gate, up, x, y, stream);
}

}  // namespace muse_glimmer::gufo_kernels
