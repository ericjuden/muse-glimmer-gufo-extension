// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/kernels/small_batch_wave64.hip (the Launch<Type, Batch>
//   lambda: one block of Waves * 32 threads per Waves * Rows output rows,
//   SmallBatchKQuantExactFp32GEMMKernel with HardwareWaveSize 64).
// Changes for the Muse-Glimmer extension: widths 4 and 8, plus 5 and 9 for
// Q4_K; shapes come from the table in small_batch_rows_wave64.hpp (see its
// header for where each comes from); no token groups, no masked (ragged)
// variant, no SwiGLU; Q8_0 instantiated with the same kernel; namespace
// muse_glimmer::gufo_kernels; the ENGINE_ENABLE_HIP guard removed. Compiled
// with the donor's option for this file: -mwavefrontsize64
// (extension.cmake, block "M4 (verify)"). Not the iterative-ILP scheduler of
// the sixteen-row file: the donor keeps it there only ("other widths
// regress").
#include <cassert>

#include "small_batch_gemm.hpp"
#include "small_batch_rows_wave64.hpp"

namespace muse_glimmer::gufo_kernels {
namespace {

template<GgmlType Type, std::size_t Batch, RowsShapeId Id>
void Launch(const void* w, const float* x, float* y, std::size_t m,
            std::size_t k, hipStream_t stream) {
  constexpr RowsShape s = Shape(Id);
  static_assert(Batch % s.tokens_per_step == 0);
  static_assert(kKQuantDistributedOutput<Batch, Type, 64> ==
                RowsDistributedOutput(Type, Batch));
  constexpr std::size_t kRowsPerBlock = s.RowsPerBlock();
  SmallBatchKQuantExactFp32GEMMKernel<s.waves, Batch, s.rows_per_wave, Type,
                                      s.tiles, s.min_waves, 1, true,
                                      s.tokens_per_step, 64, s.lanes>
      <<<static_cast<unsigned>((m + kRowsPerBlock - 1) / kRowsPerBlock),
         s.waves * 32, 0, stream>>>(w, x, y, m, k);
}

// Each type instantiates only its own shapes.
template<GgmlType Type, std::size_t Batch>
void LaunchShape(RowsShapeId id, const void* w, const float* x, float* y,
                 std::size_t m, std::size_t k, hipStream_t stream) {
  using enum RowsShapeId;
  if constexpr (Type == GgmlType::kQ4_K) {
    if constexpr (Batch == 4) {
      if (id == kQ4Width4Down)
        Launch<Type, Batch, kQ4Width4Down>(w, x, y, m, k, stream);
      else
        Launch<Type, Batch, kQ4Width4>(w, x, y, m, k, stream);
    } else if constexpr (Batch == 5) {
      if (id == kQ4Width5Down)
        Launch<Type, Batch, kQ4Width5Down>(w, x, y, m, k, stream);
      else
        Launch<Type, Batch, kQ4Width5>(w, x, y, m, k, stream);
    } else if constexpr (Batch == 9) {
      Launch<Type, Batch, kQ4Width9>(w, x, y, m, k, stream);
    } else {
      Launch<Type, Batch, kQ4Width8>(w, x, y, m, k, stream);
    }
  } else if constexpr (Type == GgmlType::kQ5_K) {
    if constexpr (Batch == 4) {
      Launch<Type, Batch, kQ5Width4>(w, x, y, m, k, stream);
    } else if (id == kQ5Width8Down) {
      Launch<Type, Batch, kQ5Width8Down>(w, x, y, m, k, stream);
    } else {
      Launch<Type, Batch, kQ5Width8>(w, x, y, m, k, stream);
    }
  } else if constexpr (Type == GgmlType::kQ6_K) {
    if constexpr (Batch == 4) {
      Launch<Type, Batch, kQ6Width4>(w, x, y, m, k, stream);
    } else if (id == kQ6Width8Head) {
      Launch<Type, Batch, kQ6Width8Head>(w, x, y, m, k, stream);
    } else {
      Launch<Type, Batch, kQ6Width8>(w, x, y, m, k, stream);
    }
  } else {
    static_assert(Type == GgmlType::kQ8_0);
    if constexpr (Batch == 4)
      Launch<Type, Batch, kQ8Width4>(w, x, y, m, k, stream);
    else
      Launch<Type, Batch, kQ8Width8>(w, x, y, m, k, stream);
  }
}

template<GgmlType Type>
void LaunchWidth(const void* w, const float* x, float* y, std::size_t m,
                 std::size_t k, hipStream_t stream, std::size_t width) {
  const auto id = SelectRowsShape(Type, width, m, k);
  if constexpr (Type == GgmlType::kQ4_K) {
    if (width == 5)
      return LaunchShape<Type, 5>(id, w, x, y, m, k, stream);
    if (width == 9)
      return LaunchShape<Type, 9>(id, w, x, y, m, k, stream);
  }
  if (width == 4)
    LaunchShape<Type, 4>(id, w, x, y, m, k, stream);
  else
    LaunchShape<Type, 8>(id, w, x, y, m, k, stream);
}

}  // namespace

void LaunchKQuantRowsWave64(GgmlType type, const void* w, const float* x,
                            float* y, std::size_t m, std::size_t k,
                            hipStream_t stream, std::size_t width) {
  assert(width == 4 || width == 8 ||
         (type == GgmlType::kQ4_K && (width == 5 || width == 9)));
  switch (type) {
    case GgmlType::kQ4_K:
      LaunchWidth<GgmlType::kQ4_K>(w, x, y, m, k, stream, width);
      break;
    case GgmlType::kQ5_K:
      LaunchWidth<GgmlType::kQ5_K>(w, x, y, m, k, stream, width);
      break;
    case GgmlType::kQ6_K:
      LaunchWidth<GgmlType::kQ6_K>(w, x, y, m, k, stream, width);
      break;
    case GgmlType::kQ8_0:
      LaunchWidth<GgmlType::kQ8_0>(w, x, y, m, k, stream, width);
      break;
    default:
      assert(false && "LaunchKQuantRowsWave64: unsupported type");
      break;
  }
}

}  // namespace muse_glimmer::gufo_kernels
