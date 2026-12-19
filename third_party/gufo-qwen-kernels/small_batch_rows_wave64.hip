// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/kernels/small_batch_wave64.hip (the Launch<Type, Batch>
//   lambda: one block of Waves * 32 threads per Waves * Rows output rows,
//   SmallBatchKQuantExactFp32GEMMKernel with HardwareWaveSize 64).
// Changes for the Muse-Glimmer extension: the verified uniform Q4_K
// schedules below, and generic widths 4 and 8, plus 5 and 9 for
// Q4_K; shapes come from the table in small_batch_rows_wave64.hpp (see its
// header for where each comes from); no token groups, no masked (ragged)
// variant, local compact SwiGLU with correctly rounded division;
// Q8_0 instantiated with the same kernel; namespace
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

// Separate choices for the verified 1.5 matrices. The single-tile
// schedules use complete 512-column tiles. Four rows share two tiles
// per stage, so the existing tail mask remains necessary there.
void LaunchUniformRowsWave64(const void* w, const float* x, float* y,
                             std::size_t m, std::size_t k, hipStream_t stream,
                             std::size_t width, bool compact) {
  assert(k % 512 == 0 &&
         (width == 8 || width == 9 || (compact && (width == 4 || width == 5))));
  auto launch = [&]<unsigned Batch, bool Compact>() {
    constexpr unsigned waves = Batch == 9 && Compact ? 16 : 8;
    constexpr unsigned tiles = Batch == 4 ? 2 : 1;
    constexpr unsigned step = Batch == 4 ? 1 : Batch;
    constexpr unsigned rows = waves * 4;
    SmallBatchKQuantExactFp32GEMMKernel<waves, Batch, 4, GgmlType::kQ4_K, tiles,
                                        4, 1, true, step, 64, 32, Batch != 4,
                                        false, false, true, tiles == 1, Compact>
        <<<(m + rows - 1) / rows, waves * 32, 0, stream>>>(w, x, y, m, k);
  };
  if (width == 4)
    launch.operator()<4, true>();
  else if (width == 5)
    launch.operator()<5, true>();
  else if (width == 8) {
    if (compact)
      launch.operator()<8, true>();
    else
      launch.operator()<8, false>();
  } else if (compact)
    launch.operator()<9, true>();
  else
    launch.operator()<9, false>();
}

// Use the measured compact shapes for the four attention inputs.
void LaunchAttentionQ4Rows(AttentionQ4 a, const float* x, unsigned width,
                           hipStream_t stream) {
  auto launch = [&]<unsigned Batch>() {
    constexpr unsigned waves = Batch == 4 ? 16 : 8;
    constexpr unsigned tiles = Batch == 4 ? 2 : 1;
    constexpr unsigned step = Batch == 4 ? 1 : Batch;
    constexpr unsigned rows = waves * 4;
    constexpr unsigned blocks = 2 * ((AttentionQ4::kQuery + rows - 1) / rows +
                                     (AttentionQ4::kKey + rows - 1) / rows);
    SmallBatchKQuantExactFp32GEMMKernel<
        waves, Batch, 4, GgmlType::kQ4_K, tiles, 4, 1, true, step, 64, 32,
        Batch != 4, false, false, true, tiles == 1, true, true>
        <<<blocks, waves * 32, 0, stream>>>(nullptr, x, nullptr, 0,
                                            AttentionQ4::kInput, a);
  };
  switch (width) {
    case 4:
      return launch.operator()<4>();
    case 5:
      return launch.operator()<5>();
    case 8:
      return launch.operator()<8>();
    case 9:
      return launch.operator()<9>();
    default:
      assert(false && "unexpected grouped attention width");
  }
}

void LaunchSwiGLURows(const void* gate, const void* up, const float* x,
                      float* y, unsigned width, hipStream_t stream) {
  switch (width) {
    case 4:
      return CompactSwiGLU<4>(gate, up, x, y, stream);
    case 5:
      return CompactSwiGLU<5>(gate, up, x, y, stream);
    case 8:
      return CompactSwiGLU<8>(gate, up, x, y, stream);
    case 9:
      return CompactSwiGLU<9>(gate, up, x, y, stream);
    default:
      assert(false && "unexpected compact SwiGLU width");
  }
}

}  // namespace muse_glimmer::gufo_kernels
