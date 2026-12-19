// SPDX-License-Identifier: MIT
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <algorithm>
#include <stdexcept>

#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/hip/w4a8.hpp"
#include "muse_glimmer/gguf/hip/w4a8_kernels.hpp"

namespace muse_glimmer::w4a8 {
namespace {
using native::Check;

// The shared head stays in GGUF layout. The tiled body uses WMMA for
// every multi-token projection, with unused partials omitted.
constexpr std::size_t kHeadWmmaMinRows = 8;
using I32x4 = int __attribute__((ext_vector_type(4)));
using I32x8 = int __attribute__((ext_vector_type(8)));

// The original allocation for sixteen output channels is 16*groups*144
// bytes. Store the nibbles as [group][slice][channel][16 bytes], then
// [group][channel] pairs of FP32 factors. The last 16*groups*8 bytes
// are unused. A WMMA operand now reads sixteen adjacent packets.
constexpr int kChannels = 16;
struct LayerTile {
  const uint4* packets;
  const float2* params;

  __device__ LayerTile(const Q4* weights, int groups, int column,
                       unsigned block) {
    const auto* base = weights + block * kChannels * groups;
    packets = reinterpret_cast<const uint4*>(base) + column;
    params = reinterpret_cast<const float2*>(base) + kChannels * groups * 16 +
             column;
  }

  __device__ uint4 Codes(int group, int slice) const {
    return packets[(group * 8 + slice) * kChannels];
  }
  __device__ float2 Factors(int group) const {
    return params[group * kChannels];
  }
};

// One block owns a whole tile. Every packet and both factors are in
// registers before any writes to the original allocation. Four adjacent
// lanes load four 16-byte packets from one row.
constexpr int kRepackThreads = 1024;
template<int Groups>
__global__ __launch_bounds__(kRepackThreads) void Repack(Q4* weights) {
  constexpr int blocks = Groups * kChannels;
  constexpr int packets = blocks * 8;
  constexpr int rounds = (packets + kRepackThreads - 1) / kRepackThreads;
  constexpr int metadata = (blocks + kRepackThreads - 1) / kRepackThreads;
  const int t = threadIdx.x;
  Q4* tile = weights + blockIdx.x * blocks;
  // Use native 128-bit vectors here. HIP's uint4 wrapper placed this
  // array in scratch memory for Groups=78 on gfx1151.
  I32x4 codes[rounds];
  float2 factors[metadata];
#pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < packets) {
      const int channel = (i / 4) % kChannels;
      const int p = i / (4 * kChannels) * 4 + i % 4;
      const auto& b = tile[channel * Groups + p / 8];
      codes[j] = reinterpret_cast<const I32x4*>(b.qs)[p % 8];
    }
  }
#pragma unroll
  for (int j = 0; j < metadata; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < blocks) {
      const auto& b = tile[(i % kChannels) * Groups + i / kChannels];
      factors[j] = make_float2(float(b.d) * (b.scales[0] & 63u),
                               float(b.dmin) * (b.scales[4] & 63u));
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < packets) {
      const int channel = (i / 4) % kChannels;
      const int p = i / (4 * kChannels) * 4 + i % 4;
      reinterpret_cast<I32x4*>(tile)[p * kChannels + channel] = codes[j];
    }
  }
#pragma unroll
  for (int j = 0; j < metadata; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < blocks)
      reinterpret_cast<float2*>(tile)[2 * packets + i] = factors[j];
  }
}

struct Projection {
  static constexpr bool grouped = false;
  const Q4* weights;
  float* out;
  int channels;

  __device__ Projection Select(unsigned&) const { return *this; }
};

struct Attention {
  static constexpr bool grouped = true;
  const Q4* weights[4];
  float* out[4];

  // A workgroup always belongs to a single matrix. Q and gate occupy
  // 256 blocks each, K and V 16 each. Convert to a matrix-local block.
  __device__ Projection Select(unsigned& block) const {
    const bool small = block >= 512;
    const int index = small ? (block >= 528 ? 3 : 2) : (block >= 256 ? 1 : 0);
    block &= small ? 15 : 255;
    return {weights[index], out[index], small ? 256 : 4096};
  }
};

// One wave computes four columns of a single token. The four group sums
// stay in registers, then eight lanes reduce the slices as in dot().
template<class Outputs>
__global__ __launch_bounds__(128) void LayerGemv(
    Outputs outputs, const uint4* __restrict__ codes,
    const float* __restrict__ sums, const float* __restrict__ scales,
    int group_count) {
  unsigned block = blockIdx.x;
  const auto dst = outputs.Select(block);
  const int groups = Outputs::grouped ? 6656 / 256 : group_count;
  const int lane = threadIdx.x % 32, slice = lane / 4;
  const int column = (threadIdx.x / 32) * 4 + lane % 4;
  const LayerTile tile(dst.weights, groups, column, block);
  const int packet = (slice / 2) * 4 + slice % 2;
  float acc[4] = {};
  for (int base = 0; base < groups; base += 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int g = base + j;
      if (g >= groups)
        continue;
      const auto dm = tile.Factors(g);
      const int offset = g * 16 + packet;
      const int z =
          Dot32(tile.Codes(g, slice), codes[offset], codes[offset + 2]);
      acc[j] += float(z) * dm.x - sums[g * 8 + slice] * dm.y;
    }
  }
  float sum = (acc[0] + acc[2]) + (acc[1] + acc[3]);
#pragma unroll
  for (int i = 16; i >= 4; i /= 2)
    sum += __shfl_xor(sum, i);
  if (lane < 4)
    dst.out[block * kChannels + column] = sum * scales[0];
}

// Each workgroup produces sixteen output channels for one, two or four 16-token
// tiles. Groups of eight waves cover the same eight slices of each 256-weight
// group as dot4's lanes. Keep its four interleaved FP32 sums per slice and
// the full XOR reduction order. A single integer sum over the whole group
// would change rounding between prefill and decode.
template<int Tiles, int Rows, int Waves, bool Tiled, int FfnWidth,
         class Outputs>
__global__ __launch_bounds__(32 * Waves) void Wmma(
    Outputs outputs, const I32x4* __restrict__ panel,
    const float* __restrict__ panel_sums, const float* __restrict__ scales,
    int group_count, int first_tile) {
  unsigned block = blockIdx.x;
  const auto [weights, out, channels] = outputs.Select(block);
  static_assert(Tiles != 4 || (Tiled && Waves == 32 && !Outputs::grouped &&
                               (FfnWidth == 6656 || FfnWidth == 19968)));
  const int groups = Tiles == 4         ? FfnWidth / 256
                     : Outputs::grouped ? 6656 / 256
                                        : group_count;
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int column = lane % 16, half_id = lane / 16;
  const int row = block * kChannels + column;
  const int tile = first_tile + blockIdx.y * Tiles;
  static_assert(Waves == 8 || Waves == 16 || Waves == 32);
  static_assert(Rows == 16 || Tiles == 1);
  const LayerTile layer(weights, groups, column, block);
  constexpr int pairs = (Rows + 1) / 2;
  constexpr int parts = 32 / Waves;
  const int slice = wave % 8;
  const int packet = (slice / 2) * 4 + slice % 2;
  float acc[Tiles][parts][pairs] = {};
  for (int base = wave / 8; base < groups; base += 4) {
#pragma unroll
    for (int u = 0; u < parts; ++u) {
      // With 16 waves each pair of slices handles groups (0,2) and
      // (1,3), preserving the first XOR step in registers.
      const int g = base + u * (Waves / 8);
      if (g >= groups)
        continue;
      I32x4 w;
      float d, mn;
      if constexpr (Tiled) {
        w = __builtin_bit_cast(I32x4, layer.Codes(g, slice));
        const auto dm = layer.Factors(g);
        d = dm.x;
        mn = dm.y;
      } else {
        const auto& b = weights[row * groups + g];
        w = reinterpret_cast<const I32x4*>(b.qs)[slice];
        d = float(b.d) * (b.scales[0] & 63u);
        mn = float(b.dmin) * (b.scales[4] & 63u);
      }
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
        const int group = (tile + t) * groups + g;
        const int off = (group * 16 + packet) * 16 + column;
        const float sum = panel_sums[(group * 8 + slice) * 16 + column];
        // Duplicate the operands in the two halves of a wave. Each
        // half returns the even or odd token rows of the 16x16 tile.
        I32x8 z = {};
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, panel[off], false, w & 0x0f0f0f0f, z, false);
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, panel[off + 32], false, (w >> 4) & 0x0f0f0f0f, z, false);
#pragma unroll
        for (int i = 0; i < pairs; ++i)
          acc[t][u][i] +=
              float(z[i]) * d - __shfl(sum, 2 * i + half_id, 16) * mn;
      }
    }
  }
  // At four tiles all 32 waves together would need 128 KiB of LDS.
  // Store the upper half first. Each lower wave then folds in its
  // partner at distance 16 before the remaining butterfly steps.
  constexpr int reduced = Tiles == 4 ? Waves / 2 : Waves;
  __shared__ float partial[reduced][Tiles][pairs][32];
  if constexpr (Tiles == 4) {
    if (wave >= reduced) {
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < pairs; ++i)
          partial[wave - reduced][t][i][lane] = acc[t][0][i];
      }
    }
    __syncthreads();
  }
  if (Tiles != 4 || wave < reduced) {
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
      for (int i = 0; i < pairs; ++i) {
        auto& dst = partial[wave][t][i][lane];
        if constexpr (Tiles == 4)
          dst = acc[t][0][i] + dst;
        else if constexpr (parts == 4)
          dst = (acc[t][0][i] + acc[t][2][i]) + (acc[t][1][i] + acc[t][3][i]);
        else if constexpr (parts == 2)
          dst = acc[t][0][i] + acc[t][1][i];
        else
          dst = acc[t][0][i];
      }
    }
  }
  __syncthreads();
  if (wave >= pairs)
    return;
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
    float sums[reduced];
#pragma unroll
    for (int j = 0; j < reduced; ++j)
      sums[j] = partial[j][t][wave][lane];
#pragma unroll
    for (int offset = reduced / 2; offset; offset /= 2) {
#pragma unroll
      for (int j = 0; j < offset; ++j)
        sums[j] += sums[j + offset];
    }
    const int token = (tile + t) * 16 + 2 * wave + half_id;
    if (Rows == 16 || token < Rows)
      out[token * channels + row] = sums[0] * scales[token];
  }
}

// Q4_K packs eight pairs of 6-bit factors into 12 bytes. All eight
// pairs must agree. The scale factor can differ from one in UD-Q4_K_XL.
__global__ void CheckGroups(const Q4* blocks, unsigned count, int* invalid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto& b = blocks[i];
  const unsigned s = b.scales[0] & 63u, m = b.scales[4] & 63u;
  bool bad = !isfinite(float(b.d)) || !isfinite(float(b.dmin));
#pragma unroll
  for (int j = 0; j < 4; ++j)
    bad |= b.scales[j] != (s | ((s & 48) << 2)) ||
           b.scales[j + 4] != (m | ((m & 48) << 2)) ||
           b.scales[j + 8] != ((s & 15) | ((m & 15) << 4));
  if (__any(bad) && threadIdx.x % 32 == 0)
    atomicExch(invalid, 1);
}

bool SupportedMatrix(const GgufDeviceTensor& w) {
  // The drafter's feature projection is wider than the target. It uses
  // the same scan for FP32, never the W4A8 activation workspace.
  return w.data && w.type == QuantType::kQ4_K && w.rows && w.rows % 16 == 0 &&
         w.rows <= 202048 &&
         (w.cols == 4096 || w.cols == 6656 || w.cols == 19968 ||
          w.cols == 33280) &&
         w.row_bytes == w.cols / 256 * sizeof(Q4);
}
}  // namespace

bool IsUniformCandidate(const GgufFiles& files) {
  if (files.config.train_context != gguf::kContext15)
    return false;
  try {
    RequireOfficialConfig(files.config);
  } catch (const std::invalid_argument&) {
    return false;
  }
  std::size_t matrices = 0;
  for (const auto& t : files.tensors) {
    if (IsVectorRole(t.role))
      continue;
    if (t.type != QuantType::kQ4_K)
      return false;
    ++matrices;
  }
  return matrices == 418;
}

bool HasUniformGroups(std::span<const GgufDeviceTensor> weights,
                      hipStream_t stream) {
  if (weights.empty())
    return false;
  for (const auto& w : weights)
    if (!SupportedMatrix(w) || w.layout != GgufLayout::kCanonical)
      return false;
  native::DeviceBuffer status(sizeof(int));
  auto* invalid = static_cast<int*>(status.data());
  Check(hipMemsetAsync(invalid, 0, sizeof(int), stream), "clear W4A8 status");
  for (const auto& w : weights) {
    const unsigned count = static_cast<unsigned>(w.rows * (w.cols / 256));
    CheckGroups<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const Q4*>(w.data), count, invalid);
    Check(hipGetLastError(), "check W4A8 groups");
  }
  int bad = 0;
  Check(
      hipMemcpyAsync(&bad, invalid, sizeof(int), hipMemcpyDeviceToHost, stream),
      "read W4A8 status");
  Check(hipStreamSynchronize(stream), "wait for W4A8 validation");
  return bad == 0;
}

void RepackLayer(void* data, const GgufDeviceTensor& w, hipStream_t stream) {
  if (!SupportedMatrix(w) || data != w.data ||
      w.layout != GgufLayout::kCanonical || w.rows > Workspace::kMaxWidth ||
      w.cols > Workspace::kMaxWidth)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid repack request");
  auto launch = [&]<int Groups>() {
    Repack<Groups><<<w.rows / kChannels, kRepackThreads, 0, stream>>>(
        static_cast<Q4*>(data));
  };
  switch (w.cols) {
    case 4096:
      launch.operator()<16>();
      break;
    case 6656:
      launch.operator()<26>();
      break;
    case 19968:
      launch.operator()<78>();
      break;
    default:
      throw std::invalid_argument("Muse-Glimmer W4A8: invalid repack width");
  }
  Check(hipGetLastError(), "tile W4A8 layer matrix");
}

void Workspace::Allocate(hipStream_t stream) {
  constexpr auto elements = gguf_plan::kChunkRows * kMaxWidth;
  packed_.Resize(elements);
  sums_.Resize(elements / 32 * sizeof(float));
  scales_.Resize(gguf_plan::kChunkRows * sizeof(float));
  // Padded projection launches can read unused rows. These never feed real
  // outputs.
  for (auto* b : {&packed_, &sums_, &scales_})
    Check(hipMemsetAsync(b->data(), 0, b->size(), stream),
          "clear W4A8 workspace");
}

void Workspace::Prepare(const float* in, std::size_t rows, std::size_t width,
                        hipStream_t stream, const float* norm_weight, float eps,
                        GgufLayout layout, const float* other) {
  if (!packed_.data() || !in || !rows || rows > gguf_plan::kChunkRows)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid activation buffer");
  if (other && (norm_weight || (width != 4096 && width != 19968)))
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid gated activation");
  if (norm_weight && (width != 6656 || !(eps > 0.F)))
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid RMS shape or epsilon");
  if (layout != GgufLayout::kCanonical && layout != GgufLayout::kW4A8)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid weight layout");
  const bool panel =
      layout == GgufLayout::kW4A8 ? rows > 1 : rows >= kHeadWmmaMinRows;
  auto launch =
      [&]<int K, int T = 512, bool Normalize = false, bool Gated = false>() {
        quant<K, T, Normalize, Gated>
            <<<rows, T, 0, stream>>>(in, static_cast<uint32_t*>(packed_.data()),
                                     static_cast<float*>(sums_.data()),
                                     static_cast<float*>(scales_.data()), panel,
                                     norm_weight, eps, other);
      };
  switch (width) {
    case 4096:
      if (other)
        launch.operator()<4096, 512, false, true>();
      else
        launch.operator()<4096>();
      break;
    case 6656:
      if (norm_weight)
        launch.operator()<6656, 256, true>();
      else
        launch.operator()<6656>();
      break;
    case 19968:
      if (other)
        launch.operator()<19968, 1024, false, true>();
      else
        launch.operator()<19968>();
      break;
    default:
      throw std::invalid_argument(
          "Muse-Glimmer W4A8: invalid activation width");
  }
  Check(hipGetLastError(), "pack W4A8 activations");
  rows_ = rows;
  width_ = width;
  layout_ = layout;
}

template<class Outputs>
void Workspace::ProjectTiles(Outputs outputs, int channels,
                             hipStream_t stream) const {
  const int groups = static_cast<int>(width_ / 256);
  if (rows_ == 1) {
    LayerGemv<<<channels / kChannels, 128, 0, stream>>>(
        outputs, static_cast<const uint4*>(packed_.data()),
        static_cast<const float*>(sums_.data()),
        static_cast<const float*>(scales_.data()), groups);
    Check(hipGetLastError(), "W4A8 tiled GEMV");
    return;
  }
  const int tiles = static_cast<int>(gguf_plan::PaddedRows(rows_) / 16);
  auto launch =
      [&]<bool Tiled, int Tiles, int Rows, int Waves, int FfnWidth = 0>(
          int count, int first) {
        Wmma<Tiles, Rows, Waves, Tiled, FfnWidth>
            <<<dim3(channels / kChannels, count), 32 * Waves, 0, stream>>>(
                outputs, static_cast<const I32x4*>(packed_.data()),
                static_cast<const float*>(sums_.data()),
                static_cast<const float*>(scales_.data()), groups, first);
        Check(hipGetLastError(), "W4A8 WMMA projection");
      };
  if constexpr (!Outputs::grouped) {
    if (layout_ == GgufLayout::kW4A8 && tiles == 4) {
      if (width_ == 6656 && channels == 19968)
        return launch.template operator()<true, 4, 16, 32, 6656>(1, 0);
      if (width_ == 19968 && channels == 6656)
        return launch.template operator()<true, 4, 16, 32, 19968>(1, 0);
    }
  }
  auto dispatch = [&]<bool Tiled>() {
    constexpr int short_waves = Outputs::grouped ? 16 : 32;
    if constexpr (Tiled) {
      if (rows_ <= 4)
        return launch.template operator()<true, 1, 4, short_waves>(1, 0);
      if (rows_ == 5)
        return launch.template operator()<true, 1, 5, short_waves>(1, 0);
    }
    if (rows_ <= 8)
      launch.template operator()<Tiled, 1, 8, short_waves>(1, 0);
    else if (rows_ == 9)
      launch.template operator()<Tiled, 1, 9, Tiled ? 16 : 32>(1, 0);
    else {
      constexpr int waves = Tiled ? 16 : 8;
      // Grouped attention and the 78-group FFN down projection benefit
      // from more concurrent groups on paired tiles.
      if (tiles >= 2) {
        if (Outputs::grouped || (Tiled && width_ == kMaxWidth))
          launch.template operator()<true, 2, 16, 32>(tiles / 2, 0);
        else
          launch.template operator()<Tiled, 2, 16, waves>(tiles / 2, 0);
      }
      if (tiles % 2)
        launch.template operator()<Tiled, 1, 16, waves>(1, tiles - 1);
    }
  };
  if constexpr (Outputs::grouped)
    dispatch.template operator()<true>();
  else if (layout_ == GgufLayout::kW4A8)
    dispatch.template operator()<true>();
  else
    dispatch.template operator()<false>();
}

void Workspace::ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                                 const std::array<float*, 4>& outputs,
                                 hipStream_t stream) const {
  if (layout_ != GgufLayout::kW4A8 || width_ != 6656 || !rows_)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid attention input");
  Attention dst;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const auto& w = weights[i];
    if (!SupportedMatrix(w) || w.layout != layout_ || w.cols != width_ ||
        w.rows != (i < 2 ? 4096u : 256u) || !outputs[i])
      throw std::invalid_argument(
          "Muse-Glimmer W4A8: invalid attention matrix");
    dst.weights[i] = static_cast<const Q4*>(w.data);
    dst.out[i] = outputs[i];
  }
  ProjectTiles(dst, 2 * (4096 + 256), stream);
}

void Workspace::Project(const GgufDeviceTensor& w, float* out,
                        hipStream_t stream) const {
  if (!SupportedMatrix(w) || w.cols > kMaxWidth || w.layout != layout_)
    throw std::invalid_argument("Muse-Glimmer W4A8: unsupported target matrix");
  if (!out || width_ != w.cols)
    throw std::invalid_argument("Muse-Glimmer W4A8: activation shape mismatch");
  if (layout_ == GgufLayout::kW4A8 || rows_ >= kHeadWmmaMinRows) {
    const int channels = static_cast<int>(w.rows);
    return ProjectTiles(
        Projection{static_cast<const Q4*>(w.data), out, channels}, channels,
        stream);
  }
  auto launch = [&]<int B, int R>() {
    dot<B, R><<<w.rows / (4 * R), 128, 0, stream>>>(
        static_cast<const Q4*>(w.data),
        static_cast<const uint32_t*>(packed_.data()),
        static_cast<const float*>(sums_.data()),
        static_cast<const float*>(scales_.data()), out,
        static_cast<int>(w.rows), static_cast<int>(w.cols));
  };
  switch (gguf_plan::LaunchWidth(rows_, true, true, w.type)) {
    case 1:
      launch.operator()<1, 1>();
      break;
    case 4:
      launch.operator()<4, 1>();
      break;
    case 5:
      launch.operator()<5, 1>();
      break;
    case 8:
      launch.operator()<8, 2>();
      break;
    default:
      throw std::logic_error("Muse-Glimmer W4A8: invalid launch width");
  }
  Check(hipGetLastError(), "W4A8 projection");
}
}  // namespace muse_glimmer::w4a8
