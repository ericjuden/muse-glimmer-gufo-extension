// Muse-Glimmer vision plan. Own work (MIT).
#include "plan.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace muse_glimmer::vision {
namespace {

// One axis of the bilinear position-table resample, FP32 throughout in the
// reference's operation order: src = (i + 0.5) * side / size - 0.5.
struct AxisTaps {
  std::array<std::uint32_t, 2> index{};
  std::array<float, 2> weight{};
};

AxisTaps Axis(std::size_t i, std::size_t size, std::size_t side) {
  const float src = (static_cast<float>(i) + 0.5F) * static_cast<float>(side) /
                        static_cast<float>(size) -
                    0.5F;
  const float floor = std::floor(src);
  const auto base = static_cast<long long>(floor);
  AxisTaps taps;
  for (int k = 0; k < 2; ++k) {
    const long long raw = base + k;
    const float distance = std::fabs(src - floor - static_cast<float>(k));
    float weight = 1.0F - distance;
    if (weight < 0.0F)
      weight = 0.0F;
    const bool inside = raw >= 0 && raw <= static_cast<long long>(side) - 1;
    if (!inside)
      weight = 0.0F;
    const long long clamped =
        raw < 0 ? 0 : (raw > static_cast<long long>(side) - 1 ? side - 1 : raw);
    taps.index[k] = static_cast<std::uint32_t>(clamped);
    taps.weight[k] = weight;
  }
  return taps;
}

}  // namespace

VisionPlan MakeVisionPlan(const VisionGeometry& g, std::size_t grid_h,
                          std::size_t grid_w, const PlanOptions& options) {
  if (!grid_h || !grid_w || grid_h % g.merge != 0 || grid_w % g.merge != 0)
    throw std::invalid_argument(
        "Muse-Glimmer vision: grid " + std::to_string(grid_h) + "x" +
        std::to_string(grid_w) +
        " is empty or not a multiple of the merge size");
  if (grid_h > (std::size_t{1} << 16) || grid_w > (std::size_t{1} << 16) ||
      grid_h * grid_w > (std::size_t{1} << 31))
    throw std::invalid_argument("Muse-Glimmer vision: grid too large");
  VisionPlan plan;
  plan.grid_h = grid_h;
  plan.grid_w = grid_w;
  plan.tokens = grid_h * grid_w;
  plan.merged_tokens = plan.tokens / g.merge_area();

  // Window order and bounds.
  const std::size_t window = g.window();
  plan.window_order.reserve(plan.tokens);
  plan.window_bounds.push_back(0);
  if (options.window_attention) {
    const std::size_t rows = (grid_h + window - 1) / window;
    const std::size_t columns = (grid_w + window - 1) / window;
    for (std::size_t wy = 0; wy < rows; ++wy)
      for (std::size_t wx = 0; wx < columns; ++wx) {
        for (std::size_t y = wy * window;
             y < std::min(grid_h, (wy + 1) * window); ++y)
          for (std::size_t x = wx * window;
               x < std::min(grid_w, (wx + 1) * window); ++x)
            plan.window_order.push_back(
                static_cast<std::uint32_t>(y * grid_w + x));
        plan.window_bounds.push_back(
            static_cast<std::uint32_t>(plan.window_order.size()));
      }
  } else {
    for (std::size_t i = 0; i < plan.tokens; ++i)
      plan.window_order.push_back(static_cast<std::uint32_t>(i));
    plan.window_bounds.push_back(static_cast<std::uint32_t>(plan.tokens));
  }

  // RoPE positions and position-table taps, raster order.
  plan.rope_positions.resize(plan.tokens);
  plan.taps.resize(plan.tokens);
  plan.tap_weights.resize(plan.tokens);
  std::vector<AxisTaps> row_taps(grid_h), column_taps(grid_w);
  for (std::size_t y = 0; y < grid_h; ++y)
    row_taps[y] = Axis(y, grid_h, g.pos_side);
  for (std::size_t x = 0; x < grid_w; ++x)
    column_taps[x] = Axis(x, grid_w, g.pos_side);
  const auto offset = static_cast<std::uint32_t>(options.position_offset);
  for (std::size_t y = 0; y < grid_h; ++y)
    for (std::size_t x = 0; x < grid_w; ++x) {
      const std::size_t t = y * grid_w + x;
      const auto h = static_cast<std::uint32_t>(y) + offset;
      const auto w = static_cast<std::uint32_t>(x) + offset;
      plan.rope_positions[t] = options.flip_positions
                                   ? std::array<std::uint32_t, 2>{w, h}
                                   : std::array<std::uint32_t, 2>{h, w};
      const auto& r = row_taps[y];
      const auto& c = column_taps[x];
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
          plan.taps[t][a * 2 + b] =
              r.index[a] * static_cast<std::uint32_t>(g.pos_side) + c.index[b];
          plan.tap_weights[t][a * 2 + b] = r.weight[a] * c.weight[b];
        }
    }

  // 2 x 2 merge order (block row, block column, in-block row, in-block column).
  const std::size_t m = g.merge;
  plan.merge_order.reserve(plan.tokens);
  for (std::size_t by = 0; by < grid_h / m; ++by)
    for (std::size_t bx = 0; bx < grid_w / m; ++bx)
      for (std::size_t iy = 0; iy < m; ++iy)
        for (std::size_t ix = 0; ix < m; ++ix)
          plan.merge_order.push_back(
              static_cast<std::uint32_t>((by * m + iy) * grid_w + bx * m + ix));
  return plan;
}

std::vector<float> RopeInverseFrequencies(const VisionGeometry& g) {
  const std::size_t spatial = g.head_dim() / 2;
  std::vector<float> inverse;
  for (std::size_t i = 0; i < spatial; i += 2) {
    const float exponent = static_cast<float>(i) / static_cast<float>(spatial);
    const float power = std::pow(static_cast<float>(g.rope_theta), exponent);
    inverse.push_back(1.0F / power);
  }
  return inverse;
}

void RopeRow(const std::vector<float>& inverse,
             const std::array<std::uint32_t, 2>& positions, float* cos_out,
             float* sin_out) {
  const std::size_t f = inverse.size();
  for (std::size_t axis = 0; axis < 2; ++axis)
    for (std::size_t i = 0; i < f; ++i) {
      const float angle = static_cast<float>(positions[axis]) * inverse[i];
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      for (std::size_t half = 0; half < 2; ++half) {
        const std::size_t j = half * 2 * f + axis * f + i;
        cos_out[j] = c;
        sin_out[j] = s;
      }
    }
}

}  // namespace muse_glimmer::vision
