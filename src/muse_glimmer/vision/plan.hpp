// Muse-Glimmer vision plan: the data-dependent index tables of one image
// (window order, window bounds, 2-D RoPE positions, position-table taps and
// the 2 x 2 merge order). Own work (MIT). Computed on the CPU and shared by
// the device tower and the test-only CPU reference.
//
// Specification (transformers 5.17.0, read, no code copied):
// vision_utils.get_vision_window_index, get_vision_position_ids,
// get_vision_interpolation_indices_and_weights (bilinear, align_corners
// False, zero padding) and MuseGlimmerVisionModel.forward / pixel_shuffle.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "geometry.hpp"

namespace muse_glimmer::vision {

// Negative-control switches for the tiny reference test. The shipped path
// always uses the defaults.
struct PlanOptions {
  bool window_attention = true;  // false: every layer attends the whole image
  bool flip_positions = true;    // false: RoPE axes (h+1, w+1), not (w+1, h+1)
  // The reference's "+ 1" on both axes. RoPE sees only position
  // differences, so this changes nothing in exact arithmetic (tested).
  int position_offset = 1;
};

struct VisionPlan {
  std::size_t grid_h = 0, grid_w = 0;
  std::size_t tokens = 0;         // grid_h * grid_w (patches)
  std::size_t merged_tokens = 0;  // tokens / merge^2 (image tokens)

  // Window order: window_order[i] is the raster index of the i-th token the
  // window-attention layers see. Windows are window x window patches, row
  // major over windows and row major inside each window; partial windows at
  // the right and bottom edges are smaller.
  std::vector<std::uint32_t> window_order;
  // Token ranges of the windows in window order (windows + 1 entries,
  // starting at 0, ending at tokens; no empty window).
  std::vector<std::uint32_t> window_bounds;

  // Per raster token: the two RoPE positions, axis 0 then axis 1. With the
  // reference's flip and offset: {w + 1, h + 1}.
  std::vector<std::array<std::uint32_t, 2>> rope_positions;

  // Per raster token: four position-table rows and their FP32 weights
  // (bilinear, align_corners false, out-of-range taps weigh zero), ordered
  // (h0,w0), (h0,w1), (h1,w0), (h1,w1).
  std::vector<std::array<std::uint32_t, 4>> taps;
  std::vector<std::array<float, 4>> tap_weights;

  // Merge order: image token m takes the raster tokens merge_order[m * a + k]
  // for k < a = merge^2, and its output row is
  // out[d * a + k] = hidden[merge_order[m * a + k]][d].
  std::vector<std::uint32_t> merge_order;
};

// Throws std::invalid_argument for an empty grid, a grid that is not a
// multiple of the merge size, or one that exceeds 2^31 tokens.
VisionPlan MakeVisionPlan(const VisionGeometry& geometry, std::size_t grid_h,
                          std::size_t grid_w, const PlanOptions& options = {});

// FP32 inverse frequencies, head_dim / 4 of them:
// 1 / theta^(2i / (head_dim / 2)), computed in FP32 as the reference does.
std::vector<float> RopeInverseFrequencies(const VisionGeometry& geometry);

// FP32 cos and sin for one token, head_dim values each, layout
// [axis0 x F, axis1 x F, axis0 x F, axis1 x F] with F = head_dim / 4.
void RopeRow(const std::vector<float>& inverse_frequencies,
             const std::array<std::uint32_t, 2>& positions, float* cos_out,
             float* sin_out);

}  // namespace muse_glimmer::vision
