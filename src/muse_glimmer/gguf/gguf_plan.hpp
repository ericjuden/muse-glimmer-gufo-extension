// What the GGUF engine allocates on the device, and how an append is cut into
// chunks and kernel row groups. Own work (MIT). HIP-free; CPU-tested by
// muse_glimmer.gguf_files.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/gguf_config.hpp"

namespace muse_glimmer::gguf_plan {

// Rows of one forward chunk: four groups of sixteen, the most the vendored
// small-batch kernel takes in one launch.
inline constexpr std::size_t kChunkRows = 64;
// Rows of one kernel group. Every projection runs on a multiple of this; a
// shorter chunk is padded (the padding rows are computed and ignored).
inline constexpr std::size_t kGroupRows = 16;
// Rows of one head batch (logits, read-outs, HeadArgmax).
inline constexpr std::size_t kHeadRows = 16;
// Residual rows of the last append kept for logits (all rows when the engine
// keeps every row).
inline constexpr std::size_t kKeepRows = 64;
// Keys per attention tile (fixed: the reduction order of a row depends only
// on its position and the window).
inline constexpr std::size_t kAttentionTile = 64;

inline constexpr std::size_t kDefaultContext = 8192;
inline constexpr std::size_t kMaxContext = 32768;

// rows rounded up to whole kernel groups.
constexpr std::size_t PaddedRows(std::size_t rows) {
  return (rows + kGroupRows - 1) / kGroupRows * kGroupRows;
}

// ---- M4 (verify): row-proportional projections ----
// Default of GgufEngineOptions::narrow_rows and HipDrafterOptions::narrow_rows
// (one switch for the target, the drafter and both heads). Off until
// muse_glimmer.gpu.q4_kernels prints "narrow bits same" for every class of
// the three files and D1 passes with it on the device (plan muse-quant-2,
// section 1.1); the hardware unit flips this constant and nothing else.
inline constexpr bool kNarrowRowsDefault = false;

// The rows one launch of a projection computes for `rows` real rows (plan
// muse-quant-2, section 1.2, steps 2 to 4): 1 for a single row through the
// GEMV (`gemv`); with `narrow`, 4 for 2 to 4 rows and 8 for 5 to 8 rows (and
// for a single row when `gemv` is off); otherwise whole groups of sixteen.
// With `narrow` off this is the 0.3.0 route exactly.
constexpr std::size_t LaunchWidth(std::size_t rows, bool gemv, bool narrow) {
  if (gemv && rows == 1)
    return 1;
  if (narrow && rows <= 4)
    return 4;
  if (narrow && rows <= 8)
    return 8;
  return kGroupRows;
}
// ---- end M4 (verify) ----

struct Chunk {
  std::size_t begin = 0;  // index into the appended ids
  std::size_t rows = 0;
  std::size_t start = 0;  // absolute position of the first row
};

// Splits an append of `count` ids at position `length` into chunks of at
// most kChunkRows rows. Throws std::length_error past `context`.
std::vector<Chunk> SplitAppend(std::size_t length, std::size_t count,
                               std::size_t context);

// The first key a query at `position` sees: position - window + 1 on a
// sliding layer (llama.cpp masks keys with position - key >= window,
// llama-hparams.h is_masked_swa), 0 on a full layer (window 0).
constexpr std::size_t FirstKey(std::size_t position, std::size_t window) {
  return window && position + 1 > window ? position + 1 - window : 0;
}

struct MemoryPlan {
  std::uint64_t weights = 0;
  std::uint64_t kv_cache = 0;     // keys and values, every layer
  std::uint64_t rope_tables = 0;  // FP32 cos and sin for every position
  std::uint64_t activations = 0;  // one chunk of every intermediate
  std::uint64_t head = 0;         // head input and output batches
  std::uint64_t kept_rows = 0;    // residual rows kept for logits
  std::uint64_t Total() const {
    return weights + kv_cache + rope_tables + activations + head + kept_rows;
  }
};

MemoryPlan PlanMemory(const GgufTextConfig& config, std::uint64_t weight_bytes,
                      std::size_t context, bool kv_fp32, bool keep_all_rows);
std::string DescribeMemory(const MemoryPlan& plan, std::size_t context,
                           bool kv_fp32);

// FP32 RoPE tables as llama.cpp's CPU backend builds them (ggml-cpu ops.cpp
// ggml_rope_cache_init with ext_factor 0, freq_scale 1, attention factor 1):
// theta_scale = powf(base, -2/dim); theta starts at the position and is
// multiplied by theta_scale once per pair; cos and sin of it in FP32. Row p
// holds dim/2 values for position p.
void RopeTables(float base, std::size_t dim, std::size_t positions,
                std::vector<float>& cosines, std::vector<float>& sines);

}  // namespace muse_glimmer::gguf_plan
