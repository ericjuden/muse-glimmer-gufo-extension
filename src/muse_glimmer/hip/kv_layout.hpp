// K/V cache index arithmetic, attention key ranges and prefill chunking of
// the Muse-Glimmer HIP engine. Own work (MIT). HIP-free (CPU-tested by
// muse_glimmer.engine_plan); under hipcc the range functions are also
// callable on the device, so the mask kernel and the tests share one rule.
//
// Key visibility is transformers' mask (masking_utils, 5.17.0): a query at
// absolute position q sees key k when k <= q (causal) and, on a sliding layer
// with window W, also k > q - W, so the last W positions including itself.
// The same rule as gemmascope-gufo-extension c4443ed docs/GEMMA3-SEMANTICS.md
// (`lo = pos + 1 - window`); written here independently.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__)
#define MUSE_KV_HD __host__ __device__
#else
#define MUSE_KV_HD
#endif

namespace muse_glimmer::kv {

// Keys [lo, hi) of the cache, by absolute position.
struct KeySpan {
  std::size_t lo = 0;
  std::size_t hi = 0;
  MUSE_KV_HD std::size_t size() const { return hi - lo; }
};

// window == 0: a full (global) layer.
MUSE_KV_HD inline bool Masked(std::size_t query_position,
                              std::size_t key_position, std::size_t window) {
  return key_position > query_position ||
         (window != 0 && key_position + window <= query_position);
}

MUSE_KV_HD inline KeySpan QueryKeys(std::size_t position, std::size_t window) {
  const std::size_t hi = position + 1;
  const std::size_t lo = (window != 0 && hi > window) ? hi - window : 0;
  return {lo, hi};
}

// The keys a chunk of `rows` queries starting at `start` reads in one score
// GEMM: from the first query's lower bound to the last query. Keys masked for
// some of the rows inside this span are set to the BF16 lowest value.
MUSE_KV_HD inline KeySpan ChunkKeys(std::size_t start, std::size_t rows,
                                    std::size_t window) {
  return {QueryKeys(start, window).lo, start + rows};
}

// Element offset of a position's row in one layer's K or V array, laid out
// [capacity][kv_heads * head_dim] (token-major, heads inside a row).
constexpr std::size_t RowOffset(std::size_t position, std::size_t kv_width) {
  return position * kv_width;
}

// BF16 bytes of K and V of all layers for `positions` tokens.
constexpr std::uint64_t CacheBytes(std::size_t layers, std::size_t kv_width,
                                   std::size_t positions) {
  return std::uint64_t(layers) * 2U * kv_width * 2U * positions;
}

// Score scratch bound: BF16 scores of one chunk are rows x heads x keys.
inline constexpr std::uint64_t kScoreBudgetBytes = 256ULL << 20U;
inline constexpr std::size_t kMaxChunkRows = 512;

// Rows per prefill chunk so that a chunk at the end of a full context keeps
// its scores within kScoreBudgetBytes. `requested` (0 = default) caps it.
inline std::size_t PrefillChunkRows(std::size_t context, std::size_t heads,
                                    std::size_t requested = 0) {
  if (!context || !heads)
    throw std::invalid_argument("prefill chunk of an empty context");
  const std::uint64_t per_row = std::uint64_t(heads) * context * 2U;
  std::size_t rows = static_cast<std::size_t>(kScoreBudgetBytes / per_row);
  rows = rows < 1 ? 1 : rows;
  rows = rows > kMaxChunkRows ? kMaxChunkRows : rows;
  if (requested)
    rows = requested < rows ? requested : rows;
  return rows > context ? context : rows;
}

struct Chunk {
  std::size_t begin = 0;  // index within the append
  std::size_t rows = 0;
  std::size_t start = 0;  // absolute position of the first row
};

// Splits an append of `count` tokens at absolute `start` into chunks.
inline std::vector<Chunk> SplitAppend(std::size_t start, std::size_t count,
                                      std::size_t chunk_rows) {
  if (!chunk_rows)
    throw std::invalid_argument("zero prefill chunk rows");
  std::vector<Chunk> chunks;
  for (std::size_t begin = 0; begin < count; begin += chunk_rows) {
    const std::size_t rows =
        count - begin < chunk_rows ? count - begin : chunk_rows;
    chunks.push_back({begin, rows, start + begin});
  }
  return chunks;
}

// Validates an append of `count` tokens at `length` against `capacity`.
inline void CheckAppend(std::size_t length, std::size_t count,
                        std::size_t capacity) {
  if (count == 0)
    throw std::invalid_argument("Muse-Glimmer append of no tokens");
  if (length > capacity || count > capacity - length)
    throw std::length_error("Muse-Glimmer context limit exceeded");
}

}  // namespace muse_glimmer::kv
