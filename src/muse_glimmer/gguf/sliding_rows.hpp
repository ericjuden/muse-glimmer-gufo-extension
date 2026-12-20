// Which rows of a sliding-window layer's key and value cache hold which
// positions. Own work (MIT). HIP-free; CPU-tested by muse_glimmer.sliding_rows.
//
// A sliding layer reads only the last `window` keys of a query, so its cache
// need not grow with the context. It holds `rows` rows; row r holds position
// base + r. Positions are stored in order, as in a cache with base 0, so the
// attention kernels see the same rows in the same order and give the same
// bits: they are handed position - base, and the RoPE tables are offset by
// base. When an append would run past the last row, the newest half of the
// rows moves to the front and base advances (Reserve). Half, not just the
// window, so that a truncation back over a discarded answer usually finds
// its keys still there (Keeps).
#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace muse_glimmer::gguf_plan {

class SlidingRows {
public:
  // Rows of the moved half and of base are multiples of `align` (the key
  // tile). A cache that is never full (rows at least the context) never
  // moves, whatever its size.
  SlidingRows(std::size_t rows, std::size_t window, std::size_t align)
      : rows_(rows), window_(window), align_(align ? align : 1) {}

  std::size_t rows() const { return rows_; }
  std::size_t base() const { return base_; }
  std::size_t window() const { return window_; }
  std::size_t Row(std::size_t position) const { return position - base_; }

  // The most rows one Reserve can make room for.
  std::size_t MaxAppend() const {
    const auto keep = Keep();
    return rows_ > keep + align_ ? rows_ - keep - align_ : 0;
  }

  // A copy of rows [from, from + count) to rows [0, count), every row of
  // both layouts (a whole number of key tiles), done before base moves on.
  struct Move {
    std::size_t from = 0;
    std::size_t count = 0;
    std::size_t base = 0;  // the base after the move
  };

  // Room for positions [start, start + count); start is the length of the
  // cache. Returns the move to make first, if any. Throws std::length_error
  // if one append cannot fit even after a move.
  std::optional<Move> Reserve(std::size_t start, std::size_t count) const {
    if (start < base_)
      throw std::logic_error("Muse-Glimmer sliding cache: append before base");
    if (start + count - base_ <= rows_)
      return std::nullopt;
    if (count > MaxAppend())
      throw std::length_error(
          "Muse-Glimmer sliding cache: an append of " + std::to_string(count) +
          " rows does not fit " + std::to_string(rows_) + " rows");
    const auto keep = Keep();
    const auto next = (start - keep) / align_ * align_;
    Move move;
    move.base = next;
    move.from = next - base_;
    const auto used = (start - base_ + align_ - 1) / align_ * align_;
    move.count = (used < rows_ ? used : rows_) - move.from;
    return move;
  }

  void Apply(const Move& move) { base_ = move.base; }
  void Reset() { base_ = 0; }

  // Whether the rows still hold every key a query at position n reads, so a
  // cache truncated to length n can go on (n == 0 always can).
  bool Keeps(std::size_t n) const {
    if (n == 0 || base_ == 0)
      return true;
    return n + 1 >= base_ + window_;
  }

private:
  std::size_t Keep() const { return rows_ / 2; }

  std::size_t rows_;
  std::size_t window_;
  std::size_t align_;
  std::size_t base_ = 0;
};

// Copies `move` as pieces no longer than its distance, so that no piece's
// source overlaps its destination: copy(from_row, to_row, rows).
template <class Copy>
void CopyMove(const SlidingRows::Move& move, Copy&& copy) {
  const auto step = move.from;
  if (!step)
    throw std::logic_error("Muse-Glimmer sliding cache: empty move");
  for (std::size_t at = 0; at < move.count; at += step) {
    const auto rows = move.count - at < step ? move.count - at : step;
    copy(move.from + at, at, rows);
  }
}

}  // namespace muse_glimmer::gguf_plan
