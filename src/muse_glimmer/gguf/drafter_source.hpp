// The served loop's view of the DFlash drafter (gguf/spec_decoder.hpp
// DraftSource over draft/drafter.hpp Drafter). Own work (MIT). HIP-free:
// compiled into the provider (runner_seams.cpp builds it over the device
// drafter) and into the CPU test muse_glimmer.gguf_session (over a scripted
// drafter). Moved out of runner_seams.cpp by package M4 of plan muse-quant-2.
//
// Context rows. Session feeds the drafter the tap rows of every append,
// including the rows of a verify block the round then rejects. A short append
// (at most one verify block, 16 rows) is held back here until the next
// Propose, and a truncation drops the held rows it removes, so the drafter
// computes the K/V of kept positions only, as the test loop
// (draft/speculation.cpp) does. The drafter's state at every Propose is the
// same as without holding: each position's K/V is computed on its own row.
// Longer appends (prompt chunks) go to the drafter at once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "muse_glimmer/draft/drafter.hpp"
#include "muse_glimmer/gguf/spec_decoder.hpp"

namespace muse_glimmer::gguf {

// The five taps the drafter reads: outputs of layers 1, 13, 25, 37 and 49
// (the drafter file's target_layers 2, 14, 26, 38, 50 are layer-input
// indices).
inline constexpr std::size_t kDrafterTapLayers[5] = {1, 13, 25, 37, 49};

class DrafterSource final : public DraftSource {
public:
  // Rows of an append that may be held back: a whole verify block.
  static constexpr std::size_t kHoldRows = 16;

  // Owns the drafter (the provider).
  DrafterSource(std::unique_ptr<Drafter> drafter, DraftHost* host);
  // Borrows it (tests and benches that keep one drafter across runs).
  DrafterSource(Drafter& drafter, DraftHost& host);

  std::uint64_t WantedLayers() const override;
  DeviceTapBuffer BorrowTaps(Engine& engine, std::size_t rows) override;
  DeviceTapBuffer BorrowPrefillTaps(Engine& engine, std::size_t& rows) override;
  void OnRows(std::size_t first_position, const TapOutput& taps) override;
  void OnTruncate(std::size_t n) override;
  std::size_t PrefixRows() const override;
  bool CopyPrefix(RowObserver& from, std::size_t n) override;
  bool SetConfidenceVerification(bool on) override {
    return drafter_->SetConfidenceVerification(on, *host_);
  }
  std::uint32_t MaxProposals() const override;
  std::vector<std::int32_t> Propose(std::int32_t anchor, std::size_t position,
                                    std::size_t n) override;

  // Positions whose rows are held back (tests).
  std::size_t HeldRows() const { return held_rows_; }

private:
  void Flush();

  std::unique_ptr<Drafter> owned_;
  Drafter* drafter_;
  DraftHost* host_;
  // Packed rows [row][5][hidden] of positions held_first_ ..
  // held_first_ + held_rows_ - 1, not yet given to the drafter.
  std::vector<float> held_;
  bool held_device_ = false;
  std::size_t held_first_ = 0;
  std::size_t held_rows_ = 0;
  std::size_t hidden_ = 0;
};

}  // namespace muse_glimmer::gguf
