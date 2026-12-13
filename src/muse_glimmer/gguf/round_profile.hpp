// Where the time of a drafted round goes (package M4 of plan muse-quant-2).
// Own work (MIT). HIP-free and header-only: the speculative loops
// (gguf/spec_decoder.cpp, draft/speculation.cpp), the GGUF engine and the
// device drafter add to one RoundProfile when a caller hands them one; nobody
// does by default, so the served path neither times nor synchronises.
//
// The engine and the drafter add their stages only while a round is open
// (Begin/EndRound, called by the loop), and each stage is bracketed by a
// synchronisation of its own stream when profiling, so a stage's time is the
// device work it queued plus its own host work. "Host" is the round's wall
// time minus every stage: sampling, packing tap rows, the loop itself, and
// the gaps between calls.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace muse_glimmer {

enum class ProfileStage : std::uint8_t {
  kTargetForward,   // the target's verify append: embedding, layers, taps
  kTargetHead,      // the target's head over the verify rows, logits to host
  kDraftEmbed,      // the drafter's block input rows (the target's table)
  kDraftForward,    // the drafter's block pass
  kDraftHead,       // the target's head for the proposals (HeadArgmax)
  kContextAppend,   // the drafter's context rows (fc, K/V of every layer)
  kCount,
};

inline constexpr std::size_t kProfileStages =
    static_cast<std::size_t>(ProfileStage::kCount);

inline const char* ProfileStageName(ProfileStage stage) {
  switch (stage) {
    case ProfileStage::kTargetForward:
      return "verify forward";
    case ProfileStage::kTargetHead:
      return "verify head";
    case ProfileStage::kDraftEmbed:
      return "propose embed";
    case ProfileStage::kDraftForward:
      return "propose forward";
    case ProfileStage::kDraftHead:
      return "propose head";
    case ProfileStage::kContextAppend:
      return "context append";
    case ProfileStage::kCount:
      break;
  }
  return "?";
}

struct RoundProfile {
  using Clock = std::chrono::steady_clock;
  // Largest verify block: the anchor and 15 proposals.
  static constexpr std::size_t kMaxRows = 16;

  std::array<double, kProfileStages> seconds{};
  std::array<std::uint64_t, kProfileStages> calls{};
  std::array<std::uint64_t, kProfileStages> rows{};
  // Inside the verify forward (device events): the K-quant projections and
  // the attention; the rest is norms, RoPE, K/V writes, elementwise steps and
  // the tap copies.
  double projection_seconds = 0.0;
  double attention_seconds = 0.0;
  std::uint64_t rounds = 0;
  double round_seconds = 0.0;
  std::uint64_t published = 0;  // tokens the rounds published
  // Target passes per verify width (rows of the block, 1..16), and the launch
  // width the engine chose for them (1 GEMV, 4, 8 or 16).
  std::array<std::uint64_t, kMaxRows + 1> pass_rows{};
  std::array<std::uint64_t, kMaxRows + 1> pass_width{};

  bool active() const { return open_; }
  void BeginRound() {
    open_ = true;
    started_ = Clock::now();
  }
  void EndRound(std::size_t verify_rows, std::size_t tokens) {
    if (!open_)
      return;
    round_seconds +=
        std::chrono::duration<double>(Clock::now() - started_).count();
    ++rounds;
    published += tokens;
    if (verify_rows <= kMaxRows)
      ++pass_rows[verify_rows];
    open_ = false;
  }
  // A round that failed: nothing of it is counted.
  void CancelRound() { open_ = false; }
  void Add(ProfileStage stage, double s, std::size_t n) {
    if (!open_)
      return;
    const auto i = static_cast<std::size_t>(stage);
    seconds[i] += s;
    ++calls[i];
    rows[i] += n;
  }
  void AddWidth(std::size_t width) {
    if (open_ && width <= kMaxRows)
      ++pass_width[width];
  }
  void Reset() { *this = RoundProfile{}; }

  double StageSeconds() const {
    double total = 0.0;
    for (const auto s : seconds)
      total += s;
    return total;
  }
  double HostSeconds() const { return round_seconds - StageSeconds(); }

  // A table, one line per stage, in milliseconds per round.
  std::string Describe() const {
    std::string out;
    char line[256];
    const double n = rounds ? static_cast<double>(rounds) : 1.0;
    std::snprintf(line, sizeof line,
                  "round profile: %llu rounds, %.2f tokens per round, %.2f ms "
                  "per round (wall)\n",
                  static_cast<unsigned long long>(rounds),
                  static_cast<double>(published) / n, 1e3 * round_seconds / n);
    out += line;
    for (std::size_t i = 0; i < kProfileStages; ++i) {
      const double per_call =
          calls[i] ? static_cast<double>(rows[i]) / static_cast<double>(calls[i])
                   : 0.0;
      std::snprintf(line, sizeof line,
                    "  %-16s %9.2f ms/round %5.1f%%  calls %5llu  rows/call "
                    "%5.2f\n",
                    ProfileStageName(static_cast<ProfileStage>(i)),
                    1e3 * seconds[i] / n,
                    round_seconds > 0 ? 100.0 * seconds[i] / round_seconds : 0.0,
                    static_cast<unsigned long long>(calls[i]), per_call);
      out += line;
    }
    std::snprintf(line, sizeof line,
                  "  %-16s %9.2f ms/round %5.1f%%  (sampling, tap packing, "
                  "loop, gaps)\n",
                  "host and other", 1e3 * HostSeconds() / n,
                  round_seconds > 0 ? 100.0 * HostSeconds() / round_seconds
                                    : 0.0);
    out += line;
    std::snprintf(line, sizeof line,
                  "  verify forward: projections %.2f ms/round, attention "
                  "%.2f ms/round\n",
                  1e3 * projection_seconds / n, 1e3 * attention_seconds / n);
    out += line;
    out += "  target passes by rows:";
    for (std::size_t r = 1; r <= kMaxRows; ++r)
      if (pass_rows[r]) {
        std::snprintf(line, sizeof line, " %zu x%llu", r,
                      static_cast<unsigned long long>(pass_rows[r]));
        out += line;
      }
    out += "\n  launch width of those passes:";
    for (std::size_t w = 1; w <= kMaxRows; ++w)
      if (pass_width[w]) {
        std::snprintf(line, sizeof line, " %zu x%llu", w,
                      static_cast<unsigned long long>(pass_width[w]));
        out += line;
      }
    out += "\n";
    return out;
  }

private:
  bool open_ = false;
  Clock::time_point started_{};
};

// Times one stage: `sync` (the stage's stream) runs before and after when the
// profile is open; nothing at all happens otherwise.
template<class Sync, class Body>
void ProfiledStage(RoundProfile* profile, ProfileStage stage, std::size_t rows,
                   const Sync& sync, const Body& body) {
  if (!profile || !profile->active()) {
    body();
    return;
  }
  sync();
  const auto start = RoundProfile::Clock::now();
  body();
  sync();
  profile->Add(
      stage,
      std::chrono::duration<double>(RoundProfile::Clock::now() - start).count(),
      rows);
}

}  // namespace muse_glimmer
