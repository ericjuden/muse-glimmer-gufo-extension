// Stage timers of the GGUF engine (GgufEngineOptions::profile; the probe's
// --profile). Own work (MIT). HIP-free; CPU-tested by
// muse_glimmer.prefill_fast_cpu with a scripted clock.
//
// Off by default: a scope then costs one branch and the engine launches
// exactly what it launches without timers. On, every scope boundary first
// waits for the device stream (the `sync` callback) and then reads the clock,
// so each stage is charged the device time of the work queued inside it.
// Scopes nest: an inner scope's time is charged to the inner stage only (the
// dequantization and conversion inside a fast-route product are not counted
// as product time). The waits add their own latency (tens of microseconds
// each, a few thousand per prefill chunk): a profiled run is slower than an
// unprofiled one, and its total is reported beside the stage sum.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace muse_glimmer {

enum class GgufStage : std::uint8_t {
  kEmbed,        // embedding rows, overrides
  kNorms,        // RMS norms (layer, per-head q/k, post norms)
  kRope,         // RoPE on q and k
  kKvWrite,      // K/V cache writes
  kAttention,    // attention over the cache
  kElementwise,  // sigmoid gate, SwiGLU, residual adds
  kProductQ,     // projections, by matrix kind
  kProductK,
  kProductV,
  kProductGate,
  kProductAttnOut,
  kProductFfnGate,
  kProductFfnUp,
  kProductFfnDown,
  kDequant,  // fast route: packed blocks to the BF16 scratch
  kConvert,  // fast route: FP32 rows to BF16, BF16 products widened
  kTaps,     // tapped rows to the host
  kKeep,     // kept residual rows
  kHead,     // final norm, head, scale, soft-cap, logits to the host
  kOther,    // time outside every scope (host work, uploads)
  kCount,
};

inline const char* GgufStageName(GgufStage stage) {
  static constexpr const char* kNames[] = {"embed",
                                           "norms",
                                           "rope",
                                           "kv_write",
                                           "attention",
                                           "elementwise",
                                           "product_q",
                                           "product_k",
                                           "product_v",
                                           "product_gate",
                                           "product_attn_out",
                                           "product_ffn_gate",
                                           "product_ffn_up",
                                           "product_ffn_down",
                                           "dequant",
                                           "convert",
                                           "taps",
                                           "keep",
                                           "head",
                                           "other"};
  static_assert(sizeof(kNames) / sizeof(kNames[0]) ==
                static_cast<std::size_t>(GgufStage::kCount));
  return kNames[static_cast<std::size_t>(stage)];
}

struct GgufProfile {
  static constexpr std::size_t kStages =
      static_cast<std::size_t>(GgufStage::kCount);
  std::array<double, kStages> seconds{};
  std::array<std::uint64_t, kStages> scopes{};
  double wall_seconds = 0.0;  // from Reset (or the first scope) to the last
  double Sum() const {
    double total = 0.0;
    for (const auto s : seconds)
      total += s;
    return total;
  }
};

class GgufProfiler {
public:
  using Clock = std::function<double()>;  // seconds, monotonic

  GgufProfiler() = default;
  // `sync` waits for the device; `clock` defaults to steady_clock.
  GgufProfiler(bool enabled, std::function<void()> sync, Clock clock = {})
      : enabled_(enabled), sync_(std::move(sync)), clock_(std::move(clock)) {
    if (!clock_)
      clock_ = [] {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
      };
    Reset();
  }

  bool enabled() const { return enabled_; }

  class Scope {
  public:
    Scope(GgufProfiler* owner, GgufStage stage) : owner_(owner) {
      if (owner_)
        owner_->Enter(stage);
    }
    ~Scope() {
      if (owner_)
        owner_->Leave();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

  private:
    GgufProfiler* owner_;
  };

  // A scope that does nothing when profiling is off.
  Scope Time(GgufStage stage) {
    return Scope(enabled_ ? this : nullptr, stage);
  }

  void Reset() {
    profile_ = {};
    stack_.clear();
    if (enabled_) {
      if (sync_)
        sync_();
      start_ = mark_ = clock_();
    }
  }
  // The profile so far (waits for the device and charges the time since the
  // last scope to "other").
  const GgufProfile& Read() {
    if (enabled_ && stack_.empty()) {
      Charge(GgufStage::kOther);
      profile_.wall_seconds = mark_ - start_;
    }
    return profile_;
  }

private:
  void Charge(GgufStage stage) {
    if (sync_)
      sync_();
    const double now = clock_();
    profile_.seconds[static_cast<std::size_t>(stage)] += now - mark_;
    mark_ = now;
  }
  void Enter(GgufStage stage) {
    Charge(stack_.empty() ? GgufStage::kOther : stack_.back());
    stack_.push_back(stage);
    ++profile_.scopes[static_cast<std::size_t>(stage)];
  }
  void Leave() {
    Charge(stack_.back());
    stack_.pop_back();
    profile_.wall_seconds = mark_ - start_;
  }

  bool enabled_ = false;
  std::function<void()> sync_;
  Clock clock_;
  GgufProfile profile_;
  std::vector<GgufStage> stack_;
  double start_ = 0.0, mark_ = 0.0;
};

// One line per stage that took time: "name seconds (scopes)".
inline std::string DescribeProfile(const GgufProfile& p) {
  std::string text;
  char line[96];
  for (std::size_t i = 0; i < GgufProfile::kStages; ++i) {
    if (!p.scopes[i] && p.seconds[i] == 0.0)
      continue;
    std::snprintf(
        line, sizeof line, "  %-17s %9.4f s  %6.1f%%  (%llu)\n",
        GgufStageName(static_cast<GgufStage>(i)), p.seconds[i],
        p.wall_seconds > 0 ? 100.0 * p.seconds[i] / p.wall_seconds : 0.0,
        static_cast<unsigned long long>(p.scopes[i]));
    text += line;
  }
  std::snprintf(line, sizeof line, "  %-17s %9.4f s  (wall %.4f s)\n", "sum",
                p.Sum(), p.wall_seconds);
  text += line;
  return text;
}

}  // namespace muse_glimmer
