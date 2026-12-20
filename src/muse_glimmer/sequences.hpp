// Several sessions over one engine and one drafter. Own work (MIT).
// HIP-free; CPU-tested by muse_glimmer.session.
//
// The weights and the scratch of a forward are shared; each sequence has its
// own key and value cache and whatever else one conversation keeps between
// calls (its length, the rows kept for logits, the drafter's context). The
// engine (or drafter) holds one sequence bound at a time; a view binds its
// own sequence before every call, so each session sees an engine of its own.
// Calls are serialized through one lock per engine or drafter: the forwards
// share scratch buffers and one stream.
#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

#include "muse_glimmer/draft/drafter.hpp"
#include "muse_glimmer/engine.hpp"

namespace muse_glimmer {

class SequenceHost {
public:
  virtual ~SequenceHost() = default;
  virtual std::size_t Sequences() const = 0;
  // Makes sequence i the one later calls read and write. Throws
  // std::out_of_range for i >= Sequences().
  virtual void BindSequence(std::size_t i) = 0;
  // Sequence `to` holds the first n positions of sequence `from` (copied
  // rows), and its length is n. Neither needs to be bound.
  virtual void CopySequence(std::size_t from, std::size_t to,
                            std::size_t n) = 0;
};

namespace detail {
template <class T>
SequenceHost& HostOf(T& object) {
  auto* host = dynamic_cast<SequenceHost*>(&object);
  if (!host)
    throw std::invalid_argument(
        "Muse-Glimmer: this engine or drafter holds one sequence");
  return *host;
}
}  // namespace detail

class EngineView final : public Engine {
public:
  EngineView(std::shared_ptr<Engine> engine, std::size_t sequence,
             std::shared_ptr<std::mutex> lock)
      : engine_(std::move(engine)),
        host_(detail::HostOf(*engine_)),
        sequence_(sequence),
        lock_(std::move(lock)) {
    if (sequence_ >= host_.Sequences())
      throw std::out_of_range("Muse-Glimmer sequence outside the engine");
  }

  void Reset() override {
    const auto held = Bind();
    engine_->Reset();
  }
  void Append(std::span<const std::int32_t> ids, const AppendOptions& options,
              TapOutput* taps) override {
    const auto held = Bind();
    engine_->Append(ids, options, taps);
  }
  void Truncate(std::size_t n) override {
    const auto held = Bind();
    engine_->Truncate(n);
  }
  std::vector<float> LastLogits() override {
    const auto held = Bind();
    return engine_->LastLogits();
  }
  std::vector<float> AllLogits() override {
    const auto held = Bind();
    return engine_->AllLogits();
  }
  bool TryArgmaxRows(std::span<std::int32_t> predictions,
                     std::size_t valid_vocab) override {
    const auto held = Bind();
    return engine_->TryArgmaxRows(predictions, valid_vocab);
  }
  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float> rows,
                                                 std::size_t count,
                                                 std::size_t k) override {
    const auto held = Bind();
    return engine_->HeadReadout(rows, count, k);
  }
  std::vector<std::vector<TopEntry>> LensHeadReadout(
      std::span<const float> rows, std::size_t count, std::size_t k) override {
    const auto held = Bind();
    return engine_->LensHeadReadout(rows, count, k);
  }
  std::size_t ContextLimit() const override { return engine_->ContextLimit(); }
  std::size_t Length() const override {
    const auto held = Bind();
    return engine_->Length();
  }
  Engine& Target() override { return engine_->Target(); }
  bool CopyPrefix(Engine& from, std::size_t n) override {
    auto* other = dynamic_cast<EngineView*>(&from);
    if (!other || other->engine_ != engine_ || other == this)
      return false;
    const std::lock_guard<std::mutex> held(*lock_);
    host_.CopySequence(other->sequence_, sequence_, n);
    return true;
  }

  std::size_t sequence() const { return sequence_; }

private:
  std::unique_lock<std::mutex> Bind() const {
    std::unique_lock<std::mutex> held(*lock_);
    host_.BindSequence(sequence_);
    return held;
  }

  std::shared_ptr<Engine> engine_;
  SequenceHost& host_;
  std::size_t sequence_;
  std::shared_ptr<std::mutex> lock_;
};

class DrafterView final : public Drafter {
public:
  DrafterView(std::shared_ptr<Drafter> drafter, std::size_t sequence,
              std::shared_ptr<std::mutex> lock)
      : drafter_(std::move(drafter)),
        host_(detail::HostOf(*drafter_)),
        sequence_(sequence),
        lock_(std::move(lock)) {
    if (sequence_ >= host_.Sequences())
      throw std::out_of_range("Muse-Glimmer sequence outside the drafter");
  }

  void AppendContext(std::span<const float> tap_rows,
                     std::uint32_t first_position) override {
    const auto held = Bind();
    drafter_->AppendContext(tap_rows, first_position);
  }
  DeviceTapBuffer BorrowTaps(Engine& engine, std::size_t rows) override {
    const auto held = Bind();
    return drafter_->BorrowTaps(engine, rows);
  }
  void AppendDeviceContext(std::size_t rows, std::uint32_t first) override {
    const auto held = Bind();
    drafter_->AppendDeviceContext(rows, first);
  }
  void Truncate(std::uint32_t n) override {
    const auto held = Bind();
    drafter_->Truncate(n);
  }
  bool SetConfidenceVerification(bool on, DraftHost& host) override {
    const auto held = Bind();
    return drafter_->SetConfidenceVerification(on, host);
  }
  std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                               std::uint32_t n, DraftHost& host) override {
    const auto held = Bind();
    return drafter_->Propose(anchor, position, n, host);
  }
  std::size_t BlockSize() const override { return drafter_->BlockSize(); }
  std::size_t ContextLength() const override {
    const auto held = Bind();
    return drafter_->ContextLength();
  }
  bool CopyContext(Drafter& from, std::uint32_t n) override {
    auto* other = dynamic_cast<DrafterView*>(&from);
    if (!other || other->drafter_ != drafter_ || other == this)
      return false;
    const std::lock_guard<std::mutex> held(*lock_);
    host_.CopySequence(other->sequence_, sequence_, n);
    return true;
  }

private:
  std::unique_lock<std::mutex> Bind() const {
    std::unique_lock<std::mutex> held(*lock_);
    host_.BindSequence(sequence_);
    return held;
  }

  std::shared_ptr<Drafter> drafter_;
  SequenceHost& host_;
  std::size_t sequence_;
  std::shared_ptr<std::mutex> lock_;
};

// One view per sequence of `engine` (`engine` itself when it holds one).
inline std::vector<std::shared_ptr<Engine>> EngineViews(
    std::shared_ptr<Engine> engine, std::size_t sequences) {
  if (sequences <= 1)
    return {std::move(engine)};
  auto lock = std::make_shared<std::mutex>();
  std::vector<std::shared_ptr<Engine>> views;
  for (std::size_t i = 0; i < sequences; ++i)
    views.push_back(std::make_shared<EngineView>(engine, i, lock));
  return views;
}

}  // namespace muse_glimmer
