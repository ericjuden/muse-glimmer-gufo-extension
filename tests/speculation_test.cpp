// Own work (MIT). muse_glimmer.speculation: the speculative loop of
// src/muse_glimmer/draft/speculation.hpp on scripted engines and three
// scripted drafters (always right, always wrong, random). For greedy and for
// seeded sampling the output ids, the finish reason, the callback sequence and
// the engine history must equal the undrafted loop's (generation.hpp, Generate
// on a Session); the counters rounds / drafted / accepted must equal an
// independent simulation where the drafter makes that possible and satisfy the
// token-count identity everywhere. Package M4 (verify): the same with adaptive
// drafting (SpeculationOptions::adaptive) and with a round profile (one
// target pass per round).
#include "muse_glimmer/draft/speculation.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace muse_glimmer;
namespace s = gufo::sampling;

constexpr std::size_t kVocab = 64;
constexpr std::size_t kHidden = 4;
constexpr std::size_t kBlock =
    6;  // drafter block size: at most 5 drafts per round
const std::vector<std::uint32_t> kTapLayers{1, 5};
const std::vector<std::int32_t> kStops{7, 13};

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::uint64_t Mix(std::uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// The scripted model: the logits after a history are a pure function of the
// whole history, so a wrong cache state, a wrong truncation or a skipped row
// changes every later token.
std::vector<float> Row(const std::vector<std::int32_t>& history) {
  std::uint64_t key = 1469598103934665603ULL;
  for (const auto id : history)
    key = Mix(key ^ static_cast<std::uint64_t>(id + 1));
  std::vector<float> logits(kVocab);
  for (std::size_t v = 0; v < kVocab; ++v)
    logits[v] =
        static_cast<float>((Mix(key ^ (v * 0x51ED27ULL + 99)) >> 40) & 0xFFFF) /
        65536.0F * 8.0F;
  return logits;
}

std::int32_t Argmax(const std::vector<float>& logits) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i)
    if (logits[i] > logits[best])
      best = i;
  return static_cast<std::int32_t>(best);
}

class ScriptedEngine final : public Engine {
public:
  explicit ScriptedEngine(std::size_t limit) : limit_(limit) {}

  void Reset() override {
    ids_.clear();
    rows_.clear();
    valid_ = false;
  }
  void Append(std::span<const std::int32_t> ids, const AppendOptions& options,
              TapOutput* taps) override {
    if (ids.empty())
      throw std::invalid_argument("scripted engine: empty append");
    if (ids_.size() + ids.size() > limit_)
      throw std::length_error("scripted engine: context limit");
    for (const auto& o : options.overrides)
      if (o.index >= ids.size())
        throw std::invalid_argument("scripted engine: override index");
    for (const auto& o : options.overrides)
      override_positions.push_back(ids_.size() + o.index);
    calls.push_back({ids_.size(), ids.size()});
    const std::size_t first = ids_.size();
    rows_.clear();
    for (const auto id : ids) {
      if (id < 0 || static_cast<std::size_t>(id) >= kVocab)
        throw std::invalid_argument(
            "scripted engine: id outside the vocabulary");
      ids_.push_back(id);
      rows_.push_back(Row(ids_));
    }
    valid_ = true;
    if (options.taps.Any()) {
      Require(taps != nullptr, "taps requested without an output");
      Require(options.taps.rows == TapRows::kAll,
              "the loop asks for every row");
      ++tap_requests;
      taps->rows = ids.size();
      taps->hidden = kHidden;
      taps->layers.clear();
      for (std::size_t layer = 0; layer < 64; ++layer) {
        if (!options.taps.Wants(layer))
          continue;
        TapLayer tl;
        tl.layer = layer;
        for (std::size_t r = 0; r < ids.size(); ++r) {
          tl.values.push_back(static_cast<float>(ids[r]));
          tl.values.push_back(static_cast<float>(first + r));
          tl.values.push_back(static_cast<float>(layer));
          tl.values.push_back(1.0F);
        }
        taps->layers.push_back(std::move(tl));
      }
    }
  }
  void Truncate(std::size_t n) override {
    if (n > ids_.size())
      throw std::invalid_argument(
          "scripted engine: truncate beyond the length");
    ids_.resize(n);
    valid_ = false;  // logits of dropped positions are gone, as on the device
    truncates.push_back(n);
  }
  std::vector<float> LastLogits() override {
    Require(valid_ && !rows_.empty(),
            "LastLogits after Truncate or on an empty engine");
    return rows_.back();
  }
  std::vector<float> AllLogits() override {
    Require(valid_, "AllLogits after Truncate");
    std::vector<float> all;
    for (const auto& row : rows_)
      all.insert(all.end(), row.begin(), row.end());
    return all;
  }
  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float>,
                                                 std::size_t,
                                                 std::size_t) override {
    return {};
  }
  std::size_t ContextLimit() const override { return limit_; }
  std::size_t Length() const override { return ids_.size(); }
  const std::vector<std::int32_t>& history() const { return ids_; }

  struct Call {
    std::size_t at, count;
  };
  std::vector<Call> calls;
  std::vector<std::size_t> truncates;
  std::vector<std::size_t> override_positions;
  std::size_t tap_requests = 0;

private:
  std::size_t limit_;
  std::vector<std::int32_t> ids_;
  std::vector<std::vector<float>> rows_;
  bool valid_ = false;
};

class NullHost final : public DraftHost {
public:
  std::vector<float> EmbedRows(std::span<const TokenId>) override { return {}; }
  std::vector<TokenId> HeadArgmax(std::span<const float>,
                                  std::size_t) override {
    return {};
  }
};

enum class Kind { kRight, kWrong, kRandom };

// A drafter that rebuilds the token history from the context rows it is given
// (the scripted taps carry token, position and layer), so a missing, repeated
// or misplaced AppendContext row is a failure here.
class ScriptedDrafter final : public Drafter {
public:
  ScriptedDrafter(Kind kind, std::uint32_t seed) : kind_(kind), rng_(seed) {}

  void AppendContext(std::span<const float> rows,
                     std::uint32_t first) override {
    const std::size_t width = kTapLayers.size() * kHidden;
    Require(rows.size() % width == 0 && !rows.empty(),
            "context rows have the wrong size");
    Require(first == history_.size(),
            "AppendContext at " + std::to_string(first) +
                " but the context holds " + std::to_string(history_.size()));
    for (std::size_t r = 0; r < rows.size() / width; ++r) {
      std::int32_t token = -1;
      for (std::size_t l = 0; l < kTapLayers.size(); ++l) {
        const float* v = rows.data() + r * width + l * kHidden;
        Require(static_cast<std::size_t>(v[1]) == first + r, "row position");
        Require(static_cast<std::uint32_t>(v[2]) == kTapLayers[l],
                "row layer order");
        if (l == 0)
          token = static_cast<std::int32_t>(v[0]);
        Require(static_cast<std::int32_t>(v[0]) == token,
                "row token across layers");
      }
      history_.push_back(token);
    }
    ++appends;
  }
  void Truncate(std::uint32_t n) override {
    Require(n <= history_.size(), "drafter Truncate beyond the context");
    history_.resize(n);
  }
  std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                               std::uint32_t n, DraftHost& host) override {
    (void)host;
    Require(n >= 1 && n + 1 <= kBlock, "Propose n out of range");
    Require(position == history_.size(),
            "Propose at " + std::to_string(position) + " with a context of " +
                std::to_string(history_.size()));
    ++proposals;
    std::vector<std::int32_t> h = history_;
    h.push_back(anchor);
    std::vector<TokenId> out;
    for (std::uint32_t i = 0; i < n; ++i) {
      const auto truth = Argmax(Row(h));
      TokenId pick = truth;
      if (kind_ == Kind::kWrong) {
        pick = (truth + 1) % static_cast<TokenId>(kVocab);
        while (pick == truth ||
               std::find(kStops.begin(), kStops.end(), pick) != kStops.end())
          pick = (pick + 1) % static_cast<TokenId>(kVocab);
      } else if (kind_ == Kind::kRandom && rng_() % 3 == 0) {
        pick = static_cast<TokenId>(rng_() % kVocab);
      }
      out.push_back(pick);
      h.push_back(pick);
    }
    return out;
  }
  std::size_t BlockSize() const override { return kBlock; }
  const std::vector<std::int32_t>& history() const { return history_; }
  std::size_t appends = 0, proposals = 0;

private:
  Kind kind_;
  std::mt19937 rng_;
  std::vector<std::int32_t> history_;
};

struct Case {
  std::string name;
  std::vector<std::int32_t> prompt{3, 17, 42, 5, 9, 30};
  std::size_t limit = 4096;
  std::size_t max_tokens = 40;
  bool stop_at_eos = true;
  s::SamplingConfig sampling;
  std::size_t cancel_after =
      0;  // on_token returns false from this token on; 0: never
};

struct Result {
  GenerationResult generation;
  std::vector<std::int32_t> history;
  std::vector<std::int32_t> callbacks;
  SpeculationCounters counters;
  std::size_t drafter_length = 0;
  std::size_t tap_requests = 0;
  std::size_t max_append_rows = 0;
};

Result RunUndrafted(const Case& c) {
  ScriptedEngine engine(c.limit);
  Session session(engine, kStops);
  Prompt prompt;
  prompt.ids = c.prompt;
  session.Prefill(prompt, {});
  s::SamplerState sampler(c.sampling);
  GenerationOptions options;
  options.max_tokens = c.max_tokens;
  options.stop_at_eos = c.stop_at_eos;
  Result r;
  r.generation = Generate(session, sampler, options, {}, [&](std::int32_t t) {
    r.callbacks.push_back(t);
    return c.cancel_after == 0 || r.callbacks.size() < c.cancel_after;
  });
  r.history = engine.history();
  return r;
}

Result RunDrafted(const Case& c, Kind kind, std::size_t draft_max,
                  std::uint32_t seed, bool with_drafter = true,
                  bool adaptive = false, RoundProfile* profile = nullptr) {
  ScriptedEngine engine(c.limit);
  ScriptedDrafter drafter(kind, seed);
  NullHost host;
  SpeculationOptions so;
  so.draft_max = draft_max;
  so.adaptive = adaptive;
  so.profile = profile;
  so.prefill_chunk = 4;  // chunked prefill, so the drafter sees several calls
  Speculator spec(engine, with_drafter ? &drafter : nullptr,
                  with_drafter ? &host : nullptr, kTapLayers, kStops, so);
  Prompt prompt;
  prompt.ids = c.prompt;
  spec.Prefill(prompt, {});
  s::SamplerState sampler(c.sampling);
  GenerationOptions options;
  options.max_tokens = c.max_tokens;
  options.stop_at_eos = c.stop_at_eos;
  Result r;
  r.generation = spec.Generate(sampler, options, {}, [&](std::int32_t t) {
    r.callbacks.push_back(t);
    return c.cancel_after == 0 || r.callbacks.size() < c.cancel_after;
  });
  r.history = engine.history();
  r.counters = spec.counters();
  r.drafter_length = drafter.history().size();
  r.tap_requests = engine.tap_requests;
  for (const auto& call : engine.calls)
    r.max_append_rows = std::max(r.max_append_rows, call.count);
  if (with_drafter && spec.DraftingEnabled())
    Require(drafter.history() == engine.history(),
            "drafter context differs from the engine's");
  return r;
}

// Independent model of the counters for a greedy run with the always-right or
// always-wrong drafter, from the undrafted token sequence S (pick i is S[i]; if
// the run ended on a stop, pick N = S.size() is the stop).
SpeculationCounters Simulate(const Case& c, Kind kind, std::size_t draft_max,
                             const Result& undrafted) {
  SpeculationCounters k;
  const std::size_t total = undrafted.generation.tokens.size();
  const bool ends_on_stop = undrafted.generation.finish == FinishReason::kStop;
  if (total == 0)
    return k;
  std::size_t a = 0;  // index of the anchor: S[a] is output, not yet appended
  std::size_t length = c.prompt.size();
  while (true) {
    const std::size_t out = a + 1;
    if (out >= c.max_tokens || length >= c.limit)
      return k;
    const std::size_t n = std::min(
        {draft_max, kBlock - 1, c.limit - length - 1, c.max_tokens - out - 1});
    if (n == 0) {
      ++k.steps;
      ++length;
      if (ends_on_stop && a + 1 == total)
        return k;
      ++a;
      continue;
    }
    ++k.rounds;
    if (kind == Kind::kWrong) {
      k.drafted += n;
      ++length;  // only the anchor row survives
      if (ends_on_stop && a + 1 == total)
        return k;
      ++a;
      continue;
    }
    // Always right: drafts are the next n picks, cut after a stop.
    std::size_t drafted = n;
    if (ends_on_stop && total >= a + 1 && total - a <= n)
      drafted = total - a;  // the stop is draft index total - a - 1
    k.drafted += drafted;
    if (ends_on_stop && total - a <= n) {
      k.accepted += drafted - 1;
      return k;
    }
    k.accepted += n;
    length += n + 1;
    a += n + 1;
    if (ends_on_stop && a == total)
      return k;  // the bonus pick is the stop
  }
}

std::string Describe(const Result& r) {
  std::ostringstream out;
  out << "finish " << FinishReasonName(r.generation.finish) << ", "
      << r.generation.tokens.size() << " tokens";
  return out.str();
}

struct Totals {
  std::size_t runs = 0, rounds = 0, drafted = 0, accepted = 0;
  std::size_t stops = 0, contexts = 0, lengths = 0, cancels = 0;
};

void Compare(const Case& c, const Result& want, const Result& got,
             const std::string& label, Totals& totals) {
  Require(got.generation.tokens == want.generation.tokens,
          label + ": tokens differ from the undrafted loop (" + Describe(got) +
              " vs " + Describe(want) + ")");
  Require(got.generation.finish == want.generation.finish,
          label + ": finish reason differs (" + Describe(got) + " vs " +
              Describe(want) + ")");
  Require(got.callbacks == want.callbacks,
          label + ": callback sequence differs");
  Require(got.history == want.history, label + ": engine history differs");
  // Counter identity: the first anchor, then one token per step or round plus
  // its accepted drafts; a final stop pick is not output. (A cancelled run
  // stops between rows, so it is exempt.)
  const auto& k = got.counters;
  if (!want.generation.tokens.empty() &&
      got.generation.finish != FinishReason::kCancelled) {
    const std::size_t expected =
        1 + k.steps + k.rounds + k.accepted -
        (got.generation.finish == FinishReason::kStop ? 1 : 0);
    Require(want.generation.tokens.size() == expected,
            label + ": token count identity broke: " +
                std::to_string(want.generation.tokens.size()) +
                " tokens, steps " + std::to_string(k.steps) + " rounds " +
                std::to_string(k.rounds) + " accepted " +
                std::to_string(k.accepted));
  }
  Require(k.accepted <= k.drafted, label + ": accepted above drafted");
  ++totals.runs;
  totals.rounds += k.rounds;
  totals.drafted += k.drafted;
  totals.accepted += k.accepted;
  switch (got.generation.finish) {
    case FinishReason::kStop:
      ++totals.stops;
      break;
    case FinishReason::kContext:
      ++totals.contexts;
      break;
    case FinishReason::kLength:
      ++totals.lengths;
      break;
    case FinishReason::kCancelled:
      ++totals.cancels;
      break;
  }
  (void)c;
}

void TestMatrix() {
  s::SamplingConfig greedy;
  s::SamplingConfig seeded;
  seeded.temperature = 1.0F;
  seeded.top_k = 8;
  seeded.seed = 1234;
  s::SamplingConfig penalised = seeded;
  penalised.seed = 99;
  penalised.repeat_penalty = 1.3F;

  std::vector<Case> cases;
  for (const auto& [sname, sampling] :
       {std::pair<std::string, s::SamplingConfig>{"greedy", greedy},
        {"seeded", seeded},
        {"penalised", penalised}}) {
    for (const std::size_t max_tokens :
         {std::size_t{1}, std::size_t{2}, std::size_t{9}, std::size_t{48}}) {
      Case c;
      c.name = sname + " max " + std::to_string(max_tokens);
      c.sampling = sampling;
      c.max_tokens = max_tokens;
      cases.push_back(c);
    }
    Case ignore;
    ignore.name = sname + " stop ids ignored";
    ignore.sampling = sampling;
    ignore.stop_at_eos = false;
    ignore.max_tokens = 30;
    cases.push_back(ignore);
    Case tight;
    tight.name = sname + " context 20";
    tight.sampling = sampling;
    tight.limit = 20;  // 6 prompt rows: at most 14 more
    tight.max_tokens = 64;
    cases.push_back(tight);
    Case full;
    full.name = sname + " context at the prompt + 1";
    full.sampling = sampling;
    full.limit = 7;
    full.max_tokens = 64;
    cases.push_back(full);
    Case cancel;
    cancel.name = sname + " cancelled by the callback";
    cancel.sampling = sampling;
    cancel.cancel_after = 5;
    cancel.max_tokens = 64;
    cases.push_back(cancel);
    Case other;
    other.name = sname + " other prompt";
    other.sampling = sampling;
    other.prompt = {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12};
    other.max_tokens = 50;
    cases.push_back(other);
  }

  Totals totals;
  for (const auto& c : cases) {
    const auto want = RunUndrafted(c);
    for (const std::size_t draft_max :
         {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{15}}) {
      for (const Kind kind : {Kind::kRight, Kind::kWrong, Kind::kRandom}) {
        const std::string label = c.name + ", max " +
                                  std::to_string(draft_max) + ", drafter " +
                                  (kind == Kind::kRight   ? "right"
                                   : kind == Kind::kWrong ? "wrong"
                                                          : "random");
        const auto got = RunDrafted(c, kind, draft_max,
                                    7 + static_cast<std::uint32_t>(draft_max));
        Compare(c, want, got, label, totals);
        Require(
            got.max_append_rows <=
                std::max<std::size_t>(4, std::min(draft_max, kBlock - 1) + 1),
            label +
                ": a verification pass is longer than the draft maximum + 1");
        Require(got.drafter_length == got.history.size(),
                label + ": drafter context " +
                    std::to_string(got.drafter_length) + " != engine length " +
                    std::to_string(got.history.size()));
        // Greedy runs: exact counters for the two deterministic drafters.
        if (c.sampling.temperature == 0.0F && c.cancel_after == 0 &&
            kind != Kind::kRandom) {
          const auto sim = Simulate(c, kind, draft_max, want);
          Require(got.counters.rounds == sim.rounds &&
                      got.counters.drafted == sim.drafted &&
                      got.counters.accepted == sim.accepted &&
                      got.counters.steps == sim.steps,
                  label + ": counters rounds/drafted/accepted/steps " +
                      std::to_string(got.counters.rounds) + "/" +
                      std::to_string(got.counters.drafted) + "/" +
                      std::to_string(got.counters.accepted) + "/" +
                      std::to_string(got.counters.steps) +
                      " but the simulation says " + std::to_string(sim.rounds) +
                      "/" + std::to_string(sim.drafted) + "/" +
                      std::to_string(sim.accepted) + "/" +
                      std::to_string(sim.steps));
          if (kind == Kind::kWrong)
            Require(got.counters.accepted == 0,
                    label + ": a wrong drafter was accepted");
        }
      }
    }
  }
  std::cout << "  " << totals.runs
            << " drafted runs equal the undrafted loop: " << totals.lengths
            << " length, " << totals.stops << " stop, " << totals.contexts
            << " context, " << totals.cancels << " cancelled; rounds "
            << totals.rounds << ", drafted " << totals.drafted << ", accepted "
            << totals.accepted << "\n";
  Require(totals.stops > 0 && totals.contexts > 0 && totals.lengths > 0 &&
              totals.cancels > 0,
          "the matrix reached every finish reason");
  Require(totals.accepted > 0 && totals.accepted < totals.drafted,
          "the matrix has accepted and rejected drafts");
}

void TestOff() {
  Case c;
  c.name = "off";
  c.max_tokens = 30;
  const auto want = RunUndrafted(c);
  // Maximum 0: drafting off, no taps requested, single-row appends after the
  // prefill.
  const auto zero = RunDrafted(c, Kind::kRight, 0, 1);
  Require(zero.generation.tokens == want.generation.tokens &&
              zero.history == want.history,
          "draft maximum 0 changes the output");
  Require(zero.counters.rounds == 0 && zero.counters.drafted == 0 &&
              zero.counters.accepted == 0,
          "draft maximum 0 counted a round");
  Require(zero.tap_requests == 0, "draft maximum 0 requested taps");
  Require(zero.max_append_rows <= 4,
          "draft maximum 0 appended more than the prefill chunk");
  // No drafter at all.
  const auto none = RunDrafted(c, Kind::kRight, 4, 1, /*with_drafter=*/false);
  Require(none.generation.tokens == want.generation.tokens &&
              none.history == want.history,
          "no drafter changes the output");
  Require(none.counters.rounds == 0 && none.tap_requests == 0,
          "no drafter drafted");
  // Drafting on: taps are asked for, in the prefill too.
  const auto on = RunDrafted(c, Kind::kRight, 4, 1);
  Require(on.tap_requests > 0 && on.counters.rounds > 0,
          "drafting did not run");
  std::cout << "  drafting off at maximum 0 and without a drafter\n";
}

void TestClampsAndRoom() {
  // The draft length is min(maximum, block size - 1, room, tokens still
  // wanted).
  Case c;
  c.name = "clamps";
  c.max_tokens = 64;
  c.limit = 30;
  c.stop_at_eos = false;  // no early stop: a round of the full block must occur
  const auto want = RunUndrafted(c);
  const auto got = RunDrafted(c, Kind::kRight, 15, 3);
  Require(got.generation.tokens == want.generation.tokens &&
              got.generation.finish == FinishReason::kContext,
          "tight context output");
  Require(got.max_append_rows == kBlock,
          "the widest pass is the block size: " +
              std::to_string(got.max_append_rows));
  Require(got.history.size() == c.limit, "the context ends exactly full");
  std::cout << "  draft length clamped to the block size and the room\n";
}

void TestPrefillOverrides() {
  ScriptedEngine engine(64);
  ScriptedDrafter drafter(Kind::kRight, 1);
  NullHost host;
  SpeculationOptions so;
  so.draft_max = 4;
  so.prefill_chunk = 4;
  Speculator spec(engine, &drafter, &host, kTapLayers, kStops, so);
  Prompt p;
  p.ids = {1, 2, 3, 4, 5, 6, 7 + 1, 9, 10, 11};
  p.rows.push_back({1, std::vector<float>(8, 0.5F)});
  p.rows.push_back({6, std::vector<float>(8, 0.25F)});
  spec.Prefill(p, {});
  Require(engine.Length() == p.ids.size() &&
              drafter.history().size() == p.ids.size() &&
              drafter.history() == p.ids,
          "prefill context");
  Require((engine.override_positions == std::vector<std::size_t>{1, 6}),
          "override positions");
  Require(engine.calls.size() == 3 && engine.calls[0].count == 4 &&
              engine.calls[2].count == 2,
          "prefill chunks of 4");
  // A second prefill starts from scratch on both sides.
  Prompt q;
  q.ids = {20, 21, 22};
  spec.Prefill(q, {});
  Require(engine.history() == q.ids && drafter.history() == q.ids,
          "prefill resets both");
  // Refusals.
  bool threw = false;
  try {
    spec.Prefill(Prompt{}, {});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Require(threw, "an empty prompt is refused");
  threw = false;
  Prompt big;
  big.ids.assign(65, 1);
  try {
    spec.Prefill(big, {});
  } catch (const ContextLimitError&) {
    threw = true;
  }
  Require(threw, "a prompt over the context is refused");
  std::cout << "  prefill chunks, overrides and resets\n";
}

}  // namespace

// M4 (verify): adaptive drafting and the round profile.
void TestAdaptive() {
  s::SamplingConfig seeded;
  seeded.temperature = 1.0F;
  seeded.top_k = 8;
  seeded.seed = 77;
  for (const auto& sampling : {s::SamplingConfig{}, seeded})
    for (const auto kind : {Kind::kRight, Kind::kWrong, Kind::kRandom}) {
      Case c;
      c.name = "adaptive";
      c.sampling = sampling;
      c.max_tokens = 48;
      const auto want = RunUndrafted(c);
      Totals totals;
      RoundProfile profile;
      const auto got = RunDrafted(c, kind, 5, 11, true, true, &profile);
      Compare(c, want, got, "adaptive", totals);
      Require(profile.rounds == got.counters.rounds && !profile.active(),
              "adaptive: one profiled target pass per round");
      std::uint64_t drafted = 0;
      for (std::size_t rows = 2; rows <= RoundProfile::kMaxRows; ++rows)
        drafted += profile.pass_rows[rows] * (rows - 1);
      Require(drafted == got.counters.drafted,
              "adaptive: the profile counts every drafted row");
      if (kind == Kind::kWrong)
        Require(got.counters.drafted <=
                    5 + 3 * (got.counters.rounds ? got.counters.rounds - 1 : 0),
                "adaptive: after a rejected round at most 3 drafts");
    }
  std::cout << "  adaptive drafting and the round profile\n";
}

int main() {
  try {
    TestMatrix();
    TestAdaptive();
    TestOff();
    TestClampsAndRoom();
    TestPrefillOverrides();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
