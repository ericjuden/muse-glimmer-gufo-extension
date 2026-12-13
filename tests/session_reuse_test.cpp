// SPDX-License-Identifier: MIT
// muse_glimmer.session_reuse (own work): prefix reuse by content, on the tiny
// K-quant GGUF with the FP32 reference engine (test only), the way the runner
// uses it. Gate R-1 of the quant-2 plan, CPU half:
//
//   a conversation's turn 2 prefilled on a session that still holds turn 1
//   (and the tokens the model generated for it) gives the same ids and the
//   bits of the same first-token logits as a fresh session given turn 2
//   directly; with the reference drafter (the tiny DFlash file) and the
//   speculative step the ids are equal as well, and equal to the undrafted
//   ids.
//
//   session_reuse_test <tiny fixture directory> <tiny_dflash fixture directory>
//
// Turn 1 is a 56-token prompt, decoded for 12 tokens; turn 2 is turn 1, the
// generated tokens and a 9-token suffix (the "tool result"). Further cases:
// a turn 2 with no suffix, a turn that diverges inside turn 1, and a prompt
// that shares nothing. The reused session prefills in chunks of 7 and the
// fresh one in chunks of 1024, so the comparison also covers the chunking.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/dflash_reference.hpp"
#include "muse_glimmer/generation.hpp"
#include "muse_glimmer/gguf/spec_decoder.hpp"
#include "muse_glimmer/reference_gguf.hpp"
#include "muse_glimmer/session.hpp"

namespace {
using namespace muse_glimmer;
namespace fs = std::filesystem;
namespace s = gufo::sampling;

constexpr std::size_t kVocab = 512;
constexpr std::size_t kReusedChunk = 7;
constexpr std::size_t kGen = 12;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<std::int32_t> Ids(std::size_t first, std::size_t count) {
  std::vector<std::int32_t> ids;
  for (std::size_t i = first; i < first + count; ++i)
    ids.push_back(static_cast<std::int32_t>(8 + (i * 37 + 11) % 480));
  return ids;
}

std::vector<std::int32_t> Join(std::vector<std::int32_t> a,
                               const std::vector<std::int32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

Prompt PromptOf(const std::vector<std::int32_t>& ids) {
  Prompt prompt;
  prompt.ids = ids;
  return prompt;
}

s::SamplingConfig Greedy() { return s::SamplingConfig{}; }

// The drafter as the runner wires it (runner_seams.cpp DrafterSource), on the
// test-only FP32 reference drafter and the reference engine as DraftHost.
class RefDrafter final : public gguf::DraftSource {
public:
  RefDrafter(const DflashFiles& files, std::size_t context, DraftHost& host)
      : drafter_(files, context), host_(host), taps_(files.config().TapLayers()),
        block_(files.config().block_size) {}
  std::uint64_t WantedLayers() const override {
    std::uint64_t mask = 0;
    for (const auto layer : taps_)
      mask |= std::uint64_t{1} << layer;
    return mask;
  }
  void OnRows(std::size_t first_position, const TapOutput& taps) override {
    const std::size_t hidden = taps.hidden, rows = taps.rows, k = taps_.size();
    Require(taps.layers.size() == k, "drafter taps: layer count");
    std::vector<float> packed(rows * k * hidden);
    for (std::size_t l = 0; l < k; ++l)
      for (std::size_t r = 0; r < rows; ++r)
        std::copy_n(taps.layers[l].values.data() + r * hidden, hidden,
                    packed.data() + (r * k + l) * hidden);
    drafter_.AppendContext(packed, static_cast<std::uint32_t>(first_position));
  }
  void OnTruncate(std::size_t n) override {
    drafter_.Truncate(static_cast<std::uint32_t>(n));
  }
  std::uint32_t MaxProposals() const override {
    return static_cast<std::uint32_t>(block_ - 1);
  }
  std::vector<std::int32_t> Propose(std::int32_t anchor, std::size_t position,
                                    std::size_t n) override {
    return drafter_.Propose(anchor, static_cast<std::uint32_t>(position),
                            static_cast<std::uint32_t>(n), host_);
  }
  std::size_t ContextLength() const { return drafter_.ContextLength(); }

private:
  DflashReference drafter_;
  DraftHost& host_;
  std::vector<std::uint32_t> taps_;
  std::size_t block_;
};

DflashConfig TinyDraftConfig() {
  DflashConfig c;
  c.blocks = 2;
  c.hidden = 256;
  c.ffn = 512;
  c.heads = 2;
  c.kv_heads = 1;
  c.head_dim = 128;
  c.block_size = 4;
  c.sliding_window = 8;
  c.mask_token_id = 7;
  c.target_layers = {2, 6};
  c.tensor_count = 25;
  return c;
}

// One conversation on one engine: the plain loop or the speculative one.
struct Conversation {
  Conversation(const fs::path& gguf, const DflashFiles* draft_files,
               std::size_t chunk)
      : engine(LoadGgufReference(gguf)), session(*engine, {}, chunk) {
    if (draft_files) {
      drafter = std::make_unique<RefDrafter>(*draft_files,
                                             engine->ContextLimit(), *engine);
      session.SetObserver(drafter.get());
      decoder = std::make_unique<gguf::SpecDecoder>(
          session, drafter.get(),
          gguf::StepConfig{3, kVocab, /*stop_at_eos=*/false});
    }
  }

  // Prefill, then decode `count` greedy tokens. Returns the first-token
  // logits (before any decode) and the generated ids.
  struct Turn {
    PrefillStats stats;
    std::vector<float> first_logits;
    std::vector<std::int32_t> generated;
  };
  Turn Run(const std::vector<std::int32_t>& prompt, std::size_t count) {
    Turn turn;
    if (decoder)
      decoder->Reset();  // a new prompt: no pending token survives
    turn.stats = session.Prefill(PromptOf(prompt), {});
    turn.first_logits = session.Logits();
    auto sampler = s::SamplerState(Greedy());
    if (!decoder) {
      GenerationOptions options;
      options.max_tokens = count;
      options.valid_vocab = kVocab;
      options.stop_at_eos = false;
      turn.generated = Generate(session, sampler, options, {}, {}).tokens;
    } else {
      while (turn.generated.size() < count) {
        const auto out = decoder->Step(count - turn.generated.size(), sampler, {});
        Require(!out.stop, "no stop ids in this test");
        for (const auto& pick : out.selections) {
          sampler.Accept(static_cast<s::TokenId>(pick.token));
          turn.generated.push_back(pick.token);
        }
        Require(drafter->ContextLength() == engine->Length(),
                "the drafter's context follows the engine");
      }
    }
    return turn;
  }

  std::unique_ptr<ReferenceEngine> engine;
  Session session;
  std::unique_ptr<RefDrafter> drafter;
  std::unique_ptr<gguf::SpecDecoder> decoder;
};

// Turn 1 on a fresh conversation, then `turn2` on the same one (reused), and
// `turn2` on another fresh conversation. Equal ids, equal first-token bits.
// `expect_reused` is the number of positions the second prefill must keep
// (SIZE_MAX: do not check the exact figure, only the lower bound).
void Compare(const std::string& label, const fs::path& gguf,
             const DflashFiles* draft_files,
             const std::vector<std::int32_t>& turn1,
             const std::function<std::vector<std::int32_t>(
                 const std::vector<std::int32_t>& generated)>& make_turn2,
             std::size_t min_reused, std::size_t max_reused,
             std::vector<std::int32_t>* ids_out = nullptr) {
  Conversation reused(gguf, draft_files, kReusedChunk);
  const auto first = reused.Run(turn1, kGen);
  Require(first.stats.reused == 0, label + ": turn 1 starts cold");
  const auto turn2 = make_turn2(first.generated);
  const auto second = reused.Run(turn2, kGen);

  Conversation fresh(gguf, draft_files, Session::kDefaultPrefillChunk);
  const auto direct = fresh.Run(turn2, kGen);
  Require(direct.stats.reused == 0, label + ": the fresh session is cold");

  Require(second.stats.reused + second.stats.appended == turn2.size(),
          label + ": reused + appended is the prompt");
  Require(second.stats.reused >= min_reused && second.stats.reused <= max_reused,
          label + ": reused " + std::to_string(second.stats.reused) +
              " outside [" + std::to_string(min_reused) + ", " +
              std::to_string(max_reused) + "]");
  Require(SameBits(second.first_logits, direct.first_logits),
          label + ": first-token logits differ in bits");
  Require(second.generated == direct.generated,
          label + ": ids of the reused turn differ from the fresh turn");
  std::cout << label << ": reused " << second.stats.reused << " of "
            << turn2.size() << " positions, appended " << second.stats.appended
            << ", logits and " << kGen << " ids equal\n";
  if (ids_out)
    *ids_out = second.generated;
}

void Scenarios(const std::string& tag, const fs::path& gguf,
               const DflashFiles* draft_files,
               std::vector<std::int32_t>* turn2_ids) {
  const auto turn1 = Ids(0, 56);
  const auto suffix = Ids(900, 9);
  // Turn 2 = turn 1 + generated + suffix. Generation does not advance the
  // last token (or, drafted, holds it pending): the engine holds all of turn 1
  // and the generated tokens but one, so the reuse is at least that.
  Compare(tag + " turn2 after turn1", gguf, draft_files, turn1,
          [&](const auto& generated) { return Join(Join(turn1, generated), suffix); },
          turn1.size() + kGen - 1, turn1.size() + kGen, turn2_ids);
  // No suffix: the last token is always recomputed.
  Compare(tag + " turn2 without suffix", gguf, draft_files, turn1,
          [&](const auto& generated) { return Join(turn1, generated); },
          turn1.size() + kGen - 2, turn1.size() + kGen - 1);
  // The second turn changes a token inside the first one's prompt.
  Compare(tag + " turn2 diverging at 30", gguf, draft_files, turn1,
          [&](const auto& generated) {
            auto changed = Join(turn1, generated);
            changed[30] = (changed[30] + 5) % 480 + 8;
            return Join(changed, suffix);
          },
          30, 30);
  // Nothing shared: a cold prefill on a used session.
  Compare(tag + " unrelated prompt", gguf, draft_files, turn1,
          [&](const auto&) { return Ids(300, 40); }, 0, 0);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3) {
      std::cerr << "usage: session_reuse_test <tiny fixture dir> <tiny_dflash dir>\n";
      return 2;
    }
    const fs::path gguf = fs::path(argv[1]) / "tiny_q4.gguf";
    std::string error;
    const auto draft_files = DflashFiles::OpenWithExpectation(
        fs::path(argv[2]) / "tiny_dflash.gguf", TinyDraftConfig(), &error);
    Require(draft_files != nullptr, "tiny drafter file: " + error);

    std::vector<std::int32_t> plain_ids, drafted_ids;
    Scenarios("plain", gguf, nullptr, &plain_ids);
    Scenarios("drafted", gguf, draft_files.get(), &drafted_ids);
    Require(plain_ids == drafted_ids,
            "drafted ids of the reused turn equal the undrafted ids");
    std::cout << "drafted ids equal undrafted ids on the reused turn\n";
    std::cout << "muse_glimmer.session_reuse: ok\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "muse_glimmer.session_reuse: FAIL: " << failure.what() << "\n";
    return 1;
  }
}
