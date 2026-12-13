// Test of the quantized-model runner's host-free parts (ctest name
// muse_glimmer.gguf_session). Own work (MIT). CPU only; no device, no model
// files: the GGUF files are tiny headers the test writes, the engine and the
// drafters are scripted.
//
//   1. component discovery and the option errors (components.cpp);
//   2. the draft-length rules (draft_options.hpp);
//   3. the speculative step (spec_decoder.cpp) on a scripted engine: output
//      identical to the undrafted loop for an always-right, an always-wrong, a
//      partly right and a random drafter, greedy and seeded sampling, stop ids
//      inside a block, every step budget, the context limit, exact counters,
//      and the drafter's context following every truncation;
//   4. the template-independent parts of the reasoning control are in the
//      tokenizer test (chat-gguf), which needs the model's tokenizer files.
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/generation.hpp"
#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/draft_options.hpp"
#include "muse_glimmer/gguf/spec_decoder.hpp"
#include "muse_glimmer/session.hpp"

namespace {
using namespace muse_glimmer;
namespace fs = std::filesystem;
namespace s = gufo::sampling;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

template<class F>
void RequireThrows(F&& body, const std::string& needle,
                   const std::string& what) {
  try {
    body();
  } catch (const std::exception& error) {
    if (std::string(error.what()).find(needle) == std::string::npos)
      throw std::runtime_error(what + ": message lacks '" + needle +
                               "': " + error.what());
    return;
  }
  throw std::runtime_error(what + ": no error");
}

// ---------------------------------------------------------------------------
// A GGUF writer: metadata and one small F32 tensor.
// ---------------------------------------------------------------------------
struct Kv {
  std::string key;
  std::string text;                  // type 8
  std::optional<std::uint32_t> u32;  // type 4
  std::size_t strings = 0;           // type 9 of strings, `strings` entries
};

void Put(std::string& out, const void* data, std::size_t n) {
  out.append(static_cast<const char*>(data), n);
}
void PutU32(std::string& out, std::uint32_t v) {
  Put(out, &v, 4);
}
void PutU64(std::string& out, std::uint64_t v) {
  Put(out, &v, 8);
}
void PutStr(std::string& out, const std::string& v) {
  PutU64(out, v.size());
  out += v;
}

void WriteGguf(const fs::path& path, const std::vector<Kv>& metadata) {
  std::string out = "GGUF";
  PutU32(out, 3);
  PutU64(out, 1);  // tensors
  PutU64(out, metadata.size());
  for (const auto& kv : metadata) {
    PutStr(out, kv.key);
    if (kv.u32) {
      PutU32(out, 4);
      PutU32(out, *kv.u32);
    } else if (kv.strings) {
      PutU32(out, 9);
      PutU32(out, 8);
      PutU64(out, kv.strings);
      for (std::size_t i = 0; i < kv.strings; ++i)
        PutStr(out, "t" + std::to_string(i));
    } else {
      PutU32(out, 8);
      PutStr(out, kv.text);
    }
  }
  PutStr(out, "token_embd.weight");
  PutU32(out, 1);
  PutU64(out, 8);
  PutU32(out, 0);  // F32
  PutU64(out, 0);  // offset
  while (out.size() % 32)
    out.push_back('\0');
  out.append(32, '\1');
  std::ofstream(path, std::ios::binary) << out;
}

std::vector<Kv> MainMeta(const std::string& arch = "muse-glimmer") {
  std::vector<Kv> meta;
  meta.push_back({"general.architecture", arch, {}, 0});
  meta.push_back({"tokenizer.ggml.tokens", "", {}, 300});
  meta.push_back({"tokenizer.ggml.bos_token_id", "", 1, 0});
  meta.push_back({"tokenizer.ggml.eos_token_id", "", 7, 0});
  meta.push_back({"tokenizer.ggml.eot_token_id", "", 9, 0});
  meta.push_back({"tokenizer.chat_template", "{{ bos_token }}", {}, 0});
  return meta;
}

void Touch(const fs::path& path) {
  std::ofstream(path) << "{}";
}

struct Dir {
  fs::path path;
  explicit Dir(const std::string& name) {
    path = fs::temp_directory_path() /
           ("muse_gguf_session_" + name + "_" + std::to_string(::getpid()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~Dir() { fs::remove_all(path); }
};

void WriteSet(const fs::path& dir, bool drafter, bool projector, bool tokenizer,
              const std::string& main_name = "main.gguf") {
  WriteGguf(dir / main_name, MainMeta());
  if (drafter)
    WriteGguf(dir / "dflash-kquant.gguf",
              {{"general.architecture", "dflash", {}, 0}});
  if (projector)
    WriteGguf(dir / "mmproj-kquant.gguf",
              {{"general.architecture", "clip", {}, 0},
               {"clip.projector_type", "muse-glimmer", {}, 0}});
  if (tokenizer) {
    Touch(dir / "tokenizer.json");
    Touch(dir / "tokenizer_config.json");
  }
}

// The model id follows the file's tensor types, never a fixed Q4 choice.
void TestModelIds() {
  namespace g = gguf;
  const auto id = [](std::size_t q4, std::size_t q5, std::size_t q6) {
    return std::string(g::ModelIdFor({q4, q5, q6}));
  };
  Require(id(410, 8, 0) == "muse-glimmer-30b-ud-q4-k-xl", "Q4_K file is Q4");
  Require(id(0, 104, 150) == g::kModelIdOther,
          "Q5_K file without Q4_K: not a released file, neutral id");
  Require(id(0, 0, 104) == "muse-glimmer-30b-ud-q6-k-xl", "Q6_K file is Q6");
  Require(id(0, 0, 0) == g::kModelIdOther, "no K-quant: neutral id");
}

void TestDiscovery() {
  namespace g = gguf;
  TestModelIds();
  {  // A directory with everything beside the model.
    Dir dir("all");
    WriteSet(dir.path, true, true, true);
    const auto found = g::Discover({dir.path.string(), {}, {}, {}});
    Require(found.model.path.filename() == "main.gguf", "main file found");
    Require(found.model.vocabulary == 300 && found.model.bos_id == 1,
            "vocabulary and BOS read");
    Require((found.model.stop_ids == std::vector<std::int32_t>{7, 9}),
            "eos and eot are the stop ids");
    Require(found.model.chat_template == "{{ bos_token }}", "template read");
    Require(found.model.tensor_bytes == 32 && found.model.tensor_count == 1,
            "tensor bytes counted");
    Require(found.dflash && found.dflash->filename() == "dflash-kquant.gguf",
            "drafter found beside the model");
    Require(found.mmproj && found.mmproj->filename() == "mmproj-kquant.gguf",
            "projector found beside the model");
    Require(found.tokenizer_dir == dir.path,
            "tokenizer found beside the model");
    Require(found.dflash_bytes > 0, "drafter size recorded");
    // --model may name the file itself.
    const auto by_file =
        g::Discover({(dir.path / "main.gguf").string(), {}, {}, {}});
    Require(by_file.dflash.has_value() && by_file.mmproj.has_value(),
            "components are looked up beside a model file too");
    Require(g::ProbeDirectory(dir.path.string()), "directory probe accepts");
  }
  {  // Only the main file: no drafter, no projector, no tokenizer.
    Dir dir("bare");
    WriteSet(dir.path, false, false, false);
    RequireThrows([&] { g::Discover({dir.path.string(), {}, {}, {}}); },
                  "--muse-tokenizer", "missing tokenizer names its option");
    Touch(dir.path / "tokenizer.json");
    Touch(dir.path / "tokenizer_config.json");
    const auto found = g::Discover({dir.path.string(), {}, {}, {}});
    Require(false == found.dflash.has_value() && !found.mmproj.has_value(),
            "no drafter and no projector is not an error");
  }
  {  // Explicit options win and are checked by header, not by name.
    Dir dir("explicit");
    WriteSet(dir.path, true, true, true);
    Dir other("other");
    WriteGguf(other.path / "my-draft.gguf",
              {{"general.architecture", "dflash", {}, 0}});
    Touch(other.path / "tokenizer.json");
    Touch(other.path / "tokenizer_config.json");
    const auto found = g::Discover({dir.path.string(),
                                    (other.path / "my-draft.gguf").string(),
                                    {},
                                    other.path.string()});
    Require(found.dflash->parent_path() == other.path,
            "--muse-dflash wins over the file beside the model");
    Require(found.tokenizer_dir == other.path, "--muse-tokenizer wins");
    RequireThrows(
        [&] {
          g::Discover(
              {dir.path.string(), (dir.path / "main.gguf").string(), {}, {}});
        },
        "is not a DFlash drafter", "--muse-dflash with the main file");
    RequireThrows(
        [&] {
          g::Discover(
              {dir.path.string(), {}, (dir.path / "main.gguf").string(), {}});
        },
        "is not a muse-glimmer vision projector", "--muse-mmproj mismatch");
    RequireThrows(
        [&] {
          g::Discover(
              {dir.path.string(), (dir.path / "nope.gguf").string(), {}, {}});
        },
        "is not a file", "--muse-dflash missing file");
    RequireThrows(
        [&] { g::Discover({dir.path.string(), {}, {}, "/nonexistent-dir"}); },
        "--muse-tokenizer", "--muse-tokenizer without the files");
  }
  {  // Ambiguity and wrong architectures are errors, never guesses.
    Dir dir("ambiguous");
    WriteSet(dir.path, true, false, true, "a.gguf");
    WriteGguf(dir.path / "b.gguf", MainMeta());
    RequireThrows([&] { g::Discover({dir.path.string(), {}, {}, {}}); },
                  "more than one muse-glimmer GGUF", "two main files");
    // Naming one of them resolves it.
    const auto found =
        g::Discover({(dir.path / "b.gguf").string(), {}, {}, {}});
    Require(found.model.path.filename() == "b.gguf", "a named file resolves");

    Dir twin("twin");
    WriteSet(twin.path, true, false, true);
    WriteGguf(twin.path / "second-draft.gguf",
              {{"general.architecture", "dflash", {}, 0}});
    RequireThrows([&] { g::Discover({twin.path.string(), {}, {}, {}}); },
                  "more than one GGUF", "two drafters beside the model");

    Dir wrong("wrong");
    WriteGguf(wrong.path / "llama.gguf", MainMeta("llama"));
    Touch(wrong.path / "tokenizer.json");
    Touch(wrong.path / "tokenizer_config.json");
    RequireThrows([&] { g::Discover({wrong.path.string(), {}, {}, {}}); },
                  "no muse-glimmer GGUF", "a directory without the model");
    Require(!g::ProbeDirectory(wrong.path.string()),
            "directory probe refuses another architecture");
    RequireThrows(
        [&] {
          g::Discover({(wrong.path / "llama.gguf").string(), {}, {}, {}});
        },
        "architecture 'llama'", "a file of another architecture");

    Dir foreign("foreign");
    WriteSet(foreign.path, false, false, true);
    WriteGguf(foreign.path / "mmproj-other.gguf",
              {{"general.architecture", "clip", {}, 0},
               {"clip.projector_type", "qwen3vl", {}, 0}});
    const auto ok = g::Discover({foreign.path.string(), {}, {}, {}});
    Require(!ok.mmproj, "a projector of another model is not picked up");
  }
  {  // A header missing what the runner needs.
    Dir dir("headers");
    auto meta = MainMeta();
    meta.erase(std::remove_if(meta.begin(), meta.end(),
                              [](const Kv& kv) {
                                return kv.key == "tokenizer.chat_template";
                              }),
               meta.end());
    WriteGguf(dir.path / "m.gguf", meta);
    Touch(dir.path / "tokenizer.json");
    Touch(dir.path / "tokenizer_config.json");
    RequireThrows([&] { g::Discover({dir.path.string(), {}, {}, {}}); },
                  "tokenizer.chat_template", "no chat template");
  }
  RequireThrows([] { gguf::Discover({"", {}, {}, {}}); }, "--model",
                "empty --model");
  RequireThrows([] { gguf::Discover({"/nonexistent/model", {}, {}, {}}); },
                "neither a file nor a directory", "missing model path");
}

// ---------------------------------------------------------------------------
// The draft-length rules.
// ---------------------------------------------------------------------------
void TestDraftOptions() {
  using Backend = gufo::ext::TextSpeculativeBackend;
  namespace g = gguf;
  gufo::ext::TextSpeculativeConfig off;  // host: no --speculative
  const auto dflash = [](std::uint32_t max, std::uint32_t min = 1) {
    gufo::ext::TextSpeculativeConfig host;
    host.backend = Backend::kDFlash;
    host.max_draft_tokens = max;
    host.min_draft_tokens = min;
    return host;
  };
  Require(g::ResolveDraft(off, std::nullopt, false, true).max_tokens == 4,
          "a drafter beside the model drafts 4 by default");
  Require(g::ResolveDraft(off, std::nullopt, false, false).max_tokens == 0,
          "no drafter: plain decoding, no error");
  Require(g::ResolveDraft(off, 0, false, true).max_tokens == 0,
          "--muse-draft-max 0 turns drafting off");
  Require(g::ResolveDraft(off, 0, true, false).max_tokens == 0,
          "--muse-draft-max 0 needs no drafter");
  Require(g::ResolveDraft(off, 15, false, true).max_tokens == 15 &&
              g::ResolveDraft(off, 1, false, true).max_tokens == 1,
          "--muse-draft-max 1..15");
  RequireThrows([&] { g::ResolveDraft(off, 16, false, true); }, "0 and 15",
                "--muse-draft-max 16");
  RequireThrows([&] { g::ResolveDraft(off, -1, false, true); }, "0 and 15",
                "--muse-draft-max -1");
  RequireThrows([&] { g::ResolveDraft(off, 8, false, false); }, "--muse-dflash",
                "explicit draft length without a drafter");
  RequireThrows([&] { g::ResolveDraft(off, std::nullopt, true, false); },
                "--muse-dflash", "explicit drafter that is missing");
  // The host's dflash2 backend: its max_draft_tokens, clamped to 15.
  Require(g::ResolveDraft(dflash(4), std::nullopt, false, true).max_tokens == 4,
          "host backend with the provider default");
  Require(g::ResolveDraft(dflash(7), std::nullopt, false, true).max_tokens == 7,
          "host max_draft_tokens is honoured");
  Require(
      g::ResolveDraft(dflash(31), std::nullopt, false, true).max_tokens == 15,
      "host max_draft_tokens is clamped to 15");
  Require(g::ResolveDraft(dflash(7), 3, false, true).max_tokens == 3,
          "--muse-draft-max wins over the host");
  RequireThrows([&] { g::ResolveDraft(dflash(4), std::nullopt, false, false); },
                "drafting needs", "the host asks for DFlash without a drafter");
  RequireThrows(
      [&] { g::ResolveDraft(dflash(4, 2), std::nullopt, false, true); },
      "--min-draft-tokens 1", "min-draft-tokens other than 1");
  for (const auto backend : {Backend::kMtp, Backend::kDSpark}) {
    gufo::ext::TextSpeculativeConfig host;
    host.backend = backend;
    RequireThrows([&] { g::ResolveDraft(host, std::nullopt, false, true); },
                  "only a DFlash drafter", "another backend");
  }
}

// ---------------------------------------------------------------------------
// The speculative step on a scripted engine.
// ---------------------------------------------------------------------------
constexpr std::size_t kVocab = 300;
constexpr std::int32_t kStopA = 7, kStopB = 9;

// The model: the logits after a row depend on the row's token and absolute
// position only, with two competitors so that sampling has something to draw.
void RowLogits(std::int32_t token, std::size_t position,
               const std::map<std::size_t, std::int32_t>& script,
               std::vector<float>& out) {
  out.assign(kVocab, 0.0F);
  const auto best =
      static_cast<std::int32_t>((token * 31 + position) % 50) + 20;
  const auto second =
      static_cast<std::int32_t>((token * 17 + position * 3) % 50) + 20;
  out[static_cast<std::size_t>(best)] = 10.0F;
  if (second != best)
    out[static_cast<std::size_t>(second)] = 9.4F;
  const auto it = script.find(position + 1);  // keyed by the next length
  if (it != script.end()) {
    std::fill(out.begin(), out.end(), 0.0F);
    out[static_cast<std::size_t>(it->second)] = 10.0F;
  }
}

class ScriptEngine final : public Engine {
public:
  explicit ScriptEngine(std::size_t limit) : limit_(limit) {}
  void Reset() override {
    ids_.clear();
    rows_.clear();
    valid_ = false;
  }
  void Append(std::span<const std::int32_t> ids, const AppendOptions& options,
              TapOutput* taps) override {
    if (ids_.size() + ids.size() > limit_)
      throw std::length_error("script engine context");
    Require(options.taps.Any() == (taps != nullptr), "taps come with a sink");
    rows_.clear();
    for (const auto id : ids) {
      std::vector<float> logits;
      RowLogits(id, ids_.size(), script, logits);
      rows_.push_back(std::move(logits));
      ids_.push_back(id);
    }
    valid_ = true;
    if (taps) {
      Require(options.taps.rows == TapRows::kAll, "taps of all rows");
      taps->rows = ids.size();
      taps->hidden = 4;
      taps->layers.clear();
      for (std::size_t l = 0; l < kLayerCount; ++l)
        if (options.taps.Wants(l))
          taps->layers.push_back({l, std::vector<float>(ids.size() * 4, 1.0F)});
    }
    ++appends;
    rows_appended += ids.size();
  }
  void Truncate(std::size_t n) override {
    Require(n <= ids_.size(), "truncate beyond the engine");
    ids_.resize(n);
    valid_ = false;  // logits of dropped positions are gone
    ++truncates;
  }
  std::vector<float> LastLogits() override {
    Require(valid_ && !rows_.empty(), "logits without a valid last append");
    return rows_.back();
  }
  std::vector<float> AllLogits() override {
    Require(valid_, "all-logits without a valid last append");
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

  std::map<std::size_t, std::int32_t> script;
  std::size_t appends = 0, rows_appended = 0, truncates = 0;

private:
  std::size_t limit_;
  std::vector<std::int32_t> ids_;
  std::vector<std::vector<float>> rows_;
  bool valid_ = false;
};

// The token the greedy model picks after (token, position): the drafter's
// oracle.
std::int32_t Greedy(std::int32_t token, std::size_t position,
                    const std::map<std::size_t, std::int32_t>& script) {
  std::vector<float> logits;
  RowLogits(token, position, script, logits);
  return static_cast<std::int32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

enum class Mode { kRight, kWrong, kPartial, kRandom };

class ScriptDrafter final : public gguf::DraftSource {
public:
  ScriptDrafter(Mode mode, const ScriptEngine& engine, std::uint32_t block)
      : mode_(mode), engine_(engine), block_(block), rng_(1234) {}
  std::uint64_t WantedLayers() const override {
    return (1ULL << 1) | (1ULL << 13) | (1ULL << 25) | (1ULL << 37) |
           (1ULL << 49);
  }
  void OnRows(std::size_t first_position, const TapOutput& taps) override {
    Require(first_position == rows_, "rows arrive at the end of the context");
    Require(taps.layers.size() == 5 && taps.rows > 0, "five tap layers");
    rows_ += taps.rows;
  }
  void OnTruncate(std::size_t n) override {
    Require(n <= rows_, "truncate within the context");
    rows_ = n;
  }
  std::uint32_t MaxProposals() const override { return block_ - 1; }
  std::vector<std::int32_t> Propose(std::int32_t anchor, std::size_t position,
                                    std::size_t n) override {
    Require(rows_ == position,
            "the drafter's context ends where the anchor sits");
    ++proposals;
    std::vector<std::int32_t> out;
    std::int32_t token = anchor;
    for (std::size_t i = 0; i < n; ++i) {
      const auto truth = Greedy(token, position + i, engine_.script);
      std::int32_t pick = truth;
      switch (mode_) {
        case Mode::kRight:
          break;
        case Mode::kWrong:
          pick = truth == 250 ? 251 : 250;
          break;
        case Mode::kPartial:
          if (i >= 2)
            pick = truth == 250 ? 251 : 250;
          break;
        case Mode::kRandom:
          pick = static_cast<std::int32_t>(rng_() % 50) + 20;
          break;
      }
      out.push_back(pick);
      token = pick;
    }
    return out;
  }
  std::size_t rows() const { return rows_; }
  std::size_t proposals = 0;

private:
  Mode mode_;
  const ScriptEngine& engine_;
  std::uint32_t block_;
  std::mt19937 rng_;
  std::size_t rows_ = 0;
};

Prompt PromptOf(std::initializer_list<std::int32_t> ids) {
  Prompt prompt;
  prompt.ids.assign(ids);
  return prompt;
}

s::SamplingConfig Config(bool sample) {
  s::SamplingConfig config;
  if (sample) {
    config.temperature = 0.9F;
    config.top_k = 8;
    config.seed = 4242;
  }
  return config;
}

struct Run {
  std::vector<std::int32_t> tokens;
  FinishReason finish = FinishReason::kLength;
  std::size_t rounds = 0, drafted = 0, accepted = 0, steps = 0;
};

// The undrafted loop of 0.1.0.
Run Undrafted(const std::map<std::size_t, std::int32_t>& script,
              std::size_t limit, const Prompt& prompt, std::size_t max_tokens,
              bool sample, bool stop_at_eos = true) {
  ScriptEngine engine(limit);
  engine.script = script;
  Session session(engine, {kStopA, kStopB});
  session.Prefill(prompt, {});
  auto sampler = s::SamplerState(Config(sample));
  GenerationOptions options;
  options.max_tokens = max_tokens;
  options.valid_vocab = kVocab;
  options.stop_at_eos = stop_at_eos;
  const auto result = Generate(session, sampler, options, {}, {});
  Run run;
  run.tokens = result.tokens;
  run.finish = result.finish;
  return run;
}

// The speculative loop as the host drives it: DecodeStep until a stop or the
// token budget, accepting every published token on its own sampler.
Run Drafted(const std::map<std::size_t, std::int32_t>& script,
            std::size_t limit, const Prompt& prompt, std::size_t max_tokens,
            bool sample, Mode mode, std::size_t draft_max,
            std::size_t step_budget, bool stop_at_eos = true) {
  ScriptEngine engine(limit);
  engine.script = script;
  Session session(engine, {kStopA, kStopB});
  ScriptDrafter drafter(mode, engine, 16);
  session.SetObserver(&drafter);
  gguf::SpecDecoder decoder(session, &drafter,
                            gguf::StepConfig{draft_max, kVocab, stop_at_eos});
  session.Prefill(prompt, {});
  Require(drafter.rows() == prompt.ids.size(),
          "the drafter saw every prompt row");
  auto sampler = s::SamplerState(Config(sample));
  Run run;
  while (true) {
    if (run.tokens.size() >= max_tokens) {
      run.finish = FinishReason::kLength;
      break;
    }
    const auto budget = std::min(step_budget, max_tokens - run.tokens.size());
    gguf::StepOutput out;
    try {
      out = decoder.Step(budget, sampler, {});
    } catch (const ContextLimitError&) {
      run.finish = FinishReason::kContext;
      break;
    }
    ++run.steps;
    Require(out.selections.size() <= budget, "a step respects its budget");
    Require(!out.selections.empty() || out.stop, "a step publishes or stops");
    for (const auto& pick : out.selections) {
      Require(!pick.stop, "no stop among the published tokens");
      sampler.Accept(static_cast<s::TokenId>(pick.token));
      run.tokens.push_back(pick.token);
    }
    run.rounds += out.draft_rounds;
    run.drafted += out.draft_tokens;
    run.accepted += out.draft_accepted_tokens;
    Require(out.draft_accepted_tokens <= out.draft_tokens,
            "accepted <= drafted");
    // The engine holds every published token but the pending one; the
    // drafter's context is exactly the engine's.
    Require(drafter.rows() == engine.Length(),
            "the drafter's context follows the engine");
    Require(decoder.PublishedLength() == prompt.ids.size() + run.tokens.size(),
            "the published length counts the pending token");
    if (out.stop) {
      run.finish = FinishReason::kStop;
      break;
    }
  }
  return run;
}

void SameRun(const Run& a, const Run& b, const std::string& what) {
  Require(a.tokens == b.tokens, what + ": tokens differ");
  Require(a.finish == b.finish, what + ": finish reason differs");
}

void TestSpeculation() {
  const std::map<std::size_t, std::int32_t> none;
  const auto prompt = PromptOf({1, 20, 21, 22, 23});
  constexpr std::size_t kTokens = 40;
  for (const bool sample : {false, true}) {
    const auto reference = Undrafted(none, 256, prompt, kTokens, sample);
    Require(reference.tokens.size() == kTokens, "reference ran to the limit");
    for (const auto mode :
         {Mode::kRight, Mode::kWrong, Mode::kPartial, Mode::kRandom}) {
      for (const std::size_t draft_max :
           {std::size_t{1}, std::size_t{4}, std::size_t{15}}) {
        for (const std::size_t budget :
             {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5},
              std::size_t{64}}) {
          const auto run = Drafted(none, 256, prompt, kTokens, sample, mode,
                                   draft_max, budget);
          SameRun(run, reference,
                  "mode " + std::to_string(static_cast<int>(mode)) + " max " +
                      std::to_string(draft_max) + " budget " +
                      std::to_string(budget) +
                      (sample ? " sampled" : " greedy"));
        }
      }
    }
    // Draft off through the same decoder (draft_max 0) is the same loop too.
    SameRun(Drafted(none, 256, prompt, kTokens, sample, Mode::kRight, 0, 7),
            reference, "draft maximum 0");
  }

  {  // Counters are exact for a drafter that is always right, greedy.
    const auto run =
        Drafted(none, 256, prompt, kTokens, false, Mode::kRight, 4, 64);
    Require(run.accepted == run.drafted && run.drafted > 0,
            "an always-right drafter is always accepted");
    // Each step publishes 1 (first only) + 5 tokens; rounds = steps.
    Require(run.rounds >= 1 && run.drafted <= run.rounds * 4,
            "drafted tokens are bounded by rounds x maximum");
    const auto wrong =
        Drafted(none, 256, prompt, kTokens, false, Mode::kWrong, 4, 64);
    Require(wrong.accepted == 0 && wrong.drafted > 0,
            "an always-wrong drafter is never accepted");
    Require(run.steps < wrong.steps,
            "accepted drafts need fewer steps than rejected ones");
    // Partly right: the first two of each round are accepted, then a miss.
    const auto partial =
        Drafted(none, 256, prompt, kTokens, false, Mode::kPartial, 4, 64);
    Require(partial.accepted > 0 && partial.accepted < partial.drafted,
            "a partly right drafter is partly accepted");
  }

  {  // A stop id inside a block ends the request at the right token.
    for (const auto stop : {kStopA, kStopB}) {
      for (const std::size_t at :
           {std::size_t{6}, std::size_t{7}, std::size_t{9}, std::size_t{12}}) {
        std::map<std::size_t, std::int32_t> script;
        script[at] = stop;  // the model picks `stop` after (length at - 1) rows
        const auto reference = Undrafted(script, 256, prompt, 64, false);
        Require(reference.finish == FinishReason::kStop,
                "reference stops at the scripted id");
        for (const auto mode : {Mode::kRight, Mode::kWrong, Mode::kPartial}) {
          for (const std::size_t budget : {std::size_t{2}, std::size_t{64}}) {
            const auto run =
                Drafted(script, 256, prompt, 64, false, mode, 15, budget);
            SameRun(run, reference, "stop at " + std::to_string(at));
          }
        }
        // stop_at_eos off: the stop id is an ordinary token.
        const auto plain = Undrafted(script, 256, prompt, 20, false, false);
        const auto drafted_plain =
            Drafted(script, 256, prompt, 20, false, Mode::kRight, 8, 64, false);
        SameRun(drafted_plain, plain, "ignored stop at " + std::to_string(at));
      }
    }
  }

  {  // The context limit: the same tokens, then the same refusal.
    // Prompt 5 + room for 11 more rows.
    const auto reference = Undrafted(none, 16, prompt, 64, false);
    Require(reference.finish == FinishReason::kContext,
            "reference reaches the context limit");
    for (const auto mode : {Mode::kRight, Mode::kWrong}) {
      for (const std::size_t budget : {std::size_t{3}, std::size_t{64}}) {
        const auto run = Drafted(none, 16, prompt, 64, false, mode, 15, budget);
        Require(run.finish == FinishReason::kContext,
                "drafted run reaches the context limit");
        // The drafted loop publishes one token more than the undrafted one: it
        // samples a token from the last row before it can know the context is
        // full. Everything the undrafted loop produced is a prefix.
        Require(run.tokens.size() >= reference.tokens.size() &&
                    std::equal(reference.tokens.begin(), reference.tokens.end(),
                               run.tokens.begin()),
                "the undrafted output is a prefix of the drafted output");
        Require(run.tokens.size() <= reference.tokens.size() + 1,
                "at most one token beyond the undrafted loop");
      }
    }
    // A prompt that does not fit is refused by the session as before.
    ScriptEngine engine(4);
    Session session(engine, {kStopA});
    RequireThrows([&] { session.Prefill(prompt, {}); }, "does not fit",
                  "a prompt over the limit");
  }

  {  // Direct checks of one step.
    ScriptEngine engine(256);
    Session session(engine, {kStopA, kStopB});
    ScriptDrafter drafter(Mode::kRight, engine, 16);
    session.SetObserver(&drafter);
    gguf::SpecDecoder decoder(session, &drafter,
                              gguf::StepConfig{4, kVocab, true});
    session.Prefill(prompt, {});
    auto sampler = s::SamplerState(Config(false));
    // A budget of one publishes the first token and leaves it pending without
    // any engine work.
    const auto appends = engine.appends;
    auto out = decoder.Step(1, sampler, {});
    Require(out.selections.size() == 1 && decoder.HasPending() &&
                engine.appends == appends && out.draft_rounds == 0,
            "a budget of one only publishes the pending token");
    // The next step drafts: 4 proposals, all right, 5 more tokens (4 accepted
    // plus the bonus) -- but the budget caps it at 3.
    out = decoder.Step(3, sampler, {});
    Require(out.selections.size() == 3 && out.draft_rounds == 1 &&
                out.draft_tokens == 2 && out.draft_accepted_tokens == 2,
            "the block shrinks to fit the budget");
    // Consume restores the frontier for the plain path.
    decoder.Consume({});
    Require(!decoder.HasPending() && session.HasFrontier(),
            "consume appends the pending token");
    Require(session.Length() == decoder.PublishedLength(),
            "nothing pending after consume");
    // A prefill resets the pending state through the runner; the decoder's own
    // Reset does the same.
    out = decoder.Step(1, sampler, {});
    decoder.Reset();
    Require(!decoder.HasPending(), "reset forgets the pending token");
    RequireThrows([&] { decoder.Step(0, sampler, {}); }, "no tokens",
                  "a step of no tokens");
  }
  {  // Cancellation between rounds leaves no pending token behind.
    ScriptEngine engine(256);
    Session session(engine, {kStopA, kStopB});
    ScriptDrafter drafter(Mode::kRight, engine, 16);
    session.SetObserver(&drafter);
    gguf::SpecDecoder decoder(session, &drafter,
                              gguf::StepConfig{4, kVocab, true});
    session.Prefill(prompt, {});
    auto sampler = s::SamplerState(Config(false));
    auto first = decoder.Step(1, sampler, {});
    (void)first;
    bool refused = false;
    try {
      (void)decoder.Step(8, sampler, [] { return true; });
    } catch (const CancelledError&) {
      refused = true;
    }
    Require(refused && !decoder.HasPending(),
            "a cancelled step throws and forgets its pending token");
  }
}

// The session's block append: engine failures reset it, order is checked.
void TestSessionBlocks() {
  ScriptEngine engine(12);
  Session session(engine, {kStopA});
  RequireThrows(
      [&] {
        const std::int32_t ids[1] = {3};
        (void)session.AppendBlock(ids, {});
      },
      "without a prompt", "block before a prompt");
  session.Prefill(PromptOf({1, 2, 3}), {});
  const std::int32_t block[3] = {4, 5, 6};
  const auto logits = session.AppendBlock(block, {});
  Require(logits.size() == 3 * kVocab && session.Length() == 6 &&
              session.HasFrontier(),
          "a block returns every row's logits");
  session.TruncateTo(4);
  Require(
      session.Length() == 4 && !session.HasFrontier() && engine.Length() == 4,
      "truncation keeps the first rows and loses the frontier");
  RequireThrows([&] { session.TruncateTo(9); }, "beyond", "truncate past end");
  const std::int32_t too_many[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  RequireThrows([&] { (void)session.AppendBlock(too_many, {}); }, "full",
                "a block over the context limit");
  Require(session.Length() == 4, "a refused block changes nothing");
}

}  // namespace

int main() {
  try {
    TestDiscovery();
    TestDraftOptions();
    TestSpeculation();
    TestSessionBlocks();
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gguf_session FAILED: " << error.what() << "\n";
    return 1;
  }
  std::cout << "muse_glimmer.gguf_session passed\n";
  return 0;
}
