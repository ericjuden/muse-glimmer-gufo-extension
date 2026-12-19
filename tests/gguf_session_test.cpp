// Test of the quantized-model runner's host-free parts (ctest name
// muse_glimmer.gguf_session). Own work (MIT). CPU only; no device, no model
// files: the GGUF files are tiny headers the test writes, the engine and the
// drafters are scripted.
//
//   1. flat and Gufo-installed layouts and option errors (components.cpp);
//   2. the draft-length rules (draft_options.hpp);
//   3. the speculative step (spec_decoder.cpp) on a scripted engine: output
//      identical to the undrafted loop for an always-right, an always-wrong, a
//      partly right and a random drafter, greedy and seeded sampling, stop ids
//      inside a block, every step budget, the context limit, exact counters,
//      and the drafter's context following every truncation;
//   4. the template-independent parts of the reasoning control are in the
//      tokenizer test (chat-gguf), which needs the model's tokenizer files;
//   5. package M4 (verify): the served drafter seam (gguf/drafter_source.hpp)
//      over a recording drafter (the same output; short appends held until
//      the next Propose so the drafter never computes a rejected row; every
//      context row at its position), --muse-draft-adaptive (the same output,
//      each round within min(max, 2a + 3)), and the round profile (one
//      target pass per drafted round, counted by rows).
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/draft/drafter.hpp"
#include "muse_glimmer/draft/verification.hpp"
#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/generation.hpp"
#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/draft_options.hpp"
#include "muse_glimmer/gguf/drafter_source.hpp"
#include "muse_glimmer/gguf/round_profile.hpp"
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

void WriteGguf(const fs::path& path, const std::vector<Kv>& metadata,
               bool q8 = false) {
  std::string out = "GGUF";
  PutU32(out, 3);
  PutU64(out, q8 ? 731 : 1);  // tensors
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
  std::size_t size = 0;
  for (int i = 0; i < (q8 ? 731 : 1); ++i) {
    const bool quant = q8 && i < 418;
    PutStr(out, i ? "weight." + std::to_string(i) : "token_embd.weight");
    PutU32(out, 1);
    PutU64(out, quant ? 32 : 8);
    PutU32(out, quant ? 8 : 0);  // Q8_0 or F32
    PutU64(out, size);
    size += quant ? 64 : 32;
  }
  while (out.size() % 32)
    out.push_back('\0');
  out.append(size, '\1');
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
  Require(id(0, 104, 150) == "muse-glimmer-30b-gguf",
          "Q5_K file (not released): neutral id");
  Require(id(0, 0, 104) == "muse-glimmer-30b-ud-q6-k-xl", "Q6_K file is Q6");
  Require(id(0, 0, 0) == g::kModelIdOther, "no K-quant: neutral id");
  constexpr auto name = "Muse-Glimmer-1.5-30B";
  Require(g::ModelIdFor15({418}, 731, "Muse Glimmer 1.5 30B INT4 (Q4_K)") ==
              g::kModelId15,
          "Meta Q4");
  Require(g::ModelIdFor15({418}, 731, name) == g::kModelId15UD, "Unsloth Q4");
  Require(g::ModelIdFor15({0, 0, 0, 418}, 731, name) == g::kModelId15Q8,
          "Unsloth Q8");
  Require(g::ModelIdFor15({418}, 731, "unknown") == g::kModelIdOther &&
              g::ModelIdFor15({417, 1}, 731, name) == g::kModelIdOther &&
              g::ModelIdFor15({418}, 730, name) == g::kModelIdOther,
          "unrecognized 1.5 file");
}

void TestDiscovery() {
  namespace g = gguf;
  TestModelIds();
  {
    Dir dir("version");
    WriteSet(dir.path, false, true, true);
    auto meta = MainMeta();
    meta.push_back({"muse-glimmer.context_length", "", 1048576, 0});
    WriteGguf(dir.path / "main.gguf", meta);
    const auto discover = [&] {
      return g::Discover({dir.path.string(), {}, {}, {}});
    };
    RequireThrows(discover, "projector version", "1.0 projector with 1.5");
    WriteGguf(dir.path / "mmproj-kquant.gguf",
              {{"general.architecture", "clip", {}, 0},
               {"clip.vision.projector_type", "muse-glimmer-1.5", {}, 0}});
    const auto found = discover();
    Require(found.mmproj && found.model.context_length == g::kContext15 &&
                found.model.model_id == g::kModelIdOther,
            "1.5 projector and neutral id for unrecognized weights");
    WriteGguf(dir.path / "main.gguf", MainMeta());
    RequireThrows(discover, "projector version", "1.5 projector with 1.0");
  }
  {
    Dir dir("unsloth");
    WriteSet(dir.path, true, false, false);
    auto meta = MainMeta();
    meta.push_back({"muse-glimmer.context_length", "", 1048576, 0});
    meta.push_back({"general.name", "Muse-Glimmer-1.5-30B", {}, 0});
    WriteGguf(dir.path / "main.gguf", meta, true);
    fs::create_directory(dir.path / "dflash");
    const auto nested =
        dir.path / "dflash" / "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf";
    WriteGguf(nested, {{"general.architecture", "dflash", {}, 0}});
    for (const auto* suffix : {"Q8_0.gguf", "Q4_K_M.gguf"})
      WriteGguf(
          dir.path / (std::string("mmproj-Muse-Glimmer-1.5-30B-") + suffix),
          {{"general.architecture", "clip", {}, 0},
           {"clip.vision.projector_type", "muse-glimmer-1.5", {}, 0}});
    // gufo model install puts both tokenizer files under the role name.
    // --model ID passes the path of the main file, without companion flags.
    const auto tokenizer = dir.path / "tokenizer";
    fs::create_directory(tokenizer);
    Touch(tokenizer / "tokenizer.json");
    const auto by_id = [&] {
      return g::Discover({(dir.path / "main.gguf").string(), {}, {}, {}});
    };
    RequireThrows(by_id, "--muse-tokenizer", "incomplete installed tokenizer");
    Touch(tokenizer / "tokenizer_config.json");
    auto found = by_id();
    Require(found.tokenizer_dir == tokenizer, "installed tokenizer by ID");
    Require(
        found.model.model_id == g::kModelId15Q8 && found.dflash == nested &&
            found.mmproj &&
            found.mmproj->filename() == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        "Q8 selects matching companions in the Unsloth repository layout");
    Require(
        g::Discover({dir.path.string(), {}, {}, {}}).tokenizer_dir == tokenizer,
        "installed tokenizer by model directory");
    Touch(dir.path / "tokenizer.json");
    Touch(dir.path / "tokenizer_config.json");
    Require(by_id().tokenizer_dir == dir.path,
            "tokenizer beside the GGUF wins");
    auto other = dir.path / "dflash-kquant.gguf";
    found = g::Discover({dir.path.string(), other.string(), {}, {}});
    Require(found.dflash == other, "explicit drafter wins over nested Q8");
  }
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
    gufo::ext::TextSpeculativeConfig host;
    g::ComponentRequest request{twin.path.string(), {}, {}, {}};
    request.discover_dflash = g::RequestedDraftTokens(host, 0) != 0;
    const auto plain = g::Discover(request);
    Require(!plain.dflash && plain.dflash_bytes == 0 &&
                plain.tokenizer_dir == twin.path,
            "--muse-draft-max 0 ignores ambiguous bundled drafters");
    host.off = true;
    request.dflash = (twin.path / "missing.gguf").string();
    request.discover_dflash = g::RequestedDraftTokens(host, 15) != 0;
    Require(!g::Discover(request).dflash,
            "--speculative off ignores a stale explicit drafter");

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
void TestVerificationWidth() {
  using namespace draft_verify;
  constexpr auto last = DflashConfig::kVocab - 1;
  static_assert(gguf::kMaxDraftTokens == kCosts.back().proposals);
  Require(Pack(last, 1.F) >= 0 && Pack(0, 0.F) == 0,
          "confidence leaves the sign bit free");
  Require(Pack(last + 1, 1.F) == -1 && Pack(0, -1.F) == -1 &&
              Pack(0, 1.1F) == -1 &&
              Pack(0, std::numeric_limits<float>::quiet_NaN()) == -1,
          "confidence rejects invalid tokens and probabilities");
  const auto choose = [&](std::size_t n, float probability, bool int8) {
    std::vector<std::int32_t> words(n, Pack(last, probability));
    const auto count = UnpackAndChoose(words, int8);
    for (const auto id : words)
      Require(id == static_cast<int>(last), "all proposal IDs were unpacked");
    Require(count > 0 && count <= n, "verification stays within the budget");
    return count;
  };
  for (const bool int8 : {false, true}) {
    for (std::size_t n = 1; n <= gguf::kMaxDraftTokens; ++n) {
      Require(choose(n, 1.F / 16.F, int8) == std::min<std::size_t>(n, 3),
              "ambiguous proposals use the shortest launch");
      (void)choose(n, 1.F, int8);
    }
    Require(choose(15, 1.F, int8) == 15,
            "certain proposals use the full launch");
    // Same probabilities in opposite orders. Only a surviving prefix
    // earns credit for the later high-confidence tokens.
    std::vector<std::int32_t> mixed(15, Pack(2, 1.F / 16.F));
    std::fill_n(mixed.begin(), 7, Pack(1, 1.F));
    auto reversed = mixed;
    std::reverse(reversed.begin(), reversed.end());
    Require(UnpackAndChoose(mixed, int8) == 7 &&
                UnpackAndChoose(reversed, int8) == 3,
            "verification uses ordered prefix probabilities");
  }
  Require(choose(15, 0.8F, false) == 7 && choose(15, 0.8F, true) == 15,
          "the same confidence uses the target's projection prices");
  RequireThrows([&] { (void)choose(0, 1.F, false); }, "block size",
                "empty verification");
  RequireThrows([&] { (void)choose(16, 1.F, false); }, "block size",
                "oversized verification");
  std::vector<std::int32_t> rejected(15, Pack(1, 1.F / 16.F));
  rejected.back() = -1;
  RequireThrows([&] { (void)UnpackAndChoose(rejected, false); },
                "invalid packed", "a bad tail is never masked by an early cut");
  rejected.back() = static_cast<std::int32_t>(last + 1);
  RequireThrows([&] { (void)UnpackAndChoose(rejected, true); },
                "invalid packed", "positive word with an invalid token");
}

void TestDraftOptions() {
  using Backend = gufo::ext::TextSpeculativeBackend;
  namespace g = gguf;
  gufo::ext::TextSpeculativeConfig defaults;  // no --speculative
  const auto dflash = [](std::uint32_t max, std::uint32_t min = 1) {
    gufo::ext::TextSpeculativeConfig host;
    host.backend = Backend::kDFlash;
    host.max_draft_tokens = max;
    host.min_draft_tokens = min;
    return host;
  };
  Require(g::ResolveDraft(defaults, std::nullopt, false, true).max_tokens == 4,
          "a drafter beside the model drafts 4 by default");
  Require(g::ResolveDraft(defaults, std::nullopt, false, false).max_tokens == 0,
          "no drafter: plain decoding, no error");
  Require(g::ResolveDraft(defaults, 0, false, true).max_tokens == 0,
          "--muse-draft-max 0 turns drafting off");
  Require(g::ResolveDraft(defaults, 0, true, false).max_tokens == 0,
          "--muse-draft-max 0 needs no drafter");
  Require(g::ResolveDraft(defaults, 15, false, true).max_tokens == 15 &&
              g::ResolveDraft(defaults, 1, false, true).max_tokens == 1,
          "--muse-draft-max 1..15");
  RequireThrows([&] { g::ResolveDraft(defaults, 16, false, true); }, "0 and 15",
                "--muse-draft-max 16");
  RequireThrows([&] { g::ResolveDraft(defaults, -1, false, true); }, "0 and 15",
                "--muse-draft-max -1");
  RequireThrows([&] { g::ResolveDraft(defaults, 8, false, false); },
                "--muse-dflash", "explicit draft length without a drafter");
  RequireThrows([&] { g::ResolveDraft(defaults, std::nullopt, true, false); },
                "--muse-dflash", "explicit drafter that is missing");
  gufo::ext::TextSpeculativeConfig disabled_host;
  disabled_host.off = true;
  Require(
      g::ResolveDraft(disabled_host, std::nullopt, false, true).max_tokens == 0,
      "--speculative off suppresses automatic drafting");
  const auto disabled = g::ResolveDraft(disabled_host, 15, true, true);
  Require(disabled.max_tokens == 0 && !disabled.drafter_required,
          "--speculative off wins over a drafter path and a valid draft limit");
  RequireThrows([&] { g::ResolveDraft(disabled_host, 16, false, true); },
                "0 and 15", "--speculative off still checks the draft limit");
  // The host's dflash2 backend: its max_draft_tokens, clamped to 15.
  Require(g::RequestedDraftTokens(dflash(0), std::nullopt) == 0 &&
              g::RequestedDraftTokens(dflash(0), 3) == 3,
          "host zero skips discovery unless a local limit overrides it");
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
    RequireThrows([&] { g::RequestedDraftTokens(host, 0); },
                  "only a DFlash drafter", "zero still checks the backend");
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
      // Every value of a row is its position (the drafter seam checks it).
      const std::size_t first = ids_.size() - ids.size();
      if (taps->device.data) {
        Require(taps->device.elements == ids.size() * 20,
                "one row of five device taps per token");
        for (std::size_t r = 0; r < ids.size(); ++r)
          std::fill_n(taps->device.data + r * 20, 20,
                      static_cast<float>(first + r));
      } else {
        for (std::size_t l = 0; l < kLayerCount; ++l)
          if (options.taps.Wants(l)) {
            std::vector<float> values(ids.size() * 4);
            for (std::size_t r = 0; r < ids.size(); ++r)
              std::fill_n(values.begin() + static_cast<long>(r * 4), 4,
                          static_cast<float>(first + r));
            taps->layers.push_back({l, std::move(values)});
          }
      }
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
    ++host_reads;
    std::vector<float> all;
    for (const auto& row : rows_)
      all.insert(all.end(), row.begin(), row.end());
    return all;
  }
  bool TryArgmaxRows(std::span<std::int32_t> ids,
                     std::size_t valid_vocab) override {
    Require(valid_ && rows_.size() == ids.size(), "one prediction per row");
    ++argmax_reads;
    if (!support_argmax)
      return false;
    const auto n = valid_vocab ? std::min(valid_vocab, kVocab) : kVocab;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const auto* row = rows_[i].data();
      ids[i] = static_cast<std::int32_t>(std::max_element(row, row + n) - row);
    }
    return true;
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
  bool support_argmax = true;
  std::size_t argmax_reads = 0, host_reads = 0;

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

// The scripted drafters' proposals after `anchor` at `position`.
std::vector<std::int32_t> Proposals(
    Mode mode, std::mt19937& rng,
    const std::map<std::size_t, std::int32_t>& script, std::int32_t anchor,
    std::size_t position, std::size_t n) {
  std::vector<std::int32_t> out;
  std::int32_t token = anchor;
  for (std::size_t i = 0; i < n; ++i) {
    const auto truth = Greedy(token, position + i, script);
    std::int32_t pick = truth;
    switch (mode) {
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
        pick = static_cast<std::int32_t>(rng() % 50) + 20;
        break;
    }
    out.push_back(pick);
    token = pick;
  }
  return out;
}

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
    return Proposals(mode_, rng_, engine_.script, anchor, position, n);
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

// M4 (verify): a Drafter (draft/drafter.hpp) behind the served seam
// gguf::DrafterSource. It checks that every context row arrives at its own
// position with all five taps, and counts the rows it computed and dropped.
class RecordingDrafter final : public Drafter {
public:
  RecordingDrafter(Mode mode, const ScriptEngine& engine)
      : mode_(mode), engine_(engine), rng_(1234) {}
  bool SetConfidenceVerification(bool on, DraftHost&) override {
    trim_ = on && can_trim;
    return trim_;
  }
  DeviceTapBuffer BorrowTaps(Engine&, std::size_t rows) override {
    if (!device_taps)
      return {};
    scratch_.resize(rows * 20);
    return {scratch_.data(), scratch_.size()};
  }
  void AppendDeviceContext(std::size_t rows, std::uint32_t first) override {
    Require(rows * 20 <= scratch_.size(), "prefix fits the borrowed scratch");
    AppendContext(std::span(scratch_).first(rows * 20), first);
    device_rows += rows;
  }
  void AppendContext(std::span<const float> rows,
                     std::uint32_t first_position) override {
    Require(first_position == length, "context rows arrive at the end");
    if (fail_next_append) {
      fail_next_append = false;
      throw std::runtime_error("injected draft append failure");
    }
    Require(!rows.empty() && rows.size() % 20 == 0, "rows of 5 x 4 floats");
    const std::size_t n = rows.size() / 20;
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t i = 0; i < 20; ++i)
        Require(rows[r * 20 + i] == static_cast<float>(first_position + r),
                "a context row holds its own position's taps");
    length += n;
    computed += n;
    ++appends;
  }
  void Truncate(std::uint32_t n) override {
    Require(n <= length, "truncate within the drafter's context");
    dropped += length - n;
    length = n;
  }
  std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                               std::uint32_t n, DraftHost&) override {
    Require(position == length,
            "the drafter's context ends where the anchor sits");
    if (trim_)
      n = std::min(n, 7U);
    const auto ids =
        Proposals(mode_, rng_, engine_.script, anchor, position, n);
    return std::vector<TokenId>(ids.begin(), ids.end());
  }
  std::size_t BlockSize() const override { return 16; }

  std::size_t length = 0, computed = 0, dropped = 0, appends = 0;
  bool device_taps = false;
  bool fail_next_append = false;
  bool can_trim = false;
  std::size_t device_rows = 0;

private:
  std::vector<float> scratch_;
  bool trim_ = false;
  Mode mode_;
  const ScriptEngine& engine_;
  std::mt19937 rng_;
};

class NullHost final : public DraftHost {
public:
  std::vector<float> EmbedRows(std::span<const TokenId>) override {
    throw std::logic_error("not used");
  }
  std::vector<TokenId> HeadArgmax(std::span<const float>,
                                  std::size_t) override {
    throw std::logic_error("not used");
  }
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
  // Per drafted round: proposals and accepted proposals (M4).
  std::vector<std::pair<std::size_t, std::size_t>> per_round;
  std::size_t drafter_rows = 0;  // context rows the drafter computed
};

// M4 (verify): the served seam, --muse-draft-adaptive and the round profile.
struct DraftExtras {
  bool through_source = false;  // gguf::DrafterSource over RecordingDrafter
  bool adaptive = false;
  RoundProfile* profile = nullptr;
  bool can_trim = false;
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
            std::size_t step_budget, bool stop_at_eos = true,
            const DraftExtras& extras = {}) {
  ScriptEngine engine(limit);
  engine.script = script;
  Session session(engine, {kStopA, kStopB});
  ScriptDrafter scripted(mode, engine, 16);
  RecordingDrafter recording(mode, engine);
  recording.can_trim = extras.can_trim;
  NullHost host;
  gguf::DrafterSource source(recording, host);
  gguf::DraftSource* drafter = &scripted;
  if (extras.through_source)
    drafter = &source;
  // The positions the drafter holds or will compute (held rows included).
  const auto context = [&] {
    return extras.through_source ? recording.length + source.HeldRows()
                                 : scripted.rows();
  };
  session.SetObserver(drafter);
  gguf::SpecDecoder decoder(session, drafter,
                            gguf::StepConfig{draft_max, kVocab, stop_at_eos});
  decoder.SetAdaptive(extras.adaptive);
  decoder.SetProfile(extras.profile);
  session.Prefill(prompt, {});
  Require(context() == prompt.ids.size(), "the drafter saw every prompt row");
  auto sampler = s::SamplerState(Config(sample));
  Run run;
  while (true) {
    if (run.tokens.size() >= max_tokens) {
      run.finish = FinishReason::kLength;
      break;
    }
    const auto budget = std::min(step_budget, max_tokens - run.tokens.size());
    gguf::StepOutput out;
    const auto appends = engine.appends;
    try {
      out = decoder.Step(budget, sampler, {});
    } catch (const ContextLimitError&) {
      run.finish = FinishReason::kContext;
      break;
    }
    ++run.steps;
    // The M4 audit: a step (one drafted round at most) is one target pass.
    Require(engine.appends - appends <= 1, "one target pass per step");
    Require(out.draft_rounds == 0 || engine.appends - appends == 1,
            "a drafted round is exactly one target pass");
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
    if (out.draft_rounds)
      run.per_round.emplace_back(out.draft_tokens, out.draft_accepted_tokens);
    Require(out.draft_accepted_tokens <= out.draft_tokens,
            "accepted <= drafted");
    // The engine holds every published token but the pending one; the
    // drafter's context is exactly the engine's.
    Require(context() == engine.Length(),
            "the drafter's context follows the engine");
    Require(!extras.through_source || recording.dropped == 0,
            "the drafter never computes a row the round rejects");
    Require(decoder.PublishedLength() == prompt.ids.size() + run.tokens.size(),
            "the published length counts the pending token");
    if (out.stop) {
      run.finish = FinishReason::kStop;
      break;
    }
  }
  run.drafter_rows = recording.computed;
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

// ---- M4 (verify) ----
void TestVerifyRound() {
  const std::map<std::size_t, std::int32_t> none;
  const auto prompt = PromptOf({1, 20, 21, 22, 23});
  constexpr std::size_t kTokens = 40;
  // The adaptive limit.
  Require(gguf::AdaptiveDraftLimit(15, 0) == 3 &&
              gguf::AdaptiveDraftLimit(15, 2) == 7 &&
              gguf::AdaptiveDraftLimit(15, 6) == 15 &&
              gguf::AdaptiveDraftLimit(4, 0) == 3 &&
              gguf::AdaptiveDraftLimit(4, 9) == 4,
          "adaptive limit min(max, 2a + 3)");
  for (const bool sample : {false, true}) {
    const auto reference = Undrafted(none, 256, prompt, kTokens, sample);
    for (const auto mode :
         {Mode::kRight, Mode::kWrong, Mode::kPartial, Mode::kRandom})
      for (const std::size_t draft_max : {std::size_t{4}, std::size_t{15}})
        for (const std::size_t budget : {std::size_t{2}, std::size_t{64}}) {
          const auto label = "mode " + std::to_string(static_cast<int>(mode)) +
                             " max " + std::to_string(draft_max) + " budget " +
                             std::to_string(budget);
          // The served seam: same output, no rejected row computed (checked
          // per step in Drafted), every kept position computed once.
          DraftExtras seam;
          seam.through_source = true;
          const auto served = Drafted(none, 256, prompt, kTokens, sample, mode,
                                      draft_max, budget, true, seam);
          SameRun(served, reference, "drafter seam, " + label);
          Require(served.drafter_rows <= prompt.ids.size() + kTokens,
                  "the drafter computes each kept position once");
          // Adaptive drafting: same output, each round within the limit.
          DraftExtras adaptive;
          adaptive.adaptive = true;
          adaptive.through_source = true;
          const auto run = Drafted(none, 256, prompt, kTokens, sample, mode,
                                   draft_max, budget, true, adaptive);
          SameRun(run, reference, "adaptive, " + label);
          for (std::size_t i = 1; i < run.per_round.size(); ++i)
            Require(run.per_round[i].first <=
                        gguf::AdaptiveDraftLimit(draft_max,
                                                 run.per_round[i - 1].second),
                    "adaptive: a round drafts at most min(max, 2a + 3)");
        }
  }
  {  // An always-wrong drafter drafts 3 per round after the first round.
    DraftExtras adaptive;
    adaptive.adaptive = true;
    const auto run = Drafted(none, 256, prompt, kTokens, false, Mode::kWrong,
                             15, 64, true, adaptive);
    Require(run.per_round.size() > 2 && run.per_round[0].first == 15 &&
                run.per_round[1].first == 3,
            "adaptive: a rejected round shrinks the next block to 3");
    const auto right = Drafted(none, 256, prompt, kTokens, false, Mode::kRight,
                               15, 64, true, adaptive);
    for (const auto& [proposals, accepted] : right.per_round)
      Require(accepted == proposals, "adaptive: an always-right drafter");
  }
  {  // Confidence replaces the previous-acceptance cap. A failed round
     // still lets this drafter choose seven proposals on its next call.
    DraftExtras extras;
    extras.through_source = extras.can_trim = true;
    for (const bool sample : {false, true}) {
      const auto plain = Undrafted(none, 256, prompt, kTokens, sample);
      for (const bool enabled : {false, true}) {
        extras.adaptive = enabled;
        const auto run = Drafted(none, 256, prompt, kTokens, sample,
                                 Mode::kWrong, 15, 64, true, extras);
        SameRun(run, plain, "confidence verification");
        const std::size_t wanted = enabled ? 7 : 15;
        Require(run.per_round.size() >= 2 && run.per_round[0].first == wanted &&
                    run.per_round[1].first == wanted,
                "confidence alone chooses the verification width");
      }
    }
  }
  {  // Reuse a decoder after a shortened block and a partial acceptance.
    ScriptEngine engine(256);
    RecordingDrafter recording(Mode::kPartial, engine);
    recording.can_trim = recording.device_taps = true;
    NullHost host;
    gguf::DrafterSource source(recording, host);
    Session session(engine, {kStopA, kStopB});
    session.SetObserver(&source);
    gguf::SpecDecoder decoder(session, &source,
                              gguf::StepConfig{15, kVocab, true});
    session.Prefill(prompt, {});
    auto sampler = s::SamplerState(Config(false));
    decoder.SetAdaptive(true);
    const auto first = decoder.Step(32, sampler, {});
    Require(first.draft_tokens == 7 && first.draft_accepted_tokens == 2 &&
                source.HeldRows() == 3,
            "trimmed pass keeps only the anchor and two accepted rows");
    for (const auto& pick : first.selections)
      sampler.Accept(static_cast<s::TokenId>(pick.token));
    decoder.SetAdaptive(false);
    const auto second = decoder.Step(32, sampler, {});
    Require(second.draft_tokens == 15 && second.draft_accepted_tokens == 2 &&
                recording.device_rows == 3 && source.HeldRows() == 3,
            "full width resumes after committing the retained device taps");
  }
  {  // The round profile: one target pass per drafted round.
    RoundProfile profile;
    DraftExtras extras;
    extras.profile = &profile;
    extras.through_source = true;
    const auto run = Drafted(none, 256, prompt, kTokens, false, Mode::kPartial,
                             15, 64, true, extras);
    std::uint64_t passes = 0;
    for (std::size_t rows = 0; rows <= RoundProfile::kMaxRows; ++rows)
      passes += profile.pass_rows[rows];
    Require(profile.rounds == run.rounds && passes == run.rounds &&
                !profile.active(),
            "profile: one target pass per drafted round");
    std::uint64_t rows_drafted = 0;
    for (std::size_t rows = 2; rows <= RoundProfile::kMaxRows; ++rows)
      rows_drafted += profile.pass_rows[rows] * (rows - 1);
    Require(rows_drafted == run.drafted && profile.pass_rows[1] == 0,
            "profile: a drafted pass holds the anchor and the proposals");
    Require(profile.published <= run.tokens.size() &&
                profile.published >= run.rounds && profile.round_seconds >= 0 &&
                profile.StageSeconds() == 0.0,
            "profile: tokens per round; no stage without a device");
    Require(profile.Describe().find("round profile: ") == 0,
            "profile: description");
  }
  {  // A cancelled round is not counted and leaves the profile closed.
    ScriptEngine engine(256);
    Session session(engine, {kStopA, kStopB});
    ScriptDrafter drafter(Mode::kRight, engine, 16);
    session.SetObserver(&drafter);
    gguf::SpecDecoder decoder(session, &drafter,
                              gguf::StepConfig{4, kVocab, true});
    RoundProfile profile;
    decoder.SetProfile(&profile);
    session.Prefill(prompt, {});
    auto sampler = s::SamplerState(Config(false));
    (void)decoder.Step(1, sampler, {});
    bool refused = false;
    try {
      (void)decoder.Step(8, sampler, [] { return true; });
    } catch (const CancelledError&) {
      refused = true;
    }
    Require(refused && profile.rounds == 0 && !profile.active(),
            "profile: a cancelled round is not counted");
  }
  for (const bool device : {false, true}) {
    ScriptEngine engine(256);
    RecordingDrafter recording(Mode::kRight, engine);
    recording.device_taps = device;
    NullHost host;
    gguf::DrafterSource source(recording, host);
    Session session(engine, {kStopA});
    session.SetObserver(&source);
    Prompt prompt;
    prompt.ids.assign(151, 1);
    session.Prefill(prompt, {});
    Require(recording.length == 151 &&
                recording.device_rows == (device ? 151U : 0U) &&
                recording.appends == (device ? 3U : 1U),
            "prefill: direct device chunks or one host transfer");
    session.TruncateTo(91);
    session.Prefill(prompt, {});
    Require(recording.length == 151 &&
                recording.device_rows == (device ? 211U : 0U),
            "prefill: device chunks start at the reused position");
  }
  for (const bool device : {false, true}) {
    ScriptEngine engine(256);
    RecordingDrafter recording(Mode::kRight, engine);
    recording.device_taps = device;
    NullHost host;
    gguf::DrafterSource source(recording, host);
    Session session(engine, {kStopA});
    session.SetObserver(&source);
    session.Prefill(PromptOf({1, 2, 3}), {});
    Require(recording.length == 0 && source.HeldRows() == 3,
            "seam: a short prefill is held");
    const std::int32_t block[4] = {4, 5, 6, 7};
    (void)session.AppendBlock(block, {});
    Require(recording.length == 3 && source.HeldRows() == 4,
            "seam: the next append flushes the held rows first");
    session.TruncateTo(5);
    Require(recording.length == 3 && source.HeldRows() == 2 &&
                recording.dropped == 0,
            "seam: a truncation trims held rows only");
    (void)source.Propose(8, 5, 3);
    Require(recording.length == 5 && source.HeldRows() == 0,
            "seam: Propose computes the held rows");
    (void)session.AppendBlock(block, {});
    session.TruncateTo(7);
    // No Propose yet. The next append must not overwrite those two rows.
    (void)session.AppendBlock(block, {});
    Require(
        recording.length == 7 && recording.device_rows == (device ? 2U : 0U),
        "seam: commit only the kept prefix before reusing features");
    (void)source.Propose(8, 11, 3);
    Require(
        recording.length == 11 && recording.device_rows == (device ? 2U : 0U),
        "seam: host fallback preserved the next block");
    session.TruncateTo(2);
    Require(recording.length == 2 && recording.dropped == 9,
            "seam: a deeper truncation reaches the drafter");
    std::vector<std::int32_t> prompt_ids(40, 3);
    Prompt longer;
    longer.ids = prompt_ids;
    session.Prefill(longer, {});
    Require(recording.length == 40 && source.HeldRows() == 0,
            "seam: a long append goes to the drafter at once");
    session.Reset();
    Require(recording.length == 0 && source.HeldRows() == 0,
            "seam: reset empties both");
  }
}
// ---- end M4 (verify) ----

void TestDraftAppendFailure() {
  const auto prompt = PromptOf({1, 2, 3});
  for (const bool device : {false, true}) {
    ScriptEngine engine(256);
    RecordingDrafter recording(Mode::kRight, engine);
    recording.device_taps = device;
    NullHost host;
    gguf::DrafterSource source(recording, host);
    Session session(engine, {kStopA, kStopB});
    session.SetObserver(&source);
    gguf::SpecDecoder decoder(session, &source, gguf::StepConfig{4, kVocab});
    session.Prefill(prompt, {});
    auto sampler = s::SamplerState(Config(false));
    const auto first = decoder.Step(6, sampler, {});
    for (const auto& pick : first.selections)
      sampler.Accept(static_cast<s::TokenId>(pick.token));
    Require(recording.length == prompt.ids.size() && source.HeldRows() > 0,
            "draft prefix committed and verification rows held");
    recording.fail_next_append = true;
    RequireThrows([&] { (void)decoder.Step(6, sampler, {}); },
                  "injected draft append failure", "held rows fail to commit");
    Require(!decoder.HasPending() && !session.Length() && !recording.length &&
                !source.HeldRows(),
            "a failed draft append invalidates both caches");
    Require(session.Prefill(prompt, {}).reused == 0,
            "the repeated prompt starts cold after a draft failure");
    auto retry = s::SamplerState(Config(false));
    Require(decoder.Step(6, retry, {}).draft_accepted_tokens == 4,
            "drafting resumes on the repeated prompt");
  }
}

void TestRequestEosPolicy() {
  ScriptEngine engine(256);
  Session session(engine, {kStopA, kStopB});
  ScriptDrafter drafter(Mode::kRight, engine, 16);
  session.SetObserver(&drafter);
  gguf::SpecDecoder decoder(session, &drafter, gguf::StepConfig{4, kVocab});
  // Alternate a fixed-length benchmark and a normal request on one slot.
  // Exercise both the initial sample and the first verified proposal.
  for (std::size_t offset : {0U, 1U}) {
    engine.script = {{3 + offset, kStopA}};
    for (bool stop : {false, true}) {
      decoder.Reset();
      session.Prefill(PromptOf({1, 2, 3}), {});
      decoder.SetStopAtEos(stop);
      auto sampler = s::SamplerState(Config(false));
      const auto out = decoder.Step(4, sampler, {});
      Require(out.stop == stop && out.selections.size() == (stop ? offset : 4),
              "request EOS policy takes effect on a reused decoder");
      if (!stop)
        Require(out.selections[offset].token == kStopA && out.draft_rounds == 1,
                "ignored EOS published within a drafted step");
    }
  }
}

void TestVerificationReadout() {
  const auto step = [](s::SamplingConfig config, bool support, bool greedy) {
    ScriptEngine engine(256);
    engine.support_argmax = support;
    Session session(engine, {kStopA, kStopB});
    ScriptDrafter drafter(Mode::kRight, engine, 16);
    session.SetObserver(&drafter);
    // The clipped prompt has a 17-way tie including both stop tokens.
    // Always verify a block, even when the stochastic case picks one.
    gguf::SpecDecoder decoder(session, &drafter, gguf::StepConfig{4, 17, false});
    session.Prefill(PromptOf({1, 2, 3}), {});
    auto sampler = s::SamplerState(config);
    const auto out = decoder.Step(8, sampler, {});
    Require(out.draft_rounds == 1, "readout test issued a proposal block");
    Require(engine.argmax_reads == (greedy ? 1U : 0U),
            "only unmodified greedy verification requests IDs");
    Require(engine.host_reads == (greedy && support ? 0U : 1U),
            "host logits when the sampler or engine requires them");
    if (greedy) {
      // The scripted preferred tokens are all outside the first 17
      // entries, leaving a tie over the valid vocabulary.
      Require(out.selections.size() == 2 && out.selections.back().token == 0,
              "verification honors vocabulary clipping and lowest-ID ties");
    }
    for (const auto& pick : out.selections)
      Require(pick.logprobs.has_value() == config.logprobs.has_value(),
              "verification preserves requested logprobs");
  };
  step(Config(false), true, true);
  step(Config(false), false, true);
  step(Config(true), true, false);
  auto penalty = Config(false);
  penalty.repeat_penalty = 1.1F;
  step(penalty, true, false);
  auto logs = Config(false);
  logs.logprobs = 2;
  step(logs, true, false);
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
    TestVerificationWidth();
    TestSpeculation();
    TestVerifyRound();  // M4 (verify)
    TestDraftAppendFailure();
    TestRequestEosPolicy();
    TestVerificationReadout();
    TestSessionBlocks();
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gguf_session FAILED: " << error.what() << "\n";
    return 1;
  }
  std::cout << "muse_glimmer.gguf_session passed\n";
  return 0;
}
