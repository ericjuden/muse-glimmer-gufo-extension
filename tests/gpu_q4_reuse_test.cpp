// SPDX-License-Identifier: MIT
// muse_glimmer.gpu.q4_reuse (own work): gate R-1 of the quant-2 plan at engine
// level, on the device (exact prefill route). A turn 2 prefilled on a Session
// that still holds turn 1 and the tokens generated for it (prefix kept by
// content, engine truncated, only the suffix appended) must equal a fresh
// session given turn 2 directly:
//
//   - the logits of the first new token equal bit for bit;
//   - the next 16 greedy ids equal.
//
// It runs on the tiny K-quant file (tests/fixtures/tiny/tiny_q4.gguf; argument
// 1) and, when GUFO_MUSE_GLIMMER_GGUF_FILE names a GGUF, on that file (a real
// UD-Q4_K_XL or UD-Q6_K_XL). The reused session prefills in chunks of
// 7 (tiny) or 61 (real) and the fresh one in the runner's chunks, so the
// comparison covers the chunking as well. The "fresh" session is the same
// engine after Reset, so the real file is loaded once.
//
// The prompt of the real file is 700 ids of a fixed pattern (turn 1), 24
// generated tokens and a 130-id suffix: about 850 rows, past the 64-row
// grouped route and the sixteen-row route, with single-row decode rows in the
// reused history.
//
// Written and compiled in the code round; it runs only on a gfx1151 device
// (labels gpu, RESOURCE_LOCK muse_glimmer_gpu). Exit 77 when nothing can run.
//
//   gpu_q4_reuse_test <tiny fixture directory>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/generation.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/session.hpp"

namespace {
namespace fs = std::filesystem;
namespace s = gufo::sampling;
using namespace muse_glimmer;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Shape {
  std::size_t turn1, generated, suffix, chunk, id_range, id_base;
};

std::vector<std::int32_t> Ids(const Shape& shape, std::size_t first,
                              std::size_t count) {
  std::vector<std::int32_t> ids;
  for (std::size_t i = first; i < first + count; ++i)
    ids.push_back(static_cast<std::int32_t>(
        shape.id_base + (i * 37 + 11) % shape.id_range));
  return ids;
}

Prompt PromptOf(const std::vector<std::int32_t>& ids) {
  Prompt prompt;
  prompt.ids = ids;
  return prompt;
}

struct Turn {
  PrefillStats stats;
  std::vector<float> first_logits;
  std::vector<std::int32_t> ids;  // greedy ids after the first logits
};

Turn Run(Session& session, const std::vector<std::int32_t>& prompt,
         std::size_t count, std::size_t valid_vocab) {
  Turn turn;
  turn.stats = session.Prefill(PromptOf(prompt), {});
  turn.first_logits = session.Logits();
  auto sampler = s::SamplerState(s::SamplingConfig{});
  GenerationOptions options;
  options.max_tokens = count;
  options.valid_vocab = valid_vocab;
  options.stop_at_eos = false;
  turn.ids = Generate(session, sampler, options, {}, {}).tokens;
  return turn;
}

void Case(const std::string& label, GgufEngine& engine, const Shape& shape,
          std::size_t valid_vocab,
          const std::function<std::vector<std::int32_t>(
              const std::vector<std::int32_t>&, const std::vector<std::int32_t>&)>&
              make_turn2,
          std::size_t min_reused, std::size_t max_reused) {
  constexpr std::size_t kNext = 16;
  const auto turn1 = Ids(shape, 0, shape.turn1);
  engine.Reset();
  Session reused(engine, {}, shape.chunk);
  const auto first = Run(reused, turn1, shape.generated, valid_vocab);
  Expect(first.stats.reused == 0, label + ": turn 1 starts cold");
  const auto turn2 = make_turn2(turn1, first.ids);
  const auto second = Run(reused, turn2, kNext, valid_vocab);

  // The fresh run: the same engine from nothing, the runner's own chunking.
  Session fresh(engine, {});
  fresh.Reset();
  const auto direct = Run(fresh, turn2, kNext, valid_vocab);
  Expect(direct.stats.reused == 0, label + ": the fresh session starts cold");

  Expect(second.stats.reused + second.stats.appended == turn2.size(),
         label + ": reused + appended is the prompt");
  Expect(second.stats.reused >= min_reused && second.stats.reused <= max_reused,
         label + ": reused " + std::to_string(second.stats.reused) +
             " outside [" + std::to_string(min_reused) + ", " +
             std::to_string(max_reused) + "]");
  const bool bits = SameBits(second.first_logits, direct.first_logits);
  const bool ids = second.ids == direct.ids;
  Expect(bits, label + ": first-token logits differ in bits");
  Expect(ids, label + ": greedy ids of the reused turn differ from the fresh one");
  std::printf("%s: reused %zu of %zu, appended %zu; logits bits %s, %zu ids %s\n",
              label.c_str(), second.stats.reused, turn2.size(),
              second.stats.appended, bits ? "equal" : "DIFFER", kNext,
              ids ? "equal" : "DIFFER");
}

void Scenarios(const std::string& tag, GgufEngine& engine, const Shape& shape,
               std::size_t valid_vocab) {
  // Compare the device readout directly against strict host selection on
  // the same post-softcap logits. A short prefix also catches stride errors.
  for (const std::size_t n : {4, 5, 9, 16}) {
    engine.Reset();
    engine.Append(Ids(shape, 0, n), {}, nullptr);
    const auto all = engine.AllLogits();
    const auto width = all.size() / n;
    std::vector<std::int32_t> predictions(n);
    for (const auto limit : {valid_vocab, std::size_t{17}, std::size_t{0}}) {
      const auto count = limit ? std::min(limit, width) : width;
      Expect(engine.TryArgmaxRows(predictions, limit), tag + ": readout");
      for (std::size_t r = 0; r < n; ++r) {
        const auto* row = all.data() + r * width;
        const auto id = std::max_element(row, row + count) - row;
        Expect(predictions[r] == id, tag + ": verification argmax");
      }
    }
  }
  const auto suffix = Ids(shape, 100000, shape.suffix);
  const auto join = [](std::vector<std::int32_t> a,
                       const std::vector<std::int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  // Generation does not advance its last token: the engine holds turn 1 and
  // the generated tokens but one.
  Case(tag + " turn2 after turn1", engine, shape, valid_vocab,
       [&](const auto& turn1, const auto& generated) {
         return join(join(turn1, generated), suffix);
       },
       shape.turn1 + shape.generated - 1, shape.turn1 + shape.generated);
  Case(tag + " turn2 without suffix", engine, shape, valid_vocab,
       [&](const auto& turn1, const auto& generated) {
         return join(turn1, generated);
       },
       shape.turn1 + shape.generated - 2, shape.turn1 + shape.generated - 1);
  const std::size_t cut = shape.turn1 / 2;
  Case(tag + " turn2 diverging inside turn 1", engine, shape, valid_vocab,
       [&](const auto& turn1, const auto& generated) {
         auto changed = join(turn1, generated);
         changed[cut] = static_cast<std::int32_t>(
             shape.id_base + (changed[cut] - shape.id_base + 5) % shape.id_range);
         return join(changed, suffix);
       },
       cut, cut);
}

GgufEngineOptions Options(std::size_t context) {
  GgufEngineOptions o;
  o.context = context;
  return o;
}

int Main(int argc, char** argv) {
  if (argc != 2)
    throw std::invalid_argument("usage: gpu_q4_reuse_test <tiny fixture dir>");
  const fs::path tiny = fs::path(argv[1]) / "tiny_q4.gguf";
  const char* real_env = std::getenv("GUFO_MUSE_GLIMMER_GGUF_FILE");
  const bool have_tiny = fs::exists(tiny);
  const bool have_real = real_env && *real_env;
  if (!have_tiny && !have_real) {
    std::cout << "no tiny fixture and GUFO_MUSE_GLIMMER_GGUF_FILE unset; skipped\n";
    return 77;
  }
  if (have_tiny) {
    GgufOpenOptions open;
    open.require_official = false;
    const auto files = OpenGgufFiles(tiny, open);
    auto engine = GgufEngine::Open(files, Options(256));
    Scenarios("tiny", *engine, {56, 12, 9, 7, 480, 8}, 512);
  } else {
    std::cout << "the tiny fixture is absent: tiny file not run\n";
  }
  if (have_real) {
    const auto files = OpenGgufFiles(real_env);
    auto engine = GgufEngine::Open(files, Options(2048));
    // Ordinary ids of the 200k vocabulary, as the speed payloads use.
    Scenarios("real", *engine, {700, 24, 130, 61, 50000, 1000}, 200000);
  } else {
    std::cout << "GUFO_MUSE_GLIMMER_GGUF_FILE is unset: real file not run\n";
  }
  if (failures) {
    std::cout << "muse_glimmer.gpu.q4_reuse: " << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "muse_glimmer.gpu.q4_reuse: ok\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gpu.q4_reuse: " << error.what() << "\n";
    return 1;
  }
}
