// SPDX-License-Identifier: MIT
// muse_glimmer.gpu.lens_parity (gate L1): the lens on the real Muse-Glimmer-30B
// weights and the real lens file, on the GPU, against the lens part of the v1
// reference capture (transformers on the CPU, tools/reference/
// capture_reference.py: ids.<c>, resid.<c>, lens_top10_ids.<c>,
// lens_top10_probs.<c>, anchor_top10_ids.<c>, anchor_top10_probs.<c>).
// Written and compiled in the code round; it runs only on a gfx1151 device.
//
// Gate L1 (written before any result, plan section 1): over every (layer,
// position) cell of the captured lens prompts, top-1 agreement >= 95% and the
// mean absolute difference of the top-1 probability <= 0.02.
// Printed, not gated: the same numbers with the reference's own residuals fed
// to the device J and lens head ("lens math alone"), the anchor (model_top)
// top-1 agreement, mean top-10 overlap, the agreement split by the
// reference's own top-1 / top-2 margin, load and request times, device
// memory. GUFO_MUSE_GLIMMER_LENS_DUMP=<file> writes every cell's device and
// reference top-2 as tab-separated text.
//
// Environment (exit 77 when one is unset or the capture has no lens part):
//   GUFO_MUSE_GLIMMER_MODEL      the model directory
//   GUFO_MUSE_GLIMMER_REFERENCE  the directory of the v1 capture
//   GUFO_MUSE_GLIMMER_LENS       the lens directory (or the .pt file)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "muse_glimmer/lens/lens_device.hpp"
#include "muse_glimmer/lens/lens_file.hpp"
#include "muse_glimmer/lens/lens_runtime.hpp"
#include "muse_glimmer/lens/lens_service.hpp"
#include "muse_glimmer/reference.hpp"

namespace {
using namespace muse_glimmer;
using namespace muse_glimmer::lens;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr double kAgree = 0.95;
constexpr double kProbDiff = 0.02;
constexpr std::size_t kHidden = 6656;
constexpr std::uint32_t kAnchor = 51;

int failures = 0;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

double Seconds(Clock::time_point a) {
  return std::chrono::duration<double>(Clock::now() - a).count();
}

const char* Env(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !*v) {
    std::cout << "SKIP  set " << name << " to run this test\n";
    std::exit(77);
  }
  return v;
}

// Text is never needed: the capture's ids go straight in.
class NoCodec final : public TokenCodec {
public:
  std::vector<std::int32_t> EncodeText(std::string_view) override {
    throw std::logic_error("ids only");
  }
  std::vector<std::int32_t> EncodeChat(const std::vector<ChatText>&,
                                       bool) override {
    throw std::logic_error("ids only");
  }
  std::string TokenText(std::int32_t id) override {
    return "#" + std::to_string(id);
  }
};

struct Tally {
  std::size_t cells = 0, agree = 0, overlap_sum = 0;
  // By the reference's own top-1 / top-2 margin z = log(p1 / p2): exact ties
  // (z = 0, where any order is right), z < 0.05, and the rest.
  std::size_t tie_cells = 0, tie_agree = 0, close_cells = 0, close_agree = 0;
  double prob_diff = 0;
  void Add(std::int32_t got_id, float got_p, std::int64_t want_id, float want_p,
           std::size_t overlap, float want_p2 = -1.0F) {
    ++cells;
    const bool same = got_id == want_id;
    if (same)
      ++agree;
    if (want_p2 >= 0.0F) {
      const double z = std::log(static_cast<double>(want_p) / want_p2);
      if (z == 0.0) {
        ++tie_cells;
        tie_agree += same;
      } else if (z < 0.05) {
        ++close_cells;
        close_agree += same;
      }
    }
    prob_diff += std::abs(static_cast<double>(got_p) - want_p);
    overlap_sum += overlap;
  }
  std::string Margins() const {
    const std::size_t rest = cells - tie_cells - close_cells;
    const std::size_t rest_agree = agree - tie_agree - close_agree;
    return "reference margin z = log(p1/p2): tied " +
           std::to_string(tie_agree) + "/" + std::to_string(tie_cells) +
           ", 0 < z < 0.05 " + std::to_string(close_agree) + "/" +
           std::to_string(close_cells) + ", z >= 0.05 " +
           std::to_string(rest_agree) + "/" + std::to_string(rest);
  }
  double Agree() const {
    return cells ? static_cast<double>(agree) / cells : 0;
  }
  double Diff() const { return cells ? prob_diff / cells : 0; }
  double Overlap() const {
    return cells ? static_cast<double>(overlap_sum) / (10.0 * cells) : 0;
  }
  std::string Text() const {
    return std::to_string(cells) + " cells, top-1 agreement " +
           std::to_string(Agree()) + ", mean |top-1 prob diff| " +
           std::to_string(Diff()) + ", mean top-10 overlap " +
           std::to_string(Overlap());
  }
};

std::size_t Overlap(const std::vector<TopItem>& got, const std::int64_t* want,
                    std::size_t n) {
  std::set<std::int64_t> w(want, want + n);
  std::size_t c = 0;
  for (const TopItem& t : got)
    c += w.count(t.id);
  return c;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP  no HIP device\n";
    return 77;
  }
  const fs::path model_dir = Env("GUFO_MUSE_GLIMMER_MODEL");
  const fs::path reference_dir = Env("GUFO_MUSE_GLIMMER_REFERENCE");
  const std::string lens_path = ResolveLensPath(Env("GUFO_MUSE_GLIMMER_LENS"));
  try {
    const auto capture =
        ReadSmallSafetensors(reference_dir / "capture.safetensors");
    std::vector<std::string> cases;
    for (const auto& [name, tensor] : capture) {
      (void)tensor;
      if (name.rfind("lens_top10_ids.", 0) == 0)
        cases.push_back(name.substr(std::string("lens_top10_ids.").size()));
    }
    if (cases.empty()) {
      std::cout << "SKIP  the capture has no lens part (rerun the capture "
                   "payload with the lens)\n";
      return 77;
    }

    const auto t_load = Clock::now();
    const ModelFiles files(model_dir);
    const LensFile lens = LensFile::Open(lens_path, kHidden);
    Expect(lens.source_layers().size() == 51,
           "the lens holds 51 source layers");
    std::string error;
    auto engine = OpenEngine(files, kMaxPromptTokens, &error);
    if (!engine) {
      std::cout << "SKIP  no engine: " << error << "\n";
      return 77;
    }
    auto applier = DeviceJApplier::Create(lens, true, &error);
    if (!applier) {
      std::cerr << "FAIL: device applier: " << error << "\n";
      return 1;
    }
    std::size_t free_bytes = 0, total_bytes = 0;
    (void)hipMemGetInfo(&free_bytes, &total_bytes);
    const double load_s = Seconds(t_load);

    // Optional per-cell dump (device top-2 and reference top-2 per cell).
    std::unique_ptr<std::ofstream> dump;
    if (const char* d = std::getenv("GUFO_MUSE_GLIMMER_LENS_DUMP"); d && *d)
      dump = std::make_unique<std::ofstream>(d);
    NoCodec codec;
    ServiceConfig config;
    config.model_id = "muse-glimmer-30b-jlens";
    config.shape.d_model = kHidden;
    config.shape.vocab = files.config().text.vocab;
    config.shape.source_layers = lens.source_layers();
    config.shape.anchor_layer = kAnchor;
    config.n_prompts = lens.n_prompts();
    LensService service(*engine, *applier, codec, config);

    Tally path, alone, anchor;
    double request_s = 0;
    for (const std::string& name : cases) {
      const auto& ids = capture.at("ids." + name).i64;
      const auto& want_ids =
          capture.at("lens_top10_ids." + name);  // [51][T][10]
      const auto& want_probs = capture.at("lens_top10_probs." + name);
      const auto& resid = capture.at("resid." + name);             // [51][T][H]
      const auto& a_ids = capture.at("anchor_top10_ids." + name);  // [T][10]
      const auto& a_probs = capture.at("anchor_top10_probs." + name);
      const std::size_t T = ids.size();
      Expect(want_ids.shape == std::vector<std::uint64_t>({51, T, 10}),
             name + ": lens ids shape");

      std::string tokens = "[";
      for (std::size_t i = 0; i < T; ++i)
        tokens += (i ? "," : "") + std::to_string(ids[i]);
      tokens += "]";
      const auto request = ParseRequest(gufo::json::parse(
          R"({"tokens":)" + tokens +
          R"(,"layers":"all","positions":"all","top_k":10})"));

      // The shipped path: engine taps, device J, engine head.
      const auto t0 = Clock::now();
      const Result result = service.Run(request);
      request_s += Seconds(t0);
      Expect(result.readout.size() == 51 * T, name + ": 51 x T readout rows");
      for (std::size_t l = 0; l < 51; ++l)
        for (std::size_t p = 0; p < T; ++p) {
          const auto& row = result.readout.at(l * T + p);
          const std::size_t at = (l * T + p) * 10;
          path.Add(row.top[0].id, row.top[0].prob, want_ids.i64[at],
                   want_probs.f32[at], Overlap(row.top, &want_ids.i64[at], 10),
                   want_probs.f32[at + 1]);
          if (dump)
            *dump << "path\t" << name << "\t" << l << "\t" << p << "\t"
                  << row.top[0].id << "\t" << row.top[0].prob << "\t"
                  << row.top[1].id << "\t" << row.top[1].prob << "\t"
                  << want_ids.i64[at] << "\t" << want_probs.f32[at] << "\t"
                  << want_ids.i64[at + 1] << "\t" << want_probs.f32[at + 1]
                  << "\n";
        }
      for (std::size_t p = 0; p < T; ++p) {
        const auto& row = result.model_top.at(p);
        anchor.Add(row.top[0].id, row.top[0].prob, a_ids.i64[p * 10],
                   a_probs.f32[p * 10],
                   Overlap(row.top, &a_ids.i64[p * 10], 10));
      }

      // Lens math alone: the capture's own residuals through the device J and
      // head.
      for (std::size_t l = 0; l < 51; ++l) {
        std::vector<float> moved;
        applier->Apply(
            static_cast<std::uint32_t>(l),
            std::span<const float>(&resid.f32[l * T * kHidden], T * kHidden), T,
            &moved);
        const auto tops = engine->LensHeadReadout(moved, T, 10);
        for (std::size_t p = 0; p < T; ++p) {
          const std::size_t at = (l * T + p) * 10;
          std::vector<TopItem> items;
          for (const TopEntry& e : tops[p])
            items.push_back({e.id, {}, e.probability});
          alone.Add(tops[p][0].id, tops[p][0].probability, want_ids.i64[at],
                    want_probs.f32[at], Overlap(items, &want_ids.i64[at], 10),
                    want_probs.f32[at + 1]);
        }
      }
    }

    std::cout << "load " << load_s << " s (engine, lens upload "
              << applier->UploadSeconds()
              << " s), device memory in use after load "
              << (total_bytes - free_bytes) / (1024.0 * 1024 * 1024)
              << " GiB, lens request time total " << request_s << " s over "
              << cases.size() << " prompts\n";
    std::cout << "L1 shipped path : " << path.Text() << "\n";
    std::cout << "   shipped path by " << path.Margins()
              << " (informational)\n";
    std::cout << "   lens math alone by " << alone.Margins()
              << " (informational)\n";
    std::cout << "   lens math alone: " << alone.Text() << " (informational)\n";
    std::cout << "   anchor (model_top): " << anchor.Text()
              << " (informational)\n";
    Expect(path.cells > 0 && path.Agree() >= kAgree,
           "L1 top-1 agreement " + std::to_string(path.Agree()) + " < " +
               std::to_string(kAgree));
    Expect(path.Diff() <= kProbDiff, "L1 mean top-1 probability difference " +
                                         std::to_string(path.Diff()) + " > " +
                                         std::to_string(kProbDiff));
  } catch (const std::exception& e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << "\n";
    return 1;
  }
  std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failure"
            << (failures == 1 ? "" : "s") << ")\n";
  return failures ? 1 : 0;
}
