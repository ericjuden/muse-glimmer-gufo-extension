// SPDX-License-Identifier: MIT
// muse_glimmer.reference_tiny: the CPU reference graph against the
// transformers captures of the tiny fixture (tools/reference/make_tiny.py).
// Structure follows mecattaf/gemmascope-gufo-extension c4443ed
// tests/reference_tiny_test.cpp (MIT, same author). TEST ONLY.
//
//   reference_tiny_test <tiny fixture directory>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/reference.hpp"

namespace {
using namespace muse_glimmer;
namespace fs = std::filesystem;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

double RelL2(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size())
    return INFINITY;
  double diff = 0, ref = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    diff += d * d;
    ref += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return std::sqrt(diff / ref);
}

std::int32_t Argmax(const std::vector<float>& v) {
  return static_cast<std::int32_t>(std::max_element(v.begin(), v.end()) -
                                   v.begin());
}

constexpr double kTolerance = 1e-5;
constexpr std::size_t kGreedy = 8;

struct Case {
  std::string name;
  std::vector<std::int32_t> ids;
  std::vector<std::int64_t> greedy;
};

TapRequest AllLayers(const ReferenceConfig& c) {
  TapRequest r;
  r.layer_mask = (std::uint64_t{1} << c.layers) - 1;
  r.rows = TapRows::kAll;
  return r;
}

struct Outcome {
  double worst_tap = 0;  // worst relative L2 over taps, one number per tap
  double logits = 0;     // relative L2 of the logits
  std::size_t greedy_ok = 0;
  std::string worst_where;
  double worst() const { return std::max(worst_tap, logits); }
};

// Runs one case through `engine` (after Reset) and compares with `capture`.
Outcome Compare(ReferenceEngine& engine, const Case& c,
                const std::map<std::string, LoadedTensor>& capture) {
  const auto& cfg = engine.config();
  engine.Reset();
  AppendOptions options;
  options.taps = AllLayers(cfg);
  TapOutput taps;
  engine.Append(c.ids, options, &taps);
  Outcome out;
  const auto& want_taps = capture.at("taps." + c.name).f32;
  const std::size_t per_layer = c.ids.size() * cfg.hidden;
  Expect(taps.layers.size() == cfg.layers && taps.rows == c.ids.size() &&
             taps.hidden == cfg.hidden,
         "tap output shape for " + c.name);
  for (const auto& layer : taps.layers) {
    const std::vector<float> want(
        want_taps.begin() +
            static_cast<std::ptrdiff_t>(layer.layer * per_layer),
        want_taps.begin() +
            static_cast<std::ptrdiff_t>((layer.layer + 1) * per_layer));
    const double e = RelL2(layer.values, want);
    if (e > out.worst_tap) {
      out.worst_tap = e;
      out.worst_where = c.name + " tap " + std::to_string(layer.layer);
    }
  }
  out.logits = RelL2(engine.AllLogits(), capture.at("logits." + c.name).f32);
  for (std::size_t g = 0; g < kGreedy; ++g) {
    const auto id = Argmax(engine.LastLogits());
    if (id == c.greedy[g])
      ++out.greedy_ok;
    const std::int32_t one[1] = {id};
    engine.Append(one, {}, nullptr);
  }
  return out;
}

Outcome CompareAll(ReferenceEngine& engine, const std::vector<Case>& cases,
                   const std::map<std::string, LoadedTensor>& capture) {
  Outcome total;
  for (const auto& c : cases) {
    const auto o = Compare(engine, c, capture);
    if (o.worst_tap > total.worst_tap) {
      total.worst_tap = o.worst_tap;
      total.worst_where = o.worst_where;
    }
    total.logits = std::max(total.logits, o.logits);
    total.greedy_ok += o.greedy_ok;
  }
  return total;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: reference_tiny_test <tiny fixture dir>\n";
      return 2;
    }
    const fs::path dir = argv[1];
    const auto fp32 = ReadSmallSafetensors(dir / "capture_fp32.safetensors");
    const auto bf16 = ReadSmallSafetensors(dir / "capture_bf16.safetensors");
    auto engine = ReferenceEngine::Load(dir / "model");
    const auto& cfg = engine->config();
    Expect(cfg.layers == 8 && cfg.hidden == 48 && cfg.window == 8 &&
               cfg.vocab == 256,
           "tiny config dimensions");

    std::vector<Case> cases;
    for (const char* name : {"short", "window"}) {
      Case c;
      c.name = name;
      for (const auto v : fp32.at(std::string("ids.") + name).i64)
        c.ids.push_back(static_cast<std::int32_t>(v));
      c.greedy = fp32.at(std::string("greedy.") + name).i64;
      cases.push_back(std::move(c));
    }
    Expect(cases[0].ids.size() == 12 && cases[1].ids.size() == 24 &&
               cases[1].ids.size() > cfg.window,
           "case lengths");

    // 1. Faithful graph against the FP32 capture.
    for (const auto& c : cases) {
      const auto o = Compare(*engine, c, fp32);
      std::cout << c.name << ": worst tap rel L2 " << o.worst_tap << " ("
                << o.worst_where << "), logits rel L2 " << o.logits
                << ", greedy " << o.greedy_ok << "/" << kGreedy << "\n";
      Expect(o.worst_tap <= kTolerance, c.name + ": every tap within 1e-5");
      Expect(o.logits <= kTolerance, c.name + ": logits within 1e-5");
      Expect(o.greedy_ok == kGreedy, c.name + ": greedy ids equal");
    }

    // 2. The mask as transformers builds it: window `window`, query included.
    {
      const auto& mask = fp32.at("mask.window");
      const std::size_t n = mask.shape.at(0);
      bool same = n == 24 && mask.shape.at(1) == n;
      for (std::size_t q = 0; same && q < n; ++q)
        for (std::size_t k = 0; k < n; ++k)
          if ((mask.u8[q * n + k] != 0) !=
              AttendsTo(LayerKind::kSliding, cfg.window, q, k))
            same = false;
      Expect(same, "sliding mask equals create_sliding_window_causal_mask");
      Expect(AttendsTo(LayerKind::kSliding, 8, 20, 13) &&
                 !AttendsTo(LayerKind::kSliding, 8, 20, 12) &&
                 AttendsTo(LayerKind::kFull, 8, 20, 0) &&
                 !AttendsTo(LayerKind::kFull, 8, 20, 21),
             "mask boundary: query 20, window 8 sees keys 13..20");
    }

    // 3. The BF16 capture is the same graph at BF16 precision: loose check.
    {
      const auto o = CompareAll(*engine, cases, bf16);
      std::cout << "vs bf16 capture: worst tap rel L2 " << o.worst_tap
                << ", logits " << o.logits << "\n";
      Expect(o.worst_tap < 0.2 && o.logits < 0.2,
             "FP32 reference is near the BF16 capture");
    }

    // 4. Incremental append equals one full append (1 token and 5-token
    // chunks).
    for (const auto& c : cases) {
      engine->Reset();
      TapOutput full_taps;
      AppendOptions all;
      all.taps = AllLayers(cfg);
      engine->Append(c.ids, all, &full_taps);
      const auto full_logits = engine->AllLogits();
      for (const std::size_t chunk : {std::size_t{1}, std::size_t{5}}) {
        engine->Reset();
        std::vector<std::vector<float>> taps(cfg.layers);
        std::vector<float> logits;
        for (std::size_t at = 0; at < c.ids.size(); at += chunk) {
          const std::size_t n = std::min(chunk, c.ids.size() - at);
          TapOutput t;
          engine->Append(std::span(c.ids).subspan(at, n), all, &t);
          for (const auto& layer : t.layers)
            taps[layer.layer].insert(taps[layer.layer].end(),
                                     layer.values.begin(), layer.values.end());
          const auto part = engine->AllLogits();
          logits.insert(logits.end(), part.begin(), part.end());
        }
        double worst = RelL2(logits, full_logits);
        for (const auto& layer : full_taps.layers)
          worst = std::max(worst, RelL2(taps[layer.layer], layer.values));
        std::cout << c.name << ": chunk " << chunk << " vs full: " << worst
                  << "\n";
        Expect(worst <= 1e-6, c.name + ": chunk " + std::to_string(chunk) +
                                  " equals full append");
        Expect(engine->Length() == c.ids.size(), "length after chunked append");
      }
      // Truncate and re-append reproduces the logits.
      engine->Reset();
      engine->Append(c.ids, {}, nullptr);
      engine->Truncate(7);
      Expect(engine->Length() == 7, "length after truncate");
      engine->Append(std::span(c.ids).subspan(7), {}, nullptr);
      Expect(
          RelL2(engine->LastLogits(),
                std::vector<float>(
                    full_logits.end() - static_cast<std::ptrdiff_t>(cfg.vocab),
                    full_logits.end())) <= 1e-6,
          c.name + ": truncate then append equals full");
    }

    // 5. Overrides replace the row after the embedding norm; the last-row tap.
    {
      const auto& c = cases[0];
      std::vector<std::int32_t> swapped = c.ids;
      swapped[5] = 77;
      engine->Reset();
      engine->Append(swapped, {}, nullptr);
      const auto want = engine->LastLogits();
      const auto row = engine->EmbeddingRow(77);
      const EmbeddingOverride ov[1] = {{5, row}};
      AppendOptions options;
      options.overrides = ov;
      options.taps.layer_mask =
          (std::uint64_t{1} << 3) | (std::uint64_t{1} << 7);
      options.taps.rows = TapRows::kLast;
      TapOutput t;
      engine->Reset();
      engine->Append(c.ids, options, &t);
      Expect(RelL2(engine->LastLogits(), want) <= 1e-6,
             "override equals the token's input row");
      Expect(t.rows == 1 && t.layers.size() == 2 && t.layers[0].layer == 3 &&
                 t.layers[1].layer == 7 &&
                 t.layers[0].values.size() == cfg.hidden,
             "last-row tap layout");
      const auto& all = fp32.at("taps.short").f32;
      // Layer 7's last row of the *unmodified* prompt must differ from the
      // override run.
      const std::vector<float> plain(
          all.begin() + static_cast<std::ptrdiff_t>((7 * 12 + 11) * cfg.hidden),
          all.begin() +
              static_cast<std::ptrdiff_t>((7 * 12 + 12) * cfg.hidden));
      Expect(RelL2(t.layers[1].values, plain) > 1e-3,
             "override changes the residual");
      bool refused = false;
      try {
        const EmbeddingOverride bad[1] = {{99, row}};
        AppendOptions b;
        b.overrides = bad;
        engine->Append(c.ids, b, nullptr);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      Expect(refused, "override index outside ids refused");
    }

    // 6. Head read-out of an external row equals the logits path.
    {
      engine->Reset();
      TapOutput t;
      AppendOptions options;
      options.taps.layer_mask = std::uint64_t{1} << (cfg.layers - 1);
      engine->Append(cases[0].ids, options, &t);
      const auto top = engine->HeadReadout(t.layers[0].values, 1, 3);
      const auto logits = engine->LastLogits();
      Expect(top.size() == 1 && top[0].size() == 3 &&
                 top[0][0].id == Argmax(logits) &&
                 top[0][0].probability >= top[0][1].probability,
             "head read-out top-1 equals argmax of the logits");
    }

    // 7. Negative controls: each single broken term must fail the comparison.
    struct Control {
      const char* name;
      ReferenceFaults faults;
    };
    std::vector<Control> controls(8);
    controls[0] = {"post-norm eps 1e-5", {}};
    controls[0].faults.post_norm_eps = 1e-5;
    controls[1] = {"QK scale dropped", {}};
    controls[1].faults.drop_qk_scale = true;
    controls[2] = {"attention gate dropped", {}};
    controls[2].faults.drop_gate = true;
    controls[3] = {"RoPE on a no-position layer", {}};
    controls[3].faults.rope_on_nope = true;
    controls[4] = {"window off by one (+1)", {}};
    controls[4].faults.window_delta = 1;
    controls[5] = {"softcap dropped", {}};
    controls[5].faults.drop_softcap = true;
    controls[6] = {"embedding norm dropped", {}};
    controls[6].faults.drop_embed_norm = true;
    controls[7] = {"window off by one (-1), extra", {}};
    controls[7].faults.window_delta = -1;
    for (const auto& control : controls) {
      auto broken = ReferenceEngine::Load(dir / "model", control.faults);
      const auto o = CompareAll(*broken, cases, fp32);
      std::cout << "negative control '" << control.name << "': worst tap "
                << o.worst_tap << " logits " << o.logits << " greedy "
                << o.greedy_ok << "/" << 2 * kGreedy << "\n";
      Expect(o.worst() > kTolerance,
             std::string("negative control must fail the 1e-5 comparison: ") +
                 control.name);
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "reference_tiny: ok\n";
  return 0;
}
