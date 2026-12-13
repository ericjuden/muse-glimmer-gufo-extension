// SPDX-License-Identifier: MIT
// muse_glimmer.gguf_reference_tiny: the FP32 CPU reference running from a
// K-quant GGUF (CPU dequantization) against the capture of an independent
// torch graph written from llama.cpp b11719
// (tools/reference/make_tiny_gguf.py). Structure follows
// tests/reference_tiny_test.cpp. TEST ONLY.
//
//   gguf_reference_tiny_test <tiny fixture directory>
//
// Checks: the C++ dequantization equals gguf-py's bit for bit (SHA-256 of every
// tensor's FP32 bytes, and probe blocks of Q6_K and Q8_0); relative L2 <= 1e-5
// on every tap and on the logits of both cases; greedy ids equal; the sliding
// mask equals llama.cpp's; incremental appends equal one full append; the
// DraftHost seam; and negative controls, each of which must break the
// comparison.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/crypto.hpp>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/reference.hpp"
#include "muse_glimmer/reference_dequant.hpp"
#include "muse_glimmer/reference_gguf.hpp"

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

std::string HexOf(const std::vector<std::uint8_t>& bytes) {
  static const char* digits = "0123456789abcdef";
  std::string s;
  for (const auto b : bytes) {
    s.push_back(digits[b >> 4U]);
    s.push_back(digits[b & 15U]);
  }
  return s;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

constexpr double kTolerance = 1e-5;
constexpr std::size_t kGreedy = 8;

struct Case {
  std::string name;
  std::vector<std::int32_t> ids;
  std::vector<std::int64_t> greedy;
};

using Capture = std::map<std::string, LoadedTensor>;

TapRequest AllLayers(const ReferenceConfig& c) {
  TapRequest r;
  r.layer_mask = (std::uint64_t{1} << c.layers) - 1;
  r.rows = TapRows::kAll;
  return r;
}

struct Outcome {
  double worst_tap = 0;
  double logits = 0;
  std::size_t greedy_ok = 0;
  std::string worst_where;
  double worst() const { return std::max(worst_tap, logits); }
};

Outcome Compare(ReferenceEngine& engine, const Case& c,
                const Capture& capture) {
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
    if (!(e <= out.worst_tap)) {  // also catches NaN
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
                   const Capture& capture) {
  Outcome total;
  for (const auto& c : cases) {
    const auto o = Compare(engine, c, capture);
    if (!(o.worst_tap <= total.worst_tap)) {
      total.worst_tap = o.worst_tap;
      total.worst_where = o.worst_where;
    }
    if (!(o.logits <= total.logits))
      total.logits = o.logits;
    total.greedy_ok += o.greedy_ok;
  }
  return total;
}

// The C++ dequantization against gguf-py, bit for bit.
void CheckDequantization(const GgufFile& gguf, const Capture& capture) {
  std::size_t checked = 0;
  std::set<std::string> types;
  for (const auto& t : gguf.tensors()) {
    const auto values = gguf.Dequantize(t);
    const auto bytes = std::as_bytes(std::span(values));
    const auto digest = gufo::crypto::Sha256Hex(std::span(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
    const auto it = capture.find("sha256." + t.name);
    std::string want = it == capture.end() ? "" : HexOf(it->second.u8);
    Expect(!want.empty() && digest == want, "dequantization of " + t.name +
                                                " (" + GgmlTypeName(t.type) +
                                                ") equals gguf-py bit for bit");
    types.insert(GgmlTypeName(t.type));
    ++checked;
  }
  Expect(checked == 2 + 1 + 14 * 8, "every tensor of the file was checked");
  Expect(types == std::set<std::string>({"F32", "Q4_K", "Q5_K"}),
         "the fixture holds exactly the tensor types F32, Q4_K and Q5_K");
  // Probes for the two other types the real files hold.
  for (const char* tag : {"q6_k", "q8_0"}) {
    const auto& blocks = capture.at(std::string("probe.") + tag + ".blocks").u8;
    const auto& want = capture.at(std::string("probe.") + tag + ".fp32").f32;
    std::vector<float> got(want.size());
    if (std::string(tag) == "q6_k")
      DequantizeQ6K(blocks.data(), got.data(), got.size());
    else
      DequantizeQ8_0(blocks.data(), got.data(), got.size());
    Expect(SameBits(got, want),
           std::string("probe ") + tag + " equals gguf-py bit for bit");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: gguf_reference_tiny_test <tiny fixture dir>\n";
      return 2;
    }
    const fs::path dir = argv[1];
    const auto capture =
        ReadSmallSafetensors(dir / "tiny_q4_capture.safetensors");
    const auto gguf = GgufFile::Open(dir / "tiny_q4.gguf");

    // 0. The file is what the plan says: architecture, keys, tensor set.
    {
      Expect(gguf.Text("general.architecture") == "muse-glimmer",
             "architecture");
      Expect(gguf.tensors().size() == 115, "tensor count 3 + 14 x 8");
      std::set<std::string> q5;
      for (const auto& t : gguf.tensors())
        if (t.type == GgmlType::kQ5_K)
          q5.insert(t.name);
      Expect(q5 == std::set<std::string>({"output.weight",
                                          "blk.2.attn_output.weight",
                                          "blk.5.attn_output.weight"}),
             "Q5_K tensors are output.weight and two attn_output");
      Expect(
          gguf.Number("muse-glimmer.attention.sliding_window_pattern") == 4 &&
              gguf.Number("muse-glimmer.attention.sliding_window") == 8 &&
              gguf.Number("muse-glimmer.final_logit_softcapping") == 20.0,
          "metadata values");
    }
    const auto config = ReadGgufReferenceConfig(gguf);
    Expect(config.layers == 8 && config.hidden == 256 && config.heads == 2 &&
               config.kv_heads == 1 && config.head_dim == 128 &&
               config.mlp == 512 && config.vocab == 512 && config.window == 8,
           "tiny GGUF dimensions");
    Expect(config.kinds[0] == LayerKind::kSliding &&
               config.kinds[2] == LayerKind::kSliding &&
               config.kinds[3] == LayerKind::kFull &&
               config.kinds[7] == LayerKind::kFull &&
               config.layer_rope_theta[3] == 0.0 &&
               config.layer_rope_theta[4] > 0.0,
           "sliding pattern 4: layers 3 and 7 are full attention without RoPE");

    // 1. Dequantization equals gguf-py bit for bit.
    CheckDequantization(gguf, capture);

    auto engine = LoadGgufReference(dir / "tiny_q4.gguf");
    std::vector<Case> cases;
    for (const char* name : {"short", "window"}) {
      Case c;
      c.name = name;
      for (const auto v : capture.at(std::string("ids.") + name).i64)
        c.ids.push_back(static_cast<std::int32_t>(v));
      c.greedy = capture.at(std::string("greedy.") + name).i64;
      cases.push_back(std::move(c));
    }
    Expect(cases[0].ids.size() == 12 && cases[1].ids.size() == 24 &&
               cases[1].ids.size() > config.window,
           "case lengths");

    // 2. The faithful graph against the FP32 capture.
    for (const auto& c : cases) {
      const auto o = Compare(*engine, c, capture);
      std::cout << c.name << ": worst tap rel L2 " << o.worst_tap << " ("
                << o.worst_where << "), logits rel L2 " << o.logits
                << ", greedy " << o.greedy_ok << "/" << kGreedy << "\n";
      Expect(o.worst_tap <= kTolerance, c.name + ": every tap within 1e-5");
      Expect(o.logits <= kTolerance, c.name + ": logits within 1e-5");
      Expect(o.greedy_ok == kGreedy, c.name + ": greedy ids equal");
    }

    // 3. The sliding mask equals llama_hparams::is_masked_swa (STANDARD).
    {
      const auto& mask = capture.at("mask.window");
      const std::size_t n = mask.shape.at(0);
      bool same = n == 24 && mask.shape.at(1) == n;
      for (std::size_t q = 0; same && q < n; ++q)
        for (std::size_t k = 0; k < n; ++k)
          if ((mask.u8[q * n + k] != 0) !=
              AttendsTo(LayerKind::kSliding, config.window, q, k))
            same = false;
      Expect(same, "sliding mask equals llama.cpp's is_masked_swa");
    }

    // 4. Incremental append (1 token and 5-token chunks) equals one full
    // append.
    for (const auto& c : cases) {
      engine->Reset();
      TapOutput full_taps;
      AppendOptions all;
      all.taps = AllLayers(config);
      engine->Append(c.ids, all, &full_taps);
      const auto full_logits = engine->AllLogits();
      for (const std::size_t chunk : {std::size_t{1}, std::size_t{5}}) {
        engine->Reset();
        std::vector<std::vector<float>> taps(config.layers);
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
      }
      engine->Reset();
      engine->Append(c.ids, {}, nullptr);
      engine->Truncate(7);
      engine->Append(std::span(c.ids).subspan(7), {}, nullptr);
      Expect(RelL2(engine->LastLogits(),
                   std::vector<float>(
                       full_logits.end() -
                           static_cast<std::ptrdiff_t>(config.vocab),
                       full_logits.end())) <= 1e-6,
             c.name + ": truncate then append equals full");
    }

    // 5. DraftHost: EmbedRows is the layer-0 input; HeadArgmax is the target's
    // output.weight on already-normed rows, checked against the dequantized
    // tensor straight from the file.
    {
      DraftHost& host = *engine;
      const std::vector<TokenId> ids = {3, 77, 400};
      const auto rows = host.EmbedRows(ids);
      bool same = rows.size() == ids.size() * config.hidden;
      for (std::size_t i = 0; same && i < ids.size(); ++i)
        same =
            SameBits(std::vector<float>(rows.begin() + i * config.hidden,
                                        rows.begin() + (i + 1) * config.hidden),
                     engine->EmbeddingRow(ids[i]));
      Expect(same, "EmbedRows equals the reference input rows");
      const auto head = gguf.Dequantize(*gguf.FindTensor("output.weight"));
      const auto got = host.HeadArgmax(rows, ids.size());
      bool ok = got.size() == ids.size();
      for (std::size_t r = 0; ok && r < ids.size(); ++r) {
        std::size_t best = 0;
        double best_value = -INFINITY;
        for (std::size_t v = 0; v < config.vocab; ++v) {
          double dot = 0;
          for (std::size_t i = 0; i < config.hidden; ++i)
            dot += static_cast<double>(rows[r * config.hidden + i]) *
                   static_cast<double>(head[v * config.hidden + i]);
          if (dot > best_value) {
            best_value = dot;
            best = v;
          }
        }
        ok = got[r] == static_cast<TokenId>(best);
      }
      Expect(ok, "HeadArgmax equals argmax over the dequantized output.weight");
      bool refused = false;
      try {
        const std::vector<TokenId> bad = {512};
        (void)host.EmbedRows(bad);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      Expect(refused, "EmbedRows refuses an id outside the vocabulary");
    }

    // 6. Negative controls: each single broken term must fail the comparison.
    struct Control {
      const char* name;
      ReferenceFaults faults;
      bool required;  // the four named in the work package
    };
    std::vector<Control> controls(8);  // `required` marks the package's four
    controls[0] = {"q-norm weight ignored", {}, true};
    controls[0].faults.ignore_q_norm_weight = true;
    controls[1] = {"post-norm eps 1e-5 (llama.cpp hard-codes 1e-8)", {}, true};
    controls[1].faults.post_norm_eps = 1e-5;
    controls[2] = {"attention gate dropped", {}, true};
    controls[2].faults.drop_gate = true;
    controls[3] = {"Q5_K tensor read as Q4_K", {}, true};
    controls[3].faults.q5k_as_q4k = true;
    controls[4] = {"RoPE on a no-position layer", {}, false};
    controls[4].faults.rope_on_nope = true;
    controls[5] = {"window off by one (+1)", {}, false};
    controls[5].faults.window_delta = 1;
    controls[6] = {"softcap dropped", {}, false};
    controls[6].faults.drop_softcap = true;
    controls[7] = {"embedding norm dropped", {}, false};
    controls[7].faults.drop_embed_norm = true;
    for (const auto& control : controls) {
      auto broken = LoadGgufReference(dir / "tiny_q4.gguf", control.faults);
      const auto o = CompareAll(*broken, cases, capture);
      std::cout << "negative control '" << control.name << "': worst tap "
                << o.worst_tap << " logits " << o.logits << " greedy "
                << o.greedy_ok << "/" << 2 * kGreedy << "\n";
      // Written so that a NaN counts as failing the comparison.
      Expect(!(o.worst_tap <= kTolerance && o.logits <= kTolerance),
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
  std::cout << "gguf_reference_tiny: ok\n";
  return 0;
}
