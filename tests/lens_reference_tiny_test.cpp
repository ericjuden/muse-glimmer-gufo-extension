// SPDX-License-Identifier: MIT
// muse_glimmer.lens_reference_tiny: the lens read-out on the tiny model through
// the CPU reference engine (P3) and the scalar J applier, against the python
// readout of tools/reference/make_lens_fixtures.py (float64 numpy on the
// transformers captures). TEST ONLY: nothing here is a source of a provider.
//
//   lens_reference_tiny_test <tiny fixture directory> <lens fixture directory>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "muse_glimmer/lens/half.hpp"
#include "muse_glimmer/lens/lens_file.hpp"
#include "muse_glimmer/lens/lens_reference.hpp"
#include "muse_glimmer/lens/lens_service.hpp"
#include "muse_glimmer/reference.hpp"

namespace {
using namespace muse_glimmer;
using namespace muse_glimmer::lens;
namespace fs = std::filesystem;
using gufo::json::Value;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

constexpr double kProbTolerance = 1e-5;
constexpr std::size_t kD = 48;

std::string Slurp(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::cerr << "cannot open " << path << "\n";
    std::exit(1);
  }
  std::ostringstream t;
  t << in.rdbuf();
  return t.str();
}

class FakeCodec final : public TokenCodec {
public:
  std::vector<std::int32_t> EncodeText(std::string_view text) override {
    std::vector<std::int32_t> ids = {
        0};  // BOS first, as the real tokenizer does
    for (const char c : text)
      ids.push_back(static_cast<unsigned char>(c) % 256);
    return ids;
  }
  std::vector<std::int32_t> EncodeChat(const std::vector<ChatText>& m,
                                       bool gen) override {
    std::vector<std::int32_t> ids = {0};
    for (const auto& x : m) {
      ids.push_back(static_cast<std::int32_t>(x.role.size()));
      for (const char c : x.content)
        ids.push_back(static_cast<unsigned char>(c) % 256);
    }
    if (gen)
      ids.push_back(7);
    return ids;
  }
  std::string TokenText(std::int32_t id) override {
    return "t" + std::to_string(id);
  }
};

// y = J^T h: the wrong orientation, a negative control.
class TransposedApplier final : public JApplier {
public:
  explicit TransposedApplier(LensFile l) : lens_(std::move(l)) {}
  void Apply(std::uint32_t layer, std::span<const float> rows,
             std::size_t count, std::vector<float>* out) override {
    const auto j = lens_.J(layer);
    out->assign(count * kD, 0.0F);
    for (std::size_t r = 0; r < count; ++r)
      for (std::size_t i = 0; i < kD; ++i) {
        double acc = 0;
        for (std::size_t k = 0; k < kD; ++k)
          acc += static_cast<double>(HalfToFloat(j[k * kD + i])) *
                 rows[r * kD + k];
        (*out)[r * kD + i] = static_cast<float>(acc);
      }
  }

private:
  LensFile lens_;
};

// y = h: J = identity, or "the lens skipped".
class IdentityApplier final : public JApplier {
public:
  void Apply(std::uint32_t, std::span<const float> rows, std::size_t,
             std::vector<float>* out) override {
    out->assign(rows.begin(), rows.end());
  }
};

ServiceConfig TinyConfig() {
  ServiceConfig c;
  c.model_id = "tiny";
  c.shape.d_model = kD;
  c.shape.vocab = 256;
  c.shape.source_layers = {0, 1, 2, 3, 4, 5, 6};
  c.shape.anchor_layer = 7;
  c.n_prompts = 5;
  return c;
}

std::string IdsJson(const std::vector<std::int64_t>& ids) {
  std::string s = "[";
  for (std::size_t i = 0; i < ids.size(); ++i)
    s += (i ? "," : "") + std::to_string(ids[i]);
  return s + "]";
}

struct Compared {
  std::size_t rows = 0;
  double worst = 0;
};

Compared CompareTop(const std::vector<TopItem>& got, const Value& want,
                    const std::string& what) {
  Compared c;
  const auto& items = want.find("top")->items();
  Expect(got.size() == items.size(), what + ": top-k length");
  for (std::size_t i = 0; i < std::min(got.size(), items.size()); ++i) {
    Expect(got[i].id == static_cast<std::int32_t>(items[i].member_size("id")),
           what + ": id at rank " + std::to_string(i) + " (got " +
               std::to_string(got[i].id) + ", want " +
               std::to_string(items[i].member_size("id")) + ")");
    const double diff = std::abs(static_cast<double>(got[i].prob) -
                                 items[i].member_double("prob"));
    c.worst = std::max(c.worst, diff);
    Expect(diff <= kProbTolerance, what + ": probability at rank " +
                                       std::to_string(i) + " differs by " +
                                       std::to_string(diff));
    Expect(got[i].token == "t" + std::to_string(got[i].id),
           what + ": token text");
  }
  c.rows = 1;
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr
        << "usage: lens_reference_tiny_test <tiny dir> <lens fixture dir>\n";
    return 2;
  }
  try {
    const fs::path tiny = argv[1], lens_dir = argv[2];
    auto engine = ReferenceEngine::Load(tiny / "model");
    const auto capture =
        ReadSmallSafetensors(tiny / "capture_fp32.safetensors");
    const Value golden =
        gufo::json::parse(Slurp(lens_dir / "golden_readout.json"));
    const LensFile dict =
        LensFile::Open((lens_dir / "lens_dict.pt").string(), kD);
    const LensFile stacked =
        LensFile::Open((lens_dir / "lens_stacked.pt").string(), kD);
    ReferenceJApplier applier(dict), applier_stacked(stacked);
    FakeCodec codec;
    LensService service(*engine, applier, codec, TinyConfig());
    LensService service_stacked(*engine, applier_stacked, codec, TinyConfig());

    double worst_prob = 0;
    std::size_t compared = 0;
    for (const char* name : {"short", "window"}) {
      const Value& c = *golden.find("cases")->find(name);
      std::vector<std::int64_t> ids;
      for (const Value& v : c.find("ids")->items())
        ids.push_back(static_cast<std::int64_t>(v.as_double()));
      std::vector<std::uint32_t> positions;
      for (const Value& v : c.find("positions")->items())
        positions.push_back(static_cast<std::uint32_t>(v.as_size()));
      const std::string where = std::string("case ") + name;

      // The captured ids equal the fixture's own.
      const auto& cap_ids = capture.at(std::string("ids.") + name).i64;
      Expect(cap_ids == ids, where + ": ids match the capture");

      std::string plist = "[";
      for (std::size_t i = 0; i < positions.size(); ++i)
        plist += (i ? "," : "") + std::to_string(positions[i]);
      plist += "]";
      const std::string body = R"({"tokens":)" + IdsJson(ids) +
                               R"(,"positions":)" + plist + R"(,"top_k":10})";
      const Request request = ParseRequest(gufo::json::parse(body));
      const Result result = service.Run(request);

      Expect(result.layers.size() == 7 && result.positions == positions,
             where + ": layers and positions");
      Expect(result.readout.size() == 7 * positions.size(),
             where + ": readout row count");
      const auto& want_rows = c.find("readout")->items();
      Expect(want_rows.size() == result.readout.size(),
             where + ": golden row count");
      for (std::size_t i = 0;
           i < std::min(want_rows.size(), result.readout.size()); ++i) {
        const auto& row = result.readout[i];
        Expect(row.layer == want_rows[i].member_size("layer") &&
                   row.position == want_rows[i].member_size("position"),
               where + ": row order at " + std::to_string(i));
        const auto cmp =
            CompareTop(row.top, want_rows[i],
                       where + " layer " + std::to_string(row.layer) + " pos " +
                           std::to_string(row.position));
        worst_prob = std::max(worst_prob, cmp.worst);
        ++compared;
      }
      const auto& want_model = c.find("model_top")->items();
      Expect(result.model_top.size() == want_model.size(),
             where + ": model_top rows");
      for (std::size_t i = 0;
           i < std::min(want_model.size(), result.model_top.size()); ++i) {
        const auto cmp = CompareTop(result.model_top[i].top, want_model[i],
                                    where + " model_top " + std::to_string(i));
        worst_prob = std::max(worst_prob, cmp.worst);
        ++compared;
      }

      // The stacked file gives the same answer, through the JSON entry point.
      const Value json_a = service.Handle(gufo::json::parse(body));
      const Value json_b = service_stacked.Handle(gufo::json::parse(body));
      Expect(json_a.dump() == json_b.dump(),
             where + ": dict and stacked lens give identical JSON");
      Expect(json_a.find("readout")->size() == 7 * positions.size(),
             where + ": JSON readout rows");
      Expect(json_a.find("lens")->member_size("n_prompts") == 5,
             where + ": lens block");

      // Last-only taps (one row per layer) equal the all-rows result at the
      // last position.
      const std::uint32_t last = static_cast<std::uint32_t>(ids.size() - 1);
      const Result last_only = service.Run(ParseRequest(gufo::json::parse(
          R"({"tokens":)" + IdsJson(ids) + R"(,"top_k":10})")));
      const Result all_rows = service.Run(
          ParseRequest(gufo::json::parse(R"({"tokens":)" + IdsJson(ids) +
                                         R"(,"positions":"all","top_k":10})")));
      Expect(last_only.positions == std::vector<std::uint32_t>({last}),
             where + ": default position is the last");
      bool same = last_only.readout.size() == 7;
      for (std::size_t l = 0; same && l < 7; ++l) {
        const auto& a = last_only.readout[l];
        const auto& b = all_rows.readout[l * ids.size() + last];
        same = a.layer == b.layer && a.position == b.position &&
               a.top.size() == b.top.size();
        for (std::size_t i = 0; same && i < a.top.size(); ++i)
          same = a.top[i].id == b.top[i].id && a.top[i].prob == b.top[i].prob;
      }
      Expect(same,
             where + ": last-row taps equal all-row taps at the last position");
      Expect(all_rows.readout.size() == 7 * ids.size(),
             where + ": positions all");

      // Anchor in the layer list: its row is the model's own, J is not applied.
      const Result with_anchor = service.Run(ParseRequest(gufo::json::parse(
          R"({"tokens":)" + IdsJson(ids) + R"(,"layers":[7,3],"top_k":5})")));
      Expect(with_anchor.layers == std::vector<std::uint32_t>({3, 7}) &&
                 with_anchor.readout.size() == 2,
             where + ": layers sorted with the anchor");
      bool anchor_same = with_anchor.readout[1].top.size() == 5 &&
                         with_anchor.model_top[0].top.size() == 5;
      for (std::size_t i = 0; anchor_same && i < 5; ++i)
        anchor_same = with_anchor.readout[1].top[i].id ==
                          with_anchor.model_top[0].top[i].id &&
                      with_anchor.readout[1].top[i].prob ==
                          with_anchor.model_top[0].top[i].prob;
      Expect(anchor_same, where + ": layer 7 row equals model_top");

      // Negative controls: the wrong orientation and no lens at all must not
      // reproduce the python readout (so the test can tell them apart).
      for (int variant = 0; variant < 2; ++variant) {
        std::unique_ptr<JApplier> bad;
        if (variant == 0)
          bad = std::make_unique<TransposedApplier>(dict);
        else
          bad = std::make_unique<IdentityApplier>();
        LensService broken(*engine, *bad, codec, TinyConfig());
        const Result wrong = broken.Run(request);
        std::size_t top1_equal = 0, top1_total = 0;
        for (std::size_t i = 0; i < wrong.readout.size(); ++i) {
          ++top1_total;
          if (wrong.readout[i].top[0].id ==
              static_cast<std::int32_t>(
                  want_rows[i].find("top")->items()[0].member_size("id")))
            ++top1_equal;
        }
        Expect(top1_equal * 4 < top1_total * 3,
               where + ": negative control " +
                   (variant == 0 ? "J^T" : "identity") + " agrees on " +
                   std::to_string(top1_equal) + " of " +
                   std::to_string(top1_total) + " top-1 ids");
      }

      // J = identity reproduces the model's own distribution at the final
      // layer: head read-out of tap 7 against the softmax of the engine's own
      // logits.
      {
        engine->Reset();
        AppendOptions options;
        options.taps.layer_mask = std::uint64_t{1} << 7;
        options.taps.rows = TapRows::kAll;
        TapOutput taps;
        std::vector<std::int32_t> ids32(ids.begin(), ids.end());
        engine->Append(ids32, options, &taps);
        const std::vector<float> logits = engine->AllLogits();
        std::vector<float> id_rows;
        IdentityApplier identity;
        identity.Apply(7, taps.layers.at(0).values, ids32.size(), &id_rows);
        const auto tops = engine->HeadReadout(id_rows, ids32.size(), 10);
        double worst = 0;
        for (std::size_t t = 0; t < ids32.size(); ++t) {
          const float* row = logits.data() + t * 256;
          const double m = *std::max_element(row, row + 256);
          double sum = 0;
          for (std::size_t v = 0; v < 256; ++v)
            sum += std::exp(static_cast<double>(row[v]) - m);
          std::vector<std::int32_t> order(256);
          for (int v = 0; v < 256; ++v)
            order[v] = v;
          std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                            [&](int a, int b) {
                              return row[a] != row[b] ? row[a] > row[b] : a < b;
                            });
          for (std::size_t i = 0; i < 10; ++i) {
            Expect(tops[t][i].id == order[i],
                   where + ": identity J top-" + std::to_string(i) +
                       " id at position " + std::to_string(t));
            worst = std::max(
                worst,
                std::abs(tops[t][i].probability -
                         std::exp(static_cast<double>(row[order[i]]) - m) /
                             sum));
          }
        }
        Expect(worst <= kProbTolerance,
               where + ": identity J probabilities differ by " +
                   std::to_string(worst));
      }
    }

    // Refusals through the service.
    const auto refuses = [&](const std::string& body, const std::string& code) {
      try {
        (void)service.Handle(gufo::json::parse(body));
        Expect(false, "service accepted " + body);
      } catch (const ContractError& e) {
        Expect(e.code() == code, "service code for " + body + ": " + e.what());
      }
    };
    refuses(R"({"tokens":[1,2,3],"positions":[3]})", "bad_positions");
    refuses(R"({"tokens":[1,2,3],"layers":[9]})", "bad_layers");
    refuses(R"({"tokens":[1,256]})", "bad_tokens");
    refuses(R"({"tokens":[1,2,3],"top_k":51})", "bad_top_k");
    std::string long_ids = R"({"tokens":[)";
    for (int i = 0; i < 300; ++i)
      long_ids += (i ? ",1" : "1");
    refuses(long_ids + "]}",
            "too_long");  // beyond the tiny engine's 256 positions

    // Text and chat go through the codec (BOS first, then the characters).
    const Result text = service.Run(
        ParseRequest(gufo::json::parse(R"({"text":"hello world","top_k":3})")));
    Expect(text.tokens.size() == 12 && text.tokens[0].id == 0 &&
               text.tokens[1].id == 'h',
           "text goes through the codec");
    const Result chat = service.Run(ParseRequest(gufo::json::parse(
        R"({"messages":[{"role":"user","content":"hi"}],"add_generation_prompt":true,"layers":[2],"top_k":3})")));
    Expect(chat.tokens.size() == 5 && chat.tokens.back().id == 7,
           "chat goes through the codec");
    const Value info = service.Handle(gufo::json::parse(R"({"op":"info"})"));
    Expect(info.member_str("model") == "tiny" &&
               info.find("source_layers")->size() == 7,
           "info through the service");

    std::cout << "compared " << compared
              << " top-10 rows against the python readout, worst probability "
                 "difference "
              << worst_prob << " (gate " << kProbTolerance << ")\n";
  } catch (const std::exception& e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << "\n";
    return 1;
  }
  std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failure"
            << (failures == 1 ? "" : "s") << ")\n";
  return failures ? 1 : 0;
}
