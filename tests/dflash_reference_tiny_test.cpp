// Own work (MIT). muse_glimmer.dflash_reference_tiny: the test-only FP32 CPU
// drafter (src/muse_glimmer/draft/dflash_reference.hpp) against the FP32 torch
// graph of tools/reference/make_tiny_dflash.py, written from llama.cpp b11719's
// source, on the tiny drafter GGUF: proposals equal, hidden rows within
// relative L2 1e-5, the C++ dequantizer equal to gguf-py bit for bit,
// incremental context equal to full, truncation equal to fresh, and three
// negative controls that must fail the same gate.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/draft/dflash_dequant.hpp"
#include "muse_glimmer/draft/dflash_reference.hpp"
#include "tests/support/capture_io.hpp"
#include "tests/support/tiny_dflash_host.hpp"

namespace {
using namespace muse_glimmer;
using namespace muse_glimmer::testing;

constexpr double kGate = 1e-5;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

double RelL2(const std::vector<float>& got, const std::vector<float>& want) {
  Require(got.size() == want.size(), "relative L2 over different sizes");
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    num += d * d;
    den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

DflashConfig TinyConfig() {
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

struct Scenario {
  const char* name;
  std::uint32_t context;
  TokenId anchor;
  std::uint32_t n;
};
constexpr Scenario kA{"A", 20, 11, 3}, kB{"B", 20, 300, 1}, kC{"C", 5, 9, 3},
    kD{"D", 13, 300, 2}, kE{"E", 9, 1, 3};

struct Outcome {
  std::vector<TokenId> ids;
  std::vector<float> hidden;
};

Outcome Run(DflashReference& ref, TinyDraftHost& host, const Scenario& s) {
  Outcome out;
  out.ids = ref.Propose(s.anchor, s.context, s.n, host);
  out.hidden = ref.LastHidden();
  return out;
}

void CheckAgainst(const Outcome& got, const testing::Safetensors& capture,
                  const Scenario& s, const std::string& label) {
  const auto want_hidden = capture.Floats(std::string("hidden.") + s.name);
  const auto want_ids = capture.Ints(std::string("proposals.") + s.name);
  const double error = RelL2(got.hidden, want_hidden);
  std::printf("  %-34s hidden rel L2 %.3e\n", label.c_str(), error);
  Require(error <= kGate, label + ": hidden rel L2 " + std::to_string(error) +
                              " above " + std::to_string(kGate));
  Require(std::vector<TokenId>(want_ids.begin(), want_ids.end()) == got.ids,
          label + ": proposals differ");
}

void Throws(const std::function<void()>& call, const std::string& label) {
  bool threw = false;
  try {
    call();
  } catch (const std::exception&) {
    threw = true;
  }
  Require(threw, label + " did not throw");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::cerr << "usage: dflash_reference_tiny_test <fixture directory>\n";
      return 2;
    }
    const std::filesystem::path directory = argv[1];
    std::string error;
    const auto files = DflashFiles::OpenWithExpectation(
        directory / "tiny_dflash.gguf", TinyConfig(), &error);
    Require(files != nullptr, "tiny drafter file: " + error);
    const testing::Safetensors capture(directory /
                                       "dflash_capture_fp32.safetensors");
    TinyDraftHost host;
    const std::size_t layers = files->config().target_layers.size();

    // 1. The C++ dequantizer equals gguf-py bit for bit on three row ranges.
    {
      const auto equal_bits = [](const std::vector<float>& a,
                                 const std::vector<float>& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
      };
      std::vector<float> rows(2 * 512);
      draft_testing::DequantizeQ4K(files->fc().data, rows.data(), rows.size());
      Require(equal_bits(rows, capture.Floats("deq.fc.rows01")),
              "Q4_K dequantization differs from gguf-py");
      std::vector<float> v(2 * 256);
      draft_testing::DequantizeQ6K(files->blocks()[0].attn_v.data, v.data(),
                                   v.size());
      Require(equal_bits(v, capture.Floats("deq.blk0.attn_v.rows01")),
              "Q6_K dequantization differs from gguf-py");
      std::vector<float> down(512);
      const auto* last =
          static_cast<const unsigned char*>(files->blocks()[1].ffn_down.data) +
          255 * 2 * draft_testing::kQ6KBlockBytes;
      draft_testing::DequantizeQ6K(last, down.data(), down.size());
      Require(equal_bits(down, capture.Floats("deq.blk1.ffn_down.row255")),
              "Q6_K last row differs from gguf-py");
      std::puts("  dequantization equals gguf-py bit for bit");
    }

    // 2. Proposals and hidden rows against the torch capture.
    DflashReference ref(*files, 64);
    ref.AppendContext(TinyFeatures(0, 20, layers), 0);
    Require(ref.ContextLength() == 20, "context length after 20 rows");
    const auto a_full = Run(ref, host, kA);
    CheckAgainst(a_full, capture, kA, "A: 20 context rows, n 3");
    CheckAgainst(Run(ref, host, kB), capture, kB, "B: same context, n 1");
    Require(Run(ref, host, kA).hidden == a_full.hidden,
            "Propose does not change the state");

    // 3. Incremental context equals the full one (bit for bit), in any
    // chunking.
    {
      DflashReference chunked(*files, 64);
      chunked.AppendContext(TinyFeatures(0, 7, layers), 0);
      chunked.AppendContext(TinyFeatures(7, 1, layers), 7);
      chunked.AppendContext(TinyFeatures(8, 12, layers), 8);
      const auto got = Run(chunked, host, kA);
      Require(got.hidden == a_full.hidden && got.ids == a_full.ids,
              "chunked context differs from the full one");
      std::puts("  chunked context equals full, bit for bit");
    }

    // 4. Truncation equals a fresh context; re-appending restores the old one.
    ref.Truncate(13);
    Require(ref.ContextLength() == 13, "length after Truncate(13)");
    CheckAgainst(Run(ref, host, kD), capture, kD, "D: truncated to 13, n 2");
    ref.AppendContext(TinyFeatures(13, 7, layers), 13);
    const auto again = Run(ref, host, kA);
    Require(again.hidden == a_full.hidden && again.ids == a_full.ids,
            "truncate then re-append differs from fresh");
    std::puts("  truncate then re-append equals fresh, bit for bit");

    // 5. Short context (window not engaged) and the window boundary.
    {
      DflashReference c(*files, 64);
      c.AppendContext(TinyFeatures(0, 5, layers), 5 - 5);
      CheckAgainst(Run(c, host, kC), capture, kC,
                   "C: 5 rows, window not engaged");
      DflashReference e(*files, 64);
      e.AppendContext(TinyFeatures(0, 9, layers), 0);
      CheckAgainst(Run(e, host, kE), capture, kE, "E: 9 rows, window edge");
    }

    // 6. Misuse is refused.
    {
      DflashReference r(*files, 24);
      r.AppendContext(TinyFeatures(0, 4, layers), 0);
      Throws([&] { r.AppendContext(TinyFeatures(0, 1, layers), 0); },
             "wrong first_position");
      Throws([&] { r.AppendContext(std::vector<float>(100), 4); },
             "wrong row size");
      Throws([&] { r.AppendContext(TinyFeatures(4, 21, layers), 4); },
             "context limit");
      Throws([&] { r.Truncate(5); }, "Truncate past the length");
      Throws([&] { r.Propose(1, 3, 2, host); },
             "position other than the length");
      Throws([&] { r.Propose(1, 4, 0, host); }, "n = 0");
      Throws([&] { r.Propose(1, 4, 4, host); }, "n above block size - 1");
      Throws([&] { r.Propose(5000, 4, 2, host); },
             "anchor outside the vocabulary");
      Require(r.BlockSize() == 4, "block size");
    }

    // 7. Negative controls: each breaks the graph and must miss the capture.
    {
      const auto control = [&](DflashReferenceOptions options,
                               const char* what) {
        DflashReference broken(*files, 64, options);
        broken.AppendContext(TinyFeatures(0, 20, layers), 0);
        const auto got = Run(broken, host, kA);
        const double e = RelL2(got.hidden, capture.Floats("hidden.A"));
        std::printf("  control %-28s hidden rel L2 %.3e (must exceed %.0e)\n",
                    what, e, kGate);
        Require(e > 100 * kGate,
                std::string("negative control passed the gate: ") + what);
      };
      DflashReferenceOptions window;
      window.ignore_window = true;
      control(window, "sliding window ignored");
      DflashReferenceOptions causal;
      causal.causal_block = true;
      control(causal, "causal mask inside the block");
      DflashReferenceOptions no_norm;
      no_norm.skip_enc_norm = true;
      control(no_norm, "enc.output_norm skipped");
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
