// muse_glimmer.dflash_plan (own work, MIT): the device drafter's memory claim
// (src/muse_glimmer/draft/hip/drafter_plan.hpp), CPU only. The released
// drafter's numbers: 1,618,131,968 tensor bytes (dflash_files_real), 20 KiB
// of binary16 K/V per context position (5 layers x K and V x 8 KV heads x
// 128), and the line printed before any allocation. With --real the tensor
// bytes come from the released file's header (GUFO_MUSE_GLIMMER_GGUF, the
// directory holding dflash-kquant.gguf; exit 77 when it is unset).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/hip/drafter_plan.hpp"
#include "tests/support/muse_files_env.hpp"

namespace {
using namespace muse_glimmer;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

constexpr std::uint64_t kReleasedTensorBytes = 1'618'131'968ULL;

}  // namespace

int main(int argc, char** argv) {
  try {
    DflashConfig released;
    std::uint64_t weights = kReleasedTensorBytes;
    if (argc > 1 && std::strcmp(argv[1], "--real") == 0) {
      const auto drafter = muse_test::DflashFile();
      if (!drafter) {
        std::cout << "GUFO_MUSE_GLIMMER_DFLASH (or GUFO_MUSE_GLIMMER_GGUF) "
                     "unset; skipped\n";
        return 77;
      }
      std::string error;
      const auto files = DflashFiles::Open(*drafter, &error);
      Require(files != nullptr, "drafter file: " + error);
      released = files->config();
      weights = files->tensor_bytes();
      const bool q8 =
          released.dflash2 && files->fc().type == gufo::core::GgmlType::kQ8_0;
      Require(weights == (q8                 ? 2946440192ULL
                          : released.dflash2 ? 1870902272ULL
                                             : kReleasedTensorBytes),
              "tensor bytes of the released file");
    }
    const auto f16 = draft_plan::PlanMemory(released, weights, 8192, false);
    Require(f16.per_position == 20480,
            "binary16 K/V per position is not 20 KiB");
    Require(f16.kv_cache == 20480ULL * (8192 + 16), "K/V cache bytes");
    Require(f16.rope_tables == 2ULL * (8192 + 16) * 64 * 4, "RoPE table bytes");
    // 64 x 33280 + 2 x 64 x 6656 + 2 x 64 x 1024 + 16 x 6656 + 2 x 16 x 4096
    // + 2 x 16 x 19968 floats.
    const auto logits = released.dflash2 ? 16ULL * 202048 * 4 : 0ULL;
    Require(f16.activations == 4ULL * 3'989'504 + logits, "activation bytes");
    DflashConfig second;
    second.dflash2 = true;
    const auto second_plan =
        draft_plan::PlanMemory(second, 1870902272ULL, 8192, false);
    Require(second_plan.activations == 4ULL * (3'989'504 + 16 * 202048),
            "DFlash-2 head logits are in the memory plan");
    Require(f16.Total() ==
                weights + f16.kv_cache + f16.rope_tables + f16.activations,
            "total");
    const auto f32 = draft_plan::PlanMemory(released, weights, 8192, true);
    Require(f32.per_position == 2 * f16.per_position, "FP32 K/V per position");
    const auto big = draft_plan::PlanMemory(released, weights, 32768, false);
    Require(big.kv_cache - f16.kv_cache == 20480ULL * (32768 - 8192),
            "K/V grows by 20 KiB per position");
    std::cout << draft_plan::DescribeMemory(f16, 8192, false) << "\n";
    std::cout << draft_plan::DescribeMemory(big, 32768, false) << "\n";
    const DflashConfig c;
    Require(c.TapLayers() == std::vector<std::uint32_t>({1, 13, 25, 37, 49}),
            "tap layers");
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
