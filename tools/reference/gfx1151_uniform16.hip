// SPDX-License-Identifier: MIT
// Compare two schedules for verified 1.5 Q4_K groups with FP32 inputs.
// Use only the pinned Unsloth file and compiler flags in docs/DFLASH2.md.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

#include "../../third_party/gufo-qwen-kernels/small_batch_gemm.hpp"

namespace {
using namespace muse_glimmer::gufo_kernels;

void Check(hipError_t error) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(error));
    std::exit(2);
  }
}

// First layer's matrices and the first 65536 rows of output.weight.
// Coefficients count each shape's occurrences in a 52-layer forward.
struct Shape {
  const char* name;
  int m, k;
  double count;
  std::streamoff offset;
};
constexpr Shape shapes[] = {
    {"gate/up", 19968, 6656, 104, 1600845920},
    {"down", 6656, 19968, 52, 1526085728},
    {"q/gate", 4096, 6656, 104, 1782076512},
    {"o", 6656, 4096, 52, 1766740064},
    {"k/v", 256, 6656, 104, 1765781600},
    {"head", 65536, 6656, 202048.0 / 65536, 13123680},
};

void Measure(std::ifstream& file, Shape s, double (&total)[2]) {
  const auto [name, m, k, count, offset] = s;
  std::vector<Q4KBlock> blocks(m * k / 256);
  const auto bytes = blocks.size() * sizeof(Q4KBlock);
  file.seekg(offset);
  if (!file.read(reinterpret_cast<char*>(blocks.data()), bytes))
    std::exit(3);
  for (const auto& b : blocks) {
    const unsigned d = b.scales[0] & 63u, z = b.scales[4] & 63u;
    for (int j = 0; j < 4; ++j)
      if (b.scales[j] != (d | ((d & 48) << 2)) ||
          b.scales[j + 4] != (z | ((z & 48) << 2)) ||
          b.scales[j + 8] != ((d & 15) | ((z & 15) << 4)))
        std::exit(4);
  }
  std::mt19937 rng(12345);
  std::normal_distribution<float> normal(0, 1);
  std::vector<float> input(16 * k), reference(16 * m), trial(16 * m);
  for (int i = 0; i < 16 * k; ++i)
    input[i] = normal(rng) * (i / k + 1.F) * 0.1F;
  Q4KBlock* w;
  float *x, *y;
  Check(hipMalloc(&w, bytes));
  Check(hipMalloc(&x, input.size() * sizeof(float)));
  const auto output_bytes = reference.size() * sizeof(float);
  Check(hipMalloc(&y, output_bytes));
  Check(hipMemcpy(w, blocks.data(), bytes, hipMemcpyHostToDevice));
  Check(hipMemcpy(x, input.data(), input.size() * sizeof(float),
                  hipMemcpyHostToDevice));
  auto launch = [&]<bool Full>() {
    SmallBatchKQuantExactFp32GEMMKernel<8, 16, 6, core::GgmlType::kQ4_K, 1, 4,
                                        1, true, 1, 64, 32, true, false, false,
                                        true, Full>
        <<<(m + 47) / 48, 256>>>(w, x, y, m, k);
  };
  launch.operator()<false>();
  Check(hipGetLastError());
  Check(hipMemcpy(reference.data(), y, output_bytes, hipMemcpyDeviceToHost));
  Check(hipMemset(y, 255, output_bytes));
  launch.operator()<true>();
  Check(hipGetLastError());
  Check(hipMemcpy(trial.data(), y, output_bytes, hipMemcpyDeviceToHost));
  if (std::memcmp(reference.data(), trial.data(), output_bytes) != 0) {
    std::fprintf(stderr, "%s: output bits differ\n", name);
    std::exit(5);
  }
  hipEvent_t start, end;
  Check(hipEventCreate(&start));
  Check(hipEventCreate(&end));
  const int repeats = std::max(1, int(48000000 / bytes));
  std::array<float, 20> times[2];
  for (int i = 0; i < 40; ++i) {
    const bool full = i % 4 == 1 || i % 4 == 2;
    Check(hipEventRecord(start));
    for (int j = 0; j < repeats; ++j) {
      if (full)
        launch.operator()<true>();
      else
        launch.operator()<false>();
    }
    Check(hipEventRecord(end));
    Check(hipEventSynchronize(end));
    Check(hipEventElapsedTime(&times[full][i / 2], start, end));
  }
  std::printf("%s bits equal", name);
  for (int i = 0; i < 2; ++i) {
    auto& t = times[i];
    std::sort(t.begin(), t.end());
    const double median = (t[9] + t[10]) / (2 * repeats);
    std::printf(" %.6f ms", median);
    total[i] += count * median;
  }
  std::puts("");
  Check(hipEventDestroy(start));
  Check(hipEventDestroy(end));
  Check(hipFree(w));
  Check(hipFree(x));
  Check(hipFree(y));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || std::filesystem::file_size(argv[1]) != 15686273120ULL) {
    std::fprintf(stderr, "expected Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf\n");
    return 1;
  }
  std::ifstream file(argv[1], std::ios::binary);
  double total[2] = {};
  for (auto shape : shapes)
    Measure(file, shape, total);
  std::printf("Weighted projection time ratio %.5f\n", total[1] / total[0]);
}
