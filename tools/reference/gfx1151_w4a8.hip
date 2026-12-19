// SPDX-License-Identifier: MIT
// Standalone gfx1151 projection experiment for the pinned Meta 1.5 target.
// See docs/INT4.md for the digest, build command and measurement limits.
// Kept separate from the provider because this changes activation arithmetic.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

#define HIP(x)                                          \
  do {                                                  \
    auto status = (x);                                  \
    if (status != hipSuccess) {                         \
      fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, \
              hipGetErrorString(status));               \
      exit(2);                                          \
    }                                                   \
  } while (0)
struct alignas(16) Q4 {
  _Float16 d, dmin;
  uint8_t scales[12];
  uint32_t qs[32];
};
static_assert(sizeof(Q4) == 144);
template<typename T>
struct Buf {
  T* p = nullptr;
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  explicit Buf(size_t n) { HIP(hipMalloc(&p, n * sizeof(T))); }
  ~Buf() { HIP(hipFree(p)); }
  void upload(const T* a, size_t n) {
    HIP(hipMemcpy(p, a, n * sizeof(T), hipMemcpyHostToDevice));
  }
  void get(T* a, size_t n) {
    HIP(hipMemcpy(a, p, n * sizeof(T), hipMemcpyDeviceToHost));
  }
};
__device__ __forceinline__ int Dot4(unsigned a, unsigned b, int c) {
  return __builtin_amdgcn_sudot4(false, a, true, b, c, false);
}
// One workgroup computes a single token's scale. Keep input floats in
// registers while the waves reduce max(abs(x)). Eight sums per 256 inputs
// match the low/high nibble pairs consumed by the corresponding dot lanes.
template<int K, int T = 512>
__global__ void quant(const float* __restrict__ x, uint32_t* __restrict__ x8,
                      int* __restrict__ sums, float* __restrict__ scales) {
  const int b = blockIdx.x, t = threadIdx.x;
  x += b * K;
  x8 += b * K / 4;
  sums += b * K / 32;
  float m = 0;
  constexpr int n = (K + 4 * T - 1) / (4 * T);
  float4 values[n];
#pragma unroll
  for (int r = 0; r < n; r++) {
    const int i = t + r * T;
    float4 v = (i < K / 4) ? reinterpret_cast<const float4*>(x)[i]
                           : float4{0, 0, 0, 0};
    m = fmaxf(
        m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    values[r] = v;
  }
  for (int i = 16; i; i /= 2)
    m = fmaxf(m, __shfl_xor(m, i));
  __shared__ float mx[T / 32];
  if (!(t & 31))
    mx[t / 32] = m;
  __syncthreads();
  m = mx[t % (T / 32)];
  for (int i = T / 64; i; i /= 2)
    m = fmaxf(m, __shfl_xor(m, i));
  const float scale = (float)(_Float16)fmaxf(m / 127.f, 0x1p-24f);
  if (!t)
    scales[b] = scale;
#pragma unroll
  for (int r = 0; r < n; r++) {
    const int i = t + r * T;
    if (i < K / 4) {
      unsigned code = 0;
      float4 v = values[r];
      float z[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int a = 0; a < 4; a++) {
        int q = __float2int_rn(z[a] / scale);
        q = max(-127, min(127, q));
        code |= (unsigned(q) & 255u) << (a * 8);
      }
      x8[i] = code;
      int sum = Dot4(0x01010101u, code, 0);
      sum += __shfl_xor(sum, 1);
      sum += __shfl_xor(sum, 2);
      sum += __shfl_xor(sum, 8);
      if (!(t & 11))
        sums[(i / 16) * 2 + (i / 4) % 2] = sum;
    }
  }
}

// Four groups per wave, eight lanes per group. B is the token count
// and R is the number of output channels computed together. The minimum
// correction uses the sum of activation codes for the same 32 entries.
template<int B, int R>
__global__ __launch_bounds__(128) void dot(const Q4* __restrict__ w,
                                           const uint32_t* __restrict__ x8,
                                           const int* __restrict__ sums,
                                           const float* __restrict__ scales,
                                           float* __restrict__ out, int M,
                                           int K) {
  const int t = threadIdx.x, lane = t & 31, lg = lane % 8;
  const int row = (blockIdx.x * 4 + t / 32) * R;
  const int groups = K / 256;
  float acc[R][B] = {};
  for (int g = lane / 8; g < groups; g += 4) {
    uint4 ww[R];
    float d[R], mn[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      auto& blk = w[(row + r) * groups + g];
      ww[r] = reinterpret_cast<const uint4*>(blk.qs)[lg];
      d[r] = float(blk.d);
      mn[r] = float(blk.dmin) * (blk.scales[4] & 63u);
    }
#pragma unroll
    for (int b = 0; b < B; b++) {
      const int tile = (b * groups + g);
      const int p = tile * 16 + (lg / 2) * 4 + lg % 2;
      const uint4 lo = reinterpret_cast<const uint4*>(x8)[p];
      const uint4 hi = reinterpret_cast<const uint4*>(x8)[p + 2];
      const float sum = float(sums[tile * 8 + lg]);
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint4 a = ww[r];
        constexpr unsigned mask = 0x0f0f0f0fu;
        int z0 = Dot4(a.x & mask, lo.x, 0);
        int z1 = Dot4((a.x >> 4) & mask, hi.x, 0);
        z0 = Dot4(a.y & mask, lo.y, z0);
        z1 = Dot4((a.y >> 4) & mask, hi.y, z1);
        z0 = Dot4(a.z & mask, lo.z, z0);
        z1 = Dot4((a.z >> 4) & mask, hi.z, z1);
        z0 = Dot4(a.w & mask, lo.w, z0);
        z1 = Dot4((a.w >> 4) & mask, hi.w, z1);
        acc[r][b] += float(z0 + z1) * d[r] - sum * mn[r];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int b = 0; b < B; b++) {
      float s = acc[r][b];
      for (int i = 16; i; i /= 2)
        s += __shfl_xor(s, i);
      if (!lane)
        out[b * M + row + r] = s * scales[b];
    }
  }
}
// Fixed byte offsets of one layer-0 tensor per shape, plus the first
// 65536 head rows. Never use these offsets to load an arbitrary model.
struct Shape {
  const char* name;
  int M, K, count;
  uint64_t pos;
};
Shape shapes[] = {{"q+gate", 4096, 6656, 104, 1526086048},
                  {"k+v", 256, 6656, 104, 1541421472},
                  {"o", 6656, 4096, 52, 1558673824},
                  {"ffn_up+gate", 19968, 6656, 104, 1574009248},
                  {"ffn_down", 6656, 19968, 52, 1723529632},
                  {"head", 65536, 6656, 1, 769591712}};
constexpr int N = 16;
struct Run {
  Shape s;
  std::vector<Q4> w;
  std::vector<float> x;
  Buf<Q4> dw;
  Buf<float> dx, dy, ds;
  Buf<uint32_t> x8;
  Buf<int> sums;
  Run(Shape shape, std::ifstream& f)
      : s(shape),
        w(size_t(s.M) * s.K / 256),
        x(N * s.K),
        dw(w.size()),
        dx(x.size()),
        dy(N * s.M),
        ds(N),
        x8(x.size() / 4),
        sums(x.size() / 32) {
    f.seekg(s.pos);
    f.read((char*)w.data(), w.size() * sizeof(Q4));
    if (!f) {
      fprintf(stderr, "failed to read %s\n", s.name);
      exit(3);
    }
    // This shortcut relies on Meta's uniform group scales and minima.
    // General Q4_K supports different parameters for every 32 weights.
    for (auto& block : w) {
      const unsigned m = block.scales[4] & 63u;
      for (int j = 0; j < 4; j++)
        if (block.scales[j] != 1 ||
            block.scales[j + 4] != (m | ((m & 48) << 2)) ||
            block.scales[j + 8] != (1 | ((m & 15) << 4))) {
          puts("nonuniform block");
          exit(4);
        }
    }
    dw.upload(w.data(), w.size());
    std::mt19937 rng(12345);
    std::normal_distribution<float> rand(0, 1);
    for (int b = 0; b < N; b++)
      for (int k = 0; k < s.K; k++)
        x[b * s.K + k] = rand(rng) * (b + 1.f) * 0.1f;
    dx.upload(x.data(), x.size());
  }
  void q(int b) {
    if (s.K == 6656)
      quant<6656><<<b, 512>>>(dx.p, x8.p, sums.p, ds.p);
    else if (s.K == 4096)
      quant<4096><<<b, 512>>>(dx.p, x8.p, sums.p, ds.p);
    else if (s.K == 19968)
      quant<19968><<<b, 512>>>(dx.p, x8.p, sums.p, ds.p);
    else
      exit(8);
  }
  template<int B, int R>
  void launch() {
    dot<B, R><<<s.M / (4 * R), 128>>>(dw.p, x8.p, sums.p, ds.p, dy.p, s.M, s.K);
  }
  template<class F>
  double time(F fn) {
    hipEvent_t a, b;
    HIP(hipEventCreate(&a));
    HIP(hipEventCreate(&b));
    fn();
    HIP(hipGetLastError());
    std::array<float, 7> ts;
    const int count = std::max(1, int(128000000 / (w.size() * sizeof(Q4))));
    for (auto& ms : ts) {
      HIP(hipEventRecord(a));
      for (int j = 0; j < count; j++)
        fn();
      HIP(hipEventRecord(b));
      HIP(hipEventSynchronize(b));
      HIP(hipEventElapsedTime(&ms, a, b));
      ms /= count;
    }
    HIP(hipEventDestroy(a));
    HIP(hipEventDestroy(b));
    std::sort(ts.begin(), ts.end());
    return ts[3];
  }
  void check(int B, int R) {
    std::vector<float> y(B * s.M), scales(B);
    dy.get(y.data(), y.size());
    ds.get(scales.data(), B);
    std::vector<int8_t> codes(B * s.K);
    x8.get((uint32_t*)codes.data(), codes.size() / 4);
    double err = 0, norm = 0, rawerr = 0, rawnorm = 0;
    for (int b = 0; b < B; b++) {
      float mx = 0;
      for (int i = 0; i < s.K; i++)
        mx = std::max(mx, std::abs(x[b * s.K + i]));
      float scale = (float)(_Float16)std::max(mx / 127.f, 0x1p-24f);
      if (scales[b] != scale) {
        printf("scale mismatch %g %g\n", scales[b], scale);
        exit(5);
      }
      for (int i = 0; i < s.K; i++) {
        int j = b * s.K + i;
        int q = std::clamp(int(nearbyintf(x[j] / scale)), -127, 127);
        if (q != codes[j]) {
          printf("q mismatch %d %d %d\n", j, q, codes[j]);
          exit(6);
        }
      }
      for (int m = 0; m < 16; m++) {
        const int row = (m * 31 + b * 71) % s.M;
        double ref = 0, raw = 0;
        for (int i = 0; i < s.K; i++) {
          auto& bl = w[row * (s.K / 256) + i / 256];
          int c = i % 256;
          uint8_t p = ((uint8_t*)bl.qs)[(c / 64) * 32 + c % 32];
          int q = (p >> ((c / 32 % 2) * 4)) & 15;
          double wt = double(bl.d) * q - double(bl.dmin) * (bl.scales[4] & 63u);
          ref += wt * double(scale) * codes[b * s.K + i];
          raw += wt * x[b * s.K + i];
        }
        double v = y[b * s.M + row];
        err += (ref - v) * (ref - v);
        norm += ref * ref;
        rawerr += (raw - v) * (raw - v);
        rawnorm += raw * raw;
      }
    }
    double l2 = sqrt(err / norm);
    if (!(l2 < 1e-5)) {
      printf("error B=%d R=%d %.3e\n", B, R, l2);
      exit(7);
    }
    printf(" rel=%.2e quant-drift=%.3e", l2, sqrt(rawerr / rawnorm));
  }
  template<int B, int R>
  double bench() {
    double ms = time([&] { launch<B, R>(); });
    printf(" R%d %.4fms", R, ms);
    check(B, R);
    return ms;
  }
  template<int B>
  double go() {
    double quantms = time([&] { q(B); });
    printf("%11s B%2d q %.5fms", s.name, B, quantms);
    double t1 = bench<B, 1>(), t2 = bench<B, 2>(), t4 = bench<B, 4>();
    puts("");
    fflush(stdout);
    const double count = s.M == 65536 ? 202048. / s.M : s.count;
    return std::min({t1, t2, t4}) * count + quantms * s.count;
  }
};
int main(int argc, char** argv) {
  std::error_code error;
  if (argc != 2 ||
      std::filesystem::file_size(argv[1], error) != 15686273440ULL) {
    fprintf(stderr,
            "usage: gfx1151_w4a8 Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (check "
            "digest first)\n");
    return 2;
  }
  hipDeviceProp_t prop;
  HIP(hipGetDeviceProperties(&prop, 0));
  printf("GPU %s %s\n", prop.name, prop.gcnArchName);
  if (std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0)
    return 77;
  std::ifstream f(argv[1], std::ios::binary);
  double total[4]{};
  for (auto s : shapes) {
    Run r(s, f);
    double t[] = {r.go<1>(), r.go<4>(), r.go<9>(), r.go<16>()};
    for (int i = 0; i < 4; i++) {
      total[i] += t[i];
    }
  }
  printf(
      "estimated projections + head (ms) at 1/4/9/16 rows: %.3f %.3f %.3f "
      "%.3f\n",
      total[0], total[1], total[2], total[3]);
}
