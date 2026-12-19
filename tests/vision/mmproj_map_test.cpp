// muse_glimmer.mmproj_map and muse_glimmer.mmproj_map_synthetic. Own work
// (MIT). CPU only.
//
//   muse_glimmer_mmproj_map_test synthetic
//       Both tiny 1.0 and 1.5 projectors written here (2 blocks, hidden 256,
//       every tensor type of the real file): header validation and its
//       refusals, the tensor map, GGUF dequantization against an
//       independent ggml-style reference loop, the BF16 rounding, the
//       patch-embedding layout, chunking and the working-set bound.
//   muse_glimmer_mmproj_map_test int4 <projector.gguf> <vision.safetensors>
//       Compare all 809 tower roles after BF16 conversion with the matching
//       native INT4 fourth shard, including the INT4-specific projection.
//   muse_glimmer_mmproj_map_test real [mmproj-dir [model-dir]]
//       The real 1.0 or 1.5 projector (GUFO_MUSE_GLIMMER_MMPROJ = the file, or
//       GUFO_MUSE_GLIMMER_GGUF = its directory) against the official BF16
//       tensors (GUFO_MUSE_GLIMMER_MODEL): for every one of the 809 mapped
//       roles cosine similarity >= 0.98, relative L2 reported per tensor class.
//       This proves the names, the transposes and the patch-embedding layout.
//       Exit 77 when either is unset.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "muse_glimmer/model_files.hpp"
#include "muse_glimmer/vision/kquant_dequant.hpp"
#include "muse_glimmer/vision/mmproj_gguf.hpp"
#include "muse_glimmer/vision/plan.hpp"
#include "muse_glimmer/vision/weights.hpp"
#include "test_support.hpp"
#include "tests/support/muse_files_env.hpp"

namespace {

namespace fs = std::filesystem;
namespace v = muse_glimmer::vision;
namespace q = muse_glimmer::vision::kquant;
namespace t = muse_glimmer::vision::test;
using Type = v::GgufTensorType;

constexpr int kSkip = 77;
constexpr double kMinCosine = 0.98;

// ---- the synthetic file ----------------------------------------------------

struct Rng {
  std::uint32_t state;
  std::uint32_t Next() {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
  }
};

struct Spec {
  v::MmprojExpectation expect;
  std::string projector = "muse-glimmer";
  std::uint32_t block_count_meta = 2;
  std::string drop;         // a tensor left out
  std::string retype_name;  // a tensor written with another type
  std::uint32_t retype = 0;
  std::string reshape_name;  // a tensor written with other dims
  std::uint64_t truncate_by = 0;
  bool bad_magic = false;
  double std_value = 0.5;
};

v::MmprojExpectation TinyExpectation() {
  v::MmprojExpectation e;
  e.layers = 2;
  e.hidden = 256;
  e.mlp = 512;
  e.heads = 4;
  e.patch = 2;
  e.image_size = 16;
  e.merge = 2;
  e.projection = 256;
  e.adapter = 256;
  e.pos_side = 4;
  e.tensor_count = 0;  // derived: 16 * 2 + 9
  return e;
}

struct Tensor {
  std::string name;
  std::vector<std::uint64_t> ne;
  std::uint32_t type;
  std::vector<std::uint8_t> bytes;
};

std::uint64_t Elements(const std::vector<std::uint64_t>& ne) {
  std::uint64_t n = 1;
  for (const auto d : ne)
    n *= d;
  return n;
}

std::vector<std::uint8_t> RandomBytes(Rng& rng, std::size_t n) {
  std::vector<std::uint8_t> out(n);
  for (auto& b : out)
    b = static_cast<std::uint8_t>(rng.Next());
  return out;
}

// Valid packed blocks: random quants and scales, a small finite fp16 `d`.
std::vector<std::uint8_t> RandomKQuant(Rng& rng, std::uint32_t type,
                                       std::uint64_t elements) {
  const std::size_t blocks = elements / 256;
  const std::size_t size = type == 12 ? 144 : 210;
  auto bytes = RandomBytes(rng, blocks * size);
  const std::uint16_t scales[] = {0x2400, 0x2800, 0x2C00, 0x3000, 0x1C00};
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* block = bytes.data() + b * size;
    auto put = [&](std::size_t at) {
      const auto half = scales[rng.Next() % 5];
      std::memcpy(block + at, &half, 2);
    };
    if (type == 12) {
      put(0);
      put(2);
    } else {
      put(208);
    }
  }
  return bytes;
}

std::vector<std::uint8_t> RandomF32(Rng& rng, std::uint64_t n) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(n) * 4);
  for (std::uint64_t i = 0; i < n; ++i) {
    const float value =
        static_cast<float>(static_cast<int>(rng.Next() % 20001) - 10000) /
        10000.0f;
    std::memcpy(&out[i * 4], &value, 4);
  }
  return out;
}

std::vector<std::uint8_t> RandomBf16(Rng& rng, std::uint64_t n) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(n) * 2);
  for (std::uint64_t i = 0; i < n; ++i) {
    const float value =
        static_cast<float>(static_cast<int>(rng.Next() % 2001) - 1000) / 1000.f;
    const auto half = q::FloatToBf16(value);
    std::memcpy(&out[i * 2], &half, 2);
  }
  return out;
}

std::vector<Tensor> SyntheticTensors(const v::MmprojExpectation& e) {
  Rng rng{12345};
  std::vector<Tensor> out;
  auto add = [&](const std::string& name, std::vector<std::uint64_t> ne,
                 std::uint32_t type) {
    if (e.projector_type == "muse-glimmer-1.5") {
      if (type == 12)
        type = 3;
      if (type == 14)
        type = 8;
    }
    Tensor tensor{name, ne, type, {}};
    const auto n = Elements(ne);
    if (type == 0)
      tensor.bytes = RandomF32(rng, n);
    else if (type == 30)
      tensor.bytes = RandomBf16(rng, n);
    else if (type == 3 || type == 8) {
      // Q4_1 and Q8_0. Known fp16 scale 0.5, Q4_1 offset -2.
      const std::size_t stride = type == 3 ? 20 : 34;
      tensor.bytes = RandomBytes(rng, n / 32 * stride);
      for (std::size_t base = 0; base < tensor.bytes.size(); base += stride) {
        const std::uint16_t params[] = {0x3800, 0xc000};
        std::memcpy(tensor.bytes.data() + base, params, type == 3 ? 4 : 2);
      }
    } else
      tensor.bytes = RandomKQuant(rng, type, n);
    out.push_back(std::move(tensor));
  };
  for (std::size_t l = 0; l < e.layers; ++l) {
    const auto b = "v.blk." + std::to_string(l) + ".";
    add(b + "attn_q.weight", {e.hidden, e.hidden}, 12);
    add(b + "attn_k.weight", {e.hidden, e.hidden}, 12);
    add(b + "attn_out.weight", {e.hidden, e.hidden}, 12);
    add(b + "attn_v.weight", {e.hidden, e.hidden}, 14);
    add(b + "ffn_up.weight", {e.hidden, e.mlp}, 12);
    add(b + "ffn_down.weight", {e.mlp, e.hidden}, 14);
    for (const char* bias :
         {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_down", "ln1", "ln2"})
      add(b + bias + std::string(".bias"), {e.hidden}, 0);
    add(b + "ffn_up.bias", {e.mlp}, 0);
    for (const char* norm : {"ln1", "ln2"})
      add(b + norm + std::string(".weight"), {e.hidden}, 0);
  }
  for (const char* name : {"v.post_ln", "v.pre_ln"}) {
    add(std::string(name) + ".bias", {e.hidden}, 0);
    add(std::string(name) + ".weight", {e.hidden}, 0);
  }
  add("v.patch_embd.weight", {e.patch, e.patch, 3, e.hidden}, 0);
  if (e.projector_type == "muse-glimmer-1.5")
    add("v.patch_embd.weight.1", {e.patch, e.patch, 3, e.hidden}, 0);
  add("v.position_embd.weight", {e.hidden, e.pos_side * e.pos_side}, 0);
  add("mm.0.weight", {e.hidden * e.merge * e.merge, e.adapter}, 30);
  add("mm.1.weight", {e.adapter, e.adapter}, 0);  // F32 matrix path
  add("mm.2.weight", {e.adapter, e.projection}, 30);
  return out;
}

template<typename T>
void Put(std::vector<std::uint8_t>& out, T value) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&value);
  out.insert(out.end(), p, p + sizeof(T));
}
void PutString(std::vector<std::uint8_t>& out, const std::string& s) {
  Put<std::uint64_t>(out, s.size());
  out.insert(out.end(), s.begin(), s.end());
}
void KvString(std::vector<std::uint8_t>& out, const std::string& k,
              const std::string& v) {
  PutString(out, k);
  Put<std::uint32_t>(out, 8);
  PutString(out, v);
}
void KvU32(std::vector<std::uint8_t>& out, const std::string& k,
           std::uint32_t v) {
  PutString(out, k);
  Put<std::uint32_t>(out, 4);
  Put<std::uint32_t>(out, v);
}
void KvF32(std::vector<std::uint8_t>& out, const std::string& k, float v) {
  PutString(out, k);
  Put<std::uint32_t>(out, 6);
  Put<float>(out, v);
}
void KvBool(std::vector<std::uint8_t>& out, const std::string& k, bool v) {
  PutString(out, k);
  Put<std::uint32_t>(out, 7);
  Put<std::uint8_t>(out, v ? 1 : 0);
}
void KvF32Array(std::vector<std::uint8_t>& out, const std::string& k, float v) {
  PutString(out, k);
  Put<std::uint32_t>(out, 9);
  Put<std::uint32_t>(out, 6);
  Put<std::uint64_t>(out, 3);
  for (int i = 0; i < 3; ++i)
    Put<float>(out, v);
}

std::vector<Tensor> g_written;  // the tensors of the last WriteGguf

void WriteGguf(const fs::path& path, const Spec& spec) {
  auto tensors = SyntheticTensors(spec.expect);
  std::erase_if(tensors, [&](const Tensor& x) { return x.name == spec.drop; });
  for (auto& tensor : tensors) {
    if (tensor.name == spec.retype_name)
      tensor.type = spec.retype;
    if (tensor.name == spec.reshape_name)
      tensor.ne = {tensor.ne[0] + 1};
  }
  g_written = tensors;
  std::vector<std::uint8_t> head;
  head.insert(head.end(), {'G', 'G', 'U', 'F'});
  if (spec.bad_magic)
    head[0] = 'X';
  Put<std::uint32_t>(head, 3);
  Put<std::uint64_t>(head, tensors.size());
  Put<std::uint64_t>(head, 15);
  const auto& e = spec.expect;
  KvString(head, "general.architecture", "clip");
  KvString(head, "general.type", "mmproj");
  KvBool(head, "clip.has_vision_encoder", true);
  KvU32(head, "clip.vision.projection_dim",
        static_cast<std::uint32_t>(e.projection));
  KvU32(head, "clip.vision.image_size",
        static_cast<std::uint32_t>(e.image_size));
  KvU32(head, "clip.vision.patch_size", static_cast<std::uint32_t>(e.patch));
  KvU32(head, "clip.vision.embedding_length",
        static_cast<std::uint32_t>(e.hidden));
  KvU32(head, "clip.vision.feed_forward_length",
        static_cast<std::uint32_t>(e.mlp));
  KvU32(head, "clip.vision.block_count", spec.block_count_meta);
  KvU32(head, "clip.vision.attention.head_count",
        static_cast<std::uint32_t>(e.heads));
  KvString(head,
           e.projector_type == "muse-glimmer-1.5" ? "clip.vision.projector_type"
                                                  : "clip.projector_type",
           spec.projector);
  KvF32(head, "clip.vision.attention.layer_norm_epsilon",
        9.999999747378752e-06f);
  KvU32(head, "clip.vision.spatial_merge_size",
        static_cast<std::uint32_t>(e.merge));
  KvF32Array(head, "clip.vision.image_mean", 0.5f);
  KvF32Array(head, "clip.vision.image_std", static_cast<float>(spec.std_value));
  std::uint64_t offset = 0;
  std::vector<std::uint64_t> offsets;
  for (const auto& tensor : tensors) {
    offsets.push_back(offset);
    offset += (tensor.bytes.size() + 31) / 32 * 32;
  }
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    PutString(head, tensors[i].name);
    Put<std::uint32_t>(head, static_cast<std::uint32_t>(tensors[i].ne.size()));
    for (const auto d : tensors[i].ne)
      Put<std::uint64_t>(head, d);
    Put<std::uint32_t>(head, tensors[i].type);
    Put<std::uint64_t>(head, offsets[i]);
  }
  while (head.size() % 32)
    head.push_back(0);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(head.data()),
            static_cast<std::streamsize>(head.size()));
  for (const auto& tensor : tensors) {
    out.write(reinterpret_cast<const char*>(tensor.bytes.data()),
              static_cast<std::streamsize>(tensor.bytes.size()));
    const auto pad = (32 - tensor.bytes.size() % 32) % 32;
    const char zero[32] = {};
    out.write(zero, static_cast<std::streamsize>(pad));
  }
  out.close();
  if (spec.truncate_by)
    fs::resize_file(path, fs::file_size(path) - spec.truncate_by);
}

// ---- independent reference dequantization (ggml's dequantize_row_* loops) ---

void ScaleMin(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

void RefQ4K(const std::uint8_t* block, float* y) {
  std::uint16_t dh, mh;
  std::memcpy(&dh, block, 2);
  std::memcpy(&mh, block + 2, 2);
  const float d = q::Fp16ToFloat(dh), min = q::Fp16ToFloat(mh);
  const std::uint8_t* scales = block + 4;
  const std::uint8_t* qs = block + 16;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    std::uint8_t sc, m;
    ScaleMin(is + 0, scales, &sc, &m);
    const float d1 = d * sc, m1 = min * m;
    ScaleMin(is + 1, scales, &sc, &m);
    const float d2 = d * sc, m2 = min * m;
    for (int l = 0; l < 32; ++l)
      *y++ = d1 * (qs[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l)
      *y++ = d2 * (qs[l] >> 4) - m2;
    qs += 32;
    is += 2;
  }
}

void RefQ6K(const std::uint8_t* block, float* y) {
  const std::uint8_t* ql = block;
  const std::uint8_t* qh = block + 128;
  const auto* sc = reinterpret_cast<const std::int8_t*>(block + 192);
  std::uint16_t dh;
  std::memcpy(&dh, block + 208, 2);
  const float d = q::Fp16ToFloat(dh);
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l + 0] = d * sc[is + 0] * q1;
      y[l + 32] = d * sc[is + 2] * q2;
      y[l + 64] = d * sc[is + 4] * q3;
      y[l + 96] = d * sc[is + 6] * q4;
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

std::vector<float> RefValues(const Tensor& tensor) {
  const auto n = static_cast<std::size_t>(Elements(tensor.ne));
  std::vector<float> out(n);
  if (tensor.type == 0) {
    std::memcpy(out.data(), tensor.bytes.data(), n * 4);
  } else if (tensor.type == 30) {
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t half;
      std::memcpy(&half, &tensor.bytes[i * 2], 2);
      const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
      std::memcpy(&out[i], &bits, 4);
    }
  } else if (tensor.type == 3 || tensor.type == 8) {
    for (std::size_t i = 0; i < n; ++i) {
      const auto lane = i % 32, block = i / 32;
      if (tensor.type == 3) {
        const auto packed = tensor.bytes[20 * block + 4 + lane % 16];
        const int qval = (packed >> (4 * (lane / 16))) & 15;
        out[i] = qval * 0.5f - 2.0f;
      } else {
        const auto qval =
            static_cast<std::int8_t>(tensor.bytes[34 * block + 2 + lane]);
        out[i] = qval * 0.5f;
      }
    }
  } else {
    const std::size_t size = tensor.type == 12 ? 144 : 210;
    for (std::size_t b = 0; b < n / 256; ++b)
      (tensor.type == 12 ? RefQ4K : RefQ6K)(tensor.bytes.data() + b * size,
                                            out.data() + b * 256);
  }
  return out;
}

std::vector<std::uint16_t> ToBf16(const std::vector<float>& values) {
  std::vector<std::uint16_t> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    out[i] = q::FloatToBf16(values[i]);
  return out;
}

std::vector<std::uint16_t> StreamAll(const v::VisionWeightSource& source,
                                     v::VisionTensor tensor, std::size_t layer,
                                     std::size_t* chunks = nullptr,
                                     bool* in_order = nullptr) {
  std::vector<std::uint16_t> out(source.Bytes(tensor, layer) / 2);
  std::uint64_t next = 0;
  std::size_t count = 0;
  bool ordered = true;
  source.Stream(tensor, layer,
                [&](std::uint64_t offset, std::span<const std::byte> bytes) {
                  ordered = ordered && offset == next &&
                            offset + bytes.size() <= out.size() * 2;
                  if (ordered)
                    std::memcpy(reinterpret_cast<char*>(out.data()) + offset,
                                bytes.data(), bytes.size());
                  next = offset + bytes.size();
                  ++count;
                });
  ordered = ordered && next == out.size() * 2;
  if (chunks)
    *chunks = count;
  if (in_order)
    *in_order = ordered;
  return out;
}

int Synthetic(bool v15) {
  t::Checker check;
  const auto dir = fs::temp_directory_path() /
                   ("muse_mmproj_map_" + std::to_string(std::rand()));
  fs::create_directories(dir);
  struct Cleanup {
    fs::path path;
    ~Cleanup() {
      std::error_code ignored;
      fs::remove_all(path, ignored);
    }
  } cleanup{dir};

  Spec good;
  good.expect = TinyExpectation();
  if (v15)
    good.projector = good.expect.projector_type = "muse-glimmer-1.5";
  const auto file_path = dir / "mmproj.gguf";
  WriteGguf(file_path, good);
  const auto tensors = g_written;
  auto file = v::MmprojFile::Open(file_path, good.expect);
  check.Expect(file->tensor_count() == (v15 ? 42 : 41), "tensor count");
  auto automatic = v::MmprojFile::Open(file_path, TinyExpectation());
  check.Expect(automatic->expectation().projector_type == good.projector,
               "projector detected from metadata");
  const auto& g = file->geometry();
  check.Expect(g.layers == 2 && g.hidden == 256 && g.out_hidden == 1024 &&
                   g.projector == 256 && g.text_hidden == 256,
               "geometry from the header");
  check.Expect(g.full_layer == std::vector<bool>({false, true}),
               "official layer pattern for two layers");
  if (v15) {
    // At (row 0, col 2) a 2 x 4 grid samples the 4 x 4 table halfway
    // between rows 0 and 1, exactly on column 2. A square grid would not
    // catch the height/width swap. Axial RoPE still uses width first.
    const auto plan = v::MakeVisionPlan(g, 2, 4);
    check.Expect(
        plan.taps[2] == std::array<std::uint32_t, 4>{2, 3, 6, 7} &&
            plan.tap_weights[2] == std::array<float, 4>{0.5f, 0, 0.5f, 0} &&
            plan.rope_positions[2] == std::array<std::uint32_t, 2>{3, 1},
        "1.5 rectangular ij position table and axial RoPE");
  }
  const auto cfg = file->ProcessorConfig();
  check.Expect(cfg.patch == 2 && cfg.merge == 2 && cfg.temporal_patch == 2,
               "processor settings follow the file");

  // The map: every tower role resolves to a distinct GGUF tensor.
  std::map<std::string, int> seen;
  for (std::size_t k = 0; k < v::kVisionTensorKinds; ++k) {
    const auto kind = static_cast<v::VisionTensor>(k);
    const std::size_t layers = k < v::kFirstLayerTensor ? 1 : g.layers;
    for (std::size_t l = 0; l < layers; ++l)
      ++seen[v::MmprojFile::TensorName(kind, l)];
  }
  check.Expect(seen.size() == 41, "41 distinct roles");
  for (const auto& [name, count] : seen)
    check.Expect(count == 1 && file->tensors().count(name) == 1,
                 "role " + name + " is in the file once");

  // Values: every tensor against the independent reference, exact in BF16.
  v::MmprojWeightSource source(file);
  const auto& e = good.expect;
  std::map<std::string, const Tensor*> by_name;
  for (const auto& tensor : tensors)
    by_name[tensor.name] = &tensor;
  for (std::size_t k = 0; k < v::kVisionTensorKinds; ++k) {
    const auto kind = static_cast<v::VisionTensor>(k);
    const std::size_t layers = k < v::kFirstLayerTensor ? 1 : g.layers;
    for (std::size_t l = 0; l < layers; ++l) {
      const auto name = v::MmprojFile::TensorName(kind, l);
      const auto& tensor = *by_name.at(name);
      auto want_values = RefValues(tensor);
      if (kind == v::VisionTensor::kQWeight ||
          kind == v::VisionTensor::kKWeight ||
          kind == v::VisionTensor::kQBias || kind == v::VisionTensor::kKBias) {
        // llama.cpp's interleaved RoPE order back to the checkpoint's:
        // file index 2j holds j, 2j+1 holds j + half, per head.
        const std::size_t head_dim = g.head_dim(), half = head_dim / 2;
        const std::size_t width = tensor.ne.size() == 1 ? 1 : e.hidden;
        std::vector<float> restored(want_values.size());
        for (std::size_t i = 0; i < e.hidden; ++i) {
          const std::size_t head = i / head_dim, r = i % head_dim;
          const std::size_t from =
              head * head_dim + (r < half ? 2 * r : 2 * (r - half) + 1);
          std::copy_n(&want_values[from * width], width, &restored[i * width]);
        }
        want_values = std::move(restored);
      }
      std::vector<std::uint16_t> want;
      if (kind == v::VisionTensor::kPatchEmbed) {
        // [out][t][c][y][x]. Legacy frames share half the summed slice.
        const auto second =
            v15 ? RefValues(*by_name.at("v.patch_embd.weight.1"))
                : std::vector<float>{};
        const std::size_t cols = 3 * e.patch * e.patch;
        for (std::size_t o = 0; o < e.hidden; ++o)
          for (std::size_t frame = 0; frame < 2; ++frame)
            for (std::size_t i = 0; i < cols; ++i)
              want.push_back(q::FloatToBf16(
                  v15 ? (frame ? second : want_values)[o * cols + i]
                      : want_values[o * cols + i] / 2.0f));
      } else {
        want = ToBf16(want_values);
      }
      const auto got = StreamAll(source, kind, l);
      check.Expect(got == want, "bit-exact BF16 for " + name);
    }
  }
  // Position table keeps its row-major order (32x32 rows in the real file).
  check.Expect(source.Bytes(v::VisionTensor::kPositionTable, 0) ==
                   e.pos_side * e.pos_side * e.hidden * 2,
               "position table [pos_side^2][hidden]");
  check.Expect(source.Bytes(v::VisionTensor::kPatchEmbed, 0) ==
                   e.hidden * 2 * 3 * e.patch * e.patch * 2,
               "patch embedding [hidden][temporal*3*p*p]");

  // Chunking: tiny chunks give the same bytes, in order, and the working set
  // stays below its bound.
  {
    v::MmprojWeightSource small(file, 1500);
    for (const auto kind :
         {v::VisionTensor::kQWeight, v::VisionTensor::kVWeight,
          v::VisionTensor::kKWeight, v::VisionTensor::kFc1Weight,
          v::VisionTensor::kFc2Weight, v::VisionTensor::kPatchEmbed,
          v::VisionTensor::kAdapterFc2}) {
      std::size_t chunks = 0;
      bool ordered = false;
      const auto got = StreamAll(small, kind, 1, &chunks, &ordered);
      check.Expect(ordered, "chunks in order");
      check.Expect(chunks > 1, "more than one chunk with a 1500-byte bound");
      check.Expect(got == StreamAll(source, kind, 1), "chunked equals whole");
    }
    // One row is the floor (one whole head, 64 rows here, for q and k):
    // packed row + output row + float row.
    check.Expect(small.PeakWorkingBytes() <=
                     2 * 1500 + 64 * (2 * 1024 + 2 * 1024) + 4096,
                 "working set bounded by the chunk size plus one head");
    check.Expect(source.PeakWorkingBytes() <
                     2 * v::kReadChunkBytes + (std::size_t{1} << 20),
                 "default working set below two chunks");
  }

  // Refusals.
  auto refuses = [&](const std::string& name, Spec spec) {
    const auto path = dir / (name + ".gguf");
    WriteGguf(path, spec);
    check.ExpectThrows([&] { v::MmprojFile::Open(path, spec.expect); }, name);
  };
  {
    Spec s = good;
    if (v15) {
      s.drop = "v.patch_embd.weight.1";
      refuses("a missing second patch slice", s);
      s = good;
      s.reshape_name = "v.patch_embd.weight.1";
      refuses("a malformed second patch slice", s);
      s = good;
      s.retype_name = "v.patch_embd.weight.1";
      s.retype = 30;
      refuses("inconsistent patch data types", s);
      s = good;
    }
    s.projector = "qwen2vl";
    refuses("wrong projector type", s);
    s = good;
    s.block_count_meta = 3;
    refuses("wrong block count", s);
    s = good;
    s.drop = "v.blk.1.attn_q.weight";
    refuses("a missing tensor", s);
    s = good;
    s.retype_name = "v.blk.0.attn_k.weight";
    s.retype = 1;  // F16
    refuses("an F16 tensor", s);
    s = good;
    s.retype_name = "v.blk.0.ln1.weight";
    s.retype = v15 ? 3 : 12;
    refuses("a quantized norm", s);
    s = good;
    s.reshape_name = "v.pre_ln.weight";
    refuses("a wrong shape", s);
    s = good;
    s.truncate_by = 100;
    refuses("a truncated file", s);
    s = good;
    s.bad_magic = true;
    refuses("a wrong magic", s);
    s = good;
    s.std_value = 0.25;
    refuses("a wrong image std", s);
    s = good;
    s.expect.tensor_count = 40;
    const auto path = dir / "count.gguf";
    WriteGguf(path, good);
    check.ExpectThrows([&] { v::MmprojFile::Open(path, s.expect); },
                       "a wrong tensor count");
    s = good;
    s.expect.hidden = 512;
    check.ExpectThrows([&] { v::MmprojFile::Open(file_path, s.expect); },
                       "a wrong hidden size");
  }
  return check.Finish("muse_glimmer.mmproj_map_synthetic");
}

// ---- the real files --------------------------------------------------------

// Independent reconstruction of the native 1.5 INT4 vision shard according
// to Meta's packed_quant_config.json. Unlike the GGUF, the safetensors shard
// has separate scales and offsets, adjacent-nibble packing and HF Q/K order.
using Dtype = gufo::safetensors::Dtype;
template<typename T>
std::vector<T> NativeTensor(const v::TensorRecords& records,
                            const std::string& name, Dtype dtype,
                            const std::vector<std::uint64_t>& shape) {
  const auto r = records(name);
  if (r.dtype != dtype || r.shape != shape ||
      r.bytes != Elements(shape) * sizeof(T))
    throw std::runtime_error("unexpected native tensor layout: " + name);
  std::vector<T> values(Elements(shape));
  v::ReadRecordChunks(
      r, [&](std::uint64_t offset, std::span<const std::byte> bytes) {
        std::memcpy(reinterpret_cast<std::byte*>(values.data()) + offset,
                    bytes.data(), bytes.size());
      });
  return values;
}

std::vector<std::uint16_t> NativeVision(const v::TensorRecords& records,
                                        const v::VisionGeometry& g,
                                        v::VisionTensor role,
                                        std::size_t layer) {
  using V = v::VisionTensor;
  const auto shape = v::VisionTensorShape(g, role);
  const auto name = v::VisionTensorName(role, layer);
  const bool q4 = role == V::kQWeight || role == V::kKWeight ||
                  role == V::kProjWeight || role == V::kFc1Weight;
  if (!q4 && role != V::kVWeight && role != V::kFc2Weight)
    return NativeTensor<std::uint16_t>(records, name, Dtype::kBF16, shape);
  const std::vector<std::uint64_t> groups{shape[0], shape[1] / 32};
  auto scales = NativeTensor<std::uint16_t>(records, name + "_scale",
                                            Dtype::kF16, groups);
  std::vector<std::uint16_t> out(Elements(shape));
  if (q4) {
    const auto offsets = NativeTensor<std::uint16_t>(records, name + "_min",
                                                     Dtype::kF16, groups);
    const auto codes = NativeTensor<std::uint8_t>(
        records, name + "_packed", Dtype::kU8, {shape[0], shape[1] / 2});
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto code = (codes[i / 2] >> ((i % 2) * 4)) & 15;
      out[i] = q::FloatToBf16(code * q::Fp16ToFloat(scales[i / 32]) +
                              q::Fp16ToFloat(offsets[i / 32]));
    }
  } else {
    const auto codes =
        NativeTensor<std::int8_t>(records, name, Dtype::kI8, shape);
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = q::FloatToBf16(codes[i] * q::Fp16ToFloat(scales[i / 32]));
  }
  return out;
}

int CompareNative(const fs::path& path, const fs::path& shard) {
  t::Checker check;
  v::MmprojExpectation expect;
  expect.projector_type = "muse-glimmer-1.5";
  auto file = v::MmprojFile::Open(path, expect);
  const auto records = v::RecordsFromFile(shard);
  v::MmprojWeightSource source(file);
  std::size_t mapped = 0;
  for (std::size_t k = 0; k < v::kVisionTensorKinds; ++k) {
    const auto role = static_cast<v::VisionTensor>(k);
    const auto layers = k < v::kFirstLayerTensor ? 1 : file->geometry().layers;
    for (std::size_t l = 0; l < layers; ++l) {
      auto got = StreamAll(source, role, l);
      const auto want = NativeVision(records, file->geometry(), role, l);
      check.Expect(got == want,
                   "native INT4 BF16 bits: " + v::VisionTensorName(role, l));
      ++mapped;
    }
  }
  check.Expect(mapped == 809, "all 809 roles checked");
  return check.Finish("muse_glimmer.mmproj_map_int4");
}

std::string ClassOf(const std::string& name) {
  std::string out;
  const auto at = name.find("v.blk.");
  if (at == std::string::npos)
    return name;
  const auto dot = name.find('.', at + 6);
  return "v.blk.N" + name.substr(dot);
}

double Cosine(std::span<const float> a, std::span<const float> b) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : 0.0;
}

std::vector<float> ToFloat(const std::vector<std::uint16_t>& bf16) {
  std::vector<float> out(bf16.size());
  for (std::size_t i = 0; i < bf16.size(); ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(bf16[i]) << 16;
    std::memcpy(&out[i], &bits, 4);
  }
  return out;
}

int Real(const fs::path& path, const char* model_dir) {
  t::Checker check;
  auto file = v::MmprojFile::Open(path);  // the real expectation
  const bool v15 = file->expectation().projector_type == "muse-glimmer-1.5";
  check.Expect(file->tensor_count() == (v15 ? 810 : 809),
               "projector tensor count");
  std::map<Type, std::size_t> types;
  for (const auto& [name, info] : file->tensors())
    ++types[info.type];
  const auto q4 = v15 ? Type::kQ4_1 : Type::kQ4K;
  const auto high = v15 ? Type::kQ8_0 : Type::kQ6K;
  const bool q8 = v15 && file->Find("mm.2.weight").type == Type::kQ8_0;
  check.Expect(
      types[Type::kF32] == (v15 ? 507 : 506) && types[q4] == (q8 ? 0 : 200) &&
          types[high] == (q8 ? 303 : 100) && types[Type::kBF16] == (q8 ? 0 : 3),
      "projector tensor type census");
  const auto& g = file->geometry();
  check.Expect(g.layers == 50 && g.hidden == 1536 && g.mlp == 8960 &&
                   g.heads == 16 && g.patch == 14 && g.merge == 2 &&
                   g.text_hidden == 6656 && g.projector == 4096,
               "real geometry");

  if (!model_dir) {
    // Validate the GGUF role map and exercise the final projection's
    // storage type without loading a second checkpoint or a GPU.
    v::MmprojWeightSource source(file);
    const auto projection = StreamAll(source, v::VisionTensor::kProjection, 0);
    check.Expect(projection.size() == g.text_hidden * g.projector,
                 "projection element count");
    check.Expect(std::all_of(projection.begin(), projection.end(),
                             [](auto x) { return (x & 0x7f80U) != 0x7f80U; }),
                 "finite projected weights");
    std::cout << file->tensor_count() << " tensors, " << types[Type::kQ8_0]
              << " Q8_0, " << projection.size() << " projection elements\n";
    return check.Finish("muse_glimmer.mmproj_inspect");
  }

  muse_glimmer::ModelFiles official(model_dir);
  check.Expect(official.config().text.max_positions == (v15 ? 1048576 : 131072),
               "matching reference model version");
  const auto records = v::RecordsFromModel(official);
  v::MmprojWeightSource source(file);

  struct Class {
    std::size_t count = 0;
    double min_cosine = 2, sum_l2 = 0, max_l2 = 0;
    std::string type;
  };
  std::map<std::string, Class> classes;
  std::size_t mapped = 0;
  for (std::size_t k = 0; k < v::kVisionTensorKinds; ++k) {
    const auto kind = static_cast<v::VisionTensor>(k);
    const std::size_t layers = k < v::kFirstLayerTensor ? 1 : g.layers;
    for (std::size_t l = 0; l < layers; ++l) {
      const auto gguf_name = v::MmprojFile::TensorName(kind, l);
      const auto& info = file->Find(gguf_name);
      const auto bits = StreamAll(source, kind, l);
      const auto got = ToFloat(bits);
      const auto want =
          v::ReadRecordAsFloat(v::RequireVisionTensor(records, g, kind, l));
      check.Expect(got.size() == want.size(), gguf_name + ": element count");
      if (got.size() != want.size())
        continue;
      ++mapped;
      const double cosine = Cosine(got, want);
      const double l2 = t::Compare(got, want).relative_l2;
      auto& entry = classes[ClassOf(gguf_name)];
      ++entry.count;
      entry.min_cosine = std::min(entry.min_cosine, cosine);
      entry.sum_l2 += l2;
      entry.max_l2 = std::max(entry.max_l2, l2);
      entry.type = info.type == Type::kQ4_1   ? "Q4_1"
                   : info.type == Type::kQ8_0 ? "Q8_0"
                   : info.type == Type::kQ4K  ? "Q4_K"
                   : info.type == Type::kQ6K  ? "Q6_K"
                   : info.type == Type::kBF16 ? "BF16"
                                              : "F32";
      check.Expect(cosine >= kMinCosine,
                   gguf_name + ": cosine " + std::to_string(cosine) +
                       " below " + std::to_string(kMinCosine));
      if (kind == v::VisionTensor::kPatchEmbed && !v15) {
        // The file holds the sum of the two temporal slices; the tower's two
        // frames each hold half, so their sum must equal the checkpoint's.
        const std::size_t cols = g.patch_dim() / g.temporal_patch;
        double diff = 0, norm = 0;
        for (std::size_t o = 0; o < g.hidden; ++o)
          for (std::size_t i = 0; i < cols; ++i) {
            double mapped_sum = 0, official_sum = 0;
            for (std::size_t f = 0; f < g.temporal_patch; ++f) {
              mapped_sum += got[o * g.patch_dim() + f * cols + i];
              official_sum += want[o * g.patch_dim() + f * cols + i];
            }
            diff += (mapped_sum - official_sum) * (mapped_sum - official_sum);
            norm += official_sum * official_sum;
          }
        const double sum_l2 = std::sqrt(diff / norm);
        std::cout << "patch embedding: frame sum relative L2 " << sum_l2
                  << "\n";
        check.Expect(sum_l2 <= 5e-3, "patch embedding frame sum (BF16 only)");
      } else if (v15 && !q8 && kind == v::VisionTensor::kProjection) {
        // Meta's qat_quantization_spec.json identifies this BF16 matrix as
        // trained with the INT4 LM. Check its exact bytes against the native
        // INT4 shard (a40eef96, model.vision_projection.weight), while still
        // measuring its cosine and relative L2 against the BF16 model.
        const auto bytes = std::span(
            reinterpret_cast<const std::uint8_t*>(bits.data()),
            bits.size() * sizeof(std::uint16_t));
        check.Expect(t::Sha256(bytes) ==
                         "2b3f9271960c8a44bb5777291513eeb6"
                         "f24b00ec10b6092222ce113d2b8a268c",
                     "mm.2.weight differs from the native INT4 projection");
      } else if (info.type == Type::kF32 || info.type == Type::kBF16) {
        check.Expect(l2 <= 1e-6, gguf_name +
                                     ": unquantized tensor differs, "
                                     "relative L2 " +
                                     std::to_string(l2));
      } else {
        check.Expect(l2 <= 0.25, gguf_name + ": quantized relative L2 " +
                                     std::to_string(l2) + " above 0.25");
      }
    }
  }
  check.Expect(mapped == 809, "all 809 tensors mapped");
  std::cout << std::left << std::setw(26) << "class" << std::setw(6) << "type"
            << std::setw(7) << "count" << std::setw(12) << "min cosine"
            << std::setw(14) << "mean relL2" << "max relL2\n";
  for (const auto& [name, c] : classes)
    std::cout << std::left << std::setw(26) << name << std::setw(6) << c.type
              << std::setw(7) << c.count << std::setw(12) << c.min_cosine
              << std::setw(14) << c.sum_l2 / static_cast<double>(c.count)
              << c.max_l2 << "\n";
  std::cout << "peak host working set " << source.PeakWorkingBytes()
            << " bytes\n";
  check.Expect(source.PeakWorkingBytes() <
                   2 * v::kReadChunkBytes + (std::size_t{1} << 20),
               "working set below two chunks");
  return check.Finish("muse_glimmer.mmproj_map");
}

}  // namespace

int main(int argc, char** argv) try {
  const std::string mode = argc >= 2 ? argv[1] : "";
  if (mode == "synthetic") {
    const int legacy = Synthetic(false);
    const int rc = legacy == 0 ? Synthetic(true) : legacy;
    if (rc == 0)
      std::cout << "muse_glimmer.mmproj_map_synthetic ok\n";
    return rc;
  }
  if (mode == "int4" && argc == 4)
    return CompareNative(argv[2], argv[3]);
  if (mode == "inspect" && argc == 3)
    return Real(argv[2], nullptr);
  if (mode == "real") {
    // Test-only: the directories come from the environment.
    // The projector: argv[2] (a directory, as before), else
    // GUFO_MUSE_GLIMMER_MMPROJ (the file), else GUFO_MUSE_GLIMMER_GGUF.
    std::optional<fs::path> projector;
    if (argc > 2 && *argv[2])
      projector = fs::path(argv[2]) / "mmproj-kquant.gguf";
    else
      projector = muse_test::MmprojFile();
    const char* model =
        argc > 3 ? argv[3] : std::getenv("GUFO_MUSE_GLIMMER_MODEL");
    if (!projector || !model || !*model) {
      std::cout << "skipped: set GUFO_MUSE_GLIMMER_MMPROJ (or "
                   "GUFO_MUSE_GLIMMER_GGUF) and GUFO_MUSE_GLIMMER_MODEL\n";
      return kSkip;
    }
    return Real(*projector, model);
  }
  std::cerr << "usage: muse_glimmer_mmproj_map_test synthetic | inspect "
               "<projector.gguf> | int4 "
               "<projector.gguf> <vision.safetensors> | real [gguf-dir "
               "[model-dir]]\n";
  return 2;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << "\n";
  return 1;
}
