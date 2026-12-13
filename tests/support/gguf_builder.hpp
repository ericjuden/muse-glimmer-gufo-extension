// Test helper: writes small GGUF v3 images in memory (metadata, tensor
// table, aligned payloads), and a valid muse-glimmer model of chosen
// dimensions to mutate. Own work (MIT). Header-only, HIP-free; never linked
// into a provider. Layout per the GGUF specification (ggml docs/gguf.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"

namespace muse_glimmer::testing {

class GgufBuilder {
public:
  enum ValueType : std::uint32_t {
    kU8 = 0,
    kI8 = 1,
    kU16 = 2,
    kI16 = 3,
    kU32 = 4,
    kI32 = 5,
    kF32 = 6,
    kBool = 7,
    kString = 8,
    kArray = 9,
    kU64 = 10,
    kI64 = 11,
    kF64 = 12,
  };

  void U32(const std::string& key, std::uint32_t v) { Put(key, kU32, Pod(v)); }
  void U64(const std::string& key, std::uint64_t v) { Put(key, kU64, Pod(v)); }
  void I32(const std::string& key, std::int32_t v) { Put(key, kI32, Pod(v)); }
  void F32(const std::string& key, float v) { Put(key, kF32, Pod(v)); }
  void Bool(const std::string& key, bool v) {
    Put(key, kBool, {static_cast<std::byte>(v ? 1 : 0)});
  }
  void Str(const std::string& key, const std::string& v) {
    Put(key, kString, String(v));
  }
  void StrArray(const std::string& key, const std::vector<std::string>& v) {
    auto bytes = Pod(static_cast<std::uint32_t>(kString));
    Append(bytes, Pod(static_cast<std::uint64_t>(v.size())));
    for (const auto& s : v)
      Append(bytes, String(s));
    Put(key, kArray, std::move(bytes));
  }
  void I32Array(const std::string& key, const std::vector<std::int32_t>& v) {
    auto bytes = Pod(static_cast<std::uint32_t>(kI32));
    Append(bytes, Pod(static_cast<std::uint64_t>(v.size())));
    for (const auto x : v)
      Append(bytes, Pod(x));
    Put(key, kArray, std::move(bytes));
  }
  void BoolArray(const std::string& key, const std::vector<bool>& v) {
    auto bytes = Pod(static_cast<std::uint32_t>(kBool));
    Append(bytes, Pod(static_cast<std::uint64_t>(v.size())));
    for (const bool x : v)
      bytes.push_back(static_cast<std::byte>(x ? 1 : 0));
    Put(key, kArray, std::move(bytes));
  }
  bool Remove(const std::string& key) {
    for (auto it = values_.begin(); it != values_.end(); ++it)
      if (it->key == key) {
        values_.erase(it);
        return true;
      }
    return false;
  }

  // Payload size defaults to the encoded size of dims x type.
  void Tensor(const std::string& name, std::vector<std::uint64_t> dims,
              std::uint32_t type, std::vector<std::byte> payload) {
    RemoveTensor(name);
    tensors_.push_back({name, std::move(dims), type, std::move(payload)});
  }
  bool RemoveTensor(const std::string& name) {
    for (auto it = tensors_.begin(); it != tensors_.end(); ++it)
      if (it->name == name) {
        tensors_.erase(it);
        return true;
      }
    return false;
  }

  std::vector<std::byte> Build() const {
    constexpr std::uint64_t kAlign = 32;
    std::vector<std::byte> out;
    const char magic[4] = {'G', 'G', 'U', 'F'};
    Append(out, static_cast<const void*>(magic), sizeof magic);
    Append(out, Pod(std::uint32_t{3}));
    Append(out, Pod(static_cast<std::uint64_t>(tensors_.size())));
    Append(out, Pod(static_cast<std::uint64_t>(values_.size())));
    for (const auto& v : values_) {
      Append(out, String(v.key));
      Append(out, Pod(v.type));
      Append(out, v.bytes);
    }
    std::uint64_t offset = 0;
    for (const auto& t : tensors_) {
      Append(out, String(t.name));
      Append(out, Pod(static_cast<std::uint32_t>(t.dims.size())));
      for (const auto d : t.dims)
        Append(out, Pod(d));
      Append(out, Pod(t.type));
      Append(out, Pod(offset));
      offset += (t.payload.size() + kAlign - 1) / kAlign * kAlign;
    }
    out.resize((out.size() + kAlign - 1) / kAlign * kAlign);
    for (const auto& t : tensors_) {
      Append(out, t.payload);
      out.resize((out.size() + kAlign - 1) / kAlign * kAlign);
    }
    return out;
  }

private:
  struct Value {
    std::string key;
    std::uint32_t type;
    std::vector<std::byte> bytes;
  };
  struct TensorEntry {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type;
    std::vector<std::byte> payload;
  };

  template<typename T>
  static std::vector<std::byte> Pod(T v) {
    std::vector<std::byte> b(sizeof(T));
    std::memcpy(b.data(), &v, sizeof(T));
    return b;
  }
  static std::vector<std::byte> String(const std::string& s) {
    auto b = Pod(static_cast<std::uint64_t>(s.size()));
    Append(b, static_cast<const void*>(s.data()), s.size());
    return b;
  }
  static void Append(std::vector<std::byte>& out,
                     const std::vector<std::byte>& more) {
    out.insert(out.end(), more.begin(), more.end());
  }
  static void Append(std::vector<std::byte>& out, const void* data,
                     std::size_t size) {
    const auto* p = static_cast<const std::byte*>(data);
    out.insert(out.end(), p, p + size);
  }
  static void Append(std::vector<std::byte>& out, const std::byte* data,
                     std::size_t size) {
    out.insert(out.end(), data, data + size);
  }
  void Put(const std::string& key, std::uint32_t type,
           std::vector<std::byte> bytes) {
    Remove(key);
    values_.push_back({key, type, std::move(bytes)});
  }

  std::vector<Value> values_;
  std::vector<TensorEntry> tensors_;
};

// Dimensions of a small valid muse-glimmer GGUF.
struct TinyGgufShape {
  std::uint32_t layers = 4;
  std::uint32_t hidden = 256;
  std::uint32_t mlp = 512;
  std::uint32_t heads = 2;
  std::uint32_t kv_heads = 1;
  std::uint32_t head_dim = 128;
  std::uint32_t vocab = 32;
  std::uint32_t window = 8;
};

inline std::uint64_t EncodedBytes(QuantType type,
                                  const std::vector<std::uint64_t>& dims) {
  std::uint64_t rows = 1;
  for (std::size_t i = 1; i < dims.size(); ++i)
    rows *= dims[i];
  return RowBytes(type, dims.at(0)) * rows;
}

// A valid model: every key llama.cpp reads, a gpt2 vocabulary, all
// 3 + 14 x layers tensors with zero payloads; matrices Q4_K except
// output.weight and the last attn_output (Q5_K), blk.0.ffn_down (Q6_K) and
// blk.0.attn_v (Q8_0).
inline GgufBuilder TinyGguf(const TinyGgufShape& s = {}) {
  GgufBuilder b;
  const std::string a = "muse-glimmer.";
  b.Str("general.architecture", "muse-glimmer");
  b.Str("general.type", "model");
  b.Str("general.name", "tiny");
  b.U32("general.quantization_version", 2);
  b.U32("general.file_type", 15);
  b.U32(a + "block_count", s.layers);
  b.U32(a + "context_length", 4096);
  b.U32(a + "embedding_length", s.hidden);
  b.U32(a + "feed_forward_length", s.mlp);
  b.U32(a + "attention.head_count", s.heads);
  b.U32(a + "attention.head_count_kv", s.kv_heads);
  b.U32(a + "attention.key_length", s.head_dim);
  b.U32(a + "attention.value_length", s.head_dim);
  b.F32(a + "attention.layer_norm_rms_epsilon", 1e-5F);
  b.U32(a + "attention.sliding_window", s.window);
  b.U32(a + "attention.sliding_window_pattern", 4);
  b.F32(a + "rope.freq_base", 500000.0F);
  b.F32(a + "final_logit_softcapping", 20.0F);
  b.F32(a + "logit_scale", 0.19611613F);
  std::vector<std::string> tokens;
  std::vector<std::int32_t> types;
  for (std::uint32_t i = 0; i < s.vocab; ++i) {
    tokens.push_back("t" + std::to_string(i));
    types.push_back(1);
  }
  b.Str("tokenizer.ggml.model", "gpt2");
  b.Str("tokenizer.ggml.pre", "llama4");
  b.StrArray("tokenizer.ggml.tokens", tokens);
  b.I32Array("tokenizer.ggml.token_type", types);
  b.StrArray("tokenizer.ggml.merges", {"t 1"});
  b.U32("tokenizer.ggml.bos_token_id", s.vocab - 2);
  b.U32("tokenizer.ggml.eos_token_id", s.vocab - 1);
  b.Bool("tokenizer.ggml.add_bos_token", true);
  b.Str("tokenizer.chat_template", "{{ messages }}");

  GgufTextConfig c;
  c.layers = s.layers;
  c.hidden = s.hidden;
  c.mlp = s.mlp;
  c.heads = s.heads;
  c.kv_heads = s.kv_heads;
  c.head_dim = s.head_dim;
  c.vocab = s.vocab;
  const auto add = [&](GgufRole role, int layer, QuantType type) {
    const auto dims = GgufShape(c, role);
    b.Tensor(GgufTensorName(role, layer), dims,
             static_cast<std::uint32_t>(type),
             std::vector<std::byte>(EncodedBytes(type, dims)));
  };
  add(GgufRole::kTokenEmbd, -1, QuantType::kQ4_K);
  for (std::uint32_t l = 0; l < s.layers; ++l)
    for (const auto role : kGgufLayerRoles) {
      auto type = IsVectorRole(role) ? QuantType::kF32 : QuantType::kQ4_K;
      if (role == GgufRole::kAttnOutput && l + 1 == s.layers)
        type = QuantType::kQ5_K;
      if (role == GgufRole::kFfnDown && l == 0)
        type = QuantType::kQ6_K;
      if (role == GgufRole::kAttnV && l == 0)
        type = QuantType::kQ8_0;
      add(role, static_cast<int>(l), type);
    }
  add(GgufRole::kOutputNorm, -1, QuantType::kF32);
  add(GgufRole::kOutput, -1, QuantType::kQ5_K);
  return b;
}

}  // namespace muse_glimmer::testing
