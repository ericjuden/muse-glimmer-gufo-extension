// SPDX-License-Identifier: MIT
// TEST-ONLY. See reference_gguf.hpp.
#include "reference_gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "reference_dequant.hpp"

namespace muse_glimmer {
namespace {

[[noreturn]] void Bad(const std::string& what) {
  throw std::invalid_argument("muse_glimmer gguf reference: " + what);
}

class Cursor {
public:
  explicit Cursor(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}
  std::size_t position() const { return at_; }
  template<typename T>
  T Read() {
    if (at_ + sizeof(T) > bytes_.size())
      Bad("file ends inside the header");
    T value;
    std::memcpy(&value, bytes_.data() + at_, sizeof(T));
    at_ += sizeof(T);
    return value;
  }
  std::string String() {
    const auto n = Read<std::uint64_t>();
    if (n > bytes_.size() - at_)
      Bad("string longer than the file");
    std::string s(reinterpret_cast<const char*>(bytes_.data() + at_), n);
    at_ += n;
    return s;
  }
  void Skip(std::size_t n) {
    if (n > bytes_.size() - at_)
      Bad("skip beyond the file");
    at_ += n;
  }

private:
  std::span<const std::uint8_t> bytes_;
  std::size_t at_ = 0;
};

// GGUF value type ids.
enum : std::uint32_t {
  kU8,
  kI8,
  kU16,
  kI16,
  kU32,
  kI32,
  kF32,
  kBool,
  kString,
  kArray,
  kU64,
  kI64,
  kF64
};

double ReadNumber(Cursor& c, std::uint32_t type) {
  switch (type) {
    case kU8:
      return c.Read<std::uint8_t>();
    case kI8:
      return c.Read<std::int8_t>();
    case kU16:
      return c.Read<std::uint16_t>();
    case kI16:
      return c.Read<std::int16_t>();
    case kU32:
      return c.Read<std::uint32_t>();
    case kI32:
      return c.Read<std::int32_t>();
    case kF32:
      return c.Read<float>();
    case kBool:
      return c.Read<std::uint8_t>() != 0 ? 1.0 : 0.0;
    case kU64:
      return static_cast<double>(c.Read<std::uint64_t>());
    case kI64:
      return static_cast<double>(c.Read<std::int64_t>());
    case kF64:
      return c.Read<double>();
    default:
      Bad("unknown scalar type " + std::to_string(type));
  }
}

GgufValue ReadValue(Cursor& c, std::uint32_t type) {
  GgufValue v;
  v.type = type;
  if (type == kString) {
    v.is_string = true;
    v.text = c.String();
  } else if (type == kArray) {
    v.is_array = true;
    const auto element = c.Read<std::uint32_t>();
    v.count = c.Read<std::uint64_t>();
    for (std::size_t i = 0; i < v.count; ++i) {
      if (element == kString)
        (void)c.String();
      else if (element == kArray)
        Bad("nested arrays are not supported");
      else
        (void)ReadNumber(c, element);
    }
  } else {
    v.number = ReadNumber(c, type);
  }
  return v;
}

std::size_t TypeBlockElements(GgmlType t) {
  switch (t) {
    case GgmlType::kF32:
    case GgmlType::kF16:
      return 1;
    case GgmlType::kQ8_0:
      return 32;
    default:
      return 256;
  }
}
std::size_t TypeBlockBytes(GgmlType t) {
  switch (t) {
    case GgmlType::kF32:
      return 4;
    case GgmlType::kF16:
      return 2;
    case GgmlType::kQ8_0:
      return kBlockQ8_0;
    case GgmlType::kQ4_K:
      return kBlockQ4K;
    case GgmlType::kQ5_K:
      return kBlockQ5K;
    case GgmlType::kQ6_K:
      return kBlockQ6K;
  }
  return 0;
}

}  // namespace

namespace {
std::vector<float> DecodeBytes(GgmlType type, const std::uint8_t* bytes,
                               std::size_t n) {
  std::vector<float> out(n);
  switch (type) {
    case GgmlType::kF32:
      std::memcpy(out.data(), bytes, n * 4);
      break;
    case GgmlType::kF16:
      for (std::size_t i = 0; i < n; ++i)
        out[i] = HalfToFloat(
            static_cast<std::uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8U)));
      break;
    case GgmlType::kQ8_0:
      DequantizeQ8_0(bytes, out.data(), n);
      break;
    case GgmlType::kQ4_K:
      DequantizeQ4K(bytes, out.data(), n);
      break;
    case GgmlType::kQ5_K:
      DequantizeQ5K(bytes, out.data(), n);
      break;
    case GgmlType::kQ6_K:
      DequantizeQ6K(bytes, out.data(), n);
      break;
  }
  return out;
}
}  // namespace

const char* GgmlTypeName(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return "F32";
    case GgmlType::kF16:
      return "F16";
    case GgmlType::kQ8_0:
      return "Q8_0";
    case GgmlType::kQ4_K:
      return "Q4_K";
    case GgmlType::kQ5_K:
      return "Q5_K";
    case GgmlType::kQ6_K:
      return "Q6_K";
  }
  return "?";
}

std::uint64_t GgufTensorInfo::elements() const {
  std::uint64_t n = 1;
  for (const auto d : ne)
    n *= d;
  return n;
}

namespace {
struct Mapping {
  void* base = MAP_FAILED;
  std::size_t size = 0;
  ~Mapping() {
    if (base != MAP_FAILED)
      munmap(base, size);
  }
};
}  // namespace

GgufFile GgufFile::Open(const std::filesystem::path& file) {
  std::ifstream input(file, std::ios::binary);
  if (!input)
    Bad("cannot open " + file.string());
  auto bytes = std::make_shared<std::vector<std::uint8_t>>(
      std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  if (bytes->size() > (64U << 20U))
    Bad("not a small GGUF file: " + file.string() +
        " (OpenMapped reads large files)");
  GgufFile out;
  out.view_ = {bytes->data(), bytes->size()};
  out.keep_ = bytes;
  out.Parse();
  return out;
}

GgufFile GgufFile::OpenMapped(const std::filesystem::path& file) {
  const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    Bad("cannot open " + file.string());
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    Bad("cannot stat " + file.string());
  }
  auto mapping = std::make_shared<Mapping>();
  mapping->size = static_cast<std::size_t>(st.st_size);
  mapping->base = ::mmap(nullptr, mapping->size, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (mapping->base == MAP_FAILED)
    Bad("cannot map " + file.string());
  GgufFile out;
  out.view_ = {static_cast<const std::uint8_t*>(mapping->base), mapping->size};
  out.keep_ = mapping;
  out.Parse();
  return out;
}

void GgufFile::Parse() {
  GgufFile& out = *this;
  Cursor c(view_);
  if (c.Read<std::uint32_t>() != 0x46554747U)  // "GGUF"
    Bad("bad magic");
  if (c.Read<std::uint32_t>() != 3)
    Bad("only GGUF version 3 is supported");
  const auto tensor_count = c.Read<std::uint64_t>();
  const auto kv_count = c.Read<std::uint64_t>();
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    auto key = c.String();
    const auto type = c.Read<std::uint32_t>();
    if (!out.meta_.emplace(std::move(key), ReadValue(c, type)).second)
      Bad("duplicate metadata key");
  }
  std::uint64_t alignment = 32;
  if (const auto* a = out.Find("general.alignment"); a && !a->is_string)
    alignment = static_cast<std::uint64_t>(a->number);
  if (alignment == 0 || (alignment & (alignment - 1)) != 0)
    Bad("bad alignment");
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    GgufTensorInfo t;
    t.name = c.String();
    const auto dims = c.Read<std::uint32_t>();
    if (dims == 0 || dims > 4)
      Bad("bad dimension count for " + t.name);
    for (std::uint32_t d = 0; d < dims; ++d)
      t.ne.push_back(c.Read<std::uint64_t>());
    const auto type = c.Read<std::uint32_t>();
    switch (static_cast<GgmlType>(type)) {
      case GgmlType::kF32:
      case GgmlType::kF16:
      case GgmlType::kQ8_0:
      case GgmlType::kQ4_K:
      case GgmlType::kQ5_K:
      case GgmlType::kQ6_K:
        break;
      default:
        Bad("unsupported tensor type " + std::to_string(type) + " in " +
            t.name);
    }
    t.type = static_cast<GgmlType>(type);
    t.offset = c.Read<std::uint64_t>();
    const auto block = TypeBlockElements(t.type);
    if (t.ne[0] % block != 0)
      Bad("row length is not a whole number of blocks: " + t.name);
    t.nbytes = t.elements() / block * TypeBlockBytes(t.type);
    out.tensors_.push_back(std::move(t));
  }
  out.data_start_ = (c.position() + alignment - 1) / alignment * alignment;
  for (const auto& t : out.tensors_)
    if (out.data_start_ + t.offset + t.nbytes > out.view_.size())
      Bad("tensor beyond the end of the file: " + t.name);
}

const GgufValue* GgufFile::Find(const std::string& key) const {
  const auto it = meta_.find(key);
  return it == meta_.end() ? nullptr : &it->second;
}

double GgufFile::Number(const std::string& key) const {
  const auto* v = Find(key);
  if (!v || v->is_string || v->is_array)
    Bad("metadata key missing or not a number: " + key);
  return v->number;
}

std::string GgufFile::Text(const std::string& key) const {
  const auto* v = Find(key);
  if (!v || !v->is_string)
    Bad("metadata key missing or not a string: " + key);
  return v->text;
}

const GgufTensorInfo* GgufFile::FindTensor(const std::string& name) const {
  for (const auto& t : tensors_)
    if (t.name == name)
      return &t;
  return nullptr;
}

std::span<const std::uint8_t> GgufFile::Bytes(
    const GgufTensorInfo& info) const {
  return {view_.data() + data_start_ + info.offset, info.nbytes};
}

std::vector<float> GgufFile::Dequantize(const GgufTensorInfo& info,
                                        std::optional<GgmlType> read_as) const {
  const GgmlType type = read_as.value_or(info.type);
  const std::size_t n = info.elements();
  if (n % TypeBlockElements(type) != 0 ||
      n / TypeBlockElements(type) * TypeBlockBytes(type) > info.nbytes)
    Bad("cannot read " + info.name + " as " + GgmlTypeName(type));
  return DecodeBytes(type, Bytes(info).data(), n);
}

std::vector<float> GgufFile::DequantizeRows(const GgufTensorInfo& info,
                                            std::size_t first,
                                            std::size_t count) const {
  const std::size_t row = info.ne[0];
  const std::size_t rows = info.elements() / row;
  if (first + count > rows)
    Bad("rows beyond the end of " + info.name);
  const std::size_t row_bytes =
      row / TypeBlockElements(info.type) * TypeBlockBytes(info.type);
  return DecodeBytes(info.type, Bytes(info).data() + first * row_bytes,
                     count * row);
}

// --------------------------------------------------------------------------
// The muse-glimmer binding: metadata keys and tensor names of llama.cpp b11719
// (src/llama-arch.cpp names, src/models/muse-glimmer.cpp:21-55 tensors).

ReferenceConfig ReadGgufReferenceConfig(const GgufFile& f) {
  if (f.Text("general.architecture") != "muse-glimmer")
    Bad("general.architecture is not muse-glimmer");
  const std::string p = "muse-glimmer.";
  const auto size = [&](const std::string& key) {
    const double v = f.Number(p + key);
    if (v < 1 || v != std::floor(v))
      Bad("metadata is not a positive integer: " + key);
    return static_cast<std::size_t>(v);
  };
  ReferenceConfig c;
  c.graph = ReferenceGraph::kGguf;
  c.layers = size("block_count");
  c.hidden = size("embedding_length");
  c.heads = size("attention.head_count");
  c.kv_heads = size("attention.head_count_kv");
  c.head_dim = size("attention.key_length");
  if (size("attention.value_length") != c.head_dim)
    Bad("key_length and value_length differ");
  c.mlp = size("feed_forward_length");
  c.window = size("attention.sliding_window");
  c.max_positions = size("context_length");
  c.rms_eps = f.Number(p + "attention.layer_norm_rms_epsilon");  // a float32
  c.post_norm_eps = 1e-8;   // hard-coded in llama.cpp muse-glimmer.cpp:63
  c.qk_scale_factor = 1.0;  // absorbed into attn_q_norm by the converter
  c.output_multiplier = f.Number(p + "logit_scale");
  c.softcap = f.Number(p + "final_logit_softcapping");
  c.rope_theta = f.Number(p + "rope.freq_base");
  const auto* pattern = f.Find(p + "attention.sliding_window_pattern");
  if (!pattern || pattern->is_string || pattern->is_array)
    Bad("sliding_window_pattern must be one integer (the array form is not "
        "supported)");
  const auto n_pattern = static_cast<std::size_t>(pattern->number);
  const auto* embd = f.FindTensor("token_embd.weight");
  if (!embd || embd->ne.size() != 2 || embd->ne[0] != c.hidden)
    Bad("token_embd.weight missing or of the wrong shape");
  c.vocab = embd->ne[1];
  for (std::size_t l = 0; l < c.layers; ++l) {
    // llama_hparams::set_swa_pattern(n, dense_first = false), hparams.cpp:15;
    // RoPE only on the sliding layers, muse-glimmer.cpp:88.
    const bool swa = n_pattern == 0 || (l % n_pattern < n_pattern - 1);
    c.kinds.push_back(swa ? LayerKind::kSliding : LayerKind::kFull);
    c.layer_rope_theta.push_back(swa ? c.rope_theta : 0.0);
  }
  if (c.heads % c.kv_heads != 0 || c.head_dim % 2 != 0)
    Bad("inconsistent head layout");
  return c;
}

ReferenceWeights LoadGgufWeights(const GgufFile& f, const ReferenceConfig& c,
                                 const ReferenceFaults& faults) {
  const std::uint64_t H = c.hidden, qw = c.heads * c.head_dim,
                      kw = c.kv_heads * c.head_dim;
  const auto take = [&](const std::string& name,
                        std::vector<std::uint64_t> ne) {
    const auto* t = f.FindTensor(name);
    if (!t)
      Bad("tensor missing: " + name);
    if (t->ne != ne)
      Bad("tensor has the wrong shape: " + name);
    std::optional<GgmlType> as;
    if (faults.q5k_as_q4k && t->type == GgmlType::kQ5_K)
      as = GgmlType::kQ4_K;
    return f.Dequantize(*t, as);
  };
  ReferenceWeights w;
  w.embed = take("token_embd.weight", {H, c.vocab});
  w.final_norm = take("output_norm.weight", {H});
  w.lm_head = take("output.weight", {H, c.vocab});
  for (std::size_t l = 0; l < c.layers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    LayerWeights x;
    x.input_norm = take(b + "attn_norm.weight", {H});
    x.q = take(b + "attn_q.weight", {H, qw});
    x.k = take(b + "attn_k.weight", {H, kw});
    x.v = take(b + "attn_v.weight", {H, kw});
    x.gate = take(b + "attn_gate.weight", {H, qw});
    x.o = take(b + "attn_output.weight", {qw, H});
    x.q_norm = take(b + "attn_q_norm.weight", {c.head_dim});
    x.k_norm = take(b + "attn_k_norm.weight", {c.head_dim});
    x.post_attn_norm = take(b + "post_attention_norm.weight", {H});
    x.pre_ff_norm = take(b + "ffn_norm.weight", {H});
    x.mlp_gate = take(b + "ffn_gate.weight", {H, c.mlp});
    x.mlp_up = take(b + "ffn_up.weight", {H, c.mlp});
    x.mlp_down = take(b + "ffn_down.weight", {c.mlp, H});
    x.post_ff_norm = take(b + "post_ffw_norm.weight", {H});
    w.layers.push_back(std::move(x));
  }
  return w;
}

LayerWeights LoadGgufLayer(const GgufFile& f, const ReferenceConfig& c,
                           std::size_t l) {
  const std::uint64_t H = c.hidden, qw = c.heads * c.head_dim,
                      kw = c.kv_heads * c.head_dim;
  const std::string b = "blk." + std::to_string(l) + ".";
  const auto take = [&](const std::string& name,
                        std::vector<std::uint64_t> ne) {
    const auto* t = f.FindTensor(b + name);
    if (!t)
      Bad("tensor missing: " + b + name);
    if (t->ne != ne)
      Bad("tensor has the wrong shape: " + b + name);
    return f.Dequantize(*t);
  };
  LayerWeights x;
  x.input_norm = take("attn_norm.weight", {H});
  x.q = take("attn_q.weight", {H, qw});
  x.k = take("attn_k.weight", {H, kw});
  x.v = take("attn_v.weight", {H, kw});
  x.gate = take("attn_gate.weight", {H, qw});
  x.o = take("attn_output.weight", {qw, H});
  x.q_norm = take("attn_q_norm.weight", {c.head_dim});
  x.k_norm = take("attn_k_norm.weight", {c.head_dim});
  x.post_attn_norm = take("post_attention_norm.weight", {H});
  x.pre_ff_norm = take("ffn_norm.weight", {H});
  x.mlp_gate = take("ffn_gate.weight", {H, c.mlp});
  x.mlp_up = take("ffn_up.weight", {H, c.mlp});
  x.mlp_down = take("ffn_down.weight", {c.mlp, H});
  x.post_ff_norm = take("post_ffw_norm.weight", {H});
  return x;
}

std::unique_ptr<ReferenceEngine> LoadGgufReference(
    const std::filesystem::path& file, const ReferenceFaults& faults) {
  const auto gguf = GgufFile::Open(file);
  const auto config = ReadGgufReferenceConfig(gguf);
  return ReferenceEngine::Create(config, LoadGgufWeights(gguf, config, faults),
                                 faults);
}

}  // namespace muse_glimmer
