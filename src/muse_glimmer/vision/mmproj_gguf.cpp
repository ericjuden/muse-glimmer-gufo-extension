// Muse-Glimmer vision weights from projector GGUFs. Own work (MIT); see
// mmproj_gguf.hpp for the mapping and the format references.
#include "mmproj_gguf.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "kquant_dequant.hpp"

namespace muse_glimmer::vision {
namespace {

using Type = GgufTensorType;

[[noreturn]] void Refuse(const std::string& what) {
  throw std::runtime_error("Muse-Glimmer mmproj: " + what);
}

// ---- the GGUF header ------------------------------------------------------

constexpr std::uint64_t kMaxHeaderBytes = std::uint64_t{64} << 20;
constexpr std::uint64_t kMaxString = std::uint64_t{1} << 20;
constexpr std::uint64_t kMaxArray = std::uint64_t{1} << 24;
constexpr std::uint64_t kMaxTensors = 100000;
constexpr std::uint64_t kMaxKeyValues = 100000;

// Metadata values we keep: strings, numbers (bool and every integer width are
// widened to double; the header's integers are small) and numeric arrays.
using Meta = std::variant<std::string, double, std::vector<double>>;

class Reader {
public:
  Reader(std::ifstream& in, std::uint64_t file_size)
      : in_(in), limit_(std::min(file_size, kMaxHeaderBytes)) {}
  std::uint64_t position() const { return position_; }
  void Skip(std::uint64_t n) {
    Need(n);
    in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
    position_ += n;
  }
  template<typename T>
  T Pod() {
    T value{};
    Need(sizeof(T));
    in_.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in_)
      Refuse("the header is truncated");
    position_ += sizeof(T);
    return value;
  }
  std::string String() {
    const auto length = Pod<std::uint64_t>();
    if (length > kMaxString)
      Refuse("a header string is too long");
    Need(length);
    std::string out(static_cast<std::size_t>(length), '\0');
    in_.read(out.data(), static_cast<std::streamsize>(length));
    if (!in_)
      Refuse("the header is truncated");
    position_ += length;
    return out;
  }

private:
  void Need(std::uint64_t n) const {
    if (n > limit_ || position_ > limit_ - n)
      Refuse("the header is truncated or larger than " +
             std::to_string(limit_) + " bytes");
  }
  std::ifstream& in_;
  std::uint64_t limit_;
  std::uint64_t position_ = 0;
};

double Scalar(Reader& r, std::uint32_t type) {
  switch (type) {
    case 0:
      return r.Pod<std::uint8_t>();
    case 1:
      return r.Pod<std::int8_t>();
    case 2:
      return r.Pod<std::uint16_t>();
    case 3:
      return r.Pod<std::int16_t>();
    case 4:
      return r.Pod<std::uint32_t>();
    case 5:
      return r.Pod<std::int32_t>();
    case 6:
      return r.Pod<float>();
    case 7:
      return r.Pod<std::uint8_t>() ? 1.0 : 0.0;
    case 10:
      return static_cast<double>(r.Pod<std::uint64_t>());
    case 11:
      return static_cast<double>(r.Pod<std::int64_t>());
    case 12:
      return r.Pod<double>();
    default:
      Refuse("unknown metadata value type " + std::to_string(type));
  }
}

std::size_t ScalarWidth(std::uint32_t type) {
  switch (type) {
    case 0:
    case 1:
    case 7:
      return 1;
    case 2:
    case 3:
      return 2;
    case 4:
    case 5:
    case 6:
      return 4;
    case 10:
    case 11:
    case 12:
      return 8;
    default:
      return 0;
  }
}

std::uint64_t TypeBytes(Type type, std::uint64_t elements) {
  switch (type) {
    case Type::kF32:
      return elements * 4;
    case Type::kBF16:
      return elements * 2;
    case Type::kQ4_1:
      return elements / 32 * 20;
    case Type::kQ8_0:
      return elements / 32 * sizeof(gufo_quant::block_q8_0);
    case Type::kQ4K:
      return elements / 256 * kquant::kQ4KBlockBytes;
    case Type::kQ6K:
      return elements / 256 * kquant::kQ6KBlockBytes;
  }
  Refuse("unsupported tensor type");
}

bool IsKQuant(Type type) {
  return type == Type::kQ4K || type == Type::kQ6K;
}

const char* TypeName(std::uint32_t type) {
  switch (type) {
    case 0:
      return "F32";
    case 1:
      return "F16";
    case 3:
      return "Q4_1";
    case 8:
      return "Q8_0";
    case 12:
      return "Q4_K";
    case 14:
      return "Q6_K";
    case 30:
      return "BF16";
    default:
      return "an unsupported type";
  }
}

std::string Text(const std::map<std::string, Meta>& meta, const char* key) {
  const auto at = meta.find(key);
  if (at == meta.end() || !std::holds_alternative<std::string>(at->second))
    Refuse(std::string("missing string key ") + key);
  return std::get<std::string>(at->second);
}

double Number(const std::map<std::string, Meta>& meta, const char* key) {
  const auto at = meta.find(key);
  if (at == meta.end() || !std::holds_alternative<double>(at->second))
    Refuse(std::string("missing numeric key ") + key);
  return std::get<double>(at->second);
}

void ExpectNumber(const std::map<std::string, Meta>& meta, const char* key,
                  double want) {
  const double got = Number(meta, key);
  if (got != want)
    Refuse(std::string(key) + " is " + std::to_string(got) + ", expected " +
           std::to_string(want));
}

std::vector<std::uint64_t> Reverse(std::vector<std::uint64_t> v) {
  std::reverse(v.begin(), v.end());
  return v;
}

std::string Join(const std::vector<std::uint64_t>& v) {
  std::string out = "(";
  for (std::size_t i = 0; i < v.size(); ++i)
    out += (i ? "," : "") + std::to_string(v[i]);
  return out + ")";
}

std::vector<std::uint64_t> ExpectedNe(const VisionGeometry& g,
                                      VisionTensor tensor) {
  if (tensor == VisionTensor::kPatchEmbed)
    return {g.patch, g.patch, 3, g.hidden};
  return Reverse(VisionTensorShape(g, tensor));
}

struct Fd {
  int fd = -1;
  ~Fd() {
    if (fd >= 0)
      ::close(fd);
  }
};

void PreadExact(int fd, std::byte* dst, std::uint64_t bytes,
                std::uint64_t offset, const std::string& what) {
  std::uint64_t have = 0;
  while (have < bytes) {
    const auto got =
        ::pread(fd, dst + have, static_cast<std::size_t>(bytes - have),
                static_cast<off_t>(offset + have));
    if (got < 0 && errno == EINTR)
      continue;
    if (got <= 0)
      Refuse("short read of " + what);
    have += static_cast<std::uint64_t>(got);
  }
}

}  // namespace

std::uint64_t MmprojTensorInfo::elements() const {
  std::uint64_t n = 1;
  for (const auto d : ne)
    n *= d;
  return n;
}

std::vector<bool> OfficialFullLayers(std::size_t layers) {
  std::vector<bool> out(layers);
  for (std::size_t l = 0; l < layers; ++l)
    out[l] = (l % 4 == 3) || (l + 1 == layers);
  return out;
}

std::string MmprojFile::TensorName(VisionTensor tensor, std::size_t layer) {
  using V = VisionTensor;
  const std::string block = "v.blk." + std::to_string(layer) + ".";
  switch (tensor) {
    case V::kPatchEmbed:
      return "v.patch_embd.weight";
    case V::kPositionTable:
      return "v.position_embd.weight";
    case V::kLnPreWeight:
      return "v.pre_ln.weight";
    case V::kLnPreBias:
      return "v.pre_ln.bias";
    case V::kLnPostWeight:
      return "v.post_ln.weight";
    case V::kLnPostBias:
      return "v.post_ln.bias";
    case V::kAdapterFc1:
      return "mm.0.weight";
    case V::kAdapterFc2:
      return "mm.1.weight";
    case V::kProjection:
      return "mm.2.weight";
    case V::kNorm1Weight:
      return block + "ln1.weight";
    case V::kNorm1Bias:
      return block + "ln1.bias";
    case V::kNorm2Weight:
      return block + "ln2.weight";
    case V::kNorm2Bias:
      return block + "ln2.bias";
    case V::kQWeight:
      return block + "attn_q.weight";
    case V::kQBias:
      return block + "attn_q.bias";
    case V::kKWeight:
      return block + "attn_k.weight";
    case V::kKBias:
      return block + "attn_k.bias";
    case V::kVWeight:
      return block + "attn_v.weight";
    case V::kVBias:
      return block + "attn_v.bias";
    case V::kProjWeight:
      return block + "attn_out.weight";
    case V::kProjBias:
      return block + "attn_out.bias";
    case V::kFc1Weight:
      return block + "ffn_up.weight";
    case V::kFc1Bias:
      return block + "ffn_up.bias";
    case V::kFc2Weight:
      return block + "ffn_down.weight";
    case V::kFc2Bias:
      return block + "ffn_down.bias";
  }
  throw std::logic_error("unknown vision tensor");
}

const MmprojTensorInfo& MmprojFile::Find(const std::string& name) const {
  const auto at = tensors_.find(name);
  if (at == tensors_.end())
    throw std::out_of_range("Muse-Glimmer mmproj: no tensor " + name);
  return at->second;
}

ImageProcessorConfig MmprojFile::ProcessorConfig() const {
  ImageProcessorConfig config;  // official max_image_tokens, rescale, 0.5/0.5
  config.patch = expect_.patch;
  config.merge = expect_.merge;
  config.temporal_patch = expect_.temporal_patch;
  return config;
}

std::shared_ptr<const MmprojFile> MmprojFile::Open(
    const std::filesystem::path& file, const MmprojExpectation& expect) {
  std::ifstream in(file, std::ios::binary);
  if (!in)
    Refuse("cannot open " + file.filename().string());
  struct stat st{};
  if (::stat(file.c_str(), &st) != 0)
    Refuse("cannot stat " + file.filename().string());
  const auto file_size = static_cast<std::uint64_t>(st.st_size);

  Reader r(in, file_size);
  char magic[4];
  for (auto& c : magic)
    c = static_cast<char>(r.Pod<std::uint8_t>());
  if (std::memcmp(magic, "GGUF", 4) != 0)
    Refuse("not a GGUF file");
  const auto version = r.Pod<std::uint32_t>();
  if (version != 3)
    Refuse("GGUF version " + std::to_string(version) + ", expected 3");
  const auto tensor_count = r.Pod<std::uint64_t>();
  const auto kv_count = r.Pod<std::uint64_t>();
  if (tensor_count > kMaxTensors || kv_count > kMaxKeyValues)
    Refuse("implausible tensor or key count");

  std::map<std::string, Meta> meta;
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    auto key = r.String();
    const auto type = r.Pod<std::uint32_t>();
    Meta value;
    if (type == 8) {
      value = r.String();
    } else if (type == 9) {
      const auto element = r.Pod<std::uint32_t>();
      const auto count = r.Pod<std::uint64_t>();
      if (count > kMaxArray)
        Refuse("a header array is too long");
      if (element == 8) {
        for (std::uint64_t k = 0; k < count; ++k)
          (void)r.String();
        continue;  // string arrays are not used
      }
      if (ScalarWidth(element) == 0)
        Refuse("unsupported array element type " + std::to_string(element));
      std::vector<double> numbers;
      numbers.reserve(static_cast<std::size_t>(count));
      for (std::uint64_t k = 0; k < count; ++k)
        numbers.push_back(Scalar(r, element));
      value = std::move(numbers);
    } else {
      value = Scalar(r, type);
    }
    if (!meta.emplace(std::move(key), std::move(value)).second)
      Refuse("a metadata key appears twice");
  }

  const bool split_patch = meta.contains("clip.vision.projector_type");
  if (split_patch && meta.contains("clip.projector_type"))
    Refuse("ambiguous projector type");
  const auto projector = Text(
      meta, split_patch ? "clip.vision.projector_type" : "clip.projector_type");
  if (projector != (split_patch ? "muse-glimmer-1.5" : "muse-glimmer") ||
      (!expect.projector_type.empty() && projector != expect.projector_type))
    Refuse("unexpected projector type " + projector);

  struct Pending {
    MmprojTensorInfo info;
    std::uint64_t relative = 0;
  };
  std::vector<Pending> pending;
  pending.reserve(static_cast<std::size_t>(tensor_count));
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    Pending p;
    p.info.name = r.String();
    const auto dims = r.Pod<std::uint32_t>();
    if (dims == 0 || dims > 4)
      Refuse("tensor " + p.info.name + " has " + std::to_string(dims) +
             " dimensions");
    for (std::uint32_t d = 0; d < dims; ++d)
      p.info.ne.push_back(r.Pod<std::uint64_t>());
    const auto type = r.Pod<std::uint32_t>();
    const bool packed =
        split_patch ? (type == 3 || type == 8) : (type == 12 || type == 14);
    if (type != 0 && type != 30 && !packed)
      Refuse("tensor " + p.info.name + " is " + TypeName(type) + " (" +
             std::to_string(type) + "), unsupported for " + projector);
    p.info.type = static_cast<Type>(type);
    p.relative = r.Pod<std::uint64_t>();
    pending.push_back(std::move(p));
  }
  std::uint64_t alignment = 32;
  if (const auto at = meta.find("general.alignment");
      at != meta.end() && std::holds_alternative<double>(at->second))
    alignment = static_cast<std::uint64_t>(std::get<double>(at->second));
  if (alignment == 0 || (alignment & (alignment - 1)) != 0)
    Refuse("general.alignment is not a power of two");
  const std::uint64_t data_start =
      (r.position() + alignment - 1) / alignment * alignment;

  // ---- metadata ----
  if (Text(meta, "general.architecture") != "clip")
    Refuse("general.architecture is " + Text(meta, "general.architecture") +
           ", expected clip");
  ExpectNumber(meta, "clip.has_vision_encoder", 1);
  ExpectNumber(meta, "clip.vision.block_count",
               static_cast<double>(expect.layers));
  ExpectNumber(meta, "clip.vision.embedding_length",
               static_cast<double>(expect.hidden));
  ExpectNumber(meta, "clip.vision.feed_forward_length",
               static_cast<double>(expect.mlp));
  ExpectNumber(meta, "clip.vision.attention.head_count",
               static_cast<double>(expect.heads));
  ExpectNumber(meta, "clip.vision.patch_size",
               static_cast<double>(expect.patch));
  ExpectNumber(meta, "clip.vision.image_size",
               static_cast<double>(expect.image_size));
  ExpectNumber(meta, "clip.vision.spatial_merge_size",
               static_cast<double>(expect.merge));
  ExpectNumber(meta, "clip.vision.projection_dim",
               static_cast<double>(expect.projection));
  if (std::abs(Number(meta, "clip.vision.attention.layer_norm_epsilon") -
               expect.eps) > expect.eps * 1e-3)
    Refuse("clip.vision.attention.layer_norm_epsilon is " +
           std::to_string(
               Number(meta, "clip.vision.attention.layer_norm_epsilon")) +
           ", expected " + std::to_string(expect.eps));
  for (const char* key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto at = meta.find(key);
    if (at == meta.end() ||
        !std::holds_alternative<std::vector<double>>(at->second))
      Refuse(std::string("missing ") + key);
    const auto& values = std::get<std::vector<double>>(at->second);
    if (values.size() != 3 || values[0] != 0.5 || values[1] != 0.5 ||
        values[2] != 0.5)
      Refuse(std::string(key) +
             " is not [0.5, 0.5, 0.5] (the tower's pixel normalisation)");
  }

  // ---- the geometry the tower runs with ----
  auto out = std::shared_ptr<MmprojFile>(new MmprojFile());
  out->path_ = file;
  out->expect_ = expect;
  out->expect_.projector_type = projector;
  auto& g = out->geometry_;
  g.layers = expect.layers;
  g.hidden = expect.hidden;
  g.heads = expect.heads;
  g.mlp = expect.mlp;
  g.patch = expect.patch;
  g.temporal_patch = expect.temporal_patch;
  g.merge = expect.merge;
  g.pos_side = expect.pos_side;
  g.out_hidden = expect.hidden * expect.merge * expect.merge;
  g.projector = expect.adapter;
  g.text_hidden = expect.projection;
  g.layer_norm_eps = expect.eps;
  g.feature_norm_eps = expect.eps;  // the text rms_norm_eps (1e-5)
  g.rope_theta = 10000.0;           // the official vision rope_theta
  g.full_layer = OfficialFullLayers(expect.layers);
  if (g.temporal_patch != 2)
    Refuse("only the official two temporal frames are supported");
  ValidateGeometry(g);

  // ---- tensors ----
  const std::uint64_t want_count = 16 * expect.layers + (split_patch ? 10 : 9);
  if (expect.tensor_count && expect.tensor_count != want_count)
    Refuse("tensor count incompatible with projector type");
  out->expect_.tensor_count = want_count;
  if (tensor_count != want_count)
    Refuse(std::to_string(tensor_count) + " tensors, expected " +
           std::to_string(want_count));
  for (auto& p : pending) {
    auto& info = p.info;
    for (const auto d : info.ne)
      if (d == 0)
        Refuse("tensor " + info.name + " has an empty dimension");
    const auto block =
        IsKQuant(info.type)
            ? kquant::kBlockElements
            : (info.type == Type::kQ4_1 || info.type == Type::kQ8_0 ? 32 : 1);
    if (info.ne[0] % block != 0)
      Refuse("tensor " + info.name + " is " +
             TypeName(static_cast<std::uint32_t>(info.type)) +
             " with row length " + std::to_string(info.ne[0]) +
             ", not a multiple of " + std::to_string(block));
    info.bytes = TypeBytes(info.type, info.elements());
    if (p.relative % alignment != 0)
      Refuse("tensor " + info.name + " is not aligned");
    info.offset = data_start + p.relative;
    if (info.offset > file_size || info.bytes > file_size - info.offset)
      Refuse("tensor " + info.name + " lies beyond the end of the file");
    const auto name = info.name;
    if (!out->tensors_.emplace(name, std::move(info)).second)
      Refuse("tensor " + name + " appears twice");
  }
  // Every role the tower needs, with the shape and an accepted type.
  auto check = [&](VisionTensor tensor, std::size_t layer) {
    const auto name = TensorName(tensor, layer);
    const auto at = out->tensors_.find(name);
    if (at == out->tensors_.end())
      Refuse("missing tensor " + name);
    const auto want = ExpectedNe(g, tensor);
    if (at->second.ne != want)
      Refuse("tensor " + name + " has shape " + Join(at->second.ne) +
             ", expected " + Join(want));
    const bool vector_role = at->second.ne.size() == 1;
    if (vector_role && at->second.type != Type::kF32 &&
        at->second.type != Type::kBF16)
      Refuse("tensor " + name + " is quantized but is a bias or norm");
    if (tensor == VisionTensor::kPatchEmbed && at->second.type != Type::kF32 &&
        at->second.type != Type::kBF16)
      Refuse("the patch embedding must be F32 or BF16");
  };
  for (std::size_t k = 0; k < kFirstLayerTensor; ++k)
    check(static_cast<VisionTensor>(k), 0);
  for (std::size_t l = 0; l < g.layers; ++l)
    for (std::size_t k = kFirstLayerTensor; k < kVisionTensorKinds; ++k)
      check(static_cast<VisionTensor>(k), l);
  if (split_patch) {
    const auto& first = out->Find(VisionTensor::kPatchEmbed, 0);
    const auto& second = out->Find("v.patch_embd.weight.1");
    if (first.ne != second.ne || first.type != Type::kF32 ||
        second.type != Type::kF32)
      Refuse("expected two matching F32 patch embedding slices");
  }
  return out;
}

// ---- the weight source -----------------------------------------------------

MmprojWeightSource::MmprojWeightSource(std::shared_ptr<const MmprojFile> file,
                                       std::size_t chunk_bytes)
    : file_(std::move(file)),
      chunk_bytes_(std::max<std::size_t>(chunk_bytes, 1)) {
  if (!file_)
    throw std::invalid_argument("Muse-Glimmer mmproj: no file");
}

std::uint64_t MmprojWeightSource::Bytes(VisionTensor tensor,
                                        std::size_t layer) const {
  const auto& info = file_->Find(tensor, layer);
  std::uint64_t elements = 1;
  for (const auto d : VisionTensorShape(file_->geometry(), tensor))
    elements *= d;
  // Each patch tensor holds one temporal slice (see the header).
  const std::uint64_t file_elements =
      info.elements() * (tensor == VisionTensor::kPatchEmbed
                             ? file_->geometry().temporal_patch
                             : 1);
  if (file_elements != elements)
    Refuse("tensor " + info.name + " has the wrong element count");
  return elements * 2;
}

std::size_t MmprojWeightSource::PeakWorkingBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return peak_;
}

void MmprojWeightSource::Stream(VisionTensor tensor, std::size_t layer,
                                const ChunkSink& sink) const {
  const auto& info = file_->Find(tensor, layer);
  const auto total_bytes = Bytes(tensor, layer);
  const auto& g = file_->geometry();
  std::lock_guard<std::mutex> lock(mutex_);

  Fd fd;
  fd.fd = ::open(file_->path().c_str(), O_RDONLY | O_CLOEXEC);
  if (fd.fd < 0)
    Refuse("cannot open " + file_->path().filename().string() + ": " +
           std::strerror(errno));

  // One "row" is the contiguous run the loops below convert at a time: a
  // matrix row, a whole vector, a table row. The patch embedding is the
  // exception (its rows are rewritten into the tower's two-frame layout).
  const bool patch = tensor == VisionTensor::kPatchEmbed;
  // llama.cpp's converter stores the rows of q and k (and the q/k biases) in
  // its interleaved RoPE order; the tower, like the checkpoint, uses the
  // half-split order. Undo it per head (see MmprojQkSource in the header).
  const bool qk =
      tensor == VisionTensor::kQWeight || tensor == VisionTensor::kQBias ||
      tensor == VisionTensor::kKWeight || tensor == VisionTensor::kKBias;
  const std::uint64_t head_dim = g.head_dim();
  const std::uint64_t cols =
      patch ? info.ne[0] * info.ne[1] * info.ne[2] : info.ne[0];
  const std::uint64_t rows = info.elements() / cols;
  const bool permute_rows = qk && rows > 1;       // weights: whole rows move
  const bool permute_elements = qk && rows == 1;  // biases: values move
  if (permute_rows && rows % head_dim != 0)
    Refuse("tensor " + info.name + " is not a whole number of heads");
  if (permute_elements && cols % head_dim != 0)
    Refuse("tensor " + info.name + " is not a whole number of heads");
  const std::uint64_t out_cols = patch ? cols * g.temporal_patch : cols;
  const auto* second =
      patch && file_->expectation().projector_type == "muse-glimmer-1.5"
          ? &file_->Find("v.patch_embd.weight.1")
          : nullptr;
  const std::uint64_t packed_row = TypeBytes(info.type, cols);
  const std::uint64_t read_row = second ? 2 * packed_row : packed_row;
  const std::uint64_t out_row = out_cols * 2;
  std::uint64_t per_chunk = std::max<std::uint64_t>(
      1, std::min({rows, chunk_bytes_ / read_row, chunk_bytes_ / out_row}));
  if (permute_rows)  // whole heads per chunk
    per_chunk = std::min(
        rows, std::max<std::uint64_t>(1, per_chunk / head_dim) * head_dim);
  // reserve() first: resize() alone may grow the capacity geometrically.
  packed_.reserve(static_cast<std::size_t>(per_chunk * read_row));
  packed_.resize(static_cast<std::size_t>(per_chunk * read_row));
  out_.reserve(static_cast<std::size_t>(per_chunk * out_row));
  out_.resize(static_cast<std::size_t>(per_chunk * out_row));
  row_.reserve(static_cast<std::size_t>(cols));
  row_.resize(static_cast<std::size_t>(cols));
  peak_ = std::max(peak_, packed_.capacity() + out_.capacity() +
                              row_.capacity() * sizeof(float));
  // The file's index of the value at index `i` of the tower's head layout.
  auto qk_source = [head_dim](std::uint64_t i) {
    const auto head = i / head_dim, r = i % head_dim, half = head_dim / 2;
    return head * head_dim + (r < half ? 2 * r : 2 * (r - half) + 1);
  };

  std::uint64_t delivered = 0;
  for (std::uint64_t first = 0; first < rows; first += per_chunk) {
    const auto n = std::min(per_chunk, rows - first);
    PreadExact(fd.fd, packed_.data(), n * packed_row,
               info.offset + first * packed_row, info.name);
    if (second)
      PreadExact(fd.fd, packed_.data() + n * packed_row, n * packed_row,
                 second->offset + first * packed_row, second->name);
    auto* out = reinterpret_cast<std::uint16_t*>(out_.data());
    for (std::uint64_t r = 0; r < n; ++r) {
      const std::uint64_t source_row = permute_rows ? qk_source(r) : r;
      const std::byte* src = packed_.data() + source_row * packed_row;
      std::uint16_t* dst = out + r * out_cols;
      if (info.type == Type::kBF16 && !patch && !permute_elements) {
        std::memcpy(dst, src, static_cast<std::size_t>(cols * 2));
        continue;
      }
      float* row = row_.data();
      switch (info.type) {
        case Type::kF32:
          std::memcpy(row, src, static_cast<std::size_t>(cols * 4));
          break;
        case Type::kBF16:
          for (std::uint64_t i = 0; i < cols; ++i) {
            std::uint16_t half;
            std::memcpy(&half, src + i * 2, 2);
            const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
            std::memcpy(&row[i], &bits, 4);
          }
          break;
        case Type::kQ4_1:
          kquant::DequantizeQ4_1(src, row, static_cast<std::size_t>(cols));
          break;
        case Type::kQ8_0:
          gufo_quant::DequantizeQ8_0(src, row, static_cast<std::size_t>(cols));
          break;
        case Type::kQ4K:
          kquant::DequantizeQ4K(src, row, static_cast<std::size_t>(cols));
          break;
        case Type::kQ6K:
          kquant::DequantizeQ6K(src, row, static_cast<std::size_t>(cols));
          break;
      }
      if (second) {
        for (std::uint64_t i = 0; i < cols; ++i)
          dst[i] = kquant::FloatToBf16(row[i]);
        std::memcpy(row, src + n * packed_row, packed_row);
        for (std::uint64_t i = 0; i < cols; ++i)
          dst[cols + i] = kquant::FloatToBf16(row[i]);
      } else if (patch) {
        // The file's single temporal slice is the sum of the tower's frames.
        const float share = 1.0f / static_cast<float>(g.temporal_patch);
        for (std::uint64_t t = 0; t < g.temporal_patch; ++t)
          for (std::uint64_t i = 0; i < cols; ++i)
            dst[t * cols + i] = kquant::FloatToBf16(row[i] * share);
      } else if (permute_elements) {
        for (std::uint64_t i = 0; i < cols; ++i)
          dst[i] = kquant::FloatToBf16(row[qk_source(i)]);
      } else {
        for (std::uint64_t i = 0; i < cols; ++i)
          dst[i] = kquant::FloatToBf16(row[i]);
      }
    }
    const auto bytes = static_cast<std::size_t>(n * out_row);
    sink(delivered, std::span<const std::byte>(out_.data(), bytes));
    delivered += bytes;
  }
  if (delivered != total_bytes)
    Refuse("tensor " + info.name + " produced " + std::to_string(delivered) +
           " bytes, expected " + std::to_string(total_bytes));
}

}  // namespace muse_glimmer::vision
