// Own work (MIT); see gguf_files.hpp.
#include "muse_glimmer/gguf/gguf_files.hpp"

#include <algorithm>
#include <gufo/ext/gguf_reader.hpp>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>

#include "muse_glimmer/gguf/components.hpp"

namespace muse_glimmer {
namespace {

[[noreturn]] void Fail(const std::filesystem::path& file,
                       const std::string& message) {
  throw std::invalid_argument("Muse-Glimmer GGUF " + file.filename().string() +
                              ": " + message);
}

const char* RoleSuffix(GgufRole role) {
  switch (role) {
    case GgufRole::kTokenEmbd:
      return "token_embd.weight";
    case GgufRole::kOutputNorm:
      return "output_norm.weight";
    case GgufRole::kOutput:
      return "output.weight";
    case GgufRole::kAttnNorm:
      return "attn_norm.weight";
    case GgufRole::kAttnQ:
      return "attn_q.weight";
    case GgufRole::kAttnK:
      return "attn_k.weight";
    case GgufRole::kAttnV:
      return "attn_v.weight";
    case GgufRole::kAttnGate:
      return "attn_gate.weight";
    case GgufRole::kAttnOutput:
      return "attn_output.weight";
    case GgufRole::kAttnQNorm:
      return "attn_q_norm.weight";
    case GgufRole::kAttnKNorm:
      return "attn_k_norm.weight";
    case GgufRole::kPostAttnNorm:
      return "post_attention_norm.weight";
    case GgufRole::kFfnNorm:
      return "ffn_norm.weight";
    case GgufRole::kFfnGate:
      return "ffn_gate.weight";
    case GgufRole::kFfnUp:
      return "ffn_up.weight";
    case GgufRole::kFfnDown:
      return "ffn_down.weight";
    case GgufRole::kPostFfwNorm:
      return "post_ffw_norm.weight";
  }
  return "?";
}

bool IsLayerRole(GgufRole role) {
  return role != GgufRole::kTokenEmbd && role != GgufRole::kOutputNorm &&
         role != GgufRole::kOutput;
}

GgufFiles FromReader(const gufo::core::GgufReader& reader,
                     const std::filesystem::path& file,
                     const GgufOpenOptions& options) {
  GgufFiles out;
  out.model = file;
  out.file_size = reader.GetSize();
  try {
    out.config = ParseGgufConfig(reader);
    if (options.require_official)
      RequireOfficialConfig(out.config);
  } catch (const std::invalid_argument& error) {
    Fail(file, error.what());
  }
  const auto& c = out.config;
  if (const auto text = reader.GetMetadataString("tokenizer.chat_template"))
    out.chat_template = std::string(*text);
  out.file_type = reader.GetMetadataUint32("general.file_type").value_or(0);

  // The expected table, in upload order.
  std::vector<std::pair<GgufRole, int>> expected;
  expected.emplace_back(GgufRole::kTokenEmbd, -1);
  for (std::size_t l = 0; l < c.layers; ++l)
    for (const auto role : kGgufLayerRoles)
      expected.emplace_back(role, static_cast<int>(l));
  expected.emplace_back(GgufRole::kOutputNorm, -1);
  expected.emplace_back(GgufRole::kOutput, -1);
  const auto tensors = reader.GetTensors();
  if (tensors.size() != expected.size())
    Fail(file, "has " + std::to_string(tensors.size()) + " tensors, expected " +
                   std::to_string(expected.size()) + " (3 + " +
                   std::to_string(kGgufTensorsPerLayer) + " x " +
                   std::to_string(c.layers) + ")");
  std::unordered_map<std::string_view, const gufo::core::GgufTensorInfo*>
      by_name;
  for (const auto& t : tensors)
    if (!by_name.emplace(t.name, &t).second)
      Fail(file, "duplicate tensor " + std::string(t.name));

  const auto* base = static_cast<const std::byte*>(reader.GetData());
  for (const auto& [role, layer] : expected) {
    const auto name = GgufTensorName(role, layer);
    const auto found = by_name.find(name);
    if (found == by_name.end())
      Fail(file, "missing tensor " + name);
    const auto& info = *found->second;
    GgufTensor t;
    t.name = name;
    t.role = role;
    t.layer = layer;
    t.dims.assign(info.dimensions.begin(), info.dimensions.end());
    const auto shape = GgufShape(c, role);
    // GGML's Q8_0 writer pads the original rank with singleton axes.
    // Keep every logical dimension, including a real size-one axis.
    if (c.train_context == gguf::kContext15 && t.dims.size() == 4)
      while (t.dims.size() > shape.size() && t.dims.back() == 1)
        t.dims.pop_back();
    if (t.dims != shape) {
      std::string got, want;
      for (const auto d : t.dims)
        got += (got.empty() ? "" : ",") + std::to_string(d);
      for (const auto d : shape)
        want += (want.empty() ? "" : ",") + std::to_string(d);
      Fail(file, name + " has shape (" + got + "), expected (" + want + ")");
    }
    const auto code = static_cast<std::uint32_t>(info.type);
    if (!IsAcceptedType(code))
      Fail(file, name + " is stored as " +
                     std::string(gufo::core::ToString(info.type)) +
                     "; this engine computes on Q4_K, Q5_K, Q6_K, Q8_0 "
                     "matrices and F32 vectors only");
    t.type = static_cast<QuantType>(code);
    if (IsVectorRole(role) != (t.type == QuantType::kF32))
      Fail(file, name + " is stored as " + std::string(QuantTypeName(t.type)) +
                     (IsVectorRole(role) ? ", expected F32"
                                         : ", expected a block format"));
    const auto row = t.row_bytes();
    if (!row)
      Fail(file, name + ": rows of " + std::to_string(t.cols()) +
                     " are not whole " + std::string(QuantTypeName(t.type)) +
                     " blocks");
    t.bytes = row * t.rows();
    if (!info.sized || info.size_bytes != t.bytes)
      Fail(file, name + " holds " + std::to_string(info.size_bytes) +
                     " bytes, expected " + std::to_string(t.bytes));
    const auto* data = static_cast<const std::byte*>(info.data);
    if (!data || data < base ||
        static_cast<std::uint64_t>(data - base) > out.file_size ||
        t.bytes > out.file_size - static_cast<std::uint64_t>(data - base))
      Fail(file, name + " lies outside the file");
    t.offset = static_cast<std::uint64_t>(data - base);
    out.weight_bytes += t.bytes;
    out.tensors.push_back(std::move(t));
  }
  return out;
}

}  // namespace

std::string GgufTensorName(GgufRole role, int layer) {
  if (!IsLayerRole(role))
    return RoleSuffix(role);
  return "blk." + std::to_string(layer) + "." + RoleSuffix(role);
}

bool IsVectorRole(GgufRole role) {
  switch (role) {
    case GgufRole::kOutputNorm:
    case GgufRole::kAttnNorm:
    case GgufRole::kAttnQNorm:
    case GgufRole::kAttnKNorm:
    case GgufRole::kPostAttnNorm:
    case GgufRole::kFfnNorm:
    case GgufRole::kPostFfwNorm:
      return true;
    default:
      return false;
  }
}

std::vector<std::uint64_t> GgufShape(const GgufTextConfig& c, GgufRole role) {
  const std::uint64_t h = c.hidden, q = c.q_width(), kv = c.kv_width(),
                      f = c.mlp, v = c.vocab, d = c.head_dim;
  switch (role) {
    case GgufRole::kTokenEmbd:
    case GgufRole::kOutput:
      return {h, v};
    case GgufRole::kOutputNorm:
    case GgufRole::kAttnNorm:
    case GgufRole::kPostAttnNorm:
    case GgufRole::kFfnNorm:
    case GgufRole::kPostFfwNorm:
      return {h};
    case GgufRole::kAttnQNorm:
    case GgufRole::kAttnKNorm:
      return {d};
    case GgufRole::kAttnQ:
    case GgufRole::kAttnGate:
      return {h, q};
    case GgufRole::kAttnK:
    case GgufRole::kAttnV:
      return {h, kv};
    case GgufRole::kAttnOutput:
      return {q, h};
    case GgufRole::kFfnGate:
    case GgufRole::kFfnUp:
      return {h, f};
    case GgufRole::kFfnDown:
      return {f, h};
  }
  return {};
}

const GgufTensor& GgufFiles::Find(GgufRole role, int layer) const {
  for (const auto& t : tensors)
    if (t.role == role && t.layer == layer)
      return t;
  throw std::invalid_argument("Muse-Glimmer GGUF: no tensor " +
                              GgufTensorName(role, layer));
}

std::string GgufFiles::TypeSummary() const {
  std::map<std::uint32_t, std::size_t> counts;
  for (const auto& t : tensors)
    ++counts[static_cast<std::uint32_t>(t.type)];
  std::string out;
  for (const auto& [code, count] : counts)
    out += (out.empty() ? "" : ", ") +
           std::string(QuantTypeName(static_cast<QuantType>(code))) + " " +
           std::to_string(count);
  return out;
}

GgufFiles OpenGgufFiles(const std::filesystem::path& model,
                        const GgufOpenOptions& options) {
  std::string error;
  // The reader maps the file while the header is parsed; it is destroyed
  // (unmapped) when this function returns.
  const auto reader = gufo::core::GgufReader::OpenFile(model, &error);
  if (!reader)
    throw std::runtime_error("Muse-Glimmer GGUF " + model.string() +
                             ": cannot open: " + error);
  return FromReader(*reader, model, options);
}

GgufFiles ParseGgufImage(std::span<const std::byte> image,
                         const std::filesystem::path& label,
                         const GgufOpenOptions& options) {
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &error);
  if (!reader)
    Fail(label, "cannot parse: " + error);
  return FromReader(*reader, label, options);
}

std::optional<std::filesystem::path> FindMainGguf(
    const std::filesystem::path& directory) {
  std::optional<std::filesystem::path> found;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
    if (!entry.is_regular_file(ec) || entry.path().extension() != ".gguf")
      continue;
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenFile(entry.path(), &error);
    if (!reader)
      continue;
    const auto arch = reader->GetMetadataString("general.architecture");
    if (!arch || *arch != kGgufArchitecture)
      continue;
    if (found)
      throw std::invalid_argument(
          "Muse-Glimmer GGUF: more than one muse-glimmer file in " +
          directory.string() + ": " + found->filename().string() + ", " +
          entry.path().filename().string());
    found = entry.path();
  }
  return found;
}

}  // namespace muse_glimmer
