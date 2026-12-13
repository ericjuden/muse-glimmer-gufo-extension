// Test and probe helpers: read tensors of a small safetensors file (the
// captures and tables) into host vectors, and write the probe's and the
// parity test's dumps. Own work (MIT). Header-only, HIP-free; never linked
// into a provider.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace muse_glimmer::testing {

class Safetensors {
public:
  explicit Safetensors(const std::filesystem::path& path) : path_(path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
      throw std::runtime_error("cannot open " + path.string());
    bytes_.assign(std::istreambuf_iterator<char>(input), {});
    header_ = gufo::safetensors::Parse(
        std::as_bytes(std::span(bytes_.data(), bytes_.size())));
  }
  bool Has(const std::string& name) const { return Find(name) != nullptr; }
  std::vector<std::string> Names(const std::string& prefix = {}) const {
    std::vector<std::string> names;
    for (const auto& tensor : header_.tensors)
      if (tensor.name.rfind(prefix, 0) == 0)
        names.push_back(tensor.name);
    return names;
  }
  const std::vector<std::uint64_t>& Shape(const std::string& name) const {
    return Require(name).shape;
  }
  // Any float type (F32, BF16, F16) widened to FP32.
  std::vector<float> Floats(const std::string& name) const {
    const auto& t = Require(name);
    const auto* data = Payload(t);
    const auto bytes = t.end - t.begin;
    std::vector<float> out;
    using gufo::safetensors::Dtype;
    if (t.dtype == Dtype::kF32) {
      out.resize(bytes / 4);
      std::memcpy(out.data(), data, bytes);
    } else if (t.dtype == Dtype::kBF16 || t.dtype == Dtype::kF16) {
      out.resize(bytes / 2);
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, data + 2 * i, 2);
        out[i] = t.dtype == Dtype::kBF16 ? Bf16(h) : Half(h);
      }
    } else if (t.dtype == Dtype::kF64) {
      out.resize(bytes / 8);
      for (std::size_t i = 0; i < out.size(); ++i) {
        double d;
        std::memcpy(&d, data + 8 * i, 8);
        out[i] = static_cast<float>(d);
      }
    } else {
      throw std::runtime_error(name + ": not a float tensor");
    }
    return out;
  }
  // Raw 16-bit words of a BF16/F16/I16/U16 tensor.
  std::vector<std::uint16_t> Words(const std::string& name) const {
    const auto& t = Require(name);
    if (gufo::safetensors::Bits(t.dtype) != 16)
      throw std::runtime_error(name + ": not a 16-bit tensor");
    std::vector<std::uint16_t> out((t.end - t.begin) / 2);
    std::memcpy(out.data(), Payload(t), t.end - t.begin);
    return out;
  }
  // I32/I64/U32 widened (or narrowed with a range check) to int32.
  std::vector<std::int32_t> Ints(const std::string& name) const {
    const auto& t = Require(name);
    using gufo::safetensors::Dtype;
    const auto* data = Payload(t);
    std::vector<std::int32_t> out;
    if (t.dtype == Dtype::kI32 || t.dtype == Dtype::kU32) {
      out.resize((t.end - t.begin) / 4);
      std::memcpy(out.data(), data, t.end - t.begin);
    } else if (t.dtype == Dtype::kI64) {
      out.resize((t.end - t.begin) / 8);
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::int64_t v;
        std::memcpy(&v, data + 8 * i, 8);
        if (v < INT32_MIN || v > INT32_MAX)
          throw std::runtime_error(name + ": value outside int32");
        out[i] = static_cast<std::int32_t>(v);
      }
    } else {
      throw std::runtime_error(name + ": not an integer tensor");
    }
    return out;
  }
  const std::filesystem::path& path() const { return path_; }

  static float Bf16(std::uint16_t h) {
    const std::uint32_t bits = std::uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
  static float Half(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1U, exponent = (h >> 10) & 31U,
                        mantissa = h & 1023U;
    float magnitude;
    if (exponent == 0)
      magnitude = std::ldexp(float(mantissa), -24);
    else if (exponent == 31)
      magnitude = mantissa ? NAN : INFINITY;
    else
      magnitude = std::ldexp(float(mantissa | 1024U), int(exponent) - 25);
    return sign ? -magnitude : magnitude;
  }

private:
  const gufo::safetensors::Tensor* Find(const std::string& name) const {
    for (const auto& tensor : header_.tensors)
      if (tensor.name == name)
        return &tensor;
    return nullptr;
  }
  const gufo::safetensors::Tensor& Require(const std::string& name) const {
    const auto* t = Find(name);
    if (!t)
      throw std::runtime_error(path_.filename().string() + ": no tensor " +
                               name);
    return *t;
  }
  const char* Payload(const gufo::safetensors::Tensor& t) const {
    return bytes_.data() + header_.payload_offset + t.begin;
  }

  std::filesystem::path path_;
  std::vector<char> bytes_;
  gufo::safetensors::Header header_;
};

// Collects named tensors and writes one safetensors file (F32, I32).
class SafetensorsWriter {
public:
  void Floats(const std::string& name, std::vector<std::uint64_t> shape,
              const std::vector<float>& values) {
    Add(name, "F32", std::move(shape), values.data(), values.size() * 4);
  }
  void Ints(const std::string& name, std::vector<std::uint64_t> shape,
            const std::vector<std::int32_t>& values) {
    Add(name, "I32", std::move(shape), values.data(), values.size() * 4);
  }
  // 16-bit words under a 16-bit dtype name ("BF16", "F16", "I16").
  void Words(const std::string& name, const char* dtype,
             std::vector<std::uint64_t> shape,
             const std::vector<std::uint16_t>& values) {
    std::uint64_t elements = 1;
    for (const auto d : shape)
      elements *= d;
    if (elements != values.size())
      throw std::invalid_argument(name + ": shape does not match the data");
    Entry entry{name, dtype, std::move(shape), {}};
    entry.bytes.resize(values.size() * 2);
    if (!values.empty())
      std::memcpy(entry.bytes.data(), values.data(), values.size() * 2);
    entries_.push_back(std::move(entry));
  }
  void Metadata(const std::string& key, const std::string& value) {
    metadata_[key] = value;
  }
  void Write(const std::filesystem::path& path) const {
    auto header = gufo::json::Value::object();
    if (!metadata_.empty()) {
      auto meta = gufo::json::Value::object();
      for (const auto& [k, v] : metadata_)
        meta.append_member(k, gufo::json::Value(v));
      header.append_member("__metadata__", std::move(meta));
    }
    std::uint64_t offset = 0;
    for (const auto& entry : entries_) {
      auto tensor = gufo::json::Value::object();
      tensor.append_member("dtype", gufo::json::Value(entry.dtype));
      auto shape = gufo::json::Value::array();
      for (const auto d : entry.shape)
        shape.push_back(gufo::json::Value(static_cast<unsigned long long>(d)));
      tensor.append_member("shape", std::move(shape));
      auto offsets = gufo::json::Value::array();
      offsets.push_back(
          gufo::json::Value(static_cast<unsigned long long>(offset)));
      offset += entry.bytes.size();
      offsets.push_back(
          gufo::json::Value(static_cast<unsigned long long>(offset)));
      tensor.append_member("data_offsets", std::move(offsets));
      header.append_member(entry.name, std::move(tensor));
    }
    auto text = header.dump();
    while ((text.size() + 8) % 8)
      text.push_back(' ');
    std::ofstream output(path, std::ios::binary);
    if (!output)
      throw std::runtime_error("cannot write " + path.string());
    const std::uint64_t length = text.size();
    char prefix[8];
    for (int i = 0; i < 8; ++i)
      prefix[i] = static_cast<char>((length >> (8 * i)) & 255U);
    output.write(prefix, 8);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    for (const auto& entry : entries_)
      output.write(entry.bytes.data(),
                   static_cast<std::streamsize>(entry.bytes.size()));
    if (!output)
      throw std::runtime_error("cannot write " + path.string());
  }

private:
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<char> bytes;
  };
  void Add(const std::string& name, const char* dtype,
           std::vector<std::uint64_t> shape, const void* data,
           std::size_t bytes) {
    std::uint64_t elements = 1;
    for (const auto d : shape)
      elements *= d;
    if (elements * 4 != bytes)
      throw std::invalid_argument(name + ": shape does not match the data");
    Entry entry{name, dtype, std::move(shape), {}};
    entry.bytes.resize(bytes);
    if (bytes)
      std::memcpy(entry.bytes.data(), data, bytes);
    entries_.push_back(std::move(entry));
  }
  std::vector<Entry> entries_;
  std::map<std::string, std::string> metadata_;
};

// Relative L2 distance ||a - b|| / ||b|| in double.
inline double RelativeL2(const float* a, const float* b, std::size_t n) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = double(a[i]) - double(b[i]);
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

}  // namespace muse_glimmer::testing
