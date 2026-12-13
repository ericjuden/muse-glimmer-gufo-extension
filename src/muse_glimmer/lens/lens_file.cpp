// SPDX-License-Identifier: MIT
// Structure of the checks follows mecattaf/qwen38-jlens-gufo-extension @
// 19012d1 src/jlens/lens.cpp (Apache-2.0, same author); rewritten for both J
// layouts, the byte-range table and the expected-d_model check.
#include "muse_glimmer/lens/lens_file.hpp"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <system_error>

#include "muse_glimmer/lens/pt_reader.hpp"

namespace muse_glimmer::lens {

struct LensFile::Impl {
  PtArchive archive;
  std::map<std::uint32_t, std::span<const std::uint16_t>> j;
};

namespace {

[[noreturn]] void Fail(const std::string& what) {
  throw std::runtime_error("lens: " + what);
}

using Kind = pickle::Node::Kind;

std::int64_t IntMember(const pickle::Node& root, const char* key) {
  const pickle::Node* n = root.Find(key);
  if (!n)
    Fail(std::string("data.pkl has no '") + key + "' entry");
  if (n->kind != Kind::kInt)
    Fail(std::string("'") + key + "' is not an integer");
  return n->i;
}

// Checks one tensor reference against (count matrices of d x d) and returns
// the storage entry name; `lead` is 0 for a plain matrix, else the stack size.
std::string CheckTensor(const pickle::TensorRef& t, std::int64_t d,
                        std::int64_t lead, const std::string& what) {
  if (t.storage.type != "torch.HalfStorage")
    Fail(what + ": dtype " + t.storage.type +
         " is not torch.HalfStorage (float16)");
  if (t.storage.location != "cpu")
    Fail(what + ": storage location is '" + t.storage.location + "', not cpu");
  const bool stacked = lead > 0;
  const std::size_t rank = stacked ? 3 : 2;
  const std::string want_shape =
      (stacked ? "(" + std::to_string(lead) + ", " : std::string("(")) +
      std::to_string(d) + ", " + std::to_string(d) + ")";
  if (t.shape.size() != rank || t.shape[rank - 2] != d ||
      t.shape[rank - 1] != d || (stacked && t.shape[0] != lead))
    Fail(what + ": shape is not " + want_shape);
  if (t.stride.size() != rank || t.stride[rank - 1] != 1 ||
      t.stride[rank - 2] != d || (stacked && t.stride[0] != d * d))
    Fail(what + ": strides are not contiguous row-major");
  if (t.offset != 0)
    Fail(what + ": storage offset " + std::to_string(t.offset) + " is not 0");
  if (t.requires_grad)
    Fail(what + ": tensor requires grad");
  const std::int64_t numel = (stacked ? lead : 1) * d * d;
  if (t.storage.numel != numel)
    Fail(what + ": storage holds " + std::to_string(t.storage.numel) +
         " elements, expected " + std::to_string(numel));
  return "data/" + t.storage.key;
}

}  // namespace

LensFile LensFile::Open(const std::string& path, std::size_t expected_d_model) {
  auto impl = std::make_shared<Impl>(Impl{PtArchive::Open(path), {}});
  const PtArchive& ar = impl->archive;
  const pickle::Node& root = *ar.root();
  if (root.kind != Kind::kDict)
    Fail("data.pkl does not hold a dict");
  if (ar.byteorder() != "little")
    Fail("byteorder is '" + ar.byteorder() +
         "'; only little-endian files are supported");
  for (const auto& kv : root.dict) {
    const std::string key = kv.first->kind == Kind::kString ? kv.first->s : "";
    if (key != "J" && key != "n_prompts" && key != "source_layers" &&
        key != "d_model")
      Fail("data.pkl holds an unexpected member '" + key + "'");
  }

  const std::int64_t d = IntMember(root, "d_model");
  const std::int64_t n_prompts = IntMember(root, "n_prompts");
  if (d <= 0 || d > (1 << 20))
    Fail("d_model " + std::to_string(d) + " is out of range");
  if (expected_d_model != 0 && static_cast<std::size_t>(d) != expected_d_model)
    Fail("d_model is " + std::to_string(d) + ", expected " +
         std::to_string(expected_d_model) + " (a lens for another model?)");
  if (n_prompts < 0)
    Fail("n_prompts is negative");

  LensFile out;
  out.d_model_ = static_cast<std::size_t>(d);
  out.n_prompts_ = static_cast<std::size_t>(n_prompts);

  const pickle::Node* layers = root.Find("source_layers");
  if (!layers)
    Fail("data.pkl has no 'source_layers' entry");
  if (layers->kind != Kind::kList && layers->kind != Kind::kTuple)
    Fail("'source_layers' is not a list");
  for (const auto& l : layers->items) {
    if (l->kind != Kind::kInt || l->i < 0 ||
        l->i > std::numeric_limits<std::uint32_t>::max())
      Fail("'source_layers' holds a value that is not a layer index");
    out.source_layers_.push_back(static_cast<std::uint32_t>(l->i));
  }
  if (out.source_layers_.empty())
    Fail("'source_layers' is empty");
  {
    auto sorted = out.source_layers_;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
      Fail("'source_layers' lists a layer twice");
  }

  const pickle::Node* jn = root.Find("J");
  if (!jn)
    Fail("data.pkl has no 'J' entry");
  const std::uint64_t matrix_bytes =
      static_cast<std::uint64_t>(d) * static_cast<std::uint64_t>(d) * 2;

  const auto add = [&](std::uint32_t layer, const std::string& entry,
                       std::uint64_t entry_bytes, std::uint64_t within) {
    const std::string L = "layer " + std::to_string(layer);
    std::span<const std::uint8_t> bytes;
    try {
      if (ar.EntrySize(entry) != entry_bytes)
        Fail(L + ": storage entry '" + entry + "' has " +
             std::to_string(ar.EntrySize(entry)) + " bytes, expected " +
             std::to_string(entry_bytes));
      bytes = ar.Entry(entry);
    } catch (const std::runtime_error& e) {
      const std::string m = e.what();
      if (m.rfind("lens: ", 0) == 0)
        throw;
      Fail(L + ": " + m);
    }
    const std::uint8_t* start = bytes.data() + within;
    if (reinterpret_cast<std::uintptr_t>(start) % alignof(std::uint16_t) != 0)
      Fail(L + ": the matrix is not 2-byte aligned in the file");
    if (!impl->j
             .emplace(layer, std::span<const std::uint16_t>(
                                 reinterpret_cast<const std::uint16_t*>(start),
                                 static_cast<std::size_t>(d * d)))
             .second)
      Fail(L + " appears twice in 'J'");
    LayerMatrix m;
    m.layer = layer;
    m.dtype = "float16";
    m.shape = {static_cast<std::uint64_t>(d), static_cast<std::uint64_t>(d)};
    m.entry = entry;
    m.file_offset = ar.EntryOffset(entry) + within;
    m.bytes = matrix_bytes;
    out.matrices_.push_back(std::move(m));
  };

  if (jn->kind == Kind::kDict) {
    out.layout_ = JLayout::kDict;
    for (const auto& [key, val] : jn->dict) {
      if (key->kind != Kind::kInt || key->i < 0 ||
          key->i > std::numeric_limits<std::uint32_t>::max())
        Fail("a key of 'J' is not a layer index");
      const auto layer = static_cast<std::uint32_t>(key->i);
      const std::string L = "layer " + std::to_string(layer);
      if (val->kind != Kind::kTensor)
        Fail(L + ": the value is not a tensor");
      add(layer, CheckTensor(val->tensor, d, 0, L), matrix_bytes, 0);
    }
  } else if (jn->kind == Kind::kTensor) {
    out.layout_ = JLayout::kStacked;
    const auto n = static_cast<std::int64_t>(out.source_layers_.size());
    const std::string entry = CheckTensor(jn->tensor, d, n, "stacked 'J'");
    for (std::size_t i = 0; i < out.source_layers_.size(); ++i)
      add(out.source_layers_[i], entry,
          matrix_bytes * static_cast<std::uint64_t>(n), matrix_bytes * i);
  } else {
    Fail("'J' is neither a dict of matrices nor one tensor");
  }

  for (const std::uint32_t l : out.source_layers_)
    if (impl->j.find(l) == impl->j.end())
      Fail("source layer " + std::to_string(l) + " has no matrix in 'J'");
  if (impl->j.size() != out.source_layers_.size())
    Fail("'J' holds " + std::to_string(impl->j.size()) +
         " matrices but 'source_layers' lists " +
         std::to_string(out.source_layers_.size()));
  std::sort(out.matrices_.begin(), out.matrices_.end(),
            [](const LayerMatrix& a, const LayerMatrix& b) {
              return a.layer < b.layer;
            });

  std::error_code ec;
  out.file_size_ = std::filesystem::file_size(path, ec);
  if (ec)
    out.file_size_ = 0;
  for (const LayerMatrix& m : out.matrices_)
    if (out.file_size_ && m.file_offset + m.bytes > out.file_size_)
      Fail("layer " + std::to_string(m.layer) +
           ": the matrix ends past the end of the file");
  out.impl_ = std::move(impl);
  return out;
}

bool LensFile::Has(std::uint32_t layer) const {
  return impl_ && impl_->j.find(layer) != impl_->j.end();
}

std::span<const std::uint16_t> LensFile::J(std::uint32_t layer) const {
  if (impl_) {
    const auto it = impl_->j.find(layer);
    if (it != impl_->j.end())
      return it->second;
  }
  throw std::out_of_range("lens: layer " + std::to_string(layer) +
                          " has no matrix");
}

std::string ResolveLensPath(const std::string& directory_or_file) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(directory_or_file);
  if (fs::is_regular_file(p, ec))
    return p.string();
  if (!fs::is_directory(p, ec))
    Fail("'" + directory_or_file + "' is neither a file nor a directory");
  std::vector<fs::path> found;
  for (const auto& e : fs::directory_iterator(p, ec))
    if (e.is_regular_file(ec) && e.path().extension() == ".pt")
      found.push_back(e.path());
  if (found.size() != 1)
    Fail("'" + directory_or_file +
         "' must hold exactly one .pt file, it holds " +
         std::to_string(found.size()));
  return found.front().string();
}

}  // namespace muse_glimmer::lens
