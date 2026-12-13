// SPDX-License-Identifier: Apache-2.0
// Taken from mecattaf/qwen38-jlens-gufo-extension @ 19012d1 (branch jlens-core,
// src/jlens/pt_reader.hpp, Apache-2.0; same author). Changes: namespace
// muse_glimmer::lens, include path, and PtArchive::EntryOffset (the absolute
// file offset of an entry's data). See UPSTREAM.md.
// Reader for torch `.pt` archives (zip, stored entries, pickle protocol 2)
// without torch and without executing anything: a zip central-directory
// reader (zip32 and zip64) and a pickle reader restricted to a fixed set of
// opcodes and globals. Every refusal is a std::runtime_error with a precise
// message. Base-agnostic.
#ifndef MUSE_GLIMMER_LENS_PT_READER_HPP_
#define MUSE_GLIMMER_LENS_PT_READER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace muse_glimmer::lens {

/// Read-only private mapping of a whole file.
class MappedFile {
public:
  static MappedFile Open(const std::string& path);
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile();
  std::span<const std::uint8_t> bytes() const noexcept {
    return {data_, size_};
  }

private:
  MappedFile() = default;
  const std::uint8_t* data_{nullptr};
  std::size_t size_{0};
};

/// One central-directory record.
struct ZipEntry {
  std::string name;
  std::uint16_t flags{0};
  std::uint16_t method{0};  // 0 = stored
  std::uint64_t compressed_size{0};
  std::uint64_t size{0};
  std::uint64_t local_offset{0};
};

/// Central directory of a zip32 or zip64 archive held in memory.
std::vector<ZipEntry> ReadZipDirectory(std::span<const std::uint8_t> file);

/// The bytes of a stored entry (reads the local header for the data offset).
/// Throws for compressed or encrypted entries and for ranges outside the file.
std::span<const std::uint8_t> ZipEntryData(std::span<const std::uint8_t> file,
                                           const ZipEntry& entry);

namespace pickle {

struct Node;
using NodePtr = std::shared_ptr<Node>;

/// `("storage", torch.HalfStorage, key, location, numel)` persistent id.
struct StorageRef {
  std::string type;      // "torch.HalfStorage"
  std::string key;       // entry `data/<key>`
  std::string location;  // "cpu"
  std::int64_t numel{0};
};

/// `torch._utils._rebuild_tensor_v2(storage, offset, size, stride,
/// requires_grad, hooks)`.
struct TensorRef {
  StorageRef storage;
  std::int64_t offset{0};
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> stride;
  bool requires_grad{false};
};

/// A value the restricted reader can produce. Dicts keep insertion order;
/// keys are ints or strings.
struct Node {
  enum class Kind : std::uint8_t {
    kBool,
    kInt,
    kString,
    kTuple,
    kList,
    kDict,
    kGlobal,
    kStorage,
    kTensor
  };
  Kind kind{Kind::kInt};
  bool b{false};
  std::int64_t i{0};
  std::string s;               // string value, or "module.name" for a global
  std::vector<NodePtr> items;  // tuple / list
  std::vector<std::pair<NodePtr, NodePtr>> dict;  // dict (also OrderedDict)
  StorageRef storage;                             // kStorage
  TensorRef tensor;                               // kTensor

  const Node* Find(const std::string& key) const;  // string key
  const Node* FindInt(std::int64_t key) const;     // int key
};

/// Run the restricted pickle program in `data`. Allowed opcodes: PROTO,
/// EMPTY_DICT, BINPUT, LONG_BINPUT, BINGET, LONG_BINGET, MARK, BINUNICODE,
/// GLOBAL, BININT, BININT1, BININT2, TUPLE, TUPLE1, TUPLE2, TUPLE3, BINPERSID,
/// REDUCE, NEWFALSE, NEWTRUE, EMPTY_TUPLE, EMPTY_LIST, APPEND, APPENDS,
/// SETITEM, SETITEMS, STOP. Allowed globals: torch._utils._rebuild_tensor_v2,
/// torch.HalfStorage, collections.OrderedDict. Anything else throws.
NodePtr Load(std::span<const std::uint8_t> data);

}  // namespace pickle

/// A torch archive: the entry table, the parsed `data.pkl` and storage access.
class PtArchive {
public:
  /// Maps `path` and parses it; the archive owns the mapping.
  static PtArchive Open(const std::string& path);
  /// Parses bytes the caller keeps alive for as long as the archive is used.
  static PtArchive FromBytes(std::span<const std::uint8_t> bytes);

  const std::string& prefix() const noexcept { return prefix_; }  // "<name>/"
  const pickle::NodePtr& root() const noexcept { return root_; }
  std::size_t entry_count() const noexcept { return entries_.size(); }
  /// `<prefix>byteorder` text, "little" when the entry is absent.
  const std::string& byteorder() const noexcept { return byteorder_; }
  /// Entry `<prefix><relative>`; throws when absent, compressed or out of
  /// range.
  std::span<const std::uint8_t> Entry(const std::string& relative) const;
  /// Size recorded for entry `<prefix><relative>`; throws when absent.
  std::uint64_t EntrySize(const std::string& relative) const;
  /// Absolute file offset of the first data byte of entry `<prefix><relative>`.
  std::uint64_t EntryOffset(const std::string& relative) const;
  /// Entry `<prefix>data/<key>`.
  std::span<const std::uint8_t> Storage(const std::string& key) const {
    return Entry("data/" + key);
  }

private:
  PtArchive() = default;
  void Parse();
  const ZipEntry& Find(const std::string& relative) const;

  std::shared_ptr<MappedFile> map_;
  std::span<const std::uint8_t> bytes_;
  std::vector<ZipEntry> entries_;
  std::string prefix_;
  pickle::NodePtr root_;
  std::string byteorder_{"little"};
};

}  // namespace muse_glimmer::lens

#endif  // MUSE_GLIMMER_LENS_PT_READER_HPP_
