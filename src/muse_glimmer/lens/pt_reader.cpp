// SPDX-License-Identifier: Apache-2.0
// Taken from mecattaf/qwen38-jlens-gufo-extension @ 19012d1 (branch jlens-core,
// src/jlens/pt_reader.cpp, Apache-2.0; same author). Changes: namespace
// muse_glimmer::lens, include path, PtArchive::EntryOffset. See UPSTREAM.md.
#include "muse_glimmer/lens/pt_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

namespace muse_glimmer::lens {
namespace {

[[noreturn]] void Fail(const std::string& what) {
  throw std::runtime_error("pt: " + what);
}

std::string Hex(unsigned v) {
  char b[8];
  std::snprintf(b, sizeof(b), "0x%02x", v);
  return b;
}

// ---- little-endian reads with bounds checks -------------------------------

std::uint64_t Rd(std::span<const std::uint8_t> d, std::uint64_t off, unsigned n,
                 const char* what) {
  if (off > d.size() || n > d.size() - off)
    Fail(std::string("truncated data while reading ") + what + " at byte " +
         std::to_string(off));
  std::uint64_t v = 0;
  for (unsigned k = 0; k < n; ++k)
    v |= static_cast<std::uint64_t>(d[off + k]) << (8 * k);
  return v;
}

constexpr std::uint32_t kEocdSig = 0x06054b50U;
constexpr std::uint32_t kEocd64Sig = 0x06064b50U;
constexpr std::uint32_t kLoc64Sig = 0x07064b50U;
constexpr std::uint32_t kCdSig = 0x02014b50U;
constexpr std::uint32_t kLocalSig = 0x04034b50U;
constexpr std::uint32_t k32 = 0xFFFFFFFFU;
constexpr std::uint16_t k16 = 0xFFFFU;
constexpr std::size_t kMaxPickle = std::size_t{64} << 20;

}  // namespace

// ---- MappedFile -------------------------------------------------------------

MappedFile MappedFile::Open(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    Fail("cannot open '" + path + "': " + std::strerror(errno));
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const int e = errno;
    ::close(fd);
    Fail("cannot stat '" + path + "': " + std::strerror(e));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    Fail("'" + path + "' is not a regular file");
  }
  if (st.st_size <= 0) {
    ::close(fd);
    Fail("'" + path + "' is empty");
  }
  void* p = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ,
                   MAP_PRIVATE, fd, 0);
  const int e = errno;
  ::close(fd);
  if (p == MAP_FAILED)
    Fail("cannot map '" + path + "': " + std::strerror(e));
  MappedFile m;
  m.data_ = static_cast<const std::uint8_t*>(p);
  m.size_ = static_cast<std::size_t>(st.st_size);
  return m;
}

MappedFile::MappedFile(MappedFile&& o) noexcept
    : data_(std::exchange(o.data_, nullptr)),
      size_(std::exchange(o.size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
  if (this != &o) {
    if (data_)
      ::munmap(const_cast<std::uint8_t*>(data_), size_);
    data_ = std::exchange(o.data_, nullptr);
    size_ = std::exchange(o.size_, 0);
  }
  return *this;
}

MappedFile::~MappedFile() {
  if (data_)
    ::munmap(const_cast<std::uint8_t*>(data_), size_);
}

// ---- zip --------------------------------------------------------------------

std::vector<ZipEntry> ReadZipDirectory(std::span<const std::uint8_t> f) {
  if (f.size() < 22)
    Fail("not a zip archive: file has " + std::to_string(f.size()) + " bytes");
  // End-of-central-directory record: last 22+comment bytes.
  std::uint64_t eocd = 0;
  bool found = false;
  const std::uint64_t lowest =
      f.size() > 22 + 65535 ? f.size() - 22 - 65535 : 0;
  for (std::uint64_t pos = f.size() - 22 + 1; pos-- > lowest;) {
    if (Rd(f, pos, 4, "end record") == kEocdSig &&
        pos + 22 + Rd(f, pos + 20, 2, "end record") == f.size()) {
      eocd = pos;
      found = true;
      break;
    }
  }
  if (!found)
    Fail(
        "not a zip archive: end of central directory not found (truncated "
        "file?)");

  std::uint64_t entries = Rd(f, eocd + 10, 2, "end record");
  std::uint64_t cd_size = Rd(f, eocd + 12, 4, "end record");
  std::uint64_t cd_off = Rd(f, eocd + 16, 4, "end record");
  const bool sentinel = entries == k16 || cd_size == k32 || cd_off == k32;
  const bool has_loc =
      eocd >= 20 && Rd(f, eocd - 20, 4, "zip64 locator") == kLoc64Sig;
  if (has_loc) {
    const std::uint64_t r = Rd(f, eocd - 20 + 8, 8, "zip64 locator");
    if (Rd(f, r, 4, "zip64 end record") != kEocd64Sig)
      Fail("zip64 locator does not point at a zip64 end record (byte " +
           std::to_string(r) + ")");
    entries = Rd(f, r + 32, 8, "zip64 end record");
    cd_size = Rd(f, r + 40, 8, "zip64 end record");
    cd_off = Rd(f, r + 48, 8, "zip64 end record");
  } else if (sentinel) {
    Fail("zip64 fields in the end record but no zip64 locator");
  }
  if (cd_off > f.size() || cd_size > f.size() - cd_off)
    Fail("central directory (offset " + std::to_string(cd_off) + ", size " +
         std::to_string(cd_size) + ") lies outside the file");

  std::vector<ZipEntry> out;
  std::uint64_t p = cd_off;
  const std::uint64_t cd_end = cd_off + cd_size;
  for (std::uint64_t n = 0; n < entries; ++n) {
    if (p + 46 > cd_end)
      Fail("central directory ends before entry " + std::to_string(n));
    if (Rd(f, p, 4, "central entry") != kCdSig)
      Fail("bad central directory signature at byte " + std::to_string(p));
    ZipEntry e;
    e.flags = static_cast<std::uint16_t>(Rd(f, p + 8, 2, "central entry"));
    e.method = static_cast<std::uint16_t>(Rd(f, p + 10, 2, "central entry"));
    e.compressed_size = Rd(f, p + 20, 4, "central entry");
    e.size = Rd(f, p + 24, 4, "central entry");
    const std::uint64_t nlen = Rd(f, p + 28, 2, "central entry");
    const std::uint64_t xlen = Rd(f, p + 30, 2, "central entry");
    const std::uint64_t clen = Rd(f, p + 32, 2, "central entry");
    e.local_offset = Rd(f, p + 42, 4, "central entry");
    if (p + 46 + nlen + xlen + clen > cd_end)
      Fail("central entry " + std::to_string(n) + " overruns the directory");
    e.name.assign(reinterpret_cast<const char*>(f.data() + p + 46),
                  static_cast<std::size_t>(nlen));
    // zip64 extended information: only the fields whose 32-bit value is the
    // sentinel.
    std::uint64_t x = p + 46 + nlen;
    const std::uint64_t xend = x + xlen;
    while (x + 4 <= xend) {
      const std::uint64_t id = Rd(f, x, 2, "extra field");
      const std::uint64_t sz = Rd(f, x + 2, 2, "extra field");
      if (x + 4 + sz > xend)
        Fail("extra field of entry '" + e.name + "' overruns");
      if (id == 1) {
        std::uint64_t q = x + 4;
        const std::uint64_t qend = q + sz;
        auto take = [&](std::uint64_t& dst) {
          if (q + 8 > qend)
            Fail("zip64 extra field of '" + e.name + "' is too short");
          dst = Rd(f, q, 8, "zip64 extra field");
          q += 8;
        };
        if (e.size == k32)
          take(e.size);
        if (e.compressed_size == k32)
          take(e.compressed_size);
        if (e.local_offset == k32)
          take(e.local_offset);
      }
      x += 4 + sz;
    }
    if (e.size == k32 || e.compressed_size == k32 || e.local_offset == k32)
      Fail("entry '" + e.name +
           "' has zip64 sentinel values and no zip64 extra field");
    out.push_back(std::move(e));
    p += 46 + nlen + xlen + clen;
  }
  return out;
}

std::span<const std::uint8_t> ZipEntryData(std::span<const std::uint8_t> f,
                                           const ZipEntry& e) {
  if ((e.flags & 1U) != 0)
    Fail("entry '" + e.name + "' is encrypted");
  if (e.method != 0)
    Fail("entry '" + e.name + "' is compressed (method " +
         std::to_string(e.method) + "); only stored entries are supported");
  if (e.compressed_size != e.size)
    Fail("entry '" + e.name + "' is stored but its sizes differ (" +
         std::to_string(e.compressed_size) + " vs " + std::to_string(e.size) +
         ")");
  if (Rd(f, e.local_offset, 4, "local header") != kLocalSig)
    Fail("bad local header signature for '" + e.name + "' at byte " +
         std::to_string(e.local_offset));
  const std::uint64_t nlen = Rd(f, e.local_offset + 26, 2, "local header");
  const std::uint64_t xlen = Rd(f, e.local_offset + 28, 2, "local header");
  const std::uint64_t start = e.local_offset + 30 + nlen + xlen;
  if (start > f.size() || e.size > f.size() - start)
    Fail("entry '" + e.name + "' data (offset " + std::to_string(start) + ", " +
         std::to_string(e.size) +
         " bytes) extends past the end of the file (truncated file?)");
  return f.subspan(static_cast<std::size_t>(start),
                   static_cast<std::size_t>(e.size));
}

// ---- pickle -----------------------------------------------------------------

namespace pickle {

const Node* Node::Find(const std::string& key) const {
  if (kind != Kind::kDict)
    return nullptr;
  for (const auto& [k, v] : dict)
    if (k->kind == Kind::kString && k->s == key)
      return v.get();
  return nullptr;
}

const Node* Node::FindInt(std::int64_t key) const {
  if (kind != Kind::kDict)
    return nullptr;
  for (const auto& [k, v] : dict)
    if (k->kind == Kind::kInt && k->i == key)
      return v.get();
  return nullptr;
}

namespace {

constexpr const char* kRebuild = "torch._utils._rebuild_tensor_v2";
constexpr const char* kHalf = "torch.HalfStorage";
constexpr const char* kOrdered = "collections.OrderedDict";

[[noreturn]] void PFail(const std::string& what, std::size_t at) {
  Fail("pickle: " + what + " at byte " + std::to_string(at));
}

NodePtr Make(Node::Kind k) {
  auto n = std::make_shared<Node>();
  n->kind = k;
  return n;
}

class Machine {
public:
  explicit Machine(std::span<const std::uint8_t> d) : d_(d) {}

  NodePtr Run() {
    for (;;) {
      const std::size_t at = pos_;
      const unsigned op = Byte("opcode");
      switch (op) {
        case 0x80: {  // PROTO
          const unsigned v = Byte("PROTO version");
          if (v < 2 || v > 5)
            PFail("unsupported pickle protocol " + std::to_string(v), at);
          break;
        }
        case '}':
          Push(Make(Node::Kind::kDict));
          break;  // EMPTY_DICT
        case ']':
          Push(Make(Node::Kind::kList));
          break;  // EMPTY_LIST
        case ')':
          Push(Make(Node::Kind::kTuple));
          break;  // EMPTY_TUPLE
        case 'q':
          Put(Byte("BINPUT index"), at);
          break;
        case 'r':
          Put(static_cast<std::uint32_t>(Int(4, "LONG_BINPUT index")), at);
          break;
        case 'h':
          Get(Byte("BINGET index"), at);
          break;
        case 'j':
          Get(static_cast<std::uint32_t>(Int(4, "LONG_BINGET index")), at);
          break;
        case '(':
          marks_.push_back(stack_.size());
          break;     // MARK
        case 'X': {  // BINUNICODE
          const std::uint64_t n = Int(4, "BINUNICODE length");
          if (n > d_.size() - pos_)
            PFail("BINUNICODE length " + std::to_string(n) + " overruns data",
                  at);
          auto s = Make(Node::Kind::kString);
          s->s.assign(reinterpret_cast<const char*>(d_.data() + pos_),
                      static_cast<std::size_t>(n));
          pos_ += static_cast<std::size_t>(n);
          Push(std::move(s));
          break;
        }
        case 'c':
          Global(at);
          break;
        case 'J':
          PushInt(static_cast<std::int32_t>(Int(4, "BININT")));
          break;
        case 'K':
          PushInt(Int(1, "BININT1"));
          break;
        case 'M':
          PushInt(Int(2, "BININT2"));
          break;
        case 't': {  // TUPLE
          const std::size_t m = PopMark(at);
          MakeTuple(stack_.size() - m);
          break;
        }
        case 0x85:
          MakeTuple(1, at);
          break;
        case 0x86:
          MakeTuple(2, at);
          break;
        case 0x87:
          MakeTuple(3, at);
          break;
        case 'Q':
          PersId(at);
          break;
        case 'R':
          Reduce(at);
          break;
        case 0x89:
          PushBool(false);
          break;  // NEWFALSE
        case 0x88:
          PushBool(true);
          break;  // NEWTRUE
        case 'a':
          Append(1, at);
          break;
        case 'e':
          Append(stack_.size() - PopMark(at), at, true);
          break;
        case 's':
          SetItems(2, at);
          break;
        case 'u':
          SetItems(stack_.size() - PopMark(at), at, true);
          break;
        case '.': {  // STOP
          if (stack_.size() != 1)
            PFail("STOP with " + std::to_string(stack_.size()) +
                      " items on the stack (expected 1)",
                  at);
          return stack_.back();
        }
        default: {
          std::string c = (op >= 0x20 && op < 0x7f)
                              ? std::string(" '") + static_cast<char>(op) + "'"
                              : "";
          PFail("opcode " + Hex(op) + c + " is not supported", at);
        }
      }
    }
  }

private:
  unsigned Byte(const char* what) {
    if (pos_ >= d_.size())
      PFail(std::string("data ends while reading ") + what, pos_);
    return d_[pos_++];
  }
  std::uint64_t Int(unsigned n, const char* what) {
    if (n > d_.size() - pos_)
      PFail(std::string("data ends while reading ") + what, pos_);
    std::uint64_t v = 0;
    for (unsigned k = 0; k < n; ++k)
      v |= static_cast<std::uint64_t>(d_[pos_ + k]) << (8 * k);
    pos_ += n;
    return v;
  }
  void Push(NodePtr n) {
    if (stack_.size() >= (1U << 22))
      PFail("stack too deep", pos_);
    stack_.push_back(std::move(n));
  }
  void PushInt(std::int64_t v) {
    auto n = Make(Node::Kind::kInt);
    n->i = v;
    Push(std::move(n));
  }
  void PushBool(bool v) {
    auto n = Make(Node::Kind::kBool);
    n->b = v;
    Push(std::move(n));
  }
  std::size_t PopMark(std::size_t at) {
    if (marks_.empty())
      PFail("no MARK on the mark stack", at);
    const std::size_t m = marks_.back();
    marks_.pop_back();
    if (m > stack_.size())
      PFail("MARK is above the stack top", at);
    return m;
  }
  void NeedItems(std::size_t n, std::size_t at) {
    if (stack_.size() < n)
      PFail("stack underflow (need " + std::to_string(n) + " items)", at);
  }
  void Put(std::uint32_t idx, std::size_t at) {
    if (stack_.empty())
      PFail("PUT on an empty stack", at);
    if (memo_.size() >= (1U << 22) && memo_.find(idx) == memo_.end())
      PFail("memo too large", at);
    memo_[idx] = stack_.back();
  }
  void Get(std::uint32_t idx, std::size_t at) {
    const auto it = memo_.find(idx);
    if (it == memo_.end())
      PFail("GET of unset memo index " + std::to_string(idx), at);
    Push(it->second);
  }
  void MakeTuple(std::size_t n, std::size_t at = 0) {
    NeedItems(n, at);
    auto t = Make(Node::Kind::kTuple);
    t->items.assign(stack_.end() - static_cast<std::ptrdiff_t>(n),
                    stack_.end());
    stack_.resize(stack_.size() - n);
    Push(std::move(t));
  }
  std::string Line(const char* what, std::size_t at) {
    std::string s;
    for (;;) {
      if (pos_ >= d_.size())
        PFail(std::string("data ends while reading ") + what, at);
      const char c = static_cast<char>(d_[pos_++]);
      if (c == '\n')
        break;
      s.push_back(c);
      if (s.size() > 256)
        PFail(std::string(what) + " name is too long", at);
    }
    return s;
  }
  void Global(std::size_t at) {
    const std::string mod = Line("GLOBAL module", at);
    const std::string name = Line("GLOBAL name", at);
    const std::string full = mod + "." + name;
    if (full != kRebuild && full != kHalf && full != kOrdered) {
      std::string why = "global '" + full +
                        "' is not allowed (allowed: " + kRebuild + ", " +
                        kHalf + ", " + kOrdered + ")";
      if (mod == "torch" && name.size() > 7 &&
          name.compare(name.size() - 7, 7, "Storage") == 0)
        why = "unsupported storage dtype: global '" + full + "' (only " +
              kHalf + " is accepted; the lens must be stored as fp16)";
      PFail(why, at);
    }
    auto g = Make(Node::Kind::kGlobal);
    g->s = full;
    Push(std::move(g));
  }
  void PersId(std::size_t at) {
    NeedItems(1, at);
    const NodePtr t = stack_.back();
    stack_.pop_back();
    if (t->kind != Node::Kind::kTuple || t->items.size() != 5 ||
        t->items[0]->kind != Node::Kind::kString ||
        t->items[0]->s != "storage" ||
        t->items[1]->kind != Node::Kind::kGlobal ||
        t->items[2]->kind != Node::Kind::kString ||
        t->items[3]->kind != Node::Kind::kString ||
        t->items[4]->kind != Node::Kind::kInt)
      PFail("persistent id is not ('storage', type, key, location, numel)", at);
    if (t->items[1]->s != kHalf)
      PFail("storage type '" + t->items[1]->s + "' is not " + kHalf, at);
    auto n = Make(Node::Kind::kStorage);
    n->storage.type = t->items[1]->s;
    n->storage.key = t->items[2]->s;
    n->storage.location = t->items[3]->s;
    n->storage.numel = t->items[4]->i;
    Push(std::move(n));
  }
  static bool IntTuple(const Node& t, std::vector<std::int64_t>* out) {
    if (t.kind != Node::Kind::kTuple)
      return false;
    for (const auto& e : t.items) {
      if (e->kind != Node::Kind::kInt)
        return false;
      out->push_back(e->i);
    }
    return true;
  }
  void Reduce(std::size_t at) {
    NeedItems(2, at);
    const NodePtr args = stack_.back();
    stack_.pop_back();
    const NodePtr fn = stack_.back();
    stack_.pop_back();
    if (fn->kind != Node::Kind::kGlobal)
      PFail("REDUCE of something that is not an allowed global", at);
    if (args->kind != Node::Kind::kTuple)
      PFail("REDUCE arguments are not a tuple", at);
    if (fn->s == kOrdered) {
      if (!args->items.empty())
        PFail("collections.OrderedDict is only accepted with no arguments", at);
      Push(Make(Node::Kind::kDict));
    } else if (fn->s == kRebuild) {
      const auto& a = args->items;
      if (a.size() != 6 || a[0]->kind != Node::Kind::kStorage ||
          a[1]->kind != Node::Kind::kInt || a[3]->kind != Node::Kind::kTuple ||
          a[4]->kind != Node::Kind::kBool || a[5]->kind != Node::Kind::kDict ||
          !a[5]->dict.empty())
        PFail(
            "torch._utils._rebuild_tensor_v2 arguments are not (storage, "
            "offset, size, stride, "
            "requires_grad, empty OrderedDict)",
            at);
      auto t = Make(Node::Kind::kTensor);
      t->tensor.storage = a[0]->storage;
      t->tensor.offset = a[1]->i;
      if (!IntTuple(*a[2], &t->tensor.shape) ||
          !IntTuple(*a[3], &t->tensor.stride))
        PFail("tensor size or stride is not a tuple of ints", at);
      t->tensor.requires_grad = a[4]->b;
      Push(std::move(t));
    } else {
      PFail("REDUCE of global '" + fn->s + "' is not allowed", at);
    }
  }
  void Append(std::size_t n, std::size_t at, bool marked = false) {
    (void)marked;
    NeedItems(n + 1, at);
    const NodePtr& list = stack_[stack_.size() - n - 1];
    if (list->kind != Node::Kind::kList)
      PFail("APPEND(S) target is not a list", at);
    for (std::size_t k = stack_.size() - n; k < stack_.size(); ++k)
      list->items.push_back(stack_[k]);
    stack_.resize(stack_.size() - n);
  }
  void SetItems(std::size_t n, std::size_t at, bool marked = false) {
    (void)marked;
    if (n % 2 != 0)
      PFail("SETITEM(S) has an odd number of items", at);
    NeedItems(n + 1, at);
    const NodePtr dict = stack_[stack_.size() - n - 1];
    if (dict->kind != Node::Kind::kDict)
      PFail("SETITEM(S) target is not a dict", at);
    for (std::size_t k = stack_.size() - n; k < stack_.size(); k += 2) {
      const NodePtr& key = stack_[k];
      if (key->kind != Node::Kind::kInt && key->kind != Node::Kind::kString)
        PFail("dict key is neither an int nor a string", at);
      bool replaced = false;
      for (auto& kv : dict->dict) {
        if (kv.first->kind == key->kind && kv.first->i == key->i &&
            kv.first->s == key->s) {
          kv.second = stack_[k + 1];
          replaced = true;
          break;
        }
      }
      if (!replaced)
        dict->dict.emplace_back(key, stack_[k + 1]);
    }
    stack_.resize(stack_.size() - n);
  }

  std::span<const std::uint8_t> d_;
  std::size_t pos_{0};
  std::vector<NodePtr> stack_;
  std::vector<std::size_t> marks_;
  std::unordered_map<std::uint32_t, NodePtr> memo_;
};

}  // namespace

NodePtr Load(std::span<const std::uint8_t> data) {
  return Machine(data).Run();
}

}  // namespace pickle

// ---- PtArchive
// ----------------------------------------------------------------

PtArchive PtArchive::Open(const std::string& path) {
  PtArchive a;
  a.map_ = std::make_shared<MappedFile>(MappedFile::Open(path));
  a.bytes_ = a.map_->bytes();
  try {
    a.Parse();
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(std::string(e.what()) + " (file '" + path + "')");
  }
  return a;
}

PtArchive PtArchive::FromBytes(std::span<const std::uint8_t> bytes) {
  PtArchive a;
  a.bytes_ = bytes;
  a.Parse();
  return a;
}

void PtArchive::Parse() {
  entries_ = ReadZipDirectory(bytes_);
  // `<prefix>/data.pkl` with exactly one directory component.
  const ZipEntry* pkl = nullptr;
  for (const ZipEntry& e : entries_) {
    const std::string suffix = "/data.pkl";
    if (e.name.size() > suffix.size() &&
        e.name.compare(e.name.size() - suffix.size(), suffix.size(), suffix) ==
            0 &&
        e.name.find('/') == e.name.size() - suffix.size()) {
      if (pkl)
        Fail("more than one data.pkl entry");
      pkl = &e;
    }
  }
  if (!pkl)
    Fail("no '<name>/data.pkl' entry: not a torch.save archive");
  prefix_ =
      pkl->name.substr(0, pkl->name.size() - std::string("data.pkl").size());
  for (std::size_t i = 0; i < entries_.size(); ++i)
    for (std::size_t j = i + 1; j < entries_.size(); ++j)
      if (entries_[i].name == entries_[j].name)
        Fail("duplicate entry '" + entries_[i].name + "'");
  if (pkl->size > kMaxPickle)
    Fail("data.pkl is larger than 64 MiB");
  root_ = pickle::Load(ZipEntryData(bytes_, *pkl));
  for (const ZipEntry& e : entries_) {
    if (e.name == prefix_ + "byteorder") {
      const auto d = ZipEntryData(bytes_, e);
      std::string s(reinterpret_cast<const char*>(d.data()), d.size());
      while (!s.empty() && (s.back() == '\n' || s.back() == '\0'))
        s.pop_back();
      byteorder_ = s;
    }
  }
}

const ZipEntry& PtArchive::Find(const std::string& relative) const {
  const std::string full = prefix_ + relative;
  for (const ZipEntry& e : entries_)
    if (e.name == full)
      return e;
  Fail("archive has no entry '" + full + "'");
}

std::span<const std::uint8_t> PtArchive::Entry(
    const std::string& relative) const {
  return ZipEntryData(bytes_, Find(relative));
}

std::uint64_t PtArchive::EntryOffset(const std::string& relative) const {
  const auto data = ZipEntryData(bytes_, Find(relative));
  return static_cast<std::uint64_t>(data.data() - bytes_.data());
}

std::uint64_t PtArchive::EntrySize(const std::string& relative) const {
  return Find(relative).size;
}

}  // namespace muse_glimmer::lens
