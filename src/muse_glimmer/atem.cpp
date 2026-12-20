// SPDX-License-Identifier: MIT
// Own work (MIT). See atem.hpp.
#include "atem.hpp"

#include <algorithm>
#include <cctype>

namespace muse_glimmer::atem {
namespace {

enum class R { kOk, kIncomplete, kBad };

bool Space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::size_t SkipSpace(std::string_view t, std::size_t p) {
  while (p < t.size() && Space(t[p]))
    ++p;
  return p;
}

// Matches `literal` at *p: kIncomplete when the text ends inside it.
R Expect(std::string_view t, std::size_t* p, std::string_view literal) {
  const std::size_t available = t.size() - std::min(*p, t.size());
  if (available >= literal.size()) {
    if (t.compare(*p, literal.size(), literal) != 0)
      return R::kBad;
    *p += literal.size();
    return R::kOk;
  }
  return t.compare(*p, available, literal.substr(0, available)) == 0
             ? R::kIncomplete
             : R::kBad;
}

// Reads an attribute value up to its closing quote; *p ends at the quote.
R Attribute(std::string_view t, std::size_t* p, std::string* out) {
  const auto end = t.find('"', *p);
  if (end == std::string_view::npos) {
    // A raw newline or '<' cannot be part of an escaped attribute.
    if (t.find_first_of("\n<", *p) != std::string_view::npos)
      return R::kBad;
    return R::kIncomplete;
  }
  const auto raw = t.substr(*p, end - *p);
  if (raw.find_first_of("\n<") != std::string_view::npos)
    return R::kBad;
  *out = UnescapeAttribute(raw);
  *p = end;
  return R::kOk;
}

std::string_view Trim(std::string_view v) {
  std::size_t b = 0, e = v.size();
  while (b < e && Space(v[b]))
    ++b;
  while (e > b && Space(v[e - 1]))
    --e;
  return v.substr(b, e - b);
}

// Length of the longest suffix of `text` that is a proper prefix of `marker`.
std::size_t HeldSuffix(std::string_view text, std::string_view marker) {
  for (std::size_t n = std::min(text.size(), marker.size() - 1); n > 0; --n)
    if (text.substr(text.size() - n) == marker.substr(0, n))
      return n;
  return 0;
}

// ---- a small JSON validator (values only, no allocation) ----
bool SkipJson(std::string_view t, std::size_t* p, int depth);

bool SkipJsonString(std::string_view t, std::size_t* p) {
  std::size_t i = *p + 1;
  while (i < t.size()) {
    const auto c = static_cast<unsigned char>(t[i]);
    if (c == '"') {
      *p = i + 1;
      return true;
    }
    if (c < 0x20)
      return false;
    if (c == '\\') {
      if (i + 1 >= t.size())
        return false;
      const char e = t[i + 1];
      if (e == 'u') {
        if (i + 6 > t.size())
          return false;
        for (std::size_t k = i + 2; k < i + 6; ++k)
          if (!std::isxdigit(static_cast<unsigned char>(t[k])))
            return false;
        i += 6;
      } else if (std::string_view("\"\\/bfnrt").find(e) !=
                 std::string_view::npos) {
        i += 2;
      } else {
        return false;
      }
    } else {
      ++i;
    }
  }
  return false;
}

bool SkipJsonNumber(std::string_view t, std::size_t* p) {
  std::size_t i = *p;
  const auto digit = [&](std::size_t k) {
    return k < t.size() && t[k] >= '0' && t[k] <= '9';
  };
  if (i < t.size() && t[i] == '-')
    ++i;
  if (!digit(i))
    return false;
  if (t[i] == '0')
    ++i;
  else
    while (digit(i))
      ++i;
  if (i < t.size() && t[i] == '.') {
    ++i;
    if (!digit(i))
      return false;
    while (digit(i))
      ++i;
  }
  if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
    ++i;
    if (i < t.size() && (t[i] == '+' || t[i] == '-'))
      ++i;
    if (!digit(i))
      return false;
    while (digit(i))
      ++i;
  }
  *p = i;
  return true;
}

bool SkipJson(std::string_view t, std::size_t* p, int depth) {
  if (depth > 64)
    return false;
  *p = SkipSpace(t, *p);
  if (*p >= t.size())
    return false;
  const char c = t[*p];
  if (c == '"')
    return SkipJsonString(t, p);
  if (c == '{' || c == '[') {
    const char close = c == '{' ? '}' : ']';
    *p = SkipSpace(t, *p + 1);
    if (*p < t.size() && t[*p] == close) {
      ++*p;
      return true;
    }
    for (;;) {
      if (c == '{') {
        *p = SkipSpace(t, *p);
        if (*p >= t.size() || t[*p] != '"' || !SkipJsonString(t, p))
          return false;
        *p = SkipSpace(t, *p);
        if (*p >= t.size() || t[*p] != ':')
          return false;
        ++*p;
      }
      if (!SkipJson(t, p, depth + 1))
        return false;
      *p = SkipSpace(t, *p);
      if (*p >= t.size())
        return false;
      if (t[*p] == ',') {
        ++*p;
        continue;
      }
      if (t[*p] != close)
        return false;
      ++*p;
      return true;
    }
  }
  for (const std::string_view word : {"true", "false", "null"})
    if (t.substr(*p, word.size()) == word) {
      *p += word.size();
      return true;
    }
  return SkipJsonNumber(t, p);
}

// The template writes strings as is and other values as JSON.
bool ReadsAsString(const StringOracle& oracle, std::string_view tool,
                   std::string_view key, std::string_view value) {
  if (oracle)
    if (const auto known = oracle(tool, key))
      return *known;
  const auto trimmed = Trim(value);
  return trimmed.empty() || trimmed.front() == '"' || !IsJsonValue(trimmed);
}

Argument MakeArgument(const StringOracle& oracle, std::string_view tool,
                      std::string key, std::string_view value) {
  Argument argument{std::move(key), {}, true};
  argument.is_string = ReadsAsString(oracle, tool, argument.name, value);
  argument.value =
      std::string(argument.is_string ? value : Trim(value));
  return argument;
}

}  // namespace

std::string UnescapeAttribute(std::string_view value) {
  static constexpr std::pair<std::string_view, char> kEntities[] = {
      {"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''},
      {"&lt;", '<'},  {"&gt;", '>'}};
  std::string out;
  out.reserve(value.size());
  for (std::size_t i = 0; i < value.size();) {
    bool replaced = false;
    if (value[i] == '&')
      for (const auto& [entity, c] : kEntities)
        if (value.substr(i, entity.size()) == entity) {
          out.push_back(c);
          i += entity.size();
          replaced = true;
          break;
        }
    if (!replaced)
      out.push_back(value[i++]);
  }
  return out;
}

bool IsJsonValue(std::string_view text) {
  std::size_t p = 0;
  if (!SkipJson(text, &p, 0))
    return false;
  return SkipSpace(text, p) == text.size();
}

void Scan(std::string_view text, std::vector<Call>* calls,
          std::vector<std::pair<std::size_t, std::size_t>>* spans,
          bool partial, const StringOracle& oracle) {
  std::size_t p = 0;
  for (;;) {
    p = SkipSpace(text, p);
    const std::size_t block = p;
    if (Expect(text, &p, kBlockOpen) != R::kOk)
      return;  // content, or a block opener that is still incomplete
    // Calls of this block. The last one may be the call being read.
    std::vector<Call> pending;
    // The text ended inside the block: with `partial`, stream the first call
    // that is not closed yet (or the closed ones, still unconfirmed).
    const auto ended = [&](std::optional<Call> open) {
      if (!partial)
        return;
      if (open)
        pending.push_back(std::move(*open));
      if (pending.empty() || pending.front().name.empty())
        return;
      auto& first = pending.front();
      first.valid = true;
      first.complete = false;
      calls->push_back(std::move(first));
    };
    for (;;) {
      p = SkipSpace(text, p);
      auto r = Expect(text, &p, kInvokeOpen);
      if (r != R::kOk) {
        if (r == R::kIncomplete)
          ended(std::nullopt);
        return;
      }
      Call call;
      r = Attribute(text, &p, &call.name);
      if (r == R::kOk)
        r = Expect(text, &p, kNameClose);
      if (r != R::kOk) {
        if (r == R::kIncomplete)
          ended(std::nullopt);  // the name is not known yet
        return;
      }
      // Parameters until </atem:invoke>.
      for (;;) {
        p = SkipSpace(text, p);
        std::size_t q = p;
        const auto parameter = Expect(text, &q, kParameterOpen);
        std::size_t c = p;
        const auto close = Expect(text, &c, kInvokeClose);
        if (close == R::kOk) {
          p = c;
          break;
        }
        if (parameter == R::kIncomplete || close == R::kIncomplete) {
          ended(std::move(call));
          return;
        }
        if (parameter == R::kBad) {
          // Text inside an invoke that is neither a parameter nor its close.
          call.valid = false;
          call.complete = true;
          calls->push_back(std::move(call));
          return;
        }
        p = q;
        std::string key;
        r = Attribute(text, &p, &key);
        if (r == R::kOk)
          r = Expect(text, &p, kValueOpen);
        if (r != R::kOk) {
          if (r == R::kIncomplete)
            ended(std::move(call));
          return;
        }
        const auto end = text.find(kValueClose, p);
        if (end == std::string_view::npos) {
          auto value = text.substr(p);
          value.remove_suffix(HeldSuffix(value, kValueClose));
          auto argument =
              MakeArgument(oracle, call.name, std::move(key), value);
          // Only a string can stream before it is complete.
          if (argument.is_string)
            call.unfinished = std::move(argument);
          ended(std::move(call));
          return;
        }
        call.arguments.push_back(MakeArgument(
            oracle, call.name, std::move(key), text.substr(p, end - p)));
        p = end + kValueClose.size();
      }
      call.valid = true;
      call.complete = true;
      pending.push_back(std::move(call));
      // Another invoke in the same block, or the block's close.
      p = SkipSpace(text, p);
      std::size_t q = p;
      const auto more = Expect(text, &q, kInvokeOpen);
      if (more == R::kOk)
        continue;
      q = p;
      const auto done = Expect(text, &q, kBlockClose);
      if (done == R::kOk) {
        p = q;
        for (auto& complete : pending)
          calls->push_back(std::move(complete));
        spans->emplace_back(block, p);
        break;
      }
      if (more == R::kIncomplete || done == R::kIncomplete)
        ended(std::nullopt);
      return;  // malformed: the block stays content
    }
  }
}

}  // namespace muse_glimmer::atem
