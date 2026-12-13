// SPDX-License-Identifier: MIT
#include "muse_glimmer/lens/lens_contract.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <limits>

namespace muse_glimmer::lens {
namespace {

using gufo::json::Value;

[[noreturn]] void Refuse(const char* code, const std::string& reason) {
  throw ContractError(code, reason);
}

void OnlyMembers(const Value& object, std::initializer_list<const char*> keys,
                 const std::string& where) {
  for (const auto& [key, value] : object.members()) {
    (void)value;
    const bool known = std::any_of(keys.begin(), keys.end(),
                                   [&](const char* k) { return key == k; });
    if (!known)
      Refuse("unknown_member", "unknown member '" + key + "' in " + where);
  }
}

// A non-negative whole number no larger than `max`.
std::optional<std::uint64_t> Integer(const Value& v, std::uint64_t max) {
  if (!v.is_number())
    return std::nullopt;
  const double d = v.as_double();
  if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d ||
      d > static_cast<double>(max))
    return std::nullopt;
  return static_cast<std::uint64_t>(d);
}

std::string Content(const Value& content, std::size_t index) {
  const std::string where = "messages[" + std::to_string(index) + "]";
  if (content.is_string())
    return content.str();
  if (!content.is_array())
    Refuse("bad_messages",
           where + ".content must be a string or a list of text parts");
  std::string joined;
  for (const Value& part : content.items()) {
    if (!part.is_object())
      Refuse("bad_messages", where + ".content parts must be objects");
    const std::string type = part.member_str("type");
    if (type != "text")
      Refuse(
          "bad_messages",
          where + ": this provider reads text only (part type '" + type + "')");
    OnlyMembers(part, {"type", "text"}, where + ".content");
    const Value* text = part.find("text");
    if (!text || !text->is_string())
      Refuse("bad_messages", where + ": a text part needs a string 'text'");
    joined += text->str();
  }
  return joined;
}

std::vector<std::uint32_t> IndexList(const Value& list, const char* code,
                                     const char* name, std::uint64_t max,
                                     std::size_t limit) {
  if (!list.is_array())
    Refuse(code, std::string("'") + name + "' must be a list of integers");
  if (list.size() > limit)
    Refuse(code, std::string("'") + name + "' has " +
                     std::to_string(list.size()) + " entries; the limit is " +
                     std::to_string(limit));
  std::vector<std::uint32_t> out;
  for (const Value& v : list.items()) {
    const auto i = Integer(v, max);
    if (!i)
      Refuse(code, std::string("'") + name +
                       "' holds a value that is not an integer from 0 to " +
                       std::to_string(max));
    out.push_back(static_cast<std::uint32_t>(*i));
  }
  std::sort(out.begin(), out.end());
  if (std::adjacent_find(out.begin(), out.end()) != out.end())
    Refuse(code, std::string("'") + name + "' lists a value twice");
  if (out.empty())
    Refuse(code, std::string("'") + name + "' is empty");
  return out;
}

}  // namespace

Request ParseRequest(const Value& body) {
  if (!body.is_object())
    Refuse("bad_request", "the request must be a JSON object");
  OnlyMembers(body,
              {"model", "op", "text", "messages", "tokens",
               "add_generation_prompt", "layers", "positions", "top_k"},
              "the request");
  Request r;
  if (const Value* op = body.find("op")) {
    if (!op->is_string() || (op->str() != "lens" && op->str() != "info"))
      Refuse("bad_op", "op must be \"lens\" or \"info\"");
    r.op = op->str() == "info" ? Op::kInfo : Op::kLens;
  }
  if (r.op == Op::kInfo) {
    if (body.size() > (body.find("model") ? 2U : 1U))
      Refuse("bad_request", "op \"info\" takes no other member");
    return r;
  }

  const Value* text = body.find("text");
  const Value* messages = body.find("messages");
  const Value* tokens = body.find("tokens");
  const int given = (text ? 1 : 0) + (messages ? 1 : 0) + (tokens ? 1 : 0);
  if (given != 1)
    Refuse("bad_input", "give exactly one of 'text', 'messages' and 'tokens'");
  if (text) {
    if (!text->is_string())
      Refuse("bad_input", "'text' must be a string");
    r.text = text->str();
  } else if (messages) {
    if (!messages->is_array() || messages->empty())
      Refuse("bad_messages", "'messages' must be a non-empty list");
    if (messages->size() > kMaxMessages)
      Refuse("bad_messages",
             "at most " + std::to_string(kMaxMessages) + " messages");
    std::size_t index = 0;
    for (const Value& m : messages->items()) {
      const std::string where = "messages[" + std::to_string(index) + "]";
      if (!m.is_object())
        Refuse("bad_messages", where + " must be an object");
      OnlyMembers(m, {"role", "content"}, where);
      ChatText parsed;
      parsed.role = m.member_str("role");
      if (parsed.role != "system" && parsed.role != "user" &&
          parsed.role != "assistant")
        Refuse("bad_messages",
               where + ".role must be system, user or assistant");
      const Value* content = m.find("content");
      if (!content)
        Refuse("bad_messages", where + " has no content");
      parsed.content = Content(*content, index);
      r.messages.push_back(std::move(parsed));
      ++index;
    }
  } else {
    if (!tokens->is_array() || tokens->empty())
      Refuse("bad_tokens", "'tokens' must be a non-empty list of token ids");
    if (tokens->size() > kMaxPromptTokens)
      Refuse("too_long", "'tokens' has " + std::to_string(tokens->size()) +
                             " ids; the limit is " +
                             std::to_string(kMaxPromptTokens));
    std::vector<std::int32_t> ids;
    for (const Value& v : tokens->items()) {
      const auto i = Integer(v, std::numeric_limits<std::int32_t>::max());
      if (!i)
        Refuse("bad_tokens", "'tokens' holds a value that is not a token id");
      ids.push_back(static_cast<std::int32_t>(*i));
    }
    r.tokens = std::move(ids);
  }

  if (const Value* g = body.find("add_generation_prompt")) {
    if (!messages)
      Refuse("bad_input", "add_generation_prompt applies to messages only");
    if (!g->is_bool())
      Refuse("bad_input", "add_generation_prompt must be true or false");
    r.add_generation_prompt = g->as_bool();
  }

  if (const Value* layers = body.find("layers")) {
    if (layers->is_string()) {
      if (layers->str() != "all")
        Refuse("bad_layers", "'layers' must be \"all\" or a list of layers");
      r.all_layers = true;
    } else {
      r.layers = IndexList(*layers, "bad_layers", "layers", 4095, kMaxRows);
      r.all_layers = false;
    }
  }
  if (const Value* positions = body.find("positions")) {
    if (positions->is_string()) {
      if (positions->str() == "last")
        r.positions = PositionMode::kLast;
      else if (positions->str() == "all")
        r.positions = PositionMode::kAll;
      else
        Refuse("bad_positions",
               "'positions' must be \"last\", \"all\" or a list of positions");
    } else {
      r.position_list =
          IndexList(*positions, "bad_positions", "positions",
                    std::numeric_limits<std::int32_t>::max(), kMaxRows);
      r.positions = PositionMode::kList;
    }
  }
  if (const Value* k = body.find("top_k")) {
    const auto v = Integer(*k, std::numeric_limits<std::int32_t>::max());
    if (!v || *v < 1 || *v > kMaxTopK)
      Refuse("bad_top_k",
             "top_k must be an integer from 1 to " + std::to_string(kMaxTopK));
    r.top_k = static_cast<std::size_t>(*v);
  }
  return r;
}

Resolved Resolve(const Request& request, const LensShape& shape,
                 std::size_t n_tokens) {
  if (n_tokens == 0)
    Refuse("bad_input", "the prompt has no tokens");
  if (n_tokens > kMaxPromptTokens)
    Refuse("too_long", "the prompt has " + std::to_string(n_tokens) +
                           " tokens; the limit is " +
                           std::to_string(kMaxPromptTokens));
  if (request.tokens)
    for (const std::int32_t id : *request.tokens)
      if (static_cast<std::size_t>(id) >= shape.vocab)
        Refuse("bad_tokens", "token id " + std::to_string(id) +
                                 " is outside the vocabulary (" +
                                 std::to_string(shape.vocab) + " ids)");
  Resolved out;
  if (request.all_layers) {
    out.layers = shape.source_layers;
  } else {
    for (const std::uint32_t l : request.layers) {
      const bool source = std::binary_search(shape.source_layers.begin(),
                                             shape.source_layers.end(), l);
      if (!source && l != shape.anchor_layer)
        Refuse("bad_layers",
               "layer " + std::to_string(l) + " is not a source layer (" +
                   std::to_string(shape.source_layers.front()) + " to " +
                   std::to_string(shape.source_layers.back()) +
                   ") or the anchor layer " +
                   std::to_string(shape.anchor_layer));
    }
    out.layers = request.layers;
  }
  switch (request.positions) {
    case PositionMode::kLast:
      out.positions = {static_cast<std::uint32_t>(n_tokens - 1)};
      break;
    case PositionMode::kAll:
      for (std::size_t i = 0; i < n_tokens; ++i)
        out.positions.push_back(static_cast<std::uint32_t>(i));
      break;
    case PositionMode::kList:
      for (const std::uint32_t p : request.position_list) {
        if (p >= n_tokens)
          Refuse("bad_positions",
                 "position " + std::to_string(p) + " is outside the prompt (" +
                     std::to_string(n_tokens) + " tokens, positions 0 to " +
                     std::to_string(n_tokens - 1) + ")");
      }
      out.positions = request.position_list;
      break;
  }
  const std::size_t rows = out.layers.size() * out.positions.size();
  if (rows > kMaxRows)
    Refuse("too_many_rows", std::to_string(out.layers.size()) + " layers x " +
                                std::to_string(out.positions.size()) +
                                " positions = " + std::to_string(rows) +
                                " rows; the limit is " +
                                std::to_string(kMaxRows) +
                                " (ask for fewer layers or positions)");
  return out;
}

// ---- Responses -------------------------------------------------------------

Value FloatValue(float value) {
  if (!std::isfinite(value))
    return Value();
  char buffer[32];
  const auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (ec != std::errc{})
    return Value(static_cast<double>(value));
  double shortest = 0.0;
  std::from_chars(buffer, end, shortest);
  return Value(shortest);
}

std::string ValidUtf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  const auto cont = [&](std::size_t i) {
    return i < s.size() && (static_cast<unsigned char>(s[i]) & 0xC0U) == 0x80U;
  };
  for (std::size_t i = 0; i < s.size();) {
    const auto c = static_cast<unsigned char>(s[i]);
    std::size_t n = 0;
    std::uint32_t cp = 0;
    if (c < 0x80U) {
      out.push_back(static_cast<char>(c));
      ++i;
      continue;
    }
    if (c >= 0xC2U && c <= 0xDFU) {
      n = 2;
      cp = c & 0x1FU;
    } else if (c >= 0xE0U && c <= 0xEFU) {
      n = 3;
      cp = c & 0x0FU;
    } else if (c >= 0xF0U && c <= 0xF4U) {
      n = 4;
      cp = c & 0x07U;
    }
    bool ok = n != 0;
    for (std::size_t k = 1; ok && k < n; ++k) {
      if (!cont(i + k))
        ok = false;
      else
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3FU);
    }
    if (ok && ((n == 3 && (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU))) ||
               (n == 4 && (cp < 0x10000U || cp > 0x10FFFFU))))
      ok = false;
    if (ok) {
      out.append(s.substr(i, n));
      i += n;
    } else {
      out += "\xEF\xBF\xBD";
      ++i;
    }
  }
  return out;
}

namespace {

Value Ids(const std::vector<std::uint32_t>& v) {
  Value a = Value::array();
  for (const auto x : v)
    a.push_back(static_cast<std::size_t>(x));
  return a;
}

Value Top(const std::vector<TopItem>& top) {
  Value a = Value::array();
  for (const TopItem& t : top) {
    Value item = Value::object();
    item["id"] = static_cast<long long>(t.id);
    item["token"] = ValidUtf8(t.token);
    item["prob"] = FloatValue(t.prob);
    a.push_back(std::move(item));
  }
  return a;
}

}  // namespace

Value BuildResponse(const Result& r) {
  Value out = Value::object();
  out["contract"] = std::string(kContractVersion);
  out["op"] = "lens";
  Value tokens = Value::array();
  for (std::size_t i = 0; i < r.tokens.size(); ++i) {
    Value t = Value::object();
    t["index"] = i;
    t["id"] = static_cast<long long>(r.tokens[i].id);
    t["token"] = ValidUtf8(r.tokens[i].token);
    tokens.push_back(std::move(t));
  }
  out["tokens"] = std::move(tokens);
  out["anchor_layer"] = static_cast<std::size_t>(r.anchor_layer);
  out["layers"] = Ids(r.layers);
  out["positions"] = Ids(r.positions);
  out["top_k"] = r.top_k;
  Value readout = Value::array();
  for (const ReadoutRow& row : r.readout) {
    Value item = Value::object();
    item["layer"] = static_cast<std::size_t>(row.layer);
    item["position"] = static_cast<std::size_t>(row.position);
    item["top"] = Top(row.top);
    readout.push_back(std::move(item));
  }
  out["readout"] = std::move(readout);
  Value model_top = Value::array();
  for (const ModelTopRow& row : r.model_top) {
    Value item = Value::object();
    item["position"] = static_cast<std::size_t>(row.position);
    item["top"] = Top(row.top);
    model_top.push_back(std::move(item));
  }
  out["model_top"] = std::move(model_top);
  Value lens = Value::object();
  lens["n_prompts"] = r.n_prompts;
  lens["d_model"] = r.d_model;
  out["lens"] = std::move(lens);
  return out;
}

Value BuildInfo(const Info& i) {
  Value out = Value::object();
  out["contract"] = std::string(kContractVersion);
  out["op"] = "info";
  out["model"] = i.model_id;
  out["anchor_layer"] = static_cast<std::size_t>(i.anchor_layer);
  out["source_layers"] = Ids(i.source_layers);
  Value lens = Value::object();
  lens["n_prompts"] = i.n_prompts;
  lens["d_model"] = i.d_model;
  out["lens"] = std::move(lens);
  Value limits = Value::object();
  limits["top_k_max"] = kMaxTopK;
  limits["rows_max"] = kMaxRows;
  limits["prompt_tokens_max"] = std::min(kMaxPromptTokens, i.context);
  limits["context"] = i.context;
  out["limits"] = std::move(limits);
  return out;
}

}  // namespace muse_glimmer::lens
