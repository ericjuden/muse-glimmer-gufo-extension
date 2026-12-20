// SPDX-License-Identifier: MIT
// Own work (MIT). See tool_dialect.hpp. The grammar follows Gufo's DeepSeek
// V4.1 Flash dialect (src/models/deepseek41flash/text_contract.cpp), whose
// tagged block has the same shape.
#include "tool_dialect.hpp"

#include <gufo/ext/json.hpp>
#include <map>
#include <mutex>
#include <optional>
#include <string>

#include "atem.hpp"

namespace muse_glimmer {
namespace {
namespace c = gufo::sampling;
using Json = gufo::json::Value;

// tool name -> parameter -> whether its schema admits a string.
struct Schemas {
  std::mutex mutex;
  std::map<std::string, std::map<std::string, bool, std::less<>>, std::less<>>
      tools;
};
Schemas& KnownSchemas() {
  static Schemas schemas;
  return schemas;
}

// Whether `schema` admits a string; nullopt when this cannot tell (a
// reference, an empty schema or a union of unknowns).
std::optional<bool> AdmitsString(const Json& schema, int depth = 0) {
  if (depth > 16 || !schema.is_object())
    return std::nullopt;
  if (schema.contains("$ref"))
    return std::nullopt;
  if (const auto* constant = schema.find("const"))
    return constant->is_string();
  if (const auto* values = schema.find("enum"); values && values->is_array()) {
    for (const auto& value : values->items())
      if (value.is_string())
        return true;
    return false;
  }
  if (const auto* type = schema.find("type")) {
    if (type->is_string())
      return type->str() == "string";
    if (type->is_array()) {
      for (const auto& item : type->items())
        if (item.is_string() && item.str() == "string")
          return true;
      return false;
    }
  }
  for (const char* key : {"anyOf", "oneOf"}) {
    const auto* branches = schema.find(key);
    if (!branches || !branches->is_array())
      continue;
    bool unknown = false;
    for (const auto& branch : branches->items()) {
      const auto admits = AdmitsString(branch, depth + 1);
      if (admits && *admits)
        return true;
      unknown = unknown || !admits;
    }
    if (!unknown)
      return false;
  }
  return std::nullopt;
}

std::optional<bool> Oracle(std::string_view tool, std::string_view key) {
  auto& schemas = KnownSchemas();
  const std::lock_guard lock(schemas.mutex);
  const auto found = schemas.tools.find(tool);
  if (found == schemas.tools.end())
    return std::nullopt;
  const auto parameter = found->second.find(key);
  if (parameter == found->second.end())
    return std::nullopt;
  return parameter->second;
}

void ScanAtemCalls(std::string_view text,
                   std::span<const std::string_view> /*markers*/,
                   std::vector<gufo::ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial) {
  std::vector<atem::Call> scanned;
  atem::Scan(text, &scanned, spans, partial, &Oracle);
  for (auto& call : scanned) {
    gufo::ext::ScannedToolCall out;
    out.name = std::move(call.name);
    for (auto& argument : call.arguments)
      out.arguments.push_back({std::move(argument.name),
                               std::move(argument.value), argument.is_string});
    if (call.unfinished)
      out.unfinished = gufo::ext::ScannedToolArgument{
          std::move(call.unfinished->name), std::move(call.unfinished->value),
          call.unfinished->is_string};
    out.valid = call.valid;
    out.complete = call.complete;
    calls->push_back(std::move(out));
  }
}

}  // namespace

const c::JsonConstraint::ToolSyntax& AtemToolSyntax() {
  static const c::JsonConstraint::ToolSyntax syntax = [] {
    c::JsonConstraint::ToolSyntax s;
    s.open = std::string(atem::kBlockOpen);
    s.name_prefix = "\n" + std::string(atem::kInvokeOpen);
    s.name_suffix = std::string(atem::kNameClose) + "\n";
    s.close = std::string(atem::kInvokeClose);
    s.call_separator = "\n";
    s.block_close = "\n" + std::string(atem::kBlockClose);
    s.name_delimiters = "\"";
    c::JsonConstraint::TaggedArguments tagged;
    tagged.parameter_open = std::string(atem::kParameterOpen);
    // Equal openers: the tag carries no type, so the schema decides.
    tagged.raw_value_open = std::string(atem::kValueOpen);
    tagged.typed_value_open = std::string(atem::kValueOpen);
    tagged.value_close = std::string(atem::kValueClose);
    tagged.parameter_separator = "\n";
    s.tagged = std::move(tagged);
    // The model writes its recipient header, then this block, after its
    // reasoning: the call marker ends the reasoning phase.
    s.reasoning_header = true;
    return s;
  }();
  return syntax;
}

gufo::ext::ToolDialect AtemToolDialect() {
  gufo::ext::ToolDialect dialect;
  dialect.markers = {atem::kBlockOpen};
  dialect.reasoning_markers = {atem::kCallOpen};
  dialect.closers = {};
  dialect.scan_tool_calls = &ScanAtemCalls;
  dialect.id = std::string(kToolDialectId);
  dialect.syntax = AtemToolSyntax();
  return dialect;
}

void RegisterAtemToolDialect() {
  static std::once_flag once;
  std::call_once(once,
                 [] { gufo::ext::RegisterToolDialect(AtemToolDialect()); });
}

void RememberToolSchemas(const std::vector<gufo::ext::ChatTool>& tools) {
  if (tools.empty())
    return;
  std::map<std::string, std::map<std::string, bool, std::less<>>, std::less<>>
      parsed;
  for (const auto& tool : tools) {
    std::map<std::string, bool, std::less<>> parameters;
    try {
      const auto schema = gufo::json::parse(tool.parameters_json);
      if (const auto* properties = schema.find("properties");
          properties && properties->is_object())
        for (const auto& [key, property] : properties->members())
          if (const auto admits = AdmitsString(property))
            parameters.emplace(key, *admits);
    } catch (const std::exception&) {
      // Unreadable schema: every value is guessed from its text.
    }
    parsed[tool.name] = std::move(parameters);
  }
  auto& schemas = KnownSchemas();
  const std::lock_guard lock(schemas.mutex);
  for (auto& [name, parameters] : parsed)
    schemas.tools[name] = std::move(parameters);
}

}  // namespace muse_glimmer
