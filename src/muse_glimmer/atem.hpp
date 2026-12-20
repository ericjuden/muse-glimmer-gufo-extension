// SPDX-License-Identifier: MIT
// Muse Glimmer 1.5 native tool calls ("atem" blocks). Own work (MIT).
//
// The 1.5 chat template (tokenizer.chat_template of the GGUF) renders an
// assistant tool call as its own message:
//
//   <|start|>assistant to=NAME<|message|><atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="KEY">VALUE</atem:parameter>
//   ...
//   </atem:invoke>
//   </atem:function_calls><|eot|>
//
// Several calls are several messages, each with its own header. String and
// scalar values are written as is; lists and objects as JSON. Attribute values
// (NAME, KEY) are escaped with &amp; &quot; &#39; &lt; &gt;.
//
// This header has no Gufo dependency so the scanner is testable on its own.
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace muse_glimmer::atem {

inline constexpr std::string_view kBlockOpen = "<atem:function_calls>";
inline constexpr std::string_view kInvokeOpen = "<atem:invoke name=\"";
// The call marker: the block opener and the invoke opener as the template
// writes them. It opens a call for the host's grammar and parser alike and
// never appears in ordinary prose, unlike the `to=` recipient header.
inline constexpr std::string_view kCallOpen =
    "<atem:function_calls>\n<atem:invoke name=\"";
inline constexpr std::string_view kNameClose = "\">";
inline constexpr std::string_view kParameterOpen = "<atem:parameter name=\"";
inline constexpr std::string_view kValueOpen = "\">";
inline constexpr std::string_view kValueClose = "</atem:parameter>";
inline constexpr std::string_view kInvokeClose = "</atem:invoke>";
inline constexpr std::string_view kBlockClose = "</atem:function_calls>";

struct Argument {
  std::string name;
  std::string value;  // string: the text as written; otherwise JSON text
  bool is_string = true;
};

struct Call {
  std::string name;
  std::vector<Argument> arguments;
  std::optional<Argument> unfinished;  // a value still open (partial scans)
  bool valid = false;
  bool complete = false;
};

// Whether the declared schema of `tool`'s parameter `key` admits a string:
// true reads the value as text, false as JSON; nullopt (unknown tool or
// parameter) guesses from the value (JSON other than a string is typed).
using StringOracle =
    std::function<std::optional<bool>(std::string_view tool,
                                      std::string_view key)>;

// Scans `text`, which starts at the first call marker (leading whitespace is
// skipped). Appends each call in order and, to `spans`, the [begin, end)
// range of each complete block. Scanning stops at the first text that does
// not continue a call block; that text is ordinary content. With `partial`,
// the text may end inside a call: the one unfinished call is appended with
// `complete` false, its closed arguments and, in `unfinished`, an open value
// (only when it reads as a string). A call whose name is not yet complete is
// not appended.
void Scan(std::string_view text, std::vector<Call>* calls,
          std::vector<std::pair<std::size_t, std::size_t>>* spans,
          bool partial, const StringOracle& is_string = {});

// Reverses the template's attribute escaping.
std::string UnescapeAttribute(std::string_view value);

// True when `text` is one complete JSON value (surrounding whitespace
// allowed). Used to guess a value's type when its schema is unknown.
bool IsJsonValue(std::string_view text);

}  // namespace muse_glimmer::atem
