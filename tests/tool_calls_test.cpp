// Own work (MIT). Muse Glimmer 1.5 native tool calls without weights: the
// <atem:function_calls> scanner (src/muse_glimmer/atem.hpp) and the
// recipient-header filter that feeds the host's parsers (recipient.hpp).
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "muse_glimmer/atem.hpp"
#include "muse_glimmer/recipient.hpp"

namespace {
using muse_glimmer::RecipientPrefix;
namespace atem = muse_glimmer::atem;
using Spans = std::vector<std::pair<std::size_t, std::size_t>>;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

// One call as the 1.5 template renders it (render_atem).
const std::string kBlock =
    "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
    "<atem:parameter name=\"city\">Paris &amp; Lyon</atem:parameter>\n"
    "<atem:parameter name=\"days\">3</atem:parameter>\n"
    "<atem:parameter name=\"options\">{\"units\": [\"C\"]}</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls>";

int Scanner() {
  int cases = 0;
  std::vector<atem::Call> calls;
  Spans spans;
  const auto scan = [&](std::string_view text, bool partial,
                        const atem::StringOracle& oracle = {}) {
    calls.clear();
    spans.clear();
    atem::Scan(text, &calls, &spans, partial, oracle);
  };

  scan(kBlock + "\nTrailing text.", false);
  Require(calls.size() == 1 && calls[0].valid && calls[0].complete &&
              calls[0].name == "get_weather",
          "one complete call");
  const auto& a = calls[0].arguments;
  Require(a.size() == 3, "three arguments");
  // Values are written as is; only attributes are escaped.
  Require(a[0].is_string && a[0].value == "Paris &amp; Lyon",
          "string value kept as written");
  Require(!a[1].is_string && a[1].value == "3", "number guessed as JSON");
  Require(!a[2].is_string, "object guessed as JSON");
  Require(spans.size() == 1 && spans[0] == std::pair<std::size_t,
                                                     std::size_t>{0, kBlock.size()},
          "the block's span, not the trailing text");
  ++cases;

  // A declared string parameter keeps "3" as text.
  scan(kBlock, false, [](std::string_view, std::string_view key) {
    return key == "days" ? std::optional<bool>(true) : std::nullopt;
  });
  Require(calls.size() == 1 && calls[0].arguments[1].is_string,
          "schema says string");
  ++cases;

  scan(kBlock + "\n" + kBlock, false);
  Require(calls.size() == 2 && spans.size() == 2, "two consecutive blocks");
  ++cases;

  scan("<atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n"
       "</atem:function_calls>",
       false);
  Require(calls.size() == 1 && calls[0].complete && calls[0].arguments.empty(),
          "a call without arguments");
  ++cases;

  scan("<atem:function_calls>\n<atem:invoke name=\"a&quot;b\">\n</atem:invoke>"
       "\n</atem:function_calls>",
       false);
  Require(calls.size() == 1 && calls[0].name == "a\"b", "escaped name");
  ++cases;

  scan("<atem:function_calls>\n<atem:invoke name=\"x\">\njunk</atem:invoke>\n"
       "</atem:function_calls>",
       false);
  Require(calls.size() == 1 && !calls[0].valid && spans.empty(),
          "malformed invoke is invalid and stays content");
  ++cases;

  // Every prefix of a block, streamed: at most one unfinished call, whose
  // closed arguments only grow and whose open value never shows the closer.
  std::size_t closed = 0;
  for (std::size_t n = 0; n <= kBlock.size(); ++n) {
    scan(std::string_view(kBlock).substr(0, n), true);
    if (n < kBlock.size())
      Require(spans.empty(), "no span before the block closes");
    if (calls.empty())
      continue;
    Require(calls.size() == 1 && calls[0].name == "get_weather",
            "one streamed call");
    Require(calls[0].arguments.size() >= closed, "arguments only grow");
    closed = calls[0].arguments.size();
    if (calls[0].unfinished)
      Require(calls[0].unfinished->value.find("</") == std::string::npos,
              "open value holds back the closer");
    Require(calls[0].complete == (n == kBlock.size()), "complete at the end");
  }
  Require(closed == 3, "all arguments streamed");
  ++cases;

  // The final, non-partial parse of a cut-off block accepts nothing.
  scan(std::string_view(kBlock).substr(0, kBlock.size() - 4), false);
  for (const auto& call : calls)
    Require(!call.complete, "cut-off call is not complete");
  Require(spans.empty(), "cut-off call has no span");
  ++cases;

  Require(atem::IsJsonValue(" [1, {\"a\": null}] ") &&
              atem::IsJsonValue("-1.5e3") && atem::IsJsonValue("true") &&
              !atem::IsJsonValue("ls -la") && !atem::IsJsonValue("1 2") &&
              !atem::IsJsonValue("{\"a\":}"),
          "JSON value check");
  ++cases;
  return cases;
}

std::string Run(RecipientPrefix filter, const std::vector<std::string>& pieces) {
  std::string out;
  for (const auto& piece : pieces)
    out += filter.Push(piece);
  return out + filter.held();
}

int Filter() {
  int cases = 0;
  const std::vector<std::string> answer = {
      " to", "=self", "<|message|>", "Think.", "<|eom|>", "<|start|>",
      "assistant", " to", "=user", "<|message|>", "Hi"};
  // Reasoning then the answer: the delimiters the host splits on.
  for (const bool tools : {false, true})
    Require(Run(RecipientPrefix(true, tools), answer) ==
                "to=self<|message|>Think.<|eom|><|start|>assistant "
                "to=user<|message|>Hi",
            "reasoning then answer");
  Require(Run(RecipientPrefix(true, true), {" to", "=user", "<|message|>", "Hi"}) ==
              "Hi",
          "direct answer");
  cases += 2;

  const std::vector<std::string> call = {
      " to", "=self", "<|message|>", "Plan.", "<|eom|>", "<|start|>",
      "assistant", " to", "=comment", "ary", "<|message|>", "Checking.",
      "<|eom|>", "<|start|>", "assistant", " to", "=get", "_weather",
      "<|message|>", "<atem:function_calls>", "\n"};
  Require(Run(RecipientPrefix(true, true), call) ==
              "to=self<|message|>Plan.\n\nChecking.<atem:function_calls>\n",
          "commentary joins reasoning and the call header is dropped");
  Require(Run(RecipientPrefix(true, false), call) ==
              "to=self<|message|>Plan.\n\nChecking.<|eom|><|start|>assistant "
              "to=get_weather<|message|><atem:function_calls>\n",
          "without tools the call header is kept");
  Require(Run(RecipientPrefix(true, true),
              {" to", "=get", "_weather", "<|message|>", "<atem:function_calls>"}) ==
              "<atem:function_calls>",
          "a call without reasoning");
  Require(Run(RecipientPrefix(true, true), {" to", "=commentary", "<|message|>", "x"}) ==
              "to=self<|message|>x",
          "first commentary opens reasoning");
  Require(Run(RecipientPrefix(true, true), {" Hello", " world"}) == " Hello world",
          "unrelated text keeps its bytes");
  Require(Run(RecipientPrefix(true, true),
              {" to", "=self", "<|message|>", "a <b> ", "<", "|eo"}) ==
              "to=self<|message|>a <b> <|eo",
          "markup in reasoning passes");
  Require(Run(RecipientPrefix(false, true), answer) ==
              " to=self<|message|>Think.<|eom|><|start|>assistant "
              "to=user<|message|>Hi",
          "a raw prompt is unchanged");
  RecipientPrefix filter(true, true);
  Require(filter.Preview(" to").empty() && filter.pending() &&
              filter.held().empty(),
          "preview does not advance");
  cases += 8;
  return cases;
}

}  // namespace

int main() {
  try {
    const int cases = Scanner() + Filter();
    std::cout << cases << " tool call cases passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
}
