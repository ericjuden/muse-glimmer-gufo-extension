// SPDX-License-Identifier: Apache-2.0
// Adapted from mecattaf/hy-memory-gufo-extension @ 8f420cae
// (tests/tokenizer_test.cpp, Apache-2.0). Changes: namespace and names for
// Muse-Glimmer; two modes (`tokenizer`, `chat`) behind the ctest names
// muse_glimmer.tokenizer and muse_glimmer.chat_template; goldens come from
// tools/reference/capture_tokenizer.py (transformers); request-to-template
// mapping checks for text, system, multi-turn, image and refusal cases.
//
// usage: muse_glimmer_tokenizer_test tokenizer|chat|chat-gguf GOLDEN.json [DIR]
//        [TEMPLATE]
// chat-gguf renders with the chat template string of the quantized model's GGUF
// (TEMPLATE, tests/fixtures/gguf_chat_template.jinja) instead of the model
// directory's chat_template.jinja, against the same goldens.
// DIR defaults to $GUFO_MUSE_GLIMMER_TOKENIZER, else $GUFO_MUSE_GLIMMER_MODEL
// (a directory holding tokenizer.json, tokenizer_config.json, config.json,
// generation_config.json and chat_template.jinja). Neither set: exit 77.
#include "muse_glimmer/tokenizer.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/components.hpp"

using Json = gufo::json::Value;
namespace {
const Json& Get(const Json& value, const char* key) {
  const auto* found = value.find(key);
  if (!found)
    throw std::runtime_error(std::string("golden missing ") + key);
  return *found;
}
std::vector<std::int32_t> Ids(const Json& value) {
  std::vector<std::int32_t> out;
  for (const auto& id : value.items())
    out.push_back(static_cast<std::int32_t>(id.as_size()));
  return out;
}
void Require(bool pass, const std::string& message) {
  if (!pass)
    throw std::runtime_error(message);
}
Json Load(const char* path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error(std::string("cannot read ") + path);
  return gufo::json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
}
std::string Show(const std::string& text) {
  std::string out;
  for (unsigned char c : text.substr(0, 60))
    out += (c < 32 || c > 126) ? '?' : static_cast<char>(c);
  return out;
}

constexpr const char* kDate = "2026-12-13";

int RunTokenizer(const muse_glimmer::Tokenizer& tokenizer, const Json& root) {
  std::size_t cases = 0;
  for (const auto& test : Get(root, "encode").items()) {
    const auto text = Get(test, "text").str();
    const auto ids = tokenizer.Encode(text, Get(test, "special").as_bool());
    Require(ids == Ids(Get(test, "ids")), "encoding mismatch: " + Show(text));
    const auto decoded = Get(test, "decoded").str();
    Require(tokenizer.Decode(ids) == decoded, "decode mismatch: " + Show(text));
    Require(
        tokenizer.Decode(ids, true) == Get(test, "decoded_skip_special").str(),
        "skip-special decode mismatch: " + Show(text));
    if (decoded == text && !Get(test, "special").as_bool()) {
      std::string pieces;
      for (auto id : ids)
        pieces += tokenizer.Pieces().at(id);
      Require(pieces == text, "raw constraint bytes differ from UTF-8 input");
    }
    ++cases;
  }
  Require(tokenizer.VocabularySize() == 202048,
          "tokenizer vocabulary is not the 202048 model rows");
  Require(tokenizer.TokenId("<|begin_of_text|>") == 200000, "BOS id");
  Require(tokenizer.TokenId("<|patch|>") == 200092, "image token id");
  Require(tokenizer.IsStop(200001) && tokenizer.IsStop(200008),
          "missing generation EOS ids");
  Require(!tokenizer.IsStop(200000) && !tokenizer.IsStop(0),
          "BOS or a text id was treated as a stop");
  std::cout << cases << " tokenizer cases passed\n";
  return 0;
}

gufo::ext::ChatRequest TextRequest(
    std::vector<gufo::ext::ChatMessage> messages) {
  return gufo::ext::ChatRequest(std::move(messages));
}

// `differs` names goldens that the template under test is known to render
// differently from the official template (the GGUF string is an older
// revision, docs/MODEL-CONTRACTS.md): they must still differ, so a template
// that starts to match is noticed, and every other golden must match.
int RunChat(const muse_glimmer::Tokenizer& tokenizer, const Json& root,
            const std::set<std::string>& differs = {}) {
  std::size_t cases = 0;
  const bool v15 = Get(Get(root, "reference"), "model").str() ==
                   "meta-models/Muse-Glimmer-1.5-30B";
  std::size_t differing = 0;
  for (const auto& test : Get(root, "chat").items()) {
    const auto name = Get(test, "name").str();
    const auto rendered = tokenizer.RenderChatJson(
        Get(test, "context").dump(Json::Numbers::kAsParsed));
    if (differs.count(name)) {
      Require(rendered != Get(test, "rendered").str(),
              "known difference no longer differs: " + name);
      ++differing;
      continue;
    }
    Require(rendered == Get(test, "rendered").str(),
            "template mismatch: " + name);
    Require(tokenizer.Encode(rendered, false) == Ids(Get(test, "ids")),
            "chat encoding mismatch: " + name);
    Require(tokenizer.Encode(rendered, false).front() == 200000,
            "BOS must lead a rendered chat: " + name);
    ++cases;
  }
  // Requests built from Gufo types render exactly the golden context.
  auto golden = [&](const char* name) -> const Json& {
    for (const auto& test : Get(root, "chat").items())
      if (Get(test, "name").str() == name)
        return test;
    throw std::runtime_error(std::string("no golden named ") + name);
  };
  auto same = [&](const char* name, const gufo::ext::ChatRequest& request) {
    Require(tokenizer.RenderChat(request, true, kDate) ==
                Get(golden(name), "rendered").str(),
            std::string("request mapping differs from golden ") + name);
    ++cases;
  };
  using gufo::ext::ChatMessage;
  using gufo::ext::ChatRole;
  same("req-user", TextRequest({ChatMessage(
                       ChatRole::kUser, "What is the capital of Australia?")}));
  same("req-system",
       TextRequest({ChatMessage(ChatRole::kSystem, "You are terse."),
                    ChatMessage(ChatRole::kUser, "Name a colour.")}));
  {
    auto request = TextRequest(
        {ChatMessage(ChatRole::kUser, "Hi."),
         ChatMessage(ChatRole::kAssistant, "Hello!", {}, "Greeting back."),
         ChatMessage(ChatRole::kUser, "Bye.")});
    same("req-multiturn", request);
    request.reasoning.preserve_thinking = true;
    same("req-multiturn", request);
    request.reasoning.preserve_thinking = false;
    const std::string thought =
        "<|start|>assistant to=self<|message|>Greeting back.<|eom|>";
    std::string expected = Get(golden("req-multiturn"), "rendered").str();
    expected.erase(expected.find(thought), thought.size());
    Require(tokenizer.RenderChat(request, true, kDate) == expected,
            "preserve_thinking=false removes only the prior assistant thought");
    ++cases;
  }
  {
    ChatMessage user(ChatRole::kUser, "What is in this picture?");
    user.images.push_back({0, {}, ChatMessage::ImageDetail::kAuto});
    same("req-image", TextRequest({user}));
    ChatMessage after(ChatRole::kUser, "Compare ");
    after.images.push_back({8, {}, ChatMessage::ImageDetail::kAuto});
    after.framing_suffix = "with the text.";
    same("req-image-inline", TextRequest({after}));
  }
  {
    auto request =
        TextRequest({ChatMessage(ChatRole::kUser, "Think briefly.")});
    request.reasoning.effort = gufo::ReasoningEffort::kLow;
    same("req-low", request);
    request.reasoning.effort = gufo::ReasoningEffort::kMedium;
    same("req-medium", request);
    request.reasoning.effort = gufo::ReasoningEffort::kXHigh;
    request.reasoning.enabled = true;
    same(v15 ? "req-xhigh" : "req-high", request);
    // The mapping of every effort level: minimal and low -> low, medium ->
    // medium, high -> high, xhigh and max -> highest available.
    request.reasoning.effort = gufo::ReasoningEffort::kMinimal;
    same("req-low", request);
    request.reasoning.effort = gufo::ReasoningEffort::kHigh;
    same("req-high", request);
    request.reasoning.effort = gufo::ReasoningEffort::kMax;
    same(v15 ? "req-xhigh" : "req-high", request);
    request.reasoning.effort.reset();
    request.reasoning.enabled = false;
    same("req-low", request);
  }
  // Unsupported requests are refused, never silently reshaped.
  auto rejects = [&](const gufo::ext::ChatRequest& invalid, const char* what) {
    try {
      (void)tokenizer.RenderChat(invalid, true, kDate);
    } catch (const std::invalid_argument&) {
      ++cases;
      return;
    }
    throw std::runtime_error(std::string("silently accepted: ") + what);
  };
  const auto base = TextRequest({ChatMessage(ChatRole::kUser, "x")});
  auto invalid = base;
  invalid.messages[0].role = ChatRole::kDeveloper;
  rejects(invalid, "developer role");
  invalid = base;
  invalid.messages[0].role = ChatRole::kTool;
  rejects(invalid, "tool role");
  if (v15) {
    // Native tools: definitions in the system message, an earlier call as
    // its own assistant message addressed to the function, and its result.
    auto request = TextRequest({ChatMessage(ChatRole::kUser, "Weather?")});
    request.tools.push_back(
        {"get_weather", "Current weather",
         R"({"type":"object","properties":{"city":{"type":"string"},)"
         R"("days":{"type":"integer"}},"required":["city"]})",
         ""});
    ChatMessage call(ChatRole::kAssistant, "");
    call.tool_calls.push_back(
        {"call_1", "get_weather", {{"city", "Paris", true}, {"days", "3", false}},
         std::nullopt});
    request.messages.push_back(call);
    ChatMessage result(ChatRole::kTool, "Sunny");
    result.tool_call_id = "call_1";
    request.messages.push_back(result);
    const auto rendered = tokenizer.RenderChat(request, true, kDate);
    for (const std::string_view want :
         {R"({"name": "get_weather", "description": "Current weather", )"
          R"("parameters": {)",
          "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
          "<atem:invoke name=\"get_weather\">\n"
          "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
          "<atem:parameter name=\"days\">3</atem:parameter>\n"
          "</atem:invoke>\n</atem:function_calls><|eot|>",
          "<|start|>tool get_weather<|message|><tool_output "
          "name=\"get_weather\">\nSunny\n</tool_output><|eot|>",
          "<|start|>assistant"})
      Require(rendered.find(want) != std::string::npos,
              "tool request renders " + std::string(want));
    Require(rendered.ends_with("<|start|>assistant"),
            "tool request ends with the generation prompt");
    ++cases;
  }
  invalid = base;
  invalid.messages[0].role = ChatRole::kAssistant;
  invalid.messages[0].images.push_back(
      {0, {}, ChatMessage::ImageDetail::kAuto});
  rejects(invalid, "image in an assistant turn");
  rejects(gufo::ext::ChatRequest{}, "empty chat");
  Require(differing == differs.size(), "a known difference has no golden");
  std::cout << cases << " chat template cases passed";
  if (differing)
    std::cout << ", " << differing << " known differences";
  std::cout << "\n";
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3)
      throw std::runtime_error(
          "usage: muse_glimmer_tokenizer_test tokenizer|chat GOLDEN.json "
          "[DIR]");
    const std::string mode = argv[1];
    const char* dir = argc > 3 && *argv[3]
                          ? argv[3]
                          : std::getenv("GUFO_MUSE_GLIMMER_TOKENIZER");
    if (!dir || !*dir)
      dir = std::getenv("GUFO_MUSE_GLIMMER_MODEL");
    if (!dir || !*dir) {
      std::cout
          << "Set GUFO_MUSE_GLIMMER_TOKENIZER (or GUFO_MUSE_GLIMMER_MODEL) "
             "to a directory with the model's tokenizer files\n";
      return 77;
    }
    std::filesystem::path fixture(argv[2]);
    if (mode == "chat") {
      const auto config =
          Load((std::filesystem::path(dir) / "tokenizer_config.json").c_str());
      if (config.member_double("model_max_length", 0) ==
          muse_glimmer::gguf::kContext15)
        fixture = fixture.parent_path() / "chat_goldens_15.json";
    }
    const auto root = Load(fixture.c_str());
    if (mode == "chat-gguf-15") {
      namespace g = muse_glimmer::gguf;
      const char* file = std::getenv("GUFO_MUSE_GLIMMER_GGUF_FILE");
      if (!file || !*file)
        return 77;
      const auto info = g::ReadModelInfo(file);
      if (info.context_length != g::kContext15)
        return 77;
      Require(info.model_id == g::kModelId15 ||
                  info.model_id == g::kModelId15UD ||
                  info.model_id == g::kModelId15Q8,
              "released 1.5 GGUF model id");
      const muse_glimmer::Tokenizer tokenizer(
          dir, muse_glimmer::GgufTokenizerSource{info.chat_template,
                                                 info.bos_id, info.stop_ids});
      return RunChat(tokenizer, root);
    }
    if (mode == "chat-gguf") {
      if (argc < 5)
        throw std::runtime_error("chat-gguf needs the template file");
      std::ifstream in(argv[4], std::ios::binary);
      if (!in)
        throw std::runtime_error(std::string("cannot read ") + argv[4]);
      muse_glimmer::GgufTokenizerSource source;
      source.chat_template.assign(std::istreambuf_iterator<char>(in), {});
      source.bos_id = 200000;
      source.stop_ids = {200001, 200008};
      const muse_glimmer::Tokenizer gguf_tokenizer(dir, source);
      Require(gguf_tokenizer.IsStop(200001) && gguf_tokenizer.IsStop(200008) &&
                  !gguf_tokenizer.IsStop(200000),
              "stop ids come from the GGUF");
      // The GGUF template lacks two features of the official one: the
      // "Reasoning effort" -> "Reasoning strength" normalisation of a system
      // prompt, and the response_format statement.
      return RunChat(gguf_tokenizer, root,
                     {"system-effort-normalised", "response-format"});
    }
    const muse_glimmer::Tokenizer tokenizer(dir);
    if (mode == "tokenizer")
      return RunTokenizer(tokenizer, root);
    if (mode == "chat")
      return RunChat(tokenizer, root);
    throw std::runtime_error("unknown mode " + mode);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
