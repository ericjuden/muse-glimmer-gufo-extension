// SPDX-License-Identifier: MIT
// muse_glimmer.lens_contract: request parsing and limits, response shape, and
// the schema files against the parser. No model, no device.
//
//   lens_contract_test <schemas directory>
#include "muse_glimmer/lens/lens_contract.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>

namespace {
using namespace muse_glimmer::lens;
using gufo::json::Value;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

Value J(const std::string& text) {
  return gufo::json::parse(text);
}

// `fn` must throw a ContractError with exactly this code and the needle in the
// reason.
template<typename Fn>
void ExpectCode(const std::string& what, const std::string& code,
                const std::string& needle, Fn&& fn) {
  try {
    fn();
    Expect(false, what + ": not refused");
  } catch (const ContractError& e) {
    Expect(e.code() == code, what + ": code '" + e.code() + "', wanted '" +
                                 code + "' (" + e.what() + ")");
    Expect(e.reason().find(needle) != std::string::npos,
           what + ": reason '" + e.reason() + "' lacks '" + needle + "'");
    Expect(std::string(e.what()).rfind(code + ": ", 0) == 0,
           what + ": what() starts with the code");
  }
}

LensShape Shape() {
  LensShape s;
  s.d_model = 6656;
  s.vocab = 202048;
  for (std::uint32_t l = 0; l <= 50; ++l)
    s.source_layers.push_back(l);
  s.anchor_layer = 51;
  return s;
}

std::string Slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::cerr << "cannot open " << path << "\n";
    std::exit(1);
  }
  std::ostringstream t;
  t << in.rdbuf();
  return t.str();
}

std::set<std::string> Keys(const Value& object) {
  std::set<std::string> k;
  for (const auto& [key, v] : object.members()) {
    (void)v;
    k.insert(key);
  }
  return k;
}

void Parsing() {
  const Request d = ParseRequest(J(R"({"text":"hello"})"));
  Expect(d.op == Op::kLens && d.text && *d.text == "hello", "text request");
  Expect(d.all_layers && d.positions == PositionMode::kLast && d.top_k == 10,
         "defaults");
  Expect(!d.add_generation_prompt, "add_generation_prompt defaults to false");
  Expect(ParseRequest(J(R"({"text":"x","model":"muse-glimmer-30b-jlens"})"))
             .text.has_value(),
         "the host's model member is ignored");

  const Request m = ParseRequest(J(
      R"({"messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"add_generation_prompt":true,"layers":[5,2,9],"positions":[3,1],"top_k":50})"));
  Expect(m.messages.size() == 2 && m.messages[1].content == "ab" &&
             m.messages[1].role == "user",
         "messages with text parts");
  Expect(m.add_generation_prompt, "add_generation_prompt");
  Expect(!m.all_layers && m.layers == std::vector<std::uint32_t>({2, 5, 9}),
         "layers sorted");
  Expect(m.positions == PositionMode::kList &&
             m.position_list == std::vector<std::uint32_t>({1, 3}),
         "positions sorted");
  Expect(m.top_k == 50, "top_k 50");

  const Request t = ParseRequest(
      J(R"({"tokens":[0,5,200000],"layers":"all","positions":"all"})"));
  Expect(t.tokens && t.tokens->size() == 3 &&
             t.positions == PositionMode::kAll && t.all_layers,
         "tokens request");
  Expect(ParseRequest(J(R"({"op":"info"})")).op == Op::kInfo, "info op");
  Expect(ParseRequest(J(R"({"op":"info","model":"m"})")).op == Op::kInfo,
         "info op with the host's model");

  ExpectCode("no input", "bad_input", "exactly one",
             [] { ParseRequest(J(R"({})")); });
  ExpectCode("two inputs", "bad_input", "exactly one",
             [] { ParseRequest(J(R"({"text":"a","tokens":[1]})")); });
  ExpectCode("unknown member", "unknown_member", "'extra'",
             [] { ParseRequest(J(R"({"text":"a","extra":1})")); });
  ExpectCode("not an object", "bad_request", "JSON object",
             [] { ParseRequest(J(R"([1])")); });
  ExpectCode("bad op", "bad_op", "lens",
             [] { ParseRequest(J(R"({"op":"encode","text":"a"})")); });
  ExpectCode("info with more", "bad_request", "info",
             [] { ParseRequest(J(R"({"op":"info","text":"a"})")); });
  ExpectCode("text not a string", "bad_input", "string",
             [] { ParseRequest(J(R"({"text":3})")); });
  ExpectCode("empty messages", "bad_messages", "non-empty",
             [] { ParseRequest(J(R"({"messages":[]})")); });
  ExpectCode("bad role", "bad_messages", "role", [] {
    ParseRequest(J(R"({"messages":[{"role":"tool","content":"x"}]})"));
  });
  ExpectCode("image part", "bad_messages", "text only", [] {
    ParseRequest(J(
        R"({"messages":[{"role":"user","content":[{"type":"image","image":"x"}]}]})"));
  });
  ExpectCode("message without content", "bad_messages", "no content",
             [] { ParseRequest(J(R"({"messages":[{"role":"user"}]})")); });
  ExpectCode("generation prompt with text", "bad_input", "messages only", [] {
    ParseRequest(J(R"({"text":"a","add_generation_prompt":true})"));
  });
  ExpectCode("empty tokens", "bad_tokens", "non-empty",
             [] { ParseRequest(J(R"({"tokens":[]})")); });
  ExpectCode("negative token", "bad_tokens", "token id",
             [] { ParseRequest(J(R"({"tokens":[1,-2]})")); });
  ExpectCode("fractional token", "bad_tokens", "token id",
             [] { ParseRequest(J(R"({"tokens":[1.5]})")); });
  ExpectCode("layers word", "bad_layers", "\"all\"",
             [] { ParseRequest(J(R"({"text":"a","layers":"most"})")); });
  ExpectCode("layers duplicate", "bad_layers", "twice",
             [] { ParseRequest(J(R"({"text":"a","layers":[3,3]})")); });
  ExpectCode("layers negative", "bad_layers", "integer",
             [] { ParseRequest(J(R"({"text":"a","layers":[-1]})")); });
  ExpectCode("layers empty", "bad_layers", "empty",
             [] { ParseRequest(J(R"({"text":"a","layers":[]})")); });
  ExpectCode("positions word", "bad_positions", "\"last\"",
             [] { ParseRequest(J(R"({"text":"a","positions":"first"})")); });
  ExpectCode("positions duplicate", "bad_positions", "twice",
             [] { ParseRequest(J(R"({"text":"a","positions":[1,1]})")); });
  ExpectCode("top_k zero", "bad_top_k", "1 to 50",
             [] { ParseRequest(J(R"({"text":"a","top_k":0})")); });
  ExpectCode("top_k 51", "bad_top_k", "1 to 50",
             [] { ParseRequest(J(R"({"text":"a","top_k":51})")); });
  ExpectCode("top_k fraction", "bad_top_k", "1 to 50",
             [] { ParseRequest(J(R"({"text":"a","top_k":2.5})")); });
  ExpectCode("top_k string", "bad_top_k", "1 to 50",
             [] { ParseRequest(J(R"({"text":"a","top_k":"3"})")); });
  std::string many = R"({"tokens":[)";
  for (int i = 0; i < 2049; ++i)
    many += (i ? ",1" : "1");
  many += "]}";
  ExpectCode("2049 token ids", "too_long", "2048",
             [&] { ParseRequest(J(many)); });
}

void Limits() {
  const LensShape shape = Shape();
  const auto resolve = [&](const char* body, std::size_t n) {
    return Resolve(ParseRequest(J(body)), shape, n);
  };

  Resolved r = resolve(R"({"text":"a"})", 10);
  Expect(
      r.layers.size() == 51 && r.layers.front() == 0 && r.layers.back() == 50,
      "default layers are the 51 source layers");
  Expect(r.positions == std::vector<std::uint32_t>({9}),
         "default position is the last");
  r = resolve(R"({"text":"a","positions":"all"})", 80);
  Expect(r.positions.size() == 80 && r.layers.size() == 51,
         "51 x 80 = 4080 rows is allowed");
  ExpectCode("4131 rows", "too_many_rows", "4131 rows",
             [&] { resolve(R"({"text":"a","positions":"all"})", 81); });
  r = resolve(R"({"text":"a","layers":[0,51],"positions":"all"})", 2048);
  Expect(r.layers.size() == 2 && r.positions.size() == 2048,
         "2 x 2048 = 4096 rows is allowed (anchor layer accepted)");
  ExpectCode("4098 rows", "too_many_rows", "limit is 4096", [&] {
    resolve(R"({"text":"a","layers":[0,1,2],"positions":"all"})", 1366);
  });
  ExpectCode("layer 51 is fine, 52 is not", "bad_layers", "layer 52",
             [&] { resolve(R"({"text":"a","layers":[52]})", 5); });
  ExpectCode("layer 77", "bad_layers", "0 to 50",
             [&] { resolve(R"({"text":"a","layers":[77]})", 5); });
  ExpectCode("position beyond prompt", "bad_positions", "position 5",
             [&] { resolve(R"({"text":"a","positions":[2,5]})", 5); });
  Expect(resolve(R"({"text":"a","positions":[0,4]})", 5).positions ==
             std::vector<std::uint32_t>({0, 4}),
         "positions in range");
  ExpectCode("prompt of 2049 tokens", "too_long", "2049",
             [&] { resolve(R"({"text":"a"})", 2049); });
  Expect(resolve(R"({"text":"a","layers":[3]})", 2048).positions.size() == 1,
         "prompt of 2048 tokens is allowed");
  ExpectCode("empty prompt", "bad_input", "no tokens",
             [&] { resolve(R"({"text":""})", 0); });
  ExpectCode("token outside the vocabulary", "bad_tokens", "202048",
             [&] { resolve(R"({"tokens":[202048]})", 1); });
  Expect(resolve(R"({"tokens":[202047]})", 1).positions.size() == 1,
         "last vocabulary id is fine");
}

constexpr const char* kExpectedResponse =
    R"({"contract":"muse-glimmer-jlens/1","op":"lens","tokens":[{"index":0,"id":200000,"token":"<|begin_of_text|>"},{"index":1,"id":1000,"token":" Paris�"}],"anchor_layer":51,"layers":[7,50],"positions":[1],"top_k":2,"readout":[{"layer":7,"position":1,"top":[{"id":42,"token":"a","prob":0.5},{"id":7,"token":"b","prob":0.25}]},{"layer":50,"position":1,"top":[{"id":42,"token":"a","prob":0.75},{"id":9,"token":"c","prob":0.0625}]}],"model_top":[{"position":1,"top":[{"id":42,"token":"a","prob":0.875},{"id":9,"token":"c","prob":0.03125}]}],"lens":{"n_prompts":900,"d_model":6656}})";

void Responses(const std::string& schemas) {
  Result r;
  r.tokens = {{200000, "<|begin_of_text|>"},
              {1000, std::string(" Paris") + "\xC3"}};  // a cut character
  r.anchor_layer = 51;
  r.layers = {7, 50};
  r.positions = {1};
  r.top_k = 2;
  r.readout = {{7, 1, {{42, "a", 0.5F}, {7, "b", 0.25F}}},
               {50, 1, {{42, "a", 0.75F}, {9, "c", 0.0625F}}}};
  r.model_top = {{1, {{42, "a", 0.875F}, {9, "c", 0.03125F}}}};
  r.n_prompts = 900;
  r.d_model = 6656;
  const Value out = BuildResponse(r);
  Expect(out.dump() == kExpectedResponse, "response golden; got " + out.dump());
  Expect(FloatValue(0.1F).dump() == "0.1",
         "shortest float spelling: " + FloatValue(0.1F).dump());
  Expect(FloatValue(std::numeric_limits<float>::quiet_NaN()).is_null(),
         "NaN becomes null");
  Expect(ValidUtf8("a\xE2\x82\xAC") == "a\xE2\x82\xAC", "valid UTF-8 is kept");
  Expect(ValidUtf8("a\xE2\x82") == "a\xEF\xBF\xBD\xEF\xBF\xBD",
         "a cut character is replaced byte by byte");
  Expect(ValidUtf8("\xC0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD",
         "overlong form is replaced");
  Expect(ValidUtf8("\xED\xA0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD",
         "surrogate is replaced");

  Info info;
  info.model_id = "muse-glimmer-30b-jlens";
  info.d_model = 6656;
  info.n_prompts = 900;
  for (std::uint32_t l = 0; l <= 50; ++l)
    info.source_layers.push_back(l);
  info.anchor_layer = 51;
  info.context = 1024;
  const Value i = BuildInfo(info);
  Expect(i.member_str("op") == "info" && i.member_size("anchor_layer") == 51,
         "info body");
  Expect(i.find("limits")->member_size("prompt_tokens_max") == 1024,
         "info clamps the prompt limit to the context");

  // Schemas against the parser and the builder.
  const Value req = J(Slurp(schemas + "/lens.request.schema.json"));
  const Value resp = J(Slurp(schemas + "/lens.response.schema.json"));
  const Value err = J(Slurp(schemas + "/lens.error.schema.json"));
  const Value& lens_branch = req.find("oneOf")->items()[0];
  const std::set<std::string> accepted = {
      "model",    "op",        "text",
      "messages", "tokens",    "add_generation_prompt",
      "layers",   "positions", "top_k"};
  Expect(Keys(*lens_branch.find("properties")) == accepted,
         "request schema lists exactly the accepted members");
  Expect(
      lens_branch.find("properties")->find("top_k")->member_size("maximum") ==
          kMaxTopK,
      "schema top_k maximum");
  const Value& resp_branch = resp.find("oneOf")->items()[0];
  Expect(Keys(*resp_branch.find("properties")) == Keys(out),
         "response schema lists exactly the response members");
  std::set<std::string> required;
  for (const Value& v : resp_branch.find("required")->items())
    required.insert(v.str());
  Expect(required == Keys(out), "response schema requires every member");
  const Value& info_branch = resp.find("oneOf")->items()[1];
  std::set<std::string> info_required;
  for (const Value& v : info_branch.find("required")->items())
    info_required.insert(v.str());
  Expect(info_required == Keys(i), "info schema requires every info member");
  const std::string pattern = err.member_str("pattern");
  for (const char* code :
       {"bad_request", "bad_op", "unknown_member", "bad_input", "bad_messages",
        "bad_tokens", "bad_layers", "bad_positions", "bad_top_k", "too_long",
        "too_many_rows"})
    Expect(pattern.find(code) != std::string::npos,
           std::string("error schema names ") + code);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: lens_contract_test <schemas directory>\n";
    return 2;
  }
  try {
    Parsing();
    Limits();
    Responses(argv[1]);
  } catch (const std::exception& e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << "\n";
    return 1;
  }
  std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failure"
            << (failures == 1 ? "" : "s") << ")\n";
  return failures ? 1 : 0;
}
