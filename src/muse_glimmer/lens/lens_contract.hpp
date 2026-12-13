// SPDX-License-Identifier: MIT
// The /v1/systemone request and response bodies of the muse_glimmer_jlens
// decision provider (docs/LENS.md, schemas/lens.*.schema.json). HIP-free.
//
// Shape and error style follow mecattaf/gemmascope-gufo-extension c4443ed
// src/contract.{hpp,cpp} (MIT, same author); field names agree with the
// qwen38_jlens extension's contract where the two overlap (op, text,
// messages, tokens, layers, positions, top_k, anchor_layer, readout).
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace muse_glimmer::lens {

inline constexpr std::string_view kContractVersion = "muse-glimmer-jlens/1";

inline constexpr std::size_t kDefaultTopK = 10;
inline constexpr std::size_t kMaxTopK = 50;
inline constexpr std::size_t kMaxRows = 4096;           // layers x positions
inline constexpr std::size_t kMaxPromptTokens = 2048;
inline constexpr std::size_t kMaxMessages = 256;

// A request the provider refuses. what() is "<code>: <reason>"; the host
// answers HTTP 400 with it (std::invalid_argument).
class ContractError : public std::invalid_argument {
public:
  ContractError(std::string code, std::string reason)
      : std::invalid_argument(code + ": " + reason),
        code_(std::move(code)),
        reason_(std::move(reason)) {}
  const std::string& code() const noexcept { return code_; }
  const std::string& reason() const noexcept { return reason_; }

private:
  std::string code_;
  std::string reason_;
};

struct ChatText {
  std::string role;     // system, user or assistant
  std::string content;  // text parts joined
};

enum class Op : std::uint8_t { kLens, kInfo };
enum class PositionMode : std::uint8_t { kLast, kAll, kList };

struct Request {
  Op op = Op::kLens;
  // Exactly one of these three is set for op "lens".
  std::optional<std::string> text;
  std::vector<ChatText> messages;
  std::optional<std::vector<std::int32_t>> tokens;
  bool add_generation_prompt = false;
  bool all_layers = true;                 // "layers" absent or "all"
  std::vector<std::uint32_t> layers;      // ascending, when !all_layers
  PositionMode positions = PositionMode::kLast;
  std::vector<std::uint32_t> position_list;  // ascending, for kList
  std::size_t top_k = kDefaultTopK;
};

// Parses and checks what the body alone can show: members, types, ranges,
// "exactly one of text/messages/tokens". Throws ContractError. A "model"
// member is the host's and is ignored.
Request ParseRequest(const gufo::json::Value& body);

// What the loaded lens and model offer.
struct LensShape {
  std::size_t d_model = 0;
  std::size_t vocab = 0;
  std::vector<std::uint32_t> source_layers;  // ascending
  std::uint32_t anchor_layer = 0;            // the final decoder layer
};

struct Resolved {
  std::vector<std::uint32_t> layers;     // ascending; may include the anchor
  std::vector<std::uint32_t> positions;  // ascending
};

// Applies the shape and the prompt length: layer membership, position range,
// token ids inside the vocabulary, prompt <= 2048 tokens, layers x positions
// <= 4096. Throws ContractError with a message that says what to change.
Resolved Resolve(const Request& request, const LensShape& shape, std::size_t n_tokens);

// ---- Responses -------------------------------------------------------------

struct TopItem {
  std::int32_t id = 0;
  std::string token;  // the token as the decoder writes it alone (valid UTF-8)
  float prob = 0.0F;
};
struct TokenRow {
  std::int32_t id = 0;
  std::string token;
};
struct ReadoutRow {
  std::uint32_t layer = 0;
  std::uint32_t position = 0;
  std::vector<TopItem> top;
};
struct ModelTopRow {
  std::uint32_t position = 0;
  std::vector<TopItem> top;
};
struct Result {
  std::vector<TokenRow> tokens;
  std::uint32_t anchor_layer = 0;
  std::vector<std::uint32_t> layers;
  std::vector<std::uint32_t> positions;
  std::size_t top_k = 0;
  std::vector<ReadoutRow> readout;  // layer-major, then position
  std::vector<ModelTopRow> model_top;
  std::size_t n_prompts = 0;
  std::size_t d_model = 0;
};
gufo::json::Value BuildResponse(const Result& result);

struct Info {
  std::string model_id;
  std::size_t d_model = 0;
  std::size_t n_prompts = 0;
  std::vector<std::uint32_t> source_layers;
  std::uint32_t anchor_layer = 0;
  std::size_t context = 0;  // the engine's token capacity
};
gufo::json::Value BuildInfo(const Info& info);

// A float written with its shortest round-trip float spelling; NaN and
// infinities become null.
gufo::json::Value FloatValue(float value);
// `text` with every ill-formed UTF-8 sequence replaced by U+FFFD, so that a
// token that is a fragment of a character still travels as valid JSON.
std::string ValidUtf8(std::string_view text);

}  // namespace muse_glimmer::lens
