// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace muse_glimmer {

// Rewrites a 1.5 chat turn's message headers into the text the host's
// reasoning and tool-call parsers read. The token sequence is unchanged; only
// the streamed pieces are.
//
// A 1.5 chat prompt ends in "<|start|>assistant". The model then writes one
// or more messages, each addressed to a recipient:
//
//   " to=R<|message|>BODY"                            (the first message)
//   "<|eom|><|start|>assistant to=R<|message|>BODY"   (each later one)
//
// R is "self" (reasoning), "commentary" (an update before a tool call),
// "user" (the answer, which ends the turn) or a function name (a tool call,
// whose body is an <atem:function_calls> block). The host splits reasoning at
// kSelf ... kClose and reads calls from their <atem:function_calls> marker:
//
//   first self or commentary  -> kSelf (opens reasoning)
//   first user                -> nothing (a direct answer)
//   first function            -> nothing (the call's block follows)
//   later user                -> kClose while reasoning (closes it)
//   later self or commentary  -> a paragraph break while reasoning
//   later function            -> nothing (reasoning ends at the call marker)
//
// Any other text keeps its original bytes. Without `tools`, a header to a
// function is kept as written (the request declared none).
class RecipientPrefix {
public:
  static constexpr std::string_view kSelf = "to=self<|message|>";
  static constexpr std::string_view kUser = "to=user<|message|>";
  static constexpr std::string_view kClose =
      "<|eom|><|start|>assistant to=user<|message|>";
  static constexpr std::string_view kHeader = "<|eom|><|start|>assistant to=";
  static constexpr std::string_view kMessage = "<|message|>";
  // Longest recipient name held before the text is released as is.
  static constexpr std::size_t kMaxName = 256;

  explicit RecipientPrefix(bool enabled = false, bool tools = false)
      : mode_(enabled ? Mode::kFirst : Mode::kOff), tools_(tools) {}

  // Whether the first header is still being read (or awaited).
  bool pending() const { return mode_ == Mode::kFirst; }
  bool enabled() const { return mode_ != Mode::kOff; }
  // Text held back while a header is incomplete.
  const std::string& held() const { return held_; }

  std::string Push(std::string_view piece) {
    switch (mode_) {
      case Mode::kOff:
        return std::string(piece);
      case Mode::kFirst:
        return PushFirst(piece);
      default:
        return PushLater(piece);
    }
  }

  // SelectNext can be called without advancing the selection yet.
  std::string Preview(std::string_view piece) const {
    return RecipientPrefix(*this).Push(piece);
  }

private:
  enum class Mode { kOff, kFirst, kReasoning, kAnswer, kCall };

  static bool Reasoning(std::string_view name) {
    return name == "self" || name == "commentary";
  }

  std::string PushFirst(std::string_view piece) {
    held_.append(piece);
    std::string_view text = held_;
    if (text.starts_with(' '))
      text.remove_prefix(1);
    constexpr std::string_view kTo = "to=";
    if (!text.starts_with(kTo)) {
      if (kTo.starts_with(text))
        return {};
      return Release(Mode::kAnswer);
    }
    const auto end = text.find(kMessage);
    if (end == std::string_view::npos) {
      // Wait for the rest of the name, unless this cannot be a header.
      if (text.size() > kTo.size() + kMaxName + kMessage.size() ||
          text.find('\n') != std::string_view::npos)
        return Release(Mode::kAnswer);
      return {};
    }
    const auto name = text.substr(kTo.size(), end - kTo.size());
    const auto rest = text.substr(end + kMessage.size());
    std::string out;
    if (Reasoning(name)) {
      out = std::string(kSelf) + std::string(rest);
      mode_ = Mode::kReasoning;
    } else if (name == "user") {
      out = std::string(rest);
      mode_ = Mode::kAnswer;
    } else if (tools_) {
      out = std::string(rest);
      mode_ = Mode::kCall;
    } else {
      // An unrelated prefix keeps all its original bytes.
      return Release(Mode::kAnswer);
    }
    held_.clear();
    return out;
  }

  std::string PushLater(std::string_view piece) {
    if (held_.empty() && !piece.starts_with(kHeader.front()))
      return std::string(piece);
    held_.append(piece);
    std::string_view text = held_;
    if (!text.starts_with(kHeader)) {
      if (kHeader.starts_with(text))
        return {};
      return Rescan();
    }
    const auto after = text.substr(kHeader.size());
    const auto end = after.find(kMessage);
    if (end == std::string_view::npos) {
      if (after.size() > kMaxName + kMessage.size() ||
          after.find('\n') != std::string_view::npos)
        return Rescan();
      return {};
    }
    const auto name = after.substr(0, end);
    const auto rest = after.substr(end + kMessage.size());
    std::string out;
    if (name == "user" && mode_ == Mode::kReasoning) {
      out = std::string(kClose) + std::string(rest);
      mode_ = Mode::kAnswer;
    } else if (Reasoning(name) && mode_ == Mode::kReasoning) {
      out = "\n\n" + std::string(rest);
    } else if (tools_ && mode_ != Mode::kAnswer && name != "user" &&
               !Reasoning(name)) {
      out = std::string(rest);
      mode_ = Mode::kCall;
    } else {
      return Rescan();
    }
    held_.clear();
    return out;
  }

  // The first header is not one: emit everything held unchanged.
  std::string Release(Mode next) {
    mode_ = next;
    std::string out = std::move(held_);
    held_.clear();
    return out;
  }

  // The held text is not a header that rewrites: emit its first byte
  // unchanged and rescan the rest, which may start a real header.
  std::string Rescan() {
    std::string rest = held_.substr(1);
    std::string out = held_.substr(0, 1);
    held_.clear();
    std::size_t at = 0;
    while (at < rest.size() && rest[at] != kHeader.front())
      ++at;
    out += rest.substr(0, at);
    if (at < rest.size())
      out += PushLater(std::string_view(rest).substr(at));
    return out;
  }

  Mode mode_;
  bool tools_;
  std::string held_;
};

}  // namespace muse_glimmer
