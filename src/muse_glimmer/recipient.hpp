// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <string_view>

namespace muse_glimmer {

// A 1.5 chat prompt ends in "<|start|>assistant". The first generated
// tokens name the recipient. Gufo parses an opener without leading space
// and needs no opener for a direct answer. Only inspect the first header.
class RecipientPrefix {
public:
  static constexpr std::string_view kSelf = "to=self<|message|>";
  static constexpr std::string_view kUser = "to=user<|message|>";
  static constexpr std::string_view kClose =
      "<|eom|><|start|>assistant to=user<|message|>";

  explicit RecipientPrefix(bool enabled = false) : pending_(enabled) {}
  bool pending() const { return pending_; }
  const std::string& held() const { return held_; }

  std::string Push(std::string_view piece) {
    if (!pending_)
      return std::string(piece);
    held_.append(piece);
    std::string_view text = held_;
    if (text.starts_with(' '))
      text.remove_prefix(1);
    if (text.starts_with(kUser)) {
      text.remove_prefix(kUser.size());
    } else if (!text.starts_with(kSelf)) {
      if (kUser.starts_with(text) || kSelf.starts_with(text))
        return {};
      text = held_;  // An unrelated prefix keeps all its original bytes.
    }
    pending_ = false;
    std::string output(text);
    held_.clear();
    return output;
  }

  // SelectNext can be called without advancing the selection yet.
  std::string Preview(std::string_view piece) const {
    if (!pending_)
      return std::string(piece);
    return RecipientPrefix(*this).Push(piece);
  }

private:
  bool pending_;
  std::string held_;
};

}  // namespace muse_glimmer
