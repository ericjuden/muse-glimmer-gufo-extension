// Own work (MIT). Link stand-in for the tokenizer bridge on the P5 branch:
// every entry point throws. Package P2's tokenizer implementation replaces
// this file on integration; it is not part of any release.
#include <gufo/ext/text.hpp>
#include <stdexcept>

#include "tokenizer.hpp"

namespace muse_glimmer {
namespace {
[[noreturn]] void Unavailable() {
  throw std::logic_error(
      "the Muse-Glimmer tokenizer is not part of this build (package P2)");
}
}  // namespace

struct Tokenizer::Impl {};

Tokenizer::Tokenizer(const std::filesystem::path&) { Unavailable(); }
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
std::vector<std::int32_t> Tokenizer::Encode(std::string_view, bool) const {
  Unavailable();
}
std::string Tokenizer::Decode(std::span<const std::int32_t>, bool) const {
  Unavailable();
}
std::uint32_t Tokenizer::VocabularySize() const { Unavailable(); }
std::int32_t Tokenizer::TokenId(std::string_view) const { Unavailable(); }
bool Tokenizer::IsStop(std::int32_t) const { Unavailable(); }
const std::vector<std::string>& Tokenizer::Pieces() const { Unavailable(); }
std::string Tokenizer::RenderChatJson(std::string_view) const { Unavailable(); }
std::string Tokenizer::RenderChat(const gufo::ext::ChatRequest&, bool) const {
  Unavailable();
}

}  // namespace muse_glimmer
