// SPDX-License-Identifier: MIT
#include "muse_glimmer/lens/lens_runtime.hpp"

#if __has_include("muse_glimmer/hip/hip_engine.hpp")
#include "muse_glimmer/hip/hip_engine.hpp"
#define MUSE_GLIMMER_LENS_HAVE_ENGINE 1
#endif

#if __has_include("muse_glimmer/tokenizer.hpp")
#include <gufo/ext/text.hpp>

#include "muse_glimmer/tokenizer.hpp"
#define MUSE_GLIMMER_LENS_HAVE_TOKENIZER 1
#endif

namespace muse_glimmer::lens {

std::unique_ptr<Engine> OpenEngine(const ModelFiles& files, std::size_t context,
                                   std::string* error) {
#if defined(MUSE_GLIMMER_LENS_HAVE_ENGINE) && \
    defined(MUSE_GLIMMER_HAVE_HIP_ENGINE)
  return CreateHipEngine(files, context, error);
#else
  (void)files;
  (void)context;
  if (error)
    *error =
        "the Muse-Glimmer lens needs the HIP text engine, which this build "
        "does not "
        "include; there is no CPU serving path";
  return nullptr;
#endif
}

#if defined(MUSE_GLIMMER_LENS_HAVE_TOKENIZER)
namespace {

class TokenizerCodec final : public TokenCodec {
public:
  explicit TokenizerCodec(const std::filesystem::path& dir) : tokenizer_(dir) {}

  std::vector<std::int32_t> EncodeText(std::string_view text) override {
    // The lens was fitted on raw text with BOS first: the tokenizer's
    // post-processor prepends it when special tokens are on.
    return tokenizer_.Encode(text, true);
  }

  std::vector<std::int32_t> EncodeChat(const std::vector<ChatText>& messages,
                                       bool add_generation_prompt) override {
    gufo::ext::ChatRequest request;
    for (const ChatText& m : messages) {
      const auto role = m.role == "system" ? gufo::ext::ChatRole::kSystem
                        : m.role == "assistant"
                            ? gufo::ext::ChatRole::kAssistant
                            : gufo::ext::ChatRole::kUser;
      request.messages.emplace_back(role, m.content);
    }
    // The template writes BOS itself, so the rendered text is encoded without
    // the post-processor.
    return tokenizer_.Encode(
        tokenizer_.RenderChat(request, add_generation_prompt), false);
  }

  std::string TokenText(std::int32_t id) override {
    const std::int32_t one[] = {id};
    return tokenizer_.Decode(one, false);
  }

private:
  Tokenizer tokenizer_;
};

}  // namespace
#endif

std::unique_ptr<TokenCodec> OpenCodec(const std::filesystem::path& model_dir,
                                      std::string* error) {
#if defined(MUSE_GLIMMER_LENS_HAVE_TOKENIZER)
  try {
    return std::make_unique<TokenizerCodec>(model_dir);
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("tokenizer: ") + e.what();
  } catch (...) {
    if (error)
      *error = "tokenizer: unknown failure";
  }
  return nullptr;
#else
  (void)model_dir;
  if (error)
    *error =
        "this build has no Muse-Glimmer tokenizer (package P2 is not part of "
        "it)";
  return nullptr;
#endif
}

}  // namespace muse_glimmer::lens
