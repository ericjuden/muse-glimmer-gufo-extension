// Muse-Glimmer image prompts: placeholder expansion and feature rows. Own
// work (MIT). HIP-free. The session hook (session_hook.cpp, P5's
// muse_glimmer::ImageHook seam) is built on these.
//
// How an image part reaches the text engine (transformers 5.17.0
// MuseGlimmerProcessor and MuseGlimmerModel.forward, read, no code copied):
//  1. The chat template renders each image part as one "<|patch|>" token.
//  2. The processor replaces the i-th "<|patch|>" with
//     "<|image_start|>" + n_i x "<|patch|>" + "<|image_end|>", where n_i is
//     the image's grid_h * grid_w / 4. All three are single special tokens,
//     so the expansion is done on token ids here (ExpandImagePlaceholders).
//  3. The model embeds the text ids (the <|patch|> positions use id 0, whose
//     rows are then overwritten) and scatters the image features, in order,
//     into the <|patch|> positions. Image features already carry the
//     weightless RMS norm (perception_emb_norm) and enter layer 0 as they are:
//     no embedding norm is applied to them. The text positions keep their
//     ordinary 1-D positions (no multimodal RoPE).
//  4. Here: each feature row replaces the input of its <|patch|> position
//     (Prompt rows in the session hook, EmbeddingOverride in OverridesForSlice
//     for direct engine calls), so the engine itself needs no image code.
//
// Build switch: the CMake option MUSE_GLIMMER_IMAGE_INPUT (default ON,
// docs/RECIPES.md "Text-only build"). ON compiles the vision sources and
// session_hook.cpp into the HIP provider and defines MUSE_GLIMMER_IMAGE_INPUT=1
// there. OFF compiles none of them: P5's image_hook_none.cpp stays, its
// CreateImageHook returns null, the runner reports supports_vision = false
// and refuses image parts with a clear error; text is unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "../engine.hpp"
#include "image.hpp"

namespace muse_glimmer::vision {

#if defined(MUSE_GLIMMER_IMAGE_INPUT) && MUSE_GLIMMER_IMAGE_INPUT
inline constexpr bool kImageInputBuilt = true;
#else
inline constexpr bool kImageInputBuilt = false;
#endif

// Token ids (tokenizer.json added_tokens at revision 1297fd7d; config.json
// image_token_id).
inline constexpr std::int32_t kImageStartId = 200080;  // <|image_start|>
inline constexpr std::int32_t kImageEndId = 200081;    // <|image_end|>
inline constexpr std::int32_t kPatchId = 200092;       // <|patch|>
inline constexpr std::int32_t kVideoId = 200091;       // <|video|> (refused)

// Features of one image: `tokens` rows of `width` (6656) FP32 values in the
// order of its <|patch|> positions. The values are BF16-representable (the
// reference rounds them to the embedding dtype before the scatter).
struct ImageFeatures {
  std::size_t tokens = 0;
  std::size_t width = 0;
  std::vector<float> rows;
};

// Implemented by the device tower (vision.hpp DeviceVisionEncoder) and,
// in tests, by the CPU reference.
class ImageEncoder {
public:
  virtual ~ImageEncoder() = default;
  virtual ImageFeatures Encode(const PreparedImage& image) = 0;
  // Device bytes held by weights and scratch (0 for a CPU encoder).
  virtual std::size_t ResidentBytes() const = 0;
};

struct ImageSpan {
  std::size_t first = 0;  // index of the first <|patch|> in the expanded ids
  std::size_t count = 0;  // number of <|patch|> ids (image tokens)
};

struct ExpandedIds {
  std::vector<std::int32_t> ids;
  std::vector<ImageSpan> images;
};

// Expands the i-th <|patch|> id of `rendered` (one per image part, as the
// template renders them) to <|image_start|>, tokens_per_image[i] x <|patch|>,
// <|image_end|>. Throws std::invalid_argument when the number of <|patch|>
// ids differs from the number of images, when an image has no tokens, or
// when a <|video|> id is present (video input is not supported).
ExpandedIds ExpandImagePlaceholders(std::span<const std::int32_t> rendered,
                                    std::span<const std::size_t> tokens_per_image);

// Overrides for the ids [begin, begin + count) of `expanded` appended in one
// Engine::Append call: one per <|patch|> position in that range, index
// relative to `begin`, row taken from the matching image's features. The
// returned overrides borrow `features`. Throws std::invalid_argument when the
// features do not match the spans (count or width).
std::vector<EmbeddingOverride> OverridesForSlice(
    const ExpandedIds& expanded, std::span<const ImageFeatures> features,
    std::size_t begin, std::size_t count, std::size_t width);

}  // namespace muse_glimmer::vision
