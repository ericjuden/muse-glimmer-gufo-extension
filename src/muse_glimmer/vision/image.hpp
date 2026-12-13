// Muse-Glimmer image preprocessing on the CPU: the exact pixel_values and
// image_grid_thw of transformers 5.17.0 MuseGlimmerImageProcessor (a
// torchvision backend) for an RGB8 image. See docs/MODEL-CONTRACTS.md
// ("Vision input") for the filter and size rule this reproduces.
//
// The two-pass uint8 antialiased resize with int16 coefficients is adapted and
// modified from mecattaf/granite-gufo-extension bbb2157d
// (src/granite/image.cpp, torchvision path, Apache-2.0; own work of the same
// author, MIT here). Changes: Lanczos-3 instead of bicubic, the processor's
// size rule, normalisation and patch layout. PyTorch's algorithm
// (aten/src/ATen/native/cpu/UpSampleKernel.cpp, v2.14.1) is reimplemented
// from its behaviour; no PyTorch code is copied.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <span>
#include <vector>

namespace muse_glimmer::vision {

// processor_config.json "image_processor", validated by
// ParseImageProcessorConfig; only the official values are accepted.
struct ImageProcessorConfig {
  std::size_t patch = 14;
  std::size_t temporal_patch = 2;
  std::size_t merge = 2;
  std::size_t max_image_tokens = 4096;
  double rescale_factor = 0.00392156862745098;  // 1 / 255 as stored
  double mean = 0.5;                            // all three channels
  double std = 0.5;                             // all three channels
};

ImageProcessorConfig ParseImageProcessorConfig(
    const gufo::json::Value& processor);

// Packed RGB8, row-major, display orientation (gufo::core::DecodeImage).
struct RgbView {
  std::size_t width = 0;
  std::size_t height = 0;
  std::span<const std::uint8_t> pixels;
};

struct TargetSize {
  std::size_t height = 0;
  std::size_t width = 0;
};

// transformers smart_resize(height, width, patch_size=unit,
// max_tokens): the integer grid of `unit` pixels closest to the aspect ratio
// with at most max_tokens cells, ties broken in CPython's set iteration
// order, as the reference's min() over a set does.
TargetSize SmartResize(std::size_t height, std::size_t width, std::size_t unit,
                       std::size_t max_tokens);

// torch uint8 antialiased Lanczos-3 resize (torchvision resize with
// InterpolationMode.LANCZOS, antialias=True, CPU): width pass, then height
// pass, int16 coefficients, uint8 intermediate. Same size: a copy.
std::vector<std::uint8_t> ResizeLanczos(const RgbView& image,
                                        std::size_t height, std::size_t width);

struct PreparedImage {
  std::size_t source_height = 0, source_width = 0;
  std::size_t target_height = 0, target_width = 0;
  std::size_t grid_h = 0, grid_w = 0;  // patches (image_grid_thw = [1, h, w])
  std::size_t patch_dim = 0;           // 3 * temporal * patch^2 = 1176
  // pixel_values [grid_h * grid_w][patch_dim], raster patch order, each row
  // laid out [temporal][channel][y][x] (the temporal copies are equal).
  std::vector<float> pixel_values;

  std::size_t patches() const { return grid_h * grid_w; }
  // <|patch|> placeholders this image takes in the prompt.
  std::size_t image_tokens(std::size_t merge = 2) const {
    return patches() / (merge * merge);
  }
};

// Everything after decoding: size rule, resize, rescale and normalise, patch.
PreparedImage PrepareImage(const RgbView& image,
                           const ImageProcessorConfig& config = {});

// Decodes PNG, JPEG or WebP through Gufo's public image header
// (gufo::core::DecodeImage: RGB8, alpha dropped, EXIF orientation applied)
// and prepares it.
PreparedImage PrepareEncodedImage(std::span<const std::uint8_t> encoded,
                                  const ImageProcessorConfig& config = {});

}  // namespace muse_glimmer::vision
