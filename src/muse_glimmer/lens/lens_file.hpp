// SPDX-License-Identifier: MIT
// The Jacobian-lens file of eyes-ml/Muse-Glimmer-30B_jacobian-lens: a torch
// archive (`torch.save` of {"J", "n_prompts", "source_layers", "d_model"}),
// read without torch and without executing anything. Open() parses the zip
// directory and data.pkl and maps the file; it reads no matrix data, so it
// costs milliseconds on the 4.5 GB real file.
//
// "J" is either a dict {layer: (d, d) float16 tensor} (the real file) or one
// stacked (n, d, d) float16 tensor whose slice i belongs to source_layers[i].
// Every matrix must be contiguous, offset 0, row-major: row i of J_l is the
// target coordinate i, so y = J_l h (docs/LENS.md).
//
// Reader code: muse_glimmer/lens/pt_reader.* (see its header for the donor).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace muse_glimmer::lens {

class PtArchive;

enum class JLayout : std::uint8_t {
  kDict,     // "J" is a dict of matrices (the real file)
  kStacked,  // "J" is one (n, d, d) tensor
};

// One source layer's matrix: where its bytes are in the file.
struct LayerMatrix {
  std::uint32_t layer = 0;
  std::string dtype;                 // "float16"
  std::vector<std::uint64_t> shape;  // {d_model, d_model}
  std::string entry;                 // archive entry holding the bytes
  std::uint64_t file_offset = 0;     // absolute offset of the first byte
  std::uint64_t bytes = 0;           // d_model * d_model * 2
};

class LensFile {
public:
  // Opens `path`. `expected_d_model` (0 = any) must equal the file's d_model.
  // Throws std::runtime_error with a precise message for anything that is not
  // exactly the expected format.
  static LensFile Open(const std::string& path,
                       std::size_t expected_d_model = 0);

  std::size_t d_model() const { return d_model_; }
  std::size_t n_prompts() const { return n_prompts_; }
  const std::vector<std::uint32_t>& source_layers() const {
    return source_layers_;
  }
  JLayout layout() const { return layout_; }
  const std::vector<LayerMatrix>& matrices() const { return matrices_; }
  std::uint64_t file_size() const { return file_size_; }
  bool Has(std::uint32_t layer) const;
  // d_model * d_model binary16 values of `layer`, row-major, inside the file
  // mapping (valid while this object or a copy lives). Throws
  // std::out_of_range for a layer the lens does not hold.
  std::span<const std::uint16_t> J(std::uint32_t layer) const;

private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
  std::size_t d_model_ = 0;
  std::size_t n_prompts_ = 0;
  std::vector<std::uint32_t> source_layers_;
  std::vector<LayerMatrix> matrices_;
  JLayout layout_ = JLayout::kDict;
  std::uint64_t file_size_ = 0;
};

// The file a lens directory or path names: a regular file is returned as is; a
// directory must hold exactly one `*.pt` file.
std::string ResolveLensPath(const std::string& directory_or_file);

}  // namespace muse_glimmer::lens
