// Adapted and modified from mecattaf/hy-memory-gufo-extension 8f420cae
// (src/hymemory/tensor.hpp, Apache-2.0; own work of the same author, MIT
// here). Changes: namespace; a location type for header-only discovery.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/safetensors.hpp>
#include <span>
#include <string_view>
#include <vector>

namespace muse_glimmer {

// Borrowed immutable payload for consumers that map a file themselves.
struct TensorView {
  gufo::safetensors::Dtype dtype{};
  std::vector<std::uint64_t> shape;
  std::span<const std::byte> bytes;
};

// A missing name throws; dimensions and types are checked by each consumer.
using TensorLookup = std::function<TensorView(std::string_view)>;

}  // namespace muse_glimmer
