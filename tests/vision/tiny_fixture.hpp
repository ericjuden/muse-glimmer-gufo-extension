// The tiny random vision fixture (tests/fixtures/tiny/vision_*, made by
// tools/reference/make_tiny_vision.py): geometry and capture readers. Own
// work (MIT). Test-only.
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "muse_glimmer/vision/geometry.hpp"
#include "muse_glimmer/vision/weights.hpp"
#include "test_support.hpp"

namespace muse_glimmer::vision::test {

struct TinyFixture {
  VisionGeometry geometry;
  std::vector<std::pair<std::string, std::pair<std::size_t, std::size_t>>>
      cases;
};

inline TinyFixture LoadTinyFixture(const std::filesystem::path& dir) {
  const auto meta = gufo::json::parse(ReadText(dir / "vision_config.json"));
  const auto* g = meta.find("geometry");
  if (!g || !g->is_object())
    throw std::runtime_error("vision_config.json: no geometry");
  TinyFixture f;
  auto& v = f.geometry;
  v.layers = g->member_size("layers");
  v.hidden = g->member_size("hidden");
  v.heads = g->member_size("heads");
  v.mlp = g->member_size("mlp");
  v.patch = g->member_size("patch");
  v.temporal_patch = g->member_size("temporal_patch");
  v.merge = g->member_size("merge");
  v.pos_side = g->member_size("pos_side");
  v.out_hidden = g->member_size("out_hidden");
  v.projector = g->member_size("projector");
  v.text_hidden = g->member_size("text_hidden");
  v.layer_norm_eps = g->member_double("layer_norm_eps");
  v.rope_theta = g->member_double("rope_theta");
  v.feature_norm_eps = g->member_double("feature_norm_eps");
  v.full_layer.clear();
  if (const auto* full = g->find("full_layer"); full && full->is_array())
    for (const auto& item : full->items())
      v.full_layer.push_back(item.as_bool());
  ValidateGeometry(v);
  const auto* cases = meta.find("cases");
  if (!cases || !cases->is_object())
    throw std::runtime_error("vision_config.json: no cases");
  for (const auto& [name, grid] : cases->members()) {
    if (!grid.is_array() || grid.size() != 2)
      throw std::runtime_error("vision_config.json: bad case " + name);
    f.cases.push_back(
        {name, {grid.items()[0].as_size(), grid.items()[1].as_size()}});
  }
  return f;
}

// An int64 tensor as values.
inline std::vector<std::int64_t> ReadInt64(const TensorRecord& record) {
  if (record.dtype != gufo::safetensors::Dtype::kI64 || record.bytes % 8 != 0)
    throw std::runtime_error("expected an I64 tensor");
  std::vector<std::int64_t> out(static_cast<std::size_t>(record.bytes / 8));
  ReadRecordChunks(
      record, [&](std::uint64_t offset, std::span<const std::byte> bytes) {
        std::memcpy(reinterpret_cast<std::byte*>(out.data()) + offset,
                    bytes.data(), bytes.size());
      });
  return out;
}

// grid tensors hold [1, h, w] (possibly as [1, 3]).
inline std::pair<std::size_t, std::size_t> ReadGrid(
    const TensorRecord& record) {
  const auto values = ReadInt64(record);
  if (values.size() != 3 || values[0] != 1 || values[1] <= 0 || values[2] <= 0)
    throw std::runtime_error("expected a grid [1, h, w]");
  return {static_cast<std::size_t>(values[1]),
          static_cast<std::size_t>(values[2])};
}

}  // namespace muse_glimmer::vision::test
