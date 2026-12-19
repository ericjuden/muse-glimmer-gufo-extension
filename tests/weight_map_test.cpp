// Own work (MIT); the loader fixture style follows
// mecattaf/hy-memory-gufo-extension 8f420cae tests/model_contract_test.cpp
// (Apache-2.0, same author). Checks the 1,436-tensor map against the committed
// index and shard headers; with --real <dir> against a model directory.
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/model_files.hpp"

namespace {
namespace j = gufo::json;
namespace fs = std::filesystem;
using muse_glimmer::Role;

constexpr std::uint64_t kShard1Size = 49950112952ULL;
constexpr std::uint64_t kShard2Size = 9603322320ULL;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string Slurp(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  return {std::istreambuf_iterator<char>(input), {}};
}

template<typename Callable>
bool Refuses(Callable&& call) {
  try {
    call();
    return false;
  } catch (const std::invalid_argument&) {
    return true;
  } catch (const std::runtime_error&) {
    return true;
  }
}

muse_glimmer::ShardHeader LoadHeader(const fs::path& fixtures, int shard) {
  const auto name = "model-0000" + std::to_string(shard) + "-of-00002";
  const auto text = Slurp(fixtures / "shard-headers" / (name + ".header.json"));
  return muse_glimmer::ParseShardHeader(
      std::as_bytes(std::span(text.data(), text.size())),
      shard == 1 ? kShard1Size : kShard2Size);
}

struct TemporaryDirectory {
  fs::path path =
      fs::temp_directory_path() /
      ("muse-glimmer-weight-map-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  TemporaryDirectory() {
    if (!fs::create_directory(path))
      throw std::runtime_error("cannot create fixture directory");
  }
  ~TemporaryDirectory() {
    std::error_code ignore;
    fs::remove_all(path, ignore);
  }
};

// A shard file with the real header and a sparse payload of the real size.
bool WriteSparseShard(const fs::path& path, const fs::path& header_file,
                      std::uint64_t size) {
  const auto header = Slurp(header_file);
  {
    std::ofstream output(path, std::ios::binary);
    std::array<char, 8> length{};
    for (std::size_t i = 0; i < 8; ++i)
      length[i] =
          static_cast<char>((std::uint64_t(header.size()) >> (8 * i)) & 255U);
    output.write(length.data(), 8);
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!output)
      return false;
  }
  std::error_code error;
  fs::resize_file(path, size, error);
  return !error;
}

void Inventory(const muse_glimmer::Config& config) {
  const auto expected = muse_glimmer::ExpectedTensors(config);
  Require(expected.size() == 1436, "inventory is not 1,436 tensors");
  std::size_t text = 0, vision = 0, adapter = 0;
  std::set<std::string> names;
  for (const auto& spec : expected) {
    Require(names.insert(spec.name).second, "duplicate name " + spec.name);
    if (spec.role == Role::kAdapterFc1 || spec.role == Role::kAdapterFc2 ||
        spec.role == Role::kVisionProjection)
      ++adapter;
    else if (muse_glimmer::IsVision(spec.role))
      ++vision;
    else
      ++text;
    Require(spec.layer < 0 || muse_glimmer::IsPerLayer(spec.role),
            "layer on a global tensor");
    Require(muse_glimmer::TensorName(spec.role, spec.layer) == spec.name,
            "name round trip " + spec.name);
  }
  Require(text == 627 && vision == 806 && adapter == 3,
          "inventory split " + std::to_string(text) + "/" +
              std::to_string(vision) + "/" + std::to_string(adapter));
}

void Offline(const fs::path& fixtures) {
  const auto config = muse_glimmer::ReadConfig(fixtures);
  Inventory(config);

  const auto index_text = Slurp(fixtures / "model.safetensors.index.json");
  const auto index = muse_glimmer::ParseIndex(j::parse(index_text), config);
  Require(index.shards.size() == 2 &&
              index.shards[0] == "model-00001-of-00002.safetensors" &&
              index.shards[1] == "model-00002-of-00002.safetensors",
          "shard names");
  Require(index.shard_of.size() == 1436, "index size");
  Require(index.total_parameters == 29776626688ULL &&
              index.total_size == 59553253376ULL,
          "index totals");

  // The 1.5 index omits total_parameters. Preserve the 1.0 check and
  // independently derive the count from the same shapes for 1.5.
  auto v15 = config;
  v15.text.max_positions = muse_glimmer::TextConfig::kV15MaxPositions;
  auto omitted = index_text;
  const std::string count = R"("total_parameters": 29776626688,)";
  omitted.erase(omitted.find(count), count.size());
  Require(Refuses([&] {
            (void)muse_glimmer::ParseIndex(j::parse(omitted), config);
          }),
          "missing 1.0 parameter count accepted");
  const auto index15 = muse_glimmer::ParseIndex(j::parse(omitted), v15);
  Require(index15.total_size == index.total_size &&
              index15.total_parameters == index.total_parameters,
          "1.5 index totals");
  auto wrong = index_text;
  wrong.replace(wrong.find("29776626688"), 11, "29776626689");
  Require(
      Refuses([&] { (void)muse_glimmer::ParseIndex(j::parse(wrong), v15); }),
      "invalid 1.5 parameter count accepted");

  // The real headers agree with the inventory, tensor by tensor.
  auto first = LoadHeader(fixtures, 1);
  auto second = LoadHeader(fixtures, 2);
  muse_glimmer::CheckShardHeader(config, index, 0, first);
  muse_glimmer::CheckShardHeader(config, index, 1, second);
  Require(first.header.tensors.size() + second.header.tensors.size() == 1436,
          "header tensor counts");
  std::uint64_t bytes = 0;
  for (const auto* shard : {&first, &second})
    for (const auto& tensor : shard->header.tensors)
      bytes += tensor.end - tensor.begin;
  Require(bytes == index.total_size, "payload bytes differ from index total");

  // Header mutations are refused.
  auto mutated = [&](auto&& edit) {
    auto copy = first;
    edit(copy);
    return Refuses(
        [&] { muse_glimmer::CheckShardHeader(config, index, 0, copy); });
  };
  Require(mutated([](auto& h) { h.header.tensors[0].shape.back() += 1; }),
          "wrong shape accepted");
  Require(mutated([](auto& h) {
            h.header.tensors[0].dtype = gufo::safetensors::Dtype::kF16;
          }),
          "wrong dtype accepted");
  Require(mutated([](auto& h) { h.header.tensors.pop_back(); }),
          "missing tensor accepted");
  Require(
      mutated([](auto& h) { h.header.tensors[1].name = "model.extra.weight"; }),
      "unexpected tensor accepted");
  Require(
      mutated([](auto& h) { h.header.tensors.push_back(h.header.tensors[0]); }),
      "duplicate tensor accepted");
  Require(mutated([](auto& h) { h.header.tensors[0].end -= 2; }),
          "wrong byte length accepted");
  Require(
      Refuses([&] { muse_glimmer::CheckShardHeader(config, index, 1, first); }),
      "shard 1 header accepted as shard 2");
  Require(
      Refuses([&] { muse_glimmer::CheckShardHeader(config, index, 2, first); }),
      "out-of-range shard accepted");

  // Index mutations are refused.
  auto index_with = [&](const std::string& from, const std::string& to) {
    auto text = index_text;
    const auto at = text.find(from);
    Require(at != std::string::npos, "index mutation target missing: " + from);
    text.replace(at, from.size(), to);
    return Refuses(
        [&] { (void)muse_glimmer::ParseIndex(j::parse(text), config); });
  };
  Require(index_with("\"lm_head.weight\"", "\"lm_head.weightx\""),
          "renamed tensor accepted");
  Require(index_with("\"model-00002-of-00002.safetensors\"",
                     "\"../x.safetensors\""),
          "traversal shard accepted");
  Require(
      index_with("\"model-00002-of-00002.safetensors\"", "\"x/y.safetensors\""),
      "nested shard accepted");
  Require(index_with("\"model-00002-of-00002.safetensors\"", "\"model.bin\""),
          "non-safetensors shard accepted");
  Require(index_with("59553253376", "59553253377"),
          "wrong total size accepted");
  Require(index_with("29776626688", "29776626689"),
          "wrong total parameters accepted");
  Require(index_with("\"weight_map\"", "\"weights\""),
          "missing weight_map accepted");
  Require(Refuses([&] {
            (void)muse_glimmer::ParseIndex(j::parse("{\"weight_map\":{}}"),
                                           config);
          }),
          "empty index accepted");

  // Directory discovery on sparse copies of the real shards (headers only).
  TemporaryDirectory directory;
  for (const char* name : {"config.json", "generation_config.json",
                           "model.safetensors.index.json"})
    fs::copy_file(fixtures / name, directory.path / name);
  const bool wrote =
      WriteSparseShard(
          directory.path / index.shards[0],
          fixtures / "shard-headers/model-00001-of-00002.header.json",
          kShard1Size) &&
      WriteSparseShard(
          directory.path / index.shards[1],
          fixtures / "shard-headers/model-00002-of-00002.header.json",
          kShard2Size);
  if (!wrote) {
    std::cout
        << "sparse shard fixture unavailable here; directory checks skipped\n";
    return;
  }
  {
    muse_glimmer::ModelFiles files(directory.path);
    Require(files.tensor_count() == 1436, "ModelFiles tensor count");
    Require(files.total_tensor_bytes() == index.total_size,
            "ModelFiles tensor bytes");
    Require(files.shard_paths().size() == 2, "ModelFiles shards");
    const auto& q = files.Find(Role::kQProj, 3);
    Require(
        q.shape == std::vector<std::uint64_t>{4096, 6656} &&
            q.bytes == 4096ULL * 6656 * 2 &&
            files.Find("model.language_model.layers.3.self_attn.q_proj.weight")
                    .offset == q.offset,
        "q_proj of layer 3");
    Require(files.Find(Role::kLmHead).shard == 1 &&
                files.Find(Role::kEmbedTokens).shard == 0 &&
                files.Find(Role::kFinalNorm).shard == 1,
            "shard assignment of head, embedding and final norm");
    // Offsets are absolute and agree with the independent header parse.
    for (const auto& tensor : first.header.tensors)
      Require(files.Find(tensor.name).offset ==
                  first.header.payload_offset + tensor.begin,
              "offset of " + tensor.name);
    Require(files.generation().eos.size() == 2, "generation config loaded");
    Require(!files.Contains("model.nothing") &&
                Refuses([&] { (void)files.Find("model.nothing"); }),
            "missing tensor lookup");
  }
  fs::resize_file(directory.path / index.shards[1], kShard2Size - 1);
  Require(Refuses([&] { muse_glimmer::ModelFiles files(directory.path); }),
          "truncated shard accepted");
  fs::remove(directory.path / index.shards[1]);
  Require(Refuses([&] { muse_glimmer::ModelFiles files(directory.path); }),
          "missing shard accepted");
  fs::remove(directory.path / "model.safetensors.index.json");
  Require(Refuses([&] { muse_glimmer::ModelFiles files(directory.path); }),
          "missing index accepted");
}

// The real model directory: shard headers on disk against the inventory.
int Real(const fs::path& directory) {
  muse_glimmer::ModelFiles files(directory);
  Require(files.tensor_count() == 1436, "real tensor count");
  Require(files.total_tensor_bytes() == 59553253376ULL, "real tensor bytes");
  Require(files.Find(Role::kEmbedTokens).bytes == 202048ULL * 6656 * 2,
          "real embedding bytes");
  std::cout << "muse_glimmer.weight_map real ok: " << files.tensor_count()
            << " tensors, " << files.total_tensor_bytes() << " bytes in "
            << files.shard_paths().size() << " shards\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) try {
  Require(argc >= 2, "usage: weight_map_test <fixtures-dir> | --real [dir]");
  if (std::strcmp(argv[1], "--real") == 0) {
    // Test-only: the model directory comes from the environment.
    const char* model =
        argc > 2 ? argv[2] : std::getenv("GUFO_MUSE_GLIMMER_MODEL");
    if (!model || !*model) {
      std::cout
          << "GUFO_MUSE_GLIMMER_MODEL not set; skipping the real-shard check\n";
      return 77;
    }
    return Real(model);
  }
  Offline(argv[1]);
  std::cout << "muse_glimmer.weight_map ok: 1,436 tensors map completely\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << "\n";
  return 1;
}
