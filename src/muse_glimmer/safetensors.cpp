// Adapted and modified from mecattaf/hy-memory-gufo-extension 8f420cae
// (Apache-2.0; own work of the same author, MIT here). See safetensors.hpp.
#include "safetensors.hpp"

#include <array>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace muse_glimmer {

ShardHeader ParseShardHeader(std::span<const std::byte> header_bytes,
                             std::uint64_t file_size) {
  ShardHeader result;
  result.file_size = file_size;
  result.header = gufo::safetensors::ParseHeader(header_bytes, file_size);
  return result;
}

ShardHeader ReadShardHeader(const std::filesystem::path& path) {
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error)
    throw std::runtime_error("cannot stat " + path.string());
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  std::array<std::byte, gufo::safetensors::kLengthBytes> prefix{};
  input.read(reinterpret_cast<char*>(prefix.data()), prefix.size());
  if (static_cast<std::size_t>(input.gcount()) != prefix.size())
    throw std::runtime_error("short safetensors file " + path.string());
  const auto length = gufo::safetensors::HeaderLength(prefix, size);
  std::vector<std::byte> header(static_cast<std::size_t>(length));
  input.read(reinterpret_cast<char*>(header.data()),
             static_cast<std::streamsize>(header.size()));
  if (static_cast<std::uint64_t>(input.gcount()) != length)
    throw std::runtime_error("short safetensors header " + path.string());
  return ParseShardHeader(header, size);
}

}  // namespace muse_glimmer
