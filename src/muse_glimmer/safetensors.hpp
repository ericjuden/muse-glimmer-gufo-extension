// Adapted and modified from mecattaf/hy-memory-gufo-extension 8f420cae
// (src/hymemory/model_files.cpp shard parsing, Apache-2.0; own work of the
// same author, MIT here). Changes: only the header is read, never a mapping
// of the whole shard, so a 50 GB shard costs one small read at discovery.
#pragma once

#include <cstdint>
#include <filesystem>
#include <gufo/ext/safetensors.hpp>
#include <span>

namespace muse_glimmer {

struct ShardHeader {
  std::uint64_t file_size = 0;
  gufo::safetensors::Header header;
};

// Validates a raw JSON header (the bytes after the 8-byte length prefix) of a
// file of `file_size` bytes: tiling, extents, dtypes and dimensions as Gufo's
// reader defines them. Throws gufo::safetensors::Error.
ShardHeader ParseShardHeader(std::span<const std::byte> header_bytes,
                             std::uint64_t file_size);

// Reads the length prefix and the header of a shard from disk and validates
// it against the file's size. Tensor bytes are not read.
ShardHeader ReadShardHeader(const std::filesystem::path& path);

// Absolute file offset of the first byte of a tensor.
inline std::uint64_t FileOffset(const ShardHeader& shard,
                                const gufo::safetensors::Tensor& tensor) {
  return shard.header.payload_offset + tensor.begin;
}

}  // namespace muse_glimmer
