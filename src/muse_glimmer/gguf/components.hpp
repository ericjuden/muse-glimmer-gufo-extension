// Component discovery for the GGUF provider (muse_glimmer_gguf). Own work
// (MIT). HIP-free: the runner, the tests and the probe use it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace muse_glimmer::gguf {

inline constexpr const char* kMainArchitecture = "muse-glimmer";
inline constexpr const char* kDrafterArchitecture = "dflash";
inline constexpr const char* kProjectorArchitecture = "clip";
inline constexpr const char* kProjectorType = "muse-glimmer";
inline constexpr const char* kProjectorType15 = "muse-glimmer-1.5";
inline constexpr const char* kModelId15 = "muse-glimmer-1.5-30b-int4-q4-k";
inline constexpr const char* kModelId15UD = "muse-glimmer-1.5-30b-ud-q4-k-xl";
inline constexpr const char* kModelId15Q8 = "muse-glimmer-1.5-30b-q8-0";
inline constexpr std::size_t kContext15 = 1048576;
// Model ids of the two released unsloth files (extension.json); the id a file
// is served under follows from its tensor types (ModelIdFor), not from its
// name or from a fixed choice. UD-Q5_K_XL is not released: a file of that
// kind is served under the neutral id.
inline constexpr const char* kModelIdQ4 = "muse-glimmer-30b-ud-q4-k-xl";
inline constexpr const char* kModelIdQ6 = "muse-glimmer-30b-ud-q6-k-xl";
inline constexpr const char* kModelIdOther = "muse-glimmer-30b-gguf";

// "Q4_K 410, Q5_K 8" style census input: how many tensors of each K-quant type
// the file holds. UD-Q4_K_XL holds Q4_K (and Q5_K), UD-Q5_K_XL holds Q5_K and
// Q6_K without Q4_K, UD-Q6_K_XL holds Q6_K without Q4_K or Q5_K.
struct QuantCensus {
  std::size_t q4_k = 0;
  std::size_t q5_k = 0;
  std::size_t q6_k = 0;
  std::size_t q8_0 = 0;
};
const char* ModelIdFor(const QuantCensus& census);
const char* ModelIdFor15(const QuantCensus& census, std::size_t tensors,
                         std::string_view name);

// What the main file's header says; no tensor data is read.
struct ModelInfo {
  std::filesystem::path path;
  std::uint64_t tensor_bytes = 0;  // sum of the tensors' stored sizes
  std::size_t tensor_count = 0;
  QuantCensus census;
  std::string model_id;
  std::size_t vocabulary = 0;          // tokenizer.ggml.tokens
  std::size_t context_length = 0;      // muse-glimmer.context_length
  std::string chat_template;           // tokenizer.chat_template
  std::int32_t bos_id = 0;             // tokenizer.ggml.bos_token_id
  std::vector<std::int32_t> stop_ids;  // eos and eot, ascending, unique
};

struct Components {
  ModelInfo model;
  std::optional<std::filesystem::path> dflash;
  std::optional<std::filesystem::path> mmproj;
  std::filesystem::path
      tokenizer_dir;  // holds tokenizer.json and tokenizer_config.json
  std::uint64_t dflash_bytes = 0;  // 0 without a drafter
};

// Explicit paths from --muse-dflash, --muse-mmproj, --muse-tokenizer.
struct ComponentRequest {
  std::string model_path;  // --model: the main .gguf or its directory
  std::optional<std::string> dflash;
  std::optional<std::string> mmproj;
  std::optional<std::string> tokenizer;
  bool discover_dflash = true;  // false skips explicit and bundled drafters
};

// What a GGUF file is, from its header alone.
enum class FileKind : std::uint8_t { kOther, kMain, kDrafter, kProjector };
struct FileHeader {
  FileKind kind = FileKind::kOther;
  bool projector15 = false;
  std::string architecture;  // general.architecture, empty if unreadable
};
FileHeader ReadHeader(const std::filesystem::path& file);

// Host probes. A directory holds a muse-glimmer main file; a reader is the
// main file itself.
bool ProbeDirectory(std::string_view directory);
bool IsMainArchitecture(std::string_view architecture);

// Resolves the main file and the components. Explicit paths win. Look for
// tokenizer files beside the main GGUF, then in Gufo's tokenizer/ directory.
// The Q8 drafter can also live in the published dflash/ subdirectory. Throws
// std::invalid_argument with a message naming the file or option at fault.
// A missing drafter or projector is not an error unless it was given
// explicitly.
Components Discover(const ComponentRequest& request);

// Reads the main file's header (throws std::invalid_argument).
ModelInfo ReadModelInfo(const std::filesystem::path& file);

}  // namespace muse_glimmer::gguf
