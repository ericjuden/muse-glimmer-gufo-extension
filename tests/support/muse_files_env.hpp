// Test-only (own work, MIT): where a test finds the real GGUF files.
//
//   GUFO_MUSE_GLIMMER_GGUF_FILE   the main GGUF (UD-Q4_K_XL, UD-Q5_K_XL or UD-Q6_K_XL)
//   GUFO_MUSE_GLIMMER_DFLASH      the drafter GGUF (dflash-kquant.gguf)
//   GUFO_MUSE_GLIMMER_MMPROJ      the projector GGUF (mmproj-kquant.gguf)
//   GUFO_MUSE_GLIMMER_GGUF        the 0.3.0 variable, still honoured: a directory
//                                 holding the three files
//
// A file variable wins over the directory. Without a drafter or projector
// variable, the drafter and projector are looked up in the directory variable,
// then beside the main file. Nothing is written or linked under any of these.
#pragma once

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

namespace muse_test {

inline std::optional<std::filesystem::path> EnvPath(const char* name) {
  const char* value = std::getenv(name);
  if (!value || !*value)
    return std::nullopt;
  return std::filesystem::path(value);
}

inline std::optional<std::filesystem::path> DirectoryVariable() {
  return EnvPath("GUFO_MUSE_GLIMMER_GGUF");
}

// The main file when GUFO_MUSE_GLIMMER_GGUF_FILE names it; callers fall back
// to FindMainGguf(DirectoryVariable()) when this is empty.
inline std::optional<std::filesystem::path> MainFileVariable() {
  return EnvPath("GUFO_MUSE_GLIMMER_GGUF_FILE");
}

inline bool AnyMainConfigured() {
  return MainFileVariable() || DirectoryVariable();
}

inline std::optional<std::filesystem::path> Companion(
    const char* variable, const char* file_name,
    const std::optional<std::filesystem::path>& main_file) {
  namespace fs = std::filesystem;
  if (const auto given = EnvPath(variable))
    return given;
  if (const auto directory = DirectoryVariable())
    if (fs::exists(*directory / file_name))
      return *directory / file_name;
  if (main_file && fs::exists(main_file->parent_path() / file_name))
    return main_file->parent_path() / file_name;
  return std::nullopt;
}

inline std::optional<std::filesystem::path> DflashFile(
    const std::optional<std::filesystem::path>& main_file = std::nullopt) {
  return Companion("GUFO_MUSE_GLIMMER_DFLASH", "dflash-kquant.gguf",
                   main_file ? main_file : MainFileVariable());
}

inline std::optional<std::filesystem::path> MmprojFile(
    const std::optional<std::filesystem::path>& main_file = std::nullopt) {
  return Companion("GUFO_MUSE_GLIMMER_MMPROJ", "mmproj-kquant.gguf",
                   main_file ? main_file : MainFileVariable());
}

}  // namespace muse_test
