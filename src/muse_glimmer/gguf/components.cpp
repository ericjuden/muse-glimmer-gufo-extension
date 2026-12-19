// Own work (MIT).
#include "muse_glimmer/gguf/components.hpp"

#include <algorithm>
#include <cctype>
#include <gufo/ext/gguf_reader.hpp>
#include <stdexcept>
#include <system_error>

namespace muse_glimmer::gguf {
namespace fs = std::filesystem;
namespace {

std::unique_ptr<gufo::core::GgufReader> Open(const fs::path& file,
                                             std::string* error) {
  return gufo::core::GgufReader::OpenFile(file, error);
}

bool HasGgufSuffix(const fs::path& path) {
  auto ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return ext == ".gguf";
}

std::vector<fs::path> GgufFilesIn(const fs::path& directory) {
  std::vector<fs::path> files;
  std::error_code ec;
  for (fs::directory_iterator it(directory, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code type_ec;
    if (it->is_regular_file(type_ec) && HasGgufSuffix(it->path()))
      files.push_back(it->path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

FileHeader KindOf(const gufo::core::GgufReader& reader) {
  FileHeader header;
  header.architecture = std::string(
      reader.GetMetadataString("general.architecture").value_or(""));
  if (header.architecture == kMainArchitecture)
    header.kind = FileKind::kMain;
  else if (header.architecture == kDrafterArchitecture)
    header.kind = FileKind::kDrafter;
  else if (header.architecture == kProjectorArchitecture) {
    const auto type =
        reader.GetMetadataString("clip.vision.projector_type")
            .value_or(
                reader.GetMetadataString("clip.projector_type").value_or(""));
    header.projector15 = type == kProjectorType15;
    if (header.projector15 || type == kProjectorType)
      header.kind = FileKind::kProjector;
  }
  return header;
}

const char* Describe(FileKind kind) {
  switch (kind) {
    case FileKind::kMain:
      return "the muse-glimmer model";
    case FileKind::kDrafter:
      return "a DFlash drafter";
    case FileKind::kProjector:
      return "a muse-glimmer vision projector";
    case FileKind::kOther:
      break;
  }
  return "another GGUF";
}

// An explicit component path: a file whose header must be of `kind`.
fs::path RequireFile(const std::string& value, FileKind kind,
                     const char* option) {
  const fs::path path(value);
  std::error_code ec;
  if (!fs::is_regular_file(path, ec))
    throw std::invalid_argument(std::string(option) + " " + value +
                                " is not a file");
  const auto header = ReadHeader(path);
  if (header.kind != kind)
    throw std::invalid_argument(
        std::string(option) + " " + value + " is not " + Describe(kind) +
        (header.architecture.empty()
             ? " (it is not a readable GGUF)"
             : " (GGUF architecture '" + header.architecture + "')"));
  return path;
}

// The one file of `kind` beside the main file, if any.
std::optional<fs::path> FindBeside(const fs::path& directory, FileKind kind,
                                   const fs::path& main) {
  std::vector<fs::path> found;
  for (const auto& file : GgufFilesIn(directory))
    if (file != main && ReadHeader(file).kind == kind)
      found.push_back(file);
  if (found.size() > 1) {
    std::string names;
    for (const auto& file : found)
      names += (names.empty() ? "" : ", ") + file.filename().string();
    throw std::invalid_argument(std::string("more than one GGUF in ") +
                                directory.string() + " is " + Describe(kind) +
                                " (" + names + "); name one with its option");
  }
  if (found.empty())
    return std::nullopt;
  return found.front();
}

bool HasTokenizerFiles(const fs::path& directory) {
  std::error_code ec;
  return fs::is_regular_file(directory / "tokenizer.json", ec) &&
         fs::is_regular_file(directory / "tokenizer_config.json", ec);
}

fs::path ResolveTokenizer(const std::optional<std::string>& option,
                          const fs::path& beside) {
  if (option) {
    fs::path path(*option);
    std::error_code ec;
    if (fs::is_regular_file(path, ec))
      path = path.parent_path();
    if (!HasTokenizerFiles(path))
      throw std::invalid_argument(
          "--muse-tokenizer " + *option +
          " does not hold tokenizer.json and tokenizer_config.json");
    return path;
  }
  if (!HasTokenizerFiles(beside))
    throw std::invalid_argument(
        "tokenizer.json and tokenizer_config.json are not beside the model "
        "in " +
        beside.string() +
        "; give the directory that holds them with --muse-tokenizer "
        "(gufo model install places it)");
  return beside;
}

}  // namespace

FileHeader ReadHeader(const fs::path& file) {
  std::string error;
  const auto reader = Open(file, &error);
  if (!reader)
    return {};
  return KindOf(*reader);
}

bool IsMainArchitecture(std::string_view architecture) {
  return architecture == kMainArchitecture;
}

bool ProbeDirectory(std::string_view directory) {
  std::error_code ec;
  const fs::path path{std::string(directory)};
  if (!fs::is_directory(path, ec))
    return false;
  for (const auto& file : GgufFilesIn(path))
    if (ReadHeader(file).kind == FileKind::kMain)
      return true;
  return false;
}

const char* ModelIdFor(const QuantCensus& census) {
  if (census.q4_k) return kModelIdQ4;
  if (census.q5_k) return kModelIdOther;  // UD-Q5_K_XL: not released
  if (census.q6_k) return kModelIdQ6;
  return kModelIdOther;
}

ModelInfo ReadModelInfo(const fs::path& file) {
  std::string error;
  const auto reader = Open(file, &error);
  if (!reader)
    throw std::invalid_argument(file.string() +
                                " is not a readable GGUF: " + error);
  if (KindOf(*reader).kind != FileKind::kMain)
    throw std::invalid_argument(
        file.string() + " is not " + Describe(FileKind::kMain) +
        " (GGUF architecture '" +
        std::string(
            reader->GetMetadataString("general.architecture").value_or("")) +
        "')");
  ModelInfo info;
  info.path = file;
  for (const auto& tensor : reader->GetTensors()) {
    info.tensor_bytes += tensor.size_bytes;
    switch (static_cast<std::uint32_t>(tensor.type)) {
      case 12:
        ++info.census.q4_k;
        break;
      case 13:
        ++info.census.q5_k;
        break;
      case 14:
        ++info.census.q6_k;
        break;
      default:
        break;
    }
  }
  info.tensor_count = reader->GetTensors().size();
  info.vocabulary =
      reader->GetMetadataStringArray("tokenizer.ggml.tokens").size();
  info.context_length = static_cast<std::size_t>(
      reader->GetMetadataUint64("muse-glimmer.context_length").value_or(0));
  // 1.5 has the same architecture key as 1.0. Only Meta's uniform
  // Q4_K layout gets the released id, never a mixed third-party quant.
  if (info.context_length == kContext15) {
    info.model_id = info.census.q4_k == 418 && info.tensor_count == 731
                        ? kModelId15
                        : kModelIdOther;
  } else {
    info.model_id = ModelIdFor(info.census);
  }
  const auto bos = reader->GetMetadataUint32("tokenizer.ggml.bos_token_id");
  const auto eos = reader->GetMetadataUint32("tokenizer.ggml.eos_token_id");
  const auto eot = reader->GetMetadataUint32("tokenizer.ggml.eot_token_id");
  const auto tmpl = reader->GetMetadataString("tokenizer.chat_template");
  if (info.vocabulary == 0)
    throw std::invalid_argument(file.string() +
                                " has no tokenizer.ggml.tokens");
  if (!bos)
    throw std::invalid_argument(file.string() +
                                " has no tokenizer.ggml.bos_token_id");
  if (!eos && !eot)
    throw std::invalid_argument(
        file.string() + " has no tokenizer.ggml.eos_token_id or eot_token_id");
  if (!tmpl || tmpl->empty())
    throw std::invalid_argument(file.string() +
                                " has no tokenizer.chat_template");
  info.bos_id = static_cast<std::int32_t>(*bos);
  for (const auto id : {eos, eot})
    if (id && std::find(info.stop_ids.begin(), info.stop_ids.end(),
                        static_cast<std::int32_t>(*id)) == info.stop_ids.end())
      info.stop_ids.push_back(static_cast<std::int32_t>(*id));
  std::sort(info.stop_ids.begin(), info.stop_ids.end());
  for (const auto id : info.stop_ids)
    if (static_cast<std::size_t>(id) >= info.vocabulary)
      throw std::invalid_argument(file.string() +
                                  " has a stop id outside its vocabulary");
  if (static_cast<std::size_t>(info.bos_id) >= info.vocabulary)
    throw std::invalid_argument(file.string() +
                                " has a BOS id outside its vocabulary");
  info.chat_template = std::string(*tmpl);
  return info;
}

Components Discover(const ComponentRequest& request) {
  if (request.model_path.empty())
    throw std::invalid_argument("--model is required");
  const fs::path given(request.model_path);
  std::error_code ec;
  fs::path main;
  fs::path directory;
  if (fs::is_directory(given, ec)) {
    directory = given;
    std::vector<fs::path> mains;
    for (const auto& file : GgufFilesIn(given))
      if (ReadHeader(file).kind == FileKind::kMain)
        mains.push_back(file);
    if (mains.empty())
      throw std::invalid_argument(
          "no muse-glimmer GGUF (general.architecture muse-glimmer) in " +
          given.string());
    if (mains.size() > 1) {
      std::string names;
      for (const auto& file : mains)
        names += (names.empty() ? "" : ", ") + file.filename().string();
      throw std::invalid_argument(given.string() +
                                  " holds more than one muse-glimmer GGUF (" +
                                  names + "); pass the file with --model");
    }
    main = mains.front();
  } else if (fs::is_regular_file(given, ec)) {
    main = given;
    directory = given.has_parent_path() ? given.parent_path() : fs::path(".");
  } else {
    throw std::invalid_argument("--model " + request.model_path +
                                " is neither a file nor a directory");
  }

  Components result;
  result.model = ReadModelInfo(main);
  if (request.dflash)
    result.dflash =
        RequireFile(*request.dflash, FileKind::kDrafter, "--muse-dflash");
  else
    result.dflash = FindBeside(directory, FileKind::kDrafter, main);
  if (request.mmproj)
    result.mmproj =
        RequireFile(*request.mmproj, FileKind::kProjector, "--muse-mmproj");
  else
    result.mmproj = FindBeside(directory, FileKind::kProjector, main);
  if (result.mmproj && ReadHeader(*result.mmproj).projector15 !=
                           (result.model.context_length == kContext15))
    throw std::invalid_argument(
        "Muse-Glimmer projector version does not match the model");
  result.tokenizer_dir = ResolveTokenizer(request.tokenizer, directory);
  if (result.dflash) {
    std::error_code size_ec;
    const auto size = fs::file_size(*result.dflash, size_ec);
    result.dflash_bytes = size_ec ? 0 : static_cast<std::uint64_t>(size);
  }
  return result;
}

}  // namespace muse_glimmer::gguf
