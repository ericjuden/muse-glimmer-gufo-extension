// Own work (MIT). muse_glimmer.dflash_files: the binding and validation of the
// DFlash drafter file, on the tiny fixture (tests/fixtures/tiny_dflash, written
// by tools/reference/make_tiny_dflash.py) and, with --real and
// GUFO_MUSE_GLIMMER_GGUF (the directory holding the three GGUF files), on the
// header of the released dflash-kquant.gguf; without the variable the real
// part exits 77 (skipped).
#include "muse_glimmer/draft/dflash_files.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/support/muse_files_env.hpp"

namespace {
using namespace muse_glimmer;
using gufo::core::GgmlType;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

DflashConfig TinyConfig() {
  DflashConfig c;
  c.blocks = 2;
  c.hidden = 256;
  c.ffn = 512;
  c.heads = 2;
  c.kv_heads = 1;
  c.head_dim = 128;
  c.rope_base = 500000.0F;
  c.rms_eps = 1e-5F;
  c.block_size = 4;
  c.sliding_window = 8;
  c.mask_token_id = 7;
  c.target_layers = {2, 6};
  c.tensor_count = 3 + 11 * 2;
  return c;
}

// The open fails and the message names `what`.
void ExpectRefusal(const std::filesystem::path& file, const DflashConfig& want,
                   const std::string& what, const std::string& label) {
  std::string error;
  const auto files = DflashFiles::OpenWithExpectation(file, want, &error);
  Require(!files, label + ": the file was accepted");
  Require(error.find(what) != std::string::npos,
          label + ": the message '" + error + "' does not name '" + what + "'");
}

void TestTiny(const std::filesystem::path& directory) {
  const auto file = directory / "tiny_dflash.gguf";
  std::string error;
  const auto files =
      DflashFiles::OpenWithExpectation(file, TinyConfig(), &error);
  Require(files != nullptr, "tiny drafter file refused: " + error);
  const auto& c = files->config();
  Require(c.blocks == 2 && c.hidden == 256 && c.target_layers.size() == 2 &&
              c.mask_token_id == 7 && c.block_size == 4,
          "tiny config read back");
  const auto taps = c.TapLayers();
  Require(taps.size() == 2 && taps[0] == 1 && taps[1] == 5,
          "target layers 2 and 6 are the taps of layers 1 and 5");
  Require(c.feature_width() == 512 && c.q_width() == 256 && c.kv_width() == 128,
          "derived widths");
  Require(files->fc().type == GgmlType::kQ4_K && files->fc().in == 512 &&
              files->fc().out == 256,
          "fc is Q4_K 512 -> 256");
  Require(files->enc_output_norm().type == GgmlType::kF32 &&
              files->output_norm().in == 256,
          "norm vectors are F32");
  Require(files->blocks().size() == 2, "two blocks");
  const auto& b = files->blocks()[1];
  Require(b.attn_v.type == GgmlType::kQ6_K &&
              b.ffn_down.type == GgmlType::kQ6_K &&
              b.attn_q.type == GgmlType::kQ4_K && b.attn_k_norm.in == 128,
          "block tensor types");
  Require(b.attn_q.in == 256 && b.attn_q.out == 256 && b.attn_k.out == 128 &&
              b.attn_output.in == 256 && b.ffn_gate.out == 512 &&
              b.ffn_down.in == 512 && b.ffn_down.out == 256,
          "block tensor shapes");
  // Bytes: Q4_K rows are 144 bytes per 256, Q6_K 210.
  const std::size_t q4 = 144, q6 = 210, f = 4;
  const std::size_t block_bytes = 256 * f + 256 * 1 * q4 + 128 * 1 * q4 +
                                  128 * 1 * q6 + 256 * 1 * q4 + 128 * f * 2 +
                                  256 * f + 512 * 1 * q4 * 2 + 256 * 2 * q6;
  const std::size_t total = 256 * 2 * q4 + 2 * 256 * f + 2 * block_bytes;
  Require(files->tensor_bytes() == total,
          "tensor bytes " + std::to_string(files->tensor_bytes()) +
              " != " + std::to_string(total));
  Require(
      files->fc().data != nullptr && files->blocks()[0].ffn_up.data != nullptr,
      "bound tensors point into the file");

  // Refusals: each names the offending value.
  auto wrong = TinyConfig();
  wrong.block_size = 8;
  ExpectRefusal(file, wrong, "dflash.block_size", "block size");
  wrong = TinyConfig();
  wrong.target_layers = {2, 7};
  ExpectRefusal(file, wrong, "target_layers", "target layers");
  wrong = TinyConfig();
  wrong.blocks = 3;
  ExpectRefusal(file, wrong, "dflash.block_count", "block count");
  wrong = TinyConfig();
  wrong.dflash2 = true;
  ExpectRefusal(file, wrong, "dflash2", "DFlash-2 expected for legacy drafter");
  wrong = TinyConfig();
  wrong.mask_token_id = 8;
  ExpectRefusal(file, wrong, "mask_token_id", "mask id");
  wrong = TinyConfig();
  wrong.rope_base = 10000.0F;
  ExpectRefusal(file, wrong, "freq_base", "rope base");
  wrong = TinyConfig();
  wrong.sliding_window = 16;
  ExpectRefusal(file, wrong, "sliding_window", "window");
  // The released file's values are the default expectation: the tiny file is
  // not it.
  std::string default_error;
  Require(!DflashFiles::Open(file, &default_error) &&
              default_error.find("dflash.") != std::string::npos,
          "the default (released) expectation refuses the tiny file");
  std::string missing_error;
  Require(!DflashFiles::Open(directory / "absent.gguf", &missing_error) &&
              !missing_error.empty(),
          "a missing file is refused with a message");

  // A file of another architecture, from memory: patch the architecture string.
  std::ifstream input(file, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(input)), {});
  const char needle[] = {6, 0, 0, 0, 0, 0, 0, 0, 'd', 'f', 'l', 'a', 's', 'h'};
  std::size_t at = std::string::npos;
  for (std::size_t i = 0; i + sizeof needle <= bytes.size() && i < 4096; ++i)
    if (std::memcmp(bytes.data() + i, needle, sizeof needle) == 0) {
      at = i;
      break;
    }
  Require(at != std::string::npos, "architecture string found in the header");
  bytes[at + sizeof needle - 1] = 'x';
  std::string memory_error;
  auto reader = gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(),
                                                   &memory_error);
  Require(reader != nullptr, "patched copy still parses: " + memory_error);
  std::string bind_error;
  Require(!DflashFiles::Bind(std::move(reader), TinyConfig(), &bind_error) &&
              bind_error.find("architecture") != std::string::npos,
          "a file of another architecture is refused: " + bind_error);
}

void TestReal() {
  const auto drafter = muse_test::DflashFile();
  if (!drafter) {
    std::cout << "GUFO_MUSE_GLIMMER_DFLASH (or GUFO_MUSE_GLIMMER_GGUF) is not "
                 "set: skipped\n";
    std::exit(77);
  }
  const auto& file = *drafter;
  std::string error;
  const auto files = DflashFiles::Open(file, &error);
  Require(files != nullptr, "released drafter file refused: " + error);
  const auto& c = files->config();
  Require(c.blocks == 5 && c.hidden == 6656 && c.ffn == 19968 &&
              c.heads == 32 && c.kv_heads == 8 && c.head_dim == 128 &&
              c.block_size == 16 && c.sliding_window == 2048 &&
              c.mask_token_id == 201818 &&
              c.tensor_count == (c.dflash2 ? 81U : 58U),
          "released drafter values");
  const auto taps = c.TapLayers();
  Require((taps == std::vector<std::uint32_t>{1, 13, 25, 37, 49}),
          "target layers [2, 14, 26, 38, 50] are the taps of layers 1, 13, 25, "
          "37, 49");
  const bool q8 = c.dflash2 && files->fc().type == GgmlType::kQ8_0;
  const auto main_type = q8 ? GgmlType::kQ8_0 : GgmlType::kQ4_K;
  const auto extra_type = q8 ? GgmlType::kQ8_0 : GgmlType::kBF16;
  Require(files->fc().type == main_type && files->fc().in == 33280 &&
              files->fc().out == 6656,
          "fc.weight 33280 -> 6656");
  Require(files->enc_output_norm().type == GgmlType::kF32 &&
              files->output_norm().type == GgmlType::kF32 &&
              files->output_norm().in == 6656,
          "norm vectors");
  if (c.dflash2) {
    Require(files->predecessor().type == extra_type &&
                files->predecessor().in == 256 &&
                files->predecessor().out == 202048 &&
                files->successor().type == extra_type &&
                files->successor().bytes == files->predecessor().bytes &&
                files->selector_hidden().type == extra_type &&
                files->selector_hidden().in == 6656 &&
                files->selector_hidden().out == 256,
            "DFlash-2 rank and codebooks");
    ExpectRefusal(file, DflashConfig{}, "dflash2",
                  "legacy expected for DFlash-2");
  }
  for (std::size_t i = 0; i < files->blocks().size(); ++i) {
    const auto& b = files->blocks()[i];
    const auto value_type = c.dflash2 ? main_type : GgmlType::kQ6_K;
    if (c.dflash2) {
      for (const auto* base : {&b.attn_conv_base, &b.ffn_conv_base})
        Require(base->type == GgmlType::kF32 && base->bytes == 6656 * 2 * 2 * 4,
                "DFlash-2 input/output convolution bases");
      for (const auto* proj : {&b.attn_conv_proj, &b.ffn_conv_proj})
        Require(
            proj->type == extra_type && proj->in == 6656 && proj->out == 1664,
            "DFlash-2 convolution projection");
    }
    Require(b.attn_q.type == main_type && b.attn_k.type == main_type &&
                b.attn_output.type == main_type &&
                b.attn_v.type == value_type && b.ffn_gate.type == main_type &&
                b.ffn_up.type == main_type && b.ffn_down.type == value_type,
            "block " + std::to_string(i) + " tensor types");
    Require(b.attn_q.out == 4096 && b.attn_k.out == 1024 &&
                b.attn_v.out == 1024 && b.attn_output.in == 4096 &&
                b.ffn_gate.out == 19968 && b.ffn_down.in == 19968 &&
                b.attn_q_norm.in == 128,
            "block " + std::to_string(i) + " tensor shapes");
  }
  // Sum of the tensor sizes read independently from the released headers.
  Require(files->tensor_bytes() == (q8          ? 2946440192ULL
                                    : c.dflash2 ? 1870902272ULL
                                                : 1618131968ULL),
          "tensor bytes " + std::to_string(files->tensor_bytes()));
  std::cout << "released drafter: " << c.tensor_count << " tensors, "
            << files->tensor_bytes() << " bytes, block size " << c.block_size
            << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 2 && std::string(argv[1]) == "--real") {
      TestReal();
    } else if (argc >= 2) {
      TestTiny(argv[1]);
    } else {
      std::cerr << "usage: dflash_files_test <fixture directory> | --real\n";
      return 2;
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
