// SPDX-License-Identifier: MIT
// muse_glimmer.lens_file: the torch-file reader on tiny files written by
// torch.save (tools/reference/make_lens_fixtures.py): both J layouts, byte
// ranges, and refusals. With --real it checks the real 4.5 GB lens file's
// directory and pickle (no matrix data is read) and exits 77 when
// GUFO_MUSE_GLIMMER_LENS is not set.
//
//   lens_file_test <lens fixture directory>
//   lens_file_test --real
#include "muse_glimmer/lens/lens_file.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>

#include "muse_glimmer/lens/half.hpp"

namespace {
using namespace muse_glimmer::lens;
namespace fs = std::filesystem;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

// `fn` must throw a runtime_error whose message contains `needle`.
void ExpectRefusal(const std::string& what, const std::string& needle,
                   const std::function<void()>& fn) {
  try {
    fn();
    Expect(false, what + ": not refused");
  } catch (const std::runtime_error& e) {
    const std::string m = e.what();
    Expect(m.find(needle) != std::string::npos,
           what + ": message '" + m + "' lacks '" + needle + "'");
  }
}

bool AllFinite(std::span<const std::uint16_t> j, std::size_t first,
               std::size_t count) {
  for (std::size_t i = first; i < first + count; ++i)
    if (!std::isfinite(HalfToFloat(j[i])))
      return false;
  return true;
}

void Fixtures(const fs::path& dir) {
  const LensFile dict = LensFile::Open((dir / "lens_dict.pt").string(), 48);
  const LensFile stacked =
      LensFile::Open((dir / "lens_stacked.pt").string(), 48);
  Expect(dict.layout() == JLayout::kDict, "dict layout detected");
  Expect(stacked.layout() == JLayout::kStacked, "stacked layout detected");
  for (const LensFile* f : {&dict, &stacked}) {
    const std::string name = f == &dict ? "dict" : "stacked";
    Expect(f->d_model() == 48, name + ": d_model");
    Expect(f->n_prompts() == 5, name + ": n_prompts");
    Expect(
        f->source_layers() == std::vector<std::uint32_t>({0, 1, 2, 3, 4, 5, 6}),
        name + ": source_layers");
    Expect(f->matrices().size() == 7, name + ": seven matrices");
    std::uint64_t previous_end = 0;
    for (const LayerMatrix& m : f->matrices()) {
      Expect(m.dtype == "float16", name + ": dtype");
      Expect(m.shape == std::vector<std::uint64_t>({48, 48}), name + ": shape");
      Expect(m.bytes == 48ULL * 48 * 2, name + ": byte count");
      Expect(m.file_offset >= previous_end,
             name + ": ranges ascend and do not overlap");
      Expect(m.file_offset + m.bytes <= f->file_size(),
             name + ": range inside the file");
      Expect(m.file_offset % 2 == 0, name + ": 2-byte aligned");
      previous_end = m.file_offset + m.bytes;
      Expect(AllFinite(f->J(m.layer), 0, 48 * 48), name + ": finite values");
    }
    Expect(!f->Has(7) && f->Has(6), name + ": Has");
  }
  // Same matrices in both layouts, bit for bit, and not all equal to each
  // other.
  bool same = true, distinct = false;
  for (std::uint32_t l = 0; l < 7; ++l) {
    const auto a = dict.J(l), b = stacked.J(l);
    same = same && a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin());
    if (l > 0)
      distinct =
          distinct || !std::equal(a.begin(), a.end(), dict.J(l - 1).begin());
  }
  Expect(same, "dict and stacked layouts hold identical matrices");
  Expect(distinct, "layers differ from each other");
  // The stacked matrices are slices of one storage: consecutive byte ranges.
  Expect(
      stacked.matrices()[1].file_offset - stacked.matrices()[0].file_offset ==
          48ULL * 48 * 2,
      "stacked slices are adjacent");
  Expect(std::abs(HalfToFloat(dict.J(0)[0]) - 0.8F) < 0.6F,
         "J_0[0][0] is near the diagonal scale");
  try {
    (void)dict.J(9);
    Expect(false, "J of an absent layer must throw");
  } catch (const std::out_of_range&) {
  }

  // Refusals.
  ExpectRefusal("wrong d_model", "d_model is 48, expected 6656",
                [&] { LensFile::Open((dir / "lens_dict.pt").string(), 6656); });
  ExpectRefusal("wrong d_model (stacked)", "d_model is 48, expected 6656", [&] {
    LensFile::Open((dir / "lens_stacked.pt").string(), 6656);
  });
  ExpectRefusal("pickle protocol 4 opcodes", "opcode 0x95 is not supported",
                [&] { LensFile::Open((dir / "neg_proto4.pt").string(), 48); });
  ExpectRefusal("foreign global", "os.system",
                [&] { LensFile::Open((dir / "neg_global.pt").string(), 48); });
  ExpectRefusal("float32 storage", "FloatStorage",
                [&] { LensFile::Open((dir / "neg_float.pt").string(), 48); });
  ExpectRefusal("missing file", "",
                [&] { LensFile::Open((dir / "absent.pt").string()); });
  ExpectRefusal("not a torch archive", "", [&] {
    LensFile::Open((dir / "golden_readout.json").string());
  });

  // ResolveLensPath: a file is itself; the fixture directory holds several .pt.
  Expect(ResolveLensPath((dir / "lens_dict.pt").string()) ==
             (dir / "lens_dict.pt").string(),
         "ResolveLensPath of a file");
  ExpectRefusal("ambiguous lens directory", "exactly one .pt",
                [&] { (void)ResolveLensPath(dir.string()); });
}

void Real() {
  const char* env = std::getenv("GUFO_MUSE_GLIMMER_LENS");
  if (env == nullptr || *env == '\0') {
    std::cout << "SKIP  set GUFO_MUSE_GLIMMER_LENS to the lens directory to "
                 "run this test\n";
    std::exit(77);
  }
  const std::string path = ResolveLensPath(env);
  const LensFile lens = LensFile::Open(path, 6656);
  Expect(lens.layout() == JLayout::kDict, "real: J is a dict of matrices");
  Expect(lens.d_model() == 6656, "real: d_model 6656");
  Expect(lens.n_prompts() == 900,
         "real: n_prompts 900 (got " + std::to_string(lens.n_prompts()) + ")");
  Expect(lens.source_layers().size() == 51 &&
             lens.source_layers().front() == 0 &&
             lens.source_layers().back() == 50,
         "real: source layers 0..50");
  Expect(lens.matrices().size() == 51, "real: 51 matrices");
  Expect(lens.file_size() == 4518854369ULL,
         "real: file size 4518854369 (got " + std::to_string(lens.file_size()) +
             ")");
  std::uint64_t end = 0;
  for (const LayerMatrix& m : lens.matrices()) {
    Expect(m.bytes == 6656ULL * 6656 * 2,
           "real: layer " + std::to_string(m.layer) + " byte count");
    Expect(m.file_offset >= end, "real: ranges ascend");
    end = m.file_offset + m.bytes;
  }
  Expect(end <= lens.file_size(), "real: ranges end inside the file");
  // One cache line of the first and last matrix, to prove the mapping is live.
  Expect(AllFinite(lens.J(0), 0, 32) &&
             AllFinite(lens.J(50), 6656 * 6656 - 32, 32),
         "real: sample values are finite");
  std::cout << "real lens: " << lens.matrices().size()
            << " matrices, first byte at "
            << lens.matrices().front().file_offset << ", last range ends at "
            << end << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--real")
      Real();
    else if (argc == 2)
      Fixtures(argv[1]);
    else {
      std::cerr << "usage: lens_file_test <fixture dir> | --real\n";
      return 2;
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << "\n";
    return 1;
  }
  std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failure"
            << (failures == 1 ? "" : "s") << ")\n";
  return failures ? 1 : 0;
}
