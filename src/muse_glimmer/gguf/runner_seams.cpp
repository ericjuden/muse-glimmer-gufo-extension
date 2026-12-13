// Own work (MIT); see runner_seams.hpp. The calls into packages Q2 and Q7 below
// follow the "Seams" section of plans/muse-q4.md. Package Q7 (q4/draft-hip)
// fixed both blocks to the landed headers (OpenGgufFiles, DflashFiles::Open,
// CreateHipDrafter) and compiled them.
#include "muse_glimmer/gguf/runner_seams.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <vector>

#if __has_include("muse_glimmer/gguf/gguf_engine.hpp")
#include "muse_glimmer/gguf/gguf_engine.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#define MUSE_GLIMMER_SEAM_ENGINE 1
#endif
#if __has_include("muse_glimmer/draft/drafter.hpp")
#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/drafter.hpp"
#define MUSE_GLIMMER_SEAM_DRAFTER 1
#endif

namespace muse_glimmer::gguf {

#if defined(MUSE_GLIMMER_SEAM_ENGINE)

bool HaveEngine() { return true; }

std::unique_ptr<Engine> MakeEngine(const Components& components,
                                   std::size_t context, std::string* error) {
  try {
    const auto files = OpenGgufFiles(components.model.path);
    return CreateGgufEngine(files, static_cast<std::uint32_t>(context), error);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

#else

bool HaveEngine() { return false; }

std::unique_ptr<Engine> MakeEngine(const Components&, std::size_t,
                                   std::string* error) {
  if (error)
    *error =
        "the Muse-Glimmer GGUF engine is not part of this build (package Q2, "
        "gguf/gguf_engine.hpp); there is no CPU serving path";
  return nullptr;
}

#endif

#if defined(MUSE_GLIMMER_SEAM_DRAFTER) && defined(MUSE_GLIMMER_SEAM_ENGINE)

namespace {

// The five taps the drafter reads: outputs of layers 1, 13, 25, 37 and 49
// (the drafter file's target_layers 2, 14, 26, 38, 50 are layer-input
// indices).
constexpr std::size_t kTapLayers[5] = {1, 13, 25, 37, 49};

class DrafterSource final : public DraftSource {
public:
  DrafterSource(std::unique_ptr<Drafter> drafter, DraftHost* host)
      : drafter_(std::move(drafter)), host_(host) {}

  std::uint64_t WantedLayers() const override {
    std::uint64_t mask = 0;
    for (const auto layer : kTapLayers)
      mask |= std::uint64_t{1} << layer;
    return mask;
  }
  void OnRows(std::size_t first_position, const TapOutput& taps) override {
    // Rows of all five layers, [row][layer][hidden].
    const std::size_t hidden = taps.hidden, rows = taps.rows;
    if (taps.layers.size() != 5)
      throw std::logic_error("Muse-Glimmer drafter taps: five layers expected");
    std::vector<float> packed(rows * 5 * hidden);
    for (std::size_t k = 0; k < 5; ++k)
      for (std::size_t r = 0; r < rows; ++r)
        std::copy_n(taps.layers[k].values.data() + r * hidden, hidden,
                    packed.data() + (r * 5 + k) * hidden);
    drafter_->AppendContext(packed, static_cast<std::uint32_t>(first_position));
  }
  void OnTruncate(std::size_t n) override {
    drafter_->Truncate(static_cast<std::uint32_t>(n));
  }
  std::uint32_t MaxProposals() const override {
    return static_cast<std::uint32_t>(drafter_->BlockSize() - 1);
  }
  std::vector<std::int32_t> Propose(std::int32_t anchor, std::size_t position,
                                    std::size_t n) override {
    const auto ids = drafter_->Propose(anchor,
                                       static_cast<std::uint32_t>(position),
                                       static_cast<std::uint32_t>(n), *host_);
    return std::vector<std::int32_t>(ids.begin(), ids.end());
  }

private:
  std::unique_ptr<Drafter> drafter_;
  DraftHost* host_;
};

}  // namespace

bool HaveDrafter() { return true; }

std::unique_ptr<DraftSource> MakeDrafter(const Components& components,
                                         Engine& engine, std::size_t context,
                                         std::uint64_t* state_bytes_per_token,
                                         std::string* error) {
  try {
    auto* host = dynamic_cast<DraftHost*>(&engine);
    if (!host)
      throw std::runtime_error(
          "the GGUF engine does not implement the drafter's DraftHost");
    if (!components.dflash)
      throw std::runtime_error("no drafter file");
    const auto files = DflashFiles::Open(*components.dflash, error);
    if (!files)
      return nullptr;
    const auto taps = files->config().TapLayers();
    if (!std::equal(taps.begin(), taps.end(), std::begin(kTapLayers),
                    std::end(kTapLayers)))
      throw std::runtime_error(
          "the drafter's target layers are not the taps 1, 13, 25, 37, 49");
    // The device drafter copies every tensor to the device: `files` (and its
    // mapping) may close when this returns.
    auto drafter =
        CreateHipDrafter(*files, static_cast<std::uint32_t>(context), error);
    if (!drafter)
      return nullptr;
    // blocks x (K and V) x KV heads x head size x binary16, per position
    // (5 x 2 x 8 x 128 x 2 = 20 KiB for the released drafter).
    if (state_bytes_per_token)
      *state_bytes_per_token = std::uint64_t{files->config().blocks} * 2 *
                               files->config().kv_width() * 2;
    return std::make_unique<DrafterSource>(std::move(drafter), host);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

#else

bool HaveDrafter() { return false; }

std::unique_ptr<DraftSource> MakeDrafter(const Components&, Engine&,
                                         std::size_t, std::uint64_t*,
                                         std::string* error) {
  if (error)
    *error =
        "the DFlash drafter is not part of this build (package Q7, "
        "draft/drafter.hpp); use --muse-draft-max 0";
  return nullptr;
}

#endif

}  // namespace muse_glimmer::gguf
