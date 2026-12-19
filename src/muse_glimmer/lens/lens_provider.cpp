// SPDX-License-Identifier: MIT
// The muse_glimmer_jlens decision provider: registration, the artifact probe
// and the runner factory. Registration shape as in mecattaf/gemmascope-gufo-
// extension c4443ed src/provider.cpp and runner_factory.cpp (MIT, same
// author), itself after ConjunctionCreature/pplx-decider-gufo-extension
// e03b0ad src/provider.cpp (MIT).
#include <algorithm>
#include <filesystem>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(MUSE_GLIMMER_PROVIDER_RUNTIME)
#include <gufo/ext/generated/muse_glimmer_constants.hpp>

#include "muse_glimmer/config.hpp"
#include "muse_glimmer/lens/lens_device.hpp"
#include "muse_glimmer/lens/lens_file.hpp"
#include "muse_glimmer/lens/lens_runtime.hpp"
#include "muse_glimmer/lens/lens_service.hpp"
#include "muse_glimmer/model_files.hpp"

namespace muse_glimmer::lens {
namespace {

inline constexpr const char* kModelId = "muse-glimmer-30b-jlens";

// The engine holds the K/V cache of one prompt: it needs room for the longest
// prompt the contract accepts and nothing more.
inline constexpr std::size_t kEngineContext = kMaxPromptTokens;

class Runner final : public gufo::ext::DecisionRunner {
public:
  Runner(std::unique_ptr<Engine> engine,
         std::unique_ptr<DeviceJApplier> applier,
         std::unique_ptr<TokenCodec> codec, ServiceConfig config)
      : engine_(std::move(engine)),
        applier_(std::move(applier)),
        codec_(std::move(codec)),
        service_(*engine_, *applier_, *codec_, std::move(config)) {}

  gufo::json::Value Decide(const gufo::json::Value& request) override {
    return service_.Handle(request);
  }
  std::string ModelId() const override { return kModelId; }

private:
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<DeviceJApplier> applier_;
  std::unique_ptr<TokenCodec> codec_;
  LensService service_;
};

bool ResolveArtifact(std::string_view model_root, std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error)
      *error = why;
    return false;
  };
  try {
    std::error_code ec;
    if (!std::filesystem::is_directory(std::filesystem::path(model_root), ec))
      return fail("not a Muse-Glimmer model directory: " +
                  std::string(model_root));
    if (ReadConfig(std::filesystem::path(model_root)).text.IsV15())
      return fail(
          "the original Muse-Glimmer Jacobian lens is incompatible with 1.5");
    return true;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

bool ProbeArtifact(std::string_view model_root) {
  return ResolveArtifact(model_root, nullptr);
}

std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  try {
    const std::filesystem::path dir(options.model_root);
    const ModelFiles files(
        dir);  // validates the config, index and shard headers
    const TextConfig& text = files.config().text;
    if (text.IsV15())
      throw std::invalid_argument(
          "the original Muse-Glimmer Jacobian lens is incompatible with 1.5");

    // Cheap checks first: the lens file and the tokenizer, before 57 GB moves.
    const auto* given = gufo::ext::FindOption<std::string>(
        options.provider_options, "--muse-lens");
    if (!given || given->empty())
      throw std::runtime_error(
          "the Muse-Glimmer lens file is not given: pass --muse-lens <the lens "
          "directory or its "
          "Muse-Glimmer-30B_jacobian_lens.pt> (gufo model install "
          "muse-glimmer-30b-jlens fetches it)");
    const LensFile lens = LensFile::Open(ResolveLensPath(*given), text.hidden);
    const std::uint32_t anchor = static_cast<std::uint32_t>(text.layers - 1);
    for (const std::uint32_t l : lens.source_layers())
      if (l >= anchor)
        throw std::runtime_error("lens: source layer " + std::to_string(l) +
                                 " is not below the model's final layer " +
                                 std::to_string(anchor));
    std::string why;
    auto codec = OpenCodec(dir, &why);
    if (!codec)
      throw std::runtime_error(why);

    auto engine = OpenEngine(files, kEngineContext, &why);
    if (!engine)
      throw std::runtime_error(why);
    auto applier = DeviceJApplier::Create(lens, /*eager=*/true, &why);
    if (!applier)
      throw std::runtime_error(why);

    ServiceConfig config;
    config.model_id = kModelId;
    config.shape.d_model = text.hidden;
    config.shape.vocab = text.vocab;
    config.shape.source_layers = lens.source_layers();
    std::sort(config.shape.source_layers.begin(),
              config.shape.source_layers.end());
    config.shape.anchor_layer = anchor;
    config.n_prompts = lens.n_prompts();
    return std::make_unique<Runner>(std::move(engine), std::move(applier),
                                    std::move(codec), std::move(config));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
  } catch (...) {
    if (error)
      *error = "muse_glimmer_jlens: unknown failure";
  }
  return nullptr;
}

}  // namespace
}  // namespace muse_glimmer::lens

void muse_glimmer_jlens_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_muse_glimmer::
                           kProvider_muse_glimmer_jlens);
  registry.AddDecisionProvider({
      .id = "muse_glimmer_jlens",
      .probe = &muse_glimmer::lens::ProbeArtifact,
      .resolve = &muse_glimmer::lens::ResolveArtifact,
      .create = &muse_glimmer::lens::CreateRunner,
  });
}
#else
void muse_glimmer_jlens_provider_register(gufo::ext::Registry&) {}
#endif
