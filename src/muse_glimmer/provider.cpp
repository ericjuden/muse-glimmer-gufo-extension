// Registration entry points. Own work (MIT); structure follows
// mecattaf/hy-memory-gufo-extension 8f420cae (Apache-2.0, same author).
#include <gufo/ext/registry.hpp>

#if defined(MUSE_GLIMMER_PROVIDER_RUNTIME)
#include <gufo/ext/generated/muse_glimmer_constants.hpp>
#include <gufo/ext/text.hpp>

#include "config.hpp"
#include "runner.hpp"

void muse_glimmer_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_muse_glimmer::kProvider_muse_glimmer);
  registry.AddTextProvider({
      .id = "muse_glimmer",
      .probe = &muse_glimmer::ProbeModel,
      .create = &muse_glimmer::CreateRunner,
  });
}
#else
void muse_glimmer_register(gufo::ext::Registry&) {}
#endif
