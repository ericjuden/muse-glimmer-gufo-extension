// Registration entry points. Own work (MIT); structure follows
// mecattaf/hy-memory-gufo-extension 8f420cae (Apache-2.0, same author).
#include <gufo/ext/registry.hpp>

#if defined(MUSE_GLIMMER_PROVIDER_RUNTIME)
#include <gufo/ext/generated/muse_glimmer_constants.hpp>

// P1 scaffold: the provider is declared so the manifest and registry see it.
// Package P5 adds AddTextProvider (probe by config architecture, runner
// factory); until then no model can be created through this provider.
void muse_glimmer_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_muse_glimmer::kProvider_muse_glimmer);
}
#else
void muse_glimmer_register(gufo::ext::Registry&) {}
#endif
