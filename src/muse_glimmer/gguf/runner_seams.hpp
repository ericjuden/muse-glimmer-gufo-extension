// The two seams between the GGUF runner and the packages that supply the
// device code. Own work (MIT).
//
//  - the engine: package Q2's `CreateGgufEngine`
//  (muse_glimmer/gguf/gguf_engine.hpp);
//  - the drafter: package Q7's `CreateHipDrafter`
//  (muse_glimmer/draft/drafter.hpp).
//
// Both are compiled in (the integrated tree has no stand-ins): the engine is
// the device engine, the drafter the HIP drafter.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/prefill_route.hpp"
#include "muse_glimmer/gguf/spec_decoder.hpp"

namespace muse_glimmer::gguf {

// The device engine for the main file, K/V room for `context` positions. Null
// and `*error` set when there is none or the device cannot hold the model.
// Never a CPU engine.
std::unique_ptr<Engine> MakeEngine(const Components& components,
                                   std::size_t context, std::string* error);
// The same with the prompt-reading route (--muse-prefill); `*fast_bytes`
// receives the device bytes the fast route adds (0 with kExact).
std::unique_ptr<Engine> MakeEngine(const Components& components,
                                   std::size_t context, PrefillRoute prefill,
                                   std::string* error,
                                   std::uint64_t* fast_bytes);

// The drafter for `components.dflash`, bound to `engine` (which implements the
// seam's DraftHost). `*device_bytes` receives the bytes the drafter claims
// (weights plus its K/V for `context` positions). Null and `*error` set when
// there is none.
std::unique_ptr<DraftSource> MakeDrafter(const Components& components,
                                         Engine& engine, std::size_t context,
                                         std::uint64_t* state_bytes_per_token,
                                         std::string* error);

}  // namespace muse_glimmer::gguf
