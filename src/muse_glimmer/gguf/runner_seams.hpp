// The two seams between the GGUF runner and the packages that supply the
// device code. Own work (MIT).
//
//  - the engine: package Q2's `CreateGgufEngine` (muse_glimmer/gguf/gguf_engine.hpp);
//  - the drafter: package Q7's `CreateHipDrafter` (muse_glimmer/draft/drafter.hpp).
//
// Each is used when its header exists (`__has_include`); otherwise a stand-in
// returns null with a message that names the missing package, so this branch
// builds and fails clearly instead of linking nothing. The stand-ins are
// deleted at integration (package Q8): nothing else changes.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/spec_decoder.hpp"

namespace muse_glimmer::gguf {

// True when the real engine / drafter are compiled in.
bool HaveEngine();
bool HaveDrafter();

// The device engine for the main file, K/V room for `context` positions. Null
// and `*error` set when there is none or the device cannot hold the model.
// Never a CPU engine.
std::unique_ptr<Engine> MakeEngine(const Components& components,
                                   std::size_t context, std::string* error);

// The drafter for `components.dflash`, bound to `engine` (which implements the
// seam's DraftHost). `*device_bytes` receives the bytes the drafter claims
// (weights plus its K/V for `context` positions). Null and `*error` set when
// there is none.
std::unique_ptr<DraftSource> MakeDrafter(const Components& components,
                                         Engine& engine, std::size_t context,
                                         std::uint64_t* state_bytes_per_token,
                                         std::string* error);

}  // namespace muse_glimmer::gguf
