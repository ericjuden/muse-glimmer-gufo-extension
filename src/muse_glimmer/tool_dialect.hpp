// SPDX-License-Identifier: MIT
// Muse Glimmer 1.5 native tool calls for Gufo: the grammar that constrains
// them, the parser that reads them back and the schemas that type their
// arguments. Own work (MIT).
#pragma once

#include <gufo/ext/text.hpp>
#include <string_view>
#include <vector>

namespace muse_glimmer {

inline constexpr std::string_view kToolDialectId = "muse-glimmer-atem";

// The call syntax as the 1.5 template writes it (atem.hpp). Calls of one
// block are joined by a newline; the template writes one per block.
const gufo::sampling::JsonConstraint::ToolSyntax& AtemToolSyntax();

// The dialect for gufo::ext::RegisterToolDialect.
gufo::ext::ToolDialect AtemToolDialect();

// Registers the dialect once (registration must precede runner creation).
void RegisterAtemToolDialect();

// Records which declared parameters admit a string, so the parser reads
// their values as text and the others as JSON. Gufo 0.43's scanner contract
// carries no schema; a newer host also types values itself.
void RememberToolSchemas(const std::vector<gufo::ext::ChatTool>& tools);

}  // namespace muse_glimmer
