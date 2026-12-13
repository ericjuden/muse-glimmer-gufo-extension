// SPDX-License-Identifier: MIT
#include "muse_glimmer/lens/lens_service.hpp"

#include <algorithm>
#include <stdexcept>

namespace muse_glimmer::lens {

LensService::LensService(Engine& engine, JApplier& applier, TokenCodec& codec,
                         ServiceConfig config)
    : engine_(engine),
      applier_(applier),
      codec_(codec),
      config_(std::move(config)) {}

Info LensService::GetInfo() const {
  Info info;
  info.model_id = config_.model_id;
  info.d_model = config_.shape.d_model;
  info.n_prompts = config_.n_prompts;
  info.source_layers = config_.shape.source_layers;
  info.anchor_layer = config_.shape.anchor_layer;
  info.context = engine_.ContextLimit();
  return info;
}

gufo::json::Value LensService::Handle(const gufo::json::Value& body) {
  const Request request = ParseRequest(body);
  const std::lock_guard lock(mutex_);
  if (request.op == Op::kInfo)
    return BuildInfo(GetInfo());
  return BuildResponse(Run(request));
}

namespace {

std::vector<TopItem> Items(const std::vector<TopEntry>& entries,
                           TokenCodec& codec) {
  std::vector<TopItem> out;
  out.reserve(entries.size());
  for (const TopEntry& e : entries)
    out.push_back({e.id, codec.TokenText(e.id), e.probability});
  return out;
}

const TapLayer& FindTap(const TapOutput& taps, std::size_t layer) {
  for (const TapLayer& t : taps.layers)
    if (t.layer == layer)
      return t;
  throw std::logic_error("the engine returned no tap for layer " +
                         std::to_string(layer));
}

}  // namespace

Result LensService::Run(const Request& request) {
  const LensShape& shape = config_.shape;
  std::vector<std::int32_t> ids;
  if (request.tokens)
    ids = *request.tokens;
  else if (request.text)
    ids = codec_.EncodeText(*request.text);
  else
    ids = codec_.EncodeChat(request.messages, request.add_generation_prompt);

  const Resolved plan = Resolve(request, shape, ids.size());
  if (ids.size() > engine_.ContextLimit())
    throw ContractError("too_long", "the prompt has " +
                                        std::to_string(ids.size()) +
                                        " tokens; the engine holds " +
                                        std::to_string(engine_.ContextLimit()) +
                                        " (--muse-ctx)");

  const std::size_t d = shape.d_model;
  const std::uint32_t anchor = shape.anchor_layer;

  // One prompt pass, with taps at the requested layers and at the anchor.
  AppendOptions options;
  options.taps.layer_mask = std::uint64_t{1} << anchor;
  for (const std::uint32_t l : plan.layers)
    options.taps.layer_mask |= std::uint64_t{1} << l;
  const bool last_only =
      plan.positions.size() == 1 && plan.positions[0] == ids.size() - 1;
  options.taps.rows = last_only ? TapRows::kLast : TapRows::kAll;
  TapOutput taps;
  engine_.Reset();
  engine_.Append(ids, options, &taps);

  const std::size_t n_pos = plan.positions.size();
  const auto row_of = [&](const TapLayer& t,
                          std::uint32_t position) -> const float* {
    const std::size_t row = last_only ? 0 : position;
    return t.values.data() + row * d;
  };

  // Rows for one head call: every requested layer, then the anchor (the
  // model's own distribution), in the order the answer lists them.
  std::vector<float> head_rows;
  head_rows.reserve((plan.layers.size() + 1) * n_pos * d);
  std::vector<float> gathered(n_pos * d);
  std::vector<float> transported;
  std::size_t anchor_in_layers = plan.layers.size();
  for (std::size_t li = 0; li < plan.layers.size(); ++li) {
    const std::uint32_t layer = plan.layers[li];
    const TapLayer& tap = FindTap(taps, layer);
    if (layer == anchor) {
      anchor_in_layers = li;
      for (std::size_t pi = 0; pi < n_pos; ++pi) {
        const float* r = row_of(tap, plan.positions[pi]);
        head_rows.insert(head_rows.end(), r, r + d);
      }
      continue;
    }
    for (std::size_t pi = 0; pi < n_pos; ++pi) {
      const float* r = row_of(tap, plan.positions[pi]);
      std::copy(r, r + d,
                gathered.begin() + static_cast<std::ptrdiff_t>(pi * d));
    }
    applier_.Apply(layer, gathered, n_pos, &transported);
    if (transported.size() != n_pos * d)
      throw std::logic_error(
          "the J applier returned the wrong number of values");
    head_rows.insert(head_rows.end(), transported.begin(), transported.end());
  }
  if (anchor_in_layers == plan.layers.size()) {
    const TapLayer& anchor_tap = FindTap(taps, anchor);
    for (std::size_t pi = 0; pi < n_pos; ++pi) {
      const float* r = row_of(anchor_tap, plan.positions[pi]);
      head_rows.insert(head_rows.end(), r, r + d);
    }
  }
  // When the anchor is among the requested layers its rows are read out once,
  // in their place, and the model's own rows are those same numbers.
  const std::size_t head_count = head_rows.size() / d;
  const auto tops = engine_.HeadReadout(head_rows, head_count, request.top_k);
  if (tops.size() != head_count)
    throw std::logic_error("the engine head returned the wrong row count");

  Result out;
  for (const std::int32_t id : ids)
    out.tokens.push_back({id, codec_.TokenText(id)});
  out.anchor_layer = anchor;
  out.layers = plan.layers;
  out.positions = plan.positions;
  out.top_k = request.top_k;
  out.n_prompts = config_.n_prompts;
  out.d_model = d;
  for (std::size_t li = 0; li < plan.layers.size(); ++li)
    for (std::size_t pi = 0; pi < n_pos; ++pi)
      out.readout.push_back({plan.layers[li], plan.positions[pi],
                             Items(tops[li * n_pos + pi], codec_)});
  for (std::size_t pi = 0; pi < n_pos; ++pi) {
    const std::size_t at = anchor_in_layers != plan.layers.size()
                               ? anchor_in_layers * n_pos + pi
                               : plan.layers.size() * n_pos + pi;
    out.model_top.push_back({plan.positions[pi], Items(tops[at], codec_)});
  }
  return out;
}

}  // namespace muse_glimmer::lens
