// SPDX-License-Identifier: MIT
// The lens read-out, independent of any device: tokenize, run the prompt once
// on the engine with taps, move the tapped rows through J, read the result
// out through the engine's own head, and build the answer. HIP-free; the
// device supplies the Engine and the JApplier, tests supply a reference.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/lens/lens_contract.hpp"

namespace muse_glimmer::lens {

// y = J_layer * h for `count` FP32 rows of width d_model (row-major). The
// shipped implementation runs on the GPU (lens_device.hpp); the CPU one in
// lens_reference.hpp exists for tests only.
class JApplier {
public:
  virtual ~JApplier() = default;
  virtual void Apply(std::uint32_t layer, std::span<const float> rows, std::size_t count,
                     std::vector<float>* out) = 0;
};

// Text <-> token ids, as the model's tokenizer does it.
class TokenCodec {
public:
  virtual ~TokenCodec() = default;
  // Raw text as the lens was fitted: no chat template; BOS first (the
  // tokenizer's post-processor adds it, as the fitter's force_bos does).
  virtual std::vector<std::int32_t> EncodeText(std::string_view text) = 0;
  // The model's chat template applied to the messages.
  virtual std::vector<std::int32_t> EncodeChat(const std::vector<ChatText>& messages,
                                               bool add_generation_prompt) = 0;
  virtual std::string TokenText(std::int32_t id) = 0;
};

struct ServiceConfig {
  std::string model_id;
  LensShape shape;
  std::size_t n_prompts = 0;
};

class LensService {
public:
  // `engine`, `applier` and `codec` must outlive the service.
  LensService(Engine& engine, JApplier& applier, TokenCodec& codec, ServiceConfig config);

  // Parse, run, build. Throws ContractError for a refused request; other
  // exceptions are failures. Calls are serialised.
  gufo::json::Value Handle(const gufo::json::Value& body);

  // The structured answer for a parsed request (op "lens").
  Result Run(const Request& request);
  Info GetInfo() const;
  const ServiceConfig& config() const { return config_; }

private:
  Engine& engine_;
  JApplier& applier_;
  TokenCodec& codec_;
  ServiceConfig config_;
  std::mutex mutex_;
};

}  // namespace muse_glimmer::lens
