// Adapted and modified for Muse-Glimmer from the Apache-2.0 Granite extension
// by way of mecattaf/hy-memory-gufo-extension 8f420cae (src/hymemory/runner.cpp
// and session.cpp, Apache-2.0, same author; MIT here). Changes: the device
// calls go through muse_glimmer::Engine and Session (prefix reuse by
// truncation instead of host-restored cache rows), so the cache adapter keeps
// no checkpoints; the image prompt context follows granite bbb2157d. See
// UPSTREAM.md.
#include "runner.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sampling.hpp>
#include <mutex>
#include <stdexcept>

#include "config.hpp"
#include "engine_factory.hpp"
#include "generation.hpp"
#include "image_hook.hpp"
#include "model_files.hpp"
#include "runner_options.hpp"
#include "session.hpp"
#include "tokenizer.hpp"

namespace muse_glimmer {
namespace e = gufo::ext;
namespace c = gufo::cache;
namespace s = gufo::sampling;
namespace {
using Token = e::TextRunnerToken;

constexpr const char* kStateAbi = "muse-glimmer-bf16-v1";
constexpr std::size_t kStateBytesPerToken =
    kLayerCount * 2 * 2 * 128 * sizeof(std::uint16_t);  // K and V, 2 heads
// The RAM prompt-cache claim: never filled (see ResourceClaim).
constexpr std::size_t kRamCacheFloor = std::size_t{16} << 20U;

std::vector<std::int32_t> CheckedIds(std::span<const Token> tokens,
                                     std::size_t vocabulary) {
  std::vector<std::int32_t> ids;
  ids.reserve(tokens.size());
  for (const auto id : tokens) {
    if (id >= vocabulary)
      throw std::invalid_argument("invalid Muse-Glimmer token ID");
    ids.push_back(static_cast<std::int32_t>(id));
  }
  return ids;
}

std::vector<Token> CheckedTokens(const std::vector<std::int32_t>& ids,
                                 std::size_t vocabulary) {
  std::vector<Token> result;
  result.reserve(ids.size());
  for (const auto id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= vocabulary)
      throw std::invalid_argument("invalid Muse-Glimmer token ID");
    result.push_back(static_cast<Token>(id));
  }
  return result;
}

// Image rows travelling with one prompt (built by the image hook).
struct ImageContext final : e::TextPromptContext {
  std::vector<PromptRow> rows;
};

// The one execution slot. The engine holds the KV state; the host cache sees
// an empty slot at every request and Session reuses by content.
class MuseSlot final : public c::Slot {
public:
  MuseSlot(std::shared_ptr<Engine> engine, std::vector<std::int32_t> stop_ids,
           std::atomic<int>& live)
      : engine_(std::move(engine)),
        session(*engine_, std::move(stop_ids)),
        live_(live) {}
  ~MuseSlot() override { --live_; }
  bool IsValid() const noexcept override { return true; }

  std::shared_ptr<Engine> engine_;
  Session session;
  std::size_t prompt_tokens = 0;
  std::shared_ptr<const ImageContext> image;

private:
  std::atomic<int>& live_;
};

constexpr std::size_t kMetadataBytes = 16;

// Declares one private component and no rows: the host never captures or
// restores model state (continuation is false and the runner has no prefix
// reuse in the host's sense), so every transfer is refused.
class MuseAdapter final : public c::Adapter {
public:
  MuseAdapter(std::shared_ptr<Engine> engine,
              std::vector<std::int32_t> stop_ids, c::Identity identity)
      : engine_(std::move(engine)),
        stop_ids_(std::move(stop_ids)),
        identity_(std::move(identity)),
        components_{
            {{1}, 1, c::ComponentKind::kPrivateState, 0, 0, kMetadataBytes}} {}

  std::vector<c::BackingClass> BackingPlan(std::size_t ram) const override {
    // Same bounded pinned-backing geometry as the other text extensions; the
    // pool exists because the resource provider requires a plan.
    constexpr std::size_t page = 65536, metadata_per_block = 1024,
                          header = 4096;
    const auto payload = ram > (4U << 20U) ? (ram - (4U << 20U)) / 10 * 9 : 0;
    const auto blocks =
        payload > header ? (payload - header) / (page + metadata_per_block) : 0;
    return blocks
               ? std::vector<c::BackingClass>{{page, blocks,
                                               header +
                                                   blocks * metadata_per_block}}
               : std::vector<c::BackingClass>{};
  }
  c::Capabilities GetCapabilities() const override { return {}; }
  std::span<const c::ComponentDescriptor> Components() const override {
    return components_;
  }
  c::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<c::Slot> CreateSlot(c::MutationGuard&) override {
    if (live_.fetch_add(1) != 0) {
      --live_;
      throw std::logic_error(
          "Muse-Glimmer serves one session (use --sessions 1)");
    }
    return std::make_unique<MuseSlot>(engine_, stop_ids_, live_);
  }
  // The host always sees an empty slot: reuse is the session's own business.
  std::vector<c::ComponentPosition> Positions(const c::Slot&) const override {
    return {{components_[0].id, 0}};
  }
  std::vector<c::Rows> PlanPrefill(const c::Slot&, c::Rows first,
                                   c::Rows end) const override {
    if (first > end)
      throw std::invalid_argument("invalid Muse-Glimmer prefill range");
    return first < end ? std::vector<c::Rows>{end} : std::vector<c::Rows>{};
  }
  void BeginRestore(c::Slot&, std::span<const c::ComponentPosition>) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion CapturePrivate(const c::Slot&, c::ComponentId,
                               std::span<std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion CopyRowsOut(const c::Slot&, c::ComponentId, c::Rows, c::Rows,
                            std::span<std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion CopyRowsIn(c::Slot&, c::ComponentId, c::Rows, c::Rows,
                           std::span<const std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion LoadPrivate(c::Slot&, c::ComponentId,
                            std::span<const std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  bool Validate(c::Slot&, std::span<const c::ComponentPosition>) override {
    return false;
  }
  // The slot is always ready for a cold prefill: Session compares content, so
  // keeping the engine's history here is correct and keeps prefix reuse.
  bool Invalidate(c::Slot&) noexcept override { return true; }

private:
  std::shared_ptr<Engine> engine_;
  std::vector<std::int32_t> stop_ids_;
  c::Identity identity_;
  std::vector<c::ComponentDescriptor> components_;
  std::atomic<int> live_{0};
};

struct RunnerState final : e::TextRunnerState {
  explicit RunnerState(MuseSlot& value) : slot(value) {}
  void Invalidate() noexcept override {
    // Nothing to discard: the next prefill reuses what still matches.
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  e::TextRunnerMeasuredResources MeasuredResources() const noexcept override {
    return {.per_request_state_bytes =
                slot.engine_->ContextLimit() * kStateBytesPerToken,
            .temporary_scratch_bytes = std::nullopt};
  }
  MuseSlot& slot;
  CancellationCheck cancelled;
  std::shared_ptr<const ImageContext> image;
};
RunnerState& State(e::TextRunnerState& state) {
  return dynamic_cast<RunnerState&>(state);
}
const RunnerState& State(const e::TextRunnerState& state) {
  return dynamic_cast<const RunnerState&>(state);
}

std::uint64_t Digest(const std::vector<PromptRow>& rows) {
  std::uint64_t hash = 1469598103934665603ULL;
  const auto mix = [&](const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
      hash ^= p[i];
      hash *= 1099511628211ULL;
    }
  };
  for (const auto& row : rows) {
    mix(&row.index, sizeof(row.index));
    mix(row.row.data(), row.row.size() * sizeof(float));
  }
  return hash;
}

class Runner final : public e::HipTextModelRunner {
public:
  Runner(const e::TextRunnerOptions& options, std::unique_ptr<ModelFiles> files,
         std::shared_ptr<Engine> engine, std::size_t context)
      : files_(std::move(files)),
        engine_(std::move(engine)),
        tokenizer_(options.model_path),
        context_(context),
        vocabulary_(files_->config().text.vocab) {
    if (tokenizer_.VocabularySize() > vocabulary_)
      throw std::invalid_argument(
          "Muse-Glimmer tokenizer exceeds checkpoint vocabulary");
    for (const auto id : files_->generation().eos)
      stop_ids_.push_back(static_cast<std::int32_t>(id));
    image_hook_ = CreateImageHook(*files_, *engine_, &image_error_);
    const auto material =
        std::string(kStateAbi) + "\nctx=" + std::to_string(context_) +
        "\nbytes=" + std::to_string(files_->total_tensor_bytes()) + "\n";
    identity_.assign(material.begin(), material.end());
  }

  e::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "muse-glimmer-30b",
            .state_abi = kStateAbi,
            .max_context = static_cast<std::uint32_t>(context_),
            .capabilities = {.supports_vision = image_hook_ != nullptr,
                             .incremental_prefill = false,
                             .final_token_advance_required = true,
                             .incremental_text_is_exact = true,
                             .prefix_reuse = false,
                             .prefill_alignment = context_},
            .sampling_defaults = SamplingDefaultsFor(files_->generation()),
            .scheduling = {context_, 1, 1}};
  }
  e::TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t weights = 0;
    for (const auto role :
         {Role::kEmbedTokens, Role::kFinalNorm, Role::kLmHead})
      weights += files_->Find(role).bytes;
    for (std::size_t layer = 0; layer < kLayerCount; ++layer)
      for (const auto role :
           {Role::kInputNorm, Role::kQProj, Role::kKProj, Role::kVProj,
            Role::kAttnGate, Role::kOProj, Role::kPostAttnNorm,
            Role::kPreFfNorm, Role::kGateProj, Role::kUpProj, Role::kDownProj,
            Role::kPostFfNorm})
        weights += files_->Find(role, static_cast<int>(layer)).bytes;
    const auto state = context_ * kStateBytesPerToken;
    // Nothing is ever captured (prefix_reuse is false, every transfer is
    // refused), so the RAM prompt cache holds nothing. With a zero claim,
    // Gufo 0.41.0 refuses the load whenever its RAM cache is on: `gufo serve
    // llm` without `--cache-ram-bytes off`, and always `gufo prompt` and
    // `gufo chat`, which have no such option. A small fixed claim keeps that
    // admission satisfied at the cost of kRamCacheFloor of host memory.
    return {.resident_weights_bytes = weights,
            .state_capacity_bytes = std::nullopt,
            .per_request_state_bytes = state,
            .temporary_scratch_bytes = std::size_t{1} << 30U,
            .retained_snapshot_capacity_bytes = kRamCacheFloor,
            .retained_snapshot_ceiling_bytes = kRamCacheFloor,
            .requires_device_runtime_lock = true,
            .prompt_state_bytes_per_token = kStateBytesPerToken,
            .prompt_admission_budget_bytes = std::nullopt,
            .prompt_admission_available_bytes = {},
            .demand_mapped_state_bytes = std::nullopt};
  }
  std::vector<e::TextExecutionPlan> SupportedPlans() const override {
    return {{e::TextExecutionPlanKind::kSerial, 1}};
  }
  std::shared_ptr<const s::ConstraintVocabulary> BuildConstraintVocabulary()
      const override {
    return std::make_shared<s::ConstraintVocabulary>(
        tokenizer_.VocabularySize(), [&](std::uint32_t id) {
          return s::ConstraintVocabulary::Piece{
              tokenizer_.Pieces().at(id),
              std::find(stop_ids_.begin(), stop_ids_.end(),
                        static_cast<std::int32_t>(id)) != stop_ids_.end()};
        });
  }
  std::uint32_t VocabularySize() const override {
    return tokenizer_.VocabularySize();
  }
  std::vector<Token> Tokenize(std::string_view text) const override {
    return CheckedTokens(tokenizer_.Encode(text, false), vocabulary_);
  }

  // Text prompts. Requests the model path does not serve are refused with a
  // clear message before any device work.
  std::optional<std::vector<Token>> RenderAndTokenize(
      const e::ChatRequest& request) const override {
    RefuseUnsupported(request);
    for (const auto& message : request.messages)
      if (!message.images.empty())
        throw std::invalid_argument(
            "Muse-Glimmer image prompts are prepared through PreparePrompt");
    return Fit(CheckedTokens(
        tokenizer_.Encode(tokenizer_.RenderChat(request), false), vocabulary_));
  }
  std::optional<e::TextPreparedPrompt> PreparePrompt(
      const e::ChatRequest& request) const override {
    RefuseUnsupported(request);
    const bool has_images =
        std::any_of(request.messages.begin(), request.messages.end(),
                    [](const auto& m) { return !m.images.empty(); });
    if (!has_images) {
      auto tokens = RenderAndTokenize(request);
      return e::TextPreparedPrompt{std::move(*tokens), {}};
    }
    if (!image_hook_)
      throw std::invalid_argument(
          image_error_.empty() ? "Muse-Glimmer image input is not available"
                               : image_error_);
    const auto rendered =
        tokenizer_.Encode(tokenizer_.RenderChat(request), false);
    auto prompt = image_hook_->Prepare(request, rendered);
    auto tokens = Fit(CheckedTokens(prompt.ids, vocabulary_));
    auto context = std::make_shared<ImageContext>();
    context->rows = std::move(prompt.rows);
    const auto digest = Digest(context->rows);
    for (unsigned i = 0; i < 8; ++i)
      context->cache_identity.push_back((digest >> (i * 8)) & 255U);
    return e::TextPreparedPrompt{std::move(tokens), std::move(context)};
  }
  std::optional<std::size_t> CountPromptTokens(
      const e::ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }
  std::optional<std::string> RenderPrompt(
      const e::ChatRequest& request) const override {
    return tokenizer_.RenderChat(request);
  }
  void SetPromptContext(
      e::TextRunnerState& state,
      std::shared_ptr<const e::TextPromptContext> context) const override {
    if (!context) {
      State(state).image.reset();
      return;
    }
    auto image = std::dynamic_pointer_cast<const ImageContext>(context);
    if (!image)
      throw std::invalid_argument("not a Muse-Glimmer prompt context");
    State(state).image = std::move(image);
  }
  std::string Decode(std::span<const Token> tokens) const override {
    return tokenizer_.Decode(
        std::vector<std::int32_t>(tokens.begin(), tokens.end()), false);
  }

  std::unique_ptr<e::ComponentCacheResources> CreateComponentCacheResources(
      c::ResourceLedger& ledger, std::size_t) const override {
    return Resources(ledger, 1);
  }
  std::unique_ptr<e::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      c::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    if (sessions != 1)
      throw std::invalid_argument(
          "Muse-Glimmer serves one session (use --sessions 1)");
    return Resources(ledger, sessions);
  }
  std::unique_ptr<e::TextRunnerState> BindComponentState(
      c::Adapter&, c::Slot& slot) const override {
    return std::make_unique<RunnerState>(dynamic_cast<MuseSlot&>(slot));
  }
  // The host calls this after every restore and after every cold start, with
  // the position it restored. Nothing is ever restored here (every transfer is
  // refused), so the only position it can report is 0: the slot is then cold
  // for the host, and Session keeps or truncates the engine's history by
  // content on the next prefill.
  void ReconcileComponentState(e::TextRunnerState&,
                               std::size_t position) const override {
    if (position != 0)
      throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  bool HasDecodeFrontier(const e::TextRunnerState& value) const override {
    return State(value).slot.session.HasFrontier();
  }
  bool CanContinue(const e::TextRunnerState&, std::size_t) const override {
    return false;
  }
  std::size_t CheckpointPosition(
      const e::TextRunnerState& value) const override {
    return State(value).slot.session.Length();
  }

  e::TextPrefillStep Prefill(e::TextRunnerState& value,
                             std::span<const Token> prompt, std::size_t offset,
                             std::size_t budget) const override {
    auto& state = State(value);
    if (offset != 0 || prompt.empty() || budget < prompt.size() ||
        prompt.size() > context_)
      throw std::invalid_argument(
          "Muse-Glimmer requires whole-prompt prefill within the configured "
          "context");
    Prompt request;
    request.ids = CheckedIds(prompt, vocabulary_);
    if (state.image) {
      request.rows = state.image->rows;
      for (const auto& row : request.rows)
        if (row.index >= prompt.size())
          throw std::invalid_argument("Muse-Glimmer image row outside prompt");
    }
    std::lock_guard lock(execution_mutex_);
    const auto cancelled = [&state] {
      return state.cancelled && state.cancelled();
    };
    state.slot.session.Prefill(request, cancelled);
    state.slot.prompt_tokens = prompt.size();
    return {prompt.size(), true};
  }
  e::TextDecodeSelection SelectNext(e::TextRunnerState& value,
                                    s::SamplerState& sampler) const override {
    auto& state = State(value);
    std::lock_guard lock(execution_mutex_);
    const auto logits = state.slot.session.Logits();
    const auto pick = SelectToken(
        logits, tokenizer_.VocabularySize(), sampler,
        [&](std::int32_t id) { return state.slot.session.IsStop(id); },
        value.stop_at_eos());
    return {
        .stop = pick.stop,
        .token = static_cast<Token>(pick.token),
        .piece = pick.stop ? std::string{} : tokenizer_.Pieces().at(pick.token),
        .logprobs = pick.logprobs};
  }
  void Advance(e::TextRunnerState& value, Token token) const override {
    auto& state = State(value);
    if (token >= vocabulary_)
      throw std::invalid_argument(
          "Muse-Glimmer decode token outside vocabulary");
    std::lock_guard lock(execution_mutex_);
    state.slot.session.Advance(static_cast<std::int32_t>(token), [&state] {
      return state.cancelled && state.cancelled();
    });
  }

private:
  void RefuseUnsupported(const e::ChatRequest& request) const {
    if (!request.tools.empty())
      throw std::invalid_argument(
          "Muse-Glimmer does not support tool calling in this release");
    for (const auto& message : request.messages)
      if (!message.tool_calls.empty() || message.role == e::ChatRole::kTool)
        throw std::invalid_argument(
            "Muse-Glimmer does not support tool calls or tool messages in "
            "this release");
  }
  std::vector<Token> Fit(std::vector<Token> tokens) const {
    if (tokens.empty() || tokens.size() > context_)
      throw std::invalid_argument(
          "Muse-Glimmer prompt does not fit the configured context of " +
          std::to_string(context_) + " tokens (raise --muse-ctx, at most " +
          std::to_string(kMaxContext) + ")");
    return tokens;
  }
  std::unique_ptr<e::ComponentCacheResources> Resources(
      c::ResourceLedger& ledger, std::size_t sessions) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return e::HostSnapshotCeilingBytes(); };
    const auto transfers = gufo::hip::PlanComponentTransfers(sessions);
    hooks.transfer_streams = transfers.native_streams;
    hooks.transfer_leases = transfers.leases;
    hooks.warn = [](std::string_view message) {
      std::fprintf(stderr, "[muse_glimmer cache] %.*s\n", int(message.size()),
                   message.data());
    };
    hooks.info = hooks.warn;
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<MuseAdapter>(engine_, stop_ids_, identity_), ledger,
        std::move(hooks));
  }

  std::unique_ptr<ModelFiles> files_;
  std::shared_ptr<Engine> engine_;
  Tokenizer tokenizer_;
  std::size_t context_;
  std::size_t vocabulary_;
  std::vector<std::int32_t> stop_ids_;
  std::shared_ptr<const ImageHook> image_hook_;
  std::string image_error_;
  c::Identity identity_;
  mutable std::mutex execution_mutex_;
};
}  // namespace

std::shared_ptr<e::TextModelRunner> CreateRunner(
    const e::TextRunnerOptions& options, std::string* error) {
  try {
    // Refuse unsupported controls before opening files or touching the device.
    if (options.enable_yarn)
      throw std::invalid_argument("Muse-Glimmer does not implement YaRN");
    if (options.speculative.backend != e::TextSpeculativeBackend::kDisabled)
      throw std::invalid_argument(
          "Muse-Glimmer has no drafter in this release (no --speculative)");
    if (options.session_count != 1)
      throw std::invalid_argument(
          "Muse-Glimmer serves one session (use --sessions 1)");
    std::optional<std::int64_t> muse_ctx;
    if (const auto* value =
            e::FindOption<std::int64_t>(options.provider_options, "--muse-ctx"))
      muse_ctx = *value;
    const auto context = ResolveContext(muse_ctx, options.max_context);
    auto files = std::make_unique<ModelFiles>(options.model_path);
    if (context > files->config().text.max_positions)
      throw std::invalid_argument(
          "Muse-Glimmer context exceeds model configuration");
    std::string engine_error;
    std::shared_ptr<Engine> engine(
        CreateEngine(*files, context, &engine_error));
    if (!engine)
      throw std::runtime_error(engine_error.empty()
                                   ? "Muse-Glimmer engine could not be created"
                                   : engine_error);
    return std::make_shared<Runner>(options, std::move(files),
                                    std::move(engine), context);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

}  // namespace muse_glimmer
