#include <shelf/runtime/continuous_batcher.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_options.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/tp/tp_argmax.h>
#include <shelf/inference/execution/selectors/gdn_conv_selector.h>
#include <shelf/inference/execution/selectors/gdn_recurrence_selector.h>
#include <shelf/runtime/dflash2/dflash2_adaptive_batch.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/runtime_request.h>
#include <shelf/runtime/spec/spec_decode.h>
#include <shelf/runtime/spec/spec_verify_options.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/runtime/executor.h>
#include <shelf/kernels/dflash2/feature_concat.h>
#include <shelf/kernels/arch/gdn/recurrence.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <thread>

namespace shelf {
namespace runtime {

namespace {

constexpr uint32_t kDFlash2MixedBatchMaxVerifyRequests = 64u;

constexpr bool dflash2_mixed_batch_enabled() noexcept { return true; }

}

struct ContinuousBatcher::DFlash2RoundState {
    double hybrid_proposal_ms = 0.0;
    uint32_t adaptive_batch_size = 0u;
    uint32_t verify_budget = 0u;
    bool auto_ar_fallback = false;
    std::vector<DFlash2SpecBatchSlot> slots;
    std::vector<RuntimeRequest*> slot_requests;
    std::vector<bool> slot_used_ngram;
    std::unordered_map<uint64_t, uint32_t> granted_pages;
    uint32_t other_decoding_requests = 0u;
    std::vector<DFlash2SpecTiming> timing_before;
    timespec host_start{};
    std::chrono::steady_clock::time_point host_wall_start{};
};

ContinuousBatcher::ContinuousBatcher(
    Executor& executor,
    SequenceSlotPool& seq_pool,
    GdnStatePool& gdn_pool,
    PagedKVPool& kv_pool,
    ContinuousBatcherConfig config,
    hipStream_t stream)
    : executor_(executor),
      seq_pool_(seq_pool),
      gdn_pool_(gdn_pool),
      kv_pool_(kv_pool),
      config_(config),
      stream_(stream),
      capacity_(kv_pool.num_pages()) {
    if (config_.enable_muse_reasoning_guard && executor_.model.geometry.vocab_size > 0u) {
        const uint32_t words =
            static_cast<uint32_t>((executor_.model.geometry.vocab_size + 31u) / 32u);
        const std::size_t mask_bytes = static_cast<std::size_t>(words) * sizeof(uint32_t);
        int dev = -1;
        if (hipGetDevice(&dev) == hipSuccess && dev >= 0) {
            uint32_t* p = nullptr;
            uint32_t* hp = nullptr;
            if (hipMalloc(reinterpret_cast<void**>(&p), mask_bytes) == hipSuccess) {
                if (hipHostMalloc(reinterpret_cast<void**>(&hp), mask_bytes,
                                  hipHostMallocDefault) == hipSuccess) {
                    muse_ban_mask_dev_ = p;
                    muse_ban_mask_host_pinned_ = hp;
                    muse_ban_mask_words_ = words;
                    muse_ban_mask_device_ = dev;
                    std::fill(hp, hp + words, 0xFFFFFFFFu);
                } else {
                    (void)hipFree(p);
                }
            }
        }
    }
    {
        const uint32_t tok_cap = std::max<uint32_t>(
            std::max<uint32_t>(executor_.config.max_batch_rows, config_.max_scheduled_requests),
            64u);
        int dev = -1;
        if (hipGetDevice(&dev) == hipSuccess && dev >= 0) {
            int32_t* tp = nullptr;
            if (hipHostMalloc(reinterpret_cast<void**>(&tp),
                              static_cast<std::size_t>(tok_cap) * sizeof(int32_t),
                              hipHostMallocDefault) == hipSuccess) {
                dflash_tokens_host_pinned_ = tp;
                dflash_tokens_host_pinned_cap_ = tok_cap;
                dflash_tokens_host_pinned_device_ = dev;
            }
        }
    }
}

ContinuousBatcher::~ContinuousBatcher() noexcept {
    (void)spec_coordinator_.shutdown();
    shutdown_ngram_verify();
    shutdown_muse_ban_mask();
}

void ContinuousBatcher::shutdown_muse_ban_mask() noexcept {
    if (muse_ban_mask_dev_ != nullptr || muse_ban_mask_host_pinned_ != nullptr ||
        dflash_tokens_host_pinned_ != nullptr) {
        int prev_dev = -1;
        const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
        if (muse_ban_mask_device_ >= 0) (void)hipSetDevice(muse_ban_mask_device_);
        if (muse_ban_mask_dev_ != nullptr) {
            (void)hipFree(muse_ban_mask_dev_);
            muse_ban_mask_dev_ = nullptr;
        }
        if (muse_ban_mask_host_pinned_ != nullptr) {
            (void)hipHostFree(muse_ban_mask_host_pinned_);
            muse_ban_mask_host_pinned_ = nullptr;
        }
        muse_ban_mask_words_ = 0u;
        muse_ban_mask_device_ = -1;
        if (dflash_tokens_host_pinned_ != nullptr) {
            if (dflash_tokens_host_pinned_device_ >= 0) {
                (void)hipSetDevice(dflash_tokens_host_pinned_device_);
            }
            (void)hipHostFree(dflash_tokens_host_pinned_);
            dflash_tokens_host_pinned_ = nullptr;
            dflash_tokens_host_pinned_cap_ = 0u;
            dflash_tokens_host_pinned_device_ = -1;
        }
        if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    }
}

const uint32_t* ContinuousBatcher::prepare_muse_ban_mask(
    const MuseReasoningGuardRequestState& guard) {
    if (muse_ban_mask_dev_ == nullptr || muse_ban_mask_host_pinned_ == nullptr ||
        muse_ban_mask_words_ == 0u || !guard.has_active_ban_tokens()) {
        return nullptr;
    }
    std::fill(muse_ban_mask_host_pinned_, muse_ban_mask_host_pinned_ + muse_ban_mask_words_,
              0xFFFFFFFFu);
    const uint64_t vocab = executor_.model.geometry.vocab_size;
    for (uint32_t i = 0u; i < guard.ban_count; ++i) {
        const int32_t tok = guard.ban_tokens[i];
        if (tok >= 0 && static_cast<uint64_t>(tok) < vocab) {
            const uint32_t word = static_cast<uint32_t>(tok) >> 5u;
            const uint32_t bit = static_cast<uint32_t>(tok) & 31u;
            muse_ban_mask_host_pinned_[word] &= ~(1u << bit);
        }
    }
    const hipError_t err = hipMemcpyAsync(
        muse_ban_mask_dev_, muse_ban_mask_host_pinned_,
        static_cast<std::size_t>(muse_ban_mask_words_) * sizeof(uint32_t),
        hipMemcpyHostToDevice, stream_);
    if (err != hipSuccess) return nullptr;
    return muse_ban_mask_dev_;
}

Status ContinuousBatcher::maybe_handle_muse_rollback(RuntimeRequest& request) {
    if (request.state != RequestState::Active || !request.muse_guard.rollback_enabled()) {
        return Status::make_ok();
    }
    if (tp_batch_hook_ != nullptr) {
        return Status::make_ok();
    }
    ::shelf::state::IStatePool* swa_pool =
        executor_.state_pools.find(::shelf::state::kStateIdSwaRing);
    if (request.muse_guard.should_capture_anchor(request.generated_tokens)) {
        if (swa_pool != nullptr && swa_pool->checkpoint_bytes() > 0u) {
            request.muse_guard.anchor_swa_buf.resize(
                static_cast<std::size_t>(swa_pool->checkpoint_bytes()));
            const Status cap_st = swa_pool->capture_checkpoint_at_boundary(
                request.sequence.slot, swa_pool, request.sequence.slot,
                request.sequence.position, request.muse_guard.anchor_swa_buf.data(), stream_);
            if (!cap_st.ok()) {
                request.muse_guard.release_buffers();
                return cap_st;
            }
            (void)hipStreamSynchronize(stream_);
        }
        const int32_t pending = (request.dflash != nullptr && request.dflash->ready)
            ? request.dflash->pending_token
            : request.pending_decode_token;
        request.muse_guard.record_anchor(
            request.sequence.position,
            static_cast<uint32_t>(request.generated.size()),
            pending);
        invoke_muse_sidecar_capture_anchor();
        record_muse_rollback_anchor_stat();
        return Status::make_ok();
    }

    const int sidecar_action = request.muse_guard.in_thinking
        ? invoke_muse_sidecar_decision(true)
        : kMuseSidecarActionContinue;
    const MuseRollbackReason rb_reason =
        request.muse_guard.evaluate_rollback_trigger(request.generated_tokens, sidecar_action);
    if (rb_reason == MuseRollbackReason::None) {
        return Status::make_ok();
    }
    if (request.muse_guard.anchor_generated_len >= request.generated.size() ||
        request.muse_guard.anchor_kv_pos > request.sequence.position) {
        record_muse_rollback_skipped_unsafe_stat();
        return Status::make_ok();
    }

    const int32_t rejected = request.generated[request.muse_guard.anchor_generated_len];
    request.sequence.position = request.muse_guard.anchor_kv_pos;
    const Status trim_st =
        spec_trim_kv_to_position(request.sequence, config_.page_tokens, stream_);
    if (!trim_st.ok()) return trim_st;

    if (swa_pool != nullptr && !request.muse_guard.anchor_swa_buf.empty()) {
        const Status rst_st = swa_pool->restore_checkpoint_at_boundary(
            request.sequence.slot, request.muse_guard.anchor_kv_pos,
            request.muse_guard.anchor_swa_buf.data(), stream_);
        if (!rst_st.ok()) return rst_st;
    }

    request.generated.resize(request.muse_guard.anchor_generated_len);
    request.generated_tokens = request.muse_guard.anchor_generated_len;
    if (request.dflash != nullptr && request.dflash->ready &&
        request.dflash->decoder != nullptr) {
        request.dflash->pending_token = request.muse_guard.anchor_pending_decode_token;
        request.pending_decode_token = -1;
        auto& dec = *request.dflash->decoder;
        dec.token_history.assign(request.input_tokens.begin(), request.input_tokens.end());
        dec.token_history.insert(dec.token_history.end(),
                                 request.generated.begin(), request.generated.end());
        dec.sample_index = request.generated_tokens;
        if (dec.context != nullptr) {
            dec.context->length = 0u;
            dec.context->next_position = 0u;
        }
    } else {
        request.pending_decode_token = request.muse_guard.anchor_pending_decode_token;
    }
    if (config_.ngram.enabled) {
        request.ngram.configure(config_.ngram);
        request.ngram.ingest_span(request.input_tokens);
        request.ngram.ingest_span(request.generated);
    }
    invoke_muse_sidecar_restore_anchor();
    request.muse_guard.apply_rollback_state(rejected, rb_reason);
    record_muse_rollback_stat(rb_reason);
    return Status::make_ok();
}

Result<uint64_t> ContinuousBatcher::submit(
    std::vector<int32_t> input_tokens, uint32_t max_new_tokens) {
    return submit(std::move(input_tokens), max_new_tokens, SamplingConfig{},
                  dflash2_available());
}

Result<uint64_t> ContinuousBatcher::submit(
    std::vector<int32_t> input_tokens,
    uint32_t max_new_tokens,
    const SamplingConfig& sampling) {
    return submit(std::move(input_tokens), max_new_tokens, sampling,
                  dflash2_available());
}

Result<uint64_t> ContinuousBatcher::submit(
    std::vector<int32_t> input_tokens,
    uint32_t max_new_tokens,
    const SamplingConfig& sampling,
    bool speculative_decode) {
    return submit(std::move(input_tokens), max_new_tokens, sampling,
                  speculative_decode, ThinkingBudget{});
}

Result<uint64_t> ContinuousBatcher::submit(
    std::vector<int32_t> input_tokens,
    uint32_t max_new_tokens,
    const SamplingConfig& sampling,
    const ThinkingBudget& thinking,
    const scheduling::PostThinkingSampling& post_thinking) {
    return submit(std::move(input_tokens), max_new_tokens, sampling,
                  dflash2_available(), thinking, post_thinking);
}

Result<uint64_t> ContinuousBatcher::submit(
    std::vector<int32_t> input_tokens,
    uint32_t max_new_tokens,
    const SamplingConfig& sampling,
    bool speculative_decode,
    const ThinkingBudget& thinking,
    const scheduling::PostThinkingSampling& post_thinking) {
    if (input_tokens.empty()) {
        return Status::invalid_argument("submit requires at least one input token",
                                        __FILE__, __LINE__);
    }
    const Status sampling_status = validate_sampling_config(sampling);
    if (!sampling_status.ok()) {
        return sampling_status;
    }
    const Status post_thinking_status = validate_post_thinking_sampling(post_thinking, executor_.model.geometry.vocab_size);
    if (!post_thinking_status.ok()) {
        return post_thinking_status;
    }
    const Status thinking_status = validate_thinking_budget(
        thinking, max_new_tokens, executor_.model.geometry.vocab_size);
    if (!thinking_status.ok()) {
        return thinking_status;
    }
    if (static_cast<uint64_t>(input_tokens.size()) + max_new_tokens > config_.max_seq_len) {
        return Status::out_of_range("input_tokens + max_new_tokens exceeds max_seq_len",
                                    __FILE__, __LINE__);
    }
    if (speculative_decode && !dflash2_available()) {
        return Status::invalid_state("speculative decode requires a DFlash2 binding",
                                     __FILE__, __LINE__);
    }
    auto max_kv_tokens = compute_max_kv_tokens(
        static_cast<uint32_t>(input_tokens.size()), max_new_tokens);
    if (!max_kv_tokens.ok()) {
        return max_kv_tokens.status();
    }
    const uint32_t max_kv_pages =
        kv_pages_for_tokens(max_kv_tokens.value(), config_.page_tokens);
    if (max_kv_pages > kv_pool_.num_pages()) {
        return Status::out_of_range(
            "request max_kv_pages exceeds kv pool capacity", __FILE__, __LINE__);
    }
    RuntimeRequest request;
    request.id = next_id_++;
    request.input_tokens = std::move(input_tokens);
    request.max_new_tokens = max_new_tokens;
    request.sampling = sampling;
    request.post_thinking.reset_for_prompt(
        post_thinking, request.input_tokens.data(), request.input_tokens.size());
    request.max_kv_tokens = max_kv_tokens.value();
    request.max_kv_pages = max_kv_pages;
    request.speculative_decode = speculative_decode;
    request.thinking = thinking;
    if (config_.ngram.enabled) {
        request.ngram.bind_shared_cache(shared_ngram_cache_.get(), request.id);
        request.ngram.configure(config_.ngram);
        request.ngram.ingest_span(request.input_tokens);
    }
    if (ja_langmix_guard_enabled()) {
        request.langmix.reset_for_prompt(request.input_tokens, post_thinking.enabled
            ? post_thinking.close_token : request.thinking.close_token);
        request.sampling.langmix_guard_flags = request.langmix.active_flags();
    }
    if (config_.enable_muse_reasoning_guard) {
        request.muse_guard.reset_for_prompt(
            request.input_tokens, request.max_new_tokens, false, muse_reasoning_guard_config());
        if (request.muse_guard.active) {
            invoke_muse_sidecar_reasoning_context(
                request.muse_guard.in_thinking, 0u, request.max_new_tokens);
        }
    }

    requests_.push_back(std::move(request));
    request_index_[requests_.back().id] = std::prev(requests_.end());
    return requests_.back().id;
}

Status ContinuousBatcher::set_dflash2(const DFlash2BatcherBinding& binding) {
    if (binding.config == nullptr || binding.executor == nullptr ||
        binding.batch == nullptr || binding.arena == nullptr ||
        binding.sessions == nullptr) {
        return Status::invalid_argument(
            "dflash2 binding requires config / executor / batch / arena / sessions",
            __FILE__, __LINE__);
    }
    if (binding.num_drafts == 0u ||
        binding.num_drafts > binding.config->max_draft_tokens()) {
        return Status::invalid_argument("dflash2 binding num_drafts out of range",
                                        __FILE__, __LINE__);
    }
    if (binding.sessions->capacity() == 0u) {
        return Status::invalid_argument("dflash2 session pool is empty", __FILE__,
                                        __LINE__);
    }
    dflash_ = binding;
    dflash_.batch->adaptive = binding.adaptive;
    return Status::make_ok();
}

bool supports_ngram_history_layout(const GdnStatePoolDeviceView& gdn) {
    if (gdn.num_gdn_states == 0u) return false;
    const uint64_t value_width = static_cast<uint64_t>(gdn.num_v_heads) * gdn.head_v;
    const uint64_t key_pair = 2ull * gdn.head_k;
    if (key_pair == 0u || value_width >= gdn.conv_dim || (gdn.conv_dim - value_width) % key_pair != 0u) {
        return false;
    }
    const uint32_t key_heads = static_cast<uint32_t>((gdn.conv_dim - value_width) / key_pair);
    const auto conv = execution::select_gdn_conv_implementation(
        {ValueDType::BF16, ValueDType::F32, gdn.conv_dim, gdn.conv_history, 1u, 1u, 1u});
    const auto recurrence = execution::select_gdn_recurrence_implementation(
        {1u, 1u, 1u, key_heads, gdn.num_v_heads, gdn.head_k, gdn.head_v});
    return conv == execution::GdnConvImplementation::Optimized &&
           recurrence == execution::GdnRecurrenceImplementation::Optimized;
}

bool supports_ngram_history(const GdnStatePoolDeviceView& gdn) {
    if (gdn.recurrent_base == nullptr) return true;
    return supports_ngram_history_layout(gdn);
}

Status ContinuousBatcher::set_spec_drafter(std::unique_ptr<spec::ISpecDrafter> drafter) {
    return spec_coordinator_.attach_drafter(std::move(drafter));
}

Status ContinuousBatcher::set_ngram_verify(
    gpu::GpuArena* arena,
    const std::vector<NgramVerifyRankBinding>* rank_bindings) {
    shutdown_ngram_verify();
    ngram_verify_.arena = arena;
    ngram_verify_.bindings.clear();
    if (rank_bindings != nullptr) {
        ngram_verify_.bindings = *rank_bindings;
    }
    if (!supports_ngram_history(gdn_pool_.device_view()) ||
        std::any_of(ngram_verify_.bindings.begin(), ngram_verify_.bindings.end(),
            [](const auto& rank) { return rank.pool && !supports_ngram_history(rank.pool->device_view()); })) {
        config_.ngram.enabled = false;
    }
    return Status::make_ok();
}

OnlineNgramStats ContinuousBatcher::ngram_stats() const noexcept {
    OnlineNgramStats total = completed_ngram_stats_;
    for (const RuntimeRequest& request : requests_) {
        if (!request.ngram_stats_committed) {
            total += request.ngram.stats();
        }
    }
    return total;
}

Status ContinuousBatcher::cancel(uint64_t id) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) {
        return Status::invalid_argument("unknown request id", __FILE__, __LINE__);
    }
    RuntimeRequest& request = *it->second;
    if (request.state == RequestState::Finished) {
        return Status::make_ok();
    }

    return finish_request(request, request.state == RequestState::Releasing ? request.finish_reason
                                                                           : FinishReason::Cancelled, stream_);
}

Status ContinuousBatcher::retire(uint64_t id) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) {
        return Status::invalid_argument("unknown request id", __FILE__, __LINE__);
    }
    if (it->second->state != RequestState::Finished || it->second->sequence.is_allocated() ||
        it->second->claim_registered || it->second->mirror_registered || it->second->dflash) {
        return Status::invalid_state("cannot retire a non-finished request",
                                     __FILE__, __LINE__);
    }
    requests_.erase(it->second);
    request_index_.erase(it);
    return Status::make_ok();
}

Status ContinuousBatcher::cancel_all() {
    Status first_error = Status::make_ok();
    for (auto& request : requests_) {
        if (request.state != RequestState::Finished) {
            auto st = cancel(request.id);
            if (!st.ok() && first_error.ok()) {
                first_error = st;
            }
        }
    }
    return first_error;
}

const RuntimeRequest* ContinuousBatcher::request(uint64_t id) const {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) {
        return nullptr;
    }
    return &*it->second;
}

Status ContinuousBatcher::set_token_bitmask(uint64_t id, const uint32_t* mask,
                                             bool waiting) {
    auto it = request_index_.find(id);
    if (it == request_index_.end() || it->second->state == RequestState::Finished) {
        return Status::invalid_argument("request is not active", __FILE__, __LINE__);
    }
    it->second->token_bitmask = mask;
    it->second->waiting_for_token_bitmask = waiting;
    return Status::make_ok();
}

Status ContinuousBatcher::set_structured_dflash(uint64_t id, bool delayed, int32_t close_token) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) return Status::invalid_argument("request not found", __FILE__, __LINE__);
    it->second->structured_dflash = true;
    it->second->grammar_delayed = delayed;
    it->second->grammar_close_token = close_token;
    return Status::make_ok();
}

Status ContinuousBatcher::activate_grammar(uint64_t id) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) return Status::invalid_argument("request not found", __FILE__, __LINE__);
    it->second->grammar_delayed = false;
    return Status::make_ok();
}

Status ContinuousBatcher::set_draft_masks(uint64_t id, uint64_t round, const uint32_t* mask,
                                          uint32_t stride, uint32_t valid_prefix) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) return Status::invalid_argument("request not found", __FILE__, __LINE__);
    RuntimeRequest& request = *it->second;
    if (request.draft_mask_state != DraftMaskState::PendingMask || request.draft_round_id != round ||
        mask == nullptr || stride == 0u || valid_prefix > request.pending_drafts.size())
        return Status::invalid_argument("unexpected draft masks", __FILE__, __LINE__);
    request.draft_bitmask = mask;
    request.draft_mask_stride = stride;
    request.draft_valid_prefix = valid_prefix;
    request.draft_mask_state = DraftMaskState::Ready;
    request.waiting_for_token_bitmask = false;
    return Status::make_ok();
}

Status ContinuousBatcher::set_external_request_id(uint64_t id,
                                                  int64_t external_request_id) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) {
        return Status::invalid_argument("request id not found", __FILE__, __LINE__);
    }
    it->second->external_request_id = external_request_id;
    return Status::make_ok();
}

Status ContinuousBatcher::set_ignore_eos(uint64_t id, bool ignore_eos) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) {
        return Status::invalid_argument("request id not found", __FILE__, __LINE__);
    }
    auto& request = *it->second;
    request.ignore_eos = ignore_eos;
    if (request.dflash && request.dflash->decoder)
        request.dflash->decoder->config.eos_tokens = ignore_eos ? shelf::scheduling::StopTokens{} : config_.eos_token_ids;
    return Status::make_ok();
}

Status ContinuousBatcher::set_prefix_cache_save_hint(uint64_t id, uint32_t hint_position) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) {
        return Status::invalid_argument("request id not found", __FILE__, __LINE__);
    }
    if (hint_position != 0u && hint_position >= it->second->input_tokens.size()) {
        return Status::invalid_argument("prefix hint outside input", __FILE__, __LINE__);
    }
    it->second->prefix_hint_position = hint_position;
    return Status::make_ok();
}

Status ContinuousBatcher::set_multimodal_prefill(
    uint64_t id,
    std::shared_ptr<MultimodalPrefillState> mm,
    int32_t mrope_delta) {
    auto it = request_index_.find(id);
    if (it == request_index_.end()) {
        return Status::invalid_argument("request id not found", __FILE__, __LINE__);
    }
    RuntimeRequest& request = *it->second;
    if (request.state != RequestState::Queued) {
        return Status::invalid_state(
            "multimodal payload must be attached before request admission", __FILE__, __LINE__);
    }
    request.mm_prefill = std::move(mm);
    request.sequence.has_multimodal = (request.mm_prefill != nullptr);
    request.sequence.mrope_delta = mrope_delta;
    return Status::make_ok();
}

Status ContinuousBatcher::release_all_resident_decode() noexcept {
    if (tp_batch_hook_ != nullptr) {
        return tp_batch_hook_->release_resident_decode();
    }
    return executor_.release_resident_decode();
}

Status ContinuousBatcher::ensure_mm_embeds_device(RuntimeRequest& request) {
    if (request.mm_prefill == nullptr) return Status::make_ok();
    MultimodalPrefillState& mm = *request.mm_prefill;
    if (mm.embeds_dev != nullptr || mm.num_embeds == 0u) return Status::make_ok();

    const Status released = release_all_resident_decode();
    if (!released.ok()) return released;

    const uint32_t tp_ranks =
        tp_batch_hook_ != nullptr ? std::max<uint32_t>(1u, tp_batch_hook_->tp_rank_count()) : 1u;
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    const int dev0 = tp_batch_hook_ != nullptr ? tp_batch_hook_->tp_rank_device(0u) : prev_dev;
    auto restore_dev = [&]() noexcept {
        if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    };
    if (dev0 >= 0) {
        const hipError_t sd = hipSetDevice(dev0);
        if (sd != hipSuccess) {
            return Status::hip_error(
                "vision set device 0", hipGetErrorString(sd), __FILE__, __LINE__);
        }
    }

    const std::size_t out_bytes =
        static_cast<std::size_t>(mm.num_embeds) * mm.hidden_size * sizeof(bf16_t);
    hipError_t alloc_err = hipMalloc(reinterpret_cast<void**>(&mm.embeds_dev), out_bytes);
    if (alloc_err != hipSuccess) {
        mm.embeds_dev = nullptr;
        restore_dev();
        return Status::hip_error(
            "vision output alloc", hipGetErrorString(alloc_err), __FILE__, __LINE__);
    }
    mm.embeds_dev_device = dev0;
    mm.embeds_dev_bytes = out_bytes;

    if (mm.needs_gpu_encode) {
        if (!vision_encode_) {
            mm.release_device();
            restore_dev();
            return Status::unsupported(
                "SHLFMM02 payload requires native GPU vision encoder", __FILE__, __LINE__);
        }
        double vit_ms = 0.0;
        Status enc_st = vision_encode_(
            mm.pixel_values_bf16.data(), mm.num_patches,
            mm.grid_thw.data(), mm.num_images,
            mm.embeds_dev, mm.num_embeds, stream_, &vit_ms);
        if (!enc_st.ok()) {
            mm.release_device();
            restore_dev();
            return enc_st;
        }
        std::fprintf(stderr,
                     "VISION_GPU_ENCODE images=%u patches=%u embeds=%u encode_ms=%.2f\n",
                     mm.num_images, mm.num_patches, mm.num_embeds, vit_ms);
        std::fflush(stderr);
        mm.needs_gpu_encode = false;
        std::vector<bf16_t>().swap(mm.pixel_values_bf16);
    } else {
        if (mm.embeds_bf16.size() * sizeof(bf16_t) != out_bytes) {
            mm.release_device();
            restore_dev();
            return Status::invalid_argument(
                "multimodal embeds_bf16 byte size mismatch", __FILE__, __LINE__);
        }
        hipError_t copy_err = hipMemcpyAsync(
            mm.embeds_dev, mm.embeds_bf16.data(), out_bytes, hipMemcpyHostToDevice, stream_);
        if (copy_err != hipSuccess) {
            mm.release_device();
            restore_dev();
            return Status::hip_error(
                "vision embeds upload", hipGetErrorString(copy_err), __FILE__, __LINE__);
        }
        hipError_t sync_err = hipStreamSynchronize(stream_);
        if (sync_err != hipSuccess) {
            mm.release_device();
            restore_dev();
            return Status::hip_error(
                "vision embeds upload sync", hipGetErrorString(sync_err), __FILE__, __LINE__);
        }
        std::vector<bf16_t>().swap(mm.embeds_bf16);
    }

    if (tp_ranks > 1u) {
        std::vector<uint8_t> host_fallback;
        mm.tp_embeds_dev.reserve(tp_ranks - 1u);
        for (uint32_t r = 1u; r < tp_ranks; ++r) {
            const int rdev = tp_batch_hook_->tp_rank_device(r);
            const hipStream_t rstream = tp_batch_hook_->tp_rank_stream(r);
            if (hipSetDevice(rdev) != hipSuccess) {
                mm.release_device();
                restore_dev();
                return Status::hip_error(
                    "vision tp replicate set device", hipGetErrorString(hipGetLastError()),
                    __FILE__, __LINE__);
            }
            bf16_t* peer_ptr = nullptr;
            hipError_t herr = hipMalloc(reinterpret_cast<void**>(&peer_ptr), out_bytes);
            if (herr != hipSuccess) {
                mm.release_device();
                restore_dev();
                return Status::hip_error(
                    "vision tp replicate alloc", hipGetErrorString(herr), __FILE__, __LINE__);
            }
            mm.tp_embeds_dev.emplace_back(rdev, peer_ptr);
            hipError_t peer_err = hipMemcpyPeerAsync(
                peer_ptr, rdev, mm.embeds_dev, dev0, out_bytes, rstream);
            if (peer_err == hipSuccess) {
                hipError_t sy = hipStreamSynchronize(rstream);
                if (sy != hipSuccess) {
                    mm.release_device();
                    restore_dev();
                    return Status::hip_error(
                        "vision tp replicate sync", hipGetErrorString(sy), __FILE__, __LINE__);
                }
            } else {
                (void)hipGetLastError();
                if (host_fallback.empty()) {
                    host_fallback.resize(out_bytes);
                    if (hipSetDevice(dev0) != hipSuccess ||
                        hipMemcpy(host_fallback.data(), mm.embeds_dev, out_bytes,
                                  hipMemcpyDeviceToHost) != hipSuccess) {
                        mm.release_device();
                        restore_dev();
                        return Status::hip_error(
                            "vision tp replicate fallback D2H",
                            hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
                    }
                }
                if (hipSetDevice(rdev) != hipSuccess ||
                    hipMemcpy(peer_ptr, host_fallback.data(), out_bytes,
                              hipMemcpyHostToDevice) != hipSuccess) {
                    mm.release_device();
                    restore_dev();
                    return Status::hip_error(
                        "vision tp replicate fallback H2D",
                        hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
                }
            }
        }
    }
    restore_dev();
    return Status::make_ok();
}

std::size_t ContinuousBatcher::queued_count() const noexcept {
    std::size_t n = 0;
    for (const auto& r : requests_) {
        if (r.state == RequestState::Queued) ++n;
    }
    return n;
}

std::size_t ContinuousBatcher::active_count() const noexcept {
    std::size_t n = 0;
    for (const auto& r : requests_) {
        if (r.state == RequestState::Active) ++n;
    }
    return n;
}

std::size_t ContinuousBatcher::finished_count() const noexcept {
    std::size_t n = 0;
    for (const auto& r : requests_) {
        if (r.state == RequestState::Finished) ++n;
    }
    return n;
}

bool ContinuousBatcher::has_pending() const noexcept {
    return queued_count() + active_count() > 0;
}

Status ContinuousBatcher::finish_request(
    RuntimeRequest& request, FinishReason reason, hipStream_t stream) {
    if (config_.ngram.enabled && !request.ngram_stats_committed) {
        completed_ngram_stats_ += request.ngram.stats();
        request.ngram_stats_committed = true;
    }
    const auto released = release_all_resident_decode();
    if (!released.ok()) return released;
    const bool retry = request.state == RequestState::Releasing;
    request.state = RequestState::Releasing;
    request.finish_reason = reason;
    request.pending_decode_token = -1;
    request.muse_guard.release_buffers();
    if (request.mm_prefill != nullptr) {
        request.mm_prefill->release_all();
        request.mm_prefill.reset();
    }
    if (!retry) prefix_finish_capture(request, reason, stream);
    if (!retry && prefix_cache_ != nullptr) {
        prefix_cache_->release_reuse_slot(request.id);
    }
    if (spec_coordinator_.has_drafter() && request.sequence.is_allocated()) {
        (void)spec_coordinator_.on_sequence_finish(request.sequence.slot);
    }
    Status dflash_release = Status::make_ok();
    if (request.dflash != nullptr) {
        if (request.dflash->ready) {
            auto& stats = request.dflash_stats;
            const auto& timing = request.dflash->timing;
            stats.final_k = dflash_.num_drafts;
            stats.draft_rounds = timing.rounds;
            stats.verify_rows = timing.verify_rows_total;
            if (dflash_.adaptive && !request.structured_dflash) {
                const auto& state = request.dflash->adaptive;
                stats.final_k = state.current_k;
                stats.k_switches = state.switches;
                stats.acc_ema = state.acc_ema;
                stats.adaptive_samples = state.rounds;
                std::fprintf(stderr, "DFLASH2_ADAPTIVE_SESSION request_id=%lld samples=%llu acc_ema=%.6f switches=%llu final_k=%u\n",
                             static_cast<long long>(request.external_request_id),
                             static_cast<unsigned long long>(state.rounds), state.acc_ema,
                             static_cast<unsigned long long>(state.switches), state.current_k);
            }
            if (request.dflash->decoder != nullptr) {
                const Status decoder_st =
                    dflash2_spec_decoder_shutdown(*request.dflash->decoder);
                if (!decoder_st.ok()) return decoder_st;
                request.dflash->decoder.reset();
            }
            request.dflash->ready = false;
        } else if (request.dflash->decoder != nullptr) {
            const Status decoder_st =
                dflash2_spec_decoder_shutdown(*request.dflash->decoder);
            if (!decoder_st.ok()) return decoder_st;
            request.dflash->decoder.reset();
        }
        request.dflash->deferred_prefill = false;
        if (request.dflash->pool_index != kDFlash2NoSessionSlot &&
            dflash_.sessions != nullptr) {
            const Status pool_st =
                dflash_.sessions->release(request.dflash->pool_index);
            if (!pool_st.ok()) return pool_st;
        }
        request.dflash->pool_index = kDFlash2NoSessionSlot;
        request.dflash->context = nullptr;
        request.dflash.reset();
    }
    if (request.mirror_registered) {
        auto st = tp_batch_hook_->on_sequence_released(request.sequence);
        if (!st.ok()) return st;
        request.mirror_registered = false;
    }
    if (request.sequence.is_allocated()) {
        auto st = release_paged_sequence_state(request.sequence, stream);
        if (!st.ok()) return st;
    }
    if (request.claim_registered) {
        auto st = capacity_.release_claim(request.id);
        if (!st.ok()) return st;
        request.claim_registered = false;
    }
    request.state = RequestState::Finished;
    return Status::make_ok();
}

void ContinuousBatcher::prefix_save_prefill(RuntimeRequest& request) {
    if (prefix_cache_ == nullptr || request.sequence.has_multimodal) {
        return;
    }
    const bool slot_mode =
        prefix_cache_->strategy() == PrefixCacheStrategy::Slot;
    if (slot_mode && request.prefix_slot == kInvalidReuseSlot) {
        return;
    }
    const uint32_t position = request.sequence.position;
    if (position == 0 || position > request.input_tokens.size()) {
        return;
    }
    SpecRingRef ring;
    const SpecRingRef* ring_ptr = nullptr;
    if (request.dflash != nullptr &&
        request.dflash->context != nullptr &&
        request.dflash->context->initialized) {
        ring.k = request.dflash->context->k_ring.data<bf16_t>();
        ring.v = request.dflash->context->v_ring.data<bf16_t>();
        ring.length = request.dflash->context->length;
        ring.next_position = request.dflash->context->next_position;
        ring_ptr = &ring;
    }
    if (!slot_mode && request.prefix_tail_captured_pos != 0u) {
        const uint32_t captured = request.prefix_tail_captured_pos;
        request.prefix_tail_captured_pos = 0u;
        if (request.prefix_tail_position == captured) {
            request.prefix_tail_position = 0u;
        }
        if (captured % config_.page_tokens == 0u && captured <= position) {
            const std::vector<uint32_t> tail_tokens(
                request.input_tokens.begin(),
                request.input_tokens.begin() + static_cast<std::ptrdiff_t>(captured));
            const Status cap_st = prefix_cache_->save_captured_boundary(
                request.prefix_capture, request.sequence, tail_tokens, captured,
                stream_, ring_ptr);
            if (cap_st.ok()) {
                request.prefix_last_save_position =
                    std::max(request.prefix_last_save_position, captured);
            }
            if (false) {
                if (!cap_st.ok()) {
                    std::fprintf(stderr, "PFXSAVE_CAP_FAIL pos=%u %s\n", captured,
                                 cap_st.message().c_str());
                } else {
                    const PrefixCacheStats st2 = prefix_cache_->stats();
                    std::fprintf(stderr,
                                 "PFXSAVE_CAP_OK pos=%u saves=%llu short=%llu\n",
                                 captured,
                                 (unsigned long long)st2.saves,
                                 (unsigned long long)st2.skipped_too_short);
                }
            }
        }
    }
    if (position % config_.page_tokens != 0) {
        return;
    }
    if (slot_mode) {
        if (position != request.prefix_save_position) return;
    } else {
        const bool split_point = position == request.prefix_save_position;
        const bool tail_boundary = position == request.prefix_tail_position;
        const bool junction = position == request.prefix_junction_position;
        const bool input_end = position == request.input_tokens.size();
        const uint32_t interval = prefix_cache_->save_interval();
        const bool periodic = interval != 0u &&
            position >= request.prefix_last_save_position + interval;
        if (!split_point && !tail_boundary && !junction && !input_end && !periodic) return;
        if (tail_boundary) {
            request.prefix_tail_position = 0u;
        }
        if (split_point) {
            const uint32_t input_len =
                static_cast<uint32_t>(request.input_tokens.size());
            const uint32_t tail = input_len > config_.page_tokens
                ? ((input_len - 1u) / config_.page_tokens) * config_.page_tokens
                : 0u;
            uint32_t next_split = 0u;
            if (request.prefix_junction_position > position) {
                next_split = request.prefix_junction_position;
            }
            if (request.prefix_hint_position > position &&
                (next_split == 0u || request.prefix_hint_position < next_split)) {
                next_split = request.prefix_hint_position;
            }
            request.prefix_save_position =
                next_split != 0u
                    ? next_split
                    : (prefix_cache_->capture_slots() > 0u ? 0u : (tail > position ? tail : 0u));
        }
    }
    const std::vector<uint32_t> tokens(
        request.input_tokens.begin(),
        request.input_tokens.begin() + static_cast<std::ptrdiff_t>(position));
    const Status save_st = slot_mode
        ? prefix_cache_->save_slot_boundary(request.id, request.sequence, tokens,
                                            position, stream_, ring_ptr)
        : prefix_cache_->save_input_boundary(request.sequence, tokens, position,
                                             stream_, ring_ptr);
    if (save_st.ok()) request.prefix_last_save_position = position;
    if (false) {
        if (!save_st.ok()) {
            std::fprintf(stderr, "PFXSAVE_FAIL pos=%u %s\n", position,
                         save_st.message().c_str());
        } else {
            const PrefixCacheStats st2 = prefix_cache_->stats();
            std::fprintf(stderr,
                         "PFXSAVE_OK pos=%u saves=%llu short=%llu\n", position,
                         (unsigned long long)st2.saves,
                         (unsigned long long)st2.skipped_too_short);
        }
    }
}

void ContinuousBatcher::prefix_begin_capture(RuntimeRequest& request) {
    if (prefix_cache_ == nullptr || request.sequence.has_multimodal ||
        (request.dflash == nullptr && request.max_new_tokens <= 1u)) {
        return;
    }
    if (prefix_cache_->strategy() == PrefixCacheStrategy::Slot) {
        return;
    }
    if (request.prefix_capture == 0) {
        auto capture = prefix_cache_->begin_capture(request.sequence, stream_);
        if (!capture.ok()) {
            return;
        }
        request.prefix_capture = capture.value();
    } else if (request.sequence.position != 0u &&
               request.sequence.position % config_.page_tokens == 0u) {
        prefix_cache_->reset_capture_boundary(request.prefix_capture, request.sequence);
        if (!prefix_cache_->capture_boundary(request.prefix_capture, request.sequence,
                                             stream_).ok()) {
            (void)prefix_cache_->cancel_capture(request.prefix_capture);
            request.prefix_capture = 0;
            request.prefix_boundary_pos = 0;
            return;
        }
    }
    const uint32_t position = request.sequence.position;
    request.prefix_boundary_pos = position % config_.page_tokens == 0u ? position : 0u;
}

void ContinuousBatcher::prefix_capture_after_step(RuntimeRequest& request) {
    if (prefix_cache_ == nullptr || request.sequence.has_multimodal || request.prefix_capture == 0) {
        return;
    }
    if (prefix_cache_->strategy() == PrefixCacheStrategy::Slot) {
        return;
    }
    const uint32_t position = request.sequence.position;
    if (position == 0 || position % config_.page_tokens != 0) {
        return;
    }
    const Status st =
        prefix_cache_->capture_boundary(request.prefix_capture, request.sequence, stream_);
    if (st.ok()) {
        request.prefix_boundary_pos = position;
    }
}

void ContinuousBatcher::prefix_finish_capture(RuntimeRequest& request, FinishReason reason,
                                              hipStream_t stream) {
    request.prefix_tail_position = 0u;
    request.prefix_tail_captured_pos = 0u;
    if (prefix_cache_ == nullptr || request.prefix_capture == 0) {
        return;
    }
    if (prefix_cache_->strategy() == PrefixCacheStrategy::Slot) {
        request.prefix_capture = 0;
        request.prefix_boundary_pos = 0;
        return;
    }
    const CaptureId capture = request.prefix_capture;
    const uint32_t captured_pos = request.prefix_boundary_pos;
    request.prefix_capture = 0;
    request.prefix_boundary_pos = 0;
    const bool tail_eligible =
        (reason == FinishReason::Eos || reason == FinishReason::MaxNewTokens) &&
        !request.generated.empty() && request.sequence.is_allocated();
    if (!tail_eligible) {
        (void)prefix_cache_->cancel_capture(capture);
        return;
    }
    const uint32_t position = request.sequence.position;
    const uint32_t boundary =
        (position / config_.page_tokens) * config_.page_tokens;
    SpecRingRef ring;
    const SpecRingRef* ring_ptr = nullptr;
    if (request.dflash != nullptr && request.dflash->ready &&
        request.dflash->context != nullptr &&
        request.dflash->context->initialized) {
        ring.k = request.dflash->context->k_ring.data<bf16_t>();
        ring.v = request.dflash->context->v_ring.data<bf16_t>();
        ring.length = request.dflash->context->length;
        ring.next_position = request.dflash->context->next_position;
        ring_ptr = &ring;
    }
    bool saved = false;
    const uint32_t input_len = static_cast<uint32_t>(request.input_tokens.size());
    const bool position_covers_input = position >= input_len;
    const uint32_t committed = position_covers_input ? position - input_len : 0u;
    const bool committed_valid =
        position_covers_input && committed <= request.generated.size();
    if (captured_pos == boundary && committed_valid) {
        std::vector<uint32_t> tokens;
        tokens.reserve(position);
        for (int32_t token : request.input_tokens) {
            tokens.push_back(static_cast<uint32_t>(token));
        }
        for (uint32_t i = 0; i < committed; ++i) {
            tokens.push_back(static_cast<uint32_t>(request.generated[i]));
        }
        const Status st = prefix_cache_->save_output_tail(
            capture, request.sequence, tokens, position, stream, ring_ptr);
        if (st.ok()) {
            saved = true;
        }
        if (false) {
            std::fprintf(stderr,
                         "PFXDBG save_output_tail pos=%u boundary=%u committed=%u ring=%d "
                         "ok=%d %s\n",
                         position, boundary, committed,
                         static_cast<int>(ring_ptr != nullptr),
                         static_cast<int>(st.ok()), st.message().c_str());
        }
    }
    if (!saved) {
        (void)prefix_cache_->cancel_capture(capture);
    }
}

KVBankerState ContinuousBatcher::build_kv_banker_state() const {
    KVBankerState state;
    state.available_pages = kv_pool_.num_free_pages();
    for (const auto& request : requests_) {
        if (request.state != RequestState::Active) {
            continue;
        }
        auto& process = state.processes.emplace_back();
        process.max_pages = request.max_kv_pages;
        process.allocated_pages = static_cast<uint32_t>(request.sequence.block_table.size());
        if (kv_pool_.has_shared_pages()) {
            for (auto page : request.sequence.block_table) {
                const auto refs = kv_pool_.sequence_refs(page);
                if (refs > 1u) {
                    process.shared_pages.push_back(page);
                    state.shared_refs[page] = refs;
                }
            }
        }
    }
    return state;
}

KVCapacitySnapshot ContinuousBatcher::kv_capacity_snapshot() const {
    KVCapacitySnapshot snapshot;
    snapshot.total_pages = kv_pool_.num_pages();
    snapshot.physical_used_pages = kv_pool_.num_used_pages();
    snapshot.physical_free_pages = kv_pool_.num_free_pages();
    const KVBankerState state = build_kv_banker_state();
    snapshot.active_requests = static_cast<uint32_t>(state.processes.size());
    uint64_t max_claim = 0;
    uint64_t remaining_need = 0;
    for (const auto& process : state.processes) {
        max_claim += process.max_pages;
        remaining_need += process.max_pages - process.allocated_pages;
    }
    snapshot.max_claim_pages = max_claim;
    snapshot.remaining_need_pages = remaining_need;
    const uint64_t total = snapshot.total_pages;
    snapshot.conservative_headroom_pages = max_claim > total ? 0 : total - max_claim;
    snapshot.overcommit_pages = max_claim > total ? max_claim - total : 0;
    snapshot.banker_safe = is_safe(state);
    return snapshot;
}

Result<StepResult> ContinuousBatcher::step() {
    constexpr bool bt_wall = false;
    const auto bt_step_t0 = bt_wall ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
    timespec bt_cpu_start{}, bt_cpu_end{};
    if (bt_wall) clock_gettime(CLOCK_THREAD_CPUTIME_ID, &bt_cpu_start);
    const bool banker_mode = config_.admission_policy == KVAdmissionPolicy::BankerSafe;
    KVBankerState kv_state = build_kv_banker_state();
    uint32_t dflash_prefilled_requests = 0u;
    uint32_t dflash_prefilled_tokens = 0u;
    if (banker_mode && !is_safe(kv_state)) {
        return Status::invalid_state(
            "banker invariant violated: active KV state is unsafe", __FILE__, __LINE__);
    }

    const bool decode_due = config_.prefill_decode_interval != 0u &&
        prefill_chunks_since_decode_ >= config_.prefill_decode_interval &&
        std::any_of(requests_.begin(), requests_.end(), [](const RuntimeRequest& request) {
            return request_decode_ready(request) ||
                (request.state == RequestState::Active && request.dflash && request.dflash->ready &&
                 request.finish_reason == FinishReason::None && !request.waiting_for_token_bitmask);
        });
    for (auto& request : requests_) {
        if (decode_due) break;
        if (request.state != RequestState::Queued) {
            continue;
        }
        if (seq_pool_.num_free_slots() == 0) {
            break;
        }
        const bool kv_admit_ok = banker_mode
            ? can_add_process(kv_state, request.max_kv_pages)
            : capacity_.can_admit(request.max_kv_pages);
        if (!kv_admit_ok) {
            break;
        }
        auto admission_grants = [&](uint32_t tokens) {
            if (!banker_mode || tokens == 0) return true;
            auto projected = kv_state;
            projected.processes.push_back({request.max_kv_pages, 0});
            return can_grant_pages(projected, projected.processes.size() - 1,
                                   kv_pages_for_tokens(tokens, config_.page_tokens));
        };
        auto admit_st = !executor_.state_pools.empty()
            ? admit_request(request, seq_pool_, executor_.state_pools, kv_pool_, stream_)
            : admit_request(request, seq_pool_, gdn_pool_, kv_pool_, stream_);
        if (!admit_st.ok()) {
            break;
        }
        auto claim = capacity_.register_claim(request.id, request.max_kv_pages);
        if (!claim.ok()) {
            auto cleanup = finish_request(request, FinishReason::Error, stream_);
            return cleanup.ok() ? claim : cleanup;
        }
        request.claim_registered = true;
        if (tp_batch_hook_ != nullptr) {
            auto mirror = tp_batch_hook_->on_sequence_created(request.sequence);
            if (!mirror.ok()) {
                request.mirror_registered = tp_batch_hook_->has_sequence_registration(request.sequence);
                auto cleanup = finish_request(request, FinishReason::Error, stream_);
                return cleanup.ok() ? mirror : cleanup;
            }
            request.mirror_registered = true;
        }
        if (false) {
            std::fprintf(stderr, "PFXDBG admission spec=%d avail=%d cache=%p\n",
                         static_cast<int>(request.speculative_decode),
                         static_cast<int>(dflash2_available()),
                         static_cast<const void*>(prefix_cache_));
        }
        // The pool may be smaller than the request count; requests that find no
        // free session decode without speculation.
        if (request.speculative_decode && dflash2_available() &&
            dflash_.sessions->num_free() > 0u) {
            const Status open_st = open_dflash2_context(request);
            if (!open_st.ok()) {
                request.error_message = open_st.message();

                const Status finish_st =
                    finish_request(request, FinishReason::Error, stream_);
                if (!finish_st.ok()) {
                    return finish_st;
                }
                continue;
            }
        }
        if (prefix_cache_ != nullptr && !request.sequence.has_multimodal) {
            const std::vector<uint32_t> prefix_tokens(request.input_tokens.begin(),
                                                      request.input_tokens.end());
            const PrefixHit hit = prefix_cache_->lookup(
                prefix_tokens,
                static_cast<uint32_t>(prefix_tokens.size()) - 1u);
            if (false) {
                std::fprintf(stderr,
                             "PFXDBG lookup hit=%d state=%u ring_len=%u ring_next=%u "
                             "in=%zu\n",
                             static_cast<int>(hit.hit()), hit.state_position,
                             hit.ring_length, hit.ring_next_position,
                             prefix_tokens.size());
            }
            const bool ring_ready = request.dflash == nullptr || hit.ring_covers_state();
            if (hit.hit() && ring_ready && admission_grants(hit.state_position) &&
                hit.state_position < static_cast<uint32_t>(request.input_tokens.size())) {
                const Status rel_st = release_all_resident_decode();
                if (!rel_st.ok()) {
                    request.error_message = rel_st.message();
                    const Status finish_st =
                        finish_request(request, FinishReason::Error, stream_);
                    if (!finish_st.ok()) {
                        return finish_st;
                    }
                    continue;
                }
                SpecRingOut ring_out;
                SpecRingOut* ring_out_ptr = nullptr;
                if (request.dflash != nullptr && request.dflash->context != nullptr &&
                    request.dflash->context->initialized) {
                    ring_out.k = request.dflash->context->k_ring.data<bf16_t>();
                    ring_out.v = request.dflash->context->v_ring.data<bf16_t>();
                    ring_out_ptr = &ring_out;
                }
                const auto restore_start = std::chrono::steady_clock::now();
                const auto restore_st = prefix_cache_->try_restore(
                    hit.entry_id, request.sequence, stream_, ring_out_ptr, &request.restore_tier);
                if (!restore_st.ok()) {
                    request.error_message = restore_st.status().message();

                    const Status finish_st =
                        finish_request(request, FinishReason::Error, stream_);
                    if (!finish_st.ok()) {
                        return finish_st;
                    }
                    continue;
                }
                if (restore_st.value()) {
                    if (ring_out_ptr != nullptr) {
                        if (request.dflash->context != nullptr &&
                            request.dflash->context->initialized) {
                            request.dflash->context->length = ring_out.length;
                            request.dflash->context->next_position = ring_out.next_position;
                        }
                    }
                    request.restore_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - restore_start).count();
                    request.restored_tokens = hit.state_position;
                    if (tp_batch_hook_ != nullptr) {
                        auto mirror_st = tp_batch_hook_->on_sequence_restored(request.sequence);
                        if (!mirror_st.ok()) {
                            auto cleanup = finish_request(request, FinishReason::Error, stream_);
                            return cleanup.ok() ? mirror_st : cleanup;
                        }
                    }
                    const std::span<const int32_t> restored_prefix(
                        request.input_tokens.data(), request.restored_tokens);
                    const Status seed_st = tp_batch_hook_ != nullptr
                        ? tp_batch_hook_->on_prefix_restored(request.sequence,
                                                             restored_prefix)
                        : (executor_.external_prefix_restore
                               ? executor_.external_prefix_restore(request.sequence.slot,
                                                                   restored_prefix)
                               : Status::make_ok());
                    if (!seed_st.ok()) {
                        request.error_message = seed_st.message();

                        const Status finish_st =
                            finish_request(request, FinishReason::Error, stream_);
                        if (!finish_st.ok()) {
                            return finish_st;
                        }
                        continue;
                    }
                    prefix_begin_capture(request);
                }
            }
            if (prefix_cache_->strategy() == PrefixCacheStrategy::Slot) {
                const uint32_t input_len =
                    static_cast<uint32_t>(request.input_tokens.size());
                request.prefix_slot =
                    prefix_cache_->reserve_reuse_slot(request.id, hit);
                request.prefix_save_position =
                    request.prefix_slot != kInvalidReuseSlot &&
                            input_len > config_.page_tokens
                        ? ((input_len - 1u) / config_.page_tokens) * config_.page_tokens
                        : 0u;
            } else {
                const uint32_t input_len =
                    static_cast<uint32_t>(request.input_tokens.size());
                const uint32_t tail = input_len > config_.page_tokens
                    ? ((input_len - 1u) / config_.page_tokens) * config_.page_tokens
                    : 0u;
                const uint32_t matched = hit.match_tokens;
                const uint32_t junction = prefix_cache_->junction_position(
                    hit, request.restored_tokens, input_len);
                request.prefix_junction_position = junction;
                uint32_t hint = 0u;
                if (request.prefix_hint_position != 0u && config_.page_tokens != 0u) {
                    const uint32_t aligned =
                        (request.prefix_hint_position / config_.page_tokens) * config_.page_tokens;
                    if (aligned >= prefix_cache_->min_prefix_tokens() &&
                        aligned > request.restored_tokens &&
                        aligned < input_len &&
                        aligned != tail &&
                        aligned != junction) {
                        hint = aligned;
                    }
                }
                request.prefix_hint_position = hint;
                uint32_t first_split = junction;
                if (hint != 0u && (first_split == 0u || hint < first_split)) {
                    first_split = hint;
                }
                if (prefix_cache_->capture_slots() > 0u) {
                    request.prefix_tail_position =
                        tail > request.restored_tokens ? tail : 0u;
                    request.prefix_save_position = first_split;
                } else {
                    request.prefix_save_position =
                        first_split != 0u ? first_split : tail;
                    if (request.dflash == nullptr && request.max_new_tokens <= 1u &&
                        request.restored_tokens != 0u && first_split == 0u &&
                        matched < tail && input_len % config_.page_tokens != 0u) {
                        uint64_t branch = hit.entry_id;
                        for (uint32_t i = matched; i < matched + config_.page_tokens; ++i) {
                            branch = (branch ^ prefix_tokens[i]) * 1099511628211ull;
                        }
                        auto& recent = recent_prefill_branches_[branch % recent_prefill_branches_.size()];
                        if (recent != branch) request.prefix_save_position = 0u;
                        recent = branch;
                    }
                }
            }
        }
        kv_state = build_kv_banker_state();
    }

    const uint64_t prefill_chunk_budget = std::max<uint64_t>(1u, config_.max_num_batched_tokens);
    const uint64_t remaining_prefill_intervals =
        config_.prefill_decode_interval > prefill_chunks_since_decode_
            ? static_cast<uint64_t>(config_.prefill_decode_interval - prefill_chunks_since_decode_)
            : 0u;
    const uint64_t prefill_token_budget = remaining_prefill_intervals * prefill_chunk_budget;
    if (dflash2_available() && !decode_due && tp_batch_hook_ == nullptr &&
        prefix_cache_ == nullptr && gdn_pool_.device_view().num_gdn_states == 0u &&
        !dflash_auto_ar_active_ && dflash_.executor != nullptr &&
        executor_.config.target_hidden_tap_count > 0u) {
        const bool chain_auto_budget =
            dflash_.verify_row_budget_override == 0u &&
            dflash_.budget_policy == SpecBudgetPolicy::Auto &&
            !dflash_.batch->tree_budget_auto && dflash_.batch->tree_budget == 0u;
        const uint32_t prefill_auto_budget = chain_auto_budget
            ? default_dflash2_auto_verify_budget(
                  executor_.verify_batch_row_budget(),
                  std::min({dflash_.batch->max_rows,
                            executor_.config.max_scheduled_output_rows,
                            config_.max_num_batched_tokens}))
            : 0u;
        const bool auto_ar_now = chain_auto_budget && prefill_auto_budget != 0u &&
            dflash2_batch_auto_ar_active(requests_, prefill_auto_budget);
        if (!auto_ar_now && executor_.dflash_target_hidden[0].ndim() > 0) {
            const uint32_t tap_rows_cap = static_cast<uint32_t>(
                executor_.dflash_target_hidden[0].dim(0));
            const uint32_t batch_tok_cap = std::min<uint32_t>(
                config_.max_num_batched_tokens,
                std::min<uint32_t>(tap_rows_cap, executor_.config.max_batch_rows));
            const uint32_t max_reqs = std::min<uint32_t>(
                executor_.config.max_scheduled_requests,
                executor_.config.max_scheduled_output_rows);
            std::vector<RuntimeRequest*> batch_candidates;
            uint32_t batch_tokens = 0u;
            KVBankerState batch_kv_state = kv_state;
            std::size_t cand_index = 0u;
            for (auto& request : requests_) {
                if (request.state != RequestState::Active) continue;
                const auto idx = cand_index++;
                if (!request.dflash || request.dflash->ready || request.dflash->deferred_prefill ||
                    request.finish_reason != FinishReason::None || request.structured_dflash ||
                    request.sequence.has_multimodal ||
                    request.restored_tokens != 0u || request.token_bitmask != nullptr ||
                    request.waiting_for_token_bitmask || request.sequence.position != 0u ||
                    request.prefix_junction_position != 0u || request.max_new_tokens == 0u ||
                    request.input_tokens.empty() ||
                    request.dflash->context == nullptr ||
                    request.dflash->context->length != 0u ||
                    request.dflash->context->next_position != 0u ||
                    (dflash_.sessions != nullptr &&
                     request.dflash->pool_index == kDFlash2NoSessionSlot)) {
                    continue;
                }
                const uint32_t prompt = static_cast<uint32_t>(request.input_tokens.size());
                if (prompt > batch_tok_cap || prompt > request.sequence.max_seq_len) continue;
                if (batch_candidates.size() >= max_reqs) break;
                if (static_cast<uint64_t>(batch_tokens) + prompt > batch_tok_cap) break;
                if (!batch_candidates.empty() && config_.prefill_decode_interval != 0u &&
                    static_cast<uint64_t>(batch_tokens) + prompt > prefill_token_budget) {
                    break;
                }
                const uint32_t additional = additional_kv_pages(
                    request.sequence.position,
                    static_cast<uint32_t>(request.sequence.block_table.size()),
                    prompt, config_.page_tokens);
                if (banker_mode) {
                    if (!can_grant_pages(batch_kv_state, idx, additional)) continue;
                    batch_kv_state.available_pages -= additional;
                    batch_kv_state.processes[idx].allocated_pages += additional;
                }
                batch_candidates.push_back(&request);
                batch_tokens += prompt;
            }
            if (batch_candidates.size() >= 2u) {
                Status bst = open_dflash2_sessions_batch(batch_candidates);
                if (bst.ok()) {
                    dflash_prefilled_tokens += batch_tokens;
                    dflash_prefilled_requests += static_cast<uint32_t>(batch_candidates.size());
                    kv_state = build_kv_banker_state();
                } else {
                    for (RuntimeRequest* req : batch_candidates) {
                        if (req->dflash && req->dflash->ready) continue;
                        req->error_message = bst.message();
                        auto cleanup = finish_request(*req, FinishReason::Error, stream_);
                        if (!cleanup.ok()) return cleanup;
                    }
                    kv_state = build_kv_banker_state();
                }
            }
        }
    }
    std::size_t process = 0;
    for (auto& request : requests_) {
        if (!dflash2_available() || decode_due ||
            (dflash_prefilled_requests != 0u && config_.prefill_decode_interval != 0u &&
             dflash_prefilled_tokens >= prefill_token_budget)) break;
        if (request.state != RequestState::Active) continue;
        const auto index = process++;
        if (!request.dflash || request.dflash->ready || request.dflash->deferred_prefill ||
            request.finish_reason != FinishReason::None) continue;
        const uint32_t prompt = static_cast<uint32_t>(request.input_tokens.size());
        const uint32_t uncached = prompt - request.restored_tokens;
        if (dflash_prefilled_requests != 0u && config_.prefill_decode_interval != 0u &&
            dflash_prefilled_tokens + uncached > prefill_token_budget) break;
        const uint32_t additional = additional_kv_pages(request.sequence.position,
            static_cast<uint32_t>(request.sequence.block_table.size()), uncached,
            config_.page_tokens);
        if (banker_mode && !can_grant_pages(kv_state, index, additional)) continue;
        auto st = open_dflash2_session(request);
        if (!st.ok()) {
            request.error_message = st.message();
            auto cleanup = finish_request(request, FinishReason::Error, stream_);
            if (!cleanup.ok()) return cleanup;
            --process;
        } else if (!request.dflash || !request.dflash->deferred_prefill) {
            dflash_prefilled_tokens += uncached;
            ++dflash_prefilled_requests;
        }
        kv_state = build_kv_banker_state();
    }

    if (dflash_prefilled_requests > 0u) {
        if (config_.prefill_decode_interval != 0u) {
            const uint64_t chunks = std::max<uint64_t>(
                1u, (static_cast<uint64_t>(dflash_prefilled_tokens) + prefill_chunk_budget - 1u) /
                        prefill_chunk_budget);
            prefill_chunks_since_decode_ = static_cast<uint32_t>(std::min<uint64_t>(
                config_.prefill_decode_interval,
                static_cast<uint64_t>(prefill_chunks_since_decode_) + chunks));
        }
        return StepResult{true, dflash_prefilled_tokens, dflash_prefilled_requests};
    }

    std::vector<RuntimeRequest*> active_requests;
    active_requests.reserve(active_count());
    for (auto& request : requests_) {
        if (request.state != RequestState::Active) {
            continue;
        }
        active_requests.push_back(&request);
    }
    std::vector<const RuntimeRequest*> active(active_requests.begin(),
                                              active_requests.end());
    const bool decode_interrupt = prefill_decode_should_interrupt(
        active, config_.prefill_decode_interval, prefill_chunks_since_decode_);
    const auto adaptive_start = dflash_.adaptive ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
    uint64_t adaptive_before_tokens = 0;
    uint64_t adaptive_before_rounds = 0;
    if (dflash_.adaptive && dflash_.stats != nullptr) {
        adaptive_before_rounds = dflash_.stats->adaptive_rounds;
        for (const RuntimeRequest* request : active_requests) {
            adaptive_before_tokens += request->generated_tokens;
        }
    }
    auto record_adaptive_actual = [&] {
        if (!dflash_.adaptive || dflash_.stats == nullptr ||
            dflash_.stats->adaptive_rounds == adaptive_before_rounds) return;
        uint64_t after = 0;
        for (const RuntimeRequest* request : active_requests) after += request->generated_tokens;
        dflash_.stats->adaptive_actual_tokens += static_cast<double>(after - adaptive_before_tokens);
        dflash_.stats->adaptive_actual_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - adaptive_start).count();
    };
    bool dflash_executed = false;
    uint32_t dflash_tokens = 0;
    uint32_t dflash_requests = 0;
    DFlash2RoundState dflash_state;
    if (dflash2_available()) {
        const Status collect_st =
            collect_dflash2_round(active_requests, dflash_state, dflash_executed);
        if (!collect_st.ok()) {
            return collect_st;
        }
        const bool has_decode_ready = std::any_of(
            active_requests.begin(), active_requests.end(),
            [](const RuntimeRequest* request) {
                return request->state == RequestState::Active &&
                       !request->waiting_for_token_bitmask &&
                       request->sequence.position >= request->input_tokens.size() &&
                       request->pending_decode_token >= 0;
            });
        if (!dflash_state.slots.empty() &&
            (!dflash2_mixed_batch_enabled() || !has_decode_ready)) {
            const Status dflash_st = execute_dflash2_standalone(
                dflash_state, dflash_executed, dflash_tokens, dflash_requests);
            if (!dflash_st.ok()) {
                return dflash_st;
            }
            dflash_state.granted_pages.clear();
            dflash_state.slots.clear();
            dflash_state.slot_requests.clear();
            dflash_state.slot_used_ngram.clear();
        }
    }
    auto scheduled_capacity = [&] {
        auto capacity = build_kv_banker_state();
        std::size_t index = 0;
        for (const auto* request : active) {
            if (request->state != RequestState::Active) continue;
            if (auto it = dflash_state.granted_pages.find(request->id); it != dflash_state.granted_pages.end()) {
                capacity.available_pages -= it->second;
                capacity.processes[index].allocated_pages += it->second;
            }
            ++index;
        }
        return capacity;
    };
    kv_state = scheduled_capacity();

    auto plan_result = schedule_requests(active, config_.max_num_batched_tokens,
                                         config_.max_scheduled_requests, config_.page_tokens,
                                         &kv_state, decode_interrupt);
    if (!plan_result.ok()) {
        return plan_result.status();
    }
    SchedulePlan plan = plan_result.release();

    std::unordered_map<uint64_t, RuntimeRequest*> by_handle;
    for (auto& request : requests_) {
        if (!request.sequence.is_allocated()) {
            continue;
        }
        const auto handle = request.sequence.request_handle();
        by_handle[::shelf::runtime::request_handle_key(handle)] = &request;
    }

    auto resolve = [&](const ScheduledRequest& scheduled) -> RuntimeRequest* {
        const uint64_t key = ::shelf::runtime::request_handle_key(scheduled.handle);
        auto it = by_handle.find(key);
        if (it == by_handle.end()) {
            return nullptr;
        }
        RuntimeRequest* request = it->second;
        if (!::shelf::runtime::request_handle_equal(
                request->sequence.request_handle(), scheduled.handle)) {
            return nullptr;
        }
        return request;
    };

    for (ScheduledRequest& scheduled : plan.scheduled_requests) {
        if (!scheduled.sample || scheduled.token_bitmask != nullptr) continue;
        RuntimeRequest* request = resolve(scheduled);
        if (request != nullptr && request->muse_guard.has_active_ban_tokens()) {
            scheduled.token_bitmask = prepare_muse_ban_mask(request->muse_guard);
        }
    }

    if (prefix_cache_ != nullptr &&
        prefix_cache_->strategy() == PrefixCacheStrategy::Radix &&
        prefix_cache_->capture_slots() > 0u) {
        for (std::size_t attempt = 0u; attempt <= plan.scheduled_requests.size(); ++attempt) {
            std::vector<RuntimeRequest*> probe_acquired;
            auto release_probe_acquired = [&]() {
                for (RuntimeRequest* r : probe_acquired) {
                    if (r->prefix_capture != 0u) {
                        (void)prefix_cache_->cancel_capture(r->prefix_capture);
                        r->prefix_capture = 0u;
                    }
                }
                probe_acquired.clear();
            };
            bool rescheduled = false;
            for (const ScheduledRequest& scheduled : plan.scheduled_requests) {
                if (scheduled.execution_class != ::shelf::runtime::ExecutionClass::PREFILL) {
                    continue;
                }
                RuntimeRequest* request = resolve(scheduled);
                if (request == nullptr || request->prefix_tail_position == 0u) {
                    continue;
                }
                const uint32_t tail = request->prefix_tail_position;
                const uint32_t chunk_end = scheduled.prefix_tokens + scheduled.num_tokens;
                if (tail <= scheduled.prefix_tokens || tail >= chunk_end) {
                    continue;
                }
                bool acquired_here = false;
                if (request->prefix_capture == 0) {
                    auto cap = prefix_cache_->acquire_prefill_capture(request->sequence);
                    if (cap.ok()) {
                        request->prefix_capture = cap.value();
                        acquired_here = true;
                    }
                }
                if (request->prefix_capture != 0) {
                    auto slot_res =
                        prefix_cache_->capture_slot_for(request->prefix_capture, request->sequence);
                    if (slot_res.ok()) {
                        if (acquired_here) {
                            probe_acquired.push_back(request);
                        }
                        continue;
                    }
                    if (acquired_here) {
                        (void)prefix_cache_->cancel_capture(request->prefix_capture);
                        request->prefix_capture = 0u;
                    }
                }
                release_probe_acquired();
                request->prefix_save_position = tail;
                kv_state = scheduled_capacity();
                auto retry_plan = schedule_requests(
                    active, config_.max_num_batched_tokens,
                    config_.max_scheduled_requests, config_.page_tokens,
                    &kv_state, decode_interrupt);
                if (!retry_plan.ok()) {
                    return retry_plan.status();
                }
                plan = retry_plan.release();
                rescheduled = true;
                break;
            }
            release_probe_acquired();
            if (!rescheduled) {
                break;
            }
        }
    }

    auto quarantine_outputs = [&](const SchedulePlan& pending, std::size_t committed, Status reason) {
        for (std::size_t i = committed; i < pending.scheduled_requests.size(); ++i) {
            auto* request = resolve(pending.scheduled_requests[i]);
            if (!request || request->state != RequestState::Active) continue;
            request->sequence.mark_poisoned();
            request->error_message = reason.message();
            auto cleanup = finish_request(*request, FinishReason::Error, stream_);
            if (!cleanup.ok()) reason = cleanup;
        }
        return reason;
    };
    auto commit_plan_outputs = [&](const SchedulePlan& target_plan,
                                   const int32_t* target_sampled,
                                   uint32_t num_outputs) -> Status {
        std::size_t committed = 0;
        auto fail = [&](Status reason) { return quarantine_outputs(target_plan, committed, reason); };
        uint64_t expected = 0;
        for (const auto& req : target_plan.scheduled_requests)
            if (req.compute_logits) expected += std::max(req.num_output_rows, 1u);
        if (expected != num_outputs || (expected && !target_sampled))
            return fail(Status::invalid_state("sample output count mismatch", __FILE__, __LINE__));
        if (dflash_.adaptive && !dflash_auto_ar_active_) {
            std::vector<dflash2::DFlash2TargetTapAppendRequest> tap_requests;
            tap_requests.reserve(target_plan.scheduled_requests.size());
            for (const auto& scheduled : target_plan.scheduled_requests) {
                RuntimeRequest* request = resolve(scheduled);
                if (request == nullptr || request->dflash == nullptr ||
                    scheduled.execution_class != ::shelf::runtime::ExecutionClass::DECODE ||
                    request->pending_decode_token < 0) {
                    continue;
                }
                DFlash2SpecDecoder& decoder = *request->dflash->decoder;
                if (decoder.context != nullptr &&
                    decoder.context->next_position != scheduled.prefix_tokens) {
                    const Status rst = dflash2::dflash2_context_reset(
                        *decoder.context, scheduled.prefix_tokens);
                    if (!rst.ok()) return fail(rst);
                }
                dflash2::DFlash2TargetTapAppendRequest tap_request;
                tap_request.context = decoder.context;
                tap_request.position = scheduled.prefix_tokens;
                for (uint32_t t = 0; t < executor_.config.target_hidden_tap_count; ++t) {
                    tap_request.taps[t] =
                        executor_.dflash_target_hidden[t].data<bf16_t>() +
                        static_cast<std::size_t>(scheduled.token_begin) * decoder.hidden_size;
                }
                tap_requests.push_back(tap_request);
            }
            if (!tap_requests.empty()) {
                const Status st = dflash2::dflash2_append_target_taps_batch(
                    *dflash_.executor, tap_requests.data(),
                    static_cast<uint32_t>(tap_requests.size()), stream_);
                if (!st.ok()) return fail(st);
            }
        }
        Status first_error = Status::make_ok();
        uint32_t row = 0;
        for (const auto& scheduled : target_plan.scheduled_requests) {
            RuntimeRequest* request_ptr = resolve(scheduled);
            if (request_ptr == nullptr) {
                return fail(Status::invalid_state("planned sequence not found", __FILE__, __LINE__));
            }
            RuntimeRequest& request = *request_ptr;
            if (scheduled.execution_class == ExecutionClass::SPEC_VERIFY) {
                if (scheduled.num_tokens > num_outputs - row) {
                    return fail(Status::invalid_state(
                        "ngram verify output count mismatch", __FILE__, __LINE__));
                }
                const Status st = commit_ngram_verify(
                    request, scheduled, static_cast<uint32_t>(&scheduled - target_plan.scheduled_requests.data()),
                    target_plan.token_ids.data() + scheduled.token_begin + 1u,
                    target_sampled + row);
                if (!st.ok()) {
                    if (first_error.ok()) first_error = st;
                    if (request.state == RequestState::Active) {
                        request.sequence.mark_poisoned();
                        request.error_message = st.message();
                        const Status cleanup =
                            finish_request(request, FinishReason::Error, stream_);
                        if (!cleanup.ok()) return fail(cleanup);
                    }
                }
                ++committed;
                row += scheduled.num_tokens;
                continue;
            }
            int32_t token = -1;
            if (scheduled.compute_logits) {
                if (row >= num_outputs) {
                    return fail(Status::invalid_state(
                        "sample output index out of range", __FILE__, __LINE__));
                }
                token = target_sampled[row];
                ++row;
            }
            const bool final_prefill =
                scheduled.execution_class == ::shelf::runtime::ExecutionClass::PREFILL &&
                scheduled.prefix_tokens + scheduled.num_tokens ==
                    static_cast<uint32_t>(request.input_tokens.size());
            if (prefix_cache_ != nullptr &&
                scheduled.execution_class == ::shelf::runtime::ExecutionClass::PREFILL) {
                prefix_save_prefill(request);
                if (final_prefill) {
                    prefix_begin_capture(request);
                }
            }
            if (scheduled.compute_logits) {
                if (scheduled.sample) {
                    if (token < 0) {
                        char reason[160];
                        std::snprintf(
                            reason, sizeof(reason),
                            "greedy sampling returned %d for request %lld at position %u (output %u of %u)",
                            token, static_cast<long long>(request.external_request_id),
                            scheduled.prefix_tokens, row - 1u, num_outputs);
                        return fail(Status::invalid_state(reason, __FILE__, __LINE__));
                    }
                    const CommitAction action =
                        commit_sampled_token(request, token, config_.eos_token_ids);
                    if (config_.ngram.enabled) {
                        request.ngram.ingest_timed(request.generated.back());
                    }
                    if (request.dflash != nullptr && request.dflash->deferred_prefill &&
                        scheduled.execution_class == ::shelf::runtime::ExecutionClass::PREFILL &&
                        final_prefill && action == CommitAction::Continue) {
                        request.dflash->deferred_prefill = false;
                        request.dflash->ready = true;
                        if (request.dflash->decoder != nullptr) {
                            DFlash2SpecDecoder& decoder = *request.dflash->decoder;
                            decoder.token_history.assign(
                                request.input_tokens.begin(), request.input_tokens.end());
                            decoder.token_history.push_back(request.generated.back());
                            decoder.sample_index = request.generated_tokens;
                        }
                        request.dflash->pending_token = request.pending_decode_token;
                        request.pending_decode_token = -1;
                    } else if (request.dflash != nullptr && request.dflash->ready &&
                               scheduled.execution_class == ::shelf::runtime::ExecutionClass::DECODE &&
                               action == CommitAction::Continue) {
                        DFlash2SpecDecoder& decoder = *request.dflash->decoder;
                        decoder.token_history.push_back(request.generated.back());
                        if (decoder.token_history.size() > 8192u) {
                            decoder.token_history.erase(
                                decoder.token_history.begin(),
                                decoder.token_history.end() - 4096u);
                        }
                        decoder.sample_index += 1u;
                        request.dflash->pending_token = request.pending_decode_token;
                        request.pending_decode_token = -1;
                    }
                    if (action == CommitAction::Finished) {
                        auto st = finish_request(request, request.finish_reason, stream_);
                        if (!st.ok() && first_error.ok()) {
                            first_error = st;
                        }
                    }
                } else {
                    if (token != -1) {
                        return fail(Status::invalid_state(
                            "logits-only request returned sampled token", __FILE__, __LINE__));
                    }
                }
            } else if (final_prefill) {
                const CommitAction action = commit_final_prefill_without_sample(request);
                if (action == CommitAction::Finished) {
                    auto st = finish_request(request, request.finish_reason, stream_);
                    if (!st.ok() && first_error.ok()) {
                        first_error = st;
                    }
                }
            }
            ++committed;
        }
        if (row != num_outputs) {
            return fail(Status::invalid_state("sample output count mismatch", __FILE__, __LINE__));
        }
        if (prefix_cache_ != nullptr) {
            for (const auto& scheduled : target_plan.scheduled_requests) {
                RuntimeRequest* request = resolve(scheduled);
                if (request == nullptr || request->state != RequestState::Active ||
                    request->prefix_capture == 0) {
                    continue;
                }
                prefix_capture_after_step(*request);
            }
        }
        if (first_error.ok()) {
            for (const auto& scheduled : target_plan.scheduled_requests) {
                RuntimeRequest* request = resolve(scheduled);
                if (request == nullptr || request->state != RequestState::Active ||
                    !request->muse_guard.rollback_enabled()) {
                    continue;
                }
                const Status rb_st = maybe_handle_muse_rollback(*request);
                if (!rb_st.ok() && first_error.ok()) first_error = rb_st;
            }
        }
        return first_error;
    };

    if (!dflash_state.slots.empty()) {
        bool can_mix = dflash2_mixed_batch_enabled() &&
                       plan.batch.num_decode_requests > 0u;
        DFlash2SpecBatchPreview preview{};
        if (can_mix) {
            auto preview_res = dflash2_spec_preview_batch(
                *dflash_.batch, dflash_state.slots, dflash_state.other_decoding_requests);
            if (!preview_res.ok()) {
                can_mix = false;
            } else {
                preview = preview_res.value();
                const uint32_t decode_requests = plan.batch.num_decode_requests;
                const uint32_t total_rows = decode_requests + preview.verify_rows;
                const uint32_t total_requests = decode_requests + preview.verify_requests;
                const std::size_t host_cap =
                    executor_.host_sampled_staging_bytes / sizeof(int32_t);
                can_mix = !preview.tree_mode &&
                          preview.verify_requests > 0u &&
                          preview.verify_rows > 0u &&
                          preview.verify_requests <= kDFlash2MixedBatchMaxVerifyRequests &&
                          (dflash_state.verify_budget == 0u || total_rows <= dflash_state.verify_budget) &&
                          total_rows <= dflash_.batch->max_rows &&
                          total_rows <= kDFlash2SpecMaxVerifyRows &&
                          total_rows <= config_.max_num_batched_tokens &&
                          (config_.max_scheduled_requests == 0u ||
                           total_requests <= config_.max_scheduled_requests) &&
                          (executor_.config.max_scheduled_output_rows == 0u ||
                           total_rows <= executor_.config.max_scheduled_output_rows) &&
                          (preview.bridge || total_rows <= host_cap);
            }
        }
        if (!can_mix) {
            const Status dflash_st = execute_dflash2_standalone(
                dflash_state, dflash_executed, dflash_tokens, dflash_requests);
            if (!dflash_st.ok()) {
                return dflash_st;
            }
        } else {
            SchedulePlan decode_plan;
            SchedulePlan prefill_plan;
            for (const auto& scheduled : plan.scheduled_requests) {
                if (scheduled.execution_class == ExecutionClass::DECODE) {
                    const Status st = decode_plan.append_decode(
                        scheduled.sequence,
                        plan.token_ids[scheduled.token_begin],
                        scheduled.prefix_tokens,
                        scheduled.compute_logits,
                        scheduled.sample,
                        scheduled.sampling,
                        scheduled.sampling_index);
                    if (!st.ok()) return st;
                    decode_plan.scheduled_requests.back().token_bitmask =
                        scheduled.token_bitmask;
                } else {
                    const Status st = prefill_plan.append_prefill(
                        scheduled.sequence,
                        std::span<const int32_t>(
                            plan.token_ids.data() + scheduled.token_begin,
                            scheduled.num_tokens),
                        scheduled.prefix_tokens,
                        scheduled.compute_logits,
                        scheduled.sample,
                        scheduled.sampling,
                        scheduled.sampling_index);
                    if (!st.ok()) return st;
                    prefill_plan.scheduled_requests.back().token_bitmask =
                        scheduled.token_bitmask;
                }
            }
            decode_plan.finalize();
            prefill_plan.finalize();
            if (dflash_.adaptive) {
                for (auto& scheduled : decode_plan.scheduled_requests) {
                    RuntimeRequest* request = resolve(scheduled);
                    if (request != nullptr && request->dflash != nullptr &&
                        request->pending_decode_token >= 0) {
                        scheduled.sampling_index = request->dflash->decoder->sample_index;
                    }
                }
                decode_plan.batch.requests = decode_plan.scheduled_requests;
            }
            const uint32_t decode_rows =
                static_cast<uint32_t>(decode_plan.token_ids.size());
            auto prepared_res = dflash2_spec_prepare_batch(
                *dflash_.batch, dflash_state.slots,
                dflash_state.other_decoding_requests, decode_rows);
            if (!prepared_res.ok()) {
                Status finish_err = Status::make_ok();
                for (RuntimeRequest* request : dflash_state.slot_requests) {
                    const Status st = finish_request(*request, FinishReason::Error, stream_);
                    if (!st.ok() && finish_err.ok()) finish_err = st;
                }
                if (!finish_err.ok()) return finish_err;
                return prepared_res.status();
            }
            DFlash2SpecBatchPrepared prepared = prepared_res.release();
            if (prepared.verify_rows == 0u) {
                auto commit_res = dflash2_spec_commit_batch(
                    *dflash_.batch, prepared, nullptr, nullptr);
                if (!commit_res.ok()) {
                    Status finish_err = Status::make_ok();
                    for (RuntimeRequest* request : dflash_state.slot_requests) {
                        const Status st =
                            finish_request(*request, FinishReason::Error, stream_);
                        if (!st.ok() && finish_err.ok()) finish_err = st;
                    }
                    if (!finish_err.ok()) return finish_err;
                    return commit_res.status();
                }
                const Status commit_st = commit_dflash2_round_output(
                    dflash_state, commit_res.value(), dflash_executed,
                    dflash_tokens, dflash_requests);
                if (!commit_st.ok()) return commit_st;
            } else {
                std::vector<ScheduledRequest> mixed_requests;
                mixed_requests.reserve(decode_plan.batch.requests.size() +
                                       prepared.requests.size());
                mixed_requests.insert(mixed_requests.end(),
                                      decode_plan.batch.requests.begin(),
                                      decode_plan.batch.requests.end());
                mixed_requests.insert(mixed_requests.end(),
                                      prepared.requests.begin(),
                                      prepared.requests.end());
                std::vector<int32_t> mixed_tokens;
                ScheduledBatch mixed_batch;
                mixed_batch.requests = mixed_requests;
                mixed_batch.num_decode_requests =
                    static_cast<uint32_t>(decode_plan.batch.requests.size());
                mixed_batch.num_verify_requests = prepared.verify_requests;
                mixed_batch.num_prefill_requests = 0u;
                mixed_batch.num_requests =
                    static_cast<uint32_t>(mixed_requests.size());
                mixed_batch.num_tokens = prepared.total_rows;
                mixed_batch.speculative_verify = true;
                mixed_batch.sampled_ids_only = config_.sampled_ids_only;
                auto fail_mixed_batch = [&](const Status& err, bool poison_decode) -> Status {
                    Status finish_err = Status::make_ok();
                    if (poison_decode) {
                        for (auto& scheduled : decode_plan.scheduled_requests) {
                            RuntimeRequest* request = resolve(scheduled);
                            if (request != nullptr && request->state == RequestState::Active) {
                                request->sequence.mark_poisoned();
                                auto st = finish_request(*request, FinishReason::Error, stream_);
                                if (!st.ok() && finish_err.ok()) finish_err = st;
                            }
                        }
                    }
                    for (RuntimeRequest* request : dflash_state.slot_requests) {
                        if (request != nullptr && request->state == RequestState::Active) {
                            if (poison_decode) request->sequence.mark_poisoned();
                            auto st = finish_request(*request, FinishReason::Error, stream_);
                            if (!st.ok() && finish_err.ok()) finish_err = st;
                        }
                    }
                    return finish_err.ok() ? err : finish_err;
                };
                if (prepared.bridge) {
                    const int32_t* upload_src = decode_plan.token_ids.data();
                    if (dflash_tokens_host_pinned_ != nullptr &&
                        decode_rows <= dflash_tokens_host_pinned_cap_) {
                        std::memcpy(dflash_tokens_host_pinned_, decode_plan.token_ids.data(),
                                    static_cast<std::size_t>(decode_rows) * sizeof(int32_t));
                        upload_src = dflash_tokens_host_pinned_;
                    }
                    const hipError_t upload_err = hipMemcpyAsync(
                        dflash_.batch->verify_token_ids_device,
                        upload_src,
                        static_cast<std::size_t>(decode_rows) * sizeof(int32_t),
                        hipMemcpyHostToDevice, prepared.leader->stream);
                    if (upload_err != hipSuccess) {
                        return fail_mixed_batch(
                            Status::hip_error("mixed batch decode token upload",
                                              hipGetErrorString(upload_err), __FILE__, __LINE__),
                            false);
                    }
                    mixed_batch.token_ids = dflash_.batch->verify_token_ids_device;
                    mixed_batch.token_ids_location = TokenIdsLocation::Device;
                } else {
                    mixed_tokens.reserve(prepared.total_rows);
                    mixed_tokens.insert(mixed_tokens.end(),
                                        decode_plan.token_ids.begin(),
                                        decode_plan.token_ids.end());
                    mixed_tokens.insert(mixed_tokens.end(),
                                        prepared.token_ids.begin(),
                                        prepared.token_ids.end());
                    mixed_batch.token_ids = mixed_tokens.data();
                    mixed_batch.token_ids_location = TokenIdsLocation::Host;
                }
                const auto exec_started = std::chrono::steady_clock::now();
                if (prepared.batch_timing) {
                    const hipError_t start_err = hipEventRecord(
                        prepared.leader->verify_start_event, prepared.leader->stream);
                    if (start_err != hipSuccess) {
                        return fail_mixed_batch(
                            Status::hip_error("mixed batch verify start event",
                                              hipGetErrorString(start_err), __FILE__, __LINE__),
                            false);
                    }
                    prepared.verify_events_recorded = true;
                }
                auto exec_result = [&] {
                    if (tp_batch_hook_ != nullptr) {
                        return prepared.options.empty()
                            ? tp_batch_hook_->on_execute(mixed_batch)
                            : tp_batch_hook_->on_execute(mixed_batch, prepared.options.data());
                    }
                    if (prepared.options.empty()) {
                        return execute_batch(executor_, mixed_batch, stream_);
                    }
                    return execute_batch(
                        executor_, mixed_batch, stream_, prepared.options.front());
                }();
                const auto bt_exec_end = bt_wall ? std::chrono::steady_clock::now()
                                                 : std::chrono::steady_clock::time_point{};
                if (!exec_result.ok()) {
                    Status first_error = Status::make_ok();
                    for (auto& scheduled : decode_plan.scheduled_requests) {
                        if (!scheduled.sequence->is_poisoned()) continue;
                        RuntimeRequest* request = resolve(scheduled);
                        if (request != nullptr && request->state == RequestState::Active) {
                            auto st = finish_request(*request, FinishReason::Error, stream_);
                            if (!st.ok() && first_error.ok()) first_error = st;
                        }
                    }
                    for (RuntimeRequest* request : dflash_state.slot_requests) {
                        if (request != nullptr && request->state == RequestState::Active) {
                            request->sequence.mark_poisoned();
                            auto st = finish_request(*request, FinishReason::Error, stream_);
                            if (!st.ok() && first_error.ok()) first_error = st;
                        }
                    }
                    if (!first_error.ok()) return first_error;
                    return exec_result.status();
                }
                if (prepared.batch_timing) {
                    const hipError_t stop_err = hipEventRecord(
                        prepared.leader->verify_stop_event, prepared.leader->stream);
                    if (stop_err != hipSuccess) {
                        return fail_mixed_batch(
                            Status::hip_error("mixed batch verify stop event",
                                              hipGetErrorString(stop_err), __FILE__, __LINE__),
                            true);
                    }
                }
                BatchExecutionOutput output = exec_result.release();
                if (output.num_outputs != prepared.total_rows) {
                    return fail_mixed_batch(
                        Status::invalid_state("mixed batch output count mismatch", __FILE__,
                                              __LINE__),
                        true);
                }
                std::vector<int32_t> decision_host;
                const int32_t* batch_sampled = nullptr;
                const int32_t* batch_drafts = nullptr;
                if (prepared.bridge) {
                    decision_host.assign(2u * dflash_.batch->max_rows, 0);
                    hipError_t relay = hipMemcpyAsync(
                        dflash_.batch->decision_staging_device,
                        dflash_.batch->verify_token_ids_device,
                        static_cast<std::size_t>(prepared.total_rows) * sizeof(int32_t),
                        hipMemcpyDeviceToDevice, prepared.leader->stream);
                    if (relay != hipSuccess) {
                        return fail_mixed_batch(
                            Status::hip_error("mixed batch draft relay",
                                              hipGetErrorString(relay), __FILE__, __LINE__),
                            true);
                    }
                    relay = hipMemcpyAsync(
                        dflash_.batch->decision_staging_device + dflash_.batch->max_rows,
                        output.sampled_tokens.data<int32_t>(),
                        static_cast<std::size_t>(prepared.total_rows) * sizeof(int32_t),
                        hipMemcpyDeviceToDevice, prepared.leader->stream);
                    if (relay != hipSuccess) {
                        return fail_mixed_batch(
                            Status::hip_error("mixed batch sample relay",
                                              hipGetErrorString(relay), __FILE__, __LINE__),
                            true);
                    }
                    if (hipStreamSynchronize(prepared.leader->stream) != hipSuccess) {
                        return fail_mixed_batch(
                            Status::hip_error("mixed batch decision sync",
                                              hipGetErrorString(hipGetLastError()), __FILE__,
                                              __LINE__),
                            true);
                    }
                    const hipError_t err = hipMemcpy(
                        decision_host.data(), dflash_.batch->decision_staging_device,
                        decision_host.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
                    if (err != hipSuccess) {
                        return fail_mixed_batch(
                            Status::hip_error("mixed batch decision copy",
                                              hipGetErrorString(err), __FILE__, __LINE__),
                            true);
                    }
                    batch_sampled = decision_host.data() + dflash_.batch->max_rows;
                    batch_drafts = decision_host.data();
                } else {
                    auto* host_sampled = static_cast<int32_t*>(executor_.host_sampled_staging);
                    if (output.num_outputs >
                        executor_.host_sampled_staging_bytes / sizeof(int32_t)) {
                        return fail_mixed_batch(
                            Status::invalid_state("sample output exceeds host staging", __FILE__,
                                                  __LINE__),
                            true);
                    }
                    if (output.num_outputs > 0u) {
                        const hipError_t copy_err = hipMemcpy(
                            host_sampled, output.sampled_tokens.data<int32_t>(),
                            output.num_outputs * sizeof(int32_t), hipMemcpyDeviceToHost);
                        if (copy_err != hipSuccess) {
                            return fail_mixed_batch(
                                Status::hip_error("mixed batch hipMemcpy sampled tokens",
                                                  hipGetErrorString(copy_err), __FILE__, __LINE__),
                                true);
                        }
                    }
                    batch_sampled = host_sampled;
                }
                const auto bt_sync_end = bt_wall ? std::chrono::steady_clock::now()
                                                 : std::chrono::steady_clock::time_point{};
                if (prepared.bridge && executor_.external_input_append_history) {
                    for (const auto& scheduled : decode_plan.scheduled_requests) {
                        if (scheduled.sequence == nullptr || scheduled.num_tokens == 0u) continue;
                        const uint32_t pre_pos = scheduled.sequence->position >= scheduled.num_tokens
                            ? (scheduled.sequence->position - scheduled.num_tokens)
                            : 0u;
                        Status hist_st = executor_.external_input_append_history(
                            scheduled.sequence->slot, pre_pos,
                            std::span<const int32_t>(
                                decode_plan.token_ids.data() + scheduled.token_begin,
                                scheduled.num_tokens));
                        if (!hist_st.ok()) return fail_mixed_batch(hist_st, true);
                    }
                }
                const Status decode_commit_st = commit_plan_outputs(
                    decode_plan, batch_sampled, decode_rows);
                auto commit_res = dflash2_spec_commit_batch(
                    *dflash_.batch, prepared, batch_sampled, batch_drafts);
                if (!commit_res.ok()) {
                    Status finish_err = decode_commit_st;
                    for (RuntimeRequest* request : dflash_state.slot_requests) {
                        if (request != nullptr && request->state == RequestState::Active) {
                            request->sequence.mark_poisoned();
                            const Status st =
                                finish_request(*request, FinishReason::Error, stream_);
                            if (!st.ok() && finish_err.ok()) finish_err = st;
                        }
                    }
                    if (!finish_err.ok()) return finish_err;
                    return commit_res.status();
                }
                const Status verify_commit_st = commit_dflash2_round_output(
                    dflash_state, commit_res.value(), dflash_executed,
                    dflash_tokens, dflash_requests);
                if (!decode_commit_st.ok()) return decode_commit_st;
                if (!verify_commit_st.ok()) return verify_commit_st;
                if (bt_wall) {
                    const auto bt_end = std::chrono::steady_clock::now();
                    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &bt_cpu_end);
                    const double cpu_ms =
                        (bt_cpu_end.tv_sec - bt_cpu_start.tv_sec) * 1000.0 +
                        (bt_cpu_end.tv_nsec - bt_cpu_start.tv_nsec) / 1000000.0;
                    auto ms = [](auto x, auto y) {
                        return std::chrono::duration<double, std::milli>(y - x).count();
                    };
                    std::fprintf(
                        stderr,
                        "STEPWALL rows=%u pre=%.3f exec_submit=%.3f sync=%.3f post=%.3f total=%.3f cpu=%.3f\n",
                        mixed_batch.num_requests, ms(bt_step_t0, exec_started),
                        ms(exec_started, bt_exec_end), ms(bt_exec_end, bt_sync_end),
                        ms(bt_sync_end, bt_end), ms(bt_step_t0, bt_end), cpu_ms);
                }
                if (config_.prefill_decode_interval != 0u) {
                    prefill_chunks_since_decode_ = 0u;
                }
                if (prefill_plan.empty()) {
                    record_adaptive_actual();
                    return StepResult{true, decode_rows + dflash_tokens,
                                      decode_rows + dflash_requests};
                }
                dflash_tokens += decode_rows;
                dflash_requests += decode_rows;
                plan = std::move(prefill_plan);
            }
        }
    }

    if (config_.prefill_decode_interval != 0u) {
        if (plan.batch.num_decode_requests || dflash_executed)
            prefill_chunks_since_decode_ = 0u;
        else if (plan.batch.num_prefill_requests)
            prefill_chunks_since_decode_ = std::min(config_.prefill_decode_interval,
                                                   prefill_chunks_since_decode_ + plan.batch.num_prefill_requests);
        else if (decode_due)
            prefill_chunks_since_decode_ = 0u;
    }
    if (plan.empty()) {
        record_adaptive_actual();
        return StepResult{dflash_executed, dflash_tokens, dflash_requests};
    }

    std::vector<ExecuteBatchOptions> verify_options;
    const bool in_model_draft_on =
        static_cast<bool>(executor_.in_model_draft_active) &&
        executor_.in_model_draft_active() &&
        static_cast<bool>(executor_.in_model_draft_proposer);
    if ((config_.ngram.enabled || in_model_draft_on) && !dflash2_available()) {
        const Status st = plan_ngram_round(plan, active_requests, kv_state);
        if (!st.ok()) return st;
        if (plan.batch.num_verify_requests != 0u) {
            const uint32_t rows = plan.batch.num_tokens;
            const Status init = ensure_ngram_verify_initialized();
            if (!init.ok()) return init;
            for (const auto& rank : ngram_verify_.ranks) {
                SpecVerifyStateView view;
                view.gdn_compact = rank.compact;
                view.gdn_history = gdn_spec_history_view(rank.history, rows);
                ExecuteBatchOptions options = make_verify_options(
                    view, plan.batch.num_requests == 1u &&
                              (rows == 4u || rows == 8u || rows == 10u || rows == 16u));
                if (!ngram_tree_.tokens.empty()) {
                    NgramTreeMetadata meta{};
                    std::copy(ngram_tree_.parent.begin(), ngram_tree_.parent.end(), meta.parents.begin());
                    std::copy(ngram_tree_.rope_positions.begin(), ngram_tree_.rope_positions.end(), meta.rope.begin());
                    meta.committed.fill(plan.scheduled_requests.front().prefix_tokens);
                    std::copy(ngram_tree_.ancestor_offsets.begin(), ngram_tree_.ancestor_offsets.end(), meta.offsets.begin());
                    std::copy(ngram_tree_.ancestor_positions.begin(), ngram_tree_.ancestor_positions.end(), meta.ancestors.begin());
                    const auto err = hipMemcpy(rank.tree, &meta, sizeof(meta), hipMemcpyHostToDevice);
                    if (err != hipSuccess) return Status::hip_error("ngram tree upload",
                        hipGetErrorString(err), __FILE__, __LINE__);
                    options.gdn_compact.force_tree_chunk = 1u;
                    options.tree_row_parent = rank.tree->parents.data();
                    options.rope_positions = rank.tree->rope.data();
                    options.tree_committed_end_rows = rank.tree->committed.data();
                    options.tree_anc_offsets = rank.tree->offsets.data();
                    options.tree_anc_positions = rank.tree->ancestors.data();
                }
                verify_options.push_back(options);
            }
        }
    }

    if (dflash2_available()) {
        for (auto& scheduled : plan.scheduled_requests) {
            RuntimeRequest* request = resolve(scheduled);
            if (request != nullptr && request->dflash != nullptr &&
                request->dflash->decoder != nullptr &&
                request->pending_decode_token >= 0) {
                scheduled.sampling_index = request->dflash->decoder->sample_index;
            }
        }
    }

    struct PendingTailCapture {
        uint32_t request_index = 0u;
        uint32_t tail = 0u;
        bool acquired_here = false;
    };
    std::vector<PrefixBoundaryCaptureRequest> prefix_capture_requests;
    std::vector<PendingTailCapture> pending_tail_captures;
    auto rollback_pending_captures = [&]() {
        if (prefix_cache_ == nullptr) return;
        for (const auto& pending : pending_tail_captures) {
            if (pending.request_index >= plan.scheduled_requests.size()) continue;
            RuntimeRequest* request = resolve(plan.scheduled_requests[pending.request_index]);
            if (request == nullptr) continue;
            request->prefix_tail_captured_pos = 0u;
            if (pending.acquired_here && request->prefix_capture != 0u) {
                (void)prefix_cache_->cancel_capture(request->prefix_capture);
                request->prefix_capture = 0u;
            }
        }
    };
    if (prefix_cache_ != nullptr &&
        prefix_cache_->strategy() == PrefixCacheStrategy::Radix &&
        prefix_cache_->capture_slots() > 0u) {
        prefix_capture_requests.reserve(plan.scheduled_requests.size());
        pending_tail_captures.reserve(plan.scheduled_requests.size());
        for (uint32_t req_idx = 0u;
             req_idx < static_cast<uint32_t>(plan.scheduled_requests.size());
             ++req_idx) {
            const ScheduledRequest& scheduled = plan.scheduled_requests[req_idx];
            if (scheduled.execution_class != ::shelf::runtime::ExecutionClass::PREFILL) {
                continue;
            }
            RuntimeRequest* request = resolve(scheduled);
            if (request == nullptr || request->prefix_tail_position == 0u) {
                continue;
            }
            const uint32_t tail = request->prefix_tail_position;
            const uint32_t chunk_end = scheduled.prefix_tokens + scheduled.num_tokens;
            if (tail <= scheduled.prefix_tokens || tail >= chunk_end) {
                continue;
            }
            bool acquired_here = false;
            if (request->prefix_capture == 0) {
                auto cap = prefix_cache_->acquire_prefill_capture(request->sequence);
                if (!cap.ok()) {
                    continue;
                }
                request->prefix_capture = cap.value();
                acquired_here = true;
            }
            auto slot_res =
                prefix_cache_->capture_slot_for(request->prefix_capture, request->sequence);
            if (!slot_res.ok()) {
                if (acquired_here) {
                    (void)prefix_cache_->cancel_capture(request->prefix_capture);
                    request->prefix_capture = 0u;
                }
                continue;
            }
            pending_tail_captures.push_back(PendingTailCapture{
                req_idx, tail, acquired_here});
            prefix_capture_requests.push_back(PrefixBoundaryCaptureRequest{
                req_idx, tail - scheduled.prefix_tokens, slot_res.value()});
        }
        if (!prefix_capture_requests.empty()) {
            const uint32_t rank_count = tp_batch_hook_ != nullptr
                ? tp_batch_hook_->on_prefix_rank_count()
                : 1u;
            if (verify_options.empty()) {
                verify_options.resize(rank_count);
            }
            for (std::size_t r = 0; r < verify_options.size(); ++r) {
                GdnStatePool* cap_gdn = nullptr;
                ::shelf::state::QsaKeyStatePool* cap_qsa = nullptr;
                ::shelf::state::PleConvStatePool* cap_ple = nullptr;
                const Status pool_st = prefix_cache_->capture_pools(
                    static_cast<uint32_t>(r), cap_gdn, cap_qsa, cap_ple);
                if (!pool_st.ok()) {
                    rollback_pending_captures();
                    return pool_st;
                }
                verify_options[r].prefix_capture = PrefixBoundaryCapturePlan{
                    prefix_capture_requests.data(),
                    static_cast<uint32_t>(prefix_capture_requests.size()),
                    cap_gdn,
                    cap_qsa,
                    cap_ple,
                };
            }
        }
    }

    const bool pure_prefill =
        plan.batch.num_prefill_requests > 0u &&
        plan.batch.num_decode_requests == 0u &&
        plan.batch.num_verify_requests == 0u;
    const bool ple_on = pure_prefill &&
                        executor_.token_prefetch_enabled != nullptr &&
                        executor_.token_prefetch_enabled() &&
                        executor_.token_prefetcher_factory &&
                        executor_.external_input_stateless && executor_.external_prefix_restore;
    std::vector<bf16_t> ple_buf;
    bool have_ple = false;
    auto restore_ple_history = [&](RuntimeRequest& req, uint32_t count) -> Status {
        const std::span<const int32_t> span(req.input_tokens.data(), count);
        if (tp_batch_hook_ != nullptr) {
            return tp_batch_hook_->on_prefix_restored(req.sequence, span);
        }
        if (executor_.external_prefix_restore) {
            return executor_.external_prefix_restore(req.sequence.slot, span);
        }
        return Status::make_ok();
    };
    if (ple_on) {
        if (token_prefetcher_ == nullptr) {
            token_prefetcher_ = executor_.token_prefetcher_factory(executor_.external_input_stateless);
        }
        std::vector<TokenPrefetchKey> cur_keys;
        cur_keys.reserve(plan.scheduled_requests.size());
        bool keys_ok = true;
        for (const auto& scheduled : plan.scheduled_requests) {
            RuntimeRequest* req = resolve(scheduled);
            if (req == nullptr) {
                keys_ok = false;
                break;
            }
            cur_keys.push_back(TokenPrefetchKey{
                req->id, scheduled.prefix_tokens,
                scheduled.prefix_tokens + scheduled.num_tokens});
        }
        if (keys_ok && token_prefetcher_ != nullptr) {
            Status ple_err = Status::make_ok();
            if (token_prefetcher_->try_take(cur_keys, ple_buf, ple_err) && ple_err.ok() &&
                ple_buf.size() ==
                    static_cast<std::size_t>(plan.batch.num_tokens) *
                        executor_.model.geometry.hidden_size) {
                have_ple = true;
                const uint32_t rank_count = tp_batch_hook_ != nullptr
                    ? tp_batch_hook_->on_prefix_rank_count()
                    : 1u;
                if (verify_options.empty()) verify_options.resize(std::max(1u, rank_count));
                for (auto& opt : verify_options) {
                    opt.prepared_external_input = ple_buf.data();
                    opt.prepared_external_input_rows = plan.batch.num_tokens;
                }
            }
        }
    }
    for (const auto& scheduled : plan.scheduled_requests) {
        RuntimeRequest* req = resolve(scheduled);
        if (req == nullptr) continue;
        const uint32_t prompt_len = static_cast<uint32_t>(req->input_tokens.size());
        const bool final_prefetch = have_ple && scheduled.prefix_tokens + scheduled.num_tokens == prompt_len;
        if (final_prefetch || (!have_ple && req->ple_history_stale)) {
            const uint32_t count = final_prefetch ? prompt_len : std::min(scheduled.prefix_tokens, prompt_len);
            const Status st = restore_ple_history(*req, count);
            if (!st.ok()) {
                rollback_pending_captures();
                return st;
            }
            req->ple_history_stale = false;
        }
    }
    auto schedule_next_ple_prefetch = [&]() {
        if (!ple_on || token_prefetcher_ == nullptr) return;
        std::unordered_map<uint64_t, uint32_t> sim_pos;
        sim_pos.reserve(plan.scheduled_requests.size());
        for (const auto& scheduled : plan.scheduled_requests) {
            RuntimeRequest* req = resolve(scheduled);
            if (req != nullptr) {
                sim_pos[req->id] = scheduled.prefix_tokens + scheduled.num_tokens;
            }
        }
        std::vector<TokenPrefetchKey> next_keys;
        std::vector<TokenPrefetchItem> next_items;
        uint32_t budget_left = config_.max_num_batched_tokens;
        const uint32_t req_cap = config_.max_scheduled_requests;
        for (const RuntimeRequest* rp : active_requests) {
            if (rp == nullptr || rp->state != RequestState::Active) continue;
            if (rp->dflash && !rp->dflash->ready) continue;
            if (rp->waiting_for_token_bitmask) continue;
            auto it = sim_pos.find(rp->id);
            const uint32_t pos = it != sim_pos.end() ? it->second : rp->sequence.position;
            const uint32_t prompt_len = static_cast<uint32_t>(rp->input_tokens.size());
            if (pos >= prompt_len) continue;
            if (budget_left == 0u) break;
            if (req_cap != 0u && next_keys.size() >= req_cap) break;
            const uint32_t remaining = prompt_len - pos;
            uint32_t take = remaining < budget_left ? remaining : budget_left;
            if (rp->prefix_save_position != 0u && pos < rp->prefix_save_position &&
                pos + take > rp->prefix_save_position) {
                take = rp->prefix_save_position - pos;
            }
            if (pos + take > rp->sequence.max_seq_len) {
                if (rp->sequence.max_seq_len <= pos) continue;
                take = rp->sequence.max_seq_len - pos;
            }
            if (take == 0u) continue;
            const uint32_t next_end = pos + take;
            next_keys.push_back(TokenPrefetchKey{rp->id, pos, next_end});
            next_items.push_back(make_token_prefetch_item(
                rp->input_tokens.data(), pos, next_end, executor_.external_input_history_tokens));
            budget_left -= take;
        }
        if (!next_keys.empty()) {
            token_prefetcher_->submit(std::move(next_keys), std::move(next_items));
        }
    };

    const auto exec_started = std::chrono::steady_clock::now();
    const bool bt_decode = plan.batch.num_tokens == plan.batch.num_requests;
    plan.batch.sampled_ids_only = config_.sampled_ids_only;

    std::optional<gpu_mcu::McuMultiReqBurstContext> burst_storage;
    gpu_mcu::McuMultiReqBurstContext* armed_burst = nullptr;
    std::array<uint32_t, gpu_mcu::kMultiReqPrimaryMaxConcurrency> mcu_burst_base_pos;
    std::array<uint32_t, gpu_mcu::kMultiReqPrimaryMaxConcurrency> mcu_burst_old_blocks;
    uint32_t mcu_burst_reserved = 0u;
    std::vector<uint32_t> mcu_burst_freelist_pages;
    auto rollback_mcu_burst_reservations = [&]() {
        Status first = Status::make_ok();
        if (armed_burst != nullptr && armed_burst->use_kv_freelist && armed_burst->kv_alloc_count > 0u) {
            std::array<uint32_t, gpu_mcu::kMultiReqPrimaryMaxConcurrency> added_per_row{};
            for (uint32_t i = 0u; i < armed_burst->kv_alloc_count && i < gpu_mcu::kMultiReqKvFreeListCap; ++i) {
                const uint32_t row = armed_burst->kv_alloc_log[i].row;
                if (row < plan.batch.num_requests) ++added_per_row[row];
            }
            for (uint32_t r = 0u; r < plan.batch.num_requests; ++r) {
                if (added_per_row[r] == 0u) continue;
                RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
                if (req != nullptr && req->sequence.is_allocated()) {
                    const uint32_t base_blks = static_cast<uint32_t>(req->sequence.block_table.size());
                    const auto st = seq_pool_.clear_blocks(
                        req->sequence.slot, base_blks, added_per_row[r], stream_);
                    if (!st.ok() && first.ok()) first = st;
                }
            }
        }
        for (const uint32_t pg : mcu_burst_freelist_pages) {
            const auto st = kv_pool_.release(pg);
            if (!st.ok() && first.ok()) first = st;
        }
        mcu_burst_freelist_pages.clear();
        for (uint32_t i = 0u; i < mcu_burst_reserved; ++i) {
            RuntimeRequest* r = resolve(plan.scheduled_requests[i]);
            if (r != nullptr && r->sequence.is_allocated()) {
                const auto st = rollback_sequence_append(r->sequence, mcu_burst_old_blocks[i], stream_);
                if (!st.ok() && first.ok()) first = st;
            }
        }
        mcu_burst_reserved = 0u;
        return first;
    };
    const bool tp2_fp8 = executor_.config.tp != nullptr && executor_.config.tp->tp_size == 2u &&
                         kv_pool_.dtype() == KVCacheDType::FP8_E4M3;
    if (gpu_mcu::mcu_batch_decode_enabled(tp2_fp8) && executor_.config.custom_decode.resident_eligible) {
        const uint32_t min_rows = gpu_mcu::mcu_batch_decode_min_rows();
        const uint32_t burst_cap = gpu_mcu::mcu_batch_decode_burst_cap();
        const uint32_t nreq = plan.batch.num_requests;
        const bool tp2_burst_candidate =
            tp_batch_hook_ != nullptr &&
            executor_.config.tp != nullptr &&
            executor_.config.tp->tp_size == 2u &&
            gpu_mcu::mcu_tp2_burst_ready(active_requests.size(), nreq, decode_interrupt);
        const bool pure_decode_burst_candidate =
            burst_cap >= 2u && !kv_pool_.is_tiered() &&
            config_.sampled_ids_only &&
            ((!executor_.is_tp_active() && tp_batch_hook_ == nullptr) || tp2_burst_candidate) &&
            !dflash2_available() &&
            !config_.ngram.enabled &&
            !in_model_draft_on &&
            prefix_cache_ == nullptr &&
            !::shelf::runtime::logit_bias_enabled() &&
            !ja_langmix_guard_enabled() &&
            verify_options.empty() &&
            queued_count() == 0u &&
            nreq >= min_rows &&
            nreq <= ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency &&
            plan.batch.num_tokens == nreq &&
            plan.batch.num_decode_requests == nreq &&
            plan.batch.num_prefill_requests == 0u &&
            plan.batch.num_verify_requests == 0u &&
            config_.page_tokens != 0u;
        if (pure_decode_burst_candidate) {
            auto& mcu_burst = burst_storage.emplace();
            bool all_ok = true;
            uint32_t safe_steps = burst_cap;
            uint32_t stop_cnt = 0u;
            bool need_eos_check = false;
            for (const int32_t id : config_.eos_token_ids) {
                if (id >= 0) {
                    if (stop_cnt < ::shelf::runtime::gpu_mcu::kMultiReqMaxStopTokens) {
                        mcu_burst.stop_tokens[stop_cnt++] = id;
                    } else {
                        stop_cnt = ::shelf::runtime::gpu_mcu::kMultiReqMaxStopTokens + 1u;
                        break;
                    }
                }
            }
            const bool need_ple = static_cast<bool>(executor_.external_input_preparer);
            if (need_ple && (!executor_.external_input_mcu_ple_provider ||
                             !executor_.external_input_mcu_ple_advance)) {
                all_ok = false;
            }
            for (uint32_t r = 0u; all_ok && r < nreq; ++r) {
                const auto& sched = plan.scheduled_requests[r];
                RuntimeRequest* req = resolve(sched);
                if (req == nullptr || req->state != RequestState::Active ||
                    !req->sequence.is_usable() || req->sequence.is_ring() ||
                    !sched.compute_logits || !sched.sample ||
                    sched.token_bitmask != nullptr || req->token_bitmask != nullptr ||
                    thinking_budget_enabled(*req) || req->post_thinking.config.enabled ||
                    req->muse_guard.has_forced_tokens() ||
                    req->muse_guard.has_active_ban_tokens() ||
                    req->muse_guard.rollback_enabled() ||
                    req->generated_tokens >= req->max_new_tokens ||
                    req->sequence.position >= req->sequence.max_seq_len) {
                    all_ok = false;
                    break;
                }
                const SamplingConfig sc = active_sampling(*req);
                if (sc.presence_penalty != 0.0f) {
                    all_ok = false;
                    break;
                }
                ::shelf::runtime::TpGreedyProbe probe;
                probe.temperature = sc.temperature;
                probe.top_p = sc.top_p;
                probe.min_p = sc.min_p;
                probe.presence_penalty = 0.0f;
                probe.top_k = sc.top_k;
                probe.has_token_bitmask = false;
                if (!::shelf::runtime::tp_greedy_argmax_eligible(probe)) {
                    all_ok = false;
                    break;
                }
                if (!req->ignore_eos) need_eos_check = true;
                const uint32_t rem_tok = req->max_new_tokens - req->generated_tokens;
                const uint32_t rem_seq = req->sequence.max_seq_len - req->sequence.position;
                safe_steps = std::min(safe_steps, std::min(rem_tok, rem_seq));
                mcu_burst_base_pos[r] = req->sequence.position;
                mcu_burst.initial_tokens[r] = plan.token_ids[sched.token_begin];
                if (req->sequence.mrope_delta != 0 || req->sequence.has_multimodal) {
                    all_ok = false;
                    break;
                }
                mcu_burst.initial_positions[r] = req->sequence.position;
                mcu_burst.initial_rope_positions[r] = req->sequence.position;
                mcu_burst.row_remaining_tokens[r] = rem_tok;
                mcu_burst.row_ignore_eos[r] = req->ignore_eos ? 1u : 0u;
                if (need_ple) {
                    ::shelf::execution::McuPleGatherDesc pd{};
                    if (!executor_.external_input_mcu_ple_provider(
                            req->sequence.slot, req->sequence.position, pd)) {
                        all_ok = false;
                        break;
                    }
                    if (pd.ngram_size < 2u || pd.ngram_size > gpu_mcu::kMultiReqMaxPleTail ||
                        pd.prefix_tail_len >= pd.ngram_size || !pd.ngram_heads ||
                        !pd.head_count || pd.head_count > gpu_mcu::kMultiReqMaxPleHeads ||
                        uint64_t{pd.heads_per_ngram} * (pd.ngram_size - 1u) != pd.head_count ||
                        uint64_t{pd.head_count} * pd.row_width != executor_.input_hidden.dim(1) ||
                        (r && pd.ngram_heads != mcu_burst.ple_gather.ngram_heads)) {
                        all_ok = false;
                        break;
                    }
                    if (r == 0u) {
                        mcu_burst.ple_gather.ngram_heads = pd.ngram_heads;
                        mcu_burst.ple_gather.head_count = pd.head_count;
                        mcu_burst.ple_gather.row_width = pd.row_width;
                        mcu_burst.ple_gather.output_row_stride = pd.head_count * pd.row_width;
                        mcu_burst.ple_gather.ngram_size = pd.ngram_size;
                        mcu_burst.ple_gather.heads_per_ngram = pd.heads_per_ngram;
                        mcu_burst.ple_gather.eos_token_id = pd.eos_token_id;
                        mcu_burst.ple_gather.all_heads_4bit = 1u;
                        for (uint32_t i = 0u; i < ::shelf::runtime::gpu_mcu::kMultiReqMaxPleTail; ++i) {
                            mcu_burst.ple_gather.layer_multipliers[i] = pd.layer_multipliers[i];
                        }
                        for (uint32_t i = 0u; i < ::shelf::runtime::gpu_mcu::kMultiReqMaxPleHeads; ++i) {
                            mcu_burst.ple_gather.head_vocab_sizes[i] = pd.head_vocab_sizes[i];
                        }
                    }
                    mcu_burst.ple_gather.prefix_tail_len[r] = pd.prefix_tail_len;
                    for (uint32_t i = 0u; i < ::shelf::runtime::gpu_mcu::kMultiReqMaxPleTail; ++i) {
                        mcu_burst.ple_gather.prefix_tail[r][i] = pd.prefix_tail[i];
                    }
                }
            }
            if (need_eos_check && stop_cnt > ::shelf::runtime::gpu_mcu::kMultiReqMaxStopTokens) {
                all_ok = false;
            }
            const bool rotg4_sink_active =
                kv_pool_.dtype() == KVCacheDType::ROTG4 &&
                kv_pool_.rotg4_format().sink_tokens > 0u;
            bool any_in_sink = false;
            if (rotg4_sink_active) {
                const uint32_t stoks = kv_pool_.rotg4_format().sink_tokens;
                for (uint32_t r = 0u; r < nreq; ++r) {
                    RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
                    if (req != nullptr && req->sequence.position < stoks) {
                        any_in_sink = true;
                        break;
                    }
                }
            }
            const bool use_freelist =
                !tp2_burst_candidate && gpu_mcu::mcu_batch_kv_freelist_enabled() && !any_in_sink;
            if (all_ok && safe_steps >= 2u) {
                const uint32_t avail_pages = kv_pool_.num_free_pages();
                while (safe_steps >= 2u) {
                    uint64_t need_pages = 0u;
                    uint64_t need_burst_pages = 0u;
                    for (uint32_t r = 0u; r < nreq; ++r) {
                        RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
                        const uint32_t cur_blks = static_cast<uint32_t>(req->sequence.block_table.size());
                        const uint32_t add_total = additional_kv_pages(
                            req->sequence.position, cur_blks, safe_steps, config_.page_tokens);
                        const uint32_t add_step0 = additional_kv_pages(
                            req->sequence.position, cur_blks, 1u, config_.page_tokens);
                        need_pages += add_total;
                        need_burst_pages += (add_total > add_step0) ? (add_total - add_step0) : 0u;
                    }
                    if (need_pages <= avail_pages &&
                        (!use_freelist || need_burst_pages <= gpu_mcu::kMultiReqKvFreeListCap)) {
                        if (!banker_mode) break;
                        auto projected = build_kv_banker_state();
                        bool banker_ok = true;
                        for (uint32_t r = 0u; r < nreq && banker_ok; ++r) {
                            RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
                            const uint32_t add = additional_kv_pages(
                                req->sequence.position,
                                static_cast<uint32_t>(req->sequence.block_table.size()),
                                safe_steps, config_.page_tokens);
                            if (add == 0u) continue;
                            std::size_t proc_idx = 0u;
                            bool found = false;
                            for (const auto* ar : active) {
                                if (ar->state != RequestState::Active) continue;
                                if (ar->id == req->id) {
                                    found = true;
                                    break;
                                }
                                ++proc_idx;
                            }
                            if (!found || !can_grant_pages(projected, proc_idx, add)) {
                                banker_ok = false;
                                break;
                            }
                            projected.available_pages -= add;
                            projected.processes[proc_idx].allocated_pages += add;
                        }
                        if (banker_ok) break;
                    }
                    --safe_steps;
                }
            }
            if (all_ok && safe_steps >= 2u) {
                bool reserved_ok = true;
                if (use_freelist) {
                    uint32_t need_burst_pages = 0u;
                    for (uint32_t r = 0u; r < nreq; ++r) {
                        RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
                        mcu_burst_old_blocks[r] = static_cast<uint32_t>(req->sequence.block_table.size());
                        Status rst = reserve_sequence_append(req->sequence, 1u, stream_);
                        if (!rst.ok()) {
                            reserved_ok = false;
                            break;
                        }
                        ++mcu_burst_reserved;
                        const uint32_t cur_blks = static_cast<uint32_t>(req->sequence.block_table.size());
                        mcu_burst.row_initial_blocks[r] = cur_blks;
                        const uint64_t cap_toks =
                            static_cast<uint64_t>(cur_blks) * config_.page_tokens;
                        mcu_burst.row_kv_steps_left[r] =
                            cap_toks > req->sequence.position
                                ? static_cast<uint32_t>(cap_toks - req->sequence.position)
                                : 0u;
                        need_burst_pages += additional_kv_pages(
                            req->sequence.position, cur_blks, safe_steps, config_.page_tokens);
                    }
                    if (reserved_ok && need_burst_pages > gpu_mcu::kMultiReqKvFreeListCap) {
                        reserved_ok = false;
                    }
                    if (reserved_ok && need_burst_pages > 0u) {
                        mcu_burst_freelist_pages.reserve(need_burst_pages);
                        for (uint32_t i = 0u; i < need_burst_pages; ++i) {
                            auto pg_res = kv_pool_.allocate();
                            if (!pg_res.ok()) {
                                reserved_ok = false;
                                break;
                            }
                            const uint32_t pg = pg_res.release();
                            mcu_burst_freelist_pages.push_back(pg);
                            if (rotg4_sink_active) {
                                Status cst = kv_pool_.clear_sink_device_if_dirty(pg, stream_);
                                if (!cst.ok()) {
                                    reserved_ok = false;
                                    break;
                                }
                            }
                            mcu_burst.kv_freelist_pages[i] = pg;
                        }
                    }
                    if (reserved_ok) {
                        mcu_burst.use_kv_freelist = true;
                        mcu_burst.kv_freelist_count = static_cast<uint32_t>(mcu_burst_freelist_pages.size());
                        mcu_burst.kv_freelist_low_watermark =
                            mcu_burst.kv_freelist_count > 1u
                                ? std::max(1u, mcu_burst.kv_freelist_count / 4u)
                                : 0u;
                        mcu_burst.max_burst_steps = safe_steps;
                        mcu_burst.stop_token_count = need_eos_check ? stop_cnt : 0u;
                        mcu_burst.has_mcu_ple = need_ple;
                        armed_burst = &mcu_burst;
                    } else {
                        const auto st = rollback_mcu_burst_reservations();
                        if (!st.ok()) return quarantine_outputs(plan, 0, st);
                    }
                } else {
                    for (uint32_t r = 0u; r < nreq; ++r) {
                        RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
                        mcu_burst_old_blocks[r] = static_cast<uint32_t>(req->sequence.block_table.size());
                        Status rst = reserve_sequence_append(req->sequence, safe_steps, stream_);
                        if (!rst.ok()) {
                            reserved_ok = false;
                            break;
                        }
                        ++mcu_burst_reserved;
                        const uint64_t cap_toks =
                            static_cast<uint64_t>(req->sequence.block_table.size()) * config_.page_tokens;
                        mcu_burst.row_kv_steps_left[r] =
                            cap_toks > req->sequence.position
                                ? static_cast<uint32_t>(cap_toks - req->sequence.position)
                                : 0u;
                    }
                    if (reserved_ok) {
                        mcu_burst.max_burst_steps = safe_steps;
                        mcu_burst.stop_token_count = need_eos_check ? stop_cnt : 0u;
                        mcu_burst.has_mcu_ple = need_ple;
                        armed_burst = &mcu_burst;
                    } else {
                        const auto st = rollback_mcu_burst_reservations();
                        if (!st.ok()) return quarantine_outputs(plan, 0, st);
                    }
                }
            }
        }
    }

    std::vector<uint32_t> mm_rows_host;
    struct ScopedBatchMm {
        struct RankBuf {
            int device = -1;
            hipStream_t stream = nullptr;
            uint32_t* rows_dev = nullptr;
            bf16_t* embeds_tmp_dev = nullptr;
        };
        std::vector<RankBuf> ranks;
        bool active = false;
        void release() noexcept {
            int prev_dev = -1;
            const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
            for (RankBuf& rb : ranks) {
                if (rb.device >= 0) (void)hipSetDevice(rb.device);
                if (active && (rb.rows_dev != nullptr || rb.embeds_tmp_dev != nullptr)) {
                    (void)hipStreamSynchronize(rb.stream);
                }
                if (rb.rows_dev != nullptr) {
                    (void)hipFree(rb.rows_dev);
                    rb.rows_dev = nullptr;
                }
                if (rb.embeds_tmp_dev != nullptr) {
                    (void)hipFree(rb.embeds_tmp_dev);
                    rb.embeds_tmp_dev = nullptr;
                }
            }
            ranks.clear();
            active = false;
            if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
        }
        ~ScopedBatchMm() noexcept { release(); }
    } batch_mm;
    std::vector<ExecuteBatchOptions> mm_exec_opts;
    bool has_mm_exec_opt = false;
    {
        struct MmSlice {
            const MultimodalPrefillState* mm = nullptr;
            uint32_t first_idx = 0u;
            uint32_t hidden_size = 0u;
            uint32_t count = 0u;
        };
        std::vector<MmSlice> mm_slices;
        uint32_t mm_hidden = 0u;
        for (const auto& scheduled : plan.scheduled_requests) {
            if (scheduled.execution_class != ::shelf::runtime::ExecutionClass::PREFILL) {
                continue;
            }
            RuntimeRequest* req = resolve(scheduled);
            if (req == nullptr || req->mm_prefill == nullptr) continue;
            Status prep_st = ensure_mm_embeds_device(*req);
            if (!prep_st.ok()) {
                return quarantine_outputs(plan, 0, prep_st);
            }
            const MultimodalPrefillState& mm = *req->mm_prefill;
            const uint32_t chunk_begin = scheduled.prefix_tokens;
            const uint32_t chunk_end = chunk_begin + scheduled.num_tokens;
            auto it_first = std::lower_bound(
                mm.embed_positions.begin(), mm.embed_positions.end(), chunk_begin);
            auto it_last = std::lower_bound(it_first, mm.embed_positions.end(), chunk_end);
            const uint32_t count = static_cast<uint32_t>(it_last - it_first);
            if (count == 0u) continue;
            const uint32_t first_idx =
                static_cast<uint32_t>(it_first - mm.embed_positions.begin());
            mm_hidden = mm.hidden_size;
            mm_slices.push_back(MmSlice{
                &mm,
                first_idx,
                mm.hidden_size,
                count,
            });
            for (uint32_t k = 0u; k < count; ++k) {
                mm_rows_host.push_back(scheduled.token_begin + (it_first[k] - chunk_begin));
            }
        }
        if (!mm_rows_host.empty()) {
            const Status released = release_all_resident_decode();
            if (!released.ok()) {
                return quarantine_outputs(plan, 0, released);
            }
            const uint32_t tp_ranks = tp_batch_hook_ != nullptr
                ? std::max<uint32_t>(1u, tp_batch_hook_->tp_rank_count())
                : 1u;
            const uint32_t total_mm = static_cast<uint32_t>(mm_rows_host.size());
            const std::size_t rows_bytes = static_cast<std::size_t>(total_mm) * sizeof(uint32_t);
            int prev_dev = -1;
            const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
            auto restore_dev = [&]() noexcept {
                if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
            };
            batch_mm.ranks.resize(tp_ranks);
            mm_exec_opts.resize(tp_ranks);
            for (uint32_t r = 0u; r < tp_ranks; ++r) {
                const int rdev = tp_batch_hook_ != nullptr
                    ? tp_batch_hook_->tp_rank_device(r)
                    : prev_dev;
                const hipStream_t rstream = tp_batch_hook_ != nullptr
                    ? tp_batch_hook_->tp_rank_stream(r)
                    : stream_;
                batch_mm.ranks[r].device = rdev;
                batch_mm.ranks[r].stream = rstream;
                if (rdev >= 0) {
                    const hipError_t sd = hipSetDevice(rdev);
                    if (sd != hipSuccess) {
                        restore_dev();
                        return quarantine_outputs(
                            plan, 0,
                            Status::hip_error("batch mm set device", hipGetErrorString(sd),
                                              __FILE__, __LINE__));
                    }
                }
                hipError_t herr = hipMalloc(
                    reinterpret_cast<void**>(&batch_mm.ranks[r].rows_dev), rows_bytes);
                if (herr != hipSuccess) {
                    restore_dev();
                    return quarantine_outputs(
                        plan, 0,
                        Status::hip_error("batch mm_rows alloc", hipGetErrorString(herr),
                                          __FILE__, __LINE__));
                }
                batch_mm.active = true;
                herr = hipMemcpyAsync(
                    batch_mm.ranks[r].rows_dev, mm_rows_host.data(), rows_bytes,
                    hipMemcpyHostToDevice, rstream);
                if (herr != hipSuccess) {
                    restore_dev();
                    return quarantine_outputs(
                        plan, 0,
                        Status::hip_error("batch mm_rows upload", hipGetErrorString(herr),
                                          __FILE__, __LINE__));
                }
                auto slice_ptr_for_rank = [&](const MmSlice& sl) -> const bf16_t* {
                    const bf16_t* base = (r == 0u)
                        ? sl.mm->embeds_dev
                        : ((r - 1u < sl.mm->tp_embeds_dev.size())
                               ? sl.mm->tp_embeds_dev[r - 1u].second
                               : nullptr);
                    if (base == nullptr) return nullptr;
                    return base + static_cast<std::size_t>(sl.first_idx) * sl.hidden_size;
                };
                const bf16_t* embeds_ptr = nullptr;
                if (mm_slices.size() == 1u) {
                    embeds_ptr = slice_ptr_for_rank(mm_slices[0]);
                    if (embeds_ptr == nullptr) {
                        restore_dev();
                        return quarantine_outputs(
                            plan, 0,
                            Status::invalid_state(
                                "missing TP multimodal embeddings for rank", __FILE__, __LINE__));
                    }
                } else {
                    const std::size_t total_bytes =
                        static_cast<std::size_t>(total_mm) * mm_hidden * sizeof(bf16_t);
                    herr = hipMalloc(
                        reinterpret_cast<void**>(&batch_mm.ranks[r].embeds_tmp_dev), total_bytes);
                    if (herr != hipSuccess) {
                        restore_dev();
                        return quarantine_outputs(
                            plan, 0,
                            Status::hip_error("batch mm_embeds gather alloc",
                                              hipGetErrorString(herr), __FILE__, __LINE__));
                    }
                    std::size_t row_off = 0u;
                    for (const auto& sl : mm_slices) {
                        const bf16_t* src_ptr = slice_ptr_for_rank(sl);
                        if (src_ptr == nullptr) {
                            restore_dev();
                            return quarantine_outputs(
                                plan, 0,
                                Status::invalid_state(
                                    "missing TP multimodal embeddings for rank",
                                    __FILE__, __LINE__));
                        }
                        const std::size_t copy_bytes =
                            static_cast<std::size_t>(sl.count) * sl.hidden_size * sizeof(bf16_t);
                        herr = hipMemcpyAsync(
                            batch_mm.ranks[r].embeds_tmp_dev + row_off * sl.hidden_size,
                            src_ptr, copy_bytes, hipMemcpyDeviceToDevice, rstream);
                        if (herr != hipSuccess) {
                            restore_dev();
                            return quarantine_outputs(
                                plan, 0,
                                Status::hip_error("batch mm_embeds gather copy",
                                                  hipGetErrorString(herr), __FILE__, __LINE__));
                        }
                        row_off += sl.count;
                    }
                    embeds_ptr = batch_mm.ranks[r].embeds_tmp_dev;
                }
                mm_exec_opts[r] = (r < verify_options.size())
                    ? verify_options[r]
                    : (verify_options.empty() ? ExecuteBatchOptions{} : verify_options.front());
                mm_exec_opts[r].mm_embeds = embeds_ptr;
                mm_exec_opts[r].mm_embed_rows = batch_mm.ranks[r].rows_dev;
                mm_exec_opts[r].mm_embed_count = total_mm;
                mm_exec_opts[r].mm_embed_hidden = mm_hidden;
            }
            restore_dev();
            has_mm_exec_opt = true;
        }
    }

    auto exec_result = [&]() -> Result<BatchExecutionOutput> {
        schedule_next_ple_prefetch();
        if (tp_batch_hook_ != nullptr) {
            if (armed_burst != nullptr) {
                std::array<ExecuteBatchOptions, 2u> burst_opts{};
                burst_opts[0].mcu_batch_burst = armed_burst;
                return tp_batch_hook_->on_execute(plan.batch, burst_opts.data());
            }
            if (has_mm_exec_opt) {
                return tp_batch_hook_->on_execute(plan.batch, mm_exec_opts.data());
            }
            return verify_options.empty() ? tp_batch_hook_->on_execute(plan.batch)
                                          : tp_batch_hook_->on_execute(plan.batch, verify_options.data());
        }
        if (armed_burst != nullptr) {
            ExecuteBatchOptions burst_opt{};
            burst_opt.mcu_batch_burst = armed_burst;
            return execute_batch(executor_, plan.batch, stream_, burst_opt);
        }
        if (has_mm_exec_opt) return execute_batch(executor_, plan.batch, stream_, mm_exec_opts.front());
        if (verify_options.empty()) {
            bool need_dflash_decode_taps = false;
            if (dflash_.adaptive && !dflash_auto_ar_active_) {
                for (const auto& scheduled : plan.scheduled_requests) {
                    if (scheduled.execution_class != ::shelf::runtime::ExecutionClass::DECODE) {
                        continue;
                    }
                    RuntimeRequest* request = resolve(scheduled);
                    if (request != nullptr && request->dflash != nullptr &&
                        request->pending_decode_token >= 0) {
                        need_dflash_decode_taps = true;
                        break;
                    }
                }
            }
            if (executor_.config.target_hidden_tap_count != 0u && !need_dflash_decode_taps) {
                ExecuteBatchOptions tapless_opt{};
                tapless_opt.skip_target_taps = true;
                return execute_batch(executor_, plan.batch, stream_, tapless_opt);
            }
            return execute_batch(executor_, plan.batch, stream_);
        }
        return execute_batch(executor_, plan.batch, stream_, verify_options.front());
    }();
    batch_mm.release();
    const auto bt_exec_end = bt_wall ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    const double exec_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - exec_started)
                               .count();
    for (auto& scheduled : plan.scheduled_requests) {
        if (scheduled.execution_class != ::shelf::runtime::ExecutionClass::PREFILL) {
            continue;
        }
        RuntimeRequest* prefill_request = resolve(scheduled);
        if (prefill_request != nullptr) {
            prefill_request->prefill_ms += exec_ms;
            const uint32_t processed =
                scheduled.prefix_tokens + scheduled.num_tokens;
            if (exec_result.ok() && have_ple)
                prefill_request->ple_history_stale = processed < prefill_request->input_tokens.size();
            const uint32_t base = prefill_request->restored_tokens;
            const uint32_t processed_new = processed > base ? processed - base : 0u;
            const uint32_t last_new =
                prefill_request->prefill_log_tokens > base
                    ? prefill_request->prefill_log_tokens - base
                    : 0u;
            const double interval_ms =
                prefill_request->prefill_ms - prefill_request->prefill_log_ms;
            if (interval_ms >= 3000.0 && processed_new > last_new) {
                std::fprintf(
                    stderr,
                    "[req %lld] prefill_tok_s=%.1f tokens=%u interval_s=%.2f\n",
                    static_cast<long long>(prefill_request->external_request_id),
                    static_cast<double>(processed_new - last_new) * 1000.0 /
                        interval_ms,
                    processed_new, interval_ms / 1000.0);
                prefill_request->prefill_log_ms = prefill_request->prefill_ms;
                prefill_request->prefill_log_tokens = processed;
            }
        }
    }
    if (!exec_result.ok()) {
        Status first_error = armed_burst != nullptr ? rollback_mcu_burst_reservations() : Status::make_ok();
        rollback_pending_captures();
        for (auto& scheduled : plan.scheduled_requests) {
            if (!scheduled.sequence->is_poisoned()) {
                continue;
            }
            RuntimeRequest* request = resolve(scheduled);
            if (request != nullptr && request->state == RequestState::Active) {
                auto st = finish_request(*request, FinishReason::Error, stream_);
                if (!st.ok() && first_error.ok()) {
                    first_error = st;
                }
            }
        }
        if (!first_error.ok()) {
            return first_error;
        }
        return exec_result.status();
    }

    BatchExecutionOutput output = exec_result.release();

    if (armed_burst != nullptr) {
        const auto& mcu_burst = *armed_burst;
        if (mcu_burst.use_kv_freelist) {
            std::vector<uint8_t> used(mcu_burst_freelist_pages.size(), 0u);
            if (mcu_burst.executed) {
                const uint32_t ac = mcu_burst.kv_alloc_count;
                if (ac > mcu_burst_freelist_pages.size() ||
                    ac + mcu_burst.kv_freelist_remaining != mcu_burst_freelist_pages.size()) {
                    for (const uint32_t pg : mcu_burst_freelist_pages) (void)kv_pool_.release(pg);
                    mcu_burst_freelist_pages.clear();
                    return quarantine_outputs(plan, 0, Status::invalid_state(
                        "invalid MCU KV freelist accounting", __FILE__, __LINE__));
                }
                for (uint32_t i = 0u; i < ac; ++i) {
                    const auto& e = mcu_burst.kv_alloc_log[i];
                    RuntimeRequest* req = (e.row < plan.batch.num_requests)
                        ? resolve(plan.scheduled_requests[e.row])
                        : nullptr;
                    std::size_t found_idx = mcu_burst_freelist_pages.size();
                    for (std::size_t j = 0u; j < mcu_burst_freelist_pages.size(); ++j) {
                        if (used[j] == 0u && mcu_burst_freelist_pages[j] == e.phys_page) {
                            found_idx = j;
                            break;
                        }
                    }
                    if (req == nullptr || req->sequence.slot != e.slot ||
                        req->sequence.block_table.size() != e.block_idx ||
                        found_idx == mcu_burst_freelist_pages.size()) {
                        for (std::size_t j = 0u; j < mcu_burst_freelist_pages.size(); ++j) {
                            if (used[j] == 0u) (void)kv_pool_.release(mcu_burst_freelist_pages[j]);
                        }
                        mcu_burst_freelist_pages.clear();
                        return quarantine_outputs(plan, 0, Status::invalid_state(
                            "invalid MCU KV freelist alloc log entry", __FILE__, __LINE__));
                    }
                    used[found_idx] = 1u;
                    req->sequence.block_table.push_back(e.phys_page);
                }
            }
            Status rel_err = Status::make_ok();
            for (std::size_t j = 0u; j < mcu_burst_freelist_pages.size(); ++j) {
                if (used[j] == 0u) {
                    const auto st = kv_pool_.release(mcu_burst_freelist_pages[j]);
                    if (!st.ok() && rel_err.ok()) rel_err = st;
                }
            }
            mcu_burst_freelist_pages.clear();
            if (!rel_err.ok()) return quarantine_outputs(plan, 0, rel_err);
        }
        const uint32_t done = mcu_burst.executed ? mcu_burst.steps_executed : 1u;
        for (uint32_t r = 0u; r < plan.batch.num_requests; ++r) {
            RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
            if (!req || done == 0u || done > mcu_burst.max_burst_steps ||
                req->sequence.position != mcu_burst_base_pos[r] + done) {
                return quarantine_outputs(plan, 0, Status::invalid_state(
                    "invalid MCU burst commit position", __FILE__, __LINE__));
            }
            if (mcu_burst.executed) {
                for (uint32_t s = 0u; s < done; ++s) {
                    const int32_t tok = mcu_burst.step_tokens[s][r];
                    if (tok < 0 || (s + 1u < done && !req->ignore_eos &&
                                    shelf::scheduling::is_stop_token(config_.eos_token_ids, tok))) {
                        return quarantine_outputs(plan, 0, Status::invalid_state(
                            "invalid MCU burst token sequence", __FILE__, __LINE__));
                    }
                }
            }
            const auto st = spec_trim_kv_to_position(req->sequence, config_.page_tokens, stream_);
            if (!st.ok()) return quarantine_outputs(plan, 0, st);
        }
    }
    if (armed_burst != nullptr && armed_burst->executed) {
        const auto& mcu_burst = *armed_burst;
        const uint32_t steps_done = mcu_burst.steps_executed;
        const uint32_t nreq = plan.batch.num_requests;
        Status first_error = Status::make_ok();
        std::array<int32_t, ::shelf::runtime::gpu_mcu::kMultiReqMaxBurstSteps> fed_tokens{};
        for (uint32_t r = 0u; r < nreq; ++r) {
            RuntimeRequest* req = resolve(plan.scheduled_requests[r]);
            if (mcu_burst.has_mcu_ple && executor_.external_input_mcu_ple_advance) {
                fed_tokens[0] = mcu_burst.initial_tokens[r];
                for (uint32_t s = 1u; s < steps_done; ++s) {
                    fed_tokens[s] = mcu_burst.step_tokens[s - 1u][r];
                }
                executor_.external_input_mcu_ple_advance(
                    req->sequence.slot, mcu_burst_base_pos[r],
                    std::span<const int32_t>(fed_tokens.data(), steps_done));
            }
            for (uint32_t s = 0u; s < steps_done; ++s) {
                const int32_t tok = mcu_burst.step_tokens[s][r];
                const CommitAction action = commit_sampled_token(*req, tok, config_.eos_token_ids);
                if (action == CommitAction::Finished) {
                    const Status fst = finish_request(*req, req->finish_reason, stream_);
                    if (!fst.ok() && first_error.ok()) first_error = fst;
                    break;
                }
            }
        }
        if (!first_error.ok()) return first_error;
        record_adaptive_actual();
        return StepResult{true, steps_done * nreq + dflash_tokens, nreq + dflash_requests};
    }

    auto* host_sampled = static_cast<int32_t*>(executor_.host_sampled_staging);
    if (output.num_outputs > executor_.host_sampled_staging_bytes / sizeof(int32_t)) {
        rollback_pending_captures();
        return quarantine_outputs(plan, 0, Status::invalid_state("sample output exceeds host staging", __FILE__, __LINE__));
    }
    if (output.num_outputs > 0) {
        hipError_t copy_err = hipMemcpy(
            host_sampled,
            output.sampled_tokens.data<int32_t>(),
            output.num_outputs * sizeof(int32_t),
            hipMemcpyDeviceToHost);
        if (copy_err != hipSuccess) {
            rollback_pending_captures();
            return quarantine_outputs(plan, 0, Status::hip_error(
                "step hipMemcpy sampled tokens",
                hipGetErrorString(copy_err), __FILE__, __LINE__));
        }
    }

    for (const auto& pending : pending_tail_captures) {
        RuntimeRequest* request = resolve(plan.scheduled_requests[pending.request_index]);
        if (request != nullptr) {
            request->prefix_tail_captured_pos = pending.tail;
        }
    }

    const auto bt_sync_end = bt_wall ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    const Status first_error = commit_plan_outputs(plan, host_sampled, output.num_outputs);
    if (!first_error.ok()) {
        return first_error;
    }
    for (const auto& scheduled : plan.scheduled_requests) {
        if (scheduled.execution_class != ::shelf::runtime::ExecutionClass::PREFILL) continue;
        RuntimeRequest* req = resolve(scheduled);
        if (req != nullptr && req->mm_prefill != nullptr &&
            req->sequence.position >= req->input_tokens.size()) {
            const Status released = release_all_resident_decode();
            if (!released.ok()) return released;
            req->mm_prefill->release_all();
            req->mm_prefill.reset();
        }
    }

    if (bt_wall && bt_decode) {
        const auto bt_end = std::chrono::steady_clock::now();
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &bt_cpu_end);
        const double cpu_ms = (bt_cpu_end.tv_sec - bt_cpu_start.tv_sec) * 1000.0 +
                              (bt_cpu_end.tv_nsec - bt_cpu_start.tv_nsec) / 1000000.0;
        auto ms = [](auto x, auto y) {
            return std::chrono::duration<double, std::milli>(y - x).count();
        };
        std::fprintf(stderr, "STEPWALL rows=%u pre=%.3f exec_submit=%.3f sync=%.3f post=%.3f total=%.3f cpu=%.3f\n",
                     plan.batch.num_requests, ms(bt_step_t0, exec_started),
                     ms(exec_started, bt_exec_end), ms(bt_exec_end, bt_sync_end),
                     ms(bt_sync_end, bt_end), ms(bt_step_t0, bt_end), cpu_ms);
    }
    record_adaptive_actual();
    return StepResult{true, plan.batch.num_tokens + dflash_tokens,
                      plan.batch.num_requests + dflash_requests};
}

Status ContinuousBatcher::open_dflash2_context(RuntimeRequest& request) {
    if (request.dflash != nullptr) {
        return Status::make_ok();
    }
    if (dflash_.sessions == nullptr) {
        return Status::invalid_state("dflash2 session pool is not bound", __FILE__, __LINE__);
    }
    auto index_result = dflash_.sessions->acquire();
    if (!index_result.ok()) {
        return index_result.status();
    }
    const uint32_t index = index_result.value();
    DFlash2SessionPool& pool = *dflash_.sessions;
    auto session = std::make_unique<DFlash2RequestSession>();
    session->context = &pool.slot(index).context;
    session->pool_index = index;
    request.dflash = std::move(session);
    request.dflash_used = true;
    return Status::make_ok();
}

Status ContinuousBatcher::open_dflash2_session(RuntimeRequest& request) {
    if (false) {
        std::fprintf(stderr, "PFXDBG open_session enter\n");
    }
    if (request.dflash == nullptr) {
        return Status::invalid_state("dflash2 session requires a session", __FILE__,
                                     __LINE__);
    }
    if (request.dflash->context == nullptr) {
        return Status::invalid_state("dflash2 session requires a context", __FILE__,
                                     __LINE__);
    }
    DFlash2RequestSession& session = *request.dflash;
    if (dflash_.adaptive) {
        session.adaptive = DFlash2AdaptiveController(dflash_.num_drafts);
        if (executor_.config.custom_decode.dflash2_adaptive_profile != nullptr) {
            session.adaptive.set_cost_profile(*executor_.config.custom_decode.dflash2_adaptive_profile);
        }
        session.adaptive_rows = session.adaptive.current_k + 1u;
    }
    if (request.max_new_tokens == 0u) {
        request.finish_reason = FinishReason::MaxNewTokens;
        return Status::make_ok();
    }
    DFlash2SpecDecoderConfig decoder_config;
    decoder_config.num_drafts = dflash_.num_drafts;
    decoder_config.tree_budget = dflash_.tree_budget;
    decoder_config.eos_tokens =
        request.ignore_eos ? shelf::scheduling::StopTokens{} : config_.eos_token_ids;
    decoder_config.host_token_ids = dflash_.host_token_ids;
    decoder_config.sampled_ids_only = config_.sampled_ids_only;
    DFlash2SpecWorkspace* workspace = nullptr;
    if (dflash_.sessions != nullptr) {
        workspace = &dflash_.sessions->slot(session.pool_index).workspace;
    }
    auto decoder_result = create_dflash2_spec_decoder(
        executor_, *dflash_.executor, *session.context,
        request.sequence, gdn_pool_, *dflash_.arena,
        decoder_config, stream_, dflash_.rank_bindings,
        tp_batch_hook_, workspace);
    if (!decoder_result.ok()) {
        return decoder_result.status();
    }
    session.decoder =
        std::make_unique<DFlash2SpecDecoder>(decoder_result.release());
    session.decoder->timing = &session.timing;
    dflash2_spec_decoder_set_sampling(*session.decoder, active_sampling(request));
    const uint32_t prompt_count =
        static_cast<uint32_t>(request.input_tokens.size());
    const uint32_t page_tokens = config_.page_tokens;
    const auto prefill_started = std::chrono::steady_clock::now();
    auto last_prefill_log = prefill_started;
    uint32_t last_prefill_offset = request.restored_tokens;
    auto save_input_boundary = [&](uint32_t offset) {
        const auto now = std::chrono::steady_clock::now();
        const double interval_s = std::chrono::duration<double>(
                                      now - last_prefill_log)
                                      .count();
        if (interval_s >= 3.0 && offset > last_prefill_offset) {
            const uint32_t delta = offset - last_prefill_offset;
            std::fprintf(stderr,
                         "[req %lld] prefill_tok_s=%.1f tokens=%u interval_s=%.2f\n",
                         static_cast<long long>(request.external_request_id),
                         static_cast<double>(delta) / interval_s,
                         offset - request.restored_tokens, interval_s);
            last_prefill_log = now;
            last_prefill_offset = offset;
        }
        if (prefix_cache_ == nullptr || page_tokens == 0u) {
            return;
        }
        if (request.sequence.position != offset) {
            return;
        }
        prefix_save_prefill(request);
    };
    const bool inline_tail_supported =
        prefix_cache_ != nullptr &&
        !request.sequence.has_multimodal &&
        prefix_cache_->strategy() == PrefixCacheStrategy::Radix &&
        prefix_cache_->capture_slots() > 0u;
    const bool keep_tail_boundary = prefix_cache_ != nullptr && !request.sequence.has_multimodal;
    const uint32_t tail_position = keep_tail_boundary
        ? dflash2_prefill_tail_position(prompt_count, page_tokens) : 0u;
    const uint32_t first_checkpoint =
        !request.sequence.has_multimodal &&
        prefix_cache_ != nullptr && prefix_cache_->strategy() == PrefixCacheStrategy::Radix &&
                request.prefix_hint_position != 0u
            ? request.prefix_hint_position
            : (request.sequence.has_multimodal ? 0u : request.prefix_save_position);
    uint32_t second_checkpoint =
        tail_position != first_checkpoint ? tail_position : 0u;
    std::vector<PrefixBoundaryCapturePlan> inline_rank_plans;
    DFlash2InlineTailCapture inline_tail_capture;
    const DFlash2InlineTailCapture* inline_tail_ptr = nullptr;
    if (inline_tail_supported && tail_position != 0u &&
        tail_position > request.restored_tokens) {
        bool acquired_here = false;
        if (request.prefix_capture == 0) {
            auto cap = prefix_cache_->acquire_prefill_capture(request.sequence);
            if (cap.ok()) {
                request.prefix_capture = cap.value();
                acquired_here = true;
            }
        }
        if (request.prefix_capture != 0) {
            auto slot_res =
                prefix_cache_->capture_slot_for(request.prefix_capture, request.sequence);
            if (slot_res.ok()) {
                const uint32_t rank_count = tp_batch_hook_ != nullptr
                    ? tp_batch_hook_->on_prefix_rank_count()
                    : 1u;
                inline_rank_plans.resize(rank_count);
                bool pools_ok = true;
                for (uint32_t r = 0u; r < rank_count; ++r) {
                    GdnStatePool* cap_gdn = nullptr;
                    ::shelf::state::QsaKeyStatePool* cap_qsa = nullptr;
                    ::shelf::state::PleConvStatePool* cap_ple = nullptr;
                    if (!prefix_cache_->capture_pools(r, cap_gdn, cap_qsa, cap_ple).ok()) {
                        pools_ok = false;
                        break;
                    }
                    inline_rank_plans[r].gdn_pool = cap_gdn;
                    inline_rank_plans[r].qsa_pool = cap_qsa;
                    inline_rank_plans[r].ple_pool = cap_ple;
                }
                if (pools_ok) {
                    inline_tail_capture.tail_position = tail_position;
                    inline_tail_capture.destination_slot = slot_res.value();
                    inline_tail_capture.per_rank = inline_rank_plans;
                    inline_tail_capture.on_tail_captured =
                        [&](uint32_t captured_pos) -> Status {
                            if (request.sequence.position < captured_pos ||
                                captured_pos > request.input_tokens.size() ||
                                captured_pos == 0u ||
                                captured_pos % page_tokens != 0u) {
                                return Status::make_ok();
                            }
                            const std::vector<uint32_t> tail_tokens(
                                request.input_tokens.begin(),
                                request.input_tokens.begin() +
                                    static_cast<std::ptrdiff_t>(captured_pos));
                            SpecRingRef ring;
                            const SpecRingRef* ring_ptr = nullptr;
                            if (request.dflash != nullptr &&
                                request.dflash->context != nullptr &&
                                request.dflash->context->initialized) {
                                ring.k = request.dflash->context->k_ring.data<bf16_t>();
                                ring.v = request.dflash->context->v_ring.data<bf16_t>();
                                ring.length = request.dflash->context->length;
                                ring.next_position = request.dflash->context->next_position;
                                ring_ptr = &ring;
                            }
                            Status cap_st = prefix_cache_->save_captured_boundary(
                                request.prefix_capture, request.sequence, tail_tokens,
                                captured_pos, stream_, ring_ptr);
                            if (cap_st.ok()) {
                                request.prefix_last_save_position =
                                    std::max(request.prefix_last_save_position,
                                             captured_pos);
                                if (request.prefix_tail_position == captured_pos) {
                                    request.prefix_tail_position = 0u;
                                }
                            }
                            return cap_st;
                        };
                    inline_tail_ptr = &inline_tail_capture;
                    second_checkpoint = 0u;
                }
            }
            if (inline_tail_ptr == nullptr && acquired_here) {
                (void)prefix_cache_->cancel_capture(request.prefix_capture);
                request.prefix_capture = 0u;
            }
        }
    }
    const bool chain_auto_budget =
        dflash_.verify_row_budget_override == 0u &&
        dflash_.budget_policy == SpecBudgetPolicy::Auto &&
        !dflash_.batch->tree_budget_auto && dflash_.batch->tree_budget == 0u;
    const uint32_t prefill_auto_budget = chain_auto_budget
        ? default_dflash2_auto_verify_budget(
              executor_.verify_batch_row_budget(),
              std::min({dflash_.batch->max_rows,
                        executor_.config.max_scheduled_output_rows,
                        config_.max_num_batched_tokens}))
        : 0u;
    if (chain_auto_budget && prefill_auto_budget != 0u &&
        prefix_cache_ == nullptr && !request.sequence.has_multimodal &&
        !request.structured_dflash &&
        request.restored_tokens == 0u && request.token_bitmask == nullptr &&
        request.prefix_junction_position == 0u && first_checkpoint == 0u &&
        session.context->length == 0u && session.context->next_position == 0u &&
        tp_batch_hook_ == nullptr && gdn_pool_.device_view().num_gdn_states == 0u &&
        (dflash_auto_ar_active_ || dflash2_batch_auto_ar_active(requests_, prefill_auto_budget))) {
        dflash_auto_ar_active_ = true;
        dflash_auto_ar_low_rounds_ = 0u;
        session.deferred_prefill = true;
        return Status::make_ok();
    }
    bool defer_context = false;
    if (prefix_cache_ == nullptr && !request.sequence.has_multimodal &&
        !request.structured_dflash && request.restored_tokens == 0u &&
        request.token_bitmask == nullptr && request.prefix_junction_position == 0u &&
        first_checkpoint == 0u && session.context->length == 0u && session.context->next_position == 0u &&
        dflash_.adaptive && dflash_.verify_row_budget_override == 0u &&
        dflash_.budget_policy == SpecBudgetPolicy::Auto && !dflash_.batch->tree_budget_auto &&
        dflash_.batch->tree_budget == 0u) {
        const uint32_t max_rows = std::min({dflash_.batch->max_rows,
            executor_.config.max_scheduled_output_rows, config_.max_num_batched_tokens});
        defer_context = dflash2_prefill_auto_ar(requests_, default_dflash2_auto_verify_budget(
            executor_.verify_batch_row_budget(), max_rows));
    }
    DFlash2MultimodalPrefill dflash_mm{};
    const DFlash2MultimodalPrefill* dflash_mm_ptr = nullptr;
    if (request.mm_prefill != nullptr) {
        Status prep_st = ensure_mm_embeds_device(request);
        if (!prep_st.ok()) {
            (void)dflash2_spec_decoder_shutdown(*session.decoder);
            session.decoder.reset();
            return prep_st;
        }
        dflash_mm.embed_positions = request.mm_prefill->embed_positions.data();
        dflash_mm.num_embeds = request.mm_prefill->num_embeds;
        dflash_mm.hidden_size = request.mm_prefill->hidden_size;
        dflash_mm.embeds_dev = request.mm_prefill->embeds_dev;
        dflash_mm.tp_embeds_dev.reserve(request.mm_prefill->tp_embeds_dev.size());
        for (const auto& entry : request.mm_prefill->tp_embeds_dev) {
            dflash_mm.tp_embeds_dev.push_back(entry.second);
        }
        dflash_mm_ptr = &dflash_mm;
    }
    auto prefill_result = dflash2_spec_prefill(
        *session.decoder, request.input_tokens.data(), prompt_count,
        request.restored_tokens, 0u,
        (prefix_cache_ != nullptr && !request.sequence.has_multimodal)
            ? std::function<void(uint32_t)>(save_input_boundary)
            : std::function<void(uint32_t)>{},
        first_checkpoint, second_checkpoint,
        request.grammar_delayed ? nullptr : request.token_bitmask,
        inline_tail_ptr, request.prefix_junction_position, defer_context,
        dflash_mm_ptr);
    if (request.mm_prefill != nullptr) {
        (void)release_all_resident_decode();
        request.mm_prefill->release_all();
        request.mm_prefill.reset();
    }
    request.prefill_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - prefill_started)
                              .count();
    if (!prefill_result.ok()) {
        (void)dflash2_spec_decoder_shutdown(*session.decoder);
        session.decoder.reset();
        return prefill_result.status();
    }
    session.pending_token = prefill_result.value().pending_token;
    session.ready = true;
    request.generated.push_back(session.pending_token);
    note_generated_token(request, session.pending_token);
    if (config_.ngram.enabled) {
        request.ngram.ingest_timed(session.pending_token);
    }
    request.generated_tokens = 1u;
    prefix_begin_capture(request);
    if (dflash_.stats != nullptr) {
        DFlash2BatcherStats& stats = *dflash_.stats;
        uint64_t history_bytes = 0;
        for (const DFlash2GdnRankState& rank : session.decoder->gdn_ranks) {
            if (!rank.history.initialized) continue;
            history_bytes += static_cast<uint64_t>(rank.history.rows) *
                             static_cast<uint64_t>(rank.history.conv_state_bytes +
                                                   rank.history.recurrent_state_bytes);
        }
        stats.gdn_history_bytes = history_bytes;
        stats.gdn_snapshot_bytes = session.decoder->gdn_snapshot_bytes;
        stats.gdn_compact_bytes = session.decoder->gdn_compact_bytes;
    }
    if (!request.ignore_eos &&
        shelf::scheduling::is_stop_token(config_.eos_token_ids, session.pending_token)) {
        request.finish_reason = FinishReason::Eos;
    }
    return Status::make_ok();
}

Status ContinuousBatcher::open_dflash2_sessions_batch(
    std::span<RuntimeRequest*> batch_requests) {
    if (batch_requests.empty()) return Status::make_ok();
    const uint32_t tap_count = executor_.config.target_hidden_tap_count;
    if (dflash_.executor == nullptr || tap_count == 0u ||
        tap_count > shelf::kernel::kDFlash2MaxTargetTaps) {
        return Status::invalid_state("dflash2 batch prefill missing taps", __FILE__, __LINE__);
    }
    const auto prefill_started = std::chrono::steady_clock::now();
    const std::size_t n_reqs = batch_requests.size();
    std::vector<int32_t> flat_tokens;
    std::vector<ScheduledRequest> scheduled;
    std::vector<dflash2::DFlash2MultiTapAppendSlot> tap_slots;
    scheduled.reserve(n_reqs);
    tap_slots.reserve(n_reqs);
    uint32_t total_tokens = 0u;
    for (RuntimeRequest* req : batch_requests) {
        total_tokens += static_cast<uint32_t>(req->input_tokens.size());
    }
    flat_tokens.reserve(total_tokens);

    auto cleanup_decoders = [&]() {
        for (RuntimeRequest* req : batch_requests) {
            if (req->dflash != nullptr && req->dflash->decoder != nullptr && !req->dflash->ready) {
                (void)dflash2_spec_decoder_shutdown(*req->dflash->decoder);
                req->dflash->decoder.reset();
            }
        }
    };

    for (RuntimeRequest* req : batch_requests) {
        DFlash2RequestSession& session = *req->dflash;
        if (dflash_.adaptive) {
            session.adaptive = DFlash2AdaptiveController(dflash_.num_drafts);
            if (executor_.config.custom_decode.dflash2_adaptive_profile != nullptr) {
                session.adaptive.set_cost_profile(
                    *executor_.config.custom_decode.dflash2_adaptive_profile);
            }
            session.adaptive_rows = session.adaptive.current_k + 1u;
        }
        DFlash2SpecDecoderConfig decoder_config;
        decoder_config.num_drafts = dflash_.num_drafts;
        decoder_config.tree_budget = dflash_.tree_budget;
        decoder_config.eos_tokens =
            req->ignore_eos ? shelf::scheduling::StopTokens{} : config_.eos_token_ids;
        decoder_config.host_token_ids = dflash_.host_token_ids;
        decoder_config.sampled_ids_only = config_.sampled_ids_only;
        DFlash2SpecWorkspace* workspace = nullptr;
        if (dflash_.sessions != nullptr) {
            workspace = &dflash_.sessions->slot(session.pool_index).workspace;
        }
        auto decoder_result = create_dflash2_spec_decoder(
            executor_, *dflash_.executor, *session.context,
            req->sequence, gdn_pool_, *dflash_.arena,
            decoder_config, stream_, dflash_.rank_bindings,
            tp_batch_hook_, workspace);
        if (!decoder_result.ok()) {
            cleanup_decoders();
            return decoder_result.status();
        }
        session.decoder = std::make_unique<DFlash2SpecDecoder>(decoder_result.release());
        session.decoder->timing = &session.timing;
        dflash2_spec_decoder_set_sampling(*session.decoder, active_sampling(*req));
        Status rst = dflash2::dflash2_context_reset(*session.context, 0u);
        if (!rst.ok()) {
            cleanup_decoders();
            return rst;
        }
        const uint32_t begin = static_cast<uint32_t>(flat_tokens.size());
        const uint32_t prompt = static_cast<uint32_t>(req->input_tokens.size());
        flat_tokens.insert(flat_tokens.end(), req->input_tokens.begin(), req->input_tokens.end());
        ScheduledRequest sr{};
        sr.sequence = &req->sequence;
        sr.handle = req->sequence.request_handle();
        sr.execution_class = ExecutionClass::PREFILL;
        sr.token_begin = begin;
        sr.num_tokens = prompt;
        sr.prefix_tokens = 0u;
        sr.compute_logits = true;
        sr.sample = true;
        sr.num_output_rows = 1u;
        sr.sampling = active_sampling(*req);
        scheduled.push_back(sr);
        tap_slots.push_back(dflash2::DFlash2MultiTapAppendSlot{
            session.context,
            begin,
            prompt,
            0u,
        });
    }

    ScheduledBatch batch{};
    batch.token_ids = flat_tokens.data();
    batch.token_ids_location = TokenIdsLocation::Host;
    batch.requests = scheduled;
    batch.num_tokens = total_tokens;
    batch.num_requests = static_cast<uint32_t>(n_reqs);
    batch.num_prefill_requests = static_cast<uint32_t>(n_reqs);
    batch.num_decode_requests = 0u;
    batch.num_verify_requests = 0u;
    batch.speculative_verify = false;
    batch.sampled_ids_only = config_.sampled_ids_only;

    auto exec_res = execute_batch(executor_, batch, stream_);
    if (!exec_res.ok()) {
        cleanup_decoders();
        return exec_res.status();
    }
    const BatchExecutionOutput& output = exec_res.value();

    std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> tap_ptrs{};
    for (uint32_t t = 0u; t < tap_count; ++t) {
        tap_ptrs[t] = executor_.dflash_target_hidden[t].data<bf16_t>();
    }
    Status tap_st = dflash2::dflash2_append_target_taps_multi(
        *dflash_.executor, tap_ptrs.data(), tap_count,
        tap_slots.data(), static_cast<uint32_t>(tap_slots.size()), stream_);
    if (!tap_st.ok()) {
        cleanup_decoders();
        return tap_st;
    }

    if (output.num_outputs < n_reqs || output.sampled_tokens.data<int32_t>() == nullptr) {
        cleanup_decoders();
        return Status::invalid_state("dflash2 batch prefill sample output mismatch",
                                     __FILE__, __LINE__);
    }
    std::vector<int32_t> sampled_fallback;
    int32_t* sampled_dst = nullptr;
    if (dflash_tokens_host_pinned_ != nullptr && n_reqs <= dflash_tokens_host_pinned_cap_) {
        sampled_dst = dflash_tokens_host_pinned_;
    } else {
        sampled_fallback.assign(n_reqs, -1);
        sampled_dst = sampled_fallback.data();
    }
    const hipError_t copy_err = hipMemcpyAsync(
        sampled_dst, output.sampled_tokens.data<int32_t>(),
        n_reqs * sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
    if (copy_err != hipSuccess) {
        cleanup_decoders();
        return Status::hip_error("dflash2 batch prefill sample copy",
                                 hipGetErrorString(copy_err), __FILE__, __LINE__);
    }
    const hipError_t sync_err = hipStreamSynchronize(stream_);
    if (sync_err != hipSuccess) {
        cleanup_decoders();
        return Status::hip_error("dflash2 batch prefill sync",
                                 hipGetErrorString(sync_err), __FILE__, __LINE__);
    }
    const int32_t* sampled_host = sampled_dst;

    for (std::size_t i = 0u; i < n_reqs; ++i) {
        if (sampled_host[i] < 0) {
            cleanup_decoders();
            return Status::invalid_state("dflash2 batch prefill produced no token",
                                         __FILE__, __LINE__);
        }
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - prefill_started)
                                  .count();
    for (std::size_t i = 0u; i < n_reqs; ++i) {
        RuntimeRequest& request = *batch_requests[i];
        DFlash2RequestSession& session = *request.dflash;
        const int32_t tok = sampled_host[i];
        request.prefill_ms += prefill_ms;
        session.decoder->sample_index += 1u;
        session.decoder->token_history.assign(
            request.input_tokens.begin(), request.input_tokens.end());
        session.decoder->token_history.push_back(tok);
        session.pending_token = tok;
        session.ready = true;
        request.generated.push_back(tok);
        note_generated_token(request, tok);
        if (config_.ngram.enabled) {
            request.ngram.ingest_timed(tok);
        }
        request.generated_tokens = 1u;
        prefix_begin_capture(request);
        if (!request.ignore_eos &&
            shelf::scheduling::is_stop_token(config_.eos_token_ids, tok)) {
            request.finish_reason = FinishReason::Eos;
        }
    }
    return Status::make_ok();
}

Status ContinuousBatcher::collect_dflash2_round(std::vector<RuntimeRequest*>& active,
                                                DFlash2RoundState& state,
                                                bool& executed) {
    if (!dflash2_available()) {
        return Status::make_ok();
    }
    constexpr bool host_trace = false;
    state.host_wall_start = host_trace ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
    if (host_trace) clock_gettime(CLOCK_THREAD_CPUTIME_ID, &state.host_start);
    const bool chain_batch = !dflash_.batch->tree_budget_auto && dflash_.batch->tree_budget == 0u;
    const uint32_t max_batch_rows = std::min({dflash_.batch->max_rows,
        executor_.config.max_scheduled_output_rows, config_.max_num_batched_tokens});
    const uint32_t hw_verify_budget = chain_batch ? executor_.verify_batch_row_budget() : 0u;
    const bool using_auto_budget =
        dflash_.verify_row_budget_override == 0u && hw_verify_budget != 0u;
    const uint32_t verify_row_budget = effective_dflash2_verify_budget(
        hw_verify_budget, max_batch_rows, dflash_.verify_row_budget_override);
    const bool auto_ar_fallback =
        using_auto_budget && dflash_.budget_policy == SpecBudgetPolicy::Auto;
    state.verify_budget = verify_row_budget;
    state.auto_ar_fallback = auto_ar_fallback;
    uint32_t remaining_verify_rows = verify_row_budget;
    uint32_t total_decode_sessions = 0u;
    for (const RuntimeRequest* request : active) {
        if (request->state != RequestState::Active ||
            request->finish_reason != FinishReason::None ||
            request->generated_tokens >= request->max_new_tokens ||
            request->waiting_for_token_bitmask) continue;
        if (request->dflash != nullptr) {
            if (request->dflash->ready || request->dflash->deferred_prefill) ++total_decode_sessions;
        } else if (request->pending_decode_token >= 0) {
            ++total_decode_sessions;
        }
    }
    const bool hysteresis_auto_ar = auto_ar_fallback &&
        dflash2_auto_ar_hysteresis_update(
            total_decode_sessions, verify_row_budget,
            dflash_auto_ar_active_, dflash_auto_ar_low_rounds_);
    if (!auto_ar_fallback) {
        dflash_auto_ar_active_ = false;
        dflash_auto_ar_low_rounds_ = 0u;
    }
    state.adaptive_batch_size = dflash_.adaptive
        ? select_dflash2_adaptive(active, dflash_, config_, adaptive_round_,
                                  verify_row_budget, auto_ar_fallback, hysteresis_auto_ar) : 0u;
    const uint32_t active_count = std::max(1u, static_cast<uint32_t>(active.size()));
    const uint32_t batch_budget_draft_cap =
        DFlash2AdaptiveController::verify_budget_draft_cap(active_count, verify_row_budget);
    uint32_t verify_rows_per_slot = max_batch_rows / active_count;
    if (dflash_.batch->tree_budget != 0u)
        verify_rows_per_slot = std::min(verify_rows_per_slot, 2u * dflash_.batch->tree_budget - 1u);
    const uint32_t verify_cap = executor_.config.custom_decode.verify_draft_cap != 0u
        ? std::min<uint32_t>(kMaxBlockSize - 1u, executor_.config.custom_decode.verify_draft_cap)
        : kMaxBlockSize - 1u;
    const uint32_t independent_limit = std::min<uint32_t>(
        verify_cap, verify_rows_per_slot > 0u ? verify_rows_per_slot - 1u : 0u);
    const uint32_t ngram_limit = std::min(batch_budget_draft_cap, dflash_.adaptive || active_count == 1u
        ? std::min(verify_cap, std::max(dflash_.num_drafts, independent_limit))
        : std::min(verify_cap, dflash_.num_drafts));
    std::unordered_map<uint64_t, uint32_t> fixed_budget_drafts;
    if (!dflash_.adaptive && verify_row_budget != 0u) {
        std::vector<uint64_t> req_ids;
        std::vector<SpecBudgetSession> budget_sessions;
        uint32_t reserved_other = 0u;
        req_ids.reserve(active.size());
        budget_sessions.reserve(active.size());
        for (RuntimeRequest* request : active) {
            if (request->state != RequestState::Active) continue;
            if (request->dflash == nullptr) {
                if (request->generated_tokens > 0u &&
                    request->generated_tokens < request->max_new_tokens &&
                    request->finish_reason == FinishReason::None) ++reserved_other;
                continue;
            }
            if (request->finish_reason != FinishReason::None ||
                request->generated_tokens >= request->max_new_tokens ||
                !request->dflash->ready) continue;
            if (request->structured_dflash) {
                if (request->draft_mask_state == DraftMaskState::Ready) {
                    reserved_other += static_cast<uint32_t>(request->pending_drafts.size()) + 1u;
                }
                continue;
            }
            const uint32_t remaining = request->max_new_tokens - request->generated_tokens;
            const uint32_t seq_room = request->sequence.max_seq_len > request->sequence.position
                ? request->sequence.max_seq_len - request->sequence.position
                : 0u;
            const uint32_t allowance = thinking_allowance(*request);
            uint32_t desired = (remaining > 1u && seq_room >= 2u)
                ? std::min({dflash_.num_drafts, verify_cap, remaining - 1u, seq_room - 1u, allowance})
                : 0u;
            if (request->prefix_capture != 0u && config_.page_tokens != 0u && desired > 0u &&
                (!request->dflash->decoder || !dflash2_can_capture_boundary(*request->dflash->decoder))) {
                desired = std::min(desired,
                    config_.page_tokens - request->sequence.position % config_.page_tokens - 1u);
            }
            SpecBudgetSession bs{};
            bs.desired_k = desired;
            bs.min_useful_k = desired >= 2u ? 2u : desired;
            bs.has_acc_sample = request->dflash->budget_state.spec_rounds > 0u;
            bs.acc_ema = request->dflash->budget_state.acc_ema;
            bs.was_active = request->dflash->budget_state.was_active;
            bs.active_streak = request->dflash->budget_state.active_streak;
            bs.idle_streak = request->dflash->budget_state.idle_streak;
            bs.eligible = desired > 0u;
            bs.order_key = request->id;
            req_ids.push_back(request->id);
            budget_sessions.push_back(bs);
        }
        if (!req_ids.empty()) {
            std::vector<uint32_t> allocated(req_ids.size(), 0u);
            SpecBudgetConfig bcfg{};
            bcfg.verify_row_budget = verify_row_budget;
            bcfg.reserved_rows = reserved_other;
            bcfg.policy = dflash_.budget_policy;
            bcfg.engine = SpecEngineKind::DFlash2;
            bcfg.auto_ar_fallback = auto_ar_fallback;
            if (!(auto_ar_fallback &&
                  spec_auto_ar_fallback_triggered(active_count, verify_row_budget,
                                                  SpecEngineKind::DFlash2))) {
                (void)allocate_spec_draft_budget(budget_sessions, bcfg, allocated);
            }
            for (std::size_t idx = 0u; idx < req_ids.size(); ++idx) {
                fixed_budget_drafts.emplace(req_ids[idx], allocated[idx]);
            }
        }
    }
    state.slots.clear();
    state.slot_requests.clear();
    state.slot_used_ngram.clear();
    state.other_decoding_requests = 0u;
    state.timing_before.clear();
    std::vector<RuntimeRequest*> pending_finish;
    auto grants = build_kv_banker_state();
    for (std::size_t index = 0; index < active.size(); ++index) {
        RuntimeRequest* request = active[index];
        if (request->state != RequestState::Active) continue;
        if (request->dflash == nullptr) {
            if (request->generated_tokens > 0u &&
                request->generated_tokens < request->max_new_tokens &&
                request->finish_reason == FinishReason::None) ++state.other_decoding_requests;
            continue;
        }
        if (request->finish_reason != FinishReason::None) {
            pending_finish.push_back(request);
            continue;
        }
        if (request->generated_tokens >= request->max_new_tokens) {
            request->finish_reason = FinishReason::MaxNewTokens;
            pending_finish.push_back(request);
            continue;
        }
        if (!request->dflash->ready) continue;
        const uint32_t remaining = request->max_new_tokens - request->generated_tokens;
        const uint32_t seq_room = request->sequence.max_seq_len > request->sequence.position
            ? request->sequence.max_seq_len - request->sequence.position
            : 0u;
        const uint32_t allowance = thinking_allowance(*request);
        const uint32_t draft_room = (remaining > 1u && seq_room >= 2u)
            ? std::min({remaining - 1u, seq_room - 1u, allowance})
            : 0u;
        const SamplingConfig effective_sampling = active_sampling(*request);
        const bool stochastic = effective_sampling.temperature != 0.0f;
        const auto hybrid_proposal = [&](uint32_t limit, uint32_t dflash_k) {
            return request->ngram.propose_hybrid(std::min(limit, draft_room), dflash_k,
                request->dflash->adaptive.expected_rate(stochastic),
                static_cast<uint32_t>(active.size()), stochastic);
        };
        bool adaptive_ngram_rescue = false;
        if (hysteresis_auto_ar && !request->structured_dflash && request->prefix_capture == 0u) {
            request->pending_decode_token = request->dflash->pending_token;
            ++state.other_decoding_requests;
            continue;
        }
        if (dflash_.adaptive && !request->structured_dflash && request->dflash->adaptive_rows == 0u) {
            if (config_.ngram.enabled && draft_room > 0u && verify_row_budget == 0u) {
                const auto prop = hybrid_proposal(ngram_limit, 0u);
                if (prop.hit) {
                    request->pending_ngram_proposal = prop;
                    adaptive_ngram_rescue = true;
                }
            }
            if (!adaptive_ngram_rescue) {
                request->pending_decode_token = request->dflash->pending_token;
                ++state.other_decoding_requests;
                continue;
            }
        }
        if (dflash_.adaptive) request->pending_decode_token = -1;
        DFlash2SpecBatchSlot slot;
        slot.decoder = request->dflash->decoder.get();
        slot.decoder->sampling = effective_sampling;
        slot.decoder->presence_tokens = request->generated.data();
        slot.decoder->presence_token_count = static_cast<uint32_t>(request->generated.size());
        slot.anchor_token = request->dflash->pending_token;
        slot.num_drafts = (dflash_.adaptive && !request->structured_dflash && !adaptive_ngram_rescue)
            ? request->dflash->adaptive_rows - 1u
            : dflash_.num_drafts;
        if (!dflash_.adaptive && !request->structured_dflash) {
            auto bit = fixed_budget_drafts.find(request->id);
            if (bit != fixed_budget_drafts.end()) {
                slot.num_drafts = bit->second;
            } else if (active_count > 1u) {
                slot.num_drafts = std::min(slot.num_drafts, batch_budget_draft_cap);
            }
        }
        if (adaptive_ngram_rescue) slot.num_drafts = request->pending_ngram_proposal.count;
        slot.batch_anchor_only = chain_batch && !request->structured_dflash &&
            (dflash_.adaptive || verify_row_budget != 0u);
        slot.remaining_tokens = remaining;
        slot.page_tokens =
            request->prefix_capture != 0u ? config_.page_tokens : 0u;
        const uint32_t ar_check_count =
            dflash_.adaptive && state.adaptive_batch_size != 0u ? state.adaptive_batch_size : active_count;
        const bool dflash_auto_ar = hysteresis_auto_ar || (auto_ar_fallback &&
            spec_auto_ar_fallback_triggered(ar_check_count, verify_row_budget,
                                            SpecEngineKind::DFlash2));
        slot.skip_context_append = dflash_auto_ar && slot.num_drafts == 0u &&
            slot.page_tokens == 0u && !request->structured_dflash;
        if (!slot.skip_context_append && slot.decoder->context != nullptr &&
            slot.decoder->context->next_position != slot.decoder->sequence->position) {
            slot.num_drafts = 0u;
        }
        if (slot.page_tokens != 0u && dflash2_can_capture_boundary(*slot.decoder))
            slot.capture_boundary = [this, request] { prefix_capture_after_step(*request); };
        slot.thinking_allowance = allowance;
        if (allowance != kDFlash2NoThinkingAllowance) {
            slot.thinking_close_token = request->thinking.close_token;
            slot.thinking_forced_token = thinking_next_forced_token(*request);
            slot.thinking_force_unconditional = thinking_soft_close_active(*request);
        }
        if (request->muse_guard.has_active_ban_tokens() && slot.token_bitmask == nullptr) {
            slot.token_bitmask = prepare_muse_ban_mask(request->muse_guard);
            slot.num_drafts = 0u;
        }
        slot.phase_boundary = request->post_thinking.stop_after_token();
        bool use_ngram_for_slot = false;
        if (request->structured_dflash) {
            slot.disable_tree = true;
            if (request->grammar_delayed) {
                slot.stop_after_token = request->grammar_close_token;
                if (config_.ngram.enabled && draft_room > 0u) {
                    const OnlineNgramProposal prop = hybrid_proposal(slot.num_drafts, slot.num_drafts);
                    if (prop.hit) {
                        request->pending_ngram_proposal = prop;
                        slot.precomputed_drafts = request->pending_ngram_proposal.tokens.data();
                        request->ngram.note_drafter_skipped();
                        use_ngram_for_slot = true;
                    }
                }
            } else if (request->draft_mask_state == DraftMaskState::PendingMask) {
                continue;
            } else if (request->draft_mask_state == DraftMaskState::Idle) {
                if (config_.ngram.enabled && draft_room > 0u) {
                    const OnlineNgramProposal prop = hybrid_proposal(slot.num_drafts, slot.num_drafts);
                    if (prop.hit) {
                        request->ngram.note_drafter_skipped();
                        request->ngram_round_active = true;
                        request->pending_drafts.assign(prop.tokens.begin(),
                                                       prop.tokens.begin() + prop.count);
                        ++request->draft_round_id;
                        request->draft_mask_state = DraftMaskState::PendingMask;
                        request->waiting_for_token_bitmask = true;
                        executed = true;
                        continue;
                    }
                }
                request->ngram_round_active = false;
                auto proposed = dflash2_spec_propose_slot(*dflash_.batch, slot);
                if (!proposed.ok()) return proposed.status();
                request->pending_drafts = proposed.release();
                ++request->draft_round_id;
                request->draft_mask_state = DraftMaskState::PendingMask;
                request->waiting_for_token_bitmask = true;
                executed = true;
                continue;
            } else {
                slot.num_drafts = static_cast<uint32_t>(request->pending_drafts.size());
                slot.precomputed_drafts = request->pending_drafts.data();
                slot.token_bitmask = request->draft_bitmask;
                slot.token_bitmask_row_stride_words = request->draft_mask_stride;
                slot.max_accept_drafts = request->draft_valid_prefix;
                use_ngram_for_slot = request->ngram_round_active;
            }
        } else if (config_.ngram.enabled && chain_batch && active_count == 1u &&
                   !adaptive_ngram_rescue && slot.num_drafts != 0u && draft_room != 0u) {
            auto& tokens = request->pending_ngram_proposal.tokens;
            const uint32_t row_limit = verify_rows_per_slot ? verify_rows_per_slot - 1u : 0u;
            const uint32_t budget_limit = verify_row_budget != 0u
                ? (verify_row_budget > 1u ? verify_row_budget - 1u : 0u)
                : verify_cap;
            const uint32_t model_limit = std::min(
                budget_limit, verify_row_budget >= 16u ? 15u : verify_cap);
            uint32_t limit = std::min({row_limit, model_limit, draft_room,
                                       slot.thinking_allowance,
                                       static_cast<uint32_t>(tokens.size())});
            if (slot.page_tokens && !slot.capture_boundary)
                limit = std::min(limit, slot.page_tokens - request->sequence.position % slot.page_tokens - 1u);
            const uint32_t neural_k = std::min(slot.num_drafts, limit);
            if (neural_k != 0u) {
                const auto hits = request->ngram.stats().hits;
                const auto prep = request->ngram.prepare_hybrid_copy(limit, neural_k, stochastic);
                if (prep.skip_drafter) {
                    request->pending_ngram_proposal = prep.direct;
                    slot.num_drafts = prep.direct.count;
                    slot.precomputed_drafts = tokens.data();
                    request->ngram.note_drafter_skipped();
                    use_ngram_for_slot = true;
                } else {
                    const auto start = std::chrono::steady_clock::now();
                    auto neural = dflash2_spec_propose_slot(*dflash_.batch, slot);
                    if (!neural.ok()) return neural.status();
                    const uint32_t depth =
                        std::min(static_cast<uint32_t>(neural.value().size()), limit);
                    std::copy_n(neural.value().begin(), depth, tokens.begin());
                    slot.num_drafts = request->ngram.extend_draft_from(
                        prep, std::span(tokens).first(limit), depth, stochastic);
                    slot.precomputed_drafts = tokens.data();
                    use_ngram_for_slot = request->ngram.stats().hits != hits;
                    state.hybrid_proposal_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count();
                }
            }
        } else if (config_.ngram.enabled && draft_room > 0u) {
            const uint32_t eff_ngram_limit = verify_row_budget != 0u
                ? std::min(ngram_limit, slot.num_drafts)
                : ngram_limit;
            if (!adaptive_ngram_rescue && eff_ngram_limit > 0u) {
                request->pending_ngram_proposal = hybrid_proposal(eff_ngram_limit, slot.num_drafts);
            } else if (!adaptive_ngram_rescue) {
                request->pending_ngram_proposal.hit = false;
            }
            if (request->pending_ngram_proposal.hit) {
                slot.precomputed_drafts = request->pending_ngram_proposal.tokens.data();
                slot.num_drafts = request->pending_ngram_proposal.count;
                request->ngram.note_drafter_skipped();
                use_ngram_for_slot = true;
            }
        }
        // マスク確定済みの候補列も含め、実際にまとめて検証する行数を制限する。
        if (chain_batch && verify_row_budget != 0u) {
            if (remaining_verify_rows == 0u) slot.batch_anchor_only = false;
            slot.num_drafts = std::min(slot.num_drafts,
                remaining_verify_rows > 0u ? remaining_verify_rows - 1u : 0u);
        }
        if (config_.admission_policy == KVAdmissionPolicy::BankerSafe) {
            const uint32_t tree_rows = slot.disable_tree ? 0u : dflash_.batch->tree_budget;
            const uint32_t ceiling = std::max(slot.num_drafts + 1u, tree_rows);
            const uint32_t rows = std::min({ceiling, remaining, request->max_kv_tokens - request->sequence.position});
            const uint32_t blocks = static_cast<uint32_t>(request->sequence.block_table.size());
            const uint32_t need = additional_kv_pages(request->sequence.position, blocks, rows, config_.page_tokens);
            const uint32_t pages = max_safe_grant_pages(grants, index, need);
            const auto end = (static_cast<uint64_t>(blocks) + pages) * config_.page_tokens;
            if (end <= request->sequence.position) continue;
            slot.max_verify_rows = static_cast<uint32_t>(std::min<uint64_t>(rows, end - request->sequence.position));
            if (!slot.max_verify_rows) continue;
            slot.num_drafts = std::min(slot.num_drafts, slot.max_verify_rows - 1u);
            if (!slot.num_drafts) slot.disable_tree = true;
            state.granted_pages[request->id] = pages;
            grants.processes[index].allocated_pages += pages;
            grants.available_pages -= pages;
        }
        if (chain_batch && verify_row_budget != 0u &&
            (slot.num_drafts != 0u || slot.batch_anchor_only)) {
            remaining_verify_rows -= slot.num_drafts + 1u;
        }
        state.slots.push_back(slot);
        state.slot_requests.push_back(request);
        state.slot_used_ngram.push_back(use_ngram_for_slot);
    }

    Status first_error = Status::make_ok();
    if (!pending_finish.empty()) {
        executed = true;
    }
    for (RuntimeRequest* request : pending_finish) {
        const Status st =
            finish_request(*request, request->finish_reason, stream_);
        if (!st.ok() && first_error.ok()) first_error = st;
    }
    if (!first_error.ok()) {
        return first_error;
    }
    if (dflash_.stats != nullptr && !state.slots.empty()) {
        state.timing_before.reserve(state.slot_requests.size());
        for (RuntimeRequest* request : state.slot_requests) {
            state.timing_before.push_back(request->dflash->timing);
        }
    }
    return Status::make_ok();
}

Status ContinuousBatcher::commit_dflash2_round_output(
    const DFlash2RoundState& state,
    const DFlash2SpecBatchOutput& results,
    bool& executed,
    uint32_t& tokens,
    uint32_t& requests) {
    constexpr bool phase_trace = false;
    constexpr bool host_trace = false;
    executed = true;
    requests += static_cast<uint32_t>(state.slots.size());
    tokens += results.total_rows;
    if (dflash_.stats != nullptr) {
        DFlash2BatcherStats& stats = *dflash_.stats;
        ++stats.rounds;
        stats.round_ms += results.round_ms + state.hybrid_proposal_ms;
        stats.draft_ms += state.hybrid_proposal_ms;
        stats.draft_gpu_ms += results.draft_gpu_ms;
        stats.verify_gpu_ms += results.verify_gpu_ms;
        for (std::size_t i = 0; i < state.slot_requests.size(); ++i) {
            const DFlash2SpecTiming& now = state.slot_requests[i]->dflash->timing;
            const DFlash2SpecTiming& before = state.timing_before[i];
            stats.draft_ms += now.draft_ms - before.draft_ms;
            stats.draft_d2h_ms += now.draft_d2h_ms - before.draft_d2h_ms;
            stats.proposal_wait_ms += now.proposal_wait_ms - before.proposal_wait_ms;
            stats.proposal_copy_ms += now.proposal_copy_ms - before.proposal_copy_ms;
            stats.gdn_snapshot_ms += now.gdn_snapshot_ms - before.gdn_snapshot_ms;
            stats.verify_ms += now.verify_ms - before.verify_ms;
            stats.decision_wait_ms += now.decision_wait_ms - before.decision_wait_ms;
            stats.decision_copy_ms += now.decision_copy_ms - before.decision_copy_ms;
            stats.gdn_restore_ms += now.gdn_restore_ms - before.gdn_restore_ms;
            stats.rerun_ms += now.rerun_ms - before.rerun_ms;
            stats.commit_ms += now.dflash_commit_ms - before.dflash_commit_ms;
            stats.verify_rows += now.verify_rows_total - before.verify_rows_total;
        }
    }
    Status first_error = Status::make_ok();
    for (std::size_t i = 0; i < state.slot_requests.size(); ++i) {
        RuntimeRequest& request = *state.slot_requests[i];
        if (request.structured_dflash && request.draft_mask_state == DraftMaskState::Ready) {
            request.draft_mask_state = DraftMaskState::Idle;
            request.pending_drafts.clear();
            request.draft_bitmask = nullptr;
        }
        const DFlash2SpecIterationOutput& step = results.slots[i];
        request.dflash_stats.proposed_drafts += step.num_drafts;
        request.dflash_stats.accepted_drafts += step.num_accepted;
        if (phase_trace) {
            std::fprintf(stderr, "DFPHASE_REQUEST id=%lld slot=%u accepted=%u emitted=%u drafts=%u\n",
                         static_cast<long long>(request.external_request_id),
                         request.sequence.slot, step.num_accepted, step.emitted_count, step.num_drafts);
        }
        request.dflash->budget_state.observe_round(step.num_accepted, step.num_drafts);
        if (dflash_.adaptive && !request.structured_dflash) {
            request.dflash->adaptive.observe(step.num_accepted, step.num_drafts,
                                             state.slot_used_ngram[i], state.adaptive_batch_size,
                                             state.auto_ar_fallback ? state.verify_budget : 0u);
        } else if (!request.structured_dflash && !state.slot_used_ngram[i] && step.num_drafts > 0u) {
            request.dflash->adaptive.observe_fixed(step.num_accepted, step.num_drafts);
        }
        if (state.slot_used_ngram[i]) {
            request.ngram.record_outcome(step.num_accepted);
            request.ngram_round_active = false;
        }
        const bool was_thinking_closed = request.thinking_closed;
        const bool was_post_thinking = request.post_thinking.active;
        publish_emitted_tokens(request, step.emitted.data(), step.emitted_count);
        if (dflash_.adaptive && !request.structured_dflash) {
            if ((!was_thinking_closed && request.thinking_closed) ||
                (!was_post_thinking && request.post_thinking.active)) {
                request.dflash->adaptive.on_phase_boundary();
            }
        }
        if (config_.ngram.enabled) {
            for (uint32_t j = 0; j < step.emitted_count; ++j) {
                request.ngram.ingest_timed(step.emitted[j]);
            }
        }
        request.dflash->pending_token = step.pending_token;
        if (dflash_.stats != nullptr) {
            DFlash2BatcherStats& stats = *dflash_.stats;
            stats.proposed_drafts += step.num_drafts;
            stats.accepted_drafts += step.num_accepted;
            stats.generated_tokens += step.emitted_count;
            if (step.num_drafts != 0u) {
                if (step.num_accepted == step.num_drafts) ++stats.full_accepts;
                else ++stats.partial_accepts;
            }
            const uint32_t bucket = std::min<uint32_t>(
                request.sequence.position / kDFlash2PositionBucketTokens,
                kDFlash2PositionBuckets - 1u);
            DFlash2PositionStats& position = stats.position[bucket];
            ++position.rounds;
            position.accepted_drafts += step.num_accepted;
            position.generated_tokens += step.emitted_count;
            if (state.slot_requests.size() == 1u) {
                position.round_ms += results.round_ms + state.hybrid_proposal_ms;
            }
        }
        prefix_capture_after_step(request);
        if (step.finished) {
            request.finish_reason = FinishReason::Eos;
        } else if (request.generated_tokens >= request.max_new_tokens) {
            request.finish_reason = FinishReason::MaxNewTokens;
        }
        if (request.finish_reason != FinishReason::None) {
            const Status st =
                finish_request(request, request.finish_reason, stream_);
            if (!st.ok() && first_error.ok()) first_error = st;
        } else if (request.muse_guard.rollback_enabled()) {
            const Status rb_st = maybe_handle_muse_rollback(request);
            if (!rb_st.ok() && first_error.ok()) first_error = rb_st;
        }
    }
    if (host_trace && !state.slots.empty()) {
        timespec host_end{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &host_end);
        const double cpu_ms = (host_end.tv_sec - state.host_start.tv_sec) * 1000.0 +
                              (host_end.tv_nsec - state.host_start.tv_nsec) / 1000000.0;
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - state.host_wall_start).count();
        std::fprintf(stderr, "DFHOST sessions=%zu rows=%u wall=%.3f cpu=%.3f\n",
                     state.slots.size(), results.total_rows, wall_ms, cpu_ms);
    }
    return first_error;
}

Status ContinuousBatcher::execute_dflash2_standalone(
    const DFlash2RoundState& state,
    bool& executed,
    uint32_t& tokens,
    uint32_t& requests) {
    if (state.slots.empty()) {
        return Status::make_ok();
    }
    constexpr bool cost_trace = false;
    timespec cpu_start{}, cpu_end{};
    if (cost_trace) clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_start);
    const auto cost_start = cost_trace ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
    auto batch_result = dflash2_spec_step_batch(
        *dflash_.batch, state.slots, state.other_decoding_requests);
    if (cost_trace) clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_end);
    const double cost_wall = cost_trace ? std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - cost_start).count() : 0.0;
    if (!batch_result.ok()) {
        Status first_error = Status::make_ok();
        for (RuntimeRequest* request : state.slot_requests) {
            const Status st = finish_request(*request, FinishReason::Error, stream_);
            if (!st.ok() && first_error.ok()) first_error = st;
        }
        if (!first_error.ok()) {
            return first_error;
        }
        return batch_result.status();
    }
    auto results = batch_result.release();
    if (cost_trace) {
        const double cpu_ms = (cpu_end.tv_sec - cpu_start.tv_sec) * 1000.0 +
                              (cpu_end.tv_nsec - cpu_start.tv_nsec) / 1000000.0;
        std::fprintf(stderr, "DFCOST sessions=%zu rows=%u wall=%.3f draft_gpu=%.3f verify_gpu=%.3f cpu=%.3f\n",
                     state.slots.size(), results.total_rows, cost_wall,
                     results.draft_gpu_ms, results.verify_gpu_ms, cpu_ms);
    }
    return commit_dflash2_round_output(state, results, executed, tokens, requests);
}

Status ContinuousBatcher::ensure_ngram_verify_initialized() {
    if (ngram_verify_.initialized) return Status::make_ok();
    const uint32_t drafts = config_.ngram.num_drafts == 0u ? 15u : config_.ngram.num_drafts;
    const uint32_t needed_rows = standalone_ngram_max_rows(executor_.config.max_scheduled_requests, drafts);
    std::vector<NgramVerifyRankBinding> bindings = ngram_verify_.bindings;
    if (bindings.empty()) {
        bindings.push_back(NgramVerifyRankBinding{
            &gdn_pool_, ngram_verify_.arena, stream_, 0});
    }
    ngram_verify_.ranks.reserve(bindings.size());
    for (const NgramVerifyRankBinding& binding : bindings) {
        NgramVerifyRankState rank;
        rank.pool = binding.pool;
        rank.arena = binding.arena != nullptr ? binding.arena : ngram_verify_.arena;
        rank.stream = binding.stream != nullptr ? binding.stream : stream_;
        rank.device = binding.device;
        rank.descriptors = binding.descriptors != nullptr ? binding.descriptors :
            executor_.batch_context_storage.requests.data<DeviceRequestDescriptor>();
        if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u &&
            rank.pool->device_view().recurrent_base != nullptr) {
            if (rank.arena == nullptr) {
                shutdown_ngram_verify();
                return Status::invalid_state(
                    "standalone ngram verify requires a bound GPU arena for GDN history",
                    __FILE__, __LINE__);
            }
            auto scope = shelf::gpu::ScopedDevice::create(rank.device);
            if (!scope.ok()) {
                shutdown_ngram_verify();
                return scope.status();
            }
            const auto view = rank.pool->device_view();
            rank.key_heads = (view.conv_dim - view.num_v_heads * view.head_v) / (2u * view.head_k);
            auto log = create_gdn_compact_log(*rank.arena, view, needed_rows);
            if (!log.ok()) {
                shutdown_ngram_verify();
                return log.status();
            }
            rank.compact = log.release();
            auto meta = rank.arena->allocate_aligned(sizeof(NgramTreeMetadata), 256u);
            if (!meta.ok()) {
                shutdown_ngram_verify();
                return meta.status();
            }
            rank.tree = static_cast<NgramTreeMetadata*>(meta.release().data());
            auto hist = create_gdn_spec_history(*rank.arena, *rank.pool, needed_rows, false);
            if (!hist.ok()) {
                shutdown_ngram_verify();
                return hist.status();
            }
            rank.history = hist.release();
        }
        ngram_verify_.ranks.push_back(std::move(rank));
    }
    ngram_verify_.initialized = true;
    return Status::make_ok();
}

void ContinuousBatcher::shutdown_ngram_verify() noexcept {
    for (NgramVerifyRankState& rank : ngram_verify_.ranks) {
        if (rank.history.initialized) {
            (void)shutdown_gdn_spec_history(rank.history);
        }
    }
    ngram_verify_.ranks.clear();
    ngram_verify_.initialized = false;
}

Status ContinuousBatcher::plan_ngram_round(SchedulePlan& plan,
                                         const std::vector<RuntimeRequest*>& active,
                                         KVBankerState& kv) {
    const uint32_t count = plan.batch.num_requests;
    ngram_tree_ = {};
    const bool ngram_on = config_.ngram.enabled;
    const bool dstreamer_on =
        static_cast<bool>(executor_.in_model_draft_active) &&
        executor_.in_model_draft_active() &&
        static_cast<bool>(executor_.in_model_draft_proposer);
    const uint32_t ngram_k = config_.ngram.num_drafts != 0u ? config_.ngram.num_drafts : 15u;
    const uint32_t ds_k =
        (dstreamer_on && executor_.in_model_draft_count)
            ? std::clamp<uint32_t>(executor_.in_model_draft_count(), 1u, OnlineNgramProposal::kMaxDraftTokens)
            : 7u;
    const uint32_t configured_k =
        ngram_on ? (dstreamer_on ? std::max(ngram_k, ds_k) : ngram_k) : ds_k;
    const uint32_t max_batch = dstreamer_on ? 16u : (kNgramDecodeOnlyBatchSize - 1u);
    if (count == 0u || count > max_batch || plan.batch.num_decode_requests != count ||
        active.size() != count ||
        executor_.config.external_hidden_input || executor_.uses_qsa_state ||
        executor_.uses_ple_conv_state || configured_k > OnlineNgramProposal::kMaxDraftTokens) {
        return Status::make_ok();
    }
    const uint32_t out_cap = executor_.config.max_scheduled_output_rows != 0u
        ? executor_.config.max_scheduled_output_rows
        : executor_.config.max_scheduled_requests;
    uint32_t budget = std::min({
        dstreamer_on ? (count * (configured_k + 1u)) : standalone_ngram_max_rows(count, configured_k),
        config_.max_num_batched_tokens,
        out_cap});
    if (gdn_pool_.num_gdn_states() > 0u) {
        const uint32_t history_capacity = standalone_ngram_max_rows(
            executor_.config.max_scheduled_requests, configured_k);
        budget = std::min(budget, history_capacity);
    }
    if (budget <= count) return Status::make_ok();

    const auto least_generated = std::min_element(active.begin(), active.end(),
        [](const RuntimeRequest* a, const RuntimeRequest* b) {
            return a->generated_tokens < b->generated_tokens;
        });
    const uint32_t minimum = (*least_generated)->generated_tokens;
    uint32_t extra = budget - count;
    std::vector<int32_t> ds_drafts;
    for (uint32_t i = 0; i < count; ++i) {
        RuntimeRequest& req = *active[i];
        const uint32_t position = req.sequence.position;
        const uint32_t room = std::min({req.sequence.max_seq_len - position,
            req.max_new_tokens - req.generated_tokens, thinking_allowance(req)});
        uint32_t k = room > 1u ? std::min({configured_k, extra, room - 1u}) : 0u;
        req.pending_ngram_proposal.hit = false;
        req.pending_dstreamer_draft = false;
        req.pending_dstreamer_draft_ms = 0.0;
        if (k == 0u || req.token_bitmask != nullptr || req.dflash != nullptr ||
            req.muse_guard.has_forced_tokens() || req.muse_guard.has_active_ban_tokens() ||
            (count >= 3u && req.generated_tokens - minimum > configured_k)) continue;
        const auto blocks = kv.processes[i].allocated_pages;
        const auto requested = additional_kv_pages(position, blocks, k + 1u, config_.page_tokens);
        if (requested != 0u && !can_grant_pages(kv, i, requested)) continue;
        const SamplingConfig effective_sampling = active_sampling(req);
        OnlineNgramProposal prop{};
        if (ngram_on) {
            const uint32_t nk = std::min(k, ngram_k);
            prop = req.ngram.propose_standalone(nk, effective_sampling.temperature != 0.0f);
        }
        if (prop.hit) {
            if (count == 1u && !req.sequence.in_rotg4_sink() && k >= 9u && prop.match_len < 12u &&
                effective_sampling.temperature == 0.0f &&
                tp_batch_hook_ == nullptr && gdn_pool_.device_view().recurrent_base != nullptr &&
                executor_.config.allow_chunked_recurrent_tree_verify) {
                ngram_tree_ = req.ngram.build_tree(req.pending_decode_token, position, 10u, prop);
                if (!ngram_tree_.tokens.empty())
                    prop.count = static_cast<uint32_t>(ngram_tree_.tokens.size() - 1u);
            }
        } else if (dstreamer_on && req.generated_tokens >= 1u && position >= 1u &&
                   req.pending_decode_token >= 0) {
            const uint32_t remaining_reqs = count - i;
            const uint32_t fair_k = (count > 1u) ? std::max<uint32_t>(1u, extra / remaining_reqs) : k;
            const uint32_t req_ds_k = std::min({k, ds_k, fair_k});
            if (req_ds_k > 0u) {
                ds_drafts.clear();
                double ds_ms = 0.0;
                const Status dst = executor_.in_model_draft_proposer(
                    executor_, req.sequence.slot, position, req.pending_decode_token,
                    req_ds_k, stream_, ds_drafts, ds_ms);
                if (!dst.ok()) return dst;
                if (!ds_drafts.empty()) {
                    const uint32_t take = std::min<uint32_t>(
                        static_cast<uint32_t>(ds_drafts.size()),
                        std::min<uint32_t>(req_ds_k, OnlineNgramProposal::kMaxDraftTokens));
                    prop.hit = true;
                    prop.count = take;
                    prop.match_len = 0u;
                    std::copy_n(ds_drafts.begin(), take, prop.tokens.begin());
                    req.pending_dstreamer_draft = true;
                    req.pending_dstreamer_draft_ms = ds_ms;
                }
            }
        }
        if (!prop.hit) continue;
        extra -= prop.count;
        const auto pages = additional_kv_pages(position,
            kv.processes[i].allocated_pages, prop.count + 1u, config_.page_tokens);
        kv.processes[i].allocated_pages += pages;
        kv.available_pages -= pages;
        req.pending_ngram_proposal = prop;
    }
    if (extra == budget - count) return Status::make_ok();

    SchedulePlan mixed;
    for (auto* req : active) {
        if (req->pending_ngram_proposal.hit) continue;
        auto st = mixed.append_decode(&req->sequence,
            req->pending_decode_token, req->sequence.position, true, true,
            active_sampling(*req), req->generated_tokens);
        if (!st.ok()) return st;
        mixed.scheduled_requests.back().token_bitmask = req->token_bitmask;
        mixed.scheduled_requests.back().presence_tokens = req->generated.data();
        mixed.scheduled_requests.back().presence_token_count =
            static_cast<uint32_t>(req->generated.size());
    }
    for (auto* req : active) {
        const auto& prop = req->pending_ngram_proposal;
        if (!prop.hit) continue;
        std::array<int32_t, OnlineNgramProposal::kMaxDraftTokens + 1u> tokens;
        tokens[0] = req->pending_decode_token;
        std::copy_n(prop.tokens.begin(), prop.count, tokens.begin() + 1);
        const auto rows = prop.count + 1u;
        const std::span<const int32_t> verify_tokens = ngram_tree_.tokens.empty()
            ? std::span<const int32_t>(tokens.data(), rows) : std::span<const int32_t>(ngram_tree_.tokens);
        auto st = mixed.append_verify(&req->sequence, verify_tokens,
                                      req->sequence.position, rows, active_sampling(*req),
                                      req->generated_tokens);
        if (!st.ok()) return st;
        mixed.scheduled_requests.back().presence_tokens = req->generated.data();
        mixed.scheduled_requests.back().presence_token_count =
            static_cast<uint32_t>(req->generated.size());
    }
    plan = std::move(mixed);
    plan.finalize();
    return Status::make_ok();
}

Status ContinuousBatcher::commit_ngram_verify(RuntimeRequest& req, const ScheduledRequest& scheduled,
                                             uint32_t request_index, const int32_t* drafts, const int32_t* sampled) {
    const uint32_t k = scheduled.num_tokens - 1u;
    if (std::any_of(sampled, sampled + scheduled.num_tokens, [](int32_t id) { return id < 0; })) {
        return Status::invalid_state("ngram verify returned an invalid token", __FILE__, __LINE__);
    }
    SpecVerifyResult verify;
    DFlash2TreeWalk walk;
    Status st = Status::make_ok();
    if (ngram_tree_.tokens.empty()) {
        st = spec_greedy_accept(drafts, k, sampled, true, verify);
        if (!st.ok()) return st;
    } else {
        if (!walk_dflash2_tree(ngram_tree_.tokens, ngram_tree_.parent, std::span(sampled, k + 1u), walk))
            return Status::invalid_state("invalid ngram tree", __FILE__, __LINE__);
        st = spec_tree_decision(ngram_tree_.tokens, walk, k, verify);
        if (!st.ok()) return st;
    }
    spec_truncate_after_token(verify, req.post_thinking.stop_after_token());
    if (!req.thinking_closed) spec_truncate_after_token(verify, req.thinking.close_token);
    spec_bound_result(verify, req.max_new_tokens - req.generated_tokens, config_.eos_token_ids);
    const uint32_t accepted = verify.num_accepted_drafts;
    for (const auto& rank : ngram_verify_.ranks) {
        if (!rank.history.initialized) continue;
        auto scope = shelf::gpu::ScopedDevice::create(rank.device);
        if (!scope.ok()) return scope.status();
        const int32_t* replay = nullptr;
        if (!walk.rows.empty()) {
            const auto err = hipMemcpy(rank.tree->replay.data(), walk.rows.data(),
                (accepted + 1u) * sizeof(int32_t), hipMemcpyHostToDevice);
            if (err != hipSuccess) return Status::hip_error("ngram tree replay",
                hipGetErrorString(err), __FILE__, __LINE__);
            replay = rank.tree->replay.data();
        }
        const bool exact_replay = replay != nullptr || !kernel::gdn_recurrence_lossy_enabled() ||
            (k + 1u <= 32u);
        st = commit_gdn_compact_log(*rank.pool, req.sequence.slot, rank.compact,
            rank.descriptors + request_index, accepted + 1u, rank.key_heads, rank.stream, replay, k + 1u, exact_replay);
        if (!st.ok()) return st;
        if (accepted < k) {
            st = restore_gdn_spec_conv(*rank.pool, req.sequence.slot, rank.history,
                                          scheduled.token_begin + (replay ? walk.rows[accepted] : accepted), rank.stream);
            if (!st.ok()) return st;
        }
    }
    if (!walk.rows.empty()) {
        st = gather_spec_kv_path(req.sequence, scheduled.prefix_tokens,
                                 std::span(walk.rows.data(), accepted + 1u), stream_);
        if (!st.ok()) return st;
    }
    if (accepted < k) {
        req.sequence.position = scheduled.prefix_tokens + verify.num_committed_target_tokens;
        st = spec_trim_kv_to_position(req.sequence, config_.page_tokens, stream_);
        if (!st.ok()) return st;
    }
    if (req.pending_dstreamer_draft) {
        if (executor_.in_model_draft_record_stats) {
            executor_.in_model_draft_record_stats(k, accepted, req.pending_dstreamer_draft_ms, 0.0);
        }
        req.pending_dstreamer_draft = false;
        req.pending_dstreamer_draft_ms = 0.0;
    } else if (config_.ngram.enabled) {
        req.ngram.record_outcome(accepted);
    }
    for (int32_t token : verify.emitted_tokens) {
        const auto action = commit_sampled_token(req, token, config_.eos_token_ids);
        if (config_.ngram.enabled) {
            req.ngram.ingest_timed(req.generated.back());
        }
        if (action == CommitAction::Finished) {
            return finish_request(req, req.finish_reason, stream_);
        }
    }
    return Status::make_ok();
}

}
}
