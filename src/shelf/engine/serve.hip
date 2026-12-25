#include <shelf/engine/serve.h>
#include <shelf/engine/mm_payload.h>

#include "compute_session_impl.h"

#include <shelf/models/loaded_model.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/runtime/dflash2/dflash2_session_pool.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/runtime/dflash2/context_state.h>
#include <shelf/runtime/dflash2/executor.h>
#include <shelf/runtime/dflash2/tp_proposal.h>
#include <shelf/runtime/dflash2/weights.h>
#include <shelf/runtime/decode_backend.h>
#include <shelf/runtime/executor.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/token_prefetcher.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/runtime_request.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shelf::engine {
namespace {

constexpr std::size_t kRecentTerminalLimit = 256;

uint32_t serve_mcu_mtp_mode() noexcept {
    return shelf::runtime::gpu_mcu::mcu_mtp_resolved_mode();
}

constexpr uint32_t serve_mcu_mtp_burst_rounds() noexcept { return 8u; }

struct ScopedMcuStopTokensGuard {
    shelf::scheduling::StopTokens* stops = nullptr;
    shelf::scheduling::StopTokens saved{};
    bool ok = true;
    ScopedMcuStopTokensGuard(shelf::scheduling::StopTokens& target_stops,
                             bool ignore,
                             int32_t extra0 = -1,
                             int32_t extra1 = -1) {
        if (!ignore && target_stops.size() > 8u) {
            ok = false;
            return;
        }
        if (!ignore && extra0 < 0 && extra1 < 0) return;
        if (!ignore) saved = target_stops;
        for (int32_t token : {extra0, extra1}) {
            if (token < 0 || shelf::scheduling::is_stop_token(saved, token)) continue;
            if (saved.size() >= 8u) {
                ok = false;
                return;
            }
            saved.push_back(token);
        }
        stops = &target_stops;
        saved.swap(target_stops);
    }
    ScopedMcuStopTokensGuard(const ScopedMcuStopTokensGuard&) = delete;
    ScopedMcuStopTokensGuard& operator=(const ScopedMcuStopTokensGuard&) = delete;
    ~ScopedMcuStopTokensGuard() {
        if (stops != nullptr) saved.swap(*stops);
    }
};

struct ScopedMcuMtpBurstGuard {
    runtime::Executor& executor;
    uint32_t prev = 0u;
    bool active = false;
    ScopedMcuMtpBurstGuard(runtime::Executor& ex, uint32_t max_rounds) : executor(ex) {
        if (executor.mcu_mtp_runtime != nullptr &&
            executor.config.set_mcu_mtp_max_loop_rounds != nullptr) {
            prev = executor.config.set_mcu_mtp_max_loop_rounds(
                executor.mcu_mtp_runtime, max_rounds);
            active = true;
        }
    }
    ~ScopedMcuMtpBurstGuard() {
        if (active && executor.mcu_mtp_runtime != nullptr &&
            executor.config.set_mcu_mtp_max_loop_rounds != nullptr) {
            (void)executor.config.set_mcu_mtp_max_loop_rounds(
                executor.mcu_mtp_runtime, prev);
        }
    }
};

struct ScopedMcuMtpServeSamplingGuard {
    runtime::Executor& executor;
    runtime::mtp::MtpDrafter& drafter;
    ::shelf::execution::McuMtpSamplingOverride prev{};
    float saved_temperature = 0.0f;
    bool active = false;
    bool masked_temp = false;

    ScopedMcuMtpServeSamplingGuard(runtime::Executor& ex,
                                   runtime::mtp::MtpDrafter& d,
                                   bool mask_temperature,
                                   bool allow_env_dry) noexcept
        : executor(ex), drafter(d), saved_temperature(d.sampling.temperature) {
        if (executor.mcu_mtp_runtime != nullptr &&
            executor.config.set_mcu_mtp_sampling_override != nullptr) {
            ::shelf::execution::McuMtpSamplingOverride ov{};
            ov.active = true;
            ov.allow_env_dry = allow_env_dry;
            ov.temperature = d.sampling.temperature;
            ov.top_p = d.sampling.top_p;
            ov.min_p = d.sampling.min_p;
            ov.top_k = d.sampling.top_k;
            ov.seed = d.sampling.seed;
            ov.sample_index = d.sample_index;
            prev = executor.config.set_mcu_mtp_sampling_override(
                executor.mcu_mtp_runtime, ov);
            active = true;
            if (mask_temperature && d.sampling.temperature != 0.0f) {
                d.sampling.temperature = 0.0f;
                masked_temp = true;
            }
        }
    }

    ScopedMcuMtpServeSamplingGuard(const ScopedMcuMtpServeSamplingGuard&) = delete;
    ScopedMcuMtpServeSamplingGuard& operator=(const ScopedMcuMtpServeSamplingGuard&) = delete;

    ~ScopedMcuMtpServeSamplingGuard() {
        if (masked_temp) {
            drafter.sampling.temperature = saved_temperature;
        }
        if (active && executor.mcu_mtp_runtime != nullptr &&
            executor.config.set_mcu_mtp_sampling_override != nullptr) {
            (void)executor.config.set_mcu_mtp_sampling_override(
                executor.mcu_mtp_runtime, prev);
        }
    }
};

struct ScopedBatchRank0Borrow {
    runtime::mtp::MtpDrafter& drafter;
    runtime::mtp::MtpGdnRankState saved;

    void exchange() noexcept {
        using std::swap;
        swap(drafter.target_pool, saved.pool);
        swap(drafter.target_stream, saved.stream);
        swap(drafter.target_device, saved.device);
        swap(drafter.gdn_history, saved.history);
        swap(drafter.compact_delta, saved.compact_delta);
        swap(drafter.compact_k, saved.compact_k);
        swap(drafter.compact_a, saved.compact_a);
        swap(drafter.compact_delta_layer_stride, saved.compact_delta_layer_stride);
        swap(drafter.compact_k_layer_stride, saved.compact_k_layer_stride);
        swap(drafter.compact_a_layer_stride, saved.compact_a_layer_stride);
        swap(drafter.commit_request, saved.commit_request);
        swap(drafter.commit_request_host, saved.commit_request_host);
        swap(drafter.commit_request_pinned, saved.commit_request_pinned);
        swap(drafter.gdn_key_heads, saved.gdn_key_heads);
        swap(drafter.target_executor, saved.target);
        swap(drafter.spec_pools, saved.spec_pools);
        swap(drafter.spec_state, saved.spec_state);
    }

    ScopedBatchRank0Borrow(runtime::mtp::MtpDrafter& d,
                           const runtime::mtp::MtpGdnRankState& rank,
                           runtime::DeviceRequestDescriptor* fallback,
                           std::span<const int32_t> presence) noexcept
        : drafter(d), saved(rank) {
        if (saved.commit_request == nullptr) saved.commit_request = fallback;
        exchange();
        drafter.presence_tokens = presence.data();
        drafter.presence_token_count = static_cast<uint32_t>(presence.size());
    }

    ScopedBatchRank0Borrow(const ScopedBatchRank0Borrow&) = delete;
    ScopedBatchRank0Borrow& operator=(const ScopedBatchRank0Borrow&) = delete;

    ~ScopedBatchRank0Borrow() {
        drafter.presence_tokens = nullptr;
        drafter.presence_token_count = 0u;
        exchange();
    }
};

struct ServeGeneration {
    int64_t external_request_id = 0;
    uint64_t internal_request_id = 0;
    std::size_t emitted_tokens = 0;
    uint32_t max_new_tokens = 0;
    std::chrono::steady_clock::time_point submitted_at;
    std::chrono::steady_clock::time_point first_token_at;
    std::chrono::steady_clock::time_point last_log_at;
    std::size_t last_log_tokens = 0;
    bool has_first_token = false;
    std::shared_ptr<uint32_t> token_bitmask;
    std::shared_ptr<uint32_t> draft_bitmask;
    std::size_t draft_bitmask_capacity = 0;
    uint64_t emitted_draft_round = 0;
    bool waiting_for_mask = false;
    bool grammar_delayed = false;
    int32_t grammar_close_token = -1;
};

struct MtpPrefillLog {
    int64_t external_id = 0;
    uint32_t last_tokens = 0;
    double last_ms = 0.0;
};

void mtp_prefill_progress(void* context, uint32_t processed_tokens, double elapsed_ms) {
    auto* log = static_cast<MtpPrefillLog*>(context);
    const double interval_s = (elapsed_ms - log->last_ms) / 1000.0;
    if (interval_s < 3.0 || processed_tokens <= log->last_tokens) return;
    const uint32_t delta = processed_tokens - log->last_tokens;
    std::fprintf(stderr,
                 "[req %lld] prefill_tok_s=%.1f tokens=%u interval_s=%.2f\n",
                 static_cast<long long>(log->external_id),
                 static_cast<double>(delta) / interval_s, processed_tokens, interval_s);
    log->last_ms = elapsed_ms;
    log->last_tokens = processed_tokens;
}

struct MtpRequestTiming {
    std::chrono::steady_clock::time_point submitted_at;
    std::chrono::steady_clock::time_point first_token_at;
    std::chrono::steady_clock::time_point last_log_at;
    std::size_t last_log_tokens = 0;
    bool has_first_token = false;
};

void timing_submitted(MtpRequestTiming& timing) {
    timing.submitted_at = std::chrono::steady_clock::now();
}

void timing_first_token(MtpRequestTiming& timing) {
    timing.first_token_at = std::chrono::steady_clock::now();
    timing.last_log_at = timing.first_token_at;
    timing.last_log_tokens = 0;
    timing.has_first_token = true;
}

void log_decode_interval(int64_t external_id, MtpRequestTiming& timing,
                         std::size_t emitted_tokens) {
    if (!timing.has_first_token) return;
    const auto now = std::chrono::steady_clock::now();
    const double interval_s =
        std::chrono::duration<double>(now - timing.last_log_at).count();
    if (interval_s < 3.0 || emitted_tokens <= timing.last_log_tokens) return;
    const std::size_t delta = emitted_tokens - timing.last_log_tokens;
    std::fprintf(stderr,
                 "[req %lld] decode_tok_s=%.1f tokens=%zu interval_s=%.2f\n",
                 static_cast<long long>(external_id),
                 static_cast<double>(delta) / interval_s, emitted_tokens, interval_s);
    timing.last_log_at = now;
    timing.last_log_tokens = emitted_tokens;
}

void log_request_summary(int64_t external_id, const MtpRequestTiming& timing,
                         std::size_t prompt, std::size_t restored,
                         std::size_t generated, double prefill_ms) {
    const auto finished_at = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(
                                finished_at - timing.submitted_at)
                                .count();
    const double ttft_ms =
        timing.has_first_token
            ? std::chrono::duration<double, std::milli>(
                  timing.first_token_at - timing.submitted_at)
                  .count()
            : total_ms;
    const double decode_ms =
        timing.has_first_token
            ? std::chrono::duration<double, std::milli>(
                  finished_at - timing.first_token_at)
                  .count()
            : 0.0;
    const std::size_t prefill = prompt - std::min(restored, prompt);
    const std::size_t decode_tokens = generated > 0u ? generated - 1u : 0u;
    const double prefill_tok_s =
        prefill_ms > 0.0 ? static_cast<double>(prefill) * 1000.0 / prefill_ms : 0.0;
    const double decode_tok_s =
        decode_ms > 0.0 && decode_tokens > 0u
            ? static_cast<double>(decode_tokens) * 1000.0 / decode_ms
            : 0.0;
    std::fprintf(
        stderr,
        "[req %lld] prompt=%zu restored=%zu prefill=%zu gen=%zu "
        "prefill_ms=%.1f prefill_tok_s=%.1f ttft_ms=%.1f decode_ms=%.1f "
        "decode_tok_s=%.1f\n",
        static_cast<long long>(external_id), prompt, restored, prefill, generated,
        prefill_ms, prefill_tok_s, ttft_ms, decode_ms, decode_tok_s);
}

struct MtpRequest {
    int64_t external_id = 0;
    std::unique_ptr<shelf::state::PagedSequenceState> sequence;
    uint32_t drafter_slot = 0u;
    int32_t pending_token = -1;
    uint32_t max_new_tokens = 0u;
    uint32_t generated = 0u;
    uint32_t restored_tokens = 0u;
    uint8_t restore_tier = 0u;
    std::size_t prompt_tokens = 0u;
    std::vector<int32_t> generated_ids;
    std::vector<int32_t> input_tokens;
    runtime::CaptureId prefix_capture = 0u;
    uint32_t tail_position = 0u;
    uint32_t tail_kv_valid_from = 0u;
    bool tail_sink_valid = true;
    bool tail_needs_block_align = false;
    uint64_t tail_sample_index = 0u;
    MtpRequestTiming timing;
    double prefill_ms = 0.0;
    bool stochastic = false;
    bool ignore_eos = false;
    scheduling::SamplingConfig base_sampling{};
    runtime::ThinkingBudget thinking{};
    bool thinking_closed = false;
    uint32_t soft_close_index = 0u;
    scheduling::PostThinkingSamplingState post_thinking{};
    runtime::OnlineNgramMatcher ngram{};
    runtime::JaLangMixRequestState langmix{};
    uint64_t admit_order = 0u;
    runtime::SpecSessionBudgetState budget_state{};
};

struct ScopedDeviceBuffer {
    void* ptr = nullptr;
    int device_id = -1;
    ~ScopedDeviceBuffer() {
        if (ptr != nullptr) {
            std::optional<shelf::gpu::ScopedDevice> device;
            if (device_id >= 0) {
                auto scope = shelf::gpu::ScopedDevice::create(device_id);
                if (!scope.ok()) {
                    std::fprintf(stderr, "VISION_BUFFER_DEVICE_ERROR: %s\n", scope.status().message().c_str());
                    return;
                }
                device.emplace(scope.release());
            }
            if (const hipError_t err = hipFree(ptr); err != hipSuccess) {
                std::fprintf(stderr, "VISION_BUFFER_FREE_ERROR: %s\n", hipGetErrorString(err));
            }
        }
    }
    ScopedDeviceBuffer() = default;
    ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
};

struct MmPrefillPayload {
    MmPayloadHostData host;
    ScopedDeviceBuffer embeds_bf16_dev;
};

struct MtpPendingPrefill {
    int64_t external_id = 0;
    std::unique_ptr<shelf::state::PagedSequenceState> sequence;
    uint32_t drafter_slot = 0u;
    uint32_t max_new_tokens = 0u;
    uint32_t restored_tokens = 0u;
    uint8_t restore_tier = 0u;
    uint32_t processed_tokens = 0u;
    std::vector<int32_t> input_tokens;
    MtpRequestTiming timing;
    std::chrono::steady_clock::time_point prefill_started;
    double prefill_ms = 0.0;
    bool ignore_eos = false;
    scheduling::SamplingConfig base_sampling{};
    runtime::ThinkingBudget thinking{};
    scheduling::PostThinkingSamplingState post_thinking{};
    runtime::JaLangMixRequestState langmix{};
    runtime::OnlineNgramMatcher ngram{};
    MtpPrefillLog log{};
    bool ple_history_stale = false;
    uint32_t save_interval = 0u;
    uint32_t last_save_position = 0u;
    uint32_t page_tokens = 0u;
    uint32_t tail_position = 0u;
    uint32_t junction_position = 0u;
    uint32_t hint_position = 0u;
    std::unique_ptr<MmPrefillPayload> mm_payload;

    bool should_save(uint32_t position, const shelf::runtime::mtp::MtpDrafter& drafter) const noexcept {
        if (page_tokens == 0u || position == 0u || position % page_tokens != 0u ||
            position > input_tokens.size() || drafter.ring_pages == 0u) return false;
        return (save_interval != 0u && last_save_position == 0u) ||
               position == input_tokens.size() ||
               position == tail_position || position == junction_position ||
               position == hint_position ||
               (save_interval != 0u && position >= last_save_position &&
                position - last_save_position >= save_interval);
    }

    uint32_t warmup_horizon(uint32_t chunk_end, uint32_t prompt_len,
                            bool will_save, bool before_suffix) const noexcept {
        if (will_save) return before_suffix ? chunk_end : std::min(prompt_len, chunk_end + 1u);
        if (save_interval != 0u && last_save_position == 0u) {
            return std::min(prompt_len, chunk_end + 1u);
        }
        uint32_t horizon = prompt_len;
        if (tail_position > chunk_end) horizon = std::min(horizon, tail_position);
        if (junction_position > chunk_end) horizon = std::min(horizon, junction_position);
        if (hint_position > chunk_end) horizon = std::min(horizon, hint_position);
        if (save_interval != 0u && last_save_position + save_interval > chunk_end) {
            horizon = std::min(horizon, last_save_position + save_interval);
        }
        return horizon;
    }
};

struct MtpDeferredWarmup {
    int64_t external_id = 0;
    uint32_t drafter_slot = 0u;
    uint32_t target_row_begin = 0u;
    uint32_t prompt_begin = 0u;
    uint32_t prompt_end = 0u;
    uint32_t prompt_count = 0u;
};

struct MtpServeContext {
    bool enabled = false;
    uint32_t drafts = 4;
    bool c1_auto_candidate = false;
    uint32_t spec_verify_budget = 0u;
    uint32_t auto_verify_budget = 0u;
    runtime::SpecBudgetPolicy spec_budget_policy = runtime::SpecBudgetPolicy::Auto;
    uint64_t next_admit_order = 0u;
    shelf::runtime::mtp::MtpSpecBatchContext batch;
    std::vector<std::unique_ptr<MtpRequest>> active;
    std::vector<std::unique_ptr<MtpRequest>> quarantined;
    std::deque<std::unique_ptr<MtpPendingPrefill>> pending_prefill;
    std::vector<MtpDeferredWarmup> deferred_warmups;
    uint32_t prefill_chunks_since_decode = 0u;
    std::vector<uint32_t> free_slots;
    uint64_t rounds = 0u;
    uint64_t lane_rounds = 0u;
    uint64_t proposed_drafts = 0u;
    uint64_t accepted_drafts = 0u;
    uint64_t emitted_tokens = 0u;
    uint64_t verify_chunks = 0u;
    uint64_t draft_forwards = 0u;
    uint32_t max_active_requests = 0u;
    uint32_t max_draft_forwards_per_round = 0u;
    uint32_t max_verify_chunks_per_round = 0u;
    double round_ms = 0.0;
    uint64_t mcu_auto_rounds = 0u;
    uint64_t mcu_auto_tokens = 0u;
    uint64_t mcu_verify_rounds = 0u;
    uint64_t mcu_ngram_replace_hits = 0u;
    uint64_t mcu_ngram_extend_hits = 0u;
    uint64_t mcu_ngram_full_skip_hits = 0u;
    shelf::runtime::DeviceRequestDescriptor* c1_commit_request = nullptr;
    runtime::mtp::MtpSnapshotCache snapshots;
    runtime::OnlineNgramStats completed_ngram_stats{};
    std::unique_ptr<shelf::runtime::ITokenPrefetcher> token_prefetcher;
};

struct MtpBoundaryContext {
    ServeController* controller = nullptr;
    MtpRequest* request = nullptr;
};

}  // namespace

struct ServeController::Impl {
    Impl(ComputeSession& compute_session)
        : session(compute_session), state(*compute_session.impl_) {}

    ComputeSession& session;
    ComputeSession::Impl& state;
    ServeConfig config;

    bool dflash_executor_ready = false;
    bool dflash_batch_ready = false;
    bool dflash_sessions_ready = false;
    runtime::dflash2::DFlash2Weights dflash_weights{};
    std::unique_ptr<runtime::dflash2::DFlash2TpProposal> dflash_tp_proposal;
    runtime::dflash2::DFlash2Executor dflash_executor{};
    shelf::runtime::DFlash2SpecBatchContext dflash_batch{};
    shelf::runtime::DFlash2SessionPool dflash_sessions{};
    shelf::runtime::DFlash2SpecWorkspace dflash_step_workspace{};
    std::vector<runtime::DFlash2GdnRankBinding> dflash_kv_fork_rank_bindings;
    bool dflash_step_workspace_ready = false;
    shelf::runtime::DFlash2BatcherStats dflash_stats{};

    std::map<int64_t, ServeGeneration> inflight;
    std::deque<int64_t> recent_terminal_ids;
    uint32_t max_inflight = 1;
    bool exit_requested = false;
    MtpServeContext mtp;

    void push_event(std::vector<ServeEvent>& events, ServeEvent event) {
        events.push_back(std::move(event));
    }

    void push_token(std::vector<ServeEvent>& events, int64_t request_id,
                    int32_t token_id, bool need_mask = true) {
        ServeEvent event;
        event.kind = ServeEvent::Kind::Token;
        event.request_id = request_id;
        event.token_id = token_id;
        event.need_mask = need_mask;
        push_event(events, std::move(event));
    }

    void push_terminal(int64_t external_request_id) {
        recent_terminal_ids.push_back(external_request_id);
        while (recent_terminal_ids.size() > kRecentTerminalLimit) {
            recent_terminal_ids.pop_front();
        }
    }

    bool is_recent_terminal(int64_t external_request_id) const {
        return std::find(recent_terminal_ids.begin(), recent_terminal_ids.end(),
                         external_request_id) != recent_terminal_ids.end();
    }

    void store_snapshot(shelf::runtime::mtp::MtpDraftSnapshot&& snapshot) {
        mtp.snapshots.store(std::move(snapshot), 256u);
    }

    void emit_tokens(std::vector<ServeEvent>& events, ServeGeneration& generation) {
        const RequestView request = session.request(generation.internal_request_id);
        if (!request.found) return;
        if (request.hold_emitted && request.state != runtime::RequestState::Finished) return;
        while (generation.emitted_tokens < request.generated_size) {
            if (!generation.has_first_token) {
                generation.first_token_at = std::chrono::steady_clock::now();
                generation.last_log_at = generation.first_token_at;
                generation.has_first_token = true;
            }
            const int32_t token = request.generated[generation.emitted_tokens];
            const bool structured_spec = generation.token_bitmask && request.dflash_used &&
                                         request.structured_dflash;
            push_token(events, generation.external_request_id, token, !structured_spec);
            ++generation.emitted_tokens;
            if (generation.grammar_delayed && token == generation.grammar_close_token) {
                generation.grammar_delayed = false;
                if (structured_spec)
                    (void)session.activate_grammar(generation.internal_request_id);
            }
            if (!structured_spec && generation.token_bitmask && !generation.grammar_delayed &&
                request.state != runtime::RequestState::Finished) {
                generation.waiting_for_mask = true;
                (void)session.set_token_bitmask(generation.internal_request_id,
                                                generation.token_bitmask.get(), true);
            }
        }
        if (!generation.has_first_token) return;
        const auto now = std::chrono::steady_clock::now();
        const double interval_s =
            std::chrono::duration<double>(now - generation.last_log_at).count();
        if (interval_s < 3.0 || generation.emitted_tokens <= generation.last_log_tokens) {
            return;
        }
        const std::size_t delta = generation.emitted_tokens - generation.last_log_tokens;
        std::fprintf(stderr,
                     "[req %lld] decode_tok_s=%.1f tokens=%zu interval_s=%.2f\n",
                     static_cast<long long>(generation.external_request_id),
                     static_cast<double>(delta) / interval_s, generation.emitted_tokens,
                     interval_s);
        generation.last_log_at = now;
        generation.last_log_tokens = generation.emitted_tokens;
    }

    void emit_done(std::vector<ServeEvent>& events, ServeGeneration& generation) {
        const RequestView request = session.request(generation.internal_request_id);
        ServeEvent done;
        done.kind = ServeEvent::Kind::Done;
        done.request_id = generation.external_request_id;
        if (request.found) {
            done.generated_ids.assign(request.generated, request.generated + request.generated_size);
            done.finish_reason = finish_reason_name(request.finish_reason);
            done.prompt_tokens = request.input_tokens_size;
            done.restored_tokens = request.restored_tokens;
            done.restore_tier = request.restore_tier;
            done.dflash_stats = *request.dflash_stats;
            done.prefill_tokens = request.input_tokens_size - request.restored_tokens;
            done.cache_checkpoint_tokens = 0;
            if (request.error_message != nullptr && request.error_message[0] != '\0') {
                done.error_message = request.error_message;
            }
        } else {
            done.finish_reason = "error";
        }
        if (request.found) {
            const auto finished_at = std::chrono::steady_clock::now();
            const double total_ms = std::chrono::duration<double, std::milli>(
                                        finished_at - generation.submitted_at)
                                        .count();
            const double ttft_ms =
                generation.has_first_token
                    ? std::chrono::duration<double, std::milli>(
                          generation.first_token_at - generation.submitted_at)
                          .count()
                    : total_ms;
            const double decode_ms =
                generation.has_first_token
                    ? std::chrono::duration<double, std::milli>(
                          finished_at - generation.first_token_at)
                          .count()
                    : 0.0;
            const std::size_t prompt = request.input_tokens_size;
            const std::size_t restored =
                std::min<std::size_t>(request.restored_tokens, prompt);
            const std::size_t prefill = prompt - restored;
            const std::size_t generated = request.generated_size;
            const double prefill_tok_s =
                request.prefill_ms > 0.0
                    ? static_cast<double>(prefill) * 1000.0 / request.prefill_ms
                    : 0.0;
            const double decode_tok_s =
                decode_ms > 0.0 ? static_cast<double>(generated) * 1000.0 / decode_ms : 0.0;
            std::fprintf(
                stderr,
                "[req %lld] prompt=%zu restored=%zu prefill=%zu gen=%zu "
                "prefill_ms=%.1f prefill_tok_s=%.1f ttft_ms=%.1f decode_ms=%.1f "
                "decode_tok_s=%.1f\n",
                static_cast<long long>(generation.external_request_id), prompt, restored,
                prefill, generated, request.prefill_ms, prefill_tok_s, ttft_ms, decode_ms,
                decode_tok_s);
        }
        push_event(events, std::move(done));
        push_terminal(generation.external_request_id);
    }

    void retire(std::vector<ServeEvent>& events, ServeGeneration& generation) {
        (void)events;
        auto retire_status = session.retire(generation.internal_request_id);
        if (!retire_status.ok()) {
            fprintf(stderr, "retire request %lld failed: %s\n",
                    static_cast<long long>(generation.external_request_id),
                    retire_status.message().c_str());
        }
        generation.draft_bitmask.reset();
        inflight.erase(generation.external_request_id);
    }

    void fail_all(std::vector<ServeEvent>& events, const std::string& message) {
        auto cleanup = session.cancel_all();
        if (!cleanup.ok()) {
            fprintf(stderr, "fail-safe cancel_all failed: %s\n", cleanup.message().c_str());
        }
        std::vector<int64_t> ids;
        ids.reserve(inflight.size());
        for (const auto& entry : inflight) ids.push_back(entry.first);
        for (int64_t id : ids) {
            ServeEvent error;
            error.kind = ServeEvent::Kind::Error;
            error.request_id = id;
            error.message = message;
            push_event(events, std::move(error));
            push_terminal(id);
        }
        for (int64_t id : ids) {
            auto it = inflight.find(id);
            if (it == inflight.end()) continue;
            auto retire_status = session.retire(it->second.internal_request_id);
            if (!retire_status.ok()) {
                fprintf(stderr, "retire after failure failed: %s\n",
                        retire_status.message().c_str());
            }
            it->second.draft_bitmask.reset();
            inflight.erase(it);
        }
    }

    void cancel_all_inflight(std::vector<ServeEvent>& events) {
        auto cancel_status = session.cancel_all();
        if (!cancel_status.ok()) {
            fprintf(stderr, "cancel_all failed: %s\n", cancel_status.message().c_str());
        }
        std::vector<int64_t> ids;
        ids.reserve(inflight.size());
        for (const auto& entry : inflight) ids.push_back(entry.first);
        for (int64_t id : ids) {
            auto it = inflight.find(id);
            if (it == inflight.end()) continue;
            emit_tokens(events, it->second);
            emit_done(events, it->second);
            retire(events, it->second);
        }
    }

    void step_batcher(std::vector<ServeEvent>& events) {
        if (inflight.empty()) return;
        auto step_result = session.step();
        if (!step_result.ok()) {
            fail_all(events, step_result.status().message());
            return;
        }
        if (!step_result.value().executed) {
            if (std::all_of(inflight.begin(), inflight.end(),
                            [](const auto& entry) { return entry.second.waiting_for_mask; })) {
                return;
            }
            std::string detail =
                "decode stuck: pending request remains but step did not execute";
            for (const auto& entry : inflight) {
                const RequestView request = session.request(entry.second.internal_request_id);
                if (!request.found) continue;
                if (request.state == runtime::RequestState::Finished) {
                    if (request.error_message != nullptr && request.error_message[0] != '\0') {
                        detail = request.error_message;
                        break;
                    }
                    detail = "request finished with reason " +
                             std::string(finish_reason_name(request.finish_reason));
                    break;
                }
            }
            fail_all(events, detail);
            return;
        }
        std::vector<int64_t> finished;
        for (auto& entry : inflight) {
            emit_tokens(events, entry.second);
            const RequestView request = session.request(entry.second.internal_request_id);
            if (request.found &&
                request.draft_mask_state == runtime::DraftMaskState::PendingMask &&
                request.draft_round_id > entry.second.emitted_draft_round) {
                ServeEvent draft;
                draft.kind = ServeEvent::Kind::Draft;
                draft.request_id = entry.first;
                draft.round_id = request.draft_round_id;
                draft.draft_tokens.assign(request.pending_drafts,
                                          request.pending_drafts + request.pending_drafts_size);
                push_event(events, std::move(draft));
                entry.second.emitted_draft_round = request.draft_round_id;
                entry.second.waiting_for_mask = true;
            }
            if (request.found && request.state == runtime::RequestState::Finished) {
                finished.push_back(entry.first);
            }
        }
        for (int64_t id : finished) {
            auto it = inflight.find(id);
            if (it == inflight.end()) continue;
            emit_done(events, it->second);
            retire(events, it->second);
        }
    }

    bool cancel_one(int64_t external_request_id, std::vector<ServeEvent>& events) {
        auto it = inflight.find(external_request_id);
        if (it == inflight.end()) return false;
        ServeGeneration& generation = it->second;
        const shelf::Status cancel_status = session.cancel(generation.internal_request_id);
        if (!cancel_status.ok()) {
            fail_all(events, cancel_status.message());
            return true;
        }
        emit_tokens(events, generation);
        const RequestView request = session.request(generation.internal_request_id);
        if (!request.found || request.state != runtime::RequestState::Finished) {
            fail_all(events, "cancel did not finish the request");
            return true;
        }
        emit_done(events, generation);
        retire(events, generation);
        return true;
    }

    void mtp_emit_done(std::vector<ServeEvent>& events, MtpRequest& request,
                       const char* reason) {
        const bool tail_eligible = std::strcmp(reason, "cancelled") != 0;
        mtp_finish_prefix(request, tail_eligible);
        log_request_summary(request.external_id, request.timing, request.prompt_tokens,
                            request.restored_tokens, request.generated, request.prefill_ms);
        ServeEvent done;
        done.kind = ServeEvent::Kind::Done;
        done.request_id = request.external_id;
        done.generated_ids = request.generated_ids;
        done.finish_reason = reason;
        done.prompt_tokens = request.prompt_tokens;
        done.restored_tokens = request.restored_tokens;
        done.restore_tier = request.restore_tier;
        done.prefill_tokens = request.prompt_tokens - request.restored_tokens;
        done.cache_checkpoint_tokens = 0;
        push_event(events, std::move(done));
        push_terminal(request.external_id);
    }

    void mtp_finish_prefix(MtpRequest& request, bool tail_eligible) {
        auto* cache = state.prefix_cache_.has_value() ? &state.prefix_cache_.value() : nullptr;
        if (cache == nullptr || request.prefix_capture == 0u) return;
        const runtime::CaptureId capture = request.prefix_capture;
        request.prefix_capture = 0u;
        const uint32_t position = request.tail_position;
        const bool usable = tail_eligible && position > 0u &&
                            request.sequence != nullptr &&
                            position <= request.sequence->position &&
                            request.drafter_slot < mtp.batch.drafters.size();
        if (usable) {
            std::vector<uint32_t> tokens;
            tokens.reserve(position);
            for (std::size_t i = 0u;
                 i < request.input_tokens.size() && tokens.size() < position; ++i) {
                tokens.push_back(static_cast<uint32_t>(request.input_tokens[i]));
            }
            for (std::size_t i = 0u;
                 tokens.size() < position && i < request.generated_ids.size(); ++i) {
                tokens.push_back(static_cast<uint32_t>(request.generated_ids[i]));
            }
            if (tokens.size() == position) {
                auto& drafter = *mtp.batch.drafters[request.drafter_slot];
                auto snapshot = shelf::runtime::mtp::mtp_save_draft_snapshot_at_boundary(
                    drafter, position, request.tail_kv_valid_from, request.tail_sink_valid,
                    request.tail_needs_block_align, request.tail_sample_index, state.stream());
                if (snapshot.ok()) {
                    const shelf::Status saved = cache->save_output_tail(
                        capture, *request.sequence, tokens, position, state.stream(), nullptr);
                    if (saved.ok()) {
                        if (snapshot.value().mtp_position == position &&
                            position >= request.prompt_tokens &&
                            position - request.prompt_tokens < request.generated_ids.size()) {
                            snapshot.value().suffix_token =
                                request.generated_ids[position - request.prompt_tokens];
                        }
                        snapshot.value().key =
                            shelf::runtime::mtp::mtp_prefix_key(tokens, position);
                        store_snapshot(std::move(snapshot.value()));
                        if (false) {
                            std::fprintf(stderr, "PFXDBG mtp save_output_tail pos=%u ok\n",
                                         position);
                        }
                        return;
                    }
                    if (false) {
                        std::fprintf(stderr, "PFXDBG mtp save_output_tail pos=%u: %s\n",
                                     position, saved.message().c_str());
                    }
                }
            }
        }
        (void)cache->cancel_capture(capture);
    }

    void mtp_release(MtpServeContext& context, std::size_t index) {
        MtpRequest& request = *context.active[index];
        if (const auto st = context.batch.pause_batch(); !st.ok()) {
            std::fprintf(stderr, "MTP pause failed: %s\n", st.message().c_str());
            exit_requested = true;
            request.sequence->mark_poisoned();
            context.quarantined.push_back(std::move(context.active[index]));
            context.active[index] = std::move(context.active.back());
            context.active.pop_back();
            return;
        }
        if (state.config_.ngram.enabled) {
            context.completed_ngram_stats += request.ngram.stats();
        }
        if (request.prefix_capture != 0u) {
            if (state.prefix_cache_.has_value())
                (void)state.prefix_cache_->cancel_capture(request.prefix_capture);
            request.prefix_capture = 0u;
        }
        std::erase_if(context.deferred_warmups, [&](const MtpDeferredWarmup& w) {
            return w.drafter_slot == request.drafter_slot;
        });
        auto* tp = state.tp_coordinator_;
        if (tp != nullptr) {
            (void)tp->on_sequence_released(*request.sequence);
        }
        (void)shelf::state::release_paged_sequence_state(*request.sequence, state.stream());
        context.free_slots.push_back(request.drafter_slot);
        context.active[index] = std::move(context.active.back());
        context.active.pop_back();
    }

    shelf::Status mtp_save_boundary(MtpPendingPrefill& req,
                                    shelf::runtime::mtp::MtpDrafter& drafter,
                                    uint32_t position, hipStream_t stream) {
        auto* cache = state.prefix_cache_.has_value() ? &state.prefix_cache_.value() : nullptr;
        if (cache == nullptr || req.sequence == nullptr || !req.should_save(position, drafter)) {
            return shelf::Status::make_ok();
        }
        const uint32_t mtp_pos = drafter.sequence->position;
        if (mtp_pos != position && mtp_pos + 1u != position) {
            return shelf::Status::make_ok();
        }
        std::vector<uint32_t> tokens(position);
        for (uint32_t i = 0u; i < position; ++i)
            tokens[i] = static_cast<uint32_t>(req.input_tokens[i]);
        const uint64_t saves_before = cache->stats().saves;
        const shelf::Status saved = cache->save_input_boundary(
            *req.sequence, tokens, position, stream, nullptr);
        if (!saved.ok()) {
            if (false) {
                std::fprintf(stderr, "PFXDBG mtp save %u: %s\n", position,
                             saved.message().c_str());
            }
            return shelf::Status::make_ok();
        }
        if (cache->stats().saves == saves_before) return shelf::Status::make_ok();
        req.last_save_position = position;
        auto snapshot = shelf::runtime::mtp::mtp_save_draft_snapshot(
            drafter, position, stream);
        if (snapshot.ok()) {
            if (mtp_pos == position && position < req.input_tokens.size())
                snapshot.value().suffix_token = req.input_tokens[position];
            snapshot.value().key =
                shelf::runtime::mtp::mtp_prefix_key(tokens, position);
            store_snapshot(std::move(snapshot.value()));
        }
        if (false) {
            std::fprintf(stderr, "PFXDBG mtp save %u ok\n", position);
        }
        return shelf::Status::make_ok();
    }

    static void mtp_capture_target_boundary(void* context, uint32_t position) {
        auto* boundary = static_cast<MtpBoundaryContext*>(context);
        if (boundary == nullptr || boundary->controller == nullptr ||
            boundary->request == nullptr)
            return;
        auto& self = *boundary->controller->impl_;
        MtpRequest& request = *boundary->request;
        auto* cache = self.state.prefix_cache_.has_value()
                          ? &self.state.prefix_cache_.value()
                          : nullptr;
        if (cache == nullptr || request.prefix_capture == 0u) return;
        const shelf::Status st = cache->capture_boundary(
            request.prefix_capture, *request.sequence, self.state.stream());
        if (!st.ok()) return;
        const auto& drafter = *self.mtp.batch.drafters[request.drafter_slot];
        request.tail_position = position;
        request.tail_kv_valid_from = drafter.kv_valid_from;
        request.tail_sink_valid = drafter.sink_valid;
        request.tail_needs_block_align = drafter.needs_block_align;
        request.tail_sample_index = drafter.sample_index;
    }

    void mtp_release_pending(MtpServeContext& context, std::size_t index) {
        if (context.token_prefetcher) context.token_prefetcher->clear_pending();
        MtpPendingPrefill& request = *context.pending_prefill[index];
        auto* tp = state.tp_coordinator_;
        if (tp != nullptr) {
            (void)tp->on_sequence_released(*request.sequence);
        }
        (void)shelf::state::release_paged_sequence_state(*request.sequence, state.stream());
        context.free_slots.push_back(request.drafter_slot);
        context.pending_prefill.erase(
            context.pending_prefill.begin() + static_cast<std::ptrdiff_t>(index));
    }

    Status mtp_startup_warmup() {
        if (config.dflash_enabled ||
            state.config_.tp != 1u) return Status::make_ok();

        auto& drafter = *mtp.batch.drafters[mtp.free_slots.back()];
        if (drafter.serial_verify || drafter.tp_hook || !drafter.peers.empty())
            return Status::make_ok();
        Status st = runtime::mtp::mtp_warmup_startup_draft(drafter, state.stream());
        if (!st.ok()) return st;
        auto& target = state.executor();
        if (target.mcu_mtp_runtime == nullptr || !mtp.batch.initialized ||
            mtp.batch.ranks.size() != 1u || mtp.drafts == 0u ||
            state.config_.max_seq_len < 16u) {
            return Status::make_ok();
        }
        auto seq_res = shelf::state::create_paged_sequence_state(
            state.slot_pool(), state.gdn_pool(), state.kv_pool(),
            state.config_.max_seq_len, state.stream());
        if (!seq_res.ok()) {
            return seq_res.status().code() == Status::Code::insufficient_memory
                ? Status::make_ok()
                : seq_res.status();
        }
        auto sequence = seq_res.release();
        const scheduling::SamplingConfig saved_sampling = drafter.sampling;
        const int32_t dummy = target.model.geometry.vocab_size > 1u ? 1 : 0;
        const std::array<int32_t, 1> prompt{dummy};
        Status wst = shelf::state::reserve_sequence_append(sequence, 1u, state.stream());
        if (wst.ok()) {
            std::vector<shelf::scheduling::ScheduledRequest> scheduled;
            scheduling::SamplingConfig greedy{};
            greedy.temperature = 0.0f;
            auto batch = shelf::runtime::detail::make_single_request_batch(
                sequence, scheduled, prompt.data(), 1u, 0u, 1u, true, true,
                shelf::runtime::ExecutionClass::PREFILL, false, &greedy, 0u);
            auto prefilled = shelf::runtime::execute_batch(target, batch, state.stream());
            wst = prefilled.status();
        }
        if (wst.ok()) {
            wst = shelf::runtime::mtp::mtp_cache_target_hidden(
                drafter, target, 0u, 1u, 0u, state.stream());
        }
        if (wst.ok()) {
            drafter.last_tokens.assign(1u, prompt[0]);
            drafter.last_position = 0u;
            drafter.last_hidden_offset = 0u;
            drafter.sampling = scheduling::SamplingConfig{};
            drafter.sampling.temperature = 0.0f;
            auto run_warm_step = [&](uint32_t num_drafts, uint32_t rem,
                                     int32_t& pending_tok) -> Status {
                shelf::runtime::mtp::MtpSpecBatchSlot slot{};
                slot.drafter = &drafter;
                slot.sequence = &sequence;
                slot.pending_token = pending_tok;
                slot.use_slot_drafts = true;
                slot.num_drafts = num_drafts;
                slot.remaining_tokens = rem;
                slot.ignore_eos = true;
                auto stepped = shelf::runtime::mtp::mtp_spec_step_batch(
                    mtp.batch,
                    std::span<const shelf::runtime::mtp::MtpSpecBatchSlot>(&slot, 1u));
                if (!stepped.ok()) return stepped.status();
                if (!stepped.value().slots.empty()) {
                    pending_tok = stepped.value().slots[0].pending_token;
                }
                return Status::make_ok();
            };
            int32_t pending_tok = dummy;
            wst = run_warm_step(mtp.drafts, mtp.drafts + 4u, pending_tok);
            if (wst.ok() && mtp.drafts > 1u) {
                wst = run_warm_step(1u, 2u, pending_tok);
            }
            if (wst.ok()) {
                wst = run_warm_step(0u, 1u, pending_tok);
            }
        }
        const hipError_t sync_err = hipStreamSynchronize(state.stream());
        const Status reset_st =
            shelf::runtime::mtp::mtp_drafter_reset_sequence(drafter, state.stream());
        drafter.sampling = saved_sampling;
        const Status rel_st =
            shelf::state::release_paged_sequence_state(sequence, state.stream());
        if (sync_err != hipSuccess) {
            return Status::hip_error("mtp verify warmup sync",
                                     hipGetErrorString(sync_err), __FILE__, __LINE__);
        }
        if (!reset_st.ok()) return reset_st;
        if (!rel_st.ok()) return rel_st;
        return wst;
    }

    void mtp_flush_deferred_warmups(std::vector<ServeEvent>& events) {
        if (mtp.deferred_warmups.empty()) return;
        auto warmups = std::move(mtp.deferred_warmups);
        mtp.deferred_warmups.clear();
        const uint32_t total_concurrent =
            static_cast<uint32_t>(mtp.active.size() + mtp.pending_prefill.size());
        const bool ar_regime = mtp_in_ar_regime(total_concurrent);
        for (const MtpDeferredWarmup& w : warmups) {
            std::size_t active_idx = mtp.active.size();
            for (std::size_t i = 0u; i < mtp.active.size(); ++i) {
                if (mtp.active[i]->external_id == w.external_id &&
                    mtp.active[i]->drafter_slot == w.drafter_slot) {
                    active_idx = i;
                    break;
                }
            }
            if (active_idx == mtp.active.size()) continue;
            MtpRequest& req = *mtp.active[active_idx];
            auto& drafter = *mtp.batch.drafters[w.drafter_slot];
            if ((ar_regime || drafter.needs_block_align) &&
                drafter.window_tokens != 0u && drafter.ring_pages != 0u) {
                if (drafter.kv_valid_from < w.prompt_count) {
                    drafter.kv_valid_from = w.prompt_count;
                    drafter.needs_block_align = true;
                }
                drafter.sink_valid = false;
                continue;
            }
            const shelf::Status st = shelf::runtime::mtp::mtp_warmup_draft_from_hidden(
                drafter, state.executor().normed_token_hidden, w.target_row_begin,
                req.input_tokens.data(), w.prompt_begin, w.prompt_end, w.prompt_count,
                state.stream());
            if (!st.ok()) {
                ServeEvent error;
                error.kind = ServeEvent::Kind::Error;
                error.request_id = req.external_id;
                error.message = "mtp deferred warmup failed: " + st.message();
                push_event(events, std::move(error));
                push_terminal(req.external_id);
                mtp_release(mtp, active_idx);
            }
        }
    }

    uint32_t mtp_effective_verify_budget() const noexcept {
        if (mtp.spec_verify_budget != 0u) {
            return std::min(mtp.spec_verify_budget, mtp.batch.max_rows);
        }
        return mtp.auto_verify_budget;
    }

    bool mtp_auto_ar_fallback_active() const noexcept {
        return mtp.spec_verify_budget == 0u &&
               mtp.spec_budget_policy == runtime::SpecBudgetPolicy::Auto &&
               mtp_effective_verify_budget() != 0u;
    }

    bool mtp_in_ar_regime(uint32_t total_concurrent) const noexcept {
        const uint32_t eff_budget = mtp_effective_verify_budget();
        if (eff_budget != 0u) {
            return mtp_auto_ar_fallback_active()
                ? runtime::spec_auto_ar_fallback_triggered(total_concurrent, eff_budget)
                : (total_concurrent >= eff_budget);
        }
        return false;
    }

    void mtp_prefill_step(std::vector<ServeEvent>& events) {
        if (mtp.pending_prefill.empty()) return;
        auto& target = state.executor();
        uint32_t row_budget = target.config.max_batch_rows;
        if (state.config_.max_num_batched_tokens != 0u &&
            state.config_.max_num_batched_tokens < row_budget) {
            row_budget = state.config_.max_num_batched_tokens;
        }
        if (row_budget == 0u) row_budget = 1u;
        uint32_t req_cap = target.config.max_scheduled_requests != 0u
            ? target.config.max_scheduled_requests : 16u;
        uint32_t out_cap = target.config.max_scheduled_output_rows != 0u
            ? target.config.max_scheduled_output_rows : req_cap;

        struct PrefillItem {
            std::size_t pending_idx = 0u;
            uint32_t row_begin = 0u;
            uint32_t prompt_begin = 0u;
            uint32_t prompt_end = 0u;
            uint32_t output_idx = 0u;
            bool final_chunk = false;
        };

        std::vector<PrefillItem> items;
        std::vector<int32_t> token_ids;
        std::vector<shelf::scheduling::ScheduledRequest> scheduled;
        uint32_t budget_left = row_budget;
        uint32_t output_count = 0u;

        bool batch_has_mm = false;
        for (std::size_t idx = 0u; idx < mtp.pending_prefill.size(); ++idx) {
            if (budget_left == 0u || scheduled.size() >= req_cap) break;
            MtpPendingPrefill& req = *mtp.pending_prefill[idx];
            const uint32_t prompt_len = static_cast<uint32_t>(req.input_tokens.size());
            if (req.processed_tokens >= prompt_len) continue;
            if (req.mm_payload != nullptr && !items.empty()) break;
            if (batch_has_mm) break;
            if (req.mm_payload != nullptr) batch_has_mm = true;
            const uint32_t end = shelf::runtime::mtp::mtp_prefill_chunk_end(
                req.processed_tokens, prompt_len, budget_left,
                req.tail_position, req.junction_position, req.hint_position);
            const uint32_t take = end - req.processed_tokens;
            const bool final_chunk = (end == prompt_len);
            if (final_chunk && output_count >= out_cap) break;

            auto& drafter = *mtp.batch.drafters[req.drafter_slot];
            const uint32_t row_begin = static_cast<uint32_t>(token_ids.size());
            token_ids.insert(token_ids.end(),
                             req.input_tokens.begin() + req.processed_tokens,
                             req.input_tokens.begin() + end);
            shelf::scheduling::ScheduledRequest sr;
            sr.sequence = req.sequence.get();
            sr.handle = req.sequence->request_handle();
            sr.execution_class = shelf::runtime::ExecutionClass::PREFILL;
            sr.token_begin = row_begin;
            sr.num_tokens = take;
            sr.prefix_tokens = req.processed_tokens;
            sr.compute_logits = final_chunk;
            sr.sample = final_chunk;
            sr.num_output_rows = 1u;
            if (final_chunk) {
                sr.sampling = drafter.sampling;
                sr.sampling_index = drafter.sample_index;
                sr.presence_tokens = nullptr;
                sr.presence_token_count = 0u;
            }
            scheduled.push_back(sr);

            PrefillItem item;
            item.pending_idx = idx;
            item.row_begin = row_begin;
            item.prompt_begin = req.processed_tokens;
            item.prompt_end = end;
            item.output_idx = output_count;
            item.final_chunk = final_chunk;
            items.push_back(item);

            budget_left -= take;
            if (final_chunk) ++output_count;
        }
        if (items.empty()) return;

        shelf::scheduling::ScheduledBatch batch;
        batch.token_ids = token_ids.data();
        batch.token_ids_location = shelf::scheduling::TokenIdsLocation::Host;
        batch.requests = scheduled;
        batch.num_tokens = static_cast<uint32_t>(token_ids.size());
        batch.num_requests = static_cast<uint32_t>(scheduled.size());
        batch.num_decode_requests = 0u;
        batch.num_verify_requests = 0u;
        batch.num_prefill_requests = batch.num_requests;
        batch.speculative_verify = false;
        batch.sampled_ids_only =
            state.config_.sampled_ids_only && !state.config_.require_exact_logits;

        auto* tp = state.tp_coordinator_;
        std::vector<bf16_t> ple_buf;
        bool have_ple = false;
        const bool ple_on = !batch_has_mm &&
                            target.token_prefetch_enabled != nullptr &&
                            target.token_prefetch_enabled() &&
                            target.token_prefetcher_factory &&
                            target.external_input_stateless && target.external_prefix_restore;
        auto restore_ple_history = [&](MtpPendingPrefill& req, uint32_t count) -> shelf::Status {
            const std::span<const int32_t> span(req.input_tokens.data(), count);
            if (tp != nullptr) return tp->on_prefix_restored(*req.sequence, span);
            if (target.external_prefix_restore) {
                return target.external_prefix_restore(req.sequence->slot, span);
            }
            return shelf::Status::make_ok();
        };
        if (ple_on) {
            if (mtp.token_prefetcher == nullptr) {
                mtp.token_prefetcher = target.token_prefetcher_factory(
                    target.external_input_stateless);
            }
            std::vector<shelf::runtime::TokenPrefetchKey> cur_keys;
            cur_keys.reserve(items.size());
            for (const PrefillItem& item : items) {
                const MtpPendingPrefill& req = *mtp.pending_prefill[item.pending_idx];
                cur_keys.push_back(shelf::runtime::TokenPrefetchKey{
                    static_cast<uint64_t>(req.external_id), item.prompt_begin, item.prompt_end});
            }
            shelf::Status ple_err = shelf::Status::make_ok();
            if (mtp.token_prefetcher != nullptr &&
                mtp.token_prefetcher->try_take(cur_keys, ple_buf, ple_err) && ple_err.ok() &&
                ple_buf.size() ==
                    static_cast<std::size_t>(batch.num_tokens) * target.model.geometry.hidden_size) {
                have_ple = true;
            }
        }
        auto schedule_next_ple_prefetch = [&]() {
            if (!ple_on || mtp.token_prefetcher == nullptr) return;
            std::vector<uint32_t> sim_pos(mtp.pending_prefill.size(), 0u);
            for (std::size_t idx = 0u; idx < mtp.pending_prefill.size(); ++idx) {
                sim_pos[idx] = mtp.pending_prefill[idx]->processed_tokens;
            }
            for (const PrefillItem& item : items) {
                sim_pos[item.pending_idx] = item.prompt_end;
            }
            std::vector<shelf::runtime::TokenPrefetchKey> next_keys;
            std::vector<shelf::runtime::TokenPrefetchItem> next_items;
            uint32_t next_budget = row_budget;
            uint32_t next_outputs = 0u;
            for (std::size_t idx = 0u; idx < mtp.pending_prefill.size(); ++idx) {
                if (next_budget == 0u || next_keys.size() >= req_cap) break;
                const MtpPendingPrefill& req = *mtp.pending_prefill[idx];
                const uint32_t prompt_len = static_cast<uint32_t>(req.input_tokens.size());
                if (sim_pos[idx] >= prompt_len) continue;
                if (req.mm_payload != nullptr) break;
                const uint32_t next_end = shelf::runtime::mtp::mtp_prefill_chunk_end(
                    sim_pos[idx], prompt_len, next_budget,
                    req.tail_position, req.junction_position, req.hint_position);
                const uint32_t take = next_end - sim_pos[idx];
                const bool next_final = (next_end == prompt_len);
                if (next_final && next_outputs >= out_cap) break;
                next_keys.push_back(shelf::runtime::TokenPrefetchKey{
                    static_cast<uint64_t>(req.external_id), sim_pos[idx], next_end});
                next_items.push_back(shelf::runtime::make_token_prefetch_item(
                    req.input_tokens.data(), sim_pos[idx], next_end, target.external_input_history_tokens));
                next_budget -= take;
                if (next_final) ++next_outputs;
            }
            if (!next_keys.empty()) {
                mtp.token_prefetcher->submit(std::move(next_keys), std::move(next_items));
            }
        };

        const auto chunk_started = std::chrono::steady_clock::now();
        shelf::runtime::BatchExecutionOutput output;
        std::vector<int32_t> sampled_buf;
        const int32_t* sampled_ptr = nullptr;
        shelf::Status exec_status = shelf::Status::make_ok();

        if (!have_ple) {
            for (const PrefillItem& item : items) {
                MtpPendingPrefill& req = *mtp.pending_prefill[item.pending_idx];
                if (req.ple_history_stale) {
                    const shelf::Status st = restore_ple_history(req, item.prompt_begin);
                    if (!st.ok()) {
                        exec_status = st;
                        break;
                    }
                    req.ple_history_stale = false;
                }
            }
        }

        shelf::runtime::ExecuteBatchOptions exec_opt;
        if (have_ple) {
            exec_opt.prepared_external_input = ple_buf.data();
            exec_opt.prepared_external_input_rows = batch.num_tokens;
        }

        ScopedDeviceBuffer mm_rows_dev;
        ScopedDeviceBuffer mm_embeds_dev;
        ScopedDeviceBuffer mm_mrope_dev;
        std::vector<std::unique_ptr<ScopedDeviceBuffer>> tp_mm_rows;
        std::vector<std::unique_ptr<ScopedDeviceBuffer>> tp_mm_embeds;
        std::vector<std::unique_ptr<ScopedDeviceBuffer>> tp_mm_mrope;
        std::vector<shelf::runtime::ExecuteBatchOptions> tp_mm_opts;
        bool have_mm = false;
        if (exec_status.ok() && batch_has_mm) {
            exec_status = tp != nullptr
                ? tp->release_resident_decode()
                : state.executor().release_resident_decode();
        }
        if (exec_status.ok() && batch_has_mm) {
            if (items.size() != 1u) {
                exec_status = shelf::Status::unsupported(
                    "multimodal prefill requires a single-request batch",
                    __FILE__, __LINE__);
            } else if (tp != nullptr) {
                const PrefillItem& mm_item = items[0];
                MtpPendingPrefill& mm_req = *mtp.pending_prefill[mm_item.pending_idx];
                MmPrefillPayload& pl = *mm_req.mm_payload;
                MmPayloadHostData& hpl = pl.host;
                auto& vision_rank0 = tp->rank(0);
                if (hpl.needs_gpu_encode) {
                    if (state.vision_encoder_ == nullptr) {
                        exec_status = shelf::Status::unsupported(
                            "SHLFMM02 payload requires native GPU vision encoder", __FILE__, __LINE__);
                    } else {
                        auto device_scope = shelf::gpu::ScopedDevice::create(vision_rank0.device_id());
                        if (!device_scope.ok()) {
                            exec_status = device_scope.status();
                        } else {
                            const std::size_t out_bytes =
                                static_cast<std::size_t>(hpl.num_embeds) * hpl.hidden_size * sizeof(bf16_t);
                            pl.embeds_bf16_dev.device_id = vision_rank0.device_id();
                            hipError_t alloc_err = hipMalloc(&pl.embeds_bf16_dev.ptr, out_bytes);
                            if (alloc_err != hipSuccess) {
                                exec_status = shelf::Status::hip_error(
                                    "vision output alloc", hipGetErrorString(alloc_err), __FILE__, __LINE__);
                            } else {
                                double vit_ms = 0.0;
                                exec_status = state.vision_encoder_->encode(
                                    hpl.pixel_values_bf16.data(), hpl.num_patches,
                                    hpl.grid_thw.data(), hpl.num_images,
                                    static_cast<bf16_t*>(pl.embeds_bf16_dev.ptr),
                                    hpl.num_embeds, vision_rank0.stream(), &vit_ms);
                                if (exec_status.ok()) {
                                    fprintf(stderr,
                                            "VISION_GPU_ENCODE rank=0 images=%u patches=%u embeds=%u encode_ms=%.2f\n",
                                            hpl.num_images, hpl.num_patches, hpl.num_embeds, vit_ms);
                                    fflush(stderr);
                                    hipError_t sync_err = hipStreamSynchronize(vision_rank0.stream());
                                    if (sync_err != hipSuccess) {
                                        exec_status = shelf::Status::hip_error(
                                            "vision output sync", hipGetErrorString(sync_err), __FILE__, __LINE__);
                                    } else {
                                        hpl.embeds_bf16.resize(
                                            static_cast<std::size_t>(hpl.num_embeds) * hpl.hidden_size);
                                        hipError_t copy_err = hipMemcpy(
                                            hpl.embeds_bf16.data(), pl.embeds_bf16_dev.ptr, out_bytes,
                                            hipMemcpyDeviceToHost);
                                        if (copy_err != hipSuccess) {
                                            exec_status = shelf::Status::hip_error(
                                                "vision output broadcast copy", hipGetErrorString(copy_err),
                                                __FILE__, __LINE__);
                                        } else {
                                            hpl.needs_gpu_encode = false;
                                            std::vector<bf16_t>().swap(hpl.pixel_values_bf16);
                                        }
                                    }
                                }
                                hipError_t free_err = hipFree(pl.embeds_bf16_dev.ptr);
                                pl.embeds_bf16_dev.ptr = nullptr;
                                if (exec_status.ok() && free_err != hipSuccess) {
                                    exec_status = shelf::Status::hip_error(
                                        "vision output free", hipGetErrorString(free_err), __FILE__, __LINE__);
                                }
                            }
                        }
                    }
                }
                if (exec_status.ok()) {
                    const uint32_t take = mm_item.prompt_end - mm_item.prompt_begin;
                    std::vector<uint32_t> chunk_rows;
                    std::size_t first_embed = 0u;
                    for (uint32_t ei = 0u; ei < hpl.num_embeds; ++ei) {
                        const uint32_t p = hpl.embed_positions[ei];
                        if (p >= mm_item.prompt_begin && p < mm_item.prompt_end) {
                            if (chunk_rows.empty()) first_embed = static_cast<std::size_t>(ei) * hpl.hidden_size;
                            chunk_rows.push_back(p - mm_item.prompt_begin);
                        }
                    }
                    std::vector<uint32_t> chunk_mrope(static_cast<std::size_t>(3u) * take, 0u);
                    for (uint32_t axis = 0u; axis < 3u; ++axis) {
                        const uint32_t* src = hpl.pos_3d.data() +
                            static_cast<std::size_t>(axis) * hpl.seq_len + mm_item.prompt_begin;
                        std::memcpy(chunk_mrope.data() + static_cast<std::size_t>(axis) * take,
                                    src, static_cast<std::size_t>(take) * sizeof(uint32_t));
                    }
                    const std::size_t mrope_bytes = chunk_mrope.size() * sizeof(uint32_t);
                    tp_mm_opts.assign(static_cast<std::size_t>(tp->tp_size()), exec_opt);
                    for (int r = 0; r < tp->tp_size(); ++r) {
                        auto& rank = tp->rank(static_cast<std::size_t>(r));
                        auto device_scope = shelf::gpu::ScopedDevice::create(rank.device_id());
                        if (!device_scope.ok()) {
                            exec_status = device_scope.status();
                            break;
                        }
                        tp_mm_mrope.emplace_back(std::make_unique<ScopedDeviceBuffer>());
                        tp_mm_mrope.back()->device_id = rank.device_id();
                        tp_mm_rows.emplace_back(std::make_unique<ScopedDeviceBuffer>());
                        tp_mm_rows.back()->device_id = rank.device_id();
                        tp_mm_embeds.emplace_back(std::make_unique<ScopedDeviceBuffer>());
                        tp_mm_embeds.back()->device_id = rank.device_id();
                        hipError_t herr = hipMalloc(&tp_mm_mrope.back()->ptr, mrope_bytes);
                        if (herr == hipSuccess) {
                            herr = hipMemcpy(tp_mm_mrope.back()->ptr, chunk_mrope.data(), mrope_bytes,
                                             hipMemcpyHostToDevice);
                        }
                        if (herr == hipSuccess && !chunk_rows.empty()) {
                            const std::size_t rbytes = chunk_rows.size() * sizeof(uint32_t);
                            herr = hipMalloc(&tp_mm_rows.back()->ptr, rbytes);
                            if (herr == hipSuccess) {
                                herr = hipMemcpy(tp_mm_rows.back()->ptr, chunk_rows.data(), rbytes,
                                                 hipMemcpyHostToDevice);
                            }
                            if (herr == hipSuccess) {
                                const auto bytes = chunk_rows.size() * hpl.hidden_size * sizeof(bf16_t);
                                herr = hipMalloc(&tp_mm_embeds.back()->ptr, bytes);
                                if (herr == hipSuccess) {
                                    herr = hipMemcpy(tp_mm_embeds.back()->ptr, hpl.embeds_bf16.data() + first_embed,
                                                     bytes, hipMemcpyHostToDevice);
                                }
                            }
                        }
                        if (herr != hipSuccess) {
                            exec_status = shelf::Status::hip_error(
                                "mm prefill TP upload", hipGetErrorString(herr), __FILE__, __LINE__);
                            break;
                        }
                        auto& opt = tp_mm_opts[static_cast<std::size_t>(r)];
                        opt.mrope_pos_3d = static_cast<const uint32_t*>(tp_mm_mrope.back()->ptr);
                        opt.mrope_section[0] = hpl.mrope_section[0];
                        opt.mrope_section[1] = hpl.mrope_section[1];
                        opt.mrope_section[2] = hpl.mrope_section[2];
                        if (!chunk_rows.empty()) {
                            opt.mm_embed_rows = static_cast<const uint32_t*>(tp_mm_rows.back()->ptr);
                            opt.mm_embeds = static_cast<const bf16_t*>(tp_mm_embeds.back()->ptr);
                            opt.mm_embed_count = static_cast<uint32_t>(chunk_rows.size());
                            opt.mm_embed_hidden = hpl.hidden_size;
                        }
                    }
                    if (exec_status.ok()) have_mm = true;
                }
            } else {
                const PrefillItem& mm_item = items[0];
                MtpPendingPrefill& mm_req = *mtp.pending_prefill[mm_item.pending_idx];
                MmPrefillPayload& pl = *mm_req.mm_payload;
                MmPayloadHostData& hpl = pl.host;

                if (hpl.needs_gpu_encode) {
                    if (state.vision_encoder_ == nullptr) {
                        exec_status = shelf::Status::unsupported(
                            "SHLFMM02 payload requires native GPU vision encoder", __FILE__, __LINE__);
                    } else {
                        const std::size_t out_bytes =
                            static_cast<std::size_t>(hpl.num_embeds) * hpl.hidden_size * sizeof(bf16_t);
                        hipError_t alloc_err = hipMalloc(&pl.embeds_bf16_dev.ptr, out_bytes);
                        if (alloc_err != hipSuccess) {
                            exec_status = shelf::Status::hip_error(
                                "vision output alloc", hipGetErrorString(alloc_err), __FILE__, __LINE__);
                        } else {
                            double vit_ms = 0.0;
                            exec_status = state.vision_encoder_->encode(
                                hpl.pixel_values_bf16.data(), hpl.num_patches,
                                hpl.grid_thw.data(), hpl.num_images,
                                static_cast<bf16_t*>(pl.embeds_bf16_dev.ptr),
                                hpl.num_embeds,
                                state.stream(), &vit_ms);
                            if (exec_status.ok()) {
                                fprintf(stderr,
                                        "VISION_GPU_ENCODE images=%u patches=%u embeds=%u encode_ms=%.2f\n",
                                        hpl.num_images, hpl.num_patches, hpl.num_embeds, vit_ms);
                                fflush(stderr);
                                std::vector<bf16_t>().swap(hpl.pixel_values_bf16);
                                hpl.needs_gpu_encode = false;
                            }
                        }
                    }
                }

                if (exec_status.ok()) {
                    const uint32_t take = mm_item.prompt_end - mm_item.prompt_begin;
                    std::vector<uint32_t> chunk_rows;
                    std::vector<uint32_t> chunk_ei;
                    for (uint32_t ei = 0u; ei < hpl.num_embeds; ++ei) {
                        const uint32_t p = hpl.embed_positions[ei];
                        if (p >= mm_item.prompt_begin && p < mm_item.prompt_end) {
                            chunk_rows.push_back(p - mm_item.prompt_begin);
                            chunk_ei.push_back(ei);
                        }
                    }
                    std::vector<uint32_t> chunk_mrope(static_cast<std::size_t>(3u) * take, 0u);
                    for (uint32_t axis = 0u; axis < 3u; ++axis) {
                        const uint32_t* src = hpl.pos_3d.data() +
                                              static_cast<std::size_t>(axis) * hpl.seq_len +
                                              mm_item.prompt_begin;
                        std::memcpy(chunk_mrope.data() + static_cast<std::size_t>(axis) * take,
                                    src, static_cast<std::size_t>(take) * sizeof(uint32_t));
                    }
                    const std::size_t mrope_bytes = chunk_mrope.size() * sizeof(uint32_t);
                    hipError_t herr = hipMalloc(&mm_mrope_dev.ptr, mrope_bytes);
                    if (herr == hipSuccess) {
                        herr = hipMemcpy(mm_mrope_dev.ptr, chunk_mrope.data(), mrope_bytes,
                                         hipMemcpyHostToDevice);
                    }
                    const bf16_t* direct_gpu_embeds = nullptr;
                    if (herr == hipSuccess && !chunk_rows.empty()) {
                        const std::size_t rbytes = chunk_rows.size() * sizeof(uint32_t);
                        herr = hipMalloc(&mm_rows_dev.ptr, rbytes);
                        if (herr == hipSuccess) {
                            herr = hipMemcpy(mm_rows_dev.ptr, chunk_rows.data(), rbytes,
                                             hipMemcpyHostToDevice);
                        }
                        if (herr == hipSuccess && pl.embeds_bf16_dev.ptr != nullptr) {
                            bool contiguous = true;
                            for (std::size_t k = 1u; k < chunk_ei.size(); ++k) {
                                if (chunk_ei[k] != chunk_ei[k - 1u] + 1u) {
                                    contiguous = false;
                                    break;
                                }
                            }
                            if (contiguous) {
                                direct_gpu_embeds = static_cast<const bf16_t*>(pl.embeds_bf16_dev.ptr) +
                                    static_cast<std::size_t>(chunk_ei[0]) * hpl.hidden_size;
                            } else {
                                const std::size_t row_bytes = static_cast<std::size_t>(hpl.hidden_size) * sizeof(bf16_t);
                                herr = hipMalloc(&mm_embeds_dev.ptr, chunk_ei.size() * row_bytes);
                                for (std::size_t k = 0u; herr == hipSuccess && k < chunk_ei.size(); ++k) {
                                    const auto* src = static_cast<const bf16_t*>(pl.embeds_bf16_dev.ptr) +
                                        static_cast<std::size_t>(chunk_ei[k]) * hpl.hidden_size;
                                    auto* dst = static_cast<bf16_t*>(mm_embeds_dev.ptr) + k * hpl.hidden_size;
                                    herr = hipMemcpyAsync(dst, src, row_bytes, hipMemcpyDeviceToDevice, state.stream());
                                }
                            }
                        } else if (herr == hipSuccess) {
                            std::vector<bf16_t> chunk_embeds;
                            chunk_embeds.reserve(chunk_ei.size() * hpl.hidden_size);
                            for (uint32_t ei : chunk_ei) {
                                const bf16_t* src = hpl.embeds_bf16.data() +
                                                    static_cast<std::size_t>(ei) * hpl.hidden_size;
                                chunk_embeds.insert(chunk_embeds.end(), src, src + hpl.hidden_size);
                            }
                            const std::size_t ebytes = chunk_embeds.size() * sizeof(bf16_t);
                            herr = hipMalloc(&mm_embeds_dev.ptr, ebytes);
                            if (herr == hipSuccess) {
                                herr = hipMemcpy(mm_embeds_dev.ptr, chunk_embeds.data(), ebytes,
                                                 hipMemcpyHostToDevice);
                            }
                        }
                    }
                    if (herr != hipSuccess) {
                        (void)hipStreamSynchronize(state.stream());
                        exec_status = shelf::Status::hip_error(
                            "mm prefill upload", hipGetErrorString(herr), __FILE__, __LINE__);
                    } else {
                        exec_opt.mrope_pos_3d = static_cast<const uint32_t*>(mm_mrope_dev.ptr);
                        exec_opt.mrope_section[0] = hpl.mrope_section[0];
                        exec_opt.mrope_section[1] = hpl.mrope_section[1];
                        exec_opt.mrope_section[2] = hpl.mrope_section[2];
                        if (!chunk_rows.empty()) {
                            exec_opt.mm_embed_rows = static_cast<const uint32_t*>(mm_rows_dev.ptr);
                            exec_opt.mm_embeds = direct_gpu_embeds != nullptr
                                ? direct_gpu_embeds
                                : static_cast<const bf16_t*>(mm_embeds_dev.ptr);
                            exec_opt.mm_embed_count = static_cast<uint32_t>(chunk_rows.size());
                            exec_opt.mm_embed_hidden = hpl.hidden_size;
                        }
                        have_mm = true;
                    }
                }
            }
        }

        const bool use_exec_opt = have_ple || have_mm;
        if (exec_status.ok()) schedule_next_ple_prefetch();
        if (exec_status.ok() && tp == nullptr && target.host_sampled_staging != nullptr &&
            target.host_sampled_staging_bytes >=
                static_cast<std::size_t>(output_count) * sizeof(int32_t)) {
            auto submitted = use_exec_opt
                ? shelf::runtime::submit_batch(target, batch, state.stream(), exec_opt)
                : shelf::runtime::submit_batch(target, batch, state.stream());
            if (!submitted.ok()) {
                exec_status = submitted.status();
            } else {
                if (state.config_.ngram.enabled) {
                    for (const PrefillItem& item : items) {
                        auto& req = *mtp.pending_prefill[item.pending_idx];
                        if (req.max_new_tokens == 1u) continue;
                        const std::size_t rows = item.prompt_end - item.prompt_begin;
                        req.ngram.ingest_prompt_prefix(
                            std::span(req.input_tokens).first(item.prompt_end),
                            std::max<std::size_t>(4096u, 4u * rows));
                    }
                }
                auto* host_sampled = static_cast<int32_t*>(target.host_sampled_staging);
                auto completed = shelf::runtime::complete_batch_with_samples(
                    target, std::move(submitted.value()), state.stream(), output_count);
                if (!completed.ok()) exec_status = completed.status();
                else {
                    output = completed.release();
                    sampled_ptr = host_sampled;
                }
            }
        } else if (exec_status.ok()) {
            std::vector<shelf::runtime::ExecuteBatchOptions> per_rank_opts;
            if (use_exec_opt && tp != nullptr) {
                if (have_mm) per_rank_opts = std::move(tp_mm_opts);
                else per_rank_opts.assign(static_cast<std::size_t>(tp->tp_size()), exec_opt);
            }
            auto executed = tp != nullptr
                ? (use_exec_opt ? tp->on_execute(batch, per_rank_opts.data()) : tp->on_execute(batch))
                : (use_exec_opt ? shelf::runtime::execute_batch(target, batch, state.stream(), exec_opt)
                                : shelf::runtime::execute_batch(target, batch, state.stream()));
            if (!executed.ok()) {
                exec_status = executed.status();
            } else {
                output = executed.release();
                if (output_count > 0u) {
                    sampled_buf.assign(output_count, -1);
                    const hipError_t err = hipMemcpy(
                        sampled_buf.data(), output.sampled_tokens.data<int32_t>(),
                        static_cast<std::size_t>(output_count) * sizeof(int32_t),
                        hipMemcpyDeviceToHost);
                    if (err != hipSuccess) {
                        exec_status = shelf::Status::hip_error(
                            "mtp prefill sample copy", hipGetErrorString(err),
                            __FILE__, __LINE__);
                    } else {
                        sampled_ptr = sampled_buf.data();
                    }
                }
            }
        }
        const auto chunk_done = std::chrono::steady_clock::now();
        const double chunk_ms =
            std::chrono::duration<double, std::milli>(chunk_done - chunk_started).count();

        if (exec_status.ok() && have_ple) {
            for (const PrefillItem& item : items) {
                MtpPendingPrefill& req = *mtp.pending_prefill[item.pending_idx];
                if (item.final_chunk) {
                    const shelf::Status st = restore_ple_history(
                        req, static_cast<uint32_t>(req.input_tokens.size()));
                    if (!st.ok()) {
                        exec_status = st;
                        break;
                    }
                    req.ple_history_stale = false;
                } else {
                    req.ple_history_stale = true;
                }
            }
        }

        if (!exec_status.ok()) {
            const std::string message = "mtp prefill failed: " + exec_status.message();
            for (std::size_t k = items.size(); k-- > 0u;) {
                const std::size_t idx = items[k].pending_idx;
                ServeEvent error;
                error.kind = ServeEvent::Kind::Error;
                error.request_id = mtp.pending_prefill[idx]->external_id;
                error.message = message;
                push_event(events, std::move(error));
                push_terminal(mtp.pending_prefill[idx]->external_id);
                mtp_release_pending(mtp, idx);
            }
            return;
        }

        const uint32_t total_concurrent =
            static_cast<uint32_t>(mtp.active.size() + mtp.pending_prefill.size());
        const bool ar_regime = mtp_in_ar_regime(total_concurrent);

        const bool has_prefix = state.prefix_cache_.has_value();
        const bool radix_prefix =
            has_prefix && state.prefix_cache_->strategy() == runtime::PrefixCacheStrategy::Radix;
        std::vector<std::size_t> finished_pending_indices;
        for (const PrefillItem& item : items) {
            MtpPendingPrefill& req = *mtp.pending_prefill[item.pending_idx];
            auto& drafter = *mtp.batch.drafters[req.drafter_slot];
            const uint32_t prompt_len = static_cast<uint32_t>(req.input_tokens.size());
            req.processed_tokens = item.prompt_end;
            req.prefill_ms += chunk_ms;
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                          chunk_done - req.prefill_started)
                                          .count();
            mtp_prefill_progress(&req.log, item.prompt_end, elapsed_ms);
            const bool is_mm_req = req.mm_payload != nullptr;
            const bool will_save = has_prefix && !is_mm_req && req.should_save(item.prompt_end, drafter);
            const bool skip_draft_warmup =
                is_mm_req ||
                ((ar_regime || drafter.needs_block_align) &&
                 drafter.window_tokens != 0u && drafter.ring_pages != 0u);

            if (!item.final_chunk) {
                if (skip_draft_warmup) {
                    if (drafter.kv_valid_from < item.prompt_end) {
                        drafter.kv_valid_from = item.prompt_end;
                        drafter.needs_block_align = true;
                    }
                    drafter.sink_valid = false;
                } else {
                    const bool before_suffix = will_save && radix_prefix;
                    const uint32_t build_end = before_suffix ? item.prompt_end - 1u : item.prompt_end;
                    const uint32_t horizon = has_prefix
                        ? req.warmup_horizon(item.prompt_end, prompt_len, will_save, before_suffix)
                        : prompt_len;
                    const shelf::Status warmup_st =
                        shelf::runtime::mtp::mtp_warmup_draft_from_hidden(
                            drafter, target.normed_token_hidden, item.row_begin,
                            req.input_tokens.data(), item.prompt_begin, build_end,
                            horizon, state.stream());
                    if (!warmup_st.ok()) {
                        ServeEvent error;
                        error.kind = ServeEvent::Kind::Error;
                        error.request_id = req.external_id;
                        error.message = "mtp prefill warmup failed: " + warmup_st.message();
                        push_event(events, std::move(error));
                        push_terminal(req.external_id);
                        finished_pending_indices.push_back(item.pending_idx);
                        continue;
                    }
                    if (before_suffix) {
                        const uint32_t last_row = item.prompt_end - 1u;
                        const shelf::Status cache_st = shelf::runtime::mtp::mtp_cache_target_hidden(
                            drafter, target, item.row_begin + (last_row - item.prompt_begin),
                            1u, 0u, state.stream());
                        if (!cache_st.ok()) {
                            ServeEvent error;
                            error.kind = ServeEvent::Kind::Error;
                            error.request_id = req.external_id;
                            error.message = "mtp prefill boundary hidden cache failed: " +
                                            cache_st.message();
                            push_event(events, std::move(error));
                            push_terminal(req.external_id);
                            finished_pending_indices.push_back(item.pending_idx);
                            continue;
                        }
                        drafter.last_tokens.assign(1u, req.input_tokens[last_row]);
                        drafter.last_position = last_row;
                        drafter.last_hidden_offset = 0u;
                    }
                    if (will_save) {
                        (void)mtp_save_boundary(req, drafter, item.prompt_end, state.stream());
                    }
                    if (before_suffix) {
                        const shelf::Status tail_st =
                            shelf::runtime::mtp::mtp_warmup_draft_from_hidden(
                                drafter, target.normed_token_hidden,
                                item.row_begin + (item.prompt_end - 1u - item.prompt_begin),
                                req.input_tokens.data(), item.prompt_end - 1u, item.prompt_end,
                                std::min(prompt_len, item.prompt_end + 1u), state.stream());
                        if (!tail_st.ok()) {
                            ServeEvent error;
                            error.kind = ServeEvent::Kind::Error;
                            error.request_id = req.external_id;
                            error.message = "mtp prefill boundary followup failed: " +
                                            tail_st.message();
                            push_event(events, std::move(error));
                            push_terminal(req.external_id);
                            finished_pending_indices.push_back(item.pending_idx);
                            continue;
                        }
                    }
                }
                continue;
            }

            const int32_t pending_token = sampled_ptr[item.output_idx];
            drafter.sample_index += 1u;
            const uint32_t last_row = item.prompt_end - 1u;
            const shelf::Status cache_st = shelf::runtime::mtp::mtp_cache_target_hidden(
                drafter, target, item.row_begin + (last_row - item.prompt_begin),
                1u, 0u, state.stream());
            if (!cache_st.ok()) {
                ServeEvent error;
                error.kind = ServeEvent::Kind::Error;
                error.request_id = req.external_id;
                error.message = "mtp prefill hidden cache failed: " + cache_st.message();
                push_event(events, std::move(error));
                push_terminal(req.external_id);
                finished_pending_indices.push_back(item.pending_idx);
                continue;
            }
            drafter.last_tokens.assign(1u, req.input_tokens[last_row]);
            drafter.last_position = last_row;
            drafter.last_hidden_offset = 0u;
            const uint32_t build_end =
                (item.prompt_end - item.prompt_begin) > 1u ? last_row : item.prompt_begin;
            bool final_warmed = false;
            if (will_save && !skip_draft_warmup) {
                if (build_end > item.prompt_begin) {
                    const shelf::Status warmup_st =
                        shelf::runtime::mtp::mtp_warmup_draft_from_hidden(
                            drafter, target.normed_token_hidden, item.row_begin,
                            req.input_tokens.data(), item.prompt_begin, build_end,
                            prompt_len, state.stream());
                    if (!warmup_st.ok()) {
                        ServeEvent error;
                        error.kind = ServeEvent::Kind::Error;
                        error.request_id = req.external_id;
                        error.message = "mtp prefill final warmup failed: " + warmup_st.message();
                        push_event(events, std::move(error));
                        push_terminal(req.external_id);
                        finished_pending_indices.push_back(item.pending_idx);
                        continue;
                    }
                }
                (void)mtp_save_boundary(req, drafter, prompt_len, state.stream());
                final_warmed = true;
            }

            auto admitted = std::make_unique<MtpRequest>();
            admitted->external_id = req.external_id;
            admitted->sequence = std::move(req.sequence);
            admitted->drafter_slot = req.drafter_slot;
            admitted->pending_token = pending_token;
            admitted->max_new_tokens = req.max_new_tokens;
            admitted->restored_tokens = req.restored_tokens;
            admitted->restore_tier = req.restore_tier;
            admitted->prompt_tokens = req.input_tokens.size();
            admitted->input_tokens = std::move(req.input_tokens);
            admitted->generated = 1u;
            admitted->generated_ids.push_back(pending_token);
            admitted->timing = req.timing;
            admitted->prefill_ms = req.prefill_ms;
            admitted->thinking = req.thinking;
            if (admitted->thinking.close_token >= 0 && pending_token == admitted->thinking.close_token) {
                admitted->thinking_closed = true;
            }
            admitted->base_sampling = req.base_sampling;
            admitted->post_thinking = req.post_thinking;
            admitted->post_thinking.ingest_token(pending_token);
            if (shelf::runtime::ja_langmix_guard_enabled()) {
                admitted->langmix = std::move(req.langmix);
                admitted->langmix.ingest_token(pending_token);
                admitted->base_sampling.langmix_guard_flags = admitted->langmix.active_flags();
            }
            drafter.sampling = admitted->post_thinking.resolve(admitted->base_sampling);
            admitted->stochastic = drafter.sampling.temperature != 0.0f;
            admitted->ignore_eos = req.ignore_eos;
            admitted->admit_order = ++mtp.next_admit_order;
            timing_first_token(admitted->timing);
            push_token(events, admitted->external_id, pending_token);

            const bool stop = !admitted->ignore_eos && shelf::scheduling::is_stop_token(
                state.model().runtime_info().stop_tokens, pending_token);
            if (stop || admitted->generated >= admitted->max_new_tokens) {
                mtp_emit_done(events, *admitted, stop ? "stop" : "length");
                if (tp != nullptr) (void)tp->on_sequence_released(*admitted->sequence);
                (void)shelf::state::release_paged_sequence_state(*admitted->sequence,
                                                                 state.stream());
                mtp.free_slots.push_back(admitted->drafter_slot);
            } else {
                if (state.config_.ngram.enabled) {
                    admitted->ngram = std::move(req.ngram);
                    admitted->ngram.configure(state.config_.ngram);
                    admitted->ngram.ingest_prompt_prefix(admitted->input_tokens);
                    admitted->ngram.ingest_timed(pending_token);
                }
                if (skip_draft_warmup) {
                    if (drafter.kv_valid_from < prompt_len) {
                        drafter.kv_valid_from = prompt_len;
                        drafter.needs_block_align = true;
                    }
                    drafter.sink_valid = false;
                } else if (!final_warmed && build_end > item.prompt_begin) {
                    MtpDeferredWarmup w;
                    w.external_id = admitted->external_id;
                    w.drafter_slot = admitted->drafter_slot;
                    w.target_row_begin = item.row_begin;
                    w.prompt_begin = item.prompt_begin;
                    w.prompt_end = build_end;
                    w.prompt_count = prompt_len;
                    mtp.deferred_warmups.push_back(w);
                }
                if (has_prefix && !is_mm_req) {
                    auto capture = state.prefix_cache_->begin_capture(
                        *admitted->sequence, state.stream());
                    if (capture.ok()) admitted->prefix_capture = capture.value();
                }
                mtp.active.push_back(std::move(admitted));
            }
            finished_pending_indices.push_back(item.pending_idx);
        }

        std::sort(finished_pending_indices.begin(), finished_pending_indices.end());
        for (std::size_t k = finished_pending_indices.size(); k-- > 0u;) {
            const std::size_t idx = finished_pending_indices[k];
            if (mtp.pending_prefill[idx]->sequence != nullptr) {
                mtp_release_pending(mtp, idx);
            } else {
                mtp.pending_prefill.erase(
                    mtp.pending_prefill.begin() + static_cast<std::ptrdiff_t>(idx));
            }
        }
        if (state.config_.prefill_decode_interval != 0u) {
            mtp.prefill_chunks_since_decode = std::min(
                state.config_.prefill_decode_interval,
                mtp.prefill_chunks_since_decode + static_cast<uint32_t>(items.size()));
        }
    }

    void mtp_log_batch_summary() const {
        if (state.executor().mcu_mtp_runtime != nullptr ||
            mtp.mcu_auto_rounds > 0u || mtp.mcu_verify_rounds > 0u) {
            fprintf(stderr,
                    "MTP_BATCH rounds=%llu accepted=%llu emitted=%llu chunks=%llu "
                    "draft_forwards=%llu max_draft_per_round=%u max_verify_per_round=%u "
                    "max_active=%u round_ms=%.3f shared_draft=%u "
                    "serve_mcu_mtp_rounds=%llu serve_mcu_mtp_tokens=%llu "
                    "serve_mcu_mtp_verify_rounds=%llu serve_mcu_ngram_replace=%llu "
                    "serve_mcu_ngram_extend=%llu serve_mcu_ngram_full_skip=%llu\n",
                    static_cast<unsigned long long>(mtp.rounds),
                    static_cast<unsigned long long>(mtp.accepted_drafts),
                    static_cast<unsigned long long>(mtp.emitted_tokens),
                    static_cast<unsigned long long>(mtp.verify_chunks),
                    static_cast<unsigned long long>(mtp.draft_forwards),
                    mtp.max_draft_forwards_per_round,
                    mtp.max_verify_chunks_per_round,
                    mtp.max_active_requests,
                    mtp.rounds > 0u ? mtp.round_ms / static_cast<double>(mtp.rounds) : 0.0,
                    static_cast<unsigned>(mtp.batch.shared_draft != nullptr),
                    static_cast<unsigned long long>(mtp.mcu_auto_rounds),
                    static_cast<unsigned long long>(mtp.mcu_auto_tokens),
                    static_cast<unsigned long long>(mtp.mcu_verify_rounds),
                    static_cast<unsigned long long>(mtp.mcu_ngram_replace_hits),
                    static_cast<unsigned long long>(mtp.mcu_ngram_extend_hits),
                    static_cast<unsigned long long>(mtp.mcu_ngram_full_skip_hits));
        } else {
            fprintf(stderr,
                    "MTP_BATCH rounds=%llu accepted=%llu emitted=%llu chunks=%llu "
                    "draft_forwards=%llu max_draft_per_round=%u max_verify_per_round=%u "
                    "max_active=%u round_ms=%.3f shared_draft=%u\n",
                    static_cast<unsigned long long>(mtp.rounds),
                    static_cast<unsigned long long>(mtp.accepted_drafts),
                    static_cast<unsigned long long>(mtp.emitted_tokens),
                    static_cast<unsigned long long>(mtp.verify_chunks),
                    static_cast<unsigned long long>(mtp.draft_forwards),
                    mtp.max_draft_forwards_per_round,
                    mtp.max_verify_chunks_per_round,
                    mtp.max_active_requests,
                    mtp.rounds > 0u ? mtp.round_ms / static_cast<double>(mtp.rounds) : 0.0,
                    static_cast<unsigned>(mtp.batch.shared_draft != nullptr));
        }
    }

    bool stop_mcu_mtp(std::vector<ServeEvent>& events) {
        return check_mcu_stop(state.executor().release_resident_mcu_mtp(), events);
    }

    bool check_mcu_stop(const Status& stopped, std::vector<ServeEvent>& events) {
        if (stopped.ok()) return true;
        exit_requested = true;
        auto fail = [&](int64_t id) {
            ServeEvent error;
            error.kind = ServeEvent::Kind::Error;
            error.request_id = id;
            error.message = "MCU MTP shutdown failed: " + stopped.message();
            push_event(events, std::move(error));
            push_terminal(id);
        };
        for (auto& req : mtp.active) {
            req->sequence->mark_poisoned();
            fail(req->external_id);
        }
        for (auto& req : mtp.active) mtp.quarantined.push_back(std::move(req));
        mtp.active.clear();
        mtp.deferred_warmups.clear();
        while (!mtp.pending_prefill.empty()) {
            fail(mtp.pending_prefill.front()->external_id);
            mtp_release_pending(mtp, 0u);
        }
        return false;
    }

    bool try_mtp_c1_mcu_step(std::vector<ServeEvent>& events) {
        auto& target = state.executor();
        if (mtp.batch.ranks.size() != 1u) return false;
        if (mtp.active.size() != 1u || !mtp.pending_prefill.empty() || !inflight.empty()) {
            return false;
        }
        if (state.tp_coordinator_ != nullptr || state.config_.tp != 1u) {
            return false;
        }
        MtpRequest& request = *mtp.active[0];
        if (request.generated >= request.max_new_tokens) return false;
        if (request.sequence->mrope_delta != 0 || request.sequence->has_multimodal) return false;
        auto& drafter = *mtp.batch.drafters[request.drafter_slot];
        if (drafter.sequence != nullptr &&
            (drafter.sequence->mrope_delta != 0 || drafter.sequence->has_multimodal)) {
            return false;
        }
        const bool full_vocab_stoch =
            drafter.sampling.temperature > 0.0f &&
            (drafter.sampling.top_k == 0u || drafter.sampling.top_k > 128u);
        const bool sampling_ok =
            std::isfinite(drafter.sampling.temperature) && drafter.sampling.temperature >= 0.0f &&
            std::isfinite(drafter.sampling.top_p) && drafter.sampling.top_p > 0.0f &&
            drafter.sampling.top_p <= 1.0f &&
            std::isfinite(drafter.sampling.min_p) && drafter.sampling.min_p >= 0.0f &&
            drafter.sampling.min_p <= 1.0f &&
            std::isfinite(drafter.sampling.presence_penalty) &&
            drafter.sampling.presence_penalty >= shelf::scheduling::kMinPresencePenalty &&
            drafter.sampling.presence_penalty <= shelf::scheduling::kMaxPresencePenalty &&
            (!full_vocab_stoch ||
             (drafter.sampling.top_p >= 0.05f && drafter.sampling.min_p <= 0.5f)) &&
            (drafter.sampling.temperature == 0.0f ||
             target.config.set_mcu_mtp_sampling_override != nullptr);
        if (!drafter.initialized || drafter.needs_block_align || drafter.serial_verify ||
            drafter.constrained_sampling != nullptr || !drafter.peers.empty() ||
            !drafter.extra_ranks.empty() || drafter.tp_hook != nullptr ||
            drafter.sequence == nullptr || !drafter.sequence->is_usable() ||
            !request.sequence->is_usable() ||
            drafter.last_hidden_offset != 0u ||
            !sampling_ok ||
            drafter.sampling.langmix_guard_flags != 0u ||
            shelf::runtime::ja_langmix_guard_enabled() ||
            shelf::runtime::logit_bias_enabled()) {
            return false;
        }
        const uint32_t eff_budget = mtp_effective_verify_budget();
        mtp.batch.verify_row_budget = eff_budget;
        const uint32_t base_drafts = mtp.drafts;
        if ((eff_budget != 0u && eff_budget <= base_drafts) ||
            base_drafts == 0u || base_drafts != drafter.num_drafts ||
            drafter.num_drafts < 1u || drafter.num_drafts > 4u) {
            return false;
        }
        const uint32_t mcu_mode = serve_mcu_mtp_mode();
        const auto c1_policy = shelf::runtime::gpu_mcu::resolve_mcu_mtp_c1_auto_policy(
            base_drafts, !mtp.c1_auto_candidate, mcu_mode,
            shelf::runtime::gpu_mcu::read_mcu_mtp_dyn_k_env(), eff_budget);
        const uint32_t c1_drafts = c1_policy.drafts;
        const uint32_t remaining = request.max_new_tokens - request.generated;
        const uint32_t pos = request.sequence->position;
        const uint32_t room = pos < drafter.max_seq_len ? drafter.max_seq_len - pos : 0u;
        if (room < 2u) return false;
        const bool stop_pending = !request.ignore_eos &&
            shelf::scheduling::is_stop_token(state.model().runtime_info().stop_tokens,
                                             request.pending_token);
        if (stop_pending) return false;

        uint32_t step_remaining = std::min(remaining, room);
        int32_t thinking_stop_token = -1;
        if (!request.thinking_closed && runtime::thinking_budget_enabled(request.thinking)) {
            const bool in_soft_close =
                !request.thinking.soft_close_tokens.empty() &&
                request.soft_close_index > 0u;
            if (in_soft_close || request.generated >= request.thinking.tokens) {
                return false;
            }
            const uint32_t allowance = request.thinking.tokens - request.generated;
            if (allowance < std::max<uint32_t>(3u, c1_drafts + 1u)) return false;
            if (request.pending_token == request.thinking.close_token) return false;
            step_remaining = std::min(step_remaining, allowance);
            thinking_stop_token = request.thinking.close_token;
        }
        const int32_t post_stop_token = request.post_thinking.stop_after_token();
        if (post_stop_token >= 0 && request.pending_token == post_stop_token) return false;
        const bool has_extra_spec_state =
            target.qsa_state_pool != nullptr || target.ple_conv_state_pool != nullptr;
        if (request.prefix_capture != 0u && state.config_.page_tokens != 0u) {
            const uint32_t pt = state.config_.page_tokens;
            if (request.ignore_eos) {
                const uint32_t prompt_end = static_cast<uint32_t>(request.prompt_tokens);
                const uint32_t end_pos = prompt_end + request.max_new_tokens - 1u;
                const uint32_t final_boundary = (end_pos / pt) * pt;
                if (final_boundary > prompt_end && pos < final_boundary) {
                    const uint32_t backup_boundary =
                        final_boundary > prompt_end + pt ? final_boundary - pt : 0u;
                    const uint32_t target_boundary =
                        (request.tail_position == 0u && backup_boundary > prompt_end &&
                         pos < backup_boundary)
                            ? backup_boundary
                            : final_boundary;
                    step_remaining = std::min(step_remaining, target_boundary - pos);
                }
            } else if (has_extra_spec_state && request.tail_position == 0u) {
                const uint32_t to_boundary = pt - (pos % pt);
                step_remaining = std::min(step_remaining, to_boundary);
            }
        }
        if (step_remaining < 2u) return false;

        auto fail_request = [&](const std::string& message) {
            if (!stop_mcu_mtp(events)) return;
            ServeEvent error;
            error.kind = ServeEvent::Kind::Error;
            error.request_id = request.external_id;
            error.message = message;
            push_event(events, std::move(error));
            push_terminal(request.external_id);
            mtp_release(mtp, 0u);
        };

        auto finish_c1_step = [&](const int32_t* emitted_ptr, uint32_t emitted_count,
                                  int32_t next_pending, uint32_t d_rounds,
                                  uint32_t d_accepted, uint32_t d_proposed,
                                  double d_round_ms, uint32_t d_draft_forwards) {
            mtp.rounds += d_rounds;
            mtp.lane_rounds += d_rounds;
            mtp.round_ms += d_round_ms;
            mtp.verify_chunks += d_rounds;
            mtp.draft_forwards += d_draft_forwards;
            if (d_draft_forwards > mtp.max_draft_forwards_per_round) {
                mtp.max_draft_forwards_per_round = d_draft_forwards;
            }
            if (1u > mtp.max_verify_chunks_per_round) mtp.max_verify_chunks_per_round = 1u;
            if (1u > mtp.max_active_requests) mtp.max_active_requests = 1u;
            for (uint32_t t = 0u; t < emitted_count; ++t) {
                int32_t token = emitted_ptr[t];
                if (request.thinking.tokens != 0u && !request.thinking_closed) {
                    token = runtime::enforce_thinking_budget(request.thinking, request.thinking_closed,
                                                            request.soft_close_index, request.generated, token);
                }
                request.pending_token = token;
                push_token(events, request.external_id, token);
                request.generated_ids.push_back(token);
                if (state.config_.ngram.enabled) {
                    request.ngram.ingest_timed(token);
                }
                request.post_thinking.ingest_token(token);
                request.generated += 1u;
            }
            if (emitted_count == 0u) {
                request.pending_token = next_pending;
            }
            const scheduling::SamplingConfig next_sampling =
                request.post_thinking.resolve(request.base_sampling);
            drafter.sampling = next_sampling;
            request.stochastic = next_sampling.temperature != 0.0f;
            if (d_rounds > 0u) {
                request.budget_state.observe_round(d_accepted, d_proposed);
            }
            mtp.proposed_drafts += d_proposed;
            mtp.accepted_drafts += d_accepted;
            mtp.emitted_tokens += emitted_count;
            if (request.prefix_capture != 0u && state.config_.page_tokens != 0u) {
                const uint32_t pt = state.config_.page_tokens;
                const uint32_t pos_after = request.sequence->position;
                if (pos_after > request.prompt_tokens && pos_after % pt == 0u) {
                    MtpBoundaryContext bc{this_controller, &request};
                    mtp_capture_target_boundary(&bc, pos_after);
                }
            }
            log_decode_interval(request.external_id, request.timing, request.generated);
            const bool length_done = request.generated >= request.max_new_tokens;
            const bool stop = !request.ignore_eos && shelf::scheduling::is_stop_token(
                state.model().runtime_info().stop_tokens, request.pending_token);
            if (stop || length_done) {
                if (!stop_mcu_mtp(events)) return;
                mtp_emit_done(events, request, stop ? "stop" : "length");
                request.max_new_tokens = request.generated;
                mtp_release(mtp, 0u);
                if (mtp.active.empty() && mtp.pending_prefill.empty() && !exit_requested) {
                    mtp_log_batch_summary();
                }
            }
        };

        if (mcu_mode == 2u) {
            if (state.config_.ngram.enabled) {
                const uint32_t long_min_match = std::max<uint32_t>(
                    request.ngram.config().min_match, request.stochastic ? 10u : 8u);
                const uint32_t long_min_avail = std::max<uint32_t>(5u, c1_drafts + 2u);
                if (request.ngram.peek_long_copy_ready(long_min_match, long_min_avail)) {
                    return false;
                }
            }
            if (!target.is_resident_mcu_mtp_active() && step_remaining < 12u) {
                return false;
            }
            if (step_remaining >= std::max<uint32_t>(3u, c1_drafts + 1u) &&
                c1_drafts >= 2u && c1_drafts <= 4u) {
                const uint32_t auto_rounds_before = drafter.timing.mcu_auto_rounds;
                const uint32_t ngram_rep_before = drafter.timing.mcu_ngram_replace_hits;
                const uint32_t ngram_ext_before = drafter.timing.mcu_ngram_extend_hits;
                const uint32_t ngram_full_before = drafter.timing.mcu_ngram_full_skip_hits;
                const uint32_t rounds_before = drafter.timing.rounds;
                const uint32_t accepted_before = drafter.timing.accepted_drafts;
                const uint32_t verify_rows_before = drafter.timing.verify_rows;
                const double round_ms_before = drafter.timing.round_ms;
                const std::size_t gen_prefix_len =
                    request.generated_ids.size() > 1u ? (request.generated_ids.size() - 1u) : 0u;
                const std::span<const int32_t> prompt_span(request.input_tokens);
                const std::span<const int32_t> gen_suffix_span(
                    request.generated_ids.data(), gen_prefix_len);
                shelf::Result<shelf::runtime::mtp::MtpAutonomousOutput> auto_res =
                    shelf::runtime::mtp::MtpAutonomousOutput{};
                {
                    ScopedMcuStopTokensGuard stop_guard(
                        target.config.stop_tokens, request.ignore_eos,
                        thinking_stop_token, post_stop_token);
                    if (!stop_guard.ok) return false;
                    ScopedBatchRank0Borrow borrow(drafter, mtp.batch.ranks.front(),
                                                  mtp.c1_commit_request, request.generated_ids);
                    ScopedMcuMtpBurstGuard burst_guard(target, serve_mcu_mtp_burst_rounds());
                    ScopedMcuMtpServeSamplingGuard sampling_guard(target, drafter, true, true);
                    auto_res = shelf::runtime::mtp::mtp_spec_step_autonomous(
                        drafter, target, *request.sequence, request.pending_token,
                        step_remaining, -1, prompt_span, state.config_.ngram.enabled,
                        gen_suffix_span, c1_drafts, c1_policy.dyn_k, eff_budget);
                }
                if (!auto_res.ok()) {
                    fail_request("mtp c1 mcu autonomous step failed: " +
                                 auto_res.status().message());
                    return true;
                }
                auto auto_out = auto_res.release();
                if (auto_out.executed) {
                    const uint32_t d_auto_rounds =
                        drafter.timing.mcu_auto_rounds - auto_rounds_before;
                    const uint32_t d_ngram_rep =
                        drafter.timing.mcu_ngram_replace_hits - ngram_rep_before;
                    const uint32_t d_ngram_ext =
                        drafter.timing.mcu_ngram_extend_hits - ngram_ext_before;
                    const uint32_t d_ngram_full =
                        drafter.timing.mcu_ngram_full_skip_hits - ngram_full_before;
                    const uint32_t d_rounds = drafter.timing.rounds - rounds_before;
                    const uint32_t d_accepted = drafter.timing.accepted_drafts - accepted_before;
                    const uint32_t d_verify_rows = drafter.timing.verify_rows - verify_rows_before;
                    const double d_round_ms = drafter.timing.round_ms - round_ms_before;
                    const uint32_t d_proposed =
                        d_verify_rows >= d_rounds ? (d_verify_rows - d_rounds) : 0u;
                    request.ngram.advance_cooldown(d_auto_rounds);
                    mtp.mcu_auto_rounds += d_auto_rounds;
                    mtp.mcu_auto_tokens += static_cast<uint64_t>(auto_out.emitted.size());
                    mtp.mcu_ngram_replace_hits += d_ngram_rep;
                    mtp.mcu_ngram_extend_hits += d_ngram_ext;
                    mtp.mcu_ngram_full_skip_hits += d_ngram_full;
                    finish_c1_step(auto_out.emitted.data(),
                                   static_cast<uint32_t>(auto_out.emitted.size()),
                                   auto_out.pending_token, d_rounds, d_accepted, d_proposed,
                                   d_round_ms, 0u);
                    return true;
                }
            }
            return false;
        }
        if (mcu_mode != 1u || drafter.sampling.temperature != 0.0f) return false;

        const uint32_t verify_rounds_before = drafter.timing.mcu_verify_rounds;
        const uint32_t rounds_before = drafter.timing.rounds;
        const uint32_t accepted_before = drafter.timing.accepted_drafts;
        const uint32_t verify_rows_before = drafter.timing.verify_rows;
        const double round_ms_before = drafter.timing.round_ms;
        shelf::Result<shelf::runtime::mtp::MtpIterationOutput> step_res =
            shelf::runtime::mtp::MtpIterationOutput{};
        {
            ScopedMcuStopTokensGuard stop_guard(
                target.config.stop_tokens, request.ignore_eos, thinking_stop_token);
            if (!stop_guard.ok) return false;
            ScopedBatchRank0Borrow borrow(drafter, mtp.batch.ranks.front(),
                                          mtp.c1_commit_request, request.generated_ids);
            ScopedMcuMtpServeSamplingGuard sampling_guard(target, drafter, false, true);
            step_res = shelf::runtime::mtp::mtp_spec_step(
                drafter, target, *request.sequence, request.pending_token, step_remaining,
                nullptr, post_stop_token, nullptr);
        }
        if (!step_res.ok()) {
            fail_request("mtp c1 mcu step failed: " + step_res.status().message());
            return true;
        }
        const auto step_out = step_res.release();
        const uint32_t d_verify_rounds =
            drafter.timing.mcu_verify_rounds - verify_rounds_before;
        const uint32_t d_rounds = drafter.timing.rounds - rounds_before;
        const uint32_t d_accepted = drafter.timing.accepted_drafts - accepted_before;
        const uint32_t d_verify_rows = drafter.timing.verify_rows - verify_rows_before;
        const double d_round_ms = drafter.timing.round_ms - round_ms_before;
        const uint32_t d_proposed =
            d_verify_rows >= d_rounds ? (d_verify_rows - d_rounds) : 0u;
        mtp.mcu_verify_rounds += d_verify_rounds;
        finish_c1_step(step_out.emitted.data(), step_out.emitted_count,
                       step_out.pending_token, d_rounds, d_accepted, d_proposed,
                       d_round_ms, d_proposed);
        return true;
    }

    void mtp_step(std::vector<ServeEvent>& events) {
        if (mtp.active.empty()) return;
        if (state.executor().mcu_mtp_runtime != nullptr) {
            if (mtp.active.size() == 1u && !check_mcu_stop(mtp.batch.pause_batch(), events)) return;
            if (try_mtp_c1_mcu_step(events) || !stop_mcu_mtp(events)) return;
        }
        std::vector<shelf::runtime::mtp::MtpSpecBatchSlot> slots;
        std::vector<std::size_t> indices;
        std::vector<uint64_t> ngram_hits_before;
        std::vector<runtime::SpecBudgetSession> budget_sessions;
        slots.reserve(mtp.active.size());
        indices.reserve(mtp.active.size());
        ngram_hits_before.reserve(mtp.active.size());
        budget_sessions.reserve(mtp.active.size());
        const bool has_extra_spec_state =
            state.executor().qsa_state_pool != nullptr ||
            state.executor().ple_conv_state_pool != nullptr;
        const uint32_t eff_budget = mtp_effective_verify_budget();
        mtp.batch.verify_row_budget = eff_budget;
        const uint32_t base_drafts = mtp.drafts;
        for (std::size_t i = 0u; i < mtp.active.size(); ++i) {
            MtpRequest& request = *mtp.active[i];
            if (request.generated >= request.max_new_tokens) continue;
            shelf::runtime::mtp::MtpSpecBatchSlot slot;
            slot.drafter = mtp.batch.drafters[request.drafter_slot].get();
            slot.drafter->presence_tokens = request.generated_ids.data();
            slot.drafter->presence_token_count =
                static_cast<uint32_t>(request.generated_ids.size());
            slot.sequence = request.sequence.get();
            slot.pending_token = request.pending_token;
            slot.use_slot_drafts = true;
            slot.remaining_tokens = request.max_new_tokens - request.generated;
            uint32_t desired_k = base_drafts;
            if (!request.thinking_closed && runtime::thinking_budget_enabled(request.thinking)) {
                const bool in_soft_close =
                    !request.thinking.soft_close_tokens.empty() &&
                    request.soft_close_index > 0u;
                if (in_soft_close || request.generated >= request.thinking.tokens) {
                    slot.remaining_tokens = 1u;
                    desired_k = 0u;
                } else {
                    const uint32_t allowance = request.thinking.tokens - request.generated;
                    slot.remaining_tokens = std::min(slot.remaining_tokens, allowance);
                }
            }
            slot.page_tokens = 0u;
            const uint32_t pos = slot.sequence->position;
            const uint32_t room = pos < slot.drafter->max_seq_len
                ? slot.drafter->max_seq_len - pos
                : 0u;
            desired_k = std::min(desired_k, slot.remaining_tokens > 1u ? slot.remaining_tokens - 1u : 0u);
            if (room < 2u) desired_k = 0u;
            else desired_k = std::min(desired_k, room - 1u);
            if (request.prefix_capture != 0u && state.config_.page_tokens != 0u) {
                const uint32_t pt = state.config_.page_tokens;
                if (request.ignore_eos) {
                    const uint32_t prompt_end = static_cast<uint32_t>(request.prompt_tokens);
                    const uint32_t end_pos = prompt_end + request.max_new_tokens - 1u;
                    const uint32_t final_boundary = (end_pos / pt) * pt;
                    if (final_boundary > prompt_end && pos < final_boundary &&
                        pos + desired_k + 1u > final_boundary) {
                        const uint32_t to_boundary = final_boundary - pos;
                        if (to_boundary > 1u) {
                            desired_k = std::min(desired_k, to_boundary - 1u);
                        }
                    }
                } else if (has_extra_spec_state && request.tail_position == 0u) {
                    const uint32_t to_boundary = pt - pos % pt;
                    if (to_boundary > 1u) {
                        desired_k = std::min(desired_k, to_boundary - 1u);
                    }
                }
            }
            const bool stop_pending = !request.ignore_eos &&
                shelf::scheduling::is_stop_token(state.model().runtime_info().stop_tokens,
                                                 slot.pending_token);
            if (stop_pending) desired_k = 0u;
            runtime::SpecBudgetSession bs{};
            bs.desired_k = desired_k;
            bs.min_useful_k = 1u;
            bs.acc_ema = request.budget_state.acc_ema;
            bs.has_acc_sample = request.budget_state.spec_rounds > 0u;
            bs.was_active = request.budget_state.was_active;
            bs.active_streak = request.budget_state.active_streak;
            bs.idle_streak = request.budget_state.idle_streak;
            bs.eligible = desired_k > 0u &&
                shelf::runtime::mtp::mtp_drafter_can_draft_now(*slot.drafter);
            bs.order_key = request.admit_order;
            budget_sessions.push_back(bs);
            slot.num_drafts = desired_k;
            slot.ignore_eos = request.ignore_eos;
            slot.stop_after_token = request.post_thinking.stop_after_token();
            slots.push_back(slot);
            indices.push_back(i);
        }
        if (slots.empty()) {
            for (std::size_t i = mtp.active.size(); i-- > 0u;) {
                mtp_emit_done(events, *mtp.active[i], "length");
                mtp_release(mtp, i);
            }
            return;
        }
        if (eff_budget != 0u) {
            std::vector<uint32_t> allocated(slots.size(), 0u);
            runtime::SpecBudgetConfig bcfg{};
            bcfg.verify_row_budget = eff_budget;
            bcfg.policy = mtp.spec_budget_policy;
            bcfg.engine = runtime::SpecEngineKind::Mtp;
            bcfg.auto_ar_fallback = mtp_auto_ar_fallback_active();
            (void)runtime::allocate_spec_draft_budget(budget_sessions, bcfg, allocated);
            for (std::size_t j = 0u; j < slots.size(); ++j) {
                slots[j].num_drafts = allocated[j];
            }
        }
        for (std::size_t j = 0u; j < slots.size(); ++j) {
            MtpRequest& request = *mtp.active[indices[j]];
            if (state.config_.ngram.enabled && slots[j].num_drafts > 0u) {
                slots[j].matcher = &request.ngram;
            }
            ngram_hits_before.push_back(
                slots[j].matcher != nullptr ? slots[j].matcher->stats().hits : 0u);
        }
        std::vector<MtpBoundaryContext> boundary_contexts(slots.size());
        for (std::size_t j = 0u; j < slots.size(); ++j) {
            MtpRequest& request = *mtp.active[indices[j]];
            if (request.prefix_capture == 0u || state.config_.page_tokens == 0u) continue;
            const uint32_t pt = state.config_.page_tokens;
            slots[j].capture_page_tokens = pt;
            if (request.ignore_eos) {
                const uint32_t prompt_end = static_cast<uint32_t>(request.prompt_tokens);
                const uint32_t end_pos = prompt_end + request.max_new_tokens - 1u;
                const uint32_t final_boundary = (end_pos / pt) * pt;
                if (final_boundary <= prompt_end) continue;
                const uint32_t pos = request.sequence->position;
                const uint32_t max_end = pos + slots[j].num_drafts + 1u;
                const uint32_t backup_boundary =
                    final_boundary > prompt_end + pt ? final_boundary - pt : 0u;
                const bool near_final = pos < final_boundary && max_end >= final_boundary;
                const bool near_backup = request.tail_position == 0u &&
                    backup_boundary > prompt_end && pos < backup_boundary &&
                    max_end >= backup_boundary;
                if (!near_final && !near_backup) continue;
            }
            boundary_contexts[j].controller = this_controller;
            boundary_contexts[j].request = &request;
            slots[j].capture_target_context = &boundary_contexts[j];
            slots[j].capture_target_boundary = mtp_capture_target_boundary;
        }
        if (mtp.batch.batch_backend) {
            mtp.batch.keep_batch_resident = inflight.empty() && mtp.pending_prefill.empty() &&
                mtp.deferred_warmups.empty();
        }
        std::vector<uint32_t> batch_ng_rep_before(slots.size(), 0u);
        std::vector<uint32_t> batch_ng_ext_before(slots.size(), 0u);
        std::vector<uint32_t> batch_ng_full_before(slots.size(), 0u);
        for (std::size_t j = 0u; j < slots.size(); ++j) {
            batch_ng_rep_before[j] = slots[j].drafter->timing.mcu_ngram_replace_hits;
            batch_ng_ext_before[j] = slots[j].drafter->timing.mcu_ngram_extend_hits;
            batch_ng_full_before[j] = slots[j].drafter->timing.mcu_ngram_full_skip_hits;
        }
        auto stepped = shelf::runtime::mtp::mtp_spec_step_batch(mtp.batch, slots);
        if (!stepped.ok()) {
            if (!check_mcu_stop(mtp.batch.pause_batch(), events)) return;
            const std::string message = "mtp batch step failed: " + stepped.status().message();
            for (std::size_t i = 0u; i < mtp.active.size(); ++i) {
                ServeEvent error;
                error.kind = ServeEvent::Kind::Error;
                error.request_id = mtp.active[i]->external_id;
                error.message = message;
                push_event(events, std::move(error));
                push_terminal(mtp.active[i]->external_id);
            }
            for (std::size_t i = mtp.active.size(); i-- > 0u;) mtp_release(mtp, i);
            return;
        }
        const auto& result = stepped.value();
        for (std::size_t j = 0u; j < slots.size(); ++j) {
            const auto& tm = slots[j].drafter->timing;
            mtp.mcu_ngram_replace_hits += tm.mcu_ngram_replace_hits - batch_ng_rep_before[j];
            mtp.mcu_ngram_extend_hits += tm.mcu_ngram_extend_hits - batch_ng_ext_before[j];
            mtp.mcu_ngram_full_skip_hits += tm.mcu_ngram_full_skip_hits - batch_ng_full_before[j];
        }
        mtp.rounds += result.rounds;
        mtp.lane_rounds += static_cast<uint64_t>(slots.size()) * result.rounds;
        mtp.round_ms += result.round_ms;
        mtp.verify_chunks += result.verify_chunks;
        mtp.draft_forwards += result.draft_forwards;
        const uint32_t forwards = result.rounds > 1u
            ? result.draft_forwards / result.rounds : result.draft_forwards;
        const uint32_t verifies = result.rounds > 1u ? 1u : result.verify_chunks;
        mtp.max_draft_forwards_per_round = std::max(mtp.max_draft_forwards_per_round, forwards);
        mtp.max_verify_chunks_per_round = std::max(mtp.max_verify_chunks_per_round, verifies);
        if (static_cast<uint32_t>(slots.size()) > mtp.max_active_requests)
            mtp.max_active_requests = static_cast<uint32_t>(slots.size());
        std::vector<bool> finished(slots.size(), false);
        std::vector<const char*> reasons(slots.size(), "length");
        for (std::size_t j = 0u; j < slots.size(); ++j) {
            MtpRequest& request = *mtp.active[indices[j]];
            const auto& out = result.slots[j];
            if (slots[j].matcher != nullptr &&
                request.ngram.stats().hits != ngram_hits_before[j]) {
                request.ngram.record_outcome(out.num_accepted);
            }
            for (uint32_t t = 0u; t < out.emitted_count; ++t) {
                int32_t token = out.emitted[t];
                if (request.thinking.tokens != 0u && !request.thinking_closed) {
                    token = runtime::enforce_thinking_budget(request.thinking, request.thinking_closed,
                                                            request.soft_close_index, request.generated, token);
                }
                request.pending_token = token;
                push_token(events, request.external_id, token);
                request.generated_ids.push_back(token);
                if (state.config_.ngram.enabled) {
                    request.ngram.ingest_timed(token);
                }
                request.post_thinking.ingest_token(token);
                if (shelf::runtime::ja_langmix_guard_enabled()) {
                    request.langmix.ingest_token(token);
                }
                request.generated += 1u;
            }
            if (shelf::runtime::ja_langmix_guard_enabled()) {
                request.base_sampling.langmix_guard_flags = request.langmix.active_flags();
            }
            const scheduling::SamplingConfig next_sampling =
                request.post_thinking.resolve(request.base_sampling);
            mtp.batch.drafters[request.drafter_slot]->sampling = next_sampling;
            request.stochastic = next_sampling.temperature != 0.0f;
            request.budget_state.observe_round(out.num_accepted, out.num_drafts);
            mtp.proposed_drafts += out.num_drafts;
            mtp.accepted_drafts += out.num_accepted;
            mtp.emitted_tokens += out.emitted_count;
            log_decode_interval(request.external_id, request.timing, request.generated);
            const bool length_done = request.generated >= request.max_new_tokens;
            const bool stop = !request.ignore_eos && shelf::scheduling::is_stop_token(
                state.model().runtime_info().stop_tokens, request.pending_token);
            finished[j] = stop || length_done;
            reasons[j] = stop ? "stop" : "length";
        }
        for (std::size_t j = slots.size(); j-- > 0u;) {
            if (!finished[j]) continue;
            MtpRequest& request = *mtp.active[indices[j]];
            mtp_emit_done(events, request, reasons[j]);
            request.max_new_tokens = request.generated;
            mtp_release(mtp, indices[j]);
        }
        if (mtp.active.empty() && mtp.pending_prefill.empty() && !exit_requested) {
            mtp_log_batch_summary();
        }
    }

    shelf::Result<ServeAdmitResult> mtp_admit(const ServeRequestSpec& request,
                                               const ServePrefillHooks& hooks,
                                               std::vector<ServeEvent>& events) {
        (void)hooks;
        (void)events;
        ServeAdmitResult outcome;
        const int64_t external_request_id = request.request_id;
        MtpRequestTiming timing;
        timing_submitted(timing);
        if (inflight.count(external_request_id) ||
            inflight.size() + mtp.active.size() + mtp.pending_prefill.size() >= max_inflight) {
            outcome.message = "duplicate request_id or compute concurrency limit reached";
            return outcome;
        }
        for (const auto& entry : mtp.active) {
            if (entry->external_id == external_request_id) {
                outcome.message = "duplicate or concurrent request_id";
                return outcome;
            }
        }
        for (const auto& entry : mtp.pending_prefill) {
            if (entry->external_id == external_request_id) {
                outcome.message = "duplicate or concurrent request_id";
                return outcome;
            }
        }
        if (is_recent_terminal(external_request_id)) {
            outcome.message = "duplicate or concurrent request_id";
            return outcome;
        }
        if (request.input_ids.empty() || request.max_new_tokens == 0u) {
            outcome.message = "MTP requires input tokens and a positive generation limit";
            return outcome;
        }
        const shelf::Status thinking_status = runtime::validate_thinking_budget(
            request.thinking, request.max_new_tokens,
            state.executor().model.geometry.vocab_size);
        if (!thinking_status.ok()) {
            outcome.code = "invalid_argument";
            outcome.message = thinking_status.message();
            return outcome;
        }
        if (mtp.free_slots.empty()) {
            outcome.code = "busy";
            outcome.message = "mtp slots are exhausted";
            return outcome;
        }
        if (static_cast<uint64_t>(request.input_ids.size()) + request.max_new_tokens >
            static_cast<uint64_t>(state.config_.max_seq_len)) {
            outcome.message = "input_ids + max_new_tokens exceeds max_seq_len";
            return outcome;
        }
        const shelf::Status post_thinking_status =
            scheduling::validate_post_thinking_sampling(request.post_thinking, state.executor().model.geometry.vocab_size);
        if (!post_thinking_status.ok()) {
            outcome.code = "invalid_argument";
            outcome.message = post_thinking_status.message();
            return outcome;
        }

        auto sequence_result = shelf::state::create_paged_sequence_state(
            state.slot_pool(), state.gdn_pool(), state.kv_pool(), state.config_.max_seq_len,
            state.stream());
        if (!sequence_result.ok()) {
            outcome.code = "internal";
            outcome.message = "sequence create failed: " + sequence_result.status().message();
            return outcome;
        }
        auto sequence = std::make_unique<shelf::state::PagedSequenceState>(
            sequence_result.release());
        auto* tp = state.tp_coordinator_;
        const bool is_multimodal = !request.mm_payload_path.empty();
        std::unique_ptr<MmPrefillPayload> mm_payload;
        if (is_multimodal) {
            if (!vision_supported()) {
                outcome.code = "invalid_argument";
                outcome.message = "multimodal image requests are not supported in this configuration";
                (void)shelf::state::release_paged_sequence_state(*sequence, state.stream());
                return outcome;
            }
            mm_payload = std::make_unique<MmPrefillPayload>();
            MmPayloadExpectation expect{};
            expect.seq_len = static_cast<uint32_t>(request.input_ids.size());
            expect.hidden_size = state.executor().model.geometry.hidden_size;
            expect.allow_v2 = (!state.config_.vision_cpu && state.vision_encoder_ != nullptr);
            expect.max_mrope_section_sum = state.executor().config.rope.rotary_dim / 2u;
            if (state.vision_encoder_ != nullptr) {
                expect.expected_patch_dim = state.vision_encoder_->patch_dim();
                expect.expected_spatial_merge_size = state.vision_encoder_->spatial_merge_size();
                expect.expected_out_hidden_size = state.vision_encoder_->out_hidden_size();
            }
            std::string mm_err;
            if (!load_mm_payload_host(
                    request.mm_payload_path, expect, mm_payload->host, mm_err)) {
                outcome.code = "invalid_argument";
                outcome.message = mm_err;
                (void)shelf::state::release_paged_sequence_state(*sequence, state.stream());
                return outcome;
            }
            const auto& positions = mm_payload->host.pos_3d;
            const int64_t next_position = static_cast<int64_t>(*std::max_element(
                positions.begin(), positions.end())) + 1;
            if (next_position != static_cast<int64_t>(request.input_ids.size()) + request.mrope_delta) {
                outcome.code = "invalid_argument";
                outcome.message = "mrope_delta does not match mm_payload positions";
                (void)shelf::state::release_paged_sequence_state(*sequence, state.stream());
                return outcome;
            }
            sequence->mrope_delta = request.mrope_delta;
            sequence->has_multimodal = true;
        }
        if (tp != nullptr) {
            const shelf::Status mirror = tp->on_sequence_created(*sequence);
            if (!mirror.ok()) {
                outcome.code = "internal";
                outcome.message = "tp mirror create failed: " + mirror.message();
                (void)shelf::state::release_paged_sequence_state(*sequence, state.stream());
                return outcome;
            }
        }
        uint32_t restored_tokens = 0u;
        uint8_t restore_tier = 0u;
        uint32_t junction_position = 0u;
        shelf::runtime::mtp::MtpDraftSnapshot restored_snapshot;
        bool has_snapshot = false;
        if (state.prefix_cache_.has_value() && !is_multimodal) {
            auto* cache = &state.prefix_cache_.value();
            std::vector<uint32_t> prefix(request.input_ids.size());
            for (std::size_t i = 0u; i < request.input_ids.size(); ++i)
                prefix[i] = static_cast<uint32_t>(request.input_ids[i]);
            const runtime::PrefixHit hit =
                cache->lookup(prefix, static_cast<uint32_t>(prefix.size()) - 1u);
            if (false) {
                std::fprintf(stderr,
                             "PFXDBG mtp lookup hit=%d state=%u in=%zu snapshots=%zu\n",
                             static_cast<int>(hit.hit()), hit.state_position, prefix.size(),
                             mtp.snapshots.size());
            }
            if (hit.hit() && hit.state_position < prefix.size()) {
                const uint64_t key =
                    shelf::runtime::mtp::mtp_prefix_key(prefix, hit.state_position);
                if (const auto* snapshot = mtp.snapshots.lookup(key);
                    snapshot && snapshot->matches(hit.state_position,
                                                  request.input_ids[hit.state_position])) {
                    uint8_t tier_source = 0u;
                    const auto restored =
                        cache->try_restore(hit.entry_id, *sequence, state.stream(), nullptr, &tier_source);
                    if (restored.ok() && restored.value()) {
                        const std::span<const int32_t> restored_prefix(
                            request.input_ids.data(), hit.state_position);
                        if (tp != nullptr) {
                            auto mirror = tp->on_sequence_restored(*sequence);
                            if (mirror.ok())
                                mirror = tp->on_prefix_restored(*sequence, restored_prefix);
                            if (!mirror.ok()) {
                                outcome.code = "internal";
                                outcome.message = "tp prefix restore failed: " + mirror.message();
                                (void)tp->on_sequence_released(*sequence);
                                (void)shelf::state::release_paged_sequence_state(
                                    *sequence, state.stream());
                                return outcome;
                            }
                        } else if (state.executor().external_prefix_restore) {
                            const shelf::Status seed = state.executor().external_prefix_restore(
                                sequence->slot, restored_prefix);
                            if (!seed.ok()) {
                                outcome.code = "internal";
                                outcome.message = "prefix history restore failed: " +
                                                  seed.message();
                                (void)shelf::state::release_paged_sequence_state(
                                    *sequence, state.stream());
                                return outcome;
                            }
                        }
                        restored_snapshot = *snapshot;
                        has_snapshot = true;
                        restored_tokens = hit.state_position;
                        restore_tier = tier_source;
                    } else if (!restored.ok()) {
                        outcome.code = "internal";
                        outcome.message = "prefix restore failed: " + restored.status().message();
                        if (tp != nullptr) (void)tp->on_sequence_released(*sequence);
                        (void)shelf::state::release_paged_sequence_state(*sequence,
                                                                         state.stream());
                        return outcome;
                    }
                }
            }
            junction_position = cache->junction_position(
                hit, restored_tokens, static_cast<uint32_t>(prefix.size()));
        }

        const uint32_t slot = mtp.free_slots.back();
        auto& drafter = *mtp.batch.drafters[slot];
        shelf::Status reset =
            shelf::runtime::mtp::mtp_drafter_reset_sequence(drafter, state.stream());
        if (!reset.ok()) {
            outcome.code = "internal";
            outcome.message = "mtp reset failed: " + reset.message();
            if (tp != nullptr) (void)tp->on_sequence_released(*sequence);
            (void)shelf::state::release_paged_sequence_state(*sequence, state.stream());
            return outcome;
        }
        if (has_snapshot) {
            const shelf::Status restored = shelf::runtime::mtp::mtp_restore_draft_snapshot(
                drafter, restored_snapshot, state.stream());
            if (!restored.ok()) {
                outcome.code = "internal";
                outcome.message = "mtp snapshot restore failed: " + restored.message();
                if (tp != nullptr) (void)tp->on_sequence_released(*sequence);
                (void)shelf::state::release_paged_sequence_state(*sequence, state.stream());
                return outcome;
            }
            const shelf::Status seeded = shelf::runtime::mtp::mtp_seed_drafter_after_restore(
                drafter, request.input_ids[restored_tokens], restored_tokens, state.stream());
            if (!seeded.ok()) {
                outcome.code = "internal";
                outcome.message = "mtp snapshot seed failed: " + seeded.message();
                if (tp != nullptr) (void)tp->on_sequence_released(*sequence);
                (void)shelf::state::release_paged_sequence_state(*sequence, state.stream());
                return outcome;
            }
            if (false) {
                std::fprintf(stderr,
                             "PFXDBG mtp restored prefix=%u target=%u mtp=%u last=%u tier=%u\n",
                             restored_tokens, sequence->position, drafter.sequence->position,
                             drafter.last_position, static_cast<unsigned>(restore_tier));
            }
        }
        mtp.free_slots.pop_back();
        scheduling::SamplingConfig base_sampling = request.sampling;
        scheduling::PostThinkingSamplingState post_thinking;
        post_thinking.reset_for_prompt(
            request.post_thinking, request.input_ids.data(), request.input_ids.size());
        runtime::JaLangMixRequestState langmix;
        if (shelf::runtime::ja_langmix_guard_enabled()) {
            langmix.reset_for_prompt(request.input_ids, request.thinking.close_token);
            base_sampling.langmix_guard_flags = langmix.active_flags();
        }
        scheduling::SamplingConfig prefill_sampling = post_thinking.resolve(base_sampling);
        drafter.sampling = prefill_sampling;
        if (drafter.sequence != nullptr) {
            drafter.sequence->mrope_delta = request.mrope_delta;
            drafter.sequence->has_multimodal = is_multimodal;
        }
        if (is_multimodal) {
            for (auto& peer : drafter.peers) {
                if (peer.sequence == nullptr) continue;
                peer.sequence->mrope_delta = request.mrope_delta;
                peer.sequence->has_multimodal = true;
            }
        }
        auto pending = std::make_unique<MtpPendingPrefill>();
        pending->external_id = external_request_id;
        pending->sequence = std::move(sequence);
        pending->mm_payload = std::move(mm_payload);
        pending->drafter_slot = slot;
        pending->max_new_tokens = request.max_new_tokens;
        pending->restored_tokens = restored_tokens;
        pending->restore_tier = restore_tier;
        pending->processed_tokens = restored_tokens;
        pending->input_tokens = request.input_ids;
        pending->timing = timing;
        pending->prefill_started = std::chrono::steady_clock::now();
        pending->ignore_eos = request.ignore_eos;
        pending->thinking = request.thinking;
        pending->base_sampling = base_sampling;
        pending->post_thinking = post_thinking;
        pending->langmix = std::move(langmix);
        pending->log.external_id = external_request_id;
        if (state.prefix_cache_.has_value() && !is_multimodal) {
            const uint32_t prompt_len = static_cast<uint32_t>(request.input_ids.size());
            const uint32_t page_tokens = state.config_.page_tokens;
            pending->save_interval = state.config_.prefix_cache_save_interval;
            pending->page_tokens = page_tokens;
            const bool skip_aligned_tail =
                page_tokens != 0u && prompt_len % page_tokens == 0u &&
                request.max_new_tokens > page_tokens &&
                state.config_.prefix_cache_save_interval == 0u;
            pending->tail_position =
                !skip_aligned_tail && page_tokens != 0u && prompt_len > page_tokens
                    ? (prompt_len - 1u) / page_tokens * page_tokens
                    : 0u;
            pending->junction_position = junction_position;
            if (request.prefix_cache_save_hint != 0u && page_tokens != 0u &&
                state.prefix_cache_->strategy() == runtime::PrefixCacheStrategy::Radix) {
                const uint32_t aligned =
                    (request.prefix_cache_save_hint / page_tokens) * page_tokens;
                if (aligned >= state.prefix_cache_->min_prefix_tokens() &&
                    aligned > restored_tokens &&
                    aligned < prompt_len &&
                    aligned != pending->tail_position &&
                    aligned != junction_position) {
                    pending->hint_position = aligned;
                }
            }
        }
        mtp.pending_prefill.push_back(std::move(pending));
        outcome.accepted = true;
        return outcome;
    }

    bool vision_supported() const noexcept {
        const uint32_t tp_size = state.tp_coordinator_ != nullptr
            ? static_cast<uint32_t>(state.tp_coordinator_->tp_size())
            : state.config_.tp;
        if (tp_size != 1u && tp_size != 2u && tp_size != 4u) {
            return false;
        }
        if (mtp.enabled) {
            if (config.dflash_enabled) {
                return false;
            }
        } else {
            // Non-MTP ContinuousBatcher path supports TP=1/2 1D-RoPE vision models
            // (e.g. MuseGlimmer 1.5), both AR and DFlash2.
            if ((tp_size != 1u && tp_size != 2u) || state.vision_uses_mrope_) {
                return false;
            }
        }
        if (state.config_.vision_cpu) {
            if (!state.vision_available_) return false;
        } else if (state.vision_encoder_ == nullptr) {
            return false;
        }
        const auto km = shelf::execution::read_kernel_mode();
        if (!km.ok() || km.value() != shelf::execution::KernelMode::Auto) {
            return false;
        }
        return true;
    }

    bool vision_gpu_active() const noexcept {
        return vision_supported() && !state.config_.vision_cpu && state.vision_encoder_ != nullptr;
    }

    shelf::Result<ServeAdmitResult> admit(const ServeRequestSpec& request,
                                           const ServePrefillHooks& hooks,
                                           std::vector<ServeEvent>& events) {
        ServeAdmitResult outcome;
        const uint32_t vision_tp_size = state.tp_coordinator_ != nullptr
            ? static_cast<uint32_t>(state.tp_coordinator_->tp_size())
            : state.config_.tp;
        if (request.prefix_cache_save_hint != 0u &&
            request.prefix_cache_save_hint >= request.input_ids.size()) {
            outcome.code = "invalid_argument";
            outcome.message = "prefix_cache_save_hint must be below the input length";
            return outcome;
        }
        if (request.mm_payload_path.empty() && request.mrope_delta != 0) {
            outcome.code = "invalid_argument";
            outcome.message = "mrope_delta requires mm_payload_path";
            return outcome;
        }
        if (!request.mm_payload_path.empty()) {
            if (request.grammar) {
                outcome.code = "invalid_argument";
                outcome.message = "multimodal image requests do not support grammar";
                return outcome;
            }
            if (!vision_supported()) {
                outcome.code = "invalid_argument";
                if (vision_tp_size != 1u && vision_tp_size != 2u && vision_tp_size != 4u) {
                    outcome.message = "multimodal image requests require TP=1, TP=2, or TP=4 serve mode";
                } else if (mtp.enabled && config.dflash_enabled) {
                    outcome.message = "multimodal image requests are not supported with MTP+DFlash2";
                } else if (!mtp.enabled && state.vision_uses_mrope_) {
                    outcome.message = "M-RoPE multimodal image requests require MTP serve mode";
                } else if (!mtp.enabled && vision_tp_size != 1u && vision_tp_size != 2u) {
                    outcome.message = "non-MTP multimodal image requests require TP=1 or TP=2 serve mode";
                } else if (state.config_.vision_cpu ? !state.vision_available_ : (state.vision_encoder_ == nullptr)) {
                    outcome.message = "multimodal image requests require --vision and a model with vision weights";
                } else {
                    outcome.message = "multimodal image requests require optimized kernel dispatch";
                }
                return outcome;
            }
        }
        if (mtp.enabled && !request.grammar) {
            return mtp_admit(request, hooks, events);
        }
        const int64_t external_request_id = request.request_id;
        if (inflight.count(external_request_id) > 0 ||
            is_recent_terminal(external_request_id)) {
            outcome.message = "duplicate request_id";
            return outcome;
        }
        for (const auto& active : mtp.active) {
            if (active->external_id == external_request_id) {
                outcome.message = "duplicate request_id";
                return outcome;
            }
        }
        for (const auto& pending : mtp.pending_prefill) {
            if (pending->external_id == external_request_id) {
                outcome.message = "duplicate request_id";
                return outcome;
            }
        }
        if (inflight.size() + mtp.active.size() + mtp.pending_prefill.size() >= max_inflight) {
            outcome.message = "compute concurrency limit reached";
            return outcome;
        }
        if (static_cast<uint64_t>(request.input_ids.size()) + request.max_new_tokens >
            static_cast<uint64_t>(state.config_.max_seq_len)) {
            outcome.message = "input_ids + max_new_tokens exceeds max_seq_len";
            return outcome;
        }
        const shelf::Status post_thinking_status =
            scheduling::validate_post_thinking_sampling(request.post_thinking, state.executor().model.geometry.vocab_size);
        if (!post_thinking_status.ok()) {
            outcome.code = "invalid_argument";
            outcome.message = post_thinking_status.message();
            return outcome;
        }

        ServeGeneration generation;
        generation.external_request_id = external_request_id;
        generation.max_new_tokens = request.max_new_tokens;
        generation.submitted_at = std::chrono::steady_clock::now();
        generation.grammar_delayed = request.grammar_delayed;
        generation.grammar_close_token = request.grammar_close_token;
        if (request.has_token_bitmask) {
            const std::size_t bytes = request.token_bitmask.size() * sizeof(uint32_t);
            uint32_t* device = nullptr;
            if (hipMalloc(reinterpret_cast<void**>(&device), bytes) != hipSuccess) {
                outcome.code = "internal";
                outcome.message = "token mask allocation failed";
                return outcome;
            }
            generation.token_bitmask =
                std::shared_ptr<uint32_t>(device, [](uint32_t* p) { (void)hipFree(p); });
            if (hipMemcpy(generation.token_bitmask.get(), request.token_bitmask.data(), bytes,
                          hipMemcpyHostToDevice) != hipSuccess) {
                outcome.code = "internal";
                outcome.message = "token mask upload failed";
                return outcome;
            }
        }

        std::shared_ptr<runtime::MultimodalPrefillState> batch_mm;
        if (!request.mm_payload_path.empty()) {
            if (!state.vision_uses_mrope_ && request.mrope_delta != 0) {
                outcome.code = "invalid_argument";
                outcome.message = "non-M-RoPE multimodal image requests require mrope_delta=0";
                return outcome;
            }
            MmPayloadExpectation expect{};
            expect.seq_len = static_cast<uint32_t>(request.input_ids.size());
            expect.hidden_size = state.executor().model.geometry.hidden_size;
            expect.allow_v2 = (!state.config_.vision_cpu && state.vision_encoder_ != nullptr);
            expect.max_mrope_section_sum =
                std::max<uint32_t>(1u, state.executor().config.rope.rotary_dim / 2u);
            if (state.vision_encoder_ != nullptr) {
                expect.expected_patch_dim = state.vision_encoder_->patch_dim();
                expect.expected_spatial_merge_size = state.vision_encoder_->spatial_merge_size();
                expect.expected_out_hidden_size = state.vision_encoder_->out_hidden_size();
            }
            MmPayloadHostData hpl;
            std::string mm_err;
            if (!load_mm_payload_host(request.mm_payload_path, expect, hpl, mm_err)) {
                outcome.code = "invalid_argument";
                outcome.message = mm_err;
                return outcome;
            }
            const auto& positions = hpl.pos_3d;
            const int64_t next_position = static_cast<int64_t>(*std::max_element(
                positions.begin(), positions.end())) + 1;
            if (next_position != static_cast<int64_t>(request.input_ids.size()) + request.mrope_delta) {
                outcome.code = "invalid_argument";
                outcome.message = "mrope_delta does not match mm_payload positions";
                return outcome;
            }
            batch_mm = std::make_shared<runtime::MultimodalPrefillState>();
            batch_mm->embed_positions = std::move(hpl.embed_positions);
            batch_mm->embeds_bf16 = std::move(hpl.embeds_bf16);
            batch_mm->grid_thw = std::move(hpl.grid_thw);
            batch_mm->pixel_values_bf16 = std::move(hpl.pixel_values_bf16);
            batch_mm->num_embeds = hpl.num_embeds;
            batch_mm->hidden_size = hpl.hidden_size;
            batch_mm->num_images = hpl.num_images;
            batch_mm->num_patches = hpl.num_patches;
            batch_mm->patch_dim = hpl.patch_dim;
            batch_mm->needs_gpu_encode = hpl.needs_gpu_encode;
            batch_mm->uses_mrope = state.vision_uses_mrope_;
            batch_mm->mrope_section[0] = hpl.mrope_section[0];
            batch_mm->mrope_section[1] = hpl.mrope_section[1];
            batch_mm->mrope_section[2] = hpl.mrope_section[2];
        }

        shelf::Result<uint64_t> submit_result = request.grammar
            ? (config.dflash_enabled
                   ? session.submit_structured_dflash(request.input_ids,
                                                      request.max_new_tokens,
                                                      request.sampling, request.thinking,
                                                      request.post_thinking)
                   : session.submit_unconstrained_decode(request.input_ids,
                                                         request.max_new_tokens,
                                                         request.sampling, request.thinking,
                                                         request.post_thinking))
            : session.submit(request.input_ids, request.max_new_tokens, request.sampling,
                             request.thinking, request.post_thinking);
        if (!submit_result.ok()) {
            outcome.code = status_error_code(submit_result.status().code());
            outcome.message = submit_result.status().message();
            return outcome;
        }
        generation.internal_request_id = submit_result.release();
        if (batch_mm != nullptr) {
            const shelf::Status mm_status = session.set_multimodal_prefill(
                generation.internal_request_id, std::move(batch_mm), request.mrope_delta);
            if (!mm_status.ok()) {
                (void)session.cancel(generation.internal_request_id);
                (void)session.retire(generation.internal_request_id);
                outcome.code = "internal";
                outcome.message = mm_status.message();
                return outcome;
            }
        }
        if (request.ignore_eos) {
            const shelf::Status ignore_eos_status =
                session.set_ignore_eos(generation.internal_request_id, true);
            if (!ignore_eos_status.ok()) {
                (void)session.cancel(generation.internal_request_id);
                (void)session.retire(generation.internal_request_id);
                outcome.code = "internal";
                outcome.message = ignore_eos_status.message();
                return outcome;
            }
        }
        if (request.prefix_cache_save_hint != 0u) {
            const shelf::Status hint_status =
                session.set_prefix_cache_save_hint(generation.internal_request_id,
                                                   request.prefix_cache_save_hint);
            if (!hint_status.ok()) {
                (void)session.cancel(generation.internal_request_id);
                (void)session.retire(generation.internal_request_id);
                outcome.code = "internal";
                outcome.message = hint_status.message();
                return outcome;
            }
        }
        if (request.grammar && config.dflash_enabled) {
            auto st = session.set_structured_dflash(generation.internal_request_id,
                                                    generation.grammar_delayed,
                                                    generation.grammar_close_token);
            if (!st.ok()) {
                (void)session.cancel(generation.internal_request_id);
                (void)session.retire(generation.internal_request_id);
                outcome.message = st.message();
                return outcome;
            }
        }
        if (request.grammar && !generation.grammar_delayed) {
            auto st = session.set_token_bitmask(generation.internal_request_id,
                                                generation.token_bitmask.get(), false);
            if (!st.ok()) {
                (void)session.cancel(generation.internal_request_id);
                (void)session.retire(generation.internal_request_id);
                outcome.message = st.message();
                return outcome;
            }
        }
        const shelf::Status external_status = session.set_external_request_id(
            generation.internal_request_id, external_request_id);
        if (!external_status.ok()) {
            (void)session.cancel(generation.internal_request_id);
            outcome.code = "internal";
            outcome.message = external_status.message();
            return outcome;
        }
        inflight.emplace(external_request_id, std::move(generation));
        outcome.accepted = true;
        return outcome;
    }

    static const char* finish_reason_name(runtime::FinishReason reason) {
        switch (reason) {
            case runtime::FinishReason::Eos: return "stop";
            case runtime::FinishReason::MaxNewTokens: return "length";
            case runtime::FinishReason::Cancelled: return "cancelled";
            case runtime::FinishReason::Error: return "error";
            case runtime::FinishReason::None: return "none";
        }
        return "none";
    }

    static const char* status_error_code(shelf::Status::Code code) {
        switch (code) {
            case shelf::Status::Code::invalid_argument:
            case shelf::Status::Code::out_of_range:
            case shelf::Status::Code::unsupported:
                return "invalid_argument";
            default:
                return "internal";
        }
    }

    ServeController* this_controller = nullptr;
};

ServeController::~ServeController() {
    if (impl_ == nullptr) return;
    Impl& self = *impl_;
    const auto paused = self.mtp.batch.pause_batch();
    const auto released = self.state.tp_coordinator_ != nullptr
        ? self.state.tp_coordinator_->release_resident_decode()
        : self.state.executor().release_resident_decode();
    const auto& stopped = paused.ok() ? released : paused;
    if (!stopped.ok()) {
        std::fprintf(stderr, "resident decode shutdown failed: %s\n", stopped.message().c_str());
        (void)impl_.release();
        return;
    }
    for (auto& req : self.mtp.quarantined) self.mtp.active.push_back(std::move(req));
    self.mtp.quarantined.clear();
    if (!self.inflight.empty()) {
        const auto st = self.session.cancel_all();
        if (!st.ok()) std::fprintf(stderr, "cancel_all failed: %s\n", st.message().c_str());
        for (const auto& entry : self.inflight) {
            const auto retired = self.session.retire(entry.second.internal_request_id);
            if (!retired.ok()) std::fprintf(stderr, "retire failed: %s\n", retired.message().c_str());
        }
    }
    for (std::size_t i = self.mtp.active.size(); i-- > 0u;) {
        self.mtp_release(self.mtp, i);
    }
    for (std::size_t i = self.mtp.pending_prefill.size(); i-- > 0u;) {
        self.mtp_release_pending(self.mtp, i);
    }
    self.mtp.deferred_warmups.clear();
    if (self.mtp.c1_commit_request != nullptr) {
        const hipError_t ferr = hipFree(self.mtp.c1_commit_request);
        if (ferr != hipSuccess) {
            fprintf(stderr, "mtp c1 commit request free failed: %s\n", hipGetErrorString(ferr));
        }
        self.mtp.c1_commit_request = nullptr;
    }
    if (self.mtp.batch.initialized) {
        const shelf::Status mtp_st =
            shelf::runtime::mtp::shutdown_mtp_spec_batch_context(self.mtp.batch);
        if (!mtp_st.ok()) {
            fprintf(stderr, "mtp batch shutdown failed: %s\n", mtp_st.message().c_str());
        }
    }
    if (self.dflash_step_workspace_ready) {
        const shelf::Status ws_st =
            runtime::shutdown_dflash2_spec_workspace(self.dflash_step_workspace);
        self.dflash_step_workspace_ready = false;
        if (!ws_st.ok()) {
            fprintf(stderr, "dflash2 step workspace shutdown failed: %s\n",
                    ws_st.message().c_str());
        }
    }
    if (self.dflash_sessions_ready) {
        if (self.state.batcher_ != nullptr) {
            self.state.batcher_->clear_dflash2();
        }
        const shelf::Status sessions_st = self.dflash_sessions.shutdown();
        self.dflash_sessions_ready = false;
        if (!sessions_st.ok()) {
            fprintf(stderr, "dflash2 session pool shutdown failed: %s\n",
                    sessions_st.message().c_str());
        }
    }
    if (self.dflash_batch_ready) {
        const shelf::Status batch_st =
            runtime::shutdown_dflash2_spec_batch_context(self.dflash_batch);
        self.dflash_batch_ready = false;
        if (!batch_st.ok()) {
            fprintf(stderr, "dflash2 batch context shutdown failed: %s\n",
                    batch_st.message().c_str());
        }
    }
    if (self.dflash_executor_ready) {
        const shelf::Status draft_st =
            runtime::dflash2::dflash2_executor_shutdown(self.dflash_executor);
        self.dflash_executor_ready = false;
        if (!draft_st.ok()) {
            fprintf(stderr, "dflash2 executor shutdown failed: %s\n",
                    draft_st.message().c_str());
        }
    }
}

Result<std::unique_ptr<ServeController>> ServeController::create(
    ComputeSession& session, const ServeConfig& config) {
    std::unique_ptr<ServeController> controller(new ServeController());
    controller->impl_.reset(new Impl(session));
    Impl& self = *controller->impl_;
    runtime::ScopedJaLangMixTables guard_tables(self.state.langmix_);
    runtime::ScopedLogitBiasTables bias_tables(self.state.logit_bias_);
    self.this_controller = controller.get();
    self.config = config;
    self.max_inflight = session.config().max_concurrent_requests;

    auto* tp = self.state.tp_coordinator_;
    std::vector<runtime::DFlash2GdnRankBinding> rank_bindings;
    if (tp != nullptr) {
        rank_bindings.reserve(static_cast<std::size_t>(tp->tp_size()));
        for (int r = 0; r < tp->tp_size(); ++r) {
            auto& rank = tp->rank(static_cast<std::size_t>(r));
            rank_bindings.push_back(runtime::DFlash2GdnRankBinding{
                &rank.gdn_pool(), &rank.arena(), rank.stream(), rank.device_id(),
                &rank.executor().host_model_state, &rank.executor()});
        }
    }
    const auto* rank_bindings_ptr = rank_bindings.empty() ? nullptr : &rank_bindings;

    const auto* tp_rank0_model =
        tp != nullptr && tp->tp_size() > 0 ? tp->rank(0).rank_model() : nullptr;
    const bool lm_head_has_partition =
        tp_rank0_model != nullptr && tp_rank0_model->lm_head() != nullptr &&
        tp_rank0_model->lm_head()->partition.has_value();
    const bool lm_head_replicated =
        tp_rank0_model != nullptr &&
        tp_rank0_model->replicated_lm_head() != nullptr &&
        tp_rank0_model->replicated_embed_tokens() != nullptr;
    const bool target_lm_head_sharded =
        lm_head_has_partition || (self.state.config_.tp > 1 && !lm_head_replicated);
    const shelf::weights::MatrixWeight* private_lm_head = nullptr;
    const shelf::weights::MatrixWeight* private_embed = nullptr;
    if (target_lm_head_sharded && tp != nullptr && tp->tp_size() > 0) {
        auto& rank0 = tp->rank(0);
        const auto* rank_model = rank0.rank_model();
        private_lm_head = rank_model != nullptr ? rank_model->replicated_lm_head() : nullptr;
        private_embed = rank_model != nullptr ? rank_model->replicated_embed_tokens() : nullptr;
        if (private_lm_head == nullptr) {
            private_lm_head = &rank0.private_lm_head();
        }
        if (private_embed == nullptr) {
            private_embed = &rank0.private_embed_tokens();
        }
    }

    if (config.dflash_enabled) {
        const uint32_t session_rows = runtime::dflash2_session_rows(
            config.dflash_config.block_size, config.dflash_drafts,
            self.state.config_.dflash2_tree_budget);
        if (self.state.config_.dflash2_sessions() >
            runtime::kDFlash2SpecMaxVerifyRows / session_rows) {
            return Status::unsupported(
                "dflash2 serve: sessions exceed verify row cap", __FILE__, __LINE__);
        }
        const std::size_t weights_before = self.state.arena().used();
        auto weights_result = runtime::dflash2::load_dflash2_weights(
            self.state.config_.dflash2_model_dir, config.dflash_config,
            self.state.arena(), self.state.stream(), {});
        fprintf(stderr, "DFLASH2_WEIGHT_ARENA_BYTES=%llu\n",
                static_cast<unsigned long long>(self.state.arena().used() - weights_before));
        if (!weights_result.ok()) return weights_result.status();
        self.dflash_weights = weights_result.release();

        const auto& rt_info = self.state.model().runtime_info();
        const uint32_t batch_max_rows = runtime::dflash2_batch_max_rows(
            config.dflash_config.block_size, config.dflash_drafts,
            self.state.config_.dflash2_sessions(),
            self.state.config_.max_concurrent_requests,
            self.state.config_.dflash2_tree_budget, self.state.config_.hybrid_copy_drafts());
        std::vector<const shelf::weights::MatrixWeight*> head_shards;
        uint32_t head_vocab_offset = 0;
        uint32_t head_local_vocab = 0;
        shelf::kernel::EmbeddingShardTable embed_config_shards{};
        if (target_lm_head_sharded) {
            bool sharded = tp != nullptr;
            for (int r = 0; sharded && r < tp->tp_size(); ++r) {
                const auto* head =
                    tp->rank(static_cast<std::size_t>(r)).rank_model()->lm_head();
                if (head == nullptr || !head->partition.has_value()) {
                    sharded = false;
                    break;
                }
                head_shards.push_back(head);
            }
            if (sharded) {
                std::vector<uint32_t> offsets;
                for (const auto* head : head_shards) {
                    offsets.push_back(static_cast<uint32_t>(head->partition->index) *
                                      static_cast<uint32_t>(head->rows));
                }
                runtime::dflash2::DFlash2TpProposalConfig proposal_config;
                proposal_config.coordinator = tp;
                proposal_config.heads = head_shards;
                proposal_config.vocab_offsets = offsets;
                proposal_config.local_vocab = static_cast<uint32_t>(head_shards[0]->rows);
                proposal_config.top_k = static_cast<uint32_t>(config.dflash_config.selector_top_k);
                proposal_config.hidden_stride =
                    static_cast<uint32_t>(config.dflash_config.hidden_size);
                proposal_config.max_rows = std::max<uint32_t>(
                    static_cast<uint32_t>(config.dflash_config.block_size), batch_max_rows);
                proposal_config.enable_coarse_head = !self.state.config_.require_exact_logits;
                auto proposal_result =
                    runtime::dflash2::DFlash2TpProposal::create(proposal_config);
                if (!proposal_result.ok()) return proposal_result.status();
                self.dflash_tp_proposal =
                    std::make_unique<runtime::dflash2::DFlash2TpProposal>(
                        proposal_result.release());
                head_vocab_offset = offsets[0];
                head_local_vocab = proposal_config.local_vocab;
                shelf::kernel::EmbeddingShardTable embed_shards{};
                const auto ranks = self.dflash_tp_proposal->shard_ranks();
                bool embed_sharded = ranks.size() <=
                                     shelf::kernel::kEmbeddingMaxShards;
                for (std::size_t r = 0; embed_sharded && r < ranks.size(); ++r) {
                    const auto* embed = tp->rank(ranks[r])
                                            .rank_model()
                                            ->embed_tokens();
                    if (embed == nullptr || !embed->partition.has_value() ||
                        !embed->host_resident) {
                        embed_sharded = false;
                        break;
                    }
                    shelf::kernel::EmbeddingShardRef ref{};
                    ref.vocab_offset = static_cast<uint32_t>(embed->partition->index) * embed->rows;
                    ref.rows = embed->rows;
                    if (embed->encoding == shelf::weights::MatrixEncoding::Bf16) {
                        ref.table = static_cast<const shelf::bf16_t*>(embed->host_payload);
                    } else if (embed->encoding == shelf::weights::MatrixEncoding::Int8W32) {
                        ref.int8_codes = static_cast<const int8_t*>(embed->host_codes);
                        ref.int8_scales = static_cast<const shelf::fp16_t*>(embed->host_scales);
                    } else {
                        embed_sharded = false;
                        break;
                    }
                    embed_shards.refs[static_cast<std::size_t>(r)] = ref;
                }
                if (embed_sharded && ranks.size() > 1) {
                    embed_shards.count = static_cast<uint32_t>(ranks.size());
                    embed_config_shards = embed_shards;
                }
            } else {
                return Status::unsupported(
                    "dflash2 tp: target lm_head is not split across ranks, "
                    "a full private copy is required",
                    __FILE__, __LINE__);
            }
        }
        runtime::dflash2::DFlash2ExecutorConfig draft_config;
        if (!self.state.config_.require_exact_logits && !target_lm_head_sharded) {
            draft_config.coarse_head_bytes = self.state.config_.dflash2_coarse_bytes;
            const auto& target_exec = self.state.executor();
            if (target_exec.head_screen_source != nullptr &&
                target_exec.head_screen_mode != shelf::kernel::HeadScreenMode::Off) {
                draft_config.shared_head_screen_codes = target_exec.head_screen_codes.data<void>();
                draft_config.shared_head_screen_scales = target_exec.head_screen_scales.data<uint16_t>();
                draft_config.shared_head_screen_source = target_exec.head_screen_source;
                draft_config.shared_head_screen_mode = target_exec.head_screen_mode;
                draft_config.shared_head_screen_hot = target_exec.head_screen_hot;
            }
        }
        draft_config.init_stream = self.state.stream();
        draft_config.max_rows = static_cast<uint32_t>(config.dflash_config.block_size);
        draft_config.max_batch_rows = runtime::dflash2_batch_max_rows(
            config.dflash_config.block_size, config.dflash_drafts, self.state.config_.dflash2_sessions(),
            self.state.config_.max_concurrent_requests, self.state.config_.dflash2_tree_budget);
        draft_config.max_context_rows =
            static_cast<uint32_t>(config.dflash_config.sliding_window);
        draft_config.max_prefill_feature_rows = self.state.config_.dflash2_prefill_rows;
        draft_config.proposal_distributor = self.dflash_tp_proposal.get();
        draft_config.need_proposal_normalizers =
            self.state.config_.dflash2_tree_budget != 0u ||
            self.state.config_.dflash2_tree_budget_auto;
        draft_config.vocab_offset = head_vocab_offset;
        draft_config.local_vocab = head_local_vocab;
        draft_config.target_embed_shards = embed_config_shards;
        const shelf::weights::MatrixWeight* draft_embed =
            &self.state.model().embed_tokens();
        if (target_lm_head_sharded) {
            draft_embed = self.dflash_tp_proposal != nullptr
                ? tp->rank(0).rank_model()->embed_tokens()
                : private_embed;
        }
        draft_config.target_lm_head =
            self.dflash_tp_proposal != nullptr
                ? head_shards[0]
                : (target_lm_head_sharded ? private_lm_head
                                          : &self.state.model().lm_head());
        draft_config.target_embed_tokens = draft_embed;
        draft_config.target_output_multiplier =
            self.state.model().capabilities().output_multiplier;
        draft_config.target_final_logit_softcapping =
            self.state.model().capabilities().final_logit_softcapping;
        auto draft_result = runtime::dflash2::create_dflash2_executor(
            config.dflash_config, self.dflash_weights, self.state.arena(), draft_config);
        if (!draft_result.ok()) return draft_result.status();
        self.dflash_executor = draft_result.release();
        self.dflash_executor_ready = true;
        {
            std::vector<runtime::DFlash2GdnRankBinding> bindings;
            if (rank_bindings_ptr != nullptr) {
                bindings = rank_bindings;
            } else {
                runtime::DFlash2GdnRankBinding binding;
                binding.pool = &self.state.gdn_pool();
                binding.arena = &self.state.arena();
                binding.stream = self.state.stream();
                binding.device = self.state.config_.devices[0];
                binding.model_state = &self.state.executor().host_model_state;
                binding.executor = &self.state.executor();
                bindings.push_back(binding);
            }
            auto batch_result = runtime::create_dflash2_spec_batch_context(
                bindings, batch_max_rows, self.state.config_.dflash2_tree_budget);
            if (!batch_result.ok()) return batch_result.status();
            self.dflash_batch = batch_result.release();
            self.dflash_batch.tree_budget_auto = self.state.config_.dflash2_tree_budget_auto;
            self.dflash_batch_ready = true;
        }
        {
            runtime::DFlash2SpecDecoderConfig session_config;
            session_config.num_drafts = config.dflash_drafts;
            session_config.tree_budget = self.state.config_.dflash2_tree_budget;
            session_config.eos_tokens = rt_info.stop_tokens;
            auto sessions_result = runtime::DFlash2SessionPool::create(
                self.state.executor(), &self.dflash_executor, self.state.gdn_pool(),
                self.state.arena(), session_config, self.state.config_.dflash2_sessions(),
                self.state.stream(), rank_bindings_ptr);
            if (!sessions_result.ok()) return sessions_result.status();
            self.dflash_sessions = sessions_result.release();
            self.dflash_sessions_ready = true;
        }
        runtime::DFlash2BatcherBinding batcher_binding;
        batcher_binding.config = &self.config.dflash_config;
        batcher_binding.executor = &self.dflash_executor;
        batcher_binding.batch = &self.dflash_batch;
        batcher_binding.arena = &self.state.arena();
        batcher_binding.sessions = &self.dflash_sessions;
        batcher_binding.num_drafts = config.dflash_drafts;
        batcher_binding.tree_budget = self.state.config_.dflash2_tree_budget;
        batcher_binding.adaptive = config.dflash_adaptive;
        batcher_binding.verify_row_budget_override = config.spec_verify_budget != 0u
            ? config.spec_verify_budget
            : self.state.config_.spec_verify_budget;
        batcher_binding.budget_policy = config.spec_budget_policy != runtime::SpecBudgetPolicy::Auto
            ? config.spec_budget_policy
            : self.state.config_.spec_budget_policy;
        batcher_binding.host_token_ids = self.state.config_.dflash2_host_token_ids;
        batcher_binding.stats = &self.dflash_stats;
        batcher_binding.rank_bindings = rank_bindings_ptr;
        const shelf::Status bind_st = self.state.batcher_->set_dflash2(batcher_binding);
        if (!bind_st.ok()) return bind_st;
        fprintf(stderr, "DFLASH2_ENABLED=1\n");
        fprintf(stderr, "DFLASH2_DRAFTS=%u\n", config.dflash_drafts);
        fprintf(stderr, "DFLASH2_BLOCK_SIZE=%zu\n", config.dflash_config.block_size);
        fprintf(stderr, "DFLASH2_SESSION_POOL_SLOTS=%u\n", self.dflash_sessions.capacity());
        fprintf(stderr, "DFLASH2_SESSION_POOL_BYTES=%llu\n",
                static_cast<unsigned long long>(self.dflash_sessions.reserved_bytes()));
    }

    if (self.state.config_.mtp && config.mtp_enabled) {
        self.mtp.enabled = true;
        self.mtp.drafts =
            config.mtp_drafts != 0u
                ? config.mtp_drafts
                : (self.state.config_.mtp_drafts == 0u
                       ? (self.state.config_.resolved.mtp_drafts == 0u
                              ? 4u : self.state.config_.resolved.mtp_drafts)
                       : self.state.config_.mtp_drafts);
        self.mtp.c1_auto_candidate =
            config.mtp_drafts == 0u && self.state.config_.mtp_c1_auto_candidate();
        shelf::runtime::mtp::MtpDrafterConfig mtp_config;
        mtp_config.require_exact_logits = self.state.config_.require_exact_logits;
        mtp_config.num_drafts = self.mtp.drafts;
        mtp_config.copy_drafts = self.state.config_.mtp_verify_extra_drafts();
        mtp_config.window_tokens = static_cast<uint32_t>(self.state.config_.mtp_window);
        mtp_config.sink_tokens = static_cast<uint32_t>(self.state.config_.mtp_sink);
        mtp_config.max_seq_len = self.state.config_.max_seq_len;
        mtp_config.page_tokens = self.state.config_.page_tokens;
        mtp_config.max_batch_rows = std::min(
            self.state.executor().config.max_batch_rows,
            shelf::runtime::mtp::kMtpMaxPrefillRows);
        mtp_config.kv_dtype =
            shelf::runtime::mtp::mtp_drafter_kv_dtype(self.state.config_.kv_cache_dtype);
        if (self.state.config_.rope_profile.has_value()) {
            mtp_config.rope_profile = *self.state.config_.rope_profile;
        }
        const shelf::weights::MatrixWeight* lm_head_override = nullptr;
        if (private_lm_head != nullptr && private_lm_head->rows != 0u) {
            lm_head_override = private_lm_head;
        }
        std::vector<shelf::runtime::mtp::MtpDrafterInput> rank_inputs;
        shelf::runtime::mtp::MtpDrafterInput leader_input;
        if (tp != nullptr && tp->tp_size() > 0 && tp->rank(0).rank_model() != nullptr &&
            tp->rank(0).rank_model()->mtp_uses_per_rank_input()) {
            const int rank_count = tp->tp_size();
            rank_inputs.reserve(static_cast<std::size_t>(rank_count));
            for (int r = 0; r < rank_count; ++r) {
                auto& rank = tp->rank(static_cast<std::size_t>(r));
                auto per_rank = mtp_config;
                per_rank.local_kv_heads = rank.context().local_key_value_heads;
                auto input = rank.rank_model()->mtp_drafter_input(per_rank);
                if (!input.ok()) return input.status();
                rank_inputs.push_back(std::move(input.value()));
            }
            mtp_config.local_kv_heads = tp->rank(0).context().local_key_value_heads;
        } else {
            auto input = self.state.model().mtp_drafter_input(mtp_config, lm_head_override);
            if (!input.ok()) return input.status();
            leader_input = std::move(input.value());
        }
        const shelf::runtime::mtp::MtpDrafterInput& drafter_input =
            rank_inputs.empty() ? leader_input : rank_inputs.front();
        std::vector<shelf::runtime::mtp::MtpGdnRankBinding> extra_ranks;
        if (tp != nullptr) {
            for (int r = 1; r < tp->tp_size(); ++r) {
                auto& rank = tp->rank(static_cast<std::size_t>(r));
                shelf::runtime::mtp::MtpGdnRankBinding binding;
                binding.pool = &rank.gdn_pool();
                binding.arena = &rank.arena();
                binding.stream = rank.stream();
                binding.device = rank.device_id();
                binding.executor = &rank.executor();
                binding.local_kv_heads = rank.context().local_key_value_heads;
                binding.tp_rank = static_cast<uint32_t>(r);
                if (r < static_cast<int>(rank_inputs.size()))
                    binding.mtp_input = &rank_inputs[static_cast<std::size_t>(r)];
                extra_ranks.push_back(binding);
            }
        }
        const uint32_t verify_rows = self.mtp.drafts + 1u;
        uint32_t max_slots = self.state.config_.max_concurrent_requests;
        if (max_slots == 0u) max_slots = 1u;
        if (mtp_config.max_batch_rows / verify_rows < max_slots) {
            max_slots = mtp_config.max_batch_rows / verify_rows;
            if (max_slots == 0u) max_slots = 1u;
        }
        auto batch = shelf::runtime::mtp::create_mtp_spec_batch_context(
            self.state.executor(), drafter_input, self.state.gdn_pool(),
            self.state.arena(), self.state.stream(), mtp_config, max_slots,
            extra_ranks.empty() ? nullptr : &extra_ranks, tp);
        if (!batch.ok()) return batch.status();
        self.mtp.batch = batch.release();
        if (self.state.executor().mcu_mtp_runtime != nullptr &&
            self.mtp.batch.ranks.size() == 1u && self.mtp.batch.ranks.front().commit_request == nullptr) {
            const hipError_t merr = hipMalloc(
                reinterpret_cast<void**>(&self.mtp.c1_commit_request),
                sizeof(shelf::runtime::DeviceRequestDescriptor));
            if (merr != hipSuccess) {
                return Status::hip_error("hipMalloc(mtp c1 commit request)",
                                         hipGetErrorString(merr), __FILE__, __LINE__);
            }
        }
        const uint32_t executor_verify_budget = self.state.executor().verify_batch_row_budget();
        const bool serial_verify = self.mtp.batch.drafters.front()->serial_verify;
        const bool wide_verify =
            self.state.config_.tp == 1u && !serial_verify &&
            executor_verify_budget >= 64u;
        self.mtp.spec_verify_budget = config.spec_verify_budget != 0u
            ? config.spec_verify_budget
            : self.state.config_.spec_verify_budget;
        self.mtp.spec_budget_policy = config.spec_budget_policy != runtime::SpecBudgetPolicy::Auto
            ? config.spec_budget_policy
            : self.state.config_.spec_budget_policy;
        const auto budget_hook =
            self.state.executor().config.custom_decode.verify_batch_row_budget;
        const bool budget_hook_eligible =
            budget_hook != nullptr && !self.state.executor().cpu_moe &&
            self.state.executor().value_trace == nullptr;
        const uint32_t model_verify_budget =
            wide_verify
                ? executor_verify_budget
                : (budget_hook_eligible
                       ? budget_hook(self.state.executor().host_model_state.kv_dtype)
                       : 0u);
        self.mtp.auto_verify_budget = runtime::default_mtp_auto_verify_budget(
            model_verify_budget, self.state.config_.tp, serial_verify);
        self.mtp.batch.verify_row_budget = self.mtp_effective_verify_budget();
        for (uint32_t i = 0u; i < max_slots; ++i) {
            self.mtp.free_slots.push_back(max_slots - 1u - i);
        }
        fprintf(stderr, "MTP_SERVE=batch\n");
        fprintf(stderr, "MTP_SLOTS=%u\n", max_slots);
        fprintf(stderr, "MTP_DRAFTS=%u\n", self.mtp.drafts);
        const Status warmed = self.mtp_startup_warmup();
        if (!warmed.ok()) return warmed;
    }
    return controller;
}

bool ServeController::mtp_enabled() const noexcept { return impl_->mtp.enabled; }
uint32_t ServeController::mtp_drafts() const noexcept {
    return impl_->mtp.enabled ? impl_->mtp.drafts : 0u;
}
uint32_t ServeController::mtp_c1_auto_drafts() const noexcept {
    if (!impl_->mtp.enabled || !impl_->mtp.c1_auto_candidate ||
        impl_->state.executor().mcu_mtp_runtime == nullptr) {
        return 0u;
    }
    const uint32_t eff_budget = impl_->mtp_effective_verify_budget();
    const auto policy = shelf::runtime::gpu_mcu::resolve_mcu_mtp_c1_auto_policy(
        impl_->mtp.drafts, false, serve_mcu_mtp_mode(),
        shelf::runtime::gpu_mcu::read_mcu_mtp_dyn_k_env(), eff_budget);
    return policy.dyn_k ? policy.drafts : 0u;
}
bool ServeController::mtp_c1_dyn_k_active() const noexcept {
    return mtp_c1_auto_drafts() > 0u;
}
bool ServeController::dflash_enabled() const noexcept { return impl_->config.dflash_enabled; }
uint32_t ServeController::dflash_drafts() const noexcept {
    return impl_->config.dflash_enabled ? impl_->config.dflash_drafts : 0u;
}
MuseKvForkDFlash2Binding ServeController::borrow_dflash2_for_kv_fork() noexcept {
    MuseKvForkDFlash2Binding binding{};
    if (!impl_->config.dflash_enabled || !impl_->dflash_executor_ready ||
        !impl_->dflash_sessions_ready || !impl_->inflight.empty()) {
        return binding;
    }
    if (!impl_->dflash_step_workspace_ready) {
        impl_->dflash_kv_fork_rank_bindings.clear();
        if (auto* tp = impl_->state.tp_coordinator_; tp != nullptr) {
            impl_->dflash_kv_fork_rank_bindings.reserve(static_cast<std::size_t>(tp->tp_size()));
            for (int r = 0; r < tp->tp_size(); ++r) {
                auto& rank = tp->rank(static_cast<std::size_t>(r));
                impl_->dflash_kv_fork_rank_bindings.push_back(runtime::DFlash2GdnRankBinding{
                    &rank.gdn_pool(), &rank.arena(), rank.stream(), rank.device_id(),
                    &rank.executor().host_model_state, &rank.executor()});
            }
        }
        const auto* rb_ptr = impl_->dflash_kv_fork_rank_bindings.empty()
            ? nullptr
            : &impl_->dflash_kv_fork_rank_bindings;
        runtime::DFlash2SpecDecoderConfig wcfg{};
        wcfg.num_drafts = impl_->config.dflash_drafts;
        wcfg.copy_drafts = impl_->state.config_.hybrid_copy_drafts();
        wcfg.tree = false;
        wcfg.adaptive_tree = false;
        wcfg.eos_tokens = impl_->state.model().runtime_info().stop_tokens;
        auto ws_res = runtime::create_dflash2_spec_workspace(
            impl_->state.executor(), impl_->dflash_executor, impl_->state.gdn_pool(),
            impl_->state.arena(), wcfg, impl_->state.stream(), rb_ptr);
        if (!ws_res.ok()) {
            return binding;
        }
        impl_->dflash_step_workspace = ws_res.release();
        impl_->dflash_step_workspace_ready = true;
    }
    binding.executor = &impl_->dflash_executor;
    binding.sessions = &impl_->dflash_sessions;
    binding.batch_context = impl_->dflash_batch_ready ? &impl_->dflash_batch : nullptr;
    binding.step_workspace = &impl_->dflash_step_workspace;
    binding.rank_bindings = impl_->dflash_kv_fork_rank_bindings.empty()
        ? nullptr
        : &impl_->dflash_kv_fork_rank_bindings;
    binding.num_drafts = impl_->config.dflash_drafts;
    binding.adaptive = impl_->config.dflash_adaptive;
    binding.spec_verify_budget = impl_->config.spec_verify_budget != 0u
        ? impl_->config.spec_verify_budget
        : impl_->state.config_.spec_verify_budget;
    return binding;
}
bool ServeController::vision_supported() const noexcept { return impl_->vision_supported(); }
bool ServeController::vision_gpu_active() const noexcept { return impl_->vision_gpu_active(); }
bool ServeController::has_inflight() const noexcept { return !impl_->inflight.empty(); }
bool ServeController::has_mtp_active() const noexcept {
    return !impl_->mtp.active.empty() || !impl_->mtp.pending_prefill.empty();
}
bool ServeController::has_request(int64_t request_id) const noexcept {
    if (impl_->inflight.count(request_id) != 0) return true;
    for (const auto& active : impl_->mtp.active) {
        if (active->external_id == request_id) return true;
    }
    for (const auto& pending : impl_->mtp.pending_prefill) {
        if (pending->external_id == request_id) return true;
    }
    return false;
}
bool ServeController::busy() const noexcept {
    return !impl_->inflight.empty() || !impl_->mtp.active.empty() ||
           !impl_->mtp.pending_prefill.empty();
}
bool ServeController::all_waiting_for_mask() const noexcept {
    return std::all_of(impl_->inflight.begin(), impl_->inflight.end(),
                       [](const auto& entry) { return entry.second.waiting_for_mask; });
}
bool ServeController::is_recent_terminal(int64_t request_id) const noexcept {
    return impl_->is_recent_terminal(request_id);
}
bool ServeController::exit_requested() const noexcept { return impl_->exit_requested; }
uint32_t ServeController::max_inflight() const noexcept { return impl_->max_inflight; }
uint32_t ServeController::vocab_size() const noexcept {
    return impl_->state.model().runtime_info().vocab_size;
}

Result<ServeAdmitResult> ServeController::admit(const ServeRequestSpec& request,
                                                const ServePrefillHooks& hooks,
                                                std::vector<ServeEvent>& events) {
    runtime::ScopedJaLangMixTables guard_tables(impl_->state.langmix_);
    runtime::ScopedLogitBiasTables bias_tables(impl_->state.logit_bias_);
    if (request.grammar && request.ignore_eos) {
        ServeAdmitResult outcome;
        outcome.code = "invalid_argument";
        outcome.message = "ignore_eos is incompatible with structured output";
        return outcome;
    }
    if (!request.valid_initial_mask(vocab_size())) {
        ServeAdmitResult outcome;
        outcome.code = "invalid_argument";
        outcome.message = "invalid initial bitmask";
        return outcome;
    }
    if (!impl_->mtp.quarantined.empty()) {
        return Status::invalid_state("MCU MTP shutdown failed", __FILE__, __LINE__);
    }
    if (impl_->state.executor().mcu_mtp_runtime != nullptr && !impl_->mtp.active.empty()) {
        if (!impl_->stop_mcu_mtp(events)) {
            return Status::invalid_state("MCU MTP shutdown failed", __FILE__, __LINE__);
        }
    }
    if (const auto st = impl_->mtp.batch.pause_batch(); !impl_->check_mcu_stop(st, events)) return st;
    return impl_->admit(request, hooks, events);
}

void ServeController::step(std::vector<ServeEvent>& events) {
    runtime::ScopedJaLangMixTables guard_tables(impl_->state.langmix_);
    runtime::ScopedLogitBiasTables bias_tables(impl_->state.logit_bias_);
    impl_->mtp_flush_deferred_warmups(events);
    if (!impl_->inflight.empty()) impl_->step_batcher(events);
    if (impl_->mtp.enabled &&
        (!impl_->mtp.active.empty() || !impl_->mtp.pending_prefill.empty())) {
        const uint32_t pdi = impl_->state.config_.prefill_decode_interval;
        const bool decode_due =
            !impl_->mtp.active.empty() &&
            (impl_->mtp.pending_prefill.empty() ||
             (pdi != 0u && impl_->mtp.prefill_chunks_since_decode >= pdi));
        if (!decode_due && !impl_->mtp.pending_prefill.empty()) {
            if (impl_->state.executor().mcu_mtp_runtime != nullptr && !impl_->stop_mcu_mtp(events)) return;
            impl_->mtp_prefill_step(events);
        } else if (!impl_->mtp.active.empty()) {
            impl_->mtp.prefill_chunks_since_decode = 0u;
            impl_->mtp_step(events);
        }
    }
}

bool ServeController::cancel(int64_t external_request_id,
                             std::vector<ServeEvent>& events) {
    if (impl_->inflight.count(external_request_id) > 0) {
        return impl_->cancel_one(external_request_id, events);
    }
    if (impl_->mtp.enabled) {
        for (std::size_t i = 0u; i < impl_->mtp.active.size(); ++i) {
            if (impl_->mtp.active[i]->external_id != external_request_id) continue;
            if (!impl_->check_mcu_stop(impl_->mtp.batch.pause_batch(), events)) return true;
            if (impl_->mtp.active.size() == 1u && !impl_->stop_mcu_mtp(events)) return true;
            impl_->mtp_emit_done(events, *impl_->mtp.active[i], "cancelled");
            impl_->mtp_release(impl_->mtp, i);
            return true;
        }
        for (std::size_t i = 0u; i < impl_->mtp.pending_prefill.size(); ++i) {
            if (impl_->mtp.pending_prefill[i]->external_id != external_request_id) continue;
            MtpRequest cancelled_request;
            cancelled_request.external_id = external_request_id;
            cancelled_request.prompt_tokens = impl_->mtp.pending_prefill[i]->input_tokens.size();
            cancelled_request.restored_tokens = impl_->mtp.pending_prefill[i]->restored_tokens;
            cancelled_request.restore_tier = impl_->mtp.pending_prefill[i]->restore_tier;
            cancelled_request.timing = impl_->mtp.pending_prefill[i]->timing;
            cancelled_request.prefill_ms = impl_->mtp.pending_prefill[i]->prefill_ms;
            impl_->mtp_emit_done(events, cancelled_request, "cancelled");
            impl_->mtp_release_pending(impl_->mtp, i);
            return true;
        }
    }
    return false;
}

void ServeController::cancel_all_inflight(std::vector<ServeEvent>& events) {
    impl_->cancel_all_inflight(events);
    while (!impl_->mtp.active.empty()) cancel(impl_->mtp.active.back()->external_id, events);
    while (!impl_->mtp.pending_prefill.empty()) cancel(impl_->mtp.pending_prefill.back()->external_id, events);
}

void ServeController::abandon_inflight(int64_t external_request_id,
                                       std::vector<ServeEvent>& events) {
    auto it = impl_->inflight.find(external_request_id);
    if (it == impl_->inflight.end()) return;
    (void)impl_->session.cancel(it->second.internal_request_id);
    impl_->push_terminal(external_request_id);
    impl_->retire(events, it->second);
}

void ServeController::request_shutdown(std::vector<ServeEvent>& events) {
    cancel_all_inflight(events);
    impl_->exit_requested = true;
}

Status ServeController::apply_token_mask(int64_t external_request_id,
                                         const std::vector<uint32_t>& words) {
    auto it = impl_->inflight.find(external_request_id);
    if (it == impl_->inflight.end()) {
        return Status::invalid_argument("unknown request_id", __FILE__, __LINE__);
    }
    if (!it->second.waiting_for_mask || !valid_token_mask_size(vocab_size(), words.size())) {
        return Status::invalid_argument("unexpected or invalid bitmask", __FILE__, __LINE__);
    }
    const std::size_t bytes = words.size() * sizeof(uint32_t);
    if (it->second.token_bitmask == nullptr) {
        uint32_t* device = nullptr;
        if (hipMalloc(reinterpret_cast<void**>(&device), bytes) != hipSuccess) {
            return Status::hip_error("hipMalloc", "token mask allocation failed", __FILE__,
                                     __LINE__);
        }
        it->second.token_bitmask =
            std::shared_ptr<uint32_t>(device, [](uint32_t* p) { (void)hipFree(p); });
    }
    if (hipMemcpy(it->second.token_bitmask.get(), words.data(), bytes,
                  hipMemcpyHostToDevice) != hipSuccess) {
        return Status::hip_error("hipMemcpy", "token mask upload failed", __FILE__, __LINE__);
    }
    auto st = impl_->session.set_token_bitmask(it->second.internal_request_id,
                                               it->second.token_bitmask.get(), false);
    if (!st.ok()) return st;
    it->second.waiting_for_mask = false;
    return Status::make_ok();
}

Status ServeController::draft_mask_request(int64_t external_request_id, uint64_t round,
                                           bool& pending, std::size_t& draft_count,
                                           std::size_t& words_per_row) const {
    pending = false;
    draft_count = 0;
    words_per_row = 0;
    auto it = impl_->inflight.find(external_request_id);
    if (it == impl_->inflight.end()) return Status::make_ok();
    const RequestView active = impl_->session.request(it->second.internal_request_id);
    if (!active.found || active.state == runtime::RequestState::Finished ||
        active.draft_mask_state != runtime::DraftMaskState::PendingMask ||
        round != active.draft_round_id) {
        return Status::make_ok();
    }
    pending = true;
    draft_count = active.pending_drafts_size;
    words_per_row = token_mask_words(vocab_size());
    return Status::make_ok();
}

Status ServeController::apply_draft_masks(int64_t external_request_id, uint64_t round,
                                          const uint32_t* masks, std::size_t words_per_row,
                                          uint32_t valid_prefix) {
    auto it = impl_->inflight.find(external_request_id);
    if (it == impl_->inflight.end()) {
        return Status::invalid_argument("unexpected or invalid bitmask", __FILE__,
                                       __LINE__);
    }
    const RequestView active = impl_->session.request(it->second.internal_request_id);
    if (!active.found || active.draft_mask_state != runtime::DraftMaskState::PendingMask ||
        round != active.draft_round_id) {
        return Status::make_ok();
    }
    if (!masks || !valid_token_mask_size(vocab_size(), words_per_row) ||
        valid_prefix > active.pending_drafts_size) {
        return Status::invalid_argument("invalid draft masks", __FILE__, __LINE__);
    }
    const std::size_t rows = active.pending_drafts_size + 1u;
    const std::size_t bytes = rows * words_per_row * sizeof(uint32_t);
    if (it->second.draft_bitmask_capacity < bytes) {
        uint32_t* device = nullptr;
        if (hipMalloc(reinterpret_cast<void**>(&device), bytes) != hipSuccess) {
            return Status::hip_error("hipMalloc", "draft mask allocation failed", __FILE__,
                                     __LINE__);
        }
        it->second.draft_bitmask = std::shared_ptr<uint32_t>(device, [](uint32_t* p) {
            const hipError_t err = hipFree(p);
            if (err != hipSuccess)
                std::fprintf(stderr, "draft mask cleanup failed: %s\n",
                             hipGetErrorString(err));
        });
        it->second.draft_bitmask_capacity = bytes;
    }
    if (hipMemcpy(it->second.draft_bitmask.get(), masks, bytes, hipMemcpyHostToDevice) !=
        hipSuccess) {
        return Status::hip_error("hipMemcpy", "draft mask upload failed", __FILE__,
                                 __LINE__);
    }
    auto st = impl_->session.set_draft_masks(
        it->second.internal_request_id, round, it->second.draft_bitmask.get(),
        static_cast<uint32_t>(words_per_row), valid_prefix);
    if (!st.ok()) return st;
    it->second.waiting_for_mask = false;
    return Status::make_ok();
}

ServeStats ServeController::stats() const {
    ServeStats out;
    out.prefix_enabled = impl_->session.prefix_cache_active();
    out.page_tokens = impl_->state.config_.page_tokens;
    if (impl_->state.prefix_cache_.has_value()) {
        const auto& cache = impl_->state.prefix_cache_.value();
        const runtime::PrefixCacheStats prefix_stats = cache.stats();
        out.reuse_slots = cache.reuse_slot_count();
        out.entries = prefix_stats.entries;
        out.saves = prefix_stats.saves;
        out.hits = prefix_stats.hits;
        out.misses = prefix_stats.misses;
        out.restores = prefix_stats.restores;
        out.evictions = prefix_stats.entries_evicted;
        out.pruned = prefix_stats.entries_pruned;
    }
    const scheduling::KVCapacitySnapshot snapshot = impl_->session.kv_capacity_snapshot();
    out.total_pages = snapshot.total_pages;
    out.used_pages = snapshot.physical_used_pages;
    out.free_pages = snapshot.physical_free_pages;
    out.active_requests = snapshot.active_requests + impl_->mtp.active.size();
    out.queued_requests = impl_->session.queued_request_count() + impl_->mtp.pending_prefill.size();
    out.banker_safe = snapshot.banker_safe;
    out.overcommit_pages = snapshot.overcommit_pages;
    return out;
}

ServeSpecStats ServeController::spec_stats() const noexcept {
    ServeSpecStats out;
    if (impl_ == nullptr) return out;
    if (impl_->mtp.enabled) {
        out.rounds = impl_->mtp.rounds;
        out.lane_rounds = impl_->mtp.lane_rounds;
        out.proposed_drafts = impl_->mtp.proposed_drafts;
        out.accepted_drafts = impl_->mtp.accepted_drafts;
        out.emitted_tokens = impl_->mtp.emitted_tokens;
        out.round_ms = impl_->mtp.round_ms;
        out.serve_mcu_mtp_rounds = impl_->mtp.mcu_auto_rounds;
        out.serve_mcu_mtp_tokens = impl_->mtp.mcu_auto_tokens;
        out.serve_mcu_mtp_verify_rounds = impl_->mtp.mcu_verify_rounds;
        out.serve_mcu_ngram_replace_hits = impl_->mtp.mcu_ngram_replace_hits;
        out.serve_mcu_ngram_extend_hits = impl_->mtp.mcu_ngram_extend_hits;
        out.serve_mcu_ngram_full_skip_hits = impl_->mtp.mcu_ngram_full_skip_hits;
        return out;
    }
    if (impl_->config.dflash_enabled) {
        const auto& t = impl_->dflash_stats;
        out.rounds = t.rounds;
        out.lane_rounds = static_cast<uint64_t>(t.full_accepts) + static_cast<uint64_t>(t.partial_accepts);
        out.proposed_drafts = t.proposed_drafts;
        out.accepted_drafts = t.accepted_drafts;
        out.emitted_tokens = t.generated_tokens;
        out.round_ms = t.round_ms;
    }
    return out;
}

void ServeController::write_final_stats() {
    if (impl_->mtp.enabled &&
        (impl_->state.executor().mcu_mtp_runtime != nullptr ||
         impl_->mtp.mcu_auto_rounds > 0u || impl_->mtp.mcu_verify_rounds > 0u)) {
        fprintf(stderr,
                "SERVE_MCU_MTP serve_mcu_mtp_rounds=%llu serve_mcu_mtp_tokens=%llu "
                "serve_mcu_mtp_verify_rounds=%llu serve_mcu_ngram_replace=%llu "
                "serve_mcu_ngram_extend=%llu serve_mcu_ngram_full_skip=%llu\n",
                static_cast<unsigned long long>(impl_->mtp.mcu_auto_rounds),
                static_cast<unsigned long long>(impl_->mtp.mcu_auto_tokens),
                static_cast<unsigned long long>(impl_->mtp.mcu_verify_rounds),
                static_cast<unsigned long long>(impl_->mtp.mcu_ngram_replace_hits),
                static_cast<unsigned long long>(impl_->mtp.mcu_ngram_extend_hits),
                static_cast<unsigned long long>(impl_->mtp.mcu_ngram_full_skip_hits));
        fflush(stderr);
    }
    const bool show_ngram =
        impl_->state.config_.ngram.enabled && impl_->state.config_.ngram.stats;
    if (show_ngram) {
        runtime::OnlineNgramStats ng = impl_->mtp.enabled
            ? impl_->mtp.completed_ngram_stats
            : impl_->session.ngram_stats();
        if (impl_->mtp.enabled) {
            for (const auto& active_req : impl_->mtp.active) {
                ng += active_req->ngram.stats();
            }
        }
        fprintf(stderr, "NGRAM_ROUNDS=%llu\n", static_cast<unsigned long long>(ng.rounds));
        fprintf(stderr, "NGRAM_HITS=%llu\n", static_cast<unsigned long long>(ng.hits));
        fprintf(stderr, "NGRAM_TAILS=%llu\n", static_cast<unsigned long long>(ng.hybrid_tails));
        fprintf(stderr, "NGRAM_RESUMED=%llu\n", static_cast<unsigned long long>(ng.resumed));
        fprintf(stderr, "NGRAM_SHARED_HITS=%llu\n", static_cast<unsigned long long>(ng.shared_hits));
        fprintf(stderr, "NGRAM_FIRST_SHARED_HITS=%llu\n", static_cast<unsigned long long>(ng.first_shared_hits));
        fprintf(stderr, "NGRAM_TREE_ROUNDS=%llu\n", static_cast<unsigned long long>(ng.tree_rounds));
        fprintf(stderr, "NGRAM_ACCEPTED_DRAFTS=%llu\n",
                static_cast<unsigned long long>(ng.accepted_drafts));
        fprintf(stderr, "NGRAM_MEAN_ACCEPTED=%.3f\n", ng.mean_accepted());
        fprintf(stderr, "NGRAM_DFLASH_SKIPPED=%llu\n",
                static_cast<unsigned long long>(ng.dflash_skipped));
        fprintf(stderr, "NGRAM_CPU_US_PER_ROUND=%.3f\n", ng.cpu_us_per_round());
        fflush(stderr);
    }
    if (!impl_->config.dflash_enabled || !impl_->config.dflash_adaptive) {
        return;
    }
    const auto& t = impl_->dflash_stats;
    const float rounds = static_cast<float>(t.rounds);
    const double lane_rounds = static_cast<double>(t.full_accepts) + t.partial_accepts;
    const double mean = lane_rounds > 0.0 ? t.accepted_drafts / lane_rounds : 0.0;
    const double full_rate = lane_rounds > 0.0 ? t.full_accepts / lane_rounds : 0.0;
    const double acceptance = t.proposed_drafts ? static_cast<double>(t.accepted_drafts) / t.proposed_drafts : 0.0;
    fprintf(stderr, "DFLASH2_PROPOSED_DRAFTS=%llu\n", static_cast<unsigned long long>(t.proposed_drafts));
    fprintf(stderr, "DFLASH2_ACCEPTANCE_RATE=%.6f\n", acceptance);
    const float emitted =
        t.rounds > 0u ? static_cast<float>(t.generated_tokens) / rounds : 0.0f;
    if (impl_->config.dflash_adaptive && t.adaptive_rounds != 0u) {
        fprintf(stderr, "DFLASH2_ADAPTIVE rounds=%llu actual_tps=%.3f\n",
                static_cast<unsigned long long>(t.adaptive_rounds),
                t.adaptive_actual_ms > 0.0
                    ? 1000.0 * t.adaptive_actual_tokens / t.adaptive_actual_ms : 0.0);
        for (std::size_t k = 0; k < t.adaptive_k_counts.size(); ++k) {
            fprintf(stderr, "DFLASH2_ADAPTIVE_K k=%zu count=%llu\n", k,
                    static_cast<unsigned long long>(t.adaptive_k_counts[k]));
        }
    }
    fprintf(stderr, "DFLASH2_GDN_MODE=compact\n");
    fprintf(stderr, "DFLASH2_GDN_HISTORY_BYTES=%llu\n",
            static_cast<unsigned long long>(t.gdn_history_bytes));
    fprintf(stderr, "DFLASH2_GDN_SNAPSHOT_BYTES=%llu\n",
            static_cast<unsigned long long>(t.gdn_snapshot_bytes));
    fprintf(stderr, "DFLASH2_GDN_COMPACT_BYTES=%llu\n",
            static_cast<unsigned long long>(t.gdn_compact_bytes));
    fprintf(stderr, "DFLASH2_ROUNDS=%u\n", t.rounds);
    fprintf(stderr, "DFLASH2_ACCEPTED_DRAFTS=%u\n", t.accepted_drafts);
    fprintf(stderr, "DFLASH2_MEAN_ACCEPTED=%.3f\n", mean);
    fprintf(stderr, "DFLASH2_FULL_ACCEPT_RATE=%.3f\n", full_rate);
    fprintf(stderr, "DFLASH2_EMITTED_PER_ROUND=%.3f\n", emitted);
    fprintf(stderr, "DFLASH2_GENERATED_TOKENS=%u\n", t.generated_tokens);
    fprintf(stderr, "DFLASH2_ROUND_MS=%.3f\n", t.round_ms);
    if (t.rounds > 0u) {
        const double count = static_cast<double>(t.rounds);
        fprintf(stderr,
                "DFLASH2_STAGE round=%.3f draft=%.3f draft_gpu=%.3f draft_d2h=%.3f "
                "proposal_wait=%.3f proposal_copy=%.3f gdn_snapshot=%.3f verify=%.3f "
                "verify_gpu=%.3f decision_wait=%.3f decision_copy=%.3f "
                "gdn_restore=%.3f rerun=%.3f commit=%.3f\n",
                t.round_ms / count, t.draft_ms / count, t.draft_gpu_ms / count,
                t.draft_d2h_ms / count, t.proposal_wait_ms / count,
                t.proposal_copy_ms / count, t.gdn_snapshot_ms / count,
                t.verify_ms / count, t.verify_gpu_ms / count, t.decision_wait_ms / count,
                t.decision_copy_ms / count, t.gdn_restore_ms / count, t.rerun_ms / count,
                t.commit_ms / count);
        fprintf(stderr, "DFLASH2_VERIFY_ROWS_PER_ROUND=%.3f\n",
                static_cast<double>(t.verify_rows) / count);
    }
    for (uint32_t b = 0; b < runtime::kDFlash2PositionBuckets; ++b) {
        const runtime::DFlash2PositionStats& p = t.position[b];
        const uint32_t lo = b * runtime::kDFlash2PositionBucketTokens;
        const uint32_t hi = (b + 1u) * runtime::kDFlash2PositionBucketTokens;
        const float bucket_rounds = static_cast<float>(p.rounds);
        const float bucket_mean =
            p.rounds > 0u ? static_cast<float>(p.accepted_drafts) / bucket_rounds : 0.0f;
        const float bucket_emitted =
            p.rounds > 0u ? static_cast<float>(p.generated_tokens) / bucket_rounds : 0.0f;
        const double bucket_round_ms =
            p.rounds > 0u ? p.round_ms / static_cast<double>(p.rounds) : 0.0;
        fprintf(stderr,
                "DFLASH2_POSITION=%u-%u ROUNDS=%u ACCEPTED=%u MEAN_ACCEPTED=%.3f "
                "EMITTED_PER_ROUND=%.3f ROUND_MS=%.3f\n",
                lo, hi, p.rounds, p.accepted_drafts, bucket_mean, bucket_emitted,
                bucket_round_ms);
    }
    fflush(stderr);
}

}  // namespace shelf::engine
