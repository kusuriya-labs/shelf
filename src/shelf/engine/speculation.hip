#include <shelf/engine/speculation.h>

#include "compute_session_impl.h"

#include <shelf/models/loaded_model.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_abi.h>
#include <optional>
#include <shelf/runtime/dflash2/dflash2_adaptive_state.h>
#include <shelf/runtime/dflash2/dflash2_session_pool.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/dflash2/context_state.h>
#include <shelf/runtime/dflash2/executor.h>
#include <shelf/runtime/dflash2/tp_proposal.h>
#include <shelf/runtime/dflash2/weights.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/decode_backend.h>
#include <shelf/runtime/executor.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/spec/online_ngram.h>
#include <shelf/runtime/runtime_request.h>
#include <shelf/components/spec/speculative_budget.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace shelf::engine {
namespace {

void add_u(SpeculationResult& result, const char* key, unsigned long long value,
           const char* format = "%llu") {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), format, value);
    result.stats.push_back(SpeculationMetric{key, buffer});
}

void add_d(SpeculationResult& result, const char* key, double value, int precision) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.*f", precision, value);
    result.stats.push_back(SpeculationMetric{key, buffer});
}

double elapsed_ms(std::chrono::steady_clock::time_point begin,
                  std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool serial_greedy_verify(const runtime::Executor& executor, bool moe_model,
                          const scheduling::SamplingConfig& sampling,
                          const scheduling::PostThinkingSampling& post_thinking) {
    return sampling.temperature == 0.0f &&
           (!post_thinking.enabled || post_thinking.sampling.temperature == 0.0f) &&
           (executor.config.custom_decode.prefer_full_prefill_without_prefix_cache || moe_model) &&
           env_flag_enabled("SHELF_MOE_SERIAL_VERIFY");
}

void append_ngram_metrics(SpeculationResult& result,
                          const runtime::OnlineNgramMatcher& matcher) {
    if (!matcher.config().enabled) return;
    const runtime::OnlineNgramStats& s = matcher.stats();
    add_u(result, "NGRAM_ROUNDS", s.rounds);
    add_u(result, "NGRAM_HITS", s.hits);
    add_u(result, "NGRAM_TAILS", s.hybrid_tails);
    add_u(result, "NGRAM_RESUMED", s.resumed);
    add_u(result, "NGRAM_ACCEPTED_DRAFTS", s.accepted_drafts);
    add_d(result, "NGRAM_MEAN_ACCEPTED", s.mean_accepted(), 3);
    add_u(result, "NGRAM_DFLASH_SKIPPED", s.dflash_skipped);
    add_d(result, "NGRAM_CPU_US_PER_ROUND", s.cpu_us_per_round(), 3);
}

}  // namespace

Result<SpeculationResult> SpeculationRunner::run_mtp(
    ComputeSession& session, const std::vector<int32_t>& prompt_ids,
    unsigned long max_new_tokens, uint32_t mtp_drafts,
    const scheduling::SamplingConfig& sampling,
    const scheduling::PostThinkingSampling& post_thinking) {
    ComputeSession::Impl& impl = *session.impl_;
    const Status post_status = scheduling::validate_post_thinking_sampling(
        post_thinking, impl.executor().model.geometry.vocab_size);
    if (!post_status.ok()) return post_status;
    runtime::ScopedJaLangMixTables guard_tables(impl.langmix_);
    runtime::ScopedLogitBiasTables bias_tables(impl.logit_bias_);
    runtime::Executor& executor = impl.executor();
    auto& slot_pool = impl.slot_pool();
    auto& gdn_pool = impl.gdn_pool();
    auto& kv_pool = impl.kv_pool();
    auto& arena = impl.arena();
    const hipStream_t stream = impl.stream();
    const auto& text_config = impl.model().hybrid_config();

    const uint32_t max_seq = impl.config_.max_seq_len;
    auto sequence_result = shelf::state::create_paged_sequence_state(
        slot_pool, gdn_pool, kv_pool, max_seq, stream);
    if (!sequence_result.ok()) return sequence_result.status();
    shelf::state::PagedSequenceState sequence = sequence_result.release();

    shelf::runtime::mtp::MtpDrafterConfig drafter_config;
    drafter_config.require_exact_logits = impl.config_.require_exact_logits;
    drafter_config.serial_verify =
        serial_greedy_verify(executor, impl.model().runs_grouped_experts(), sampling,
                             post_thinking);
    drafter_config.num_drafts = mtp_drafts;
    drafter_config.copy_drafts = impl.config_.mtp_verify_extra_drafts();
    drafter_config.window_tokens = static_cast<uint32_t>(impl.config_.mtp_window);
    drafter_config.sink_tokens = static_cast<uint32_t>(impl.config_.mtp_sink);
    drafter_config.max_seq_len = max_seq;
    drafter_config.page_tokens = impl.config_.page_tokens;
    drafter_config.max_batch_rows = std::min(
        executor.config.max_batch_rows, shelf::runtime::mtp::kMtpMaxPrefillRows);
    drafter_config.kv_dtype =
        shelf::runtime::mtp::mtp_drafter_kv_dtype(impl.config_.kv_cache_dtype);
    if (impl.config_.rope_profile.has_value()) {
        drafter_config.rope_profile = *impl.config_.rope_profile;
    }
    const shelf::weights::MatrixWeight* lm_head_override = nullptr;
    if (auto* tp = impl.tp_coordinator_; tp != nullptr && tp->tp_size() > 0) {
        auto& private_lm_head = tp->rank(0).private_lm_head();
        if (private_lm_head.rows != 0u) lm_head_override = &private_lm_head;
    }
    std::vector<shelf::runtime::mtp::MtpDrafterInput> rank_inputs;
    shelf::runtime::mtp::MtpDrafterInput leader_input;
    auto* tp = impl.tp_coordinator_;
    const bool per_rank_mtp =
        tp != nullptr && tp->tp_size() > 0 && tp->rank(0).rank_model() != nullptr &&
        tp->rank(0).rank_model()->mtp_uses_per_rank_input();
    if (per_rank_mtp) {
        const int rank_count = tp->tp_size();
        rank_inputs.reserve(static_cast<std::size_t>(rank_count));
        for (int r = 0; r < rank_count; ++r) {
            auto& rank = tp->rank(static_cast<std::size_t>(r));
            auto per_rank = drafter_config;
            per_rank.local_kv_heads = rank.context().local_key_value_heads;
            auto input = rank.rank_model()->mtp_drafter_input(per_rank);
            if (!input.ok()) {
                (void)shelf::state::release_paged_sequence_state(sequence, stream);
                return input.status();
            }
            rank_inputs.push_back(std::move(input.value()));
        }
        drafter_config.local_kv_heads = tp->rank(0).context().local_key_value_heads;
    } else {
        auto input = impl.model().mtp_drafter_input(drafter_config, lm_head_override);
        if (!input.ok()) {
            (void)shelf::state::release_paged_sequence_state(sequence, stream);
            return input.status();
        }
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
    const std::size_t arena_mark = arena.used();
    auto release_draft_storage = [&]() -> Status {
        if (tp != nullptr || arena.used() == arena_mark) return Status::make_ok();
        Status cleared = runtime::executor_clear_graphs(executor);
        if (!cleared.ok()) return cleared;
        return arena.rewind(arena_mark, stream);
    };
    auto drafter_result = shelf::runtime::mtp::create_mtp_drafter(
        drafter_input, &executor, gdn_pool, arena, stream, drafter_config,
        extra_ranks.empty() ? nullptr : &extra_ranks, tp);
    if (!drafter_result.ok()) {
        (void)shelf::state::release_paged_sequence_state(sequence, stream);
        const Status storage = release_draft_storage();
        return storage.ok() ? drafter_result.status() : storage;
    }
    std::unique_ptr<shelf::runtime::mtp::MtpDrafter> drafter =
        drafter_result.release();
    if (tp != nullptr) {
        Status mirrored = tp->on_sequence_created(sequence);
        if (!mirrored.ok()) {
            (void)shelf::runtime::mtp::mtp_drafter_shutdown(*drafter, stream);
            drafter.reset();
            (void)shelf::state::release_paged_sequence_state(sequence, stream);
            return mirrored;
        }
    }
    auto cleanup = [&]() {
        Status first = shelf::runtime::mtp::mtp_drafter_shutdown(*drafter, stream);
        drafter.reset();
        if (tp != nullptr) {
            Status mirrored = tp->on_sequence_released(sequence);
            if (first.ok()) first = mirrored;
        }
        Status released = shelf::state::release_paged_sequence_state(sequence, stream);
        if (first.ok()) first = released;
        if (!first.ok()) return first;
        return release_draft_storage();
    };

    const auto t_prefill_start = std::chrono::steady_clock::now();
    const uint32_t mtp_boundary =
        (impl.model().runs_grouped_experts() || executor.config.custom_decode.prefer_full_prefill_without_prefix_cache) && session.prefix_cache_active()
        ? runtime::dflash2_prefill_tail_position(prompt_ids.size(), impl.config_.page_tokens) : 0u;
    scheduling::SamplingConfig base_sampling = sampling;
    scheduling::PostThinkingSamplingState post_state;
    post_state.reset_for_prompt(post_thinking, prompt_ids.data(), prompt_ids.size());
    runtime::JaLangMixRequestState langmix;
    const bool langmix_enabled = runtime::ja_langmix_guard_enabled();
    if (langmix_enabled) {
        langmix.reset_for_prompt(prompt_ids, post_thinking.enabled ? post_thinking.close_token : -1);
        base_sampling.langmix_guard_flags = langmix.active_flags();
    }
    std::optional<runtime::gpu_mcu::sampling::InWgpSamplingState> constrained;
    uint32_t accept_state = 0u;
    if (executor.config.prepare_mcu_sampling != nullptr) {
        if (tp != nullptr || post_thinking.enabled || sampling.temperature != 0.0f ||
            runtime::logit_bias_enabled() || langmix_enabled || sampling.langmix_guard_flags != 0u) {
            cleanup();
            return Status::unsupported("MCU DRY/JSON requires single-GPU greedy sampling without guards or bias",
                                       __FILE__, __LINE__);
        }
        const auto prepared = executor.config.prepare_mcu_sampling(executor.mcu_mtp_runtime,
            executor.config.stop_tokens, executor.model.geometry.vocab_size,
            constrained.emplace(), drafter->dfa_version, accept_state);
        if (!prepared.ok()) {
            cleanup();
            return prepared;
        }
        constrained->presence.presence_penalty = sampling.presence_penalty;
        constrained->generation_limit = max_new_tokens;
        drafter->constrained_sampling = &*constrained;
    }
    scheduling::SamplingConfig prefill_sampling = post_state.resolve(base_sampling);
    auto prefill_result = shelf::runtime::mtp::mtp_spec_prefill(
        *drafter, executor, sequence, prompt_ids.data(),
        static_cast<uint32_t>(prompt_ids.size()), prefill_sampling, nullptr, nullptr, 0u, mtp_boundary);
    if (!prefill_result.ok()) {
        cleanup();
        return prefill_result.status();
    }
    int32_t pending = prefill_result.value().pending_token;
    SpeculationResult result;
    result.generated_ids.push_back(pending);
    post_state.ingest_token(pending);
    if (langmix_enabled) {
        langmix.ingest_token(pending);
        base_sampling.langmix_guard_flags = langmix.active_flags();
    }
    drafter->sampling = post_state.resolve(base_sampling);
    runtime::OnlineNgramMatcher ngram(impl.config_.ngram);
    if (impl.config_.ngram.enabled) {
        ngram.ingest_span(prompt_ids);
        ngram.ingest_timed(pending);
    }
    uint32_t decode_tokens = 0u;
    const auto t_prefill_end = std::chrono::steady_clock::now();

    const auto t_decode_start = std::chrono::steady_clock::now();
    bool finished = shelf::scheduling::is_stop_token(text_config.stop_tokens, pending);
    while (!finished && result.generated_ids.size() < max_new_tokens) {
        const uint32_t remaining =
            static_cast<uint32_t>(max_new_tokens - result.generated_ids.size());
        drafter->presence_tokens = result.generated_ids.data();
        drafter->presence_token_count = static_cast<uint32_t>(result.generated_ids.size());
        static const bool mcu_ngram_optin = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_NGRAM");
            return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
        }();
        if ((!impl.config_.ngram.enabled || mcu_ngram_optin) && !langmix_enabled &&
            post_state.stop_after_token() < 0) {
            std::vector<int32_t> hist_buf;
            std::span<const int32_t> hist_span(prompt_ids);
            if (result.generated_ids.size() > 1u) {
                hist_buf.reserve(prompt_ids.size() + result.generated_ids.size() - 1u);
                hist_buf.insert(hist_buf.end(), prompt_ids.begin(), prompt_ids.end());
                hist_buf.insert(hist_buf.end(), result.generated_ids.begin(),
                                result.generated_ids.end() - 1);
                hist_span = hist_buf;
            }
            const uint32_t mcu_mode = shelf::runtime::gpu_mcu::mcu_mtp_resolved_mode();
            const auto c1_policy = shelf::runtime::gpu_mcu::resolve_mcu_mtp_c1_auto_policy(
                drafter->num_drafts, !impl.config_.mtp_c1_auto_candidate(), mcu_mode,
                shelf::runtime::gpu_mcu::read_mcu_mtp_dyn_k_env(), impl.config_.spec_verify_budget);
            auto auto_res = shelf::runtime::mtp::mtp_spec_step_autonomous(
                *drafter, executor, sequence, pending, remaining, -1,
                hist_span, impl.config_.ngram.enabled, {},
                c1_policy.drafts, c1_policy.dyn_k, impl.config_.spec_verify_budget);
            if (!auto_res.ok()) {
                cleanup();
                return auto_res.status();
            }
            auto auto_out = auto_res.release();
            if (auto_out.executed) {
                for (int32_t tok : auto_out.emitted) {
                    result.generated_ids.push_back(tok);
                    if (impl.config_.ngram.enabled) {
                        ngram.ingest_timed(tok);
                    }
                    post_state.ingest_token(tok);
                    ++decode_tokens;
                }
                drafter->sampling = post_state.resolve(base_sampling);
                pending = auto_out.pending_token;
                finished = auto_out.finished;
                continue;
            }
        }
        const auto hits_before = ngram.stats().hits;
        auto step_result = shelf::runtime::mtp::mtp_spec_step(
            *drafter, executor, sequence, pending, remaining, nullptr, post_state.stop_after_token(),
            impl.config_.ngram.enabled ? &ngram : nullptr);
        if (!step_result.ok()) {
            cleanup();
            return step_result.status();
        }
        auto step = step_result.release();
        if (ngram.stats().hits != hits_before) {
            ngram.record_outcome(step.num_accepted);
        }
        for (uint32_t i = 0u; i < step.emitted_count; ++i) {
            result.generated_ids.push_back(step.emitted[i]);
            if (impl.config_.ngram.enabled) {
                ngram.ingest_timed(step.emitted[i]);
            }
            post_state.ingest_token(step.emitted[i]);
            if (langmix_enabled) {
                langmix.ingest_token(step.emitted[i]);
            }
            ++decode_tokens;
        }
        if (langmix_enabled) {
            base_sampling.langmix_guard_flags = langmix.active_flags();
        }
        drafter->sampling = post_state.resolve(base_sampling);
        pending = step.pending_token;
        finished = step.finished;
    }
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        cleanup();
        return Status::hip_error("hipStreamSynchronize", hipGetErrorString(sync_err),
                                 __FILE__, __LINE__);
    }
    const auto t_decode_end = std::chrono::steady_clock::now();

    if (drafter->constrained_sampling != nullptr) {
        add_u(result, "MTP_HOST_SAMPLING_STEPS", drafter->host_sampling_steps);
        if (constrained->dfa.enabled && constrained->dfa_current_state != accept_state) {
            cleanup();
            return Status::invalid_state("JSON object incomplete at generation limit", __FILE__, __LINE__);
        }
    }
    const auto& timing = drafter->timing;
    const float mean_accepted = timing.rounds > 0u
        ? static_cast<float>(timing.accepted_drafts) / static_cast<float>(timing.rounds)
        : 0.0f;
    const float full_rate = timing.rounds > 0u
        ? static_cast<float>(timing.full_accepts) / static_cast<float>(timing.rounds)
        : 0.0f;
    const float emitted_per_round = timing.rounds > 0u
        ? static_cast<float>(timing.generated_tokens) / static_cast<float>(timing.rounds)
        : 0.0f;
    add_u(result, "MTP_DRAFTS", drafter_config.num_drafts);
    add_u(result, "MTP_ROUNDS", timing.rounds);
    if (executor.mcu_mtp_runtime != nullptr) {
        add_u(result, "MTP_MCU_AUTO_ROUNDS", timing.mcu_auto_rounds);
        add_u(result, "MTP_MCU_VERIFY_ROUNDS", timing.mcu_verify_rounds);
    }
    add_u(result, "MTP_FULL_ACCEPTS", timing.full_accepts);
    add_u(result, "MTP_PARTIAL_ACCEPTS", timing.partial_accepts);
    add_u(result, "MTP_ACCEPTED_DRAFTS", timing.accepted_drafts);
    add_d(result, "MTP_MEAN_ACCEPTED", mean_accepted, 3);
    add_d(result, "MTP_FULL_ACCEPT_RATE", full_rate, 3);
    add_d(result, "MTP_EMITTED_PER_ROUND", emitted_per_round, 3);
    add_u(result, "MTP_VERIFY_ROWS", timing.verify_rows);
    add_u(result, "MTP_GDN_RESTORES", timing.gdn_restores);
    add_d(result, "MTP_DRAFT_MS", timing.draft_ms, 2);
    add_d(result, "MTP_VERIFY_MS", timing.verify_ms, 2);
    add_d(result, "MTP_GDN_RESTORE_MS", timing.gdn_restore_ms, 2);
    add_d(result, "MTP_COMPACT_REPLAY_MS", timing.compact_replay_ms, 2);
    add_d(result, "MTP_ROUND_MS", timing.round_ms, 2);
    append_ngram_metrics(result, ngram);

    Status released = cleanup();
    if (!released.ok()) return released;

    result.decode_tokens = decode_tokens;
    result.prefill_ms = elapsed_ms(t_prefill_start, t_prefill_end);
    result.decode_ms = elapsed_ms(t_decode_start, t_decode_end);
    return result;
}

Result<SpeculationResult> SpeculationRunner::run_dflash2(
    ComputeSession& session, const std::vector<int32_t>& prompt_ids,
    unsigned long max_new_tokens, const runtime::DFlash2Config& dflash_config,
    unsigned long dflash2_drafts, bool adaptive, bool dflash2_tree,
    unsigned long dflash2_tree_extra, unsigned long dflash2_tree_budget,
    const scheduling::SamplingConfig& sampling,
    const scheduling::PostThinkingSampling& post_thinking) {
    ComputeSession::Impl& impl = *session.impl_;
    const Status post_status = scheduling::validate_post_thinking_sampling(
        post_thinking, impl.executor().model.geometry.vocab_size);
    if (!post_status.ok()) return post_status;
    runtime::ScopedJaLangMixTables guard_tables(impl.langmix_);
    runtime::ScopedLogitBiasTables bias_tables(impl.logit_bias_);
    runtime::Executor& executor = impl.executor();
    const auto& model = impl.model();
    auto& slot_pool = impl.slot_pool();
    auto& gdn_pool = impl.gdn_pool();
    auto& kv_pool = impl.kv_pool();
    auto& arena = impl.arena();
    const hipStream_t stream = impl.stream();
    const auto& text_config = model.hybrid_config();
    runtime::TpCoordinator* tp_coord = impl.tp_coordinator_;
    std::vector<runtime::DFlash2GdnRankBinding> rank_bindings;
    if (tp_coord != nullptr) {
        rank_bindings.reserve(static_cast<std::size_t>(tp_coord->tp_size()));
        for (int r = 0; r < tp_coord->tp_size(); ++r) {
            auto& rank = tp_coord->rank(static_cast<std::size_t>(r));
            rank_bindings.push_back(runtime::DFlash2GdnRankBinding{
                &rank.gdn_pool(), &rank.arena(), rank.stream(), rank.device_id(),
                &rank.executor().host_model_state, &rank.executor()});
        }
    }

    if (impl.config_.dflash2_model_dir.empty()) {
        return Status::invalid_state("dflash2 model dir missing", __FILE__, __LINE__);
    }
    auto dflash_weights_result = runtime::dflash2::load_dflash2_weights(
        impl.config_.dflash2_model_dir, dflash_config, arena, stream, {});
    if (!dflash_weights_result.ok()) return dflash_weights_result.status();
    runtime::dflash2::DFlash2Weights dflash_weights = dflash_weights_result.release();

    const uint32_t max_seq = impl.config_.max_seq_len;
    const shelf::weights::MatrixWeight* private_lm_head = nullptr;
    const shelf::weights::MatrixWeight* private_embed = nullptr;
    auto* tp = impl.tp_coordinator_;
    const auto* tp_rank0_model =
        tp != nullptr && tp->tp_size() > 0 ? tp->rank(0).rank_model() : nullptr;
    const bool tp_sharded =
        impl.config_.tp > 1 ||
        (tp_rank0_model != nullptr && tp_rank0_model->lm_head() != nullptr &&
         tp_rank0_model->lm_head()->partition.has_value());
    if (tp_sharded) {
        if (tp == nullptr || tp->tp_size() == 0) {
            return Status::invalid_state("private target weights unavailable", __FILE__,
                                         __LINE__);
        }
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
    std::unique_ptr<runtime::dflash2::DFlash2TpProposal> tp_proposal;
    shelf::kernel::EmbeddingShardTable embed_config_shards{};
    std::vector<const shelf::weights::MatrixWeight*> head_shards;
    uint32_t head_vocab_offset = 0;
    uint32_t head_local_vocab = 0;
    if (tp_sharded) {
        bool sharded = tp != nullptr;
        for (int r = 0; sharded && r < tp->tp_size(); ++r) {
            const auto* head = tp->rank(static_cast<std::size_t>(r)).rank_model()->lm_head();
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
            proposal_config.top_k = static_cast<uint32_t>(dflash_config.selector_top_k);
            proposal_config.hidden_stride = static_cast<uint32_t>(dflash_config.hidden_size);
            const char* df_coarse_tp = std::getenv("SHELF_DFLASH2_COARSE_HEAD");
            proposal_config.max_rows = static_cast<uint32_t>(dflash_config.block_size);
            proposal_config.enable_coarse_head =
                !impl.config_.require_exact_logits &&
                (df_coarse_tp == nullptr || std::strcmp(df_coarse_tp, "0") != 0);
            auto proposal_result =
                runtime::dflash2::DFlash2TpProposal::create(proposal_config);
            if (!proposal_result.ok()) return proposal_result.status();
            tp_proposal = std::make_unique<runtime::dflash2::DFlash2TpProposal>(
                proposal_result.release());
            head_vocab_offset = offsets[0];
            head_local_vocab = proposal_config.local_vocab;
            shelf::kernel::EmbeddingShardTable embed_shards{};
            const auto ranks = tp_proposal->shard_ranks();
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
    const char* df_coarse = std::getenv("SHELF_DFLASH2_COARSE_HEAD");
    if (!impl.config_.require_exact_logits && !tp_sharded && (df_coarse == nullptr || std::strcmp(df_coarse, "0") != 0)) {
        draft_config.coarse_head_bytes = impl.config_.dflash2_coarse_bytes;
        if (executor.head_screen_source != nullptr &&
            executor.head_screen_mode != shelf::kernel::HeadScreenMode::Off) {
            draft_config.shared_head_screen_codes = executor.head_screen_codes.data<void>();
            draft_config.shared_head_screen_scales = executor.head_screen_scales.data<uint16_t>();
            draft_config.shared_head_screen_source = executor.head_screen_source;
            draft_config.shared_head_screen_mode = executor.head_screen_mode;
            draft_config.shared_head_screen_hot = executor.head_screen_hot;
        }
    }
    draft_config.init_stream = stream;
    draft_config.max_prefill_feature_rows = impl.config_.dflash2_prefill_rows;
    draft_config.max_rows = static_cast<uint32_t>(dflash_config.block_size);
    draft_config.max_context_rows = static_cast<uint32_t>(dflash_config.sliding_window);
    draft_config.proposal_distributor = tp_proposal.get();
    draft_config.need_proposal_normalizers =
        dflash2_tree || dflash2_tree_extra != 0u || dflash2_tree_budget != 0u;
    draft_config.vocab_offset = head_vocab_offset;
    draft_config.local_vocab = head_local_vocab;
    draft_config.target_embed_shards = embed_config_shards;
    const shelf::weights::MatrixWeight* draft_embed = &model.embed_tokens();
    if (tp_sharded) {
        draft_embed = tp_proposal != nullptr
            ? tp->rank(0).rank_model()->embed_tokens()
            : private_embed;
    }
    draft_config.target_lm_head =
        tp_proposal != nullptr ? head_shards[0]
                               : (tp_sharded ? private_lm_head : &model.lm_head());
    draft_config.target_embed_tokens = draft_embed;
    draft_config.target_output_multiplier = model.capabilities().output_multiplier;
    draft_config.target_final_logit_softcapping = model.capabilities().final_logit_softcapping;
    auto draft_result = runtime::dflash2::create_dflash2_executor(
        dflash_config, dflash_weights, arena, draft_config);
    if (!draft_result.ok()) return draft_result.status();
    runtime::dflash2::DFlash2Executor draft = draft_result.release();

    auto sequence_result = shelf::state::create_paged_sequence_state(
        slot_pool, gdn_pool, kv_pool, max_seq, stream);
    if (!sequence_result.ok()) {
        (void)runtime::dflash2::dflash2_executor_shutdown(draft);
        return sequence_result.status();
    }
    shelf::state::PagedSequenceState sequence = sequence_result.release();
    auto release_sequence = [&]() {
        if (tp_coord != nullptr) {
            (void)tp_coord->on_sequence_released(sequence);
        }
        (void)shelf::state::release_paged_sequence_state(sequence, stream);
    };
    if (tp_coord != nullptr) {
        const shelf::Status mirror_st = tp_coord->on_sequence_created(sequence);
        if (!mirror_st.ok()) {
            release_sequence();
            (void)runtime::dflash2::dflash2_executor_shutdown(draft);
            return mirror_st;
        }
    }

    auto context_result =
        runtime::dflash2::create_dflash2_context_state(dflash_config, arena, 0u);
    if (!context_result.ok()) {
        release_sequence();
        (void)runtime::dflash2::dflash2_executor_shutdown(draft);
        return context_result.status();
    }
    runtime::dflash2::DFlash2ContextState context = context_result.release();

    runtime::DFlash2SpecDecoderConfig decoder_config;
    decoder_config.num_drafts = static_cast<uint32_t>(dflash2_drafts);
    decoder_config.copy_drafts = impl.config_.hybrid_copy_drafts();
    const uint32_t single_verify_budget = dflash2_tree ? 0u
        : runtime::effective_dflash2_verify_budget(
              executor.verify_batch_row_budget(), executor.config.max_batch_rows,
              impl.config_.spec_verify_budget);
    const uint32_t draft_cap = runtime::DFlash2AdaptiveController::verify_budget_draft_cap(
        1u, single_verify_budget);
    // アンカーだけのときもデコーダーの作業領域には 1 候補分を確保する。
    decoder_config.num_drafts = std::min(decoder_config.num_drafts, std::max(1u, draft_cap));
    decoder_config.copy_drafts = std::min(decoder_config.copy_drafts, draft_cap);
    decoder_config.tree = dflash2_tree;
    decoder_config.sampled_ids_only = impl.config_.sampled_ids_only && !impl.config_.require_exact_logits;
    decoder_config.tree_extra = static_cast<uint32_t>(dflash2_tree_extra);
    decoder_config.tree_budget = static_cast<uint32_t>(dflash2_tree_budget);
    decoder_config.eos_tokens = text_config.stop_tokens;
    decoder_config.host_token_ids = impl.config_.dflash2_host_token_ids;
    decoder_config.serial_verify = !dflash2_tree &&
        serial_greedy_verify(executor, model.runs_grouped_experts(), sampling, post_thinking);
    auto decoder_result = runtime::create_dflash2_spec_decoder(
        executor, draft, context, sequence, gdn_pool, arena, decoder_config, stream,
        rank_bindings.empty() ? nullptr : &rank_bindings, tp_coord);
    if (!decoder_result.ok()) {
        (void)runtime::dflash2::dflash2_context_shutdown(context);
        release_sequence();
        (void)runtime::dflash2::dflash2_executor_shutdown(draft);
        return decoder_result.status();
    }
    runtime::DFlash2SpecDecoder decoder = decoder_result.release();
    runtime::DFlash2SpecTiming timing;
    decoder.timing = &timing;
    scheduling::SamplingConfig base_sampling = sampling;
    scheduling::PostThinkingSamplingState post_state;
    post_state.reset_for_prompt(post_thinking, prompt_ids.data(), prompt_ids.size());
    runtime::JaLangMixRequestState langmix;
    const bool langmix_enabled = runtime::ja_langmix_guard_enabled();
    if (langmix_enabled) {
        langmix.reset_for_prompt(prompt_ids, post_thinking.enabled ? post_thinking.close_token : -1);
        base_sampling.langmix_guard_flags = langmix.active_flags();
    }
    runtime::dflash2_spec_decoder_set_sampling(decoder, post_state.resolve(base_sampling));

    SpeculationResult result;
    uint32_t decode_tokens = 0u;

    const auto t_prefill_start = std::chrono::steady_clock::now();
    const uint32_t prompt_count = static_cast<uint32_t>(prompt_ids.size());
    const bool keep_tail = (model.runs_grouped_experts() || executor.config.custom_decode.prefer_full_prefill_without_prefix_cache)
        ? session.prefix_cache_active()
        : (impl.config_.prefix_cache || !impl.config_.ngram.enabled);
    const uint32_t tail_position = keep_tail
        ? runtime::dflash2_prefill_tail_position(prompt_count, impl.config_.page_tokens) : 0u;
    auto prefill_result = runtime::dflash2_spec_prefill(
        decoder, prompt_ids.data(), prompt_count, 0u, 0u, {}, tail_position);
    if (!prefill_result.ok()) {
        (void)runtime::dflash2_spec_decoder_shutdown(decoder);
        (void)runtime::dflash2::dflash2_context_shutdown(context);
        release_sequence();
        (void)runtime::dflash2::dflash2_executor_shutdown(draft);
        return prefill_result.status();
    }
    int32_t pending = prefill_result.value().pending_token;
    result.generated_ids.push_back(pending);
    post_state.ingest_token(pending);
    if (langmix_enabled) {
        langmix.ingest_token(pending);
        base_sampling.langmix_guard_flags = langmix.active_flags();
    }
    decoder.sampling = post_state.resolve(base_sampling);
    runtime::OnlineNgramMatcher ngram(impl.config_.ngram);
    if (impl.config_.ngram.enabled) {
        ngram.ingest_span(prompt_ids);
        ngram.ingest_timed(pending);
    }
    const auto t_prefill_end = std::chrono::steady_clock::now();

    const auto t_decode_start = std::chrono::steady_clock::now();
    runtime::DFlash2AdaptiveController controller(static_cast<uint32_t>(dflash2_drafts));
    std::vector<uint64_t> adaptive_counts(decoder_config.verify_drafts() + 1u);
    uint64_t adaptive_rounds = 0;
    uint64_t proposed_drafts = 0;
    bool finished = shelf::scheduling::is_stop_token(decoder_config.eos_tokens, pending);
    while (!finished && result.generated_ids.size() < max_new_tokens) {
        const uint32_t remaining =
            static_cast<uint32_t>(max_new_tokens - result.generated_ids.size());
        const uint32_t k = adaptive
            ? controller.apply_batch_limit(1u, single_verify_budget)
            : std::min(decoder_config.num_drafts, draft_cap);
        const auto hits_before = ngram.stats().hits;
        const int32_t stop_after = post_state.stop_after_token();
        decoder.presence_tokens = result.generated_ids.data();
        decoder.presence_token_count = static_cast<uint32_t>(result.generated_ids.size());
        auto step_result = dflash2_tree
            ? runtime::dflash2_spec_step_tree(decoder, pending, remaining, k, stop_after)
            : runtime::dflash2_spec_step(decoder, pending, remaining, 0u,
                                        nullptr, k, stop_after,
                                        impl.config_.ngram.enabled ? &ngram : nullptr);
        if (!step_result.ok()) {
            (void)runtime::dflash2_spec_decoder_shutdown(decoder);
            (void)runtime::dflash2::dflash2_context_shutdown(context);
            release_sequence();
            (void)runtime::dflash2::dflash2_executor_shutdown(draft);
            return step_result.status();
        }
        auto step = step_result.release();
        proposed_drafts += step.num_drafts;
        const bool used_copy = ngram.stats().hits != hits_before;
        if (used_copy) {
            ngram.record_outcome(step.num_accepted);
        }
        if (adaptive) {
            ++adaptive_rounds;
            ++adaptive_counts[step.num_drafts];
            controller.observe(step.num_accepted, step.num_drafts, used_copy, 1u, single_verify_budget);
        } else if (impl.config_.ngram.enabled && !used_copy) {
            controller.observe_fixed(step.num_accepted, step.num_drafts);
        }
        const bool was_post_thinking = post_state.active;
        for (uint32_t i = 0; i < step.emitted_count; ++i) {
            result.generated_ids.push_back(step.emitted[i]);
            if (impl.config_.ngram.enabled) {
                ngram.ingest_timed(step.emitted[i]);
            }
            post_state.ingest_token(step.emitted[i]);
            if (langmix_enabled) {
                langmix.ingest_token(step.emitted[i]);
            }
            ++decode_tokens;
        }
        if (adaptive && !was_post_thinking && post_state.active) {
            controller.on_phase_boundary();
        }
        if (langmix_enabled) {
            base_sampling.langmix_guard_flags = langmix.active_flags();
        }
        decoder.sampling = post_state.resolve(base_sampling);
        pending = step.pending_token;
        finished = step.finished;
    }
    hipError_t sync_error = hipStreamSynchronize(stream);
    if (sync_error != hipSuccess) {
        (void)runtime::dflash2_spec_decoder_shutdown(decoder);
        (void)runtime::dflash2::dflash2_context_shutdown(context);
        release_sequence();
        (void)runtime::dflash2::dflash2_executor_shutdown(draft);
        return Status::hip_error("hipStreamSynchronize", hipGetErrorString(sync_error),
                                 __FILE__, __LINE__);
    }
    const auto t_decode_end = std::chrono::steady_clock::now();

    if (adaptive) {
        const double actual_ms = elapsed_ms(t_decode_start, t_decode_end);
        char adaptive[128];
        std::snprintf(adaptive, sizeof(adaptive),
                      "rounds=%llu actual_tps=%.3f",
                      static_cast<unsigned long long>(adaptive_rounds),
                      actual_ms > 0.0 ? 1000.0 * decode_tokens / actual_ms : 0.0);
        result.stats.push_back(SpeculationMetric{"DFLASH2_ADAPTIVE", adaptive});
        char summary[128];
        std::snprintf(summary, sizeof(summary), "samples=%llu acc_ema=%.6f switches=%llu final_k=%u",
                      static_cast<unsigned long long>(controller.rounds), controller.acc_ema,
                      static_cast<unsigned long long>(controller.switches), controller.current_k);
        result.stats.push_back(SpeculationMetric{"DFLASH2_ADAPTIVE_SESSION", summary});
        for (std::size_t k = 0; k < adaptive_counts.size(); ++k) {
            char value[64];
            std::snprintf(value, sizeof(value), "k=%zu count=%llu", k,
                          static_cast<unsigned long long>(adaptive_counts[k]));
            result.stats.push_back(SpeculationMetric{"DFLASH2_ADAPTIVE_K", value});
        }
    }
    const float mean_accepted = timing.rounds > 0u
        ? static_cast<float>(timing.accepted_drafts) / static_cast<float>(timing.rounds)
        : 0.0f;
    const float full_rate = timing.rounds > 0u
        ? static_cast<float>(timing.full_accepts) / static_cast<float>(timing.rounds)
        : 0.0f;
    const float emitted_per_round = timing.rounds > 0u
        ? static_cast<float>(timing.generated_tokens) / static_cast<float>(timing.rounds)
        : 0.0f;
    add_u(result, "DFLASH2_DRAFTS", decoder_config.num_drafts);
    add_u(result, "DFLASH2_BLOCK_SIZE", dflash_config.block_size);
    add_u(result, "DFLASH2_ROUNDS", timing.rounds);
    add_u(result, "DFLASH2_FULL_ACCEPTS", timing.full_accepts);
    add_u(result, "DFLASH2_PARTIAL_ACCEPTS", timing.partial_accepts);
    add_u(result, "DFLASH2_GDN_HISTORY_BYTES", timing.gdn_history_bytes);
    add_u(result, "DFLASH2_GDN_SNAPSHOT_BYTES", decoder.gdn_snapshot_bytes);
    add_u(result, "DFLASH2_GDN_COMPACT_BYTES", decoder.gdn_compact_bytes);
    result.stats.push_back(SpeculationMetric{
        "DFLASH2_GDN_MODE", dflash2_tree ? "tree-history" : "compact"});
    add_u(result, "DFLASH2_ACCEPTED_DRAFTS", timing.accepted_drafts);
    if (!dflash2_tree) {
        add_u(result, "DFLASH2_PROPOSED_DRAFTS", proposed_drafts);
        add_d(result, "DFLASH2_ACCEPTANCE_RATE", proposed_drafts == 0u
            ? 0.0 : static_cast<double>(timing.accepted_drafts) / proposed_drafts, 6);
    }
    add_d(result, "DFLASH2_MEAN_ACCEPTED", mean_accepted, 3);
    add_d(result, "DFLASH2_FULL_ACCEPT_RATE", full_rate, 3);
    add_d(result, "DFLASH2_EMITTED_PER_ROUND", emitted_per_round, 3);
    add_d(result, "DFLASH2_DRAFT_MS", timing.draft_ms, 2);
    add_d(result, "DFLASH2_D2H_MS", timing.draft_d2h_ms, 2);
    add_d(result, "DFLASH2_DRAFT_GPU_MS", timing.draft_gpu_ms, 2);
    add_d(result, "DFLASH2_PROPOSAL_WAIT_MS", timing.proposal_wait_ms, 2);
    add_d(result, "DFLASH2_PROPOSAL_COPY_MS", timing.proposal_copy_ms, 2);
    add_d(result, "DFLASH2_VERIFY_MS", timing.verify_ms, 2);
    add_d(result, "DFLASH2_VERIFY_GPU_MS", timing.verify_gpu_ms, 2);
    add_d(result, "DFLASH2_DECISION_WAIT_MS", timing.decision_wait_ms, 2);
    add_d(result, "DFLASH2_DECISION_D2H_MS", timing.decision_copy_ms, 2);
    add_u(result, "DFLASH2_DEVICE_TOKEN_BRIDGE",
          decoder.device_token_bridge && !dflash2_tree ? 1 : 0);
    add_d(result, "DFLASH2_RERUN_MS", timing.rerun_ms, 2);
    add_d(result, "DFLASH2_TREE_SELECT_MS", timing.tree_select_ms, 2);
    if (timing.tree_probability_rows != 0u) {
        add_d(result, "DFLASH2_TREE_RESIDUAL_MASS",
              1.0 - timing.tree_retained_mass / timing.tree_probability_rows, 6);
    }
    add_d(result, "DFLASH2_TREE_WALK_MS", timing.tree_walk_ms, 2);
    add_d(result, "DFLASH2_TREE_COMMIT_MS", timing.tree_commit_ms, 2);
    add_d(result, "DFLASH2_TREE_RESTORE_MS", timing.tree_restore_ms, 2);
    add_d(result, "DFLASH2_TREE_GATHER_MS", timing.tree_gather_ms, 2);
    add_d(result, "DFLASH2_TREE_APPEND_MS", timing.tree_append_ms, 2);
    add_u(result, "DFLASH2_TREE_REPLAYS", timing.tree_replays);
    add_d(result, "DFLASH2_GDN_SNAPSHOT_MS", timing.gdn_snapshot_ms, 2);
    add_d(result, "DFLASH2_GDN_RESTORE_MS", timing.gdn_restore_ms, 2);
    add_d(result, "DFLASH2_COMMIT_MS", timing.dflash_commit_ms, 2);
    add_d(result, "DFLASH2_ROUND_MS", timing.round_ms, 2);
    append_ngram_metrics(result, ngram);

    (void)runtime::dflash2_spec_decoder_shutdown(decoder);
    (void)runtime::dflash2::dflash2_context_shutdown(context);
    release_sequence();
    (void)runtime::dflash2::dflash2_executor_shutdown(draft);

    result.decode_tokens = decode_tokens;
    result.prefill_ms = elapsed_ms(t_prefill_start, t_prefill_end);
    result.decode_ms = elapsed_ms(t_decode_start, t_decode_end);
    return result;
}

}  // namespace shelf::engine
