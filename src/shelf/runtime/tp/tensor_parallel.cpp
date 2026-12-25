#include "tp_worker_start.h"
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <shelf/core/gpu/cleanup.h>
#include <shelf/weights/weight_bytes.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/size_format.h>
#include <shelf/runtime/request_handle.h>
#include <shelf/runtime/gdn_state_layout.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/dflash2/dflash2_spec_config.h>
#include <shelf/runtime/dflash2/proposal_shard.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/runtime/memory_plan.h>
#include <shelf/runtime/local_runtime_prepare.h>
#include <shelf/runtime/kv_pages.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_options.h>
#include <shelf/runtime/prefix_cache.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <thread>
#include <utility>

namespace shelf {
namespace runtime {

namespace {

using ::shelf::weights::add_matrix_bytes;

class RankReservations {
    struct Entry {
        TpRankRuntime* rank;
        PagedSequenceState* seq;
        std::uint32_t old_blocks;
    };
    std::vector<Entry> entries_;

public:
    Status rollback(Status cause) {
        Status first = Status::make_ok();
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
            auto scope = gpu::ScopedDevice::create(it->rank->device_id());
            const Status st = scope.ok()
                ? rollback_sequence_append(*it->seq, it->old_blocks, it->rank->stream())
                : scope.status();
            if (!st.ok()) {
                it->seq->mark_poisoned();
                if (first.ok()) first = st;
            }
        }
        if (!first.ok()) {
            return Status::invalid_state(("TP reservation rollback failed after " + cause.message() +
                                         ": " + first.message()).c_str(), __FILE__, __LINE__);
        }
        return cause;
    }

    Status acquire(const std::vector<std::unique_ptr<TpRankRuntime>>& ranks,
                   const std::vector<ScheduledBatch>& batches) {
        if (batches.empty() || batches.front().requests.empty()) return Status::make_ok();
        bool serialize = ranks.front()->kv_pool().is_tiered();
        if (!serialize) {
            const std::size_t req_count = batches.front().requests.size();
            for (const auto& rank : ranks) {
                const auto& kv = rank->kv_pool();
                if (kv.has_reclaimer() ||
                    kv.num_truly_free_pages() < batches.front().num_tokens) {
                    serialize = true;
                    break;
                }
                if (kv.dtype() == kernel::KVCacheDType::ROTG4 &&
                    kv.rotg4_format().sink_tokens > 0u && kv.page_tokens() > 0u) {
                    const std::uint32_t sink_pages_per_req =
                        (kv.rotg4_format().sink_tokens + kv.page_tokens() - 1u) / kv.page_tokens();
                    if (kv.num_free_sink_slots() < req_count * sink_pages_per_req) {
                        serialize = true;
                        break;
                    }
                }
            }
        }
        if (!serialize) return Status::make_ok();
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            auto& rank = *ranks[r];
            std::optional<gpu::ScopedDevice> scope;
            for (const auto& req : batches[r].requests) {
                auto* seq = req.sequence;
                if (!seq || !req.num_tokens || !seq->kv_pool()) continue;
                const auto old = static_cast<std::uint32_t>(seq->block_table.size());
                if (static_cast<std::uint64_t>(seq->position) + req.num_tokens <=
                    static_cast<std::uint64_t>(old) * seq->kv_pool()->page_tokens()) continue;
                if (!scope) {
                    auto created = gpu::ScopedDevice::create(rank.device_id());
                    if (!created.ok()) return rollback(created.status());
                    scope.emplace(created.release());
                }
                if (entries_.empty()) entries_.reserve(ranks.size() * batches.front().requests.size());
                entries_.push_back({&rank, seq, old});
                auto st = reserve_sequence_append(*seq, req.num_tokens, rank.stream());
                if (!st.ok()) return rollback(st);
            }
        }
        return Status::make_ok();
    }
};

std::size_t tp_inbox_bytes(const Executor& executor, uint32_t& argmax_rows) {
    const auto& spec = executor.config.direct_forward.plan_spec;
    std::size_t bytes = spec.tp_max_combine_bytes;
    if (spec.tp_has_vocab_argmax) {
        const uint32_t out_rows = executor.config.max_scheduled_output_rows != 0u
            ? executor.config.max_scheduled_output_rows
            : std::max<uint32_t>(1u, executor.config.max_scheduled_requests);
        if (tp_argmax_enabled()) {
            argmax_rows = std::max(argmax_rows, out_rows);
        }
        if (spec.logits_width != 0u) {
            const std::size_t vocab_bytes =
                static_cast<std::size_t>(out_rows) * spec.logits_width * sizeof(float);
            bytes = std::max(bytes, vocab_bytes);
        }
    }
    return bytes;
}

}

TpRankRuntime::~TpRankRuntime() noexcept {
    if (local_.device_id() >= 0) {
        auto scope = shelf::gpu::ScopedDevice::create(local_.device_id());
        (void)scope;
        (void)local_.shutdown();
        return;
    }
    (void)local_.shutdown();
}

struct TpRankRuntime::PreparedRank {
    std::unique_ptr<TpRankRuntime> rank;
    TpRankRuntimeConfig config;
    LocalRuntimePrepare prepared;
    TpRankMemoryPlan plan;
    std::size_t reserved = 0;
    std::uint32_t max_blocks_per_sequence = 0;
    state::GdnStatePoolLayout gdn_layout{};
    std::uint32_t attention_layers = 0;
    std::uint32_t local_kv_heads = 0;
    std::uint32_t head_dim = 0;
};

Result<std::unique_ptr<TpRankRuntime::PreparedRank>> TpRankRuntime::prepare(
    const TpRankRuntimeConfig& config) {
    if (!is_power_of_two_degree(config.tp_size)) {
        return Status::unsupported(
            "tp_size must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    if (config.tp_rank >= config.tp_size) {
        return Status::invalid_argument("tp_rank out of range", __FILE__, __LINE__);
    }
    if (config.max_scheduled_requests == 0 || config.max_seq_len == 0) {
        return Status::invalid_argument(
            "max_scheduled_requests and max_seq_len must be > 0", __FILE__, __LINE__);
    }
    if (config.arena == nullptr || config.stream == nullptr) {
        return Status::invalid_argument(
            "tp rank runtime requires a borrowed arena and stream", __FILE__, __LINE__);
    }

    auto scope = shelf::gpu::ScopedDevice::create(config.device_id);
    if (!scope.ok()) return scope.status();

    std::unique_ptr<TpRankRuntime> rank(new TpRankRuntime());

    gpu::GpuArena& arena = *config.arena;

    if (config.build_rank_model == nullptr) {
        return Status::invalid_argument(
            "tp rank runtime requires a rank model builder", __FILE__, __LINE__);
    }
    auto model_result = config.build_rank_model(config, arena, config.stream);
    if (!model_result.ok()) return model_result.status();
    rank->model_ = model_result.release();
    rank->local_.bind(config.device_id, config.stream, arena);

    const std::uint32_t max_blocks_per_sequence =
        kv_pages_for_context(config.max_seq_len, config.page_tokens);
    const KvGeometry kv_geometry = rank->kv_geometry();
    const std::uint32_t attention_layers = kv_geometry.num_attention_layers;
    const std::uint32_t local_kv_heads = kv_geometry.kv_heads;
    const std::uint32_t head_dim = kv_geometry.head_dim;

    const std::size_t kv_page_bytes = PagedKVPool::page_bytes(
        config.page_tokens, attention_layers, local_kv_heads, head_dim,
        config.kv_cache_dtype, config.rotg4_kv_format);
    if (kv_page_bytes == 0u) {
        return Status::invalid_state("KV page geometry is zero", __FILE__, __LINE__);
    }

    const state::GdnStatePoolLayout gdn_layout = rank->gdn_layout();

    if (config.load_private_weights && config.tp_rank == 0u) {
        Status private_status = config.load_private_weights(
            arena, config.stream, rank->private_lm_head_,
            rank->private_embed_tokens_);
        if (!private_status.ok()) return private_status;
    }
    const std::size_t used_after_weights = rank->arena().used();
    const std::size_t vision_reserve_bytes = config.vision_reserve_bytes;
    TpRankMemoryPlan plan;
    plan.target_weights = used_after_weights;
    plan.draft_weights = config.drafter_weights_bytes;

    Status pools = rank->local_.create_state_pools(
        config.max_scheduled_requests, max_blocks_per_sequence, gdn_layout);
    if (!pools.ok()) return pools;

    const shelf::weights::Exl3LinearShape exl3_linear_shape =
        rank->rank_model()->exl3_linear_shape();
    std::uint32_t exec_tokens = config.max_batch_rows;
    if (exec_tokens == 0) exec_tokens = config.max_seq_len;
    const std::uint32_t row_bucket_max =
        shelf::runtime::row_bucket_limit(shelf::runtime::RowBucket::R8192);
    if (exec_tokens > row_bucket_max) exec_tokens = row_bucket_max;
    if (exec_tokens == 0) exec_tokens = 1;

    ExecutorConfig exec_config;
    exec_config.max_batch_rows = exec_tokens;
    exec_config.max_scheduled_requests = config.max_scheduled_requests;
    exec_config.max_scheduled_output_rows = config.max_scheduled_output_rows;
    exec_config.target_hidden_taps = config.target_hidden_taps;
    exec_config.target_hidden_tap_count = config.target_hidden_tap_count;
    exec_config.tp_combine_f32 = config.tp_combine_f32;
    exec_config.emit_normed_token_hidden = config.emit_normed_token_hidden;
    exec_config.allocate_rope_positions = config.enable_vision;
    if (config.emit_normed_token_hidden) {
        const std::uint32_t width = rank->rank_model()->normed_token_hidden_width();
        if (width != 0u) exec_config.normed_token_hidden_width = width;
    }
    exec_config.max_context_tokens = config.max_seq_len + 1u;
    exec_config.rope_profile = config.rope_profile;
    exec_config.tp = &rank->context();
    exec_config.disable_head_screen = config.require_exact_logits || logit_bias_enabled();
    exec_config.exl3_linear_shape = exl3_linear_shape;

    auto definition_res = rank->rank_model()->build_model_definition(exec_config);
    if (!definition_res.ok()) return definition_res.status();
    auto exec_plan_res =
        plan_executor(std::move(definition_res.value()), config.max_scheduled_requests);
    if (!exec_plan_res.ok()) return exec_plan_res.status();
    ExecutorPlan exec_plan = exec_plan_res.release();

    const std::size_t arena_free_now =
        rank->arena().capacity() - rank->arena().used();
    std::size_t reserved = config.working_set_reserve_bytes;
    if (reserved == 0u) {
        reserved = exec_plan.arena_bytes;
        std::fprintf(stderr,
                     "MEMORY_PLAN auto tp rank %u: working set reserve %s (row bucket %u)\n",
                     static_cast<unsigned>(config.tp_rank),
                     gpu::format_gib(reserved).c_str(),
                     static_cast<unsigned>(exec_tokens));
    }
    reserved += vision_reserve_bytes;
    plan.workspace = reserved;
    if (config.prefix_cache) {
        PrefixCacheConfig prefix_config;
        prefix_config.checkpoints = config.prefix_checkpoints;
        prefix_config.capture_slots = config.max_scheduled_requests;
        prefix_config.spec_ring_bytes = config.prefix_spec_ring_bytes;
        prefix_config.strategy = config.prefix_strategy;
        prefix_config.policy = config.prefix_policy;
        prefix_config.slot_count = config.prefix_slot_count;
        prefix_config.save_interval = config.prefix_save_interval;
        prefix_config.auto_max_concurrent_requests = config.max_scheduled_requests;
        prefix_config.auto_max_seq_len = config.max_seq_len;
        if (prefix_config.strategy == PrefixCacheStrategy::Slot) {
            prefix_config.checkpoints = prefix_config.slot_count + 1u;
            prefix_config.capture_slots = 0u;
        }
        const PrefixCacheBytes prefix_bytes =
            prefix_cache_bytes(prefix_config, gdn_layout);
        reserved += prefix_bytes.total();
        const std::size_t capture_state =
            prefix_config.capture_slots == 0u
                ? 0u
                : rank->rank_model()->prefix_capture_reserve_bytes(
                      prefix_config.capture_slots);
        reserved += capture_state;
        plan.prefix_state = prefix_bytes.total();
        plan.prefix_capture = capture_state;
        std::fprintf(stderr, "MEMORY_PLAN tp rank %u weights: %s\n", config.tp_rank,
                     gpu::format_gib(plan.target_weights).c_str());
        std::fprintf(stderr, "MEMORY_PLAN tp prefix cache: %s (capture state %s)\n",
                     gpu::format_gib(prefix_bytes.total()).c_str(),
                     gpu::format_gib(capture_state).c_str());
    }
    if (config.drafter_config != nullptr) {
        DFlash2SpecDecoderConfig spec_config;
        spec_config.num_drafts = config.drafter_drafts == 0u ? 7u : config.drafter_drafts;
        spec_config.copy_drafts = config.drafter_copy_drafts;
        spec_config.tree = config.drafter_tree;
        spec_config.tree_extra = config.drafter_tree_extra;
        spec_config.tree_budget = config.drafter_tree_budget;
        const weights::MatrixWeight* family_head = rank->rank_model() != nullptr
            ? rank->rank_model()->dflash_target_head()
            : nullptr;
        const weights::MatrixWeight* drafter_head = family_head != nullptr
            ? family_head
            : &rank->private_lm_head();
        const std::size_t lm_head_k = config.drafter_lm_head_k != 0u
            ? config.drafter_lm_head_k
            : static_cast<std::size_t>(drafter_head->k_padded);
        const bool exl3_mul24_head = drafter_head->quant_spec ==
            quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
        const DFlash2Footprint footprint = config.drafter_footprint(
            *config.drafter_config, spec_config, rank->gdn_pool(),
            config.drafter_weights_bytes, lm_head_k,
            config.drafter_sessions == 0u ? config.max_scheduled_requests
                                          : config.drafter_sessions,
            config.drafter_prefill_rows, exl3_mul24_head, exec_plan);
        const auto* rank_head = rank->rank_model() != nullptr
            ? rank->rank_model()->lm_head()
            : nullptr;
        std::size_t tp_proposal_bytes = 0u;
        const bool is_rank0 = config.tp_rank == 0u;
        if (config.tp_size > 1u && rank_head != nullptr &&
            rank_head->partition.has_value()) {
            const std::size_t block_size =
                config.drafter_config->block_size == 0u ? 1u
                                                       : config.drafter_config->block_size;
            const uint32_t batch_rows = dflash2_batch_max_rows(
                block_size, spec_config.num_drafts,
                config.drafter_sessions == 0u ? config.max_scheduled_requests
                                              : config.drafter_sessions,
                config.max_scheduled_requests, spec_config.tree_budget,
                spec_config.copy_drafts);
            const uint32_t proposal_rows = std::max<uint32_t>(
                static_cast<uint32_t>(block_size), batch_rows);
            const bool coarse_head_enabled = !config.require_exact_logits;
            tp_proposal_bytes = dflash2::proposal_shard_bytes(
                *rank_head, proposal_rows, static_cast<uint32_t>(rank_head->rows),
                static_cast<uint32_t>(config.drafter_config->selector_top_k),
                coarse_head_enabled);
            if (!is_rank0) {
                tp_proposal_bytes += dflash2::proposal_peer_bytes(
                    proposal_rows, static_cast<uint32_t>(config.drafter_config->hidden_size));
            } else {
                tp_proposal_bytes += dflash2::proposal_leader_bytes(
                    rank_head->partition->count, proposal_rows,
                    static_cast<uint32_t>(config.drafter_config->selector_top_k));
            }
        }
        reserved += footprint.total() + tp_proposal_bytes;
        plan.draft_runtime = footprint.total() - footprint.draft_weights +
            tp_proposal_bytes;
        std::fprintf(stderr,
                     "MEMORY_PLAN tp drafter: weights %s scratch %s spec batch %s "
                     "session slot %s x %u tp proposal %s\n",
                     gpu::format_gib(footprint.draft_weights).c_str(),
                     gpu::format_gib(footprint.draft_scratch).c_str(),
                     gpu::format_gib(footprint.spec_batch).c_str(),
                     gpu::format_gib(footprint.session_slot).c_str(),
                     static_cast<unsigned>(footprint.sessions),
                     gpu::format_gib(tp_proposal_bytes).c_str());
    }
    if (config.mtp_batch.enabled && config.mtp_batch.max_requests != 0u) {
        const std::uint32_t world_rank = config.tp_rank;
        const std::size_t batch_bytes = config.mtp_reserve(
            *rank->rank_model(), rank->rank_model()->mtp_draft_geometry(), config.mtp_batch,
            gdn_layout, world_rank);
        reserved += batch_bytes;
        plan.draft_runtime += batch_bytes;
        plan.draft_runtime_mtp += batch_bytes;
        std::fprintf(stderr,
                     "MEMORY_PLAN tp mtp batch reserve: %s (%u slots)\n",
                     gpu::format_gib(batch_bytes).c_str(),
                     static_cast<unsigned>(config.mtp_batch.max_requests));
    }
    std::fprintf(stderr,
                 "MEMORY_PLAN tp rank %u reserve: workspace=%s prefix=%s (capture %s) "
                 "draft=%s total=%s\n",
                 static_cast<unsigned>(config.tp_rank),
                 gpu::format_gib(plan.workspace).c_str(),
                 gpu::format_gib(plan.prefix_bytes()).c_str(),
                 gpu::format_gib(plan.prefix_capture).c_str(),
                 gpu::format_gib(plan.draft_runtime).c_str(),
                 gpu::format_gib(reserved).c_str());
    std::fprintf(stderr,
                 "MEMORY_PLAN tp rank %u kv budget: free_after_weights=%s reserve=%s "
                 "kv_budget=%s page=%s\n",
                 static_cast<unsigned>(config.tp_rank),
                 gpu::format_gib(arena_free_now).c_str(),
                 gpu::format_gib(reserved).c_str(),
                 gpu::format_gib(arena_free_now > reserved ? arena_free_now - reserved : 0u)
                     .c_str(),
                 gpu::format_gib(kv_page_bytes).c_str());
    if (arena_free_now <= reserved) {
        return Status::insufficient_memory(
            "tp rank arena has " + gpu::format_gib(arena_free_now) +
                " free after weights but the runtime reserves " +
                gpu::format_gib(reserved) +
                " for the working set (raise --arena-gib or lower "
                "--working-set-reserve-gib)",
            __FILE__, __LINE__);
    }
    MemoryPlanInputs budget_inputs;
    budget_inputs.arena_capacity = rank->arena().capacity();
    budget_inputs.arena_used = rank->arena().used();
    budget_inputs.required_executor_bytes = exec_plan.arena_bytes;
    budget_inputs.explicit_workspace_reserve = config.working_set_reserve_bytes;
    budget_inputs.prefix_bytes = plan.prefix_bytes();
    budget_inputs.prefix_capture_bytes = plan.prefix_capture;
    budget_inputs.draft_runtime_bytes = plan.draft_runtime + plan.draft_weights;
    budget_inputs.mtp_reserve_bytes = plan.draft_runtime_mtp;
    budget_inputs.optional_reserve_bytes = vision_reserve_bytes;
    if (config.enable_vision) {
        std::fprintf(stderr, "MEMORY_PLAN tp rank %u vision_reserve_bytes=%zu\n",
                     static_cast<unsigned>(config.tp_rank), vision_reserve_bytes);
    }
    if (budget_inputs.safety_margin_bytes == 0u) {
        budget_inputs.safety_margin_bytes = tp_rank_safety_margin_bytes();
    }
    const std::size_t kv_aux_per_page = rank->rank_model()->kv_aux_bytes_per_page(
        config.kv_cache_dtype, config.page_tokens);
    const std::size_t kv_aux_fixed = rank->rank_model()->kv_aux_fixed_bytes(
        config.kv_cache_dtype, max_blocks_per_sequence, exec_tokens);
    if (kv_aux_per_page > 0u || kv_aux_fixed > 0u) {
        const std::size_t exec_reserve = budget_inputs.explicit_workspace_reserve != 0u
            ? budget_inputs.explicit_workspace_reserve
            : budget_inputs.required_executor_bytes;
        const std::size_t base_used =
            budget_inputs.arena_used +
            exec_reserve +
            budget_inputs.prefix_bytes +
            budget_inputs.draft_runtime_bytes +
            budget_inputs.optional_reserve_bytes +
            budget_inputs.safety_margin_bytes;
        const std::size_t avail_for_kv =
            budget_inputs.arena_capacity > base_used
                ? (budget_inputs.arena_capacity - base_used)
                : 0u;
        const std::size_t eff_page = kv_page_bytes + kv_aux_per_page;
        std::size_t est_pages =
            (avail_for_kv > kv_aux_fixed && eff_page > 0u)
                ? ((avail_for_kv - kv_aux_fixed) / eff_page)
                : 0u;
        if (config.kv_pool_pages != 0u && est_pages > config.kv_pool_pages) {
            est_pages = config.kv_pool_pages;
        }
        const std::size_t kv_aux_reserve =
            kv_aux_fixed + (est_pages + 64u) * kv_aux_per_page + 4096u;
        budget_inputs.optional_reserve_bytes += kv_aux_reserve;
        reserved += kv_aux_reserve;
        plan.workspace += kv_aux_reserve;
        std::fprintf(stderr, "MEMORY_PLAN tp rank %u kv_aux_reserve_bytes=%zu\n",
                     static_cast<unsigned>(config.tp_rank), kv_aux_reserve);
    }
    budget_inputs.page_tokens = config.page_tokens;
    budget_inputs.num_attention_layers = attention_layers;
    budget_inputs.kv_heads = local_kv_heads;
    budget_inputs.head_dim = head_dim;
    budget_inputs.dtype = config.kv_cache_dtype;
    budget_inputs.rotg4_format = config.rotg4_kv_format;
    budget_inputs.explicit_pages = config.kv_pool_pages;
    budget_inputs.requested_context_tokens =
        static_cast<std::uint64_t>(config.max_seq_len) + 1u;
    budget_inputs.allow_auto_shrink_context = config.allow_auto_shrink_context;
    budget_inputs.kv_vram_tokens = config.kv_vram_tokens;
    budget_inputs.kv_vram_sink_tokens = config.kv_vram_sink_tokens;
    budget_inputs.max_concurrent_requests = config.max_scheduled_requests;
    budget_inputs.kv_l2_cache = config.kv_l2_cache;
    runtime::LocalRuntimePrepareRequest prepare_request;
    prepare_request.plan = std::move(exec_plan);
    prepare_request.budget = std::move(budget_inputs);
    prepare_request.topology = MemoryTopology::TensorParallel;
    prepare_request.resident_target_weights = plan.target_weights;
    prepare_request.resident_draft_weights = plan.draft_weights;
    prepare_request.draft_runtime_mtp = plan.draft_runtime_mtp;
    prepare_request.prefix_enabled = config.prefix_cache;
    auto prepared = prepare_local_runtime(std::move(prepare_request));
    if (!prepared.ok()) return prepared.status();

    auto out = std::make_unique<PreparedRank>();
    out->rank = std::move(rank);
    out->config = config;
    out->prepared = prepared.release();
    out->plan = plan;
    out->reserved = reserved;
    out->max_blocks_per_sequence = max_blocks_per_sequence;
    out->gdn_layout = gdn_layout;
    out->attention_layers = attention_layers;
    out->local_kv_heads = local_kv_heads;
    out->head_dim = head_dim;
    return out;
}

Result<std::unique_ptr<TpRankRuntime>> TpRankRuntime::finalize(
    std::unique_ptr<PreparedRank> prepared_rank) {
    auto scope = shelf::gpu::ScopedDevice::create(prepared_rank->config.device_id);
    if (!scope.ok()) return scope.status();
    std::unique_ptr<TpRankRuntime> rank = std::move(prepared_rank->rank);
    const TpRankRuntimeConfig& config = prepared_rank->config;
    TpRankMemoryPlan plan = prepared_rank->plan;
    rank->kv_budget_bytes_ = prepared_rank->prepared.budget.kv_budget_bytes;
    plan.kv_tokens = prepared_rank->prepared.budget.usable_tokens;

    auto finalized = finalize_local_runtime(
        rank->local_, std::move(prepared_rank->prepared), config.max_scheduled_requests,
        prepared_rank->max_blocks_per_sequence, prepared_rank->gdn_layout, config.page_tokens,
        prepared_rank->attention_layers, prepared_rank->local_kv_heads,
        prepared_rank->head_dim, config.kv_cache_dtype, config.rotg4_kv_format);
    if (!finalized.ok()) return finalized.status();
    const MemoryPlanReport& local_plan = rank->local_.memory_plan();
    plan.kv = local_plan.kv;
    plan.kv_vram_tokens = local_plan.kv_vram_tokens;
    plan.kv_host_bytes = local_plan.kv_host_bytes;
    plan.kv_host_pages = local_plan.kv_host_pages;
    plan.far_lru_bytes = local_plan.far_lru_bytes;
    plan.far_lru_slots_per_layer = local_plan.far_lru_slots_per_layer;
    plan.far_lru_num_sets = local_plan.far_lru_num_sets;
    plan.far_lru_mode = local_plan.far_lru_mode;
    plan.far_lru_reason = local_plan.far_lru_reason;
    rank->local_.set_memory_plan(plan);

    std::fprintf(stderr,
                 "MEMORY_PLAN tp rank %u executor footprint: %s (reserve %s)\n",
                 static_cast<unsigned>(config.tp_rank),
                 gpu::format_gib(finalized.value()).c_str(),
                 gpu::format_gib(prepared_rank->reserved).c_str());

    return rank;
}

Result<std::unique_ptr<TpRankRuntime>> TpRankRuntime::create(
    const TpRankRuntimeConfig& config) {
    auto prepared = prepare(config);
    if (!prepared.ok()) return prepared.status();
    const auto& budget = prepared.value()->prepared.budget;
    if (budget.host_pages > 0u) {
        const std::size_t host_bytes =
            static_cast<std::size_t>(budget.host_pages) * budget.page_bytes;
        Status host_ok = check_host_kv_memory_budget(
            host_bytes, read_available_host_memory_bytes());
        if (!host_ok.ok()) return host_ok;
    }
    return finalize(prepared.release());
}

const ModelGeometry& TpRankRuntime::geometry() const {
    return model_->geometry();
}

const KvGeometry& TpRankRuntime::kv_geometry() const {
    return model_->kv_geometry();
}

const state::GdnStatePoolLayout& TpRankRuntime::gdn_layout() const {
    return model_->gdn_layout();
}

const scheduling::StopTokens& TpRankRuntime::stop_tokens() const {
    return model_->stop_tokens();
}

const TensorParallelContext& TpRankRuntime::context() const {
    return model_->context();
}

std::uint64_t TpRankRuntime::weight_bytes() const {
    return model_ != nullptr ? model_->weight_bytes() : 0u;
}

std::uint64_t TpRankRuntime::kv_bytes() const {
    return local_.executor_ready() ? local_.kv_pool().reserved_bytes() : 0u;
}

std::uint64_t TpRankRuntime::gdn_state_bytes() const {
    if (!local_.executor_ready()) return 0;
    const GdnStatePoolLayout& layout = local_.gdn_pool().layout();
    const std::uint64_t sequences = local_.gdn_pool().max_sequences();
    const std::uint64_t conv =
        sequences * layout.num_gdn_states * layout.conv_history *
        layout.conv_history_stride * 2u;
    const std::uint64_t recurrent =
        sequences * layout.num_gdn_states * layout.num_v_heads * layout.head_k *
        layout.head_v * 4u;
    return conv + recurrent;
}

bool TpCoordinator::peer_writable(std::size_t from, std::size_t to) const noexcept {
    if (from >= devices_.size() || to >= devices_.size()) return false;
    for (const auto& group : tp_groups_) {
        const auto& d = group.devices;
        auto a = std::find(d.begin(), d.end(), devices_[from]);
        auto b = std::find(d.begin(), d.end(), devices_[to]);
        if (group.transport && a != d.end() && b != d.end())
            return group.transport->peer_writable(a - d.begin(), b - d.begin());
    }
    return false;
}

const char* TpCoordinator::transport_name() const noexcept {
    return !tp_groups_.empty() && tp_groups_.front().transport != nullptr
        ? tp_groups_.front().transport->name()
        : "none";
}

Result<std::unique_ptr<TpCoordinator>> TpCoordinator::create(
    const TpCoordinatorConfig& config) {
    if (config.devices.size() < 2) {
        return Status::invalid_argument("tp coordinator requires at least 2 devices",
                                        __FILE__, __LINE__);
    }

    std::unique_ptr<TpCoordinator> coordinator(new TpCoordinator());
    Status init = coordinator->initialize(config);
    if (!init.ok()) return init;
    return coordinator;
}

Status TpCoordinator::initialize(const TpCoordinatorConfig& config) {
    devices_ = config.devices;
    const std::uint32_t tp_size = config.tensor_parallel == 0u
        ? static_cast<std::uint32_t>(devices_.size())
        : config.tensor_parallel;
    if (!is_power_of_two_degree(tp_size)) {
        return Status::unsupported(
            "tensor parallel degree must be a power of two", __FILE__, __LINE__);
    }
    if (devices_.empty() || devices_.size() != tp_size) {
        return Status::invalid_argument(
            "tp coordinator device count does not match tensor_parallel",
            __FILE__, __LINE__);
    }
    if (config.memory == nullptr) {
        return Status::invalid_argument(
            "tp coordinator requires a GpuMemoryManager", __FILE__, __LINE__);
    }
    std::vector<gpu::GpuArena*> arenas(devices_.size(), nullptr);
    std::vector<hipStream_t> streams(devices_.size(), nullptr);
    for (std::size_t r = 0; r < devices_.size(); ++r) {
        auto arena = config.memory->arena_for(devices_[r]);
        if (!arena.ok()) return arena.status();
        arenas[r] = arena.value();
        auto stream = config.memory->stream_for(devices_[r]);
        if (!stream.ok()) return stream.status();
        streams[r] = stream.value();
    }

    std::jthread model_prefetch;
    if (config.prefetch_rank_model != nullptr) {
        model_prefetch = std::jthread(
            [model_dir = config.model_dir, prefetch = config.prefetch_rank_model]() {
                prefetch(model_dir);
            });
    }

    struct RankSlot {
        std::unique_ptr<TpRankRuntime::PreparedRank> prepared;
        std::unique_ptr<TpRankRuntime> runtime;
        Status status = Status::make_ok();
    };
    std::vector<RankSlot> slots(devices_.size());
    std::vector<std::jthread> loaders;
    loaders.reserve(devices_.size());
    for (std::size_t r = 0; r < devices_.size(); ++r) {
        TpRankRuntimeConfig rank_config;
        rank_config.model_dir = config.model_dir;
        rank_config.tp_size = tp_size;
        rank_config.tp_rank = static_cast<std::uint32_t>(r);
        rank_config.device_id = devices_[r];
        rank_config.max_batch_rows = config.max_batch_rows;
        rank_config.max_scheduled_requests = config.max_scheduled_requests;
        rank_config.max_scheduled_output_rows = config.max_scheduled_output_rows;
        rank_config.max_seq_len = config.max_seq_len;
        rank_config.allow_auto_shrink_context = config.allow_auto_shrink_context;
        rank_config.page_tokens = config.page_tokens;
        rank_config.kv_cache_dtype = config.kv_cache_dtype;
        rank_config.rotg4_kv_format = config.rotg4_kv_format;
        rank_config.arena = arenas[r];
        rank_config.stream = streams[r];
        rank_config.working_set_reserve_bytes = config.working_set_reserve_bytes;
        rank_config.kv_pool_pages = config.kv_pool_pages;
        rank_config.kv_vram_tokens = config.kv_vram_tokens;
        rank_config.kv_vram_sink_tokens = config.kv_vram_sink_tokens;
        rank_config.kv_l2_cache = config.kv_l2_cache;
        rank_config.drafter_config = config.drafter_config;
        rank_config.drafter_footprint = config.drafter_footprint;
        rank_config.mtp_reserve = config.mtp_reserve;
        rank_config.drafter_weights_bytes = config.drafter_weights_bytes;
        rank_config.drafter_drafts = config.drafter_drafts;
        rank_config.drafter_copy_drafts = config.drafter_copy_drafts;
        rank_config.drafter_tree = config.drafter_tree;
        rank_config.drafter_tree_extra = config.drafter_tree_extra;
        rank_config.drafter_tree_budget = config.drafter_tree_budget;
        rank_config.drafter_sessions = config.drafter_sessions;
        rank_config.drafter_prefill_rows = config.drafter_prefill_rows;
        rank_config.require_exact_logits = config.require_exact_logits;
        rank_config.drafter_lm_head_k = config.drafter_lm_head_k;
        rank_config.prefix_cache = config.prefix_cache;
        rank_config.prefix_checkpoints = config.prefix_checkpoints;
        rank_config.prefix_spec_ring_bytes = config.prefix_spec_ring_bytes;
        rank_config.prefix_strategy = config.prefix_strategy;
        rank_config.prefix_policy = config.prefix_policy;
        rank_config.prefix_slot_count = config.prefix_slot_count;
        rank_config.prefix_save_interval = config.prefix_save_interval;
        rank_config.load_private_weights = config.load_private_weights;
        rank_config.target_hidden_taps = config.target_hidden_taps;
        rank_config.target_hidden_tap_count = config.target_hidden_tap_count;
        rank_config.emit_normed_token_hidden = config.emit_normed_token_hidden;
        rank_config.enable_vision = config.enable_vision;
        rank_config.vision_reserve_bytes = r < config.vision_reserve_bytes_per_rank.size()
            ? config.vision_reserve_bytes_per_rank[r]
            : (r == 0u ? config.vision_reserve_bytes : 0u);
        rank_config.tp_combine_f32 = config.tp_combine_f32;
        rank_config.rope_profile = config.rope_profile;
        rank_config.build_rank_model = config.build_rank_model;
        rank_config.load_options = config.load_options;
        rank_config.load_mtp_layers = config.load_mtp_layers;
        rank_config.mtp_split = config.mtp_split;
        rank_config.mtp_batch = config.mtp_batch;
        loaders.emplace_back(
            [&slots, r, rank_config = std::move(rank_config)]() {
                const bool tiered = rank_config.kv_vram_tokens && !rank_config.kv_pool_pages &&
                                    rank_config.kv_cache_dtype == kernel::KVCacheDType::ROTG4;
                if (!tiered && !rank_config.allow_auto_shrink_context) {
                    auto ready = TpRankRuntime::create(rank_config);
                    if (ready.ok()) slots[r].runtime = ready.release();
                    else slots[r].status = ready.status();
                    return;
                }
                auto prep_result = TpRankRuntime::prepare(rank_config);
                if (prep_result.ok()) {
                    slots[r].prepared = prep_result.release();
                } else {
                    slots[r].status = prep_result.status();
                }
            });
    }
    for (auto& loader : loaders) loader.join();
    if (model_prefetch.joinable()) model_prefetch.join();
    if (config.release_rank_model != nullptr) config.release_rank_model();
    for (RankSlot& slot : slots) {
        if (!slot.status.ok()) return slot.status;
    }

    bool any_tiered = false;
    std::size_t total_host_kv_bytes = 0u;
    for (const RankSlot& slot : slots) {
        if (!slot.prepared) continue;
        const auto& b = slot.prepared->prepared.budget;
        if (b.host_pages > 0u) {
            any_tiered = true;
            const std::size_t bytes = b.host_pages * b.page_bytes;
            if (bytes > SIZE_MAX - total_host_kv_bytes) {
                return Status::overflow("TP Host L2 KV bytes", __FILE__, __LINE__);
            }
            total_host_kv_bytes += bytes;
        }
    }
    if (any_tiered) {
        const auto& b0 = slots[0].prepared->prepared.budget;
        bool all_far_lru_enabled = true;
        std::uint32_t min_far_lru_slots = UINT32_MAX;
        const char* disabled_reason = "off";
        for (const RankSlot& slot : slots) {
            const auto& b = slot.prepared->prepared.budget;
            if (b.physical_pages != b0.physical_pages || b.host_pages != b0.host_pages) {
                return Status::invalid_state(
                    "tiered KV vram_pages or host_pages diverged across TP ranks",
                    __FILE__, __LINE__);
            }
            if (!b.far_lru.enabled || b.far_lru.slots_per_layer == 0u) {
                all_far_lru_enabled = false;
                if (b.far_lru.reason != nullptr) disabled_reason = b.far_lru.reason;
            } else {
                min_far_lru_slots = std::min(min_far_lru_slots, b.far_lru.slots_per_layer);
            }
        }
        for (RankSlot& slot : slots) {
            auto& lru = slot.prepared->prepared.budget.far_lru;
            if (!all_far_lru_enabled) {
                lru.enabled = false;
                lru.slots_per_layer = 0u;
                lru.num_sets = 0u;
                lru.total_bytes = 0u;
                lru.reason = disabled_reason;
            } else if (lru.slots_per_layer != min_far_lru_slots) {
                lru.slots_per_layer = min_far_lru_slots;
                lru.num_sets = min_far_lru_slots >> 3u;
                lru.total_bytes = state::rotg4_far_lru_total_bytes(
                    lru.num_layers, min_far_lru_slots, lru.k_blk_bytes, lru.v_blk_bytes);
            }
        }
        HostKVMemoryBudget host;
        Status host_ok = host.reserve(total_host_kv_bytes, read_available_host_memory_bytes());
        if (!host_ok.ok()) return host_ok;
    }

    if (config.allow_auto_shrink_context && !any_tiered) {
        std::uint32_t common_pages = UINT32_MAX;
        for (const RankSlot& slot : slots) {
            common_pages = std::min(common_pages, slot.prepared->prepared.budget.physical_pages);
        }
        if (common_pages <= 1u) {
            return Status::insufficient_memory("no usable KV pages across ranks", __FILE__, __LINE__);
        }
        for (RankSlot& slot : slots) {
            auto& local = slot.prepared->prepared;
            local.budget.physical_pages = common_pages;
            local.budget.usable_pages = common_pages - 1u;
            local.budget.usable_tokens = local.budget.usable_pages * config.page_tokens;
            local.report.kv_tokens = local.budget.usable_tokens;
        }
    }
    std::vector<std::jthread> finalizers;
    if (any_tiered || config.allow_auto_shrink_context) finalizers.reserve(devices_.size());
    for (std::size_t r = 0; r < devices_.size(); ++r) {
        if (!slots[r].prepared) continue;
        finalizers.emplace_back([&slots, r]() {
            auto fin = TpRankRuntime::finalize(std::move(slots[r].prepared));
            if (fin.ok()) {
                slots[r].runtime = fin.release();
            } else {
                slots[r].status = fin.status();
            }
        });
    }
    for (auto& fin : finalizers) fin.join();
    for (RankSlot& slot : slots) {
        if (!slot.status.ok()) return slot.status;
        ranks_.push_back(std::move(slot.runtime));
    }

    ParallelShape shape;
    shape.tp = tp_size;
    auto topology_result = ParallelTopology::create(shape, devices_);
    if (!topology_result.ok()) return topology_result.status();
    topology_.emplace(topology_result.release());

    auto make_group = [&](const RankGroup& rank_group) -> Result<ReduceGroup> {
        ReduceGroup group;
        for (std::uint32_t member : rank_group.ranks) {
            group.devices.push_back(topology_->device(member));
        }
        if (group.devices.size() < 2u) return group;
        auto transport_result = ::shelf::runtime::create_tp_transport(
            group.devices, config.combine_backend);
        if (!transport_result.ok()) return transport_result.status();
        group.transport = std::move(transport_result.value().transport);
        auto verify_status = group.transport->verify();
        if (!verify_status.ok()) {
            std::fprintf(stderr,
                         "[tp] transport %s failed verification (%s); falling back to "
                         "host-mediated reference transport\n",
                         group.transport->name(), verify_status.message().c_str());
            auto cleanup = group.transport->shutdown();
            if (!cleanup.ok()) return cleanup;
            group.transport =
                std::make_unique<::shelf::runtime::HostMediatedTpTransport>(group.devices);
        }
        group.barrier = std::make_unique<::shelf::runtime::TpBarrierGroup>(
            static_cast<int>(group.devices.size()), group.devices, group.transport.get());
        Status barrier_status = group.barrier->initialize();
        if (!barrier_status.ok()) return barrier_status;
        return group;
    };

    auto group = make_group(topology_->tp_group());
    if (!group.ok()) return group.status();
    tp_groups_.push_back(group.release());
    const bool collective_tp_custom_decode = std::all_of(
        ranks_.begin(), ranks_.end(), [](const auto& rank) {
            return rank->executor().config.custom_decode.tp_whole_program_dispatch != nullptr;
        });
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        auto& executor = ranks_[r]->executor();
        if (!collective_tp_custom_decode) {
            executor.config.custom_decode.tp_whole_program_dispatch = nullptr;
            executor.config.custom_decode.verify_draft_cap = 0u;
            executor.config.custom_decode.prefer_full_prefill_without_prefix_cache = false;
        }
        executor.tp_barrier = tp_groups_.front().barrier.get();
        executor.tp_rank = static_cast<int>(r);
    }

    // Every rank addresses the same sequence and page numbers, so the launch can only use the
    // smallest usable capacity, and each rank must hold the physical pages for it.
    std::vector<TopologyCapacityMember> members(ranks_.size());
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        members[r].kv_budget_bytes = ranks_[r]->kv_budget_bytes();
        members[r].physical_pages = ranks_[r]->kv_pool().num_pages();
        members[r].usable_tokens = ranks_[r]->kv_usable_tokens();
        members[r].vram_pages = ranks_[r]->kv_pool().vram_num_pages();
        members[r].host_pages = ranks_[r]->kv_pool().host_num_pages();
        members[r].far_lru_slots_per_layer = ranks_[r]->kv_pool().far_lru_view().slots_per_layer;
    }
    auto capacity = topology_capacity(members.data(), members.size(), config.page_tokens);
    if (!capacity.ok()) return capacity.status();
    kv_budget_bytes_ = capacity.value().kv_budget_bytes;
    kv_usable_tokens_ = capacity.value().usable_tokens;
    kv_usable_pages_ = capacity.value().physical_pages;

    std::size_t reserve_bytes = 0;
    uint32_t argmax_rows = 0u;
    for (auto& rank : ranks_) {
        reserve_bytes = std::max(reserve_bytes, tp_inbox_bytes(rank->executor(), argmax_rows));
    }
    if (reserve_bytes != 0) {
        std::size_t group_count = 0;
        for (const auto& group : tp_groups_) {
            if (group.barrier != nullptr) ++group_count;
        }
        std::fprintf(stderr, "TP_WORKSPACE inbox_bytes=%zu groups=%zu\n", reserve_bytes,
                     group_count);
        for (auto& group : tp_groups_) {
            if (group.barrier == nullptr) continue;
            Status st = group.barrier->reserve(reserve_bytes);
            if (st.ok() && argmax_rows) st = group.barrier->reserve_argmax(argmax_rows);
            if (!st.ok()) return st;
        }
    }

    for (const auto& rank : ranks_) {
        mirror_ranks_.push_back({rank->device_id(), rank->stream(), rank->sequence_pool(),
                                 rank->gdn_pool(), rank->kv_pool(), nullptr,
                                 &rank->executor().state_pools});
    }
    workers_.reserve(ranks_.size());
    for (std::size_t r = 0; r < ranks_.size(); ++r)
        workers_.push_back(std::make_unique<Worker>());
    return start_tp_workers(workers_,
        [this](std::size_t r) { return shelf::gpu::ScopedDevice::create(ranks_[r]->device_id()); },
        [this, tables = current_ja_langmix_tables(),
         bias_tables = current_logit_bias_tables()](std::size_t r) {
            ScopedJaLangMixTables guard(tables);
            ScopedLogitBiasTables bias_guard(bias_tables);
            worker_loop(r);
        });
}

TpCoordinator::~TpCoordinator() noexcept {
    (void)shutdown();
}

Status TpCoordinator::release_resident_decode() noexcept {
    Status first = Status::make_ok();
    for (const auto& rank : ranks_) {
        if (!rank) continue;
        auto scope = shelf::gpu::ScopedDevice::create(rank->device_id());
        if (!scope.ok()) {
            if (first.ok()) first = scope.status();
            continue;
        }
        const Status st = rank->executor().release_resident_decode();
        if (!st.ok() && first.ok()) first = st;
    }
    return first;
}

Status TpCoordinator::shutdown() {
    Status first = Status::make_ok();
    abort(Status::invalid_state("tp coordinator shutting down", __FILE__, __LINE__));
    for (auto& worker : workers_) {
        if (!worker->thread.joinable()) continue;
        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->stop = true;
        }
        worker->cv.notify_all();
        worker->thread.join();
    }
    workers_.clear();
    const Status rel = release_resident_decode();
    if (!rel.ok()) return rel;
    for (const auto& rank : ranks_) {
        if (!rank || !rank->stream()) continue;
        auto scope = shelf::gpu::ScopedDevice::create(rank->device_id());
        if (!scope.ok()) {
            if (first.ok()) first = scope.status();
            continue;
        }
        const auto err = hipStreamSynchronize(rank->stream());
        if (err != hipSuccess && first.ok())
            first = Status::hip_error("tp shutdown stream", hipGetErrorString(err), __FILE__, __LINE__);
    }
    mirrors_.clear();
    mirror_ranks_.clear();
    for (auto& group : tp_groups_) {
        if (group.barrier) {
            auto st = group.barrier->shutdown();
            if (!st.ok() && first.ok()) first = st;
            group.barrier.reset();
        }
        if (!group.transport) continue;
        auto st = group.transport->shutdown();
        if (!st.ok() && first.ok()) first = st;
    }
    tp_groups_.clear();
    for (auto& rank : ranks_) rank.reset();
    ranks_.clear();
    return first;
}

void TpCoordinator::abort(const Status& reason) noexcept {
    for (auto& group : tp_groups_) {
        if (group.barrier) group.barrier->abort(reason);
    }
}

bool TpCoordinator::has_sequence_registration(const PagedSequenceState& source) const {
    return mirrors_.contains(request_handle_key(source.request_handle()));
}

Status TpCoordinator::on_sequence_created(const PagedSequenceState& source) {
    return register_sequence_mirrors(mirrors_, mirror_ranks_, source);
}

Status TpCoordinator::fork_sequence_mirrors(
    const PagedSequenceState& source,
    const PagedSequenceState& dst,
    std::uint32_t shared_prefix_limit_tokens) {
    Status reg_st = on_sequence_created(dst);
    if (!reg_st.ok()) return reg_st;
    auto rollback = [&](Status cause) -> Status {
        (void)on_sequence_released(dst);
        return cause;
    };
    const std::uint64_t src_key = ::shelf::runtime::request_handle_key(source.request_handle());
    const std::uint64_t dst_key = ::shelf::runtime::request_handle_key(dst.request_handle());
    auto src_it = mirrors_.find(src_key);
    auto dst_it = mirrors_.find(dst_key);
    if (src_it == mirrors_.end() || dst_it == mirrors_.end()) {
        return rollback(Status::invalid_state("tp fork_sequence_mirrors: missing mirror entry", __FILE__, __LINE__));
    }
    const std::size_t mirror_count = dst_it->second.states.size();
    if (src_it->second.states.size() != mirror_count) {
        return rollback(Status::invalid_state("tp fork_sequence_mirrors: rank count mismatch", __FILE__, __LINE__));
    }
    for (std::size_t i = 0u; i < mirror_count; ++i) {
        TpRankRuntime& rank = *ranks_[i + 1u];
        auto scope = shelf::gpu::ScopedDevice::create(rank.device_id());
        if (!scope.ok()) return rollback(scope.status());
        const PagedSequenceState& src_m = src_it->second.states[i];
        PagedSequenceState& dst_m = dst_it->second.states[i];
        if (src_m.slot != source.slot || dst_m.slot != dst.slot) {
            return rollback(Status::invalid_state("tp fork_sequence_mirrors: slot mismatch across ranks", __FILE__, __LINE__));
        }
        PagedKVPool& kv_pool = rank.kv_pool();
        hipStream_t stream = rank.stream();
        const std::uint32_t page_tokens = kv_pool.page_tokens();
        const std::uint32_t pos = source.position;
        const std::uint32_t full_pages = pos / page_tokens;
        const std::uint32_t rem = pos % page_tokens;
        const std::uint32_t needed_pages = full_pages + (rem > 0u ? 1u : 0u);
        if (needed_pages > src_m.block_table.size()) {
            return rollback(Status::invalid_state("tp fork_sequence_mirrors: source mirror shorter than position", __FILE__, __LINE__));
        }
        const std::uint32_t max_shared_pages = shared_prefix_limit_tokens / page_tokens;
        const std::uint32_t shared_pages = std::min(full_pages, max_shared_pages);

        std::vector<state::PageId> dst_pages;
        std::vector<std::uint8_t> owned_flags;
        std::vector<std::pair<state::PageId, state::PageId>> copy_pairs;
        dst_pages.reserve(needed_pages);
        owned_flags.reserve(needed_pages);
        for (std::uint32_t p = 0u; p < shared_pages; ++p) {
            dst_pages.push_back(src_m.block_table[p]);
            owned_flags.push_back(0u);
        }
        std::vector<state::PageId> allocated_owned;
        for (std::uint32_t p = shared_pages; p < needed_pages; ++p) {
            auto alloc_res = kv_pool.allocate();
            if (!alloc_res.ok()) {
                (void)kv_pool.release_many(allocated_owned);
                return rollback(alloc_res.status());
            }
            const state::PageId pid = alloc_res.value();
            allocated_owned.push_back(pid);
            dst_pages.push_back(pid);
            owned_flags.push_back(1u);
            copy_pairs.emplace_back(pid, src_m.block_table[p]);
        }
        Status st = dst_m.append_pages(dst_pages, owned_flags, stream);
        if (!st.ok()) {
            (void)kv_pool.release_many(allocated_owned);
            return rollback(st);
        }
        for (const auto& [dst_p, src_p] : copy_pairs) {
            st = kv_pool.copy_page_from(dst_p, kv_pool, src_p, stream);
            if (!st.ok()) return rollback(st);
        }
        dst_m.position = pos;
        st = rank.executor().state_pools.copy_all_slots(
            dst_m.slot, rank.executor().state_pools, src_m.slot, stream);
        if (!st.ok()) return rollback(st);
        const hipError_t sync_err = hipStreamSynchronize(stream);
        if (sync_err != hipSuccess) {
            return rollback(Status::hip_error("tp fork_sequence_mirrors sync", hipGetErrorString(sync_err), __FILE__, __LINE__));
        }
    }
    return Status::make_ok();
}

Status TpCoordinator::on_prefix_restored(const PagedSequenceState& source,
                                         std::span<const int32_t> tokens) {
    Status first_error = Status::make_ok();
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        TpRankRuntime& rank = *ranks_[r];
        const ExternalPrefixRestoreHandler& handler =
            rank.executor().external_prefix_restore;
        if (!handler) continue;
        auto scope = shelf::gpu::ScopedDevice::create(rank.device_id());
        if (!scope.ok()) {
            if (first_error.ok()) first_error = scope.status();
            continue;
        }
        auto* sequence = on_prefix_rank_sequence(source, static_cast<uint32_t>(r));
        if (!sequence) return Status::invalid_state("missing prefix mirror", __FILE__, __LINE__);
        const Status st = handler(sequence->slot, tokens);
        if (!st.ok() && first_error.ok()) first_error = st;
    }
    return first_error;
}

uint32_t TpCoordinator::on_prefix_rank_count() {
    return static_cast<uint32_t>(ranks_.size());
}

PagedSequenceState* TpCoordinator::on_prefix_rank_sequence(
    const PagedSequenceState& source, uint32_t rank) {
    if (rank == 0u) return const_cast<PagedSequenceState*>(&source);
    const std::uint64_t key = ::shelf::runtime::request_handle_key(source.request_handle());
    auto it = mirrors_.find(key);
    if (it == mirrors_.end()) return nullptr;
    if (static_cast<std::size_t>(rank - 1u) >= it->second.states.size()) return nullptr;
    return &it->second.states[rank - 1u];
}

Status TpCoordinator::on_sequence_released(const PagedSequenceState& source) {
    return release_sequence_mirrors(mirrors_, mirror_ranks_, source);
}

Status TpCoordinator::sync_mirror_state(const ScheduledBatch& batch) {
    for (const ScheduledRequest& req : batch.requests) {
        if (req.sequence == nullptr) continue;
        const std::uint64_t key = ::shelf::runtime::request_handle_key(req.handle);
        auto it = mirrors_.find(key);
        if (it == mirrors_.end()) continue;
        const std::size_t want_blocks = req.sequence->block_table.size();
        for (std::size_t i = 0; i < it->second.states.size(); ++i) {
            PagedSequenceState& mirror = it->second.states[i];
            TpRankRuntime& rank = *ranks_[i + 1];
            if (mirror.block_table.size() > want_blocks) {
                auto scope = shelf::gpu::ScopedDevice::create(rank.device_id());
                if (!scope.ok()) return scope.status();
                Status st = rollback_sequence_append(
                    mirror, static_cast<std::uint32_t>(want_blocks), rank.stream());
                if (!st.ok()) return st;
            }
            mirror.position = req.sequence->position;
        }
    }
    return Status::make_ok();
}

Status TpCoordinator::attach_aux_executor(Executor& executor, std::uint32_t rank) {
    if (!topology_.has_value() || rank >= ranks_.size()) {
        return Status::invalid_argument("tp aux executor rank out of range", __FILE__,
                                        __LINE__);
    }
    executor.tp_barrier = tp_groups_.front().barrier.get();
    executor.tp_rank = static_cast<int>(rank);
    uint32_t argmax_rows = 0u;
    const std::size_t reserve_bytes = tp_inbox_bytes(executor, argmax_rows);
    auto reserve_group = [&](::shelf::runtime::TpBarrierHook* hook) -> Status {
        if (hook == nullptr) return Status::make_ok();
        if (reserve_bytes != 0) {
            Status st = hook->reserve(reserve_bytes);
            if (!st.ok()) return st;
        }
        if (argmax_rows != 0u) {
            Status st = hook->reserve_argmax(argmax_rows);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    };
    if (reserve_bytes != 0 || argmax_rows != 0u) {
        Status st = reserve_group(executor.tp_barrier);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Result<BatchExecutionOutput> TpCoordinator::on_execute(const ScheduledBatch& batch) {
    return on_execute(batch, nullptr);
}

Result<BatchExecutionOutput> TpCoordinator::on_execute(
    const ScheduledBatch& batch, const ExecuteBatchOptions* per_rank) {
    for (const auto& request : batch.requests) {
        if (request.token_bitmask != nullptr) {
            return Status::unsupported("token bitmask requires single-device execution", __FILE__, __LINE__);
        }
    }
    if (ranks_.size() < 2) {
        return Status::invalid_state("tp coordinator has no ranks", __FILE__, __LINE__);
    }
    if (batch.token_ids_location != TokenIdsLocation::Host) {
        bool per_rank_device_tokens = (per_rank != nullptr);
        if (per_rank_device_tokens) {
            for (std::size_t r = 0; r < ranks_.size(); ++r) {
                if (per_rank[r].device_token_ids == nullptr) {
                    per_rank_device_tokens = false;
                    break;
                }
            }
        }
        if (!per_rank_device_tokens) {
            return Status::unsupported(
                "tp execution requires host token ids", __FILE__, __LINE__);
        }
    }
    if (batch.speculative_verify && per_rank == nullptr) {
        return Status::unsupported(
            "tp speculative verify requires per-rank options", __FILE__, __LINE__);
    }
    for (const auto& group : tp_groups_) {
        if (group.barrier != nullptr && group.barrier->aborted()) {
            const Status reason = group.barrier->abort_status();
            if (!reason.ok()) return reason;
            return Status::invalid_state("tp barrier group is aborted", __FILE__, __LINE__);
        }
    }
    const Status sync_st = sync_mirror_state(batch);
    if (!sync_st.ok()) return sync_st;

    const std::size_t rank_count = ranks_.size();
    std::vector<std::vector<ScheduledRequest>> request_storage(rank_count);
    std::vector<ScheduledBatch> rank_batches(rank_count);
    for (std::size_t r = 0; r < rank_count; ++r) {
        rank_batches[r] = batch;
        request_storage[r].assign(batch.requests.begin(), batch.requests.end());
        if (r > 0) {
            for (ScheduledRequest& request : request_storage[r]) {
                const std::uint64_t key =
                    ::shelf::runtime::request_handle_key(request.handle);
                auto it = mirrors_.find(key);
                if (it == mirrors_.end()) {
                    return Status::invalid_state(
                        "tp mirror sequence missing for scheduled request",
                        __FILE__, __LINE__);
                }
                if (r - 1 >= it->second.states.size()) {
                    return Status::invalid_state(
                        "tp mirror sequence rank out of range", __FILE__, __LINE__);
                }
                request.sequence = &it->second.states[r - 1];
                request.handle = request.sequence->request_handle();
            }
        }
        rank_batches[r].requests =
            std::span<const ScheduledRequest>(request_storage[r]);
        if (batch.token_ids_location == TokenIdsLocation::Device &&
            per_rank != nullptr && per_rank[r].device_token_ids != nullptr) {
            rank_batches[r].token_ids = per_rank[r].device_token_ids;
        }
    }

    const bool tp_mcu_burst =
        per_rank != nullptr && !batch.speculative_verify &&
        per_rank[0].mcu_batch_burst != nullptr &&
        per_rank[0].mcu_batch_burst->max_burst_steps > 1u &&
        ranks_.size() == 2u;
    std::vector<ExecuteBatchOptions> burst_rank_opts;
    std::vector<gpu_mcu::McuMultiReqBurstContext> burst_rank_ctxs;
    std::vector<std::uint32_t> mirror_burst_old_blocks;
    std::vector<std::uint32_t> mirror_burst_base_pos;
    bool burst_active = false;
    auto rollback_mirror_burst = [&]() -> Status {
        Status err = Status::make_ok();
        if (!burst_active) return err;
        auto& r1 = *ranks_[1];
        auto scope = gpu::ScopedDevice::create(r1.device_id());
        if (!scope.ok()) return scope.status();
        for (std::size_t i = 0u; i < mirror_burst_old_blocks.size(); ++i) {
            auto* seq = rank_batches[1].requests[i].sequence;
            if (!seq) continue;
            const Status st = rollback_sequence_append(*seq, mirror_burst_old_blocks[i], r1.stream());
            if (!st.ok() && err.ok()) err = st;
        }
        burst_active = false;
        return err;
    };
    if (tp_mcu_burst) {
        const auto& r0_burst = *per_rank[0].mcu_batch_burst;
        const std::size_t nreq = rank_batches[1].requests.size();
        auto& r1 = *ranks_[1];
        bool ok = (nreq > 0u && nreq <= gpu_mcu::kMultiReqPrimaryMaxConcurrency);
        burst_rank_ctxs.resize(1u);
        burst_rank_ctxs[0] = r0_burst;
        if (ok && r0_burst.has_mcu_ple) {
            if (!r1.executor().external_input_mcu_ple_provider ||
                !r1.executor().external_input_mcu_ple_advance) {
                ok = false;
            } else {
                for (std::size_t i = 0u; ok && i < nreq; ++i) {
                    const auto* seq = rank_batches[1].requests[i].sequence;
                    ::shelf::execution::McuPleGatherDesc pd{};
                    if (seq == nullptr ||
                        !r1.executor().external_input_mcu_ple_provider(seq->slot, seq->position, pd) ||
                        pd.ngram_heads == nullptr) {
                        ok = false;
                        break;
                    }
                    if (i == 0u) {
                        burst_rank_ctxs[0].ple_gather.ngram_heads = pd.ngram_heads;
                    } else if (pd.ngram_heads != burst_rank_ctxs[0].ple_gather.ngram_heads) {
                        ok = false;
                        break;
                    }
                    burst_rank_ctxs[0].ple_gather.prefix_tail_len[i] = pd.prefix_tail_len;
                    for (std::uint32_t k = 0u; k < gpu_mcu::kMultiReqMaxPleTail; ++k) {
                        burst_rank_ctxs[0].ple_gather.prefix_tail[i][k] = pd.prefix_tail[k];
                    }
                }
            }
        }
        if (ok) {
            auto scope = gpu::ScopedDevice::create(r1.device_id());
            if (!scope.ok()) {
                ok = false;
            } else {
                mirror_burst_old_blocks.reserve(nreq);
                mirror_burst_base_pos.reserve(nreq);
                for (std::size_t i = 0u; i < nreq; ++i) {
                    auto* seq = rank_batches[1].requests[i].sequence;
                    if (!seq || !seq->kv_pool()) {
                        ok = false;
                        break;
                    }
                    const auto old = static_cast<std::uint32_t>(seq->block_table.size());
                    Status rst = reserve_sequence_append(*seq, r0_burst.max_burst_steps, r1.stream());
                    if (!rst.ok()) {
                        ok = false;
                        break;
                    }
                    mirror_burst_old_blocks.push_back(old);
                    mirror_burst_base_pos.push_back(seq->position);
                    const std::uint64_t cap_toks =
                        static_cast<std::uint64_t>(seq->block_table.size()) *
                        seq->kv_pool()->page_tokens();
                    burst_rank_ctxs[0].row_kv_steps_left[i] =
                        cap_toks > seq->position ? static_cast<std::uint32_t>(cap_toks - seq->position) : 0u;
                }
                if (ok) {
                    burst_active = true;
                    burst_rank_opts.resize(2u);
                    burst_rank_opts[0] = per_rank[0];
                    burst_rank_opts[1] = per_rank[0];
                    burst_rank_opts[1].mcu_batch_burst = &burst_rank_ctxs[0];
                } else {
                    burst_active = true;
                    const Status rb = rollback_mirror_burst();
                    if (!rb.ok()) return rb;
                }
            }
        }
    }

    RankReservations reservations;
    if (!burst_active) {
        Status reserved = reservations.acquire(ranks_, rank_batches);
        if (!reserved.ok()) return reserved;
    }

    for (std::size_t r = 0; r < workers_.size(); ++r) {
        Worker* worker = workers_[r].get();
        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->job = &rank_batches[r];
            worker->executor = nullptr;
            if (burst_active) {
                worker->options = &burst_rank_opts[r];
            } else {
                worker->options = (per_rank != nullptr && !tp_mcu_burst) ? &per_rank[r] : nullptr;
            }
            worker->job_pending = true;
            worker->done = false;
            worker->status = Status::make_ok();
        }
        worker->cv.notify_all();
    }

    Status first_error = Status::make_ok();
    BatchExecutionOutput rank0_output;
    for (std::size_t r = 0; r < workers_.size(); ++r) {
        Worker* worker = workers_[r].get();
        std::unique_lock<std::mutex> lock(worker->mutex);
        worker->cv.wait(lock, [&] { return worker->done; });
        if (!worker->status.ok() && first_error.ok()) {
            first_error = worker->status;
        }
        if (r == 0) rank0_output = std::move(worker->output);
    }
    if (first_error.ok() && burst_active &&
        !gpu_mcu::mcu_tp2_burst_matches(*per_rank[0].mcu_batch_burst, burst_rank_ctxs[0],
                                       rank_batches[1].requests.size())) {
        first_error = Status::invalid_state("MCU TP2 burst rank mismatch", __FILE__, __LINE__);
    }
    if (!first_error.ok()) {
        abort(first_error);
        if (burst_active) {
            const Status rb = rollback_mirror_burst();
            if (!rb.ok()) first_error = rb;
        } else {
            first_error = reservations.rollback(first_error);
        }
        for (const auto& request : batch.requests)
            if (request.sequence) request.sequence->mark_poisoned();
        return first_error;
    }
    if (burst_active) {
        auto& r1 = *ranks_[1];
        auto scope = gpu::ScopedDevice::create(r1.device_id());
        if (!scope.ok()) return scope.status();
        const auto& r0_burst = *per_rank[0].mcu_batch_burst;
        const std::uint32_t steps_done = r0_burst.executed ? r0_burst.steps_executed : 1u;
        std::array<int32_t, gpu_mcu::kMultiReqMaxBurstSteps> fed_tokens{};
        for (std::size_t i = 0u; i < rank_batches[1].requests.size(); ++i) {
            auto* seq = rank_batches[1].requests[i].sequence;
            if (!seq || !seq->kv_pool()) continue;
            const std::uint32_t pt = seq->kv_pool()->page_tokens();
            const std::uint32_t need_blocks =
                (seq->position == 0u || pt == 0u) ? 0u : ((seq->position + pt - 1u) / pt);
            if (seq->block_table.size() > need_blocks) {
                const Status trim_st = rollback_sequence_append(*seq, need_blocks, r1.stream());
                if (!trim_st.ok()) return trim_st;
            }
            if (r0_burst.executed && r0_burst.has_mcu_ple &&
                r1.executor().external_input_mcu_ple_advance) {
                fed_tokens[0] = r0_burst.initial_tokens[i];
                for (std::uint32_t s = 1u; s < steps_done; ++s) {
                    fed_tokens[s] = r0_burst.step_tokens[s - 1u][i];
                }
                r1.executor().external_input_mcu_ple_advance(
                    seq->slot, mirror_burst_base_pos[i],
                    std::span<const int32_t>(fed_tokens.data(), steps_done));
            }
        }
    }
    return rank0_output;
}

Result<BatchExecutionOutput> TpCoordinator::on_execute_aux(
    const ScheduledBatch& batch, std::span<const TpAuxRank> aux,
    const ExecuteBatchOptions* per_rank) {
    if (aux.size() != ranks_.size()) {
        return Status::invalid_argument("tp aux executor count does not match ranks",
                                        __FILE__, __LINE__);
    }
    for (const TpAuxRank& rank : aux) {
        if (rank.executor == nullptr ||
            rank.sequences.size() != batch.requests.size()) {
            return Status::invalid_argument("tp aux executor entry is incomplete",
                                            __FILE__, __LINE__);
        }
        for (PagedSequenceState* sequence : rank.sequences) {
            if (sequence == nullptr) {
                return Status::invalid_argument("tp aux sequence entry is empty",
                                                __FILE__, __LINE__);
            }
        }
    }
    for (const auto& request : batch.requests) {
        if (request.token_bitmask != nullptr) {
            return Status::unsupported("token bitmask requires single-device execution",
                                       __FILE__, __LINE__);
        }
    }
    if (ranks_.size() < 2) {
        return Status::invalid_state("tp coordinator has no ranks", __FILE__, __LINE__);
    }
    if (batch.token_ids_location != TokenIdsLocation::Host) {
        return Status::unsupported("tp execution requires host token ids", __FILE__,
                                   __LINE__);
    }
    for (const auto& group : tp_groups_) {
        if (group.barrier != nullptr && group.barrier->aborted()) {
            const Status reason = group.barrier->abort_status();
            if (!reason.ok()) return reason;
            return Status::invalid_state("tp barrier group is aborted", __FILE__, __LINE__);
        }
    }

    const std::size_t rank_count = ranks_.size();
    std::vector<std::vector<ScheduledRequest>> request_storage(rank_count);
    std::vector<ScheduledBatch> rank_batches(rank_count);
    for (std::size_t r = 0; r < rank_count; ++r) {
        rank_batches[r] = batch;
        request_storage[r].assign(batch.requests.begin(), batch.requests.end());
        for (std::size_t i = 0; i < request_storage[r].size(); ++i) {
            ScheduledRequest& request = request_storage[r][i];
            request.sequence = aux[r].sequences[i];
            request.handle = aux[r].sequences[i]->request_handle();
        }
        rank_batches[r].requests =
            std::span<const ScheduledRequest>(request_storage[r]);
    }

    RankReservations reservations;
    Status reserved = reservations.acquire(ranks_, rank_batches);
    if (!reserved.ok()) return reserved;

    for (std::size_t r = 0; r < workers_.size(); ++r) {
        Worker* worker = workers_[r].get();
        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->job = &rank_batches[r];
            worker->executor = aux[r].executor;
            worker->options = per_rank != nullptr ? &per_rank[r] : nullptr;
            worker->job_pending = true;
            worker->done = false;
            worker->status = Status::make_ok();
        }
        worker->cv.notify_all();
    }

    Status first_error = Status::make_ok();
    BatchExecutionOutput rank0_output;
    for (std::size_t r = 0; r < workers_.size(); ++r) {
        Worker* worker = workers_[r].get();
        std::unique_lock<std::mutex> lock(worker->mutex);
        worker->cv.wait(lock, [&] { return worker->done; });
        if (!worker->status.ok() && first_error.ok()) {
            first_error = worker->status;
        }
        if (r == 0) rank0_output = std::move(worker->output);
    }
    if (!first_error.ok()) {
        abort(first_error);
        first_error = reservations.rollback(first_error);
        for (const auto& request : batch.requests)
            if (request.sequence) request.sequence->mark_poisoned();
        return first_error;
    }
    return rank0_output;
}

Status TpCoordinator::draft_sum(const shelf::runtime::TpSumTarget& target,
                                hipStream_t stream, int rank) {
    auto* barrier = tp_groups_.front().barrier.get();
    if (barrier == nullptr) {
        return Status::invalid_state("tp barrier group missing", __FILE__, __LINE__);
    }
    return barrier->arrive(rank, target, stream, false);
}

void TpCoordinator::worker_loop(std::size_t rank) {
    Worker* worker = workers_[rank].get();
    while (true) {
        const ScheduledBatch* job = nullptr;
        Executor* job_executor = nullptr;
        const ExecuteBatchOptions* options = nullptr;
        {
            std::unique_lock<std::mutex> lock(worker->mutex);
            worker->cv.wait(lock, [&] { return worker->job_pending || worker->stop; });
            if (worker->stop) break;
            worker->job_pending = false;
            job = worker->job;
            job_executor = worker->executor;
            options = worker->options;
        }
        BatchExecutionOutput output;
        Status st = Status::make_ok();
        if (job != nullptr) {
            st = run_rank_step(rank, *job, output, job_executor, options);
        }
        if (!st.ok()) abort(st);
        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->status = st;
            worker->output = std::move(output);
            worker->done = true;
        }
        worker->cv.notify_all();
    }
}

Status TpCoordinator::run_rank_step(std::size_t rank, const ScheduledBatch& batch,
                                    BatchExecutionOutput& output, Executor* executor,
                                    const ExecuteBatchOptions* options) {
    TpRankRuntime& runtime = *ranks_[rank];
    Executor& target = executor != nullptr ? *executor : runtime.executor();
    auto pending = options != nullptr
                       ? submit_batch(target, batch, runtime.stream(), *options)
                       : submit_batch(target, batch, runtime.stream());
    if (!pending.ok()) return pending.status();
    auto completed = complete_batch(target, pending.release(), runtime.stream());
    if (!completed.ok()) return completed.status();
    output = completed.release();
    return Status::make_ok();
}

std::string TpCoordinator::debug_report() const {
    std::ostringstream out;
    out << "tp_size=" << ranks_.size() << " transport="
        << transport_name() << "\n";
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        const TpRankRuntime& runtime = *ranks_[r];
        out << "  rank" << r << " device=" << runtime.device_id()
            << " weight_bytes=" << runtime.weight_bytes()
            << " kv_bytes=" << runtime.kv_bytes()
            << " gdn_state_bytes=" << runtime.gdn_state_bytes();
        if (runtime.local().kv_pool_ready() && runtime.local().kv_pool().is_tiered()) {
            const auto& kv = runtime.local().kv_pool();
            out << " vram_pages=" << kv.vram_num_pages()
                << " host_pages=" << kv.host_num_pages()
                << " far_lru_slots=" << kv.far_lru_view().slots_per_layer;
        }
        out << "\n";
    }
    return out.str();
}

}
}
