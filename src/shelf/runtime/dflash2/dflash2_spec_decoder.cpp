#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/spec/online_ngram.h>
#include <shelf/core/runtime_tuning.h>

#include <shelf/core/gpu/cleanup.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/runtime/spec/spec_decode.h>
#include <shelf/components/spec/spec_sampling_coupling.h>
#include <shelf/runtime/spec/spec_verify_options.h>
#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/runtime/dflash2/dflash2_tree_budget.h>
#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/dflash2/feature_concat.h>
#include <shelf/kernels/arch/mtp/mtp_batch_ops.h>
#include <shelf/kernels/arch/ple/ple_conv.h>
#include <shelf/kernels/arch/gdn/recurrence.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace shelf::runtime {

namespace {

constexpr bool gdn_verify_chunk_enabled() { return true; }

float adaptive_tree_p_lock() noexcept {
    static const float v = []() {
        const char* env = std::getenv("SHELF_DFLASH2_ADAPTIVE_TREE_PLOCK");
        if (env == nullptr || env[0] == '\0') return 0.85f;
        return std::clamp(std::strtof(env, nullptr), 0.0f, 1.01f);
    }();
    return v;
}

float adaptive_tree_ext_gamma() noexcept {
    static const float v = []() {
        const char* env = std::getenv("SHELF_DFLASH2_ADAPTIVE_TREE_GAMMA");
        if (env == nullptr || env[0] == '\0') return 0.75f;
        return std::clamp(std::strtof(env, nullptr), 0.0f, 1.5f);
    }();
    return v;
}

shelf::kernel::DFlash2SelectorSamplingParams make_dflash2_selector_sampling(
    const DFlash2SpecDecoder& decoder,
    uint64_t round_sample_index) noexcept {
    shelf::kernel::DFlash2SelectorSamplingParams params{};
    const SpecCouplingPolicy policy = resolve_spec_coupling_policy();
    if (!drafter_needs_gumbel_coupling(
            decoder.sampling, policy, SpecCouplingBackend::DFlash2)) {
        return params;
    }
    params.coupling_mode = 1u;
    params.temperature = decoder.sampling.temperature;
    params.top_p = decoder.sampling.top_p;
    params.min_p = decoder.sampling.min_p;
    params.sampling_top_k = decoder.sampling.top_k;
    params.seed = decoder.sampling.seed;
    params.sample_index = round_sample_index;
    return params;
}

uint32_t max_target_tap(const ::shelf::runtime::DFlash2Config& config) {
    uint32_t max_tap = 0u;
    for (std::size_t i = 0; i < config.num_target_layer_ids; ++i) {
        max_tap = std::max(max_tap, static_cast<uint32_t>(config.target_layer_ids[i]));
    }
    return max_tap;
}

ScheduledBatch make_prefill_batch(
    PagedSequenceState& sequence,
    std::vector<ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t prefix_tokens,
    bool compute_logits,
    const SamplingConfig* sampling = nullptr,
    uint64_t sampling_index = 0u) {
    ScheduledRequest req;
    req.sequence = &sequence;
    req.handle = sequence.request_handle();
    req.execution_class = num_tokens == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                                           : ::shelf::runtime::ExecutionClass::PREFILL;
    req.token_begin = 0u;
    req.num_tokens = num_tokens;
    req.prefix_tokens = prefix_tokens;
    req.compute_logits = compute_logits;
    req.sample = compute_logits;
    req.num_output_rows = 1u;
    if (sampling != nullptr) {
        req.sampling = *sampling;
        req.sampling_index = sampling_index;
    }
    requests.clear();
    requests.push_back(req);

    ScheduledBatch batch;
    batch.token_ids = tokens;
    batch.requests = requests;
    batch.num_tokens = num_tokens;
    batch.num_requests = 1u;
    batch.num_decode_requests = num_tokens == 1u ? 1u : 0u;
    batch.num_verify_requests = 0u;
    batch.num_prefill_requests = num_tokens == 1u ? 0u : 1u;
    batch.speculative_verify = false;
    return batch;
}

}  // namespace

Status select_budget_tree(DFlash2SpecDecoder& decoder, int32_t pending_token,
                          uint32_t position, uint32_t room, uint32_t budget,
                          uint32_t dflash_k, uint32_t proposal_row,
                          std::span<const int32_t> drafts,
                          shelf::kernel::DFlash2TreeProbabilities* device_probabilities,
                          DFlash2Tree& tree,
                          std::span<const int32_t> graft_chain = {}) {
    if (!decoder.draft->need_proposal_normalizers) {
        return Status::invalid_state("tree proposal requires full vocabulary statistics",
                                     __FILE__, __LINE__);
    }
    DFlash2SpecTiming* tm = decoder.timing;
    const uint32_t top_k = static_cast<uint32_t>(decoder.draft->config->selector_top_k);
    const uint32_t vocab = decoder.draft->local_vocab;
    const int32_t vocab_offset = static_cast<int32_t>(decoder.draft->vocab_offset);
    const uint32_t retained = std::min(top_k, shelf::kernel::kDflash2TreeRetained);
    using Probabilities = shelf::kernel::DFlash2TreeProbabilities;
    std::vector<Probabilities> probabilities(dflash_k);
    hipError_t err = hipSuccess;
    if (decoder.draft->proposal_sharded) {
        err = shelf::kernel::launch_dflash2_topk_probabilities(
            decoder.draft->proposal_topk_ids.data<int32_t>() +
                static_cast<std::size_t>(proposal_row) * top_k,
            decoder.draft->proposal_topk_logits.data<float>() +
                static_cast<std::size_t>(proposal_row) * top_k,
            decoder.draft->proposal_vocab_stats.data<float>() +
                static_cast<std::size_t>(proposal_row) * 2u,
            device_probabilities, dflash_k, top_k, decoder.stream);
    } else {
        err = shelf::kernel::launch_dflash2_tree_probabilities(
            decoder.draft->proposal_logits.data<float>() + static_cast<std::size_t>(proposal_row) * vocab, decoder.draft->proposal_topk_ids.data<int32_t>() + static_cast<std::size_t>(proposal_row) * top_k,
            decoder.draft->proposal_topk_logits.data<float>() + static_cast<std::size_t>(proposal_row) * top_k, device_probabilities,
            dflash_k, vocab, top_k, decoder.stream);
    }
    if (err == hipSuccess) err = hipMemcpyAsync(probabilities.data(), device_probabilities,
        probabilities.size() * sizeof(Probabilities), hipMemcpyDeviceToHost, decoder.stream);
    if (err == hipSuccess) err = hipStreamSynchronize(decoder.stream);
    if (err != hipSuccess) return Status::hip_error("dflash2 budget probabilities copy", hipGetErrorString(err), __FILE__, __LINE__);
    std::vector<std::vector<DFlash2TreeCandidate>> choices(dflash_k);
    for (uint32_t i = 0; i < dflash_k; ++i) {
        for (uint32_t j = 0; j < retained; ++j) {
            choices[i].push_back({probabilities[i].ids[j], probabilities[i].probabilities[j]});
        }
        if (tm != nullptr) { tm->tree_retained_mass += 1.0 - probabilities[i].residual; ++tm->tree_probability_rows; }
    }
    if (false) {
        std::fprintf(stderr, "DFLASH2_TREE_SHAPE %u %d", position, pending_token);
        std::fprintf(stderr, " drafts");
        for (uint32_t i = 0; i < dflash_k; ++i) std::fprintf(stderr, " %d", drafts[i]);
        for (const auto& row : choices) {
            std::fprintf(stderr, " ;");
            for (const auto& candidate : row)
                std::fprintf(stderr, " %d:%.9g", candidate.token, candidate.probability);
        }
        std::fprintf(stderr, "\n");
    }
    if (!make_budgeted_dflash2_tree_with_chain(pending_token, std::min(budget, room),
            dflash_k, position, graft_chain,
            [&](uint32_t depth, int32_t) { return choices[depth]; }, tree))
        return Status::invalid_state("dflash2 budget tree selection failed", __FILE__, __LINE__);
    if (false) {
        tree = make_dflash2_tree(pending_token,
            std::span<const int32_t>(drafts.data(), dflash_k), {}, 0u, position);
    }
    if (false &&
        !decoder.draft->proposal_sharded) {
        std::vector<float> logits(static_cast<size_t>(dflash_k) * vocab);
        err = hipMemcpy(logits.data(), decoder.draft->proposal_logits.data<float>() + static_cast<std::size_t>(proposal_row) * vocab,
                logits.size() * sizeof(float), hipMemcpyDeviceToHost);
        if (err != hipSuccess) return Status::hip_error("dflash2 budget reference copy", hipGetErrorString(err), __FILE__, __LINE__);
        std::vector<std::vector<DFlash2TreeCandidate>> reference(dflash_k);
        for (uint32_t i = 0; i < dflash_k; ++i) {
            const float* row = logits.data() + static_cast<size_t>(i) * vocab;
            const float maximum = *std::max_element(row, row + vocab);
            double sum = 0.0;
            for (uint32_t j = 0; j < vocab; ++j) sum += std::exp(static_cast<double>(row[j] - maximum));
            for (uint32_t j = 0; j < retained; ++j) {
                const int32_t id = probabilities[i].ids[j];
                const uint32_t local_id = static_cast<uint32_t>(id - vocab_offset);
                reference[i].push_back(
                    {id, std::exp(static_cast<double>(row[local_id] - maximum)) / sum});
            }
        }
        DFlash2Tree expected;
        if (!make_budgeted_dflash2_tree(pending_token, std::min(budget, room),
                dflash_k, position, [&](uint32_t depth, int32_t) { return reference[depth]; }, expected))
            return Status::invalid_state("dflash2 budget reference selection failed", __FILE__, __LINE__);
        if (tree.tokens != expected.tokens || tree.parent != expected.parent)
            std::fprintf(stderr, "DFLASH2_TREE_CPU_MISMATCH position=%u budget=%u\n", position, budget);
    }
    return Status::make_ok();
}

Result<DFlash2SpecDecoder> create_dflash2_spec_decoder(
    Executor& target,
    dflash2::DFlash2Executor& draft,
    dflash2::DFlash2ContextState& context,
    PagedSequenceState& sequence,
    GdnStatePool& gdn_pool,
    gpu::GpuArena& arena,
    const DFlash2SpecDecoderConfig& config,
    hipStream_t stream,
    const std::vector<DFlash2GdnRankBinding>* tp_ranks,
    TpBatchHook* tp_hook,
    DFlash2SpecWorkspace* workspace) {
    if (target.model.geometry.hidden_size == 0u || target.model.embed_tokens == nullptr) {
        return Status::invalid_state("create_dflash2_spec_decoder: target model is null",
                                     __FILE__, __LINE__);
    }
    if (!draft.initialized || draft.config == nullptr) {
        return Status::invalid_state("create_dflash2_spec_decoder: draft executor not initialized",
                                     __FILE__, __LINE__);
    }
    if (!context.initialized) {
        return Status::invalid_state("create_dflash2_spec_decoder: context not initialized",
                                     __FILE__, __LINE__);
    }
    if (!sequence.is_allocated()) {
        return Status::invalid_state("create_dflash2_spec_decoder: sequence not allocated",
                                     __FILE__, __LINE__);
    }

    const ::shelf::runtime::DFlash2Config& dcfg = *draft.config;
    const shelf::weights::MatrixWeight& embed = *target.model.embed_tokens;

    if (target.config.target_hidden_tap_count != dcfg.num_target_layer_ids ||
        !std::equal(dcfg.target_layer_ids.begin(), dcfg.target_layer_ids.begin() + dcfg.num_target_layer_ids,
                    target.config.target_hidden_taps.begin()))
        return Status::invalid_argument("DFlash2 target hidden taps differ from checkpoint", __FILE__, __LINE__);

    if (embed.cols != dcfg.hidden_size) {
        return Status::invalid_argument(
            "create_dflash2_spec_decoder: target hidden_size mismatch", __FILE__, __LINE__);
    }
    if (draft.target_embed_shards.count != 0u) {
        if (draft.target_embed_shards.count > shelf::kernel::kEmbeddingMaxShards) {
            return Status::invalid_argument(
                "create_dflash2_spec_decoder: too many embedding shards", __FILE__,
                __LINE__);
        }
        uint64_t covered = 0u;
        for (uint32_t s = 0; s < draft.target_embed_shards.count; ++s) {
            const auto& shard = draft.target_embed_shards.refs[s];
            if (shard.table == nullptr || shard.rows == 0u) {
                return Status::invalid_argument(
                    "create_dflash2_spec_decoder: embedding shard is empty", __FILE__,
                    __LINE__);
            }
            covered += shard.rows;
        }
        if (covered != dcfg.vocab_size) {
            return Status::invalid_argument(
                "create_dflash2_spec_decoder: embedding shards do not cover the vocabulary",
                __FILE__, __LINE__);
        }
    } else if (embed.rows != dcfg.vocab_size) {
        return Status::invalid_argument(
            "create_dflash2_spec_decoder: target vocab_size mismatch", __FILE__, __LINE__);
    }
    if (target.model.geometry.num_layers <= max_target_tap(dcfg)) {
        return Status::invalid_argument(
            "create_dflash2_spec_decoder: target layer count too small for taps", __FILE__,
            __LINE__);
    }
    if (dcfg.mask_token_id >= dcfg.vocab_size) {
        return Status::invalid_argument(
            "create_dflash2_spec_decoder: mask_token_id exceeds vocab_size", __FILE__,
            __LINE__);
    }
    if (draft.target_embed_tokens == nullptr || draft.target_lm_head == nullptr) {
        return Status::invalid_argument(
            "create_dflash2_spec_decoder: draft is missing target embed_tokens/lm_head",
            __FILE__, __LINE__);
    }
    const uint32_t expected_lm_rows =
        draft.lm_head_rows != 0u ? draft.lm_head_rows : draft.local_vocab;
    if (draft.target_lm_head->rows != expected_lm_rows ||
        draft.target_lm_head->cols != dcfg.hidden_size) {
        return Status::invalid_argument(
            "create_dflash2_spec_decoder: target lm_head shape mismatch", __FILE__, __LINE__);
    }
    if (config.num_drafts == 0u || config.num_drafts > dcfg.max_draft_tokens()) {
        return Status::invalid_argument(
            "create_dflash2_spec_decoder: num_drafts out of range", __FILE__, __LINE__);
    }
    if (config.tree && target.ple_conv_state_pool != nullptr) {
        return Status::unsupported(
            "create_dflash2_spec_decoder: tree verify with PLE state is not supported",
            __FILE__, __LINE__);
    }

    DFlash2SpecDecoder decoder;
    decoder.target = &target;
    decoder.draft = &draft;
    decoder.context = &context;
    decoder.sequence = &sequence;
    decoder.stream = stream;
    decoder.tp_hook = tp_hook;
    decoder.config = config;
    decoder.hidden_size = static_cast<uint32_t>(dcfg.hidden_size);
    decoder.device_token_bridge = !config.host_token_ids;
    if (target.external_input_preparer &&
        (!target.external_input_device_slice_preparer ||
         !target.external_input_device_row_id_launcher ||
         !target.external_input_append_history ||
         target.external_input_device_slices_device == nullptr)) {
        decoder.device_token_bridge = false;
    }
    decoder.host_proposal_visibility = false;
    if (tp_hook != nullptr) decoder.device_token_bridge = false;
    decoder.gdn_key_heads =
        target.config.gdn_key_heads;

    DFlash2SpecWorkspace local_workspace;
    DFlash2SpecWorkspace* bound = workspace;
    if (bound == nullptr) {
        auto workspace_result = create_dflash2_spec_workspace(
            target, draft, gdn_pool, arena, config, stream, tp_ranks);
        if (!workspace_result.ok()) return workspace_result.status();
        local_workspace = workspace_result.release();
        bound = &local_workspace;
        decoder.owns_workspace = true;
    }
    const Status bind_st = bind_dflash2_spec_workspace(decoder, *bound);
    if (!bind_st.ok()) {
        if (decoder.owns_workspace) {
            (void)shutdown_dflash2_spec_workspace(local_workspace);
        }
        return bind_st;
    }

    decoder.initialized = true;
    return decoder;
}

namespace {

Result<DFlash2SpecWorkspace> create_spec_workspace_impl(
    Executor& target,
    uint32_t draft_max_drafts,
    GdnStatePool& gdn_pool,
    gpu::GpuArena& arena,
    const DFlash2SpecDecoderConfig& config,
    hipStream_t stream,
    const std::vector<DFlash2GdnRankBinding>* tp_ranks,
    bool step_buffers,
    const std::vector<void*>* shared_rec_snapshots) {
    if (target.model.geometry.hidden_size == 0u || target.model.embed_tokens == nullptr) {
        return Status::invalid_state("create_dflash2_spec_workspace: target model is null",
                                     __FILE__, __LINE__);
    }
    if (config.num_drafts == 0u || config.num_drafts > draft_max_drafts ||
        config.copy_drafts > 31u) {
        return Status::invalid_argument(
            "create_dflash2_spec_workspace: num_drafts out of range", __FILE__, __LINE__);
    }

    DFlash2SpecWorkspace workspace;
    std::vector<DFlash2GdnRankBinding> bindings;
    if (tp_ranks != nullptr && !tp_ranks->empty()) {
        bindings = *tp_ranks;
    } else {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) dev = 0;
        bindings.push_back(DFlash2GdnRankBinding{&gdn_pool, &arena, stream, dev,
                                                 &target.host_model_state, &target});
    }
    workspace.gdn_ranks.resize(bindings.size());
    for (std::size_t r = 0; r < bindings.size(); ++r) {
        DFlash2GdnRankState& g = workspace.gdn_ranks[r];
        g.pool = bindings[r].pool;
        g.stream = bindings[r].stream;
        g.model_state = bindings[r].model_state;
        g.device = bindings[r].device;
        g.executor = bindings[r].executor;
        if (g.executor != nullptr && g.executor->config.tp != nullptr &&
            g.executor->config.tp->local_gdn_key_heads != 0u) {
            g.gdn_key_heads = g.executor->config.tp->local_gdn_key_heads;
        } else if (g.executor != nullptr && g.executor->config.gdn_key_heads != 0u) {
            g.gdn_key_heads = g.executor->config.gdn_key_heads;
        } else {
            g.gdn_key_heads = target.config.gdn_key_heads;
        }
        if (g.executor != nullptr) {
            g.spec_pools.qsa = g.executor->qsa_state_pool.get();
            g.spec_pools.ple = g.executor->ple_conv_state_pool.get();
        }
    }

    {
        gpu::GpuArena& leader_arena = *bindings.front().arena;
        auto leader_scope = shelf::gpu::ScopedDevice::create(bindings.front().device);
        if (!leader_scope.ok()) return leader_scope.status();
        auto verify_alloc = leader_arena.allocate_aligned(
            kDFlash2SpecMaxVerifyRows * sizeof(int32_t), 256u);
        if (!verify_alloc.ok()) return verify_alloc.status();
        workspace.verify_token_ids_device =
            static_cast<int32_t*>(verify_alloc.release().data());
        auto decision_alloc = leader_arena.allocate_aligned(
            2u * kDFlash2SpecMaxVerifyRows * sizeof(int32_t), 256u);
        if (!decision_alloc.ok()) return decision_alloc.status();
        workspace.decision_staging_device =
            static_cast<int32_t*>(decision_alloc.release().data());
        int32_t* up_pinned = nullptr;
        int32_t* dec_pinned = nullptr;
        if (hipHostMalloc(reinterpret_cast<void**>(&up_pinned),
                          kDFlash2SpecMaxVerifyRows * sizeof(int32_t),
                          hipHostMallocDefault) == hipSuccess) {
            if (hipHostMalloc(reinterpret_cast<void**>(&dec_pinned),
                              2u * kDFlash2SpecMaxVerifyRows * sizeof(int32_t),
                              hipHostMallocDefault) == hipSuccess) {
                workspace.verify_upload_host_pinned = up_pinned;
                workspace.decision_host_pinned = dec_pinned;
                workspace.host_pinned_device = bindings.front().device;
            } else {
                (void)hipHostFree(up_pinned);
            }
        }
    }

    {
        hipEvent_t events[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int i = 0; i < 4; ++i) {
            hipError_t err = hipEventCreateWithFlags(&events[i], hipEventDefault);
            if (err != hipSuccess) {
                for (int j = 0; j < i; ++j) {
                    shelf::gpu::discard_cleanup_result(hipEventDestroy(events[j]));
                }
                return Status::hip_error("create_dflash2_spec_workspace hipEventCreate",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        workspace.draft_start_event = events[0];
        workspace.draft_stop_event = events[1];
        workspace.verify_start_event = events[2];
        workspace.verify_stop_event = events[3];
        const hipError_t tree_ev_err =
            hipEventCreateWithFlags(&workspace.adaptive_tree_ready_event, hipEventDisableTiming);
        if (tree_ev_err != hipSuccess) {
            (void)shutdown_dflash2_spec_workspace(workspace);
            return Status::hip_error("create_dflash2_spec_workspace adaptive_tree_ready_event",
                                     hipGetErrorString(tree_ev_err), __FILE__, __LINE__);
        }
    }

    const uint32_t history_rows = config.history_rows();
    workspace.gdn_key_heads =
        target.config.gdn_key_heads;

    for (std::size_t r = 0; r < bindings.size(); ++r) {
        DFlash2GdnRankState& g = workspace.gdn_ranks[r];
        gpu::GpuArena& rank_arena = *bindings[r].arena;
        GdnStatePool& rank_pool = *bindings[r].pool;
        auto dev_scope = shelf::gpu::ScopedDevice::create(g.device);
        if (!dev_scope.ok()) {
            (void)shutdown_dflash2_spec_workspace(workspace);
            return dev_scope.status();
        }

        g.conv_bytes = spec_gdn_conv_bytes(rank_pool);
        g.rec_bytes = spec_gdn_recurrent_bytes(rank_pool);
        const GdnStatePoolDeviceView pool_view = rank_pool.device_view();

        if (g.conv_bytes != 0u) {
            auto conv_alloc = rank_arena.allocate_aligned(g.conv_bytes, 256u);
            if (!conv_alloc.ok()) {
                (void)shutdown_dflash2_spec_workspace(workspace);
                return conv_alloc.status();
            }
            g.conv_snapshot = conv_alloc.release().data();
            workspace.gdn_snapshot_bytes += g.conv_bytes;
        }
        if (g.rec_bytes != 0u) {
            if (shared_rec_snapshots != nullptr && r < shared_rec_snapshots->size()) {
                // The recurrent snapshot is only used by serialized paths (prefix
                // shadow prefill); sessions share one buffer per rank.
                g.rec_snapshot = (*shared_rec_snapshots)[r];
            } else {
                auto rec_alloc = rank_arena.allocate_aligned(g.rec_bytes, 256u);
                if (!rec_alloc.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return rec_alloc.status();
                }
                g.rec_snapshot = rec_alloc.release().data();
                workspace.gdn_snapshot_bytes += g.rec_bytes;
            }
        }
        // The batched serve path keeps history / compact log in the shared batch
        // context, so per-session sessions skip them (step_buffers == false).
        if (step_buffers) {
            auto history_result = create_gdn_spec_history(rank_arena, rank_pool, history_rows,
                                                          config.tree);
            if (!history_result.ok()) {
                (void)shutdown_dflash2_spec_workspace(workspace);
                return history_result.status();
            }
            g.history = history_result.release();
            if (g.executor != nullptr) {
                const uint32_t spec_rows = config.state_history_rows();
                auto spec_result = ::shelf::state::create_spec_state_history(
                    rank_arena, g.spec_pools, spec_rows);
                if (!spec_result.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return spec_result.status();
                }
                g.spec_state = spec_result.release();
                auto rows_alloc = rank_arena.allocate_aligned(
                    static_cast<std::size_t>(spec_rows) * sizeof(int32_t), 256u);
                if (!rows_alloc.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return rows_alloc.status();
                }
                g.replay_rows = static_cast<int32_t*>(rows_alloc.release().data());
                auto pos_alloc = rank_arena.allocate_aligned(
                    static_cast<std::size_t>(spec_rows) * sizeof(uint32_t), 256u);
                if (!pos_alloc.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return pos_alloc.status();
                }
                g.replay_positions = static_cast<uint32_t*>(pos_alloc.release().data());
            }
            if (config.tree) {
                const size_t rows = history_rows;
                auto metadata = rank_arena.allocate_aligned(
                    (4u * rows + 1u + rows * (rows + 1u) / 2u) * sizeof(uint32_t), 256u);
                if (!metadata.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return metadata.status();
                }
                auto* base = static_cast<uint32_t*>(metadata.release().data());
                g.tree_parent = reinterpret_cast<int32_t*>(base);
                g.tree_offsets = base + rows;
                g.tree_rope = base + 2u * rows + 1u;
                g.tree_ancestors = base + 3u * rows + 1u;
                g.tree_committed_end = g.tree_ancestors + rows * (rows + 1u) / 2u;
                auto selector = rank_arena.allocate_aligned((2u * rows + 16u * rows) * sizeof(uint32_t), 256u);
                if (!selector.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return selector.status();
                }
                auto* selector_base = static_cast<int32_t*>(selector.release().data());
                g.tree_predecessors = selector_base;
                g.tree_selected = selector_base + rows;
                g.tree_scores = reinterpret_cast<float*>(selector_base + 2u * rows);
            }
            if (config.adaptive_tree) {
                auto atree_alloc = rank_arena.allocate_aligned(
                    sizeof(shelf::kernel::DFlash2AdaptiveTreeDeviceOut), 256u);
                if (!atree_alloc.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return atree_alloc.status();
                }
                g.adaptive_tree_dev =
                    static_cast<shelf::kernel::DFlash2AdaptiveTreeDeviceOut*>(
                        atree_alloc.release().data());
            }

            const uint64_t states = pool_view.num_gdn_states;
            if (states > 0u) {
                const uint64_t log_rows = config.compact_log_rows();
                const uint64_t vdim =
                    static_cast<uint64_t>(pool_view.num_v_heads) * pool_view.head_v;
                const uint64_t qkdim = pool_view.num_v_heads * pool_view.head_k;
                const uint64_t dper = log_rows * vdim;
                const uint64_t kper = log_rows * qkdim;
                const uint64_t aper = log_rows * pool_view.num_v_heads;
                auto d_alloc = rank_arena.allocate_aligned(states * dper * sizeof(float), 256u);
                if (!d_alloc.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return d_alloc.status();
                }
                g.compact_delta = static_cast<float*>(d_alloc.release().data());
                auto k_alloc = rank_arena.allocate_aligned(states * kper * sizeof(float), 256u);
                if (!k_alloc.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return k_alloc.status();
                }
                g.compact_k = static_cast<float*>(k_alloc.release().data());
                auto a_alloc = rank_arena.allocate_aligned(states * aper * sizeof(float), 256u);
                if (!a_alloc.ok()) {
                    (void)shutdown_dflash2_spec_workspace(workspace);
                    return a_alloc.status();
                }
                g.compact_a = static_cast<float*>(a_alloc.release().data());
                g.compact_delta_layer_stride = dper;
                g.compact_k_layer_stride = kper;
                g.compact_a_layer_stride = aper;
                workspace.gdn_compact_bytes = states * (dper + kper + aper) * sizeof(float);
            }
        }

        auto req_alloc = rank_arena.allocate_aligned(
            sizeof(::shelf::runtime::DeviceRequestDescriptor), 256u);
        if (!req_alloc.ok()) {
            (void)shutdown_dflash2_spec_workspace(workspace);
            return req_alloc.status();
        }
        g.commit_request =
            static_cast<::shelf::runtime::DeviceRequestDescriptor*>(req_alloc.release().data());
    }

    workspace.initialized = true;
    return workspace;
}

}  // namespace

Result<DFlash2SpecWorkspace> create_dflash2_spec_workspace_for_drafts(
    Executor& target,
    uint32_t draft_max_drafts,
    GdnStatePool& gdn_pool,
    gpu::GpuArena& arena,
    const DFlash2SpecDecoderConfig& config,
    hipStream_t stream,
    const std::vector<DFlash2GdnRankBinding>* tp_ranks,
    bool step_buffers,
    const std::vector<void*>* shared_rec_snapshots) {
    return create_spec_workspace_impl(target, draft_max_drafts, gdn_pool, arena, config,
                                      stream, tp_ranks, step_buffers, shared_rec_snapshots);
}

Result<DFlash2SpecWorkspace> create_dflash2_spec_workspace(
    Executor& target,
    dflash2::DFlash2Executor& draft,
    GdnStatePool& gdn_pool,
    gpu::GpuArena& arena,
    const DFlash2SpecDecoderConfig& config,
    hipStream_t stream,
    const std::vector<DFlash2GdnRankBinding>* tp_ranks) {
    if (!draft.initialized || draft.config == nullptr) {
        return Status::invalid_state("create_dflash2_spec_workspace: draft not initialized",
                                     __FILE__, __LINE__);
    }
    return create_spec_workspace_impl(target, static_cast<uint32_t>(draft.config->max_draft_tokens()),
                                      gdn_pool, arena, config, stream, tp_ranks, true, nullptr);
}

Status bind_dflash2_spec_workspace(
    DFlash2SpecDecoder& decoder,
    const DFlash2SpecWorkspace& workspace) {
    if (!workspace.initialized) {
        return Status::invalid_state("bind_dflash2_spec_workspace: workspace not initialized",
                                     __FILE__, __LINE__);
    }
    if (decoder.sequence == nullptr) {
        return Status::invalid_state("bind_dflash2_spec_workspace: decoder has no sequence",
                                     __FILE__, __LINE__);
    }
    decoder.gdn_ranks = workspace.gdn_ranks;
    decoder.gdn_snapshot_bytes = workspace.gdn_snapshot_bytes;
    decoder.gdn_compact_bytes = workspace.gdn_compact_bytes;
    decoder.gdn_key_heads = workspace.gdn_key_heads;
    decoder.verify_token_ids_device = workspace.verify_token_ids_device;
    decoder.decision_staging_device = workspace.decision_staging_device;
    decoder.verify_upload_host_pinned = workspace.verify_upload_host_pinned;
    decoder.decision_host_pinned = workspace.decision_host_pinned;
    decoder.host_pinned_device = workspace.host_pinned_device;
    decoder.draft_start_event = workspace.draft_start_event;
    decoder.draft_stop_event = workspace.draft_stop_event;
    decoder.verify_start_event = workspace.verify_start_event;
    decoder.verify_stop_event = workspace.verify_stop_event;
    decoder.adaptive_tree_ready_event = workspace.adaptive_tree_ready_event;

    for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
        if (g.commit_request == nullptr) continue;
        auto scope = shelf::gpu::ScopedDevice::create(g.device);
        if (!scope.ok()) return scope.status();
        ::shelf::runtime::DeviceRequestDescriptor req{};
        req.request_handle.slot = decoder.sequence->slot;
        req.row_begin = 0u;
        req.row_count = 0u;
        const hipError_t err =
            hipMemcpy(g.commit_request, &req, sizeof(req), hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return Status::hip_error("bind_dflash2_spec_workspace gdn commit request",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status shutdown_dflash2_spec_workspace(DFlash2SpecWorkspace& workspace) noexcept {
    Status first_error = Status::make_ok();
    auto destroy_event = [&](hipEvent_t& event, const char* tag) noexcept {
        if (event == nullptr) return;
        hipError_t err = hipEventDestroy(event);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error(tag, hipGetErrorString(err), __FILE__, __LINE__);
        }
        event = nullptr;
    };
    destroy_event(workspace.draft_start_event, "hipEventDestroy draft_start");
    destroy_event(workspace.draft_stop_event, "hipEventDestroy draft_stop");
    destroy_event(workspace.verify_start_event, "hipEventDestroy verify_start");
    destroy_event(workspace.verify_stop_event, "hipEventDestroy verify_stop");
    destroy_event(workspace.adaptive_tree_ready_event, "hipEventDestroy adaptive_tree_ready");
    for (DFlash2GdnRankState& g : workspace.gdn_ranks) {
        const Status history_st = shutdown_gdn_spec_history(g.history);
        if (!history_st.ok() && first_error.ok()) first_error = history_st;
        g.conv_snapshot = nullptr;
        g.rec_snapshot = nullptr;
        g.adaptive_tree_dev = nullptr;
        g.compact_delta = nullptr;
        g.compact_k = nullptr;
        g.compact_a = nullptr;
        g.commit_request = nullptr;
        g.spec_pools = ::shelf::state::SpecStatePools{};
        g.spec_state = ::shelf::state::SpecStateHistory{};
        g.replay_rows = nullptr;
        g.replay_positions = nullptr;
        g.executor = nullptr;
    }
    workspace.gdn_ranks.clear();
    workspace.verify_token_ids_device = nullptr;
    workspace.decision_staging_device = nullptr;
    if (workspace.verify_upload_host_pinned != nullptr || workspace.decision_host_pinned != nullptr) {
        int prev_dev = -1;
        const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
        if (workspace.host_pinned_device >= 0) (void)hipSetDevice(workspace.host_pinned_device);
        if (workspace.verify_upload_host_pinned != nullptr) {
            const hipError_t e = hipHostFree(workspace.verify_upload_host_pinned);
            if (e != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("hipHostFree dflash2 verify_upload_host_pinned",
                                                hipGetErrorString(e), __FILE__, __LINE__);
            }
            workspace.verify_upload_host_pinned = nullptr;
        }
        if (workspace.decision_host_pinned != nullptr) {
            const hipError_t e = hipHostFree(workspace.decision_host_pinned);
            if (e != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("hipHostFree dflash2 decision_host_pinned",
                                                hipGetErrorString(e), __FILE__, __LINE__);
            }
            workspace.decision_host_pinned = nullptr;
        }
        workspace.host_pinned_device = -1;
        if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    }
    workspace.gdn_snapshot_bytes = 0u;
    workspace.gdn_compact_bytes = 0u;
    workspace.gdn_key_heads = 0u;
    workspace.initialized = false;
    return first_error;
}

void dflash2_spec_decoder_set_sampling(DFlash2SpecDecoder& decoder,
                                       const SamplingConfig& sampling) {
    decoder.sampling = sampling;
    decoder.sample_index = 0u;
    decoder.presence_tokens = nullptr;
    decoder.presence_token_count = 0u;
}

bool dflash2_gdn_rank_chunk_geometry_supported(
    std::size_t rank_count,
    bool tree,
    uint32_t key_heads,
    uint32_t num_v_heads,
    uint32_t head_k,
    uint32_t head_v,
    const TensorParallelContext* tp) noexcept {
    if (tp != nullptr) {
        if ((tp->local_gdn_key_heads != 0u && tp->local_gdn_key_heads != key_heads) ||
            (tp->local_gdn_value_heads != 0u && tp->local_gdn_value_heads != num_v_heads)) {
            return false;
        }
    }
    if (rank_count == 0u || head_k != 128u || head_v != 128u) return false;
    if (rank_count > 1u && (tree || (rank_count != 2u && rank_count != 4u))) {
        return false;
    }
    if (rank_count == 1u) {
        return key_heads == 16u && (num_v_heads == 32u || num_v_heads == 48u);
    }
    if (rank_count == 2u) {
        return (key_heads == 8u && (num_v_heads == 16u || num_v_heads == 24u)) ||
               (key_heads == 16u && (num_v_heads == 32u || num_v_heads == 48u));
    }
    return (key_heads == 4u && (num_v_heads == 8u || num_v_heads == 12u)) ||
           (key_heads == 8u && (num_v_heads == 16u || num_v_heads == 24u)) ||
           (key_heads == 16u && (num_v_heads == 32u || num_v_heads == 48u));
}

bool dflash2_chunk_geometry_supported(const DFlash2SpecDecoder& decoder) noexcept {
    const std::size_t rank_count = decoder.gdn_ranks.size();
    if (rank_count == 0u) return false;
    uint32_t first_kh = 0u;
    uint32_t first_vh = 0u;
    for (const DFlash2GdnRankState& g : decoder.gdn_ranks) {
        if (g.pool == nullptr || g.compact_delta == nullptr || g.compact_k == nullptr ||
            g.compact_a == nullptr || g.commit_request == nullptr ||
            g.compact_delta_layer_stride == 0u || g.compact_k_layer_stride == 0u ||
            g.compact_a_layer_stride == 0u) {
            return false;
        }
        const auto view = g.pool->device_view();
        const uint32_t kh = g.gdn_key_heads != 0u ? g.gdn_key_heads : decoder.gdn_key_heads;
        if (first_kh != 0u && (kh != first_kh || view.num_v_heads != first_vh)) return false;
        first_kh = kh;
        first_vh = view.num_v_heads;
        const auto* tp = g.executor != nullptr ? g.executor->config.tp : nullptr;
        if (!dflash2_gdn_rank_chunk_geometry_supported(
                rank_count, decoder.config.tree, kh, view.num_v_heads, view.head_k, view.head_v, tp)) {
            return false;
        }
    }
    return true;
}

Status dflash2_spec_decoder_shutdown(DFlash2SpecDecoder& decoder) noexcept {
    Status first_error = Status::make_ok();
    if (decoder.owns_workspace) {
        auto destroy_event = [&](hipEvent_t& event, const char* tag) noexcept {
            if (event == nullptr) return;
            hipError_t err = hipEventDestroy(event);
            if (first_error.ok() && err != hipSuccess) {
                first_error =
                    Status::hip_error(tag, hipGetErrorString(err), __FILE__, __LINE__);
            }
            event = nullptr;
        };
        destroy_event(decoder.draft_start_event, "hipEventDestroy draft_start");
        destroy_event(decoder.draft_stop_event, "hipEventDestroy draft_stop");
        destroy_event(decoder.verify_start_event, "hipEventDestroy verify_start");
        destroy_event(decoder.verify_stop_event, "hipEventDestroy verify_stop");
        for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
            if (g.history.initialized) {
                const Status history_st = shutdown_gdn_spec_history(g.history);
                if (!history_st.ok() && first_error.ok()) first_error = history_st;
            }
        }
        if (decoder.verify_upload_host_pinned != nullptr || decoder.decision_host_pinned != nullptr) {
            int prev_dev = -1;
            const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
            if (decoder.host_pinned_device >= 0) (void)hipSetDevice(decoder.host_pinned_device);
            if (decoder.verify_upload_host_pinned != nullptr) {
                const hipError_t e = hipHostFree(decoder.verify_upload_host_pinned);
                if (e != hipSuccess && first_error.ok()) {
                    first_error = Status::hip_error("hipHostFree dflash2 decoder verify_upload_host_pinned",
                                                    hipGetErrorString(e), __FILE__, __LINE__);
                }
                decoder.verify_upload_host_pinned = nullptr;
            }
            if (decoder.decision_host_pinned != nullptr) {
                const hipError_t e = hipHostFree(decoder.decision_host_pinned);
                if (e != hipSuccess && first_error.ok()) {
                    first_error = Status::hip_error("hipHostFree dflash2 decoder decision_host_pinned",
                                                    hipGetErrorString(e), __FILE__, __LINE__);
                }
                decoder.decision_host_pinned = nullptr;
            }
            decoder.host_pinned_device = -1;
            if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
        }
        decoder.owns_workspace = false;
    }
    decoder.verify_token_ids_device = nullptr;
    decoder.decision_staging_device = nullptr;
    decoder.verify_upload_host_pinned = nullptr;
    decoder.decision_host_pinned = nullptr;
    decoder.host_pinned_device = -1;
    decoder.device_token_bridge = false;
    decoder.host_proposal_visibility = false;
    decoder.token_history.clear();
    for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
        g.conv_snapshot = nullptr;
        g.rec_snapshot = nullptr;
        g.conv_bytes = 0u;
        g.rec_bytes = 0u;
        g.compact_delta = nullptr;
        g.compact_k = nullptr;
        g.compact_a = nullptr;
        g.compact_delta_layer_stride = 0u;
        g.compact_k_layer_stride = 0u;
        g.compact_a_layer_stride = 0u;
        g.commit_request = nullptr;
        g.pool = nullptr;
        g.stream = nullptr;
    }
    decoder.gdn_ranks.clear();
    decoder.gdn_key_heads = 0u;
    decoder.hidden_size = 0u;
    decoder.target = nullptr;
    decoder.draft = nullptr;
    decoder.context = nullptr;
    decoder.sequence = nullptr;
    decoder.initialized = false;
    return first_error;
}

std::vector<ExecuteBatchOptions> build_gdn_options(DFlash2SpecDecoder& decoder,
                                                  uint32_t capture_rows) {
    std::vector<ExecuteBatchOptions> options(decoder.gdn_ranks.size());
    for (std::size_t r = 0; r < decoder.gdn_ranks.size(); ++r) {
        const DFlash2GdnRankState& g = decoder.gdn_ranks[r];
        SpecVerifyStateView view;
        view.gdn_history = gdn_spec_history_view(g.history, capture_rows);
        view.gdn_compact = make_gdn_compact_view(
            g.compact_delta, g.compact_k, g.compact_a, g.compact_delta_layer_stride,
            g.compact_k_layer_stride, g.compact_a_layer_stride);
        view.qsa_history = g.spec_state.qsa;
        if (!decoder.config.tree) {
            view.qsa_history.key_journal = nullptr;
            view.qsa_history.journal_state_stride = 0u;
        }
        view.ple_history = g.spec_state.ple;
        options[r] = make_verify_options(view, true);
    }
    return options;
}

Result<BatchExecutionOutput> run_target_batch(DFlash2SpecDecoder& decoder,
                                              const ScheduledBatch& batch,
                                              const std::vector<ExecuteBatchOptions>& options) {
    if (decoder.tp_hook != nullptr) {
        return decoder.tp_hook->on_execute(batch, options.data());
    }
    return execute_batch(*decoder.target, batch, decoder.stream, options[0]);
}

Result<DFlash2PrefillOutput> dflash2_spec_prefill(
    DFlash2SpecDecoder& decoder,
    const int32_t* prompt_tokens,
    uint32_t prompt_count,
    uint32_t prefix_tokens,
    uint32_t page_tokens,
    const std::function<void(uint32_t)>& on_chunk_complete,
    uint32_t checkpoint_position,
    uint32_t second_checkpoint_position,
    const uint32_t* token_bitmask,
    const DFlash2InlineTailCapture* inline_tail_capture,
    uint32_t junction_position,
    bool defer_context,
    const DFlash2MultimodalPrefill* mm_prefill) {
    if (!decoder.initialized) {
        return Status::invalid_state("dflash2_spec_prefill: not initialized", __FILE__,
                                     __LINE__);
    }
    if (prompt_tokens == nullptr || prompt_count == 0u) {
        return Status::invalid_argument("dflash2_spec_prefill: empty prompt", __FILE__,
                                        __LINE__);
    }
    if (prefix_tokens >= prompt_count) {
        return Status::invalid_argument(
            "dflash2_spec_prefill: prefix must leave a suffix to prefill", __FILE__,
            __LINE__);
    }
    if (defer_context && (prefix_tokens != 0u || page_tokens != 0u || on_chunk_complete ||
                          inline_tail_capture != nullptr || checkpoint_position != 0u ||
                          second_checkpoint_position != 0u || junction_position != 0u ||
                          token_bitmask != nullptr || decoder.context == nullptr ||
                          decoder.context->length != 0u ||
                          decoder.context->next_position != 0u)) {
        return Status::invalid_argument("cannot defer a restored or captured draft context",
                                        __FILE__, __LINE__);
    }
    const uint32_t chunk_limit = decoder.target->config.max_batch_rows;
    if (chunk_limit == 0u) {
        return Status::invalid_state("dflash2_spec_prefill: target has no token capacity",
                                     __FILE__, __LINE__);
    }
    const uint32_t tap_count =
        static_cast<uint32_t>(decoder.draft->config->num_target_layer_ids);
    if (tap_count == 0u || tap_count != decoder.target->config.target_hidden_tap_count) {
        return Status::invalid_state("dflash2_spec_prefill: draft tap count mismatch", __FILE__,
                                     __LINE__);
    }

    DFlash2PrefillOutput out;
    std::vector<ScheduledRequest> requests;
    uint32_t offset = prefix_tokens;
    const uint32_t last_boundary =
        page_tokens == 0u ? prompt_count
                          : (prompt_count / page_tokens) * page_tokens;
    const bool ple_prefetch_on = true;
    struct PlePrefetchWorker {
        const ExternalInputStatelessFn* gather = nullptr;
        std::thread worker;
        std::mutex mutex;
        std::condition_variable cv;
        struct Job {
            std::vector<std::int32_t> prefix_tail;
            std::vector<std::int32_t> tokens;
            std::shared_ptr<std::promise<std::vector<bf16_t>>> promise;
        };
        std::optional<Job> job;
        bool stop = false;
        explicit PlePrefetchWorker(const ExternalInputStatelessFn* g) : gather(g) {
            worker = std::thread([this] {
                while (true) {
                    Job local;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        cv.wait(lock, [this] { return stop || job.has_value(); });
                        if (stop && !job.has_value()) return;
                        local = std::move(job.value());
                        job.reset();
                    }
                    std::vector<bf16_t> out;
                    const Status st = (*gather)(
                        std::span<const std::int32_t>(local.prefix_tail),
                        std::span<const std::int32_t>(local.tokens), out);
                    if (st.ok()) {
                        local.promise->set_value(std::move(out));
                    } else {
                        local.promise->set_exception(std::make_exception_ptr(
                            std::runtime_error(st.message())));
                    }
                }
            });
        }
        ~PlePrefetchWorker() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            cv.notify_all();
            if (worker.joinable()) worker.join();
        }
        std::future<std::vector<bf16_t>> submit(std::vector<std::int32_t> prefix_tail,
                                                std::vector<std::int32_t> tokens) {
            auto promise = std::make_shared<std::promise<std::vector<bf16_t>>>();
            auto future = promise->get_future();
            {
                std::lock_guard<std::mutex> lock(mutex);
                job = Job{std::move(prefix_tail), std::move(tokens), promise};
            }
            cv.notify_all();
            return future;
        }
    };
    std::optional<PlePrefetchWorker> ple_worker;
    std::future<std::vector<bf16_t>> ple_future;
    std::vector<std::vector<bf16_t>> ple_buffers;
    ple_buffers.reserve(static_cast<std::size_t>(prompt_count / std::max(1u, chunk_limit)) + 4u);
    bool ple_first_chunk = true;
    if (ple_prefetch_on && decoder.target != nullptr &&
        decoder.target->external_input_stateless) {
        ple_worker.emplace(&decoder.target->external_input_stateless);
    }
    const auto chunk_length = [&](uint32_t begin) {
        return dflash2_prefill_chunk_end(begin, prompt_count, chunk_limit, last_boundary,
                                         checkpoint_position, second_checkpoint_position,
                                         junction_position) - begin;
    };
    while (offset < prompt_count) {
        const uint32_t n = chunk_length(offset);
        const bool final_chunk = (offset + n == prompt_count);
        if (ple_worker.has_value()) {
            const uint32_t tail = std::min<uint32_t>(decoder.target->external_input_history_tokens, offset);
            std::vector<std::int32_t> prefix_tail(prompt_tokens + offset - tail,
                                                  prompt_tokens + offset);
            std::vector<std::int32_t> tokens(prompt_tokens + offset,
                                             prompt_tokens + offset + n);
            if (ple_first_chunk) {
                ple_future =
                    ple_worker->submit(std::move(prefix_tail), std::move(tokens));
                ple_buffers.push_back(ple_future.get());
                ple_first_chunk = false;
            } else {
                ple_buffers.push_back(ple_future.get());
            }
            const uint32_t next_offset = offset + n;
            if (next_offset < prompt_count) {
                const uint32_t next_len = chunk_length(next_offset);
                const uint32_t next_tail = std::min<uint32_t>(decoder.target->external_input_history_tokens, next_offset);
                std::vector<std::int32_t> next_prefix_tail(
                    prompt_tokens + next_offset - next_tail,
                    prompt_tokens + next_offset);
                std::vector<std::int32_t> next_tokens(
                    prompt_tokens + next_offset,
                    prompt_tokens + next_offset + next_len);
                ple_future = ple_worker->submit(std::move(next_prefix_tail),
                                                std::move(next_tokens));
            }
        }
        ScheduledBatch batch = make_prefill_batch(
            *decoder.sequence, requests, prompt_tokens + offset, n, offset, final_chunk,
            final_chunk ? &decoder.sampling : nullptr, decoder.sample_index);
        batch.sampled_ids_only = decoder.config.sampled_ids_only;
        if (final_chunk) requests[0].token_bitmask = token_bitmask;
        std::vector<ExecuteBatchOptions> poptions(decoder.gdn_ranks.size());
        const bool capture_inline_tail =
            inline_tail_capture != nullptr &&
            inline_tail_capture->tail_position > offset &&
            inline_tail_capture->tail_position < offset + n;
        PrefixBoundaryCaptureRequest inline_capture_req{};
        if (capture_inline_tail) {
            if (inline_tail_capture->per_rank.size() < poptions.size()) {
                return Status::invalid_argument(
                    "dflash2_spec_prefill: inline tail capture missing rank plans",
                    __FILE__, __LINE__);
            }
            inline_capture_req = PrefixBoundaryCaptureRequest{
                0u,
                inline_tail_capture->tail_position - offset,
                inline_tail_capture->destination_slot,
            };
            for (std::size_t r = 0; r < poptions.size(); ++r) {
                poptions[r].prefix_capture = inline_tail_capture->per_rank[r];
                poptions[r].prefix_capture.requests = &inline_capture_req;
                poptions[r].prefix_capture.request_count = 1u;
            }
        }
        if (ple_worker.has_value()) {
            for (auto& opt : poptions) {
                opt.prepared_external_input = ple_buffers.back().data();
                opt.prepared_external_input_rows = n;
            }
        }
        std::vector<uint32_t> local_rows;
        struct ScopedRankMmRows {
            struct Entry {
                int device = -1;
                hipStream_t stream = nullptr;
                uint32_t* ptr = nullptr;
            };
            std::vector<Entry> entries;
            ~ScopedRankMmRows() {
                int prev_dev = -1;
                const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
                for (const Entry& e : entries) {
                    if (e.ptr != nullptr) {
                        if (e.device >= 0) (void)hipSetDevice(e.device);
                        if (e.stream != nullptr) (void)hipStreamSynchronize(e.stream);
                        (void)hipFree(e.ptr);
                    }
                }
                if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
            }
        } mm_rows_guard;
        if (mm_prefill != nullptr && mm_prefill->num_embeds > 0u) {
            if (mm_prefill->embed_positions == nullptr ||
                mm_prefill->embeds_dev == nullptr ||
                mm_prefill->hidden_size == 0u) {
                return Status::invalid_argument(
                    "dflash2_spec_prefill: incomplete multimodal prefill state",
                    __FILE__, __LINE__);
            }
            if (poptions.size() > 1u && mm_prefill->tp_embeds_dev.size() + 1u < poptions.size()) {
                return Status::invalid_argument(
                    "dflash2_spec_prefill: missing TP multimodal embeddings",
                    __FILE__, __LINE__);
            }
            const uint32_t chunk_end = offset + n;
            const uint32_t* pos_begin = mm_prefill->embed_positions;
            const uint32_t* pos_end = pos_begin + mm_prefill->num_embeds;
            const uint32_t* it_first = std::lower_bound(pos_begin, pos_end, offset);
            const uint32_t* it_last = std::lower_bound(it_first, pos_end, chunk_end);
            const uint32_t count = static_cast<uint32_t>(it_last - it_first);
            if (count > 0u) {
                const Status rel = decoder.tp_hook != nullptr
                    ? decoder.tp_hook->release_resident_decode()
                    : (decoder.target != nullptr
                           ? decoder.target->release_resident_decode()
                           : Status::make_ok());
                if (!rel.ok()) return rel;
                const uint32_t first_idx = static_cast<uint32_t>(it_first - pos_begin);
                local_rows.resize(count);
                for (uint32_t k = 0u; k < count; ++k) {
                    local_rows[k] = it_first[k] - offset;
                }
                const std::size_t row_bytes = static_cast<std::size_t>(count) * sizeof(uint32_t);
                int prev_dev = -1;
                const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
                mm_rows_guard.entries.reserve(poptions.size());
                for (std::size_t r = 0u; r < poptions.size(); ++r) {
                    const int rdev = decoder.gdn_ranks[r].device;
                    const hipStream_t rstream = decoder.gdn_ranks[r].stream != nullptr
                        ? decoder.gdn_ranks[r].stream
                        : decoder.stream;
                    if (rdev >= 0) {
                        const hipError_t sd = hipSetDevice(rdev);
                        if (sd != hipSuccess) {
                            if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
                            return Status::hip_error(
                                "dflash2_spec_prefill set device", hipGetErrorString(sd),
                                __FILE__, __LINE__);
                        }
                    }
                    uint32_t* rows_dev = nullptr;
                    hipError_t herr = hipMalloc(reinterpret_cast<void**>(&rows_dev), row_bytes);
                    if (herr != hipSuccess) {
                        if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
                        return Status::hip_error(
                            "dflash2_spec_prefill mm_rows alloc", hipGetErrorString(herr),
                            __FILE__, __LINE__);
                    }
                    mm_rows_guard.entries.push_back(ScopedRankMmRows::Entry{rdev, rstream, rows_dev});
                    herr = hipMemcpyAsync(
                        rows_dev, local_rows.data(), row_bytes,
                        hipMemcpyHostToDevice, rstream);
                    if (herr != hipSuccess) {
                        if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
                        return Status::hip_error(
                            "dflash2_spec_prefill mm_rows upload", hipGetErrorString(herr),
                            __FILE__, __LINE__);
                    }
                    const bf16_t* rank_base = (r == 0u)
                        ? mm_prefill->embeds_dev
                        : mm_prefill->tp_embeds_dev[r - 1u];
                    const bf16_t* slice_embeds =
                        rank_base +
                        static_cast<std::size_t>(first_idx) * mm_prefill->hidden_size;
                    poptions[r].mm_embeds = slice_embeds;
                    poptions[r].mm_embed_rows = rows_dev;
                    poptions[r].mm_embed_count = count;
                    poptions[r].mm_embed_hidden = mm_prefill->hidden_size;
                }
                if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
            }
        }
        struct TimingEvents {
            hipEvent_t begin = nullptr;
            hipEvent_t target_end = nullptr;
            hipEvent_t append_end = nullptr;
            ~TimingEvents() {
                if (begin != nullptr) (void)hipEventDestroy(begin);
                if (target_end != nullptr) (void)hipEventDestroy(target_end);
                if (append_end != nullptr) (void)hipEventDestroy(append_end);
            }
        } timing;
        constexpr bool timing_on = false;
        if (timing_on && (hipEventCreate(&timing.begin) != hipSuccess ||
                          hipEventCreate(&timing.target_end) != hipSuccess ||
                          hipEventCreate(&timing.append_end) != hipSuccess ||
                          hipEventRecord(timing.begin, decoder.stream) != hipSuccess))
            return Status::invalid_state("dflash2 prefill timing event setup failed", __FILE__, __LINE__);
        auto executed = run_target_batch(decoder, batch, poptions);
        if (timing_on && hipEventRecord(timing.target_end, decoder.stream) != hipSuccess)
            return Status::invalid_state("dflash2 prefill target event failed", __FILE__, __LINE__);
        if (!executed.ok()) return executed.status();
        BatchExecutionOutput output = executed.release();

        std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> taps{};
        for (uint32_t t = 0; t < tap_count; ++t) {
            taps[t] = decoder.target->dflash_target_hidden[t].data<bf16_t>();
        }
        auto append_taps_rank = [&](uint32_t row_skip, uint32_t row_cnt, uint32_t pos_start) -> Status {
            const std::size_t hidden = static_cast<std::size_t>(decoder.draft->config->hidden_size);
            const std::size_t tap_off = static_cast<std::size_t>(row_skip) * hidden;
            std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> r0_taps{};
            for (uint32_t t = 0; t < tap_count; ++t) r0_taps[t] = taps[t] + tap_off;
            Status st0 = dflash2::dflash2_append_target_taps(
                *decoder.draft, *decoder.context, r0_taps.data(), tap_count, row_cnt,
                pos_start, decoder.stream, true);
            if (!st0.ok()) return st0;
            if (decoder.draft->tp_peer != nullptr && decoder.draft->tp_peer->draft != nullptr &&
                decoder.draft->tp_peer->context != nullptr && decoder.gdn_ranks.size() > 1u &&
                decoder.gdn_ranks[1].executor != nullptr) {
                auto& peer = *decoder.draft->tp_peer;
                auto pscope = shelf::gpu::ScopedDevice::create(peer.device);
                if (!pscope.ok()) return pscope.status();
                std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> r1_taps{};
                for (uint32_t t = 0; t < tap_count; ++t) {
                    r1_taps[t] = decoder.gdn_ranks[1].executor->dflash_target_hidden[t].data<bf16_t>() + tap_off;
                }
                return dflash2::dflash2_append_target_taps(
                    *peer.draft, *peer.context, r1_taps.data(), tap_count, row_cnt,
                    pos_start, peer.stream, true);
            }
            return Status::make_ok();
        };
        auto reset_ctx_all = [&](uint32_t pos) -> Status {
            Status rst = dflash2::dflash2_context_reset(*decoder.context, pos);
            if (!rst.ok()) return rst;
            if (decoder.draft->tp_peer != nullptr && decoder.draft->tp_peer->context != nullptr) {
                return dflash2::dflash2_context_reset(*decoder.draft->tp_peer->context, pos);
            }
            return Status::make_ok();
        };
        if (capture_inline_tail) {
            const uint32_t prefix_rows = inline_tail_capture->tail_position - offset;
            Status appended = append_taps_rank(0u, prefix_rows, offset);
            if (!appended.ok()) return appended;
            if (inline_tail_capture->on_tail_captured) {
                Status cap_st = inline_tail_capture->on_tail_captured(
                    inline_tail_capture->tail_position);
                if (!cap_st.ok()) return cap_st;
            }
            appended = append_taps_rank(prefix_rows, n - prefix_rows,
                                        inline_tail_capture->tail_position);
            if (!appended.ok()) return appended;
        } else if (!defer_context) {
            const uint32_t sw = static_cast<uint32_t>(decoder.draft->config->sliding_window);
            const bool can_trim_ring = page_tokens == 0u && !on_chunk_complete &&
                inline_tail_capture == nullptr && checkpoint_position == 0u &&
                second_checkpoint_position == 0u && junction_position == 0u &&
                sw != 0u && prompt_count > sw && (prompt_count - sw) >= prefix_tokens;
            const uint32_t keep_start = can_trim_ring ? (prompt_count - sw) : 0u;
            if (can_trim_ring && offset + n <= keep_start) {
                Status rst = reset_ctx_all(offset + n);
                if (!rst.ok()) return rst;
            } else if (can_trim_ring && offset < keep_start) {
                Status rst = reset_ctx_all(keep_start);
                if (!rst.ok()) return rst;
                const uint32_t skip = keep_start - offset;
                Status appended = append_taps_rank(skip, n - skip, keep_start);
                if (!appended.ok()) return appended;
            } else {
                Status appended = append_taps_rank(0u, n, offset);
                if (!appended.ok()) return appended;
            }
        }
        if (timing_on) {
            float target_ms = 0.0f, append_ms = 0.0f;
            if (hipEventRecord(timing.append_end, decoder.stream) != hipSuccess ||
                hipEventSynchronize(timing.append_end) != hipSuccess ||
                hipEventElapsedTime(&target_ms, timing.begin, timing.target_end) != hipSuccess ||
                hipEventElapsedTime(&append_ms, timing.target_end, timing.append_end) != hipSuccess)
                return Status::invalid_state("dflash2 prefill timing event failed", __FILE__, __LINE__);
            std::fprintf(stderr, "DFLASH_PREFILL_TIMING offset=%u rows=%u target_ms=%.3f append_ms=%.3f\n",
                         offset, n, target_ms, append_ms);
        }

        if (final_chunk) {
            const hipError_t err = hipMemcpy(
                &out.pending_token, output.sampled_tokens.data<int32_t>(), sizeof(int32_t),
                hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("dflash2_spec_prefill sample copy",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            if (out.pending_token < 0) {
                return Status::invalid_state("dflash2_spec_prefill produced no token",
                                             __FILE__, __LINE__);
            }
            decoder.sample_index += 1u;
        }
        offset += n;
        if (on_chunk_complete) {
            on_chunk_complete(offset);
        }
    }
    if (ple_worker.has_value()) {
        const std::span<const std::int32_t> tokens(prompt_tokens, prompt_count);
        Status restored = Status::make_ok();
        if (decoder.tp_hook != nullptr) {
            restored = decoder.tp_hook->on_prefix_restored(*decoder.sequence, tokens);
        } else if (decoder.target != nullptr &&
                   decoder.target->external_prefix_restore) {
            restored = decoder.target->external_prefix_restore(decoder.sequence->slot,
                                                               tokens);
        }
        if (!restored.ok()) return restored;
    }
    decoder.token_history.assign(prompt_tokens, prompt_tokens + prompt_count);
    decoder.token_history.push_back(out.pending_token);
    return out;
}

namespace {

struct ScopedTimer {
    std::chrono::steady_clock::time_point t0;
    double* out;
    explicit ScopedTimer(double* o) noexcept
        : t0(std::chrono::steady_clock::now()), out(o) {}
    ~ScopedTimer() {
        if (out != nullptr) {
            *out += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
        }
    }
};

void commit_history_tokens(DFlash2SpecDecoder& decoder, const int32_t* tokens,
                           uint32_t count) {
    for (uint32_t i = 0u; i < count; ++i) {
        decoder.token_history.push_back(tokens[i]);
    }
    constexpr std::size_t kHistoryCap = 8192u;
    if (decoder.token_history.size() > kHistoryCap) {
        decoder.token_history.erase(decoder.token_history.begin(),
                                    decoder.token_history.end() - kHistoryCap / 2u);
    }
}

ScheduledBatch make_verify_batch(
    PagedSequenceState& sequence,
    std::vector<ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t prefix_tokens,
    uint32_t output_rows,
    bool speculative_verify,
    TokenIdsLocation token_location = TokenIdsLocation::Host,
    const SamplingConfig* sampling = nullptr,
    uint64_t sampling_index = 0u) {
    ScheduledRequest req;
    req.sequence = &sequence;
    req.handle = sequence.request_handle();
    req.execution_class = num_tokens == 1u
        ? ::shelf::runtime::ExecutionClass::DECODE
        : (speculative_verify ? ::shelf::runtime::ExecutionClass::SPEC_VERIFY
                              : ::shelf::runtime::ExecutionClass::PREFILL);
    req.token_begin = 0u;
    req.num_tokens = num_tokens;
    req.prefix_tokens = prefix_tokens;
    req.compute_logits = true;
    req.sample = true;
    req.num_output_rows = output_rows;
    if (sampling != nullptr) {
        req.sampling = *sampling;
        req.sampling_index = sampling_index;
    }
    requests.clear();
    requests.push_back(req);

    ScheduledBatch batch;
    batch.token_ids = tokens;
    batch.token_ids_location = token_location;
    batch.requests = requests;
    batch.num_tokens = num_tokens;
    batch.num_requests = 1u;
    batch.num_decode_requests = num_tokens == 1u ? 1u : 0u;
    batch.num_verify_requests =
        (speculative_verify && num_tokens != 1u) ? 1u : 0u;
    batch.num_prefill_requests =
        (!speculative_verify && num_tokens != 1u) ? 1u : 0u;
    batch.speculative_verify = speculative_verify;
    return batch;
}

void collect_target_taps(
    const Executor& target,
    std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps>& taps) {
    for (uint32_t t = 0; t < target.config.target_hidden_tap_count; ++t) {
        taps[t] = target.dflash_target_hidden[t].data<bf16_t>();
    }
}

Status append_committed(
    DFlash2SpecDecoder& decoder,
    uint32_t position,
    uint32_t rows) {
    std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> taps{};
    collect_target_taps(*decoder.target, taps);
    Status st0 = dflash2::dflash2_append_target_taps(
        *decoder.draft, *decoder.context, taps.data(), decoder.target->config.target_hidden_tap_count,
        rows, position, decoder.stream);
    if (!st0.ok()) return st0;
    if (decoder.draft->tp_peer != nullptr && decoder.draft->tp_peer->draft != nullptr &&
        decoder.draft->tp_peer->context != nullptr && decoder.gdn_ranks.size() > 1u &&
        decoder.gdn_ranks[1].executor != nullptr) {
        auto& peer = *decoder.draft->tp_peer;
        auto pscope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!pscope.ok()) return pscope.status();
        std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> r1_taps{};
        collect_target_taps(*decoder.gdn_ranks[1].executor, r1_taps);
        return dflash2::dflash2_append_target_taps(
            *peer.draft, *peer.context, r1_taps.data(),
            decoder.target->config.target_hidden_tap_count, rows, position, peer.stream);
    }
    return Status::make_ok();
}

}  // namespace

Status gather_spec_kv_path(PagedSequenceState& sequence, uint32_t position,
                           std::span<const uint32_t> rows, hipStream_t stream) {
    auto& pool = *sequence.kv_pool();
    const uint32_t page_tokens = pool.page_tokens();
    const auto& pages = sequence.block_table;
    const std::size_t heads = pool.kv_heads();
    const std::size_t width = heads * pool.head_dim();
    if (pool.sink_slots() != 0u && position < pool.rotg4_format().sink_tokens) {
        for (size_t row = 0; row < rows.size() && row < pool.rotg4_format().sink_tokens - position; ++row) {
            if (rows[row] != row) {
                return Status::unsupported("RotG4 sink commit requires a linear path", __FILE__, __LINE__);
            }
        }
    }
    for (uint32_t dst_row = 0; dst_row < rows.size(); ++dst_row) {
        const uint32_t src_row = rows[dst_row];
        if (src_row == dst_row) continue;
        if (src_row > UINT32_MAX - position || dst_row > UINT32_MAX - position) {
            return Status::out_of_range("dflash2 tree KV position overflow", __FILE__, __LINE__);
        }
        const uint32_t src_pos = position + src_row;
        const uint32_t dst_pos = position + dst_row;
        if (src_pos / page_tokens >= pages.size() || dst_pos / page_tokens >= pages.size())
            return Status::out_of_range("dflash2 tree KV page out of range", __FILE__, __LINE__);
        const std::size_t src_page = pages[src_pos / page_tokens];
        const std::size_t dst_page = pages[dst_pos / page_tokens];
        if (src_page >= pool.num_pages() || dst_page >= pool.num_pages()) {
            return Status::out_of_range("dflash2 tree KV physical page out of range", __FILE__, __LINE__);
        }
        const std::size_t src_slot = src_page * page_tokens + src_pos % page_tokens;
        const std::size_t dst_slot = dst_page * page_tokens + dst_pos % page_tokens;
        const std::size_t slots = static_cast<std::size_t>(pool.num_pages()) * page_tokens;
        const auto copy = [&](void* dst, const void* src, std::size_t bytes) -> Status {
            const hipError_t err = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) return Status::hip_error("dflash2 tree gather", hipGetErrorString(err), __FILE__, __LINE__);
            return Status::make_ok();
        };
        for (uint32_t layer = 0; layer < pool.num_attention_layers(); ++layer) {
            const std::size_t src = layer * slots + src_slot;
            const std::size_t dst = layer * slots + dst_slot;
            if (pool.dtype() == shelf::kernel::KVCacheDType::BF16) {
                auto* k = pool.k_pool().data<bf16_t>();
                auto* v = pool.v_pool().data<bf16_t>();
                Status st = copy(k + dst * width, k + src * width, width * sizeof(bf16_t));
                if (!st.ok()) return st;
                st = copy(v + dst * width, v + src * width, width * sizeof(bf16_t));
                if (!st.ok()) return st;
            } else if (pool.dtype() == shelf::kernel::KVCacheDType::FP8_E4M3) {
                auto* k = pool.k_pool().data<shelf::kernel::fp8e4m3_storage_t>();
                auto* v = pool.v_pool().data<shelf::kernel::fp8e4m3_storage_t>();
                Status st = copy(k + dst * width, k + src * width, width * sizeof(*k));
                if (!st.ok()) return st;
                st = copy(v + dst * width, v + src * width, width * sizeof(*v));
                if (!st.ok()) return st;
                auto* ks = pool.k_scale_pool().data<float>();
                auto* vs = pool.v_scale_pool().data<float>();
                st = copy(ks + dst * heads, ks + src * heads, heads * sizeof(float));
                if (!st.ok()) return st;
                st = copy(vs + dst * heads, vs + src * heads, heads * sizeof(float));
                if (!st.ok()) return st;
            } else if (pool.dtype() == shelf::kernel::KVCacheDType::ROTG4) {
                const auto view = shelf::state::make_paged_kv_rotg4_view(pool);
                const std::size_t kb = view.k_bytes_per_token;
                const std::size_t vb = view.v_bytes_per_token;
                const uint32_t vram_pages = view.vram_num_pages != 0u ? view.vram_num_pages : view.num_pages;
                const bool src_host = view.k_host_pool != nullptr && view.v_host_pool != nullptr &&
                                      src_page >= vram_pages;
                const bool dst_host = view.k_host_pool != nullptr && view.v_host_pool != nullptr &&
                                      dst_page >= vram_pages;
                const std::size_t src_idx = src_host
                    ? (static_cast<std::size_t>(layer) * view.host_num_pages + (src_page - vram_pages)) * page_tokens +
                          src_pos % page_tokens
                    : (static_cast<std::size_t>(layer) * vram_pages + src_page) * page_tokens +
                          src_pos % page_tokens;
                const std::size_t dst_idx = dst_host
                    ? (static_cast<std::size_t>(layer) * view.host_num_pages + (dst_page - vram_pages)) * page_tokens +
                          dst_pos % page_tokens
                    : (static_cast<std::size_t>(layer) * vram_pages + dst_page) * page_tokens +
                          dst_pos % page_tokens;
                const uint8_t* src_k = (src_host ? view.k_host_pool : view.k_pool) + src_idx * kb;
                const uint8_t* src_v = (src_host ? view.v_host_pool : view.v_pool) + src_idx * vb;
                uint8_t* dst_k = (dst_host ? view.k_host_pool : view.k_pool) + dst_idx * kb;
                uint8_t* dst_v = (dst_host ? view.v_host_pool : view.v_pool) + dst_idx * vb;
                Status st = copy(dst_k, src_k, kb);
                if (!st.ok()) return st;
                st = copy(dst_v, src_v, vb);
                if (!st.ok()) return st;
                if (dst_host && layer + 1u == pool.num_attention_layers()) {
                    pool.mark_host_page_written(static_cast<shelf::state::PageId>(dst_page));
                }
            } else {
                return Status::unsupported("dflash2 tree KV dtype", __FILE__, __LINE__);
            }
        }
    }
    if (pool.has_pending_host_epoch_updates()) {
        Status est = pool.sync_host_page_epochs(stream);
        if (!est.ok()) return est;
    }
    if (sequence.state_pools() != nullptr) {
        if (auto* swa_iface = sequence.state_pools()->find(shelf::state::kStateIdSwaRing);
            swa_iface != nullptr && swa_iface->raw_pool_ptr() != nullptr) {
            auto* swa_pool = static_cast<shelf::state::SwaRingKvPool*>(swa_iface->raw_pool_ptr());
            Status sst = swa_pool->gather_kv_positions(sequence.slot, position, rows, stream);
            if (!sst.ok()) return sst;
        }
    }
    return Status::make_ok();
}

namespace {

Status gather_tree_path(DFlash2SpecDecoder& decoder, uint32_t position,
                        std::span<const uint32_t> rows, uint32_t tap_row_begin = 0u) {
    const Status st = gather_spec_kv_path(*decoder.sequence, position, rows, decoder.stream);
    if (!st.ok()) return st;
    if (decoder.tp_hook != nullptr && decoder.gdn_ranks.size() > 1u) {
        for (std::size_t r = 1u; r < decoder.gdn_ranks.size(); ++r) {
            auto* mirror = decoder.tp_hook->on_prefix_rank_sequence(
                *decoder.sequence, static_cast<uint32_t>(r));
            if (mirror == nullptr) {
                return Status::invalid_state("dflash2 tree KV gather missing TP mirror",
                                             __FILE__, __LINE__);
            }
            const auto& g = decoder.gdn_ranks[r];
            auto scope = shelf::gpu::ScopedDevice::create(g.device);
            if (!scope.ok()) return scope.status();
            const Status mst = gather_spec_kv_path(*mirror, position, rows, g.stream);
            if (!mst.ok()) return mst;
        }
    }
    for (uint32_t dst_row = 0; dst_row < rows.size(); ++dst_row) {
        const uint32_t src_row = rows[dst_row];
        if (src_row == dst_row) continue;
        for (uint32_t t = 0; t < decoder.target->config.target_hidden_tap_count; ++t) {
            auto* tap = decoder.target->dflash_target_hidden[t].data<bf16_t>();
            const hipError_t err = hipMemcpyAsync(
                tap + static_cast<std::size_t>(tap_row_begin + dst_row) * decoder.hidden_size,
                tap + static_cast<std::size_t>(tap_row_begin + src_row) * decoder.hidden_size,
                decoder.hidden_size * sizeof(bf16_t), hipMemcpyDeviceToDevice, decoder.stream);
            if (err != hipSuccess) return Status::hip_error("tree tap gather", hipGetErrorString(err),
                                                           __FILE__, __LINE__);
        }
    }
    if (decoder.draft != nullptr && decoder.draft->tp_peer != nullptr &&
        decoder.gdn_ranks.size() > 1u && decoder.gdn_ranks[1].executor != nullptr) {
        auto& peer = *decoder.draft->tp_peer;
        auto pscope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!pscope.ok()) return pscope.status();
        for (uint32_t dst_row = 0; dst_row < rows.size(); ++dst_row) {
            const uint32_t src_row = rows[dst_row];
            if (src_row == dst_row) continue;
            for (uint32_t t = 0; t < decoder.target->config.target_hidden_tap_count; ++t) {
                auto* tap = decoder.gdn_ranks[1].executor->dflash_target_hidden[t].data<bf16_t>();
                const hipError_t err = hipMemcpyAsync(
                    tap + static_cast<std::size_t>(tap_row_begin + dst_row) * decoder.hidden_size,
                    tap + static_cast<std::size_t>(tap_row_begin + src_row) * decoder.hidden_size,
                    decoder.hidden_size * sizeof(bf16_t), hipMemcpyDeviceToDevice, peer.stream);
                if (err != hipSuccess)
                    return Status::hip_error("tree tap gather peer", hipGetErrorString(err),
                                             __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

Status run_single_target(
    DFlash2SpecDecoder& decoder,
    int32_t token,
    DFlash2SpecIterationOutput& out,
    int32_t forced_token = -1,
    const uint32_t* token_bitmask = nullptr,
    int32_t natural_close_token = -1) {
    DFlash2SpecTiming* tm = decoder.timing;
    const uint32_t position = decoder.sequence->position;
    std::vector<ScheduledRequest> requests;
    int32_t single = token;
    ScheduledBatch batch = make_verify_batch(
        *decoder.sequence, requests, &single, 1u, position, 1u, false,
        TokenIdsLocation::Host, &decoder.sampling, decoder.sample_index);
    batch.sampled_ids_only = decoder.config.sampled_ids_only;
    requests[0].token_bitmask = token_bitmask;
    requests[0].presence_tokens = decoder.presence_tokens;
    requests[0].presence_token_count = decoder.presence_token_count;
    std::vector<ExecuteBatchOptions> soptions(decoder.gdn_ranks.size());
    for (ExecuteBatchOptions& option : soptions) option.tp_graph_replay_only = true;
    auto executed = run_target_batch(decoder, batch, soptions);
    if (!executed.ok()) return executed.status();
    BatchExecutionOutput output = executed.release();
    int32_t sampled = -1;
    const hipError_t err =
        hipMemcpy(&sampled, output.sampled_tokens.data<int32_t>(), sizeof(int32_t),
                  hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 single decode sample copy", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (sampled < 0) {
        return Status::invalid_state("sampled token is invalid", __FILE__, __LINE__);
    }
    decoder.sample_index += 1u;
    Status st = append_committed(decoder, position, 1u);
    if (!st.ok()) return st;
    out.emitted[0] = (forced_token >= 0 && sampled != natural_close_token) ? forced_token : sampled;
    out.emitted_count = 1u;
    out.pending_token = out.emitted[0];
    if (tm != nullptr) ++tm->generated_tokens;
    commit_history_tokens(decoder, out.emitted.data(), 1u);
    return Status::make_ok();
}

}  // namespace

static Result<DFlash2SpecIterationOutput> dflash2_spec_step_impl(
    DFlash2SpecDecoder& decoder,
    int32_t pending_token,
    uint32_t remaining_tokens,
    uint32_t proposal_drafts,
    const int32_t* precomputed_drafts, uint32_t verify_limit,
    int32_t stop_after_token, OnlineNgramMatcher* matcher) {
    if (!decoder.initialized) {
        return Status::invalid_state("dflash2_spec_step: not initialized", __FILE__, __LINE__);
    }
    if (remaining_tokens == 0u) {
        return Status::invalid_argument("dflash2_spec_step: remaining_tokens is zero", __FILE__,
                                        __LINE__);
    }
    if (shelf::scheduling::is_stop_token(decoder.config.eos_tokens, pending_token)) {
        // The stop token was already emitted by the caller; do not draft past it.
        DFlash2SpecIterationOutput stopped;
        stopped.pending_token = pending_token;
        stopped.finished = true;
        return stopped;
    }
    if (decoder.target == nullptr || decoder.sequence == nullptr || decoder.gdn_ranks.empty() ||
        decoder.draft == nullptr || decoder.context == nullptr) {
        return Status::invalid_state("dflash2_spec_step: state pointers are null", __FILE__,
                                     __LINE__);
    }

    DFlash2SpecIterationOutput out;
    DFlash2SpecTiming* tm = decoder.timing;
    ScopedTimer round_timer(tm != nullptr ? &tm->round_ms : nullptr);
    if (tm != nullptr) ++tm->rounds;

    const DFlash2TargetSnapshot snapshot{
        decoder.sequence->position,
        static_cast<uint32_t>(decoder.sequence->block_table.size()), true};
    const uint32_t position = snapshot.position;
    if (position >= decoder.sequence->max_seq_len) {
        return Status::invalid_state("dflash2_spec_step: sequence is full", __FILE__, __LINE__);
    }
    const uint32_t room = decoder.sequence->max_seq_len - position;
    uint32_t room_max = 0u;
    if (remaining_tokens > 1u && room >= 2u) {
        room_max = std::min(remaining_tokens - 1u, room - 1u);
    }
    const uint32_t dflash_k = std::min({decoder.config.num_drafts, verify_limit, room_max});

    if (dflash_k == 0u) {
        Status st = run_single_target(decoder, pending_token, out);
        if (!st.ok()) return st;
        if (shelf::scheduling::is_stop_token(decoder.config.eos_tokens, out.pending_token)) out.finished = true;
        return out;
    }

    const bool want_timing = tm != nullptr;
    int32_t* proposal_device = decoder.draft->proposal_tokens.data<int32_t>();
    std::array<int32_t, kDFlash2SpecMaxVerifyRows> drafts{};
    std::array<int32_t, kDFlash2SpecMaxVerifyRows> sampled{};
    std::array<int32_t, kDFlash2SpecMaxVerifyRows> verify_host{};
    std::array<int32_t, 2u * kDFlash2SpecMaxVerifyRows> decision_host{};
    bool draft_events_recorded = false;
    bool verify_events_recorded = false;

    const uint32_t output_rows = decoder.target->config.max_scheduled_output_rows;
    const uint32_t batch_rows = decoder.target->config.max_batch_rows;
    const bool tree_copy_allowed = decoder.config.tree && decoder.config.tree_budget > 1u;
    const uint32_t copy_cfg_cap = tree_copy_allowed
        ? std::min(31u, decoder.config.tree_budget - 1u)
        : decoder.config.verify_drafts();
    const uint32_t hist_rows = decoder.gdn_ranks.front().history.initialized
        ? decoder.gdn_ranks.front().history.rows
        : copy_cfg_cap;
    const uint32_t copy_window = std::min({
        room_max, hist_rows, copy_cfg_cap,
        static_cast<uint32_t>(drafts.size()),
        output_rows > 0u ? output_rows - 1u : 0u,
        batch_rows > 0u ? batch_rows - 1u : 0u});
    OnlineNgramHybridPrep copy_prep{};
    uint32_t total_k = dflash_k;
    bool skipped_drafter = false;
    const bool allow_ngram_hybrid = !decoder.config.tree || tree_copy_allowed;
    if (precomputed_drafts == nullptr && matcher != nullptr && allow_ngram_hybrid &&
        copy_window >= dflash_k) {
        copy_prep = matcher->prepare_hybrid_copy(
            copy_window, dflash_k, decoder.sampling.temperature != 0.0f);
        if (copy_prep.skip_drafter) {
            precomputed_drafts = copy_prep.direct.tokens.data();
            total_k = std::min(copy_prep.direct.count, copy_window);
            matcher->note_drafter_skipped();
            skipped_drafter = true;
        }
    }
    const bool use_adaptive_tree =
        decoder.config.adaptive_tree &&
        !decoder.config.tree &&
        !decoder.config.serial_verify &&
        precomputed_drafts == nullptr &&
        !skipped_drafter &&
        !copy_prep.direct.hit &&
        !decoder.host_proposal_visibility &&
        decoder.sampling.temperature == 0.0f &&
        dflash_k + 1u <= shelf::kernel::kDflash2AdaptiveTreeMaxNodes &&
        !decoder.gdn_ranks.empty() &&
        decoder.gdn_ranks.front().adaptive_tree_dev != nullptr &&
        (decoder.gdn_ranks.size() == 1u || decoder.adaptive_tree_ready_event != nullptr);
    const bool need_host_extend =
        !use_adaptive_tree &&
        matcher != nullptr && !skipped_drafter && allow_ngram_hybrid &&
        copy_window >= dflash_k && (copy_prep.direct.hit || copy_window > dflash_k);
    const bool bridge = !use_adaptive_tree && !need_host_extend && !decoder.config.serial_verify &&
                        !decoder.config.tree && decoder.device_token_bridge &&
                        decoder.verify_token_ids_device != nullptr &&
                        decoder.decision_staging_device != nullptr;

    {
        ScopedTimer t(want_timing ? &tm->draft_ms : nullptr);
        if (precomputed_drafts != nullptr) {
            std::copy_n(precomputed_drafts, total_k, drafts.begin());
            if (bridge) {
                int32_t* upload_src =
                    (decoder.verify_upload_host_pinned != nullptr &&
                     total_k + 1u <= kDFlash2SpecMaxVerifyRows)
                        ? decoder.verify_upload_host_pinned
                        : verify_host.data();
                upload_src[0] = pending_token;
                std::copy_n(precomputed_drafts, total_k, upload_src + 1u);
                const hipError_t upload_err = hipMemcpyAsync(
                    decoder.verify_token_ids_device, upload_src,
                    static_cast<std::size_t>(total_k + 1u) * sizeof(int32_t),
                    hipMemcpyHostToDevice, decoder.stream);
                if (upload_err != hipSuccess) {
                    return Status::hip_error("dflash2 precomputed upload",
                                             hipGetErrorString(upload_err), __FILE__, __LINE__);
                }
            }
        } else {
            if (bridge) {
                const int32_t* anchor_src = &pending_token;
                if (decoder.verify_upload_host_pinned != nullptr) {
                    decoder.verify_upload_host_pinned[0] = pending_token;
                    anchor_src = decoder.verify_upload_host_pinned;
                }
                const hipError_t anchor_err = hipMemcpyAsync(
                    decoder.verify_token_ids_device, anchor_src, sizeof(int32_t),
                    hipMemcpyHostToDevice, decoder.stream);
                if (anchor_err != hipSuccess) {
                    return Status::hip_error("dflash2 anchor upload",
                                             hipGetErrorString(anchor_err), __FILE__, __LINE__);
                }
            }
            if (want_timing) {
                const hipError_t start_err =
                    hipEventRecord(decoder.draft_start_event, decoder.stream);
                if (start_err != hipSuccess) {
                    return Status::hip_error("dflash2 draft start event",
                                             hipGetErrorString(start_err), __FILE__, __LINE__);
                }
                draft_events_recorded = true;
            }
            const uint32_t proposal_k = use_adaptive_tree
                ? dflash_k
                : std::clamp(proposal_drafts, dflash_k,
                             std::min(decoder.config.num_drafts, room_max));
            const shelf::kernel::DFlash2SelectorSamplingParams selector_sampling =
                make_dflash2_selector_sampling(decoder, decoder.sample_index);
            const bool use_selector_sampling =
                !use_adaptive_tree &&
                selector_sampling.coupling_mode != 0u && selector_sampling.temperature > 0.0f;
            dflash2::DFlash2AdaptiveTreeLaunchConfig adaptive_tree_cfg{};
            if (use_adaptive_tree) {
                adaptive_tree_cfg.tree_out = decoder.gdn_ranks.front().adaptive_tree_dev;
                adaptive_tree_cfg.position = position;
                adaptive_tree_cfg.max_nodes = dflash_k + 1u;
                adaptive_tree_cfg.force_chain = decoder.sequence->in_rotg4_sink() ? 1u : 0u;
                adaptive_tree_cfg.p_lock = adaptive_tree_p_lock();
                adaptive_tree_cfg.ext_gamma = adaptive_tree_ext_gamma();
            }
            Status st = dflash2::dflash2_propose_cached(
                *decoder.draft, *decoder.context, pending_token, proposal_k, proposal_device,
                decoder.stream, use_selector_sampling ? &selector_sampling : nullptr,
                use_adaptive_tree ? &adaptive_tree_cfg : nullptr);
            if (!st.ok()) return st;
            if (use_adaptive_tree && decoder.gdn_ranks.size() > 1u) {
                const auto& g0 = decoder.gdn_ranks.front();
                for (std::size_t r = 1u; r < decoder.gdn_ranks.size(); ++r) {
                    const auto& gr = decoder.gdn_ranks[r];
                    const hipError_t perr = hipMemcpyPeerAsync(
                        gr.adaptive_tree_dev, gr.device,
                        g0.adaptive_tree_dev, g0.device,
                        sizeof(shelf::kernel::DFlash2AdaptiveTreeDeviceOut),
                        decoder.stream);
                    if (perr != hipSuccess) {
                        return Status::hip_error("dflash2 adaptive tree peer broadcast",
                                                 hipGetErrorString(perr), __FILE__, __LINE__);
                    }
                }
                const hipError_t eerr =
                    hipEventRecord(decoder.adaptive_tree_ready_event, decoder.stream);
                if (eerr != hipSuccess) {
                    return Status::hip_error("dflash2 adaptive tree ready record",
                                             hipGetErrorString(eerr), __FILE__, __LINE__);
                }
                for (std::size_t r = 1u; r < decoder.gdn_ranks.size(); ++r) {
                    const auto& gr = decoder.gdn_ranks[r];
                    auto scope = shelf::gpu::ScopedDevice::create(gr.device);
                    if (!scope.ok()) return scope.status();
                    const hipError_t werr =
                        hipStreamWaitEvent(gr.stream, decoder.adaptive_tree_ready_event, 0u);
                    if (werr != hipSuccess) {
                        return Status::hip_error("dflash2 adaptive tree rank wait",
                                                 hipGetErrorString(werr), __FILE__, __LINE__);
                    }
                }
            }
            if (bridge) {
                const hipError_t relay_err = hipMemcpyAsync(
                    decoder.verify_token_ids_device + 1, proposal_device,
                    static_cast<std::size_t>(dflash_k) * sizeof(int32_t),
                    hipMemcpyDeviceToDevice, decoder.stream);
                if (relay_err != hipSuccess) {
                    return Status::hip_error("dflash2 draft relay",
                                             hipGetErrorString(relay_err), __FILE__, __LINE__);
                }
            }
            if (want_timing) {
                const hipError_t stop_err =
                    hipEventRecord(decoder.draft_stop_event, decoder.stream);
                if (stop_err != hipSuccess) {
                    return Status::hip_error("dflash2 draft stop event",
                                             hipGetErrorString(stop_err), __FILE__, __LINE__);
                }
            }
        }
    }

    const int32_t* sampled_device_ptr = nullptr;
    const bool need_host_seed = decoder.host_proposal_visibility || decoder.config.tree;
    if (precomputed_drafts == nullptr && !use_adaptive_tree && (!bridge || need_host_seed)) {
        ScopedTimer t(want_timing ? &tm->draft_d2h_ms : nullptr);
        {
            ScopedTimer tw(want_timing ? &tm->proposal_wait_ms : nullptr);
            if (hipStreamSynchronize(decoder.stream) != hipSuccess) {
                return Status::hip_error(
                    "dflash2 draft sync", hipGetErrorString(hipGetLastError()), __FILE__,
                    __LINE__);
            }
        }
        {
            ScopedTimer tc(want_timing ? &tm->proposal_copy_ms : nullptr);
            const hipError_t err = hipMemcpy(
                drafts.data(), proposal_device,
                static_cast<std::size_t>(dflash_k) * sizeof(int32_t),
                hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("dflash2 draft copy", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
    }

    if (need_host_extend) {
        total_k = matcher->extend_draft_from(copy_prep, std::span(drafts).first(copy_window),
                                             dflash_k, decoder.sampling.temperature != 0.0f);
    }
    if (decoder.config.serial_verify) {
        if (want_timing && draft_events_recorded) {
            float elapsed = 0.0f;
            if (hipEventElapsedTime(&elapsed, decoder.draft_start_event,
                                    decoder.draft_stop_event) == hipSuccess) {
                tm->draft_gpu_ms += static_cast<double>(elapsed);
            }
        }
        ScopedTimer verify_timer(tm ? &tm->verify_ms : nullptr);
        out.num_dflash_drafts = dflash_k;
        out.num_drafts = total_k;
        std::vector<int32_t> serial_presence;
        const int32_t* saved_presence_tokens = decoder.presence_tokens;
        const uint32_t saved_presence_count = decoder.presence_token_count;
        const bool track_serial_presence = decoder.sampling.presence_penalty != 0.0f;
        if (track_serial_presence && saved_presence_tokens != nullptr && saved_presence_count > 0u) {
            serial_presence.assign(saved_presence_tokens,
                                   saved_presence_tokens + saved_presence_count);
        }
        auto restore_presence = [&]() noexcept {
            decoder.presence_tokens = saved_presence_tokens;
            decoder.presence_token_count = saved_presence_count;
        };
        for (uint32_t i = 0; i <= total_k; ++i) {
            if (track_serial_presence) {
                decoder.presence_tokens = serial_presence.data();
                decoder.presence_token_count = static_cast<uint32_t>(serial_presence.size());
            }
            DFlash2SpecIterationOutput step;
            auto st = run_single_target(decoder, pending_token, step);
            if (!st.ok()) {
                restore_presence();
                return st;
            }
            pending_token = step.pending_token;
            out.emitted[out.emitted_count++] = out.pending_token = pending_token;
            if (track_serial_presence) {
                serial_presence.push_back(pending_token);
            }
            const bool accepted = i < total_k && spec_accept_serial_draft(pending_token, drafts[i], stop_after_token);
            out.num_accepted += accepted;
            out.finished = shelf::scheduling::is_stop_token(decoder.config.eos_tokens, pending_token);
            if (!accepted || out.finished) break;
        }
        restore_presence();
        if (tm) {
            tm->accepted_drafts += out.num_accepted;
            tm->verify_rows_total += out.emitted_count;
            if (out.num_accepted == total_k) {
                ++tm->full_accepts;
                ++tm->dflash_prefix_full_accepts;
            } else ++tm->partial_accepts;
        }
        return out;
    }

    DFlash2Tree tree;
    uint32_t verify_rows = total_k + 1u;
    constexpr bool tree_compact = false;
    if (decoder.config.tree) {
        ScopedTimer t(want_timing ? &tm->tree_select_ms : nullptr);
        if (skipped_drafter || precomputed_drafts != nullptr || decoder.sequence->in_rotg4_sink()) {
            tree = make_dflash2_tree(pending_token,
                std::span<const int32_t>(drafts.data(), total_k), {}, 0u, position);
            verify_rows = static_cast<uint32_t>(tree.tokens.size());
        } else if (decoder.config.tree_budget != 0u) {
            const std::span<const int32_t> graft_chain = total_k > dflash_k
                ? std::span<const int32_t>(drafts.data(), total_k)
                : std::span<const int32_t>{};
            Status st = select_budget_tree(decoder, pending_token, position, room,
                decoder.config.tree_budget, dflash_k, 0u,
                std::span<const int32_t>(drafts.data(), dflash_k),
                reinterpret_cast<shelf::kernel::DFlash2TreeProbabilities*>(decoder.gdn_ranks.front().tree_scores),
                tree, graft_chain);
            if (!st.ok()) return st;
            verify_rows = static_cast<uint32_t>(tree.tokens.size());
        } else {
            std::vector<int32_t> alternatives(dflash_k, -1);
            const uint32_t extra = std::min({decoder.config.tree_extra, 2u,
                                             room - verify_rows, dflash_k});
            if (extra != 0u) {
                auto& g = decoder.gdn_ranks.front();
                const uint32_t top_k = static_cast<uint32_t>(decoder.draft->config->selector_top_k);
                if (top_k < 2u || top_k > shelf::kernel::kDflash2SelectorMaxTopK)
                    return Status::unsupported("dflash2 tree requires selector top-k between 2 and 16", __FILE__, __LINE__);
                const uint32_t vocab_size =
                    static_cast<uint32_t>(decoder.draft->config->vocab_size);
                std::vector<int32_t> predecessors(dflash_k);
                predecessors[0] = pending_token;
                for (uint32_t i = 1; i < dflash_k; ++i) predecessors[i] = drafts[i - 1u];
                for (uint32_t i = 0; i < dflash_k; ++i) {
                    if (predecessors[i] < 0 ||
                        static_cast<uint32_t>(predecessors[i]) >= vocab_size) {
                        return Status::invalid_argument(
                            "dflash2 tree predecessor token out of range", __FILE__, __LINE__);
                    }
                }
                hipError_t err = hipMemcpyAsync(g.tree_predecessors, predecessors.data(),
                    dflash_k * sizeof(int32_t), hipMemcpyHostToDevice, decoder.stream);
                if (err != hipSuccess) return Status::hip_error("dflash2 tree predecessor upload", hipGetErrorString(err), __FILE__, __LINE__);
                shelf::kernel::DFlash2CandidateSelectorArgs args;
                args.hidden_proj = decoder.draft->selector_hidden_proj.data<bf16_t>();
                args.topk_ids = decoder.draft->proposal_topk_ids.data<int32_t>();
                args.topk_logits = decoder.draft->proposal_topk_logits.data<float>();
                ::shelf::runtime::dflash2::bind_dflash2_selector_codebooks(
                    decoder.draft->weights->selector, args);
                args.row_predecessors = g.tree_predecessors;
                args.output_tokens = g.tree_selected;
                args.output_scores = g.tree_scores;
                args.draft_rows = dflash_k;
                args.rank = static_cast<uint32_t>(decoder.draft->config->selector_rank);
                args.top_k = top_k;
                args.vocab_size = vocab_size;
                err = shelf::kernel::launch_dflash2_candidate_selector(args, decoder.stream);
                if (err != hipSuccess) return Status::hip_error("dflash2 tree selector", hipGetErrorString(err), __FILE__, __LINE__);
                std::vector<int32_t> ids(dflash_k * top_k);
                std::vector<float> scores(dflash_k * top_k);
                err = hipMemcpyAsync(ids.data(), args.topk_ids, ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost, decoder.stream);
                if (err == hipSuccess) err = hipMemcpyAsync(scores.data(), g.tree_scores, scores.size() * sizeof(float), hipMemcpyDeviceToHost, decoder.stream);
                if (err == hipSuccess) err = hipStreamSynchronize(decoder.stream);
                if (err != hipSuccess) return Status::hip_error("dflash2 tree scores copy", hipGetErrorString(err), __FILE__, __LINE__);
                for (uint32_t i = 0; i < extra; ++i) {
                    float best = -std::numeric_limits<float>::infinity();
                    for (uint32_t j = 0; j < top_k; ++j) {
                        const uint32_t n = i * top_k + j;
                        if (ids[n] == drafts[i]) continue;
                        if (scores[n] > best || (scores[n] == best && (alternatives[i] < 0 || ids[n] < alternatives[i]))) {
                            alternatives[i] = ids[n];
                            best = scores[n];
                        }
                    }
                }
            }
            tree = make_dflash2_tree(pending_token,
                std::span<const int32_t>(drafts.data(), dflash_k), alternatives, extra, position);
            verify_rows = static_cast<uint32_t>(tree.tokens.size());
        }
    }

    const bool chunk_geometry = dflash2_chunk_geometry_supported(decoder);
    constexpr bool tree_chunk = false;
    const bool chain_chunk = chunk_geometry && !decoder.config.tree && !use_adaptive_tree &&
        verify_rows <= 32u && gdn_verify_chunk_enabled();

    out.num_dflash_drafts = dflash_k;
    out.num_drafts = total_k;


    if (!chain_chunk) {
        ScopedTimer t(tm != nullptr ? &tm->gdn_snapshot_ms : nullptr);
        for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
            auto scope = shelf::gpu::ScopedDevice::create(g.device);
            if (!scope.ok()) return scope.status();
            Status st = spec_gdn_snapshot(*g.pool, decoder.sequence->slot,
                                          g.conv_snapshot, g.rec_snapshot, g.conv_bytes,
                                          g.rec_bytes, g.stream);
            if (!st.ok()) return st;
        }
    }

    std::vector<ScheduledRequest> requests;
    const uint64_t round_sample_index = decoder.sample_index;
    decoder.sample_index += verify_rows;
    static thread_local bool semantic_verify_recorded = false;
    const char* semantic_csv = nullptr;
    constexpr bool semantic_verify = false;
    (void)semantic_verify_recorded;
    if (semantic_verify) {
        shelf::execution::semantic_timing_begin(decoder.stream, 8192);
        semantic_verify_recorded = true;
    }
    shelf::kernel::DFlash2AdaptiveTreeDeviceOut adaptive_tree_host{};
    {
        ScopedTimer t(want_timing ? &tm->verify_ms : nullptr);
        ScheduledBatch batch;
        if (use_adaptive_tree) {
            batch = make_verify_batch(
                *decoder.sequence, requests,
                decoder.gdn_ranks.front().adaptive_tree_dev->verify_tokens, verify_rows,
                position, verify_rows, true, TokenIdsLocation::Device,
                &decoder.sampling, round_sample_index);
        } else if (bridge) {
            batch = make_verify_batch(
                *decoder.sequence, requests, decoder.verify_token_ids_device, verify_rows,
                position, verify_rows, true, TokenIdsLocation::Device,
                &decoder.sampling, round_sample_index);
        } else {
            verify_host[0] = pending_token;
            for (uint32_t i = 0; i < total_k; ++i) verify_host[i + 1u] = drafts[i];
            if (decoder.config.tree) std::copy(tree.tokens.begin(), tree.tokens.end(), verify_host.begin());
            batch = make_verify_batch(
                *decoder.sequence, requests, verify_host.data(), verify_rows, position,
                verify_rows, true, TokenIdsLocation::Host, &decoder.sampling,
                round_sample_index);
        }
        batch.sampled_ids_only = decoder.config.sampled_ids_only;
        requests[0].presence_tokens = decoder.presence_tokens;
        requests[0].presence_token_count = decoder.presence_token_count;
        std::vector<ExecuteBatchOptions> options = build_gdn_options(
            decoder, decoder.config.tree ? verify_rows : total_k);
        if (chain_chunk) {
            for (auto& option : options) option.gdn_compact.defer_state_store = 1u;
        }
        if (use_adaptive_tree) {
            for (std::size_t r = 0u; r < options.size(); ++r) {
                auto* td = decoder.gdn_ranks[r].adaptive_tree_dev;
                options[r].device_token_ids = td->verify_tokens;
                options[r].tree_row_parent = td->tree_parent;
                options[r].tree_anc_offsets = td->tree_anc_offsets;
                options[r].tree_anc_positions = td->tree_anc_positions;
                options[r].rope_positions = td->tree_rope_positions;
                options[r].tree_committed_end = position;
                options[r].tree_committed_end_rows = td->tree_committed_end;
                options[r].tree_has_mask_dev = &td->has_tree_mask;
            }
        }
        if (decoder.config.tree) {
            const std::vector<uint32_t> committed_end(verify_rows, position);
            for (std::size_t r = 0; r < options.size(); ++r) {
                auto& g = decoder.gdn_ranks[r];
                auto scope = shelf::gpu::ScopedDevice::create(g.device);
                if (!scope.ok()) return scope.status();
                const auto copy = [&](void* dst, const void* src, size_t bytes) {
                    return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
                };
                if (copy(g.tree_parent, tree.parent.data(), tree.parent.size() * sizeof(int32_t)) != hipSuccess ||
                    copy(g.tree_offsets, tree.ancestor_offsets.data(), tree.ancestor_offsets.size() * sizeof(uint32_t)) != hipSuccess ||
                    copy(g.tree_ancestors, tree.ancestor_positions.data(), tree.ancestor_positions.size() * sizeof(uint32_t)) != hipSuccess ||
                    copy(g.tree_rope, tree.rope_positions.data(), tree.rope_positions.size() * sizeof(uint32_t)) != hipSuccess ||
                    copy(g.tree_committed_end, committed_end.data(), committed_end.size() * sizeof(uint32_t)) != hipSuccess) {
                    return Status::hip_error("dflash2 tree metadata upload", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
                }
                options[r].tree_row_parent = g.tree_parent;
                options[r].tree_anc_offsets = g.tree_offsets;
                options[r].tree_anc_positions = g.tree_ancestors;
                options[r].rope_positions = g.tree_rope;
                options[r].tree_committed_end = position;
                options[r].tree_committed_end_rows = g.tree_committed_end;
                if (tree_chunk) {
                    options[r].gdn_spec_history.recurrent_history = nullptr;
                    options[r].gdn_compact.defer_state_store = 1u;
                    continue;
                }
                if (!tree_compact) {
                    options[r].gdn_compact = {};
                    continue;
                }
                // A non-adjacent child reloads its parent's state. Adjacent
                // children continue from registers and need no snapshot.
                std::vector<uint32_t> capture(verify_rows, 0u);
                for (uint32_t row = 1; row < verify_rows; ++row) {
                    const int32_t parent = tree.parent[row];
                    if (parent >= 0 && parent != static_cast<int32_t>(row) - 1)
                        capture[static_cast<uint32_t>(parent)] = 1u;
                }
                if (copy(g.tree_selected, capture.data(), capture.size() * sizeof(uint32_t)) != hipSuccess)
                    return Status::hip_error("dflash2 tree snapshot mask upload", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
                options[r].gdn_spec_history.recurrent_capture_mask = reinterpret_cast<const uint32_t*>(g.tree_selected);
            }
        }
        if (want_timing) {
            const hipError_t start_err =
                hipEventRecord(decoder.verify_start_event, decoder.stream);
            if (start_err != hipSuccess) {
                return Status::hip_error("dflash2 verify start event",
                                         hipGetErrorString(start_err), __FILE__, __LINE__);
            }
            verify_events_recorded = true;
        }
        if (decoder.tp_hook != nullptr) {
            auto executed = decoder.tp_hook->on_execute(batch, options.data());
            if (!executed.ok()) return executed.status();
            BatchExecutionOutput hook_output = executed.release();
            if (want_timing) {
                const hipError_t stop_err =
                    hipEventRecord(decoder.verify_stop_event, decoder.stream);
                if (stop_err != hipSuccess) {
                    return Status::hip_error("dflash2 verify stop event",
                                             hipGetErrorString(stop_err), __FILE__,
                                             __LINE__);
                }
            }
            sampled_device_ptr = hook_output.sampled_tokens.data<int32_t>();
            {
                ScopedTimer tc(want_timing ? &tm->decision_copy_ms : nullptr);
                const hipError_t err = hipMemcpy(
                    sampled.data(), hook_output.sampled_tokens.data<int32_t>(),
                    static_cast<std::size_t>(verify_rows) * sizeof(int32_t),
                    hipMemcpyDeviceToHost);
                if (err != hipSuccess) {
                    return Status::hip_error("dflash2 verify sample copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                if (use_adaptive_tree) {
                    constexpr std::size_t kHeaderBytes =
                        offsetof(shelf::kernel::DFlash2AdaptiveTreeDeviceOut, tree_depth);
                    const hipError_t herr = hipMemcpy(
                        &adaptive_tree_host, decoder.gdn_ranks.front().adaptive_tree_dev,
                        kHeaderBytes, hipMemcpyDeviceToHost);
                    if (herr != hipSuccess) {
                        return Status::hip_error("dflash2 adaptive tree header copy",
                                                 hipGetErrorString(herr), __FILE__, __LINE__);
                    }
                }
            }
        } else {
            auto submitted = submit_batch(*decoder.target, batch, decoder.stream, options[0]);
            if (!submitted.ok()) return submitted.status();
            PendingBatch pending = submitted.release();
            if (want_timing) {
                const hipError_t stop_err =
                    hipEventRecord(decoder.verify_stop_event, decoder.stream);
                if (stop_err != hipSuccess) {
                    return Status::hip_error("dflash2 verify stop event",
                                             hipGetErrorString(stop_err), __FILE__, __LINE__);
                }
            }
        sampled_device_ptr = pending.output.sampled_tokens.data<int32_t>();
        if (bridge) {
            const int32_t* sampled_device = sampled_device_ptr;
            const int32_t* relay_draft_src = precomputed_drafts != nullptr
                ? (decoder.verify_token_ids_device + 1)
                : proposal_device;
            hipError_t d_err = hipMemcpyAsync(
                decoder.decision_staging_device, relay_draft_src,
                static_cast<std::size_t>(total_k) * sizeof(int32_t),
                hipMemcpyDeviceToDevice, decoder.stream);
            if (d_err != hipSuccess) {
                return Status::hip_error("dflash2 decision draft relay",
                                         hipGetErrorString(d_err), __FILE__, __LINE__);
            }
            d_err = hipMemcpyAsync(
                decoder.decision_staging_device + kDFlash2SpecMaxVerifyRows,
                sampled_device, static_cast<std::size_t>(verify_rows) * sizeof(int32_t),
                hipMemcpyDeviceToDevice, decoder.stream);
            if (d_err != hipSuccess) {
                return Status::hip_error("dflash2 decision sample relay",
                                         hipGetErrorString(d_err), __FILE__, __LINE__);
            }
            {
                ScopedTimer tw(want_timing ? &tm->decision_wait_ms : nullptr);
                if (hipStreamSynchronize(decoder.stream) != hipSuccess) {
                    return Status::hip_error(
                        "dflash2 decision sync", hipGetErrorString(hipGetLastError()),
                        __FILE__, __LINE__);
                }
            }
            {
                ScopedTimer tc(want_timing ? &tm->decision_copy_ms : nullptr);
                int32_t* decision_dst =
                    (decoder.decision_host_pinned != nullptr &&
                     decision_host.size() <= 2u * kDFlash2SpecMaxVerifyRows)
                        ? decoder.decision_host_pinned
                        : decision_host.data();
                const hipError_t err = hipMemcpyAsync(
                    decision_dst, decoder.decision_staging_device,
                    decision_host.size() * sizeof(int32_t), hipMemcpyDeviceToHost,
                    decoder.stream);
                if (err != hipSuccess || hipStreamSynchronize(decoder.stream) != hipSuccess) {
                    return Status::hip_error("dflash2 decision copy",
                                             hipGetErrorString(err != hipSuccess ? err : hipGetLastError()),
                                             __FILE__, __LINE__);
                }
                if (decision_dst == decoder.decision_host_pinned) {
                    std::copy_n(decision_dst, decision_host.size(), decision_host.begin());
                }
            }
            for (uint32_t i = 0; i < total_k; ++i) drafts[i] = decision_host[i];
            for (uint32_t i = 0; i < verify_rows; ++i) {
                sampled[i] = decision_host[kDFlash2SpecMaxVerifyRows + i];
            }
            auto completed =
                complete_batch(*decoder.target, std::move(pending), decoder.stream);
            if (!completed.ok()) return completed.status();
        } else {
            BatchExecutionOutput output;
            {
                ScopedTimer tw(want_timing ? &tm->decision_wait_ms : nullptr);
                auto completed =
                    complete_batch(*decoder.target, std::move(pending), decoder.stream);
                if (!completed.ok()) return completed.status();
                output = completed.release();
            }
            {
                ScopedTimer tc(want_timing ? &tm->decision_copy_ms : nullptr);
                const hipError_t err = hipMemcpy(
                    sampled.data(), output.sampled_tokens.data<int32_t>(),
                    static_cast<std::size_t>(verify_rows) * sizeof(int32_t),
                    hipMemcpyDeviceToHost);
                if (err != hipSuccess) {
                    return Status::hip_error("dflash2 verify sample copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                if (use_adaptive_tree) {
                    constexpr std::size_t kHeaderBytes =
                        offsetof(shelf::kernel::DFlash2AdaptiveTreeDeviceOut, tree_depth);
                    const hipError_t herr = hipMemcpy(
                        &adaptive_tree_host, decoder.gdn_ranks.front().adaptive_tree_dev,
                        kHeaderBytes, hipMemcpyDeviceToHost);
                    if (herr != hipSuccess) {
                        return Status::hip_error("dflash2 adaptive tree header copy",
                                                 hipGetErrorString(herr), __FILE__, __LINE__);
                    }
                }
            }
        }
        }
    }

    if (semantic_verify) shelf::execution::semantic_timing_end(decoder.stream, semantic_csv);

    if (want_timing && draft_events_recorded) {
        float elapsed = 0.0f;
        if (hipEventElapsedTime(&elapsed, decoder.draft_start_event,
                                decoder.draft_stop_event) == hipSuccess) {
            tm->draft_gpu_ms += static_cast<double>(elapsed);
        }
    }
    if (want_timing && verify_events_recorded) {
        float elapsed = 0.0f;
        if (hipEventElapsedTime(&elapsed, decoder.verify_start_event,
                                decoder.verify_stop_event) == hipSuccess) {
            tm->verify_gpu_ms += static_cast<double>(elapsed);
        }
    }

    SpecVerifyResult result;
    if (sampled[0] < 0) {
        return Status::invalid_state("verify produced no sampled token", __FILE__,
                                     __LINE__);
    }
    DFlash2TreeWalk walk;
    bool adaptive_tree_active = false;
    if (use_adaptive_tree) {
        if (adaptive_tree_host.num_nodes != verify_rows) {
            return Status::invalid_state("dflash2 adaptive tree node count mismatch",
                                         __FILE__, __LINE__);
        }
        if (adaptive_tree_host.has_tree_mask != 0u) {
            adaptive_tree_active = true;
            {
                ScopedTimer t(want_timing ? &tm->tree_walk_ms : nullptr);
                if (!walk_dflash2_tree(
                        std::span<const int32_t>(adaptive_tree_host.verify_tokens, verify_rows),
                        std::span<const int32_t>(adaptive_tree_host.tree_parent, verify_rows),
                        std::span<const int32_t>(sampled.data(), verify_rows), walk)) {
                    return Status::invalid_state("dflash2 adaptive tree walk failed",
                                                 __FILE__, __LINE__);
                }
            }
            std::vector<int32_t> adaptive_tokens(
                adaptive_tree_host.verify_tokens,
                adaptive_tree_host.verify_tokens + verify_rows);
            Status tree_decision = spec_tree_decision(adaptive_tokens, walk, total_k, result);
            if (!tree_decision.ok()) return tree_decision;
        } else {
            for (uint32_t i = 0u; i < total_k; ++i) {
                drafts[i] = adaptive_tree_host.verify_tokens[i + 1u];
            }
            Status accept = spec_greedy_accept(drafts.data(), total_k, sampled.data(), true, result);
            if (!accept.ok()) return accept;
        }
    } else if (decoder.config.tree) {
        {
            ScopedTimer t(want_timing ? &tm->tree_walk_ms : nullptr);
            if (!walk_dflash2_tree(tree.tokens, tree.parent,
                                   std::span<const int32_t>(sampled.data(), verify_rows), walk)) {
                return Status::invalid_state("dflash2 tree walk failed", __FILE__, __LINE__);
            }
        }
        Status tree_decision = spec_tree_decision(tree.tokens, walk, total_k, result);
        if (!tree_decision.ok()) return tree_decision;
    } else {
        Status accept = spec_greedy_accept(drafts.data(), total_k, sampled.data(), true, result);
        if (!accept.ok()) return accept;
    }
    const bool phase_boundary = spec_truncate_after_token(result, stop_after_token);
    out.finished = spec_bound_result(result, remaining_tokens, decoder.config.eos_tokens);
    const uint32_t accepted = result.num_accepted_drafts;
    if (bridge && decoder.target->external_input_append_history) {
        std::array<int32_t, kDFlash2SpecMaxVerifyRows> committed{};
        committed[0] = pending_token;
        for (uint32_t j = 0u; j < accepted; ++j) committed[1u + j] = drafts[j];
        Status hist_st = decoder.target->external_input_append_history(
            decoder.sequence->slot, position,
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(accepted) + 1u));
        if (!hist_st.ok()) return hist_st;
    }
    out.num_accepted = accepted;
    out.emitted_count = std::min(static_cast<uint32_t>(result.emitted_tokens.size()),
                                 remaining_tokens);
    for (uint32_t i = 0; i < out.emitted_count; ++i) {
        out.emitted[i] = result.emitted_tokens[i];
    }
    if (result.correction_valid) {
        out.pending_token = result.correction_token;
    } else if (result.bonus_token_valid) {
        out.pending_token = result.bonus_token;
    } else {
        out.pending_token = -1;
    }
    const uint32_t page_tokens = decoder.sequence->kv_pool()->page_tokens();
    if (page_tokens == 0u) {
        return Status::invalid_state("dflash2_spec_step: page_tokens is zero", __FILE__,
                                     __LINE__);
    }

    if (adaptive_tree_active) {
        ScopedTimer t(want_timing ? &tm->tree_commit_ms : nullptr);
        bool need_gather = false;
        for (uint32_t i = 0u; i <= accepted; ++i) {
            if (walk.rows[i] != i) {
                need_gather = true;
                break;
            }
        }
        if (need_gather) {
            ScopedTimer gather_timer(want_timing ? &tm->tree_gather_ms : nullptr);
            Status st = gather_tree_path(
                decoder, position,
                std::span<const uint32_t>(walk.rows.data(), accepted + 1u));
            if (!st.ok()) return st;
        }
        ScopedTimer append_timer(want_timing ? &tm->tree_append_ms : nullptr);
        decoder.sequence->position = position + accepted + 1u;
        Status st = append_committed(decoder, position, accepted + 1u);
        if (!st.ok()) return st;
        st = spec_trim_kv_to_position(*decoder.sequence, page_tokens, decoder.stream);
        if (!st.ok()) return st;
        if (tm != nullptr) {
            if (accepted == total_k) ++tm->full_accepts;
            else ++tm->partial_accepts;
        }
    } else if (decoder.config.tree) {
        ScopedTimer t(want_timing ? &tm->tree_commit_ms : nullptr);
        const bool restore_needed = walk.rows[accepted] != verify_rows - 1u;
        constexpr bool profile_commit = false;
        if (profile_commit && hipEventRecord(decoder.draft_start_event, decoder.stream) != hipSuccess)
            return Status::hip_error("dflash2 restore event", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
        {
            ScopedTimer restore_timer(want_timing ? &tm->tree_restore_ms : nullptr);
            if (tree_chunk) {
                for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
                    auto scope = shelf::gpu::ScopedDevice::create(g.device);
                    if (!scope.ok()) return scope.status();
                    Status st = restore_gdn_spec_conv(*g.pool, decoder.sequence->slot, g.history,
                                                      walk.rows[accepted], g.stream);
                    if (!st.ok()) return st;
                    std::vector<int32_t> replay_rows;
                    for (uint32_t i = 0u; i <= accepted; ++i)
                        replay_rows.push_back(static_cast<int32_t>(walk.rows[i]));
                    const hipError_t err = hipMemcpy(g.tree_selected, replay_rows.data(),
                        replay_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                    if (err != hipSuccess)
                        return Status::hip_error("dflash2 tree replay rows upload", hipGetErrorString(err), __FILE__, __LINE__);
                    GdnCompactLogDeviceView compact = make_gdn_compact_view(
                        g.compact_delta, g.compact_k, g.compact_a,
                        g.compact_delta_layer_stride, g.compact_k_layer_stride,
                        g.compact_a_layer_stride);
                    const uint32_t rank_kh =
                        g.gdn_key_heads != 0u ? g.gdn_key_heads : decoder.gdn_key_heads;
                    st = commit_gdn_compact_log(*g.pool, decoder.sequence->slot, compact,
                        g.commit_request, static_cast<uint32_t>(replay_rows.size()),
                        rank_kh, g.stream, g.tree_selected, verify_rows, true);
                    if (!st.ok()) return st;
                }
            } else if (restore_needed && !tree_compact) {
                for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
                    auto scope = shelf::gpu::ScopedDevice::create(g.device);
                    if (!scope.ok()) return scope.status();
                    Status st = restore_gdn_spec_history(*g.pool, decoder.sequence->slot,
                                                         g.history, walk.rows[accepted], g.stream);
                    if (!st.ok()) return st;
                }
            } else if (restore_needed) {
                // The last non-adjacent edge has a captured parent. Replay
                // only the suffix after it, or the whole path from the round
                // snapshot when the path has no such edge.
                uint32_t suffix = 0u;
                for (uint32_t i = 1u; i <= accepted; ++i)
                    if (walk.rows[i] != walk.rows[i - 1u] + 1u) suffix = i;
                for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
                    auto scope = shelf::gpu::ScopedDevice::create(g.device);
                    if (!scope.ok()) return scope.status();
                    Status st = suffix != 0u
                        ? restore_gdn_spec_history(*g.pool, decoder.sequence->slot, g.history,
                                                   walk.rows[suffix - 1u], g.stream)
                        : spec_gdn_restore(*g.pool, decoder.sequence->slot, g.conv_snapshot,
                                           g.rec_snapshot, g.conv_bytes, g.rec_bytes, g.stream);
                    if (!st.ok()) return st;
                    st = restore_gdn_spec_conv(*g.pool, decoder.sequence->slot, g.history,
                                               walk.rows[accepted], g.stream);
                    if (!st.ok()) return st;
                    std::vector<int32_t> replay_rows;
                    for (uint32_t i = suffix; i <= accepted; ++i)
                        replay_rows.push_back(static_cast<int32_t>(walk.rows[i]));
                    const hipError_t err = hipMemcpy(g.tree_selected, replay_rows.data(),
                        replay_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                    if (err != hipSuccess)
                        return Status::hip_error("dflash2 tree replay rows upload", hipGetErrorString(err), __FILE__, __LINE__);
                    GdnCompactLogDeviceView compact = make_gdn_compact_view(
                        g.compact_delta, g.compact_k, g.compact_a,
                        g.compact_delta_layer_stride, g.compact_k_layer_stride,
                        g.compact_a_layer_stride);
                    const uint32_t rank_kh =
                        g.gdn_key_heads != 0u ? g.gdn_key_heads : decoder.gdn_key_heads;
                    st = commit_gdn_compact_log(*g.pool, decoder.sequence->slot, compact,
                        g.commit_request, static_cast<uint32_t>(replay_rows.size()),
                        rank_kh, g.stream, g.tree_selected, verify_rows, true);
                    if (!st.ok()) return st;
                }
            }
        }
        for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
            if (g.spec_state.qsa.partial == nullptr || g.replay_rows == nullptr ||
                g.executor == nullptr)
                continue;
            if (accepted + 1u > g.spec_state.qsa.rows) {
                return Status::invalid_state("dflash2 tree replay exceeds the QSA history",
                                             __FILE__, __LINE__);
            }
            auto scope = shelf::gpu::ScopedDevice::create(g.device);
            if (!scope.ok()) return scope.status();
            Status st = ::shelf::state::restore_spec_state(
                g.spec_pools, decoder.sequence->slot, g.spec_state, 0u, g.stream);
            if (!st.ok()) return st;
            std::vector<int32_t> replay_rows;
            std::vector<uint32_t> replay_positions;
            replay_rows.reserve(accepted + 1u);
            replay_positions.reserve(accepted + 1u);
            for (uint32_t i = 0u; i <= accepted; ++i) {
                const uint32_t source = walk.rows[i];
                if (source >= tree.rope_positions.size()) {
                    return Status::invalid_state("dflash2 tree replay position missing",
                                                 __FILE__, __LINE__);
                }
                replay_rows.push_back(static_cast<int32_t>(source));
                replay_positions.push_back(tree.rope_positions[source]);
            }
            const hipError_t rows_err = hipMemcpyAsync(
                g.replay_rows, replay_rows.data(),
                replay_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice, g.stream);
            const hipError_t pos_err = hipMemcpyAsync(
                g.replay_positions, replay_positions.data(),
                replay_positions.size() * sizeof(uint32_t), hipMemcpyHostToDevice, g.stream);
            if (rows_err != hipSuccess || pos_err != hipSuccess) {
                return Status::hip_error("dflash2 tree replay rows upload",
                                         hipGetErrorString(hipGetLastError()), __FILE__,
                                         __LINE__);
            }
            QsaSpecReplayRequest request{&g.spec_state.qsa, g.replay_rows,
                                         g.replay_positions, accepted + 1u,
                                         decoder.sequence->slot};
            st = replay_qsa_spec_state(*g.executor, request, g.stream);
            if (!st.ok()) return st;
        }
        if (profile_commit && hipEventRecord(decoder.draft_stop_event, decoder.stream) != hipSuccess)
            return Status::hip_error("dflash2 restore event", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
        if (decoder.config.tree_extra != 0u || decoder.config.tree_budget != 0u) {
            bool need_gather = false;
            for (uint32_t i = 0u; i <= accepted; ++i) {
                if (walk.rows[i] != i) {
                    need_gather = true;
                    break;
                }
            }
            if (need_gather) {
                if (profile_commit && hipEventRecord(decoder.verify_start_event, decoder.stream) != hipSuccess)
                    return Status::hip_error("dflash2 gather event", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
                ScopedTimer gather_timer(want_timing ? &tm->tree_gather_ms : nullptr);
                Status st = gather_tree_path(decoder, position,
                    std::span<const uint32_t>(walk.rows.data(), accepted + 1u));
                if (!st.ok()) return st;
            }
            if (profile_commit) {
                hipError_t err = hipEventRecord(decoder.verify_stop_event, decoder.stream);
                if (err == hipSuccess) err = hipEventSynchronize(decoder.verify_stop_event);
                float restore_ms = 0.0f, gather_ms = 0.0f;
                if (err == hipSuccess) err = hipEventElapsedTime(&restore_ms, decoder.draft_start_event, decoder.draft_stop_event);
                if (err == hipSuccess) err = hipEventElapsedTime(&gather_ms, decoder.verify_start_event, decoder.verify_stop_event);
                if (err != hipSuccess) return Status::hip_error("dflash2 commit timing", hipGetErrorString(err), __FILE__, __LINE__);
                std::fprintf(stderr, "DFLASH2_TREE_COMMIT_GPU restore_ms=%.6f gather_ms=%.6f restore_skipped=%u\n", restore_ms, gather_ms, restore_needed || tree_chunk ? 0u : 1u);
            }
        }
        ScopedTimer append_timer(want_timing ? &tm->tree_append_ms : nullptr);
        decoder.sequence->position = position + accepted + 1u;
        Status st = append_committed(decoder, position, accepted + 1u);
        if (!st.ok()) return st;
        st = spec_trim_kv_to_position(*decoder.sequence, page_tokens, decoder.stream);
        if (!st.ok()) return st;
        if (tm != nullptr) {
            if (accepted == total_k) ++tm->full_accepts;
            else ++tm->partial_accepts;
        }
    } else {
        const bool partial = accepted < total_k;
        const auto commit = gdn_chain_commit(chain_chunk, total_k, accepted);
        if (partial) {
            ScopedTimer t(tm != nullptr ? &tm->gdn_restore_ms : nullptr);
            for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
                auto scope = shelf::gpu::ScopedDevice::create(g.device);
                if (!scope.ok()) return scope.status();
                if (commit.restore_anchor) {
                    Status st = spec_gdn_restore(*g.pool, decoder.sequence->slot,
                        g.conv_snapshot, g.rec_snapshot, g.conv_bytes, g.rec_bytes, g.stream);
                    if (!st.ok()) return st;
                }
                Status st = restore_gdn_spec_conv(*g.pool, decoder.sequence->slot, g.history,
                                                  accepted, g.stream);
                if (!st.ok()) return st;
                if (accepted + 1u <= g.spec_state.qsa.rows ||
                    (phase_boundary && g.spec_state.ple.store != nullptr)) {
                    st = ::shelf::state::restore_spec_state(
                        g.spec_pools, decoder.sequence->slot, g.spec_state,
                        accepted + 1u, g.stream);
                    if (!st.ok()) return st;
                }
            }
        }
        if (commit.replay_rows != 0u) {
            ScopedTimer t(tm != nullptr ? &tm->rerun_ms : nullptr);
            for (DFlash2GdnRankState& g : decoder.gdn_ranks) {
                auto scope = shelf::gpu::ScopedDevice::create(g.device);
                if (!scope.ok()) return scope.status();
                GdnCompactLogDeviceView compact = make_gdn_compact_view(
                    g.compact_delta, g.compact_k, g.compact_a, g.compact_delta_layer_stride,
                    g.compact_k_layer_stride, g.compact_a_layer_stride);
                const uint32_t rank_kh =
                    g.gdn_key_heads != 0u ? g.gdn_key_heads : decoder.gdn_key_heads;
                Status st = commit_gdn_compact_log(
                    *g.pool, decoder.sequence->slot, compact, g.commit_request,
                    commit.replay_rows, rank_kh, g.stream, nullptr, 0u, true);
                if (!st.ok()) return st;
            }
        }
        decoder.sequence->position = position + accepted + 1u;
        {
            ScopedTimer t(tm != nullptr ? &tm->dflash_commit_ms : nullptr);
            Status st = append_committed(decoder, position, accepted + 1u);
            if (!st.ok()) return st;
            st = spec_trim_kv_to_position(*decoder.sequence, page_tokens, decoder.stream);
            if (!st.ok()) return st;
        }
        if (tm != nullptr) {
            if (partial) ++tm->partial_accepts;
            else ++tm->full_accepts;
        }
    }

    if (tm != nullptr) {
        tm->accepted_drafts += accepted;
        tm->generated_tokens += out.emitted_count;
        tm->verify_rows_total += verify_rows;
        if (accepted >= dflash_k) ++tm->dflash_prefix_full_accepts;
        tm->gdn_history_bytes = 0u;
        for (const DFlash2GdnRankState& g : decoder.gdn_ranks) {
            if (!g.history.initialized) continue;
            tm->gdn_history_bytes +=
                static_cast<uint64_t>(g.history.rows) *
                static_cast<uint64_t>(g.history.conv_state_bytes +
                                      g.history.recurrent_state_bytes);
        }
    }

    for (uint32_t i = 0; i < out.emitted_count; ++i) {
        if (shelf::scheduling::is_stop_token(decoder.config.eos_tokens, out.emitted[i])) {
            out.emitted_count = i + 1u;
            out.finished = true;
            break;
        }
    }
    if (shelf::scheduling::is_stop_token(decoder.config.eos_tokens, out.pending_token)) out.finished = true;
    commit_history_tokens(decoder, out.emitted.data(), out.emitted_count);
    return out;
}

Result<DFlash2SpecIterationOutput> dflash2_spec_step(
    DFlash2SpecDecoder& decoder, int32_t pending_token, uint32_t remaining_tokens,
    uint32_t proposal_drafts, const int32_t* precomputed_drafts, uint32_t verify_limit,
    int32_t stop_after_token, OnlineNgramMatcher* matcher) {
    if (decoder.config.tree) return Status::invalid_state("chain step with tree workspace", __FILE__, __LINE__);
    return dflash2_spec_step_impl(decoder, pending_token, remaining_tokens, proposal_drafts,
                                  precomputed_drafts, verify_limit, stop_after_token, matcher);
}

Result<DFlash2SpecIterationOutput> dflash2_spec_step_tree(
    DFlash2SpecDecoder& decoder, int32_t pending_token, uint32_t remaining_tokens,
    uint32_t verify_limit, int32_t stop_after_token, OnlineNgramMatcher* matcher) {
    if (!decoder.config.tree) return Status::invalid_state("tree step without tree workspace", __FILE__, __LINE__);
    return dflash2_spec_step_impl(decoder, pending_token, remaining_tokens, 0u, nullptr,
                                  verify_limit, stop_after_token, matcher);
}

namespace {

std::vector<ExecuteBatchOptions> build_batch_gdn_options(
    DFlash2SpecBatchContext& ctx,
    uint32_t capture_rows,
    bool tree_mode) {
    std::vector<ExecuteBatchOptions> options(ctx.history.size());
    for (std::size_t r = 0; r < options.size(); ++r) {
        SpecVerifyStateView view;
        view.gdn_history = gdn_spec_history_view(ctx.history[r], capture_rows);
        view.gdn_compact = make_gdn_compact_view(
            ctx.compact[r].delta, ctx.compact[r].k, ctx.compact[r].a,
            ctx.compact[r].delta_layer_stride, ctx.compact[r].k_layer_stride,
            ctx.compact[r].a_layer_stride, 1u);
        view.qsa_history = ctx.spec_state[r].qsa;
        if (!tree_mode) {
            view.qsa_history.key_journal = nullptr;
            view.qsa_history.journal_state_stride = 0u;
        }
        view.ple_history = ctx.spec_state[r].ple;
        options[r] = make_verify_options(view, true);
        options[r].adaptive_dflash2_verify = ctx.adaptive && !tree_mode;
    }
    return options;
}

std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> batch_target_taps(
    const DFlash2SpecDecoder& decoder,
    uint32_t row_begin) {
    std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> taps{};
    collect_target_taps(*decoder.target, taps);
    for (uint32_t t = 0; t < decoder.target->config.target_hidden_tap_count; ++t) {
        taps[t] += static_cast<std::size_t>(row_begin) * decoder.hidden_size;
    }
    return taps;
}


}  // namespace


Result<std::vector<int32_t>> dflash2_spec_propose_slot(
    DFlash2SpecBatchContext& context, const DFlash2SpecBatchSlot& slot) {
    DFlash2SpecDecoder* decoder = slot.decoder;
    if (decoder == nullptr || !decoder->initialized || decoder->sequence == nullptr ||
        decoder->draft == nullptr || decoder->context == nullptr ||
        context.verify_token_ids_device == nullptr) {
        return Status::invalid_argument("invalid draft slot", __FILE__, __LINE__);
    }
    const uint32_t position = decoder->sequence->position;
    const uint32_t room = decoder->sequence->max_seq_len > position
        ? decoder->sequence->max_seq_len - position : 0u;
    uint32_t drafts = slot.remaining_tokens > 1u && room >= 2u
        ? std::min(slot.num_drafts, std::min(slot.remaining_tokens - 1u, room - 1u)) : 0u;
    if (slot.thinking_allowance != kDFlash2NoThinkingAllowance)
        drafts = std::min(drafts, slot.thinking_allowance);
    if (slot.page_tokens != 0u && !slot.capture_boundary && drafts > 0u)
        drafts = std::min(drafts, slot.page_tokens - position % slot.page_tokens - 1u);
    std::vector<int32_t> result(drafts);
    if (drafts == 0u) return result;
    dflash2::DFlash2ProposeRequest request;
    request.context = decoder->context;
    request.anchor_token = slot.anchor_token;
    request.num_drafts = drafts;
    request.sampling = make_dflash2_selector_sampling(*decoder, decoder->sample_index);
    int32_t* output = context.verify_token_ids_device;
    const Status st = dflash2::dflash2_propose_batch(
        *decoder->draft, &request, &output, 1u, decoder->stream);
    if (!st.ok()) return st;
    hipError_t err = hipStreamSynchronize(decoder->stream);
    if (err == hipSuccess)
        err = hipMemcpy(result.data(), output, drafts * sizeof(int32_t), hipMemcpyDeviceToHost);
    if (err != hipSuccess)
        return Status::hip_error("draft copy", hipGetErrorString(err), __FILE__, __LINE__);
    return result;
}

namespace {

Status build_batch_plans(
    const DFlash2SpecBatchContext& context,
    std::span<const DFlash2SpecBatchSlot> slots,
    uint32_t other_decoding_requests,
    uint32_t row_offset,
    std::vector<DFlash2SpecBatchPreparedSlot>& plans,
    DFlash2SpecBatchPreview& preview) {
    if (!context.initialized) {
        return Status::invalid_state("batch context is not initialized", __FILE__, __LINE__);
    }
    if (slots.empty()) {
        return Status::invalid_argument("batch step requires a slot", __FILE__, __LINE__);
    }

    plans.clear();
    plans.reserve(slots.size());
    preview = DFlash2SpecBatchPreview{};

    uint32_t row_cursor = row_offset;
    for (const DFlash2SpecBatchSlot& slot : slots) {
        DFlash2SpecDecoder* decoder = slot.decoder;
        if (decoder == nullptr || !decoder->initialized || decoder->sequence == nullptr ||
            decoder->target == nullptr || decoder->draft == nullptr ||
            decoder->context == nullptr || decoder->gdn_ranks.empty()) {
            return Status::invalid_argument("batch slot has an invalid decoder", __FILE__,
                                            __LINE__);
        }
        const uint32_t position = decoder->sequence->position;
        const uint32_t room =
            decoder->sequence->max_seq_len > position
                ? decoder->sequence->max_seq_len - position
                : 0u;
        uint32_t room_max = 0u;
        if (slot.remaining_tokens > 1u && room >= 2u) {
            room_max = std::min(slot.remaining_tokens - 1u, room - 1u);
        }
        const uint32_t drafts_limit =
            slot.thinking_allowance != kDFlash2NoThinkingAllowance
                ? std::min(slot.num_drafts, slot.thinking_allowance)
                : slot.num_drafts;
        uint32_t drafts = std::min(drafts_limit, room_max);
        if (slot.page_tokens != 0u && !slot.capture_boundary && drafts > 0u) {
            const uint32_t to_boundary =
                slot.page_tokens - (position % slot.page_tokens);
            if (drafts + 1u > to_boundary) {
                drafts = to_boundary - 1u;
            }
        }
        DFlash2SpecBatchPreparedSlot plan;
        plan.decoder = decoder;
        plan.slot = slot;
        plan.anchor = slot.anchor_token;
        plan.drafts = drafts;
        plan.proposal_drafts = std::max(drafts, std::min(slot.proposal_drafts, room_max));
        if (plan.proposal_drafts > plan.draft_tokens.size() ||
            (slot.precomputed_drafts == nullptr && plan.proposal_drafts > decoder->config.num_drafts)) {
            return Status::invalid_argument("batch proposal exceeds draft capacity", __FILE__,
                                            __LINE__);
        }
        plan.remaining = slot.remaining_tokens;
        plan.position = position;
        plan.max_tree_rows = std::min(room, slot.max_verify_rows);
        if (slot.page_tokens != 0u && !slot.capture_boundary)
            plan.max_tree_rows = std::min(plan.max_tree_rows, slot.page_tokens - position % slot.page_tokens);
        plan.sample_index = decoder->sample_index;
        plan.thinking_allowance = slot.thinking_allowance;
        plan.thinking_close_token = slot.thinking_close_token;
        plan.thinking_forced_token =
            slot.thinking_forced_token >= 0 ? slot.thinking_forced_token : slot.thinking_close_token;
        plan.thinking_force_unconditional = slot.thinking_force_unconditional;
        plan.batched = drafts > 0u || (slot.batch_anchor_only && room != 0u && slot.remaining_tokens != 0u);
        if (shelf::scheduling::is_stop_token(decoder->config.eos_tokens, slot.anchor_token)) {
            plan.stopped = true;
            plan.batched = false;
            plan.drafts = 0u;
        }
        plan.total_rows = drafts + 1u;
        if (plan.batched) {
            plan.row_begin = row_cursor;
            row_cursor += plan.total_rows;
            ++preview.verify_requests;
        }
        plans.push_back(std::move(plan));
    }

    preview.verify_rows = row_cursor - row_offset;

    const uint32_t speculative_count = preview.verify_requests;
    const uint32_t decoding_count = other_decoding_requests + static_cast<uint32_t>(std::count_if(
        plans.begin(), plans.end(), [](const DFlash2SpecBatchPreparedSlot& plan) { return !plan.stopped; }));
    preview.tree_budget = context.tree_budget_auto
        ? auto_dflash2_tree_budget(speculative_count, decoding_count) : context.tree_budget;
    preview.tree_mode = preview.tree_budget != 0u &&
        preview.tree_budget > plans.front().decoder->config.num_drafts + 1u &&
        std::none_of(slots.begin(), slots.end(), [](const auto& slot) {
            return slot.disable_tree || slot.decoder->sequence->in_rotg4_sink() ||
                   slot.token_bitmask != nullptr || slot.decoder->sampling.temperature != 0.0f;
        }) && std::any_of(plans.begin(), plans.end(), [](const auto& plan) {
            return plan.batched && plan.drafts != 0u && plan.slot.precomputed_drafts == nullptr;
        });
    bool bridge = !preview.tree_mode && context.verify_token_ids_device != nullptr &&
                  context.decision_staging_device != nullptr;
    if (bridge) {
        for (const DFlash2SpecBatchPreparedSlot& plan : plans) {
            if (!plan.batched) continue;
            if (!plan.decoder->device_token_bridge || plan.slot.token_bitmask != nullptr) {
                bridge = false;
                break;
            }
        }
    }
    preview.bridge = bridge;
    return Status::make_ok();
}

void mark_batch_phase(
    bool profile,
    bool profile_sync,
    hipStream_t stream,
    std::chrono::steady_clock::time_point& phase_start,
    double& explicit_sync_ms,
    unsigned& sync_errors,
    double& phase) {
    if (!profile) return;
    using Clock = std::chrono::steady_clock;
    if (profile_sync) {
        const auto sync_start = Clock::now();
        if (hipStreamSynchronize(stream) != hipSuccess) ++sync_errors;
        explicit_sync_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - sync_start).count();
    }
    const auto now = Clock::now();
    phase += std::chrono::duration<double, std::milli>(now - phase_start).count();
    phase_start = now;
}

}

Result<DFlash2SpecBatchPreview> dflash2_spec_preview_batch(
    const DFlash2SpecBatchContext& context,
    std::span<const DFlash2SpecBatchSlot> slots,
    uint32_t other_decoding_requests) {
    std::vector<DFlash2SpecBatchPreparedSlot> plans;
    DFlash2SpecBatchPreview preview;
    const Status st = build_batch_plans(
        context, slots, other_decoding_requests, 0u, plans, preview);
    if (!st.ok()) return st;
    return preview;
}

Result<DFlash2SpecBatchPrepared> dflash2_spec_prepare_batch(
    DFlash2SpecBatchContext& context,
    std::span<const DFlash2SpecBatchSlot> slots,
    uint32_t other_decoding_requests,
    uint32_t row_offset) {
    static const bool profile = false;
    const bool profile_sync = profile && false;
    using Clock = std::chrono::steady_clock;

    DFlash2SpecBatchPrepared prepared;
    prepared.row_offset = row_offset;
    prepared.phase_start = profile ? Clock::now() : Clock::time_point{};

    DFlash2SpecBatchPreview preview;
    const Status plan_st = build_batch_plans(
        context, slots, other_decoding_requests, row_offset, prepared.plans, preview);
    if (!plan_st.ok()) return plan_st;

    prepared.verify_requests = preview.verify_requests;
    prepared.verify_rows = preview.verify_rows;
    prepared.total_rows = preview.verify_rows == 0u ? 0u : (row_offset + preview.verify_rows);
    prepared.tree_budget = preview.tree_budget;
    prepared.tree_mode = preview.tree_mode;
    bool any_drafts = false;
    for (const DFlash2SpecBatchPreparedSlot& plan : prepared.plans) {
        if (plan.batched && plan.drafts != 0u) {
            any_drafts = true;
            break;
        }
    }
    prepared.pure_decode_mode =
        row_offset == 0u && prepared.verify_rows > 0u && !prepared.tree_mode && !any_drafts;
    prepared.bridge = prepared.pure_decode_mode ? false : preview.bridge;

    if (row_offset != 0u && prepared.tree_mode) {
        return Status::unsupported(
            "mixed batch does not support tree verification", __FILE__, __LINE__);
    }
    if (prepared.total_rows > context.max_rows) {
        return Status::invalid_argument("batch rows exceed context capacity", __FILE__,
                                        __LINE__);
    }
    if (prepared.total_rows > kDFlash2SpecMaxVerifyRows) {
        return Status::invalid_argument("batch rows exceed verify row cap", __FILE__, __LINE__);
    }

    if (context.tree_budget_auto && false) {
        const uint32_t decoding_count = other_decoding_requests + static_cast<uint32_t>(std::count_if(
            prepared.plans.begin(), prepared.plans.end(),
            [](const DFlash2SpecBatchPreparedSlot& plan) { return !plan.stopped; }));
        std::fprintf(stderr, "DFLASH2_TREE_ROUND speculative=%u budget=%u decoding=%u\n",
                     prepared.verify_requests, prepared.tree_budget, decoding_count);
    }

    for (const DFlash2SpecBatchPreparedSlot& plan : prepared.plans) {
        if (plan.decoder->timing != nullptr) {
            prepared.batch_timing = true;
            break;
        }
    }

    const hipStream_t trace_stream = prepared.plans.front().decoder->stream;
    mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                     prepared.explicit_sync_ms, prepared.sync_errors, prepared.setup_ms);

    if (prepared.verify_rows == 0u) {
        return prepared;
    }

    bool has_precomputed = false;
    if (prepared.bridge) {
        for (const DFlash2SpecBatchPreparedSlot& plan : prepared.plans) {
            if (plan.batched && plan.slot.precomputed_drafts != nullptr) {
                has_precomputed = true;
                break;
            }
        }
    }

    prepared.round_t0 = Clock::now();
    std::vector<int32_t> precomputed_upload_host;
    if (prepared.bridge && has_precomputed) {
        precomputed_upload_host.resize(prepared.plans.size() * kDFlash2SpecMaxVerifyRows);
    }
    std::vector<dflash2::DFlash2ProposeRequest> propose_requests;
    std::vector<int32_t*> propose_outputs;
    dflash2::DFlash2Executor* propose_executor = nullptr;
    hipStream_t propose_stream = nullptr;
    for (std::size_t i = 0; i < prepared.plans.size(); ++i) {
        DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
        if (!plan.batched) continue;
        DFlash2SpecDecoder& decoder = *plan.decoder;
        if (prepared.leader == nullptr) {
            prepared.leader = &decoder;
        }
        if (prepared.bridge) {
            const int32_t* anchor_src = &plan.anchor;
            if (context.verify_upload_host_pinned != nullptr && plan.row_begin < context.max_rows) {
                context.verify_upload_host_pinned[plan.row_begin] = plan.anchor;
                anchor_src = context.verify_upload_host_pinned + plan.row_begin;
            }
            const hipError_t anchor_err = hipMemcpyAsync(
                context.verify_token_ids_device + plan.row_begin, anchor_src,
                sizeof(int32_t), hipMemcpyHostToDevice, decoder.stream);
            if (anchor_err != hipSuccess) {
                return Status::hip_error("batch anchor upload",
                                         hipGetErrorString(anchor_err), __FILE__, __LINE__);
            }
        }
        if (plan.drafts == 0u) continue;
        if (plan.slot.precomputed_drafts != nullptr) {
            std::copy_n(plan.slot.precomputed_drafts, plan.drafts, plan.draft_tokens.begin());
            if (prepared.bridge) {
                int32_t* dst_host =
                    (context.verify_upload_host_pinned != nullptr &&
                     plan.row_begin + 1u + plan.drafts <= context.max_rows)
                        ? (context.verify_upload_host_pinned + plan.row_begin)
                        : (precomputed_upload_host.data() + i * kDFlash2SpecMaxVerifyRows);
                dst_host[0] = plan.anchor;
                std::copy_n(plan.slot.precomputed_drafts, plan.drafts, dst_host + 1u);
                const hipError_t upload_err = hipMemcpyAsync(
                    context.verify_token_ids_device + plan.row_begin, dst_host,
                    static_cast<std::size_t>(1u + plan.drafts) * sizeof(int32_t),
                    hipMemcpyHostToDevice, plan.decoder->stream);
                if (upload_err != hipSuccess) {
                    return Status::hip_error("batch precomputed upload",
                                             hipGetErrorString(upload_err), __FILE__, __LINE__);
                }
            }
            continue;
        }
        if (propose_executor == nullptr) {
            propose_executor = decoder.draft;
            prepared.propose_leader = &decoder;
            propose_stream = decoder.stream;
        } else if (decoder.draft != propose_executor || decoder.stream != propose_stream) {
            return Status::unsupported(
                "batch proposal requires a shared drafter executor and stream", __FILE__,
                __LINE__);
        }
        dflash2::DFlash2ProposeRequest request;
        request.context = decoder.context;
        request.anchor_token = plan.anchor;
        request.num_drafts = plan.proposal_drafts;
        request.sampling = make_dflash2_selector_sampling(decoder, plan.sample_index);
        propose_requests.push_back(request);
        if (plan.proposal_drafts > plan.drafts && decoder.verify_token_ids_device == nullptr) {
            return Status::invalid_state("batch proposal scratch is unavailable", __FILE__,
                                         __LINE__);
        }
        propose_outputs.push_back(plan.proposal_drafts > plan.drafts
                                      ? decoder.verify_token_ids_device
                                      : context.verify_token_ids_device + plan.row_begin + 1u);
    }
    if (propose_executor != nullptr) {
        if (prepared.batch_timing) {
            const hipError_t start_err =
                hipEventRecord(prepared.propose_leader->draft_start_event, propose_stream);
            if (start_err != hipSuccess) {
                return Status::hip_error("batch draft start event",
                                         hipGetErrorString(start_err), __FILE__, __LINE__);
            }
        }
        const Status st = dflash2::dflash2_propose_batch(
            *propose_executor, propose_requests.data(), propose_outputs.data(),
            static_cast<uint32_t>(propose_requests.size()), propose_stream);
        if (!st.ok()) return st;
        for (const DFlash2SpecBatchPreparedSlot& plan : prepared.plans) {
            if (!plan.batched || plan.slot.precomputed_drafts != nullptr ||
                plan.proposal_drafts == plan.drafts) continue;
            const hipError_t relay = hipMemcpyAsync(
                context.verify_token_ids_device + plan.row_begin + 1u,
                plan.decoder->verify_token_ids_device,
                static_cast<std::size_t>(plan.drafts) * sizeof(int32_t),
                hipMemcpyDeviceToDevice, propose_stream);
            if (relay != hipSuccess) {
                return Status::hip_error("batch draft prefix relay", hipGetErrorString(relay),
                                         __FILE__, __LINE__);
            }
        }
        if (prepared.batch_timing) {
            const hipError_t stop_err =
                hipEventRecord(prepared.propose_leader->draft_stop_event, propose_stream);
            if (stop_err != hipSuccess) {
                return Status::hip_error("batch draft stop event",
                                         hipGetErrorString(stop_err), __FILE__, __LINE__);
            }
        }
    }
    mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                     prepared.explicit_sync_ms, prepared.sync_errors, prepared.draft_ms);

    const bool need_host_drafts = !prepared.tree_mode;
    if (!prepared.bridge && need_host_drafts) {
        bool copied_any = false;
        for (std::size_t i = 0; i < prepared.plans.size(); ++i) {
            DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
            if (!plan.batched || !plan.drafts || plan.slot.precomputed_drafts != nullptr) continue;
            const hipError_t err = hipMemcpyAsync(
                plan.draft_tokens.data(), context.verify_token_ids_device + plan.row_begin + 1u,
                static_cast<std::size_t>(plan.drafts) * sizeof(int32_t),
                hipMemcpyDeviceToHost, plan.decoder->stream);
            if (err != hipSuccess) {
                return Status::hip_error("batch draft copy", hipGetErrorString(err), __FILE__,
                                         __LINE__);
            }
            copied_any = true;
        }
        if (copied_any) {
            const hipStream_t sync_stream =
                propose_stream != nullptr ? propose_stream : prepared.leader->stream;
            const hipError_t serr = hipStreamSynchronize(sync_stream);
            if (serr != hipSuccess) {
                return Status::hip_error("batch draft copy sync", hipGetErrorString(serr),
                                         __FILE__, __LINE__);
            }
        }
    }

    if (prepared.tree_mode) {
        if (context.tree.empty())
            return Status::invalid_state("batch tree scratch is unavailable", __FILE__, __LINE__);
        uint32_t proposal_row = 0u;
        for (std::size_t i = 0; i < prepared.plans.size(); ++i) {
            DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
            if (!plan.batched) continue;
            if (plan.slot.precomputed_drafts != nullptr || plan.drafts == 0u) {
                plan.tree = make_dflash2_tree(plan.anchor,
                    std::span(plan.draft_tokens.data(), plan.drafts), {}, 0u, plan.position);
                continue;
            }
            const uint32_t row = propose_requests.size() == 1u ? 0u : proposal_row + 1u;
            Status st = select_budget_tree(*plan.decoder, plan.anchor, plan.position, plan.max_tree_rows,
                prepared.tree_budget, plan.drafts, row,
                std::span<const int32_t>(plan.draft_tokens.data(), plan.drafts),
                reinterpret_cast<shelf::kernel::DFlash2TreeProbabilities*>(context.tree.front().probability_scratch),
                plan.tree);
            if (!st.ok()) return st;
            proposal_row += plan.proposal_drafts + 1u;
        }
        uint32_t row_cursor = row_offset;
        for (DFlash2SpecBatchPreparedSlot& plan : prepared.plans) {
            if (!plan.batched) continue;
            plan.row_begin = row_cursor;
            plan.total_rows = static_cast<uint32_t>(plan.tree.tokens.size());
            row_cursor += plan.total_rows;
        }
        prepared.verify_rows = row_cursor - row_offset;
        prepared.total_rows = row_cursor;
        if (prepared.total_rows > context.max_rows || prepared.total_rows > kDFlash2SpecMaxVerifyRows)
            return Status::invalid_argument("batch tree rows exceed capacity", __FILE__, __LINE__);
    }

    mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                     prepared.explicit_sync_ms, prepared.sync_errors, prepared.selection_ms);

    if (prepared.tree_mode) {
        for (std::size_t i = 0; i < prepared.plans.size(); ++i) {
            DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
            if (!plan.batched) continue;
            DFlash2SpecDecoder& decoder = *plan.decoder;
            for (DFlash2GdnRankState& state : decoder.gdn_ranks) {
                auto scope = shelf::gpu::ScopedDevice::create(state.device);
                if (!scope.ok()) return scope.status();
                const Status st = spec_gdn_snapshot_conv(
                    *state.pool, decoder.sequence->slot, state.conv_snapshot,
                    state.conv_bytes, state.stream);
                if (!st.ok()) return st;
            }
        }
    }

    if (!prepared.bridge) {
        prepared.token_ids.reserve(prepared.verify_rows);
    }
    prepared.requests.reserve(prepared.verify_requests);
    for (std::size_t i = 0; i < prepared.plans.size(); ++i) {
        DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
        if (!plan.batched) continue;
        DFlash2SpecDecoder& decoder = *plan.decoder;
        if (prepared.tree_mode) {
            prepared.token_ids.insert(
                prepared.token_ids.end(), plan.tree.tokens.begin(), plan.tree.tokens.end());
        } else if (!prepared.bridge) {
            prepared.token_ids.push_back(plan.anchor);
            for (uint32_t j = 0; j < plan.drafts; ++j) {
                prepared.token_ids.push_back(plan.draft_tokens[j]);
            }
        }
        ScheduledRequest req;
        req.sequence = decoder.sequence;
        req.handle = decoder.sequence->request_handle();
        req.execution_class = prepared.pure_decode_mode
            ? ::shelf::runtime::ExecutionClass::DECODE
            : ::shelf::runtime::ExecutionClass::SPEC_VERIFY;
        req.token_begin = plan.row_begin;
        req.num_tokens = plan.total_rows;
        req.prefix_tokens = plan.position;
        req.compute_logits = true;
        req.sample = true;
        req.num_output_rows = plan.total_rows;
        req.sampling = decoder.sampling;
        req.token_bitmask = plan.slot.token_bitmask;
        req.token_bitmask_row_stride = plan.slot.token_bitmask_row_stride_words;
        req.presence_tokens = decoder.presence_tokens;
        req.presence_token_count = decoder.presence_token_count;
        req.sampling_index = plan.sample_index;
        prepared.requests.push_back(req);
    }

    prepared.options = prepared.pure_decode_mode
        ? std::vector<ExecuteBatchOptions>(context.history.size())
        : build_batch_gdn_options(context, prepared.total_rows, prepared.tree_mode);
    if (prepared.pure_decode_mode) {
        const bool all_skip_append = std::all_of(
            prepared.plans.begin(), prepared.plans.end(), [](const auto& plan) {
                return !plan.batched || plan.slot.skip_context_append;
            });
        if (all_skip_append) {
            for (auto& opt : prepared.options) opt.skip_target_taps = true;
        }
    }
    if (prepared.tree_mode) {
        uint32_t ancestor_cursor = 0u;
        for (const DFlash2SpecBatchPreparedSlot& plan : prepared.plans) {
            if (!plan.batched) continue;
            if (plan.tree.ancestor_positions.size() > context.tree_ancestors_host.size() - ancestor_cursor)
                return Status::invalid_argument("batch tree ancestors exceed capacity", __FILE__, __LINE__);
            for (uint32_t j = 0; j < plan.total_rows; ++j) {
                const uint32_t row = plan.row_begin + j;
                const int32_t parent = plan.tree.parent[j];
                context.tree_parent_host[row] = parent < 0 ? -1 : parent + static_cast<int32_t>(plan.row_begin);
                context.tree_depth_host[row] = plan.tree.depth[j];
                context.tree_offsets_host[row] = ancestor_cursor;
                context.tree_rope_host[row] = plan.tree.rope_positions[j];
                context.tree_committed_end_host[row] = plan.position;
                for (uint32_t k = plan.tree.ancestor_offsets[j]; k < plan.tree.ancestor_offsets[j + 1u]; ++k)
                    context.tree_ancestors_host[ancestor_cursor++] = plan.tree.ancestor_positions[k];
            }
        }
        context.tree_offsets_host[prepared.total_rows] = ancestor_cursor;
        DFlash2SpecDecoder& leader = *prepared.leader;
        for (std::size_t r = 0; r < prepared.options.size(); ++r) {
            auto scope = shelf::gpu::ScopedDevice::create(leader.gdn_ranks[r].device);
            if (!scope.ok()) return scope.status();
            auto& tree = context.tree[r];
            const auto copy = [](void* dst, const void* src, std::size_t bytes) {
                return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
            };
            if (copy(tree.parent, context.tree_parent_host.data(), prepared.total_rows * sizeof(int32_t)) != hipSuccess ||
                copy(tree.depth, context.tree_depth_host.data(), prepared.total_rows * sizeof(uint32_t)) != hipSuccess ||
                copy(tree.ancestor_offsets, context.tree_offsets_host.data(), (prepared.total_rows + 1u) * sizeof(uint32_t)) != hipSuccess ||
                copy(tree.ancestor_positions, context.tree_ancestors_host.data(), ancestor_cursor * sizeof(uint32_t)) != hipSuccess ||
                copy(tree.rope_positions, context.tree_rope_host.data(), prepared.total_rows * sizeof(uint32_t)) != hipSuccess ||
                copy(tree.committed_end, context.tree_committed_end_host.data(), prepared.total_rows * sizeof(uint32_t)) != hipSuccess)
                return Status::hip_error("batch tree metadata upload", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
            prepared.options[r].gdn_compact.force_tree_chunk = 1u;
            prepared.options[r].tree_row_parent = tree.parent;
            prepared.options[r].tree_anc_offsets = tree.ancestor_offsets;
            prepared.options[r].tree_anc_positions = tree.ancestor_positions;
            prepared.options[r].tree_committed_end_rows = tree.committed_end;
            prepared.options[r].rope_positions = tree.rope_positions;
        }
    }
    mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                     prepared.explicit_sync_ms, prepared.sync_errors, prepared.metadata_ms);
    return prepared;
}

Result<DFlash2SpecBatchOutput> dflash2_spec_commit_batch(
    DFlash2SpecBatchContext& context,
    DFlash2SpecBatchPrepared& prepared,
    const int32_t* batch_sampled,
    const int32_t* batch_drafts) {
    if (!context.initialized) {
        return Status::invalid_state("batch context is not initialized", __FILE__, __LINE__);
    }
    if (prepared.plans.empty()) {
        return Status::invalid_argument("batch commit requires prepared plans", __FILE__, __LINE__);
    }
    static const bool profile = false;
    const bool profile_sync = profile && false;
    using Clock = std::chrono::steady_clock;

    const hipStream_t trace_stream = prepared.plans.front().decoder->stream;
    if (profile && prepared.phase_start == Clock::time_point{}) {
        prepared.phase_start = Clock::now();
    }

    double accept_ms = 0.0;
    double replay_ms = 0.0;
    double gather_append_ms = 0.0;
    double single_ms = 0.0;

    if (prepared.verify_rows > 0u) {
        if (batch_sampled == nullptr) {
            return Status::invalid_argument("batch commit requires sampled tokens", __FILE__, __LINE__);
        }
        if (prepared.bridge) {
            if (batch_drafts == nullptr) {
                return Status::invalid_argument("batch commit requires draft tokens", __FILE__, __LINE__);
            }
            for (DFlash2SpecBatchPreparedSlot& plan : prepared.plans) {
                if (!plan.batched) continue;
                for (uint32_t j = 0; j < plan.drafts; ++j) {
                    plan.draft_tokens[j] = batch_drafts[plan.row_begin + 1u + j];
                }
            }
        }
        mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                         prepared.explicit_sync_ms, prepared.sync_errors, prepared.decision_wait_ms);
    }

    DFlash2SpecBatchOutput out;
    out.slots.resize(prepared.plans.size());
    out.total_rows = prepared.verify_rows;
    out.rounds = 1u;
    if (prepared.batch_timing && prepared.verify_rows > 0u) {
        double draft_gpu_ms = 0.0;
        if (prepared.propose_leader != nullptr) {
            float elapsed = 0.0f;
            if (hipEventElapsedTime(&elapsed, prepared.propose_leader->draft_start_event,
                                    prepared.propose_leader->draft_stop_event) == hipSuccess) {
                draft_gpu_ms = static_cast<double>(elapsed);
            }
        }
        if (prepared.verify_events_recorded && prepared.leader != nullptr) {
            float elapsed = 0.0f;
            if (hipEventElapsedTime(&elapsed, prepared.leader->verify_start_event,
                                    prepared.leader->verify_stop_event) == hipSuccess) {
                out.verify_gpu_ms = static_cast<double>(elapsed);
            }
        }
        out.draft_gpu_ms = draft_gpu_ms;
        out.round_ms = std::chrono::duration<double, std::milli>(
                           Clock::now() - prepared.round_t0).count();
    }

    std::vector<uint32_t> slot_accepted(prepared.plans.size(), 0u);
    std::vector<uint8_t> slot_phase_boundary(prepared.plans.size(), 0u);
    std::vector<DFlash2TreeWalk> slot_walks(prepared.tree_mode ? prepared.plans.size() : 0u);
    bool has_mid_boundary = false;
    bool shared_tap_source = !prepared.tree_mode;
    dflash2::DFlash2Executor* shared_draft = nullptr;
    Executor* shared_target = nullptr;
    hipStream_t shared_tap_stream = nullptr;
    uint32_t batched_slot_count = 0u;

    for (std::size_t i = 0; i < prepared.plans.size(); ++i) {
        DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
        DFlash2SpecDecoder& decoder = *plan.decoder;
        DFlash2SpecIterationOutput& result_out = out.slots[i];

        if (plan.stopped) {
            result_out.pending_token = plan.anchor;
            result_out.finished = true;
            continue;
        }
        if (!plan.batched) continue;
        ++batched_slot_count;

        if (!prepared.tree_mode && false) {
            std::fprintf(stderr, "DFCAND pos=%u sample_index=%llu ids=", plan.position,
                         static_cast<unsigned long long>(plan.sample_index));
            for (uint32_t j = 0u; j < plan.drafts; ++j)
                std::fprintf(stderr, "%s%d", j == 0u ? "" : ",", plan.draft_tokens[j]);
            std::fprintf(stderr, "\n");
        }
        SpecVerifyResult verify;
        DFlash2TreeWalk local_walk;
        DFlash2TreeWalk& walk = prepared.tree_mode ? slot_walks[i] : local_walk;
        const int32_t* slot_sampled = batch_sampled + plan.row_begin;
        if (prepared.tree_mode) {
            if (!walk_dflash2_tree(plan.tree.tokens, plan.tree.parent,
                    std::span<const int32_t>(slot_sampled, plan.total_rows), walk))
                return Status::invalid_state("batch tree walk failed", __FILE__, __LINE__);
            Status tree_decision =
                spec_tree_decision(plan.tree.tokens, walk, plan.drafts, verify);
            if (!tree_decision.ok()) return tree_decision;
        } else {
            const uint32_t limit = std::min(plan.drafts, plan.slot.max_accept_drafts);
            if (limit == 0u) {
                verify.first_reject_index = 0u;
                verify.correction_valid = true;
                const int32_t token = slot_sampled[0];
                if (token < 0) return Status::invalid_state("invalid target token for the anchor", __FILE__, __LINE__);
                verify.correction_token = token;
                verify.emitted_tokens.push_back(verify.correction_token);
                verify.num_emitted_tokens = 1u;
                verify.num_committed_target_tokens = 1u;
            } else {
                const Status accept_st = spec_greedy_accept(
                    plan.draft_tokens.data(), limit, slot_sampled, true, verify);
                if (!accept_st.ok()) return accept_st;
            }
        }
        if (plan.thinking_allowance == verify.num_accepted_drafts &&
            plan.thinking_forced_token >= 0 &&
            verify.emitted_tokens.size() == static_cast<std::size_t>(verify.num_accepted_drafts) + 1u &&
            (plan.thinking_force_unconditional ||
             std::find(verify.emitted_tokens.begin(), verify.emitted_tokens.end(),
                       plan.thinking_close_token) == verify.emitted_tokens.end())) {
            verify.emitted_tokens.back() = plan.thinking_forced_token;
            if (verify.correction_valid) verify.correction_token = plan.thinking_forced_token;
            if (verify.bonus_token_valid) verify.bonus_token = plan.thinking_forced_token;
        }
        const bool phase_boundary = spec_truncate_after_token(verify, plan.slot.phase_boundary);
        if (plan.slot.stop_after_token != plan.slot.phase_boundary) {
            spec_truncate_after_token(verify, plan.slot.stop_after_token);
        }
        result_out.finished = spec_bound_result(verify, plan.remaining, decoder.config.eos_tokens);
        const uint32_t accepted = verify.num_accepted_drafts;
        if (prepared.bridge && decoder.target->external_input_append_history) {
            std::array<int32_t, kMaxBlockSize> committed{};
            committed[0] = plan.anchor;
            for (uint32_t j = 0u; j < accepted; ++j) committed[1u + j] = plan.draft_tokens[j];
            Status hist_st = decoder.target->external_input_append_history(
                decoder.sequence->slot, plan.position,
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(accepted) + 1u));
            if (!hist_st.ok()) return hist_st;
        }
        slot_accepted[i] = accepted;
        slot_phase_boundary[i] = phase_boundary ? 1u : 0u;
        result_out.num_drafts = plan.drafts;
        result_out.num_dflash_drafts = plan.drafts;
        result_out.num_accepted = accepted;
        result_out.emitted_count = std::min(
            static_cast<uint32_t>(verify.emitted_tokens.size()), plan.remaining);
        for (uint32_t j = 0; j < result_out.emitted_count; ++j) {
            const int32_t token = verify.emitted_tokens[j];
            if (token < 0 || static_cast<uint32_t>(token) >= decoder.target->model.geometry.vocab_size) {
                char reason[160];
                std::snprintf(reason, sizeof(reason), "invalid verify token %d at position %u, slot %u, row %u of %u",
                              token, plan.position + j, decoder.sequence->slot, plan.row_begin + j, prepared.total_rows);
                return Status::invalid_state(reason, __FILE__, __LINE__);
            }
            result_out.emitted[j] = token;
        }
        if (verify.correction_valid) {
            result_out.pending_token = verify.correction_token;
        } else if (verify.bonus_token_valid) {
            result_out.pending_token = verify.bonus_token;
        } else {
            result_out.pending_token = -1;
        }
        if (decoder.sequence->kv_pool()->page_tokens() == 0u) {
            return Status::invalid_state("batch step page_tokens is zero", __FILE__, __LINE__);
        }
        if (plan.slot.page_tokens != 0u && plan.slot.capture_boundary) {
            const uint32_t end = plan.position + accepted + 1u;
            const uint32_t boundary = end - end % plan.slot.page_tokens;
            if (plan.position < boundary && boundary < end) {
                has_mid_boundary = true;
            }
        }
        if (shared_tap_source) {
            if (shared_draft == nullptr) {
                shared_draft = decoder.draft;
                shared_target = decoder.target;
                shared_tap_stream = decoder.stream;
            } else if (decoder.draft != shared_draft || decoder.target != shared_target ||
                       decoder.stream != shared_tap_stream) {
                shared_tap_source = false;
            }
        }
    }

    mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                     prepared.explicit_sync_ms, prepared.sync_errors, accept_ms);

    const bool use_batched_chain_commit =
        !prepared.tree_mode && !prepared.pure_decode_mode && !has_mid_boundary &&
        batched_slot_count > 0u && prepared.leader != nullptr;

    if (use_batched_chain_commit) {
        DFlash2SpecDecoder& leader = *prepared.leader;
        const std::size_t rank_count = leader.gdn_ranks.size();
        for (std::size_t r = 0u; r < rank_count; ++r) {
            DFlash2GdnRankState& rank = leader.gdn_ranks[r];
            auto scope = shelf::gpu::ScopedDevice::create(rank.device);
            if (!scope.ok()) return scope.status();

            std::vector<GdnConvRestoreEntry> conv_entries;
            std::vector<std::pair<state::SequenceSlotId, uint32_t>> spec_entries;
            std::vector<kernel::GdnCommitEntry> all_commits;
            conv_entries.reserve(batched_slot_count);
            spec_entries.reserve(batched_slot_count);
            all_commits.reserve(batched_slot_count);

            for (std::size_t i = 0u; i < prepared.plans.size(); ++i) {
                const DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
                if (plan.stopped || !plan.batched) continue;
                const uint32_t accepted = slot_accepted[i];
                const state::SequenceSlotId seq_slot = plan.decoder->sequence->slot;
                if (accepted != plan.drafts) {
                    if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                        conv_entries.push_back(GdnConvRestoreEntry{
                            seq_slot,
                            plan.row_begin + accepted,
                        });
                    }
                    const auto& history = context.spec_state[r];
                    const uint32_t restore_row = plan.row_begin + accepted + 1u;
                    if (rank.executor != nullptr &&
                        (history.qsa.partial != nullptr || history.ple.store != nullptr)) {
                        if ((history.qsa.partial && restore_row >= history.qsa.rows) ||
                            (history.ple.store && restore_row >= history.ple.rows)) {
                            return Status::invalid_state("batch restore exceeds state history",
                                                         __FILE__, __LINE__);
                        }
                        spec_entries.emplace_back(seq_slot, restore_row);
                    }
                }
                all_commits.push_back(kernel::GdnCommitEntry{
                    seq_slot,
                    plan.row_begin,
                    accepted + 1u,
                });
            }

            if (!conv_entries.empty()) {
                Status st = restore_gdn_spec_conv_batch(
                    *rank.pool, context.history[r], conv_entries.data(),
                    static_cast<uint32_t>(conv_entries.size()), rank.stream);
                if (!st.ok()) return st;
            }
            if (!spec_entries.empty()) {
                ::shelf::kernel::MtpRestoreSpecStateBatchArgs base{};
                const bool has_qsa =
                    rank.spec_pools.qsa != nullptr &&
                    context.spec_state[r].qsa.partial != nullptr &&
                    context.spec_state[r].qsa.counts != nullptr &&
                    context.spec_state[r].qsa.partial_state_stride != 0u &&
                    context.spec_state[r].qsa.count_state_stride != 0u;
                if (has_qsa) {
                    const auto view = rank.spec_pools.qsa->device_view();
                    base.qsa_partial_base = reinterpret_cast<uint16_t*>(view.partial_base);
                    base.qsa_hist_partial = reinterpret_cast<const uint16_t*>(context.spec_state[r].qsa.partial);
                    base.qsa_pool_count_base = view.pool_count_base;
                    base.qsa_partial_count_base = view.partial_count_base;
                    base.qsa_hist_counts = context.spec_state[r].qsa.counts;
                    base.qsa_num_states = view.num_qsa_states;
                    base.qsa_partial_elems = view.compress_ratio * view.head_dim;
                    base.qsa_partial_slot_stride = view.partial_slot_stride;
                    base.qsa_partial_layer_stride = view.partial_layer_stride;
                    base.qsa_hist_partial_state_stride = context.spec_state[r].qsa.partial_state_stride;
                    base.qsa_count_slot_stride = view.count_slot_stride;
                    base.qsa_count_layer_stride = view.count_layer_stride;
                    base.qsa_hist_count_state_stride = context.spec_state[r].qsa.count_state_stride;
                }
                const bool has_ple =
                    rank.spec_pools.ple != nullptr &&
                    context.spec_state[r].ple.store != nullptr &&
                    context.spec_state[r].ple.state_stride != 0u;
                if (has_ple) {
                    const auto view = rank.spec_pools.ple->device_view();
                    base.ple_base = reinterpret_cast<uint16_t*>(view.base);
                    base.ple_hist_store = reinterpret_cast<const uint16_t*>(context.spec_state[r].ple.store);
                    base.ple_num_states = rank.spec_pools.ple->num_ple_states();
                    base.ple_history_elems =
                        static_cast<uint32_t>(view.history_stride * ::shelf::kernel::kPleConvHistory);
                    base.ple_slot_stride = view.slot_stride;
                    base.ple_layer_stride = view.layer_stride;
                    base.ple_hist_state_stride = context.spec_state[r].ple.state_stride;
                }
                if (base.qsa_num_states != 0u || base.ple_num_states != 0u) {
                    for (std::size_t off = 0u; off < spec_entries.size();
                         off += ::shelf::kernel::kMtpBatchOpMaxEntries) {
                        ::shelf::kernel::MtpRestoreSpecStateBatchArgs args = base;
                        const std::size_t chunk_len = std::min<std::size_t>(
                            ::shelf::kernel::kMtpBatchOpMaxEntries, spec_entries.size() - off);
                        args.count = static_cast<uint32_t>(chunk_len);
                        for (std::size_t j = 0u; j < chunk_len; ++j) {
                            args.slots[j] = spec_entries[off + j].first;
                            args.rows[j] = spec_entries[off + j].second;
                        }
                        Status st = ::shelf::kernel::launch_mtp_restore_spec_state_batch(
                            args, rank.stream);
                        if (!st.ok()) return st;
                    }
                }
            }
            if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                GdnCompactLogDeviceView compact = make_gdn_compact_view(
                    context.compact[r].delta, context.compact[r].k, context.compact[r].a,
                    context.compact[r].delta_layer_stride, context.compact[r].k_layer_stride,
                    context.compact[r].a_layer_stride);
                for (std::size_t off = 0u; off < all_commits.size();
                     off += kernel::GdnCommitBatch::capacity) {
                    kernel::GdnCommitBatch commits{};
                    commits.anchor_write = false;
                    const std::size_t chunk_len = std::min<std::size_t>(
                        kernel::GdnCommitBatch::capacity, all_commits.size() - off);
                    commits.count = static_cast<uint32_t>(chunk_len);
                    for (std::size_t j = 0u; j < chunk_len; ++j) {
                        commits.entries[j] = all_commits[off + j];
                    }
                    const uint32_t rank_kh =
                        rank.gdn_key_heads != 0u ? rank.gdn_key_heads : leader.gdn_key_heads;
                    Status st = commit_gdn_compact_log_batch(
                        *rank.pool, compact, commits, rank_kh, rank.stream, true);
                    if (!st.ok()) return st;
                }
            }
        }
    } else if (!prepared.pure_decode_mode) {
        for (std::size_t i = 0u; i < prepared.plans.size(); ++i) {
            const DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
            if (plan.stopped || !plan.batched) continue;
            DFlash2SpecDecoder& decoder = *plan.decoder;
            const uint32_t accepted = slot_accepted[i];
            const bool phase_boundary = slot_phase_boundary[i] != 0u;
            DFlash2TreeWalk dummy_walk;
            const DFlash2TreeWalk& walk = prepared.tree_mode ? slot_walks[i] : dummy_walk;
            for (std::size_t r = 0; r < decoder.gdn_ranks.size(); ++r) {
                DFlash2GdnRankState& state = decoder.gdn_ranks[r];
                auto scope = shelf::gpu::ScopedDevice::create(state.device);
                if (!scope.ok()) return scope.status();
                Status st = Status::make_ok();
                if (prepared.tree_mode || accepted != plan.drafts) {
                    if (prepared.tree_mode) {
                        st = spec_gdn_restore_conv(
                            *state.pool, decoder.sequence->slot, state.conv_snapshot,
                            state.conv_bytes, state.stream);
                        if (!st.ok()) return st;
                    }
                    st = restore_gdn_spec_conv(
                        *state.pool, decoder.sequence->slot, context.history[r],
                        plan.row_begin + (prepared.tree_mode ? walk.rows[accepted] : accepted), state.stream);
                    if (!st.ok()) return st;
                }
                const bool phase_ple = phase_boundary && context.spec_state[r].ple.store != nullptr;
                if (state.executor != nullptr && (context.spec_state[r].qsa.partial != nullptr || phase_ple)) {
                    if (prepared.tree_mode) {
                        if (accepted + 1u > context.spec_state[r].qsa.rows ||
                            context.replay_rows[r] == nullptr) {
                            return Status::invalid_state(
                                "batch tree replay exceeds the QSA history", __FILE__, __LINE__);
                        }
                        st = ::shelf::state::restore_spec_state(
                            state.spec_pools, decoder.sequence->slot, context.spec_state[r],
                            plan.row_begin, state.stream);
                        if (!st.ok()) return st;
                        std::vector<int32_t> replay_rows;
                        std::vector<uint32_t> replay_positions;
                        replay_rows.reserve(accepted + 1u);
                        replay_positions.reserve(accepted + 1u);
                        for (uint32_t j = 0u; j <= accepted; ++j) {
                            const uint32_t source = plan.row_begin + walk.rows[j];
                            const uint32_t position_row = walk.rows[j];
                            if (position_row >= plan.tree.rope_positions.size()) {
                                return Status::invalid_state(
                                    "batch tree replay position missing", __FILE__, __LINE__);
                            }
                            replay_rows.push_back(static_cast<int32_t>(source));
                            replay_positions.push_back(plan.tree.rope_positions[position_row]);
                        }
                        const hipError_t rows_err = hipMemcpyAsync(
                            context.replay_rows[r], replay_rows.data(),
                            replay_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice,
                            state.stream);
                        const hipError_t pos_err = hipMemcpyAsync(
                            context.replay_positions[r], replay_positions.data(),
                            replay_positions.size() * sizeof(uint32_t), hipMemcpyHostToDevice,
                            state.stream);
                        if (rows_err != hipSuccess || pos_err != hipSuccess) {
                            return Status::hip_error("batch tree replay rows upload",
                                                     hipGetErrorString(hipGetLastError()),
                                                     __FILE__, __LINE__);
                        }
                        QsaSpecReplayRequest request{
                            &context.spec_state[r].qsa, context.replay_rows[r],
                            context.replay_positions[r], accepted + 1u,
                            decoder.sequence->slot};
                        st = replay_qsa_spec_state(*state.executor, request, state.stream);
                        if (!st.ok()) return st;
                    } else if (accepted != plan.drafts &&
                               (phase_ple || plan.row_begin + accepted + 1u <= context.spec_state[r].qsa.rows)) {
                        st = ::shelf::state::restore_spec_state(
                            state.spec_pools, decoder.sequence->slot, context.spec_state[r],
                            plan.row_begin + accepted + 1u, state.stream);
                        if (!st.ok()) return st;
                    }
                }
                GdnCompactLogDeviceView compact = make_gdn_compact_view(
                    context.compact[r].delta, context.compact[r].k, context.compact[r].a,
                    context.compact[r].delta_layer_stride, context.compact[r].k_layer_stride,
                    context.compact[r].a_layer_stride);
                const auto advance_log = [&](uint32_t rows) {
                    if (compact.delta == nullptr || compact.k == nullptr || compact.a == nullptr) {
                        return;
                    }
                    const auto& layout = state.pool->layout();
                    const std::size_t heads = static_cast<std::size_t>(rows) * layout.num_v_heads;
                    compact.delta += heads * layout.head_v;
                    compact.k += heads * layout.head_k;
                    compact.a += heads;
                };
                const int32_t* replay = nullptr;
                if (prepared.tree_mode) {
                    for (uint32_t j = 0u; j <= accepted; ++j)
                        context.tree_replay_host[j] = static_cast<int32_t>(plan.row_begin + walk.rows[j]);
                    replay = context.tree[r].replay_rows;
                    const hipError_t err = hipMemcpy(context.tree[r].replay_rows,
                        context.tree_replay_host.data(), (accepted + 1u) * sizeof(int32_t), hipMemcpyHostToDevice);
                    if (err != hipSuccess)
                        return Status::hip_error("batch tree replay rows upload", hipGetErrorString(err), __FILE__, __LINE__);
                } else {
                    advance_log(plan.row_begin);
                }
                uint32_t rows = accepted + 1u;
                if (plan.slot.page_tokens != 0u && plan.slot.capture_boundary) {
                    const uint32_t end = plan.position + rows;
                    const uint32_t boundary = end - end % plan.slot.page_tokens;
                    if (plan.position < boundary && boundary < end) {
                        const uint32_t prefix = boundary - plan.position;
                        const uint32_t rank_kh =
                            state.gdn_key_heads != 0u ? state.gdn_key_heads : decoder.gdn_key_heads;
                        st = commit_gdn_compact_log(
                            *state.pool, decoder.sequence->slot, compact, state.commit_request,
                            prefix, rank_kh, state.stream, replay,
                            prepared.tree_mode ? prepared.total_rows : 0u, true);
                        if (!st.ok()) return st;
                        const auto history_row = [&](uint32_t index) {
                            return plan.row_begin + (prepared.tree_mode ? walk.rows[index] : index);
                        };
                        st = restore_gdn_spec_conv(*state.pool, decoder.sequence->slot,
                            context.history[r], history_row(prefix - 1u), state.stream);
                        if (!st.ok()) return st;
                        if (r + 1u == decoder.gdn_ranks.size()) {
                            const uint32_t verify_end = decoder.sequence->position;
                            decoder.sequence->position = boundary;
                            plan.slot.capture_boundary();
                            decoder.sequence->position = verify_end;
                        }
                        st = restore_gdn_spec_conv(*state.pool, decoder.sequence->slot,
                            context.history[r], history_row(accepted), state.stream);
                        if (!st.ok()) return st;
                        if (replay != nullptr) {
                            replay += prefix;
                        } else {
                            advance_log(prefix);
                        }
                        rows -= prefix;
                    }
                }
                const uint32_t rank_kh =
                    state.gdn_key_heads != 0u ? state.gdn_key_heads : decoder.gdn_key_heads;
                st = commit_gdn_compact_log(
                    *state.pool, decoder.sequence->slot, compact, state.commit_request,
                    rows, rank_kh, state.stream, replay,
                    prepared.tree_mode ? prepared.total_rows : 0u, true);
                if (!st.ok()) return st;
            }
        }
    }

    mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                     prepared.explicit_sync_ms, prepared.sync_errors, replay_ms);

    if (!prepared.tree_mode && shared_tap_source && shared_draft != nullptr &&
        shared_target != nullptr && batched_slot_count > 1u) {
        std::vector<dflash2::DFlash2MultiTapAppendSlot> tap_slots;
        tap_slots.reserve(batched_slot_count);
        for (std::size_t i = 0u; i < prepared.plans.size(); ++i) {
            const DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
            if (plan.stopped || !plan.batched) continue;
            DFlash2SpecDecoder& decoder = *plan.decoder;
            const uint32_t accepted = slot_accepted[i];
            if (accepted != plan.drafts) {
                decoder.sequence->position = plan.position + accepted + 1u;
            }
            if (prepared.pure_decode_mode && plan.slot.skip_context_append) {
                continue;
            }
            if (decoder.context->next_position != plan.position) {
                Status rst = dflash2::dflash2_context_reset(*decoder.context, plan.position);
                if (!rst.ok()) return rst;
            }
            tap_slots.push_back(dflash2::DFlash2MultiTapAppendSlot{
                decoder.context,
                plan.row_begin,
                accepted + 1u,
                plan.position,
            });
        }
        Status st = Status::make_ok();
        if (!tap_slots.empty()) {
            const auto base_taps = batch_target_taps(*prepared.leader, 0u);
            st = dflash2::dflash2_append_target_taps_multi(
                *shared_draft, base_taps.data(), shared_target->config.target_hidden_tap_count,
                tap_slots.data(), static_cast<uint32_t>(tap_slots.size()), shared_tap_stream);
            if (!st.ok()) return st;
        }
        for (std::size_t i = 0u; i < prepared.plans.size(); ++i) {
            const DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
            if (plan.stopped || !plan.batched) continue;
            DFlash2SpecDecoder& decoder = *plan.decoder;
            const uint32_t page_tokens = decoder.sequence->kv_pool()->page_tokens();
            st = spec_trim_kv_to_position(*decoder.sequence, page_tokens, decoder.stream);
            if (!st.ok()) return st;
        }
    } else {
        for (std::size_t i = 0u; i < prepared.plans.size(); ++i) {
            const DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
            if (plan.stopped || !plan.batched) continue;
            DFlash2SpecDecoder& decoder = *plan.decoder;
            const uint32_t accepted = slot_accepted[i];
            const uint32_t page_tokens = decoder.sequence->kv_pool()->page_tokens();
            if (prepared.tree_mode) {
                const DFlash2TreeWalk& walk = slot_walks[i];
                Status st = gather_tree_path(decoder, plan.position,
                    std::span<const uint32_t>(walk.rows.data(), accepted + 1u), plan.row_begin);
                if (!st.ok()) return st;
                decoder.sequence->position = plan.position + accepted + 1u;
                const auto taps = batch_target_taps(decoder, plan.row_begin);
                st = dflash2::dflash2_append_target_taps(*decoder.draft, *decoder.context, taps.data(),
                    decoder.target->config.target_hidden_tap_count, accepted + 1u, plan.position, decoder.stream);
                if (!st.ok()) return st;
                st = spec_trim_kv_to_position(*decoder.sequence, page_tokens, decoder.stream);
                if (!st.ok()) return st;
            } else if (accepted == plan.drafts) {
                Status st = Status::make_ok();
                if (!(prepared.pure_decode_mode && plan.slot.skip_context_append)) {
                    if (decoder.context->next_position != plan.position) {
                        st = dflash2::dflash2_context_reset(*decoder.context, plan.position);
                        if (!st.ok()) return st;
                    }
                    const auto taps = batch_target_taps(decoder, plan.row_begin);
                    st = dflash2::dflash2_append_target_taps(
                        *decoder.draft, *decoder.context, taps.data(),
                        decoder.target->config.target_hidden_tap_count, plan.total_rows, plan.position,
                        decoder.stream);
                    if (!st.ok()) return st;
                }
                st = spec_trim_kv_to_position(*decoder.sequence, page_tokens, decoder.stream);
                if (!st.ok()) return st;
            } else {
                decoder.sequence->position = plan.position + accepted + 1u;
                Status st = Status::make_ok();
                if (!(prepared.pure_decode_mode && plan.slot.skip_context_append)) {
                    if (decoder.context->next_position != plan.position) {
                        st = dflash2::dflash2_context_reset(*decoder.context, plan.position);
                        if (!st.ok()) return st;
                    }
                    const auto taps = batch_target_taps(decoder, plan.row_begin);
                    st = dflash2::dflash2_append_target_taps(
                        *decoder.draft, *decoder.context, taps.data(),
                        decoder.target->config.target_hidden_tap_count, accepted + 1u, plan.position,
                        decoder.stream);
                    if (!st.ok()) return st;
                }
                st = spec_trim_kv_to_position(*decoder.sequence, page_tokens, decoder.stream);
                if (!st.ok()) return st;
            }
        }
    }

    mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                     prepared.explicit_sync_ms, prepared.sync_errors, gather_append_ms);

    for (std::size_t i = 0u; i < prepared.plans.size(); ++i) {
        const DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
        if (plan.stopped || !plan.batched) continue;
        DFlash2SpecDecoder& decoder = *plan.decoder;
        DFlash2SpecIterationOutput& result_out = out.slots[i];
        const uint32_t accepted = slot_accepted[i];
        decoder.sample_index = plan.sample_index + plan.total_rows;

        if (decoder.timing != nullptr) {
            DFlash2SpecTiming* tm = decoder.timing;
            ++tm->rounds;
            tm->accepted_drafts += accepted;
            tm->generated_tokens += result_out.emitted_count;
            tm->verify_rows_total += plan.total_rows;
            if (accepted >= plan.drafts) ++tm->full_accepts;
            else ++tm->partial_accepts;
            tm->gdn_history_bytes = 0u;
            for (const DFlash2GdnRankState& state : decoder.gdn_ranks) {
                if (!state.history.initialized) continue;
                tm->gdn_history_bytes +=
                    static_cast<uint64_t>(state.history.rows) *
                    static_cast<uint64_t>(state.history.conv_state_bytes +
                                          state.history.recurrent_state_bytes);
            }
        }

        for (uint32_t j = 0; j < result_out.emitted_count; ++j) {
            if (shelf::scheduling::is_stop_token(decoder.config.eos_tokens, result_out.emitted[j])) {
                result_out.emitted_count = j + 1u;
                result_out.finished = true;
                break;
            }
        }
        if (shelf::scheduling::is_stop_token(decoder.config.eos_tokens, result_out.pending_token)) {
            result_out.finished = true;
        }
        commit_history_tokens(decoder, result_out.emitted.data(), result_out.emitted_count);
        if (profile) std::fprintf(stderr,
            "DFPHASE_SLOT slot=%u rows=%u drafts=%u accepted=%u emitted=%u\n",
            decoder.sequence->slot, plan.total_rows, plan.drafts, accepted, result_out.emitted_count);
    }

    for (std::size_t i = 0; i < prepared.plans.size(); ++i) {
        const DFlash2SpecBatchPreparedSlot& plan = prepared.plans[i];
        if (plan.batched || plan.stopped) continue;
        auto& decoder = *plan.decoder;
        auto& result_out = out.slots[i];
        const int32_t forced = plan.thinking_allowance == 0u ? plan.thinking_forced_token : -1;
        const int32_t natural_close =
            plan.thinking_force_unconditional ? -1 : plan.thinking_close_token;
        const auto st = run_single_target(
            decoder, plan.anchor, result_out, forced, plan.slot.token_bitmask, natural_close);
        if (!st.ok()) return st;
        mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                         prepared.explicit_sync_ms, prepared.sync_errors, single_ms);
        result_out.finished = shelf::scheduling::is_stop_token(decoder.config.eos_tokens, result_out.pending_token);
    }

    if (profile) {
        mark_batch_phase(profile, profile_sync, trace_stream, prepared.phase_start,
                         prepared.explicit_sync_ms, prepared.sync_errors, accept_ms);
        std::fprintf(stderr, "DFPHASE time_ns=%lld sessions=%zu rows=%u tree=%u setup=%.6f draft_submit=%.6f selection_wait=%.6f metadata=%.6f verify_submit=%.6f decision_wait=%.6f accept=%.6f replay_submit=%.6f gather_append_submit=%.6f single=%.6f sync=%u sync_wait=%.6f sync_errors=%u\n",
                     static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count()),
                     prepared.plans.size(), prepared.verify_rows, prepared.tree_mode ? 1u : 0u,
                     prepared.setup_ms, prepared.draft_ms, prepared.selection_ms, prepared.metadata_ms,
                     prepared.verify_submit_ms, prepared.decision_wait_ms,
                     accept_ms, replay_ms, gather_append_ms, single_ms,
                     profile_sync ? 1u : 0u, prepared.explicit_sync_ms, prepared.sync_errors);
    }
    return out;
}

Result<DFlash2SpecBatchOutput> dflash2_spec_step_batch(
    DFlash2SpecBatchContext& context,
    std::span<const DFlash2SpecBatchSlot> slots,
    uint32_t other_decoding_requests) {
    auto prepared_res = dflash2_spec_prepare_batch(
        context, slots, other_decoding_requests, 0u);
    if (!prepared_res.ok()) return prepared_res.status();
    DFlash2SpecBatchPrepared prepared = prepared_res.release();

    static const bool profile = false;
    const bool profile_sync = profile && false;

    std::vector<int32_t> sampled;
    std::vector<int32_t> decision_host;
    if (prepared.verify_rows > 0u) {
        DFlash2SpecDecoder& leader = *prepared.leader;
        ScheduledBatch batch;
        batch.token_ids = prepared.bridge
            ? context.verify_token_ids_device
            : prepared.token_ids.data();
        batch.token_ids_location = prepared.bridge
            ? TokenIdsLocation::Device
            : TokenIdsLocation::Host;
        batch.requests = prepared.requests;
        batch.num_tokens = prepared.total_rows;
        batch.num_requests = static_cast<uint32_t>(prepared.requests.size());
        batch.num_decode_requests = prepared.pure_decode_mode ? batch.num_requests : 0u;
        batch.num_verify_requests = prepared.pure_decode_mode ? 0u : batch.num_requests;
        batch.num_prefill_requests = 0u;
        batch.speculative_verify = !prepared.pure_decode_mode;
        batch.sampled_ids_only = std::all_of(
            prepared.plans.begin(), prepared.plans.end(), [](const auto& plan) {
                return !plan.batched || plan.decoder->config.sampled_ids_only;
            });

        if (prepared.batch_timing) {
            const hipError_t start_err =
                hipEventRecord(leader.verify_start_event, leader.stream);
            if (start_err != hipSuccess) {
                return Status::hip_error("batch verify start event",
                                         hipGetErrorString(start_err), __FILE__, __LINE__);
            }
            prepared.verify_events_recorded = true;
        }
        auto executed = leader.tp_hook != nullptr
            ? (prepared.pure_decode_mode
                   ? leader.tp_hook->on_execute(batch)
                   : leader.tp_hook->on_execute(batch, prepared.options.data()))
            : (prepared.options.empty()
                   ? execute_batch(*leader.target, batch, leader.stream)
                   : execute_batch(*leader.target, batch, leader.stream, prepared.options[0]));
        if (!executed.ok()) return executed.status();
        if (prepared.batch_timing) {
            const hipError_t stop_err =
                hipEventRecord(leader.verify_stop_event, leader.stream);
            if (stop_err != hipSuccess) {
                return Status::hip_error("batch verify stop event",
                                         hipGetErrorString(stop_err), __FILE__, __LINE__);
            }
        }
        mark_batch_phase(profile, profile_sync, leader.stream, prepared.phase_start,
                         prepared.explicit_sync_ms, prepared.sync_errors, prepared.verify_submit_ms);
        BatchExecutionOutput output = executed.release();
        if (output.num_outputs < prepared.total_rows) {
            return Status::invalid_state("batch verify output rows mismatch", __FILE__,
                                         __LINE__);
        }
        if (prepared.bridge) {
            const std::size_t copy_rows = static_cast<std::size_t>(prepared.total_rows);
            int32_t* decision_dst = nullptr;
            if (context.decision_host_pinned != nullptr &&
                prepared.total_rows <= context.max_rows) {
                decision_dst = context.decision_host_pinned;
            } else {
                decision_host.assign(2u * copy_rows, 0);
                decision_dst = decision_host.data();
            }
            hipError_t relay = hipMemcpyAsync(
                context.decision_staging_device, context.verify_token_ids_device,
                copy_rows * sizeof(int32_t),
                hipMemcpyDeviceToDevice, leader.stream);
            if (relay != hipSuccess) {
                return Status::hip_error("batch decision draft relay",
                                         hipGetErrorString(relay), __FILE__, __LINE__);
            }
            relay = hipMemcpyAsync(
                context.decision_staging_device + copy_rows,
                output.sampled_tokens.data<int32_t>(),
                copy_rows * sizeof(int32_t),
                hipMemcpyDeviceToDevice, leader.stream);
            if (relay != hipSuccess) {
                return Status::hip_error("batch decision sample relay",
                                         hipGetErrorString(relay), __FILE__, __LINE__);
            }
            const hipError_t err = hipMemcpyAsync(
                decision_dst, context.decision_staging_device,
                2u * copy_rows * sizeof(int32_t), hipMemcpyDeviceToHost, leader.stream);
            if (err != hipSuccess) {
                return Status::hip_error("batch decision copy", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            if (hipStreamSynchronize(leader.stream) != hipSuccess) {
                return Status::hip_error("batch decision sync",
                                         hipGetErrorString(hipGetLastError()), __FILE__,
                                         __LINE__);
            }
            if (decision_dst == context.decision_host_pinned) {
                decision_host.assign(decision_dst, decision_dst + 2u * copy_rows);
            }
        } else {
            sampled.resize(prepared.total_rows);
            const hipError_t err = hipMemcpy(
                sampled.data(), output.sampled_tokens.data<int32_t>(),
                static_cast<std::size_t>(prepared.total_rows) * sizeof(int32_t),
                hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("batch verify sample copy", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
    }

    const int32_t* sampled_ptr = prepared.verify_rows == 0u
        ? nullptr
        : (prepared.bridge ? (decision_host.data() + prepared.total_rows) : sampled.data());
    const int32_t* drafts_ptr = (prepared.verify_rows > 0u && prepared.bridge)
        ? decision_host.data()
        : nullptr;
    return dflash2_spec_commit_batch(context, prepared, sampled_ptr, drafts_ptr);
}

}  // namespace shelf::runtime
