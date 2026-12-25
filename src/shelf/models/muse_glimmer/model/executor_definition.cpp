#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/dstreamer.h>
#include <shelf/models/muse_glimmer/franken_ple.h>
#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>
#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>
#include <shelf/models/muse_glimmer/kernels/nope_crystal_spike.h>
#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/model/mcu_decode.h>
#include <shelf/models/muse_glimmer/model/verify_mk_dispatch.h>

#include <span>

namespace shelf::muse_glimmer {
namespace {

bool muse_glimmer_mcu_resident_eligible(
    const ::shelf::execution::HostExecutionContext& ctx) {
    if (!muse_glimmer_mcu_env_enabled()) return false;
    if (muse_nope_crystal_needs_direct_forward()) return false;
    const bool kv_is_rotg4 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::ROTG4);
    const bool kv_is_bf16 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::BF16);
    if (!kv_is_rotg4 && !kv_is_bf16) return false;
    const bool tp_ok =
        ctx.tp_size <= 1u ||
        (ctx.tp_size == 2u && ctx.tp_fg_my_inbox != nullptr && ctx.tp_fg_peer_inbox != nullptr);
    if (kv_is_rotg4 &&
        ((ctx.model_state.kv_rotg4.format.k_bits != 4u &&
          ctx.model_state.kv_rotg4.format.k_bits != 5u) ||
         ctx.model_state.kv_rotg4.format.v_bits != 4u)) {
        return false;
    }
    return tp_ok &&
           (ctx.role == ::shelf::runtime::ExecutionRole::Decode ||
            ctx.role == ::shelf::runtime::ExecutionRole::Verify) &&
           muse_glimmer_mcu_context_eligible(
               ctx.actual_rows,
               ctx.num_requests,
               ctx.spec.max_visible_tokens,
               kv_is_rotg4,
               ctx.tp_size) &&
           ctx.num_prefill_requests == 0u &&
           ctx.mm_embed_count == 0u &&
           !ctx.value_trace;
}

bool muse_glimmer_disable_graph_capture(
    const ::shelf::execution::HostExecutionContext&) {
    return global_muse_franken_ple().shallow_ple_active() ||
           global_muse_qsa_sidecar().fast_active() ||
           muse_nope_crystal_any_active();
}

Status muse_glimmer_release_resident_opaque(void* opaque) noexcept {
    if (opaque == nullptr) return Status::make_ok();
    return pause_muse_glimmer_mcu_resident(*static_cast<const DirectModelState*>(opaque));
}

}

const runtime::DFlash2AdaptiveCostProfile* muse_glimmer_dflash2_adaptive_profile() noexcept {
    static constexpr runtime::DFlash2AdaptiveCostProfile kProfile{
        15u,
        7u,
        3u,
        2u,
        {
            {1.0, 31.5, 39.2, 0.28},
            {2.0, 34.0, 42.0, 0.70},
            {4.0, 39.0, 47.0, 1.40},
            {8.0, 49.0, 56.0, 2.80},
            {16.0, 68.0, 74.0, 5.60},
        },
    };
    return &kProfile;
}

Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config,
    const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape) {
    if (executor_config.emit_normed_token_hidden ||
        executor_config.external_hidden_input) {
        return Status::unsupported(
            "muse_glimmer: requested executor mode is not supported", __FILE__, __LINE__);
    }

    const bool tp_active =
        executor_config.tp != nullptr && executor_config.tp->tp_size > 1u;
    const std::span<const std::uint32_t> hidden_taps(
        executor_config.target_hidden_taps.data(), executor_config.target_hidden_tap_count);
    auto direct = build_direct_forward(
        config, weights, hidden_taps, executor_config.max_batch_rows,
        executor_config.max_scheduled_output_rows != 0u
            ? executor_config.max_scheduled_output_rows
            : executor_config.max_scheduled_requests,
        executor_config.tp,
        executor_config.tp_combine_f32);
    if (!direct.ok()) return direct.status();

    shelf::runtime::ModelDefinition definition;
    auto& input = definition.input;
    input.model.geometry.hidden_size = config.hidden_size;
    input.model.geometry.vocab_size = config.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.lowered.weights = std::move(direct.value().weights);
    input.lowered.parameters = std::move(direct.value().parameters);

    auto& resolved = definition.config;
    resolved = executor_config;
    resolved.exl3_linear_shape = exl3_linear_shape;
    resolved.rope_profiles = std::move(direct.value().rope_profiles);
    resolved.rope.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.rope.legacy_theta = static_cast<float>(config.rope_theta);
    const std::uint32_t local_kv_heads = tp_active
        ? executor_config.tp->local_key_value_heads
        : static_cast<std::uint32_t>(config.num_key_value_heads);
    resolved.kv.head_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.kv.kv_heads = local_kv_heads;
    std::uint32_t num_global_layers = 0u;
    std::uint32_t num_swa_layers = 0u;
    for (std::size_t i = 0u; i < config.num_hidden_layers; ++i) {
        if (config.is_sliding(i)) ++num_swa_layers;
        else ++num_global_layers;
    }
    if (num_swa_layers > 0u && num_global_layers > 0u) {
        resolved.kv.num_attention_layers = num_global_layers;
        input.uses_swa_ring_state = true;
        input.swa_layers = num_swa_layers;
        input.swa_window = static_cast<std::uint32_t>(config.sliding_window);
        input.swa_kv_heads = local_kv_heads;
        input.swa_head_dim = static_cast<std::uint32_t>(config.head_dim);
    } else {
        resolved.kv.num_attention_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    }
    const bool tp_mcu_ok =
        !tp_active || (executor_config.tp != nullptr && executor_config.tp->tp_size == 2u);
    const bool mcu_shape_ok =
        tp_mcu_ok &&
        config.hidden_size == kMuseMcuHidden &&
        config.intermediate_size == kMuseMcuInter &&
        config.num_attention_heads == kMuseMcuQHeads &&
        config.num_key_value_heads == kMuseMcuKvHeads &&
        config.head_dim == kMuseMcuHeadDim;
    resolved.direct_forward = std::move(direct.value().hooks);
    resolved.custom_decode.dispatch_tag = 6u;
    resolved.custom_decode.whole_program_dispatch = &try_muse_glimmer_verify_mk_dispatch;
    resolved.custom_decode.whole_program_eligible = &muse_glimmer_verify_mk_eligible;
    resolved.custom_decode.program_fingerprint = &muse_glimmer_verify_mk_program_fingerprint;
    resolved.custom_decode.graph_compatible = &muse_glimmer_verify_mk_graph_compatible;
    resolved.custom_decode.verify_batch_row_budget = &muse_glimmer_verify_batch_row_budget;
    resolved.custom_decode.require_zero_target_taps = false;
    resolved.custom_decode.disable_graph_capture = &muse_glimmer_disable_graph_capture;
    if (mcu_shape_ok) {
        resolved.custom_decode.resident_eligible = &muse_glimmer_mcu_resident_eligible;
        if (tp_active) {
            resolved.custom_decode.tp_whole_program_dispatch =
                &muse_glimmer_tp_whole_program_dispatch;
        }
        resolved.custom_decode.release_resident = &muse_glimmer_release_resident_opaque;
    }
    resolved.custom_decode.dflash2_adaptive_profile = muse_glimmer_dflash2_adaptive_profile();
    resolved.gdn_key_heads = 0u;
    resolved.default_verify_graph_cache = true;
    resolved.stop_tokens = config.stop_tokens;
    auto state_ref = std::static_pointer_cast<DirectModelState>(resolved.direct_forward.state);
    definition.post_create = [state_ref = std::move(state_ref)](::shelf::runtime::Executor& ex) -> Status {
        if (state_ref) {
            ex.custom_decode_cache = state_ref.get();
            if (!ex.is_tp_active()) {
                auto st_copy = state_ref;
                ex.in_model_draft_active = []() -> bool {
                    return global_muse_dstreamer().fast_active();
                };
                ex.in_model_draft_count = []() -> std::uint32_t {
                    return global_muse_dstreamer().config().draft_tokens;
                };
                ex.in_model_draft_proposer =
                    [st_copy](
                        ::shelf::runtime::Executor& exec,
                        std::uint32_t slot,
                        std::uint32_t kv_pos,
                        std::int32_t anchor_token,
                        std::uint32_t num_drafts,
                        hipStream_t stream,
                        std::vector<std::int32_t>& out_drafts,
                        double& draft_ms_out) -> Status {
                    if (!st_copy || exec.kv_pool == nullptr || exec.sequence_pool == nullptr) {
                        out_drafts.clear();
                        draft_ms_out = 0.0;
                        return Status::make_ok();
                    }
                    const auto kv_dtype = exec.kv_pool->dtype();
                    const bool is_rotg4 = (kv_dtype == kernel::KVCacheDType::ROTG4);
                    const bool is_bf16 = (kv_dtype == kernel::KVCacheDType::BF16);
                    if (!is_rotg4 && !is_bf16) {
                        out_drafts.clear();
                        draft_ms_out = 0.0;
                        return Status::make_ok();
                    }
                    state::PagedKVPoolRotG4View kv_r4{};
                    state::PagedKVPoolBF16View kv_bf16{};
                    state::PagedKVPoolRotG4View swa_r4{};
                    state::PagedKVPoolBF16View swa_bf16{};
                    std::uint32_t swa_ring_pages = 0u;
                    std::uint32_t kv_k_bits = 4u;
                    if (is_rotg4) {
                        kv_r4 = state::make_paged_kv_rotg4_view(*exec.kv_pool);
                        kv_k_bits = kv_r4.format.k_bits;
                    } else {
                        kv_bf16 = state::make_paged_kv_bf16_view(*exec.kv_pool);
                    }
                    const state::PagedKVPoolRotG4View* swa_r4_ptr = nullptr;
                    const state::PagedKVPoolBF16View* swa_bf16_ptr = nullptr;
                    if (exec.swa_ring_kv_pool != nullptr) {
                        const auto sv = exec.swa_ring_kv_pool->device_view();
                        swa_ring_pages = sv.ring_pages;
                        if (is_rotg4) {
                            swa_r4 = sv.kv_rotg4;
                            swa_r4_ptr = &swa_r4;
                        } else {
                            swa_bf16 = sv.kv_bf16;
                            swa_bf16_ptr = &swa_bf16;
                        }
                    }
                    return run_muse_glimmer_mcu_dstreamer_draft(
                        *st_copy,
                        slot,
                        kv_pos,
                        anchor_token,
                        num_drafts,
                        exec.sequence_pool->device_view(),
                        is_rotg4 ? &kv_r4 : nullptr,
                        is_bf16 ? &kv_bf16 : nullptr,
                        swa_r4_ptr,
                        swa_bf16_ptr,
                        swa_ring_pages,
                        is_rotg4,
                        kv_k_bits,
                        stream,
                        out_drafts,
                        draft_ms_out);
                };
                ex.in_model_draft_record_stats = [](
                    std::uint32_t proposed,
                    std::uint32_t accepted,
                    double draft_ms,
                    double verify_ms) {
                    global_muse_dstreamer().record_round_stats(
                        proposed, accepted, draft_ms, verify_ms);
                };
            }
        }
        if (state_ref && ex.sequence_pool != nullptr && ex.kv_pool != nullptr) {
            int dev_id = 0;
            if (hipGetDevice(&dev_id) == hipSuccess && dev_id >= 0) {
                const auto bt = ex.sequence_pool->device_view();
                const std::uint32_t max_seq = std::max<std::uint32_t>(1u, bt.max_sequences);
                const std::uint32_t page_toks = std::max<std::uint32_t>(1u, ex.kv_pool->page_tokens());
                const std::uint32_t max_seq_len =
                    std::max<std::uint32_t>(4096u, (bt.block_table_stride + kKvBankPreallocMaxPages) * page_toks);
                const std::uint32_t max_rows = std::max<std::uint32_t>(state_ref->max_batch_rows, 8192u);
                if (global_muse_qsa_sidecar().fast_active()) {
                    const Status qst = global_muse_qsa_sidecar().ensure_device_ready(
                        dev_id, max_seq, max_seq_len, max_rows);
                    if (!qst.ok()) return qst;
                }
                if (global_muse_franken_ple().shallow_ple_loaded()) {
                    const Status pst = global_muse_franken_ple().ensure_shallow_device(
                        dev_id, max_rows);
                    if (!pst.ok()) return pst;
                }
                const Status kbst = global_muse_kv_bank().preallocate_device(
                    dev_id, max_seq, bt.block_table_stride, max_rows, kKvBankPreallocMaxPages);
                if (!kbst.ok()) return kbst;
                if (state_ref->num_global_layers > 0u && state_ref->head_dim == 128u) {
                    const std::uint32_t crystal_seq_cap =
                        std::max<std::uint32_t>(12288u, bt.block_table_stride * page_toks);
                    const Status ncst = state_ref->nope_crystal_state.preallocate(
                        state_ref->num_global_layers,
                        state_ref->num_attention_heads,
                        state_ref->num_key_value_heads,
                        state_ref->head_dim,
                        256u, 64u, crystal_seq_cap, max_rows);
                    if (!ncst.ok()) return ncst;
                }
            }
        }
        if (!state_ref || !muse_glimmer_sparse_env_enabled() ||
            state_ref->num_global_layers == 0u || state_ref->head_dim != 128u ||
            ex.backing_arena == nullptr || ex.kv_pool == nullptr || ex.sequence_pool == nullptr) {
            return Status::make_ok();
        }
        const auto dtype = ex.kv_pool->dtype();
        if (dtype != kernel::KVCacheDType::ROTG4 && dtype != kernel::KVCacheDType::BF16) {
            return Status::make_ok();
        }
        const std::uint32_t num_pages = ex.kv_pool->num_pages();
        const std::uint32_t bt_stride = ex.sequence_pool->device_view().block_table_stride;
        if (num_pages == 0u || bt_stride == 0u) return Status::make_ok();
        const std::size_t need = MuseGlimmerSparseState::required_bytes(
            state_ref->num_global_layers, num_pages, bt_stride,
            state_ref->num_attention_heads, state_ref->num_key_value_heads,
            state_ref->head_dim, state_ref->max_batch_rows);
        const std::size_t arena_free =
            ex.backing_arena->capacity() > ex.backing_arena->used()
                ? (ex.backing_arena->capacity() - ex.backing_arena->used())
                : 0u;
        if (arena_free < need + 256u) {
            return Status::make_ok();
        }
        return state_ref->sparse_state.init_from_arena(
            *ex.backing_arena, state_ref->num_global_layers, num_pages, bt_stride,
            state_ref->num_attention_heads, state_ref->num_key_value_heads,
            state_ref->head_dim, state_ref->max_batch_rows);
    };
    return definition;
}

}
