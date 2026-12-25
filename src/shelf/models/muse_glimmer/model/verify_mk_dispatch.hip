#include <shelf/models/muse_glimmer/model/verify_mk_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/inference/state/swa_ring_kv_pool.h>
#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>
#include <shelf/models/muse_glimmer/kernels/nope_crystal_spike.h>
#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/kernels/verify_megakernel.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/model/mcu_decode.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace shelf::muse_glimmer {
namespace {

using namespace ::shelf::execution;
using namespace ::shelf::runtime;
using namespace ::shelf::kernel;

struct MuseGlimmerCaptureRelaxedGuard {
    hipStreamCaptureMode prev = hipStreamCaptureModeThreadLocal;
    bool active = false;
    hipStream_t aux_stream = nullptr;
    explicit MuseGlimmerCaptureRelaxedGuard(bool capturing) {
        if (capturing) {
            hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
            if (hipThreadExchangeStreamCaptureMode(&mode) == hipSuccess) {
                prev = mode;
                active = true;
            }
        }
        (void)hipStreamCreateWithFlags(&aux_stream, hipStreamNonBlocking);
    }
    ~MuseGlimmerCaptureRelaxedGuard() {
        if (aux_stream != nullptr) {
            (void)hipStreamSynchronize(aux_stream);
            (void)hipStreamDestroy(aux_stream);
        }
        if (active) {
            hipStreamCaptureMode mode = prev;
            (void)hipThreadExchangeStreamCaptureMode(&mode);
        }
    }
};

bool align_workspace_256(
    void* base, std::uint64_t bytes, std::uint64_t req_bytes,
    void*& out_ptr, std::uint64_t& out_bytes) noexcept {
    if (base == nullptr) return false;
    const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(base);
    const std::uintptr_t aligned = (raw + 255u) & ~std::uintptr_t{255u};
    const std::uint64_t pad = static_cast<std::uint64_t>(aligned - raw);
    if (bytes < pad || (bytes - pad) < req_bytes) return false;
    out_ptr = reinterpret_cast<void*>(aligned);
    out_bytes = bytes - pad;
    return true;
}

std::uint32_t max_staged_context_len(const HostExecutionContext& ctx) noexcept {
    std::uint32_t max_len = ctx.spec.max_visible_tokens;
    if (ctx.staged_requests != nullptr && ctx.staged_request_count > 0u) {
        for (std::uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
            const std::uint32_t len = std::max(
                ctx.staged_requests[i].prefix_length, ctx.staged_requests[i].sequence_length);
            if (len > max_len) max_len = len;
        }
    }
    return max_len;
}

bool check_exl3_weight(
    const WeightSlot& w, std::uint32_t expected_n, std::uint32_t expected_k,
    std::uint8_t& out_bits) noexcept {
    if (w.format != quantization::WeightFormat::Exl3Mul24 ||
        w.rows != expected_n || w.cols != expected_k || w.k_padded != expected_k ||
        w.experts != 1u || w.output_col_offset != 0u || w.output_col_total != 0u ||
        w.has_exl3_linear_dense2b() || w.exl3_rate_blocks() != nullptr ||
        w.payload.exl3.cpu_nmajor || w.payload.exl3.half_rate ||
        w.payload.exl3.exl3_mod4_packed != 0u ||
        !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh ||
        (w.payload.exl3.ka != 4u && w.payload.exl3.ka != 5u && w.payload.exl3.ka != 6u) ||
        (reinterpret_cast<std::uintptr_t>(w.payload.exl3.codes) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w.payload.exl3.suh) & 1u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w.payload.exl3.svh) & 1u) != 0u) {
        return false;
    }
    out_bits = static_cast<std::uint8_t>(w.payload.exl3.ka);
    return true;
}

bool check_bf16_param(const StaticParameterSlot& p, std::uint32_t width) noexcept {
    return p.dtype == ValueDType::BF16 && p.elements == width && p.device_ptr != nullptr;
}

std::uint32_t pick_stage_splits(
    std::uint32_t n_blocks, std::uint32_t k_groups, std::uint32_t row_blocks, std::uint32_t rows,
    std::uint32_t grid_size, std::uint32_t max_splits_mem, std::uint32_t min_kg_per_split) noexcept {
    if (n_blocks == 0u || k_groups == 0u || row_blocks == 0u || grid_size == 0u) return 1u;
    const std::uint32_t max_by_k = std::max(1u, k_groups / std::max(1u, min_kg_per_split));
    const std::uint32_t max_s = std::min({kMuseGlimmerMaxSplits, max_splits_mem, max_by_k, k_groups});
    const std::uint32_t base_tasks = n_blocks * row_blocks;
    const double pen_per_split = 0.025 * std::max(1.0, static_cast<double>(rows) * 0.25);
    std::uint32_t best_s = 1u;
    double best_cost = 1e30;
    for (std::uint32_t s = 1u; s <= max_s; ++s) {
        const std::uint32_t tasks = base_tasks * s;
        const std::uint32_t waves = (tasks + grid_size - 1u) / grid_size;
        const std::uint32_t kg_per_split = (k_groups + s - 1u) / s;
        const double cost = static_cast<double>(waves * kg_per_split) *
            (1.0 + pen_per_split * static_cast<double>(s - 1u));
        if (cost + 1e-6 < best_cost) {
            best_cost = cost;
            best_s = s;
        }
    }
    return best_s;
}

bool validate_kv_and_workspace(
    const DirectModelState& st,
    const HostExecutionContext& ctx,
    KVCacheDType& out_kv_dtype,
    std::uint32_t& out_rotg4_k_bits,
    const state::SwaRingKvPoolDeviceView*& out_swa_view,
    void*& out_ws,
    std::uint64_t& out_ws_bytes) noexcept {
    if (!ctx.weights || !ctx.device_weights || !ctx.host_parameters || !ctx.parameters ||
        !ctx.row_positions || !ctx.row_sequence_slots || !ctx.error_word ||
        !ctx.decode_attn_partials) {
        return false;
    }
    const std::uint32_t rows = ctx.actual_rows;
    if (rows < 2u || rows > kMuseGlimmerMaxVerifyRows) return false;
    if (!align_workspace_256(
            ctx.decode_attn_partials, ctx.decode_attn_partial_bytes,
            kMuseGlimmerVerifyWorkspaceBytes, out_ws, out_ws_bytes)) {
        return false;
    }
    const auto& table = ctx.model_state.block_table;
    if (!table.block_tables || !table.max_sequences || !table.block_table_stride) return false;

    const auto kv_dtype = static_cast<KVCacheDType>(ctx.model_state.kv_dtype);
    const std::uint32_t expected_kv_heads = st.kv_features >> 7u;
    const std::uint32_t expected_global_layers =
        st.uses_swa_ring ? st.num_global_layers : static_cast<std::uint32_t>(st.layers.size());
    std::uint32_t rotg4_k_bits = 0u;
    if (kv_dtype == KVCacheDType::ROTG4) {
        const auto& kv = ctx.model_state.kv_rotg4;
        if (!kv.k_pool || !kv.v_pool || !kv.page_tokens || (kv.page_tokens % 16u) != 0u ||
            !kv.num_pages || kv.head_dim != kMuseGlimmerHeadDim ||
            kv.kv_heads != expected_kv_heads ||
            kv.num_attention_layers < expected_global_layers ||
            (kv.format.k_bits != 4u && kv.format.k_bits != 5u) || kv.format.v_bits != 4u) {
            return false;
        }
        rotg4_k_bits = kv.format.k_bits;
    } else if (kv_dtype == KVCacheDType::FP8_E4M3) {
        const auto& kv = ctx.model_state.kv_fp8;
        if (!kv.k_pool || !kv.v_pool || !kv.k_scale_pool || !kv.v_scale_pool ||
            (reinterpret_cast<std::uintptr_t>(kv.k_pool) & 3u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(kv.v_pool) & 3u) != 0u ||
            !kv.page_tokens || (kv.page_tokens % 16u) != 0u || !kv.num_pages ||
            kv.head_dim != kMuseGlimmerHeadDim ||
            kv.kv_heads != expected_kv_heads ||
            kv.num_attention_layers < expected_global_layers) {
            return false;
        }
    } else if (kv_dtype == KVCacheDType::BF16) {
        const auto& kv = ctx.model_state.kv_bf16;
        if (!kv.k_pool || !kv.v_pool || !kv.page_tokens || (kv.page_tokens % 16u) != 0u ||
            !kv.num_pages || kv.head_dim != kMuseGlimmerHeadDim ||
            kv.kv_heads != expected_kv_heads ||
            kv.num_attention_layers < expected_global_layers) {
            return false;
        }
    } else {
        return false;
    }

    const state::SwaRingKvPoolDeviceView* swa_view = nullptr;
    if (st.uses_swa_ring) {
        swa_view = ctx.model_state.state_table.device_view_as<state::SwaRingKvPoolDeviceView>(
            state::kStateIdSwaRing);
        if (swa_view == nullptr || swa_view->ring_pages == 0u ||
            swa_view->num_swa_layers < st.num_swa_layers ||
            swa_view->max_sequences < table.max_sequences) {
            return false;
        }
        if (kv_dtype == KVCacheDType::ROTG4) {
            const auto& skv = swa_view->kv_rotg4;
            if (!skv.k_pool || !skv.v_pool || !skv.page_tokens || (skv.page_tokens % 16u) != 0u ||
                !skv.num_pages || skv.head_dim != kMuseGlimmerHeadDim ||
                skv.kv_heads != expected_kv_heads ||
                skv.num_attention_layers < st.num_swa_layers ||
                skv.format.k_bits != rotg4_k_bits || skv.format.v_bits != 4u) {
                return false;
            }
        } else if (kv_dtype == KVCacheDType::FP8_E4M3) {
            const auto& skv = swa_view->kv_fp8;
            if (!skv.k_pool || !skv.v_pool || !skv.k_scale_pool || !skv.v_scale_pool ||
                (reinterpret_cast<std::uintptr_t>(skv.k_pool) & 3u) != 0u ||
                (reinterpret_cast<std::uintptr_t>(skv.v_pool) & 3u) != 0u ||
                !skv.page_tokens || (skv.page_tokens % 16u) != 0u || !skv.num_pages ||
                skv.head_dim != kMuseGlimmerHeadDim ||
                skv.kv_heads != expected_kv_heads ||
                skv.num_attention_layers < st.num_swa_layers) {
                return false;
            }
        } else {
            const auto& skv = swa_view->kv_bf16;
            if (!skv.k_pool || !skv.v_pool || !skv.page_tokens || (skv.page_tokens % 16u) != 0u ||
                !skv.num_pages || skv.head_dim != kMuseGlimmerHeadDim ||
                skv.kv_heads != expected_kv_heads ||
                skv.num_attention_layers < st.num_swa_layers) {
                return false;
            }
        }
    }

    out_kv_dtype = kv_dtype;
    out_rotg4_k_bits = rotg4_k_bits;
    out_swa_view = swa_view;
    return true;
}

bool build_verify_layer_descs(
    const DirectModelState& st,
    const HostExecutionContext& ctx,
    std::vector<MuseGlimmerVerifyLayerDesc>& descs) {
    if (st.layers.empty() || st.layers.size() > kMuseGlimmerMaxLayers ||
        st.hidden_taps.size() > kMuseGlimmerMaxTaps ||
        st.head_dim != kMuseGlimmerHeadDim ||
        st.hidden_size == 0u || st.hidden_size > kMuseGlimmerMaxHidden || (st.hidden_size % 128u) != 0u ||
        st.q_features == 0u || st.q_features > kMuseGlimmerMaxQuery || (st.q_features % 128u) != 0u ||
        st.kv_features == 0u || st.kv_features > kMuseGlimmerMaxKv || (st.kv_features % 128u) != 0u ||
        st.intermediate_size == 0u || st.intermediate_size > kMuseGlimmerMaxInter || (st.intermediate_size % 128u) != 0u ||
        (st.q_features % st.kv_features) != 0u || (st.q_features / st.kv_features) > 16u ||
        !std::isfinite(st.rms_norm_eps) || st.rms_norm_eps <= 0.0f ||
        !std::isfinite(st.post_norm_eps) || st.post_norm_eps <= 0.0f ||
        !std::isfinite(st.sm_scale) || st.sm_scale <= 0.0f ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr) {
        return false;
    }
    const std::uint32_t H = st.hidden_size;
    const std::uint32_t Q = st.q_features;
    const std::uint32_t KV = st.kv_features;
    const std::uint32_t F = st.intermediate_size;

    descs.resize(st.layers.size());
    for (std::size_t i = 0u; i < st.layers.size(); ++i) {
        const auto& l = st.layers[i];
        auto& d = descs[i];
        d = MuseGlimmerVerifyLayerDesc{};
        d.tap_slot = kMuseGlimmerNoTap;

        const std::uint32_t widx[8] = {
            l.q_proj, l.k_proj, l.v_proj, l.attn_gate_proj,
            l.o_proj, l.mlp_gate_proj, l.mlp_up_proj, l.mlp_down_proj};
        const std::uint32_t ns[8] = {Q, KV, KV, Q, H, F, F, H};
        const std::uint32_t ks[8] = {H, H, H, H, Q, H, H, F};
        for (std::uint32_t p = 0u; p < 8u; ++p) {
            if (widx[p] >= ctx.weight_count || widx[p] > UINT16_MAX) return false;
            if (!check_exl3_weight(ctx.weights[widx[p]], ns[p], ks[p], d.bits[p])) return false;
            d.weights[p] = static_cast<std::uint16_t>(widx[p]);
        }

        const std::uint32_t pidx[4] = {
            l.input_layernorm, l.post_attention_layernorm,
            l.pre_feedforward_layernorm, l.post_feedforward_layernorm};
        for (std::uint32_t n = 0u; n < 4u; ++n) {
            if (pidx[n] >= ctx.parameter_count || pidx[n] >= ctx.host_parameter_count ||
                pidx[n] > UINT16_MAX) {
                return false;
            }
            if (!check_bf16_param(ctx.host_parameters[pidx[n]], H)) return false;
            d.params[n] = static_cast<std::uint16_t>(pidx[n]);
        }

        if (l.apply_rope) {
            if (l.rope_table_index >= ctx.rope_table_count ||
                ctx.rope_inv_freq == nullptr || ctx.rope_table_stride < 64u) {
                return false;
            }
            d.has_rope = 1u;
            d.rope_inv_freq =
                ctx.rope_inv_freq + static_cast<std::size_t>(l.rope_table_index) * ctx.rope_table_stride;
        } else {
            d.has_rope = 0u;
            d.rope_inv_freq = nullptr;
        }

        d.sliding_window = l.sliding_window;
        const bool is_swa = st.uses_swa_ring && l.swa_layer_index != UINT32_MAX;
        d.is_swa_ring = is_swa ? 1u : 0u;
        d.kv_layer_index = st.uses_swa_ring
            ? (is_swa ? l.swa_layer_index : l.global_layer_index)
            : static_cast<std::uint32_t>(i);

        for (std::size_t t = 0u; t < st.hidden_taps.size(); ++t) {
            if (st.hidden_taps[t] == i) {
                d.tap_slot = static_cast<std::uint8_t>(t);
                break;
            }
        }
    }
    return true;
}

bool mcu_will_handle(const HostExecutionContext& ctx) noexcept {
    if (!muse_glimmer_mcu_env_enabled()) return false;
    const auto kv_dtype = static_cast<KVCacheDType>(ctx.model_state.kv_dtype);
    const bool kv_is_rotg4 = kv_dtype == KVCacheDType::ROTG4;
    const bool kv_is_bf16 = kv_dtype == KVCacheDType::BF16;
    if (!kv_is_rotg4 && !kv_is_bf16) return false;
    if (kv_is_rotg4 &&
        ((ctx.model_state.kv_rotg4.format.k_bits != 4u &&
          ctx.model_state.kv_rotg4.format.k_bits != 5u) ||
         ctx.model_state.kv_rotg4.format.v_bits != 4u)) {
        return false;
    }
    if (const auto* st = static_cast<const DirectModelState*>(ctx.direct_model_state);
        st != nullptr) {
        if (st->hidden_taps.size() > kMuseMcuMaxTaps ||
            st->hidden_size != kMuseMcuHidden ||
            st->q_features != kMuseMcuQuery ||
            st->kv_features != kMuseMcuKv ||
            st->intermediate_size != kMuseMcuInter ||
            st->head_dim != kMuseMcuHeadDim ||
            st->layers.empty()) {
            return false;
        }
    }
    const std::uint32_t reqs = ctx.staged_request_count != 0u ? ctx.staged_request_count : ctx.num_requests;
    return ctx.num_prefill_requests == 0u &&
           ctx.mm_embed_count == 0u &&
           !ctx.value_trace &&
           muse_glimmer_mcu_context_eligible(
               ctx.actual_rows, reqs, ctx.spec.max_visible_tokens, kv_is_rotg4);
}

}

struct MuseGlimmerVerifyMkSession::Impl {
    std::mutex mu;
    int device = -1;
    const double* rope_inv_freq = nullptr;
    std::uint32_t rope_table_stride = 0u;
    bool initialized = false;
    bool weights_ok = false;
    MuseGlimmerVerifyLayerDesc* dev_layers = nullptr;

    Status shutdown() noexcept {
        std::lock_guard<std::mutex> lock(mu);
        initialized = false;
        weights_ok = false;
        device = -1;
        rope_inv_freq = nullptr;
        rope_table_stride = 0u;
        if (dev_layers != nullptr) {
            const hipError_t e = hipFree(dev_layers);
            dev_layers = nullptr;
            if (e != hipSuccess) {
                return Status::hip_error(
                    "muse_glimmer verify mk free dev_layers", hipGetErrorString(e),
                    __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    }

    ~Impl() noexcept { (void)shutdown(); }
};

MuseGlimmerVerifyMkSession::MuseGlimmerVerifyMkSession()
    : impl(std::make_unique<Impl>()) {}

MuseGlimmerVerifyMkSession::~MuseGlimmerVerifyMkSession() noexcept {
    (void)shutdown();
}

Status MuseGlimmerVerifyMkSession::shutdown() noexcept {
    if (!impl) return Status::make_ok();
    return impl->shutdown();
}

std::uint32_t muse_glimmer_verify_batch_row_budget(std::uint32_t kv_dtype) noexcept {
    const auto d = static_cast<KVCacheDType>(kv_dtype);
    if (d == KVCacheDType::ROTG4 || d == KVCacheDType::FP8_E4M3 || d == KVCacheDType::BF16) {
        return kMuseGlimmerVerifyBudgetDefault;
    }
    return 0u;
}

bool muse_glimmer_verify_mk_eligible(const HostExecutionContext& ctx) {
    if (ctx.role != ExecutionRole::Verify) return false;
    if (ctx.actual_rows < 2u || ctx.actual_rows > kMuseGlimmerMaxVerifyRows) return false;
    if (muse_glimmer_sparse_env_enabled()) return false;
    if (muse_nope_crystal_any_active()) return false;
    if (mcu_will_handle(ctx)) return false;
    const std::uint32_t reqs = ctx.staged_request_count != 0u ? ctx.staged_request_count : ctx.num_requests;
    if (reqs <= 1u && max_staged_context_len(ctx) > kMuseGlimmerSingleReqMaxContextForVerifyMk) {
        return false;
    }
    if (ctx.num_prefill_requests != 0u || ctx.tp_active || ctx.tp_size > 1u ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.prefix_capture_count != 0u || ctx.prefix_capture_targets != nullptr ||
        ctx.mcu_mtp_tail != nullptr || ctx.cpu_moe != nullptr ||
        ctx.mm_embed_count != 0u || ctx.mm_embed_rows != nullptr || ctx.mm_embeds != nullptr ||
        ctx.mrope_pos_3d != nullptr || ctx.splitk_tuning_rows != 0u) {
        return false;
    }
    const auto kv_dtype = static_cast<KVCacheDType>(ctx.model_state.kv_dtype);
    if (kv_dtype == KVCacheDType::ROTG4) {
        const auto& fmt = ctx.model_state.kv_rotg4.format;
        return (fmt.k_bits == 4u || fmt.k_bits == 5u) && fmt.v_bits == 4u;
    }
    return kv_dtype == KVCacheDType::FP8_E4M3 || kv_dtype == KVCacheDType::BF16;
}

std::uint64_t muse_glimmer_verify_mk_program_fingerprint(
    const HostExecutionContext& ctx) noexcept {
    std::uint64_t h = 14695981039346656037ull;
    auto mix = [&](std::uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(reinterpret_cast<std::uintptr_t>(ctx.direct_model_state));
    mix(ctx.external_output_count);
    mix(ctx.model_state.kv_dtype);
    mix(ctx.actual_rows <= 16u ? 2u : 3u);
    mix(ctx.skip_target_taps ? 1u : 0u);
    if (ctx.model_state.kv_dtype == static_cast<std::uint32_t>(KVCacheDType::ROTG4)) {
        mix(ctx.model_state.kv_rotg4.format.k_bits);
    }
    return h;
}

bool muse_glimmer_verify_mk_graph_compatible(
    const HostExecutionContext& ctx, std::uint64_t) {
    if (!muse_glimmer_verify_mk_eligible(ctx)) return false;
    const auto* st = static_cast<const DirectModelState*>(ctx.direct_model_state);
    if (st == nullptr) return false;
    KVCacheDType kv_dtype = KVCacheDType::BF16;
    std::uint32_t rotg4_k_bits = 0u;
    const state::SwaRingKvPoolDeviceView* swa_view = nullptr;
    void* ws_ptr = nullptr;
    std::uint64_t ws_bytes = 0u;
    if (!validate_kv_and_workspace(*st, ctx, kv_dtype, rotg4_k_bits, swa_view, ws_ptr, ws_bytes)) {
        return false;
    }
    if (muse_glimmer_verify_grid_size(kv_dtype, rotg4_k_bits, ctx.actual_rows > 16u) == 0u) {
        return false;
    }
    auto* sess = st->verify_mk_session.impl.get();
    if (sess != nullptr) {
        std::lock_guard<std::mutex> lock(sess->mu);
        if (sess->initialized) return sess->weights_ok;
    }
    std::vector<MuseGlimmerVerifyLayerDesc> descs;
    return build_verify_layer_descs(*st, ctx, descs);
}

Result<bool> try_muse_glimmer_verify_mk_dispatch(
    HostExecutionContext& ctx, hipStream_t stream) {
    if (!muse_glimmer_verify_mk_eligible(ctx)) return false;

    const auto* st = static_cast<const DirectModelState*>(ctx.direct_model_state);
    if (st == nullptr || ctx.external_input_count < 1u ||
        ctx.external_output_count < 4u + st->hidden_taps.size() ||
        ctx.workspace == nullptr) {
        return false;
    }
    const auto* token_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
    auto* token_hidden = static_cast<bf16_t*>(ctx.external_outputs[3]);
    if (token_ids == nullptr || token_hidden == nullptr ||
        (reinterpret_cast<std::uintptr_t>(token_hidden) & 15u) != 0u) {
        return false;
    }

    KVCacheDType kv_dtype = KVCacheDType::BF16;
    std::uint32_t rotg4_k_bits = 0u;
    const state::SwaRingKvPoolDeviceView* swa_view = nullptr;
    void* aligned_ws = nullptr;
    std::uint64_t aligned_bytes = 0u;
    if (!validate_kv_and_workspace(
            *st, ctx, kv_dtype, rotg4_k_bits, swa_view, aligned_ws, aligned_bytes)) {
        return false;
    }

    const std::uint32_t rows = ctx.actual_rows;
    const std::uint32_t grid = muse_glimmer_verify_grid_size(kv_dtype, rotg4_k_bits, rows > 16u);
    if (grid == 0u) return false;

    int device = 0;
    const hipError_t dev_err = hipGetDevice(&device);
    if (dev_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(dev_err), __FILE__, __LINE__);
    }

    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    const bool capturing =
        ctx.capturing_graph ||
        (hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
         cap_st != hipStreamCaptureStatusNone);

    auto* sess = st->verify_mk_session.impl.get();
    if (sess == nullptr) return false;
    const MuseGlimmerVerifyLayerDesc* dev_layers = nullptr;
    {
        std::lock_guard<std::mutex> lock(sess->mu);
        if (!sess->initialized || sess->device != device ||
            sess->rope_inv_freq != ctx.rope_inv_freq ||
            sess->rope_table_stride != ctx.rope_table_stride) {
            std::vector<MuseGlimmerVerifyLayerDesc> host_descs;
            const bool ok = build_verify_layer_descs(*st, ctx, host_descs);
            MuseGlimmerCaptureRelaxedGuard capture_guard(capturing);
            if (sess->dev_layers != nullptr) {
                const hipError_t fe = hipFree(sess->dev_layers);
                sess->dev_layers = nullptr;
                if (fe != hipSuccess) {
                    return Status::hip_error(
                        "muse_glimmer verify mk free old layers", hipGetErrorString(fe),
                        __FILE__, __LINE__);
                }
            }
            sess->device = device;
            sess->rope_inv_freq = ctx.rope_inv_freq;
            sess->rope_table_stride = ctx.rope_table_stride;
            sess->weights_ok = ok;
            if (ok) {
                const std::size_t bytes = host_descs.size() * sizeof(MuseGlimmerVerifyLayerDesc);
                hipError_t e = hipMalloc(reinterpret_cast<void**>(&sess->dev_layers), bytes);
                if (e != hipSuccess) {
                    return Status::hip_error(
                        "muse_glimmer verify mk malloc layers", hipGetErrorString(e),
                        __FILE__, __LINE__);
                }
                e = capture_guard.aux_stream != nullptr
                    ? hipMemcpyAsync(sess->dev_layers, host_descs.data(), bytes,
                                     hipMemcpyHostToDevice, capture_guard.aux_stream)
                    : hipMemcpy(sess->dev_layers, host_descs.data(), bytes, hipMemcpyHostToDevice);
                if (e != hipSuccess) {
                    return Status::hip_error(
                        "muse_glimmer verify mk upload layers", hipGetErrorString(e),
                        __FILE__, __LINE__);
                }
                if (capture_guard.aux_stream != nullptr) {
                    e = hipStreamSynchronize(capture_guard.aux_stream);
                    if (e != hipSuccess) {
                        return Status::hip_error(
                            "muse_glimmer verify mk sync layers", hipGetErrorString(e),
                            __FILE__, __LINE__);
                    }
                }
            }
            sess->initialized = true;
        }
        if (!sess->weights_ok || sess->dev_layers == nullptr) return false;
        dev_layers = sess->dev_layers;
    }

    if (!ctx.skip_target_taps) {
        for (std::size_t t = 0u; t < st->hidden_taps.size(); ++t) {
            auto* tap_dst = static_cast<bf16_t*>(ctx.external_outputs[4u + t]);
            if (tap_dst == nullptr || (reinterpret_cast<std::uintptr_t>(tap_dst) & 15u) != 0u) {
                return false;
            }
        }
    }

    if (!capturing) {
        const Status pst = pause_muse_glimmer_mcu_resident(*st);
        if (!pst.ok()) return pst;
    }

    DirectWorkspace ws(ctx.workspace, st->workspace_bytes);
    const std::uint32_t H = st->hidden_size;
    const std::uint32_t Q = st->q_features;
    const std::uint32_t KV = st->kv_features;
    const std::uint32_t F = st->intermediate_size;

    {
        DirectWorkspace::Scope emb_scope(ws);
        auto emb_raw_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * H);
        if (!emb_raw_res.ok()) return emb_raw_res.status();
        bf16_t* emb_raw = emb_raw_res.value();

        Status s = direct_embedding(
            ctx.weights[st->embed_weight], token_ids, emb_raw, rows, H, ctx, stream);
        if (!s.ok()) return s;

        MuseGlimmerVerifyArgs args{};
        args.layers = dev_layers;
        args.layer_count = static_cast<std::uint32_t>(st->layers.size());
        args.rows = rows;
        args.hidden_size = H;
        args.query_size = Q;
        args.kv_size = KV;
        args.intermediate_size = F;
        args.grid_size = grid;
        args.kv_dtype = kv_dtype;
        args.rotg4_k_bits = rotg4_k_bits;
        args.rms_norm_eps = st->rms_norm_eps;
        args.post_norm_eps = st->post_norm_eps;
        args.attn_scale = st->sm_scale;
        args.weights = ctx.device_weights;
        args.params = ctx.parameters;
        args.input = emb_raw;
        args.input_stride = H;
        args.output = token_hidden;
        args.output_stride = H;
        args.positions = ctx.row_positions;
        args.rope_positions = ctx.rope_positions;
        args.slots = ctx.row_sequence_slots;
        args.tree_anc_offsets = ctx.spec.tree_anc_offsets;
        args.tree_anc_positions = ctx.spec.tree_anc_positions;
        args.tree_committed_end = ctx.spec.tree_committed_end;
        args.tree_committed_end_rows = ctx.spec.tree_committed_end_rows;
        args.has_tree_mask_dev = ctx.spec.tree_has_mask_dev;
        args.table = ctx.model_state.block_table;
        args.kv_bf16 = ctx.model_state.kv_bf16;
        args.kv_fp8 = ctx.model_state.kv_fp8;
        args.kv_rotg4 = ctx.model_state.kv_rotg4;
        if (swa_view != nullptr) {
            args.swa_ring_pages = swa_view->ring_pages;
            args.swa_kv_bf16 = swa_view->kv_bf16;
            args.swa_kv_fp8 = swa_view->kv_fp8;
            args.swa_kv_rotg4 = swa_view->kv_rotg4;
        }
        args.workspace = aligned_ws;
        args.workspace_bytes = aligned_bytes;
        args.error_word = ctx.error_word;

        constexpr std::uint32_t kYCap = 4194304u;
        const std::uint32_t row_blocks = rows > 16u ? ((rows + 31u) / 32u) : 1u;
        constexpr std::uint32_t kMinKg = 8u;
        const std::uint32_t qkvg_n = 2u * Q + 2u * KV;
        args.stage_splits[0] = pick_stage_splits(
            qkvg_n >> 7u, H >> 7u, row_blocks, rows, grid,
            std::max(1u, kYCap / (rows * qkvg_n)), kMinKg);
        args.stage_splits[1] = pick_stage_splits(
            H >> 7u, Q >> 7u, row_blocks, rows, grid,
            std::max(1u, kYCap / (rows * H)), kMinKg);
        args.stage_splits[2] = pick_stage_splits(
            (2u * F) >> 7u, H >> 7u, row_blocks, rows, grid,
            std::max(1u, kYCap / (rows * 2u * F)), kMinKg);
        args.stage_splits[3] = pick_stage_splits(
            H >> 7u, F >> 7u, row_blocks, rows, grid,
            std::max(1u, kYCap / (rows * H)), kMinKg);

        if (!ctx.skip_target_taps) {
            for (std::size_t t = 0u; t < st->hidden_taps.size(); ++t) {
                args.tap_outputs[t] = static_cast<bf16_t*>(ctx.external_outputs[4u + t]);
                args.tap_strides[t] = H;
            }
        }

        const hipError_t err = launch_muse_glimmer_verify_mk(args, stream);
        if (err == hipErrorInvalidValue || err == hipErrorNotSupported ||
            err == hipErrorCooperativeLaunchTooLarge || err == hipErrorLaunchOutOfResources) {
            return false;
        }
        if (err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer persistent verify megakernel", hipGetErrorString(err),
                __FILE__, __LINE__);
        }
        record_physical_launch(1u);
        record_optimized_op();
    }

    const Status tail_st = run_muse_glimmer_direct_tail(*st, ws, token_hidden, ctx, stream);
    if (!tail_st.ok()) return tail_st;
    return true;
}

}
