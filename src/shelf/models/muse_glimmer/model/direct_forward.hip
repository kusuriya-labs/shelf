#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/franken_ple.h>
#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/kernels/qsa_teacher_dump.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>
#include <shelf/models/muse_glimmer/sidecar_v6.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/inference/state/swa_ring_kv_pool.h>
#include <shelf/kernels/fused/exl3/producer_rotate_rows.h>
#include <shelf/models/common/weight_slot.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace shelf::muse_glimmer {
namespace {

using namespace ::shelf::execution;
namespace RT = ::shelf::runtime;

__device__ __forceinline__ float muse_dir_bf16_to_f32(bf16_t v) noexcept {
    std::uint32_t u = static_cast<std::uint32_t>(v.data) << 16u;
    return __uint_as_float(u);
}

__device__ __forceinline__ bf16_t muse_dir_f32_to_bf16(float f) noexcept {
    std::uint32_t u = __float_as_uint(f);
    std::uint32_t round_bias = 0x7FFFu + ((u >> 16u) & 1u);
    return bf16_t{static_cast<std::uint16_t>((u + round_bias) >> 16u)};
}

__global__ __launch_bounds__(256u)
void muse_direct_l2_swiglu_lora_kernel(
    bf16_t* hidden,
    const bf16_t* slot_gate,
    const bf16_t* slot_up,
    const bf16_t* slot_down,
    std::uint32_t hidden_size,
    std::uint32_t rank,
    float scale) {
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t t = threadIdx.x;
    bf16_t* h_row = hidden + static_cast<std::size_t>(row) * hidden_size;
    __shared__ float s_red[256];
    __shared__ float s_coeff[kMuseMcuMaxLoraRank];
    const std::uint32_t rlim = min(rank, kMuseMcuMaxLoraRank);
    for (std::uint32_t r = 0u; r < rlim; ++r) {
        const bf16_t* rg = slot_gate + static_cast<std::size_t>(r) * hidden_size;
        const bf16_t* ru = slot_up + static_cast<std::size_t>(r) * hidden_size;
        float ag = 0.0f;
        float au = 0.0f;
        for (std::uint32_t i = t; i < hidden_size; i += 256u) {
            const float hv = muse_dir_bf16_to_f32(h_row[i]);
            ag += hv * muse_dir_bf16_to_f32(rg[i]);
            au += hv * muse_dir_bf16_to_f32(ru[i]);
        }
        s_red[t] = ag;
        __syncthreads();
        for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (t < off) s_red[t] += s_red[t + off];
            __syncthreads();
        }
        const float tg = s_red[0];
        __syncthreads();
        s_red[t] = au;
        __syncthreads();
        for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (t < off) s_red[t] += s_red[t + off];
            __syncthreads();
        }
        if (t == 0u) {
            const float tu = s_red[0];
            s_coeff[r] = (tg / (1.0f + __expf(-tg))) * tu * scale;
        }
        __syncthreads();
    }
    for (std::uint32_t i = t; i < hidden_size; i += 256u) {
        float v = muse_dir_bf16_to_f32(h_row[i]);
        for (std::uint32_t r = 0u; r < rlim; ++r) {
            const bf16_t* rd = slot_down + static_cast<std::size_t>(r) * hidden_size;
            v += s_coeff[r] * muse_dir_bf16_to_f32(rd[i]);
        }
        h_row[i] = muse_dir_f32_to_bf16(v);
    }
}

std::uint32_t padded_rows(std::uint32_t max_rows) noexcept {
    auto br = RT::resolve_row_bucket(max_rows > 0u ? max_rows : 1u);
    if (br.ok()) {
        const std::uint32_t lim = RT::row_bucket_limit(br.value());
        if (lim > max_rows) return lim;
    }
    return max_rows > 0u ? max_rows : 16u;
}

std::size_t compute_workspace_bytes(
    const DirectModelState& st,
    const std::vector<RT::WeightSlot>& weights,
    std::uint32_t max_rows,
    std::uint32_t max_outputs) noexcept {
    const std::uint64_t r = padded_rows(max_rows);
    const std::uint64_t mo = std::max<std::uint64_t>(1u, max_outputs);
    const auto a256 = [](std::uint64_t v) { return DirectWorkspace::align_up(v, 256u); };

    std::uint64_t max_quant_attn = 0u;
    std::uint64_t max_quant_mlp = 0u;
    std::uint64_t max_quant_tail =
        direct_activation_quant_workspace_bytes(weights[st.lm_head_weight], static_cast<std::uint32_t>(mo));
    for (const auto& l : st.layers) {
        max_quant_attn = std::max(max_quant_attn, direct_activation_quant_workspace_bytes(weights[l.q_proj], static_cast<std::uint32_t>(r)));
        max_quant_attn = std::max(max_quant_attn, direct_activation_quant_workspace_bytes(weights[l.o_proj], static_cast<std::uint32_t>(r)));
        max_quant_mlp = std::max(max_quant_mlp, direct_activation_quant_workspace_bytes(weights[l.mlp_gate_proj], static_cast<std::uint32_t>(r)));
        max_quant_mlp = std::max(max_quant_mlp, direct_activation_quant_workspace_bytes(weights[l.mlp_down_proj], static_cast<std::uint32_t>(r)));
    }

    const std::uint64_t h_bytes = a256(r * st.hidden_size * sizeof(bf16_t));
    const std::uint64_t h_reduce_bytes =
        a256(r * st.hidden_size * (st.tp_combine_f32 ? sizeof(float) : sizeof(bf16_t)));
    const std::uint64_t q_bf16 = a256(r * st.q_features * sizeof(bf16_t));
    const std::uint64_t q_f32 = a256(r * st.q_features * sizeof(float));
    const std::uint64_t kv_bf16 = a256(r * st.kv_features * sizeof(bf16_t));
    const std::uint64_t kv_f32 = a256(r * st.kv_features * sizeof(float));
    const std::uint64_t f_bf16 = a256(r * st.intermediate_size * sizeof(bf16_t));
    const std::uint64_t mo_h_bytes = a256(mo * st.hidden_size * sizeof(bf16_t));
    const std::uint64_t tail_bytes = mo_h_bytes + a256(max_quant_tail);

    const bool has_exl3_multi = !st.layers.empty() &&
        st.hidden_size <= 8192u && (st.hidden_size % 128u) == 0u &&
        weights[st.layers[0].q_proj].format == ::shelf::quantization::WeightFormat::Exl3Mul24;
    const std::uint64_t exl3_scale_stride = ((st.hidden_size / 128u) * 4u + 15u) & ~15u;
    const std::uint64_t exl3_plane_bytes = has_exl3_multi
        ? (a256(r * st.hidden_size) + a256(r * exl3_scale_stride))
        : 0u;
    const std::uint64_t exl3_qkv_multi = exl3_plane_bytes * 4u;

    const std::uint64_t attn_bytes =
        h_bytes * 3u + h_reduce_bytes + q_bf16 * 4u + q_f32 * 3u + kv_bf16 * 3u + kv_f32 +
        std::max(a256(max_quant_attn), exl3_qkv_multi);
    const std::uint64_t mlp_bytes =
        h_bytes * 3u + h_reduce_bytes + f_bf16 * 3u +
        std::max(a256(max_quant_mlp), exl3_qkv_multi);

    return static_cast<std::size_t>(std::max({attn_bytes, mlp_bytes, tail_bytes}) + 1024u);
}

class ScopedSwaKvView {
 public:
    ScopedSwaKvView(HostExecutionContext& ctx, const ::shelf::state::SwaRingKvPoolDeviceView& swa) noexcept
        : ctx_(ctx),
          saved_bt_(ctx.model_state.block_table),
          saved_bf16_(ctx.model_state.kv_bf16),
          saved_fp8_(ctx.model_state.kv_fp8),
          saved_rotg4_(ctx.model_state.kv_rotg4) {
        ctx_.model_state.block_table = swa.block_table;
        ctx_.model_state.kv_bf16 = swa.kv_bf16;
        ctx_.model_state.kv_fp8 = swa.kv_fp8;
        ctx_.model_state.kv_rotg4 = swa.kv_rotg4;
    }

    ~ScopedSwaKvView() noexcept {
        ctx_.model_state.block_table = saved_bt_;
        ctx_.model_state.kv_bf16 = saved_bf16_;
        ctx_.model_state.kv_fp8 = saved_fp8_;
        ctx_.model_state.kv_rotg4 = saved_rotg4_;
    }

 private:
    HostExecutionContext& ctx_;
    ::shelf::state::SequenceBlockTableDeviceView saved_bt_;
    ::shelf::state::PagedKVPoolBF16View saved_bf16_;
    ::shelf::state::PagedKVPoolFP8View saved_fp8_;
    ::shelf::state::PagedKVPoolRotG4View saved_rotg4_;
};

bool muse_glimmer_attention_plan_sig(
    void* model_state,
    const HostExecutionContext& ctx,
    bool use_prefill,
    std::uint32_t& out_key) {
    const auto* st = static_cast<const DirectModelState*>(model_state);
    if (st == nullptr || st->layers.empty() || ctx.workspace == nullptr) {
        out_key = 0u;
        return true;
    }
    const auto* swa_view = st->uses_swa_ring
        ? ctx.model_state.state_table.device_view_as<::shelf::state::SwaRingKvPoolDeviceView>(
              ::shelf::state::kStateIdSwaRing)
        : nullptr;
    if (st->uses_swa_ring && swa_view == nullptr) return false;
    constexpr std::size_t kMaxDistinct = 8u;
    std::uint32_t seen_win[kMaxDistinct]{};
    std::uint32_t seen_layer[kMaxDistinct]{};
    std::size_t seen_count = 0u;
    for (std::uint32_t i = 0u; i < static_cast<std::uint32_t>(st->layers.size()); ++i) {
        const std::uint32_t win = st->layers[i].sliding_window;
        bool found = false;
        for (std::size_t w = 0u; w < seen_count; ++w) {
            if (seen_win[w] == win) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (seen_count >= kMaxDistinct) return false;
            seen_win[seen_count] = win;
            seen_layer[seen_count] = i;
            ++seen_count;
        }
    }
    std::uint32_t key = 0u;
    for (std::size_t k = 0u; k < seen_count; ++k) {
        const auto& sl = st->layers[seen_layer[k]];
        const bool is_swa = st->uses_swa_ring && sl.swa_layer_index != UINT32_MAX;
        HostExecutionContext layer_ctx = ctx;
        if (is_swa) {
            layer_ctx.model_state.block_table = swa_view->block_table;
            layer_ctx.model_state.kv_bf16 = swa_view->kv_bf16;
            layer_ctx.model_state.kv_fp8 = swa_view->kv_fp8;
            layer_ctx.model_state.kv_rotg4 = swa_view->kv_rotg4;
        }
        DirectPagedAttentionRequest req{};
        req.layer = st->uses_swa_ring
            ? (is_swa ? sl.swa_layer_index : sl.global_layer_index)
            : seen_layer[k];
        req.q = reinterpret_cast<const bf16_t*>(ctx.workspace);
        req.q_row_stride = st->q_features;
        req.output = ctx.workspace;
        req.output_dtype = RT::ValueDType::F32;
        req.output_row_stride = st->q_features;
        req.q_features = st->q_features;
        req.head_dim = st->head_dim;
        req.scale = st->sm_scale;
        req.sliding_window = seen_win[k];
        auto sig = direct_paged_attention_plan_signature(req, layer_ctx, use_prefill);
        if (!sig.ok()) return false;
        key = k == 0u ? sig.value() : (key ^ (sig.value() * 2654435761u + static_cast<std::uint32_t>(k)));
    }
    out_key = key;
    return true;
}

Status run_muse_glimmer_body(
    const DirectModelState& st,
    HostExecutionContext& ctx,
    DirectTpSession* tp,
    hipStream_t stream) {
    if (ctx.external_input_count < 1u ||
        ctx.external_output_count < 4u + st.hidden_taps.size() ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr) {
        return Status::invalid_state("muse_glimmer direct: incomplete context", __FILE__, __LINE__);
    }
    const std::uint32_t rows = ctx.actual_rows;
    const auto* token_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
    auto* token_hidden = static_cast<bf16_t*>(ctx.external_outputs[3]);
    if (token_ids == nullptr || token_hidden == nullptr) {
        return Status::invalid_state("muse_glimmer direct: missing io buffers", __FILE__, __LINE__);
    }
    const auto* swa_view = st.uses_swa_ring
        ? ctx.model_state.state_table.device_view_as<::shelf::state::SwaRingKvPoolDeviceView>(
              ::shelf::state::kStateIdSwaRing)
        : nullptr;
    if (st.uses_swa_ring && swa_view == nullptr) {
        return Status::invalid_state("muse_glimmer direct: missing SWA ring pool", __FILE__, __LINE__);
    }

    const bool tp_on = tp != nullptr && tp->active();
    const RT::ValueDType reduce_dtype =
        (tp_on && st.tp_combine_f32) ? RT::ValueDType::F32 : RT::ValueDType::BF16;
    const kernel::RmsNormDataType reduce_norm_dtype =
        (reduce_dtype == RT::ValueDType::F32) ? kernel::RmsNormDataType::F32
                                              : kernel::RmsNormDataType::BF16;

    hipStreamCaptureStatus body_cap_st = hipStreamCaptureStatusNone;
    const bool body_capturing =
        ctx.capturing_graph ||
        (stream != nullptr && hipStreamIsCapturing(stream, &body_cap_st) == hipSuccess &&
         body_cap_st != hipStreamCaptureStatusNone);

    const MuseGlimmerSparseConfig sparse_cfg = read_sparse_config_from_env();
    const bool sparse_active =
        sparse_cfg.enabled &&
        st.num_global_layers > 0u && st.head_dim == 128u;
    if (sparse_active) {
        std::uint32_t kv_num_pages = 0u;
        if (ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::ROTG4)) {
            kv_num_pages = ctx.model_state.kv_rotg4.num_pages;
        } else if (ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16)) {
            kv_num_pages = ctx.model_state.kv_bf16.num_pages;
        }
        if (kv_num_pages > 0u && ctx.model_state.block_table.block_table_stride > 0u) {
            hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
            const bool capturing =
                (hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
                 cap_st != hipStreamCaptureStatusNone);
            if (!capturing || st.sparse_state.initialized()) {
                Status s_init = st.sparse_state.ensure_initialized(
                    st.num_global_layers,
                    kv_num_pages,
                    ctx.model_state.block_table.block_table_stride,
                    st.num_attention_heads,
                    st.num_key_value_heads,
                    st.head_dim,
                    std::max(st.max_batch_rows, rows));
                if (!s_init.ok()) return s_init;
            }
        }
    }

    DirectWorkspace ws(ctx.workspace, st.workspace_bytes);
    const std::uint32_t h = st.hidden_size;
    const std::uint32_t d = st.head_dim;
    const std::uint32_t q = st.q_features;
    const std::uint32_t kv = st.kv_features;
    const std::uint32_t f = st.intermediate_size;

    bool mcu_executed = false;
    if (!tp_on && muse_glimmer_mcu_env_enabled()) {
        auto* selected = static_cast<bf16_t*>(ctx.external_outputs[0]);
        auto* logits = static_cast<float*>(ctx.external_outputs[1]);
        auto* sampled = static_cast<std::int32_t*>(ctx.external_outputs[2]);
        bool mcu_tail_done = false;
        Status mcu_st = try_muse_glimmer_mcu(
            st, token_ids, nullptr, token_hidden, selected, logits, sampled, ctx, stream,
            mcu_executed, mcu_tail_done);
        if (!mcu_st.ok()) return mcu_st;
        if (mcu_executed && mcu_tail_done) return Status::make_ok();
    }

    if (!mcu_executed) {
        DirectWorkspace::Scope emb_scope(ws);
        auto emb_raw_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
        if (!emb_raw_res.ok()) return emb_raw_res.status();
        Status s = direct_embedding(
            ctx.weights[st.embed_weight], token_ids, emb_raw_res.value(), rows, h, ctx, stream);
        if (!s.ok()) return s;
        s = direct_rmsnorm(
            emb_raw_res.value(), kernel::RmsNormDataType::BF16,
            nullptr, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::NONE, kernel::RmsNormWeightMode::ONE_PLUS,
            token_hidden, kernel::RmsNormDataType::BF16,
            rows, h, h, h, h, st.rms_norm_eps, stream);
        if (!s.ok()) return s;
    }

    if (!mcu_executed) {
        const std::uint32_t num_layers = static_cast<std::uint32_t>(st.layers.size());
        const std::uint32_t exl3_scale_stride_bytes = ((h / 128u) * 4u + 15u) & ~15u;
        const std::uint64_t exl3_codes_bytes =
            DirectWorkspace::align_up(static_cast<std::uint64_t>(rows) * h, 256u);
        const std::uint64_t exl3_scales_bytes =
            DirectWorkspace::align_up(static_cast<std::uint64_t>(rows) * exl3_scale_stride_bytes, 256u);
        const std::uint64_t exl3_plane_bytes = exl3_codes_bytes + exl3_scales_bytes;
        const bool exl3_multi_shape = rows >= 64u && h <= 8192u && (h % 128u) == 0u;
        auto qkv_exl3_ok = [&](const DirectLayerSlots& ly) noexcept -> bool {
            return exl3_multi_shape &&
                direct_exl3_rb32_eligible(ctx.weights[ly.q_proj], rows, q, ctx) &&
                direct_exl3_rb32_eligible(ctx.weights[ly.k_proj], rows, kv, ctx) &&
                direct_exl3_rb32_eligible(ctx.weights[ly.v_proj], rows, kv, ctx) &&
                direct_exl3_rb32_eligible(ctx.weights[ly.attn_gate_proj], rows, q, ctx);
        };
        auto gu_exl3_ok = [&](const DirectLayerSlots& ly) noexcept -> bool {
            return exl3_multi_shape &&
                direct_exl3_rb32_eligible(ctx.weights[ly.mlp_gate_proj], rows, f, ctx) &&
                direct_exl3_rb32_eligible(ctx.weights[ly.mlp_up_proj], rows, f, ctx);
        };
        bool next_qkv_ready = false;
        int8_t* carried_qkv_codes[4]{};
        float* carried_qkv_scales[4]{};
        DirectWorkspace::Scope carry_scope(ws);
        if (num_layers > 0u && exl3_multi_shape && qkv_exl3_ok(st.layers[0])) {
            auto carry_res = ws.alloc_bytes(exl3_plane_bytes * 4u);
            if (carry_res.ok()) {
                uint8_t* base = carry_res.value();
                for (std::uint32_t p = 0u; p < 4u; ++p) {
                    carried_qkv_codes[p] = reinterpret_cast<int8_t*>(base + p * exl3_plane_bytes);
                    carried_qkv_scales[p] = reinterpret_cast<float*>(
                        base + p * exl3_plane_bytes + exl3_codes_bytes);
                }
            }
        }
        const std::size_t combine_bytes = static_cast<std::size_t>(rows) * h *
            (reduce_dtype == RT::ValueDType::F32 ? sizeof(float) : sizeof(bf16_t));
        MuseKvBankStepView kv_bank_view{};
        int kv_bank_dev = 0;
        if (!body_capturing && ctx.num_requests == 1u && global_muse_kv_bank().mount_active()) {
            (void)hipGetDevice(&kv_bank_dev);
            const Status bst = global_muse_kv_bank().prepare_step_view(
                ctx, kv_bank_dev, true, stream, kv_bank_view);
            if (!bst.ok()) return bst;
        }
        for (std::uint32_t i = 0u; i < num_layers; ++i) {
            const auto& l = st.layers[i];
            DirectWorkspace::Scope layer_scope(ws);

            auto ar_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            if (!ar_res.ok()) return ar_res.status();
            bf16_t* ar = ar_res.value();
            void* o_out_shared = nullptr;
            if (reduce_dtype == RT::ValueDType::F32) {
                auto o_f32_res = ws.alloc<float>(static_cast<std::uint64_t>(rows) * h);
                if (!o_f32_res.ok()) return o_f32_res.status();
                o_out_shared = o_f32_res.value();
            } else {
                auto o_bf16_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
                if (!o_bf16_res.ok()) return o_bf16_res.status();
                o_out_shared = o_bf16_res.value();
            }
            const bool fuse_gu_this_layer =
                reduce_dtype == RT::ValueDType::BF16 && carried_qkv_codes[0] != nullptr && gu_exl3_ok(l);

            {
                DirectWorkspace::Scope attn_scope(ws);
                auto qraw_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
                auto kraw_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
                auto v_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
                auto gate_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
                auto q_ready_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
                auto k_ready_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
                auto context_res = ws.alloc<float>(static_cast<std::uint64_t>(rows) * q);
                if (!qraw_res.ok()) return qraw_res.status();
                if (!kraw_res.ok()) return kraw_res.status();
                if (!v_res.ok()) return v_res.status();
                if (!gate_res.ok()) return gate_res.status();
                if (!q_ready_res.ok()) return q_ready_res.status();
                if (!k_ready_res.ok()) return k_ready_res.status();
                if (!context_res.ok()) return context_res.status();

                bf16_t* qraw = qraw_res.value();
                bf16_t* kraw = kraw_res.value();
                bf16_t* v = v_res.value();
                bf16_t* attn_gate = gate_res.value();
                bf16_t* q_ready = q_ready_res.value();
                bf16_t* k_ready = k_ready_res.value();
                float* context = context_res.value();
                void* o_out = o_out_shared;

                Status s = Status::make_ok();
                const auto& qw = ctx.weights[l.q_proj];
                const auto& kw = ctx.weights[l.k_proj];
                const auto& vw = ctx.weights[l.v_proj];
                const auto& agw = ctx.weights[l.attn_gate_proj];

                if (next_qkv_ready) {
                    next_qkv_ready = false;
                    s = direct_exl3_rb32_gemm_prequantized(
                        qw, carried_qkv_codes[0], carried_qkv_scales[0], h, exl3_scale_stride_bytes,
                        qraw, q, rows, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        kw, carried_qkv_codes[1], carried_qkv_scales[1], h, exl3_scale_stride_bytes,
                        kraw, kv, rows, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        vw, carried_qkv_codes[2], carried_qkv_scales[2], h, exl3_scale_stride_bytes,
                        v, kv, rows, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        agw, carried_qkv_codes[3], carried_qkv_scales[3], h, exl3_scale_stride_bytes,
                        attn_gate, q, rows, ctx, stream);
                    if (!s.ok()) return s;
                } else if (carried_qkv_codes[0] != nullptr && qkv_exl3_ok(l)) {
                    const RT::WeightSlot* qkv_ws[4] = {&qw, &kw, &vw, &agw};
                    s = direct_exl3_norm_rotate_multi(
                        token_hidden, h, nullptr, 0u, nullptr, 0u,
                        static_cast<const bf16_t*>(ctx.host_parameters[l.input_layernorm].device_ptr),
                        st.rms_norm_eps, qkv_ws, carried_qkv_codes, carried_qkv_scales, 4u,
                        rows, h, h, exl3_scale_stride_bytes, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        qw, carried_qkv_codes[0], carried_qkv_scales[0], h, exl3_scale_stride_bytes,
                        qraw, q, rows, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        kw, carried_qkv_codes[1], carried_qkv_scales[1], h, exl3_scale_stride_bytes,
                        kraw, kv, rows, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        vw, carried_qkv_codes[2], carried_qkv_scales[2], h, exl3_scale_stride_bytes,
                        v, kv, rows, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        agw, carried_qkv_codes[3], carried_qkv_scales[3], h, exl3_scale_stride_bytes,
                        attn_gate, q, rows, ctx, stream);
                    if (!s.ok()) return s;
                } else {
                    DirectWorkspace::Scope qkv_scope(ws);
                    auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
                    if (!norm_res.ok()) return norm_res.status();
                    bf16_t* norm_buf = norm_res.value();
                    s = direct_rmsnorm(
                        token_hidden, kernel::RmsNormDataType::BF16,
                        ctx.host_parameters[l.input_layernorm].device_ptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                        norm_buf, kernel::RmsNormDataType::BF16,
                        rows, h, h, h, h, st.rms_norm_eps, stream);
                    if (!s.ok()) return s;

                    const DirectExl3GroupTarget qkv_targets[4] = {
                        {&qw, qraw, q},
                        {&kw, kraw, kv},
                        {&vw, v, kv},
                        {&agw, attn_gate, q},
                    };
                    auto qkv_grp = direct_exl3_grouped_projections(
                        norm_buf, h, rows, 4u, qkv_targets, ctx, stream);
                    if (!qkv_grp.ok()) return qkv_grp.status();
                    if (!qkv_grp.value()) {
                        DirectLinearOptions qkv_opts{};
                        const std::uint64_t qkv_qbytes = direct_activation_quant_workspace_bytes(qw, rows);
                        if (qkv_qbytes > 0u) {
                            auto qws = ws.alloc_bytes(qkv_qbytes);
                            if (!qws.ok()) return qws.status();
                            qkv_opts.act_quant_workspace = qws.value();
                            qkv_opts.act_quant_max_rows = rows;
                            s = direct_quantize_activation_for_weight(qw, norm_buf, h, qws.value(), rows, rows, stream);
                            if (!s.ok()) return s;
                            qkv_opts.act_quant_prequantized = true;
                        }
                        s = direct_linear(qw, norm_buf, h, qraw, RT::ValueDType::BF16, q, rows, ctx, stream, qkv_opts);
                        if (!s.ok()) return s;
                        s = direct_linear(kw, norm_buf, h, kraw, RT::ValueDType::BF16, kv, rows, ctx, stream, qkv_opts);
                        if (!s.ok()) return s;
                        s = direct_linear(vw, norm_buf, h, v, RT::ValueDType::BF16, kv, rows, ctx, stream, qkv_opts);
                        if (!s.ok()) return s;
                        s = direct_linear(agw, norm_buf, h, attn_gate, RT::ValueDType::BF16, q, rows, ctx, stream, qkv_opts);
                        if (!s.ok()) return s;
                    }
                }

                if (d == 128u && ctx.mrope_pos_3d == nullptr) {
                    s = direct_weightless_qk_norm_rope_d128(
                        qraw, q, q_ready, q, st.num_attention_heads,
                        kraw, kv, k_ready, kv, st.num_key_value_heads,
                        rows, st.rms_norm_eps, l.apply_rope, l.rope_theta, 1.0f,
                        l.rope_table_index, ctx, stream);
                    if (!s.ok()) return s;
                } else if (l.apply_rope) {
                    DirectWorkspace::Scope qk_scope(ws);
                    auto qn_res = ws.alloc<float>(static_cast<std::uint64_t>(rows) * q);
                    auto kn_res = ws.alloc<float>(static_cast<std::uint64_t>(rows) * kv);
                    if (!qn_res.ok()) return qn_res.status();
                    if (!kn_res.ok()) return kn_res.status();
                    s = direct_rmsnorm(
                        qraw, kernel::RmsNormDataType::BF16, nullptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::NONE, kernel::RmsNormWeightMode::ONE_PLUS,
                        qn_res.value(), kernel::RmsNormDataType::F32,
                        rows, q, d, q, q, st.rms_norm_eps, stream);
                    if (!s.ok()) return s;
                    s = direct_rmsnorm(
                        kraw, kernel::RmsNormDataType::BF16, nullptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::NONE, kernel::RmsNormWeightMode::ONE_PLUS,
                        kn_res.value(), kernel::RmsNormDataType::F32,
                        rows, kv, d, kv, kv, st.rms_norm_eps, stream);
                    if (!s.ok()) return s;
                    s = direct_rope(qn_res.value(), RT::ValueDType::F32, q, q_ready, q, rows, q, d, d,
                                    l.rope_theta, 1.0f, l.rope_table_index, false, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_rope(kn_res.value(), RT::ValueDType::F32, kv, k_ready, kv, rows, kv, d, d,
                                    l.rope_theta, 1.0f, l.rope_table_index, false, ctx, stream);
                    if (!s.ok()) return s;
                } else {
                    s = direct_rmsnorm(
                        qraw, kernel::RmsNormDataType::BF16, nullptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::NONE, kernel::RmsNormWeightMode::ONE_PLUS,
                        q_ready, kernel::RmsNormDataType::BF16,
                        rows, q, d, q, q, st.rms_norm_eps, stream);
                    if (!s.ok()) return s;
                    s = direct_rmsnorm(
                        kraw, kernel::RmsNormDataType::BF16, nullptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::NONE, kernel::RmsNormWeightMode::ONE_PLUS,
                        k_ready, kernel::RmsNormDataType::BF16,
                        rows, kv, d, kv, kv, st.rms_norm_eps, stream);
                    if (!s.ok()) return s;
                }

                const bool use_swa_ring = st.uses_swa_ring && l.swa_layer_index != UINT32_MAX;
                if (use_swa_ring) {
                    ScopedSwaKvView swa_guard(ctx, *swa_view);
                    s = direct_kv_append(l.swa_layer_index, k_ready, kv, v, kv, kv, d, ctx, stream);
                    if (!s.ok()) return s;
                    DirectPagedAttentionRequest attn_req{};
                    attn_req.layer = l.swa_layer_index;
                    attn_req.q = q_ready;
                    attn_req.q_row_stride = q;
                    attn_req.output = context;
                    attn_req.output_dtype = RT::ValueDType::F32;
                    attn_req.output_row_stride = q;
                    attn_req.q_features = q;
                    attn_req.head_dim = d;
                    attn_req.scale = st.sm_scale;
                    attn_req.sliding_window = l.sliding_window;
                    s = direct_paged_attention(attn_req, ctx, stream);
                    if (!s.ok()) return s;
                } else {
                    struct ScopedGlobalBankGuard {
                        HostExecutionContext& c;
                        ::shelf::state::SequenceBlockTableDeviceView saved_bt;
                        const std::uint32_t* saved_pos;
                        std::uint32_t saved_vis;
                        bool active;
                        ScopedGlobalBankGuard(HostExecutionContext& ctx_ref, const MuseKvBankStepView& v) noexcept
                            : c(ctx_ref),
                              saved_bt(ctx_ref.model_state.block_table),
                              saved_pos(ctx_ref.row_positions),
                              saved_vis(ctx_ref.spec.max_visible_tokens),
                              active(v.active) {
                            if (active) {
                                c.model_state.block_table = v.table;
                                c.row_positions = v.shifted_positions;
                                c.spec.max_visible_tokens = saved_vis + v.pos_offset;
                            }
                        }
                        ~ScopedGlobalBankGuard() noexcept {
                            if (active) {
                                c.model_state.block_table = saved_bt;
                                c.row_positions = saved_pos;
                                c.spec.max_visible_tokens = saved_vis;
                            }
                        }
                    } global_bank_guard(ctx, kv_bank_view);

                    const std::uint32_t kv_layer = st.uses_swa_ring ? l.global_layer_index : i;
                    s = direct_kv_append(kv_layer, k_ready, kv, v, kv, kv, d, ctx, stream);
                    if (!s.ok()) return s;

                    if (!body_capturing && l.global_layer_index != UINT32_MAX &&
                        global_muse_qsa_sidecar().fast_active()) {
                        int dev_id = 0;
                        (void)hipGetDevice(&dev_id);
                        const std::uint32_t max_seq =
                            std::max<std::uint32_t>(1u, ctx.model_state.block_table.max_sequences);
                        const std::uint32_t max_seq_len =
                            std::max<std::uint32_t>(4096u, ctx.model_state.block_table.block_table_stride * 16u);
                        s = global_muse_qsa_sidecar().ensure_device_ready(dev_id, max_seq, max_seq_len);
                        if (!s.ok()) return s;
                        s = global_muse_qsa_sidecar().update_prefill_k_cache(
                            l.global_layer_index,
                            token_hidden,
                            static_cast<const bf16_t*>(ctx.host_parameters[l.input_layernorm].device_ptr),
                            st.rms_norm_eps,
                            ctx,
                            stream);
                        if (!s.ok()) return s;
                    }

                    if (!body_capturing && (!tp_on || ctx.tp_rank == 0u) && l.global_layer_index != UINT32_MAX &&
                        muse_qsa_teacher_dump_enabled()) {
                        s = maybe_dump_muse_qsa_teacher_layer(
                            l.global_layer_index, kv_layer,
                            token_hidden,
                            static_cast<const bf16_t*>(ctx.host_parameters[l.input_layernorm].device_ptr),
                            st.rms_norm_eps,
                            q_ready, q, h,
                            st.num_attention_heads, st.num_key_value_heads, d,
                            st.sm_scale, ctx, stream);
                        if (!s.ok()) return s;
                    }

                    if (sparse_active && l.global_layer_index != UINT32_MAX &&
                        st.sparse_state.initialized()) {
                        s = launch_muse_sparse_metadata_update(
                            st.sparse_state, l.global_layer_index,
                            k_ready, kv, st.num_key_value_heads, d, ctx, stream);
                        if (!s.ok()) return s;
                    }

                    bool sparse_prefill_done = false;
                    if (!body_capturing && l.global_layer_index != UINT32_MAX &&
                        global_muse_qsa_sidecar().fast_active()) {
                        s = global_muse_qsa_sidecar().try_sparse_prefill(
                            kv_layer, l.global_layer_index,
                            q_ready, q, context, q,
                            st.num_attention_heads, st.num_key_value_heads, d,
                            st.sm_scale, ctx, stream, sparse_prefill_done);
                        if (!s.ok()) return s;
                    }
                    if (!sparse_prefill_done && sparse_active &&
                        l.global_layer_index != UINT32_MAX && st.sparse_state.initialized()) {
                        s = try_muse_glimmer_sparse_prefill(
                            st.sparse_state, sparse_cfg, kv_layer, l.global_layer_index,
                            q_ready, q, context, q,
                            st.num_attention_heads, st.num_key_value_heads, d,
                            st.sm_scale, ctx, stream, sparse_prefill_done);
                        if (!s.ok()) return s;
                    }

                    if (!sparse_prefill_done) {
                        DirectPagedAttentionRequest attn_req{};
                        attn_req.layer = kv_layer;
                        attn_req.q = q_ready;
                        attn_req.q_row_stride = q;
                        attn_req.output = context;
                        attn_req.output_dtype = RT::ValueDType::F32;
                        attn_req.output_row_stride = q;
                        attn_req.q_features = q;
                        attn_req.head_dim = d;
                        attn_req.scale = st.sm_scale;
                        attn_req.sliding_window = l.sliding_window;
                        s = direct_paged_attention(attn_req, ctx, stream);
                        if (!s.ok()) return s;
                    }
                }

                const auto& ow = ctx.weights[l.o_proj];
                DirectLinearOptions o_opts{};
                if (tp_on && rows <= 64u) {
                    s = tp->arm_peer_write(combine_bytes, stream);
                    if (!s.ok()) return s;
                    o_opts.output_slot = kDirectTpPeerSlot;
                }
                const bool fuse_o_attn =
                    !ctx.tp_peer_armed &&
                    ow.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
                    (q % 128u) == 0u;
                if (fuse_o_attn) {
                    ::shelf::kernel::Exl3AttnProducer attn_prod{};
                    attn_prod.input = context;
                    attn_prod.input_stride = q;
                    attn_prod.gate = attn_gate;
                    attn_prod.gate_stride = q;
                    o_opts.exl3_attn = &attn_prod;
                    s = direct_linear(ow, attn_gate, q, o_out, reduce_dtype, h, rows, ctx, stream, o_opts);
                    if (!s.ok()) return s;
                } else {
                    DirectWorkspace::Scope o_scope(ws);
                    auto gate_sig_res = ws.alloc<float>(static_cast<std::uint64_t>(rows) * q);
                    auto gated_ctx_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
                    if (!gate_sig_res.ok()) return gate_sig_res.status();
                    if (!gated_ctx_res.ok()) return gated_ctx_res.status();
                    float* gate_sig = gate_sig_res.value();
                    bf16_t* gated_ctx = gated_ctx_res.value();
                    s = direct_sigmoid_bf16_to_f32(attn_gate, q, gate_sig, q, rows, q, stream);
                    if (!s.ok()) return s;
                    s = direct_mul_f32_to_bf16(context, q, gate_sig, q, gated_ctx, q, rows, q, stream);
                    if (!s.ok()) return s;

                    const std::uint64_t o_qbytes = direct_activation_quant_workspace_bytes(ow, rows);
                    if (o_qbytes > 0u) {
                        auto ows = ws.alloc_bytes(o_qbytes);
                        if (!ows.ok()) return ows.status();
                        o_opts.act_quant_workspace = ows.value();
                        o_opts.act_quant_max_rows = rows;
                    }
                    s = direct_linear(ow, gated_ctx, q, o_out, reduce_dtype, h, rows, ctx, stream, o_opts);
                    if (!s.ok()) return s;
                }
                if (tp_on) {
                    s = tp->combine_hidden_sum(o_out, rows, h, h, reduce_dtype, stream);
                    if (!s.ok()) return s;
                }
                if (!fuse_gu_this_layer) {
                    DirectWorkspace::Scope post_scope(ws);
                    auto post_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
                    if (!post_res.ok()) return post_res.status();
                    s = direct_rmsnorm(
                        o_out, reduce_norm_dtype,
                        ctx.host_parameters[l.post_attention_layernorm].device_ptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                        post_res.value(), kernel::RmsNormDataType::BF16,
                        rows, h, h, h, h, st.post_norm_eps, stream);
                    if (!s.ok()) return s;
                    s = direct_residual_add_bf16(token_hidden, h, post_res.value(), h, ar, h, rows, h, stream);
                    if (!s.ok()) return s;
                }
            }

            {
                DirectWorkspace::Scope mlp_scope(ws);
                auto gate_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
                auto up_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
                if (!gate_res.ok()) return gate_res.status();
                if (!up_res.ok()) return up_res.status();

                bf16_t* mlp_gate = gate_res.value();
                bf16_t* mlp_up = up_res.value();
                void* mlp_down = nullptr;
                if (reduce_dtype == RT::ValueDType::F32) {
                    auto down_res = ws.alloc<float>(static_cast<std::uint64_t>(rows) * h);
                    if (!down_res.ok()) return down_res.status();
                    mlp_down = down_res.value();
                } else {
                    auto down_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
                    if (!down_res.ok()) return down_res.status();
                    mlp_down = down_res.value();
                }

                const auto& gw = ctx.weights[l.mlp_gate_proj];
                const auto& uw = ctx.weights[l.mlp_up_proj];
                Status s = Status::make_ok();

                if (fuse_gu_this_layer) {
                    const RT::WeightSlot* gu_ws[2] = {&gw, &uw};
                    s = direct_exl3_post_norm_res_pre_norm_rotate_multi(
                        token_hidden, h, static_cast<const bf16_t*>(o_out_shared), h, ar, h,
                        static_cast<const bf16_t*>(ctx.host_parameters[l.post_attention_layernorm].device_ptr),
                        st.post_norm_eps,
                        static_cast<const bf16_t*>(ctx.host_parameters[l.pre_feedforward_layernorm].device_ptr),
                        st.rms_norm_eps, gu_ws, carried_qkv_codes, carried_qkv_scales, 2u,
                        rows, h, h, exl3_scale_stride_bytes, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        gw, carried_qkv_codes[0], carried_qkv_scales[0], h, exl3_scale_stride_bytes,
                        mlp_gate, f, rows, ctx, stream);
                    if (!s.ok()) return s;
                    s = direct_exl3_rb32_gemm_prequantized(
                        uw, carried_qkv_codes[1], carried_qkv_scales[1], h, exl3_scale_stride_bytes,
                        mlp_up, f, rows, ctx, stream);
                    if (!s.ok()) return s;
                } else {
                    DirectWorkspace::Scope gu_scope(ws);
                    auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
                    if (!norm_res.ok()) return norm_res.status();
                    bf16_t* norm_buf = norm_res.value();
                    s = direct_rmsnorm(
                        ar, kernel::RmsNormDataType::BF16,
                        ctx.host_parameters[l.pre_feedforward_layernorm].device_ptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                        norm_buf, kernel::RmsNormDataType::BF16,
                        rows, h, h, h, h, st.rms_norm_eps, stream);
                    if (!s.ok()) return s;

                    const DirectExl3GroupTarget gu_targets[2] = {
                        {&gw, mlp_gate, f},
                        {&uw, mlp_up, f},
                    };
                    auto gu_grp = direct_exl3_grouped_projections(
                        norm_buf, h, rows, 2u, gu_targets, ctx, stream);
                    if (!gu_grp.ok()) return gu_grp.status();
                    if (!gu_grp.value()) {
                        DirectLinearOptions gu_opts{};
                        const std::uint64_t gu_qbytes = direct_activation_quant_workspace_bytes(gw, rows);
                        if (gu_qbytes > 0u) {
                            auto gws = ws.alloc_bytes(gu_qbytes);
                            if (!gws.ok()) return gws.status();
                            gu_opts.act_quant_workspace = gws.value();
                            gu_opts.act_quant_max_rows = rows;
                            s = direct_quantize_activation_for_weight(gw, norm_buf, h, gws.value(), rows, rows, stream);
                            if (!s.ok()) return s;
                            gu_opts.act_quant_prequantized = true;
                        }
                        s = direct_linear(gw, norm_buf, h, mlp_gate, RT::ValueDType::BF16, f, rows, ctx, stream, gu_opts);
                        if (!s.ok()) return s;
                        s = direct_linear(uw, norm_buf, h, mlp_up, RT::ValueDType::BF16, f, rows, ctx, stream, gu_opts);
                        if (!s.ok()) return s;
                    }
                }

                const auto& dw = ctx.weights[l.mlp_down_proj];
                DirectLinearOptions d_opts{};
                if (tp_on && rows <= 64u) {
                    s = tp->arm_peer_write(combine_bytes, stream);
                    if (!s.ok()) return s;
                    d_opts.output_slot = kDirectTpPeerSlot;
                }
                const bool fuse_down_swiglu =
                    !ctx.tp_peer_armed &&
                    dw.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
                    (f % 128u) == 0u;
                if (fuse_down_swiglu) {
                    ::shelf::kernel::Exl3SwigluProducer swiglu_prod{};
                    swiglu_prod.gate = mlp_gate;
                    swiglu_prod.gate_stride = f;
                    swiglu_prod.up = mlp_up;
                    swiglu_prod.up_stride = f;
                    swiglu_prod.intermediate = false;
                    d_opts.exl3_swiglu = &swiglu_prod;
                    s = direct_linear(dw, mlp_gate, f, mlp_down, reduce_dtype, h, rows, ctx, stream, d_opts);
                    if (!s.ok()) return s;
                } else {
                    DirectWorkspace::Scope down_scope(ws);
                    auto prod_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
                    if (!prod_res.ok()) return prod_res.status();
                    bf16_t* mlp_prod = prod_res.value();
                    s = direct_swiglu_bf16(mlp_gate, f, mlp_up, f, mlp_prod, f, rows, f, stream, false);
                    if (!s.ok()) return s;

                    const std::uint64_t d_qbytes = direct_activation_quant_workspace_bytes(dw, rows);
                    if (d_qbytes > 0u) {
                        auto dws = ws.alloc_bytes(d_qbytes);
                        if (!dws.ok()) return dws.status();
                        d_opts.act_quant_workspace = dws.value();
                        d_opts.act_quant_max_rows = rows;
                    }
                    s = direct_linear(dw, mlp_prod, f, mlp_down, reduce_dtype, h, rows, ctx, stream, d_opts);
                    if (!s.ok()) return s;
                }
                if (tp_on) {
                    s = tp->combine_hidden_sum(mlp_down, rows, h, h, reduce_dtype, stream);
                    if (!s.ok()) return s;
                }

                int l2_dev_id = 0;
                SidecarV6AppliedParams l2_sp{};
                bool l2_apply_here = false;
                if (num_layers >= 4u && i + 4u >= num_layers && global_muse_sidecar_v6().fast_active()) {
                    (void)hipGetDevice(&l2_dev_id);
                    l2_sp = global_muse_sidecar_v6().resolve_step_params(l2_dev_id);
                    l2_apply_here = (l2_sp.sleep_lora_a != nullptr && l2_sp.sleep_lora_b != nullptr &&
                                     l2_sp.sleep_lora_rank > 0u && l2_sp.sleep_lora_slots >= 8u &&
                                     l2_sp.sleep_lora_scale != 0.0f);
                }
                const bool shallow_apply_here =
                    (i <= 3u && !ctx.capturing_graph && ctx.num_requests <= 1u &&
                     ctx.external_input_count >= 1u && ctx.external_inputs[0] != nullptr &&
                     ctx.row_positions != nullptr &&
                     global_muse_franken_ple().shallow_ple_active() &&
                     global_muse_franken_ple().shallow_ple_inject_layer() == i);

                if (!l2_apply_here && !shallow_apply_here && reduce_dtype == RT::ValueDType::BF16 &&
                    i + 1u < num_layers && carried_qkv_codes[0] != nullptr && qkv_exl3_ok(st.layers[i + 1u])) {
                    const auto& nl = st.layers[i + 1u];
                    const RT::WeightSlot* nqkv_ws[4] = {
                        &ctx.weights[nl.q_proj], &ctx.weights[nl.k_proj],
                        &ctx.weights[nl.v_proj], &ctx.weights[nl.attn_gate_proj]};
                    s = direct_exl3_post_norm_res_pre_norm_rotate_multi(
                        ar, h, static_cast<const bf16_t*>(mlp_down), h, token_hidden, h,
                        static_cast<const bf16_t*>(ctx.host_parameters[l.post_feedforward_layernorm].device_ptr),
                        st.post_norm_eps,
                        static_cast<const bf16_t*>(ctx.host_parameters[nl.input_layernorm].device_ptr),
                        st.rms_norm_eps, nqkv_ws, carried_qkv_codes, carried_qkv_scales, 4u,
                        rows, h, h, exl3_scale_stride_bytes, ctx, stream);
                    if (!s.ok()) return s;
                    next_qkv_ready = true;
                } else {
                    DirectWorkspace::Scope post_scope(ws);
                    auto post_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
                    if (!post_res.ok()) return post_res.status();
                    s = direct_rmsnorm(
                        mlp_down, reduce_norm_dtype,
                        ctx.host_parameters[l.post_feedforward_layernorm].device_ptr, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                        post_res.value(), kernel::RmsNormDataType::BF16,
                        rows, h, h, h, h, st.post_norm_eps, stream);
                    if (!s.ok()) return s;
                    s = direct_residual_add_bf16(ar, h, post_res.value(), h, token_hidden, h, rows, h, stream);
                    if (!s.ok()) return s;
                }
                if (l2_apply_here && rows > 0u) {
                    const std::uint32_t sp = i - (num_layers - 4u);
                    const std::size_t slot_elems = static_cast<std::size_t>(l2_sp.sleep_lora_rank) * h;
                    const bf16_t* sg = l2_sp.sleep_lora_a + static_cast<std::size_t>(sp * 2u) * slot_elems;
                    const bf16_t* su = l2_sp.sleep_lora_a + static_cast<std::size_t>(sp * 2u + 1u) * slot_elems;
                    const bf16_t* sd = l2_sp.sleep_lora_b + static_cast<std::size_t>(sp * 2u) * slot_elems;
                    muse_direct_l2_swiglu_lora_kernel<<<dim3(rows), dim3(256u), 0u, stream>>>(
                        token_hidden, sg, su, sd, h, l2_sp.sleep_lora_rank, l2_sp.sleep_lora_scale);
                    const hipError_t l2e = hipGetLastError();
                    if (l2e != hipSuccess) {
                        return Status::hip_error("muse_glimmer l2 swiglu lora", hipGetErrorString(l2e), __FILE__, __LINE__);
                    }
                }
                if (shallow_apply_here && rows > 0u) {
                    int sh_dev = 0;
                    (void)hipGetDevice(&sh_dev);
                    s = global_muse_franken_ple().apply_shallow_ple_direct(
                        token_hidden,
                        rows,
                        sh_dev,
                        static_cast<const std::int32_t*>(ctx.external_inputs[0]),
                        ctx.row_positions,
                        ctx.num_requests,
                        stream);
                    if (!s.ok()) return s;
                }
            }

            if (!ctx.skip_target_taps) {
                for (std::size_t t = 0u; t < st.hidden_taps.size(); ++t) {
                    if (st.hidden_taps[t] == i && rows > 0u) {
                        void* tap_dst = ctx.external_outputs[4u + t];
                        if (tap_dst == nullptr) {
                            return Status::invalid_state("muse_glimmer direct: null hidden tap buffer",
                                                         __FILE__, __LINE__);
                        }
                        const hipError_t cerr = hipMemcpyAsync(
                            tap_dst, token_hidden,
                            static_cast<std::size_t>(rows) * h * sizeof(bf16_t),
                            hipMemcpyDeviceToDevice, stream);
                        if (cerr != hipSuccess) {
                            return Status::hip_error("muse_glimmer hidden tap copy",
                                                     hipGetErrorString(cerr), __FILE__, __LINE__);
                        }
                    }
                }
            }
        }
    }

    if (!body_capturing && global_muse_kv_bank().capture_armed()) {
        int cap_dev = 0;
        (void)hipGetDevice(&cap_dev);
        const Status cst = global_muse_kv_bank().maybe_capture_prefill(ctx, cap_dev, stream);
        if (!cst.ok()) return cst;
    }

    return run_muse_glimmer_direct_tail(st, ws, token_hidden, ctx, stream, tp);
}

void muse_glimmer_direct_disable_vocab_parallel_lm_head(
    void* model_state, std::uint32_t local_vocab) noexcept {
    if (model_state == nullptr) return;
    auto* st = static_cast<DirectModelState*>(model_state);
    st->vocab_parallel_lm_head = false;
    st->out_vocab = local_vocab;
    st->lm_local_cols = local_vocab;
    st->lm_head_rows = local_vocab;
    st->lm_vocab_offset = 0u;
    st->tp_barriers = st->tp_size > 1u ? (2u * static_cast<std::uint32_t>(st->layers.size())) : 0u;
}

Status run_muse_glimmer_direct(
    void* model_state,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* st = static_cast<const DirectModelState*>(model_state);
    if (st == nullptr) {
        return Status::invalid_state("muse_glimmer direct: null state", __FILE__, __LINE__);
    }
    return run_muse_glimmer_body(*st, ctx, nullptr, stream);
}

Status run_muse_glimmer_tp_direct(
    void* model_state,
    HostExecutionContext& ctx,
    hipStream_t stream,
    RT::TpBarrierHook* tp_barrier,
    int tp_rank) {
    const auto* st = static_cast<const DirectModelState*>(model_state);
    if (st == nullptr) {
        return Status::invalid_state("muse_glimmer tp direct: null state", __FILE__, __LINE__);
    }
    std::uint32_t attn_sig = 0u;
    const bool use_prefill = ctx.role == RT::ExecutionRole::Prefill;
    if (!muse_glimmer_attention_plan_sig(model_state, ctx, use_prefill, attn_sig)) {
        attn_sig = UINT32_MAX;
    }
    const std::uint32_t mo = ctx.actual_outputs != 0u ? ctx.actual_outputs : 1u;
    std::uint64_t max_bytes = static_cast<std::uint64_t>(ctx.actual_rows) * st->hidden_size *
        (st->tp_combine_f32 ? sizeof(float) : sizeof(bf16_t));
    if (st->vocab_parallel_lm_head &&
        !(tp_barrier != nullptr && tp_barrier->supports_argmax_reduce() &&
          direct_tp_greedy_argmax_allowed(ctx))) {
        const std::uint64_t vbytes =
            static_cast<std::uint64_t>(mo) * st->out_vocab * sizeof(float);
        if (vbytes > max_bytes) max_bytes = vbytes;
    }
    auto body = [](void* ptr, DirectTpSession& session, hipStream_t s) -> Status {
        return run_muse_glimmer_body(*static_cast<const DirectModelState*>(ptr), session.ctx, &session, s);
    };
    return direct_tp_execute(
        ctx, tp_barrier, tp_rank, st->out_vocab, st->tp_barriers, max_bytes, attn_sig, stream,
        body, const_cast<DirectModelState*>(st));
}

}

Status run_muse_glimmer_direct_tail(
    const DirectModelState& st,
    execution::DirectWorkspace& ws,
    const bf16_t* token_hidden,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    execution::DirectTpSession* tp) {
    using namespace ::shelf::execution;
    namespace RT = ::shelf::runtime;
    const std::uint32_t mo = ctx.actual_outputs;
    int ple_dev_id = 0;
    hipStreamCaptureStatus ple_cap = hipStreamCaptureStatusNone;
    const bool ple_capturing =
        ctx.capturing_graph ||
        (stream != nullptr && hipStreamIsCapturing(stream, &ple_cap) == hipSuccess &&
         ple_cap != hipStreamCaptureStatusNone);
    const bool ple_active =
        !ple_capturing && global_muse_franken_ple().fast_active();
    std::vector<std::uint32_t> ple_out_slots;
    if (ple_active && ctx.actual_rows > 0u && ctx.row_positions != nullptr &&
        ctx.external_input_count >= 1u && ctx.external_inputs[0] != nullptr) {
        (void)hipGetDevice(&ple_dev_id);
        if (!global_muse_franken_ple().has_prepared_step(ple_dev_id)) {
            const auto* tok_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
            std::vector<std::int32_t> h_toks(ctx.actual_rows, 0);
            std::vector<std::uint32_t> h_pos(ctx.actual_rows, 0u);
            std::vector<std::uint32_t> h_slots(ctx.actual_rows, 0u);
            const bool has_slots = (ctx.row_sequence_slots != nullptr);
            const bool has_tree =
                (ctx.num_requests <= 1u &&
                 ctx.spec.tree_anc_offsets != nullptr && ctx.spec.tree_anc_positions != nullptr &&
                 ctx.rope_positions != nullptr && ctx.actual_rows > 1u);
            std::vector<std::uint32_t> h_rope;
            if (has_tree) h_rope.resize(ctx.actual_rows, 0u);
            const bool copy_out_rows =
                (mo > 0u && ctx.num_requests > 1u &&
                 ctx.batch_context != nullptr && ctx.batch_context->output_rows != nullptr);
            std::vector<std::uint32_t> h_out_rows;
            if (copy_out_rows) h_out_rows.resize(mo, 0u);
            if (hipMemcpyAsync(h_toks.data(), tok_ids, ctx.actual_rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                hipMemcpyAsync(h_pos.data(), ctx.row_positions, ctx.actual_rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                (!has_slots || hipMemcpyAsync(h_slots.data(), ctx.row_sequence_slots, ctx.actual_rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) == hipSuccess) &&
                (!has_tree || hipMemcpyAsync(h_rope.data(), ctx.rope_positions, ctx.actual_rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) == hipSuccess) &&
                (!copy_out_rows || hipMemcpyAsync(h_out_rows.data(), ctx.batch_context->output_rows, mo * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) == hipSuccess) &&
                hipStreamSynchronize(stream) == hipSuccess) {
                if (has_tree) {
                    const std::uint32_t sync_rows =
                        FrankenPleRuntime::primary_chain_rows(h_rope.data(), ctx.actual_rows, true);
                    global_muse_franken_ple().sync_tokens_for_step(
                        ple_dev_id, h_toks.data(), sync_rows, h_pos[0], h_slots[0]);
                } else if (ctx.num_requests <= 1u) {
                    global_muse_franken_ple().sync_tokens_for_step(
                        ple_dev_id, h_toks.data(), ctx.actual_rows, h_pos[0], h_slots[0]);
                } else {
                    global_muse_franken_ple().sync_tokens_for_batch(
                        ple_dev_id, h_toks.data(), h_slots.data(), h_pos.data(), ctx.actual_rows);
                }
                if (mo > 0u) {
                    ple_out_slots.resize(mo, h_slots[0]);
                    if (copy_out_rows) {
                        for (std::uint32_t oi = 0u; oi < mo; ++oi) {
                            const std::uint32_t ri = h_out_rows[oi];
                            ple_out_slots[oi] = (ri < ctx.actual_rows) ? h_slots[ri] : h_slots[0];
                        }
                    } else if (ctx.num_requests > 1u && mo <= ctx.actual_rows) {
                        for (std::uint32_t oi = 0u; oi < mo; ++oi) {
                            ple_out_slots[oi] = h_slots[ctx.actual_rows - mo + oi];
                        }
                    }
                }
            }
        }
    }
    if (mo == 0u) return Status::make_ok();
    auto* selected = static_cast<bf16_t*>(ctx.external_outputs[0]);
    auto* logits = static_cast<float*>(ctx.external_outputs[1]);
    auto* sampled = static_cast<std::int32_t*>(ctx.external_outputs[2]);
    if (selected == nullptr || logits == nullptr || sampled == nullptr) {
        return Status::invalid_state("muse_glimmer tail: missing output buffers", __FILE__, __LINE__);
    }

    const bool tp_on = tp != nullptr && tp->active();
    const std::uint32_t h = st.hidden_size;
    DirectWorkspace::Scope tail_scope(ws);
    auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(mo) * h);
    if (!norm_res.ok()) return norm_res.status();
    bf16_t* normalized = norm_res.value();

    Status s = direct_output_gather(token_hidden, h, selected, h, h, RT::ValueDType::BF16, ctx, stream);
    if (!s.ok()) return s;
    if (ple_active) {
        const auto snap = global_muse_sidecar_v6().snapshot();
        const bool abst = (snap.last_action == SidecarV6AutonomousAction::FlagAbstain) ||
                          (snap.scores.abstain >= 0.85f);
        s = global_muse_franken_ple().apply_readout_injection(
            selected, mo, abst, ple_dev_id, stream, mo,
            ple_out_slots.empty() ? nullptr : ple_out_slots.data(),
            ctx.num_requests);
        if (!s.ok()) return s;
    }
    s = direct_rmsnorm(
        selected, kernel::RmsNormDataType::BF16,
        ctx.host_parameters[st.final_norm_param].device_ptr, kernel::RmsNormDataType::BF16,
        kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::DIRECT,
        normalized, kernel::RmsNormDataType::BF16,
        mo, h, h, h, h, st.rms_norm_eps, stream);
    if (!s.ok()) return s;

    if (tp_on && st.vocab_parallel_lm_head) {
        s = tp->prepare_vocab_logits(logits, mo, st.out_vocab, st.lm_local_cols, stream);
        if (!s.ok()) return s;
    }

    const auto& lmw = ctx.weights[st.lm_head_weight];
    DirectLinearOptions lm_opts{};
    const std::uint64_t lm_qbytes = direct_activation_quant_workspace_bytes(lmw, mo);
    if (lm_qbytes > 0u) {
        auto lmws = ws.alloc_bytes(lm_qbytes);
        if (!lmws.ok()) return lmws.status();
        lm_opts.act_quant_workspace = lmws.value();
        lm_opts.act_quant_max_rows = mo;
    }

    s = direct_linear(lmw, normalized, h, logits, RT::ValueDType::F32, st.out_vocab, mo, ctx, stream, lm_opts);
    if (!s.ok()) return s;

    const bool needs_scale =
        (st.output_multiplier != 1.0f || st.final_logit_softcapping > 0.0f);
    if (needs_scale) {
        const std::uint32_t col_off = (tp_on && st.vocab_parallel_lm_head) ? st.lm_vocab_offset : 0u;
        const std::uint32_t col_cnt = (tp_on && st.vocab_parallel_lm_head) ? st.lm_local_cols : st.out_vocab;
        s = direct_scale_f32(
            logits + col_off, st.out_vocab, logits + col_off, st.out_vocab,
            mo, col_cnt, st.output_multiplier, st.final_logit_softcapping, stream);
        if (!s.ok()) return s;
    }

    bool sampled_done = false;
    if (tp_on && st.vocab_parallel_lm_head) {
        auto comb = tp->combine_vocab_logits_or_argmax(
            logits, mo, st.out_vocab, st.lm_local_cols, sampled, stream, st.vocab_size);
        if (!comb.ok()) return comb.status();
        sampled_done = comb.value();
    }
    if (!sampled_done) {
        return direct_sampling_f32(logits, st.out_vocab, st.vocab_size, sampled, ctx, stream);
    }
    return Status::make_ok();
}

Result<DirectBuildResult> build_direct_forward(
    const Config& c,
    const ModelWeights& w,
    std::span<const std::uint32_t> hidden_taps,
    std::uint32_t max_batch_rows,
    std::uint32_t max_output_rows,
    const shelf::runtime::TensorParallelContext* tp,
    bool tp_combine_f32) {
    const bool tp_active = tp != nullptr && tp->tp_size > 1u;
    const std::uint32_t local_q_heads =
        tp_active ? tp->local_attention_heads : static_cast<std::uint32_t>(c.num_attention_heads);
    const std::uint32_t local_kv_heads =
        tp_active ? tp->local_key_value_heads : static_cast<std::uint32_t>(c.num_key_value_heads);
    const std::uint32_t local_inter =
        tp_active ? tp->local_intermediate_size : static_cast<std::uint32_t>(c.intermediate_size);
    const bool lm_sharded =
        tp_active && tp->vocab_parallel_lm_head && w.lm_head.partition.has_value() &&
        w.lm_head.partition->axis == 0 && !w.lm_head.partition->global_shape.empty() &&
        !w.lm_head.partition->ranges.empty();
    const std::uint32_t out_vocab = lm_sharded
        ? static_cast<std::uint32_t>(w.lm_head.partition->global_shape[0])
        : w.lm_head.rows;
    const std::uint32_t lm_vocab_offset = lm_sharded
        ? static_cast<std::uint32_t>(w.lm_head.partition->ranges.front().global_offset)
        : 0u;
    if (w.layers.size() != c.num_hidden_layers || c.head_dim == 0 ||
        local_kv_heads == 0 || local_q_heads == 0 ||
        local_q_heads % local_kv_heads != 0 ||
        c.hidden_size == 0 || local_inter == 0 || c.vocab_size == 0 ||
        c.hidden_size > UINT32_MAX || local_inter > UINT32_MAX / 2 ||
        c.vocab_size > UINT32_MAX || out_vocab < c.vocab_size ||
        local_q_heads > UINT32_MAX / c.head_dim ||
        local_kv_heads > UINT32_MAX / c.head_dim ||
        c.is_sliding_layer.size() != c.num_hidden_layers ||
        c.layer_rope_theta.size() != c.num_hidden_layers) {
        return Status::invalid_argument("muse_glimmer: invalid geometry", __FILE__, __LINE__);
    }
    for (std::size_t t = 0u; t < hidden_taps.size(); ++t) {
        if (hidden_taps[t] >= w.layers.size()) {
            return Status::invalid_argument(
                "muse_glimmer: hidden tap layer index out of range", __FILE__, __LINE__);
        }
        for (std::size_t u = 0u; u < t; ++u) {
            if (hidden_taps[u] == hidden_taps[t]) {
                return Status::invalid_argument(
                    "muse_glimmer: duplicate hidden tap layer index", __FILE__, __LINE__);
            }
        }
    }

    auto state = std::make_shared<DirectModelState>();
    state->hidden_size = static_cast<std::uint32_t>(c.hidden_size);
    state->head_dim = static_cast<std::uint32_t>(c.head_dim);
    state->num_attention_heads = local_q_heads;
    state->num_key_value_heads = local_kv_heads;
    state->q_features = state->num_attention_heads * state->head_dim;
    state->kv_features = state->num_key_value_heads * state->head_dim;
    state->intermediate_size = local_inter;
    state->vocab_size = static_cast<std::uint32_t>(c.vocab_size);
    state->lm_head_rows = w.lm_head.rows;
    state->out_vocab = out_vocab;
    state->lm_local_cols = w.lm_head.rows;
    state->lm_vocab_offset = lm_vocab_offset;
    state->vocab_parallel_lm_head = lm_sharded;
    state->tp_combine_f32 = tp_combine_f32;
    state->tp_size = tp_active ? tp->tp_size : 1u;
    state->tp_rank = tp_active ? tp->tp_rank : 0u;
    state->tp_barriers = tp_active
        ? (2u * static_cast<std::uint32_t>(w.layers.size()) + (lm_sharded ? 1u : 0u))
        : 0u;
    state->max_batch_rows = max_batch_rows;
    state->rms_norm_eps = static_cast<float>(c.rms_norm_eps);
    state->post_norm_eps = static_cast<float>(c.post_norm_eps);
    state->sm_scale = static_cast<float>(c.qk_scale_factor / std::sqrt(static_cast<double>(state->head_dim)));
    state->output_multiplier = static_cast<float>(c.output_multiplier);
    state->final_logit_softcapping = static_cast<float>(c.final_logit_softcapping);
    state->hidden_taps.assign(hidden_taps.begin(), hidden_taps.end());

    DirectBuildResult out;
    auto register_rope_theta = [&](double theta) -> std::uint32_t {
        for (std::size_t idx = 0u; idx < out.rope_profiles.size(); ++idx) {
            if (out.rope_profiles[idx].theta == theta) return static_cast<std::uint32_t>(idx);
        }
        RT::EffectiveRopeProfile prof;
        prof.type = RT::EffectiveRopeProfile::Type::Default;
        prof.theta = theta;
        prof.rotary_dim = state->head_dim;
        prof.float32_frequencies = true;
        out.rope_profiles.push_back(prof);
        return static_cast<std::uint32_t>(out.rope_profiles.size() - 1u);
    };
    register_rope_theta(c.rope_theta);

    bool needs_exl3 = false;
    auto add_weight = [&](const shelf::weights::MatrixWeight& m) {
        auto slot = ::shelf::models::make_weight_slot(m);
        if (slot.format == quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        out.weights.push_back(slot);
        return static_cast<std::uint32_t>(out.weights.size() - 1u);
    };
    auto add_param = [&](const gpu::Tensor& t) {
        RT::StaticParameterSlot p{};
        p.device_ptr = t.data();
        p.elements = t.ndim() == 1 ? static_cast<std::uint32_t>(t.dim(0)) : 0u;
        p.dtype = RT::ValueDType::BF16;
        out.parameters.push_back(p);
        return static_cast<std::uint32_t>(out.parameters.size() - 1u);
    };

    state->embed_weight = add_weight(w.embed_tokens);
    state->layers.resize(w.layers.size());
    for (std::size_t i = 0u; i < w.layers.size(); ++i) {
        const auto& l = w.layers[i];
        auto& dst = state->layers[i];
        dst.input_layernorm = add_param(l.input_layernorm);
        dst.q_proj = add_weight(l.q_proj);
        dst.k_proj = add_weight(l.k_proj);
        dst.v_proj = add_weight(l.v_proj);
        dst.attn_gate_proj = add_weight(l.attn_gate_proj);
        dst.o_proj = add_weight(l.o_proj);
        dst.post_attention_layernorm = add_param(l.post_attention_layernorm);
        dst.pre_feedforward_layernorm = add_param(l.pre_feedforward_layernorm);
        dst.mlp_gate_proj = add_weight(l.mlp_gate_proj);
        dst.mlp_up_proj = add_weight(l.mlp_up_proj);
        dst.mlp_down_proj = add_weight(l.mlp_down_proj);
        dst.post_feedforward_layernorm = add_param(l.post_feedforward_layernorm);
        dst.sliding_window = c.is_sliding(i) ? static_cast<std::uint32_t>(c.sliding_window) : 0u;
        if (dst.sliding_window == 0u) {
            dst.global_layer_index = state->num_global_layers++;
            dst.swa_layer_index = UINT32_MAX;
        } else {
            dst.global_layer_index = UINT32_MAX;
            dst.swa_layer_index = state->num_swa_layers++;
        }
        const double theta = c.rope_theta_for(i);
        dst.apply_rope = theta > 0.0;
        dst.rope_theta = static_cast<float>(theta);
        dst.rope_table_index = dst.apply_rope ? register_rope_theta(theta) : 0u;
    }
    state->uses_swa_ring = (state->num_swa_layers > 0u && state->num_global_layers > 0u);
    if (!state->uses_swa_ring) {
        for (auto& l : state->layers) {
            l.swa_layer_index = UINT32_MAX;
        }
    }
    state->final_norm_param = add_param(w.final_norm);
    state->lm_head_weight = add_weight(w.lm_head);
    if (state->vocab_parallel_lm_head) {
        out.weights[state->lm_head_weight].output_col_offset = state->lm_vocab_offset;
        out.weights[state->lm_head_weight].output_col_total = state->out_vocab;
    }
    state->workspace_bytes = compute_workspace_bytes(*state, out.weights, max_batch_rows, max_output_rows);

    out.hooks.run = &run_muse_glimmer_direct;
    out.hooks.run_tp = &run_muse_glimmer_tp_direct;
    out.hooks.attention_plan_sig = &muse_glimmer_attention_plan_sig;
    out.hooks.disable_vocab_parallel_lm_head = &muse_glimmer_direct_disable_vocab_parallel_lm_head;
    out.hooks.plan_spec.workspace_bytes = state->workspace_bytes;
    out.hooks.plan_spec.external_input_count = 1u;
    out.hooks.plan_spec.external_output_count = 4u + static_cast<std::uint32_t>(state->hidden_taps.size());
    out.hooks.plan_spec.logits_width = state->out_vocab;
    out.hooks.plan_spec.needs_exl3_workspace = needs_exl3;
    out.hooks.plan_spec.head_screen_weight_slot = state->lm_head_weight;
    out.hooks.plan_spec.tp_has_vocab_argmax = state->vocab_parallel_lm_head;
    if (tp_active) {
        const std::size_t hidden_combine =
            static_cast<std::size_t>(std::max<std::uint32_t>(1u, max_batch_rows)) *
            state->hidden_size * (state->tp_combine_f32 ? sizeof(float) : sizeof(bf16_t));
        const std::size_t vocab_combine = state->vocab_parallel_lm_head
            ? (static_cast<std::size_t>(std::max<std::uint32_t>(1u, max_output_rows)) *
               state->out_vocab * sizeof(float))
            : 0u;
        out.hooks.plan_spec.tp_max_combine_bytes = std::max(hidden_combine, vocab_combine);
    }
    out.hooks.state = std::move(state);
    return out;
}

Result<bool> muse_glimmer_tp_whole_program_dispatch(
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    std::size_t* out_tail_begin,
    runtime::TpBarrierHook* tp_barrier) {
    const auto* st = static_cast<const DirectModelState*>(ctx.direct_model_state);
    if (st == nullptr ||
        ctx.external_input_count < 1u ||
        ctx.external_output_count < 4u + st->hidden_taps.size() ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr) {
        if (tp_barrier != nullptr && ctx.tp_size > 1u) {
            return tp_barrier->agree_on_megakernel(false);
        }
        return false;
    }
    const auto* token_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
    auto* selected = static_cast<bf16_t*>(ctx.external_outputs[0]);
    auto* logits = static_cast<float*>(ctx.external_outputs[1]);
    auto* sampled = static_cast<std::int32_t*>(ctx.external_outputs[2]);
    auto* token_hidden = static_cast<bf16_t*>(ctx.external_outputs[3]);
    if (token_ids == nullptr || token_hidden == nullptr) {
        if (tp_barrier != nullptr && ctx.tp_size > 1u) {
            return tp_barrier->agree_on_megakernel(false);
        }
        return false;
    }
    bool executed = false;
    bool tail_completed = false;
    Status mst = try_muse_glimmer_mcu(
        *st, token_ids, nullptr, token_hidden, selected, logits, sampled,
        ctx, stream, executed, tail_completed, tp_barrier);
    if (!mst.ok()) return mst;
    if (!executed) return false;
    if (!tail_completed) {
        DirectWorkspace ws(ctx.workspace, st->workspace_bytes);
        if (tp_barrier != nullptr && st->vocab_parallel_lm_head) {
            DirectTpSession tail_tp{ctx, tp_barrier, static_cast<int>(ctx.tp_rank), 0u, 0u, false};
            Status tst = run_muse_glimmer_direct_tail(*st, ws, token_hidden, ctx, stream, &tail_tp);
            if (!tst.ok()) return tst;
        } else {
            Status tst = run_muse_glimmer_direct_tail(*st, ws, token_hidden, ctx, stream);
            if (!tst.ok()) return tst;
        }
    }
    if (out_tail_begin != nullptr) *out_tail_begin = SIZE_MAX;
    return true;
}

}
