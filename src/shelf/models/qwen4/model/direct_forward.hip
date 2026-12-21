#include <shelf/models/qwen4/model/direct_forward.h>

#include <shelf/inference/execution/direct_ops.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/fused/exl3/producer_rotate.h>
#include <shelf/kernels/fused/exl3/producer_rotate_rows.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/workspace.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/models/common/weight_slot.h>
#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/models/qwen4/weights/tp_plan.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/runtime/execution/moe_plan_scratch.h>
#include <shelf/runtime/execution/qsa_mask_policy.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace shelf::qwen4 {
namespace {

namespace RT = ::shelf::runtime;
using namespace ::shelf::execution;
using ::shelf::bf16_t;
using ::shelf::models::make_weight_slot;
using ::shelf::weights::MatrixWeight;

struct VocabParallelHead {
    bool sharded = false;
    std::uint32_t col_offset = 0;
};

VocabParallelHead vocab_parallel_head(const MatrixWeight& lm_head, std::uint32_t tp_size,
                                      std::uint32_t tp_rank, std::uint32_t vocab) {
    VocabParallelHead result;
    if (tp_size < 2u || !lm_head.partition.has_value()) return result;
    const bool shardable = lm_head.encoding == shelf::weights::MatrixEncoding::Bf16 ||
                           lm_head.encoding == shelf::weights::MatrixEncoding::Int8W32 ||
                           lm_head.encoding == shelf::weights::MatrixEncoding::Exl3;
    if (!shardable) return result;
    const auto& part = lm_head.partition.value();
    if (part.axis != 0 || part.count != tp_size || part.index != tp_rank) return result;
    if (static_cast<std::uint64_t>(lm_head.rows) * tp_size != vocab) return result;
    result.sharded = true;
    result.col_offset = static_cast<std::uint32_t>(part.index) * lm_head.rows;
    return result;
}

constexpr uint32_t kQwen4StateMagic = 0x51344446u;

struct LoraPairSlot {
    uint32_t w_a = RT::kNoWeight;
    uint32_t w_b = RT::kNoWeight;
    std::vector<uint32_t> gates;
    float coda_scale = 1.0f;
    uint32_t rank = 0u;
    bool bf16_intermediates = true;
};

struct LoraExecSpec {
    uint32_t w_a = RT::kNoWeight;
    uint32_t w_b = RT::kNoWeight;
    uint32_t gate_param = RT::kNoParameter;
    float uniform_scale = 1.0f;
    uint32_t rank = 0u;
    bool bf16_intermediates = true;

    bool active() const noexcept {
        return w_a != RT::kNoWeight && w_b != RT::kNoWeight && rank != 0u;
    }
};

struct LayerLoraSlots {
    bool is_gdn = false;
    LoraPairSlot attn_q;
    LoraPairSlot attn_k;
    LoraPairSlot attn_v;
    LoraPairSlot attn_o;
    LoraPairSlot gdn_qkv;
    LoraPairSlot gdn_z;
    LoraPairSlot gdn_b;
    LoraPairSlot gdn_a;
    LoraPairSlot gdn_out;
    LoraPairSlot shared_gate;
    LoraPairSlot shared_up;
    LoraPairSlot shared_down;
    LoraPairSlot moe_router;
};

struct CoreStepSlots {
    uint32_t mix_a = RT::kNoWeight;
    uint32_t mix_b = RT::kNoWeight;
    uint32_t mix_norm = RT::kNoParameter;
    std::vector<uint32_t> mix_gates;
    LayerLoraSlots lora;
};

struct Qwen4LayerSlots {
    bool is_gdn = false;
    bool dense_attention = false;
    bool has_ple = false;
    bool owns_shared = true;
    uint32_t shared_intermediate = 0u;
    uint32_t cvec_layer = UINT32_MAX;

    uint32_t w_attn_hc_down = RT::kNoWeight;
    uint32_t w_attn_hc_up = RT::kNoWeight;
    uint32_t w_attn_hc_inject = RT::kNoWeight;
    uint32_t p_attn_hc_norm = RT::kNoParameter;

    uint32_t w_mlp_hc_down = RT::kNoWeight;
    uint32_t w_mlp_hc_up = RT::kNoWeight;
    uint32_t w_mlp_hc_inject = RT::kNoWeight;
    uint32_t p_mlp_hc_norm = RT::kNoParameter;

    uint32_t gdn_qkv = RT::kNoWeight;
    uint32_t gdn_z = RT::kNoWeight;
    uint32_t gdn_b = RT::kNoWeight;
    uint32_t gdn_a = RT::kNoWeight;
    uint32_t gdn_out = RT::kNoWeight;
    uint32_t p_conv = RT::kNoParameter;
    uint32_t p_dt_bias = RT::kNoParameter;
    uint32_t p_a_log = RT::kNoParameter;
    uint32_t p_gdn_norm = RT::kNoParameter;

    uint32_t attn_q = RT::kNoWeight;
    uint32_t attn_k = RT::kNoWeight;
    uint32_t attn_v = RT::kNoWeight;
    uint32_t attn_o = RT::kNoWeight;
    uint32_t index_qk = RT::kNoWeight;
    uint32_t p_q_norm = RT::kNoParameter;
    uint32_t p_k_norm = RT::kNoParameter;
    uint32_t p_index_q_norm = RT::kNoParameter;
    uint32_t p_index_k_norm = RT::kNoParameter;

    uint32_t ple_key = RT::kNoWeight;
    uint32_t ple_val = RT::kNoWeight;
    uint32_t p_ple_norm_key = RT::kNoParameter;
    uint32_t p_ple_norm_query = RT::kNoParameter;
    uint32_t p_ple_norm_conv = RT::kNoParameter;
    uint32_t p_ple_conv = RT::kNoParameter;

    uint32_t router = RT::kNoWeight;
    uint32_t shared_gate = RT::kNoWeight;
    uint32_t shared_gate_proj = RT::kNoWeight;
    uint32_t shared_up_proj = RT::kNoWeight;
    uint32_t shared_down_proj = RT::kNoWeight;
    uint32_t gate_experts = RT::kNoWeight;
    uint32_t up_experts = RT::kNoWeight;
    uint32_t down_experts = RT::kNoWeight;
    uint32_t gate_experts_host = RT::kNoWeight;
    uint32_t up_experts_host = RT::kNoWeight;
    uint32_t down_experts_host = RT::kNoWeight;
    uint32_t p_expert_slot_map = RT::kNoParameter;
    uint32_t p_route_freq = RT::kNoParameter;

    uint32_t megakernel_state_index = 0u;
    uint32_t megakernel_ple_state_index = 0u;
};

struct Qwen4DirectState {
    uint32_t magic = kQwen4StateMagic;
    bool is_mtp = false;

    uint32_t hc = 0u;
    uint32_t hidden = 0u;
    uint32_t lowrank = 0u;
    uint32_t stream_width = 0u;
    uint32_t vocab_size = 0u;
    uint32_t out_vocab = 0u;
    uint32_t global_experts = 0u;
    uint32_t top_k = 0u;
    uint32_t local_intermediate = 0u;
    uint32_t shared_intermediate = 0u;

    uint32_t q_heads = 0u;
    uint32_t kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t rotary_dim = 0u;
    uint32_t q_features = 0u;
    uint32_t kv_features = 0u;

    uint32_t gdn_key_heads = 0u;
    uint32_t gdn_val_heads = 0u;
    uint32_t gdn_key_head_dim = 0u;
    uint32_t gdn_val_head_dim = 0u;
    uint32_t gdn_conv_kernel = 0u;
    uint32_t gdn_qk_features = 0u;
    uint32_t gdn_val_features = 0u;
    uint32_t gdn_conv_features = 0u;

    uint32_t qsa_heads = 0u;
    uint32_t qsa_head_dim = 0u;
    uint32_t qsa_compress_ratio = 0u;
    uint32_t qsa_blocks = 0u;
    uint32_t qsa_top_k = 0u;
    uint32_t mask_bytes = 0u;
    float qsa_scale = 0.0f;

    uint32_t ple_embed_dim = 0u;
    bool has_ple = false;
    bool has_host_experts = false;

    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    float attn_scale = 0.0f;
    float gdn_q_scale = 0.0f;

    bool vocab_parallel_lm_head = false;
    uint32_t lm_local_cols = 0u;
    bool expose_wide_hidden = false;

    uint32_t w_embed = RT::kNoWeight;
    uint32_t w_lm_head = RT::kNoWeight;
    uint32_t w_mixer_down = RT::kNoWeight;
    uint32_t w_mixer_up = RT::kNoWeight;
    uint32_t p_mixer_norm = RT::kNoParameter;

    uint32_t w_fc_hidden = RT::kNoWeight;
    uint32_t w_fc_embedding = RT::kNoWeight;
    uint32_t p_enorm = RT::kNoParameter;
    uint32_t p_hnorm = RT::kNoParameter;
    uint32_t mtp_mask_bytes = 0u;

    std::vector<Qwen4LayerSlots> layers;
    std::vector<uint32_t> hidden_taps;
    std::vector<uint32_t> qsa_replay_k_norm_params;

    bool use_loop = false;
    uint32_t loop_depth = 1u;
    uint32_t core_start = 0u;
    uint32_t core_end = 0u;
    uint32_t entry_rank = 0u;
    uint32_t mixer_rank = 0u;
    uint32_t entry_a_w = RT::kNoWeight;
    uint32_t entry_b_w = RT::kNoWeight;
    uint32_t entry_norms_p = RT::kNoParameter;
    std::vector<uint32_t> entry_gates_p;
    std::vector<CoreStepSlots> core_steps;
    std::vector<LayerLoraSlots> coda_layers;
    float loop_cd_alpha = 0.0f;
    uint32_t loop_gate_mode = 0u;
    bool loop_cd_ref_first = false;
    int32_t think_start_id = 0;
    int32_t think_end_id = 0;

    uint32_t tp_barriers = 0u;
    uint32_t max_batch_rows = 16u;
    uint64_t workspace_bytes = 0u;
};

std::uint32_t tensor_elements(const gpu::Tensor& t) {
    std::uint64_t n = 1u;
    for (std::size_t i = 0u; i < t.ndim(); ++i) n *= t.dim(i);
    return static_cast<std::uint32_t>(n);
}

LoraExecSpec resolve_lora_spec(
    const LoraPairSlot& slot, bool has_lora, uint32_t extra_e, bool is_coda) noexcept {
    if (!has_lora || slot.w_a == RT::kNoWeight || slot.w_b == RT::kNoWeight || slot.rank == 0u) {
        return {};
    }
    if (is_coda) {
        return LoraExecSpec{slot.w_a, slot.w_b, RT::kNoParameter, slot.coda_scale, slot.rank,
                            slot.bf16_intermediates};
    }
    if (extra_e >= slot.gates.size()) return {};
    return LoraExecSpec{slot.w_a, slot.w_b, slot.gates[extra_e], 1.0f, slot.rank,
                        slot.bf16_intermediates};
}

bool exl3_producer_weight_ok(const RT::WeightSlot& w) noexcept {
    if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24) return false;
    if (::shelf::quantization::resolve_compute_policy(w.format, w.compute) !=
        ::shelf::quantization::ComputePolicy::Int8AccumI32) {
        return false;
    }
    if (w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
        w.payload.exl3.svh == nullptr || w.payload.exl3.cpu_nmajor ||
        w.has_exl3_linear_dense2b() || w.experts != 1u) {
        return false;
    }
    const bool rate_ok =
        w.exl3_rate_blocks() != nullptr ||
        (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u);
    return rate_ok &&
           w.k_padded == w.cols && (w.cols & 127u) == 0u && (w.rows & 127u) == 0u &&
           w.output_col_offset == 0u && w.output_col_total == 0u;
}

bool exl3_prefill_rb32_producer_weight_ok(const RT::WeightSlot& w) noexcept {
    if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24) return false;
    if (::shelf::quantization::resolve_compute_policy(w.format, w.compute) !=
        ::shelf::quantization::ComputePolicy::Int8AccumI32) {
        return false;
    }
    if (w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
        w.payload.exl3.svh == nullptr || w.payload.exl3.cpu_nmajor ||
        w.has_exl3_linear_dense2b() || w.experts != 1u) {
        return false;
    }
    const bool rate_ok =
        w.exl3_rate_blocks() != nullptr || w.payload.exl3.half_rate != 0u ||
        w.payload.exl3.ka == 4u || w.payload.exl3.ka == 5u || w.payload.exl3.ka == 6u;
    return rate_ok &&
           w.k_padded == w.cols && (w.cols & 127u) == 0u && (w.rows & 127u) == 0u &&
           w.output_col_offset == 0u && w.output_col_total == 0u;
}

Status run_linear_maybe_lora(
    const RT::WeightSlot& base_w,
    const bf16_t* input,
    uint32_t input_stride,
    void* output,
    RT::ValueDType output_dtype,
    uint32_t output_stride,
    uint32_t rows,
    const LoraExecSpec& lora,
    DirectWorkspace& ws,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const DirectLinearOptions& opts = {}) {
    if (!lora.active()) {
        return direct_linear(
            base_w, input, input_stride, output, output_dtype, output_stride,
            rows, ctx, stream, opts);
    }

    DirectWorkspace::Scope scope(ws);
    void* base_out = nullptr;
    if (output_dtype == RT::ValueDType::F32) {
        auto tmp = ws.alloc<float>(static_cast<uint64_t>(rows) * output_stride);
        if (!tmp.ok()) return tmp.status();
        base_out = tmp.value();
    } else {
        auto tmp = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * output_stride);
        if (!tmp.ok()) return tmp.status();
        base_out = tmp.value();
    }
    Status st = direct_linear(
        base_w, input, input_stride, base_out, output_dtype, output_stride,
        rows, ctx, stream, opts);
    if (!st.ok()) return st;
    const float* gate_ptr = lora.gate_param != RT::kNoParameter
        ? static_cast<const float*>(ctx.host_parameters[lora.gate_param].device_ptr)
        : nullptr;
    return direct_looped_lora_add(
        base_out, output_dtype, output_stride, input, input_stride, output, output_dtype,
        output_stride, ctx.weights[lora.w_a], ctx.weights[lora.w_b], gate_ptr,
        lora.uniform_scale, base_w.cols, base_w.rows, lora.rank, lora.bf16_intermediates,
        ctx, stream);
}

DirectHyperMixSiteParams make_site_params(
    const Qwen4DirectState& st,
    uint32_t w_down,
    uint32_t w_up,
    uint32_t w_inject,
    uint32_t p_norm,
    bool with_inject,
    const HostExecutionContext& ctx) noexcept {
    DirectHyperMixSiteParams p{};
    p.hc = st.hc;
    p.hidden = st.hidden;
    p.lowrank = st.lowrank;
    p.eps = st.eps;
    p.norm_weight = static_cast<const bf16_t*>(ctx.host_parameters[p_norm].device_ptr);
    p.w_down = &ctx.weights[w_down];
    p.w_up = &ctx.weights[w_up];
    p.w_inject = with_inject && w_inject != RT::kNoWeight ? &ctx.weights[w_inject] : nullptr;
    p.with_inject = with_inject;
    p.sigmoid_gate = true;
    return p;
}

Status finish_hyper_mix_from_stage(
    DirectHyperApplyMixStage stage,
    const bf16_t* raw_hyper,
    bf16_t* normed_buf,
    bf16_t* down_scratch,
    bf16_t* inject_lin_scratch,
    bf16_t* mixed_out,
    bf16_t* inject_out,
    uint32_t rows,
    const DirectHyperMixSiteParams& site,
    DirectWorkspace& ws,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (stage == DirectHyperApplyMixStage::Complete) return Status::make_ok();
    const uint32_t w = site.hc * site.hidden;
    const uint32_t lr = site.lowrank;
    const uint32_t hc = site.hc;
    const uint32_t h = site.hidden;

    if (stage == DirectHyperApplyMixStage::ApplyNormMixInject) {
        if (!site.with_inject) return Status::make_ok();
        return direct_hyper_inject(inject_lin_scratch, hc, inject_out, hc, rows, hc, 2.0f, stream);
    }
    if (stage == DirectHyperApplyMixStage::ApplyNormMix) {
        if (!site.with_inject) return Status::make_ok();
        Status st = direct_linear(*site.w_inject, normed_buf, w, inject_lin_scratch,
                                  RT::ValueDType::BF16, hc, rows, ctx, stream);
        if (!st.ok()) return st;
        return direct_hyper_inject(inject_lin_scratch, hc, inject_out, hc, rows, hc, 2.0f, stream);
    }

    if (stage == DirectHyperApplyMixStage::None || stage == DirectHyperApplyMixStage::ApplyOnly) {
        if (rows <= 16u) {
            auto fused = direct_hyper_read_fused(
                raw_hyper, w, normed_buf, w, down_scratch, lr,
                mixed_out, h, site.with_inject ? inject_out : nullptr, hc,
                rows, site, ctx, stream);
            if (!fused.ok()) return fused.status();
            if (fused.value()) return Status::make_ok();
        }
        bool norm_down_done = false;
        if (rows > 16u && site.w_down != nullptr) {
            auto w8 = direct_rmsnorm_linear_int8_w32_w8a8(
                raw_hyper, w, site.norm_weight, normed_buf, w,
                *site.w_down, down_scratch, lr, rows, hc, h, site.eps, ctx, stream);
            if (!w8.ok()) return w8.status();
            norm_down_done = w8.value();
        }
        if (norm_down_done) {
            stage = DirectHyperApplyMixStage::ApplyNormDown;
        } else {
            Status st = direct_rmsnorm(
                raw_hyper, kernel::RmsNormDataType::BF16,
                site.norm_weight, kernel::RmsNormDataType::BF16,
                kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                normed_buf, kernel::RmsNormDataType::BF16,
                rows, w, h, w, w, site.eps, stream);
            if (!st.ok()) return st;
            stage = DirectHyperApplyMixStage::ApplyNorm;
        }
    }

    if (stage == DirectHyperApplyMixStage::ApplyNorm) {
        if (rows <= 16u) {
            auto fused = direct_hyper_read_fused(
                nullptr, 0u, normed_buf, w, down_scratch, lr,
                mixed_out, h, site.with_inject ? inject_out : nullptr, hc,
                rows, site, ctx, stream);
            if (!fused.ok()) return fused.status();
            if (fused.value()) return Status::make_ok();
        }
        DirectLinearOptions dopt{};
        const uint64_t qbytes = direct_activation_quant_workspace_bytes(*site.w_down, rows);
        DirectWorkspace::Scope qscope(ws);
        if (qbytes > 0u) {
            auto qws = ws.alloc_bytes(qbytes);
            if (!qws.ok()) return qws.status();
            dopt.act_quant_workspace = qws.value();
            dopt.act_quant_max_rows = rows;
        }
        Status st = direct_linear(*site.w_down, normed_buf, w, down_scratch,
                                  RT::ValueDType::BF16, lr, rows, ctx, stream, dopt);
        if (!st.ok()) return st;
        stage = DirectHyperApplyMixStage::ApplyNormDown;
    }

    const bool inject_lin_done = (stage == DirectHyperApplyMixStage::ApplyNormDownInject);
    if (site.with_inject && !inject_lin_done) {
        Status st = direct_linear(*site.w_inject, normed_buf, w, inject_lin_scratch,
                                  RT::ValueDType::BF16, hc, rows, ctx, stream);
        if (!st.ok()) return st;
    }

    const float inv_hc = 1.0f / static_cast<float>(hc);
    bool up_mix_done = false;
    if (rows > 16u) {
        auto fused = direct_silu_linear_hyper_up_mix(
            down_scratch, lr, normed_buf, w, mixed_out, h, rows, inv_hc, site, ctx, stream);
        if (!fused.ok()) return fused.status();
        up_mix_done = fused.value();
    }
    if (!up_mix_done) {
        DirectWorkspace::Scope scope(ws);
        auto act_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * lr);
        if (!act_r.ok()) return act_r.status();
        Status st = direct_silu_bf16(
            down_scratch, lr, act_r.value(), lr, rows, lr, inv_hc, stream);
        if (!st.ok()) return st;

        auto fused_up = direct_linear_hyper_up_mix(
            act_r.value(), lr, normed_buf, w, mixed_out, h, rows, site, ctx, stream);
        if (!fused_up.ok()) return fused_up.status();
        if (!fused_up.value()) {
            auto up_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            if (!up_r.ok()) return up_r.status();
            DirectLinearOptions uopt{};
            const uint64_t uqbytes = direct_activation_quant_workspace_bytes(*site.w_up, rows);
            if (uqbytes > 0u) {
                auto uqws = ws.alloc_bytes(uqbytes);
                if (!uqws.ok()) return uqws.status();
                uopt.act_quant_workspace = uqws.value();
                uopt.act_quant_max_rows = rows;
            }
            st = direct_linear(*site.w_up, act_r.value(), lr, up_r.value(),
                               RT::ValueDType::BF16, w, rows, ctx, stream, uopt);
            if (!st.ok()) return st;
            st = direct_hyper_mix(up_r.value(), w, normed_buf, w, mixed_out, h, rows, hc, h,
                                  site.sigmoid_gate, stream);
            if (!st.ok()) return st;
        }
    }
    if (site.with_inject) {
        Status st = direct_hyper_inject(inject_lin_scratch, hc, inject_out, hc, rows, hc, 2.0f, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status run_head_tail_impl(
    const Qwen4DirectState& st,
    const bf16_t* final_hidden,
    uint32_t final_hidden_stride,
    DirectWorkspace& ws,
    HostExecutionContext& ctx,
    hipStream_t stream,
    DirectTpSession* tp) {
    const uint32_t mo = ctx.actual_outputs;
    if (mo == 0u) return Status::make_ok();
    if (ctx.external_output_count < 3u || ctx.external_outputs == nullptr) {
        return Status::invalid_state("qwen4 tail: external outputs missing", __FILE__, __LINE__);
    }
    auto* selected = static_cast<bf16_t*>(ctx.external_outputs[0]);
    auto* logits = static_cast<float*>(ctx.external_outputs[1]);
    auto* sampled = static_cast<int32_t*>(ctx.external_outputs[2]);
    if (selected == nullptr || logits == nullptr || sampled == nullptr) {
        return Status::invalid_state("qwen4 tail: null output buffers", __FILE__, __LINE__);
    }
    const uint32_t h = st.hidden;
    const bool tp_on = tp != nullptr && tp->active();
    const auto& lmw = ctx.weights[st.w_lm_head];

    DirectWorkspace::Scope tail_scope(ws);
    Status gs = direct_output_gather(
        final_hidden, final_hidden_stride, selected, h, h, RT::ValueDType::BF16, ctx, stream);
    if (!gs.ok()) return gs;

    if (tp_on && st.vocab_parallel_lm_head) {
        Status pst = tp->prepare_vocab_logits(logits, mo, st.out_vocab, st.lm_local_cols, stream);
        if (!pst.ok()) return pst;
    }

    DirectLinearOptions lm_opts{};
    const uint64_t lmqbytes = direct_activation_quant_workspace_bytes(lmw, mo);
    if (lmqbytes > 0u) {
        auto lmws = ws.alloc_bytes(lmqbytes);
        if (!lmws.ok()) return lmws.status();
        lm_opts.act_quant_workspace = lmws.value();
        lm_opts.act_quant_max_rows = mo;
    }
    gs = direct_linear(lmw, selected, h, logits, RT::ValueDType::F32, st.out_vocab, mo,
                       ctx, stream, lm_opts);
    if (!gs.ok()) return gs;

    bool sampled_done = false;
    if (tp_on && st.vocab_parallel_lm_head) {
        auto comb = tp->combine_vocab_logits_or_argmax(
            logits, mo, st.out_vocab, st.lm_local_cols, sampled, stream);
        if (!comb.ok()) return comb.status();
        sampled_done = comb.value();
    }
    if (!sampled_done) {
        return direct_sampling_f32(logits, st.out_vocab, st.out_vocab, sampled, ctx, stream);
    }
    return Status::make_ok();
}

Status run_qwen4_body(
    const Qwen4DirectState& st,
    HostExecutionContext& ctx,
    hipStream_t stream,
    DirectTpSession* tp) {
    const uint32_t rows = ctx.actual_rows != 0u ? ctx.actual_rows : 1u;
    const uint32_t hc = st.hc;
    const uint32_t h = st.hidden;
    const uint32_t w = st.stream_width;
    const uint32_t lr = st.lowrank;
    const bool tp_on = tp != nullptr && tp->active();

    const uint32_t need_in = st.is_mtp ? 3u : (st.has_ple ? 2u : 1u);
    const uint32_t need_out = 4u + static_cast<uint32_t>(st.hidden_taps.size()) +
                              (st.expose_wide_hidden ? 1u : 0u);
    if (ctx.external_input_count < need_in || ctx.external_inputs == nullptr ||
        ctx.external_inputs[0] == nullptr ||
        ctx.external_output_count < need_out || ctx.external_outputs == nullptr ||
        ctx.external_outputs[3] == nullptr) {
        return Status::invalid_state("qwen4 direct: missing external io buffers", __FILE__, __LINE__);
    }
    if (st.has_ple && ctx.external_inputs[1] == nullptr) {
        return Status::invalid_state("qwen4 direct: missing ple input", __FILE__, __LINE__);
    }
    if (st.is_mtp && (ctx.external_inputs[1] == nullptr || ctx.external_inputs[2] == nullptr)) {
        return Status::invalid_state("qwen4 mtp direct: missing hidden or mask input",
                                     __FILE__, __LINE__);
    }

    DirectWorkspace ws(ctx.workspace, ctx.workspace_bytes);
    auto hyper_a_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
    auto hyper_b_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
    auto normed_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
    auto down_sc_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * lr);
    auto inj_lin_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * hc);
    auto mixed_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    auto inj_a_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * hc);
    auto inj_b_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * hc);
    if (!hyper_a_r.ok()) return hyper_a_r.status();
    if (!hyper_b_r.ok()) return hyper_b_r.status();
    if (!normed_r.ok()) return normed_r.status();
    if (!down_sc_r.ok()) return down_sc_r.status();
    if (!inj_lin_r.ok()) return inj_lin_r.status();
    if (!mixed_r.ok()) return mixed_r.status();
    if (!inj_a_r.ok()) return inj_a_r.status();
    if (!inj_b_r.ok()) return inj_b_r.status();

    bf16_t* cur_hyper = hyper_a_r.value();
    bf16_t* next_hyper = hyper_b_r.value();
    bf16_t* normed_buf = normed_r.value();
    bf16_t* down_scratch = down_sc_r.value();
    bf16_t* inj_lin_scratch = inj_lin_r.value();
    bf16_t* mixed_buf = mixed_r.value();
    bf16_t* cur_inject = inj_a_r.value();
    bf16_t* next_inject = inj_b_r.value();

    const auto* token_ids = static_cast<const int32_t*>(ctx.external_inputs[0]);
    const auto* ple_embeds = st.has_ple ? static_cast<const bf16_t*>(ctx.external_inputs[1]) : nullptr;

    if (!st.is_mtp) {
        DirectWorkspace::Scope emb_scope(ws);
        auto emb_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        if (!emb_r.ok()) return emb_r.status();
        Status es = direct_embedding(ctx.weights[st.w_embed], token_ids, emb_r.value(),
                                     rows, h, ctx, stream);
        if (!es.ok()) return es;
        es = direct_repeat_streams(emb_r.value(), h, cur_hyper, w, rows, hc, h, stream);
        if (!es.ok()) return es;
    } else {
        DirectWorkspace::Scope mtp_in_scope(ws);
        auto emb_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto enorm_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto hnorm_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
        auto eproj_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto hproj_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        if (!emb_r.ok()) return emb_r.status();
        if (!enorm_r.ok()) return enorm_r.status();
        if (!hnorm_r.ok()) return hnorm_r.status();
        if (!eproj_r.ok()) return eproj_r.status();
        if (!hproj_r.ok()) return hproj_r.status();

        Status ms = direct_embedding(ctx.weights[st.w_embed], token_ids, emb_r.value(),
                                     rows, h, ctx, stream);
        if (!ms.ok()) return ms;
        ms = direct_rmsnorm(
            emb_r.value(), kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st.p_enorm].device_ptr, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
            enorm_r.value(), kernel::RmsNormDataType::BF16,
            rows, h, h, h, h, st.eps, stream);
        if (!ms.ok()) return ms;
        ms = direct_rmsnorm(
            ctx.external_inputs[1], kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st.p_hnorm].device_ptr, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
            hnorm_r.value(), kernel::RmsNormDataType::BF16,
            rows, w, h, w, w, st.eps, stream);
        if (!ms.ok()) return ms;
        ms = direct_linear(ctx.weights[st.w_fc_embedding], enorm_r.value(), h, eproj_r.value(),
                           RT::ValueDType::BF16, h, rows, ctx, stream);
        if (!ms.ok()) return ms;

        const auto& w_fch = ctx.weights[st.w_fc_hidden];
        for (uint32_t s = 0u; s < hc; ++s) {
            ms = direct_linear(w_fch, hnorm_r.value() + s * h, w, hproj_r.value(),
                               RT::ValueDType::BF16, h, rows, ctx, stream);
            if (!ms.ok()) return ms;
            ms = direct_residual_add_bf16(
                eproj_r.value(), h, hproj_r.value(), h, cur_hyper + s * h, w, rows, h, stream);
            if (!ms.ok()) return ms;
        }
    }

    const uint64_t plan_bytes =
        RT::MoePlanScratch::make(std::max(rows, st.max_batch_rows), st.global_experts, st.top_k)
            .bytes();
    auto plan_sc_r = ws.alloc_bytes(plan_bytes, 256u);
    if (!plan_sc_r.ok()) return plan_sc_r.status();
    auto plan_res = make_direct_moe_plan(
        plan_sc_r.value(), plan_bytes, std::max(rows, st.max_batch_rows), rows,
        st.global_experts, st.top_k);
    if (!plan_res.ok()) return plan_res.status();
    const MoePlanView moe_plan = plan_res.value();

    uint32_t next_gdn_state = 0u;
    uint32_t next_attn_state = 0u;
    uint32_t next_ple_state = 0u;
    DirectHyperApplyMixStage pending_attn_stage = DirectHyperApplyMixStage::None;

    const auto run_layer = [&](uint32_t li,
                               bool record_taps,
                               const LayerLoraSlots* lora_slots,
                               uint32_t extra_e,
                               bool is_coda,
                               const DirectHyperMixSiteParams* next_after_moe_site,
                               DirectHyperApplyMixStage& out_after_moe_stage) -> Status {
        const auto& l = st.layers[li];
        const bool has_lora = lora_slots != nullptr;
        out_after_moe_stage = DirectHyperApplyMixStage::None;

        if (l.has_ple) {
            const uint32_t ple_idx = next_ple_state++;
            DirectWorkspace::Scope ple_scope(ws);
            const uint32_t pe = st.ple_embed_dim;
            auto key_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            auto kn_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            auto qn_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            auto dot_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * hc);
            auto sc_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * hc);
            auto gt_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * hc);
            auto val_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
            auto gated_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            auto cnorm_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            auto conv_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            auto out_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
            if (!key_r.ok()) return key_r.status();
            if (!kn_r.ok()) return kn_r.status();
            if (!qn_r.ok()) return qn_r.status();
            if (!dot_r.ok()) return dot_r.status();
            if (!sc_r.ok()) return sc_r.status();
            if (!gt_r.ok()) return gt_r.status();
            if (!val_r.ok()) return val_r.status();
            if (!gated_r.ok()) return gated_r.status();
            if (!cnorm_r.ok()) return cnorm_r.status();
            if (!conv_r.ok()) return conv_r.status();
            if (!out_r.ok()) return out_r.status();

            Status ps = direct_linear(ctx.weights[l.ple_key], ple_embeds, pe, key_r.value(),
                                      RT::ValueDType::BF16, w, rows, ctx, stream);
            if (!ps.ok()) return ps;
            ps = direct_rmsnorm(
                key_r.value(), kernel::RmsNormDataType::BF16,
                ctx.host_parameters[l.p_ple_norm_key].device_ptr, kernel::RmsNormDataType::BF16,
                kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                kn_r.value(), kernel::RmsNormDataType::BF16,
                rows, w, h, w, w, st.eps, stream);
            if (!ps.ok()) return ps;
            ps = direct_rmsnorm(
                cur_hyper, kernel::RmsNormDataType::BF16,
                ctx.host_parameters[l.p_ple_norm_query].device_ptr, kernel::RmsNormDataType::BF16,
                kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                qn_r.value(), kernel::RmsNormDataType::BF16,
                rows, w, h, w, w, st.eps, stream);
            if (!ps.ok()) return ps;
            ps = direct_ple_stream_dot(kn_r.value(), w, qn_r.value(), w, dot_r.value(), hc,
                                       rows, hc, h, stream);
            if (!ps.ok()) return ps;
            ps = direct_scale_bf16(dot_r.value(), hc, sc_r.value(), hc, rows, hc,
                                   1.0f / std::sqrt(static_cast<float>(h)), stream);
            if (!ps.ok()) return ps;
            ps = direct_ple_gate(sc_r.value(), hc, gt_r.value(), hc, rows, hc, stream);
            if (!ps.ok()) return ps;
            ps = direct_linear(ctx.weights[l.ple_val], ple_embeds, pe, val_r.value(),
                               RT::ValueDType::BF16, h, rows, ctx, stream);
            if (!ps.ok()) return ps;
            ps = direct_ple_broadcast_mul(gt_r.value(), hc, val_r.value(), h, gated_r.value(), w,
                                          rows, hc, h, stream);
            if (!ps.ok()) return ps;
            ps = direct_rmsnorm(
                gated_r.value(), kernel::RmsNormDataType::BF16,
                ctx.host_parameters[l.p_ple_norm_conv].device_ptr, kernel::RmsNormDataType::BF16,
                kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                cnorm_r.value(), kernel::RmsNormDataType::BF16,
                rows, w, h, w, w, st.eps, stream);
            if (!ps.ok()) return ps;
            const auto& conv_param = ctx.host_parameters[l.p_ple_conv];
            ps = direct_ple_conv(
                cnorm_r.value(), w, conv_r.value(), w,
                static_cast<const bf16_t*>(conv_param.device_ptr), conv_param.elements,
                ple_idx, ctx, stream);
            if (!ps.ok()) return ps;
            ps = direct_residual_add_bf16(gated_r.value(), w, conv_r.value(), w,
                                          out_r.value(), w, rows, w, stream);
            if (!ps.ok()) return ps;
            ps = direct_residual_add_bf16(cur_hyper, w, out_r.value(), w,
                                          next_hyper, w, rows, w, stream);
            if (!ps.ok()) return ps;
            std::swap(cur_hyper, next_hyper);
            pending_attn_stage = DirectHyperApplyMixStage::None;
        }

        const DirectHyperMixSiteParams attn_site = make_site_params(
            st, l.w_attn_hc_down, l.w_attn_hc_up, l.w_attn_hc_inject, l.p_attn_hc_norm, true, ctx);
        Status hs = finish_hyper_mix_from_stage(
            pending_attn_stage, cur_hyper, normed_buf, down_scratch, inj_lin_scratch,
            mixed_buf, cur_inject, rows, attn_site, ws, ctx, stream);
        if (!hs.ok()) return hs;
        pending_attn_stage = DirectHyperApplyMixStage::None;

        bf16_t* sublayer_out = nullptr;
        DirectWorkspace::Scope sub_scope(ws);
        {
            auto sub_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
            if (!sub_r.ok()) return sub_r.status();
            sublayer_out = sub_r.value();
        }

        if (l.is_gdn) {
            const uint32_t gdn_idx = next_gdn_state++;
            DirectWorkspace::Scope gdn_scope(ws);
            const uint32_t qk = st.gdn_qk_features;
            const uint32_t vf = st.gdn_val_features;
            const uint32_t cd = st.gdn_conv_features;
            const uint32_t vh = st.gdn_val_heads;
            const uint32_t khd = st.gdn_key_head_dim;
            const uint32_t vhd = st.gdn_val_head_dim;

            auto qkv_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * cd);
            auto z_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vf);
            auto b_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vh);
            auto a_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vh);
            auto conv_act_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * cd);
            auto q_norm_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qk);
            auto k_norm_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qk);
            auto rec_r = ws.alloc<float>(static_cast<uint64_t>(rows) * vf);
            if (!qkv_r.ok()) return qkv_r.status();
            if (!z_r.ok()) return z_r.status();
            if (!b_r.ok()) return b_r.status();
            if (!a_r.ok()) return a_r.status();
            if (!conv_act_r.ok()) return conv_act_r.status();
            if (!q_norm_r.ok()) return q_norm_r.status();
            if (!k_norm_r.ok()) return k_norm_r.status();
            if (!rec_r.ok()) return rec_r.status();

            const auto& w_qkv = ctx.weights[l.gdn_qkv];
            const auto& w_z = ctx.weights[l.gdn_z];
            const auto& w_b = ctx.weights[l.gdn_b];
            const auto& w_a = ctx.weights[l.gdn_a];
            const auto& w_out = ctx.weights[l.gdn_out];

            const auto lora_qkv = has_lora && lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->gdn_qkv, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_z = has_lora && lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->gdn_z, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_b = has_lora && lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->gdn_b, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_a = has_lora && lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->gdn_a, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_out = has_lora && lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->gdn_out, true, extra_e, is_coda) : LoraExecSpec{};

            bool qkv_z_grouped = false;
            if (!lora_qkv.active() && !lora_z.active()) {
                DirectExl3GroupTarget gtargets[2] = {
                    {&w_qkv, qkv_r.value(), cd},
                    {&w_z, z_r.value(), vf},
                };
                auto grp = direct_exl3_grouped_projections(
                    mixed_buf, h, rows, 2u, gtargets, ctx, stream);
                if (!grp.ok()) return grp.status();
                qkv_z_grouped = grp.value();
            }
            if (!qkv_z_grouped) {
                DirectLinearOptions in_opts{};
                const uint64_t qbytes = direct_activation_quant_workspace_bytes(w_qkv, rows);
                DirectWorkspace::Scope qscope(ws);
                if (qbytes > 0u) {
                    auto qws = ws.alloc_bytes(qbytes);
                    if (!qws.ok()) return qws.status();
                    in_opts.act_quant_workspace = qws.value();
                    in_opts.act_quant_max_rows = rows;
                    Status qst = direct_quantize_activation_for_weight(
                        w_qkv, mixed_buf, h, qws.value(), rows, rows, stream);
                    if (!qst.ok()) return qst;
                    in_opts.act_quant_prequantized = true;
                }
                Status ls = run_linear_maybe_lora(
                    w_qkv, mixed_buf, h, qkv_r.value(), RT::ValueDType::BF16, cd, rows,
                    lora_qkv, ws, ctx, stream, in_opts);
                if (!ls.ok()) return ls;
                ls = run_linear_maybe_lora(
                    w_z, mixed_buf, h, z_r.value(), RT::ValueDType::BF16, vf, rows,
                    lora_z, ws, ctx, stream, in_opts);
                if (!ls.ok()) return ls;
            }
            bool ba_paired = false;
            if (!lora_b.active() && !lora_a.active()) {
                auto pr = direct_linear_bf16_pair(
                    w_b, b_r.value(), RT::ValueDType::BF16, vh,
                    w_a, a_r.value(), RT::ValueDType::BF16, vh,
                    mixed_buf, h, rows, stream);
                if (!pr.ok()) return pr.status();
                ba_paired = pr.value();
            }
            if (!ba_paired) {
                Status ls = run_linear_maybe_lora(
                    w_b, mixed_buf, h, b_r.value(), RT::ValueDType::BF16, vh, rows,
                    lora_b, ws, ctx, stream);
                if (!ls.ok()) return ls;
                ls = run_linear_maybe_lora(
                    w_a, mixed_buf, h, a_r.value(), RT::ValueDType::BF16, vh, rows,
                    lora_a, ws, ctx, stream);
                if (!ls.ok()) return ls;
            }

            const auto& conv_param = ctx.host_parameters[l.p_conv];
            const auto* conv_w = static_cast<const bf16_t*>(conv_param.device_ptr);
            auto v_fused_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vf);
            if (!v_fused_r.ok()) return v_fused_r.status();
            bool conv_fused_done = false;
            if (khd == 128u) {
                auto fs = direct_gdn_conv1d_silu_qk_fused(
                    gdn_idx, qkv_r.value(), cd, conv_w, cd, qk,
                    q_norm_r.value(), qk, k_norm_r.value(), qk,
                    v_fused_r.value(), vf, 1e-6f, 1e-6f, st.gdn_q_scale, ctx, stream);
                if (!fs.ok()) return fs.status();
                conv_fused_done = fs.value();
            }
            const bf16_t* v_view = v_fused_r.value();
            uint32_t v_stride = vf;
            if (!conv_fused_done) {
                auto conv_raw_r = ws.alloc<float>(static_cast<uint64_t>(rows) * cd);
                auto q_raw_norm_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qk);
                if (!conv_raw_r.ok()) return conv_raw_r.status();
                if (!q_raw_norm_r.ok()) return q_raw_norm_r.status();
                Status cs = direct_gdn_conv1d(
                    gdn_idx, qkv_r.value(), cd, conv_w, cd, conv_raw_r.value(), cd, ctx, stream);
                if (!cs.ok()) return cs;
                cs = direct_silu_f32_to_bf16(conv_raw_r.value(), cd, conv_act_r.value(), cd,
                                             rows, cd, stream);
                if (!cs.ok()) return cs;
                cs = direct_l2_normalize_bf16_f32(
                    conv_act_r.value(), cd, q_raw_norm_r.value(), qk, rows, qk, khd, 1e-6f, stream);
                if (!cs.ok()) return cs;
                cs = direct_scale_f32(
                    q_raw_norm_r.value(), qk, q_norm_r.value(), qk, rows, qk,
                    st.gdn_q_scale, 0.0f, stream);
                if (!cs.ok()) return cs;
                cs = direct_l2_normalize_bf16_f32(
                    conv_act_r.value() + qk, cd, k_norm_r.value(), qk, rows, qk, khd, 1e-6f, stream);
                if (!cs.ok()) return cs;
                v_view = conv_act_r.value() + 2u * qk;
                v_stride = cd;
            }

            const auto* dt_bias_w =
                static_cast<const bf16_t*>(ctx.host_parameters[l.p_dt_bias].device_ptr);
            const auto* a_log_w =
                static_cast<const bf16_t*>(ctx.host_parameters[l.p_a_log].device_ptr);
            Status rs = direct_gdn_recurrence(
                gdn_idx, q_norm_r.value(), qk, k_norm_r.value(), qk, v_view, v_stride,
                a_r.value(), vh, b_r.value(), vh, dt_bias_w, a_log_w, st.gdn_key_heads,
                rec_r.value(), vf, ctx, stream);
            if (!rs.ok()) return rs;

            const auto* gdn_norm_w =
                static_cast<const bf16_t*>(ctx.host_parameters[l.p_gdn_norm].device_ptr);
            DirectLinearOptions out_opts{};
            if (tp_on && !lora_out.active()) {
                const std::size_t cbytes = static_cast<std::size_t>(rows) * h * sizeof(bf16_t);
                Status pst = tp->arm_peer_write(cbytes, stream);
                if (!pst.ok()) return pst;
                out_opts.output_slot = kDirectTpPeerSlot;
            }
            const uint32_t max_gdn_prod_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
            const auto gdn_ws_layout = kernel::exl3_detail::mul24::make_workspace_layout(
                rows, h, vf, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
            const bool gdn_decode_prod =
                rows <= max_gdn_prod_rows && !ctx.tp_peer_armed && exl3_producer_weight_ok(w_out);
            const bool gdn_prefill_prod =
                rows >= 256u && exl3_prefill_rb32_producer_weight_ok(w_out) &&
                ctx.exl3_dense != nullptr && ctx.exl3_accum != nullptr;
            const bool use_gdn_producer =
                !lora_out.active() && vhd == 128u &&
                (gdn_decode_prod || gdn_prefill_prod) &&
                gdn_ws_layout.fits && gdn_ws_layout.chunk_rows == rows &&
                (reinterpret_cast<uintptr_t>(rec_r.value()) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(z_r.value()) & 7u) == 0u &&
                (reinterpret_cast<uintptr_t>(gdn_norm_w) & 7u) == 0u;
            if (use_gdn_producer) {
                kernel::Exl3GdnProducer gdn_prod{};
                gdn_prod.input = rec_r.value();
                gdn_prod.gate = z_r.value();
                gdn_prod.weight = gdn_norm_w;
                gdn_prod.input_stride = vf;
                gdn_prod.gate_stride = vf;
                gdn_prod.eps = st.eps;
                gdn_prod.sigmoid_gate = true;
                out_opts.exl3_gdn = &gdn_prod;
                Status os = direct_linear(
                    w_out, nullptr, vf, sublayer_out, RT::ValueDType::BF16, h, rows,
                    ctx, stream, out_opts);
                if (!os.ok()) return os;
            } else {
                auto gated_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vf);
                if (!gated_r.ok()) return gated_r.status();
                if (vhd == 128u) {
                    const hipError_t ngerr = launch_gdn_norm_gate_direct(
                        rec_r.value(), gdn_norm_w, z_r.value(), gated_r.value(),
                        rows, vf, vhd, vf, vf, vf, st.eps, true, stream);
                    if (ngerr != hipSuccess) {
                        return Status::hip_error("qwen4 direct gdn norm gate",
                                                 hipGetErrorString(ngerr), __FILE__, __LINE__);
                    }
                } else {
                    auto rn_r = ws.alloc<float>(static_cast<uint64_t>(rows) * vf);
                    auto zs_r = ws.alloc<float>(static_cast<uint64_t>(rows) * vf);
                    if (!rn_r.ok()) return rn_r.status();
                    if (!zs_r.ok()) return zs_r.status();
                    Status ns = direct_rmsnorm(
                        rec_r.value(), kernel::RmsNormDataType::F32,
                        gdn_norm_w, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::PER_GROUP, kernel::RmsNormWeightMode::DIRECT,
                        rn_r.value(), kernel::RmsNormDataType::F32,
                        rows, vf, vhd, vf, vf, st.eps, stream);
                    if (!ns.ok()) return ns;
                    ns = direct_sigmoid_bf16_to_f32(z_r.value(), vf, zs_r.value(), vf, rows, vf, stream);
                    if (!ns.ok()) return ns;
                    ns = direct_mul_f32_to_bf16(rn_r.value(), vf, zs_r.value(), vf,
                                                gated_r.value(), vf, rows, vf, stream);
                    if (!ns.ok()) return ns;
                }
                const uint64_t oqbytes = direct_activation_quant_workspace_bytes(w_out, rows);
                if (oqbytes > 0u) {
                    auto oqws = ws.alloc_bytes(oqbytes);
                    if (!oqws.ok()) return oqws.status();
                    out_opts.act_quant_workspace = oqws.value();
                    out_opts.act_quant_max_rows = rows;
                }
                Status os = run_linear_maybe_lora(
                    w_out, gated_r.value(), vf, sublayer_out, RT::ValueDType::BF16, h, rows,
                    lora_out, ws, ctx, stream, out_opts);
                if (!os.ok()) return os;
            }
        } else {
            const uint32_t attn_idx = next_attn_state++;
            DirectWorkspace::Scope attn_scope(ws);
            const uint32_t qf = st.q_features;
            const uint32_t kvf = st.kv_features;
            const uint32_t d = st.head_dim;

            const uint8_t* block_mask_ptr = nullptr;
            uint32_t block_mask_stride = 0u;
            uint32_t block_size = 0u;

            if (!l.dense_attention) {
                const uint32_t idx_w = st.qsa_heads * st.qsa_head_dim;
                const uint32_t key_w = st.qsa_head_dim;
                const uint32_t qk_w = idx_w + key_w;
                auto idx_qk_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * qk_w);
                auto idx_q_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * idx_w);
                auto mask_r = ws.alloc<uint8_t>(static_cast<uint64_t>(rows) * st.mask_bytes);
                if (!idx_qk_r.ok()) return idx_qk_r.status();
                if (!idx_q_r.ok()) return idx_q_r.status();
                if (!mask_r.ok()) return mask_r.status();

                Status qs = direct_linear(
                    ctx.weights[l.index_qk], mixed_buf, h, idx_qk_r.value(),
                    RT::ValueDType::BF16, qk_w, rows, ctx, stream);
                if (!qs.ok()) return qs;

                const auto* idx_qn_w =
                    static_cast<const bf16_t*>(ctx.host_parameters[l.p_index_q_norm].device_ptr);
                const auto& idx_kn_p = ctx.host_parameters[l.p_index_k_norm];
                const auto* idx_kn_w = static_cast<const bf16_t*>(idx_kn_p.device_ptr);
                auto prep_r = direct_qsa_decode_prep(
                    idx_qk_r.value(), qk_w, idx_qn_w, st.eps, idx_q_r.value(), idx_w,
                    idx_qk_r.value() + idx_w, qk_w, idx_kn_w, idx_kn_p.elements,
                    attn_idx, st.qsa_compress_ratio, st.qsa_blocks,
                    st.qsa_heads, st.qsa_head_dim, st.rotary_dim, st.rope_theta, 1.0f,
                    ctx, stream);
                if (!prep_r.ok()) return prep_r.status();
                if (!prep_r.value()) {
                    auto idx_qn_buf = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * idx_w);
                    if (!idx_qn_buf.ok()) return idx_qn_buf.status();
                    qs = direct_rmsnorm(
                        idx_qk_r.value(), kernel::RmsNormDataType::BF16,
                        idx_qn_w, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::PER_GROUP, kernel::RmsNormWeightMode::ONE_PLUS,
                        idx_qn_buf.value(), kernel::RmsNormDataType::BF16,
                        rows, idx_w, st.qsa_head_dim, qk_w, idx_w, st.eps, stream);
                    if (!qs.ok()) return qs;
                    qs = direct_qsa_rope(
                        idx_qn_buf.value(), idx_w, idx_q_r.value(), idx_w,
                        rows, st.qsa_heads, st.qsa_head_dim, st.rotary_dim,
                        st.rope_theta, 1.0f, ctx, stream);
                    if (!qs.ok()) return qs;
                    qs = direct_qsa_key_cache(
                        idx_qk_r.value() + idx_w, qk_w, idx_kn_w, idx_kn_p.elements,
                        attn_idx, st.qsa_compress_ratio, st.qsa_blocks,
                        st.rotary_dim, st.rope_theta, 1.0f, ctx, stream);
                    if (!qs.ok()) return qs;
                }
                qs = direct_qsa_select(
                    idx_q_r.value(), idx_w, mask_r.value(), st.mask_bytes, st.mask_bytes,
                    attn_idx, st.qsa_heads, st.qsa_head_dim, st.qsa_blocks,
                    st.qsa_compress_ratio, st.qsa_top_k, st.qsa_scale, ctx, stream);
                if (!qs.ok()) return qs;
                block_mask_ptr = mask_r.value();
                block_mask_stride = st.mask_bytes;
                block_size = st.qsa_compress_ratio;
            } else if (st.is_mtp) {
                block_mask_ptr = static_cast<const uint8_t*>(ctx.external_inputs[2]);
                block_mask_stride = st.mtp_mask_bytes;
                block_size = 4u;
            }

            auto qproj_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * (2u * qf));
            auto k_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kvf);
            auto v_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kvf);
            auto q_split_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * qf);
            auto gate_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * qf);
            auto q_ready_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * qf);
            auto k_ready_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kvf);
            auto ctx_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qf);
            if (!qproj_r.ok()) return qproj_r.status();
            if (!k_r.ok()) return k_r.status();
            if (!v_r.ok()) return v_r.status();
            if (!q_split_r.ok()) return q_split_r.status();
            if (!gate_r.ok()) return gate_r.status();
            if (!q_ready_r.ok()) return q_ready_r.status();
            if (!k_ready_r.ok()) return k_ready_r.status();
            if (!ctx_r.ok()) return ctx_r.status();

            const auto& w_q = ctx.weights[l.attn_q];
            const auto& w_k = ctx.weights[l.attn_k];
            const auto& w_v = ctx.weights[l.attn_v];
            const auto& w_o = ctx.weights[l.attn_o];

            const auto lora_q = has_lora && !lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->attn_q, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_k = has_lora && !lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->attn_k, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_v = has_lora && !lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->attn_v, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_o = has_lora && !lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->attn_o, true, extra_e, is_coda) : LoraExecSpec{};

            bool grouped_ok = false;
            if (!lora_q.active() && !lora_k.active() && !lora_v.active()) {
                DirectExl3GroupTarget gtargets[3] = {
                    {&w_q, qproj_r.value(), 2u * qf},
                    {&w_k, k_r.value(), kvf},
                    {&w_v, v_r.value(), kvf},
                };
                auto grp = direct_exl3_grouped_projections(
                    mixed_buf, h, rows, 3u, gtargets, ctx, stream);
                if (!grp.ok()) return grp.status();
                grouped_ok = grp.value();
            }
            if (!grouped_ok) {
                DirectLinearOptions qkv_opts{};
                const uint64_t qbytes = direct_activation_quant_workspace_bytes(w_q, rows);
                DirectWorkspace::Scope qscope(ws);
                if (qbytes > 0u) {
                    auto qws = ws.alloc_bytes(qbytes);
                    if (!qws.ok()) return qws.status();
                    qkv_opts.act_quant_workspace = qws.value();
                    qkv_opts.act_quant_max_rows = rows;
                    Status qst = direct_quantize_activation_for_weight(
                        w_q, mixed_buf, h, qws.value(), rows, rows, stream);
                    if (!qst.ok()) return qst;
                    qkv_opts.act_quant_prequantized = true;
                }
                Status ls = run_linear_maybe_lora(
                    w_q, mixed_buf, h, qproj_r.value(), RT::ValueDType::BF16, 2u * qf, rows,
                    lora_q, ws, ctx, stream, qkv_opts);
                if (!ls.ok()) return ls;
                bool kv_paired = false;
                if (!lora_k.active() && !lora_v.active()) {
                    auto pr = direct_linear_bf16_pair(
                        w_k, k_r.value(), RT::ValueDType::BF16, kvf,
                        w_v, v_r.value(), RT::ValueDType::BF16, kvf,
                        mixed_buf, h, rows, stream);
                    if (!pr.ok()) return pr.status();
                    kv_paired = pr.value();
                }
                if (!kv_paired) {
                    ls = run_linear_maybe_lora(
                        w_k, mixed_buf, h, k_r.value(), RT::ValueDType::BF16, kvf, rows,
                        lora_k, ws, ctx, stream, qkv_opts);
                    if (!ls.ok()) return ls;
                    ls = run_linear_maybe_lora(
                        w_v, mixed_buf, h, v_r.value(), RT::ValueDType::BF16, kvf, rows,
                        lora_v, ws, ctx, stream, qkv_opts);
                    if (!ls.ok()) return ls;
                }
            }

            const auto* q_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.p_q_norm].device_ptr);
            const auto* k_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.p_k_norm].device_ptr);
            const bool fused_q_pre =
                d == 256u && st.rotary_dim == 64u && rows <= 16u &&
                ctx.mrope_pos_3d == nullptr && ctx.rope_positions == nullptr &&
                ctx.rope_inv_freq != nullptr && ctx.row_positions != nullptr;
            if (fused_q_pre) {
                const hipError_t qerr = launch_attn_q_preprocess_direct(
                    qproj_r.value(), q_norm_w, gate_r.value(), q_ready_r.value(),
                    ctx.row_positions, ctx.rope_inv_freq,
                    rows, 2u * qf, qf, qf, st.q_heads,
                    st.eps, st.rope_attention_factor, stream);
                if (qerr != hipSuccess) {
                    return Status::hip_error("qwen4 direct attn q preprocess",
                                             hipGetErrorString(qerr), __FILE__, __LINE__);
                }
            } else {
                auto qn_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qf);
                if (!qn_r.ok()) return qn_r.status();
                Status ss = direct_split_bf16(
                    qproj_r.value(), 2u * qf, q_split_r.value(), qf, gate_r.value(), qf,
                    rows, qf, kernel::ElementwiseSplitLayout::InterleavedHeads, d, stream);
                if (!ss.ok()) return ss;
                ss = direct_rmsnorm(
                    q_split_r.value(), kernel::RmsNormDataType::BF16,
                    q_norm_w, kernel::RmsNormDataType::BF16,
                    st.q_heads == 1u ? kernel::RmsNormWeightLayout::PER_FEATURE
                                     : kernel::RmsNormWeightLayout::PER_GROUP,
                    kernel::RmsNormWeightMode::ONE_PLUS,
                    qn_r.value(), kernel::RmsNormDataType::F32,
                    rows, qf, d, qf, qf, st.eps, stream);
                if (!ss.ok()) return ss;
                ss = direct_rope(
                    qn_r.value(), RT::ValueDType::F32, qf, q_ready_r.value(), qf,
                    rows, qf, d, st.rotary_dim, st.rope_theta, st.rope_attention_factor,
                    0u, false, ctx, stream);
                if (!ss.ok()) return ss;
            }

            {
                auto kn_r = ws.alloc<float>(static_cast<uint64_t>(rows) * kvf);
                if (!kn_r.ok()) return kn_r.status();
                Status ks = direct_rmsnorm(
                    k_r.value(), kernel::RmsNormDataType::BF16,
                    k_norm_w, kernel::RmsNormDataType::BF16,
                    st.kv_heads == 1u ? kernel::RmsNormWeightLayout::PER_FEATURE
                                      : kernel::RmsNormWeightLayout::PER_GROUP,
                    kernel::RmsNormWeightMode::ONE_PLUS,
                    kn_r.value(), kernel::RmsNormDataType::F32,
                    rows, kvf, d, kvf, kvf, st.eps, stream);
                if (!ks.ok()) return ks;
                ks = direct_rope(
                    kn_r.value(), RT::ValueDType::F32, kvf, k_ready_r.value(), kvf,
                    rows, kvf, d, st.rotary_dim, st.rope_theta, st.rope_attention_factor,
                    0u, false, ctx, stream);
                if (!ks.ok()) return ks;
            }

            Status kvs = direct_kv_append(
                attn_idx, k_ready_r.value(), kvf, v_r.value(), kvf, kvf, d, ctx, stream);
            if (!kvs.ok()) return kvs;

            DirectPagedAttentionRequest pa_req{};
            pa_req.layer = attn_idx;
            pa_req.q = q_ready_r.value();
            pa_req.q_row_stride = qf;
            pa_req.output = ctx_r.value();
            pa_req.output_dtype = RT::ValueDType::F32;
            pa_req.output_row_stride = qf;
            pa_req.q_features = qf;
            pa_req.head_dim = d;
            pa_req.scale = st.attn_scale;
            pa_req.block_mask = block_mask_ptr;
            pa_req.mask_row_stride = block_mask_stride;
            pa_req.mask_feature_bytes = block_mask_stride;
            pa_req.mask_block_size = block_size;
            pa_req.qsa_top_k = (!l.dense_attention) ? st.qsa_top_k : 0u;
            Status pas = direct_paged_attention(pa_req, ctx, stream);
            if (!pas.ok()) return pas;

            DirectLinearOptions o_opts{};
            if (tp_on && !lora_o.active()) {
                const std::size_t cbytes = static_cast<std::size_t>(rows) * h * sizeof(bf16_t);
                Status pst = tp->arm_peer_write(cbytes, stream);
                if (!pst.ok()) return pst;
                o_opts.output_slot = kDirectTpPeerSlot;
            }
            const uint32_t max_attn_prod_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
            const auto attn_ws_layout = kernel::exl3_detail::mul24::make_workspace_layout(
                rows, h, qf, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
            const bool attn_prod_shape =
                (h == 2048u && (qf == 4096u || qf == 2048u || qf == 1024u)) ||
                (h == 2560u && (qf == 6144u || qf == 3072u || qf == 1536u)) ||
                (h == 4096u && (qf == 4096u || qf == 2048u));
            const bool attn_decode_prod =
                rows <= max_attn_prod_rows && attn_prod_shape &&
                !ctx.tp_peer_armed && exl3_producer_weight_ok(w_o);
            const bool attn_prefill_prod =
                rows >= 256u && exl3_prefill_rb32_producer_weight_ok(w_o) &&
                ctx.exl3_dense != nullptr && ctx.exl3_accum != nullptr;
            const bool use_attn_producer =
                !lora_o.active() &&
                (attn_decode_prod || attn_prefill_prod) &&
                attn_ws_layout.fits && attn_ws_layout.chunk_rows == rows &&
                (reinterpret_cast<uintptr_t>(ctx_r.value()) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(gate_r.value()) & 7u) == 0u;
            if (use_attn_producer) {
                kernel::Exl3AttnProducer attn_prod{ctx_r.value(), gate_r.value(), qf, qf};
                o_opts.exl3_attn = &attn_prod;
                Status os = direct_linear(
                    w_o, nullptr, qf, sublayer_out, RT::ValueDType::BF16, h, rows,
                    ctx, stream, o_opts);
                if (!os.ok()) return os;
            } else {
                auto gs_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qf);
                auto att_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * qf);
                if (!gs_r.ok()) return gs_r.status();
                if (!att_r.ok()) return att_r.status();
                Status gs = direct_sigmoid_bf16_to_f32(gate_r.value(), qf, gs_r.value(), qf,
                                                       rows, qf, stream);
                if (!gs.ok()) return gs;
                gs = direct_mul_f32_to_bf16(ctx_r.value(), qf, gs_r.value(), qf,
                                            att_r.value(), qf, rows, qf, stream);
                if (!gs.ok()) return gs;
                const uint64_t oqbytes = direct_activation_quant_workspace_bytes(w_o, rows);
                if (oqbytes > 0u) {
                    auto oqws = ws.alloc_bytes(oqbytes);
                    if (!oqws.ok()) return oqws.status();
                    o_opts.act_quant_workspace = oqws.value();
                    o_opts.act_quant_max_rows = rows;
                }
                Status os = run_linear_maybe_lora(
                    w_o, att_r.value(), qf, sublayer_out, RT::ValueDType::BF16, h, rows,
                    lora_o, ws, ctx, stream, o_opts);
                if (!os.ok()) return os;
            }
        }

        const DirectHyperMixSiteParams mlp_site = make_site_params(
            st, l.w_mlp_hc_down, l.w_mlp_hc_up, l.w_mlp_hc_inject, l.p_mlp_hc_norm, true, ctx);
        DirectHyperApplyMixStage mlp_stage = DirectHyperApplyMixStage::None;
        if (tp_on) {
            auto fused_norm = tp->combine_hyper_apply(
                sublayer_out, h, cur_hyper, w, cur_inject, hc, next_hyper, w,
                rows, hc, h, UINT32_MAX, mlp_site.norm_weight, normed_buf, w, st.eps, stream);
            if (!fused_norm.ok()) return fused_norm.status();
            mlp_stage = fused_norm.value() ? DirectHyperApplyMixStage::ApplyNorm
                                           : DirectHyperApplyMixStage::ApplyOnly;
        } else {
            auto fused_st = direct_hyper_apply_rmsnorm_mix_fused(
                cur_hyper, w, sublayer_out, h, cur_inject, hc,
                next_hyper, w, normed_buf, w, down_scratch, lr, inj_lin_scratch, hc,
                mixed_buf, h, next_inject, hc, rows, UINT32_MAX, mlp_site, ctx, stream);
            if (!fused_st.ok()) return fused_st.status();
            mlp_stage = fused_st.value();
            if (mlp_stage == DirectHyperApplyMixStage::None) {
                Status as = direct_hyper_apply(
                    cur_hyper, w, sublayer_out, h, cur_inject, hc, next_hyper, w,
                    rows, hc, h, UINT32_MAX, ctx, stream);
                if (!as.ok()) return as;
                mlp_stage = DirectHyperApplyMixStage::ApplyOnly;
            }
        }
        std::swap(cur_hyper, next_hyper);
        std::swap(cur_inject, next_inject);

        hs = finish_hyper_mix_from_stage(
            mlp_stage, cur_hyper, normed_buf, down_scratch, inj_lin_scratch,
            mixed_buf, cur_inject, rows, mlp_site, ws, ctx, stream);
        if (!hs.ok()) return hs;

        {
            DirectWorkspace::Scope moe_scope(ws);
            const uint32_t experts = st.global_experts;
            const uint32_t top_k = st.top_k;
            auto logits_r = ws.alloc<float>(static_cast<uint64_t>(rows) * experts);
            if (!logits_r.ok()) return logits_r.status();
            const auto lora_router = has_lora
                ? resolve_lora_spec(lora_slots->moe_router, true, extra_e, is_coda) : LoraExecSpec{};
            Status ms = run_linear_maybe_lora(
                ctx.weights[l.router], mixed_buf, h, logits_r.value(), RT::ValueDType::F32,
                experts, rows, lora_router, ws, ctx, stream);
            if (!ms.ok()) return ms;

            float* shared_logit = nullptr;
            if (l.owns_shared && l.shared_gate != RT::kNoWeight) {
                auto sl_r = ws.alloc<float>(rows);
                if (!sl_r.ok()) return sl_r.status();
                shared_logit = sl_r.value();
                ms = direct_linear(ctx.weights[l.shared_gate], mixed_buf, h, shared_logit,
                                   RT::ValueDType::F32, 1u, rows, ctx, stream);
                if (!ms.ok()) return ms;
            }

            const int32_t* slot_map = l.p_expert_slot_map != RT::kNoParameter
                ? static_cast<const int32_t*>(ctx.host_parameters[l.p_expert_slot_map].device_ptr)
                : nullptr;
            uint32_t* route_freq = l.p_route_freq != RT::kNoParameter
                ? reinterpret_cast<uint32_t*>(
                      const_cast<void*>(ctx.host_parameters[l.p_route_freq].device_ptr))
                : nullptr;
            ms = direct_moe_plan(logits_r.value(), experts, moe_plan, slot_map, route_freq,
                                 ctx, stream);
            if (!ms.ok()) return ms;

            const uint64_t expert_out_min =
                static_cast<uint64_t>(moe_plan.row_capacity) * h * sizeof(bf16_t);
            const uint64_t pk_bytes =
                (static_cast<uint64_t>(rows) * top_k * h * sizeof(bf16_t) + 255ull) & ~255ull;
            const uint64_t meta_bytes =
                ((static_cast<uint64_t>(moe_plan.row_capacity) * sizeof(int32_t) + 255ull) & ~255ull) +
                ((static_cast<uint64_t>(rows) * top_k * sizeof(float) + 255ull) & ~255ull) +
                static_cast<uint64_t>(rows) * sizeof(uint32_t);
            const uint64_t expert_out_bytes = std::max(expert_out_min, pk_bytes + meta_bytes);
            auto expert_out_r = ws.alloc_bytes(expert_out_bytes, 256u);
            if (!expert_out_r.ok()) return expert_out_r.status();
            auto* expert_out = reinterpret_cast<bf16_t*>(expert_out_r.value());

            bf16_t* shared_out = nullptr;
            const bool include_shared = l.owns_shared && l.shared_gate != RT::kNoWeight;
            if (include_shared) {
                auto so_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
                if (!so_r.ok()) return so_r.status();
                shared_out = so_r.value();
            }

            const RT::WeightSlot* w_gh =
                l.gate_experts_host != RT::kNoWeight ? &ctx.weights[l.gate_experts_host] : nullptr;
            const RT::WeightSlot* w_uh =
                l.up_experts_host != RT::kNoWeight ? &ctx.weights[l.up_experts_host] : nullptr;
            const RT::WeightSlot* w_dh =
                l.down_experts_host != RT::kNoWeight ? &ctx.weights[l.down_experts_host] : nullptr;

            const uint64_t aligned_used = DirectWorkspace::align_up(ws.used(), 256u);
            if (aligned_used > ws.capacity()) {
                return Status::insufficient_memory("qwen4 direct moe scratch exhausted",
                                                   __FILE__, __LINE__);
            }
            const uint64_t pad = aligned_used - ws.used();
            auto ffn_base_r = ws.alloc_bytes(pad, 1u);
            if (!ffn_base_r.ok()) return ffn_base_r.status();
            const uint64_t ffn_scratch_bytes = ws.remaining();
            uint8_t* ffn_scratch_base = ffn_base_r.value() + pad;
            const bool allow_down_pack = !tp_on && w_gh == nullptr;
            ms = direct_moe_routed_ffn(
                mixed_buf, h, moe_plan,
                ctx.weights[l.gate_experts], ctx.weights[l.up_experts], ctx.weights[l.down_experts],
                w_gh, w_uh, w_dh,
                expert_out, h, expert_out_bytes,
                ffn_scratch_base, ffn_scratch_bytes,
                allow_down_pack, ctx, stream);
            if (!ms.ok()) return ms;

            if (include_shared) {
                DirectWorkspace::Scope sh_scope(ws);
                const uint32_t si = l.shared_intermediate;
                auto sg_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * si);
                auto su_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * si);
                if (!sg_r.ok()) return sg_r.status();
                if (!su_r.ok()) return su_r.status();
                const auto& w_sg = ctx.weights[l.shared_gate_proj];
                const auto& w_su = ctx.weights[l.shared_up_proj];
                const auto& w_sd = ctx.weights[l.shared_down_proj];
                const auto lora_sg = has_lora
                    ? resolve_lora_spec(lora_slots->shared_gate, true, extra_e, is_coda) : LoraExecSpec{};
                const auto lora_su = has_lora
                    ? resolve_lora_spec(lora_slots->shared_up, true, extra_e, is_coda) : LoraExecSpec{};
                const auto lora_sd = has_lora
                    ? resolve_lora_spec(lora_slots->shared_down, true, extra_e, is_coda) : LoraExecSpec{};

                bool sh_grouped = false;
                if (!lora_sg.active() && !lora_su.active()) {
                    DirectExl3GroupTarget stargets[2] = {
                        {&w_sg, sg_r.value(), si},
                        {&w_su, su_r.value(), si},
                    };
                    auto grp = direct_exl3_grouped_projections(
                        mixed_buf, h, rows, 2u, stargets, ctx, stream);
                    if (!grp.ok()) return grp.status();
                    sh_grouped = grp.value();
                }
                if (!sh_grouped) {
                    DirectLinearOptions sopt{};
                    const uint64_t sqbytes = direct_activation_quant_workspace_bytes(w_sg, rows);
                    DirectWorkspace::Scope sqs(ws);
                    if (sqbytes > 0u) {
                        auto sqw = ws.alloc_bytes(sqbytes);
                        if (!sqw.ok()) return sqw.status();
                        sopt.act_quant_workspace = sqw.value();
                        sopt.act_quant_max_rows = rows;
                        Status qst = direct_quantize_activation_for_weight(
                            w_sg, mixed_buf, h, sqw.value(), rows, rows, stream);
                        if (!qst.ok()) return qst;
                        sopt.act_quant_prequantized = true;
                    }
                    ms = run_linear_maybe_lora(
                        w_sg, mixed_buf, h, sg_r.value(), RT::ValueDType::BF16, si, rows,
                        lora_sg, ws, ctx, stream, sopt);
                    if (!ms.ok()) return ms;
                    ms = run_linear_maybe_lora(
                        w_su, mixed_buf, h, su_r.value(), RT::ValueDType::BF16, si, rows,
                        lora_su, ws, ctx, stream, sopt);
                    if (!ms.ok()) return ms;
                }

                const uint32_t max_sw_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
                const uint32_t min_sw_prefill_rows = ctx.use_batched_exl3 ? 32u : 256u;
                const auto sd_layout = kernel::exl3_detail::mul24::make_workspace_layout(
                    rows, h, si, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
                const bool sw_decode_prod =
                    rows <= max_sw_rows && exl3_producer_weight_ok(w_sd);
                const bool sw_prefill_prod =
                    rows >= min_sw_prefill_rows && exl3_prefill_rb32_producer_weight_ok(w_sd) &&
                    ctx.exl3_dense != nullptr && ctx.exl3_accum != nullptr;
                const bool use_sw_prod =
                    !lora_sd.active() && (sw_decode_prod || sw_prefill_prod) &&
                    sd_layout.fits && sd_layout.chunk_rows == rows &&
                    (reinterpret_cast<uintptr_t>(sg_r.value()) & 7u) == 0u &&
                    (reinterpret_cast<uintptr_t>(su_r.value()) & 7u) == 0u;
                if (use_sw_prod) {
                    kernel::Exl3SwigluProducer sw_prod{sg_r.value(), su_r.value(), si, si, false};
                    DirectLinearOptions dopt{};
                    dopt.exl3_swiglu = &sw_prod;
                    ms = direct_linear(w_sd, nullptr, si, shared_out, RT::ValueDType::BF16, h,
                                       rows, ctx, stream, dopt);
                    if (!ms.ok()) return ms;
                } else {
                    auto sa_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * si);
                    if (!sa_r.ok()) return sa_r.status();
                    ms = direct_swiglu_bf16(sg_r.value(), si, su_r.value(), si,
                                            sa_r.value(), si, rows, si, stream, false);
                    if (!ms.ok()) return ms;
                    DirectLinearOptions dopt{};
                    const uint64_t dqbytes = direct_activation_quant_workspace_bytes(w_sd, rows);
                    if (dqbytes > 0u) {
                        auto dqw = ws.alloc_bytes(dqbytes);
                        if (!dqw.ok()) return dqw.status();
                        dopt.act_quant_workspace = dqw.value();
                        dopt.act_quant_max_rows = rows;
                    }
                    ms = run_linear_maybe_lora(
                        w_sd, sa_r.value(), si, shared_out, RT::ValueDType::BF16, h, rows,
                        lora_sd, ws, ctx, stream, dopt);
                    if (!ms.ok()) return ms;
                }
            }

            if (tp_on) {
                bool fused_apply = false;
                bool fused_norm = false;
                const bf16_t* nnw = next_after_moe_site != nullptr ? next_after_moe_site->norm_weight : nullptr;
                bf16_t* nno = next_after_moe_site != nullptr ? normed_buf : nullptr;
                auto tp_moe = tp->try_combine_moe_fused(
                    moe_plan, expert_out, h, true, shared_out, h, shared_logit, 1u,
                    include_shared, true, false,
                    sublayer_out, h, cur_hyper, w, cur_inject, hc, next_hyper, w,
                    hc, h, l.cvec_layer, nnw, nno, w, st.eps,
                    fused_apply, fused_norm, stream);
                if (!tp_moe.ok()) return tp_moe.status();
                if (tp_moe.value()) {
                    if (!fused_apply) {
                        Status as = direct_hyper_apply(
                            cur_hyper, w, sublayer_out, h, cur_inject, hc, next_hyper, w,
                            rows, hc, h, l.cvec_layer, ctx, stream);
                        if (!as.ok()) return as;
                    }
                    out_after_moe_stage = fused_norm ? DirectHyperApplyMixStage::ApplyNorm
                                                     : DirectHyperApplyMixStage::None;
                } else {
                    const std::size_t cbytes = static_cast<std::size_t>(rows) * h * sizeof(bf16_t);
                    Status pst = tp->arm_peer_write(cbytes, stream);
                    if (!pst.ok()) return pst;
                    Status cs = direct_moe_combine(
                        moe_plan, expert_out, h, true, shared_out, h, shared_logit, 1u,
                        include_shared, true, false, sublayer_out, h, h, ctx, stream,
                        kDirectTpPeerSlot);
                    if (!cs.ok()) return cs;
                    auto ha = tp->combine_hyper_apply(
                        sublayer_out, h, cur_hyper, w, cur_inject, hc, next_hyper, w,
                        rows, hc, h, l.cvec_layer, nnw, nno, w, st.eps, stream);
                    if (!ha.ok()) return ha.status();
                    out_after_moe_stage = ha.value() ? DirectHyperApplyMixStage::ApplyNorm
                                                     : DirectHyperApplyMixStage::None;
                }
                std::swap(cur_hyper, next_hyper);
            } else {
                DirectHyperMixSiteParams apply_only_site{};
                apply_only_site.hc = hc;
                apply_only_site.hidden = h;
                const DirectHyperMixSiteParams* site_for_fuse =
                    next_after_moe_site != nullptr ? next_after_moe_site : &apply_only_site;
                auto fused_mc = direct_moe_combine_hyper_apply_fused(
                    moe_plan, expert_out, h, true, shared_out, h, shared_logit, 1u,
                    include_shared, true, false,
                    cur_hyper, w, cur_inject, hc, next_hyper, w,
                    next_after_moe_site != nullptr ? normed_buf : nullptr, w,
                    down_scratch, lr, inj_lin_scratch, hc, mixed_buf, h, next_inject, hc,
                    l.cvec_layer, site_for_fuse, ctx, stream);
                if (!fused_mc.ok()) return fused_mc.status();
                const DirectHyperApplyMixStage stage = fused_mc.value();
                if (stage == DirectHyperApplyMixStage::None) {
                    Status cs = direct_moe_combine(
                        moe_plan, expert_out, h, true, shared_out, h, shared_logit, 1u,
                        include_shared, true, false, sublayer_out, h, h, ctx, stream);
                    if (!cs.ok()) return cs;
                    Status as = direct_hyper_apply(
                        cur_hyper, w, sublayer_out, h, cur_inject, hc, next_hyper, w,
                        rows, hc, h, l.cvec_layer, ctx, stream);
                    if (!as.ok()) return as;
                    out_after_moe_stage = DirectHyperApplyMixStage::None;
                } else {
                    out_after_moe_stage = (next_after_moe_site != nullptr)
                        ? stage
                        : DirectHyperApplyMixStage::None;
                }
                std::swap(cur_hyper, next_hyper);
                if (out_after_moe_stage == DirectHyperApplyMixStage::Complete) {
                    std::swap(cur_inject, next_inject);
                }
            }
        }

        if (record_taps && !st.hidden_taps.empty()) {
            for (std::size_t t = 0u; t < st.hidden_taps.size(); ++t) {
                if (st.hidden_taps[t] != li) continue;
                auto* tap_dst = static_cast<bf16_t*>(ctx.external_outputs[4u + t]);
                if (tap_dst == nullptr) {
                    return Status::invalid_state("qwen4 direct: null hidden tap buffer",
                                                 __FILE__, __LINE__);
                }
                Status ts = direct_mean_streams(cur_hyper, w, tap_dst, h, rows, hc, h, stream);
                if (!ts.ok()) return ts;
                break;
            }
        }
        return Status::make_ok();
    };

    const DirectHyperMixSiteParams final_mixer_site = make_site_params(
        st, st.w_mixer_down, st.w_mixer_up, RT::kNoWeight, st.p_mixer_norm, false, ctx);
    DirectHyperApplyMixStage final_mixer_stage = DirectHyperApplyMixStage::None;

    const auto has_tap_on = [&](uint32_t li) -> bool {
        for (uint32_t t : st.hidden_taps) {
            if (t == li) return true;
        }
        return false;
    };

    const uint32_t nlayers = static_cast<uint32_t>(st.layers.size());
    if (!st.use_loop) {
        for (uint32_t li = 0u; li < nlayers; ++li) {
            DirectHyperMixSiteParams next_site_storage{};
            const DirectHyperMixSiteParams* next_site_ptr = nullptr;
            if (!has_tap_on(li)) {
                if (li + 1u < nlayers) {
                    if (!st.layers[li + 1u].has_ple) {
                        const auto& nl = st.layers[li + 1u];
                        next_site_storage = make_site_params(
                            st, nl.w_attn_hc_down, nl.w_attn_hc_up, nl.w_attn_hc_inject,
                            nl.p_attn_hc_norm, true, ctx);
                        next_site_ptr = &next_site_storage;
                    }
                } else {
                    next_site_ptr = &final_mixer_site;
                }
            }
            DirectHyperApplyMixStage after_stage = DirectHyperApplyMixStage::None;
            Status lst = run_layer(li, true, nullptr, 0u, false, next_site_ptr, after_stage);
            if (!lst.ok()) return lst;
            if (li + 1u < nlayers) {
                pending_attn_stage = after_stage;
            } else {
                final_mixer_stage = after_stage;
            }
        }
    } else {
        for (uint32_t li = 0u; li < st.core_start; ++li) {
            DirectHyperApplyMixStage after_stage = DirectHyperApplyMixStage::None;
            Status lst = run_layer(li, true, nullptr, 0u, false, nullptr, after_stage);
            if (!lst.ok()) return lst;
        }
        auto anchor_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
        auto mprev_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
        auto s0_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * w);
        if (!anchor_r.ok()) return anchor_r.status();
        if (!mprev_r.ok()) return mprev_r.status();
        if (!s0_r.ok()) return s0_r.status();
        bf16_t* anchor = anchor_r.value();
        bf16_t* m_prev = mprev_r.value();
        bf16_t* s_0 = s0_r.value();
        const size_t wbytes = static_cast<size_t>(rows) * w * sizeof(bf16_t);
        if (hipMemcpyAsync(anchor, cur_hyper, wbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(m_prev, cur_hyper, wbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            return Status::hip_error("qwen4 looped anchor copy",
                                     hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
        }
        for (uint32_t pass = 0u; pass < st.loop_depth; ++pass) {
            const uint32_t extra_e = pass > 0u ? (pass - 1u) : 0u;
            if (pass > 0u) {
                if (hipMemcpyAsync(m_prev, cur_hyper, wbytes, hipMemcpyDeviceToDevice, stream) !=
                    hipSuccess) {
                    return Status::hip_error("qwen4 looped m_prev copy",
                                             hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
                }
                Status wst = direct_looped_workspace_entry(
                    m_prev, w, anchor, w, next_hyper, w,
                    ctx.weights[st.entry_a_w], ctx.weights[st.entry_b_w],
                    static_cast<const float*>(ctx.host_parameters[st.entry_norms_p].device_ptr),
                    static_cast<const float*>(ctx.host_parameters[st.entry_gates_p[extra_e]].device_ptr),
                    w, st.entry_rank, hc, 1u, 1.0e-6f, ctx, stream);
                if (!wst.ok()) return wst;
                std::swap(cur_hyper, next_hyper);
            }
            const bool final_pass = (pass + 1u == st.loop_depth);
            for (uint32_t i = 0u; i < st.core_end - st.core_start; ++i) {
                const uint32_t li = st.core_start + i;
                const LayerLoraSlots* lora_ptr = nullptr;
                if (pass > 0u) {
                    const auto& cs = st.core_steps[i];
                    Status mst = direct_looped_cross_pass_mixer(
                        cur_hyper, w, m_prev, w, next_hyper, w,
                        ctx.weights[cs.mix_a], ctx.weights[cs.mix_b],
                        static_cast<const float*>(ctx.host_parameters[cs.mix_norm].device_ptr),
                        static_cast<const float*>(ctx.host_parameters[cs.mix_gates[extra_e]].device_ptr),
                        w, st.mixer_rank, hc, 1.0e-6f, ctx, stream);
                    if (!mst.ok()) return mst;
                    std::swap(cur_hyper, next_hyper);
                    lora_ptr = &cs.lora;
                }
                DirectHyperApplyMixStage after_stage = DirectHyperApplyMixStage::None;
                Status lst = run_layer(li, final_pass, lora_ptr, extra_e, false, nullptr, after_stage);
                if (!lst.ok()) return lst;
            }
            if (pass == 0u) {
                if (hipMemcpyAsync(s_0, cur_hyper, wbytes, hipMemcpyDeviceToDevice, stream) !=
                    hipSuccess) {
                    return Status::hip_error("qwen4 looped s0 copy",
                                             hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
                }
            }
        }
        if (st.loop_cd_alpha != 0.0f && st.loop_gate_mode != 0u) {
            const bf16_t* cd_ref = st.loop_cd_ref_first ? s_0 : m_prev;
            Status cdst = direct_looped_cd_hidden(
                cur_hyper, w, cd_ref, w, next_hyper, w, w,
                st.loop_cd_alpha, 1.0e-6f, st.loop_gate_mode,
                st.think_start_id, st.think_end_id, ctx, stream);
            if (!cdst.ok()) return cdst;
            std::swap(cur_hyper, next_hyper);
        }
        for (uint32_t li = st.core_end; li < nlayers; ++li) {
            const uint32_t coda_idx = li - st.core_end;
            const LayerLoraSlots* lora_ptr =
                coda_idx < st.coda_layers.size() ? &st.coda_layers[coda_idx] : nullptr;
            DirectHyperApplyMixStage after_stage = DirectHyperApplyMixStage::None;
            Status lst = run_layer(li, true, lora_ptr, 0u, true, nullptr, after_stage);
            if (!lst.ok()) return lst;
        }
    }

    if (st.expose_wide_hidden) {
        const uint32_t wide_idx = 4u + static_cast<uint32_t>(st.hidden_taps.size());
        auto* wide_dst = static_cast<bf16_t*>(ctx.external_outputs[wide_idx]);
        if (wide_dst == nullptr) {
            return Status::invalid_state("qwen4 direct: null wide hidden buffer",
                                         __FILE__, __LINE__);
        }
        const hipError_t werr = hipMemcpyAsync(
            wide_dst, cur_hyper, static_cast<size_t>(rows) * w * sizeof(bf16_t),
            hipMemcpyDeviceToDevice, stream);
        if (werr != hipSuccess) {
            return Status::hip_error("qwen4 direct wide hidden copy",
                                     hipGetErrorString(werr), __FILE__, __LINE__);
        }
    }

    auto* final_hidden_out = static_cast<bf16_t*>(ctx.external_outputs[3]);
    if (final_mixer_stage == DirectHyperApplyMixStage::Complete) {
        const hipError_t cerr = hipMemcpyAsync(
            final_hidden_out, mixed_buf, static_cast<size_t>(rows) * h * sizeof(bf16_t),
            hipMemcpyDeviceToDevice, stream);
        if (cerr != hipSuccess) {
            return Status::hip_error("qwen4 direct final hidden copy",
                                     hipGetErrorString(cerr), __FILE__, __LINE__);
        }
    } else {
        Status hs = finish_hyper_mix_from_stage(
            final_mixer_stage, cur_hyper, normed_buf, down_scratch, inj_lin_scratch,
            final_hidden_out, nullptr, rows, final_mixer_site, ws, ctx, stream);
        if (!hs.ok()) return hs;
    }

    return run_head_tail_impl(st, final_hidden_out, h, ws, ctx, stream, tp);
}

Status qwen4_direct_run_single(
    void* model_state, HostExecutionContext& ctx, hipStream_t stream) {
    return run_qwen4_body(*static_cast<const Qwen4DirectState*>(model_state), ctx, stream, nullptr);
}

bool qwen4_direct_attention_plan_sig(
    void* model_state,
    const HostExecutionContext& ctx,
    bool use_prefill,
    uint32_t& out_key) {
    const auto& st = *static_cast<const Qwen4DirectState*>(model_state);
    uint32_t first_attn = UINT32_MAX;
    bool has_block_mask = false;
    uint32_t block_size = 0u;
    uint32_t mask_stride = 0u;
    for (const auto& l : st.layers) {
        if (!l.is_gdn) {
            first_attn = 0u;
            if (!l.dense_attention) {
                has_block_mask = true;
                block_size = st.qsa_compress_ratio;
                mask_stride = st.mask_bytes;
            } else if (st.is_mtp) {
                has_block_mask = true;
                block_size = 4u;
                mask_stride = st.mtp_mask_bytes;
            }
            break;
        }
    }
    if (first_attn == UINT32_MAX) {
        out_key = 0u;
        return true;
    }
    DirectPagedAttentionRequest req{};
    req.layer = first_attn;
    req.output_dtype = RT::ValueDType::F32;
    req.q_features = st.q_features;
    req.head_dim = st.head_dim;
    req.scale = st.attn_scale;
    if (has_block_mask) {
        req.block_mask = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(256u));
        req.mask_row_stride = mask_stride;
        req.mask_feature_bytes = mask_stride;
        req.mask_block_size = block_size;
        req.qsa_top_k = st.is_mtp ? 0u : st.qsa_top_k;
    }
    auto sig = direct_paged_attention_plan_signature(req, ctx, use_prefill);
    if (!sig.ok()) return false;
    out_key = sig.value();
    return true;
}

Status qwen4_direct_run_tp(
    void* model_state,
    HostExecutionContext& ctx,
    hipStream_t stream,
    RT::TpBarrierHook* barrier,
    int rank) {
    const auto& st = *static_cast<const Qwen4DirectState*>(model_state);
    uint32_t sig = UINT32_MAX;
    const bool use_prefill = ctx.num_prefill_requests != 0u;
    (void)qwen4_direct_attention_plan_sig(model_state, ctx, use_prefill, sig);
    const uint32_t rows = ctx.actual_rows != 0u ? ctx.actual_rows : 1u;
    const uint32_t mo = ctx.actual_outputs != 0u ? ctx.actual_outputs : 1u;
    uint64_t max_bytes = static_cast<uint64_t>(rows) * st.hidden * sizeof(bf16_t);
    if (st.vocab_parallel_lm_head &&
        !(barrier != nullptr && barrier->supports_argmax_reduce() &&
          direct_tp_greedy_argmax_allowed(ctx))) {
        const uint64_t vbytes = static_cast<uint64_t>(mo) * st.out_vocab * sizeof(float);
        if (vbytes > max_bytes) max_bytes = vbytes;
    }
    struct BodyCtx {
        const Qwen4DirectState* state;
        HostExecutionContext* ctx;
    } bctx{&st, &ctx};
    return direct_tp_execute(
        ctx, barrier, rank, st.out_vocab, st.tp_barriers, max_bytes, sig, stream,
        [](void* opaque, DirectTpSession& session, hipStream_t s) -> Status {
            auto* b = static_cast<BodyCtx*>(opaque);
            return run_qwen4_body(*b->state, *b->ctx, s, &session);
        },
        &bctx);
}

Status qwen4_direct_qsa_replay(
    void* model_state, HostExecutionContext& ctx, hipStream_t stream) {
    const auto& st = *static_cast<const Qwen4DirectState*>(model_state);
    if (ctx.spec.qsa_replay.rows == 0u) return Status::make_ok();
    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(st.qsa_replay_k_norm_params.size()); ++idx) {
        const auto& p = ctx.host_parameters[st.qsa_replay_k_norm_params[idx]];
        Status s = direct_qsa_key_cache(
            nullptr, st.qsa_head_dim, static_cast<const bf16_t*>(p.device_ptr), p.elements,
            idx, st.qsa_compress_ratio, st.qsa_blocks, st.rotary_dim, st.rope_theta, 1.0f,
            ctx, stream);
        if (!s.ok()) return s;
    }
    return Status::make_ok();
}

void qwen4_direct_disable_vocab_parallel_lm_head(
    void* model_state, uint32_t local_vocab) noexcept {
    if (model_state == nullptr) return;
    auto* st = static_cast<Qwen4DirectState*>(model_state);
    st->vocab_parallel_lm_head = false;
    st->out_vocab = local_vocab;
    st->lm_local_cols = local_vocab;
    const uint32_t total_executed_layers = st->use_loop
        ? (static_cast<uint32_t>(st->layers.size()) +
           (st->loop_depth - 1u) * (st->core_end - st->core_start))
        : static_cast<uint32_t>(st->layers.size());
    st->tp_barriers = 2u * total_executed_layers;
}

uint64_t estimate_qwen4_workspace_bytes(
    const Qwen4DirectState& st,
    uint32_t max_rows,
    uint32_t max_outputs,
    const std::vector<RT::WeightSlot>& weights) {
    const uint64_t r = std::max<uint64_t>(max_rows, 16u);
    const uint64_t mo = std::max<uint64_t>(max_outputs, 16u);
    const uint64_t w = st.stream_width;
    const uint64_t h = st.hidden;
    const uint64_t lr = st.lowrank;
    const uint64_t hc = st.hc;
    auto align = [](uint64_t v) { return (v + 255ull) & ~255ull; };

    uint64_t base = 0u;
    base += 3u * align(r * w * 2u);
    base += align(r * lr * 2u);
    base += 3u * align(r * hc * 2u);
    base += 2u * align(r * h * 2u);
    if (st.use_loop) {
        base += 3u * align(r * w * 2u);
    }
    base += align(RT::MoePlanScratch::make(static_cast<uint32_t>(r), st.global_experts, st.top_k).bytes());

    uint64_t ple_peak = 0u;
    if (st.has_ple) {
        ple_peak = 7u * align(r * w * 2u) + align(r * h * 2u) + 3u * align(r * hc * 2u);
    }

    uint64_t gdn_peak = 0u;
    if (st.gdn_conv_features != 0u) {
        gdn_peak = 3u * align(r * st.gdn_conv_features * 2u) +
                   align(r * st.gdn_val_features * 2u) +
                   2u * align(r * st.gdn_val_heads * 2u) +
                   3u * align(r * st.gdn_qk_features * 4u) +
                   3u * align(r * st.gdn_val_features * 4u) +
                   align(r * st.gdn_val_features * 2u);
    }

    const uint64_t qf = st.q_features;
    const uint64_t kvf = st.kv_features;
    uint64_t attn_peak =
        align(r * 2u * qf * 2u) + 3u * align(r * kvf * 2u) +
        3u * align(r * qf * 2u) + 3u * align(r * qf * 4u) +
        align(r * kvf * 4u);
    if (st.qsa_heads != 0u) {
        const uint64_t idx_w = static_cast<uint64_t>(st.qsa_heads) * st.qsa_head_dim;
        attn_peak += align(r * (idx_w + st.qsa_head_dim) * 2u) +
                     2u * align(r * idx_w * 2u) +
                     align(r * st.mask_bytes);
    }

    const uint64_t g_rows =
        RT::grouped_row_capacity(static_cast<uint32_t>(r), {st.global_experts, st.top_k});
    const uint64_t inter = st.local_intermediate;
    const uint64_t expert_out_min = align(g_rows * h * 2u);
    const uint64_t pk_bytes = align(r * st.top_k * h * 2u) +
                              align(g_rows * 4u) + align(r * st.top_k * 4u) + align(r * 4u);
    const uint64_t moe_out_bytes = std::max(expert_out_min, pk_bytes);
    const uint64_t pre_rot_h = align(g_rows * h) + align(g_rows * (h / 128u + 1u) * 4u);
    const uint64_t pre_rot_i = align(g_rows * inter) + align(g_rows * (inter / 128u + 1u) * 4u);
    const uint64_t grouped_quant_h =
        RT::Int8ActivationWorkspaceLayout::make(static_cast<uint32_t>(h), static_cast<uint32_t>(g_rows)).total_bytes;
    const uint64_t grouped_quant_i =
        RT::Int8ActivationWorkspaceLayout::make(static_cast<uint32_t>(inter), static_cast<uint32_t>(g_rows)).total_bytes;
    const uint64_t moe_peak =
        align(r * st.global_experts * 4u) + align(r * 4u) +
        moe_out_bytes + align(r * h * 2u) +
        3u * align(g_rows * inter * 2u) +
        std::max(pre_rot_h + pre_rot_i, std::max(grouped_quant_h, grouped_quant_i)) +
        3u * align(r * st.shared_intermediate * 2u);

    uint64_t max_act_q = 0u;
    for (const auto& ws_slot : weights) {
        const uint64_t qb = direct_activation_quant_workspace_bytes(
            ws_slot, static_cast<uint32_t>(std::max(r, mo)));
        if (qb > max_act_q) max_act_q = qb;
    }

    const uint64_t hc_up_peak = align(r * lr * 2u) + align(r * w * 2u);
    const uint64_t mtp_in_peak = st.is_mtp
        ? (align(r * w * 2u) + 4u * align(r * h * 2u))
        : 0u;

    const uint64_t sub_peak = std::max({ple_peak, gdn_peak, attn_peak, moe_peak, hc_up_peak, mtp_in_peak});
    return align(base + sub_peak + align(max_act_q) + 65536ull);
}

}

bool inspect_qwen4_direct_megakernel_info(
    const void* direct_model_state,
    Qwen4DirectMegakernelInfo& out) noexcept {
    out = Qwen4DirectMegakernelInfo{};
    if (direct_model_state == nullptr) return false;
    const auto* st = static_cast<const Qwen4DirectState*>(direct_model_state);
    if (st->magic != kQwen4StateMagic || st->is_mtp) return false;
    out.valid = true;
    out.layer_count = static_cast<uint32_t>(st->layers.size());
    out.hc = st->hc;
    out.hidden = st->hidden;
    out.lowrank = st->lowrank;
    out.experts = st->global_experts;
    out.top_k = st->top_k;
    out.local_intermediate = st->local_intermediate;
    out.shared_intermediate = st->shared_intermediate;
    out.q_heads = st->q_heads;
    out.kv_heads = st->kv_heads;
    out.head_dim = st->head_dim;
    out.rotary_dim = st->rotary_dim;
    out.gdn_key_heads = st->gdn_key_heads;
    out.gdn_val_heads = st->gdn_val_heads;
    out.gdn_key_head_dim = st->gdn_key_head_dim;
    out.gdn_val_head_dim = st->gdn_val_head_dim;
    out.gdn_conv_kernel = st->gdn_conv_kernel;
    out.ple_embed_dim = st->ple_embed_dim;
    out.qsa_heads = st->qsa_heads;
    out.qsa_head_dim = st->qsa_head_dim;
    out.qsa_compress_ratio = st->qsa_compress_ratio;
    out.qsa_max_blocks = st->qsa_blocks;
    out.qsa_top_k = st->qsa_top_k;
    out.mask_bytes = st->mask_bytes;
    out.qsa_scale = st->qsa_scale;
    out.eps = st->eps;
    out.rope_theta = st->rope_theta;
    out.rope_attention_factor = st->rope_attention_factor;
    out.w_embed = st->w_embed;
    out.w_lm_head = st->w_lm_head;
    out.w_mixer_down = st->w_mixer_down;
    out.w_mixer_up = st->w_mixer_up;
    out.p_mixer_norm = st->p_mixer_norm;
    out.has_ple = st->has_ple;
    out.emit_wide_hidden = st->expose_wide_hidden;
    out.use_loop = st->use_loop;
    out.has_host_experts = st->has_host_experts;
    out.vocab_size = st->out_vocab;
    out.lm_local_cols = st->lm_local_cols;
    out.vocab_parallel_lm_head = st->vocab_parallel_lm_head;
    out.layers.resize(st->layers.size());
    for (size_t i = 0u; i < st->layers.size(); ++i) {
        const auto& s = st->layers[i];
        auto& d = out.layers[i];
        d.is_gdn = s.is_gdn;
        d.has_ple = s.has_ple;
        d.state_index = s.megakernel_state_index;
        d.ple_state_index = s.megakernel_ple_state_index;
        d.tap_index = 0xFFu;
        for (size_t t = 0u; t < st->hidden_taps.size(); ++t) {
            if (st->hidden_taps[t] == i) {
                d.tap_index = static_cast<uint8_t>(t);
                break;
            }
        }
        d.w_attn_hc_down = s.w_attn_hc_down;
        d.w_attn_hc_up = s.w_attn_hc_up;
        d.w_attn_hc_inject = s.w_attn_hc_inject;
        d.p_attn_hc_norm = s.p_attn_hc_norm;
        d.w_mlp_hc_down = s.w_mlp_hc_down;
        d.w_mlp_hc_up = s.w_mlp_hc_up;
        d.w_mlp_hc_inject = s.w_mlp_hc_inject;
        d.p_mlp_hc_norm = s.p_mlp_hc_norm;
        if (s.is_gdn) {
            d.w_attn0 = s.gdn_qkv;
            d.w_attn1 = s.gdn_z;
            d.w_attn2 = s.gdn_b;
            d.w_attn3 = s.gdn_a;
            d.w_attn4 = s.gdn_out;
            d.p_attn0 = s.p_conv;
            d.p_attn1 = s.p_dt_bias;
            d.p_attn2 = s.p_a_log;
            d.p_attn3 = s.p_gdn_norm;
        } else {
            d.w_attn0 = s.attn_q;
            d.w_attn1 = s.attn_k;
            d.w_attn2 = s.attn_v;
            d.w_attn3 = s.attn_o;
            d.w_attn4 = s.index_qk;
            d.p_attn0 = s.p_q_norm;
            d.p_attn1 = s.p_k_norm;
            d.p_attn2 = s.p_index_q_norm;
            d.p_attn3 = s.p_index_k_norm;
        }
        d.w_ple_key = s.ple_key;
        d.w_ple_val = s.ple_val;
        d.p_ple_norm_key = s.p_ple_norm_key;
        d.p_ple_norm_query = s.p_ple_norm_query;
        d.p_ple_norm_conv = s.p_ple_norm_conv;
        d.p_ple_conv = s.p_ple_conv;
        d.w_router = s.router;
        d.w_shared_gate = s.shared_gate;
        d.w_shared_gate_proj = s.shared_gate_proj;
        d.w_shared_up_proj = s.shared_up_proj;
        d.w_shared_down_proj = s.shared_down_proj;
        d.w_gate_experts = s.gate_experts;
        d.w_up_experts = s.up_experts;
        d.w_down_experts = s.down_experts;
    }
    out.tap_ext_slots.resize(st->hidden_taps.size());
    for (size_t t = 0u; t < st->hidden_taps.size(); ++t) {
        out.tap_ext_slots[t] = static_cast<uint32_t>(4u + t);
    }
    return true;
}

Status run_qwen4_head_tail_direct(
    const void* direct_model_state,
    const bf16_t* final_hidden,
    uint32_t final_hidden_stride,
    HostExecutionContext& ctx,
    hipStream_t stream,
    RT::TpBarrierHook* tp_barrier,
    int tp_rank) {
    if (direct_model_state == nullptr || final_hidden == nullptr) {
        return Status::invalid_state("qwen4 direct tail: null state or hidden", __FILE__, __LINE__);
    }
    const auto& st = *static_cast<const Qwen4DirectState*>(direct_model_state);
    if (st.magic != kQwen4StateMagic) {
        return Status::invalid_state("qwen4 direct tail: invalid state magic", __FILE__, __LINE__);
    }
    DirectWorkspace ws(ctx.workspace, ctx.workspace_bytes);
    if (tp_barrier != nullptr) {
        DirectTpSession session{ctx, tp_barrier, tp_rank, 0u, 0u, false};
        return run_head_tail_impl(st, final_hidden, final_hidden_stride, ws, ctx, stream, &session);
    }
    return run_head_tail_impl(st, final_hidden, final_hidden_stride, ws, ctx, stream, nullptr);
}

Result<Qwen4DirectBuildResult> build_qwen4_direct_forward(
    const Qwen4TextConfig& config,
    const moe::Qwen4MoeRankWeights& weights,
    const Qwen4DirectOptions& options) {
    const uint32_t hc = static_cast<uint32_t>(config.hc_count);
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t lowrank = static_cast<uint32_t>(config.hc_lowrank);
    const uint32_t stream_width = hc * hidden;
    const uint32_t global_experts = static_cast<uint32_t>(config.ffn.num_experts);
    const uint32_t top_k = static_cast<uint32_t>(config.ffn.num_experts_per_tok);
    const uint32_t intermediate = static_cast<uint32_t>(config.ffn.moe_intermediate_size);
    const uint32_t shared_intermediate =
        static_cast<uint32_t>(config.ffn.shared_expert_intermediate_size);
    const uint32_t vocab = static_cast<uint32_t>(config.vocab_size);
    if (hc == 0u || hidden == 0u || lowrank == 0u || global_experts == 0u || top_k == 0u) {
        return Status::invalid_argument("Qwen4 direct geometry is empty", __FILE__, __LINE__);
    }
    if (weights.layers.size() != config.num_hidden_layers ||
        weights.ffn.size() != config.num_hidden_layers || weights.layers.empty()) {
        return Status::invalid_argument("Qwen4 direct layer count mismatch", __FILE__, __LINE__);
    }
    const uint32_t tp_size = options.tp_size == 0u ? 1u : options.tp_size;
    const uint32_t loop_depth = options.loop_depth == 0u ? 1u : options.loop_depth;
    const bool use_loop = loop_depth > 1u;
    const Qwen4LoopedAdapterWeights* adapter = options.looped_adapter;
    if (use_loop) {
        if (adapter == nullptr || !adapter->active()) {
            return Status::invalid_argument("Qwen4 loop_depth > 1 requires looped adapter",
                                            __FILE__, __LINE__);
        }
        if (adapter->loop_depth != 0u && adapter->loop_depth != loop_depth) {
            return Status::invalid_argument("Qwen4 looped adapter depth mismatch",
                                            __FILE__, __LINE__);
        }
        if (adapter->meta.core_end > weights.layers.size() ||
            adapter->meta.coda_lora_layers > weights.layers.size() - adapter->meta.core_end ||
            adapter->meta.hc_count != hc || adapter->meta.hidden_size != hidden ||
            adapter->meta.core_start >= adapter->meta.core_end ||
            adapter->core_steps.size() != adapter->meta.core_end - adapter->meta.core_start ||
            adapter->coda_layers.size() != adapter->meta.coda_lora_layers ||
            adapter->entry_gates.size() < loop_depth - 1u) {
            return Status::invalid_argument("Qwen4 looped adapter mismatch", __FILE__, __LINE__);
        }
        for (uint32_t l = adapter->meta.core_start; l < adapter->meta.core_end; ++l) {
            if (adapter->core_steps[l - adapter->meta.core_start].mix_gates.size() <
                loop_depth - 1u) {
                return Status::invalid_argument("Qwen4 mixer gate count mismatch",
                                                __FILE__, __LINE__);
            }
            if (weights.layers[l].ple.present) {
                return Status::unsupported("Qwen4 looped core cannot include PLE layers",
                                           __FILE__, __LINE__);
            }
        }
    }

    const bool mod4_experts =
        weights.ffn[0].gate_experts.exl3_mod4_packed != 0u &&
        shelf::quantization::exl3::exl3_mod4_needed(intermediate, tp_size);
    if (intermediate == 0u || (!mod4_experts && (intermediate % tp_size) != 0u)) {
        return Status::unsupported("Qwen4 routed expert intermediate size must divide by tp_size",
                                   __FILE__, __LINE__);
    }
    const uint32_t local_intermediate = mod4_experts
        ? shelf::quantization::exl3::exl3_mod4_max_local_width(intermediate, tp_size)
        : (intermediate / tp_size);

    auto divide_heads = [&](std::size_t heads, const char* what) -> Result<uint32_t> {
        if (heads == 0u || (heads % tp_size) != 0u) return Status::unsupported(what, __FILE__, __LINE__);
        return static_cast<uint32_t>(heads / tp_size);
    };
    auto divide_kv_heads = [&](std::size_t heads, const char* what) -> Result<uint32_t> {
        if (heads == 0u) return Status::unsupported(what, __FILE__, __LINE__);
        if ((heads % tp_size) == 0u) return static_cast<uint32_t>(heads / tp_size);
        if (heads < tp_size && (tp_size % heads) == 0u) return 1u;
        return Status::unsupported(what, __FILE__, __LINE__);
    };
    auto local_q = divide_heads(config.num_attention_heads, "Qwen4 num_attention_heads");
    if (!local_q.ok()) return local_q.status();
    auto local_kv = divide_kv_heads(config.num_key_value_heads, "Qwen4 num_key_value_heads");
    if (!local_kv.ok()) return local_kv.status();
    auto local_gk = divide_heads(config.linear_num_key_heads, "Qwen4 linear_num_key_heads");
    if (!local_gk.ok()) return local_gk.status();
    auto local_gv = divide_heads(config.linear_num_value_heads, "Qwen4 linear_num_value_heads");
    if (!local_gv.ok()) return local_gv.status();

    for (std::size_t li = 0u; li < weights.layers.size(); ++li) {
        if (weights.ffn[li].num_experts != global_experts) {
            return Status::invalid_argument("Qwen4 expert count differs from config",
                                            __FILE__, __LINE__);
        }
    }

    auto state = std::make_shared<Qwen4DirectState>();
    state->is_mtp = false;
    state->hc = hc;
    state->hidden = hidden;
    state->lowrank = lowrank;
    state->stream_width = stream_width;
    state->vocab_size = vocab;
    state->out_vocab = vocab;
    state->global_experts = global_experts;
    state->top_k = top_k;
    state->local_intermediate = local_intermediate;
    state->shared_intermediate = shared_intermediate;
    state->q_heads = local_q.value();
    state->kv_heads = local_kv.value();
    state->head_dim = static_cast<uint32_t>(config.attention_head_dim);
    state->eps = config.rms_norm_eps != 0.0f ? config.rms_norm_eps : 1e-6f;
    state->rope_theta = config.rope_theta != 0.0f ? config.rope_theta : 10000000.0f;
    const float partial = config.partial_rotary_factor != 0.0f ? config.partial_rotary_factor : 0.25f;
    state->rotary_dim = static_cast<uint32_t>(static_cast<double>(state->head_dim) * partial);
    state->rope_attention_factor = options.rope_attention_factor;
    state->q_features = state->q_heads * state->head_dim;
    state->kv_features = state->kv_heads * state->head_dim;
    state->attn_scale = 1.0f / std::sqrt(static_cast<float>(state->head_dim));

    state->gdn_key_heads = local_gk.value();
    state->gdn_val_heads = local_gv.value();
    state->gdn_key_head_dim = static_cast<uint32_t>(config.linear_key_head_dim);
    state->gdn_val_head_dim = static_cast<uint32_t>(config.linear_value_head_dim);
    state->gdn_conv_kernel = static_cast<uint32_t>(config.linear_conv_kernel_dim);
    state->gdn_qk_features = state->gdn_key_heads * state->gdn_key_head_dim;
    state->gdn_val_features = state->gdn_val_heads * state->gdn_val_head_dim;
    state->gdn_conv_features = 2u * state->gdn_qk_features + state->gdn_val_features;
    state->gdn_q_scale = 1.0f / std::sqrt(static_cast<float>(state->gdn_key_head_dim));

    const uint32_t max_context = options.max_context_tokens != 0u ? options.max_context_tokens : 512u;
    const uint32_t index_comp = static_cast<uint32_t>(config.indexer.compress_ratio);
    const uint32_t index_budget = static_cast<uint32_t>(config.indexer.budget);
    const uint32_t index_blocks =
        index_comp != 0u ? (1u + (max_context - 1u) / index_comp) : 0u;
    state->qsa_heads = static_cast<uint32_t>(config.indexer.n_heads);
    state->qsa_head_dim = static_cast<uint32_t>(config.indexer.head_dim);
    state->qsa_compress_ratio = index_comp;
    state->qsa_blocks = index_blocks;
    state->qsa_top_k = index_comp != 0u ? std::min(index_budget / index_comp, index_blocks) : 0u;
    state->mask_bytes = RT::qsa_mask_bytes_for_blocks(index_blocks);
    state->qsa_scale = state->qsa_head_dim != 0u
        ? 1.0f / std::sqrt(static_cast<float>(state->qsa_head_dim))
        : 0.0f;

    state->ple_embed_dim = static_cast<uint32_t>(config.ple.embed_dim);
    state->has_ple = std::any_of(weights.layers.begin(), weights.layers.end(),
                                 [](const Qwen4LayerWeights& lw) { return lw.ple.present; });
    state->has_host_experts = weights.host_experts != 0u;
    state->expose_wide_hidden = options.expose_wide_hidden;
    state->max_batch_rows = std::max(options.max_batch_rows, 16u);

    for (std::size_t t = 0u; t < options.hidden_taps.size(); ++t) {
        if (options.hidden_taps[t] >= weights.layers.size()) {
            return Status::invalid_argument("Qwen4 direct hidden tap out of range", __FILE__, __LINE__);
        }
        for (std::size_t u = 0u; u < t; ++u) {
            if (options.hidden_taps[u] == options.hidden_taps[t]) {
                return Status::invalid_argument("Qwen4 direct duplicate hidden tap", __FILE__, __LINE__);
            }
        }
        state->hidden_taps.push_back(options.hidden_taps[t]);
    }

    Qwen4DirectBuildResult out;
    bool needs_exl3 = false;
    bool has_hc_int8 = false;
    auto add_weight = [&](const MatrixWeight& mw) -> uint32_t {
        auto slot = make_weight_slot(mw);
        if (slot.format == ::shelf::quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        out.weights.push_back(slot);
        return static_cast<uint32_t>(out.weights.size() - 1u);
    };
    auto add_hc_weight = [&](const MatrixWeight& mw) -> uint32_t {
        auto slot = make_weight_slot(mw);
        if (slot.format == ::shelf::quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        if (slot.format == ::shelf::quantization::WeightFormat::Int8W32 && slot.prefill_w8a8) {
            has_hc_int8 = true;
        }
        out.weights.push_back(slot);
        return static_cast<uint32_t>(out.weights.size() - 1u);
    };
    auto reg_param = [&](const gpu::Tensor& t) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        s.elements = tensor_elements(t);
        s.dtype = t.element_size() == 2 ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        out.parameters.push_back(s);
        return static_cast<uint32_t>(out.parameters.size() - 1u);
    };
    auto reg_raw_param = [&](const void* ptr, uint32_t elements, RT::ValueDType dtype) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = ptr;
        s.elements = elements;
        s.dtype = dtype;
        out.parameters.push_back(s);
        return static_cast<uint32_t>(out.parameters.size() - 1u);
    };

    state->w_embed = add_weight(weights.embed_tokens);
    state->w_lm_head = add_weight(weights.lm_head);
    const uint32_t lm_tp_size = options.lm_head_tp_size != 0u ? options.lm_head_tp_size : tp_size;
    const uint32_t lm_tp_rank = options.lm_head_tp_size != 0u ? options.lm_head_tp_rank : options.tp_rank;
    const auto lm_parallel = vocab_parallel_head(weights.lm_head, lm_tp_size, lm_tp_rank, vocab);
    if (lm_parallel.sharded) {
        state->vocab_parallel_lm_head = true;
        state->lm_local_cols = weights.lm_head.rows;
        out.weights[state->w_lm_head].output_col_offset = lm_parallel.col_offset;
        out.weights[state->w_lm_head].output_col_total = vocab;
    }

    state->layers.resize(weights.layers.size());
    uint32_t mk_gdn = 0u;
    uint32_t mk_qsa = 0u;
    uint32_t mk_ple = 0u;
    bool has_qsa = false;

    for (std::size_t li = 0u; li < weights.layers.size(); ++li) {
        const auto& lw = weights.layers[li];
        const auto& ffn = weights.ffn[li];
        auto& dst = state->layers[li];
        dst.is_gdn = lw.attention.is_gdn;
        dst.dense_attention = false;
        dst.has_ple = lw.ple.present;
        dst.cvec_layer = options.enable_cvec ? static_cast<uint32_t>(li) : UINT32_MAX;

        if (lw.attention.is_gdn) {
            dst.gdn_qkv = add_weight(lw.attention.in_proj_qkv);
            dst.gdn_z = add_weight(lw.attention.in_proj_z);
            dst.gdn_b = add_weight(lw.attention.in_proj_b);
            dst.gdn_a = add_weight(lw.attention.in_proj_a);
            dst.gdn_out = add_weight(lw.attention.out_proj);
            dst.megakernel_state_index = mk_gdn++;
        } else {
            has_qsa = true;
            dst.attn_q = add_weight(lw.attention.q_proj);
            dst.attn_k = add_weight(lw.attention.k_proj);
            dst.attn_v = add_weight(lw.attention.v_proj);
            dst.attn_o = add_weight(lw.attention.o_proj);
            dst.index_qk = add_weight(lw.attention.index_qk_proj);
            dst.megakernel_state_index = mk_qsa++;
        }
        dst.router = add_weight(ffn.router);
        if (ffn.shared_gate.rows != 0u) {
            dst.shared_gate = add_weight(ffn.shared_gate);
            dst.shared_gate_proj = add_weight(ffn.shared_gate_proj);
            dst.shared_up_proj = add_weight(ffn.shared_up_proj);
            dst.shared_down_proj = add_weight(ffn.shared_down_proj);
        }
        const bool shared_sharded = ffn.shared_gate_proj.partition.has_value();
        dst.shared_intermediate = shared_sharded ? ffn.shared_gate_proj.rows : shared_intermediate;
        dst.owns_shared = qwen4_layer_owns_shared_expert(shared_sharded, options.tp_rank);

        dst.gate_experts = add_weight(ffn.gate_experts);
        dst.up_experts = add_weight(ffn.up_experts);
        dst.down_experts = add_weight(ffn.down_experts);
        if (weights.host_experts != 0u) {
            dst.gate_experts_host = add_weight(ffn.gate_experts_host);
            dst.up_experts_host = add_weight(ffn.up_experts_host);
            dst.down_experts_host = add_weight(ffn.down_experts_host);
        }
        if (lw.ple.present) {
            dst.ple_key = add_weight(lw.ple.key_proj);
            dst.ple_val = add_weight(lw.ple.value_proj);
            dst.megakernel_ple_state_index = mk_ple++;
        }

        if (weights.host_experts != 0u) {
            if (weights.expert_slot_map.ndim() != 2u ||
                weights.expert_route_freq.ndim() != 2u ||
                weights.expert_slot_map.dim(0) < weights.layers.size() ||
                weights.expert_route_freq.dim(0) < weights.layers.size() ||
                weights.expert_slot_map.dim(1) != global_experts ||
                weights.expert_route_freq.dim(1) != global_experts) {
                return Status::invalid_argument("Qwen4 expert residency map missing",
                                                __FILE__, __LINE__);
            }
            dst.p_expert_slot_map = reg_raw_param(
                weights.expert_slot_map.data<int32_t>() + li * global_experts,
                global_experts, RT::ValueDType::I32);
            dst.p_route_freq = reg_raw_param(
                weights.expert_route_freq.data<int32_t>() + li * global_experts,
                global_experts, RT::ValueDType::I32);
        }
        dst.p_attn_hc_norm = reg_param(lw.attn_hyper_connection.hc_norm);
        dst.p_mlp_hc_norm = reg_param(lw.mlp_hyper_connection.hc_norm);
        if (lw.attention.is_gdn) {
            dst.p_conv = reg_param(lw.attention.conv1d);
            dst.p_gdn_norm = reg_param(lw.attention.norm);
            dst.p_dt_bias = reg_param(lw.attention.dt_bias);
            dst.p_a_log = reg_param(lw.attention.a_log);
        } else {
            dst.p_q_norm = reg_param(lw.attention.q_norm);
            dst.p_k_norm = reg_param(lw.attention.k_norm);
            dst.p_index_q_norm = reg_param(lw.attention.index_q_layernorm);
            dst.p_index_k_norm = reg_param(lw.attention.index_k_layernorm);
        }
        if (lw.ple.present) {
            dst.p_ple_norm_key = reg_param(lw.ple.norm_key);
            dst.p_ple_norm_query = reg_param(lw.ple.norm_query);
            dst.p_ple_norm_conv = reg_param(lw.ple.norm_conv);
            dst.p_ple_conv = reg_param(lw.ple.conv1d);
        }
    }

    state->w_mixer_down = add_hc_weight(weights.mixer.input_mix_down);
    state->w_mixer_up = add_hc_weight(weights.mixer.input_mix_up);
    state->p_mixer_norm = reg_param(weights.mixer.hc_norm);

    if (use_loop) {
        auto add_f32_weight = [&](const LoopedF32Matrix& matrix) -> uint32_t {
            RT::WeightSlot slot{};
            slot.rows = matrix.rows;
            slot.cols = matrix.cols;
            slot.k_padded = matrix.cols;
            slot.payload.bf16.bytes = static_cast<uint64_t>(matrix.rows) * matrix.cols * sizeof(float);
            slot.payload.bf16.data = matrix.values.data();
            slot.payload_dtype = RT::ValueDType::F32;
            out.weights.push_back(slot);
            return static_cast<uint32_t>(out.weights.size() - 1u);
        };
        auto reg_lora_pair = [&](const auto& p, uint32_t rank, bool core_gates,
                                 const auto& reg_w) -> LoraPairSlot {
            LoraPairSlot r;
            if (rank == 0u || p.lora_a.rows == 0u || p.lora_b.rows == 0u) return r;
            r.w_a = reg_w(p.lora_a);
            r.w_b = reg_w(p.lora_b);
            r.coda_scale = p.coda_scale;
            r.rank = rank;
            if (core_gates) {
                r.gates.reserve(p.pass_gates.size());
                for (const auto& g : p.pass_gates) r.gates.push_back(reg_param(g));
            }
            return r;
        };
        auto reg_layer_lora = [&](const Qwen4LoopedLayerLoraWeights& src, uint32_t rank,
                                  uint32_t router_rank, bool core_gates) -> LayerLoraSlots {
            LayerLoraSlots dst;
            dst.is_gdn = src.is_gdn;
            if (src.is_gdn) {
                dst.gdn_qkv = reg_lora_pair(src.gdn_qkv, rank, core_gates, add_weight);
                dst.gdn_z = reg_lora_pair(src.gdn_z, rank, core_gates, add_weight);
                dst.gdn_b = reg_lora_pair(src.gdn_b, rank, core_gates, add_weight);
                dst.gdn_a = reg_lora_pair(src.gdn_a, rank, core_gates, add_weight);
                dst.gdn_out = reg_lora_pair(src.gdn_out, rank, core_gates, add_weight);
            } else {
                dst.attn_q = reg_lora_pair(src.attn_q, rank, core_gates, add_weight);
                dst.attn_k = reg_lora_pair(src.attn_k, rank, core_gates, add_weight);
                dst.attn_v = reg_lora_pair(src.attn_v, rank, core_gates, add_weight);
                dst.attn_o = reg_lora_pair(src.attn_o, rank, core_gates, add_weight);
            }
            dst.shared_gate = reg_lora_pair(src.shared_gate, rank, core_gates, add_weight);
            dst.shared_up = reg_lora_pair(src.shared_up, rank, core_gates, add_weight);
            dst.shared_down = reg_lora_pair(src.shared_down, rank, core_gates, add_weight);
            dst.moe_router = reg_lora_pair(src.moe_router, router_rank, core_gates, add_f32_weight);
            dst.moe_router.bf16_intermediates = false;
            return dst;
        };
        state->use_loop = true;
        state->loop_depth = loop_depth;
        state->core_start = adapter->meta.core_start;
        state->core_end = adapter->meta.core_end;
        state->entry_rank = adapter->meta.entry_rank;
        state->mixer_rank = adapter->meta.mixer_rank;
        state->loop_cd_alpha = options.loop_cd_alpha;
        state->loop_gate_mode = static_cast<uint32_t>(options.loop_gate);
        state->loop_cd_ref_first = (adapter->meta.loop_cd_ref == "first");
        state->think_start_id = adapter->think_start_token_id;
        state->think_end_id = adapter->think_end_token_id;
        state->entry_a_w = add_f32_weight(adapter->entry_a);
        state->entry_b_w = add_f32_weight(adapter->entry_b);
        state->entry_norms_p = reg_param(adapter->entry_norms);
        for (const auto& eg : adapter->entry_gates) state->entry_gates_p.push_back(reg_param(eg));
        state->core_steps.resize(adapter->core_steps.size());
        for (std::size_t i = 0u; i < adapter->core_steps.size(); ++i) {
            const auto& src = adapter->core_steps[i];
            auto& dst = state->core_steps[i];
            dst.mix_a = add_f32_weight(src.mix_a);
            dst.mix_b = add_f32_weight(src.mix_b);
            dst.mix_norm = reg_param(src.mix_norm);
            for (const auto& mg : src.mix_gates) dst.mix_gates.push_back(reg_param(mg));
            dst.lora = reg_layer_lora(src.lora, adapter->meta.lora_rank,
                                      adapter->meta.router_lora_rank, true);
        }
        state->coda_layers.resize(adapter->coda_layers.size());
        for (std::size_t j = 0u; j < adapter->coda_layers.size(); ++j) {
            state->coda_layers[j] = reg_layer_lora(
                adapter->coda_layers[j], adapter->meta.coda_lora_rank,
                adapter->meta.coda_router_lora_rank, false);
        }
    }

    for (std::size_t li = 0u; li < weights.layers.size(); ++li) {
        const auto& lw = weights.layers[li];
        auto& dst = state->layers[li];
        dst.w_attn_hc_down = add_hc_weight(lw.attn_hyper_connection.input_mix_down);
        dst.w_attn_hc_up = add_hc_weight(lw.attn_hyper_connection.input_mix_up);
        dst.w_attn_hc_inject = add_weight(lw.attn_hyper_connection.block_inject);
        dst.w_mlp_hc_down = add_hc_weight(lw.mlp_hyper_connection.input_mix_down);
        dst.w_mlp_hc_up = add_hc_weight(lw.mlp_hyper_connection.input_mix_up);
        dst.w_mlp_hc_inject = add_weight(lw.mlp_hyper_connection.block_inject);
    }

    auto record_qsa_replay_pass = [&](uint32_t begin_l, uint32_t end_l) {
        for (uint32_t li = begin_l; li < end_l; ++li) {
            if (!state->layers[li].is_gdn) {
                state->qsa_replay_k_norm_params.push_back(state->layers[li].p_index_k_norm);
            }
        }
    };
    if (!state->use_loop) {
        record_qsa_replay_pass(0u, static_cast<uint32_t>(state->layers.size()));
    } else {
        record_qsa_replay_pass(0u, state->core_start);
        for (uint32_t pass = 0u; pass < state->loop_depth; ++pass) {
            record_qsa_replay_pass(state->core_start, state->core_end);
        }
        record_qsa_replay_pass(state->core_end, static_cast<uint32_t>(state->layers.size()));
    }

    const uint32_t total_executed_layers = state->use_loop
        ? (static_cast<uint32_t>(state->layers.size()) +
           (state->loop_depth - 1u) * (state->core_end - state->core_start))
        : static_cast<uint32_t>(state->layers.size());
    state->tp_barriers = 2u * total_executed_layers + (state->vocab_parallel_lm_head ? 1u : 0u);
    state->workspace_bytes = estimate_qwen4_workspace_bytes(
        *state, options.max_batch_rows, options.max_output_rows, out.weights);

    out.hooks.run = &qwen4_direct_run_single;
    out.hooks.run_tp = &qwen4_direct_run_tp;
    out.hooks.attention_plan_sig = &qwen4_direct_attention_plan_sig;
    out.hooks.qsa_replay = has_qsa ? &qwen4_direct_qsa_replay : nullptr;
    out.hooks.disable_vocab_parallel_lm_head = &qwen4_direct_disable_vocab_parallel_lm_head;
    out.hooks.plan_spec.workspace_bytes = static_cast<std::size_t>(state->workspace_bytes);
    out.hooks.plan_spec.external_input_count = state->has_ple ? 2u : 1u;
    out.hooks.plan_spec.external_output_count =
        4u + static_cast<uint32_t>(state->hidden_taps.size()) + (state->expose_wide_hidden ? 1u : 0u);
    out.hooks.plan_spec.logits_width = vocab;
    out.hooks.plan_spec.needs_exl3_workspace = needs_exl3;
    out.hooks.plan_spec.needs_qsa_workspace = has_qsa;
    out.hooks.plan_spec.has_hc_prefill_w8a8 = has_hc_int8;
    out.hooks.plan_spec.head_screen_weight_slot = state->w_lm_head;
    out.hooks.plan_spec.qsa_window_size = has_qsa ? state->qsa_blocks : 0u;
    out.hooks.plan_spec.qsa_block_size = has_qsa ? state->qsa_compress_ratio : 0u;
    out.hooks.plan_spec.tp_max_combine_bytes =
        static_cast<std::size_t>(std::max(options.max_batch_rows, 16u)) * hidden * sizeof(bf16_t);
    out.hooks.plan_spec.tp_has_vocab_argmax = state->vocab_parallel_lm_head;
    out.hooks.state = std::move(state);
    return out;
}

Result<Qwen4DirectBuildResult> build_qwen4_mtp_direct_forward(
    const Qwen4TextConfig& config,
    const moe::Qwen4MoeRankWeights& weights,
    const Qwen4DirectOptions& options,
    const MatrixWeight* lm_head_override) {
    if (!weights.mtp.present) {
        return Status::unsupported("Qwen4 checkpoint has no MTP block", __FILE__, __LINE__);
    }
    const Qwen4MtpWeights& mtp = weights.mtp;
    const uint32_t hc = static_cast<uint32_t>(config.hc_count);
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t lowrank = static_cast<uint32_t>(config.hc_lowrank);
    const uint32_t stream_width = hc * hidden;
    const uint32_t global_experts = static_cast<uint32_t>(config.ffn.num_experts);
    const uint32_t top_k = static_cast<uint32_t>(config.ffn.num_experts_per_tok);
    const uint32_t intermediate = static_cast<uint32_t>(config.ffn.moe_intermediate_size);
    const uint32_t shared_intermediate =
        static_cast<uint32_t>(config.ffn.shared_expert_intermediate_size);
    const uint32_t vocab = static_cast<uint32_t>(config.vocab_size);
    if (hc == 0u || hidden == 0u || lowrank == 0u || global_experts == 0u || top_k == 0u) {
        return Status::invalid_argument("Qwen4 MTP direct geometry is empty", __FILE__, __LINE__);
    }
    const uint32_t tp_size = options.tp_size == 0u ? 1u : options.tp_size;
    const bool mod4_experts =
        weights.mtp_ffn.gate_experts.exl3_mod4_packed != 0u &&
        shelf::quantization::exl3::exl3_mod4_needed(intermediate, tp_size);
    if (intermediate == 0u || (!mod4_experts && (intermediate % tp_size) != 0u)) {
        return Status::unsupported("Qwen4 MTP routed expert intermediate size must divide by tp_size",
                                   __FILE__, __LINE__);
    }
    const uint32_t local_intermediate = mod4_experts
        ? shelf::quantization::exl3::exl3_mod4_max_local_width(intermediate, tp_size)
        : (intermediate / tp_size);
    if (weights.mtp_ffn.num_experts != global_experts) {
        return Status::invalid_argument("Qwen4 MTP expert count differs from config",
                                        __FILE__, __LINE__);
    }
    auto divide_heads = [&](std::size_t heads, const char* what) -> Result<uint32_t> {
        if (heads == 0u || (heads % tp_size) != 0u) return Status::unsupported(what, __FILE__, __LINE__);
        return static_cast<uint32_t>(heads / tp_size);
    };
    auto divide_kv_heads = [&](std::size_t heads, const char* what) -> Result<uint32_t> {
        if (heads == 0u) return Status::unsupported(what, __FILE__, __LINE__);
        if ((heads % tp_size) == 0u) return static_cast<uint32_t>(heads / tp_size);
        if (heads < tp_size && (tp_size % heads) == 0u) return 1u;
        return Status::unsupported(what, __FILE__, __LINE__);
    };
    auto local_q = divide_heads(config.num_attention_heads, "Qwen4 MTP num_attention_heads");
    if (!local_q.ok()) return local_q.status();
    auto local_kv = divide_kv_heads(config.num_key_value_heads, "Qwen4 MTP num_key_value_heads");
    if (!local_kv.ok()) return local_kv.status();

    auto state = std::make_shared<Qwen4DirectState>();
    state->is_mtp = true;
    state->hc = hc;
    state->hidden = hidden;
    state->lowrank = lowrank;
    state->stream_width = stream_width;
    state->vocab_size = vocab;
    state->out_vocab = vocab;
    state->global_experts = global_experts;
    state->top_k = top_k;
    state->local_intermediate = local_intermediate;
    state->shared_intermediate = shared_intermediate;
    state->q_heads = local_q.value();
    state->kv_heads = local_kv.value();
    state->head_dim = static_cast<uint32_t>(config.attention_head_dim);
    state->eps = config.rms_norm_eps != 0.0f ? config.rms_norm_eps : 1e-6f;
    state->rope_theta = config.rope_theta != 0.0f ? config.rope_theta : 10000000.0f;
    const float partial = config.partial_rotary_factor != 0.0f ? config.partial_rotary_factor : 0.25f;
    state->rotary_dim = static_cast<uint32_t>(static_cast<double>(state->head_dim) * partial);
    state->rope_attention_factor = options.rope_attention_factor;
    state->q_features = state->q_heads * state->head_dim;
    state->kv_features = state->kv_heads * state->head_dim;
    state->attn_scale = 1.0f / std::sqrt(static_cast<float>(state->head_dim));
    state->has_host_experts = weights.host_experts != 0u;
    state->expose_wide_hidden = true;
    state->max_batch_rows = std::max(options.max_batch_rows, 16u);

    constexpr uint32_t kMtpMaskBlockTokens = 4u;
    const uint32_t mtp_mask_blocks =
        (options.max_context_tokens + kMtpMaskBlockTokens - 1u) / kMtpMaskBlockTokens;
    state->mtp_mask_bytes = ((mtp_mask_blocks + 7u) / 8u + 3u) & ~3u;

    Qwen4DirectBuildResult out;
    bool needs_exl3 = false;
    bool has_hc_int8 = false;
    auto add_weight = [&](const MatrixWeight& mw) -> uint32_t {
        auto slot = make_weight_slot(mw);
        if (slot.format == ::shelf::quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        out.weights.push_back(slot);
        return static_cast<uint32_t>(out.weights.size() - 1u);
    };
    auto add_hc_weight = [&](const MatrixWeight& mw) -> uint32_t {
        auto slot = make_weight_slot(mw);
        if (slot.format == ::shelf::quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        if (slot.format == ::shelf::quantization::WeightFormat::Int8W32 && slot.prefill_w8a8) {
            has_hc_int8 = true;
        }
        out.weights.push_back(slot);
        return static_cast<uint32_t>(out.weights.size() - 1u);
    };
    auto reg_param = [&](const gpu::Tensor& t) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        s.elements = tensor_elements(t);
        s.dtype = t.element_size() == 2 ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        out.parameters.push_back(s);
        return static_cast<uint32_t>(out.parameters.size() - 1u);
    };
    auto reg_raw_param = [&](const void* ptr, uint32_t elements, RT::ValueDType dtype) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = ptr;
        s.elements = elements;
        s.dtype = dtype;
        out.parameters.push_back(s);
        return static_cast<uint32_t>(out.parameters.size() - 1u);
    };

    const MatrixWeight& effective_lm = lm_head_override != nullptr ? *lm_head_override : weights.lm_head;
    state->w_embed = add_weight(weights.embed_tokens);
    state->w_lm_head = add_weight(effective_lm);
    const uint32_t lm_tp_size = options.lm_head_tp_size != 0u ? options.lm_head_tp_size : tp_size;
    const uint32_t lm_tp_rank = options.lm_head_tp_size != 0u ? options.lm_head_tp_rank : options.tp_rank;
    const auto lm_parallel = vocab_parallel_head(effective_lm, lm_tp_size, lm_tp_rank, vocab);
    if (lm_parallel.sharded) {
        state->vocab_parallel_lm_head = true;
        state->lm_local_cols = effective_lm.rows;
        out.weights[state->w_lm_head].output_col_offset = lm_parallel.col_offset;
        out.weights[state->w_lm_head].output_col_total = vocab;
    }

    state->w_fc_hidden = add_weight(mtp.fc_hidden);
    state->w_fc_embedding = add_weight(mtp.fc_embedding);
    state->p_enorm = reg_param(mtp.pre_fc_norm_embedding);
    state->p_hnorm = reg_param(mtp.pre_fc_norm_hidden);

    state->layers.resize(1u);
    auto& dst = state->layers[0];
    const auto& lw = mtp.layer;
    const auto& ffn = weights.mtp_ffn;
    dst.is_gdn = false;
    dst.dense_attention = true;
    dst.has_ple = false;
    dst.cvec_layer = UINT32_MAX;
    dst.attn_q = add_weight(lw.attention.q_proj);
    dst.attn_k = add_weight(lw.attention.k_proj);
    dst.attn_v = add_weight(lw.attention.v_proj);
    dst.attn_o = add_weight(lw.attention.o_proj);
    dst.router = add_weight(ffn.router);
    if (ffn.shared_gate.rows != 0u) {
        dst.shared_gate = add_weight(ffn.shared_gate);
        dst.shared_gate_proj = add_weight(ffn.shared_gate_proj);
        dst.shared_up_proj = add_weight(ffn.shared_up_proj);
        dst.shared_down_proj = add_weight(ffn.shared_down_proj);
    }
    const bool mtp_shared_sharded = ffn.shared_gate_proj.partition.has_value();
    dst.shared_intermediate = mtp_shared_sharded ? ffn.shared_gate_proj.rows : shared_intermediate;
    dst.owns_shared = qwen4_layer_owns_shared_expert(mtp_shared_sharded, options.tp_rank);
    dst.gate_experts = add_weight(ffn.gate_experts);
    dst.up_experts = add_weight(ffn.up_experts);
    dst.down_experts = add_weight(ffn.down_experts);
    if (weights.host_experts != 0u) {
        dst.gate_experts_host = add_weight(ffn.gate_experts_host);
        dst.up_experts_host = add_weight(ffn.up_experts_host);
        dst.down_experts_host = add_weight(ffn.down_experts_host);
        const std::size_t map_row =
            weights.mtp_only ? 0u : static_cast<std::size_t>(config.num_hidden_layers);
        if (weights.expert_slot_map.ndim() != 2u ||
            weights.expert_route_freq.ndim() != 2u ||
            weights.expert_slot_map.dim(0) <= map_row ||
            weights.expert_route_freq.dim(0) <= map_row ||
            weights.expert_slot_map.dim(1) != global_experts ||
            weights.expert_route_freq.dim(1) != global_experts) {
            return Status::invalid_argument("Qwen4 MTP expert residency map missing",
                                            __FILE__, __LINE__);
        }
        dst.p_expert_slot_map = reg_raw_param(
            weights.expert_slot_map.data<int32_t>() + map_row * global_experts,
            global_experts, RT::ValueDType::I32);
        dst.p_route_freq = reg_raw_param(
            weights.expert_route_freq.data<int32_t>() + map_row * global_experts,
            global_experts, RT::ValueDType::I32);
    }
    dst.w_attn_hc_down = add_hc_weight(lw.attn_hyper_connection.input_mix_down);
    dst.w_attn_hc_up = add_hc_weight(lw.attn_hyper_connection.input_mix_up);
    dst.w_attn_hc_inject = add_weight(lw.attn_hyper_connection.block_inject);
    dst.w_mlp_hc_down = add_hc_weight(lw.mlp_hyper_connection.input_mix_down);
    dst.w_mlp_hc_up = add_hc_weight(lw.mlp_hyper_connection.input_mix_up);
    dst.w_mlp_hc_inject = add_weight(lw.mlp_hyper_connection.block_inject);
    dst.p_attn_hc_norm = reg_param(lw.attn_hyper_connection.hc_norm);
    dst.p_mlp_hc_norm = reg_param(lw.mlp_hyper_connection.hc_norm);
    dst.p_q_norm = reg_param(lw.attention.q_norm);
    dst.p_k_norm = reg_param(lw.attention.k_norm);

    state->w_mixer_down = add_hc_weight(mtp.mixer.input_mix_down);
    state->w_mixer_up = add_hc_weight(mtp.mixer.input_mix_up);
    state->p_mixer_norm = reg_param(mtp.mixer.hc_norm);

    state->tp_barriers = 2u + (state->vocab_parallel_lm_head ? 1u : 0u);
    state->workspace_bytes = estimate_qwen4_workspace_bytes(
        *state, options.max_batch_rows, options.max_output_rows, out.weights);

    out.hooks.run = &qwen4_direct_run_single;
    out.hooks.run_tp = &qwen4_direct_run_tp;
    out.hooks.attention_plan_sig = &qwen4_direct_attention_plan_sig;
    out.hooks.qsa_replay = nullptr;
    out.hooks.disable_vocab_parallel_lm_head = &qwen4_direct_disable_vocab_parallel_lm_head;
    out.hooks.plan_spec.workspace_bytes = static_cast<std::size_t>(state->workspace_bytes);
    out.hooks.plan_spec.external_input_count = 3u;
    out.hooks.plan_spec.external_output_count = 5u;
    out.hooks.plan_spec.logits_width = vocab;
    out.hooks.plan_spec.needs_exl3_workspace = needs_exl3;
    out.hooks.plan_spec.needs_qsa_workspace = false;
    out.hooks.plan_spec.has_hc_prefill_w8a8 = has_hc_int8;
    out.hooks.plan_spec.head_screen_weight_slot = state->w_lm_head;
    out.hooks.plan_spec.tp_max_combine_bytes =
        static_cast<std::size_t>(std::max(options.max_batch_rows, 16u)) * hidden * sizeof(bf16_t);
    out.hooks.plan_spec.tp_has_vocab_argmax = state->vocab_parallel_lm_head;
    out.hooks.state = std::move(state);
    return out;
}

}
