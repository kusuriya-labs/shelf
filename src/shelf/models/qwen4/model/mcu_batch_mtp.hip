#include "mcu_batch_mtp.h"

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h>
#include <shelf/models/qwen4/model/direct_forward.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/persistent_session.h>
#include <shelf/components/gpu_mcu/execution/shadow_ngram.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>
#include <shelf/components/tp/p2p_protocol_contract.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_presence_penalty.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/spec/online_ngram.h>
#include <shelf/runtime/program/program.h>
#include <shelf/components/spec/spec_sampling_coupling.h>
#include <shelf/runtime/spec/spec_verify_options.h>
#include <shelf/runtime/tp/tp_execution.h>

#include "shelf_gpu_mcu_qwen4_batch_mtp_draft_hsaco.inc"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace shelf::qwen4 {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
namespace krn = ::shelf::kernel;
namespace rt_ns = ::shelf::runtime;
namespace mtp_ns = ::shelf::runtime::mtp;
using rt_ns::DispatchBinding;
using rt_ns::Executor;
using rt_ns::KernelId;
using rt_ns::Program;
using rt_ns::StaticParameterSlot;
using rt_ns::WeightSlot;

constexpr uint32_t kPlanNodes = 47u;
constexpr uint32_t kVariants = 20u;
constexpr uint32_t kPtrSlots = 24u;
constexpr uint32_t kMaxHsBlocks = 2048u;
constexpr uint32_t kMaxGdnStates = 32u;
constexpr uint16_t kPcPleGather = 30u;

inline std::size_t align_up_256(std::size_t v) noexcept {
    return (v + 255u) & ~std::size_t{255u};
}

inline uint8_t* target_verify_scratch(const Executor& target) noexcept {
    static_assert(krn::kQwen4_35bVerifyTotalFixedScratchBytes + 255u <=
                  ::shelf::execution::kDecodeAttnPartialBytes);
    auto* const base = target.execution_workspace.data<uint8_t>();
    const std::size_t total = target.execution_workspace.allocation_bytes();
    if (base == nullptr || total == 0u) return nullptr;
    const auto addr = reinterpret_cast<uintptr_t>(base);
    const std::size_t padding = static_cast<std::size_t>((uintptr_t{0} - addr) & uintptr_t{255u});
    if (total < padding + krn::kQwen4_35bVerifyTotalFixedScratchBytes) return nullptr;
    return base + padding;
}

struct HsScratchOffsets {
    std::size_t unique_blocks = 0u;
    std::size_t row_masks = 0u;
    std::size_t unique_count = 0u;
};

inline HsScratchOffsets hs_scratch_offsets(
    uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t eff_hot = hot > nb ? nb : hot;
    const std::size_t max_picks = static_cast<std::size_t>(rows) * eff_hot;
    const std::size_t max_unique = std::min<std::size_t>(max_picks, nb);
    const bool use_wmma = rows > 4u;
    std::size_t cur = 0u;
    if (!use_wmma) {
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * hidden * sizeof(uint16_t));
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    }
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * nb * sizeof(float));
    cur = align_up_256(cur + max_picks * sizeof(int32_t));
    HsScratchOffsets out{};
    out.unique_blocks = cur;
    cur = align_up_256(cur + max_unique * sizeof(int32_t));
    out.row_masks = cur;
    cur = align_up_256(cur + max_unique * sizeof(uint64_t));
    out.unique_count = cur;
    return out;
}

inline bool is_dense_linear_kernel(KernelId kid) noexcept {
    return kid == KernelId::LINEAR_BF16 || kid == KernelId::LINEAR_EXL3_INT8 ||
           kid == KernelId::LINEAR_FP8_PTPC;
}

inline bool is_hc_linear_kernel(KernelId kid) noexcept {
    return is_dense_linear_kernel(kid) || kid == KernelId::LINEAR_INT8_W32;
}

inline bool weight_supported_dense(const WeightSlot& w, uint32_t rows, uint32_t cols) noexcept {
    if (w.rows != rows || w.cols != cols) return false;
    if (w.format == quantization::WeightFormat::Bf16) {
        return w.payload.bf16.data != nullptr;
    }
    if (w.format == quantization::WeightFormat::Exl3Mul24) {
        return w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
               w.payload.exl3.svh != nullptr && w.payload.exl3.half_rate == 0u &&
               (w.payload.exl3.ka == 4u || w.payload.exl3.ka == 5u || w.payload.exl3.ka == 6u);
    }
    return false;
}

inline bool weight_supported_hc(const WeightSlot& w, uint32_t rows, uint32_t cols) noexcept {
    if (w.rows != rows || w.cols != cols) return false;
    if (w.format == quantization::WeightFormat::Int8W32) {
        return w.payload.block.codes != nullptr && w.payload.block.scales != nullptr;
    }
    return weight_supported_dense(w, rows, cols);
}

inline bool weight_supported_grouped(const WeightSlot& w, uint32_t experts, uint32_t rows, uint32_t cols) noexcept {
    if (w.experts != experts || w.rows != rows || w.cols != cols) return false;
    if (w.format == quantization::WeightFormat::Bf16) {
        return w.payload.bf16.data != nullptr;
    }
    if (w.format == quantization::WeightFormat::Exl3Mul24) {
        return w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
               w.payload.exl3.svh != nullptr && w.payload.exl3.half_rate == 0u &&
               (w.payload.exl3.ka == 4u || w.payload.exl3.ka == 5u || w.payload.exl3.ka == 6u);
    }
    return false;
}

inline bool weight_supported_bf16_only(const WeightSlot& w, uint32_t rows, uint32_t cols) noexcept {
    return w.format == quantization::WeightFormat::Bf16 &&
           w.rows == rows && w.cols == cols && w.payload.bf16.data != nullptr;
}

inline bool weight_supported_embed(const WeightSlot& w, uint32_t hidden) noexcept {
    if (w.cols != hidden || w.rows == 0u) return false;
    if (w.format == quantization::WeightFormat::Bf16) return w.payload.bf16.data != nullptr;
    if (w.format == quantization::WeightFormat::Int8W32) {
        return w.payload.block.codes != nullptr && w.payload.block.scales != nullptr;
    }
    return false;
}

struct ParsedQwen4Target {
    bool valid = false;
    bool has_ple = false;
    uint32_t num_gdn_states = 0u;
    uint32_t num_qsa_states = 0u;
    uint32_t num_ple_states = 0u;
    uint32_t w_embed = rt_ns::kNoWeight;
    uint32_t w_mixer_down = rt_ns::kNoWeight;
    uint32_t w_mixer_up = rt_ns::kNoWeight;
    uint32_t p_mixer_norm = rt_ns::kNoParameter;
    uint32_t w_lm_head = rt_ns::kNoWeight;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    uint32_t rope_table_index = 0u;
    uint32_t qsa_compress_ratio = krn::kQwen4_35bIdxCompress;
    uint32_t qsa_max_blocks = 0u;
    uint32_t qsa_top_k = 0u;
    float qsa_scale = 1.0f;
    uint32_t mask_bytes = 0u;
    std::array<krn::Qwen4_35bLayerDesc, krn::kQwen4_35bLayers> layers{};
};

inline bool parse_hc_mix_ops(
    const DispatchBinding* ops, size_t pos, size_t total,
    const std::vector<WeightSlot>& weights,
    bool has_inject,
    uint32_t& w_down, uint32_t& w_up, uint32_t& w_inj, uint32_t& p_norm,
    float& eps_out, size_t& next_pos) noexcept {
    const size_t need = has_inject ? 7u : 5u;
    if (pos + need > total) return false;
    const auto& d0 = ops[pos + 0u];
    const auto& d1 = ops[pos + 1u];
    const auto& d2 = has_inject ? ops[pos + 2u] : DispatchBinding{};
    const auto& d3 = ops[pos + (has_inject ? 3u : 2u)];
    const auto& d4 = ops[pos + (has_inject ? 4u : 3u)];
    const auto& d5 = ops[pos + (has_inject ? 5u : 4u)];
    if (d0.kernel_id != KernelId::RMS_NORM ||
        !is_hc_linear_kernel(d1.kernel_id) ||
        d3.kernel_id != KernelId::SILU ||
        !is_hc_linear_kernel(d4.kernel_id) ||
        d5.kernel_id != KernelId::HYPER_MIX) {
        return false;
    }
    if (d1.weight_index >= weights.size() || d4.weight_index >= weights.size()) return false;
    if (!weight_supported_hc(weights[d1.weight_index], 256u, krn::kQwen4_35bWidth) ||
        !weight_supported_hc(weights[d4.weight_index], krn::kQwen4_35bWidth, 256u)) {
        return false;
    }
    w_down = d1.weight_index;
    w_up = d4.weight_index;
    p_norm = d0.parameter_index0;
    eps_out = d0.scalar_a;
    if (has_inject) {
        const auto& d6 = ops[pos + 6u];
        if (!is_dense_linear_kernel(d2.kernel_id) || d6.kernel_id != KernelId::HYPER_INJECT) {
            return false;
        }
        if (d2.weight_index >= weights.size() ||
            !weight_supported_bf16_only(weights[d2.weight_index], krn::kQwen4_35bHc, krn::kQwen4_35bWidth)) {
            return false;
        }
        w_inj = d2.weight_index;
    } else {
        w_inj = rt_ns::kNoWeight;
    }
    next_pos = pos + need;
    return true;
}

inline bool parse_qwen4_35b_target_program(
    const Program& program,
    const Executor& target,
    uint32_t tp_size,
    ParsedQwen4Target& out) noexcept {
    out = ParsedQwen4Target{};
    if (tp_size != 1u && tp_size != 2u) return false;
    const uint32_t gdn_qkv_rows = 8192u / tp_size;
    const uint32_t gdn_z_rows = 4096u / tp_size;
    const uint32_t gdn_v_heads = 32u / tp_size;
    const uint32_t gdn_conv_dim = krn::kQwen4_35bGdnConvDim / tp_size;
    const uint32_t qsa_q_rows = 8192u / tp_size;
    const uint32_t qsa_kv_rows = (tp_size == 1u) ? 512u : 256u;
    const uint32_t qsa_o_cols = 4096u / tp_size;
    const uint32_t moe_inter = krn::kQwen4_35bMoeInter / tp_size;
    const uint32_t shared_inter_local = krn::kQwen4_35bSharedInter / tp_size;
    const auto& ops = program.dispatches;
    const auto& weights = target.host_weight_slots;
    const size_t total = ops.size();
    if (total < 100u || weights.empty() || target.host_parameter_slots.empty()) return false;
    if (program.external_input_count != 1u && program.external_input_count != 2u) return false;
    if (ops[0].kernel_id != KernelId::EMBEDDING_LOOKUP ||
        ops[1].kernel_id != KernelId::REPEAT_STREAMS ||
        ops[0].weight_index >= weights.size() ||
        !weight_supported_embed(weights[ops[0].weight_index], krn::kQwen4_35bHidden)) {
        return false;
    }
    out.w_embed = ops[0].weight_index;
    out.has_ple = (program.external_input_count == 2u);

    size_t pos = 2u;
    uint32_t next_gdn = 0u;
    uint32_t next_qsa = 0u;
    uint32_t next_ple = 0u;
    bool has_rope = false;

    for (uint32_t li = 0u; li < krn::kQwen4_35bLayers; ++li) {
        if (pos + 25u > total) return false;
        krn::Qwen4_35bLayerDesc& ld = out.layers[li];
        ld = krn::Qwen4_35bLayerDesc{};

        if (is_dense_linear_kernel(ops[pos].kernel_id)) {
            if (!out.has_ple || pos + 12u > total) return false;
            const auto& p0 = ops[pos + 0u];
            const auto& p1 = ops[pos + 1u];
            const auto& p2 = ops[pos + 2u];
            const auto& p6 = ops[pos + 6u];
            const auto& p8 = ops[pos + 8u];
            const auto& p9 = ops[pos + 9u];
            if (p0.weight_index >= weights.size() || p6.weight_index >= weights.size() ||
                !weight_supported_dense(weights[p0.weight_index], krn::kQwen4_35bWidth, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[p6.weight_index], krn::kQwen4_35bHidden, krn::kQwen4_35bHidden) ||
                p9.kernel_id != KernelId::PLE_CONV) {
                return false;
            }
            ld.has_ple = 1u;
            ld.ple_state_index = next_ple++;
            ld.w_ple_key = p0.weight_index;
            ld.w_ple_val = p6.weight_index;
            ld.p_ple_norm_key = p1.parameter_index0;
            ld.p_ple_norm_query = p2.parameter_index0;
            ld.p_ple_norm_conv = p8.parameter_index0;
            ld.p_ple_conv = p9.parameter_index0;
            pos += 12u;
        }

        float eps_seen = 0.0f;
        if (!parse_hc_mix_ops(ops.data(), pos, total, weights, true,
                              ld.w_attn_hc_down, ld.w_attn_hc_up, ld.w_attn_hc_inject,
                              ld.p_attn_hc_norm, eps_seen, pos)) {
            return false;
        }
        if (li == 0u) out.eps = eps_seen;
        else if (eps_seen != out.eps) return false;

        if (pos + 14u > total || !is_dense_linear_kernel(ops[pos].kernel_id) ||
            ops[pos].weight_index >= weights.size()) {
            return false;
        }
        const uint32_t first_rows = weights[ops[pos].weight_index].rows;
        if (first_rows == gdn_qkv_rows) {
            if (pos + 14u > total) return false;
            const auto& g0 = ops[pos + 0u];
            const auto& g1 = ops[pos + 1u];
            const auto& g2 = ops[pos + 2u];
            const auto& g3 = ops[pos + 3u];
            const auto& g4 = ops[pos + 4u];
            const auto& g9 = ops[pos + 9u];
            const auto& g10 = ops[pos + 10u];
            const auto& g13 = ops[pos + 13u];
            if (g0.weight_index >= weights.size() || g1.weight_index >= weights.size() ||
                g2.weight_index >= weights.size() || g3.weight_index >= weights.size() ||
                g13.weight_index >= weights.size() ||
                !weight_supported_dense(weights[g0.weight_index], gdn_qkv_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[g1.weight_index], gdn_z_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_bf16_only(weights[g2.weight_index], gdn_v_heads, krn::kQwen4_35bHidden) ||
                !weight_supported_bf16_only(weights[g3.weight_index], gdn_v_heads, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[g13.weight_index], krn::kQwen4_35bHidden, gdn_z_rows) ||
                g4.kernel_id != KernelId::STATEFUL_CAUSAL_CONV1D ||
                g9.kernel_id != KernelId::GDN_RECURRENCE) {
                return false;
            }
            ld.is_gdn = 1u;
            ld.state_index = next_gdn++;
            ld.w_attn0 = g0.weight_index;
            ld.w_attn1 = g1.weight_index;
            ld.w_attn2 = g2.weight_index;
            ld.w_attn3 = g3.weight_index;
            ld.w_attn4 = g13.weight_index;
            ld.p_attn0 = g4.parameter_index0;
            ld.p_attn1 = g9.parameter_index0;
            ld.p_attn2 = g9.parameter_index1;
            ld.p_attn3 = g10.parameter_index0;
            pos += 14u;
        } else if (first_rows == 640u) {
            if (pos + 18u > total) return false;
            const auto& q0 = ops[pos + 0u];
            const auto& q1 = ops[pos + 1u];
            const auto& q2 = ops[pos + 2u];
            const auto& q3 = ops[pos + 3u];
            const auto& q4 = ops[pos + 4u];
            const auto& q5 = ops[pos + 5u];
            const auto& q6 = ops[pos + 6u];
            const auto& q7 = ops[pos + 7u];
            const auto& q9 = ops[pos + 9u];
            const auto& q10 = ops[pos + 10u];
            const auto& q11 = ops[pos + 11u];
            const auto& q17 = ops[pos + 17u];
            if (q0.weight_index >= weights.size() || q5.weight_index >= weights.size() ||
                q6.weight_index >= weights.size() || q7.weight_index >= weights.size() ||
                q17.weight_index >= weights.size() ||
                !weight_supported_dense(weights[q0.weight_index], 640u, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[q5.weight_index], qsa_q_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[q6.weight_index], qsa_kv_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[q7.weight_index], qsa_kv_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[q17.weight_index], krn::kQwen4_35bHidden, qsa_o_cols) ||
                q4.kernel_id != KernelId::QSA_SELECT || q4.flags == 0u ||
                q4.compute_spec != std::min(krn::kQwen4_35bIdxTopK, q4.flags) ||
                (has_rope && (q4.flags != out.qsa_max_blocks || q4.compute_spec != out.qsa_top_k))) {
                return false;
            }
            if (!has_rope) {
                has_rope = true;
                out.rope_theta = q2.scalar_a;
                out.rope_attention_factor = q10.scalar_a;
                out.rope_table_index = q10.rope_table_index;
                out.qsa_compress_ratio = krn::kQwen4_35bIdxCompress;
                out.qsa_max_blocks = q4.flags;
                out.qsa_top_k = q4.compute_spec;
                out.qsa_scale = q4.scalar_a;
                out.mask_bytes = (1u + (out.qsa_max_blocks - 1u) / 32u) * 4u;
            }
            ld.is_gdn = 0u;
            ld.state_index = next_qsa++;
            ld.w_attn0 = q5.weight_index;
            ld.w_attn1 = q6.weight_index;
            ld.w_attn2 = q7.weight_index;
            ld.w_attn3 = q17.weight_index;
            ld.w_attn4 = q0.weight_index;
            ld.p_attn0 = q9.parameter_index0;
            ld.p_attn1 = q11.parameter_index0;
            ld.p_attn2 = q1.parameter_index0;
            ld.p_attn3 = q3.parameter_index0;
            pos += 18u;
        } else {
            return false;
        }

        if (pos >= total || ops[pos].kernel_id != KernelId::HYPER_APPLY) return false;
        pos += 1u;

        if (!parse_hc_mix_ops(ops.data(), pos, total, weights, true,
                              ld.w_mlp_hc_down, ld.w_mlp_hc_up, ld.w_mlp_hc_inject,
                              ld.p_mlp_hc_norm, eps_seen, pos) ||
            eps_seen != out.eps) {
            return false;
        }

        if (pos + 9u > total) return false;
        const bool has_shared = (ops[pos + 1u].kernel_id != KernelId::MOE_ROUTER);
        if (has_shared) {
            if (pos + 15u > total) return false;
            const auto& m0 = ops[pos + 0u];
            const auto& m1 = ops[pos + 1u];
            const auto& m5 = ops[pos + 5u];
            const auto& m6 = ops[pos + 6u];
            const auto& m8 = ops[pos + 8u];
            const auto& m9 = ops[pos + 9u];
            const auto& m10 = ops[pos + 10u];
            const auto& m12 = ops[pos + 12u];
            if (m0.weight_index >= weights.size() || m1.weight_index >= weights.size() ||
                m5.weight_index >= weights.size() || m6.weight_index >= weights.size() ||
                m8.weight_index >= weights.size() || m9.weight_index >= weights.size() ||
                m10.weight_index >= weights.size() || m12.weight_index >= weights.size() ||
                !weight_supported_bf16_only(weights[m0.weight_index], krn::kQwen4_35bExperts, krn::kQwen4_35bHidden) ||
                !weight_supported_bf16_only(weights[m1.weight_index], 1u, krn::kQwen4_35bHidden) ||
                !weight_supported_grouped(weights[m5.weight_index], krn::kQwen4_35bExperts, moe_inter, krn::kQwen4_35bHidden) ||
                !weight_supported_grouped(weights[m6.weight_index], krn::kQwen4_35bExperts, moe_inter, krn::kQwen4_35bHidden) ||
                !weight_supported_grouped(weights[m8.weight_index], krn::kQwen4_35bExperts, krn::kQwen4_35bHidden, moe_inter) ||
                !weight_supported_dense(weights[m9.weight_index], shared_inter_local, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[m10.weight_index], shared_inter_local, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[m12.weight_index], krn::kQwen4_35bHidden, shared_inter_local)) {
                return false;
            }
            ld.w_router = m0.weight_index;
            ld.w_shared_gate = m1.weight_index;
            ld.w_gate_experts = m5.weight_index;
            ld.w_up_experts = m6.weight_index;
            ld.w_down_experts = m8.weight_index;
            ld.w_shared_gate_proj = m9.weight_index;
            ld.w_shared_up_proj = m10.weight_index;
            ld.w_shared_down_proj = m12.weight_index;
            pos += 15u;
        } else {
            const auto& m0 = ops[pos + 0u];
            const auto& m4 = ops[pos + 4u];
            const auto& m5 = ops[pos + 5u];
            const auto& m7 = ops[pos + 7u];
            if (m0.weight_index >= weights.size() || m4.weight_index >= weights.size() ||
                m5.weight_index >= weights.size() || m7.weight_index >= weights.size() ||
                !weight_supported_bf16_only(weights[m0.weight_index], krn::kQwen4_35bExperts, krn::kQwen4_35bHidden) ||
                !weight_supported_grouped(weights[m4.weight_index], krn::kQwen4_35bExperts, moe_inter, krn::kQwen4_35bHidden) ||
                !weight_supported_grouped(weights[m5.weight_index], krn::kQwen4_35bExperts, moe_inter, krn::kQwen4_35bHidden) ||
                !weight_supported_grouped(weights[m7.weight_index], krn::kQwen4_35bExperts, krn::kQwen4_35bHidden, moe_inter)) {
                return false;
            }
            ld.w_router = m0.weight_index;
            ld.w_shared_gate = rt_ns::kNoWeight;
            ld.w_gate_experts = m4.weight_index;
            ld.w_up_experts = m5.weight_index;
            ld.w_down_experts = m7.weight_index;
            ld.w_shared_gate_proj = rt_ns::kNoWeight;
            ld.w_shared_up_proj = rt_ns::kNoWeight;
            ld.w_shared_down_proj = rt_ns::kNoWeight;
            pos += 9u;
        }

        if (pos >= total || ops[pos].kernel_id != KernelId::HYPER_APPLY) return false;
        pos += 1u;
        if (pos < total && ops[pos].kernel_id == KernelId::MEAN_STREAMS) pos += 1u;
    }

    uint32_t unused_inj = rt_ns::kNoWeight;
    float mixer_eps = 0.0f;
    if (!parse_hc_mix_ops(ops.data(), pos, total, weights, false,
                          out.w_mixer_down, out.w_mixer_up, unused_inj, out.p_mixer_norm,
                          mixer_eps, pos) ||
        mixer_eps != out.eps) {
        return false;
    }

    uint32_t found_lm = rt_ns::kNoWeight;
    for (size_t i = pos; i < total; ++i) {
        const auto& d = ops[i];
        if (d.kernel_id == KernelId::LINEAR_EXL3_INT8 &&
            d.weight_index < weights.size() &&
            weights[d.weight_index].format == quantization::WeightFormat::Exl3Mul24 &&
            weights[d.weight_index].payload.exl3.codes == target.head_screen_source) {
            found_lm = d.weight_index;
            break;
        }
    }
    if (found_lm == rt_ns::kNoWeight) return false;
    const WeightSlot& lmw = weights[found_lm];
    if (lmw.payload.exl3.ka != 6u || lmw.payload.exl3.half_rate != 0u ||
        lmw.rows == 0u || (lmw.rows % 128u) != 0u || lmw.cols != krn::kQwen4_35bHidden ||
        lmw.payload.exl3.suh == nullptr || lmw.payload.exl3.svh == nullptr) {
        return false;
    }
    const auto param_ok = [&](uint32_t index, uint32_t elements) {
        const auto& params = target.host_parameter_slots;
        return index < params.size() && params[index].device_ptr &&
            params[index].dtype == rt_ns::ValueDType::BF16 && params[index].elements == elements;
    };
    constexpr uint32_t width = krn::kQwen4_35bWidth;
    if (!param_ok(out.p_mixer_norm, width)) return false;
    for (const auto& ld : out.layers) {
        if (!param_ok(ld.p_attn_hc_norm, width) || !param_ok(ld.p_mlp_hc_norm, width)) return false;
        if (ld.has_ple && (!param_ok(ld.p_ple_norm_key, width) || !param_ok(ld.p_ple_norm_query, width) ||
                           !param_ok(ld.p_ple_norm_conv, width) || !param_ok(ld.p_ple_conv, width * 4u))) return false;
        if (ld.is_gdn) {
            if (!param_ok(ld.p_attn0, gdn_conv_dim * 4u) || !param_ok(ld.p_attn1, gdn_v_heads) ||
                !param_ok(ld.p_attn2, gdn_v_heads) || !param_ok(ld.p_attn3, 128u)) return false;
        } else if (!param_ok(ld.p_attn0, 256u) || !param_ok(ld.p_attn1, 256u) ||
                   !param_ok(ld.p_attn2, 128u) || !param_ok(ld.p_attn3, 128u)) return false;
    }
    out.w_lm_head = found_lm;
    out.num_gdn_states = next_gdn;
    out.num_qsa_states = next_qsa;
    out.num_ple_states = next_ple;
    out.valid = has_rope;
    return out.valid;
}

inline bool parse_qwen4_35b_target_direct(
    const Executor& target,
    uint32_t tp_size,
    ParsedQwen4Target& out) noexcept {
    out = ParsedQwen4Target{};
    if (tp_size != 1u && tp_size != 2u) return false;
    Qwen4DirectMegakernelInfo info{};
    if (!inspect_qwen4_direct_megakernel_info(target.config.direct_forward.state.get(), info) ||
        !info.valid || info.use_loop || info.has_host_experts) {
        return false;
    }
    const auto& weights = target.host_weight_slots;
    const auto& params = target.host_parameter_slots;
    if (weights.empty() || params.empty()) return false;
    if (info.layer_count != krn::kQwen4_35bLayers ||
        info.layers.size() != krn::kQwen4_35bLayers ||
        info.hc != krn::kQwen4_35bHc ||
        info.hidden != krn::kQwen4_35bHidden ||
        info.lowrank != 256u ||
        info.experts != krn::kQwen4_35bExperts) {
        return false;
    }
    const uint32_t gdn_qkv_rows = 8192u / tp_size;
    const uint32_t gdn_z_rows = 4096u / tp_size;
    const uint32_t gdn_v_heads = 32u / tp_size;
    const uint32_t gdn_conv_dim = krn::kQwen4_35bGdnConvDim / tp_size;
    const uint32_t qsa_q_rows = 8192u / tp_size;
    const uint32_t qsa_kv_rows = (tp_size == 1u) ? 512u : 256u;
    const uint32_t qsa_o_cols = 4096u / tp_size;
    const uint32_t moe_inter = krn::kQwen4_35bMoeInter / tp_size;
    const uint32_t shared_inter_local = krn::kQwen4_35bSharedInter / tp_size;
    if (info.w_embed >= weights.size() ||
        !weight_supported_embed(weights[info.w_embed], krn::kQwen4_35bHidden)) {
        return false;
    }
    out.w_embed = info.w_embed;
    out.has_ple = info.has_ple;
    out.eps = info.eps;

    uint32_t next_gdn = 0u;
    uint32_t next_qsa = 0u;
    uint32_t next_ple = 0u;
    bool has_rope = false;

    for (uint32_t li = 0u; li < krn::kQwen4_35bLayers; ++li) {
        const auto& src = info.layers[li];
        krn::Qwen4_35bLayerDesc& ld = out.layers[li];
        ld = krn::Qwen4_35bLayerDesc{};

        if (src.has_ple) {
            if (!out.has_ple ||
                src.w_ple_key >= weights.size() || src.w_ple_val >= weights.size() ||
                !weight_supported_dense(weights[src.w_ple_key], krn::kQwen4_35bWidth, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_ple_val], krn::kQwen4_35bHidden, krn::kQwen4_35bHidden)) {
                return false;
            }
            ld.has_ple = 1u;
            ld.ple_state_index = next_ple++;
            ld.w_ple_key = src.w_ple_key;
            ld.w_ple_val = src.w_ple_val;
            ld.p_ple_norm_key = src.p_ple_norm_key;
            ld.p_ple_norm_query = src.p_ple_norm_query;
            ld.p_ple_norm_conv = src.p_ple_norm_conv;
            ld.p_ple_conv = src.p_ple_conv;
        }

        if (src.w_attn_hc_down >= weights.size() || src.w_attn_hc_up >= weights.size() ||
            src.w_attn_hc_inject >= weights.size() ||
            !weight_supported_hc(weights[src.w_attn_hc_down], 256u, krn::kQwen4_35bWidth) ||
            !weight_supported_hc(weights[src.w_attn_hc_up], krn::kQwen4_35bWidth, 256u) ||
            !weight_supported_bf16_only(weights[src.w_attn_hc_inject], krn::kQwen4_35bHc, krn::kQwen4_35bWidth)) {
            return false;
        }
        ld.w_attn_hc_down = src.w_attn_hc_down;
        ld.w_attn_hc_up = src.w_attn_hc_up;
        ld.w_attn_hc_inject = src.w_attn_hc_inject;
        ld.p_attn_hc_norm = src.p_attn_hc_norm;

        if (src.is_gdn) {
            if (src.w_attn0 >= weights.size() || src.w_attn1 >= weights.size() ||
                src.w_attn2 >= weights.size() || src.w_attn3 >= weights.size() ||
                src.w_attn4 >= weights.size() ||
                !weight_supported_dense(weights[src.w_attn0], gdn_qkv_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_attn1], gdn_z_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_bf16_only(weights[src.w_attn2], gdn_v_heads, krn::kQwen4_35bHidden) ||
                !weight_supported_bf16_only(weights[src.w_attn3], gdn_v_heads, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_attn4], krn::kQwen4_35bHidden, gdn_z_rows)) {
                return false;
            }
            ld.is_gdn = 1u;
            ld.state_index = next_gdn++;
            ld.w_attn0 = src.w_attn0;
            ld.w_attn1 = src.w_attn1;
            ld.w_attn2 = src.w_attn2;
            ld.w_attn3 = src.w_attn3;
            ld.w_attn4 = src.w_attn4;
            ld.p_attn0 = src.p_attn0;
            ld.p_attn1 = src.p_attn1;
            ld.p_attn2 = src.p_attn2;
            ld.p_attn3 = src.p_attn3;
        } else {
            if (src.w_attn4 >= weights.size() || src.w_attn0 >= weights.size() ||
                src.w_attn1 >= weights.size() || src.w_attn2 >= weights.size() ||
                src.w_attn3 >= weights.size() ||
                !weight_supported_dense(weights[src.w_attn4], 640u, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_attn0], qsa_q_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_attn1], qsa_kv_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_attn2], qsa_kv_rows, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_attn3], krn::kQwen4_35bHidden, qsa_o_cols) ||
                info.qsa_compress_ratio != krn::kQwen4_35bIdxCompress ||
                info.qsa_max_blocks == 0u ||
                info.qsa_top_k != std::min(krn::kQwen4_35bIdxTopK, info.qsa_max_blocks)) {
                return false;
            }
            if (!has_rope) {
                has_rope = true;
                out.rope_theta = info.rope_theta;
                out.rope_attention_factor = info.rope_attention_factor;
                out.rope_table_index = 0u;
                out.qsa_compress_ratio = krn::kQwen4_35bIdxCompress;
                out.qsa_max_blocks = info.qsa_max_blocks;
                out.qsa_top_k = info.qsa_top_k;
                out.qsa_scale = info.qsa_scale;
                out.mask_bytes = (1u + (out.qsa_max_blocks - 1u) / 32u) * 4u;
            }
            ld.is_gdn = 0u;
            ld.state_index = next_qsa++;
            ld.w_attn0 = src.w_attn0;
            ld.w_attn1 = src.w_attn1;
            ld.w_attn2 = src.w_attn2;
            ld.w_attn3 = src.w_attn3;
            ld.w_attn4 = src.w_attn4;
            ld.p_attn0 = src.p_attn0;
            ld.p_attn1 = src.p_attn1;
            ld.p_attn2 = src.p_attn2;
            ld.p_attn3 = src.p_attn3;
        }

        if (src.w_mlp_hc_down >= weights.size() || src.w_mlp_hc_up >= weights.size() ||
            src.w_mlp_hc_inject >= weights.size() ||
            !weight_supported_hc(weights[src.w_mlp_hc_down], 256u, krn::kQwen4_35bWidth) ||
            !weight_supported_hc(weights[src.w_mlp_hc_up], krn::kQwen4_35bWidth, 256u) ||
            !weight_supported_bf16_only(weights[src.w_mlp_hc_inject], krn::kQwen4_35bHc, krn::kQwen4_35bWidth)) {
            return false;
        }
        ld.w_mlp_hc_down = src.w_mlp_hc_down;
        ld.w_mlp_hc_up = src.w_mlp_hc_up;
        ld.w_mlp_hc_inject = src.w_mlp_hc_inject;
        ld.p_mlp_hc_norm = src.p_mlp_hc_norm;

        const bool has_shared = (src.w_shared_gate != rt_ns::kNoWeight);
        if (src.w_router >= weights.size() ||
            src.w_gate_experts >= weights.size() ||
            src.w_up_experts >= weights.size() ||
            src.w_down_experts >= weights.size() ||
            !weight_supported_bf16_only(weights[src.w_router], krn::kQwen4_35bExperts, krn::kQwen4_35bHidden) ||
            !weight_supported_grouped(weights[src.w_gate_experts], krn::kQwen4_35bExperts, moe_inter, krn::kQwen4_35bHidden) ||
            !weight_supported_grouped(weights[src.w_up_experts], krn::kQwen4_35bExperts, moe_inter, krn::kQwen4_35bHidden) ||
            !weight_supported_grouped(weights[src.w_down_experts], krn::kQwen4_35bExperts, krn::kQwen4_35bHidden, moe_inter)) {
            return false;
        }
        ld.w_router = src.w_router;
        ld.w_gate_experts = src.w_gate_experts;
        ld.w_up_experts = src.w_up_experts;
        ld.w_down_experts = src.w_down_experts;
        if (has_shared) {
            if (src.w_shared_gate >= weights.size() ||
                src.w_shared_gate_proj >= weights.size() ||
                src.w_shared_up_proj >= weights.size() ||
                src.w_shared_down_proj >= weights.size() ||
                !weight_supported_bf16_only(weights[src.w_shared_gate], 1u, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_shared_gate_proj], shared_inter_local, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_shared_up_proj], shared_inter_local, krn::kQwen4_35bHidden) ||
                !weight_supported_dense(weights[src.w_shared_down_proj], krn::kQwen4_35bHidden, shared_inter_local)) {
                return false;
            }
            ld.w_shared_gate = src.w_shared_gate;
            ld.w_shared_gate_proj = src.w_shared_gate_proj;
            ld.w_shared_up_proj = src.w_shared_up_proj;
            ld.w_shared_down_proj = src.w_shared_down_proj;
        } else {
            ld.w_shared_gate = rt_ns::kNoWeight;
            ld.w_shared_gate_proj = rt_ns::kNoWeight;
            ld.w_shared_up_proj = rt_ns::kNoWeight;
            ld.w_shared_down_proj = rt_ns::kNoWeight;
        }
    }

    if (info.w_mixer_down >= weights.size() || info.w_mixer_up >= weights.size() ||
        !weight_supported_hc(weights[info.w_mixer_down], 256u, krn::kQwen4_35bWidth) ||
        !weight_supported_hc(weights[info.w_mixer_up], krn::kQwen4_35bWidth, 256u)) {
        return false;
    }
    out.w_mixer_down = info.w_mixer_down;
    out.w_mixer_up = info.w_mixer_up;
    out.p_mixer_norm = info.p_mixer_norm;

    if (info.w_lm_head >= weights.size()) return false;
    const WeightSlot& lmw = weights[info.w_lm_head];
    if (lmw.format != quantization::WeightFormat::Exl3Mul24 ||
        lmw.payload.exl3.codes != target.head_screen_source ||
        lmw.payload.exl3.ka != 6u || lmw.payload.exl3.half_rate != 0u ||
        lmw.rows == 0u || (lmw.rows % 128u) != 0u || lmw.cols != krn::kQwen4_35bHidden ||
        lmw.payload.exl3.suh == nullptr || lmw.payload.exl3.svh == nullptr) {
        return false;
    }
    const auto param_ok = [&](uint32_t index, uint32_t elements) {
        return index < params.size() && params[index].device_ptr &&
            params[index].dtype == rt_ns::ValueDType::BF16 && params[index].elements == elements;
    };
    constexpr uint32_t width = krn::kQwen4_35bWidth;
    if (!param_ok(out.p_mixer_norm, width)) return false;
    for (const auto& ld : out.layers) {
        if (!param_ok(ld.p_attn_hc_norm, width) || !param_ok(ld.p_mlp_hc_norm, width)) return false;
        if (ld.has_ple && (!param_ok(ld.p_ple_norm_key, width) || !param_ok(ld.p_ple_norm_query, width) ||
                           !param_ok(ld.p_ple_norm_conv, width) || !param_ok(ld.p_ple_conv, width * 4u))) return false;
        if (ld.is_gdn) {
            if (!param_ok(ld.p_attn0, gdn_conv_dim * 4u) || !param_ok(ld.p_attn1, gdn_v_heads) ||
                !param_ok(ld.p_attn2, gdn_v_heads) || !param_ok(ld.p_attn3, 128u)) return false;
        } else if (!param_ok(ld.p_attn0, 256u) || !param_ok(ld.p_attn1, 256u) ||
                   !param_ok(ld.p_attn2, 128u) || !param_ok(ld.p_attn3, 128u)) return false;
    }
    out.w_lm_head = info.w_lm_head;
    out.num_gdn_states = next_gdn;
    out.num_qsa_states = next_qsa;
    out.num_ple_states = next_ple;
    out.valid = has_rope;
    return out.valid;
}

inline bool populate_draft_weights_and_params(
    const std::vector<WeightSlot>& hw,
    const std::vector<StaticParameterSlot>& hp,
    const WeightSlot* dev_w,
    const StaticParameterSlot* dev_p,
    uint32_t tp_size,
    mcu::McuBatchMtpDraftArgs& d) noexcept {
    if ((tp_size != 1u && tp_size != 2u) || hp.size() < 7u || hp.size() > 16u ||
        (hw.size() != 20u && hw.size() != 24u)) {
        return false;
    }
    const bool has_shared = (hw.size() == 24u);
    d.weights = dev_w;
    d.params = dev_p;
    d.w_embed = 0u;
    d.w_fc_hidden = 2u;
    d.w_fc_embed = 3u;
    d.w_q = 4u;
    d.w_k = 5u;
    d.w_v = 6u;
    d.w_o = 7u;
    d.w_router = 8u;
    uint32_t cur = 9u;
    if (has_shared) {
        d.w_shared_gate = cur++;
        d.w_shared_gate_proj = cur++;
        d.w_shared_up_proj = cur++;
        d.w_shared_down_proj = cur++;
    } else {
        d.w_shared_gate = rt_ns::kNoWeight;
        d.w_shared_gate_proj = rt_ns::kNoWeight;
        d.w_shared_up_proj = rt_ns::kNoWeight;
        d.w_shared_down_proj = rt_ns::kNoWeight;
    }
    d.w_gate_experts = cur++;
    d.w_up_experts = cur++;
    d.w_down_experts = cur++;
    d.w_attn_hc_down = cur++;
    d.w_attn_hc_up = cur++;
    d.w_attn_hc_inject = cur++;
    d.w_mlp_hc_down = cur++;
    d.w_mlp_hc_up = cur++;
    d.w_mlp_hc_inject = cur++;
    d.w_mixer_down = cur++;
    d.w_mixer_up = cur++;
    if (cur != hw.size()) return false;
    constexpr uint32_t h = krn::kQwen4_35bHidden;
    constexpr uint32_t w = krn::kQwen4_35bWidth;
    constexpr uint32_t e = krn::kQwen4_35bExperts;
    const uint32_t i = krn::kQwen4_35bMoeInter / tp_size;
    const uint32_t q_rows = 8192u / tp_size;
    const uint32_t kv_rows = (tp_size == 1u) ? 512u : 256u;
    const uint32_t o_cols = 4096u / tp_size;
    auto hc = [&](uint32_t idx, uint32_t n, uint32_t k) {
        return hw[idx].format != quantization::WeightFormat::Exl3Mul24 &&
               weight_supported_hc(hw[idx], n, k);
    };
    constexpr uint32_t sizes[] = {h, w, w, w, 256u, 256u, w};
    for (uint32_t j = 0u; j < 7u; ++j) {
        if (!hp[j].device_ptr || hp[j].dtype != rt_ns::ValueDType::BF16 || hp[j].elements != sizes[j]) return false;
    }
    if (!weight_supported_embed(hw[d.w_embed], h) ||
        !weight_supported_dense(hw[d.w_fc_hidden], h, h) ||
        !weight_supported_dense(hw[d.w_fc_embed], h, h) ||
        !weight_supported_dense(hw[d.w_q], q_rows, h) ||
        !weight_supported_dense(hw[d.w_k], kv_rows, h) ||
        !weight_supported_dense(hw[d.w_v], kv_rows, h) ||
        !weight_supported_dense(hw[d.w_o], h, o_cols) ||
        !weight_supported_bf16_only(hw[d.w_router], e, h) ||
        !weight_supported_grouped(hw[d.w_gate_experts], e, i, h) ||
        !weight_supported_grouped(hw[d.w_up_experts], e, i, h) ||
        !weight_supported_grouped(hw[d.w_down_experts], e, h, i) ||
        !hc(d.w_attn_hc_down, 256u, w) || !hc(d.w_attn_hc_up, w, 256u) ||
        !hc(d.w_attn_hc_inject, 4u, w) ||
        !hc(d.w_mlp_hc_down, 256u, w) || !hc(d.w_mlp_hc_up, w, 256u) ||
        !hc(d.w_mlp_hc_inject, 4u, w) ||
        !hc(d.w_mixer_down, 256u, w) || !hc(d.w_mixer_up, w, 256u)) return false;
    if (has_shared &&
        (!weight_supported_bf16_only(hw[d.w_shared_gate], 1u, h) ||
         !weight_supported_dense(hw[d.w_shared_gate_proj], i, h) ||
         !weight_supported_dense(hw[d.w_shared_up_proj], i, h) ||
         !weight_supported_dense(hw[d.w_shared_down_proj], h, i))) return false;
    d.p_enorm = 0u;
    d.p_hnorm = 1u;
    d.p_attn_hc_norm = 2u;
    d.p_mlp_hc_norm = 3u;
    d.p_q_norm = 4u;
    d.p_k_norm = 5u;
    d.p_mixer_norm = 6u;
    return true;
}

struct alignas(64) McuBatchMtpPayload {
    mcu::McuBatchMtpDraftArgs draft0_args{};
    mcu::McuBatchMtpDraftStepArgs ngram_prep_args{};
    mcu::McuBatchMtpHeadArgs draft0_head_args{};
    mcu::McuBatchMtpDraftStepArgs draft0_step_args{};
    mcu::McuBatchMtpDraftArgs draft1_args{};
    mcu::McuBatchMtpHeadArgs draft1_head_args{};
    mcu::McuBatchMtpDraftStepArgs draft1_step_args{};
    mcu::McuBatchMtpDraftArgs draft2_args{};
    mcu::McuBatchMtpHeadArgs draft2_head_args{};
    mcu::McuBatchMtpDraftStepArgs draft2_step_args{};
    mcu::McuBatchMtpPleGatherArgs ple_gather_args{};
    mcu::McuBatchMtpVerifyArgs verify_args{};
    mcu::McuBatchMtpHeadArgs verify_head_args{};
    mcu::McuBatchMtpAcceptArgs accept_args{};
    mcu::McuBatchMtpRollbackArgs rollback_args{};
    mcu::McuBatchMtpGdnFlushArgs gdn_flush_args{};
    mcu::McuBatchMtpCopyHiddenArgs copy_hidden_args{};
    mcu::McuBatchMtpGdnAnchorState anchor{};
    mcu::McuShadowNgramState shadow_ngram[mcu::kBatchMtpMaxSlots]{};
    mcu::McuBatchMtpSlotSamplingState sampling_state{};
    mcu::McuBatchMtpSampleArgs draft0_sample_args{};
    mcu::McuBatchMtpSampleArgs draft1_sample_args{};
    mcu::McuBatchMtpSampleArgs draft2_sample_args{};
    mcu::McuBatchMtpSampleArgs verify_sample_args{};

    int32_t verify_tokens[mcu::kBatchMtpMaxVerifyRows]{};
    uint32_t verify_positions[mcu::kBatchMtpMaxVerifyRows]{};
    uint32_t verify_slots[mcu::kBatchMtpMaxVerifyRows]{};
    int32_t draft0_tokens[mcu::kBatchMtpMaxVerifyRows]{};
    uint32_t draft0_positions[mcu::kBatchMtpMaxVerifyRows]{};
    uint8_t draft0_row_slot[mcu::kBatchMtpMaxVerifyRows]{};
    uint8_t draft0_row_hidden_off[mcu::kBatchMtpMaxVerifyRows]{};
    int32_t draft1_tokens[mcu::kBatchMtpMaxSlots]{};
    uint32_t draft1_positions[mcu::kBatchMtpMaxSlots]{};
    uint8_t draft1_row_slot[mcu::kBatchMtpMaxSlots]{};
    uint8_t draft1_row_hidden_off[mcu::kBatchMtpMaxSlots]{};
    int32_t draft2_tokens[mcu::kBatchMtpMaxSlots]{};
    uint32_t draft2_positions[mcu::kBatchMtpMaxSlots]{};
    uint8_t draft2_row_slot[mcu::kBatchMtpMaxSlots]{};
    uint8_t draft2_row_hidden_off[mcu::kBatchMtpMaxSlots]{};
    uint32_t cur_target_pos[mcu::kBatchMtpMaxSlots]{};
    uint32_t branch_skip_draft_flag = 0u;
    uint32_t branch_d0_skip_flag = 0u;
    uint32_t loop_continue_flag = 0u;
    uint32_t error_word = 0u;

    WeightSlot draft_weights[32]{};
    StaticParameterSlot draft_params[16]{};
};

struct McuBatchMtpRuntime {
    int device = -1;
    uint32_t tp_size = 1u;
    bool initialized = false;
    mcu::GpuMcuPersistentSession session;

    mcu::GpuMcuAqlCodeObject mod_batch_mtp;
    mcu::GpuAqlKernelMetadata km_draft_fp8{};
    mcu::GpuAqlKernelMetadata km_verify_rotg4{};
    mcu::GpuAqlKernelMetadata km_verify_bf16{};
    mcu::GpuAqlKernelMetadata km_verify_fp8{};
    mcu::GpuAqlKernelMetadata km_hs_rot_prep{};
    mcu::GpuAqlKernelMetadata km_hs_fwd_r4{};
    mcu::GpuAqlKernelMetadata km_hs_fwd_wmma16{};
    mcu::GpuAqlKernelMetadata km_hs_fwd_wmma48{};
    mcu::GpuAqlKernelMetadata km_hs_pick{};
    mcu::GpuAqlKernelMetadata km_hs_dedup{};
    mcu::GpuAqlKernelMetadata km_hs_refine_argmax{};
    mcu::GpuAqlKernelMetadata km_draft_step{};
    mcu::GpuAqlKernelMetadata km_ple_gather{};
    mcu::GpuAqlKernelMetadata km_accept_step{};
    mcu::GpuAqlKernelMetadata km_rollback{};
    mcu::GpuAqlKernelMetadata km_gdn_flush{};
    mcu::GpuAqlKernelMetadata km_copy_hidden{};
    mcu::GpuAqlKernelMetadata km_sample_screened{};
    mcu::GpuAqlKernelMetadata km_sample_full_s1{};
    mcu::GpuAqlKernelMetadata km_sample_full_s2{};

    McuBatchMtpPayload* dev_payload = nullptr;
    mcu::McuBatchMtpAcceptOutput* host_accept_out = nullptr;
    mcu::McuBatchMtpAcceptOutput* dev_accept_out = nullptr;

    krn::Qwen4_35bCtrl* dev_draft_ctrl = nullptr;
    krn::Qwen4_35bVerifyCtrl* dev_draft_verify_ctrl = nullptr;
    krn::Qwen4_35bCtrl* dev_verify_ctrl_sync = nullptr;
    krn::Qwen4_35bVerifyCtrl* dev_verify_ctrl = nullptr;
    uint8_t* dev_draft_scratch = nullptr;
    krn::Qwen4_35bLayerDesc* dev_layers = nullptr;

    ::shelf::bf16_t* dev_draft0_wide_out = nullptr;
    ::shelf::bf16_t* dev_draft1_wide_out = nullptr;
    ::shelf::bf16_t* dev_draft0_final_out = nullptr;
    ::shelf::bf16_t* dev_draft1_final_out = nullptr;
    ::shelf::bf16_t* dev_verify_wide_out = nullptr;
    ::shelf::bf16_t* dev_verify_final_out = nullptr;
    ::shelf::bf16_t* dev_ple_external = nullptr;
    uint8_t* dev_block_mask = nullptr;
    std::size_t dev_block_mask_bytes = 0u;
    float* dev_qsa_scores = nullptr;
    std::size_t dev_qsa_scores_bytes = 0u;

    int8_t* hs_x_codes = nullptr;
    float* hs_x_scales = nullptr;
    void* hs_scratch = nullptr;
    std::size_t hs_scratch_bytes = 0u;
    float* refine_max_val = nullptr;
    int32_t* refine_max_id = nullptr;

    float* gdn_pp_delta = nullptr;
    float* gdn_pp_k = nullptr;
    float* gdn_pp_a = nullptr;
    uint32_t gdn_bank_rows = 0u;

    float* dev_sampling_logits = nullptr;
    std::size_t dev_sampling_logits_bytes = 0u;
    struct SamplePartitions {
        static constexpr std::size_t count = mcu::kBatchMtpMaxVerifyRows * mcu::kBatchMtpSampleParts;
        float values[count * mcu::kBatchMtpSampleMaxTopK];
        int32_t ids[count * mcu::kBatchMtpSampleMaxTopK];
        uint32_t invalid[count];
    };
    SamplePartitions* dev_sample_parts = nullptr;
    int32_t* dev_sampled_tokens = nullptr;
    uint32_t* dev_presence_bitsets = nullptr;
    uint32_t* host_presence_staging = nullptr;
    std::size_t dev_presence_bitset_words = 0u;

    struct alignas(64) ShadowNgramBankData {
        int32_t ring[mcu::kMcuShadowNgramRingCap];
        uint32_t buckets3[mcu::kMcuShadowNgramBuckets * mcu::kMcuShadowNgramWays];
        uint32_t buckets4[mcu::kMcuShadowNgramBuckets * mcu::kMcuShadowNgramWays];
    };
    struct SlotNgramBank {
        ShadowNgramBankData* dev_data = nullptr;
        ShadowNgramBankData* host_stage = nullptr;
        bool resident = false;
        const void* matcher_ptr = nullptr;
        uint64_t history_generation = 0u;
        uint32_t seq_slot = 0u;
        uint64_t synced_len = 0u;
        uint32_t total_tokens = 0u;
        uint64_t prefix_hash = 0u;
        uint32_t copy_mode = 0u;
        uint32_t copy_streak = 0u;
        uint32_t fail_streak = 0u;
    };
    std::array<SlotNgramBank, mcu::kBatchMtpMaxSlots> ngram_banks{};
    uint32_t allocated_ngram_banks = 0u;

    const Program* cached_program = nullptr;
    size_t cached_dispatch_count = 0u;
    const void* cached_direct_state = nullptr;
    ParsedQwen4Target parsed_target{};

    Status init(int dev, uint32_t tp) {
        if (initialized) return Status::make_ok();
        device = dev;
        tp_size = tp;

        const mcu::GpuMcuWorkerImage img = gpu_mcu_qwen4_batch_mtp_image();
        const char* const draft_sym = (tp == 2u)
            ? mcu::kGpuMcuBatchMtpDraftTp2Fp8Symbol : mcu::kGpuMcuBatchMtpDraftFp8Symbol;
        const char* const verify_rotg4_sym = (tp == 2u)
            ? mcu::kGpuMcuBatchMtpVerifyTp2RotG4Symbol : mcu::kGpuMcuBatchMtpVerifyRotG4Symbol;
        const char* const verify_bf16_sym = (tp == 2u)
            ? mcu::kGpuMcuBatchMtpVerifyTp2Bf16Symbol : mcu::kGpuMcuBatchMtpVerifyBf16Symbol;
        const char* const verify_fp8_sym = (tp == 2u)
            ? mcu::kGpuMcuBatchMtpVerifyTp2Fp8Symbol : mcu::kGpuMcuBatchMtpVerifyFp8Symbol;
        const std::array<const char*, 4> coop_syms{
            draft_sym,
            verify_rotg4_sym,
            verify_bf16_sym,
            verify_fp8_sym,
        };
        const std::array<mcu::GpuMcuCoopImageRequirement, 1> coop_reqs{
            mcu::GpuMcuCoopImageRequirement{img, coop_syms},
        };
        if (const Status st = session.init_substrate(dev, coop_reqs); !st.ok()) {
            return st;
        }
        const uint32_t active_grid = session.active_grid();
        auto& queue = session.queue();

        auto mod_res = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, draft_sym);
        if (!mod_res.ok()) {
            return mod_res.status().with_context(draft_sym);
        }
        mod_batch_mtp = mod_res.release();
        km_draft_fp8 = mod_batch_mtp.metadata();
        Status load_error = Status::make_ok();
        auto resolve_km = [&](mcu::GpuAqlKernelMetadata& dst, const char* sym) -> bool {
            auto r = mod_batch_mtp.resolve_symbol(queue, sym);
            if (!r.ok()) {
                load_error = r.status().with_context(sym);
                return false;
            }
            dst = r.value();
            return true;
        };
        if (!resolve_km(km_verify_rotg4, verify_rotg4_sym) ||
            !resolve_km(km_verify_bf16, verify_bf16_sym) ||
            !resolve_km(km_verify_fp8, verify_fp8_sym) ||
            !resolve_km(km_hs_rot_prep, mcu::kGpuMcuBatchHsRotatePrepSymbol) ||
            !resolve_km(km_hs_fwd_r4, mcu::kGpuMcuBatchHsFwdR4Symbol) ||
            !resolve_km(km_hs_fwd_wmma16, mcu::kGpuMcuBatchHsFwdWmma16Symbol) ||
            !resolve_km(km_hs_fwd_wmma48, mcu::kGpuMcuBatchHsFwdWmma48Symbol) ||
            !resolve_km(km_hs_pick, mcu::kGpuMcuBatchHsPickSymbol) ||
            !resolve_km(km_hs_dedup, mcu::kGpuMcuBatchHsDedupSymbol) ||
            !resolve_km(km_hs_refine_argmax, mcu::kGpuMcuBatchHsRefineArgmaxSymbol) ||
            !resolve_km(km_draft_step, mcu::kGpuMcuBatchMtpDraftStepSymbol) ||
            !resolve_km(km_ple_gather, mcu::kGpuMcuBatchMtpPleGatherSymbol) ||
            !resolve_km(km_accept_step, mcu::kGpuMcuBatchMtpAcceptStepSymbol) ||
            !resolve_km(km_rollback, mcu::kGpuMcuBatchMtpRollbackSymbol) ||
            !resolve_km(km_gdn_flush, mcu::kGpuMcuBatchMtpGdnFlushSymbol) ||
            !resolve_km(km_copy_hidden, mcu::kGpuMcuBatchMtpCopyHiddenSymbol) ||
            !resolve_km(km_sample_screened, mcu::kGpuMcuBatchMtpSampleScreenedSymbol) ||
            !resolve_km(km_sample_full_s1, mcu::kGpuMcuBatchMtpSampleFullS1Symbol) ||
            !resolve_km(km_sample_full_s2, mcu::kGpuMcuBatchMtpSampleFullS2Symbol)) {
            return load_error;
        }

        mcu::GpuMcuSessionTableSpec tspec{};
        tspec.plan_nodes = kPlanNodes;
        tspec.variant_count = kVariants;
        tspec.ptr_slots = kPtrSlots;
        tspec.kernarg_slots = 64u;
        tspec.kernarg_slot_stride = 512u;
        tspec.completion_count = 4u;
        if (const Status st = session.allocate_tables(tspec); !st.ok()) {
            return st;
        }
        hs_scratch_bytes = krn::head_screen_scratch_bytes(
            mcu::kBatchMtpMaxVerifyRows, 262144u, 4096u, 64u);
        if (hs_scratch_bytes < 1024u * 1024u) hs_scratch_bytes = 1024u * 1024u;

        hipError_t alloc_err = hipSuccess;
        if ((alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_payload), sizeof(McuBatchMtpPayload))) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_accept_out), sizeof(mcu::McuBatchMtpAcceptOutput),
                          hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_accept_out), host_accept_out, 0u)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft_ctrl), sizeof(krn::Qwen4_35bCtrl))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft_verify_ctrl), sizeof(krn::Qwen4_35bVerifyCtrl))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_verify_ctrl_sync), sizeof(krn::Qwen4_35bCtrl))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_verify_ctrl), sizeof(krn::Qwen4_35bVerifyCtrl))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft_scratch), mcu::kBatchMtpDraftScratchBytes)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_layers), krn::kQwen4_35bLayers * sizeof(krn::Qwen4_35bLayerDesc))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft0_wide_out),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft1_wide_out),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxSlots) * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft0_final_out),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxSlots) * krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft1_final_out),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxSlots) * krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_verify_wide_out),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_verify_final_out),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_ple_external),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&hs_x_codes),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * 4096u)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&hs_x_scales),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * 32u * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(&hs_scratch, hs_scratch_bytes)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&refine_max_val),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * kMaxHsBlocks * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&refine_max_id),
                      static_cast<std::size_t>(mcu::kBatchMtpMaxVerifyRows) * kMaxHsBlocks * sizeof(int32_t))) != hipSuccess) {
            if (alloc_err == hipErrorOutOfMemory) {
                return Status::insufficient_memory("hipMalloc(mcu batch mtp)", __FILE__, __LINE__);
            }
            return Status::hip_error("hipMalloc(mcu batch mtp)", hipGetErrorString(alloc_err),
                                     __FILE__, __LINE__);
        }
        if (hipMemsetAsync(dev_draft_ctrl, 0, sizeof(krn::Qwen4_35bCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_draft_verify_ctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_verify_ctrl_sync, 0, sizeof(krn::Qwen4_35bCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_verify_ctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl), session.copy_stream()) != hipSuccess) {
            return Status::hip_error("hipMemsetAsync(mcu batch mtp)", "init failed", __FILE__, __LINE__);
        }
        *host_accept_out = mcu::McuBatchMtpAcceptOutput{};

        std::array<mcu::McuPtrArg, kPtrSlots> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_args);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_head_args);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_step_args);
        h_ptrs[3].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_args);
        h_ptrs[4].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_head_args);
        h_ptrs[5].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_step_args);
        h_ptrs[6].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft2_args);
        h_ptrs[7].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft2_head_args);
        h_ptrs[8].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft2_step_args);
        h_ptrs[9].ptr = reinterpret_cast<uint64_t>(&dev_payload->ple_gather_args);
        h_ptrs[10].ptr = reinterpret_cast<uint64_t>(&dev_payload->verify_args);
        h_ptrs[11].ptr = reinterpret_cast<uint64_t>(&dev_payload->verify_head_args);
        h_ptrs[12].ptr = reinterpret_cast<uint64_t>(&dev_payload->accept_args);
        h_ptrs[13].ptr = reinterpret_cast<uint64_t>(&dev_payload->rollback_args);
        h_ptrs[14].ptr = reinterpret_cast<uint64_t>(&dev_payload->loop_continue_flag);
        h_ptrs[15].ptr = reinterpret_cast<uint64_t>(&dev_payload->gdn_flush_args);
        h_ptrs[16].ptr = reinterpret_cast<uint64_t>(&dev_payload->copy_hidden_args);
        h_ptrs[17].ptr = reinterpret_cast<uint64_t>(&dev_payload->ngram_prep_args);
        h_ptrs[18].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_skip_draft_flag);
        h_ptrs[19].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_d0_skip_flag);
        h_ptrs[20].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_sample_args);
        h_ptrs[21].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_sample_args);
        h_ptrs[22].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft2_sample_args);
        h_ptrs[23].ptr = reinterpret_cast<uint64_t>(&dev_payload->verify_sample_args);

        std::array<mcu::McuPlanNode, kPlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kPlanNodes> h_srcs{};
        std::array<mcu::McuRuntimeNodeBinding, kPlanNodes> h_bind{};

        const uint32_t kHwBar = mcu::kMcuNodeDispatch;
        const uint32_t kHwBarSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;

        auto def = [&](uint32_t pc, uint16_t var_id, uint32_t flags, int32_t ptr_idx,
                       uint16_t next_pc = 0xFFFFu) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = (next_pc == 0xFFFFu) ? static_cast<uint16_t>(pc + 1u) : next_pc;
            if (ptr_idx >= 0) {
                h_srcs[pc] = mcu::McuKernargSourceDesc{
                    reinterpret_cast<uint64_t>(session.ptr_args() + ptr_idx),
                    sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
            }
            h_bind[pc].enabled = 1u;
            h_bind[pc].variant_id = var_id;
            h_bind[pc].variant_override = 0xFFFFFFFFu;
            h_bind[pc].workgroup_count_x = 1u;
            h_bind[pc].workgroup_count_y = 1u;
            h_bind[pc].workgroup_count_z = 1u;
        };

        def(0u, 0u, kHwBar, 0);
        def(1u, 11u, kHwBarSig, 17);
        def(2u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(3u, kPcPleGather, mcu::kMcuNodeMtpLoopBranch, 18, 4u);
        def(4u, 4u, kHwBar, 1);
        def(5u, 5u, kHwBar, 1);
        def(6u, 8u, kHwBar, 1);
        def(7u, 9u, kHwBar, 1);
        def(8u, 10u, kHwBar, 1);
        def(9u, 17u, kHwBar, 20);
        def(10u, 11u, kHwBar, 2);
        def(11u, 11u, kHwBarSig, 2);
        def(12u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(13u, kPcPleGather, mcu::kMcuNodeMtpLoopBranch, 19, 14u);

        def(14u, 0u, kHwBar, 3);
        def(15u, 4u, kHwBar, 4);
        def(16u, 5u, kHwBar, 4);
        def(17u, 8u, kHwBar, 4);
        def(18u, 9u, kHwBar, 4);
        def(19u, 10u, kHwBar, 4);
        def(20u, 17u, kHwBar, 21);
        def(21u, 11u, kHwBar, 5);

        def(22u, 0u, kHwBar, 6);
        def(23u, 4u, kHwBar, 7);
        def(24u, 5u, kHwBar, 7);
        def(25u, 8u, kHwBar, 7);
        def(26u, 9u, kHwBar, 7);
        def(27u, 10u, kHwBar, 7);
        def(28u, 17u, kHwBar, 22);
        def(29u, 11u, kHwBar, 8);

        def(30u, 12u, kHwBar, 9);
        def(31u, 1u, kHwBar, 10);
        def(32u, 4u, kHwBar, 11);
        def(33u, 5u, kHwBar, 11);
        def(34u, 8u, kHwBar, 11);
        def(35u, 9u, kHwBar, 11);
        def(36u, 10u, kHwBar, 11);
        def(37u, 17u, kHwBar, 23);
        def(38u, 19u, kHwBar, 23);

        def(39u, 13u, kHwBar, 12);
        def(40u, 14u, kHwBarSig, 13);
        def(41u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(42u, 0u, mcu::kMcuNodeMtpLoopBranch, 14, 43u);
        def(43u, 15u, kHwBar, 15);
        def(44u, 16u, kHwBarSig, 16);
        def(45u, 0u, mcu::kMcuNodeWaitChain, -1);
        h_plan[46u].flags = mcu::kMcuNodeEnd;
        h_bind[46u].enabled = 1u;

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kVariants> h_vars{
            mcu::make_kernel_variant(0u, km_draft_fp8, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(1u, km_verify_rotg4, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(2u, km_verify_bf16, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(3u, km_verify_fp8, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(4u, km_hs_rot_prep, 0u, 128u, 16u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(5u, km_hs_fwd_r4, 0u, 128u, 1940u, wp),
            mcu::make_kernel_variant(6u, km_hs_fwd_wmma16, 0u, 256u, 1940u, wp),
            mcu::make_kernel_variant(7u, km_hs_fwd_wmma48, 0u, 256u, 1940u, wp),
            mcu::make_kernel_variant(8u, km_hs_pick, 0u, 512u, 16u, wp),
            mcu::make_kernel_variant(9u, km_hs_dedup, 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(10u, km_hs_refine_argmax, 0u, 256u, 256u, wp),
            mcu::make_kernel_variant(11u, km_draft_step, 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(12u, km_ple_gather, 0u, 256u, 16u, wp),
            mcu::make_kernel_variant(13u, km_accept_step, 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(14u, km_rollback, 0u, 256u, 80u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(15u, km_gdn_flush, 0u, 256u, 128u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 30u),
            mcu::make_kernel_variant(16u, km_copy_hidden, 0u, 256u, 16u, wp),
            mcu::make_kernel_variant(17u, km_sample_screened, 0u, 256u,
                                     mcu::kBatchMtpMaxVerifyRows, wp),
            mcu::make_kernel_variant(18u, km_sample_full_s1, 0u, 256u,
                                     mcu::kBatchMtpMaxVerifyRows * mcu::kBatchMtpSampleParts, wp),
            mcu::make_kernel_variant(19u, km_sample_full_s2, 0u, 256u,
                                     mcu::kBatchMtpMaxVerifyRows, wp),
        };
        std::array<mcu::GpuMcuRetainedPacket, kVariants> h_ret{};
        for (uint32_t i = 0u; i < kVariants; ++i) h_ret[i] = h_vars[i].packet;

        if (const Status st = session.upload_tables(
                h_ptrs.data(), h_ptrs.size(),
                h_plan.data(), h_plan.size(),
                h_vars.data(), h_vars.size(),
                h_ret.data(), h_ret.size(),
                h_srcs.data(), h_srcs.size(),
                h_bind.data(), h_bind.size());
            !st.ok()) {
            return st;
        }

        mcu::GpuMcuSessionFsmSpec fspec{};
        fspec.plan_id = 0x424d5450u;
        fspec.variant_count = kVariants;
        fspec.lds_budget_bytes = mcu::kGpuMcuDefaultFsmDynamicLdsBytes;
        fspec.chain_max_rows = 64u;
        fspec.queue_ahead_depth = 64u;
        fspec.doorbell_batch = 8u;
        if (const Status st = session.create_and_configure_fsm(fspec); !st.ok()) {
            return st;
        }

        initialized = true;
        return Status::make_ok();
    }

    Status start_controller(hipStream_t stream) {
        return session.ensure_started(stream);
    }

    Status ensure_gdn_buffers(uint32_t bank_rows) noexcept {
        if (bank_rows == 0u) return Status::make_ok();
        if (bank_rows > mcu::kBatchMtpGdnBankRows) {
            return Status::out_of_range("MCU batch MTP GDN bank rows", __FILE__, __LINE__);
        }
        if (gdn_bank_rows >= bank_rows && gdn_pp_delta != nullptr &&
            gdn_pp_k != nullptr && gdn_pp_a != nullptr) {
            return Status::make_ok();
        }
        if (session.fsm().launched()) {
            return Status::invalid_state("MCU batch MTP GDN resize while running", __FILE__, __LINE__);
        }
        auto free_gdn = [&]() -> Status {
            Status first = Status::make_ok();
            auto drop = [&](float*& p) {
                if (p != nullptr) {
                    const hipError_t ferr = hipFree(p);
                    if (ferr != hipSuccess && first.ok()) {
                        first = Status::hip_error("hipFree(mcu batch mtp gdn)",
                                                  hipGetErrorString(ferr), __FILE__, __LINE__);
                    }
                    p = nullptr;
                }
            };
            drop(gdn_pp_delta);
            drop(gdn_pp_k);
            drop(gdn_pp_a);
            gdn_bank_rows = 0u;
            return first;
        };
        if (const Status st = free_gdn(); !st.ok()) return st;
        const uint32_t gdn_vh = 32u / (tp_size == 2u ? 2u : 1u);
        const std::size_t gdn_bank_elems =
            static_cast<std::size_t>(kMaxGdnStates) * 2u * bank_rows * (gdn_vh * 128u);
        const std::size_t gdn_a_bank_elems =
            static_cast<std::size_t>(kMaxGdnStates) * 2u * bank_rows * gdn_vh;
        hipError_t alloc_err = hipSuccess;
        if ((alloc_err = hipMalloc(reinterpret_cast<void**>(&gdn_pp_delta), gdn_bank_elems * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&gdn_pp_k), gdn_bank_elems * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&gdn_pp_a), gdn_a_bank_elems * sizeof(float))) != hipSuccess) {
            if (const Status st = free_gdn(); !st.ok()) return st;
            if (alloc_err == hipErrorOutOfMemory) {
                return Status::insufficient_memory("hipMalloc(mcu batch mtp gdn)", __FILE__, __LINE__);
            }
            return Status::hip_error("hipMalloc(mcu batch mtp gdn)", hipGetErrorString(alloc_err),
                                     __FILE__, __LINE__);
        }
        gdn_bank_rows = bank_rows;
        return Status::make_ok();
    }

    Status ensure_qsa_buffers(std::size_t mask_bytes, std::size_t score_bytes) noexcept {
        if (mask_bytes > 0u && dev_block_mask_bytes < mask_bytes) {
            if (dev_block_mask != nullptr) {
                if (hipFree(dev_block_mask) != hipSuccess) return Status::hip_error("hipFree(block_mask)", "free failed", __FILE__, __LINE__);
                dev_block_mask = nullptr;
                dev_block_mask_bytes = 0u;
            }
            if (const hipError_t alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_block_mask), mask_bytes); alloc_err != hipSuccess) {
                return Status::hip_error("hipMalloc(mcu batch mtp block_mask)",
                                         hipGetErrorString(alloc_err),
                                         __FILE__, __LINE__);
            }
            dev_block_mask_bytes = mask_bytes;
        }
        if (score_bytes > 0u && dev_qsa_scores_bytes < score_bytes) {
            if (dev_qsa_scores != nullptr) {
                if (hipFree(dev_qsa_scores) != hipSuccess) return Status::hip_error("hipFree(qsa_scores)", "free failed", __FILE__, __LINE__);
                dev_qsa_scores = nullptr;
                dev_qsa_scores_bytes = 0u;
            }
            if (const hipError_t alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_qsa_scores), score_bytes); alloc_err != hipSuccess) {
                return Status::hip_error("hipMalloc(mcu batch mtp qsa_scores)",
                                         hipGetErrorString(alloc_err),
                                         __FILE__, __LINE__);
            }
            dev_qsa_scores_bytes = score_bytes;
        }
        return Status::make_ok();
    }

    Status ensure_ngram_banks(uint32_t count) noexcept {
        if (count > mcu::kBatchMtpMaxSlots) count = mcu::kBatchMtpMaxSlots;
        for (uint32_t i = 0u; i < count; ++i) {
            auto& bk = ngram_banks[i];
            if (bk.dev_data == nullptr) {
                if (const hipError_t alloc_err = hipMalloc(reinterpret_cast<void**>(&bk.dev_data), sizeof(ShadowNgramBankData)); alloc_err != hipSuccess) {
                    return Status::hip_error("hipMalloc(mcu batch mtp shadow ngram)",
                                             hipGetErrorString(alloc_err),
                                             __FILE__, __LINE__);
                }
            }
            if (bk.host_stage == nullptr) {
                if (const hipError_t alloc_err = hipHostMalloc(reinterpret_cast<void**>(&bk.host_stage),
                                  sizeof(ShadowNgramBankData), hipHostMallocDefault); alloc_err != hipSuccess) {
                    return Status::hip_error("hipHostMalloc(mcu batch mtp shadow ngram)",
                                             hipGetErrorString(alloc_err),
                                             __FILE__, __LINE__);
                }
            }
        }
        if (count > allocated_ngram_banks) allocated_ngram_banks = count;
        return Status::make_ok();
    }

    Status ensure_stochastic_buffers(std::size_t logits_bytes, std::size_t words) noexcept {
        auto allocation_error = [](const char* operation, hipError_t error) {
            if (error == hipErrorOutOfMemory) {
                return Status::insufficient_memory(operation, __FILE__, __LINE__);
            }
            return Status::hip_error(operation, hipGetErrorString(error), __FILE__, __LINE__);
        };
        hipError_t err = hipSuccess;
        if (dev_sampling_logits_bytes < logits_bytes) {
            if (dev_sampling_logits != nullptr) {
                if (hipFree(dev_sampling_logits) != hipSuccess) {
                    return Status::hip_error("hipFree(batch mtp logits)", "free failed",
                                             __FILE__, __LINE__);
                }
                dev_sampling_logits = nullptr;
                dev_sampling_logits_bytes = 0u;
            }
            if ((err = hipMalloc(reinterpret_cast<void**>(&dev_sampling_logits), logits_bytes)) != hipSuccess) {
                return allocation_error("hipMalloc(batch mtp logits)", err);
            }
            dev_sampling_logits_bytes = logits_bytes;
        }
        if (dev_sampled_tokens == nullptr &&
            (err = hipMalloc(reinterpret_cast<void**>(&dev_sampled_tokens),
                             mcu::kBatchMtpMaxVerifyRows * sizeof(int32_t))) != hipSuccess) {
            return allocation_error("hipMalloc(batch mtp tokens)", err);
        }
        if (words != 0u) {
            if (dev_sample_parts == nullptr &&
                (err = hipMalloc(reinterpret_cast<void**>(&dev_sample_parts), sizeof(SamplePartitions))) != hipSuccess) {
                return allocation_error("hipMalloc(batch mtp partitions)", err);
            }
            if (dev_presence_bitset_words < words) {
                if (dev_presence_bitsets != nullptr) {
                    if (hipFree(dev_presence_bitsets) != hipSuccess) {
                        return Status::hip_error("hipFree(batch mtp presence)", "free failed",
                                                 __FILE__, __LINE__);
                    }
                    dev_presence_bitsets = nullptr;
                }
                if (host_presence_staging != nullptr) {
                    if (hipHostFree(host_presence_staging) != hipSuccess) {
                        return Status::hip_error("hipHostFree(batch mtp presence)", "free failed",
                                                 __FILE__, __LINE__);
                    }
                    host_presence_staging = nullptr;
                }
                dev_presence_bitset_words = 0u;
                const std::size_t bytes =
                    static_cast<std::size_t>(mcu::kBatchMtpMaxSlots) * words * sizeof(uint32_t);
                if ((err = hipMalloc(reinterpret_cast<void**>(&dev_presence_bitsets), bytes)) != hipSuccess) {
                    return allocation_error("hipMalloc(batch mtp presence)", err);
                }
                if ((err = hipHostMalloc(reinterpret_cast<void**>(&host_presence_staging), bytes,
                                         hipHostMallocDefault)) != hipSuccess) {
                    return allocation_error("hipHostMalloc(batch mtp presence)", err);
                }
                dev_presence_bitset_words = words;
            }
        }
        return Status::make_ok();
    }

    void reset_ngram_cache() noexcept {
        for (auto& bk : ngram_banks) {
            bk.resident = false;
            bk.matcher_ptr = nullptr;
            bk.synced_len = 0u;
            bk.total_tokens = 0u;
            bk.prefix_hash = 0u;
            bk.copy_mode = 0u;
            bk.copy_streak = 0u;
            bk.fail_streak = 0u;
        }
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        int prev_dev = -1;
        bool switched = false;
        if (device >= 0 && hipGetDevice(&prev_dev) == hipSuccess && prev_dev != device) {
            if (hipSetDevice(device) == hipSuccess) switched = true;
        }
        note(session.stop_and_drain_for_shutdown());
        if (!session.safe_to_free()) {
            if (switched) (void)hipSetDevice(prev_dev);
            return first;
        }
        auto free_dev = [&](auto*& p) {
            if (p != nullptr) {
                if (hipFree(p) != hipSuccess) {
                    note(Status::hip_error("hipFree(mcu batch mtp)", "free failed",
                                           __FILE__, __LINE__));
                }
                p = nullptr;
            }
        };
        free_dev(dev_payload);
        free_dev(dev_draft_ctrl);
        free_dev(dev_draft_verify_ctrl);
        free_dev(dev_verify_ctrl_sync);
        free_dev(dev_verify_ctrl);
        free_dev(dev_draft_scratch);
        free_dev(dev_layers);
        free_dev(dev_draft0_wide_out);
        free_dev(dev_draft1_wide_out);
        free_dev(dev_draft0_final_out);
        free_dev(dev_draft1_final_out);
        free_dev(dev_verify_wide_out);
        free_dev(dev_verify_final_out);
        free_dev(dev_ple_external);
        free_dev(dev_block_mask);
        dev_block_mask_bytes = 0u;
        free_dev(dev_qsa_scores);
        dev_qsa_scores_bytes = 0u;
        free_dev(hs_x_codes);
        free_dev(hs_x_scales);
        free_dev(hs_scratch);
        free_dev(refine_max_val);
        free_dev(refine_max_id);
        free_dev(gdn_pp_delta);
        free_dev(gdn_pp_k);
        free_dev(gdn_pp_a);
        gdn_bank_rows = 0u;
        free_dev(dev_sampling_logits);
        dev_sampling_logits_bytes = 0u;
        free_dev(dev_sample_parts);
        free_dev(dev_sampled_tokens);
        free_dev(dev_presence_bitsets);
        if (host_presence_staging != nullptr) {
            if (hipHostFree(host_presence_staging) != hipSuccess) {
                note(Status::hip_error("hipHostFree(batch mtp presence)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_presence_staging = nullptr;
        }
        dev_presence_bitset_words = 0u;
        for (auto& bk : ngram_banks) {
            free_dev(bk.dev_data);
            if (bk.host_stage != nullptr) {
                if (hipHostFree(bk.host_stage) != hipSuccess) {
                    note(Status::hip_error("hipHostFree(mcu batch mtp shadow ngram)", "free failed",
                                           __FILE__, __LINE__));
                }
                bk.host_stage = nullptr;
            }
            bk.resident = false;
            bk.matcher_ptr = nullptr;
            bk.synced_len = 0u;
            bk.total_tokens = 0u;
            bk.prefix_hash = 0u;
            bk.copy_mode = 0u;
            bk.copy_streak = 0u;
            bk.fail_streak = 0u;
        }
        allocated_ngram_banks = 0u;
        if (host_accept_out != nullptr) {
            if (hipHostFree(host_accept_out) != hipSuccess) note(Status::hip_error("hipHostFree", "accept", __FILE__, __LINE__));
            host_accept_out = nullptr;
            dev_accept_out = nullptr;
        }
        note(mod_batch_mtp.shutdown());
        note(session.release_resources());
        cached_program = nullptr;
        cached_dispatch_count = 0u;
        cached_direct_state = nullptr;
        parsed_target = ParsedQwen4Target{};
        initialized = false;
        device = -1;
        if (switched) (void)hipSetDevice(prev_dev);
        return first;
    }

    ~McuBatchMtpRuntime() { (void)shutdown(); }
};

struct McuBatchMtpTeam {
    uint32_t tp_size = 1u;
    std::array<std::unique_ptr<McuBatchMtpRuntime>, 2u> ranks{};

    bool safe_to_free() const noexcept {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (ranks[r] != nullptr && !ranks[r]->session.safe_to_free()) return false;
        }
        return true;
    }

    Status pause() noexcept {
        Status first = Status::make_ok();
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (ranks[r] == nullptr) continue;
            auto scope = shelf::gpu::ScopedDevice::create(ranks[r]->device);
            if (!scope.ok()) {
                if (first.ok()) first = scope.status();
                continue;
            }
            const Status st = ranks[r]->session.stop_resident();
            if (!st.ok()) {
                ranks[r]->initialized = false;
                if (first.ok()) first = st;
            }
        }
        return first;
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (ranks[r] == nullptr) continue;
            const Status st = ranks[r]->shutdown();
            if (!st.ok() && first.ok()) first = st;
        }
        return first;
    }

    ~McuBatchMtpTeam() { (void)shutdown(); }
};

void destroy_batch_runtime(void* ptr) noexcept {
    auto* team = static_cast<McuBatchMtpTeam*>(ptr);
    (void)team->shutdown();
    if (!team->safe_to_free()) return;
    delete team;
}

const Program* select_target_program(const Executor& target) noexcept {
    if (!target.program_set_ready) return nullptr;
    for (const auto& p : target.program_set.programs) {
        if (!p.dispatches.empty()) return &p;
    }
    return nullptr;
}

Status trim_kv_to_position(state::PagedSequenceState& seq, uint32_t page_tokens, hipStream_t stream) noexcept {
    return rt_ns::spec_trim_kv_to_position(seq, page_tokens, stream);
}

}

mcu::GpuMcuWorkerImage gpu_mcu_qwen4_batch_mtp_image() noexcept {
    return {shelf_gpu_mcu_qwen4_batch_mtp_draft_hsaco,
            sizeof(shelf_gpu_mcu_qwen4_batch_mtp_draft_hsaco)};
}

Status pause_qwen4_35b_mcu_batch_mtp(mtp_ns::MtpSpecBatchContext& context) noexcept {
    auto* team = static_cast<McuBatchMtpTeam*>(context.mcu_batch_runtime.get());
    if (!team) return Status::make_ok();
    return team->pause();
}

Status shutdown_qwen4_35b_mcu_batch_mtp(mtp_ns::MtpSpecBatchContext& context) noexcept {
    auto* team = static_cast<McuBatchMtpTeam*>(context.mcu_batch_runtime.get());
    if (!team) return Status::make_ok();
    const Status st = team->shutdown();
    if (team->safe_to_free()) context.mcu_batch_runtime.reset();
    return st;
}

Result<mtp_ns::MtpBatchStepResult> try_qwen4_35b_mcu_batch_mtp(
    mtp_ns::MtpSpecBatchContext& context,
    std::span<const mtp_ns::MtpSpecBatchSlot> slots) {
    mtp_ns::MtpBatchStepResult res{};

    Executor* target0 = context.target;
    const uint32_t tp_size = static_cast<uint32_t>(context.ranks.size());
    if (!context.initialized || target0 == nullptr || (tp_size != 1u && tp_size != 2u) ||
        context.shared_draft == nullptr ||
        slots.empty() || slots.size() > mcu::kBatchMtpMaxSlots ||
        context.shared_draft->kv_pool == nullptr ||
        (tp_size == 1u && (!context.peer_shared_drafts.empty() ||
                           context.shared_draft->sharded_head.enabled ||
                           (target0->mcu_mtp_runtime != nullptr && slots.size() == 1u) ||
                           target0->tp_barrier != nullptr)) ||
        (tp_size == 2u && (context.peer_shared_drafts.size() != 1u ||
                           context.peer_shared_drafts[0] == nullptr ||
                           context.peer_shared_drafts[0]->kv_pool == nullptr ||
                           context.ranks[1].target == nullptr)) ||
        rt_ns::ja_langmix_guard_enabled() || rt_ns::logit_bias_enabled() ||
        target0->config.stop_tokens.size() > mcu::kBatchMtpMaxStopTokens) {
        return res;
    }

    std::array<Executor*, 2u> targets{};
    std::array<mtp_ns::MtpDraftShared*, 2u> draft_shareds{};
    std::array<rt_ns::TpFineGrainedP2PView, 2u> fg_views{};
    for (uint32_t r = 0u; r < tp_size; ++r) {
        targets[r] = (r == 0u) ? target0 : context.ranks[r].target;
        draft_shareds[r] = (r == 0u) ? context.shared_draft.get() : context.peer_shared_drafts[r - 1u].get();
        Executor* const tr = targets[r];
        if (tr == nullptr || tr->cpu_moe || tr->cvec_device.valid() ||
            tr->kv_pool == nullptr || tr->kv_pool->is_tiered() || tr->sequence_pool == nullptr ||
            tr->head_screen_mode != krn::HeadScreenMode::Bit3 ||
            tr->head_screen_codes.data() == nullptr || tr->head_screen_scales.data() == nullptr ||
            tr->head_screen_source == nullptr || tr->host_weight_table == nullptr ||
            tr->host_parameter_table == nullptr) {
            return res;
        }
        if (tp_size == 2u) {
            if (tr->tp_barrier == nullptr) return res;
            fg_views[r] = tr->tp_barrier->fine_grained_p2p_view(static_cast<int>(r));
            if (fg_views[r].my_inbox == nullptr || fg_views[r].peer_inbox == nullptr ||
                fg_views[r].my_flags == nullptr || fg_views[r].peer_flags == nullptr ||
                fg_views[r].fg4_aborted == nullptr ||
                fg_views[r].mcu_my_aux == nullptr || fg_views[r].mcu_peer_aux == nullptr) {
                return res;
            }
        }
    }

    const krn::KVCacheDType kv_dtype = targets[0]->kv_pool->dtype();
    if (kv_dtype != krn::KVCacheDType::ROTG4 &&
        kv_dtype != krn::KVCacheDType::BF16 &&
        kv_dtype != krn::KVCacheDType::FP8_E4M3) {
        return res;
    }
    if (tp_size == 2u && targets[1]->kv_pool->dtype() != kv_dtype) {
        return res;
    }

    const uint32_t active_slots = static_cast<uint32_t>(slots.size());
    if (tp_size == 2u) {
        constexpr uint32_t tp2_max_slots = 4u;
        if (active_slots > tp2_max_slots) return res;
    }
    const int ngram_override = mcu::batch_mtp_env_ngram_override();
    uint32_t drafts = 0u;
    uint32_t long_copy_ready_slots = 0u;
    bool any_matcher = false;
    std::array<::shelf::scheduling::SamplingConfig, mcu::kBatchMtpMaxSlots> slot_samplings{};
    std::array<std::array<state::PagedSequenceState*, mcu::kBatchMtpMaxSlots>, 2u> target_seqs{};
    std::array<std::array<state::PagedSequenceState*, mcu::kBatchMtpMaxSlots>, 2u> draft_seqs{};
    std::array<std::array<const ::shelf::bf16_t*, mcu::kBatchMtpMaxSlots>, 2u> hidden_in_ptrs{};
    std::array<std::array<uint8_t*, mcu::kBatchMtpMaxSlots>, 2u> hidden_out_ptrs{};

    for (uint32_t s = 0u; s < active_slots; ++s) {
        const auto& sl = slots[s];
        if (sl.drafter == nullptr || sl.sequence == nullptr || sl.drafter->sequence == nullptr ||
            sl.sequence->mrope_delta != 0 || sl.drafter->sequence->mrope_delta != 0 ||
            sl.sequence->has_multimodal || sl.drafter->sequence->has_multimodal ||
            sl.remaining_tokens == 0u || sl.precomputed_drafts != nullptr ||
            sl.boundary_capture != nullptr ||
            sl.page_tokens != 0u || sl.stop_after_token >= 0) {
            return res;
        }
        const auto& dr = *sl.drafter;
        if (!dr.initialized || dr.serial_verify || dr.needs_block_align ||
            !dr.wide_hidden || dr.hidden_width != krn::kQwen4_35bWidth ||
            dr.hidden_cache.data() == nullptr || dr.constrained_sampling != nullptr ||
            dr.shared_draft != context.shared_draft.get() ||
            !dr.sequence->is_usable() || !sl.sequence->is_usable() ||
            dr.sequence->kv_pool() != context.shared_draft->kv_pool.get() ||
            sl.sequence->kv_pool() != targets[0]->kv_pool ||
            sl.sequence->slot >= targets[0]->sequence_pool->max_sequences() ||
            dr.window_tokens != slots.front().drafter->window_tokens ||
            dr.sink_tokens != slots.front().drafter->sink_tokens ||
            dr.sampling.langmix_guard_flags != 0u ||
            (dr.presence_token_count != 0u && dr.presence_tokens == nullptr)) {
            return res;
        }
        slot_samplings[s] = dr.sampling;
        const uint32_t sk = sl.use_slot_drafts ? sl.num_drafts : dr.num_drafts;
        if (sk == 0u || sk > mcu::kBatchMtpMaxDrafts || sk > dr.num_drafts ||
            sk >= sl.remaining_tokens || dr.hidden_cache.ndim() == 0u ||
            dr.hidden_cache.dim(0) < sk + 1u || sl.pending_token < 0) return res;
        if (sl.matcher != nullptr && dr.sampling.temperature == 0.0f) {
            any_matcher = true;
            if (active_slots == 1u && ngram_override != 1 &&
                sl.matcher->peek_long_copy_ready(
                    std::max(4u, sl.matcher->config().min_match), 1u)) {
                return res;
            }
            if (active_slots >= 2u && active_slots <= 4u && ngram_override < 0 &&
                sl.matcher->peek_long_copy_ready(
                    std::max(8u, sl.matcher->config().min_match), 7u)) {
                ++long_copy_ready_slots;
            }
        }
        if (s == 0u) drafts = sk;
        else if (sk != drafts) return res;

        if (!sl.ignore_eos &&
            ::shelf::scheduling::is_stop_token(targets[0]->config.stop_tokens, sl.pending_token)) {
            return res;
        }

        const uint32_t pos = sl.sequence->position;
        if (pos != dr.last_position + dr.last_tokens.size()) return res;
        const uint32_t prefix_rows = pos - dr.last_position;
        if (prefix_rows == 0u || prefix_rows > mcu::kBatchMtpMaxDrafts + 1u ||
            prefix_rows > dr.last_tokens.size() ||
            static_cast<uint64_t>(dr.last_hidden_offset) + prefix_rows > dr.hidden_cache.dim(0)) {
            return res;
        }

        target_seqs[0][s] = sl.sequence;
        draft_seqs[0][s] = dr.sequence.get();
        hidden_in_ptrs[0][s] = dr.hidden_cache.data<::shelf::bf16_t>() +
            static_cast<size_t>(dr.last_hidden_offset) * krn::kQwen4_35bWidth;
        hidden_out_ptrs[0][s] = dr.hidden_cache.data<uint8_t>();

        if (tp_size == 2u) {
            if (dr.tp_hook == nullptr || dr.peers.empty() ||
                dr.peers[0].sequence == nullptr || dr.peers[0].owner == nullptr) {
                return res;
            }
            auto* const tseq1 = dr.tp_hook->on_prefix_rank_sequence(*sl.sequence, 1u);
            auto* const dseq1 = dr.peers[0].sequence;
            auto* const owner1 = dr.peers[0].owner.get();
            if (tseq1 == nullptr || !tseq1->is_usable() || !dseq1->is_usable() ||
                tseq1->position != pos || tseq1->kv_pool() != targets[1]->kv_pool ||
                tseq1->slot >= targets[1]->sequence_pool->max_sequences() ||
                dseq1->kv_pool() != draft_shareds[1]->kv_pool.get() ||
                dseq1->slot >= draft_shareds[1]->executor.sequence_pool->max_sequences() ||
                owner1->hidden_cache.data() == nullptr || owner1->hidden_cache.ndim() == 0u ||
                owner1->hidden_cache.dim(0) < sk + 1u ||
                static_cast<uint64_t>(owner1->last_hidden_offset) + prefix_rows >
                    owner1->hidden_cache.dim(0)) {
                return res;
            }
            target_seqs[1][s] = tseq1;
            draft_seqs[1][s] = dseq1;
            hidden_in_ptrs[1][s] = owner1->hidden_cache.data<::shelf::bf16_t>() +
                static_cast<size_t>(owner1->last_hidden_offset) * krn::kQwen4_35bWidth;
            hidden_out_ptrs[1][s] = owner1->hidden_cache.data<uint8_t>();
        }

        for (uint32_t prev = 0u; prev < s; ++prev) {
            for (uint32_t r = 0u; r < tp_size; ++r) {
                if (target_seqs[r][prev]->slot == target_seqs[r][s]->slot ||
                    draft_seqs[r][prev]->slot == draft_seqs[r][s]->slot) {
                    return res;
                }
            }
        }
    }

    if (active_slots >= 2u && active_slots <= 4u && ngram_override < 0 &&
        long_copy_ready_slots == active_slots) {
        return res;
    }

    const rt_ns::SpecCouplingPolicy coupling_policy = rt_ns::resolve_spec_coupling_policy();
    const mcu::BatchMtpSamplingDecision samp_decision = mcu::classify_batch_mtp_sampling(
        std::span<const ::shelf::scheduling::SamplingConfig>(slot_samplings.data(), active_slots),
        coupling_policy);
    if (samp_decision.kind == mcu::BatchMtpSamplingKind::Unsupported) {
        return res;
    }
    if (tp_size == 2u && samp_decision.kind != mcu::BatchMtpSamplingKind::Greedy) {
        return res;
    }
    const bool is_stochastic_batch =
        (samp_decision.kind == mcu::BatchMtpSamplingKind::StochasticTopK);
    const bool batch_draft_gumbel_coupling =
        is_stochastic_batch && samp_decision.draft_gumbel_coupling;
    const bool any_presence_penalty =
        is_stochastic_batch && samp_decision.any_presence_penalty;

    const uint32_t verify_stride = drafts + 1u;
    const uint32_t verify_rows = active_slots * verify_stride;
    static_assert(mcu::kBatchMtpEmittedCap <= mtp_ns::kMtpMaxDrafts + 1u);
    if (verify_rows > mcu::kBatchMtpMaxVerifyRows || verify_rows > context.max_rows ||
        (context.verify_row_budget && verify_rows > context.verify_row_budget)) return res;

    std::array<const Program*, 2u> target_progs{};
    std::array<const void*, 2u> target_direct_states{};
    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto& draft_exec = draft_shareds[r]->executor;
        auto& draft_kv = *draft_shareds[r]->kv_pool;
        if (draft_kv.dtype() != krn::KVCacheDType::FP8_E4M3 ||
            draft_exec.sequence_pool == nullptr || draft_exec.cpu_moe ||
            draft_exec.host_weight_slots.empty() ||
            draft_exec.host_parameter_slots.empty()) {
            return res;
        }
        if (tp_size == 1u) {
            if (draft_exec.head_screen_mode != krn::HeadScreenMode::Bit3 ||
                draft_exec.head_screen_source != targets[r]->head_screen_source) {
                return res;
            }
        } else {
            bool draft_lm_ok = false;
            for (const auto& ws : draft_exec.host_weight_slots) {
                if (ws.format == quantization::WeightFormat::Exl3Mul24 &&
                    ws.payload.exl3.codes == targets[r]->head_screen_source) {
                    draft_lm_ok = true;
                    break;
                }
            }
            if (!draft_lm_ok) return res;
        }
        target_direct_states[r] = targets[r]->config.direct_forward.state.get();
        if (target_direct_states[r] == nullptr) {
            target_progs[r] = select_target_program(*targets[r]);
            if (target_progs[r] == nullptr) return res;
        }
    }

    const uint32_t target_page_tokens = targets[0]->kv_pool->page_tokens();
    const uint32_t draft_page_tokens = draft_shareds[0]->kv_pool->page_tokens();
    if (target_page_tokens == 0u || draft_page_tokens == 0u) return res;
    if (tp_size == 2u && (targets[1]->kv_pool->page_tokens() != target_page_tokens ||
                          draft_shareds[1]->kv_pool->page_tokens() != draft_page_tokens)) {
        return res;
    }

    uint32_t total_prefix_rows = 0u;
    for (uint32_t s = 0u; s < active_slots; ++s) {
        total_prefix_rows += slots[s].sequence->position - slots[s].drafter->last_position;
    }
    if (total_prefix_rows == 0u || total_prefix_rows > mcu::kBatchMtpMaxVerifyRows) {
        return res;
    }

    int orig_device = 0;
    if (hipGetDevice(&orig_device) != hipSuccess || orig_device != context.ranks[0].device) {
        return res;
    }
    for (uint32_t r = 0u; r < tp_size; ++r) {
        if (!mcu::gpu_mcu_device_supported(context.ranks[r].device)) return res;
    }

    const uint32_t max_rounds = mcu::batch_mtp_round_limit(
        mcu::batch_mtp_env_burst_rounds(), verify_stride, context.keep_batch_resident);

    uint64_t free_target_pages_per_slot = targets[0]->kv_pool->num_free_pages() / active_slots;
    uint64_t free_draft_pages_per_slot = draft_shareds[0]->kv_pool->num_free_pages() / active_slots;
    if (tp_size == 2u) {
        free_target_pages_per_slot = std::min<uint64_t>(
            free_target_pages_per_slot, targets[1]->kv_pool->num_free_pages() / active_slots);
        free_draft_pages_per_slot = std::min<uint64_t>(
            free_draft_pages_per_slot, draft_shareds[1]->kv_pool->num_free_pages() / active_slots);
    }

    std::array<uint32_t, mcu::kBatchMtpMaxSlots> slot_max_target_pos{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> slot_max_draft_pos{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> slot_reserve_tokens{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> slot_start_pos{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> slot_prefix_rows{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> slot_next_boundary{};

    uint32_t draft_stride = draft_shareds[0]->executor.sequence_pool->device_view().block_table_stride;
    if (tp_size == 2u) {
        draft_stride = std::min(draft_stride,
            draft_shareds[1]->executor.sequence_pool->device_view().block_table_stride);
    }
    for (uint32_t s = 0u; s < active_slots; ++s) {
        const auto& sl = slots[s];
        const auto& dr = *sl.drafter;
        const uint32_t pos = sl.sequence->position;
        slot_start_pos[s] = pos;
        slot_prefix_rows[s] = pos - dr.last_position;

        uint64_t lim = std::min({static_cast<uint64_t>(dr.max_seq_len),
                                 static_cast<uint64_t>(sl.sequence->max_seq_len),
                                 static_cast<uint64_t>(dr.sequence->max_seq_len),
                                 static_cast<uint64_t>(draft_stride) * draft_page_tokens});
        if (tp_size == 2u) {
            lim = std::min({lim,
                            static_cast<uint64_t>(target_seqs[1][s]->max_seq_len),
                            static_cast<uint64_t>(draft_seqs[1][s]->max_seq_len)});
        }
        if (dr.ring_pages != 0u) {
            const uint64_t logical_pages =
                (static_cast<uint64_t>(dr.max_seq_len) + draft_page_tokens - 1u) / draft_page_tokens;
            if (dr.ring_pages < logical_pages) {
                const uint64_t sink_rows = ((static_cast<uint64_t>(dr.sink_tokens) + 3u) / 4u) * 4u;
                const uint32_t pinned_pages = static_cast<uint32_t>(std::min<uint64_t>(
                    dr.ring_pages, (sink_rows + draft_page_tokens - 1u) / draft_page_tokens));
                const uint32_t rolling_pages =
                    dr.ring_pages > pinned_pages ? (dr.ring_pages - pinned_pages) : 0u;
                const uint32_t max_offset = (draft_page_tokens % 4u == 0u)
                    ? (draft_page_tokens - 4u)
                    : (draft_page_tokens - 1u);
                const uint32_t lookahead = std::max(slot_prefix_rows[s], verify_stride);
                const uint64_t need_rolling =
                    (static_cast<uint64_t>(max_offset) + dr.window_tokens + lookahead + 3u) /
                        draft_page_tokens + 1u;
                if (dr.window_tokens == 0u || rolling_pages < need_rolling) {
                    lim = std::min(lim, static_cast<uint64_t>(dr.ring_pages) * draft_page_tokens);
                }
            }
        }
        uint64_t t_blocks = sl.sequence->block_table.size();
        uint64_t d_blocks = dr.sequence->block_table.size();
        if (tp_size == 2u) {
            t_blocks = std::min<uint64_t>(t_blocks, target_seqs[1][s]->block_table.size());
            d_blocks = std::min<uint64_t>(d_blocks, draft_seqs[1][s]->block_table.size());
        }
        const uint64_t t_avail = (t_blocks + free_target_pages_per_slot) * target_page_tokens;
        const uint64_t d_avail = (d_blocks + free_draft_pages_per_slot) * draft_page_tokens;
        lim = std::min({lim, t_avail, d_avail});
        if (sl.capture_page_tokens != 0u) {
            const uint64_t next_b =
                (static_cast<uint64_t>(pos / sl.capture_page_tokens) + uint64_t{1u}) *
                static_cast<uint64_t>(sl.capture_page_tokens);
            if (static_cast<uint64_t>(pos) + verify_stride > next_b) {
                return res;
            }
            slot_next_boundary[s] = static_cast<uint32_t>(next_b);
            lim = std::min<uint64_t>(lim, next_b);
        }
        if (pos > lim || lim - pos < verify_stride) return res;

        const uint32_t want_tokens = max_rounds * verify_stride;
        const uint32_t avail_tokens = static_cast<uint32_t>(
            std::min<uint64_t>(lim - pos, want_tokens));
        slot_reserve_tokens[s] = avail_tokens;
        slot_max_target_pos[s] = pos + avail_tokens;
        slot_max_draft_pos[s] = pos + avail_tokens;
    }

    const bool has_ple = static_cast<bool>(targets[0]->external_input_preparer);
    std::array<std::array<::shelf::execution::McuPleGatherDesc, mcu::kBatchMtpMaxSlots>, 2u> ple_descs{};
    if (has_ple) {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (!targets[r]->external_input_mcu_ple_provider ||
                !targets[r]->external_input_mcu_ple_advance) {
                return res;
            }
            for (uint32_t s = 0u; s < active_slots; ++s) {
                if (!targets[r]->external_input_mcu_ple_provider(
                        target_seqs[r][s]->slot, slot_start_pos[s], ple_descs[r][s])) {
                    return res;
                }
                const auto& pd = ple_descs[r][s];
                if (pd.ngram_heads == nullptr || pd.head_count == 0u ||
                    pd.prefix_tail_len > 8u || pd.heads_per_ngram == 0u ||
                    pd.ngram_size < 2u || pd.ngram_size > 8u ||
                    (pd.head_count - 1u) / pd.heads_per_ngram + 2u > pd.ngram_size ||
                    pd.row_width % 32u != 0u ||
                    pd.head_count > mcu::kBatchMtpMaxPleHeads ||
                    pd.head_count * pd.row_width != krn::kQwen4_35bHidden) {
                    return res;
                }
            }
        }
    }

    std::array<uint8_t*, 2u> verify_scratches{};
    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
        if (!scope.ok()) return scope.status();
        if (const Status st = targets[r]->release_resident_decode(); !st.ok()) return st;
        verify_scratches[r] = target_verify_scratch(*targets[r]);
        if (verify_scratches[r] == nullptr) return res;
    }

    auto* team = static_cast<McuBatchMtpTeam*>(context.mcu_batch_runtime.get());
    auto handle_failure = [&](const Status& error) -> Result<mtp_ns::MtpBatchStepResult> {
        const Status cleanup = shutdown_qwen4_35b_mcu_batch_mtp(context);
        if (!cleanup.ok()) return cleanup;
        if (error.code() != Status::Code::insufficient_memory) return error;
        hipError_t pending = hipPeekAtLastError();
        if (pending == hipErrorOutOfMemory) pending = hipGetLastError();
        if (pending != hipSuccess && pending != hipErrorOutOfMemory) {
            return Status::hip_error("MCU batch MTP fallback", hipGetErrorString(pending),
                                     __FILE__, __LINE__);
        }
        return res;
    };

    bool need_reinit = (team == nullptr || team->tp_size != tp_size);
    if (!need_reinit) {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (team->ranks[r] == nullptr || !team->ranks[r]->initialized ||
                team->ranks[r]->device != context.ranks[r].device ||
                team->ranks[r]->tp_size != tp_size) {
                need_reinit = true;
                break;
            }
        }
    }
    bool need_parse_upload = need_reinit;
    if (!need_parse_upload) {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            auto* rt = team->ranks[r].get();
            const bool cache_miss = target_direct_states[r] != nullptr
                ? (rt->cached_direct_state != target_direct_states[r])
                : (rt->cached_program != target_progs[r] ||
                   rt->cached_dispatch_count != target_progs[r]->dispatches.size());
            if (cache_miss || !rt->parsed_target.valid) {
                need_parse_upload = true;
                break;
            }
        }
    }
    if (need_parse_upload) {
        std::array<ParsedQwen4Target, 2u> parsed{};
        for (uint32_t r = 0u; r < tp_size; ++r) {
            const bool parsed_ok = target_direct_states[r] != nullptr
                ? parse_qwen4_35b_target_direct(*targets[r], tp_size, parsed[r])
                : parse_qwen4_35b_target_program(*target_progs[r], *targets[r], tp_size, parsed[r]);
            if (!parsed_ok) {
                return res;
            }
        }
        if (need_reinit && team != nullptr) {
            if (const Status st = shutdown_qwen4_35b_mcu_batch_mtp(context); !st.ok()) return st;
            team = nullptr;
        }
        if (team == nullptr) {
            auto new_team = std::make_unique<McuBatchMtpTeam>();
            new_team->tp_size = tp_size;
            context.mcu_batch_runtime = {new_team.release(),
                mtp_ns::MtpBatchRuntimeDeleter{destroy_batch_runtime}};
            team = static_cast<McuBatchMtpTeam*>(context.mcu_batch_runtime.get());
            for (uint32_t r = 0u; r < tp_size; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
                if (!scope.ok()) return handle_failure(scope.status());
                team->ranks[r] = std::make_unique<McuBatchMtpRuntime>();
                if (const Status st = team->ranks[r]->init(context.ranks[r].device, tp_size); !st.ok()) {
                    return handle_failure(st);
                }
            }
        }
        if (tp_size == 2u &&
            team->ranks[0]->session.active_grid() != team->ranks[1]->session.active_grid()) {
            return handle_failure(Status::invalid_state("MCU batch MTP TP=2 active_grid mismatch",
                                                        __FILE__, __LINE__));
        }
        for (uint32_t r = 0u; r < tp_size; ++r) {
            auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
            if (!scope.ok()) return scope.status();
            auto* rt = team->ranks[r].get();
            rt->parsed_target = parsed[r];
            if (hipMemcpyAsync(rt->dev_layers, rt->parsed_target.layers.data(),
                               krn::kQwen4_35bLayers * sizeof(krn::Qwen4_35bLayerDesc),
                               hipMemcpyHostToDevice, context.ranks[r].stream) != hipSuccess) {
                return Status::hip_error("hipMemcpyAsync(mcu batch mtp layers)", "upload failed",
                                         __FILE__, __LINE__);
            }
            if (const Status wait_st = rt->session.wait_stream(context.ranks[r].stream, 10000u); !wait_st.ok()) {
                rt->initialized = false;
                return wait_st;
            }
            rt->cached_program = target_progs[r];
            rt->cached_dispatch_count = target_progs[r] != nullptr ? target_progs[r]->dispatches.size() : 0u;
            rt->cached_direct_state = target_direct_states[r];
        }
    }

    const ParsedQwen4Target& pt0 = team->ranks[0]->parsed_target;
    const WeightSlot& lm_w0 = targets[0]->host_weight_slots[pt0.w_lm_head];
    const uint32_t local_vocab = lm_w0.rows;
    const uint32_t global_vocab = (tp_size == 2u)
        ? (lm_w0.output_col_total != 0u ? lm_w0.output_col_total
                                        : targets[0]->host_weight_slots[pt0.w_embed].rows)
        : local_vocab;
    const uint32_t hidden = lm_w0.cols;
    const uint32_t nb = local_vocab >> 7u;
    const uint32_t hot = std::min(targets[0]->head_screen_hot, nb);
    if (hot == 0u || hot > krn::kHeadScreenMaxHot || local_vocab > 262144u ||
        (local_vocab & 127u) != 0u || nb > kMaxHsBlocks || global_vocab == 0u ||
        pt0.has_ple != has_ple) {
        return res;
    }
    for (uint32_t r = 0u; r < tp_size; ++r) {
        const auto& ptr = team->ranks[r]->parsed_target;
        const auto& lmw = targets[r]->host_weight_slots[ptr.w_lm_head];
        if (lmw.rows != local_vocab || lmw.cols != hidden ||
            draft_shareds[r]->executor.host_weight_slots[0].rows < global_vocab ||
            targets[r]->host_weight_slots[ptr.w_embed].rows < global_vocab ||
            ptr.has_ple != has_ple ||
            ptr.num_gdn_states != pt0.num_gdn_states ||
            ptr.num_qsa_states != pt0.num_qsa_states ||
            ptr.num_ple_states != pt0.num_ple_states) {
            return res;
        }
        if (tp_size == 2u) {
            if (lmw.output_col_total != global_vocab ||
                !rt_ns::mcu_tp2_vocab_partition(r, local_vocab, lmw.output_col_offset, global_vocab)) return res;
        }
    }
    for (const auto& sl : slots) {
        if (sl.drafter->sequence->slot >= draft_shareds[0]->executor.sequence_pool->max_sequences() ||
            static_cast<uint32_t>(sl.pending_token) >= global_vocab) return res;
        for (const int32_t token : sl.drafter->last_tokens) {
            if (static_cast<uint32_t>(token) >= global_vocab) return res;
        }
    }

    const uint32_t draft_hot = (tp_size == 1u && draft_shareds[0]->executor.head_screen_hot > 0u)
        ? std::min(draft_shareds[0]->executor.head_screen_hot, nb) : hot;
    const uint32_t draft_max_unique = std::min(active_slots * draft_hot, nb);
    const uint32_t verify_max_unique = std::min(verify_rows * hot, nb);
    if (draft_hot > krn::kHeadScreenMaxHot || draft_max_unique == 0u || verify_max_unique == 0u ||
        draft_max_unique > kMaxHsBlocks || verify_max_unique > kMaxHsBlocks) {
        return res;
    }
    const std::size_t need_hs_scratch = std::max(
        krn::head_screen_scratch_bytes(active_slots, local_vocab, hidden, draft_hot),
        krn::head_screen_scratch_bytes(verify_rows, local_vocab, hidden, hot));
    for (uint32_t r = 0u; r < tp_size; ++r) {
        if (need_hs_scratch == 0u || need_hs_scratch > team->ranks[r]->hs_scratch_bytes) {
            return res;
        }
    }

    const uint32_t expected_gdn_vh = 32u / tp_size;
    const uint32_t expected_gdn_conv_dim = krn::kQwen4_35bGdnConvDim / tp_size;
    const uint32_t expected_kv_heads = (tp_size == 1u) ? 2u : 1u;
    const bool has_gdn = (targets[0]->gdn_state_pool != nullptr && pt0.num_gdn_states > 0u);
    std::array<::shelf::execution::GdnSpecHistoryDeviceView, 2u> gdn_hist_views{};
    for (uint32_t r = 0u; r < tp_size; ++r) {
        const auto& rank_r = context.ranks[r];
        const auto& ptr = team->ranks[r]->parsed_target;
        const bool has_gdn_r = (targets[r]->gdn_state_pool != nullptr && ptr.num_gdn_states > 0u);
        if (has_gdn_r != has_gdn || (ptr.num_gdn_states > 0u && !has_gdn_r)) return res;
        if (has_gdn) {
            gdn_hist_views[r] = rt_ns::gdn_spec_history_view(rank_r.history, verify_rows);
            if (ptr.num_gdn_states > kMaxGdnStates ||
                !rank_r.history.initialized || rank_r.history.rows < verify_rows ||
                gdn_hist_views[r].conv_history == nullptr) {
                return res;
            }
            const auto gdn_view = targets[r]->host_model_state.gdn;
            if (!gdn_view.conv_base || gdn_view.conv_history < 3u ||
                gdn_view.conv_dim != expected_gdn_conv_dim || gdn_view.head_k != 128u ||
                gdn_hist_views[r].conv_row_stride < gdn_view.conv_slot_stride ||
                gdn_view.recurrent_base == nullptr || gdn_view.num_v_heads != expected_gdn_vh ||
                gdn_view.head_v != 128u || gdn_view.num_gdn_states != ptr.num_gdn_states) {
                return res;
            }
        }
        if (ptr.num_qsa_states > 0u) {
            const auto& qsa = targets[r]->host_model_state.qsa;
            if (!qsa.pooled_base || !qsa.partial_base || !qsa.pool_count_base || !qsa.partial_count_base ||
                qsa.num_qsa_states != ptr.num_qsa_states || qsa.head_dim != krn::kQwen4_35bIdxHeadDim ||
                qsa.compress_ratio != ptr.qsa_compress_ratio || qsa.max_blocks != ptr.qsa_max_blocks ||
                rank_r.spec_state.qsa.partial == nullptr ||
                rank_r.spec_state.qsa.counts == nullptr ||
                rank_r.spec_state.qsa.rows < verify_rows) {
                return res;
            }
        }
        if (ptr.num_ple_states > 0u) {
            const auto& ple = targets[r]->host_model_state.ple_conv;
            if (!ple.base || ple.channels != krn::kQwen4_35bWidth ||
                ple.layer_stride < ple.history_stride * krn::kQwen4_35bPleConvHist ||
                ple.slot_stride < ple.layer_stride * ptr.num_ple_states ||
                rank_r.spec_state.ple.store == nullptr ||
                rank_r.spec_state.ple.rows < verify_rows) {
                return res;
            }
        }
    }

    const bool shadow_ngram_active =
        !is_stochastic_batch &&
        any_matcher && (ngram_override == 1 || (ngram_override < 0 && active_slots <= 4u));
    const std::size_t bm_bytes = static_cast<std::size_t>(verify_rows) * pt0.mask_bytes;
    const std::size_t qsa_score_bytes =
        static_cast<std::size_t>(verify_rows) * pt0.qsa_max_blocks * sizeof(float);
    const std::size_t need_logits_bytes = is_stochastic_batch
        ? (static_cast<std::size_t>(verify_rows) * local_vocab * sizeof(float))
        : 0u;
    const std::size_t need_pres_words = any_presence_penalty
        ? ((static_cast<std::size_t>(local_vocab) + 31u) >> 5u)
        : 0u;

    uint32_t want_gdn_rows = 0u;
    bool any_grow = false;
    bool any_launched = false;
    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto* rt = team->ranks[r].get();
        if (rt->session.fsm().launched()) any_launched = true;
        if (has_gdn) {
            const uint32_t w = mcu::batch_mtp_gdn_bank_rows(verify_rows, rt->gdn_bank_rows);
            if (w > want_gdn_rows) want_gdn_rows = w;
            if (w > rt->gdn_bank_rows) any_grow = true;
        }
        if (bm_bytes > rt->dev_block_mask_bytes || qsa_score_bytes > rt->dev_qsa_scores_bytes) {
            any_grow = true;
        }
        if (shadow_ngram_active && active_slots > rt->allocated_ngram_banks) {
            any_grow = true;
        }
        if (is_stochastic_batch &&
            (need_logits_bytes > rt->dev_sampling_logits_bytes ||
             rt->dev_sampled_tokens == nullptr ||
             (any_presence_penalty && (rt->dev_sample_parts == nullptr ||
                                       need_pres_words > rt->dev_presence_bitset_words)))) {
            any_grow = true;
        }
    }
    if (any_launched && any_grow) {
        if (const Status st = pause_qwen4_35b_mcu_batch_mtp(context); !st.ok()) return st;
    }
    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
        if (!scope.ok()) return scope.status();
        auto* rt = team->ranks[r].get();
        if (has_gdn && want_gdn_rows > rt->gdn_bank_rows) {
            if (Status st = rt->ensure_gdn_buffers(want_gdn_rows); !st.ok()) return handle_failure(st);
        }
        if (has_gdn && (verify_rows > rt->gdn_bank_rows || !rt->gdn_pp_delta ||
                        !rt->gdn_pp_k || !rt->gdn_pp_a)) {
            return Status::invalid_state("insufficient MCU batch MTP GDN storage", __FILE__, __LINE__);
        }
        if (Status st = rt->ensure_qsa_buffers(bm_bytes, qsa_score_bytes); !st.ok()) return st;
        if (shadow_ngram_active) {
            if (Status st = rt->ensure_ngram_banks(active_slots); !st.ok()) return st;
        }
        if (is_stochastic_batch &&
            (need_logits_bytes > rt->dev_sampling_logits_bytes ||
             rt->dev_sampled_tokens == nullptr ||
             (any_presence_penalty && (rt->dev_sample_parts == nullptr ||
                                       need_pres_words > rt->dev_presence_bitset_words)))) {
            if (Status st = rt->ensure_stochastic_buffers(need_logits_bytes, need_pres_words); !st.ok()) {
                return handle_failure(st);
            }
        }
    }

    const auto started = std::chrono::steady_clock::now();

    std::array<std::unique_ptr<McuBatchMtpPayload>, 2u> payloads{};
    std::array<std::array<mcu::McuRuntimeNodeBinding, kPlanNodes>, 2u> h_binds{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> slot_bank_idx{};
    std::array<uint64_t, mcu::kBatchMtpMaxSlots> slot_hist_end{};
    slot_bank_idx.fill(mcu::kBatchMtpMaxSlots);

    const uint32_t active_grid = team->ranks[0]->session.active_grid();
    const uint16_t draft_fwd_var = active_slots <= 4u ? 5u : 6u;
    const uint16_t verify_fwd_var = verify_rows <= 4u ? 5u : (verify_rows <= 16u ? 6u : 7u);
    const uint16_t verify_var =
        kv_dtype == krn::KVCacheDType::ROTG4 ? 1u
        : (kv_dtype == krn::KVCacheDType::BF16 ? 2u : 3u);
    const uint32_t groups = hidden >> 7u;

    for (uint32_t r = 0u; r < tp_size; ++r) {
        payloads[r] = std::make_unique<McuBatchMtpPayload>();
        auto& p = *payloads[r];
        auto& h_bind = h_binds[r];
        auto* const rt = team->ranks[r].get();
        auto* const target = targets[r];
        auto& draft_exec = draft_shareds[r]->executor;
        auto& draft_kv = *draft_shareds[r]->kv_pool;
        const auto& rank_r = context.ranks[r];
        const auto& pt = rt->parsed_target;
        const WeightSlot& lm_w = target->host_weight_slots[pt.w_lm_head];
        const uint32_t vocab_col_offset = (tp_size == 2u) ? lm_w.output_col_offset : 0u;

        for (size_t i = 0u; i < draft_exec.host_weight_slots.size() && i < 32u; ++i) {
            p.draft_weights[i] = draft_exec.host_weight_slots[i];
        }
        for (size_t i = 0u; i < draft_exec.host_parameter_slots.size() && i < 16u; ++i) {
            p.draft_params[i] = draft_exec.host_parameter_slots[i];
        }

        const auto fp8 = state::make_paged_kv_fp8_view(draft_kv);
        const auto dtab = draft_exec.sequence_pool->device_view();
        if (!dtab.block_tables || !dtab.block_table_stride || !fp8.k_pool || !fp8.v_pool ||
            !fp8.k_scale_pool || !fp8.v_scale_pool || fp8.kv_heads != expected_kv_heads ||
            fp8.head_dim != 256u || fp8.page_tokens != draft_page_tokens || !fp8.num_pages) {
            return res;
        }
        const double* rope_inv_freq =
            (target->rope_inv_freq.data() != nullptr && pt.rope_table_index < target->rope_table_count)
                ? (target->rope_inv_freq.data<double>() +
                   static_cast<size_t>(pt.rope_table_index) * target->rope_table_stride)
                : nullptr;
        const uint32_t rope_has_inv_freq = rope_inv_freq != nullptr ? 1u : 0u;

        auto fill_draft_base = [&](mcu::McuBatchMtpDraftArgs& da) -> bool {
            if (!populate_draft_weights_and_params(
                    draft_exec.host_weight_slots, draft_exec.host_parameter_slots,
                    rt->dev_payload->draft_weights, rt->dev_payload->draft_params, tp_size, da)) {
                return false;
            }
            da.error_word = &rt->dev_payload->error_word;
            da.scratch = rt->dev_draft_scratch;
            da.ctrl = rt->dev_draft_ctrl;
            da.verify_ctrl = rt->dev_draft_verify_ctrl;
            da.fp8_k_pool = reinterpret_cast<uint8_t*>(fp8.k_pool);
            da.fp8_v_pool = reinterpret_cast<uint8_t*>(fp8.v_pool);
            da.fp8_k_scale_pool = fp8.k_scale_pool;
            da.fp8_v_scale_pool = fp8.v_scale_pool;
            da.block_table_stride = dtab.block_table_stride;
            da.num_pages = fp8.num_pages;
            da.page_tokens = fp8.page_tokens;
            da.sink_tokens = slots[0].drafter->sink_tokens;
            da.window_tokens = slots[0].drafter->window_tokens;
            da.rope_inv_freq = rope_inv_freq;
            da.rope_has_inv_freq = rope_has_inv_freq;
            da.rope_theta = pt.rope_theta;
            da.rope_attention_factor = pt.rope_attention_factor;
            da.eps = pt.eps;
            da.active_slots = active_slots;
            da.tp_size = tp_size;
            da.tp_rank = r;
            if (tp_size == 2u) {
                da.fg_my_inbox = fg_views[r].my_inbox;
                da.fg_peer_inbox = fg_views[r].peer_inbox;
                da.fg_my_flags = fg_views[r].my_flags;
                da.fg_peer_flags = fg_views[r].peer_flags;
                da.fg_aborted = fg_views[r].fg4_aborted;
            }
            for (uint32_t s = 0u; s < active_slots; ++s) {
                const auto& dr = *slots[s].drafter;
                da.slot_block_tables[s] =
                    dtab.block_tables + static_cast<size_t>(draft_seqs[r][s]->slot) * dtab.block_table_stride;
                da.slot_kv_valid_from[s] = dr.kv_valid_from;
                da.slot_sink_valid[s] = dr.sink_valid ? 1u : 0u;
            }
            return true;
        };

        if (!fill_draft_base(p.draft0_args) || !fill_draft_base(p.draft1_args) ||
            !fill_draft_base(p.draft2_args)) {
            return res;
        }

        uint32_t d0_row = 0u;
        for (uint32_t s = 0u; s < active_slots; ++s) {
            const auto& sl = slots[s];
            const auto& dr = *sl.drafter;
            const uint32_t pref = slot_prefix_rows[s];
            p.draft0_args.slot_hidden_in_ptrs[s] = hidden_in_ptrs[r][s];
            for (uint32_t k = 0u; k < pref; ++k) {
                p.draft0_tokens[d0_row] =
                    (k + 1u < pref) ? dr.last_tokens[k + 1u] : sl.pending_token;
                p.draft0_positions[d0_row] = dr.last_position + k;
                p.draft0_row_slot[d0_row] = static_cast<uint8_t>(s);
                p.draft0_row_hidden_off[d0_row] = static_cast<uint8_t>(k);
                ++d0_row;
            }
            p.draft0_args.slot_last_row[s] = d0_row - 1u;

            p.draft1_row_slot[s] = static_cast<uint8_t>(s);
            p.draft1_row_hidden_off[s] = 0u;
            p.draft1_args.slot_last_row[s] = s;
            p.draft1_args.slot_hidden_in_ptrs[s] =
                rt->dev_draft0_wide_out + static_cast<size_t>(s) * krn::kQwen4_35bWidth;

            p.draft2_row_slot[s] = static_cast<uint8_t>(s);
            p.draft2_row_hidden_off[s] = 0u;
            p.draft2_args.slot_last_row[s] = s;
            p.draft2_args.slot_hidden_in_ptrs[s] =
                rt->dev_draft1_wide_out + static_cast<size_t>(s) * krn::kQwen4_35bWidth;

            p.cur_target_pos[s] = slot_start_pos[s];
            const uint32_t rb = s * verify_stride;
            p.verify_tokens[rb] = sl.pending_token;
            for (uint32_t k = 0u; k < verify_stride; ++k) {
                p.verify_positions[rb + k] = slot_start_pos[s] + k;
                p.verify_slots[rb + k] = target_seqs[r][s]->slot;
            }
        }

        p.draft0_args.token_ids = rt->dev_payload->draft0_tokens;
        p.draft0_args.positions = rt->dev_payload->draft0_positions;
        p.draft0_args.row_slot = rt->dev_payload->draft0_row_slot;
        p.draft0_args.row_hidden_off = rt->dev_payload->draft0_row_hidden_off;
        p.draft0_args.wide_hidden_out = rt->dev_draft0_wide_out;
        p.draft0_args.final_hidden_out = rt->dev_draft0_final_out;
        p.draft0_args.total_rows = d0_row;

        p.draft1_args.token_ids = rt->dev_payload->draft1_tokens;
        p.draft1_args.positions = rt->dev_payload->draft1_positions;
        p.draft1_args.row_slot = rt->dev_payload->draft1_row_slot;
        p.draft1_args.row_hidden_off = rt->dev_payload->draft1_row_hidden_off;
        p.draft1_args.wide_hidden_out = rt->dev_draft1_wide_out;
        p.draft1_args.final_hidden_out = rt->dev_draft1_final_out;
        p.draft1_args.total_rows = active_slots;

        p.draft2_args.token_ids = rt->dev_payload->draft2_tokens;
        p.draft2_args.positions = rt->dev_payload->draft2_positions;
        p.draft2_args.row_slot = rt->dev_payload->draft2_row_slot;
        p.draft2_args.row_hidden_off = rt->dev_payload->draft2_row_hidden_off;
        p.draft2_args.wide_hidden_out = rt->dev_draft0_wide_out;
        p.draft2_args.final_hidden_out = rt->dev_draft0_final_out;
        p.draft2_args.total_rows = active_slots;

        auto fill_head = [&](mcu::McuBatchMtpHeadArgs& ha, const ::shelf::bf16_t* hptr,
                             uint32_t rows, uint32_t h_hot, uint32_t max_u,
                             float* full_logits_ptr, bool full_vocab_mode) {
            ha.hidden = hptr;
            ha.suh = static_cast<const uint16_t*>(lm_w.payload.exl3.suh);
            ha.screen_codes = target->head_screen_codes.data<void>();
            ha.screen_scales = target->head_screen_scales.data<uint16_t>();
            ha.trellis = static_cast<const uint16_t*>(lm_w.payload.exl3.codes);
            ha.svh = static_cast<const uint16_t*>(lm_w.payload.exl3.svh);
            ha.x_codes = rt->hs_x_codes;
            ha.x_scales = rt->hs_x_scales;
            ha.scratch = rt->hs_scratch;
            ha.refine_max_val = rt->refine_max_val;
            ha.refine_max_id = rt->refine_max_id;
            ha.rows = rows;
            ha.vocab = local_vocab;
            ha.hidden_size = hidden;
            ha.input_stride = hidden;
            ha.code_stride = hidden;
            ha.scale_stride = hidden >> 7u;
            ha.hot = h_hot;
            ha.max_unique = max_u;
            ha.full_logits = full_logits_ptr;
            ha.full_vocab = full_vocab_mode ? 1u : 0u;
        };
        float* draft_logits_ptr = batch_draft_gumbel_coupling ? rt->dev_sampling_logits : nullptr;
        float* verify_logits_ptr = is_stochastic_batch ? rt->dev_sampling_logits : nullptr;
        fill_head(p.draft0_head_args, rt->dev_draft0_final_out, active_slots, draft_hot,
                  draft_max_unique, draft_logits_ptr, false);
        fill_head(p.draft1_head_args, rt->dev_draft1_final_out, active_slots, draft_hot,
                  draft_max_unique, draft_logits_ptr, false);
        fill_head(p.draft2_head_args, rt->dev_draft0_final_out, active_slots, draft_hot,
                  draft_max_unique, draft_logits_ptr, false);
        fill_head(p.verify_head_args, rt->dev_verify_final_out, verify_rows, hot,
                  verify_max_unique, verify_logits_ptr, any_presence_penalty);

        if (is_stochastic_batch) {
            p.sampling_state.top_k = samp_decision.uniform_top_k;
            p.sampling_state.vocab_size = local_vocab;
            p.sampling_state.any_presence_penalty = any_presence_penalty ? 1u : 0u;
            p.sampling_state.presence_bitsets =
                any_presence_penalty ? rt->dev_presence_bitsets : nullptr;
            p.sampling_state.presence_bitset_words =
                any_presence_penalty ? static_cast<uint32_t>(need_pres_words) : 0u;
            for (uint32_t s = 0u; s < active_slots; ++s) {
                const auto& dr = *slots[s].drafter;
                p.sampling_state.temperature[s] = dr.sampling.temperature;
                p.sampling_state.top_p[s] = dr.sampling.top_p;
                p.sampling_state.min_p[s] = dr.sampling.min_p;
                p.sampling_state.presence_penalty[s] = dr.sampling.presence_penalty;
                p.sampling_state.seed[s] = dr.sampling.seed;
                p.sampling_state.sample_index[s] = dr.sample_index;
            }
            auto fill_sample = [&](mcu::McuBatchMtpSampleArgs& sa, uint32_t rows, uint32_t s_hot,
                                   uint32_t is_dr, uint32_t dr_idx) {
                sa.logits = rt->dev_sampling_logits;
                sa.hs_scratch = rt->hs_scratch;
                sa.verify_tokens = rt->dev_payload->verify_tokens;
                sa.sampling = &rt->dev_payload->sampling_state;
                sa.part_topk_val = any_presence_penalty ? rt->dev_sample_parts->values : nullptr;
                sa.part_topk_id = any_presence_penalty ? rt->dev_sample_parts->ids : nullptr;
                sa.part_invalid = any_presence_penalty ? rt->dev_sample_parts->invalid : nullptr;
                sa.out_tokens = rt->dev_sampled_tokens;
                sa.error_word = &rt->dev_payload->error_word;
                sa.rows = rows;
                sa.vocab = local_vocab;
                sa.hidden_size = hidden;
                sa.hot = s_hot;
                sa.active_slots = active_slots;
                sa.verify_stride = verify_stride;
                sa.is_draft = is_dr;
                sa.draft_step_idx = dr_idx;
                sa.parts = mcu::kBatchMtpSampleParts;
            };
            fill_sample(p.draft0_sample_args, active_slots, draft_hot, 1u, 0u);
            fill_sample(p.draft1_sample_args, active_slots, draft_hot, 1u, 1u);
            fill_sample(p.draft2_sample_args, active_slots, draft_hot, 1u, 2u);
            fill_sample(p.verify_sample_args, verify_rows, hot, 0u, 0u);
        }

        const HsScratchOffsets draft_so = hs_scratch_offsets(active_slots, local_vocab, hidden, draft_hot);
        const HsScratchOffsets verify_so = hs_scratch_offsets(verify_rows, local_vocab, hidden, hot);
        const uint32_t* draft_uc_ptr =
            reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rt->hs_scratch) + draft_so.unique_count);
        const uint32_t* verify_uc_ptr =
            reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rt->hs_scratch) + verify_so.unique_count);

        auto fill_draft_step = [&](mcu::McuBatchMtpDraftStepArgs& sa, uint32_t step_idx,
                                   int32_t* nxt_tok, uint32_t* nxt_pos, uint32_t* skip_flag) {
            sa.refine_max_val = rt->refine_max_val;
            sa.refine_max_id = rt->refine_max_id;
            sa.unique_count = draft_uc_ptr;
            sa.verify_tokens = rt->dev_payload->verify_tokens;
            sa.error_word = &rt->dev_payload->error_word;
            sa.next_draft_tokens = nxt_tok;
            sa.next_draft_positions = nxt_pos;
            sa.cur_target_pos = rt->dev_payload->cur_target_pos;
            sa.shadow_ngram = shadow_ngram_active ? rt->dev_payload->shadow_ngram : nullptr;
            sa.branch_skip_flag = skip_flag;
            sa.sampled_tokens = batch_draft_gumbel_coupling ? rt->dev_sampled_tokens : nullptr;
            sa.active_slots = active_slots;
            sa.drafts = drafts;
            sa.step_idx = step_idx;
            sa.max_unique = draft_max_unique;
            sa.verify_stride = verify_stride;
            sa.tp_size = tp_size;
            sa.tp_rank = r;
            sa.vocab_col_offset = vocab_col_offset;
            if (tp_size == 2u) {
                sa.tp_my_aux = fg_views[r].mcu_my_aux;
                sa.tp_peer_aux = fg_views[r].mcu_peer_aux;
                sa.tp_my_flags = fg_views[r].my_flags;
                sa.tp_aborted = fg_views[r].fg4_aborted;
            }
        };
        fill_draft_step(p.ngram_prep_args, mcu::kBatchMtpDraftStepPrepIdx, nullptr, nullptr,
                        &rt->dev_payload->branch_skip_draft_flag);
        fill_draft_step(p.draft0_step_args, 0u, rt->dev_payload->draft1_tokens,
                        rt->dev_payload->draft1_positions, &rt->dev_payload->branch_d0_skip_flag);
        fill_draft_step(p.draft1_step_args, 1u, rt->dev_payload->draft2_tokens,
                        rt->dev_payload->draft2_positions, nullptr);
        fill_draft_step(p.draft2_step_args, 2u, nullptr, nullptr, nullptr);

        if (has_ple) {
            const auto& pd0 = ple_descs[r][0];
            p.ple_gather_args.ngram_heads = static_cast<const krn::PleGatherNgramHead*>(pd0.ngram_heads);
            p.ple_gather_args.verify_tokens = rt->dev_payload->verify_tokens;
            p.ple_gather_args.output = rt->dev_ple_external;
            p.ple_gather_args.active_slots = active_slots;
            p.ple_gather_args.verify_stride = verify_stride;
            p.ple_gather_args.head_count = pd0.head_count;
            p.ple_gather_args.row_width = pd0.row_width;
            p.ple_gather_args.output_row_stride = pd0.head_count * pd0.row_width;
            p.ple_gather_args.ngram_size = pd0.ngram_size;
            p.ple_gather_args.heads_per_ngram = pd0.heads_per_ngram;
            p.ple_gather_args.eos_token_id = pd0.eos_token_id;
            for (uint32_t s = 0u; s < active_slots; ++s) {
                p.ple_gather_args.slot_prefix_tail_len[s] = ple_descs[r][s].prefix_tail_len;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    p.ple_gather_args.slot_prefix_tail[s][i] = ple_descs[r][s].prefix_tail[i];
                }
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                p.ple_gather_args.layer_multipliers[i] = pd0.layer_multipliers[i];
            }
            for (uint32_t i = 0u; i < mcu::kBatchMtpMaxPleHeads; ++i) {
                p.ple_gather_args.head_vocab_sizes[i] = pd0.head_vocab_sizes[i];
            }
        }

        auto& va = p.verify_args.base;
        va.weights = target->host_weight_table;
        va.params = target->host_parameter_table;
        va.layers = rt->dev_layers;
        va.layer_count = krn::kQwen4_35bLayers;
        va.w_embed = pt.w_embed;
        va.w_mixer_down = pt.w_mixer_down;
        va.w_mixer_up = pt.w_mixer_up;
        va.p_mixer_norm = pt.p_mixer_norm;
        va.eps = pt.eps;
        va.rope_theta = pt.rope_theta;
        va.rope_attention_factor = pt.rope_attention_factor;
        va.rope_inv_freq = rope_inv_freq;
        va.rope_has_inv_freq = rope_has_inv_freq;
        va.qsa_compress_ratio = pt.qsa_compress_ratio;
        va.qsa_max_blocks = pt.qsa_max_blocks;
        va.qsa_top_k = pt.qsa_top_k;
        va.qsa_scale = pt.qsa_scale;
        {
            const auto ts = krn::qsa_two_stage_config();
            va.qsa_two_stage = ts.enabled ? 1u : 0u;
            va.qsa_coarse_top_m = ts.coarse_top_m;
            va.qsa_two_stage_min_blocks = ts.min_blocks;
            va.qsa_coarse_lambda_rope = ts.lambda_rope;
            va.qsa_coarse_lambda_nope = ts.lambda_nope;
        }
        va.mask_bytes = pt.mask_bytes;
        va.tp_size = tp_size;
        va.tp_rank = r;
        va.gdn_val_heads = expected_gdn_vh;
        va.gdn_key_heads = krn::kQwen4_35bGdnKeyHeads / tp_size;
        va.qsa_num_heads = krn::kQwen4_35bQHeads / tp_size;
        if (tp_size == 2u) {
            va.fg_my_inbox = fg_views[r].my_inbox;
            va.fg_peer_inbox = fg_views[r].peer_inbox;
            va.fg_my_flags = fg_views[r].my_flags;
            va.fg_peer_flags = fg_views[r].peer_flags;
            va.fg_aborted = fg_views[r].fg4_aborted;
        }

        va.token_ids = rt->dev_payload->verify_tokens;
        va.positions = rt->dev_payload->verify_positions;
        va.rope_positions = rt->dev_payload->verify_positions;
        va.slots = rt->dev_payload->verify_slots;
        va.rows = verify_rows;
        va.table = target->sequence_pool->device_view();
        if (!va.table.block_tables || !va.table.block_table_stride) return res;
        for (uint32_t s = 0u; s < active_slots; ++s) {
            const uint32_t slot = target_seqs[r][s]->slot;
            if ((has_gdn && slot >= target->host_model_state.gdn.max_sequences) ||
                (pt.num_ple_states && slot >= target->host_model_state.ple_conv.max_sequences) ||
                slot >= target->host_model_state.qsa.max_sequences ||
                slot_max_target_pos[s] > target->host_model_state.qsa.token_capacity() ||
                slot_max_draft_pos[s] > static_cast<uint64_t>(dtab.block_table_stride) * draft_page_tokens ||
                slot_max_target_pos[s] > static_cast<uint64_t>(va.table.block_table_stride) * target_page_tokens) {
                return res;
            }
        }
        va.gdn_state = target->host_model_state.gdn;
        va.qsa_state = target->host_model_state.qsa;
        va.kv_dtype = kv_dtype;
        va.kv_bf16 = target->host_model_state.kv_bf16;
        if (kv_dtype == krn::KVCacheDType::ROTG4) {
            const auto& rg = target->host_model_state.kv_rotg4;
            if (!rg.k_pool || !rg.v_pool || rg.kv_heads != expected_kv_heads || rg.head_dim != 256u ||
                rg.num_attention_layers < pt.num_qsa_states || rg.page_tokens != target_page_tokens ||
                rg.far_lru.num_sets != 0u || rg.host_num_pages != 0u) {
                return res;
            }
            va.k_rotg4_pool = rg.k_pool;
            va.v_rotg4_pool = rg.v_pool;
            va.k_rotg4_pool_mut = rg.k_pool;
            va.v_rotg4_pool_mut = rg.v_pool;
            va.k_rotg4_host_pool = rg.k_host_pool;
            va.v_rotg4_host_pool = rg.v_host_pool;
            va.k_rotg4_host_pool_mut = rg.k_host_pool;
            va.v_rotg4_host_pool_mut = rg.v_host_pool;
            va.rotg4_host_page_epoch = rg.host_page_epoch;
            va.k_rotg4_sink_pool = rg.k_sink_pool;
            va.v_rotg4_sink_pool = rg.v_sink_pool;
            va.k_rotg4_sink_pool_mut = rg.k_sink_pool;
            va.v_rotg4_sink_pool_mut = rg.v_sink_pool;
            va.rotg4_page_sink_ids = rg.page_sink_ids;
            va.rotg4_sink_slots = rg.sink_slots;
            va.rotg4_sink_slot_tokens = rg.sink_slot_tokens;
            va.rotg4_num_pages = rg.num_pages;
            va.rotg4_vram_num_pages = rg.vram_num_pages != 0u ? rg.vram_num_pages : rg.num_pages;
            va.rotg4_host_num_pages = rg.host_num_pages;
            va.rotg4_page_tokens = rg.page_tokens;
            va.rotg4_kv_heads = rg.kv_heads;
            va.rotg4_format = rg.format;
            va.far_lru = rg.far_lru;
        } else if (kv_dtype == krn::KVCacheDType::FP8_E4M3) {
            const auto& kvf = target->host_model_state.kv_fp8;
            if (!kvf.k_pool || !kvf.v_pool || !kvf.k_scale_pool || !kvf.v_scale_pool ||
                kvf.kv_heads != expected_kv_heads || kvf.head_dim != 256u ||
                kvf.num_attention_layers < pt.num_qsa_states || kvf.page_tokens != target_page_tokens) {
                return res;
            }
            va.k_rotg4_pool_mut = reinterpret_cast<uint8_t*>(kvf.k_pool);
            va.v_rotg4_pool_mut = reinterpret_cast<uint8_t*>(kvf.v_pool);
            va.k_rotg4_host_pool_mut = reinterpret_cast<uint8_t*>(kvf.k_scale_pool);
            va.v_rotg4_host_pool_mut = reinterpret_cast<uint8_t*>(kvf.v_scale_pool);
            va.rotg4_num_pages = kvf.num_pages;
            va.rotg4_page_tokens = kvf.page_tokens;
            va.rotg4_kv_heads = kvf.kv_heads;
        } else {
            if (!va.kv_bf16.k_pool || !va.kv_bf16.v_pool ||
                va.kv_bf16.kv_heads != expected_kv_heads || va.kv_bf16.head_dim != 256u ||
                va.kv_bf16.num_attention_layers < pt.num_qsa_states ||
                va.kv_bf16.page_tokens != target_page_tokens) {
                return res;
            }
        }
        va.qsa_scores = rt->dev_qsa_scores;
        va.ple_external = has_ple ? rt->dev_ple_external : nullptr;
        va.ple_conv_state_base = target->host_model_state.ple_conv.base;
        va.ple_conv_slot_stride = target->host_model_state.ple_conv.slot_stride;
        va.ple_conv_layer_stride = target->host_model_state.ple_conv.layer_stride;
        va.ple_conv_history_stride = target->host_model_state.ple_conv.history_stride;
        va.ple_conv_max_sequences = target->host_model_state.ple_conv.max_sequences;
        va.ple_conv_history_store = rank_r.spec_state.ple.store;
        va.ple_conv_history_state_stride = rank_r.spec_state.ple.state_stride;
        va.ple_conv_history_rows = rank_r.spec_state.ple.rows;

        va.gdn_conv_history_store = has_gdn ? gdn_hist_views[r].conv_history : nullptr;
        va.gdn_conv_history_row_stride = has_gdn ? gdn_hist_views[r].conv_row_stride : 0ull;
        va.gdn_conv_history_capture_rows = has_gdn ? verify_rows : 0u;
        va.qsa_partial_history = rank_r.spec_state.qsa.partial;
        va.qsa_count_history = rank_r.spec_state.qsa.counts;
        va.qsa_history_partial_state_stride = rank_r.spec_state.qsa.partial_state_stride;
        va.qsa_history_count_state_stride = rank_r.spec_state.qsa.count_state_stride;
        va.qsa_history_rows = rank_r.spec_state.qsa.rows;

        const uint32_t gdn_bank_rows = has_gdn ? rt->gdn_bank_rows : mcu::kBatchMtpGdnBankRows;
        const uint64_t bank_rows_total = 2ull * gdn_bank_rows;
        va.gdn_compact_delta = has_gdn ? rt->gdn_pp_delta : nullptr;
        va.gdn_compact_k = has_gdn ? rt->gdn_pp_k : nullptr;
        va.gdn_compact_a = has_gdn ? rt->gdn_pp_a : nullptr;
        va.gdn_compact_delta_layer_stride = bank_rows_total * (expected_gdn_vh * 128ull);
        va.gdn_compact_k_layer_stride = bank_rows_total * (expected_gdn_vh * 128ull);
        va.gdn_compact_a_layer_stride = bank_rows_total * expected_gdn_vh;
        va.gdn_defer_state_store = has_gdn ? 1u : 0u;

        va.scratch = verify_scratches[r];
        va.ctrl = rt->dev_verify_ctrl_sync;
        va.verify_ctrl = rt->dev_verify_ctrl;
        va.block_mask = rt->dev_block_mask;
        va.final_hidden_out = rt->dev_verify_final_out;
        va.wide_hidden_out = rt->dev_verify_wide_out;
        va.error_word = &rt->dev_payload->error_word;

        p.anchor.cur_bank = 0u;
        p.anchor.prev_slot_count = 0u;
        p.anchor.bank_row_stride = gdn_bank_rows;
        p.anchor.defer_store = has_gdn ? 1u : 0u;
        p.verify_args.anchor = &rt->dev_payload->anchor;

        p.rollback_args.gdn_conv_base = va.gdn_state.conv_base;
        p.rollback_args.gdn_hist_conv_base = va.gdn_conv_history_store;
        p.rollback_args.gdn_conv_slot_stride = va.gdn_state.conv_slot_stride;
        p.rollback_args.gdn_hist_row_stride = va.gdn_conv_history_row_stride;
        p.rollback_args.qsa_partial_base = reinterpret_cast<uint16_t*>(va.qsa_state.partial_base);
        p.rollback_args.qsa_hist_partial = reinterpret_cast<const uint16_t*>(va.qsa_partial_history);
        p.rollback_args.qsa_pool_count_base = va.qsa_state.pool_count_base;
        p.rollback_args.qsa_partial_count_base = va.qsa_state.partial_count_base;
        p.rollback_args.qsa_hist_counts = va.qsa_count_history;
        p.rollback_args.qsa_partial_slot_stride = va.qsa_state.partial_slot_stride;
        p.rollback_args.qsa_partial_layer_stride = va.qsa_state.partial_layer_stride;
        p.rollback_args.qsa_hist_partial_state_stride = va.qsa_history_partial_state_stride;
        p.rollback_args.qsa_count_slot_stride = va.qsa_state.count_slot_stride;
        p.rollback_args.qsa_count_layer_stride = va.qsa_state.count_layer_stride;
        p.rollback_args.qsa_hist_count_state_stride = va.qsa_history_count_state_stride;
        p.rollback_args.qsa_num_states = va.qsa_state.num_qsa_states;
        p.rollback_args.qsa_partial_elems = va.qsa_state.compress_ratio * va.qsa_state.head_dim;
        p.rollback_args.ple_base = reinterpret_cast<uint16_t*>(va.ple_conv_state_base);
        p.rollback_args.ple_hist_store = reinterpret_cast<const uint16_t*>(va.ple_conv_history_store);
        p.rollback_args.ple_slot_stride = va.ple_conv_slot_stride;
        p.rollback_args.ple_layer_stride = va.ple_conv_layer_stride;
        p.rollback_args.ple_hist_state_stride = va.ple_conv_history_state_stride;
        p.rollback_args.ple_num_states = pt.num_ple_states;
        p.rollback_args.ple_history_elems =
            static_cast<uint32_t>(va.ple_conv_history_stride * krn::kQwen4_35bPleConvHist);

        p.gdn_flush_args.recurrent_base = va.gdn_state.recurrent_base;
        p.gdn_flush_args.compact_delta = va.gdn_compact_delta;
        p.gdn_flush_args.compact_k = va.gdn_compact_k;
        p.gdn_flush_args.compact_a = va.gdn_compact_a;
        p.gdn_flush_args.anchor = &rt->dev_payload->anchor;
        p.gdn_flush_args.recurrent_slot_stride = va.gdn_state.recurrent_slot_stride;
        p.gdn_flush_args.recurrent_layer_stride = va.gdn_state.recurrent_layer_stride;
        p.gdn_flush_args.compact_delta_layer_stride = va.gdn_compact_delta_layer_stride;
        p.gdn_flush_args.compact_k_layer_stride = va.gdn_compact_k_layer_stride;
        p.gdn_flush_args.compact_a_layer_stride = va.gdn_compact_a_layer_stride;
        p.gdn_flush_args.max_sequences = va.gdn_state.max_sequences;
        p.gdn_flush_args.num_gdn_states = va.gdn_state.num_gdn_states;
        p.gdn_flush_args.num_v_heads = va.gdn_state.num_v_heads;
        p.gdn_flush_args.bank_row_stride = gdn_bank_rows;

        p.copy_hidden_args.src_base = reinterpret_cast<const uint8_t*>(rt->dev_verify_wide_out);
        p.copy_hidden_args.row_bytes = krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t);

        p.accept_args.refine_max_val = rt->refine_max_val;
        p.accept_args.refine_max_id = rt->refine_max_id;
        p.accept_args.unique_count = verify_uc_ptr;
        p.accept_args.error_word = &rt->dev_payload->error_word;
        p.accept_args.verify_tokens = rt->dev_payload->verify_tokens;
        p.accept_args.verify_positions = rt->dev_payload->verify_positions;
        p.accept_args.draft0_tokens = rt->dev_payload->draft0_tokens;
        p.accept_args.draft0_positions = rt->dev_payload->draft0_positions;
        p.accept_args.draft0_row_slot = rt->dev_payload->draft0_row_slot;
        p.accept_args.draft0_row_hidden_off = rt->dev_payload->draft0_row_hidden_off;
        p.accept_args.draft0_args = &rt->dev_payload->draft0_args;
        p.accept_args.ple_args = has_ple ? &rt->dev_payload->ple_gather_args : nullptr;
        p.accept_args.anchor = &rt->dev_payload->anchor;
        p.accept_args.rollback_args = &rt->dev_payload->rollback_args;
        p.accept_args.gdn_flush_args = &rt->dev_payload->gdn_flush_args;
        p.accept_args.copy_hidden_args = &rt->dev_payload->copy_hidden_args;
        p.accept_args.shadow_ngram = shadow_ngram_active ? rt->dev_payload->shadow_ngram : nullptr;
        p.accept_args.output = rt->dev_accept_out;
        p.accept_args.loop_continue_flag = &rt->dev_payload->loop_continue_flag;
        p.accept_args.verify_wide_hidden = rt->dev_verify_wide_out;
        p.accept_args.cur_target_pos = rt->dev_payload->cur_target_pos;
        p.accept_args.active_slots = active_slots;
        p.accept_args.drafts = drafts;
        p.accept_args.verify_stride = verify_stride;
        p.accept_args.max_unique = verify_max_unique;
        p.accept_args.max_rounds = max_rounds;
        p.accept_args.cur_round = 0u;
        p.accept_args.sampled_tokens = is_stochastic_batch ? rt->dev_sampled_tokens : nullptr;
        p.accept_args.sampling = is_stochastic_batch ? &rt->dev_payload->sampling_state : nullptr;
        p.accept_args.tp_size = tp_size;
        p.accept_args.tp_rank = r;
        p.accept_args.vocab_col_offset = vocab_col_offset;
        if (tp_size == 2u) {
            p.accept_args.tp_my_aux = fg_views[r].mcu_my_aux;
            p.accept_args.tp_peer_aux = fg_views[r].mcu_peer_aux;
            p.accept_args.tp_my_flags = fg_views[r].my_flags;
            p.accept_args.tp_aborted = fg_views[r].fg4_aborted;
        }
        p.accept_args.stop_token_count = 0u;
        for (const int32_t tok : target->config.stop_tokens) {
            if (tok >= 0 && p.accept_args.stop_token_count < mcu::kBatchMtpMaxStopTokens) {
                p.accept_args.stop_tokens[p.accept_args.stop_token_count++] = tok;
            }
        }
        for (uint32_t s = 0u; s < active_slots; ++s) {
            p.accept_args.slot_hidden_cache_dst[s] = hidden_out_ptrs[r][s];
            p.accept_args.slot_seq_id[s] = target_seqs[r][s]->slot;
            p.accept_args.slot_max_target_pos[s] = slot_max_target_pos[s];
            p.accept_args.slot_max_draft_pos[s] = slot_max_draft_pos[s];
            p.accept_args.slot_remaining_tokens[s] = slots[s].remaining_tokens;
            p.accept_args.slot_ignore_eos[s] = slots[s].ignore_eos ? 1u : 0u;
        }

        const uint32_t rollback_gx = 32u + p.rollback_args.qsa_num_states + p.rollback_args.ple_num_states;
        const uint32_t ple_gx = has_ple
            ? ((verify_rows * p.ple_gather_args.head_count + 63u) / 64u)
            : 1u;

        for (uint32_t i = 0u; i < kPlanNodes; ++i) {
            h_bind[i].enabled = 1u;
            h_bind[i].variant_override = 0xFFFFFFFFu;
            h_bind[i].workgroup_count_x = 1u;
            h_bind[i].workgroup_count_y = 1u;
            h_bind[i].workgroup_count_z = 1u;
        }

        auto set_draft_head_and_step = [&](uint32_t head_pc, bool en) {
            h_bind[head_pc + 0u].enabled = en ? 1u : 0u;
            h_bind[head_pc + 0u].variant_id = 4u;
            h_bind[head_pc + 0u].workgroup_count_x = active_slots;
            h_bind[head_pc + 0u].workgroup_count_y = groups;

            h_bind[head_pc + 1u].enabled = en ? 1u : 0u;
            h_bind[head_pc + 1u].variant_id = draft_fwd_var;
            h_bind[head_pc + 1u].workgroup_count_x = nb;

            h_bind[head_pc + 2u].enabled = en ? 1u : 0u;
            h_bind[head_pc + 2u].variant_id = 8u;
            h_bind[head_pc + 2u].workgroup_count_x = active_slots;

            h_bind[head_pc + 3u].enabled = (en && active_slots > 1u) ? 1u : 0u;
            h_bind[head_pc + 3u].variant_id = 9u;
            h_bind[head_pc + 3u].workgroup_count_x = 1u;

            h_bind[head_pc + 4u].enabled = en ? 1u : 0u;
            h_bind[head_pc + 4u].variant_id = 10u;
            h_bind[head_pc + 4u].workgroup_count_x = draft_max_unique;

            h_bind[head_pc + 5u].enabled = (en && batch_draft_gumbel_coupling) ? 1u : 0u;
            h_bind[head_pc + 5u].variant_id = 17u;
            h_bind[head_pc + 5u].workgroup_count_x = active_slots;

            h_bind[head_pc + 6u].enabled = en ? 1u : 0u;
            h_bind[head_pc + 6u].variant_id = 11u;
            h_bind[head_pc + 6u].workgroup_count_x = 1u;
        };

        h_bind[0u].enabled = 1u;
        h_bind[0u].variant_id = 0u;
        h_bind[0u].workgroup_count_x = active_grid;

        h_bind[1u].enabled = shadow_ngram_active ? 1u : 0u;
        h_bind[1u].variant_id = 11u;
        h_bind[1u].workgroup_count_x = 1u;
        h_bind[2u].enabled = shadow_ngram_active ? 1u : 0u;
        h_bind[3u].enabled = 1u;

        set_draft_head_and_step(4u, true);
        h_bind[10u].enabled = shadow_ngram_active ? 0u : 1u;
        h_bind[11u].enabled = shadow_ngram_active ? 1u : 0u;
        h_bind[11u].variant_id = 11u;
        h_bind[11u].workgroup_count_x = 1u;
        h_bind[12u].enabled = shadow_ngram_active ? 1u : 0u;
        h_bind[13u].enabled = 1u;

        h_bind[14u].enabled = (drafts >= 2u) ? 1u : 0u;
        h_bind[14u].variant_id = 0u;
        h_bind[14u].workgroup_count_x = active_grid;
        set_draft_head_and_step(15u, drafts >= 2u);

        h_bind[22u].enabled = (drafts >= 3u) ? 1u : 0u;
        h_bind[22u].variant_id = 0u;
        h_bind[22u].workgroup_count_x = active_grid;
        set_draft_head_and_step(23u, drafts >= 3u);

        h_bind[30u].enabled = has_ple ? 1u : 0u;
        h_bind[30u].variant_id = 12u;
        h_bind[30u].workgroup_count_x = ple_gx;

        h_bind[31u].variant_id = verify_var;
        h_bind[31u].workgroup_count_x = active_grid;

        h_bind[32u].variant_id = 4u;
        h_bind[32u].workgroup_count_x = verify_rows;
        h_bind[32u].workgroup_count_y = groups;

        const bool run_verify_screen = !any_presence_penalty;
        h_bind[33u].enabled = run_verify_screen ? 1u : 0u;
        h_bind[33u].variant_id = verify_fwd_var;
        h_bind[33u].workgroup_count_x = nb;

        h_bind[34u].enabled = run_verify_screen ? 1u : 0u;
        h_bind[34u].variant_id = 8u;
        h_bind[34u].workgroup_count_x = verify_rows;

        h_bind[35u].enabled = run_verify_screen ? 1u : 0u;
        h_bind[35u].variant_id = 9u;
        h_bind[35u].workgroup_count_x = 1u;

        h_bind[36u].variant_id = 10u;
        h_bind[36u].workgroup_count_x = run_verify_screen ? verify_max_unique : nb;

        h_bind[37u].enabled = is_stochastic_batch ? 1u : 0u;
        h_bind[37u].variant_id = any_presence_penalty ? 18u : 17u;
        h_bind[37u].workgroup_count_x = any_presence_penalty
            ? (verify_rows * mcu::kBatchMtpSampleParts)
            : verify_rows;

        h_bind[38u].enabled = any_presence_penalty ? 1u : 0u;
        h_bind[38u].variant_id = 19u;
        h_bind[38u].workgroup_count_x = verify_rows;

        h_bind[39u].variant_id = 13u;
        h_bind[39u].workgroup_count_x = 1u;

        h_bind[40u].variant_id = 14u;
        h_bind[40u].workgroup_count_x = rollback_gx;
        h_bind[40u].workgroup_count_y = active_slots;

        h_bind[43u].enabled = has_gdn ? 1u : 0u;
        h_bind[43u].variant_id = 15u;
        h_bind[43u].workgroup_count_x = expected_gdn_vh * 4u;
        h_bind[43u].workgroup_count_y = active_slots;
        h_bind[43u].workgroup_count_z = has_gdn ? va.gdn_state.num_gdn_states : 1u;

        h_bind[44u].variant_id = 16u;
        h_bind[44u].workgroup_count_x = active_slots;
    }

    std::array<uint32_t, 2u> reserved_per_rank{};
    auto trim_all = [&]() {
        Status first = Status::make_ok();
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (reserved_per_rank[r] == 0u) continue;
            auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
            if (!scope.ok()) {
                if (first.ok()) first = scope.status();
                continue;
            }
            const hipStream_t rstream = context.ranks[r].stream;
            for (uint32_t s = 0u; s < reserved_per_rank[r]; ++s) {
                const Status ds = trim_kv_to_position(*draft_seqs[r][s], draft_page_tokens, rstream);
                const Status ts = trim_kv_to_position(*target_seqs[r][s], target_page_tokens, rstream);
                if (first.ok() && !ds.ok()) first = ds;
                if (first.ok() && !ts.ok()) first = ts;
            }
        }
        return first;
    };
    auto fail = [&](Status error) -> Result<mtp_ns::MtpBatchStepResult> {
        const Status cleanup = trim_all();
        return cleanup.ok() ? error : cleanup;
    };
    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
        if (!scope.ok()) return fail(scope.status());
        const hipStream_t rstream = context.ranks[r].stream;
        for (uint32_t s = 0u; s < active_slots; ++s) {
            const auto& dr = *slots[s].drafter;
            draft_seqs[r][s]->position = dr.last_position;
            reserved_per_rank[r] = s + 1u;
            Status st = trim_kv_to_position(*draft_seqs[r][s], draft_page_tokens, rstream);
            if (!st.ok()) return fail(st);
            st = state::reserve_sequence_append(
                *draft_seqs[r][s], slot_prefix_rows[s] + slot_reserve_tokens[s], rstream);
            if (!st.ok()) return fail(st);
            st = state::reserve_sequence_append(
                *target_seqs[r][s], slot_reserve_tokens[s], rstream);
            if (!st.ok()) return fail(st);
        }
    }

    if (shadow_ngram_active) {
        constexpr uint32_t ngram_min_rep = 6u;
        constexpr uint32_t ngram_min_ext = 5u;
        constexpr uint32_t ngram_min_full = 8u;

        auto* const rt0 = team->ranks[0].get();
        const uint32_t bank_pool = rt0->allocated_ngram_banks;
        std::array<bool, mcu::kBatchMtpMaxSlots> bank_claimed{};
        for (uint32_t s = 0u; s < active_slots; ++s) {
            const auto& sl = slots[s];
            if (sl.matcher == nullptr) continue;
            for (uint32_t b = 0u; b < bank_pool; ++b) {
                const auto& bk = rt0->ngram_banks[b];
                if (!bank_claimed[b] && bk.resident && bk.matcher_ptr == sl.matcher &&
                    bk.seq_slot == sl.sequence->slot) {
                    slot_bank_idx[s] = b;
                    bank_claimed[b] = true;
                    break;
                }
            }
        }
        for (uint32_t s = 0u; s < active_slots; ++s) {
            if (slots[s].matcher == nullptr || slot_bank_idx[s] < mcu::kBatchMtpMaxSlots) continue;
            uint32_t chosen = mcu::kBatchMtpMaxSlots;
            for (uint32_t b = 0u; b < bank_pool; ++b) {
                if (!bank_claimed[b] && !rt0->ngram_banks[b].resident) {
                    chosen = b;
                    break;
                }
            }
            if (chosen == mcu::kBatchMtpMaxSlots) {
                for (uint32_t b = 0u; b < bank_pool; ++b) {
                    if (!bank_claimed[b]) {
                        chosen = b;
                        break;
                    }
                }
            }
            if (chosen < mcu::kBatchMtpMaxSlots) {
                slot_bank_idx[s] = chosen;
                bank_claimed[chosen] = true;
            }
        }

        constexpr uint32_t kCap = mcu::kMcuShadowNgramRingCap;
        for (uint32_t s = 0u; s < active_slots; ++s) {
            const auto& sl = slots[s];
            const uint32_t b = slot_bank_idx[s];
            if (sl.matcher == nullptr || b >= mcu::kBatchMtpMaxSlots) continue;
            const uint64_t m_tot = sl.matcher->total_tokens();
            const uint64_t hist_end =
                (m_tot == static_cast<uint64_t>(slot_start_pos[s]) + 1u) ? (m_tot - 1u) : m_tot;
            slot_hist_end[s] = hist_end;
            auto hist_at = [&](uint64_t idx) -> int32_t {
                return sl.matcher->token_at(idx);
            };
            bool can_reuse = true;
            for (uint32_t r = 0u; r < tp_size; ++r) {
                const auto& bk = team->ranks[r]->ngram_banks[b];
                if (!(bk.resident &&
                      bk.matcher_ptr == sl.matcher &&
                      bk.seq_slot == sl.sequence->slot &&
                      bk.history_generation == sl.matcher->history_generation() &&
                      hist_end >= bk.synced_len &&
                      (hist_end - bk.synced_len) <= 4u &&
                      mcu::shadow_ngram_fingerprint(bk.synced_len, hist_at) == bk.prefix_hash)) {
                    can_reuse = false;
                    break;
                }
            }
            for (uint32_t r = 0u; r < tp_size; ++r) {
                auto& bk = team->ranks[r]->ngram_banks[b];
                auto& ng = payloads[r]->shadow_ngram[s];
                ng.ring = bk.dev_data->ring;
                ng.buckets3 = bk.dev_data->buckets3;
                ng.buckets4 = bk.dev_data->buckets4;
                ng.enabled = 1u;
                ng.min_match_replace = std::max(ngram_min_rep, sl.matcher->config().min_match);
                ng.min_match_extend = std::max(ngram_min_ext, sl.matcher->config().min_match);
                ng.min_match_full_skip = std::max(ngram_min_full, sl.matcher->config().min_match);
                if (can_reuse) {
                    const uint32_t delta = static_cast<uint32_t>(hist_end - bk.synced_len);
                    ng.total_tokens = bk.total_tokens;
                    ng.pending_count = delta;
                    for (uint32_t i = 0u; i < delta; ++i) {
                        ng.pending_tokens[i] = hist_at(bk.synced_len + i);
                    }
                    ng.copy_mode = bk.copy_mode;
                    ng.copy_streak = bk.copy_streak;
                    ng.fail_streak = bk.fail_streak;
                } else {
                    auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
                    if (!scope.ok()) return fail(scope.status());
                    bk.resident = false;
                    auto* stg = bk.host_stage;
                    std::memset(stg, 0, sizeof(McuBatchMtpRuntime::ShadowNgramBankData));
                    uint32_t total = 0u;
                    const uint64_t oldest_matcher =
                        m_tot > rt_ns::OnlineNgramMatcher::kWindowCapacity
                            ? (m_tot - rt_ns::OnlineNgramMatcher::kWindowCapacity)
                            : 0u;
                    uint64_t start = hist_end > kCap ? (hist_end - kCap) : 0u;
                    if (start < oldest_matcher) start = oldest_matcher;
                    for (uint64_t idx = start; idx < hist_end; ++idx) {
                        mcu::shadow_ngram_ingest_token(
                            stg->ring, stg->buckets3, stg->buckets4, total, hist_at(idx));
                    }
                    if (hipMemcpyAsync(bk.dev_data, stg, sizeof(McuBatchMtpRuntime::ShadowNgramBankData),
                                       hipMemcpyHostToDevice, context.ranks[r].stream) != hipSuccess) {
                        if (const auto st = team->ranks[r]->session.wait_stream(context.ranks[r].stream, 10000u); !st.ok()) {
                            team->ranks[r]->initialized = false;
                            return st;
                        }
                        return fail(Status::hip_error("hipMemcpyAsync(mcu batch mtp shadow ngram)",
                                                      "upload failed", __FILE__, __LINE__));
                    }
                    ng.total_tokens = total;
                    ng.pending_count = 0u;
                    ng.copy_mode = 0u;
                    ng.copy_streak = 0u;
                    ng.fail_streak = 0u;
                }
            }
        }
    }

    auto invalidate = [&]() {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (team->ranks[r] != nullptr) team->ranks[r]->reset_ngram_cache();
        }
        for (uint32_t s = 0u; s < active_slots; ++s) {
            for (uint32_t r = 0u; r < tp_size; ++r) {
                target_seqs[r][s]->mark_poisoned();
                draft_seqs[r][s]->mark_poisoned();
            }
        }
    };
    auto invalid_result = [&](Status error) -> Result<mtp_ns::MtpBatchStepResult> {
        if (tp_size == 2u) targets[0]->tp_barrier->abort(error);
        auto result = fail(error);
        invalidate();
        return result;
    };
    auto fault = [&](Status error) -> Result<mtp_ns::MtpBatchStepResult> {
        if (tp_size == 2u && targets[0]->tp_barrier != nullptr) {
            targets[0]->tp_barrier->abort(error);
        }
        Status first_stop = Status::make_ok();
        bool safe = true;
        for (uint32_t r = 0u; r < tp_size; ++r) {
            auto* rt = team->ranks[r].get();
            if (rt == nullptr) continue;
            rt->initialized = false;
            auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
            if (!scope.ok()) {
                if (first_stop.ok()) first_stop = scope.status();
                safe = false;
                continue;
            }
            const Status stopped = rt->session.stop_and_drain_for_shutdown();
            if (!stopped.ok() && first_stop.ok()) first_stop = stopped;
            if (!rt->session.safe_to_free()) safe = false;
        }
        if (!safe) {
            invalidate();
            return first_stop.ok() ? error : first_stop;
        }
        return invalid_result(first_stop.ok() ? error : first_stop);
    };

    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
        if (!scope.ok()) return fault(scope.status());
        auto* const rt = team->ranks[r].get();
        const hipStream_t rstream = context.ranks[r].stream;
        *rt->host_accept_out = mcu::McuBatchMtpAcceptOutput{};
        if (any_presence_penalty) {
            const std::size_t words = need_pres_words;
            std::fill_n(rt->host_presence_staging, active_slots * words, 0u);
            for (uint32_t s = 0u; s < active_slots; ++s) {
                const auto& dr = *slots[s].drafter;
                uint32_t* dst = rt->host_presence_staging + static_cast<std::size_t>(s) * words;
                if (dr.presence_tokens != nullptr && dr.presence_token_count > 0u) {
                    for (uint32_t i = 0u; i < dr.presence_token_count; ++i) {
                        mcu::sampling::presence_bitset_set(
                            dst, static_cast<uint32_t>(words), local_vocab, dr.presence_tokens[i]);
                    }
                }
            }
            if (hipMemcpyAsync(rt->dev_presence_bitsets, rt->host_presence_staging,
                               active_slots * words * sizeof(uint32_t),
                               hipMemcpyHostToDevice, rstream) != hipSuccess) {
                if (const auto st = rt->session.wait_stream(rstream, 10000u); !st.ok()) return fault(st);
                return fault(Status::hip_error("hipMemcpyAsync(mcu batch mtp presence)",
                                               "upload failed", __FILE__, __LINE__));
            }
        }
        if (hipMemcpyAsync(rt->dev_payload, payloads[r].get(), sizeof(McuBatchMtpPayload),
                           hipMemcpyHostToDevice, rstream) != hipSuccess ||
            hipMemcpyAsync(rt->session.bindings(), h_binds[r].data(), sizeof(h_binds[r]),
                           hipMemcpyHostToDevice, rstream) != hipSuccess) {
            if (const auto st = rt->session.wait_stream(rstream, 10000u); !st.ok()) return fault(st);
            return fault(Status::hip_error("hipMemcpyAsync(mcu batch mtp)", "upload failed",
                                           __FILE__, __LINE__));
        }
    }

    std::array<uint32_t, 2u> epochs{};
    std::array<uint32_t*, 2u> sigs{};
    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(context.ranks[r].device);
        if (!scope.ok()) return fault(scope.status());
        auto* const rt = team->ranks[r].get();
        const hipStream_t rstream = context.ranks[r].stream;
        if (const Status wait_st = rt->session.wait_stream(rstream, 10000u); !wait_st.ok()) {
            return fault(wait_st);
        }
        if (const Status st = rt->start_controller(rstream); !st.ok()) return fault(st);
        epochs[r] = rt->session.next_epoch();
        sigs[r] = rt->session.signals_host();
        sigs[r][3] = verify_rows;
        sigs[r][5] = kPlanNodes;
    }

    for (uint32_t r = 0u; r < tp_size; ++r) {
        std::atomic_ref<uint32_t>(sigs[r][0]).store(epochs[r], std::memory_order_release);
    }

    for (uint32_t r = 0u; r < tp_size; ++r) {
        auto* const rt = team->ranks[r].get();
        uint32_t kicks = 0u;
        if (const Status wait_epoch_st = rt->session.wait_epoch_done(epochs[r], 20000u, &kicks); !wait_epoch_st.ok()) {
            const auto wait_pc = rt->session.fsm().last_wait_pc();
            std::fprintf(stderr,
                         "MCU batch MTP timeout: rank=%u/%u slots=%u rows=%u epoch=%u seen=%u done=%u "
                         "state=%u fault=%u pc=%u wait_pc=%u dispatches=%llu completions=%llu "
                         "read=%llu write=%llu kicks=%u\n",
                         r, tp_size, active_slots, verify_rows, epochs[r],
                         rt->session.fsm().external_epoch_seen(),
                         std::atomic_ref<uint32_t>(sigs[r][1]).load(std::memory_order_acquire),
                         static_cast<unsigned>(rt->session.fsm().supervisor()),
                         static_cast<unsigned>(rt->session.fsm().fault_code()),
                         rt->session.fsm().fault_pc(),
                         wait_pc,
                         static_cast<unsigned long long>(rt->session.fsm().dispatches()),
                         static_cast<unsigned long long>(rt->session.fsm().completions_observed()),
                         static_cast<unsigned long long>(rt->session.queue().host_consumed_index()),
                         static_cast<unsigned long long>(rt->session.queue().host_queued_index()),
                         kicks);
            return fault(Status::invalid_state("mcu batch mtp timeout", __FILE__, __LINE__));
        }
        if (std::atomic_ref<uint32_t>(sigs[r][2]).load(std::memory_order_acquire) != 0u) {
            return fault(Status::invalid_state("mcu batch mtp fsm fault", __FILE__, __LINE__));
        }
    }

    const mcu::McuBatchMtpAcceptOutput& aout = *team->ranks[0]->host_accept_out;
    if (aout.error_code != 0u || aout.rounds_executed == 0u || aout.rounds_executed > max_rounds) {
        return invalid_result(Status::invalid_state("mcu batch mtp verify error", __FILE__, __LINE__));
    }
    if (tp_size == 2u) {
        const mcu::McuBatchMtpAcceptOutput& aout1 = *team->ranks[1]->host_accept_out;
        if (aout1.error_code != 0u || aout1.rounds_executed != aout.rounds_executed) {
            return invalid_result(Status::invalid_state("mcu batch mtp tp2 rank mismatch", __FILE__, __LINE__));
        }
        for (uint32_t s = 0u; s < active_slots; ++s) {
            if (aout1.slot_emitted_count[s] != aout.slot_emitted_count[s] ||
                aout1.slot_final_target_pos[s] != aout.slot_final_target_pos[s] ||
                aout1.slot_final_last_pos[s] != aout.slot_final_last_pos[s] ||
                aout1.slot_final_last_len[s] != aout.slot_final_last_len[s] ||
                aout.slot_final_last_len[s] > verify_stride ||
                aout1.slot_pending_token[s] != aout.slot_pending_token[s] ||
                aout1.slot_finished[s] != aout.slot_finished[s] ||
                aout1.slot_accepted_drafts[s] != aout.slot_accepted_drafts[s] ||
                aout1.slot_verify_rows[s] != aout.slot_verify_rows[s] ||
                aout1.slot_ngram_total_tokens[s] != aout.slot_ngram_total_tokens[s] ||
                aout1.slot_ngram_copy_mode[s] != aout.slot_ngram_copy_mode[s] ||
                aout1.slot_ngram_copy_streak[s] != aout.slot_ngram_copy_streak[s] ||
                aout1.slot_ngram_fail_streak[s] != aout.slot_ngram_fail_streak[s] ||
                !std::equal(aout.slot_final_last_tokens[s],
                            aout.slot_final_last_tokens[s] + aout.slot_final_last_len[s],
                            aout1.slot_final_last_tokens[s])) {
                return invalid_result(Status::invalid_state("mcu batch mtp tp2 slot mismatch", __FILE__, __LINE__));
            }
            const uint32_t ec = std::min(aout.slot_emitted_count[s], mcu::kBatchMtpEmittedCap);
            for (uint32_t t = 0u; t < ec; ++t) {
                if (aout1.slot_emitted[s][t] != aout.slot_emitted[s][t]) {
                    return invalid_result(Status::invalid_state("mcu batch mtp tp2 token mismatch", __FILE__, __LINE__));
                }
            }
        }
    }
    for (uint32_t s = 0u; s < active_slots; ++s) {
        const uint32_t count = aout.slot_emitted_count[s];
        const uint32_t len = aout.slot_final_last_len[s];
        if (count == 0u || count > mcu::kBatchMtpEmittedCap || count > slots[s].remaining_tokens ||
            count > slot_reserve_tokens[s] || len == 0u || len > verify_stride || len > count ||
            aout.slot_final_target_pos[s] != slot_start_pos[s] + count ||
            aout.slot_final_last_pos[s] != slot_start_pos[s] + count - len) {
            return invalid_result(Status::invalid_state("invalid MCU batch MTP result", __FILE__, __LINE__));
        }
    }
    for (uint32_t s = 0u; s < active_slots; ++s) {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            target_seqs[r][s]->position = aout.slot_final_target_pos[s];
            draft_seqs[r][s]->position = aout.slot_final_last_pos[s];
        }
    }
    if (const Status st = trim_all(); !st.ok()) {
        invalidate();
        return st;
    }

    const auto finished_at = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(finished_at - started).count();

    bool pause = !context.keep_batch_resident;
    for (uint32_t s = 0u; s < active_slots; ++s) {
        if (aout.slot_finished[s] || slots[s].remaining_tokens - aout.slot_emitted_count[s] <= drafts ||
            slots[s].capture_page_tokens != 0u) pause = true;
    }
    if (pause) {
        if (const Status st = pause_qwen4_35b_mcu_batch_mtp(context); !st.ok()) return fault(st);
    }
    for (const auto& slot : slots) {
        if (slot.matcher) slot.matcher->advance_cooldown(aout.rounds_executed);
    }
    res.executed = true;
    res.output.slots.resize(active_slots);
    res.output.total_rows = aout.total_verify_rows;
    res.output.verify_chunks = aout.rounds_executed;
    res.output.draft_forwards = aout.rounds_executed * drafts;
    res.output.rounds = aout.rounds_executed;
    res.output.round_ms = elapsed_ms;

    for (uint32_t s = 0u; s < active_slots; ++s) {
        auto& sl = slots[s];
        auto& dr = *sl.drafter;
        auto& sout = res.output.slots[s];

        const uint32_t ecount = std::min(aout.slot_emitted_count[s], mcu::kBatchMtpEmittedCap);
        sout.emitted_count = ecount;
        for (uint32_t t = 0u; t < ecount; ++t) {
            sout.emitted[t] = aout.slot_emitted[s][t];
        }
        sout.pending_token = aout.slot_pending_token[s];
        sout.num_drafts = aout.slot_proposed_drafts[s];
        sout.num_accepted = aout.slot_accepted_drafts[s];
        sout.finished = (aout.slot_finished[s] != 0u);

        dr.last_position = aout.slot_final_last_pos[s];
        const uint32_t llen = std::min(aout.slot_final_last_len[s], mcu::kBatchMtpMaxDrafts + 1u);
        dr.last_tokens.assign(aout.slot_final_last_tokens[s],
                              aout.slot_final_last_tokens[s] + llen);
        dr.last_hidden_offset = 0u;
        if (tp_size == 2u && !dr.peers.empty() && dr.peers[0].owner != nullptr) {
            dr.peers[0].owner->last_hidden_offset = 0u;
        }
        dr.sample_index += static_cast<uint64_t>(aout.slot_verify_rows[s]);

        if (has_ple && aout.slot_final_target_pos[s] > slot_start_pos[s]) {
            const uint32_t committed_total = aout.slot_final_target_pos[s] - slot_start_pos[s];
            std::vector<int32_t> target_inputs;
            target_inputs.reserve(committed_total);
            target_inputs.push_back(sl.pending_token);
            for (uint32_t i = 0u; i + 1u < committed_total && i < ecount; ++i) {
                target_inputs.push_back(sout.emitted[i]);
            }
            for (uint32_t r = 0u; r < tp_size; ++r) {
                targets[r]->external_input_mcu_ple_advance(
                    target_seqs[r][s]->slot, slot_start_pos[s], target_inputs);
            }
        }

        if (sl.capture_target_boundary != nullptr &&
            slot_next_boundary[s] != 0u &&
            aout.slot_final_target_pos[s] == slot_next_boundary[s]) {
            sl.capture_target_boundary(sl.capture_target_context, slot_next_boundary[s]);
        }

        dr.timing.mcu_auto_rounds += aout.rounds_executed;
        dr.timing.mcu_ngram_replace_hits += aout.slot_ngram_replace_hits[s];
        dr.timing.mcu_ngram_extend_hits += aout.slot_ngram_extend_hits[s];
        dr.timing.mcu_ngram_full_skip_hits += aout.slot_ngram_full_skip_hits[s];
        dr.timing.rounds += aout.rounds_executed;
        dr.timing.full_accepts += aout.slot_full_accepts[s];
        dr.timing.partial_accepts += aout.slot_partial_accepts[s];
        dr.timing.gdn_restores += aout.slot_partial_accepts[s];
        dr.timing.accepted_drafts += aout.slot_accepted_drafts[s];
        dr.timing.generated_tokens += ecount;
        dr.timing.verify_rows += aout.slot_verify_rows[s];
        dr.timing.verify_ms += elapsed_ms / static_cast<double>(active_slots);

        if (shadow_ngram_active && payloads[0]->shadow_ngram[s].enabled != 0u &&
            slot_bank_idx[s] < mcu::kBatchMtpMaxSlots) {
            const uint32_t b = slot_bank_idx[s];
            if (aout.slot_finished[s] == 0u && sl.matcher != nullptr) {
                const uint64_t hist_end = slot_hist_end[s];
                const uint64_t new_synced = hist_end + ecount;
                auto post_at = [&](uint64_t idx) -> int32_t {
                    if (idx < hist_end) return sl.matcher->token_at(idx);
                    if (idx == hist_end) return sl.pending_token;
                    return aout.slot_emitted[s][idx - hist_end - 1u];
                };
                const uint64_t fp = mcu::shadow_ngram_fingerprint(new_synced, post_at);
                for (uint32_t r = 0u; r < tp_size; ++r) {
                    auto& bk = team->ranks[r]->ngram_banks[b];
                    bk.resident = true;
                    bk.matcher_ptr = sl.matcher;
                    bk.history_generation = sl.matcher->history_generation();
                    bk.seq_slot = sl.sequence->slot;
                    bk.synced_len = new_synced;
                    bk.total_tokens = aout.slot_ngram_total_tokens[s];
                    bk.prefix_hash = fp;
                    bk.copy_mode = aout.slot_ngram_copy_mode[s];
                    bk.copy_streak = aout.slot_ngram_copy_streak[s];
                    bk.fail_streak = aout.slot_ngram_fail_streak[s];
                }
            } else {
                for (uint32_t r = 0u; r < tp_size; ++r) {
                    team->ranks[r]->ngram_banks[b].resident = false;
                }
            }
        }
    }

    return res;
}

const mtp_ns::MtpBatchBackend* mcu_batch_mtp_backend() noexcept {
    static constexpr mtp_ns::MtpBatchBackend backend{
        try_qwen4_35b_mcu_batch_mtp, pause_qwen4_35b_mcu_batch_mtp, shutdown_qwen4_35b_mcu_batch_mtp};
    if (!mcu::mcu_batch_mtp_resolved_enabled()) return nullptr;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || !mcu::gpu_mcu_device_supported(device)) {
        return nullptr;
    }
    (void)mcu::resolve_runtime_mcu_policy(device, true);
    return &backend;
}

}
