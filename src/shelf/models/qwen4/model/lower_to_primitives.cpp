#include <shelf/models/common/emitter.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>

#include <shelf/models/common/qwen_backbone/head_lowering.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>
#include <shelf/models/common/qwen_backbone/hyper_connection/lowering.h>
#include <shelf/models/qwen4/model/layer_lowering.h>
#include <shelf/models/qwen4/moe/moe_lowering.h>
#include <shelf/models/qwen4/model/qsa_lowering.h>
#include <shelf/models/qwen4/weights/tp_plan.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/runtime/graph/primitive_node.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4 {

namespace RT = ::shelf::runtime;
namespace QH = ::shelf::qwen_hybrid;
namespace Q4 = ::shelf::qwen4;
using ::shelf::weights::MatrixWeight;

namespace {

struct LayerWeightIndices {
    std::uint32_t attn_q = 0;
    std::uint32_t attn_k = 0;
    std::uint32_t attn_v = 0;
    std::uint32_t attn_o = 0;
    std::uint32_t index_qk = 0;
    std::uint32_t gdn_qkv = 0;
    std::uint32_t gdn_z = 0;
    std::uint32_t gdn_b = 0;
    std::uint32_t gdn_a = 0;
    std::uint32_t gdn_out = 0;
    std::uint32_t router = 0;
    std::uint32_t shared_gate = UINT32_MAX;
    std::uint32_t shared_gate_proj = UINT32_MAX;
    std::uint32_t shared_up_proj = UINT32_MAX;
    std::uint32_t shared_down_proj = UINT32_MAX;
    std::uint32_t gate_experts = 0;
    std::uint32_t up_experts = 0;
    std::uint32_t down_experts = 0;
    std::uint32_t gate_experts_host = UINT32_MAX;
    std::uint32_t up_experts_host = UINT32_MAX;
    std::uint32_t down_experts_host = UINT32_MAX;
    std::uint32_t ple_key = 0;
    std::uint32_t ple_value = 0;
};

struct LayerParamIndices {
    std::uint32_t attn_norm = UINT32_MAX;
    std::uint32_t mlp_norm = UINT32_MAX;
    std::uint32_t conv = UINT32_MAX;
    std::uint32_t gdn_norm = UINT32_MAX;
    std::uint32_t dt_bias = UINT32_MAX;
    std::uint32_t a_log = UINT32_MAX;
    std::uint32_t q_norm = UINT32_MAX;
    std::uint32_t k_norm = UINT32_MAX;
    std::uint32_t index_q_norm = UINT32_MAX;
    std::uint32_t index_k_norm = UINT32_MAX;
    std::uint32_t ple_norm_key = UINT32_MAX;
    std::uint32_t ple_norm_query = UINT32_MAX;
    std::uint32_t ple_norm_conv = UINT32_MAX;
    std::uint32_t ple_conv = UINT32_MAX;
    std::uint32_t expert_slot_map = UINT32_MAX;
    std::uint32_t route_freq = UINT32_MAX;
};

std::uint32_t tensor_elements(const gpu::Tensor& t) {
    std::size_t n = 1;
    for (std::size_t i = 0; i < t.ndim(); ++i) n *= t.dim(i);
    return static_cast<std::uint32_t>(n);
}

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

}  // namespace

Result<::shelf::runtime::LoweredPrimitives> lower_qwen4_to_primitives(
    const Qwen4TextConfig& config, const moe::Qwen4MoeRankWeights& weights,
    const Qwen4LowerOptions& options) {
    if (options.max_context_tokens == 0u) {
        return Status::invalid_argument("Qwen4Exp lowering needs a non-zero context",
                                        __FILE__, __LINE__);
    }
    if (weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument("Qwen4Exp lowering layer count mismatch", __FILE__,
                                        __LINE__);
    }
    const bool stage_load = options.stage.enabled;
    const std::size_t layer_lo = stage_load ? options.stage.layer_lo() : 0u;
    const std::size_t layer_hi = stage_load ? options.stage.layer_hi() : weights.layers.size();
    const bool first_stage = !stage_load || options.stage.first();
    const bool last_stage = !stage_load || options.stage.last(config.num_hidden_layers);
    if (stage_load && !options.hidden_taps.empty()) {
        return Status::unsupported(
            "pipeline stage lowering does not accept hidden taps", __FILE__, __LINE__);
    }
    if (stage_load && (layer_lo >= layer_hi || layer_hi > weights.layers.size())) {
        return Status::invalid_argument("Qwen4Exp stage layer range mismatch", __FILE__,
                                        __LINE__);
    }

    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t hc = static_cast<std::uint32_t>(config.hc_count);
    const std::uint32_t lowrank = static_cast<std::uint32_t>(config.hc_lowrank);
    const std::uint32_t stream_width = hc * hidden;
    const std::uint32_t vocab = static_cast<std::uint32_t>(config.vocab_size);
    const std::uint32_t global_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts);
    const std::uint32_t top_k =
        static_cast<std::uint32_t>(config.ffn.num_experts_per_tok);
    const std::uint32_t intermediate =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size);
    const std::uint32_t shared_intermediate =
        static_cast<std::uint32_t>(config.ffn.shared_expert_intermediate_size);
    const std::uint32_t compress =
        static_cast<std::uint32_t>(config.indexer.compress_ratio);
    if (hc == 0u || hidden == 0u || lowrank == 0u || global_experts == 0u ||
        top_k == 0u || compress == 0u) {
        return Status::invalid_argument("Qwen4Exp lowering geometry is empty", __FILE__,
                                        __LINE__);
    }

    const std::uint32_t index_blocks = 1u + (options.max_context_tokens - 1u) / compress;
    const std::uint32_t tp_size = options.tp_size == 0u ? 1u : options.tp_size;
    const Qwen4LoopedAdapterWeights* adapter = options.looped_adapter;
    const std::uint32_t loop_depth = options.loop_depth == 0u ? 1u : options.loop_depth;
    const bool use_loop = loop_depth > 1u;
    if (use_loop && (adapter == nullptr || !adapter->active() || adapter->loop_depth != loop_depth)) {
        return Status::invalid_argument("Qwen4Exp requires adapter gates folded for the requested depth",
                                        __FILE__, __LINE__);
    }
    if (use_loop) {
        if (stage_load || tp_size > 1u || options.ep_enabled) {
            return Status::unsupported(
                "Qwen4Exp looped adapter requires single-GPU execution without pipeline stage",
                __FILE__, __LINE__);
        }
        if (adapter->meta.core_end > weights.layers.size() ||
            adapter->meta.coda_lora_layers > weights.layers.size() - adapter->meta.core_end ||
            adapter->meta.hc_count != hc || adapter->meta.hidden_size != hidden) {
            return Status::invalid_argument(
                "Qwen4Exp looped adapter geometry mismatch", __FILE__, __LINE__);
        }
        if (adapter->meta.core_start >= adapter->meta.core_end ||
            adapter->core_steps.size() != adapter->meta.core_end - adapter->meta.core_start ||
            adapter->coda_layers.size() != adapter->meta.coda_lora_layers ||
            adapter->entry_gates.size() < loop_depth - 1u) {
            return Status::invalid_argument(
                "Qwen4Exp looped adapter pass count mismatch", __FILE__, __LINE__);
        }
        for (std::uint32_t l = adapter->meta.core_start; l < adapter->meta.core_end; ++l) {
            if (adapter->core_steps[l - adapter->meta.core_start].mix_gates.size() < loop_depth - 1u) {
                return Status::invalid_argument("Qwen4Exp mixer gate count mismatch", __FILE__, __LINE__);
            }
            if (weights.layers[l].ple.present) {
                return Status::unsupported(
                    "Qwen4Exp looped adapter core cannot include PLE layers",
                    __FILE__, __LINE__);
            }
        }
    }
    const std::uint32_t expert_tp_size =
        options.expert_tp_size == 0u ? tp_size : options.expert_tp_size;
    const bool axes_overlap = options.ep_enabled && tp_size > expert_tp_size;
    const bool mod4_experts =
        weights.ffn[layer_lo].gate_experts.exl3_mod4_packed != 0u &&
        shelf::quantization::exl3::exl3_mod4_needed(intermediate, expert_tp_size);
    if (intermediate == 0u || (!mod4_experts && (intermediate % expert_tp_size) != 0u)) {
        return Status::unsupported(
            "Qwen4Exp routed expert intermediate size must divide by expert_tp_size",
            __FILE__, __LINE__);
    }
    const std::uint32_t local_intermediate = mod4_experts
        ? shelf::quantization::exl3::exl3_mod4_max_local_width(intermediate, expert_tp_size)
        : (intermediate / expert_tp_size);
    auto divide_heads = [&](std::size_t heads, const char* what) -> Result<std::uint32_t> {
        if (heads == 0u || (heads % tp_size) != 0u) {
            return Status::unsupported(what, __FILE__, __LINE__);
        }
        return static_cast<std::uint32_t>(heads / tp_size);
    };
    auto divide_kv_heads = [&](std::size_t heads, const char* what) -> Result<std::uint32_t> {
        if (heads == 0u) return Status::unsupported(what, __FILE__, __LINE__);
        if ((heads % tp_size) == 0u) return static_cast<std::uint32_t>(heads / tp_size);
        if (heads < tp_size && (tp_size % heads) == 0u) return 1u;
        return Status::unsupported(what, __FILE__, __LINE__);
    };
    auto local_query_heads = divide_heads(
        config.num_attention_heads, "Qwen4Exp num_attention_heads must divide by tp_size");
    if (!local_query_heads.ok()) return local_query_heads.status();
    auto local_kv_heads = divide_kv_heads(
        config.num_key_value_heads, "Qwen4Exp num_key_value_heads must divide by tp_size");
    if (!local_kv_heads.ok()) return local_kv_heads.status();
    auto local_gdn_key_heads = divide_heads(
        config.linear_num_key_heads, "Qwen4Exp linear_num_key_heads must divide by tp_size");
    if (!local_gdn_key_heads.ok()) return local_gdn_key_heads.status();
    auto local_gdn_value_heads = divide_heads(
        config.linear_num_value_heads,
        "Qwen4Exp linear_num_value_heads must divide by tp_size");
    if (!local_gdn_value_heads.ok()) return local_gdn_value_heads.status();

    const std::uint32_t local_experts = static_cast<std::uint32_t>(
        weights.ffn[layer_lo].experts.local_experts);
    const std::uint32_t expert_begin = static_cast<std::uint32_t>(
        weights.ffn[layer_lo].experts.expert_begin);
    for (std::size_t li = layer_lo; li < layer_hi; ++li) {
        if (weights.ffn[li].experts.local_experts != local_experts ||
            weights.ffn[li].experts.expert_begin != expert_begin) {
            return Status::invalid_argument(
                "Qwen4Exp lowering expert range differs between layers", __FILE__,
                __LINE__);
        }
    }

    float eps = config.rms_norm_eps;
    float rope_theta = config.rope_theta;
    float partial = config.partial_rotary_factor;
    if (eps == 0.0f) eps = 1e-6f;
    if (rope_theta == 0.0f) rope_theta = 10000000.0f;
    if (partial == 0.0f) partial = 0.25f;
    const std::uint32_t head_dim = static_cast<std::uint32_t>(config.attention_head_dim);
    const std::uint32_t rotary_dim =
        static_cast<std::uint32_t>(static_cast<double>(head_dim) * partial);

    ::shelf::runtime::LoweredPrimitives lowered;
    RT::PrimitiveGraph& pg = lowered.graph;
    pg.grouped_row_shape = RT::GroupedRowShape{local_experts, top_k};

    auto add_weight = [&](const MatrixWeight& w) -> std::uint32_t {
        lowered.weights.push_back(::shelf::qwen_backbone::make_weight_slot(w));
        pg.weight_table.push_back(RT::MatrixwiseShapeKey{w.rows, w.cols});
        return static_cast<std::uint32_t>(lowered.weights.size() - 1);
    };
    auto reg_param = [&](const gpu::Tensor& t) -> std::uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        s.elements = tensor_elements(t);
        s.dtype = t.element_size() == 2 ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        lowered.parameters.push_back(s);
        return static_cast<std::uint32_t>(lowered.parameters.size() - 1);
    };
    auto reg_raw_param = [&](const void* ptr, std::uint32_t elements,
                             RT::ValueDType dtype) -> std::uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = ptr;
        s.elements = elements;
        s.dtype = dtype;
        lowered.parameters.push_back(s);
        return static_cast<std::uint32_t>(lowered.parameters.size() - 1);
    };

    const std::uint32_t embed_index = first_stage ? add_weight(weights.embed_tokens) : UINT32_MAX;
    const std::uint32_t lm_index = last_stage ? add_weight(weights.lm_head) : UINT32_MAX;

    std::vector<LayerWeightIndices> layer_weights(weights.layers.size());
    std::vector<LayerParamIndices> layer_params(weights.layers.size());
    for (std::size_t li = layer_lo; li < layer_hi; ++li) {
        const auto& lw = weights.layers[li];
        const auto& ffn = weights.ffn[li];
        auto& idx = layer_weights[li];
        if (lw.attention.is_gdn) {
            idx.gdn_qkv = add_weight(lw.attention.in_proj_qkv);
            idx.gdn_z = add_weight(lw.attention.in_proj_z);
            idx.gdn_b = add_weight(lw.attention.in_proj_b);
            idx.gdn_a = add_weight(lw.attention.in_proj_a);
            idx.gdn_out = add_weight(lw.attention.out_proj);
        } else {
            idx.attn_q = add_weight(lw.attention.q_proj);
            idx.attn_k = add_weight(lw.attention.k_proj);
            idx.attn_v = add_weight(lw.attention.v_proj);
            idx.attn_o = add_weight(lw.attention.o_proj);
            idx.index_qk = add_weight(lw.attention.index_qk_proj);
        }
        idx.router = add_weight(ffn.router);
        if (ffn.shared_gate.rows != 0u) {
            idx.shared_gate = add_weight(ffn.shared_gate);
            idx.shared_gate_proj = add_weight(ffn.shared_gate_proj);
            idx.shared_up_proj = add_weight(ffn.shared_up_proj);
            idx.shared_down_proj = add_weight(ffn.shared_down_proj);
        }
        idx.gate_experts = add_weight(ffn.gate_experts);
        idx.up_experts = add_weight(ffn.up_experts);
        idx.down_experts = add_weight(ffn.down_experts);
        if (weights.host_experts != 0u) {
            idx.gate_experts_host = add_weight(ffn.gate_experts_host);
            idx.up_experts_host = add_weight(ffn.up_experts_host);
            idx.down_experts_host = add_weight(ffn.down_experts_host);
        }
        if (lw.ple.present) {
            idx.ple_key = add_weight(lw.ple.key_proj);
            idx.ple_value = add_weight(lw.ple.value_proj);
        }

        auto& lp = layer_params[li];
        if (weights.host_experts != 0u) {
            lp.expert_slot_map = reg_raw_param(
                weights.expert_slot_map.data<std::int32_t>() +
                    static_cast<std::size_t>(li) * local_experts,
                local_experts, RT::ValueDType::I32);
            lp.route_freq = reg_raw_param(
                weights.expert_route_freq.data<std::int32_t>() +
                    static_cast<std::size_t>(li) * local_experts,
                local_experts, RT::ValueDType::I32);
        }
        lp.attn_norm = reg_param(lw.attn_hyper_connection.hc_norm);
        lp.mlp_norm = reg_param(lw.mlp_hyper_connection.hc_norm);
        if (lw.attention.is_gdn) {
            lp.conv = reg_param(lw.attention.conv1d);
            lp.gdn_norm = reg_param(lw.attention.norm);
            lp.dt_bias = reg_param(lw.attention.dt_bias);
            lp.a_log = reg_param(lw.attention.a_log);
        } else {
            lp.q_norm = reg_param(lw.attention.q_norm);
            lp.k_norm = reg_param(lw.attention.k_norm);
            lp.index_q_norm = reg_param(lw.attention.index_q_layernorm);
            lp.index_k_norm = reg_param(lw.attention.index_k_layernorm);
        }
        if (lw.ple.present) {
            lp.ple_norm_key = reg_param(lw.ple.norm_key);
            lp.ple_norm_query = reg_param(lw.ple.norm_query);
            lp.ple_norm_conv = reg_param(lw.ple.norm_conv);
            lp.ple_conv = reg_param(lw.ple.conv1d);
        }
    }

    const std::uint32_t mixer_down =
        last_stage ? add_weight(weights.mixer.input_mix_down) : UINT32_MAX;
    const std::uint32_t mixer_up =
        last_stage ? add_weight(weights.mixer.input_mix_up) : UINT32_MAX;
    const std::uint32_t mixer_norm =
        last_stage ? reg_param(weights.mixer.hc_norm) : UINT32_MAX;

    struct LoraPairReg {
        std::uint32_t w_a = RT::kNoWeight;
        std::uint32_t w_b = RT::kNoWeight;
        std::vector<std::uint32_t> p_gates;
        float coda_scale = 1.0f;
        bool bf16_intermediates = true;
        std::uint32_t rank = 0u;

        ::shelf::models::LoraLoweringBinding for_core_pass(std::uint32_t extra_e) const noexcept {
            if (rank == 0u || w_a == RT::kNoWeight || w_b == RT::kNoWeight ||
                extra_e >= p_gates.size()) {
                return {};
            }
            return ::shelf::models::LoraLoweringBinding{w_a, w_b, p_gates[extra_e], 1.0f, rank, bf16_intermediates};
        }
        ::shelf::models::LoraLoweringBinding for_coda() const noexcept {
            if (rank == 0u || w_a == RT::kNoWeight || w_b == RT::kNoWeight) return {};
            return ::shelf::models::LoraLoweringBinding{w_a, w_b, RT::kNoParameter, coda_scale, rank, bf16_intermediates};
        }
    };
    struct LayerLoraReg {
        bool is_gdn = false;
        LoraPairReg attn_q;
        LoraPairReg attn_k;
        LoraPairReg attn_v;
        LoraPairReg attn_o;
        LoraPairReg gdn_qkv;
        LoraPairReg gdn_z;
        LoraPairReg gdn_b;
        LoraPairReg gdn_a;
        LoraPairReg gdn_out;
        LoraPairReg shared_gate;
        LoraPairReg shared_up;
        LoraPairReg shared_down;
        LoraPairReg moe_router;
    };
    struct CoreStepReg {
        std::uint32_t mix_a = RT::kNoWeight;
        std::uint32_t mix_b = RT::kNoWeight;
        std::uint32_t mix_norm = RT::kNoParameter;
        std::vector<std::uint32_t> mix_gates;
        LayerLoraReg lora;
    };

    std::uint32_t entry_a_w = RT::kNoWeight;
    std::uint32_t entry_b_w = RT::kNoWeight;
    std::uint32_t entry_norms_p = RT::kNoParameter;
    std::vector<std::uint32_t> entry_gates_p;
    std::vector<CoreStepReg> core_regs;
    std::vector<LayerLoraReg> coda_regs;

    if (use_loop) {
        auto add_f32_weight = [&](const ::shelf::qwen4::LoopedF32Matrix& matrix) {
            RT::WeightSlot slot{};
            slot.rows = matrix.rows;
            slot.cols = matrix.cols;
            slot.k_padded = matrix.cols;
            slot.payload.bf16.bytes = static_cast<std::uint64_t>(matrix.rows) * matrix.cols * sizeof(float);
            slot.payload.bf16.data = matrix.values.data();
            slot.payload_dtype = RT::ValueDType::F32;
            lowered.weights.push_back(slot);
            pg.weight_table.push_back(RT::MatrixwiseShapeKey{matrix.rows, matrix.cols});
            return static_cast<std::uint32_t>(lowered.weights.size() - 1u);
        };
        auto reg_lora_pair = [&](const auto& p, std::uint32_t rank,
                                 bool core_pass_gates, const auto& register_weight) -> LoraPairReg {
            LoraPairReg r;
            if (rank == 0u || p.lora_a.rows == 0u || p.lora_b.rows == 0u) return r;
            r.w_a = register_weight(p.lora_a);
            r.w_b = register_weight(p.lora_b);
            r.coda_scale = p.coda_scale;
            r.rank = rank;
            if (core_pass_gates) {
                r.p_gates.reserve(p.pass_gates.size());
                for (const auto& g : p.pass_gates) r.p_gates.push_back(reg_param(g));
            }
            return r;
        };
        auto reg_layer_lora = [&](const Qwen4LoopedLayerLoraWeights& src,
                                  std::uint32_t rank,
                                  std::uint32_t router_rank,
                                  bool core_pass_gates) -> LayerLoraReg {
            LayerLoraReg dst;
            dst.is_gdn = src.is_gdn;
            if (src.is_gdn) {
                dst.gdn_qkv = reg_lora_pair(src.gdn_qkv, rank, core_pass_gates, add_weight);
                dst.gdn_z = reg_lora_pair(src.gdn_z, rank, core_pass_gates, add_weight);
                dst.gdn_b = reg_lora_pair(src.gdn_b, rank, core_pass_gates, add_weight);
                dst.gdn_a = reg_lora_pair(src.gdn_a, rank, core_pass_gates, add_weight);
                dst.gdn_out = reg_lora_pair(src.gdn_out, rank, core_pass_gates, add_weight);
            } else {
                dst.attn_q = reg_lora_pair(src.attn_q, rank, core_pass_gates, add_weight);
                dst.attn_k = reg_lora_pair(src.attn_k, rank, core_pass_gates, add_weight);
                dst.attn_v = reg_lora_pair(src.attn_v, rank, core_pass_gates, add_weight);
                dst.attn_o = reg_lora_pair(src.attn_o, rank, core_pass_gates, add_weight);
            }
            dst.shared_gate = reg_lora_pair(src.shared_gate, rank, core_pass_gates, add_weight);
            dst.shared_up = reg_lora_pair(src.shared_up, rank, core_pass_gates, add_weight);
            dst.shared_down = reg_lora_pair(src.shared_down, rank, core_pass_gates, add_weight);
            dst.moe_router = reg_lora_pair(src.moe_router, router_rank, core_pass_gates, add_f32_weight);
            dst.moe_router.bf16_intermediates = false;
            return dst;
        };

        entry_a_w = add_f32_weight(adapter->entry_a);
        entry_b_w = add_f32_weight(adapter->entry_b);
        entry_norms_p = reg_param(adapter->entry_norms);
        entry_gates_p.reserve(adapter->entry_gates.size());
        for (const auto& eg : adapter->entry_gates) {
            entry_gates_p.push_back(reg_param(eg));
        }
        core_regs.resize(adapter->core_steps.size());
        for (std::size_t i = 0; i < adapter->core_steps.size(); ++i) {
            const auto& src = adapter->core_steps[i];
            auto& dst = core_regs[i];
            dst.mix_a = add_f32_weight(src.mix_a);
            dst.mix_b = add_f32_weight(src.mix_b);
            dst.mix_norm = reg_param(src.mix_norm);
            dst.mix_gates.reserve(src.mix_gates.size());
            for (const auto& mg : src.mix_gates) dst.mix_gates.push_back(reg_param(mg));
            dst.lora = reg_layer_lora(src.lora, adapter->meta.lora_rank,
                                      adapter->meta.router_lora_rank, true);
        }
        coda_regs.resize(adapter->coda_layers.size());
        for (std::size_t j = 0; j < adapter->coda_layers.size(); ++j) {
            coda_regs[j] = reg_layer_lora(adapter->coda_layers[j],
                                          adapter->meta.coda_lora_rank,
                                          adapter->meta.coda_router_lora_rank, false);
        }
    }

    ::shelf::models::Emitter em{pg};
    RT::ValueId hyper;
    if (first_stage) {
        RT::ValueId tokens = em.value(0, RT::ValueDType::I32);
        pg.external_inputs.push_back(tokens);
        RT::ValueId embedded = em.value(hidden);
        RT::EmbeddingLookupNode n;
        n.vocab_size = weights.embed_tokens.rows;
        n.hidden_size = hidden;
        n.weight_shape =
            RT::MatrixwiseShapeKey{weights.embed_tokens.rows, weights.embed_tokens.cols};
        n.weight_index = embed_index;
        em.emit(RT::PrimitiveNode{n}, {tokens}, {embedded});
        pg.nodes.back().debug_name = "embedding";
        hyper = em.value(stream_width);
        RT::RepeatStreamsNode rs;
        rs.shape = RT::RowwiseShapeKey{stream_width};
        rs.hc = hc;
        rs.hidden = hidden;
        em.emit(RT::PrimitiveNode{rs}, {embedded}, {hyper});
        pg.nodes.back().debug_name = "hc_init";
    } else {
        hyper = em.value(stream_width);
        pg.external_inputs.push_back(hyper);
    }

    const bool has_ple =
        std::any_of(weights.layers.begin(), weights.layers.end(),
                    [](const Qwen4LayerWeights& lw) { return lw.ple.present; });
    RT::ValueId ple_embeddings{0};
    if (has_ple && first_stage) {
        ple_embeddings = em.value(static_cast<std::uint32_t>(config.ple.embed_dim));
        pg.external_inputs.push_back(ple_embeddings);
    }

    std::uint32_t next_gdn_state = 0;
    std::uint32_t next_attention_state = 0;
    std::uint32_t next_ple_state = 0;

    std::vector<RT::ValueId> hidden_tap_values(options.hidden_taps.size(), RT::ValueId{0});
    std::vector<std::uint8_t> hidden_tap_found(options.hidden_taps.size(), 0);
    for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
        if (options.hidden_taps[t] >= weights.layers.size())
            return Status::invalid_argument("Qwen4Exp hidden tap layer index out of range",
                                            __FILE__, __LINE__);
        for (std::size_t u = 0; u < t; ++u) {
            if (options.hidden_taps[u] == options.hidden_taps[t])
                return Status::invalid_argument("Qwen4Exp hidden tap layer index is duplicated",
                                                __FILE__, __LINE__);
        }
    }

    std::vector<LayerWeightIndices> layer_hyper_indices(weights.layers.size());
    for (std::size_t li = layer_lo; li < layer_hi; ++li) {
        const auto& lw = weights.layers[li];
        layer_hyper_indices[li].attn_q = add_weight(lw.attn_hyper_connection.input_mix_down);
        layer_hyper_indices[li].attn_k = add_weight(lw.attn_hyper_connection.input_mix_up);
        layer_hyper_indices[li].attn_v = add_weight(lw.attn_hyper_connection.block_inject);
        layer_hyper_indices[li].gdn_qkv = add_weight(lw.mlp_hyper_connection.input_mix_down);
        layer_hyper_indices[li].gdn_z = add_weight(lw.mlp_hyper_connection.input_mix_up);
        layer_hyper_indices[li].gdn_b = add_weight(lw.mlp_hyper_connection.block_inject);
    }

    auto emit_one_layer = [&](std::size_t li,
                              bool record_taps,
                              const LayerLoraReg* lora_reg,
                              std::uint32_t extra_e,
                              bool is_coda_lora,
                              const std::string& pass_prefix) -> Status {
        const auto& lw = weights.layers[li];
        const auto& ffn = weights.ffn[li];
        const auto& idx = layer_weights[li];
        const auto& lp = layer_params[li];
        const auto& lhi = layer_hyper_indices[li];
        const std::string prefix = pass_prefix + "L" + std::to_string(li) + ".";

        const auto resolve_lora = [&](const LoraPairReg& p) -> ::shelf::models::LoraLoweringBinding {
            if (lora_reg == nullptr) return {};
            return is_coda_lora ? p.for_coda() : p.for_core_pass(extra_e);
        };

        Qwen4MoeLayerLowering layer;
        layer.is_gdn = lw.attention.is_gdn;
        layer.hyper.hc = hc;
        layer.hyper.hidden = hidden;
        layer.hyper.lowrank = lowrank;
        layer.hyper.eps = eps;
        layer.hyper.norm_parameter_index = UINT32_MAX;

        layer.attn_hyper_weights.down = &lw.attn_hyper_connection.input_mix_down;
        layer.attn_hyper_weights.up = &lw.attn_hyper_connection.input_mix_up;
        layer.attn_hyper_weights.inject = &lw.attn_hyper_connection.block_inject;
        layer.attn_hyper_indices = {lhi.attn_q, lhi.attn_k, lhi.attn_v};
        layer.mlp_hyper_weights.down = &lw.mlp_hyper_connection.input_mix_down;
        layer.mlp_hyper_weights.up = &lw.mlp_hyper_connection.input_mix_up;
        layer.mlp_hyper_weights.inject = &lw.mlp_hyper_connection.block_inject;
        layer.mlp_hyper_indices = {lhi.gdn_qkv, lhi.gdn_z, lhi.gdn_b};
        layer.hyper.norm_parameter_index = lp.attn_norm;
        layer.mlp_hyper_norm_parameter_index = lp.mlp_norm;

        if (lw.attention.is_gdn) {
            layer.gdn_geometry.key_heads = local_gdn_key_heads.value();
            layer.gdn_geometry.value_heads = local_gdn_value_heads.value();
            layer.gdn_geometry.key_head_dim =
                static_cast<std::uint32_t>(config.linear_key_head_dim);
            layer.gdn_geometry.value_head_dim =
                static_cast<std::uint32_t>(config.linear_value_head_dim);
            layer.gdn_geometry.conv_kernel =
                static_cast<std::uint32_t>(config.linear_conv_kernel_dim);
            layer.gdn_geometry.sigmoid_gate = true;
            layer.gdn_geometry.tp_combine = tp_size > 1u;
            layer.gdn_geometry.eps = eps;
            layer.gdn_weights.qkv = &lw.attention.in_proj_qkv;
            layer.gdn_weights.z = &lw.attention.in_proj_z;
            layer.gdn_weights.b = &lw.attention.in_proj_b;
            layer.gdn_weights.a = &lw.attention.in_proj_a;
            layer.gdn_weights.out = &lw.attention.out_proj;
            layer.gdn_indices = {
                idx.gdn_qkv, idx.gdn_z, idx.gdn_b, idx.gdn_a, idx.gdn_out,
                lp.conv, lp.dt_bias, lp.a_log, lp.gdn_norm, next_gdn_state++,
                {}, {}, {}, {}, {},
            };
            if (lora_reg != nullptr && lora_reg->is_gdn) {
                layer.gdn_indices.lora_qkv = resolve_lora(lora_reg->gdn_qkv);
                layer.gdn_indices.lora_z = resolve_lora(lora_reg->gdn_z);
                layer.gdn_indices.lora_b = resolve_lora(lora_reg->gdn_b);
                layer.gdn_indices.lora_a = resolve_lora(lora_reg->gdn_a);
                layer.gdn_indices.lora_out = resolve_lora(lora_reg->gdn_out);
            }
        } else {
            layer.qsa_geometry.attention.query_heads = local_query_heads.value();
            layer.qsa_geometry.attention.kv_heads = local_kv_heads.value();
            layer.qsa_geometry.attention.head_dim = head_dim;
            layer.qsa_geometry.attention.rotary_dim = rotary_dim;
            layer.qsa_geometry.attention.rope_theta = rope_theta;
            layer.qsa_geometry.attention.rope_attention_factor =
                options.rope_attention_factor;
            layer.qsa_geometry.attention.eps = eps;
            layer.qsa_geometry.attention.tp_combine = tp_size > 1u;
            layer.qsa_geometry.indexer = make_qwen4_qsa_indexer_geometry(
                config, index_blocks, next_attention_state);
            layer.qsa_geometry.indexer.top_k =
                std::min(layer.qsa_geometry.indexer.top_k, index_blocks);
            layer.qsa_weights.attention.q = &lw.attention.q_proj;
            layer.qsa_weights.attention.k = &lw.attention.k_proj;
            layer.qsa_weights.attention.v = &lw.attention.v_proj;
            layer.qsa_weights.attention.o = &lw.attention.o_proj;
            layer.qsa_weights.indexer.qk_proj = &lw.attention.index_qk_proj;
            layer.qsa_indices.attention.w_q = idx.attn_q;
            layer.qsa_indices.attention.w_k = idx.attn_k;
            layer.qsa_indices.attention.w_v = idx.attn_v;
            layer.qsa_indices.attention.w_o = idx.attn_o;
            layer.qsa_indices.attention.p_q_norm = lp.q_norm;
            layer.qsa_indices.attention.p_k_norm = lp.k_norm;
            layer.qsa_indices.attention.state_index = next_attention_state++;
            layer.qsa_indices.indexer.w_qk_proj = idx.index_qk;
            layer.qsa_indices.indexer.p_q_norm = lp.index_q_norm;
            layer.qsa_indices.indexer.p_k_norm = lp.index_k_norm;
            if (lora_reg != nullptr && !lora_reg->is_gdn) {
                layer.qsa_indices.attention.lora_q = resolve_lora(lora_reg->attn_q);
                layer.qsa_indices.attention.lora_k = resolve_lora(lora_reg->attn_k);
                layer.qsa_indices.attention.lora_v = resolve_lora(lora_reg->attn_v);
                layer.qsa_indices.attention.lora_o = resolve_lora(lora_reg->attn_o);
            }
        }

        const std::uint32_t ep_size = options.ep_size == 0u ? 1u : options.ep_size;
        const bool ep_folds_shared = options.ep_enabled && ep_size >= 2u && expert_tp_size == 1u;
        const bool shared_sharded = ffn.shared_gate_proj.partition.has_value();
        const std::uint32_t layer_shared_intermediate =
            shared_sharded ? ffn.shared_gate_proj.rows : shared_intermediate;
        const bool owns_shared = qwen4_layer_owns_shared_expert(
            li, shared_sharded, options.tp_rank, options.ep_enabled, ep_size,
            options.ep_rank, expert_tp_size);
        layer.moe_geometry = {
            global_experts,
            local_experts,
            expert_begin,
            top_k,
            hidden,
            local_intermediate,
            layer_shared_intermediate,
            owns_shared ? 1.0f : 0.0f,
            1.0f,
            options.ep_enabled,
            axes_overlap,
            tp_size,
            expert_tp_size,
            ep_folds_shared,
        };
        layer.moe_weights = ffn;
        layer.moe_indices = {
            idx.router,
            idx.shared_gate,
            idx.shared_gate_proj,
            idx.shared_up_proj,
            idx.shared_down_proj,
            idx.gate_experts,
            idx.up_experts,
            idx.down_experts,
            idx.gate_experts_host,
            idx.up_experts_host,
            idx.down_experts_host,
            lp.expert_slot_map,
            lp.route_freq,
            {}, {}, {}, {},
        };
        if (lora_reg != nullptr) {
            layer.moe_indices.lora_router = resolve_lora(lora_reg->moe_router);
            layer.moe_indices.lora_shared_gate_proj = resolve_lora(lora_reg->shared_gate);
            layer.moe_indices.lora_shared_up_proj = resolve_lora(lora_reg->shared_up);
            layer.moe_indices.lora_shared_down_proj = resolve_lora(lora_reg->shared_down);
        }

        if (lw.ple.present) {
            layer.has_ple = true;
            layer.ple_geometry.hc = hc;
            layer.ple_geometry.hidden = hidden;
            layer.ple_geometry.embed_dim =
                static_cast<std::uint32_t>(config.ple.embed_dim);
            layer.ple_geometry.eps = eps;
            layer.ple_geometry.norm_key_parameter_index = lp.ple_norm_key;
            layer.ple_geometry.norm_query_parameter_index = lp.ple_norm_query;
            layer.ple_geometry.norm_conv_parameter_index = lp.ple_norm_conv;
            layer.ple_geometry.conv_weight_parameter_index = lp.ple_conv;
            layer.ple_geometry.state_index = next_ple_state++;
            layer.ple_weights.key_proj = &lw.ple.key_proj;
            layer.ple_weights.value_proj = &lw.ple.value_proj;
            layer.ple_indices = {idx.ple_key, idx.ple_value};
            layer.ple_embeddings = ple_embeddings;
        }

        if (options.enable_cvec) {
            layer.layer_index = static_cast<std::uint32_t>(li);
        }
        layer.trace = &lowered.trace_values;
        auto out = emit_qwen4_moe_layer(em, layer, hyper, prefix.c_str());
        if (!out.ok()) return out.status();
        hyper = out.value();
        if (record_taps) {
            lowered.layer_output_values.emplace_back(
                static_cast<std::uint32_t>(li), hyper);
            for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
                if (options.hidden_taps[t] != li) continue;
                RT::MeanStreamsNode mean;
                mean.shape = RT::RowwiseShapeKey{hidden};
                mean.hc = hc;
                mean.hidden = hidden;
                RT::ValueId tap = em.value(hidden);
                em.emit(RT::PrimitiveNode{mean}, {hyper}, {tap});
                em.pg.nodes.back().debug_name = prefix + "hidden_tap";
                hidden_tap_values[t] = tap;
                hidden_tap_found[t] = 1;
                break;
            }
        }
        return Status::make_ok();
    };

    if (!use_loop) {
        for (std::size_t li = layer_lo; li < layer_hi; ++li) {
            Status st = emit_one_layer(li, true, nullptr, 0u, false, "");
            if (!st.ok()) return st;
        }
    } else {
        const std::uint32_t core_start = adapter->meta.core_start;
        const std::uint32_t core_end = adapter->meta.core_end;
        for (std::uint32_t li = 0u; li < core_start; ++li) {
            Status st = emit_one_layer(li, true, nullptr, 0u, false, "");
            if (!st.ok()) return st;
        }
        const RT::ValueId anchor = hyper;
        RT::ValueId s_0{};
        RT::ValueId m_prev = anchor;
        const RT::RowwiseShapeKey stream_key{stream_width};
        for (std::uint32_t pass = 0u; pass < loop_depth; ++pass) {
            const std::uint32_t extra_e = pass > 0u ? (pass - 1u) : 0u;
            const std::string pfx = "P" + std::to_string(pass) + ".";
            if (pass > 0u) {
                m_prev = hyper;
                RT::LoopedWorkspaceEntryNode ws;
                ws.shape = stream_key;
                ws.entry_a_weight_index = entry_a_w;
                ws.entry_b_weight_index = entry_b_w;
                ws.norm_pair_parameter_index = entry_norms_p;
                ws.gate_pair_parameter_index = entry_gates_p[extra_e];
                ws.rank = adapter->meta.entry_rank;
                ws.hc_count = hc;
                ws.s_hat_mode = 1u;
                ws.eps = 1.0e-6f;
                const RT::ValueId ws_out = em.value(stream_width);
                em.emit(RT::PrimitiveNode{ws}, {m_prev, anchor}, {ws_out});
                pg.nodes.back().debug_name = pfx + "workspace_entry";
                hyper = ws_out;
            }
            const bool final_core_pass = (pass + 1u == loop_depth);
            for (std::uint32_t i = 0u; i < core_end - core_start; ++i) {
                const std::uint32_t li = core_start + i;
                const LayerLoraReg* lora_ptr = nullptr;
                if (pass > 0u) {
                    const auto& cs = core_regs[i];
                    RT::LoopedCrossPassMixerNode mx;
                    mx.shape = stream_key;
                    mx.mix_a_weight_index = cs.mix_a;
                    mx.mix_b_weight_index = cs.mix_b;
                    mx.norm_parameter_index = cs.mix_norm;
                    mx.gate_pair_parameter_index = cs.mix_gates[extra_e];
                    mx.rank = adapter->meta.mixer_rank;
                    mx.hc_count = hc;
                    mx.eps = 1.0e-6f;
                    const RT::ValueId mx_out = em.value(stream_width);
                    em.emit(RT::PrimitiveNode{mx}, {hyper, m_prev}, {mx_out});
                    pg.nodes.back().debug_name = pfx + "L" + std::to_string(li) + ".mixer";
                    hyper = mx_out;
                    lora_ptr = &cs.lora;
                }
                Status st = emit_one_layer(li, final_core_pass, lora_ptr, extra_e, false, pfx);
                if (!st.ok()) return st;
            }
            if (pass == 0u) s_0 = hyper;
        }
        if (options.loop_cd_alpha != 0.0f && options.loop_gate != RT::LoopGateMode::Off) {
            const RT::ValueId cd_ref = (adapter->meta.loop_cd_ref == "first") ? s_0 : m_prev;
            RT::LoopedCdHiddenNode cd;
            cd.shape = stream_key;
            cd.epsilon_inside_rms = true;
            cd.alpha = options.loop_cd_alpha;
            cd.gate_mode = static_cast<uint32_t>(options.loop_gate);
            cd.think_start_id = adapter->think_start_token_id;
            cd.think_end_id = adapter->think_end_token_id;
            const RT::ValueId cd_out = em.value(stream_width);
            em.emit(RT::PrimitiveNode{cd}, {hyper, cd_ref}, {cd_out});
            pg.nodes.back().debug_name = "loop_cd_hidden";
            hyper = cd_out;
        }
        for (std::size_t li = core_end; li < weights.layers.size(); ++li) {
            const std::size_t coda_idx = li - core_end;
            const LayerLoraReg* lora_ptr =
                coda_idx < coda_regs.size() ? &coda_regs[coda_idx] : nullptr;
            Status st = emit_one_layer(li, true, lora_ptr, 0u, true, "");
            if (!st.ok()) return st;
        }
    }

    if (last_stage) {
        HyperConnectionSiteGeometry mixer_geometry;
        mixer_geometry.hc = hc;
        mixer_geometry.hidden = hidden;
        mixer_geometry.lowrank = lowrank;
        mixer_geometry.eps = eps;
        mixer_geometry.norm_parameter_index = mixer_norm;
        HyperConnectionSiteWeights mixer_weights;
        mixer_weights.down = &weights.mixer.input_mix_down;
        mixer_weights.up = &weights.mixer.input_mix_up;
        HyperConnectionSiteIndices mixer_indices{mixer_down, mixer_up, 0u};
        auto mixed = emit_hyper_connection_mix(em, mixer_geometry, mixer_weights,
                                               mixer_indices, hyper, false, "mixer.");
        if (!mixed.ok()) return mixed.status();

        const std::uint32_t lm_tp_size =
            options.lm_head_tp_size != 0u ? options.lm_head_tp_size : tp_size;
        const std::uint32_t lm_tp_rank =
            options.lm_head_tp_size != 0u ? options.lm_head_tp_rank : options.tp_rank;
        const VocabParallelHead lm_parallel =
            vocab_parallel_head(weights.lm_head, lm_tp_size, lm_tp_rank, vocab);
        ::shelf::qwen_backbone::HybridHeadLowering head;
        head.hidden_features = hidden;
        head.eps = eps;
        head.final_norm_param = UINT32_MAX;
        head.apply_final_norm = false;
        head.lm_shape = RT::MatrixwiseShapeKey{weights.lm_head.rows, weights.lm_head.cols};
        head.lm_weight_index = lm_index;
        head.out_vocab = vocab;
        const ::shelf::qwen_backbone::HybridHeadOutput head_out =
            ::shelf::qwen_backbone::emit_hybrid_head(em, head, mixed.value().mixed, "head.");
        if (lm_parallel.sharded) {
            if (options.lm_head_ep_scope) {
                pg.nodes[head_out.logits_node_index].ep_combine = 1;
            } else {
                pg.nodes[head_out.logits_node_index].tp_combine = 1;
            }
            pg.nodes[head_out.logits_node_index].tp_combine_local_cols = weights.lm_head.rows;
            lowered.weights[lm_index].output_col_offset = lm_parallel.col_offset;
            lowered.weights[lm_index].output_col_total = vocab;
        }
    } else {
        pg.external_outputs.push_back(hyper);
    }

    for (std::size_t t = 0; t < hidden_tap_values.size(); ++t) {
        if (hidden_tap_found[t] == 0)
            return Status::invalid_state("Qwen4Exp hidden tap layer was not lowered", __FILE__,
                                         __LINE__);
        pg.external_outputs.push_back(hidden_tap_values[t]);
    }
    if (options.expose_wide_hidden) {
        pg.external_outputs.push_back(hyper);
    }

    for (const auto& node : pg.nodes) {
        if (!node.debug_name.empty() && !node.outputs.empty()) {
            lowered.trace_values.emplace_back(node.debug_name, node.outputs[0]);
        }
    }

    Status status = RT::validate_primitive_graph(pg);
    if (!status.ok()) return status;
    return lowered;
}

Result<::shelf::runtime::LoweredPrimitives> lower_qwen4_mtp_to_primitives(
    const Qwen4TextConfig& config, const moe::Qwen4MoeRankWeights& weights,
    const Qwen4LowerOptions& options, const MatrixWeight* lm_head_override) {
    if (!weights.mtp.present) {
        return Status::unsupported("the Qwen4Exp checkpoint has no MTP block", __FILE__,
                                   __LINE__);
    }
    const Qwen4MtpWeights& mtp = weights.mtp;
    const std::uint32_t hc = static_cast<std::uint32_t>(config.hc_count);
    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t lowrank = static_cast<std::uint32_t>(config.hc_lowrank);
    const std::uint32_t stream_width = hc * hidden;
    const std::uint32_t global_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts);
    const std::uint32_t local_experts =
        static_cast<std::uint32_t>(weights.mtp_ffn.experts.local_experts);
    const std::uint32_t expert_begin =
        static_cast<std::uint32_t>(weights.mtp_ffn.experts.expert_begin);
    const std::uint32_t top_k =
        static_cast<std::uint32_t>(config.ffn.num_experts_per_tok);
    const std::uint32_t intermediate =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size);
    const std::uint32_t shared_intermediate =
        static_cast<std::uint32_t>(config.ffn.shared_expert_intermediate_size);
    const std::uint32_t vocab = static_cast<std::uint32_t>(config.vocab_size);
    if (hc == 0u || hidden == 0u || lowrank == 0u || global_experts == 0u ||
        local_experts == 0u || top_k == 0u) {
        return Status::invalid_argument("Qwen4Exp MTP lowering geometry is empty", __FILE__,
                                        __LINE__);
    }
    const std::uint32_t tp_size = options.tp_size == 0u ? 1u : options.tp_size;
    const std::uint32_t expert_tp_size =
        options.expert_tp_size == 0u ? tp_size : options.expert_tp_size;
    const bool axes_overlap = options.ep_enabled && tp_size > expert_tp_size;
    const bool mod4_experts =
        weights.mtp_ffn.gate_experts.exl3_mod4_packed != 0u &&
        shelf::quantization::exl3::exl3_mod4_needed(intermediate, expert_tp_size);
    if (intermediate == 0u || (!mod4_experts && (intermediate % expert_tp_size) != 0u)) {
        return Status::unsupported(
            "Qwen4Exp MTP routed expert intermediate size must divide by expert_tp_size",
            __FILE__, __LINE__);
    }
    const std::uint32_t local_intermediate = mod4_experts
        ? shelf::quantization::exl3::exl3_mod4_max_local_width(intermediate, expert_tp_size)
        : (intermediate / expert_tp_size);
    if (local_experts == 0u ||
        expert_begin + local_experts > global_experts) {
        return Status::invalid_argument("Qwen4Exp MTP expert range is invalid", __FILE__,
                                        __LINE__);
    }
    auto divide_heads = [&](std::size_t heads, const char* what) -> Result<std::uint32_t> {
        if (heads == 0u || (heads % tp_size) != 0u) {
            return Status::unsupported(what, __FILE__, __LINE__);
        }
        return static_cast<std::uint32_t>(heads / tp_size);
    };
    auto divide_kv_heads = [&](std::size_t heads, const char* what) -> Result<std::uint32_t> {
        if (heads == 0u) return Status::unsupported(what, __FILE__, __LINE__);
        if ((heads % tp_size) == 0u) return static_cast<std::uint32_t>(heads / tp_size);
        if (heads < tp_size && (tp_size % heads) == 0u) return 1u;
        return Status::unsupported(what, __FILE__, __LINE__);
    };
    auto local_query_heads = divide_heads(
        config.num_attention_heads, "Qwen4Exp MTP num_attention_heads must divide by tp_size");
    if (!local_query_heads.ok()) return local_query_heads.status();
    auto local_kv_heads = divide_kv_heads(
        config.num_key_value_heads,
        "Qwen4Exp MTP num_key_value_heads must divide by tp_size");
    if (!local_kv_heads.ok()) return local_kv_heads.status();

    float eps = config.rms_norm_eps;
    float rope_theta = config.rope_theta;
    float partial = config.partial_rotary_factor;
    if (eps == 0.0f) eps = 1e-6f;
    if (rope_theta == 0.0f) rope_theta = 10000000.0f;
    if (partial == 0.0f) partial = 0.25f;
    const std::uint32_t head_dim = static_cast<std::uint32_t>(config.attention_head_dim);
    const std::uint32_t rotary_dim =
        static_cast<std::uint32_t>(static_cast<double>(head_dim) * partial);

    ::shelf::runtime::LoweredPrimitives lowered;
    RT::PrimitiveGraph& pg = lowered.graph;
    pg.grouped_row_shape = RT::GroupedRowShape{local_experts, top_k};

    std::vector<const MatrixWeight*> weight_pointers;
    auto add_weight = [&](const MatrixWeight& w) -> std::uint32_t {
        weight_pointers.push_back(&w);
        lowered.weights.push_back(::shelf::qwen_backbone::make_weight_slot(w));
        pg.weight_table.push_back(RT::MatrixwiseShapeKey{w.rows, w.cols});
        return static_cast<std::uint32_t>(weight_pointers.size() - 1);
    };
    auto reg_param = [&](const gpu::Tensor& t) -> std::uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        s.elements = tensor_elements(t);
        s.dtype = t.element_size() == 2 ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        lowered.parameters.push_back(s);
        return static_cast<std::uint32_t>(lowered.parameters.size() - 1);
    };

    const MatrixWeight& effective_lm_head =
        lm_head_override != nullptr ? *lm_head_override : weights.lm_head;
    const std::uint32_t embed_index = add_weight(weights.embed_tokens);
    const std::uint32_t lm_index = add_weight(effective_lm_head);
    const std::uint32_t fc_hidden_index = add_weight(mtp.fc_hidden);
    const std::uint32_t fc_embedding_index = add_weight(mtp.fc_embedding);

    const auto& lw = mtp.layer;
    const auto& ffn = weights.mtp_ffn;
    const std::uint32_t attn_q = add_weight(lw.attention.q_proj);
    const std::uint32_t attn_k = add_weight(lw.attention.k_proj);
    const std::uint32_t attn_v = add_weight(lw.attention.v_proj);
    const std::uint32_t attn_o = add_weight(lw.attention.o_proj);
    const std::uint32_t router = add_weight(ffn.router);
    const std::uint32_t shared_gate =
        ffn.shared_gate.rows != 0u ? add_weight(ffn.shared_gate) : UINT32_MAX;
    const std::uint32_t shared_gate_proj =
        ffn.shared_gate_proj.rows != 0u ? add_weight(ffn.shared_gate_proj) : UINT32_MAX;
    const std::uint32_t shared_up_proj =
        ffn.shared_up_proj.rows != 0u ? add_weight(ffn.shared_up_proj) : UINT32_MAX;
    const std::uint32_t shared_down_proj =
        ffn.shared_down_proj.rows != 0u ? add_weight(ffn.shared_down_proj) : UINT32_MAX;
    const std::uint32_t gate_experts = add_weight(ffn.gate_experts);
    const std::uint32_t up_experts = add_weight(ffn.up_experts);
    const std::uint32_t down_experts = add_weight(ffn.down_experts);

    const std::uint32_t attn_hyper_down =
        add_weight(lw.attn_hyper_connection.input_mix_down);
    const std::uint32_t attn_hyper_up =
        add_weight(lw.attn_hyper_connection.input_mix_up);
    const std::uint32_t attn_hyper_inject =
        add_weight(lw.attn_hyper_connection.block_inject);
    const std::uint32_t mlp_hyper_down =
        add_weight(lw.mlp_hyper_connection.input_mix_down);
    const std::uint32_t mlp_hyper_up = add_weight(lw.mlp_hyper_connection.input_mix_up);
    const std::uint32_t mlp_hyper_inject =
        add_weight(lw.mlp_hyper_connection.block_inject);
    const std::uint32_t mixer_down = add_weight(mtp.mixer.input_mix_down);
    const std::uint32_t mixer_up = add_weight(mtp.mixer.input_mix_up);

    const std::uint32_t p_enorm = reg_param(mtp.pre_fc_norm_embedding);
    const std::uint32_t p_hnorm = reg_param(mtp.pre_fc_norm_hidden);
    const std::uint32_t p_attn_norm = reg_param(lw.attn_hyper_connection.hc_norm);
    const std::uint32_t p_mlp_norm = reg_param(lw.mlp_hyper_connection.hc_norm);
    const std::uint32_t p_q_norm = reg_param(lw.attention.q_norm);
    const std::uint32_t p_k_norm = reg_param(lw.attention.k_norm);
    const std::uint32_t p_mixer_norm = reg_param(mtp.mixer.hc_norm);

    ::shelf::models::Emitter em{pg};
    const RT::RowwiseShapeKey hidden_key{hidden};
    const RT::RowwiseShapeKey stream_key{stream_width};

    RT::ValueId tokens = em.value(0, RT::ValueDType::I32);
    RT::ValueId hidden_in = em.value(stream_width);
    pg.external_inputs.push_back(tokens);
    pg.external_inputs.push_back(hidden_in);

    RT::ValueId embedded = em.value(hidden);
    {
        RT::EmbeddingLookupNode n;
        n.vocab_size = weights.embed_tokens.rows;
        n.hidden_size = hidden;
        n.weight_shape =
            RT::MatrixwiseShapeKey{weights.embed_tokens.rows, weights.embed_tokens.cols};
        n.weight_index = embed_index;
        em.emit(RT::PrimitiveNode{n}, {tokens}, {embedded});
        pg.nodes.back().debug_name = "mtp.embedding";
    }

    RT::RmsNormNode e_norm_node;
    e_norm_node.shape = hidden_key;
    e_norm_node.eps = eps;
    e_norm_node.group_size = hidden;
    e_norm_node.parameter_index = p_enorm;
    e_norm_node.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId e_norm = em.value(hidden);
    em.emit(RT::PrimitiveNode{e_norm_node}, {embedded}, {e_norm});
    pg.nodes.back().debug_name = "mtp.pre_fc_norm_embedding";

    RT::RmsNormNode h_norm_node;
    h_norm_node.shape = stream_key;
    h_norm_node.eps = eps;
    h_norm_node.group_size = hidden;
    h_norm_node.parameter_index = p_hnorm;
    h_norm_node.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId h_norm = em.value(stream_width);
    em.emit(RT::PrimitiveNode{h_norm_node}, {hidden_in}, {h_norm});
    pg.nodes.back().debug_name = "mtp.pre_fc_norm_hidden";

    RT::ValueId embedded_proj = em.linear(mtp.fc_embedding, fc_embedding_index, e_norm);
    pg.nodes.back().debug_name = "mtp.fc_embedding";

    RT::ValueId hyper{0};
    for (std::uint32_t stream = 0; stream < hc; ++stream) {
        RT::ValueId stream_view = em.value(hidden);
        pg.views.push_back(RT::PrimitiveValueView{stream_view, h_norm, stream * hidden,
                                                  hidden});
        RT::ValueId hidden_proj =
            em.linear(mtp.fc_hidden, fc_hidden_index, stream_view);
        pg.nodes.back().debug_name =
            "mtp.fc_hidden." + std::to_string(stream);
        RT::ValueId sum = em.value(hidden);
        em.emit(RT::PrimitiveNode{RT::ResidualAddNode{hidden_key}},
                {embedded_proj, hidden_proj}, {sum});
        pg.nodes.back().debug_name =
            "mtp.combine." + std::to_string(stream);
        if (stream == 0u) {
            hyper = sum;
        } else {
            RT::ValueId concatenated = em.value((stream + 1u) * hidden);
            RT::ConcatNode concat;
            concat.shape = RT::RowwiseShapeKey{(stream + 1u) * hidden};
            concat.input_shape_a = RT::RowwiseShapeKey{stream * hidden};
            concat.input_shape_b = hidden_key;
            em.emit(RT::PrimitiveNode{concat}, {hyper, sum}, {concatenated});
            pg.nodes.back().debug_name =
                "mtp.combine_concat." + std::to_string(stream);
            hyper = concatenated;
        }
    }

    Qwen4MoeLayerLowering layer;
    layer.is_gdn = false;
    layer.dense_attention = true;
    layer.hyper.hc = hc;
    layer.hyper.hidden = hidden;
    layer.hyper.lowrank = lowrank;
    layer.hyper.eps = eps;
    layer.hyper.norm_parameter_index = p_attn_norm;
    layer.mlp_hyper_norm_parameter_index = p_mlp_norm;

    layer.attn_hyper_weights.down = &lw.attn_hyper_connection.input_mix_down;
    layer.attn_hyper_weights.up = &lw.attn_hyper_connection.input_mix_up;
    layer.attn_hyper_weights.inject = &lw.attn_hyper_connection.block_inject;
    layer.attn_hyper_indices = {attn_hyper_down, attn_hyper_up, attn_hyper_inject};
    layer.mlp_hyper_weights.down = &lw.mlp_hyper_connection.input_mix_down;
    layer.mlp_hyper_weights.up = &lw.mlp_hyper_connection.input_mix_up;
    layer.mlp_hyper_weights.inject = &lw.mlp_hyper_connection.block_inject;
    layer.mlp_hyper_indices = {mlp_hyper_down, mlp_hyper_up, mlp_hyper_inject};

    layer.qsa_geometry.attention.query_heads = local_query_heads.value();
    layer.qsa_geometry.attention.kv_heads = local_kv_heads.value();
    layer.qsa_geometry.attention.head_dim = head_dim;
    layer.qsa_geometry.attention.rotary_dim = rotary_dim;
    layer.qsa_geometry.attention.rope_theta = rope_theta;
    layer.qsa_geometry.attention.rope_attention_factor = options.rope_attention_factor;
    layer.qsa_geometry.attention.eps = eps;
    layer.qsa_geometry.attention.tp_combine = tp_size > 1u;
    layer.qsa_weights.attention.q = &lw.attention.q_proj;
    layer.qsa_weights.attention.k = &lw.attention.k_proj;
    layer.qsa_weights.attention.v = &lw.attention.v_proj;
    layer.qsa_weights.attention.o = &lw.attention.o_proj;
    layer.qsa_indices.attention.w_q = attn_q;
    layer.qsa_indices.attention.w_k = attn_k;
    layer.qsa_indices.attention.w_v = attn_v;
    layer.qsa_indices.attention.w_o = attn_o;
    layer.qsa_indices.attention.p_q_norm = p_q_norm;
    layer.qsa_indices.attention.p_k_norm = p_k_norm;
    layer.qsa_indices.attention.state_index = 0u;

    const bool mtp_ep_folds_shared =
        options.ep_enabled && options.ep_size >= 2u && expert_tp_size == 1u;
    const bool mtp_shared_sharded = weights.mtp_ffn.shared_gate_proj.partition.has_value();
    const std::uint32_t mtp_shared_intermediate =
        mtp_shared_sharded ? weights.mtp_ffn.shared_gate_proj.rows : shared_intermediate;
    const bool mtp_owns_shared = qwen4_layer_owns_shared_expert(
        0u, mtp_shared_sharded, options.tp_rank, options.ep_enabled, options.ep_size,
        options.ep_rank, expert_tp_size);
    layer.moe_geometry = {
        global_experts,
        local_experts,
        expert_begin,
        top_k,
        hidden,
        local_intermediate,
        mtp_shared_intermediate,
        mtp_owns_shared ? 1.0f : 0.0f,
        1.0f,
        options.ep_enabled,
        axes_overlap,
        tp_size,
        expert_tp_size,
        mtp_ep_folds_shared,
    };
    layer.moe_weights = weights.mtp_ffn;
    layer.moe_indices = {router, shared_gate, shared_gate_proj, shared_up_proj,
                         shared_down_proj, gate_experts, up_experts, down_experts,
                         UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
                         {}, {}, {}, {}};

    // The drafter attention reads a sliding window of the draft KV: the mask marks the
    // attention sink and the recent window, and the drafter rewrites it every step. The
    // mask is an external input so the drafter owns the buffer.
    constexpr std::uint32_t kMtpMaskBlockTokens = 4u;
    const std::uint32_t mtp_mask_blocks =
        (options.max_context_tokens + kMtpMaskBlockTokens - 1u) / kMtpMaskBlockTokens;
    const std::uint32_t mtp_mask_bytes = ((mtp_mask_blocks + 7u) / 8u + 3u) & ~3u;
    const RT::ValueId mtp_mask = em.value(mtp_mask_bytes, RT::ValueDType::U8);
    pg.external_inputs.push_back(mtp_mask);
    layer.qsa_indices.attention.has_block_mask = true;
    layer.qsa_indices.attention.block_mask = mtp_mask;
    layer.qsa_indices.attention.block_size = kMtpMaskBlockTokens;

    auto block_output = emit_qwen4_moe_layer(em, layer, hyper, "mtp.block.");
    if (!block_output.ok()) return block_output.status();

    HyperConnectionSiteGeometry mixer_geometry;
    mixer_geometry.hc = hc;
    mixer_geometry.hidden = hidden;
    mixer_geometry.lowrank = lowrank;
    mixer_geometry.eps = eps;
    mixer_geometry.norm_parameter_index = p_mixer_norm;
    HyperConnectionSiteWeights mixer_weights;
    mixer_weights.down = &mtp.mixer.input_mix_down;
    mixer_weights.up = &mtp.mixer.input_mix_up;
    HyperConnectionSiteIndices mixer_indices{mixer_down, mixer_up, 0u};
    auto mixed = emit_hyper_connection_mix(em, mixer_geometry, mixer_weights,
                                           mixer_indices, block_output.value(), false,
                                           "mtp.mixer.");
    if (!mixed.ok()) return mixed.status();

    const std::uint32_t lm_tp_size =
        options.lm_head_tp_size != 0u ? options.lm_head_tp_size : tp_size;
    const std::uint32_t lm_tp_rank =
        options.lm_head_tp_size != 0u ? options.lm_head_tp_rank : options.tp_rank;
    const VocabParallelHead lm_parallel =
        vocab_parallel_head(effective_lm_head, lm_tp_size, lm_tp_rank, vocab);
    ::shelf::qwen_backbone::HybridHeadLowering head;
    head.hidden_features = hidden;
    head.eps = eps;
    head.final_norm_param = UINT32_MAX;
    head.apply_final_norm = false;
    head.lm_shape = RT::MatrixwiseShapeKey{effective_lm_head.rows, effective_lm_head.cols};
    head.lm_weight_index = lm_index;
    head.out_vocab = vocab;
    const ::shelf::qwen_backbone::HybridHeadOutput head_out =
        ::shelf::qwen_backbone::emit_hybrid_head(em, head, mixed.value().mixed, "mtp.head.");
    if (lm_parallel.sharded) {
        if (options.lm_head_ep_scope) {
            pg.nodes[head_out.logits_node_index].ep_combine = 1;
        } else {
            pg.nodes[head_out.logits_node_index].tp_combine = 1;
        }
        pg.nodes[head_out.logits_node_index].tp_combine_local_cols = effective_lm_head.rows;
        lowered.weights[lm_index].output_col_offset = lm_parallel.col_offset;
        lowered.weights[lm_index].output_col_total = vocab;
    }

    pg.external_outputs.push_back(block_output.value());

    Status status = RT::validate_primitive_graph(pg);
    if (!status.ok()) return status;
    return lowered;
}

}  // namespace qwen4
}  // namespace shelf
