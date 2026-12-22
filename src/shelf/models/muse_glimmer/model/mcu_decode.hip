#include <shelf/models/muse_glimmer/model/mcu_decode.h>

#include "mcu_worker_images.h"

#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/persistent_session.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/inference/state/swa_ring_kv_pool.h>
#include <shelf/kernels/optimized/sampling_limits.h>
#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>
#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace shelf::muse_glimmer {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
using ::shelf::execution::HostExecutionContext;

constexpr std::uint16_t kVarPreAttnNormQ4 = 0u;
constexpr std::uint16_t kVarGemm5Qkv = 1u;
constexpr std::uint16_t kVarGemm5Gate = 2u;
constexpr std::uint16_t kVarQkvRotAppendK5 = 3u;
constexpr std::uint16_t kVarQkvRotAppendK4 = 4u;
constexpr std::uint16_t kVarQkvRotAppendBf16 = 5u;
constexpr std::uint16_t kVarSparseProtK5 = 6u;
constexpr std::uint16_t kVarSparseProtK4 = 7u;
constexpr std::uint16_t kVarSparseProtBf16 = 8u;
constexpr std::uint16_t kVarSparseScore = 9u;
constexpr std::uint16_t kVarSparseSelect = 10u;
constexpr std::uint16_t kVarAttnSplitK5 = 11u;
constexpr std::uint16_t kVarAttnSplitK4 = 12u;
constexpr std::uint16_t kVarAttnSplitBf16 = 13u;
constexpr std::uint16_t kVarAttnReduceGateQ = 14u;
constexpr std::uint16_t kVarGemm5O = 15u;
constexpr std::uint16_t kVarPostAttnResPreFfNormQ2 = 16u;
constexpr std::uint16_t kVarGemm4MlpGu = 17u;
constexpr std::uint16_t kVarSwigluQuant = 18u;
constexpr std::uint16_t kVarGemm4MlpDown = 19u;
constexpr std::uint16_t kVarPostFfTapNextPreAttn = 20u;
constexpr std::uint16_t kVarTailLmHead6 = 21u;
constexpr std::uint16_t kVarTailHsFwd = 22u;
constexpr std::uint16_t kVarTailHsPick = 23u;
constexpr std::uint16_t kVarTailHsRefine6 = 24u;
constexpr std::uint16_t kVarTailSampleStochHs = 25u;
constexpr std::uint16_t kVarTailSampleStochFull = 26u;
constexpr std::uint16_t kVarTailSampleRewind = 27u;
constexpr std::uint32_t kMcuVariantCount = 28u;

bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "ON") == 0 || std::strcmp(v, "on") == 0;
}

bool build_layer_descs(
    const DirectModelState& st,
    const runtime::WeightSlot* weights,
    const runtime::StaticParameterSlot* params,
    std::vector<MuseGlimmerLayerDesc>& descs) {
    if (st.layers.empty() || st.layers.size() > kMuseMcuMaxLayers ||
        weights == nullptr || params == nullptr) {
        return false;
    }
    descs.resize(st.layers.size());
    for (std::size_t i = 0u; i < st.layers.size(); ++i) {
        const auto& l = st.layers[i];
        auto& d = descs[i];
        const std::uint32_t widx[kMuseProjCount] = {
            l.q_proj, l.k_proj, l.v_proj, l.attn_gate_proj,
            l.o_proj, l.mlp_gate_proj, l.mlp_up_proj, l.mlp_down_proj};
        for (std::uint32_t p = 0u; p < kMuseProjCount; ++p) {
            const auto& ws = weights[widx[p]];
            if (ws.format != quantization::WeightFormat::Exl3Mul24 ||
                ws.payload.exl3.codes == nullptr ||
                ws.payload.exl3.suh == nullptr ||
                ws.payload.exl3.svh == nullptr ||
                ws.payload.exl3.half_rate ||
                ws.payload.exl3.rate_blocks != nullptr ||
                (ws.payload.exl3.ka != 4u && ws.payload.exl3.ka != 5u)) {
                return false;
            }
            d.trellis[p] = static_cast<const std::uint16_t*>(ws.payload.exl3.codes);
            d.suh[p] = static_cast<const std::uint16_t*>(ws.payload.exl3.suh);
            d.svh[p] = static_cast<const std::uint16_t*>(ws.payload.exl3.svh);
            d.bits[p] = ws.payload.exl3.ka;
        }
        d.splits[kMuseQ] = kMuseMcuQkvSplits;
        d.splits[kMuseK] = kMuseMcuQkvSplits;
        d.splits[kMuseV] = kMuseMcuQkvSplits;
        d.splits[kMuseAttnGate] = kMuseMcuGateSplits;
        d.splits[kMuseO] = kMuseMcuOSplits;
        d.splits[kMuseMlpGate] = kMuseMcuMlpGuSplits;
        d.splits[kMuseMlpUp] = kMuseMcuMlpGuSplits;
        d.splits[kMuseMlpDown] = kMuseMcuMlpDownSplits;
        d.input_layernorm = static_cast<const bf16_t*>(params[l.input_layernorm].device_ptr);
        d.post_attention_layernorm = static_cast<const bf16_t*>(params[l.post_attention_layernorm].device_ptr);
        d.pre_feedforward_layernorm = static_cast<const bf16_t*>(params[l.pre_feedforward_layernorm].device_ptr);
        d.post_feedforward_layernorm = static_cast<const bf16_t*>(params[l.post_feedforward_layernorm].device_ptr);
        if (d.input_layernorm == nullptr || d.post_attention_layernorm == nullptr ||
            d.pre_feedforward_layernorm == nullptr || d.post_feedforward_layernorm == nullptr) {
            return false;
        }
        d.sliding_window = l.sliding_window;
        d.rope_table_index = l.rope_table_index;
        d.apply_rope = l.apply_rope ? 1u : 0u;
        d.global_layer_index = l.global_layer_index;
        d.swa_layer_index = st.uses_swa_ring ? l.swa_layer_index : UINT32_MAX;
        d.kv_layer_index = st.uses_swa_ring
            ? (l.swa_layer_index != UINT32_MAX ? l.swa_layer_index : l.global_layer_index)
            : static_cast<std::uint32_t>(i);
    }
    return true;
}

bool mcu_outputs_eligible(
    const HostExecutionContext& ctx,
    std::uint32_t vocab_size,
    bool& is_stochastic,
    bool& stoch_screen_ok) noexcept {
    is_stochastic = false;
    stoch_screen_ok = false;
    if (ctx.staged_requests == nullptr || ctx.staged_request_count != 1u ||
        ctx.actual_outputs == 0u || ctx.actual_outputs > kMuseMcuMaxRows ||
        ctx.has_presence_penalty ||
        ::shelf::runtime::logit_bias_applies_to_vocab(vocab_size) ||
        ::shelf::runtime::ja_langmix_guard_enabled()) {
        return false;
    }
    const auto& req = ctx.staged_requests[0];
    if (req.output_count != ctx.actual_outputs) return false;
    const auto& sp = req.sampling;
    if (sp.token_bitmask != nullptr || sp.reserved[1] != 0u) return false;
    if (sp.mode == 1u && sp.temperature == 0.0f && ctx.actual_stochastic_outputs == 0u) {
        return true;
    }
    if (sp.mode == 2u && ctx.output_sampling_params != nullptr &&
        std::isfinite(sp.temperature) && sp.temperature > 0.0f &&
        std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p <= 1.0f &&
        std::isfinite(sp.min_p) && sp.min_p >= 0.0f && sp.min_p <= 1.0f) {
        is_stochastic = true;
        stoch_screen_ok =
            ((sp.reserved[0] &
              (::shelf::kernel::kSamplingTopKPathFlag | ::shelf::kernel::kSamplingPreFilterGumbelFlag)) != 0u) &&
            sp.top_k >= 1u && sp.top_k <= 64u;
        return true;
    }
    return false;
}

enum class NodeGridKind : std::uint8_t {
    Fixed = 0,
    Rows = 1,
    Rows4 = 2,
    Rows20 = 3,
    QkvAppend = 4,
    SparseProt = 5,
    AttnSplit = 6,
    TailLm = 7,
    SparseAux = 8,
    MlpGu = 9,
    TailHsFwd = 10,
    TailHsPick = 11,
    TailHsRefine = 12,
    TailStoch = 13,
};

struct McuNodeMeta {
    std::uint16_t pc = 0u;
    std::uint16_t layer_idx = 0xFFFFu;
    NodeGridKind kind = NodeGridKind::Fixed;
};

}

struct MuseGlimmerMcuSession::Impl {
    int device = -1;
    bool initialized = false;
    std::uint32_t layer_count = 0u;
    std::uint32_t plan_node_count = 0u;
    std::uint32_t last_rows = 0u;
    std::uint32_t last_kv_kind = 0xFFFFFFFFu;
    std::uint32_t last_lm_groups = 0u;
    std::uint32_t last_hs_max_unique = 0u;
    bool last_run_lm = false;
    bool last_use_hs = false;
    bool last_stoch = false;
    bool last_sparse_enabled = false;
    bool bindings_valid = false;

    mcu::GpuMcuPersistentSession session;
    mcu::GpuMcuAqlCodeObject mod;
    std::array<mcu::GpuAqlKernelMetadata, kMcuVariantCount> km{};

    MuseMcuDynamicArgs* host_dyn = nullptr;
    MuseMcuDynamicArgs* dev_dyn = nullptr;
    MuseMcuLayerNodeArgs* dev_layer_args = nullptr;
    MuseMcuWorkspace* dev_workspace = nullptr;
    MuseGlimmerLayerDesc* dev_layers = nullptr;
    std::uint32_t* dev_error_word = nullptr;
    MuseMcuControlState* host_ctrl = nullptr;
    MuseMcuControlState* dev_ctrl = nullptr;

    std::vector<mcu::McuRuntimeNodeBinding> base_bindings;
    std::vector<McuNodeMeta> node_meta;

    Status init(
        int dev,
        const DirectModelState& st,
        const std::vector<MuseGlimmerLayerDesc>& host_layers) {
        if (initialized) return Status::make_ok();
        device = dev;
        bindings_valid = false;

        const mcu::GpuMcuWorkerImage img = gpu_mcu_muse_glimmer_image();
        constexpr std::array<const char*, 1> init_syms{kMuseMcuSymPreAttnNormQ4};
        const std::array<mcu::GpuMcuCoopImageRequirement, 1> coop_reqs{
            mcu::GpuMcuCoopImageRequirement{img, init_syms},
        };
        if (const Status s = session.init_substrate(dev, coop_reqs, 1u); !s.ok()) {
            (void)shutdown();
            return s;
        }
        auto& queue = session.queue();

        auto mod_res = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, kMuseMcuSymPreAttnNormQ4);
        if (!mod_res.ok()) {
            (void)shutdown();
            return mod_res.status();
        }
        mod = mod_res.release();
        km[kVarPreAttnNormQ4] = mod.metadata();

        const std::array<std::pair<std::uint16_t, const char*>, kMcuVariantCount - 1u> syms{{
            {kVarGemm5Qkv, kMuseMcuSymGemm5Qkv},
            {kVarGemm5Gate, kMuseMcuSymGemm5Gate},
            {kVarQkvRotAppendK5, kMuseMcuSymQkvRotAppendK5},
            {kVarQkvRotAppendK4, kMuseMcuSymQkvRotAppendK4},
            {kVarQkvRotAppendBf16, kMuseMcuSymQkvRotAppendBf16},
            {kVarSparseProtK5, kMuseMcuSymSparseProtK5},
            {kVarSparseProtK4, kMuseMcuSymSparseProtK4},
            {kVarSparseProtBf16, kMuseMcuSymSparseProtBf16},
            {kVarSparseScore, kMuseMcuSymSparseScore},
            {kVarSparseSelect, kMuseMcuSymSparseSelect},
            {kVarAttnSplitK5, kMuseMcuSymAttnSplitK5},
            {kVarAttnSplitK4, kMuseMcuSymAttnSplitK4},
            {kVarAttnSplitBf16, kMuseMcuSymAttnSplitBf16},
            {kVarAttnReduceGateQ, kMuseMcuSymAttnReduceGateQ},
            {kVarGemm5O, kMuseMcuSymGemm5O},
            {kVarPostAttnResPreFfNormQ2, kMuseMcuSymPostAttnResPreFfNormQ2},
            {kVarGemm4MlpGu, kMuseMcuSymGemm4MlpGu},
            {kVarSwigluQuant, kMuseMcuSymSwigluQuant},
            {kVarGemm4MlpDown, kMuseMcuSymGemm4MlpDown},
            {kVarPostFfTapNextPreAttn, kMuseMcuSymPostFfTapNextPreAttn},
            {kVarTailLmHead6, kMuseMcuSymTailLmHead6},
            {kVarTailHsFwd, kMuseMcuSymTailHsFwd},
            {kVarTailHsPick, kMuseMcuSymTailHsPick},
            {kVarTailHsRefine6, kMuseMcuSymTailHsRefine6},
            {kVarTailSampleStochHs, kMuseMcuSymTailSampleStochHs},
            {kVarTailSampleStochFull, kMuseMcuSymTailSampleStochFull},
            {kVarTailSampleRewind, kMuseMcuSymTailSampleRewind},
        }};
        for (const auto& [vid, sym] : syms) {
            auto r = mod.resolve_symbol(queue, sym);
            if (!r.ok()) {
                (void)shutdown();
                return r.status();
            }
            km[vid] = r.value();
        }

        layer_count = static_cast<std::uint32_t>(host_layers.size());
        const std::size_t layers_bytes = host_layers.size() * sizeof(MuseGlimmerLayerDesc);
        const std::size_t largs_bytes = host_layers.size() * sizeof(MuseMcuLayerNodeArgs);
        hipError_t alloc_err = hipSuccess;
        if ((alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_dyn), sizeof(MuseMcuDynamicArgs),
                                       hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_dyn), host_dyn, 0u)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_layer_args), largs_bytes)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_workspace), sizeof(MuseMcuWorkspace))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_layers), layers_bytes)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_error_word), sizeof(std::uint32_t))) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_ctrl), sizeof(MuseMcuControlState),
                                       hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_ctrl), host_ctrl, 0u)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(muse_glimmer mcu)", hipGetErrorString(alloc_err),
                                     __FILE__, __LINE__);
        }

        std::vector<MuseMcuLayerNodeArgs> h_largs(layer_count);
        for (std::uint32_t l = 0u; l < layer_count; ++l) {
            h_largs[l].dyn = dev_dyn;
            h_largs[l].layer_idx = l;
            h_largs[l].tap_slot = 0xFFFFFFFFu;
            for (std::size_t tp = 0u; tp < st.hidden_taps.size(); ++tp) {
                if (st.hidden_taps[tp] == l) {
                    h_largs[l].tap_slot = static_cast<std::uint32_t>(tp);
                    break;
                }
            }
        }

        hipStream_t init_stream = session.copy_stream();
        if (hipMemsetAsync(dev_workspace, 0, sizeof(MuseMcuWorkspace), init_stream) != hipSuccess ||
            hipMemsetAsync(dev_error_word, 0, sizeof(std::uint32_t), init_stream) != hipSuccess ||
            hipMemcpyAsync(dev_layers, host_layers.data(), layers_bytes, hipMemcpyHostToDevice, init_stream) != hipSuccess ||
            hipMemcpyAsync(dev_layer_args, h_largs.data(), largs_bytes, hipMemcpyHostToDevice, init_stream) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("muse_glimmer mcu init upload", "memcpy/memset failed",
                                     __FILE__, __LINE__);
        }
        if (const Status wst = session.wait_stream(init_stream, 10000u); !wst.ok()) {
            (void)shutdown();
            return wst;
        }

        *host_ctrl = MuseMcuControlState{};

        const std::uint32_t ptr_dyn_idx = layer_count;
        const std::uint32_t ptr_rewind_idx = layer_count + 1u;
        const std::uint32_t total_ptrs = layer_count + 2u;

        std::vector<mcu::McuPtrArg> h_ptrs(total_ptrs);
        for (std::uint32_t l = 0u; l < layer_count; ++l) {
            h_ptrs[l].ptr = reinterpret_cast<std::uint64_t>(dev_layer_args + l);
        }
        h_ptrs[ptr_dyn_idx].ptr = reinterpret_cast<std::uint64_t>(dev_dyn);
        h_ptrs[ptr_rewind_idx].ptr = reinterpret_cast<std::uint64_t>(&dev_workspace->rewind_flag);

        const std::uint32_t kHwBar = mcu::kMcuNodeDispatch;
        const std::uint32_t kHwBarChainSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
        const std::uint32_t kChain = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        const std::uint32_t kChainLane1 =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeChainLane1;

        std::vector<mcu::McuPlanNode> h_plan;
        std::vector<std::int32_t> h_src_idx;
        base_bindings.clear();
        node_meta.clear();

        auto push_node = [&](std::uint16_t var_id, std::uint32_t flags, std::int32_t ptr_idx,
                             std::uint32_t wgx, NodeGridKind kind,
                             std::uint16_t layer_tag = 0xFFFFu) -> std::uint16_t {
            const std::uint16_t pc = static_cast<std::uint16_t>(h_plan.size());
            mcu::McuPlanNode n{};
            n.variant_id = var_id;
            n.completion_slot = 0u;
            n.flags = flags;
            n.next = static_cast<std::uint16_t>(pc + 1u);
            h_plan.push_back(n);
            h_src_idx.push_back(ptr_idx);
            mcu::McuRuntimeNodeBinding b{};
            b.enabled = 1u;
            b.variant_id = var_id;
            b.variant_override = 0xFFFFFFFFu;
            b.workgroup_count_x = wgx;
            b.workgroup_count_y = 1u;
            b.workgroup_count_z = 1u;
            base_bindings.push_back(b);
            if (kind != NodeGridKind::Fixed) {
                node_meta.push_back(McuNodeMeta{pc, layer_tag, kind});
            }
            return pc;
        };

        for (std::uint32_t l = 0u; l < layer_count; ++l) {
            const auto& ld = host_layers[l];
            const std::int32_t lptr = static_cast<std::int32_t>(l);
            const bool is_global = (ld.sliding_window == 0u);

            if (l == 0u) {
                push_node(kVarPreAttnNormQ4, kHwBar, lptr, 1u, NodeGridKind::Rows);
            }
            push_node(kVarGemm5Qkv, kHwBarChainSig, lptr, 72u * kMuseMcuQkvSplits, NodeGridKind::Fixed);
            push_node(kVarGemm5Gate, kChainLane1, lptr, 64u * kMuseMcuGateSplits, NodeGridKind::Fixed);
            push_node(kVarQkvRotAppendK5, kChain, lptr, 1u, NodeGridKind::QkvAppend);
            if (is_global) {
                push_node(kVarSparseProtK5, kChain, lptr, 2u * 2u * kMuseMcuAttnSplits, NodeGridKind::SparseProt);
                push_node(kVarSparseScore, kChain, lptr, 2u * 2u * kMuseMcuAttnSplits, NodeGridKind::SparseAux);
                push_node(kVarSparseSelect, kChain, lptr, kMuseMcuKvHeads, NodeGridKind::SparseAux);
            }
            push_node(kVarAttnSplitK5, kChain, lptr, 2u * 2u * kMuseMcuAttnSplits, NodeGridKind::AttnSplit);
            push_node(kVarAttnReduceGateQ, kHwBar, lptr, 4u, NodeGridKind::Rows4);
            push_node(kVarGemm5O, kHwBarChainSig, lptr, 104u * kMuseMcuOSplits, NodeGridKind::Fixed);
            push_node(kVarPostAttnResPreFfNormQ2, kChain, lptr, 1u, NodeGridKind::Rows);
            push_node(kVarGemm4MlpGu, kHwBar, lptr, 624u * kMuseMcuMlpGuSplits, NodeGridKind::MlpGu);
            push_node(kVarSwigluQuant, kHwBar, lptr, 20u, NodeGridKind::Rows20);
            push_node(kVarGemm4MlpDown, kHwBarChainSig, lptr, 104u * kMuseMcuMlpDownSplits, NodeGridKind::Fixed);
            push_node(kVarPostFfTapNextPreAttn, kChain, lptr, 1u, NodeGridKind::Rows);
        }

        push_node(kVarTailLmHead6, kHwBar,
                  static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailLm);
        push_node(kVarTailHsFwd, kHwBarChainSig,
                  static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailHsFwd);
        push_node(kVarTailHsPick, kChain,
                  static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailHsPick);
        push_node(kVarTailHsRefine6, kHwBar,
                  static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailHsRefine);
        push_node(kVarTailSampleStochHs, kHwBar,
                  static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailStoch);
        push_node(kVarTailSampleRewind, kHwBarChainSig, static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::Fixed);
        push_node(0u, mcu::kMcuNodeWaitChain, -1, 1u, NodeGridKind::Fixed);
        const std::uint16_t rewind_branch_pc = push_node(
            0u, mcu::kMcuNodeMtpLoopBranch, static_cast<std::int32_t>(ptr_rewind_idx), 1u,
            NodeGridKind::Fixed);
        const std::uint16_t end_pc = push_node(0u, mcu::kMcuNodeEnd, -1, 1u, NodeGridKind::Fixed);
        h_plan[rewind_branch_pc].variant_id = 0u;
        h_plan[rewind_branch_pc].next = end_pc;
        h_plan[end_pc].next = mcu::kMcuNoNext;

        plan_node_count = static_cast<std::uint32_t>(h_plan.size());

        mcu::GpuMcuSessionTableSpec tspec{};
        tspec.plan_nodes = plan_node_count;
        tspec.variant_count = kMcuVariantCount;
        tspec.ptr_slots = total_ptrs;
        tspec.kernarg_slots = std::max(1024u, plan_node_count + 128u);
        tspec.kernarg_slot_stride = 512u;
        tspec.completion_count = 4u;
        if (const Status s = session.allocate_tables(tspec); !s.ok()) {
            (void)shutdown();
            return s;
        }

        std::vector<mcu::McuKernargSourceDesc> h_srcs(plan_node_count);
        for (std::uint32_t pc = 0u; pc < plan_node_count; ++pc) {
            if (h_src_idx[pc] >= 0) {
                h_srcs[pc] = mcu::McuKernargSourceDesc{
                    reinterpret_cast<std::uint64_t>(session.ptr_args() + h_src_idx[pc]),
                    sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
            }
        }

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kMcuVariantCount> h_vars{};
        auto set_var = [&](std::uint16_t vid, std::uint32_t wg_x, std::uint32_t grid_x) {
            h_vars[vid] = mcu::make_kernel_variant(vid, km[vid], 0u, wg_x, grid_x, wp);
        };
        set_var(kVarPreAttnNormQ4, 512u, 1u);
        set_var(kVarGemm5Qkv, 128u, 72u * kMuseMcuQkvSplits);
        set_var(kVarGemm5Gate, 128u, 64u * kMuseMcuGateSplits);
        set_var(kVarQkvRotAppendK5, 256u, 1u);
        set_var(kVarQkvRotAppendK4, 256u, 1u);
        set_var(kVarQkvRotAppendBf16, 256u, 1u);
        set_var(kVarSparseProtK5, 256u, 2u * 2u * kMuseMcuAttnSplits);
        set_var(kVarSparseProtK4, 256u, 2u * 2u * kMuseMcuAttnSplits);
        set_var(kVarSparseProtBf16, 256u, 2u * 2u * kMuseMcuAttnSplits);
        set_var(kVarSparseScore, 256u, 2u * 2u * kMuseMcuAttnSplits);
        set_var(kVarSparseSelect, 256u, kMuseMcuKvHeads);
        set_var(kVarAttnSplitK5, 256u, 2u * 2u * kMuseMcuAttnSplits);
        set_var(kVarAttnSplitK4, 256u, 2u * 2u * kMuseMcuAttnSplits);
        set_var(kVarAttnSplitBf16, 256u, 2u * 2u * kMuseMcuAttnSplits);
        set_var(kVarAttnReduceGateQ, 256u, 4u);
        set_var(kVarGemm5O, 128u, 104u * kMuseMcuOSplits);
        set_var(kVarPostAttnResPreFfNormQ2, 512u, 1u);
        set_var(kVarGemm4MlpGu, 128u, 624u * kMuseMcuMlpGuSplits);
        set_var(kVarSwigluQuant, 256u, 20u);
        set_var(kVarGemm4MlpDown, 128u, 104u * kMuseMcuMlpDownSplits);
        set_var(kVarPostFfTapNextPreAttn, 512u, 1u);
        set_var(kVarTailLmHead6, 256u, 1u);
        set_var(kVarTailHsFwd, 256u, 1u);
        set_var(kVarTailHsPick, 256u, 1u);
        set_var(kVarTailHsRefine6, 256u, 1u);
        set_var(kVarTailSampleStochHs, 256u, 1u);
        set_var(kVarTailSampleStochFull, 256u, 1u);
        set_var(kVarTailSampleRewind, 256u, 1u);

        std::array<mcu::GpuMcuRetainedPacket, kMcuVariantCount> h_ret{};
        for (std::uint32_t i = 0u; i < kMcuVariantCount; ++i) h_ret[i] = h_vars[i].packet;

        if (const Status s = session.upload_tables(
                h_ptrs.data(), h_ptrs.size(),
                h_plan.data(), h_plan.size(),
                h_vars.data(), h_vars.size(),
                h_ret.data(), h_ret.size(),
                h_srcs.data(), h_srcs.size(),
                base_bindings.data(), base_bindings.size());
            !s.ok()) {
            (void)shutdown();
            return s;
        }

        mcu::GpuMcuSessionFsmSpec fspec{};
        fspec.plan_id = 0x4d53504cu;
        fspec.variant_count = kMcuVariantCount;
        fspec.lds_budget_bytes = std::max<std::uint32_t>(
            mcu::kGpuMcuDefaultFsmDynamicLdsBytes, kMcuVariantCount * 64u + 512u);
        fspec.chain_max_rows = 32u;
        fspec.queue_ahead_depth = 32u;
        fspec.doorbell_batch = 8u;
        if (const Status s = session.create_and_configure_fsm(fspec); !s.ok()) {
            (void)shutdown();
            return s;
        }
        if (const Status s = session.ensure_started(session.copy_stream()); !s.ok()) {
            (void)shutdown();
            return s;
        }
        initialized = true;
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        initialized = false;
        note(session.stop_and_drain_for_shutdown());
        if (!session.safe_to_free()) return first;

        auto free_dev = [&](auto*& p) {
            if (p != nullptr) {
                if (hipFree(p) != hipSuccess) {
                    note(Status::hip_error("hipFree(muse_glimmer mcu)", "free failed",
                                           __FILE__, __LINE__));
                }
                p = nullptr;
            }
        };
        if (host_dyn != nullptr) {
            if (hipHostFree(host_dyn) != hipSuccess) {
                note(Status::hip_error("hipHostFree(muse_glimmer mcu dyn)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_dyn = nullptr;
            dev_dyn = nullptr;
        }
        free_dev(dev_layer_args);
        free_dev(dev_workspace);
        free_dev(dev_layers);
        free_dev(dev_error_word);
        if (host_ctrl != nullptr) {
            if (hipHostFree(host_ctrl) != hipSuccess) {
                note(Status::hip_error("hipHostFree(muse_glimmer mcu ctrl)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_ctrl = nullptr;
            dev_ctrl = nullptr;
        }
        note(mod.shutdown());
        note(session.release_resources());
        device = -1;
        layer_count = 0u;
        plan_node_count = 0u;
        bindings_valid = false;
        return first;
    }

    ~Impl() noexcept { (void)shutdown(); }
};

MuseGlimmerMcuSession::MuseGlimmerMcuSession() : impl(std::make_unique<Impl>()) {}

MuseGlimmerMcuSession::~MuseGlimmerMcuSession() noexcept {
    (void)shutdown();
}

Status MuseGlimmerMcuSession::shutdown() noexcept {
    if (!impl) return Status::make_ok();
    return impl->shutdown();
}

bool muse_glimmer_mcu_env_enabled() noexcept {
    return parse_env_bool("SHELF_MUSE_GLIMMER_MCU", true);
}

bool muse_glimmer_mcu_context_eligible(
    std::uint32_t rows,
    std::uint32_t max_visible_tokens,
    bool sparse_enabled) noexcept {
    if (rows == 0u || rows > kMuseMcuMaxRows) return false;
    if (rows > 1u) {
        return max_visible_tokens <= kMuseMcuVerifyMaxVisible;
    }
    return max_visible_tokens <= kMuseMcuDecodeShortMaxVisible ||
           (sparse_enabled && max_visible_tokens >= kMuseMcuDecodeSparseMinVisible);
}

Status try_muse_glimmer_mcu(
    const DirectModelState& st,
    const std::int32_t* token_ids,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    bf16_t* selected_out,
    float* logits_out,
    std::int32_t* sampled_out,
    HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed,
    bool& tail_completed) {
    executed = false;
    tail_completed = false;
    if (!muse_glimmer_mcu_env_enabled()) return Status::make_ok();

    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    const bool capturing =
        ctx.capturing_graph ||
        (hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
         cap_st != hipStreamCaptureStatusNone);
    if (capturing) return Status::make_ok();

    auto pause_if_running = [&]() noexcept -> Status {
        auto* rt_ptr = st.mcu_session.impl.get();
        if (rt_ptr != nullptr && rt_ptr->initialized) {
            return rt_ptr->session.stop_resident();
        }
        return Status::make_ok();
    };

    const MuseGlimmerSparseConfig scfg = read_sparse_config_from_env();
    const bool sparse_nodes_on = scfg.enabled && st.sparse_state.initialized();

    if (!muse_glimmer_mcu_context_eligible(
            ctx.actual_rows, ctx.spec.max_visible_tokens, sparse_nodes_on) ||
        ctx.num_requests != 1u ||
        (ctx.role != runtime::ExecutionRole::Decode && ctx.role != runtime::ExecutionRole::Verify) ||
        ctx.num_prefill_requests != 0u || ctx.mm_embed_count != 0u ||
        ctx.tp_active || ctx.value_trace || ctx.layer_override_count != 0u ||
        ctx.prefix_capture_count != 0u || ctx.mrope_pos_3d != nullptr ||
        st.hidden_taps.size() > kMuseMcuMaxTaps ||
        st.hidden_size != kMuseMcuHidden || st.q_features != kMuseMcuQuery ||
        st.kv_features != kMuseMcuKv || st.intermediate_size != kMuseMcuInter ||
        st.head_dim != kMuseMcuHeadDim || st.layers.empty() ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr ||
        ctx.row_positions == nullptr || ctx.row_sequence_slots == nullptr ||
        ctx.model_state.block_table.block_tables == nullptr) {
        return pause_if_running();
    }

    const std::uint32_t kv_dtype = ctx.model_state.kv_dtype;
    const bool is_rotg4 = kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::ROTG4);
    const bool is_bf16 = kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16);
    if (!is_rotg4 && !is_bf16) return Status::make_ok();

    std::uint32_t kv_kind = 0u;
    if (is_rotg4) {
        if (ctx.model_state.kv_rotg4.k_pool == nullptr ||
            ctx.model_state.kv_rotg4.v_pool == nullptr ||
            ctx.model_state.kv_rotg4.page_tokens != 16u ||
            ctx.model_state.kv_rotg4.kv_heads != kMuseMcuKvHeads ||
            ctx.model_state.kv_rotg4.head_dim != kMuseMcuHeadDim) {
            return Status::make_ok();
        }
        if (ctx.model_state.kv_rotg4.format.k_bits == 5u) kv_kind = 0u;
        else if (ctx.model_state.kv_rotg4.format.k_bits == 4u) kv_kind = 1u;
        else return Status::make_ok();
    } else {
        if (ctx.model_state.kv_bf16.k_pool == nullptr ||
            ctx.model_state.kv_bf16.v_pool == nullptr ||
            ctx.model_state.kv_bf16.page_tokens != 16u ||
            ctx.model_state.kv_bf16.kv_heads != kMuseMcuKvHeads ||
            ctx.model_state.kv_bf16.head_dim != kMuseMcuHeadDim) {
            return Status::make_ok();
        }
        kv_kind = 2u;
    }

    const auto* swa_view = st.uses_swa_ring
        ? ctx.model_state.state_table.device_view_as<state::SwaRingKvPoolDeviceView>(
              state::kStateIdSwaRing)
        : nullptr;
    if (st.uses_swa_ring) {
        if (swa_view == nullptr || swa_view->ring_pages == 0u ||
            swa_view->num_swa_layers < st.num_swa_layers) {
            return Status::make_ok();
        }
        if (is_rotg4) {
            if (swa_view->kv_rotg4.k_pool == nullptr ||
                swa_view->kv_rotg4.v_pool == nullptr ||
                swa_view->kv_rotg4.page_tokens != 16u ||
                swa_view->kv_rotg4.kv_heads != kMuseMcuKvHeads ||
                swa_view->kv_rotg4.head_dim != kMuseMcuHeadDim ||
                swa_view->kv_rotg4.format.k_bits != ctx.model_state.kv_rotg4.format.k_bits) {
                return Status::make_ok();
            }
        } else {
            if (swa_view->kv_bf16.k_pool == nullptr ||
                swa_view->kv_bf16.v_pool == nullptr ||
                swa_view->kv_bf16.page_tokens != 16u ||
                swa_view->kv_bf16.kv_heads != kMuseMcuKvHeads ||
                swa_view->kv_bf16.head_dim != kMuseMcuHeadDim) {
                return Status::make_ok();
            }
        }
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return Status::make_ok();

    auto* rt = st.mcu_session.impl.get();
    if (!rt->initialized || rt->device != device) {
        std::vector<MuseGlimmerLayerDesc> descs;
        if (!build_layer_descs(st, ctx.weights, ctx.host_parameters, descs)) {
            return Status::make_ok();
        }
        if (rt->initialized) (void)rt->shutdown();
        Status ist = rt->init(device, st, descs);
        if (!ist.ok()) return ist;
    }

    const auto& lmw = ctx.weights[st.lm_head_weight];
    const auto* final_norm =
        static_cast<const bf16_t*>(ctx.host_parameters[st.final_norm_param].device_ptr);
    const std::uint32_t lm_groups = st.lm_head_rows >> 7u;
    bool is_stochastic = false;
    bool stoch_screen_ok = false;
    const bool outputs_ok = mcu_outputs_eligible(ctx, st.vocab_size, is_stochastic, stoch_screen_ok);
    const bool can_run_lm =
        outputs_ok &&
        ctx.actual_outputs == ctx.actual_rows &&
        final_norm != nullptr &&
        lmw.format == quantization::WeightFormat::Exl3Mul24 &&
        lmw.payload.exl3.codes != nullptr &&
        lmw.payload.exl3.suh != nullptr &&
        lmw.payload.exl3.svh != nullptr &&
        !lmw.payload.exl3.half_rate &&
        lmw.payload.exl3.rate_blocks == nullptr &&
        (lmw.payload.exl3.ka == 4u || lmw.payload.exl3.ka == 5u || lmw.payload.exl3.ka == 6u) &&
        (st.lm_head_rows % 128u) == 0u &&
        lm_groups > 0u && lm_groups <= kMuseMcuLmMaxGroups &&
        selected_out != nullptr && logits_out != nullptr && sampled_out != nullptr;

    const bool use_head_screen =
        can_run_lm &&
        (!is_stochastic || stoch_screen_ok) &&
        lmw.payload.exl3.ka == 6u &&
        ctx.head_screen_codes != nullptr &&
        ctx.head_screen_scales != nullptr &&
        ctx.head_screen_source == lmw.payload.exl3.codes &&
        ctx.head_screen_mode == kernel::HeadScreenMode::Bit3 &&
        ctx.head_screen_hot > 0u;
    const std::uint32_t rows = ctx.actual_rows;
    const std::uint32_t hs_hot = use_head_screen
        ? std::min(std::min(ctx.head_screen_hot, lm_groups), kMuseMcuHsMaxUnique / std::max(rows, 1u))
        : 0u;
    const std::uint32_t hs_max_unique = use_head_screen
        ? std::min(std::min(rows * hs_hot, lm_groups), kMuseMcuHsMaxUnique)
        : 0u;

    const auto& embw = ctx.weights[st.embed_weight];
    const bool embed_bf16_ok =
        embw.format == quantization::WeightFormat::Bf16 &&
        embw.payload.bf16.data != nullptr &&
        embw.cols == kMuseMcuHidden && embw.rows > 0u;
    const bool embed_i8_ok =
        embw.format == quantization::WeightFormat::Int8W32 &&
        embw.payload.block.codes != nullptr &&
        embw.payload.block.scales != nullptr &&
        embw.cols == kMuseMcuHidden && embw.k_padded == kMuseMcuHidden && embw.rows > 0u;
    const bool use_fused_embed = (token_ids != nullptr) && (embed_bf16_ok || embed_i8_ok);
    if (!use_fused_embed && input_hidden == nullptr) return Status::make_ok();

    MuseMcuDynamicArgs dyn{};
    dyn.workspace = rt->dev_workspace;
    dyn.token_ids = use_fused_embed ? token_ids : nullptr;
    dyn.embed_bf16 = (use_fused_embed && embed_bf16_ok)
                         ? static_cast<const bf16_t*>(embw.payload.bf16.data)
                         : nullptr;
    dyn.embed_i8_codes = (use_fused_embed && embed_i8_ok)
                             ? static_cast<const std::int8_t*>(embw.payload.block.codes)
                             : nullptr;
    dyn.embed_i8_scales = (use_fused_embed && embed_i8_ok)
                              ? static_cast<const std::uint16_t*>(embw.payload.block.scales)
                              : nullptr;
    dyn.embed_vocab = use_fused_embed ? embw.rows : 0u;
    dyn.embed_vocab_offset = use_fused_embed ? embw.vocab_offset : 0u;
    dyn.use_fused_embed = use_fused_embed ? 1u : 0u;
    dyn.input = input_hidden;
    dyn.output_hidden = output_hidden;
    dyn.layers = rt->dev_layers;
    dyn.rope_inv_freq = ctx.rope_inv_freq;
    dyn.rope_table_stride = ctx.rope_table_stride;
    dyn.positions = ctx.row_positions;
    dyn.rope_positions = ctx.rope_positions;
    dyn.tree_anc_offsets = ctx.spec.tree_anc_offsets;
    dyn.tree_anc_positions = ctx.spec.tree_anc_positions;
    dyn.tree_committed_end_rows = ctx.spec.tree_committed_end_rows;
    dyn.tree_committed_end = ctx.spec.tree_committed_end;
    dyn.has_tree_mask = (ctx.spec.tree_anc_offsets != nullptr && ctx.spec.tree_anc_positions != nullptr) ? 1u : 0u;
    dyn.slots = ctx.row_sequence_slots;
    dyn.table = ctx.model_state.block_table;
    dyn.kv_rotg4 = ctx.model_state.kv_rotg4;
    dyn.kv_bf16 = ctx.model_state.kv_bf16;
    if (swa_view != nullptr) {
        dyn.swa_kv_rotg4 = swa_view->kv_rotg4;
        dyn.swa_kv_bf16 = swa_view->kv_bf16;
        dyn.swa_ring_pages = swa_view->ring_pages;
    }
    dyn.kv_is_rotg4 = is_rotg4 ? 1u : 0u;
    dyn.kv_k_bits = is_rotg4 ? ctx.model_state.kv_rotg4.format.k_bits : 4u;
    dyn.rows = ctx.actual_rows;
    dyn.layer_count = rt->layer_count;
    dyn.rms_norm_eps = st.rms_norm_eps;
    dyn.post_norm_eps = st.post_norm_eps;
    dyn.sm_scale = st.sm_scale;
    dyn.tap_count = static_cast<std::uint32_t>(st.hidden_taps.size());
    for (std::size_t tp = 0u; tp < st.hidden_taps.size(); ++tp) {
        dyn.tap_layers[tp] = st.hidden_taps[tp];
        dyn.tap_outputs[tp] = static_cast<bf16_t*>(ctx.external_outputs[4u + tp]);
        if (dyn.tap_outputs[tp] == nullptr) {
            return Status::invalid_state("muse_glimmer mcu: null hidden tap", __FILE__, __LINE__);
        }
    }
    if (st.sparse_state.initialized()) {
        dyn.sparse_k_centroid = st.sparse_state.k_centroid();
        dyn.sparse_k_radius = st.sparse_state.k_radius();
        dyn.sparse_num_global_layers = st.sparse_state.num_global_layers();
        dyn.sparse_kv_num_pages = st.sparse_state.kv_num_pages();
        dyn.sparse_decode_enabled = scfg.enabled ? 1u : 0u;
        dyn.sparse_min_context = scfg.decode_min_context;
        dyn.sparse_sink_pages = scfg.decode_sink_pages;
        dyn.sparse_local_pages = scfg.decode_local_pages;
        dyn.sparse_topk_max_pages = scfg.decode_topk_max_pages;
        dyn.sparse_topk_auto_scale = 1u;
        dyn.sparse_top_p_eps = scfg.top_p_eps;
    }
    dyn.final_norm_param = final_norm;
    dyn.lm_trellis = can_run_lm ? static_cast<const std::uint16_t*>(lmw.payload.exl3.codes) : nullptr;
    dyn.lm_suh = can_run_lm ? static_cast<const std::uint16_t*>(lmw.payload.exl3.suh) : nullptr;
    dyn.lm_svh = can_run_lm ? static_cast<const std::uint16_t*>(lmw.payload.exl3.svh) : nullptr;
    dyn.lm_bits = can_run_lm ? lmw.payload.exl3.ka : 6u;
    dyn.lm_head_rows = st.lm_head_rows;
    dyn.vocab_size = st.vocab_size;
    dyn.hs_codes = use_head_screen ? ctx.head_screen_codes : nullptr;
    dyn.hs_scales = use_head_screen ? ctx.head_screen_scales : nullptr;
    dyn.use_head_screen = use_head_screen ? 1u : 0u;
    dyn.hs_hot = hs_hot;
    dyn.hs_max_unique = hs_max_unique;
    dyn.output_multiplier = st.output_multiplier;
    dyn.final_logit_softcapping = st.final_logit_softcapping;
    dyn.run_lm_head = can_run_lm ? 1u : 0u;
    dyn.write_logits = (can_run_lm && (!ctx.sampled_ids_only || (is_stochastic && !use_head_screen))) ? 1u : 0u;
    dyn.write_refined_logits = (can_run_lm && is_stochastic && use_head_screen) ? 1u : 0u;
    dyn.write_sampled = can_run_lm ? 1u : 0u;
    dyn.stochastic_enabled = (can_run_lm && is_stochastic) ? 1u : 0u;
    dyn.output_rows = can_run_lm ? ctx.actual_outputs : 0u;
    dyn.output_indices = nullptr;
    dyn.output_sampling_params = (can_run_lm && is_stochastic) ? ctx.output_sampling_params : nullptr;
    dyn.selected_out = selected_out;
    dyn.logits_out = logits_out;
    dyn.sampled_out = sampled_out;
    dyn.ctrl = rt->dev_ctrl;
    dyn.error_word = rt->dev_error_word;

    if (!rt->bindings_valid || rt->last_rows != rows || rt->last_kv_kind != kv_kind ||
        rt->last_run_lm != can_run_lm || rt->last_lm_groups != lm_groups ||
        rt->last_use_hs != use_head_screen || rt->last_hs_max_unique != hs_max_unique ||
        rt->last_stoch != is_stochastic || rt->last_sparse_enabled != sparse_nodes_on) {
        std::vector<mcu::McuRuntimeNodeBinding> h_bind = rt->base_bindings;
        const std::uint16_t qkv_var =
            kv_kind == 0u ? kVarQkvRotAppendK5 : (kv_kind == 1u ? kVarQkvRotAppendK4 : kVarQkvRotAppendBf16);
        const std::uint16_t prot_var =
            kv_kind == 0u ? kVarSparseProtK5 : (kv_kind == 1u ? kVarSparseProtK4 : kVarSparseProtBf16);
        const std::uint16_t attn_var =
            kv_kind == 0u ? kVarAttnSplitK5 : (kv_kind == 1u ? kVarAttnSplitK4 : kVarAttnSplitBf16);

        const std::uint32_t attn_row_halves = (rows + kMuseMcuAttnRowChunk - 1u) / kMuseMcuAttnRowChunk;
        for (const auto& nm : rt->node_meta) {
            auto& b = h_bind[nm.pc];
            switch (nm.kind) {
                case NodeGridKind::Rows:
                    b.workgroup_count_x = rows;
                    break;
                case NodeGridKind::Rows4:
                    b.workgroup_count_x = rows * 4u;
                    break;
                case NodeGridKind::Rows20:
                    b.workgroup_count_x = rows * 20u;
                    break;
                case NodeGridKind::QkvAppend:
                    b.variant_id = qkv_var;
                    b.workgroup_count_x = rows;
                    break;
                case NodeGridKind::SparseProt:
                    b.variant_id = prot_var;
                    b.enabled = sparse_nodes_on ? 1u : 0u;
                    b.workgroup_count_x = attn_row_halves * 2u * 2u * kMuseMcuAttnSplits;
                    break;
                case NodeGridKind::SparseAux:
                    b.enabled = sparse_nodes_on ? 1u : 0u;
                    break;
                case NodeGridKind::AttnSplit:
                    b.variant_id = attn_var;
                    b.workgroup_count_x = attn_row_halves * 2u * 2u * kMuseMcuAttnSplits;
                    break;
                case NodeGridKind::TailLm:
                    b.enabled = (can_run_lm && !use_head_screen) ? 1u : 0u;
                    b.workgroup_count_x = (can_run_lm && !use_head_screen) ? lm_groups : 1u;
                    break;
                case NodeGridKind::TailHsFwd:
                    b.enabled = use_head_screen ? 1u : 0u;
                    b.workgroup_count_x = use_head_screen ? lm_groups : 1u;
                    break;
                case NodeGridKind::TailHsPick:
                    b.enabled = use_head_screen ? 1u : 0u;
                    b.workgroup_count_x = 1u;
                    break;
                case NodeGridKind::TailHsRefine:
                    b.enabled = use_head_screen ? 1u : 0u;
                    b.workgroup_count_x = use_head_screen ? std::max(hs_max_unique, 1u) : 1u;
                    break;
                case NodeGridKind::TailStoch:
                    b.enabled = (can_run_lm && is_stochastic) ? 1u : 0u;
                    b.variant_id = use_head_screen ? kVarTailSampleStochHs : kVarTailSampleStochFull;
                    b.workgroup_count_x = (can_run_lm && is_stochastic) ? rows : 1u;
                    break;
                case NodeGridKind::MlpGu:
                    b.workgroup_count_x = 624u * kMuseMcuMlpGuSplits;
                    break;
                default:
                    break;
            }
        }
        if (hipMemcpyAsync(rt->session.bindings(), h_bind.data(),
                           h_bind.size() * sizeof(mcu::McuRuntimeNodeBinding),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(muse_glimmer mcu bindings)", "upload failed",
                                     __FILE__, __LINE__);
        }
        rt->last_rows = rows;
        rt->last_kv_kind = kv_kind;
        rt->last_run_lm = can_run_lm;
        rt->last_lm_groups = lm_groups;
        rt->last_use_hs = use_head_screen;
        rt->last_hs_max_unique = hs_max_unique;
        rt->last_stoch = is_stochastic;
        rt->last_sparse_enabled = sparse_nodes_on;
        rt->bindings_valid = true;
    }

    if (hipStreamQuery(stream) != hipSuccess) {
        if (const Status wst = rt->session.wait_stream(stream, 10000u); !wst.ok()) {
            rt->initialized = false;
            (void)rt->session.stop_resident();
            return wst;
        }
    }
    *rt->host_dyn = dyn;
    std::atomic_thread_fence(std::memory_order_release);
    if (const Status sst = rt->session.ensure_started(stream); !sst.ok()) {
        rt->initialized = false;
        return sst;
    }

    const std::uint32_t epoch = rt->session.next_epoch();
    std::uint32_t* sig = rt->session.signals_host();
    sig[3] = rows;
    sig[4] = 0u;
    sig[5] = rt->plan_node_count;
    sig[6] = 0u;
    std::atomic_ref<std::uint32_t>(sig[0]).store(epoch, std::memory_order_release);

    if (const Status ew = rt->session.wait_epoch_done(epoch, 30000u); !ew.ok()) {
        std::fprintf(
            stderr,
            "MUSE_MCU_TIMEOUT: epoch=%u wait_pc=%u read=%llu write=%llu fault=%u\n",
            epoch, rt->session.fsm().last_wait_pc(),
            static_cast<unsigned long long>(rt->session.queue().host_consumed_index()),
            static_cast<unsigned long long>(rt->session.queue().host_queued_index()),
            static_cast<unsigned>(rt->session.fsm().fault_code()));
        rt->initialized = false;
        (void)rt->session.stop_resident();
        return Status::invalid_state("muse_glimmer mcu epoch timed out", __FILE__, __LINE__);
    }

    const std::uint32_t rc = std::atomic_ref<std::uint32_t>(sig[2]).load(std::memory_order_acquire);
    if (rc != 0u) {
        const auto* hs = rt->session.fsm().host_state();
        std::fprintf(stderr, "MUSE_MCU_FSM_ERR: rc=%u sup=%u fault=%u fpc=%u fvar=%u\n",
                     rc, hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                     hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
        rt->initialized = false;
        return Status::invalid_state("muse_glimmer mcu fsm error", __FILE__, __LINE__);
    }

    execution::record_physical_launch(1u);
    execution::record_optimized_op();
    executed = true;
    tail_completed = can_run_lm;
    return Status::make_ok();
}

}
