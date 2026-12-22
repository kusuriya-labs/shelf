#include <shelf/models/muse_glimmer/model/mcu_decode.h>

#include "mcu_worker_images.h"

#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/persistent_session.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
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

constexpr std::uint32_t kMusePlanNodes = 5u;
constexpr std::uint32_t kMuseVariants = 4u;
constexpr std::uint32_t kMusePtrSlots = 3u;
constexpr std::uint32_t kMuseKernargSlots = 8u;
constexpr std::size_t kMuseSlotStride = 512u;

bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "ON") == 0 || std::strcmp(v, "on") == 0;
}

float parse_env_f32(const char* name, float def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const float val = std::strtof(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(val)) return def_val;
    return val;
}

struct alignas(64) MuseMcuPayload {
    MuseGlimmerMcuDecodeArgs decode_args{};
    MuseGlimmerMcuLmHeadArgs lm_args{};
    std::uint32_t rewind_flag = 0u;
    std::uint32_t reserved0 = 0u;
};

bool build_mcu_layer_descs(
    const DirectModelState& st,
    const runtime::WeightSlot* weights,
    const runtime::StaticParameterSlot* params,
    std::vector<MuseGlimmerLayerDesc>& descs) {
    if (st.layers.empty() || weights == nullptr || params == nullptr) return false;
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
        d.splits[kMuseQ] = 7u;
        d.splits[kMuseK] = 7u;
        d.splits[kMuseV] = 7u;
        d.splits[kMuseAttnGate] = 7u;
        d.splits[kMuseO] = 5u;
        d.splits[kMuseMlpGate] = 4u;
        d.splits[kMuseMlpUp] = 4u;
        d.splits[kMuseMlpDown] = 9u;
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
    }
    return true;
}

bool greedy_sampling_eligible(const HostExecutionContext& ctx) noexcept {
    if (ctx.staged_requests == nullptr || ctx.staged_request_count != 1u ||
        ctx.actual_outputs != 1u || ctx.actual_stochastic_outputs != 0u ||
        ctx.has_presence_penalty) {
        return false;
    }
    const auto& req = ctx.staged_requests[0];
    if (req.output_count != 1u) return false;
    const auto& sp = req.sampling;
    if (sp.temperature > 0.0f || sp.token_bitmask != nullptr) return false;
    return true;
}

}

struct MuseGlimmerMcuSession::Impl {
    int device = -1;
    bool initialized = false;
    std::uint32_t active_grid = 0u;
    std::uint16_t last_decode_var = 0xFFFFu;
    bool bindings_uploaded = false;
    bool stats_printed = false;

    mcu::GpuMcuPersistentSession session;
    mcu::GpuMcuAqlCodeObject mod;
    mcu::GpuAqlKernelMetadata km_dec_k5{};
    mcu::GpuAqlKernelMetadata km_dec_k4{};
    mcu::GpuAqlKernelMetadata km_dec_bf16{};
    mcu::GpuAqlKernelMetadata km_lm_head{};

    MuseMcuPayload* dev_payload = nullptr;
    MuseMcuWorkspace* dev_workspace = nullptr;
    MuseGlimmerLayerDesc* dev_layers = nullptr;
    std::uint32_t layer_count = 0u;
    std::uint32_t* dev_error_word = nullptr;
    MuseGlimmerSparseFallbackState* host_fb = nullptr;
    MuseGlimmerSparseFallbackState* dev_fb = nullptr;

    Status init(int dev, const std::vector<MuseGlimmerLayerDesc>& host_layers) {
        if (initialized) return Status::make_ok();
        device = dev;
        bindings_uploaded = false;
        last_decode_var = 0xFFFFu;
        stats_printed = false;

        const mcu::GpuMcuWorkerImage img = gpu_mcu_muse_glimmer_image();
        constexpr std::array<const char*, 4> coop_syms{
            kGpuMcuMuseDecodeRotG4K5Symbol,
            kGpuMcuMuseDecodeRotG4K4Symbol,
            kGpuMcuMuseDecodeBf16Symbol,
            kGpuMcuMuseLmHeadSampleSymbol,
        };
        const std::array<mcu::GpuMcuCoopImageRequirement, 1> coop_reqs{
            mcu::GpuMcuCoopImageRequirement{img, coop_syms},
        };
        if (const Status st = session.init_substrate(dev, coop_reqs, 1u); !st.ok()) {
            (void)shutdown();
            return st;
        }
        const std::uint32_t safe_cap = std::min(kMuseMcuMaxGrid, (session.active_grid() * 3u) / 4u);
        std::uint32_t grid = std::min(session.active_grid(), safe_cap);
        grid &= ~std::uint32_t{1u};
        if (grid < 2u) {
            (void)shutdown();
            return Status::invalid_state("muse_glimmer mcu: insufficient cooperative grid", __FILE__, __LINE__);
        }
        active_grid = grid;
        auto& queue = session.queue();

        auto mod_res = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, kGpuMcuMuseDecodeRotG4K5Symbol);
        if (!mod_res.ok()) {
            (void)shutdown();
            return mod_res.status();
        }
        mod = mod_res.release();
        km_dec_k5 = mod.metadata();

        auto r_k4 = mod.resolve_symbol(queue, kGpuMcuMuseDecodeRotG4K4Symbol);
        if (!r_k4.ok()) { (void)shutdown(); return r_k4.status(); }
        km_dec_k4 = r_k4.value();

        auto r_bf = mod.resolve_symbol(queue, kGpuMcuMuseDecodeBf16Symbol);
        if (!r_bf.ok()) { (void)shutdown(); return r_bf.status(); }
        km_dec_bf16 = r_bf.value();

        auto r_lm = mod.resolve_symbol(queue, kGpuMcuMuseLmHeadSampleSymbol);
        if (!r_lm.ok()) { (void)shutdown(); return r_lm.status(); }
        km_lm_head = r_lm.value();

        mcu::GpuMcuSessionTableSpec tspec{};
        tspec.plan_nodes = kMusePlanNodes;
        tspec.variant_count = kMuseVariants;
        tspec.ptr_slots = kMusePtrSlots;
        tspec.kernarg_slots = kMuseKernargSlots;
        tspec.kernarg_slot_stride = kMuseSlotStride;
        tspec.completion_count = 4u;
        if (const Status st = session.allocate_tables(tspec); !st.ok()) {
            (void)shutdown();
            return st;
        }

        const std::size_t layers_bytes = host_layers.size() * sizeof(MuseGlimmerLayerDesc);
        hipError_t alloc_err = hipSuccess;
        if ((alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_payload), sizeof(MuseMcuPayload))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_workspace), sizeof(MuseMcuWorkspace))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_layers), layers_bytes)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_error_word), sizeof(std::uint32_t))) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_fb), sizeof(MuseGlimmerSparseFallbackState),
                                       hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_fb), host_fb, 0u)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(muse_glimmer mcu)", hipGetErrorString(alloc_err),
                                     __FILE__, __LINE__);
        }

        hipStream_t init_stream = session.copy_stream();
        if (hipMemsetAsync(dev_workspace, 0, sizeof(MuseMcuWorkspace), init_stream) != hipSuccess ||
            hipMemsetAsync(dev_error_word, 0, sizeof(std::uint32_t), init_stream) != hipSuccess ||
            hipMemcpyAsync(dev_layers, host_layers.data(), layers_bytes, hipMemcpyHostToDevice, init_stream) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("muse_glimmer mcu init upload", "memcpy/memset failed",
                                     __FILE__, __LINE__);
        }
        if (const Status wst = session.wait_stream(init_stream, 10000u); !wst.ok()) {
            (void)shutdown();
            return wst;
        }
        layer_count = static_cast<std::uint32_t>(host_layers.size());

        *host_fb = MuseGlimmerSparseFallbackState{};
        host_fb->sparse_mode = 1u;
        host_fb->fallback_enabled = parse_env_bool("SHELF_MUSE_GLIMMER_SPARSE_FALLBACK", true) ? 1u : 0u;
        host_fb->force_rewind_once = parse_env_bool("SHELF_MUSE_GLIMMER_MCU_FORCE_REWIND", false) ? 1u : 0u;
        host_fb->tail_risk_thresh = parse_env_f32("SHELF_MUSE_GLIMMER_SPARSE_RISK_THRESH", 0.02f);
        host_fb->margin_thresh = parse_env_f32("SHELF_MUSE_GLIMMER_SPARSE_MARGIN_THRESH", 0.5f);

        std::array<mcu::McuPtrArg, kMusePtrSlots> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<std::uint64_t>(&dev_payload->decode_args);
        h_ptrs[1].ptr = reinterpret_cast<std::uint64_t>(&dev_payload->lm_args);
        h_ptrs[2].ptr = reinterpret_cast<std::uint64_t>(&dev_payload->rewind_flag);

        std::array<mcu::McuPlanNode, kMusePlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kMusePlanNodes> h_srcs{};
        std::array<mcu::McuRuntimeNodeBinding, kMusePlanNodes> h_bind{};

        auto set_src = [&](std::uint32_t pc, std::uint32_t ptr_idx) {
            h_srcs[pc] = mcu::McuKernargSourceDesc{
                reinterpret_cast<std::uint64_t>(session.ptr_args() + ptr_idx),
                sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        };
        const std::uint32_t kHwBar = mcu::kMcuNodeDispatch;
        const std::uint32_t kHwBarSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;

        auto def = [&](std::uint32_t pc, std::uint16_t var_id, std::uint32_t flags,
                       std::int32_t ptr_idx, std::uint16_t next_pc = 0xFFFFu,
                       std::uint32_t wgx = 1u) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = (next_pc == 0xFFFFu) ? static_cast<std::uint16_t>(pc + 1u) : next_pc;
            if (ptr_idx >= 0) set_src(pc, static_cast<std::uint32_t>(ptr_idx));
            h_bind[pc].enabled = 1u;
            h_bind[pc].variant_id = var_id;
            h_bind[pc].variant_override = 0xFFFFFFFFu;
            h_bind[pc].workgroup_count_x = wgx;
            h_bind[pc].workgroup_count_y = 1u;
            h_bind[pc].workgroup_count_z = 1u;
        };

        def(0u, 0u, kHwBar, 0, 1u, active_grid);
        def(1u, 3u, kHwBarSig, 1, 2u, active_grid);
        def(2u, 0u, mcu::kMcuNodeWaitChain, -1, 3u, 1u);
        def(3u, 0u, mcu::kMcuNodeMtpLoopBranch, 2, 4u, 1u);
        h_plan[4].flags = mcu::kMcuNodeEnd;
        h_bind[4].enabled = 1u;

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kMuseVariants> h_vars{
            mcu::make_kernel_variant(0u, km_dec_k5, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(1u, km_dec_k4, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(2u, km_dec_bf16, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(3u, km_lm_head, 0u, 256u, active_grid, wp),
        };
        std::array<mcu::GpuMcuRetainedPacket, kMuseVariants> h_ret{};
        for (std::uint32_t i = 0u; i < kMuseVariants; ++i) h_ret[i] = h_vars[i].packet;

        if (const Status st = session.upload_tables(
                h_ptrs.data(), h_ptrs.size(),
                h_plan.data(), h_plan.size(),
                h_vars.data(), h_vars.size(),
                h_ret.data(), h_ret.size(),
                h_srcs.data(), h_srcs.size(),
                h_bind.data(), h_bind.size());
            !st.ok()) {
            (void)shutdown();
            return st;
        }

        mcu::GpuMcuSessionFsmSpec fspec{};
        fspec.plan_id = 0x4d555345u;
        fspec.variant_count = kMuseVariants;
        fspec.lds_budget_bytes = mcu::kGpuMcuDefaultFsmDynamicLdsBytes;
        fspec.chain_max_rows = 32u;
        fspec.queue_ahead_depth = 16u;
        fspec.doorbell_batch = 4u;
        if (const Status st = session.create_and_configure_fsm(fspec); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = session.ensure_started(session.copy_stream()); !st.ok()) {
            (void)shutdown();
            return st;
        }
        initialized = true;
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        if (host_fb != nullptr && !stats_printed &&
            parse_env_bool("SHELF_MUSE_GLIMMER_MCU_STATS", false)) {
            stats_printed = true;
            std::fprintf(
                stderr,
                "MUSE_MCU_STATS: steps=%u fallbacks=%u rewinds=%u sparse_mode=%u "
                "last_risk=%.6f last_margin=%.4f last_token=%d\n",
                host_fb->steps_executed, host_fb->fallback_count, host_fb->rewind_count,
                host_fb->sparse_mode, static_cast<double>(host_fb->last_tail_risk),
                static_cast<double>(host_fb->last_margin), host_fb->last_token_id);
        }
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
        free_dev(dev_payload);
        free_dev(dev_workspace);
        free_dev(dev_layers);
        free_dev(dev_error_word);
        if (host_fb != nullptr) {
            if (hipHostFree(host_fb) != hipSuccess) {
                note(Status::hip_error("hipHostFree(muse_glimmer mcu fb)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_fb = nullptr;
            dev_fb = nullptr;
        }
        note(mod.shutdown());
        note(session.release_resources());
        device = -1;
        active_grid = 0u;
        layer_count = 0u;
        bindings_uploaded = false;
        last_decode_var = 0xFFFFu;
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
    return parse_env_bool("SHELF_MUSE_GLIMMER_MCU", false);
}

Status try_muse_glimmer_mcu_decode(
    const DirectModelState& st,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    bf16_t* selected_out,
    float* logits_out,
    std::int32_t* sampled_out,
    HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed) {
    executed = false;
    if (!muse_glimmer_mcu_env_enabled()) return Status::make_ok();
    if (ctx.capturing_graph || ctx.actual_rows != 1u || ctx.num_requests != 1u ||
        ctx.role != runtime::ExecutionRole::Decode ||
        ctx.num_decode_requests != 1u || ctx.num_verify_requests != 0u ||
        ctx.num_prefill_requests != 0u || ctx.mm_embed_count != 0u ||
        ctx.tp_active || ctx.value_trace || ctx.layer_override_count != 0u ||
        ctx.prefix_capture_count != 0u || ctx.mrope_pos_3d != nullptr ||
        ctx.rope_positions != nullptr || ctx.spec.tree_anc_offsets != nullptr ||
        !st.hidden_taps.empty() || !greedy_sampling_eligible(ctx) ||
        st.hidden_size != kMuseMcuHidden || st.q_features != kMuseMcuQuery ||
        st.kv_features != kMuseMcuKv || st.intermediate_size != kMuseMcuInter ||
        st.head_dim != kMuseMcuHeadDim || st.layers.empty() ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr ||
        ctx.row_positions == nullptr || ctx.row_sequence_slots == nullptr ||
        ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }

    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
        cap_st != hipStreamCaptureStatusNone) {
        return Status::make_ok();
    }

    const auto& lmw = ctx.weights[st.lm_head_weight];
    if (lmw.format != quantization::WeightFormat::Exl3Mul24 ||
        lmw.payload.exl3.codes == nullptr ||
        lmw.payload.exl3.suh == nullptr ||
        lmw.payload.exl3.svh == nullptr ||
        lmw.payload.exl3.half_rate ||
        lmw.payload.exl3.rate_blocks != nullptr ||
        (lmw.payload.exl3.ka != 4u && lmw.payload.exl3.ka != 5u && lmw.payload.exl3.ka != 6u) ||
        (st.lm_head_rows % 128u) != 0u) {
        return Status::make_ok();
    }
    const auto* final_norm = static_cast<const bf16_t*>(ctx.host_parameters[st.final_norm_param].device_ptr);
    if (final_norm == nullptr) return Status::make_ok();

    const std::uint32_t kv_dtype = ctx.model_state.kv_dtype;
    const bool is_rotg4 = kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::ROTG4);
    const bool is_bf16 = kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16);
    if (!is_rotg4 && !is_bf16) return Status::make_ok();

    std::uint16_t decode_var = 0u;
    if (is_rotg4) {
        if (ctx.model_state.kv_rotg4.k_pool == nullptr ||
            ctx.model_state.kv_rotg4.v_pool == nullptr ||
            ctx.model_state.kv_rotg4.page_tokens != 16u ||
            ctx.model_state.kv_rotg4.kv_heads != kMuseMcuKvHeads ||
            ctx.model_state.kv_rotg4.head_dim != kMuseMcuHeadDim) {
            return Status::make_ok();
        }
        if (ctx.model_state.kv_rotg4.format.k_bits == 5u) {
            decode_var = 0u;
        } else if (ctx.model_state.kv_rotg4.format.k_bits == 4u) {
            decode_var = 1u;
        } else {
            return Status::make_ok();
        }
    } else {
        if (ctx.model_state.kv_bf16.k_pool == nullptr ||
            ctx.model_state.kv_bf16.v_pool == nullptr ||
            ctx.model_state.kv_bf16.page_tokens != 16u ||
            ctx.model_state.kv_bf16.kv_heads != kMuseMcuKvHeads ||
            ctx.model_state.kv_bf16.head_dim != kMuseMcuHeadDim) {
            return Status::make_ok();
        }
        decode_var = 2u;
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return Status::make_ok();

    auto* rt = st.mcu_session.impl.get();
    if (!rt->initialized || rt->device != device) {
        std::vector<MuseGlimmerLayerDesc> descs;
        if (!build_mcu_layer_descs(st, ctx.weights, ctx.host_parameters, descs)) {
            return Status::make_ok();
        }
        if (rt->initialized) (void)rt->shutdown();
        Status ist = rt->init(device, descs);
        if (!ist.ok()) return ist;
    }

    const MuseGlimmerSparseConfig scfg = read_sparse_config_from_env();

    MuseMcuPayload p{};
    auto& d = p.decode_args;
    d.mk.workspace = rt->dev_workspace;
    d.mk.input = input_hidden;
    d.mk.output = (output_hidden == input_hidden) ? nullptr : output_hidden;
    d.mk.layers = rt->dev_layers;
    d.mk.rope_inv_freq = ctx.rope_inv_freq;
    d.mk.rope_table_stride = ctx.rope_table_stride;
    d.mk.positions = ctx.row_positions;
    d.mk.slots = ctx.row_sequence_slots;
    d.mk.table = ctx.model_state.block_table;
    d.mk.kv_rotg4 = ctx.model_state.kv_rotg4;
    d.mk.kv_bf16 = ctx.model_state.kv_bf16;
    d.mk.kv_is_rotg4 = is_rotg4 ? 1u : 0u;
    d.mk.layer_count = rt->layer_count;
    d.mk.rms_norm_eps = st.rms_norm_eps;
    d.mk.post_norm_eps = st.post_norm_eps;
    d.mk.sm_scale = st.sm_scale;
    d.mk.error_word = rt->dev_error_word;
    if (st.sparse_state.initialized() && st.sparse_state.use_centroid()) {
        d.mk.sparse_k_centroid = st.sparse_state.k_centroid();
        d.mk.sparse_k_radius = st.sparse_state.k_radius();
        d.mk.sparse_num_global_layers = st.sparse_state.num_global_layers();
        d.mk.sparse_kv_num_pages = st.sparse_state.kv_num_pages();
        d.mk.sparse_decode_enabled = scfg.decode_enabled ? 1u : 0u;
        d.mk.sparse_min_context = scfg.decode_min_context;
        d.mk.sparse_sink_pages = scfg.decode_sink_pages;
        d.mk.sparse_local_pages = scfg.decode_local_pages;
        d.mk.sparse_topk_max_pages = scfg.decode_topk_max_pages;
        d.mk.sparse_topk_auto_scale = scfg.decode_topk_max_explicit ? 0u : 1u;
        d.mk.sparse_top_p_eps = scfg.top_p_eps;
        d.mk.sparse_risk_enable = 1u;
    }
    d.fallback_state = rt->dev_fb;
    d.active_grid = rt->active_grid;

    auto& lm = p.lm_args;
    lm.workspace = rt->dev_workspace;
    lm.hidden_in = (output_hidden == input_hidden) ? nullptr : output_hidden;
    lm.final_norm_param = final_norm;
    lm.lm_trellis = static_cast<const std::uint16_t*>(lmw.payload.exl3.codes);
    lm.lm_suh = static_cast<const std::uint16_t*>(lmw.payload.exl3.suh);
    lm.lm_svh = static_cast<const std::uint16_t*>(lmw.payload.exl3.svh);
    lm.lm_bits = lmw.payload.exl3.ka;
    lm.lm_head_rows = st.lm_head_rows;
    lm.vocab_size = st.vocab_size;
    lm.active_grid = rt->active_grid;
    lm.rms_norm_eps = st.rms_norm_eps;
    lm.output_multiplier = st.output_multiplier;
    lm.final_logit_softcapping = st.final_logit_softcapping;
    lm.write_logits = (logits_out != nullptr && !ctx.sampled_ids_only) ? 1u : 0u;
    lm.selected_out = selected_out;
    lm.logits_out = logits_out;
    lm.sampled_out = sampled_out;
    lm.fallback_state = rt->dev_fb;
    lm.rewind_flag = &rt->dev_payload->rewind_flag;
    lm.error_word = rt->dev_error_word;
    p.rewind_flag = 0u;

    if (!rt->bindings_uploaded || rt->last_decode_var != decode_var) {
        std::array<mcu::McuRuntimeNodeBinding, kMusePlanNodes> h_bind{};
        for (std::uint32_t i = 0u; i < kMusePlanNodes; ++i) {
            h_bind[i].enabled = 1u;
            h_bind[i].variant_override = 0xFFFFFFFFu;
            h_bind[i].workgroup_count_x = 1u;
            h_bind[i].workgroup_count_y = 1u;
            h_bind[i].workgroup_count_z = 1u;
        }
        h_bind[0].variant_id = decode_var;
        h_bind[0].workgroup_count_x = rt->active_grid;
        h_bind[1].variant_id = 3u;
        h_bind[1].workgroup_count_x = rt->active_grid;
        if (hipMemcpyAsync(rt->session.bindings(), h_bind.data(), sizeof(h_bind),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(muse_glimmer mcu bindings)", "upload failed",
                                     __FILE__, __LINE__);
        }
        rt->last_decode_var = decode_var;
        rt->bindings_uploaded = true;
    }

    if (hipMemcpyAsync(rt->dev_payload, &p, sizeof(p), hipMemcpyHostToDevice, stream) != hipSuccess) {
        rt->initialized = false;
        if (const auto wst = rt->session.wait_stream(stream, 10000u); !wst.ok()) return wst;
        return Status::hip_error("hipMemcpyAsync(muse_glimmer mcu payload)", "upload failed",
                                 __FILE__, __LINE__);
    }
    if (const Status wst = rt->session.wait_stream(stream, 10000u); !wst.ok()) {
        rt->initialized = false;
        (void)rt->session.stop_resident();
        return wst;
    }
    if (const Status sst = rt->session.ensure_started(stream); !sst.ok()) {
        rt->initialized = false;
        return sst;
    }

    const std::uint32_t epoch = rt->session.next_epoch();
    std::uint32_t* sig = rt->session.signals_host();
    sig[3] = 1u;
    sig[4] = 0u;
    sig[5] = kMusePlanNodes;
    sig[6] = 0u;
    std::atomic_ref<std::uint32_t>(sig[0]).store(epoch, std::memory_order_release);

    if (const Status ew = rt->session.wait_epoch_done(epoch, 15000u); !ew.ok()) {
        std::fprintf(
            stderr,
            "MUSE_MCU_TIMEOUT: grid=%u epoch=%u wait_pc=%u read=%llu write=%llu fault=%u\n",
            rt->active_grid, epoch, rt->session.fsm().last_wait_pc(),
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

    execution::record_physical_launch(2u);
    execution::record_optimized_op();
    executed = true;
    return Status::make_ok();
}

}
