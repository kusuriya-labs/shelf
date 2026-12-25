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
#include <shelf/models/muse_glimmer/kernels/nope_crystal_spike.h>
#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/franken_ple.h>
#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/dstreamer.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>
#include <shelf/models/muse_glimmer/sidecar_v6.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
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
constexpr std::uint16_t kVarAttnSplitK5 = 6u;
constexpr std::uint16_t kVarAttnSplitK4 = 7u;
constexpr std::uint16_t kVarAttnSplitBf16 = 8u;
constexpr std::uint16_t kVarAttnReduceGateQ = 9u;
constexpr std::uint16_t kVarGemm5O = 10u;
constexpr std::uint16_t kVarPostAttnResPreFfNormQ2 = 11u;
constexpr std::uint16_t kVarGemm4MlpGu = 12u;
constexpr std::uint16_t kVarSwigluQuant = 13u;
constexpr std::uint16_t kVarGemm4MlpDown = 14u;
constexpr std::uint16_t kVarPostFfTapNextPreAttn = 15u;
constexpr std::uint16_t kVarTailLmHead6 = 16u;
constexpr std::uint16_t kVarTailHsFwd = 17u;
constexpr std::uint16_t kVarTailHsPick = 18u;
constexpr std::uint16_t kVarTailHsRefine6 = 19u;
constexpr std::uint16_t kVarTailSampleStochHs = 20u;
constexpr std::uint16_t kVarTailSampleStochFull = 21u;
constexpr std::uint16_t kVarTailSampleRewind = 22u;
constexpr std::uint16_t kVarAttnVerifyK5 = 23u;
constexpr std::uint16_t kVarAttnVerifyK4 = 24u;
constexpr std::uint16_t kVarGemm5QkvM32 = 25u;
constexpr std::uint16_t kVarGemm5GateM32 = 26u;
constexpr std::uint16_t kVarGemm5OM32 = 27u;
constexpr std::uint16_t kVarGemm4MlpGuM32 = 28u;
constexpr std::uint16_t kVarGemm4MlpDownM32 = 29u;
constexpr std::uint16_t kVarTailLmHead6M32 = 30u;
constexpr std::uint16_t kVarTailHsFwdM32 = 31u;
constexpr std::uint16_t kVarTailHsRefine6M32 = 32u;
constexpr std::uint16_t kVarLoopLoraPrep = 33u;
constexpr std::uint16_t kVarSleepLoraRenorm = 34u;
constexpr std::uint16_t kVarQsaProj = 35u;
constexpr std::uint16_t kVarQsaScore = 36u;
constexpr std::uint16_t kVarQsaSelect = 37u;
constexpr std::uint16_t kVarShallowPleInject = 38u;
constexpr std::uint16_t kVarDStreamerPrep = 39u;
constexpr std::uint32_t kMcuVariantCount = 40u;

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
    if (ctx.staged_requests == nullptr || ctx.staged_request_count == 0u ||
        ctx.staged_request_count > kMuseMcuMaxRows ||
        ctx.actual_outputs == 0u || ctx.actual_outputs > kMuseMcuMaxRows ||
        ctx.actual_outputs != ctx.actual_rows ||
        ctx.has_presence_penalty ||
        ::shelf::runtime::logit_bias_applies_to_vocab(vocab_size) ||
        ::shelf::runtime::ja_langmix_guard_enabled()) {
        return false;
    }
    bool all_greedy = true;
    bool all_stoch = true;
    bool all_screen_ok = true;
    std::uint32_t total_out = 0u;
    for (std::uint32_t r = 0u; r < ctx.staged_request_count; ++r) {
        const auto& req = ctx.staged_requests[r];
        if (req.output_count != req.row_count || req.output_index != req.row_begin) {
            return false;
        }
        total_out += req.output_count;
        const auto& sp = req.sampling;
        if (sp.token_bitmask != nullptr || sp.reserved[1] != 0u) return false;
        const bool req_greedy = (sp.mode == 1u && sp.temperature == 0.0f);
        const bool req_stoch =
            (sp.mode == 2u &&
             std::isfinite(sp.temperature) && sp.temperature > 0.0f &&
             std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p <= 1.0f &&
             std::isfinite(sp.min_p) && sp.min_p >= 0.0f && sp.min_p <= 1.0f);
        if (!req_greedy) all_greedy = false;
        if (!req_stoch) all_stoch = false;
        if (req_stoch) {
            const bool req_screen =
                ((sp.reserved[0] &
                  (::shelf::kernel::kSamplingTopKPathFlag | ::shelf::kernel::kSamplingPreFilterGumbelFlag)) != 0u) &&
                sp.top_k >= 1u && sp.top_k <= 64u;
            if (!req_screen) all_screen_ok = false;
        }
    }
    if (total_out != ctx.actual_outputs) return false;
    if (all_greedy && ctx.actual_stochastic_outputs == 0u) {
        return true;
    }
    if (all_stoch && ctx.output_sampling_params != nullptr) {
        is_stochastic = true;
        stoch_screen_ok = all_screen_ok;
        return true;
    }
    return false;
}

bool build_verify_groups(
    const HostExecutionContext& ctx,
    std::uint32_t rows,
    std::uint32_t& out_count,
    std::uint8_t (&out_begin)[kMuseMcuMaxRows],
    std::uint8_t (&out_len)[kMuseMcuMaxRows]) noexcept {
    out_count = 0u;
    if (rows <= 1u || rows > kMuseMcuMaxRows) return false;
    auto push_span = [&](std::uint32_t rb, std::uint32_t rc) noexcept -> bool {
        if (rc == 0u || rb + rc > rows) return false;
        const std::uint32_t chunks = (rc + kMuseMcuAttnRowChunk - 1u) / kMuseMcuAttnRowChunk;
        if (chunks == 0u || out_count + chunks > kMuseMcuMaxRows) {
            return false;
        }
        std::uint32_t off = rb;
        for (std::uint32_t c = 0u; c < chunks; ++c) {
            const std::uint32_t rem = (rb + rc) - off;
            const std::uint32_t left = chunks - c;
            const std::uint32_t len = (rem + left - 1u) / left;
            if (len == 0u || len > kMuseMcuAttnRowChunk) return false;
            out_begin[out_count] = static_cast<std::uint8_t>(off);
            out_len[out_count] = static_cast<std::uint8_t>(len);
            ++out_count;
            off += len;
        }
        return true;
    };
    if (ctx.staged_requests != nullptr && ctx.staged_request_count > 0u) {
        std::uint32_t total = 0u;
        bool any_multi = false;
        for (std::uint32_t r = 0u; r < ctx.staged_request_count; ++r) {
            const auto& req = ctx.staged_requests[r];
            if (req.row_count >= 2u) any_multi = true;
            if (!push_span(req.row_begin, req.row_count)) {
                out_count = 0u;
                return false;
            }
            total += req.row_count;
        }
        if (!any_multi || total != rows) {
            out_count = 0u;
            return false;
        }
        return true;
    }
    if (ctx.num_requests == 1u) {
        return push_span(0u, rows);
    }
    return false;
}

std::uint32_t choose_mcu_attn_splits(
    std::uint32_t rows,
    std::uint32_t visible_tokens,
    bool is_rotg4,
    bool use_verify_shared,
    std::uint32_t verify_groups,
    std::uint32_t local_kv_heads) noexcept {
    const std::uint32_t safe_rows = std::max(rows, 1u);
    const std::uint32_t safe_kv_heads = std::max(local_kv_heads, 1u);
    const std::uint32_t raw_cap = std::min(kMuseMcuAttnMaxSplits, kMuseMcuAttnMaxRowSplits / safe_rows);
    std::uint32_t cap = 1u;
    while ((cap << 1u) <= raw_cap) cap <<= 1u;
    const std::uint32_t vis_pages = std::max(1u, (visible_tokens + 15u) >> 4u);
    std::uint32_t want = 1u;
    if (use_verify_shared && is_rotg4) {
        const std::uint32_t target_blocks =
            (visible_tokens >= 16384u) ? 256u :
            (visible_tokens >= 4096u)  ? 128u :
            (visible_tokens >= 1024u)  ? 64u : 32u;
        const std::uint32_t denom = std::max(verify_groups * safe_kv_heads, 1u);
        want = std::min(vis_pages, std::max(1u, (target_blocks + denom - 1u) / denom));
    } else {
        want = is_rotg4 ? std::max(1u, (vis_pages + 3u) >> 2u) : vis_pages;
        if (is_rotg4 && safe_rows * safe_kv_heads * want < 64u) {
            const std::uint32_t min_for_cu =
                (64u + safe_rows * safe_kv_heads - 1u) / (safe_rows * safe_kv_heads);
            want = std::min(vis_pages, std::max(want, min_for_cu));
        }
    }
    std::uint32_t sp = 1u;
    while (sp < want && (sp << 1u) <= cap) sp <<= 1u;
    return std::min(sp, cap);
}

enum class NodeGridKind : std::uint8_t {
    Fixed = 0,
    Rows = 1,
    Rows4 = 2,
    Rows20 = 3,
    QkvAppend = 4,
    AttnSplit = 5,
    TailLm = 6,
    MlpGu = 7,
    TailHsFwd = 8,
    TailHsPick = 9,
    TailHsRefine = 10,
    TailStoch = 11,
    GemmQkv = 12,
    GemmGate = 13,
    GemmO = 14,
    MlpDown = 15,
    SleepLora = 16,
    QsaProj = 17,
    QsaScore = 18,
    QsaSelect = 19,
    ShallowPle = 20,
    DStreamerPrep = 21,
};

struct alignas(64) MuseMcuDStreamerScratch {
    std::int32_t token_ids[kMuseMcuMaxRows]{};
    std::uint32_t positions[kMuseMcuMaxRows]{};
    std::uint32_t rope_positions[kMuseMcuMaxRows]{};
    std::uint32_t slots[kMuseMcuMaxRows]{};
    std::uint32_t output_indices[kMuseMcuMaxRows]{};
    std::int32_t sampled_out[kMuseMcuMaxRows]{};
};

struct McuNodeMeta {
    std::uint16_t pc = 0u;
    std::uint16_t layer_idx = 0xFFFFu;
    NodeGridKind kind = NodeGridKind::Fixed;
    std::uint8_t is_swa = 0u;
    std::uint8_t loop_pass = 0u;
    std::uint8_t is_dstreamer = 0u;
};

}

struct MuseGlimmerMcuSession::Impl {
    int device = -1;
    bool initialized = false;
    std::uint32_t layer_count = 0u;
    std::uint32_t plan_node_count = 0u;
    std::uint32_t normal_end_pc = 0u;
    std::uint32_t dstreamer_start_pc = 0u;
    std::uint32_t dstreamer_end_pc = 0u;
    bool has_dstreamer_plan = false;
    bool last_dstreamer_mode = false;
    std::uint32_t last_rows = 0u;
    std::uint32_t last_kv_kind = 0xFFFFFFFFu;
    std::uint32_t last_attn_splits_swa = 0u;
    std::uint32_t last_attn_splits_global = 0u;
    std::uint32_t last_verify_groups = 0u;
    std::uint32_t last_lm_groups = 0u;
    std::uint32_t swa_window = 0u;
    std::uint32_t last_hs_max_unique = 0u;
    bool last_use_verify_shared = false;
    bool last_run_lm = false;
    bool last_use_hs = false;
    bool last_stoch = false;
    std::uint32_t last_loop_passes = 0u;
    bool last_sleep_lora = false;
    bool last_qsa_active = false;
    bool last_shallow_ple = false;
    std::uint32_t last_shallow_layer = 0xFFFFFFFFu;
    bool has_loop_plan = false;
    bool bindings_valid = false;
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_seq_base = 0u;
    std::uint32_t tp_argmax_epoch = 0u;
    std::uint32_t local_q_heads = kMuseMcuQHeads;
    std::uint32_t local_kv_heads = kMuseMcuKvHeads;
    std::uint32_t local_query = kMuseMcuQuery;
    std::uint32_t local_kv = kMuseMcuKv;
    std::uint32_t local_inter = kMuseMcuInter;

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
    MuseMcuDStreamerScratch* host_ds_scratch = nullptr;
    MuseMcuDStreamerScratch* dev_ds_scratch = nullptr;

    bool cached_tail_valid = false;
    const bf16_t* cached_embed_bf16 = nullptr;
    const std::int8_t* cached_embed_i8_codes = nullptr;
    const std::uint16_t* cached_embed_i8_scales = nullptr;
    std::uint32_t cached_embed_vocab = 0u;
    std::uint32_t cached_embed_vocab_offset = 0u;
    const double* cached_rope_inv_freq = nullptr;
    std::uint32_t cached_rope_table_stride = 0u;
    const bf16_t* cached_final_norm = nullptr;
    const std::uint16_t* cached_lm_trellis = nullptr;
    const std::uint16_t* cached_lm_suh = nullptr;
    const std::uint16_t* cached_lm_svh = nullptr;
    std::uint32_t cached_lm_bits = 6u;
    const void* cached_hs_codes = nullptr;
    const std::uint16_t* cached_hs_scales = nullptr;
    std::uint32_t cached_hs_hot = 32u;
    bool cached_use_hs = false;

    std::vector<mcu::McuRuntimeNodeBinding> base_bindings;
    std::vector<mcu::McuRuntimeNodeBinding> host_bindings;
    mcu::McuRuntimeNodeBinding* host_bindings_pinned = nullptr;
    std::size_t host_bindings_pinned_count = 0u;
    std::vector<McuNodeMeta> node_meta;

    Status init(
        int dev,
        const DirectModelState& st,
        const std::vector<MuseGlimmerLayerDesc>& host_layers) {
        if (initialized) return Status::make_ok();
        device = dev;
        bindings_valid = false;
        tp_size = st.tp_size;
        local_q_heads = st.num_attention_heads;
        local_kv_heads = st.num_key_value_heads;
        local_query = st.q_features;
        local_kv = st.kv_features;
        local_inter = st.intermediate_size;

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
            {kVarAttnVerifyK5, kMuseMcuSymAttnVerifyK5},
            {kVarAttnVerifyK4, kMuseMcuSymAttnVerifyK4},
            {kVarGemm5QkvM32, kMuseMcuSymGemm5QkvM32},
            {kVarGemm5GateM32, kMuseMcuSymGemm5GateM32},
            {kVarGemm5OM32, kMuseMcuSymGemm5OM32},
            {kVarGemm4MlpGuM32, kMuseMcuSymGemm4MlpGuM32},
            {kVarGemm4MlpDownM32, kMuseMcuSymGemm4MlpDownM32},
            {kVarTailLmHead6M32, kMuseMcuSymTailLmHead6M32},
            {kVarTailHsFwdM32, kMuseMcuSymTailHsFwdM32},
            {kVarTailHsRefine6M32, kMuseMcuSymTailHsRefine6M32},
            {kVarLoopLoraPrep, kMuseMcuSymLoopLoraPrep},
            {kVarSleepLoraRenorm, kMuseMcuSymSleepLoraRenorm},
            {kVarQsaProj, kMuseMcuSymQsaProj},
            {kVarQsaScore, kMuseMcuSymQsaScore},
            {kVarQsaSelect, kMuseMcuSymQsaSelect},
            {kVarShallowPleInject, kMuseMcuSymShallowPleInject},
            {kVarDStreamerPrep, kMuseMcuSymDStreamerPrep},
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
        has_loop_plan = (layer_count > kMuseMcuDefaultLoopEnd + 1u);
        has_dstreamer_plan = (layer_count >= kDStreamerMaxLayers && tp_size == 1u);
        const std::uint32_t loop_span =
            has_loop_plan ? (kMuseMcuDefaultLoopEnd - kMuseMcuDefaultLoopStart + 1u) : 0u;
        const std::uint32_t loop_largs_count =
            has_loop_plan ? (kMuseMcuMaxLoopExtraPasses * (loop_span + 2u)) : 0u;
        const std::uint32_t dstreamer_largs_count =
            has_dstreamer_plan ? kDStreamerMaxLayers : 0u;
        const std::uint32_t total_largs = layer_count + loop_largs_count + dstreamer_largs_count;
        swa_window = 0u;
        for (const auto& hl : host_layers) {
            if (hl.sliding_window > swa_window) swa_window = hl.sliding_window;
        }
        const std::size_t layers_bytes = host_layers.size() * sizeof(MuseGlimmerLayerDesc);
        const std::size_t largs_bytes = static_cast<std::size_t>(total_largs) * sizeof(MuseMcuLayerNodeArgs);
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
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_ctrl), host_ctrl, 0u)) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_ds_scratch), sizeof(MuseMcuDStreamerScratch),
                                       hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_ds_scratch), host_ds_scratch, 0u)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(muse_glimmer mcu)", hipGetErrorString(alloc_err),
                                     __FILE__, __LINE__);
        }

        std::vector<MuseMcuLayerNodeArgs> h_largs(total_largs);
        for (std::uint32_t l = 0u; l < layer_count; ++l) {
            h_largs[l].dyn = dev_dyn;
            h_largs[l].layer_idx = l;
            h_largs[l].tap_slot = 0xFFFFFFFFu;
            h_largs[l].flags = 0u;
            h_largs[l].aux_slot = 0u;
            for (std::size_t tp = 0u; tp < st.hidden_taps.size(); ++tp) {
                if (st.hidden_taps[tp] == l) {
                    h_largs[l].tap_slot = static_cast<std::uint32_t>(tp);
                    break;
                }
            }
        }
        std::uint32_t cur_larg = layer_count;
        std::array<std::uint32_t, kMuseMcuMaxLoopExtraPasses> loop_entry_larg{};
        std::array<std::uint32_t, kMuseMcuMaxLoopExtraPasses> loop_exit_larg{};
        std::array<std::uint32_t, kMuseMcuMaxLoopExtraPasses> loop_body_larg_base{};
        if (has_loop_plan) {
            for (std::uint32_t p = 0u; p < kMuseMcuMaxLoopExtraPasses; ++p) {
                loop_entry_larg[p] = cur_larg++;
                h_largs[loop_entry_larg[p]].dyn = dev_dyn;
                h_largs[loop_entry_larg[p]].layer_idx = kMuseMcuDefaultLoopEnd;
                h_largs[loop_entry_larg[p]].tap_slot = 0xFFFFFFFFu;
                h_largs[loop_entry_larg[p]].flags = kMuseMcuNodeFlagReadOnlyKv;
                h_largs[loop_entry_larg[p]].aux_slot =
                    ((p * 2u) << 16u) | kMuseMcuDefaultLoopStart;

                loop_body_larg_base[p] = cur_larg;
                for (std::uint32_t l = kMuseMcuDefaultLoopStart; l <= kMuseMcuDefaultLoopEnd; ++l) {
                    auto& la = h_largs[cur_larg++];
                    la.dyn = dev_dyn;
                    la.layer_idx = l;
                    la.tap_slot = 0xFFFFFFFFu;
                    la.flags = kMuseMcuNodeFlagReadOnlyKv;
                    la.aux_slot = p * loop_span + (l - kMuseMcuDefaultLoopStart);
                }

                loop_exit_larg[p] = cur_larg++;
                h_largs[loop_exit_larg[p]].dyn = dev_dyn;
                h_largs[loop_exit_larg[p]].layer_idx = kMuseMcuDefaultLoopEnd;
                h_largs[loop_exit_larg[p]].tap_slot = 0xFFFFFFFFu;
                h_largs[loop_exit_larg[p]].flags = kMuseMcuNodeFlagReadOnlyKv;
                h_largs[loop_exit_larg[p]].aux_slot =
                    ((p * 2u + 1u) << 16u) | (kMuseMcuDefaultLoopEnd + 1u);
            }
        }
        std::uint32_t dstreamer_larg_base = cur_larg;
        if (has_dstreamer_plan) {
            const std::uint32_t ds_first = layer_count - kDStreamerMaxLayers;
            for (std::uint32_t dl = 0u; dl < kDStreamerMaxLayers; ++dl) {
                auto& la = h_largs[cur_larg++];
                la.dyn = dev_dyn;
                la.layer_idx = ds_first + dl;
                la.tap_slot = 0xFFFFFFFFu;
                la.flags = kMuseMcuNodeFlagReadOnlyKv;
                la.aux_slot = dl;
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

        const std::uint32_t ptr_dyn_idx = total_largs;
        const std::uint32_t total_ptrs = total_largs + 1u;

        std::vector<mcu::McuPtrArg> h_ptrs(total_ptrs);
        for (std::uint32_t l = 0u; l < total_largs; ++l) {
            h_ptrs[l].ptr = reinterpret_cast<std::uint64_t>(dev_layer_args + l);
        }
        h_ptrs[ptr_dyn_idx].ptr = reinterpret_cast<std::uint64_t>(dev_dyn);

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
                             std::uint16_t layer_tag = 0xFFFFu,
                             std::uint8_t loop_pass = 0u,
                             std::uint8_t init_enabled = 1u,
                             std::uint8_t is_dstreamer = 0u) -> std::uint16_t {
            const std::uint16_t pc = static_cast<std::uint16_t>(h_plan.size());
            mcu::McuPlanNode n{};
            n.variant_id = var_id;
            n.completion_slot = 0u;
            n.flags = flags;
            n.next = static_cast<std::uint16_t>(pc + 1u);
            h_plan.push_back(n);
            h_src_idx.push_back(ptr_idx);
            mcu::McuRuntimeNodeBinding b{};
            b.enabled = init_enabled;
            b.variant_id = var_id;
            b.variant_override = 0xFFFFFFFFu;
            b.workgroup_count_x = wgx;
            b.workgroup_count_y = 1u;
            b.workgroup_count_z = 1u;
            base_bindings.push_back(b);
            if (kind != NodeGridKind::Fixed || loop_pass != 0u || is_dstreamer != 0u) {
                std::uint32_t resolved_layer = UINT32_MAX;
                if (ptr_idx >= 0 && static_cast<std::size_t>(ptr_idx) < h_largs.size()) {
                    resolved_layer = h_largs[static_cast<std::size_t>(ptr_idx)].layer_idx;
                }
                const std::uint8_t layer_is_swa =
                    (resolved_layer < host_layers.size() &&
                     host_layers[resolved_layer].sliding_window != 0u) ? 1u : 0u;
                node_meta.push_back(McuNodeMeta{pc, layer_tag, kind, layer_is_swa, loop_pass, is_dstreamer});
            }
            return pc;
        };

        const std::uint32_t mlp_gu_splits = (tp_size == 2u) ? 1u : kMuseMcuMlpGuSplits;
        const std::uint32_t qkv_blk_per_split = ((local_query + local_kv + local_kv) >> 4u) >> 2u;
        const std::uint32_t gate_blk_per_split = local_query >> 6u;
        const std::uint32_t mlp_gu_blk_per_split = local_inter >> 5u;
        const std::uint32_t attn_red_per_row = local_q_heads >> 3u;
        const std::uint32_t swiglu_per_row = ((local_inter >> 7u) + 7u) >> 3u;

        for (std::uint32_t l = 0u; l < layer_count; ++l) {
            const std::int32_t lptr = static_cast<std::int32_t>(l);

            if (l == 0u) {
                push_node(kVarPreAttnNormQ4, kHwBar, lptr, 1u, NodeGridKind::Rows);
            }
            push_node(kVarGemm5Qkv, kHwBarChainSig, lptr, qkv_blk_per_split * kMuseMcuQkvSplits, NodeGridKind::GemmQkv);
            push_node(kVarGemm5Gate, kChainLane1, lptr, gate_blk_per_split * kMuseMcuGateSplits, NodeGridKind::GemmGate);
            push_node(kVarQkvRotAppendK5, kChain, lptr, 1u, NodeGridKind::QkvAppend);
            if (host_layers[l].sliding_window == 0u &&
                host_layers[l].global_layer_index < kMuseMcuQsaGlobalLayers) {
                push_node(kVarQsaProj, kHwBar, lptr, (kMuseMcuQsaQHeads + 1u) * 16u, NodeGridKind::QsaProj, 0xFFFFu, 0u, 0u);
                push_node(kVarQsaScore, kHwBar, lptr, kMuseMcuQsaScoreCtas, NodeGridKind::QsaScore, 0xFFFFu, 0u, 0u);
                push_node(kVarQsaSelect, kHwBarChainSig, lptr, 1u, NodeGridKind::QsaSelect, 0xFFFFu, 0u, 0u);
            }
            push_node(kVarAttnSplitK5, kChain, lptr, local_kv_heads * 2u * kMuseMcuAttnSplits, NodeGridKind::AttnSplit);
            push_node(kVarAttnReduceGateQ, kHwBar, lptr, attn_red_per_row, NodeGridKind::Rows4);
            push_node(kVarGemm5O, kHwBarChainSig, lptr, 104u * kMuseMcuOSplits, NodeGridKind::GemmO);
            push_node(kVarPostAttnResPreFfNormQ2, kChain, lptr, 1u, NodeGridKind::Rows);
            push_node(kVarGemm4MlpGu, kHwBar, lptr, mlp_gu_blk_per_split * mlp_gu_splits, NodeGridKind::MlpGu);
            push_node(kVarSwigluQuant, kHwBar, lptr, swiglu_per_row, NodeGridKind::Rows20);
            push_node(kVarGemm4MlpDown, kHwBarChainSig, lptr, 104u * kMuseMcuMlpDownSplits, NodeGridKind::MlpDown);
            push_node(kVarPostFfTapNextPreAttn, kChain, lptr, 1u, NodeGridKind::Rows);
            if (l <= 3u && l + 1u < layer_count) {
                push_node(kVarShallowPleInject, kHwBar, lptr, 1u, NodeGridKind::ShallowPle,
                          static_cast<std::uint16_t>(l), 0u, 0u);
            }

            if (has_loop_plan && l == kMuseMcuDefaultLoopEnd) {
                for (std::uint32_t p = 0u; p < kMuseMcuMaxLoopExtraPasses; ++p) {
                    const std::uint8_t lp_tag = static_cast<std::uint8_t>(p + 1u);
                    push_node(kVarLoopLoraPrep, kHwBar,
                              static_cast<std::int32_t>(loop_entry_larg[p]),
                              1u, NodeGridKind::Rows, 0xFFFFu, lp_tag, 0u);
                    for (std::uint32_t ll = 0u; ll < loop_span; ++ll) {
                        const std::int32_t llptr = static_cast<std::int32_t>(loop_body_larg_base[p] + ll);
                        push_node(kVarGemm5Qkv, kHwBarChainSig, llptr, qkv_blk_per_split * kMuseMcuQkvSplits, NodeGridKind::GemmQkv, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarGemm5Gate, kChainLane1, llptr, gate_blk_per_split * kMuseMcuGateSplits, NodeGridKind::GemmGate, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarQkvRotAppendK5, kChain, llptr, 1u, NodeGridKind::QkvAppend, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarAttnSplitK5, kChain, llptr, local_kv_heads * 2u * kMuseMcuAttnSplits, NodeGridKind::AttnSplit, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarAttnReduceGateQ, kHwBar, llptr, attn_red_per_row, NodeGridKind::Rows4, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarGemm5O, kHwBarChainSig, llptr, 104u * kMuseMcuOSplits, NodeGridKind::GemmO, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarPostAttnResPreFfNormQ2, kChain, llptr, 1u, NodeGridKind::Rows, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarGemm4MlpGu, kHwBar, llptr, mlp_gu_blk_per_split * mlp_gu_splits, NodeGridKind::MlpGu, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarSwigluQuant, kHwBar, llptr, swiglu_per_row, NodeGridKind::Rows20, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarGemm4MlpDown, kHwBarChainSig, llptr, 104u * kMuseMcuMlpDownSplits, NodeGridKind::MlpDown, 0xFFFFu, lp_tag, 0u);
                        push_node(kVarPostFfTapNextPreAttn, kChain, llptr, 1u, NodeGridKind::Rows, 0xFFFFu, lp_tag, 0u);
                    }
                    push_node(kVarLoopLoraPrep, kHwBar,
                              static_cast<std::int32_t>(loop_exit_larg[p]),
                              1u, NodeGridKind::Rows, 0xFFFFu, lp_tag, 0u);
                }
            }
        }

        push_node(kVarSleepLoraRenorm, kHwBar,
                  static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::SleepLora, 0xFFFFu, 0u, 0u);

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
        const std::uint16_t end_pc = push_node(0u, mcu::kMcuNodeEnd, -1, 1u, NodeGridKind::Fixed);
        h_plan[end_pc].next = mcu::kMcuNoNext;
        normal_end_pc = static_cast<std::uint32_t>(h_plan.size());

        dstreamer_start_pc = normal_end_pc;
        dstreamer_end_pc = normal_end_pc;
        if (has_dstreamer_plan) {
            const std::int32_t ds_ptr0 = static_cast<std::int32_t>(dstreamer_larg_base);
            push_node(kVarDStreamerPrep, kHwBar, ds_ptr0, 1u, NodeGridKind::DStreamerPrep, 0xFFFFu, 0u, 1u, 1u);
            for (std::uint32_t dl = 0u; dl < kDStreamerMaxLayers; ++dl) {
                const std::int32_t dptr = static_cast<std::int32_t>(dstreamer_larg_base + dl);
                push_node(kVarGemm5Qkv, kHwBarChainSig, dptr, qkv_blk_per_split * kMuseMcuQkvSplits, NodeGridKind::GemmQkv, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarGemm5Gate, kChainLane1, dptr, gate_blk_per_split * kMuseMcuGateSplits, NodeGridKind::GemmGate, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarQkvRotAppendK5, kChain, dptr, 1u, NodeGridKind::QkvAppend, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarAttnSplitK5, kChain, dptr, local_kv_heads * 2u * kMuseMcuAttnSplits, NodeGridKind::AttnSplit, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarAttnReduceGateQ, kHwBar, dptr, attn_red_per_row, NodeGridKind::Rows4, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarGemm5O, kHwBarChainSig, dptr, 104u * kMuseMcuOSplits, NodeGridKind::GemmO, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarPostAttnResPreFfNormQ2, kChain, dptr, 1u, NodeGridKind::Rows, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarGemm4MlpGu, kHwBar, dptr, mlp_gu_blk_per_split * mlp_gu_splits, NodeGridKind::MlpGu, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarSwigluQuant, kHwBar, dptr, swiglu_per_row, NodeGridKind::Rows20, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarGemm4MlpDown, kHwBarChainSig, dptr, 104u * kMuseMcuMlpDownSplits, NodeGridKind::MlpDown, 0xFFFFu, 0u, 1u, 1u);
                push_node(kVarPostFfTapNextPreAttn, kChain, dptr, 1u, NodeGridKind::Rows, 0xFFFFu, 0u, 1u, 1u);
            }
            push_node(kVarTailLmHead6, kHwBar,
                      static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailLm, 0xFFFFu, 0u, 1u, 1u);
            push_node(kVarTailHsFwd, kHwBarChainSig,
                      static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailHsFwd, 0xFFFFu, 0u, 1u, 1u);
            push_node(kVarTailHsPick, kChain,
                      static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailHsPick, 0xFFFFu, 0u, 1u, 1u);
            push_node(kVarTailHsRefine6, kHwBar,
                      static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::TailHsRefine, 0xFFFFu, 0u, 1u, 1u);
            push_node(kVarTailSampleRewind, kHwBarChainSig,
                      static_cast<std::int32_t>(ptr_dyn_idx), 1u, NodeGridKind::Fixed, 0xFFFFu, 0u, 1u, 1u);
            push_node(0u, mcu::kMcuNodeWaitChain, -1, 1u, NodeGridKind::Fixed, 0xFFFFu, 0u, 1u, 1u);
            const std::uint16_t ds_end = push_node(0u, mcu::kMcuNodeEnd, -1, 1u, NodeGridKind::Fixed, 0xFFFFu, 0u, 1u, 1u);
            h_plan[ds_end].next = mcu::kMcuNoNext;
            dstreamer_end_pc = static_cast<std::uint32_t>(h_plan.size());
        }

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
        set_var(kVarGemm5Qkv, 128u, qkv_blk_per_split * kMuseMcuQkvSplits);
        set_var(kVarGemm5Gate, 128u, gate_blk_per_split * kMuseMcuGateSplits);
        set_var(kVarQkvRotAppendK5, 256u, 1u);
        set_var(kVarQkvRotAppendK4, 256u, 1u);
        set_var(kVarQkvRotAppendBf16, 256u, 1u);
        set_var(kVarAttnSplitK5, 128u, local_kv_heads * kMuseMcuAttnSplits);
        set_var(kVarAttnSplitK4, 128u, local_kv_heads * kMuseMcuAttnSplits);
        set_var(kVarAttnSplitBf16, 256u, local_kv_heads * 2u * kMuseMcuAttnSplits);
        set_var(kVarAttnReduceGateQ, 256u, attn_red_per_row);
        set_var(kVarGemm5O, 128u, 104u * kMuseMcuOSplits);
        set_var(kVarPostAttnResPreFfNormQ2, 512u, 1u);
        set_var(kVarGemm4MlpGu, 128u, mlp_gu_blk_per_split * mlp_gu_splits);
        set_var(kVarSwigluQuant, 256u, swiglu_per_row);
        set_var(kVarGemm4MlpDown, 128u, 104u * kMuseMcuMlpDownSplits);
        set_var(kVarPostFfTapNextPreAttn, 512u, 1u);
        set_var(kVarTailLmHead6, 256u, 1u);
        set_var(kVarTailHsFwd, 256u, 1u);
        set_var(kVarTailHsPick, 256u, 1u);
        set_var(kVarTailHsRefine6, 256u, 1u);
        set_var(kVarTailSampleStochHs, 256u, 1u);
        set_var(kVarTailSampleStochFull, 256u, 1u);
        set_var(kVarTailSampleRewind, 256u, 1u);
        set_var(kVarAttnVerifyK5, 256u, local_kv_heads * kMuseMcuAttnSplits);
        set_var(kVarAttnVerifyK4, 256u, local_kv_heads * kMuseMcuAttnSplits);
        set_var(kVarGemm5QkvM32, 128u, qkv_blk_per_split * kMuseMcuQkvSplits);
        set_var(kVarGemm5GateM32, 128u, gate_blk_per_split * kMuseMcuGateSplits);
        set_var(kVarGemm5OM32, 128u, 104u * kMuseMcuOSplits);
        set_var(kVarGemm4MlpGuM32, 128u, mlp_gu_blk_per_split * mlp_gu_splits);
        set_var(kVarGemm4MlpDownM32, 128u, 104u * kMuseMcuMlpDownSplits);
        set_var(kVarTailLmHead6M32, 256u, 1u);
        set_var(kVarTailHsFwdM32, 256u, 1u);
        set_var(kVarTailHsRefine6M32, 256u, 1u);
        set_var(kVarLoopLoraPrep, 512u, 1u);
        set_var(kVarSleepLoraRenorm, 512u, 1u);
        set_var(kVarQsaProj, 256u, (kMuseMcuQsaQHeads + 1u) * 16u);
        set_var(kVarQsaScore, 256u, kMuseMcuQsaScoreCtas);
        set_var(kVarQsaSelect, 256u, 1u);
        set_var(kVarShallowPleInject, 512u, 1u);
        set_var(kVarDStreamerPrep, 512u, 1u);

        std::array<mcu::GpuMcuRetainedPacket, kMcuVariantCount> h_ret{};
        for (std::uint32_t i = 0u; i < kMcuVariantCount; ++i) h_ret[i] = h_vars[i].packet;

        if (!base_bindings.empty()) {
            const std::size_t bind_bytes =
                base_bindings.size() * sizeof(mcu::McuRuntimeNodeBinding);
            if (hipHostMalloc(reinterpret_cast<void**>(&host_bindings_pinned),
                              bind_bytes, hipHostMallocDefault) != hipSuccess) {
                (void)shutdown();
                return Status::hip_error("hipHostMalloc(muse_glimmer mcu bindings)",
                                         "allocation failed", __FILE__, __LINE__);
            }
            host_bindings_pinned_count = base_bindings.size();
            std::memcpy(host_bindings_pinned, base_bindings.data(), bind_bytes);
        }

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
        if (host_ds_scratch != nullptr) {
            if (hipHostFree(host_ds_scratch) != hipSuccess) {
                note(Status::hip_error("hipHostFree(muse_glimmer dstreamer scratch)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_ds_scratch = nullptr;
            dev_ds_scratch = nullptr;
        }
        if (host_bindings_pinned != nullptr) {
            if (hipHostFree(host_bindings_pinned) != hipSuccess) {
                note(Status::hip_error("hipHostFree(muse_glimmer mcu bindings)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_bindings_pinned = nullptr;
            host_bindings_pinned_count = 0u;
        }
        cached_tail_valid = false;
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
    std::uint32_t num_requests,
    std::uint32_t max_visible_tokens,
    bool kv_is_rotg4,
    std::uint32_t tp_size) noexcept {
    if (rows == 0u || rows > kMuseMcuMaxRows || num_requests == 0u || num_requests > rows) {
        return false;
    }
    const bool has_verify = (rows > num_requests);
    const bool needs_sidecar_mcu =
        global_muse_sidecar_v6().needs_mcu_route() ||
        global_muse_franken_ple().shallow_ple_active() ||
        global_muse_qsa_sidecar().fast_active() ||
        global_muse_kv_bank().mount_active();
    if (!needs_sidecar_mcu &&
        tp_size <= 1u && has_verify && num_requests == 1u &&
        (rows == 16u || max_visible_tokens > 8192u)) {
        return false;
    }
    if (kv_is_rotg4) {
        return true;
    }
    if (has_verify) {
        return max_visible_tokens <= kMuseMcuVerifyMaxVisible;
    }
    return max_visible_tokens <= kMuseMcuDecodeShortMaxVisible;
}

Status pause_muse_glimmer_mcu_resident(const DirectModelState& st) noexcept {
    auto* rt_ptr = st.mcu_session.impl.get();
    if (rt_ptr != nullptr && rt_ptr->initialized) {
        return rt_ptr->session.stop_resident();
    }
    return Status::make_ok();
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
    bool& tail_completed,
    runtime::TpBarrierHook* tp_barrier) {
    executed = false;
    tail_completed = false;
    const bool has_tp_barrier = (tp_barrier != nullptr && ctx.tp_size > 1u);

    auto pause_if_running = [&]() noexcept -> Status {
        auto* rt_ptr = st.mcu_session.impl.get();
        if (rt_ptr != nullptr && rt_ptr->initialized) {
            return rt_ptr->session.stop_resident();
        }
        return Status::make_ok();
    };
    auto decline = [&](bool do_pause) -> Status {
        Status ps = do_pause ? pause_if_running() : Status::make_ok();
        if (has_tp_barrier) {
            auto ag = tp_barrier->agree_on_megakernel(false);
            if (!ag.ok()) return ag.status();
        }
        return ps;
    };

    if (!muse_glimmer_mcu_env_enabled()) return decline(false);
    if (muse_nope_crystal_needs_direct_forward()) return decline(true);

    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    const bool capturing =
        ctx.capturing_graph ||
        (hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
         cap_st != hipStreamCaptureStatusNone);
    if (capturing) return decline(false);

    const bool is_tp2 =
        ctx.tp_size == 2u && st.tp_size == 2u && ctx.tp_rank < 2u &&
        !ctx.tp_active &&
        ctx.tp_fg_my_inbox != nullptr && ctx.tp_fg_peer_inbox != nullptr;
    const bool tp_ok = (ctx.tp_size <= 1u && st.tp_size <= 1u && !ctx.tp_active) || is_tp2;
    const std::uint32_t expected_tp = is_tp2 ? 2u : 1u;
    const std::uint32_t expected_q_heads = kMuseMcuQHeads / expected_tp;
    const std::uint32_t expected_kv_heads = kMuseMcuKvHeads / expected_tp;
    const std::uint32_t expected_query = kMuseMcuQuery / expected_tp;
    const std::uint32_t expected_kv = kMuseMcuKv / expected_tp;
    const std::uint32_t expected_inter = kMuseMcuInter / expected_tp;

    const std::uint32_t kv_dtype = ctx.model_state.kv_dtype;
    const bool is_rotg4 = kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::ROTG4);
    const bool is_bf16 = kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16);
    if (!is_rotg4 && !is_bf16) return decline(true);

    if (!tp_ok ||
        !muse_glimmer_mcu_context_eligible(
            ctx.actual_rows, ctx.num_requests, ctx.spec.max_visible_tokens, is_rotg4, expected_tp) ||
        (ctx.role != runtime::ExecutionRole::Decode && ctx.role != runtime::ExecutionRole::Verify) ||
        ctx.num_prefill_requests != 0u || ctx.mm_embed_count != 0u ||
        ctx.value_trace || ctx.layer_override_count != 0u ||
        ctx.prefix_capture_count != 0u || ctx.mrope_pos_3d != nullptr ||
        st.hidden_taps.size() > kMuseMcuMaxTaps ||
        st.hidden_size != kMuseMcuHidden ||
        st.num_attention_heads != expected_q_heads ||
        st.num_key_value_heads != expected_kv_heads ||
        st.q_features != expected_query ||
        st.kv_features != expected_kv ||
        st.intermediate_size != expected_inter ||
        st.head_dim != kMuseMcuHeadDim || st.layers.empty() ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr ||
        ctx.row_positions == nullptr || ctx.row_sequence_slots == nullptr ||
        ctx.model_state.block_table.block_tables == nullptr) {
        return decline(true);
    }

    std::uint32_t kv_kind = 0u;
    if (is_rotg4) {
        const auto& rkv = ctx.model_state.kv_rotg4;
        const bool sink_ok =
            (rkv.format.sink_tokens == 0u) ||
            ((rkv.format.sink_tokens % 16u) == 0u && rkv.sink_slot_tokens >= 16u);
        if (rkv.k_pool == nullptr ||
            rkv.v_pool == nullptr ||
            rkv.page_tokens != 16u ||
            rkv.kv_heads != expected_kv_heads ||
            rkv.head_dim != kMuseMcuHeadDim ||
            rkv.format.v_bits != 4u ||
            !sink_ok) {
            return decline(true);
        }
        if (rkv.format.k_bits == 5u) kv_kind = 0u;
        else if (rkv.format.k_bits == 4u) kv_kind = 1u;
        else return decline(true);
    } else {
        if (ctx.model_state.kv_bf16.k_pool == nullptr ||
            ctx.model_state.kv_bf16.v_pool == nullptr ||
            ctx.model_state.kv_bf16.page_tokens != 16u ||
            ctx.model_state.kv_bf16.kv_heads != expected_kv_heads ||
            ctx.model_state.kv_bf16.head_dim != kMuseMcuHeadDim) {
            return decline(false);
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
            return decline(false);
        }
        if (is_rotg4) {
            const bool swa_sink_ok =
                (swa_view->kv_rotg4.format.sink_tokens == 0u) ||
                ((swa_view->kv_rotg4.format.sink_tokens % 16u) == 0u &&
                 swa_view->kv_rotg4.sink_slot_tokens >= 16u);
            if (swa_view->kv_rotg4.k_pool == nullptr ||
                swa_view->kv_rotg4.v_pool == nullptr ||
                swa_view->kv_rotg4.page_tokens != 16u ||
                swa_view->kv_rotg4.kv_heads != expected_kv_heads ||
                swa_view->kv_rotg4.head_dim != kMuseMcuHeadDim ||
                swa_view->kv_rotg4.format.k_bits != ctx.model_state.kv_rotg4.format.k_bits ||
                swa_view->kv_rotg4.format.v_bits != 4u ||
                !swa_sink_ok) {
                return decline(true);
            }
        } else {
            if (swa_view->kv_bf16.k_pool == nullptr ||
                swa_view->kv_bf16.v_pool == nullptr ||
                swa_view->kv_bf16.page_tokens != 16u ||
                swa_view->kv_bf16.kv_heads != expected_kv_heads ||
                swa_view->kv_bf16.head_dim != kMuseMcuHeadDim) {
                return decline(false);
            }
        }
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return decline(false);

    auto* rt = st.mcu_session.impl.get();
    if (!rt->initialized || rt->device != device || rt->tp_size != expected_tp) {
        std::vector<MuseGlimmerLayerDesc> descs;
        if (!build_layer_descs(st, ctx.weights, ctx.host_parameters, descs)) {
            return decline(false);
        }
        if (rt->initialized) (void)rt->shutdown();
        Status ist = rt->init(device, st, descs);
        if (!ist.ok()) {
            if (has_tp_barrier) (void)tp_barrier->agree_on_megakernel(false);
            return ist;
        }
    }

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
    if (!use_fused_embed && input_hidden == nullptr) return decline(false);

    for (std::size_t tp = 0u; tp < st.hidden_taps.size(); ++tp) {
        if (ctx.external_outputs[4u + tp] == nullptr) {
            if (has_tp_barrier) (void)tp_barrier->agree_on_megakernel(false);
            return Status::invalid_state("muse_glimmer mcu: null hidden tap", __FILE__, __LINE__);
        }
    }

    if (has_tp_barrier) {
        auto ag = tp_barrier->agree_on_megakernel(true);
        if (!ag.ok()) return ag.status();
        if (!ag.value()) return pause_if_running();
    }

    const auto& lmw = ctx.weights[st.lm_head_weight];
    const auto* final_norm =
        static_cast<const bf16_t*>(ctx.host_parameters[st.final_norm_param].device_ptr);
    const std::uint32_t lm_groups = st.lm_head_rows >> 7u;
    bool is_stochastic = false;
    bool stoch_screen_ok = false;
    const bool outputs_ok = mcu_outputs_eligible(ctx, st.vocab_size, is_stochastic, stoch_screen_ok);
    const bool lm_tp_ok =
        !st.vocab_parallel_lm_head || (is_tp2 && !is_stochastic && ctx.sampled_ids_only);
    const bool can_run_lm =
        outputs_ok &&
        lm_tp_ok &&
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
    dyn.has_tree_mask_dev = ctx.spec.tree_has_mask_dev;
    dyn.slots = ctx.row_sequence_slots;
    dyn.table = ctx.model_state.block_table;
    MuseKvBankStepView bank_view{};
    if (global_muse_kv_bank().mount_active() && ctx.num_requests == 1u) {
        const Status bst = global_muse_kv_bank().prepare_step_view(
            ctx, rt->device, false, stream, bank_view);
        if (!bst.ok()) return bst;
        if (bank_view.active) {
            dyn.table = bank_view.table;
            dyn.global_pos_offset = bank_view.pos_offset;
        }
    }
    if (!bank_view.active && muse_nope_crystal_any_active()) {
        const MuseNopeCrystalMcuView cview = st.nope_crystal_state.mcu_view();
        if (cview.slot != UINT32_MAX) {
            dyn.crystal_slot = cview.slot;
            dyn.crystal_global_drop = cview.global_drop;
            dyn.crystal_swa_floor = cview.swa_floor;
            dyn.crystal_mass_bias = cview.mass_bias;
            dyn.crystal_mass_k = cview.mass_k;
            dyn.crystal_mass_v = cview.mass_v;
        }
    }
    dyn.kv_rotg4 = ctx.model_state.kv_rotg4;
    dyn.kv_bf16 = ctx.model_state.kv_bf16;
    if (swa_view != nullptr) {
        dyn.swa_kv_rotg4 = swa_view->kv_rotg4;
        dyn.swa_kv_bf16 = swa_view->kv_bf16;
        dyn.swa_ring_pages = swa_view->ring_pages;
    }
    std::uint32_t verify_groups = 0u;
    const bool use_verify_shared =
        is_rotg4 &&
        (rows > ctx.num_requests) &&
        build_verify_groups(
            ctx, rows, verify_groups, dyn.verify_group_row_begin, dyn.verify_group_row_count);
    dyn.verify_group_count = use_verify_shared ? verify_groups : 0u;

    const std::uint32_t vis_tok = std::max(ctx.spec.max_visible_tokens, rows);
    const std::uint32_t swa_vis_tok = (rt->swa_window != 0u) ? std::min(vis_tok, rt->swa_window) : vis_tok;
    const std::uint32_t global_vis_tok = vis_tok + dyn.global_pos_offset;
    const std::uint32_t attn_splits_swa =
        choose_mcu_attn_splits(rows, swa_vis_tok, is_rotg4, use_verify_shared, verify_groups, expected_kv_heads);
    const std::uint32_t attn_splits_global =
        choose_mcu_attn_splits(rows, global_vis_tok, is_rotg4, use_verify_shared, verify_groups, expected_kv_heads);

    dyn.kv_is_rotg4 = is_rotg4 ? 1u : 0u;
    dyn.kv_k_bits = is_rotg4 ? ctx.model_state.kv_rotg4.format.k_bits : 4u;
    dyn.attn_splits_swa = attn_splits_swa;
    dyn.attn_splits_global = attn_splits_global;
    dyn.rows = ctx.actual_rows;
    dyn.layer_count = rt->layer_count;
    dyn.rms_norm_eps = st.rms_norm_eps;
    dyn.post_norm_eps = st.post_norm_eps;
    dyn.sm_scale = st.sm_scale;
    dyn.tap_count = static_cast<std::uint32_t>(st.hidden_taps.size());
    for (std::size_t tp = 0u; tp < st.hidden_taps.size(); ++tp) {
        dyn.tap_layers[tp] = st.hidden_taps[tp];
        dyn.tap_outputs[tp] = static_cast<bf16_t*>(ctx.external_outputs[4u + tp]);
    }
    if (st.sparse_state.initialized() && muse_glimmer_sparse_env_enabled()) {
        dyn.sparse_k_min_fp8 = st.sparse_state.k_min_fp8();
        dyn.sparse_k_max_fp8 = st.sparse_state.k_max_fp8();
        dyn.sparse_num_global_layers = st.sparse_state.num_global_layers();
        dyn.sparse_kv_num_pages = st.sparse_state.kv_num_pages();
    }
    dyn.final_norm_param = final_norm;
    dyn.lm_trellis = can_run_lm ? static_cast<const std::uint16_t*>(lmw.payload.exl3.codes) : nullptr;
    dyn.lm_suh = can_run_lm ? static_cast<const std::uint16_t*>(lmw.payload.exl3.suh) : nullptr;
    dyn.lm_svh = can_run_lm ? static_cast<const std::uint16_t*>(lmw.payload.exl3.svh) : nullptr;
    dyn.lm_bits = can_run_lm ? lmw.payload.exl3.ka : 6u;
    dyn.lm_head_rows = st.lm_head_rows;
    dyn.lm_vocab_offset = (is_tp2 && st.vocab_parallel_lm_head) ? st.lm_vocab_offset : 0u;
    dyn.lm_vocab_parallel = (is_tp2 && st.vocab_parallel_lm_head) ? 1u : 0u;
    dyn.lm_argmax_slot = is_tp2 ? (rt->tp_argmax_epoch & 1u) : 0u;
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
    dyn.tp_size = expected_tp;
    dyn.tp_rank = is_tp2 ? ctx.tp_rank : 0u;
    dyn.tp_seq_base = is_tp2 ? rt->tp_seq_base : 0u;
    dyn.local_q_heads = expected_q_heads;
    dyn.local_kv_heads = expected_kv_heads;
    dyn.local_query = expected_query;
    dyn.local_kv = expected_kv;
    dyn.local_inter = expected_inter;
    dyn.tp_my_inbox = is_tp2 ? ctx.tp_fg_my_inbox : nullptr;
    dyn.tp_peer_inbox = is_tp2 ? ctx.tp_fg_peer_inbox : nullptr;
    dyn.tp_aborted = is_tp2 ? ctx.tp_fg4_aborted : nullptr;

    auto& sv6 = global_muse_sidecar_v6();
    const bool sv6_active = sv6.fast_active();
    const bool sv6_single_stream = sv6_active && (ctx.num_requests <= 1u);
    std::uint32_t want_loop_passes = 0u;
    bool want_sleep_lora = false;
    if (sv6_active) {
        const SidecarV6AppliedParams sp6 = sv6.resolve_step_params(rt->device);
        if (sv6_single_stream) {
            dyn.global_attn_scale_mult = sp6.global_attn_scale_mult;
            dyn.ach_prompt_bias = sp6.ach_prompt_bias;
            dyn.ach_prompt_end = sp6.ach_prompt_end;
            dyn.kv_mask_span_count = sp6.kv_mask_span_count;
            for (std::uint32_t i = 0u; i < sp6.kv_mask_span_count; ++i) {
                dyn.kv_mask_begin[i] = sp6.kv_mask_begin[i];
                dyn.kv_mask_end[i] = sp6.kv_mask_end[i];
            }
            dyn.tap_telemetry_enabled = sp6.tap_telemetry_enabled;
            dyn.loop_lora_a = sp6.loop_lora_a;
            dyn.loop_lora_b = sp6.loop_lora_b;
            dyn.loop_lora_rank = sp6.loop_lora_rank;
            dyn.loop_lora_slots = sp6.loop_lora_slots;
            dyn.loop_lora_scale = sp6.loop_lora_scale;
            if (rt->has_loop_plan) {
                want_loop_passes = std::min(sp6.loop_extra_passes, kMuseMcuMaxLoopExtraPasses);
            }
        }
        dyn.sleep_lora_a = sp6.sleep_lora_a;
        dyn.sleep_lora_b = sp6.sleep_lora_b;
        dyn.sleep_lora_rank = sp6.sleep_lora_rank;
        dyn.sleep_lora_slots = sp6.sleep_lora_slots;
        dyn.sleep_lora_scale = sp6.sleep_lora_scale;
        want_sleep_lora = (sp6.sleep_lora_a != nullptr && sp6.sleep_lora_b != nullptr &&
                           sp6.sleep_lora_rank > 0u && sp6.sleep_lora_slots < 8u &&
                           sp6.sleep_lora_scale != 0.0f);
    }

    auto& qsa_rt = global_muse_qsa_sidecar();
    bool want_shallow_ple = false;
    std::uint32_t want_shallow_layer = 0xFFFFFFFFu;
    if (global_muse_franken_ple().shallow_ple_active()) {
        const ShallowPleDeviceView spv = global_muse_franken_ple().prepare_shallow_ple_for_mcu(
            rt->device, token_ids, ctx.row_positions, rows, ctx.num_requests, stream);
        if (spv.e_conv != nullptr && spv.w_val != nullptr && spv.alpha != 0.0f) {
            want_shallow_ple = true;
            want_shallow_layer = spv.inject_layer;
            dyn.shallow_ple_e_conv = spv.e_conv;
            dyn.shallow_ple_w_val = spv.w_val;
            dyn.shallow_ple_w_key = spv.w_key;
            dyn.shallow_ple_w_q = spv.w_q;
            dyn.shallow_ple_dim = spv.ple_dim;
            dyn.shallow_ple_gate_dim = spv.gate_dim;
            dyn.shallow_ple_alpha = spv.alpha;
            dyn.shallow_ple_gate_scale = spv.gate_scale;
            dyn.shallow_ple_gate_bias = spv.gate_bias;
        }
    }
    bool want_qsa = false;
    if (rows == 1u && qsa_rt.fast_active()) {
        const MuseQsaDeviceView qv = qsa_rt.device_view(rt->device);
        if (qv.w_q != nullptr && qv.w_k != nullptr && qv.k_cache_i8 != nullptr) {
            want_qsa = true;
            dyn.qsa_active = 1u;
            dyn.qsa_w_q = qv.w_q;
            dyn.qsa_w_q_scale = qv.w_q_scale;
            dyn.qsa_w_k = qv.w_k;
            dyn.qsa_w_k_scale = qv.w_k_scale;
            dyn.qsa_q_ln = qv.q_ln;
            dyn.qsa_k_ln = qv.k_ln;
            dyn.qsa_head_scale = qv.head_scale;
            dyn.qsa_head_bias = qv.head_bias;
            dyn.qsa_k_cache_i8 = qv.k_cache_i8;
            dyn.qsa_k_cache_scale = qv.k_cache_scale;
            dyn.qsa_k_partial = qv.k_partial;
            dyn.qsa_q_scratch = qv.q_scratch;
            dyn.qsa_score_scratch = qv.score_scratch;
            dyn.qsa_cta_sum_scratch = qv.cta_sum_scratch;
            dyn.qsa_sel_pages = qv.sel_pages;
            dyn.qsa_sel_page_counts = qv.sel_page_counts;
            dyn.qsa_fallback_flags = qv.fallback_flags;
            dyn.qsa_stats = qv.stats;
            dyn.qsa_max_sequences = qv.max_sequences;
            dyn.qsa_max_blocks = qv.max_blocks;
            dyn.qsa_sink_blocks = qv.sink_blocks;
            dyn.qsa_local_blocks = qv.local_blocks;
            dyn.qsa_budget_blocks = qv.budget_blocks;
            dyn.qsa_min_sparse_tokens = qv.min_sparse_tokens;
            dyn.qsa_fallback_mass_th = qv.fallback_mass_th;
            dyn.qsa_force_full_ga = qv.force_full_ga;
        }
    }

    if (global_muse_dstreamer().fast_active() && rt->tp_size == 1u) {
        const auto dsv = global_muse_dstreamer().device_view(rt->device);
        dyn.dstreamer_anchor_hidden = dsv.anchor_hidden;
    }
    if (!is_tp2 && can_run_lm && use_fused_embed) {
        rt->cached_embed_bf16 = dyn.embed_bf16;
        rt->cached_embed_i8_codes = dyn.embed_i8_codes;
        rt->cached_embed_i8_scales = dyn.embed_i8_scales;
        rt->cached_embed_vocab = dyn.embed_vocab;
        rt->cached_embed_vocab_offset = dyn.embed_vocab_offset;
        rt->cached_rope_inv_freq = dyn.rope_inv_freq;
        rt->cached_rope_table_stride = dyn.rope_table_stride;
        rt->cached_final_norm = dyn.final_norm_param;
        rt->cached_lm_trellis = dyn.lm_trellis;
        rt->cached_lm_suh = dyn.lm_suh;
        rt->cached_lm_svh = dyn.lm_svh;
        rt->cached_lm_bits = dyn.lm_bits;
        rt->cached_hs_codes = dyn.hs_codes;
        rt->cached_hs_scales = dyn.hs_scales;
        rt->cached_hs_hot = dyn.hs_hot;
        rt->cached_use_hs = use_head_screen;
        rt->cached_tail_valid = true;
    }

    bool bindings_reloaded = false;
    if (!rt->bindings_valid || rt->last_dstreamer_mode || rt->last_rows != rows || rt->last_kv_kind != kv_kind ||
        rt->last_attn_splits_swa != attn_splits_swa ||
        rt->last_attn_splits_global != attn_splits_global ||
        rt->last_use_verify_shared != use_verify_shared ||
        rt->last_verify_groups != verify_groups ||
        rt->last_run_lm != can_run_lm || rt->last_lm_groups != lm_groups ||
        rt->last_use_hs != use_head_screen || rt->last_hs_max_unique != hs_max_unique ||
        rt->last_stoch != is_stochastic ||
        rt->last_loop_passes != want_loop_passes ||
        rt->last_sleep_lora != want_sleep_lora ||
        rt->last_qsa_active != want_qsa ||
        rt->last_shallow_ple != want_shallow_ple ||
        rt->last_shallow_layer != want_shallow_layer) {
        bindings_reloaded = true;
        if (hipStreamQuery(stream) != hipSuccess) {
            if (const Status wst = rt->session.wait_stream(stream, 10000u); !wst.ok()) {
                rt->initialized = false;
                (void)rt->session.stop_resident();
                return wst;
            }
        }
        rt->host_bindings = rt->base_bindings;
        auto& h_bind = rt->host_bindings;
        const std::uint16_t qkv_var =
            kv_kind == 0u ? kVarQkvRotAppendK5 : (kv_kind == 1u ? kVarQkvRotAppendK4 : kVarQkvRotAppendBf16);
        const std::uint16_t attn_var = use_verify_shared
            ? (kv_kind == 0u ? kVarAttnVerifyK5 : kVarAttnVerifyK4)
            : (kv_kind == 0u ? kVarAttnSplitK5 : (kv_kind == 1u ? kVarAttnSplitK4 : kVarAttnSplitBf16));

        const std::uint32_t attn_red_per_row = rt->local_q_heads >> 3u;
        const std::uint32_t swiglu_per_row = ((rt->local_inter >> 7u) + 7u) >> 3u;
        const std::uint32_t mlp_gu_blk_per_split = rt->local_inter >> 5u;
        const bool use_m32 = (rows > 16u);

        for (const auto& nm : rt->node_meta) {
            auto& b = h_bind[nm.pc];
            if (nm.loop_pass != 0u) {
                b.enabled = (nm.loop_pass <= want_loop_passes) ? 1u : 0u;
            }
            switch (nm.kind) {
                case NodeGridKind::SleepLora:
                    b.enabled = want_sleep_lora ? 1u : 0u;
                    b.workgroup_count_x = rows;
                    break;
                case NodeGridKind::QsaProj:
                    b.enabled = want_qsa ? 1u : 0u;
                    b.workgroup_count_x = (kMuseMcuQsaQHeads + 1u) * 16u;
                    break;
                case NodeGridKind::QsaScore:
                    b.enabled = want_qsa ? 1u : 0u;
                    b.workgroup_count_x = kMuseMcuQsaScoreCtas;
                    break;
                case NodeGridKind::QsaSelect:
                    b.enabled = want_qsa ? 1u : 0u;
                    b.workgroup_count_x = 1u;
                    break;
                case NodeGridKind::ShallowPle:
                    b.enabled = (want_shallow_ple && nm.layer_idx == want_shallow_layer) ? 1u : 0u;
                    b.workgroup_count_x = rows;
                    break;
                case NodeGridKind::DStreamerPrep:
                    b.workgroup_count_x = rows;
                    break;
                case NodeGridKind::Rows:
                    b.workgroup_count_x = rows;
                    break;
                case NodeGridKind::Rows4:
                    b.workgroup_count_x = rows * attn_red_per_row;
                    break;
                case NodeGridKind::Rows20:
                    b.workgroup_count_x = rows * swiglu_per_row;
                    break;
                case NodeGridKind::GemmQkv:
                    b.variant_id = use_m32 ? kVarGemm5QkvM32 : kVarGemm5Qkv;
                    break;
                case NodeGridKind::GemmGate:
                    b.variant_id = use_m32 ? kVarGemm5GateM32 : kVarGemm5Gate;
                    break;
                case NodeGridKind::GemmO:
                    b.variant_id = use_m32 ? kVarGemm5OM32 : kVarGemm5O;
                    break;
                case NodeGridKind::MlpDown:
                    b.variant_id = use_m32 ? kVarGemm4MlpDownM32 : kVarGemm4MlpDown;
                    break;
                case NodeGridKind::QkvAppend:
                    b.variant_id = qkv_var;
                    b.workgroup_count_x = rows;
                    break;
                case NodeGridKind::AttnSplit: {
                    const std::uint32_t sp = (nm.is_swa != 0u) ? attn_splits_swa : attn_splits_global;
                    b.variant_id = attn_var;
                    b.workgroup_count_x = use_verify_shared
                        ? (verify_groups * rt->local_kv_heads * sp)
                        : (is_rotg4
                            ? (rows * rt->local_kv_heads * sp)
                            : (rows * rt->local_kv_heads * 2u * sp));
                    break;
                }
                case NodeGridKind::TailLm:
                    b.enabled = (can_run_lm && !use_head_screen) ? 1u : 0u;
                    b.variant_id = use_m32 ? kVarTailLmHead6M32 : kVarTailLmHead6;
                    b.workgroup_count_x = (can_run_lm && !use_head_screen) ? lm_groups : 1u;
                    break;
                case NodeGridKind::TailHsFwd:
                    b.enabled = use_head_screen ? 1u : 0u;
                    b.variant_id = use_m32 ? kVarTailHsFwdM32 : kVarTailHsFwd;
                    b.workgroup_count_x = use_head_screen ? lm_groups : 1u;
                    break;
                case NodeGridKind::TailHsPick:
                    b.enabled = use_head_screen ? 1u : 0u;
                    b.workgroup_count_x = 1u;
                    break;
                case NodeGridKind::TailHsRefine:
                    b.enabled = use_head_screen ? 1u : 0u;
                    b.variant_id = use_m32 ? kVarTailHsRefine6M32 : kVarTailHsRefine6;
                    b.workgroup_count_x = use_head_screen ? std::max(hs_max_unique, 1u) : 1u;
                    break;
                case NodeGridKind::TailStoch:
                    b.enabled = (can_run_lm && is_stochastic) ? 1u : 0u;
                    b.variant_id = use_head_screen ? kVarTailSampleStochHs : kVarTailSampleStochFull;
                    b.workgroup_count_x = (can_run_lm && is_stochastic) ? rows : 1u;
                    break;
                case NodeGridKind::MlpGu:
                    b.variant_id = use_m32 ? kVarGemm4MlpGuM32 : kVarGemm4MlpGu;
                    b.workgroup_count_x = mlp_gu_blk_per_split * ((rt->tp_size == 2u) ? 1u : kMuseMcuMlpGuSplits);
                    break;
                default:
                    break;
            }
        }
        const std::size_t bind_bytes = h_bind.size() * sizeof(mcu::McuRuntimeNodeBinding);
        const void* bind_src = h_bind.data();
        if (rt->host_bindings_pinned != nullptr && rt->host_bindings_pinned_count >= h_bind.size()) {
            std::memcpy(rt->host_bindings_pinned, h_bind.data(), bind_bytes);
            bind_src = rt->host_bindings_pinned;
        }
        if (hipMemcpyAsync(rt->session.bindings(), bind_src,
                           bind_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(muse_glimmer mcu bindings)", "upload failed",
                                     __FILE__, __LINE__);
        }
        rt->last_rows = rows;
        rt->last_kv_kind = kv_kind;
        rt->last_attn_splits_swa = attn_splits_swa;
        rt->last_attn_splits_global = attn_splits_global;
        rt->last_use_verify_shared = use_verify_shared;
        rt->last_verify_groups = verify_groups;
        rt->last_run_lm = can_run_lm;
        rt->last_lm_groups = lm_groups;
        rt->last_use_hs = use_head_screen;
        rt->last_hs_max_unique = hs_max_unique;
        rt->last_stoch = is_stochastic;
        rt->last_loop_passes = want_loop_passes;
        rt->last_sleep_lora = want_sleep_lora;
        rt->last_qsa_active = want_qsa;
        rt->last_shallow_ple = want_shallow_ple;
        rt->last_shallow_layer = want_shallow_layer;
        rt->last_dstreamer_mode = false;
        rt->bindings_valid = true;
    }

    if (bindings_reloaded || hipStreamQuery(stream) != hipSuccess) {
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
    sig[5] = rt->normal_end_pc;
    sig[6] = 0u;
    std::atomic_ref<std::uint32_t>(sig[0]).store(epoch, std::memory_order_release);

    if (const Status ew = rt->session.wait_epoch_done(epoch, 30000u); !ew.ok()) {
        std::uint32_t dev_err = 0u;
        (void)hipMemcpy(&dev_err, rt->dev_error_word, sizeof(std::uint32_t), hipMemcpyDeviceToHost);
        const auto* hs = rt->session.fsm().host_state();
        std::fprintf(
            stderr,
            "MUSE_MCU_TIMEOUT: rank=%u epoch=%u wait_pc=%u read=%llu write=%llu fault=%u "
            "dev_err=%u rows=%u sp_swa=%u sp_glob=%u reloaded=%u disp=%llu comp=%llu\n",
            dyn.tp_rank, epoch, rt->session.fsm().last_wait_pc(),
            static_cast<unsigned long long>(rt->session.queue().host_consumed_index()),
            static_cast<unsigned long long>(rt->session.queue().host_queued_index()),
            static_cast<unsigned>(rt->session.fsm().fault_code()),
            dev_err, rows, attn_splits_swa, attn_splits_global,
            bindings_reloaded ? 1u : 0u,
            hs ? static_cast<unsigned long long>(hs->dispatches_committed) : 0ull,
            hs ? static_cast<unsigned long long>(hs->completions_observed) : 0ull);
        const Status err = Status::invalid_state("muse_glimmer mcu epoch timed out", __FILE__, __LINE__);
        if (has_tp_barrier) {
            tp_barrier->abort(err);
        }
        rt->initialized = false;
        (void)rt->session.stop_resident();
        return err;
    }

    const std::uint32_t rc = std::atomic_ref<std::uint32_t>(sig[2]).load(std::memory_order_acquire);
    if (rc != 0u) {
        const auto* hs = rt->session.fsm().host_state();
        std::fprintf(stderr, "MUSE_MCU_FSM_ERR: rank=%u rc=%u sup=%u fault=%u fpc=%u fvar=%u\n",
                     dyn.tp_rank, rc, hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                     hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
        const Status err = Status::invalid_state("muse_glimmer mcu fsm error", __FILE__, __LINE__);
        if (has_tp_barrier) {
            tp_barrier->abort(err);
        }
        rt->initialized = false;
        return err;
    }

    if (sv6_single_stream && can_run_lm && rt->host_ctrl != nullptr && (!is_tp2 || dyn.tp_rank == 0u)) {
        std::atomic_thread_fence(std::memory_order_acquire);
        sv6.on_step_completed(*rt->host_ctrl);
    }
    if (is_tp2) {
        const std::uint32_t loop_span =
            rt->has_loop_plan ? (kMuseMcuDefaultLoopEnd - kMuseMcuDefaultLoopStart + 1u) : 0u;
        rt->tp_seq_base += 2u * (rt->layer_count + want_loop_passes * loop_span);
        if (can_run_lm && st.vocab_parallel_lm_head) {
            rt->tp_argmax_epoch += 1u;
        }
    }
    execution::record_physical_launch(1u);
    execution::record_optimized_op();
    executed = true;
    tail_completed = can_run_lm;
    return Status::make_ok();
}

Status run_muse_glimmer_mcu_dstreamer_draft(
    const DirectModelState& st,
    std::uint32_t slot,
    std::uint32_t kv_pos,
    std::int32_t anchor_token,
    std::uint32_t num_drafts,
    const state::SequenceBlockTableDeviceView& table,
    const state::PagedKVPoolRotG4View* kv_rotg4,
    const state::PagedKVPoolBF16View* kv_bf16,
    const state::PagedKVPoolRotG4View* swa_rotg4,
    const state::PagedKVPoolBF16View* swa_bf16,
    std::uint32_t swa_ring_pages,
    bool kv_is_rotg4,
    std::uint32_t kv_k_bits,
    hipStream_t stream,
    std::vector<std::int32_t>& out_drafts,
    double& draft_ms_out) {
    out_drafts.clear();
    draft_ms_out = 0.0;
    auto& ds_ctrl = global_muse_dstreamer();
    if (!ds_ctrl.fast_active() || !st.mcu_session.impl) {
        return Status::make_ok();
    }
    auto* rt = st.mcu_session.impl.get();
    if (!rt->initialized || !rt->has_dstreamer_plan || !rt->cached_tail_valid ||
        rt->host_ds_scratch == nullptr || rt->dev_ds_scratch == nullptr || rt->tp_size != 1u) {
        return Status::make_ok();
    }
    const auto dsv = ds_ctrl.device_view(rt->device);
    if (dsv.pos_emb == nullptr || dsv.lora_a == nullptr || dsv.lora_b == nullptr) {
        return Status::make_ok();
    }
    const std::uint32_t k = std::min<std::uint32_t>({num_drafts, dsv.max_draft_tokens, kMuseMcuMaxRows - 1u});
    if (k == 0u || kv_pos == 0u) return Status::make_ok();
    const std::uint32_t rows = k + 1u;

    const auto t0 = std::chrono::steady_clock::now();
    auto& sc = *rt->host_ds_scratch;
    const std::uint32_t vis_pos = kv_pos - 1u;
    for (std::uint32_t r = 0u; r < rows; ++r) {
        sc.token_ids[r] = (r == 0u) ? anchor_token : dsv.mask_token_id;
        sc.positions[r] = vis_pos;
        sc.rope_positions[r] = kv_pos + r;
        sc.slots[r] = slot;
        sc.output_indices[r] = r;
        sc.sampled_out[r] = 0;
    }

    const std::uint32_t vis_tok = std::max(kv_pos, 1u);
    const std::uint32_t swa_vis_tok = (rt->swa_window != 0u) ? std::min(vis_tok, rt->swa_window) : vis_tok;
    const bool use_verify_shared = kv_is_rotg4;
    const std::uint32_t verify_groups = 1u;
    const std::uint32_t attn_splits_swa =
        choose_mcu_attn_splits(rows, swa_vis_tok, kv_is_rotg4, use_verify_shared, verify_groups, rt->local_kv_heads);
    const std::uint32_t attn_splits_global =
        choose_mcu_attn_splits(rows, vis_tok, kv_is_rotg4, use_verify_shared, verify_groups, rt->local_kv_heads);

    MuseMcuDynamicArgs dyn{};
    dyn.workspace = rt->dev_workspace;
    dyn.token_ids = rt->dev_ds_scratch->token_ids;
    dyn.embed_bf16 = rt->cached_embed_bf16;
    dyn.embed_i8_codes = rt->cached_embed_i8_codes;
    dyn.embed_i8_scales = rt->cached_embed_i8_scales;
    dyn.embed_vocab = rt->cached_embed_vocab;
    dyn.embed_vocab_offset = rt->cached_embed_vocab_offset;
    dyn.use_fused_embed = 1u;
    dyn.layers = rt->dev_layers;
    dyn.rope_inv_freq = rt->cached_rope_inv_freq;
    dyn.rope_table_stride = rt->cached_rope_table_stride;
    dyn.positions = rt->dev_ds_scratch->positions;
    dyn.rope_positions = rt->dev_ds_scratch->rope_positions;
    dyn.slots = rt->dev_ds_scratch->slots;
    dyn.table = table;
    if (kv_rotg4 != nullptr) dyn.kv_rotg4 = *kv_rotg4;
    if (kv_bf16 != nullptr) dyn.kv_bf16 = *kv_bf16;
    if (swa_rotg4 != nullptr) dyn.swa_kv_rotg4 = *swa_rotg4;
    if (swa_bf16 != nullptr) dyn.swa_kv_bf16 = *swa_bf16;
    dyn.swa_ring_pages = swa_ring_pages;
    dyn.kv_is_rotg4 = kv_is_rotg4 ? 1u : 0u;
    dyn.kv_k_bits = kv_k_bits;
    dyn.attn_splits_swa = attn_splits_swa;
    dyn.attn_splits_global = attn_splits_global;
    dyn.verify_group_count = use_verify_shared ? 1u : 0u;
    dyn.verify_group_row_begin[0] = 0u;
    dyn.verify_group_row_count[0] = static_cast<std::uint8_t>(rows);
    dyn.rows = rows;
    dyn.layer_count = rt->layer_count;
    dyn.rms_norm_eps = st.rms_norm_eps;
    dyn.post_norm_eps = st.post_norm_eps;
    dyn.sm_scale = st.sm_scale;
    dyn.final_norm_param = rt->cached_final_norm;
    dyn.lm_trellis = rt->cached_lm_trellis;
    dyn.lm_suh = rt->cached_lm_suh;
    dyn.lm_svh = rt->cached_lm_svh;
    dyn.lm_bits = rt->cached_lm_bits;
    dyn.lm_head_rows = st.lm_head_rows;
    dyn.vocab_size = st.vocab_size;
    dyn.hs_codes = rt->cached_use_hs ? rt->cached_hs_codes : nullptr;
    dyn.hs_scales = rt->cached_use_hs ? rt->cached_hs_scales : nullptr;
    dyn.use_head_screen = rt->cached_use_hs ? 1u : 0u;
    dyn.hs_hot = rt->cached_hs_hot;
    const std::uint32_t hs_max_unique = rt->cached_use_hs
        ? std::min<std::uint32_t>(kMuseMcuHsMaxUnique, rows * rt->cached_hs_hot)
        : 0u;
    dyn.hs_max_unique = hs_max_unique;
    dyn.output_multiplier = st.output_multiplier;
    dyn.final_logit_softcapping = st.final_logit_softcapping;
    dyn.run_lm_head = 1u;
    dyn.write_sampled = 1u;
    dyn.output_rows = rows;
    dyn.output_indices = rt->dev_ds_scratch->output_indices;
    dyn.sampled_out = rt->dev_ds_scratch->sampled_out;
    dyn.ctrl = rt->dev_ctrl;
    dyn.error_word = rt->dev_error_word;
    dyn.tp_size = 1u;
    dyn.local_q_heads = rt->local_q_heads;
    dyn.local_kv_heads = rt->local_kv_heads;
    dyn.local_query = rt->local_query;
    dyn.local_kv = rt->local_kv;
    dyn.local_inter = rt->local_inter;
    dyn.sleep_lora_a = dsv.lora_a;
    dyn.sleep_lora_b = dsv.lora_b;
    dyn.sleep_lora_rank = dsv.lora_rank;
    dyn.sleep_lora_slots = dsv.num_layers * 2u;
    dyn.sleep_lora_scale = dsv.alpha;
    dyn.dstreamer_active = 1u;
    dyn.dstreamer_pos_emb = dsv.pos_emb;
    dyn.dstreamer_cond_a = dsv.cond_a;
    dyn.dstreamer_cond_b = dsv.cond_b;
    dyn.dstreamer_anchor_hidden =
        (dsv.anchor_hidden != nullptr && slot < kDStreamerMaxSlots)
            ? (dsv.anchor_hidden + static_cast<std::size_t>(slot) * kMuseMcuHidden)
            : dsv.anchor_hidden;
    dyn.dstreamer_cond_rank = dsv.cond_rank;
    dyn.dstreamer_mask_token_id = dsv.mask_token_id;
    dyn.dstreamer_alpha = dsv.alpha;

    const std::uint32_t kv_kind = kv_is_rotg4 ? ((kv_k_bits == 4u) ? 1u : 0u) : 2u;
    const std::uint32_t lm_groups = (st.lm_head_rows + 127u) / 128u;
    const bool use_m32 = (rows > 16u);
    const std::uint16_t qkv_var =
        kv_is_rotg4 ? ((kv_k_bits == 4u) ? kVarQkvRotAppendK4 : kVarQkvRotAppendK5)
                    : kVarQkvRotAppendBf16;
    const std::uint16_t attn_var =
        use_verify_shared
            ? ((kv_k_bits == 4u) ? kVarAttnVerifyK4 : kVarAttnVerifyK5)
            : (kv_is_rotg4 ? ((kv_k_bits == 4u) ? kVarAttnSplitK4 : kVarAttnSplitK5)
                           : kVarAttnSplitBf16);
    const std::uint32_t attn_red_per_row = rt->local_q_heads >> 3u;
    const std::uint32_t swiglu_per_row = ((rt->local_inter >> 7u) + 7u) >> 3u;
    const std::uint32_t mlp_gu_blk_per_split = rt->local_inter >> 5u;

    auto& h_bind = rt->host_bindings;
    h_bind = rt->base_bindings;
    for (const McuNodeMeta& nm : rt->node_meta) {
        if (nm.is_dstreamer == 0u) continue;
        auto& b = h_bind[nm.pc];
        switch (nm.kind) {
            case NodeGridKind::DStreamerPrep:
            case NodeGridKind::Rows:
                b.workgroup_count_x = rows;
                break;
            case NodeGridKind::Rows4:
                b.workgroup_count_x = rows * attn_red_per_row;
                break;
            case NodeGridKind::Rows20:
                b.workgroup_count_x = rows * swiglu_per_row;
                break;
            case NodeGridKind::GemmQkv:
                b.variant_id = use_m32 ? kVarGemm5QkvM32 : kVarGemm5Qkv;
                break;
            case NodeGridKind::GemmGate:
                b.variant_id = use_m32 ? kVarGemm5GateM32 : kVarGemm5Gate;
                break;
            case NodeGridKind::GemmO:
                b.variant_id = use_m32 ? kVarGemm5OM32 : kVarGemm5O;
                break;
            case NodeGridKind::MlpDown:
                b.variant_id = use_m32 ? kVarGemm4MlpDownM32 : kVarGemm4MlpDown;
                break;
            case NodeGridKind::QkvAppend:
                b.variant_id = qkv_var;
                b.workgroup_count_x = rows;
                break;
            case NodeGridKind::AttnSplit: {
                const std::uint32_t sp = (nm.is_swa != 0u) ? attn_splits_swa : attn_splits_global;
                b.variant_id = attn_var;
                b.workgroup_count_x = use_verify_shared
                    ? (verify_groups * rt->local_kv_heads * sp)
                    : (kv_is_rotg4 ? (rows * rt->local_kv_heads * sp) : (rows * rt->local_kv_heads * 2u * sp));
                break;
            }
            case NodeGridKind::TailLm:
                b.enabled = (!rt->cached_use_hs) ? 1u : 0u;
                b.variant_id = use_m32 ? kVarTailLmHead6M32 : kVarTailLmHead6;
                b.workgroup_count_x = (!rt->cached_use_hs) ? lm_groups : 1u;
                break;
            case NodeGridKind::TailHsFwd:
                b.enabled = rt->cached_use_hs ? 1u : 0u;
                b.variant_id = use_m32 ? kVarTailHsFwdM32 : kVarTailHsFwd;
                b.workgroup_count_x = rt->cached_use_hs ? lm_groups : 1u;
                break;
            case NodeGridKind::TailHsPick:
                b.enabled = rt->cached_use_hs ? 1u : 0u;
                b.workgroup_count_x = 1u;
                break;
            case NodeGridKind::TailHsRefine:
                b.enabled = rt->cached_use_hs ? 1u : 0u;
                b.variant_id = use_m32 ? kVarTailHsRefine6M32 : kVarTailHsRefine6;
                b.workgroup_count_x = rt->cached_use_hs ? std::max(hs_max_unique, 1u) : 1u;
                break;
            case NodeGridKind::MlpGu:
                b.variant_id = use_m32 ? kVarGemm4MlpGuM32 : kVarGemm4MlpGu;
                b.workgroup_count_x = mlp_gu_blk_per_split * kMuseMcuMlpGuSplits;
                break;
            default:
                break;
        }
    }
    const std::size_t ds_bind_bytes = h_bind.size() * sizeof(mcu::McuRuntimeNodeBinding);
    const void* ds_bind_src = h_bind.data();
    if (rt->host_bindings_pinned != nullptr && rt->host_bindings_pinned_count >= h_bind.size()) {
        std::memcpy(rt->host_bindings_pinned, h_bind.data(), ds_bind_bytes);
        ds_bind_src = rt->host_bindings_pinned;
    }
    if (hipMemcpyAsync(rt->session.bindings(), ds_bind_src,
                       ds_bind_bytes,
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync(dstreamer bindings)", "upload failed", __FILE__, __LINE__);
    }
    rt->last_rows = rows;
    rt->last_kv_kind = kv_kind;
    rt->last_dstreamer_mode = true;
    rt->bindings_valid = false;
    if (const Status wst = rt->session.wait_stream(stream, 10000u); !wst.ok()) {
        return wst;
    }

    *rt->host_dyn = dyn;
    std::atomic_thread_fence(std::memory_order_release);
    if (const Status sst = rt->session.ensure_started(stream); !sst.ok()) {
        return sst;
    }
    const std::uint32_t epoch = rt->session.next_epoch();
    std::uint32_t* sig = rt->session.signals_host();
    sig[3] = rows;
    sig[4] = rt->dstreamer_start_pc;
    sig[5] = rt->dstreamer_end_pc;
    sig[6] = 0u;
    std::atomic_ref<std::uint32_t>(sig[0]).store(epoch, std::memory_order_release);
    if (const Status ew = rt->session.wait_epoch_done(epoch, 15000u); !ew.ok()) {
        return ew;
    }
    const std::uint32_t rc = std::atomic_ref<std::uint32_t>(sig[2]).load(std::memory_order_acquire);
    if (rc != 0u) {
        return Status::invalid_state("muse_glimmer dstreamer mcu fsm error", __FILE__, __LINE__);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    out_drafts.resize(k);
    for (std::uint32_t i = 0u; i < k; ++i) {
        const std::int32_t tid = sc.sampled_out[i + 1u];
        out_drafts[i] = (tid >= 0 && static_cast<std::uint32_t>(tid) < st.vocab_size) ? tid : 0;
    }
    draft_ms_out = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::make_ok();
}

}
