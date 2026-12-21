#include <shelf/core/memory/types.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.h>
#include <shelf/models/qwen4/model/mcu_batch_mtp.h>
#include <shelf/models/qwen4/model/mcu_worker_images.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include <shelf/runtime/execution/weight_table.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace krn = ::shelf::kernel;
namespace mcu = ::shelf::runtime::gpu_mcu;
namespace q4 = ::shelf::qwen4;
namespace qnt = ::shelf::quantization;
namespace rt = ::shelf::runtime;
namespace st = ::shelf::state;

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

::shelf::bf16_t f2bf(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ::shelf::bf16_t{static_cast<uint16_t>(u >> 16u)};
}

float bf2f(::shelf::bf16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b.data) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float max_abs_diff_bf16(const ::shelf::bf16_t* a, const ::shelf::bf16_t* b, std::size_t n) noexcept {
    float md = 0.0f;
    for (std::size_t i = 0u; i < n; ++i) {
        const float d = std::fabs(bf2f(a[i]) - bf2f(b[i]));
        if (d > md) md = d;
    }
    return md;
}

float max_abs_diff_f32(const float* a, const float* b, std::size_t n) noexcept {
    float md = 0.0f;
    for (std::size_t i = 0u; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

struct TreeVerifyEnv {
    static constexpr uint32_t kH = krn::kQwen4_35bHidden;
    static constexpr uint32_t kW = krn::kQwen4_35bWidth;
    static constexpr uint32_t kHc = krn::kQwen4_35bHc;
    static constexpr uint32_t kI = krn::kQwen4_35bMoeInter;
    static constexpr uint32_t kE = krn::kQwen4_35bExperts;
    static constexpr uint32_t kVocab = 64u;
    static constexpr uint32_t kConvDim = krn::kQwen4_35bGdnConvDim;
    static constexpr uint32_t kConvHist = 3u;
    static constexpr uint32_t kValHeads = krn::kQwen4_35bGdnValHeads;
    static constexpr uint32_t kValFeat = krn::kQwen4_35bGdnValFeat;
    static constexpr uint32_t kHeadDim = krn::kQwen4_35bGdnHeadDim;
    static constexpr uint32_t kPleHist = krn::kQwen4_35bPleConvHist;
    static constexpr uint32_t kQsaRatio = krn::kQwen4_35bIdxCompress;
    static constexpr uint32_t kQsaIdxDim = krn::kQwen4_35bIdxHeadDim;
    static constexpr uint32_t kPageTokens = 16u;
    static constexpr uint32_t kSlots = 4u;
    static constexpr uint32_t kPagesPerSlot = 16u;
    static constexpr uint32_t kTotalPages = kSlots * kPagesPerSlot;
    static constexpr uint32_t kQsaMaxBlocks = (kPagesPerSlot * kPageTokens) / kQsaRatio;
    static constexpr uint32_t kMaxM = 16u;
    static constexpr uint32_t kCompactBankRows = 16u;
    static constexpr uint32_t kCompactTotalRows = 32u;
    static constexpr std::size_t kGuardBytes = 1024u * 1024u;
    static constexpr uint8_t kGuardByte = 0x5Au;

    mcu::GpuMcuCuPartition part;
    mcu::GpuMcuAqlQueue queue;
    mcu::GpuMcuAqlCodeObject co_chain[3];
    mcu::GpuMcuAqlCodeObject co_tree[3];
    mcu::GpuMcuKernargRegion ka{};
    uint32_t grid = 0u;
    std::vector<void*> hip_allocs;

    rt::WeightSlot* d_weights = nullptr;
    rt::StaticParameterSlot* d_params = nullptr;
    krn::Qwen4_35bLayerDesc* d_layers = nullptr;
    uint8_t* d_scratch = nullptr;
    krn::Qwen4_35bCtrl* d_ctrl = nullptr;
    krn::Qwen4_35bVerifyCtrl* d_vctrl = nullptr;
    uint32_t* d_err = nullptr;
    mcu::McuBatchMtpVerifyArgs* d_vargs = nullptr;

    int32_t* d_toks = nullptr;
    uint32_t* d_pos = nullptr;
    uint32_t* d_rope_pos = nullptr;
    uint32_t* d_slots = nullptr;
    ::shelf::bf16_t* d_ple_ext = nullptr;
    ::shelf::bf16_t* d_final_out = nullptr;
    ::shelf::bf16_t* d_wide_out = nullptr;

    ::shelf::bf16_t* d_gdn_conv = nullptr;
    float* d_gdn_rec = nullptr;
    ::shelf::bf16_t* d_gdn_conv_hist = nullptr;
    float* d_gdn_compact_delta = nullptr;
    float* d_gdn_compact_k = nullptr;
    float* d_gdn_compact_a = nullptr;

    ::shelf::bf16_t* d_ple_conv = nullptr;
    ::shelf::bf16_t* d_ple_conv_hist = nullptr;

    ::shelf::bf16_t* d_qsa_pooled = nullptr;
    ::shelf::bf16_t* d_qsa_partial = nullptr;
    uint32_t* d_qsa_pool_cnt = nullptr;
    uint32_t* d_qsa_part_cnt = nullptr;
    ::shelf::bf16_t* d_qsa_partial_hist = nullptr;
    uint32_t* d_qsa_cnt_hist = nullptr;
    float* d_qsa_scores = nullptr;

    uint32_t* d_bt = nullptr;
    ::shelf::bf16_t* d_bf16_k = nullptr;
    ::shelf::bf16_t* d_bf16_v = nullptr;
    uint8_t* d_rotg4_k = nullptr;
    uint8_t* d_rotg4_v = nullptr;
    uint8_t* d_fp8_k = nullptr;
    uint8_t* d_fp8_v = nullptr;
    float* d_fp8_ks = nullptr;
    float* d_fp8_vs = nullptr;

    std::vector<::shelf::bf16_t> h_idx_k_norm_w;

    std::size_t gdn_conv_slot_elems = 0u;
    std::size_t gdn_rec_slot_elems = 0u;
    std::size_t ple_conv_layer_elems = 0u;
    std::size_t ple_conv_slot_elems = 0u;
    std::size_t qsa_pooled_slot_elems = 0u;
    std::size_t qsa_partial_slot_elems = 0u;
    std::size_t bf16_kv_elems = 0u;
    std::size_t rotg4_kv_bytes = 0u;
    std::size_t fp8_kv_bytes = 0u;
    std::size_t fp8_sc_elems = 0u;

    void* dev_alloc(std::size_t bytes) {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        hip_allocs.push_back(p);
        return p;
    }

    bool init(int dev) {
        const mcu::GpuMcuWorkerImage img = q4::gpu_mcu_qwen4_batch_mtp_image();
        check(img.data != nullptr && img.bytes > 0u, "batch_mtp image non-empty");
        if (img.data == nullptr || img.bytes == 0u) return false;

        auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, false);
        check(part_r.ok(), "cu partition create");
        if (!part_r.ok()) return false;
        part = part_r.release();
        grid = part.worker_cu_count() * 2u;
        check(grid >= 96u, "active grid >= 96");

        auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
            dev, mcu::AqlQueueOwner::Host, mcu::kAqlDefaultQueueSize,
            part.hsa_worker_cu_mask_view());
        check(q_r.ok(), "aql queue create");
        if (!q_r.ok()) return false;
        queue = q_r.release();

        const char* chain_syms[3] = {
            mcu::kGpuMcuBatchMtpVerifyRotG4Symbol,
            mcu::kGpuMcuBatchMtpVerifyBf16Symbol,
            mcu::kGpuMcuBatchMtpVerifyFp8Symbol,
        };
        const char* tree_syms[3] = {
            mcu::kGpuMcuBatchMtpVerifyTreeM13RotG4Symbol,
            mcu::kGpuMcuBatchMtpVerifyTreeM13Bf16Symbol,
            mcu::kGpuMcuBatchMtpVerifyTreeM13Fp8Symbol,
        };
        std::size_t ka_bytes = static_cast<std::size_t>(mcu::kMcuChainRecOffset) + sizeof(mcu::McuChainRec);
        for (int i = 0; i < 3; ++i) {
            auto r0 = mcu::GpuMcuAqlCodeObject::load_memory(queue, img.data, img.bytes, chain_syms[i]);
            auto r1 = mcu::GpuMcuAqlCodeObject::load_memory(queue, img.data, img.bytes, tree_syms[i]);
            check(r0.ok(), chain_syms[i]);
            check(r1.ok(), tree_syms[i]);
            if (!r0.ok() || !r1.ok()) return false;
            co_chain[i] = r0.release();
            co_tree[i] = r1.release();
            ka_bytes = std::max<std::size_t>(ka_bytes, co_chain[i].metadata().kernarg_segment_size);
            ka_bytes = std::max<std::size_t>(ka_bytes, co_tree[i].metadata().kernarg_segment_size);
        }
        auto ka_r = queue.allocate_kernarg(ka_bytes, 1u);
        check(ka_r.ok(), "allocate kernarg");
        if (!ka_r.ok()) return false;
        ka = ka_r.value();

        uint32_t rng = 0x20261313u;
        auto next_u32 = [&]() -> uint32_t {
            rng = rng * 1664525u + 1013904223u;
            return rng;
        };
        auto next_f = [&](float scale) -> float {
            const float u = static_cast<float>(static_cast<int32_t>(next_u32() >> 8u) - 8388608) / 8388608.0f;
            return u * scale;
        };

        auto make_bf16_weight = [&](uint32_t rows, uint32_t cols, float scale) -> rt::WeightSlot {
            const std::size_t n = static_cast<std::size_t>(rows) * cols;
            std::vector<::shelf::bf16_t> h(n);
            for (std::size_t i = 0u; i < n; ++i) h[i] = f2bf(next_f(scale));
            void* d = dev_alloc(n * sizeof(::shelf::bf16_t));
            check(d != nullptr &&
                  hipMemcpy(d, h.data(), n * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "upload bf16 weight");
            rt::WeightSlot ws{};
            ws.format = qnt::WeightFormat::Bf16;
            ws.rows = rows;
            ws.cols = cols;
            ws.k_padded = cols;
            ws.experts = 1u;
            ws.payload.bf16.data = d;
            ws.payload.bf16.bytes = n * sizeof(::shelf::bf16_t);
            return ws;
        };

        auto make_embed_weight = [&]() -> rt::WeightSlot {
            const std::size_t n = static_cast<std::size_t>(kVocab) * kH;
            std::vector<::shelf::bf16_t> h(n);
            for (uint32_t t = 0u; t < kVocab; ++t) {
                const float sign = ((t & 1u) == 0u) ? 1.0f : -1.0f;
                const float amp = 0.3f + 0.07f * static_cast<float>(t % 9u);
                for (uint32_t c = 0u; c < kH; ++c) {
                    const float band = ((c / 128u) == (t % 16u)) ? (sign * amp * 2.0f) : next_f(0.18f);
                    h[static_cast<std::size_t>(t) * kH + c] = f2bf(band);
                }
            }
            void* d = dev_alloc(n * sizeof(::shelf::bf16_t));
            check(d != nullptr &&
                  hipMemcpy(d, h.data(), n * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "upload embed weight");
            rt::WeightSlot ws{};
            ws.format = qnt::WeightFormat::Bf16;
            ws.rows = kVocab;
            ws.cols = kH;
            ws.k_padded = kH;
            ws.experts = 1u;
            ws.payload.bf16.data = d;
            ws.payload.bf16.bytes = n * sizeof(::shelf::bf16_t);
            return ws;
        };

        auto make_param = [&](std::size_t count, float scale, float bias = 0.0f,
                              std::vector<::shelf::bf16_t>* host_copy = nullptr) -> rt::StaticParameterSlot {
            std::vector<::shelf::bf16_t> h(count);
            for (std::size_t i = 0u; i < count; ++i) h[i] = f2bf(bias + next_f(scale));
            if (host_copy != nullptr) *host_copy = h;
            void* d = dev_alloc(count * sizeof(::shelf::bf16_t));
            check(d != nullptr &&
                  hipMemcpy(d, h.data(), count * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "upload param");
            rt::StaticParameterSlot ps{};
            ps.device_ptr = d;
            return ps;
        };

        const std::size_t zero_exp_bytes = static_cast<std::size_t>(kE) * kI * kH * sizeof(::shelf::bf16_t);
        void* d_zero_experts = dev_alloc(zero_exp_bytes);
        check(d_zero_experts != nullptr && hipMemset(d_zero_experts, 0, zero_exp_bytes) == hipSuccess,
              "alloc zero experts");
        auto make_zero_experts = [&](uint32_t rows, uint32_t cols) -> rt::WeightSlot {
            rt::WeightSlot ws{};
            ws.format = qnt::WeightFormat::Bf16;
            ws.rows = rows;
            ws.cols = cols;
            ws.k_padded = cols;
            ws.experts = kE;
            ws.payload.bf16.data = d_zero_experts;
            ws.payload.bf16.bytes = zero_exp_bytes;
            return ws;
        };

        std::array<rt::WeightSlot, 29> h_weights{};
        h_weights[0] = make_embed_weight();
        h_weights[1] = make_bf16_weight(256u, kW, 0.04f);
        h_weights[2] = make_bf16_weight(kW, 256u, 0.04f);
        h_weights[3] = make_bf16_weight(kHc, kW, 0.04f);
        h_weights[4] = make_bf16_weight(256u, kW, 0.04f);
        h_weights[5] = make_bf16_weight(kW, 256u, 0.04f);
        h_weights[6] = make_bf16_weight(kHc, kW, 0.04f);
        h_weights[7] = make_bf16_weight(256u, kW, 0.04f);
        h_weights[8] = make_bf16_weight(kW, 256u, 0.04f);
        h_weights[9] = make_bf16_weight(kConvDim, kH, 0.05f);
        h_weights[10] = make_bf16_weight(kValFeat, kH, 0.04f);
        h_weights[11] = make_bf16_weight(kValHeads, kH, 0.04f);
        h_weights[12] = make_bf16_weight(kValHeads, kH, 0.04f);
        h_weights[13] = make_bf16_weight(kH, kValFeat, 0.04f);
        h_weights[14] = make_bf16_weight(kE, kH, 0.05f);
        h_weights[15] = make_zero_experts(kI, kH);
        h_weights[16] = make_zero_experts(kI, kH);
        h_weights[17] = make_zero_experts(kH, kI);
        h_weights[18] = make_bf16_weight(1u, kH, 0.1f);
        h_weights[19] = make_bf16_weight(kI, kH, 0.04f);
        h_weights[20] = make_bf16_weight(kI, kH, 0.04f);
        h_weights[21] = make_bf16_weight(kH, kI, 0.04f);
        h_weights[22] = make_bf16_weight(8192u, kH, 0.04f);
        h_weights[23] = make_bf16_weight(512u, kH, 0.04f);
        h_weights[24] = make_bf16_weight(512u, kH, 0.04f);
        h_weights[25] = make_bf16_weight(kH, 4096u, 0.04f);
        h_weights[26] = make_bf16_weight(640u, kH, 0.06f);
        h_weights[27] = make_bf16_weight(kW, kH, 0.04f);
        h_weights[28] = make_bf16_weight(kH, kH, 0.04f);

        std::array<rt::StaticParameterSlot, 15> h_params{
            make_param(kW, 0.05f),
            make_param(kW, 0.05f),
            make_param(kW, 0.05f),
            make_param(static_cast<std::size_t>(kConvDim) * 4u, 0.1f, 0.2f),
            make_param(kValHeads, 0.05f, 0.0f),
            make_param(kValHeads, 0.05f, -1.0f),
            make_param(kHeadDim, 0.05f, 1.0f),
            make_param(256u, 0.05f),
            make_param(256u, 0.05f),
            make_param(128u, 0.05f),
            make_param(128u, 0.05f, 0.0f, &h_idx_k_norm_w),
            make_param(kW, 0.05f),
            make_param(kW, 0.05f),
            make_param(kW, 0.05f),
            make_param(static_cast<std::size_t>(kW) * 4u, 0.1f, 0.15f),
        };

        std::array<krn::Qwen4_35bLayerDesc, 2> h_layers{};
        h_layers[0].is_gdn = 1u;
        h_layers[0].has_ple = 1u;
        h_layers[0].state_index = 0u;
        h_layers[0].ple_state_index = 0u;
        h_layers[0].w_attn_hc_down = 1u;
        h_layers[0].w_attn_hc_up = 2u;
        h_layers[0].w_attn_hc_inject = 3u;
        h_layers[0].p_attn_hc_norm = 0u;
        h_layers[0].w_mlp_hc_down = 4u;
        h_layers[0].w_mlp_hc_up = 5u;
        h_layers[0].w_mlp_hc_inject = 6u;
        h_layers[0].p_mlp_hc_norm = 1u;
        h_layers[0].w_attn0 = 9u;
        h_layers[0].w_attn1 = 10u;
        h_layers[0].w_attn2 = 11u;
        h_layers[0].w_attn3 = 12u;
        h_layers[0].w_attn4 = 13u;
        h_layers[0].p_attn0 = 3u;
        h_layers[0].p_attn1 = 4u;
        h_layers[0].p_attn2 = 5u;
        h_layers[0].p_attn3 = 6u;
        h_layers[0].w_ple_key = 27u;
        h_layers[0].w_ple_val = 28u;
        h_layers[0].p_ple_norm_key = 11u;
        h_layers[0].p_ple_norm_query = 12u;
        h_layers[0].p_ple_norm_conv = 13u;
        h_layers[0].p_ple_conv = 14u;
        h_layers[0].w_router = 14u;
        h_layers[0].w_shared_gate = 18u;
        h_layers[0].w_shared_gate_proj = 19u;
        h_layers[0].w_shared_up_proj = 20u;
        h_layers[0].w_shared_down_proj = 21u;
        h_layers[0].w_gate_experts = 15u;
        h_layers[0].w_up_experts = 16u;
        h_layers[0].w_down_experts = 17u;

        h_layers[1] = h_layers[0];
        h_layers[1].is_gdn = 0u;
        h_layers[1].has_ple = 1u;
        h_layers[1].state_index = 0u;
        h_layers[1].ple_state_index = 1u;
        h_layers[1].w_attn0 = 22u;
        h_layers[1].w_attn1 = 23u;
        h_layers[1].w_attn2 = 24u;
        h_layers[1].w_attn3 = 25u;
        h_layers[1].w_attn4 = 26u;
        h_layers[1].p_attn0 = 7u;
        h_layers[1].p_attn1 = 8u;
        h_layers[1].p_attn2 = 9u;
        h_layers[1].p_attn3 = 10u;

        gdn_conv_slot_elems = static_cast<std::size_t>(kConvHist) * kConvDim;
        gdn_rec_slot_elems = static_cast<std::size_t>(kValHeads) * kHeadDim * kHeadDim;
        ple_conv_layer_elems = static_cast<std::size_t>(kPleHist) * kW;
        ple_conv_slot_elems = 2u * ple_conv_layer_elems;
        qsa_pooled_slot_elems = static_cast<std::size_t>(kQsaMaxBlocks) * kQsaIdxDim;
        qsa_partial_slot_elems = static_cast<std::size_t>(kQsaRatio) * kQsaIdxDim;
        bf16_kv_elems = static_cast<std::size_t>(kTotalPages) * kPageTokens * 2u * 256u;
        rotg4_kv_bytes = static_cast<std::size_t>(kTotalPages) * kPageTokens * 2u * 136u;
        fp8_kv_bytes = static_cast<std::size_t>(kTotalPages) * kPageTokens * 2u * 256u;
        fp8_sc_elems = static_cast<std::size_t>(kTotalPages) * kPageTokens * 2u;

        d_weights = static_cast<rt::WeightSlot*>(dev_alloc(sizeof(h_weights)));
        d_params = static_cast<rt::StaticParameterSlot*>(dev_alloc(sizeof(h_params)));
        d_layers = static_cast<krn::Qwen4_35bLayerDesc*>(dev_alloc(sizeof(h_layers)));
        d_scratch = static_cast<uint8_t*>(dev_alloc(krn::kQwen4_35bVerifyTotalFixedScratchBytes + kGuardBytes));
        d_ctrl = static_cast<krn::Qwen4_35bCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bCtrl)));
        d_vctrl = static_cast<krn::Qwen4_35bVerifyCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bVerifyCtrl)));
        d_err = static_cast<uint32_t*>(dev_alloc(sizeof(uint32_t)));
        d_vargs = static_cast<mcu::McuBatchMtpVerifyArgs*>(dev_alloc(sizeof(mcu::McuBatchMtpVerifyArgs)));

        d_toks = static_cast<int32_t*>(dev_alloc(kMaxM * sizeof(int32_t)));
        d_pos = static_cast<uint32_t*>(dev_alloc(kMaxM * sizeof(uint32_t)));
        d_rope_pos = static_cast<uint32_t*>(dev_alloc(kMaxM * sizeof(uint32_t)));
        d_slots = static_cast<uint32_t*>(dev_alloc(kMaxM * sizeof(uint32_t)));
        d_ple_ext = static_cast<::shelf::bf16_t*>(dev_alloc(kMaxM * kH * sizeof(::shelf::bf16_t)));
        d_final_out = static_cast<::shelf::bf16_t*>(dev_alloc(kMaxM * kH * sizeof(::shelf::bf16_t)));
        d_wide_out = static_cast<::shelf::bf16_t*>(dev_alloc(kMaxM * kW * sizeof(::shelf::bf16_t)));

        d_gdn_conv = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * gdn_conv_slot_elems * sizeof(::shelf::bf16_t)));
        d_gdn_rec = static_cast<float*>(dev_alloc(kSlots * gdn_rec_slot_elems * sizeof(float)));
        d_gdn_conv_hist = static_cast<::shelf::bf16_t*>(dev_alloc(kMaxM * gdn_conv_slot_elems * sizeof(::shelf::bf16_t)));
        d_gdn_compact_delta = static_cast<float*>(dev_alloc(kCompactTotalRows * kValFeat * sizeof(float)));
        d_gdn_compact_k = static_cast<float*>(dev_alloc(kCompactTotalRows * kValFeat * sizeof(float)));
        d_gdn_compact_a = static_cast<float*>(dev_alloc(kCompactTotalRows * kValHeads * sizeof(float)));

        d_ple_conv = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * ple_conv_slot_elems * sizeof(::shelf::bf16_t)));
        d_ple_conv_hist = static_cast<::shelf::bf16_t*>(dev_alloc(2u * kMaxM * ple_conv_layer_elems * sizeof(::shelf::bf16_t)));

        d_qsa_pooled = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * qsa_pooled_slot_elems * sizeof(::shelf::bf16_t)));
        d_qsa_partial = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * qsa_partial_slot_elems * sizeof(::shelf::bf16_t)));
        d_qsa_pool_cnt = static_cast<uint32_t*>(dev_alloc(kSlots * sizeof(uint32_t)));
        d_qsa_part_cnt = static_cast<uint32_t*>(dev_alloc(kSlots * sizeof(uint32_t)));
        d_qsa_partial_hist = static_cast<::shelf::bf16_t*>(dev_alloc(kMaxM * qsa_partial_slot_elems * sizeof(::shelf::bf16_t)));
        d_qsa_cnt_hist = static_cast<uint32_t*>(dev_alloc(kMaxM * 2u * sizeof(uint32_t)));
        d_qsa_scores = static_cast<float*>(dev_alloc(kQsaMaxBlocks * sizeof(float)));

        d_bt = static_cast<uint32_t*>(dev_alloc(kSlots * kPagesPerSlot * sizeof(uint32_t)));
        d_bf16_k = static_cast<::shelf::bf16_t*>(dev_alloc(bf16_kv_elems * sizeof(::shelf::bf16_t)));
        d_bf16_v = static_cast<::shelf::bf16_t*>(dev_alloc(bf16_kv_elems * sizeof(::shelf::bf16_t)));
        d_rotg4_k = static_cast<uint8_t*>(dev_alloc(rotg4_kv_bytes));
        d_rotg4_v = static_cast<uint8_t*>(dev_alloc(rotg4_kv_bytes));
        d_fp8_k = static_cast<uint8_t*>(dev_alloc(fp8_kv_bytes));
        d_fp8_v = static_cast<uint8_t*>(dev_alloc(fp8_kv_bytes));
        d_fp8_ks = static_cast<float*>(dev_alloc(fp8_sc_elems * sizeof(float)));
        d_fp8_vs = static_cast<float*>(dev_alloc(fp8_sc_elems * sizeof(float)));

        if (!d_weights || !d_params || !d_layers || !d_scratch || !d_ctrl || !d_vctrl || !d_err ||
            !d_vargs || !d_toks || !d_pos || !d_rope_pos || !d_slots || !d_ple_ext ||
            !d_final_out || !d_wide_out || !d_gdn_conv || !d_gdn_rec || !d_gdn_conv_hist ||
            !d_gdn_compact_delta || !d_gdn_compact_k || !d_gdn_compact_a ||
            !d_ple_conv || !d_ple_conv_hist || !d_qsa_pooled || !d_qsa_partial ||
            !d_qsa_pool_cnt || !d_qsa_part_cnt || !d_qsa_partial_hist || !d_qsa_cnt_hist ||
            !d_qsa_scores || !d_bt || !d_bf16_k || !d_bf16_v || !d_rotg4_k || !d_rotg4_v ||
            !d_fp8_k || !d_fp8_v || !d_fp8_ks || !d_fp8_vs) {
            check(false, "TreeVerifyEnv device allocations");
            return false;
        }

        std::vector<uint32_t> h_bt(kSlots * kPagesPerSlot);
        for (uint32_t sl = 0u; sl < kSlots; ++sl) {
            for (uint32_t pg = 0u; pg < kPagesPerSlot; ++pg) {
                h_bt[sl * kPagesPerSlot + pg] = sl * kPagesPerSlot + pg;
            }
        }
        check(hipMemcpy(d_weights, h_weights.data(), sizeof(h_weights), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_params, h_params.data(), sizeof(h_params), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_layers, h_layers.data(), sizeof(h_layers), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload static tables");
        return true;
    }

    void shutdown() {
        for (void* p : hip_allocs) (void)hipFree(p);
        hip_allocs.clear();
        for (int i = 0; i < 3; ++i) {
            (void)co_tree[i].shutdown();
            (void)co_chain[i].shutdown();
        }
        (void)queue.shutdown();
        (void)part.shutdown();
    }

    struct StateSnapshot {
        std::vector<::shelf::bf16_t> gdn_conv;
        std::vector<float> gdn_rec;
        std::vector<::shelf::bf16_t> ple_conv;
        std::vector<::shelf::bf16_t> qsa_pooled;
        std::vector<::shelf::bf16_t> qsa_partial;
        std::vector<uint32_t> qsa_pool_cnt;
        std::vector<uint32_t> qsa_part_cnt;
        std::vector<::shelf::bf16_t> bf16_k;
        std::vector<::shelf::bf16_t> bf16_v;
        std::vector<uint8_t> rotg4_k;
        std::vector<uint8_t> rotg4_v;
        std::vector<uint8_t> fp8_k;
        std::vector<uint8_t> fp8_v;
        std::vector<float> fp8_ks;
        std::vector<float> fp8_vs;
    };

    StateSnapshot save_state() {
        StateSnapshot sn{};
        sn.gdn_conv.resize(kSlots * gdn_conv_slot_elems);
        sn.gdn_rec.resize(kSlots * gdn_rec_slot_elems);
        sn.ple_conv.resize(kSlots * ple_conv_slot_elems);
        sn.qsa_pooled.resize(kSlots * qsa_pooled_slot_elems);
        sn.qsa_partial.resize(kSlots * qsa_partial_slot_elems);
        sn.qsa_pool_cnt.resize(kSlots);
        sn.qsa_part_cnt.resize(kSlots);
        sn.bf16_k.resize(bf16_kv_elems);
        sn.bf16_v.resize(bf16_kv_elems);
        sn.rotg4_k.resize(rotg4_kv_bytes);
        sn.rotg4_v.resize(rotg4_kv_bytes);
        sn.fp8_k.resize(fp8_kv_bytes);
        sn.fp8_v.resize(fp8_kv_bytes);
        sn.fp8_ks.resize(fp8_sc_elems);
        sn.fp8_vs.resize(fp8_sc_elems);
        check(hipMemcpy(sn.gdn_conv.data(), d_gdn_conv, sn.gdn_conv.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.gdn_rec.data(), d_gdn_rec, sn.gdn_rec.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.ple_conv.data(), d_ple_conv, sn.ple_conv.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.qsa_pooled.data(), d_qsa_pooled, sn.qsa_pooled.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.qsa_partial.data(), d_qsa_partial, sn.qsa_partial.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.qsa_pool_cnt.data(), d_qsa_pool_cnt, sn.qsa_pool_cnt.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.qsa_part_cnt.data(), d_qsa_part_cnt, sn.qsa_part_cnt.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.bf16_k.data(), d_bf16_k, sn.bf16_k.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.bf16_v.data(), d_bf16_v, sn.bf16_v.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.rotg4_k.data(), d_rotg4_k, sn.rotg4_k.size(), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.rotg4_v.data(), d_rotg4_v, sn.rotg4_v.size(), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.fp8_k.data(), d_fp8_k, sn.fp8_k.size(), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.fp8_v.data(), d_fp8_v, sn.fp8_v.size(), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.fp8_ks.data(), d_fp8_ks, sn.fp8_ks.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(sn.fp8_vs.data(), d_fp8_vs, sn.fp8_vs.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "save state snapshot");
        return sn;
    }

    void restore_state(const StateSnapshot& sn) {
        check(hipMemcpy(d_gdn_conv, sn.gdn_conv.data(), sn.gdn_conv.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_gdn_rec, sn.gdn_rec.data(), sn.gdn_rec.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_ple_conv, sn.ple_conv.data(), sn.ple_conv.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_qsa_pooled, sn.qsa_pooled.data(), sn.qsa_pooled.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_qsa_partial, sn.qsa_partial.data(), sn.qsa_partial.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_qsa_pool_cnt, sn.qsa_pool_cnt.data(), sn.qsa_pool_cnt.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_qsa_part_cnt, sn.qsa_part_cnt.data(), sn.qsa_part_cnt.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_bf16_k, sn.bf16_k.data(), sn.bf16_k.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_bf16_v, sn.bf16_v.data(), sn.bf16_v.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rotg4_k, sn.rotg4_k.data(), sn.rotg4_k.size(), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rotg4_v, sn.rotg4_v.data(), sn.rotg4_v.size(), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_fp8_k, sn.fp8_k.data(), sn.fp8_k.size(), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_fp8_v, sn.fp8_v.data(), sn.fp8_v.size(), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_fp8_ks, sn.fp8_ks.data(), sn.fp8_ks.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_fp8_vs, sn.fp8_vs.data(), sn.fp8_vs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
              "restore state snapshot");
    }

    void reset_all_state() {
        check(hipMemset(d_gdn_conv, 0, kSlots * gdn_conv_slot_elems * sizeof(::shelf::bf16_t)) == hipSuccess &&
              hipMemset(d_gdn_rec, 0, kSlots * gdn_rec_slot_elems * sizeof(float)) == hipSuccess &&
              hipMemset(d_ple_conv, 0, kSlots * ple_conv_slot_elems * sizeof(::shelf::bf16_t)) == hipSuccess &&
              hipMemset(d_qsa_pooled, 0, kSlots * qsa_pooled_slot_elems * sizeof(::shelf::bf16_t)) == hipSuccess &&
              hipMemset(d_qsa_partial, 0, kSlots * qsa_partial_slot_elems * sizeof(::shelf::bf16_t)) == hipSuccess &&
              hipMemset(d_qsa_pool_cnt, 0, kSlots * sizeof(uint32_t)) == hipSuccess &&
              hipMemset(d_qsa_part_cnt, 0, kSlots * sizeof(uint32_t)) == hipSuccess &&
              hipMemset(d_bf16_k, 0, bf16_kv_elems * sizeof(::shelf::bf16_t)) == hipSuccess &&
              hipMemset(d_bf16_v, 0, bf16_kv_elems * sizeof(::shelf::bf16_t)) == hipSuccess &&
              hipMemset(d_rotg4_k, 0, rotg4_kv_bytes) == hipSuccess &&
              hipMemset(d_rotg4_v, 0, rotg4_kv_bytes) == hipSuccess &&
              hipMemset(d_fp8_k, 0, fp8_kv_bytes) == hipSuccess &&
              hipMemset(d_fp8_v, 0, fp8_kv_bytes) == hipSuccess &&
              hipMemset(d_fp8_ks, 0, fp8_sc_elems * sizeof(float)) == hipSuccess &&
              hipMemset(d_fp8_vs, 0, fp8_sc_elems * sizeof(float)) == hipSuccess &&
              hipMemset(d_gdn_compact_delta, 0, kCompactTotalRows * kValFeat * sizeof(float)) == hipSuccess &&
              hipMemset(d_gdn_compact_k, 0, kCompactTotalRows * kValFeat * sizeof(float)) == hipSuccess &&
              hipMemset(d_gdn_compact_a, 0, kCompactTotalRows * kValHeads * sizeof(float)) == hipSuccess,
              "reset all state");
    }

    std::vector<::shelf::bf16_t> make_ple_row(int32_t tok) {
        std::vector<::shelf::bf16_t> out(kH);
        uint32_t h = static_cast<uint32_t>(tok) * 2654435761u + 0x9E3779B9u;
        for (uint32_t c = 0u; c < kH; ++c) {
            h = h * 1664525u + 1013904223u;
            const float u = static_cast<float>(static_cast<int32_t>(h >> 8u) - 8388608) / 8388608.0f;
            out[c] = f2bf(u * 0.4f);
        }
        return out;
    }

    uint32_t dispatch_verify(
        int kv_kind,
        bool is_tree,
        const int32_t* toks,
        const uint32_t* poss,
        const uint32_t* rope_poss,
        const uint32_t* slots,
        const ::shelf::bf16_t* ple_rows,
        uint32_t rows,
        uint32_t qsa_top_k,
        uint32_t gdn_defer_word,
        bool check_guard = true) {
        const uint32_t zero = 0u;
        check(hipMemcpy(d_toks, toks, rows * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_pos, poss, rows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rope_pos, rope_poss, rows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_slots, slots, rows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_ple_ext, ple_rows, static_cast<std::size_t>(rows) * kH * sizeof(::shelf::bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(d_ctrl, 0, sizeof(krn::Qwen4_35bCtrl)) == hipSuccess &&
              hipMemset(d_vctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl)) == hipSuccess &&
              hipMemset(d_scratch, 0, krn::kQwen4_35bVerifyTotalFixedScratchBytes) == hipSuccess &&
              hipMemset(d_scratch + krn::kQwen4_35bVerifyTotalFixedScratchBytes, kGuardByte, kGuardBytes) == hipSuccess &&
              hipMemcpy(d_err, &zero, sizeof(zero), hipMemcpyHostToDevice) == hipSuccess,
              "prepare verify args");

        mcu::McuBatchMtpVerifyArgs h_va{};
        h_va.anchor = nullptr;
        auto& b = h_va.base;
        b.layers = d_layers;
        b.layer_count = 2u;
        b.eps = 1e-6f;
        b.rope_theta = 10000000.0f;
        b.rope_attention_factor = 1.0f;
        b.w_embed = 0u;
        b.w_mixer_down = 7u;
        b.w_mixer_up = 8u;
        b.p_mixer_norm = 2u;
        b.weights = d_weights;
        b.params = d_params;
        b.token_ids = d_toks;
        b.ple_external = d_ple_ext;
        b.positions = d_pos;
        b.rope_positions = d_rope_pos;
        b.slots = d_slots;
        b.final_hidden_out = d_final_out;
        b.wide_hidden_out = d_wide_out;

        b.table.block_tables = d_bt;
        b.table.max_sequences = kSlots;
        b.table.block_table_stride = kPagesPerSlot;

        b.kv_dtype = (kv_kind == 0) ? krn::KVCacheDType::ROTG4
                                    : ((kv_kind == 1) ? krn::KVCacheDType::BF16 : krn::KVCacheDType::FP8_E4M3);
        b.kv_bf16.k_pool = d_bf16_k;
        b.kv_bf16.v_pool = d_bf16_v;
        b.kv_bf16.num_pages = kTotalPages;
        b.kv_bf16.page_tokens = kPageTokens;
        b.kv_bf16.elems_per_token = 2u * 256u;
        b.kv_bf16.elems_per_page = static_cast<std::size_t>(kPageTokens) * 2u * 256u;
        b.kv_bf16.elems_per_layer = bf16_kv_elems;

        if (kv_kind == 0) {
            b.k_rotg4_pool = d_rotg4_k;
            b.v_rotg4_pool = d_rotg4_v;
            b.k_rotg4_pool_mut = d_rotg4_k;
            b.v_rotg4_pool_mut = d_rotg4_v;
            b.rotg4_num_pages = kTotalPages;
            b.rotg4_vram_num_pages = kTotalPages;
            b.rotg4_page_tokens = kPageTokens;
            b.rotg4_kv_heads = 2u;
            b.rotg4_format.k_bits = 4u;
            b.rotg4_format.v_bits = 4u;
            b.rotg4_format.sink_tokens = 16u;
        } else if (kv_kind == 2) {
            b.k_rotg4_pool_mut = d_fp8_k;
            b.v_rotg4_pool_mut = d_fp8_v;
            b.k_rotg4_host_pool_mut = reinterpret_cast<uint8_t*>(d_fp8_ks);
            b.v_rotg4_host_pool_mut = reinterpret_cast<uint8_t*>(d_fp8_vs);
            b.rotg4_num_pages = kTotalPages;
            b.rotg4_vram_num_pages = kTotalPages;
            b.rotg4_page_tokens = kPageTokens;
            b.rotg4_kv_heads = 2u;
        }

        b.gdn_state.conv_base = d_gdn_conv;
        b.gdn_state.recurrent_base = d_gdn_rec;
        b.gdn_state.num_gdn_states = 1u;
        b.gdn_state.max_sequences = kSlots;
        b.gdn_state.conv_history_stride = kConvDim;
        b.gdn_state.conv_layer_stride = gdn_conv_slot_elems;
        b.gdn_state.conv_slot_stride = gdn_conv_slot_elems;
        b.gdn_state.recurrent_layer_stride = gdn_rec_slot_elems;
        b.gdn_state.recurrent_slot_stride = gdn_rec_slot_elems;
        b.gdn_state.conv_dim = kConvDim;
        b.gdn_state.conv_dim_padded = kConvDim;
        b.gdn_state.conv_history = kConvHist;
        b.gdn_state.num_v_heads = kValHeads;
        b.gdn_state.head_k = kHeadDim;
        b.gdn_state.head_v = kHeadDim;

        b.ple_conv_state_base = d_ple_conv;
        b.ple_conv_max_sequences = kSlots;
        b.ple_conv_history_stride = kW;
        b.ple_conv_layer_stride = ple_conv_layer_elems;
        b.ple_conv_slot_stride = ple_conv_slot_elems;
        b.ple_conv_history_store = d_ple_conv_hist;
        b.ple_conv_history_state_stride = static_cast<uint64_t>(kMaxM) * ple_conv_layer_elems;
        b.ple_conv_history_rows = kMaxM;

        b.qsa_state.pooled_base = d_qsa_pooled;
        b.qsa_state.partial_base = d_qsa_partial;
        b.qsa_state.pool_count_base = d_qsa_pool_cnt;
        b.qsa_state.partial_count_base = d_qsa_part_cnt;
        b.qsa_state.num_qsa_states = 1u;
        b.qsa_state.max_sequences = kSlots;
        b.qsa_state.max_blocks = kQsaMaxBlocks;
        b.qsa_state.compress_ratio = kQsaRatio;
        b.qsa_state.head_dim = kQsaIdxDim;
        b.qsa_state.index_dtype = st::QsaIndexDType::BF16;
        b.qsa_state.pooled_layer_stride = qsa_pooled_slot_elems;
        b.qsa_state.pooled_slot_stride = qsa_pooled_slot_elems;
        b.qsa_state.partial_layer_stride = qsa_partial_slot_elems;
        b.qsa_state.partial_slot_stride = qsa_partial_slot_elems;
        b.qsa_state.count_layer_stride = 1u;
        b.qsa_state.count_slot_stride = 1u;

        b.qsa_compress_ratio = kQsaRatio;
        b.qsa_max_blocks = kQsaMaxBlocks;
        b.qsa_top_k = qsa_top_k;
        b.qsa_scale = 1.0f / std::sqrt(static_cast<float>(kQsaIdxDim));
        b.qsa_scores = d_qsa_scores;
        b.qsa_partial_history = d_qsa_partial_hist;
        b.qsa_count_history = d_qsa_cnt_hist;
        b.qsa_history_partial_state_stride = static_cast<uint64_t>(kMaxM) * qsa_partial_slot_elems;
        b.qsa_history_count_state_stride = static_cast<uint64_t>(kMaxM) * 2u;
        b.qsa_history_rows = kMaxM;

        b.ctrl = d_ctrl;
        b.scratch = d_scratch;
        b.error_word = d_err;
        b.rows = rows;
        b.verify_ctrl = d_vctrl;
        b.gdn_conv_history_store = d_gdn_conv_hist;
        b.gdn_conv_history_row_stride = gdn_conv_slot_elems;
        b.gdn_conv_history_capture_rows = kMaxM;
        b.gdn_compact_delta = d_gdn_compact_delta;
        b.gdn_compact_k = d_gdn_compact_k;
        b.gdn_compact_a = d_gdn_compact_a;
        b.gdn_compact_delta_layer_stride = static_cast<uint64_t>(kCompactTotalRows) * kValFeat;
        b.gdn_compact_k_layer_stride = static_cast<uint64_t>(kCompactTotalRows) * kValFeat;
        b.gdn_compact_a_layer_stride = static_cast<uint64_t>(kCompactTotalRows) * kValHeads;
        b.gdn_defer_state_store = gdn_defer_word;

        check(hipMemcpy(d_vargs, &h_va, sizeof(h_va), hipMemcpyHostToDevice) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
              "upload verify args");

        const auto& meta = is_tree ? co_tree[kv_kind].metadata() : co_chain[kv_kind].metadata();
        std::memset(ka.base, 0, ka.actual_size);
        std::memcpy(ka.base, &d_vargs, sizeof(d_vargs));
        mcu::GpuAqlDispatchDesc desc{};
        desc.kernel_object = meta.kernel_object;
        desc.global_work_items_x = grid * 256u;
        desc.workgroup_size_x = 256u;
        desc.private_segment_size = meta.private_segment_size;
        desc.group_segment_size = meta.static_group_segment_size;
        desc.kernarg_address = ka.base;
        check(queue.submit_host_checked(
                  meta, desc, mcu::kDefaultAqlPolicy, ka.slot_stride, sizeof(d_vargs),
                  mcu::AqlHiddenArgsPolicy::Required, true).ok(),
              "submit verify kernel");
        check(queue.drain_after_producer_stop(15000u).ok(), "drain verify kernel");

        uint32_t err_out = 0u;
        check(hipMemcpy(&err_out, d_err, sizeof(err_out), hipMemcpyDeviceToHost) == hipSuccess,
              "read error word");
        if (check_guard) {
            std::vector<uint8_t> guard(kGuardBytes);
            check(hipMemcpy(guard.data(), d_scratch + krn::kQwen4_35bVerifyTotalFixedScratchBytes,
                            kGuardBytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "read scratch guard");
            std::size_t bad = 0u;
            for (uint8_t v : guard) {
                if (v != kGuardByte) ++bad;
            }
            check(bad == 0u, "verify scratch guard intact");
        }
        return err_out;
    }

    void commit_qsa_k_in_host(uint32_t slot, uint32_t pos, const ::shelf::bf16_t* k_in) {
        uint32_t pool_cnt = 0u, part_cnt = 0u;
        check(hipMemcpy(&pool_cnt, d_qsa_pool_cnt + slot, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&part_cnt, d_qsa_part_cnt + slot, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
              "read qsa counts");
        std::vector<::shelf::bf16_t> partial(qsa_partial_slot_elems);
        check(hipMemcpy(partial.data(), d_qsa_partial + static_cast<std::size_t>(slot) * qsa_partial_slot_elems,
                        qsa_partial_slot_elems * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "read qsa partial");
        std::memcpy(partial.data() + static_cast<std::size_t>(part_cnt) * kQsaIdxDim, k_in,
                    kQsaIdxDim * sizeof(::shelf::bf16_t));
        ++part_cnt;
        if (part_cnt == kQsaRatio) {
            float mean[kQsaIdxDim];
            float sq = 0.0f;
            for (uint32_t d = 0u; d < kQsaIdxDim; ++d) {
                float s = 0.0f;
                for (uint32_t i = 0u; i < kQsaRatio; ++i) s += bf2f(partial[i * kQsaIdxDim + d]);
                mean[d] = s / static_cast<float>(kQsaRatio);
                sq += mean[d] * mean[d];
            }
            const float inv = 1.0f / std::sqrt(sq / static_cast<float>(kQsaIdxDim) + 1e-6f);
            float kn[kQsaIdxDim];
            for (uint32_t d = 0u; d < kQsaIdxDim; ++d) {
                kn[d] = bf2f(f2bf((mean[d] * inv) * (1.0f + bf2f(h_idx_k_norm_w[d]))));
            }
            if (pool_cnt < kQsaMaxBlocks) {
                std::vector<::shelf::bf16_t> pooled(kQsaIdxDim);
                const uint32_t start = pos >= (kQsaRatio - 1u) ? (pos - (kQsaRatio - 1u)) : 0u;
                for (uint32_t d = 0u; d < kQsaIdxDim; ++d) {
                    float v = kn[d];
                    if (d < 64u) {
                        const uint32_t j = d & 31u;
                        const float freq = std::pow(10000000.0f, -2.0f * static_cast<float>(j) / 64.0f);
                        const float ang = static_cast<float>(start) * freq;
                        const float c = std::cos(ang);
                        const float sn = std::sin(ang);
                        v = (d < 32u) ? (kn[d] * c - kn[d + 32u] * sn) : (kn[d] * c + kn[d - 32u] * sn);
                    }
                    pooled[d] = f2bf(v);
                }
                check(hipMemcpy(
                          d_qsa_pooled + static_cast<std::size_t>(slot) * qsa_pooled_slot_elems +
                              static_cast<std::size_t>(pool_cnt) * kQsaIdxDim,
                          pooled.data(), kQsaIdxDim * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                      "write qsa pooled block");
                ++pool_cnt;
            }
            part_cnt = 0u;
        }
        check(hipMemcpy(d_qsa_partial + static_cast<std::size_t>(slot) * qsa_partial_slot_elems,
                        partial.data(), qsa_partial_slot_elems * sizeof(::shelf::bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_qsa_pool_cnt + slot, &pool_cnt, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_qsa_part_cnt + slot, &part_cnt, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
              "commit qsa state");
    }
};

void test_1_and_2_parity_and_counterfactual(TreeVerifyEnv& env) {
    constexpr uint32_t kPrefix = 8u;
    constexpr uint32_t kM = krn::kQwen4_35bTreeM13Rows;
    const char* kv_names[3] = {"ROTG4", "BF16", "FP8_E4M3"};

    std::array<int32_t, kM> tree_toks{11, 2, 17, 29, 4, 19, 31, 7, 23, 37, 13, 41, 53};
    std::array<uint32_t, kM> tree_pos{};
    std::array<uint32_t, kM> tree_rope{};
    std::array<uint32_t, kM> tree_slots{};
    std::vector<::shelf::bf16_t> tree_ple(kM * TreeVerifyEnv::kH);
    for (uint32_t m = 0u; m < kM; ++m) {
        tree_pos[m] = kPrefix + m;
        tree_rope[m] = kPrefix + krn::kQwen4_35bTreeM13Depth[m];
        tree_slots[m] = 0u;
        auto pr = env.make_ple_row(tree_toks[m] + static_cast<int32_t>(m) * 3);
        std::memcpy(tree_ple.data() + m * TreeVerifyEnv::kH, pr.data(), TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
    }

    for (int kv_kind = 0; kv_kind < 3; ++kv_kind) {
        env.reset_all_state();
        for (uint32_t p = 0u; p < kPrefix; ++p) {
            const int32_t tok = static_cast<int32_t>((p * 5u + 3u) % TreeVerifyEnv::kVocab);
            const uint32_t sl = 0u;
            auto pr = env.make_ple_row(tok);
            const uint32_t err = env.dispatch_verify(kv_kind, false, &tok, &p, &p, &sl, pr.data(), 1u, 512u, 0u);
            check(err == 0u, "prefix step error == 0");
        }
        const auto pre_root = env.save_state();

        const uint32_t err_tree = env.dispatch_verify(
            kv_kind, true, tree_toks.data(), tree_pos.data(), tree_rope.data(),
            tree_slots.data(), tree_ple.data(), kM, 512u, 1u);
        check(err_tree == 0u, "tree m13 verify error == 0");

        const auto post_tree = env.save_state();
        check(std::memcmp(pre_root.gdn_rec.data(), post_tree.gdn_rec.data(),
                          pre_root.gdn_rec.size() * sizeof(float)) == 0,
              "tree m13 gdn_rec immutable");
        check(std::memcmp(pre_root.gdn_conv.data(), post_tree.gdn_conv.data(),
                          pre_root.gdn_conv.size() * sizeof(::shelf::bf16_t)) == 0,
              "tree m13 gdn_conv immutable");
        check(std::memcmp(pre_root.ple_conv.data(), post_tree.ple_conv.data(),
                          pre_root.ple_conv.size() * sizeof(::shelf::bf16_t)) == 0,
              "tree m13 ple_conv immutable");
        check(std::memcmp(pre_root.qsa_pooled.data(), post_tree.qsa_pooled.data(),
                          pre_root.qsa_pooled.size() * sizeof(::shelf::bf16_t)) == 0 &&
              std::memcmp(pre_root.qsa_partial.data(), post_tree.qsa_partial.data(),
                          pre_root.qsa_partial.size() * sizeof(::shelf::bf16_t)) == 0 &&
              pre_root.qsa_pool_cnt == post_tree.qsa_pool_cnt &&
              pre_root.qsa_part_cnt == post_tree.qsa_part_cnt,
              "tree m13 qsa_state immutable");

        std::vector<::shelf::bf16_t> got_final(kM * TreeVerifyEnv::kH);
        std::vector<::shelf::bf16_t> got_wide(kM * TreeVerifyEnv::kW);
        std::vector<float> got_delta(kM * TreeVerifyEnv::kValFeat);
        std::vector<float> got_k(kM * TreeVerifyEnv::kValFeat);
        std::vector<float> got_a(kM * TreeVerifyEnv::kValHeads);
        std::vector<::shelf::bf16_t> got_gdn_conv_hist(kM * env.gdn_conv_slot_elems);
        std::vector<::shelf::bf16_t> got_ple_hist(2u * TreeVerifyEnv::kMaxM * env.ple_conv_layer_elems);
        std::vector<::shelf::bf16_t> got_qsa_hist(kM * env.qsa_partial_slot_elems);
        check(hipMemcpy(got_final.data(), env.d_final_out, got_final.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_wide.data(), env.d_wide_out, got_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_delta.data(), env.d_gdn_compact_delta, got_delta.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_k.data(), env.d_gdn_compact_k, got_k.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_a.data(), env.d_gdn_compact_a, got_a.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_gdn_conv_hist.data(), env.d_gdn_conv_hist, got_gdn_conv_hist.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_ple_hist.data(), env.d_ple_conv_hist, got_ple_hist.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_qsa_hist.data(), env.d_qsa_partial_hist, got_qsa_hist.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "readback tree m13 outputs");

        float worst_final = 0.0f;
        float worst_wide = 0.0f;
        float worst_delta = 0.0f;
        float worst_k = 0.0f;
        float worst_a = 0.0f;
        float worst_gdn_conv = 0.0f;
        float worst_ple = 0.0f;
        float worst_qsa_kin = 0.0f;

        for (uint32_t leaf = 4u; leaf < kM; ++leaf) {
            const uint32_t path[3] = {0u, krn::kQwen4_35bTreeM13Parent[leaf], leaf};
            env.restore_state(pre_root);
            for (uint32_t d = 0u; d < 3u; ++d) {
                const uint32_t m = path[d];
                const uint32_t p = kPrefix + d;
                const uint32_t sl = 0u;
                const uint32_t part_before = p % TreeVerifyEnv::kQsaRatio;
                const uint32_t err = env.dispatch_verify(
                    kv_kind, false, &tree_toks[m], &p, &p, &sl,
                    tree_ple.data() + m * TreeVerifyEnv::kH, 1u, 512u, 0u);
                check(err == 0u, "ref serial step error == 0");

                std::vector<::shelf::bf16_t> ref_final(TreeVerifyEnv::kH);
                std::vector<::shelf::bf16_t> ref_wide(TreeVerifyEnv::kW);
                std::vector<float> ref_delta(TreeVerifyEnv::kValFeat);
                std::vector<float> ref_k(TreeVerifyEnv::kValFeat);
                std::vector<float> ref_a(TreeVerifyEnv::kValHeads);
                std::vector<::shelf::bf16_t> ref_gdn_conv(env.gdn_conv_slot_elems);
                std::vector<::shelf::bf16_t> ref_ple_conv(env.ple_conv_slot_elems);
                std::vector<::shelf::bf16_t> ref_qsa_part(env.qsa_partial_slot_elems);
                check(hipMemcpy(ref_final.data(), env.d_final_out, ref_final.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ref_wide.data(), env.d_wide_out, ref_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ref_delta.data(), env.d_gdn_compact_delta, ref_delta.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ref_k.data(), env.d_gdn_compact_k, ref_k.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ref_a.data(), env.d_gdn_compact_a, ref_a.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ref_gdn_conv.data(), env.d_gdn_conv, ref_gdn_conv.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ref_ple_conv.data(), env.d_ple_conv, ref_ple_conv.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ref_qsa_part.data(), env.d_qsa_partial, ref_qsa_part.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
                      "readback ref outputs");

                worst_final = std::max(worst_final, max_abs_diff_bf16(
                    got_final.data() + m * TreeVerifyEnv::kH, ref_final.data(), TreeVerifyEnv::kH));
                worst_wide = std::max(worst_wide, max_abs_diff_bf16(
                    got_wide.data() + m * TreeVerifyEnv::kW, ref_wide.data(), TreeVerifyEnv::kW));
                worst_delta = std::max(worst_delta, max_abs_diff_f32(
                    got_delta.data() + m * TreeVerifyEnv::kValFeat, ref_delta.data(), TreeVerifyEnv::kValFeat));
                worst_k = std::max(worst_k, max_abs_diff_f32(
                    got_k.data() + m * TreeVerifyEnv::kValFeat, ref_k.data(), TreeVerifyEnv::kValFeat));
                worst_a = std::max(worst_a, max_abs_diff_f32(
                    got_a.data() + m * TreeVerifyEnv::kValHeads, ref_a.data(), TreeVerifyEnv::kValHeads));
                worst_gdn_conv = std::max(worst_gdn_conv, max_abs_diff_bf16(
                    got_gdn_conv_hist.data() + m * env.gdn_conv_slot_elems, ref_gdn_conv.data(),
                    env.gdn_conv_slot_elems));
                for (uint32_t pl = 0u; pl < 2u; ++pl) {
                    const ::shelf::bf16_t* gp = got_ple_hist.data() +
                        (static_cast<std::size_t>(pl) * TreeVerifyEnv::kMaxM + m) * env.ple_conv_layer_elems;
                    const ::shelf::bf16_t* rp = ref_ple_conv.data() + pl * env.ple_conv_layer_elems;
                    worst_ple = std::max(worst_ple, max_abs_diff_bf16(gp, rp, env.ple_conv_layer_elems));
                }
                worst_qsa_kin = std::max(worst_qsa_kin, max_abs_diff_bf16(
                    got_qsa_hist.data() + m * env.qsa_partial_slot_elems,
                    ref_qsa_part.data() + part_before * TreeVerifyEnv::kQsaIdxDim,
                    TreeVerifyEnv::kQsaIdxDim));
            }
        }

        std::printf("[Test1 %s] max_diff final=%.6f wide=%.6f delta=%.6f k=%.6f a=%.6f gdn_conv=%.6f ple=%.6f qsa_kin=%.6f\n",
                    kv_names[kv_kind], worst_final, worst_wide, worst_delta, worst_k, worst_a,
                    worst_gdn_conv, worst_ple, worst_qsa_kin);
        const float tol = (kv_kind == 0) ? 0.03f : 0.02f;
        check(worst_final < tol, "test1 final_hidden parity");
        check(worst_wide < tol, "test1 wide_hidden parity");
        check(worst_delta < 0.02f, "test1 gdn_compact_delta parity");
        check(worst_k < 0.02f, "test1 gdn_compact_k parity");
        check(worst_a < 0.02f, "test1 gdn_compact_a parity");
        check(worst_gdn_conv < 0.02f, "test1 gdn_conv_history parity");
        check(worst_ple < 0.02f, "test1 ple_conv_history parity");
        check(worst_qsa_kin < 0.02f, "test1 qsa_k_in parity");

        const uint32_t cf_paths[2][3] = {{0u, 1u, 4u}, {0u, 2u, 8u}};
        for (int pi = 0; pi < 2; ++pi) {
            std::array<int32_t, kM> alt_toks = tree_toks;
            std::vector<::shelf::bf16_t> alt_ple = tree_ple;
            for (uint32_t m = 0u; m < kM; ++m) {
                if (m == cf_paths[pi][0] || m == cf_paths[pi][1] || m == cf_paths[pi][2]) continue;
                alt_toks[m] = static_cast<int32_t>((tree_toks[m] + 29u) % TreeVerifyEnv::kVocab);
                auto pr = env.make_ple_row(alt_toks[m] + 100);
                std::memcpy(alt_ple.data() + m * TreeVerifyEnv::kH, pr.data(),
                            TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
            }
            env.restore_state(pre_root);
            const uint32_t err_cf = env.dispatch_verify(
                kv_kind, true, alt_toks.data(), tree_pos.data(), tree_rope.data(),
                tree_slots.data(), alt_ple.data(), kM, 512u, 1u);
            check(err_cf == 0u, "test2 counterfactual verify error == 0");

            std::vector<::shelf::bf16_t> cf_final(kM * TreeVerifyEnv::kH);
            std::vector<::shelf::bf16_t> cf_wide(kM * TreeVerifyEnv::kW);
            std::vector<float> cf_delta(kM * TreeVerifyEnv::kValFeat);
            std::vector<float> cf_k(kM * TreeVerifyEnv::kValFeat);
            std::vector<float> cf_a(kM * TreeVerifyEnv::kValHeads);
            std::vector<::shelf::bf16_t> cf_gdn_conv(kM * env.gdn_conv_slot_elems);
            std::vector<::shelf::bf16_t> cf_ple(2u * TreeVerifyEnv::kMaxM * env.ple_conv_layer_elems);
            std::vector<::shelf::bf16_t> cf_qsa(kM * env.qsa_partial_slot_elems);
            check(hipMemcpy(cf_final.data(), env.d_final_out, cf_final.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(cf_wide.data(), env.d_wide_out, cf_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(cf_delta.data(), env.d_gdn_compact_delta, cf_delta.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(cf_k.data(), env.d_gdn_compact_k, cf_k.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(cf_a.data(), env.d_gdn_compact_a, cf_a.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(cf_gdn_conv.data(), env.d_gdn_conv_hist, cf_gdn_conv.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(cf_ple.data(), env.d_ple_conv_hist, cf_ple.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(cf_qsa.data(), env.d_qsa_partial_hist, cf_qsa.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "readback counterfactual outputs");

            for (uint32_t d = 0u; d < 3u; ++d) {
                const uint32_t m = cf_paths[pi][d];
                check(std::memcmp(got_final.data() + m * TreeVerifyEnv::kH,
                                  cf_final.data() + m * TreeVerifyEnv::kH,
                                  TreeVerifyEnv::kH * sizeof(::shelf::bf16_t)) == 0,
                      "test2 counterfactual bit-exact final_hidden");
                check(std::memcmp(got_wide.data() + m * TreeVerifyEnv::kW,
                                  cf_wide.data() + m * TreeVerifyEnv::kW,
                                  TreeVerifyEnv::kW * sizeof(::shelf::bf16_t)) == 0,
                      "test2 counterfactual bit-exact wide_hidden");
                check(std::memcmp(got_delta.data() + m * TreeVerifyEnv::kValFeat,
                                  cf_delta.data() + m * TreeVerifyEnv::kValFeat,
                                  TreeVerifyEnv::kValFeat * sizeof(float)) == 0,
                      "test2 counterfactual bit-exact gdn_delta");
                check(std::memcmp(got_k.data() + m * TreeVerifyEnv::kValFeat,
                                  cf_k.data() + m * TreeVerifyEnv::kValFeat,
                                  TreeVerifyEnv::kValFeat * sizeof(float)) == 0,
                      "test2 counterfactual bit-exact gdn_k");
                check(std::memcmp(got_a.data() + m * TreeVerifyEnv::kValHeads,
                                  cf_a.data() + m * TreeVerifyEnv::kValHeads,
                                  TreeVerifyEnv::kValHeads * sizeof(float)) == 0,
                      "test2 counterfactual bit-exact gdn_a");
                check(std::memcmp(got_gdn_conv_hist.data() + m * env.gdn_conv_slot_elems,
                                  cf_gdn_conv.data() + m * env.gdn_conv_slot_elems,
                                  env.gdn_conv_slot_elems * sizeof(::shelf::bf16_t)) == 0,
                      "test2 counterfactual bit-exact gdn_conv_hist");
                for (uint32_t pl = 0u; pl < 2u; ++pl) {
                    const std::size_t off = (static_cast<std::size_t>(pl) * TreeVerifyEnv::kMaxM + m) * env.ple_conv_layer_elems;
                    check(std::memcmp(got_ple_hist.data() + off, cf_ple.data() + off,
                                      env.ple_conv_layer_elems * sizeof(::shelf::bf16_t)) == 0,
                          "test2 counterfactual bit-exact ple_hist");
                }
                check(std::memcmp(got_qsa_hist.data() + m * env.qsa_partial_slot_elems,
                                  cf_qsa.data() + m * env.qsa_partial_slot_elems,
                                  TreeVerifyEnv::kQsaIdxDim * sizeof(::shelf::bf16_t)) == 0,
                      "test2 counterfactual bit-exact qsa_k_in");
            }
        }
    }
}

void test_3_qsa_sparse_topk_and_block_boundaries(TreeVerifyEnv& env) {
    constexpr uint32_t kM = krn::kQwen4_35bTreeM13Rows;
    constexpr uint32_t kSparseTopK = 16u;
    const uint32_t test_positions[5] = {128u, 133u, 141u, 142u, 143u};

    std::array<int32_t, kM> tree_toks{5, 9, 14, 21, 3, 18, 27, 12, 33, 44, 6, 39, 58};
    std::vector<::shelf::bf16_t> tree_ple(kM * TreeVerifyEnv::kH);
    for (uint32_t m = 0u; m < kM; ++m) {
        auto pr = env.make_ple_row(tree_toks[m]);
        std::memcpy(tree_ple.data() + m * TreeVerifyEnv::kH, pr.data(), TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
    }

    for (int kv_kind = 0; kv_kind < 3; ++kv_kind) {
        env.reset_all_state();
        uint32_t cur_pos = 0u;
        for (uint32_t root_pos : test_positions) {
            while (cur_pos < root_pos) {
                const int32_t tok = static_cast<int32_t>((cur_pos * 7u + 1u) % TreeVerifyEnv::kVocab);
                const uint32_t sl = 0u;
                auto pr = env.make_ple_row(tok);
                const uint32_t err = env.dispatch_verify(
                    kv_kind, false, &tok, &cur_pos, &cur_pos, &sl, pr.data(), 1u, kSparseTopK, 0u);
                check(err == 0u, "test3 prefix step error == 0");
                ++cur_pos;
            }
            const auto pre_root = env.save_state();

            std::array<uint32_t, kM> poss{};
            std::array<uint32_t, kM> rposs{};
            std::array<uint32_t, kM> slots{};
            for (uint32_t m = 0u; m < kM; ++m) {
                poss[m] = root_pos + m;
                rposs[m] = root_pos + krn::kQwen4_35bTreeM13Depth[m];
                slots[m] = 0u;
            }
            const uint32_t err_t = env.dispatch_verify(
                kv_kind, true, tree_toks.data(), poss.data(), rposs.data(),
                slots.data(), tree_ple.data(), kM, kSparseTopK, 1u);
            check(err_t == 0u, "test3 sparse tree verify error == 0");

            const auto post_t = env.save_state();
            check(std::memcmp(pre_root.qsa_pooled.data(), post_t.qsa_pooled.data(),
                              pre_root.qsa_pooled.size() * sizeof(::shelf::bf16_t)) == 0 &&
                  std::memcmp(pre_root.qsa_partial.data(), post_t.qsa_partial.data(),
                              pre_root.qsa_partial.size() * sizeof(::shelf::bf16_t)) == 0 &&
                  pre_root.qsa_pool_cnt == post_t.qsa_pool_cnt &&
                  pre_root.qsa_part_cnt == post_t.qsa_part_cnt,
                  "test3 sparse tree qsa_state immutable");

            krn::Qwen4_35bVerifyCtrl h_vctrl{};
            check(hipMemcpy(&h_vctrl, env.d_vctrl, sizeof(h_vctrl), hipMemcpyDeviceToHost) == hipSuccess,
                  "test3 readback verify_ctrl");
            for (uint32_t m = 0u; m < kM; ++m) {
                const uint32_t cnt = h_vctrl.qsa_batch_sel_cnt[m];
                check(cnt >= kSparseTopK + 1u && cnt <= kSparseTopK + 3u, "test3 sel_cnt in [top_k+1, top_k+3]");
                auto has_blk = [&](uint32_t target) -> bool {
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        if (h_vctrl.qsa_batch_sel_blocks[m][i] == target) return true;
                    }
                    return false;
                };
                check(has_blk(root_pos / TreeVerifyEnv::kQsaRatio), "test3 root block selected");
                if (m >= 4u) {
                    check(has_blk((root_pos + krn::kQwen4_35bTreeM13Parent[m]) / TreeVerifyEnv::kQsaRatio),
                          "test3 parent block selected");
                }
                if (m >= 1u) {
                    check(has_blk((root_pos + m) / TreeVerifyEnv::kQsaRatio), "test3 self block selected");
                }
            }

            std::vector<::shelf::bf16_t> got_final(kM * TreeVerifyEnv::kH);
            check(hipMemcpy(got_final.data(), env.d_final_out, got_final.size() * sizeof(::shelf::bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "test3 readback final_out");

            if (root_pos % TreeVerifyEnv::kQsaRatio == 0u) {
                const uint32_t path[3] = {0u, 3u, 12u};
                env.restore_state(pre_root);
                float worst = 0.0f;
                for (uint32_t d = 0u; d < 3u; ++d) {
                    const uint32_t m = path[d];
                    const uint32_t p = root_pos + d;
                    const uint32_t sl = 0u;
                    check(env.dispatch_verify(kv_kind, false, &tree_toks[m], &p, &p, &sl,
                                              tree_ple.data() + m * TreeVerifyEnv::kH, 1u, kSparseTopK, 0u) == 0u,
                          "test3 ref serial sparse step");
                    std::vector<::shelf::bf16_t> ref_f(TreeVerifyEnv::kH);
                    check(hipMemcpy(ref_f.data(), env.d_final_out, ref_f.size() * sizeof(::shelf::bf16_t),
                                    hipMemcpyDeviceToHost) == hipSuccess,
                          "test3 readback ref final");
                    worst = std::max(worst, max_abs_diff_bf16(
                        got_final.data() + m * TreeVerifyEnv::kH, ref_f.data(), TreeVerifyEnv::kH));
                }
                check(worst < 0.03f, "test3 sparse top-k exact parity");
            }

            std::array<int32_t, kM> alt_toks = tree_toks;
            std::vector<::shelf::bf16_t> alt_ple = tree_ple;
            for (uint32_t m = 0u; m < kM; ++m) {
                if (m == 0u || m == 3u || m == 12u) continue;
                alt_toks[m] = static_cast<int32_t>((tree_toks[m] + 17u) % TreeVerifyEnv::kVocab);
                auto pr = env.make_ple_row(alt_toks[m] + 200);
                std::memcpy(alt_ple.data() + m * TreeVerifyEnv::kH, pr.data(),
                            TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
            }
            env.restore_state(pre_root);
            check(env.dispatch_verify(kv_kind, true, alt_toks.data(), poss.data(), rposs.data(),
                                      slots.data(), alt_ple.data(), kM, kSparseTopK, 1u) == 0u,
                  "test3 sparse counterfactual verify");
            std::vector<::shelf::bf16_t> cf_final(kM * TreeVerifyEnv::kH);
            check(hipMemcpy(cf_final.data(), env.d_final_out, cf_final.size() * sizeof(::shelf::bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "test3 readback cf final");
            for (uint32_t m : {0u, 3u, 12u}) {
                check(std::memcmp(got_final.data() + m * TreeVerifyEnv::kH,
                                  cf_final.data() + m * TreeVerifyEnv::kH,
                                  TreeVerifyEnv::kH * sizeof(::shelf::bf16_t)) == 0,
                      "test3 sparse counterfactual bit-exact");
            }
            env.restore_state(pre_root);
        }
        std::printf("[Test3 kv=%d] sparse top_k=%u block boundaries PASS\n", kv_kind, kSparseTopK);
    }
}

void test_4_multistep_continuity(TreeVerifyEnv& env) {
    constexpr uint32_t kPrefix = 6u;
    constexpr uint32_t kM = krn::kQwen4_35bTreeM13Rows;
    constexpr int kBf16 = 1;

    env.reset_all_state();
    for (uint32_t p = 0u; p < kPrefix; ++p) {
        const int32_t tok = static_cast<int32_t>((p * 3u + 2u) % TreeVerifyEnv::kVocab);
        const uint32_t sl = 0u;
        auto pr = env.make_ple_row(tok);
        check(env.dispatch_verify(kBf16, false, &tok, &p, &p, &sl, pr.data(), 1u, 512u, 0u) == 0u,
              "test4 prefix step");
    }
    const auto pre_root = env.save_state();

    std::array<int32_t, kM> r1_toks{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
    std::array<uint32_t, kM> r1_pos{};
    std::array<uint32_t, kM> r1_rope{};
    std::array<uint32_t, kM> r1_slots{};
    std::vector<::shelf::bf16_t> r1_ple(kM * TreeVerifyEnv::kH);
    for (uint32_t m = 0u; m < kM; ++m) {
        r1_pos[m] = kPrefix + m;
        r1_rope[m] = kPrefix + krn::kQwen4_35bTreeM13Depth[m];
        r1_slots[m] = 0u;
        auto pr = env.make_ple_row(r1_toks[m]);
        std::memcpy(r1_ple.data() + m * TreeVerifyEnv::kH, pr.data(), TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
    }

    struct AcceptCase {
        const char* name;
        uint32_t len;
        uint32_t nodes[3];
    };
    const AcceptCase cases[] = {
        {"acc0_root", 1u, {0u, 0u, 0u}},
        {"acc1_b1", 2u, {0u, 1u, 0u}},
        {"acc1_b2", 2u, {0u, 2u, 0u}},
        {"acc1_b3", 2u, {0u, 3u, 0u}},
        {"acc2_leaf4", 3u, {0u, 1u, 4u}},
        {"acc2_leaf8", 3u, {0u, 2u, 8u}},
        {"acc2_leaf12", 3u, {0u, 3u, 12u}},
    };

    const int32_t r2_chain_toks[3] = {31, 32, 33};
    std::vector<::shelf::bf16_t> r2_chain_ple(3u * TreeVerifyEnv::kH);
    for (uint32_t i = 0u; i < 3u; ++i) {
        auto pr = env.make_ple_row(r2_chain_toks[i]);
        std::memcpy(r2_chain_ple.data() + i * TreeVerifyEnv::kH, pr.data(),
                    TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
    }

    for (const auto& ac : cases) {
        env.restore_state(pre_root);
        check(env.dispatch_verify(kBf16, true, r1_toks.data(), r1_pos.data(), r1_rope.data(),
                                  r1_slots.data(), r1_ple.data(), kM, 512u, 1u) == 0u,
              "test4 round1 tree");

        const uint32_t last_node = ac.nodes[ac.len - 1u];
        uint32_t row_mask = 0u;
        for (uint32_t k = 0u; k < ac.len; ++k) row_mask |= (1u << ac.nodes[k]);

        check(hipMemcpy(env.d_gdn_conv,
                        env.d_gdn_conv_hist + static_cast<std::size_t>(last_node) * env.gdn_conv_slot_elems,
                        env.gdn_conv_slot_elems * sizeof(::shelf::bf16_t), hipMemcpyDeviceToDevice) == hipSuccess,
              "test4 restore gdn_conv");
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            check(hipMemcpy(env.d_ple_conv + pl * env.ple_conv_layer_elems,
                            env.d_ple_conv_hist + (static_cast<std::size_t>(pl) * TreeVerifyEnv::kMaxM + last_node) *
                                                      env.ple_conv_layer_elems,
                            env.ple_conv_layer_elems * sizeof(::shelf::bf16_t), hipMemcpyDeviceToDevice) == hipSuccess,
                  "test4 restore ple_conv");
        }
        std::vector<::shelf::bf16_t> kv_k(env.bf16_kv_elems), kv_v(env.bf16_kv_elems);
        check(hipMemcpy(kv_k.data(), env.d_bf16_k, kv_k.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(kv_v.data(), env.d_bf16_v, kv_v.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "test4 read bf16 kv");
        auto kv_tok_off = [&](uint32_t pos) -> std::size_t {
            const uint32_t pg = pos / TreeVerifyEnv::kPageTokens;
            const uint32_t off = pos % TreeVerifyEnv::kPageTokens;
            return (static_cast<std::size_t>(pg) * TreeVerifyEnv::kPageTokens + off) * 512u;
        };
        for (uint32_t k = 1u; k < ac.len; ++k) {
            const std::size_t src = kv_tok_off(kPrefix + ac.nodes[k]);
            const std::size_t dst = kv_tok_off(kPrefix + k);
            std::memcpy(kv_k.data() + dst, kv_k.data() + src, 512u * sizeof(::shelf::bf16_t));
            std::memcpy(kv_v.data() + dst, kv_v.data() + src, 512u * sizeof(::shelf::bf16_t));
        }
        check(hipMemcpy(env.d_bf16_k, kv_k.data(), kv_k.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(env.d_bf16_v, kv_v.data(), kv_v.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "test4 write compacted kv");

        std::vector<::shelf::bf16_t> qsa_hist(kM * env.qsa_partial_slot_elems);
        check(hipMemcpy(qsa_hist.data(), env.d_qsa_partial_hist, qsa_hist.size() * sizeof(::shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "test4 read qsa_partial_hist");
        for (uint32_t k = 0u; k < ac.len; ++k) {
            env.commit_qsa_k_in_host(0u, kPrefix + k, qsa_hist.data() + ac.nodes[k] * env.qsa_partial_slot_elems);
        }

        const uint32_t next_pos = kPrefix + ac.len;
        const uint32_t r2_pos[3] = {next_pos, next_pos + 1u, next_pos + 2u};
        const uint32_t r2_slots[3] = {0u, 0u, 0u};
        const uint32_t defer_r2 = (1u << 4u) | (row_mask << 16u);
        check(env.dispatch_verify(kBf16, false, r2_chain_toks, r2_pos, r2_pos, r2_slots,
                                  r2_chain_ple.data(), 3u, 512u, defer_r2) == 0u,
              "test4 round2 chain verify");

        std::vector<::shelf::bf16_t> got_r2_final(3u * TreeVerifyEnv::kH);
        std::vector<float> got_r2_rec(env.gdn_rec_slot_elems);
        check(hipMemcpy(got_r2_final.data(), env.d_final_out, got_r2_final.size() * sizeof(::shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_r2_rec.data(), env.d_gdn_rec, got_r2_rec.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "test4 read round2 chain outputs");

        env.restore_state(pre_root);
        for (uint32_t k = 0u; k < ac.len; ++k) {
            const uint32_t p = kPrefix + k;
            const uint32_t sl = 0u;
            check(env.dispatch_verify(kBf16, false, &r1_toks[ac.nodes[k]], &p, &p, &sl,
                                      r1_ple.data() + ac.nodes[k] * TreeVerifyEnv::kH, 1u, 512u, 0u) == 0u,
                  "test4 ref r1 step");
        }
        std::vector<::shelf::bf16_t> ref_r2_final(3u * TreeVerifyEnv::kH);
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t p = next_pos + i;
            const uint32_t sl = 0u;
            check(env.dispatch_verify(kBf16, false, &r2_chain_toks[i], &p, &p, &sl,
                                      r2_chain_ple.data() + i * TreeVerifyEnv::kH, 1u, 512u, 0u) == 0u,
                  "test4 ref r2 step");
            check(hipMemcpy(ref_r2_final.data() + i * TreeVerifyEnv::kH, env.d_final_out,
                            TreeVerifyEnv::kH * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "test4 read ref r2 final");
        }
        std::vector<float> ref_r2_rec(env.gdn_rec_slot_elems);
        check(hipMemcpy(ref_r2_rec.data(), env.d_gdn_rec, ref_r2_rec.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "test4 read ref r2 rec");

        const float diff_final = max_abs_diff_bf16(got_r2_final.data(), ref_r2_final.data(), 3u * TreeVerifyEnv::kH);
        const float diff_rec = max_abs_diff_f32(got_r2_rec.data(), ref_r2_rec.data(), env.gdn_rec_slot_elems);
        std::printf("[Test4 %s -> Chain M=3] final_diff=%.6f rec_diff=%.6f\n", ac.name, diff_final, diff_rec);
        check(diff_final < 0.02f, "test4 round2 chain final parity");
        check(diff_rec < 0.02f, "test4 round2 committed gdn_rec parity");
    }

    env.restore_state(pre_root);
    check(env.dispatch_verify(kBf16, true, r1_toks.data(), r1_pos.data(), r1_rope.data(),
                              r1_slots.data(), r1_ple.data(), kM, 512u, 1u) == 0u,
          "test4 tree->tree round1");
    const uint32_t path1[3] = {0u, 2u, 8u};
    const uint32_t mask1 = (1u << 0u) | (1u << 2u) | (1u << 8u);
    check(hipMemcpy(env.d_gdn_conv, env.d_gdn_conv_hist + 8u * env.gdn_conv_slot_elems,
                    env.gdn_conv_slot_elems * sizeof(::shelf::bf16_t), hipMemcpyDeviceToDevice) == hipSuccess,
          "test4 tree->tree gdn_conv");
    for (uint32_t pl = 0u; pl < 2u; ++pl) {
        check(hipMemcpy(env.d_ple_conv + pl * env.ple_conv_layer_elems,
                        env.d_ple_conv_hist + (static_cast<std::size_t>(pl) * TreeVerifyEnv::kMaxM + 8u) *
                                                  env.ple_conv_layer_elems,
                        env.ple_conv_layer_elems * sizeof(::shelf::bf16_t), hipMemcpyDeviceToDevice) == hipSuccess,
              "test4 tree->tree ple_conv");
    }
    std::vector<::shelf::bf16_t> kv_k(env.bf16_kv_elems), kv_v(env.bf16_kv_elems);
    check(hipMemcpy(kv_k.data(), env.d_bf16_k, kv_k.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(kv_v.data(), env.d_bf16_v, kv_v.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "test4 tree->tree read kv");
    for (uint32_t k = 1u; k < 3u; ++k) {
        const std::size_t src = static_cast<std::size_t>(kPrefix + path1[k]) * 512u;
        const std::size_t dst = static_cast<std::size_t>(kPrefix + k) * 512u;
        std::memcpy(kv_k.data() + dst, kv_k.data() + src, 512u * sizeof(::shelf::bf16_t));
        std::memcpy(kv_v.data() + dst, kv_v.data() + src, 512u * sizeof(::shelf::bf16_t));
    }
    check(hipMemcpy(env.d_bf16_k, kv_k.data(), kv_k.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(env.d_bf16_v, kv_v.data(), kv_v.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
          "test4 tree->tree write kv");
    std::vector<::shelf::bf16_t> qsa_h1(kM * env.qsa_partial_slot_elems);
    check(hipMemcpy(qsa_h1.data(), env.d_qsa_partial_hist, qsa_h1.size() * sizeof(::shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "test4 tree->tree read qsa hist");
    for (uint32_t k = 0u; k < 3u; ++k) {
        env.commit_qsa_k_in_host(0u, kPrefix + k, qsa_h1.data() + path1[k] * env.qsa_partial_slot_elems);
    }

    const uint32_t r2_root = kPrefix + 3u;
    std::array<int32_t, kM> r2_toks{25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37};
    std::array<uint32_t, kM> r2_pos{}, r2_rope{}, r2_slots{};
    std::vector<::shelf::bf16_t> r2_ple(kM * TreeVerifyEnv::kH);
    for (uint32_t m = 0u; m < kM; ++m) {
        r2_pos[m] = r2_root + m;
        r2_rope[m] = r2_root + krn::kQwen4_35bTreeM13Depth[m];
        r2_slots[m] = 0u;
        auto pr = env.make_ple_row(r2_toks[m]);
        std::memcpy(r2_ple.data() + m * TreeVerifyEnv::kH, pr.data(), TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
    }
    check(env.dispatch_verify(kBf16, true, r2_toks.data(), r2_pos.data(), r2_rope.data(),
                              r2_slots.data(), r2_ple.data(), kM, 512u, 1u | (1u << 4u) | (mask1 << 16u)) == 0u,
          "test4 tree->tree round2");
    std::vector<::shelf::bf16_t> got_t2_final(kM * TreeVerifyEnv::kH);
    check(hipMemcpy(got_t2_final.data(), env.d_final_out, got_t2_final.size() * sizeof(::shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "test4 tree->tree read round2 final");

    env.restore_state(pre_root);
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t p = kPrefix + k;
        const uint32_t sl = 0u;
        check(env.dispatch_verify(kBf16, false, &r1_toks[path1[k]], &p, &p, &sl,
                                  r1_ple.data() + path1[k] * TreeVerifyEnv::kH, 1u, 512u, 0u) == 0u,
              "test4 tree->tree ref r1");
    }
    const uint32_t path2[3] = {0u, 3u, 11u};
    float worst_t2 = 0.0f;
    for (uint32_t d = 0u; d < 3u; ++d) {
        const uint32_t m = path2[d];
        const uint32_t p = r2_root + d;
        const uint32_t sl = 0u;
        check(env.dispatch_verify(kBf16, false, &r2_toks[m], &p, &p, &sl,
                                  r2_ple.data() + m * TreeVerifyEnv::kH, 1u, 512u, 0u) == 0u,
              "test4 tree->tree ref r2");
        std::vector<::shelf::bf16_t> ref_f(TreeVerifyEnv::kH);
        check(hipMemcpy(ref_f.data(), env.d_final_out, ref_f.size() * sizeof(::shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "test4 tree->tree read ref r2");
        worst_t2 = std::max(worst_t2, max_abs_diff_bf16(
            got_t2_final.data() + m * TreeVerifyEnv::kH, ref_f.data(), TreeVerifyEnv::kH));
    }
    std::printf("[Test4 Tree->Tree] round2 path {0,3,11} max_diff=%.6f\n", worst_t2);
    check(worst_t2 < 0.02f, "test4 tree->tree round2 parity");
}

void test_5_slot_isolation_and_fail_closed(TreeVerifyEnv& env) {
    constexpr uint32_t kM = krn::kQwen4_35bTreeM13Rows;
    constexpr uint32_t kTargetSlot = 2u;
    constexpr uint32_t kPrefix = 4u;

    env.reset_all_state();
    auto init_snap = env.save_state();
    for (uint32_t sl = 0u; sl < TreeVerifyEnv::kSlots; ++sl) {
        if (sl == kTargetSlot) continue;
        const uint16_t pat16 = static_cast<uint16_t>(0x3C00u + sl * 0x100u);
        const float patf = 1.25f + static_cast<float>(sl);
        std::fill(init_snap.gdn_conv.begin() + sl * env.gdn_conv_slot_elems,
                  init_snap.gdn_conv.begin() + (sl + 1u) * env.gdn_conv_slot_elems, ::shelf::bf16_t{pat16});
        std::fill(init_snap.gdn_rec.begin() + sl * env.gdn_rec_slot_elems,
                  init_snap.gdn_rec.begin() + (sl + 1u) * env.gdn_rec_slot_elems, patf);
        std::fill(init_snap.ple_conv.begin() + sl * env.ple_conv_slot_elems,
                  init_snap.ple_conv.begin() + (sl + 1u) * env.ple_conv_slot_elems, ::shelf::bf16_t{pat16});
        std::fill(init_snap.qsa_pooled.begin() + sl * env.qsa_pooled_slot_elems,
                  init_snap.qsa_pooled.begin() + (sl + 1u) * env.qsa_pooled_slot_elems, ::shelf::bf16_t{pat16});
        std::fill(init_snap.qsa_partial.begin() + sl * env.qsa_partial_slot_elems,
                  init_snap.qsa_partial.begin() + (sl + 1u) * env.qsa_partial_slot_elems, ::shelf::bf16_t{pat16});
        init_snap.qsa_pool_cnt[sl] = 7u + sl;
        init_snap.qsa_part_cnt[sl] = 2u;
        const std::size_t kv_per_slot = static_cast<std::size_t>(TreeVerifyEnv::kPagesPerSlot) *
                                        TreeVerifyEnv::kPageTokens * 2u * 256u;
        std::fill(init_snap.bf16_k.begin() + sl * kv_per_slot,
                  init_snap.bf16_k.begin() + (sl + 1u) * kv_per_slot, ::shelf::bf16_t{pat16});
        std::fill(init_snap.bf16_v.begin() + sl * kv_per_slot,
                  init_snap.bf16_v.begin() + (sl + 1u) * kv_per_slot, ::shelf::bf16_t{pat16});
    }
    env.restore_state(init_snap);

    for (uint32_t p = 0u; p < kPrefix; ++p) {
        const int32_t tok = static_cast<int32_t>(p + 5u);
        auto pr = env.make_ple_row(tok);
        check(env.dispatch_verify(1, false, &tok, &p, &p, &kTargetSlot, pr.data(), 1u, 512u, 0u) == 0u,
              "test5 prefix slot=2");
    }
    const auto pre_tree = env.save_state();

    std::array<int32_t, kM> toks{};
    std::array<uint32_t, kM> poss{}, rposs{}, slots{};
    std::vector<::shelf::bf16_t> ple(kM * TreeVerifyEnv::kH);
    for (uint32_t m = 0u; m < kM; ++m) {
        toks[m] = static_cast<int32_t>(m + 10u);
        poss[m] = kPrefix + m;
        rposs[m] = kPrefix + krn::kQwen4_35bTreeM13Depth[m];
        slots[m] = kTargetSlot;
        auto pr = env.make_ple_row(toks[m]);
        std::memcpy(ple.data() + m * TreeVerifyEnv::kH, pr.data(), TreeVerifyEnv::kH * sizeof(::shelf::bf16_t));
    }

    check(env.dispatch_verify(1, true, toks.data(), poss.data(), rposs.data(), slots.data(),
                              ple.data(), kM, 512u, 1u) == 0u,
          "test5 tree m13 slot=2");
    const auto post_tree = env.save_state();

    const std::size_t kv_per_slot = static_cast<std::size_t>(TreeVerifyEnv::kPagesPerSlot) *
                                    TreeVerifyEnv::kPageTokens * 2u * 256u;
    for (uint32_t sl = 0u; sl < TreeVerifyEnv::kSlots; ++sl) {
        if (sl == kTargetSlot) continue;
        check(std::memcmp(pre_tree.gdn_conv.data() + sl * env.gdn_conv_slot_elems,
                          post_tree.gdn_conv.data() + sl * env.gdn_conv_slot_elems,
                          env.gdn_conv_slot_elems * sizeof(::shelf::bf16_t)) == 0,
              "test5 other slot gdn_conv intact");
        check(std::memcmp(pre_tree.gdn_rec.data() + sl * env.gdn_rec_slot_elems,
                          post_tree.gdn_rec.data() + sl * env.gdn_rec_slot_elems,
                          env.gdn_rec_slot_elems * sizeof(float)) == 0,
              "test5 other slot gdn_rec intact");
        check(std::memcmp(pre_tree.ple_conv.data() + sl * env.ple_conv_slot_elems,
                          post_tree.ple_conv.data() + sl * env.ple_conv_slot_elems,
                          env.ple_conv_slot_elems * sizeof(::shelf::bf16_t)) == 0,
              "test5 other slot ple_conv intact");
        check(std::memcmp(pre_tree.qsa_pooled.data() + sl * env.qsa_pooled_slot_elems,
                          post_tree.qsa_pooled.data() + sl * env.qsa_pooled_slot_elems,
                          env.qsa_pooled_slot_elems * sizeof(::shelf::bf16_t)) == 0,
              "test5 other slot qsa_pooled intact");
        check(std::memcmp(pre_tree.qsa_partial.data() + sl * env.qsa_partial_slot_elems,
                          post_tree.qsa_partial.data() + sl * env.qsa_partial_slot_elems,
                          env.qsa_partial_slot_elems * sizeof(::shelf::bf16_t)) == 0,
              "test5 other slot qsa_partial intact");
        check(pre_tree.qsa_pool_cnt[sl] == post_tree.qsa_pool_cnt[sl] &&
              pre_tree.qsa_part_cnt[sl] == post_tree.qsa_part_cnt[sl],
              "test5 other slot qsa counts intact");
        check(std::memcmp(pre_tree.bf16_k.data() + sl * kv_per_slot,
                          post_tree.bf16_k.data() + sl * kv_per_slot,
                          kv_per_slot * sizeof(::shelf::bf16_t)) == 0 &&
              std::memcmp(pre_tree.bf16_v.data() + sl * kv_per_slot,
                          post_tree.bf16_v.data() + sl * kv_per_slot,
                          kv_per_slot * sizeof(::shelf::bf16_t)) == 0,
              "test5 other slot kv intact");
    }

    const uint32_t err_bad_rows = env.dispatch_verify(
        1, true, toks.data(), poss.data(), rposs.data(), slots.data(), ple.data(), 4u, 512u, 1u);
    check(err_bad_rows == static_cast<uint32_t>(rt::ProgramStatus::INVALID_BINDING),
          "test5 fail-closed rows != 13");

    slots[7] = 1u;
    const uint32_t err_mixed_slots = env.dispatch_verify(
        1, true, toks.data(), poss.data(), rposs.data(), slots.data(), ple.data(), kM, 512u, 1u);
    check(err_mixed_slots == static_cast<uint32_t>(rt::ProgramStatus::INVALID_BINDING),
          "test5 fail-closed mixed slots");
    std::printf("[Test5 slot=%u isolation + fail-closed] PASS\n", kTargetSlot);
}

void test_6_draft_tree_d2(int dev) {
    const mcu::GpuMcuWorkerImage img = q4::gpu_mcu_qwen4_mtp_draft_image();
    check(img.data != nullptr && img.bytes > 0u, "mtp draft image non-empty");
    if (img.data == nullptr || img.bytes == 0u) return;

    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, false);
    check(part_r.ok(), "test6 cu partition");
    if (!part_r.ok()) return;
    auto part = part_r.release();
    const uint32_t grid = part.worker_cu_count() * 2u;

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::Host, mcu::kAqlDefaultQueueSize, part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "test6 aql queue");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    auto co1_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4MtpDraftFp8Symbol);
    auto co3_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4MtpDraftTreeD2Fp8Symbol);
    check(co1_r.ok(), "test6 load draft_fp8");
    check(co3_r.ok(), "test6 load draft_tree_d2_fp8");
    if (!co1_r.ok() || !co3_r.ok()) {
        if (co3_r.ok()) (void)co3_r.release().shutdown();
        if (co1_r.ok()) (void)co1_r.release().shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_single = co1_r.release();
    auto co_d2 = co3_r.release();

    const std::size_t ka_bytes = std::max({
        static_cast<std::size_t>(co_single.metadata().kernarg_segment_size),
        static_cast<std::size_t>(co_d2.metadata().kernarg_segment_size),
        static_cast<std::size_t>(mcu::kMcuChainRecOffset) + sizeof(mcu::McuChainRec),
    });
    auto ka_r = queue.allocate_kernarg(ka_bytes, 1u);
    check(ka_r.ok(), "test6 allocate kernarg");
    if (!ka_r.ok()) {
        (void)co_d2.shutdown();
        (void)co_single.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto ka = ka_r.value();

    std::vector<void*> hip_allocs;
    auto dev_alloc = [&](std::size_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        hip_allocs.push_back(p);
        return p;
    };
    auto cleanup = [&]() {
        for (void* p : hip_allocs) (void)hipFree(p);
        (void)co_d2.shutdown();
        (void)co_single.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
    };

    uint32_t rng = 0xD202026u;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    auto next_f = [&](float scale) -> float {
        const float u = static_cast<float>(static_cast<int32_t>(next_u32() >> 8u) - 8388608) / 8388608.0f;
        return u * scale;
    };

    constexpr uint32_t kH = krn::kQwen4_35bHidden;
    constexpr uint32_t kW = krn::kQwen4_35bWidth;
    constexpr uint32_t kHc = krn::kQwen4_35bHc;
    constexpr uint32_t kI = krn::kQwen4_35bMoeInter;
    constexpr uint32_t kE = krn::kQwen4_35bExperts;
    constexpr uint32_t kVocab = 64u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kNumPages = 5u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 256u;
    constexpr std::size_t kGuardBytes = 2u * 1024u * 1024u;
    constexpr uint8_t kGuardByte = 0xA5u;

    auto make_bf16_weight = [&](uint32_t rows, uint32_t cols, float scale, float diag = 0.0f) -> rt::WeightSlot {
        const std::size_t n = static_cast<std::size_t>(rows) * cols;
        std::vector<::shelf::bf16_t> h(n);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < cols; ++c) {
                float v = next_f(scale);
                if (diag != 0.0f && r == c) v += diag;
                h[static_cast<std::size_t>(r) * cols + c] = f2bf(v);
            }
        }
        void* d = dev_alloc(n * sizeof(::shelf::bf16_t));
        check(d != nullptr &&
              hipMemcpy(d, h.data(), n * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "test6 bf16 weight");
        rt::WeightSlot ws{};
        ws.format = qnt::WeightFormat::Bf16;
        ws.rows = rows;
        ws.cols = cols;
        ws.k_padded = cols;
        ws.experts = 1u;
        ws.payload.bf16.data = d;
        return ws;
    };

    auto make_exl3_weight = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                uint16_t svh_mag = 0x3C00u) -> rt::WeightSlot {
        const std::size_t code_words = (static_cast<std::size_t>(rows) * cols) / (2u * sizeof(uint32_t));
        std::vector<uint32_t> hc(code_words);
        for (std::size_t i = 0u; i < code_words; ++i) hc[i] = next_u32();
        std::vector<uint16_t> h_suh(cols), h_svh(rows);
        for (uint32_t i = 0u; i < cols; ++i) h_suh[i] = (next_u32() & 1u) ? 0x3C00u : 0xBC00u;
        for (uint32_t i = 0u; i < rows; ++i) h_svh[i] = (next_u32() & 1u) ? svh_mag : static_cast<uint16_t>(svh_mag | 0x8000u);
        void* dc = dev_alloc(code_words * sizeof(uint32_t));
        void* dsu = dev_alloc(cols * sizeof(uint16_t));
        void* dsv = dev_alloc(rows * sizeof(uint16_t));
        check(dc != nullptr && dsu != nullptr && dsv != nullptr &&
              hipMemcpy(dc, hc.data(), code_words * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dsu, h_suh.data(), cols * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dsv, h_svh.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
              "test6 exl3 weight");
        rt::WeightSlot ws{};
        ws.format = qnt::WeightFormat::Exl3Mul24;
        ws.rows = rows;
        ws.cols = cols;
        ws.k_padded = cols;
        ws.experts = experts;
        ws.payload.exl3.codes = dc;
        ws.payload.exl3.suh = dsu;
        ws.payload.exl3.svh = dsv;
        ws.payload.exl3.ka = 4u;
        ws.payload.exl3.cpu_nmajor = true;
        return ws;
    };

    auto make_param = [&](uint32_t elems, float scale) -> rt::StaticParameterSlot {
        std::vector<::shelf::bf16_t> h(elems);
        for (uint32_t i = 0u; i < elems; ++i) h[i] = f2bf(next_f(scale));
        void* d = dev_alloc(elems * sizeof(::shelf::bf16_t));
        check(d != nullptr &&
              hipMemcpy(d, h.data(), elems * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "test6 param");
        rt::StaticParameterSlot ps{};
        ps.device_ptr = d;
        return ps;
    };

    std::array<rt::WeightSlot, 23> h_weights{};
    h_weights[0] = make_bf16_weight(kVocab, kH, 0.5f);
    h_weights[1] = make_bf16_weight(kH, kH, 0.04f);
    h_weights[2] = make_bf16_weight(kH, kH, 0.04f, 1.0f);
    h_weights[3] = make_exl3_weight(8192u, kH, 1u);
    h_weights[4] = make_exl3_weight(512u, kH, 1u);
    h_weights[5] = make_exl3_weight(512u, kH, 1u);
    h_weights[6] = make_exl3_weight(kH, 4096u, 1u, 0x2400u);
    h_weights[7] = make_bf16_weight(kE, kH, 0.12f);
    h_weights[8] = make_bf16_weight(1u, kH, 0.25f);
    h_weights[9] = make_exl3_weight(kI, kH, 1u);
    h_weights[10] = make_exl3_weight(kI, kH, 1u);
    h_weights[11] = make_exl3_weight(kH, kI, 1u);
    h_weights[12] = make_exl3_weight(kI, kH, kE);
    h_weights[13] = make_exl3_weight(kI, kH, kE);
    h_weights[14] = make_exl3_weight(kH, kI, kE);
    h_weights[15] = make_bf16_weight(256u, kW, 0.08f);
    h_weights[16] = make_bf16_weight(kW, 256u, 0.08f);
    h_weights[17] = make_bf16_weight(kHc, kW, 0.08f);
    h_weights[18] = make_bf16_weight(256u, kW, 0.08f);
    h_weights[19] = make_bf16_weight(kW, 256u, 0.08f);
    h_weights[20] = make_bf16_weight(kHc, kW, 0.08f);
    h_weights[21] = make_bf16_weight(256u, kW, 0.08f);
    h_weights[22] = make_bf16_weight(kW, 256u, 0.08f);

    std::array<rt::StaticParameterSlot, 7> h_params{
        make_param(kH, 0.1f), make_param(kW, 0.1f), make_param(kW, 0.1f),
        make_param(kHeadDim, 0.1f), make_param(kHeadDim, 0.1f),
        make_param(kW, 0.1f), make_param(kW, 0.1f),
    };

    const std::size_t kv_elems = static_cast<std::size_t>(kNumPages) * kPageTokens * kKvHeads * kHeadDim;
    const std::size_t kv_scales = static_cast<std::size_t>(kNumPages) * kPageTokens * kKvHeads;

    auto* d_weights = static_cast<rt::WeightSlot*>(dev_alloc(sizeof(h_weights)));
    auto* d_params = static_cast<rt::StaticParameterSlot*>(dev_alloc(sizeof(h_params)));
    auto* d_scratch = static_cast<uint8_t*>(dev_alloc(krn::kQwen4_35bMtpScratchBytes + kGuardBytes));
    auto* d_ctrl = static_cast<krn::Qwen4_35bCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bCtrl)));
    auto* d_vctrl = static_cast<krn::Qwen4_35bVerifyCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bVerifyCtrl)));
    auto* d_args = static_cast<krn::Qwen4_35bMtpDraftArgs*>(dev_alloc(sizeof(krn::Qwen4_35bMtpDraftArgs)));
    auto* d_toks = static_cast<int32_t*>(dev_alloc(3u * sizeof(int32_t)));
    auto* d_pos = static_cast<uint32_t*>(dev_alloc(3u * sizeof(uint32_t)));
    auto* d_hidden_in = static_cast<::shelf::bf16_t*>(dev_alloc(3u * kW * sizeof(::shelf::bf16_t)));
    auto* d_wide_out = static_cast<::shelf::bf16_t*>(dev_alloc(3u * kW * sizeof(::shelf::bf16_t)));
    auto* d_final_out = static_cast<::shelf::bf16_t*>(dev_alloc(3u * kH * sizeof(::shelf::bf16_t)));
    auto* d_k_pool = static_cast<uint8_t*>(dev_alloc(kv_elems));
    auto* d_v_pool = static_cast<uint8_t*>(dev_alloc(kv_elems));
    auto* d_ks_pool = static_cast<float*>(dev_alloc(kv_scales * sizeof(float)));
    auto* d_vs_pool = static_cast<float*>(dev_alloc(kv_scales * sizeof(float)));
    auto* d_bt = static_cast<uint32_t*>(dev_alloc(kNumPages * sizeof(uint32_t)));

    std::array<uint32_t, kNumPages> h_bt{0u, 1u, 2u, 3u, 4u};
    check(hipMemcpy(d_weights, h_weights.data(), sizeof(h_weights), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_params, h_params.data(), sizeof(h_params), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_bt, h_bt.data(), sizeof(h_bt), hipMemcpyHostToDevice) == hipSuccess,
          "test6 upload static");

    auto launch = [&](const mcu::GpuAqlKernelMetadata& meta, const krn::Qwen4_35bMtpDraftArgs& h_a) {
        check(hipMemset(d_ctrl, 0, sizeof(krn::Qwen4_35bCtrl)) == hipSuccess &&
              hipMemset(d_vctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl)) == hipSuccess &&
              hipMemset(d_scratch, 0, krn::kQwen4_35bMtpScratchBytes) == hipSuccess &&
              hipMemset(d_scratch + krn::kQwen4_35bMtpScratchBytes, kGuardByte, kGuardBytes) == hipSuccess &&
              hipMemcpy(d_args, &h_a, sizeof(h_a), hipMemcpyHostToDevice) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
              "test6 prepare");
        std::memset(ka.base, 0, ka.actual_size);
        std::memcpy(ka.base, &d_args, sizeof(d_args));
        mcu::GpuAqlDispatchDesc desc{};
        desc.kernel_object = meta.kernel_object;
        desc.global_work_items_x = grid * 256u;
        desc.workgroup_size_x = 256u;
        desc.private_segment_size = meta.private_segment_size;
        desc.group_segment_size = meta.static_group_segment_size;
        desc.kernarg_address = ka.base;
        check(queue.submit_host_checked(
                  meta, desc, mcu::kDefaultAqlPolicy, ka.slot_stride, sizeof(d_args),
                  mcu::AqlHiddenArgsPolicy::Required, true).ok(),
              "test6 submit");
        check(queue.drain_after_producer_stop(15000u).ok(), "test6 drain");
        std::vector<uint8_t> guard(kGuardBytes);
        check(hipMemcpy(guard.data(), d_scratch + krn::kQwen4_35bMtpScratchBytes, kGuardBytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "test6 read guard");
        std::size_t bad = 0u;
        for (uint8_t v : guard) {
            if (v != kGuardByte) ++bad;
        }
        check(bad == 0u, "test6 draft scratch guard intact");
    };

    auto make_base = [&](uint32_t sink, uint32_t window) -> krn::Qwen4_35bMtpDraftArgs {
        krn::Qwen4_35bMtpDraftArgs a{};
        a.weights = d_weights;
        a.params = d_params;
        a.token_ids = d_toks;
        a.hidden_in = d_hidden_in;
        a.positions = d_pos;
        a.wide_hidden_out = d_wide_out;
        a.final_hidden_out = d_final_out;
        a.scratch = d_scratch;
        a.ctrl = d_ctrl;
        a.verify_ctrl = d_vctrl;
        a.fp8_k_pool = d_k_pool;
        a.fp8_v_pool = d_v_pool;
        a.fp8_k_scale_pool = d_ks_pool;
        a.fp8_v_scale_pool = d_vs_pool;
        a.block_table = d_bt;
        a.block_table_stride = kNumPages;
        a.num_pages = kNumPages;
        a.page_tokens = kPageTokens;
        a.sink_tokens = sink;
        a.window_tokens = window;
        a.kv_valid_from = 0u;
        a.sink_valid = 1u;
        a.rope_theta = 10000000.0f;
        a.rope_attention_factor = 1.0f;
        a.eps = 1e-6f;
        a.w_embed = 0u; a.w_fc_embed = 1u; a.w_fc_hidden = 2u;
        a.w_q = 3u; a.w_k = 4u; a.w_v = 5u; a.w_o = 6u;
        a.w_router = 7u; a.w_shared_gate = 8u;
        a.w_shared_gate_proj = 9u; a.w_shared_up_proj = 10u; a.w_shared_down_proj = 11u;
        a.w_gate_experts = 12u; a.w_up_experts = 13u; a.w_down_experts = 14u;
        a.w_attn_hc_down = 15u; a.w_attn_hc_up = 16u; a.w_attn_hc_inject = 17u;
        a.w_mlp_hc_down = 18u; a.w_mlp_hc_up = 19u; a.w_mlp_hc_inject = 20u;
        a.w_mixer_down = 21u; a.w_mixer_up = 22u;
        a.p_enorm = 0u; a.p_hnorm = 1u; a.p_attn_hc_norm = 2u;
        a.p_q_norm = 3u; a.p_k_norm = 4u; a.p_mlp_hc_norm = 5u; a.p_mixer_norm = 6u;
        return a;
    };

    struct DraftCase {
        const char* name;
        uint32_t pos;
        uint32_t sink;
        uint32_t window;
    };
    const DraftCase cases[] = {
        {"short_pos5", 5u, 0u, 0u},
        {"page_end_pos15", 15u, 0u, 0u},
        {"page_beg_pos16", 16u, 0u, 0u},
        {"window_sink_pos22", 22u, 4u, 12u},
        {"single_split_pos63", 63u, 0u, 0u},
        {"multi_split_pos64", 64u, 0u, 0u},
    };

    std::vector<::shelf::bf16_t> h_in3(3u * kW);
    for (std::size_t i = 0u; i < h_in3.size(); ++i) h_in3[i] = f2bf(next_f(0.4f));
    const int32_t h_tok3[3] = {7, 23, 51};

    for (const auto& dc : cases) {
        check(hipMemset(d_k_pool, 0, kv_elems) == hipSuccess &&
              hipMemset(d_v_pool, 0, kv_elems) == hipSuccess &&
              hipMemset(d_ks_pool, 0, kv_scales * sizeof(float)) == hipSuccess &&
              hipMemset(d_vs_pool, 0, kv_scales * sizeof(float)) == hipSuccess,
              "test6 reset kv");

        std::vector<::shelf::bf16_t> h_pref(kW);
        for (uint32_t p = 0u; p < dc.pos; ++p) {
            for (std::size_t i = 0u; i < kW; ++i) h_pref[i] = f2bf(next_f(0.3f));
            const int32_t pt = static_cast<int32_t>((p * 5u + 1u) % kVocab);
            check(hipMemcpy(d_toks, &pt, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_pos, &p, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_hidden_in, h_pref.data(), kW * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "test6 upload prefix");
            auto a = make_base(dc.sink, dc.window);
            a.rows = 1u;
            launch(co_single.metadata(), a);
        }

        std::vector<uint8_t> pre_k(kv_elems), pre_v(kv_elems);
        std::vector<float> pre_ks(kv_scales), pre_vs(kv_scales);
        check(hipMemcpy(pre_k.data(), d_k_pool, kv_elems, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(pre_v.data(), d_v_pool, kv_elems, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(pre_ks.data(), d_ks_pool, kv_scales * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(pre_vs.data(), d_vs_pool, kv_scales * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "test6 save kv");

        const uint32_t h_pos3[3] = {dc.pos, dc.pos, dc.pos};
        check(hipMemcpy(d_toks, h_tok3, sizeof(h_tok3), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_pos, h_pos3, sizeof(h_pos3), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_hidden_in, h_in3.data(), h_in3.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "test6 upload d2 inputs");
        auto a_d2 = make_base(dc.sink, dc.window);
        a_d2.rows = 3u;
        a_d2.tree_d2_mode = 1u;
        launch(co_d2.metadata(), a_d2);

        std::vector<uint8_t> post_k(kv_elems), post_v(kv_elems);
        std::vector<float> post_ks(kv_scales), post_vs(kv_scales);
        std::vector<::shelf::bf16_t> got_wide(3u * kW), got_final(3u * kH);
        check(hipMemcpy(post_k.data(), d_k_pool, kv_elems, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(post_v.data(), d_v_pool, kv_elems, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(post_ks.data(), d_ks_pool, kv_scales * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(post_vs.data(), d_vs_pool, kv_scales * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_wide.data(), d_wide_out, got_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_final.data(), d_final_out, got_final.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "test6 read d2 outputs");

        check(std::memcmp(pre_k.data(), post_k.data(), kv_elems) == 0 &&
              std::memcmp(pre_v.data(), post_v.data(), kv_elems) == 0 &&
              std::memcmp(pre_ks.data(), post_ks.data(), kv_scales * sizeof(float)) == 0 &&
              std::memcmp(pre_vs.data(), post_vs.data(), kv_scales * sizeof(float)) == 0,
              "test6 draft_tree_d2 kv pool immutable");

        std::vector<::shelf::bf16_t> alt_in3 = h_in3;
        for (std::size_t i = kW; i < 3u * kW; ++i) alt_in3[i] = f2bf(next_f(1.2f));
        const int32_t alt_tok3[3] = {h_tok3[0], 41, 62};
        check(hipMemcpy(d_toks, alt_tok3, sizeof(alt_tok3), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_hidden_in, alt_in3.data(), alt_in3.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "test6 upload cf inputs");
        launch(co_d2.metadata(), a_d2);
        std::vector<::shelf::bf16_t> cf_wide(kW), cf_final(kH);
        check(hipMemcpy(cf_wide.data(), d_wide_out, kW * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(cf_final.data(), d_final_out, kH * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "test6 read cf row0");
        check(std::memcmp(got_wide.data(), cf_wide.data(), kW * sizeof(::shelf::bf16_t)) == 0 &&
              std::memcmp(got_final.data(), cf_final.data(), kH * sizeof(::shelf::bf16_t)) == 0,
              "test6 draft_tree_d2 counterfactual bit-exact row0");

        float worst_w = 0.0f, worst_f = 0.0f;
        for (uint32_t m = 0u; m < 3u; ++m) {
            check(hipMemcpy(d_k_pool, pre_k.data(), kv_elems, hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_v_pool, pre_v.data(), kv_elems, hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_ks_pool, pre_ks.data(), kv_scales * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_vs_pool, pre_vs.data(), kv_scales * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_toks, &h_tok3[m], sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_pos, &dc.pos, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_hidden_in, h_in3.data() + m * kW, kW * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "test6 setup m=1 ref");
            auto a1 = make_base(dc.sink, dc.window);
            a1.rows = 1u;
            launch(co_single.metadata(), a1);
            std::vector<::shelf::bf16_t> ref_w(kW), ref_f(kH);
            check(hipMemcpy(ref_w.data(), d_wide_out, kW * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(ref_f.data(), d_final_out, kH * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "test6 read m=1 ref");
            worst_w = std::max(worst_w, max_abs_diff_bf16(got_wide.data() + m * kW, ref_w.data(), kW));
            worst_f = std::max(worst_f, max_abs_diff_bf16(got_final.data() + m * kH, ref_f.data(), kH));
        }
        std::printf("[Test6 %s] wide_diff=%.6f final_diff=%.6f\n", dc.name, worst_w, worst_f);
        check(worst_w < 0.03f, "test6 draft_tree_d2 wide_hidden parity");
        check(worst_f < 0.03f, "test6 draft_tree_d2 final_hidden parity");
    }

    cleanup();
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP GPU available\n");
        return 77;
    }
    const int dev = 0;
    if (hipSetDevice(dev) != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipSetDevice\n");
        return 1;
    }

    TreeVerifyEnv env{};
    if (env.init(dev)) {
        test_1_and_2_parity_and_counterfactual(env);
        test_3_qsa_sparse_topk_and_block_boundaries(env);
        test_4_multistep_continuity(env);
        test_5_slot_isolation_and_fail_closed(env);
    }
    env.shutdown();

    test_6_draft_tree_d2(dev);

    if (g_failed != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("PASS: test_qwen4_35b_mcu_tree_m13_gpu\n");
    return 0;
}
