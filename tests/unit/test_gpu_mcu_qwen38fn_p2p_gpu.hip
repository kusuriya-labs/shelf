#include "shelf/models/qwen4/exp/mcu_flashnext.h"

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/kernels/fused/qwen4_flashnext/mcu_abi.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/runtime/gpu_mcu/infrastructure/aql.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/p2p/p2p_allreduce_mcu.h>
#include <shelf/runtime/program/device_program.h>
#include <shelf/runtime/tp/tp_barrier_group.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace krn = shelf::kernel;
namespace mcu = shelf::runtime::gpu_mcu;
namespace rt = shelf::runtime;
namespace q4 = shelf::qwen4;

namespace {

std::atomic<int> g_pass{0};
std::atomic<int> g_fail{0};

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void wait_for_stream(hipStream_t stream, const char* phase) {
    const auto st = mcu::gpu_mcu_wait_stream_bounded(stream, 15000u);
    if (st.ok()) return;
    std::fprintf(stderr, "FAIL: %s: %s\n", phase, st.message().c_str());
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

float bf16_to_f32(uint16_t v) noexcept {
    const uint32_t u = static_cast<uint32_t>(v) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

uint16_t f32_to_f16(float f) noexcept {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(uint16_t bits) noexcept {
    _Float16 h = 0.0f16;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

__global__ void fill_bf16_pattern_kernel(
    uint16_t* dst,
    const uint16_t* seed,
    std::size_t count,
    std::size_t seed_n) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        const std::size_t chunk = i / seed_n;
        const std::size_t off = (i + chunk * 257u) % seed_n;
        dst[i] = seed[off];
    }
}

struct SyntheticFlashNextRank {
    int device = -1;
    uint32_t tp_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t max_rows = 1u;
    bool use_qsa = false;
    krn::KVCacheDType kv_dtype = krn::KVCacheDType::BF16;

    std::vector<void*> allocs;
    krn::Qwen4FlashNextLayerDesc* d_layers = nullptr;
    rt::WeightSlot* d_weights = nullptr;
    rt::StaticParameterSlot* d_params = nullptr;
    int32_t* d_tokens = nullptr;
    uint32_t* d_positions = nullptr;
    uint32_t* d_slots = nullptr;
    shelf::bf16_t* d_final = nullptr;
    krn::Qwen4FlashNextCtrl* d_ctrl = nullptr;
    krn::Qwen4FlashNextVerifyCtrl* d_vctrl = nullptr;
    uint8_t* d_scratch = nullptr;
    uint32_t* d_error = nullptr;
    shelf::bf16_t* d_conv = nullptr;
    float* d_rec = nullptr;
    shelf::bf16_t* d_kv_k = nullptr;
    shelf::bf16_t* d_kv_v = nullptr;
    uint8_t* d_kv_fp8_k = nullptr;
    uint8_t* d_kv_fp8_v = nullptr;
    float* d_kv_fp8_k_scales = nullptr;
    float* d_kv_fp8_v_scales = nullptr;
    uint32_t* d_table = nullptr;
    uint8_t* d_mask = nullptr;
    float* d_qsa_scores = nullptr;
    shelf::bf16_t* d_qsa_pooled = nullptr;
    shelf::bf16_t* d_qsa_partial = nullptr;
    uint32_t* d_qsa_pool_cnt = nullptr;
    uint32_t* d_qsa_part_cnt = nullptr;

    // Int8W32 LM head synthetic shard
    uint8_t* d_lm_codes = nullptr;
    uint16_t* d_lm_scales = nullptr;
    int32_t* d_lm_out_tokens = nullptr;
    uint32_t lm_vocab = 0u;
    uint32_t lm_vocab_offset = 0u;
    std::vector<uint8_t> h_lm_codes;
    std::vector<uint16_t> h_lm_scales;

    uint32_t gdn_qkv = 0u;
    uint32_t gdn_vheads = 0u;
    uint32_t gdn_kheads = 0u;
    uint32_t qsa_qheads = 0u;
    uint32_t qsa_kvheads = 0u;
    uint32_t moe_inter = 0u;
    uint32_t w_embed = 0u;
    uint32_t w_hc_down = 0u;
    uint32_t w_hc_up = 0u;
    uint32_t p_hc_norm = 0u;

    template <typename T>
    T* alloc_dev(std::size_t count) {
        void* p = nullptr;
        const std::size_t bytes = std::max<std::size_t>(16u, count * sizeof(T));
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    template <typename T>
    T* upload(const std::vector<T>& host) {
        T* p = alloc_dev<T>(host.size());
        if (p == nullptr) return nullptr;
        if (!host.empty() &&
            hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) {
            return nullptr;
        }
        return p;
    }

    uint16_t* make_bf16(std::size_t count, std::mt19937& rng, float scale, float offset = 0.0f) {
        std::uniform_real_distribution<float> dist(-scale, scale);
        constexpr std::size_t kSeedChunk = 65536u;
        const std::size_t seed_n = std::min(count, kSeedChunk);
        std::vector<uint16_t> h_seed(seed_n);
        for (std::size_t i = 0u; i < seed_n; ++i) h_seed[i] = f32_to_bf16(dist(rng) + offset);
        if (count <= kSeedChunk) {
            return upload<uint16_t>(h_seed);
        }
        uint16_t* d_dst = alloc_dev<uint16_t>(count);
        uint16_t* d_seed = nullptr;
        if (d_dst == nullptr || hipMalloc(&d_seed, seed_n * sizeof(uint16_t)) != hipSuccess) {
            return nullptr;
        }
        if (hipMemcpy(d_seed, h_seed.data(), seed_n * sizeof(uint16_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
            (void)hipFree(d_seed);
            return nullptr;
        }
        const uint32_t blocks = static_cast<uint32_t>(
            std::min<std::size_t>((count + 255u) / 256u, 4096u));
        hipLaunchKernelGGL(fill_bf16_pattern_kernel, dim3(blocks), dim3(256u), 0u, 0,
                           d_dst, d_seed, count, seed_n);
        const hipError_t launch = hipGetLastError();
        wait_for_stream(nullptr, "fill synthetic weights");
        const hipError_t freed = hipFree(d_seed);
        return launch == hipSuccess && freed == hipSuccess ? d_dst : nullptr;
    }

    bool init(int dev, uint32_t tp, uint32_t rank, uint32_t rows, bool qsa_layer,
              krn::KVCacheDType kv = krn::KVCacheDType::BF16) {
        device = dev;
        tp_size = tp;
        tp_rank = rank;
        max_rows = rows;
        use_qsa = qsa_layer;
        kv_dtype = kv;
        auto scope = shelf::gpu::ScopedDevice::create(dev);
        if (!scope.ok()) return false;

        constexpr uint32_t kH = krn::kQwen4FlashNextHidden;
        constexpr uint32_t kW = krn::kQwen4FlashNextWidth;
        constexpr uint32_t kLow = krn::kQwen4FlashNextLowrank;
        constexpr uint32_t kHc = krn::kQwen4FlashNextHc;
        constexpr uint32_t kE = krn::kQwen4FlashNextExperts;

        gdn_kheads = krn::kQwen4FlashNextGdnKeyHeads / tp_size;
        gdn_vheads = krn::kQwen4FlashNextGdnValHeads / tp_size;
        gdn_qkv = (2u * gdn_kheads + gdn_vheads) * krn::kQwen4FlashNextGdnHeadDim;
        const uint32_t gdn_val = gdn_vheads * krn::kQwen4FlashNextGdnHeadDim;
        qsa_qheads = krn::kQwen4FlashNextQHeads / tp_size;
        qsa_kvheads = (tp_size == 1u) ? krn::kQwen4FlashNextKvHeads : 1u;
        moe_inter = 128u;

        std::mt19937 rng(0x51A53800u + rank * 97u + tp * 13u + (qsa_layer ? 7u : 0u));

        std::vector<rt::WeightSlot> h_weights;
        std::vector<rt::StaticParameterSlot> h_params;
        bool alloc_ok = true;

        auto add_bf16_w_view = [&](uint32_t r, uint32_t c, uint32_t exp, uint16_t* data) -> uint32_t {
            if (data == nullptr) alloc_ok = false;
            const uint32_t idx = static_cast<uint32_t>(h_weights.size());
            const std::size_t n = static_cast<std::size_t>(exp) * r * c;
            rt::WeightSlot w{};
            w.rows = r;
            w.cols = c;
            w.k_padded = c;
            w.experts = exp;
            w.format = shelf::quantization::WeightFormat::Bf16;
            w.payload_dtype = rt::ValueDType::BF16;
            w.payload.bf16.data = data;
            w.payload.bf16.bytes = n * sizeof(uint16_t);
            h_weights.push_back(w);
            return idx;
        };
        auto add_bf16_w = [&](uint32_t r, uint32_t c, uint32_t exp, float scale) -> uint32_t {
            return add_bf16_w_view(r, c, exp,
                                   make_bf16(static_cast<std::size_t>(exp) * r * c, rng, scale));
        };
        auto add_bf16_p = [&](uint32_t elems, float scale, float offset) -> uint32_t {
            const uint32_t idx = static_cast<uint32_t>(h_params.size());
            uint16_t* data = make_bf16(elems, rng, scale, offset);
            if (data == nullptr) alloc_ok = false;
            rt::StaticParameterSlot p{};
            p.device_ptr = data;
            p.elements = elems;
            p.dtype = rt::ValueDType::BF16;
            h_params.push_back(p);
            return idx;
        };

        std::mt19937 shared_rng(0x12345678u + tp * 19u);
        auto add_shared_bf16_w = [&](uint32_t r, uint32_t c, float scale) -> uint32_t {
            return add_bf16_w_view(r, c, 1u,
                                   make_bf16(static_cast<std::size_t>(r) * c, shared_rng, scale));
        };
        auto add_shared_bf16_p = [&](uint32_t elems, float scale, float offset) -> uint32_t {
            const uint32_t idx = static_cast<uint32_t>(h_params.size());
            uint16_t* data = make_bf16(elems, shared_rng, scale, offset);
            if (data == nullptr) alloc_ok = false;
            rt::StaticParameterSlot p{};
            p.device_ptr = data;
            p.elements = elems;
            p.dtype = rt::ValueDType::BF16;
            h_params.push_back(p);
            return idx;
        };

        w_embed = add_shared_bf16_w(256u, kH, 0.05f);
        w_hc_down = add_shared_bf16_w(kLow, kW, 0.002f);
        w_hc_up = add_shared_bf16_w(kW, kLow, 0.002f);
        const uint32_t w_hc_inj = add_shared_bf16_w(kHc, kW, 0.001f);
        p_hc_norm = add_shared_bf16_p(kW, 0.001f, 0.0f);

        const uint32_t w_router = add_shared_bf16_w(kE, kH, 0.004f);
        const std::size_t expert_elems = static_cast<std::size_t>(moe_inter) * kH;
        uint16_t* moe_pool = make_bf16((static_cast<std::size_t>(kE) + 2u) * expert_elems, rng, 0.002f);
        if (moe_pool == nullptr) alloc_ok = false;
        const uint32_t w_exp_gate = add_bf16_w_view(moe_inter, kH, kE, moe_pool);
        const uint32_t w_exp_up = add_bf16_w_view(
            moe_inter, kH, kE, moe_pool != nullptr ? moe_pool + expert_elems : nullptr);
        const uint32_t w_exp_down = add_bf16_w_view(
            kH, moe_inter, kE, moe_pool != nullptr ? moe_pool + 2u * expert_elems : nullptr);

        krn::Qwen4FlashNextLayerDesc ld{};
        ld.w_attn_hc_down = w_hc_down;
        ld.w_attn_hc_up = w_hc_up;
        ld.w_attn_hc_inject = w_hc_inj;
        ld.p_attn_hc_norm = p_hc_norm;
        ld.w_mlp_hc_down = w_hc_down;
        ld.w_mlp_hc_up = w_hc_up;
        ld.w_mlp_hc_inject = w_hc_inj;
        ld.p_mlp_hc_norm = p_hc_norm;
        ld.w_router = w_router;
        ld.w_gate_experts = w_exp_gate;
        ld.w_up_experts = w_exp_up;
        ld.w_down_experts = w_exp_down;

        if (!qsa_layer) {
            ld.is_gdn = 1u;
            ld.w_attn0 = add_bf16_w(gdn_qkv, kH, 1u, 0.003f);
            ld.w_attn1 = add_bf16_w(gdn_val, kH, 1u, 0.003f);
            ld.w_attn2 = add_bf16_w(gdn_vheads, kH, 1u, 0.001f);
            ld.w_attn3 = add_bf16_w(gdn_vheads, kH, 1u, 0.001f);
            ld.w_attn4 = add_bf16_w(kH, gdn_val, 1u, 0.003f);
            ld.p_attn0 = add_bf16_p(gdn_qkv * 4u, 0.002f, 0.2f);
            ld.p_attn1 = add_bf16_p(gdn_vheads, 0.001f, -0.5f);
            ld.p_attn2 = add_bf16_p(gdn_vheads, 0.001f, 0.5f);
            ld.p_attn3 = add_bf16_p(128u, 0.001f, 1.0f);
        } else {
            ld.is_gdn = 0u;
            ld.w_attn0 = add_bf16_w(qsa_qheads * 512u, kH, 1u, 0.003f);
            ld.w_attn1 = add_bf16_w(qsa_kvheads * 256u, kH, 1u, 0.003f);
            ld.w_attn2 = add_bf16_w(qsa_kvheads * 256u, kH, 1u, 0.003f);
            ld.w_attn3 = add_bf16_w(kH, qsa_qheads * 256u, 1u, 0.003f);
            ld.w_attn4 = add_shared_bf16_w(640u, kH, 0.003f);
            ld.p_attn0 = add_shared_bf16_p(256u, 0.001f, 0.0f);
            ld.p_attn1 = add_shared_bf16_p(256u, 0.001f, 0.0f);
            ld.p_attn2 = add_shared_bf16_p(128u, 0.001f, 0.0f);
            ld.p_attn3 = add_shared_bf16_p(128u, 0.001f, 0.0f);
        }

        std::vector<krn::Qwen4FlashNextLayerDesc> layers(2u, ld);
        d_layers = upload<krn::Qwen4FlashNextLayerDesc>(layers);
        d_weights = upload<rt::WeightSlot>(h_weights);
        d_params = upload<rt::StaticParameterSlot>(h_params);

        std::vector<int32_t> h_toks(rows);
        std::vector<uint32_t> h_pos(rows, 0u);
        std::vector<uint32_t> h_slots(rows);
        for (uint32_t m = 0u; m < rows; ++m) {
            h_toks[m] = static_cast<int32_t>((m + 3u) % 16u);
            h_slots[m] = m;
        }
        d_tokens = upload<int32_t>(h_toks);
        d_positions = upload<uint32_t>(h_pos);
        d_slots = upload<uint32_t>(h_slots);
        d_final = alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(rows) * kH);
        d_ctrl = alloc_dev<krn::Qwen4FlashNextCtrl>(1u);
        d_vctrl = alloc_dev<krn::Qwen4FlashNextVerifyCtrl>(1u);
        d_scratch = alloc_dev<uint8_t>(krn::kQwen4FlashNextVerifyTotalFixedScratchBytes);
        d_error = alloc_dev<uint32_t>(1u);
        d_conv = alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(rows) * 3u * gdn_qkv);
        d_rec = alloc_dev<float>(static_cast<std::size_t>(rows) * gdn_vheads * 128u * 128u);

        constexpr uint32_t kPageTok = 16u;
        const std::size_t kv_elems =
            static_cast<std::size_t>(rows) * kPageTok * qsa_kvheads * 256u;
        d_kv_k = alloc_dev<shelf::bf16_t>(kv_elems);
        d_kv_v = alloc_dev<shelf::bf16_t>(kv_elems);
        d_kv_fp8_k = alloc_dev<uint8_t>(kv_elems);
        d_kv_fp8_v = alloc_dev<uint8_t>(kv_elems);
        const std::size_t kv_scale_elems =
            static_cast<std::size_t>(rows) * kPageTok * qsa_kvheads;
        d_kv_fp8_k_scales = alloc_dev<float>(kv_scale_elems);
        d_kv_fp8_v_scales = alloc_dev<float>(kv_scale_elems);
        std::vector<uint32_t> h_tbl(rows * 2u);
        for (uint32_t m = 0u; m < rows; ++m) {
            h_tbl[m * 2u] = m;
            h_tbl[m * 2u + 1u] = m;
        }
        d_table = upload<uint32_t>(h_tbl);
        d_mask = alloc_dev<uint8_t>(4096u);
        d_qsa_scores = alloc_dev<float>(1024u);
        d_qsa_pooled = alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(rows) * 4u * 128u);
        d_qsa_partial = alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(rows) * 4u * 128u);
        d_qsa_pool_cnt = alloc_dev<uint32_t>(rows);
        d_qsa_part_cnt = alloc_dev<uint32_t>(rows);

        // Synthetic Int8W32 LM head shard (vocab 128 per rank -> total 128*tp_size <= 256 embed)
        lm_vocab = 128u / tp_size;
        lm_vocab_offset = rank * lm_vocab;
        const uint32_t n_groups = kH / 32u;
        h_lm_codes.resize(static_cast<std::size_t>(lm_vocab) * kH);
        h_lm_scales.resize(static_cast<std::size_t>(lm_vocab) * n_groups);
        std::uniform_int_distribution<int> cdist(-64, 64);
        std::uniform_real_distribution<float> sdist(0.01f, 0.05f);
        for (std::size_t i = 0u; i < h_lm_codes.size(); ++i) {
            h_lm_codes[i] = static_cast<uint8_t>(static_cast<int8_t>(cdist(rng)));
        }
        for (std::size_t i = 0u; i < h_lm_scales.size(); ++i) {
            h_lm_scales[i] = f32_to_f16(sdist(rng));
        }
        d_lm_codes = upload<uint8_t>(h_lm_codes);
        d_lm_scales = upload<uint16_t>(h_lm_scales);
        d_lm_out_tokens = alloc_dev<int32_t>(rows);

        return alloc_ok && d_layers && d_weights && d_params && d_tokens && d_positions &&
               d_slots && d_final && d_ctrl && d_vctrl && d_scratch && d_error && d_conv &&
               d_rec && d_kv_k && d_kv_v && d_kv_fp8_k && d_kv_fp8_v && d_kv_fp8_k_scales &&
               d_kv_fp8_v_scales && d_table && d_mask &&
               d_qsa_scores && d_qsa_pooled && d_qsa_partial && d_qsa_pool_cnt &&
               d_qsa_part_cnt && d_lm_codes && d_lm_scales && d_lm_out_tokens && reset_state();
    }

    bool reset_state() {
        auto scope = shelf::gpu::ScopedDevice::create(device);
        if (!scope.ok()) return false;
        constexpr uint32_t kH = krn::kQwen4FlashNextHidden;
        constexpr uint32_t kPageTok = 16u;
        const std::size_t kv_elems =
            static_cast<std::size_t>(max_rows) * kPageTok * qsa_kvheads * 256u;
        const std::size_t kv_scale_elems =
            static_cast<std::size_t>(max_rows) * kPageTok * qsa_kvheads;
        std::vector<int32_t> h_toks(max_rows);
        std::vector<uint32_t> h_pos(max_rows, 0u);
        for (uint32_t m = 0u; m < max_rows; ++m) h_toks[m] = static_cast<int32_t>((m + 3u) % 16u);
        return hipMemcpy(d_tokens, h_toks.data(), h_toks.size() * sizeof(int32_t),
                         hipMemcpyHostToDevice) == hipSuccess &&
               hipMemcpy(d_positions, h_pos.data(), h_pos.size() * sizeof(uint32_t),
                         hipMemcpyHostToDevice) == hipSuccess &&
               hipMemset(d_final, 0, static_cast<std::size_t>(max_rows) * kH * 2u) == hipSuccess &&
               hipMemset(d_ctrl, 0, sizeof(krn::Qwen4FlashNextCtrl)) == hipSuccess &&
               hipMemset(d_vctrl, 0, sizeof(krn::Qwen4FlashNextVerifyCtrl)) == hipSuccess &&
               hipMemset(d_error, 0, sizeof(uint32_t)) == hipSuccess &&
               hipMemset(d_conv, 0, static_cast<std::size_t>(max_rows) * 3u * gdn_qkv * 2u) == hipSuccess &&
               hipMemset(d_rec, 0, static_cast<std::size_t>(max_rows) * gdn_vheads * 128u * 128u * 4u) == hipSuccess &&
               hipMemset(d_kv_k, 0, kv_elems * 2u) == hipSuccess &&
               hipMemset(d_kv_v, 0, kv_elems * 2u) == hipSuccess &&
               hipMemset(d_kv_fp8_k, 0, kv_elems) == hipSuccess &&
               hipMemset(d_kv_fp8_v, 0, kv_elems) == hipSuccess &&
               hipMemset(d_kv_fp8_k_scales, 0, kv_scale_elems * 4u) == hipSuccess &&
               hipMemset(d_kv_fp8_v_scales, 0, kv_scale_elems * 4u) == hipSuccess &&
               hipMemset(d_qsa_pooled, 0, static_cast<std::size_t>(max_rows) * 4u * 128u * 2u) == hipSuccess &&
               hipMemset(d_qsa_partial, 0, static_cast<std::size_t>(max_rows) * 4u * 128u * 2u) == hipSuccess &&
               hipMemset(d_qsa_pool_cnt, 0, max_rows * 4u) == hipSuccess &&
               hipMemset(d_qsa_part_cnt, 0, max_rows * 4u) == hipSuccess &&
               hipMemset(d_lm_out_tokens, 0, max_rows * sizeof(int32_t)) == hipSuccess;
    }

    krn::Qwen4FlashNextMegakernelArgs make_args(uint32_t rows, uint32_t num_layers = 2u) const {
        krn::Qwen4FlashNextMegakernelArgs a{};
        a.layers = d_layers;
        a.layer_count = num_layers;
        a.weights = d_weights;
        a.params = d_params;
        a.w_embed = w_embed;
        a.w_mixer_down = w_hc_down;
        a.w_mixer_up = w_hc_up;
        a.p_mixer_norm = p_hc_norm;
        a.token_ids = d_tokens;
        a.positions = d_positions;
        a.rope_positions = d_positions;
        a.slots = d_slots;
        a.final_hidden_out = d_final;
        a.ctrl = d_ctrl;
        a.verify_ctrl = d_vctrl;
        a.scratch = d_scratch;
        a.error_word = d_error;

        a.gdn_state.conv_base = d_conv;
        a.gdn_state.recurrent_base = d_rec;
        a.gdn_state.conv_slot_stride = 3u * gdn_qkv;
        a.gdn_state.conv_layer_stride = 0u;
        a.gdn_state.conv_history_stride = gdn_qkv;
        a.gdn_state.recurrent_slot_stride = static_cast<uint64_t>(gdn_vheads) * 128u * 128u;
        a.gdn_state.recurrent_layer_stride = 0u;
        a.gdn_state.num_gdn_states = 1u;
        a.gdn_state.max_sequences = max_rows;
        a.gdn_state.conv_dim = gdn_qkv;
        a.gdn_state.conv_dim_padded = gdn_qkv;
        a.gdn_state.conv_history = 3u;
        a.gdn_state.num_v_heads = gdn_vheads;
        a.gdn_state.head_k = 128u;
        a.gdn_state.head_v = 128u;

        a.kv_dtype = kv_dtype;
        constexpr uint32_t kPageTok = 16u;
        const uint32_t elems_per_tok = qsa_kvheads * 256u;
        const uint32_t elems_per_pg = kPageTok * elems_per_tok;
        if (kv_dtype == krn::KVCacheDType::FP8_E4M3) {
            std::construct_at(&a.kv_fp8);
            a.kv_fp8.k_pool = d_kv_fp8_k;
            a.kv_fp8.v_pool = d_kv_fp8_v;
            a.kv_fp8.k_scale_pool = d_kv_fp8_k_scales;
            a.kv_fp8.v_scale_pool = d_kv_fp8_v_scales;
            a.kv_fp8.num_pages = max_rows;
            a.kv_fp8.num_attention_layers = 1u;
            a.kv_fp8.kv_heads = qsa_kvheads;
            a.kv_fp8.page_tokens = kPageTok;
            a.kv_fp8.head_dim = 256u;
            a.kv_fp8.elems_per_token = elems_per_tok;
            a.kv_fp8.elems_per_page = elems_per_pg;
            a.kv_fp8.elems_per_layer = max_rows * elems_per_pg;
        } else {
            a.kv_bf16.k_pool = d_kv_k;
            a.kv_bf16.v_pool = d_kv_v;
            a.kv_bf16.num_pages = max_rows;
            a.kv_bf16.num_attention_layers = 1u;
            a.kv_bf16.kv_heads = qsa_kvheads;
            a.kv_bf16.page_tokens = kPageTok;
            a.kv_bf16.head_dim = 256u;
            a.kv_bf16.elems_per_token = elems_per_tok;
            a.kv_bf16.elems_per_page = elems_per_pg;
            a.kv_bf16.elems_per_layer = max_rows * elems_per_pg;
        }
        a.table.block_tables = d_table;
        a.table.block_table_stride = 2u;
        a.table.max_sequences = max_rows;
        a.qsa_compress_ratio = 4u;
        a.qsa_max_blocks = 8u;
        a.qsa_top_k = 8u;
        a.qsa_scale = 1.0f / std::sqrt(256.0f);
        a.block_mask = d_mask;
        a.mask_bytes = 4096u;
        a.qsa_scores = d_qsa_scores;
        a.qsa_state.pooled_base = d_qsa_pooled;
        a.qsa_state.partial_base = d_qsa_partial;
        a.qsa_state.pool_count_base = d_qsa_pool_cnt;
        a.qsa_state.partial_count_base = d_qsa_part_cnt;
        a.qsa_state.pooled_slot_stride = 4u * 128u;
        a.qsa_state.pooled_layer_stride = 0u;
        a.qsa_state.partial_slot_stride = 4u * 128u;
        a.qsa_state.partial_layer_stride = 0u;
        a.qsa_state.count_slot_stride = 1u;
        a.qsa_state.count_layer_stride = 0u;
        a.qsa_state.num_qsa_states = 1u;
        a.qsa_state.max_sequences = max_rows;
        a.qsa_state.compress_ratio = 4u;
        a.qsa_state.head_dim = 128u;
        a.qsa_state.max_blocks = 4u;

        a.rows = rows;
        a.eps = 1e-6f;
        a.rope_theta = 1000000.0f;
        a.tp_size = tp_size;
        a.tp_rank = tp_rank;
        a.gdn_val_heads = gdn_vheads;
        a.gdn_key_heads = gdn_kheads;
        a.qsa_num_heads = qsa_qheads;
        a.qsa_kv_heads = qsa_kvheads;
        a.moe_inter = moe_inter;
        return a;
    }

    q4::McuFlashNextLmHeadPlan make_lm_head_plan(uint32_t rows) const {
        q4::McuFlashNextLmHeadPlan p{};
        p.valid = true;
        p.is_exl3 = false;
        p.hidden = reinterpret_cast<const uint16_t*>(d_final);
        p.codes = d_lm_codes;
        p.scales = d_lm_scales;
        p.out_tokens = d_lm_out_tokens;
        p.rows = rows;
        p.max_input_rows = max_rows;
        p.hidden_size = krn::kQwen4FlashNextHidden;
        p.hidden_row_stride = krn::kQwen4FlashNextHidden;
        p.vocab = lm_vocab;
        p.vocab_offset = lm_vocab_offset;
        p.num_blocks = std::min<uint32_t>(krn::kQwen4FlashNextMcuLmHeadBlocks,
                                          std::max<uint32_t>(1u, (lm_vocab + 7u) / 8u));
        return p;
    }

    void release() noexcept {
        if (device < 0) return;
        auto scope = shelf::gpu::ScopedDevice::create(device);
        if (scope.ok()) {
            for (void* p : allocs) {
                shelf::gpu::discard_cleanup_result(hipFree(p));
            }
        }
        allocs.clear();
        device = -1;
    }

    ~SyntheticFlashNextRank() noexcept { release(); }
};

int32_t cpu_argmax_int8_w32(
    const uint16_t* h_row,
    const std::vector<const SyntheticFlashNextRank*>& ranks) {
    constexpr uint32_t kH = krn::kQwen4FlashNextHidden;
    constexpr uint32_t kGroups = kH / 32u;
    float best_val = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    for (const SyntheticFlashNextRank* rk : ranks) {
        for (uint32_t v = 0u; v < rk->lm_vocab; ++v) {
            float acc = 0.0f;
            for (uint32_t g = 0u; g < kGroups; ++g) {
                const float sc = f16_to_f32(rk->h_lm_scales[static_cast<std::size_t>(v) * kGroups + g]);
                float gacc = 0.0f;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    const uint32_t idx = g * 32u + k;
                    const float x = bf16_to_f32(h_row[idx]);
                    const int8_t c = static_cast<int8_t>(
                        rk->h_lm_codes[static_cast<std::size_t>(v) * kH + idx]);
                    gacc += x * static_cast<float>(c);
                }
                acc += gacc * sc;
            }
            const int32_t gid = static_cast<int32_t>(rk->lm_vocab_offset + v);
            if (krn::qwen4_flashnext_mcu_better(acc, gid, best_val, best_id)) {
                best_val = acc;
                best_id = gid;
            }
        }
    }
    return best_id;
}

void test_single_gpu_parity_and_burst(int dev) {
    const auto img_dec = mcu::gpu_mcu_qwen4_flashnext_decode_image();
    const auto img_ver = mcu::gpu_mcu_qwen4_flashnext_verify_image();
    const auto img_aux = mcu::gpu_mcu_qwen4_flashnext_aux_image();
    check(img_dec.data != nullptr && img_dec.bytes > 0u, "decode HSACO image present");
    check(img_ver.data != nullptr && img_ver.bytes > 0u, "verify HSACO image present");
    check(img_aux.data != nullptr && img_aux.bytes > 0u, "aux HSACO image present");

    setenv("SHELF_MCU", "1", 1);
    unsetenv("SHELF_MCU_FLASHNEXT");
    check(q4::mcu_flashnext_enabled(dev), "GPU-MCU FlashNext enabled on R9700");

    auto scope = shelf::gpu::ScopedDevice::create(dev);
    check(scope.ok(), "set dev 0");

    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "create stream");

    q4::McuFlashNextRuntime* mcu_rt = nullptr;

    // 1. Standalone vs GPU-MCU parity across GDN/QSA, BF16/FP8_E4M3, rows=1/4
    const std::pair<bool, krn::KVCacheDType> configs[] = {
        {false, krn::KVCacheDType::BF16},
        {true, krn::KVCacheDType::BF16},
        {true, krn::KVCacheDType::FP8_E4M3},
    };
    for (const auto& [use_qsa, kv] : configs) {
        for (uint32_t rows : {1u, 4u}) {
            if (mcu_rt != nullptr) {
                check(q4::release_qwen4_flashnext_mcu_runtime(mcu_rt).ok(),
                      "release MCU before standalone");
            }
            SyntheticFlashNextRank rk;
            const bool init_ok = rk.init(dev, 1u, 0u, rows, use_qsa, kv);
            check(init_ok, "init TP1 synthetic rank");
            if (!init_ok) continue;

            auto args = rk.make_args(rows, 2u);
            const bool use_multi = rows >= 2u;
            const hipError_t lerr = use_multi
                ? krn::launch_qwen4_flashnext_verify_megakernel(args, stream)
                : krn::launch_qwen4_flashnext_megakernel(args, stream);
            check(lerr == hipSuccess, "standalone TP1 launch");
            wait_for_stream(stream, "standalone TP1");

            std::vector<uint16_t> out_ref(static_cast<std::size_t>(rows) * krn::kQwen4FlashNextHidden);
            check(hipMemcpy(out_ref.data(), rk.d_final, out_ref.size() * 2u,
                            hipMemcpyDeviceToHost) == hipSuccess, "copy ref");

            check(rk.reset_state(), "reset state before MCU");
            const auto plan = rk.make_lm_head_plan(rows);
            bool tail_done = false;
            auto exec_res = q4::try_qwen4_flashnext_mcu_execute(
                mcu_rt, args, use_multi, /*retain_resident=*/true, stream, &plan, &tail_done);
            check(exec_res.ok() && exec_res.value(), "MCU TP1 chained execute");
            check(tail_done, "MCU TP1 chained lm_head executed");

            std::vector<uint16_t> out_mcu(out_ref.size());
            std::vector<int32_t> gpu_toks(rows, -1);
            uint32_t err_word = 0u;
            check(hipMemcpy(out_mcu.data(), rk.d_final, out_mcu.size() * 2u,
                            hipMemcpyDeviceToHost) == hipSuccess, "copy mcu");
            check(hipMemcpy(gpu_toks.data(), rk.d_lm_out_tokens, rows * sizeof(int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "copy gpu tokens");
            check(hipMemcpy(&err_word, rk.d_error, sizeof(uint32_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "copy err");
            check(err_word == 0u, "MCU TP1 error_word == 0");

            float max_diff = 0.0f;
            bool non_zero = false;
            bool all_finite = true;
            for (std::size_t i = 0u; i < out_ref.size(); ++i) {
                const float r = bf16_to_f32(out_ref[i]);
                const float m = bf16_to_f32(out_mcu[i]);
                if (!std::isfinite(r) || !std::isfinite(m)) all_finite = false;
                if (m != 0.0f) non_zero = true;
                max_diff = std::max(max_diff, std::fabs(r - m));
            }
            check(all_finite && non_zero && max_diff <= 1e-2f,
                  "TP1 parity qsa=" + std::to_string(use_qsa) +
                      " kv=" + std::to_string(static_cast<int>(kv)) +
                      " rows=" + std::to_string(rows) + " max_diff=" + std::to_string(max_diff));

            for (uint32_t r = 0u; r < rows; ++r) {
                const int32_t ref_tok = cpu_argmax_int8_w32(
                    out_mcu.data() + static_cast<std::size_t>(r) * krn::kQwen4FlashNextHidden,
                    {&rk});
                check(gpu_toks[r] == ref_tok,
                      "TP1 chained lm_head+argmax row " + std::to_string(r) +
                          " got=" + std::to_string(gpu_toks[r]) + " ref=" + std::to_string(ref_tok));
            }
        }
    }

    // 2. Autonomous multi-step AR burst parity (steps=4, rows=2) vs 4 single chained steps
    {
        constexpr uint32_t kRows = 2u;
        constexpr uint32_t kSteps = 4u;
        SyntheticFlashNextRank rk;
        check(rk.init(dev, 1u, 0u, kRows, /*qsa_layer=*/true, krn::KVCacheDType::FP8_E4M3),
              "init TP1 burst rank");
        auto args = rk.make_args(kRows, 2u);
        const auto plan = rk.make_lm_head_plan(kRows);

        // Reference: 4 single chained MCU steps
        std::array<std::array<int32_t, kRows>, kSteps> ref_steps{};
        std::vector<int32_t> cur_toks = {3, 4};
        std::vector<uint32_t> cur_pos = {0u, 0u};
        for (uint32_t s = 0u; s < kSteps; ++s) {
            check(hipMemcpy(rk.d_tokens, cur_toks.data(), kRows * sizeof(int32_t),
                            hipMemcpyHostToDevice) == hipSuccess, "upload step toks");
            check(hipMemcpy(rk.d_positions, cur_pos.data(), kRows * sizeof(uint32_t),
                            hipMemcpyHostToDevice) == hipSuccess, "upload step pos");
            bool tail_done = false;
            auto res = q4::try_qwen4_flashnext_mcu_execute(
                mcu_rt, args, /*use_multi=*/true, /*retain_resident=*/true, stream,
                &plan, &tail_done);
            check(res.ok() && res.value() && tail_done, "ref step execute");
            check(hipMemcpy(cur_toks.data(), rk.d_lm_out_tokens, kRows * sizeof(int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "copy ref step toks");
            for (uint32_t r = 0u; r < kRows; ++r) {
                ref_steps[s][r] = cur_toks[r];
                cur_pos[r] += 1u;
            }
        }

        // Autonomous burst: 1 epoch for all 4 steps
        check(rk.reset_state(), "reset before burst");
        mcu::McuMultiReqBurstContext burst{};
        burst.max_burst_steps = kSteps;
        burst.has_mcu_ple = false;
        for (uint32_t r = 0u; r < kRows; ++r) {
            burst.initial_tokens[r] = static_cast<int32_t>(3u + r);
            burst.initial_positions[r] = 0u;
            burst.initial_rope_positions[r] = 0u;
            burst.row_remaining_tokens[r] = kSteps;
            burst.row_kv_steps_left[r] = 16u;
            burst.row_ignore_eos[r] = 1u;
        }
        bool tail_done = false;
        bool burst_done = false;
        auto bres = q4::try_qwen4_flashnext_mcu_execute(
            mcu_rt, args, /*use_multi=*/true, /*retain_resident=*/true, stream,
            &plan, &tail_done, &burst, nullptr, &burst_done);
        check(bres.ok() && bres.value() && tail_done && burst_done, "TP1 autonomous burst execute");
        check(burst.executed && burst.steps_executed == kSteps,
              "TP1 burst executed 4 steps (got " + std::to_string(burst.steps_executed) + ")");
        for (uint32_t s = 0u; s < kSteps; ++s) {
            for (uint32_t r = 0u; r < kRows; ++r) {
                check(burst.step_tokens[s][r] == ref_steps[s][r],
                      "TP1 burst step=" + std::to_string(s) + " row=" + std::to_string(r) +
                          " got=" + std::to_string(burst.step_tokens[s][r]) +
                          " ref=" + std::to_string(ref_steps[s][r]));
            }
        }

        // 3. Steady-state VRAM leak check (0 B over 8 burst epochs)
        std::size_t free0 = 0u, total0 = 0u;
        check(hipMemGetInfo(&free0, &total0) == hipSuccess, "hipMemGetInfo before");
        for (int it = 0; it < 8; ++it) {
            check(rk.reset_state(), "reset leak loop");
            burst.executed = false;
            burst.steps_executed = 0u;
            auto lr = q4::try_qwen4_flashnext_mcu_execute(
                mcu_rt, args, true, true, stream, &plan, &tail_done, &burst, nullptr, &burst_done);
            check(lr.ok() && lr.value() && burst_done, "leak loop burst");
        }
        std::size_t free1 = 0u, total1 = 0u;
        check(hipMemGetInfo(&free1, &total1) == hipSuccess, "hipMemGetInfo after");
        std::printf("  [1-GPU] steady-state free_before=%zu free_after=%zu delta=%lld B\n",
                    free0, free1, static_cast<long long>(free0) - static_cast<long long>(free1));
        check(free0 == free1, "TP1 steady-state VRAM leak == 0 B (delta=" +
              std::to_string(static_cast<long long>(free0) - static_cast<long long>(free1)) + ")");
    }

    const auto st = q4::get_qwen4_flashnext_mcu_stats(mcu_rt);
    check(st.shared_wgp && st.decode_grid == 128u && st.verify_grid == 128u, "TP1 shared grid");
    check(st.host_doorbell_kicks == 0u, "TP1 host_doorbell_kicks == 0");
    check(st.burst_epochs >= 9u && st.burst_total_steps >= 36u, "TP1 burst stats recorded");
    std::printf("  [1-GPU] Flash-Next MCU stats: decode_grid=%u verify_grid=%u shared_wgp=%u "
                "epochs=%llu burst_epochs=%llu burst_steps=%llu chained=%llu kicks=%llu\n",
                st.decode_grid, st.verify_grid, st.shared_wgp ? 1u : 0u,
                static_cast<unsigned long long>(st.epochs),
                static_cast<unsigned long long>(st.burst_epochs),
                static_cast<unsigned long long>(st.burst_total_steps),
                static_cast<unsigned long long>(st.chained_lm_head_epochs),
                static_cast<unsigned long long>(st.host_doorbell_kicks));

    check(q4::release_qwen4_flashnext_mcu_runtime(mcu_rt).ok(), "stop MCU runtime");
    check(!q4::get_qwen4_flashnext_mcu_stats(mcu_rt).resident_active, "resident stopped");
    check(q4::destroy_qwen4_flashnext_mcu_runtime(mcu_rt).ok(), "destroy MCU runtime");
    check(hipStreamDestroy(stream) == hipSuccess, "destroy stream");
}

void test_multi_gpu_p2p(const std::vector<int>& devs) {
    const uint32_t tp = static_cast<uint32_t>(devs.size());
    std::printf("  [TP=%u] Testing Flash-Next GPU-MCU P2P Decode + Chained LM Head + Burst...\n", tp);

    constexpr uint32_t kRows = 2u;
    constexpr uint32_t kSteps = 4u;
    std::vector<SyntheticFlashNextRank> ranks(tp);
    std::vector<hipStream_t> streams(tp, nullptr);
    std::vector<q4::McuFlashNextRuntime*> rts(tp, nullptr);
    std::vector<void*> inboxes(tp, nullptr);
    std::vector<uint32_t*> flags(tp, nullptr);
    std::vector<uint32_t*> seqs(tp, nullptr);
    uint32_t* h_aborted = nullptr;
    check(hipHostMalloc(&h_aborted, sizeof(uint32_t),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess,
          "alloc aborted");
    if (h_aborted) *h_aborted = 0u;

    const std::size_t inbox_bytes = krn::qwen4_flashnext_mcu_inbox_bytes(tp);
    const std::size_t flags_bytes = 64ull * 4ull * tp * 16ull * sizeof(uint32_t);
    const std::size_t seq_bytes = 64ull * sizeof(uint32_t);

    for (uint32_t r = 0u; r < tp; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devs[r]);
        check(scope.ok(), "set dev tp");
        for (uint32_t peer = 0u; peer < tp; ++peer) {
            if (peer == r) continue;
            const hipError_t pe = hipDeviceEnablePeerAccess(devs[peer], 0u);
            check(pe == hipSuccess || pe == hipErrorPeerAccessAlreadyEnabled, "enable p2p");
        }
        check(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking) == hipSuccess, "stream");
        check(ranks[r].init(devs[r], tp, r, kRows, /*qsa_layer=*/true, krn::KVCacheDType::FP8_E4M3),
              "init tp rank");
        check(hipMalloc(&inboxes[r], inbox_bytes) == hipSuccess, "alloc inbox");
        check(hipMalloc(&flags[r], flags_bytes) == hipSuccess, "alloc flags");
        check(hipMemset(flags[r], 0, flags_bytes) == hipSuccess, "zero flags");
        check(hipMalloc(&seqs[r], seq_bytes) == hipSuccess, "alloc seq");
        check(hipMemset(seqs[r], 0, seq_bytes) == hipSuccess, "zero seq");
        check(hipDeviceSynchronize() == hipSuccess, "sync tp init");
    }

    auto make_tp_args = [&](uint32_t r) {
        auto a = ranks[r].make_args(kRows, 2u);
        for (uint32_t k = 0u; k < tp; ++k) {
            a.fg4_inbox[k] = inboxes[k];
            a.fg4_flags[k] = flags[k];
        }
        a.fg4_seq = seqs[r];
        a.fg4_aborted = h_aborted;
        return a;
    };

    // 1. Standalone TP=2 vs GPU-MCU TP=2 chained execute
    std::vector<std::vector<uint16_t>> ref_out(tp);
    {
        std::barrier sync_bar(tp);
        std::vector<std::thread> ths;
        for (uint32_t r = 0u; r < tp; ++r) {
            ths.emplace_back([&, r]() {
                auto scope = shelf::gpu::ScopedDevice::create(devs[r]);
                auto a = make_tp_args(r);
                sync_bar.arrive_and_wait();
                const hipError_t le = krn::launch_qwen4_flashnext_verify_megakernel(a, streams[r]);
                check(le == hipSuccess, "standalone TP launch");
                wait_for_stream(streams[r], "standalone TP");
                ref_out[r].resize(static_cast<std::size_t>(kRows) * krn::kQwen4FlashNextHidden);
                check(hipMemcpy(ref_out[r].data(), ranks[r].d_final,
                                ref_out[r].size() * 2u, hipMemcpyDeviceToHost) == hipSuccess,
                      "copy tp ref");
            });
        }
        for (auto& t : ths) t.join();
    }

    for (uint32_t r = 0u; r < tp; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devs[r]);
        check(ranks[r].reset_state(), "reset tp rank");
        check(hipMemset(flags[r], 0, flags_bytes) == hipSuccess, "zero flags");
        check(hipMemset(seqs[r], 0, seq_bytes) == hipSuccess, "zero seq");
        check(hipDeviceSynchronize() == hipSuccess, "sync tp reset");
    }

    // 2. GPU-MCU TP=2 autonomous multi-step burst (4 steps, 2 rows)
    rt::TpBarrierGroup agreement(static_cast<int>(tp), devs, nullptr);
    std::vector<mcu::McuMultiReqBurstContext> bursts(tp);
    std::vector<std::vector<uint16_t>> mcu_out0(tp);
    {
        std::barrier sync_bar(tp);
        std::vector<std::thread> ths;
        for (uint32_t r = 0u; r < tp; ++r) {
            ths.emplace_back([&, r]() {
                auto scope = shelf::gpu::ScopedDevice::create(devs[r]);
                auto a = make_tp_args(r);
                const auto plan = ranks[r].make_lm_head_plan(kRows);
                bool tail_done = false;
                sync_bar.arrive_and_wait();
                auto invalid = a;
                if (r == 1u) invalid.fg4_seq = nullptr;
                auto reject = q4::try_qwen4_flashnext_mcu_execute(
                    rts[r], invalid, true, true, streams[r], &plan, &tail_done,
                    nullptr, nullptr, nullptr, &agreement);
                check(reject.ok() && !reject.value() && !tail_done, "asymmetric TP fallback");
                check(q4::get_qwen4_flashnext_mcu_stats(rts[r]).epochs == 0u, "no partial epoch");
                auto res = q4::try_qwen4_flashnext_mcu_execute(
                    rts[r], a, true, true, streams[r], &plan, &tail_done,
                    nullptr, nullptr, nullptr, &agreement);
                check(res.ok() && res.value() && tail_done, "MCU TP chained step");
                mcu_out0[r].resize(static_cast<std::size_t>(kRows) * krn::kQwen4FlashNextHidden);
                check(hipMemcpy(mcu_out0[r].data(), ranks[r].d_final,
                                mcu_out0[r].size() * 2u, hipMemcpyDeviceToHost) == hipSuccess,
                      "copy tp mcu");

                sync_bar.arrive_and_wait();
                check(ranks[r].reset_state(), "reset tp burst");
                check(hipMemset(flags[r], 0, flags_bytes) == hipSuccess, "zero flags");
                check(hipMemset(seqs[r], 0, seq_bytes) == hipSuccess, "zero seq");
                check(hipDeviceSynchronize() == hipSuccess, "sync tp burst reset");
                sync_bar.arrive_and_wait();

                auto& b = bursts[r];
                b.max_burst_steps = kSteps;
                b.has_mcu_ple = false;
                for (uint32_t i = 0u; i < kRows; ++i) {
                    b.initial_tokens[i] = static_cast<int32_t>(3u + i);
                    b.initial_positions[i] = 0u;
                    b.initial_rope_positions[i] = 0u;
                    b.row_remaining_tokens[i] = kSteps;
                    b.row_kv_steps_left[i] = 16u;
                    b.row_ignore_eos[i] = 1u;
                }
                bool bdone = false;
                auto bres = q4::try_qwen4_flashnext_mcu_execute(
                    rts[r], a, true, true, streams[r], &plan, &tail_done, &b, nullptr, &bdone, &agreement);
                check(bres.ok() && bres.value() && bdone, "MCU TP burst");
            });
        }
        for (auto& t : ths) t.join();
    }

    for (uint32_t r = 0u; r < tp; ++r) {
        float max_diff = 0.0f;
        for (std::size_t i = 0u; i < ref_out[r].size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(bf16_to_f32(ref_out[r][i]) -
                                                    bf16_to_f32(mcu_out0[r][i])));
        }
        check(max_diff <= 1e-2f,
              "TP=" + std::to_string(tp) + " rank=" + std::to_string(r) +
                  " parity max_diff=" + std::to_string(max_diff));
        check(bursts[r].executed && bursts[r].steps_executed == kSteps,
              "TP burst steps rank=" + std::to_string(r));
        const auto st = q4::get_qwen4_flashnext_mcu_stats(rts[r]);
        check(st.host_doorbell_kicks == 0u, "TP kicks==0 rank=" + std::to_string(r));
        check(st.shared_wgp && st.decode_grid == 128u && st.verify_grid == 128u, "TP shared grid");
        check(st.epochs == 2u && st.burst_epochs == 1u && st.burst_total_steps == kSteps,
              "TP epochs and burst length");
        check(*h_aborted == 0u, "TP abort flag clear");
        for (uint32_t s = 0u; s < kSteps; ++s) {
            for (uint32_t i = 0u; i < kRows; ++i) {
                check(bursts[r].step_tokens[s][i] == bursts[0].step_tokens[s][i],
                      "TP burst cross-rank exact match step=" + std::to_string(s) +
                          " row=" + std::to_string(i));
            }
        }
    }

    for (uint32_t r = 0u; r < tp; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devs[r]);
        check(q4::destroy_qwen4_flashnext_mcu_runtime(rts[r]).ok(), "destroy TP runtime");
        shelf::gpu::discard_cleanup_result(hipFree(inboxes[r]));
        shelf::gpu::discard_cleanup_result(hipFree(flags[r]));
        shelf::gpu::discard_cleanup_result(hipFree(seqs[r]));
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(streams[r]));
    }
    if (h_aborted) shelf::gpu::discard_cleanup_result(hipHostFree(h_aborted));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    uint32_t min_gpus = 1u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--min-gpus") == 0 && i + 1 < argc) {
            min_gpus = static_cast<uint32_t>(std::atoi(argv[++i]));
        }
    }

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP devices\n");
        return 77;
    }

    setenv("SHELF_MCU", "1", 1);
    unsetenv("SHELF_MCU_FLASHNEXT");

    std::vector<int> r9700_devs;
    for (int d = 0; d < count; ++d) {
        if (q4::mcu_flashnext_enabled(d)) {
            r9700_devs.push_back(d);
        }
    }
    if (r9700_devs.size() < min_gpus) {
        std::printf("SKIP: need >= %u 32-WGP RDNA4 GPUs (found %zu)\n",
                    min_gpus, r9700_devs.size());
        return 77;
    }

    std::printf("=== Qwen3.8-Flash-Next GPU-MCU P2P Verification (found %zu R9700) ===\n",
                r9700_devs.size());
    test_single_gpu_parity_and_burst(r9700_devs[0]);

    auto find_p2p_pair = [&]() -> std::vector<int> {
        for (std::size_t i = 0u; i < r9700_devs.size(); ++i) {
            for (std::size_t j = i + 1u; j < r9700_devs.size(); ++j) {
                int a = 0, b = 0;
                if (hipDeviceCanAccessPeer(&a, r9700_devs[i], r9700_devs[j]) == hipSuccess &&
                    hipDeviceCanAccessPeer(&b, r9700_devs[j], r9700_devs[i]) == hipSuccess &&
                    a != 0 && b != 0) {
                    return {r9700_devs[i], r9700_devs[j]};
                }
            }
        }
        return {};
    };

    const auto p2p2 = find_p2p_pair();
    if (p2p2.size() == 2u) {
        test_multi_gpu_p2p(p2p2);
    } else if (min_gpus >= 2u) {
        std::printf("SKIP: no bidirectional P2P pair found\n");
        return 77;
    }

    std::printf("test_gpu_mcu_qwen38fn_p2p_gpu: pass=%d fail=%d\n", g_pass.load(), g_fail.load());
    return g_fail == 0 ? 0 : 1;
}
