#include <shelf/core/memory/types.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.h>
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
namespace qnt = ::shelf::quantization;
namespace rt_ns = ::shelf::runtime;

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

void test_mtp_draft_m16_scratch_bounds_and_parity(int dev) {
    const mcu::GpuMcuWorkerImage img = ::shelf::qwen4::gpu_mcu_qwen4_mtp_draft_image();
    check(img.data != nullptr && img.bytes > 0u, "mtp draft image non-empty");
    if (img.data == nullptr || img.bytes == 0u) return;

    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, false);
    check(part_r.ok(), "cu partition create");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    const uint32_t worker_cus = part.worker_cu_count();
    const uint32_t grid = worker_cus * 2u;
    check(grid >= 96u, "active grid sufficient for mtp draft M=16");

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::Host, mcu::kAqlDefaultQueueSize,
        part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "aql queue create");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    auto co_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4MtpDraftFp8Symbol);
    check(co_r.ok(), "load qwen4_35b_mtp_draft_fp8 code object");
    if (!co_r.ok()) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_draft = co_r.release();
    const auto& meta = co_draft.metadata();
    const std::size_t ka_bytes = std::max<std::size_t>(
        meta.kernarg_segment_size,
        static_cast<std::size_t>(mcu::kMcuChainRecOffset) + sizeof(mcu::McuChainRec));
    auto ka_r = queue.allocate_kernarg(ka_bytes, 1u);
    check(ka_r.ok(), "allocate kernarg");
    if (!ka_r.ok()) {
        (void)co_draft.shutdown();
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
        (void)co_draft.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
    };

    uint32_t rng = 0x5EED1616u;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    auto next_f = [&](float scale) -> float {
        const float u = static_cast<float>(static_cast<int32_t>(next_u32() >> 8u) - 8388608) / 8388608.0f;
        return u * scale;
    };

    constexpr uint32_t kMaxM = krn::kQwen4_35bMtpMaxM;
    constexpr uint32_t kH = krn::kQwen4_35bHidden;
    constexpr uint32_t kW = krn::kQwen4_35bWidth;
    constexpr uint32_t kHc = krn::kQwen4_35bHc;
    constexpr uint32_t kI = krn::kQwen4_35bMoeInter;
    constexpr uint32_t kE = krn::kQwen4_35bExperts;
    constexpr uint32_t kVocab = 64u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kNumPages = 2u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 256u;
    constexpr std::size_t kGuardBytes = 6u * 1024u * 1024u;
    constexpr uint8_t kCanaryByte = 0xA5u;

    auto make_bf16_weight = [&](uint32_t rows, uint32_t cols, float scale,
                                float diag_boost = 0.0f) -> rt_ns::WeightSlot {
        const std::size_t n = static_cast<std::size_t>(rows) * cols;
        std::vector<::shelf::bf16_t> h(n);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < cols; ++c) {
                float v = next_f(scale);
                if (diag_boost != 0.0f && r == c) v += diag_boost;
                h[static_cast<std::size_t>(r) * cols + c] = f2bf(v);
            }
        }
        void* d = dev_alloc(n * sizeof(::shelf::bf16_t));
        check(d != nullptr &&
              hipMemcpy(d, h.data(), n * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload bf16 weight");
        rt_ns::WeightSlot ws{};
        ws.format = qnt::WeightFormat::Bf16;
        ws.rows = rows;
        ws.cols = cols;
        ws.k_padded = cols;
        ws.experts = 1u;
        ws.payload.bf16.data = d;
        return ws;
    };

    auto make_router_weight = [&]() -> rt_ns::WeightSlot {
        const std::size_t n = static_cast<std::size_t>(kE) * kH;
        std::vector<::shelf::bf16_t> h(n);
        for (uint32_t e = 0u; e < kE; ++e) {
            const uint32_t blk = (e < 128u) ? (e >> 3u) : 0xFFFFFFFFu;
            for (uint32_t c = 0u; c < kH; ++c) {
                float v = next_f(0.15f);
                if (blk < kMaxM && (c >> 7u) == blk) {
                    v += 0.6f;
                }
                h[static_cast<std::size_t>(e) * kH + c] = f2bf(v);
            }
        }
        void* d = dev_alloc(n * sizeof(::shelf::bf16_t));
        check(d != nullptr &&
              hipMemcpy(d, h.data(), n * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload router weight");
        rt_ns::WeightSlot ws{};
        ws.format = qnt::WeightFormat::Bf16;
        ws.rows = kE;
        ws.cols = kH;
        ws.k_padded = kH;
        ws.experts = 1u;
        ws.payload.bf16.data = d;
        return ws;
    };

    auto make_exl3_weight = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                bool distinct_experts,
                                uint16_t svh_mag = 0x3C00u) -> rt_ns::WeightSlot {
        const std::size_t expert_code_bytes = (static_cast<std::size_t>(rows) * cols) / 2u;
        const std::size_t expert_suh_bytes = static_cast<std::size_t>(cols) * sizeof(uint16_t);
        const std::size_t expert_svh_bytes = static_cast<std::size_t>(rows) * sizeof(uint16_t);
        const std::size_t stored_experts = distinct_experts ? experts : 1u;
        const std::size_t total_code_words = (expert_code_bytes * stored_experts) / sizeof(uint32_t);
        const std::size_t total_suh = static_cast<std::size_t>(cols) * stored_experts;
        const std::size_t total_svh = static_cast<std::size_t>(rows) * stored_experts;

        std::vector<uint32_t> hc(total_code_words);
        for (std::size_t i = 0u; i < total_code_words; ++i) hc[i] = next_u32();
        std::vector<uint16_t> h_suh(total_suh), h_svh(total_svh);
        for (std::size_t i = 0u; i < total_suh; ++i) h_suh[i] = (next_u32() & 1u) ? 0x3C00u : 0xBC00u;
        for (std::size_t i = 0u; i < total_svh; ++i) {
            h_svh[i] = (next_u32() & 1u) ? svh_mag : static_cast<uint16_t>(svh_mag | 0x8000u);
        }

        void* dc = dev_alloc(total_code_words * sizeof(uint32_t));
        void* dsu = dev_alloc(total_suh * sizeof(uint16_t));
        void* dsv = dev_alloc(total_svh * sizeof(uint16_t));
        check(dc != nullptr && dsu != nullptr && dsv != nullptr &&
              hipMemcpy(dc, hc.data(), total_code_words * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dsu, h_suh.data(), total_suh * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dsv, h_svh.data(), total_svh * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload exl3 weight");
        rt_ns::WeightSlot ws{};
        ws.format = qnt::WeightFormat::Exl3Mul24;
        ws.rows = rows;
        ws.cols = cols;
        ws.k_padded = cols;
        ws.experts = experts;
        ws.payload.exl3.codes = dc;
        ws.payload.exl3.suh = dsu;
        ws.payload.exl3.svh = dsv;
        ws.payload.exl3.ka = 4u;
        ws.payload.exl3.half_rate = false;
        ws.payload.exl3.cpu_nmajor = true;
        ws.payload.exl3.codes_batch_stride_bytes = distinct_experts ? expert_code_bytes : 0u;
        ws.payload.exl3.suh_batch_stride_bytes = distinct_experts ? expert_suh_bytes : 0u;
        ws.payload.exl3.svh_batch_stride_bytes = distinct_experts ? expert_svh_bytes : 0u;
        return ws;
    };

    auto make_param = [&](uint32_t elems, float scale) -> rt_ns::StaticParameterSlot {
        std::vector<::shelf::bf16_t> h(elems);
        for (uint32_t i = 0u; i < elems; ++i) h[i] = f2bf(next_f(scale));
        void* d = dev_alloc(elems * sizeof(::shelf::bf16_t));
        check(d != nullptr &&
              hipMemcpy(d, h.data(), elems * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload param");
        rt_ns::StaticParameterSlot ps{};
        ps.device_ptr = d;
        return ps;
    };

    std::array<rt_ns::WeightSlot, 23> h_weights{};
    h_weights[0] = make_bf16_weight(kVocab, kH, 0.5f);
    h_weights[1] = make_bf16_weight(kH, kH, 0.04f);
    h_weights[2] = make_bf16_weight(kH, kH, 0.04f, 1.0f);
    h_weights[3] = make_exl3_weight(8192u, kH, 1u, false);
    h_weights[4] = make_exl3_weight(512u, kH, 1u, false);
    h_weights[5] = make_exl3_weight(512u, kH, 1u, false);
    h_weights[6] = make_exl3_weight(kH, 4096u, 1u, false, 0x2400u);
    h_weights[7] = make_router_weight();
    h_weights[8] = make_bf16_weight(1u, kH, 0.25f);
    h_weights[9] = make_exl3_weight(kI, kH, 1u, false);
    h_weights[10] = make_exl3_weight(kI, kH, 1u, false);
    h_weights[11] = make_exl3_weight(kH, kI, 1u, false);
    h_weights[12] = make_exl3_weight(kI, kH, kE, true);
    h_weights[13] = make_exl3_weight(kI, kH, kE, true);
    h_weights[14] = make_exl3_weight(kH, kI, kE, true);
    h_weights[15] = make_bf16_weight(256u, kW, 0.08f);
    h_weights[16] = make_bf16_weight(kW, 256u, 0.08f);
    h_weights[17] = make_bf16_weight(kHc, kW, 0.08f);
    h_weights[18] = make_bf16_weight(256u, kW, 0.08f);
    h_weights[19] = make_bf16_weight(kW, 256u, 0.08f);
    h_weights[20] = make_bf16_weight(kHc, kW, 0.08f);
    h_weights[21] = make_bf16_weight(256u, kW, 0.08f);
    h_weights[22] = make_bf16_weight(kW, 256u, 0.08f);

    std::array<rt_ns::StaticParameterSlot, 7> h_params{
        make_param(kH, 0.1f),
        make_param(kW, 0.1f),
        make_param(kW, 0.1f),
        make_param(kHeadDim, 0.1f),
        make_param(kHeadDim, 0.1f),
        make_param(kW, 0.1f),
        make_param(kW, 0.1f),
    };

    auto* d_weights = static_cast<rt_ns::WeightSlot*>(dev_alloc(sizeof(h_weights)));
    auto* d_params = static_cast<rt_ns::StaticParameterSlot*>(dev_alloc(sizeof(h_params)));
    auto* d_scratch = static_cast<uint8_t*>(dev_alloc(krn::kQwen4_35bMtpScratchBytes + kGuardBytes));
    auto* d_ctrl = static_cast<krn::Qwen4_35bCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bCtrl)));
    auto* d_vctrl = static_cast<krn::Qwen4_35bVerifyCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bVerifyCtrl)));
    auto* d_args = static_cast<krn::Qwen4_35bMtpDraftArgs*>(dev_alloc(sizeof(krn::Qwen4_35bMtpDraftArgs)));
    auto* d_toks = static_cast<int32_t*>(dev_alloc(kMaxM * sizeof(int32_t)));
    auto* d_pos = static_cast<uint32_t*>(dev_alloc(kMaxM * sizeof(uint32_t)));
    auto* d_hidden_in = static_cast<::shelf::bf16_t*>(dev_alloc(kMaxM * kW * sizeof(::shelf::bf16_t)));
    auto* d_wide_out = static_cast<::shelf::bf16_t*>(dev_alloc(kMaxM * kW * sizeof(::shelf::bf16_t)));
    auto* d_final_out = static_cast<::shelf::bf16_t*>(dev_alloc(kH * sizeof(::shelf::bf16_t)));

    const std::size_t kv_elems = static_cast<std::size_t>(kNumPages) * kPageTokens * kKvHeads * kHeadDim;
    const std::size_t kv_scales = static_cast<std::size_t>(kNumPages) * kPageTokens * kKvHeads;
    auto* d_k_pool = static_cast<uint8_t*>(dev_alloc(kv_elems));
    auto* d_v_pool = static_cast<uint8_t*>(dev_alloc(kv_elems));
    auto* d_ks_pool = static_cast<float*>(dev_alloc(kv_scales * sizeof(float)));
    auto* d_vs_pool = static_cast<float*>(dev_alloc(kv_scales * sizeof(float)));
    auto* d_bt = static_cast<uint32_t*>(dev_alloc(kNumPages * sizeof(uint32_t)));

    if (!d_weights || !d_params || !d_scratch || !d_ctrl || !d_vctrl || !d_args ||
        !d_toks || !d_pos || !d_hidden_in || !d_wide_out || !d_final_out ||
        !d_k_pool || !d_v_pool || !d_ks_pool || !d_vs_pool || !d_bt) {
        check(false, "device allocations");
        cleanup();
        return;
    }

    std::vector<::shelf::bf16_t> h_hidden_in(kMaxM * kW);
    for (uint32_t m = 0u; m < kMaxM; ++m) {
        for (uint32_t h = 0u; h < kHc; ++h) {
            for (uint32_t c = 0u; c < kH; ++c) {
                float v = next_f(0.15f);
                if ((c >> 7u) == m) v += 1.5f;
                h_hidden_in[static_cast<std::size_t>(m) * kW + static_cast<std::size_t>(h) * kH + c] = f2bf(v);
            }
        }
    }
    std::array<int32_t, kMaxM> h_toks{};
    std::array<uint32_t, kMaxM> h_pos{};
    for (uint32_t m = 0u; m < kMaxM; ++m) {
        h_toks[m] = static_cast<int32_t>((m * 3u + 1u) % kVocab);
        h_pos[m] = m;
    }
    std::array<uint32_t, kNumPages> h_bt{0u, 1u};

    check(hipMemcpy(d_weights, h_weights.data(), sizeof(h_weights), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_params, h_params.data(), sizeof(h_params), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_hidden_in, h_hidden_in.data(), h_hidden_in.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_bt, h_bt.data(), sizeof(h_bt), hipMemcpyHostToDevice) == hipSuccess,
          "upload static tables");

    auto make_base_args = [&]() -> krn::Qwen4_35bMtpDraftArgs {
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
        a.sink_tokens = 0u;
        a.window_tokens = 0u;
        a.kv_valid_from = 0u;
        a.sink_valid = 1u;
        a.rope_inv_freq = nullptr;
        a.rope_has_inv_freq = 0u;
        a.rope_theta = 10000000.0f;
        a.rope_attention_factor = 1.0f;
        a.eps = 1e-6f;
        a.w_embed = 0u;
        a.w_fc_embed = 1u;
        a.w_fc_hidden = 2u;
        a.w_q = 3u;
        a.w_k = 4u;
        a.w_v = 5u;
        a.w_o = 6u;
        a.w_router = 7u;
        a.w_shared_gate = 8u;
        a.w_shared_gate_proj = 9u;
        a.w_shared_up_proj = 10u;
        a.w_shared_down_proj = 11u;
        a.w_gate_experts = 12u;
        a.w_up_experts = 13u;
        a.w_down_experts = 14u;
        a.w_attn_hc_down = 15u;
        a.w_attn_hc_up = 16u;
        a.w_attn_hc_inject = 17u;
        a.w_mlp_hc_down = 18u;
        a.w_mlp_hc_up = 19u;
        a.w_mlp_hc_inject = 20u;
        a.w_mixer_down = 21u;
        a.w_mixer_up = 22u;
        a.p_enorm = 0u;
        a.p_hnorm = 1u;
        a.p_attn_hc_norm = 2u;
        a.p_q_norm = 3u;
        a.p_k_norm = 4u;
        a.p_mlp_hc_norm = 5u;
        a.p_mixer_norm = 6u;
        return a;
    };

    auto reset_kv = [&]() {
        check(hipMemset(d_k_pool, 0, kv_elems) == hipSuccess &&
              hipMemset(d_v_pool, 0, kv_elems) == hipSuccess &&
              hipMemset(d_ks_pool, 0, kv_scales * sizeof(float)) == hipSuccess &&
              hipMemset(d_vs_pool, 0, kv_scales * sizeof(float)) == hipSuccess,
              "reset kv pool");
    };

    std::vector<uint8_t> h_guard(kGuardBytes);

    struct LaunchOutcome {
        uint32_t unique_count = 0u;
        std::size_t corrupted_guard_bytes = 0u;
        std::size_t first_corrupted_off = 0u;
    };

    auto launch_draft = [&](const krn::Qwen4_35bMtpDraftArgs& h_a) -> LaunchOutcome {
        LaunchOutcome out{};
        check(hipMemset(d_ctrl, 0, sizeof(krn::Qwen4_35bCtrl)) == hipSuccess &&
              hipMemset(d_vctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl)) == hipSuccess &&
              hipMemset(d_scratch, 0, krn::kQwen4_35bMtpScratchBytes) == hipSuccess &&
              hipMemset(d_scratch + krn::kQwen4_35bMtpScratchBytes, kCanaryByte, kGuardBytes) == hipSuccess &&
              hipMemcpy(d_args, &h_a, sizeof(h_a), hipMemcpyHostToDevice) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
              "prepare draft launch");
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
              "submit_host_checked mtp draft");
        check(queue.drain_after_producer_stop(10000u).ok(), "drain mtp draft");
        check(hipMemcpy(&out.unique_count, &d_vctrl->unique_count, sizeof(uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(h_guard.data(), d_scratch + krn::kQwen4_35bMtpScratchBytes,
                        kGuardBytes, hipMemcpyDeviceToHost) == hipSuccess,
              "readback unique_count and guard");
        for (std::size_t i = 0u; i < kGuardBytes; ++i) {
            if (h_guard[i] != kCanaryByte) {
                if (out.corrupted_guard_bytes == 0u) out.first_corrupted_off = i;
                ++out.corrupted_guard_bytes;
            }
        }
        return out;
    };

    reset_kv();
    std::vector<::shelf::bf16_t> ref_wide(kMaxM * kW);
    std::vector<std::vector<::shelf::bf16_t>> ref_final(kMaxM, std::vector<::shelf::bf16_t>(kH));
    for (uint32_t m = 0u; m < kMaxM; ++m) {
        check(hipMemcpy(d_toks, &h_toks[m], sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_pos, &h_pos[m], sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload m=1 token/pos");
        krn::Qwen4_35bMtpDraftArgs a = make_base_args();
        a.hidden_in = d_hidden_in + static_cast<std::size_t>(m) * kW;
        a.rows = 1u;
        const LaunchOutcome lo = launch_draft(a);
        check(lo.corrupted_guard_bytes == 0u, "m=1 scratch guard intact");
        check(hipMemcpy(ref_wide.data() + static_cast<std::size_t>(m) * kW, d_wide_out,
                        kW * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(ref_final[m].data(), d_final_out,
                        kH * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "readback m=1 reference outputs");
    }

    for (uint32_t m_count : {4u, 8u, 12u, 16u}) {
        reset_kv();
        check(hipMemcpy(d_toks, h_toks.data(), m_count * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_pos, h_pos.data(), m_count * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload batch tokens/positions");
        krn::Qwen4_35bMtpDraftArgs a = make_base_args();
        a.rows = m_count;
        const LaunchOutcome lo = launch_draft(a);

        std::vector<::shelf::bf16_t> got_wide(static_cast<std::size_t>(m_count) * kW);
        std::vector<::shelf::bf16_t> got_final(kH);
        check(hipMemcpy(got_wide.data(), d_wide_out,
                        got_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_final.data(), d_final_out,
                        got_final.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "readback batch outputs");

        double max_wide_abs = 0.0;
        std::size_t wide_non_finite = 0u;
        for (std::size_t i = 0u; i < got_wide.size(); ++i) {
            const float g = bf2f(got_wide[i]);
            const float r = bf2f(ref_wide[i]);
            if (!std::isfinite(g) || !std::isfinite(r)) {
                ++wide_non_finite;
                continue;
            }
            max_wide_abs = std::max(max_wide_abs, static_cast<double>(std::fabs(g - r)));
        }
        double max_final_abs = 0.0;
        std::size_t final_non_finite = 0u;
        for (std::size_t i = 0u; i < kH; ++i) {
            const float g = bf2f(got_final[i]);
            const float r = bf2f(ref_final[m_count - 1u][i]);
            if (!std::isfinite(g) || !std::isfinite(r)) {
                ++final_non_finite;
                continue;
            }
            max_final_abs = std::max(max_final_abs, static_cast<double>(std::fabs(g - r)));
        }

        std::printf(
            "mtp_draft m=%u ucnt=%u guard_corrupt=%zu (first_off=%zu) wide_max_abs=%.6f (nan=%zu) final_max_abs=%.6f (nan=%zu)\n",
            m_count, lo.unique_count, lo.corrupted_guard_bytes, lo.first_corrupted_off,
            max_wide_abs, wide_non_finite, max_final_abs, final_non_finite);

        if (m_count == kMaxM) {
            const std::size_t scale_bytes = kv_scales * sizeof(float);
            auto read_kv = [&]() {
                std::vector<uint8_t> bytes(2u * (kv_elems + scale_bytes));
                auto* scales = bytes.data() + 2u * kv_elems;
                check(hipMemcpy(bytes.data(), d_k_pool, kv_elems, hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(bytes.data() + kv_elems, d_v_pool, kv_elems, hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(scales, d_ks_pool, scale_bytes, hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(scales + scale_bytes, d_vs_pool, scale_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                      "read back FP8 KV and scales");
                return bytes;
            };
            const auto reference = read_kv();
            for (uint32_t rep = 0u; rep < 16u; ++rep) {
                reset_kv();
                check(launch_draft(a).corrupted_guard_bytes == 0u, "repeated draft scratch guard intact");
                check(read_kv() == reference, "repeated draft FP8 KV and scales are bitwise identical");
            }
            check(lo.unique_count >= 92u, "m=16 routes >= 92 unique experts to exercise full scratch bounds");
        }
        check(lo.corrupted_guard_bytes == 0u, "batch scratch guard intact (no OOB past kQwen4_35bMtpScratchBytes)");
        check(wide_non_finite == 0u && final_non_finite == 0u, "batch outputs are finite");
        check(max_wide_abs <= 0.15, "batch wide_hidden_out matches sequential m=1 reference");
        check(max_final_abs <= 0.15, "batch final_hidden_out matches sequential m=1 reference");
    }

    {
        struct RingCase {
            const char* name;
            uint32_t m;
            uint32_t pos_base;
            uint32_t sink_tokens;
            uint32_t window_tokens;
            uint32_t kv_valid_from;
            uint32_t sink_valid;
        };
        constexpr uint32_t kRingLogicalBlocks = 24u;
        constexpr std::array<RingCase, 4> kRingCases{{
            {"disjoint_signed", 3u, 320u, 16u, 16u, 320u, 1u},
            {"unaligned_m4", 4u, 321u, 13u, 15u, 321u, 1u},
            {"overlap_sink", 3u, 20u, 16u, 16u, 8u, 1u},
            {"empty_sink_s1", 3u, 17u, 16u, 12u, 17u, 0u},
        }};
        auto* d_bt_ring = static_cast<uint32_t*>(dev_alloc(kRingLogicalBlocks * sizeof(uint32_t)));
        check(d_bt_ring != nullptr, "allocate ring block table");
        if (d_bt_ring != nullptr) {
            std::array<uint32_t, kRingLogicalBlocks> h_bt_ring{};
            h_bt_ring[0] = 0u;
            for (uint32_t lb = 1u; lb < kRingLogicalBlocks; ++lb) {
                h_bt_ring[lb] = 1u;
            }
            check(hipMemcpy(d_bt_ring, h_bt_ring.data(), sizeof(h_bt_ring), hipMemcpyHostToDevice) == hipSuccess,
                  "upload ring block table");

            std::vector<uint8_t> init_k(kv_elems);
            std::vector<uint8_t> init_v(kv_elems);
            std::vector<float> init_ks(kv_scales, 0.05f);
            std::vector<float> init_vs(kv_scales, 0.05f);
            auto make_signed_e4m3 = [](std::size_t i, uint32_t mul, uint32_t add) -> uint8_t {
                const uint8_t v = static_cast<uint8_t>((i * mul + add) & 0xFFu);
                return static_cast<uint8_t>((v & 0x80u) | (v & 0x3Fu));
            };
            for (std::size_t i = 0u; i < kv_elems; ++i) {
                init_k[i] = make_signed_e4m3(i, 37u, 11u);
                init_v[i] = make_signed_e4m3(i, 53u, 7u);
            }
            auto upload_ring_kv = [&]() {
                check(hipMemcpy(d_k_pool, init_k.data(), kv_elems, hipMemcpyHostToDevice) == hipSuccess &&
                      hipMemcpy(d_v_pool, init_v.data(), kv_elems, hipMemcpyHostToDevice) == hipSuccess &&
                      hipMemcpy(d_ks_pool, init_ks.data(), kv_scales * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                      hipMemcpy(d_vs_pool, init_vs.data(), kv_scales * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                      "upload ring initial FP8 KV");
            };

            for (const RingCase& rc : kRingCases) {
                auto make_ring_args = [&]() -> krn::Qwen4_35bMtpDraftArgs {
                    krn::Qwen4_35bMtpDraftArgs a = make_base_args();
                    a.block_table = d_bt_ring;
                    a.block_table_stride = kRingLogicalBlocks;
                    a.num_pages = kNumPages;
                    a.sink_tokens = rc.sink_tokens;
                    a.window_tokens = rc.window_tokens;
                    a.kv_valid_from = rc.kv_valid_from;
                    a.sink_valid = rc.sink_valid;
                    return a;
                };

                upload_ring_kv();
                std::vector<::shelf::bf16_t> ring_ref_wide(static_cast<std::size_t>(rc.m) * kW);
                std::vector<::shelf::bf16_t> ring_ref_final(kH);
                for (uint32_t m = 0u; m < rc.m; ++m) {
                    int32_t tok = h_toks[m];
                    uint32_t pos = rc.pos_base + m;
                    check(hipMemcpy(d_toks, &tok, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                          hipMemcpy(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
                          "upload ring seq m=1");
                    krn::Qwen4_35bMtpDraftArgs a = make_ring_args();
                    a.rows = 1u;
                    a.hidden_in = d_hidden_in + static_cast<std::size_t>(m) * kW;
                    const LaunchOutcome lo = launch_draft(a);
                    check(lo.corrupted_guard_bytes == 0u, "ring m=1 guard intact");
                    check(hipMemcpy(ring_ref_wide.data() + static_cast<std::size_t>(m) * kW, d_wide_out,
                                    kW * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
                          "readback ring m=1 wide");
                    if (m + 1u == rc.m) {
                        check(hipMemcpy(ring_ref_final.data(), d_final_out,
                                        kH * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
                              "readback ring m=1 final");
                    }
                }

                upload_ring_kv();
                std::array<uint32_t, 4> rpos{};
                for (uint32_t m = 0u; m < rc.m; ++m) rpos[m] = rc.pos_base + m;
                check(hipMemcpy(d_toks, h_toks.data(), rc.m * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                      hipMemcpy(d_pos, rpos.data(), rc.m * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
                      "upload ring batch tokens/positions");
                krn::Qwen4_35bMtpDraftArgs a = make_ring_args();
                a.rows = rc.m;
                const LaunchOutcome lo = launch_draft(a);
                std::vector<::shelf::bf16_t> ring_got_wide(static_cast<std::size_t>(rc.m) * kW);
                std::vector<::shelf::bf16_t> ring_got_final(kH);
                check(hipMemcpy(ring_got_wide.data(), d_wide_out,
                                ring_got_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(ring_got_final.data(), d_final_out,
                                kH * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
                      "readback ring batch outputs");
                double r_wide_abs = 0.0;
                double r_final_abs = 0.0;
                std::size_t r_non_finite = 0u;
                for (std::size_t i = 0u; i < ring_got_wide.size(); ++i) {
                    const float g = bf2f(ring_got_wide[i]);
                    const float r = bf2f(ring_ref_wide[i]);
                    if (!std::isfinite(g) || !std::isfinite(r)) {
                        ++r_non_finite;
                        continue;
                    }
                    r_wide_abs = std::max(r_wide_abs, static_cast<double>(std::fabs(g - r)));
                }
                for (std::size_t i = 0u; i < kH; ++i) {
                    const float g = bf2f(ring_got_final[i]);
                    const float r = bf2f(ring_ref_final[i]);
                    if (!std::isfinite(g) || !std::isfinite(r)) {
                        ++r_non_finite;
                        continue;
                    }
                    r_final_abs = std::max(r_final_abs, static_cast<double>(std::fabs(g - r)));
                }
                std::printf("mtp_draft ring_wrap[%s] m=%u wide_max_abs=%.6f final_max_abs=%.6f nan=%zu\n",
                            rc.name, rc.m, r_wide_abs, r_final_abs, r_non_finite);
                check(lo.corrupted_guard_bytes == 0u, "ring batch guard intact");
                check(r_non_finite == 0u, "ring batch outputs are finite");
                check(r_wide_abs <= 0.15, "ring batch wide_hidden_out matches sequential m=1 reference");
                check(r_final_abs <= 0.15, "ring batch final_hidden_out matches sequential m=1 reference");
            }
        }
    }

    cleanup();
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "No HIP device available\n");
        return 77;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    test_mtp_draft_m16_scratch_bounds_and_parity(dev);
    if (g_failed != 0) {
        std::fprintf(stderr, "test_qwen4_35b_mtp_draft_gpu FAILED (%d)\n", g_failed);
        return 1;
    }
    std::printf("test_qwen4_35b_mtp_draft_gpu PASSED\n");
    return 0;
}
