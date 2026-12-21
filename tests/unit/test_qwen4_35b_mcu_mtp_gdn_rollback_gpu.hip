#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.h>
#include <shelf/models/common/emitter.h>
#include <shelf/models/common/qwen_backbone/head_lowering.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/models/qwen4/model/mcu_batch_mtp.h>
#include <shelf/models/qwen4/model/mcu_worker_images.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include <shelf/runtime/graph/lowered_primitives.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/graph/primitive_node.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/program/program.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

namespace gpu = ::shelf::gpu;
namespace krn = ::shelf::kernel;
namespace mcu = ::shelf::runtime::gpu_mcu;
namespace mtp = ::shelf::runtime::mtp;
namespace q4 = ::shelf::qwen4;
namespace qh = ::shelf::qwen_backbone;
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

void test_m16_verify_gdn_conv_capture_and_rollback(int dev) {
    const mcu::GpuMcuWorkerImage verify_img = q4::gpu_mcu_qwen4_batch_mtp_image();
    const mcu::GpuMcuWorkerImage ops_img = mcu::gpu_mcu_mtp_batch_ops_image();
    check(verify_img.data != nullptr && verify_img.bytes > 0u, "batch_mtp image non-empty");
    check(ops_img.data != nullptr && ops_img.bytes > 0u, "mtp_batch_ops image non-empty");
    if (verify_img.data == nullptr || verify_img.bytes == 0u ||
        ops_img.data == nullptr || ops_img.bytes == 0u) {
        return;
    }

    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, false);
    check(part_r.ok(), "cu partition create");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    const uint32_t grid = part.worker_cu_count() * 2u;
    check(grid >= 96u, "active grid sufficient for verify");

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::Host, mcu::kAqlDefaultQueueSize,
        part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "aql queue create");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    auto co_v_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, verify_img.data, verify_img.bytes, mcu::kGpuMcuBatchMtpVerifyBf16Symbol);
    auto co_rb_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, ops_img.data, ops_img.bytes, mcu::kGpuMcuMtpRollbackFusedSymbol);
    const auto small_img = q4::gpu_mcu_qwen4_verify_image();
    auto co_small_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, small_img.data, small_img.bytes, mcu::kGpuMcuQwen4VerifyBf16Symbol);
    check(co_small_r.ok(), "load small verify bf16");
    check(co_v_r.ok(), "load batch_mtp_verify_bf16");
    check(co_rb_r.ok(), "load mtp_rollback_fused");
    if (!co_v_r.ok() || !co_small_r.ok() || !co_rb_r.ok()) {
        if (co_small_r.ok()) (void)co_small_r.release().shutdown();
        if (co_rb_r.ok()) (void)co_rb_r.release().shutdown();
        if (co_v_r.ok()) (void)co_v_r.release().shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_v = co_v_r.release();
    auto co_small = co_small_r.release();
    auto co_rb = co_rb_r.release();

    const auto& meta_v = co_v.metadata();
    const auto& meta_rb = co_rb.metadata();
    const std::size_t ka_bytes = std::max({
        static_cast<std::size_t>(meta_v.kernarg_segment_size),
        static_cast<std::size_t>(co_small.metadata().kernarg_segment_size),
        static_cast<std::size_t>(meta_rb.kernarg_segment_size),
        static_cast<std::size_t>(mcu::kMcuChainRecOffset) + sizeof(mcu::McuChainRec),
    });
    auto ka_r = queue.allocate_kernarg(ka_bytes, 1u);
    check(ka_r.ok(), "allocate kernarg");
    if (!ka_r.ok()) {
        (void)co_rb.shutdown();
        (void)co_v.shutdown();
        (void)co_small.shutdown();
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
        (void)co_rb.shutdown();
        (void)co_small.shutdown();
        (void)co_v.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
    };

    uint32_t rng = 0x20260401u;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    auto next_f = [&](float scale) -> float {
        const float u = static_cast<float>(static_cast<int32_t>(next_u32() >> 8u) - 8388608) / 8388608.0f;
        return u * scale;
    };

    constexpr uint32_t kRows = 16u;
    constexpr uint32_t kHistRows = 15u;
    constexpr uint32_t kH = krn::kQwen4_35bHidden;
    constexpr uint32_t kW = krn::kQwen4_35bWidth;
    constexpr uint32_t kHc = krn::kQwen4_35bHc;
    constexpr uint32_t kI = krn::kQwen4_35bMoeInter;
    constexpr uint32_t kE = krn::kQwen4_35bExperts;
    constexpr uint32_t kVocab = 32u;
    constexpr uint32_t kConvDim = krn::kQwen4_35bGdnConvDim;
    constexpr uint32_t kConvHist = 3u;
    constexpr uint32_t kValHeads = krn::kQwen4_35bGdnValHeads;
    constexpr uint32_t kValFeat = krn::kQwen4_35bGdnValFeat;
    constexpr uint32_t kHeadDim = krn::kQwen4_35bGdnHeadDim;
    constexpr uint16_t kCanaryBits = 0x4180u;
    constexpr uint32_t kQsaPartialElems = 512u;
    constexpr uint32_t kPleHistElems = 512u;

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
            const float amp = 0.25f + 0.08f * static_cast<float>(t % 8u);
            for (uint32_t c = 0u; c < kH; ++c) {
                const float band = ((c / 128u) == (t % 16u)) ? (sign * amp * 2.0f) : next_f(0.15f);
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

    auto make_param = [&](std::size_t count, float scale, float bias = 0.0f) -> rt::StaticParameterSlot {
        std::vector<::shelf::bf16_t> h(count);
        for (std::size_t i = 0u; i < count; ++i) h[i] = f2bf(bias + next_f(scale));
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

    std::array<rt::WeightSlot, 18> h_weights{};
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

    std::array<rt::StaticParameterSlot, 7> h_params{
        make_param(kW, 0.05f),
        make_param(kW, 0.05f),
        make_param(kW, 0.05f),
        make_param(static_cast<std::size_t>(kConvDim) * 4u, 0.1f, 0.2f),
        make_param(kValHeads, 0.05f, 0.0f),
        make_param(kValHeads, 0.05f, -1.0f),
        make_param(kHeadDim, 0.05f, 1.0f),
    };

    krn::Qwen4_35bLayerDesc h_layer{};
    h_layer.is_gdn = 1u;
    h_layer.has_ple = 0u;
    h_layer.state_index = 0u;
    h_layer.w_attn_hc_down = 1u;
    h_layer.w_attn_hc_up = 2u;
    h_layer.w_attn_hc_inject = 3u;
    h_layer.p_attn_hc_norm = 0u;
    h_layer.w_mlp_hc_down = 4u;
    h_layer.w_mlp_hc_up = 5u;
    h_layer.w_mlp_hc_inject = 6u;
    h_layer.p_mlp_hc_norm = 1u;
    h_layer.w_attn0 = 9u;
    h_layer.w_attn1 = 10u;
    h_layer.w_attn2 = 11u;
    h_layer.w_attn3 = 12u;
    h_layer.w_attn4 = 13u;
    h_layer.p_attn0 = 3u;
    h_layer.p_attn1 = 4u;
    h_layer.p_attn2 = 5u;
    h_layer.p_attn3 = 6u;
    h_layer.w_router = 14u;
    h_layer.w_gate_experts = 15u;
    h_layer.w_up_experts = 16u;
    h_layer.w_down_experts = 17u;

    const std::size_t conv_slot_elems = static_cast<std::size_t>(kConvHist) * kConvDim;
    const std::size_t rec_slot_elems = static_cast<std::size_t>(kValHeads) * kHeadDim * kHeadDim;
    const std::size_t hist_total_elems = static_cast<std::size_t>(kHistRows) * conv_slot_elems;

    auto* d_weights = static_cast<rt::WeightSlot*>(dev_alloc(sizeof(h_weights)));
    auto* d_params = static_cast<rt::StaticParameterSlot*>(dev_alloc(sizeof(h_params)));
    auto* d_layers = static_cast<krn::Qwen4_35bLayerDesc*>(dev_alloc(sizeof(h_layer)));
    auto* d_scratch = static_cast<uint8_t*>(dev_alloc(krn::kQwen4_35bVerifyTotalFixedScratchBytes));
    auto* d_ctrl = static_cast<krn::Qwen4_35bCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bCtrl)));
    auto* d_vctrl = static_cast<krn::Qwen4_35bVerifyCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bVerifyCtrl)));
    auto* d_err = static_cast<uint32_t*>(dev_alloc(sizeof(uint32_t)));
    auto* d_vargs = static_cast<mcu::McuBatchMtpVerifyArgs*>(dev_alloc(sizeof(mcu::McuBatchMtpVerifyArgs)));
    auto* d_rbargs = static_cast<mcu::McuMtpRollbackArgs*>(dev_alloc(sizeof(mcu::McuMtpRollbackArgs)));
    auto* d_toks = static_cast<int32_t*>(dev_alloc(kRows * sizeof(int32_t)));
    auto* d_pos = static_cast<uint32_t*>(dev_alloc(kRows * sizeof(uint32_t)));
    auto* d_slots = static_cast<uint32_t*>(dev_alloc(kRows * sizeof(uint32_t)));
    auto* d_final_out = static_cast<::shelf::bf16_t*>(dev_alloc(kRows * kH * sizeof(::shelf::bf16_t)));
    auto* d_wide_out = static_cast<::shelf::bf16_t*>(dev_alloc(kRows * kW * sizeof(::shelf::bf16_t)));
    auto* d_conv = static_cast<::shelf::bf16_t*>(dev_alloc(conv_slot_elems * sizeof(::shelf::bf16_t)));
    auto* d_rec = static_cast<float*>(dev_alloc(rec_slot_elems * sizeof(float)));
    auto* d_conv_hist = static_cast<::shelf::bf16_t*>(dev_alloc(hist_total_elems * sizeof(::shelf::bf16_t)));
    auto* d_qsa_partial = static_cast<uint16_t*>(dev_alloc(kQsaPartialElems * sizeof(uint16_t)));
    auto* d_qsa_hist_partial = static_cast<uint16_t*>(dev_alloc(kRows * kQsaPartialElems * sizeof(uint16_t)));
    auto* d_qsa_pool_cnt = static_cast<uint32_t*>(dev_alloc(sizeof(uint32_t)));
    auto* d_qsa_part_cnt = static_cast<uint32_t*>(dev_alloc(sizeof(uint32_t)));
    auto* d_qsa_hist_cnts = static_cast<uint32_t*>(dev_alloc(kRows * 2u * sizeof(uint32_t)));
    auto* d_ple_base = static_cast<uint16_t*>(dev_alloc(kPleHistElems * sizeof(uint16_t)));
    auto* d_ple_hist = static_cast<uint16_t*>(dev_alloc(kRows * kPleHistElems * sizeof(uint16_t)));

    if (!d_weights || !d_params || !d_layers || !d_scratch || !d_ctrl || !d_vctrl || !d_err ||
        !d_vargs || !d_rbargs || !d_toks || !d_pos || !d_slots || !d_final_out || !d_wide_out ||
        !d_conv || !d_rec || !d_conv_hist || !d_qsa_partial || !d_qsa_hist_partial ||
        !d_qsa_pool_cnt || !d_qsa_part_cnt || !d_qsa_hist_cnts || !d_ple_base || !d_ple_hist) {
        check(false, "verify gdn test allocations");
        cleanup();
        return;
    }

    check(hipMemcpy(d_weights, h_weights.data(), sizeof(h_weights), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_params, h_params.data(), sizeof(h_params), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_layers, &h_layer, sizeof(h_layer), hipMemcpyHostToDevice) == hipSuccess,
          "upload tables and layer desc");

    std::vector<uint16_t> h_qsa_hist(kRows * kQsaPartialElems);
    std::vector<uint32_t> h_qsa_cnts(kRows * 2u);
    std::vector<uint16_t> h_ple_hist(kRows * kPleHistElems);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t i = 0u; i < kQsaPartialElems; ++i) {
            h_qsa_hist[r * kQsaPartialElems + i] = static_cast<uint16_t>(0x1000u + r * 64u + (i & 31u));
        }
        h_qsa_cnts[r * 2u + 0u] = 100u + r;
        h_qsa_cnts[r * 2u + 1u] = 200u + r;
        for (uint32_t i = 0u; i < kPleHistElems; ++i) {
            h_ple_hist[r * kPleHistElems + i] = static_cast<uint16_t>(0x2000u + r * 64u + (i & 31u));
        }
    }
    check(hipMemcpy(d_qsa_hist_partial, h_qsa_hist.data(), h_qsa_hist.size() * sizeof(uint16_t),
                    hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_qsa_hist_cnts, h_qsa_cnts.data(), h_qsa_cnts.size() * sizeof(uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_ple_hist, h_ple_hist.data(), h_ple_hist.size() * sizeof(uint16_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload qsa/ple history");

    std::vector<::shelf::bf16_t> h_init_conv(conv_slot_elems);
    for (std::size_t i = 0u; i < conv_slot_elems; ++i) h_init_conv[i] = f2bf(next_f(0.3f));
    std::vector<::shelf::bf16_t> h_canary_hist(hist_total_elems, ::shelf::bf16_t{kCanaryBits});

    std::array<int32_t, kRows> h_toks{};
    std::array<uint32_t, kRows> h_pos{};
    std::array<uint32_t, kRows> h_slots{};
    for (uint32_t m = 0u; m < kRows; ++m) {
        h_toks[m] = static_cast<int32_t>(m);
        h_pos[m] = m;
        h_slots[m] = 0u;
    }

    auto reset_gdn_and_hist = [&]() {
        check(hipMemcpy(d_conv, h_init_conv.data(), conv_slot_elems * sizeof(::shelf::bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(d_rec, 0, rec_slot_elems * sizeof(float)) == hipSuccess &&
              hipMemcpy(d_conv_hist, h_canary_hist.data(), hist_total_elems * sizeof(::shelf::bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(d_qsa_partial, 0, kQsaPartialElems * sizeof(uint16_t)) == hipSuccess &&
              hipMemset(d_qsa_pool_cnt, 0, sizeof(uint32_t)) == hipSuccess &&
              hipMemset(d_qsa_part_cnt, 0, sizeof(uint32_t)) == hipSuccess &&
              hipMemset(d_ple_base, 0, kPleHistElems * sizeof(uint16_t)) == hipSuccess,
              "reset gdn/qsa/ple state and canary history");
    };

    auto dispatch = [&](const mcu::GpuAqlKernelMetadata& meta, void* arg_ptr, uint32_t num_blocks) {
        std::memset(ka.base, 0, ka.actual_size);
        std::memcpy(ka.base, &arg_ptr, sizeof(arg_ptr));
        mcu::GpuAqlDispatchDesc desc{};
        desc.kernel_object = meta.kernel_object;
        desc.global_work_items_x = num_blocks * 256u;
        desc.workgroup_size_x = 256u;
        desc.private_segment_size = meta.private_segment_size;
        desc.group_segment_size = meta.static_group_segment_size;
        desc.kernarg_address = ka.base;
        check(queue.submit_host_checked(
                  meta, desc, mcu::kDefaultAqlPolicy, ka.slot_stride, sizeof(arg_ptr),
                  mcu::AqlHiddenArgsPolicy::Required, true).ok(),
              "submit aql kernel");
        check(queue.drain_after_producer_stop(10000u).ok(), "drain aql queue");
    };

    auto run_verify_tokens = [&](const int32_t* toks, const uint32_t* poss, uint32_t rows, uint32_t capture_rows) {
        const uint32_t zero = 0u;
        check(hipMemcpy(d_toks, toks, rows * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_pos, poss, rows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_slots, h_slots.data(), rows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(d_ctrl, 0, sizeof(krn::Qwen4_35bCtrl)) == hipSuccess &&
              hipMemset(d_vctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl)) == hipSuccess &&
              hipMemcpy(d_err, &zero, sizeof(zero), hipMemcpyHostToDevice) == hipSuccess,
              "prepare verify inputs");

        mcu::McuBatchMtpVerifyArgs h_va{};
        h_va.anchor = nullptr;
        auto& b = h_va.base;
        b.layers = d_layers;
        b.layer_count = 1u;
        b.eps = 1e-6f;
        b.w_embed = 0u;
        b.w_mixer_down = 7u;
        b.w_mixer_up = 8u;
        b.p_mixer_norm = 2u;
        b.weights = d_weights;
        b.params = d_params;
        b.token_ids = d_toks;
        b.positions = d_pos;
        b.rope_positions = d_pos;
        b.slots = d_slots;
        b.final_hidden_out = d_final_out;
        b.wide_hidden_out = d_wide_out;
        b.gdn_state.conv_base = d_conv;
        b.gdn_state.recurrent_base = d_rec;
        b.gdn_state.num_gdn_states = 1u;
        b.gdn_state.max_sequences = 1u;
        b.gdn_state.conv_history_stride = kConvDim;
        b.gdn_state.conv_layer_stride = conv_slot_elems;
        b.gdn_state.conv_slot_stride = conv_slot_elems;
        b.gdn_state.recurrent_layer_stride = rec_slot_elems;
        b.gdn_state.recurrent_slot_stride = rec_slot_elems;
        b.gdn_state.conv_dim = kConvDim;
        b.gdn_state.conv_dim_padded = kConvDim;
        b.gdn_state.conv_history = kConvHist;
        b.gdn_state.num_v_heads = kValHeads;
        b.gdn_state.head_k = kHeadDim;
        b.gdn_state.head_v = kHeadDim;
        b.ctrl = d_ctrl;
        b.scratch = d_scratch;
        b.error_word = d_err;
        b.rows = rows;
        b.verify_ctrl = d_vctrl;
        b.gdn_conv_history_store = capture_rows != 0u ? d_conv_hist : nullptr;
        b.gdn_conv_history_row_stride = conv_slot_elems;
        b.gdn_conv_history_capture_rows = capture_rows;
        b.gdn_defer_state_store = 0u;

        check(hipMemcpy(d_vargs, &h_va, sizeof(h_va), hipMemcpyHostToDevice) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
              "upload verify args");
        dispatch(rows == 4u ? co_small.metadata() : meta_v, d_vargs, grid);

        uint32_t err = 99u;
        check(hipMemcpy(&err, d_err, sizeof(err), hipMemcpyDeviceToHost) == hipSuccess, "read err");
        check(err == 0u, "verify kernel completed with error_word == 0");
    };

    auto run_rollback = [&](uint32_t gdn_conv_row, uint32_t qsa_row) {
        mcu::McuMtpRollbackArgs h_rb{};
        h_rb.gdn_conv_base = d_conv;
        h_rb.gdn_hist_conv_base = d_conv_hist;
        h_rb.gdn_conv_slot_stride = conv_slot_elems;
        h_rb.gdn_hist_row_stride = conv_slot_elems;
        h_rb.qsa_partial_base = d_qsa_partial;
        h_rb.qsa_hist_partial = d_qsa_hist_partial;
        h_rb.qsa_pool_count_base = d_qsa_pool_cnt;
        h_rb.qsa_partial_count_base = d_qsa_part_cnt;
        h_rb.qsa_hist_counts = d_qsa_hist_cnts;
        h_rb.qsa_partial_slot_stride = kQsaPartialElems;
        h_rb.qsa_partial_layer_stride = kQsaPartialElems;
        h_rb.qsa_hist_partial_state_stride = static_cast<uint64_t>(kRows) * kQsaPartialElems;
        h_rb.qsa_count_slot_stride = 1u;
        h_rb.qsa_count_layer_stride = 1u;
        h_rb.qsa_hist_count_state_stride = static_cast<uint64_t>(kRows) * 2u;
        h_rb.qsa_num_states = 1u;
        h_rb.qsa_partial_elems = kQsaPartialElems;
        h_rb.ple_base = d_ple_base;
        h_rb.ple_hist_store = d_ple_hist;
        h_rb.ple_slot_stride = kPleHistElems;
        h_rb.ple_layer_stride = kPleHistElems;
        h_rb.ple_hist_state_stride = static_cast<uint64_t>(kRows) * kPleHistElems;
        h_rb.ple_num_states = 1u;
        h_rb.ple_history_elems = kPleHistElems;
        h_rb.slot = 0u;
        h_rb.gdn_conv_row = gdn_conv_row;
        h_rb.qsa_row = qsa_row;
        check(hipMemcpy(d_rbargs, &h_rb, sizeof(h_rb), hipMemcpyHostToDevice) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
              "upload rollback args");
        dispatch(meta_rb, d_rbargs, 50u);
    };

    reset_gdn_and_hist();
    std::vector<std::vector<::shelf::bf16_t>> ref_conv(kRows, std::vector<::shelf::bf16_t>(conv_slot_elems));
    for (uint32_t k = 0u; k < kRows; ++k) {
        run_verify_tokens(&h_toks[k], &h_pos[k], 1u, 0u);
        check(hipMemcpy(ref_conv[k].data(), d_conv, conv_slot_elems * sizeof(::shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "read ref conv");
    }

    float min_step_diff = 1e9f;
    for (uint32_t k = 1u; k < kRows; ++k) {
        float step_max = 0.0f;
        for (std::size_t i = 0u; i < conv_slot_elems; ++i) {
            step_max = std::max(step_max, std::fabs(bf2f(ref_conv[k][i]) - bf2f(ref_conv[k - 1u][i])));
        }
        min_step_diff = std::min(min_step_diff, step_max);
    }
    check(min_step_diff > 0.05f, "sequential ground-truth conv states are distinct per step");

    reset_gdn_and_hist();
    const int32_t cont_tok = 20;
    const uint32_t cont_pos = 11u;
    for (uint32_t k = 0u; k <= 10u; ++k) {
        run_verify_tokens(&h_toks[k], &h_pos[k], 1u, 0u);
    }
    run_verify_tokens(&cont_tok, &cont_pos, 1u, 0u);
    std::vector<::shelf::bf16_t> ref_conv_after_cont(conv_slot_elems);
    check(hipMemcpy(ref_conv_after_cont.data(), d_conv, conv_slot_elems * sizeof(::shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read ref conv after continuation");

    reset_gdn_and_hist();
    run_verify_tokens(h_toks.data(), h_pos.data(), kRows, 3u);
    run_rollback(8u, 9u);
    std::vector<::shelf::bf16_t> got_bug(conv_slot_elems);
    check(hipMemcpy(got_bug.data(), d_conv, conv_slot_elems * sizeof(::shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read bug-repro conv after rollback");
    std::size_t bug_canary_count = 0u;
    float bug_max_diff = 0.0f;
    for (std::size_t i = 0u; i < conv_slot_elems; ++i) {
        if (got_bug[i].data == kCanaryBits) ++bug_canary_count;
        bug_max_diff = std::max(bug_max_diff, std::fabs(bf2f(got_bug[i]) - bf2f(ref_conv[8u][i])));
    }
    std::printf("m16_gdn_repro (capture_rows=3, accepted=8): canary_elems=%zu/%zu max_diff=%.4f\n",
                bug_canary_count, conv_slot_elems, bug_max_diff);
    check(bug_canary_count == conv_slot_elems && bug_max_diff > 5.0f,
          "capture_rows=3 leaves row 8 unsaved and corrupts gdn conv state on rollback");

    reset_gdn_and_hist();
    run_verify_tokens(h_toks.data(), h_pos.data(), kRows, kHistRows);
    std::vector<::shelf::bf16_t> full_hist(hist_total_elems);
    check(hipMemcpy(full_hist.data(), d_conv_hist, hist_total_elems * sizeof(::shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read full captured history");

    const std::array<uint32_t, 6> check_rows{0u, 2u, 3u, 7u, 8u, 14u};
    std::vector<::shelf::bf16_t> got_ok(conv_slot_elems);
    std::vector<uint16_t> got_qsa(kQsaPartialElems);
    std::vector<uint16_t> got_ple(kPleHistElems);
    for (uint32_t accepted : check_rows) {
        const uint32_t qsa_row = accepted + 1u;
        run_rollback(accepted, qsa_row);
        uint32_t got_pool_cnt = 0u;
        uint32_t got_part_cnt = 0u;
        check(hipMemcpy(got_ok.data(), d_conv, conv_slot_elems * sizeof(::shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_qsa.data(), d_qsa_partial, kQsaPartialElems * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&got_pool_cnt, d_qsa_pool_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&got_part_cnt, d_qsa_part_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_ple.data(), d_ple_base, kPleHistElems * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "read rolled-back gdn/qsa/ple");
        std::size_t exact_mismatches = 0u;
        std::size_t canary_left = 0u;
        float ref_max_diff = 0.0f;
        const std::size_t hist_off = static_cast<std::size_t>(accepted) * conv_slot_elems;
        for (std::size_t i = 0u; i < conv_slot_elems; ++i) {
            if (got_ok[i].data != full_hist[hist_off + i].data) ++exact_mismatches;
            if (got_ok[i].data == kCanaryBits) ++canary_left;
            ref_max_diff = std::max(ref_max_diff, std::fabs(bf2f(got_ok[i]) - bf2f(ref_conv[accepted][i])));
        }
        bool qsa_ok = (got_pool_cnt == h_qsa_cnts[qsa_row * 2u + 0u] &&
                       got_part_cnt == h_qsa_cnts[qsa_row * 2u + 1u]);
        for (uint32_t i = 0u; i < kQsaPartialElems && qsa_ok; ++i) {
            if (got_qsa[i] != h_qsa_hist[qsa_row * kQsaPartialElems + i]) qsa_ok = false;
        }
        bool ple_ok = true;
        for (uint32_t i = 0u; i < kPleHistElems && ple_ok; ++i) {
            if (got_ple[i] != h_ple_hist[qsa_row * kPleHistElems + i]) ple_ok = false;
        }
        std::printf("m16_gdn_ok (capture_rows=15, accepted=%u, qsa_row=%u): hist_mismatch=%zu canary=%zu ref_max_diff=%.5f qsa_ok=%d ple_ok=%d\n",
                    accepted, qsa_row, exact_mismatches, canary_left, ref_max_diff,
                    qsa_ok ? 1 : 0, ple_ok ? 1 : 0);
        check(exact_mismatches == 0u, "rollback restores gdn history row bit-exact");
        check(canary_left == 0u, "rollback has zero canary values");
        check(ref_max_diff < 0.05f, "rollback matches sequential ground-truth conv state");
        check(qsa_ok, "rollback restores qsa row = accepted + 1 (including row 15)");
        check(ple_ok, "rollback restores ple row = accepted + 1 (including row 15)");
    }

    run_rollback(10u, 11u);
    run_verify_tokens(&cont_tok, &cont_pos, 1u, 0u);
    std::vector<::shelf::bf16_t> got_cont(conv_slot_elems);
    check(hipMemcpy(got_cont.data(), d_conv, conv_slot_elems * sizeof(::shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read conv after rollback + continuation");
    float cont_max_diff = 0.0f;
    for (std::size_t i = 0u; i < conv_slot_elems; ++i) {
        cont_max_diff = std::max(cont_max_diff, std::fabs(bf2f(got_cont[i]) - bf2f(ref_conv_after_cont[i])));
    }
    std::printf("m16_gdn_cont (rollback accepted=10 -> next tok=20): max_diff=%.5f\n", cont_max_diff);
    check(cont_max_diff < 0.05f, "next verify round after rollback matches sequential ground-truth");

    for (const auto widths : {std::array{4u, 5u}, std::array{5u, 4u}, std::array{16u, 4u}}) {
        reset_gdn_and_hist();
        const uint32_t accepted = widths[0] == 16u ? 8u : 1u;
        const uint32_t committed = accepted + 1u;
        run_verify_tokens(h_toks.data(), h_pos.data(), widths[0], widths[0] - 1u);
        run_rollback(accepted, committed);
        run_verify_tokens(h_toks.data() + committed, h_pos.data() + committed, widths[1], widths[1] - 1u);
        run_rollback(1u, 2u);
        check(hipMemcpy(got_ok.data(), d_conv, conv_slot_elems * sizeof(::shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "read state after two partial accepts");
        float diff = 0.0f;
        for (std::size_t i = 0u; i < conv_slot_elems; ++i) {
            diff = std::max(diff, std::fabs(bf2f(got_ok[i]) - bf2f(ref_conv[committed + 1u][i])));
        }
        std::printf("verify transition M=%u -> %u after accepted=%u: conv_diff=%.5f\n",
                    widths[0], widths[1], accepted, diff);
        check(diff < 0.05f, "partial accepts across verify widths match sequential conv state");
    }

    cleanup();
}

void test_fsm_accept_and_inline_rollback_paths(int dev) {
    const mcu::GpuMcuWorkerImage ops_img = mcu::gpu_mcu_mtp_batch_ops_image();
    check(ops_img.data != nullptr && ops_img.bytes > 0u, "fsm rollback: ops image non-empty");
    if (ops_img.data == nullptr || ops_img.bytes == 0u) return;

    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, false);
    check(part_r.ok(), "fsm rollback: cu partition create");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
        part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "fsm rollback: aql queue create");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    auto co_rb_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, ops_img.data, ops_img.bytes, mcu::kGpuMcuMtpRollbackFusedSymbol);
    check(co_rb_r.ok(), "fsm rollback: load rollback kernel");
    if (!co_rb_r.ok()) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_rb = co_rb_r.release();

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
    auto dalloc = [&](std::size_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        dev_allocs.push_back(p);
        return p;
    };
    auto halloc = [&](std::size_t bytes, void** dev_out) -> void* {
        void* h = nullptr;
        if (hipHostMalloc(&h, bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
            return nullptr;
        }
        if (hipHostGetDevicePointer(dev_out, h, 0u) != hipSuccess) {
            (void)hipHostFree(h);
            return nullptr;
        }
        host_allocs.push_back(h);
        return h;
    };

    constexpr uint32_t kRows = 16u;
    constexpr uint32_t kDrafts = 15u;
    constexpr uint32_t kMaxUnique = 4u;
    constexpr uint32_t kGdnElems = 512u;
    constexpr uint32_t kQsaElems = 256u;
    constexpr uint32_t kPleElems = 256u;
    constexpr uint32_t kNodes = 5u;
    constexpr uint32_t kVars = 1u;

    auto* d_vtok = static_cast<int32_t*>(dalloc(kRows * sizeof(int32_t)));
    auto* d_rmv = static_cast<float*>(dalloc(kRows * kMaxUnique * sizeof(float)));
    auto* d_rmi = static_cast<int32_t*>(dalloc(kRows * kMaxUnique * sizeof(int32_t)));
    auto* d_uc = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_accept_args = static_cast<mcu::McuMtpAcceptArgs*>(dalloc(sizeof(mcu::McuMtpAcceptArgs)));
    auto* d_step_args = static_cast<mcu::McuMtpDraftStepArgs*>(dalloc(sizeof(mcu::McuMtpDraftStepArgs)));
    auto* d_rb_args = static_cast<mcu::McuMtpRollbackArgs*>(dalloc(sizeof(mcu::McuMtpRollbackArgs)));
    auto* d_draft0_args = static_cast<krn::Qwen4_35bMtpDraftArgs*>(dalloc(sizeof(krn::Qwen4_35bMtpDraftArgs)));
    auto* d_draft0_args_view = static_cast<mcu::McuMtpDraftArgsView*>(dalloc(sizeof(mcu::McuMtpDraftArgsView)));
    auto* d_d0_toks = static_cast<int32_t*>(dalloc(kRows * sizeof(int32_t)));
    auto* d_d0_pos = static_cast<uint32_t*>(dalloc(kRows * sizeof(uint32_t)));
    auto* d_vpos = static_cast<uint32_t*>(dalloc(kRows * sizeof(uint32_t)));
    auto* d_emit_ring = static_cast<int32_t*>(dalloc(64u * sizeof(int32_t)));
    auto* d_cont_flag = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_rb_pending = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_branch_flag = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));

    auto* d_gdn_conv = static_cast<::shelf::bf16_t*>(dalloc(kGdnElems * sizeof(::shelf::bf16_t)));
    auto* d_gdn_hist = static_cast<::shelf::bf16_t*>(dalloc(kDrafts * kGdnElems * sizeof(::shelf::bf16_t)));
    auto* d_qsa_part = static_cast<uint16_t*>(dalloc(kQsaElems * sizeof(uint16_t)));
    auto* d_qsa_hist = static_cast<uint16_t*>(dalloc(kRows * kQsaElems * sizeof(uint16_t)));
    auto* d_qsa_pool_cnt = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_qsa_part_cnt = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_qsa_hist_cnt = static_cast<uint32_t*>(dalloc(kRows * 2u * sizeof(uint32_t)));
    auto* d_ple_base = static_cast<uint16_t*>(dalloc(kPleElems * sizeof(uint16_t)));
    auto* d_ple_hist = static_cast<uint16_t*>(dalloc(kRows * kPleElems * sizeof(uint16_t)));

    void* vram_ka = dalloc(16u * 512u);
    auto* out_dummy = static_cast<uint32_t*>(dalloc(16u * sizeof(uint32_t)));
    auto* ts_dummy = static_cast<uint64_t*>(dalloc(64u * sizeof(uint64_t)));
    auto* cc = static_cast<uint64_t*>(dalloc(2u * sizeof(uint64_t)));
    auto* comps = static_cast<mcu::GpuMcuDeviceCompletion*>(dalloc(4u * sizeof(mcu::GpuMcuDeviceCompletion)));
    auto* d_plan = static_cast<mcu::McuPlanNode*>(dalloc(kNodes * sizeof(mcu::McuPlanNode)));
    auto* d_vars = static_cast<mcu::McuKernelVariantDesc*>(dalloc(kVars * sizeof(mcu::McuKernelVariantDesc)));
    auto* d_ret = static_cast<mcu::GpuMcuRetainedPacket*>(dalloc(kVars * sizeof(mcu::GpuMcuRetainedPacket)));
    auto* d_srcs = static_cast<mcu::McuKernargSourceDesc*>(dalloc(kNodes * sizeof(mcu::McuKernargSourceDesc)));
    auto* d_bind = static_cast<mcu::McuRuntimeNodeBinding*>(dalloc(kNodes * sizeof(mcu::McuRuntimeNodeBinding)));
    auto* d_ptrs = static_cast<mcu::McuPtrArg*>(dalloc(3u * sizeof(mcu::McuPtrArg)));
    auto* d_ctx = static_cast<mcu::GpuMcuFsmRunContext*>(dalloc(sizeof(mcu::GpuMcuFsmRunContext)));

    void* d_aout_v = nullptr;
    auto* h_aout = static_cast<mcu::McuMtpAcceptOutput*>(halloc(sizeof(mcu::McuMtpAcceptOutput), &d_aout_v));
    auto* d_aout = static_cast<mcu::McuMtpAcceptOutput*>(d_aout_v);
    void* sig_d_v = nullptr;
    auto* sig_h = static_cast<uint32_t*>(halloc(8u * sizeof(uint32_t), &sig_d_v));
    auto* sig_d = static_cast<uint32_t*>(sig_d_v);

    auto cleanup_all = [&](mcu::GpuMcuFsm* fsm_ptr) {
        if (fsm_ptr != nullptr && fsm_ptr->valid()) {
            (void)fsm_ptr->shutdown();
            (void)queue.drain_after_producer_stop(5000u);
        }
        for (void* h : host_allocs) (void)hipHostFree(h);
        for (void* d : dev_allocs) (void)hipFree(d);
        (void)co_rb.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
    };

    if (!d_vtok || !d_rmv || !d_rmi || !d_uc || !d_accept_args || !d_step_args || !d_rb_args ||
        !d_draft0_args || !d_d0_toks || !d_d0_pos || !d_vpos || !d_emit_ring || !d_cont_flag ||
        !d_rb_pending || !d_branch_flag || !d_gdn_conv || !d_gdn_hist || !d_qsa_part ||
        !d_qsa_hist || !d_qsa_pool_cnt || !d_qsa_part_cnt || !d_qsa_hist_cnt || !d_ple_base ||
        !d_ple_hist || !vram_ka || !out_dummy || !ts_dummy || !cc || !comps || !d_plan ||
        !d_vars || !d_ret || !d_srcs || !d_bind || !d_ptrs || !d_ctx || !h_aout || !sig_h) {
        check(false, "fsm rollback: allocations");
        cleanup_all(nullptr);
        return;
    }

    std::vector<uint16_t> h_gdn_hist(kDrafts * kGdnElems);
    for (uint32_t r = 0u; r < kDrafts; ++r) {
        for (uint32_t i = 0u; i < kGdnElems; ++i) {
            h_gdn_hist[r * kGdnElems + i] = static_cast<uint16_t>(0x3000u + r * 32u + (i & 15u));
        }
    }
    std::vector<uint16_t> h_qsa_hist(kRows * kQsaElems);
    std::vector<uint32_t> h_qsa_cnts(kRows * 2u);
    std::vector<uint16_t> h_ple_hist(kRows * kPleElems);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t i = 0u; i < kQsaElems; ++i) {
            h_qsa_hist[r * kQsaElems + i] = static_cast<uint16_t>(0x4000u + r * 32u + (i & 15u));
        }
        h_qsa_cnts[r * 2u + 0u] = 300u + r;
        h_qsa_cnts[r * 2u + 1u] = 400u + r;
        for (uint32_t i = 0u; i < kPleElems; ++i) {
            h_ple_hist[r * kPleElems + i] = static_cast<uint16_t>(0x5000u + r * 32u + (i & 15u));
        }
    }
    check(hipMemcpy(d_gdn_hist, h_gdn_hist.data(), h_gdn_hist.size() * sizeof(uint16_t),
                    hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_qsa_hist, h_qsa_hist.data(), h_qsa_hist.size() * sizeof(uint16_t),
                    hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_qsa_hist_cnt, h_qsa_cnts.data(), h_qsa_cnts.size() * sizeof(uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_ple_hist, h_ple_hist.data(), h_ple_hist.size() * sizeof(uint16_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "fsm rollback: upload histories");

    check(hipMemset(vram_ka, 0, 16u * 512u) == hipSuccess &&
          hipMemset(cc, 0, 2u * sizeof(uint64_t)) == hipSuccess &&
          hipMemset(comps, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion)) == hipSuccess &&
          hipMemset(d_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess,
          "fsm rollback: zero control buffers");
    std::memset(sig_h, 0, 8u * sizeof(uint32_t));

    std::array<mcu::McuPtrArg, 3> h_ptrs{};
    h_ptrs[0].ptr = reinterpret_cast<uint64_t>(d_accept_args);
    h_ptrs[1].ptr = reinterpret_cast<uint64_t>(d_step_args);
    h_ptrs[2].ptr = reinterpret_cast<uint64_t>(d_rb_args);

    std::array<mcu::McuPlanNode, kNodes> h_plan{};
    std::array<mcu::McuKernargSourceDesc, kNodes> h_srcs{};
    h_plan[0].flags = mcu::kMcuNodeInWgpMtpAccept;
    h_plan[0].next = 1u;
    h_srcs[0] = {reinterpret_cast<uint64_t>(d_ptrs + 0), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[1].flags = mcu::kMcuNodeInWgpMtpDraftStep;
    h_plan[1].next = 2u;
    h_srcs[1] = {reinterpret_cast<uint64_t>(d_ptrs + 1), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[2].variant_id = 0u;
    h_plan[2].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                      mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
    h_plan[2].next = 3u;
    h_srcs[2] = {reinterpret_cast<uint64_t>(d_ptrs + 2), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[3].flags = mcu::kMcuNodeWaitChain;
    h_plan[3].next = 4u;

    h_plan[4].flags = mcu::kMcuNodeEnd;

    const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
    std::array<mcu::McuKernelVariantDesc, kVars> h_vars{
        mcu::make_kernel_variant(0u, co_rb.metadata(), 0u, 256u, 50u, wp),
    };
    std::array<mcu::GpuMcuRetainedPacket, kVars> h_ret{h_vars[0].packet};

    check(hipMemcpy(d_ptrs, h_ptrs.data(), sizeof(h_ptrs), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_vars, h_vars.data(), sizeof(h_vars), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_ret, h_ret.data(), sizeof(h_ret), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_srcs, h_srcs.data(), sizeof(h_srcs), hipMemcpyHostToDevice) == hipSuccess,
          "fsm rollback: upload plan");

    auto fsm_r = mcu::GpuMcuFsm::create_aql(dev, part.hsa_control_cu_mask_view());
    check(fsm_r.ok(), "fsm rollback: create fsm");
    if (!fsm_r.ok()) {
        cleanup_all(nullptr);
        return;
    }
    auto fsm = fsm_r.release();
    mcu::GpuMcuFsmConfig cfg{};
    cfg.queue = queue.device_queue_view();
    cfg.plan = d_plan;
    cfg.node_count = kNodes;
    cfg.plan_id = 0x52424B31u;
    cfg.variants = d_vars;
    cfg.variant_count = kVars;
    cfg.runtime_node_bindings = d_bind;
    cfg.runtime_node_binding_count = kNodes;
    cfg.kernarg_sources = d_srcs;
    cfg.kernarg_source_count = kNodes;
    cfg.retained = d_ret;
    cfg.retained_count = kVars;
    cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_ka);
    cfg.kernarg_slot_stride = 512u;
    cfg.kernarg_slot_count = 16u;
    cfg.completions = comps;
    cfg.completion_count = 4u;
    cfg.output_base = reinterpret_cast<uint64_t>(out_dummy);
    cfg.timestamps_base = reinterpret_cast<uint64_t>(ts_dummy);
    cfg.template_source = 1u;
    cfg.lds_budget_bytes = mcu::kGpuMcuDefaultFsmDynamicLdsBytes;
    cfg.barrier = 1u;
    cfg.prepared_enabled = 1u;
    cfg.idle_sleep = 1u;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = cc;
    cfg.chain_max_rows = 16u;
    cfg.active_rows = 1u;
    cfg.queue_ahead_depth = 16u;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = 4u;
    cfg.start_signal = sig_d + 0;
    cfg.done_signal = sig_d + 1;
    cfg.result_code = sig_d + 2;
    cfg.external_active_rows = sig_d + 3;
    cfg.external_pc_range = sig_d + 4;
    cfg.device_run_ctx = d_ctx;
    cfg.external_signal_agent_scope = 0u;

    check(fsm.configure(cfg).ok() && fsm.start().ok(), "fsm rollback: configure and start");

    uint32_t epoch = 0u;
    auto run_fsm_case = [&](const char* label,
                            const std::array<int32_t, kRows>& vtoks,
                            const std::array<int32_t, kRows>& sampled,
                            uint32_t remaining,
                            int32_t stop_tok,
                            bool run_inline_step,
                            uint32_t expected_accepted,
                            uint32_t expected_finished,
                            uint32_t expected_continue) {
        std::array<float, kRows * kMaxUnique> h_rmv{};
        std::array<int32_t, kRows * kMaxUnique> h_rmi{};
        for (uint32_t r = 0u; r < kRows; ++r) {
            for (uint32_t j = 0u; j < kMaxUnique; ++j) {
                h_rmv[r * kMaxUnique + j] = (j == 0u) ? 5.0f : 1.0f;
                h_rmi[r * kMaxUnique + j] = (j == 0u) ? sampled[r] : (900 + static_cast<int32_t>(j));
            }
        }
        const uint32_t uc = kMaxUnique;
        const uint32_t zero = 0u;
        check(hipMemcpy(d_vtok, vtoks.data(), sizeof(vtoks), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rmv, h_rmv.data(), sizeof(h_rmv), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rmi, h_rmi.data(), sizeof(h_rmi), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_uc, &uc, sizeof(uc), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_cont_flag, &zero, sizeof(zero), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rb_pending, &zero, sizeof(zero), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_branch_flag, &zero, sizeof(zero), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(d_gdn_conv, 0xFF, kGdnElems * sizeof(::shelf::bf16_t)) == hipSuccess &&
              hipMemset(d_qsa_part, 0xFF, kQsaElems * sizeof(uint16_t)) == hipSuccess &&
              hipMemset(d_qsa_pool_cnt, 0, sizeof(uint32_t)) == hipSuccess &&
              hipMemset(d_qsa_part_cnt, 0, sizeof(uint32_t)) == hipSuccess &&
              hipMemset(d_ple_base, 0xFF, kPleElems * sizeof(uint16_t)) == hipSuccess &&
              hipMemset(d_draft0_args, 0, sizeof(krn::Qwen4_35bMtpDraftArgs)) == hipSuccess,
              label);

        mcu::McuMtpRollbackArgs h_rb{};
        h_rb.gdn_conv_base = d_gdn_conv;
        h_rb.gdn_hist_conv_base = d_gdn_hist;
        h_rb.gdn_conv_slot_stride = kGdnElems;
        h_rb.gdn_hist_row_stride = kGdnElems;
        h_rb.qsa_partial_base = d_qsa_part;
        h_rb.qsa_hist_partial = d_qsa_hist;
        h_rb.qsa_pool_count_base = d_qsa_pool_cnt;
        h_rb.qsa_partial_count_base = d_qsa_part_cnt;
        h_rb.qsa_hist_counts = d_qsa_hist_cnt;
        h_rb.qsa_partial_slot_stride = kQsaElems;
        h_rb.qsa_partial_layer_stride = kQsaElems;
        h_rb.qsa_hist_partial_state_stride = static_cast<uint64_t>(kRows) * kQsaElems;
        h_rb.qsa_count_slot_stride = 1u;
        h_rb.qsa_count_layer_stride = 1u;
        h_rb.qsa_hist_count_state_stride = static_cast<uint64_t>(kRows) * 2u;
        h_rb.qsa_num_states = 1u;
        h_rb.qsa_partial_elems = kQsaElems;
        h_rb.ple_base = d_ple_base;
        h_rb.ple_hist_store = d_ple_hist;
        h_rb.ple_slot_stride = kPleElems;
        h_rb.ple_layer_stride = kPleElems;
        h_rb.ple_hist_state_stride = static_cast<uint64_t>(kRows) * kPleElems;
        h_rb.ple_num_states = 1u;
        h_rb.ple_history_elems = kPleElems;
        h_rb.slot = 0u;

        mcu::McuMtpDraftArgsView h_draft0_view{};
        h_draft0_view.hidden_in = &d_draft0_args->hidden_in;
        h_draft0_view.wide_hidden_out = &d_draft0_args->wide_hidden_out;
        h_draft0_view.rows = &d_draft0_args->rows;
        check(hipMemcpy(d_draft0_args_view, &h_draft0_view, sizeof(h_draft0_view), hipMemcpyHostToDevice) == hipSuccess,
              label);

        mcu::McuMtpAcceptArgs h_aa{};
        h_aa.verify_tokens = d_vtok;
        h_aa.refine_max_val = d_rmv;
        h_aa.refine_max_id = d_rmi;
        h_aa.unique_count = d_uc;
        h_aa.output = d_aout;
        h_aa.rollback_args = d_rb_args;
        h_aa.draft0_args = d_draft0_args_view;
        h_aa.draft0_tokens_dev = d_d0_toks;
        h_aa.draft0_positions_dev = d_d0_pos;
        h_aa.verify_positions_dev = d_vpos;
        h_aa.emitted_ring = d_emit_ring;
        h_aa.loop_continue_flag = d_cont_flag;
        h_aa.rollback_pending_ptr = d_rb_pending;
        h_aa.emitted_ring_capacity = 64u;
        h_aa.cur_target_pos = 10u;
        h_aa.max_target_pos = 200u;
        h_aa.max_draft_pos = 200u;
        h_aa.max_rounds = 4u;
        h_aa.drafts = kDrafts;
        h_aa.base_drafts = 3u;
        h_aa.max_drafts = kDrafts;
        h_aa.max_verify_rows = kRows;
        h_aa.max_unique = kMaxUnique;
        h_aa.remaining_tokens = remaining;
        h_aa.stop_token_count = stop_tok >= 0 ? 1u : 0u;
        h_aa.stop_tokens[0] = stop_tok;
        h_aa.stop_after_token = -1;
        h_aa.rollback_node_pc = 0xFFFFFFFFu;
        h_aa.exit_rollback_node_pc = 2u;
        h_aa.loop_mode = 1u;

        mcu::McuMtpDraftStepArgs h_sa{};
        h_sa.step_idx = 2u;
        h_sa.rollback_args = d_rb_args;
        h_sa.rollback_pending_ptr = d_rb_pending;
        h_sa.branch_flag_ptr = d_branch_flag;
        h_sa.max_drafts = 3u;

        std::array<mcu::McuRuntimeNodeBinding, kNodes> h_bind{};
        h_bind[0] = {1u, 0u, 0u, 1u, 1u, 1u, 0xFFFFFFFFu};
        h_bind[1] = {static_cast<uint16_t>(run_inline_step ? 1u : 0u), 0u, 0u, 1u, 1u, 1u, 0xFFFFFFFFu};
        h_bind[2] = {0u, 0u, 0u, 50u, 1u, 1u, 0xFFFFFFFFu};
        h_bind[3] = {1u, 0u, 0u, 1u, 1u, 1u, 0xFFFFFFFFu};
        h_bind[4] = {1u, 0u, 0u, 1u, 1u, 1u, 0xFFFFFFFFu};

        *h_aout = mcu::McuMtpAcceptOutput{};
        check(hipMemcpy(d_rb_args, &h_rb, sizeof(h_rb), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_accept_args, &h_aa, sizeof(h_aa), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_step_args, &h_sa, sizeof(h_sa), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
              label);

        ++epoch;
        sig_h[3] = kRows;
        sig_h[4] = 0u;
        sig_h[5] = kNodes;
        std::atomic_ref<uint32_t>(sig_h[0]).store(epoch, std::memory_order_release);
        const auto t0 = std::chrono::steady_clock::now();
        bool done = false;
        while (!done) {
            if (std::atomic_ref<uint32_t>(sig_h[1]).load(std::memory_order_acquire) == epoch) {
                done = true;
                break;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) break;
        }
        check(done && sig_h[2] == 0u, label);
        if (!done || sig_h[2] != 0u) return;

        mcu::McuMtpRollbackArgs got_rb{};
        uint32_t got_cont = 99u;
        uint32_t got_pending = 99u;
        std::vector<uint16_t> got_gdn(kGdnElems);
        std::vector<uint16_t> got_qsa(kQsaElems);
        std::vector<uint16_t> got_ple(kPleElems);
        uint32_t got_pcnt = 0u;
        uint32_t got_part_cnt = 0u;
        check(hipMemcpy(&got_rb, d_rb_args, sizeof(got_rb), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&got_cont, d_cont_flag, sizeof(got_cont), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&got_pending, d_rb_pending, sizeof(got_pending), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_gdn.data(), d_gdn_conv, kGdnElems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_qsa.data(), d_qsa_part, kQsaElems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&got_pcnt, d_qsa_pool_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&got_part_cnt, d_qsa_part_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(got_ple.data(), d_ple_base, kPleElems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
              label);

        const uint32_t exp_qsa_row = expected_accepted + 1u;
        bool gdn_ok = true;
        for (uint32_t i = 0u; i < kGdnElems && gdn_ok; ++i) {
            if (got_gdn[i] != h_gdn_hist[expected_accepted * kGdnElems + i]) gdn_ok = false;
        }
        bool qsa_ok = (got_pcnt == h_qsa_cnts[exp_qsa_row * 2u + 0u] &&
                       got_part_cnt == h_qsa_cnts[exp_qsa_row * 2u + 1u]);
        for (uint32_t i = 0u; i < kQsaElems && qsa_ok; ++i) {
            if (got_qsa[i] != h_qsa_hist[exp_qsa_row * kQsaElems + i]) qsa_ok = false;
        }
        bool ple_ok = true;
        for (uint32_t i = 0u; i < kPleElems && ple_ok; ++i) {
            if (got_ple[i] != h_ple_hist[exp_qsa_row * kPleElems + i]) ple_ok = false;
        }
        std::printf("%s: acc=%u comm=%u fin=%u cont=%u rb_pend=%u gdn_row=%u qsa_row=%u gdn=%d qsa=%d ple=%d\n",
                    label, h_aout->accepted_drafts, h_aout->committed, h_aout->finished,
                    got_cont, got_pending, got_rb.gdn_conv_row, got_rb.qsa_row,
                    gdn_ok ? 1 : 0, qsa_ok ? 1 : 0, ple_ok ? 1 : 0);
        check(h_aout->accepted_drafts == expected_accepted, label);
        check(h_aout->committed == expected_accepted + 1u, label);
        check(h_aout->finished == expected_finished, label);
        check(got_cont == expected_continue, label);
        check(got_pending == 0u, label);
        check(got_rb.gdn_conv_row == expected_accepted, label);
        check(got_rb.qsa_row == exp_qsa_row, label);
        check(gdn_ok && qsa_ok && ple_ok, label);
    };

    std::array<int32_t, kRows> vtoks{};
    std::array<int32_t, kRows> sampled_all_match{};
    for (uint32_t i = 0u; i < kRows; ++i) vtoks[i] = 10 + static_cast<int32_t>(i);
    for (uint32_t i = 0u; i + 1u < kRows; ++i) sampled_all_match[i] = vtoks[i + 1u];
    sampled_all_match[kRows - 1u] = 99;

    std::array<int32_t, kRows> vtoks_eos = vtoks;
    std::array<int32_t, kRows> sampled_eos = sampled_all_match;
    vtoks_eos[11] = 2;
    sampled_eos[10] = 2;
    run_fsm_case("fsm_f1_eos_mid_rollback", vtoks_eos, sampled_eos, 64u, 2, false, 10u, 1u, 0u);

    run_fsm_case("fsm_f2_remaining_cap_rollback", vtoks, sampled_all_match, 8u, -1, false, 7u, 1u, 0u);

    std::array<int32_t, kRows> sampled_partial = sampled_all_match;
    sampled_partial[12] = 777;
    run_fsm_case("fsm_f3_inline_wgp_rollback", vtoks, sampled_partial, 64u, -1, true, 12u, 0u, 1u);

    cleanup_all(&fsm);
}

void test_autonomous_mtp_gdn_capture_budget(int dev) {
    check(hipSetDevice(dev) == hipSuccess, "set device");
    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "create stream");
    if (stream == nullptr) return;

    auto arena_r = gpu::GpuArena::create(dev, 512ull * 1024ull * 1024ull);
    check(arena_r.ok(), "create arena");
    if (!arena_r.ok()) {
        (void)hipStreamDestroy(stream);
        return;
    }
    gpu::GpuArena arena = arena_r.release();

    constexpr uint32_t kHidden = 256u;
    constexpr uint32_t kVocab = 128u;
    constexpr uint32_t kMaxSeqLen = 512u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = 64u;

    ::shelf::qwen_hybrid::QwenHybridConfig cfg{};
    cfg.declared_model_type = "qwen4_moe";
    cfg.hidden_size = kHidden;
    cfg.vocab_size = kVocab;
    cfg.num_hidden_layers = 1u;
    cfg.num_attention_heads = 2u;
    cfg.num_key_value_heads = 2u;
    cfg.attention_head_dim = 128u;
    cfg.partial_rotary_factor = 0.25f;
    cfg.layer_types = {1};
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.linear_num_key_heads = 2u;
    cfg.linear_num_value_heads = 2u;
    cfg.linear_key_head_dim = 64u;
    cfg.linear_value_head_dim = 64u;
    cfg.linear_conv_kernel_dim = 4u;

    const auto gdn_layout = ::shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto t_slots_r = st::SequenceSlotPool::create(arena, 4u, kPages);
    auto t_gdn_r = st::GdnStatePool::create(arena, 4u, gdn_layout);
    auto t_kv_r = st::PagedKVPool::create(
        arena, kPages, kPageTokens, 1u, 2u, 128u, krn::KVCacheDType::BF16, {});
    check(t_slots_r.ok() && t_gdn_r.ok() && t_kv_r.ok(), "create target pools");
    if (!t_slots_r.ok() || !t_gdn_r.ok() || !t_kv_r.ok()) {
        (void)hipStreamDestroy(stream);
        return;
    }
    auto t_slots = t_slots_r.release();
    auto t_gdn = t_gdn_r.release();
    auto t_kv = t_kv_r.release();

    auto make_minimal_weight = [&](uint32_t rows, uint32_t cols, float val) -> rt::WeightSlot {
        const std::size_t elems = static_cast<std::size_t>(rows) * cols;
        const std::size_t bytes = elems * sizeof(::shelf::bf16_t);
        auto view = arena.allocate_aligned(bytes, 256u);
        check(view.ok(), "alloc minimal weight");
        std::vector<uint16_t> host(elems, f2bf(val).data);
        check(hipMemcpy(view.value().data(), host.data(), bytes, hipMemcpyHostToDevice) == hipSuccess,
              "upload minimal weight");
        rt::WeightSlot slot{};
        slot.rows = rows;
        slot.cols = cols;
        slot.k_padded = cols;
        slot.format = qnt::WeightFormat::Bf16;
        slot.compute = qnt::ComputePolicy::Bf16AccumF32;
        slot.payload.bf16.data = view.value().data();
        slot.payload.bf16.bytes = bytes;
        return slot;
    };

    rt::PrimitiveGraph graph;
    const rt::ValueId tokens_id = graph.alloc_value(0u, rt::ValueDType::I32);
    graph.external_inputs = {tokens_id};
    const uint32_t w_embed_idx = graph.register_weight(rt::MatrixwiseShapeKey{kVocab, kHidden});
    const uint32_t w_lm_idx = graph.register_weight(rt::MatrixwiseShapeKey{kVocab, kHidden});
    const rt::ValueId emb_id = graph.alloc_value(kHidden, rt::ValueDType::BF16);
    {
        rt::EmbeddingLookupNode en{};
        en.vocab_size = kVocab;
        en.hidden_size = kHidden;
        en.weight_shape = rt::MatrixwiseShapeKey{kVocab, kHidden};
        en.weight_index = w_embed_idx;
        ::shelf::models::Emitter em{graph};
        em.emit(rt::PrimitiveNode{en}, {tokens_id}, {emb_id});
    }
    {
        ::shelf::models::Emitter em{graph};
        qh::HybridHeadLowering head{};
        head.hidden_features = kHidden;
        head.apply_final_norm = false;
        head.lm_shape = rt::MatrixwiseShapeKey{kVocab, kHidden};
        head.lm_weight_index = w_lm_idx;
        head.out_vocab = kVocab;
        (void)qh::emit_hybrid_head(em, head, emb_id, "test.");
    }
    check(rt::validate_primitive_graph(graph).ok(), "validate minimal target graph");

    ::shelf::weights::MatrixWeight embed_desc{};
    embed_desc.rows = kVocab;
    embed_desc.cols = kHidden;
    embed_desc.k_padded = kHidden;
    embed_desc.encoding = ::shelf::weights::MatrixEncoding::Bf16;

    rt::ExecutorModelInput input{};
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &embed_desc;
    input.lowered.graph = std::move(graph);
    input.lowered.weights.push_back(make_minimal_weight(kVocab, kHidden, 0.1f));
    input.lowered.weights.push_back(make_minimal_weight(kVocab, kHidden, 0.1f));

    rt::ExecutorConfig ec{};
    ec.max_batch_rows = 32u;
    ec.max_scheduled_requests = 2u;
    ec.max_scheduled_output_rows = 32u;
    ec.max_context_tokens = kMaxSeqLen;
    ec.rope.rotary_dim = 32u;
    ec.rope.legacy_theta = cfg.rope_theta;
    ec.kv.head_dim = 128u;
    ec.kv.kv_heads = 2u;
    ec.kv.num_attention_layers = 1u;

    struct CaptureRecord {
        bool called = false;
        uint32_t max_verify_rows = 0u;
        uint32_t gdn_capture_rows = 0u;
        const void* gdn_conv_history = nullptr;
        uint32_t actual_rows = 0u;
    };
    static CaptureRecord g_rec{};
    ec.custom_decode.whole_program_dispatch =
        [](const rt::Program&,
           ::shelf::execution::HostExecutionContext& ctx,
           hipStream_t) -> ::shelf::Result<bool> {
            g_rec.called = true;
            g_rec.actual_rows = ctx.actual_rows;
            g_rec.gdn_capture_rows = ctx.spec.gdn_spec_history.capture_rows;
            g_rec.gdn_conv_history = ctx.spec.gdn_spec_history.conv_history;
            g_rec.max_verify_rows =
                ctx.mcu_mtp_tail != nullptr ? ctx.mcu_mtp_tail->max_verify_rows : 0u;
            return false;
        };

    auto target_r = rt::create_executor(std::move(input), t_slots, t_gdn, t_kv, arena, ec);
    check(target_r.ok(), "create target executor");
    if (!target_r.ok()) {
        (void)hipStreamDestroy(stream);
        return;
    }
    rt::Executor target = target_r.release();

    int dummy_mcu_rt = 1;
    int dummy_hs_src = 1;
    target.mcu_mtp_runtime = &dummy_mcu_rt;
    target.head_screen_source = &dummy_hs_src;
    target.head_screen_mode = krn::HeadScreenMode::Bit3;

    auto t_seq_r = st::create_paged_sequence_state(t_slots, t_gdn, t_kv, kMaxSeqLen, stream);
    check(t_seq_r.ok(), "create target sequence");
    if (!t_seq_r.ok()) {
        (void)rt::executor_shutdown(target);
        (void)hipStreamDestroy(stream);
        return;
    }
    auto target_seq = t_seq_r.release();
    target_seq.position = 1u;

    auto d_slots_r = st::SequenceSlotPool::create(arena, 2u, kPages);
    auto d_gdn_r = st::GdnStatePool::create(arena, 2u, gdn_layout);
    auto d_kv_r = st::PagedKVPool::create(
        arena, kPages, kPageTokens, 1u, 2u, 128u, krn::KVCacheDType::FP8_E4M3, {});
    check(d_slots_r.ok() && d_gdn_r.ok() && d_kv_r.ok(), "create draft pools");
    if (!d_slots_r.ok() || !d_gdn_r.ok() || !d_kv_r.ok()) {
        (void)st::release_paged_sequence_state(target_seq, stream);
        (void)rt::executor_shutdown(target);
        (void)hipStreamDestroy(stream);
        return;
    }

    mtp::MtpDrafter drafter{};
    drafter.slot_pool = std::make_unique<st::SequenceSlotPool>(d_slots_r.release());
    drafter.gdn_pool = std::make_unique<st::GdnStatePool>(d_gdn_r.release());
    drafter.kv_pool = std::make_unique<st::PagedKVPool>(d_kv_r.release());

    auto d_seq_r = st::create_paged_sequence_state(
        *drafter.slot_pool, *drafter.gdn_pool, *drafter.kv_pool, kMaxSeqLen, stream);
    check(d_seq_r.ok(), "create draft sequence");
    if (!d_seq_r.ok()) {
        (void)st::release_paged_sequence_state(target_seq, stream);
        (void)rt::executor_shutdown(target);
        (void)hipStreamDestroy(stream);
        return;
    }
    drafter.sequence = std::make_unique<st::PagedSequenceState>(d_seq_r.release());
    drafter.executor.sequence_pool = drafter.slot_pool.get();
    drafter.executor.host_weight_slots.push_back(rt::WeightSlot{});
    drafter.executor.host_parameter_slots.push_back(rt::StaticParameterSlot{});

    auto hc_backing_r = arena.allocate_aligned(16u * kHidden * sizeof(::shelf::bf16_t), 256u);
    check(hc_backing_r.ok(), "alloc hidden_cache");
    auto hc_tensor_r = gpu::Tensor::create<::shelf::bf16_t>(
        hc_backing_r.release(), {16u, kHidden}, {kHidden, 1u});
    check(hc_tensor_r.ok(), "create hidden_cache tensor");
    drafter.hidden_cache = hc_tensor_r.release();

    drafter.target_pool = &t_gdn;
    drafter.target_stream = stream;
    drafter.target_device = dev;
    drafter.target_executor = &target;
    drafter.max_seq_len = kMaxSeqLen;
    drafter.num_drafts = 3u;
    drafter.configured_drafts = 3u;
    drafter.verify_capacity = 15u;
    drafter.hidden_width = kHidden;
    drafter.wide_hidden = true;
    drafter.serial_verify = false;
    drafter.sampling.temperature = 0.0f;
    drafter.sampling.presence_penalty = 0.0f;
    drafter.last_position = 0u;
    drafter.last_tokens = {1};
    drafter.initialized = true;

    auto run_case = [&](const char* label, uint32_t gdn_hist_rows, uint32_t qsa_rows,
                        uint32_t ple_rows, bool ngram_req, const char* ngram_env,
                        uint32_t start_pos = 1u) {
        if (ngram_env != nullptr) {
            setenv("SHELF_MCU_MTP_NGRAM", ngram_env, 1);
        } else {
            unsetenv("SHELF_MCU_MTP_NGRAM");
        }
        if (drafter.gdn_history.initialized) {
            (void)rt::shutdown_gdn_spec_history(drafter.gdn_history);
        }
        auto gh_r = rt::create_gdn_spec_history(arena, t_gdn, gdn_hist_rows, false);
        check(gh_r.ok(), label);
        if (!gh_r.ok()) return;
        drafter.gdn_history = gh_r.release();
        drafter.spec_state.qsa.rows = qsa_rows;
        drafter.spec_state.ple.rows = ple_rows;
        drafter.last_position = start_pos - 1u;
        drafter.last_tokens = {1};
        drafter.sequence->position = start_pos;
        target_seq.position = start_pos;

        g_rec = CaptureRecord{};
        auto step_r = mtp::mtp_spec_step_autonomous(
            drafter, target, target_seq, 2, 64u, -1, {}, ngram_req, {});
        check(step_r.ok(), label);
        std::printf(
            "%s: called=%d actual_rows=%u max_verify_rows=%u gdn_capture_rows=%u conv_hist_nonnull=%d\n",
            label, g_rec.called ? 1 : 0, g_rec.actual_rows, g_rec.max_verify_rows,
            g_rec.gdn_capture_rows, g_rec.gdn_conv_history != nullptr ? 1 : 0);
        unsetenv("SHELF_MCU_MTP_NGRAM");
    };

    unsetenv("SHELF_MCU_MTP_NGRAM_MAX_DRAFTS");
    run_case("default_shadow", 15u, 16u, 16u, true, nullptr);
    check(g_rec.called && g_rec.max_verify_rows == 4u, "default shadow stays at base K");
    for (const char* cap : {"0", "1", "16", "-1", "15x", "4294967298"}) {
        setenv("SHELF_MCU_MTP_NGRAM_MAX_DRAFTS", cap, 1);
        run_case("invalid_shadow_cap", 15u, 16u, 16u, false, "1");
        check(g_rec.called && g_rec.max_verify_rows == 4u, "invalid shadow cap stays at base K");
    }
    setenv("SHELF_MCU_MTP_NGRAM_MAX_DRAFTS", "4", 1);
    run_case("explicit_shadow_4", 15u, 16u, 16u, false, "1");
    check(g_rec.called && g_rec.max_verify_rows == 5u, "explicit K=4 allows M=5");
    setenv("SHELF_MCU_MTP_NGRAM_MAX_DRAFTS", "15", 1);
    run_case("case_2a_full_15", 15u, 16u, 16u, true, nullptr);
    check(g_rec.called, "case 2a: autonomous verify dispatch reached");
    check(g_rec.max_verify_rows == 16u, "case 2a: max_verify_rows == 16");
    check(g_rec.gdn_conv_history != nullptr, "case 2a: gdn conv_history non-null");
    check(g_rec.gdn_capture_rows >= g_rec.max_verify_rows - 1u,
          "case 2a: gdn capture_rows covers peak dynamic verify budget (max_verify_rows - 1)");

    run_case("case_2b_gdn_hist_7", 7u, 16u, 16u, true, nullptr);
    check(g_rec.called, "case 2b: autonomous verify dispatch reached");
    check(g_rec.max_verify_rows <= 8u,
          "case 2b: max_verify_rows bounded by gdn_history.rows + 1");
    check(g_rec.gdn_conv_history != nullptr,
          "case 2b: gdn conv_history remains non-null (no fail-closed empty view)");
    check(g_rec.gdn_capture_rows >= g_rec.max_verify_rows - 1u &&
          g_rec.gdn_capture_rows <= 7u,
          "case 2b: gdn capture_rows matches bounded dynamic budget");

    run_case("case_2c_ple_hist_6", 15u, 16u, 6u, true, nullptr);
    check(g_rec.called, "case 2c: autonomous verify dispatch reached");
    check(g_rec.max_verify_rows <= 6u,
          "case 2c: max_verify_rows bounded by spec_state.ple.rows");
    check(g_rec.gdn_conv_history != nullptr, "case 2c: gdn conv_history non-null");
    check(g_rec.gdn_capture_rows >= g_rec.max_verify_rows - 1u,
          "case 2c: gdn capture_rows covers ple-bounded dynamic budget");

    run_case("case_2d_env_ngram_1", 15u, 16u, 16u, false, "1");
    check(g_rec.called, "case 2d: env SHELF_MCU_MTP_NGRAM=1 dispatch reached");
    check(g_rec.max_verify_rows == 16u, "case 2d: max_verify_rows == 16 under env override");
    check(g_rec.gdn_conv_history != nullptr, "case 2d: gdn conv_history non-null");
    check(g_rec.gdn_capture_rows >= g_rec.max_verify_rows - 1u,
          "case 2d: gdn capture_rows covers env-enabled dynamic budget");

    run_case("case_2e_env_ngram_0", 15u, 16u, 16u, true, "0");
    check(g_rec.called, "case 2e: env SHELF_MCU_MTP_NGRAM=0 dispatch reached");
    check(g_rec.max_verify_rows == 4u, "disabled shadow ignores explicit cap");
    check(g_rec.gdn_conv_history != nullptr, "case 2e: gdn conv_history non-null");
    check(g_rec.gdn_capture_rows >= g_rec.max_verify_rows - 1u,
          "case 2e: gdn capture_rows consistent with max_verify_rows");

    run_case("case_2f_gdn_hist_2_fail_closed", 2u, 16u, 16u, true, nullptr);
    check(!g_rec.called, "case 2f: gdn_history.rows < drafts fails closed without dispatch");

    run_case("case_2g_ple_hist_3_fail_closed", 15u, 16u, 3u, true, nullptr);
    check(!g_rec.called, "case 2g: ple.rows < verify_count fails closed without dispatch");

    run_case("case_2h_qsa_hist_3_fail_closed", 15u, 3u, 16u, true, nullptr);
    check(!g_rec.called, "case 2h: qsa.rows < verify_count fails closed without dispatch");

    run_case("case_2i_near_limit_env_ngram_1", 15u, 16u, 16u, false, "1", kMaxSeqLen - 8u);
    check(!g_rec.called ||
          (g_rec.max_verify_rows <= 8u &&
           g_rec.gdn_conv_history != nullptr &&
           g_rec.gdn_capture_rows >= g_rec.max_verify_rows - 1u),
          "case 2i: near context limit respects remaining room and capture_rows invariant");

    run_case("case_2j_near_limit_below_verify", 15u, 16u, 16u, true, nullptr, kMaxSeqLen - 3u);
    check(!g_rec.called, "case 2j: limit - pos < verify_count fails closed");
    unsetenv("SHELF_MCU_MTP_NGRAM_MAX_DRAFTS");

    if (drafter.gdn_history.initialized) {
        (void)rt::shutdown_gdn_spec_history(drafter.gdn_history);
    }
    (void)st::release_paged_sequence_state(*drafter.sequence, stream);
    (void)st::release_paged_sequence_state(target_seq, stream);
    (void)rt::executor_shutdown(target);
    (void)hipStreamDestroy(stream);
}

}

int main() {
    setenv("SHELF_MCU_MTP_VERIFY", "2", 1);
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "SKIP: no HIP device available\n");
        return 77;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    test_m16_verify_gdn_conv_capture_and_rollback(dev);
    test_fsm_accept_and_inline_rollback_paths(dev);
    test_autonomous_mtp_gdn_capture_budget(dev);
    if (g_failed != 0) {
        std::fprintf(stderr, "test_qwen4_35b_mcu_mtp_gdn_rollback_gpu FAILED (%d)\n", g_failed);
        return 1;
    }
    std::printf("test_qwen4_35b_mcu_mtp_gdn_rollback_gpu PASSED\n");
    return 0;
}
