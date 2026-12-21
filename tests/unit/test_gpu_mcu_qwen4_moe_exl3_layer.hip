#include "support/gpu_mcu_test_rig.h"
#include "support/test_harness.h"

#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include <shelf/runtime/execution/moe_plan_scratch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
namespace krn = shelf::kernel;
using shelf::bf16_t;
using shelf::runtime::MoePlanScratch;

constexpr uint32_t kHidden = 2048u;
constexpr uint32_t kInter = 512u;
constexpr uint32_t kExperts = 256u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kBits = 4u;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

krn::MoePlanArrays bind_plan_arrays(uint32_t* base, const MoePlanScratch& s) {
    krn::MoePlanArrays a{};
    a.sel_expert = reinterpret_cast<int32_t*>(base + s.sel_expert_offset);
    a.sel_weight = reinterpret_cast<float*>(base + s.sel_weight_offset);
    a.tile_counts = base + s.tile_counts_offset;
    a.expert_row_begin = base + s.expert_row_begin_offset;
    a.tile_base = base + s.tile_base_offset;
    a.expert_group_begin = base + s.expert_group_begin_offset;
    a.group_expert = base + s.group_expert_offset;
    a.group_rows = base + s.group_rows_offset;
    a.group_count = base + s.group_count_offset;
    a.row_token = reinterpret_cast<int32_t*>(base + s.row_token_offset);
    a.slot_row_of = reinterpret_cast<int32_t*>(base + s.slot_row_of_offset);
    a.hit_slot = base + s.hit_slot_offset;
    a.hit_rows = base + s.hit_rows_offset;
    a.hit_base = base + s.hit_base_offset;
    a.hit_count = base + s.hit_count_offset;
    a.miss_slot = base + s.miss_slot_offset;
    a.miss_rows = base + s.miss_rows_offset;
    a.miss_base = base + s.miss_base_offset;
    a.miss_count = base + s.miss_count_offset;
    a.hit_expert_group_begin = base + s.hit_expert_group_begin_offset;
    a.miss_expert_group_begin = base + s.miss_expert_group_begin_offset;
    return a;
}

struct Exl3WeightBuf {
    uint16_t* codes = nullptr;
    uint16_t* suh = nullptr;
    uint16_t* svh = nullptr;
    uint64_t codes_stride = 0;
    uint64_t suh_stride = 0;
    uint64_t svh_stride = 0;

    bool alloc_and_fill(uint32_t experts, uint32_t out_f, uint32_t in_f, uint32_t seed) {
        codes_stride = static_cast<uint64_t>(out_f) * in_f * kBits / 8u;
        suh_stride = static_cast<uint64_t>(in_f) * sizeof(uint16_t);
        svh_stride = static_cast<uint64_t>(out_f) * sizeof(uint16_t);
        const uint64_t total_codes = codes_stride * experts;
        const uint64_t total_suh = suh_stride * experts;
        const uint64_t total_svh = svh_stride * experts;
        if (hipMalloc(reinterpret_cast<void**>(&codes), total_codes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&suh), total_suh) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&svh), total_svh) != hipSuccess) {
            return false;
        }
        std::vector<uint16_t> h_codes(total_codes / sizeof(uint16_t));
        std::vector<uint16_t> h_suh(total_suh / sizeof(uint16_t));
        std::vector<uint16_t> h_svh(total_svh / sizeof(uint16_t));
        uint32_t rng = seed;
        for (auto& v : h_codes) v = static_cast<uint16_t>(xorshift32(rng));
        for (auto& v : h_suh) v = (xorshift32(rng) & 1u) ? 0x3C00u : 0xBC00u;
        for (auto& v : h_svh) v = (xorshift32(rng) & 1u) ? 0x3800u : 0xB800u;
        return hipMemcpy(codes, h_codes.data(), total_codes, hipMemcpyHostToDevice) == hipSuccess &&
               hipMemcpy(suh, h_suh.data(), total_suh, hipMemcpyHostToDevice) == hipSuccess &&
               hipMemcpy(svh, h_svh.data(), total_svh, hipMemcpyHostToDevice) == hipSuccess;
    }

    void release() {
        if (codes != nullptr) { (void)hipFree(codes); codes = nullptr; }
        if (suh != nullptr) { (void)hipFree(suh); suh = nullptr; }
        if (svh != nullptr) { (void)hipFree(svh); svh = nullptr; }
    }
};

struct LayerCaseResult {
    bool ok = false;
    uint32_t group_capacity = 0;
    uint32_t active_groups = 0;
    double hip_40layer_ms = 0.0;
    double mcu_40layer_ms = 0.0;
    double mcu_sync_us_per_layer = 0.0;
};

LayerCaseResult run_batch_case(shelf_test::TestContext& ctx,
                               const Exl3WeightBuf& gate_w,
                               const Exl3WeightBuf& up_w,
                               const Exl3WeightBuf& down_w,
                               uint32_t rows,
                               int clock_khz,
                               bool benchmark_40_layers) {
    LayerCaseResult res{};
    const MoePlanScratch scratch = MoePlanScratch::make(rows, kExperts, kTopK);
    res.group_capacity = scratch.group_capacity;

    bf16_t* hidden_dev = nullptr;
    float* logits_dev = nullptr;
    bf16_t* shared_out_dev = nullptr;
    float* shared_gate_dev = nullptr;
    uint32_t* scratch_hip = nullptr;
    uint32_t* scratch_mcu = nullptr;
    bf16_t* act_hip = nullptr;
    bf16_t* act_mcu = nullptr;
    bf16_t* down_hip = nullptr;
    bf16_t* down_mcu = nullptr;
    bf16_t* out_hip = nullptr;
    bf16_t* out_mcu = nullptr;

    const std::size_t hidden_elems = static_cast<std::size_t>(rows) * kHidden;
    const std::size_t act_elems = static_cast<std::size_t>(scratch.row_capacity) * kInter;
    const std::size_t down_elems = static_cast<std::size_t>(scratch.row_capacity) * kHidden;

    auto cleanup = [&]() {
        auto f = [](auto*& p) { if (p != nullptr) { (void)hipFree(p); p = nullptr; } };
        f(hidden_dev); f(logits_dev); f(shared_out_dev); f(shared_gate_dev);
        f(scratch_hip); f(scratch_mcu); f(act_hip); f(act_mcu);
        f(down_hip); f(down_mcu); f(out_hip); f(out_mcu);
    };

    if (!ctx.check(
            hipMalloc(reinterpret_cast<void**>(&hidden_dev), hidden_elems * sizeof(bf16_t)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&logits_dev), static_cast<std::size_t>(rows) * kExperts * sizeof(float)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&shared_out_dev), hidden_elems * sizeof(bf16_t)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&shared_gate_dev), rows * sizeof(float)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&scratch_hip), scratch.bytes()) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&scratch_mcu), scratch.bytes()) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&act_hip), act_elems * sizeof(bf16_t)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&act_mcu), act_elems * sizeof(bf16_t)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&down_hip), down_elems * sizeof(bf16_t)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&down_mcu), down_elems * sizeof(bf16_t)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&out_hip), hidden_elems * sizeof(bf16_t)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&out_mcu), hidden_elems * sizeof(bf16_t)) == hipSuccess,
            "layer buffers allocated")) {
        cleanup();
        return res;
    }

    std::vector<bf16_t> h_hidden(hidden_elems);
    std::vector<bf16_t> h_shared(hidden_elems);
    std::vector<float> h_logits(static_cast<std::size_t>(rows) * kExperts);
    std::vector<float> h_sgate(rows);
    uint32_t rng = 0x12345678u ^ (rows * 977u);
    for (auto& v : h_hidden) {
        const float x = (static_cast<int32_t>(xorshift32(rng) & 0xffu) - 128) * 0.01f;
        v = bf16_t{shelf_test::f32_to_bf16_rne(x)};
    }
    for (auto& v : h_shared) {
        const float x = (static_cast<int32_t>(xorshift32(rng) & 0xffu) - 128) * 0.005f;
        v = bf16_t{shelf_test::f32_to_bf16_rne(x)};
    }
    for (uint32_t r = 0; r < rows; ++r) {
        h_sgate[r] = 0.25f + 0.05f * static_cast<float>(r & 7u);
        for (uint32_t e = 0; e < kExperts; ++e) {
            float base = -4.0f + static_cast<float>(xorshift32(rng) & 0xffu) * 0.005f;
            if (e < 32u && ((e + r * 3u) % 5u == 0u)) base += 6.0f;
            h_logits[static_cast<std::size_t>(r) * kExperts + e] = base;
        }
    }

    (void)hipMemcpy(hidden_dev, h_hidden.data(), hidden_elems * sizeof(bf16_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(shared_out_dev, h_shared.data(), hidden_elems * sizeof(bf16_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(logits_dev, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(shared_gate_dev, h_sgate.data(), rows * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(scratch_hip, 0, scratch.bytes());
    (void)hipMemset(scratch_mcu, 0, scratch.bytes());
    (void)hipMemset(out_hip, 0, hidden_elems * sizeof(bf16_t));
    (void)hipMemset(out_mcu, 0, hidden_elems * sizeof(bf16_t));

    const krn::MoePlanArrays p_hip = bind_plan_arrays(scratch_hip, scratch);
    const krn::MoePlanArrays p_mcu = bind_plan_arrays(scratch_mcu, scratch);

    auto make_gate_args = [&](const Exl3WeightBuf& w, const krn::MoePlanArrays& p) {
        krn::Exl3GemmArgs a{};
        a.trellis = w.codes;
        a.suh = w.suh;
        a.svh = w.svh;
        a.input = hidden_dev;
        a.output = nullptr;
        a.rows = krn::kExl3W16A16RowTile;
        a.out_features = kInter;
        a.k = kHidden;
        a.input_row_stride = kHidden;
        a.output_row_stride = kInter;
        a.output_dtype = 0u;
        a.ka = kBits;
        a.half = 0u;
        a.groups = 1u;
        a.group_expert = p.hit_slot;
        a.group_rows = p.hit_rows;
        a.group_count = p.hit_count;
        a.group_row_base = p.hit_base;
        a.row_token = p.row_token;
        a.trellis_batch_stride = w.codes_stride;
        a.suh_batch_stride = w.suh_stride;
        a.svh_batch_stride = w.svh_stride;
        return a;
    };

    auto make_down_args = [&](const Exl3WeightBuf& w, const krn::MoePlanArrays& p,
                              const bf16_t* act_in, bf16_t* d_out) {
        krn::Exl3GemmArgs a{};
        a.trellis = w.codes;
        a.suh = w.suh;
        a.svh = w.svh;
        a.input = act_in;
        a.output = d_out;
        a.rows = krn::kExl3W16A16RowTile;
        a.out_features = kHidden;
        a.k = kInter;
        a.input_row_stride = kInter;
        a.output_row_stride = kHidden;
        a.output_dtype = 0u;
        a.ka = kBits;
        a.half = 0u;
        a.groups = 1u;
        a.group_expert = p.hit_slot;
        a.group_rows = p.hit_rows;
        a.group_count = p.hit_count;
        a.group_row_base = p.hit_base;
        a.row_token = nullptr;
        a.trellis_batch_stride = w.codes_stride;
        a.suh_batch_stride = w.suh_stride;
        a.svh_batch_stride = w.svh_stride;
        return a;
    };

    const krn::Exl3GemmArgs hip_gate = make_gate_args(gate_w, p_hip);
    const krn::Exl3GemmArgs hip_up = make_gate_args(up_w, p_hip);
    const krn::Exl3GemmArgs hip_down = make_down_args(down_w, p_hip, act_hip, down_hip);

    hipStream_t hip_stream = nullptr;
    (void)hipStreamCreateWithFlags(&hip_stream, hipStreamNonBlocking);

    auto run_hip_once = [&]() -> bool {
        if (krn::launch_moe_decode_plan(logits_dev, kExperts, p_hip, rows, nullptr, nullptr, hip_stream) != hipSuccess)
            return false;
        if (krn::launch_exl3_mul24_grouped_gate_up_swiglu(
                hip_gate, hip_up, act_hip, kInter, 0u, scratch.group_capacity, 1u,
                hip_stream, nullptr, 0u, 0u) != hipSuccess)
            return false;
        if (krn::launch_exl3_mul24_grouped(
                hip_down, 1u, kHidden / krn::kExl3W16A16OutBlock,
                scratch.group_capacity, hip_stream) != hipSuccess)
            return false;
        if (krn::launch_moe_combine(
                out_hip, down_hip, p_hip.sel_weight, p_hip.slot_row_of,
                shared_out_dev, shared_gate_dev, rows, kTopK, kHidden,
                kHidden, kHidden, 1u, true, hip_stream, true) != hipSuccess)
            return false;
        return true;
    };

    if (!ctx.check(run_hip_once() && hipStreamSynchronize(hip_stream) == hipSuccess,
                   "reference HIP MoE layer executed")) {
        (void)hipStreamDestroy(hip_stream);
        cleanup();
        return res;
    }

    uint32_t observed_hits = 0u;
    (void)hipMemcpy(&observed_hits, p_hip.hit_count, sizeof(uint32_t), hipMemcpyDeviceToHost);
    res.active_groups = observed_hits;

    constexpr uint32_t kSimLayers = 40u;
    if (benchmark_40_layers) {
        hipEvent_t ev0 = nullptr;
        hipEvent_t ev1 = nullptr;
        (void)hipEventCreate(&ev0);
        (void)hipEventCreate(&ev1);
        for (uint32_t w = 0; w < 2u; ++w) {
            for (uint32_t l = 0; l < kSimLayers; ++l) (void)run_hip_once();
        }
        (void)hipStreamSynchronize(hip_stream);
        constexpr uint32_t kRepeats = 5u;
        std::vector<double> hip_ms;
        for (uint32_t rep = 0; rep < kRepeats; ++rep) {
            (void)hipEventRecord(ev0, hip_stream);
            for (uint32_t l = 0; l < kSimLayers; ++l) (void)run_hip_once();
            (void)hipEventRecord(ev1, hip_stream);
            (void)hipEventSynchronize(ev1);
            float ms = 0.f;
            (void)hipEventElapsedTime(&ms, ev0, ev1);
            hip_ms.push_back(static_cast<double>(ms));
        }
        std::sort(hip_ms.begin(), hip_ms.end());
        res.hip_40layer_ms = hip_ms[hip_ms.size() / 2u];
        (void)hipEventDestroy(ev0);
        (void)hipEventDestroy(ev1);
    }
    (void)hipStreamDestroy(hip_stream);

    const uint32_t layer_count = benchmark_40_layers ? kSimLayers : 1u;
    const uint32_t nodes_per_layer = 4u;
    const uint32_t total_dispatches = layer_count * nodes_per_layer + 1u;

    shelf_gpu_mcu_test::ProbeRig rig;
    if (!ctx.check(rig.open(0, total_dispatches + 4u, 8u, 8u, 0u, 0u, 1024u),
                   "qwen4 moe mcu rig opened")) {
        cleanup();
        return res;
    }
    void* vram_kernarg = nullptr;
    const std::size_t vram_ka_bytes =
        rig.region.slot_stride * static_cast<std::size_t>(rig.region.slot_count);
    if (!ctx.check(hipMalloc(&vram_kernarg, vram_ka_bytes) == hipSuccess &&
                   hipMemset(vram_kernarg, 0, vram_ka_bytes) == hipSuccess,
                   "vram kernarg allocated")) {
        cleanup();
        return res;
    }

    const mcu::GpuMcuWorkerImage img_router = mcu::gpu_mcu_moe_router_image();
    const mcu::GpuMcuWorkerImage img_exl3 = mcu::gpu_mcu_exl3_grouped_image();
    const mcu::GpuMcuWorkerImage img_combine = mcu::gpu_mcu_moe_combine_image();

    const char* router_sym = rows <= 8u ? mcu::kGpuMcuMoeDecodePlan256Symbol
                                        : mcu::kGpuMcuMoeDecodePlan512Symbol;
    const uint32_t router_threads = rows <= 8u ? 256u : 512u;

    auto co_router = mcu::GpuMcuAqlCodeObject::load_memory(
        rig.queue, img_router.data, img_router.bytes, router_sym);
    auto co_gateup = mcu::GpuMcuAqlCodeObject::load_memory(
        rig.queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3GateUpSwigluR8Nt1Symbol);
    auto co_down = mcu::GpuMcuAqlCodeObject::load_memory(
        rig.queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3DownR8Nt1Symbol);
    auto co_combine = mcu::GpuMcuAqlCodeObject::load_memory(
        rig.queue, img_combine.data, img_combine.bytes, mcu::kGpuMcuMoeCombineVec8Symbol);
    if (!ctx.check(co_router.ok() && co_gateup.ok() && co_down.ok() && co_combine.ok(),
                   "all Qwen4 MoE EXL3 HSACO kernels resolved")) {
        cleanup();
        return res;
    }
    auto k_router = co_router.release();
    auto k_gateup = co_gateup.release();
    auto k_down = co_down.release();
    auto k_combine = co_combine.release();

    mcu::McuMoeDecodePlanArgs* d_router_args = nullptr;
    mcu::McuExl3GateUpSwigluArgs* d_gateup_args = nullptr;
    krn::Exl3GemmArgs* d_down_args = nullptr;
    mcu::McuMoeCombineVec8Args* d_combine_args = nullptr;
    mcu::McuPtrArg* d_ptr_args = nullptr;
    mcu::McuRuntimeNodeBinding* d_bindings = nullptr;
    mcu::McuMoEDynamicRule* d_rules = nullptr;

    auto cleanup_mcu = [&]() {
        (void)rig.close();
        auto f = [](auto*& p) { if (p != nullptr) { (void)hipFree(p); p = nullptr; } };
        f(vram_kernarg);
        f(d_router_args); f(d_gateup_args); f(d_down_args); f(d_combine_args);
        f(d_ptr_args); f(d_bindings); f(d_rules);
        (void)k_router.shutdown();
        (void)k_gateup.shutdown();
        (void)k_down.shutdown();
        (void)k_combine.shutdown();
    };

    if (!ctx.check(
            hipMalloc(reinterpret_cast<void**>(&d_router_args), sizeof(mcu::McuMoeDecodePlanArgs)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&d_gateup_args), sizeof(mcu::McuExl3GateUpSwigluArgs)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&d_down_args), sizeof(krn::Exl3GemmArgs)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&d_combine_args), sizeof(mcu::McuMoeCombineVec8Args)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&d_ptr_args), 4u * sizeof(mcu::McuPtrArg)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&d_bindings), (total_dispatches + 2u) * sizeof(mcu::McuRuntimeNodeBinding)) == hipSuccess &&
            hipMalloc(reinterpret_cast<void**>(&d_rules), layer_count * sizeof(mcu::McuMoEDynamicRule)) == hipSuccess,
            "mcu invocation buffers allocated")) {
        cleanup_mcu();
        cleanup();
        return res;
    }

    mcu::McuMoeDecodePlanArgs h_router_args{};
    h_router_args.logits = logits_dev;
    h_router_args.stride = kExperts;
    h_router_args.rows = rows;
    h_router_args.capacity = krn::moe_group_row_capacity(rows, kExperts, kTopK);
    h_router_args.plan = p_mcu;

    mcu::McuExl3GateUpSwigluArgs h_gateup_args{};
    h_gateup_args.gate = make_gate_args(gate_w, p_mcu);
    h_gateup_args.up = make_gate_args(up_w, p_mcu);
    h_gateup_args.act_output = act_mcu;
    h_gateup_args.act_row_stride = kInter;
    h_gateup_args.bf16_intermediate = 0u;

    const krn::Exl3GemmArgs h_down_args = make_down_args(down_w, p_mcu, act_mcu, down_mcu);

    mcu::McuMoeCombineVec8Args h_combine_args{};
    h_combine_args.output = out_mcu;
    h_combine_args.expert_output = down_mcu;
    h_combine_args.sel_weight = p_mcu.sel_weight;
    h_combine_args.slot_row_of = p_mcu.slot_row_of;
    h_combine_args.shared_output = shared_out_dev;
    h_combine_args.shared_gate_weight = shared_gate_dev;
    h_combine_args.rows = rows;
    h_combine_args.top_k = kTopK;
    h_combine_args.features = kHidden;
    h_combine_args.expert_row_stride = kHidden;
    h_combine_args.shared_row_stride = kHidden;
    h_combine_args.shared_gate_row_stride = 1u;
    h_combine_args.include_experts = 1u;
    h_combine_args.gate_sigmoid = 1u;
    h_combine_args.gate_bf16 = 0u;

    const mcu::McuPtrArg h_ptrs[4] = {
        mcu::McuPtrArg{reinterpret_cast<uint64_t>(d_router_args)},
        mcu::McuPtrArg{reinterpret_cast<uint64_t>(d_gateup_args)},
        mcu::McuPtrArg{reinterpret_cast<uint64_t>(d_down_args)},
        mcu::McuPtrArg{reinterpret_cast<uint64_t>(d_combine_args)},
    };

    (void)rig.host_to_device(d_router_args, &h_router_args, sizeof(h_router_args));
    (void)rig.host_to_device(d_gateup_args, &h_gateup_args, sizeof(h_gateup_args));
    (void)rig.host_to_device(d_down_args, &h_down_args, sizeof(h_down_args));
    (void)rig.host_to_device(d_combine_args, &h_combine_args, sizeof(h_combine_args));
    (void)rig.host_to_device(d_ptr_args, h_ptrs, sizeof(h_ptrs));

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<mcu::McuKernargSourceDesc> sources;
    std::vector<mcu::McuRuntimeNodeBinding> h_bindings(total_dispatches + 2u);
    std::vector<mcu::McuMoEDynamicRule> h_rules(layer_count);

    const uint32_t gateup_grid_x = kInter / krn::kExl3W16A16OutBlock;
    const uint32_t down_grid_x = kHidden / krn::kExl3W16A16OutBlock;
    const uint32_t combine_grid_y = (kHidden + 2047u) / 2048u;

    for (uint32_t l = 0; l < layer_count; ++l) {
        const uint32_t pc0 = l * nodes_per_layer;
        const uint32_t pc1 = pc0 + 1u;
        const uint32_t pc2 = pc0 + 2u;
        const uint32_t pc3 = pc0 + 3u;

        mcu::McuPlanNode n0{};
        n0.variant_id = 0u;
        n0.completion_slot = 0u;
        n0.input_slot = static_cast<uint16_t>(l);
        n0.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeSyncChain;
        n0.next = static_cast<uint16_t>(pc1);
        nodes.push_back(n0);
        sources.push_back(mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptr_args + 0), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared});
        h_bindings[pc0].enabled = 1u;
        h_bindings[pc0].variant_id = 0u;

        mcu::McuPlanNode n1{};
        n1.variant_id = 1u;
        n1.completion_slot = 0u;
        n1.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        n1.next = static_cast<uint16_t>(pc2);
        nodes.push_back(n1);
        sources.push_back(mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptr_args + 1), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared});
        h_bindings[pc1].enabled = 1u;
        h_bindings[pc1].variant_id = 1u;
        h_bindings[pc1].workgroup_count_x = gateup_grid_x;
        h_bindings[pc1].workgroup_count_y = 1u;
        h_bindings[pc1].workgroup_count_z = 1u;

        mcu::McuPlanNode n2{};
        n2.variant_id = 2u;
        n2.completion_slot = 0u;
        n2.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        n2.next = static_cast<uint16_t>(pc3);
        nodes.push_back(n2);
        sources.push_back(mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptr_args + 2), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared});
        h_bindings[pc2].enabled = 1u;
        h_bindings[pc2].variant_id = 2u;
        h_bindings[pc2].workgroup_count_x = down_grid_x;
        h_bindings[pc2].workgroup_count_y = 1u;
        h_bindings[pc2].workgroup_count_z = 1u;

        mcu::McuPlanNode n3{};
        n3.variant_id = 3u;
        n3.completion_slot = 0u;
        n3.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        n3.next = static_cast<uint16_t>(pc3 + 1u);
        nodes.push_back(n3);
        sources.push_back(mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptr_args + 3), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared});
        h_bindings[pc3].enabled = 1u;
        h_bindings[pc3].variant_id = 3u;

        h_rules[l].hit_count_ptr = p_mcu.hit_count;
        h_rules[l].hit_rows_ptr = p_mcu.hit_rows;
        h_rules[l].group_capacity = scratch.group_capacity;
        h_rules[l].dense_row_threshold = 4u;
        h_rules[l].target_count = 2u;
        h_rules[l].target_pc[0] = pc1;
        h_rules[l].target_pc[1] = pc2;
    }

    const uint32_t pc_marker = layer_count * nodes_per_layer;
    mcu::McuPlanNode n_marker{};
    n_marker.variant_id = 4u;
    n_marker.completion_slot = 0u;
    n_marker.value = 1u;
    n_marker.element_count = 1u;
    n_marker.input_slot = mcu::kMcuNoInput;
    n_marker.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
    n_marker.next = static_cast<uint16_t>(pc_marker + 1u);
    nodes.push_back(n_marker);
    sources.push_back(mcu::McuKernargSourceDesc{
        0ull, static_cast<uint32_t>(sizeof(mcu::GpuMcuFsmWorkerArgs)),
        mcu::kMcuKernargSourceSupervisorProbe});
    h_bindings[pc_marker].enabled = 1u;
    h_bindings[pc_marker].variant_id = 4u;

    mcu::McuPlanNode n_wait{};
    n_wait.completion_slot = 0u;
    n_wait.flags = mcu::kMcuNodeWait;
    n_wait.next = static_cast<uint16_t>(pc_marker + 2u);
    nodes.push_back(n_wait);
    sources.push_back(mcu::McuKernargSourceDesc{});
    h_bindings[pc_marker + 1u].enabled = 1u;

    mcu::McuPlanNode n_end{};
    n_end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(n_end);
    sources.push_back(mcu::McuKernargSourceDesc{});
    h_bindings[pc_marker + 2u].enabled = 1u;

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_kernel_variant(0u, k_router.metadata(), 0u, router_threads, 1u,
                                 mcu::kMcuAgentAqlPolicy),
        mcu::make_kernel_variant(1u, k_gateup.metadata(), 0u, 512u, gateup_grid_x,
                                 mcu::kMcuAgentAqlPolicy, mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
        mcu::make_kernel_variant(2u, k_down.metadata(), 0u, 256u, down_grid_x,
                                 mcu::kMcuAgentAqlPolicy, mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
        mcu::make_kernel_variant(3u, k_combine.metadata(), 0u, 256u, rows,
                                 mcu::kMcuAgentAqlPolicy, mcu::AqlHiddenArgsPolicy::IfFits,
                                 combine_grid_y, 1u),
        mcu::make_probe_variant(4u, rig.chained_meta, 64u, 1u),
    };

    if (!ctx.check(rig.upload_plan(nodes, vars, &sources), "qwen4 moe plan uploaded")) {
        cleanup_mcu();
        cleanup();
        return res;
    }
    (void)rig.host_to_device(d_bindings, h_bindings.data(),
                             h_bindings.size() * sizeof(mcu::McuRuntimeNodeBinding));
    (void)rig.host_to_device(d_rules, h_rules.data(),
                             h_rules.size() * sizeof(mcu::McuMoEDynamicRule));

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.prepared_enabled = 1u;
    cfg.template_source = 1u;
    cfg.lds_budget_bytes = 4096u;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = rig.chain_counter;
    cfg.chain_max_rows = 32u;
    cfg.active_rows = rows;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::per_packet);
    cfg.doorbell_batch = 1u;
    cfg.queue_ahead_depth = 32u;
    cfg.runtime_node_bindings = d_bindings;
    cfg.runtime_node_binding_count = static_cast<uint32_t>(h_bindings.size());
    cfg.moe_rules = d_rules;
    cfg.moe_rule_count = static_cast<uint32_t>(h_rules.size());
    auto full_cfg = rig.make_config(cfg);
    full_cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg);
    auto fsm_res = mcu::GpuMcuFsm::create(0, rig.partition.control_stream());
    if (!ctx.check(fsm_res.ok(), "qwen4 moe mcu fsm created")) {
        cleanup_mcu();
        cleanup();
        return res;
    }
    rig.fsm = fsm_res.release();
    if (!ctx.check(rig.fsm.configure(full_cfg).ok() && rig.fsm.start().ok(),
                   "qwen4 moe mcu fsm started")) {
        cleanup_mcu();
        cleanup();
        return res;
    }

    const uint32_t warmup = benchmark_40_layers ? 2u : 0u;
    const uint32_t repeats = benchmark_40_layers ? 5u : 1u;
    std::vector<double> mcu_ms;
    uint64_t sync_ticks_before = 0ull;
    for (uint32_t r = 1u; r <= warmup + repeats; ++r) {
        if (r == warmup + 1u) sync_ticks_before = rig.fsm.sync_wait_ticks();
        if (!ctx.check(rig.fsm.request_run().ok(), "mcu run requested") ||
            !ctx.check(rig.fsm.wait_plans(r, 30000u).ok(), "mcu run completed")) {
            cleanup_mcu();
            cleanup();
            return res;
        }
        if (r > warmup) {
            const uint64_t ticks = rig.fsm.region_end_ts() - rig.fsm.region_start_ts();
            mcu_ms.push_back(mcu::gpu_wall_clock_ticks_to_ms(ticks, clock_khz));
        }
    }
    const uint64_t sync_ticks_delta = rig.fsm.sync_wait_ticks() - sync_ticks_before;
    ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "mcu zero fault");
    ctx.check(rig.drain_queue(10000u), "mcu queue drained");

    if (benchmark_40_layers && !mcu_ms.empty()) {
        std::sort(mcu_ms.begin(), mcu_ms.end());
        res.mcu_40layer_ms = mcu_ms[mcu_ms.size() / 2u];
        res.mcu_sync_us_per_layer =
            mcu::gpu_wall_clock_ticks_to_us(sync_ticks_delta, clock_khz) /
            static_cast<double>(repeats * layer_count);
    }

    const uint64_t expected_blocks_per_layer =
        1ull +
        static_cast<uint64_t>(gateup_grid_x) * observed_hits +
        static_cast<uint64_t>(down_grid_x) * observed_hits +
        static_cast<uint64_t>(rows) * combine_grid_y;
    const uint64_t expected_total_blocks =
        (expected_blocks_per_layer * layer_count + 1ull) * (warmup + repeats);
    const uint64_t actual_blocks = rig.read_chain_counter();
    ctx.check(actual_blocks == expected_total_blocks,
              "executed workgroups equal exact dynamic *hit_count (zero empty blocks)");

    std::vector<bf16_t> got_hip(hidden_elems);
    std::vector<bf16_t> got_mcu(hidden_elems);
    (void)rig.device_to_host(got_hip.data(), out_hip, hidden_elems * sizeof(bf16_t));
    (void)rig.device_to_host(got_mcu.data(), out_mcu, hidden_elems * sizeof(bf16_t));

    std::size_t bit_mismatches = 0;
    double max_abs = 0.0;
    bool non_zero_found = false;
    for (std::size_t i = 0; i < hidden_elems; ++i) {
        if (got_hip[i].data != 0u) non_zero_found = true;
        if (got_hip[i].data != got_mcu[i].data) {
            ++bit_mismatches;
            const double d = std::fabs(
                static_cast<double>(shelf_test::bf16_to_f32(got_hip[i].data)) -
                static_cast<double>(shelf_test::bf16_to_f32(got_mcu[i].data)));
            if (d > max_abs) max_abs = d;
        }
    }
    ctx.check(non_zero_found, "MoE output is non-trivial");
    ctx.check(bit_mismatches == 0u, "GPU-MCU MoE EXL3 output bit-exact match with HIP (max_abs == 0)");

    const uint64_t static_gemm_blocks =
        static_cast<uint64_t>(gateup_grid_x + down_grid_x) * scratch.group_capacity;
    const uint64_t dynamic_gemm_blocks =
        static_cast<uint64_t>(gateup_grid_x + down_grid_x) * observed_hits;
    const double block_reduction_pct =
        static_gemm_blocks != 0u
            ? (1.0 - static_cast<double>(dynamic_gemm_blocks) / static_cast<double>(static_gemm_blocks)) * 100.0
            : 0.0;

    std::printf(
        "Qwen4-35B-A3B EXL3-INT8 MoE B=%2u: hits=%3u/%3u (empty_blocks -%.1f%%) bit_mismatch=%zu max_abs=%.6g",
        rows, observed_hits, scratch.group_capacity, block_reduction_pct, bit_mismatches, max_abs);
    if (benchmark_40_layers) {
        std::printf(" | 40-layer HIP=%.3f ms vs MCU=%.3f ms (delta=%.2f%%, sync=%.2f us/layer)",
                    res.hip_40layer_ms, res.mcu_40layer_ms,
                    (res.hip_40layer_ms - res.mcu_40layer_ms) / res.hip_40layer_ms * 100.0,
                    res.mcu_sync_us_per_layer);
    }
    std::printf("\n");

    res.ok = (bit_mismatches == 0u) && (actual_blocks == expected_total_blocks);
    cleanup_mcu();
    cleanup();
    return res;
}

}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL: hipSetDevice\n");
        return 1;
    }

    shelf_test::TestContext ctx;
    auto rate = mcu::gpu_wall_clock_rate_khz(0);
    if (!ctx.check(rate.ok(), "wall clock rate queried")) {
        return ctx.finish("test_gpu_mcu_qwen4_moe_exl3_layer");
    }

    Exl3WeightBuf gate_w;
    Exl3WeightBuf up_w;
    Exl3WeightBuf down_w;
    if (!ctx.check(gate_w.alloc_and_fill(kExperts, kInter, kHidden, 0x101u) &&
                   up_w.alloc_and_fill(kExperts, kInter, kHidden, 0x202u) &&
                   down_w.alloc_and_fill(kExperts, kHidden, kInter, 0x303u),
                   "Qwen4-35B-A3B EXL3-INT8 4bpw weights allocated")) {
        gate_w.release();
        up_w.release();
        down_w.release();
        return ctx.finish("test_gpu_mcu_qwen4_moe_exl3_layer");
    }

    (void)run_batch_case(ctx, gate_w, up_w, down_w, 1u, rate.value(), true);
    (void)run_batch_case(ctx, gate_w, up_w, down_w, 4u, rate.value(), true);
    (void)run_batch_case(ctx, gate_w, up_w, down_w, 16u, rate.value(), true);

    gate_w.release();
    up_w.release();
    down_w.release();
    return ctx.finish("test_gpu_mcu_qwen4_moe_exl3_layer");
}
