#include "shelf/models/qwen4/model/mcu_tp_p2p.h"

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.h>
#include <shelf/runtime/tp/tp_transports.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace p2p = shelf::runtime::gpu_mcu;
namespace rt = shelf::runtime;
namespace q4 = shelf::qwen4;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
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

void test_default_off_invariance() {
    const char* prev = std::getenv("SHELF_MCU_TP_P2P");
    std::string saved = prev != nullptr ? std::string(prev) : std::string();
    const bool had_prev = prev != nullptr;

    unsetenv("SHELF_MCU_TP_P2P");
    check(!q4::mcu_tp_p2p_enabled(), "default OFF when SHELF_MCU_TP_P2P unset");
    check(!p2p::mcu_p2p_tp2_opt_in_enabled(), "runtime opt-in OFF when unset");

    setenv("SHELF_MCU_TP_P2P", "0", 1);
    check(!q4::mcu_tp_p2p_enabled(), "OFF when SHELF_MCU_TP_P2P=0");

    setenv("SHELF_MCU_TP_P2P", "1", 1);
    check(q4::mcu_tp_p2p_enabled(), "ON when SHELF_MCU_TP_P2P=1");

    if (had_prev) {
        setenv("SHELF_MCU_TP_P2P", saved.c_str(), 1);
    } else {
        unsetenv("SHELF_MCU_TP_P2P");
    }
}

struct FusedParityRankBufs {
    int dev = -1;
    uint16_t* own = nullptr;
    uint16_t* raw = nullptr;
    uint16_t* inj = nullptr;
    uint16_t* out = nullptr;
    uint16_t* norm_w = nullptr;
    uint16_t* norm_out = nullptr;
    uint16_t* moe_exp = nullptr;
    float* moe_sel_w = nullptr;
    int32_t* moe_slot_row = nullptr;
    uint16_t* moe_shared = nullptr;
    float* moe_shared_gate = nullptr;

    void release() noexcept {
        if (dev < 0) return;
        auto scope = shelf::gpu::ScopedDevice::create(dev);
        if (scope.ok()) {
            auto f = [](auto*& p) {
                if (p != nullptr) {
                    shelf::gpu::discard_cleanup_result(hipFree(p));
                    p = nullptr;
                }
            };
            f(own); f(raw); f(inj); f(out); f(norm_w); f(norm_out);
            f(moe_exp); f(moe_sel_w); f(moe_slot_row); f(moe_shared); f(moe_shared_gate);
        }
        dev = -1;
    }

    ~FusedParityRankBufs() noexcept { release(); }
};

void test_qwen4_fused_tp2_parity(const std::vector<int>& devices) {
    constexpr uint32_t kH = q4::kQwen4Tp2Hidden;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kTopK = 8u;

    auto t_res = rt::create_tp_transport(devices);
    check(t_res.ok(), "create_tp_transport for qwen4 parity");
    if (!t_res.ok()) return;
    auto transport = t_res.release().transport;
    check(transport->verify().ok(), "transport verify");
    check(transport->reserve(p2p::kMcuP2pMaxSlotBytes).ok(), "transport reserve");

    hipStream_t streams[2]{};
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking) == hipSuccess,
              "create stream");
    }

    const rt::TpCombineFusion modes[] = {
        rt::TpCombineFusion::None,
        rt::TpCombineFusion::ResidualAdd,
        rt::TpCombineFusion::HyperApply,
        rt::TpCombineFusion::HyperApplyRmsNorm,
    };

    for (uint32_t rows : {1u, 4u, 5u}) {
        for (rt::TpCombineFusion fusion : modes) {
            for (bool with_moe : {false, true}) {
                const uint32_t width = (fusion == rt::TpCombineFusion::HyperApply ||
                                        fusion == rt::TpCombineFusion::HyperApplyRmsNorm)
                    ? (kHc * kH)
                    : kH;
                FusedParityRankBufs b[2];
                std::vector<uint16_t> h_own[2], h_raw, h_inj, h_nw, h_exp[2], h_shared[2];
                std::vector<float> h_sel_w, h_sg;
                std::vector<int32_t> h_slot_row;

                h_raw.resize(rows * width);
                h_inj.resize(rows * kHc);
                h_nw.resize(kHc * kH);
                h_sel_w.resize(rows * kTopK);
                h_slot_row.resize(rows * kTopK);
                h_sg.resize(rows);

                for (size_t i = 0; i < h_raw.size(); ++i)
                    h_raw[i] = f32_to_bf16(0.25f * std::sin(static_cast<float>(i) * 0.013f));
                for (size_t i = 0; i < h_inj.size(); ++i)
                    h_inj[i] = f32_to_bf16(0.5f + 0.125f * static_cast<float>(i % 4u));
                for (size_t i = 0; i < h_nw.size(); ++i)
                    h_nw[i] = f32_to_bf16(0.8f + 0.05f * static_cast<float>(i % 7u));
                for (uint32_t row = 0u; row < rows; ++row) {
                    h_sg[row] = 0.25f * static_cast<float>(row + 1u);
                    for (uint32_t k = 0u; k < kTopK; ++k) {
                        h_sel_w[row * kTopK + k] = 0.125f + 0.01f * static_cast<float>(k);
                        h_slot_row[row * kTopK + k] = static_cast<int32_t>(row * kTopK + (k * 5u + 3u) % kTopK);
                    }
                }

                for (uint32_t r = 0u; r < 2u; ++r) {
                    b[r].dev = devices[r];
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    h_own[r].resize(rows * kH);
                    h_exp[r].resize(rows * kTopK * kH);
                    h_shared[r].resize(rows * kH);
                    for (size_t i = 0; i < h_own[r].size(); ++i)
                        h_own[r][i] = f32_to_bf16((r == 0u ? 0.3f : -0.15f) +
                                                  0.05f * std::cos(static_cast<float>(i + r * 11u) * 0.02f));
                    for (size_t i = 0; i < h_exp[r].size(); ++i)
                        h_exp[r][i] = f32_to_bf16((r == 0u ? 0.2f : 0.1f) *
                                                  std::sin(static_cast<float>(i + r * 5u) * 0.017f));
                    for (size_t i = 0; i < h_shared[r].size(); ++i)
                        h_shared[r][i] = f32_to_bf16((r == 0u ? 0.4f : -0.2f) *
                                                     std::cos(static_cast<float>(i + r * 3u) * 0.019f));

                    check(hipMalloc(&b[r].own, h_own[r].size() * 2u) == hipSuccess, "alloc own");
                    check(hipMalloc(&b[r].raw, h_raw.size() * 2u) == hipSuccess, "alloc raw");
                    check(hipMalloc(&b[r].inj, h_inj.size() * 2u) == hipSuccess, "alloc inj");
                    check(hipMalloc(&b[r].out, rows * width * 2u) == hipSuccess, "alloc out");
                    check(hipMalloc(&b[r].norm_w, h_nw.size() * 2u) == hipSuccess, "alloc nw");
                    check(hipMalloc(&b[r].norm_out, rows * kHc * kH * 2u) == hipSuccess, "alloc nout");
                    check(hipMalloc(&b[r].moe_exp, h_exp[r].size() * 2u) == hipSuccess, "alloc exp");
                    check(hipMalloc(&b[r].moe_sel_w, h_sel_w.size() * 4u) == hipSuccess, "alloc sw");
                    check(hipMalloc(&b[r].moe_slot_row, h_slot_row.size() * 4u) == hipSuccess, "alloc sr");
                    check(hipMalloc(&b[r].moe_shared, h_shared[r].size() * 2u) == hipSuccess, "alloc sh");
                    check(hipMalloc(&b[r].moe_shared_gate, h_sg.size() * 4u) == hipSuccess, "alloc sg");

                    (void)hipMemcpy(b[r].raw, h_raw.data(), h_raw.size() * 2u, hipMemcpyHostToDevice);
                    (void)hipMemcpy(b[r].inj, h_inj.data(), h_inj.size() * 2u, hipMemcpyHostToDevice);
                    (void)hipMemcpy(b[r].norm_w, h_nw.data(), h_nw.size() * 2u, hipMemcpyHostToDevice);
                    (void)hipMemcpy(b[r].moe_exp, h_exp[r].data(), h_exp[r].size() * 2u, hipMemcpyHostToDevice);
                    (void)hipMemcpy(b[r].moe_sel_w, h_sel_w.data(), h_sel_w.size() * 4u, hipMemcpyHostToDevice);
                    (void)hipMemcpy(b[r].moe_slot_row, h_slot_row.data(), h_slot_row.size() * 4u, hipMemcpyHostToDevice);
                    (void)hipMemcpy(b[r].moe_shared, h_shared[r].data(), h_shared[r].size() * 2u, hipMemcpyHostToDevice);
                    (void)hipMemcpy(b[r].moe_shared_gate, h_sg.data(), h_sg.size() * 4u, hipMemcpyHostToDevice);
                }

                auto run_mode = [&](bool use_mcu, std::vector<uint16_t>& out0,
                                    std::vector<uint16_t>& norm0) {
                    if (use_mcu) {
                        setenv("SHELF_MCU_TP_P2P", "1", 1);
                    } else {
                        setenv("SHELF_MCU_TP_P2P", "0", 1);
                    }
                    rt::TpSumTarget targets[2]{};
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                        (void)hipMemcpy(b[r].own, h_own[r].data(), h_own[r].size() * 2u, hipMemcpyHostToDevice);
                        (void)hipMemset(b[r].out, 0, rows * width * 2u);
                        (void)hipMemset(b[r].norm_out, 0, rows * kHc * kH * 2u);
                        (void)hipDeviceSynchronize();

                        targets[r].ptr = b[r].own;
                        targets[r].rows = rows;
                        targets[r].row_stride = kH;
                        targets[r].feature_count = kH;
                        targets[r].dtype = rt::ValueDType::BF16;
                        targets[r].fusion = fusion;
                        targets[r].residual = b[r].raw;
                        targets[r].injection = b[r].inj;
                        targets[r].fusion_output = b[r].out;
                        targets[r].residual_row_stride = width;
                        targets[r].injection_row_stride = kHc;
                        targets[r].output_row_stride = width;
                        targets[r].hidden = kH;
                        targets[r].hc = kHc;
                        targets[r].norm_weight = b[r].norm_w;
                        targets[r].norm_output = b[r].norm_out;
                        targets[r].norm_output_row_stride = kHc * kH;
                        targets[r].norm_eps = 1e-6f;
                        if (with_moe) {
                            targets[r].moe_combine.active = true;
                            targets[r].moe_combine.include_experts = true;
                            targets[r].moe_combine.gate_sigmoid = true;
                            targets[r].moe_combine.gate_bf16 = false;
                            targets[r].moe_combine.expert_output = b[r].moe_exp;
                            targets[r].moe_combine.sel_weight = b[r].moe_sel_w;
                            targets[r].moe_combine.slot_row_of = b[r].moe_slot_row;
                            targets[r].moe_combine.shared_output = b[r].moe_shared;
                            targets[r].moe_combine.shared_gate_weight = b[r].moe_shared_gate;
                            targets[r].moe_combine.top_k = kTopK;
                            targets[r].moe_combine.expert_rows = rows * kTopK;
                            targets[r].moe_combine.expert_row_stride = kH;
                            targets[r].moe_combine.shared_row_stride = kH;
                            targets[r].moe_combine.shared_gate_row_stride = 1u;
                        }
                    }

                    bool ok0 = false, ok1 = false;
                    std::thread th0([&]() {
                        auto r0 = transport->try_direct_sum(0, targets[0], streams[0], false);
                        ok0 = r0.ok() && r0.value();
                    });
                    std::thread th1([&]() {
                        auto r1 = transport->try_direct_sum(1, targets[1], streams[1], false);
                        ok1 = r1.ok() && r1.value();
                    });
                    th0.join();
                    th1.join();
                    check(ok0 && ok1, "try_direct_sum ok mcu=" + std::to_string(use_mcu));

                    for (uint32_t r = 0u; r < 2u; ++r) {
                        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                        check(hipStreamSynchronize(streams[r]) == hipSuccess, "sync fused parity");
                    }

                    auto scope = shelf::gpu::ScopedDevice::create(devices[0]);
                    if (fusion == rt::TpCombineFusion::None) {
                        out0.resize(rows * kH);
                        (void)hipMemcpy(out0.data(), b[0].own, out0.size() * 2u, hipMemcpyDeviceToHost);
                    } else {
                        out0.resize(rows * width);
                        (void)hipMemcpy(out0.data(), b[0].out, out0.size() * 2u, hipMemcpyDeviceToHost);
                    }
                    if (fusion == rt::TpCombineFusion::HyperApplyRmsNorm) {
                        norm0.resize(rows * kHc * kH);
                        (void)hipMemcpy(norm0.data(), b[0].norm_out, norm0.size() * 2u, hipMemcpyDeviceToHost);
                    }
                };

                std::vector<uint16_t> ref_out, mcu_out, ref_norm, mcu_norm;
                run_mode(false, ref_out, ref_norm);
                run_mode(true, mcu_out, mcu_norm);

                float max_out_diff = 0.0f;
                for (size_t i = 0; i < ref_out.size(); ++i) {
                    max_out_diff = std::max(max_out_diff,
                                            std::fabs(bf16_to_f32(ref_out[i]) - bf16_to_f32(mcu_out[i])));
                }
                float max_norm_diff = 0.0f;
                for (size_t i = 0; i < ref_norm.size(); ++i) {
                    max_norm_diff = std::max(max_norm_diff,
                                             std::fabs(bf16_to_f32(ref_norm[i]) - bf16_to_f32(mcu_norm[i])));
                }
                const std::string tag = "M=" + std::to_string(rows) +
                                        " mode=" + std::to_string(static_cast<int>(fusion)) +
                                        " moe=" + std::to_string(with_moe ? 1 : 0);
                check(ref_out == mcu_out && ref_norm == mcu_norm, tag + " bitwise parity");
                check(max_out_diff <= 1e-4f, tag + " max_out_diff=" + std::to_string(max_out_diff));
                check(max_norm_diff <= 1e-4f, tag + " max_norm_diff=" + std::to_string(max_norm_diff));
            }
        }
    }

    unsetenv("SHELF_MCU_TP_P2P");
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        (void)hipStreamDestroy(streams[r]);
    }
    (void)transport->shutdown();
}

void test_fused_watchdog_abort(const std::vector<int>& devices) {
    auto scope = shelf::gpu::ScopedDevice::create(devices[0]);
    check(scope.ok(), "watchdog set device 0");
    void* inbox = nullptr;
    uint32_t* flags = nullptr;
    uint32_t* seq = nullptr;
    uint32_t* aborted = nullptr;
    uint16_t* own = nullptr;
    const std::size_t inbox_bytes = 4ull * 2ull * 4ull * 512ull * 16ull;
    const std::size_t flags_bytes = 4ull * 4ull * 2ull * 16ull * sizeof(uint32_t);
    check(hipExtMallocWithFlags(&inbox, inbox_bytes, hipDeviceMallocFinegrained) == hipSuccess, "wd inbox");
    check(hipExtMallocWithFlags(reinterpret_cast<void**>(&flags), flags_bytes, hipDeviceMallocFinegrained) == hipSuccess, "wd flags");
    check(hipExtMallocWithFlags(reinterpret_cast<void**>(&seq), 4u * sizeof(uint32_t), hipDeviceMallocFinegrained) == hipSuccess, "wd seq");
    check(hipExtMallocWithFlags(reinterpret_cast<void**>(&aborted), sizeof(uint32_t), hipDeviceMallocFinegrained) == hipSuccess, "wd aborted");
    check(hipMalloc(&own, q4::kQwen4Tp2Hidden * sizeof(uint16_t)) == hipSuccess, "wd own");
    (void)hipMemset(inbox, 0, inbox_bytes);
    (void)hipMemset(flags, 0, flags_bytes);
    (void)hipMemset(seq, 0, 4u * sizeof(uint32_t));
    (void)hipMemset(aborted, 0, sizeof(uint32_t));
    (void)hipMemset(own, 0, q4::kQwen4Tp2Hidden * sizeof(uint16_t));
    (void)hipDeviceSynchronize();

    p2p::McuP2pTp2FusedArgs args{};
    args.self_rank = 0u;
    args.mode = static_cast<uint32_t>(p2p::McuP2pFusionMode::Plain);
    args.rows = 1u;
    args.hidden = q4::kQwen4Tp2Hidden;
    args.own_stride = q4::kQwen4Tp2Hidden;
    args.inbox_slot_stride_u4 = 2u * 4u * 512u;
    args.inbox_rank_stride_u4 = 4u * 512u;
    args.inbox_row_stride_u4 = 512u;
    args.timeout_poll_limit = 4096u;
    args.my_inbox = inbox;
    args.peer_inbox = inbox;
    args.my_flags = flags;
    args.peer_flags = flags;
    args.my_seq = seq;
    args.aborted = aborted;
    args.own = own;
    args.plain_out = own;

    auto invalid = args;
    invalid.plain_out = nullptr;
    check(!p2p::launch_mcu_p2p_tp2_fused_bf16(invalid, nullptr).ok(), "reject missing output");
    invalid = args;
    invalid.has_moe_combine = 1u;
    invalid.moe_top_k = 17u;
    check(!p2p::launch_mcu_p2p_tp2_fused_bf16(invalid, nullptr).ok(), "reject top_k overflow");
    invalid = args;
    invalid.aborted = nullptr;
    check(!p2p::launch_mcu_p2p_tp2_fused_bf16(invalid, nullptr).ok(), "require abort word");

    const auto t0 = std::chrono::steady_clock::now();
    check(p2p::launch_mcu_p2p_tp2_fused_bf16(args, nullptr).ok(), "wd launch fused");
    check(hipDeviceSynchronize() == hipSuccess, "wd sync fused");
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    uint32_t h_aborted = 0u;
    (void)hipMemcpy(&h_aborted, aborted, sizeof(uint32_t), hipMemcpyDeviceToHost);
    check(h_aborted == 1u, "fused watchdog set aborted=1");
    check(ms < 2000.0, "fused watchdog exited in finite time: " + std::to_string(ms) + " ms");

    (void)hipFree(inbox);
    (void)hipFree(flags);
    (void)hipFree(seq);
    (void)hipFree(aborted);
    (void)hipFree(own);
}

}

int main(int argc, char** argv) {
    std::string dump_plan_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-plan-json") == 0 && i + 1 < argc) {
            dump_plan_path = argv[++i];
        }
    }

    test_default_off_invariance();

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 2) {
        std::printf("SKIP: test_gpu_mcu_p2p_tp2_qwen4_gpu requires >= 2 GPUs (found %d)\n", count);
        return g_fail == 0 ? 77 : 1;
    }

    const std::vector<int> devices = {0, 1};
    q4::McuTpP2pChainConfig bad{};
    bad.hidden = UINT32_MAX - 7u;
    check(!q4::run_qwen4_tp2_mcu_overlap_chain(devices, bad).ok(), "reject oversized hidden");
    test_qwen4_fused_tp2_parity(devices);
    test_fused_watchdog_abort(devices);

    q4::McuTpP2pChainConfig cfg_m1{};
    cfg_m1.rows = 1u;
    cfg_m1.rounds = q4::kQwen4Tp2TotalBarriers;
    cfg_m1.overlap_enabled = true;
    auto m1 = q4::run_qwen4_tp2_mcu_overlap_chain(devices, cfg_m1);
    check(m1.ok(), "run_qwen4_tp2_mcu_overlap_chain M=1 80 rounds");
    if (m1.ok()) {
        check(m1.value().rounds_completed[0] == q4::kQwen4Tp2TotalBarriers &&
                  m1.value().rounds_completed[1] == q4::kQwen4Tp2TotalBarriers,
              "M=1 completed 80 rounds");
        check(m1.value().max_abs_diff_rank0_vs_ref == 0.0f &&
                  m1.value().max_abs_diff_rank1_vs_ref == 0.0f,
              "M=1 zero diff vs ref and peer");
        std::printf("Qwen4-35B TP=2 40-layer (80 AR) MCU Overlap M=1: %.1f us (%.2f us/AR)\n",
                    m1.value().wall_us, m1.value().per_round_us);
        if (!dump_plan_path.empty()) {
            std::ofstream ofs(dump_plan_path);
            check(ofs.good(), "write qwen4 plan json");
            ofs << m1.value().plan_json_rank0;
            ofs.close();
        }
    }

    q4::McuTpP2pChainConfig cfg_m4 = cfg_m1;
    cfg_m4.rows = 4u;
    auto m4 = q4::run_qwen4_tp2_mcu_overlap_chain(devices, cfg_m4);
    check(m4.ok(), "run_qwen4_tp2_mcu_overlap_chain M=4 80 rounds");
    if (m4.ok()) {
        check(m4.value().rounds_completed[0] == q4::kQwen4Tp2TotalBarriers &&
                  m4.value().rounds_completed[1] == q4::kQwen4Tp2TotalBarriers,
              "M=4 completed 80 rounds");
        check(m4.value().max_abs_diff_rank0_vs_ref == 0.0f &&
                  m4.value().max_abs_diff_rank1_vs_ref == 0.0f,
              "M=4 zero diff vs ref and peer");
        std::printf("Qwen4-35B TP=2 40-layer (80 AR) MCU Overlap M=4: %.1f us (%.2f us/AR)\n",
                    m4.value().wall_us, m4.value().per_round_us);
    }

    std::printf("test_gpu_mcu_p2p_tp2_qwen4_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
