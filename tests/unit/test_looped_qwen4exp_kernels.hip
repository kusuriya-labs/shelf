#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/arch/looped_qwen/looped_qwen.h>
#include <shelf/models/qwen4/exp/looped_adapter.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include "support/temp_dir.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

bool hip_ok(hipError_t err, const char* what) {
    if (err == hipSuccess) return true;
    std::printf("FAIL HIP %s: %s\n", what, hipGetErrorString(err));
    ++g_failures;
    return false;
}

float bf16_to_f32(shelf::bf16_t v) {
    uint32_t bits = static_cast<uint32_t>(v.data) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

shelf::bf16_t f32_to_bf16(float f) {
    return shelf::bf16_t{shelf::f32_to_bf16_rne(f)};
}

template <typename T>
T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    if (!hip_ok(hipMalloc(&d, h.size() * sizeof(T)), "hipMalloc")) return nullptr;
    if (!hip_ok(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "upload")) {
        (void)hipFree(d);
        return nullptr;
    }
    return d;
}

void run_grouped_ws_entry_and_mixer_case(uint32_t rows) {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kSubHidden = 2560u;
    constexpr uint32_t kHidden = kHc * kSubHidden;  // 10240
    constexpr uint32_t kRank = 128u;
    constexpr float kEps = 1.0e-6f;

    std::mt19937 rng(100u + rows);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    std::vector<shelf::bf16_t> mp_h(rows * kHidden);
    std::vector<shelf::bf16_t> an_h(rows * kHidden);
    std::vector<shelf::bf16_t> x_h(rows * kHidden);
    for (auto& v : mp_h) v = f32_to_bf16(dist(rng));
    for (auto& v : an_h) v = f32_to_bf16(dist(rng));
    for (auto& v : x_h) v = f32_to_bf16(dist(rng));

    std::vector<float> ns_h(kHidden), na_h(kHidden), gs_h(kHidden), gm_h(kHidden);
    std::vector<float> mn_h(kHidden), g_h(kHidden), dk_h(kHidden);
    for (uint32_t i = 0u; i < kHidden; ++i) {
        ns_h[i] = 1.0f + 0.05f * dist(rng);
        na_h[i] = 1.0f + 0.05f * dist(rng);
        gs_h[i] = std::tanh(dist(rng));
        gm_h[i] = 0.15f * dist(rng);
        mn_h[i] = 1.0f + 0.05f * dist(rng);
        g_h[i] = 0.15f * dist(rng);
        dk_h[i] = 0.08f * dist(rng);
    }

    std::vector<float> ea_h(kRank * 2u * kHidden);
    std::vector<float> eb_h(kHidden * kRank);
    std::vector<float> ma_h(kRank * kHidden);
    std::vector<float> mb_h(kHidden * kRank);
    for (auto& v : ea_h) v = 0.02f * dist(rng);
    for (auto& v : eb_h) v = 0.02f * dist(rng);
    for (auto& v : ma_h) v = 0.02f * dist(rng);
    for (auto& v : mb_h) v = 0.02f * dist(rng);

    const uint32_t scratch_floats = 128u * 1024u;
    std::vector<float> scratch_h(scratch_floats, 0.0f);

    auto* d_mp = dev_upload(mp_h);
    auto* d_an = dev_upload(an_h);
    auto* d_x = dev_upload(x_h);
    auto* d_ns = dev_upload(ns_h);
    auto* d_na = dev_upload(na_h);
    auto* d_gs = dev_upload(gs_h);
    auto* d_gm = dev_upload(gm_h);
    auto* d_mn = dev_upload(mn_h);
    auto* d_ge = dev_upload(g_h);
    auto* d_dk = dev_upload(dk_h);
    auto* d_ea = dev_upload(ea_h);
    auto* d_eb = dev_upload(eb_h);
    auto* d_ma = dev_upload(ma_h);
    auto* d_mb = dev_upload(mb_h);
    auto* d_scratch = dev_upload(scratch_h);
    auto* d_out_ws = dev_upload(mp_h);
    auto* d_out_mx = dev_upload(x_h);

    shelf::kernel::LoopedWorkspaceEntryArgs ws{};
    ws.m_prev = d_mp;
    ws.anchor = d_an;
    ws.norm_s = d_ns;
    ws.norm_a = d_na;
    ws.entry_a = d_ea;
    ws.entry_b = d_eb;
    ws.gs_eff = d_gs;
    ws.gm_eff = d_gm;
    ws.scratch = d_scratch;
    ws.output = d_out_ws;
    ws.rows = rows;
    ws.hidden = kHidden;
    ws.rank = kRank;
    ws.m_prev_stride = kHidden;
    ws.anchor_stride = kHidden;
    ws.output_stride = kHidden;
    ws.scratch_floats = scratch_floats;
    ws.hc_count = kHc;
    ws.s_hat_mode = 1u;  // mul_ref_rms
    ws.eps = kEps;
    check(hip_ok(shelf::kernel::launch_looped_workspace_entry(ws, nullptr),
                 "launch_looped_workspace_entry hc=4"),
          "ws entry hc=4 launch");

    shelf::kernel::LoopedCrossPassMixerArgs mx{};
    mx.x = d_x;
    mx.m_prev = d_mp;
    mx.norm_w = d_mn;
    mx.mix_a = d_ma;
    mx.mix_b = d_mb;
    mx.g_eff = d_ge;
    mx.dk_eff = d_dk;
    mx.scratch = d_scratch;
    mx.output = d_out_mx;
    mx.rows = rows;
    mx.hidden = kHidden;
    mx.rank = kRank;
    mx.x_stride = kHidden;
    mx.m_prev_stride = kHidden;
    mx.output_stride = kHidden;
    mx.scratch_floats = scratch_floats;
    mx.hc_count = kHc;
    mx.eps = kEps;
    check(hip_ok(shelf::kernel::launch_looped_cross_pass_mixer(mx, nullptr),
                 "launch_looped_cross_pass_mixer hc=4"),
          "mixer hc=4 launch");
    check(hip_ok(hipDeviceSynchronize(), "sync grouped"), "sync grouped");

    std::vector<shelf::bf16_t> got_ws(rows * kHidden), got_mx(rows * kHidden);
    (void)hipMemcpy(got_ws.data(), d_out_ws, got_ws.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_mx.data(), d_out_mx, got_mx.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);

    const auto finite = [](shelf::bf16_t v) { return std::isfinite(bf16_to_f32(v)); };
    check(std::all_of(got_ws.begin(), got_ws.end(), finite) &&
          std::all_of(got_mx.begin(), got_mx.end(), finite), "finite recurrent activations");

    float max_ws_err = 0.0f;
    float max_mx_err = 0.0f;
    for (uint32_t row = 0u; row < rows; ++row) {
        std::vector<double> inv_s(kHc, 0.0), inv_a(kHc, 0.0), rms_a(kHc, 0.0);
        std::vector<double> ns_v(kHidden), na_v(kHidden), mx_n(kHidden);
        for (uint32_t s = 0u; s < kHc; ++s) {
            double sm2 = 0.0, sa2 = 0.0;
            const uint32_t off = s * kSubHidden;
            for (uint32_t k = 0u; k < kSubHidden; ++k) {
                const double mv = bf16_to_f32(mp_h[row * kHidden + off + k]);
                const double av = bf16_to_f32(an_h[row * kHidden + off + k]);
                sm2 += mv * mv;
                sa2 += av * av;
            }
            inv_s[s] = 1.0 / std::sqrt(sm2 / kSubHidden + kEps);
            inv_a[s] = 1.0 / std::sqrt(sa2 / kSubHidden + kEps);
            rms_a[s] = std::sqrt(sa2 / kSubHidden + kEps);
            for (uint32_t k = 0u; k < kSubHidden; ++k) {
                const uint32_t col = off + k;
                ns_v[col] = bf16_to_f32(mp_h[row * kHidden + col]) * inv_s[s] * ns_h[col];
                na_v[col] = bf16_to_f32(an_h[row * kHidden + col]) * inv_a[s] * na_h[col];
                mx_n[col] = bf16_to_f32(mp_h[row * kHidden + col]) * inv_s[s] * mn_h[col];
            }
        }
        std::vector<double> lat_ws(kRank, 0.0), lat_mx(kRank, 0.0);
        for (uint32_t r = 0u; r < kRank; ++r) {
            for (uint32_t k = 0u; k < kHidden; ++k) {
                lat_ws[r] += ns_v[k] * ea_h[r * 2u * kHidden + k] +
                             na_v[k] * ea_h[r * 2u * kHidden + kHidden + k];
                lat_mx[r] += mx_n[k] * ma_h[r * kHidden + k];
            }
        }
        for (uint32_t col = 0u; col < kHidden; ++col) {
            const uint32_t s = col / kSubHidden;
            double d_ws = 0.0, d_mx = 0.0;
            for (uint32_t r = 0u; r < kRank; ++r) {
                d_ws += lat_ws[r] * eb_h[col * kRank + r];
                d_mx += lat_mx[r] * mb_h[col * kRank + r];
            }
            const double an = bf16_to_f32(an_h[row * kHidden + col]);
            const double s_hat = ns_v[col] * rms_a[s];
            const float ref_ws = bf16_to_f32(f32_to_bf16(static_cast<float>(
                an + gs_h[col] * (s_hat - an) + gm_h[col] * d_ws)));
            const float ref_mx = bf16_to_f32(f32_to_bf16(static_cast<float>(
                bf16_to_f32(x_h[row * kHidden + col]) * (1.0 + dk_h[col]) + g_h[col] * d_mx)));
            max_ws_err = std::max(max_ws_err, std::fabs(bf16_to_f32(got_ws[row * kHidden + col]) - ref_ws));
            max_mx_err = std::max(max_mx_err, std::fabs(bf16_to_f32(got_mx[row * kHidden + col]) - ref_mx));
        }
    }
    check(max_ws_err < 0.02f, "grouped 4-stream mul_ref_rms workspace entry parity");
    check(max_mx_err < 0.02f, "grouped 4-stream cross-pass mixer parity");

    (void)hipFree(d_mp); (void)hipFree(d_an); (void)hipFree(d_x);
    (void)hipFree(d_ns); (void)hipFree(d_na); (void)hipFree(d_gs); (void)hipFree(d_gm);
    (void)hipFree(d_mn); (void)hipFree(d_ge); (void)hipFree(d_dk);
    (void)hipFree(d_ea); (void)hipFree(d_eb); (void)hipFree(d_ma); (void)hipFree(d_mb);
    (void)hipFree(d_scratch); (void)hipFree(d_out_ws); (void)hipFree(d_out_mx);
}

void test_lora_f32_router_and_z_and_global_cd_hip_graph() {
    constexpr uint32_t kRows = 6u;
    constexpr uint32_t kIn = 2560u;
    constexpr uint32_t kOutRouter = 512u;
    constexpr uint32_t kOutZ = 6144u;
    constexpr uint32_t kRank = 16u;
    constexpr uint32_t kWideHidden = 10240u;

    std::mt19937 rng(77u);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<shelf::bf16_t> x_h(kRows * kIn);
    for (auto& v : x_h) v = f32_to_bf16(dist(rng));

    // MoE Router LoRA (F32 base + F32 output, 512 experts)
    std::vector<float> yb_f32(kRows * kOutRouter), out_f32(kRows * kOutRouter, 0.0f);
    for (auto& v : yb_f32) v = dist(rng);
    std::vector<float> la_r(kRank * kIn), lb_r(kOutRouter * kRank);
    for (auto& v : la_r) v = 0.05f * dist(rng);
    for (auto& v : lb_r) v = 0.05f * dist(rng);
    std::vector<float> gate_h(kRank, 2.0f);

    // GDN in_proj_z LoRA (BF16 base + BF16 output, 6144 out_features)
    std::vector<shelf::bf16_t> yb_z(kRows * kOutZ), la_z(kRank * kIn), lb_z(kOutZ * kRank);
    for (auto& v : yb_z) v = f32_to_bf16(dist(rng));
    for (auto& v : la_z) v = f32_to_bf16(0.03f * dist(rng));
    for (auto& v : lb_z) v = f32_to_bf16(0.03f * dist(rng));

    // Global LoopCD-Hidden (hidden = 10240)
    std::vector<shelf::bf16_t> ml_h(kRows * kWideHidden), mp_h(kRows * kWideHidden);
    for (auto& v : ml_h) v = f32_to_bf16(dist(rng));
    for (auto& v : mp_h) v = f32_to_bf16(dist(rng));

    std::fill_n(ml_h.begin() + kWideHidden, kWideHidden, f32_to_bf16(0.0f));
    std::fill_n(mp_h.begin() + kWideHidden, kWideHidden, f32_to_bf16(0.003f));

    constexpr int32_t kStart = 248068;
    constexpr int32_t kEnd = 248069;
    std::vector<int32_t> tokens_h = {1, kStart, 42, 43, kEnd, 44};
    std::vector<shelf::runtime::DeviceRequestDescriptor> reqs_h(1);
    reqs_h[0].request_handle.slot = 0u;
    reqs_h[0].row_begin = 0u;
    reqs_h[0].row_count = kRows;
    reqs_h[0].execution_class = shelf::runtime::ExecutionClass::PREFILL;

    auto* d_x = dev_upload(x_h);
    auto* d_yb_r = dev_upload(yb_f32);
    auto* d_out_r = dev_upload(out_f32);
    auto* d_la_r = dev_upload(la_r);
    auto* d_lb_r = dev_upload(lb_r);
    auto* d_gate = dev_upload(gate_h);
    auto* d_yb_z = dev_upload(yb_z);
    auto* d_out_z = dev_upload(yb_z);
    auto* d_la_z = dev_upload(la_z);
    auto* d_lb_z = dev_upload(lb_z);
    auto* d_ml = dev_upload(ml_h);
    auto* d_mp = dev_upload(mp_h);
    auto* d_cd_out = dev_upload(ml_h);
    auto* d_scratch = dev_upload(std::vector<float>(16384u, 0.0f));
    auto* d_state = dev_upload(std::vector<uint32_t>{0u, 0u});
    auto* d_mask = dev_upload(std::vector<uint32_t>(kRows, 0u));
    auto* d_tok = dev_upload(tokens_h);
    auto* d_reqs = dev_upload(reqs_h);

    shelf::runtime::DeviceBatchContext ctx_h{};
    ctx_h.num_requests = 1u;
    ctx_h.actual_rows = kRows;
    ctx_h.requests = d_reqs;
    ctx_h.token_ids = d_tok;
    auto* d_ctx = dev_upload(std::vector<shelf::runtime::DeviceBatchContext>{ctx_h});

    hipStream_t stream = nullptr;
    check(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"), "stream create");
    check(hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin capture"), "begin capture");

    shelf::kernel::LoopedLoraAddArgs lr_args{};
    lr_args.y_base = d_yb_r;
    lr_args.x = d_x;
    lr_args.lora_a = d_la_r;
    lr_args.lora_b = d_lb_r;
    lr_args.gate_eff = d_gate;
    lr_args.scratch = d_scratch;
    lr_args.output = d_out_r;
    lr_args.rows = kRows;
    lr_args.in_features = kIn;
    lr_args.out_features = kOutRouter;
    lr_args.rank = kRank;
    lr_args.x_stride = kIn;
    lr_args.y_base_stride = kOutRouter;
    lr_args.output_stride = kOutRouter;
    lr_args.f32_weights = true;
    lr_args.y_base_is_f32 = 1u;
    lr_args.output_is_f32 = 1u;
    lr_args.scratch_floats = 16384u;
    check(hip_ok(shelf::kernel::launch_looped_lora_add(lr_args, stream), "lora router"), "lora router");

    shelf::kernel::LoopedLoraAddArgs lz_args{};
    lz_args.bf16_intermediates = true;
    lz_args.y_base = d_yb_z;
    lz_args.x = d_x;
    lz_args.lora_a = d_la_z;
    lz_args.lora_b = d_lb_z;
    lz_args.gate_eff = d_gate;
    lz_args.scratch = d_scratch;
    lz_args.output = d_out_z;
    lz_args.rows = kRows;
    lz_args.in_features = kIn;
    lz_args.out_features = kOutZ;
    lz_args.rank = kRank;
    lz_args.x_stride = kIn;
    lz_args.y_base_stride = kOutZ;
    lz_args.output_stride = kOutZ;
    lz_args.scratch_floats = 16384u;
    check(hip_ok(shelf::kernel::launch_looped_lora_add(lz_args, stream), "lora z"), "lora z");

    shelf::kernel::LoopedCdHiddenArgs cd_args{};
    cd_args.m_last = d_ml;
    cd_args.m_prev = d_mp;
    cd_args.output = d_cd_out;
    cd_args.think_state = d_state;
    cd_args.think_mask = d_mask;
    cd_args.batch_ctx = d_ctx;
    cd_args.alpha = 0.15f;
    cd_args.rms_epsilon = 1.0e-6f;
    cd_args.gate_mode = 1u;  // Think
    cd_args.think_start_id = kStart;
    cd_args.think_end_id = kEnd;
    cd_args.rows = kRows;
    cd_args.hidden = kWideHidden;
    cd_args.m_last_stride = kWideHidden;
    cd_args.m_prev_stride = kWideHidden;
    cd_args.output_stride = kWideHidden;
    cd_args.think_state_capacity = 2u;
    cd_args.think_mask_capacity = kRows;
    check(hip_ok(shelf::kernel::launch_looped_cd_hidden(cd_args, stream), "cd hidden"), "cd hidden");

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check(hip_ok(hipStreamEndCapture(stream, &graph), "end capture"), "end capture");
    check(hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate"), "instantiate");
    check(hip_ok(hipGraphLaunch(exec, stream), "graph launch 1"), "graph launch 1");
    check(hip_ok(hipStreamSynchronize(stream), "sync graph"), "sync graph");

    std::vector<float> got_r(kRows * kOutRouter);
    std::vector<shelf::bf16_t> got_z(kRows * kOutZ);
    std::vector<shelf::bf16_t> got_cd(kRows * kWideHidden);
    std::vector<uint32_t> got_mask(kRows);
    (void)hipMemcpy(got_r.data(), d_out_r, got_r.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_z.data(), d_out_z, got_z.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_cd.data(), d_cd_out, got_cd.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_mask.data(), d_mask, got_mask.size() * sizeof(uint32_t), hipMemcpyDeviceToHost);

    check(bf16_to_f32(got_cd[kWideHidden]) < -0.0004f, "LoopCD retains small extrapolations");

    check(std::all_of(got_r.begin(), got_r.end(), [](float v) { return std::isfinite(v); }),
          "finite router logits");
    const auto finite_bf16 = [](shelf::bf16_t v) { return std::isfinite(bf16_to_f32(v)); };
    check(std::all_of(got_cd.begin(), got_cd.end(), finite_bf16) &&
          std::all_of(got_z.begin(), got_z.end(), finite_bf16), "finite CD and z activations");

    // Expected think mask: [1]=0, [kStart]=1, [42]=1, [43]=1, [kEnd]=0, [44]=0.
    const std::vector<uint32_t> exp_mask = {0u, 1u, 1u, 1u, 0u, 0u};
    for (uint32_t i = 0u; i < kRows; ++i) {
        check(got_mask[i] == exp_mask[i], "think mask parity");
    }

    float max_r_err = 0.0f;
    float max_z_err = 0.0f;
    float max_cd_err = 0.0f;
    for (uint32_t row = 0u; row < kRows; ++row) {
        std::vector<double> lat_r(kRank, 0.0), lat_z(kRank, 0.0);
        for (uint32_t r = 0u; r < kRank; ++r) {
            for (uint32_t k = 0u; k < kIn; ++k) {
                const double xv = bf16_to_f32(x_h[row * kIn + k]);
                lat_r[r] += xv * la_r[r * kIn + k];
                lat_z[r] += xv * bf16_to_f32(la_z[r * kIn + k]);
            }
            lat_r[r] *= gate_h[r];
            lat_z[r] = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(lat_z[r])) * gate_h[r]));
        }
        for (uint32_t col = 0u; col < kOutRouter; ++col) {
            double acc = yb_f32[row * kOutRouter + col];
            for (uint32_t r = 0u; r < kRank; ++r) {
                acc += lat_r[r] * lb_r[col * kRank + r];
            }
            max_r_err = std::max(max_r_err, std::fabs(got_r[row * kOutRouter + col] - static_cast<float>(acc)));
        }
        for (uint32_t col = 0u; col < kOutZ; ++col) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < kRank; ++r) {
                acc += lat_z[r] * bf16_to_f32(lb_z[col * kRank + r]);
            }
            const float ref = bf16_to_f32(f32_to_bf16(bf16_to_f32(yb_z[row * kOutZ + col]) +
                                                       bf16_to_f32(f32_to_bf16(acc))));
            max_z_err = std::max(max_z_err, std::fabs(bf16_to_f32(got_z[row * kOutZ + col]) - ref));
        }

        if (exp_mask[row] == 0u) {
            for (uint32_t col = 0u; col < kWideHidden; ++col) {
                max_cd_err = std::max(
                    max_cd_err,
                    std::fabs(bf16_to_f32(got_cd[row * kWideHidden + col]) -
                              bf16_to_f32(ml_h[row * kWideHidden + col])));
            }
        } else {
            double sum_a2 = 0.0, sum_h2 = 0.0;
            for (uint32_t col = 0u; col < kWideHidden; ++col) {
                const double a = bf16_to_f32(ml_h[row * kWideHidden + col]);
                const double b = bf16_to_f32(mp_h[row * kWideHidden + col]);
                const double h = a + 0.15 * (a - b);
                sum_a2 += a * a;
                sum_h2 += h * h;
            }
            const double scale =
                std::sqrt((sum_a2 / kWideHidden + 1.0e-6) / (sum_h2 / kWideHidden + 1.0e-6));
            for (uint32_t col = 0u; col < kWideHidden; ++col) {
                const double a = bf16_to_f32(ml_h[row * kWideHidden + col]);
                const double b = bf16_to_f32(mp_h[row * kWideHidden + col]);
                const float ref = bf16_to_f32(f32_to_bf16(static_cast<float>((a + 0.15 * (a - b)) * scale)));
                max_cd_err = std::max(
                    max_cd_err,
                    std::fabs(bf16_to_f32(got_cd[row * kWideHidden + col]) - ref));
            }
        }
    }
    check(max_r_err < 1.0e-3f, "F32 router LoRA numerical parity");
    check(max_z_err < 0.02f, "in_proj_z LoRA numerical parity");
    check(max_cd_err < 0.02f, "global 10240-wide LoopCD-Hidden parity");

    (void)hipGraphExecDestroy(exec);
    (void)hipGraphDestroy(graph);
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_x); (void)hipFree(d_yb_r); (void)hipFree(d_out_r); (void)hipFree(d_la_r); (void)hipFree(d_lb_r);
    (void)hipFree(d_gate); (void)hipFree(d_yb_z); (void)hipFree(d_out_z); (void)hipFree(d_la_z); (void)hipFree(d_lb_z);
    (void)hipFree(d_ml); (void)hipFree(d_mp); (void)hipFree(d_cd_out); (void)hipFree(d_scratch);
    (void)hipFree(d_state); (void)hipFree(d_mask); (void)hipFree(d_tok); (void)hipFree(d_reqs); (void)hipFree(d_ctx);
}

void test_corrupt_adapter_rejection_on_arena() {
    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_test_corrupt_q4exp_adapter_");
    check(temp_dir.ok(), "create temp dir");
    if (!temp_dir.ok()) return;
    const fs::path& tmp = temp_dir.path();

    const fs::path st = tmp / "ckpt_final.safetensors";
    const fs::path js = tmp / "ckpt_final.json";
    {
        std::ofstream f(js);
        f << R"({
            "version": 3,
            "T_max": 9,
            "num_tensors": 1,
            "loop_config": {
                "core_start": 16,
                "core_end": 32,
                "num_passes": 2,
                "max_passes": 8,
                "hc_count": 4,
                "hidden_size": 2560,
                "entry_rank": 128,
                "mixer_rank": 128,
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "coda_lora_rank": 16,
                "coda_lora_layers": 8,
                "lora_moe_router": true,
                "router_lora_rank": 16,
                "coda_router_lora_rank": 16,
                "per_pass_conditioning": true
            }
        })";
    }
    auto write_tensor = [&](const std::string& key) {
        const std::string hdr = "{\"" + key + R"(":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        const std::uint64_t hlen = hdr.size();
        const float payload[2] = {1.0f, 2.0f};
        std::ofstream f(st, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        f.write(reinterpret_cast<const char*>(payload), sizeof(payload));
    };
    write_tensor("unknown.tensor");

    auto arena_res = shelf::gpu::GpuArena::create(0, 16ull << 20);
    check(arena_res.ok(), "GpuArena::create");
    if (arena_res.ok()) {
        auto arena = arena_res.release();
        shelf::qwen4::Qwen4TextConfig cfg;
        cfg.num_hidden_layers = 48u;
        cfg.hidden_size = 2560u;
        cfg.hc_count = 4u;
        cfg.layer_types.assign(48u, 0);
        for (size_t i = 3; i < 48; i += 4) cfg.layer_types[i] = 1;
        cfg.ple.layer_ids = {2u};
        cfg.ffn.num_experts = 512u;
        cfg.ffn.shared_expert_intermediate_size = 640u;
        cfg.linear_num_key_heads = 16u;
        cfg.linear_num_value_heads = 48u;
        cfg.linear_key_head_dim = 128u;
        cfg.linear_value_head_dim = 128u;
        cfg.num_attention_heads = 32u;
        cfg.num_key_value_heads = 4u;
        cfg.attention_head_dim = 128u;

        auto bad_res = shelf::qwen4::exp::load_looped_adapter_weights(
            tmp.string(), cfg, tmp.string(), 2u, arena, nullptr);
        check(!bad_res.ok(), "reject adapter with unexpected/missing tensors");
        write_tensor("dflash_bridges.layer_999999999999999999999999.norm.weight");
        auto bad_bridge = shelf::qwen4::exp::load_looped_adapter_weights(
            tmp.string(), cfg, tmp.string(), 2u, arena, nullptr);
        check(!bad_bridge.ok() && bad_bridge.status().message().find("layer id") != std::string::npos,
              "reject excessive bridge layer id");
    }
}

}  // namespace

int main() {
    run_grouped_ws_entry_and_mixer_case(1u);
    run_grouped_ws_entry_and_mixer_case(5u);
    run_grouped_ws_entry_and_mixer_case(16u);
    test_lora_f32_router_and_z_and_global_cd_hip_graph();
    test_corrupt_adapter_rejection_on_arena();
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d FAILURES\n", g_failures);
    return 1;
}
