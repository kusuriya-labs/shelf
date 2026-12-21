#include <shelf/core/memory/types.h>
#include <shelf/kernels/arch/looped_qwen/looped_qwen.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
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

void test_workspace_entry_and_mixer() {
    constexpr uint32_t kRows = 5u;
    constexpr uint32_t kH = 256u;
    constexpr uint32_t kR = 128u;
    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<shelf::bf16_t> mp_h(kRows * kH), an_h(kRows * kH), x_h(kRows * kH);
    for (auto& v : mp_h) v = f32_to_bf16(dist(rng));
    for (auto& v : an_h) v = f32_to_bf16(dist(rng));
    for (auto& v : x_h) v = f32_to_bf16(dist(rng));

    std::vector<float> ns_h(kH), na_h(kH), gs_h(kH), gm_h(kH), mn_h(kH), g_h(kH), dk_h(kH);
    for (uint32_t i = 0; i < kH; ++i) {
        ns_h[i] = 1.0f + 0.1f * dist(rng);
        na_h[i] = 1.0f + 0.1f * dist(rng);
        gs_h[i] = std::tanh(dist(rng));
        gm_h[i] = 0.2f * dist(rng);
        mn_h[i] = 1.0f + 0.1f * dist(rng);
        g_h[i] = 0.2f * dist(rng);
        dk_h[i] = 0.1f * dist(rng);
    }
    std::vector<shelf::bf16_t> ea_h(kR * 2u * kH), eb_h(kH * kR), ma_h(kR * kH), mb_h(kH * kR);
    for (auto& v : ea_h) v = f32_to_bf16(0.05f * dist(rng));
    for (auto& v : eb_h) v = f32_to_bf16(0.05f * dist(rng));
    for (auto& v : ma_h) v = f32_to_bf16(0.05f * dist(rng));
    for (auto& v : mb_h) v = f32_to_bf16(0.05f * dist(rng));

    std::vector<float> scratch_h(65536u, 0.0f);
    shelf::bf16_t* d_mp = dev_upload(mp_h);
    shelf::bf16_t* d_an = dev_upload(an_h);
    shelf::bf16_t* d_x = dev_upload(x_h);
    float* d_ns = dev_upload(ns_h);
    float* d_na = dev_upload(na_h);
    float* d_gs = dev_upload(gs_h);
    float* d_gm = dev_upload(gm_h);
    float* d_mn = dev_upload(mn_h);
    float* d_ge = dev_upload(g_h);
    float* d_dk = dev_upload(dk_h);
    shelf::bf16_t* d_ea = dev_upload(ea_h);
    shelf::bf16_t* d_eb = dev_upload(eb_h);
    shelf::bf16_t* d_ma = dev_upload(ma_h);
    shelf::bf16_t* d_mb = dev_upload(mb_h);
    float* d_scratch = dev_upload(scratch_h);
    shelf::bf16_t* d_out_ws = dev_upload(mp_h);
    shelf::bf16_t* d_out_mx = dev_upload(x_h);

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
    ws.rows = kRows;
    ws.hidden = kH;
    ws.rank = kR;
    ws.m_prev_stride = kH;
    ws.anchor_stride = kH;
    ws.output_stride = kH;
    ws.scratch_floats = 65536u;
    check(hip_ok(shelf::kernel::launch_looped_workspace_entry(ws, nullptr), "ws entry"), "launch ws");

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
    mx.rows = kRows;
    mx.hidden = kH;
    mx.rank = kR;
    mx.x_stride = kH;
    mx.m_prev_stride = kH;
    mx.output_stride = kH;
    mx.scratch_floats = 65536u;
    check(hip_ok(shelf::kernel::launch_looped_cross_pass_mixer(mx, nullptr), "mixer"), "launch mixer");
    check(hip_ok(hipDeviceSynchronize(), "sync ws/mx"), "sync ws/mx");

    std::vector<shelf::bf16_t> got_ws(kRows * kH), got_mx(kRows * kH);
    (void)hipMemcpy(got_ws.data(), d_out_ws, got_ws.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_mx.data(), d_out_mx, got_mx.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);

    float max_ws_err = 0.0f;
    float max_mx_err = 0.0f;
    for (uint32_t row = 0; row < kRows; ++row) {
        double sm2 = 0.0, sa2 = 0.0;
        for (uint32_t k = 0; k < kH; ++k) {
            double mv = bf16_to_f32(mp_h[row * kH + k]);
            double av = bf16_to_f32(an_h[row * kH + k]);
            sm2 += mv * mv;
            sa2 += av * av;
        }
        double inv_s = 1.0 / std::sqrt(sm2 / kH + 1.0e-5);
        double inv_a = 1.0 / std::sqrt(sa2 / kH + 1.0e-5);
        std::vector<double> ns_v(kH), na_v(kH);
        double sns2 = 0.0;
        for (uint32_t k = 0; k < kH; ++k) {
            ns_v[k] = bf16_to_f32(mp_h[row * kH + k]) * inv_s * ns_h[k];
            na_v[k] = bf16_to_f32(an_h[row * kH + k]) * inv_a * na_h[k];
            sns2 += ns_v[k] * ns_v[k];
        }
        double match = std::sqrt(sa2 / kH + 1.0e-6) / std::sqrt(sns2 / kH + 1.0e-6);
        std::vector<double> lat_ws(kR, 0.0), lat_mx(kR, 0.0);
        for (uint32_t r = 0; r < kR; ++r) {
            for (uint32_t k = 0; k < kH; ++k) {
                lat_ws[r] += ns_v[k] * bf16_to_f32(ea_h[r * 2u * kH + k]) +
                             na_v[k] * bf16_to_f32(ea_h[r * 2u * kH + kH + k]);
                double u = bf16_to_f32(mp_h[row * kH + k]) * inv_s * mn_h[k];
                lat_mx[r] += u * bf16_to_f32(ma_h[r * kH + k]);
            }
        }
        for (uint32_t col = 0; col < kH; ++col) {
            double d_ws = 0.0, d_mx = 0.0;
            for (uint32_t r = 0; r < kR; ++r) {
                d_ws += lat_ws[r] * bf16_to_f32(eb_h[col * kR + r]);
                d_mx += lat_mx[r] * bf16_to_f32(mb_h[col * kR + r]);
            }
            float ref_ws = bf16_to_f32(f32_to_bf16(static_cast<float>(
                bf16_to_f32(an_h[row * kH + col]) +
                gs_h[col] * (ns_v[col] * match - bf16_to_f32(an_h[row * kH + col])) +
                gm_h[col] * d_ws)));
            float ref_mx = bf16_to_f32(f32_to_bf16(static_cast<float>(
                bf16_to_f32(x_h[row * kH + col]) * (1.0 + dk_h[col]) + g_h[col] * d_mx)));
            max_ws_err = std::max(max_ws_err, std::fabs(bf16_to_f32(got_ws[row * kH + col]) - ref_ws));
            max_mx_err = std::max(max_mx_err, std::fabs(bf16_to_f32(got_mx[row * kH + col]) - ref_mx));
        }
    }
    check(max_ws_err < 0.02f, "workspace entry numerical match");
    check(max_mx_err < 0.02f, "cross pass mixer numerical match");

    (void)hipFree(d_mp); (void)hipFree(d_an); (void)hipFree(d_x);
    (void)hipFree(d_ns); (void)hipFree(d_na); (void)hipFree(d_gs); (void)hipFree(d_gm);
    (void)hipFree(d_mn); (void)hipFree(d_ge); (void)hipFree(d_dk);
    (void)hipFree(d_ea); (void)hipFree(d_eb); (void)hipFree(d_ma); (void)hipFree(d_mb);
    (void)hipFree(d_scratch); (void)hipFree(d_out_ws); (void)hipFree(d_out_mx);
}

void test_lora_and_tree_cd_hidden_with_hip_graph() {
    constexpr uint32_t kRows = 10u;
    constexpr uint32_t kH = 256u;
    constexpr uint32_t kR = 16u;
    constexpr int32_t kStart = 248068;
    constexpr int32_t kEnd = 248069;

    std::mt19937 rng(99u);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<shelf::bf16_t> yb_h(kRows * kH), x_h(kRows * kH), ml_h(kRows * kH), mp_h(kRows * kH);
    for (auto& v : yb_h) v = f32_to_bf16(dist(rng));
    for (auto& v : x_h) v = f32_to_bf16(dist(rng));
    for (auto& v : ml_h) v = f32_to_bf16(dist(rng));
    for (auto& v : mp_h) v = f32_to_bf16(dist(rng));

    std::fill_n(ml_h.begin() + 6u * kH, kH, f32_to_bf16(0.0f));
    mp_h[9u * kH] = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());

    std::vector<shelf::bf16_t> la_h(kR * kH), lb_h(kH * kR);
    for (auto& v : la_h) v = f32_to_bf16(0.1f * dist(rng));
    for (auto& v : lb_h) v = f32_to_bf16(0.1f * dist(rng));
    std::vector<float> gate_h(kR, 2.5f);

    std::vector<int32_t> tokens_h = {10, kStart, 11, kEnd, 12, 13, 14, kEnd, 15, 16};
    std::vector<int32_t> parent_h = {-1, 0, 1, 2, 1, 3, -1, 6, 7, 6};

    std::vector<shelf::runtime::DeviceRequestDescriptor> reqs_h(2);
    reqs_h[0].request_handle.slot = 0u;
    reqs_h[0].row_begin = 0u;
    reqs_h[0].row_count = 6u;
    reqs_h[0].execution_class = shelf::runtime::ExecutionClass::SPEC_VERIFY;

    reqs_h[1] = reqs_h[0];
    reqs_h[1].request_handle.slot = 3u;
    reqs_h[1].row_begin = 6u;
    reqs_h[1].row_count = 4u;
    reqs_h[1].prefix_length = 12u;

    shelf::bf16_t* d_yb = dev_upload(yb_h);
    shelf::bf16_t* d_x = dev_upload(x_h);
    shelf::bf16_t* d_la = dev_upload(la_h);
    shelf::bf16_t* d_lb = dev_upload(lb_h);
    float* d_gate = dev_upload(gate_h);
    float* d_scratch = dev_upload(std::vector<float>(16384u, 0.0f));
    shelf::bf16_t* d_lora_out = dev_upload(yb_h);
    shelf::bf16_t* d_ml = dev_upload(ml_h);
    shelf::bf16_t* d_mp = dev_upload(mp_h);
    shelf::bf16_t* d_cd_out = dev_upload(ml_h);
    uint32_t* d_state = dev_upload(std::vector<uint32_t>{0u, 0u, 0u, 1u});
    uint32_t* d_mask = dev_upload(std::vector<uint32_t>(16u, 0u));
    int32_t* d_toks = dev_upload(tokens_h);
    int32_t* d_par = dev_upload(parent_h);
    auto* d_reqs = dev_upload(reqs_h);

    shelf::runtime::DeviceBatchContext bctx_h{};
    bctx_h.actual_rows = kRows;
    bctx_h.num_requests = 2u;
    bctx_h.token_ids = d_toks;
    bctx_h.requests = d_reqs;
    auto* d_bctx = dev_upload(std::vector<shelf::runtime::DeviceBatchContext>{bctx_h});

    hipStream_t stream = nullptr;
    check(hip_ok(hipStreamCreate(&stream), "stream create"), "stream create");

    hipGraph_t graph = nullptr;
    hipGraphExec_t gexec = nullptr;
    check(hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin capture"), "begin capture");

    shelf::kernel::LoopedLoraAddArgs largs{};
    largs.y_base = d_yb;
    largs.x = d_x;
    largs.lora_a = d_la;
    largs.lora_b = d_lb;
    largs.gate_eff = d_gate;
    largs.scratch = d_scratch;
    largs.output = d_lora_out;
    largs.rows = kRows;
    largs.in_features = kH;
    largs.out_features = kH;
    largs.rank = kR;
    largs.x_stride = kH;
    largs.y_base_stride = kH;
    largs.output_stride = kH;
    largs.scratch_floats = 16384u;
    (void)shelf::kernel::launch_looped_lora_add(largs, stream);

    shelf::kernel::LoopedCdHiddenArgs cargs{};
    cargs.m_last = d_ml;
    cargs.m_prev = d_mp;
    cargs.output = d_cd_out;
    cargs.think_state = d_state;
    cargs.think_mask = d_mask;
    cargs.batch_ctx = d_bctx;
    cargs.tree_row_parent = d_par;
    cargs.alpha = 0.15f;
    cargs.gate_mode = 1u;
    cargs.think_start_id = kStart;
    cargs.think_end_id = kEnd;
    cargs.rows = kRows;
    cargs.hidden = kH;
    cargs.m_last_stride = kH;
    cargs.m_prev_stride = kH;
    cargs.output_stride = kH;
    cargs.think_state_capacity = 4u;
    cargs.think_mask_capacity = 16u;
    (void)shelf::kernel::launch_looped_cd_hidden(cargs, stream);

    check(hip_ok(hipStreamEndCapture(stream, &graph), "end capture"), "end capture");
    check(hip_ok(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), "instantiate graph"), "instantiate");
    check(hip_ok(hipGraphLaunch(gexec, stream), "graph launch"), "graph launch");
    check(hip_ok(hipStreamSynchronize(stream), "sync graph"), "sync graph");

    std::vector<uint32_t> mask_got(kRows), state_got(1);
    (void)hipMemcpy(mask_got.data(), d_mask, kRows * sizeof(uint32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(state_got.data(), d_state, sizeof(uint32_t), hipMemcpyDeviceToHost);

    const std::vector<uint32_t> expected_mask = {0u, 1u, 1u, 0u, 1u, 0u, 1u, 0u, 0u, 1u};
    for (uint32_t m = 0; m < kRows; ++m) {
        check(mask_got[m] == expected_mask[m], "tree mask branch value");
    }
    check(state_got[0] == 0u, "verify does not mutate persistent think_state");

    check(hip_ok(shelf::kernel::launch_looped_think_commit_from_mask(d_state, 0u, d_mask, 4u, stream), "commit row 4"), "commit row 4");
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpy(state_got.data(), d_state, sizeof(uint32_t), hipMemcpyDeviceToHost);
    check(state_got[0] == 1u, "commit from row 4 sets think_state=1");

    std::vector<shelf::bf16_t> lora_got(kRows * kH), cd_got(kRows * kH);
    (void)hipMemcpy(lora_got.data(), d_lora_out, lora_got.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(cd_got.data(), d_cd_out, cd_got.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);

    largs.gate_eff = nullptr;
    largs.uniform_scale = 2.0f;
    check(hip_ok(shelf::kernel::launch_looped_lora_add(largs, stream), "coda LoRA"), "coda LoRA");
    (void)hipStreamSynchronize(stream);
    std::vector<shelf::bf16_t> coda_got(kRows * kH);
    (void)hipMemcpy(coda_got.data(), d_lora_out, coda_got.size() * sizeof(coda_got[0]), hipMemcpyDeviceToHost);
    float max_lora_err = 0.0f;
    for (uint32_t row = 0; row < kRows; ++row) {
        std::vector<double> lat(kR, 0.0);
        for (uint32_t r = 0; r < kR; ++r) {
            for (uint32_t k = 0; k < kH; ++k) {
                lat[r] += bf16_to_f32(x_h[row * kH + k]) * bf16_to_f32(la_h[r * kH + k]);
            }
            lat[r] *= gate_h[r];
        }
        for (uint32_t col = 0; col < kH; ++col) {
            double dot = 0.0;
            for (uint32_t r = 0; r < kR; ++r) dot += lat[r] * bf16_to_f32(lb_h[col * kR + r]);
            float ref = bf16_to_f32(f32_to_bf16(bf16_to_f32(yb_h[row * kH + col]) + static_cast<float>(dot)));
            const double coda = bf16_to_f32(yb_h[row * kH + col]) + dot * (2.0 / 2.5);
            check(std::abs(bf16_to_f32(coda_got[row * kH + col]) - coda) < 0.02, "coda rank-16 scale");
            max_lora_err = std::max(max_lora_err, std::fabs(bf16_to_f32(lora_got[row * kH + col]) - ref));
        }
        double a2 = 0, h2 = 0;
        for (uint32_t col = 0; col < kH; ++col) {
            const auto index = row * kH + col;
            const double a = bf16_to_f32(ml_h[index]);
            const double h = a + cargs.alpha * (a - bf16_to_f32(mp_h[index]));
            a2 += a * a;
            h2 += h * h;
        }
        for (uint32_t col = 0; col < kH; ++col) {
            const auto index = row * kH + col;
            if (!expected_mask[row] || !std::isfinite(h2)) {
                check(cd_got[index].data == ml_h[index].data, "identity or nonfinite fallback");
            } else {
                const double a = bf16_to_f32(ml_h[index]);
                const double h = a + cargs.alpha * (a - bf16_to_f32(mp_h[index]));
                const double ref = h * std::sqrt(a2 / kH) / (std::sqrt(h2 / kH) + 1.e-6);
                check(std::abs(bf16_to_f32(cd_got[index]) - ref) <= 0.004 * std::abs(ref) + 1.e-6,
                      "scale preserving extrapolation");
            }
        }
    }
    check(max_lora_err < 0.02f, "lora numerical match");

    reqs_h[0].execution_class = shelf::runtime::ExecutionClass::PREFILL;
    reqs_h[0].prefix_length = 0u;
    reqs_h[1].execution_class = shelf::runtime::ExecutionClass::PREFILL;
    tokens_h = {10, kStart, 11, kEnd, 12, kStart, 14, 15, kEnd, 16};
    (void)hipMemcpy(d_reqs, reqs_h.data(), reqs_h.size() * sizeof(reqs_h[0]), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_toks, tokens_h.data(), tokens_h.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    check(hip_ok(hipGraphLaunch(gexec, stream), "prefill replay"), "prefill replay");
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpy(mask_got.data(), d_mask, kRows * sizeof(uint32_t), hipMemcpyDeviceToHost);
    check(mask_got == std::vector<uint32_t>({0,1,1,0,0,1,1,1,0,0}), "mixed prefill spans and reused slot");
    reqs_h[0].prefix_length = 6u;
    reqs_h[1].prefix_length += 4u;
    (void)hipMemcpy(d_reqs, reqs_h.data(), reqs_h.size() * sizeof(reqs_h[0]), hipMemcpyHostToDevice);
    check(hip_ok(hipGraphLaunch(gexec, stream), "next chunk"), "next chunk");
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpy(mask_got.data(), d_mask, kRows * sizeof(uint32_t), hipMemcpyDeviceToHost);
    check(mask_got == std::vector<uint32_t>({1,1,1,0,0,1,0,0,0,0}), "next chunk inherits each slot");

    (void)hipGraphExecDestroy(gexec);
    (void)hipGraphDestroy(graph);
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_yb); (void)hipFree(d_x); (void)hipFree(d_la); (void)hipFree(d_lb);
    (void)hipFree(d_gate); (void)hipFree(d_scratch); (void)hipFree(d_lora_out);
    (void)hipFree(d_ml); (void)hipFree(d_mp); (void)hipFree(d_cd_out);
    (void)hipFree(d_state); (void)hipFree(d_mask); (void)hipFree(d_toks);
    (void)hipFree(d_par); (void)hipFree(d_reqs); (void)hipFree(d_bctx);
}

}

int main() {
    test_workspace_entry_and_mixer();
    test_lora_and_tree_cd_hidden_with_hip_graph();
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d FAILURES\n", g_failures);
    return 1;
}
