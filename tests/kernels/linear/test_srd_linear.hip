#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/linear/srd.h>
#include <shelf/quantization/srd/srd.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

int failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++failed;
    }
}

bool hip_ok(hipError_t err, const char* what) {
    if (err == hipSuccess) return true;
    std::printf("FAIL %s: %s\n", what, hipGetErrorString(err));
    ++failed;
    return false;
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_fp16(float x) {
    const __half h = __float2half(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float fp16_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

void fwht_sylvester(float* x, uint32_t n) {
    for (uint32_t step = 1u; step < n; step <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (step << 1u)) {
            for (uint32_t j = 0u; j < step; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0u; i < n; ++i) x[i] *= inv_sqrt;
}

void cpu_reference(
    const std::vector<uint16_t>& x_bf16,
    const std::vector<uint32_t>& raw_codes,
    const std::vector<int8_t>& raw_dense,
    const std::vector<uint16_t>& scales_fp16,
    const std::vector<uint16_t>& su_fp16,
    const std::vector<uint16_t>& sv_fp16,
    const std::vector<int64_t>& inv_row_perm,
    const std::vector<int32_t>& tp_biased,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t dense_rows,
    uint32_t had_k,
    uint32_t had_n,
    uint32_t dmode,
    uint32_t in_stride,
    std::vector<float>& out_f32,
    const std::vector<float>* act_mu = nullptr,
    const std::vector<float>* mean_bias_perm = nullptr) {
    using namespace shelf::quantization::srd;
    out_f32.assign(static_cast<size_t>(M) * N, 0.0f);
    const uint32_t k_blocks = K / 32u;

    std::vector<int8_t> w_i8(static_cast<size_t>(N) * K);
    for (uint32_t p = 0u; p < dense_rows; ++p) {
        std::memcpy(w_i8.data() + static_cast<size_t>(p) * K,
                    raw_dense.data() + static_cast<size_t>(p) * K, K);
    }
    for (uint32_t r = 0u; r < N - dense_rows; ++r) {
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            const uint32_t* w4 =
                raw_codes.data() + (static_cast<size_t>(r) * k_blocks + kb) * 4u;
            int8_t blk[32];
            srd_decode_block_cpu(w4, tp_biased.data(), dmode, blk);
            std::memcpy(w_i8.data() + static_cast<size_t>(dense_rows + r) * K + kb * 32u,
                        blk, 32u);
        }
    }

    std::vector<float> x_rot(K);
    std::vector<int8_t> x_q(K);
    std::vector<float> y_perm(N);

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            float v = bf16_to_f32(x_bf16[static_cast<size_t>(m) * in_stride + k]);
            if (act_mu != nullptr && !act_mu->empty()) v -= (*act_mu)[k];
            if (had_k > 1u && !su_fp16.empty()) v *= fp16_to_f32(su_fp16[k]);
            x_rot[k] = v;
        }
        if (had_k > 1u) {
            for (uint32_t b = 0u; b < K; b += had_k) {
                fwht_sylvester(x_rot.data() + b, had_k);
            }
        }
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(x_rot[k]));
        amax = std::max(amax, 1e-8f);
        const float scale_a = amax / 127.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const float qf = std::clamp(x_rot[k] / scale_a, -127.0f, 127.0f);
            x_q[k] = static_cast<int8_t>(std::nearbyint(qf));
        }

        for (uint32_t p = 0u; p < N; ++p) {
            int32_t acc = 0;
            const int8_t* wp = w_i8.data() + static_cast<size_t>(p) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<int32_t>(x_q[k]) * static_cast<int32_t>(wp[k]);
            }
            y_perm[p] = static_cast<float>(acc) * scale_a * fp16_to_f32(scales_fp16[p]);
        }

        if (had_n > 1u) {
            for (uint32_t b = 0u; b < N; b += had_n) {
                fwht_sylvester(y_perm.data() + b, had_n);
            }
            if (!sv_fp16.empty()) {
                for (uint32_t p = 0u; p < N; ++p) y_perm[p] *= fp16_to_f32(sv_fp16[p]);
            }
        }
        if (mean_bias_perm != nullptr && !mean_bias_perm->empty()) {
            for (uint32_t p = 0u; p < N; ++p) y_perm[p] += (*mean_bias_perm)[p];
        }

        for (uint32_t orig_n = 0u; orig_n < N; ++orig_n) {
            const uint32_t src_p =
                inv_row_perm.empty() ? orig_n : static_cast<uint32_t>(inv_row_perm[orig_n]);
            out_f32[static_cast<size_t>(m) * N + orig_n] = y_perm[src_p];
        }
    }
}

void run_case(
    const char* name,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t dense_rows,
    uint32_t had_k,
    uint32_t had_n,
    uint32_t dmode,
    bool with_perm,
    bool out_bf16,
    uint32_t seed,
    bool with_wshuf = false,
    int gemmd_mode = 0,
    bool with_whitening = false,
    bool exact_mean_input = false) {
    using namespace shelf::quantization::srd;
    std::mt19937 rng(seed);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.003f);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<int> tp_dist(-64, 63);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);

    const uint32_t in_stride = K + 16u;
    const uint32_t out_stride = N + 16u;
    const uint32_t k_blocks = K / 32u;
    const uint32_t n_rd = N - dense_rows;

    std::vector<uint16_t> x_bf16(static_cast<size_t>(M) * in_stride, 0u);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            x_bf16[static_cast<size_t>(m) * in_stride + k] = shelf::f32_to_bf16_rne(x_dist(rng));
        }
    }

    std::vector<int32_t> tp_biased(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t v = static_cast<uint32_t>(tp_dist(rng) + 128);
            packed |= (v & 0xFFu) << (b * 8u);
        }
        tp_biased[i] = static_cast<int32_t>(packed);
    }

    std::vector<uint32_t> raw_codes(static_cast<size_t>(n_rd) * k_blocks * 4u);
    for (auto& v : raw_codes) v = u32_dist(rng);

    std::vector<int8_t> raw_dense(static_cast<size_t>(dense_rows) * K);
    for (auto& v : raw_dense) v = static_cast<int8_t>(i8_dist(rng));

    std::vector<uint16_t> scales_fp16(N);
    for (uint32_t i = 0u; i < N; ++i) scales_fp16[i] = f32_to_fp16(scale_dist(rng));

    std::vector<uint16_t> su_fp16;
    if (had_k > 1u) {
        su_fp16.resize(K);
        for (uint32_t k = 0u; k < K; ++k) {
            su_fp16[k] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
        }
    }

    std::vector<uint16_t> sv_fp16;
    if (had_n > 1u) {
        sv_fp16.resize(N);
        for (uint32_t n = 0u; n < N; ++n) {
            sv_fp16[n] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
        }
    }

    std::vector<int64_t> inv_row_perm;
    std::vector<int32_t> row_perm;
    if (with_perm) {
        inv_row_perm.resize(N);
        std::iota(inv_row_perm.begin(), inv_row_perm.end(), 0);
        std::shuffle(inv_row_perm.begin(), inv_row_perm.end(), rng);
        row_perm.resize(N);
        check(srd_invert_row_perm(inv_row_perm.data(), row_perm.data(), N),
              "invert_row_perm succeeded");
    }

    std::vector<uint32_t> tiled_codes(raw_codes.size());
    if (n_rd > 0u) {
        srd_repack_payload_to_tiles(raw_codes.data(), tiled_codes.data(), n_rd, k_blocks);
    }
    std::vector<uint8_t> tiled_dense(raw_dense.size());
    if (dense_rows > 0u) {
        srd_repack_dense_to_tiles(raw_dense.data(), tiled_dense.data(), dense_rows, K);
    }

    std::vector<float> act_mu;
    std::vector<float> mean_bias_perm;
    if (with_whitening) {
        act_mu.resize(K);
        for (uint32_t k = 0u; k < K; ++k) {
            const float mv = x_dist(rng) * 0.5f + 0.3f;
            if (exact_mean_input) {
                const uint16_t b16 = shelf::f32_to_bf16_rne(mv);
                act_mu[k] = bf16_to_f32(b16);
                for (uint32_t m = 0u; m < M; ++m) {
                    x_bf16[static_cast<size_t>(m) * in_stride + k] = b16;
                }
            } else {
                act_mu[k] = mv;
            }
        }
        std::vector<float> mean_bias_orig(N);
        for (uint32_t n = 0u; n < N; ++n) {
            mean_bias_orig[n] = x_dist(rng) * 2.0f;
        }
        mean_bias_perm.resize(N);
        for (uint32_t p = 0u; p < N; ++p) {
            const uint32_t orig_n = with_perm ? static_cast<uint32_t>(row_perm[p]) : p;
            mean_bias_perm[p] = mean_bias_orig[orig_n];
        }
    }

    std::vector<float> ref_f32;
    cpu_reference(x_bf16, raw_codes, raw_dense, scales_fp16, su_fp16, sv_fp16, inv_row_perm,
                  tp_biased, M, N, K, dense_rows, had_k, had_n, dmode, in_stride, ref_f32,
                  with_whitening ? &act_mu : nullptr,
                  with_whitening ? &mean_bias_perm : nullptr);

    uint16_t* d_x = nullptr;
    uint32_t* d_codes = nullptr;
    uint8_t* d_dense = nullptr;
    uint16_t* d_scales = nullptr;
    uint16_t* d_su = nullptr;
    uint16_t* d_sv = nullptr;
    float* d_act_mu = nullptr;
    float* d_mean_bias = nullptr;
    int32_t* d_perm = nullptr;
    int32_t* d_tp = nullptr;
    void* d_out = nullptr;
    int8_t* d_xq = nullptr;
    float* d_sa = nullptr;
    float* d_tmp = nullptr;
    int8_t* d_wshuf = nullptr;
    uint32_t* d_ctl = nullptr;

    const size_t out_elem = out_bf16 ? 2u : 4u;
    const uint64_t wshuf_bytes = with_wshuf ? static_cast<uint64_t>(N) * K : 0u;
    const uint64_t base_ctl_bytes = static_cast<uint64_t>((N + 127u) / 128u) * 3u * sizeof(uint32_t);
    const uint64_t aligned_ctl_bytes = (base_ctl_bytes + 255ull) & ~255ull;
    const uint64_t ctl_bytes =
        (gemmd_mode == 3)
            ? (aligned_ctl_bytes + 1024ull + static_cast<uint64_t>(M) * N * out_elem + 128ull * 65536ull)
            : ((gemmd_mode == 2) ? (aligned_ctl_bytes + static_cast<uint64_t>(M) * N * out_elem)
                                 : ((gemmd_mode == 1) ? base_ctl_bytes : 0u));
    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d_x, x_bf16.size() * sizeof(uint16_t)), "malloc x");
    if (!tiled_codes.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_codes, tiled_codes.size() * sizeof(uint32_t)), "malloc codes");
    }
    if (!tiled_dense.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_dense, tiled_dense.size()), "malloc dense");
    }
    ok = ok && hip_ok(hipMalloc(&d_scales, scales_fp16.size() * sizeof(uint16_t)), "malloc scales");
    if (!su_fp16.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_su, su_fp16.size() * sizeof(uint16_t)), "malloc su");
    }
    if (!sv_fp16.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_sv, sv_fp16.size() * sizeof(uint16_t)), "malloc sv");
    }
    if (!act_mu.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_act_mu, act_mu.size() * sizeof(float)), "malloc act_mu");
    }
    if (!mean_bias_perm.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_mean_bias, mean_bias_perm.size() * sizeof(float)), "malloc mean_bias");
    }
    if (!row_perm.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_perm, row_perm.size() * sizeof(int32_t)), "malloc perm");
    }
    ok = ok && hip_ok(hipMalloc(&d_tp, tp_biased.size() * sizeof(int32_t)), "malloc tp");
    ok = ok && hip_ok(hipMalloc(&d_out, static_cast<size_t>(M) * out_stride * out_elem), "malloc out");
    ok = ok && hip_ok(hipMalloc(&d_xq, static_cast<size_t>(M) * K), "malloc xq");
    ok = ok && hip_ok(hipMalloc(&d_sa, static_cast<size_t>(M) * sizeof(float)), "malloc sa");
    if (had_n > 16u) {
        ok = ok && hip_ok(hipMalloc(&d_tmp, static_cast<size_t>(M) * N * sizeof(float)), "malloc tmp");
    }
    if (wshuf_bytes > 0u) {
        ok = ok && hip_ok(hipMalloc(&d_wshuf, wshuf_bytes), "malloc wshuf");
    }
    if (ctl_bytes > 0u) {
        ok = ok && hip_ok(hipMalloc(&d_ctl, ctl_bytes), "malloc ctl");
        ok = ok && hip_ok(hipMemset(d_ctl, 0xA5, ctl_bytes), "poison ctl");
    }

    if (ok) {
        ok = ok && hip_ok(hipMemcpy(d_x, x_bf16.data(), x_bf16.size() * sizeof(uint16_t),
                                    hipMemcpyHostToDevice), "copy x");
        if (d_codes) {
            ok = ok && hip_ok(hipMemcpy(d_codes, tiled_codes.data(),
                                        tiled_codes.size() * sizeof(uint32_t),
                                        hipMemcpyHostToDevice), "copy codes");
        }
        if (d_dense) {
            ok = ok && hip_ok(hipMemcpy(d_dense, tiled_dense.data(), tiled_dense.size(),
                                        hipMemcpyHostToDevice), "copy dense");
        }
        ok = ok && hip_ok(hipMemcpy(d_scales, scales_fp16.data(),
                                    scales_fp16.size() * sizeof(uint16_t),
                                    hipMemcpyHostToDevice), "copy scales");
        if (d_su) {
            ok = ok && hip_ok(hipMemcpy(d_su, su_fp16.data(), su_fp16.size() * sizeof(uint16_t),
                                        hipMemcpyHostToDevice), "copy su");
        }
        if (d_sv) {
            ok = ok && hip_ok(hipMemcpy(d_sv, sv_fp16.data(), sv_fp16.size() * sizeof(uint16_t),
                                        hipMemcpyHostToDevice), "copy sv");
        }
        if (d_act_mu) {
            ok = ok && hip_ok(hipMemcpy(d_act_mu, act_mu.data(), act_mu.size() * sizeof(float),
                                        hipMemcpyHostToDevice), "copy act_mu");
        }
        if (d_mean_bias) {
            ok = ok && hip_ok(hipMemcpy(d_mean_bias, mean_bias_perm.data(),
                                        mean_bias_perm.size() * sizeof(float),
                                        hipMemcpyHostToDevice), "copy mean_bias");
        }
        if (d_perm) {
            ok = ok && hip_ok(hipMemcpy(d_perm, row_perm.data(), row_perm.size() * sizeof(int32_t),
                                        hipMemcpyHostToDevice), "copy perm");
        }
        ok = ok && hip_ok(hipMemcpy(d_tp, tp_biased.data(), tp_biased.size() * sizeof(int32_t),
                                    hipMemcpyHostToDevice), "copy tp");
        ok = ok && hip_ok(hipMemset(d_out, 0, static_cast<size_t>(M) * out_stride * out_elem),
                          "zero out");

        shelf::kernel::SrdLinearParams params{};
        params.input = d_x;
        params.codes = d_codes;
        params.dense_codes = d_dense;
        params.scales = d_scales;
        params.su = d_su;
        params.sv = d_sv;
        params.act_mu = d_act_mu;
        params.mean_bias = d_mean_bias;
        params.row_perm = d_perm;
        params.tp_biased = d_tp;
        params.output = d_out;
        params.x_q_scratch = d_xq;
        params.scale_a_scratch = d_sa;
        params.tmp_accum_scratch = d_tmp;
        params.wshuf_scratch = d_wshuf;
        params.wshuf_scratch_bytes = wshuf_bytes;
        params.gemmd_ctl_scratch = d_ctl;
        params.gemmd_ctl_scratch_bytes = ctl_bytes;
        params.rows = M;
        params.out_features = N;
        params.in_features = K;
        params.dense_rows = dense_rows;
        params.had_k = had_k;
        params.had_n = had_n;
        params.dmode = dmode;
        params.input_row_stride = in_stride;
        params.output_row_stride = out_stride;
        params.output_dtype = out_bf16 ? shelf::kernel::SrdOutputDType::BF16
                                       : shelf::kernel::SrdOutputDType::F32;

        check(shelf::kernel::srd_launch_count(params) >= 1u, "launch count >= 1");
        ok = ok && hip_ok(shelf::kernel::launch_linear_srd(params, nullptr), name);
        ok = ok && hip_ok(hipDeviceSynchronize(), "sync");
    }

    if (ok) {
        std::vector<float> got(static_cast<size_t>(M) * N);
        if (out_bf16) {
            std::vector<uint16_t> tmp(static_cast<size_t>(M) * out_stride);
            ok = ok && hip_ok(hipMemcpy(tmp.data(), d_out, tmp.size() * sizeof(uint16_t),
                                        hipMemcpyDeviceToHost), "d2h bf16");
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    got[static_cast<size_t>(m) * N + n] =
                        bf16_to_f32(tmp[static_cast<size_t>(m) * out_stride + n]);
                }
            }
        } else {
            std::vector<float> tmp(static_cast<size_t>(M) * out_stride);
            ok = ok && hip_ok(hipMemcpy(tmp.data(), d_out, tmp.size() * sizeof(float),
                                        hipMemcpyDeviceToHost), "d2h f32");
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    got[static_cast<size_t>(m) * N + n] =
                        tmp[static_cast<size_t>(m) * out_stride + n];
                }
            }
        }

        double max_abs = 0.0;
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (size_t i = 0u; i < got.size(); ++i) {
            const float ref_v = out_bf16 ? bf16_to_f32(shelf::f32_to_bf16_rne(ref_f32[i]))
                                         : ref_f32[i];
            const double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_v));
            max_abs = std::max(max_abs, diff);
            sum_sq_err += diff * diff;
            sum_sq_ref += static_cast<double>(ref_v) * static_cast<double>(ref_v);
        }
        const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
        const double tol = (exact_mean_input && !out_bf16) ? 0.0 : (out_bf16 ? 1.5e-2 : 2e-3);
        if (rel_l2 > tol || (exact_mean_input && !out_bf16 && max_abs > 0.0) || !std::isfinite(rel_l2)) {
            std::printf("FAIL %s: rel_l2=%.6g max_abs=%.6g (tol=%.6g)\n",
                        name, rel_l2, max_abs, tol);
            ++failed;
        } else {
            std::printf("PASS %s: rel_l2=%.3e max_abs=%.3e\n", name, rel_l2, max_abs);
        }
    }

    if (d_x) (void)hipFree(d_x);
    if (d_codes) (void)hipFree(d_codes);
    if (d_dense) (void)hipFree(d_dense);
    if (d_scales) (void)hipFree(d_scales);
    if (d_su) (void)hipFree(d_su);
    if (d_sv) (void)hipFree(d_sv);
    if (d_act_mu) (void)hipFree(d_act_mu);
    if (d_mean_bias) (void)hipFree(d_mean_bias);
    if (d_perm) (void)hipFree(d_perm);
    if (d_tp) (void)hipFree(d_tp);
    if (d_out) (void)hipFree(d_out);
    if (d_xq) (void)hipFree(d_xq);
    if (d_sa) (void)hipFree(d_sa);
    if (d_tmp) (void)hipFree(d_tmp);
    if (d_wshuf) (void)hipFree(d_wshuf);
    if (d_ctl) (void)hipFree(d_ctl);
}

void run_producer_case(
    const char* name,
    shelf::kernel::SrdInputMode mode,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t dense_rows,
    bool aux_flag,
    bool with_swiglu_perm,
    bool out_bf16,
    uint32_t seed,
    bool with_m1_res_add = false,
    bool with_whitening = false) {
    using namespace shelf::quantization::srd;
    std::mt19937 rng(seed);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.003f);
    std::uniform_real_distribution<float> w_dist(0.5f, 1.5f);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<int> tp_dist(-64, 63);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);

    const uint32_t in_stride = K + 16u;
    const uint32_t aux_stride = K + 24u;
    const uint32_t out_stride = N + 16u;
    const uint32_t k_blocks = K / 32u;
    const uint32_t n_rd = N - dense_rows;
    const float gdn_eps = 1e-6f;

    std::vector<uint16_t> x_bf16_raw(static_cast<size_t>(M) * in_stride, 0u);
    std::vector<float> x_f32_raw(static_cast<size_t>(M) * in_stride, 0.0f);
    std::vector<uint16_t> aux_bf16_raw(static_cast<size_t>(M) * aux_stride, 0u);
    std::vector<uint16_t> gdn_w_bf16(128u, 0u);
    for (uint32_t i = 0u; i < 128u; ++i) {
        gdn_w_bf16[i] = shelf::f32_to_bf16_rne(w_dist(rng));
    }
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            const float xv = x_dist(rng);
            x_bf16_raw[static_cast<size_t>(m) * in_stride + k] = shelf::f32_to_bf16_rne(xv);
            x_f32_raw[static_cast<size_t>(m) * in_stride + k] = xv;
            aux_bf16_raw[static_cast<size_t>(m) * aux_stride + k] = shelf::f32_to_bf16_rne(x_dist(rng));
        }
    }

    std::vector<int32_t> gate_perm;
    std::vector<int32_t> up_perm;
    if (with_swiglu_perm) {
        gate_perm.resize(K);
        up_perm.resize(K);
        std::iota(gate_perm.begin(), gate_perm.end(), 0);
        std::iota(up_perm.begin(), up_perm.end(), 0);
        std::shuffle(gate_perm.begin(), gate_perm.end(), rng);
        std::shuffle(up_perm.begin(), up_perm.end(), rng);
    }

    std::vector<uint16_t> materialized_bf16(static_cast<size_t>(M) * K, 0u);
    std::vector<uint16_t> tmp_gate(K);
    std::vector<uint16_t> tmp_up(K);
    for (uint32_t m = 0u; m < M; ++m) {
        if (mode == shelf::kernel::SrdInputMode::Swiglu) {
            if (with_swiglu_perm) {
                for (uint32_t k = 0u; k < K; ++k) {
                    tmp_gate[static_cast<size_t>(gate_perm[k])] =
                        x_bf16_raw[static_cast<size_t>(m) * in_stride + k];
                    tmp_up[static_cast<size_t>(up_perm[k])] =
                        aux_bf16_raw[static_cast<size_t>(m) * aux_stride + k];
                }
            }
            for (uint32_t k = 0u; k < K; ++k) {
                const float g = bf16_to_f32(
                    with_swiglu_perm ? tmp_gate[k] : x_bf16_raw[static_cast<size_t>(m) * in_stride + k]);
                const float u = bf16_to_f32(
                    with_swiglu_perm ? tmp_up[k] : aux_bf16_raw[static_cast<size_t>(m) * aux_stride + k]);
                float act = g / (1.0f + std::exp(-g));
                if (aux_flag) act = bf16_to_f32(shelf::f32_to_bf16_rne(act));
                materialized_bf16[static_cast<size_t>(m) * K + k] = shelf::f32_to_bf16_rne(u * act);
            }
        } else if (mode == shelf::kernel::SrdInputMode::AttnGate) {
            for (uint32_t k = 0u; k < K; ++k) {
                const float v = x_f32_raw[static_cast<size_t>(m) * in_stride + k];
                const float g = bf16_to_f32(aux_bf16_raw[static_cast<size_t>(m) * aux_stride + k]);
                const float s = 1.0f / (1.0f + std::exp(-g));
                materialized_bf16[static_cast<size_t>(m) * K + k] = shelf::f32_to_bf16_rne(v * s);
            }
        } else {
            if (with_swiglu_perm) {
                for (uint32_t k = 0u; k < K; ++k) {
                    tmp_up[static_cast<size_t>(up_perm[k])] =
                        aux_bf16_raw[static_cast<size_t>(m) * aux_stride + k];
                }
            }
            for (uint32_t g0 = 0u; g0 < K; g0 += 128u) {
                double sum_sq = 0.0;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const double v = x_f32_raw[static_cast<size_t>(m) * in_stride + g0 + j];
                    sum_sq += v * v;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / 128.0) + gdn_eps);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const float v = x_f32_raw[static_cast<size_t>(m) * in_stride + g0 + j];
                    const float n = bf16_to_f32(shelf::f32_to_bf16_rne(v * inv)) * bf16_to_f32(gdn_w_bf16[j]);
                    const float z = bf16_to_f32(with_swiglu_perm ? tmp_up[g0 + j]
                                                                 : aux_bf16_raw[static_cast<size_t>(m) * aux_stride + g0 + j]);
                    const float gv = aux_flag ? (1.0f / (1.0f + std::exp(-z))) : (z / (1.0f + std::exp(-z)));
                    materialized_bf16[static_cast<size_t>(m) * K + g0 + j] = shelf::f32_to_bf16_rne(n * gv);
                }
            }
        }
    }

    std::vector<int32_t> tp_biased(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t v = static_cast<uint32_t>(tp_dist(rng) + 128);
            packed |= (v & 0xFFu) << (b * 8u);
        }
        tp_biased[i] = static_cast<int32_t>(packed);
    }

    std::vector<uint32_t> raw_codes(static_cast<size_t>(n_rd) * k_blocks * 4u);
    for (auto& v : raw_codes) v = u32_dist(rng);
    std::vector<int8_t> raw_dense(static_cast<size_t>(dense_rows) * K);
    for (auto& v : raw_dense) v = static_cast<int8_t>(i8_dist(rng));
    std::vector<uint16_t> scales_fp16(N);
    for (uint32_t i = 0u; i < N; ++i) scales_fp16[i] = f32_to_fp16(scale_dist(rng));
    std::vector<uint16_t> su_fp16(K);
    for (uint32_t k = 0u; k < K; ++k) su_fp16[k] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
    std::vector<uint16_t> sv_fp16(N);
    for (uint32_t n = 0u; n < N; ++n) sv_fp16[n] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);

    std::vector<int64_t> inv_row_perm(N);
    std::iota(inv_row_perm.begin(), inv_row_perm.end(), 0);
    std::shuffle(inv_row_perm.begin(), inv_row_perm.end(), rng);
    std::vector<int32_t> row_perm(N);
    check(srd_invert_row_perm(inv_row_perm.data(), row_perm.data(), N), "invert_row_perm");

    std::vector<uint32_t> tiled_codes(raw_codes.size());
    if (n_rd > 0u) srd_repack_payload_to_tiles(raw_codes.data(), tiled_codes.data(), n_rd, k_blocks);
    std::vector<uint8_t> tiled_dense(raw_dense.size());
    if (dense_rows > 0u) srd_repack_dense_to_tiles(raw_dense.data(), tiled_dense.data(), dense_rows, K);

    std::vector<float> act_mu;
    std::vector<float> mean_bias_perm;
    if (with_whitening) {
        act_mu.resize(K);
        for (uint32_t k = 0u; k < K; ++k) act_mu[k] = x_dist(rng) * 0.4f + 0.2f;
        std::vector<float> mb_orig(N);
        for (uint32_t n = 0u; n < N; ++n) mb_orig[n] = x_dist(rng) * 1.5f;
        mean_bias_perm.resize(N);
        for (uint32_t p = 0u; p < N; ++p) {
            mean_bias_perm[p] = mb_orig[static_cast<uint32_t>(row_perm[p])];
        }
    }

    std::vector<float> ref_f32;
    cpu_reference(materialized_bf16, raw_codes, raw_dense, scales_fp16, su_fp16, sv_fp16,
                  inv_row_perm, tp_biased, M, N, K, dense_rows, 128u, 16u, 0u, K, ref_f32,
                  with_whitening ? &act_mu : nullptr,
                  with_whitening ? &mean_bias_perm : nullptr);
    std::vector<uint16_t> res_init_bf16;
    if (with_m1_res_add) {
        res_init_bf16.resize(static_cast<size_t>(M) * out_stride, 0u);
        for (uint32_t n = 0u; n < N; ++n) {
            res_init_bf16[n] = shelf::f32_to_bf16_rne(x_dist(rng));
            const float lin_v = bf16_to_f32(shelf::f32_to_bf16_rne(ref_f32[n]));
            ref_f32[n] = bf16_to_f32(shelf::f32_to_bf16_rne(bf16_to_f32(res_init_bf16[n]) + lin_v));
        }
    }

    void* d_x = nullptr;
    uint16_t* d_aux = nullptr;
    uint16_t* d_gdn_w = nullptr;
    int32_t* d_gperm = nullptr;
    int32_t* d_uperm = nullptr;
    uint32_t* d_codes = nullptr;
    uint8_t* d_dense = nullptr;
    uint16_t* d_scales = nullptr;
    uint16_t* d_su = nullptr;
    uint16_t* d_sv = nullptr;
    float* d_act_mu = nullptr;
    float* d_mean_bias = nullptr;
    int32_t* d_perm = nullptr;
    int32_t* d_tp = nullptr;
    void* d_out = nullptr;
    int8_t* d_xq = nullptr;
    float* d_sa = nullptr;
    int8_t* d_wshuf = nullptr;
    uint32_t* d_ctl = nullptr;

    const bool f32_in = (mode == shelf::kernel::SrdInputMode::AttnGate ||
                         mode == shelf::kernel::SrdInputMode::GdnNormGate);
    const size_t x_bytes = f32_in ? (x_f32_raw.size() * sizeof(float))
                                  : (x_bf16_raw.size() * sizeof(uint16_t));
    const size_t out_elem = out_bf16 ? 2u : 4u;
    const uint64_t wshuf_bytes = (M >= 64u) ? (static_cast<uint64_t>(N) * K) : 0u;
    const uint64_t base_ctl = static_cast<uint64_t>((N + 127u) / 128u) * 3u * sizeof(uint32_t);
    const uint64_t aligned_ctl = (base_ctl + 255ull) & ~255ull;
    const uint64_t ctl_bytes =
        (M >= 64u) ? (aligned_ctl + 1024ull + static_cast<uint64_t>(M) * N * out_elem) : 0u;

    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d_x, x_bytes), "malloc x");
    ok = ok && hip_ok(hipMalloc(&d_aux, aux_bf16_raw.size() * sizeof(uint16_t)), "malloc aux");
    if (mode == shelf::kernel::SrdInputMode::GdnNormGate) {
        ok = ok && hip_ok(hipMalloc(&d_gdn_w, gdn_w_bf16.size() * sizeof(uint16_t)), "malloc gdn_w");
    }
    if (with_swiglu_perm) {
        ok = ok && hip_ok(hipMalloc(&d_gperm, gate_perm.size() * sizeof(int32_t)), "malloc gperm");
        ok = ok && hip_ok(hipMalloc(&d_uperm, up_perm.size() * sizeof(int32_t)), "malloc uperm");
    }
    if (!tiled_codes.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_codes, tiled_codes.size() * sizeof(uint32_t)), "malloc codes");
    }
    if (!tiled_dense.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_dense, tiled_dense.size()), "malloc dense");
    }
    ok = ok && hip_ok(hipMalloc(&d_scales, scales_fp16.size() * sizeof(uint16_t)), "malloc scales");
    ok = ok && hip_ok(hipMalloc(&d_su, su_fp16.size() * sizeof(uint16_t)), "malloc su");
    ok = ok && hip_ok(hipMalloc(&d_sv, sv_fp16.size() * sizeof(uint16_t)), "malloc sv");
    if (!act_mu.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_act_mu, act_mu.size() * sizeof(float)), "malloc act_mu");
    }
    if (!mean_bias_perm.empty()) {
        ok = ok && hip_ok(hipMalloc(&d_mean_bias, mean_bias_perm.size() * sizeof(float)), "malloc mean_bias");
    }
    ok = ok && hip_ok(hipMalloc(&d_perm, row_perm.size() * sizeof(int32_t)), "malloc perm");
    ok = ok && hip_ok(hipMalloc(&d_tp, tp_biased.size() * sizeof(int32_t)), "malloc tp");
    ok = ok && hip_ok(hipMalloc(&d_out, static_cast<size_t>(M) * out_stride * out_elem), "malloc out");
    ok = ok && hip_ok(hipMalloc(&d_xq, static_cast<size_t>(M) * K), "malloc xq");
    ok = ok && hip_ok(hipMalloc(&d_sa, static_cast<size_t>(M) * sizeof(float)), "malloc sa");
    if (wshuf_bytes > 0u) ok = ok && hip_ok(hipMalloc(&d_wshuf, wshuf_bytes), "malloc wshuf");
    if (ctl_bytes > 0u) {
        ok = ok && hip_ok(hipMalloc(&d_ctl, ctl_bytes), "malloc ctl");
        ok = ok && hip_ok(hipMemset(d_ctl, 0xA5, ctl_bytes), "poison ctl");
    }

    if (ok) {
        ok = ok && hip_ok(hipMemcpy(d_x, f32_in ? static_cast<const void*>(x_f32_raw.data())
                                                : static_cast<const void*>(x_bf16_raw.data()),
                                    x_bytes, hipMemcpyHostToDevice), "copy x");
        ok = ok && hip_ok(hipMemcpy(d_aux, aux_bf16_raw.data(),
                                    aux_bf16_raw.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                          "copy aux");
        if (d_gdn_w) {
            ok = ok && hip_ok(hipMemcpy(d_gdn_w, gdn_w_bf16.data(),
                                        gdn_w_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                              "copy gdn_w");
        }
        if (d_gperm) {
            ok = ok && hip_ok(hipMemcpy(d_gperm, gate_perm.data(),
                                        gate_perm.size() * sizeof(int32_t), hipMemcpyHostToDevice),
                              "copy gperm");
            ok = ok && hip_ok(hipMemcpy(d_uperm, up_perm.data(),
                                        up_perm.size() * sizeof(int32_t), hipMemcpyHostToDevice),
                              "copy uperm");
        }
        if (d_codes) {
            ok = ok && hip_ok(hipMemcpy(d_codes, tiled_codes.data(),
                                        tiled_codes.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
                              "copy codes");
        }
        if (d_dense) {
            ok = ok && hip_ok(hipMemcpy(d_dense, tiled_dense.data(), tiled_dense.size(),
                                        hipMemcpyHostToDevice), "copy dense");
        }
        ok = ok && hip_ok(hipMemcpy(d_scales, scales_fp16.data(),
                                    scales_fp16.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                          "copy scales");
        ok = ok && hip_ok(hipMemcpy(d_su, su_fp16.data(), su_fp16.size() * sizeof(uint16_t),
                                    hipMemcpyHostToDevice), "copy su");
        ok = ok && hip_ok(hipMemcpy(d_sv, sv_fp16.data(), sv_fp16.size() * sizeof(uint16_t),
                                    hipMemcpyHostToDevice), "copy sv");
        if (d_act_mu) {
            ok = ok && hip_ok(hipMemcpy(d_act_mu, act_mu.data(), act_mu.size() * sizeof(float),
                                        hipMemcpyHostToDevice), "copy act_mu");
        }
        if (d_mean_bias) {
            ok = ok && hip_ok(hipMemcpy(d_mean_bias, mean_bias_perm.data(),
                                        mean_bias_perm.size() * sizeof(float),
                                        hipMemcpyHostToDevice), "copy mean_bias");
        }
        ok = ok && hip_ok(hipMemcpy(d_perm, row_perm.data(), row_perm.size() * sizeof(int32_t),
                                    hipMemcpyHostToDevice), "copy perm");
        ok = ok && hip_ok(hipMemcpy(d_tp, tp_biased.data(), tp_biased.size() * sizeof(int32_t),
                                    hipMemcpyHostToDevice), "copy tp");
        if (with_m1_res_add) {
            ok = ok && hip_ok(hipMemcpy(d_out, res_init_bf16.data(),
                                        res_init_bf16.size() * sizeof(uint16_t),
                                        hipMemcpyHostToDevice), "copy res_init");
        } else {
            ok = ok && hip_ok(hipMemset(d_out, 0, static_cast<size_t>(M) * out_stride * out_elem),
                              "zero out");
        }

        shelf::kernel::SrdLinearParams params{};
        params.input = d_x;
        params.codes = d_codes;
        params.dense_codes = d_dense;
        params.scales = d_scales;
        params.su = d_su;
        params.sv = d_sv;
        params.act_mu = d_act_mu;
        params.mean_bias = d_mean_bias;
        params.row_perm = d_perm;
        params.tp_biased = d_tp;
        params.output = d_out;
        params.residual_add_input = with_m1_res_add ? d_out : nullptr;
        params.x_q_scratch = d_xq;
        params.scale_a_scratch = d_sa;
        params.tmp_accum_scratch = nullptr;
        params.wshuf_scratch = d_wshuf;
        params.wshuf_scratch_bytes = wshuf_bytes;
        params.gemmd_ctl_scratch = d_ctl;
        params.gemmd_ctl_scratch_bytes = ctl_bytes;
        params.swiglu_up = d_aux;
        params.swiglu_up_row_stride = aux_stride;
        params.swiglu_bf16_intermediate = aux_flag;
        params.input_mode = mode;
        params.gdn_norm_weight = d_gdn_w;
        params.gdn_norm_eps = gdn_eps;
        if (mode == shelf::kernel::SrdInputMode::GdnNormGate) {
            params.gdn_z_perm = d_uperm;
        } else {
            params.swiglu_gate_perm = d_gperm;
            params.swiglu_up_perm = d_uperm;
        }
        params.rows = M;
        params.out_features = N;
        params.in_features = K;
        params.dense_rows = dense_rows;
        params.had_k = 128u;
        params.had_n = 16u;
        params.dmode = 0u;
        params.input_row_stride = in_stride;
        params.output_row_stride = out_stride;
        params.output_dtype = out_bf16 ? shelf::kernel::SrdOutputDType::BF16
                                       : shelf::kernel::SrdOutputDType::F32;

        ok = ok && hip_ok(shelf::kernel::launch_linear_srd(params, nullptr), name);
        ok = ok && hip_ok(hipDeviceSynchronize(), "sync");
    }

    if (ok) {
        std::vector<float> got(static_cast<size_t>(M) * N);
        if (out_bf16) {
            std::vector<uint16_t> tmp(static_cast<size_t>(M) * out_stride);
            ok = ok && hip_ok(hipMemcpy(tmp.data(), d_out, tmp.size() * sizeof(uint16_t),
                                        hipMemcpyDeviceToHost), "d2h bf16");
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    got[static_cast<size_t>(m) * N + n] =
                        bf16_to_f32(tmp[static_cast<size_t>(m) * out_stride + n]);
                }
            }
        } else {
            std::vector<float> tmp(static_cast<size_t>(M) * out_stride);
            ok = ok && hip_ok(hipMemcpy(tmp.data(), d_out, tmp.size() * sizeof(float),
                                        hipMemcpyDeviceToHost), "d2h f32");
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    got[static_cast<size_t>(m) * N + n] =
                        tmp[static_cast<size_t>(m) * out_stride + n];
                }
            }
        }

        double max_abs = 0.0;
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (size_t i = 0u; i < got.size(); ++i) {
            const float ref_v = out_bf16 ? bf16_to_f32(shelf::f32_to_bf16_rne(ref_f32[i]))
                                         : ref_f32[i];
            const double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_v));
            max_abs = std::max(max_abs, diff);
            sum_sq_err += diff * diff;
            sum_sq_ref += static_cast<double>(ref_v) * static_cast<double>(ref_v);
        }
        const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
        const double tol = out_bf16 ? 1.5e-2 : 2e-3;
        if (rel_l2 > tol || !std::isfinite(rel_l2)) {
            std::printf("FAIL %s: rel_l2=%.6g max_abs=%.6g (tol=%.6g)\n",
                        name, rel_l2, max_abs, tol);
            ++failed;
        } else {
            std::printf("PASS %s: rel_l2=%.3e max_abs=%.3e\n", name, rel_l2, max_abs);
        }
    }

    if (d_x) (void)hipFree(d_x);
    if (d_aux) (void)hipFree(d_aux);
    if (d_gdn_w) (void)hipFree(d_gdn_w);
    if (d_gperm) (void)hipFree(d_gperm);
    if (d_uperm) (void)hipFree(d_uperm);
    if (d_codes) (void)hipFree(d_codes);
    if (d_dense) (void)hipFree(d_dense);
    if (d_scales) (void)hipFree(d_scales);
    if (d_su) (void)hipFree(d_su);
    if (d_sv) (void)hipFree(d_sv);
    if (d_act_mu) (void)hipFree(d_act_mu);
    if (d_mean_bias) (void)hipFree(d_mean_bias);
    if (d_perm) (void)hipFree(d_perm);
    if (d_tp) (void)hipFree(d_tp);
    if (d_out) (void)hipFree(d_out);
    if (d_xq) (void)hipFree(d_xq);
    if (d_sa) (void)hipFree(d_sa);
    if (d_wshuf) (void)hipFree(d_wshuf);
    if (d_ctl) (void)hipFree(d_ctl);
}


void run_rms_m1_case(
    const char* name,
    uint32_t N,
    uint32_t K,
    uint32_t dense_rows,
    bool with_residual,
    bool with_norm_out,
    bool out_bf16,
    uint32_t seed,
    float input_scale = 1.0f,
    bool with_whitening = false) {
    using namespace shelf::quantization::srd;
    std::mt19937 rng(seed);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.003f);
    std::uniform_real_distribution<float> w_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<int> tp_dist(-64, 63);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);

    const uint32_t k_blocks = K / 32u;
    const uint32_t n_rd = N - dense_rows;
    const float eps = 1e-6f;

    std::vector<uint16_t> a_bf16(K), b_bf16(K), nw_bf16(K);
    for (uint32_t k = 0u; k < K; ++k) {
        a_bf16[k] = shelf::f32_to_bf16_rne(x_dist(rng) * input_scale);
        b_bf16[k] = shelf::f32_to_bf16_rne(x_dist(rng) * input_scale);
        nw_bf16[k] = shelf::f32_to_bf16_rne(w_dist(rng));
    }

    std::vector<uint16_t> ref_res(K), ref_norm(K);
    double sum_sq = 0.0;
    for (uint32_t k = 0u; k < K; ++k) {
        float v = bf16_to_f32(a_bf16[k]);
        if (with_residual) {
            const uint16_t rv = shelf::f32_to_bf16_rne(v + bf16_to_f32(b_bf16[k]));
            ref_res[k] = rv;
            v = bf16_to_f32(rv);
        }
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(K) + static_cast<double>(eps)));
    for (uint32_t k = 0u; k < K; ++k) {
        const float v = bf16_to_f32(with_residual ? ref_res[k] : a_bf16[k]);
        const float w = bf16_to_f32(nw_bf16[k]);
        ref_norm[k] = shelf::f32_to_bf16_rne((v * inv_rms) * (1.0f + w));
    }

    std::vector<int32_t> tp_biased(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            packed |= (static_cast<uint32_t>(tp_dist(rng) + 128) & 0xFFu) << (b * 8u);
        }
        tp_biased[i] = static_cast<int32_t>(packed);
    }
    std::vector<uint32_t> raw_codes(static_cast<size_t>(n_rd) * k_blocks * 4u);
    for (auto& v : raw_codes) v = u32_dist(rng);
    std::vector<int8_t> raw_dense(static_cast<size_t>(dense_rows) * K);
    for (auto& v : raw_dense) v = static_cast<int8_t>(i8_dist(rng));
    std::vector<uint16_t> scales_fp16(N), su_fp16(K), sv_fp16(N);
    for (uint32_t i = 0u; i < N; ++i) scales_fp16[i] = f32_to_fp16(scale_dist(rng));
    for (uint32_t k = 0u; k < K; ++k) su_fp16[k] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
    for (uint32_t n = 0u; n < N; ++n) sv_fp16[n] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);

    std::vector<int64_t> inv_row_perm(N);
    std::iota(inv_row_perm.begin(), inv_row_perm.end(), 0);
    std::shuffle(inv_row_perm.begin(), inv_row_perm.end(), rng);
    std::vector<int32_t> row_perm(N);
    for (uint32_t orig_n = 0u; orig_n < N; ++orig_n) {
        row_perm[static_cast<size_t>(inv_row_perm[orig_n])] = static_cast<int32_t>(orig_n);
    }

    std::vector<float> act_mu;
    std::vector<float> mean_bias_perm;
    if (with_whitening) {
        act_mu.resize(K);
        for (uint32_t k = 0u; k < K; ++k) act_mu[k] = x_dist(rng) * 0.4f + 0.1f;
        std::vector<float> mb_orig(N);
        for (uint32_t n = 0u; n < N; ++n) mb_orig[n] = x_dist(rng) * 1.5f;
        mean_bias_perm.resize(N);
        for (uint32_t p = 0u; p < N; ++p) mean_bias_perm[p] = mb_orig[static_cast<uint32_t>(row_perm[p])];
    }

    std::vector<float> ref_f32;
    cpu_reference(ref_norm, raw_codes, raw_dense, scales_fp16, su_fp16, sv_fp16,
                  inv_row_perm, tp_biased, 1u, N, K, dense_rows, 128u, 16u, 0u, K, ref_f32,
                  with_whitening ? &act_mu : nullptr,
                  with_whitening ? &mean_bias_perm : nullptr);

    std::vector<uint32_t> tiled_codes(raw_codes.size());
    if (n_rd > 0u) srd_repack_payload_to_tiles(raw_codes.data(), tiled_codes.data(), n_rd, k_blocks);
    std::vector<uint8_t> tiled_dense(raw_dense.size());
    if (dense_rows > 0u) srd_repack_dense_to_tiles(raw_dense.data(), tiled_dense.data(), dense_rows, K);

    uint16_t *d_a = nullptr, *d_b = nullptr, *d_nw = nullptr, *d_res = nullptr, *d_no = nullptr;
    uint16_t *d_scales = nullptr, *d_su = nullptr, *d_sv = nullptr;
    float *d_act_mu = nullptr, *d_mean_bias = nullptr;
    int32_t *d_perm = nullptr, *d_tp = nullptr;
    uint32_t* d_codes = nullptr;
    int8_t* d_dense = nullptr;
    void* d_out = nullptr;
    const size_t out_elem = out_bf16 ? sizeof(uint16_t) : sizeof(float);

    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d_a, K * sizeof(uint16_t)), "malloc a");
    if (with_residual) {
        ok = ok && hip_ok(hipMalloc(&d_b, K * sizeof(uint16_t)), "malloc b");
        ok = ok && hip_ok(hipMalloc(&d_res, K * sizeof(uint16_t)), "malloc res");
    }
    if (with_norm_out) ok = ok && hip_ok(hipMalloc(&d_no, K * sizeof(uint16_t)), "malloc no");
    ok = ok && hip_ok(hipMalloc(&d_nw, K * sizeof(uint16_t)), "malloc nw");
    if (!tiled_codes.empty()) ok = ok && hip_ok(hipMalloc(&d_codes, tiled_codes.size() * sizeof(uint32_t)), "malloc codes");
    if (!tiled_dense.empty()) ok = ok && hip_ok(hipMalloc(&d_dense, tiled_dense.size()), "malloc dense");
    ok = ok && hip_ok(hipMalloc(&d_scales, N * sizeof(uint16_t)), "malloc scales");
    ok = ok && hip_ok(hipMalloc(&d_su, K * sizeof(uint16_t)), "malloc su");
    ok = ok && hip_ok(hipMalloc(&d_sv, N * sizeof(uint16_t)), "malloc sv");
    if (!act_mu.empty()) ok = ok && hip_ok(hipMalloc(&d_act_mu, K * sizeof(float)), "malloc act_mu");
    if (!mean_bias_perm.empty()) ok = ok && hip_ok(hipMalloc(&d_mean_bias, N * sizeof(float)), "malloc mean_bias");
    ok = ok && hip_ok(hipMalloc(&d_perm, N * sizeof(int32_t)), "malloc perm");
    ok = ok && hip_ok(hipMalloc(&d_tp, tp_biased.size() * sizeof(int32_t)), "malloc tp");
    ok = ok && hip_ok(hipMalloc(&d_out, N * out_elem), "malloc out");

    if (ok) {
        ok = ok && hip_ok(hipMemcpy(d_a, a_bf16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp a");
        if (with_residual) ok = ok && hip_ok(hipMemcpy(d_b, b_bf16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp b");
        ok = ok && hip_ok(hipMemcpy(d_nw, nw_bf16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp nw");
        if (d_codes) ok = ok && hip_ok(hipMemcpy(d_codes, tiled_codes.data(), tiled_codes.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp codes");
        if (d_dense) ok = ok && hip_ok(hipMemcpy(d_dense, tiled_dense.data(), tiled_dense.size(), hipMemcpyHostToDevice), "cp dense");
        ok = ok && hip_ok(hipMemcpy(d_scales, scales_fp16.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice), "cp scales");
        ok = ok && hip_ok(hipMemcpy(d_su, su_fp16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp su");
        ok = ok && hip_ok(hipMemcpy(d_sv, sv_fp16.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice), "cp sv");
        if (d_act_mu) ok = ok && hip_ok(hipMemcpy(d_act_mu, act_mu.data(), K * sizeof(float), hipMemcpyHostToDevice), "cp act_mu");
        if (d_mean_bias) ok = ok && hip_ok(hipMemcpy(d_mean_bias, mean_bias_perm.data(), N * sizeof(float), hipMemcpyHostToDevice), "cp mean_bias");
        ok = ok && hip_ok(hipMemcpy(d_perm, row_perm.data(), N * sizeof(int32_t), hipMemcpyHostToDevice), "cp perm");
        ok = ok && hip_ok(hipMemcpy(d_tp, tp_biased.data(), tp_biased.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp tp");

        shelf::kernel::SrdLinearParams params{};
        params.input = d_a;
        params.swiglu_up = d_b;
        params.gdn_norm_weight = d_nw;
        params.gdn_norm_eps = eps;
        params.residual_output = d_res;
        params.norm_output = d_no;
        params.input_mode = shelf::kernel::SrdInputMode::RmsNorm;
        params.codes = d_codes;
        params.dense_codes = d_dense;
        params.scales = d_scales;
        params.su = d_su;
        params.sv = d_sv;
        params.act_mu = d_act_mu;
        params.mean_bias = d_mean_bias;
        params.row_perm = d_perm;
        params.tp_biased = d_tp;
        params.output = d_out;
        params.rows = 1u;
        params.out_features = N;
        params.in_features = K;
        params.dense_rows = dense_rows;
        params.had_k = 128u;
        params.had_n = 16u;
        params.dmode = 0u;
        params.input_row_stride = K;
        params.swiglu_up_row_stride = K;
        params.output_row_stride = N;
        params.output_dtype = out_bf16 ? shelf::kernel::SrdOutputDType::BF16
                                       : shelf::kernel::SrdOutputDType::F32;

        ok = ok && hip_ok(shelf::kernel::launch_linear_srd(params, nullptr), name);
        ok = ok && hip_ok(hipDeviceSynchronize(), "sync");
    }

    if (ok) {
        if (with_residual) {
            std::vector<uint16_t> got_res(K);
            ok = ok && hip_ok(hipMemcpy(got_res.data(), d_res, K * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h res");
            check(got_res == ref_res, "rms_m1 residual exact match");
        }
        if (with_norm_out) {
            std::vector<uint16_t> got_no(K);
            ok = ok && hip_ok(hipMemcpy(got_no.data(), d_no, K * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h norm_out");
            double max_n = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                max_n = std::max(max_n, std::fabs(static_cast<double>(bf16_to_f32(got_no[k])) -
                                                  static_cast<double>(bf16_to_f32(ref_norm[k]))));
            }
            check(max_n <= 0.02, "rms_m1 norm_out match");
        }
        std::vector<float> got(N);
        if (out_bf16) {
            std::vector<uint16_t> tmp(N);
            ok = ok && hip_ok(hipMemcpy(tmp.data(), d_out, N * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h out");
            for (uint32_t n = 0u; n < N; ++n) got[n] = bf16_to_f32(tmp[n]);
        } else {
            ok = ok && hip_ok(hipMemcpy(got.data(), d_out, N * sizeof(float), hipMemcpyDeviceToHost), "d2h out");
        }
        double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (uint32_t n = 0u; n < N; ++n) {
            const float ref_v = out_bf16 ? bf16_to_f32(shelf::f32_to_bf16_rne(ref_f32[n])) : ref_f32[n];
            const double diff = std::fabs(static_cast<double>(got[n]) - static_cast<double>(ref_v));
            max_abs = std::max(max_abs, diff);
            sum_sq_err += diff * diff;
            sum_sq_ref += static_cast<double>(ref_v) * static_cast<double>(ref_v);
        }
        const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
        const double tol = out_bf16 ? 1.5e-2 : 2e-3;
        if (rel_l2 > tol || !std::isfinite(rel_l2)) {
            std::printf("FAIL %s: rel_l2=%.6g max_abs=%.6g (tol=%.6g)\n", name, rel_l2, max_abs, tol);
            ++failed;
        } else {
            std::printf("PASS %s: rel_l2=%.3e max_abs=%.3e\n", name, rel_l2, max_abs);
        }
    }

    if (d_a) (void)hipFree(d_a);
    if (d_b) (void)hipFree(d_b);
    if (d_nw) (void)hipFree(d_nw);
    if (d_res) (void)hipFree(d_res);
    if (d_no) (void)hipFree(d_no);
    if (d_codes) (void)hipFree(d_codes);
    if (d_dense) (void)hipFree(d_dense);
    if (d_scales) (void)hipFree(d_scales);
    if (d_su) (void)hipFree(d_su);
    if (d_sv) (void)hipFree(d_sv);
    if (d_act_mu) (void)hipFree(d_act_mu);
    if (d_mean_bias) (void)hipFree(d_mean_bias);
    if (d_perm) (void)hipFree(d_perm);
    if (d_tp) (void)hipFree(d_tp);
    if (d_out) (void)hipFree(d_out);
}

void run_norm_multi_case(
    const char* name,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t count,
    bool with_residual,
    bool with_b_perm,
    bool with_norm_out,
    uint32_t seed,
    float input_scale = 1.0f,
    bool with_whitening = false) {
    using namespace shelf::quantization::srd;
    std::mt19937 rng(seed);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.003f);
    std::uniform_real_distribution<float> w_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<int> tp_dist(-64, 63);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);

    const uint32_t a_stride = K + 16u;
    const uint32_t b_stride = K + 24u;
    const uint32_t res_stride = K + 8u;
    const uint32_t no_stride = K + 16u;
    const uint32_t out_stride = N + 16u;
    const uint32_t dense_rows = 32u;
    const uint32_t k_blocks = K / 32u;
    const uint32_t n_rd = N - dense_rows;
    const float eps = 1e-6f;

    std::vector<uint16_t> a_bf16(static_cast<size_t>(M) * a_stride, 0u);
    std::vector<uint16_t> b_bf16(static_cast<size_t>(M) * b_stride, 0u);
    std::vector<uint16_t> nw_bf16(K, 0u);
    for (uint32_t k = 0u; k < K; ++k) nw_bf16[k] = shelf::f32_to_bf16_rne(w_dist(rng));
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            a_bf16[static_cast<size_t>(m) * a_stride + k] = shelf::f32_to_bf16_rne(x_dist(rng) * input_scale);
            b_bf16[static_cast<size_t>(m) * b_stride + k] = shelf::f32_to_bf16_rne(x_dist(rng) * input_scale);
        }
    }
    std::vector<int32_t> b_perm;
    if (with_b_perm) {
        b_perm.resize(K);
        std::iota(b_perm.begin(), b_perm.end(), 0);
        std::shuffle(b_perm.begin(), b_perm.end(), rng);
    }

    std::vector<uint16_t> ref_res(static_cast<size_t>(M) * K, 0u);
    std::vector<uint16_t> ref_norm(static_cast<size_t>(M) * K, 0u);
    std::vector<uint16_t> b_perm_row(K);
    for (uint32_t m = 0u; m < M; ++m) {
        if (with_residual && with_b_perm) {
            for (uint32_t k = 0u; k < K; ++k) {
                b_perm_row[static_cast<size_t>(b_perm[k])] = b_bf16[static_cast<size_t>(m) * b_stride + k];
            }
        }
        double sum_sq = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            float v = bf16_to_f32(a_bf16[static_cast<size_t>(m) * a_stride + k]);
            if (with_residual) {
                const float bv = bf16_to_f32(with_b_perm ? b_perm_row[k] : b_bf16[static_cast<size_t>(m) * b_stride + k]);
                const uint16_t rv = shelf::f32_to_bf16_rne(v + bv);
                ref_res[static_cast<size_t>(m) * K + k] = rv;
                v = bf16_to_f32(rv);
            }
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(K) + static_cast<double>(eps)));
        for (uint32_t k = 0u; k < K; ++k) {
            const float v = bf16_to_f32(with_residual ? ref_res[static_cast<size_t>(m) * K + k]
                                                      : a_bf16[static_cast<size_t>(m) * a_stride + k]);
            ref_norm[static_cast<size_t>(m) * K + k] =
                shelf::f32_to_bf16_rne((v * inv) * (1.0f + bf16_to_f32(nw_bf16[k])));
        }
    }

    std::vector<int32_t> tp_biased(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            packed |= (static_cast<uint32_t>(tp_dist(rng) + 128) & 0xFFu) << (b * 8u);
        }
        tp_biased[i] = static_cast<int32_t>(packed);
    }

    std::vector<uint32_t> raw_codes(static_cast<size_t>(n_rd) * k_blocks * 4u);
    for (auto& v : raw_codes) v = u32_dist(rng);
    std::vector<int8_t> raw_dense(static_cast<size_t>(dense_rows) * K);
    for (auto& v : raw_dense) v = static_cast<int8_t>(i8_dist(rng));
    std::vector<uint16_t> scales_fp16(N), sv_fp16(N);
    for (uint32_t i = 0u; i < N; ++i) scales_fp16[i] = f32_to_fp16(scale_dist(rng));
    for (uint32_t n = 0u; n < N; ++n) sv_fp16[n] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
    std::vector<int64_t> inv_row_perm(N);
    std::iota(inv_row_perm.begin(), inv_row_perm.end(), 0);
    std::shuffle(inv_row_perm.begin(), inv_row_perm.end(), rng);
    std::vector<int32_t> row_perm(N);
    for (uint32_t orig_n = 0u; orig_n < N; ++orig_n) {
        row_perm[static_cast<size_t>(inv_row_perm[orig_n])] = static_cast<int32_t>(orig_n);
    }
    std::vector<uint32_t> tiled_codes(raw_codes.size());
    if (n_rd > 0u) srd_repack_payload_to_tiles(raw_codes.data(), tiled_codes.data(), n_rd, k_blocks);
    std::vector<uint8_t> tiled_dense(raw_dense.size());
    if (dense_rows > 0u) srd_repack_dense_to_tiles(raw_dense.data(), tiled_dense.data(), dense_rows, K);

    std::vector<uint16_t> su_planes[3];
    std::vector<float> mu_planes[3];
    std::vector<float> mb_planes[3];
    std::vector<float> ref_planes[3];
    for (uint32_t p = 0u; p < count; ++p) {
        su_planes[p].resize(K);
        for (uint32_t k = 0u; k < K; ++k) su_planes[p][k] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
        if (with_whitening) {
            mu_planes[p].resize(K);
            for (uint32_t k = 0u; k < K; ++k) mu_planes[p][k] = x_dist(rng) * 0.4f + 0.1f;
            std::vector<float> mb_orig(N);
            for (uint32_t n = 0u; n < N; ++n) mb_orig[n] = x_dist(rng) * 1.5f;
            mb_planes[p].resize(N);
            for (uint32_t i = 0u; i < N; ++i) mb_planes[p][i] = mb_orig[static_cast<uint32_t>(row_perm[i])];
        }
        cpu_reference(ref_norm, raw_codes, raw_dense, scales_fp16, su_planes[p], sv_fp16,
                      inv_row_perm, tp_biased, M, N, K, dense_rows, 128u, 16u, 0u, K, ref_planes[p],
                      with_whitening ? &mu_planes[p] : nullptr,
                      with_whitening ? &mb_planes[p] : nullptr);
    }

    uint16_t *d_a = nullptr, *d_b = nullptr, *d_nw = nullptr, *d_res = nullptr, *d_no = nullptr;
    int32_t* d_bperm = nullptr;
    uint16_t *d_su[3] = {nullptr, nullptr, nullptr};
    float *d_mu[3] = {nullptr, nullptr, nullptr};
    float *d_mb[3] = {nullptr, nullptr, nullptr};
    int8_t* d_xq[3] = {nullptr, nullptr, nullptr};
    float* d_sa[3] = {nullptr, nullptr, nullptr};
    uint16_t* d_out[3] = {nullptr, nullptr, nullptr};
    uint32_t* d_codes = nullptr;
    int8_t *d_dense = nullptr, *d_wshuf = nullptr;
    uint16_t *d_scales = nullptr, *d_sv = nullptr;
    int32_t *d_perm = nullptr, *d_tp = nullptr;
    uint8_t* d_accum = nullptr;

    const uint64_t ctl_stride = (((static_cast<uint64_t>(N / 128u) * 3ull + 256ull) * 4ull) + 255ull) & ~255ull;
    const uint64_t total_ctl = static_cast<uint64_t>(count) * ctl_stride;
    const uint64_t accum_bytes = total_ctl + static_cast<uint64_t>(M) * N * sizeof(uint16_t) + 4096ull;
    const uint64_t wshuf_bytes = static_cast<uint64_t>(N) * K;

    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d_a, a_bf16.size() * sizeof(uint16_t)), "malloc a");
    if (with_residual) {
        ok = ok && hip_ok(hipMalloc(&d_b, b_bf16.size() * sizeof(uint16_t)), "malloc b");
        ok = ok && hip_ok(hipMalloc(&d_res, static_cast<size_t>(M) * res_stride * sizeof(uint16_t)), "malloc res");
    }
    if (with_b_perm) ok = ok && hip_ok(hipMalloc(&d_bperm, K * sizeof(int32_t)), "malloc bperm");
    if (with_norm_out) ok = ok && hip_ok(hipMalloc(&d_no, static_cast<size_t>(M) * no_stride * sizeof(uint16_t)), "malloc no");
    ok = ok && hip_ok(hipMalloc(&d_nw, K * sizeof(uint16_t)), "malloc nw");
    ok = ok && hip_ok(hipMalloc(&d_codes, tiled_codes.size() * sizeof(uint32_t)), "malloc codes");
    ok = ok && hip_ok(hipMalloc(&d_dense, tiled_dense.size()), "malloc dense");
    ok = ok && hip_ok(hipMalloc(&d_scales, N * sizeof(uint16_t)), "malloc scales");
    ok = ok && hip_ok(hipMalloc(&d_sv, N * sizeof(uint16_t)), "malloc sv");
    ok = ok && hip_ok(hipMalloc(&d_perm, N * sizeof(int32_t)), "malloc perm");
    ok = ok && hip_ok(hipMalloc(&d_tp, tp_biased.size() * sizeof(int32_t)), "malloc tp");
    ok = ok && hip_ok(hipMalloc(&d_wshuf, wshuf_bytes), "malloc wshuf");
    ok = ok && hip_ok(hipMalloc(&d_accum, accum_bytes), "malloc accum");
    ok = ok && hip_ok(hipMemset(d_accum, 0xA5, accum_bytes), "poison accum");
    for (uint32_t p = 0u; p < count; ++p) {
        ok = ok && hip_ok(hipMalloc(&d_su[p], K * sizeof(uint16_t)), "malloc su");
        if (with_whitening) {
            ok = ok && hip_ok(hipMalloc(&d_mu[p], K * sizeof(float)), "malloc mu");
            ok = ok && hip_ok(hipMalloc(&d_mb[p], N * sizeof(float)), "malloc mb");
        }
        ok = ok && hip_ok(hipMalloc(&d_xq[p], static_cast<size_t>(M) * K), "malloc xq");
        ok = ok && hip_ok(hipMalloc(&d_sa[p], static_cast<size_t>(M) * sizeof(float)), "malloc sa");
        ok = ok && hip_ok(hipMalloc(&d_out[p], static_cast<size_t>(M) * out_stride * sizeof(uint16_t)), "malloc out");
    }

    if (ok) {
        ok = ok && hip_ok(hipMemcpy(d_a, a_bf16.data(), a_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "cp a");
        if (with_residual) ok = ok && hip_ok(hipMemcpy(d_b, b_bf16.data(), b_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "cp b");
        if (with_b_perm) ok = ok && hip_ok(hipMemcpy(d_bperm, b_perm.data(), K * sizeof(int32_t), hipMemcpyHostToDevice), "cp bperm");
        ok = ok && hip_ok(hipMemcpy(d_nw, nw_bf16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp nw");
        ok = ok && hip_ok(hipMemcpy(d_codes, tiled_codes.data(), tiled_codes.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp codes");
        ok = ok && hip_ok(hipMemcpy(d_dense, tiled_dense.data(), tiled_dense.size(), hipMemcpyHostToDevice), "cp dense");
        ok = ok && hip_ok(hipMemcpy(d_scales, scales_fp16.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice), "cp scales");
        ok = ok && hip_ok(hipMemcpy(d_sv, sv_fp16.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice), "cp sv");
        ok = ok && hip_ok(hipMemcpy(d_perm, row_perm.data(), N * sizeof(int32_t), hipMemcpyHostToDevice), "cp perm");
        ok = ok && hip_ok(hipMemcpy(d_tp, tp_biased.data(), tp_biased.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp tp");
        for (uint32_t p = 0u; p < count; ++p) {
            ok = ok && hip_ok(hipMemcpy(d_su[p], su_planes[p].data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp su");
            if (d_mu[p]) ok = ok && hip_ok(hipMemcpy(d_mu[p], mu_planes[p].data(), K * sizeof(float), hipMemcpyHostToDevice), "cp mu");
            if (d_mb[p]) ok = ok && hip_ok(hipMemcpy(d_mb[p], mb_planes[p].data(), N * sizeof(float), hipMemcpyHostToDevice), "cp mb");
        }

        shelf::kernel::SrdMultiNormParams mp{};
        mp.input_a = d_a;
        mp.input_b = d_b;
        mp.b_row_perm = d_bperm;
        mp.residual_output = d_res;
        mp.norm_weight = d_nw;
        mp.norm_output = d_no;
        mp.eps = eps;
        mp.a_row_stride = a_stride;
        mp.b_row_stride = b_stride;
        mp.residual_row_stride = res_stride;
        mp.norm_out_row_stride = no_stride;
        mp.rows = M;
        mp.features = K;
        mp.plane_count = count;
        mp.reset_ctl = reinterpret_cast<uint32_t*>(d_accum);
        mp.reset_ctl_words = static_cast<uint32_t>(total_ctl / sizeof(uint32_t));
        for (uint32_t p = 0u; p < count; ++p) {
            mp.planes[p] = {d_su[p], d_mu[p], 128u, d_xq[p], d_sa[p]};
        }
        ok = ok && hip_ok(shelf::kernel::launch_srd_norm_rotate_quant_multi(mp, nullptr), name);

        for (uint32_t p = 0u; p < count && ok; ++p) {
            shelf::kernel::SrdLinearParams lp{};
            lp.input = d_a;
            lp.codes = d_codes;
            lp.dense_codes = d_dense;
            lp.scales = d_scales;
            lp.su = d_su[p];
            lp.sv = d_sv;
            lp.act_mu = d_mu[p];
            lp.mean_bias = d_mb[p];
            lp.row_perm = d_perm;
            lp.tp_biased = d_tp;
            lp.output = d_out[p];
            lp.x_q_scratch = d_xq[p];
            lp.scale_a_scratch = d_sa[p];
            lp.wshuf_scratch = d_wshuf;
            lp.wshuf_scratch_bytes = wshuf_bytes;
            const uint64_t off = static_cast<uint64_t>(p) * ctl_stride;
            lp.gemmd_ctl_scratch = reinterpret_cast<uint32_t*>(d_accum + off);
            lp.gemmd_ctl_scratch_bytes = accum_bytes - off;
            lp.gemmd_ctl_reserved_bytes = static_cast<uint64_t>(count - p) * ctl_stride;
            lp.skip_input_quant = true;
            lp.rows = M;
            lp.out_features = N;
            lp.in_features = K;
            lp.dense_rows = dense_rows;
            lp.had_k = 128u;
            lp.had_n = 16u;
            lp.dmode = 0u;
            lp.input_row_stride = a_stride;
            lp.output_row_stride = out_stride;
            lp.output_dtype = shelf::kernel::SrdOutputDType::BF16;
            ok = ok && hip_ok(shelf::kernel::launch_linear_srd(lp, nullptr), name);
        }
        ok = ok && hip_ok(hipDeviceSynchronize(), "sync");
    }

    if (ok) {
        if (with_residual) {
            std::vector<uint16_t> got_res(static_cast<size_t>(M) * res_stride);
            ok = ok && hip_ok(hipMemcpy(got_res.data(), d_res, got_res.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h res");
            bool res_eq = true;
            for (uint32_t m = 0u; m < M && res_eq; ++m) {
                for (uint32_t k = 0u; k < K; ++k) {
                    if (got_res[static_cast<size_t>(m) * res_stride + k] != ref_res[static_cast<size_t>(m) * K + k]) {
                        res_eq = false;
                        break;
                    }
                }
            }
            check(res_eq, "norm_multi residual exact match");
        }
        double worst_rel = 0.0, worst_abs = 0.0;
        for (uint32_t p = 0u; p < count; ++p) {
            std::vector<uint16_t> tmp(static_cast<size_t>(M) * out_stride);
            ok = ok && hip_ok(hipMemcpy(tmp.data(), d_out[p], tmp.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h out");
            double sum_sq_err = 0.0, sum_sq_ref = 0.0;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    const float got_v = bf16_to_f32(tmp[static_cast<size_t>(m) * out_stride + n]);
                    const float ref_v = bf16_to_f32(shelf::f32_to_bf16_rne(ref_planes[p][static_cast<size_t>(m) * N + n]));
                    const double diff = std::fabs(static_cast<double>(got_v) - static_cast<double>(ref_v));
                    worst_abs = std::max(worst_abs, diff);
                    sum_sq_err += diff * diff;
                    sum_sq_ref += static_cast<double>(ref_v) * static_cast<double>(ref_v);
                }
            }
            const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
            worst_rel = std::max(worst_rel, rel_l2);
        }
        if (worst_rel > 1.5e-2 || !std::isfinite(worst_rel)) {
            std::printf("FAIL %s: rel_l2=%.6g max_abs=%.6g\n", name, worst_rel, worst_abs);
            ++failed;
        } else {
            std::printf("PASS %s: rel_l2=%.3e max_abs=%.3e\n", name, worst_rel, worst_abs);
        }
    }

    if (d_a) (void)hipFree(d_a);
    if (d_b) (void)hipFree(d_b);
    if (d_bperm) (void)hipFree(d_bperm);
    if (d_nw) (void)hipFree(d_nw);
    if (d_res) (void)hipFree(d_res);
    if (d_no) (void)hipFree(d_no);
    if (d_codes) (void)hipFree(d_codes);
    if (d_dense) (void)hipFree(d_dense);
    if (d_scales) (void)hipFree(d_scales);
    if (d_sv) (void)hipFree(d_sv);
    if (d_perm) (void)hipFree(d_perm);
    if (d_tp) (void)hipFree(d_tp);
    if (d_wshuf) (void)hipFree(d_wshuf);
    if (d_accum) (void)hipFree(d_accum);
    for (uint32_t p = 0u; p < count; ++p) {
        if (d_su[p]) (void)hipFree(d_su[p]);
        if (d_mu[p]) (void)hipFree(d_mu[p]);
        if (d_mb[p]) (void)hipFree(d_mb[p]);
        if (d_xq[p]) (void)hipFree(d_xq[p]);
        if (d_sa[p]) (void)hipFree(d_sa[p]);
        if (d_out[p]) (void)hipFree(d_out[p]);
    }
}

void run_rms_m1_multi_case(
    const char* name,
    uint32_t count,
    const uint32_t Ns[3],
    uint32_t K,
    uint32_t dmode,
    bool with_residual,
    bool with_norm_out,
    bool out_bf16,
    uint32_t seed,
    float input_scale = 1.0f,
    bool with_whitening = false,
    bool all_dense = false) {
    using namespace shelf::quantization::srd;
    std::mt19937 rng(seed);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.003f);
    std::uniform_real_distribution<float> w_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<int> tp_dist(-64, 63);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);

    const uint32_t k_blocks = K / 32u;
    const float eps = 1e-6f;

    std::vector<uint16_t> a_bf16(K), b_bf16(K), nw_bf16(K);
    for (uint32_t k = 0u; k < K; ++k) {
        a_bf16[k] = shelf::f32_to_bf16_rne(x_dist(rng) * input_scale);
        b_bf16[k] = shelf::f32_to_bf16_rne(x_dist(rng) * input_scale);
        nw_bf16[k] = shelf::f32_to_bf16_rne(w_dist(rng));
    }

    std::vector<uint16_t> ref_res(K), ref_norm(K);
    double sum_sq = 0.0;
    for (uint32_t k = 0u; k < K; ++k) {
        float v = bf16_to_f32(a_bf16[k]);
        if (with_residual) {
            const uint16_t rv = shelf::f32_to_bf16_rne(v + bf16_to_f32(b_bf16[k]));
            ref_res[k] = rv;
            v = bf16_to_f32(rv);
        }
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt(sum_sq / static_cast<double>(K) + static_cast<double>(eps)));
    for (uint32_t k = 0u; k < K; ++k) {
        const float v = bf16_to_f32(with_residual ? ref_res[k] : a_bf16[k]);
        ref_norm[k] = shelf::f32_to_bf16_rne((v * inv_rms) * (1.0f + bf16_to_f32(nw_bf16[k])));
    }

    std::vector<int32_t> tp_biased(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            packed |= (static_cast<uint32_t>(tp_dist(rng) + 128) & 0xFFu) << (b * 8u);
        }
        tp_biased[i] = static_cast<int32_t>(packed);
    }

    struct ProjData {
        uint32_t N = 0u;
        uint32_t dense_rows = 0u;
        std::vector<uint32_t> tiled_codes;
        std::vector<uint8_t> tiled_dense;
        std::vector<uint16_t> scales, su, sv;
        std::vector<float> act_mu, mean_bias;
        std::vector<int32_t> perm;
        std::vector<float> ref_f32;
        uint32_t* d_codes = nullptr;
        int8_t* d_dense = nullptr;
        uint16_t *d_scales = nullptr, *d_su = nullptr, *d_sv = nullptr;
        float *d_act_mu = nullptr, *d_mean_bias = nullptr;
        int32_t* d_perm = nullptr;
        void* d_out = nullptr;
    };
    ProjData pd[3]{};
    const size_t out_elem = out_bf16 ? sizeof(uint16_t) : sizeof(float);

    for (uint32_t p = 0u; p < count; ++p) {
        pd[p].N = Ns[p];
        pd[p].dense_rows = all_dense ? Ns[p] : ((Ns[p] >= 64u) ? 32u : 0u);
        const uint32_t n_rd = pd[p].N - pd[p].dense_rows;
        std::vector<uint32_t> raw_codes(static_cast<size_t>(n_rd) * k_blocks * 4u);
        for (auto& v : raw_codes) v = u32_dist(rng);
        std::vector<int8_t> raw_dense(static_cast<size_t>(pd[p].dense_rows) * K);
        for (auto& v : raw_dense) v = static_cast<int8_t>(i8_dist(rng));
        pd[p].scales.resize(pd[p].N);
        pd[p].su.resize(K);
        pd[p].sv.resize(pd[p].N);
        for (uint32_t i = 0u; i < pd[p].N; ++i) pd[p].scales[i] = f32_to_fp16(scale_dist(rng));
        for (uint32_t k = 0u; k < K; ++k) pd[p].su[k] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
        for (uint32_t n = 0u; n < pd[p].N; ++n) pd[p].sv[n] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
        std::vector<int64_t> inv_perm(pd[p].N);
        std::iota(inv_perm.begin(), inv_perm.end(), 0);
        std::shuffle(inv_perm.begin(), inv_perm.end(), rng);
        pd[p].perm.resize(pd[p].N);
        for (uint32_t orig_n = 0u; orig_n < pd[p].N; ++orig_n) {
            pd[p].perm[static_cast<size_t>(inv_perm[orig_n])] = static_cast<int32_t>(orig_n);
        }
        if (with_whitening) {
            pd[p].act_mu.resize(K);
            for (uint32_t k = 0u; k < K; ++k) pd[p].act_mu[k] = x_dist(rng) * 0.4f + 0.1f;
            std::vector<float> mb_orig(pd[p].N);
            for (uint32_t n = 0u; n < pd[p].N; ++n) mb_orig[n] = x_dist(rng) * 1.5f;
            pd[p].mean_bias.resize(pd[p].N);
            for (uint32_t i = 0u; i < pd[p].N; ++i) {
                pd[p].mean_bias[i] = mb_orig[static_cast<uint32_t>(pd[p].perm[i])];
            }
        }
        cpu_reference(ref_norm, raw_codes, raw_dense, pd[p].scales, pd[p].su, pd[p].sv,
                      inv_perm, tp_biased, 1u, pd[p].N, K, pd[p].dense_rows, 128u, 16u, dmode, K,
                      pd[p].ref_f32,
                      with_whitening ? &pd[p].act_mu : nullptr,
                      with_whitening ? &pd[p].mean_bias : nullptr);
        pd[p].tiled_codes.resize(raw_codes.size());
        if (n_rd > 0u) srd_repack_payload_to_tiles(raw_codes.data(), pd[p].tiled_codes.data(), n_rd, k_blocks);
        pd[p].tiled_dense.resize(raw_dense.size());
        if (pd[p].dense_rows > 0u) srd_repack_dense_to_tiles(raw_dense.data(), pd[p].tiled_dense.data(), pd[p].dense_rows, K);
    }

    uint16_t *d_a = nullptr, *d_b = nullptr, *d_nw = nullptr, *d_res = nullptr, *d_no = nullptr;
    int32_t* d_tp = nullptr;
    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d_a, K * sizeof(uint16_t)), "malloc a");
    if (with_residual) {
        ok = ok && hip_ok(hipMalloc(&d_b, K * sizeof(uint16_t)), "malloc b");
        ok = ok && hip_ok(hipMalloc(&d_res, K * sizeof(uint16_t)), "malloc res");
    }
    if (with_norm_out) ok = ok && hip_ok(hipMalloc(&d_no, K * sizeof(uint16_t)), "malloc no");
    ok = ok && hip_ok(hipMalloc(&d_nw, K * sizeof(uint16_t)), "malloc nw");
    ok = ok && hip_ok(hipMalloc(&d_tp, tp_biased.size() * sizeof(int32_t)), "malloc tp");
    for (uint32_t p = 0u; p < count; ++p) {
        if (!pd[p].tiled_codes.empty())
            ok = ok && hip_ok(hipMalloc(&pd[p].d_codes, pd[p].tiled_codes.size() * sizeof(uint32_t)), "malloc codes");
        if (!pd[p].tiled_dense.empty())
            ok = ok && hip_ok(hipMalloc(&pd[p].d_dense, pd[p].tiled_dense.size()), "malloc dense");
        ok = ok && hip_ok(hipMalloc(&pd[p].d_scales, pd[p].N * sizeof(uint16_t)), "malloc scales");
        ok = ok && hip_ok(hipMalloc(&pd[p].d_su, K * sizeof(uint16_t)), "malloc su");
        ok = ok && hip_ok(hipMalloc(&pd[p].d_sv, pd[p].N * sizeof(uint16_t)), "malloc sv");
        if (with_whitening) {
            ok = ok && hip_ok(hipMalloc(&pd[p].d_act_mu, K * sizeof(float)), "malloc act_mu");
            ok = ok && hip_ok(hipMalloc(&pd[p].d_mean_bias, pd[p].N * sizeof(float)), "malloc mean_bias");
        }
        ok = ok && hip_ok(hipMalloc(&pd[p].d_perm, pd[p].N * sizeof(int32_t)), "malloc perm");
        ok = ok && hip_ok(hipMalloc(&pd[p].d_out, pd[p].N * out_elem), "malloc out");
    }

    if (ok) {
        ok = ok && hip_ok(hipMemcpy(d_a, a_bf16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp a");
        if (with_residual) ok = ok && hip_ok(hipMemcpy(d_b, b_bf16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp b");
        ok = ok && hip_ok(hipMemcpy(d_nw, nw_bf16.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp nw");
        ok = ok && hip_ok(hipMemcpy(d_tp, tp_biased.data(), tp_biased.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp tp");
        shelf::kernel::SrdM1MultiParams mp{};
        mp.input_a = d_a;
        mp.input_b = d_b;
        mp.residual_output = d_res;
        mp.norm_weight = d_nw;
        mp.norm_output = d_no;
        mp.eps = eps;
        mp.tp_biased = d_tp;
        mp.in_features = K;
        mp.dmode = dmode;
        mp.proj_count = count;
        for (uint32_t p = 0u; p < count; ++p) {
            if (pd[p].d_codes)
                ok = ok && hip_ok(hipMemcpy(pd[p].d_codes, pd[p].tiled_codes.data(), pd[p].tiled_codes.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp codes");
            if (pd[p].d_dense)
                ok = ok && hip_ok(hipMemcpy(pd[p].d_dense, pd[p].tiled_dense.data(), pd[p].tiled_dense.size(), hipMemcpyHostToDevice), "cp dense");
            ok = ok && hip_ok(hipMemcpy(pd[p].d_scales, pd[p].scales.data(), pd[p].N * sizeof(uint16_t), hipMemcpyHostToDevice), "cp scales");
            ok = ok && hip_ok(hipMemcpy(pd[p].d_su, pd[p].su.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice), "cp su");
            ok = ok && hip_ok(hipMemcpy(pd[p].d_sv, pd[p].sv.data(), pd[p].N * sizeof(uint16_t), hipMemcpyHostToDevice), "cp sv");
            if (pd[p].d_act_mu)
                ok = ok && hip_ok(hipMemcpy(pd[p].d_act_mu, pd[p].act_mu.data(), K * sizeof(float), hipMemcpyHostToDevice), "cp act_mu");
            if (pd[p].d_mean_bias)
                ok = ok && hip_ok(hipMemcpy(pd[p].d_mean_bias, pd[p].mean_bias.data(), pd[p].N * sizeof(float), hipMemcpyHostToDevice), "cp mean_bias");
            ok = ok && hip_ok(hipMemcpy(pd[p].d_perm, pd[p].perm.data(), pd[p].N * sizeof(int32_t), hipMemcpyHostToDevice), "cp perm");
            mp.projs[p].codes = pd[p].d_codes;
            mp.projs[p].dense_codes = pd[p].d_dense;
            mp.projs[p].scales = pd[p].d_scales;
            mp.projs[p].su = pd[p].d_su;
            mp.projs[p].sv = pd[p].d_sv;
            mp.projs[p].act_mu = pd[p].d_act_mu;
            mp.projs[p].mean_bias = pd[p].d_mean_bias;
            mp.projs[p].row_perm = pd[p].d_perm;
            mp.projs[p].output = pd[p].d_out;
            mp.projs[p].out_features = pd[p].N;
            mp.projs[p].dense_rows = pd[p].dense_rows;
            mp.projs[p].had_k = 128u;
            mp.projs[p].had_n = 16u;
            mp.projs[p].output_dtype = out_bf16 ? shelf::kernel::SrdOutputDType::BF16
                                                : shelf::kernel::SrdOutputDType::F32;
        }
        ok = ok && hip_ok(shelf::kernel::launch_srd_norm_decode_m1_multi(mp, nullptr), name);
        ok = ok && hip_ok(hipDeviceSynchronize(), "sync");
    }

    if (ok) {
        if (with_residual) {
            std::vector<uint16_t> got_res(K);
            ok = ok && hip_ok(hipMemcpy(got_res.data(), d_res, K * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h res");
            check(got_res == ref_res, "rms_m1_multi residual exact match");
        }
        if (with_norm_out) {
            std::vector<uint16_t> got_no(K);
            ok = ok && hip_ok(hipMemcpy(got_no.data(), d_no, K * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h norm_out");
            double max_n = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                max_n = std::max(max_n, std::fabs(static_cast<double>(bf16_to_f32(got_no[k])) -
                                                  static_cast<double>(bf16_to_f32(ref_norm[k]))));
            }
            check(max_n <= 0.02, "rms_m1_multi norm_out match");
        }
        double worst_rel = 0.0, worst_abs = 0.0;
        for (uint32_t p = 0u; p < count; ++p) {
            std::vector<float> got(pd[p].N);
            if (out_bf16) {
                std::vector<uint16_t> tmp(pd[p].N);
                ok = ok && hip_ok(hipMemcpy(tmp.data(), pd[p].d_out, pd[p].N * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h out");
                for (uint32_t n = 0u; n < pd[p].N; ++n) got[n] = bf16_to_f32(tmp[n]);
            } else {
                ok = ok && hip_ok(hipMemcpy(got.data(), pd[p].d_out, pd[p].N * sizeof(float), hipMemcpyDeviceToHost), "d2h out");
            }
            double sum_sq_err = 0.0, sum_sq_ref = 0.0;
            for (uint32_t n = 0u; n < pd[p].N; ++n) {
                const float ref_v = out_bf16 ? bf16_to_f32(shelf::f32_to_bf16_rne(pd[p].ref_f32[n])) : pd[p].ref_f32[n];
                const double diff = std::fabs(static_cast<double>(got[n]) - static_cast<double>(ref_v));
                worst_abs = std::max(worst_abs, diff);
                sum_sq_err += diff * diff;
                sum_sq_ref += static_cast<double>(ref_v) * static_cast<double>(ref_v);
            }
            worst_rel = std::max(worst_rel, std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12)));
        }
        const double tol = out_bf16 ? 1.5e-2 : 2e-3;
        if (worst_rel > tol || !std::isfinite(worst_rel)) {
            std::printf("FAIL %s: rel_l2=%.6g max_abs=%.6g (tol=%.6g)\n", name, worst_rel, worst_abs, tol);
            ++failed;
        } else {
            std::printf("PASS %s: rel_l2=%.3e max_abs=%.3e\n", name, worst_rel, worst_abs);
        }
    }

    if (d_a) (void)hipFree(d_a);
    if (d_b) (void)hipFree(d_b);
    if (d_nw) (void)hipFree(d_nw);
    if (d_res) (void)hipFree(d_res);
    if (d_no) (void)hipFree(d_no);
    if (d_tp) (void)hipFree(d_tp);
    for (uint32_t p = 0u; p < count; ++p) {
        if (pd[p].d_codes) (void)hipFree(pd[p].d_codes);
        if (pd[p].d_dense) (void)hipFree(pd[p].d_dense);
        if (pd[p].d_scales) (void)hipFree(pd[p].d_scales);
        if (pd[p].d_su) (void)hipFree(pd[p].d_su);
        if (pd[p].d_sv) (void)hipFree(pd[p].d_sv);
        if (pd[p].d_act_mu) (void)hipFree(pd[p].d_act_mu);
        if (pd[p].d_mean_bias) (void)hipFree(pd[p].d_mean_bias);
        if (pd[p].d_perm) (void)hipFree(pd[p].d_perm);
        if (pd[p].d_out) (void)hipFree(pd[p].d_out);
    }
}

}

void run_srdt_v3_case(
    const char* name,
    uint32_t M,
    uint32_t n_den,
    uint32_t n_mid,
    uint32_t n_base,
    uint32_t K,
    uint32_t base_bits,
    uint32_t had_k,
    uint32_t had_n,
    bool with_perm,
    bool out_bf16,
    uint32_t seed,
    bool two_pass_h128 = false,
    bool with_wshuf = false,
    shelf::kernel::SrdInputMode in_mode = shelf::kernel::SrdInputMode::Direct,
    int ctl_mode = 0,
    bool with_swiglu_perm = false) {
    using namespace shelf::quantization::srd;
    using namespace shelf::kernel;
    const uint32_t N = n_den + n_mid + n_base;
    const uint64_t pay_bytes = srdt_v3_payload_bytes(K, n_den, n_mid, n_base, base_bits);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> x_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.25f);
    std::uniform_int_distribution<int> tp_dist(-64, 63);
    std::uniform_int_distribution<uint32_t> u8_dist(0u, 255u);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    std::vector<uint16_t> x_bf16(static_cast<size_t>(M) * K);
    std::vector<float> x_f32(static_cast<size_t>(M) * K);
    std::vector<uint16_t> aux_bf16(static_cast<size_t>(M) * K);
    for (size_t i = 0u; i < x_bf16.size(); ++i) {
        const float xv = x_dist(rng);
        x_f32[i] = xv;
        x_bf16[i] = shelf::f32_to_bf16_rne(xv);
        aux_bf16[i] = shelf::f32_to_bf16_rne(x_dist(rng));
    }

    std::vector<int32_t> tp_biased(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t v = static_cast<uint32_t>(tp_dist(rng) + 128);
            packed |= (v & 0xFFu) << (b * 8u);
        }
        tp_biased[i] = static_cast<int32_t>(packed);
    }

    std::vector<uint8_t> payload(static_cast<size_t>(pay_bytes));
    for (auto& b : payload) b = static_cast<uint8_t>(u8_dist(rng));

    std::vector<uint16_t> scales_fp16(N);
    for (uint32_t i = 0u; i < N; ++i) scales_fp16[i] = f32_to_fp16(sc_dist(rng));

    std::vector<uint16_t> su_fp16(K);
    for (uint32_t k = 0u; k < K; ++k) su_fp16[k] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);

    std::vector<uint16_t> sv_fp16(N);
    for (uint32_t n = 0u; n < N; ++n) sv_fp16[n] = f32_to_fp16((sign_dist(rng) ? 1.0f : -1.0f) * sc_dist(rng));

    std::vector<int64_t> inv_row_perm;
    std::vector<int32_t> row_perm;
    if (with_perm) {
        inv_row_perm.resize(N);
        std::iota(inv_row_perm.begin(), inv_row_perm.end(), 0);
        std::shuffle(inv_row_perm.begin(), inv_row_perm.end(), rng);
        row_perm.resize(N);
        check(srd_invert_row_perm(inv_row_perm.data(), row_perm.data(), N), "v3 invert_row_perm");
    }

    std::vector<int32_t> gate_perm;
    std::vector<int32_t> up_perm;
    std::vector<uint16_t> x_unperm(x_bf16.size());
    std::vector<uint16_t> aux_unperm(aux_bf16.size());
    if (with_swiglu_perm) {
        gate_perm.resize(K);
        up_perm.resize(K);
        std::iota(gate_perm.begin(), gate_perm.end(), 0);
        std::iota(up_perm.begin(), up_perm.end(), 0);
        std::shuffle(gate_perm.begin(), gate_perm.end(), rng);
        std::shuffle(up_perm.begin(), up_perm.end(), rng);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                x_unperm[static_cast<size_t>(m) * K + static_cast<uint32_t>(gate_perm[k])] =
                    x_bf16[static_cast<size_t>(m) * K + k];
                aux_unperm[static_cast<size_t>(m) * K + static_cast<uint32_t>(up_perm[k])] =
                    aux_bf16[static_cast<size_t>(m) * K + k];
            }
        }
    }

    std::vector<int8_t> w_i8(static_cast<size_t>(N) * K);
    srdt_v3_decode_3band_cpu(payload.data(), tp_biased.data(), K, n_den, n_mid, n_base, base_bits, w_i8.data());

    std::vector<float> ref_f32(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> x_rot(K);
    std::vector<float> x_tmp(K);
    std::vector<int8_t> x_q(K);
    std::vector<float> y_perm(N);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            const size_t idx = static_cast<size_t>(m) * K + k;
            float v = 0.0f;
            if (in_mode == SrdInputMode::Swiglu) {
                const float g = bf16_to_f32(with_swiglu_perm ? x_unperm[idx] : x_bf16[idx]);
                const float u = bf16_to_f32(with_swiglu_perm ? aux_unperm[idx] : aux_bf16[idx]);
                const float act = g / (1.0f + std::exp(-g));
                v = bf16_to_f32(shelf::f32_to_bf16_rne(u * act));
            } else if (in_mode == SrdInputMode::AttnGate) {
                const float ctx = x_f32[idx];
                const float g = bf16_to_f32(aux_bf16[idx]);
                v = bf16_to_f32(shelf::f32_to_bf16_rne(ctx * (1.0f / (1.0f + std::exp(-g)))));
            } else {
                v = bf16_to_f32(x_bf16[idx]);
            }
            if (had_k > 1u) v *= fp16_to_f32(su_fp16[k]);
            x_rot[k] = v;
        }
        if (had_k > 1u) {
            for (uint32_t b = 0u; b < K; b += had_k) fwht_sylvester(x_rot.data() + b, had_k);
            if (two_pass_h128) {
                const uint32_t B = K / 128u;
                for (uint32_t b = 0u; b < B; ++b) {
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const float c = std::clamp(x_rot[b * 128u + j], -65504.0f, 65504.0f);
                        x_tmp[j * B + b] = fp16_to_f32(f32_to_fp16(c));
                    }
                }
                for (uint32_t b = 0u; b < K; b += 128u) fwht_sylvester(x_tmp.data() + b, 128u);
                for (uint32_t k = 0u; k < K; ++k) {
                    const float c = std::clamp(x_tmp[k], -65504.0f, 65504.0f);
                    x_rot[k] = fp16_to_f32(f32_to_fp16(c));
                }
            }
        }
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(x_rot[k]));
        amax = std::max(amax, 1e-8f);
        const float sa = amax / 127.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const float q = std::nearbyint(std::clamp(x_rot[k] / sa, -127.0f, 127.0f));
            x_q[k] = static_cast<int8_t>(static_cast<int32_t>(q));
        }
        for (uint32_t n = 0u; n < N; ++n) {
            int64_t acc = 0;
            const int8_t* w_row = w_i8.data() + static_cast<size_t>(n) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<int64_t>(x_q[k]) * static_cast<int64_t>(w_row[k]);
            }
            y_perm[n] = static_cast<float>(acc) * sa * fp16_to_f32(scales_fp16[n]);
        }
        if (had_n > 1u) {
            for (uint32_t b = 0u; b < N; b += had_n) fwht_sylvester(y_perm.data() + b, had_n);
        }
        for (uint32_t n = 0u; n < N; ++n) {
            const float val = y_perm[n] * fp16_to_f32(sv_fp16[n]);
            const uint32_t out_col = with_perm ? static_cast<uint32_t>(row_perm[n]) : n;
            ref_f32[static_cast<size_t>(m) * N + out_col] = val;
        }
    }

    void* d_x = nullptr;
    uint16_t* d_aux = nullptr;
    uint8_t* d_codes = nullptr;
    uint16_t* d_scales = nullptr;
    uint16_t* d_su = nullptr;
    uint16_t* d_sv = nullptr;
    int32_t* d_perm = nullptr;
    int32_t* d_tp = nullptr;
    void* d_out = nullptr;
    int8_t* d_xq = nullptr;
    float* d_sa = nullptr;
    float* d_tmp = nullptr;
    int8_t* d_wshuf = nullptr;
    uint32_t* d_ctl = nullptr;
    int32_t* d_gperm = nullptr;
    int32_t* d_uperm = nullptr;

    const bool f32_in = (in_mode == SrdInputMode::AttnGate);
    const size_t x_bytes = f32_in ? (x_f32.size() * sizeof(float)) : (x_bf16.size() * sizeof(uint16_t));
    const size_t out_elem = out_bf16 ? 2u : 4u;
    const uint64_t wshuf_bytes = with_wshuf ? (static_cast<uint64_t>(N) * static_cast<uint64_t>(K)) : 0ull;
    uint64_t ctl_bytes = 0ull;
    if (ctl_mode == 1) {
        ctl_bytes = ((static_cast<uint64_t>(N / 128u) * 3ull * sizeof(uint32_t)) + 255ull) & ~255ull;
    } else if (ctl_mode == 2) {
        ctl_bytes = (((static_cast<uint64_t>(N / 128u) * 3ull * sizeof(uint32_t)) + 255ull) & ~255ull) +
                    static_cast<uint64_t>(M) * N * out_elem + 256ull;
    } else if (ctl_mode == 3) {
        ctl_bytes = 16ull * 1024ull * 1024ull;
    }
    const bool expect_gemmd =
        with_wshuf && ctl_mode > 0 && M > 128u &&
        (had_n <= 16u || had_n == 32u) && (N % 128u) == 0u && (K % 128u) == 0u;
    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d_x, x_bytes), "v3 malloc x");
    if (in_mode != SrdInputMode::Direct) {
        ok = ok && hip_ok(hipMalloc(&d_aux, aux_bf16.size() * sizeof(uint16_t)), "v3 malloc aux");
    }
    ok = ok && hip_ok(hipMalloc(&d_codes, payload.size()), "v3 malloc codes");
    ok = ok && hip_ok(hipMalloc(&d_scales, scales_fp16.size() * sizeof(uint16_t)), "v3 malloc scales");
    ok = ok && hip_ok(hipMalloc(&d_su, su_fp16.size() * sizeof(uint16_t)), "v3 malloc su");
    ok = ok && hip_ok(hipMalloc(&d_sv, sv_fp16.size() * sizeof(uint16_t)), "v3 malloc sv");
    if (with_perm) ok = ok && hip_ok(hipMalloc(&d_perm, row_perm.size() * sizeof(int32_t)), "v3 malloc perm");
    if (with_swiglu_perm) {
        ok = ok && hip_ok(hipMalloc(&d_gperm, gate_perm.size() * sizeof(int32_t)), "v3 malloc gperm");
        ok = ok && hip_ok(hipMalloc(&d_uperm, up_perm.size() * sizeof(int32_t)), "v3 malloc uperm");
    }
    ok = ok && hip_ok(hipMalloc(&d_tp, tp_biased.size() * sizeof(int32_t)), "v3 malloc tp");
    ok = ok && hip_ok(hipMalloc(&d_out, static_cast<size_t>(M) * N * out_elem), "v3 malloc out");
    ok = ok && hip_ok(hipMalloc(&d_xq, static_cast<size_t>(M) * K), "v3 malloc xq");
    ok = ok && hip_ok(hipMalloc(&d_sa, static_cast<size_t>(M) * sizeof(float)), "v3 malloc sa");
    if (!expect_gemmd && M > 4u) {
        ok = ok && hip_ok(hipMalloc(&d_tmp, static_cast<size_t>(M) * N * sizeof(float)), "v3 malloc tmp");
    }
    if (with_wshuf) ok = ok && hip_ok(hipMalloc(&d_wshuf, static_cast<size_t>(wshuf_bytes)), "v3 malloc wshuf");
    if (ctl_bytes > 0ull) {
        ok = ok && hip_ok(hipMalloc(&d_ctl, static_cast<size_t>(ctl_bytes)), "v3 malloc ctl");
        ok = ok && hip_ok(hipMemset(d_ctl, 0xA5, static_cast<size_t>(ctl_bytes)), "v3 poison ctl");
    }

    if (ok) {
        ok = ok && hip_ok(hipMemcpy(d_x, f32_in ? static_cast<const void*>(x_f32.data())
                                                : static_cast<const void*>(x_bf16.data()),
                                    x_bytes, hipMemcpyHostToDevice), "v3 h2d x");
        if (d_aux) {
            ok = ok && hip_ok(hipMemcpy(d_aux, aux_bf16.data(), aux_bf16.size() * sizeof(uint16_t),
                                        hipMemcpyHostToDevice), "v3 h2d aux");
        }
        ok = ok && hip_ok(hipMemcpy(d_codes, payload.data(), payload.size(), hipMemcpyHostToDevice), "v3 h2d codes");
        ok = ok && hip_ok(hipMemcpy(d_scales, scales_fp16.data(), scales_fp16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "v3 h2d scales");
        ok = ok && hip_ok(hipMemcpy(d_su, su_fp16.data(), su_fp16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "v3 h2d su");
        ok = ok && hip_ok(hipMemcpy(d_sv, sv_fp16.data(), sv_fp16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "v3 h2d sv");
        if (with_perm) ok = ok && hip_ok(hipMemcpy(d_perm, row_perm.data(), row_perm.size() * sizeof(int32_t), hipMemcpyHostToDevice), "v3 h2d perm");
        if (with_swiglu_perm) {
            ok = ok && hip_ok(hipMemcpy(d_gperm, gate_perm.data(), gate_perm.size() * sizeof(int32_t), hipMemcpyHostToDevice), "v3 h2d gperm");
            ok = ok && hip_ok(hipMemcpy(d_uperm, up_perm.data(), up_perm.size() * sizeof(int32_t), hipMemcpyHostToDevice), "v3 h2d uperm");
        }
        ok = ok && hip_ok(hipMemcpy(d_tp, tp_biased.data(), tp_biased.size() * sizeof(int32_t), hipMemcpyHostToDevice), "v3 h2d tp");

        SrdLinearParams params{};
        params.input = d_x;
        params.codes = d_codes;
        params.scales = d_scales;
        params.su = had_k > 1u ? d_su : nullptr;
        params.sv = d_sv;
        params.row_perm = with_perm ? d_perm : nullptr;
        params.tp_biased = d_tp;
        params.output = d_out;
        params.x_q_scratch = d_xq;
        params.scale_a_scratch = d_sa;
        params.tmp_accum_scratch = d_tmp;
        params.wshuf_scratch = d_wshuf;
        params.wshuf_scratch_bytes = wshuf_bytes;
        params.gemmd_ctl_scratch = d_ctl;
        params.gemmd_ctl_scratch_bytes = ctl_bytes;
        params.swiglu_up = d_aux;
        params.swiglu_up_row_stride = d_aux ? K : 0u;
        params.swiglu_gate_perm = d_gperm;
        params.swiglu_up_perm = d_uperm;
        params.input_mode = in_mode;
        params.rows = M;
        params.out_features = N;
        params.in_features = K;
        params.dense_rows = n_den;
        params.had_k = had_k;
        params.had_n = had_n;
        params.dmode = 0u;
        params.trellis_version = 3u;
        params.trellis_base_bits = base_bits;
        params.trellis_mid_rows = n_mid;
        params.trellis_base_rows = n_base;
        params.two_pass_h128 = two_pass_h128;
        params.input_row_stride = K;
        params.output_row_stride = N;
        params.output_dtype = out_bf16 ? SrdOutputDType::BF16 : SrdOutputDType::F32;

        ok = ok && hip_ok(launch_linear_srd(params, nullptr), name);
        ok = ok && hip_ok(hipDeviceSynchronize(), "v3 sync");
        if (ok) {
            double num = 0.0;
            double den = 0.0;
            double max_abs = 0.0;
            if (out_bf16) {
                std::vector<uint16_t> got(static_cast<size_t>(M) * N);
                ok = ok && hip_ok(hipMemcpy(got.data(), d_out, got.size() * 2u, hipMemcpyDeviceToHost), "v3 d2h bf16");
                for (size_t i = 0u; i < got.size(); ++i) {
                    const double gv = static_cast<double>(bf16_to_f32(got[i]));
                    const double rv = static_cast<double>(bf16_to_f32(shelf::f32_to_bf16_rne(ref_f32[i])));
                    const double d = gv - rv;
                    num += d * d;
                    den += rv * rv;
                    max_abs = std::max(max_abs, std::fabs(d));
                }
            } else {
                std::vector<float> got(static_cast<size_t>(M) * N);
                ok = ok && hip_ok(hipMemcpy(got.data(), d_out, got.size() * 4u, hipMemcpyDeviceToHost), "v3 d2h f32");
                for (size_t i = 0u; i < got.size(); ++i) {
                    const double gv = static_cast<double>(got[i]);
                    const double rv = static_cast<double>(ref_f32[i]);
                    const double d = gv - rv;
                    num += d * d;
                    den += rv * rv;
                    max_abs = std::max(max_abs, std::fabs(d));
                }
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
            if (rel_l2 > 2e-3) {
                std::printf("FAIL %s: rel_l2=%.3e max_abs=%.3e\n", name, rel_l2, max_abs);
                ++failed;
            } else {
                std::printf("PASS %s: rel_l2=%.3e max_abs=%.3e\n", name, rel_l2, max_abs);
            }
        }
    }
    if (d_x) (void)hipFree(d_x);
    if (d_aux) (void)hipFree(d_aux);
    if (d_codes) (void)hipFree(d_codes);
    if (d_scales) (void)hipFree(d_scales);
    if (d_su) (void)hipFree(d_su);
    if (d_sv) (void)hipFree(d_sv);
    if (d_perm) (void)hipFree(d_perm);
    if (d_tp) (void)hipFree(d_tp);
    if (d_out) (void)hipFree(d_out);
    if (d_xq) (void)hipFree(d_xq);
    if (d_sa) (void)hipFree(d_sa);
    if (d_tmp) (void)hipFree(d_tmp);
    if (d_wshuf) (void)hipFree(d_wshuf);
    if (d_ctl) (void)hipFree(d_ctl);
    if (d_gperm) (void)hipFree(d_gperm);
    if (d_uperm) (void)hipFree(d_uperm);
}

void run_srdt_v3_sandwich_multi_case(
    const char* name,
    uint32_t M,
    uint32_t K,
    uint32_t base_bits,
    uint32_t seed) {
    using namespace shelf::quantization::srd;
    using namespace shelf::kernel;
    constexpr uint32_t kCount = 4u;
    const uint32_t ns[kCount] = {256u, 128u, 128u, 256u};
    const uint32_t n_dens[kCount] = {32u, 0u, 32u, 64u};
    const uint32_t n_mids[kCount] = {96u, 64u, 32u, 64u};
    const uint32_t n_bases[kCount] = {128u, 64u, 64u, 128u};
    const float post_eps = 1e-8f;
    const float pre_eps = 1e-5f;

    std::mt19937 rng(seed);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> w_dist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.15f);
    std::uniform_int_distribution<int> tp_dist(-64, 63);
    std::uniform_int_distribution<uint32_t> u8_dist(0u, 255u);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    std::vector<uint16_t> a_bf16(static_cast<size_t>(M) * K);
    std::vector<uint16_t> b_bf16(static_cast<size_t>(M) * K);
    std::vector<uint16_t> post_w_bf16(K);
    std::vector<uint16_t> pre_w_bf16(K);
    std::vector<uint16_t> su_fp16(K);
    for (size_t i = 0u; i < a_bf16.size(); ++i) {
        a_bf16[i] = shelf::f32_to_bf16_rne(x_dist(rng));
        b_bf16[i] = shelf::f32_to_bf16_rne(x_dist(rng));
    }
    for (uint32_t k = 0u; k < K; ++k) {
        post_w_bf16[k] = shelf::f32_to_bf16_rne(w_dist(rng));
        pre_w_bf16[k] = shelf::f32_to_bf16_rne(w_dist(rng));
        su_fp16[k] = f32_to_fp16(sign_dist(rng) ? 1.0f : -1.0f);
    }

    std::vector<uint16_t> ref_res(static_cast<size_t>(M) * K);
    std::vector<int8_t> ref_xq(static_cast<size_t>(M) * K);
    std::vector<float> ref_sa(M);
    std::vector<float> x_rot(K);
    for (uint32_t m = 0u; m < M; ++m) {
        double sq_b = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            const float bv = bf16_to_f32(b_bf16[static_cast<size_t>(m) * K + k]);
            sq_b += static_cast<double>(bv) * static_cast<double>(bv);
        }
        const float inv_post =
            static_cast<float>(1.0 / std::sqrt(sq_b / static_cast<double>(K) + static_cast<double>(post_eps)));
        double sq_r = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            const float bv = bf16_to_f32(b_bf16[static_cast<size_t>(m) * K + k]);
            const float pw = bf16_to_f32(post_w_bf16[k]);
            const uint16_t bn = shelf::f32_to_bf16_rne((bv * inv_post) * (1.0f + pw));
            const float av = bf16_to_f32(a_bf16[static_cast<size_t>(m) * K + k]);
            const uint16_t rv = shelf::f32_to_bf16_rne(av + bf16_to_f32(bn));
            ref_res[static_cast<size_t>(m) * K + k] = rv;
            const float rf = bf16_to_f32(rv);
            sq_r += static_cast<double>(rf) * static_cast<double>(rf);
        }
        const float inv_pre =
            static_cast<float>(1.0 / std::sqrt(sq_r / static_cast<double>(K) + static_cast<double>(pre_eps)));
        for (uint32_t k = 0u; k < K; ++k) {
            const float rf = bf16_to_f32(ref_res[static_cast<size_t>(m) * K + k]);
            const float nw = bf16_to_f32(pre_w_bf16[k]);
            const uint16_t nv = shelf::f32_to_bf16_rne((rf * inv_pre) * (1.0f + nw));
            x_rot[k] = bf16_to_f32(nv) * fp16_to_f32(su_fp16[k]);
        }
        for (uint32_t b = 0u; b < K; b += 128u) fwht_sylvester(x_rot.data() + b, 128u);
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(x_rot[k]));
        amax = std::max(amax, 1e-8f);
        const float sa = amax / 127.0f;
        ref_sa[m] = sa;
        for (uint32_t k = 0u; k < K; ++k) {
            const float q = std::nearbyint(std::clamp(x_rot[k] / sa, -127.0f, 127.0f));
            ref_xq[static_cast<size_t>(m) * K + k] = static_cast<int8_t>(static_cast<int32_t>(q));
        }
    }

    std::vector<int32_t> tp_biased(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            packed |= (static_cast<uint32_t>(tp_dist(rng) + 128) & 0xFFu) << (b * 8u);
        }
        tp_biased[i] = static_cast<int32_t>(packed);
    }

    struct ProjHost {
        std::vector<uint8_t> payload;
        std::vector<uint16_t> scales;
        std::vector<uint16_t> sv;
        std::vector<int32_t> row_perm;
        std::vector<float> ref_out;
        uint8_t* d_codes = nullptr;
        uint16_t* d_scales = nullptr;
        uint16_t* d_sv = nullptr;
        int32_t* d_perm = nullptr;
        uint16_t* d_out = nullptr;
    } ph[kCount];

    for (uint32_t p = 0u; p < kCount; ++p) {
        const uint32_t N = ns[p];
        const uint64_t pb = srdt_v3_payload_bytes(K, n_dens[p], n_mids[p], n_bases[p], base_bits);
        ph[p].payload.resize(static_cast<size_t>(pb));
        for (auto& b : ph[p].payload) b = static_cast<uint8_t>(u8_dist(rng));
        ph[p].scales.resize(N);
        ph[p].sv.resize(N);
        for (uint32_t n = 0u; n < N; ++n) {
            ph[p].scales[n] = f32_to_fp16(sc_dist(rng));
            ph[p].sv[n] = f32_to_fp16((sign_dist(rng) ? 1.0f : -1.0f) * sc_dist(rng));
        }
        std::vector<int64_t> inv_perm(N);
        std::iota(inv_perm.begin(), inv_perm.end(), 0);
        std::shuffle(inv_perm.begin(), inv_perm.end(), rng);
        ph[p].row_perm.resize(N);
        check(srd_invert_row_perm(inv_perm.data(), ph[p].row_perm.data(), N), "v3 multi perm");
        std::vector<int8_t> w_i8(static_cast<size_t>(N) * K);
        srdt_v3_decode_3band_cpu(
            ph[p].payload.data(), tp_biased.data(), K, n_dens[p], n_mids[p], n_bases[p], base_bits, w_i8.data());
        ph[p].ref_out.resize(static_cast<size_t>(M) * N);
        std::vector<float> y_perm(N);
        for (uint32_t m = 0u; m < M; ++m) {
            const int8_t* xq_m = ref_xq.data() + static_cast<size_t>(m) * K;
            for (uint32_t n = 0u; n < N; ++n) {
                int64_t acc = 0;
                const int8_t* wr = w_i8.data() + static_cast<size_t>(n) * K;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += static_cast<int64_t>(xq_m[k]) * static_cast<int64_t>(wr[k]);
                }
                y_perm[n] = static_cast<float>(acc) * ref_sa[m] * fp16_to_f32(ph[p].scales[n]);
            }
            for (uint32_t b = 0u; b < N; b += 32u) fwht_sylvester(y_perm.data() + b, 32u);
            for (uint32_t n = 0u; n < N; ++n) {
                const float val = y_perm[n] * fp16_to_f32(ph[p].sv[n]);
                ph[p].ref_out[static_cast<size_t>(m) * N + static_cast<uint32_t>(ph[p].row_perm[n])] = val;
            }
        }
    }

    uint16_t *d_a = nullptr, *d_b = nullptr, *d_res = nullptr, *d_pw = nullptr, *d_nw = nullptr, *d_su = nullptr;
    int32_t* d_tp = nullptr;
    int8_t* d_xq = nullptr;
    float* d_sa = nullptr;
    int8_t* d_wshuf = nullptr;
    uint32_t* d_ctl = nullptr;
    const uint64_t wshuf_bytes = static_cast<uint64_t>(256u) * K;
    const uint64_t ctl_bytes = 8ull * 1024ull * 1024ull;

    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d_a, a_bf16.size() * 2u), "sm malloc a");
    ok = ok && hip_ok(hipMalloc(&d_b, b_bf16.size() * 2u), "sm malloc b");
    ok = ok && hip_ok(hipMalloc(&d_res, ref_res.size() * 2u), "sm malloc res");
    ok = ok && hip_ok(hipMalloc(&d_pw, K * 2u), "sm malloc pw");
    ok = ok && hip_ok(hipMalloc(&d_nw, K * 2u), "sm malloc nw");
    ok = ok && hip_ok(hipMalloc(&d_su, K * 2u), "sm malloc su");
    ok = ok && hip_ok(hipMalloc(&d_tp, tp_biased.size() * 4u), "sm malloc tp");
    ok = ok && hip_ok(hipMalloc(&d_xq, static_cast<size_t>(M) * K), "sm malloc xq");
    ok = ok && hip_ok(hipMalloc(&d_sa, static_cast<size_t>(M) * 4u), "sm malloc sa");
    if (M > 128u) {
        ok = ok && hip_ok(hipMalloc(&d_wshuf, static_cast<size_t>(wshuf_bytes)), "sm malloc wshuf");
        ok = ok && hip_ok(hipMalloc(&d_ctl, static_cast<size_t>(ctl_bytes)), "sm malloc ctl");
        ok = ok && hip_ok(hipMemset(d_ctl, 0xA5, static_cast<size_t>(ctl_bytes)), "sm poison ctl");
    }
    for (uint32_t p = 0u; p < kCount; ++p) {
        ok = ok && hip_ok(hipMalloc(&ph[p].d_codes, ph[p].payload.size()), "sm malloc codes");
        ok = ok && hip_ok(hipMalloc(&ph[p].d_scales, ns[p] * 2u), "sm malloc scales");
        ok = ok && hip_ok(hipMalloc(&ph[p].d_sv, ns[p] * 2u), "sm malloc sv");
        ok = ok && hip_ok(hipMalloc(&ph[p].d_perm, ns[p] * 4u), "sm malloc perm");
        ok = ok && hip_ok(hipMalloc(&ph[p].d_out, static_cast<size_t>(M) * ns[p] * 2u), "sm malloc out");
    }

    if (ok) {
        ok = ok && hip_ok(hipMemcpy(d_a, a_bf16.data(), a_bf16.size() * 2u, hipMemcpyHostToDevice), "sm cp a");
        ok = ok && hip_ok(hipMemcpy(d_b, b_bf16.data(), b_bf16.size() * 2u, hipMemcpyHostToDevice), "sm cp b");
        ok = ok && hip_ok(hipMemcpy(d_pw, post_w_bf16.data(), K * 2u, hipMemcpyHostToDevice), "sm cp pw");
        ok = ok && hip_ok(hipMemcpy(d_nw, pre_w_bf16.data(), K * 2u, hipMemcpyHostToDevice), "sm cp nw");
        ok = ok && hip_ok(hipMemcpy(d_su, su_fp16.data(), K * 2u, hipMemcpyHostToDevice), "sm cp su");
        ok = ok && hip_ok(hipMemcpy(d_tp, tp_biased.data(), tp_biased.size() * 4u, hipMemcpyHostToDevice), "sm cp tp");
        for (uint32_t p = 0u; p < kCount; ++p) {
            ok = ok && hip_ok(hipMemcpy(ph[p].d_codes, ph[p].payload.data(), ph[p].payload.size(), hipMemcpyHostToDevice), "sm cp codes");
            ok = ok && hip_ok(hipMemcpy(ph[p].d_scales, ph[p].scales.data(), ns[p] * 2u, hipMemcpyHostToDevice), "sm cp scales");
            ok = ok && hip_ok(hipMemcpy(ph[p].d_sv, ph[p].sv.data(), ns[p] * 2u, hipMemcpyHostToDevice), "sm cp sv");
            ok = ok && hip_ok(hipMemcpy(ph[p].d_perm, ph[p].row_perm.data(), ns[p] * 4u, hipMemcpyHostToDevice), "sm cp perm");
        }

        constexpr uint64_t kCtlStride = 1536ull;
        SrdMultiNormParams mn{};
        mn.input_a = d_a;
        mn.input_b = d_b;
        mn.residual_output = d_res;
        mn.post_norm_weight = d_pw;
        mn.post_eps = post_eps;
        mn.norm_weight = d_nw;
        mn.eps = pre_eps;
        mn.a_row_stride = K;
        mn.b_row_stride = K;
        mn.residual_row_stride = K;
        mn.rows = M;
        mn.features = K;
        mn.plane_count = 1u;
        mn.planes[0].su = d_su;
        mn.planes[0].had_k = 128u;
        mn.planes[0].x_q = d_xq;
        mn.planes[0].scale_a = d_sa;
        if (M > 128u) {
            mn.reset_ctl = d_ctl;
            mn.reset_ctl_words = static_cast<uint32_t>((kCount * kCtlStride) / sizeof(uint32_t));
        }
        ok = ok && hip_ok(launch_srd_norm_rotate_quant_multi(mn, nullptr), "sm launch norm");

        if (M <= 32u) {
            SrdtV3DecodeMultiParams mp{};
            mp.x_q = d_xq;
            mp.scale_a = d_sa;
            mp.tp_biased = d_tp;
            mp.rows = M;
            mp.in_features = K;
            mp.base_bits = base_bits;
            mp.proj_count = kCount;
            for (uint32_t p = 0u; p < kCount; ++p) {
                mp.projs[p].codes = ph[p].d_codes;
                mp.projs[p].scales = ph[p].d_scales;
                mp.projs[p].sv = ph[p].d_sv;
                mp.projs[p].row_perm = ph[p].d_perm;
                mp.projs[p].output = ph[p].d_out;
                mp.projs[p].out_features = ns[p];
                mp.projs[p].dense_rows = n_dens[p];
                mp.projs[p].mid_rows = n_mids[p];
                mp.projs[p].base_rows = n_bases[p];
                mp.projs[p].had_n = 32u;
                mp.projs[p].output_row_stride = ns[p];
                mp.projs[p].output_dtype = SrdOutputDType::BF16;
            }
            ok = ok && hip_ok(launch_srdt_v3_decode_multi(mp, nullptr), "sm launch decode multi");
        } else {
            for (uint32_t p = 0u; p < kCount; ++p) {
                SrdLinearParams lp{};
                lp.input = d_xq;
                lp.codes = ph[p].d_codes;
                lp.scales = ph[p].d_scales;
                lp.sv = ph[p].d_sv;
                lp.row_perm = ph[p].d_perm;
                lp.tp_biased = d_tp;
                lp.output = ph[p].d_out;
                lp.x_q_scratch = d_xq;
                lp.scale_a_scratch = d_sa;
                lp.wshuf_scratch = d_wshuf;
                lp.wshuf_scratch_bytes = wshuf_bytes;
                lp.gemmd_ctl_scratch =
                    reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(d_ctl) + p * kCtlStride);
                lp.gemmd_ctl_scratch_bytes = ctl_bytes - p * kCtlStride;
                lp.gemmd_ctl_reserved_bytes = (kCount - p) * kCtlStride;
                lp.skip_input_quant = true;
                lp.rows = M;
                lp.out_features = ns[p];
                lp.in_features = K;
                lp.dense_rows = n_dens[p];
                lp.had_k = 128u;
                lp.had_n = 32u;
                lp.trellis_version = 3u;
                lp.trellis_base_bits = base_bits;
                lp.trellis_mid_rows = n_mids[p];
                lp.trellis_base_rows = n_bases[p];
                lp.input_row_stride = K;
                lp.output_row_stride = ns[p];
                lp.output_dtype = SrdOutputDType::BF16;
                ok = ok && hip_ok(launch_linear_srd(lp, nullptr), "sm launch gemmd");
            }
        }
        ok = ok && hip_ok(hipDeviceSynchronize(), "sm sync");

        if (ok) {
            std::vector<uint16_t> got_res(ref_res.size());
            ok = ok && hip_ok(hipMemcpy(got_res.data(), d_res, got_res.size() * 2u, hipMemcpyDeviceToHost), "sm d2h res");
            double max_res = 0.0;
            for (size_t i = 0u; i < got_res.size(); ++i) {
                max_res = std::max(max_res, std::fabs(static_cast<double>(bf16_to_f32(got_res[i])) -
                                                      static_cast<double>(bf16_to_f32(ref_res[i]))));
            }
            check(max_res <= 0.02, "sandwich residual match");

            double max_rel = 0.0;
            for (uint32_t p = 0u; p < kCount; ++p) {
                std::vector<uint16_t> got(static_cast<size_t>(M) * ns[p]);
                ok = ok && hip_ok(hipMemcpy(got.data(), ph[p].d_out, got.size() * 2u, hipMemcpyDeviceToHost), "sm d2h out");
                double num = 0.0, den = 0.0;
                for (size_t i = 0u; i < got.size(); ++i) {
                    const double gv = static_cast<double>(bf16_to_f32(got[i]));
                    const double rv = static_cast<double>(bf16_to_f32(shelf::f32_to_bf16_rne(ph[p].ref_out[i])));
                    const double d = gv - rv;
                    num += d * d;
                    den += rv * rv;
                }
                max_rel = std::max(max_rel, std::sqrt(num / std::max(den, 1e-12)));
            }
            if (max_rel > 1.5e-2) {
                std::printf("FAIL %s: max_rel_l2=%.3e\n", name, max_rel);
                ++failed;
            } else {
                std::printf("PASS %s: max_rel_l2=%.3e\n", name, max_rel);
            }
        }
    }

    if (d_a) (void)hipFree(d_a);
    if (d_b) (void)hipFree(d_b);
    if (d_res) (void)hipFree(d_res);
    if (d_pw) (void)hipFree(d_pw);
    if (d_nw) (void)hipFree(d_nw);
    if (d_su) (void)hipFree(d_su);
    if (d_tp) (void)hipFree(d_tp);
    if (d_xq) (void)hipFree(d_xq);
    if (d_sa) (void)hipFree(d_sa);
    if (d_wshuf) (void)hipFree(d_wshuf);
    if (d_ctl) (void)hipFree(d_ctl);
    for (uint32_t p = 0u; p < kCount; ++p) {
        if (ph[p].d_codes) (void)hipFree(ph[p].d_codes);
        if (ph[p].d_scales) (void)hipFree(ph[p].d_scales);
        if (ph[p].d_sv) (void)hipFree(ph[p].d_sv);
        if (ph[p].d_perm) (void)hipFree(ph[p].d_perm);
        if (ph[p].d_out) (void)hipFree(ph[p].d_out);
    }
}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }

    run_srdt_v3_case("srdt_v3_4b_m1_f32", 1, 64, 128, 128, 512, 4, 128, 32, true, false, 901);
    run_srdt_v3_case("srdt_v3_4b_m4_bf16", 4, 32, 96, 128, 512, 4, 128, 32, true, true, 902);
    run_srdt_v3_case("srdt_v3_4b_m16_f32", 16, 64, 128, 128, 512, 4, 128, 32, true, false, 903);
    run_srdt_v3_case("srdt_v3_4b_m32_bf16", 32, 64, 128, 128, 512, 4, 128, 32, false, true, 904);
    run_srdt_v3_case("srdt_v3_4b_m64_f32", 64, 64, 128, 128, 512, 4, 128, 32, true, false, 905);
    run_srdt_v3_case("srdt_v3_4b_m128_f32", 128, 64, 128, 128, 512, 4, 128, 32, true, false, 906);
    run_srdt_v3_case("srdt_v3_4b_m192_bf16", 192, 64, 128, 128, 512, 4, 128, 32, true, true, 907);
    run_srdt_v3_case("srdt_v3_4b_m192_super64_f32", 192, 64, 128, 128, 512, 4, 128, 32, true, false, 911, false, true);
    run_srdt_v3_case("srdt_v3_3b_m192_super64_bf16", 192, 32, 64, 160, 512, 3, 128, 32, true, true, 912, false, true);
    run_srdt_v3_case("srdt_v3_4b_2pass_m1_k384_f32", 1, 64, 128, 128, 384, 4, 128, 32, true, false, 913, true, false);
    run_srdt_v3_case("srdt_v3_4b_2pass_m192_k384_super64", 192, 64, 128, 128, 384, 4, 128, 32, true, true, 914, true, true);
    run_srdt_v3_case("srdt_v3_4b_2pass_swiglu_m1_k384", 1, 64, 128, 128, 384, 4, 128, 32, true, false, 915, true, false, shelf::kernel::SrdInputMode::Swiglu);
    run_srdt_v3_case("srdt_v3_4b_2pass_attngate_m16_k384", 16, 64, 128, 128, 384, 4, 128, 32, true, true, 916, true, false, shelf::kernel::SrdInputMode::AttnGate);
    run_srdt_v3_case("srdt_v3_3b_m1_f32", 1, 32, 64, 160, 512, 3, 128, 32, true, false, 908);
    run_srdt_v3_case("srdt_v3_3b_m64_f32", 64, 32, 64, 160, 512, 3, 128, 32, true, false, 909);
    run_srdt_v3_case("srdt_v3_3b_m128_f32", 128, 32, 64, 160, 512, 3, 128, 32, true, false, 910);
    run_srdt_v3_case("srdt_v3_4b_m192_gemmd_direct_f32", 192, 64, 64, 128, 512, 4, 128, 32, true, false, 917, false, true, shelf::kernel::SrdInputMode::Direct, 1);
    run_srdt_v3_case("srdt_v3_4b_m277_gemmd_ldsperm_bf16", 277, 64, 64, 128, 512, 4, 128, 32, true, true, 918, false, true, shelf::kernel::SrdInputMode::Direct, 2);
    run_srdt_v3_case("srdt_v3_4b_m256_gemmd_splitk_f32", 256, 32, 32, 64, 4096, 4, 128, 32, true, false, 919, true, true, shelf::kernel::SrdInputMode::AttnGate, 3);
    run_srdt_v3_case("srdt_v3_3b_m192_gemmd_ldsperm_f32", 192, 32, 96, 128, 512, 3, 128, 32, true, false, 920, false, true, shelf::kernel::SrdInputMode::Direct, 2);
    run_srdt_v3_case("srdt_v3_4b_2pass_swiglu_m1_k19968_f32", 1, 32, 32, 64, 19968, 4, 128, 32, true, false, 921, true, false, shelf::kernel::SrdInputMode::Swiglu);
    run_srdt_v3_case("srdt_v3_4b_2pass_swiglu_m192_k9984_gemmd", 192, 32, 32, 64, 9984, 4, 128, 32, true, true, 922, true, true, shelf::kernel::SrdInputMode::Swiglu, 3);
    run_srdt_v3_case("srdt_v3_4b_2pass_swiglu_perm_m192_k9984_gemmd", 192, 32, 32, 64, 9984, 4, 128, 32, true, true, 926, true, true, shelf::kernel::SrdInputMode::Swiglu, 3, true);
    run_srdt_v3_sandwich_multi_case("srdt_v3_sandwich_multi4_m1_k6656", 1, 6656, 4, 923);
    run_srdt_v3_sandwich_multi_case("srdt_v3_sandwich_multi4_m4_k6656", 4, 6656, 4, 924);
    run_srdt_v3_sandwich_multi_case("srdt_v3_sandwich_multi4_m16_k6656", 16, 6656, 4, 927);
    run_srdt_v3_sandwich_multi_case("srdt_v3_sandwich_multi4_m29_k6656", 29, 6656, 4, 928);
    run_srdt_v3_sandwich_multi_case("srdt_v3_sandwich_gemmd4_m192_k6656", 192, 6656, 4, 925);
    run_srdt_v3_case("srdt_v3_4b_m16_k33280_fc_bf16", 16, 32, 64, 32, 33280, 4, 128, 32, true, true, 929);
    run_srdt_v3_case("srdt_v3_3b_m29_wmma_kcoop_f32", 29, 32, 64, 96, 512, 3, 128, 32, true, false, 930);

    run_case("decode_m1_dmode0_f32", 1, 128, 256, 32, 128, 16, 0, true, false, 101);
    run_case("decode_m1_dmode1_bf16", 1, 512, 512, 64, 128, 16, 1, true, true, 121);
    run_case("decode_m1_all_dense_noperm", 1, 256, 512, 256, 128, 16, 0, false, false, 122);
    run_case("decode_m1_hadn64", 1, 256, 256, 32, 128, 64, 0, true, false, 123);
    run_case("decode_m1_no_rot", 1, 256, 256, 32, 1, 1, 0, false, false, 124);
    run_case("decode_m2_dmode1_f32", 2, 128, 256, 32, 128, 16, 1, true, false, 102);
    run_case("decode_m4_hadk64_nodense_bf16", 4, 192, 384, 0, 64, 16, 0, true, true, 103);
    run_case("decode_m8_all_dense_noperm", 8, 160, 256, 160, 128, 16, 0, false, false, 104);
    run_case("wmma_m9_dmode0_f32", 9, 128, 256, 32, 128, 16, 0, true, false, 105);
    run_case("wmma_m16_dmode1_f32", 16, 128, 256, 32, 128, 16, 1, true, false, 106);
    run_case("wmma_m25_bf16", 25, 192, 384, 48, 128, 16, 0, true, true, 107);
    run_case("wmma_m73_f32_nowshuf", 73, 256, 512, 64, 128, 16, 0, true, false, 108, false, 0);
    run_case("super64_m73_f32_fulln", 73, 256, 512, 64, 128, 16, 0, true, false, 108, true, 0);
    run_case("super64_m128_bf16_dmode1", 128, 512, 512, 64, 128, 16, 1, true, true, 125, true, 0);
    run_case("super64_m277_bf16_tailm_tailn", 277, 304, 384, 48, 128, 16, 0, true, true, 126, true, 0);
    run_case("super64_m160_all_dense_noperm", 160, 512, 256, 512, 1, 1, 0, false, false, 127, true, 0);
    run_case("super64_m140_hadn64_f32", 140, 256, 256, 32, 128, 64, 0, true, false, 128, true, 0);
    run_case("gemmd_direct_m73_f32_dmode0", 73, 256, 512, 64, 128, 16, 0, true, false, 108, true, 1);
    run_case("gemmd_direct_m128_bf16_dmode1", 128, 512, 512, 64, 128, 16, 1, true, true, 130, true, 1);
    run_case("gemmd_ldsperm_m73_f32_dmode0", 73, 256, 512, 64, 128, 16, 0, true, false, 108, true, 2);
    run_case("gemmd_ldsperm_m128_bf16_dmode1", 128, 512, 512, 64, 128, 16, 1, true, true, 130, true, 2);
    run_case("gemmd_ldsperm_m277_bf16_tailm", 277, 384, 384, 48, 128, 16, 0, true, true, 131, true, 2);
    run_case("gemmd_noperm_m160_all_dense", 160, 512, 256, 512, 1, 1, 0, false, false, 132, true, 2);
    run_case("gemmd_ldsperm_qwen27b_1024x5120_m512", 512, 1024, 5120, 64, 128, 16, 0, true, true, 129, true, 2);
    run_case("gemmd_ldsperm_qwen27b_17408x512_m64", 64, 17408, 512, 64, 128, 16, 0, true, true, 133, true, 2);
    run_case("no_rot_no_perm", 3, 256, 256, 32, 1, 1, 0, false, false, 109);
    run_case("hadn64_wmma", 17, 256, 256, 32, 128, 64, 0, true, false, 110);
    run_case("hadn128_decode", 3, 256, 256, 32, 128, 128, 0, true, false, 111);
    run_case("qwen27b_1024x5120_m1", 1, 1024, 5120, 32, 128, 16, 0, true, false, 112);
    run_case("qwen27b_5120x6144_m1", 1, 5120, 6144, 128, 128, 16, 0, true, false, 113);
    run_case("qwen27b_5120x17408_m1", 1, 5120, 17408, 128, 128, 16, 0, true, false, 114);
    run_case("qwen27b_5120x17408_m32", 32, 5120, 17408, 128, 128, 16, 0, true, true, 115);
    run_case("qwen27b_1024x5120_m512_super64", 512, 1024, 5120, 64, 128, 16, 0, true, true, 129, true);
    run_producer_case("swiglu_m1_k512_f32", shelf::kernel::SrdInputMode::Swiglu, 1, 256, 512, 32, false, false, false, 201);
    run_producer_case("swiglu_m1_k17408_bf16_inter", shelf::kernel::SrdInputMode::Swiglu, 1, 256, 17408, 32, true, false, true, 202);
    run_producer_case("swiglu_gemmd_m64_k512_bf16", shelf::kernel::SrdInputMode::Swiglu, 64, 256, 512, 32, false, false, true, 203);
    run_producer_case("swiglu_perm_gemmd_m64_k512_bf16", shelf::kernel::SrdInputMode::Swiglu, 64, 256, 512, 32, false, true, true, 204);
    run_producer_case("swiglu_perm_gemmd_m64_k17408_bf16", shelf::kernel::SrdInputMode::Swiglu, 64, 256, 17408, 32, false, true, true, 205);
    run_producer_case("attn_gate_m1_k6144_f32", shelf::kernel::SrdInputMode::AttnGate, 1, 256, 6144, 32, false, false, false, 206);
    run_producer_case("attn_gate_gemmd_m128_k6144_bf16", shelf::kernel::SrdInputMode::AttnGate, 128, 256, 6144, 32, false, false, true, 207);
    run_producer_case("gdn_silu_m1_k6144_f32", shelf::kernel::SrdInputMode::GdnNormGate, 1, 256, 6144, 32, false, false, false, 208);
    run_producer_case("gdn_sigmoid_gemmd_m128_k6144_bf16", shelf::kernel::SrdInputMode::GdnNormGate, 128, 256, 6144, 32, true, false, true, 209);

    run_rms_m1_case("rms_m1_nores_k5120_bf16", 256, 5120, 32, false, true, true, 301);
    run_rms_m1_case("rms_m1_res_k5120_f32", 256, 5120, 32, true, true, false, 302);
    run_norm_multi_case("norm_multi_m128_c1_nores_k5120", 128, 256, 5120, 1, false, false, true, 303);
    run_norm_multi_case("norm_multi_m128_c2_res_bperm_k5120", 128, 256, 5120, 2, true, true, false, 304);
    run_norm_multi_case("norm_multi_m128_c3_res_no_k5120", 128, 256, 5120, 3, true, false, true, 305);
    run_rms_m1_case("rms_m1_overflow_k5120", 256, 5120, 32, true, true, false, 306, 1.0e20f);
    run_norm_multi_case("norm_multi_overflow_k5120", 128, 256, 5120, 2, true, true, true, 307, 1.0e20f);
    run_producer_case("gdn_zperm_silu_gemmd_m128_k6144_bf16", shelf::kernel::SrdInputMode::GdnNormGate, 128, 256, 6144, 32, false, true, true, 308);
    run_producer_case("gdn_zperm_sigmoid_gemmd_m128_k6144_bf16", shelf::kernel::SrdInputMode::GdnNormGate, 128, 256, 6144, 32, true, true, true, 309);
    {
        const uint32_t ns2[3] = {3072u, 3072u, 0u};
        run_rms_m1_multi_case("rms_m1_multi2_gateup_k5120_bf16", 2u, ns2, 5120u, 0u, false, false, true, 310);
    }
    {
        const uint32_t ns3[3] = {3072u, 1024u, 1024u};
        run_rms_m1_multi_case("rms_m1_multi3_qkv_res_no_k5120_f32", 3u, ns3, 5120u, 1u, true, true, false, 311);
    }
    {
        const uint32_t ns3s[3] = {256u, 128u, 128u};
        run_rms_m1_multi_case("rms_m1_multi3_small_overflow_k5120", 3u, ns3s, 5120u, 0u, true, true, false, 312, 1.0e20f);
    }

    run_producer_case("swiglu_m1_res_epi_inplace_k17408_bf16", shelf::kernel::SrdInputMode::Swiglu, 1, 512, 17408, 32, false, false, true, 313, true);
    run_producer_case("gdn_m1_res_epi_inplace_k6144_bf16", shelf::kernel::SrdInputMode::GdnNormGate, 1, 512, 6144, 32, false, false, true, 314, true);
    run_producer_case("gdn_m1_res_epi_5120x6144", shelf::kernel::SrdInputMode::GdnNormGate, 1, 5120, 6144, 128, false, false, true, 315, true);
    run_producer_case("attn_m1_res_epi_5120x6144", shelf::kernel::SrdInputMode::AttnGate, 1, 5120, 6144, 128, false, false, true, 316, true);
    run_case("decode_m1_tail_k96_no_rot", 1, 128, 96, 16, 1, 1, 0, true, false, 317);
    run_case("decode_m1_large_k24576_bf16", 1, 512, 24576, 64, 128, 16, 0, true, true, 318);
    run_producer_case("swiglu_m1_res_epi_large_k24576_bf16", shelf::kernel::SrdInputMode::Swiglu, 1, 512, 24576, 64, false, false, true, 319, true);
    run_case("wmma_splitk_m16_dmode0_bf16", 16, 1024, 2560, 64, 128, 16, 0, true, true, 320, true, 3);
    run_case("wmma_splitk_m32_dmode1_f32", 32, 1024, 2560, 64, 128, 16, 1, true, false, 321, true, 3);
    run_case("wmma_splitk_m64_dmode0_bf16", 64, 2560, 4096, 64, 128, 16, 0, true, true, 322, true, 3);
    run_case("wmma_splitk_m128_dmode1_bf16", 128, 2560, 4096, 64, 128, 16, 1, true, true, 323, true, 3);
    run_case("gemmd_splitk_m256_dmode0_bf16", 256, 2560, 4096, 64, 128, 16, 0, true, true, 324, true, 3);
    run_case("gemmd_splitk_m512_kv_dmode1_f32", 512, 256, 4096, 32, 128, 16, 1, false, false, 325, true, 3);
    run_case("whiten_m1_exact_mean_f32", 1, 256, 512, 32, 128, 16, 0, true, false, 401, false, 0, true, true);
    run_case("whiten_m1_no_rot_f32", 1, 256, 256, 32, 1, 1, 0, true, false, 402, false, 0, true, false);
    run_case("whiten_m1_hadn64_f32", 1, 256, 256, 32, 128, 64, 0, true, false, 403, false, 0, true, false);
    run_case("whiten_gemv_m4_bf16", 4, 256, 512, 32, 128, 16, 0, true, true, 404, false, 0, true, false);
    run_case("whiten_wmma_nosplit_m25_f32", 25, 256, 384, 32, 128, 16, 0, true, false, 405, false, 0, true, false);
    run_case("whiten_wmma_splitk_m64_bf16", 64, 1024, 2560, 64, 128, 16, 0, true, true, 406, true, 3, true, false);
    run_case("whiten_gemmd_ldsperm_m256_bf16", 256, 1024, 2560, 64, 128, 16, 0, true, true, 407, true, 2, true, false);
    run_case("whiten_gemmd_splitk_m256_f32", 256, 512, 2560, 64, 128, 16, 1, true, false, 408, true, 3, true, false);
    run_case("whiten_super64_m277_bf16", 277, 304, 384, 48, 128, 16, 0, true, true, 409, true, 0, true, false);
    run_producer_case("whiten_swiglu_perm_m128_bf16", shelf::kernel::SrdInputMode::Swiglu, 128, 256, 512, 32, false, true, true, 410, false, true);
    run_producer_case("whiten_swiglu_m1_res_add_bf16", shelf::kernel::SrdInputMode::Swiglu, 1, 512, 2560, 32, false, false, true, 411, true, true);
    run_producer_case("whiten_gdn_zperm_m128_bf16", shelf::kernel::SrdInputMode::GdnNormGate, 128, 256, 2560, 32, false, true, true, 412, false, true);
    run_rms_m1_case("whiten_rms_m1_res_bf16", 256, 2560, 32, true, true, true, 413, 1.0f, true);
    run_norm_multi_case("whiten_norm_multi_m256_c3_res_bperm", 256, 256, 2560, 3, true, true, true, 414, 1.0f, true);
    {
        const uint32_t ns3w[3] = {1024u, 512u, 512u};
        run_rms_m1_multi_case("whiten_rms_m1_multi3_qkv_bf16", 3u, ns3w, 2560u, 0u, true, true, true, 415, 1.0f, true);
    }
    run_case("all_dense_m1_whiten_f32", 1, 256, 512, 256, 128, 16, 0, true, false, 416, false, 0, true, false);
    run_case("all_dense_wmma_splitk_m64_whiten_bf16", 64, 1024, 2560, 1024, 128, 16, 0, true, true, 417, true, 3, true, false);
    run_case("all_dense_gemmd_splitk_m256_whiten_f32", 256, 512, 2560, 512, 128, 16, 0, true, false, 418, true, 3, true, false);
    run_case("all_dense_gemmd_ldsperm_m256_whiten_bf16", 256, 1024, 2560, 1024, 128, 16, 0, true, true, 419, true, 2, true, false);
    {
        const uint32_t ns3d[3] = {1024u, 512u, 512u};
        run_rms_m1_multi_case("all_dense_rms_m1_multi3_whiten_bf16", 3u, ns3d, 2560u, 0u, true, true, true, 420, 1.0f, true, true);
    }

    if (failed != 0) {
        std::printf("FAILED: %d assertions\n", failed);
        return 1;
    }
    std::printf("ALL SRD LINEAR TESTS PASSED\n");
    return 0;
}
