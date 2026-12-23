#include <shelf/core/memory/types.h>
#include <shelf/models/mistral5/kernels/dsa.h>
#include <shelf/models/mistral5/kernels/gdp.h>
#include <shelf/models/mistral5/state/graph.h>
#include <shelf/models/mistral5/kernels/moe.h>
#include <shelf/models/mistral5/kernels/mtp.h>
#include <shelf/models/mistral5/kernels/ops.h>
#include <shelf/components/spec/spec_sampling_coupling.h>
#include <shelf/models/mistral5/state/residency.h>
#include <shelf/models/mistral5/state/tp_team.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

using shelf::bf16_t;
using namespace shelf::mistral5;

struct TestCtx {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const std::string& msg) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        }
    }

    int finish(const char* name) const {
        std::printf("%s: passed=%d failed=%d\n", name, passed, failed);
        return failed == 0 ? 0 : 1;
    }
};

#define HIP_OK(expr)                                                              \
    do {                                                                          \
        const hipError_t _e = (expr);                                             \
        if (_e != hipSuccess) {                                                   \
            std::fprintf(stderr, "HIP error %s at %s:%d: %s\n",                   \
                         #expr, __FILE__, __LINE__, hipGetErrorString(_e));       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

std::uint32_t xorshift32(std::uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

float rand_f32(std::uint32_t& s, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(s) & 0x00ffffffu) / 16777216.0f;
    return lo + (hi - lo) * u;
}

bf16_t f32_to_bf16(float x) noexcept {
    std::uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16u) & 1u);
    const std::uint16_t bits = static_cast<std::uint16_t>(u >> 16u);
    bf16_t out{};
    std::memcpy(&out, &bits, sizeof(bits));
    return out;
}

float bf16_to_f32(bf16_t b) noexcept {
    std::uint16_t bits = 0u;
    std::memcpy(&bits, &b, sizeof(bits));
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16u;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

struct ParityMetrics {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double kld = 0.0;
    bool top1_match = false;
};

ParityMetrics compare_vectors(const std::vector<float>& ref, const std::vector<float>& got) {
    ParityMetrics m{};
    double dot = 0.0, nr = 0.0, ng = 0.0;
    double max_a = 0.0;
    for (std::size_t i = 0u; i < ref.size(); ++i) {
        const double r = ref[i];
        const double g = got[i];
        dot += r * g;
        nr += r * r;
        ng += g * g;
        const double d = std::fabs(r - g);
        if (d > max_a) max_a = d;
    }
    m.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    m.max_abs = max_a;

    // Softmax KL divergence & Top-1 over the output vector (treating as distribution proxy)
    const float rmax = *std::max_element(ref.begin(), ref.end());
    const float gmax = *std::max_element(got.begin(), got.end());
    std::size_t r_top = static_cast<std::size_t>(std::distance(ref.begin(), std::max_element(ref.begin(), ref.end())));
    std::size_t g_top = static_cast<std::size_t>(std::distance(got.begin(), std::max_element(got.begin(), got.end())));
    m.top1_match = (r_top == g_top);

    double rsum = 0.0, gsum = 0.0;
    for (std::size_t i = 0u; i < ref.size(); ++i) {
        rsum += std::exp(static_cast<double>(ref[i] - rmax));
        gsum += std::exp(static_cast<double>(got[i] - gmax));
    }
    double kl = 0.0;
    for (std::size_t i = 0u; i < ref.size(); ++i) {
        const double p = std::exp(static_cast<double>(ref[i] - rmax)) / rsum;
        const double q = std::exp(static_cast<double>(got[i] - gmax)) / gsum;
        if (p > 1e-12 && q > 1e-12) {
            kl += p * std::log(p / q);
        }
    }
    m.kld = std::max(0.0, kl);
    return m;
}

template <typename Fn>
double measure_us(hipStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        if (fn() != hipSuccess) return -1.0;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return -1.0;
    hipEvent_t s = nullptr, e = nullptr;
    if (hipEventCreate(&s) != hipSuccess || hipEventCreate(&e) != hipSuccess) {
        if (s) (void)hipEventDestroy(s);
        if (e) (void)hipEventDestroy(e);
        return -1.0;
    }
    if (hipEventRecord(s, stream) != hipSuccess) return -1.0;
    for (int i = 0; i < iters; ++i) {
        if (fn() != hipSuccess) return -1.0;
    }
    if (hipEventRecord(e, stream) != hipSuccess) return -1.0;
    if (hipEventSynchronize(e) != hipSuccess) return -1.0;
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, s, e);
    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

int test_dual_mixed(TestCtx& ctx, hipStream_t stream) {
    // 8 列単位で割り切れない出力と、最後の wave に端数がある入力を同時に検査する。
    constexpr std::uint32_t k = 264u, n0 = 3u, n1 = 8u;
    bf16_t *x = nullptr, *w = nullptr, *y1 = nullptr;
    float* y0 = nullptr;
    HIP_OK(hipMalloc(&x, 4u * k * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&w, (n0 + n1) * k * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&y0, 4u * n0 * sizeof(float)));
    HIP_OK(hipMalloc(&y1, 4u * n1 * sizeof(bf16_t)));
    std::vector<bf16_t> hx(4u * k), hw((n0 + n1) * k);
    for (std::uint32_t i = 0u; i < hx.size(); ++i) hx[i] = f32_to_bf16(1.0f + i / k);
    for (std::uint32_t i = 0u; i < hw.size(); ++i) hw[i] = f32_to_bf16(1.0f + i / k);
    HIP_OK(hipMemcpy(x, hx.data(), hx.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(w, hw.data(), hw.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    auto launch = [&](std::uint32_t rows, std::uint32_t cols, const bf16_t* input) {
        return launch_bf16_dual_mixed_linear(w, n0, y0, w + n0 * k, n1, y1, input, rows, cols, stream);
    };
    ctx.check(launch(5u, k, x) == hipErrorNotSupported && launch(1u, k - 1u, x) == hipErrorNotSupported &&
                  launch(1u, k, x + 1u) == hipErrorNotSupported,
              "BF16 混合出力の行数、入力幅、整列の検査");
    for (std::uint32_t rows = 1u; rows <= 4u; ++rows) {
        HIP_OK(launch(rows, k, x));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> a(rows * n0);
        std::vector<bf16_t> b(rows * n1);
        HIP_OK(hipMemcpy(a.data(), y0, a.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(b.data(), y1, b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        bool ok = true;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t c = 0u; c < n0 + n1; ++c) {
                const float expected = static_cast<float>((r + 1u) * (c + 1u) * k);
                ok = ok && (c < n0 ? a[r * n0 + c] == expected
                                    : b[r * n1 + c - n0].data == f32_to_bf16(expected).data);
            }
        }
        ctx.check(ok, "BF16 混合出力の端数処理 rows=" + std::to_string(rows));
    }
    HIP_OK(hipFree(x));
    HIP_OK(hipFree(w));
    HIP_OK(hipFree(y0));
    HIP_OK(hipFree(y1));
    return 0;
}

int test_and_bench_splitk_mqa(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    constexpr std::uint32_t kNumQHeads = 16u;  // TP=2 realistic Mistral 5 (32 / 2 = 16)
    constexpr std::uint32_t kNumKvHeads = 1u;
    constexpr std::uint32_t kHeadDim = 256u;
    constexpr std::uint32_t kMaxSeq = 4096u;
    constexpr std::uint32_t kTopk = 2048u;
    constexpr std::uint32_t kMaxRows = 16u;
    constexpr std::uint32_t kPageSize = 16u;
    constexpr std::uint32_t kMaxSlots = 4u;
    constexpr std::uint32_t kPagesPerSlot = kMaxSeq / kPageSize;
    constexpr std::uint32_t kTotalPages = kMaxSlots * kPagesPerSlot;

    std::uint32_t rng = 0x12345678u;
    std::vector<bf16_t> h_q(kMaxRows * kNumQHeads * kHeadDim);
    for (auto& v : h_q) v = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));

    std::vector<bf16_t> h_k_src(kMaxSeq * kHeadDim);
    std::vector<bf16_t> h_v_src(kMaxSeq * kHeadDim);
    for (std::size_t i = 0u; i < h_k_src.size(); ++i) {
        h_k_src[i] = f32_to_bf16(rand_f32(rng, -0.6f, 0.6f));
        h_v_src[i] = f32_to_bf16(rand_f32(rng, -0.6f, 0.6f));
    }

    // Allocate device buffers
    bf16_t* d_q = nullptr;
    bf16_t* d_k_src = nullptr;
    bf16_t* d_v_src = nullptr;
    std::uint8_t* d_kv_fp8 = nullptr;
    bf16_t* d_k_bf16 = nullptr;
    bf16_t* d_v_bf16 = nullptr;
    bf16_t* d_out_ref = nullptr;
    bf16_t* d_out_sk = nullptr;
    float* d_po_ref = nullptr;
    float* d_plse_ref = nullptr;
    float* d_po_sk = nullptr;
    float* d_plse_sk = nullptr;
    float* d_sk_o = nullptr;
    float* d_sk_lse = nullptr;
    std::int32_t* d_topk_idx = nullptr;
    std::uint32_t* d_topk_cnt = nullptr;
    std::int32_t* d_page_table = nullptr;
    Mistral5BatchDescriptor* d_batch = nullptr;

    const std::size_t fp8_bytes = static_cast<std::size_t>(kTotalPages) * kPageSize * 544u;
    const std::size_t bf16_elems = static_cast<std::size_t>(kTotalPages) * kPageSize * kHeadDim;
    HIP_OK(hipMalloc(&d_q, h_q.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_src, h_k_src.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_v_src, h_v_src.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_kv_fp8, fp8_bytes));
    HIP_OK(hipMalloc(&d_k_bf16, bf16_elems * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_v_bf16, bf16_elems * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_out_ref, kMaxRows * kNumQHeads * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_out_sk, kMaxRows * kNumQHeads * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_po_ref, kMaxRows * kNumQHeads * kHeadDim * sizeof(float)));
    HIP_OK(hipMalloc(&d_plse_ref, kMaxRows * kNumQHeads * sizeof(float)));
    HIP_OK(hipMalloc(&d_po_sk, kMaxRows * kNumQHeads * kHeadDim * sizeof(float)));
    HIP_OK(hipMalloc(&d_plse_sk, kMaxRows * kNumQHeads * sizeof(float)));
    HIP_OK(hipMalloc(&d_sk_o, static_cast<std::size_t>(kMqaSplitKMaxSlots) * kNumQHeads * kHeadDim * sizeof(float)));
    HIP_OK(hipMalloc(&d_sk_lse, static_cast<std::size_t>(kMqaSplitKMaxSlots) * kNumQHeads * sizeof(float)));
    HIP_OK(hipMalloc(&d_topk_idx, kMaxRows * kTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_topk_cnt, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_page_table, kMaxSlots * kPagesPerSlot * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_batch, sizeof(Mistral5BatchDescriptor)));

    HIP_OK(hipMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_k_src, h_k_src.data(), h_k_src.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_v_src, h_v_src.data(), h_v_src.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));

    // Populate contiguous slot 0 KV caches (both FP8 and BF16) for 0..kMaxSeq-1
    HIP_OK(launch_kv_write_fp8(d_k_src, d_v_src, d_kv_fp8, 0u, kMaxSeq, kNumKvHeads, stream));
    HIP_OK(launch_kv_write_bf16(d_k_src, d_v_src, d_k_bf16, d_v_bf16, 0u, kMaxSeq, kNumKvHeads, kHeadDim, stream));

    // Populate shuffled page table for non-contiguous slots 0..3
    std::vector<std::int32_t> h_pt(kMaxSlots * kPagesPerSlot, -1);
    for (std::uint32_t s = 0u; s < kMaxSlots; ++s) {
        for (std::uint32_t lp = 0u; lp < kPagesPerSlot; ++lp) {
            h_pt[s * kPagesPerSlot + lp] = static_cast<std::int32_t>(((lp * 3u + s) % kPagesPerSlot) + s * kPagesPerSlot);
        }
    }
    HIP_OK(hipMemcpyAsync(d_page_table, h_pt.data(), h_pt.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));
    for (std::uint32_t s = 0u; s < kMaxSlots; ++s) {
        HIP_OK(launch_kv_write_fp8(
            d_k_src, d_v_src, d_kv_fp8, 0u, 2048u, kNumKvHeads, stream,
            0u, 1u, kPageSize, nullptr, nullptr, d_page_table, kPagesPerSlot, s));
    }
    // 連続領域の照合が完了してからページ表経由の KV に上書きする。
    HIP_OK(launch_kv_write_fp8(d_k_src, d_v_src, d_kv_fp8, 0u, kMaxSeq, kNumKvHeads, stream));

    // Prepare random valid Top-K indices for indexed tests
    std::vector<std::int32_t> h_idx(kMaxRows * kTopk);
    std::vector<std::uint32_t> h_cnt(kMaxRows, kTopk);
    for (std::uint32_t r = 0u; r < kMaxRows; ++r) {
        for (std::uint32_t k = 0u; k < kTopk; ++k) {
            h_idx[r * kTopk + k] = static_cast<std::int32_t>((k * 2u + r) % kMaxSeq);
        }
    }
    HIP_OK(hipMemcpyAsync(d_topk_idx, h_idx.data(), h_idx.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_topk_cnt, h_cnt.data(), h_cnt.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipStreamSynchronize(stream));

    auto fetch_bf16 = [&](const bf16_t* dev, std::uint32_t rows) -> std::vector<float> {
        std::vector<bf16_t> raw(static_cast<std::size_t>(rows) * kNumQHeads * kHeadDim);
        (void)hipMemcpy(raw.data(), dev, raw.size() * sizeof(bf16_t), hipMemcpyDeviceToHost);
        std::vector<float> f(raw.size());
        for (std::size_t i = 0u; i < raw.size(); ++i) f[i] = bf16_to_f32(raw[i]);
        return f;
    };

    // 1. Parity across (rows, K, fp8/bf16, indexed/non-indexed)
    for (const bool fp8 : {true, false}) {
        for (const bool indexed : {false, true}) {
            for (const std::uint32_t rows : {1u, 4u, 16u}) {
                const std::uint32_t K = indexed ? 2048u : 2048u;
                const std::uint32_t base_pos = K - rows;
                HIP_OK(launch_sparse_mqa_attention(
                    d_q, fp8 ? d_kv_fp8 : nullptr, fp8 ? nullptr : d_k_bf16, fp8 ? nullptr : d_v_bf16,
                    fp8, indexed ? d_topk_idx : nullptr, indexed ? d_topk_cnt : nullptr, indexed,
                    d_out_ref, base_pos, rows, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
                    nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
                    d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, /*force_splitk_mode=*/0));
                HIP_OK(launch_sparse_mqa_attention(
                    d_q, fp8 ? d_kv_fp8 : nullptr, fp8 ? nullptr : d_k_bf16, fp8 ? nullptr : d_v_bf16,
                    fp8, indexed ? d_topk_idx : nullptr, indexed ? d_topk_cnt : nullptr, indexed,
                    d_out_sk, base_pos, rows, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
                    nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
                    d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, /*force_splitk_mode=*/1));
                HIP_OK(hipStreamSynchronize(stream));
                const auto ref = fetch_bf16(d_out_ref, rows);
                const auto sk = fetch_bf16(d_out_sk, rows);
                const auto m = compare_vectors(ref, sk);
                ctx.check(m.cos_sim > 0.99999 && m.kld < 1e-4 && m.top1_match && m.max_abs < 2e-2,
                          "Split-K MQA parity fp8=" + std::to_string(fp8) +
                              " idx=" + std::to_string(indexed) + " rows=" + std::to_string(rows) +
                              " cos=" + std::to_string(m.cos_sim) + " kld=" + std::to_string(m.kld) +
                              " max_abs=" + std::to_string(m.max_abs));
            }
        }
    }

    // 2. DCP partial LSE parity (fp8, rows=4, K=2048)
    {
        const std::uint32_t rows = 4u;
        const std::uint32_t base_pos = 2044u;
        HIP_OK(launch_sparse_mqa_attention(
            d_q, d_kv_fp8, nullptr, nullptr, true, nullptr, nullptr, false,
            nullptr, base_pos, rows, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
            d_po_ref, d_plse_ref, 0u, 2u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
            d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, 0));
        HIP_OK(launch_sparse_mqa_attention(
            d_q, d_kv_fp8, nullptr, nullptr, true, nullptr, nullptr, false,
            nullptr, base_pos, rows, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
            d_po_sk, d_plse_sk, 0u, 2u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
            d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, 1));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> po_r(rows * kNumQHeads * kHeadDim), po_s(rows * kNumQHeads * kHeadDim);
        std::vector<float> lse_r(rows * kNumQHeads), lse_s(rows * kNumQHeads);
        HIP_OK(hipMemcpy(po_r.data(), d_po_ref, po_r.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(po_s.data(), d_po_sk, po_s.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(lse_r.data(), d_plse_ref, lse_r.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(lse_s.data(), d_plse_sk, lse_s.size() * sizeof(float), hipMemcpyDeviceToHost));
        const auto m_o = compare_vectors(po_r, po_s);
        double max_lse = 0.0;
        for (std::size_t i = 0u; i < lse_r.size(); ++i) {
            max_lse = std::max(max_lse, std::fabs(static_cast<double>(lse_r[i] - lse_s[i])));
        }
        ctx.check(m_o.cos_sim > 0.99999 && m_o.kld < 1e-4 && m_o.top1_match && max_lse < 1e-4,
                  "Split-K MQA DCP partial LSE parity cos=" + std::to_string(m_o.cos_sim) +
                      " max_lse=" + std::to_string(max_lse));
    }

    // 最初のページを持たないランクでは、空の分割の作業領域を読んではならない。
    HIP_OK(hipMemsetAsync(d_sk_o, 0xff, kMqaSplitKMaxSlots * kNumQHeads * kHeadDim * sizeof(float), stream));
    HIP_OK(launch_sparse_mqa_attention(
        d_q, d_kv_fp8, nullptr, nullptr, true, nullptr, nullptr, false,
        nullptr, kPageSize - 1u, 1u, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
        d_po_sk, d_plse_sk, 1u, 2u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
        d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, 1));
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<float> empty_out(kNumQHeads * kHeadDim), empty_lse(kNumQHeads);
    HIP_OK(hipMemcpy(empty_out.data(), d_po_sk, empty_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(empty_lse.data(), d_plse_sk, empty_lse.size() * sizeof(float), hipMemcpyDeviceToHost));
    ctx.check(std::all_of(empty_out.begin(), empty_out.end(), [](float v) { return v == 0.0f; }) &&
                  std::all_of(empty_lse.begin(), empty_lse.end(), [](float v) { return std::isinf(v) && v < 0.0f; }),
              "空の DCP ランクでは部分出力が 0、LSE が負の無限大");

    // 3. Microbenchmark (before overwriting KV with paged table): rows={1,4,16} x K={128,512,2048}
    if (run_bench) {
        std::printf("\n=== GPU[1] Microbench: sparse_mqa_attn (FP8 KV, Q=16, KV=1, D=256) ===\n");
        std::printf("| rows | K | 1-CTA (us) | Split-K (us) | Speedup |\n");
        std::printf("|---:|---:|---:|---:|---:|\n");
        for (const std::uint32_t rows : {1u, 4u, 16u}) {
            for (const std::uint32_t K : {128u, 512u, 2048u}) {
                const std::uint32_t base_pos = K - rows;
                const double t_1cta = measure_us(stream, 10, 50, [&]() {
                    return launch_sparse_mqa_attention(
                        d_q, d_kv_fp8, nullptr, nullptr, true, nullptr, nullptr, false,
                        d_out_ref, base_pos, rows, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
                        nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
                        d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, 0);
                });
                const double t_sk = measure_us(stream, 10, 50, [&]() {
                    return launch_sparse_mqa_attention(
                        d_q, d_kv_fp8, nullptr, nullptr, true, nullptr, nullptr, false,
                        d_out_sk, base_pos, rows, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
                        nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
                        d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, 1);
                });
                const double sp = (t_sk > 0.0) ? (t_1cta / t_sk) : 0.0;
                std::printf("| %u | %u | %.2f | %.2f | %.2fx |\n", rows, K, t_1cta, t_sk, sp);
            }
        }
    }

    // 4. Continuous-batching paged slot table + HIP Graph capture/replay parity
    {
        for (std::uint32_t s = 0u; s < kMaxSlots; ++s) {
            HIP_OK(launch_kv_write_fp8(
                d_k_src, d_v_src, d_kv_fp8, 0u, 2048u, kNumKvHeads, stream,
                0u, 1u, kPageSize, nullptr, nullptr, d_page_table, kPagesPerSlot, s));
        }
        Mistral5BatchDescriptor b{};
        b.num_rows = 4u;
        b.num_lanes = 4u;
        b.max_row_pos = 2047u;
        const std::uint32_t slots[4] = {3u, 1u, 0u, 2u};
        const std::uint32_t poss[4] = {2047u, 1023u, 511u, 1777u};
        for (std::uint32_t r = 0u; r < 4u; ++r) {
            b.row_slot[r] = slots[r];
            b.row_pos[r] = poss[r];
            b.lane_slot[r] = slots[r];
            b.lane_row_start[r] = r;
            b.lane_row_count[r] = 1u;
            b.lane_last_row[r] = r;
        }
        HIP_OK(hipMemcpyAsync(d_batch, &b, sizeof(b), hipMemcpyHostToDevice, stream));
        HIP_OK(launch_sparse_mqa_attention(
            d_q, d_kv_fp8, nullptr, nullptr, true, nullptr, nullptr, false,
            d_out_ref, 0u, 4u, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, d_batch, d_page_table, kPagesPerSlot, 0u,
            d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, 0));

        // Capture Split-K paged MQA inside a HIP Graph and replay it!
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        const hipError_t cap_launch_err = launch_sparse_mqa_attention(
            d_q, d_kv_fp8, nullptr, nullptr, true, nullptr, nullptr, false,
            d_out_sk, 0u, 4u, kTopk, kNumQHeads, kNumKvHeads, kHeadDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, d_batch, d_page_table, kPagesPerSlot, 0u,
            d_sk_o, d_sk_lse, kMqaSplitKMaxSlots, 1);
        hipGraph_t graph = nullptr;
        HIP_OK(hipStreamEndCapture(stream, &graph));
        ctx.check(cap_launch_err == hipSuccess && graph != nullptr, "Split-K paged MQA HIP Graph capture");
        hipGraphExec_t exec = nullptr;
        HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP_OK(hipGraphLaunch(exec, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipGraphDestroy(graph));

        const auto ref = fetch_bf16(d_out_ref, 4u);
        const auto sk = fetch_bf16(d_out_sk, 4u);
        const auto m = compare_vectors(ref, sk);
        ctx.check(m.cos_sim > 0.99999 && m.kld < 1e-4 && m.top1_match,
                  "Split-K paged CB + HIP Graph parity cos=" + std::to_string(m.cos_sim) +
                      " kld=" + std::to_string(m.kld));
    }

    (void)hipFree(d_q);
    (void)hipFree(d_k_src);
    (void)hipFree(d_v_src);
    (void)hipFree(d_kv_fp8);
    (void)hipFree(d_k_bf16);
    (void)hipFree(d_v_bf16);
    (void)hipFree(d_out_ref);
    (void)hipFree(d_out_sk);
    (void)hipFree(d_po_ref);
    (void)hipFree(d_plse_ref);
    (void)hipFree(d_po_sk);
    (void)hipFree(d_plse_sk);
    (void)hipFree(d_sk_o);
    (void)hipFree(d_sk_lse);
    (void)hipFree(d_topk_idx);
    (void)hipFree(d_topk_cnt);
    (void)hipFree(d_page_table);
    (void)hipFree(d_batch);
    return 0;
}

int test_and_bench_multicta_topk(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    constexpr std::uint32_t kMaxRows = 16u;
    constexpr std::uint32_t kMaxL = 47000u;
    constexpr std::uint32_t kTopk = 2048u;

    float* d_scores = nullptr;
    std::int32_t* d_idx_ref = nullptr;
    std::uint32_t* d_cnt_ref = nullptr;
    float* d_sc_ref = nullptr;
    std::int32_t* d_idx_mc = nullptr;
    std::uint32_t* d_cnt_mc = nullptr;
    float* d_sc_mc = nullptr;
    std::uint32_t* d_part_hist = nullptr;
    std::uint32_t* d_state = nullptr;
    std::uint32_t* d_cand_idx = nullptr;
    std::uint32_t* d_cand_key = nullptr;

    HIP_OK(hipMalloc(&d_scores, static_cast<std::size_t>(kMaxRows) * kMaxL * sizeof(float)));
    HIP_OK(hipMalloc(&d_idx_ref, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_cnt_ref, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_sc_ref, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(float)));
    HIP_OK(hipMalloc(&d_idx_mc, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_cnt_mc, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_sc_mc, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(float)));
    HIP_OK(hipMalloc(&d_part_hist, static_cast<std::size_t>(kDsaTopkMultiCtaMaxSlotProduct) * 2048u * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_state, static_cast<std::size_t>(kDsaTopkMultiCtaMaxRows) * kDsaTopkMultiCtaStateWords * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_cand_idx, static_cast<std::size_t>(kDsaTopkMultiCtaMaxRows) * kDsaTopkMultiCtaCandCap * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_cand_key, static_cast<std::size_t>(kDsaTopkMultiCtaMaxRows) * kDsaTopkMultiCtaCandCap * sizeof(std::uint32_t)));

    auto run_case = [&](const std::string& label, std::uint32_t rows, std::uint32_t L,
                        int mode_pattern, std::uint32_t dcp_world, std::uint32_t dcp_rank) -> int {
        std::uint32_t rng = 0xabcdef01u ^ (rows * 97u) ^ L ^ (static_cast<std::uint32_t>(mode_pattern) * 131u);
        std::vector<float> h_sc(static_cast<std::size_t>(rows) * L);
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t i = 0u; i < L; ++i) {
                if (mode_pattern == 0) {
                    h_sc[static_cast<std::size_t>(r) * L + i] = rand_f32(rng, -10.0f, 10.0f);
                } else if (mode_pattern == 1) {
                    // Quantized scores with heavy ties (16 buckets)
                    h_sc[static_cast<std::size_t>(r) * L + i] =
                        static_cast<float>(static_cast<int>(xorshift32(rng) % 16u) - 8) * 0.5f;
                } else {
                    // All identical scores (> cand_cap ties)
                    h_sc[static_cast<std::size_t>(r) * L + i] = 1.25f;
                }
            }
        }
        HIP_OK(hipMemcpyAsync(d_scores, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        // 最後の部分ページを含め、指定ランクの有効長がちょうど L になる位置。
        const std::uint32_t last = ((L - 1u) / 16u * dcp_world + dcp_rank) * 16u + (L - 1u) % 16u;
        const std::uint32_t base_pos = last + 1u - rows;
        HIP_OK(launch_dsa_topk(
            d_scores, d_idx_ref, d_cnt_ref, base_pos, rows, L, kTopk, stream,
            dcp_world > 1u ? d_sc_ref : nullptr, dcp_rank, dcp_world, 16u, nullptr, nullptr, 0u,
            d_part_hist, d_state, d_cand_idx, d_cand_key, kDsaTopkMultiCtaCandCap, /*force_multicta_mode=*/0));
        HIP_OK(launch_dsa_topk(
            d_scores, d_idx_mc, d_cnt_mc, base_pos, rows, L, kTopk, stream,
            dcp_world > 1u ? d_sc_mc : nullptr, dcp_rank, dcp_world, 16u, nullptr, nullptr, 0u,
            d_part_hist, d_state, d_cand_idx, d_cand_key, kDsaTopkMultiCtaCandCap, /*force_multicta_mode=*/1));
        HIP_OK(hipStreamSynchronize(stream));

        std::vector<std::int32_t> ir(rows * kTopk), im(rows * kTopk);
        std::vector<std::uint32_t> cr(rows), cm(rows);
        std::vector<float> sr(rows * kTopk), sm(rows * kTopk);
        HIP_OK(hipMemcpy(ir.data(), d_idx_ref, ir.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(im.data(), d_idx_mc, im.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(cr.data(), d_cnt_ref, cr.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(cm.data(), d_cnt_mc, cm.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        if (dcp_world > 1u) {
            HIP_OK(hipMemcpy(sr.data(), d_sc_ref, sr.size() * sizeof(float), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(sm.data(), d_sc_mc, sm.size() * sizeof(float), hipMemcpyDeviceToHost));
        }

        bool exact = true;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            if (cr[r] != cm[r] || cr[r] != kTopk) {
                exact = false;
                break;
            }
            if (dcp_world > 1u) {
                std::vector<std::pair<std::int32_t, float>> ar, am;
                ar.reserve(kTopk);
                am.reserve(kTopk);
                for (std::uint32_t k = 0u; k < kTopk; ++k) {
                    ar.emplace_back(ir[r * kTopk + k], sr[r * kTopk + k]);
                    am.emplace_back(im[r * kTopk + k], sm[r * kTopk + k]);
                }
                std::sort(ar.begin(), ar.end());
                std::sort(am.begin(), am.end());
                if (ar != am) exact = false;
            } else {
                std::vector<std::int32_t> ar(ir.begin() + r * kTopk, ir.begin() + (r + 1u) * kTopk);
                std::vector<std::int32_t> am(im.begin() + r * kTopk, im.begin() + (r + 1u) * kTopk);
                std::sort(ar.begin(), ar.end());
                std::sort(am.begin(), am.end());
                if (ar != am) exact = false;
            }
        }
        ctx.check(exact, "Multi-CTA dsa_topk 100% exact set match: " + label);
        return 0;
    };

    if (run_case("smooth_r1_L4096", 1u, 4096u, 0, 1u, 0u) != 0) return 1;
    if (run_case("smooth_r4_L16384", 4u, 16384u, 0, 1u, 0u) != 0) return 1;
    if (run_case("smooth_r4_L47000", 4u, 47000u, 0, 1u, 0u) != 0) return 1;
    if (run_case("heavy_ties_r4_L16384", 4u, 16384u, 1, 1u, 0u) != 0) return 1;
    if (run_case("all_ties_overflow_candcap_r2_L16384", 2u, 16384u, 2, 1u, 0u) != 0) return 1;
    if (run_case("dcp2_rank0_r4_L23500", 4u, 23500u, 0, 2u, 0u) != 0) return 1;
    if (run_case("dcp2_rank1_ties_r4_L23500", 4u, 23500u, 1, 2u, 1u) != 0) return 1;
    if (run_case("unaligned_stride_r4_L4097", 4u, 4097u, 0, 1u, 0u) != 0) return 1;
    if (run_case("heavy_ties_r2_L47000", 2u, 47000u, 1, 1u, 0u) != 0) return 1;
    {
        constexpr std::uint32_t kCpuL = 4097u;
        std::uint32_t crng = 0x31415926u;
        std::vector<float> h_c(2u * kCpuL);
        for (std::uint32_t i = 0u; i < kCpuL; ++i) {
            h_c[i] = rand_f32(crng, -5.0f, 5.0f);
            h_c[kCpuL + i] = static_cast<float>(static_cast<int>(xorshift32(crng) % 12u) - 6) * 0.25f;
        }
        HIP_OK(hipMemcpyAsync(d_scores, h_c.data(), h_c.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_OK(launch_dsa_topk(
            d_scores, d_idx_ref, d_cnt_ref, kCpuL - 2u, 2u, kCpuL, kTopk, stream,
            nullptr, 0u, 1u, 16u, nullptr, nullptr, 0u,
            d_part_hist, d_state, d_cand_idx, d_cand_key, kDsaTopkMultiCtaCandCap, 0));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<std::int32_t> got_i(2u * kTopk);
        std::vector<std::uint32_t> got_c(2u);
        HIP_OK(hipMemcpy(got_i.data(), d_idx_ref, got_i.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_c.data(), d_cnt_ref, got_c.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        bool cpu_ok = true;
        for (std::uint32_t r = 0u; r < 2u; ++r) {
            const std::uint32_t valid = kCpuL - 2u + r + 1u;
            std::vector<std::pair<float, std::int32_t>> ref_p;
            ref_p.reserve(valid);
            for (std::uint32_t j = 0u; j < valid; ++j) {
                ref_p.emplace_back(h_c[r * kCpuL + j], static_cast<std::int32_t>(j));
            }
            std::nth_element(
                ref_p.begin(), ref_p.begin() + kTopk, ref_p.end(),
                [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
            std::vector<std::int32_t> exp_idx(kTopk);
            for (std::uint32_t k = 0u; k < kTopk; ++k) exp_idx[k] = ref_p[k].second;
            std::sort(exp_idx.begin(), exp_idx.end());
            std::vector<std::int32_t> act_idx(got_i.begin() + r * kTopk, got_i.begin() + (r + 1u) * kTopk);
            std::sort(act_idx.begin(), act_idx.end());
            if (got_c[r] != kTopk || exp_idx != act_idx) cpu_ok = false;
        }
        ctx.check(cpu_ok, "1-CTA dsa_topk 100% exact CPU nth_element match (smooth + ties + unaligned stride)");
    }

    // 行境界の超過と、同点・非有限値を含む場合の選択順を独立に検査する。
    ctx.check(launch_dsa_topk(d_scores, d_idx_ref, d_cnt_ref, 46996u, 4u, 23500u, kTopk,
                              stream, nullptr, 0u, 2u, 16u) == hipErrorInvalidValue,
              "DCP の部分ページによる行幅超過を拒否");
    ctx.check(launch_dsa_topk(d_scores, d_idx_ref, d_cnt_ref, 4096u, 1u, 4097u, 2049u,
                              stream) == hipErrorInvalidValue, "K の上限を検査");
    for (const std::uint32_t n : {3584u, 3585u, 8193u}) {
        std::vector<float> sc(n + 5u, -1.0f);
        sc[0] = NAN;
        sc[1] = -INFINITY;
        sc[2] = -0.0f;
        sc[3] = 0.0f;
        sc[4] = INFINITY;
        const auto len = static_cast<std::uint32_t>(sc.size());
        HIP_OK(hipMemcpyAsync(d_scores, sc.data(), len * sizeof(float), hipMemcpyHostToDevice, stream));
        for (const int mode : {0, 1, 2}) {
            HIP_OK(launch_dsa_topk(d_scores, d_idx_ref, d_cnt_ref, len - 1u, 1u, len, kTopk, stream,
                nullptr, 0u, 1u, 16u, nullptr, nullptr, 0u, d_part_hist + (mode == 2 ? 1 : 0),
                d_state, d_cand_idx, d_cand_key, kDsaTopkMultiCtaCandCap, mode));
            HIP_OK(hipStreamSynchronize(stream));
            std::vector<std::int32_t> got(kTopk);
            std::uint32_t count = 0u;
            HIP_OK(hipMemcpy(got.data(), d_idx_ref, kTopk * sizeof(std::int32_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(&count, d_cnt_ref, sizeof(count), hipMemcpyDeviceToHost));
            std::sort(got.begin(), got.end());
            bool ok = count == kTopk;
            for (std::uint32_t i = 0; i < kTopk; ++i) ok &= got[i] == static_cast<std::int32_t>(i + 2u);
            ctx.check(ok, "同点の先頭位置を選択 n=" + std::to_string(n) + " mode=" + std::to_string(mode));
        }
    }

    // HIP Graph capture/replay verification for Multi-CTA dsa_topk
    {
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        const hipError_t cap_err = launch_dsa_topk(
            d_scores, d_idx_mc, d_cnt_mc, 16380u, 4u, 16384u, kTopk, stream,
            nullptr, 0u, 1u, 16u, nullptr, nullptr, 0u,
            d_part_hist, d_state, d_cand_idx, d_cand_key, kDsaTopkMultiCtaCandCap, 1);
        hipGraph_t graph = nullptr;
        HIP_OK(hipStreamEndCapture(stream, &graph));
        ctx.check(cap_err == hipSuccess && graph != nullptr, "Multi-CTA dsa_topk HIP Graph capture");
        hipGraphExec_t exec = nullptr;
        HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP_OK(hipGraphLaunch(exec, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipGraphDestroy(graph));
    }

    if (run_bench) {
        std::printf("\n=== GPU[1] Microbench: dsa_topk (topk=2048) ===\n");
        std::printf("| rows | L | 1-CTA (us) | Multi-CTA (us) | Speedup |\n");
        std::printf("|---:|---:|---:|---:|---:|\n");
        std::uint32_t rng = 0x55aa1234u;
        std::vector<float> h_sc(static_cast<std::size_t>(4u) * kMaxL);
        for (auto& v : h_sc) v = rand_f32(rng, -10.0f, 10.0f);
        HIP_OK(hipMemcpyAsync(d_scores, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_OK(hipStreamSynchronize(stream));

        for (const std::uint32_t rows : {1u, 4u}) {
            for (const std::uint32_t L : {4096u, 16384u, 47000u}) {
                const std::uint32_t base_pos = L - rows;
                const double t_1cta = measure_us(stream, 10, 50, [&]() {
                    return launch_dsa_topk(
                        d_scores, d_idx_ref, d_cnt_ref, base_pos, rows, L, kTopk, stream,
                        nullptr, 0u, 1u, 16u, nullptr, nullptr, 0u,
                        d_part_hist, d_state, d_cand_idx, d_cand_key, kDsaTopkMultiCtaCandCap, 0);
                });
                const double t_mc = measure_us(stream, 10, 50, [&]() {
                    return launch_dsa_topk(
                        d_scores, d_idx_mc, d_cnt_mc, base_pos, rows, L, kTopk, stream,
                        nullptr, 0u, 1u, 16u, nullptr, nullptr, 0u,
                        d_part_hist, d_state, d_cand_idx, d_cand_key, kDsaTopkMultiCtaCandCap, 1);
                });
                const double sp = (t_mc > 0.0) ? (t_1cta / t_mc) : 0.0;
                std::printf("| %u | %u | %.2f | %.2f | %.2fx |\n", rows, L, t_1cta, t_mc, sp);
            }
        }
    }

    (void)hipFree(d_scores);
    (void)hipFree(d_idx_ref);
    (void)hipFree(d_cnt_ref);
    (void)hipFree(d_sc_ref);
    (void)hipFree(d_idx_mc);
    (void)hipFree(d_cnt_mc);
    (void)hipFree(d_sc_mc);
    (void)hipFree(d_part_hist);
    (void)hipFree(d_state);
    (void)hipFree(d_cand_idx);
    (void)hipFree(d_cand_key);
    return 0;
}

int test_and_bench_dcp_packed_merge(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    constexpr std::uint32_t kMaxRows = 512u;
    constexpr std::uint32_t kTopk = 2048u;
    constexpr std::uint32_t kPageSize = 16u;

    float* d_r0_sc = nullptr;
    std::int32_t* d_r0_pos = nullptr;
    std::uint32_t* d_r0_cnt = nullptr;
    float* d_r1_sc = nullptr;
    std::int32_t* d_r1_pos = nullptr;
    std::uint32_t* d_r1_cnt = nullptr;
    void* d_stage_a = nullptr;
    void* d_stage_b = nullptr;
    std::int32_t* d_own_ref = nullptr;
    std::uint32_t* d_cnt_ref = nullptr;
    std::int32_t* d_own_pk = nullptr;
    std::uint32_t* d_cnt_pk = nullptr;

    const std::size_t entries = static_cast<std::size_t>(kMaxRows) * kTopk;
    HIP_OK(hipMalloc(&d_r0_sc, entries * sizeof(float)));
    HIP_OK(hipMalloc(&d_r0_pos, entries * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_r0_cnt, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_r1_sc, entries * sizeof(float)));
    HIP_OK(hipMalloc(&d_r1_pos, entries * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_r1_cnt, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_stage_a, entries * 8u));
    HIP_OK(hipMalloc(&d_stage_b, entries * 8u));
    HIP_OK(hipMalloc(&d_own_ref, entries * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_cnt_ref, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_own_pk, entries * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_cnt_pk, kMaxRows * sizeof(std::uint32_t)));

    // Exact FP16-representable scores + ties: packed (uint16+fp16) must be 100% IDENTICAL to unpacked (int32+fp32)!
    std::uint32_t rng = 0x77773333u;
    std::vector<float> h_r0_sc(entries), h_r1_sc(entries);
    std::vector<std::int32_t> h_r0_pos(entries), h_r1_pos(entries);
    std::vector<std::uint32_t> h_cnt(kMaxRows, kTopk);
    for (std::uint32_t r = 0u; r < kMaxRows; ++r) {
        for (std::uint32_t k = 0u; k < kTopk; ++k) {
            const std::size_t idx = static_cast<std::size_t>(r) * kTopk + k;
            // Distinct global positions across rank 0 (even pages) and rank 1 (odd pages), all < 65536
            const std::uint32_t page_base = (k / kPageSize) * 2u;
            const std::uint32_t off = k % kPageSize;
            h_r0_pos[idx] = static_cast<std::int32_t>(page_base * kPageSize + off);
            h_r1_pos[idx] = static_cast<std::int32_t>((page_base + 1u) * kPageSize + off);
            // Round to exact FP16 so tie-breaking & ordering are tested without rounding noise
            const __half h0 = __float2half(rand_f32(rng, -8.0f, 8.0f));
            const __half h1 = __float2half(rand_f32(rng, -8.0f, 8.0f));
            h_r0_sc[idx] = __half2float(h0);
            h_r1_sc[idx] = __half2float(h1);
        }
    }
    HIP_OK(hipMemcpyAsync(d_r0_sc, h_r0_sc.data(), entries * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_r0_pos, h_r0_pos.data(), entries * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));
    h_cnt[1] = 0u;
    h_cnt[2] = kTopk + 1u;
    h_cnt[3] = 0u;
    HIP_OK(hipMemcpyAsync(d_r0_cnt, h_cnt.data(), kMaxRows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipStreamSynchronize(stream));
    h_cnt[1] = kTopk;
    h_cnt[2] = 0u;
    HIP_OK(hipMemcpyAsync(d_r1_sc, h_r1_sc.data(), entries * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_r1_pos, h_r1_pos.data(), entries * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_r1_cnt, h_cnt.data(), kMaxRows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream));

    for (const std::uint32_t self_rank : {0u, 1u}) {
        const std::uint32_t test_rows = 32u;
        HIP_OK(launch_dcp_topk_merge_single_gpu_bench(
            d_r0_sc, d_r0_pos, d_r0_cnt, d_r1_sc, d_r1_pos, d_r1_cnt,
            d_stage_a, d_stage_b, d_own_ref, d_cnt_ref,
            self_rank, test_rows, kTopk, kPageSize, /*packed_u16f16=*/false, stream));
        HIP_OK(launch_dcp_topk_merge_single_gpu_bench(
            d_r0_sc, d_r0_pos, d_r0_cnt, d_r1_sc, d_r1_pos, d_r1_cnt,
            d_stage_a, d_stage_b, d_own_pk, d_cnt_pk,
            self_rank, test_rows, kTopk, kPageSize, /*packed_u16f16=*/true, stream));
        HIP_OK(hipStreamSynchronize(stream));

        std::vector<std::int32_t> orf(test_rows * kTopk), opk(test_rows * kTopk);
        std::vector<std::uint32_t> crf(test_rows), cpk(test_rows);
        HIP_OK(hipMemcpy(orf.data(), d_own_ref, orf.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(opk.data(), d_own_pk, opk.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(crf.data(), d_cnt_ref, crf.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(cpk.data(), d_cnt_pk, cpk.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));

        bool exact = true;
        for (std::uint32_t r = 0u; r < test_rows; ++r) {
            if (crf[r] != cpk[r] || crf[r] > kTopk ||
                (r == 1u && cpk[r] != (self_rank == 1u ? kTopk : 0u)) ||
                (r == 2u && cpk[r] != (self_rank == 0u ? kTopk : 0u)) ||
                (r == 3u && cpk[r] != 0u)) {
                exact = false;
                break;
            }
            const std::uint32_t c = crf[r];
            std::vector<std::int32_t> ar(orf.begin() + r * kTopk, orf.begin() + r * kTopk + c);
            std::vector<std::int32_t> ap(opk.begin() + r * kTopk, opk.begin() + r * kTopk + c);
            std::sort(ar.begin(), ar.end());
            std::sort(ap.begin(), ap.end());
            if (ar != ap) exact = false;
        }
        ctx.check(exact, "DCP Top-K packed (uint16+fp16) vs unpacked (int32+fp32) 100% exact parity rank=" +
                             std::to_string(self_rank));
    }

    std::fill(h_cnt.begin(), h_cnt.end(), kTopk);
    HIP_OK(hipMemcpyAsync(d_r0_cnt, h_cnt.data(), kMaxRows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_r1_cnt, h_cnt.data(), kMaxRows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream));
    if (run_bench) {
        std::printf("\n=== GPU[1] Microbench: dcp_topk_merge_p2p (topk=2048, TP=2) ===\n");
        std::printf("| rows | Unpacked Bytes | Packed Bytes | Unpacked (us) | Packed (us) | Speedup |\n");
        std::printf("|---:|---:|---:|---:|---:|---:|\n");
        for (const std::uint32_t rows : {1u, 4u, 64u, 512u}) {
            const std::size_t unpk_bytes = static_cast<std::size_t>(rows) * kTopk * 8u;
            const std::size_t pk_bytes = static_cast<std::size_t>(rows) * kTopk * 4u;
            const double t_unpk = measure_us(stream, 10, 50, [&]() {
                return launch_dcp_topk_merge_single_gpu_bench(
                    d_r0_sc, d_r0_pos, d_r0_cnt, d_r1_sc, d_r1_pos, d_r1_cnt,
                    d_stage_a, d_stage_b, d_own_ref, d_cnt_ref,
                    0u, rows, kTopk, kPageSize, false, stream);
            });
            const double t_pk = measure_us(stream, 10, 50, [&]() {
                return launch_dcp_topk_merge_single_gpu_bench(
                    d_r0_sc, d_r0_pos, d_r0_cnt, d_r1_sc, d_r1_pos, d_r1_cnt,
                    d_stage_a, d_stage_b, d_own_pk, d_cnt_pk,
                    0u, rows, kTopk, kPageSize, true, stream);
            });
            const double sp = (t_pk > 0.0) ? (t_unpk / t_pk) : 0.0;
            std::printf("| %u | %zu | %zu | %.2f | %.2f | %.2fx |\n",
                        rows, unpk_bytes, pk_bytes, t_unpk, t_pk, sp);
        }
    }

    // 両ランクの値が FP16 上限に飽和する。同点時は小さい位置を優先する。
    // 上位ページでは上位ビットを含む位置と、正負のゼロの同点も検査する。
    for (std::uint32_t k = 0u; k < kTopk; ++k) {
        h_r0_sc[k] = 66000.0f;
        h_r1_sc[k] = 99000.0f;
        h_r0_sc[kTopk + k] = -0.0f;
        h_r1_sc[kTopk + k] = 0.0f;
        h_r0_pos[kTopk + k] = h_r0_pos[k] + 61408;
        h_r1_pos[kTopk + k] = h_r1_pos[k] + 61408;
    }
    HIP_OK(hipMemcpyAsync(d_r0_sc, h_r0_sc.data(), 2u * kTopk * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_r1_sc, h_r1_sc.data(), 2u * kTopk * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_r0_pos, h_r0_pos.data(), 2u * kTopk * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_r1_pos, h_r1_pos.data(), 2u * kTopk * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));
    for (const std::uint32_t rank : {0u, 1u}) {
        HIP_OK(launch_dcp_topk_merge_single_gpu_bench(
            d_r0_sc, d_r0_pos, d_r0_cnt, d_r1_sc, d_r1_pos, d_r1_cnt,
            d_stage_a, d_stage_b, d_own_pk, d_cnt_pk, rank, 2u, kTopk, kPageSize, true, stream));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<std::int32_t> actual(2u * kTopk);
        std::uint32_t counts[2] = {};
        HIP_OK(hipMemcpy(actual.data(), d_own_pk, actual.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(counts, d_cnt_pk, sizeof(counts), hipMemcpyDeviceToHost));
        for (std::uint32_t r = 0u; r < 2u; ++r) {
            bool ok = counts[r] == kTopk / 2u;
            for (std::uint32_t i = 0u; i < kTopk / 2u; ++i) {
                ok = ok && actual[r * kTopk + i] == static_cast<std::int32_t>(i + r * 30704u);
            }
            ctx.check(ok, "パックした候補の飽和と同点順 rank=" + std::to_string(rank));
        }
    }

    (void)hipFree(d_r0_sc);
    (void)hipFree(d_r0_pos);
    (void)hipFree(d_r0_cnt);
    (void)hipFree(d_r1_sc);
    (void)hipFree(d_r1_pos);
    (void)hipFree(d_r1_cnt);
    (void)hipFree(d_stage_a);
    (void)hipFree(d_stage_b);
    (void)hipFree(d_own_ref);
    (void)hipFree(d_cnt_ref);
    (void)hipFree(d_own_pk);
    (void)hipFree(d_cnt_pk);
    return 0;
}

int test_gpu_gumbel_coupled_sampling(TestCtx& ctx, hipStream_t stream) {
    // Verify GPU-side 2-rank TP coupled Gumbel-Max sampler matches sample_gumbel_coupled_host
    // on full 262,144 Mistral 5 vocab across min_p, pure temperature, greedy, tied max, and NaN/+Inf.
    constexpr std::uint32_t kVocab = 262144u;
    constexpr std::uint32_t kLocalVocab = kVocab / 2u;
    constexpr std::uint32_t kRows = 6u;

    std::vector<float> h_logits(static_cast<std::size_t>(kRows) * kVocab, -14.0f);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        float* row = h_logits.data() + static_cast<std::size_t>(r) * kVocab;
        for (std::uint32_t v = 0u; v < kVocab; ++v) {
            if ((v & 4095u) == 11u) {
                row[v] = -std::numeric_limits<float>::infinity();
            } else {
                const std::uint32_t h = ((v + r * 997u) * 2654435761u) >> 16u;
                row[v] = -14.0f + static_cast<float>(h & 255u) * 0.035f;
            }
        }
        // Row 0: Mistral 5 default (temp=1.0, min_p=0.005), survivors across BOTH ranks
        // Row 1: Mistral 5 default, ALL survivors ONLY on rank 0 (rank 1 has 0 survivors -> id=-1!)
        // Row 2: pure temperature (min_p=0.0)
        // Row 3: greedy inside mixed batch
        // Row 4: min_p=1.0 with tied max across rank 0 and rank 1
        // Row 5: temp=0.7, min_p=0.01
        if (r == 1u) {
            row[100] = 15.0f;
            row[200] = 14.3f;
            row[300] = 13.7f;
        } else if (r == 4u) {
            row[500] = 16.0f;
            row[kLocalVocab + 500] = 16.0f;
        } else {
            row[1234 + r * 7] = 14.5f;
            row[kLocalVocab + 4321 + r * 11] = 14.2f;
            row[55555] = 12.8f;
            row[kLocalVocab + 77777] = 11.9f;
        }
    }

    auto make_sc = [](float temp, float min_p, std::uint64_t seed) {
        shelf::scheduling::SamplingConfig c{};
        c.temperature = temp;
        c.top_p = 1.0f;
        c.top_k = 0u;
        c.min_p = min_p;
        c.seed = seed;
        return c;
    };
    const std::array<shelf::scheduling::SamplingConfig, kRows> cfgs = {{
        make_sc(1.0f, 0.005f, 42u),
        make_sc(1.0f, 0.005f, 101u),
        make_sc(1.0f, 0.0f, 202u),
        make_sc(0.0f, 0.005f, 303u),
        make_sc(1.0f, 1.0f, 404u),
        make_sc(0.7f, 0.01f, 505u),
    }};
    const std::array<std::uint64_t, kRows> sidxs = {0u, 1u, 2u, 3u, 4u, 5u};

    // Pack rank 0 and rank 1 slices on device
    std::vector<float> h_r0(static_cast<std::size_t>(kRows) * kLocalVocab);
    std::vector<float> h_r1(static_cast<std::size_t>(kRows) * kLocalVocab);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        std::copy_n(h_logits.data() + static_cast<std::size_t>(r) * kVocab, kLocalVocab,
                    h_r0.data() + static_cast<std::size_t>(r) * kLocalVocab);
        std::copy_n(h_logits.data() + static_cast<std::size_t>(r) * kVocab + kLocalVocab, kLocalVocab,
                    h_r1.data() + static_cast<std::size_t>(r) * kLocalVocab);
    }

    float* d_r0 = nullptr;
    float* d_r1 = nullptr;
    float* d_v0 = nullptr;
    float* d_v1 = nullptr;
    std::int32_t* d_i0 = nullptr;
    std::int32_t* d_i1 = nullptr;
    HIP_OK(hipMalloc(&d_r0, h_r0.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_r1, h_r1.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_v0, kRows * sizeof(float)));
    HIP_OK(hipMalloc(&d_v1, kRows * sizeof(float)));
    HIP_OK(hipMalloc(&d_i0, kRows * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_i1, kRows * sizeof(std::int32_t)));
    HIP_OK(hipMemcpy(d_r0, h_r0.data(), h_r0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_r1, h_r1.data(), h_r1.size() * sizeof(float), hipMemcpyHostToDevice));

    HIP_OK(launch_row_max_validate_f32(d_r0, d_v0, d_i0, kRows, kLocalVocab, stream));
    HIP_OK(launch_row_max_validate_f32(d_r1, d_v1, d_i1, kRows, kLocalVocab, stream));
    HIP_OK(hipStreamSynchronize(stream));

    std::array<float, kRows> m0{}, m1{};
    std::array<std::int32_t, kRows> st0{}, st1{};
    HIP_OK(hipMemcpy(m0.data(), d_v0, sizeof(m0), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(m1.data(), d_v1, sizeof(m1), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(st0.data(), d_i0, sizeof(st0), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(st1.data(), d_i1, sizeof(st1), hipMemcpyDeviceToHost));

    GumbelCoupledBatchParams params{};
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        ctx.check(st0[r] == 1 && st1[r] == 1, "gpu_gumbel: row_max_validate reports finite status");
        params.lmax[r] = std::max(m0[r], m1[r]);
        params.temperature[r] = cfgs[r].temperature;
        params.min_delta[r] = cfgs[r].temperature > 0.0f
            ? shelf::runtime::min_p_logit_delta_floor(cfgs[r].temperature, cfgs[r].min_p) : 0.0f;
        params.seed[r] = cfgs[r].seed;
        params.sample_index[r] = sidxs[r];
    }

    HIP_OK(launch_gumbel_coupled_sample_f32(d_r0, d_v0, d_i0, kRows, kLocalVocab, 0u, params, stream));
    HIP_OK(launch_gumbel_coupled_sample_f32(d_r1, d_v1, d_i1, kRows, kLocalVocab, kLocalVocab, params, stream));
    HIP_OK(hipStreamSynchronize(stream));

    std::array<float, kRows> sc0{}, sc1{};
    std::array<std::int32_t, kRows> id0{}, id1{};
    HIP_OK(hipMemcpy(sc0.data(), d_v0, sizeof(sc0), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sc1.data(), d_v1, sizeof(sc1), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(id0.data(), d_i0, sizeof(id0), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(id1.data(), d_i1, sizeof(id1), hipMemcpyDeviceToHost));

    ctx.check(id1[1] == -1, "gpu_gumbel: rank with zero min_p survivors emits id=-1");
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        std::int32_t gpu_tok = id0[r];
        float gpu_sc = sc0[r];
        if (id1[r] >= 0 && (gpu_tok < 0 || sc1[r] > gpu_sc || (sc1[r] == gpu_sc && id1[r] < gpu_tok))) {
            gpu_tok = id1[r];
            gpu_sc = sc1[r];
        }
        std::int32_t host_tok = -1;
        auto hst = shelf::runtime::sample_gumbel_coupled_host(
            h_logits.data() + static_cast<std::size_t>(r) * kVocab, kVocab, cfgs[r], sidxs[r], host_tok);
        ctx.check(hst.ok(), "gpu_gumbel: host reference succeeds");
        ctx.check(gpu_tok == host_tok, "gpu_gumbel: 2-rank GPU coupled sample matches host exact token");
    }

    // Verify NaN and +Inf detection in launch_row_max_validate_f32
    h_r0[77] = std::numeric_limits<float>::quiet_NaN();
    h_r1[kLocalVocab + 88] = std::numeric_limits<float>::infinity();
    HIP_OK(hipMemcpy(d_r0, h_r0.data(), h_r0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_r1, h_r1.data(), h_r1.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(launch_row_max_validate_f32(d_r0, d_v0, d_i0, kRows, kLocalVocab, stream));
    HIP_OK(launch_row_max_validate_f32(d_r1, d_v1, d_i1, kRows, kLocalVocab, stream));
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(st0.data(), d_i0, sizeof(st0), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(st1.data(), d_i1, sizeof(st1), hipMemcpyDeviceToHost));
    ctx.check(st0[0] == -1 && st1[1] == -1 && st0[2] == 1,
              "gpu_gumbel: row_max_validate detects NaN and +Inf per row");

    constexpr std::uint32_t width = 259u;
    const float inf = std::numeric_limits<float>::infinity();
    std::fill_n(h_r0.begin(), width * kRows, -inf);
    h_r0[width - 1u] = 0.0f;
    h_r0[width] = -0.25f;
    h_r0[2u * width - 1u] = 0.0f;
    h_r0[3u * width] = 0.0f;
    h_r0[4u * width - 1u] = 0.0f;
    HIP_OK(hipMemcpy(d_r0, h_r0.data(), kRows * width * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(launch_row_max_validate_f32(d_r0, d_v0, d_i0, kRows, width, stream));
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(st0.data(), d_i0, sizeof(st0), hipMemcpyDeviceToHost));
    ctx.check(st0[0] == 1 && st0[2] == 0, "tail finite, fully masked rank empty");
    std::uint32_t first = 0u;
    for (std::uint64_t batch = 0; batch < 1024u; ++batch) {
        for (std::uint32_t r = 0; r < kRows; ++r) {
            params.lmax[r] = 0.0f;
            params.min_delta[r] = -inf;
            params.sample_index[r] = 0x100000000ull + batch;
        }
        HIP_OK(launch_gumbel_coupled_sample_f32(d_r0, d_v0, d_i0, kRows, width, 0u, params, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(id0.data(), d_i0, sizeof(id0), hipMemcpyDeviceToHost));
        ctx.check(id0[0] == 258 && id0[2] == -1 && id0[3] == 0, "tail, masked rank and greedy tie");
        std::int32_t ref = -1;
        auto cfg = cfgs[1];
        cfg.min_p = 0.0f;
        auto status = shelf::runtime::sample_gumbel_coupled_host(
            h_r0.data() + width, width, cfg, params.sample_index[1], ref);
        ctx.check(status.ok() && ref == id0[1], "GPU and host agree at high sample indices");
        first += id0[1] == 0;
    }
    ctx.check(std::abs(first / 1024.0 - 1.0 / (1.0 + std::exp(0.25))) < 0.075,
              "two-token Gumbel frequency matches softmax");
    ctx.check(launch_gumbel_coupled_sample_f32(d_r0, d_v0, d_i0, kMistral5GpuGumbelMaxRows + 1u,
              width, 0u, params, stream) == hipErrorInvalidValue, "reject oversized batch");
    HIP_OK(hipFree(d_r0));
    HIP_OK(hipFree(d_r1));
    HIP_OK(hipFree(d_v0));
    HIP_OK(hipFree(d_v1));
    HIP_OK(hipFree(d_i0));
    HIP_OK(hipFree(d_i1));
    return 0;
}

int test_wide_top_p(TestCtx& ctx, hipStream_t stream) {
    constexpr unsigned rows = 64, shard = 257, vocab = shard * 2;
    constexpr float guard = -12345.0f;
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> expected(rows * vocab + 2, guard);
    std::vector<float> source(2 * (rows + 1) * shard, guard);
    TopPSamplingBatchParams params{};
    for (unsigned r = 0; r < rows; ++r) {
        auto* row = expected.data() + 1 + r * vocab;
        for (unsigned v = 0; v < vocab; ++v) {
            row[v] = r % 4 == 0 ? 0.0f : -static_cast<float>((v * 23 + r) % 37) / 5.0f;
        }
        if (r % 4 == 1) std::fill_n(row, shard, -inf);
        row[shard] = 0;
        if (r % 4 == 2) row[shard - 1] = 0;
        if (r % 4 == 3) row[vocab - 1] = 1;
        for (unsigned rank = 0; rank < 2; ++rank) {
            std::copy_n(row + rank * shard, shard,
                        source.data() + (rank * (rows + 1) + r + 1) * shard);
        }
        const auto first = std::max_element(row, row + vocab);
        params.first_id[r] = first - row;
        params.lmax[r] = *first;
        params.temperature[r] = 1.0f;
        params.top_p[r] = r % 4 == 0 ? 0.5f : 0.95f;
        params.min_p[r] = r % 3 == 0 ? 1.0f : 0.0f;
        params.seed[r] = 31 + r;
        params.sample_index[r] = r;
    }
    float *src = nullptr, *dst = nullptr, *values = nullptr;
    std::int32_t* ids = nullptr;
    HIP_OK(hipMalloc(&src, source.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dst, expected.size() * sizeof(float)));
    HIP_OK(hipMalloc(&values, rows * sizeof(float)));
    HIP_OK(hipMalloc(&ids, rows * sizeof(std::int32_t)));
    HIP_OK(hipMemcpy(src, source.data(), source.size() * sizeof(float), hipMemcpyHostToDevice));
    std::vector<float> actual(expected.size(), guard);
    HIP_OK(hipMemcpy(dst, actual.data(), actual.size() * sizeof(float), hipMemcpyHostToDevice));
    for (unsigned rank = 0; rank < 2; ++rank) {
        HIP_OK(launch_gather_logits(dst + 1, src + rank * (rows + 1) * shard, rows, 1,
                                    rows + 1, rows, vocab, shard, rank * shard, stream));
    }
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(actual.data(), dst, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
    ctx.check(actual == expected, "64 行の語彙集約で各行と前後の番兵が一致する");
    std::array<std::int32_t, rows> result{};
    for (unsigned n : {1u, 17u, 31u, 32u, 63u, rows}) {
        HIP_OK(launch_top_p_sample_f32(dst + 1, values, ids, n, vocab, params, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(result.data(), ids, n * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        for (unsigned r = 0; r < n; ++r) {
            shelf::scheduling::SamplingConfig cfg{};
            cfg.temperature = params.temperature[r];
            cfg.top_p = params.top_p[r];
            cfg.min_p = params.min_p[r];
            cfg.seed = params.seed[r];
            cfg.top_k = 0;
            std::int32_t token = -1;
            const auto st = shelf::runtime::sample_gumbel_coupled_host(
                expected.data() + 1 + r * vocab, vocab, cfg, r, token);
            ctx.check(st.ok() && result[r] == token, "Top-P / Min-P の参照 ID と一致 " +
                      std::to_string(r) + "/" + std::to_string(n));
        }
    }
    std::fill_n(actual.data(), vocab * 3, -inf);
    actual[vocab] = std::numeric_limits<float>::quiet_NaN();
    actual[2 * vocab] = inf;
    HIP_OK(hipMemcpy(dst, actual.data(), vocab * 3 * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(launch_row_max_validate_f32(dst, values, ids, 3, vocab, stream));
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(result.data(), ids, 3 * sizeof(std::int32_t), hipMemcpyDeviceToHost));
    ctx.check(result[0] == 0 && result[1] == -1 && result[2] == -1, "有限値なし、NaN、正の無限大を検出する");
    HIP_OK(hipFree(ids));
    HIP_OK(hipFree(values));
    HIP_OK(hipFree(dst));
    HIP_OK(hipFree(src));
    return 0;
}

int test_gpu_top_p_sampling(TestCtx& ctx, hipStream_t stream) {
    constexpr std::uint32_t kRows = 10u;
    constexpr std::uint32_t kVocab = 262144u;
    std::vector<float> h_logits(static_cast<std::size_t>(kRows) * kVocab, -14.0f);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        float* row = h_logits.data() + static_cast<std::size_t>(r) * kVocab;
        for (std::uint32_t v = 0u; v < kVocab; ++v) {
            if ((v & 4095u) == 11u) {
                row[v] = -std::numeric_limits<float>::infinity();
            } else {
                const std::uint32_t h = ((v + r * 997u) * 2654435761u) >> 16u;
                row[v] = -14.0f + static_cast<float>(h & 255u) * 0.035f;
            }
        }
        if (r == 8u || r == 9u) {
            std::fill(row, row + kVocab, -std::numeric_limits<float>::infinity());
            if (r == 8u) {
                row[100] = 1.0f;
                row[101] = 0.0f;
                row[102] = -0.0f;
                row[103] = -0.0f;
                row[104] = -1.0f;
                row[105] = -2.0f;
                row[106] = -3.0f;
            } else {
                row[200] = -1.0f;
                row[201] = -2.0f;
                row[202] = -3.0f;
                row[203] = -4.0f;
                row[204] = -5.0f;
            }
            continue;
        }
        row[1000u + r * 13u] = 14.5f;
        row[5000u + r * 17u] = 14.0f;
        row[10000u + r * 19u] = 13.5f;
        row[20000u + r * 23u] = 13.0f;
        row[30000u + r * 29u] = 12.0f;
        if (r == 2u) {
            row[100] = 16.0f;
            row[200] = 16.0f;
            row[300] = 15.9f;
            row[400] = 15.8f;
        } else if (r == 4u) {
            row[500] = 16.0f;
            row[600] = 16.0f;
            row[700] = 15.5f;
        }
    }

    const std::array<float, kRows> temperatures{1.0f, 0.7f, 1.0f, 0.5f, 1.0f, 2.0f, 1.0f, 0.7f, 1.0f, 0.7f};
    const std::array<float, kRows> top_ps{0.95f, 0.01f, 0.8f, 0.5f, 0.99f, 0.2f, 0.95f, 0.01f, 0.65f, 0.99f};
    const std::array<float, kRows> min_ps{0.0f, 0.0f, 0.5f, 0.05f, 1.0f, 0.0f, 0.005f, 0.5f, 0.0f, 0.05f};
    std::array<shelf::scheduling::SamplingConfig, kRows> configs{};
    TopPSamplingBatchParams params{};
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        configs[r].temperature = temperatures[r];
        configs[r].top_p = top_ps[r];
        configs[r].min_p = min_ps[r];
        configs[r].top_k = 0u;
        configs[r].seed = 42u + r * 101u;
        const float* row = h_logits.data() + static_cast<std::size_t>(r) * kVocab;
        float lmax = -std::numeric_limits<float>::infinity();
        std::int32_t first = -1;
        for (std::uint32_t v = 0u; v < kVocab; ++v) {
            if (!std::isfinite(row[v])) continue;
            if (first < 0 || row[v] > lmax) {
                lmax = row[v];
                first = static_cast<std::int32_t>(v);
            }
        }
        params.lmax[r] = lmax;
        params.first_id[r] = first;
        params.temperature[r] = configs[r].temperature;
        params.top_p[r] = configs[r].top_p;
        params.min_p[r] = configs[r].min_p;
        params.seed[r] = configs[r].seed;
        params.sample_index[r] = r;
    }

    float* d_logits = nullptr;
    float* d_vals = nullptr;
    std::int32_t* d_ids = nullptr;
    HIP_OK(hipMalloc(&d_logits, h_logits.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_vals, kRows * sizeof(float)));
    HIP_OK(hipMalloc(&d_ids, kRows * sizeof(std::int32_t)));
    HIP_OK(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(launch_top_p_sample_f32(d_logits, d_vals, d_ids, kRows, kVocab, params, stream));
    HIP_OK(hipStreamSynchronize(stream));
    std::array<float, kRows> gpu_vals{};
    std::array<std::int32_t, kRows> gpu_ids{};
    HIP_OK(hipMemcpy(gpu_vals.data(), d_vals, sizeof(gpu_vals), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(gpu_ids.data(), d_ids, sizeof(gpu_ids), hipMemcpyDeviceToHost));
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        std::int32_t expected = -1;
        const auto status = shelf::runtime::sample_gumbel_coupled_host(
            h_logits.data() + static_cast<std::size_t>(r) * kVocab,
            kVocab, configs[r], r, expected);
        ctx.check(status.ok(), "Top-P CPU reference succeeds row=" + std::to_string(r));
        ctx.check(gpu_ids[r] == expected,
                  "Top-P GPU matches CPU row=" + std::to_string(r) +
                  " got=" + std::to_string(gpu_ids[r]) + " expected=" + std::to_string(expected));
        ctx.check(std::isfinite(gpu_vals[r]), "Top-P GPU score is finite row=" + std::to_string(r));
    }
    HIP_OK(launch_argmax_f32(d_logits, d_vals, d_ids, kRows, kVocab, 0u, stream));
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(gpu_ids.data(), d_ids, sizeof(gpu_ids), hipMemcpyDeviceToHost));
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float* row = h_logits.data() + static_cast<std::size_t>(r) * kVocab;
        std::int32_t expected = -1;
        float max = -std::numeric_limits<float>::infinity();
        for (std::uint32_t v = 0u; v < kVocab; ++v) {
            if (!std::isfinite(row[v])) continue;
            if (expected < 0 || row[v] > max) {
                max = row[v];
                expected = static_cast<std::int32_t>(v);
            }
        }
        ctx.check(gpu_ids[r] == expected,
                  "Top-P argmax ignores negative-infinity masks row=" + std::to_string(r));
    }
    for (std::uint64_t sample = 0u; sample < 16u; ++sample) {
        params.sample_index[8] = sample;
        params.sample_index[9] = sample + 1000u;
        HIP_OK(launch_top_p_sample_f32(d_logits, d_vals, d_ids, kRows, kVocab, params, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(gpu_ids.data(), d_ids, sizeof(gpu_ids), hipMemcpyDeviceToHost));
        for (std::uint32_t r = 8u; r < kRows; ++r) {
            std::int32_t expected = -1;
            const auto status = shelf::runtime::sample_gumbel_coupled_host(
                h_logits.data() + static_cast<std::size_t>(r) * kVocab,
                kVocab, configs[r], params.sample_index[r], expected);
            ctx.check(status.ok(), "Top-P edge CPU reference succeeds row=" + std::to_string(r));
            ctx.check(gpu_ids[r] == expected,
                      "Top-P signed-zero/negative parity row=" + std::to_string(r) +
                      " sample=" + std::to_string(sample) +
                      " got=" + std::to_string(gpu_ids[r]) + " expected=" + std::to_string(expected));
        }
    }
    ctx.check(launch_top_p_sample_f32(
                  d_logits, d_vals, d_ids, kMistral5GpuGumbelMaxRows + 1u,
                  kVocab, params, stream) == hipErrorInvalidValue,
              "Top-P rejects rows above the batch contract");
    HIP_OK(hipFree(d_logits));
    HIP_OK(hipFree(d_vals));
    HIP_OK(hipFree(d_ids));
    return 0;
}

int test_gpu_top_p_distributed(TestCtx& ctx, hipStream_t stream) {
    constexpr std::uint32_t kRows = 64u;
    constexpr std::uint32_t kVocab = 262144u;
    constexpr std::uint32_t kHalf = kVocab / 2u;
    const float inf = std::numeric_limits<float>::infinity();

    std::size_t free_before = 0u, total_mem = 0u;
    HIP_OK(hipMemGetInfo(&free_before, &total_mem));

    std::vector<float> h_logits(static_cast<std::size_t>(kRows) * kVocab, -15.0f);
    std::array<shelf::scheduling::SamplingConfig, kRows> cfgs{};
    std::array<std::uint64_t, kRows> sidxs{};
    std::array<std::int32_t, kRows> expected{};
    std::array<float, kRows> ref_lmax{};
    std::array<std::int32_t, kRows> ref_first{};

    for (std::uint32_t r = 0u; r < kRows; ++r) {
        float* row = h_logits.data() + static_cast<std::size_t>(r) * kVocab;
        auto& cfg = cfgs[r];
        cfg.temperature = (r % 3u == 0u) ? 1.0f : ((r % 3u == 1u) ? 0.7f : 1.3f);
        cfg.top_k = 0u;
        cfg.seed = 0x55aa0000ull + r * 37u;
        sidxs[r] = 100u + r;

        if (r < 12u) {
            for (std::uint32_t v = 0u; v < kVocab; ++v) {
                const std::uint32_t h = ((v * 2654435761u) ^ (r * 2246822519u)) >> 20u;
                row[v] = -14.0f + static_cast<float>(h & 255u) * 0.03f;
            }
            row[17u + r * 11u] = 15.0f;
            row[kHalf + 19u + r * 13u] = 14.6f;
            row[kHalf - 1u] = 14.1f;
            row[kHalf] = 13.7f;
            row[200000u + r] = 13.2f;
            cfg.top_p = (r % 2u == 0u) ? 0.95f : 0.85f;
            cfg.min_p = (r % 4u == 0u) ? 0.05f : ((r % 4u == 1u) ? 0.0f : 0.005f);
        } else if (r < 24u) {
            std::fill_n(row, kVocab, 0.0f);
            row[kHalf - 1u] = -0.0f;
            row[kHalf] = 0.0f;
            const std::array<float, 6> tps{0.01f, 0.3f, 0.5f, 0.7f, 0.95f, 0.99f};
            cfg.top_p = tps[(r - 12u) % tps.size()];
            cfg.min_p = ((r - 12u) >= 6u) ? 0.05f : 0.0f;
        } else if (r < 36u) {
            std::fill_n(row, kVocab, -inf);
            for (std::uint32_t j = 0u; j < 700u; ++j) {
                row[1000u + j * 13u] = 2.0f;
                row[kHalf + 500u + j * 17u] = 2.0f;
            }
            row[50u] = 2.2f;
            row[kHalf + 60u] = 2.1f;
            cfg.top_p = (r % 2u == 0u) ? 0.35f : 0.75f;
            cfg.min_p = (r % 3u == 0u) ? 0.0f : ((r % 3u == 1u) ? 0.05f : 1.0f);
        } else if (r < 48u) {
            for (std::uint32_t v = 0u; v < kVocab; ++v) {
                row[v] = -11.5f - static_cast<float>((v + r) & 15u) * 0.05f;
            }
            row[r * 7u] = 0.0f;
            cfg.top_p = (r % 2u == 0u) ? 0.999999f : 1e-6f;
            cfg.min_p = 0.0f;
        } else {
            for (std::uint32_t v = 0u; v < kVocab; ++v) {
                const std::uint32_t h = ((v * 1103515245u + r * 12345u) >> 16u) & 1023u;
                row[v] = -static_cast<float>(h) * 0.01f;
            }
            if (r % 2u == 0u) {
                std::fill_n(row, kHalf, -inf);
            } else {
                std::fill_n(row + kHalf, kHalf, -inf);
            }
            cfg.top_p = 0.95f;
            cfg.min_p = (r % 4u == 0u) ? 0.05f : 0.0f;
        }

        const auto st = shelf::runtime::sample_gumbel_coupled_host(
            row, kVocab, cfg, sidxs[r], expected[r]);
        ctx.check(st.ok(), "dist_top_p: host ref ok row=" + std::to_string(r));
        float lmax = -inf;
        std::int32_t first = -1;
        for (std::uint32_t v = 0u; v < kVocab; ++v) {
            if (!std::isfinite(row[v])) continue;
            if (first < 0 || row[v] > lmax) {
                lmax = row[v];
                first = static_cast<std::int32_t>(v);
            }
        }
        ref_lmax[r] = lmax;
        ref_first[r] = first;
    }

    std::vector<float> h_r0(static_cast<std::size_t>(kRows) * kHalf);
    std::vector<float> h_r1(static_cast<std::size_t>(kRows) * kHalf);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float* row = h_logits.data() + static_cast<std::size_t>(r) * kVocab;
        std::copy_n(row, kHalf, h_r0.data() + static_cast<std::size_t>(r) * kHalf);
        std::copy_n(row + kHalf, kHalf, h_r1.data() + static_cast<std::size_t>(r) * kHalf);
    }

    float* d_full = nullptr;
    float* d_r0 = nullptr;
    float* d_r1 = nullptr;
    void* d_sc0 = nullptr;
    void* d_sc1 = nullptr;
    void* h_st0 = nullptr;
    void* h_st1 = nullptr;
    float* d_am_v0 = nullptr;
    std::int32_t* d_am_i0 = nullptr;
    float* d_am_v1 = nullptr;
    std::int32_t* d_am_i1 = nullptr;

    HIP_OK(hipMalloc(&d_full, h_logits.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_r0, h_r0.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_r1, h_r1.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_sc0, kMistral5TopPScratchBytes));
    HIP_OK(hipMalloc(&d_sc1, kMistral5TopPScratchBytes));
    HIP_OK(hipHostMalloc(&h_st0, kMistral5TopPHostStagingBytes, hipHostMallocDefault));
    HIP_OK(hipHostMalloc(&h_st1, kMistral5TopPHostStagingBytes, hipHostMallocDefault));
    HIP_OK(hipMalloc(&d_am_v0, kRows * sizeof(float)));
    HIP_OK(hipMalloc(&d_am_i0, kRows * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_am_v1, kRows * sizeof(float)));
    HIP_OK(hipMalloc(&d_am_i1, kRows * sizeof(std::int32_t)));

    HIP_OK(hipMemcpy(d_full, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_r0, h_r0.data(), h_r0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_r1, h_r1.data(), h_r1.size() * sizeof(float), hipMemcpyHostToDevice));

    HIP_OK(launch_argmax_f32(d_full, d_am_v0, d_am_i0, kRows, kVocab, 0u, stream));
    HIP_OK(launch_argmax_f32(d_full, d_am_v1, d_am_i1, kRows, kVocab, 0u, stream,
                             d_sc0, kMistral5TopPScratchBytes));
    HIP_OK(hipStreamSynchronize(stream));
    std::array<float, kRows> am_v0{}, am_v1{};
    std::array<std::int32_t, kRows> am_i0{}, am_i1{};
    HIP_OK(hipMemcpy(am_v0.data(), d_am_v0, sizeof(am_v0), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(am_v1.data(), d_am_v1, sizeof(am_v1), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(am_i0.data(), d_am_i0, sizeof(am_i0), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(am_i1.data(), d_am_i1, sizeof(am_i1), hipMemcpyDeviceToHost));
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        ctx.check(am_v0[r] == am_v1[r] && am_i0[r] == am_i1[r] && am_i1[r] == ref_first[r],
                  "dist_top_p: multi-CTA argmax matches ref row=" + std::to_string(r));
    }

    const std::array<TopPDistributedRankView, 1u> tp1_views{{
        TopPDistributedRankView{0, stream, d_full, kVocab, 0u,
                                d_sc0, kMistral5TopPScratchBytes,
                                h_st0, kMistral5TopPHostStagingBytes}
    }};
    const std::array<TopPDistributedRankView, 2u> tp2_views{{
        TopPDistributedRankView{0, stream, d_r0, kHalf, 0u,
                                d_sc0, kMistral5TopPScratchBytes,
                                h_st0, kMistral5TopPHostStagingBytes},
        TopPDistributedRankView{0, stream, d_r1, kHalf, kHalf,
                                d_sc1, kMistral5TopPScratchBytes,
                                h_st1, kMistral5TopPHostStagingBytes}
    }};

    for (std::uint32_t n : {1u, 4u, 8u, 16u, 32u, 64u}) {
        std::vector<std::int32_t> got_tp1(n, -1);
        std::vector<std::int32_t> got_tp2(n, -1);
        std::vector<std::int32_t> got_pre(n, -1);
        const auto st1 = sample_rows_top_p_distributed(
            tp1_views, nullptr, n, kVocab,
            std::span(cfgs.data(), n), std::span(sidxs.data(), n), got_tp1);
        const auto st2 = sample_rows_top_p_distributed(
            tp2_views, nullptr, n, kVocab,
            std::span(cfgs.data(), n), std::span(sidxs.data(), n), got_tp2);
        const auto stp = sample_rows_top_p_distributed(
            tp2_views, nullptr, n, kVocab,
            std::span(cfgs.data(), n), std::span(sidxs.data(), n), got_pre,
            std::span(ref_lmax.data(), n), std::span(ref_first.data(), n));
        ctx.check(st1.ok() && st2.ok() && stp.ok(),
                  "dist_top_p: distributed calls succeed n=" + std::to_string(n));
        for (std::uint32_t r = 0u; r < n; ++r) {
            ctx.check(got_tp1[r] == expected[r] && got_tp2[r] == expected[r] && got_pre[r] == expected[r],
                      "dist_top_p: exact parity n=" + std::to_string(n) + " row=" + std::to_string(r) +
                      " tp1=" + std::to_string(got_tp1[r]) + " tp2=" + std::to_string(got_tp2[r]) +
                      " pre=" + std::to_string(got_pre[r]) + " exp=" + std::to_string(expected[r]));
        }
    }

    std::vector<float> bad_r0(kHalf, -inf);
    std::vector<float> bad_r1(kHalf, -inf);
    const std::array<shelf::scheduling::SamplingConfig, 1u> bad_cfg{cfgs[0]};
    const std::array<std::uint64_t, 1u> bad_sidx{0u};
    std::array<std::int32_t, 1u> bad_out{-1};
    HIP_OK(hipMemcpy(d_r0, bad_r0.data(), bad_r0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_r1, bad_r1.data(), bad_r1.size() * sizeof(float), hipMemcpyHostToDevice));
    ctx.check(!sample_rows_top_p_distributed(tp2_views, nullptr, 1u, kVocab, bad_cfg, bad_sidx, bad_out).ok(),
              "dist_top_p: rejects all -inf across TP=2");
    bad_r0[0] = 1.0f;
    bad_r1[123] = std::numeric_limits<float>::quiet_NaN();
    HIP_OK(hipMemcpy(d_r0, bad_r0.data(), bad_r0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_r1, bad_r1.data(), bad_r1.size() * sizeof(float), hipMemcpyHostToDevice));
    ctx.check(!sample_rows_top_p_distributed(tp2_views, nullptr, 1u, kVocab, bad_cfg, bad_sidx, bad_out).ok(),
              "dist_top_p: rejects NaN on peer rank");
    bad_r1[123] = inf;
    HIP_OK(hipMemcpy(d_r1, bad_r1.data(), bad_r1.size() * sizeof(float), hipMemcpyHostToDevice));
    ctx.check(!sample_rows_top_p_distributed(tp2_views, nullptr, 1u, kVocab, bad_cfg, bad_sidx, bad_out).ok(),
              "dist_top_p: rejects +Inf on peer rank");

    // Audit regression: shard partition validation (gap/overlap) and half-empty precomputed spans.
    {
        const std::array<TopPDistributedRankView, 2u> gap_views{{
            TopPDistributedRankView{0, stream, d_r0, kHalf - 1u, 0u,
                                    d_sc0, kMistral5TopPScratchBytes,
                                    h_st0, kMistral5TopPHostStagingBytes},
            TopPDistributedRankView{0, stream, d_r1, kHalf, kHalf,
                                    d_sc1, kMistral5TopPScratchBytes,
                                    h_st1, kMistral5TopPHostStagingBytes}
        }};
        const std::array<TopPDistributedRankView, 2u> overlap_views{{
            TopPDistributedRankView{0, stream, d_r0, kHalf, 0u,
                                    d_sc0, kMistral5TopPScratchBytes,
                                    h_st0, kMistral5TopPHostStagingBytes},
            TopPDistributedRankView{0, stream, d_r1, kHalf, kHalf - 1u,
                                    d_sc1, kMistral5TopPScratchBytes,
                                    h_st1, kMistral5TopPHostStagingBytes}
        }};
        ctx.check(!sample_rows_top_p_distributed(gap_views, nullptr, 1u, kVocab, bad_cfg, bad_sidx, bad_out).ok(),
                  "dist_top_p: rejects shard gap");
        ctx.check(!sample_rows_top_p_distributed(overlap_views, nullptr, 1u, kVocab, bad_cfg, bad_sidx, bad_out).ok(),
                  "dist_top_p: rejects shard overlap");
        const std::array<float, 1u> only_lmax{0.0f};
        ctx.check(!sample_rows_top_p_distributed(
                      tp2_views, nullptr, 1u, kVocab, bad_cfg, bad_sidx, bad_out, only_lmax, {}).ok(),
                  "dist_top_p: rejects precomputed_lmax without precomputed_first_id");
    }

    // Audit regression: extreme temperatures, -34/-56 tail boundary near top_p,
    // subnormals / -0.0f / +0.0f ordering, and >256 ties per rank with min_p > 0.
    {
        constexpr std::uint32_t kEdgeRows = 12u;
        std::vector<float> h_edge(static_cast<std::size_t>(kEdgeRows) * kVocab, -inf);
        std::array<shelf::scheduling::SamplingConfig, kEdgeRows> ecfg{};
        std::array<std::uint64_t, kEdgeRows> esidx{};
        std::array<std::int32_t, kEdgeRows> eexp{};
        std::array<std::int32_t, kEdgeRows> egot_tp1{};
        std::array<std::int32_t, kEdgeRows> egot_tp2{};
        const float min_sub = std::numeric_limits<float>::denorm_min();
        for (std::uint32_t r = 0u; r < kEdgeRows; ++r) {
            float* row = h_edge.data() + static_cast<std::size_t>(r) * kVocab;
            ecfg[r].top_k = 0u;
            ecfg[r].seed = 0xa8490000ull + r * 97u;
            esidx[r] = 700u + r;
            if (r == 0u || r == 1u) {
                // Wide -34.0001f tail (where expf(float(scaled)) has ~4e-6 rel err).
                // Use an exact top_p < 1.0f whose cumulative cutoff sits close to the tail sum.
                std::fill_n(row, kVocab, -34.0001f);
                row[11u] = 0.0f;
                row[kHalf + 7u] = -0.69314718f;
                const double w_tail = static_cast<double>(kVocab - 2u) * std::exp(-34.0001);
                const double w1 = std::exp(-0.69314718);
                const double exact_ratio = (1.0 + w1) / (1.0 + w1 + w_tail);
                ecfg[r].temperature = 1.0f;
                ecfg[r].top_p = (r == 0u)
                    ? std::nextafter(1.0f, 0.0f)
                    : std::min(std::nextafter(1.0f, 0.0f), static_cast<float>(exact_ratio));
                ecfg[r].min_p = (r == 0u) ? 0.05f : 0.0f;
            } else if (r == 2u || r == 3u) {
                // Wide -56.0f tail right at the cutoff edge.
                std::fill_n(row, kVocab, -56.0f);
                row[5u] = 0.0f;
                row[kHalf + 3u] = -0.1f;
                ecfg[r].temperature = 1.0f;
                ecfg[r].top_p = (r == 2u) ? 0.95f : 0.999999f;
                ecfg[r].min_p = (r == 2u) ? 0.05f : 0.0f;
            } else if (r == 4u || r == 5u) {
                // Very small temperatures.
                for (std::uint32_t v = 0u; v < kVocab; ++v) row[v] = -1.0f;
                row[3u] = 0.0f;
                row[kHalf + 9u] = -1e-4f;
                ecfg[r].temperature = (r == 4u) ? 1e-4f : 1e-30f;
                ecfg[r].top_p = 0.95f;
                ecfg[r].min_p = (r == 4u) ? 0.05f : 0.0f;
            } else if (r == 6u || r == 7u) {
                // Very large temperatures (forces fallback when delta_cap widens).
                for (std::uint32_t v = 0u; v < kVocab; ++v) {
                    row[v] = -static_cast<float>(v & 1023u) * 0.5f;
                }
                row[kHalf + 21u] = 10.0f;
                ecfg[r].temperature = (r == 6u) ? 1e4f : 1e30f;
                ecfg[r].top_p = 0.9f;
                ecfg[r].min_p = (r == 6u) ? 0.05f : 0.0f;
            } else if (r == 8u || r == 9u) {
                // -0.0f, +0.0f, negative subnormal, positive subnormal across TP boundary.
                std::fill_n(row, kVocab, -min_sub);
                row[100u] = -0.0f;
                row[200u] = 0.0f;
                row[kHalf - 1u] = min_sub;
                row[kHalf] = 0.0f;
                row[kHalf + 5u] = -0.0f;
                row[kHalf + 10u] = min_sub;
                ecfg[r].temperature = 1.0f;
                ecfg[r].top_p = (r == 8u) ? 0.5f : 0.999f;
                ecfg[r].min_p = (r == 8u) ? 0.0f : 0.05f;
            } else {
                // >256 ties per rank with min_p > 0 forcing Stage 3 fallback.
                for (std::uint32_t j = 0u; j < 400u; ++j) {
                    row[100u + j * 11u] = 3.0f;
                    row[kHalf + 100u + j * 13u] = 3.0f;
                }
                ecfg[r].temperature = 1.0f;
                ecfg[r].top_p = (r == 10u) ? 0.45f : 0.95f;
                ecfg[r].min_p = 0.05f;
            }
            const auto st = shelf::runtime::sample_gumbel_coupled_host(
                row, kVocab, ecfg[r], esidx[r], eexp[r]);
            ctx.check(st.ok(), "dist_top_p_edge: host ref ok row=" + std::to_string(r));
        }
        std::vector<float> h_er0(static_cast<std::size_t>(kEdgeRows) * kHalf);
        std::vector<float> h_er1(static_cast<std::size_t>(kEdgeRows) * kHalf);
        for (std::uint32_t r = 0u; r < kEdgeRows; ++r) {
            const float* row = h_edge.data() + static_cast<std::size_t>(r) * kVocab;
            std::copy_n(row, kHalf, h_er0.data() + static_cast<std::size_t>(r) * kHalf);
            std::copy_n(row + kHalf, kHalf, h_er1.data() + static_cast<std::size_t>(r) * kHalf);
        }
        HIP_OK(hipMemcpy(d_full, h_edge.data(), h_edge.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_r0, h_er0.data(), h_er0.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_r1, h_er1.data(), h_er1.size() * sizeof(float), hipMemcpyHostToDevice));
        const auto st1 = sample_rows_top_p_distributed(
            tp1_views, nullptr, kEdgeRows, kVocab, ecfg, esidx, egot_tp1);
        const auto st2 = sample_rows_top_p_distributed(
            tp2_views, nullptr, kEdgeRows, kVocab, ecfg, esidx, egot_tp2);
        ctx.check(st1.ok() && st2.ok(), "dist_top_p_edge: calls succeed");
        for (std::uint32_t r = 0u; r < kEdgeRows; ++r) {
            ctx.check(egot_tp1[r] == eexp[r] && egot_tp2[r] == eexp[r],
                      "dist_top_p_edge: exact parity row=" + std::to_string(r) +
                      " tp1=" + std::to_string(egot_tp1[r]) +
                      " tp2=" + std::to_string(egot_tp2[r]) +
                      " exp=" + std::to_string(eexp[r]));
        }
    }

    // Audit regression: odd / non-multiple-of-64 vocab sizes across TP=1 and asymmetric TP=2.
    for (std::uint32_t odd_v : {1u, 3u, 513u, 4095u, 4097u, 8193u}) {
        std::vector<float> h_ov(odd_v, -12.0f);
        for (std::uint32_t v = 0u; v < odd_v; ++v) {
            h_ov[v] = -3.0f + static_cast<float>((v * 37u) & 31u) * 0.15f;
        }
        shelf::scheduling::SamplingConfig ocfg{};
        ocfg.temperature = 0.85f;
        ocfg.top_k = 0u;
        ocfg.top_p = 0.9f;
        ocfg.min_p = 0.05f;
        ocfg.seed = 0x12345u + odd_v;
        std::int32_t oexp = -1;
        ctx.check(shelf::runtime::sample_gumbel_coupled_host(
                      h_ov.data(), odd_v, ocfg, odd_v, oexp).ok(),
                  "dist_top_p_odd: host ref ok v=" + std::to_string(odd_v));
        HIP_OK(hipMemcpy(d_full, h_ov.data(), odd_v * sizeof(float), hipMemcpyHostToDevice));
        const std::array<TopPDistributedRankView, 1u> ov1{{
            TopPDistributedRankView{0, stream, d_full, odd_v, 0u,
                                    d_sc0, kMistral5TopPScratchBytes,
                                    h_st0, kMistral5TopPHostStagingBytes}
        }};
        std::array<std::int32_t, 1u> og1{-1};
        const std::array<shelf::scheduling::SamplingConfig, 1u> ocfgs{ocfg};
        const std::array<std::uint64_t, 1u> osidxs{odd_v};
        ctx.check(sample_rows_top_p_distributed(ov1, nullptr, 1u, odd_v, ocfgs, osidxs, og1).ok() &&
                      og1[0] == oexp,
                  "dist_top_p_odd: TP=1 exact parity v=" + std::to_string(odd_v));
        if (odd_v >= 2u) {
            const std::uint32_t left = odd_v / 2u;
            const std::uint32_t right = odd_v - left;
            HIP_OK(hipMemcpy(d_r0, h_ov.data(), left * sizeof(float), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_r1, h_ov.data() + left, right * sizeof(float), hipMemcpyHostToDevice));
            const std::array<TopPDistributedRankView, 2u> ov2{{
                TopPDistributedRankView{0, stream, d_r0, left, 0u,
                                        d_sc0, kMistral5TopPScratchBytes,
                                        h_st0, kMistral5TopPHostStagingBytes},
                TopPDistributedRankView{0, stream, d_r1, right, left,
                                        d_sc1, kMistral5TopPScratchBytes,
                                        h_st1, kMistral5TopPHostStagingBytes}
            }};
            std::array<std::int32_t, 1u> og2{-1};
            ctx.check(sample_rows_top_p_distributed(ov2, nullptr, 1u, odd_v, ocfgs, osidxs, og2).ok() &&
                          og2[0] == oexp,
                      "dist_top_p_odd: asymmetric TP=2 exact parity v=" + std::to_string(odd_v));
        }
    }

    HIP_OK(hipFree(d_am_i1));
    HIP_OK(hipFree(d_am_v1));
    HIP_OK(hipFree(d_am_i0));
    HIP_OK(hipFree(d_am_v0));
    HIP_OK(hipHostFree(h_st1));
    HIP_OK(hipHostFree(h_st0));
    HIP_OK(hipFree(d_sc1));
    HIP_OK(hipFree(d_sc0));
    HIP_OK(hipFree(d_r1));
    HIP_OK(hipFree(d_r0));
    HIP_OK(hipFree(d_full));
    HIP_OK(hipStreamSynchronize(stream));

    std::size_t free_after = 0u;
    HIP_OK(hipMemGetInfo(&free_after, &total_mem));
    ctx.check(free_after >= free_before, "dist_top_p: zero VRAM leak");
    return 0;
}

int test_and_bench_rotg4_mqa(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    constexpr std::uint32_t kHeads = 16u;
    constexpr std::uint32_t kDim = 256u;
    constexpr std::uint32_t kSeq = 2067u;
    constexpr std::uint32_t kRows = 4u;
    constexpr std::uint32_t kPageSize = kDcpPageSize;
    constexpr std::uint32_t kSlots = 4u;
    constexpr std::uint32_t kPagesPerSlot = (kSeq + kPageSize - 1u) / kPageSize;
    constexpr std::uint32_t kTotalPages = kSlots * kPagesPerSlot;
    constexpr std::uint32_t kTotalTokens = kTotalPages * kPageSize;

    std::uint32_t rng = 0x51a7c319u;
    std::vector<bf16_t> h_k(static_cast<std::size_t>(kSeq) * kDim);
    std::vector<bf16_t> h_v(static_cast<std::size_t>(kSeq) * kDim);
    std::vector<bf16_t> h_q(static_cast<std::size_t>(kRows) * kHeads * kDim);
    for (auto& x : h_k) x = f32_to_bf16(rand_f32(rng, -1.5f, 1.5f));
    for (auto& x : h_v) x = f32_to_bf16(rand_f32(rng, -1.5f, 1.5f));
    for (auto& x : h_q) x = f32_to_bf16(rand_f32(rng, -1.5f, 1.5f));

    bf16_t* d_k_in = nullptr;
    bf16_t* d_v_in = nullptr;
    bf16_t* d_q = nullptr;
    bf16_t* d_q4 = nullptr;
    bf16_t* d_q8 = nullptr;
    bf16_t* d_k_bf16 = nullptr;
    bf16_t* d_v_bf16 = nullptr;
    bf16_t* d_out_ref = nullptr;
    bf16_t* d_out_rot = nullptr;
    bf16_t* d_out_sp = nullptr;
    bf16_t* d_out_hd = nullptr;
    bf16_t* d_out_rep = nullptr;
    float* d_part_o0 = nullptr;
    float* d_part_lse0 = nullptr;
    float* d_part_o1 = nullptr;
    float* d_part_lse1 = nullptr;
    float* d_split_o = nullptr;
    float* d_split_lse = nullptr;
    std::uint8_t* d_k_rot = nullptr;
    std::uint8_t* d_v_rot = nullptr;
    std::uint8_t* d_k_rot_dcp0 = nullptr;
    std::uint8_t* d_v_rot_dcp0 = nullptr;
    std::uint8_t* d_k_rot_dcp1 = nullptr;
    std::uint8_t* d_v_rot_dcp1 = nullptr;
    std::uint16_t* d_k_sink = nullptr;
    std::uint16_t* d_v_sink = nullptr;
    std::uint16_t* d_k_sink0 = nullptr;
    std::uint16_t* d_v_sink0 = nullptr;
    std::uint16_t* d_k_sink1 = nullptr;
    std::uint16_t* d_v_sink1 = nullptr;
    std::int32_t* d_page_table = nullptr;
    Mistral5StepDescriptor* d_step_desc = nullptr;

    HIP_OK(hipMalloc(&d_k_in, h_k.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_v_in, h_v.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_q, h_q.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_q4, static_cast<std::size_t>(kRows) * 4u * kDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_q8, static_cast<std::size_t>(kRows) * 8u * kDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_bf16, static_cast<std::size_t>(kTotalTokens) * kDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_v_bf16, static_cast<std::size_t>(kTotalTokens) * kDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_out_ref, h_q.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_out_rot, h_q.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_out_sp, h_q.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_out_hd, h_q.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_out_rep, static_cast<std::size_t>(kRows) * 8u * kDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_part_o0, static_cast<std::size_t>(kRows) * kHeads * kDim * 2u * sizeof(float)));
    HIP_OK(hipMalloc(&d_part_lse0, static_cast<std::size_t>(kRows) * kHeads * 2u * sizeof(float)));
    HIP_OK(hipMalloc(&d_part_o1, static_cast<std::size_t>(kRows) * kHeads * kDim * sizeof(float)));
    HIP_OK(hipMalloc(&d_part_lse1, static_cast<std::size_t>(kRows) * kHeads * sizeof(float)));
    HIP_OK(hipMalloc(&d_split_o, static_cast<std::size_t>(kMqaSplitKMaxSlots) * kHeads * kDim * sizeof(float)));
    HIP_OK(hipMalloc(&d_split_lse, static_cast<std::size_t>(kMqaSplitKMaxSlots) * kHeads * sizeof(float)));
    HIP_OK(hipMalloc(&d_k_rot, static_cast<std::size_t>(kTotalTokens) * 168u));
    HIP_OK(hipMalloc(&d_v_rot, static_cast<std::size_t>(kTotalTokens) * 136u));
    HIP_OK(hipMalloc(&d_k_rot_dcp0, static_cast<std::size_t>(kTotalTokens) * 168u));
    HIP_OK(hipMalloc(&d_v_rot_dcp0, static_cast<std::size_t>(kTotalTokens) * 136u));
    HIP_OK(hipMalloc(&d_k_rot_dcp1, static_cast<std::size_t>(kTotalTokens) * 168u));
    HIP_OK(hipMalloc(&d_v_rot_dcp1, static_cast<std::size_t>(kTotalTokens) * 136u));
    HIP_OK(hipMalloc(&d_k_sink, static_cast<std::size_t>(kSlots) * 16u * kDim * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&d_v_sink, static_cast<std::size_t>(kSlots) * 16u * kDim * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&d_k_sink0, static_cast<std::size_t>(kSlots) * 16u * kDim * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&d_v_sink0, static_cast<std::size_t>(kSlots) * 16u * kDim * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&d_k_sink1, static_cast<std::size_t>(kSlots) * 16u * kDim * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&d_v_sink1, static_cast<std::size_t>(kSlots) * 16u * kDim * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&d_page_table, static_cast<std::size_t>(kSlots) * kPagesPerSlot * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_step_desc, sizeof(Mistral5StepDescriptor)));

    HIP_OK(hipMemcpyAsync(d_k_in, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_v_in, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));
    std::vector<bf16_t> h_q4(static_cast<std::size_t>(kRows) * 4u * kDim);
    std::vector<bf16_t> h_q8(static_cast<std::size_t>(kRows) * 8u * kDim);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        std::memcpy(h_q4.data() + static_cast<std::size_t>(r) * 4u * kDim,
                    h_q.data() + static_cast<std::size_t>(r) * kHeads * kDim,
                    4u * kDim * sizeof(bf16_t));
        std::memcpy(h_q8.data() + static_cast<std::size_t>(r) * 8u * kDim,
                    h_q.data() + static_cast<std::size_t>(r) * kHeads * kDim,
                    8u * kDim * sizeof(bf16_t));
    }
    HIP_OK(hipMemcpyAsync(d_q4, h_q4.data(), h_q4.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_q8, h_q8.data(), h_q8.size() * sizeof(bf16_t), hipMemcpyHostToDevice, stream));

    std::vector<std::int32_t> h_pt(static_cast<std::size_t>(kSlots) * kPagesPerSlot, 0);
    for (std::uint32_t s = 0u; s < kSlots; ++s) {
        for (std::uint32_t p = 0u; p < kPagesPerSlot; ++p) {
            h_pt[static_cast<std::size_t>(s) * kPagesPerSlot + p] =
                static_cast<std::int32_t>((s * kPagesPerSlot + (kPagesPerSlot - 1u - p)) % kTotalPages);
        }
    }
    HIP_OK(hipMemcpyAsync(d_page_table, h_pt.data(), h_pt.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));

    const std::uint32_t test_slot = 2u;
    HIP_OK(launch_kv_write_bf16(
        d_k_in, d_v_in, d_k_bf16, d_v_bf16, 0u, kSeq, 1u, kDim, stream,
        0u, 1u, kPageSize, nullptr, nullptr, d_page_table, kPagesPerSlot, test_slot));
    HIP_OK(launch_sparse_mqa_attention(
        d_q, nullptr, d_k_bf16, d_v_bf16, false, nullptr, nullptr, false,
        d_out_ref, kSeq - kRows, kRows, kSeq, kHeads, 1u, kDim, stream,
        nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr,
        d_page_table, kPagesPerSlot, test_slot, nullptr, nullptr, 0u, 0));
    HIP_OK(hipStreamSynchronize(stream));

    std::vector<bf16_t> h_ref_b(h_q.size());
    HIP_OK(hipMemcpy(h_ref_b.data(), d_out_ref, h_ref_b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
    std::vector<float> h_ref(h_ref_b.size());
    for (std::size_t i = 0u; i < h_ref.size(); ++i) h_ref[i] = bf16_to_f32(h_ref_b[i]);

    const shelf::kernel::RotG4KVCacheFormat fmts[] = {
        {4u, 4u, 16u},
        {5u, 4u, 16u},
    };
    for (const auto& fmt : fmts) {
        const std::string tag = "k" + std::to_string(fmt.k_bits) + "v4:s" + std::to_string(fmt.sink_tokens);
        std::uint16_t* ks = d_k_sink;
        std::uint16_t* vs = d_v_sink;
        HIP_OK(launch_kv_write_rotg4(
            d_k_in, d_v_in, d_k_rot, d_v_rot, ks, vs, fmt, 0u, kSeq, 1u, stream,
            0u, 1u, kPageSize, nullptr, nullptr, d_page_table, kPagesPerSlot, test_slot));

        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q, d_k_rot, d_v_rot, ks, vs, fmt, nullptr, nullptr, false,
            d_out_rot, kSeq - kRows, kRows, kSeq, kHeads, 1u, kDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr,
            d_page_table, kPagesPerSlot, test_slot, d_split_o, d_split_lse, kMqaSplitKMaxSlots, 0));

        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q, d_k_rot, d_v_rot, ks, vs, fmt, nullptr, nullptr, false,
            d_out_sp, kSeq - kRows, kRows, kSeq, kHeads, 1u, kDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr,
            d_page_table, kPagesPerSlot, test_slot, d_split_o, d_split_lse, kMqaSplitKMaxSlots, 1));

        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q4, d_k_rot, d_v_rot, ks, vs, fmt, nullptr, nullptr, false,
            d_out_hd, kSeq - kRows, kRows, kSeq, 4u, 1u, kDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr,
            d_page_table, kPagesPerSlot, test_slot, nullptr, nullptr, 0u, 0));

        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q8, d_k_rot, d_v_rot, ks, vs, fmt, nullptr, nullptr, false,
            d_out_rep, kSeq - kRows, kRows, kSeq, 8u, 1u, kDim, stream,
            d_part_o0, d_part_lse0, 0u, 1u, kPageSize, nullptr, true, nullptr,
            d_page_table, kPagesPerSlot, test_slot, nullptr, nullptr, 0u, 0));

        HIP_OK(hipStreamSynchronize(stream));
        std::vector<bf16_t> h_rot_b(h_q.size()), h_sp_b(h_q.size()), h_hd_b(static_cast<std::size_t>(kRows) * 4u * kDim);
        std::vector<bf16_t> h_rep_b(static_cast<std::size_t>(kRows) * 8u * kDim);
        HIP_OK(hipMemcpy(h_rot_b.data(), d_out_rot, h_rot_b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_sp_b.data(), d_out_sp, h_sp_b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_hd_b.data(), d_out_hd, h_hd_b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_rep_b.data(), d_out_rep, h_rep_b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));

        std::vector<float> h_rot(h_rot_b.size()), h_sp(h_sp_b.size()), h_hd(h_hd_b.size()), h_rep(h_rep_b.size());
        for (std::size_t i = 0u; i < h_rot.size(); ++i) {
            h_rot[i] = bf16_to_f32(h_rot_b[i]);
            h_sp[i] = bf16_to_f32(h_sp_b[i]);
        }
        for (std::size_t i = 0u; i < h_hd.size(); ++i) h_hd[i] = bf16_to_f32(h_hd_b[i]);
        for (std::size_t i = 0u; i < h_rep.size(); ++i) h_rep[i] = bf16_to_f32(h_rep_b[i]);

        const ParityMetrics m_vs_bf16 = compare_vectors(h_ref, h_rot);
        const ParityMetrics m_sp = compare_vectors(h_rot, h_sp);
        ctx.check(m_vs_bf16.cos_sim > 0.990, "RotG4 " + tag + " 16Q WMMA vs BF16 cos>0.990 (got=" + std::to_string(m_vs_bf16.cos_sim) + ")");
        ctx.check(m_sp.cos_sim > 0.9999 && m_sp.max_abs < 2e-2,
                  "RotG4 " + tag + " Split-K vs single-CTA parity (cos=" + std::to_string(m_sp.cos_sim) +
                      ", max_abs=" + std::to_string(m_sp.max_abs) + ")");

        std::vector<float> h_hd_ref_slice(h_hd.size()), h_rep_ref_slice(h_rep.size());
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            for (std::uint32_t h = 0u; h < 4u; ++h) {
                for (std::uint32_t d = 0u; d < kDim; ++d) {
                    h_hd_ref_slice[(r * 4u + h) * kDim + d] = h_rot[(r * 16u + h) * kDim + d];
                }
            }
            for (std::uint32_t h = 0u; h < 8u; ++h) {
                for (std::uint32_t d = 0u; d < kDim; ++d) {
                    h_rep_ref_slice[(r * 8u + h) * kDim + d] = h_rot[(r * 16u + h) * kDim + d];
                }
            }
        }
        const ParityMetrics m_hd = compare_vectors(h_hd_ref_slice, h_hd);
        const ParityMetrics m_rep = compare_vectors(h_rep_ref_slice, h_rep);
        ctx.check(m_hd.cos_sim > 0.9995, "RotG4 " + tag + " hd256 fallback vs 16Q WMMA");
        ctx.check(m_rep.cos_sim > 0.9999 && m_rep.max_abs < 2e-2,
                  "RotG4 " + tag + " split_replicated TP=2 vs 16Q WMMA");

        std::uint16_t* ks0 = d_k_sink0;
        std::uint16_t* vs0 = d_v_sink0;
        std::uint16_t* ks1 = d_k_sink1;
        std::uint16_t* vs1 = d_v_sink1;
        HIP_OK(launch_kv_write_rotg4(
            d_k_in, d_v_in, d_k_rot_dcp0, d_v_rot_dcp0, ks0, vs0, fmt, 0u, kSeq, 1u, stream,
            0u, 2u, kPageSize, nullptr, nullptr, nullptr, 0u, 0u));
        HIP_OK(launch_kv_write_rotg4(
            d_k_in, d_v_in, d_k_rot_dcp1, d_v_rot_dcp1, ks1, vs1, fmt, 0u, kSeq, 1u, stream,
            1u, 2u, kPageSize, nullptr, nullptr, nullptr, 0u, 0u));
        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q, d_k_rot_dcp0, d_v_rot_dcp0, ks0, vs0, fmt, nullptr, nullptr, false,
            nullptr, kSeq - kRows, kRows, kSeq, kHeads, 1u, kDim, stream,
            d_part_o0, d_part_lse0, 0u, 2u, kPageSize, nullptr, false, nullptr,
            nullptr, 0u, 0u, d_split_o, d_split_lse, kMqaSplitKMaxSlots, 1));
        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q, d_k_rot_dcp1, d_v_rot_dcp1, ks1, vs1, fmt, nullptr, nullptr, false,
            nullptr, kSeq - kRows, kRows, kSeq, kHeads, 1u, kDim, stream,
            d_part_o1, d_part_lse1, 1u, 2u, kPageSize, nullptr, false, nullptr,
            nullptr, 0u, 0u, d_split_o, d_split_lse, kMqaSplitKMaxSlots, 1));
        HIP_OK(hipStreamSynchronize(stream));

        std::vector<float> po0(h_q.size()), po1(h_q.size()), lse0(kRows * kHeads), lse1(kRows * kHeads);
        HIP_OK(hipMemcpy(po0.data(), d_part_o0, po0.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(po1.data(), d_part_o1, po1.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(lse0.data(), d_part_lse0, lse0.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(lse1.data(), d_part_lse1, lse1.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> merged(h_q.size(), 0.0f);
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            for (std::uint32_t h = 0u; h < kHeads; ++h) {
                const float m0 = lse0[r * kHeads + h];
                const float m1 = lse1[r * kHeads + h];
                const float mg = std::max(m0, m1);
                const float w0 = std::exp(m0 - mg);
                const float w1 = std::exp(m1 - mg);
                const float inv = 1.0f / (w0 + w1);
                for (std::uint32_t d = 0u; d < kDim; ++d) {
                    const std::size_t idx = (static_cast<std::size_t>(r) * kHeads + h) * kDim + d;
                    merged[idx] = (w0 * po0[idx] + w1 * po1[idx]) * inv;
                }
            }
        }
        for (std::uint32_t rank = 0u; rank < 4u; ++rank) {
            HIP_OK(launch_kv_write_rotg4(
                d_k_in, d_v_in, d_k_rot_dcp0, d_v_rot_dcp0, ks0, vs0, fmt, 0u, kSeq, 1u, stream,
                rank, 4u, kPageSize));
            for (const auto len : {kRows, kSeq}) {
                for (int mode : {0, 1}) {
                    HIP_OK(launch_sparse_mqa_attention_rotg4(
                        d_q, d_k_rot_dcp0, d_v_rot_dcp0, ks0, vs0, fmt, nullptr, nullptr, false,
                        nullptr, len - kRows, kRows, kSeq, kHeads, 1u, kDim, stream,
                        mode ? d_part_o1 : d_part_o0, mode ? d_part_lse1 : d_part_lse0,
                        rank, 4u, kPageSize, nullptr, false, nullptr, nullptr, 0u, 0u,
                        d_split_o, d_split_lse, kMqaSplitKMaxSlots, mode));
                }
                HIP_OK(hipStreamSynchronize(stream));
                HIP_OK(hipMemcpy(po0.data(), d_part_o0, po0.size() * sizeof(float), hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(po1.data(), d_part_o1, po1.size() * sizeof(float), hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(lse0.data(), d_part_lse0, lse0.size() * sizeof(float), hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(lse1.data(), d_part_lse1, lse1.size() * sizeof(float), hipMemcpyDeviceToHost));
                const bool empty = len == kRows && rank != 0u;
                bool ok = true;
                for (std::size_t i = 0; i < po0.size(); ++i) {
                    ok &= empty ? (po0[i] == 0 && po1[i] == 0) : std::abs(po0[i] - po1[i]) < 0.02f;
                }
                for (std::size_t i = 0; i < lse0.size(); ++i) {
                    ok &= empty ? (lse0[i] == -INFINITY && lse1[i] == -INFINITY) : std::abs(lse0[i] - lse1[i]) < 0.001f;
                }
                ctx.check(ok, "RotG4 " + tag + " DCP=4 Split-K rank " + std::to_string(rank));
            }
        }
        const ParityMetrics m_dcp = compare_vectors(h_rot, merged);
        ctx.check(m_dcp.cos_sim > 0.9999 && m_dcp.max_abs < 2e-2,
                  "RotG4 " + tag + " DCP TP=2 partial LSE merge parity (cos=" + std::to_string(m_dcp.cos_sim) + ")");
    }

    {
        const shelf::kernel::RotG4KVCacheFormat s16{4u, 4u, 16u};
        HIP_OK(launch_kv_write_bf16(
            d_k_in, d_v_in, d_k_bf16, d_v_bf16, 0u, 16u, 1u, kDim, stream));
        HIP_OK(launch_kv_write_rotg4(
            d_k_in, d_v_in, d_k_rot, d_v_rot, d_k_sink, d_v_sink, s16, 0u, 16u, 1u, stream));
        HIP_OK(launch_sparse_mqa_attention(
            d_q, nullptr, d_k_bf16, d_v_bf16, false, nullptr, nullptr, false,
            d_out_ref, 12u, kRows, 16u, kHeads, 1u, kDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr,
            nullptr, 0u, 0u, nullptr, nullptr, 0u, 0));
        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q, d_k_rot, d_v_rot, d_k_sink, d_v_sink, s16, nullptr, nullptr, false,
            d_out_rot, 12u, kRows, 16u, kHeads, 1u, kDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, nullptr, false, nullptr,
            nullptr, 0u, 0u, nullptr, nullptr, 0u, 0));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<bf16_t> b_ref(h_q.size()), b_rot(h_q.size());
        HIP_OK(hipMemcpy(b_ref.data(), d_out_ref, b_ref.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(b_rot.data(), d_out_rot, b_rot.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        std::vector<float> f_ref(b_ref.size()), f_rot(b_rot.size());
        for (std::size_t i = 0u; i < f_ref.size(); ++i) {
            f_ref[i] = bf16_to_f32(b_ref[i]);
            f_rot[i] = bf16_to_f32(b_rot[i]);
        }
        const ParityMetrics m_sink = compare_vectors(f_ref, f_rot);
        ctx.check(m_sink.cos_sim > 0.9999 && m_sink.max_abs < 2e-2,
                  "RotG4 Sink-16 FP16 exact protection parity (cos=" + std::to_string(m_sink.cos_sim) +
                      ", max_abs=" + std::to_string(m_sink.max_abs) + ")");
    }

    {
        const shelf::kernel::RotG4KVCacheFormat fmt{4u, 4u, 16u};
        HIP_OK(launch_kv_write_rotg4(
            d_k_in, d_v_in, d_k_rot, d_v_rot, d_k_sink, d_v_sink, fmt, 0u, kSeq, 1u, stream));
        Mistral5StepDescriptor h_desc{};
        h_desc.base_pos = kSeq - 1u;
        h_desc.seq_len = kSeq;
        h_desc.active_batch = 1u;
        h_desc.dcp_owned_tokens = kSeq;
        HIP_OK(hipMemcpyAsync(d_step_desc, &h_desc, sizeof(h_desc), hipMemcpyHostToDevice, stream));
        HIP_OK(hipStreamSynchronize(stream));

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        HIP_OK(launch_kv_write_rotg4(
            d_k_in, d_v_in, d_k_rot, d_v_rot, d_k_sink, d_v_sink, fmt, 0u, 1u, 1u, stream,
            0u, 1u, kPageSize, d_step_desc, nullptr, nullptr, 0u, 0u));
        HIP_OK(launch_sparse_mqa_attention_rotg4(
            d_q, d_k_rot, d_v_rot, d_k_sink, d_v_sink, fmt, nullptr, nullptr, false,
            d_out_sp, 0u, 1u, kSeq, kHeads, 1u, kDim, stream,
            nullptr, nullptr, 0u, 1u, kPageSize, d_step_desc, false, nullptr,
            nullptr, 0u, 0u, d_split_o, d_split_lse, kMqaSplitKMaxSlots, 1));
        HIP_OK(hipStreamEndCapture(stream, &graph));
        HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (const auto len : {kSeq, 0u, 1u, 17u, 2049u}) {
            h_desc.seq_len = len;
            h_desc.base_pos = len ? len - 1u : 0u;
            h_desc.dcp_owned_tokens = len;
            HIP_OK(hipMemcpyAsync(d_step_desc, &h_desc, sizeof(h_desc), hipMemcpyHostToDevice, stream));
            HIP_OK(hipGraphLaunch(exec, stream));
            if (len) {
                HIP_OK(launch_sparse_mqa_attention_rotg4(
                    d_q, d_k_rot, d_v_rot, d_k_sink, d_v_sink, fmt, nullptr, nullptr, false,
                    d_out_rot, len - 1u, 1u, kSeq, kHeads, 1u, kDim, stream));
            }
            HIP_OK(hipStreamSynchronize(stream));
            std::vector<bf16_t> ref(kHeads * kDim), got(kHeads * kDim);
            if (len) HIP_OK(hipMemcpy(ref.data(), d_out_rot, ref.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(got.data(), d_out_sp, got.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            bool ok = true;
            for (std::size_t i = 0; i < got.size(); ++i) {
                ok &= std::abs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])) <= (len ? 0.02f : 0.0f);
            }
            ctx.check(ok, "RotG4 graph replay length " + std::to_string(len));
        }
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipGraphDestroy(graph));
    }

    if (run_bench) {
        std::printf("\n=== Microbench: sparse_mqa_rotg4 (K4V4 / K5V4, Q=16, KV=1, D=256) ===\n");
        std::printf("| fmt | rows | K | 1-CTA (us) | Split-K (us) | Speedup |\n");
        std::printf("|---|---:|---:|---:|---:|---:|\n");
        for (const auto& [name, fmt] : std::vector<std::pair<const char*, shelf::kernel::RotG4KVCacheFormat>>{
                 {"k4v4:s16", shelf::kernel::RotG4KVCacheFormat{4u, 4u, 16u}},
                 {"k5v4:s16", shelf::kernel::RotG4KVCacheFormat{5u, 4u, 16u}}}) {
            constexpr std::uint32_t kBenchSeq = 2048u;
            std::uint8_t* d_bk = nullptr;
            std::uint8_t* d_bv = nullptr;
            bf16_t* d_bq = nullptr;
            bf16_t* d_bo = nullptr;
            HIP_OK(hipMalloc(&d_bk, static_cast<std::size_t>(kBenchSeq) * (fmt.k_bits == 5u ? 168u : 136u)));
            HIP_OK(hipMalloc(&d_bv, static_cast<std::size_t>(kBenchSeq) * 136u));
            HIP_OK(hipMalloc(&d_bq, static_cast<std::size_t>(16u) * kHeads * kDim * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_bo, static_cast<std::size_t>(16u) * kHeads * kDim * sizeof(bf16_t)));
            HIP_OK(hipMemset(d_bk, 0x55, static_cast<std::size_t>(kBenchSeq) * (fmt.k_bits == 5u ? 168u : 136u)));
            HIP_OK(hipMemset(d_bv, 0x55, static_cast<std::size_t>(kBenchSeq) * 136u));
            HIP_OK(hipMemset(d_bq, 0x3c, static_cast<std::size_t>(16u) * kHeads * kDim * sizeof(bf16_t)));
            for (const std::uint32_t rows : {1u, 4u, 16u}) {
                for (const std::uint32_t K : {128u, 512u, 2048u}) {
                    const std::uint32_t bp = K - rows;
                    auto run_one = [&](int force_sk) -> double {
                        for (int w = 0; w < 5; ++w) {
                            (void)launch_sparse_mqa_attention_rotg4(
                                d_bq, d_bk, d_bv, d_k_sink, d_v_sink, fmt,
                                nullptr, nullptr, false, d_bo, bp, rows, K,
                                kHeads, 1u, kDim, stream, nullptr, nullptr,
                                0u, 1u, kPageSize, nullptr, false, nullptr,
                                nullptr, 0u, 0u, d_split_o, d_split_lse, kMqaSplitKMaxSlots, force_sk);
                        }
                        HIP_OK(hipStreamSynchronize(stream));
                        hipEvent_t e0, e1;
                        HIP_OK(hipEventCreate(&e0));
                        HIP_OK(hipEventCreate(&e1));
                        HIP_OK(hipEventRecord(e0, stream));
                        constexpr int kIters = 50;
                        for (int it = 0; it < kIters; ++it) {
                            (void)launch_sparse_mqa_attention_rotg4(
                                d_bq, d_bk, d_bv, d_k_sink, d_v_sink, fmt,
                                nullptr, nullptr, false, d_bo, bp, rows, K,
                                kHeads, 1u, kDim, stream, nullptr, nullptr,
                                0u, 1u, kPageSize, nullptr, false, nullptr,
                                nullptr, 0u, 0u, d_split_o, d_split_lse, kMqaSplitKMaxSlots, force_sk);
                        }
                        HIP_OK(hipEventRecord(e1, stream));
                        HIP_OK(hipEventSynchronize(e1));
                        float ms = 0.0f;
                        HIP_OK(hipEventElapsedTime(&ms, e0, e1));
                        HIP_OK(hipEventDestroy(e0));
                        HIP_OK(hipEventDestroy(e1));
                        return static_cast<double>(ms) * 1000.0 / static_cast<double>(kIters);
                    };
                    const double t1 = run_one(0);
                    const double tsk = run_one(1);
                    std::printf("| %s | %u | %u | %.2f | %.2f | %.2fx |\n",
                                name, rows, K, t1, tsk, t1 / std::max(tsk, 1e-6));
                }
            }
            (void)hipFree(d_bk);
            (void)hipFree(d_bv);
            (void)hipFree(d_bq);
            (void)hipFree(d_bo);
        }
    }
    (void)hipFree(d_k_in);
    (void)hipFree(d_v_in);
    (void)hipFree(d_q);
    (void)hipFree(d_q4);
    (void)hipFree(d_q8);
    (void)hipFree(d_k_bf16);
    (void)hipFree(d_v_bf16);
    (void)hipFree(d_out_ref);
    (void)hipFree(d_out_rot);
    (void)hipFree(d_out_sp);
    (void)hipFree(d_out_hd);
    (void)hipFree(d_out_rep);
    (void)hipFree(d_part_o0);
    (void)hipFree(d_part_lse0);
    (void)hipFree(d_part_o1);
    (void)hipFree(d_part_lse1);
    (void)hipFree(d_split_o);
    (void)hipFree(d_split_lse);
    (void)hipFree(d_k_rot);
    (void)hipFree(d_v_rot);
    (void)hipFree(d_k_rot_dcp0);
    (void)hipFree(d_v_rot_dcp0);
    (void)hipFree(d_k_rot_dcp1);
    (void)hipFree(d_v_rot_dcp1);
    (void)hipFree(d_k_sink);
    (void)hipFree(d_v_sink);
    (void)hipFree(d_k_sink0);
    (void)hipFree(d_v_sink0);
    (void)hipFree(d_k_sink1);
    (void)hipFree(d_v_sink1);
    (void)hipFree(d_page_table);
    (void)hipFree(d_step_desc);
    return 0;
}

int test_router_wave32_and_moe_exl3_paths(TestCtx& ctx, hipStream_t stream) {
    std::uint32_t rng = 0x6E371234u;
    constexpr std::uint32_t kNumExperts = 512u;
    constexpr std::uint32_t kTopk = 10u;
    constexpr std::uint32_t kRouterRows = 4u;
    const float routed_scale = 3.16f;

    std::vector<float> h_logits(kRouterRows * kNumExperts);
    std::vector<float> h_bias(kNumExperts);
    for (float& v : h_logits) v = rand_f32(rng, -4.0f, 4.0f);
    for (float& v : h_bias) v = rand_f32(rng, -0.25f, 0.25f);
    h_logits[17] = 5.0f;
    h_logits[200] = 5.0f;
    h_bias[17] = 0.0f;
    h_bias[200] = 0.0f;

    float* d_logits = nullptr;
    float* d_bias = nullptr;
    std::int32_t* d_ids = nullptr;
    float* d_weights = nullptr;
    HIP_OK(hipMalloc(&d_logits, h_logits.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_bias, h_bias.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_ids, kRouterRows * kTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_weights, kRouterRows * kTopk * sizeof(float)));
    HIP_OK(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), hipMemcpyHostToDevice));

    for (RouterBiasSpace space : {RouterBiasSpace::Score, RouterBiasSpace::Logit}) {
        HIP_OK(launch_router_sigmoid_topk(
            d_logits, d_bias, d_ids, d_weights,
            kRouterRows, kNumExperts, kTopk, routed_scale, space, stream));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<std::int32_t> got_ids(kRouterRows * kTopk);
        std::vector<float> got_w(kRouterRows * kTopk);
        HIP_OK(hipMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_w.data(), d_weights, got_w.size() * sizeof(float), hipMemcpyDeviceToHost));

        bool ids_ok = true;
        double max_w_diff = 0.0;
        for (std::uint32_t r = 0u; r < kRouterRows; ++r) {
            std::vector<std::pair<float, std::int32_t>> cand;
            cand.reserve(kNumExperts);
            for (std::uint32_t e = 0u; e < kNumExperts; ++e) {
                const float l = h_logits[r * kNumExperts + e];
                const float sig = 1.0f / (1.0f + std::exp(-l));
                const float key = (space == RouterBiasSpace::Logit) ? (l + h_bias[e]) : (sig + h_bias[e]);
                cand.emplace_back(key, static_cast<std::int32_t>(e));
            }
            std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            float wsum = 0.0f;
            std::vector<float> ref_w(kTopk);
            for (std::uint32_t k = 0u; k < kTopk; ++k) {
                const std::int32_t eid = cand[k].second;
                if (got_ids[r * kTopk + k] != eid) ids_ok = false;
                ref_w[k] = 1.0f / (1.0f + std::exp(-h_logits[r * kNumExperts + static_cast<std::uint32_t>(eid)]));
                wsum += ref_w[k];
            }
            const float sc = routed_scale / (wsum > 0.0f ? wsum : 1.0f);
            for (std::uint32_t k = 0u; k < kTopk; ++k) {
                max_w_diff = std::max(max_w_diff, static_cast<double>(std::fabs(got_w[r * kTopk + k] - ref_w[k] * sc)));
            }
        }
        ctx.check(ids_ok && max_w_diff < 1e-5,
                  "router wave32 topk parity space=" + std::to_string(static_cast<int>(space)) +
                  " max_w_diff=" + std::to_string(max_w_diff));
    }
    (void)hipFree(d_logits);
    (void)hipFree(d_bias);
    (void)hipFree(d_ids);
    (void)hipFree(d_weights);

    constexpr std::uint32_t kE = 16u;
    constexpr std::uint32_t kK = 4u;
    constexpr std::uint32_t kLD = 256u;
    constexpr std::uint32_t kFE = 256u;
    constexpr std::uint32_t kMaxRows = 1024u;
    const float clamp_scale = 16.0f;

    const std::uint32_t w1_kt = kLD / 16u;
    const std::uint32_t w1_nt = kFE / 16u;
    const std::uint32_t w2_kt = kFE / 16u;
    const std::uint32_t w2_nt = kLD / 16u;
    const std::size_t w1_expert_u16 = static_cast<std::size_t>(w1_kt) * w1_nt * (8u * 6u);
    const std::size_t w2_expert_u16 = static_cast<std::size_t>(w2_kt) * w2_nt * (8u * 7u);

    std::vector<std::uint16_t> h_w1_trellis(kE * w1_expert_u16);
    std::vector<std::uint16_t> h_w2_trellis(kE * w2_expert_u16);
    for (std::uint16_t& v : h_w1_trellis) v = static_cast<std::uint16_t>(xorshift32(rng));
    for (std::uint16_t& v : h_w2_trellis) v = static_cast<std::uint16_t>(xorshift32(rng));

    auto make_fp16_scales = [&](std::size_t n, float lo, float hi) {
        std::vector<std::uint16_t> out(n);
        for (std::size_t i = 0u; i < n; ++i) {
            const __half h = __float2half(rand_f32(rng, lo, hi));
            std::uint16_t bits = 0u;
            std::memcpy(&bits, &h, sizeof(bits));
            out[i] = bits;
        }
        return out;
    };
    auto h_w1_suh = make_fp16_scales(kE * kLD, 0.5f, 1.5f);
    auto h_w1_svh = make_fp16_scales(kE * kFE, 0.02f, 0.08f);
    auto h_w2_suh = make_fp16_scales(kE * kFE, 0.5f, 1.5f);
    auto h_w2_svh = make_fp16_scales(kE * kLD, 0.02f, 0.08f);

    std::vector<bf16_t> h_in(kMaxRows * kLD);
    for (bf16_t& v : h_in) v = f32_to_bf16(rand_f32(rng, -1.5f, 1.5f));

    std::vector<std::int32_t> h_topk_ids(kMaxRows * kK);
    std::vector<float> h_topk_w(kMaxRows * kK);
    for (std::uint32_t r = 0u; r < kMaxRows; ++r) {
        h_topk_ids[r * kK + 0u] = (r < 36u) ? 0 : static_cast<std::int32_t>(3u + (r % 13u));
        h_topk_ids[r * kK + 1u] = (r < 24u) ? 1 : static_cast<std::int32_t>(4u + (r % 12u));
        h_topk_ids[r * kK + 2u] = (r < 16u) ? 2 : static_cast<std::int32_t>(5u + (r % 11u));
        std::int32_t e3 = static_cast<std::int32_t>(6u + (r % 10u));
        while (e3 == h_topk_ids[r * kK + 0u] || e3 == h_topk_ids[r * kK + 1u] || e3 == h_topk_ids[r * kK + 2u]) {
            e3 = (e3 + 1) % static_cast<std::int32_t>(kE);
        }
        h_topk_ids[r * kK + 3u] = e3;
        float s = 0.0f;
        for (std::uint32_t k = 0u; k < kK; ++k) {
            h_topk_w[r * kK + k] = rand_f32(rng, 0.1f, 1.0f);
            s += h_topk_w[r * kK + k];
        }
        for (std::uint32_t k = 0u; k < kK; ++k) h_topk_w[r * kK + k] *= routed_scale / s;
    }

    Exl3DeviceExpertPlane w1{};
    w1.num_experts = kE;
    w1.out_features = kFE;
    w1.in_features = kLD;
    w1.padded_out = kFE;
    w1.padded_in = kLD;
    w1.ka = 3u;
    w1.half = false;
    w1.trellis_batch_stride_bytes = w1_expert_u16 * sizeof(std::uint16_t);
    w1.suh_batch_stride_bytes = kLD * sizeof(std::uint16_t);
    w1.svh_batch_stride_bytes = kFE * sizeof(std::uint16_t);

    Exl3DeviceExpertPlane w2{};
    w2.num_experts = kE;
    w2.out_features = kLD;
    w2.in_features = kFE;
    w2.padded_out = kLD;
    w2.padded_in = kFE;
    w2.ka = 3u;
    w2.half = true;
    w2.trellis_batch_stride_bytes = w2_expert_u16 * sizeof(std::uint16_t);
    w2.suh_batch_stride_bytes = kFE * sizeof(std::uint16_t);
    w2.svh_batch_stride_bytes = kLD * sizeof(std::uint16_t);

    HIP_OK(hipMalloc(&w1.trellis, h_w1_trellis.size() * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&w1.suh, h_w1_suh.size() * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&w1.svh, h_w1_svh.size() * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&w2.trellis, h_w2_trellis.size() * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&w2.suh, h_w2_suh.size() * sizeof(std::uint16_t)));
    HIP_OK(hipMalloc(&w2.svh, h_w2_svh.size() * sizeof(std::uint16_t)));
    HIP_OK(hipMemcpy(w1.trellis, h_w1_trellis.data(), h_w1_trellis.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(w1.suh, h_w1_suh.data(), h_w1_suh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(w1.svh, h_w1_svh.data(), h_w1_svh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(w2.trellis, h_w2_trellis.data(), h_w2_trellis.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(w2.suh, h_w2_suh.data(), h_w2_suh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(w2.svh, h_w2_svh.data(), h_w2_svh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));

    RankWorkspace ws{};
    ws.max_batch_rows = kMaxRows;
    ws.moe_group_capacity = std::max(moe_max_group_capacity(kMaxRows, kK, kE), 64u);
    const std::size_t grp_rows = static_cast<std::size_t>(ws.moe_group_capacity) * 16u;
    ws.exl3_moe_max_k = std::max(kLD, kFE);
    HIP_OK(hipMalloc(&ws.moe_group_expert, ws.moe_group_capacity * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&ws.moe_group_rows, ws.moe_group_capacity * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&ws.moe_group_count, sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&ws.moe_expert_group_begin, kE * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&ws.moe_w1_row_index, grp_rows * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&ws.moe_token_slot_row, kMaxRows * kK * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&ws.exl3_moe_act_codes, grp_rows * ws.exl3_moe_max_k));
    HIP_OK(hipMalloc(&ws.exl3_moe_act_scales, grp_rows * (ws.exl3_moe_max_k / 128u) * sizeof(float)));
    HIP_OK(hipMalloc(&ws.moe_w1_out, grp_rows * kFE * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&ws.moe_w2_out, grp_rows * kLD * sizeof(bf16_t)));

    bf16_t* d_in = nullptr;
    std::int32_t* d_tids = nullptr;
    float* d_tw = nullptr;
    bf16_t* d_out = nullptr;
    HIP_OK(hipMalloc(&d_in, h_in.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_tids, h_topk_ids.size() * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_tw, h_topk_w.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_out, kMaxRows * kLD * sizeof(bf16_t)));
    HIP_OK(hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_tids, h_topk_ids.data(), h_topk_ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_tw, h_topk_w.data(), h_topk_w.size() * sizeof(float), hipMemcpyHostToDevice));

    std::vector<bf16_t> ref_row1_bf16(kMaxRows * kLD);
    for (std::uint32_t r = 0u; r < kMaxRows; ++r) {
        HIP_OK(launch_moe_routed_exl3_mk_forward(
            w1, w2, d_in + r * kLD, d_tids + r * kK, d_tw + r * kK, d_out + r * kLD,
            ws, 1u, kK, kLD, kFE, clamp_scale, false, stream));
    }
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(ref_row1_bf16.data(), d_out, ref_row1_bf16.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));

    for (std::uint32_t nrows : {2u, 3u, 4u, 5u, 8u, 12u, 15u, 16u}) {
        HIP_OK(hipMemsetAsync(d_out, 0, nrows * kLD * sizeof(bf16_t), stream));
        HIP_OK(launch_moe_routed_exl3_mk_forward(
            w1, w2, d_in, d_tids, d_tw, d_out,
            ws, nrows, kK, kLD, kFE, clamp_scale, false, stream));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<bf16_t> got_bf16(nrows * kLD);
        HIP_OK(hipMemcpy(got_bf16.data(), d_out, got_bf16.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        std::size_t exact_diffs = 0u;
        double max_abs = 0.0;
        for (std::size_t i = 0u; i < got_bf16.size(); ++i) {
            if (got_bf16[i].data != ref_row1_bf16[i].data) ++exact_diffs;
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(bf16_to_f32(got_bf16[i]) - bf16_to_f32(ref_row1_bf16[i]))));
        }
        ctx.check(exact_diffs == 0u,
                  "moe exl3 grouped decode bit-exact parity rows=" + std::to_string(nrows) +
                  " diffs=" + std::to_string(exact_diffs) + " max_abs=" + std::to_string(max_abs));
    }

    for (std::uint32_t nrows : {17u, 31u, 32u, 33u, 40u, 511u, 512u, 1024u}) {
        HIP_OK(hipMemsetAsync(d_out, 0, nrows * kLD * sizeof(bf16_t), stream));
        HIP_OK(launch_moe_routed_exl3_forward(
            w1, w2, d_in, d_tids, d_tw, d_out,
            ws, nrows, kK, kLD, kFE, clamp_scale, stream));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<bf16_t> got_bf16(nrows * kLD);
        HIP_OK(hipMemcpy(got_bf16.data(), d_out, got_bf16.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        std::vector<float> ref_f(nrows * kLD), got_f(nrows * kLD);
        for (std::size_t i = 0u; i < got_bf16.size(); ++i) {
            ref_f[i] = bf16_to_f32(ref_row1_bf16[i]);
            got_f[i] = bf16_to_f32(got_bf16[i]);
        }
        const ParityMetrics pm = compare_vectors(ref_f, got_f);
        double max_ref = 1.0;
        for (float v : ref_f) max_ref = std::max(max_ref, static_cast<double>(std::fabs(v)));
        const double rel_max = pm.max_abs / max_ref;
        ctx.check(pm.cos_sim > 0.99999 && rel_max < 0.01,
                  "moe exl3 dense prefill parity rows=" + std::to_string(nrows) +
                  " cos=" + std::to_string(pm.cos_sim) + " max_abs=" + std::to_string(pm.max_abs) +
                  " rel_max=" + std::to_string(rel_max));
    }

    auto other_rate = w1;
    other_rate.ka = 2u;
    ctx.check(launch_moe_routed_exl3_mk_forward(
                  other_rate, w2, d_in, d_tids, d_tw, d_out,
                  ws, 2u, kK, kLD, kFE, clamp_scale, false, stream) == hipErrorNotSupported,
              "fixed EXL3 rate without a specialization uses the generic path");
    std::vector<bf16_t> extreme(17u * kLD);
    for (std::uint32_t r = 0; r < 17u; ++r) {
        constexpr std::uint16_t bits[] = {0x0001u, 0x7f80u, 0x7fc0u, 0x0000u};
        extreme[r * kLD].data = bits[r % 4u];
    }
    HIP_OK(hipMemcpy(d_in, extreme.data(), extreme.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(launch_moe_routed_exl3_forward(
        w1, w2, d_in, d_tids, d_tw, d_out, ws, 17u, kK, kLD, kFE, clamp_scale, stream));
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<float> scales(17u * kK * (kLD / 128u));
    HIP_OK(hipMemcpy(scales.data(), ws.exl3_moe_act_scales, scales.size() * sizeof(float), hipMemcpyDeviceToHost));
    ctx.check(std::all_of(scales.begin(), scales.end(), [](float v) { return v == 0.0f; }),
              "EXL3 prefill clears underflow and non-finite activation scales");

    (void)hipFree(w1.trellis); (void)hipFree(w1.suh); (void)hipFree(w1.svh);
    (void)hipFree(w2.trellis); (void)hipFree(w2.suh); (void)hipFree(w2.svh);
    (void)hipFree(ws.moe_group_expert); (void)hipFree(ws.moe_group_rows);
    (void)hipFree(ws.moe_group_count); (void)hipFree(ws.moe_expert_group_begin);
    (void)hipFree(ws.moe_w1_row_index); (void)hipFree(ws.moe_token_slot_row);
    (void)hipFree(ws.exl3_moe_act_codes); (void)hipFree(ws.exl3_moe_act_scales);
    (void)hipFree(ws.moe_w1_out); (void)hipFree(ws.moe_w2_out);
    (void)hipFree(d_in); (void)hipFree(d_tids); (void)hipFree(d_tw); (void)hipFree(d_out);

    {
        constexpr std::uint32_t kSkE = 8u;
        constexpr std::uint32_t kSkK = 4u;
        constexpr std::uint32_t kSkLD = 256u;
        constexpr std::uint32_t kSkFE = 1024u;
        const std::size_t sk_w1_u16 = static_cast<std::size_t>(kSkLD / 16u) * (kSkFE / 16u) * (8u * 6u);
        const std::size_t sk_w2_u16 = static_cast<std::size_t>(kSkFE / 16u) * (kSkLD / 16u) * (8u * 7u);
        std::vector<std::uint16_t> sk_w1_t(kSkE * sk_w1_u16), sk_w2_t(kSkE * sk_w2_u16);
        for (std::uint16_t& v : sk_w1_t) v = static_cast<std::uint16_t>(xorshift32(rng));
        for (std::uint16_t& v : sk_w2_t) v = static_cast<std::uint16_t>(xorshift32(rng));
        auto sk_w1_suh = make_fp16_scales(kSkE * kSkLD, 0.5f, 1.5f);
        auto sk_w1_svh = make_fp16_scales(kSkE * kSkFE, 0.02f, 0.08f);
        auto sk_w2_suh = make_fp16_scales(kSkE * kSkFE, 0.5f, 1.5f);
        auto sk_w2_svh = make_fp16_scales(kSkE * kSkLD, 0.02f, 0.08f);
        std::vector<bf16_t> sk_in(kSkLD);
        for (bf16_t& v : sk_in) v = f32_to_bf16(rand_f32(rng, -1.5f, 1.5f));
        std::vector<std::int32_t> sk_ids = {0, 3, 5, 7};
        std::vector<float> sk_w = {0.9f, 0.7f, 0.6f, 0.96f};

        Exl3DeviceExpertPlane sw1{}, sw2{};
        sw1.num_experts = kSkE; sw1.out_features = kSkFE; sw1.in_features = kSkLD;
        sw1.padded_out = kSkFE; sw1.padded_in = kSkLD; sw1.ka = 3u; sw1.half = false;
        sw1.trellis_batch_stride_bytes = sk_w1_u16 * sizeof(std::uint16_t);
        sw1.suh_batch_stride_bytes = kSkLD * sizeof(std::uint16_t);
        sw1.svh_batch_stride_bytes = kSkFE * sizeof(std::uint16_t);
        sw2.num_experts = kSkE; sw2.out_features = kSkLD; sw2.in_features = kSkFE;
        sw2.padded_out = kSkLD; sw2.padded_in = kSkFE; sw2.ka = 3u; sw2.half = true;
        sw2.trellis_batch_stride_bytes = sk_w2_u16 * sizeof(std::uint16_t);
        sw2.suh_batch_stride_bytes = kSkFE * sizeof(std::uint16_t);
        sw2.svh_batch_stride_bytes = kSkLD * sizeof(std::uint16_t);

        HIP_OK(hipMalloc(&sw1.trellis, sk_w1_t.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&sw1.suh, sk_w1_suh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&sw1.svh, sk_w1_svh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&sw2.trellis, sk_w2_t.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&sw2.suh, sk_w2_suh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&sw2.svh, sk_w2_svh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMemcpy(sw1.trellis, sk_w1_t.data(), sk_w1_t.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sw1.suh, sk_w1_suh.data(), sk_w1_suh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sw1.svh, sk_w1_svh.data(), sk_w1_svh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sw2.trellis, sk_w2_t.data(), sk_w2_t.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sw2.suh, sk_w2_suh.data(), sk_w2_suh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sw2.svh, sk_w2_svh.data(), sk_w2_svh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));

        RankWorkspace sk_ws{};
        sk_ws.max_batch_rows = 4u;
        sk_ws.moe_group_capacity = 16u;
        HIP_OK(hipMalloc(&sk_ws.moe_w1_out, 16u * 16u * kSkFE * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&sk_ws.moe_w2_out, 16u * 16u * kSkLD * sizeof(bf16_t)));
        bf16_t* sk_d_in = nullptr;
        bf16_t* sk_d_out = nullptr;
        std::int32_t* sk_d_ids = nullptr;
        float* sk_d_w = nullptr;
        HIP_OK(hipMalloc(&sk_d_in, kSkLD * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&sk_d_out, kSkLD * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&sk_d_ids, kSkK * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&sk_d_w, kSkK * sizeof(float)));
        HIP_OK(hipMemcpy(sk_d_in, sk_in.data(), kSkLD * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sk_d_ids, sk_ids.data(), kSkK * sizeof(std::int32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sk_d_w, sk_w.data(), kSkK * sizeof(float), hipMemcpyHostToDevice));

        HIP_OK(launch_moe_routed_exl3_mk_forward(
            sw1, sw2, sk_d_in, sk_d_ids, sk_d_w, sk_d_out,
            sk_ws, 1u, kSkK, kSkLD, kSkFE, clamp_scale, false, stream));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<bf16_t> sk_ref(kSkLD);
        HIP_OK(hipMemcpy(sk_ref.data(), sk_d_out, kSkLD * sizeof(bf16_t), hipMemcpyDeviceToHost));

        sk_ws.exl3_yprime_floats = 128u * 1024u;
        sk_ws.exl3_decode_ctl_words = 128u;
        HIP_OK(hipMalloc(&sk_ws.exl3_yprime, sk_ws.exl3_yprime_floats * sizeof(float)));
        HIP_OK(hipMalloc(&sk_ws.exl3_decode_ctl, sk_ws.exl3_decode_ctl_words * sizeof(std::uint32_t)));
        HIP_OK(hipMemsetAsync(sk_ws.exl3_decode_ctl, 0, sk_ws.exl3_decode_ctl_words * sizeof(std::uint32_t), stream));
        for (int rep = 0; rep < 3; ++rep) {
            HIP_OK(hipMemsetAsync(sk_d_out, 0, kSkLD * sizeof(bf16_t), stream));
            HIP_OK(launch_moe_routed_exl3_mk_forward(
                sw1, sw2, sk_d_in, sk_d_ids, sk_d_w, sk_d_out,
                sk_ws, 1u, kSkK, kSkLD, kSkFE, clamp_scale, false, stream));
        }
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<bf16_t> sk_got(kSkLD);
        std::vector<std::uint32_t> sk_ctl(sk_ws.exl3_decode_ctl_words, 99u);
        HIP_OK(hipMemcpy(sk_got.data(), sk_d_out, kSkLD * sizeof(bf16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(sk_ctl.data(), sk_ws.exl3_decode_ctl, sk_ctl.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        std::vector<float> sk_rf(kSkLD), sk_gf(kSkLD);
        for (std::size_t i = 0u; i < kSkLD; ++i) {
            sk_rf[i] = bf16_to_f32(sk_ref[i]);
            sk_gf[i] = bf16_to_f32(sk_got[i]);
        }
        const ParityMetrics sk_pm = compare_vectors(sk_rf, sk_gf);
        bool ctl_zero = true;
        for (std::uint32_t v : sk_ctl) if (v != 0u) ctl_zero = false;
        ctx.check(sk_pm.cos_sim > 0.999999 && sk_pm.max_abs < 0.02 && ctl_zero,
                  "moe exl3 w2 splitk=2 parity cos=" + std::to_string(sk_pm.cos_sim) +
                  " max_abs=" + std::to_string(sk_pm.max_abs) + " ctl_zero=" + std::to_string(ctl_zero));

        (void)hipFree(sw1.trellis); (void)hipFree(sw1.suh); (void)hipFree(sw1.svh);
        (void)hipFree(sw2.trellis); (void)hipFree(sw2.suh); (void)hipFree(sw2.svh);
        (void)hipFree(sk_ws.moe_w1_out); (void)hipFree(sk_ws.moe_w2_out);
        (void)hipFree(sk_ws.exl3_yprime); (void)hipFree(sk_ws.exl3_decode_ctl);
        (void)hipFree(sk_d_in); (void)hipFree(sk_d_out); (void)hipFree(sk_d_ids); (void)hipFree(sk_d_w);
    }

    {
        constexpr std::uint32_t kWrRows = 8u;
        constexpr std::uint32_t kWrDim = 3072u;
        constexpr std::uint32_t kWrS = 3u;
        std::vector<float> h_rs(kWrRows * kWrS * kWrDim);
        std::vector<bf16_t> h_upd(kWrRows * kWrDim), h_peer(kWrRows * kWrDim), h_ext(kWrRows * kWrDim);
        std::vector<bf16_t> h_nw1(kWrDim), h_nw2(kWrDim);
        std::vector<float> h_wl = {0.2f, -0.3f, 0.5f};
        std::vector<float> h_rl = {1.2f, 0.8f, 1.5f};
        std::vector<float> h_r1 = {0.4f, -0.1f, 0.2f};
        std::vector<float> h_r2 = {-0.2f, 0.6f, 0.1f};
        for (float& v : h_rs) v = rand_f32(rng, -1.0f, 1.0f);
        for (bf16_t& v : h_upd) v = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
        for (bf16_t& v : h_peer) v = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
        for (bf16_t& v : h_ext) v = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
        for (bf16_t& v : h_nw1) v = f32_to_bf16(rand_f32(rng, 0.5f, 1.5f));
        for (bf16_t& v : h_nw2) v = f32_to_bf16(rand_f32(rng, 0.5f, 1.5f));

        float* d_rs = nullptr; float* d_wl = nullptr; float* d_rl = nullptr;
        float* d_r1 = nullptr; float* d_r2 = nullptr;
        bf16_t* d_upd = nullptr; bf16_t* d_peer = nullptr; bf16_t* d_ext = nullptr;
        bf16_t* d_nw1 = nullptr; bf16_t* d_nw2 = nullptr;
        bf16_t* d_o1 = nullptr; bf16_t* d_o2 = nullptr;
        HIP_OK(hipMalloc(&d_rs, h_rs.size() * sizeof(float)));
        HIP_OK(hipMalloc(&d_wl, kWrS * sizeof(float)));
        HIP_OK(hipMalloc(&d_rl, kWrS * sizeof(float)));
        HIP_OK(hipMalloc(&d_r1, kWrS * sizeof(float)));
        HIP_OK(hipMalloc(&d_r2, kWrS * sizeof(float)));
        HIP_OK(hipMalloc(&d_upd, h_upd.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_peer, h_peer.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_ext, h_ext.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_nw1, h_nw1.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_nw2, h_nw2.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_o1, h_upd.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_o2, h_upd.size() * sizeof(bf16_t)));
        HIP_OK(hipMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_wl, h_wl.data(), kWrS * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_rl, h_rl.data(), kWrS * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_r1, h_r1.data(), kWrS * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_r2, h_r2.data(), kWrS * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_upd, h_upd.data(), h_upd.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_peer, h_peer.data(), h_peer.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_ext, h_ext.data(), h_ext.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_nw1, h_nw1.data(), h_nw1.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_nw2, h_nw2.data(), h_nw2.size() * sizeof(bf16_t), hipMemcpyHostToDevice));

        HIP_OK(launch_wr_write_fused_read_rms(
            d_rs, d_upd, d_ext, d_wl, d_rl, 0.25f,
            d_r1, d_nw1, d_o1, d_r2, d_nw2, d_o2,
            kWrRows, kWrDim, kWrS, 1e-5f, stream, d_peer));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<bf16_t> g_o1(h_upd.size()), g_o2(h_upd.size());
        HIP_OK(hipMemcpy(g_o1.data(), d_o1, g_o1.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(g_o2.data(), d_o2, g_o2.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));

        auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        double max_d1 = 0.0, max_d2 = 0.0;
        for (std::uint32_t r = 0u; r < kWrRows; ++r) {
            std::vector<float> x1(kWrDim), x2(kWrDim);
            double ss1 = 0.0, ss2 = 0.0;
            for (std::uint32_t d = 0u; d < kWrDim; ++d) {
                float u = bf16_to_f32(f32_to_bf16(bf16_to_f32(h_upd[r * kWrDim + d]) + bf16_to_f32(h_peer[r * kWrDim + d])));
                u = bf16_to_f32(f32_to_bf16(u + bf16_to_f32(h_ext[r * kWrDim + d])));
                float m1 = 0.0f, m2 = 0.0f;
                for (std::uint32_t s = 0u; s < kWrS; ++s) {
                    const std::size_t idx = (static_cast<std::size_t>(r) * kWrS + s) * kWrDim + d;
                    const float rv = h_rs[idx] * (1.0f - 0.25f * sig(-h_rl[s])) + u * (2.0f * sig(h_wl[s]));
                    m1 += sig(h_r1[s]) * rv;
                    m2 += sig(h_r2[s]) * rv;
                }
                x1[d] = bf16_to_f32(f32_to_bf16(m1));
                x2[d] = bf16_to_f32(f32_to_bf16(m2));
                ss1 += static_cast<double>(x1[d]) * x1[d];
                ss2 += static_cast<double>(x2[d]) * x2[d];
            }
            const float ir1 = 1.0f / std::sqrt(static_cast<float>(ss1 / kWrDim) + 1e-5f);
            const float ir2 = 1.0f / std::sqrt(static_cast<float>(ss2 / kWrDim) + 1e-5f);
            for (std::uint32_t d = 0u; d < kWrDim; ++d) {
                const float e1 = bf16_to_f32(f32_to_bf16(x1[d] * ir1 * bf16_to_f32(h_nw1[d])));
                const float e2 = bf16_to_f32(f32_to_bf16(x2[d] * ir2 * bf16_to_f32(h_nw2[d])));
                max_d1 = std::max(max_d1, static_cast<double>(std::fabs(bf16_to_f32(g_o1[r * kWrDim + d]) - e1)));
                max_d2 = std::max(max_d2, static_cast<double>(std::fabs(bf16_to_f32(g_o2[r * kWrDim + d]) - e2)));
            }
        }
        ctx.check(max_d1 < 0.02 && max_d2 < 0.02,
                  "wr vec4 peer_update fused parity max_d1=" + std::to_string(max_d1) +
                  " max_d2=" + std::to_string(max_d2));

        (void)hipFree(d_rs); (void)hipFree(d_wl); (void)hipFree(d_rl);
        (void)hipFree(d_r1); (void)hipFree(d_r2); (void)hipFree(d_upd);
        (void)hipFree(d_peer); (void)hipFree(d_ext); (void)hipFree(d_nw1);
        (void)hipFree(d_nw2); (void)hipFree(d_o1); (void)hipFree(d_o2);
    }
    return 0;
}

int test_mtp_row_gather_scatter_regression(TestCtx& ctx, hipStream_t stream) {
    constexpr std::uint32_t kRows = 7u;
    constexpr std::uint32_t kNumRows = 3u;
    constexpr std::uint32_t kFirstRow = 4u;
    constexpr std::uint32_t kDim = 263u;
    const std::size_t matrix_elems = static_cast<std::size_t>(kRows) * kDim;

    std::vector<bf16_t> h_src(matrix_elems);
    for (std::size_t i = 0u; i < h_src.size(); ++i) {
        h_src[i] = bf16_t{static_cast<std::uint16_t>(i * 37u + 11u)};
    }
    const bf16_t packed_sentinel{0xa55au};
    const bf16_t scattered_sentinel{0x5aa5u};
    const std::vector<bf16_t> h_packed_initial(matrix_elems, packed_sentinel);
    const std::vector<bf16_t> h_scattered_initial(matrix_elems, scattered_sentinel);
    const std::vector<std::uint32_t> h_indices{6u, 1u, 4u};

    auto copy_row = [&](std::vector<bf16_t>& dst, std::uint32_t dst_row,
                        const std::vector<bf16_t>& src, std::uint32_t src_row) {
        std::copy_n(src.begin() + static_cast<std::size_t>(src_row) * kDim, kDim,
                    dst.begin() + static_cast<std::size_t>(dst_row) * kDim);
    };

    bf16_t* d_src = nullptr;
    bf16_t* d_packed = nullptr;
    bf16_t* d_scattered = nullptr;
    std::uint32_t* d_indices = nullptr;
    HIP_OK(hipMalloc(&d_src, matrix_elems * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_packed, matrix_elems * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_scattered, matrix_elems * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_indices, h_indices.size() * sizeof(std::uint32_t)));
    HIP_OK(hipMemcpy(d_src, h_src.data(), matrix_elems * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_packed, h_packed_initial.data(), matrix_elems * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_scattered, h_scattered_initial.data(), matrix_elems * sizeof(bf16_t), hipMemcpyHostToDevice));

    HIP_OK(launch_mtp_gather_tail_rows_bf16(
        d_src, d_packed, kNumRows, kFirstRow, kDim, stream));
    HIP_OK(launch_mtp_scatter_rows_bf16(
        d_packed, nullptr, kFirstRow, d_scattered, kNumRows, kDim, stream));
    HIP_OK(hipStreamSynchronize(stream));

    std::vector<bf16_t> h_packed(matrix_elems);
    std::vector<bf16_t> h_scattered(matrix_elems);
    HIP_OK(hipMemcpy(h_packed.data(), d_packed, matrix_elems * sizeof(bf16_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_scattered.data(), d_scattered, matrix_elems * sizeof(bf16_t), hipMemcpyDeviceToHost));

    std::vector<bf16_t> expected_packed = h_packed_initial;
    std::vector<bf16_t> expected_scattered = h_scattered_initial;
    for (std::uint32_t lane = 0u; lane < kNumRows; ++lane) {
        copy_row(expected_packed, lane, h_src, kFirstRow + lane);
        copy_row(expected_scattered, kFirstRow + lane, h_src, kFirstRow + lane);
    }
    ctx.check(std::memcmp(h_packed.data(), expected_packed.data(), matrix_elems * sizeof(bf16_t)) == 0,
              "MTP contiguous tail gather bit-exact; non-tail rows unchanged");
    ctx.check(std::memcmp(h_scattered.data(), expected_scattered.data(), matrix_elems * sizeof(bf16_t)) == 0,
              "MTP contiguous tail scatter bit-exact; non-tail rows unchanged");

    HIP_OK(hipMemcpy(d_indices, h_indices.data(), h_indices.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_packed, h_packed_initial.data(), matrix_elems * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_scattered, h_scattered_initial.data(), matrix_elems * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(launch_mtp_gather_rows_bf16(
        d_src, d_indices, d_packed, kNumRows, kDim, stream));
    HIP_OK(launch_mtp_scatter_rows_bf16(
        d_packed, d_indices, kFirstRow, d_scattered, kNumRows, kDim, stream));
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(h_packed.data(), d_packed, matrix_elems * sizeof(bf16_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_scattered.data(), d_scattered, matrix_elems * sizeof(bf16_t), hipMemcpyDeviceToHost));

    expected_packed = h_packed_initial;
    expected_scattered = h_scattered_initial;
    for (std::uint32_t lane = 0u; lane < kNumRows; ++lane) {
        copy_row(expected_packed, lane, h_src, h_indices[lane]);
        copy_row(expected_scattered, h_indices[lane], h_src, h_indices[lane]);
    }
    ctx.check(std::memcmp(h_packed.data(), expected_packed.data(), matrix_elems * sizeof(bf16_t)) == 0,
              "MTP arbitrary row gather bit-exact; non-tail rows unchanged");
    ctx.check(std::memcmp(h_scattered.data(), expected_scattered.data(), matrix_elems * sizeof(bf16_t)) == 0,
              "MTP arbitrary row gather/scatter round trip; non-indexed rows unchanged");

    Mistral5BatchDescriptor h_src_desc{};
    h_src_desc.num_rows = kRows;
    h_src_desc.num_lanes = kNumRows;
    h_src_desc.max_row_pos = 16u;
    h_src_desc.max_local_len = kRows;
    std::vector<std::int32_t> h_tokens(kRows);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        h_tokens[r] = static_cast<std::int32_t>(100 + r);
        h_src_desc.token_ids[r] = h_tokens[r];
        h_src_desc.row_slot[r] = 200u + r;
        h_src_desc.row_pos[r] = 10u + r;
        h_src_desc.lane_slot[r] = 300u + r;
    }
    for (std::uint32_t lane = 0u; lane < kNumRows; ++lane) {
        h_src_desc.lane_last_row[lane] = h_indices[lane];
    }
    Mistral5BatchDescriptor* d_src_desc = nullptr;
    Mistral5BatchDescriptor* d_dst_desc = nullptr;
    std::int32_t* d_tokens = nullptr;
    HIP_OK(hipMalloc(&d_src_desc, sizeof(Mistral5BatchDescriptor)));
    HIP_OK(hipMalloc(&d_dst_desc, sizeof(Mistral5BatchDescriptor)));
    HIP_OK(hipMalloc(&d_tokens, h_tokens.size() * sizeof(std::int32_t)));
    HIP_OK(hipMemcpy(d_src_desc, &h_src_desc, sizeof(h_src_desc), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_tokens, h_tokens.data(), h_tokens.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
    HIP_OK(launch_mtp_make_proposal_desc(
        d_src_desc, d_tokens, 0u, kRows, kNumRows, 0u, d_dst_desc, stream));
    Mistral5BatchDescriptor h_dst_desc{};
    HIP_OK(hipMemcpy(&h_dst_desc, d_dst_desc, sizeof(h_dst_desc), hipMemcpyDeviceToHost));
    bool desc_ok = h_dst_desc.num_rows == kNumRows && h_dst_desc.num_lanes == kNumRows;
    for (std::uint32_t lane = 0u; lane < kNumRows; ++lane) {
        const std::uint32_t src = h_indices[lane];
        desc_ok = desc_ok && h_dst_desc.token_ids[lane] == h_tokens[src] &&
            h_dst_desc.row_slot[lane] == 200u + src && h_dst_desc.row_pos[lane] == 10u + src &&
            h_dst_desc.lane_slot[lane] == 300u + lane && h_dst_desc.lane_row_start[lane] == lane &&
            h_dst_desc.lane_row_count[lane] == 1u && h_dst_desc.lane_last_row[lane] == lane;
    }
    ctx.check(desc_ok, "MTP proposal descriptor preserves uneven batch row mapping");

    HIP_OK(launch_mtp_make_proposal_desc(
        nullptr, d_tokens, 20u, kRows, 1u, 9u, d_dst_desc, stream));
    HIP_OK(hipMemcpy(&h_dst_desc, d_dst_desc, sizeof(h_dst_desc), hipMemcpyDeviceToHost));
    ctx.check(h_dst_desc.num_rows == 1u && h_dst_desc.num_lanes == 1u &&
                  h_dst_desc.token_ids[0] == h_tokens[kRows - 1u] &&
                  h_dst_desc.row_pos[0] == 20u + kRows - 1u && h_dst_desc.row_slot[0] == 9u &&
                  h_dst_desc.lane_slot[0] == 9u && h_dst_desc.lane_row_start[0] == 0u &&
                  h_dst_desc.lane_row_count[0] == 1u && h_dst_desc.lane_last_row[0] == 0u,
              "MTP proposal descriptor maps a single tail row");

    Mistral5StepDescriptor h_step_desc{};
    h_step_desc.base_pos = 42u;
    Mistral5StepDescriptor* d_step_desc = nullptr;
    HIP_OK(hipMalloc(&d_step_desc, sizeof(Mistral5StepDescriptor)));
    HIP_OK(hipMemcpy(d_step_desc, &h_step_desc, sizeof(h_step_desc), hipMemcpyHostToDevice));
    HIP_OK(launch_mtp_make_proposal_desc(
        nullptr, d_tokens, 0u, kRows, 1u, 7u, d_dst_desc, stream, d_step_desc));
    HIP_OK(hipMemcpy(&h_dst_desc, d_dst_desc, sizeof(h_dst_desc), hipMemcpyDeviceToHost));
    ctx.check(h_dst_desc.row_pos[0] == 42u + kRows - 1u &&
                  h_dst_desc.max_row_pos == 42u + kRows - 1u &&
                  h_dst_desc.row_slot[0] == 7u &&
                  launch_mtp_make_proposal_desc(
                      d_src_desc, d_tokens, 0u, kRows, kMistral5MaxConcurrentRequests + 1u, 0u,
                      d_dst_desc, stream) == hipErrorInvalidValue,
              "MTP proposal descriptor reads device step_desc base_pos and rejects oversized lane counts");

    (void)hipFree(d_step_desc);
    (void)hipFree(d_src_desc);
    (void)hipFree(d_dst_desc);
    (void)hipFree(d_tokens);
    (void)hipFree(d_src);
    (void)hipFree(d_packed);
    (void)hipFree(d_scattered);
    (void)hipFree(d_indices);
    return 0;
}

int test_mtp_round_kernels(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    std::uint32_t rng = 0xA711BEEFu;

    auto make_fp16_vec = [&](std::size_t n, float lo, float hi) {
        std::vector<shelf::fp16_t> out(n);
        for (std::size_t i = 0u; i < n; ++i) {
            const __half h = __float2half(rand_f32(rng, lo, hi));
            std::memcpy(&out[i], &h, sizeof(shelf::fp16_t));
        }
        return out;
    };

    {
        constexpr std::uint32_t kV = 4099u;
        constexpr std::uint32_t kK = 256u;
        constexpr std::uint32_t kMaxR = 64u;
        std::vector<bf16_t> h_h(kMaxR * kK);
        for (bf16_t& v : h_h) v = f32_to_bf16(rand_f32(rng, -1.0f, 1.0f));
        std::vector<std::int8_t> h_codes(kV * kK);
        for (auto& c : h_codes) {
            const int v = static_cast<int>(xorshift32(rng) % 255u) - 127;
            c = static_cast<std::int8_t>(v);
        }
        auto h_scales = make_fp16_vec(kV * (kK / 32u), 0.005f, 0.03f);

        for (std::uint32_t r = 0u; r < kMaxR; ++r) {
            const std::uint32_t v0 = (r * 53u + 11u) % kV;
            const std::uint32_t v1 = (r * 53u + 17u) % kV;
            for (std::uint32_t k = 0u; k < kK; ++k) {
                const float hv = bf16_to_f32(h_h[r * kK + k]);
                h_codes[v0 * kK + k] = static_cast<std::int8_t>(hv >= 0.0f ? 120 : -120);
                h_codes[v1 * kK + k] = static_cast<std::int8_t>(hv >= 0.0f ? 90 : -90);
            }
        }

        bf16_t* d_h = nullptr;
        std::int8_t* d_codes = nullptr;
        shelf::fp16_t* d_scales = nullptr;
        float* d_logits = nullptr;
        float* d_scratch = nullptr;
        float* d_rv = nullptr;
        std::int32_t* d_ri = nullptr;
        float* d_gv = nullptr;
        std::int32_t* d_gi = nullptr;
        const std::size_t scratch_floats = 1024u * 1024u;
        HIP_OK(hipMalloc(&d_h, h_h.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_codes, h_codes.size()));
        HIP_OK(hipMalloc(&d_scales, h_scales.size() * sizeof(shelf::fp16_t)));
        HIP_OK(hipMalloc(&d_logits, static_cast<std::size_t>(kMaxR) * kV * sizeof(float)));
        HIP_OK(hipMalloc(&d_scratch, scratch_floats * sizeof(float)));
        HIP_OK(hipMalloc(&d_rv, kMaxR * 2u * sizeof(float)));
        HIP_OK(hipMalloc(&d_ri, kMaxR * 2u * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&d_gv, kMaxR * 2u * sizeof(float)));
        HIP_OK(hipMalloc(&d_gi, kMaxR * 2u * sizeof(std::int32_t)));
        HIP_OK(hipMemcpy(d_h, h_h.data(), h_h.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice));

        DeviceMatrix out_w{};
        out_w.format = MatrixStorageFormat::Int8W32;
        out_w.rows = kV;
        out_w.cols = kK;
        out_w.int8_codes = d_codes;
        out_w.int8_scales = d_scales;

        RankWorkspace dummy_ws{};
        HIP_OK(launch_linear_matrix(out_w, d_h, d_logits, true, kMaxR, dummy_ws, stream, true));
        HIP_OK(launch_top2_f32(d_logits, d_rv, d_ri, kMaxR, kV, 1000u, stream));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> h_rv(kMaxR * 2u);
        std::vector<std::int32_t> h_ri(kMaxR * 2u);
        HIP_OK(hipMemcpy(h_rv.data(), d_rv, h_rv.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_ri.data(), d_ri, h_ri.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));

        for (bool top2_mode : {true, false}) {
            for (std::uint32_t rows : {1u, 4u, 5u, 8u, 16u, 17u, 24u, 32u, 33u, 48u, 49u, 64u}) {
                HIP_OK(launch_lm_head_fused_top2(
                    out_w, d_h, d_scratch, scratch_floats, d_gv, d_gi,
                    rows, 1000u, top2_mode, stream));
                HIP_OK(hipStreamSynchronize(stream));
                const std::uint32_t stride = top2_mode ? 2u : 1u;
                std::vector<float> h_gv(rows * stride);
                std::vector<std::int32_t> h_gi(rows * stride);
                HIP_OK(hipMemcpy(h_gv.data(), d_gv, h_gv.size() * sizeof(float), hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(h_gi.data(), d_gi, h_gi.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
                bool id_ok = true;
                double max_vdiff = 0.0;
                for (std::uint32_t r = 0u; r < rows; ++r) {
                    if (h_gi[r * stride] != h_ri[r * 2u] || !std::isfinite(h_gv[r * stride])) id_ok = false;
                    max_vdiff = std::max(max_vdiff, static_cast<double>(std::fabs(h_gv[r * stride] - h_rv[r * 2u])));
                    if (top2_mode) {
                        const float margin = h_gv[2u * r] - h_gv[2u * r + 1u];
                        const float ref_margin = h_rv[2u * r] - h_rv[2u * r + 1u];
                        if (h_gi[r * 2u + 1u] != h_ri[r * 2u + 1u] ||
                            !std::isfinite(margin) || std::fabs(margin - ref_margin) > 0.08f) id_ok = false;
                        max_vdiff = std::max(max_vdiff, static_cast<double>(std::fabs(h_gv[r * 2u + 1u] - h_rv[r * 2u + 1u])));
                    }
                }
                ctx.check(id_ok && max_vdiff < 0.08,
                          "fused Int8W32 WMMA lm_head top2=" + std::to_string(top2_mode) +
                              " rows=" + std::to_string(rows) + " id_ok=" + std::to_string(id_ok) +
                              " max_vdiff=" + std::to_string(max_vdiff));
            }
        }
        ctx.check(launch_lm_head_fused_top2(out_w, d_h + 1, d_scratch, scratch_floats,
                      d_gv, d_gi, 5u, 0u, true, stream) == hipErrorNotSupported &&
                  launch_lm_head_fused_top2(out_w, d_h, d_scratch, 1u,
                      d_gv, d_gi, 5u, 0u, true, stream) == hipErrorNotSupported,
                  "語彙投影の整列と作業領域不足を検出");
        HIP_OK(hipMemset(d_scales, 0, h_scales.size() * sizeof(shelf::fp16_t)));
        HIP_OK(launch_lm_head_fused_top2(out_w, d_h, d_scratch, scratch_floats, d_gv, d_gi,
                                        49u, 1000u, true, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(h_ri.data(), d_gi, 98u * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        bool ordered = true;
        for (unsigned r = 0; r < 49; ++r) ordered &= h_ri[2*r] == 1000 && h_ri[2*r+1] == 1001;
        ctx.check(ordered, "ゼロスケールで同点のときは語彙 ID 順");
        for (std::uint16_t bits : {0x7e00u, 0x7c00u, 0xfc00u}) {
            HIP_OK(hipMemcpy(d_scales + h_scales.size() - 1u, &bits, sizeof(bits), hipMemcpyHostToDevice));
            for (unsigned rows : {1u, 5u, 49u}) {
                HIP_OK(launch_lm_head_fused_top2(out_w, d_h, d_scratch, scratch_floats, d_gv, d_gi,
                                                 rows, 1000u, true, stream));
                HIP_OK(hipStreamSynchronize(stream));
                HIP_OK(hipMemcpy(h_ri.data(), d_gi, rows * 2u * sizeof(std::int32_t), hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(h_rv.data(), d_gv, rows * 2u * sizeof(float), hipMemcpyDeviceToHost));
                bool rejected = true;
                for (unsigned r = 0; r < rows * 2u; ++r) rejected &= h_ri[r] == -1 && std::isnan(h_rv[r]);
                ctx.check(rejected, "末尾の非有限値を融合語彙投影で拒否");
            }
        }
        (void)hipFree(d_h); (void)hipFree(d_codes); (void)hipFree(d_scales);
        (void)hipFree(d_logits); (void)hipFree(d_scratch);
        (void)hipFree(d_rv); (void)hipFree(d_ri); (void)hipFree(d_gv); (void)hipFree(d_gi);
    }

    {
        constexpr std::uint32_t kH = 2u;
        constexpr std::uint32_t kQkd = 128u;
        constexpr std::uint32_t kVd = 64u;
        constexpr std::uint32_t kNh = 3u;
        constexpr std::uint32_t kCk = 4u;
        constexpr std::uint32_t kSteps = 4u;
        const std::size_t q_conv_elems = static_cast<std::size_t>(kH) * kQkd * 3u;
        const std::size_t k_conv_elems = static_cast<std::size_t>(kH) * kQkd * kNh * 3u;
        const std::size_t v_conv_elems = static_cast<std::size_t>(kH) * kVd * kNh * 3u;
        const std::size_t ssm_elems = static_cast<std::size_t>(kH) * kVd * kQkd;

        std::vector<bf16_t> h_q(kSteps * kH * kQkd), h_k(kSteps * kH * kQkd * kNh), h_v(kSteps * kH * kVd * kNh);
        std::vector<bf16_t> h_qw(kH * kQkd * kCk), h_kw(kH * kQkd * kNh * kCk), h_vw(kH * kVd * kNh * kCk);
        std::vector<bf16_t> h_dec(kSteps * kH), h_beta(kSteps * kH * kNh), h_gate(kSteps * kH * kVd), h_onw(kVd);
        std::vector<float> h_alog(kH), h_dt(kH);
        for (auto& x : h_q) x = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
        for (auto& x : h_k) x = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
        for (auto& x : h_v) x = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
        for (auto& x : h_qw) x = f32_to_bf16(rand_f32(rng, -0.3f, 0.3f));
        for (auto& x : h_kw) x = f32_to_bf16(rand_f32(rng, -0.3f, 0.3f));
        for (auto& x : h_vw) x = f32_to_bf16(rand_f32(rng, -0.3f, 0.3f));
        for (auto& x : h_dec) x = f32_to_bf16(rand_f32(rng, -1.0f, 1.0f));
        for (auto& x : h_beta) x = f32_to_bf16(rand_f32(rng, -1.0f, 1.0f));
        for (auto& x : h_gate) x = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
        for (auto& x : h_onw) x = f32_to_bf16(rand_f32(rng, 0.5f, 1.5f));
        for (auto& x : h_alog) x = rand_f32(rng, -2.0f, 0.0f);
        for (auto& x : h_dt) x = rand_f32(rng, -0.5f, 0.5f);

        bf16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
        bf16_t *d_qw = nullptr, *d_kw = nullptr, *d_vw = nullptr;
        bf16_t *d_dec = nullptr, *d_beta = nullptr, *d_gate = nullptr, *d_onw = nullptr;
        float *d_alog = nullptr, *d_dt = nullptr;
        bf16_t *d_qc_ref = nullptr, *d_kc_ref = nullptr, *d_vc_ref = nullptr;
        bf16_t *d_qsn_ref = nullptr, *d_ksn_ref = nullptr, *d_vsn_ref = nullptr;
        float *d_ssm_ref = nullptr, *d_ssn_ref = nullptr;
        bf16_t *d_qc_b = nullptr, *d_kc_b = nullptr, *d_vc_b = nullptr;
        bf16_t *d_qsn_b = nullptr, *d_ksn_b = nullptr, *d_vsn_b = nullptr;
        float *d_ssm_b = nullptr, *d_ssn_b = nullptr;
        bf16_t *d_out_ref = nullptr, *d_out_b = nullptr;
        Mistral5BatchDescriptor* d_desc = nullptr;

        HIP_OK(hipMalloc(&d_q, h_q.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_k, h_k.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_v, h_v.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_qw, h_qw.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_kw, h_kw.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_vw, h_vw.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_dec, h_dec.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_beta, h_beta.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_gate, h_gate.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_onw, h_onw.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_alog, h_alog.size() * sizeof(float)));
        HIP_OK(hipMalloc(&d_dt, h_dt.size() * sizeof(float)));
        HIP_OK(hipMalloc(&d_qc_ref, q_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_kc_ref, k_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_vc_ref, v_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_qsn_ref, kGdpSnapshotSlots * q_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_ksn_ref, kGdpSnapshotSlots * k_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_vsn_ref, kGdpSnapshotSlots * v_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_ssm_ref, ssm_elems * sizeof(float)));
        HIP_OK(hipMalloc(&d_ssn_ref, kGdpSnapshotSlots * ssm_elems * sizeof(float)));
        HIP_OK(hipMalloc(&d_qc_b, q_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_kc_b, k_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_vc_b, v_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_qsn_b, kGdpSnapshotSlots * q_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_ksn_b, kGdpSnapshotSlots * k_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_vsn_b, kGdpSnapshotSlots * v_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_ssm_b, ssm_elems * sizeof(float)));
        HIP_OK(hipMalloc(&d_ssn_b, kGdpSnapshotSlots * ssm_elems * sizeof(float)));
        HIP_OK(hipMalloc(&d_out_ref, kSteps * kH * kVd * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_out_b, kSteps * kH * kVd * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_desc, sizeof(Mistral5BatchDescriptor)));

        HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_vw, h_vw.data(), h_vw.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_dec, h_dec.data(), h_dec.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_onw, h_onw.data(), h_onw.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemset(d_qc_ref, 0, q_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMemset(d_kc_ref, 0, k_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMemset(d_vc_ref, 0, v_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMemset(d_ssm_ref, 0, ssm_elems * sizeof(float)));
        HIP_OK(hipMemset(d_qc_b, 0, q_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMemset(d_kc_b, 0, k_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMemset(d_vc_b, 0, v_conv_elems * sizeof(bf16_t)));
        HIP_OK(hipMemset(d_ssm_b, 0, ssm_elems * sizeof(float)));

        HIP_OK(launch_gdp_decode_mk(
            d_q, d_k, d_v, d_qw, d_kw, d_vw, d_qc_ref, d_kc_ref, d_vc_ref,
            d_dec, d_beta, d_alog, d_dt, d_gate, d_onw, d_ssm_ref, d_out_ref,
            kSteps, kH, kQkd, kVd, kNh, kCk, false, 0.0f, 1e-5f, stream,
            d_qsn_ref, d_ksn_ref, d_vsn_ref, d_ssn_ref));
        Mistral5BatchDescriptor h_desc{};
        h_desc.num_lanes = 1u;
        h_desc.lane_slot[0] = 0u;
        h_desc.lane_row_start[0] = 0u;
        h_desc.lane_row_count[0] = kSteps;
        h_desc.lane_gdp_ring_idx[0] = 0u;
        HIP_OK(hipMemcpy(d_desc, &h_desc, sizeof(h_desc), hipMemcpyHostToDevice));
        HIP_OK(launch_gdp_decode_mk_batched(
            d_q, d_k, d_v, d_qw, d_kw, d_vw,
            d_qc_b, q_conv_elems, d_kc_b, k_conv_elems, d_vc_b, v_conv_elems,
            d_dec, d_beta, d_alog, d_dt, d_gate, d_onw, d_ssm_b, ssm_elems, d_out_b,
            d_desc, 1u, kH, kQkd, kVd, kNh, kCk, false, 0.0f, 1e-5f, stream,
            d_qsn_b, d_ksn_b, d_vsn_b, d_ssn_b, /*record_snapshots=*/true));

        HIP_OK(launch_gdp_commit_snapshot_bf16(d_qsn_ref, d_qc_ref, q_conv_elems, 1u, stream));
        HIP_OK(launch_gdp_commit_snapshot_bf16(d_ksn_ref, d_kc_ref, k_conv_elems, 1u, stream));
        HIP_OK(launch_gdp_commit_snapshot_bf16(d_vsn_ref, d_vc_ref, v_conv_elems, 1u, stream));
        HIP_OK(launch_gdp_commit_snapshot_f32(d_ssn_ref, d_ssm_ref, ssm_elems, 1u, stream));

        HIP_OK(launch_gdp_decode_mk(
            d_q, d_k, d_v, d_qw, d_kw, d_vw, d_qc_ref, d_kc_ref, d_vc_ref,
            d_dec, d_beta, d_alog, d_dt, d_gate, d_onw, d_ssm_ref, d_out_ref,
            1u, kH, kQkd, kVd, kNh, kCk, false, 0.0f, 1e-5f, stream));
        h_desc.lane_row_count[0] = 1u;
        h_desc.lane_gdp_ring_idx[0] = 2u;
        HIP_OK(hipMemcpy(d_desc, &h_desc, sizeof(h_desc), hipMemcpyHostToDevice));
        HIP_OK(launch_gdp_decode_mk_batched(
            d_q, d_k, d_v, d_qw, d_kw, d_vw,
            d_qc_b, q_conv_elems, d_kc_b, k_conv_elems, d_vc_b, v_conv_elems,
            d_dec, d_beta, d_alog, d_dt, d_gate, d_onw, d_ssm_b, ssm_elems, d_out_b,
            d_desc, 1u, kH, kQkd, kVd, kNh, kCk, false, 0.0f, 1e-5f, stream,
            d_qsn_b, d_ksn_b, d_vsn_b, d_ssn_b, /*record_snapshots=*/false));

        HIP_OK(launch_gdp_decode_mk(
            d_q, d_k, d_v, d_qw, d_kw, d_vw, d_qc_ref, d_kc_ref, d_vc_ref,
            d_dec, d_beta, d_alog, d_dt, d_gate, d_onw, d_ssm_ref, d_out_ref,
            kSteps, kH, kQkd, kVd, kNh, kCk, false, 0.0f, 1e-5f, stream,
            d_qsn_ref, d_ksn_ref, d_vsn_ref, d_ssn_ref));
        h_desc.lane_row_count[0] = kSteps;
        h_desc.lane_gdp_ring_idx[0] = 2u;
        HIP_OK(hipMemcpy(d_desc, &h_desc, sizeof(h_desc), hipMemcpyHostToDevice));
        HIP_OK(launch_gdp_decode_mk_batched(
            d_q, d_k, d_v, d_qw, d_kw, d_vw,
            d_qc_b, q_conv_elems, d_kc_b, k_conv_elems, d_vc_b, v_conv_elems,
            d_dec, d_beta, d_alog, d_dt, d_gate, d_onw, d_ssm_b, ssm_elems, d_out_b,
            d_desc, 1u, kH, kQkd, kVd, kNh, kCk, false, 0.0f, 1e-5f, stream,
            d_qsn_b, d_ksn_b, d_vsn_b, d_ssn_b, /*record_snapshots=*/true));
        HIP_OK(hipStreamSynchronize(stream));

        std::vector<bf16_t> g_ref(kSteps * kH * kVd), g_b(kSteps * kH * kVd);
        HIP_OK(hipMemcpy(g_ref.data(), d_out_ref, g_ref.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(g_b.data(), d_out_b, g_b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        double max_diff = 0.0;
        for (std::size_t i = 0u; i < g_ref.size(); ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(bf16_to_f32(g_ref[i]) - bf16_to_f32(g_b[i]))));
        }
        ctx.check(max_diff == 0.0,
                  "zero-copy GDP ring verify+rollback+AR+wrap bit-exact parity max_diff=" + std::to_string(max_diff));

        (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
        (void)hipFree(d_qw); (void)hipFree(d_kw); (void)hipFree(d_vw);
        (void)hipFree(d_dec); (void)hipFree(d_beta); (void)hipFree(d_gate); (void)hipFree(d_onw);
        (void)hipFree(d_alog); (void)hipFree(d_dt);
        (void)hipFree(d_qc_ref); (void)hipFree(d_kc_ref); (void)hipFree(d_vc_ref);
        (void)hipFree(d_qsn_ref); (void)hipFree(d_ksn_ref); (void)hipFree(d_vsn_ref);
        (void)hipFree(d_ssm_ref); (void)hipFree(d_ssn_ref);
        (void)hipFree(d_qc_b); (void)hipFree(d_kc_b); (void)hipFree(d_vc_b);
        (void)hipFree(d_qsn_b); (void)hipFree(d_ksn_b); (void)hipFree(d_vsn_b);
        (void)hipFree(d_ssm_b); (void)hipFree(d_ssn_b);
        (void)hipFree(d_out_ref); (void)hipFree(d_out_b); (void)hipFree(d_desc);
    }

    {
        constexpr std::uint32_t kV = 131075u;
        constexpr std::uint32_t kRows = kMistral5GpuGumbelMaxRows;
        std::vector<float> h_logits(kRows * kV);
        for (float& v : h_logits) v = rand_f32(rng, -5.0f, 5.0f);
        h_logits[100u] = 9.5f;
        h_logits[90000u] = 9.5f;

        float* d_logits = nullptr;
        void* d_scratch = nullptr;
        float *d_v_ref = nullptr, *d_v_mb = nullptr;
        std::int32_t *d_i_ref = nullptr, *d_i_mb = nullptr;
        std::int32_t *d_st_ref = nullptr, *d_st_mb = nullptr;
        constexpr std::size_t kScratchBytes = 4u * 1024u * 1024u;
        HIP_OK(hipMalloc(&d_logits, h_logits.size() * sizeof(float)));
        HIP_OK(hipMalloc(&d_scratch, kScratchBytes));
        HIP_OK(hipMalloc(&d_v_ref, kRows * 2u * sizeof(float)));
        HIP_OK(hipMalloc(&d_v_mb, kRows * 2u * sizeof(float)));
        HIP_OK(hipMalloc(&d_i_ref, kRows * 2u * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&d_i_mb, kRows * 2u * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&d_st_ref, kRows * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&d_st_mb, kRows * sizeof(std::int32_t)));
        HIP_OK(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));

        HIP_OK(launch_top2_f32(d_logits, d_v_ref, d_i_ref, kRows, kV, 0u, stream, d_scratch, 1u));
        HIP_OK(launch_top2_f32(d_logits, d_v_mb, d_i_mb, kRows, kV, 0u, stream, d_scratch, kScratchBytes, true));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> vr(kRows * 2u), vm(kRows * 2u);
        std::vector<std::int32_t> ir(kRows * 2u), im(kRows * 2u);
        HIP_OK(hipMemcpy(vr.data(), d_v_ref, vr.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(vm.data(), d_v_mb, vm.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(ir.data(), d_i_ref, ir.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(im.data(), d_i_mb, im.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        ctx.check(vr == vm && ir == im && ir[0] == 100 && ir[1] == 90000,
                  "multi-block top2_f32 bit-exact + tie-break parity");

        HIP_OK(launch_row_max_validate_f32(d_logits, d_v_ref, d_st_ref, kRows, kV, stream));
        HIP_OK(launch_row_max_validate_f32(d_logits, d_v_mb, d_st_mb, kRows, kV, stream, d_scratch, kScratchBytes));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> mr(kRows), mm(kRows);
        std::vector<std::int32_t> sr(kRows), sm(kRows);
        HIP_OK(hipMemcpy(mr.data(), d_v_ref, mr.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(mm.data(), d_v_mb, mm.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(sr.data(), d_st_ref, sr.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(sm.data(), d_st_mb, sm.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        ctx.check(mr == mm && sr == sm, "multi-block row_max_validate_f32 bit-exact parity");

        GumbelCoupledBatchParams gp{};
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            gp.lmax[r] = mr[r];
            gp.temperature[r] = 1.0f;
            gp.min_delta[r] = std::log(0.005f);
            gp.seed[r] = 42u + r;
            gp.sample_index[r] = 7u + r;
        }
        HIP_OK(launch_gumbel_coupled_sample_f32(d_logits, d_v_ref, d_i_ref, kRows, kV, 0u, gp, stream));
        HIP_OK(launch_gumbel_coupled_sample_f32(d_logits, d_v_mb, d_i_mb, kRows, kV, 0u, gp, stream, d_scratch, kScratchBytes));
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> gvr(kRows), gvm(kRows);
        std::vector<std::int32_t> gir(kRows), gim(kRows);
        HIP_OK(hipMemcpy(gvr.data(), d_v_ref, gvr.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(gvm.data(), d_v_mb, gvm.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(gir.data(), d_i_ref, gir.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(gim.data(), d_i_mb, gim.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        ctx.check(gvr == gvm && gir == gim, "multi-block gumbel_coupled_sample_f32 bit-exact parity");

        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        const float inf_val = std::numeric_limits<float>::infinity();
        HIP_OK(hipMemcpy(d_logits + 6u * kV + 12345u, &nan_val, sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_logits + 7u * kV + 54321u, &inf_val, sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(launch_top2_f32(d_logits, d_v_mb, d_i_mb, kRows, kV, 0u, stream, d_scratch, kScratchBytes, true));
        HIP_OK(launch_row_max_validate_f32(d_logits, d_v_ref, d_st_mb, kRows, kV, stream, d_scratch, kScratchBytes));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(vm.data(), d_v_mb, vm.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(sm.data(), d_st_mb, sm.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        ctx.check(std::isnan(vm[6u * 2u]) && std::isnan(vm[7u * 2u]) && std::isfinite(vm[0]) &&
                      sm[6] == -1 && sm[7] == -1 && sm[0] == 1,
                  "multi-block NaN/+Inf detection in top2_f32 and row_max_validate_f32");

        (void)hipFree(d_logits); (void)hipFree(d_scratch);
        (void)hipFree(d_v_ref); (void)hipFree(d_v_mb);
        (void)hipFree(d_i_ref); (void)hipFree(d_i_mb);
        (void)hipFree(d_st_ref); (void)hipFree(d_st_mb);
    }

    if (run_bench) {
        constexpr std::uint32_t kV = 131072u;
        constexpr std::uint32_t kK = 3072u;
        constexpr std::uint32_t kMaxR = 64u;
        bf16_t* d_h = nullptr;
        std::int8_t* d_codes = nullptr;
        shelf::fp16_t* d_scales = nullptr;
        float* d_scratch = nullptr;
        float* d_gv = nullptr;
        std::int32_t* d_gi = nullptr;
        const std::size_t scratch_floats = 1024u * 1024u;
        HIP_OK(hipMalloc(&d_h, static_cast<std::size_t>(kMaxR) * kK * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_codes, static_cast<std::size_t>(kV) * kK));
        HIP_OK(hipMalloc(&d_scales, static_cast<std::size_t>(kV) * (kK / 32u) * sizeof(shelf::fp16_t)));
        HIP_OK(hipMalloc(&d_scratch, scratch_floats * sizeof(float)));
        HIP_OK(hipMalloc(&d_gv, kMaxR * 2u * sizeof(float)));
        HIP_OK(hipMalloc(&d_gi, kMaxR * 2u * sizeof(std::int32_t)));
        HIP_OK(hipMemset(d_h, 0, static_cast<std::size_t>(kMaxR) * kK * sizeof(bf16_t)));
        HIP_OK(hipMemset(d_codes, 1, static_cast<std::size_t>(kV) * kK));
        HIP_OK(hipMemset(d_scales, 0x3c, static_cast<std::size_t>(kV) * (kK / 32u) * sizeof(shelf::fp16_t)));

        DeviceMatrix out_w{};
        out_w.format = MatrixStorageFormat::Int8W32;
        out_w.rows = kV;
        out_w.cols = kK;
        out_w.int8_codes = d_codes;
        out_w.int8_scales = d_scales;

        for (std::uint32_t rows : {1u, 4u, 8u, 16u, 24u, 32u, 48u, 64u}) {
            const double us = measure_us(stream, 3, 10, [&]() {
                return launch_lm_head_fused_top2(
                    out_w, d_h, d_scratch, scratch_floats, d_gv, d_gi, rows, 0u, true, stream);
            });
            std::printf("[BENCH] Int8W32 fused lm_head [131072x3072] rows=%2u: %.1f us (%.3f ms)\n",
                        rows, us, us / 1000.0);
        }
        (void)hipFree(d_h); (void)hipFree(d_codes); (void)hipFree(d_scales);
        (void)hipFree(d_scratch); (void)hipFree(d_gv); (void)hipFree(d_gi);
    }
    return 0;
}

int test_dsa_scores_wmma_parity(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    constexpr std::uint32_t kMaxRows = 64u;
    constexpr std::uint32_t kHeads = 4u;
    constexpr std::uint32_t kHeadDim = 128u;
    constexpr std::uint32_t kL = 512u;
    constexpr std::uint32_t kSlots = 4u;
    constexpr std::uint32_t kPageSize = 16u;
    constexpr std::uint32_t kPagesPerSlot = kL / kPageSize;
    constexpr std::uint32_t kTotalPages = kSlots * kPagesPerSlot;
    constexpr std::uint32_t kTotalTokens = kTotalPages * kPageSize;

    bf16_t* d_q = nullptr;
    bf16_t* d_w = nullptr;
    bf16_t* d_k_bf16 = nullptr;
    std::uint8_t* d_k_fp8 = nullptr;
    float* d_k_scales = nullptr;
    std::uint8_t* d_q_fp8 = nullptr;
    float* d_q_wscale = nullptr;
    float* d_scores = nullptr;
    std::int32_t* d_pt = nullptr;
    Mistral5StepDescriptor* d_sd = nullptr;
    Mistral5BatchDescriptor* d_bd = nullptr;

    HIP_OK(hipMalloc(&d_q, static_cast<std::size_t>(kMaxRows) * kHeads * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_w, static_cast<std::size_t>(kMaxRows) * kHeads * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_bf16, static_cast<std::size_t>(kTotalTokens) * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_fp8, static_cast<std::size_t>(kTotalTokens) * kHeadDim * sizeof(std::uint8_t)));
    HIP_OK(hipMalloc(&d_k_scales, static_cast<std::size_t>(kTotalTokens) * sizeof(float)));
    HIP_OK(hipMalloc(&d_q_fp8, static_cast<std::size_t>(kMaxRows) * kHeads * kHeadDim * sizeof(std::uint8_t)));
    HIP_OK(hipMalloc(&d_q_wscale, static_cast<std::size_t>(kMaxRows) * kHeads * sizeof(float)));
    HIP_OK(hipMalloc(&d_scores, static_cast<std::size_t>(kMaxRows) * kL * sizeof(float)));
    HIP_OK(hipMalloc(&d_pt, static_cast<std::size_t>(kTotalPages) * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_sd, sizeof(Mistral5StepDescriptor)));
    HIP_OK(hipMalloc(&d_bd, sizeof(Mistral5BatchDescriptor)));

    std::uint32_t rng = 0x2026a712u;
    std::vector<bf16_t> h_q(static_cast<std::size_t>(kMaxRows) * kHeads * kHeadDim);
    std::vector<bf16_t> h_w(static_cast<std::size_t>(kMaxRows) * kHeads);
    std::vector<bf16_t> h_k(static_cast<std::size_t>(kTotalTokens) * kHeadDim);
    for (auto& v : h_q) v = f32_to_bf16(rand_f32(rng, -1.5f, 1.5f));
    for (auto& v : h_w) v = f32_to_bf16(rand_f32(rng, 0.25f, 2.0f));
    for (auto& v : h_k) v = f32_to_bf16(rand_f32(rng, -1.5f, 1.5f));

    std::vector<std::int32_t> h_pt(kTotalPages);
    for (std::uint32_t i = 0u; i < kTotalPages; ++i) {
        h_pt[i] = static_cast<std::int32_t>((i * 19u + 7u) % kTotalPages);
    }

    HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_k_bf16, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
    HIP_OK(launch_dsa_k_write_fp8(d_k_bf16, d_k_fp8, d_k_scales, 0u, kTotalTokens, kHeadDim, stream));
    HIP_OK(hipStreamSynchronize(stream));

    std::vector<std::uint8_t> h_k_fp8(static_cast<std::size_t>(kTotalTokens) * kHeadDim);
    std::vector<float> h_k_scales(kTotalTokens);
    HIP_OK(hipMemcpy(h_k_fp8.data(), d_k_fp8, h_k_fp8.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_k_scales.data(), d_k_scales, h_k_scales.size() * sizeof(float), hipMemcpyDeviceToHost));

    auto decode_e4m3fn = [](std::uint8_t code) -> float {
        const std::uint32_t sign = (code & 0x80u) ? 0x80000000u : 0u;
        const std::uint32_t exp4 = (code >> 3u) & 0xfu;
        const std::uint32_t mant3 = code & 0x7u;
        if (exp4 == 15u && mant3 == 7u) {
            const std::uint32_t bits = sign | 0x7fc00000u;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        }
        if (exp4 == 0u) {
            const float val = static_cast<float>(mant3) * (1.0f / 512.0f);
            return sign != 0u ? -val : val;
        }
        const std::uint32_t bits = sign | ((exp4 + 120u) << 23u) | (mant3 << 20u);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };

    const float wscale = 1.0f / std::sqrt(static_cast<float>(kHeads * kHeadDim));
    auto cpu_score = [&](std::uint32_t r, std::uint32_t pslot) -> float {
        float tot = 0.0f;
        for (std::uint32_t h = 0u; h < kHeads; ++h) {
            float dot = 0.0f;
            for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                dot += bf16_to_f32(h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + d]) *
                       bf16_to_f32(h_k[static_cast<std::size_t>(pslot) * kHeadDim + d]);
            }
            if (dot > 0.0f) {
                tot += dot * bf16_to_f32(h_w[static_cast<std::size_t>(r) * kHeads + h]) * wscale;
            }
        }
        return tot;
    };
    auto cpu_score_fp8k = [&](std::uint32_t r, std::uint32_t pslot) -> float {
        const float ksc = h_k_scales[pslot];
        float tot = 0.0f;
        for (std::uint32_t h = 0u; h < kHeads; ++h) {
            float dot = 0.0f;
            for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                dot += bf16_to_f32(h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + d]) *
                       (decode_e4m3fn(h_k_fp8[static_cast<std::size_t>(pslot) * kHeadDim + d]) * ksc);
            }
            if (dot > 0.0f) {
                tot += dot * bf16_to_f32(h_w[static_cast<std::size_t>(r) * kHeads + h]) * wscale;
            }
        }
        return tot;
    };

    for (const bool fp8 : {false, true}) {
        for (const std::uint32_t rows : {1u, 3u, 4u, 5u, 15u, 16u, 17u, 24u, 31u, 32u, 33u, 64u}) {
            const std::uint32_t base_pos = kL - rows;
            if (fp8) HIP_OK(hipMemsetAsync(d_q_wscale, 0xff, h_w.size() * sizeof(float), stream));
            HIP_OK(launch_dsa_scores(
                d_q, d_w,
                fp8 ? d_k_fp8 : nullptr, fp8 ? d_k_scales : nullptr, fp8 ? nullptr : d_k_bf16,
                fp8, d_scores, base_pos, rows, kL, kL, kHeads, kHeadDim, stream,
                0u, 1u, kPageSize, nullptr, nullptr, 0u, nullptr, 0u, 0u,
                fp8 ? d_q_fp8 : nullptr, fp8 ? d_q_wscale : nullptr));
            HIP_OK(hipStreamSynchronize(stream));
            std::vector<float> got(static_cast<std::size_t>(rows) * kL);
            HIP_OK(hipMemcpy(got.data(), d_scores, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            if (fp8) {
                std::vector<float> scales(h_w.size());
                HIP_OK(hipMemcpy(scales.data(), d_q_wscale, scales.size() * sizeof(float), hipMemcpyDeviceToHost));
                bool ok = true;
                for (std::size_t i = 0; i < scales.size(); ++i) {
                    ok &= rows >= 16u && i < rows * kHeads ? std::isfinite(scales[i]) : std::isnan(scales[i]);
                }
                ctx.check(ok, "FP8 索引のクエリ量子化と作業領域の境界 rows=" + std::to_string(rows));
            }
            std::vector<float> ref_valid, ref_fp8k_valid, got_valid;
            bool mask_ok = true;
            for (std::uint32_t r = 0u; r < rows; ++r) {
                const std::uint32_t qp = base_pos + r;
                for (std::uint32_t j = 0u; j < kL; ++j) {
                    const float g = got[static_cast<std::size_t>(r) * kL + j];
                    if (j > qp) {
                        if (!(g < -1e30f)) mask_ok = false;
                    } else {
                        ref_valid.push_back(cpu_score(r, j));
                        if (fp8 && rows < 16u) ref_fp8k_valid.push_back(cpu_score_fp8k(r, j));
                        got_valid.push_back(g);
                    }
                }
            }
            const auto m = compare_vectors(ref_valid, got_valid);
            const double cos_min = fp8 ? 0.992 : 0.99995;
            ctx.check(mask_ok && m.cos_sim > cos_min,
                      "DSA WMMA scores parity fp8=" + std::to_string(fp8) +
                          " rows=" + std::to_string(rows) + " cos=" + std::to_string(m.cos_sim));
            if (fp8 && rows < 16u) {
                const auto mf = compare_vectors(ref_fp8k_valid, got_valid);
                ctx.check(mf.max_abs < 1e-4 && mf.cos_sim > 0.999999,
                          "DSA FP8 small_kernel BF16-Q exact-K parity rows=" + std::to_string(rows) +
                              " max_abs=" + std::to_string(mf.max_abs) + " cos=" + std::to_string(mf.cos_sim));
            }
        }

        // オフセット付きのステップと短い端数行では、有効長の先を更新しない。
        Mistral5StepDescriptor sd{};
        sd.base_pos = 9u;
        sd.dcp_owned_tokens = 13u;
        HIP_OK(hipMemcpy(d_sd, &sd, sizeof(sd), hipMemcpyHostToDevice));
        HIP_OK(hipMemsetAsync(d_scores, 0xff, 3u * 15u * sizeof(float), stream));
        HIP_OK(launch_dsa_scores(d_q, d_w, d_k_fp8, d_k_scales, d_k_bf16, fp8, d_scores,
            0u, 3u, 13u, 15u, kHeads, kHeadDim, stream, 0u, 1u, kPageSize, d_sd, nullptr, 1u));
        HIP_OK(hipStreamSynchronize(stream));
        float short_scores[45];
        HIP_OK(hipMemcpy(short_scores, d_scores, sizeof(short_scores), hipMemcpyDeviceToHost));
        bool short_ok = true;
        for (std::uint32_t r = 0; r < 3u; ++r) {
            for (std::uint32_t j = 0; j < 15u; ++j) {
                const float x = short_scores[r * 15u + j];
                short_ok &= j >= 13u ? std::isnan(x) : j > 10u + r ? x < -1e30f : std::isfinite(x) && x >= 0.0f;
            }
        }
        ctx.check(short_ok, "ステップの行オフセットと端数のマスク");
        Mistral5BatchDescriptor bd{};
        const std::uint32_t b_rows = 12u;
        const std::uint32_t b_slots[12] = {0u, 0u, 0u, 0u, 1u, 1u, 2u, 0xffffffffu, 3u, 2u, 1u, 0u};
        const std::uint32_t b_pos[12] = {300u, 301u, 302u, 303u, 200u, 201u, 180u, 0u, 450u, 250u, 120u, 400u};
        for (std::uint32_t r = 0u; r < b_rows; ++r) {
            bd.row_slot[r] = b_slots[r];
            bd.row_pos[r] = b_pos[r];
        }
        HIP_OK(hipMemcpy(d_bd, &bd, sizeof(bd), hipMemcpyHostToDevice));

        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemsetAsync(d_scores, 0xff, b_rows * kL * sizeof(float), stream));
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        const hipError_t cerr = launch_dsa_scores(
            d_q, d_w,
            fp8 ? d_k_fp8 : nullptr, fp8 ? d_k_scales : nullptr, fp8 ? nullptr : d_k_bf16,
            fp8, d_scores, 0u, b_rows, kL, kL, kHeads, kHeadDim, stream,
            0u, 1u, kPageSize, nullptr, d_bd, 0u, d_pt, kPagesPerSlot, 0u,
            fp8 ? d_q_fp8 : nullptr, fp8 ? d_q_wscale : nullptr, kSlots, kTotalPages);
        hipGraph_t graph = nullptr;
        HIP_OK(hipStreamEndCapture(stream, &graph));
        ctx.check(cerr == hipSuccess && graph != nullptr,
                  "DSA WMMA batch_desc paged HIP Graph capture fp8=" + std::to_string(fp8));
        hipGraphExec_t exec = nullptr;
        HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 4; ++replay) HIP_OK(hipGraphLaunch(exec, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipGraphDestroy(graph));

        std::vector<float> got(static_cast<std::size_t>(b_rows) * kL);
        HIP_OK(hipMemcpy(got.data(), d_scores, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> ref_valid, ref_fp8k_valid, got_valid;
        for (std::uint32_t r = 0u; r < b_rows; ++r) {
            if (b_slots[r] == 0xffffffffu) {
                ctx.check(std::all_of(got.begin() + r * kL, got.begin() + (r + 1u) * kL,
                                     [](float x) { return std::isnan(x); }), "パディング行は書き換えない");
                continue;
            }
            for (std::uint32_t j = 0u; j <= b_pos[r]; ++j) {
                const std::uint32_t lpage = j / kPageSize;
                const std::uint32_t off = j - lpage * kPageSize;
                const std::uint32_t ppage = static_cast<std::uint32_t>(h_pt[b_slots[r] * kPagesPerSlot + lpage]);
                ref_valid.push_back(cpu_score(r, ppage * kPageSize + off));
                if (fp8) ref_fp8k_valid.push_back(cpu_score_fp8k(r, ppage * kPageSize + off));
                got_valid.push_back(got[static_cast<std::size_t>(r) * kL + j]);
            }
        }
        const auto m = compare_vectors(ref_valid, got_valid);
        const double cos_min = fp8 ? 0.992 : 0.99995;
        ctx.check(m.cos_sim > cos_min,
                  "DSA WMMA batch_desc paged ragged+MTP4 parity fp8=" + std::to_string(fp8) +
                      " cos=" + std::to_string(m.cos_sim));
        if (fp8) {
            const auto mf = compare_vectors(ref_fp8k_valid, got_valid);
            ctx.check(mf.max_abs < 1e-4 && mf.cos_sim > 0.999999,
                      "DSA FP8 batch_desc BF16-Q exact-K parity max_abs=" + std::to_string(mf.max_abs) +
                          " cos=" + std::to_string(mf.cos_sim));
        }

        if (fp8) {
            const float scales[] = {NAN, -INFINITY, INFINITY, -1.0f, 0x1p-149f};
            HIP_OK(hipMemcpy(d_k_scales, scales, sizeof(scales), hipMemcpyHostToDevice));
            HIP_OK(launch_dsa_scores(d_q, d_w, d_k_fp8, d_k_scales, nullptr, true, d_scores,
                4u, 1u, 5u, 5u, kHeads, kHeadDim, stream));
            HIP_OK(hipStreamSynchronize(stream));
            HIP_OK(hipMemcpy(got.data(), d_scores, sizeof(scales), hipMemcpyDeviceToHost));
            ctx.check(std::all_of(got.begin(), got.begin() + 4, [](float x) { return x == 0.0f; }) &&
                      std::isfinite(got[4]), "非有限・負・非正規化スケールの扱い");
        }
        const std::int32_t bad_pages[] = {-1, static_cast<std::int32_t>(kTotalPages)};
        HIP_OK(hipMemcpy(d_pt, bad_pages, sizeof(bad_pages), hipMemcpyHostToDevice));
        bd.row_slot[0] = 0u;
        bd.row_slot[1] = kSlots;
        bd.row_pos[0] = bd.row_pos[1] = kL + 17u;
        HIP_OK(hipMemcpy(d_bd, &bd, sizeof(bd), hipMemcpyHostToDevice));
        HIP_OK(hipMemsetAsync(d_scores, 0, 3u * 35u * sizeof(float), stream));
        HIP_OK(launch_dsa_scores(d_q, d_w, d_k_fp8, d_k_scales, d_k_bf16, fp8, d_scores,
            0u, 2u, 35u, 35u, kHeads, kHeadDim, stream, 0u, 1u, kPageSize,
            nullptr, d_bd, 0u, d_pt, 2u, 0u, nullptr, nullptr, kSlots, kTotalPages));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(got.data(), d_scores, 105u * sizeof(float), hipMemcpyDeviceToHost));
        ctx.check(std::all_of(got.begin(), got.begin() + 70, [](float x) { return x < -1e30f; }) &&
                  std::all_of(got.begin() + 70, got.begin() + 105, [](float x) { return x == 0.0f; }),
                  "未割り当て・範囲外ページと行幅超過の防止");
        HIP_OK(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
    }

    {
        constexpr std::uint32_t n = 256u;
        std::vector<std::uint8_t> codes((n + 1u) * kHeadDim);
        std::vector<float> scales(n + 1u, 1.0f), scores(2u * (n + 1u));
        std::vector<bf16_t> q(2u * kHeads * kHeadDim, f32_to_bf16(0.0f));
        std::vector<bf16_t> w(2u * kHeads, f32_to_bf16(1.0f));
        for (std::uint32_t i = 0; i < n; ++i) {
            codes[i * kHeadDim + i % kHeadDim] = static_cast<std::uint8_t>(i);
        }
        for (std::uint32_t d = 0; d < kHeadDim; ++d) {
            q[d] = f32_to_bf16(1.0f);
            q[kHeads * kHeadDim + d] = f32_to_bf16(-1.0f);
        }
        HIP_OK(hipMemcpy(d_q, q.data(), q.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_w, w.data(), w.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_k_fp8, codes.data(), codes.size(), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_k_scales, scales.data(), scales.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(launch_dsa_scores(d_q, d_w, d_k_fp8, d_k_scales, nullptr, true, d_scores,
            n - 1u, 2u, n + 1u, n + 1u, kHeads, kHeadDim, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(scores.data(), d_scores, scores.size() * sizeof(float), hipMemcpyDeviceToHost));
        bool exact = true;
        for (std::uint32_t i = 0; i < n; ++i) {
            const float x = decode_e4m3fn(static_cast<std::uint8_t>(i));
            exact &= scores[i] == (x > 0.0f ? x * wscale : 0.0f);
            exact &= scores[n + 1u + i] == (x < 0.0f ? -x * wscale : 0.0f);
        }
        ctx.check(exact, "FP8 E4M3FN 全符号の BF16 展開と正負のスコア");
        HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    }

    if (run_bench) {
        constexpr std::uint32_t kBenchMaxL = 49152u;
        std::uint8_t* db_k_fp8 = nullptr;
        float* db_k_scales = nullptr;
        float* db_scores = nullptr;
        HIP_OK(hipMalloc(&db_k_fp8, static_cast<std::size_t>(kBenchMaxL) * kHeadDim));
        HIP_OK(hipMalloc(&db_k_scales, static_cast<std::size_t>(kBenchMaxL) * sizeof(float)));
        HIP_OK(hipMalloc(&db_scores, 8u * static_cast<std::size_t>(kBenchMaxL) * sizeof(float)));
        HIP_OK(hipMemsetAsync(db_k_fp8, 0x38, static_cast<std::size_t>(kBenchMaxL) * kHeadDim, stream));
        std::vector<float> ones(kBenchMaxL, 1.0f);
        HIP_OK(hipMemcpyAsync(db_k_scales, ones.data(), ones.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_OK(hipStreamSynchronize(stream));
        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        HIP_OK(hipEventCreate(&ev0));
        HIP_OK(hipEventCreate(&ev1));
        for (const std::uint32_t L : {8192u, 16384u, 49152u}) {
            for (const std::uint32_t rows : {1u, 4u}) {
                for (int it = 0; it < 10; ++it) {
                    HIP_OK(launch_dsa_scores(
                        d_q, d_w, db_k_fp8, db_k_scales, nullptr, true, db_scores,
                        L - rows, rows, L, L, kHeads, kHeadDim, stream));
                }
                HIP_OK(hipEventRecord(ev0, stream));
                for (int it = 0; it < 50; ++it) {
                    HIP_OK(launch_dsa_scores(
                        d_q, d_w, db_k_fp8, db_k_scales, nullptr, true, db_scores,
                        L - rows, rows, L, L, kHeads, kHeadDim, stream));
                }
                HIP_OK(hipEventRecord(ev1, stream));
                HIP_OK(hipEventSynchronize(ev1));
                float ms = 0.0f;
                HIP_OK(hipEventElapsedTime(&ms, ev0, ev1));
                const double us = (static_cast<double>(ms) * 1000.0) / 50.0;
                const double gbps = (static_cast<double>(L) * 132.0) / (us * 1e3);
                std::printf("BENCH dsa_score_fp8_small rows=%u L=%u: %.2f us (eff_K_bw=%.1f GB/s)\n",
                            rows, L, us, gbps);
            }
        }
        HIP_OK(hipEventDestroy(ev0));
        HIP_OK(hipEventDestroy(ev1));
        (void)hipFree(db_k_fp8);
        (void)hipFree(db_k_scales);
        (void)hipFree(db_scores);
    }

    (void)hipFree(d_q);
    (void)hipFree(d_w);
    (void)hipFree(d_k_bf16);
    (void)hipFree(d_k_fp8);
    (void)hipFree(d_k_scales);
    (void)hipFree(d_q_fp8);
    (void)hipFree(d_q_wscale);
    (void)hipFree(d_scores);
    (void)hipFree(d_pt);
    (void)hipFree(d_sd);
    (void)hipFree(d_bd);
    return 0;
}

}  // namespace

int test_midbatch_bf16(TestCtx& ctx, hipStream_t stream) {
    constexpr unsigned n = 512, k = 768;
    std::vector<bf16_t> x(64 * k), w(n * k);
    std::uint32_t seed = 1543;
    for (auto& a : x) a = f32_to_bf16(rand_f32(seed, -0.1f, 0.1f));
    for (auto& a : w) a = f32_to_bf16(rand_f32(seed, -0.1f, 0.1f));
    DeviceMatrix mat{};
    mat.rows = n;
    mat.cols = k;
    RankWorkspace ws{};
    bf16_t* dx = nullptr;
    void* dy = nullptr;
    HIP_OK(hipMalloc(&mat.data, w.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&dx, x.size() * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&dy, 64 * n * sizeof(float)));
    HIP_OK(hipMemcpy(mat.data, w.data(), w.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dx, x.data(), x.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
    for (unsigned m : {4u, 7u, 8u, 9u, 16u, 17u, 24u, 27u, 28u, 30u, 32u, 33u, 36u, 39u, 40u, 42u, 44u, 48u, 49u, 64u}) {
        for (bool fp32 : {false, true}) {
            std::vector<float> f(m * n);
            std::vector<bf16_t> b(m * n);
            HIP_OK(launch_linear_matrix(mat, dx, dy, fp32, m, ws, stream, true));
            HIP_OK(hipStreamSynchronize(stream));
            if (fp32) {
                HIP_OK(hipMemcpy(f.data(), dy, f.size() * sizeof(float), hipMemcpyDeviceToHost));
            } else {
                HIP_OK(hipMemcpy(b.data(), dy, b.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            }
            bool ok = true;
            for (unsigned row = 0; row < m; ++row) {
                for (unsigned col : {0u, 15u, 16u, 255u, n - 1}) {
                    double expected = 0;
                    for (unsigned i = 0; i < k; ++i)
                        expected += bf16_to_f32(x[row * k + i]) * bf16_to_f32(w[col * k + i]);
                    const auto index = row * n + col;
                    const float got = fp32 ? f[index] : bf16_to_f32(b[index]);
                    ok &= std::abs(got - expected) <= 2e-6 + (fp32 ? 0.0 : 0.004 * std::abs(expected));
                }
            }
            ctx.check(ok, "バッチ BF16 線形層の端数行と境界列 M=" + std::to_string(m));
        }
    }
    HIP_OK(hipFree(dy));
    HIP_OK(hipFree(dx));
    HIP_OK(hipFree(mat.data));
    return 0;
}

int test_exl3_moe_wmma_p2p(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    std::uint32_t rng = 0xA717CAFEu;
    auto make_fp16_vec = [&](std::size_t n, float lo, float hi) {
        std::vector<std::uint16_t> out(n);
        for (std::size_t i = 0u; i < n; ++i) {
            const __half h = __float2half(rand_f32(rng, lo, hi));
            std::uint16_t bits = 0u;
            std::memcpy(&bits, &h, sizeof(bits));
            out[i] = bits;
        }
        return out;
    };

    {
        constexpr std::uint32_t kE = 16u;
        constexpr std::uint32_t kTopk = 4u;
        constexpr std::uint32_t kLD = 256u;
        constexpr std::uint32_t kFE = 2048u;
        constexpr std::uint32_t kMaxRows = 16u;
        constexpr float kClamp = 16.0f;

        const std::size_t w1_u16 = static_cast<std::size_t>(kLD / 16u) * (kFE / 16u) * (8u * 6u);
        const std::size_t w2_u16 = static_cast<std::size_t>(kFE / 16u) * (kLD / 16u) * (8u * 7u);
        std::vector<std::uint16_t> h_w1_t(kE * w1_u16), h_w2_t(kE * w2_u16);
        for (auto& v : h_w1_t) v = static_cast<std::uint16_t>(xorshift32(rng));
        for (auto& v : h_w2_t) v = static_cast<std::uint16_t>(xorshift32(rng));
        auto h_w1_suh = make_fp16_vec(kE * kLD, 0.5f, 1.5f);
        auto h_w1_svh = make_fp16_vec(kE * kFE, 0.02f, 0.06f);
        auto h_w2_suh = make_fp16_vec(kE * kFE, 0.5f, 1.5f);
        auto h_w2_svh = make_fp16_vec(kE * kLD, 0.02f, 0.06f);

        std::vector<bf16_t> h_in(kMaxRows * kLD);
        for (auto& v : h_in) v = f32_to_bf16(rand_f32(rng, -1.2f, 1.2f));
        std::vector<std::int32_t> h_ids(kMaxRows * kTopk);
        std::vector<float> h_w(kMaxRows * kTopk);
        for (std::uint32_t r = 0u; r < kMaxRows; ++r) {
            h_ids[r * kTopk + 0u] = static_cast<std::int32_t>(r % 3u);
            h_ids[r * kTopk + 1u] = static_cast<std::int32_t>(3u + (r % 5u));
            h_ids[r * kTopk + 2u] = static_cast<std::int32_t>(8u + (r % 4u));
            h_ids[r * kTopk + 3u] = static_cast<std::int32_t>(12u + (r % 4u));
            for (std::uint32_t k = 0u; k < kTopk; ++k) {
                h_w[r * kTopk + k] = 0.25f + 0.1f * static_cast<float>(k);
            }
        }

        Exl3DeviceExpertPlane w1{}, w2{};
        w1.num_experts = kE; w1.out_features = kFE; w1.in_features = kLD;
        w1.padded_out = kFE; w1.padded_in = kLD; w1.ka = 3u; w1.half = false;
        w1.trellis_batch_stride_bytes = w1_u16 * sizeof(std::uint16_t);
        w1.suh_batch_stride_bytes = kLD * sizeof(std::uint16_t);
        w1.svh_batch_stride_bytes = kFE * sizeof(std::uint16_t);
        w2.num_experts = kE; w2.out_features = kLD; w2.in_features = kFE;
        w2.padded_out = kLD; w2.padded_in = kFE; w2.ka = 3u; w2.half = true;
        w2.trellis_batch_stride_bytes = w2_u16 * sizeof(std::uint16_t);
        w2.suh_batch_stride_bytes = kFE * sizeof(std::uint16_t);
        w2.svh_batch_stride_bytes = kLD * sizeof(std::uint16_t);

        HIP_OK(hipMalloc(&w1.trellis, h_w1_t.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w1.suh, h_w1_suh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w1.svh, h_w1_svh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w2.trellis, h_w2_t.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w2.suh, h_w2_suh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w2.svh, h_w2_svh.size() * sizeof(std::uint16_t)));
        HIP_OK(hipMemcpy(w1.trellis, h_w1_t.data(), h_w1_t.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(w1.suh, h_w1_suh.data(), h_w1_suh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(w1.svh, h_w1_svh.data(), h_w1_svh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(w2.trellis, h_w2_t.data(), h_w2_t.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(w2.suh, h_w2_suh.data(), h_w2_suh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(w2.svh, h_w2_svh.data(), h_w2_svh.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));

        RankWorkspace ws{};
        ws.max_batch_rows = kMaxRows;
        ws.moe_group_capacity = 128u;
        const std::size_t row_cap = static_cast<std::size_t>(ws.moe_group_capacity) * 16u;
        ws.exl3_moe_max_k = kFE;
        ws.exl3_yprime_floats = 512u * 1024u;
        ws.exl3_decode_ctl_words = 512u;
        HIP_OK(hipMalloc(&ws.moe_group_expert, ws.moe_group_capacity * sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_group_rows, ws.moe_group_capacity * sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_group_count, sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_expert_group_begin, (kE + 1u) * sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_w1_row_index, row_cap * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&ws.moe_token_slot_row, kMaxRows * kTopk * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&ws.exl3_moe_act_codes, row_cap * ws.exl3_moe_max_k));
        HIP_OK(hipMalloc(&ws.exl3_moe_act_scales, row_cap * (ws.exl3_moe_max_k / 128u) * sizeof(float)));
        HIP_OK(hipMalloc(&ws.moe_w1_out, row_cap * kFE * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&ws.moe_w2_out, row_cap * kLD * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&ws.exl3_yprime, ws.exl3_yprime_floats * sizeof(float)));
        HIP_OK(hipMalloc(&ws.exl3_decode_ctl, ws.exl3_decode_ctl_words * sizeof(std::uint32_t)));
        HIP_OK(hipMemsetAsync(ws.exl3_decode_ctl, 0, ws.exl3_decode_ctl_words * sizeof(std::uint32_t), stream));

        bf16_t *d_in = nullptr, *d_ref = nullptr, *d_got = nullptr;
        std::int32_t* d_ids = nullptr;
        float* d_w = nullptr;
        HIP_OK(hipMalloc(&d_in, h_in.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_ref, h_in.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_got, h_in.size() * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&d_w, h_w.size() * sizeof(float)));
        HIP_OK(hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice));

        auto dynamic_w1 = w1;
        auto dynamic_w2 = w2;
        using Rate = shelf::quantization::exl3::RateBlock;
        for (auto* plane : {&dynamic_w1, &dynamic_w2}) {
            std::vector<Rate> rates(kE);
            for (std::uint32_t e = 0; e < kE; ++e) {
                rates[e] = Rate{e * (plane->trellis_batch_stride_bytes / 4u), plane->half ? 7u : 6u};
            }
            HIP_OK(hipMalloc(&plane->expert_rates, rates.size() * sizeof(Rate)));
            HIP_OK(hipMemcpy(plane->expert_rates, rates.data(), rates.size() * sizeof(Rate), hipMemcpyHostToDevice));
        }
        for (std::uint32_t rows = 1u; rows <= kMaxRows; ++rows) {
            HIP_OK(launch_moe_routed_exl3_forward(
                w1, w2, d_in, d_ids, d_w, d_ref, ws, rows, kTopk, kLD, kFE, kClamp, stream));
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            HIP_OK(hipMemsetAsync(d_got, 0, static_cast<std::size_t>(rows) * kLD * sizeof(bf16_t), stream));
            HIP_OK(launch_moe_routed_exl3_mk_forward(
                w1, w2, d_in, d_ids, d_w, d_got, ws, rows, kTopk, kLD, kFE, kClamp, false, stream));
            HIP_OK(hipStreamEndCapture(stream, &graph));
            HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 8; ++rep) HIP_OK(hipGraphLaunch(exec, stream));
            HIP_OK(hipStreamSynchronize(stream));
            HIP_OK(hipGraphExecDestroy(exec));
            HIP_OK(hipGraphDestroy(graph));
            std::vector<bf16_t> r_bf(rows * kLD), g_bf(rows * kLD);
            std::vector<std::uint32_t> ctl(ws.exl3_decode_ctl_words, 77u);
            HIP_OK(hipMemcpy(r_bf.data(), d_ref, r_bf.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(g_bf.data(), d_got, g_bf.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(ctl.data(), ws.exl3_decode_ctl, ctl.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
            std::vector<float> rf(r_bf.size()), gf(g_bf.size());
            for (std::size_t i = 0u; i < rf.size(); ++i) {
                rf[i] = bf16_to_f32(r_bf[i]);
                gf[i] = bf16_to_f32(g_bf[i]);
            }
            const ParityMetrics pm = compare_vectors(rf, gf);
            auto ref_ws = ws;
            ref_ws.exl3_moe_act_codes = nullptr;
            HIP_OK(launch_moe_routed_exl3_mk_forward(
                dynamic_w1, dynamic_w2, d_in, d_ids, d_w, d_ref, ref_ws, rows, kTopk, kLD, kFE, kClamp, false, stream));
            HIP_OK(hipStreamSynchronize(stream));
            HIP_OK(hipMemcpy(r_bf.data(), d_ref, r_bf.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            ctx.check(std::memcmp(r_bf.data(), g_bf.data(), r_bf.size() * sizeof(bf16_t)) == 0,
                      "EXL3 fixed/dynamic rates and rotation rows=" + std::to_string(rows));
            if (rows >= 2u) {
                ref_ws.exl3_decode_ctl = nullptr;
                for (std::uint32_t r = 0; r < rows; ++r) {
                    HIP_OK(launch_moe_routed_exl3_mk_forward(
                        dynamic_w1, dynamic_w2, d_in + r * kLD, d_ids + r * kTopk, d_w + r * kTopk,
                        d_ref + r * kLD, ref_ws, 1u, kTopk, kLD, kFE, kClamp, false, stream));
                }
                HIP_OK(hipStreamSynchronize(stream));
                HIP_OK(hipMemcpy(r_bf.data(), d_ref, r_bf.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
                ctx.check(std::memcmp(r_bf.data(), g_bf.data(), r_bf.size() * sizeof(bf16_t)) == 0,
                          "EXL3 grouped and unsplit single-row rounding rows=" + std::to_string(rows));
            }
            bool ctl_zero = std::all_of(ctl.begin(), ctl.end(), [](std::uint32_t v) { return v == 0u; });
            ctx.check(pm.cos_sim > 0.99999 && pm.max_abs < 0.03 && ctl_zero,
                      "moe exl3 mk parity rows=" + std::to_string(rows) +
                      " cos=" + std::to_string(pm.cos_sim) + " max_abs=" + std::to_string(pm.max_abs) +
                      " ctl_zero=" + std::to_string(ctl_zero));
        }

        HIP_OK(hipMemsetAsync(d_ids, 0, 3u * kTopk * sizeof(std::int32_t), stream));
        for (const auto rows : {2u, 3u}) {
            HIP_OK(launch_moe_routed_exl3_mk_forward(
                w1, w2, d_in, d_ids, d_w, d_got, ws, rows, kTopk, kLD, kFE, kClamp, true, stream));
            HIP_OK(hipStreamSynchronize(stream));
            std::vector<std::uint32_t> sizes(kTopk);
            HIP_OK(hipMemcpy(sizes.data(), ws.moe_group_rows, kTopk * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
            ctx.check(std::all_of(sizes.begin(), sizes.end(), [rows](auto n) { return n == rows; }),
                      "EXL3 repeated expert chunk width rows=" + std::to_string(rows));
        }
        HIP_OK(hipFree(dynamic_w1.expert_rates));
        HIP_OK(hipFree(dynamic_w2.expert_rates));
        (void)hipFree(w1.trellis); (void)hipFree(w1.suh); (void)hipFree(w1.svh);
        (void)hipFree(w2.trellis); (void)hipFree(w2.suh); (void)hipFree(w2.svh);
        (void)hipFree(ws.moe_group_expert); (void)hipFree(ws.moe_group_rows);
        (void)hipFree(ws.moe_group_count); (void)hipFree(ws.moe_expert_group_begin);
        (void)hipFree(ws.moe_w1_row_index); (void)hipFree(ws.moe_token_slot_row);
        (void)hipFree(ws.exl3_moe_act_codes); (void)hipFree(ws.exl3_moe_act_scales);
        (void)hipFree(ws.moe_w1_out); (void)hipFree(ws.moe_w2_out);
        (void)hipFree(ws.exl3_yprime); (void)hipFree(ws.exl3_decode_ctl);
        (void)hipFree(d_in); (void)hipFree(d_ref); (void)hipFree(d_got);
        (void)hipFree(d_ids); (void)hipFree(d_w);
    }

    {
        constexpr std::uint32_t kK = 3072u;
        constexpr std::uint32_t kMaxRows = 32u;
        constexpr std::uint32_t kNs[4] = {512u, 4608u, 2304u, 768u};
        constexpr float kClamp = 16.0f;

        auto make_exl3_mat = [&](std::uint32_t n, std::uint32_t k, std::uint32_t ka, bool half) {
            DeviceMatrix m{};
            m.format = MatrixStorageFormat::Exl3Int8;
            m.rows = n; m.cols = k;
            m.exl3_padded_rows = n; m.exl3_padded_cols = k;
            m.exl3_ka = ka; m.exl3_half = half;
            const std::uint32_t rx2 = 2u * ka + (half ? 1u : 0u);
            const std::size_t u16_cnt = static_cast<std::size_t>(n / 16u) * (k / 16u) * (8u * rx2);
            std::vector<std::uint16_t> ht(u16_cnt);
            for (auto& v : ht) v = static_cast<std::uint16_t>(xorshift32(rng));
            auto hsu = make_fp16_vec(k, 0.5f, 1.5f);
            auto hsv = make_fp16_vec(n, 0.02f, 0.06f);
            (void)hipMalloc(&m.exl3_trellis, ht.size() * sizeof(std::uint16_t));
            (void)hipMalloc(&m.exl3_suh, hsu.size() * sizeof(std::uint16_t));
            (void)hipMalloc(&m.exl3_svh, hsv.size() * sizeof(std::uint16_t));
            (void)hipMemcpy(m.exl3_trellis, ht.data(), ht.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(m.exl3_suh, hsu.data(), hsu.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(m.exl3_svh, hsv.data(), hsv.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice);
            return m;
        };
        auto free_exl3_mat = [](DeviceMatrix& m) {
            (void)hipFree(m.exl3_trellis);
            (void)hipFree(m.exl3_suh);
            (void)hipFree(m.exl3_svh);
        };

        std::array<DeviceMatrix, 4> mats{};
        for (int i = 0; i < 4; ++i) mats[i] = make_exl3_mat(kNs[i], kK, 6u, false);
        DeviceMatrix mat_r4 = make_exl3_mat(512u, kK, 4u, false);

        std::vector<bf16_t> h_in(kMaxRows * kK);
        for (auto& v : h_in) v = f32_to_bf16(rand_f32(rng, -1.0f, 1.0f));
        bf16_t* d_in = nullptr;
        HIP_OK(hipMalloc(&d_in, h_in.size() * sizeof(bf16_t)));
        HIP_OK(hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(bf16_t), hipMemcpyHostToDevice));

        std::array<bf16_t*, 4> d_ref{}, d_got{};
        for (int i = 0; i < 4; ++i) {
            HIP_OK(hipMalloc(&d_ref[i], kMaxRows * kNs[i] * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_got[i], kMaxRows * kNs[i] * sizeof(bf16_t)));
        }

        RankWorkspace ws{};
        ws.max_batch_rows = 128u;
        ws.exl3_max_k = kK;
        ws.exl3_yprime_floats = 1024u * 1024u;
        ws.exl3_decode_ctl_words = 512u;
        const std::size_t act_codes_cap = static_cast<std::size_t>(ws.max_batch_rows) * ws.exl3_max_k;
        const std::size_t act_scales_cap = static_cast<std::size_t>(ws.max_batch_rows) * (ws.exl3_max_k >> 7u);
        HIP_OK(hipMalloc(&ws.exl3_act_codes, act_codes_cap));
        HIP_OK(hipMalloc(&ws.exl3_act_scales, act_scales_cap * sizeof(float)));
        HIP_OK(hipMalloc(&ws.exl3_yprime, ws.exl3_yprime_floats * sizeof(float)));
        HIP_OK(hipMalloc(&ws.exl3_decode_ctl, ws.exl3_decode_ctl_words * sizeof(std::uint32_t)));
        HIP_OK(hipMemsetAsync(ws.exl3_decode_ctl, 0, ws.exl3_decode_ctl_words * sizeof(std::uint32_t), stream));

        for (std::uint32_t rows = 5u; rows <= kMaxRows; ++rows) {
            const std::array<Exl3FusedGroupItem, 4u> items{{
                {&mats[0], d_got[0]}, {&mats[1], d_got[1]}, {&mats[2], d_got[2]}, {&mats[3], d_got[3]}
            }};
            for (int i = 0; i < 4; ++i) {
                HIP_OK(launch_linear_matrix(mats[i], d_in, d_ref[i], false, rows, ws, stream, true));
            }
            HIP_OK(launch_exl3_fused_decode_group(
                items.data(), 4u, d_in, rows, false, 0.0f, stream,
                ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                ws.exl3_act_codes, ws.exl3_act_scales, act_codes_cap, act_scales_cap));
            HIP_OK(hipStreamSynchronize(stream));
            bool ok = true;
            double worst_abs = 0.0;
            for (int i = 0; i < 4; ++i) {
                std::vector<bf16_t> rb(rows * kNs[i]), gb(rows * kNs[i]);
                HIP_OK(hipMemcpy(rb.data(), d_ref[i], rb.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(gb.data(), d_got[i], gb.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
                std::vector<float> rf(rb.size()), gf(gb.size());
                for (std::size_t j = 0u; j < rf.size(); ++j) {
                    rf[j] = bf16_to_f32(rb[j]);
                    gf[j] = bf16_to_f32(gb[j]);
                }
                const ParityMetrics pm = compare_vectors(rf, gf);
                worst_abs = std::max(worst_abs, pm.max_abs);
                ok = ok && std::memcmp(rb.data(), gb.data(), rb.size() * sizeof(bf16_t)) == 0;
            }
            HIP_OK(launch_linear_matrix(mats[0], d_in, d_ref[0], false, rows, ws, stream, true));
            HIP_OK(launch_clamped_relu2_bf16(d_ref[0], d_ref[0], static_cast<std::uint64_t>(rows) * kNs[0], kClamp, stream));
            const Exl3FusedGroupItem single_sq{&mats[0], d_got[0]};
            HIP_OK(launch_exl3_fused_decode_group(
                &single_sq, 1u, d_in, rows, true, kClamp, stream,
                ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                ws.exl3_act_codes, ws.exl3_act_scales, act_codes_cap, act_scales_cap));
            HIP_OK(hipStreamSynchronize(stream));
            std::vector<bf16_t> rb(rows * kNs[0]), gb(rows * kNs[0]);
            HIP_OK(hipMemcpy(rb.data(), d_ref[0], rb.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(gb.data(), d_got[0], gb.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            std::vector<float> rf(rb.size()), gf(gb.size());
            for (std::size_t j = 0u; j < rf.size(); ++j) { rf[j] = bf16_to_f32(rb[j]); gf[j] = bf16_to_f32(gb[j]); }
            const ParityMetrics pm_sq = compare_vectors(rf, gf);

            HIP_OK(launch_linear_matrix(mat_r4, d_in, d_ref[0], false, rows, ws, stream, true));
            const Exl3FusedGroupItem single_r4{&mat_r4, d_got[0]};
            HIP_OK(launch_exl3_fused_decode_group(
                &single_r4, 1u, d_in, rows, false, 0.0f, stream,
                ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                ws.exl3_act_codes, ws.exl3_act_scales, act_codes_cap, act_scales_cap));
            HIP_OK(hipStreamSynchronize(stream));
            HIP_OK(hipMemcpy(rb.data(), d_ref[0], rb.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(gb.data(), d_got[0], gb.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            for (std::size_t j = 0u; j < rf.size(); ++j) { rf[j] = bf16_to_f32(rb[j]); gf[j] = bf16_to_f32(gb[j]); }
            const ParityMetrics pm_r4 = compare_vectors(rf, gf);

            std::vector<std::uint32_t> ctl(ws.exl3_decode_ctl_words, 55u);
            HIP_OK(hipMemcpy(ctl.data(), ws.exl3_decode_ctl, ctl.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
            const bool ctl_zero = std::all_of(ctl.begin(), ctl.end(), [](std::uint32_t v) { return v == 0u; });
            ctx.check(ok && pm_sq.max_abs == 0.0 && pm_r4.max_abs == 0.0 && ctl_zero,
                      "exl3 wmma group parity rows=" + std::to_string(rows) +
                      " worst_abs=" + std::to_string(worst_abs) +
                      " sq_cos=" + std::to_string(pm_sq.cos_sim) +
                      " r4_cos=" + std::to_string(pm_r4.cos_sim) +
                      " ctl_zero=" + std::to_string(ctl_zero));
        }

        const Exl3FusedGroupItem single{&mats[0], d_got[0]};
        for (const std::uint16_t bits : {0x7f80u, 0x7fc1u, 0x0001u}) {
            std::fill(h_in.begin(), h_in.end(), bf16_t{bits});
            HIP_OK(hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(launch_exl3_fused_decode_group(
                &single, 1u, d_in, 5u, true, kClamp, stream,
                ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                ws.exl3_act_codes, ws.exl3_act_scales, act_codes_cap, act_scales_cap));
            HIP_OK(hipStreamSynchronize(stream));
            std::vector<float> scales(5u * (kK >> 7u));
            std::vector<std::int8_t> codes(5u * kK);
            HIP_OK(hipMemcpy(scales.data(), ws.exl3_act_scales, scales.size() * sizeof(float), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(codes.data(), ws.exl3_act_codes, codes.size(), hipMemcpyDeviceToHost));
            ctx.check(std::all_of(scales.begin(), scales.end(), [](float x) { return x == 0.0f; }) &&
                      std::all_of(codes.begin(), codes.end(), [](auto x) { return x == 0; }),
                      "EXL3 invalid activation scale bits=" + std::to_string(bits));
        }
        for (int i = 0; i < 4; ++i) {
            free_exl3_mat(mats[i]);
            (void)hipFree(d_ref[i]);
            (void)hipFree(d_got[i]);
        }
        free_exl3_mat(mat_r4);
        (void)hipFree(d_in);
        (void)hipFree(ws.exl3_act_codes); (void)hipFree(ws.exl3_act_scales);
        (void)hipFree(ws.exl3_yprime); (void)hipFree(ws.exl3_decode_ctl);
    }

    {
        constexpr std::uint32_t kLD = 768u;
        constexpr std::uint32_t kD = 3072u;
        constexpr std::uint32_t kS = 3u;
        constexpr std::uint32_t kTopk = 10u;
        constexpr float kEps = 1e-5f;
        constexpr float kMaxForget = 0.1f;

        for (std::uint32_t rows : {1u, 4u, 8u, 16u, 17u, 32u, 64u}) {
            std::vector<bf16_t> h_w2c(rows * kTopk * kLD);
            std::vector<float> h_tw(rows * kTopk);
            std::vector<bf16_t> h_lnw(kLD), h_sh(rows * kD), h_psh(rows * kD), h_rt(rows * kD);
            std::vector<float> h_rs(rows * kS * kD);
            std::vector<float> h_wl = {0.2f, -0.3f, 0.5f};
            std::vector<float> h_rl = {1.2f, 0.8f, 1.5f};
            std::vector<float> h_r1 = {0.4f, -0.1f, 0.2f};
            std::vector<float> h_r2 = {-0.2f, 0.6f, 0.1f};
            std::vector<bf16_t> h_nw1(kD), h_nw2(kD), h_ma(rows * kD), h_mnw(kD);
            for (auto& v : h_w2c) v = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
            for (auto& v : h_tw) v = rand_f32(rng, 0.1f, 0.9f);
            for (auto& v : h_lnw) v = f32_to_bf16(rand_f32(rng, 0.5f, 1.5f));
            for (auto& v : h_sh) v = f32_to_bf16(rand_f32(rng, -0.4f, 0.4f));
            for (auto& v : h_psh) v = f32_to_bf16(rand_f32(rng, -0.4f, 0.4f));
            for (auto& v : h_rt) v = f32_to_bf16(rand_f32(rng, -0.4f, 0.4f));
            for (auto& v : h_rs) v = rand_f32(rng, -1.0f, 1.0f);
            for (auto& v : h_nw1) v = f32_to_bf16(rand_f32(rng, 0.5f, 1.5f));
            for (auto& v : h_nw2) v = f32_to_bf16(rand_f32(rng, 0.5f, 1.5f));
            for (auto& v : h_ma) v = f32_to_bf16(rand_f32(rng, -0.5f, 0.5f));
            for (auto& v : h_mnw) v = f32_to_bf16(rand_f32(rng, 0.5f, 1.5f));

            bf16_t *d_w2c = nullptr, *d_lacc = nullptr, *d_pl = nullptr, *d_lnw = nullptr, *d_lnout = nullptr;
            bf16_t *d_sh = nullptr, *d_psh = nullptr, *d_push_sh = nullptr, *d_rt = nullptr;
            bf16_t *d_nw1 = nullptr, *d_o1 = nullptr, *d_nw2 = nullptr, *d_o2 = nullptr;
            bf16_t *d_ma = nullptr, *d_mnw = nullptr, *d_mres = nullptr, *d_mnout = nullptr;
            float *d_tw = nullptr, *d_rs = nullptr, *d_wl = nullptr, *d_rl = nullptr, *d_r1 = nullptr, *d_r2 = nullptr;
            std::uint32_t *d_ep = nullptr, *d_fl = nullptr;
            P2pAbort* d_ab = nullptr;

            HIP_OK(hipMalloc(&d_w2c, h_w2c.size() * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_tw, h_tw.size() * sizeof(float)));
            HIP_OK(hipMalloc(&d_lacc, rows * kLD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_pl, rows * kLD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_lnw, kLD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_lnout, rows * kLD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_sh, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_psh, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_push_sh, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_rt, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_rs, h_rs.size() * sizeof(float)));
            HIP_OK(hipMalloc(&d_wl, kS * sizeof(float)));
            HIP_OK(hipMalloc(&d_rl, kS * sizeof(float)));
            HIP_OK(hipMalloc(&d_r1, kS * sizeof(float)));
            HIP_OK(hipMalloc(&d_r2, kS * sizeof(float)));
            HIP_OK(hipMalloc(&d_nw1, kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_o1, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_nw2, kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_o2, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_ma, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_mnw, kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_mres, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_mnout, rows * kD * sizeof(bf16_t)));
            HIP_OK(hipMalloc(&d_ep, 256u * sizeof(std::uint32_t)));
            HIP_OK(hipMalloc(&d_fl, 256u * 4u * sizeof(std::uint32_t)));
            HIP_OK(hipMalloc(&d_ab, sizeof(P2pAbort)));

            HIP_OK(hipMemcpy(d_w2c, h_w2c.data(), h_w2c.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_lnw, h_lnw.data(), h_lnw.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_psh, h_psh.data(), h_psh.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_rt, h_rt.data(), h_rt.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_wl, h_wl.data(), kS * sizeof(float), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_rl, h_rl.data(), kS * sizeof(float), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_r1, h_r1.data(), kS * sizeof(float), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_r2, h_r2.data(), kS * sizeof(float), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_nw1, h_nw1.data(), kD * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_nw2, h_nw2.data(), kD * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_ma, h_ma.data(), h_ma.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_mnw, h_mnw.data(), kD * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemsetAsync(d_ep, 0, 256u * sizeof(std::uint32_t), stream));
            HIP_OK(hipMemsetAsync(d_fl, 0, 256u * 4u * sizeof(std::uint32_t), stream));
            HIP_OK(hipMemsetAsync(d_ab, 0, sizeof(P2pAbort), stream));

            HIP_OK(launch_p2p_fusion_single_gpu_verify(
                d_w2c, d_tw, d_lacc, d_pl, d_lnw, d_lnout,
                d_sh, d_psh, d_push_sh, d_rt,
                d_rs, d_wl, d_rl, kMaxForget,
                d_r1, d_nw1, d_o1, d_r2, d_nw2, d_o2,
                d_ma, d_mnw, d_mres, d_mnout,
                d_ep, d_fl, d_ab,
                rows, kTopk, kLD, kD, kS, kEps, stream));
            HIP_OK(hipStreamSynchronize(stream));

            std::vector<bf16_t> g_lnout(rows * kLD), g_push(rows * kD), g_o1(rows * kD), g_o2(rows * kD);
            std::vector<bf16_t> g_mres(rows * kD), g_mnout(rows * kD);
            std::uint32_t ab_val = 99u;
            HIP_OK(hipMemcpy(g_lnout.data(), d_lnout, g_lnout.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(g_push.data(), d_push_sh, g_push.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(g_o1.data(), d_o1, g_o1.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(g_o2.data(), d_o2, g_o2.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(g_mres.data(), d_mres, g_mres.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(g_mnout.data(), d_mnout, g_mnout.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(&ab_val, d_ab, sizeof(ab_val), hipMemcpyDeviceToHost));

            bool push_exact = true;
            for (std::size_t i = 0u; i < g_push.size(); ++i) {
                if (g_push[i].data != h_sh[i].data) push_exact = false;
            }
            auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
            double max_ln = 0.0, max_o1 = 0.0, max_o2 = 0.0, max_mr = 0.0, max_mn = 0.0;
            for (std::uint32_t r = 0u; r < rows; ++r) {
                std::vector<float> lv(kLD);
                double ss_l = 0.0;
                for (std::uint32_t d = 0u; d < kLD; ++d) {
                    float a = 0.0f;
                    for (std::uint32_t k = 0u; k < kTopk; ++k) {
                        a += h_tw[r * kTopk + k] * bf16_to_f32(h_w2c[(r * kTopk + k) * kLD + d]);
                    }
                    const bf16_t lb = f32_to_bf16(a);
                    const bf16_t sum_b = f32_to_bf16(bf16_to_f32(lb) + bf16_to_f32(lb));
                    lv[d] = bf16_to_f32(sum_b);
                    ss_l += static_cast<double>(lv[d]) * lv[d];
                }
                const float inv_l = 1.0f / std::sqrt(static_cast<float>(ss_l / kLD) + kEps);
                for (std::uint32_t d = 0u; d < kLD; ++d) {
                    const float ref = bf16_to_f32(f32_to_bf16(lv[d] * inv_l * bf16_to_f32(h_lnw[d])));
                    max_ln = std::max(max_ln, std::abs(static_cast<double>(ref - bf16_to_f32(g_lnout[r * kLD + d]))));
                }

                std::vector<float> x1(kD), x2(kD), ms(kD);
                double ss1 = 0.0, ss2 = 0.0, ssm = 0.0;
                for (std::uint32_t d = 0u; d < kD; ++d) {
                    const bf16_t ar = f32_to_bf16(bf16_to_f32(h_sh[r * kD + d]) + bf16_to_f32(h_psh[r * kD + d]));
                    const float u = bf16_to_f32(f32_to_bf16(bf16_to_f32(ar) + bf16_to_f32(h_rt[r * kD + d])));
                    float m1 = 0.0f, m2 = 0.0f;
                    for (std::uint32_t s = 0u; s < kS; ++s) {
                        const float ret = 1.0f - kMaxForget * sig(-h_rl[s]);
                        const float wr = 2.0f * sig(h_wl[s]);
                        const float rv = h_rs[(r * kS + s) * kD + d] * ret + u * wr;
                        m1 += sig(h_r1[s]) * rv;
                        m2 += sig(h_r2[s]) * rv;
                    }
                    x1[d] = bf16_to_f32(f32_to_bf16(m1));
                    x2[d] = bf16_to_f32(f32_to_bf16(m2));
                    ss1 += static_cast<double>(x1[d]) * x1[d];
                    ss2 += static_cast<double>(x2[d]) * x2[d];

                    const bf16_t msum = f32_to_bf16(
                        (bf16_to_f32(h_ma[r * kD + d]) + bf16_to_f32(h_rt[r * kD + d])) + bf16_to_f32(ar));
                    ms[d] = bf16_to_f32(msum);
                    ssm += static_cast<double>(ms[d]) * ms[d];
                    max_mr = std::max(max_mr, std::abs(static_cast<double>(ms[d] - bf16_to_f32(g_mres[r * kD + d]))));
                }
                const float inv1 = 1.0f / std::sqrt(static_cast<float>(ss1 / kD) + kEps);
                const float inv2 = 1.0f / std::sqrt(static_cast<float>(ss2 / kD) + kEps);
                const float invm = 1.0f / std::sqrt(static_cast<float>(ssm / kD) + kEps);
                for (std::uint32_t d = 0u; d < kD; ++d) {
                    const float r1 = bf16_to_f32(f32_to_bf16(x1[d] * inv1 * bf16_to_f32(h_nw1[d])));
                    const float r2 = bf16_to_f32(f32_to_bf16(x2[d] * inv2 * bf16_to_f32(h_nw2[d])));
                    const float rm = bf16_to_f32(f32_to_bf16(ms[d] * invm * bf16_to_f32(h_mnw[d])));
                    max_o1 = std::max(max_o1, std::abs(static_cast<double>(r1 - bf16_to_f32(g_o1[r * kD + d]))));
                    max_o2 = std::max(max_o2, std::abs(static_cast<double>(r2 - bf16_to_f32(g_o2[r * kD + d]))));
                    max_mn = std::max(max_mn, std::abs(static_cast<double>(rm - bf16_to_f32(g_mnout[r * kD + d]))));
                }
            }
            ctx.check(ab_val == 0u && push_exact && max_ln < 0.03 && max_o1 < 0.03 && max_o2 < 0.03 &&
                          max_mr == 0.0 && max_mn < 0.03,
                      "p2p fusion parity rows=" + std::to_string(rows) +
                      " ln=" + std::to_string(max_ln) + " o1=" + std::to_string(max_o1) +
                      " o2=" + std::to_string(max_o2) + " mr=" + std::to_string(max_mr) +
                      " mn=" + std::to_string(max_mn));

            (void)hipFree(d_w2c); (void)hipFree(d_tw); (void)hipFree(d_lacc); (void)hipFree(d_pl);
            (void)hipFree(d_lnw); (void)hipFree(d_lnout); (void)hipFree(d_sh); (void)hipFree(d_psh);
            (void)hipFree(d_push_sh); (void)hipFree(d_rt); (void)hipFree(d_rs); (void)hipFree(d_wl);
            (void)hipFree(d_rl); (void)hipFree(d_r1); (void)hipFree(d_r2); (void)hipFree(d_nw1);
            (void)hipFree(d_o1); (void)hipFree(d_nw2); (void)hipFree(d_o2); (void)hipFree(d_ma);
            (void)hipFree(d_mnw); (void)hipFree(d_mres); (void)hipFree(d_mnout);
            (void)hipFree(d_ep); (void)hipFree(d_fl); (void)hipFree(d_ab);
        }
    }

    if (run_bench) {
        constexpr std::uint32_t kE = 512u, kTopk = 10u, kLD = 768u, kFE = 2048u, kMaxR = 32u;
        const std::size_t w1_u16 = static_cast<std::size_t>(kLD / 16u) * (kFE / 16u) * (8u * 6u);
        const std::size_t w2_u16 = static_cast<std::size_t>(kFE / 16u) * (kLD / 16u) * (8u * 7u);
        Exl3DeviceExpertPlane w1{}, w2{};
        w1.num_experts = kE; w1.out_features = kFE; w1.in_features = kLD;
        w1.padded_out = kFE; w1.padded_in = kLD; w1.ka = 3u; w1.half = false;
        w1.trellis_batch_stride_bytes = w1_u16 * sizeof(std::uint16_t);
        w1.suh_batch_stride_bytes = kLD * sizeof(std::uint16_t);
        w1.svh_batch_stride_bytes = kFE * sizeof(std::uint16_t);
        w2.num_experts = kE; w2.out_features = kLD; w2.in_features = kFE;
        w2.padded_out = kLD; w2.padded_in = kFE; w2.ka = 3u; w2.half = true;
        w2.trellis_batch_stride_bytes = w2_u16 * sizeof(std::uint16_t);
        w2.suh_batch_stride_bytes = kFE * sizeof(std::uint16_t);
        w2.svh_batch_stride_bytes = kLD * sizeof(std::uint16_t);

        HIP_OK(hipMalloc(&w1.trellis, static_cast<std::size_t>(kE) * w1_u16 * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w1.suh, static_cast<std::size_t>(kE) * kLD * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w1.svh, static_cast<std::size_t>(kE) * kFE * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w2.trellis, static_cast<std::size_t>(kE) * w2_u16 * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w2.suh, static_cast<std::size_t>(kE) * kFE * sizeof(std::uint16_t)));
        HIP_OK(hipMalloc(&w2.svh, static_cast<std::size_t>(kE) * kLD * sizeof(std::uint16_t)));
        HIP_OK(hipMemsetAsync(w1.trellis, 0x5A, static_cast<std::size_t>(kE) * w1_u16 * sizeof(std::uint16_t), stream));
        HIP_OK(hipMemsetAsync(w2.trellis, 0xA5, static_cast<std::size_t>(kE) * w2_u16 * sizeof(std::uint16_t), stream));
        HIP_OK(hipMemsetAsync(w1.suh, 0x3C, static_cast<std::size_t>(kE) * kLD * sizeof(std::uint16_t), stream));
        HIP_OK(hipMemsetAsync(w1.svh, 0x3C, static_cast<std::size_t>(kE) * kFE * sizeof(std::uint16_t), stream));
        HIP_OK(hipMemsetAsync(w2.suh, 0x3C, static_cast<std::size_t>(kE) * kFE * sizeof(std::uint16_t), stream));
        HIP_OK(hipMemsetAsync(w2.svh, 0x3C, static_cast<std::size_t>(kE) * kLD * sizeof(std::uint16_t), stream));

        RankWorkspace ws{};
        ws.max_batch_rows = 64u;
        ws.moe_group_capacity = 512u;
        const std::size_t row_cap = static_cast<std::size_t>(ws.moe_group_capacity) * 16u;
        ws.exl3_moe_max_k = kFE;
        ws.exl3_max_k = 6144u;
        ws.exl3_yprime_floats = 1572864u;
        ws.exl3_decode_ctl_words = 512u;
        HIP_OK(hipMalloc(&ws.moe_group_expert, ws.moe_group_capacity * sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_group_rows, ws.moe_group_capacity * sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_group_count, sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_expert_group_begin, (kE + 1u) * sizeof(std::uint32_t)));
        HIP_OK(hipMalloc(&ws.moe_w1_row_index, row_cap * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&ws.moe_token_slot_row, kMaxR * kTopk * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&ws.exl3_moe_act_codes, row_cap * ws.exl3_moe_max_k));
        HIP_OK(hipMalloc(&ws.exl3_moe_act_scales, row_cap * (ws.exl3_moe_max_k / 128u) * sizeof(float)));
        HIP_OK(hipMalloc(&ws.moe_w1_out, row_cap * kFE * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&ws.moe_w2_out, row_cap * kLD * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&ws.exl3_act_codes, static_cast<std::size_t>(ws.max_batch_rows) * ws.exl3_max_k));
        HIP_OK(hipMalloc(&ws.exl3_act_scales, static_cast<std::size_t>(ws.max_batch_rows) * (ws.exl3_max_k / 128u) * sizeof(float)));
        HIP_OK(hipMalloc(&ws.exl3_yprime, ws.exl3_yprime_floats * sizeof(float)));
        HIP_OK(hipMalloc(&ws.exl3_decode_ctl, ws.exl3_decode_ctl_words * sizeof(std::uint32_t)));
        HIP_OK(hipMemsetAsync(ws.exl3_decode_ctl, 0, ws.exl3_decode_ctl_words * sizeof(std::uint32_t), stream));

        bf16_t *d_in = nullptr, *d_out = nullptr;
        std::int32_t* d_ids = nullptr;
        float* d_tw = nullptr;
        HIP_OK(hipMalloc(&d_in, kMaxR * 3072u * sizeof(bf16_t)));
        HIP_OK(hipMalloc(&d_out, kMaxR * 4608u * sizeof(bf16_t)));
        HIP_OK(hipMemsetAsync(d_in, 0x3c, kMaxR * 3072u * sizeof(bf16_t), stream));
        HIP_OK(hipMalloc(&d_ids, kMaxR * kTopk * sizeof(std::int32_t)));
        HIP_OK(hipMalloc(&d_tw, kMaxR * kTopk * sizeof(float)));
        std::vector<std::int32_t> h_ids(kMaxR * kTopk);
        std::vector<float> h_tw(kMaxR * kTopk, 0.316f);
        for (std::uint32_t r = 0u; r < kMaxR; ++r) {
            for (std::uint32_t k = 0u; k < kTopk; ++k) {
                const std::uint32_t base = (k < 3u) ? (k * 3u + (r % 3u)) : ((r * 7u + k * 41u) % kE);
                h_ids[r * kTopk + k] = static_cast<std::int32_t>(base);
            }
        }
        HIP_OK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), hipMemcpyHostToDevice));

        for (std::uint32_t rows : {1u, 2u, 3u, 4u, 8u, 12u, 16u}) {
            const double us_mk = measure_us(stream, 3, 15, [&]() {
                return launch_moe_routed_exl3_mk_forward(
                    w1, w2, d_in, d_ids, d_tw, d_out, ws, rows, kTopk, kLD, kFE, 16.0f, true, stream);
            });
            std::printf("[BENCH] EXL3 MoE 95B-TP2 [E=512,K=10,LD=768,FE=2048] rows=%2u: %.1f us (28L=%.3f ms)\n",
                        rows, us_mk, us_mk * 28.0 / 1000.0);
        }

        constexpr std::uint32_t gNs[4] = {1536u, 4608u, 2304u, 768u};
        constexpr std::uint32_t gK = 3072u;
        std::array<DeviceMatrix, 4> gm{};
        std::array<bf16_t*, 4> go{};
        for (int i = 0; i < 4; ++i) {
            gm[i].format = MatrixStorageFormat::Exl3Int8;
            gm[i].rows = gNs[i]; gm[i].cols = gK;
            gm[i].exl3_padded_rows = gNs[i]; gm[i].exl3_padded_cols = gK;
            gm[i].exl3_ka = 6u; gm[i].exl3_half = false;
            const std::size_t bytes = static_cast<std::size_t>(gNs[i] / 16u) * (gK / 16u) * (8u * 12u) * sizeof(std::uint16_t);
            HIP_OK(hipMalloc(&gm[i].exl3_trellis, bytes));
            HIP_OK(hipMalloc(&gm[i].exl3_suh, gK * sizeof(std::uint16_t)));
            HIP_OK(hipMalloc(&gm[i].exl3_svh, gNs[i] * sizeof(std::uint16_t)));
            HIP_OK(hipMalloc(&go[i], kMaxR * gNs[i] * sizeof(bf16_t)));
            HIP_OK(hipMemsetAsync(gm[i].exl3_trellis, 0x33, bytes, stream));
            HIP_OK(hipMemsetAsync(gm[i].exl3_suh, 0x3C, gK * sizeof(std::uint16_t), stream));
            HIP_OK(hipMemsetAsync(gm[i].exl3_svh, 0x3C, gNs[i] * sizeof(std::uint16_t), stream));
        }
        const std::array<Exl3FusedGroupItem, 4u> gitems{{
            {&gm[0], go[0]}, {&gm[1], go[1]}, {&gm[2], go[2]}, {&gm[3], go[3]}
        }};
        const std::size_t ac_cap = static_cast<std::size_t>(ws.max_batch_rows) * ws.exl3_max_k;
        const std::size_t as_cap = static_cast<std::size_t>(ws.max_batch_rows) * (ws.exl3_max_k >> 7u);
        for (std::uint32_t rows : {5u, 8u, 12u, 16u, 24u, 32u}) {
            const double us_base = measure_us(stream, 3, 15, [&]() {
                for (int i = 0; i < 4; ++i) {
                    const hipError_t e = launch_linear_matrix(gm[i], d_in, go[i], false, rows, ws, stream, true);
                    if (e != hipSuccess) return e;
                }
                return hipSuccess;
            });
            const double us_fused = measure_us(stream, 3, 15, [&]() {
                return launch_exl3_fused_decode_group(
                    gitems.data(), 4u, d_in, rows, false, 0.0f, stream,
                    ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                    ws.exl3_act_codes, ws.exl3_act_scales, ac_cap, as_cap);
            });
            std::printf("[BENCH] GDP-QKVG 95B-TP2 rows=%2u: base=%.1f us (32L=%.3f ms) -> fused=%.1f us (32L=%.3f ms) (%.2fx)\n",
                        rows, us_base, us_base * 32.0 / 1000.0, us_fused, us_fused * 32.0 / 1000.0, us_base / us_fused);
        }
        for (int i = 0; i < 4; ++i) {
            (void)hipFree(gm[i].exl3_trellis); (void)hipFree(gm[i].exl3_suh);
            (void)hipFree(gm[i].exl3_svh); (void)hipFree(go[i]);
        }

        (void)hipFree(w1.trellis); (void)hipFree(w1.suh); (void)hipFree(w1.svh);
        (void)hipFree(w2.trellis); (void)hipFree(w2.suh); (void)hipFree(w2.svh);
        (void)hipFree(ws.moe_group_expert); (void)hipFree(ws.moe_group_rows);
        (void)hipFree(ws.moe_group_count); (void)hipFree(ws.moe_expert_group_begin);
        (void)hipFree(ws.moe_w1_row_index); (void)hipFree(ws.moe_token_slot_row);
        (void)hipFree(ws.exl3_moe_act_codes); (void)hipFree(ws.exl3_moe_act_scales);
        (void)hipFree(ws.moe_w1_out); (void)hipFree(ws.moe_w2_out);
        (void)hipFree(ws.exl3_act_codes); (void)hipFree(ws.exl3_act_scales);
        (void)hipFree(ws.exl3_yprime); (void)hipFree(ws.exl3_decode_ctl);
        (void)hipFree(d_in); (void)hipFree(d_out); (void)hipFree(d_ids); (void)hipFree(d_tw);
    }
    return 0;
}

int test_dsa_dosa_lossless_parity(TestCtx& ctx, hipStream_t stream, bool run_bench) {
    constexpr std::uint32_t kHeads = 4u;
    constexpr std::uint32_t kHeadDim = 128u;
    constexpr std::uint32_t kTopk = 2048u;
    constexpr std::uint32_t kPageSize = 16u;
    constexpr std::uint32_t kMaxTokens = 65536u;
    constexpr std::uint32_t kMaxRows = 64u;
    constexpr std::uint32_t kMaxPages = kMaxTokens / kPageSize;
    constexpr std::size_t kWsFloats = 16ull * 1024ull * 1024ull;

    bf16_t* d_q = nullptr;
    bf16_t* d_w = nullptr;
    bf16_t* d_k_bf16 = nullptr;
    std::uint8_t* d_k_fp8 = nullptr;
    float* d_k_scales = nullptr;
    std::uint8_t* d_q_fp8 = nullptr;
    float* d_q_wscale = nullptr;
    float* d_scores_ref = nullptr;
    float* d_dosa_ws = nullptr;
    std::int32_t* d_idx_ref = nullptr;
    std::int32_t* d_idx_got = nullptr;
    float* d_sc_ref = nullptr;
    float* d_sc_got = nullptr;
    std::uint32_t* d_cnt_ref = nullptr;
    std::uint32_t* d_cnt_got = nullptr;
    std::int32_t* d_pt = nullptr;
    std::uint64_t* d_diag = nullptr;

    HIP_OK(hipMalloc(&d_q, static_cast<std::size_t>(kMaxRows) * kHeads * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_w, static_cast<std::size_t>(kMaxRows) * kHeads * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_bf16, static_cast<std::size_t>(kMaxTokens) * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_fp8, static_cast<std::size_t>(kMaxTokens) * kHeadDim));
    HIP_OK(hipMalloc(&d_k_scales, kMaxTokens * sizeof(float)));
    HIP_OK(hipMalloc(&d_q_fp8, static_cast<std::size_t>(kMaxRows) * kHeads * kHeadDim));
    HIP_OK(hipMalloc(&d_q_wscale, static_cast<std::size_t>(kMaxRows) * kHeads * sizeof(float)));
    HIP_OK(hipMalloc(&d_scores_ref, static_cast<std::size_t>(kMaxRows) * kMaxTokens * sizeof(float)));
    HIP_OK(hipMalloc(&d_dosa_ws, kWsFloats * sizeof(float)));
    HIP_OK(hipMalloc(&d_idx_ref, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_idx_got, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_sc_ref, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(float)));
    HIP_OK(hipMalloc(&d_sc_got, static_cast<std::size_t>(kMaxRows) * kTopk * sizeof(float)));
    HIP_OK(hipMalloc(&d_cnt_ref, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_cnt_got, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_pt, kMaxPages * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_diag, 4u * sizeof(std::uint64_t)));

    std::uint32_t rng = 9082026u;
    std::vector<std::int32_t> h_pt(kMaxPages);
    for (std::uint32_t i = 0u; i < kMaxPages; ++i) {
        h_pt[i] = static_cast<std::int32_t>((i * 257u + 13u) % kMaxPages);
    }
    HIP_OK(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));

    auto run_case = [&](const std::string& label,
                        bool fp8,
                        int dist_mode,
                        std::uint32_t total_len,
                        std::uint32_t rows,
                        std::uint32_t dcp_world,
                        std::uint32_t dcp_rank,
                        bool use_paged,
                        std::size_t ws_floats,
                        int force_mode) -> int {
        const std::uint32_t base_pos = total_len - rows;
        const std::uint32_t local_total = dcp_local_valid_len(total_len, dcp_rank, dcp_world, kPageSize);

        std::vector<bf16_t> h_q(static_cast<std::size_t>(rows) * kHeads * kHeadDim);
        std::vector<bf16_t> h_w(static_cast<std::size_t>(rows) * kHeads);
        std::vector<bf16_t> h_k(static_cast<std::size_t>(local_total) * kHeadDim);

        if (dist_mode == 0) {
            // Realistic LLM-like: strong sinks + recent recency + sparse needle outliers + mixed-sign weights
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    const float wv = (h == 3u) ? -0.45f : (0.5f + 0.25f * static_cast<float>(h));
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16(wv);
                    for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                        const float bias = (d < 8u) ? 0.8f : 0.0f;
                        h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + d] =
                            f32_to_bf16(bias + rand_f32(rng, -0.7f, 0.7f));
                    }
                }
            }
            for (std::uint32_t t = 0u; t < local_total; ++t) {
                const bool is_sink = (t < 64u);
                const bool is_recent = (t + 2560u >= local_total);
                const bool is_needle = ((t * 37u + 11u) % 500u == 0u);
                const float boost = is_sink ? 1.4f : (is_needle ? 1.6f : (is_recent ? 0.9f : 0.0f));
                for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                    const float v = ((d < 8u) ? boost : 0.0f) + rand_f32(rng, -0.9f, 0.9f);
                    h_k[static_cast<std::size_t>(t) * kHeadDim + d] = f32_to_bf16(v);
                }
            }
        } else if (dist_mode == 1) {
            // Uniform random (loose threshold / high survivor stress)
            for (auto& v : h_q) v = f32_to_bf16(rand_f32(rng, -1.2f, 1.2f));
            for (auto& v : h_w) v = f32_to_bf16(rand_f32(rng, -1.0f, 1.5f));
            for (auto& v : h_k) v = f32_to_bf16(rand_f32(rng, -1.2f, 1.2f));
        } else if (dist_mode == 2) {
            // Adversarial all-zero scores -> tests strict-greater tie elimination (0 overflows!)
            for (auto& v : h_q) v = f32_to_bf16(0.0f);
            for (auto& v : h_w) v = f32_to_bf16(1.0f);
            for (auto& v : h_k) v = f32_to_bf16(0.0f);
        } else if (dist_mode == 4) {
            // Adversarial step-function: [0..12288) all 0.0, [12288..local_total) all > 0 -> forces overflow recovery!
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16(1.0f);
                    for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                        h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + d] =
                            f32_to_bf16((d == 0u) ? 1.0f : 0.0f);
                    }
                }
            }
            for (std::uint32_t t = 0u; t < local_total; ++t) {
                const float val = (t < 12288u) ? 0.0f : (0.5f + static_cast<float>(t & 255u) * 0.01f);
                for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                    h_k[static_cast<std::size_t>(t) * kHeadDim + d] =
                        f32_to_bf16((d == 0u) ? val : 0.0f);
                }
            }
        } else {
            // Adversarial heavy ties at the Top-K boundary (only 3 distinct key patterns)
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16(1.0f);
                    for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                        h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + d] =
                            f32_to_bf16((d == 0u) ? 1.0f : 0.0f);
                    }
                }
            }
            for (std::uint32_t t = 0u; t < local_total; ++t) {
                const float val = (t % 7u == 0u) ? 2.0f : ((t % 3u == 0u) ? 1.0f : 0.5f);
                for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                    h_k[static_cast<std::size_t>(t) * kHeadDim + d] =
                        f32_to_bf16((d == 0u) ? val : 0.0f);
                }
            }
        }

        HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_k_bf16, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        if (fp8) {
            HIP_OK(launch_dsa_k_write_fp8(d_k_bf16, d_k_fp8, d_k_scales, 0u, local_total, kHeadDim, stream));
        }

        const std::int32_t* pt = use_paged ? d_pt : nullptr;
        const std::uint32_t mlp = use_paged ? kMaxPages : 0u;
        const std::uint32_t slots = use_paged ? 1u : 0u;
        const std::uint32_t phys = use_paged ? kMaxPages : 0u;

        // Reference: dense launch_dsa_scores + launch_dsa_topk
        HIP_OK(launch_dsa_scores(
            d_q, d_w,
            fp8 ? d_k_fp8 : nullptr, fp8 ? d_k_scales : nullptr, fp8 ? nullptr : d_k_bf16,
            fp8, d_scores_ref, base_pos, rows, total_len, local_total, kHeads, kHeadDim, stream,
            dcp_rank, dcp_world, kPageSize, nullptr, nullptr, 0u, pt, mlp, 0u,
            fp8 ? d_q_fp8 : nullptr, fp8 ? d_q_wscale : nullptr, slots, phys));
        HIP_OK(launch_dsa_topk(
            d_scores_ref, d_idx_ref, d_cnt_ref, base_pos, rows, local_total, kTopk, stream,
            d_sc_ref, dcp_rank, dcp_world, kPageSize));

        // Candidate: DoSA fused lossless indexer
        HIP_OK(hipMemsetAsync(d_diag, 0, 4u * sizeof(std::uint64_t), stream));
        HIP_OK(launch_dsa_scores_and_topk_dosa(
            d_q, d_w,
            fp8 ? d_k_fp8 : nullptr, fp8 ? d_k_scales : nullptr, fp8 ? nullptr : d_k_bf16,
            fp8, d_dosa_ws, ws_floats, d_idx_got, d_cnt_got, d_sc_got,
            base_pos, rows, total_len, kTopk, kHeads, kHeadDim, stream,
            dcp_rank, dcp_world, kPageSize, pt, mlp, 0u,
            fp8 ? d_q_fp8 : nullptr, fp8 ? d_q_wscale : nullptr, slots, phys,
            force_mode, d_diag));
        HIP_OK(hipStreamSynchronize(stream));

        std::vector<std::uint32_t> h_cnt_ref(rows), h_cnt_got(rows);
        std::vector<std::int32_t> h_idx_ref(static_cast<std::size_t>(rows) * kTopk);
        std::vector<std::int32_t> h_idx_got(static_cast<std::size_t>(rows) * kTopk);
        std::vector<float> h_sc_ref(static_cast<std::size_t>(rows) * kTopk);
        std::vector<float> h_sc_got(static_cast<std::size_t>(rows) * kTopk);
        std::uint64_t h_diag[4] = {};
        HIP_OK(hipMemcpy(h_cnt_ref.data(), d_cnt_ref, rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_cnt_got.data(), d_cnt_got, rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_idx_ref.data(), d_idx_ref, h_idx_ref.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_idx_got.data(), d_idx_got, h_idx_got.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_sc_ref.data(), d_sc_ref, h_sc_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_sc_got.data(), d_sc_got, h_sc_got.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_diag, d_diag, sizeof(h_diag), hipMemcpyDeviceToHost));

        bool set_exact = true;
        bool score_exact = true;
        std::size_t mismatch_rows = 0u;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            if (h_cnt_ref[r] != h_cnt_got[r] || h_cnt_got[r] != kTopk) {
                set_exact = false;
                ++mismatch_rows;
                continue;
            }
            std::vector<std::pair<std::int32_t, float>> vr(kTopk), vg(kTopk);
            for (std::uint32_t k = 0u; k < kTopk; ++k) {
                const std::size_t off = static_cast<std::size_t>(r) * kTopk + k;
                vr[k] = {h_idx_ref[off], h_sc_ref[off]};
                vg[k] = {h_idx_got[off], h_sc_got[off]};
            }
            std::sort(vr.begin(), vr.end());
            std::sort(vg.begin(), vg.end());
            for (std::uint32_t k = 0u; k < kTopk; ++k) {
                if (vr[k].first != vg[k].first) {
                    set_exact = false;
                    ++mismatch_rows;
                    break;
                }
                if (vr[k].second != vg[k].second) {
                    score_exact = false;
                }
            }
        }
        const double skip_pct = (h_diag[0] > 0u)
            ? (100.0 * (1.0 - static_cast<double>(h_diag[1]) / static_cast<double>(h_diag[0])))
            : 0.0;
        ctx.check(set_exact && score_exact && h_diag[2] == 0u,
                  "DoSA lossless parity [" + label + "] set_exact=" + std::to_string(set_exact) +
                      " score_exact=" + std::to_string(score_exact) +
                      " mismatch_rows=" + std::to_string(mismatch_rows) +
                      " skip=" + std::to_string(skip_pct) + "% ovf=" + std::to_string(h_diag[2]));
        return 0;
    };

    if (run_case("fp8_boundary_4160_r16", true, 0, 4176u, 16u, 1u, 0u, false, kWsFloats, 1) != 0) return 1;
    if (run_case("fp8_gate_6144_r33", true, 0, 6177u, 33u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_realistic_16k_paged", true, 0, 16384u, 64u, 1u, 0u, true, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_realistic_64k_r64", true, 0, 65536u, 64u, 1u, 0u, true, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_uniform_32k_zero_ovf", true, 1, 32768u, 32u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_allzero_32k_strict_tie", true, 2, 32768u, 32u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_step_adversarial_56k_zero_ovf", true, 4, 57344u, 32u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_compact_ws_24k_zero_ovf", true, 4, 24576u, 32u, 1u, 0u, false, kWsFloats / 8u, -1) != 0) return 1;
    if (run_case("fp8_heavy_ties_24k_r17", true, 3, 24576u, 17u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_dcp_tp2_r0_32k", true, 0, 32768u, 32u, 2u, 0u, true, kWsFloats, -1) != 0) return 1;
    if (run_case("fp8_dcp_tp2_r1_32k", true, 0, 32768u, 33u, 2u, 1u, true, kWsFloats, -1) != 0) return 1;
    if (run_case("bf16_realistic_16k_r32", false, 0, 16384u, 32u, 1u, 0u, true, kWsFloats, -1) != 0) return 1;
    if (run_case("bf16_allzero_24k_strict_tie", false, 2, 24576u, 32u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;
    if (run_case("bf16_step_adversarial_56k_zero_ovf", false, 4, 57344u, 32u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;
    if (run_case("bf16_heavy_ties_16k_r33", false, 3, 16384u, 33u, 1u, 0u, false, kWsFloats, -1) != 0) return 1;

    if (run_bench) {
        for (const std::uint32_t L : {8192u, 16384u, 32768u, 65536u}) {
            const std::uint32_t rows = 64u;
            const std::uint32_t base_pos = L - rows;
            // Populate realistic data
            std::vector<bf16_t> h_q(static_cast<std::size_t>(rows) * kHeads * kHeadDim);
            std::vector<bf16_t> h_w(static_cast<std::size_t>(rows) * kHeads);
            std::vector<bf16_t> h_k(static_cast<std::size_t>(L) * kHeadDim);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16((h == 3u) ? -0.45f : 0.7f);
                    for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                        h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + d] =
                            f32_to_bf16(((d < 8u) ? 0.8f : 0.0f) + rand_f32(rng, -0.7f, 0.7f));
                    }
                }
            }
            for (std::uint32_t t = 0u; t < L; ++t) {
                const float boost = (t < 64u) ? 1.4f : ((t + 2560u >= L) ? 0.9f : 0.0f);
                for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                    h_k[static_cast<std::size_t>(t) * kHeadDim + d] =
                        f32_to_bf16(((d < 8u) ? boost : 0.0f) + rand_f32(rng, -0.9f, 0.9f));
                }
            }
            HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_k_bf16, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
            HIP_OK(launch_dsa_k_write_fp8(d_k_bf16, d_k_fp8, d_k_scales, 0u, L, kHeadDim, stream));
            HIP_OK(hipMemsetAsync(d_diag, 0, 4u * sizeof(std::uint64_t), stream));
            HIP_OK(launch_dsa_scores_and_topk_dosa(
                d_q, d_w, d_k_fp8, d_k_scales, nullptr, true,
                d_dosa_ws, kWsFloats, d_idx_got, d_cnt_got, d_sc_got,
                base_pos, rows, L, kTopk, kHeads, kHeadDim, stream,
                0u, 1u, kPageSize, d_pt, kMaxPages, 0u,
                d_q_fp8, d_q_wscale, 1u, kMaxPages, -1, d_diag));
            HIP_OK(hipStreamSynchronize(stream));
            std::uint64_t h_diag[4] = {};
            HIP_OK(hipMemcpy(h_diag, d_diag, sizeof(h_diag), hipMemcpyDeviceToHost));
            const double skip_pct = 100.0 * (1.0 - static_cast<double>(h_diag[1]) / static_cast<double>(h_diag[0]));

            auto measure_us = [&](int warmup, int iters, auto&& fn) -> double {
                for (int i = 0; i < warmup; ++i) fn();
                hipEvent_t ev0 = nullptr, ev1 = nullptr;
                (void)hipEventCreate(&ev0);
                (void)hipEventCreate(&ev1);
                (void)hipEventRecord(ev0, stream);
                for (int i = 0; i < iters; ++i) fn();
                (void)hipEventRecord(ev1, stream);
                (void)hipEventSynchronize(ev1);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, ev0, ev1);
                (void)hipEventDestroy(ev0);
                (void)hipEventDestroy(ev1);
                return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
            };
            const double us_base = measure_us(10, 40, [&]() {
                (void)launch_dsa_scores(
                    d_q, d_w, d_k_fp8, d_k_scales, nullptr, true,
                    d_scores_ref, base_pos, rows, L, L, kHeads, kHeadDim, stream,
                    0u, 1u, kPageSize, nullptr, nullptr, 0u, d_pt, kMaxPages, 0u,
                    d_q_fp8, d_q_wscale, 1u, kMaxPages);
                (void)launch_dsa_topk(
                    d_scores_ref, d_idx_ref, d_cnt_ref, base_pos, rows, L, kTopk, stream,
                    d_sc_ref, 0u, 1u, kPageSize);
            });
            const double us_dosa = measure_us(10, 40, [&]() {
                (void)launch_dsa_scores_and_topk_dosa(
                    d_q, d_w, d_k_fp8, d_k_scales, nullptr, true,
                    d_dosa_ws, kWsFloats, d_idx_got, d_cnt_got, d_sc_got,
                    base_pos, rows, L, kTopk, kHeads, kHeadDim, stream,
                    0u, 1u, kPageSize, d_pt, kMaxPages, 0u,
                    d_q_fp8, d_q_wscale, 1u, kMaxPages);
            });
            std::printf("[BENCH] DSA-DoSA L=%6u rows=%2u: base=%.1f us -> dosa=%.1f us (%.2fx, skip=%.1f%%, ovf=%llu)\n",
                        L, rows, us_base, us_dosa, us_base / us_dosa, skip_pct,
                        static_cast<unsigned long long>(h_diag[2]));
        }
    }

    (void)hipFree(d_q); (void)hipFree(d_w); (void)hipFree(d_k_bf16);
    (void)hipFree(d_k_fp8); (void)hipFree(d_k_scales);
    (void)hipFree(d_q_fp8); (void)hipFree(d_q_wscale);
    (void)hipFree(d_scores_ref); (void)hipFree(d_dosa_ws);
    (void)hipFree(d_idx_ref); (void)hipFree(d_idx_got);
    (void)hipFree(d_sc_ref); (void)hipFree(d_sc_got);
    (void)hipFree(d_cnt_ref); (void)hipFree(d_cnt_got);
    (void)hipFree(d_pt); (void)hipFree(d_diag);
    return 0;
}

int test_dsa_dosa_audit_edge_cases(TestCtx& ctx, hipStream_t stream) {
    constexpr std::uint32_t kHeads = 4u;
    constexpr std::uint32_t kHeadDim = 128u;
    constexpr std::uint32_t kPageSize = 16u;
    constexpr std::uint32_t kMaxTokens = 262144u;
    constexpr std::uint32_t kMaxRows = 289u;
    constexpr std::uint32_t kRefMaxRows = 64u;
    constexpr std::uint32_t kMaxTopk = 2048u;
    constexpr std::size_t kWsFloats = 16ull * 1024ull * 1024ull;

    bf16_t* d_q = nullptr;
    bf16_t* d_w = nullptr;
    bf16_t* d_k_bf16 = nullptr;
    std::uint8_t* d_k_fp8 = nullptr;
    float* d_k_scales = nullptr;
    std::uint8_t* d_q_fp8 = nullptr;
    float* d_q_wscale = nullptr;
    float* d_scores_ref = nullptr;
    float* d_dosa_ws = nullptr;
    std::int32_t* d_idx_ref = nullptr;
    std::int32_t* d_idx_got = nullptr;
    float* d_sc_ref = nullptr;
    float* d_sc_got = nullptr;
    std::uint32_t* d_cnt_ref = nullptr;
    std::uint32_t* d_cnt_got = nullptr;
    std::uint64_t* d_diag = nullptr;

    HIP_OK(hipMalloc(&d_q, static_cast<std::size_t>(kMaxRows) * kHeads * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_w, static_cast<std::size_t>(kMaxRows) * kHeads * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_bf16, static_cast<std::size_t>(kMaxTokens) * kHeadDim * sizeof(bf16_t)));
    HIP_OK(hipMalloc(&d_k_fp8, static_cast<std::size_t>(kMaxTokens) * kHeadDim));
    HIP_OK(hipMalloc(&d_k_scales, kMaxTokens * sizeof(float)));
    HIP_OK(hipMalloc(&d_q_fp8, static_cast<std::size_t>(kMaxRows) * kHeads * kHeadDim));
    HIP_OK(hipMalloc(&d_q_wscale, static_cast<std::size_t>(kMaxRows) * kHeads * sizeof(float)));
    // Enough for 32 rows * 262144 floats = 32 MiB
    constexpr std::size_t kRefScoreFloats = static_cast<std::size_t>(32u) * kMaxTokens;
    HIP_OK(hipMalloc(&d_scores_ref, kRefScoreFloats * sizeof(float)));
    HIP_OK(hipMalloc(&d_dosa_ws, kWsFloats * sizeof(float)));
    HIP_OK(hipMalloc(&d_idx_ref, static_cast<std::size_t>(kMaxRows) * kMaxTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_idx_got, static_cast<std::size_t>(kMaxRows) * kMaxTopk * sizeof(std::int32_t)));
    HIP_OK(hipMalloc(&d_sc_ref, static_cast<std::size_t>(kMaxRows) * kMaxTopk * sizeof(float)));
    HIP_OK(hipMalloc(&d_sc_got, static_cast<std::size_t>(kMaxRows) * kMaxTopk * sizeof(float)));
    HIP_OK(hipMalloc(&d_cnt_ref, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_cnt_got, kMaxRows * sizeof(std::uint32_t)));
    HIP_OK(hipMalloc(&d_diag, 4u * sizeof(std::uint64_t)));

    auto f2u = [](float v) -> std::uint32_t {
        if (v != v) return 0u;
        if (v == 0.0f) return 0x80000000u;
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &v, 4);
        return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    };

    std::uint32_t rng = 9092026u;
    std::uint32_t total_ord_eq0_gt = 0u;
    std::uint32_t total_ord_rem_eq = 0u;
    std::uint32_t total_ord_other = 0u;

    auto run_edge = [&](const std::string& label,
                        bool fp8,
                        int mode,
                        std::uint32_t total_len,
                        std::uint32_t rows,
                        std::uint32_t topk,
                        int force_mode) -> int {
        const std::uint32_t base_pos = total_len - rows;
        std::vector<bf16_t> h_q(static_cast<std::size_t>(rows) * kHeads * kHeadDim, f32_to_bf16(0.0f));
        std::vector<bf16_t> h_w(static_cast<std::size_t>(rows) * kHeads, f32_to_bf16(1.0f));
        std::vector<bf16_t> h_k(static_cast<std::size_t>(total_len) * kHeadDim, f32_to_bf16(0.0f));

        if (mode == 0) {
            // Realistic LLM-like with sinks, recency, needles, mixed signs
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] =
                        f32_to_bf16((h == 3u) ? -0.4f : (0.5f + 0.2f * static_cast<float>(h)));
                    for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                        h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + d] =
                            f32_to_bf16(((d < 8u) ? 0.7f : 0.0f) + rand_f32(rng, -0.7f, 0.7f));
                    }
                }
            }
            for (std::uint32_t t = 0u; t < total_len; ++t) {
                const float boost = (t < 64u) ? 1.4f : ((t + 2560u >= total_len) ? 0.9f : ((t % 600u == 7u) ? 1.5f : 0.0f));
                for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                    h_k[static_cast<std::size_t>(t) * kHeadDim + d] =
                        f32_to_bf16(((d < 8u) ? boost : 0.0f) + rand_f32(rng, -0.9f, 0.9f));
                }
            }
        } else if (mode == 1) {
            // Forces eq0 > 3584 (tight band around threshold score 2.0, plus > 2.0 outliers)
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16(1.0f);
                    h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + 0u] = f32_to_bf16(1.0f);
                }
            }
            for (std::uint32_t t = 0u; t < total_len; ++t) {
                const float v = (t % 300u == 0u) ? 4.0f : (2.0f + static_cast<float>(t & 255u) * 1e-4f);
                h_k[static_cast<std::size_t>(t) * kHeadDim + 0u] = f32_to_bf16(v);
            }
        } else if (mode == 2) {
            // Forces eq0 > 3584 AND eq1 > 3584 (single constant value with sparse higher spikes)
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16(1.0f);
                    h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + 0u] = f32_to_bf16(1.0f);
                }
            }
            for (std::uint32_t t = 0u; t < total_len; ++t) {
                const float v = (t % 400u == 0u) ? 5.0f : 1.0f;
                h_k[static_cast<std::size_t>(t) * kHeadDim + 0u] = f32_to_bf16(v);
            }
        } else if (mode == 3) {
            // -0.0f / +0.0f / NaN stress (valid scores include -0.0f, +0.0f, NaN; Anchor B includes invalid tail)
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] =
                        f32_to_bf16((r % 2u == 0u) ? -0.0f : 1.0f);
                    h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + 0u] = f32_to_bf16(1.0f);
                }
            }
            for (std::uint32_t t = 0u; t < total_len; ++t) {
                float v = (t % 3u == 0u) ? -0.0f : ((t % 3u == 1u) ? 0.0f : 1.0f);
                if (t % 97u == 0u) v = std::numeric_limits<float>::quiet_NaN();
                h_k[static_cast<std::size_t>(t) * kHeadDim + 0u] = f32_to_bf16(v);
            }
        } else if (mode == 5) {
            // All-NaN valid keys with invalid padding tail in Anchor B:
            // invalid padding slots (qNaN key 0u) must never beat valid NaN keys (ascending lslot).
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16(1.0f);
                    h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + 0u] = f32_to_bf16(1.0f);
                }
            }
            for (std::uint32_t t = 0u; t < total_len; ++t) {
                h_k[static_cast<std::size_t>(t) * kHeadDim + 0u] =
                    f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
            }
        } else {
            // Forces rem0 == eq0 (1 element in lowest bucket of topk, rest well above)
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t h = 0u; h < kHeads; ++h) {
                    h_w[static_cast<std::size_t>(r) * kHeads + h] = f32_to_bf16(1.0f);
                    h_q[(static_cast<std::size_t>(r) * kHeads + h) * kHeadDim + 0u] = f32_to_bf16(1.0f);
                }
            }
            for (std::uint32_t t = 0u; t < total_len; ++t) {
                const float v = (t % 3u == 0u) ? (1.0f + static_cast<float>(t % 5u) * 0.1f) : 0.01f;
                h_k[static_cast<std::size_t>(t) * kHeadDim + 0u] = f32_to_bf16(v);
            }
        }

        HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_k_bf16, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        if (fp8) {
            HIP_OK(launch_dsa_k_write_fp8(d_k_bf16, d_k_fp8, d_k_scales, 0u, total_len, kHeadDim, stream));
        }

        const std::uint32_t ref_chunk = std::max(1u, static_cast<std::uint32_t>(
            std::min<std::size_t>(kRefMaxRows, kRefScoreFloats / total_len)));
        for (std::uint32_t r0 = 0u; r0 < rows; r0 += ref_chunk) {
            const std::uint32_t rc = std::min(rows - r0, ref_chunk);
            HIP_OK(launch_dsa_scores(
                d_q + static_cast<std::size_t>(r0) * kHeads * kHeadDim,
                d_w + static_cast<std::size_t>(r0) * kHeads,
                fp8 ? d_k_fp8 : nullptr, fp8 ? d_k_scales : nullptr, fp8 ? nullptr : d_k_bf16,
                fp8, d_scores_ref, base_pos + r0, rc, total_len, total_len, kHeads, kHeadDim, stream,
                0u, 1u, kPageSize, nullptr, nullptr, 0u, nullptr, 0u, 0u,
                fp8 ? d_q_fp8 : nullptr, fp8 ? d_q_wscale : nullptr, 0u, 0u));
            HIP_OK(launch_dsa_topk(
                d_scores_ref,
                d_idx_ref + static_cast<std::size_t>(r0) * topk,
                d_cnt_ref + r0,
                base_pos + r0, rc, total_len, topk, stream,
                d_sc_ref + static_cast<std::size_t>(r0) * topk,
                0u, 1u, kPageSize, nullptr, nullptr, 0u,
                nullptr, nullptr, nullptr, nullptr, 0u, 0));
        }

        HIP_OK(hipMemsetAsync(d_diag, 0, 4u * sizeof(std::uint64_t), stream));
        HIP_OK(launch_dsa_scores_and_topk_dosa(
            d_q, d_w,
            fp8 ? d_k_fp8 : nullptr, fp8 ? d_k_scales : nullptr, fp8 ? nullptr : d_k_bf16,
            fp8, d_dosa_ws, kWsFloats, d_idx_got, d_cnt_got, d_sc_got,
            base_pos, rows, total_len, topk, kHeads, kHeadDim, stream,
            0u, 1u, kPageSize, nullptr, 0u, 0u,
            fp8 ? d_q_fp8 : nullptr, fp8 ? d_q_wscale : nullptr, 0u, 0u,
            force_mode, d_diag));
        HIP_OK(hipStreamSynchronize(stream));

        std::vector<std::uint32_t> h_cnt_ref(rows), h_cnt_got(rows);
        std::vector<std::int32_t> h_idx_ref(static_cast<std::size_t>(rows) * topk);
        std::vector<std::int32_t> h_idx_got(static_cast<std::size_t>(rows) * topk);
        std::vector<float> h_sc_ref(static_cast<std::size_t>(rows) * topk);
        std::vector<float> h_sc_got(static_cast<std::size_t>(rows) * topk);
        std::uint64_t h_diag[4] = {};
        HIP_OK(hipMemcpy(h_cnt_ref.data(), d_cnt_ref, rows * 4u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_cnt_got.data(), d_cnt_got, rows * 4u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_idx_ref.data(), d_idx_ref, h_idx_ref.size() * 4u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_idx_got.data(), d_idx_got, h_idx_got.size() * 4u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_sc_ref.data(), d_sc_ref, h_sc_ref.size() * 4u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_sc_got.data(), d_sc_got, h_sc_got.size() * 4u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(h_diag, d_diag, sizeof(h_diag), hipMemcpyDeviceToHost));

        bool set_exact = true;
        bool score_exact = true;
        std::uint32_t ord_diff = 0u;
        std::uint32_t ord_eq0_gt = 0u;
        std::uint32_t ord_rem_eq = 0u;
        std::uint32_t ord_other = 0u;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            if (h_cnt_ref[r] != h_cnt_got[r] || h_cnt_got[r] != topk) {
                set_exact = false;
                continue;
            }
            const std::size_t off = static_cast<std::size_t>(r) * topk;
            std::vector<std::pair<std::int32_t, float>> vr(topk), vg(topk);
            for (std::uint32_t k = 0u; k < topk; ++k) {
                vr[k] = {h_idx_ref[off + k], h_sc_ref[off + k]};
                vg[k] = {h_idx_got[off + k], h_sc_got[off + k]};
            }
            std::sort(vr.begin(), vr.end());
            std::sort(vg.begin(), vg.end());
            bool row_set_ok = true;
            for (std::uint32_t k = 0u; k < topk; ++k) {
                if (vr[k].first != vg[k].first) {
                    set_exact = false;
                    row_set_ok = false;
                    break;
                }
                const bool both_nan = std::isnan(vr[k].second) && std::isnan(vg[k].second);
                if (!both_nan && vr[k].second != vg[k].second) {
                    score_exact = false;
                }
            }
            if (row_set_ok && std::memcmp(&h_idx_ref[off], &h_idx_got[off], topk * 4u) != 0) {
                ++ord_diff;
                if (r < ref_chunk && total_len <= kMaxTokens && (rows <= ref_chunk)) {
                    std::vector<float> h_row(total_len);
                    HIP_OK(hipMemcpy(h_row.data(), d_scores_ref + static_cast<std::size_t>(r) * total_len,
                                     total_len * 4u, hipMemcpyDeviceToHost));
                    std::uint32_t min_k = 0xffffffffu;
                    for (std::uint32_t k = 0u; k < topk; ++k) min_k = std::min(min_k, f2u(h_sc_ref[off + k]));
                    const std::uint32_t b0 = min_k >> 20u;
                    std::uint32_t gt0 = 0u, eq0 = 0u;
                    const std::uint32_t vlen = base_pos + r + 1u;
                    for (std::uint32_t j = 0u; j < vlen; ++j) {
                        const std::uint32_t bk = f2u(h_row[j]) >> 20u;
                        if (bk > b0) ++gt0;
                        else if (bk == b0) ++eq0;
                    }
                    const std::uint32_t rem0 = topk - gt0;
                    if (eq0 > 3584u) { ++ord_eq0_gt; ++total_ord_eq0_gt; }
                    else if (rem0 == eq0) { ++ord_rem_eq; ++total_ord_rem_eq; }
                    else { ++ord_other; ++total_ord_other; }
                }
            }
        }
        ctx.check(set_exact && score_exact && h_diag[2] == 0u,
                  "DoSA audit [" + label + "] set_exact=" + std::to_string(set_exact) +
                      " score_exact=" + std::to_string(score_exact) +
                      " ord_diff=" + std::to_string(ord_diff) +
                      " (eq0>3584=" + std::to_string(ord_eq0_gt) +
                      " rem0==eq0=" + std::to_string(ord_rem_eq) +
                      " other=" + std::to_string(ord_other) +
                      ") ovf=" + std::to_string(h_diag[2]));
        return 0;
    };

    // 1. 512K TP=2 local_len = 262,144 (realistic + eq0>3584 + eq1>3584 + rem0==eq0)
    if (run_edge("fp8_262k_realistic_r32", true, 0, 262144u, 32u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_262k_eq0_gt3584_r16", true, 1, 262144u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_262k_eq1_gt3584_r16", true, 2, 262144u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_262k_rem0_eq0_r16", true, 4, 262144u, 16u, 2048u, -1) != 0) return 1;

    // 2. Boundary lengths: 4096, 4097, 6143 (force=1), 6144, 6145
    if (run_edge("fp8_boundary_4096_force", true, 0, 4112u, 16u, 2048u, 1) != 0) return 1;
    if (run_edge("fp8_boundary_4097_force", true, 0, 4113u, 16u, 2048u, 1) != 0) return 1;
    if (run_edge("fp8_boundary_6143_force", true, 0, 6159u, 16u, 2048u, 1) != 0) return 1;
    if (run_edge("fp8_boundary_6144_auto", true, 0, 6160u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_boundary_6145_auto", true, 0, 6161u, 16u, 2048u, -1) != 0) return 1;

    // 3. Wave boundaries: 18368/18369 (cand_cap switch), 32768/32769, 61440/61441
    if (run_edge("fp8_wave_18368", true, 0, 18368u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_wave_18369", true, 0, 18369u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_wave_32768", true, 0, 32768u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_wave_32769", true, 0, 32769u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_wave_61440", true, 0, 61440u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_wave_61441", true, 0, 61441u, 16u, 2048u, -1) != 0) return 1;

    // 4. topk != 2048 (power-of-2 and non-power-of-2)
    if (run_edge("fp8_topk_128_24k", true, 0, 24576u, 16u, 128u, -1) != 0) return 1;
    if (run_edge("fp8_topk_1023_24k", true, 0, 24576u, 16u, 1023u, -1) != 0) return 1;

    // 5. Special float values: -0.0f / +0.0f / NaN (FP8 and BF16) + all-NaN padding regression
    if (run_edge("fp8_nan_negzero_24k", true, 3, 24576u, 16u, 2048u, -1) != 0) return 1;
    if (run_edge("bf16_nan_negzero_24k", false, 3, 24576u, 32u, 2048u, -1) != 0) return 1;
    if (run_edge("bf16_all_nan_anchor_pad_6176", false, 5, 6176u, 32u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_all_nan_anchor_pad_6176", true, 5, 6176u, 32u, 2048u, -1) != 0) return 1;

    // 6. Multi-subbatch (rows=289 > 256) + consecutive run (no stale counter/header pollution)
    if (run_edge("fp8_multisubbatch_289_run1", true, 0, 24576u, 289u, 2048u, -1) != 0) return 1;
    if (run_edge("fp8_multisubbatch_289_run2", true, 1, 24576u, 289u, 2048u, -1) != 0) return 1;

    ctx.check(total_ord_other == 0u,
              "DoSA audit order-diff root-cause exclusively eq0>3584 (" +
                  std::to_string(total_ord_eq0_gt) + ") or rem0==eq0 (" +
                  std::to_string(total_ord_rem_eq) + "), other=" +
                  std::to_string(total_ord_other));

    (void)hipFree(d_q); (void)hipFree(d_w); (void)hipFree(d_k_bf16);
    (void)hipFree(d_k_fp8); (void)hipFree(d_k_scales);
    (void)hipFree(d_q_fp8); (void)hipFree(d_q_wscale);
    (void)hipFree(d_scores_ref); (void)hipFree(d_dosa_ws);
    (void)hipFree(d_idx_ref); (void)hipFree(d_idx_got);
    (void)hipFree(d_sc_ref); (void)hipFree(d_sc_got);
    (void)hipFree(d_cnt_ref); (void)hipFree(d_cnt_got);
    (void)hipFree(d_diag);
    return 0;
}

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") run_bench = true;
    }

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("test_mistral5_splitk_topk_gpu: skipped (no HIP device)\n");
        return 77;
    }
    HIP_OK(hipSetDevice(0));
    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreate(&stream));

    TestCtx ctx;
    if (test_midbatch_bf16(ctx, stream) != 0) return 1;
    if (test_dual_mixed(ctx, stream) != 0) return 1;
    if (test_router_wave32_and_moe_exl3_paths(ctx, stream) != 0) return 1;
    if (test_dsa_scores_wmma_parity(ctx, stream, run_bench) != 0) return 1;
    if (test_dsa_dosa_lossless_parity(ctx, stream, run_bench) != 0) return 1;
    if (test_dsa_dosa_audit_edge_cases(ctx, stream) != 0) return 1;
    if (test_and_bench_splitk_mqa(ctx, stream, run_bench) != 0) return 1;
    if (test_and_bench_multicta_topk(ctx, stream, run_bench) != 0) return 1;
    if (test_and_bench_dcp_packed_merge(ctx, stream, run_bench) != 0) return 1;
    if (test_gpu_gumbel_coupled_sampling(ctx, stream) != 0) return 1;
    if (test_wide_top_p(ctx, stream) != 0) return 1;
    if (test_gpu_top_p_sampling(ctx, stream) != 0) return 1;
    if (test_gpu_top_p_distributed(ctx, stream) != 0) return 1;
    if (test_and_bench_rotg4_mqa(ctx, stream, run_bench) != 0) return 1;
    if (test_mtp_row_gather_scatter_regression(ctx, stream) != 0) return 1;
    if (test_mtp_round_kernels(ctx, stream, run_bench) != 0) return 1;
    if (test_exl3_moe_wmma_p2p(ctx, stream, run_bench) != 0) return 1;

    HIP_OK(hipStreamDestroy(stream));
    return ctx.finish("test_mistral5_splitk_topk_gpu");
}
