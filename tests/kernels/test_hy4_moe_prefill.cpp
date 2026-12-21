#include <shelf/models/hy4_flash/kernels/linear.h>
#include <shelf/models/hy4_flash/kernels/moe_graph_plan.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace shelf::hy4;
using U16 = std::vector<uint16_t>;

struct Plane {
    int n, k, bits;
    U16 canonical, nmajor, suh, svh;
    Plane(int n_, int k_, int bits_, std::mt19937 &rng, float svh_scale)
        : n(n_), k(k_), bits(bits_), canonical(size_t(n_) * k_ * bits_ / 16), nmajor(canonical.size()), suh(k_), svh(n_) {
        for (auto &x : canonical)
            x = uint16_t(rng());
        for (auto &x : suh)
            x = std::bit_cast<uint16_t>(_Float16(rng() % 2 ? 1.f : -1.f));
        for (auto &x : svh)
            x = std::bit_cast<uint16_t>(_Float16((int(rng() % 33) - 16) * svh_scale));
        shelf::quantization::exl3::exl3_tiles_to_nmajor(
            canonical.data(), uint32_t(k_ / 16), uint32_t(n_ / 16), uint32_t(bits_), nmajor.data(), 1u);
    }
};

struct GpuBufs {
    std::vector<void *> ptrs;
    ~GpuBufs() {
        for (void *p : ptrs)
            (void)hipFree(p);
    }
    template <class T>
    T *alloc(size_t n) {
        T *p = nullptr;
        if (hipMalloc(&p, n * sizeof(T)) != hipSuccess)
            return nullptr;
        ptrs.push_back(p);
        return p;
    }
    template <class T>
    T *copy(const std::vector<T> &v) {
        T *p = alloc<T>(v.size());
        if (!p || hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess)
            return nullptr;
        return p;
    }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

bool check_plan(int rows, int cap) {
    std::vector<int> histogram(512);
    for (int r = 0; r < rows; ++r)
        for (int pick = 0; pick < 16; ++pick)
            ++histogram[(511 + pick + (r / 97) * 13) % 512];
    std::vector<int> offsets;
    std::vector<Hy4ExpertBatch> expected;
    int total = 0;
    for (int count : histogram) {
        offsets.push_back(total);
        for (int i = 0; i < count; i += cap)
            expected.push_back({total + i, std::min(cap, count - i)});
        total += count;
    }

    GpuBufs mem;
    auto *starts = mem.copy(histogram);
    std::vector<Hy4ExpertBatch> actual(512 + total / cap + 1, {-1, -1});
    auto *batches = mem.copy(actual);
    auto *sizes = mem.alloc<int>(2);
    int result[2]{};
    if (!starts || !batches || !sizes ||
        plan_expert_prefill(starts, batches, sizes, cap, nullptr) != hipSuccess ||
        hipMemcpy(result, sizes, sizeof(result), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(histogram.data(), starts, histogram.size() * sizeof(int), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(actual.data(), batches, actual.size() * sizeof(actual[0]), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    if (histogram != offsets || result[0] != total || result[1] != int(expected.size()))
        return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto want = i < expected.size() ? expected[i] : Hy4ExpertBatch{-1, -1};
        if (actual[i].first != want.first || actual[i].count != want.count)
            return false;
    }
    return true;
}

bool check_expert_prefill_parity(int intermediate, int cap, bool nmajor, bool full_tile) {
    constexpr int width = 1536;
    std::mt19937 rng(uint32_t(intermediate * 17 + cap * 31 + (nmajor ? 7 : 3) + (full_tile ? 101 : 0)));
    const std::vector<int> counts = full_tile
        ? std::vector<int>(16, expert_tile_rows)
        : std::vector<int>{1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 200};
    const int num_experts = int(counts.size());
    const int input_rows = full_tile ? expert_tile_rows : 257;
    std::vector<Plane> gs, us, ds;
    gs.reserve(num_experts);
    us.reserve(num_experts);
    ds.reserve(num_experts);
    for (int e = 0; e < num_experts; ++e) {
        int bg = (e % 4 == 1 || e % 4 == 3) ? 3 : 4;
        int bu = (e % 4 == 1 || e % 4 == 2) ? 3 : 4;
        int bd = (e % 4 == 1 || e % 4 == 3) ? 3 : 4;
        float scale = (e % 3 == 0) ? 0.5f : (1.f / 64.f);
        gs.emplace_back(intermediate, width, bg, rng, scale);
        us.emplace_back(intermediate, width, bu, rng, scale);
        ds.emplace_back(width, intermediate, bd, rng, 1.f / 64.f);
    }
    U16 latent(size_t(input_rows) * width);
    for (size_t i = 0; i < latent.size(); ++i) {
        float v = (int(rng() % 201) - 100) * 0.05f;
        latent[i] = f32_to_bf16(v);
    }
    std::fill_n(latent.begin(), width, uint16_t{0});
    latent[width] = 0x7fc0u;
    std::vector<Hy4Route> routes;
    std::vector<Hy4ExpertBatch> ref_batches, opt_batches;
    for (int e = 0; e < num_experts; ++e) {
        int first = int(routes.size());
        int c = counts[e];
        for (int i = 0; i < c; ++i)
            routes.push_back({(e * 13 + i * 7) % input_rows, e, 0.25f});
        for (int off = 0; off < c; off += 32)
            ref_batches.push_back({first + off, std::min(32, c - off)});
        for (int off = 0; off < c; off += cap)
            opt_batches.push_back({first + off, std::min(cap, c - off)});
    }
    const int total = int(routes.size());
    const int capacity = full_tile ? (16 * expert_tile_rows) : std::max(total, 16 * 128);
    if (total > capacity)
        return false;

    GpuBufs mem;
    std::vector<Hy4ExpertProjection> host_m(size_t(num_experts) * 3);
    for (int e = 0; e < num_experts; ++e) {
        const Plane *ps[3] = {&gs[e], &us[e], &ds[e]};
        for (int p = 0; p < 3; ++p) {
            auto &projection = host_m[size_t(e) * 3 + p];
            projection = {
                mem.copy(ps[p]->suh),
                mem.copy(ps[p]->svh),
                reinterpret_cast<const uint32_t *>(mem.copy(nmajor ? ps[p]->nmajor : ps[p]->canonical)),
                uint64_t(ps[p]->bits),
                ps[p]->k,
                ps[p]->n,
            };
            if (!projection.suh || !projection.svh || !projection.trellis)
                return false;
        }
    }
    auto *dev_lat = mem.copy(latent);
    auto *dev_m = mem.copy(host_m);
    auto *dev_r = mem.copy(routes);
    auto *dev_cnt = mem.copy(std::vector<int>{total});
    auto *dev_rb = mem.copy(ref_batches);
    auto *dev_rnb = mem.copy(std::vector<int>{int(ref_batches.size())});
    auto *dev_ob = mem.copy(opt_batches);
    auto *dev_onb = mem.copy(std::vector<int>{int(opt_batches.size())});

    auto *ref_codes = mem.alloc<int8_t>(size_t(capacity) * 2 * width);
    auto *ref_scales = mem.alloc<float>(size_t(capacity) * 2 * 12);
    auto *ref_partial = mem.alloc<float>(size_t(capacity) * 2 * intermediate);
    auto *ref_out = mem.alloc<uint16_t>(size_t(capacity) * width);

    auto *opt_c0 = mem.alloc<int8_t>(size_t(capacity) * width);
    auto *opt_s0 = mem.alloc<float>(size_t(capacity) * 12);
    auto *opt_c1 = mem.alloc<int8_t>(size_t(capacity) * width);
    auto *opt_s1 = mem.alloc<float>(size_t(capacity) * 12);
    auto *opt_out = mem.alloc<uint16_t>(size_t(capacity) * width);
    if (!dev_lat || !dev_m || !dev_r || !dev_cnt || !dev_rb || !dev_rnb || !dev_ob || !dev_onb ||
        !ref_codes || !ref_scales || !ref_partial || !ref_out ||
        !opt_c0 || !opt_s0 || !opt_c1 || !opt_s1 || !opt_out)
        return false;

    if (hipMemset(ref_out, 0x5a, size_t(capacity) * width * sizeof(uint16_t)) != hipSuccess ||
        hipMemset(opt_out, 0xa5, size_t(capacity) * width * sizeof(uint16_t)) != hipSuccess)
        return false;

    auto st_ref = shelf_hy4_expert_decode(dev_lat, dev_m, dev_r, dev_cnt, capacity, intermediate,
                                          ref_codes, ref_scales, ref_partial, ref_out, nullptr,
                                          dev_rb, dev_rnb, true, nmajor);
    auto st_opt = shelf_hy4_expert_prefill(dev_lat, dev_m, dev_r, dev_cnt, capacity, intermediate,
                                           opt_c0, opt_s0, opt_c1, opt_s1, opt_out, nullptr,
                                           dev_ob, dev_onb, cap, nmajor);
    if (st_ref != hipSuccess || st_opt != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
        std::fprintf(stderr, "launch error inter=%d cap=%d nmajor=%d full=%d ref=%d opt=%d\n",
                     intermediate, cap, int(nmajor), int(full_tile), int(st_ref), int(st_opt));
        return false;
    }

    U16 h_ref(size_t(total) * width), h_opt(size_t(total) * width);
    if (hipMemcpy(h_ref.data(), ref_out, h_ref.size() * 2, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_opt.data(), opt_out, h_opt.size() * 2, hipMemcpyDeviceToHost) != hipSuccess)
        return false;

    size_t mismatches = 0;
    float max_abs = 0.f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        if (h_ref[i] != h_opt[i]) {
            ++mismatches;
            float a = std::bit_cast<float>(uint32_t(h_ref[i]) << 16);
            float b = std::bit_cast<float>(uint32_t(h_opt[i]) << 16);
            max_abs = std::max(max_abs, std::fabs(a - b));
        }
    }
    std::printf("expert_prefill inter=%d cap=%d nmajor=%d full=%d rows=%d mismatches=%zu/%zu max_abs=%.6g\n",
                intermediate, cap, int(nmajor), int(full_tile), total, mismatches, h_ref.size(), max_abs);
    if (mismatches != 0)
        return false;
    auto *empty = mem.copy(std::vector<int>{0});
    uint16_t sentinel = 0;
    if (!empty || hipMemset(opt_out, 0xa5, sizeof(sentinel)) != hipSuccess ||
        shelf_hy4_expert_prefill(dev_lat, dev_m, dev_r, empty, capacity, intermediate, opt_c0, opt_s0,
                                 opt_c1, opt_s1, opt_out, nullptr, dev_ob, empty, cap, nmajor) != hipSuccess ||
        hipMemcpy(&sentinel, opt_out, sizeof(sentinel), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    return sentinel == 0xa5a5u;
}

bool check_prefill_wmma_parity() {
    struct Case {
        uint32_t rows, k, n, splits;
    };
    const std::vector<Case> cases = {
        {1u, 128u, 64u, 1u},
        {7u, 256u, 192u, 2u},
        {257u, 384u, 192u, 3u},
        {257u, 128u, 128u, 1u},
        {256u, 1024u, 2048u, 1u},
        {257u, 1536u, 3072u, 1u},
        {383u, 3072u, 1536u, 2u},
        {512u, 3072u, 640u, 1u},
        {513u, 2048u, 3072u, 2u},
        {1024u, 1536u, 1536u, 1u},
        {2048u, 1024u, 2048u, 1u},
    };
    std::mt19937 rng(42u);
    for (const auto &c : cases) {
        const uint32_t groups = c.k / 128u;
        const uint32_t code_stride_aligned = c.k;
        const uint32_t code_stride_unaligned = c.k + 1u;
        std::vector<int8_t> codes_a(size_t(c.rows) * code_stride_aligned);
        std::vector<int8_t> codes_u(size_t(c.rows) * code_stride_unaligned, 0);
        std::vector<float> scales(size_t(c.rows) * groups);
        std::vector<int8_t> weights(size_t(c.n) * c.k);
        for (uint32_t r = 0; r < c.rows; ++r) {
            for (uint32_t j = 0; j < c.k; ++j) {
                int8_t v = int8_t(int(rng() % 255) - 127);
                codes_a[size_t(r) * code_stride_aligned + j] = v;
                codes_u[size_t(r) * code_stride_unaligned + j] = v;
            }
            for (uint32_t g = 0; g < groups; ++g)
                scales[size_t(r) * groups + g] = (float(rng() % 100) + 1.f) * 0.001f;
        }
        for (auto &w : weights)
            w = int8_t(int(rng() % 255) - 127);

        GpuBufs mem;
        auto *da = mem.copy(codes_a);
        auto *du = mem.copy(codes_u);
        auto *ds = mem.copy(scales);
        auto *dw = mem.copy(weights);
        weights.insert(weights.begin(), 0);
        auto *unaligned_weights = mem.copy(weights);
        auto *ya = mem.alloc<float>(size_t(c.splits) * c.rows * c.n);
        auto *yu = mem.alloc<float>(size_t(c.splits) * c.rows * c.n);
        if (!da || !du || !ds || !dw || !unaligned_weights || !ya || !yu)
            return false;

        if (shelf_hy4_prefill_wmma(da, ds, c.k, groups * sizeof(float), dw, ya, c.rows, c.n - 1,
                                   c.k, nullptr, c.splits) != hipErrorInvalidValue ||
            shelf_hy4_prefill_wmma(da, ds, c.k, groups * sizeof(float), dw, ya, c.rows, c.n,
                                   c.k - 1, nullptr, c.splits) != hipErrorInvalidValue)
            return false;
        auto s1 = shelf_hy4_prefill_wmma(da, ds, code_stride_aligned, groups * sizeof(float), dw, ya,
                                         c.rows, c.n, c.k, nullptr, c.splits);
        auto s2 = shelf_hy4_prefill_wmma(du, ds, code_stride_unaligned, groups * sizeof(float), unaligned_weights + 1, yu,
                                         c.rows, c.n, c.k, nullptr, c.splits);
        if (s1 != hipSuccess || s2 != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess)
            return false;

        std::vector<float> ha(size_t(c.splits) * c.rows * c.n), hu(size_t(c.splits) * c.rows * c.n);
        if (hipMemcpy(ha.data(), ya, ha.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(hu.data(), yu, hu.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
            return false;

        size_t bit_diff = 0;
        float max_abs = 0.f;
        for (size_t i = 0; i < ha.size(); ++i) {
            if (std::bit_cast<uint32_t>(ha[i]) != std::bit_cast<uint32_t>(hu[i])) {
                ++bit_diff;
                max_abs = std::max(max_abs, std::fabs(ha[i] - hu[i]));
            }
        }
        std::printf("prefill_wmma rows=%u k=%u n=%u splits=%u bit_diff=%zu/%zu max_abs=%.6g\n",
                    c.rows, c.k, c.n, c.splits, bit_diff, ha.size(), max_abs);
        if (bit_diff != 0)
            return false;
    }
    return true;
}
}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx12", 5) != 0) {
        std::printf("skip: requires gfx12 (%s)\n", prop.gcnArchName);
        return 77;
    }
    bool ok = shelf_hy4_prefill_wmma(nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0, 0, nullptr, 1) == hipSuccess &&
              shelf_hy4_expert_prefill(nullptr, nullptr, nullptr, nullptr, 0, 1536, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, nullptr, 64) == hipSuccess;
    for (int cap : {64, 96})
        for (int rows : {0, 1, cap - 1, cap, cap + 1, 512, 513, expert_tile_rows}) {
            if (!check_plan(rows, cap)) {
                std::fprintf(stderr, "plan failed rows=%d cap=%d\n", rows, cap);
                ok = false;
            }
        }
    for (int inter : {1536, 768})
        for (int cap : {64, 96, 128})
            for (bool nmajor : {false, true})
                ok = check_expert_prefill_parity(inter, cap, nmajor, false) && ok;
    ok = check_expert_prefill_parity(1536, 96, false, true) && ok;
    ok = check_prefill_wmma_parity() && ok;
    return ok ? 0 : 1;
}
