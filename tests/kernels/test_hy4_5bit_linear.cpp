#include <shelf/models/hy4_flash/kernels/absorbed.h>
#include <shelf/models/hy4_flash/kernels/linear.h>
#include <shelf/models/hy4_flash/kernels/persistent.h>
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

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u)
        return (u & 0x007FFFFFu) != 0u ? 0x7FC0u : uint16_t(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t bits) {
    return std::bit_cast<float>(uint32_t(bits) << 16);
}

float round_bf16_host(float f) {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

float f16_to_f32(uint16_t bits) {
    return static_cast<float>(std::bit_cast<_Float16>(bits));
}

uint16_t f32_to_f16(float f) {
    return std::bit_cast<uint16_t>(static_cast<_Float16>(f));
}

void fwht128_host(float *v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i)
        v[i] *= inv_sqrt128;
}

struct SynthMatrix {
    int k, n, pk, pn, bits;
    std::vector<uint16_t> trellis, suh, svh;
    std::vector<int8_t> decoded;

    SynthMatrix(int k_, int n_, int bits_, uint32_t seed, float svh_scale = 1.f / 64.f)
        : k(k_), n(n_), pk((k_ + 127) / 128 * 128), pn((n_ + 127) / 128 * 128), bits(bits_),
          trellis(size_t(pk / 16) * size_t(pn / 16) * size_t(16 * bits_)),
          suh(size_t(pk)), svh(size_t(pn)), decoded(size_t(pn) * size_t(pk)) {
        std::mt19937 rng(seed);
        for (auto &w : trellis)
            w = uint16_t(rng());
        for (auto &s : suh)
            s = f32_to_f16((rng() & 1u) ? 1.f : -1.f);
        for (auto &s : svh)
            s = f32_to_f16((int(rng() % 33) - 16) * svh_scale);
        shelf::quantization::exl3::exl3_decode_int8(
            trellis.data(), uint64_t(pk / 16), uint64_t(pn / 16), uint32_t(bits), decoded.data(), 4u);
    }
};

void cpu_linear_ref(const std::vector<uint16_t> &input, const SynthMatrix &m, int rows,
                    std::vector<float> &out_f32, std::vector<uint16_t> &out_bf16) {
    const int groups = m.pk / 128;
    std::vector<int8_t> codes(size_t(rows) * m.pk);
    std::vector<float> scales(size_t(rows) * groups);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            float buf[128];
            for (int i = 0; i < 128; ++i) {
                const int c = g * 128 + i;
                buf[i] = c < m.k ? bf16_to_f32(input[size_t(r) * m.k + c]) * f16_to_f32(m.suh[c]) : 0.f;
            }
            fwht128_host(buf);
            float peak = 0.f;
            for (int i = 0; i < 128; ++i)
                peak = std::max(peak, std::fabs(buf[i]));
            const float scale = peak / 127.f;
            scales[size_t(r) * groups + g] = scale;
            for (int i = 0; i < 128; ++i)
                codes[size_t(r) * m.pk + g * 128 + i] = scale ? int8_t(std::rintf(buf[i] / scale)) : 0;
        }
    }
    out_f32.resize(size_t(rows) * m.n);
    out_bf16.resize(size_t(rows) * m.n);
    constexpr float gs = shelf::quantization::exl3::kExl3Int8GridStep;
    std::vector<float> yrow(size_t(m.pn));
    for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < m.pn; ++col) {
            float acc = 0.f;
            const int8_t *wrow = m.decoded.data() + size_t(col) * m.pk;
            const int8_t *crow = codes.data() + size_t(r) * m.pk;
            for (int g = 0; g < groups; ++g) {
                int32_t dot = 0;
                for (int i = 0; i < 128; ++i)
                    dot += int32_t(crow[g * 128 + i]) * int32_t(wrow[g * 128 + i]);
                acc += float(dot) * scales[size_t(r) * groups + g];
            }
            yrow[col] = acc * gs;
        }
        for (int b = 0; b < m.pn; b += 128)
            fwht128_host(yrow.data() + b);
        for (int col = 0; col < m.n; ++col) {
            const float val = yrow[col] * f16_to_f32(m.svh[col]);
            out_f32[size_t(r) * m.n + col] = val;
            out_bf16[size_t(r) * m.n + col] = f32_to_bf16_rne(val);
        }
    }
}

int choose_splits(int pk, int pn) {
    int splits = 1;
    while (splits < 16 && (pn / 64) * splits < 128 && (pk / 128) % (2 * splits) == 0)
        splits *= 2;
    return splits;
}

bool check_linear_case(int rows, int k, int n, int bits, bool use_expanded, bool f32_mode,
                       int splits_override, uint32_t seed) {
    SynthMatrix m(k, n, bits, seed);
    std::mt19937 rng(seed ^ 0x9e3779b9u);
    std::vector<uint16_t> input(size_t(rows) * k);
    for (auto &x : input)
        x = f32_to_bf16_rne((int(rng() % 201) - 100) * 0.02f);

    const int splits = splits_override > 0 ? splits_override : choose_splits(m.pk, m.pn);
    GpuBufs mem;
    auto *d_in = mem.copy(input);
    auto *d_suh = mem.copy(m.suh);
    auto *d_svh = mem.copy(m.svh);
    auto *d_tr = reinterpret_cast<const uint32_t *>(mem.copy(m.trellis));
    auto *d_codes = mem.alloc<int8_t>(size_t(rows) * m.pk);
    auto *d_scales = mem.alloc<float>(size_t(rows) * (m.pk / 128));
    auto *d_partial = mem.alloc<float>(size_t(rows) * m.pn * splits);
    auto *d_out = mem.alloc<uint16_t>(size_t(rows) * n);
    auto *d_f32 = f32_mode ? mem.alloc<float>(size_t(rows) * n) : nullptr;
    auto *d_exp = use_expanded ? mem.alloc<int8_t>(size_t(m.pk) * m.pn) : nullptr;
    if (!d_in || !d_suh || !d_svh || !d_tr || !d_codes || !d_scales || !d_partial || !d_out ||
        (f32_mode && !d_f32) || (use_expanded && !d_exp))
        return false;

    auto st = shelf_hy4_linear_workspace(d_in, d_suh, d_svh, d_tr, d_codes, d_scales, d_partial,
                                         d_out, rows, k, n, m.pk, m.pn, bits, nullptr, splits, d_exp, d_f32);
    if (st != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
        std::fprintf(stderr, "launch failed rows=%d k=%d n=%d bits=%d exp=%d f32=%d splits=%d err=%d\n",
                     rows, k, n, bits, int(use_expanded), int(f32_mode), splits, int(st));
        return false;
    }

    const int check_rows = std::min(rows, 8);
    std::vector<int> sample_rows;
    if (rows <= check_rows) {
        for (int r = 0; r < rows; ++r)
            sample_rows.push_back(r);
    } else {
        sample_rows = {0, 1, rows / 3, rows / 2, rows - 3, rows - 2, rows - 1};
    }

    std::vector<uint16_t> sample_in(sample_rows.size() * k);
    for (size_t idx = 0; idx < sample_rows.size(); ++idx)
        std::memcpy(sample_in.data() + idx * k, input.data() + size_t(sample_rows[idx]) * k, k * sizeof(uint16_t));

    std::vector<float> ref_f32;
    std::vector<uint16_t> ref_bf16;
    cpu_linear_ref(sample_in, m, int(sample_rows.size()), ref_f32, ref_bf16);

    float max_abs = 0.f;
    float max_rel = 0.f;
    size_t bf16_ulp_gt1 = 0;
    size_t f32_bad = 0;

    if (f32_mode) {
        std::vector<float> got(size_t(rows) * n);
        if (hipMemcpy(got.data(), d_f32, got.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (size_t idx = 0; idx < sample_rows.size(); ++idx) {
            const int r = sample_rows[idx];
            for (int c = 0; c < n; ++c) {
                const float g = got[size_t(r) * n + c];
                const float ref = ref_f32[idx * n + c];
                if (!std::isfinite(g))
                    return false;
                const float diff = std::fabs(g - ref);
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, diff / std::max(std::fabs(ref), 1.0f));
                if (diff > 5e-5f + 1e-4f * std::fabs(ref))
                    ++f32_bad;
            }
        }
    } else {
        std::vector<uint16_t> got(size_t(rows) * n);
        if (hipMemcpy(got.data(), d_out, got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (size_t idx = 0; idx < sample_rows.size(); ++idx) {
            const int r = sample_rows[idx];
            for (int c = 0; c < n; ++c) {
                const uint16_t gb = got[size_t(r) * n + c];
                const uint16_t rb = ref_bf16[idx * n + c];
                const float g = bf16_to_f32(gb);
                const float ref = ref_f32[idx * n + c];
                if (!std::isfinite(g))
                    return false;
                const float diff = std::fabs(g - ref);
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, diff / std::max(std::fabs(ref), 1e-3f));
                const int ulp = std::abs(int(gb) - int(rb));
                if (ulp > 1)
                    ++bf16_ulp_gt1;
            }
        }
    }

    const bool ok = f32_mode ? (f32_bad == 0 && max_abs < 1e-4f)
                             : (bf16_ulp_gt1 == 0 && max_rel < 1e-2f);
    std::printf("linear bits=%d rows=%d k=%d n=%d splits=%d exp=%d f32=%d max_abs=%.6g max_rel=%.6g bad=%zu %s\n",
                bits, rows, k, n, splits, int(use_expanded), int(f32_mode), max_abs, max_rel,
                f32_mode ? f32_bad : bf16_ulp_gt1, ok ? "OK" : "FAIL");
    return ok;
}

bool check_shared_gate_up_5bit(int bits) {
    constexpr int k = 3072, n = 1536;
    SynthMatrix gate(k, n, bits, uint32_t(1000 + bits));
    SynthMatrix up(k, n, bits, uint32_t(2000 + bits));

    GpuBufs mem;
    auto *d_g_suh = mem.copy(gate.suh);
    auto *d_g_svh = mem.copy(gate.svh);
    auto *d_g_tr = reinterpret_cast<const uint32_t *>(mem.copy(gate.trellis));
    auto *d_u_suh = mem.copy(up.suh);
    auto *d_u_svh = mem.copy(up.svh);
    auto *d_u_tr = reinterpret_cast<const uint32_t *>(mem.copy(up.trellis));
    Hy4ExpertProjection gp{d_g_suh, d_g_svh, d_g_tr, uint64_t(bits), k, n};
    Hy4ExpertProjection up_p{d_u_suh, d_u_svh, d_u_tr, uint64_t(bits), k, n};
    if (!d_g_suh || !d_g_svh || !d_g_tr || !d_u_suh || !d_u_svh || !d_u_tr)
        return false;

    for (int rows : {1, 3, 4, 5, 6, 7, 16}) {
        std::mt19937 rng(uint32_t(3000 + rows * 37 + bits));
        std::vector<uint16_t> input(size_t(rows) * k);
        for (auto &x : input)
            x = f32_to_bf16_rne((int(rng() % 201) - 100) * 0.02f);

        auto *d_in = mem.copy(input);
        auto *d_partial = mem.alloc<float>(size_t(2 * 8 * rows * n));
        auto *d_out = mem.alloc<uint16_t>(size_t(rows) * n);
        auto *d_codes = mem.alloc<int8_t>(size_t(rows) * k);
        auto *d_scales = mem.alloc<float>(size_t(rows) * (k / 128));
        auto *d_ref_g = mem.alloc<uint16_t>(size_t(rows) * n);
        auto *d_ref_u = mem.alloc<uint16_t>(size_t(rows) * n);
        if (!d_in || !d_partial || !d_out || !d_codes || !d_scales || !d_ref_g || !d_ref_u)
            return false;

        if (shelf_hy4_shared_gate_up(d_in, gp, up_p, d_partial, d_out, rows, nullptr) != hipSuccess ||
            shelf_hy4_linear_workspace(d_in, d_g_suh, d_g_svh, d_g_tr, d_codes, d_scales, d_partial, d_ref_g,
                                       rows, k, n, k, n, bits, nullptr, 8, nullptr) != hipSuccess ||
            shelf_hy4_linear_workspace(d_in, d_u_suh, d_u_svh, d_u_tr, d_codes, d_scales, d_partial, d_ref_u,
                                       rows, k, n, k, n, bits, nullptr, 8, nullptr) != hipSuccess ||
            hipStreamSynchronize(nullptr) != hipSuccess)
            return false;

        std::vector<uint16_t> got(size_t(rows) * n), hg(size_t(rows) * n), hu(size_t(rows) * n);
        if (hipMemcpy(got.data(), d_out, got.size() * 2, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(hg.data(), d_ref_g, hg.size() * 2, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(hu.data(), d_ref_u, hu.size() * 2, hipMemcpyDeviceToHost) != hipSuccess)
            return false;

        size_t diff = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const float a = bf16_to_f32(hg[i]);
            const float b = bf16_to_f32(hu[i]);
            const uint16_t want = f32_to_bf16_rne(round_bf16_host(a / (1.f + std::exp(-a))) * b);
            if (got[i] != want)
                ++diff;
        }
        std::printf("shared_gate_up bits=%d rows=%d bit_diff=%zu/%zu %s\n",
                    bits, rows, diff, got.size(), diff == 0 ? "OK" : "FAIL");
        if (diff != 0)
            return false;
    }
    return true;
}

bool check_persistent_shared_5bit() {
    constexpr int k_s = 3072, n_s = 1536;
    SynthMatrix sg(k_s, n_s, 5, 4101);
    SynthMatrix su(k_s, n_s, 5, 4102);
    SynthMatrix sd(n_s, k_s, 5, 4103);

    std::vector<SynthMatrix> eg, eu, ed;
    eg.reserve(16);
    eu.reserve(16);
    ed.reserve(16);
    for (int e = 0; e < 16; ++e) {
        const int eb = (e % 3 == 0) ? 3 : 4;
        eg.emplace_back(1536, 1536, eb, uint32_t(5000 + e * 3));
        eu.emplace_back(1536, 1536, eb, uint32_t(5001 + e * 3));
        ed.emplace_back(1536, 1536, eb, uint32_t(5002 + e * 3));
    }

    std::mt19937 rng(6001);
    std::vector<uint16_t> x(k_s), latent(1536);
    for (auto &v : x)
        v = f32_to_bf16_rne((int(rng() % 201) - 100) * 0.02f);
    for (auto &v : latent)
        v = f32_to_bf16_rne((int(rng() % 201) - 100) * 0.02f);

    GpuBufs mem;
    auto make_proj = [&](const SynthMatrix &m) -> Hy4ExpertProjection {
        return {mem.copy(m.suh), mem.copy(m.svh),
                reinterpret_cast<const uint32_t *>(mem.copy(m.trellis)), uint64_t(m.bits), m.k, m.n};
    };
    Hy4SharedExpert shared{make_proj(sg), make_proj(su), make_proj(sd)};
    std::vector<Hy4ExpertProjection> host_experts(16 * 3);
    for (int e = 0; e < 16; ++e) {
        host_experts[e * 3 + 0] = make_proj(eg[e]);
        host_experts[e * 3 + 1] = make_proj(eu[e]);
        host_experts[e * 3 + 2] = make_proj(ed[e]);
    }
    Hy4PersistentWork host_work{};
    for (int j = 0; j < 16; ++j)
        host_work.routes[j] = {0, j, 0.25f};

    auto *d_x = mem.copy(x);
    auto *d_lat = mem.copy(latent);
    auto *d_experts = mem.copy(host_experts);
    auto *d_work = mem.alloc<Hy4PersistentWork>(1);
    auto *d_routed = mem.alloc<uint16_t>(1536);
    auto *d_shared = mem.alloc<uint16_t>(k_s);
    if (!d_x || !d_lat || !d_experts || !d_work || !d_routed || !d_shared ||
        hipMemcpy(d_work, &host_work, sizeof(host_work), hipMemcpyHostToDevice) != hipSuccess)
        return false;

    if (persistent_experts(d_x, d_lat, d_experts, shared, d_work, d_routed, d_shared, nullptr) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess)
        return false;

    auto *d_partial = mem.alloc<float>(size_t(2 * 8 * 3072));
    auto *d_act = mem.alloc<uint16_t>(n_s);
    auto *d_codes = mem.alloc<int8_t>(k_s);
    auto *d_scales = mem.alloc<float>(24);
    auto *d_ref_shared = mem.alloc<uint16_t>(k_s);
    if (!d_partial || !d_act || !d_codes || !d_scales || !d_ref_shared ||
        shelf_hy4_shared_gate_up(d_x, shared.gate, shared.up, d_partial, d_act, 1, nullptr) != hipSuccess ||
        shelf_hy4_linear_workspace(d_act, shared.down.suh, shared.down.svh, shared.down.trellis,
                                   d_codes, d_scales, d_partial, d_ref_shared, 1, n_s, k_s, n_s, k_s, 5,
                                   nullptr, 4, nullptr) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess)
        return false;

    std::vector<uint16_t> got(k_s), ref(k_s);
    if (hipMemcpy(got.data(), d_shared, k_s * 2, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(ref.data(), d_ref_shared, k_s * 2, hipMemcpyDeviceToHost) != hipSuccess)
        return false;

    size_t diff = 0;
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != ref[i])
            ++diff;
    std::printf("persistent_shared_5bit bit_diff=%zu/%zu %s\n", diff, got.size(), diff == 0 ? "OK" : "FAIL");
    return diff == 0;
}

bool check_fold_kv(int n, int bits, uint32_t seed) {
    SynthMatrix m(512, n, bits, seed);
    GpuBufs mem;
    auto *d_tr = reinterpret_cast<const uint32_t *>(mem.copy(m.trellis));
    auto *d_svh = mem.copy(m.svh);
    auto *d_out = mem.alloc<_Float16>(size_t(n) * 512);
    if (!d_tr || !d_svh || !d_out)
        return false;

    if (shelf_hy4_fold_kv_weight(d_tr, d_svh, d_out, n, bits, nullptr) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess)
        return false;

    std::vector<_Float16> got(size_t(n) * 512);
    if (hipMemcpy(got.data(), d_out, got.size() * sizeof(_Float16), hipMemcpyDeviceToHost) != hipSuccess)
        return false;

    constexpr float gs = shelf::quantization::exl3::kExl3Int8GridStep;
    float max_abs = 0.f;
    size_t fp16_ulp_gt1 = 0;
    for (int k : {0, 1, 7, 8, 15, 16, 127, 255, 511}) {
        for (int b = 0; b < n; b += 128) {
            float buf[128];
            for (int i = 0; i < 128; ++i)
                buf[i] = float(m.decoded[size_t(b + i) * 512 + k]) * gs;
            fwht128_host(buf);
            for (int i = 0; i < 128; ++i) {
                const int out = b + i;
                const float want_f = buf[i] * f16_to_f32(m.svh[out]);
                const uint16_t want_h = f32_to_f16(want_f);
                const uint16_t got_h = std::bit_cast<uint16_t>(got[size_t(out) * 512 + k]);
                const float diff = std::fabs(f16_to_f32(got_h) - f16_to_f32(want_h));
                max_abs = std::max(max_abs, diff);
                if (std::abs(int(got_h) - int(want_h)) > 1)
                    ++fp16_ulp_gt1;
            }
        }
    }
    const bool ok = fp16_ulp_gt1 == 0 && max_abs < 1e-2f;
    std::printf("fold_kv bits=%d n=%d max_abs=%.6g ulp_gt1=%zu %s\n",
                bits, n, max_abs, fp16_ulp_gt1, ok ? "OK" : "FAIL");
    return ok;
}

bool check_invalid_bits_rejected() {
    GpuBufs mem;
    auto *d_u16 = mem.alloc<uint16_t>(3072);
    auto *d_u32 = mem.alloc<uint32_t>(3072);
    auto *d_i8 = mem.alloc<int8_t>(3072);
    auto *d_f32 = mem.alloc<float>(3072);
    auto *d_f16 = mem.alloc<_Float16>(128 * 512);
    if (!d_u16 || !d_u32 || !d_i8 || !d_f32 || !d_f16)
        return false;
    for (int bad : {0, 1, 2, 7, 8}) {
        if (shelf_hy4_linear_workspace(d_u16, d_u16, d_u16, d_u32, d_i8, d_f32, d_f32, d_u16,
                                       1, 128, 128, 128, 128, bad, nullptr, 1, nullptr) != hipErrorInvalidValue)
            return false;
        if (shelf_hy4_linear_fused_gemm(d_u16, d_u16, d_u16, d_u32, d_f32, d_u16,
                                        1, 128, 128, 128, 128, bad, 1, nullptr) != hipErrorInvalidValue)
            return false;
        if (shelf_hy4_fold_kv_weight(d_u32, d_u16, d_f16, 128, bad, nullptr) != hipErrorInvalidValue)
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

    bool ok = true;
    ok = check_invalid_bits_rejected() && ok;

    ok = check_linear_case(1, 3072, 1024, 5, false, false, 0, 101) && ok;
    ok = check_linear_case(1, 3072, 1024, 5, false, false, 1, 102) && ok;
    ok = check_linear_case(1, 3072, 576, 5, false, false, 0, 103) && ok;
    ok = check_linear_case(1, 4096, 3072, 5, false, true, 0, 104) && ok;
    ok = check_linear_case(4, 1024, 4096, 5, false, false, 1, 105) && ok;
    ok = check_linear_case(6, 3072, 1536, 5, false, false, 8, 106) && ok;
    ok = check_linear_case(16, 3072, 576, 5, false, false, 1, 107) && ok;
    ok = check_linear_case(16, 1536, 3072, 5, false, false, 4, 108) && ok;
    ok = check_linear_case(17, 3072, 1024, 5, false, false, 0, 109) && ok;
    ok = check_linear_case(32, 3072, 1536, 5, false, false, 0, 110) && ok;
    ok = check_linear_case(64, 1024, 4096, 5, false, false, 1, 111) && ok;
    ok = check_linear_case(128, 1536, 3072, 5, false, true, 0, 112) && ok;
    ok = check_linear_case(256, 3072, 1024, 5, true, false, 0, 113) && ok;
    ok = check_linear_case(256, 3072, 576, 5, true, false, 0, 114) && ok;
    ok = check_linear_case(512, 1536, 3072, 5, true, true, 0, 115) && ok;
    ok = check_linear_case(2048, 3072, 1536, 5, true, false, 0, 116) && ok;

    ok = check_linear_case(2, 637, 259, 5, false, false, 3, 117) && ok;
    ok = check_linear_case(255, 637, 259, 5, false, true, 3, 118) && ok;
    ok = check_linear_case(257, 637, 259, 5, true, false, 1, 119) && ok;
    ok = check_linear_case(256, 637, 259, 5, true, false, 3, 120) && ok;

    ok = check_linear_case(1, 3072, 1024, 4, false, false, 0, 201) && ok;
    ok = check_linear_case(6, 3072, 1536, 4, false, false, 8, 202) && ok;
    ok = check_linear_case(256, 3072, 1024, 4, true, false, 0, 203) && ok;

    ok = check_shared_gate_up_5bit(5) && ok;
    ok = check_shared_gate_up_5bit(4) && ok;
    ok = check_persistent_shared_5bit() && ok;

    ok = check_fold_kv(14336, 5, 301) && ok;
    ok = check_fold_kv(7168, 5, 302) && ok;
    ok = check_fold_kv(7168, 4, 303) && ok;

    return ok ? 0 : 1;
}
