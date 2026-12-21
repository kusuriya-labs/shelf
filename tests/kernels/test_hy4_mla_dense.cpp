#include <shelf/models/hy4_flash/kernels/attention.h>
#include <shelf/models/hy4_flash/kernels/linear.h>
#include <shelf/models/hy4_flash/kernels/mla_prefill.h>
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
        if (hipMalloc(&p, std::max<size_t>(1, n) * sizeof(T)) != hipSuccess)
            return nullptr;
        ptrs.push_back(p);
        return p;
    }
    template <class T>
    T *copy(const std::vector<T> &v) {
        T *p = alloc<T>(v.size());
        if (!p || (!v.empty() && hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess))
            return nullptr;
        return p;
    }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u)
        return (u & 0x007FFFFFu) != 0u ? 0x7FC0u : uint16_t(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}

float f16_to_f32(uint16_t b) {
    return static_cast<float>(std::bit_cast<_Float16>(b));
}

float round_bf16_host(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

void fwht_host(float *x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

float sign_of_host(uint32_t index, uint32_t salt) {
    uint32_t x = index * 2654435761u + salt * 40503u + 12345u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x & 1u) != 0u ? -1.0f : 1.0f;
}

bool check_prefill_wmma_fused() {
    struct Case {
        uint32_t rows, k, out_w, pad_n;
        bool f32;
        uint32_t splits = 1;
    };
    const std::vector<Case> cases = {
        {1u, 128u, 128u, 128u, false},
        {7u, 256u, 128u, 128u, true},
        {15u, 256u, 193u, 256u, false},
        {16u, 384u, 256u, 256u, false},
        {63u, 512u, 576u, 640u, false},
        {64u, 512u, 577u, 640u, true},
        {127u, 1536u, 1536u, 1536u, false},
        {257u, 1536u, 576u, 640u, false},
        {512u, 3072u, 1536u, 1536u, false, 8},
        {513u, 2048u, 3072u, 3072u, true, 2},
        {1024u, 1536u, 2048u, 2048u, false, 4},
        {2048u, 2048u, 193u, 256u, true, 16},
        {4096u, 384u, 128u, 128u, false, 3},
    };
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    std::mt19937 rng(135u);
    for (const auto &c : cases) {
        const uint32_t groups = c.k / 128u;
        std::vector<int8_t> codes(size_t(c.rows) * c.k);
        std::vector<float> scales(size_t(c.rows) * groups);
        std::vector<int8_t> weights(size_t(c.pad_n) * c.k);
        std::vector<uint16_t> svh(c.out_w);
        for (auto &v : codes)
            v = int8_t(int(rng() % 255) - 127);
        for (auto &s : scales)
            s = (float(rng() % 100) + 1.f) * 0.001f;
        for (auto &w : weights)
            w = int8_t(int(rng() % 255) - 127);
        for (auto &h : svh)
            h = std::bit_cast<uint16_t>(_Float16((int(rng() % 33) - 16) * 0.0625f));

        svh[1] = 0x7c00u;
        svh[2] = 0x7e00u;
        GpuBufs mem;
        auto *dc = mem.copy(codes);
        auto *ds = mem.copy(scales);
        auto *dw = mem.copy(weights);
        const bool unaligned = c.out_w % 2 != 0;
        std::vector<uint16_t> padded_svh(unaligned ? 1 : 0, 0);
        padded_svh.insert(padded_svh.end(), svh.begin(), svh.end());
        auto *dsvh_base = mem.copy(padded_svh);
        auto *dsvh = dsvh_base ? dsvh_base + unaligned : nullptr;
        auto *dy_ref = mem.alloc<float>(size_t(c.splits) * c.rows * c.pad_n);
        auto *dbf_out = c.f32 ? nullptr : mem.alloc<uint16_t>(size_t(c.rows) * c.out_w + unaligned);
        auto *df32_out = c.f32 ? mem.alloc<float>(size_t(c.rows) * c.out_w + unaligned) : nullptr;
        if (dbf_out) dbf_out += unaligned;
        if (df32_out) df32_out += unaligned;
        if (!dc || !ds || !dw || !dsvh || !dy_ref || (!dbf_out && !df32_out))
            return false;

        auto st1 = shelf_hy4_prefill_wmma(dc, ds, c.k, groups * sizeof(float), dw, dy_ref,
                                          c.rows, c.pad_n, c.k, nullptr, c.splits);
        auto st2 = shelf_hy4_prefill_wmma_fused(dc, ds, c.k, groups * sizeof(float), dw, dsvh,
                                                dbf_out, df32_out, c.rows, c.out_w, c.pad_n, c.k, nullptr, c.splits);
        if (st1 != hipSuccess || st2 != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess)
            return false;

        std::vector<float> hy_ref(size_t(c.splits) * c.rows * c.pad_n);
        if (hipMemcpy(hy_ref.data(), dy_ref, hy_ref.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
            return false;

        std::vector<float> expected_f32(size_t(c.rows) * c.out_w);
        std::vector<uint16_t> expected_bf16(size_t(c.rows) * c.out_w);
        for (uint32_t r = 0; r < c.rows; ++r) {
            for (uint32_t blk = 0; blk < c.pad_n; blk += 128u) {
                float buf[128];
                std::memcpy(buf, hy_ref.data() + size_t(r) * c.pad_n + blk, sizeof(buf));
                for (uint32_t split = 1; split < c.splits; ++split)
                    for (uint32_t j = 0; j < 128; ++j)
                        buf[j] += hy_ref[(size_t(split) * c.rows + r) * c.pad_n + blk + j];
                fwht_host(buf, 128);
                for (uint32_t j = 0; j < 128u && blk + j < c.out_w; ++j) {
                    float val = buf[j] * kInvSqrt128 * f16_to_f32(svh[blk + j]);
                    expected_f32[size_t(r) * c.out_w + blk + j] = val;
                    expected_bf16[size_t(r) * c.out_w + blk + j] = f32_to_bf16(val);
                }
            }
        }

        if (c.f32) {
            std::vector<float> actual(size_t(c.rows) * c.out_w);
            if (hipMemcpy(actual.data(), df32_out, actual.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
                return false;
            for (size_t i = 0; i < actual.size(); ++i) {
                if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected_f32[i]) &&
                    !(std::isnan(actual[i]) && std::isnan(expected_f32[i]))) {
                    std::fprintf(stderr, "f32 row=%zu col=%zu got=%a expected=%a\n",
                                 i / c.out_w, i % c.out_w, actual[i], expected_f32[i]);
                    return false;
                }
            }
        } else {
            std::vector<uint16_t> actual(size_t(c.rows) * c.out_w);
            if (hipMemcpy(actual.data(), dbf_out, actual.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
                return false;
            auto mismatch = std::mismatch(actual.begin(), actual.end(), expected_bf16.begin());
            if (mismatch.first != actual.end()) {
                size_t i = size_t(mismatch.first - actual.begin());
                std::fprintf(stderr, "bf16 row=%zu col=%zu splits=%u got=%04x expected=%04x\n",
                             i / c.out_w, i % c.out_w, c.splits, *mismatch.first, *mismatch.second);
                return false;
            }
        }
        std::printf("prefill_wmma rows=%u k=%u width=%u splits=%u exact\n", c.rows, c.k, c.out_w, c.splits);
    }
    return true;
}

bool check_kv_unpack_fused() {
    static constexpr float kLevels[16] = {
        -2.73258948f, -2.06901717f, -1.61804640f, -1.25623119f,
        -0.94234043f, -0.65675914f, -0.38804829f, -0.12839504f,
         0.12839504f,  0.38804829f,  0.65675914f,  0.94234043f,
         1.25623119f,  1.61804640f,  2.06901717f,  2.73258948f};
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    std::mt19937 rng(777u);
    const int cache_tokens = 16384;
    const int fresh_tokens = 37;
    std::vector<uint8_t> cache(size_t(cache_tokens) * 294);
    std::vector<uint8_t> fresh(size_t(fresh_tokens) * 294);
    auto fill_recs = [&](std::vector<uint8_t> &buf, int n) {
        for (int r = 0; r < n; ++r) {
            uint8_t *p = buf.data() + size_t(r) * 294;
            for (int j = 0; j < 294; ++j)
                p[j] = uint8_t(rng() & 255u);
            auto put_h = [&](int off, float val) {
                uint16_t h = std::bit_cast<uint16_t>(_Float16(val));
                p[off] = uint8_t(h & 255u);
                p[off + 1] = uint8_t(h >> 8);
            };
            put_h(128, (float(rng() % 50) + 1.f) * 0.02f);
            put_h(258, (float(rng() % 50) + 1.f) * 0.02f);
            put_h(292, (float(rng() % 50) + 1.f) * 0.02f);
        }
    };
    fill_recs(cache, cache_tokens);
    fill_recs(fresh, fresh_tokens);

    std::vector<uint16_t> suh(512);
    for (auto &x : suh)
        x = std::bit_cast<uint16_t>(_Float16(rng() % 2 ? 1.f : -1.f));

    std::vector<int> ids{0, 17, 255, 299, cache_tokens - 1, cache_tokens, cache_tokens + 36,
                         -1, 42, cache_tokens + fresh_tokens};
    while (ids.size() < 4097)
        ids.push_back(int(rng() % (cache_tokens + fresh_tokens)));
    const int rows = int(ids.size());

    GpuBufs mem;
    auto *d_cache = mem.copy(cache);
    auto *d_fresh = mem.copy(fresh);
    auto *d_ids = mem.copy(ids);
    std::vector<uint16_t> padded_suh(1, 0);
    padded_suh.insert(padded_suh.end(), suh.begin(), suh.end());
    auto *d_suh_storage = mem.copy(padded_suh);
    auto *d_suh = d_suh_storage ? d_suh_storage + 1 : nullptr;
    auto *d_lat_storage = mem.alloc<_Float16>(size_t(rows) * 512 + 1);
    auto *d_lat = d_lat_storage ? d_lat_storage + 1 : nullptr;
    auto *d_rot = mem.alloc<uint16_t>(size_t(rows) * 64);
    if (!d_cache || !d_fresh || !d_ids || !d_suh || !d_lat || !d_rot)
        return false;

    unpack_attention_kv(d_cache, d_fresh, d_ids, 0, cache_tokens, cache_tokens, d_suh, d_lat,
                        nullptr, false, 0, fresh_tokens, nullptr, rows, nullptr, nullptr, d_rot);
    if (hipStreamSynchronize(nullptr) != hipSuccess)
        return false;

    std::vector<_Float16> h_lat(size_t(rows) * 512);
    std::vector<uint16_t> h_rot(size_t(rows) * 64);
    if (hipMemcpy(h_lat.data(), d_lat, h_lat.size() * sizeof(_Float16), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_rot.data(), d_rot, h_rot.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
        return false;

    float max_lat_err = 0.f, max_rot_err = 0.f;
    size_t adjacent_lat = 0;
    for (int r = 0; r < rows; ++r) {
        int id = ids[r];
        if (id < 0 || id >= cache_tokens + fresh_tokens) {
            for (int c = 0; c < 512; ++c)
                if (float(h_lat[size_t(r) * 512 + c]) != 0.f)
                    return false;
            for (int c = 0; c < 64; ++c)
                if (h_rot[size_t(r) * 64 + c] != 0)
                    return false;
            continue;
        }
        const uint8_t *rec = id >= cache_tokens ? fresh.data() + size_t(id - cache_tokens) * 294
                                                : cache.data() + size_t(id) * 294;
        uint16_t decoded[512];
        for (int sub = 0; sub < 2; ++sub) {
            const uint8_t *src = rec + sub * 130;
            float sc = f16_to_f32(uint16_t(src[128]) | (uint16_t(src[129]) << 8));
            float buf[256];
            for (int c = 0; c < 256; ++c) {
                int code = (src[c >> 1] >> (4 * (c & 1))) & 15;
                buf[c] = kLevels[code] * sc;
            }
            fwht_host(buf, 256);
            for (int c = 0; c < 256; ++c)
                decoded[sub * 256 + c] = f32_to_bf16((buf[c] / 16.f) * sign_of_host(c, 29));
        }
        for (int blk = 0; blk < 4; ++blk) {
            float v[128];
            for (int c = 0; c < 128; ++c)
                v[c] = bf16_to_f32(decoded[blk * 128 + c]) * f16_to_f32(suh[blk * 128 + c]);
            fwht_host(v, 128);
            float peak = 0.f;
            for (int c = 0; c < 128; ++c) {
                v[c] *= kInvSqrt128;
                peak = std::max(peak, std::fabs(v[c]));
            }
            float qs = peak / 127.f;
            for (int c = 0; c < 128; ++c) {
                _Float16 ref = qs ? _Float16(std::nearbyintf(v[c] / qs) * qs) : _Float16(0.f);
                _Float16 got = h_lat[size_t(r) * 512 + blk * 128 + c];
                if (!std::isfinite(float(got)))
                    return false;
                if (got != ref) {
                    int delta = int(std::bit_cast<uint16_t>(got)) - int(std::bit_cast<uint16_t>(ref));
                    if (std::abs(delta) != 1 || std::signbit(float(got)) != std::signbit(float(ref)))
                        return false;
                    ++adjacent_lat;
                    max_lat_err = std::max(max_lat_err, std::fabs(float(got) - float(ref)));
                }
            }
        }
        const uint8_t *rsrc = rec + 260;
        float rsc = f16_to_f32(uint16_t(rsrc[32]) | (uint16_t(rsrc[33]) << 8));
        float rbuf[64];
        for (int c = 0; c < 64; ++c) {
            int code = (rsrc[c >> 1] >> (4 * (c & 1))) & 15;
            rbuf[c] = kLevels[code] * rsc;
        }
        fwht_host(rbuf, 64);
        for (int c = 0; c < 64; ++c) {
            float ref = bf16_to_f32(f32_to_bf16((rbuf[c] / 8.f) * sign_of_host(c, 11)));
            float got = bf16_to_f32(h_rot[size_t(r) * 64 + c]);
            if (!std::isfinite(got)) return false;
            max_rot_err = std::max(max_rot_err, std::fabs(got - ref));
        }
    }
    const int stride = 31;
    std::vector<int> slot{1, 0}, position{17, 23};
    auto *d_slot = mem.copy(slot);
    auto *d_position = mem.copy(position);
    auto *d_batch = mem.alloc<_Float16>(2 * stride * 512);
    auto *d_brot = mem.alloc<uint16_t>(2 * stride * 64);
    if (!d_slot || !d_position || !d_batch || !d_brot)
        return false;
    const std::vector<int32_t> pages{2, 3};
    auto *d_pages = mem.copy(pages);
    if (!d_pages)
        return false;
    for (bool sliding : {false, true}) {
        unpack_attention_kv_batch(d_cache, d_fresh, d_slot, d_position, stride, stride,
                                  d_suh, d_batch, sliding, 1, sliding ? d_pages : nullptr, 1, 2, nullptr, d_brot);
        for (size_t r = 0; r < slot.size(); ++r) {
            auto *d_expected = mem.alloc<_Float16>(stride * 512);
            auto *d_erot = mem.alloc<uint16_t>(stride * 64);
            if (!d_expected || !d_erot)
                return false;
            unpack_attention_kv(d_cache + size_t(slot[r]) * stride * 294, d_fresh + r * 294, nullptr,
                                0, position[r], stride, d_suh, d_expected, nullptr, false, 0, 1,
                                nullptr, stride, nullptr, nullptr, d_erot);
            auto equal = [](const void *a, const void *b, size_t bytes) {
                std::vector<uint8_t> lhs(bytes), rhs(bytes);
                return hipMemcpy(lhs.data(), a, bytes, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(rhs.data(), b, bytes, hipMemcpyDeviceToHost) == hipSuccess && lhs == rhs;
            };
            if (!equal(d_expected, d_batch + r * stride * 512, stride * 512 * 2) ||
                !equal(d_erot, d_brot + r * stride * 64, stride * 64 * 2))
                return false;
        }
    }
    std::printf("kv_unpack_fused rows=%d adjacent_fp16=%zu max_lat_err=%.6g max_rot_err=%.6g\n",
                rows, adjacent_lat, max_lat_err, max_rot_err);
    return max_rot_err == 0.f;
}

bool check_mla_absorbed_case(int rows, int heads, int kv_tokens, int stride, bool contiguous, bool sliding,
                             bool sink_fp32, bool batch_mode, float val_scale = 0.05f, int past = 0, bool masked = false) {
    std::mt19937 rng(uint32_t(rows * 13 + heads * 37 + stride * 7 + (contiguous ? 1 : 0) + (sliding ? 2 : 0) +
                              (batch_mode ? 5 : 0)));
    const int input_rows = batch_mode ? (rows * stride) : kv_tokens;
    std::vector<_Float16> input(size_t(input_rows) * 512);
    std::vector<_Float16> query(size_t(rows) * heads * 512);
    std::vector<uint16_t> rotary(size_t(input_rows) * 64);
    std::vector<uint16_t> q(size_t(rows) * heads * 256);
    std::vector<float> sinks_f32(heads);
    std::vector<uint16_t> sinks_bf16(heads);
    for (auto &v : input)
        v = _Float16((int(rng() % 21) - 10) * val_scale);
    for (auto &v : query)
        v = _Float16((int(rng() % 21) - 10) * val_scale);
    for (auto &v : rotary)
        v = f32_to_bf16((int(rng() % 21) - 10) * val_scale);
    for (auto &v : q)
        v = f32_to_bf16((int(rng() % 21) - 10) * val_scale);
    for (int h = 0; h < heads; ++h) {
        sinks_f32[h] = (int(rng() % 11) - 5) * (val_scale > 0.1f ? 2.0f : 0.25f);
        sinks_bf16[h] = f32_to_bf16(sinks_f32[h]);
    }

    std::vector<int> ids(size_t(rows) * stride, -1);
    std::vector<int> row_positions(rows, 0);
    if (batch_mode) {
        for (int r = 0; r < rows; ++r) {
            int pos = std::min(stride - 1, (r * 37 + 13) % std::max(1, stride));
            if (r == rows - 1) pos = stride - 1;
            row_positions[r] = pos;
            int len = sliding ? std::min(pos + 1, 512) : (pos + 1);
            for (int t = 0; t < len; ++t)
                ids[size_t(r) * stride + t] = t;
        }
    } else if (contiguous) {
        int start_pos = past ? past : ((sliding && stride >= 512) ? 600 : 0);
        int base = (sliding && stride >= 512) ? (start_pos - 511) : 0;
        for (int r = 0; r < rows; ++r) {
            int pos = start_pos + r;
            int len = sliding ? std::min(pos + 1, 512) : std::min(pos + 1, stride);
            int first_r = pos + 1 - len;
            for (int t = 0; t < len; ++t)
                ids[size_t(r) * stride + t] = first_r - base + t;
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            int len = std::min(stride, 2045 + (r & 3));
            for (int t = 0; t < len; ++t)
                ids[size_t(r) * stride + t] = int((size_t(r) * 19 + size_t(t) * 7) % kv_tokens);
        }
    }

    if (masked) {
        std::fill_n(ids.begin() + 3 * stride, stride, -1);
        sinks_f32[0] = -INFINITY;
        sinks_bf16[0] = f32_to_bf16(-INFINITY);
    }
    const int pitch = (stride + 15) / 16 * 16;
    GpuBufs mem;
    auto *d_in = mem.copy(input);
    auto *d_q_proj = mem.copy(query);
    auto *d_rot = mem.copy(rotary);
    auto *d_q = mem.copy(q);
    auto *d_ids = mem.copy(ids);
    auto *d_rpos = mem.copy(row_positions);
    auto *d_sinks = sink_fp32 ? static_cast<const void *>(mem.copy(sinks_f32))
                              : static_cast<const void *>(mem.copy(sinks_bf16));
    auto *d_scores = mem.alloc<float>(size_t(rows) * heads * pitch);
    auto *d_probs = mem.alloc<uint16_t>(size_t(rows) * heads * pitch);
    auto *d_vals = mem.alloc<_Float16>(size_t(rows) * heads * 512);
    auto *d_folded = mem.alloc<_Float16>(size_t(heads) * 448 * 512);
    auto *d_gate = mem.alloc<uint16_t>(size_t(rows) * heads * 256);
    auto *d_out = mem.alloc<uint16_t>(size_t(rows) * heads * 256);
    if (!d_in || !d_q_proj || !d_rot || !d_q || !d_ids || !d_rpos || !d_sinks ||
        !d_scores || !d_probs || !d_vals || !d_folded || !d_gate || !d_out)
        return false;

    hipError_t rc = hipSuccess;
    if (batch_mode) {
        std::vector<_Float16> folded(size_t(heads) * 448 * 512);
        for (int h = 0; h < heads; ++h)
            for (int k = 0; k < 192; ++k)
                folded[(size_t(h) * 448 + k) * 512 + k] = 1;
        if (hipMemcpy(d_folded, folded.data(), folded.size() * sizeof(_Float16), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemset(d_gate, 0, size_t(rows) * heads * 256 * 2) != hipSuccess)
            return false;
        rc = shelf_hy4_mla_absorbed_batch(d_q, d_folded, d_rot, d_gate, d_sinks, sink_fp32, d_ids, stride,
                                          d_in, d_q_proj, d_vals, d_scores, d_probs, d_out, rows, heads,
                                          nullptr, d_rpos, sliding);
    } else {
        rc = shelf_hy4_mla_absorbed(d_q, d_folded, d_rot, d_gate, d_sinks, sink_fp32, d_ids, stride,
                                    d_in, d_q_proj, d_vals, d_scores, d_probs, d_out, rows, heads,
                                    nullptr, nullptr, contiguous, sliding, 0, rows, true);
    }
    if (rc != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess)
        return false;

    std::vector<_Float16> h_vals(size_t(rows) * heads * 512);
    if (hipMemcpy(h_vals.data(), d_vals, h_vals.size() * sizeof(_Float16), hipMemcpyDeviceToHost) != hipSuccess)
        return false;

    std::vector<int> sample_rows;
    sample_rows.push_back(0);
    if (rows > 1) sample_rows.push_back(1);
    if (rows > 2) sample_rows.push_back(2);
    if (rows > 3) sample_rows.push_back(3);
    if (rows > 4) sample_rows.push_back(rows / 2);
    if (rows > 5) sample_rows.push_back(rows - 2);
    if (rows > 6) sample_rows.push_back(rows - 1);

    auto *d_ref = mem.alloc<_Float16>(size_t(heads) * 512);
    std::vector<_Float16> ref(size_t(heads) * 512);
    if (!d_ref)
        return false;
    for (int r : sample_rows) {
        size_t kbase = batch_mode ? size_t(r) * stride : 0;
        auto status = shelf_hy4_mla_absorbed(d_q + size_t(r) * heads * 256, d_folded, d_rot + kbase * 64,
                d_gate, d_sinks, sink_fp32, d_ids + size_t(r) * stride, stride, d_in + kbase * 512,
                d_q_proj + size_t(r) * heads * 512, d_ref, d_scores, nullptr, d_out, 1, heads,
                nullptr, nullptr, false, false, 0, 0, true);
        if (status != hipSuccess || hipMemcpy(ref.data(), d_ref, ref.size() * sizeof(_Float16),
                                              hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        if (!std::equal(ref.begin(), ref.end(), h_vals.begin() + size_t(r) * heads * 512)) {
            std::fprintf(stderr, "MLA row parity rows=%d r=%d heads=%d stride=%d sliding=%d batch=%d\n",
                         rows, r, heads, stride, int(sliding), int(batch_mode));
            return false;
        }
    }

    float max_err = 0.f;
    for (int r : sample_rows) {
        int eff = batch_mode ? (sliding ? std::min(row_positions[r] + 1, 512) : row_positions[r] + 1) : stride;
        for (int h = 0; h < heads; ++h) {
            double sink = sink_fp32 ? sinks_f32[h] : bf16_to_f32(sinks_bf16[h]);
            std::vector<double> sc(eff, -INFINITY);
            double peak = sink;
            for (int t = 0; t < eff; ++t) {
                int tok = ids[size_t(r) * stride + t];
                if (tok < 0)
                    continue;
                size_t tok_idx = batch_mode ? (size_t(r) * stride + size_t(tok)) : size_t(tok);
                double dot = 0.0;
                if (batch_mode) {
                    for (int k = 0; k < 192; ++k)
                        dot += double(float(input[tok_idx * 512 + k])) *
                               double(float(_Float16(bf16_to_f32(q[(size_t(r) * heads + h) * 256 + k]))));
                } else {
                    for (int k = 0; k < 512; ++k)
                        dot += double(float(input[tok_idx * 512 + k])) *
                               double(float(query[(size_t(r) * heads + h) * 512 + k]));
                }
                for (int k = 0; k < 64; ++k)
                    dot += double(bf16_to_f32(rotary[tok_idx * 64 + k])) *
                           double(bf16_to_f32(q[(size_t(r) * heads + h) * 256 + 192 + k]));
                sc[t] = double(round_bf16_host(float(dot)) * 0.0625f);
                peak = std::max(peak, sc[t]);
            }
            double sum = peak == -INFINITY ? 1.0 : std::exp(sink - peak);
            std::vector<double> p(eff, 0.0);
            for (int t = 0; t < eff; ++t) {
                if (std::isfinite(sc[t])) {
                    p[t] = std::exp(sc[t] - peak);
                    sum += p[t];
                }
            }
            for (int c = 0; c < 512; c += 17) {
                double acc = 0.0;
                for (int t = 0; t < eff; ++t) {
                    int tok = ids[size_t(r) * stride + t];
                    if (tok < 0)
                        continue;
                    size_t tok_idx = batch_mode ? (size_t(r) * stride + size_t(tok)) : size_t(tok);
                    acc += double(float(_Float16(round_bf16_host(float(p[t] / sum))))) * double(float(input[tok_idx * 512 + c]));
                }
                float got = float(h_vals[(size_t(r) * heads + h) * 512 + c]);
                if (!std::isfinite(got))
                    return false;
                max_err = std::max(max_err, std::fabs(got - float(acc)));
            }
        }
    }
    std::printf("mla_%s rows=%d heads=%d stride=%d contig=%d sliding=%d sink32=%d max_err=%.6g\n",
                batch_mode ? "batch" : "flash", rows, heads, stride, int(contiguous), int(sliding),
                int(sink_fp32), max_err);
    return max_err < 1e-2f;
}

bool check_index_select_tiled() {
    std::mt19937 rng(991u);
    const int total_groups = 5123;
    const int num_pages = (total_groups + 63) / 64;
    const int start = 16384;
    const int rows = 4096, first_row = rows - 69;
    const int stride = total_groups;
    std::vector<uint16_t> q(size_t(rows) * 16 * 128);
    std::vector<uint16_t> w(size_t(rows) * 16);
    std::vector<uint16_t> groups(size_t(num_pages) * 64 * 128);
    for (auto &v : q)
        v = f32_to_bf16((int(rng() % 21) - 10) * 0.05f);
    for (auto &v : w)
        v = f32_to_bf16((int(rng() % 11) + 1) * 0.05f);
    for (auto &v : groups)
        v = f32_to_bf16((int(rng() % 21) - 10) * 0.05f);
    std::fill_n(w.begin() + (first_row + 63) * 16, 16, uint16_t{});
    std::vector<int32_t> page_table(num_pages);
    for (int p = 0; p < num_pages; ++p)
        page_table[p] = num_pages - 1 - p;

    GpuBufs mem;
    auto *dq = mem.copy(q);
    auto *dw = mem.copy(w);
    auto *dg = mem.copy(groups);
    auto *dpt = mem.copy(page_table);
    auto *sc_ref = mem.alloc<float>(index_workspace_floats(rows, stride));
    auto *sc_opt = mem.alloc<float>(index_workspace_floats(rows, stride));
    auto *sel_ref = mem.alloc<int>(size_t(rows) * 511);
    auto *sel_opt = mem.alloc<int>(size_t(rows) * 511);
    if (!dq || !dw || !dg || !dpt || !sc_ref || !sc_opt || !sel_ref || !sel_opt)
        return false;

    for (bool paged : {false, true}) {
        const int32_t *pt = paged ? dpt : nullptr;
        index_select({dq, rows, 16 * 128}, {dw, rows, 16}, dg, first_row, rows - first_row, start, stride,
                     sc_ref, sel_ref, nullptr, false, nullptr, nullptr, pt);
        for (int first = first_row; first < rows; first += 64)
            index_select({dq, rows, 16 * 128}, {dw, rows, 16}, dg, first, std::min(64, rows - first), start, stride,
                         sc_opt, sel_opt + size_t(first - first_row) * 511, nullptr, true, nullptr, nullptr, pt);
        if (hipStreamSynchronize(nullptr) != hipSuccess)
            return false;
        std::vector<int> h_ref(size_t(rows - first_row) * 511), h_opt(h_ref.size());
        if (hipMemcpy(h_ref.data(), sel_ref, h_ref.size() * sizeof(int), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_opt.data(), sel_opt, h_opt.size() * sizeof(int), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (int r = 0; r < rows - first_row; ++r) {
            std::sort(h_ref.begin() + r * 511, h_ref.begin() + (r + 1) * 511);
            std::sort(h_opt.begin() + r * 511, h_opt.begin() + (r + 1) * 511);
        }
        for (int j = 0; j < 511; ++j)
            if (h_opt[63 * 511 + j] != j)
                return false;
        if (h_ref != h_opt) {
            std::fprintf(stderr, "index_select_tiled mismatch paged=%d\n", int(paged));
            return false;
        }
        std::printf("index_select_tiled rows=%d paged=%d exact_topk=OK\n", rows, int(paged));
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
    ok = check_prefill_wmma_fused() && ok;
    ok = check_kv_unpack_fused() && ok;
    ok = check_mla_absorbed_case(17, 8, 256, 256, true, false, false, false) && ok;
    ok = check_mla_absorbed_case(64, 8, 64, 64, true, false, false, false, 0.3f) && ok;
    ok = check_mla_absorbed_case(64, 16, 64, 64, true, true, false, false, 0.3f) && ok;
    ok = check_mla_absorbed_case(65, 16, 600, 512, true, true, true, false, 0.3f) && ok;
    ok = check_mla_absorbed_case(33, 32, 600, 512, true, true, false, false) && ok;
    ok = check_mla_absorbed_case(19, 64, 600, 512, true, true, false, false) && ok;
    ok = check_mla_absorbed_case(17, 8, 3000, 2048, false, false, false, false) && ok;
    ok = check_mla_absorbed_case(17, 16, 3000, 2048, false, false, true, false) && ok;
    ok = check_mla_absorbed_case(17, 32, 3000, 2048, false, false, false, false) && ok;
    ok = check_mla_absorbed_case(7, 8, 600, 512, true, true, false, false) && ok;
    ok = check_mla_absorbed_case(1, 16, 600, 512, true, true, false, false) && ok;
    ok = check_mla_absorbed_case(1, 8, 3000, 2048, false, false, true, false) && ok;
    ok = check_mla_absorbed_case(5, 16, 3000, 2048, false, false, false, false) && ok;
    ok = check_mla_absorbed_case(8, 16, 0, 512, true, true, false, true) && ok;
    ok = check_mla_absorbed_case(4, 8, 0, 700, true, false, true, true) && ok;
    ok = check_mla_absorbed_case(4, 32, 0, 512, true, true, false, true) && ok;
    ok = check_mla_absorbed_case(512, 8, 2048, 2047, true, false, false, false) && ok;
    ok = check_mla_absorbed_case(2048, 8, 16384, 2047, false, false, true, false) && ok;
    ok = check_mla_absorbed_case(4096, 8, 4607, 512, true, true, false, false) && ok;
    ok = check_mla_absorbed_case(17, 8, 2048, 2047, true, false, true, false, 0.05f, 1901, true) && ok;
    ok = check_mla_absorbed_case(17, 8, 4095, 2047, false, false, true, false, 0.05f, 0, true) && ok;
    ok = check_mla_absorbed_case(8, 8, 0, 517, true, false, true, true, 0.05f, 0, true) && ok;
    ok = check_index_select_tiled() && ok;
    return ok ? 0 : 1;
}
