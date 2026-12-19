#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/exl3/exl3_mod4.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("HIP error %d at %s:%d\n", static_cast<int>(e_), __FILE__, __LINE__); return false; } } while (0)

namespace {

namespace kernel = shelf::kernel;
namespace exl3 = shelf::quantization::exl3;

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr uint32_t kRowTile = kernel::kExl3W16A16RowTile;

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f16_bits(float v) {
    const _Float16 h = static_cast<_Float16>(v);
    uint16_t b;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

float f16_value(uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int t = 0; t < 128; ++t)
            if (!(t & h)) {
                const float a = v[t], b = v[t | h];
                v[t] = a + b;
                v[t | h] = a - b;
            }
}

template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { (void)hipMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)); }
    ~Dev() { (void)hipFree(p); }
    Dev(const Dev&) = delete;
};

struct Group {
    uint32_t expert;
    uint32_t rows;
};

struct Case {
    const char* name;
    uint32_t experts, k, n, bits;
    std::vector<Group> groups;  // sorted by expert
    bool fuse;                  // pass expert_group_begin (fused groups of one expert)
    bool token_rows;            // gather the input through row_token
    bool bf16_out;  // n >= 1024 and n % 256 == 0 selects the 2-tile kernel
    bool half = false;
    bool heat_alloc = false;
};

bool run_case(const Case& c, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint32_t k = c.k, n = c.n, bits = c.bits;
    const uint64_t kt = k / 16u, nt = n / 16u;
    const uint64_t trellis_words = kt * nt * 8u * (2u * bits + c.half);  // uint16 per expert
    const uint32_t group_count = static_cast<uint32_t>(c.groups.size());

    std::vector<exl3::RateBlock> table(c.experts + 1);
    for (uint32_t e = 0; e < c.experts; ++e) {
        table[e].rate_x2 = c.heat_alloc ? (e % 2u ? 8u : 6u) : 2u * bits + c.half;
        table[e+1].word_offset = table[e].word_offset + kt * nt * 4u * table[e].rate_x2;
    }
    std::vector<uint16_t> trellis(2u * table.back().word_offset), suh(static_cast<size_t>(c.experts) * k),
        svh(static_cast<size_t>(c.experts) * n);
    for (auto& w : trellis) w = static_cast<uint16_t>(rng());
    for (auto& s : suh) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& s : svh) s = f16_bits(0.5f + std::fabs(nd(rng)));

    // Rows: token plane (token_rows) or group-row plane. Padding rows hold NaN-free garbage that must not leak.
    const uint32_t plane_rows = group_count * kRowTile;
    std::vector<uint16_t> input(static_cast<size_t>(plane_rows) * k);
    for (auto& v : input) v = shelf::f32_to_bf16_rne(nd(rng));
    std::vector<int32_t> row_token(plane_rows, -1);
    std::vector<uint32_t> group_expert(group_count), group_rows(group_count);
    std::vector<uint32_t> expert_begin(c.experts + 1u, 0u);
    // With token rows the plane is token order; scramble the mapping so the gather is exercised.
    std::vector<uint32_t> perm(plane_rows);
    for (uint32_t i = 0; i < plane_rows; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (uint32_t g = 0; g < group_count; ++g) {
        group_expert[g] = c.groups[g].expert;
        group_rows[g] = c.groups[g].rows;
        for (uint32_t r = 0; r < kRowTile; ++r)
            if (r < group_rows[g]) row_token[g * kRowTile + r] = static_cast<int32_t>(perm[g * kRowTile + r]);
        ++expert_begin[c.groups[g].expert + 1u];
    }
    for (uint32_t e = 0; e < c.experts; ++e) expert_begin[e + 1u] += expert_begin[e];

    const size_t out_elems = static_cast<size_t>(plane_rows) * n;
    Dev<uint16_t> d_trellis(trellis.size()), d_suh(suh.size()), d_svh(svh.size()), d_in(input.size());
    Dev<uint32_t> d_ge(group_count), d_gr(group_count), d_gc(1), d_eb(expert_begin.size());
    Dev<int32_t> d_rt(row_token.size());
    Dev<uint8_t> d_out(out_elems * (c.bf16_out ? 2u : 4u));
    HIP_OK(hipMemcpy(d_trellis.p, trellis.data(), trellis.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh.p, suh.data(), suh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh.p, svh.data(), svh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_in.p, input.data(), input.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ge.p, group_expert.data(), group_count * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gr.p, group_rows.data(), group_count * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gc.p, &group_count, 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_eb.p, expert_begin.data(), expert_begin.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_rt.p, row_token.data(), row_token.size() * 4, hipMemcpyHostToDevice));
    kernel::Exl3GroupedArgs args;
    args.trellis = d_trellis.p;
    args.suh = d_suh.p;
    args.svh = d_svh.p;
    args.input = d_in.p;
    args.input_row_stride = k;
    args.output_row_stride = n;
    args.output_dtype = c.bf16_out ? 0u : 1u;
    args.out_features = n;
    args.k = k;
    Dev<exl3::RateBlock> d_table(table.size());
    if (c.heat_alloc) {
        HIP_OK(hipMemcpy(d_table.p, table.data(), table.size() * sizeof(table[0]), hipMemcpyHostToDevice));
        args.expert_rates = d_table.p;
    }
    args.ka = c.heat_alloc ? 0u : bits;
    args.half = c.half;
    args.trellis_batch_stride = c.heat_alloc ? 0u : trellis_words * 2u;
    args.suh_batch_stride = static_cast<uint64_t>(k) * 2u;
    args.svh_batch_stride = static_cast<uint64_t>(n) * 2u;
    args.group_expert = d_ge.p;
    args.group_rows = d_gr.p;
    args.group_count = d_gc.p;
    args.expert_group_begin = c.fuse ? d_eb.p : nullptr;
    args.row_token = c.token_rows ? d_rt.p : nullptr;
    for (const auto& group : c.groups) args.avg_expert_rows += group.rows;
    args.avg_expert_rows /= c.experts;
    args.group_capacity = group_count;

    const size_t out_bytes = out_elems * (c.bf16_out ? 2u : 4u);
    std::vector<uint8_t> raw(out_bytes);
    HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
    args.output = d_out.p;
    HIP_OK(kernel::launch_gemm_exl3_int8_grouped(args, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(raw.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));

    if ((bits == 3 || bits == 4) && !c.half) {
        std::vector<uint16_t> packed(trellis.size());
        for (unsigned expert = 0; expert < c.experts; ++expert) {
            const auto offset = expert * trellis_words;
            if (!exl3::exl3_tiles_to_nmajor(trellis.data() + offset, kt, nt, bits,
                                            packed.data() + offset, 1)) return false;
        }
        HIP_OK(hipMemcpy(d_trellis.p, packed.data(), packed.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
        args.nmajor = true;
        HIP_OK(kernel::launch_gemm_exl3_int8_grouped(args, nullptr));
        std::vector<uint8_t> reordered(out_bytes);
        HIP_OK(hipMemcpy(reordered.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));
        if (reordered != raw) return false;
        args.nmajor = false;
        HIP_OK(hipMemcpy(d_trellis.p, trellis.data(), trellis.size() * 2, hipMemcpyHostToDevice));
    }

    // CPU reference per expert: q from the canonical trellis.
    std::vector<std::vector<int8_t>> q(c.experts);
    for (uint32_t e = 0; e < c.experts; ++e) {
        q[e].assign(static_cast<size_t>(n) * k, 0);
        if (!exl3::exl3_decode_int8_rate_x2(trellis.data() + 2u * table[e].word_offset, kt, nt, table[e].rate_x2, q[e].data(), 2)) return false;
    }
    std::vector<float> refs(out_elems, 0.0f);
    std::vector<uint8_t> row_written(plane_rows, 0);
    double max_ref = 0.0;
    for (uint32_t g = 0; g < group_count; ++g) {
        const uint32_t e = group_expert[g];
        for (uint32_t r = 0; r < group_rows[g]; ++r) {
            const uint32_t out_row = g * kRowTile + r;
            row_written[out_row] = 1;
            const uint32_t in_row = c.token_rows ? static_cast<uint32_t>(row_token[out_row]) : out_row;
            std::vector<float> xq(k), scale(k / 128u);
            for (uint32_t b = 0; b < k / 128u; ++b) {
                float v[128];
                for (int t = 0; t < 128; ++t)
                    v[t] = bf16_to_f32(input[static_cast<size_t>(in_row) * k + b * 128 + t]) *
                           f16_value(suh[static_cast<size_t>(e) * k + b * 128 + t]);
                fwht128(v);
                float peak = 0.0f;
                for (int t = 0; t < 128; ++t) {
                    v[t] *= kInvSqrt128;
                    peak = std::max(peak, std::fabs(v[t]));
                }
                scale[b] = peak / 127.0f;
                const float inv = scale[b] > 0.0f ? 1.0f / scale[b] : 0.0f;
                for (int t = 0; t < 128; ++t) {
                    xq[b * 128 + t] = std::min(std::max(std::nearbyintf(v[t] * inv), -128.0f), 127.0f);
                }
            }
            std::vector<float> yp(n);
            for (uint32_t col = 0; col < n; ++col) {
                const int8_t* qrow = q[e].data() + static_cast<size_t>(col) * k;
                float accf = 0.0f;
                for (uint32_t b = 0; b < k / 128u; ++b) {
                    int64_t isum = 0;
                    for (uint32_t i = b * 128; i < (b + 1) * 128; ++i)
                        isum += static_cast<int64_t>(qrow[i]) * static_cast<int64_t>(xq[i]);
                    accf += static_cast<float>(isum) * scale[b];
                }
                yp[col] = accf * exl3::kExl3Int8GridStep;
            }
            for (uint32_t b = 0; b < n / 128u; ++b) {
                fwht128(yp.data() + b * 128);
                for (int t = 0; t < 128; ++t) {
                    const uint32_t col = b * 128 + t;
                    const float y = yp[col] * kInvSqrt128 * f16_value(svh[static_cast<size_t>(e) * n + col]);
                    refs[static_cast<size_t>(out_row) * n + col] = y;
                    max_ref = std::max(max_ref, static_cast<double>(std::fabs(y)));
                }
            }
        }
    }
    auto element = [&](const std::vector<uint8_t>& bytes, size_t i) {
        float got;
        if (c.bf16_out) {
            uint16_t b;
            std::memcpy(&b, &bytes[i * 2], 2);
            got = bf16_to_f32(b);
        } else {
            std::memcpy(&got, &bytes[i * 4], 4);
        }
        return got;
    };
    // The CPU mirrors round like the kernel; the rest is FP32 summation order (and bf16 output rounding). The INT8
    // mirror may differ from the kernel by a flipped rint tie (one activation code by 1) and the order of the FHT.
    const double tol = (c.bf16_out ? 1.0e-2 : 1.0e-3) * std::max(max_ref, 1e-6);
    double err = 0.0;
    size_t untouched_bad = 0;
    for (uint32_t row = 0; row < plane_rows; ++row) {
        for (uint32_t col = 0; col < n; ++col) {
            const size_t i = static_cast<size_t>(row) * n + col;
            if (!row_written[row]) {
                const size_t w = c.bf16_out ? 2u : 4u;
                for (size_t b = 0; b < w; ++b)
                    if (raw[i * w + b] != 0xFFu) { ++untouched_bad; break; }
                continue;
            }
            err = std::max(err, static_cast<double>(std::fabs(element(raw, i) - refs[i])));
        }
    }
    // The pre-rotated plane must reproduce the inline rotation bit for bit: the producer and
    // the grouped kernel run the same rotation, and the GEMM then only skips redoing it.
    std::vector<uint8_t> pre_raw(out_bytes, 0);
    const size_t elem_bytes = c.bf16_out ? 2u : 4u;
    bool pre_exact = true;
    {
        Dev<uint8_t> d_codes(static_cast<size_t>(plane_rows) * k);
        Dev<float> d_scales(static_cast<size_t>(plane_rows) * (k / 128u));
        HIP_OK(kernel::launch_exl3_grouped_activate(
            d_in.p, d_suh.p, d_codes.p, d_scales.p, d_ge.p, d_gr.p, d_gc.p, nullptr,
            c.token_rows ? d_rt.p : nullptr, plane_rows, k, k,
            static_cast<uint64_t>(k) * 2u, nullptr));
        kernel::Exl3GroupedArgs pre_args = args;
        pre_args.pre_rotated_codes = d_codes.p;
        pre_args.pre_rotated_scales = d_scales.p;
        HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
        HIP_OK(kernel::launch_gemm_exl3_int8_grouped(pre_args, nullptr));
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemcpy(pre_raw.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));
        size_t bad = 0;
        for (uint32_t row = 0; row < plane_rows; ++row) {
            const size_t off = static_cast<size_t>(row) * n * elem_bytes;
            if (row_written[row]) {
                if (std::memcmp(raw.data() + off, pre_raw.data() + off,
                                static_cast<size_t>(n) * elem_bytes) != 0)
                    ++bad;
            } else {
                for (size_t b = 0; b < static_cast<size_t>(n) * elem_bytes; ++b)
                    if (pre_raw[off + b] != 0xFFu) { ++bad; break; }
            }
        }
        pre_exact = bad == 0;
        if (!pre_exact) std::printf("%s: pre-rotated rows differ (%zu rows)\n", c.name, bad);
    }
    // The SwiGLU producer must land on the same codes/scales as writing SwiGLU to a plane and
    // rotating that plane, for both token-row and group-row gathers.
    bool swiglu_exact = true;
    {
        std::mt19937 srng(seed * 7u + 3u);
        std::normal_distribution<float> snd(0.0f, 1.0f);
        std::vector<uint16_t> gate(input.size()), up(input.size()), swiglu(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            gate[i] = shelf::f32_to_bf16_rne(snd(srng));
            up[i] = shelf::f32_to_bf16_rne(snd(srng));
        }
        Dev<uint16_t> d_gate(gate.size()), d_up(up.size()), d_swiglu(swiglu.size());
        HIP_OK(hipMemcpy(d_gate.p, gate.data(), gate.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_up.p, up.data(), up.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(kernel::launch_swiglu_bf16(
            reinterpret_cast<const shelf::bf16_t*>(d_gate.p), k,
            reinterpret_cast<const shelf::bf16_t*>(d_up.p), k,
            reinterpret_cast<shelf::bf16_t*>(d_swiglu.p), k, plane_rows, k, nullptr, false));
        Dev<uint8_t> d_codes_a(static_cast<size_t>(plane_rows) * k);
        Dev<float> d_scales_a(static_cast<size_t>(plane_rows) * (k / 128u));
        Dev<uint8_t> d_codes_b(static_cast<size_t>(plane_rows) * k);
        Dev<float> d_scales_b(static_cast<size_t>(plane_rows) * (k / 128u));
        HIP_OK(kernel::launch_exl3_grouped_activate(
            d_swiglu.p, d_suh.p, d_codes_a.p, d_scales_a.p, d_ge.p, d_gr.p, d_gc.p, nullptr,
            c.token_rows ? d_rt.p : nullptr, plane_rows, k, k,
            static_cast<uint64_t>(k) * 2u, nullptr));
        HIP_OK(kernel::launch_exl3_grouped_swiglu_activate(
            d_gate.p, d_up.p, d_suh.p, d_codes_b.p, d_scales_b.p, d_ge.p, d_gr.p, d_gc.p,
            nullptr, c.token_rows ? d_rt.p : nullptr, plane_rows, k, k, k, 0u,
            static_cast<uint64_t>(k) * 2u, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<uint8_t> ca(static_cast<size_t>(plane_rows) * k), cb(ca.size());
        std::vector<float> sa(static_cast<size_t>(plane_rows) * (k / 128u)), sb(sa.size());
        HIP_OK(hipMemcpy(ca.data(), d_codes_a.p, ca.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(cb.data(), d_codes_b.p, cb.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(sa.data(), d_scales_a.p, sa.size() * 4, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(sb.data(), d_scales_b.p, sb.size() * 4, hipMemcpyDeviceToHost));
        bool same_codes = true, same_scales = true;
        for (uint32_t row = 0; row < plane_rows; ++row) {
            if (!row_written[row]) continue;
            if (std::memcmp(ca.data() + static_cast<size_t>(row) * k,
                            cb.data() + static_cast<size_t>(row) * k, k) != 0)
                same_codes = false;
            const size_t so = static_cast<size_t>(row) * (k / 128u);
            if (std::memcmp(sa.data() + so, sb.data() + so, (k / 128u) * 4u) != 0)
                same_scales = false;
        }
        swiglu_exact = same_codes && same_scales;
        if (!swiglu_exact)
            std::printf("%s: swiglu producer differs (codes=%d scales=%d)\n", c.name,
                        static_cast<int>(same_codes), static_cast<int>(same_scales));
    }
    const bool ok = err <= tol && untouched_bad == 0 && pre_exact && swiglu_exact;
    std::printf("%s: bits=%u k=%u n=%u groups=%u max_ref=%g err_int8=%g tol=%g untouched_bad=%zu %s\n",
                c.name, bits, k, n, group_count, max_ref, err, tol, untouched_bad,
                ok ? "ok" : "FAIL");
    return ok;
}


// Split plan: hits and misses are compacted subsequences of the full group list, and each
// launch addresses its output rows through group_row_base. The pre-rotated codes must land
// on those same full rows.
bool run_split_case(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint32_t experts = 6, k = 1280, n = 512, bits = 3;
    const uint32_t kt = k / 16u, nt = n / 16u;
    const uint64_t trellis_words = kt * nt * 16u * bits;
    const std::vector<Group> groups = {{0, 16}, {1, 3}, {2, 16}, {2, 16}, {2, 5}, {4, 1}, {5, 16}};
    const uint32_t group_count = static_cast<uint32_t>(groups.size());
    const uint32_t plane_rows = group_count * kRowTile;

    std::vector<uint16_t> trellis(trellis_words * experts), suh(static_cast<size_t>(experts) * k),
        svh(static_cast<size_t>(experts) * n);
    for (auto& w : trellis) w = static_cast<uint16_t>(rng());
    for (auto& s : suh) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& s : svh) s = f16_bits(0.5f + std::fabs(nd(rng)));
    std::vector<uint16_t> input(static_cast<size_t>(plane_rows) * k);
    for (auto& v : input) v = shelf::f32_to_bf16_rne(nd(rng));
    std::vector<uint32_t> perm(plane_rows);
    for (uint32_t i = 0; i < plane_rows; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> row_token(plane_rows, -1);
    std::vector<uint32_t> group_expert(group_count), group_rows(group_count);
    for (uint32_t g = 0; g < group_count; ++g) {
        group_expert[g] = groups[g].expert;
        group_rows[g] = groups[g].rows;
        for (uint32_t r = 0; r < groups[g].rows; ++r)
            row_token[g * kRowTile + r] = static_cast<int32_t>(perm[g * kRowTile + r]);
    }
    // Even experts are resident (hits), odd experts are offloaded (misses).
    std::vector<uint32_t> hit_slot, hit_rows_v, hit_base, miss_slot, miss_rows_v, miss_base;
    for (uint32_t g = 0; g < group_count; ++g) {
        if ((group_expert[g] & 1u) == 0u) {
            hit_slot.push_back(group_expert[g]);
            hit_rows_v.push_back(group_rows[g]);
            hit_base.push_back(g);
        } else {
            miss_slot.push_back(group_expert[g]);
            miss_rows_v.push_back(group_rows[g]);
            miss_base.push_back(g);
        }
    }
    auto begin_for = [&](const std::vector<uint32_t>& slot, uint32_t e) {
        uint32_t at = 0u;
        for (uint32_t i = 0; i < slot.size(); ++i)
            if (slot[i] < e) ++at;
        return at;
    };
    std::vector<uint32_t> hit_eb(experts + 1u), miss_eb(experts + 1u);
    for (uint32_t e = 0; e < experts; ++e) {
        hit_eb[e] = begin_for(hit_slot, e);
        miss_eb[e] = begin_for(miss_slot, e);
    }
    hit_eb[experts] = static_cast<uint32_t>(hit_slot.size());
    miss_eb[experts] = static_cast<uint32_t>(miss_slot.size());

    Dev<uint16_t> d_trellis(trellis.size()), d_suh(suh.size()), d_svh(svh.size()), d_in(input.size());
    Dev<uint32_t> d_hslot(hit_slot.size()), d_hrows(hit_rows_v.size()), d_hbase(hit_base.size());
    Dev<uint32_t> d_mslot(miss_slot.size()), d_mrows(miss_rows_v.size()), d_mbase(miss_base.size());
    Dev<uint32_t> d_hcount(1), d_mcount(1), d_heb(hit_eb.size()), d_meb(miss_eb.size());
    Dev<int32_t> d_rt(row_token.size());
    const uint32_t hc = static_cast<uint32_t>(hit_slot.size());
    const uint32_t mc = static_cast<uint32_t>(miss_slot.size());
    HIP_OK(hipMemcpy(d_trellis.p, trellis.data(), trellis.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh.p, suh.data(), suh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh.p, svh.data(), svh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_in.p, input.data(), input.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_hslot.p, hit_slot.data(), hc * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_hrows.p, hit_rows_v.data(), hc * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_hbase.p, hit_base.data(), hc * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_mslot.p, miss_slot.data(), mc * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_mrows.p, miss_rows_v.data(), mc * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_mbase.p, miss_base.data(), mc * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_hcount.p, &hc, 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_mcount.p, &mc, 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_heb.p, hit_eb.data(), hit_eb.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_meb.p, miss_eb.data(), miss_eb.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_rt.p, row_token.data(), row_token.size() * 4, hipMemcpyHostToDevice));

    const size_t out_elems = static_cast<size_t>(plane_rows) * n;
    const size_t out_bytes = out_elems * 2u;
    Dev<uint8_t> d_out(out_bytes);
    Dev<uint8_t> d_codes(static_cast<size_t>(plane_rows) * k);
    Dev<float> d_scales(static_cast<size_t>(plane_rows) * (k / 128u));

    kernel::Exl3GroupedArgs base;
    base.trellis = d_trellis.p; base.suh = d_suh.p; base.svh = d_svh.p;
    base.input = d_in.p; base.output = d_out.p; base.out_features = n; base.k = k;
    base.input_row_stride = k;
    base.output_row_stride = n; base.output_dtype = 0u; base.ka = bits;
    base.trellis_batch_stride = trellis_words * 2u;
    base.suh_batch_stride = static_cast<uint64_t>(k) * 2u;
    base.svh_batch_stride = static_cast<uint64_t>(n) * 2u;
    base.row_token = d_rt.p; base.group_capacity = group_count;
    base.avg_expert_rows = 40u;

    auto launch = [&](const uint32_t* ge, const uint32_t* gr, const uint32_t* gc,
                      const uint32_t* gb, const uint32_t* eb, bool pre) {
        kernel::Exl3GroupedArgs a = base;
        a.group_expert = ge; a.group_rows = gr; a.group_count = gc;
        a.group_row_base = gb; a.expert_group_begin = eb;
        if (pre) { a.pre_rotated_codes = d_codes.p; a.pre_rotated_scales = d_scales.p; }
        return kernel::launch_gemm_exl3_int8_grouped(a, nullptr);
    };
    Dev<uint32_t> d_ge(group_count), d_gr(group_count), d_gc7(1);
    HIP_OK(hipMemcpy(d_ge.p, group_expert.data(), group_count * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gr.p, group_rows.data(), group_count * 4, hipMemcpyHostToDevice));
    const uint32_t g7 = group_count;
    HIP_OK(hipMemcpy(d_gc7.p, &g7, 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
    HIP_OK(launch(d_ge.p, d_gr.p, d_gc7.p, nullptr, nullptr, false));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> full(out_bytes);
    HIP_OK(hipMemcpy(full.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));
    HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
    hipError_t le = launch(d_hslot.p, d_hrows.p, d_hcount.p, d_hbase.p, d_heb.p, false);
    if (le != hipSuccess) { std::printf("hit launch err %d\n", (int)le); return false; }
    le = launch(d_mslot.p, d_mrows.p, d_mcount.p, d_mbase.p, d_meb.p, false);
    if (le != hipSuccess) { std::printf("miss launch err %d hc=%u mc=%u\n", (int)le, hc, mc); return false; }
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> fused(out_bytes);
    HIP_OK(hipMemcpy(fused.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));

    HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
    HIP_OK(kernel::launch_exl3_grouped_activate(
        d_in.p, d_suh.p, d_codes.p, d_scales.p, d_hslot.p, d_hrows.p, d_hcount.p,
        d_hbase.p, d_rt.p, plane_rows, k, k, static_cast<uint64_t>(k) * 2u, nullptr));
    HIP_OK(launch(d_hslot.p, d_hrows.p, d_hcount.p, d_hbase.p, d_heb.p, true));
    HIP_OK(kernel::launch_exl3_grouped_activate(
        d_in.p, d_suh.p, d_codes.p, d_scales.p, d_mslot.p, d_mrows.p, d_mcount.p,
        d_mbase.p, d_rt.p, plane_rows, k, k, static_cast<uint64_t>(k) * 2u, nullptr));
    HIP_OK(launch(d_mslot.p, d_mrows.p, d_mcount.p, d_mbase.p, d_meb.p, true));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> pre(out_bytes);
    HIP_OK(hipMemcpy(pre.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));
    bool exact = true;
    for (uint32_t row = 0; row < plane_rows && exact; ++row) {
        const size_t off = static_cast<size_t>(row) * n * 2u;
        if (std::memcmp(fused.data() + off, pre.data() + off, static_cast<size_t>(n) * 2u) != 0) {
            exact = false;
            uint32_t col = 0;
            for (uint32_t c = 0; c < n; ++c)
                if (std::memcmp(fused.data() + off + c * 2u, pre.data() + off + c * 2u, 2) != 0) {
                    col = c;
                    break;
                }
            std::printf("split-base first diff row=%u col=%u\n", row, col);
        }
    }
    std::printf("split-base: hits=%u misses=%u %s full_vs_split=%s pre_vs_full=%s\n", hc, mc,
                exact ? "ok" : "FAIL",
                std::memcmp(full.data(), fused.data(), out_bytes) == 0 ? "same" : "DIFF",
                std::memcmp(full.data(), pre.data(), out_bytes) == 0 ? "same" : "DIFF");
    return exact;
}

bool run_gate_up_swiglu_case(const char* name, uint32_t experts, uint32_t k, uint32_t n,
                             uint32_t bits, uint32_t n_tiles, bool token_rows,
                             bool use_group_row_base, bool bf16_intermediate,
                             const std::vector<Group>& groups, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint64_t kt = k / 16u;
    const uint64_t nt = n / 16u;
    const uint64_t trellis_words = kt * nt * 16u * bits;
    const uint32_t group_count = static_cast<uint32_t>(groups.size());
    const uint32_t plane_rows = group_count * kRowTile;

    std::vector<uint16_t> t_gate(static_cast<size_t>(experts) * trellis_words),
        t_up(static_cast<size_t>(experts) * trellis_words);
    std::vector<uint16_t> suh_gate(static_cast<size_t>(experts) * k),
        suh_up(static_cast<size_t>(experts) * k);
    std::vector<uint16_t> svh_gate(static_cast<size_t>(experts) * n),
        svh_up(static_cast<size_t>(experts) * n);
    for (auto& w : t_gate) w = static_cast<uint16_t>(rng());
    for (auto& w : t_up) w = static_cast<uint16_t>(rng());
    for (auto& s : suh_gate) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& s : suh_up) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& s : svh_gate) s = f16_bits(0.5f + std::fabs(nd(rng)));
    for (auto& s : svh_up) s = f16_bits(0.5f + std::fabs(nd(rng)));

    std::vector<uint16_t> input(static_cast<size_t>(plane_rows) * k);
    for (auto& v : input) v = shelf::f32_to_bf16_rne(nd(rng));

    std::vector<int32_t> row_token(plane_rows, -1);
    std::vector<uint32_t> group_expert(group_count), group_rows(group_count),
        group_row_base(group_count);
    std::vector<uint32_t> perm(plane_rows);
    for (uint32_t i = 0; i < plane_rows; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (uint32_t g = 0; g < group_count; ++g) {
        group_expert[g] = groups[g].expert;
        group_rows[g] = groups[g].rows;
        group_row_base[g] = g;
        for (uint32_t r = 0; r < group_rows[g]; ++r) {
            row_token[g * kRowTile + r] = static_cast<int32_t>(perm[g * kRowTile + r]);
        }
    }

    const size_t act_bytes = static_cast<size_t>(plane_rows) * n * 2u;
    Dev<uint16_t> d_tg(t_gate.size()), d_tu(t_up.size()), d_sg(suh_gate.size()),
        d_su(suh_up.size()), d_vg(svh_gate.size()), d_vu(svh_up.size()), d_in(input.size());
    Dev<uint32_t> d_ge(group_count), d_gr(group_count), d_gb(group_count), d_gc(1);
    Dev<int32_t> d_rt(row_token.size());
    Dev<uint8_t> d_gate_out(act_bytes), d_up_out(act_bytes), d_ref_act(act_bytes),
        d_fused_act(act_bytes);

    HIP_OK(hipMemcpy(d_tg.p, t_gate.data(), t_gate.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_tu.p, t_up.data(), t_up.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_sg.p, suh_gate.data(), suh_gate.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_su.p, suh_up.data(), suh_up.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_vg.p, svh_gate.data(), svh_gate.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_vu.p, svh_up.data(), svh_up.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_in.p, input.data(), input.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ge.p, group_expert.data(), group_count * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gr.p, group_rows.data(), group_count * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gb.p, group_row_base.data(), group_count * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gc.p, &group_count, 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_rt.p, row_token.data(), row_token.size() * 4u, hipMemcpyHostToDevice));

    kernel::Exl3GroupedArgs ref_gate;
    ref_gate.trellis = d_tg.p;
    ref_gate.suh = d_sg.p;
    ref_gate.svh = d_vg.p;
    ref_gate.input = d_in.p;
    ref_gate.output = d_gate_out.p;
    ref_gate.out_features = n;
    ref_gate.k = k;
    ref_gate.input_row_stride = k;
    ref_gate.output_row_stride = n;
    ref_gate.output_dtype = 0u;
    ref_gate.ka = bits;
    ref_gate.half = 0u;
    ref_gate.trellis_batch_stride = static_cast<uint64_t>(trellis_words) * 2u;
    ref_gate.suh_batch_stride = static_cast<uint64_t>(k) * 2u;
    ref_gate.svh_batch_stride = static_cast<uint64_t>(n) * 2u;
    ref_gate.group_expert = d_ge.p;
    ref_gate.group_rows = d_gr.p;
    ref_gate.group_count = d_gc.p;
    ref_gate.group_row_base = use_group_row_base ? d_gb.p : nullptr;
    ref_gate.row_token = token_rows ? d_rt.p : nullptr;
    ref_gate.group_capacity = group_count;

    kernel::Exl3GroupedArgs ref_up = ref_gate;
    ref_up.trellis = d_tu.p;
    ref_up.suh = d_su.p;
    ref_up.svh = d_vu.p;
    ref_up.output = d_up_out.p;

    HIP_OK(hipMemset(d_gate_out.p, 0xFF, act_bytes));
    HIP_OK(hipMemset(d_up_out.p, 0xFF, act_bytes));
    HIP_OK(hipMemset(d_ref_act.p, 0xFF, act_bytes));
    HIP_OK(hipMemset(d_fused_act.p, 0xFF, act_bytes));

    HIP_OK(kernel::launch_gemm_exl3_int8_grouped(ref_gate, nullptr));
    HIP_OK(kernel::launch_gemm_exl3_int8_grouped(ref_up, nullptr));
    HIP_OK(kernel::launch_swiglu_bf16(
        reinterpret_cast<const shelf::bf16_t*>(d_gate_out.p), n,
        reinterpret_cast<const shelf::bf16_t*>(d_up_out.p), n,
        reinterpret_cast<shelf::bf16_t*>(d_ref_act.p), n,
        plane_rows, n, nullptr, bf16_intermediate));

    kernel::Exl3GemmArgs fused_gate;
    fused_gate.trellis = d_tg.p;
    fused_gate.suh = d_sg.p;
    fused_gate.svh = d_vg.p;
    fused_gate.input = d_in.p;
    fused_gate.out_features = n;
    fused_gate.k = k;
    fused_gate.input_row_stride = k;
    fused_gate.output_row_stride = n;
    fused_gate.output_dtype = 0u;
    fused_gate.ka = bits;
    fused_gate.half = 0u;
    fused_gate.trellis_batch_stride = static_cast<uint64_t>(trellis_words) * 2u;
    fused_gate.suh_batch_stride = static_cast<uint64_t>(k) * 2u;
    fused_gate.svh_batch_stride = static_cast<uint64_t>(n) * 2u;
    fused_gate.group_expert = d_ge.p;
    fused_gate.group_rows = d_gr.p;
    fused_gate.group_count = d_gc.p;
    fused_gate.group_row_base = use_group_row_base ? d_gb.p : nullptr;
    fused_gate.row_token = token_rows ? d_rt.p : nullptr;

    kernel::Exl3GemmArgs fused_up = fused_gate;
    fused_up.trellis = d_tu.p;
    fused_up.suh = d_su.p;
    fused_up.svh = d_vu.p;

    auto launch_fused = [&]() {
        return kernel::launch_exl3_mul24_grouped_gate_up_swiglu(
            fused_gate, fused_up, d_fused_act.p, n, bf16_intermediate ? 1u : 0u,
            group_count, n_tiles, nullptr);
    };
    for (auto* weight : {&fused_gate, &fused_up}) {
        weight->nmajor = true;
        if (launch_fused() != hipErrorNotSupported) return false;
        weight->nmajor = false;
    }
    HIP_OK(launch_fused());
    HIP_OK(hipDeviceSynchronize());

    std::vector<uint8_t> ref_bytes(act_bytes), fused_bytes(act_bytes);
    HIP_OK(hipMemcpy(ref_bytes.data(), d_ref_act.p, act_bytes, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(fused_bytes.data(), d_fused_act.p, act_bytes, hipMemcpyDeviceToHost));

    std::vector<uint8_t> row_written(plane_rows, 0);
    for (uint32_t g = 0; g < group_count; ++g) {
        const uint32_t base_row = (use_group_row_base ? group_row_base[g] : g) * kRowTile;
        for (uint32_t r = 0; r < group_rows[g]; ++r) {
            row_written[base_row + r] = 1;
        }
    }

    size_t untouched_bad = 0;
    size_t diff_elems = 0;
    double max_err = 0.0;
    for (uint32_t row = 0; row < plane_rows; ++row) {
        const size_t row_off = static_cast<size_t>(row) * n * 2u;
        if (!row_written[row]) {
            for (size_t b = 0; b < static_cast<size_t>(n) * 2u; ++b) {
                if (fused_bytes[row_off + b] != 0xFFu) ++untouched_bad;
            }
            continue;
        }
        for (uint32_t col = 0; col < n; ++col) {
            uint16_t rb, fb;
            std::memcpy(&rb, &ref_bytes[row_off + static_cast<size_t>(col) * 2u], 2u);
            std::memcpy(&fb, &fused_bytes[row_off + static_cast<size_t>(col) * 2u], 2u);
            if (rb != fb) ++diff_elems;
            const float rf = bf16_to_f32(rb);
            const float ff = bf16_to_f32(fb);
            max_err = std::max(max_err, static_cast<double>(std::fabs(rf - ff)));
        }
    }

    const bool ok = untouched_bad == 0 && diff_elems == 0;
    std::printf("%s: k=%u n=%u bits=%u nt=%u tok=%d grb=%d bf16=%d diff=%zu max_err=%.6g untouched=%zu %s\n",
                name, k, n, bits, n_tiles, token_rows ? 1 : 0, use_group_row_base ? 1 : 0,
                bf16_intermediate ? 1 : 0, diff_elems, max_err, untouched_bad,
                ok ? "ok" : "FAIL");
    return ok;
}

std::vector<Group> build_boundary_groups(const std::vector<uint32_t>& expert_rows) {
    std::vector<Group> out;
    for (uint32_t e = 0; e < static_cast<uint32_t>(expert_rows.size()); ++e) {
        uint32_t rem = expert_rows[e];
        while (rem > 0u) {
            const uint32_t take = std::min<uint32_t>(rem, kRowTile);
            out.push_back({e, take});
            rem -= take;
        }
    }
    return out;
}

bool run_prerot_fuse_modes_case(const char* name, uint32_t k, uint32_t n, uint32_t bits,
                                bool bf16_out, bool token_rows, uint32_t seed,
                                uint32_t code_offset = 0u, uint32_t svh_offset = 0u) {
    const std::vector<uint32_t> m_list = {1u, 0u, 15u, 16u, 33u, 63u, 64u, 65u, 95u, 96u, 97u, 127u, 128u, 129u, 256u};
    const std::vector<Group> groups = build_boundary_groups(m_list);
    const uint32_t experts = static_cast<uint32_t>(m_list.size());
    const uint32_t group_count = static_cast<uint32_t>(groups.size());
    const uint32_t plane_rows = group_count * kRowTile;
    const uint64_t kt = k / 16u;
    const uint64_t nt = n / 16u;
    const uint64_t trellis_words = kt * nt * 8u * (2u * bits);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> trellis(static_cast<size_t>(experts) * trellis_words);
    std::vector<uint16_t> suh(static_cast<size_t>(experts) * k);
    std::vector<uint16_t> svh(static_cast<size_t>(experts) * n);
    for (auto& w : trellis) w = static_cast<uint16_t>(rng());
    for (auto& s : suh) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& s : svh) s = f16_bits(0.5f + std::fabs(nd(rng)));

    std::vector<uint16_t> input(static_cast<size_t>(plane_rows) * k);
    for (auto& v : input) v = shelf::f32_to_bf16_rne(nd(rng));
    std::vector<int32_t> row_token(plane_rows, -1);
    std::vector<uint32_t> group_expert(group_count), group_rows(group_count);
    std::vector<uint32_t> expert_begin(experts + 1u, 0u);
    std::vector<uint8_t> row_written(plane_rows, 0u);
    std::vector<uint32_t> perm(plane_rows);
    for (uint32_t i = 0; i < plane_rows; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (uint32_t g = 0; g < group_count; ++g) {
        group_expert[g] = groups[g].expert;
        group_rows[g] = groups[g].rows;
        for (uint32_t r = 0; r < group_rows[g]; ++r) {
            const uint32_t row = g * kRowTile + r;
            row_token[row] = static_cast<int32_t>(perm[row]);
            row_written[row] = 1u;
        }
        ++expert_begin[groups[g].expert + 1u];
    }
    for (uint32_t e = 0; e < experts; ++e) expert_begin[e + 1u] += expert_begin[e];

    const size_t elem_bytes = bf16_out ? 2u : 4u;
    const size_t out_bytes = static_cast<size_t>(plane_rows) * n * elem_bytes;
    Dev<uint16_t> d_trellis(trellis.size()), d_suh(suh.size()), d_svh(svh.size() + svh_offset), d_in(input.size());
    Dev<uint32_t> d_ge(group_count), d_gr(group_count), d_gc(1), d_eb(expert_begin.size());
    Dev<int32_t> d_rt(row_token.size());
    Dev<uint8_t> d_codes(static_cast<size_t>(plane_rows) * k + code_offset);
    Dev<float> d_scales(static_cast<size_t>(plane_rows) * (k / 128u));
    Dev<uint8_t> d_out(out_bytes);
    HIP_OK(hipMemcpy(d_trellis.p, trellis.data(), trellis.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh.p, suh.data(), suh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh.p + svh_offset, svh.data(), svh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_in.p, input.data(), input.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ge.p, group_expert.data(), group_count * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gr.p, group_rows.data(), group_count * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gc.p, &group_count, 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_eb.p, expert_begin.data(), expert_begin.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_rt.p, row_token.data(), row_token.size() * 4, hipMemcpyHostToDevice));

    HIP_OK(kernel::launch_exl3_grouped_activate(
        d_in.p, d_suh.p, d_codes.p + code_offset, d_scales.p, d_ge.p, d_gr.p, d_gc.p, nullptr,
        token_rows ? d_rt.p : nullptr, plane_rows, k, k,
        static_cast<uint64_t>(k) * 2u, nullptr));

    kernel::Exl3GemmArgs base;
    base.trellis = d_trellis.p;
    base.suh = d_suh.p;
    base.svh = d_svh.p + svh_offset;
    base.input = d_in.p;
    base.output = d_out.p;
    base.rows = kRowTile;
    base.out_features = n;
    base.k = k;
    base.input_row_stride = k;
    base.output_row_stride = n;
    base.output_dtype = bf16_out ? 0u : 1u;
    base.ka = bits;
    base.half = 0u;
    base.group_expert = d_ge.p;
    base.group_rows = d_gr.p;
    base.group_count = d_gc.p;
    base.expert_group_begin = d_eb.p;
    base.row_token = token_rows ? d_rt.p : nullptr;
    base.trellis_batch_stride = trellis_words * 2u;
    base.suh_batch_stride = static_cast<uint64_t>(k) * 2u;
    base.svh_batch_stride = static_cast<uint64_t>(n) * 2u;

    base.groups = 2u;
    HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
    HIP_OK(kernel::launch_exl3_mul24_grouped(base, 1u, n / 128u, group_count, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> ref_bytes(out_bytes);
    HIP_OK(hipMemcpy(ref_bytes.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));

    struct Mode {
        uint32_t groups;
        uint32_t n_tiles;
    };
    const std::vector<Mode> modes = n >= 256u && (n % 256u) == 0u
        ? std::vector<Mode>{{4u, 1u}, {4u, 2u}, {6u, 1u}, {8u, 1u}}
        : std::vector<Mode>{{4u, 1u}, {6u, 1u}, {8u, 1u}};
    for (const auto& m : modes) {
        kernel::Exl3GemmArgs cur = base;
        cur.groups = m.groups;
        cur.pre_rotated_codes = d_codes.p + code_offset;
        cur.pre_rotated_scales = d_scales.p;
        HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
        HIP_OK(kernel::launch_exl3_mul24_grouped(
            cur, m.n_tiles, n / (128u * m.n_tiles), group_count, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<uint8_t> got(out_bytes);
        HIP_OK(hipMemcpy(got.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));
        size_t bad = 0;
        for (uint32_t row = 0; row < plane_rows; ++row) {
            const size_t off = static_cast<size_t>(row) * n * elem_bytes;
            if (row_written[row]) {
                if (std::memcmp(ref_bytes.data() + off, got.data() + off,
                                static_cast<size_t>(n) * elem_bytes) != 0)
                    ++bad;
            } else {
                for (size_t b = 0; b < static_cast<size_t>(n) * elem_bytes; ++b)
                    if (got[off + b] != 0xFFu) { ++bad; break; }
            }
        }
        std::printf("%s[g=%u,nt=%u]: k=%u n=%u bits=%u bf16=%d tok=%d bad=%zu %s\n",
                    name, m.groups, m.n_tiles, k, n, bits, bf16_out ? 1 : 0,
                    token_rows ? 1 : 0, bad, bad == 0 ? "ok" : "FAIL");
        if (bad != 0) return false;
    }
    HIP_OK(hipMemset(d_gc.p, 0, sizeof(uint32_t)));
    HIP_OK(hipMemset(d_out.p, 0xFF, out_bytes));
    base.groups = 8u;
    base.pre_rotated_codes = d_codes.p + code_offset;
    base.pre_rotated_scales = d_scales.p;
    HIP_OK(kernel::launch_exl3_mul24_grouped(base, 1u, n / 128u, group_count, nullptr));
    std::vector<uint8_t> empty(out_bytes);
    HIP_OK(hipMemcpy(empty.data(), d_out.p, out_bytes, hipMemcpyDeviceToHost));
    return std::all_of(empty.begin(), empty.end(), [](uint8_t v) { return v == 0xFFu; });
}

bool run_prefill_fused_up_swiglu_case(const char* name, uint32_t experts, uint32_t k, uint32_t n,
                                      uint32_t bits, const std::vector<Group>& groups, uint32_t seed,
                                      uint32_t fuse = 8u) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const uint32_t group_count = static_cast<uint32_t>(groups.size());
    const uint32_t plane_rows = group_count * kRowTile;
    const uint64_t kt = k / 16u, nt = n / 16u;
    const uint64_t trellis_words = kt * nt * 16u * bits;

    std::vector<uint16_t> trellis(static_cast<size_t>(experts) * trellis_words);
    std::vector<uint16_t> suh_gate(static_cast<size_t>(experts) * k);
    std::vector<uint16_t> suh_up(static_cast<size_t>(experts) * k);
    std::vector<uint16_t> svh_up(static_cast<size_t>(experts) * n);
    std::vector<uint16_t> suh_down(static_cast<size_t>(experts) * n);
    for (auto& w : trellis) w = static_cast<uint16_t>(rng());
    for (auto& s : suh_gate) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& s : suh_up) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& s : svh_up) s = f16_bits(0.5f + std::fabs(nd(rng)));
    for (auto& s : suh_down) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);

    std::vector<uint16_t> input(static_cast<size_t>(plane_rows) * k);
    std::vector<uint16_t> gate_out(static_cast<size_t>(plane_rows) * n);
    for (auto& v : input) v = shelf::f32_to_bf16_rne(nd(rng));
    for (auto& v : gate_out) v = shelf::f32_to_bf16_rne(nd(rng));

    std::vector<int32_t> row_token(plane_rows, -1);
    std::vector<uint32_t> group_expert(group_count), group_rows(group_count);
    std::vector<uint32_t> expert_begin(experts + 1u, 0u);
    std::vector<uint32_t> perm(plane_rows);
    for (uint32_t i = 0; i < plane_rows; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (uint32_t g = 0; g < group_count; ++g) {
        group_expert[g] = groups[g].expert;
        group_rows[g] = groups[g].rows;
        for (uint32_t r = 0; r < kRowTile; ++r)
            if (r < group_rows[g]) row_token[g * kRowTile + r] = static_cast<int32_t>(perm[g * kRowTile + r]);
        ++expert_begin[groups[g].expert + 1u];
    }
    for (uint32_t e = 0; e < experts; ++e) expert_begin[e + 1u] += expert_begin[e];

    const uint32_t scale_stride = k / 128u;
    const uint32_t down_scale_stride = n / 128u;
    Dev<uint16_t> d_in(input.size()), d_gate_out(gate_out.size()), d_up_out(gate_out.size());
    Dev<uint16_t> d_trellis(trellis.size()), d_suh_g(suh_gate.size()), d_suh_u(suh_up.size());
    Dev<uint16_t> d_svh_u(svh_up.size()), d_suh_d(suh_down.size());
    Dev<int32_t> d_rt(plane_rows);
    Dev<uint32_t> d_ge(group_count), d_gr(group_count), d_gc(1), d_eb(experts + 1u);
    Dev<int8_t> d_cg_ref(static_cast<size_t>(plane_rows) * k), d_cu_ref(static_cast<size_t>(plane_rows) * k);
    Dev<int8_t> d_cg_pair(static_cast<size_t>(plane_rows) * k), d_cu_pair(static_cast<size_t>(plane_rows) * k);
    Dev<float> d_sg_ref(static_cast<size_t>(plane_rows) * scale_stride), d_su_ref(static_cast<size_t>(plane_rows) * scale_stride);
    Dev<float> d_sg_pair(static_cast<size_t>(plane_rows) * scale_stride), d_su_pair(static_cast<size_t>(plane_rows) * scale_stride);
    Dev<int8_t> d_cd_ref(static_cast<size_t>(plane_rows) * n), d_cd_fused(static_cast<size_t>(plane_rows) * n);
    Dev<float> d_sd_ref(static_cast<size_t>(plane_rows) * down_scale_stride), d_sd_fused(static_cast<size_t>(plane_rows) * down_scale_stride);

    HIP_OK(hipMemcpy(d_in.p, input.data(), input.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gate_out.p, gate_out.data(), gate_out.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_trellis.p, trellis.data(), trellis.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh_g.p, suh_gate.data(), suh_gate.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh_u.p, suh_up.data(), suh_up.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh_u.p, svh_up.data(), svh_up.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh_d.p, suh_down.data(), suh_down.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_rt.p, row_token.data(), row_token.size() * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ge.p, group_expert.data(), group_count * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gr.p, group_rows.data(), group_count * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gc.p, &group_count, 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_eb.p, expert_begin.data(), (experts + 1u) * 4u, hipMemcpyHostToDevice));

    HIP_OK(hipMemset(d_cg_ref.p, 0, static_cast<size_t>(plane_rows) * k));
    HIP_OK(hipMemset(d_cu_ref.p, 0, static_cast<size_t>(plane_rows) * k));
    HIP_OK(hipMemset(d_cg_pair.p, 0, static_cast<size_t>(plane_rows) * k));
    HIP_OK(hipMemset(d_cu_pair.p, 0, static_cast<size_t>(plane_rows) * k));
    HIP_OK(hipMemset(d_sg_ref.p, 0, static_cast<size_t>(plane_rows) * scale_stride * 4u));
    HIP_OK(hipMemset(d_su_ref.p, 0, static_cast<size_t>(plane_rows) * scale_stride * 4u));
    HIP_OK(hipMemset(d_sg_pair.p, 0, static_cast<size_t>(plane_rows) * scale_stride * 4u));
    HIP_OK(hipMemset(d_su_pair.p, 0, static_cast<size_t>(plane_rows) * scale_stride * 4u));

    HIP_OK(kernel::launch_exl3_grouped_activate(
        d_in.p, d_suh_g.p, d_cg_ref.p, d_sg_ref.p, d_ge.p, d_gr.p, d_gc.p, nullptr, d_rt.p,
        plane_rows, k, k, static_cast<uint64_t>(k) * 2u, nullptr));
    HIP_OK(kernel::launch_exl3_grouped_activate(
        d_in.p, d_suh_u.p, d_cu_ref.p, d_su_ref.p, d_ge.p, d_gr.p, d_gc.p, nullptr, d_rt.p,
        plane_rows, k, k, static_cast<uint64_t>(k) * 2u, nullptr));
    HIP_OK(kernel::launch_exl3_grouped_activate_pair(
        d_in.p, d_suh_g.p, d_suh_u.p, d_cg_pair.p, d_sg_pair.p, d_cu_pair.p, d_su_pair.p,
        d_ge.p, d_gr.p, d_gc.p, nullptr, d_rt.p, plane_rows, k, k,
        static_cast<uint64_t>(k) * 2u, static_cast<uint64_t>(k) * 2u, nullptr));

    kernel::Exl3GemmArgs up_args{};
    up_args.input = d_in.p;
    up_args.input_row_stride = k;
    up_args.row_token = d_rt.p;
    up_args.trellis = d_trellis.p;
    up_args.suh = d_suh_u.p;
    up_args.svh = d_svh_u.p;
    up_args.output = d_up_out.p;
    up_args.output_row_stride = n;
    up_args.group_expert = d_ge.p;
    up_args.group_rows = d_gr.p;
    up_args.group_count = d_gc.p;
    up_args.expert_group_begin = d_eb.p;
    up_args.rows = kRowTile;
    up_args.k = k;
    up_args.out_features = n;
    up_args.ka = bits;
    up_args.half = 0u;
    up_args.trellis_batch_stride = trellis_words * 2u;
    up_args.suh_batch_stride = static_cast<uint64_t>(k) * 2u;
    up_args.svh_batch_stride = static_cast<uint64_t>(n) * 2u;
    up_args.output_dtype = 0u;
    up_args.groups = fuse;
    up_args.pre_rotated_codes = d_cu_pair.p;
    up_args.pre_rotated_scales = d_su_pair.p;
    HIP_OK(hipMemset(d_up_out.p, 0, gate_out.size() * 2u));
    HIP_OK(kernel::launch_exl3_mul24_grouped(up_args, 1u, n / 128u, group_count, nullptr));
    HIP_OK(hipMemset(d_cd_ref.p, 0, static_cast<size_t>(plane_rows) * n));
    HIP_OK(hipMemset(d_sd_ref.p, 0, static_cast<size_t>(plane_rows) * down_scale_stride * 4u));
    HIP_OK(kernel::launch_exl3_grouped_swiglu_activate(
        d_gate_out.p, d_up_out.p, d_suh_d.p, d_cd_ref.p, d_sd_ref.p, d_ge.p, d_gr.p, d_gc.p,
        nullptr, nullptr, plane_rows, n, n, n, 1u, static_cast<uint64_t>(n) * 2u, nullptr));

    HIP_OK(hipMemset(d_cd_fused.p, 0, static_cast<size_t>(plane_rows) * n));
    HIP_OK(hipMemset(d_sd_fused.p, 0, static_cast<size_t>(plane_rows) * down_scale_stride * 4u));
    HIP_OK(kernel::launch_exl3_mul24_grouped_prerot_up_swiglu_activate(
        up_args, d_gate_out.p, n, d_suh_d.p, static_cast<uint64_t>(n) * 2u,
        d_cd_fused.p, d_sd_fused.p, 1u, n / 128u, group_count, nullptr));

    std::vector<uint2> expected_chunks;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t end = expert_begin[e + 1];
        for (uint32_t g = expert_begin[e]; g < end; g += fuse) {
            uint32_t rows = 0;
            for (uint32_t i = g; i < std::min(end, g + fuse); ++i) rows += group_rows[i];
            if (rows != 0u) expected_chunks.push_back(make_uint2(e | (rows << 16u), g));
        }
    }
    const uint32_t cap = std::max<uint32_t>(1u, expected_chunks.size());
    Dev<uint2> d_chunks(cap + 1);
    Dev<uint32_t> d_chunk_count(1);
    Dev<int8_t> d_cg_cm(static_cast<size_t>(plane_rows) * k);
    Dev<int8_t> d_cu_cm(static_cast<size_t>(plane_rows) * k);
    Dev<float> d_sg_cm(static_cast<size_t>(plane_rows) * scale_stride);
    Dev<float> d_su_cm(static_cast<size_t>(plane_rows) * scale_stride);
    Dev<uint16_t> d_up_cm(gate_out.size());
    Dev<int8_t> d_cd_cm(static_cast<size_t>(plane_rows) * n);
    Dev<float> d_sd_cm(static_cast<size_t>(plane_rows) * down_scale_stride);
    HIP_OK(hipMemset(d_chunks.p, 0xff, (cap + 1u) * sizeof(uint2)));
    HIP_OK(hipMemset(d_chunk_count.p, 0, sizeof(uint32_t)));
    HIP_OK(hipMemset(d_cg_cm.p, 0, static_cast<size_t>(plane_rows) * k));
    HIP_OK(hipMemset(d_cu_cm.p, 0, static_cast<size_t>(plane_rows) * k));
    HIP_OK(hipMemset(d_sg_cm.p, 0, static_cast<size_t>(plane_rows) * scale_stride * 4u));
    HIP_OK(hipMemset(d_su_cm.p, 0, static_cast<size_t>(plane_rows) * scale_stride * 4u));
    HIP_OK(hipMemset(d_up_cm.p, 0, gate_out.size() * 2u));
    HIP_OK(hipMemset(d_cd_cm.p, 0, static_cast<size_t>(plane_rows) * n));
    HIP_OK(hipMemset(d_sd_cm.p, 0, static_cast<size_t>(plane_rows) * down_scale_stride * 4u));
    HIP_OK(kernel::launch_exl3_grouped_activate_pair(
        d_in.p, d_suh_g.p, d_suh_u.p, d_cg_cm.p, d_sg_cm.p, d_cu_cm.p, d_su_cm.p,
        d_ge.p, d_gr.p, d_gc.p, nullptr, d_rt.p, plane_rows, k, k,
        static_cast<uint64_t>(k) * 2u, static_cast<uint64_t>(k) * 2u, nullptr,
        d_eb.p, d_chunks.p, d_chunk_count.p, fuse, cap));
    const kernel::Exl3GroupedChunkMap cm_view{d_chunks.p, d_chunk_count.p, fuse};
    kernel::Exl3GemmArgs up_cm = up_args;
    up_cm.output = d_up_cm.p;
    up_cm.pre_rotated_codes = d_cu_cm.p;
    up_cm.pre_rotated_scales = d_su_cm.p;
    HIP_OK(kernel::launch_exl3_mul24_grouped(up_cm, 1u, n / 128u, group_count, nullptr, cm_view));
    HIP_OK(kernel::launch_exl3_mul24_grouped_prerot_up_swiglu_activate(
        up_cm, d_gate_out.p, n, d_suh_d.p, static_cast<uint64_t>(n) * 2u,
        d_cd_cm.p, d_sd_cm.p, 1u, n / 128u, group_count, nullptr, cm_view));
    HIP_OK(hipDeviceSynchronize());

    std::vector<int8_t> cg_r(static_cast<size_t>(plane_rows) * k), cg_p(cg_r.size());
    std::vector<int8_t> cu_r(cg_r.size()), cu_p(cg_r.size());
    std::vector<float> sg_r(static_cast<size_t>(plane_rows) * scale_stride), sg_p(sg_r.size());
    std::vector<float> su_r(sg_r.size()), su_p(sg_r.size());
    std::vector<int8_t> cd_r(static_cast<size_t>(plane_rows) * n), cd_f(cd_r.size()), cd_c(cd_r.size());
    std::vector<float> sd_r(static_cast<size_t>(plane_rows) * down_scale_stride), sd_f(sd_r.size()), sd_c(sd_r.size());
    std::vector<uint16_t> up_ref_h(gate_out.size()), up_cm_h(gate_out.size());
    uint32_t h_chunk_count = 0u;
    HIP_OK(hipMemcpy(&h_chunk_count, d_chunk_count.p, sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(up_ref_h.data(), d_up_out.p, up_ref_h.size() * 2u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(up_cm_h.data(), d_up_cm.p, up_cm_h.size() * 2u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(cd_c.data(), d_cd_cm.p, cd_c.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sd_c.data(), d_sd_cm.p, sd_c.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(cg_r.data(), d_cg_ref.p, cg_r.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(cg_p.data(), d_cg_pair.p, cg_p.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(cu_r.data(), d_cu_ref.p, cu_r.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(cu_p.data(), d_cu_pair.p, cu_p.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sg_r.data(), d_sg_ref.p, sg_r.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sg_p.data(), d_sg_pair.p, sg_p.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(su_r.data(), d_su_ref.p, su_r.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(su_p.data(), d_su_pair.p, su_p.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(cd_r.data(), d_cd_ref.p, cd_r.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(cd_f.data(), d_cd_fused.p, cd_f.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sd_r.data(), d_sd_ref.p, sd_r.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sd_f.data(), d_sd_fused.p, sd_f.size() * 4u, hipMemcpyDeviceToHost));

    size_t pair_bad = 0u, fused_code_bad = 0u, fused_scale_bad = 0u, cm_bad = 0u;
    std::vector<uint2> entries(cap + 1);
    HIP_OK(hipMemcpy(entries.data(), d_chunks.p, entries.size() * sizeof(uint2), hipMemcpyDeviceToHost));
    if (h_chunk_count != expected_chunks.size() || entries[cap].x != UINT32_MAX ||
        entries[cap].y != UINT32_MAX) ++cm_bad;
    for (size_t i = 0; i < expected_chunks.size(); ++i) {
        if (entries[i].x != expected_chunks[i].x || entries[i].y != expected_chunks[i].y) ++cm_bad;
    }
    HIP_OK(hipMemset(d_gc.p, 0, sizeof(uint32_t)));
    HIP_OK(kernel::launch_exl3_grouped_activate_pair(
        d_in.p, d_suh_g.p, d_suh_u.p, d_cg_cm.p, d_sg_cm.p, d_cu_cm.p, d_su_cm.p,
        d_ge.p, d_gr.p, d_gc.p, nullptr, d_rt.p, plane_rows, k, k,
        static_cast<uint64_t>(k) * 2u, static_cast<uint64_t>(k) * 2u, nullptr,
        d_eb.p, d_chunks.p, d_chunk_count.p, fuse, cap));
    uint32_t empty_count = UINT32_MAX;
    HIP_OK(hipMemcpy(&empty_count, d_chunk_count.p, sizeof(empty_count), hipMemcpyDeviceToHost));
    if (empty_count != 0u) ++cm_bad;
    if (up_ref_h != up_cm_h || cd_f != cd_c || sd_f != sd_c) ++cm_bad;
    for (uint32_t g = 0u; g < group_count; ++g) {
        for (uint32_t r = 0u; r < group_rows[g]; ++r) {
            const uint32_t row = g * kRowTile + r;
            if (std::memcmp(&cg_r[row * k], &cg_p[row * k], k) != 0 ||
                std::memcmp(&cu_r[row * k], &cu_p[row * k], k) != 0 ||
                std::memcmp(&sg_r[row * scale_stride], &sg_p[row * scale_stride], scale_stride * 4u) != 0 ||
                std::memcmp(&su_r[row * scale_stride], &su_p[row * scale_stride], scale_stride * 4u) != 0)
                ++pair_bad;
            for (uint32_t c = 0u; c < n; ++c) {
                const int diff = std::abs(static_cast<int>(cd_r[row * n + c]) - static_cast<int>(cd_f[row * n + c]));
                if (diff > 1) ++fused_code_bad;
            }
            for (uint32_t sb = 0u; sb < down_scale_stride; ++sb) {
                const float a = sd_r[row * down_scale_stride + sb];
                const float b = sd_f[row * down_scale_stride + sb];
                if (std::fabs(a - b) > 1e-4f * std::fmax(1.0f, std::fabs(a))) ++fused_scale_bad;
            }
        }
    }
    const bool ok = pair_bad == 0u && fused_code_bad == 0u && fused_scale_bad == 0u && cm_bad == 0u;
    std::printf("%s: pair_bad=%zu fused_code_bad=%zu fused_scale_bad=%zu cm_bad=%zu chunks=%u %s\n",
                name, pair_bad, fused_code_bad, fused_scale_bad, cm_bad, h_chunk_count, ok ? "ok" : "FAIL");
    return ok;
}

bool run_mod4_parity_case(uint32_t seed, uint32_t tp_size = 4u) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr uint32_t kExperts = 8u;
    constexpr uint32_t kHidden = 2560u;
    constexpr uint32_t kInter = 640u;
    const uint32_t kMaxLocal = exl3::exl3_mod4_max_local_width(kInter, tp_size);
    constexpr uint32_t kBits = 4u;
    constexpr uint64_t kWordsPerTile = 16u * kBits;
    const std::vector<Group> groups = {{0, 1}, {1, 2}, {2, 1}, {3, 3}, {4, 1}, {5, 2}, {6, 1}, {7, 2}};
    const uint32_t group_count = static_cast<uint32_t>(groups.size());
    const uint32_t plane_rows = group_count * kRowTile;

    const uint64_t gu_kt = kHidden / 16u;
    const uint64_t gu_nt = kInter / 16u;
    const uint64_t dn_kt = kInter / 16u;
    const uint64_t dn_nt = kHidden / 16u;
    const uint64_t gu_expert_words = gu_kt * gu_nt * kWordsPerTile;
    const uint64_t dn_expert_words = dn_kt * dn_nt * kWordsPerTile;

    std::vector<uint16_t> gate_t(kExperts * gu_expert_words), up_t(kExperts * gu_expert_words),
        down_t(kExperts * dn_expert_words);
    std::vector<uint16_t> gate_suh(kExperts * kHidden), gate_svh(kExperts * kInter),
        up_suh(kExperts * kHidden), up_svh(kExperts * kInter),
        down_suh(kExperts * kInter), down_svh(kExperts * kHidden);
    for (auto& w : gate_t) w = static_cast<uint16_t>(rng());
    for (auto& w : up_t) w = static_cast<uint16_t>(rng());
    for (auto& w : down_t) w = static_cast<uint16_t>(rng());
    for (auto* v : {&gate_suh, &up_suh, &down_suh})
        for (auto& s : *v) s = f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto* v : {&gate_svh, &up_svh, &down_svh})
        for (auto& s : *v) s = f16_bits(0.5f + 0.25f * std::fabs(nd(rng)));

    std::vector<uint16_t> input(plane_rows * kHidden);
    for (auto& v : input) v = shelf::f32_to_bf16_rne(0.25f * nd(rng));
    std::vector<uint32_t> group_expert(group_count), group_rows(group_count);
    std::vector<uint32_t> expert_begin(kExperts + 1u, 0u);
    std::vector<uint8_t> row_written(plane_rows, 0u);
    for (uint32_t g = 0u; g < group_count; ++g) {
        group_expert[g] = groups[g].expert;
        group_rows[g] = groups[g].rows;
        for (uint32_t r = 0u; r < groups[g].rows; ++r) row_written[g * kRowTile + r] = 1u;
        ++expert_begin[groups[g].expert + 1u];
    }
    for (uint32_t e = 0u; e < kExperts; ++e) expert_begin[e + 1u] += expert_begin[e];

    Dev<uint16_t> d_in(input.size()), d_gate_t(gate_t.size()), d_up_t(up_t.size()), d_down_t(down_t.size());
    Dev<uint16_t> d_gate_suh(gate_suh.size()), d_gate_svh(gate_svh.size()),
        d_up_suh(up_suh.size()), d_up_svh(up_svh.size()),
        d_down_suh(down_suh.size()), d_down_svh(down_svh.size());
    Dev<uint32_t> d_ge(group_count), d_gr(group_count), d_gc(1u), d_eb(expert_begin.size());
    Dev<uint16_t> d_mid(plane_rows * kInter);
    Dev<float> d_ref_out(plane_rows * kHidden);
    Dev<float> d_split_partial(4u * 1024u * 1024u);
    HIP_OK(hipMemcpy(d_in.p, input.data(), input.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gate_t.p, gate_t.data(), gate_t.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_up_t.p, up_t.data(), up_t.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_down_t.p, down_t.data(), down_t.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gate_suh.p, gate_suh.data(), gate_suh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gate_svh.p, gate_svh.data(), gate_svh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_up_suh.p, up_suh.data(), up_suh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_up_svh.p, up_svh.data(), up_svh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_down_suh.p, down_suh.data(), down_suh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_down_svh.p, down_svh.data(), down_svh.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ge.p, group_expert.data(), group_count * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gr.p, group_rows.data(), group_count * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gc.p, &group_count, 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_eb.p, expert_begin.data(), expert_begin.size() * 4, hipMemcpyHostToDevice));

    kernel::Exl3GemmArgs gate_ref{};
    gate_ref.trellis = d_gate_t.p;
    gate_ref.suh = d_gate_suh.p;
    gate_ref.svh = d_gate_svh.p;
    gate_ref.input = d_in.p;
    gate_ref.output = d_mid.p;
    gate_ref.rows = kRowTile;
    gate_ref.out_features = kInter;
    gate_ref.k = kHidden;
    gate_ref.input_row_stride = kHidden;
    gate_ref.output_row_stride = kInter;
    gate_ref.output_dtype = 0u;
    gate_ref.ka = kBits;
    gate_ref.groups = 2u;
    gate_ref.group_expert = d_ge.p;
    gate_ref.group_rows = d_gr.p;
    gate_ref.group_count = d_gc.p;
    gate_ref.expert_group_begin = d_eb.p;
    gate_ref.trellis_batch_stride = gu_expert_words * 2u;
    gate_ref.suh_batch_stride = kHidden * 2u;
    gate_ref.svh_batch_stride = kInter * 2u;
    kernel::Exl3GemmArgs up_ref = gate_ref;
    up_ref.trellis = d_up_t.p;
    up_ref.suh = d_up_suh.p;
    up_ref.svh = d_up_svh.p;
    HIP_OK(kernel::launch_exl3_mul24_grouped_gate_up_swiglu(
        gate_ref, up_ref, d_mid.p, kInter, 1u, group_count, 1u, nullptr));

    kernel::Exl3GemmArgs dn_ref{};
    dn_ref.trellis = d_down_t.p;
    dn_ref.suh = d_down_suh.p;
    dn_ref.svh = d_down_svh.p;
    dn_ref.input = d_mid.p;
    dn_ref.output = d_ref_out.p;
    dn_ref.rows = kRowTile;
    dn_ref.out_features = kHidden;
    dn_ref.k = kInter;
    dn_ref.input_row_stride = kInter;
    dn_ref.output_row_stride = kHidden;
    dn_ref.output_dtype = 1u;
    dn_ref.ka = kBits;
    dn_ref.groups = 2u;
    dn_ref.group_expert = d_ge.p;
    dn_ref.group_rows = d_gr.p;
    dn_ref.group_count = d_gc.p;
    dn_ref.expert_group_begin = d_eb.p;
    dn_ref.trellis_batch_stride = dn_expert_words * 2u;
    dn_ref.suh_batch_stride = kInter * 2u;
    dn_ref.svh_batch_stride = kHidden * 2u;
    HIP_OK(kernel::launch_exl3_mul24_grouped(dn_ref, 1u, kHidden / 128u, group_count, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> ref_out(plane_rows * kHidden);
    HIP_OK(hipMemcpy(ref_out.data(), d_ref_out.p, ref_out.size() * 4, hipMemcpyDeviceToHost));

    std::vector<float> sum_inline(plane_rows * kHidden, 0.0f);
    std::vector<float> sum_prerot(plane_rows * kHidden, 0.0f);
    std::vector<float> sum_splitk(plane_rows * kHidden, 0.0f);
    std::vector<float> sum_fused_nt2(plane_rows * kHidden, 0.0f);
    for (uint32_t rank = 0u; rank < tp_size; ++rank) {
        const uint32_t p_col = exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisColN, rank, kInter, tp_size);
        const uint32_t p_row = exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisRowK, rank, kInter, tp_size);
        const uint32_t total_blocks = exl3::exl3_mod4_total_blocks(kExperts, p_col);
        const uint64_t gu_blk_words = gu_kt * 8u * kWordsPerTile;
        const uint64_t dn_blk_words = 8u * dn_nt * kWordsPerTile;
        std::vector<uint16_t> r_gate_t(total_blocks * gu_blk_words), r_up_t(total_blocks * gu_blk_words),
            r_down_t(total_blocks * dn_blk_words);
        std::vector<uint16_t> r_gate_svh(total_blocks * 128u), r_up_svh(total_blocks * 128u),
            r_down_suh(total_blocks * 128u);
        for (uint32_t e = 0u; e < kExperts; ++e) {
            const uint32_t b_cnt = exl3::exl3_mod4_expert_blocks(e, p_col);
            const uint32_t g_blk = exl3::exl3_mod4_global_block_offset(e, p_col);
            const uint32_t l_blk = exl3::exl3_mod4_block_offset(e, p_col);
            const uint64_t local_nt = b_cnt * 8u;
            for (uint64_t kt = 0u; kt < gu_kt; ++kt) {
                const uint64_t src_off = e * gu_expert_words + (kt * gu_nt + g_blk * 8u) * kWordsPerTile;
                const uint64_t dst_off = l_blk * gu_blk_words + kt * local_nt * kWordsPerTile;
                std::memcpy(r_gate_t.data() + dst_off, gate_t.data() + src_off, local_nt * kWordsPerTile * 2);
                std::memcpy(r_up_t.data() + dst_off, up_t.data() + src_off, local_nt * kWordsPerTile * 2);
            }
            std::memcpy(r_gate_svh.data() + l_blk * 128u, gate_svh.data() + e * kInter + g_blk * 128u, b_cnt * 128u * 2);
            std::memcpy(r_up_svh.data() + l_blk * 128u, up_svh.data() + e * kInter + g_blk * 128u, b_cnt * 128u * 2);
            std::memcpy(r_down_t.data() + l_blk * dn_blk_words,
                        down_t.data() + e * dn_expert_words + g_blk * dn_blk_words,
                        b_cnt * dn_blk_words * 2);
            std::memcpy(r_down_suh.data() + l_blk * 128u, down_suh.data() + e * kInter + g_blk * 128u, b_cnt * 128u * 2);
        }

        Dev<uint16_t> dr_gate_t(r_gate_t.size()), dr_up_t(r_up_t.size()), dr_down_t(r_down_t.size());
        Dev<uint16_t> dr_gate_svh(r_gate_svh.size()), dr_up_svh(r_up_svh.size()), dr_down_suh(r_down_suh.size());
        Dev<uint16_t> dr_mid(plane_rows * kMaxLocal);
        Dev<float> dr_out(plane_rows * kHidden);
        Dev<uint8_t> dr_codes(plane_rows * kMaxLocal);
        Dev<float> dr_scales(plane_rows * (kMaxLocal / 128u));
        HIP_OK(hipMemcpy(dr_gate_t.p, r_gate_t.data(), r_gate_t.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dr_up_t.p, r_up_t.data(), r_up_t.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dr_down_t.p, r_down_t.data(), r_down_t.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dr_gate_svh.p, r_gate_svh.data(), r_gate_svh.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dr_up_svh.p, r_up_svh.data(), r_up_svh.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dr_down_suh.p, r_down_suh.data(), r_down_suh.size() * 2, hipMemcpyHostToDevice));

        kernel::Exl3GemmArgs gate_r = gate_ref;
        gate_r.trellis = dr_gate_t.p;
        gate_r.svh = dr_gate_svh.p;
        gate_r.output = dr_mid.p;
        gate_r.out_features = kMaxLocal;
        gate_r.output_row_stride = kMaxLocal;
        gate_r.trellis_batch_stride = gu_blk_words * 2u;
        gate_r.svh_batch_stride = 128u * 2u;
        gate_r.exl3_mod4_packed = p_col;
        kernel::Exl3GemmArgs up_r = gate_r;
        up_r.trellis = dr_up_t.p;
        up_r.suh = d_up_suh.p;
        up_r.svh = dr_up_svh.p;
        HIP_OK(kernel::launch_exl3_mul24_grouped_gate_up_swiglu(
            gate_r, up_r, dr_mid.p, kMaxLocal, 1u, group_count, 1u, nullptr));

        kernel::Exl3GemmArgs dn = dn_ref;
        dn.trellis = dr_down_t.p;
        dn.suh = dr_down_suh.p;
        dn.input = dr_mid.p;
        dn.output = dr_out.p;
        dn.k = kMaxLocal;
        dn.input_row_stride = kMaxLocal;
        dn.trellis_batch_stride = dn_blk_words * 2u;
        dn.suh_batch_stride = 128u * 2u;
        dn.exl3_mod4_packed = p_row;
        HIP_OK(kernel::launch_exl3_mul24_grouped(dn, 1u, kHidden / 128u, group_count, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> part(plane_rows * kHidden);
        HIP_OK(hipMemcpy(part.data(), dr_out.p, part.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0u; i < part.size(); ++i) sum_inline[i] += part[i];

        HIP_OK(kernel::launch_exl3_grouped_activate(
            dr_mid.p, dr_down_suh.p, dr_codes.p, dr_scales.p, d_ge.p, d_gr.p, d_gc.p, nullptr,
            nullptr, plane_rows, kMaxLocal, kMaxLocal, 128u * 2u, nullptr, p_row));
        dn.groups = 4u;
        dn.pre_rotated_codes = dr_codes.p;
        dn.pre_rotated_scales = dr_scales.p;
        HIP_OK(kernel::launch_exl3_mul24_grouped(dn, 1u, kHidden / 128u, group_count, nullptr));
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemcpy(part.data(), dr_out.p, part.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0u; i < part.size(); ++i) sum_prerot[i] += part[i];

        HIP_OK(kernel::launch_exl3_mul24_grouped_gate_up_swiglu(
            gate_r, up_r, dr_mid.p, kMaxLocal, 1u, group_count, 1u, nullptr,
            d_split_partial.p, 4ull * 1024ull * 1024ull * sizeof(float), 3u));
        dn.groups = 2u;
        dn.pre_rotated_codes = nullptr;
        dn.pre_rotated_scales = nullptr;
        HIP_OK(kernel::launch_exl3_mul24_grouped(dn, 1u, kHidden / 128u, group_count, nullptr));
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemcpy(part.data(), dr_out.p, part.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0u; i < part.size(); ++i) sum_splitk[i] += part[i];

        Dev<int8_t> dr_cg(static_cast<size_t>(plane_rows) * kHidden);
        Dev<float> dr_sg(static_cast<size_t>(plane_rows) * (kHidden / 128u));
        Dev<uint2> dr_chunks(group_count);
        Dev<uint32_t> dr_chunk_count(1u);
        HIP_OK(hipMemset(dr_chunk_count.p, 0, sizeof(uint32_t)));
        HIP_OK(kernel::launch_exl3_grouped_activate_pair(
            d_in.p, d_gate_suh.p, nullptr, dr_cg.p, dr_sg.p, nullptr, nullptr,
            d_ge.p, d_gr.p, d_gc.p, nullptr, nullptr, plane_rows, kHidden, kHidden,
            static_cast<uint64_t>(kHidden) * 2u, 0u, nullptr,
            d_eb.p, dr_chunks.p, dr_chunk_count.p, 4u, group_count));
        const kernel::Exl3GroupedChunkMap cm_r{dr_chunks.p, dr_chunk_count.p, 4u};
        kernel::Exl3GemmArgs gate_p = gate_r;
        gate_p.groups = 4u;
        gate_p.pre_rotated_codes = dr_cg.p;
        gate_p.pre_rotated_scales = dr_sg.p;
        HIP_OK(kernel::launch_exl3_mul24_grouped(gate_p, 1u, kMaxLocal / 128u, group_count, nullptr, cm_r));
        HIP_OK(kernel::launch_exl3_grouped_activate_pair(
            d_in.p, d_up_suh.p, nullptr, dr_cg.p, dr_sg.p, nullptr, nullptr,
            d_ge.p, d_gr.p, d_gc.p, nullptr, nullptr, plane_rows, kHidden, kHidden,
            static_cast<uint64_t>(kHidden) * 2u, 0u, nullptr,
            nullptr, nullptr, nullptr, 0u, 0u));
        kernel::Exl3GemmArgs up_p = up_r;
        up_p.groups = 4u;
        up_p.pre_rotated_codes = dr_cg.p;
        up_p.pre_rotated_scales = dr_sg.p;
        HIP_OK(kernel::launch_exl3_mul24_grouped_prerot_up_swiglu_activate(
            up_p, dr_mid.p, kMaxLocal, dr_down_suh.p, 128u * 2u,
            dr_codes.p, dr_scales.p, 1u, kMaxLocal / 128u, group_count, nullptr, cm_r));
        kernel::Exl3GemmArgs dn_nt2 = dn;
        dn_nt2.groups = 4u;
        dn_nt2.pre_rotated_codes = dr_codes.p;
        dn_nt2.pre_rotated_scales = dr_scales.p;
        HIP_OK(kernel::launch_exl3_mul24_grouped(dn_nt2, 2u, kHidden / 256u, group_count, nullptr, cm_r));
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemcpy(part.data(), dr_out.p, part.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0u; i < part.size(); ++i) sum_fused_nt2[i] += part[i];
    }

    float max_ref = 0.0f;
    float max_err_inline = 0.0f;
    float max_err_prerot = 0.0f;
    float max_err_splitk = 0.0f;
    float max_err_fused_nt2 = 0.0f;
    for (uint32_t row = 0u; row < plane_rows; ++row) {
        if (!row_written[row]) continue;
        for (uint32_t c = 0u; c < kHidden; ++c) {
            const size_t i = static_cast<size_t>(row) * kHidden + c;
            const float ref = ref_out[i];
            if (!std::isfinite(ref) || !std::isfinite(sum_inline[i]) ||
                !std::isfinite(sum_prerot[i]) || !std::isfinite(sum_splitk[i]) ||
                !std::isfinite(sum_fused_nt2[i])) return false;
            max_ref = std::fmax(max_ref, std::fabs(ref));
            max_err_inline = std::fmax(max_err_inline, std::fabs(sum_inline[row * kHidden + c] - ref));
            max_err_prerot = std::fmax(max_err_prerot, std::fabs(sum_prerot[row * kHidden + c] - ref));
            max_err_splitk = std::fmax(max_err_splitk, std::fabs(sum_splitk[row * kHidden + c] - ref));
            max_err_fused_nt2 = std::fmax(max_err_fused_nt2, std::fabs(sum_fused_nt2[row * kHidden + c] - ref));
        }
    }
    const float tol = 2e-6f * max_ref;
    const bool ok = max_ref > 0.0f && max_err_inline <= tol && max_err_prerot <= tol &&
                    max_err_splitk <= tol && max_err_fused_nt2 <= tol;
    std::printf("mod%u-parity: max_ref=%g err_inline=%g err_prerot=%g err_splitk=%g err_fused_nt2=%g tol=%g %s\n",
                tp_size, max_ref, max_err_inline, max_err_prerot, max_err_splitk, max_err_fused_nt2, tol, ok ? "ok" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    int failed = 0;
    uint32_t seed = 1;
    auto run = [&](const Case& c) {
        if (!run_case(c, seed++)) ++failed;
    };
    // Experts: 0 has a full group, 1 has no token, 2 has 3 rows, 3 has three groups (16 / 16 / 5 rows, fused on request).
    const std::vector<Group> mixed = {{0, 16}, {2, 3}, {3, 16}, {3, 16}, {3, 5}};
    run({"heat-alloc", 4, 256, 512, 0, mixed, true, true, false, false, true});
    for (uint32_t rate : {5u, 7u, 9u}) {
        run({"half", 4, 256, 512, rate / 2u, mixed, true, false, false, true});
    }
    for (uint32_t bits : {1u, 2u, 3u, 4u, 5u, 6u, 8u}) {
        run({"nt1", 4, 256, 512, bits, mixed, false, false, false});
        run({"nt1-fuse", 4, 256, 512, bits, mixed, true, false, false});
    }
    run({"nt2", 4, 384, 1024, 3, mixed, false, false, false});
    run({"nt2-fuse", 4, 384, 1024, 3, mixed, true, false, false});
    run({"nt2-fuse-tokenrows", 4, 384, 1024, 4, mixed, true, true, false});
    run({"nt1-tokenrows", 4, 256, 512, 2, mixed, false, true, false});
    run({"bf16-out", 4, 256, 512, 3, mixed, true, true, true});
    run({"single-row", 2, 128, 128, 4, {{1, 1}}, false, false, false});
    // Zero-row groups, one-token experts and a heavily loaded expert (six full groups plus a short one).
    run({"zero-and-one", 3, 256, 512, 3, {{0, 0}, {1, 1}, {2, 16}, {2, 0}}, true, true, false});
    run({"heavy-expert", 2, 384, 512, 4, {{0, 16}, {0, 16}, {0, 16}, {0, 16}, {0, 16}, {0, 16}, {0, 7}, {1, 2}},
         true, true, false});
    run({"heavy-expert-nt2-bf16", 2, 384, 1024, 2, {{0, 16}, {0, 16}, {0, 16}, {0, 9}, {1, 2}}, true, true, true});
    const std::vector<Group> cap_bounds =
        build_boundary_groups({1u, 15u, 16u, 33u, 64u, 97u, 128u, 256u});
    run({"cap-bounds-nt1-b4-bf16", 8, 256, 512, 4, cap_bounds, true, true, true});
    run({"cap-bounds-nt1-b4-f32", 8, 256, 512, 4, cap_bounds, true, false, false});
    run({"cap-bounds-nt2-b4-bf16", 8, 256, 1024, 4, cap_bounds, true, true, true});
    run({"cap-bounds-nt1-b3-f32", 8, 256, 512, 3, cap_bounds, true, true, false});
    run({"cap-bounds-heat-alloc", 8, 256, 512, 0, cap_bounds, true, true, true, false, true});
    if (!run_prerot_fuse_modes_case("prerot-sweep-b4-bf16", 256, 512, 4, true, true, seed++)) ++failed;
    if (!run_prerot_fuse_modes_case("prerot-sweep-b4-f32", 384, 1024, 4, false, false, seed++)) ++failed;
    if (!run_prerot_fuse_modes_case("prerot-sweep-b3-bf16", 256, 512, 3, true, true, seed++)) ++failed;
    if (!run_prerot_fuse_modes_case("prerot-offset-codes", 128, 128, 4, true, true, seed++, 4u)) ++failed;
    if (!run_prerot_fuse_modes_case("prerot-offset-svh", 128, 128, 4, true, true, seed++, 0u, 1u)) ++failed;
    // Long K selects the paired-stage kernel (8+ K chunks), including an odd chunk count.
    run({"pair-k10-nt1", 2, 1280, 512, 3, {{0, 16}, {0, 16}, {0, 16}, {0, 9}, {1, 2}}, false, false, false});
    run({"pair-k10-nt1-fuse", 2, 1280, 512, 3, {{0, 16}, {0, 16}, {0, 16}, {0, 9}, {1, 2}}, true, true, false});
    run({"pair-k9-nt1", 2, 1152, 512, 3, {{0, 16}, {0, 16}, {0, 16}, {0, 9}, {1, 2}}, true, true, false});
    run({"pair-k8-nt2", 2, 1024, 1024, 3, {{0, 16}, {0, 16}, {0, 16}, {0, 9}, {1, 2}},
         false, false, false});
    run({"pair-k9-nt2", 2, 1152, 1024, 3, {{0, 16}, {0, 16}, {0, 16}, {0, 9}, {1, 2}},
         true, true, false});
    run({"pair-k11-nt2", 2, 1408, 1024, 3, {{0, 16}, {0, 16}, {0, 16}, {0, 9}, {1, 2}},
         true, true, false});
    if (!run_split_case(seed++)) ++failed;
    const std::vector<Group> moe_verify = {{0, 1}, {1, 1}, {2, 2}, {3, 0}, {4, 3}, {5, 1}};
    if (!run_gate_up_swiglu_case("gu-swiglu-nt1-b4-bf16", 6, 2048, 512, 4, 1, true, true, true, moe_verify, seed++)) ++failed;
    if (!run_gate_up_swiglu_case("gu-swiglu-nt2-b4-bf16", 6, 2048, 512, 4, 2, true, true, true, moe_verify, seed++)) ++failed;
    if (!run_gate_up_swiglu_case("gu-swiglu-nt1-b3-bf16", 6, 256, 512, 3, 1, false, false, true, moe_verify, seed++)) ++failed;
    if (!run_gate_up_swiglu_case("gu-swiglu-nt2-b3-f32", 6, 1152, 512, 3, 2, true, true, false, moe_verify, seed++)) ++failed;
    const std::vector<Group> prefill_cap128 = {
        {0, 16}, {0, 16}, {0, 16}, {0, 16}, {0, 16}, {0, 16}, {0, 16}, {0, 16},
        {0, 7}, {1, 0}, {2, 11}, {3, 16}, {3, 5}};
    for (uint32_t bits : {5u, 6u}) {
        for (uint32_t nt : {1u, 2u})
            if (!run_gate_up_swiglu_case("gate-up-tail", 6, 1152, 512, bits, nt, true, true, true, moe_verify, seed++)) ++failed;
        for (uint32_t groups : {4u, 6u, 8u})
            if (!run_prefill_fused_up_swiglu_case("prefill-up-tail", 4, 384, 512, bits, prefill_cap128, seed++, groups)) ++failed;
    }
    if (!run_prefill_fused_up_swiglu_case("prefill-fused-up-swiglu-b4", 4, 2048, 512, 4, prefill_cap128, seed++)) ++failed;
    if (!run_prefill_fused_up_swiglu_case("empty-chunk-map", 1, 128, 128, 4,
                                         {{0, 0}}, seed++, 4u)) ++failed;
    std::vector<Group> many_groups(513u, {0u, 16u});
    many_groups.back().rows = 1u;
    if (!run_prefill_fused_up_swiglu_case("multiple-map-strips", 1, 128, 128, 4,
                                         many_groups, seed++, 6u)) ++failed;
    if (!run_mod4_parity_case(seed++, 4u)) ++failed;
    if (!run_mod4_parity_case(seed++, 2u)) ++failed;
    if (failed != 0) {
        std::printf("FAILED: %d case(s)\n", failed);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
