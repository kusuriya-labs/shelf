#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/kernels/optimized/detail/device_arch.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

shelf::bf16_t to_bf16(float value) {
    return shelf::bf16_t{
        static_cast<std::uint16_t>(__bfloat16_as_ushort(__float2bfloat16(value)))};
}

float from_bf16(shelf::bf16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value.data) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::uint16_t f16_bits(float value) {
    const shelf::fp16_t h = shelf::f32_to_fp16(value);
    std::uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

template <typename T>
T* alloc_dev(std::size_t count) {
    T* p = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(count, 1u) * sizeof(T)) !=
        hipSuccess) {
        std::printf("FAIL hipMalloc %zu\n", count * sizeof(T));
        std::exit(1);
    }
    return p;
}

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (src.empty()) return;
    if (hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) {
        std::printf("FAIL upload %zu\n", src.size());
        std::exit(1);
    }
}

template <typename T>
void download(std::vector<T>& dst, const T* src) {
    if (dst.empty()) return;
    if (hipMemcpy(dst.data(), src, dst.size() * sizeof(T), hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("FAIL download %zu\n", dst.size());
        std::exit(1);
    }
}

float pseudo_rand(std::uint32_t seed) {
    seed ^= seed << 13u;
    seed ^= seed >> 17u;
    seed ^= seed << 5u;
    return (static_cast<float>(seed & 0xFFFFu) / 32768.0f) - 1.0f;
}

void run_down_combine_case(std::uint32_t tokens, std::uint32_t experts, std::uint32_t top_k,
                           std::uint32_t k, std::uint32_t n, std::uint32_t groups,
                           std::uint32_t n_tiles, bool with_shared, bool gate_sigmoid,
                           bool gate_bf16, bool partial_rows, bool inject_nan) {
    const std::uint32_t group_cap = shelf::kernel::moe_group_count_upper_bound(tokens, experts, top_k);
    const std::uint32_t row_cap = shelf::kernel::moe_group_row_capacity(tokens, experts, top_k);
    const std::uint32_t k_tiles = k / 16u;
    const std::uint32_t n_tiles_total = n / 16u;
    const std::uint32_t ka = 4u;
    const std::uint32_t tile_words = 16u * ka;
    const std::uint64_t trellis_stride =
        static_cast<std::uint64_t>(k_tiles) * n_tiles_total * tile_words * sizeof(std::uint16_t);
    const std::uint64_t suh_stride = static_cast<std::uint64_t>(k) * sizeof(std::uint16_t);
    const std::uint64_t svh_stride = static_cast<std::uint64_t>(n) * sizeof(std::uint16_t);

    std::vector<std::uint16_t> h_trellis(
        static_cast<std::size_t>(experts) * k_tiles * n_tiles_total * tile_words);
    for (std::size_t i = 0u; i < h_trellis.size(); ++i) {
        h_trellis[i] = static_cast<std::uint16_t>((i * 41u + 19u) & 0xFFFFu);
    }
    std::vector<std::uint16_t> h_suh(static_cast<std::size_t>(experts) * k);
    for (std::size_t i = 0u; i < h_suh.size(); ++i) {
        h_suh[i] = f16_bits((i & 1u) ? 1.0f : -1.0f);
    }
    std::vector<std::uint16_t> h_svh(static_cast<std::size_t>(experts) * n);
    for (std::size_t i = 0u; i < h_svh.size(); ++i) {
        h_svh[i] = f16_bits(0.15f + 0.05f * static_cast<float>(i % 7u));
    }

    std::vector<std::vector<std::pair<std::uint32_t, float>>> per_expert(experts);
    std::vector<float> h_sel_weight(static_cast<std::size_t>(tokens) * top_k, 0.0f);
    std::vector<std::int32_t> h_slot_row_of(static_cast<std::size_t>(tokens) * top_k, -1);

    for (std::uint32_t t = 0u; t < tokens; ++t) {
        float wsum = 0.0f;
        std::vector<float> ws(top_k);
        for (std::uint32_t j = 0u; j < top_k; ++j) {
            ws[j] = 0.1f + 0.05f * static_cast<float>((t + j * 3u) % 11u);
            wsum += ws[j];
        }
        for (std::uint32_t j = 0u; j < top_k; ++j) {
            const float w = ws[j] / wsum;
            h_sel_weight[static_cast<std::size_t>(t) * top_k + j] = w;
            if (partial_rows && (t == 0u || ((t + j) % 3u == 0u))) {
                continue;
            }
            const std::uint32_t e = (t * 7u + j * 5u) % experts;
            per_expert[e].push_back({t * top_k + j, w});
        }
    }

    std::vector<std::uint32_t> h_group_expert(group_cap, 0u);
    std::vector<std::uint32_t> h_group_rows(group_cap, 0u);
    std::vector<std::uint32_t> h_group_base(group_cap, 0u);
    std::vector<std::uint32_t> h_expert_group_begin(experts + 1u, 0u);
    std::vector<std::int32_t> h_row_token(row_cap, -1);
    std::uint32_t g_cur = 0u;
    for (std::uint32_t e = 0u; e < experts; ++e) {
        h_expert_group_begin[e] = g_cur;
        const std::size_t cnt = per_expert[e].size();
        for (std::size_t off = 0u; off < cnt; off += 16u) {
            const std::uint32_t gr = static_cast<std::uint32_t>(std::min<std::size_t>(16u, cnt - off));
            h_group_expert[g_cur] = e;
            h_group_rows[g_cur] = gr;
            h_group_base[g_cur] = g_cur;
            for (std::uint32_t r = 0u; r < gr; ++r) {
                const std::uint32_t slot = per_expert[e][off + r].first;
                const std::uint32_t row = g_cur * 16u + r;
                h_row_token[row] = static_cast<std::int32_t>(slot / top_k);
                h_slot_row_of[slot] = static_cast<std::int32_t>(row);
            }
            ++g_cur;
        }
    }
    h_expert_group_begin[experts] = g_cur;
    std::vector<std::uint32_t> h_group_count{g_cur};

    std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(row_cap) * k);
    std::vector<float> h_scales(static_cast<std::size_t>(row_cap) * (k / 128u));
    for (std::size_t i = 0u; i < h_codes.size(); ++i) {
        const int v = static_cast<int>((i * 29u + 7u) % 251u) - 125;
        h_codes[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
    }
    for (std::size_t i = 0u; i < h_scales.size(); ++i) {
        h_scales[i] = 0.01f * (1.0f + static_cast<float>(i % 7u));
    }
    if (inject_nan && g_cur > 0u) {
        h_scales[0] = std::numeric_limits<float>::quiet_NaN();
    }

    std::vector<shelf::bf16_t> h_shared(static_cast<std::size_t>(tokens) * n);
    std::vector<float> h_gate_f32(tokens);
    std::vector<shelf::bf16_t> h_gate_bf16(tokens);
    for (std::size_t i = 0u; i < h_shared.size(); ++i) {
        h_shared[i] = to_bf16(0.2f * pseudo_rand(static_cast<std::uint32_t>(3000u + i)));
    }
    for (std::uint32_t t = 0u; t < tokens; ++t) {
        const float g = 0.5f * pseudo_rand(4000u + t);
        h_gate_f32[t] = g;
        h_gate_bf16[t] = to_bf16(g);
    }

    std::uint16_t* d_trellis = alloc_dev<std::uint16_t>(h_trellis.size());
    std::uint16_t* d_suh = alloc_dev<std::uint16_t>(h_suh.size());
    std::uint16_t* d_svh = alloc_dev<std::uint16_t>(h_svh.size());
    std::uint8_t* d_codes = alloc_dev<std::uint8_t>(h_codes.size());
    float* d_scales = alloc_dev<float>(h_scales.size());
    std::uint32_t* d_ge = alloc_dev<std::uint32_t>(group_cap);
    std::uint32_t* d_gr = alloc_dev<std::uint32_t>(group_cap);
    std::uint32_t* d_gb = alloc_dev<std::uint32_t>(group_cap);
    std::uint32_t* d_egb = alloc_dev<std::uint32_t>(experts + 1u);
    std::uint32_t* d_gc = alloc_dev<std::uint32_t>(1u);
    std::int32_t* d_rt = alloc_dev<std::int32_t>(row_cap);
    float* d_sw = alloc_dev<float>(h_sel_weight.size());
    std::int32_t* d_sr = alloc_dev<std::int32_t>(h_slot_row_of.size());
    shelf::bf16_t* d_expert_out = alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(row_cap) * n);
    shelf::bf16_t* d_ref_out = alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(tokens) * n);
    shelf::bf16_t* d_fused_out = alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(tokens) * n);
    shelf::bf16_t* d_packed_bf16 =
        alloc_dev<shelf::bf16_t>(static_cast<std::size_t>(tokens) * top_k * n);
    std::int32_t* d_row_dst = alloc_dev<std::int32_t>(row_cap);
    float* d_packed_w = alloc_dev<float>(static_cast<std::size_t>(tokens) * top_k);
    std::uint32_t* d_tok_cnt = alloc_dev<std::uint32_t>(tokens);
    shelf::bf16_t* d_shared = alloc_dev<shelf::bf16_t>(h_shared.size());
    float* d_gate_f32 = alloc_dev<float>(h_gate_f32.size());
    shelf::bf16_t* d_gate_bf16 = alloc_dev<shelf::bf16_t>(h_gate_bf16.size());

    upload(d_trellis, h_trellis);
    upload(d_suh, h_suh);
    upload(d_svh, h_svh);
    upload(d_codes, h_codes);
    upload(d_scales, h_scales);
    upload(d_ge, h_group_expert);
    upload(d_gr, h_group_rows);
    upload(d_gb, h_group_base);
    upload(d_egb, h_expert_group_begin);
    upload(d_gc, h_group_count);
    upload(d_rt, h_row_token);
    upload(d_sw, h_sel_weight);
    upload(d_sr, h_slot_row_of);
    upload(d_shared, h_shared);
    upload(d_gate_f32, h_gate_f32);
    upload(d_gate_bf16, h_gate_bf16);

    shelf::kernel::Exl3GemmArgs args{};
    args.trellis = d_trellis;
    args.suh = d_suh;
    args.svh = d_svh;
    args.input = d_expert_out;
    args.output = d_expert_out;
    args.rows = shelf::kernel::kExl3W16A16RowTile;
    args.out_features = n;
    args.k = k;
    args.input_row_stride = k;
    args.output_row_stride = n;
    args.output_dtype = 0u;
    args.ka = ka;
    args.half = 0u;
    args.groups = groups;
    args.group_expert = d_ge;
    args.group_rows = d_gr;
    args.group_count = d_gc;
    args.expert_group_begin = d_egb;
    args.row_token = nullptr;
    args.group_row_base = d_gb;
    args.pre_rotated_codes = d_codes;
    args.pre_rotated_scales = d_scales;
    args.trellis_batch_stride = trellis_stride;
    args.suh_batch_stride = suh_stride;
    args.svh_batch_stride = svh_stride;

    const std::uint32_t grid_x = n / (shelf::kernel::kExl3W16A16OutBlock * n_tiles);
    check(shelf::kernel::launch_exl3_mul24_grouped(args, n_tiles, grid_x, group_cap, nullptr) ==
              hipSuccess,
          "ref down_proj launch");
    check(shelf::kernel::launch_moe_combine(
              d_ref_out, d_expert_out, d_sw, d_sr,
              with_shared ? d_shared : nullptr,
              with_shared ? (gate_bf16 ? reinterpret_cast<const float*>(d_gate_bf16) : d_gate_f32) : nullptr,
              tokens, top_k, n, n, n, 1u, true, nullptr, gate_sigmoid, nullptr, nullptr, nullptr,
              gate_bf16) == hipSuccess,
          "ref moe_combine launch");

    check(shelf::kernel::launch_exl3_grouped_combine_prep(
              d_row_dst, d_packed_w, d_tok_cnt, d_sw, d_sr, tokens, top_k, row_cap, nullptr) ==
              hipSuccess,
          "fused prep launch");
    shelf::kernel::Exl3GroupedCombineEpilogue ep{};
    ep.packed_bf16 = d_packed_bf16;
    ep.row_dst_slot = d_row_dst;
    ep.max_dst_slots = tokens * top_k;
    ep.row_stride = n;
    ep.row_capacity = row_cap;
    check(shelf::kernel::launch_exl3_mul24_grouped_prerot_down_combine(
              args, ep, n_tiles, grid_x, group_cap, nullptr) == hipSuccess,
          "fused down_combine launch");
    check(shelf::kernel::launch_moe_combine_from_packed(
              d_fused_out, d_packed_bf16, d_packed_w, d_tok_cnt,
              with_shared ? d_shared : nullptr,
              with_shared ? (gate_bf16 ? static_cast<const void*>(d_gate_bf16)
                                       : static_cast<const void*>(d_gate_f32))
                          : nullptr,
              tokens, top_k, n, n, n, n, 1u, nullptr, gate_sigmoid, gate_bf16) == hipSuccess,
          "fused combine_from_packed launch");
    check(hipDeviceSynchronize() == hipSuccess, "down_combine sync");

    std::vector<shelf::bf16_t> ref_out(static_cast<std::size_t>(tokens) * n);
    std::vector<shelf::bf16_t> fused_out(static_cast<std::size_t>(tokens) * n);
    download(ref_out, d_ref_out);
    download(fused_out, d_fused_out);

    check(std::memcmp(ref_out.data(), fused_out.data(), ref_out.size() * sizeof(ref_out[0])) == 0,
          "packed combine matches every BF16 bit");
    if (inject_nan) {
        std::size_t ref_nan = 0u;
        std::size_t fused_nan = 0u;
        for (std::size_t i = 0u; i < ref_out.size(); ++i) {
            if (std::isnan(from_bf16(ref_out[i]))) ++ref_nan;
            if (std::isnan(from_bf16(fused_out[i]))) ++fused_nan;
        }
        check(ref_nan > 0u && ref_nan == fused_nan, "down_combine nan propagation matches");
    } else {
        float max_abs = 0.0f;
        float max_rel = 0.0f;
        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        for (std::size_t i = 0u; i < ref_out.size(); ++i) {
            const float a = from_bf16(ref_out[i]);
            const float b = from_bf16(fused_out[i]);
            const float diff = std::fabs(a - b);
            const float denom = std::fmax(1.0f, std::fmax(std::fabs(a), std::fabs(b)));
            max_abs = std::fmax(max_abs, diff);
            max_rel = std::fmax(max_rel, diff / denom);
            dot += static_cast<double>(a) * static_cast<double>(b);
            na += static_cast<double>(a) * static_cast<double>(a);
            nb += static_cast<double>(b) * static_cast<double>(b);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        check(max_abs == 0.0f, "down_combine bit-exact parity (max_abs == 0)");
        check(cos_sim > 0.999999, "down_combine cosine > 0.999999");
        std::printf("down_combine M=%u nt=%u g=%u sh=%d partial=%d max_abs=%g max_rel=%g cos=%.7f\n",
                    tokens, n_tiles, groups, with_shared ? 1 : 0, partial_rows ? 1 : 0,
                    max_abs, max_rel, cos_sim);
    }

    if (!inject_nan && !partial_rows && n <= 2560u) {
        constexpr std::uint32_t kHc = 4u;
        const std::uint32_t width = n * kHc;
        std::vector<shelf::bf16_t> h_raw(static_cast<std::size_t>(tokens) * width);
        std::vector<shelf::bf16_t> h_inj(static_cast<std::size_t>(tokens) * kHc);
        std::vector<shelf::bf16_t> h_nw(width);
        for (std::size_t i = 0u; i < h_raw.size(); ++i)
            h_raw[i] = to_bf16(0.25f * pseudo_rand(static_cast<std::uint32_t>(5000u + i)));
        for (std::size_t i = 0u; i < h_inj.size(); ++i)
            h_inj[i] = to_bf16(0.5f + 0.1f * static_cast<float>(i % 4u));
        for (std::size_t i = 0u; i < h_nw.size(); ++i)
            h_nw[i] = to_bf16(0.05f * pseudo_rand(static_cast<std::uint32_t>(6000u + i)));

        shelf::bf16_t* d_raw = alloc_dev<shelf::bf16_t>(h_raw.size());
        shelf::bf16_t* d_inj = alloc_dev<shelf::bf16_t>(h_inj.size());
        shelf::bf16_t* d_nw = alloc_dev<shelf::bf16_t>(h_nw.size());
        shelf::bf16_t* d_ap_ref = alloc_dev<shelf::bf16_t>(h_raw.size());
        shelf::bf16_t* d_nm_ref = alloc_dev<shelf::bf16_t>(h_raw.size());
        shelf::bf16_t* d_ap_f = alloc_dev<shelf::bf16_t>(h_raw.size());
        shelf::bf16_t* d_nm_f = alloc_dev<shelf::bf16_t>(h_raw.size());
        upload(d_raw, h_raw);
        upload(d_inj, h_inj);
        upload(d_nw, h_nw);

        shelf::kernel::MoeCombineHyperApplyArgs ha{};
        ha.expert_output = d_expert_out;
        ha.sel_weight = d_sw;
        ha.slot_row_of = d_sr;
        ha.shared_output = with_shared ? d_shared : nullptr;
        ha.shared_gate_weight = with_shared
            ? (gate_bf16 ? static_cast<const void*>(d_gate_bf16) : static_cast<const void*>(d_gate_f32))
            : nullptr;
        ha.raw = d_raw;
        ha.injection = d_inj;
        ha.norm_weight = d_nw;
        ha.apply_output = d_ap_ref;
        ha.norm_output = d_nm_ref;
        ha.rows = tokens;
        ha.top_k = top_k;
        ha.hc = kHc;
        ha.hidden = n;
        ha.expert_row_stride = n;
        ha.shared_row_stride = n;
        ha.shared_gate_row_stride = 1u;
        ha.raw_stride = width;
        ha.injection_stride = kHc;
        ha.apply_output_stride = width;
        ha.norm_output_stride = width;
        ha.eps = 1e-6f;
        ha.include_experts = true;
        ha.gate_sigmoid = gate_sigmoid;
        ha.gate_bf16 = gate_bf16;
        ha.with_rmsnorm = true;
        check(shelf::kernel::launch_moe_combine_hyper_apply(ha, nullptr) == hipSuccess,
              "ref combine_hyper_apply launch");

        ha.packed_bf16 = d_packed_bf16;
        ha.packed_weight = d_packed_w;
        ha.tok_count = d_tok_cnt;
        ha.packed_row_stride = n;
        ha.apply_output = d_ap_f;
        ha.norm_output = d_nm_f;
        check(shelf::kernel::launch_moe_combine_hyper_apply(ha, nullptr) == hipSuccess,
              "fused combine_hyper_apply launch");
        check(hipDeviceSynchronize() == hipSuccess, "combine_hyper_apply sync");

        std::vector<shelf::bf16_t> nm_ref(h_raw.size());
        std::vector<shelf::bf16_t> nm_f(h_raw.size());
        download(nm_ref, d_nm_ref);
        download(nm_f, d_nm_f);
        float max_diff = 0.0f;
        for (std::size_t i = 0u; i < nm_ref.size(); ++i) {
            max_diff = std::fmax(max_diff, std::fabs(from_bf16(nm_ref[i]) - from_bf16(nm_f[i])));
        }
        check(max_diff == 0.0f && std::memcmp(nm_ref.data(), nm_f.data(), nm_ref.size() * sizeof(nm_ref[0])) == 0,
              "combine_hyper_apply packed bit-exact matches ref");

        (void)hipFree(d_raw);
        (void)hipFree(d_inj);
        (void)hipFree(d_nw);
        (void)hipFree(d_ap_ref);
        (void)hipFree(d_nm_ref);
        (void)hipFree(d_ap_f);
        (void)hipFree(d_nm_f);
    }

    (void)hipFree(d_trellis);
    (void)hipFree(d_suh);
    (void)hipFree(d_svh);
    (void)hipFree(d_codes);
    (void)hipFree(d_scales);
    (void)hipFree(d_ge);
    (void)hipFree(d_gr);
    (void)hipFree(d_gb);
    (void)hipFree(d_egb);
    (void)hipFree(d_gc);
    (void)hipFree(d_rt);
    (void)hipFree(d_sw);
    (void)hipFree(d_sr);
    (void)hipFree(d_expert_out);
    (void)hipFree(d_ref_out);
    (void)hipFree(d_fused_out);
    (void)hipFree(d_packed_bf16);
    (void)hipFree(d_row_dst);
    (void)hipFree(d_packed_w);
    (void)hipFree(d_tok_cnt);
    (void)hipFree(d_shared);
    (void)hipFree(d_gate_f32);
    (void)hipFree(d_gate_bf16);
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
        std::printf("SKIP no HIP device\n");
        return 0;
    }
    if (!shelf::kernel::detail::device_supports_gfx12_wmma()) {
        std::printf("SKIP gfx12 wmma unsupported\n");
        return 0;
    }
    run_down_combine_case(65u, 32u, 16u, 256u, 256u, 4u, 1u, true, true, true, false, false);
    run_down_combine_case(1u, 8u, 4u, 256u, 256u, 4u, 1u, false, false, false, false, false);
    run_down_combine_case(17u, 8u, 4u, 256u, 256u, 4u, 1u, true, true, false, false, false);
    run_down_combine_case(64u, 16u, 4u, 256u, 512u, 4u, 2u, true, true, true, false, false);
    run_down_combine_case(129u, 16u, 4u, 256u, 256u, 6u, 1u, false, false, false, true, false);
    run_down_combine_case(513u, 16u, 4u, 256u, 256u, 8u, 1u, true, true, false, false, false);
    run_down_combine_case(2048u, 32u, 4u, 256u, 512u, 4u, 2u, true, true, false, false, false);
    run_down_combine_case(32u, 8u, 4u, 256u, 256u, 4u, 1u, false, false, false, false, true);
    if (g_fail != 0) {
        std::printf("FAILED %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_moe_down_combine_fused\n");
    return 0;
}
