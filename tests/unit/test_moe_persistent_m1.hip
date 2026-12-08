#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/persistent_m1.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/runtime/program/moe_plan_scratch.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace krn = ::shelf::kernel;
namespace rt = ::shelf::runtime;

namespace {

bool reject_cooperative = false;
int failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++failed;
        std::printf("FAIL: %s\n", msg);
    }
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_f16_bits(float value) {
    const shelf::fp16_t h = shelf::f32_to_fp16(value);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

template <typename T>
T* alloc_dev(shelf::gpu::GpuArena& arena, std::size_t count, const T* init = nullptr,
             hipStream_t stream = nullptr) {
    auto view = arena.allocate_aligned(count * sizeof(T), 256);
    if (!view.ok()) return nullptr;
    T* ptr = static_cast<T*>(view.value().data());
    if (init != nullptr) {
        if (hipMemcpyAsync(ptr, init, count * sizeof(T), hipMemcpyHostToDevice, stream) != hipSuccess)
            return nullptr;
    } else {
        if (hipMemsetAsync(ptr, 0, count * sizeof(T), stream) != hipSuccess)
            return nullptr;
    }
    return ptr;
}

std::vector<shelf::bf16_t> make_bf16_vec(std::size_t n, uint32_t seed, float scale) {
    std::vector<shelf::bf16_t> out(n);
    uint32_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float v = (static_cast<float>(static_cast<int32_t>(x >> 16) - 32768) / 32768.0f) * scale;
        out[i] = shelf::bf16_t{f32_to_bf16_bits(v)};
    }
    return out;
}

std::vector<uint16_t> make_suh_vec(std::size_t n, uint32_t seed) {
    std::vector<uint16_t> out(n);
    uint32_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        out[i] = f32_to_f16_bits((x & 1u) ? 1.0f : -1.0f);
    }
    return out;
}

std::vector<uint16_t> make_svh_vec(std::size_t n, uint32_t seed, float scale) {
    std::vector<uint16_t> out(n);
    uint32_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float v = (0.5f + static_cast<float>((x >> 16) % 7u) * 0.125f) * scale;
        out[i] = f32_to_f16_bits(v);
    }
    return out;
}

std::vector<uint16_t> make_trellis_vec(std::size_t count_u16, uint32_t seed) {
    std::vector<uint16_t> out(count_u16);
    uint32_t x = seed;
    for (std::size_t i = 0; i < count_u16; ++i) {
        x = x * 1664525u + 1013904223u;
        out[i] = static_cast<uint16_t>(x >> 16);
    }
    return out;
}

}

extern "C" hipError_t __real_hipLaunchCooperativeKernel(const void*, dim3, dim3, void**, size_t, hipStream_t);
extern "C" hipError_t __wrap_hipLaunchCooperativeKernel(const void* kernel, dim3 grid, dim3 block,
                                                       void** args, size_t shared, hipStream_t stream) {
    if (reject_cooperative) return hipErrorCooperativeLaunchTooLarge;
    return __real_hipLaunchCooperativeKernel(kernel, grid, block, args, shared, stream);
}

void run_ep4_persistent_test(hipStream_t stream) {
    constexpr uint32_t kH = 2560u;
    constexpr uint32_t kI = 640u;
    constexpr uint32_t kEGlobal = 512u;
    constexpr uint32_t kELocal = 128u;
    constexpr uint32_t kTopK = 10u;
    constexpr uint32_t kKa = 4u;
    constexpr uint32_t kRowTile = 16u;
    constexpr uint32_t kGroupCap = kTopK;
    constexpr uint32_t kGroupedRows = kGroupCap * kRowTile;

    auto arena_res = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    check(arena_res.ok(), "ep4 create gpu arena");
    if (!arena_res.ok()) return;
    auto arena = std::move(arena_res.value());

    const std::size_t trellis_u16_gu = static_cast<std::size_t>(kI / 16u) * (kH / 16u) * 16u * kKa;
    const std::size_t trellis_u16_d = static_cast<std::size_t>(kH / 16u) * (kI / 16u) * 16u * kKa;

    auto h_post = make_bf16_vec(kH, 41u, 1.0f);
    auto h_router_w = make_bf16_vec(kEGlobal * kH, 43u, 0.25f);
    auto h_router_w_empty = make_bf16_vec(kEGlobal * kH, 45u, 0.01f);
    for (uint32_t e = 0u; e < 12u; ++e) {
        for (uint32_t c = 0u; c < kH; ++c) {
            const float sgn = bf16_bits_to_f32(h_post[c].data) >= 0.0f ? 1.0f : -1.0f;
            h_router_w_empty[static_cast<std::size_t>(e) * kH + c] =
                shelf::bf16_t{f32_to_bf16_bits(sgn * 0.5f)};
        }
    }
    auto h_scale_w = make_bf16_vec(kH, 47u, 0.2f);
    auto h_sg_tr = make_trellis_vec(trellis_u16_gu, 51u);
    auto h_sg_suh = make_suh_vec(kH, 53u);
    auto h_sg_svh = make_svh_vec(kI, 55u, 0.1f);
    auto h_su_tr = make_trellis_vec(trellis_u16_gu, 57u);
    auto h_su_suh = make_suh_vec(kH, 59u);
    auto h_su_svh = make_svh_vec(kI, 61u, 0.1f);
    auto h_sd_tr = make_trellis_vec(trellis_u16_d, 63u);
    auto h_sd_suh = make_suh_vec(kI, 65u);
    auto h_sd_svh = make_svh_vec(kH, 67u, 0.1f);

    std::vector<uint16_t> h_rg_tr(kELocal * trellis_u16_gu);
    std::vector<uint16_t> h_ru_tr(kELocal * trellis_u16_gu);
    std::vector<uint16_t> h_rd_tr(kELocal * trellis_u16_d);
    std::vector<uint16_t> h_rg_suh(kELocal * kH), h_ru_suh(kELocal * kH), h_rd_suh(kELocal * kI);
    std::vector<uint16_t> h_rg_svh(kELocal * kI), h_ru_svh(kELocal * kI), h_rd_svh(kELocal * kH);
    for (uint32_t e = 0u; e < kELocal; ++e) {
        auto tr1 = make_trellis_vec(trellis_u16_gu, 10000u + e * 3u + 0u);
        auto tr2 = make_trellis_vec(trellis_u16_gu, 10000u + e * 3u + 1u);
        auto tr3 = make_trellis_vec(trellis_u16_d, 10000u + e * 3u + 2u);
        auto sh1 = make_suh_vec(kH, 20000u + e * 3u + 0u);
        auto sh2 = make_suh_vec(kH, 20000u + e * 3u + 1u);
        auto sh3 = make_suh_vec(kI, 20000u + e * 3u + 2u);
        auto sv1 = make_svh_vec(kI, 30000u + e * 3u + 0u, 0.08f);
        auto sv2 = make_svh_vec(kI, 30000u + e * 3u + 1u, 0.08f);
        auto sv3 = make_svh_vec(kH, 30000u + e * 3u + 2u, 0.08f);
        std::memcpy(h_rg_tr.data() + e * trellis_u16_gu, tr1.data(), trellis_u16_gu * 2u);
        std::memcpy(h_ru_tr.data() + e * trellis_u16_gu, tr2.data(), trellis_u16_gu * 2u);
        std::memcpy(h_rd_tr.data() + e * trellis_u16_d, tr3.data(), trellis_u16_d * 2u);
        std::memcpy(h_rg_suh.data() + e * kH, sh1.data(), kH * 2u);
        std::memcpy(h_ru_suh.data() + e * kH, sh2.data(), kH * 2u);
        std::memcpy(h_rd_suh.data() + e * kI, sh3.data(), kI * 2u);
        std::memcpy(h_rg_svh.data() + e * kI, sv1.data(), kI * 2u);
        std::memcpy(h_ru_svh.data() + e * kI, sv2.data(), kI * 2u);
        std::memcpy(h_rd_svh.data() + e * kH, sv3.data(), kH * 2u);
    }

    auto* d_post = alloc_dev(arena, kH, h_post.data(), stream);
    auto* d_out_ref = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);
    auto* d_out_per = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);
    auto* d_router_w = alloc_dev(arena, kEGlobal * kH, h_router_w.data(), stream);
    auto* d_router_w_empty = alloc_dev(arena, kEGlobal * kH, h_router_w_empty.data(), stream);
    auto* d_scale_w = alloc_dev(arena, kH, h_scale_w.data(), stream);
    auto* d_logits = alloc_dev<float>(arena, kEGlobal, nullptr, stream);
    auto* d_shared_logit_f32 = alloc_dev<float>(arena, 1u, nullptr, stream);
    auto* d_shared_weight = alloc_dev<float>(arena, 1u, nullptr, stream);

    auto* d_sg_tr = alloc_dev(arena, trellis_u16_gu, h_sg_tr.data(), stream);
    auto* d_sg_suh = alloc_dev(arena, kH, h_sg_suh.data(), stream);
    auto* d_sg_svh = alloc_dev(arena, kI, h_sg_svh.data(), stream);
    auto* d_su_tr = alloc_dev(arena, trellis_u16_gu, h_su_tr.data(), stream);
    auto* d_su_suh = alloc_dev(arena, kH, h_su_suh.data(), stream);
    auto* d_su_svh = alloc_dev(arena, kI, h_su_svh.data(), stream);
    auto* d_sd_tr = alloc_dev(arena, trellis_u16_d, h_sd_tr.data(), stream);
    auto* d_sd_suh = alloc_dev(arena, kI, h_sd_suh.data(), stream);
    auto* d_sd_svh = alloc_dev(arena, kH, h_sd_svh.data(), stream);

    auto* d_rg_tr = alloc_dev(arena, h_rg_tr.size(), h_rg_tr.data(), stream);
    auto* d_rg_suh = alloc_dev(arena, h_rg_suh.size(), h_rg_suh.data(), stream);
    auto* d_rg_svh = alloc_dev(arena, h_rg_svh.size(), h_rg_svh.data(), stream);
    auto* d_ru_tr = alloc_dev(arena, h_ru_tr.size(), h_ru_tr.data(), stream);
    auto* d_ru_suh = alloc_dev(arena, h_ru_suh.size(), h_ru_suh.data(), stream);
    auto* d_ru_svh = alloc_dev(arena, h_ru_svh.size(), h_ru_svh.data(), stream);
    auto* d_rd_tr = alloc_dev(arena, h_rd_tr.size(), h_rd_tr.data(), stream);
    auto* d_rd_suh = alloc_dev(arena, h_rd_suh.size(), h_rd_suh.data(), stream);
    auto* d_rd_svh = alloc_dev(arena, h_rd_svh.size(), h_rd_svh.data(), stream);

    auto* d_rg_out = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kI, nullptr, stream);
    auto* d_ru_out = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kI, nullptr, stream);
    auto* d_r_act = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kI, nullptr, stream);
    auto* d_rd_out = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kH, nullptr, stream);
    auto* d_sg_out = alloc_dev<shelf::bf16_t>(arena, kI, nullptr, stream);
    auto* d_su_out = alloc_dev<shelf::bf16_t>(arena, kI, nullptr, stream);
    auto* d_s_act = alloc_dev<shelf::bf16_t>(arena, kI, nullptr, stream);
    auto* d_sd_out = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);
    auto* d_xrot = alloc_dev<int8_t>(arena, 8192u, nullptr, stream);
    auto* d_scales = alloc_dev<float>(arena, 256u, nullptr, stream);
    auto* d_yprime = alloc_dev<float>(arena, 65536u, nullptr, stream);

    const rt::MoePlanScratch scratch = rt::MoePlanScratch::make(1u, kELocal, kTopK);
    auto* d_plan = alloc_dev<uint32_t>(arena, scratch.capacity_units, nullptr, stream);
    auto* d_ep4_workspace = alloc_dev<krn::MoePersistentEp4Workspace>(arena, 1u, nullptr, stream);
    auto* d_ctrl = alloc_dev<krn::MoePersistentCtrl>(arena, 1u, nullptr, stream);
    auto* d_err = alloc_dev<uint32_t>(arena, 1u, nullptr, stream);

    int32_t* sel_expert = reinterpret_cast<int32_t*>(d_plan + scratch.sel_expert_offset);
    float* sel_weight = reinterpret_cast<float*>(d_plan + scratch.sel_weight_offset);
    uint32_t* tile_counts = d_plan + scratch.tile_counts_offset;
    uint32_t* expert_row_begin = d_plan + scratch.expert_row_begin_offset;
    uint32_t* tile_base = d_plan + scratch.tile_base_offset;
    uint32_t* expert_group_begin = d_plan + scratch.expert_group_begin_offset;
    uint32_t* group_expert = d_plan + scratch.group_expert_offset;
    uint32_t* group_rows = d_plan + scratch.group_rows_offset;
    uint32_t* group_count = d_plan + scratch.group_count_offset;
    int32_t* row_token = reinterpret_cast<int32_t*>(d_plan + scratch.row_token_offset);
    int32_t* slot_row_of = reinterpret_cast<int32_t*>(d_plan + scratch.slot_row_of_offset);
    uint32_t* hit_slot = d_plan + scratch.hit_slot_offset;
    uint32_t* hit_rows = d_plan + scratch.hit_rows_offset;
    uint32_t* hit_base = d_plan + scratch.hit_base_offset;
    uint32_t* hit_count = d_plan + scratch.hit_count_offset;
    uint32_t* hit_expert_group_begin = d_plan + scratch.hit_expert_group_begin_offset;
    uint32_t* miss_count = d_plan + scratch.miss_count_offset;

    const krn::Bf16GemmConfig bf16_b1{krn::Bf16GemmConfigId::ExactRows, 1u};
    auto make_grouped = [&](const uint16_t* tr, const uint16_t* suh, const uint16_t* svh,
                            const shelf::bf16_t* in, shelf::bf16_t* out, uint32_t rows_n,
                            uint32_t cols_k, const int32_t* rt_ptr) {
        krn::Exl3GroupedArgs a{};
        a.trellis = tr;
        a.suh = suh;
        a.svh = svh;
        a.input = in;
        a.output = out;
        a.out_features = rows_n;
        a.k = cols_k;
        a.input_row_stride = cols_k;
        a.output_row_stride = rows_n;
        a.output_dtype = 0u;
        a.ka = kKa;
        a.half = 0u;
        a.trellis_batch_stride = (rows_n == kI ? trellis_u16_gu : trellis_u16_d) * 2u;
        a.suh_batch_stride = static_cast<uint64_t>(cols_k) * 2u;
        a.svh_batch_stride = static_cast<uint64_t>(rows_n) * 2u;
        a.group_expert = hit_slot;
        a.group_rows = hit_rows;
        a.group_count = hit_count;
        a.expert_group_begin = expert_group_begin;
        a.row_token = rt_ptr;
        a.group_row_base = hit_base;
        a.group_capacity = kGroupCap;
        return a;
    };

    auto run_ref = [&](const shelf::bf16_t* rw_ptr, uint32_t expert_begin, bool has_shared,
                       shelf::bf16_t* out_ptr) {
        check(krn::launch_gemm_bf16(bf16_b1, rw_ptr, d_post, d_logits,
                                    krn::Bf16GemmOutputDType::F32, 1u, kEGlobal, kH, kH, kEGlobal,
                                    stream) == hipSuccess,
              "ep4 ref router");
        check(krn::launch_moe_one_row_router_plan(
                  d_logits, kEGlobal, sel_expert, sel_weight, tile_counts, expert_row_begin,
                  tile_base, expert_group_begin, group_expert, group_rows, group_count, row_token,
                  slot_row_of, hit_slot, hit_rows, hit_base, hit_count, hit_expert_group_begin,
                  miss_count, kEGlobal, kTopK, expert_begin, kELocal, kGroupCap, d_err, stream) ==
                  hipSuccess,
              "ep4 ref plan");
        check(krn::launch_gemm_exl3_int8_grouped(
                  make_grouped(d_rg_tr, d_rg_suh, d_rg_svh, d_post, d_rg_out, kI, kH, row_token),
                  stream) == hipSuccess,
              "ep4 ref gate");
        check(krn::launch_gemm_exl3_int8_grouped(
                  make_grouped(d_ru_tr, d_ru_suh, d_ru_svh, d_post, d_ru_out, kI, kH, row_token),
                  stream) == hipSuccess,
              "ep4 ref up");
        check(krn::launch_swiglu_bf16(d_rg_out, kI, d_ru_out, kI, d_r_act, kI, kGroupedRows, kI,
                                      stream, false) == hipSuccess,
              "ep4 ref swiglu");
        check(krn::launch_gemm_exl3_int8_grouped(
                  make_grouped(d_rd_tr, d_rd_suh, d_rd_svh, d_r_act, d_rd_out, kH, kI, nullptr),
                  stream) == hipSuccess,
              "ep4 ref down");
        if (has_shared) {
            check(krn::launch_gemm_bf16(bf16_b1, d_scale_w, d_post, d_shared_logit_f32,
                                        krn::Bf16GemmOutputDType::F32, 1u, 1u, kH, kH, 1u,
                                        stream) == hipSuccess,
                  "ep4 ref shared scale");
            check(krn::launch_sigmoid_f32(d_shared_logit_f32, 1u, d_shared_weight, 1u, 1u, 1u,
                                          stream) == hipSuccess,
                  "ep4 ref shared sigmoid");
            check(krn::launch_exl3_mul24_rotate_quantize(d_post, kH, d_sg_suh, d_xrot, d_scales, 1u,
                                                         kH, kH, 80u, stream) == hipSuccess,
                  "ep4 ref sg rot");
            check(krn::launch_exl3_mul24_gemm(d_xrot, d_scales, kH, 80u, d_sg_tr, kKa, d_yprime, 1u,
                                              kI, kH, 2u, stream) == hipSuccess,
                  "ep4 ref sg gemm");
            check(krn::launch_exl3_mul24_rotate_out(d_yprime, d_sg_svh, d_sg_out,
                                                    krn::Exl3OutputDType::BF16, 1u, kI, kI, 2u,
                                                    stream) == hipSuccess,
                  "ep4 ref sg out");
            check(krn::launch_exl3_mul24_rotate_quantize(d_post, kH, d_su_suh, d_xrot, d_scales, 1u,
                                                         kH, kH, 80u, stream) == hipSuccess,
                  "ep4 ref su rot");
            check(krn::launch_exl3_mul24_gemm(d_xrot, d_scales, kH, 80u, d_su_tr, kKa, d_yprime, 1u,
                                              kI, kH, 2u, stream) == hipSuccess,
                  "ep4 ref su gemm");
            check(krn::launch_exl3_mul24_rotate_out(d_yprime, d_su_svh, d_su_out,
                                                    krn::Exl3OutputDType::BF16, 1u, kI, kI, 2u,
                                                    stream) == hipSuccess,
                  "ep4 ref su out");
            check(krn::launch_swiglu_bf16(d_sg_out, kI, d_su_out, kI, d_s_act, kI, 1u, kI, stream,
                                          false) == hipSuccess,
                  "ep4 ref sswiglu");
            check(krn::launch_exl3_mul24_rotate_quantize(d_s_act, kI, d_sd_suh, d_xrot, d_scales,
                                                         1u, kI, kI, 32u, stream) == hipSuccess,
                  "ep4 ref sd rot");
            check(krn::launch_exl3_mul24_gemm(d_xrot, d_scales, kI, 32u, d_sd_tr, kKa, d_yprime, 1u,
                                              kH, kI, 1u, stream) == hipSuccess,
                  "ep4 ref sd gemm");
            check(krn::launch_exl3_mul24_rotate_out(d_yprime, d_sd_svh, d_sd_out,
                                                    krn::Exl3OutputDType::BF16, 1u, kH, kH, 1u,
                                                    stream) == hipSuccess,
                  "ep4 ref sd out");
        }
        check(krn::launch_moe_combine(out_ptr, d_rd_out, sel_weight, slot_row_of,
                                      has_shared ? d_sd_out : nullptr,
                                      has_shared ? d_shared_weight : nullptr, 1u, kTopK, kH, kH, kH,
                                      1u, true, stream, false) == hipSuccess,
              "ep4 ref combine");
    };

    struct Ep4Case {
        const char* name;
        const shelf::bf16_t* rw;
        uint32_t expert_begin;
        bool has_shared;
    };
    const Ep4Case cases[4] = {
        {"ep4_noshared", d_router_w, 128u, false},
        {"ep4_shared", d_router_w, 256u, true},
        {"ep4_empty_noshared", d_router_w_empty, 256u, false},
        {"ep4_empty_shared", d_router_w_empty, 256u, true},
    };

    for (const auto& c : cases) {
        run_ref(c.rw, c.expert_begin, c.has_shared, d_out_ref);
        krn::MoePersistentEp4B1Args pargs{};
        pargs.post_norm = d_post;
        pargs.combine_output = d_out_per;
        pargs.router_weight = c.rw;
        pargs.shared_scale_weight = c.has_shared ? d_scale_w : nullptr;
        pargs.routed_gate_trellis = reinterpret_cast<const uint8_t*>(d_rg_tr);
        pargs.routed_gate_suh = reinterpret_cast<const uint8_t*>(d_rg_suh);
        pargs.routed_gate_svh = reinterpret_cast<const uint8_t*>(d_rg_svh);
        pargs.routed_gate_trellis_stride = trellis_u16_gu * 2u;
        pargs.routed_gate_suh_stride = kH * 2u;
        pargs.routed_gate_svh_stride = kI * 2u;
        pargs.routed_up_trellis = reinterpret_cast<const uint8_t*>(d_ru_tr);
        pargs.routed_up_suh = reinterpret_cast<const uint8_t*>(d_ru_suh);
        pargs.routed_up_svh = reinterpret_cast<const uint8_t*>(d_ru_svh);
        pargs.routed_up_trellis_stride = trellis_u16_gu * 2u;
        pargs.routed_up_suh_stride = kH * 2u;
        pargs.routed_up_svh_stride = kI * 2u;
        pargs.routed_down_trellis = reinterpret_cast<const uint8_t*>(d_rd_tr);
        pargs.routed_down_suh = reinterpret_cast<const uint8_t*>(d_rd_suh);
        pargs.routed_down_svh = reinterpret_cast<const uint8_t*>(d_rd_svh);
        pargs.routed_down_trellis_stride = trellis_u16_d * 2u;
        pargs.routed_down_suh_stride = kI * 2u;
        pargs.routed_down_svh_stride = kH * 2u;
        if (c.has_shared) {
            pargs.shared_gate_trellis = reinterpret_cast<const uint32_t*>(d_sg_tr);
            pargs.shared_gate_suh = d_sg_suh;
            pargs.shared_gate_svh = d_sg_svh;
            pargs.shared_up_trellis = reinterpret_cast<const uint32_t*>(d_su_tr);
            pargs.shared_up_suh = d_su_suh;
            pargs.shared_up_svh = d_su_svh;
            pargs.shared_down_trellis = reinterpret_cast<const uint32_t*>(d_sd_tr);
            pargs.shared_down_suh = d_sd_suh;
            pargs.shared_down_svh = d_sd_svh;
        }
        pargs.expert_begin = c.expert_begin;
        pargs.has_shared = c.has_shared ? 1u : 0u;
        pargs.shared_nmajor = 1u;
        pargs.shared_logit_bf16 = 0u;
        pargs.shared_gate_up_splits = 2u;
        pargs.swiglu_bf16_intermediate = 0u;
        pargs.error_word = d_err;
        pargs.ctrl = d_ctrl;
        pargs.workspace = d_ep4_workspace;

        bool launched = false;
        check(krn::try_launch_moe_b1_persistent_ep4_m1(pargs, stream, launched) == hipSuccess &&
                  launched,
              c.name);
        check(hipStreamSynchronize(stream) == hipSuccess, "ep4 persistent sync");

        std::vector<uint16_t> h_ref(kH), h_per(kH);
        check(hipMemcpy(h_ref.data(), d_out_ref, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess,
              "ep4 copy ref");
        check(hipMemcpy(h_per.data(), d_out_per, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess,
              "ep4 copy per");
        uint32_t bit_diff = 0u;
        float max_abs = 0.0f;
        for (uint32_t i = 0u; i < kH; ++i) {
            if (h_ref[i] != h_per[i]) ++bit_diff;
            max_abs = std::fmax(max_abs, std::fabs(bf16_bits_to_f32(h_ref[i]) - bf16_bits_to_f32(h_per[i])));
        }
        std::printf("EP4 %s: bit_diff=%u/%u max_abs=%.6g\n", c.name, bit_diff, kH, max_abs);
        check(max_abs <= 0.02f, c.name);

        if (c.has_shared && c.rw == d_router_w) {
            hipGraph_t graph = nullptr;
            check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess,
                  "ep4 begin capture");
            check(krn::launch_moe_b1_persistent_ep4_m1(pargs, stream) == hipSuccess,
                  "ep4 capture launch");
            check(hipStreamEndCapture(stream, &graph) == hipSuccess && graph != nullptr,
                  "ep4 end capture");
            hipGraphExec_t exec = nullptr;
            check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess &&
                      exec != nullptr,
                  "ep4 graph instantiate");
            (void)hipGraphDestroy(graph);
            std::vector<uint16_t> h_cur(kH);
            for (int rep = 0; rep < 16; ++rep) {
                check(hipMemsetAsync(d_out_per, 0, kH * 2u, stream) == hipSuccess, "ep4 clear");
                check(hipGraphLaunch(exec, stream) == hipSuccess, "ep4 graph launch");
                check(hipStreamSynchronize(stream) == hipSuccess, "ep4 graph sync");
                check(hipMemcpy(h_cur.data(), d_out_per, kH * 2u, hipMemcpyDeviceToHost) ==
                          hipSuccess,
                      "ep4 copy graph");
                check(h_cur == h_per, "ep4 graph replay deterministic");
            }
            (void)hipGraphExecDestroy(exec);
        }
    }
}

int main() {
    std::printf("=== moe persistent M1 parity & HIP graph replay test ===\n");
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    check(krn::moe_b1_persistent_m1_supported(), "R9700 supports 64-CTA resident persistent M1");

    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kI = 512u;
    constexpr uint32_t kE = 256u;
    constexpr uint32_t kTopK = 8u;
    constexpr uint32_t kKa = 4u;
    constexpr uint32_t kRowTile = 16u;
    constexpr uint32_t kGroupCap = 8u;
    constexpr uint32_t kGroupedRows = kGroupCap * kRowTile;

    auto arena_res = shelf::gpu::GpuArena::create(0, 2ull * 1024ull * 1024ull * 1024ull);
    if (!arena_res.ok()) {
        std::printf("FAIL: arena create\n");
        return 1;
    }
    shelf::gpu::GpuArena arena = arena_res.release();

    const uint64_t trellis_u16_gu = (kH / 16u) * (kI / 16u) * 16u * kKa;
    const uint64_t trellis_u16_d = (kI / 16u) * (kH / 16u) * 16u * kKa;

    auto h_post = make_bf16_vec(kH, 101u, 1.0f);
    auto h_res = make_bf16_vec(kH, 202u, 0.5f);
    auto h_router_w = make_bf16_vec(kE * kH, 303u, 0.05f);
    auto h_scale_w = make_bf16_vec(kH, 404u, 0.05f);

    auto h_sg_tr = make_trellis_vec(trellis_u16_gu, 501u);
    auto h_sg_suh = make_suh_vec(kH, 502u);
    auto h_sg_svh = make_svh_vec(kI, 503u, 0.02f);
    auto h_su_tr = make_trellis_vec(trellis_u16_gu, 601u);
    auto h_su_suh = make_suh_vec(kH, 602u);
    auto h_su_svh = make_svh_vec(kI, 603u, 0.02f);
    auto h_sd_tr = make_trellis_vec(trellis_u16_d, 701u);
    auto h_sd_suh = make_suh_vec(kI, 702u);
    auto h_sd_svh = make_svh_vec(kH, 703u, 0.02f);

    std::vector<uint16_t> h_rg_tr(kE * trellis_u16_gu);
    std::vector<uint16_t> h_rg_suh(kE * kH);
    std::vector<uint16_t> h_rg_svh(kE * kI);
    std::vector<uint16_t> h_ru_tr(kE * trellis_u16_gu);
    std::vector<uint16_t> h_ru_suh(kE * kH);
    std::vector<uint16_t> h_ru_svh(kE * kI);
    std::vector<uint16_t> h_rd_tr(kE * trellis_u16_d);
    std::vector<uint16_t> h_rd_suh(kE * kI);
    std::vector<uint16_t> h_rd_svh(kE * kH);
    for (uint32_t e = 0; e < kE; ++e) {
        auto tr1 = make_trellis_vec(trellis_u16_gu, 1000u + e * 3u);
        auto tr2 = make_trellis_vec(trellis_u16_gu, 2000u + e * 3u);
        auto tr3 = make_trellis_vec(trellis_u16_d, 3000u + e * 3u);
        auto sh1 = make_suh_vec(kH, 4000u + e);
        auto sh2 = make_suh_vec(kH, 5000u + e);
        auto sh3 = make_suh_vec(kI, 6000u + e);
        auto sv1 = make_svh_vec(kI, 7000u + e, 0.02f);
        auto sv2 = make_svh_vec(kI, 8000u + e, 0.02f);
        auto sv3 = make_svh_vec(kH, 9000u + e, 0.02f);
        std::memcpy(h_rg_tr.data() + e * trellis_u16_gu, tr1.data(), trellis_u16_gu * 2u);
        std::memcpy(h_ru_tr.data() + e * trellis_u16_gu, tr2.data(), trellis_u16_gu * 2u);
        std::memcpy(h_rd_tr.data() + e * trellis_u16_d, tr3.data(), trellis_u16_d * 2u);
        std::memcpy(h_rg_suh.data() + e * kH, sh1.data(), kH * 2u);
        std::memcpy(h_ru_suh.data() + e * kH, sh2.data(), kH * 2u);
        std::memcpy(h_rd_suh.data() + e * kI, sh3.data(), kI * 2u);
        std::memcpy(h_rg_svh.data() + e * kI, sv1.data(), kI * 2u);
        std::memcpy(h_ru_svh.data() + e * kI, sv2.data(), kI * 2u);
        std::memcpy(h_rd_svh.data() + e * kH, sv3.data(), kH * 2u);
    }

    auto* d_post = alloc_dev(arena, kH, h_post.data(), stream);
    auto* d_res = alloc_dev(arena, kH, h_res.data(), stream);
    auto* d_out_ref = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);
    auto* d_out_ref2 = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);
    auto* d_out_per = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);
    auto* d_out_l2 = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);
    auto* d_router_w = alloc_dev(arena, kE * kH, h_router_w.data(), stream);
    auto* d_scale_w = alloc_dev(arena, kH, h_scale_w.data(), stream);
    auto* d_logits = alloc_dev<float>(arena, kE, nullptr, stream);
    auto* d_shared_logit_bf16 = alloc_dev<shelf::bf16_t>(arena, 1u, nullptr, stream);
    auto* d_shared_weight = alloc_dev<float>(arena, 1u, nullptr, stream);
    auto* d_ffn_out = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);

    auto* d_sg_tr = alloc_dev(arena, trellis_u16_gu, h_sg_tr.data(), stream);
    auto* d_sg_suh = alloc_dev(arena, kH, h_sg_suh.data(), stream);
    auto* d_sg_svh = alloc_dev(arena, kI, h_sg_svh.data(), stream);
    auto* d_su_tr = alloc_dev(arena, trellis_u16_gu, h_su_tr.data(), stream);
    auto* d_su_suh = alloc_dev(arena, kH, h_su_suh.data(), stream);
    auto* d_su_svh = alloc_dev(arena, kI, h_su_svh.data(), stream);
    auto* d_sd_tr = alloc_dev(arena, trellis_u16_d, h_sd_tr.data(), stream);
    auto* d_sd_suh = alloc_dev(arena, kI, h_sd_suh.data(), stream);
    auto* d_sd_svh = alloc_dev(arena, kH, h_sd_svh.data(), stream);

    auto* d_rg_tr = alloc_dev(arena, h_rg_tr.size(), h_rg_tr.data(), stream);
    auto* d_rg_suh = alloc_dev(arena, h_rg_suh.size(), h_rg_suh.data(), stream);
    auto* d_rg_svh = alloc_dev(arena, h_rg_svh.size(), h_rg_svh.data(), stream);
    auto* d_ru_tr = alloc_dev(arena, h_ru_tr.size(), h_ru_tr.data(), stream);
    auto* d_ru_suh = alloc_dev(arena, h_ru_suh.size(), h_ru_suh.data(), stream);
    auto* d_ru_svh = alloc_dev(arena, h_ru_svh.size(), h_ru_svh.data(), stream);
    auto* d_rd_tr = alloc_dev(arena, h_rd_tr.size(), h_rd_tr.data(), stream);
    auto* d_rd_suh = alloc_dev(arena, h_rd_suh.size(), h_rd_suh.data(), stream);
    auto* d_rd_svh = alloc_dev(arena, h_rd_svh.size(), h_rd_svh.data(), stream);

    auto* d_rg_out = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kI, nullptr, stream);
    auto* d_ru_out = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kI, nullptr, stream);
    auto* d_r_act = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kI, nullptr, stream);
    auto* d_rd_out = alloc_dev<shelf::bf16_t>(arena, kGroupedRows * kH, nullptr, stream);
    auto* d_sg_out = alloc_dev<shelf::bf16_t>(arena, kI, nullptr, stream);
    auto* d_su_out = alloc_dev<shelf::bf16_t>(arena, kI, nullptr, stream);
    auto* d_s_act = alloc_dev<shelf::bf16_t>(arena, kI, nullptr, stream);
    auto* d_sd_out = alloc_dev<shelf::bf16_t>(arena, kH, nullptr, stream);

    auto* d_xrot = alloc_dev<int8_t>(arena, 8192u, nullptr, stream);
    auto* d_scales = alloc_dev<float>(arena, 256u, nullptr, stream);
    auto* d_yprime = alloc_dev<float>(arena, 65536u, nullptr, stream);

    const rt::MoePlanScratch scratch = rt::MoePlanScratch::make(1u, kE, kTopK);
    auto* d_plan = alloc_dev<uint32_t>(arena, scratch.capacity_units, nullptr, stream);
    auto* d_ctrl = alloc_dev<krn::MoePersistentCtrl>(arena, 1u, nullptr, stream);
    auto* d_err = alloc_dev<uint32_t>(arena, 1u, nullptr, stream);

    int32_t* sel_expert = reinterpret_cast<int32_t*>(d_plan + scratch.sel_expert_offset);
    float* sel_weight = reinterpret_cast<float*>(d_plan + scratch.sel_weight_offset);
    uint32_t* tile_counts = d_plan + scratch.tile_counts_offset;
    uint32_t* expert_row_begin = d_plan + scratch.expert_row_begin_offset;
    uint32_t* tile_base = d_plan + scratch.tile_base_offset;
    uint32_t* expert_group_begin = d_plan + scratch.expert_group_begin_offset;
    uint32_t* group_expert = d_plan + scratch.group_expert_offset;
    uint32_t* group_rows = d_plan + scratch.group_rows_offset;
    uint32_t* group_count = d_plan + scratch.group_count_offset;
    int32_t* row_token = reinterpret_cast<int32_t*>(d_plan + scratch.row_token_offset);
    int32_t* slot_row_of = reinterpret_cast<int32_t*>(d_plan + scratch.slot_row_of_offset);
    uint32_t* hit_slot = d_plan + scratch.hit_slot_offset;
    uint32_t* hit_rows = d_plan + scratch.hit_rows_offset;
    uint32_t* hit_base = d_plan + scratch.hit_base_offset;
    uint32_t* hit_count = d_plan + scratch.hit_count_offset;
    uint32_t* hit_expert_group_begin = d_plan + scratch.hit_expert_group_begin_offset;
    uint32_t* miss_count = d_plan + scratch.miss_count_offset;

    const krn::Bf16GemmConfig bf16_b1{krn::Bf16GemmConfigId::ExactRows, 1u};
    auto make_grouped = [&](const uint16_t* tr, const uint16_t* suh, const uint16_t* svh,
                            const shelf::bf16_t* in, shelf::bf16_t* out, uint32_t rows_n,
                            uint32_t cols_k, const int32_t* rt_ptr) {
        krn::Exl3GroupedArgs a{};
        a.trellis = tr;
        a.suh = suh;
        a.svh = svh;
        a.input = in;
        a.output = out;
        a.out_features = rows_n;
        a.k = cols_k;
        a.input_row_stride = cols_k;
        a.output_row_stride = rows_n;
        a.output_dtype = 0u;
        a.ka = kKa;
        a.half = 0u;
        a.trellis_batch_stride = (rows_n == kI ? trellis_u16_gu : trellis_u16_d) * 2u;
        a.suh_batch_stride = static_cast<uint64_t>(cols_k) * 2u;
        a.svh_batch_stride = static_cast<uint64_t>(rows_n) * 2u;
        a.group_expert = hit_slot;
        a.group_rows = hit_rows;
        a.group_count = hit_count;
        a.expert_group_begin = expert_group_begin;
        a.row_token = rt_ptr;
        a.group_row_base = hit_base;
        a.group_capacity = kGroupCap;
        return a;
    };
    auto run_ref_layer = [&](const shelf::bf16_t* in_post, const shelf::bf16_t* in_res,
                             shelf::bf16_t* out_layer) {
        check(krn::launch_gemm_bf16(bf16_b1, d_router_w, in_post, d_logits,
                                    krn::Bf16GemmOutputDType::F32, 1u, kE, kH, kH, kE, stream) == hipSuccess,
              "ref router");
        check(krn::launch_gemm_bf16(bf16_b1, d_scale_w, in_post, d_shared_logit_bf16,
                                    krn::Bf16GemmOutputDType::BF16, 1u, 1u, kH, kH, 1u, stream) == hipSuccess,
              "ref shared scale");
        check(krn::launch_sigmoid_bf16_f32(d_shared_logit_bf16, 1u, d_shared_weight, 1u, 1u, 1u,
                                           stream) == hipSuccess,
              "ref shared sigmoid");
        check(krn::launch_moe_one_row_router_plan(
                  d_logits, kE, sel_expert, sel_weight, tile_counts, expert_row_begin, tile_base,
                  expert_group_begin, group_expert, group_rows, group_count, row_token, slot_row_of,
                  hit_slot, hit_rows, hit_base, hit_count, hit_expert_group_begin, miss_count,
                  kE, kTopK, 0u, kE, kGroupCap, d_err, stream) == hipSuccess,
              "ref router plan");
        check(krn::launch_gemm_exl3_int8_grouped(
                  make_grouped(d_rg_tr, d_rg_suh, d_rg_svh, in_post, d_rg_out, kI, kH, row_token),
                  stream) == hipSuccess,
              "ref routed gate");
        check(krn::launch_gemm_exl3_int8_grouped(
                  make_grouped(d_ru_tr, d_ru_suh, d_ru_svh, in_post, d_ru_out, kI, kH, row_token),
                  stream) == hipSuccess,
              "ref routed up");
        check(krn::launch_swiglu_bf16(d_rg_out, kI, d_ru_out, kI, d_r_act, kI, kGroupedRows, kI,
                                      stream, false) == hipSuccess,
              "ref routed swiglu");
        check(krn::launch_gemm_exl3_int8_grouped(
                  make_grouped(d_rd_tr, d_rd_suh, d_rd_svh, d_r_act, d_rd_out, kH, kI, nullptr),
                  stream) == hipSuccess,
              "ref routed down");
        krn::PlamoExl3ProjectionGroup sgu{};
        sgu.input = in_post;
        sgu.rows = 1u;
        sgu.k = kH;
        sgu.input_stride = kH;
        sgu.scale_stride_bytes = 64u;
        sgu.count = 2u;
        sgu.p[0] = {d_sg_tr, d_sg_suh, d_sg_svh, d_xrot, d_scales, d_yprime, d_sg_out, kI, 2u, kI};
        sgu.p[1] = {d_su_tr, d_su_suh, d_su_svh, d_xrot + 2048, d_scales + 32, d_yprime + 2048,
                    d_su_out, kI, 2u, kI};
        check(krn::launch_plamo_exl3_projection(sgu, kKa, stream, nullptr, false, false) == hipSuccess,
              "ref shared gate/up");
        check(krn::launch_swiglu_bf16(d_sg_out, kI, d_su_out, kI, d_s_act, kI, 1u, kI, stream,
                                      false) == hipSuccess,
              "ref shared swiglu");
        check(krn::launch_exl3_mul24_rotate_quantize(d_s_act, kI, d_sd_suh, d_xrot, d_scales, 1u, kI,
                                                     kI, 16u, stream) == hipSuccess,
              "ref shared down rotate");
        check(krn::launch_exl3_mul24_gemm(d_xrot, d_scales, kI, 16u, d_sd_tr, kKa, d_yprime, 1u, kH,
                                          kI, 1u, stream) == hipSuccess,
              "ref shared down gemm");
        check(krn::launch_exl3_mul24_rotate_out(d_yprime, d_sd_svh, d_sd_out,
                                                krn::Exl3OutputDType::BF16, 1u, kH, kH, 1u,
                                                stream) == hipSuccess,
              "ref shared down out");
        check(krn::launch_moe_combine(d_ffn_out, d_rd_out, sel_weight, slot_row_of, d_sd_out,
                                      d_shared_weight, 1u, kTopK, kH, kH, kH, 1u, true, stream,
                                      false) == hipSuccess,
              "ref combine");
        check(krn::launch_residual_add_bf16(d_ffn_out, kH, in_res, kH, out_layer, kH, 1u, kH,
                                            stream) == hipSuccess,
              "ref residual add");
    };
    run_ref_layer(d_post, d_res, d_out_ref);
    run_ref_layer(d_out_ref, d_out_ref, d_out_ref2);
    check(hipStreamSynchronize(stream) == hipSuccess, "ref sync");

    krn::MoePersistentB1Args pargs{};
    pargs.post_norm = d_post;
    pargs.attention_residual = d_res;
    pargs.layer_output = d_out_per;
    pargs.router_weight = d_router_w;
    pargs.shared_scale_weight = d_scale_w;
    pargs.routed_gate_trellis = reinterpret_cast<const uint8_t*>(d_rg_tr);
    pargs.routed_gate_suh = reinterpret_cast<const uint8_t*>(d_rg_suh);
    pargs.routed_gate_svh = reinterpret_cast<const uint8_t*>(d_rg_svh);
    pargs.routed_gate_trellis_stride = trellis_u16_gu * 2u;
    pargs.routed_gate_suh_stride = kH * 2u;
    pargs.routed_gate_svh_stride = kI * 2u;
    pargs.routed_up_trellis = reinterpret_cast<const uint8_t*>(d_ru_tr);
    pargs.routed_up_suh = reinterpret_cast<const uint8_t*>(d_ru_suh);
    pargs.routed_up_svh = reinterpret_cast<const uint8_t*>(d_ru_svh);
    pargs.routed_up_trellis_stride = trellis_u16_gu * 2u;
    pargs.routed_up_suh_stride = kH * 2u;
    pargs.routed_up_svh_stride = kI * 2u;
    pargs.routed_down_trellis = reinterpret_cast<const uint8_t*>(d_rd_tr);
    pargs.routed_down_suh = reinterpret_cast<const uint8_t*>(d_rd_suh);
    pargs.routed_down_svh = reinterpret_cast<const uint8_t*>(d_rd_svh);
    pargs.routed_down_trellis_stride = trellis_u16_d * 2u;
    pargs.routed_down_suh_stride = kI * 2u;
    pargs.routed_down_svh_stride = kH * 2u;
    pargs.shared_gate_trellis = reinterpret_cast<const uint32_t*>(d_sg_tr);
    pargs.shared_gate_suh = d_sg_suh;
    pargs.shared_gate_svh = d_sg_svh;
    pargs.shared_up_trellis = reinterpret_cast<const uint32_t*>(d_su_tr);
    pargs.shared_up_suh = d_su_suh;
    pargs.shared_up_svh = d_su_svh;
    pargs.shared_down_trellis = reinterpret_cast<const uint32_t*>(d_sd_tr);
    pargs.shared_down_suh = d_sd_suh;
    pargs.shared_down_svh = d_sd_svh;
    pargs.gate_rows = d_rg_out;
    pargs.up_rows = d_ru_out;
    pargs.expert_out = d_rd_out;
    pargs.shared_gate_out = d_sg_out;
    pargs.shared_up_out = d_su_out;
    pargs.shared_out = d_sd_out;
    pargs.gate_row_stride = kI;
    pargs.up_row_stride = kI;
    pargs.expert_out_stride = kH;
    pargs.sel_expert = sel_expert;
    pargs.sel_weight = sel_weight;
    pargs.tile_counts = tile_counts;
    pargs.expert_row_begin = expert_row_begin;
    pargs.tile_base = tile_base;
    pargs.expert_group_begin = expert_group_begin;
    pargs.group_expert = group_expert;
    pargs.group_rows = group_rows;
    pargs.group_count = group_count;
    pargs.row_token = row_token;
    pargs.slot_row_of = slot_row_of;
    pargs.hit_slot = hit_slot;
    pargs.hit_rows = hit_rows;
    pargs.hit_base = hit_base;
    pargs.hit_count = hit_count;
    pargs.hit_expert_group_begin = hit_expert_group_begin;
    pargs.miss_count = miss_count;
    pargs.group_capacity = kGroupCap;
    pargs.shared_logit_bf16 = 1u;
    pargs.shared_gate_up_splits = 2u;
    pargs.error_word = d_err;
    pargs.ctrl = d_ctrl;

    check(hipMemsetAsync(d_rg_out, 0x5A, kGroupedRows * kI * 2u, stream) == hipSuccess, "poison rg");
    check(hipMemsetAsync(d_ru_out, 0x5A, kGroupedRows * kI * 2u, stream) == hipSuccess, "poison ru");
    check(hipMemsetAsync(d_rd_out, 0x5A, kGroupedRows * kH * 2u, stream) == hipSuccess, "poison rd");
    bool launched = true;
    reject_cooperative = true;
    check(krn::try_launch_moe_b1_persistent_m1(pargs, stream, launched) == hipSuccess && !launched,
          "cooperative rejection selects split kernels");
    if (!launched) run_ref_layer(d_post, d_res, d_out_per);
    check(hipStreamSynchronize(stream) == hipSuccess, "split fallback completes");
    std::vector<uint16_t> fallback(kH);
    check(hipMemcpy(fallback.data(), d_out_per, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess, "copy fallback");
    reject_cooperative = false;
    check(krn::try_launch_moe_b1_persistent_m1(pargs, stream, launched) == hipSuccess && launched,
          "persistent single");
    check(hipStreamSynchronize(stream) == hipSuccess, "persistent sync");

    std::vector<uint16_t> h_ref(kH), h_ref2(kH), h_per(kH);
    check(hipMemcpy(h_ref.data(), d_out_ref, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess, "copy ref");
    check(hipMemcpy(h_ref2.data(), d_out_ref2, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess, "copy ref2");
    check(hipMemcpy(h_per.data(), d_out_per, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess, "copy per");

    check(fallback == h_ref, "split fallback matches reference");
    uint32_t bit_diff = 0u;
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < kH; ++i) {
        if (h_ref[i] != h_per[i]) ++bit_diff;
        const float d = std::fabs(bf16_bits_to_f32(h_ref[i]) - bf16_bits_to_f32(h_per[i]));
        if (d > max_abs) max_abs = d;
        check(std::isfinite(bf16_bits_to_f32(h_per[i])), "persistent output finite");
    }
    std::printf("Single-layer parity vs ref: bit_diff=%u/%u max_abs=%.6g\n", bit_diff, kH, max_abs);
    check(bit_diff == 0u, "persistent M1 matches unfused reference bit-for-bit");

    krn::MoePersistentB1Args pargs2 = pargs;
    pargs2.post_norm = d_out_per;
    pargs2.attention_residual = d_out_per;
    pargs2.layer_output = d_out_l2;

    hipGraph_t graph = nullptr;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess, "begin capture");
    check(krn::launch_moe_b1_persistent_m1(pargs, stream) == hipSuccess, "capture layer1");
    check(krn::launch_moe_b1_persistent_m1(pargs2, stream) == hipSuccess, "capture layer2");
    check(hipStreamEndCapture(stream, &graph) == hipSuccess && graph != nullptr, "end capture");
    hipGraphExec_t exec = nullptr;
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess && exec != nullptr,
          "graph instantiate");
    (void)hipGraphDestroy(graph);

    std::vector<uint16_t> h_l2_first(kH), h_l2_cur(kH), h_l1_cur(kH);
    for (int rep = 0; rep < 20; ++rep) {
        check(hipMemsetAsync(d_out_per, 0, kH * 2u, stream) == hipSuccess, "clear l1");
        check(hipMemsetAsync(d_out_l2, 0, kH * 2u, stream) == hipSuccess, "clear l2");
        check(hipGraphLaunch(exec, stream) == hipSuccess, "graph launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "graph sync");
        check(hipMemcpy(h_l1_cur.data(), d_out_per, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess, "copy l1");
        check(hipMemcpy(h_l2_cur.data(), d_out_l2, kH * 2u, hipMemcpyDeviceToHost) == hipSuccess, "copy l2");
        check(h_l1_cur == h_ref, "graph replay layer1 matches reference");
        check(h_l2_cur == h_ref2, "graph replay layer2 matches reference");
        if (rep == 0)
            h_l2_first = h_l2_cur;
        else
            check(h_l2_cur == h_l2_first, "graph replay layer2 deterministic across >=16 replays");
    }
    (void)hipGraphExecDestroy(exec);
    run_ep4_persistent_test(stream);
    (void)hipStreamDestroy(stream);
    std::printf("%s: %d failures\n", failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
