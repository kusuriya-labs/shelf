#include <shelf/kernels/fused/kv_append_sr_kv.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/sr_kv_tables.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

using namespace detail::sr_kv;

#define SR_KV_X8(A, b) A[b+0],A[b+1],A[b+2],A[b+3],A[b+4],A[b+5],A[b+6],A[b+7]
#define SR_KV_X16(A, b) SR_KV_X8(A, b+0), SR_KV_X8(A, b+8)
#define SR_KV_X32(A, b) SR_KV_X16(A, b+0), SR_KV_X16(A, b+16)
#define SR_KV_X64(A, b) SR_KV_X32(A, b+0), SR_KV_X32(A, b+32)
#define SR_KV_X128(A, b) SR_KV_X64(A, b+0), SR_KV_X64(A, b+64)
#define SR_KV_X256(A, b) SR_KV_X128(A, b+0), SR_KV_X128(A, b+128)
#define SR_KV_X512(A, b) SR_KV_X256(A, b+0), SR_KV_X256(A, b+256)
#define SR_KV_X1024(A, b) SR_KV_X512(A, b+0), SR_KV_X512(A, b+512)
#define SR_KV_X2304(A) SR_KV_X1024(A, 0), SR_KV_X1024(A, 1024), SR_KV_X256(A, 2048)

__device__ __constant__ float c_td_k3_indep5[256] = { SR_KV_X256(kTdF32_k3_indep5, 0) };
__device__ __constant__ float c_td_k3_ov424[512] = { SR_KV_X512(kTdF32_k3_ov424, 0) };
__device__ __constant__ float c_td_k4_indep5[256] = { SR_KV_X256(kTdF32_k4_indep5, 0) };
__device__ __constant__ float c_td_k4_ov424[512] = { SR_KV_X512(kTdF32_k4_ov424, 0) };
__device__ __constant__ float c_td_v3_indep5[256] = { SR_KV_X256(kTdF32_v3_indep5, 0) };
__device__ __constant__ float c_td_v3_ov424[512] = { SR_KV_X512(kTdF32_v3_ov424, 0) };
__device__ __constant__ float c_td_v4_indep5[256] = { SR_KV_X256(kTdF32_v4_indep5, 0) };
__device__ __constant__ float c_td_v4_ov424[512] = { SR_KV_X512(kTdF32_v4_ov424, 0) };

__device__ __constant__ float c_tb_k3_indep5[16] = { SR_KV_X16(kTbF32_k3_indep5, 0) };
__device__ __constant__ float c_tb_k3_ov424[16] = { SR_KV_X16(kTbF32_k3_ov424, 0) };
__device__ __constant__ float c_tb_k4_indep5[64] = { SR_KV_X64(kTbF32_k4_indep5, 0) };
__device__ __constant__ float c_tb_k4_ov424[64] = { SR_KV_X64(kTbF32_k4_ov424, 0) };
__device__ __constant__ float c_tb_v3_indep5[16] = { SR_KV_X16(kTbF32_v3_indep5, 0) };
__device__ __constant__ float c_tb_v3_ov424[16] = { SR_KV_X16(kTbF32_v3_ov424, 0) };
__device__ __constant__ float c_tb_v4_indep5[64] = { SR_KV_X64(kTbF32_v4_indep5, 0) };
__device__ __constant__ float c_tb_v4_ov424[64] = { SR_KV_X64(kTbF32_v4_ov424, 0) };

__device__ __constant__ uint8_t c_lut_k3_indep5[1024] = { SR_KV_X1024(kLutJ1_k3_indep5, 0) };
__device__ __constant__ uint8_t c_lut_k3_ov424[1024] = { SR_KV_X1024(kLutJ1_k3_ov424, 0) };
__device__ __constant__ uint8_t c_lut_k4_indep5[2304] = { SR_KV_X2304(kLutJ1_k4_indep5) };
__device__ __constant__ uint8_t c_lut_k4_ov424[2304] = { SR_KV_X2304(kLutJ1_k4_ov424) };
__device__ __constant__ uint8_t c_lut_v3_indep5[1024] = { SR_KV_X1024(kLutJ1_v3_indep5, 0) };
__device__ __constant__ uint8_t c_lut_v3_ov424[1024] = { SR_KV_X1024(kLutJ1_v3_ov424, 0) };
__device__ __constant__ uint8_t c_lut_v4_indep5[2304] = { SR_KV_X2304(kLutJ1_v4_indep5) };
__device__ __constant__ uint8_t c_lut_v4_ov424[2304] = { SR_KV_X2304(kLutJ1_v4_ov424) };

__device__ __constant__ uint8_t c_nbr_k4_indep5[64] = { SR_KV_X64(kNbr2_k4_indep5, 0) };
__device__ __constant__ uint8_t c_nbr_k4_ov424[64] = { SR_KV_X64(kNbr2_k4_ov424, 0) };
__device__ __constant__ uint8_t c_nbr_v4_indep5[64] = { SR_KV_X64(kNbr2_v4_indep5, 0) };
__device__ __constant__ uint8_t c_nbr_v4_ov424[64] = { SR_KV_X64(kNbr2_v4_ov424, 0) };

#undef SR_KV_X2304
#undef SR_KV_X1024
#undef SR_KV_X512
#undef SR_KV_X256
#undef SR_KV_X128
#undef SR_KV_X64
#undef SR_KV_X32
#undef SR_KV_X16
#undef SR_KV_X8

__device__ __forceinline__ float clamp_bf16_val(bf16_t raw) {
    if ((raw.data & 0x7F80u) == 0x7F80u) return 0.0f;
    const float v = __bfloat162float(__ushort_as_bfloat16(raw.data));
    return fminf(65504.0f, fmaxf(-65504.0f, v));
}

template <uint32_t kN>
__device__ __forceinline__ float lds_wht(float* s, uint32_t tid, float val) {
    for (uint32_t half = 1u; half < kN; half <<= 1u) {
        s[tid] = val;
        __syncthreads();
        const float other = s[tid ^ half];
        __syncthreads();
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
    return val * (kN == 128u ? detail::rotg4::kInvSqrt128 : detail::rotg4::kInvSqrt256);
}

template <uint32_t kN>
__device__ __forceinline__ float lds_median(float* s, uint32_t tid, float val) {
    s[tid] = val;
    __syncthreads();
    for (uint32_t size = 2u; size <= kN; size <<= 1u) {
        const bool asc = ((tid & size) == 0u);
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const uint32_t ixj = tid ^ stride;
            const float a = s[tid];
            const float b = s[ixj];
            __syncthreads();
            if (ixj > tid) {
                const bool swap = asc ? (a > b) : (a < b);
                if (swap) {
                    s[tid] = b;
                    s[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
    return 0.5f * (s[(kN >> 1u) - 1u] + s[kN >> 1u]);
}

template <uint32_t kHeadDim>
__global__ __launch_bounds__(kHeadDim)
void sr_kv_online_stats_kernel(
    KvAppendCommonArgs common,
    SrKvAppendDeviceView view) {
    __shared__ float s_buf[kHeadDim];
    __shared__ double s_var[kHeadDim];
    __shared__ uint32_t s_cnt[kHeadDim];
    __shared__ uint32_t s_min[kHeadDim];

    const uint32_t kv_head = static_cast<uint32_t>(blockIdx.x);
    const uint32_t seq_slot = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);

    if (seq_slot >= common.max_sequences || kv_head >= common.kv_heads) return;
    if (view.page_sink_ids == nullptr || view.stats_pool == nullptr ||
        view.stats_state == nullptr || view.sink_slots == 0u) return;

    const uint32_t page0 =
        common.block_tables[static_cast<uint64_t>(seq_slot) * common.block_table_stride];
    if (page0 >= common.num_pages) return;
    const uint32_t sid = view.page_sink_ids[page0];
    if (sid >= view.sink_slots) return;

    const uint64_t state_idx =
        (static_cast<uint64_t>(sid) * common.num_attention_layers + common.layer) *
            common.kv_heads +
        kv_head;
    if (view.stats_state[state_idx] != 0u) return;

    uint32_t local_cnt = 0u;
    uint32_t local_min = 0xFFFFFFFFu;
    for (uint32_t r = d; r < common.rows; r += kHeadDim) {
        if (common.row_sequence_slots[r] == seq_slot) {
            const uint32_t p = common.row_positions[r];
            if (p < local_min) local_min = p;
            if (p >= view.format.sink_tokens) ++local_cnt;
        }
    }
    s_cnt[d] = local_cnt;
    s_min[d] = local_min;
    __syncthreads();

    for (uint32_t stride = kHeadDim >> 1u; stride > 0u; stride >>= 1u) {
        if (d < stride) {
            s_cnt[d] += s_cnt[d + stride];
            if (s_min[d + stride] < s_min[d]) s_min[d] = s_min[d + stride];
        }
        __syncthreads();
    }

    const uint32_t n_ge16 = s_cnt[0];
    if (n_ge16 == 0u) return;
    const uint32_t min_pos = s_min[0];

    double sk = 0.0, sk2 = 0.0, sv = 0.0, sv2 = 0.0;
    float sk_b = 0.0f, sk2_b = 0.0f, sv_b = 0.0f, sv2_b = 0.0f;
    uint32_t n_tot = 0u;
    uint32_t b_cnt = 0u;
    for (uint32_t r = 0u; r < common.rows; ++r) {
        if (common.row_sequence_slots[r] == seq_slot &&
            common.row_positions[r] >= view.format.sink_tokens) {
            const float kv = clamp_bf16_val(
                common.k_input[static_cast<uint64_t>(r) * common.k_row_stride +
                               static_cast<uint64_t>(kv_head) * kHeadDim + d]);
            const float vv = clamp_bf16_val(
                common.v_input[static_cast<uint64_t>(r) * common.v_row_stride +
                               static_cast<uint64_t>(kv_head) * kHeadDim + d]);
            sk_b += kv;
            sk2_b = fmaf(kv, kv, sk2_b);
            sv_b += vv;
            sv2_b = fmaf(vv, vv, sv2_b);
            ++n_tot;
            ++b_cnt;
            if (b_cnt == 64u) {
                sk += static_cast<double>(sk_b);
                sk2 += static_cast<double>(sk2_b);
                sv += static_cast<double>(sv_b);
                sv2 += static_cast<double>(sv2_b);
                sk_b = 0.0f;
                sk2_b = 0.0f;
                sv_b = 0.0f;
                sv2_b = 0.0f;
                b_cnt = 0u;
            }
        }
    }
    if (b_cnt > 0u) {
        sk += static_cast<double>(sk_b);
        sk2 += static_cast<double>(sk2_b);
        sv += static_cast<double>(sv_b);
        sv2 += static_cast<double>(sv2_b);
    }

    const uint64_t sink_elems_tok = static_cast<uint64_t>(common.kv_heads) * kHeadDim;
    const uint64_t sink_elems_slot =
        static_cast<uint64_t>(view.sink_slot_tokens) * sink_elems_tok;
    const uint64_t sink_elems_layer =
        static_cast<uint64_t>(view.sink_slots) * sink_elems_slot;
    const uint64_t sink_slot_base =
        static_cast<uint64_t>(common.layer) * sink_elems_layer +
        static_cast<uint64_t>(sid) * sink_elems_slot;

    const uint32_t existing_sink =
        (min_pos < view.sink_slot_tokens) ? min_pos : view.sink_slot_tokens;

    if (n_ge16 < 16u && existing_sink > 1u &&
        view.k_sink_pool != nullptr && view.v_sink_pool != nullptr) {
        for (uint32_t t = 1u; t < existing_sink; ++t) {
            const uint64_t off = sink_slot_base +
                static_cast<uint64_t>(t) * sink_elems_tok +
                static_cast<uint64_t>(kv_head) * kHeadDim + d;
            const float kr = __half2float(__ushort_as_half(view.k_sink_pool[off]));
            const float vr = __half2float(__ushort_as_half(view.v_sink_pool[off]));
            const float kv = lds_wht<kHeadDim>(s_buf, d, kr) *
                             detail::rotg4::sign_of(d, detail::rotg4::kSaltKQ);
            const float vv = lds_wht<kHeadDim>(s_buf, d, vr) *
                             detail::rotg4::sign_of(d, detail::rotg4::kSaltVO);
            sk += static_cast<double>(kv);
            sk2 += static_cast<double>(kv) * static_cast<double>(kv);
            sv += static_cast<double>(vv);
            sv2 += static_cast<double>(vv) * static_cast<double>(vv);
            ++n_tot;
        }
    }

    const double inv_n = 1.0 / static_cast<double>(n_tot);
    const double mu_k = sk * inv_n;
    const double var_k = fmax(0.0, sk2 * inv_n - mu_k * mu_k);
    const double mu_v = sv * inv_n;
    const double var_v = fmax(0.0, sv2 * inv_n - mu_v * mu_v);

    s_var[d] = var_k;
    __syncthreads();

    const uint32_t rot = (view.rotary_dim <= kHeadDim ? view.rotary_dim : kHeadDim) & ~1u;
    const uint32_t rot_half = rot >> 1u;
    float sig_k = 0.0f;
    if (d < rot) {
        const uint32_t partner = (d < rot_half) ? (d + rot_half) : (d - rot_half);
        sig_k = static_cast<float>(sqrt(0.5 * (s_var[d] + s_var[partner])));
    } else {
        sig_k = static_cast<float>(sqrt(var_k));
    }
    const float sig_v = static_cast<float>(sqrt(var_v));

    const float med_k = fmaxf(lds_median<kHeadDim>(s_buf, d, sig_k), 1e-4f);
    const float floor_k = fmaxf(0.05f * med_k, 1e-4f);
    const float med_v = fmaxf(lds_median<kHeadDim>(s_buf, d, sig_v), 1e-4f);
    const float floor_v = fmaxf(0.05f * med_v, 1e-4f);

    const float w_d = fminf(1.0f, static_cast<float>(n_tot) / 64.0f);
    const float w_mu = fminf(1.0f, static_cast<float>(n_tot) / 16.0f);

    const float dk_raw = sqrtf(fmaxf(sig_k, floor_k) / med_k);
    const float dk = fminf(65504.0f, fmaxf(1e-4f, 1.0f + w_d * (dk_raw - 1.0f)));
    const float mu_k_eff = w_mu * static_cast<float>(mu_k);
    const float u_k = detail::rotg4::sign_of(d, detail::rotg4::kSaltKQ) / dk;

    const float dv_raw = sqrtf(fmaxf(sig_v, floor_v) / med_v);
    const float dv = fminf(65504.0f, fmaxf(1e-4f, 1.0f + w_d * (dv_raw - 1.0f)));
    const float mu_v_eff = w_mu * static_cast<float>(mu_v);
    const float u_v = detail::rotg4::sign_of(d, detail::rotg4::kSaltVO) / dv;

    const uint64_t stat_base =
        ((static_cast<uint64_t>(sid) * common.num_attention_layers + common.layer) *
             common.kv_heads +
         kv_head) *
        (4u * kHeadDim);
    view.stats_pool[stat_base + 0u * kHeadDim + d] = mu_k_eff;
    view.stats_pool[stat_base + 1u * kHeadDim + d] = u_k;
    view.stats_pool[stat_base + 2u * kHeadDim + d] = mu_v_eff;
    view.stats_pool[stat_base + 3u * kHeadDim + d] = u_v;

    if (existing_sink > 0u && view.k_sink_pool != nullptr && view.v_sink_pool != nullptr) {
        for (uint32_t t = 0u; t < existing_sink; ++t) {
            const uint64_t off = sink_slot_base +
                static_cast<uint64_t>(t) * sink_elems_tok +
                static_cast<uint64_t>(kv_head) * kHeadDim + d;
            const float kr = __half2float(__ushort_as_half(view.k_sink_pool[off]));
            const float raw_k = lds_wht<kHeadDim>(s_buf, d, kr) *
                                detail::rotg4::sign_of(d, detail::rotg4::kSaltKQ);
            const float nk = fminf(65504.0f, fmaxf(-65504.0f,
                                                   lds_wht<kHeadDim>(s_buf, d, (raw_k - mu_k_eff) * u_k)));
            view.k_sink_pool[off] = __half_as_ushort(__float2half(nk));

            const float vr = __half2float(__ushort_as_half(view.v_sink_pool[off]));
            const float raw_v = lds_wht<kHeadDim>(s_buf, d, vr) *
                                detail::rotg4::sign_of(d, detail::rotg4::kSaltVO);
            const float nv = fminf(65504.0f, fmaxf(-65504.0f,
                                                   lds_wht<kHeadDim>(s_buf, d, (raw_v - mu_v_eff) * u_v)));
            view.v_sink_pool[off] = __half_as_ushort(__float2half(nv));
        }
    }

    __syncthreads();
    if (d == 0u) {
        view.stats_state[state_idx] = 1u;
    }
}

__device__ __forceinline__ void atomic_update_hi2(
    uint32_t* ptr, uint32_t tok_in_page, uint32_t hi2) {
    const uint32_t shift = 2u * tok_in_page;
    const uint32_t mask = ~(3u << shift);
    const uint32_t ins = (hi2 & 3u) << shift;
    uint32_t old = *ptr;
    while (true) {
        const uint32_t nw = (old & mask) | ins;
        if (nw == old) break;
        const uint32_t prev = atomicCAS(ptr, old, nw);
        if (prev == old) break;
        old = prev;
    }
}

template <uint32_t kBits, bool kIsV, SrKVSeedMode kMode>
struct SrKvEncTraits;

template <> struct SrKvEncTraits<3u, false, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kBase = 8u;
    static constexpr uint32_t kLutG = 32u;
    static constexpr float kCMult = kMeta_k3_indep5.c_base;
    static constexpr float kMaxRec = static_cast<float>(kMeta_k3_indep5.max_rec_int);
    static constexpr float kInvStep = kMeta_k3_indep5.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_k3_indep5; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_k3_indep5; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_k3_indep5; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return nullptr; }
};

template <> struct SrKvEncTraits<3u, false, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kBase = 8u;
    static constexpr uint32_t kLutG = 32u;
    static constexpr float kCMult = kMeta_k3_ov424.c_base;
    static constexpr float kMaxRec = static_cast<float>(kMeta_k3_ov424.max_rec_int);
    static constexpr float kInvStep = kMeta_k3_ov424.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_k3_ov424; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_k3_ov424; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_k3_ov424; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return nullptr; }
};

template <> struct SrKvEncTraits<4u, false, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kBase = 32u;
    static constexpr uint32_t kLutG = 48u;
    static constexpr float kCMult = kMeta_k4_indep5.c_base;
    static constexpr float kMaxRec = static_cast<float>(kMeta_k4_indep5.max_rec_int);
    static constexpr float kInvStep = kMeta_k4_indep5.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_k4_indep5; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_k4_indep5; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_k4_indep5; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return c_nbr_k4_indep5; }
};

template <> struct SrKvEncTraits<4u, false, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kBase = 32u;
    static constexpr uint32_t kLutG = 48u;
    static constexpr float kCMult = kMeta_k4_ov424.c_base;
    static constexpr float kMaxRec = static_cast<float>(kMeta_k4_ov424.max_rec_int);
    static constexpr float kInvStep = kMeta_k4_ov424.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_k4_ov424; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_k4_ov424; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_k4_ov424; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return c_nbr_k4_ov424; }
};

template <> struct SrKvEncTraits<3u, true, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kBase = 8u;
    static constexpr uint32_t kLutG = 32u;
    static constexpr float kCMult = 1.0f;
    static constexpr float kMaxRec = kMeta_v3_indep5.max_rec;
    static constexpr float kInvStep = kMeta_v3_indep5.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_v3_indep5; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_v3_indep5; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_v3_indep5; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return nullptr; }
};

template <> struct SrKvEncTraits<3u, true, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kBase = 8u;
    static constexpr uint32_t kLutG = 32u;
    static constexpr float kCMult = 1.0f;
    static constexpr float kMaxRec = kMeta_v3_ov424.max_rec;
    static constexpr float kInvStep = kMeta_v3_ov424.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_v3_ov424; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_v3_ov424; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_v3_ov424; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return nullptr; }
};

template <> struct SrKvEncTraits<4u, true, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kBase = 32u;
    static constexpr uint32_t kLutG = 48u;
    static constexpr float kCMult = 1.0f;
    static constexpr float kMaxRec = kMeta_v4_indep5.max_rec;
    static constexpr float kInvStep = kMeta_v4_indep5.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_v4_indep5; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_v4_indep5; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_v4_indep5; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return c_nbr_v4_indep5; }
};

template <> struct SrKvEncTraits<4u, true, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kBase = 32u;
    static constexpr uint32_t kLutG = 48u;
    static constexpr float kCMult = 1.0f;
    static constexpr float kMaxRec = kMeta_v4_ov424.max_rec;
    static constexpr float kInvStep = kMeta_v4_ov424.inv_step;
    static __device__ __forceinline__ const float* td_const() { return c_td_v4_ov424; }
    static __device__ __forceinline__ const float* tb_const() { return c_tb_v4_ov424; }
    static __device__ __forceinline__ const uint8_t* lut_const() { return c_lut_v4_ov424; }
    static __device__ __forceinline__ const uint8_t* nbr_const() { return c_nbr_v4_ov424; }
};

template <uint32_t kHeadDim, uint32_t kBits, bool kIsV, SrKVSeedMode kMode>
__global__ __launch_bounds__(128)
void kv_append_sr_kv_plane_kernel(
    KvAppendCommonArgs common,
    SrKvAppendDeviceView view) {
    using Tr = SrKvEncTraits<kBits, kIsV, kMode>;
    constexpr uint32_t kLutSize = Tr::kLutG * Tr::kLutG;
    constexpr uint32_t kElemsPerLane = kHeadDim / 32u;
    constexpr uint32_t kD32 = kHeadDim / 32u;
    constexpr uint32_t kSubBlocks = kD32 * 2u;
    constexpr uint32_t kSalt = kIsV ? detail::rotg4::kSaltVO : detail::rotg4::kSaltKQ;
    constexpr uint32_t kPlaneBytes = sr_kv_plane_page_bytes(kBits, kHeadDim);
    constexpr uint32_t kSeedHi2Base = (kBits == 3u) ? (kD32 * 192u) : (kD32 * 256u);
    constexpr uint32_t kSvecBase = (kBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);

    __shared__ uint8_t s_j1[kLutSize];
    __shared__ float s_tb[Tr::kBase * 2u];
    __shared__ __half2 s_tb_h2[Tr::kBase];
    __shared__ uint8_t s_hi2[kSubBlocks][16];
    __shared__ uint32_t s_full_page;
    __shared__ uint32_t s_page_id;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row_base = static_cast<uint32_t>(blockIdx.x) * 16u;
    const uint32_t kv_head = static_cast<uint32_t>(blockIdx.y);
    if (row_base >= common.rows || kv_head >= common.kv_heads) return;

    const uint8_t* g_lut = Tr::lut_const();
    for (uint32_t i = tid; i < kLutSize; i += 128u) {
        s_j1[i] = g_lut[i];
    }
    const float* g_tb = Tr::tb_const();
    for (uint32_t i = tid; i < Tr::kBase * 2u; i += 128u) {
        s_tb[i] = g_tb[i];
    }
    constexpr float kH2Scale = kIsV ? 1.0f : (1.0f / 64.0f);
    if (tid < Tr::kBase) {
        s_tb_h2[tid] = __floats2half2_rn(g_tb[tid * 2u] * kH2Scale, g_tb[tid * 2u + 1u] * kH2Scale);
    }
    if (tid == 0u) {
        uint32_t ok = (row_base + 16u <= common.rows) ? 1u : 0u;
        uint32_t pg_id = common.num_pages;
        if (ok != 0u) {
            const uint32_t sl0 = common.row_sequence_slots[row_base];
            const uint32_t p0 = common.row_positions[row_base];
            if (sl0 >= common.max_sequences || (p0 & 15u) != 0u ||
                (p0 >> 4u) >= common.block_table_stride) {
                ok = 0u;
            } else {
                pg_id = common.block_tables
                    [static_cast<uint64_t>(sl0) * common.block_table_stride + (p0 >> 4u)];
                if (pg_id >= common.num_pages) {
                    ok = 0u;
                } else {
                    for (uint32_t t = 1u; t < 16u; ++t) {
                        if (common.row_sequence_slots[row_base + t] != sl0 ||
                            common.row_positions[row_base + t] != p0 + t) {
                            ok = 0u;
                            break;
                        }
                    }
                }
            }
        }
        s_full_page = ok;
        s_page_id = pg_id;
    }
    __syncthreads();

    const bool full_page = (s_full_page != 0u);
    const float* c_td = Tr::td_const();
    const uint8_t* c_nbr = Tr::nbr_const();

    auto lut_err8_h2 = [&](const float y8[8], uint32_t s) -> float {
        const float* td = c_td + s * 8u;
        __half2 err2 = __float2half2_rn(0.0f);
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float ax = fabsf(y8[2u * p] - td[2u * p]);
            const float ay = fabsf(y8[2u * p + 1u] - td[2u * p + 1u]);
            int gx = static_cast<int>(ax * Tr::kInvStep);
            int gy = static_cast<int>(ay * Tr::kInvStep);
            gx = gx < 0 ? 0 : (gx >= static_cast<int>(Tr::kLutG) ? static_cast<int>(Tr::kLutG) - 1 : gx);
            gy = gy < 0 ? 0 : (gy >= static_cast<int>(Tr::kLutG) ? static_cast<int>(Tr::kLutG) - 1 : gy);
            const uint32_t j =
                static_cast<uint32_t>(s_j1[static_cast<uint32_t>(gy) * Tr::kLutG + static_cast<uint32_t>(gx)]);
            const __half2 a2 = __floats2half2_rn(ax * kH2Scale, ay * kH2Scale);
            const __half2 d2 = __hsub2(a2, s_tb_h2[j]);
            err2 = __hfma2(d2, d2, err2);
        }
        const float2 ef = __half22float2(err2);
        return ef.x + ef.y;
    };

    auto confirm_pair = [&](float y0, float y1, float t0, float t1) -> uint32_t {
        const float rx = y0 - t0;
        const float ry = y1 - t1;
        const float ax = fabsf(rx);
        const float ay = fabsf(ry);
        uint32_t best_j = 0u;
        if constexpr (kBits == 3u) {
            float best_d2 = 1e30f;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float dx = ax - s_tb[j * 2u];
                const float dy = ay - s_tb[j * 2u + 1u];
                const float d2 = fmaf(dx, dx, dy * dy);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                }
            }
        } else {
            int gx = static_cast<int>(ax * Tr::kInvStep);
            int gy = static_cast<int>(ay * Tr::kInvStep);
            gx = gx < 0 ? 0 : (gx >= static_cast<int>(Tr::kLutG) ? static_cast<int>(Tr::kLutG) - 1 : gx);
            gy = gy < 0 ? 0 : (gy >= static_cast<int>(Tr::kLutG) ? static_cast<int>(Tr::kLutG) - 1 : gy);
            const uint32_t j0 =
                static_cast<uint32_t>(s_j1[static_cast<uint32_t>(gy) * Tr::kLutG + static_cast<uint32_t>(gx)]);
            const uint32_t cands[3] = {j0, c_nbr[j0 * 2u], c_nbr[j0 * 2u + 1u]};
            float best_d2 = 1e30f;
#pragma unroll
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                const uint32_t j = cands[ci];
                const float dx = ax - s_tb[j * 2u];
                const float dy = ay - s_tb[j * 2u + 1u];
                const float d2 = fmaf(dx, dx, dy * dy);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                }
            }
        }
        constexpr uint32_t kSgnShift = (kBits == 3u) ? 3u : 5u;
        const uint32_t sgn0 = (rx < 0.0f) ? 1u : 0u;
        const uint32_t sgn1 = (ry < 0.0f) ? 1u : 0u;
        return best_j | (sgn0 << kSgnShift) | (sgn1 << (kSgnShift + 1u));
    };

    for (uint32_t tok_step = 0u; tok_step < 4u; ++tok_step) {
        const uint32_t local_t = tok_step * 4u + wave;
        const uint32_t row = row_base + local_t;
        if (row >= common.rows) continue;

        const uint32_t slot = common.row_sequence_slots[row];
        if (slot >= common.max_sequences) continue;
        const uint32_t pos = common.row_positions[row];
        const uint32_t page_idx = pos >> 4u;
        if (page_idx >= common.block_table_stride) continue;
        const uint32_t* bt =
            common.block_tables + static_cast<uint64_t>(slot) * common.block_table_stride;
        const uint32_t page = full_page ? s_page_id : bt[page_idx];
        if (page >= common.num_pages) continue;
        const uint32_t tok_in_page = pos & 15u;

        const uint32_t page0 = bt[0];
        const uint32_t sid0 =
            (page0 < common.num_pages && view.page_sink_ids != nullptr)
                ? view.page_sink_ids[page0]
                : 0xFFFFFFFFu;
        const bool use_stats =
            sid0 < view.sink_slots && view.stats_pool != nullptr && view.stats_state != nullptr &&
            view.stats_state[(static_cast<uint64_t>(sid0) * common.num_attention_layers + common.layer) *
                                 common.kv_heads +
                             kv_head] != 0u;

        const float* stat_mu = nullptr;
        const float* stat_u = nullptr;
        if (use_stats) {
            const uint64_t sbase =
                ((static_cast<uint64_t>(sid0) * common.num_attention_layers + common.layer) *
                     common.kv_heads +
                 kv_head) *
                (4u * kHeadDim);
            stat_mu = view.stats_pool + sbase + (kIsV ? 2u : 0u) * kHeadDim;
            stat_u = view.stats_pool + sbase + (kIsV ? 3u : 1u) * kHeadDim;
        }

        const bf16_t* src_row = kIsV
            ? (common.v_input + static_cast<uint64_t>(row) * common.v_row_stride)
            : (common.k_input + static_cast<uint64_t>(row) * common.k_row_stride);
        const bf16_t* src_vec =
            src_row + static_cast<uint64_t>(kv_head) * kHeadDim + lane * kElemsPerLane;

        float x[kElemsPerLane];
#pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
            const uint32_t dim = lane * kElemsPerLane + j;
            const float val = clamp_bf16_val(src_vec[j]);
            x[j] = use_stats ? ((val - stat_mu[dim]) * stat_u[dim])
                             : (val * detail::rotg4::sign_of(dim, kSalt));
        }

        if constexpr (kHeadDim == 256u) {
            detail::rotg4::wht32_warp(x, lane);
        } else {
            detail::rotg4::wht128_warp(x, lane);
        }

#pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
            x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
        }

        if (pos < view.format.sink_tokens && view.page_sink_ids != nullptr &&
            view.sink_slots > 0u && tok_in_page < view.sink_slot_tokens) {
            const uint32_t sid = view.page_sink_ids[page];
            if (sid < view.sink_slots) {
                uint16_t* sink_base = kIsV ? view.v_sink_pool : view.k_sink_pool;
                if (sink_base != nullptr) {
                    const uint64_t sink_elems_tok =
                        static_cast<uint64_t>(common.kv_heads) * kHeadDim;
                    const uint64_t sink_elems_slot =
                        static_cast<uint64_t>(view.sink_slot_tokens) * sink_elems_tok;
                    const uint64_t sink_elems_layer =
                        static_cast<uint64_t>(view.sink_slots) * sink_elems_slot;
                    uint16_t* dst = sink_base +
                        static_cast<uint64_t>(common.layer) * sink_elems_layer +
                        static_cast<uint64_t>(sid) * sink_elems_slot +
                        static_cast<uint64_t>(tok_in_page) * sink_elems_tok +
                        static_cast<uint64_t>(kv_head) * kHeadDim + lane * kElemsPerLane;
                    uint16_t hbuf[kElemsPerLane];
#pragma unroll
                    for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                        hbuf[j] = __half_as_ushort(__float2half(x[j]));
                    }
                    __builtin_memcpy(dst, hbuf, sizeof(hbuf));
                }
            }
        }

        uint8_t* plane_page = (kIsV ? view.v_pool : view.k_pool) +
            ((static_cast<uint64_t>(common.layer) * common.num_pages + page) * common.kv_heads +
             kv_head) *
                kPlaneBytes;

        float sq = 0.0f;
        float amax = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
            sq = fmaf(x[j], x[j], sq);
            amax = fmaxf(amax, fabsf(x[j]));
        }
        sq += __shfl_xor(sq, 1, 32);
        sq += __shfl_xor(sq, 2, 32);
        sq += __shfl_xor(sq, 4, 32);
        sq += __shfl_xor(sq, 8, 32);
        sq += __shfl_xor(sq, 16, 32);
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));

        if (amax == 0.0f) {
            if (lane == 0u) {
                *reinterpret_cast<uint16_t*>(plane_page + kSvecBase + tok_in_page * 2u) = 0u;
            }
            if (lane < kSubBlocks) {
                const uint32_t blk_idx = lane * 16u + tok_in_page;
                if constexpr (kBits == 3u) {
                    reinterpret_cast<uint32_t*>(plane_page)[blk_idx] = 0u;
                    reinterpret_cast<uint16_t*>(plane_page + kD32 * 128u)[blk_idx] = 0u;
                } else {
                    reinterpret_cast<uint2*>(plane_page)[blk_idx] = make_uint2(0u, 0u);
                }
                if (full_page) {
                    s_hi2[lane][tok_in_page] = 0u;
                } else {
                    atomic_update_hi2(
                        reinterpret_cast<uint32_t*>(plane_page + kSeedHi2Base) + lane,
                        tok_in_page, 0u);
                }
            }
            continue;
        }

        const float rms = sqrtf(sq * (1.0f / static_cast<float>(kHeadDim)));
        const float s_raw = fminf(65504.0f, fmaxf(1e-7f, fmaxf(rms * Tr::kCMult, amax / Tr::kMaxRec)));
        const __half s_h = __float2half(s_raw);
        const float s_vec = __half2float(s_h);
        const float inv_s = 1.0f / s_vec;
        if (lane == 0u) {
            *reinterpret_cast<uint16_t*>(plane_page + kSvecBase + tok_in_page * 2u) =
                __half_as_ushort(s_h);
        }

#pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
            x[j] *= inv_s;
        }

        constexpr uint32_t kBatches = kSubBlocks / 4u;
        for (uint32_t batch = 0u; batch < kBatches; ++batch) {
            uint32_t wsA0 = 0u, wsB0 = 0u, snA0 = 0u, snB0 = 0u, hi2_0 = 0u;
            uint32_t wsA1 = 0u, wsB1 = 0u, snA1 = 0u, snB1 = 0u, hi2_1 = 0u;
            uint32_t wsA2 = 0u, wsB2 = 0u, snA2 = 0u, snB2 = 0u, hi2_2 = 0u;
            uint32_t wsA3 = 0u, wsB3 = 0u, snA3 = 0u, snB3 = 0u, hi2_3 = 0u;

            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t sb = batch * 4u + g;
                const uint32_t d32 = sb >> 1u;
                const uint32_t sub = sb & 1u;
                float yA[8], yB[8];
                if constexpr (kHeadDim == 256u) {
                    const int laneA = static_cast<int>(d32 * 4u + sub);
                    const int laneB = static_cast<int>(d32 * 4u + 2u + sub);
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        yA[i] = __shfl(x[i], laneA, 32);
                        yB[i] = __shfl(x[i], laneB, 32);
                    }
                } else {
                    const int laneA0 = static_cast<int>(d32 * 8u + sub * 2u);
                    const int laneA1 = laneA0 + 1;
                    const int laneB0 = static_cast<int>(d32 * 8u + 4u + sub * 2u);
                    const int laneB1 = laneB0 + 1;
#pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        yA[i] = __shfl(x[i], laneA0, 32);
                        yA[4u + i] = __shfl(x[i], laneA1, 32);
                        yB[i] = __shfl(x[i], laneB0, 32);
                        yB[4u + i] = __shfl(x[i], laneB1, 32);
                    }
                }

                uint32_t win_sA = 0u, win_sB = 0u, snA = 0u, snB = 0u, hi2 = 0u;
                if constexpr (kMode == SrKVSeedMode::Indep5) {
                    float eA = lut_err8_h2(yA, lane);
                    uint32_t iA = lane;
                    float eB = lut_err8_h2(yB, lane);
                    uint32_t iB = lane;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float oA = __shfl_xor(eA, off, 32);
                        const uint32_t oiA = __shfl_xor(iA, off, 32);
                        if (oA < eA || (oA == eA && oiA < iA)) { eA = oA; iA = oiA; }
                        const float oB = __shfl_xor(eB, off, 32);
                        const uint32_t oiB = __shfl_xor(iB, off, 32);
                        if (oB < eB || (oB == eB && oiB < iB)) { eB = oB; iB = oiB; }
                    }
                    win_sA = iA;
                    win_sB = iB;
                    snA = win_sA & 15u;
                    snB = win_sB & 15u;
                    hi2 = ((win_sA >> 4u) & 1u) | (((win_sB >> 4u) & 1u) << 1u);
                } else {
                    const uint32_t s0 = lane;
                    const uint32_t s1 = lane + 32u;
                    float eA0 = lut_err8_h2(yA, s0);
                    uint32_t aA0 = s0;
                    float eA1 = lut_err8_h2(yA, s1);
                    uint32_t aA1 = s1;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        const float o0 = __shfl_xor(eA0, off, 32);
                        const uint32_t oa0 = __shfl_xor(aA0, off, 32);
                        if (o0 < eA0 || (o0 == eA0 && oa0 < aA0)) { eA0 = o0; aA0 = oa0; }
                        const float o1 = __shfl_xor(eA1, off, 32);
                        const uint32_t oa1 = __shfl_xor(aA1, off, 32);
                        if (o1 < eA1 || (o1 == eA1 && oa1 < aA1)) { eA1 = o1; aA1 = oa1; }
                    }
                    const float mA0 = __shfl(eA0, 0, 32);
                    const uint32_t argA0 = __shfl(aA0, 0, 32);
                    const float mA1 = __shfl(eA0, 16, 32);
                    const uint32_t argA1 = __shfl(aA0, 16, 32);
                    const float mA2 = __shfl(eA1, 0, 32);
                    const uint32_t argA2 = __shfl(aA1, 0, 32);
                    const float mA3 = __shfl(eA1, 16, 32);
                    const uint32_t argA3 = __shfl(aA1, 16, 32);

                    const float eB0 = lut_err8_h2(yB, s0);
                    const float eB1 = lut_err8_h2(yB, s1);
                    float eB = (eB1 < eB0) ? eB1 : eB0;
                    uint32_t aB = (eB1 < eB0) ? s1 : s0;
#pragma unroll
                    for (int off = 16; off >= 4; off >>= 1) {
                        const float oB = __shfl_xor(eB, off, 32);
                        const uint32_t oaB = __shfl_xor(aB, off, 32);
                        if (oB < eB || (oB == eB && oaB < aB)) { eB = oB; aB = oaB; }
                    }
                    const float tot0 = mA0 + __shfl(eB, 0, 32);
                    const float tot1 = mA1 + __shfl(eB, 1, 32);
                    const float tot2 = mA2 + __shfl(eB, 2, 32);
                    const float tot3 = mA3 + __shfl(eB, 3, 32);
                    float best_tot = tot0;
                    uint32_t best_g = 0u;
                    win_sA = argA0;
                    if (tot1 < best_tot) { best_tot = tot1; best_g = 1u; win_sA = argA1; }
                    if (tot2 < best_tot) { best_tot = tot2; best_g = 2u; win_sA = argA2; }
                    if (tot3 < best_tot) { best_tot = tot3; best_g = 3u; win_sA = argA3; }
                    win_sB = __shfl(aB, static_cast<int>(best_g), 32);
                    snA = win_sA & 15u;
                    snB = win_sB & 15u;
                    hi2 = (win_sB >> 4u) & 3u;
                }

                if (g == 0u) { wsA0 = win_sA; wsB0 = win_sB; snA0 = snA; snB0 = snB; hi2_0 = hi2; }
                else if (g == 1u) { wsA1 = win_sA; wsB1 = win_sB; snA1 = snA; snB1 = snB; hi2_1 = hi2; }
                else if (g == 2u) { wsA2 = win_sA; wsB2 = win_sB; snA2 = snA; snB2 = snB; hi2_2 = hi2; }
                else { wsA3 = win_sA; wsB3 = win_sB; snA3 = snA; snB3 = snB; hi2_3 = hi2; }
            }

            const uint32_t grp = lane >> 3u;
            const uint32_t is_b = (lane >> 2u) & 1u;
            const uint32_t p = lane & 3u;
            const uint32_t sb_me = batch * 4u + grp;
            const uint32_t d32_me = sb_me >> 1u;
            const uint32_t sub_me = sb_me & 1u;

            float yp0 = 0.0f;
            float yp1 = 0.0f;
            if constexpr (kHeadDim == 256u) {
                const int src_lane = static_cast<int>(d32_me * 4u + is_b * 2u + sub_me);
                const float v0 = __shfl(x[0], src_lane, 32);
                const float v1 = __shfl(x[1], src_lane, 32);
                const float v2 = __shfl(x[2], src_lane, 32);
                const float v3 = __shfl(x[3], src_lane, 32);
                const float v4 = __shfl(x[4], src_lane, 32);
                const float v5 = __shfl(x[5], src_lane, 32);
                const float v6 = __shfl(x[6], src_lane, 32);
                const float v7 = __shfl(x[7], src_lane, 32);
                if (p == 0u) { yp0 = v0; yp1 = v1; }
                else if (p == 1u) { yp0 = v2; yp1 = v3; }
                else if (p == 2u) { yp0 = v4; yp1 = v5; }
                else { yp0 = v6; yp1 = v7; }
            } else {
                const int src_lane =
                    static_cast<int>(d32_me * 8u + is_b * 4u + sub_me * 2u + (p >> 1u));
                const float v0 = __shfl(x[0], src_lane, 32);
                const float v1 = __shfl(x[1], src_lane, 32);
                const float v2 = __shfl(x[2], src_lane, 32);
                const float v3 = __shfl(x[3], src_lane, 32);
                if ((p & 1u) == 0u) { yp0 = v0; yp1 = v1; }
                else { yp0 = v2; yp1 = v3; }
            }

            uint32_t ws_me = 0u;
            if (grp == 0u) ws_me = is_b ? wsB0 : wsA0;
            else if (grp == 1u) ws_me = is_b ? wsB1 : wsA1;
            else if (grp == 2u) ws_me = is_b ? wsB2 : wsA2;
            else ws_me = is_b ? wsB3 : wsA3;

            const float* td_me = c_td + ws_me * 8u;
            const uint32_t my_code = confirm_pair(yp0, yp1, td_me[2u * p], td_me[2u * p + 1u]);

            const uint32_t base_l = grp * 8u;
            const uint32_t cA0 = __shfl(my_code, static_cast<int>(base_l + 0u), 32);
            const uint32_t cA1 = __shfl(my_code, static_cast<int>(base_l + 1u), 32);
            const uint32_t cA2 = __shfl(my_code, static_cast<int>(base_l + 2u), 32);
            const uint32_t cA3 = __shfl(my_code, static_cast<int>(base_l + 3u), 32);
            const uint32_t cB0 = __shfl(my_code, static_cast<int>(base_l + 4u), 32);
            const uint32_t cB1 = __shfl(my_code, static_cast<int>(base_l + 5u), 32);
            const uint32_t cB2 = __shfl(my_code, static_cast<int>(base_l + 6u), 32);
            const uint32_t cB3 = __shfl(my_code, static_cast<int>(base_l + 7u), 32);

            if ((lane & 7u) == 0u) {
                const uint32_t snA = (grp == 0u) ? snA0 : ((grp == 1u) ? snA1 : ((grp == 2u) ? snA2 : snA3));
                const uint32_t snB = (grp == 0u) ? snB0 : ((grp == 1u) ? snB1 : ((grp == 2u) ? snB2 : snB3));
                const uint32_t hi2 = (grp == 0u) ? hi2_0 : ((grp == 1u) ? hi2_1 : ((grp == 2u) ? hi2_2 : hi2_3));
                const uint32_t blk_idx = sb_me * 16u + tok_in_page;
                if constexpr (kBits == 3u) {
                    const uint32_t segA = cA0 | (cA1 << 5u) | (cA2 << 10u) | (cA3 << 15u) | (snA << 20u);
                    const uint32_t segB = cB0 | (cB1 << 5u) | (cB2 << 10u) | (cB3 << 15u) | (snB << 20u);
                    reinterpret_cast<uint32_t*>(plane_page)[blk_idx] = segA | ((segB & 0xFFu) << 24u);
                    reinterpret_cast<uint16_t*>(plane_page + kD32 * 128u)[blk_idx] =
                        static_cast<uint16_t>(segB >> 8u);
                } else {
                    const uint32_t wA = cA0 | (cA1 << 7u) | (cA2 << 14u) | (cA3 << 21u) | (snA << 28u);
                    const uint32_t wB = cB0 | (cB1 << 7u) | (cB2 << 14u) | (cB3 << 21u) | (snB << 28u);
                    reinterpret_cast<uint2*>(plane_page)[blk_idx] = make_uint2(wA, wB);
                }
                if (full_page) {
                    s_hi2[sb_me][tok_in_page] = static_cast<uint8_t>(hi2);
                } else {
                    atomic_update_hi2(
                        reinterpret_cast<uint32_t*>(plane_page + kSeedHi2Base) + sb_me,
                        tok_in_page, hi2);
                }
            }
        }
    }

    if (full_page) {
        __syncthreads();
        if (tid < kSubBlocks) {
            uint32_t packed = 0u;
#pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                packed |= (static_cast<uint32_t>(s_hi2[tid][t]) & 3u) << (2u * t);
            }
            uint8_t* plane_page = (kIsV ? view.v_pool : view.k_pool) +
                ((static_cast<uint64_t>(common.layer) * common.num_pages + s_page_id) *
                     common.kv_heads +
                 kv_head) *
                    kPlaneBytes;
            reinterpret_cast<uint32_t*>(plane_page + kSeedHi2Base)[tid] = packed;
        }
    }
}

template <uint32_t kHeadDim, bool kIsV>
hipError_t dispatch_plane(
    const KvAppendCommonArgs& common,
    const SrKvAppendDeviceView& view,
    hipStream_t stream) {
    const dim3 grid((common.rows + 15u) / 16u, common.kv_heads);
    const dim3 block(128u);
    const uint32_t bits = kIsV ? view.format.v_bits : view.format.k_bits;
    const SrKVSeedMode mode = view.format.seed_mode;
    if (bits == 3u && mode == SrKVSeedMode::Indep5) {
        kv_append_sr_kv_plane_kernel<kHeadDim, 3u, kIsV, SrKVSeedMode::Indep5>
            <<<grid, block, 0u, stream>>>(common, view);
    } else if (bits == 3u && mode == SrKVSeedMode::Ov424) {
        kv_append_sr_kv_plane_kernel<kHeadDim, 3u, kIsV, SrKVSeedMode::Ov424>
            <<<grid, block, 0u, stream>>>(common, view);
    } else if (bits == 4u && mode == SrKVSeedMode::Indep5) {
        kv_append_sr_kv_plane_kernel<kHeadDim, 4u, kIsV, SrKVSeedMode::Indep5>
            <<<grid, block, 0u, stream>>>(common, view);
    } else {
        kv_append_sr_kv_plane_kernel<kHeadDim, 4u, kIsV, SrKVSeedMode::Ov424>
            <<<grid, block, 0u, stream>>>(common, view);
    }
    return hipGetLastError();
}

}

hipError_t launch_kv_append_sr_kv(
    const KvAppendCommonArgs& common,
    const SrKvAppendDeviceView& view,
    hipStream_t stream) {
    if (common.rows == 0u) return hipSuccess;
    if (view.k_pool == nullptr || view.v_pool == nullptr ||
        common.k_input == nullptr || common.v_input == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || common.block_table_stride == 0u ||
        common.page_tokens != 16u || common.num_pages == 0u ||
        common.num_attention_layers == 0u || common.layer >= common.num_attention_layers ||
        common.kv_heads == 0u || !sr_kv_head_dim_supported(common.head_dim) ||
        !sr_kv_format_valid(view.format)) {
        return hipErrorInvalidValue;
    }

    if (view.stats_pool != nullptr && view.stats_state != nullptr &&
        view.page_sink_ids != nullptr && view.sink_slots > 0u &&
        common.max_sequences > 0u) {
        const dim3 sgrid(common.kv_heads, common.max_sequences);
        if (common.head_dim == 128u) {
            sr_kv_online_stats_kernel<128u><<<sgrid, 128u, 0u, stream>>>(common, view);
        } else {
            sr_kv_online_stats_kernel<256u><<<sgrid, 256u, 0u, stream>>>(common, view);
        }
        const hipError_t serr = hipGetLastError();
        if (serr != hipSuccess) return serr;
    }

    hipError_t err = hipSuccess;
    if (common.head_dim == 128u) {
        err = dispatch_plane<128u, false>(common, view, stream);
        if (err != hipSuccess) return err;
        return dispatch_plane<128u, true>(common, view, stream);
    }
    err = dispatch_plane<256u, false>(common, view, stream);
    if (err != hipSuccess) return err;
    return dispatch_plane<256u, true>(common, view, stream);
}

}
