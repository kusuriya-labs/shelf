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
    __shared__ uint32_t s_any_ge16;
    __shared__ uint32_t s_min_pos;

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

    if (d == 0u) {
        uint32_t cnt = 0u;
        uint32_t minp = 0xFFFFFFFFu;
        for (uint32_t r = 0u; r < common.rows; ++r) {
            if (common.row_sequence_slots[r] == seq_slot) {
                const uint32_t p = common.row_positions[r];
                if (p < minp) minp = p;
                if (p >= view.format.sink_tokens) ++cnt;
            }
        }
        s_any_ge16 = cnt;
        s_min_pos = minp;
    }
    __syncthreads();

    const uint32_t n_ge16 = s_any_ge16;
    if (n_ge16 == 0u) return;
    const uint32_t min_pos = s_min_pos;

    double sk = 0.0, sk2 = 0.0, sv = 0.0, sv2 = 0.0;
    uint32_t n_tot = 0u;
    for (uint32_t r = 0u; r < common.rows; ++r) {
        if (common.row_sequence_slots[r] == seq_slot &&
            common.row_positions[r] >= view.format.sink_tokens) {
            const float kv = clamp_bf16_val(
                common.k_input[static_cast<uint64_t>(r) * common.k_row_stride +
                               static_cast<uint64_t>(kv_head) * kHeadDim + d]);
            const float vv = clamp_bf16_val(
                common.v_input[static_cast<uint64_t>(r) * common.v_row_stride +
                               static_cast<uint64_t>(kv_head) * kHeadDim + d]);
            sk += static_cast<double>(kv);
            sk2 += static_cast<double>(kv) * static_cast<double>(kv);
            sv += static_cast<double>(vv);
            sv2 += static_cast<double>(vv) * static_cast<double>(vv);
            ++n_tot;
        }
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
    SrKvAppendDeviceView view,
    uint32_t total_tasks) {
    using Tr = SrKvEncTraits<kBits, kIsV, kMode>;
    constexpr uint32_t kLutSize = Tr::kLutG * Tr::kLutG;
    constexpr uint32_t kElemsPerLane = kHeadDim / 32u;
    constexpr uint32_t kD32 = kHeadDim / 32u;
    constexpr uint32_t kSalt = kIsV ? detail::rotg4::kSaltVO : detail::rotg4::kSaltKQ;

    __shared__ uint8_t s_j1[kLutSize];
    __shared__ float s_tb[Tr::kBase * 2u];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint8_t* g_lut = Tr::lut_const();
    for (uint32_t i = tid; i < kLutSize; i += 128u) {
        s_j1[i] = g_lut[i];
    }
    const float* g_tb = Tr::tb_const();
    for (uint32_t i = tid; i < Tr::kBase * 2u; i += 128u) {
        s_tb[i] = g_tb[i];
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t task = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    if (task >= total_tasks) return;

    const uint32_t kv_head = task % common.kv_heads;
    const uint32_t row = task / common.kv_heads;
    if (row >= common.rows) return;

    const uint32_t slot = common.row_sequence_slots[row];
    if (slot >= common.max_sequences) return;
    const uint32_t pos = common.row_positions[row];
    const uint32_t page_idx = pos >> 4u;
    if (page_idx >= common.block_table_stride) return;
    const uint32_t* bt =
        common.block_tables + static_cast<uint64_t>(slot) * common.block_table_stride;
    const uint32_t page = bt[page_idx];
    if (page >= common.num_pages) return;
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

    constexpr uint32_t kPlaneBytes = sr_kv_plane_page_bytes(kBits, kHeadDim);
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

    constexpr uint32_t kSeedHi2Base = (kBits == 3u) ? (kD32 * 192u) : (kD32 * 256u);
    constexpr uint32_t kSvecBase = (kBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);

    if (amax == 0.0f) {
        if (lane == 0u) {
            *reinterpret_cast<uint16_t*>(plane_page + kSvecBase + tok_in_page * 2u) = 0u;
        }
        if (lane < kD32 * 2u) {
            const uint32_t d32 = lane >> 1u;
            const uint32_t sub = lane & 1u;
            const uint32_t blk_idx = (d32 * 2u + sub) * 16u + tok_in_page;
            if constexpr (kBits == 3u) {
                reinterpret_cast<uint32_t*>(plane_page)[blk_idx] = 0u;
                reinterpret_cast<uint16_t*>(plane_page + kD32 * 128u)[blk_idx] = 0u;
            } else {
                reinterpret_cast<uint2*>(plane_page)[blk_idx] = make_uint2(0u, 0u);
            }
            atomic_update_hi2(
                reinterpret_cast<uint32_t*>(plane_page + kSeedHi2Base) + lane,
                tok_in_page, 0u);
        }
        return;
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

    const float* c_td = Tr::td_const();
    const uint8_t* c_nbr = Tr::nbr_const();

    auto lut_err8 = [&](const float y8[8], uint32_t s) -> float {
        const float* td = c_td + s * 8u;
        float err = 0.0f;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float ax = fabsf(y8[2u * p] - td[2u * p]);
            const float ay = fabsf(y8[2u * p + 1u] - td[2u * p + 1u]);
            int gx = static_cast<int>(ax * Tr::kInvStep);
            int gy = static_cast<int>(ay * Tr::kInvStep);
            gx = gx < 0 ? 0 : (gx >= static_cast<int>(Tr::kLutG) ? static_cast<int>(Tr::kLutG) - 1 : gx);
            gy = gy < 0 ? 0 : (gy >= static_cast<int>(Tr::kLutG) ? static_cast<int>(Tr::kLutG) - 1 : gy);
            const uint32_t j = static_cast<uint32_t>(s_j1[static_cast<uint32_t>(gy) * Tr::kLutG + static_cast<uint32_t>(gx)]);
            const float dx = ax - s_tb[j * 2u];
            const float dy = ay - s_tb[j * 2u + 1u];
            err = fmaf(dx, dx, fmaf(dy, dy, err));
        }
        return err;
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
            const uint32_t j0 = static_cast<uint32_t>(s_j1[static_cast<uint32_t>(gy) * Tr::kLutG + static_cast<uint32_t>(gx)]);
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

    for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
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
                float eA = lut_err8(yA, lane);
                uint32_t iA = lane;
                float eB = lut_err8(yB, lane);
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
                float eA0 = lut_err8(yA, s0);
                uint32_t aA0 = s0;
                float eA1 = lut_err8(yA, s1);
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

                const float eB0 = lut_err8(yB, s0);
                const float eB1 = lut_err8(yB, s1);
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

            uint32_t my_code = 0u;
            if (lane < 8u) {
                const bool is_b = (lane >= 4u);
                const uint32_t p = lane & 3u;
                const uint32_t ws = is_b ? win_sB : win_sA;
                const float* td = c_td + ws * 8u;
                float yp0 = 0.0f;
                float yp1 = 0.0f;
                if (p == 0u) {
                    yp0 = is_b ? yB[0] : yA[0];
                    yp1 = is_b ? yB[1] : yA[1];
                } else if (p == 1u) {
                    yp0 = is_b ? yB[2] : yA[2];
                    yp1 = is_b ? yB[3] : yA[3];
                } else if (p == 2u) {
                    yp0 = is_b ? yB[4] : yA[4];
                    yp1 = is_b ? yB[5] : yA[5];
                } else {
                    yp0 = is_b ? yB[6] : yA[6];
                    yp1 = is_b ? yB[7] : yA[7];
                }
                my_code = confirm_pair(yp0, yp1, td[2u * p], td[2u * p + 1u]);
            }
            const uint32_t cA0 = __shfl(my_code, 0, 32);
            const uint32_t cA1 = __shfl(my_code, 1, 32);
            const uint32_t cA2 = __shfl(my_code, 2, 32);
            const uint32_t cA3 = __shfl(my_code, 3, 32);
            const uint32_t cB0 = __shfl(my_code, 4, 32);
            const uint32_t cB1 = __shfl(my_code, 5, 32);
            const uint32_t cB2 = __shfl(my_code, 6, 32);
            const uint32_t cB3 = __shfl(my_code, 7, 32);

            if (lane == 0u) {
                const uint32_t blk_idx = (d32 * 2u + sub) * 16u + tok_in_page;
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
                atomic_update_hi2(
                    reinterpret_cast<uint32_t*>(plane_page + kSeedHi2Base) + (d32 * 2u + sub),
                    tok_in_page, hi2);
            }
        }
    }
}

template <uint32_t kHeadDim, bool kIsV>
hipError_t dispatch_plane(
    const KvAppendCommonArgs& common,
    const SrKvAppendDeviceView& view,
    uint32_t tasks,
    hipStream_t stream) {
    const dim3 grid((tasks + 3u) / 4u);
    const dim3 block(128u);
    const uint32_t bits = kIsV ? view.format.v_bits : view.format.k_bits;
    const SrKVSeedMode mode = view.format.seed_mode;
    if (bits == 3u && mode == SrKVSeedMode::Indep5) {
        kv_append_sr_kv_plane_kernel<kHeadDim, 3u, kIsV, SrKVSeedMode::Indep5>
            <<<grid, block, 0u, stream>>>(common, view, tasks);
    } else if (bits == 3u && mode == SrKVSeedMode::Ov424) {
        kv_append_sr_kv_plane_kernel<kHeadDim, 3u, kIsV, SrKVSeedMode::Ov424>
            <<<grid, block, 0u, stream>>>(common, view, tasks);
    } else if (bits == 4u && mode == SrKVSeedMode::Indep5) {
        kv_append_sr_kv_plane_kernel<kHeadDim, 4u, kIsV, SrKVSeedMode::Indep5>
            <<<grid, block, 0u, stream>>>(common, view, tasks);
    } else {
        kv_append_sr_kv_plane_kernel<kHeadDim, 4u, kIsV, SrKVSeedMode::Ov424>
            <<<grid, block, 0u, stream>>>(common, view, tasks);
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

    const uint64_t tasks = static_cast<uint64_t>(common.rows) * common.kv_heads;
    if (tasks > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t tasks32 = static_cast<uint32_t>(tasks);

    hipError_t err = hipSuccess;
    if (common.head_dim == 128u) {
        err = dispatch_plane<128u, false>(common, view, tasks32, stream);
        if (err != hipSuccess) return err;
        return dispatch_plane<128u, true>(common, view, tasks32, stream);
    }
    err = dispatch_plane<256u, false>(common, view, tasks32, stream);
    if (err != hipSuccess) return err;
    return dispatch_plane<256u, true>(common, view, tasks32, stream);
}

}
