#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/models/qwen35/kernels/megakernel.h>
#include "detail/common_device.h"

#include <atomic>

namespace shelf::kernel {
namespace {

using namespace gdn_dense_detail;

struct GdnDenseLinCfg {
    uint32_t n_projs;
    uint32_t w_idx[3];
    uint32_t n_blocks[3];
    uint32_t q_off[3];
    uint32_t out_off[3];
    uint32_t in_off;
    uint32_t k_elems;
    uint32_t k_chunks;
    uint32_t splits;
    uint32_t total_n_blocks;
    uint32_t use_splitk;
};

struct alignas(16) GdnDenseSharedMem {
    alignas(16) uint8_t args_buf[sizeof(GdnDenseMegakernelArgs)];
    alignas(16) uint8_t ld_buf[sizeof(GdnDenseLayerDesc)];
    uint64_t base_epoch;
    uint32_t cta_lds;
    uint32_t pad0;
    GdnDenseLinCfg lin;
    alignas(16) float red[256];
    union {
        struct {
            alignas(16) float accum[256];
            alignas(16) bf16_t tmp_a[128];
            alignas(16) bf16_t tmp_b[128];
        } exl3;
        struct {
            float4 kv[8][16];
            float4 sq[8][16];
            float kq[8];
            float d_t;
            float beta;
        } gdn;
        struct {
            float q_lds[256];
        } attn;
    } u;
};

static_assert(sizeof(GdnDenseSharedMem) <= 16384u);

__device__ __forceinline__ uint32_t choose_m1_splits(uint32_t total_nb, uint32_t k_chunks) {
    constexpr uint32_t kMaxYprimeBlocks =
        static_cast<uint32_t>((kGdnDenseDecodeScratchBytes - kGdnDenseOffYprime) / (128u * sizeof(float)));
    uint32_t max_sp = kMaxYprimeBlocks / total_nb;
    if (max_sp > 8u) max_sp = 8u;
    if (max_sp > k_chunks) max_sp = k_chunks;
    if (max_sp < 1u) max_sp = 1u;
    if (total_nb >= kGrid && (total_nb % kGrid) == 0u) return 1u;
    if (total_nb < kGrid && (kGrid % total_nb) == 0u && (kGrid / total_nb) <= max_sp) {
        return kGrid / total_nb;
    }
    if (total_nb <= 48u && max_sp >= 3u) return 3u;
    if (total_nb > kGrid && max_sp >= 4u) return 4u;
    if (total_nb < kGrid) {
        uint32_t sp = kGrid / total_nb;
        if (sp > max_sp) sp = max_sp;
        if (sp < 1u) sp = 1u;
        return sp;
    }
    return 1u;
}

__device__ __forceinline__ void rmsnorm_and_prequant_m1(
    const GdnDenseMegakernelArgs& args,
    const bf16_t* h_in,
    uint32_t p_norm,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t n_projs,
    uint32_t h_blocks,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t total_tasks = n_projs * h_blocks;
    if (cta >= total_tasks || tid >= 32u) return;

    float total_sq = 0.0f;
    for (uint32_t b = 0u; b < h_blocks; ++b) {
        total_sq += args.ctrl->norm_partials[b];
    }
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(args.hidden_size) + args.eps);

    const uint32_t lane = tid;
    const uint32_t proj_idx = cta / h_blocks;
    const uint32_t kc = cta % h_blocks;
    const uint32_t col0 = kc * 128u + lane * 4u;
    const bf16_t* nw = static_cast<const bf16_t*>(args.params[p_norm].device_ptr) + col0;
    const bf16_t* xp = h_in + col0;

    const bf16_t n0 = to_bf16((bf16_ptr(xp + 0u) * inv_rms) * (1.0f + bf16_ptr(nw + 0u)));
    const bf16_t n1 = to_bf16((bf16_ptr(xp + 1u) * inv_rms) * (1.0f + bf16_ptr(nw + 1u)));
    const bf16_t n2 = to_bf16((bf16_ptr(xp + 2u) * inv_rms) * (1.0f + bf16_ptr(nw + 2u)));
    const bf16_t n3 = to_bf16((bf16_ptr(xp + 3u) * inv_rms) * (1.0f + bf16_ptr(nw + 3u)));

    if (proj_idx == 0u) {
        bf16_t* normed_out = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffNormed);
        normed_out[col0 + 0u] = n0;
        normed_out[col0 + 1u] = n1;
        normed_out[col0 + 2u] = n2;
        normed_out[col0 + 3u] = n3;
    }

    const uint32_t w_idx = (proj_idx == 0u) ? w0 : ((proj_idx == 1u) ? w1 : w2);
    const auto& w = args.weights[w_idx];
    if (w.format == kEncFp8) {
        float qsc = 0.0f;
        const uint32_t packed = quantize_128_chunk_fp8(
            bf16_ptr(&n0), bf16_ptr(&n1), bf16_ptr(&n2), bf16_ptr(&n3),
            lane, qsc);
        uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes);
        float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales);
        const uint32_t q_slot = proj_idx * h_blocks + kc;
        qc[q_slot * 32u + lane] = packed;
        if (lane == 0u) qs[q_slot] = qsc;
    } else if (w.format != kEncBf16) {
        const uint16_t* suh = static_cast<const uint16_t*>(w.payload.exl3.suh) + col0;
        float qsc = 0.0f;
        const uint32_t packed = quantize_128_chunk(
            bf16_ptr(&n0) * f16_bits_to_f32(suh[0]),
            bf16_ptr(&n1) * f16_bits_to_f32(suh[1]),
            bf16_ptr(&n2) * f16_bits_to_f32(suh[2]),
            bf16_ptr(&n3) * f16_bits_to_f32(suh[3]),
            lane, qsc);
        uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes);
        float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales);
        const uint32_t q_slot = proj_idx * h_blocks + kc;
        qc[q_slot * 32u + lane] = packed;
        if (lane == 0u) qs[q_slot] = qsc;
    }
}

__device__ __forceinline__ void run_gdn_core_m1(
    const GdnDenseMegakernelArgs& args,
    const GdnDenseLayerDesc& ld,
    uint32_t slot,
    GdnDenseSharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t key_heads = args.gdn_key_heads;
    const uint32_t val_heads = args.gdn_val_heads;
    const uint32_t key_feat = key_heads * 128u;
    const uint32_t val_feat = val_heads * 128u;
    const uint32_t qkv_dim = 2u * key_feat + val_feat;
    const uint32_t repeat = val_heads / key_heads;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    {
        const bf16_t* qkv = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffGdnQkv);
        bf16_t* act = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffGdnAct);
        const bf16_t* conv_w = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr);
        bf16_t* conv_state = args.gdn_state.conv_base +
            static_cast<uint64_t>(slot) * args.gdn_state.conv_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
        const uint64_t h_stride = args.gdn_state.conv_history_stride;

        for (uint32_t ch = cta * kThreads + tid; ch < qkv_dim; ch += kGrid * kThreads) {
            const bf16_t s0 = conv_state[0u * h_stride + ch];
            const bf16_t s1 = conv_state[1u * h_stride + ch];
            const bf16_t s2 = conv_state[2u * h_stride + ch];
            const bf16_t x3 = qkv[ch];
            conv_state[0u * h_stride + ch] = s1;
            conv_state[1u * h_stride + ch] = s2;
            conv_state[2u * h_stride + ch] = x3;

            const bf16_t* cw = conv_w + static_cast<size_t>(ch) * 4u;
            float acc = bf16_ptr(&s0) * bf16_ptr(cw + 0u);
            acc = __fmaf_rn(bf16_ptr(&s1), bf16_ptr(cw + 1u), acc);
            acc = __fmaf_rn(bf16_ptr(&s2), bf16_ptr(cw + 2u), acc);
            acc = __fmaf_rn(bf16_ptr(&x3), bf16_ptr(cw + 3u), acc);
            const float silu_v = acc / (1.0f + __expf(-acc));
            act[ch] = to_bf16(silu_v);
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    {
        const bf16_t* act = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffGdnAct);
        float* nq = reinterpret_cast<float*>(args.scratch + kGdnDenseOffGdnNq);
        float* nk = reinterpret_cast<float*>(args.scratch + kGdnDenseOffGdnNk);
        const uint32_t total_qk_heads = 2u * key_heads;
        if (cta < total_qk_heads) {
            const bool is_k = (cta >= key_heads);
            const uint32_t h = is_k ? (cta - key_heads) : cta;
            float x = 0.0f;
            if (tid < 128u) {
                const bf16_t* src = act + (is_k ? key_feat : 0u) + h * 128u;
                x = bf16_ptr(src + tid);
                float sq = x * x;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) sq += __shfl_xor(sq, off, 32);
                if (lane == 0u) s.red[warp] = sq;
            }
            lds_barrier();
            if (tid < 128u) {
                const float sum_sq = s.red[0] + s.red[1] + s.red[2] + s.red[3];
                const float inv = rsqrtf(sum_sq + 1.0e-6f) * (is_k ? 1.0f : kInvSqrt128);
                float* dst = (is_k ? nk : nq) + h * 128u;
                dst[tid] = x * inv;
            }
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    {
        const float* nq = reinterpret_cast<const float*>(args.scratch + kGdnDenseOffGdnNq);
        const float* nk = reinterpret_cast<const float*>(args.scratch + kGdnDenseOffGdnNk);
        const bf16_t* act = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffGdnAct);
        const bf16_t* b_buf = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffGdnAB);
        const bf16_t* a_buf = b_buf + val_heads;
        float* rec = reinterpret_cast<float*>(args.scratch + kGdnDenseOffGdnRec);

        constexpr uint32_t kWarps = 8u;
        constexpr uint32_t kV4 = 16u;
        constexpr uint32_t kVTile = kV4 * 4u;
        constexpr uint32_t kVgPerHead = 128u / kVTile;
        constexpr uint32_t kKStride = 32u / kV4;
        constexpr uint32_t kRowsPerWave = 128u / kWarps;
        constexpr uint32_t kReps = kRowsPerWave / kKStride;
        const uint32_t total_gdn_ctas = val_heads * kVgPerHead;

        for (uint32_t g_cta = cta; g_cta < total_gdn_ctas; g_cta += kGrid) {
            const uint32_t v_head = g_cta / kVgPerHead;
            const uint32_t vg = g_cta % kVgPerHead;
            const uint32_t v0 = vg * kVTile;
            const uint32_t qk_head = v_head / repeat;
            const uint32_t lane_v4 = lane & (kV4 - 1u);
            const uint32_t lane_k = lane / kV4;

            if (tid == 0u) {
                const float bv = bf16_ptr(b_buf + v_head);
                const float av = bf16_ptr(a_buf + v_head);
                const float dt_b = bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
                const float neg_exp_a = -__expf(
                    bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));
                s.u.gdn.beta = 1.0f / (1.0f + __expf(-bv));
                s.u.gdn.d_t = __expf(neg_exp_a * __logf(1.0f + __expf(av + dt_b)));
            }

            float* const state_head = args.gdn_state.recurrent_base +
                static_cast<uint64_t>(slot) * args.gdn_state.recurrent_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.gdn_state.recurrent_layer_stride +
                static_cast<uint64_t>(v_head) * 128u * 128u + v0 + lane_v4 * 4u;
            GlobalPtr<float> state_head_g = as_global(state_head);

            const uint32_t k_wave_base = warp * kRowsPerWave;
            const float* k_row = nk + qk_head * 128u;
            const float* q_row = nq + qk_head * 128u;
            const float kl = (lane < kRowsPerWave) ? k_row[k_wave_base + lane] : 0.0f;
            const float ql = (lane < kRowsPerWave) ? q_row[k_wave_base + lane] : 0.0f;
            float kq_local = kl * ql;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) kq_local += __shfl_xor(kq_local, off, 32);

            float4 s_reg[kReps];
            float4 kv_acc{0.0f, 0.0f, 0.0f, 0.0f};
            float4 sq_acc{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                const float4 sv = load_nt_f4(reinterpret_cast<ConstGlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u));
                s_reg[r] = sv;
                const float kr = __shfl(kl, r * kKStride + lane_k);
                const float qr = __shfl(ql, r * kKStride + lane_k);
                kv_acc.x = __fmaf_rn(sv.x, kr, kv_acc.x);
                kv_acc.y = __fmaf_rn(sv.y, kr, kv_acc.y);
                kv_acc.z = __fmaf_rn(sv.z, kr, kv_acc.z);
                kv_acc.w = __fmaf_rn(sv.w, kr, kv_acc.w);
                sq_acc.x = __fmaf_rn(sv.x, qr, sq_acc.x);
                sq_acc.y = __fmaf_rn(sv.y, qr, sq_acc.y);
                sq_acc.z = __fmaf_rn(sv.z, qr, sq_acc.z);
                sq_acc.w = __fmaf_rn(sv.w, qr, sq_acc.w);
            }
#pragma unroll
            for (uint32_t off = kV4; off < 32u; off <<= 1u) {
                kv_acc.x += __shfl_xor(kv_acc.x, off, 32);
                kv_acc.y += __shfl_xor(kv_acc.y, off, 32);
                kv_acc.z += __shfl_xor(kv_acc.z, off, 32);
                kv_acc.w += __shfl_xor(kv_acc.w, off, 32);
                sq_acc.x += __shfl_xor(sq_acc.x, off, 32);
                sq_acc.y += __shfl_xor(sq_acc.y, off, 32);
                sq_acc.z += __shfl_xor(sq_acc.z, off, 32);
                sq_acc.w += __shfl_xor(sq_acc.w, off, 32);
            }
            if (lane_k == 0u) {
                s.u.gdn.kv[warp][lane_v4] = kv_acc;
                s.u.gdn.sq[warp][lane_v4] = sq_acc;
            }
            if (lane == 0u) s.u.gdn.kq[warp] = kq_local;
            lds_barrier();

            float4 kv_sum = s.u.gdn.kv[0][lane_v4];
            float4 sq_sum = s.u.gdn.sq[0][lane_v4];
            float kq_dot = s.u.gdn.kq[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWarps; ++w) {
                kv_sum.x += s.u.gdn.kv[w][lane_v4].x;
                kv_sum.y += s.u.gdn.kv[w][lane_v4].y;
                kv_sum.z += s.u.gdn.kv[w][lane_v4].z;
                kv_sum.w += s.u.gdn.kv[w][lane_v4].w;
                sq_sum.x += s.u.gdn.sq[w][lane_v4].x;
                sq_sum.y += s.u.gdn.sq[w][lane_v4].y;
                sq_sum.z += s.u.gdn.sq[w][lane_v4].z;
                sq_sum.w += s.u.gdn.sq[w][lane_v4].w;
                kq_dot += s.u.gdn.kq[w];
            }
            const float d_t = s.u.gdn.d_t;
            const float beta = s.u.gdn.beta;
            const bf16_t* vp = act + 2u * key_feat + v_head * 128u + v0 + lane_v4 * 4u;
            float4 delta;
            delta.x = (bf16_ptr(vp + 0u) - kv_sum.x * d_t) * beta;
            delta.y = (bf16_ptr(vp + 1u) - kv_sum.y * d_t) * beta;
            delta.z = (bf16_ptr(vp + 2u) - kv_sum.z * d_t) * beta;
            delta.w = (bf16_ptr(vp + 3u) - kv_sum.w * d_t) * beta;

            if (warp == 0u && lane_k == 0u) {
                float4 out4;
                out4.x = __fmaf_rn(sq_sum.x, d_t, delta.x * kq_dot);
                out4.y = __fmaf_rn(sq_sum.y, d_t, delta.y * kq_dot);
                out4.z = __fmaf_rn(sq_sum.z, d_t, delta.z * kq_dot);
                out4.w = __fmaf_rn(sq_sum.w, d_t, delta.w * kq_dot);
                *reinterpret_cast<float4*>(rec + v_head * 128u + v0 + lane_v4 * 4u) = out4;
            }
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                const float kr = __shfl(kl, r * kKStride + lane_k);
                float4 ns;
                ns.x = __fmaf_rn(s_reg[r].x, d_t, kr * delta.x);
                ns.y = __fmaf_rn(s_reg[r].y, d_t, kr * delta.y);
                ns.z = __fmaf_rn(s_reg[r].z, d_t, kr * delta.z);
                ns.w = __fmaf_rn(s_reg[r].w, d_t, kr * delta.w);
                store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u), ns);
            }
            lds_barrier();
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    {
        const float* rec = reinterpret_cast<const float*>(args.scratch + kGdnDenseOffGdnRec);
        const bf16_t* z_buf = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffGdnZ);
        bf16_t* gated = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffGdnGated);
        const auto& w_out = args.weights[ld.w_attn4];
        if (cta < val_heads && tid < 32u) {
            const uint32_t h = cta;
            const float* rp = rec + h * 128u + lane * 4u;
            const bf16_t* zp = z_buf + h * 128u + lane * 4u;
            const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr) + lane * 4u;

            const float r0 = rp[0], r1 = rp[1], r2 = rp[2], r3 = rp[3];
            float sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) sq += __shfl_xor(sq, off, 32);
            const float inv = rsqrtf(sq * (1.0f / 128.0f) + args.eps);

            auto gdn_gate_elem = [&](float rv, const bf16_t* np, const bf16_t* zpp) -> bf16_t {
                const float norm_v = __bfloat162float(__float2bfloat16(rv * inv)) * bf16_ptr(np);
                const float zv = bf16_ptr(zpp);
                const float silu_z = zv / (1.0f + __expf(-zv));
                return to_bf16(norm_v * silu_z);
            };

            const bf16_t g0 = gdn_gate_elem(r0, nw + 0u, zp + 0u);
            const bf16_t g1 = gdn_gate_elem(r1, nw + 1u, zp + 1u);
            const bf16_t g2 = gdn_gate_elem(r2, nw + 2u, zp + 2u);
            const bf16_t g3 = gdn_gate_elem(r3, nw + 3u, zp + 3u);

            bf16_t* dst = gated + h * 128u + lane * 4u;
            dst[0] = g0;
            dst[1] = g1;
            dst[2] = g2;
            dst[3] = g3;

            if (w_out.format == kEncFp8) {
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk_fp8(
                    bf16_ptr(&g0), bf16_ptr(&g1), bf16_ptr(&g2), bf16_ptr(&g3),
                    lane, qsc);
                uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes);
                float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales);
                qc[h * 32u + lane] = packed;
                if (lane == 0u) qs[h] = qsc;
            } else if (w_out.format != kEncBf16) {
                const uint16_t* suh = static_cast<const uint16_t*>(w_out.payload.exl3.suh) + h * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    bf16_ptr(&g0) * f16_bits_to_f32(suh[0]),
                    bf16_ptr(&g1) * f16_bits_to_f32(suh[1]),
                    bf16_ptr(&g2) * f16_bits_to_f32(suh[2]),
                    bf16_ptr(&g3) * f16_bits_to_f32(suh[3]),
                    lane, qsc);
                uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes);
                float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales);
                qc[h * 32u + lane] = packed;
                if (lane == 0u) qs[h] = qsc;
            }
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);
}

template <KVCacheDType kKvDType>
__device__ __forceinline__ void run_attn_core_m1(
    const GdnDenseMegakernelArgs& args,
    const GdnDenseLayerDesc& ld,
    uint32_t slot,
    uint32_t pos,
    GdnDenseSharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    asm("" : "+v"(tid));
    const uint32_t q_heads = args.q_heads;
    const uint32_t kv_heads = args.kv_heads;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    {
        const bf16_t* qproj = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffAttnQproj);
        const bf16_t* k_raw = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffAttnKRaw);
        bf16_t* q_rot = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffAttnQRot);
        bf16_t* k_rot = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffAttnKRot);

        const uint32_t total_heads = q_heads + kv_heads;
        if (cta < total_heads) {
            const bool is_k = (cta >= q_heads);
            const uint32_t h = is_k ? (cta - q_heads) : cta;
            const bf16_t* src = is_k ? (k_raw + h * 256u) : (qproj + h * 512u);
            const bf16_t* nw = static_cast<const bf16_t*>(
                args.params[is_k ? ld.p_attn1 : ld.p_attn0].device_ptr);
            const float x = bf16_ptr(src + tid);
            float sq = x * x;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) sq += __shfl_xor(sq, off, 32);
            if (lane == 0u) s.red[warp] = sq;
            lds_barrier();
            float sum_sq = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum_sq += s.red[w];
            const float inv = rsqrtf(sum_sq * (1.0f / 256.0f) + args.eps);
            const float xn = (x * inv) * (1.0f + bf16_ptr(nw + tid));
            s.u.attn.q_lds[tid] = xn;
            lds_barrier();

            float out_v = xn;
            if (tid < 32u) {
                const float cs = args.ctrl->rope_cos[tid];
                const float sn = args.ctrl->rope_sin[tid];
                const float x0 = s.u.attn.q_lds[tid];
                const float x1 = s.u.attn.q_lds[tid + 32u];
                out_v = x0 * cs - x1 * sn;
            } else if (tid < 64u) {
                const uint32_t d = tid - 32u;
                const float cs = args.ctrl->rope_cos[d];
                const float sn = args.ctrl->rope_sin[d];
                const float x0 = s.u.attn.q_lds[d];
                const float x1 = s.u.attn.q_lds[d + 32u];
                out_v = x1 * cs + x0 * sn;
            }
            bf16_t* dst = (is_k ? k_rot : q_rot) + h * 256u;
            dst[tid] = to_bf16(out_v);
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    if (cta < kv_heads && tid < 64u) {
        const bf16_t* k_rot = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffAttnKRot);
        const bf16_t* v_raw = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffAttnVRaw);
        const uint32_t kh = cta;
        const bool is_v = (tid >= 32u);
        uint32_t kv_lane = tid & 31u;
        asm("" : "+v"(kv_lane));
        const bf16_t* kv_src = is_v ? (v_raw + kh * 256u) : (k_rot + kh * 256u);
        if constexpr (kKvDType == KVCacheDType::ROTG4) {
            rotg4_append_warp(args, ld.state_index, slot, pos, kh, is_v, kv_src, kv_lane);
        } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
            fp8_append_warp(args, ld.state_index, slot, pos, kh, is_v, kv_src, kv_lane);
        } else {
            bf16_append_warp(args, ld.state_index, slot, pos, kh, is_v, kv_src, kv_lane);
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    {
        const bf16_t* q_rot = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffAttnQRot);
        float* attn_partials = reinterpret_cast<float*>(args.scratch + kGdnDenseOffAttnPartials);
        float* attn_out = reinterpret_cast<float*>(args.scratch + kGdnDenseOffAttnOut);

        const uint32_t seq_len = pos + 1u;
        const uint32_t splits = kGrid / kv_heads;
        const uint32_t layer = ld.state_index;
        const float scale = 0.0625f;
        const uint32_t kv_h = cta / splits;
        const uint32_t sp = cta % splits;

        if (kv_h < kv_heads && warp < q_per_kv) {
            const uint32_t qh = kv_h * q_per_kv + warp;
            float q_reg[8];
            const bf16_t* qp = q_rot + qh * 256u + lane * 8u;
            if constexpr (kKvDType == KVCacheDType::ROTG4) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    q_reg[j] = bf16_ptr(qp + j) * rotg4_sign_nohoist(lane * 8u + j, rot::kSaltKQ);
                }
                rot::wht32_warp(q_reg, lane);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] *= scale;
            } else {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    q_reg[j] = bf16_ptr(qp + j) * scale;
                }
            }

            float m_run = -1e30f;
            float l_run = 0.0f;
            float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            const uint32_t tok_per_sp = (seq_len + splits - 1u) / splits;
            const uint32_t t_beg = sp * tok_per_sp;
            const uint32_t t_end = (t_beg + tok_per_sp < seq_len) ? (t_beg + tok_per_sp) : seq_len;
            const uint32_t page_tokens =
                (kKvDType == KVCacheDType::ROTG4) ? args.rotg4_page_tokens
                : ((kKvDType == KVCacheDType::FP8_E4M3) ? args.kv_fp8.page_tokens : args.kv_bf16.page_tokens);
            const uint32_t* bt = args.table.block_tables +
                static_cast<size_t>(slot) * args.table.block_table_stride;

            if constexpr (kKvDType == KVCacheDType::BF16) {
                const auto& kv = args.kv_bf16;
                const uint64_t layer_base = static_cast<uint64_t>(layer) * kv.elems_per_layer;
                for (uint32_t t = t_beg; t < t_end; ++t) {
                    const uint32_t pg_idx = t / page_tokens;
                    const uint32_t tip = t % page_tokens;
                    const uint32_t phys_pg = pg_idx < args.table.block_table_stride ? bt[pg_idx] : kv.num_pages;
                    if (phys_pg >= kv.num_pages) continue;
                    const uint64_t base = layer_base +
                        static_cast<uint64_t>(phys_pg) * kv.elems_per_page +
                        static_cast<uint64_t>(tip) * kv.elems_per_token +
                        static_cast<uint64_t>(kv_h) * 256u + lane * 8u;
                    const short8_t ks = load_nt_s8(as_global(kv.k_pool + base));
                    float dot = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dot = __fmaf_rn(q_reg[j], bf16_short(ks[j]), dot);
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
                    const float m_new = fmaxf(m_run, dot);
                    const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;
                    const float w = __expf(dot - m_new);
                    m_run = m_new;
                    l_run = l_run * alpha + w;
                    const short8_t vs = load_nt_s8(as_global(kv.v_pool + base));
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        o_acc[j] = __fmaf_rn(o_acc[j], alpha, w * bf16_short(vs[j]));
                    }
                }
            } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
                const auto& kv = args.kv_fp8;
                const uint64_t layer_base = static_cast<uint64_t>(layer) * kv.elems_per_layer;
                for (uint32_t t = t_beg; t < t_end; ++t) {
                    const uint32_t pg_idx = t / page_tokens;
                    const uint32_t tip = t % page_tokens;
                    const uint32_t phys_pg = pg_idx < args.table.block_table_stride ? bt[pg_idx] : kv.num_pages;
                    if (phys_pg >= kv.num_pages) continue;
                    const uint64_t base = layer_base +
                        static_cast<uint64_t>(phys_pg) * kv.elems_per_page +
                        static_cast<uint64_t>(tip) * kv.elems_per_token +
                        static_cast<uint64_t>(kv_h) * 256u + lane * 8u;
                    const uint64_t soff =
                        ((static_cast<uint64_t>(layer) * kv.num_pages + phys_pg) * kv.page_tokens + tip) *
                        kv.kv_heads + kv_h;
                    const float ks = kv.k_scale_pool[soff];
                    const float vs = kv.v_scale_pool[soff];
                    const uint2 kw = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(kv.k_pool) + base);
                    const float4 kf0 = fp8_decode_x4(kw.x);
                    const float4 kf1 = fp8_decode_x4(kw.y);
                    float dot = q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf0.z + q_reg[3] * kf0.w +
                                q_reg[4] * kf1.x + q_reg[5] * kf1.y + q_reg[6] * kf1.z + q_reg[7] * kf1.w;
                    dot *= ks;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
                    const float m_new = fmaxf(m_run, dot);
                    const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;
                    const float w = __expf(dot - m_new);
                    m_run = m_new;
                    l_run = l_run * alpha + w;
                    const float wv = w * vs;
                    const uint2 vw = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(kv.v_pool) + base);
                    const float4 vf0 = fp8_decode_x4(vw.x);
                    const float4 vf1 = fp8_decode_x4(vw.y);
                    o_acc[0] = __fmaf_rn(o_acc[0], alpha, wv * vf0.x);
                    o_acc[1] = __fmaf_rn(o_acc[1], alpha, wv * vf0.y);
                    o_acc[2] = __fmaf_rn(o_acc[2], alpha, wv * vf0.z);
                    o_acc[3] = __fmaf_rn(o_acc[3], alpha, wv * vf0.w);
                    o_acc[4] = __fmaf_rn(o_acc[4], alpha, wv * vf1.x);
                    o_acc[5] = __fmaf_rn(o_acc[5], alpha, wv * vf1.y);
                    o_acc[6] = __fmaf_rn(o_acc[6], alpha, wv * vf1.z);
                    o_acc[7] = __fmaf_rn(o_acc[7], alpha, wv * vf1.w);
                }
            } else {
                const uint32_t g = lane >> 2u;
                const float g4_lut = rot::kG4F32[lane & 15u];
                const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                rotg4_attn_range_fast(
                    args, layer, bt, page_tokens, t_beg, t_end, kv_h, lane, g,
                    k_slot_bytes, g4_lut, q_reg, m_run, l_run, o_acc);
            }

            float* p_dst = attn_partials +
                static_cast<size_t>(cta * 8u + warp) * kGdnDensePartialFloats;
            if (lane == 0u) {
                p_dst[0] = m_run;
                p_dst[1] = l_run;
            }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                p_dst[2u + lane * 8u + j] = o_acc[j];
            }
        }
        grid_barrier(args.ctrl, s.base_epoch, tid);

        if (cta < q_heads) {
            const uint32_t qh = cta;
            const uint32_t kv_h_r = qh / q_per_kv;
            const uint32_t q_sub = qh % q_per_kv;
            float m_glob = -1e30f;
            float l_glob = 0.0f;
            float o_val = 0.0f;
            for (uint32_t sp_i = 0u; sp_i < splits; ++sp_i) {
                const float* p_src = attn_partials +
                    static_cast<size_t>((kv_h_r * splits + sp_i) * 8u + q_sub) * kGdnDensePartialFloats;
                const float ms = p_src[0];
                const float ls = p_src[1];
                if (ls <= 0.0f) continue;
                const float m_new = fmaxf(m_glob, ms);
                const float a_old = (l_glob > 0.0f) ? __expf(m_glob - m_new) : 0.0f;
                const float a_new = __expf(ms - m_new);
                o_val = o_val * a_old + p_src[2u + tid] * a_new;
                l_glob = l_glob * a_old + ls * a_new;
                m_glob = m_new;
            }
            float norm_o = (l_glob > 0.0f) ? (o_val / l_glob) : 0.0f;
            if constexpr (kKvDType == KVCacheDType::ROTG4) {
                for (uint32_t half = 1u; half < 256u; half <<= 1u) {
                    s.red[tid] = norm_o;
                    lds_barrier();
                    const float other = s.red[tid ^ half];
                    lds_barrier();
                    norm_o = ((tid & half) != 0u) ? (other - norm_o) : (norm_o + other);
                }
                norm_o = norm_o * rot::kInvSqrt256 * rotg4_sign_nohoist(tid, rot::kSaltVO);
            }
            attn_out[qh * 256u + tid] = norm_o;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    {
        const bf16_t* qproj = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffAttnQproj);
        const float* attn_out = reinterpret_cast<const float*>(args.scratch + kGdnDenseOffAttnOut);
        bf16_t* attn_gated = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffAttnGated);
        const uint32_t o_blocks = q_heads * 2u;
        const auto& w_o = args.weights[ld.w_attn3];
        if (cta < o_blocks && tid < 32u) {
            const uint32_t h = cta >> 1u;
            const uint32_t half = cta & 1u;
            const uint32_t off4 = half * 128u + lane * 4u;
            const float* op = attn_out + h * 256u + off4;
            const bf16_t* gp = qproj + h * 512u + 256u + off4;
            auto gate_elem = [&](uint32_t j) -> bf16_t {
                const float gv = bf16_ptr(gp + j);
                return to_bf16(op[j] * (1.0f / (1.0f + __expf(-gv))));
            };
            const bf16_t v0 = gate_elem(0u);
            const bf16_t v1 = gate_elem(1u);
            const bf16_t v2 = gate_elem(2u);
            const bf16_t v3 = gate_elem(3u);
            bf16_t* dst = attn_gated + cta * 128u + lane * 4u;
            dst[0] = v0;
            dst[1] = v1;
            dst[2] = v2;
            dst[3] = v3;
            if (w_o.format == kEncFp8) {
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk_fp8(
                    bf16_ptr(&v0), bf16_ptr(&v1), bf16_ptr(&v2), bf16_ptr(&v3),
                    lane, qsc);
                uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes);
                float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales);
                qc[cta * 32u + lane] = packed;
                if (lane == 0u) qs[cta] = qsc;
            } else if (w_o.format != kEncBf16) {
                const uint16_t* suh = static_cast<const uint16_t*>(w_o.payload.exl3.suh) + cta * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    bf16_ptr(&v0) * f16_bits_to_f32(suh[0]),
                    bf16_ptr(&v1) * f16_bits_to_f32(suh[1]),
                    bf16_ptr(&v2) * f16_bits_to_f32(suh[2]),
                    bf16_ptr(&v3) * f16_bits_to_f32(suh[3]),
                    lane, qsc);
                uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes);
                float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales);
                qc[cta * 32u + lane] = packed;
                if (lane == 0u) qs[cta] = qsc;
            }
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);
}

__device__ __forceinline__ void reduce_splitk_residual_norm_m1(
    const GdnDenseMegakernelArgs& args,
    uint32_t w_idx,
    uint32_t h_blocks,
    uint32_t splits,
    const bf16_t* res_in,
    bf16_t* res_out,
    bf16_t* tap_out,
    bf16_t* final_out,
    bool compute_norm_partials,
    GdnDenseSharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (cta >= h_blocks) return;
    const uint32_t nb = cta;
    const auto& w = args.weights[w_idx];
    const float* yprime_split = reinterpret_cast<const float*>(args.scratch + kGdnDenseOffYprime);
    if (tid < 128u) {
        float sum = 0.0f;
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            sum += yprime_split[static_cast<size_t>(sp * h_blocks + nb) * 128u + tid];
        }
        s.u.exl3.accum[tid] = sum;
    }
    lds_barrier();
    if (w.format == kEncBf16 || w.format == kEncFp8) {
        if (tid < 128u) s.u.exl3.tmp_a[tid] = to_bf16(s.u.exl3.accum[tid]);
        lds_barrier();
    } else {
        const uint16_t* svh = static_cast<const uint16_t*>(w.payload.exl3.svh) + nb * 128u;
        rotate_out_128_bf16(s.u.exl3.accum, svh, s.u.exl3.tmp_a, tid);
    }

    float sq = 0.0f;
    if (tid < 128u) {
        const uint32_t c = nb * 128u + tid;
        const float sum_f = bf16_ptr(s.u.exl3.tmp_a + tid) + bf16_ptr(res_in + c);
        const bf16_t out_b = to_bf16(sum_f);
        res_out[c] = out_b;
        if (tap_out != nullptr) tap_out[c] = out_b;
        if (final_out != nullptr) final_out[c] = out_b;
        if (compute_norm_partials) {
            const float v = bf16_ptr(&out_b);
            sq = v * v;
        }
    }
    if (compute_norm_partials) {
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) sq += __shfl_xor(sq, off, 32);
        if (lane == 0u && warp < 4u) s.red[warp] = sq;
        lds_barrier();
        if (tid == 0u) {
            args.ctrl->norm_partials[nb] = s.red[0] + s.red[1] + s.red[2] + s.red[3];
        }
    }
}

template <KVCacheDType kKvDType>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(9, 12)))
void gdn_dense_decode_megakernel_kernel(GdnDenseMegakernelArgs in_args) {
    const uint32_t tid = threadIdx.x;
    __shared__ GdnDenseSharedMem s;

    if (tid == 0u) {
        *reinterpret_cast<GdnDenseMegakernelArgs*>(s.args_buf) = in_args;
        s.base_epoch = __scoped_atomic_load_n(&in_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta_lds = blockIdx.x;
    }
    lds_barrier();

    const GdnDenseMegakernelArgs& args =
        *reinterpret_cast<const GdnDenseMegakernelArgs*>(s.args_buf);
    const GdnDenseLayerDesc& ld =
        *reinterpret_cast<const GdnDenseLayerDesc*>(s.ld_buf);
    const uint32_t cta = s.cta_lds;
    const uint32_t H = args.hidden_size;
    const uint32_t h_blocks = H >> 7u;

    {
        const int32_t tok = args.token_ids[0];
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.format == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.payload.block.codes != nullptr && ew.payload.block.scales != nullptr)
            : (ew.format == kEncBf16 && ew.payload.bf16.data != nullptr);
        const bool tok_valid = has_table && tok >= 0 && static_cast<uint32_t>(tok) < ew.rows;
        if (!tok_valid) {
            if (cta == 0u && tid == 0u && args.error_word != nullptr) {
                atomicCAS(args.error_word,
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
            }
            if (cta < h_blocks && tid < 128u) {
                const uint32_t c = cta * 128u + tid;
                if (args.final_hidden_out != nullptr) args.final_hidden_out[c] = bf16_t{0};
                for (uint32_t t = 0u; t < kGdnDenseMaxTaps; ++t) {
                    if (args.tap_outputs[t] != nullptr) args.tap_outputs[t][c] = bf16_t{0};
                }
            }
            return;
        }
        if (cta < h_blocks && tid < 128u) {
            const uint32_t c = cta * 128u + tid;
            bf16_t val{};
            if (is_int8_w32) {
                const size_t codes_stride =
                    ew.payload.block.codes_row_stride_bytes != 0u
                        ? ew.payload.block.codes_row_stride_bytes : H;
                const size_t scale_stride_bytes =
                    ew.payload.block.scale_row_stride_bytes != 0u
                        ? ew.payload.block.scale_row_stride_bytes : ((H >> 5u) * 2u);
                const int8_t* row_codes =
                    static_cast<const int8_t*>(ew.payload.block.codes) +
                    static_cast<size_t>(tok) * codes_stride;
                const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(ew.payload.block.scales) +
                    static_cast<size_t>(tok) * scale_stride_bytes);
                val = to_bf16(static_cast<float>(row_codes[c]) * f16_bits_to_f32(row_scales[c >> 5u]));
            } else {
                const bf16_t* src =
                    static_cast<const bf16_t*>(ew.payload.bf16.data) + static_cast<size_t>(tok) * H;
                val = src[c];
            }
            reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffHiddenA)[c] = val;
            const float vf = bf16_ptr(&val);
            float sq = vf * vf;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) sq += __shfl_xor(sq, off, 32);
            if ((tid & 31u) == 0u) s.red[tid >> 5u] = sq;
        }
        lds_barrier();
        if (cta < h_blocks && tid == 0u) {
            args.ctrl->norm_partials[cta] = s.red[0] + s.red[1] + s.red[2] + s.red[3];
        }
        if (cta == h_blocks && tid < 32u) {
            const uint32_t pos0 = args.positions != nullptr ? args.positions[0] : 0u;
            const uint32_t rope_pos0 = args.rope_positions != nullptr ? args.rope_positions[0] : pos0;
            const double freq = (args.rope_has_inv_freq && args.rope_inv_freq != nullptr)
                ? args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(rope_pos0) * freq, &sn, &cs);
            args.ctrl->rope_cos[tid] = static_cast<float>(cs) * args.rope_attention_factor;
            args.ctrl->rope_sin[tid] = static_cast<float>(sn) * args.rope_attention_factor;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    const uint32_t slot = args.slots != nullptr ? args.slots[0] : 0u;
    const uint32_t pos = args.positions != nullptr ? args.positions[0] : 0u;

    for (uint32_t li = 0u; li < args.layer_count; ++li) {
        if (tid < sizeof(GdnDenseLayerDesc) / sizeof(uint32_t)) {
            reinterpret_cast<uint32_t*>(s.ld_buf)[tid] =
                reinterpret_cast<const uint32_t*>(args.layers + li)[tid];
        }
        lds_barrier();

        for (uint32_t stage = 0u; stage < 4u; ++stage) {
            if (stage == 0u) {
                const bf16_t* h_a = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffHiddenA);
                if (ld.is_gdn != 0u) {
                    rmsnorm_and_prequant_m1(args, h_a, ld.p_input_norm, ld.w_attn0, ld.w_attn1, 0u, 2u, h_blocks, cta, tid);
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                    const uint32_t val_heads = args.gdn_val_heads;
                    if (cta < 2u * val_heads) {
                        const bool is_a = (cta >= val_heads);
                        const uint32_t row = is_a ? (cta - val_heads) : cta;
                        const auto& wba = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                        const bf16_t* wp = static_cast<const bf16_t*>(wba.payload.bf16.data) +
                                           static_cast<size_t>(row) * H;
                        const bf16_t* normed = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffNormed);
                        float acc = 0.0f;
                        for (uint32_t c = tid; c < H; c += kThreads) {
                            acc = __fmaf_rn(bf16_ptr(wp + c), bf16_ptr(normed + c), acc);
                        }
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_xor(acc, off, 32);
                        if ((tid & 31u) == 0u) s.red[tid >> 5u] = acc;
                        lds_barrier();
                        if (tid == 0u) {
                            float sum = 0.0f;
#pragma unroll
                            for (uint32_t w = 0u; w < 8u; ++w) sum += s.red[w];
                            reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffGdnAB)[cta] = to_bf16(sum);
                        }
                    }
                    if (tid == 0u) {
                        const uint32_t qkv_b = 2u * args.gdn_key_heads + args.gdn_val_heads;
                        const uint32_t val_b = args.gdn_val_heads;
                        const uint32_t tot = qkv_b + val_b;
                        s.lin.n_projs = 2u;
                        s.lin.w_idx[0] = ld.w_attn0; s.lin.w_idx[1] = ld.w_attn1; s.lin.w_idx[2] = 0u;
                        s.lin.n_blocks[0] = qkv_b; s.lin.n_blocks[1] = val_b; s.lin.n_blocks[2] = 0u;
                        s.lin.q_off[0] = 0u; s.lin.q_off[1] = h_blocks; s.lin.q_off[2] = 0u;
                        s.lin.out_off[0] = static_cast<uint32_t>(kGdnDenseOffGdnQkv);
                        s.lin.out_off[1] = static_cast<uint32_t>(kGdnDenseOffGdnZ);
                        s.lin.out_off[2] = 0u;
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseOffNormed);
                        s.lin.k_elems = H;
                        s.lin.k_chunks = h_blocks;
                        s.lin.total_n_blocks = tot;
                        s.lin.splits = choose_m1_splits(tot, h_blocks);
                        s.lin.use_splitk = (s.lin.splits > 1u) ? 1u : 0u;
                    }
                } else {
                    rmsnorm_and_prequant_m1(args, h_a, ld.p_input_norm, ld.w_attn0, ld.w_attn1, ld.w_attn2, 3u, h_blocks, cta, tid);
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                    if (tid == 0u) {
                        const uint32_t q_b = 4u * args.q_heads;
                        const uint32_t kv_b = 2u * args.kv_heads;
                        const uint32_t tot = q_b + 2u * kv_b;
                        s.lin.n_projs = 3u;
                        s.lin.w_idx[0] = ld.w_attn0; s.lin.w_idx[1] = ld.w_attn1; s.lin.w_idx[2] = ld.w_attn2;
                        s.lin.n_blocks[0] = q_b; s.lin.n_blocks[1] = kv_b; s.lin.n_blocks[2] = kv_b;
                        s.lin.q_off[0] = 0u; s.lin.q_off[1] = h_blocks; s.lin.q_off[2] = 2u * h_blocks;
                        s.lin.out_off[0] = static_cast<uint32_t>(kGdnDenseOffAttnQproj);
                        s.lin.out_off[1] = static_cast<uint32_t>(kGdnDenseOffAttnKRaw);
                        s.lin.out_off[2] = static_cast<uint32_t>(kGdnDenseOffAttnVRaw);
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseOffNormed);
                        s.lin.k_elems = H;
                        s.lin.k_chunks = h_blocks;
                        s.lin.total_n_blocks = tot;
                        s.lin.splits = choose_m1_splits(tot, h_blocks);
                        s.lin.use_splitk = (s.lin.splits > 1u) ? 1u : 0u;
                    }
                }
                lds_barrier();
            } else if (stage == 1u) {
                if (ld.is_gdn != 0u) {
                    run_gdn_core_m1(args, ld, slot, s, cta, tid);
                    if (tid == 0u) {
                        const uint32_t k_e = args.gdn_val_heads * 128u;
                        s.lin.n_projs = 1u;
                        s.lin.w_idx[0] = ld.w_attn4;
                        s.lin.n_blocks[0] = h_blocks;
                        s.lin.q_off[0] = 0u;
                        s.lin.out_off[0] = 0u;
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseOffGdnGated);
                        s.lin.k_elems = k_e;
                        s.lin.k_chunks = k_e >> 7u;
                        s.lin.total_n_blocks = h_blocks;
                        s.lin.splits = choose_m1_splits(h_blocks, k_e >> 7u);
                        s.lin.use_splitk = 1u;
                    }
                } else {
                    run_attn_core_m1<kKvDType>(args, ld, slot, pos, s, cta, tid);
                    if (tid == 0u) {
                        const uint32_t k_e = args.q_heads * 256u;
                        s.lin.n_projs = 1u;
                        s.lin.w_idx[0] = ld.w_attn3;
                        s.lin.n_blocks[0] = h_blocks;
                        s.lin.q_off[0] = 0u;
                        s.lin.out_off[0] = 0u;
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseOffAttnGated);
                        s.lin.k_elems = k_e;
                        s.lin.k_chunks = k_e >> 7u;
                        s.lin.total_n_blocks = h_blocks;
                        s.lin.splits = choose_m1_splits(h_blocks, k_e >> 7u);
                        s.lin.use_splitk = 1u;
                    }
                }
                lds_barrier();
            } else if (stage == 2u) {
                const bf16_t* h_b = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffHiddenB);
                rmsnorm_and_prequant_m1(args, h_b, ld.p_post_norm, ld.w_mlp_gate, ld.w_mlp_up, 0u, 2u, h_blocks, cta, tid);
                grid_barrier(args.ctrl, s.base_epoch, tid);
                if (tid == 0u) {
                    const uint32_t ib = args.intermediate_size >> 7u;
                    const uint32_t tot = 2u * ib;
                    s.lin.n_projs = 2u;
                    s.lin.w_idx[0] = ld.w_mlp_gate; s.lin.w_idx[1] = ld.w_mlp_up; s.lin.w_idx[2] = 0u;
                    s.lin.n_blocks[0] = ib; s.lin.n_blocks[1] = ib; s.lin.n_blocks[2] = 0u;
                    s.lin.q_off[0] = 0u; s.lin.q_off[1] = h_blocks; s.lin.q_off[2] = 0u;
                    s.lin.out_off[0] = static_cast<uint32_t>(kGdnDenseOffFfnGate);
                    s.lin.out_off[1] = static_cast<uint32_t>(kGdnDenseOffFfnUp);
                    s.lin.out_off[2] = 0u;
                    s.lin.in_off = static_cast<uint32_t>(kGdnDenseOffNormed);
                    s.lin.k_elems = H;
                    s.lin.k_chunks = h_blocks;
                    s.lin.total_n_blocks = tot;
                    s.lin.splits = choose_m1_splits(tot, h_blocks);
                    s.lin.use_splitk = (s.lin.splits > 1u) ? 1u : 0u;
                }
                lds_barrier();
            } else {
                const uint32_t ib = args.intermediate_size >> 7u;
                const bf16_t* ffn_g = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffFfnGate);
                const bf16_t* ffn_u = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffFfnUp);
                bf16_t* swiglu_b = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffFfnSwiglu);
                const auto& w_dn = args.weights[ld.w_mlp_down];
                const uint32_t lane = tid & 31u;
                if (tid < 32u) {
                    for (uint32_t nb = cta; nb < ib; nb += kGrid) {
                        const uint32_t col0 = nb * 128u + lane * 4u;
                        auto swi = [&](uint32_t j) -> bf16_t {
                            const float g = bf16_ptr(ffn_g + col0 + j);
                            const float u = bf16_ptr(ffn_u + col0 + j);
                            return to_bf16((g / (1.0f + __expf(-g))) * u);
                        };
                        const bf16_t v0 = swi(0u);
                        const bf16_t v1 = swi(1u);
                        const bf16_t v2 = swi(2u);
                        const bf16_t v3 = swi(3u);
                        swiglu_b[col0 + 0u] = v0;
                        swiglu_b[col0 + 1u] = v1;
                        swiglu_b[col0 + 2u] = v2;
                        swiglu_b[col0 + 3u] = v3;
                        if (w_dn.format == kEncFp8) {
                            float qsc = 0.0f;
                            const uint32_t packed = quantize_128_chunk_fp8(
                                bf16_ptr(&v0), bf16_ptr(&v1), bf16_ptr(&v2), bf16_ptr(&v3),
                                lane, qsc);
                            reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes)[nb * 32u + lane] = packed;
                            if (lane == 0u) reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales)[nb] = qsc;
                        } else if (w_dn.format != kEncBf16) {
                            const uint16_t* suh = static_cast<const uint16_t*>(w_dn.payload.exl3.suh) + col0;
                            float qsc = 0.0f;
                            const uint32_t packed = quantize_128_chunk(
                                bf16_ptr(&v0) * f16_bits_to_f32(suh[0]),
                                bf16_ptr(&v1) * f16_bits_to_f32(suh[1]),
                                bf16_ptr(&v2) * f16_bits_to_f32(suh[2]),
                                bf16_ptr(&v3) * f16_bits_to_f32(suh[3]),
                                lane, qsc);
                            reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseOffQCodes)[nb * 32u + lane] = packed;
                            if (lane == 0u) reinterpret_cast<float*>(args.scratch + kGdnDenseOffQScales)[nb] = qsc;
                        }
                    }
                }
                if (tid == 0u) {
                    s.lin.n_projs = 1u;
                    s.lin.w_idx[0] = ld.w_mlp_down;
                    s.lin.n_blocks[0] = h_blocks;
                    s.lin.q_off[0] = 0u;
                    s.lin.out_off[0] = 0u;
                    s.lin.in_off = static_cast<uint32_t>(kGdnDenseOffFfnSwiglu);
                    s.lin.k_elems = args.intermediate_size;
                    s.lin.k_chunks = ib;
                    s.lin.total_n_blocks = h_blocks;
                    s.lin.splits = choose_m1_splits(h_blocks, ib);
                    s.lin.use_splitk = 1u;
                }
                grid_barrier(args.ctrl, s.base_epoch, tid);
            }

            {
                const uint32_t total_nb = s.lin.total_n_blocks;
                const uint32_t splits = s.lin.splits;
                const uint32_t k_elems = s.lin.k_elems;
                const uint32_t k_chunks = s.lin.k_chunks;
                const uint32_t use_splitk = s.lin.use_splitk;
                const uint32_t total_tasks = total_nb * splits;
                const uint32_t base_per = k_chunks / splits;
                const uint32_t rem = k_chunks % splits;
                const bf16_t* x_bf16 = reinterpret_cast<const bf16_t*>(args.scratch + s.lin.in_off);
                const uint32_t* qc_all = reinterpret_cast<const uint32_t*>(args.scratch + kGdnDenseOffQCodes);
                const float* qs_all = reinterpret_cast<const float*>(args.scratch + kGdnDenseOffQScales);
                float* yprime_split = reinterpret_cast<float*>(args.scratch + kGdnDenseOffYprime);

                for (uint32_t task = cta; task < total_tasks; task += kGrid) {
                    const uint32_t g_nb = task % total_nb;
                    const uint32_t sp = task / total_nb;
                    uint32_t proj = 0u;
                    uint32_t nb = g_nb;
                    if (nb >= s.lin.n_blocks[0]) {
                        nb -= s.lin.n_blocks[0];
                        proj = 1u;
                        if (nb >= s.lin.n_blocks[1]) {
                            nb -= s.lin.n_blocks[1];
                            proj = 2u;
                        }
                    }
                    const uint32_t kc0 = sp * base_per + (sp < rem ? sp : rem);
                    const uint32_t kc1 = kc0 + base_per + (sp < rem ? 1u : 0u);
                    const auto& w = args.weights[s.lin.w_idx[proj]];
                    const uint32_t q_off = s.lin.q_off[proj];

                    if (w.format == kEncBf16) {
                        gemv_bf16_block_f32(
                            static_cast<const bf16_t*>(w.payload.bf16.data), x_bf16, nb, k_elems, kc0, kc1,
                            s.u.exl3.accum, tid);
                    } else if (w.format == kEncFp8) {
                        gemv_fp8_prequant_f32(
                            static_cast<const uint8_t*>(w.payload.block.codes),
                            static_cast<const float*>(w.payload.block.scales),
                            w.payload.block.storage_scale_stride_bytes,
                            w.payload.block.weight_scale_group,
                            qc_all + q_off * 32u, qs_all + q_off,
                            nb, k_elems, kc0, kc1, s.u.exl3.accum, tid);
                    } else {
                        const uint32_t* trellis = nullptr;
                        uint32_t rate_x2 = 0u;
                        uint32_t local_nt_base = 0u;
                        bool nmajor = true;
                        resolve_exl3_block(w, nb, trellis, rate_x2, local_nt_base, nmajor);
                        gemv_exl3_prequant_f32(
                            nmajor, trellis, rate_x2, local_nt_base,
                            qc_all + q_off * 32u, qs_all + q_off,
                            w.rows, k_elems, kc0, kc1, s.u.exl3.accum, tid);
                    }

                    if (use_splitk != 0u) {
                        float* dst = yprime_split + static_cast<size_t>(sp * total_nb + g_nb) * 128u;
                        if (tid < 128u) dst[tid] = s.u.exl3.accum[tid];
                        lds_barrier();
                    } else {
                        bf16_t* dst = reinterpret_cast<bf16_t*>(args.scratch + s.lin.out_off[proj]) + nb * 128u;
                        if (w.format == kEncBf16 || w.format == kEncFp8) {
                            if (tid < 128u) dst[tid] = to_bf16(s.u.exl3.accum[tid]);
                            lds_barrier();
                        } else {
                            const uint16_t* svh = static_cast<const uint16_t*>(w.payload.exl3.svh) + nb * 128u;
                            rotate_out_128_bf16(s.u.exl3.accum, svh, dst, tid);
                        }
                    }
                }
            }
            grid_barrier(args.ctrl, s.base_epoch, tid);

            if (stage == 0u || stage == 2u) {
                if (s.lin.use_splitk != 0u) {
                    const uint32_t total_nb = s.lin.total_n_blocks;
                    const uint32_t splits = s.lin.splits;
                    const float* yprime_split = reinterpret_cast<const float*>(args.scratch + kGdnDenseOffYprime);
                    for (uint32_t g_nb = cta; g_nb < total_nb; g_nb += kGrid) {
                        uint32_t proj = 0u;
                        uint32_t nb = g_nb;
                        if (nb >= s.lin.n_blocks[0]) {
                            nb -= s.lin.n_blocks[0];
                            proj = 1u;
                            if (nb >= s.lin.n_blocks[1]) {
                                nb -= s.lin.n_blocks[1];
                                proj = 2u;
                            }
                        }
                        if (tid < 128u) {
                            float sum = 0.0f;
                            for (uint32_t sp = 0u; sp < splits; ++sp) {
                                sum += yprime_split[static_cast<size_t>(sp * total_nb + g_nb) * 128u + tid];
                            }
                            s.u.exl3.accum[tid] = sum;
                        }
                        lds_barrier();
                        const auto& w = args.weights[s.lin.w_idx[proj]];
                        bf16_t* dst = reinterpret_cast<bf16_t*>(args.scratch + s.lin.out_off[proj]) + nb * 128u;
                        if (w.format == kEncBf16 || w.format == kEncFp8) {
                            if (tid < 128u) dst[tid] = to_bf16(s.u.exl3.accum[tid]);
                            lds_barrier();
                        } else {
                            const uint16_t* svh = static_cast<const uint16_t*>(w.payload.exl3.svh) + nb * 128u;
                            rotate_out_128_bf16(s.u.exl3.accum, svh, dst, tid);
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                }
            } else if (stage == 1u) {
                reduce_splitk_residual_norm_m1(
                    args, s.lin.w_idx[0], h_blocks, s.lin.splits,
                    reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffHiddenA),
                    reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffHiddenB),
                    nullptr, nullptr, true, s, cta, tid);
                grid_barrier(args.ctrl, s.base_epoch, tid);
            } else {
                const bool is_last = (li + 1u == args.layer_count);
                bf16_t* tap_ptr = (ld.tap_index < kGdnDenseMaxTaps) ? args.tap_outputs[ld.tap_index] : nullptr;
                bf16_t* final_ptr = is_last ? args.final_hidden_out : nullptr;
                reduce_splitk_residual_norm_m1(
                    args, s.lin.w_idx[0], h_blocks, s.lin.splits,
                    reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseOffHiddenB),
                    reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseOffHiddenA),
                    tap_ptr, final_ptr, !is_last, s, cta, tid);
                if (!is_last) {
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                }
            }
        }
    }
}

bool check_gdn_dense_coop_support() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    auto fits = [&](auto kernel) {
        int blocks = 0;
        return hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kThreads, 0) == hipSuccess &&
               blocks > 0 && static_cast<uint64_t>(blocks) * prop.multiProcessorCount >= kGrid;
    };
    const bool ok = hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        ::shelf::gpu::supports_128_cta_megakernel(prop) && prop.multiProcessorCount > 0 &&
        fits(gdn_dense_decode_megakernel_kernel<KVCacheDType::BF16>) &&
        fits(gdn_dense_decode_megakernel_kernel<KVCacheDType::FP8_E4M3>) &&
        fits(gdn_dense_decode_megakernel_kernel<KVCacheDType::ROTG4>);
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

}

bool gdn_dense_megakernel_supported() {
    return check_gdn_dense_coop_support();
}

hipError_t launch_gdn_dense_megakernel(const GdnDenseMegakernelArgs& args, hipStream_t stream) {
    GdnDenseMegakernelArgs a = args;
    void* params[1] = {&a};
    const dim3 grid(kGdnDenseGrid, 1u, 1u);
    const dim3 block(kGdnDenseThreads, 1u, 1u);
    const void* fn = nullptr;
    if (args.kv_dtype == KVCacheDType::ROTG4) {
        fn = reinterpret_cast<const void*>(&gdn_dense_decode_megakernel_kernel<KVCacheDType::ROTG4>);
    } else if (args.kv_dtype == KVCacheDType::FP8_E4M3) {
        fn = reinterpret_cast<const void*>(&gdn_dense_decode_megakernel_kernel<KVCacheDType::FP8_E4M3>);
    } else {
        fn = reinterpret_cast<const void*>(&gdn_dense_decode_megakernel_kernel<KVCacheDType::BF16>);
    }
    return hipLaunchCooperativeKernel(fn, grid, block, params, 0u, stream);
}

}
