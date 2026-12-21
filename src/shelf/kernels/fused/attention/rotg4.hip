#include <shelf/kernels/fused/attention/rotg4.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/detail/attention_paged_common.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cfloat>

namespace shelf::kernel {
namespace {

using namespace detail::rotg4;

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

inline constexpr uint32_t kRotG4MaxSplits = 128u;
inline constexpr uint32_t kRotG4PartialFloats = 258u;
inline constexpr uint32_t kRotG4PartialFloats128 = 130u;
inline constexpr uint32_t kRotG4WmmaQueries = 16u;
inline constexpr uint32_t kRotG4WmmaThreads = 128u;
inline constexpr uint32_t kRotG4WmmaTileTokens = 16u;
inline constexpr float kRotG4Log2E = 1.4426950408889634f;
inline constexpr float kRotG4Ln2 = 0.6931471805599453f;

__device__ __forceinline__ void rotg4_wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ float rotg4_fast_exp2(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ _Float16 rotg4_bits_to_f16(uint16_t bits) {
    return __builtin_bit_cast(_Float16, bits);
}

__device__ __forceinline__ uint16_t rotg4_shfl_lut(int lut_reg, uint32_t idx) {
    return static_cast<uint16_t>(__shfl(lut_reg, static_cast<int>(idx), 32));
}

template <uint32_t kKBits, bool kQsa>
__global__ __launch_bounds__(kRotG4WmmaThreads)
void rotg4_split_wmma(
    PagedAttentionCommonArgs args,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* __restrict__ partials,
    uint32_t splits,
    uint32_t q_head_base,
    uint32_t q_per_kv_total,
    const uint8_t* __restrict__ k_host_pool,
    const uint8_t* __restrict__ v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    __shared__ union {
        _Float16 q_lds[16][256];
        struct {
            _Float16 k_tile[16][264];
            _Float16 v_tile[16][264];
            float scores_w[4][16][16];
            _Float16 p_tile[16][16];
        } kv;
    } s;
    __shared__ float k_svec[16];
    __shared__ float v_svec[16];
    __shared__ uint32_t tile_pos[16];
    __shared__ uint32_t tile_vis[16];
    __shared__ uint32_t tile_any_vis;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint32_t split = static_cast<uint32_t>(blockIdx.x) % splits;
    const uint32_t task = static_cast<uint32_t>(blockIdx.x) / splits;
    const uint32_t kv_head = task % args.kv_heads;
    const uint32_t row = task / args.kv_heads;
    if (row >= args.rows) return;

    const uint32_t group_heads =
        (q_per_kv_total - q_head_base < kRotG4WmmaQueries)
            ? (q_per_kv_total - q_head_base)
            : kRotG4WmmaQueries;

    const uint32_t slot = args.row_sequence_slots[row];
    const bool row_valid = (slot < args.max_sequences);
    uint32_t visible = 0u;
    uint32_t committed_end = 0u;
    uint32_t ancestor_begin = 0u;
    const uint32_t* block_table = nullptr;
    if (row_valid) {
        block_table = args.block_tables +
            static_cast<uint64_t>(slot) * args.block_table_stride;
        if (args.tree_anc_offsets == nullptr) {
            visible = args.row_positions[row] + 1u;
        } else {
            committed_end = (args.tree_committed_end_rows != nullptr)
                ? args.tree_committed_end_rows[row]
                : args.tree_committed_end;
            ancestor_begin = args.tree_anc_offsets[row];
            const uint32_t ancestor_count =
                args.tree_anc_offsets[row + 1u] - ancestor_begin;
            visible = committed_end + ancestor_count;
        }
    }

    // 1. Q ベクトルを RHT-256 変換して LDS q_lds へ格納し、各 wave の Q fragment へ読込
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t q_idx = qi * 4u + wave;
        if (q_idx < group_heads && row_valid) {
            const uint32_t global_qh =
                kv_head * q_per_kv_total + q_head_base + q_idx;
            const bf16_t* q_ptr = args.q +
                static_cast<uint64_t>(row) * args.q_row_stride +
                static_cast<uint64_t>(global_qh) * 256u + lane * 8u;
            float qx[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float v = __bfloat162float(__ushort_as_bfloat16(q_ptr[j].data));
                qx[j] = v * sign_of(lane * 8u + j, kSaltKQ);
            }
            wht32_warp(qx, lane);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                s.q_lds[q_idx][lane * 8u + j] = static_cast<_Float16>(qx[j]);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                s.q_lds[q_idx][lane * 8u + j] = static_cast<_Float16>(0.0f);
            }
        }
    }
    __syncthreads();

    f16x8_t q_frag[4];
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        const uint32_t d_base = (wave * 4u + ks) * 16u;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            q_frag[ks][e] = s.q_lds[lo][d_base + hi * 4u + e];
            q_frag[ks][4u + e] = s.q_lds[lo][d_base + hi * 4u + 8u + e];
        }
    }
    __syncthreads();

    f32x8_t o_acc[4]{};
    float m_run[8];
    float l_run[8];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        m_run[e] = -1e30f;
        l_run[e] = 0.0f;
    }

    const uint32_t q_pos = row_valid ? args.row_positions[row] : 0u;
    const uint32_t min_pos =
        (row_valid && args.sliding_window != 0u && q_pos + 1u > args.sliding_window)
            ? (q_pos + 1u - args.sliding_window)
            : 0u;
    const uint32_t active_begin =
        (args.tree_anc_offsets == nullptr) ? min_pos : 0u;
    const uint32_t active_count =
        (visible > active_begin) ? (visible - active_begin) : 0u;
    const uint32_t tokens_per_split =
        ((active_count + splits - 1u) / splits + (kRotG4WmmaTileTokens - 1u)) &
        ~(kRotG4WmmaTileTokens - 1u);
    const uint32_t kv_begin = active_begin + split * tokens_per_split;
    const uint32_t kv_end_raw = kv_begin + tokens_per_split;
    const uint32_t kv_end = (kv_end_raw < visible) ? kv_end_raw : visible;

    const uint8_t* mask_row = nullptr;
    if constexpr (kQsa) {
        if (args.block_mask != nullptr) {
            mask_row = args.block_mask +
                static_cast<uint64_t>(row) * args.mask_stride;
        }
    }

    const uint32_t vram_pages =
        vram_num_pages != 0u ? vram_num_pages : args.num_pages;
    const uint64_t vecs_per_layer =
        static_cast<uint64_t>(vram_pages) * args.page_tokens * args.kv_heads;
    const uint64_t layer_vec_base =
        static_cast<uint64_t>(args.layer) * vecs_per_layer;
    const uint64_t host_vecs_per_layer =
        static_cast<uint64_t>(host_num_pages) * args.page_tokens * args.kv_heads;
    const uint64_t host_layer_vec_base =
        static_cast<uint64_t>(args.layer) * host_vecs_per_layer;
    const uint64_t sink_elems_tok = static_cast<uint64_t>(args.kv_heads) * 256u;
    const uint64_t sink_elems_slot =
        static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
    const uint64_t sink_elems_layer =
        static_cast<uint64_t>(sink_slots) * sink_elems_slot;
    const uint64_t sink_layer_base =
        static_cast<uint64_t>(args.layer) * sink_elems_layer;

    constexpr uint32_t kKSlotBytes = (kKBits == 5u) ? 168u : 136u;
    constexpr uint32_t kVSlotBytes = 136u;

    for (uint32_t tile0 = kv_begin; tile0 < kv_end; tile0 += kRotG4WmmaTileTokens) {
        if (tid < kRotG4WmmaTileTokens) {
            const uint32_t k_idx = tile0 + tid;
            bool vis = (k_idx < kv_end) && row_valid;
            uint32_t pos = 0u;
            if (vis) {
                pos = (args.tree_anc_offsets == nullptr || k_idx < committed_end)
                    ? k_idx
                    : args.tree_anc_positions[ancestor_begin + (k_idx - committed_end)];
                if (pos < min_pos) vis = false;
                if constexpr (kQsa) {
                    if (vis && mask_row != nullptr) {
                        const uint32_t blk = pos >> args.mask_block_shift;
                        vis = (blk < args.mask_blocks) &&
                              (((mask_row[blk >> 3u] >> (blk & 7u)) & 1u) != 0u);
                    }
                }
            }
            tile_pos[tid] = pos;
            tile_vis[tid] = vis ? 1u : 0u;
        }
        __syncthreads();

        if constexpr (kQsa) {
            if (tid == 0u) {
                uint32_t any_v = 0u;
#pragma unroll
                for (uint32_t t = 0u; t < 16u; ++t) any_v |= tile_vis[t];
                tile_any_vis = any_v;
            }
            __syncthreads();
            if (tile_any_vis == 0u) continue;
        }

        const uint32_t g = lane >> 2u;
        // 2. 4 waves で 16 トークンの K/V を並列デコード（Sink-16 は FP16 直接コピー）
#pragma unroll
        for (uint32_t iter = 0u; iter < 4u; ++iter) {
            const uint32_t t = iter * 4u + wave;
            const bool tvis = (tile_vis[t] != 0u);
            uint16_t kh_out[8]{};
            uint16_t vh_out[8]{};
            if (tvis) {
                const uint32_t pos = tile_pos[t];
                const uint32_t pg_idx = pos / args.page_tokens;
                const uint32_t tok_in_pg = pos % args.page_tokens;
                const uint32_t phys = (pg_idx < args.block_table_stride)
                    ? block_table[pg_idx]
                    : args.num_pages;
                uint32_t sid = 0xFFFFFFFFu;
                if (format.sink_tokens > 0u && pos < format.sink_tokens &&
                    page_sink_ids != nullptr && sink_slots > 0u &&
                    phys < args.num_pages && tok_in_pg < sink_slot_tokens) {
                    sid = page_sink_ids[phys];
                }
                if (sid < sink_slots && k_sink_pool != nullptr && v_sink_pool != nullptr) {
                    const uint64_t soff = sink_layer_base +
                        static_cast<uint64_t>(sid) * sink_elems_slot +
                        static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                        static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
                    __builtin_memcpy(kh_out, k_sink_pool + soff, sizeof(kh_out));
                    __builtin_memcpy(vh_out, v_sink_pool + soff, sizeof(vh_out));
                    if (lane == 0u) {
                        k_svec[t] = 1.0f;
                        v_svec[t] = 1.0f;
                    }
                } else if (phys < args.num_pages) {
                    const bool is_host =
                        (k_host_pool != nullptr && v_host_pool != nullptr && phys >= vram_pages);
                    const uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
                    const uint64_t global_vec = (is_host ? host_layer_vec_base : layer_vec_base) +
                        ((static_cast<uint64_t>(local_phys) * args.page_tokens + tok_in_pg) *
                         args.kv_heads) +
                        kv_head;
                    const uint8_t* k_slot =
                        (is_host ? k_host_pool : k_pool) + global_vec * kKSlotBytes;
                    const uint8_t* v_slot =
                        (is_host ? v_host_pool : v_pool) + global_vec * kVSlotBytes;

                    // K 復号
                    const uint64_t khdr = load_rotg4_hdr(k_slot, kKSlotBytes);
                    const uint32_t kmode = unpack_rotg4_mode(khdr);
                    if (lane == 0u) k_svec[t] = unpack_rotg4_eff_svec(khdr);
                    const __half krg = make_rg_scale_f16(unpack_rotg4_rg(khdr, g), kmode);
                    const uint32_t kw4 = reinterpret_cast<const uint32_t*>(k_slot)[lane];
                    if constexpr (kKBits == 5u) {
                        const uint32_t msb_w =
                            reinterpret_cast<const uint32_t*>(k_slot + 128u)[g];
                        const uint32_t msb8 = (msb_w >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t c5 =
                                ((kw4 >> (j * 4u)) & 0xFu) | (((msb8 >> j) & 1u) << 4u);
                            kh_out[j] = __half_as_ushort(
                                __hmul(__ushort_as_half(kG5F16[c5]), krg));
                        }
                    } else {
                        const uint16_t* lut_k = (kmode != 0u) ? kM4OddF16 : kG4F16;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t c4 = (kw4 >> (j * 4u)) & 0xFu;
                            kh_out[j] = __half_as_ushort(
                                __hmul(__ushort_as_half(lut_k[c4]), krg));
                        }
                    }

                    // V 復号（4-bit Adaptive Gauss4/MidRise16）
                    const uint64_t vhdr = load_rotg4_hdr(v_slot, kVSlotBytes);
                    const uint32_t vmode = unpack_rotg4_mode(vhdr);
                    if (lane == 0u) v_svec[t] = unpack_rotg4_eff_svec(vhdr);
                    const __half vrg = make_rg_scale_f16(unpack_rotg4_rg(vhdr, g), vmode);
                    const uint32_t vw4 = reinterpret_cast<const uint32_t*>(v_slot)[lane];
                    const uint16_t* lut_v = (vmode != 0u) ? kM4OddF16 : kG4F16;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t c4 = (vw4 >> (j * 4u)) & 0xFu;
                        vh_out[j] = __half_as_ushort(
                            __hmul(__ushort_as_half(lut_v[c4]), vrg));
                    }
                } else if (lane == 0u) {
                    k_svec[t] = 0.0f;
                    v_svec[t] = 0.0f;
                }
            } else if (lane == 0u) {
                k_svec[t] = 0.0f;
                v_svec[t] = 0.0f;
            }
            __builtin_memcpy(&s.kv.k_tile[t][lane * 8u], kh_out, sizeof(kh_out));
            __builtin_memcpy(&s.kv.v_tile[t][lane * 8u], vh_out, sizeof(vh_out));
        }
        __syncthreads();

        // 3. Q @ K^T（各 wave が 64 K-dim を担当し scores_w へ部分和出力）
        f32x8_t s_acc{};
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t d_base = (wave * 4u + ks) * 16u;
            f16x8_t kf;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                kf[e] = s.kv.k_tile[lo][d_base + hi * 4u + e];
                kf[4u + e] = s.kv.k_tile[lo][d_base + hi * 4u + 8u + e];
            }
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                q_frag[ks], kf, s_acc);
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s.kv.scores_w[wave][hi * 8u + e][lo] = s_acc[e];
        }
        __syncthreads();

        // 4. Online Softmax + V スケール折りたたみ（P へ v_svec を掛けて p_tile 格納）
        const bool tok_ok = (tile_vis[lo] != 0u);
        const float kscale = args.scale * k_svec[lo];
        const float vscale = v_svec[lo];
        f16x8_t p_local;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t q_row = hi * 8u + e;
            const float sc_raw =
                s.kv.scores_w[0][q_row][lo] + s.kv.scores_w[1][q_row][lo] +
                s.kv.scores_w[2][q_row][lo] + s.kv.scores_w[3][q_row][lo];
            const float sc = tok_ok ? (sc_raw * kscale) : -1e30f;

            float m_tile = sc;
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 8, 32));

            const float m_new = fmaxf(m_run[e], m_tile);
            const float alpha = (m_run[e] > -1e29f)
                ? ((m_tile > -1e29f) ? expf(m_run[e] - m_new) : 1.0f)
                : 0.0f;
            const float p = tok_ok ? expf(sc - m_new) : 0.0f;

            float l_tile = p;
            l_tile += __shfl_xor(l_tile, 1, 32);
            l_tile += __shfl_xor(l_tile, 2, 32);
            l_tile += __shfl_xor(l_tile, 4, 32);
            l_tile += __shfl_xor(l_tile, 8, 32);

            l_run[e] = l_run[e] * alpha + l_tile;
            m_run[e] = m_new;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                o_acc[ns][e] *= alpha;
            }
            p_local[e] = static_cast<_Float16>(p * vscale);
        }
        if (wave == 0u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s.kv.p_tile[hi * 8u + e][lo] = p_local[e];
            }
        }
        __syncthreads();

        // 5. P @ V（各 wave が 64 output-dim を更新）
        f16x8_t pf;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            pf[e] = s.kv.p_tile[lo][hi * 4u + e];
            pf[4u + e] = s.kv.p_tile[lo][hi * 4u + 8u + e];
        }
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t d_base = (wave * 4u + ns) * 16u;
            f16x8_t vf;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                vf[e] = s.kv.v_tile[hi * 4u + e][d_base + lo];
                vf[4u + e] = s.kv.v_tile[hi * 4u + 8u + e][d_base + lo];
            }
            o_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                pf, vf, o_acc[ns]);
        }
        __syncthreads();
    }

    // 6. partials[row, global_qh, split] へ書出し（l==0 の split も安全にゼロ書出し）
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t q_local = hi * 8u + e;
        if (q_local < group_heads) {
            const uint32_t global_qh =
                kv_head * q_per_kv_total + q_head_base + q_local;
            float* dst = partials +
                ((static_cast<uint64_t>(row) * args.q_heads + global_qh) * splits +
                 split) *
                    kRotG4PartialFloats;
            if (wave == 0u && lo == 0u) {
                dst[0] = m_run[e];
                dst[1] = l_run[e];
            }
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                dst[2u + wave * 64u + ns * 16u + lo] = o_acc[ns][e];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void rotg4_reduce(
    PagedAttentionCommonArgs args,
    const float* __restrict__ partials,
    uint32_t splits) {
    __shared__ float shared[256];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t job = static_cast<uint32_t>(blockIdx.x);
    const uint32_t q_head = job % args.q_heads;
    const uint32_t row = job / args.q_heads;
    if (row >= args.rows) return;

    const float* base = partials +
        static_cast<uint64_t>(job) * splits * kRotG4PartialFloats;

    float m_max = -1e30f;
    float l_total = 0.0f;
    float o_sum = 0.0f;
    for (uint32_t sp = 0u; sp < splits; ++sp) {
        const float* p = base + static_cast<uint64_t>(sp) * kRotG4PartialFloats;
        const float m_sp = p[0];
        const float l_sp = p[1];
        if (l_sp <= 0.0f || m_sp <= -1e29f) continue;
        const float o_sp = p[2u + tid];
        if (l_total == 0.0f) {
            m_max = m_sp;
            l_total = l_sp;
            o_sum = o_sp;
        } else {
            const float m_new = fmaxf(m_max, m_sp);
            const float a_old = expf(m_max - m_new);
            const float a_sp = expf(m_sp - m_new);
            o_sum = o_sum * a_old + o_sp * a_sp;
            l_total = l_total * a_old + l_sp * a_sp;
            m_max = m_new;
        }
    }

    float val = (l_total > 0.0f) ? (o_sum / l_total) : 0.0f;
    for (uint32_t half = 1u; half < 256u; half <<= 1u) {
        shared[tid] = val;
        __syncthreads();
        const float other = shared[tid ^ half];
        __syncthreads();
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
    val = (val * kInvSqrt256) * sign_of(tid, kSaltVO);

    const uint64_t out_idx =
        static_cast<uint64_t>(row) * args.output_row_stride +
        static_cast<uint64_t>(q_head) * 256u + tid;
    if (args.output_dtype == PagedAttentionOutputDType::F32) {
        static_cast<float*>(args.output)[out_idx] = val;
    } else {
        static_cast<bf16_t*>(args.output)[out_idx] =
            bf16_t{__bfloat16_as_ushort(__float2bfloat16(val))};
    }
}

template <uint32_t kKBits>
__global__ __launch_bounds__(kRotG4WmmaThreads)
void rotg4_split_wmma_128(
    PagedAttentionCommonArgs args,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* __restrict__ partials,
    uint32_t splits,
    uint32_t q_head_base,
    uint32_t q_per_kv_total,
    const uint8_t* __restrict__ k_host_pool,
    const uint8_t* __restrict__ v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    __shared__ union {
        _Float16 q_lds[16][128];
        short v_lds[4][64][20];
        float merge[4][16][16];
    } s;
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint32_t split = static_cast<uint32_t>(blockIdx.x) % splits;
    const uint32_t task = static_cast<uint32_t>(blockIdx.x) / splits;
    const uint32_t kv_head = task % args.kv_heads;
    const uint32_t row = task / args.kv_heads;
    if (row >= args.rows) return;

    const uint32_t group_heads =
        (q_per_kv_total - q_head_base < kRotG4WmmaQueries)
            ? (q_per_kv_total - q_head_base)
            : kRotG4WmmaQueries;

    const uint32_t slot = args.row_sequence_slots[row];
    const bool row_valid = (slot < args.max_sequences);
    uint32_t visible = 0u;
    uint32_t committed_end = 0u;
    uint32_t ancestor_begin = 0u;
    const uint32_t* block_table = nullptr;
    if (row_valid) {
        block_table = args.block_tables +
            static_cast<uint64_t>(slot) * args.block_table_stride;
        if (args.tree_anc_offsets == nullptr) {
            visible = args.row_positions[row] + 1u;
        } else {
            committed_end = (args.tree_committed_end_rows != nullptr)
                ? args.tree_committed_end_rows[row]
                : args.tree_committed_end;
            ancestor_begin = args.tree_anc_offsets[row];
            const uint32_t ancestor_count =
                args.tree_anc_offsets[row + 1u] - ancestor_begin;
            visible = committed_end + ancestor_count;
        }
    }

#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t q_idx = qi * 4u + wave;
        if (q_idx < group_heads && row_valid) {
            const uint32_t global_qh =
                kv_head * q_per_kv_total + q_head_base + q_idx;
            const bf16_t* q_ptr = args.q +
                static_cast<uint64_t>(row) * args.q_row_stride +
                static_cast<uint64_t>(global_qh) * 128u + lane * 4u;
            float qx[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float v = __bfloat162float(__ushort_as_bfloat16(q_ptr[j].data));
                qx[j] = v * sign_of(lane * 4u + j, kSaltKQ);
            }
            wht128_warp(qx, lane);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                s.q_lds[q_idx][lane * 4u + j] = static_cast<_Float16>(qx[j]);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                s.q_lds[q_idx][lane * 4u + j] = static_cast<_Float16>(0.0f);
            }
        }
    }
    __syncthreads();

    f16x8_t q_frag[8];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint32_t d_base = ks * 16u;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            q_frag[ks][e] = s.q_lds[lo][d_base + hi * 4u + e];
            q_frag[ks][4u + e] = s.q_lds[lo][d_base + hi * 4u + 8u + e];
        }
    }
    __syncthreads();

    const int lut5_reg = (kKBits == 5u) ? static_cast<int>(kG5F16[lane]) : 0;
    const int lut4_reg =
        static_cast<int>((lane < 16u) ? kG4F16[lane] : kM4OddF16[lane - 16u]);

    f32x8_t o_acc[8]{};
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t q_pos = row_valid ? args.row_positions[row] : 0u;
    const uint32_t min_pos =
        (row_valid && args.sliding_window != 0u && q_pos + 1u > args.sliding_window)
            ? (q_pos + 1u - args.sliding_window)
            : 0u;
    const float scale_log2e = args.scale * kRotG4Log2E;

    const uint32_t vram_pages =
        vram_num_pages != 0u ? vram_num_pages : args.num_pages;
    const uint64_t vecs_per_layer =
        static_cast<uint64_t>(vram_pages) * args.page_tokens * args.kv_heads;
    const uint64_t layer_vec_base =
        static_cast<uint64_t>(args.layer) * vecs_per_layer;
    const uint64_t host_vecs_per_layer =
        static_cast<uint64_t>(host_num_pages) * args.page_tokens * args.kv_heads;
    const uint64_t host_layer_vec_base =
        static_cast<uint64_t>(args.layer) * host_vecs_per_layer;
    const uint64_t sink_elems_tok = static_cast<uint64_t>(args.kv_heads) * 128u;
    const uint64_t sink_elems_slot =
        static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
    const uint64_t sink_elems_layer =
        static_cast<uint64_t>(sink_slots) * sink_elems_slot;
    const uint64_t sink_layer_base =
        static_cast<uint64_t>(args.layer) * sink_elems_layer;

    constexpr uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
    constexpr uint32_t kVSlotBytes = 72u;

    auto process_softmax_and_pf = [&](f32x8_t scores, float k_svec_lo, float v_svec_lo,
                                      uint32_t vis_mask, f16x8_t& pf_out) {
        const float k_svec_scaled = k_svec_lo * scale_log2e;
        float vs_t[8];
        float m_tile = -1e30f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hi * 8u + e;
            const float ks_t = __shfl(k_svec_scaled, static_cast<int>(t), 32);
            vs_t[e] = __shfl(v_svec_lo, static_cast<int>(t), 32);
            const bool tok_ok = ((vis_mask >> t) & 1u) != 0u;
            scores[e] = tok_ok ? (scores[e] * ks_t) : -1e30f;
            m_tile = fmaxf(m_tile, scores[e]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (m_run > -1e29f)
            ? ((m_tile > -1e29f) ? ((m_new == m_run) ? 1.0f : rotg4_fast_exp2(m_run - m_new))
                                 : 1.0f)
            : 0.0f;

        float l_sub = 0.0f;
        short p_h[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float p = (scores[e] > -1e29f) ? rotg4_fast_exp2(scores[e] - m_new) : 0.0f;
            l_sub += p;
            p_h[e] = __builtin_bit_cast(short, static_cast<_Float16>(p * vs_t[e]));
        }
        const float l_tile = l_sub + __shfl_xor(l_sub, 16, 32);
        l_run = l_run * alpha + l_tile;
        m_run = m_new;
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            o_acc[ns] *= alpha;
        }
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const int other = __shfl_xor(static_cast<int>(hi != 0u ? p_h[e] : p_h[e + 4u]), 16, 32);
            pf_out[e] = __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? other : p_h[e]));
            pf_out[4u + e] =
                __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? p_h[e + 4u] : other));
        }
    };

    auto process_quant_page = [&](const uint8_t* k_base_page, const uint8_t* v_base_page, bool tvis) {
        const uint32_t vis_mask = static_cast<uint32_t>(__ballot(tvis)) & 0xFFFFu;
        if (vis_mask == 0u) return;
        const uint32_t first_valid = static_cast<uint32_t>(__ffs(vis_mask) - 1);
        const uint32_t safe_lo = tvis ? lo : first_valid;
        const uint64_t tok_vec = static_cast<uint64_t>(safe_lo) * args.kv_heads;
        const uint8_t* k_slot = k_base_page + tok_vec * kKSlotBytes;
        const uint8_t* v_slot = v_base_page + tok_vec * kVSlotBytes;

        const uint64_t khdr = load_rotg4_hdr(k_slot, kKSlotBytes);
        uint32_t kmsb[4]{};
        if constexpr (kKBits == 5u) {
            const uint2* mp2 = reinterpret_cast<const uint2*>(k_slot + 64u);
            const uint2 m0 = mp2[0];
            const uint2 m1 = mp2[1];
            kmsb[0] = m0.x;
            kmsb[1] = m0.y;
            kmsb[2] = m1.x;
            kmsb[3] = m1.y;
        }
        const uint32_t kmode = unpack_rotg4_mode(khdr);
        const float k_svec_lo = tvis ? unpack_rotg4_eff_svec(khdr) : 0.0f;
        _Float16 krg_f16[4];
#pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            krg_f16[g] = rotg4_bits_to_f16(__half_as_ushort(
                make_rg_scale_f16(unpack_rotg4_rg(khdr, g), kmode)));
        }

        const uint64_t vhdr = load_rotg4_hdr(v_slot, kVSlotBytes);
        const float v_svec_lo = tvis ? unpack_rotg4_eff_svec(vhdr) : 0.0f;

        f32x8_t scores{};
        const uint32_t kmode_off = kmode << 4u;
        const uint2* kp2 = reinterpret_cast<const uint2*>(k_slot);
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint2 kw_pair = kp2[ks];
            const uint32_t g = ks >> 1u;
            const f16x2_t rg2 = {krg_f16[g], krg_f16[g]};
            const uint32_t nib_a = (kw_pair.x >> (hi * 16u)) & 0xFFFFu;
            const uint32_t nib_b = (kw_pair.y >> (hi * 16u)) & 0xFFFFu;
            f16x8_t kf;
            if constexpr (kKBits == 5u) {
                const uint32_t m_word = kmsb[g];
                const uint32_t ma = (m_word >> (((ks & 1u) * 4u + hi) * 4u)) & 0xFu;
                const uint32_t mb = (m_word >> (((ks & 1u) * 4u + 2u + hi) * 4u)) & 0xFu;
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t c0 = ((nib_a >> (p * 8u)) & 0xFu) | (((ma >> (p * 2u)) & 1u) << 4u);
                    const uint32_t c1 = ((nib_a >> (p * 8u + 4u)) & 0xFu) | (((ma >> (p * 2u + 1u)) & 1u) << 4u);
                    const f16x2_t v01 = f16x2_t{rotg4_bits_to_f16(rotg4_shfl_lut(lut5_reg, c0)),
                                                rotg4_bits_to_f16(rotg4_shfl_lut(lut5_reg, c1))} *
                                        rg2;
                    kf[p * 2u] = v01[0];
                    kf[p * 2u + 1u] = v01[1];
                }
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t c0 = ((nib_b >> (p * 8u)) & 0xFu) | (((mb >> (p * 2u)) & 1u) << 4u);
                    const uint32_t c1 = ((nib_b >> (p * 8u + 4u)) & 0xFu) | (((mb >> (p * 2u + 1u)) & 1u) << 4u);
                    const f16x2_t v01 = f16x2_t{rotg4_bits_to_f16(rotg4_shfl_lut(lut5_reg, c0)),
                                                rotg4_bits_to_f16(rotg4_shfl_lut(lut5_reg, c1))} *
                                        rg2;
                    kf[4u + p * 2u] = v01[0];
                    kf[4u + p * 2u + 1u] = v01[1];
                }
            } else {
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t c0 = ((nib_a >> (p * 8u)) & 0xFu) | kmode_off;
                    const uint32_t c1 = ((nib_a >> (p * 8u + 4u)) & 0xFu) | kmode_off;
                    const f16x2_t v01 = f16x2_t{rotg4_bits_to_f16(rotg4_shfl_lut(lut4_reg, c0)),
                                                rotg4_bits_to_f16(rotg4_shfl_lut(lut4_reg, c1))} *
                                        rg2;
                    kf[p * 2u] = v01[0];
                    kf[p * 2u + 1u] = v01[1];
                }
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t c0 = ((nib_b >> (p * 8u)) & 0xFu) | kmode_off;
                    const uint32_t c1 = ((nib_b >> (p * 8u + 4u)) & 0xFu) | kmode_off;
                    const f16x2_t v01 = f16x2_t{rotg4_bits_to_f16(rotg4_shfl_lut(lut4_reg, c0)),
                                                rotg4_bits_to_f16(rotg4_shfl_lut(lut4_reg, c1))} *
                                        rg2;
                    kf[4u + p * 2u] = v01[0];
                    kf[4u + p * 2u + 1u] = v01[1];
                }
            }
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[ks], scores);
        }

        f16x8_t pf;
        process_softmax_and_pf(scores, k_svec_lo, v_svec_lo, vis_mask, pf);

        const uint32_t vmode = unpack_rotg4_mode(vhdr);
        const uint32_t vmode_off = vmode << 4u;
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint2* vp = reinterpret_cast<const uint2*>(v_slot + h * 32u + hi * 16u);
            const uint2 va = vp[0];
            const uint2 vb = vp[1];
            const uint32_t vw[4] = {va.x, va.y, vb.x, vb.y};
            const _Float16 vrg = rotg4_bits_to_f16(__half_as_ushort(
                make_rg_scale_f16(unpack_rotg4_rg(vhdr, h * 2u + hi), vmode)));
            const f16x2_t rg2 = {vrg, vrg};
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t word = vw[w];
#pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t c0 = ((word >> (p * 8u)) & 0xFu) | vmode_off;
                    const uint32_t c1 = ((word >> (p * 8u + 4u)) & 0xFu) | vmode_off;
                    const f16x2_t v01 = f16x2_t{rotg4_bits_to_f16(rotg4_shfl_lut(lut4_reg, c0)),
                                                rotg4_bits_to_f16(rotg4_shfl_lut(lut4_reg, c1))} *
                                        rg2;
                    const _Float16 v0 = v01[0];
                    const _Float16 v1 = v01[1];
                    s.v_lds[wave][hi * 32u + w * 8u + p * 2u][lo] = __builtin_bit_cast(short, v0);
                    s.v_lds[wave][hi * 32u + w * 8u + p * 2u + 1u][lo] =
                        __builtin_bit_cast(short, v1);
                }
            }
            rotg4_wave_lds_fence();
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const short* vrow = &s.v_lds[wave][ns * 16u + lo][0];
                const uint2 v_a = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                const uint2 v_b = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                const f16x8_t vf =
                    __builtin_bit_cast(f16x8_t, make_uint4(v_a.x, v_a.y, v_b.x, v_b.y));
                o_acc[h * 4u + ns] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, o_acc[h * 4u + ns]);
            }
            rotg4_wave_lds_fence();
        }
    };

    auto process_sink_page = [&](uint32_t sid, bool tvis) {
        const uint32_t vis_mask = static_cast<uint32_t>(__ballot(tvis)) & 0xFFFFu;
        if (vis_mask == 0u) return;
        const uint64_t soff_base = sink_layer_base +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(lo) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * 128u;
        f32x8_t scores{};
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            f16x8_t kf{};
            if (tvis) {
                const uint16_t* kp = k_sink_pool + soff_base + ks * 16u + hi * 4u;
                const uint2 ka = *reinterpret_cast<const uint2*>(kp);
                const uint2 kb = *reinterpret_cast<const uint2*>(kp + 8u);
                kf = __builtin_bit_cast(f16x8_t, make_uint4(ka.x, ka.y, kb.x, kb.y));
            }
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[ks], scores);
        }
        f16x8_t pf;
        process_softmax_and_pf(scores, tvis ? 1.0f : 0.0f, tvis ? 1.0f : 0.0f, vis_mask, pf);
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            if (tvis) {
                const uint16_t* vp = v_sink_pool + soff_base + h * 64u + hi * 32u;
#pragma unroll
                for (uint32_t d = 0u; d < 32u; ++d) {
                    s.v_lds[wave][hi * 32u + d][lo] = static_cast<short>(vp[d]);
                }
            } else {
#pragma unroll
                for (uint32_t d = 0u; d < 32u; ++d) {
                    s.v_lds[wave][hi * 32u + d][lo] = 0;
                }
            }
            rotg4_wave_lds_fence();
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const short* vrow = &s.v_lds[wave][ns * 16u + lo][0];
                const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                const f16x8_t vf = __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                o_acc[h * 4u + ns] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, o_acc[h * 4u + ns]);
            }
            rotg4_wave_lds_fence();
        }
    };

    if (row_valid) {
        const uint32_t page_count = (visible + 15u) >> 4u;
        const uint32_t min_page = min_pos >> 4u;
        const uint32_t active_pages =
            (page_count > min_page) ? (page_count - min_page) : 0u;
        const uint32_t pages_per_split = (active_pages + splits - 1u) / splits;
        const uint32_t pg_begin = min_page + split * pages_per_split;
        const uint32_t pg_end_raw = pg_begin + pages_per_split;
        const uint32_t pg_end = (pg_end_raw < page_count) ? pg_end_raw : page_count;

        for (uint32_t pg = pg_begin + wave; pg < pg_end; pg += 4u) {
            const uint32_t phys =
                (pg < args.block_table_stride) ? block_table[pg] : args.num_pages;
            if (phys >= args.num_pages) continue;
            const uint32_t page_start = pg << 4u;
            const uint32_t pos = page_start + lo;
            const bool tvis = (pos >= min_pos) && (pos < visible);
            const uint32_t sid =
                (format.sink_tokens > 0u && page_start < format.sink_tokens &&
                 page_sink_ids != nullptr && sink_slots > 0u &&
                 k_sink_pool != nullptr && v_sink_pool != nullptr)
                    ? page_sink_ids[phys]
                    : 0xFFFFFFFFu;
            if (sid < sink_slots) {
                process_sink_page(sid, tvis);
            } else {
                const bool is_host =
                    (k_host_pool != nullptr && v_host_pool != nullptr && phys >= vram_pages);
                const uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
                const uint64_t page_vec = (is_host ? host_layer_vec_base : layer_vec_base) +
                    static_cast<uint64_t>(local_phys) * 16u * args.kv_heads + kv_head;
                const uint8_t* k_base_page =
                    (is_host ? k_host_pool : k_pool) + page_vec * kKSlotBytes;
                const uint8_t* v_base_page =
                    (is_host ? v_host_pool : v_pool) + page_vec * kVSlotBytes;
                process_quant_page(k_base_page, v_base_page, tvis);
            }
        }
    }

    const float m_nat = (l_run > 0.0f && m_run > -1e29f) ? (m_run * kRotG4Ln2) : -1e30f;
    if (hi == 0u) {
        s_m[wave][lo] = m_nat;
        s_l[wave][lo] = l_run;
    }
    __syncthreads();

    float m_g = -1e30f;
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_l[w][lo] > 0.0f && s_m[w][lo] > -1e29f) {
            m_g = fmaxf(m_g, s_m[w][lo]);
        }
    }
    const float w_self = (l_run > 0.0f && m_g > -1e29f)
        ? rotg4_fast_exp2((m_nat - m_g) * kRotG4Log2E)
        : 0.0f;

    if (wave == 0u && hi == 0u && lo < group_heads) {
        float l_g = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w][lo] > 0.0f && s_m[w][lo] > -1e29f) {
                l_g += s_l[w][lo] * rotg4_fast_exp2((s_m[w][lo] - m_g) * kRotG4Log2E);
            }
        }
        const uint32_t global_qh = kv_head * q_per_kv_total + q_head_base + lo;
        float* dst = partials +
            ((static_cast<uint64_t>(row) * args.q_heads + global_qh) * splits + split) *
                kRotG4PartialFloats128;
        dst[0] = (l_g > 0.0f) ? m_g : -1e30f;
        dst[1] = l_g;
    }

#pragma unroll
    for (uint32_t ns = 0u; ns < 8u; ++ns) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s.merge[wave][lo][hi * 8u + e] = o_acc[ns][e] * w_self;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx = tid + pass * 128u;
            const uint32_t q_local = idx >> 4u;
            const uint32_t d_in_16 = idx & 15u;
            if (q_local < group_heads) {
                const float total = s.merge[0][q_local][d_in_16] +
                                    s.merge[1][q_local][d_in_16] +
                                    s.merge[2][q_local][d_in_16] +
                                    s.merge[3][q_local][d_in_16];
                const uint32_t global_qh =
                    kv_head * q_per_kv_total + q_head_base + q_local;
                float* dst = partials +
                    ((static_cast<uint64_t>(row) * args.q_heads + global_qh) * splits + split) *
                        kRotG4PartialFloats128;
                dst[2u + ns * 16u + d_in_16] = total;
            }
        }
        __syncthreads();
    }
}

template <uint32_t kKBits>
__global__ __launch_bounds__(kRotG4WmmaThreads)
void rotg4_split_wmma_128_general(
    PagedAttentionCommonArgs args,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* __restrict__ partials,
    uint32_t splits,
    uint32_t q_head_base,
    uint32_t q_per_kv_total,
    const uint8_t* __restrict__ k_host_pool,
    const uint8_t* __restrict__ v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    __shared__ union {
        _Float16 q_lds[16][128];
        struct {
            _Float16 k_tile[16][136];
            _Float16 v_tile[16][136];
            float scores_w[4][16][16];
            _Float16 p_tile[16][16];
        } kv;
    } s;
    __shared__ float k_svec[16];
    __shared__ float v_svec[16];
    __shared__ uint32_t tile_pos[16];
    __shared__ uint32_t tile_vis[16];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint32_t split = static_cast<uint32_t>(blockIdx.x) % splits;
    const uint32_t task = static_cast<uint32_t>(blockIdx.x) / splits;
    const uint32_t kv_head = task % args.kv_heads;
    const uint32_t row = task / args.kv_heads;
    if (row >= args.rows) return;

    const uint32_t group_heads =
        (q_per_kv_total - q_head_base < kRotG4WmmaQueries)
            ? (q_per_kv_total - q_head_base)
            : kRotG4WmmaQueries;

    const uint32_t slot = args.row_sequence_slots[row];
    const bool row_valid = (slot < args.max_sequences);
    uint32_t visible = 0u;
    uint32_t committed_end = 0u;
    uint32_t ancestor_begin = 0u;
    const uint32_t* block_table = nullptr;
    if (row_valid) {
        block_table = args.block_tables +
            static_cast<uint64_t>(slot) * args.block_table_stride;
        if (args.tree_anc_offsets == nullptr) {
            visible = args.row_positions[row] + 1u;
        } else {
            committed_end = (args.tree_committed_end_rows != nullptr)
                ? args.tree_committed_end_rows[row]
                : args.tree_committed_end;
            ancestor_begin = args.tree_anc_offsets[row];
            const uint32_t ancestor_count =
                args.tree_anc_offsets[row + 1u] - ancestor_begin;
            visible = committed_end + ancestor_count;
        }
    }

#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t q_idx = qi * 4u + wave;
        if (q_idx < group_heads && row_valid) {
            const uint32_t global_qh =
                kv_head * q_per_kv_total + q_head_base + q_idx;
            const bf16_t* q_ptr = args.q +
                static_cast<uint64_t>(row) * args.q_row_stride +
                static_cast<uint64_t>(global_qh) * 128u + lane * 4u;
            float qx[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float v = __bfloat162float(__ushort_as_bfloat16(q_ptr[j].data));
                qx[j] = v * sign_of(lane * 4u + j, kSaltKQ);
            }
            wht128_warp(qx, lane);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                s.q_lds[q_idx][lane * 4u + j] = static_cast<_Float16>(qx[j]);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                s.q_lds[q_idx][lane * 4u + j] = static_cast<_Float16>(0.0f);
            }
        }
    }
    __syncthreads();

    f16x8_t q_frag[2];
#pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        const uint32_t d_base = (wave * 2u + ks) * 16u;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            q_frag[ks][e] = s.q_lds[lo][d_base + hi * 4u + e];
            q_frag[ks][4u + e] = s.q_lds[lo][d_base + hi * 4u + 8u + e];
        }
    }
    __syncthreads();

    f32x8_t o_acc[2]{};
    float m_run[8];
    float l_run[8];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        m_run[e] = -1e30f;
        l_run[e] = 0.0f;
    }

    const uint32_t q_pos = row_valid ? args.row_positions[row] : 0u;
    const uint32_t min_pos =
        (row_valid && args.sliding_window != 0u && q_pos + 1u > args.sliding_window)
            ? (q_pos + 1u - args.sliding_window)
            : 0u;
    const uint32_t active_begin =
        (args.tree_anc_offsets == nullptr) ? min_pos : 0u;
    const uint32_t active_count =
        (visible > active_begin) ? (visible - active_begin) : 0u;
    const uint32_t tokens_per_split =
        ((active_count + splits - 1u) / splits + (kRotG4WmmaTileTokens - 1u)) &
        ~(kRotG4WmmaTileTokens - 1u);
    const uint32_t kv_begin = active_begin + split * tokens_per_split;
    const uint32_t kv_end_raw = kv_begin + tokens_per_split;
    const uint32_t kv_end = (kv_end_raw < visible) ? kv_end_raw : visible;

    const uint32_t vram_pages =
        vram_num_pages != 0u ? vram_num_pages : args.num_pages;
    const uint64_t vecs_per_layer =
        static_cast<uint64_t>(vram_pages) * args.page_tokens * args.kv_heads;
    const uint64_t layer_vec_base =
        static_cast<uint64_t>(args.layer) * vecs_per_layer;
    const uint64_t host_vecs_per_layer =
        static_cast<uint64_t>(host_num_pages) * args.page_tokens * args.kv_heads;
    const uint64_t host_layer_vec_base =
        static_cast<uint64_t>(args.layer) * host_vecs_per_layer;
    const uint64_t sink_elems_tok = static_cast<uint64_t>(args.kv_heads) * 128u;
    const uint64_t sink_elems_slot =
        static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
    const uint64_t sink_elems_layer =
        static_cast<uint64_t>(sink_slots) * sink_elems_slot;
    const uint64_t sink_layer_base =
        static_cast<uint64_t>(args.layer) * sink_elems_layer;

    constexpr uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
    constexpr uint32_t kVSlotBytes = 72u;

    for (uint32_t tile0 = kv_begin; tile0 < kv_end; tile0 += kRotG4WmmaTileTokens) {
        if (tid < kRotG4WmmaTileTokens) {
            const uint32_t k_idx = tile0 + tid;
            bool vis = (k_idx < kv_end) && row_valid;
            uint32_t pos = 0u;
            if (vis) {
                pos = (args.tree_anc_offsets == nullptr || k_idx < committed_end)
                    ? k_idx
                    : args.tree_anc_positions[ancestor_begin + (k_idx - committed_end)];
                if (pos < min_pos) vis = false;
            }
            tile_pos[tid] = pos;
            tile_vis[tid] = vis ? 1u : 0u;
        }
        __syncthreads();

        const uint32_t g = lane >> 3u;
#pragma unroll
        for (uint32_t iter = 0u; iter < 4u; ++iter) {
            const uint32_t t = iter * 4u + wave;
            const bool tvis = (tile_vis[t] != 0u);
            uint16_t kh_out[4]{};
            uint16_t vh_out[4]{};
            if (tvis) {
                const uint32_t pos = tile_pos[t];
                const uint32_t pg_idx = pos / args.page_tokens;
                const uint32_t tok_in_pg = pos % args.page_tokens;
                const uint32_t phys = (pg_idx < args.block_table_stride)
                    ? block_table[pg_idx]
                    : args.num_pages;
                uint32_t sid = 0xFFFFFFFFu;
                if (format.sink_tokens > 0u && pos < format.sink_tokens &&
                    page_sink_ids != nullptr && sink_slots > 0u &&
                    phys < args.num_pages && tok_in_pg < sink_slot_tokens) {
                    sid = page_sink_ids[phys];
                }
                if (sid < sink_slots && k_sink_pool != nullptr && v_sink_pool != nullptr) {
                    const uint64_t soff = sink_layer_base +
                        static_cast<uint64_t>(sid) * sink_elems_slot +
                        static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                        static_cast<uint64_t>(kv_head) * 128u + lane * 4u;
                    __builtin_memcpy(kh_out, k_sink_pool + soff, sizeof(kh_out));
                    __builtin_memcpy(vh_out, v_sink_pool + soff, sizeof(vh_out));
                    if (lane == 0u) {
                        k_svec[t] = 1.0f;
                        v_svec[t] = 1.0f;
                    }
                } else if (phys < args.num_pages) {
                    const bool is_host =
                        (k_host_pool != nullptr && v_host_pool != nullptr && phys >= vram_pages);
                    const uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
                    const uint64_t global_vec = (is_host ? host_layer_vec_base : layer_vec_base) +
                        ((static_cast<uint64_t>(local_phys) * args.page_tokens + tok_in_pg) *
                         args.kv_heads) +
                        kv_head;
                    const uint8_t* k_slot =
                        (is_host ? k_host_pool : k_pool) + global_vec * kKSlotBytes;
                    const uint8_t* v_slot =
                        (is_host ? v_host_pool : v_pool) + global_vec * kVSlotBytes;
                    const uint64_t khdr = load_rotg4_hdr(k_slot, kKSlotBytes);
                    const uint32_t kmode = unpack_rotg4_mode(khdr);
                    if (lane == 0u) k_svec[t] = unpack_rotg4_eff_svec(khdr);
                    const __half krg = make_rg_scale_f16(unpack_rotg4_rg(khdr, g), kmode);
                    const uint32_t kw2 = reinterpret_cast<const uint16_t*>(k_slot)[lane];
                    if constexpr (kKBits == 5u) {
                        const uint32_t msb_w =
                            reinterpret_cast<const uint32_t*>(k_slot + 64u)[g];
                        const uint32_t msb4 = (msb_w >> ((lane & 7u) * 4u)) & 0xFu;
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t c5 =
                                ((kw2 >> (j * 4u)) & 0xFu) | (((msb4 >> j) & 1u) << 4u);
                            kh_out[j] = __half_as_ushort(
                                __hmul(__ushort_as_half(kG5F16[c5]), krg));
                        }
                    } else {
                        const uint16_t* lut_k = (kmode != 0u) ? kM4OddF16 : kG4F16;
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t c4 = (kw2 >> (j * 4u)) & 0xFu;
                            kh_out[j] = __half_as_ushort(
                                __hmul(__ushort_as_half(lut_k[c4]), krg));
                        }
                    }
                    const uint64_t vhdr = load_rotg4_hdr(v_slot, kVSlotBytes);
                    const uint32_t vmode = unpack_rotg4_mode(vhdr);
                    if (lane == 0u) v_svec[t] = unpack_rotg4_eff_svec(vhdr);
                    const __half vrg = make_rg_scale_f16(unpack_rotg4_rg(vhdr, g), vmode);
                    const uint32_t vw2 = reinterpret_cast<const uint16_t*>(v_slot)[lane];
                    const uint16_t* lut_v = (vmode != 0u) ? kM4OddF16 : kG4F16;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t c4 = (vw2 >> (j * 4u)) & 0xFu;
                        vh_out[j] = __half_as_ushort(
                            __hmul(__ushort_as_half(lut_v[c4]), vrg));
                    }
                } else if (lane == 0u) {
                    k_svec[t] = 0.0f;
                    v_svec[t] = 0.0f;
                }
            } else if (lane == 0u) {
                k_svec[t] = 0.0f;
                v_svec[t] = 0.0f;
            }
            __builtin_memcpy(&s.kv.k_tile[t][lane * 4u], kh_out, sizeof(kh_out));
            __builtin_memcpy(&s.kv.v_tile[t][lane * 4u], vh_out, sizeof(vh_out));
        }
        __syncthreads();

        f32x8_t s_acc{};
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t d_base = (wave * 2u + ks) * 16u;
            f16x8_t kf;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                kf[e] = s.kv.k_tile[lo][d_base + hi * 4u + e];
                kf[4u + e] = s.kv.k_tile[lo][d_base + hi * 4u + 8u + e];
            }
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                q_frag[ks], kf, s_acc);
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s.kv.scores_w[wave][hi * 8u + e][lo] = s_acc[e];
        }
        __syncthreads();

        const bool tok_ok = (tile_vis[lo] != 0u);
        const float kscale = args.scale * k_svec[lo];
        const float vscale = v_svec[lo];
        f16x8_t p_local;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t q_row = hi * 8u + e;
            const float sc_raw =
                s.kv.scores_w[0][q_row][lo] + s.kv.scores_w[1][q_row][lo] +
                s.kv.scores_w[2][q_row][lo] + s.kv.scores_w[3][q_row][lo];
            const float sc = tok_ok ? (sc_raw * kscale) : -1e30f;

            float m_tile = sc;
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 8, 32));

            const float m_new = fmaxf(m_run[e], m_tile);
            const float alpha = (m_run[e] > -1e29f)
                ? ((m_tile > -1e29f) ? rotg4_fast_exp2((m_run[e] - m_new) * kRotG4Log2E) : 1.0f)
                : 0.0f;
            const float p = tok_ok ? rotg4_fast_exp2((sc - m_new) * kRotG4Log2E) : 0.0f;

            float l_tile = p;
            l_tile += __shfl_xor(l_tile, 1, 32);
            l_tile += __shfl_xor(l_tile, 2, 32);
            l_tile += __shfl_xor(l_tile, 4, 32);
            l_tile += __shfl_xor(l_tile, 8, 32);

            l_run[e] = l_run[e] * alpha + l_tile;
            m_run[e] = m_new;
#pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                o_acc[ns][e] *= alpha;
            }
            p_local[e] = static_cast<_Float16>(p * vscale);
        }
        if (wave == 0u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s.kv.p_tile[hi * 8u + e][lo] = p_local[e];
            }
        }
        __syncthreads();

        f16x8_t pf;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            pf[e] = s.kv.p_tile[lo][hi * 4u + e];
            pf[4u + e] = s.kv.p_tile[lo][hi * 4u + 8u + e];
        }
#pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
            const uint32_t d_base = (wave * 2u + ns) * 16u;
            f16x8_t vf;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                vf[e] = s.kv.v_tile[hi * 4u + e][d_base + lo];
                vf[4u + e] = s.kv.v_tile[hi * 4u + 8u + e][d_base + lo];
            }
            o_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                pf, vf, o_acc[ns]);
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t q_local = hi * 8u + e;
        if (q_local < group_heads) {
            const uint32_t global_qh =
                kv_head * q_per_kv_total + q_head_base + q_local;
            float* dst = partials +
                ((static_cast<uint64_t>(row) * args.q_heads + global_qh) * splits +
                 split) *
                    kRotG4PartialFloats128;
            if (wave == 0u && lo == 0u) {
                dst[0] = m_run[e];
                dst[1] = l_run[e];
            }
#pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                dst[2u + wave * 32u + ns * 16u + lo] = o_acc[ns][e];
            }
        }
    }
}

__global__ __launch_bounds__(128)
void rotg4_reduce_128(
    PagedAttentionCommonArgs args,
    const float* __restrict__ partials,
    uint32_t splits) {
    __shared__ float shared[128];
    __shared__ float w_lds[kRotG4MaxSplits];
    __shared__ float w_max[4];
    __shared__ float w_sum[4];
    __shared__ float l_total_lds;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t job = static_cast<uint32_t>(blockIdx.x);
    const uint32_t q_head = job % args.q_heads;
    const uint32_t row = job / args.q_heads;
    if (row >= args.rows) return;

    const float* base = partials +
        static_cast<uint64_t>(job) * splits * kRotG4PartialFloats128;

    float m_sp = -1e30f;
    float l_sp = 0.0f;
    if (tid < splits) {
        const float* p = base + static_cast<uint64_t>(tid) * kRotG4PartialFloats128;
        m_sp = p[0];
        l_sp = p[1];
    }
    float local_m = (l_sp > 0.0f && m_sp > -1e29f) ? m_sp : -1e30f;
    local_m = fmaxf(local_m, __shfl_xor(local_m, 16, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 8, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 4, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 2, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 1, 32));
    if (lane == 0u) w_max[wave] = local_m;
    __syncthreads();

    const float m_max =
        fmaxf(fmaxf(w_max[0], w_max[1]), fmaxf(w_max[2], w_max[3]));
    const float w_val = (tid < splits && l_sp > 0.0f && m_sp > -1e29f && m_max > -1e29f)
        ? rotg4_fast_exp2((m_sp - m_max) * kRotG4Log2E)
        : 0.0f;
    if (tid < splits) w_lds[tid] = w_val;
    float l_part = l_sp * w_val;
    l_part += __shfl_xor(l_part, 16, 32);
    l_part += __shfl_xor(l_part, 8, 32);
    l_part += __shfl_xor(l_part, 4, 32);
    l_part += __shfl_xor(l_part, 2, 32);
    l_part += __shfl_xor(l_part, 1, 32);
    if (lane == 0u) w_sum[wave] = l_part;
    __syncthreads();
    if (tid == 0u) {
        l_total_lds = w_sum[0] + w_sum[1] + w_sum[2] + w_sum[3];
    }
    __syncthreads();

    const float l_total = l_total_lds;
    float o_sum = 0.0f;
    if (l_total > 0.0f) {
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            const float w = w_lds[sp];
            if (w != 0.0f) {
                o_sum = fmaf(
                    base[static_cast<uint64_t>(sp) * kRotG4PartialFloats128 + 2u + tid],
                    w, o_sum);
            }
        }
    }

    float val = (l_total > 0.0f) ? (o_sum / l_total) : 0.0f;
#pragma unroll
    for (uint32_t half = 1u; half < 32u; half <<= 1u) {
        const float other = __shfl_xor(val, static_cast<int>(half), 32);
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
#pragma unroll
    for (uint32_t half = 32u; half < 128u; half <<= 1u) {
        shared[tid] = val;
        __syncthreads();
        const float other = shared[tid ^ half];
        __syncthreads();
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
    val = (val * kInvSqrt128) * sign_of(tid, kSaltVO);

    const uint64_t out_idx =
        static_cast<uint64_t>(row) * args.output_row_stride +
        static_cast<uint64_t>(q_head) * 128u + tid;
    if (args.output_dtype == PagedAttentionOutputDType::F32) {
        static_cast<float*>(args.output)[out_idx] = val;
    } else {
        static_cast<bf16_t*>(args.output)[out_idx] =
            bf16_t{__bfloat16_as_ushort(__float2bfloat16(val))};
    }
}

template <bool kQsa>
hipError_t launch_rotg4_split_impl(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* partials,
    uint32_t splits,
    hipStream_t stream,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    if (common.rows == 0u) return hipSuccess;
    if ((!kQsa ? !rotg4_head_dim_supported(common.head_dim) : (common.head_dim != 256u)) ||
        common.q_heads == 0u || common.kv_heads == 0u ||
        common.q_heads % common.kv_heads != 0u || common.page_tokens == 0u ||
        common.num_pages == 0u || common.block_table_stride == 0u ||
        common.q == nullptr || common.row_sequence_slots == nullptr ||
        common.row_positions == nullptr || common.block_tables == nullptr ||
        k_pool == nullptr || v_pool == nullptr || partials == nullptr ||
        splits == 0u || splits > kRotG4MaxSplits || !rotg4_format_valid(format)) {
        return hipErrorInvalidValue;
    }
    const uint64_t grid = static_cast<uint64_t>(common.rows) * common.kv_heads * splits;
    if (grid > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t q_per_kv = common.q_heads / common.kv_heads;
    if constexpr (!kQsa) {
        if (common.head_dim == 128u) {
            const bool use_fast_page =
                common.tree_anc_offsets == nullptr && common.page_tokens == 16u &&
                (format.sink_tokens == 0u ||
                 ((format.sink_tokens % 16u) == 0u && sink_slot_tokens >= 16u));
            for (uint32_t q_base = 0u; q_base < q_per_kv; q_base += kRotG4WmmaQueries) {
                if (use_fast_page) {
                    if (format.k_bits == 5u) {
                        rotg4_split_wmma_128<5u>
                            <<<static_cast<uint32_t>(grid), kRotG4WmmaThreads, 0u, stream>>>(
                                common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                                page_sink_ids, sink_slots, sink_slot_tokens, format,
                                partials, splits, q_base, q_per_kv,
                                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
                    } else {
                        rotg4_split_wmma_128<4u>
                            <<<static_cast<uint32_t>(grid), kRotG4WmmaThreads, 0u, stream>>>(
                                common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                                page_sink_ids, sink_slots, sink_slot_tokens, format,
                                partials, splits, q_base, q_per_kv,
                                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
                    }
                } else {
                    if (format.k_bits == 5u) {
                        rotg4_split_wmma_128_general<5u>
                            <<<static_cast<uint32_t>(grid), kRotG4WmmaThreads, 0u, stream>>>(
                                common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                                page_sink_ids, sink_slots, sink_slot_tokens, format,
                                partials, splits, q_base, q_per_kv,
                                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
                    } else {
                        rotg4_split_wmma_128_general<4u>
                            <<<static_cast<uint32_t>(grid), kRotG4WmmaThreads, 0u, stream>>>(
                                common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                                page_sink_ids, sink_slots, sink_slot_tokens, format,
                                partials, splits, q_base, q_per_kv,
                                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
                    }
                }
            }
            return hipGetLastError();
        }
    }
    for (uint32_t q_base = 0u; q_base < q_per_kv; q_base += kRotG4WmmaQueries) {
        if (format.k_bits == 5u) {
            rotg4_split_wmma<5u, kQsa>
                <<<static_cast<uint32_t>(grid), kRotG4WmmaThreads, 0u, stream>>>(
                    common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                    page_sink_ids, sink_slots, sink_slot_tokens, format,
                    partials, splits, q_base, q_per_kv,
                    k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
        } else {
            rotg4_split_wmma<4u, kQsa>
                <<<static_cast<uint32_t>(grid), kRotG4WmmaThreads, 0u, stream>>>(
                    common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                    page_sink_ids, sink_slots, sink_slot_tokens, format,
                    partials, splits, q_base, q_per_kv,
                    k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
        }
    }
    return hipGetLastError();
}

}  // namespace

hipError_t launch_attention_paged_rotg4_split(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* partials,
    uint32_t splits,
    hipStream_t stream,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    return launch_rotg4_split_impl<false>(
        common, k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids,
        sink_slots, sink_slot_tokens, format, partials, splits, stream,
        k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
}

hipError_t launch_attention_paged_rotg4_qsa_split(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* partials,
    uint32_t splits,
    hipStream_t stream,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    return launch_rotg4_split_impl<true>(
        common, k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids,
        sink_slots, sink_slot_tokens, format, partials, splits, stream,
        k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
}

hipError_t launch_attention_paged_rotg4_reduce(
    const PagedAttentionCommonArgs& common,
    const float* partials,
    uint32_t splits,
    hipStream_t stream) {
    if (common.rows == 0u) return hipSuccess;
    if (!rotg4_head_dim_supported(common.head_dim) || common.q_heads == 0u ||
        common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u ||
        common.output == nullptr || partials == nullptr || splits == 0u ||
        splits > kRotG4MaxSplits) {
        return hipErrorInvalidValue;
    }
    const uint64_t grid = static_cast<uint64_t>(common.rows) * common.q_heads;
    if (grid > UINT32_MAX) return hipErrorInvalidValue;
    if (common.head_dim == 128u) {
        rotg4_reduce_128<<<static_cast<uint32_t>(grid), 128u, 0u, stream>>>(
            common, partials, splits);
        return hipGetLastError();
    }
    rotg4_reduce<<<static_cast<uint32_t>(grid), 256u, 0u, stream>>>(
        common, partials, splits);
    return hipGetLastError();
}

}  // namespace shelf::kernel
