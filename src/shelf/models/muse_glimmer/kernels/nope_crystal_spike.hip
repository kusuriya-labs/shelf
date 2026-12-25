#include <shelf/models/muse_glimmer/kernels/nope_crystal_spike.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/inference/state/swa_ring_kv_pool.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/kv_types.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>

namespace shelf::muse_glimmer {
namespace {

std::mutex g_ext_mu;
MuseNopeCrystalExternalControl g_ext_ctrl{};
std::atomic<bool> g_ext_active{false};
std::atomic<bool> g_ext_needs_direct{false};
std::atomic<std::uint64_t> g_ext_epoch{0u};

bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "ON") == 0 || std::strcmp(v, "on") == 0;
}

std::uint32_t parse_env_u32(const char* name, std::uint32_t def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v) return def_val;
    return static_cast<std::uint32_t>(parsed);
}

float parse_env_f32(const char* name, float def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const float parsed = std::strtof(v, &end);
    if (end == v || !std::isfinite(parsed)) return def_val;
    return parsed;
}

__device__ __forceinline__ float bf16_to_f32(bf16_t v) noexcept {
    return __bfloat162float(__ushort_as_bfloat16(v.data));
}

__device__ __forceinline__ const std::uint8_t* rotg4_k_slot_ptr(
    const state::PagedKVPoolRotG4View& rkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t page_off,
    std::uint32_t kvh) noexcept {
    const std::uint32_t vram_pages = (rkv.vram_num_pages != 0u) ? rkv.vram_num_pages : rkv.num_pages;
    const bool is_host = (rkv.k_host_pool != nullptr && phys >= vram_pages);
    const std::uint32_t local_page = is_host ? (phys - vram_pages) : phys;
    const std::uint32_t stride_pages = is_host ? rkv.host_num_pages : vram_pages;
    const std::uint64_t vecs_per_layer =
        static_cast<std::uint64_t>(stride_pages) * rkv.page_tokens * rkv.kv_heads;
    const std::uint64_t vec =
        static_cast<std::uint64_t>(kv_layer) * vecs_per_layer +
        (static_cast<std::uint64_t>(local_page) * rkv.page_tokens + page_off) * rkv.kv_heads + kvh;
    const std::uint32_t kslot = (rkv.format.k_bits == 5u) ? 88u : 72u;
    return (is_host ? rkv.k_host_pool : rkv.k_pool) + vec * kslot;
}

__device__ __forceinline__ std::uint8_t* rotg4_k_slot_ptr_mut(
    const state::PagedKVPoolRotG4View& rkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t page_off,
    std::uint32_t kvh) noexcept {
    return const_cast<std::uint8_t*>(rotg4_k_slot_ptr(rkv, kv_layer, phys, page_off, kvh));
}

__device__ __forceinline__ const std::uint8_t* rotg4_v_slot_ptr(
    const state::PagedKVPoolRotG4View& rkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t page_off,
    std::uint32_t kvh) noexcept {
    const std::uint32_t vram_pages = (rkv.vram_num_pages != 0u) ? rkv.vram_num_pages : rkv.num_pages;
    const bool is_host = (rkv.v_host_pool != nullptr && phys >= vram_pages);
    const std::uint32_t local_page = is_host ? (phys - vram_pages) : phys;
    const std::uint32_t stride_pages = is_host ? rkv.host_num_pages : vram_pages;
    const std::uint64_t vecs_per_layer =
        static_cast<std::uint64_t>(stride_pages) * rkv.page_tokens * rkv.kv_heads;
    const std::uint64_t vec =
        static_cast<std::uint64_t>(kv_layer) * vecs_per_layer +
        (static_cast<std::uint64_t>(local_page) * rkv.page_tokens + page_off) * rkv.kv_heads + kvh;
    return (is_host ? rkv.v_host_pool : rkv.v_pool) + vec * 72u;
}

__device__ __forceinline__ std::uint8_t* rotg4_v_slot_ptr_mut(
    const state::PagedKVPoolRotG4View& rkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t page_off,
    std::uint32_t kvh) noexcept {
    return const_cast<std::uint8_t*>(rotg4_v_slot_ptr(rkv, kv_layer, phys, page_off, kvh));
}

__device__ __forceinline__ void load_rotg4_k_rot4(
    const state::PagedKVPoolRotG4View& rkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t pos,
    std::uint32_t kvh,
    std::uint32_t lane,
    float (&out_k)[4]) noexcept {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t page_off = pos % rkv.page_tokens;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t sid =
        (rkv.format.sink_tokens > 0u && pos < rkv.format.sink_tokens &&
         rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
         page_off < rkv.sink_slot_tokens)
            ? rkv.page_sink_ids[phys]
            : 0xFFFFFFFFu;
    if (sid < rkv.sink_slots && rkv.k_sink_pool != nullptr) {
        const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(rkv.kv_heads) * 128u;
        const std::uint64_t sink_elems_slot =
            static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
        const std::uint64_t sink_elems_layer =
            static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
        const std::uint64_t soff =
            static_cast<std::uint64_t>(kv_layer) * sink_elems_layer +
            static_cast<std::uint64_t>(sid) * sink_elems_slot +
            static_cast<std::uint64_t>(page_off) * sink_elems_tok +
            static_cast<std::uint64_t>(kvh) * 128u + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out_k[e] = __half2float(__ushort_as_half(rkv.k_sink_pool[soff + e]));
        }
        return;
    }
    decode_rotg4_128_rot4(
        rotg4_k_slot_ptr(rkv, kv_layer, phys, page_off, kvh),
        rkv.format.k_bits, lane, out_k);
}

__device__ __forceinline__ void load_rotg4_kv_rot4(
    const state::PagedKVPoolRotG4View& rkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t pos,
    std::uint32_t kvh,
    std::uint32_t lane,
    float (&out_k)[4],
    float (&out_v)[4]) noexcept {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t page_off = pos % rkv.page_tokens;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t sid =
        (rkv.format.sink_tokens > 0u && pos < rkv.format.sink_tokens &&
         rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
         page_off < rkv.sink_slot_tokens)
            ? rkv.page_sink_ids[phys]
            : 0xFFFFFFFFu;
    if (sid < rkv.sink_slots && rkv.k_sink_pool != nullptr && rkv.v_sink_pool != nullptr) {
        const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(rkv.kv_heads) * 128u;
        const std::uint64_t sink_elems_slot =
            static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
        const std::uint64_t sink_elems_layer =
            static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
        const std::uint64_t soff =
            static_cast<std::uint64_t>(kv_layer) * sink_elems_layer +
            static_cast<std::uint64_t>(sid) * sink_elems_slot +
            static_cast<std::uint64_t>(page_off) * sink_elems_tok +
            static_cast<std::uint64_t>(kvh) * 128u + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out_k[e] = __half2float(__ushort_as_half(rkv.k_sink_pool[soff + e]));
            out_v[e] = __half2float(__ushort_as_half(rkv.v_sink_pool[soff + e]));
        }
        return;
    }
    decode_rotg4_128_rot4(
        rotg4_k_slot_ptr(rkv, kv_layer, phys, page_off, kvh),
        rkv.format.k_bits, lane, out_k);
    decode_rotg4_128_rot4(
        rotg4_v_slot_ptr(rkv, kv_layer, phys, page_off, kvh),
        4u, lane, out_v);
}

__global__ __launch_bounds__(256u)
void muse_crystal_score_rotg4_kernel(
    const bf16_t* obs_q,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    state::PagedKVPoolRotG4View rkv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    std::uint32_t total_vis,
    std::uint32_t mid_begin,
    std::uint32_t mid_end,
    float* out_scores) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t q_idx = blockIdx.x;
    const std::uint32_t qh = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t kvh = qh / (q_heads / kv_heads);
    const std::uint32_t d0 = lane * 4u;

    const bf16_t* q_ptr = obs_q + (static_cast<std::size_t>(q_idx) * q_heads + qh) * head_dim + d0;
    float qv[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        qv[e] = bf16_to_f32(q_ptr[e]) * sign_of(d0 + e, kSaltKQ);
    }
    wht128_warp(qv, lane);

    float w_max = -FLT_MAX;
    for (std::uint32_t pos = wave; pos < total_vis; pos += 8u) {
        const std::uint32_t phys = block_table[pos / rkv.page_tokens];
        float kr[4];
        load_rotg4_k_rot4(rkv, kv_layer, phys, pos, kvh, lane, kr);
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * kr[e];
        }
        const float sc = kernel::device::wave32_sum(dot) * sm_scale;
        if (sc > w_max) w_max = sc;
    }

    __shared__ float s_wmax[8];
    __shared__ float s_wsum[8];
    if (lane == 0u) s_wmax[wave] = w_max;
    __syncthreads();
    float g_max = -FLT_MAX;
    #pragma unroll
    for (std::uint32_t w = 0u; w < 8u; ++w) {
        if (s_wmax[w] > g_max) g_max = s_wmax[w];
    }

    float w_sum = 0.0f;
    for (std::uint32_t pos = wave; pos < total_vis; pos += 8u) {
        const std::uint32_t phys = block_table[pos / rkv.page_tokens];
        float kr[4];
        load_rotg4_k_rot4(rkv, kv_layer, phys, pos, kvh, lane, kr);
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * kr[e];
        }
        const float sc = kernel::device::wave32_sum(dot) * sm_scale;
        w_sum += __expf(sc - g_max);
    }
    if (lane == 0u) s_wsum[wave] = w_sum;
    __syncthreads();
    float g_sum = 0.0f;
    #pragma unroll
    for (std::uint32_t w = 0u; w < 8u; ++w) {
        g_sum += s_wsum[w];
    }
    const float inv_sum = (g_sum > 1e-12f) ? (1.0f / g_sum) : 0.0f;

    for (std::uint32_t pos = mid_begin + wave; pos < mid_end; pos += 8u) {
        const std::uint32_t phys = block_table[pos / rkv.page_tokens];
        float kr[4];
        load_rotg4_k_rot4(rkv, kv_layer, phys, pos, kvh, lane, kr);
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * kr[e];
        }
        const float sc = kernel::device::wave32_sum(dot) * sm_scale;
        if (lane == 0u) {
            const float prob = __expf(sc - g_max) * inv_sum;
            atomicAdd(&out_scores[pos - mid_begin], prob);
        }
    }
}

__global__ __launch_bounds__(32u)
void muse_crystal_gather_rotg4_kernel(
    state::PagedKVPoolRotG4View rkv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    const std::uint32_t* sel_pos,
    std::uint32_t keep_len,
    std::uint32_t recent_begin,
    std::uint32_t recent_len,
    std::uint8_t* tmp_k,
    std::uint8_t* tmp_v) {
    const std::uint32_t idx = blockIdx.x;
    const std::uint32_t kvh = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    if (idx >= keep_len + recent_len || kvh >= rkv.kv_heads) return;
    const std::uint32_t src_pos = (idx < keep_len) ? sel_pos[idx] : (recent_begin + (idx - keep_len));
    const std::uint32_t phys = block_table[src_pos / rkv.page_tokens];
    const std::uint32_t off = src_pos % rkv.page_tokens;
    const std::uint32_t kslot = (rkv.format.k_bits == 5u) ? 88u : 72u;
    const std::uint32_t kwords = kslot >> 3u;
    constexpr std::uint32_t kVWords = 72u >> 3u;
    const std::size_t slot_idx = static_cast<std::size_t>(idx) * rkv.kv_heads + kvh;
    if (t < kwords) {
        const auto* src_k = reinterpret_cast<const std::uint64_t*>(
            rotg4_k_slot_ptr(rkv, kv_layer, phys, off, kvh));
        auto* dst_k = reinterpret_cast<std::uint64_t*>(tmp_k + slot_idx * kslot);
        dst_k[t] = src_k[t];
    }
    if (t < kVWords) {
        const auto* src_v = reinterpret_cast<const std::uint64_t*>(
            rotg4_v_slot_ptr(rkv, kv_layer, phys, off, kvh));
        auto* dst_v = reinterpret_cast<std::uint64_t*>(tmp_v + slot_idx * 72u);
        dst_v[t] = src_v[t];
    }
}

__global__ __launch_bounds__(32u)
void muse_crystal_scatter_rotg4_kernel(
    state::PagedKVPoolRotG4View rkv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    std::uint32_t dst_begin,
    std::uint32_t total_rows,
    const std::uint8_t* tmp_k,
    const std::uint8_t* tmp_v) {
    const std::uint32_t idx = blockIdx.x;
    const std::uint32_t kvh = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    if (idx >= total_rows || kvh >= rkv.kv_heads) return;
    const std::uint32_t dst_pos = dst_begin + idx;
    const std::uint32_t phys = block_table[dst_pos / rkv.page_tokens];
    const std::uint32_t off = dst_pos % rkv.page_tokens;
    const std::uint32_t kslot = (rkv.format.k_bits == 5u) ? 88u : 72u;
    const std::uint32_t kwords = kslot >> 3u;
    constexpr std::uint32_t kVWords = 72u >> 3u;
    const std::size_t slot_idx = static_cast<std::size_t>(idx) * rkv.kv_heads + kvh;
    if (t < kwords) {
        const auto* src_k = reinterpret_cast<const std::uint64_t*>(tmp_k + slot_idx * kslot);
        auto* dst_k = reinterpret_cast<std::uint64_t*>(
            rotg4_k_slot_ptr_mut(rkv, kv_layer, phys, off, kvh));
        dst_k[t] = src_k[t];
    }
    if (t < kVWords) {
        const auto* src_v = reinterpret_cast<const std::uint64_t*>(tmp_v + slot_idx * 72u);
        auto* dst_v = reinterpret_cast<std::uint64_t*>(
            rotg4_v_slot_ptr_mut(rkv, kv_layer, phys, off, kvh));
        dst_v[t] = src_v[t];
    }
}

__global__ __launch_bounds__(32u)
void muse_crystal_dropped_mean_rotg4_f32_kernel(
    state::PagedKVPoolRotG4View rkv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    const std::uint32_t* drop_pos,
    std::uint32_t drop_len,
    float* out_k,
    float* out_v) {
    const std::uint32_t kvh = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    if (kvh >= rkv.kv_heads || lane >= 32u || drop_len == 0u) return;
    float sum_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t i = 0u; i < drop_len; ++i) {
        const std::uint32_t pos = drop_pos[i];
        const std::uint32_t phys = block_table[pos / rkv.page_tokens];
        float kr[4];
        float vr[4];
        load_rotg4_kv_rot4(rkv, kv_layer, phys, pos, kvh, lane, kr, vr);
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            sum_k[e] += kr[e];
            sum_v[e] += vr[e];
        }
    }
    const float inv = 1.0f / static_cast<float>(drop_len);
    const std::size_t dst = static_cast<std::size_t>(kvh) * 128u + lane * 4u;
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        out_k[dst + e] = sum_k[e] * inv;
        out_v[dst + e] = sum_v[e] * inv;
    }
}

__global__ __launch_bounds__(256u)
void muse_crystal_global_attn_rotg4_kernel(
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    state::PagedKVPoolRotG4View rkv,
    const std::uint32_t* block_tables,
    std::uint32_t block_table_stride,
    const std::uint32_t* row_slots,
    const std::uint32_t* row_shifted_pos,
    const std::uint32_t* row_mass_flag,
    const float* row_mass_bias,
    const float* layer_mass_k,
    const float* layer_mass_v,
    std::uint32_t kv_layer) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t kvh = qh / (q_heads / kv_heads);
    const std::uint32_t d0 = lane * 4u;

    const std::uint32_t slot = row_slots[row];
    const std::uint32_t* bt = block_tables + static_cast<std::size_t>(slot) * block_table_stride;
    const std::uint32_t visible = row_shifted_pos[row] + 1u;

    const bf16_t* q_ptr =
        q_ready + static_cast<std::size_t>(row) * q_row_stride +
        static_cast<std::size_t>(qh) * head_dim + d0;
    float qv[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        qv[e] = bf16_to_f32(q_ptr[e]) * sign_of(d0 + e, kSaltKQ);
    }
    wht128_warp(qv, lane);

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t pos = wave; pos < visible; pos += 8u) {
        const std::uint32_t phys = bt[pos / rkv.page_tokens];
        float kr[4];
        float vr[4];
        load_rotg4_kv_rot4(rkv, kv_layer, phys, pos, kvh, lane, kr, vr);
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * kr[e];
        }
        const float score = kernel::device::wave32_sum(dot) * sm_scale;
        const float next_max = fmaxf(run_max, score);
        const float alpha = (run_sum > 0.0f) ? __expf(run_max - next_max) : 0.0f;
        const float weight = __expf(score - next_max);
        run_sum = run_sum * alpha + weight;
        run_max = next_max;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            acc[e] = acc[e] * alpha + weight * vr[e];
        }
    }

    if (wave == 0u && row_mass_flag[row] != 0u && layer_mass_k != nullptr && layer_mass_v != nullptr) {
        const std::size_t m_off = static_cast<std::size_t>(kvh) * head_dim + d0;
        float dot = 0.0f;
        float mv[4];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * layer_mass_k[m_off + e];
            mv[e] = layer_mass_v[m_off + e];
        }
        const float score = kernel::device::wave32_sum(dot) * sm_scale + row_mass_bias[row];
        const float next_max = fmaxf(run_max, score);
        const float alpha = (run_sum > 0.0f) ? __expf(run_max - next_max) : 0.0f;
        const float weight = __expf(score - next_max);
        run_sum = run_sum * alpha + weight;
        run_max = next_max;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            acc[e] = acc[e] * alpha + weight * mv[e];
        }
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][128];
    if (lane == 0u) {
        s_max[wave] = run_max;
        s_sum[wave] = run_sum;
    }
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        s_acc[wave][d0 + e] = acc[e];
    }
    __syncthreads();

    if (wave == 0u) {
        float g_max = -FLT_MAX;
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f) {
                const float scale_w = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * scale_w;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    g_acc[e] += s_acc[w][d0 + e] * scale_w;
                }
            }
        }
        const float inv = (g_sum > 1e-12f) ? (1.0f / g_sum) : 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            g_acc[e] *= inv;
        }
        wht128_warp(g_acc, lane);
        float* out_ptr =
            output + static_cast<std::size_t>(row) * output_row_stride +
            static_cast<std::size_t>(qh) * head_dim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out_ptr[e] = g_acc[e] * sign_of(d0 + e, kSaltVO);
        }
    }
}

__global__ __launch_bounds__(256u)
void muse_crystal_swa_attn_rotg4_kernel(
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    state::PagedKVPoolRotG4View swa_rkv,
    const std::uint32_t* swa_block_tables,
    std::uint32_t swa_bt_stride,
    std::uint32_t default_swa_window,
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    const std::uint32_t* row_swa_floor,
    std::uint32_t swa_layer) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t kvh = qh / (q_heads / kv_heads);
    const std::uint32_t d0 = lane * 4u;

    const std::uint32_t slot = row_slots[row];
    const std::uint32_t* bt = swa_block_tables + static_cast<std::size_t>(slot) * swa_bt_stride;
    const std::uint32_t q_pos = row_positions[row];
    const std::uint32_t visible = q_pos + 1u;
    std::uint32_t min_pos = (default_swa_window != 0u && visible > default_swa_window)
                                ? (visible - default_swa_window)
                                : 0u;
    const std::uint32_t floor_pos = row_swa_floor[row];
    if (floor_pos > min_pos && floor_pos < visible) {
        min_pos = floor_pos;
    }

    const bf16_t* q_ptr =
        q_ready + static_cast<std::size_t>(row) * q_row_stride +
        static_cast<std::size_t>(qh) * head_dim + d0;
    float qv[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        qv[e] = bf16_to_f32(q_ptr[e]) * sign_of(d0 + e, kSaltKQ);
    }
    wht128_warp(qv, lane);

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t pos = min_pos + wave; pos < visible; pos += 8u) {
        const std::uint32_t phys = bt[pos / swa_rkv.page_tokens];
        float kr[4];
        float vr[4];
        load_rotg4_kv_rot4(swa_rkv, swa_layer, phys, pos, kvh, lane, kr, vr);
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * kr[e];
        }
        const float score = kernel::device::wave32_sum(dot) * sm_scale;
        const float next_max = fmaxf(run_max, score);
        const float alpha = (run_sum > 0.0f) ? __expf(run_max - next_max) : 0.0f;
        const float weight = __expf(score - next_max);
        run_sum = run_sum * alpha + weight;
        run_max = next_max;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            acc[e] = acc[e] * alpha + weight * vr[e];
        }
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][128];
    if (lane == 0u) {
        s_max[wave] = run_max;
        s_sum[wave] = run_sum;
    }
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        s_acc[wave][d0 + e] = acc[e];
    }
    __syncthreads();

    if (wave == 0u) {
        float g_max = -FLT_MAX;
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f) {
                const float scale_w = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * scale_w;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    g_acc[e] += s_acc[w][d0 + e] * scale_w;
                }
            }
        }
        const float inv = (g_sum > 1e-12f) ? (1.0f / g_sum) : 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            g_acc[e] *= inv;
        }
        wht128_warp(g_acc, lane);
        float* out_ptr =
            output + static_cast<std::size_t>(row) * output_row_stride +
            static_cast<std::size_t>(qh) * head_dim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out_ptr[e] = g_acc[e] * sign_of(d0 + e, kSaltVO);
        }
    }
}

__global__ __launch_bounds__(256u)
void muse_crystal_score_bf16_kernel(
    const bf16_t* obs_q,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    state::PagedKVPoolBF16View kv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    std::uint32_t total_vis,
    std::uint32_t mid_begin,
    std::uint32_t mid_end,
    float* out_scores) {
    const std::uint32_t q_idx = blockIdx.x;
    const std::uint32_t qh = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t kvh = qh / (q_heads / kv_heads);
    const std::uint32_t d0 = lane * 4u;

    const bf16_t* q_ptr = obs_q + (static_cast<std::size_t>(q_idx) * q_heads + qh) * head_dim + d0;
    float qv[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        qv[e] = bf16_to_f32(q_ptr[e]);
    }

    const std::uint64_t layer_base = static_cast<std::uint64_t>(kv_layer) * kv.elems_per_layer;
    const std::uint64_t head_off = static_cast<std::uint64_t>(kvh) * head_dim + d0;

    float w_max = -FLT_MAX;
    for (std::uint32_t pos = wave; pos < total_vis; pos += 8u) {
        const std::uint32_t p = block_table[pos / kv.page_tokens];
        const std::uint32_t off = pos % kv.page_tokens;
        const std::uint64_t k_off =
            layer_base + static_cast<std::uint64_t>(p) * kv.elems_per_page +
            static_cast<std::uint64_t>(off) * kv.elems_per_token + head_off;
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * bf16_to_f32(kv.k_pool[k_off + e]);
        }
        const float sc = kernel::device::wave32_sum(dot) * sm_scale;
        if (sc > w_max) w_max = sc;
    }

    __shared__ float s_wmax[8];
    __shared__ float s_wsum[8];
    if (lane == 0u) s_wmax[wave] = w_max;
    __syncthreads();
    float g_max = -FLT_MAX;
    #pragma unroll
    for (std::uint32_t w = 0u; w < 8u; ++w) {
        if (s_wmax[w] > g_max) g_max = s_wmax[w];
    }

    float w_sum = 0.0f;
    for (std::uint32_t pos = wave; pos < total_vis; pos += 8u) {
        const std::uint32_t p = block_table[pos / kv.page_tokens];
        const std::uint32_t off = pos % kv.page_tokens;
        const std::uint64_t k_off =
            layer_base + static_cast<std::uint64_t>(p) * kv.elems_per_page +
            static_cast<std::uint64_t>(off) * kv.elems_per_token + head_off;
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * bf16_to_f32(kv.k_pool[k_off + e]);
        }
        const float sc = kernel::device::wave32_sum(dot) * sm_scale;
        w_sum += __expf(sc - g_max);
    }
    if (lane == 0u) s_wsum[wave] = w_sum;
    __syncthreads();
    float g_sum = 0.0f;
    #pragma unroll
    for (std::uint32_t w = 0u; w < 8u; ++w) {
        g_sum += s_wsum[w];
    }
    const float inv_sum = (g_sum > 1e-12f) ? (1.0f / g_sum) : 0.0f;

    for (std::uint32_t pos = mid_begin + wave; pos < mid_end; pos += 8u) {
        const std::uint32_t p = block_table[pos / kv.page_tokens];
        const std::uint32_t off = pos % kv.page_tokens;
        const std::uint64_t k_off =
            layer_base + static_cast<std::uint64_t>(p) * kv.elems_per_page +
            static_cast<std::uint64_t>(off) * kv.elems_per_token + head_off;
        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * bf16_to_f32(kv.k_pool[k_off + e]);
        }
        const float sc = kernel::device::wave32_sum(dot) * sm_scale;
        if (lane == 0u) {
            const float prob = __expf(sc - g_max) * inv_sum;
            atomicAdd(&out_scores[pos - mid_begin], prob);
        }
    }
}

__global__ __launch_bounds__(128u)
void muse_crystal_gather_bf16_kernel(
    state::PagedKVPoolBF16View kv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    const std::uint32_t* sel_pos,
    std::uint32_t keep_len,
    std::uint32_t recent_begin,
    std::uint32_t recent_len,
    bf16_t* tmp_k,
    bf16_t* tmp_v) {
    const std::uint32_t idx = blockIdx.x;
    const std::uint32_t kvh = blockIdx.y;
    const std::uint32_t d = threadIdx.x;
    if (idx >= keep_len + recent_len || kvh >= kv.kv_heads || d >= kv.head_dim) return;
    const std::uint32_t src_pos = (idx < keep_len) ? sel_pos[idx] : (recent_begin + (idx - keep_len));
    const std::uint32_t p = block_table[src_pos / kv.page_tokens];
    const std::uint32_t off = src_pos % kv.page_tokens;
    const std::uint64_t src_off =
        static_cast<std::uint64_t>(kv_layer) * kv.elems_per_layer +
        static_cast<std::uint64_t>(p) * kv.elems_per_page +
        static_cast<std::uint64_t>(off) * kv.elems_per_token +
        static_cast<std::uint64_t>(kvh) * kv.head_dim + d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(idx) * kv.kv_heads + kvh) * kv.head_dim + d;
    tmp_k[dst_off] = kv.k_pool[src_off];
    tmp_v[dst_off] = kv.v_pool[src_off];
}

__global__ __launch_bounds__(128u)
void muse_crystal_dropped_mean_f32_kernel(
    state::PagedKVPoolBF16View kv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    const std::uint32_t* drop_pos,
    std::uint32_t drop_len,
    float* out_k,
    float* out_v) {
    const std::uint32_t kvh = blockIdx.x;
    const std::uint32_t d = threadIdx.x;
    if (kvh >= kv.kv_heads || d >= kv.head_dim || drop_len == 0u) return;
    const std::uint64_t layer_base = static_cast<std::uint64_t>(kv_layer) * kv.elems_per_layer;
    const std::uint64_t head_off = static_cast<std::uint64_t>(kvh) * kv.head_dim + d;
    float sum_k = 0.0f;
    float sum_v = 0.0f;
    for (std::uint32_t i = 0u; i < drop_len; ++i) {
        const std::uint32_t pos = drop_pos[i];
        const std::uint32_t p = block_table[pos / kv.page_tokens];
        const std::uint32_t off = pos % kv.page_tokens;
        const std::uint64_t elem =
            layer_base + static_cast<std::uint64_t>(p) * kv.elems_per_page +
            static_cast<std::uint64_t>(off) * kv.elems_per_token + head_off;
        sum_k += bf16_to_f32(kv.k_pool[elem]);
        sum_v += bf16_to_f32(kv.v_pool[elem]);
    }
    const float inv = 1.0f / static_cast<float>(drop_len);
    const std::size_t dst = static_cast<std::size_t>(kvh) * kv.head_dim + d;
    out_k[dst] = sum_k * inv;
    out_v[dst] = sum_v * inv;
}

__global__ __launch_bounds__(128u)
void muse_crystal_scatter_bf16_kernel(
    state::PagedKVPoolBF16View kv,
    const std::uint32_t* block_table,
    std::uint32_t kv_layer,
    std::uint32_t dst_begin,
    std::uint32_t total_rows,
    const bf16_t* tmp_k,
    const bf16_t* tmp_v) {
    const std::uint32_t idx = blockIdx.x;
    const std::uint32_t kvh = blockIdx.y;
    const std::uint32_t d = threadIdx.x;
    if (idx >= total_rows || kvh >= kv.kv_heads || d >= kv.head_dim) return;
    const std::uint32_t dst_pos = dst_begin + idx;
    const std::uint32_t p = block_table[dst_pos / kv.page_tokens];
    const std::uint32_t off = dst_pos % kv.page_tokens;
    const std::uint64_t dst_off =
        static_cast<std::uint64_t>(kv_layer) * kv.elems_per_layer +
        static_cast<std::uint64_t>(p) * kv.elems_per_page +
        static_cast<std::uint64_t>(off) * kv.elems_per_token +
        static_cast<std::uint64_t>(kvh) * kv.head_dim + d;
    const std::size_t s_off =
        (static_cast<std::size_t>(idx) * kv.kv_heads + kvh) * kv.head_dim + d;
    kv.k_pool[dst_off] = tmp_k[s_off];
    kv.v_pool[dst_off] = tmp_v[s_off];
}

__global__ __launch_bounds__(256u)
void muse_crystal_global_attn_bf16_kernel(
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    state::PagedKVPoolBF16View kv,
    const std::uint32_t* block_tables,
    std::uint32_t block_table_stride,
    const std::uint32_t* row_slots,
    const std::uint32_t* row_shifted_pos,
    const std::uint32_t* row_mass_flag,
    const float* row_mass_bias,
    const float* layer_mass_k,
    const float* layer_mass_v,
    std::uint32_t kv_layer) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t kvh = qh / (q_heads / kv_heads);
    const std::uint32_t d0 = lane * 4u;

    const std::uint32_t slot = row_slots[row];
    const std::uint32_t* bt = block_tables + static_cast<std::size_t>(slot) * block_table_stride;
    const std::uint32_t visible = row_shifted_pos[row] + 1u;

    const bf16_t* q_ptr =
        q_ready + static_cast<std::size_t>(row) * q_row_stride +
        static_cast<std::size_t>(qh) * head_dim + d0;
    float qv[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        qv[e] = bf16_to_f32(q_ptr[e]);
    }

    const std::uint64_t layer_base = static_cast<std::uint64_t>(kv_layer) * kv.elems_per_layer;
    const std::uint64_t head_off = static_cast<std::uint64_t>(kvh) * head_dim + d0;

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t pos = wave; pos < visible; pos += 8u) {
        const std::uint32_t p = bt[pos / kv.page_tokens];
        const std::uint32_t off = pos % kv.page_tokens;
        const std::uint64_t elem =
            layer_base + static_cast<std::uint64_t>(p) * kv.elems_per_page +
            static_cast<std::uint64_t>(off) * kv.elems_per_token + head_off;
        float dot = 0.0f;
        float vv[4];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * bf16_to_f32(kv.k_pool[elem + e]);
            vv[e] = bf16_to_f32(kv.v_pool[elem + e]);
        }
        const float score = kernel::device::wave32_sum(dot) * sm_scale;
        const float next_max = fmaxf(run_max, score);
        const float alpha = (run_sum > 0.0f) ? __expf(run_max - next_max) : 0.0f;
        const float weight = __expf(score - next_max);
        run_sum = run_sum * alpha + weight;
        run_max = next_max;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            acc[e] = acc[e] * alpha + weight * vv[e];
        }
    }

    if (wave == 0u && row_mass_flag[row] != 0u && layer_mass_k != nullptr && layer_mass_v != nullptr) {
        const std::size_t m_off = static_cast<std::size_t>(kvh) * head_dim + d0;
        float dot = 0.0f;
        float mv[4];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * layer_mass_k[m_off + e];
            mv[e] = layer_mass_v[m_off + e];
        }
        const float score = kernel::device::wave32_sum(dot) * sm_scale + row_mass_bias[row];
        const float next_max = fmaxf(run_max, score);
        const float alpha = (run_sum > 0.0f) ? __expf(run_max - next_max) : 0.0f;
        const float weight = __expf(score - next_max);
        run_sum = run_sum * alpha + weight;
        run_max = next_max;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            acc[e] = acc[e] * alpha + weight * mv[e];
        }
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][128];
    if (lane == 0u) {
        s_max[wave] = run_max;
        s_sum[wave] = run_sum;
    }
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        s_acc[wave][d0 + e] = acc[e];
    }
    __syncthreads();

    if (wave == 0u) {
        float g_max = -FLT_MAX;
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f) {
                const float scale_w = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * scale_w;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    g_acc[e] += s_acc[w][d0 + e] * scale_w;
                }
            }
        }
        const float inv = (g_sum > 1e-12f) ? (1.0f / g_sum) : 0.0f;
        float* out_ptr =
            output + static_cast<std::size_t>(row) * output_row_stride +
            static_cast<std::size_t>(qh) * head_dim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out_ptr[e] = g_acc[e] * inv;
        }
    }
}

__global__ __launch_bounds__(256u)
void muse_crystal_swa_attn_bf16_kernel(
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    state::PagedKVPoolBF16View swa_kv,
    const std::uint32_t* swa_block_tables,
    std::uint32_t swa_bt_stride,
    std::uint32_t default_swa_window,
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    const std::uint32_t* row_swa_floor,
    std::uint32_t swa_layer) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t kvh = qh / (q_heads / kv_heads);
    const std::uint32_t d0 = lane * 4u;

    const std::uint32_t slot = row_slots[row];
    const std::uint32_t* bt = swa_block_tables + static_cast<std::size_t>(slot) * swa_bt_stride;
    const std::uint32_t q_pos = row_positions[row];
    const std::uint32_t visible = q_pos + 1u;
    std::uint32_t min_pos = (default_swa_window != 0u && visible > default_swa_window)
                                ? (visible - default_swa_window)
                                : 0u;
    const std::uint32_t floor_pos = row_swa_floor[row];
    if (floor_pos > min_pos && floor_pos < visible) {
        min_pos = floor_pos;
    }

    const bf16_t* q_ptr =
        q_ready + static_cast<std::size_t>(row) * q_row_stride +
        static_cast<std::size_t>(qh) * head_dim + d0;
    float qv[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        qv[e] = bf16_to_f32(q_ptr[e]);
    }

    const std::uint64_t layer_base = static_cast<std::uint64_t>(swa_layer) * swa_kv.elems_per_layer;
    const std::uint64_t head_off = static_cast<std::uint64_t>(kvh) * head_dim + d0;

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t pos = min_pos + wave; pos < visible; pos += 8u) {
        const std::uint32_t p = bt[pos / swa_kv.page_tokens];
        const std::uint32_t off = pos % swa_kv.page_tokens;
        const std::uint64_t elem =
            layer_base + static_cast<std::uint64_t>(p) * swa_kv.elems_per_page +
            static_cast<std::uint64_t>(off) * swa_kv.elems_per_token + head_off;
        float dot = 0.0f;
        float vv[4];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            dot += qv[e] * bf16_to_f32(swa_kv.k_pool[elem + e]);
            vv[e] = bf16_to_f32(swa_kv.v_pool[elem + e]);
        }
        const float score = kernel::device::wave32_sum(dot) * sm_scale;
        const float next_max = fmaxf(run_max, score);
        const float alpha = (run_sum > 0.0f) ? __expf(run_max - next_max) : 0.0f;
        const float weight = __expf(score - next_max);
        run_sum = run_sum * alpha + weight;
        run_max = next_max;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            acc[e] = acc[e] * alpha + weight * vv[e];
        }
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][128];
    if (lane == 0u) {
        s_max[wave] = run_max;
        s_sum[wave] = run_sum;
    }
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        s_acc[wave][d0 + e] = acc[e];
    }
    __syncthreads();

    if (wave == 0u) {
        float g_max = -FLT_MAX;
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            if (s_sum[w] > 0.0f) {
                const float scale_w = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * scale_w;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    g_acc[e] += s_acc[w][d0 + e] * scale_w;
                }
            }
        }
        const float inv = (g_sum > 1e-12f) ? (1.0f / g_sum) : 0.0f;
        float* out_ptr =
            output + static_cast<std::size_t>(row) * output_row_stride +
            static_cast<std::size_t>(qh) * head_dim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out_ptr[e] = g_acc[e] * inv;
        }
    }
}

}

void muse_nope_crystal_begin_session(
    std::uint32_t record_q_slot,
    std::uint32_t w_obs,
    std::uint32_t expected_ranks) noexcept {
    std::lock_guard<std::mutex> lk(g_ext_mu);
    g_ext_ctrl = MuseNopeCrystalExternalControl{};
    g_ext_ctrl.session_active = true;
    g_ext_ctrl.record_q_slot = record_q_slot;
    g_ext_ctrl.w_obs = std::clamp<std::uint32_t>(w_obs, 8u, 128u);
    g_ext_ctrl.expected_ranks = std::max<std::uint32_t>(1u, expected_ranks);
    g_ext_epoch.fetch_add(1u, std::memory_order_acq_rel);
    g_ext_needs_direct.store(true, std::memory_order_release);
    g_ext_active.store(true, std::memory_order_release);
}

void muse_nope_crystal_arm_slot(
    std::uint32_t dst_slot,
    std::uint32_t src_q_slot,
    std::uint32_t prompt_len,
    float keep_ratio,
    std::uint32_t w_keep,
    float mass_bias_scale) noexcept {
    std::lock_guard<std::mutex> lk(g_ext_mu);
    g_ext_ctrl.pending_arm = true;
    g_ext_ctrl.arm_epoch += 1u;
    g_ext_ctrl.arm_completed_ranks = 0u;
    g_ext_ctrl.arm_dst_slot = dst_slot;
    g_ext_ctrl.arm_src_q_slot = src_q_slot;
    g_ext_ctrl.arm_prompt_len = prompt_len;
    g_ext_ctrl.arm_keep_ratio = std::clamp(keep_ratio, 0.02f, 0.80f);
    g_ext_ctrl.arm_w_keep = std::max<std::uint32_t>(16u, w_keep);
    g_ext_ctrl.arm_mass_bias_scale = std::clamp(mass_bias_scale, 0.0f, 2.0f);
    g_ext_needs_direct.store(true, std::memory_order_release);
}

void muse_nope_crystal_end_session() noexcept {
    std::lock_guard<std::mutex> lk(g_ext_mu);
    g_ext_ctrl.session_active = false;
    g_ext_ctrl.pending_arm = false;
    g_ext_needs_direct.store(false, std::memory_order_release);
    g_ext_active.store(false, std::memory_order_release);
}

bool muse_nope_crystal_any_active() noexcept {
    return g_ext_active.load(std::memory_order_acquire) ||
           read_nope_crystal_config_from_env().enabled;
}

bool muse_nope_crystal_needs_direct_forward() noexcept {
    return g_ext_needs_direct.load(std::memory_order_acquire) ||
           read_nope_crystal_config_from_env().enabled;
}

MuseNopeCrystalExternalControl muse_nope_crystal_snapshot_control() noexcept {
    std::lock_guard<std::mutex> lk(g_ext_mu);
    return g_ext_ctrl;
}

MuseNopeCrystalConfig read_nope_crystal_config_from_env() noexcept {
    MuseNopeCrystalConfig cfg{};
    cfg.enabled = parse_env_bool("SHELF_MUSE_NOPE_CRYSTAL", false);
    if (!cfg.enabled) return cfg;
    cfg.trigger_tokens = std::max<std::uint32_t>(256u, parse_env_u32("SHELF_MUSE_NOPE_CRYSTAL_TRIGGER", 2800u));
    cfg.keep_ratio = std::clamp(parse_env_f32("SHELF_MUSE_NOPE_CRYSTAL_KEEP_RATIO", 0.10f), 0.02f, 0.80f);
    cfg.w_keep = std::max<std::uint32_t>(16u, parse_env_u32("SHELF_MUSE_NOPE_CRYSTAL_W_KEEP", 192u));
    cfg.w_obs = std::clamp<std::uint32_t>(parse_env_u32("SHELF_MUSE_NOPE_CRYSTAL_W_OBS", 64u), 8u, 128u);
    cfg.prompt_obs = std::clamp<std::uint32_t>(parse_env_u32("SHELF_MUSE_NOPE_CRYSTAL_PROMPT_OBS", 32u), 0u, 64u);
    cfg.mass_bias_scale = std::clamp(parse_env_f32("SHELF_MUSE_NOPE_CRYSTAL_MASS_BIAS", 0.0f), 0.0f, 2.0f);
    cfg.log_events = parse_env_bool("SHELF_MUSE_NOPE_CRYSTAL_LOG", true);
    if (const char* qm = std::getenv("SHELF_MUSE_NOPE_CRYSTAL_Q_MODE")) {
        if (std::strcmp(qm, "prompt_recent") == 0) {
            cfg.q_mode = MuseNopeCrystalQMode::PromptAndRecent;
        }
    }
    if (const char* sm = std::getenv("SHELF_MUSE_NOPE_CRYSTAL_SWA_MODE")) {
        if (std::strcmp(sm, "full") == 0) {
            cfg.swa_mode = MuseNopeCrystalSwaMode::Full;
        } else if (std::strcmp(sm, "reset") == 0) {
            cfg.swa_mode = MuseNopeCrystalSwaMode::Reset;
        }
    }
    return cfg;
}

Status MuseNopeCrystalSpikeState::preallocate(
    std::uint32_t num_global_layers,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    std::uint32_t max_obs_q,
    std::uint32_t max_prompt_q,
    std::uint32_t max_seq_cap,
    std::uint32_t max_rows) {
    return ensure_buffers(
        num_global_layers, q_heads, kv_heads, head_dim,
        max_obs_q, max_prompt_q, max_seq_cap, max_rows);
}

Status MuseNopeCrystalSpikeState::ensure_buffers(
    std::uint32_t num_global_layers,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    std::uint32_t max_obs_q,
    std::uint32_t max_prompt_q,
    std::uint32_t max_seq_cap,
    std::uint32_t max_rows) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    if (d_recent_q_ != nullptr) {
        if (device_id_ == dev &&
            num_global_layers_ == num_global_layers &&
            q_heads_ == q_heads &&
            kv_heads_ == kv_heads &&
            head_dim_ == head_dim &&
            max_obs_q_ >= max_obs_q &&
            max_prompt_q_ >= max_prompt_q &&
            max_seq_cap_ >= max_seq_cap &&
            max_rows_cap_ >= max_rows) {
            return Status::make_ok();
        }
        return Status::out_of_range(
            "nope_crystal buffers exceeded preallocated capacity", __FILE__, __LINE__);
    }
    device_id_ = dev;
    num_global_layers_ = num_global_layers;
    q_heads_ = q_heads;
    kv_heads_ = kv_heads;
    head_dim_ = head_dim;
    max_obs_q_ = std::max<std::uint32_t>(256u, max_obs_q);
    max_prompt_q_ = std::max<std::uint32_t>(64u, max_prompt_q);
    max_seq_cap_ = std::max<std::uint32_t>(12288u, max_seq_cap);
    max_tmp_cap_ = std::min<std::uint32_t>(max_seq_cap_, 16384u);
    max_rows_cap_ = std::max<std::uint32_t>(8192u, max_rows);

    const std::size_t q_row_elems = static_cast<std::size_t>(q_heads_) * head_dim_;
    const std::size_t kv_row_elems = static_cast<std::size_t>(kv_heads_) * head_dim_;

    auto alloc_buf = [&](auto** ptr, std::size_t count) -> Status {
        if (hipMalloc(ptr, count * sizeof(**ptr)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("nope_crystal hipMalloc", "allocation failed", __FILE__, __LINE__);
        }
        return Status::make_ok();
    };
    auto alloc_host_pinned = [&](auto** ptr, std::size_t count) -> Status {
        if (hipHostMalloc(reinterpret_cast<void**>(ptr), count * sizeof(**ptr),
                          hipHostMallocDefault) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("nope_crystal hipHostMalloc", "allocation failed", __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    Status s = alloc_buf(&d_recent_q_, static_cast<std::size_t>(num_global_layers_) * max_obs_q_ * q_row_elems);
    if (!s.ok()) return s;
    s = alloc_buf(&d_prompt_q_, static_cast<std::size_t>(num_global_layers_) * max_prompt_q_ * q_row_elems);
    if (!s.ok()) return s;
    s = alloc_buf(&d_obs_q_, static_cast<std::size_t>(max_obs_q_ + max_prompt_q_) * q_row_elems);
    if (!s.ok()) return s;
    s = alloc_buf(&d_scores_, max_seq_cap_);
    if (!s.ok()) return s;
    s = alloc_buf(&d_sel_pos_, max_seq_cap_);
    if (!s.ok()) return s;
    s = alloc_buf(&d_drop_pos_, max_seq_cap_);
    if (!s.ok()) return s;
    s = alloc_buf(&d_tmp_k_, static_cast<std::size_t>(max_tmp_cap_) * kv_row_elems);
    if (!s.ok()) return s;
    s = alloc_buf(&d_tmp_v_, static_cast<std::size_t>(max_tmp_cap_) * kv_row_elems);
    if (!s.ok()) return s;
    s = alloc_buf(&d_mass_k_all_, static_cast<std::size_t>(num_global_layers_) * kv_row_elems);
    if (!s.ok()) return s;
    s = alloc_buf(&d_mass_v_all_, static_cast<std::size_t>(num_global_layers_) * kv_row_elems);
    if (!s.ok()) return s;
    s = alloc_buf(&d_shifted_pos_pre_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_buf(&d_shifted_pos_post_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_buf(&d_row_swa_floor_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_buf(&d_row_mass_bias_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_buf(&d_row_mass_slot_flag_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_row_slots_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_row_pos_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_shifted_pre_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_shifted_post_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_row_swa_floor_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_row_mass_bias_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_row_mass_flag_, max_rows_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_scores_, max_seq_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_sel_pos_, max_seq_cap_);
    if (!s.ok()) return s;
    s = alloc_host_pinned(&h_drop_pos_, max_seq_cap_);
    if (!s.ok()) return s;
    return Status::make_ok();
}

Status MuseNopeCrystalSpikeState::prepare_step(
    const MuseNopeCrystalConfig& cfg,
    std::uint32_t num_global_layers,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    std::uint32_t default_swa_window,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream,
    MuseNopeCrystalStepPlan& out_plan) {
    (void)default_swa_window;
    out_plan = MuseNopeCrystalStepPlan{};
    step_fires_.clear();
    step_rec_qs_.clear();

    const bool ext_on = g_ext_active.load(std::memory_order_acquire);
    const bool is_bf16 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::BF16);
    const bool is_rotg4 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::ROTG4) &&
        (ctx.model_state.kv_rotg4.format.k_bits == 4u || ctx.model_state.kv_rotg4.format.k_bits == 5u) &&
        ctx.model_state.kv_rotg4.format.v_bits == 4u;
    if ((!cfg.enabled && !ext_on) || ctx.staged_requests == nullptr ||
        ctx.staged_request_count == 0u || ctx.row_sequence_slots == nullptr ||
        ctx.row_positions == nullptr || ctx.actual_rows == 0u || head_dim != 128u ||
        num_global_layers == 0u || (!is_bf16 && !is_rotg4)) {
        return Status::make_ok();
    }

    const std::uint32_t rows = ctx.actual_rows;
    const std::uint32_t page_tokens = is_rotg4 ? ctx.model_state.kv_rotg4.page_tokens : ctx.model_state.kv_bf16.page_tokens;
    const std::uint32_t max_seq_cap = std::max<std::uint32_t>(
        12288u, ctx.model_state.block_table.block_table_stride * page_tokens);
    const std::uint32_t w_obs_req = ext_on ? g_ext_ctrl.w_obs : cfg.w_obs;
    Status s = ensure_buffers(
        num_global_layers, q_heads, kv_heads, head_dim,
        w_obs_req, std::max<std::uint32_t>(1u, cfg.prompt_obs), max_seq_cap, rows);
    if (!s.ok()) return s;

    if (ext_on) {
        const std::uint64_t ep = g_ext_epoch.load(std::memory_order_acquire);
        if (ep != session_epoch_seen_) {
            slots_.clear();
            session_epoch_seen_ = ep;
            arm_epoch_seen_ = 0u;
        }
    }

    if (hipMemcpyAsync(h_row_slots_, ctx.row_sequence_slots,
                       rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_row_pos_, ctx.row_positions,
                       rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("nope_crystal D2H row meta", "failed", __FILE__, __LINE__);
    }

    std::uint32_t max_slot = 0u;
    for (std::uint32_t r = 0u; r < rows; ++r) {
        if (h_row_slots_[r] > max_slot) max_slot = h_row_slots_[r];
    }
    if (max_slot >= slots_.size()) {
        slots_.resize(max_slot + 1u);
    }

    MuseNopeCrystalExternalControl ext_snap{};
    if (ext_on) {
        std::lock_guard<std::mutex> lk(g_ext_mu);
        ext_snap = g_ext_ctrl;
    }

    if (ext_on && ext_snap.pending_arm &&
        ext_snap.arm_epoch != arm_epoch_seen_ &&
        ext_snap.arm_dst_slot < slots_.size()) {
        for (std::uint32_t ri = 0u; ri < ctx.staged_request_count; ++ri) {
            const auto& req = ctx.staged_requests[ri];
            if (req.row_begin >= rows) continue;
            const std::uint32_t sl = h_row_slots_[req.row_begin];
            if (sl != ext_snap.arm_dst_slot) continue;
            const std::uint32_t cur_pos = h_row_pos_[req.row_begin + req.row_count - 1u];
            const std::uint32_t mid_begin = ext_snap.arm_prompt_len;
            const std::uint32_t mid_end = (cur_pos + 1u > ext_snap.arm_w_keep) ? (cur_pos + 1u - ext_snap.arm_w_keep) : 0u;
            const std::uint32_t mid_len = (mid_end > mid_begin) ? (mid_end - mid_begin) : 0u;
            if (mid_len > 64u) {
                const std::uint32_t keep_len = std::max<std::uint32_t>(
                    16u, std::min<std::uint32_t>(mid_len - 1u, static_cast<std::uint32_t>(std::lround(mid_len * ext_snap.arm_keep_ratio))));
                const std::uint32_t drop_len = mid_len - keep_len;
                SlotTrack& tr = slots_[sl];
                tr.compacted = true;
                tr.prompt_len = mid_begin;
                tr.dropped_count = drop_len;
                tr.mid_len = mid_len;
                tr.keep_len = keep_len;
                tr.w_keep = ext_snap.arm_w_keep;
                tr.keep_ratio = ext_snap.arm_keep_ratio;
                tr.mass_bias_scale = ext_snap.arm_mass_bias_scale;
                tr.swa_floor_pos = mid_end;
                tr.mass_bias = (ext_snap.arm_mass_bias_scale > 0.0f && drop_len > 0u)
                                   ? (ext_snap.arm_mass_bias_scale * std::log(static_cast<float>(drop_len)))
                                   : 0.0f;
                tr.mass_ratio_sum = 0.0;
                tr.mass_ratio_layers = 0u;
                step_fires_.push_back(FireReq{
                    .slot = sl,
                    .src_q_slot = ext_snap.arm_src_q_slot,
                    .row_idx = req.row_begin,
                    .prompt_len = mid_begin,
                    .cur_pos = cur_pos,
                    .w_keep = ext_snap.arm_w_keep,
                    .keep_len = keep_len,
                    .mass_bias_scale = ext_snap.arm_mass_bias_scale,
                });
                arm_epoch_seen_ = ext_snap.arm_epoch;
            }
            break;
        }
    }

    for (std::uint32_t ri = 0u; ri < ctx.staged_request_count; ++ri) {
        const auto& req = ctx.staged_requests[ri];
        if (req.row_begin >= rows || req.row_count == 0u) continue;
        const std::uint32_t sl = h_row_slots_[req.row_begin];
        const bool is_pref = (req.execution_class == ::shelf::runtime::ExecutionClass::PREFILL);
        const std::uint64_t hid = ::shelf::runtime::request_handle_key(req.request_handle);
        const std::uint32_t cur_pos = h_row_pos_[req.row_begin + req.row_count - 1u];
        SlotTrack& tr = slots_[sl];

        if (!ext_on) {
            if ((is_pref && req.prefix_length == 0u) || tr.handle_id != hid || cur_pos < tr.last_pos) {
                tr = SlotTrack{};
                tr.handle_id = hid;
                tr.prompt_len = is_pref ? (req.prefix_length + req.row_count) : req.prefix_length;
            } else if (is_pref) {
                tr.prompt_len = req.prefix_length + req.row_count;
            }
            tr.last_pos = cur_pos;

            if (is_pref) {
                step_rec_qs_.push_back(RecordQReq{sl, req.row_begin, req.row_count, true});
            } else if (!tr.compacted) {
                step_rec_qs_.push_back(RecordQReq{sl, req.row_begin, 1u, false});
                const std::uint32_t gen_tokens = (cur_pos + 1u > tr.prompt_len) ? (cur_pos + 1u - tr.prompt_len) : 0u;
                if (req.row_count == 1u && gen_tokens >= cfg.trigger_tokens && gen_tokens > cfg.w_keep + 128u) {
                    const std::uint32_t mid_begin = tr.prompt_len;
                    const std::uint32_t mid_end = cur_pos + 1u - cfg.w_keep;
                    const std::uint32_t mid_len = mid_end - mid_begin;
                    const std::uint32_t keep_len = std::max<std::uint32_t>(
                        16u, std::min<std::uint32_t>(mid_len - 1u, static_cast<std::uint32_t>(std::lround(mid_len * cfg.keep_ratio))));
                    const std::uint32_t drop_len = mid_len - keep_len;
                    if (drop_len > 0u) {
                        tr.compacted = true;
                        tr.dropped_count = drop_len;
                        tr.mid_len = mid_len;
                        tr.keep_len = keep_len;
                        tr.w_keep = cfg.w_keep;
                        tr.keep_ratio = cfg.keep_ratio;
                        tr.mass_bias_scale = cfg.mass_bias_scale;
                        tr.mass_ratio_sum = 0.0;
                        tr.mass_ratio_layers = 0u;
                        if (cfg.swa_mode == MuseNopeCrystalSwaMode::Floor) {
                            tr.swa_floor_pos = mid_end;
                        } else if (cfg.swa_mode == MuseNopeCrystalSwaMode::Reset) {
                            tr.swa_floor_pos = cur_pos;
                        } else {
                            tr.swa_floor_pos = 0u;
                        }
                        tr.mass_bias = (cfg.mass_bias_scale > 0.0f)
                                           ? (cfg.mass_bias_scale * std::log(static_cast<float>(drop_len)))
                                           : 0.0f;
                        step_fires_.push_back(FireReq{
                            .slot = sl,
                            .src_q_slot = sl,
                            .row_idx = req.row_begin,
                            .prompt_len = mid_begin,
                            .cur_pos = cur_pos,
                            .w_keep = cfg.w_keep,
                            .keep_len = keep_len,
                            .mass_bias_scale = cfg.mass_bias_scale,
                        });
                    }
                }
            }
        } else {
            if (!is_pref && sl == ext_snap.record_q_slot && !tr.compacted && req.row_count == 1u) {
                step_rec_qs_.push_back(RecordQReq{sl, req.row_begin, 1u, false});
            }
        }
    }

    auto is_firing_slot = [&](std::uint32_t sl) -> bool {
        for (const auto& f : step_fires_) {
            if (f.slot == sl) return true;
        }
        return false;
    };

    bool any_compacted = false;
    bool any_swa_floor = false;
    bool any_mass = false;
    std::uint32_t min_drop_among_all = UINT32_MAX;

    for (std::uint32_t r = 0u; r < rows; ++r) {
        const std::uint32_t sl = h_row_slots_[r];
        const std::uint32_t p = h_row_pos_[r];
        const SlotTrack& tr = slots_[sl];
        const bool fire_sl = is_firing_slot(sl);
        const std::uint32_t drop_pre = (tr.compacted && !fire_sl) ? tr.dropped_count : 0u;
        const std::uint32_t drop_post = tr.compacted ? tr.dropped_count : 0u;
        h_shifted_pre_[r] = (p >= drop_pre) ? (p - drop_pre) : 0u;
        h_shifted_post_[r] = (p >= drop_post) ? (p - drop_post) : 0u;
        h_row_swa_floor_[r] = tr.compacted ? tr.swa_floor_pos : 0u;
        h_row_mass_bias_[r] = tr.compacted ? tr.mass_bias : 0.0f;
        h_row_mass_flag_[r] = (tr.compacted && tr.mass_bias > 0.0f) ? 1u : 0u;
        if (tr.compacted) any_compacted = true;
        if (h_row_swa_floor_[r] > 0u) any_swa_floor = true;
        if (h_row_mass_flag_[r] != 0u) any_mass = true;
        if (drop_post < min_drop_among_all) min_drop_among_all = drop_post;
    }

    out_plan.active = true;
    out_plan.is_rotg4 = is_rotg4;
    out_plan.has_any_compacted = any_compacted;
    out_plan.has_any_fire_now = !step_fires_.empty();
    out_plan.need_custom_swa_attn = any_swa_floor;
    out_plan.need_custom_global_attn = any_compacted && (any_mass || ctx.staged_request_count > 1u || ctx.num_prefill_requests > 0u);
    out_plan.num_rows = rows;
    out_plan.max_vis_reduction = (min_drop_among_all == UINT32_MAX) ? 0u : min_drop_among_all;

    if (any_compacted) {
        if (hipMemcpyAsync(d_shifted_pos_pre_, h_shifted_pre_, rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_shifted_pos_post_, h_shifted_post_, rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_row_swa_floor_, h_row_swa_floor_, rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_row_mass_bias_, h_row_mass_bias_, rows * sizeof(float), hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_row_mass_slot_flag_, h_row_mass_flag_, rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("nope_crystal H2D plan arrays", "failed", __FILE__, __LINE__);
        }
        out_plan.shifted_positions_pre_append = d_shifted_pos_pre_;
        out_plan.shifted_positions_post_fire = d_shifted_pos_post_;
    }

    return Status::make_ok();
}

Status MuseNopeCrystalSpikeState::on_global_layer_post_append(
    const MuseNopeCrystalConfig& cfg,
    const MuseNopeCrystalStepPlan& plan,
    std::uint32_t global_layer_idx,
    std::uint32_t kv_layer_idx,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float sm_scale,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!plan.active || global_layer_idx >= num_global_layers_) return Status::make_ok();
    const std::size_t q_row_elems = static_cast<std::size_t>(q_heads_) * head_dim_;
    const std::uint32_t w_obs_eff = g_ext_active.load(std::memory_order_acquire) ? g_ext_ctrl.w_obs : cfg.w_obs;

    for (const auto& rq : step_rec_qs_) {
        if (rq.slot >= slots_.size()) continue;
        SlotTrack& tr = slots_[rq.slot];
        if (rq.is_prefill) {
            if (cfg.prompt_obs > 0u) {
                const std::uint32_t take = std::min<std::uint32_t>(rq.row_count, cfg.prompt_obs);
                const std::uint32_t src_row0 = rq.row_begin + rq.row_count - take;
                bf16_t* dst_base = d_prompt_q_ +
                    static_cast<std::size_t>(global_layer_idx) * max_prompt_q_ * q_row_elems;
                for (std::uint32_t r = 0u; r < take; ++r) {
                    if (hipMemcpyAsync(
                            dst_base + static_cast<std::size_t>(r) * q_row_elems,
                            q_ready + static_cast<std::size_t>(src_row0 + r) * q_row_stride,
                            q_row_elems * sizeof(bf16_t),
                            hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                        return Status::hip_error("nope_crystal copy prompt_q", "failed", __FILE__, __LINE__);
                    }
                }
                if (global_layer_idx + 1u == num_global_layers_) {
                    tr.prompt_q_count = take;
                }
            }
        } else {
            const std::uint32_t write_idx = tr.recent_q_write % w_obs_eff;
            bf16_t* dst = d_recent_q_ +
                (static_cast<std::size_t>(global_layer_idx) * max_obs_q_ + write_idx) * q_row_elems;
            if (hipMemcpyAsync(
                    dst,
                    q_ready + static_cast<std::size_t>(rq.row_begin) * q_row_stride,
                    q_row_elems * sizeof(bf16_t),
                    hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                return Status::hip_error("nope_crystal copy recent_q", "failed", __FILE__, __LINE__);
            }
        }
    }

    for (const auto& f : step_fires_) {
        if (f.slot >= slots_.size() || f.src_q_slot >= slots_.size()) continue;
        SlotTrack& tr = slots_[f.slot];
        const SlotTrack& src_tr = slots_[f.src_q_slot];
        const std::uint32_t total_vis = f.cur_pos + 1u;
        const std::uint32_t mid_begin = f.prompt_len;
        const std::uint32_t mid_end = total_vis - f.w_keep;
        const std::uint32_t mid_len = mid_end - mid_begin;
        const std::uint32_t keep_len = f.keep_len;
        const std::uint32_t drop_len = mid_len - keep_len;

        const std::uint32_t n_recent = std::min<std::uint32_t>(w_obs_eff, src_tr.recent_q_count);
        const std::uint32_t n_prompt =
            (!g_ext_active.load(std::memory_order_acquire) && cfg.q_mode == MuseNopeCrystalQMode::PromptAndRecent)
                ? src_tr.prompt_q_count
                : 0u;
        std::uint32_t n_obs = n_recent + n_prompt;
        if (n_obs == 0u) {
            if (hipMemcpyAsync(
                    d_obs_q_,
                    q_ready + static_cast<std::size_t>(f.row_idx) * q_row_stride,
                    q_row_elems * sizeof(bf16_t),
                    hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                return Status::hip_error("nope_crystal stage fallback q", "failed", __FILE__, __LINE__);
            }
            n_obs = 1u;
        } else {
            const bf16_t* recent_base = d_recent_q_ +
                static_cast<std::size_t>(global_layer_idx) * max_obs_q_ * q_row_elems;
            if (hipMemcpyAsync(
                    d_obs_q_, recent_base,
                    static_cast<std::size_t>(n_recent) * q_row_elems * sizeof(bf16_t),
                    hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                return Status::hip_error("nope_crystal stage recent_q", "failed", __FILE__, __LINE__);
            }
            if (n_prompt > 0u) {
                const bf16_t* prompt_base = d_prompt_q_ +
                    static_cast<std::size_t>(global_layer_idx) * max_prompt_q_ * q_row_elems;
                if (hipMemcpyAsync(
                        d_obs_q_ + static_cast<std::size_t>(n_recent) * q_row_elems,
                        prompt_base,
                        static_cast<std::size_t>(n_prompt) * q_row_elems * sizeof(bf16_t),
                        hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    return Status::hip_error("nope_crystal stage prompt_q", "failed", __FILE__, __LINE__);
                }
            }
        }

        if (hipMemsetAsync(d_scores_, 0, static_cast<std::size_t>(mid_len) * sizeof(float), stream) != hipSuccess) {
            return Status::hip_error("nope_crystal memset scores", "failed", __FILE__, __LINE__);
        }

        const std::uint32_t* bt_row = ctx.model_state.block_table.block_tables +
            static_cast<std::size_t>(f.slot) * ctx.model_state.block_table.block_table_stride;

        if (plan.is_rotg4) {
            hipLaunchKernelGGL(
                muse_crystal_score_rotg4_kernel,
                dim3(n_obs, q_heads_), dim3(256u), 0, stream,
                d_obs_q_, q_heads_, kv_heads_, head_dim_, sm_scale,
                ctx.model_state.kv_rotg4, bt_row, kv_layer_idx,
                total_vis, mid_begin, mid_end, d_scores_);
        } else {
            hipLaunchKernelGGL(
                muse_crystal_score_bf16_kernel,
                dim3(n_obs, q_heads_), dim3(256u), 0, stream,
                d_obs_q_, q_heads_, kv_heads_, head_dim_, sm_scale,
                ctx.model_state.kv_bf16, bt_row, kv_layer_idx,
                total_vis, mid_begin, mid_end, d_scores_);
        }

        const std::uint32_t gather_rows = keep_len + f.w_keep;
        if (mid_len > max_seq_cap_ || gather_rows > max_tmp_cap_) {
            return Status::out_of_range(
                "nope_crystal gather_rows exceeds preallocated scratch", __FILE__, __LINE__);
        }
        if (hipMemcpyAsync(h_scores_, d_scores_, static_cast<std::size_t>(mid_len) * sizeof(float),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return Status::hip_error("nope_crystal D2H scores", "failed", __FILE__, __LINE__);
        }

        std::vector<std::uint32_t> order(mid_len);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(
            order.begin(), order.begin() + keep_len, order.end(),
            [&](std::uint32_t a, std::uint32_t b) {
                if (h_scores_[a] != h_scores_[b]) return h_scores_[a] > h_scores_[b];
                return a < b;
            });

        double total_mass = 0.0;
        double kept_mass = 0.0;
        for (std::uint32_t i = 0u; i < mid_len; ++i) total_mass += static_cast<double>(h_scores_[i]);
        for (std::uint32_t i = 0u; i < keep_len; ++i) {
            const std::uint32_t idx = order[i];
            kept_mass += static_cast<double>(h_scores_[idx]);
            h_sel_pos_[i] = mid_begin + idx;
        }
        std::sort(h_sel_pos_, h_sel_pos_ + keep_len);
        if (total_mass > 1e-12) {
            tr.mass_ratio_sum += kept_mass / total_mass;
            tr.mass_ratio_layers += 1u;
        }

        if (hipMemcpyAsync(d_sel_pos_, h_sel_pos_, static_cast<std::size_t>(keep_len) * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("nope_crystal H2D sel_pos", "failed", __FILE__, __LINE__);
        }

        if (plan.is_rotg4) {
            hipLaunchKernelGGL(
                muse_crystal_gather_rotg4_kernel,
                dim3(gather_rows, kv_heads_), dim3(32u), 0, stream,
                ctx.model_state.kv_rotg4, bt_row, kv_layer_idx,
                d_sel_pos_, keep_len, mid_end, f.w_keep,
                reinterpret_cast<std::uint8_t*>(d_tmp_k_),
                reinterpret_cast<std::uint8_t*>(d_tmp_v_));
        } else {
            hipLaunchKernelGGL(
                muse_crystal_gather_bf16_kernel,
                dim3(gather_rows, kv_heads_), dim3(128u), 0, stream,
                ctx.model_state.kv_bf16, bt_row, kv_layer_idx,
                d_sel_pos_, keep_len, mid_end, f.w_keep,
                d_tmp_k_, d_tmp_v_);
        }

        if (f.mass_bias_scale > 0.0f && drop_len > 0u) {
            for (std::uint32_t i = 0u; i < drop_len; ++i) {
                h_drop_pos_[i] = mid_begin + order[keep_len + i];
            }
            if (hipMemcpyAsync(d_drop_pos_, h_drop_pos_,
                               static_cast<std::size_t>(drop_len) * sizeof(std::uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return Status::hip_error("nope_crystal H2D drop_pos", "failed", __FILE__, __LINE__);
            }
            const std::size_t kv_row_elems = static_cast<std::size_t>(kv_heads_) * head_dim_;
            float* mk = d_mass_k_all_ + static_cast<std::size_t>(global_layer_idx) * kv_row_elems;
            float* mv = d_mass_v_all_ + static_cast<std::size_t>(global_layer_idx) * kv_row_elems;
            if (plan.is_rotg4) {
                hipLaunchKernelGGL(
                    muse_crystal_dropped_mean_rotg4_f32_kernel,
                    dim3(kv_heads_), dim3(32u), 0, stream,
                    ctx.model_state.kv_rotg4, bt_row, kv_layer_idx,
                    d_drop_pos_, drop_len, mk, mv);
            } else {
                hipLaunchKernelGGL(
                    muse_crystal_dropped_mean_f32_kernel,
                    dim3(kv_heads_), dim3(128u), 0, stream,
                    ctx.model_state.kv_bf16, bt_row, kv_layer_idx,
                    d_drop_pos_, drop_len, mk, mv);
            }
        }

        if (plan.is_rotg4) {
            hipLaunchKernelGGL(
                muse_crystal_scatter_rotg4_kernel,
                dim3(gather_rows, kv_heads_), dim3(32u), 0, stream,
                ctx.model_state.kv_rotg4, bt_row, kv_layer_idx,
                mid_begin, gather_rows,
                reinterpret_cast<const std::uint8_t*>(d_tmp_k_),
                reinterpret_cast<const std::uint8_t*>(d_tmp_v_));
        } else {
            hipLaunchKernelGGL(
                muse_crystal_scatter_bf16_kernel,
                dim3(gather_rows, kv_heads_), dim3(128u), 0, stream,
                ctx.model_state.kv_bf16, bt_row, kv_layer_idx,
                mid_begin, gather_rows, d_tmp_k_, d_tmp_v_);
        }
    }

    return Status::make_ok();
}

Status MuseNopeCrystalSpikeState::launch_swa_attention(
    const MuseNopeCrystalStepPlan& plan,
    std::uint32_t swa_layer_idx,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    float sm_scale,
    std::uint32_t default_swa_window,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* swa_view =
        ctx.model_state.state_table.device_view_as<::shelf::state::SwaRingKvPoolDeviceView>(
            ::shelf::state::kStateIdSwaRing);
    if (swa_view == nullptr) {
        return Status::invalid_state("nope_crystal swa_attn: missing SWA view", __FILE__, __LINE__);
    }
    if (plan.is_rotg4) {
        hipLaunchKernelGGL(
            muse_crystal_swa_attn_rotg4_kernel,
            dim3(q_heads_, plan.num_rows), dim3(256u), 0, stream,
            q_ready, q_row_stride, output, output_row_stride,
            q_heads_, kv_heads_, head_dim_, sm_scale,
            swa_view->kv_rotg4,
            swa_view->block_table.block_tables, swa_view->block_table.block_table_stride,
            default_swa_window,
            ctx.row_sequence_slots, ctx.row_positions, d_row_swa_floor_, swa_layer_idx);
    } else {
        hipLaunchKernelGGL(
            muse_crystal_swa_attn_bf16_kernel,
            dim3(q_heads_, plan.num_rows), dim3(256u), 0, stream,
            q_ready, q_row_stride, output, output_row_stride,
            q_heads_, kv_heads_, head_dim_, sm_scale,
            swa_view->kv_bf16,
            swa_view->block_table.block_tables, swa_view->block_table.block_table_stride,
            default_swa_window,
            ctx.row_sequence_slots, ctx.row_positions, d_row_swa_floor_, swa_layer_idx);
    }
    return Status::make_ok();
}

Status MuseNopeCrystalSpikeState::launch_global_attention(
    const MuseNopeCrystalStepPlan& plan,
    std::uint32_t global_layer_idx,
    std::uint32_t kv_layer_idx,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    float sm_scale,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    const std::size_t kv_row_elems = static_cast<std::size_t>(kv_heads_) * head_dim_;
    const float* mk = d_mass_k_all_ + static_cast<std::size_t>(global_layer_idx) * kv_row_elems;
    const float* mv = d_mass_v_all_ + static_cast<std::size_t>(global_layer_idx) * kv_row_elems;
    if (plan.is_rotg4) {
        hipLaunchKernelGGL(
            muse_crystal_global_attn_rotg4_kernel,
            dim3(q_heads_, plan.num_rows), dim3(256u), 0, stream,
            q_ready, q_row_stride, output, output_row_stride,
            q_heads_, kv_heads_, head_dim_, sm_scale,
            ctx.model_state.kv_rotg4,
            ctx.model_state.block_table.block_tables, ctx.model_state.block_table.block_table_stride,
            ctx.row_sequence_slots, plan.shifted_positions_post_fire,
            d_row_mass_slot_flag_, d_row_mass_bias_, mk, mv, kv_layer_idx);
    } else {
        hipLaunchKernelGGL(
            muse_crystal_global_attn_bf16_kernel,
            dim3(q_heads_, plan.num_rows), dim3(256u), 0, stream,
            q_ready, q_row_stride, output, output_row_stride,
            q_heads_, kv_heads_, head_dim_, sm_scale,
            ctx.model_state.kv_bf16,
            ctx.model_state.block_table.block_tables, ctx.model_state.block_table.block_table_stride,
            ctx.row_sequence_slots, plan.shifted_positions_post_fire,
            d_row_mass_slot_flag_, d_row_mass_bias_, mk, mv, kv_layer_idx);
    }
    return Status::make_ok();
}

void MuseNopeCrystalSpikeState::finish_step(
    const MuseNopeCrystalConfig& cfg,
    const MuseNopeCrystalStepPlan& plan) noexcept {
    if (!plan.active) return;
    const std::uint32_t w_obs_eff = g_ext_active.load(std::memory_order_acquire) ? g_ext_ctrl.w_obs : cfg.w_obs;
    for (const auto& rq : step_rec_qs_) {
        if (!rq.is_prefill && rq.slot < slots_.size()) {
            SlotTrack& tr = slots_[rq.slot];
            tr.recent_q_write = (tr.recent_q_write + 1u) % w_obs_eff;
            if (tr.recent_q_count < w_obs_eff) tr.recent_q_count += 1u;
        }
    }
    for (const auto& f : step_fires_) {
        if (f.slot >= slots_.size()) continue;
        const SlotTrack& tr = slots_[f.slot];
        const double avg_mass =
            (tr.mass_ratio_layers > 0u) ? (tr.mass_ratio_sum / tr.mass_ratio_layers) : 0.0;
        if (g_ext_active.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(g_ext_mu);
            g_ext_ctrl.last_fired = true;
            g_ext_ctrl.last_kept_mass_ratio = avg_mass;
            g_ext_ctrl.last_dropped_count = tr.dropped_count;
            g_ext_ctrl.last_swa_floor = tr.swa_floor_pos;
            g_ext_ctrl.arm_completed_ranks += 1u;
            if (g_ext_ctrl.arm_completed_ranks >= g_ext_ctrl.expected_ranks) {
                g_ext_ctrl.pending_arm = false;
                g_ext_needs_direct.store(false, std::memory_order_release);
            }
        }
        if (cfg.log_events || g_ext_active.load(std::memory_order_acquire)) {
            std::fprintf(
                stderr,
                "[NOPE_CRYSTAL] fired slot=%u prompt=%u cur_pos=%u mid=%u keep=%u dropped=%u "
                "new_vis=%u swa_floor=%u mass_bias=%.3f kept_mass_ratio=%.3f\n",
                f.slot, f.prompt_len, f.cur_pos, tr.mid_len, tr.keep_len,
                tr.dropped_count, f.cur_pos + 1u - tr.dropped_count,
                tr.swa_floor_pos, tr.mass_bias, avg_mass);
            std::fflush(stderr);
        }
    }
}

MuseNopeCrystalMcuView MuseNopeCrystalSpikeState::mcu_view() const noexcept {
    MuseNopeCrystalMcuView v{};
    if (!g_ext_active.load(std::memory_order_acquire)) return v;
    if (g_ext_epoch.load(std::memory_order_acquire) != session_epoch_seen_) return v;
    for (std::size_t sl = 0u; sl < slots_.size(); ++sl) {
        const SlotTrack& tr = slots_[sl];
        if (!tr.compacted) continue;
        v.slot = static_cast<std::uint32_t>(sl);
        v.global_drop = tr.dropped_count;
        v.swa_floor = tr.swa_floor_pos;
        v.mass_bias = tr.mass_bias;
        v.mass_k = d_mass_k_all_;
        v.mass_v = d_mass_v_all_;
        break;
    }
    return v;
}

Status MuseNopeCrystalSpikeState::shutdown() noexcept {
    Status first_error = Status::make_ok();
    std::optional<gpu::ScopedDevice> dev_scope;
    if (device_id_ >= 0) {
        auto sc = gpu::ScopedDevice::create(device_id_);
        if (sc.ok()) {
            dev_scope.emplace(sc.release());
        } else if (first_error.ok()) {
            first_error = sc.status();
        }
    }
    auto free_ptr = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t err = hipFree(p);
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("nope_crystal hipFree", hipGetErrorString(err),
                                                __FILE__, __LINE__);
            }
            p = nullptr;
        }
    };
    auto free_host_pinned = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t err = hipHostFree(p);
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("nope_crystal hipHostFree", hipGetErrorString(err),
                                                __FILE__, __LINE__);
            }
            p = nullptr;
        }
    };
    free_ptr(d_recent_q_);
    free_ptr(d_prompt_q_);
    free_ptr(d_obs_q_);
    free_ptr(d_scores_);
    free_ptr(d_sel_pos_);
    free_ptr(d_drop_pos_);
    free_ptr(d_tmp_k_);
    free_ptr(d_tmp_v_);
    free_ptr(d_mass_k_all_);
    free_ptr(d_mass_v_all_);
    free_ptr(d_shifted_pos_pre_);
    free_ptr(d_shifted_pos_post_);
    free_ptr(d_row_swa_floor_);
    free_ptr(d_row_mass_bias_);
    free_ptr(d_row_mass_slot_flag_);
    free_host_pinned(h_row_slots_);
    free_host_pinned(h_row_pos_);
    free_host_pinned(h_shifted_pre_);
    free_host_pinned(h_shifted_post_);
    free_host_pinned(h_row_swa_floor_);
    free_host_pinned(h_row_mass_bias_);
    free_host_pinned(h_row_mass_flag_);
    free_host_pinned(h_scores_);
    free_host_pinned(h_sel_pos_);
    free_host_pinned(h_drop_pos_);
    num_global_layers_ = 0u;
    q_heads_ = 0u;
    kv_heads_ = 0u;
    head_dim_ = 0u;
    max_obs_q_ = 0u;
    max_prompt_q_ = 0u;
    max_seq_cap_ = 0u;
    max_tmp_cap_ = 0u;
    max_rows_cap_ = 0u;
    device_id_ = -1;
    slots_.clear();
    return first_error;
}

}
