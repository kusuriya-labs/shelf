#pragma once

#include <shelf/kernels/types/rotg4_far_lru_view.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel::detail {

__device__ __forceinline__ uint32_t rotg4_far_lru_hash(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

__device__ __forceinline__ uint32_t rotg4_far_lru_phys_blk(
    uint32_t local_phys,
    uint32_t sub_blk,
    uint32_t bpg) {
    return (bpg == 4u) ? ((local_phys << 2u) | sub_blk) : (local_phys * bpg + sub_blk);
}

template <typename TagPtr = uint64_t*>
__device__ __forceinline__ void rotg4_far_lru_invalidate_host_blk(
    const ::shelf::state::RotG4FarLruDeviceView& lru,
    uint32_t layer,
    uint32_t local_phys,
    uint32_t tok_in_pg,
    uint32_t page_tokens) {
    if (lru.num_sets == 0u || lru.tags == nullptr || layer >= lru.num_layers) return;
    const uint32_t bpg = page_tokens >> 2u;
    const uint32_t sub_blk = tok_in_pg >> 2u;
    const uint32_t phys_blk = rotg4_far_lru_phys_blk(local_phys, sub_blk, bpg);
    const uint32_t set = rotg4_far_lru_hash(phys_blk) & (lru.num_sets - 1u);
    TagPtr set_tags = (TagPtr)lru.tags +
        static_cast<uint64_t>(layer) * lru.slots_per_layer +
        (static_cast<uint64_t>(set) << 3u);
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint64_t tag = __atomic_load_n(set_tags + w, __ATOMIC_RELAXED);
        if (tag != 0ull && static_cast<uint32_t>(tag) == phys_blk) {
            __atomic_store_n(set_tags + w, 0ull, __ATOMIC_RELAXED);
        }
    }
}

__device__ __forceinline__ void rotg4_far_lru_step_a2(
    const ::shelf::state::RotG4FarLruDeviceView& lru,
    uint32_t layer,
    uint32_t total_lookups,
    uint32_t cta,
    uint32_t grid,
    uint32_t tid,
    uint32_t* lds_buf,
    uint32_t* lds_meta) {
    if (total_lookups == 0u || lru.num_sets == 0u || layer >= lru.num_layers) return;
    const uint32_t num_sets = lru.num_sets;
    const uint32_t cur_tick = lru.layer_tick[layer];
    uint32_t* const lds_cnt = lds_meta;
    uint32_t* const lds_ov = lds_meta + 4u;
    uint64_t* const lds_tags = reinterpret_cast<uint64_t*>(lds_meta + 8u);
    uint32_t* const lds_ticks = lds_meta + 72u;

    uint32_t cta_hits = 0u;
    uint32_t cta_misses = 0u;
    uint32_t cta_overflows = 0u;
    const bool grid_is_128 = (grid == 128u);

    for (uint32_t batch_base = 0u; batch_base < num_sets; batch_base += 4u * grid) {
        uint32_t s_id[4];
        uint32_t n_sets_here = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t s = batch_base + j * grid + cta;
            if (s < num_sets) {
                s_id[n_sets_here++] = s;
            }
        }
        if (n_sets_here == 0u) break;
        const uint32_t batch_end =
            (batch_base + 4u * grid < num_sets) ? (batch_base + 4u * grid) : num_sets;

        if (tid < 8u) {
            lds_meta[tid] = 0u;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < total_lookups; idx += 256u) {
            const uint32_t lset = lru.lookup_set[idx];
            if (lset >= batch_base && lset < batch_end) {
                const uint32_t rel = lset - batch_base;
                const uint32_t j = grid_is_128 ? (rel >> 7u) : (rel / grid);
                if (j < n_sets_here && s_id[j] == lset) {
                    const uint32_t pos = atomicAdd(&lds_cnt[j], 1u);
                    if (pos < 512u) {
                        lds_buf[j * 512u + pos] = idx;
                    } else {
                        lru.slot_map[idx] = -1;
                        atomicAdd(&lds_ov[j], 1u);
                    }
                }
            }
        }
        __syncthreads();

        if (tid < n_sets_here) {
            const uint32_t j = tid;
            const uint32_t s = s_id[j];
            uint32_t cnt = lds_cnt[j];
            const uint32_t bucket_ov = lds_ov[j];
            if (cnt > 512u) cnt = 512u;
            if (cnt != 0u || bucket_ov != 0u) {
                const uint64_t layer_slot_base =
                    static_cast<uint64_t>(layer) * lru.slots_per_layer;
                uint64_t* const g_tags = lru.tags + layer_slot_base + (static_cast<uint64_t>(s) << 3u);
                uint32_t* const g_ticks = lru.lru_tick + layer_slot_base + (static_cast<uint64_t>(s) << 3u);
                uint64_t* const st_tags = lds_tags + j * 8u;
                uint32_t* const st_ticks = lds_ticks + j * 8u;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    st_tags[w] = g_tags[w];
                    st_ticks[w] = g_ticks[w];
                }

                uint32_t pin_mask = 0u;
                uint32_t local_hits = 0u;
                uint32_t local_misses = 0u;
                uint32_t local_overflows = bucket_ov;
                const uint32_t* const bucket = lds_buf + j * 512u;

                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t idx = bucket[k];
                    const uint64_t tag = lru.lookup_tag[idx];
                    uint32_t hit_w = 8u;
#pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        if (st_tags[w] == tag) {
                            hit_w = w;
                            break;
                        }
                    }
                    if (hit_w < 8u) {
                        pin_mask |= (1u << hit_w);
                        st_ticks[hit_w] = cur_tick;
                        lru.slot_map[idx] = static_cast<int32_t>((s << 3u) | hit_w);
                        ++local_hits;
                    } else {
                        uint32_t victim = 8u;
                        uint32_t oldest_age = 0u;
#pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            if ((pin_mask & (1u << w)) != 0u) continue;
                            if (st_tags[w] == 0ull) {
                                victim = w;
                                break;
                            }
                            const uint32_t age = cur_tick - st_ticks[w];
                            if (victim == 8u || age > oldest_age) {
                                victim = w;
                                oldest_age = age;
                            }
                        }
                        if (victim == 8u) {
                            lru.slot_map[idx] = -1;
                            ++local_overflows;
                        } else {
                            const uint32_t mi = atomicAdd(&lru.miss_count[0], 1u);
                            if (mi < lru.max_misses) {
                                pin_mask |= (1u << victim);
                                st_tags[victim] = tag;
                                st_ticks[victim] = cur_tick;
                                const uint32_t cache_slot = (s << 3u) | victim;
                                lru.slot_map[idx] = static_cast<int32_t>(cache_slot);
                                lru.miss_list[mi] = ::shelf::state::FarLruMissEntry{
                                    static_cast<uint32_t>(tag & 0xFFFFFFFFull),
                                    cache_slot,
                                };
                                ++local_misses;
                            } else {
                                lru.slot_map[idx] = -1;
                                ++local_overflows;
                            }
                        }
                    }
                }

#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    g_tags[w] = st_tags[w];
                    g_ticks[w] = st_ticks[w];
                }
                cta_hits += local_hits;
                cta_misses += local_misses;
                cta_overflows += local_overflows;
            }
        }
        __syncthreads();
    }

    if (lru.stats != nullptr && tid < 32u) {
        if (tid >= 4u) {
            cta_hits = 0u;
            cta_misses = 0u;
            cta_overflows = 0u;
        }
        cta_hits += __shfl_xor(cta_hits, 1u, 32);
        cta_hits += __shfl_xor(cta_hits, 2u, 32);
        cta_misses += __shfl_xor(cta_misses, 1u, 32);
        cta_misses += __shfl_xor(cta_misses, 2u, 32);
        cta_overflows += __shfl_xor(cta_overflows, 1u, 32);
        cta_overflows += __shfl_xor(cta_overflows, 2u, 32);
        if (tid == 0u) {
            auto* st = reinterpret_cast<unsigned long long*>(lru.stats);
            if (cta_hits != 0u) atomicAdd(st + 0u, static_cast<unsigned long long>(cta_hits));
            if (cta_misses != 0u) atomicAdd(st + 1u, static_cast<unsigned long long>(cta_misses));
            if (cta_overflows != 0u) atomicAdd(st + 2u, static_cast<unsigned long long>(cta_overflows));
            const uint32_t tot = cta_hits + cta_misses + cta_overflows;
            if (tot != 0u) atomicAdd(st + 3u, static_cast<unsigned long long>(tot));
        }
    }
}

__device__ __forceinline__ void rotg4_far_lru_step_b(
    const ::shelf::state::RotG4FarLruDeviceView& lru,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t host_num_pages,
    uint32_t page_tokens,
    uint32_t kv_heads,
    uint32_t k_slot_bytes,
    uint32_t layer,
    uint32_t cta,
    uint32_t grid,
    uint32_t tid) {
    const uint32_t mc = lru.miss_count[0];
    if (mc == 0u || lru.num_sets == 0u || layer >= lru.num_layers) return;
    const uint32_t clamped_mc = mc < lru.max_misses ? mc : lru.max_misses;
    const uint32_t bpg = page_tokens >> 2u;
    const uint32_t k_u4 = lru.k_blk_bytes >> 4u;
    const uint32_t v_u4 = lru.v_blk_bytes >> 4u;
    const uint64_t k_host_layer_off =
        static_cast<uint64_t>(layer) * host_num_pages * page_tokens * kv_heads * k_slot_bytes;
    const uint64_t v_host_layer_off =
        static_cast<uint64_t>(layer) * host_num_pages * page_tokens * kv_heads * 136u;
    const uint8_t* const kh_layer = k_host_pool + k_host_layer_off;
    const uint8_t* const vh_layer = v_host_pool + v_host_layer_off;
    const uint64_t cache_layer_base = static_cast<uint64_t>(layer) * lru.slots_per_layer;

    for (uint32_t mi = cta; mi < clamped_mc; mi += grid) {
        const ::shelf::state::FarLruMissEntry e = lru.miss_list[mi];
        const uint32_t local_pg = (bpg == 4u) ? (e.phys_blk >> 2u) : (e.phys_blk / bpg);
        const uint32_t sub_blk = (bpg == 4u) ? (e.phys_blk & 3u) : (e.phys_blk % bpg);
        const uint64_t tok_off =
            static_cast<uint64_t>(local_pg) * page_tokens + static_cast<uint64_t>(sub_blk) * 4u;
        const uint4* const sk = reinterpret_cast<const uint4*>(
            kh_layer + tok_off * kv_heads * k_slot_bytes);
        const uint4* const sv = reinterpret_cast<const uint4*>(
            vh_layer + tok_off * kv_heads * 136u);
        uint4* const dk = reinterpret_cast<uint4*>(
            lru.k_cache + (cache_layer_base + e.cache_slot) * lru.k_blk_bytes);
        uint4* const dv = reinterpret_cast<uint4*>(
            lru.v_cache + (cache_layer_base + e.cache_slot) * lru.v_blk_bytes);
        if (k_u4 <= 128u && v_u4 <= 128u) {
            if (tid < k_u4) {
                dk[tid] = sk[tid];
            } else if (tid >= 128u && (tid - 128u) < v_u4) {
                dv[tid - 128u] = sv[tid - 128u];
            }
        } else {
            for (uint32_t i = tid; i < k_u4; i += 256u) dk[i] = sk[i];
            for (uint32_t i = tid; i < v_u4; i += 256u) dv[i] = sv[i];
        }
    }
}

}
