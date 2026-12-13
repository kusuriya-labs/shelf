struct alignas(64) McuWgpMailbox {
    uint32_t cmd;
    uint32_t out_active_groups;
    uint32_t out_max_rows;
    uint32_t reserved0;
    const McuMoeDecodePlanArgs* router_args;
};

__device__ __noinline__ void mcu_in_wgp_moe_decode_plan(McuWgpMailbox* mb) {
    const McuMoeDecodePlanArgs* args = mb->router_args;
    if (args == nullptr) return;
    const float* logits = args->logits;
    const uint32_t stride = args->stride;
    const ::shelf::kernel::MoePlanArrays p = args->plan;
    const uint32_t rows = args->rows;
    const uint32_t capacity = args->capacity;
    uint32_t* error_word = args->error_word;
    uint32_t* route_freq = args->route_freq;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wave = tid >> 5u;

    __shared__ unsigned masks[256];
    __shared__ unsigned first_group[256];
    __shared__ unsigned wave_rows[8];
    __shared__ unsigned wave_groups[8];
    __shared__ unsigned wave_max_n[8];
    __shared__ unsigned selected[16 * 8];

    if (tid < 256u) masks[tid] = 0u;
    for (unsigned r = tid; r < capacity; r += 256u) p.row_token[r] = -1;
    __syncthreads();

    for (unsigned token = wave; token < rows; token += 8u) {
        float x[8];
        float peak = -INFINITY;
        unsigned invalid = 0u;
#pragma unroll
        for (unsigned j = 0u; j < 8u; ++j) {
            const float v = logits[static_cast<size_t>(token) * stride + j * 32u + lane];
            invalid |= !isfinite(v);
            x[j] = isfinite(v) ? v : -INFINITY;
            peak = fmaxf(peak, x[j]);
        }
        if (__ballot(invalid) != 0ULL && lane == 0u && error_word != nullptr) {
            atomicCAS(error_word, 0u, 1u);
        }
#pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1u) {
            peak = fmaxf(peak, __shfl_xor(peak, off));
        }
        if (!isfinite(peak)) peak = 0.0f;
        float lo = 0.0f;
        float hi = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j += 2u) {
            x[j] = expf(x[j] - peak);
            x[j + 1u] = expf(x[j + 1u] - peak);
            lo += x[j];
            hi += x[j + 1u];
        }
#pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1u) {
            lo += __shfl_xor(lo, off);
            hi += __shfl_xor(hi, off);
        }
        const float sum = __shfl(lo + hi, 0);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; ++j) x[j] *= inv;
        float chosen_sum = 0.0f;
        float weight = 0.0f;
        unsigned expert = 0u;
        for (unsigned k = 0u; k < 8u; ++k) {
            float best = -1.0f;
#pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) best = fmaxf(best, x[j]);
#pragma unroll
            for (unsigned off = 16u; off > 0u; off >>= 1u) {
                best = fmaxf(best, __shfl_xor(best, off));
            }
            unsigned idx = 256u;
#pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) {
                if (x[j] == best) idx = min(idx, j * 32u + lane);
            }
#pragma unroll
            for (unsigned off = 16u; off > 0u; off >>= 1u) {
                idx = min(idx, __shfl_xor(idx, off));
            }
#pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) {
                if (idx == j * 32u + lane) x[j] = -1.0f;
            }
            chosen_sum += best;
            if (lane == k) {
                expert = idx;
                weight = best;
            }
        }
        if (lane < 8u) {
            const unsigned slot = token * 8u + lane;
            selected[slot] = expert;
            p.sel_expert[slot] = static_cast<int32_t>(expert);
            p.sel_weight[slot] = chosen_sum > 0.0f ? weight / chosen_sum : 0.0f;
            atomicOr(&masks[expert], 1u << token);
        }
    }
    __syncthreads();

    unsigned n = 0u;
    unsigned row = 0u;
    unsigned group = 0u;
    if (tid < 256u) {
        n = __popc(masks[tid]);
        const unsigned active = __ballot(n != 0u);
        row = n;
        unsigned max_n = n;
#pragma unroll
        for (unsigned off = 1u; off < 32u; off <<= 1u) {
            const unsigned other = __shfl_up(row, off);
            if (lane >= off) row += other;
            max_n = max(max_n, __shfl_xor(max_n, off));
        }
        if (lane == 31u) {
            wave_rows[wave] = row;
            wave_groups[wave] = __popc(active);
            wave_max_n[wave] = max_n;
        }
        row -= n;
        group = __popc(active & ((1u << lane) - 1u));
    }
    __syncthreads();

    if (tid < 256u) {
        for (unsigned w = 0u; w < wave; ++w) {
            row += wave_rows[w];
            group += wave_groups[w];
        }
        first_group[tid] = group;
        p.expert_row_begin[tid] = p.tile_base[tid] = row;
        p.expert_group_begin[tid] = group;
        if (n != 0u) {
            p.group_rows[group] = p.hit_rows[group] = n;
            p.hit_slot[group] = p.group_expert[group] = tid;
            p.hit_base[group] = p.hit_expert_group_begin[tid] = group;
            if (route_freq != nullptr) atomicAdd(route_freq + tid, n);
        }
        if (tid == 255u) {
            const unsigned total_groups = group + (n != 0u ? 1u : 0u);
            p.expert_row_begin[256] = row + n;
            p.expert_group_begin[256] = *p.group_count = *p.hit_count = total_groups;
            *p.miss_count = 0u;
            unsigned overall_max = 0u;
#pragma unroll
            for (unsigned w = 0u; w < 8u; ++w) {
                overall_max = max(overall_max, wave_max_n[w]);
            }
            mb->out_active_groups = total_groups;
            mb->out_max_rows = overall_max;
        }
    }
    __syncthreads();

    if (tid < rows * 8u) {
        const unsigned e = selected[tid];
        const unsigned t = tid / 8u;
        const unsigned r = first_group[e] * 16u + __popc(masks[e] & ((1u << t) - 1u));
        p.row_token[r] = static_cast<int32_t>(t);
        p.slot_row_of[tid] = static_cast<int32_t>(r);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
