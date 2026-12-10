#include <shelf/models/hy4_flash/decoder.h>
#include <shelf/models/hy4_flash/persistent.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <algorithm>
#include <rocprim/block/block_scan.hpp>

namespace shelf::hy4 {
namespace {
using namespace shelf::kernel::exl3_detail::mul24;
using Bf16Frag = short __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Bf16Frag load_bf16_frag(const uint16_t *p) {
    uint4 raw;
    raw.x = *reinterpret_cast<const uint32_t *>(p);
    raw.y = *reinterpret_cast<const uint32_t *>(p + 2);
    raw.z = *reinterpret_cast<const uint32_t *>(p + 8);
    raw.w = *reinterpret_cast<const uint32_t *>(p + 10);
    return __builtin_bit_cast(Bf16Frag, raw);
}

__global__ void router_row_norms(Mat x, float *row_norms, int *fallback_count) {
    __shared__ float wave_sum[8];
    int row = blockIdx.x, t = threadIdx.x;
    if (!row && !t)
        *fallback_count = 0;
    const uint4 *src = reinterpret_cast<const uint4 *>(x.p + size_t(row) * 3072);
    float sum = 0.f;
    for (int i = t; i < 3072 / 8; i += 256) {
        uint4 v = src[i];
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float a = bf16_bits_to_f32(uint16_t(words[w] & 0xffffu));
            float b = bf16_bits_to_f32(uint16_t(words[w] >> 16));
            sum += a * a + b * b;
        }
    }
    for (int d = 16; d; d /= 2)
        sum += __shfl_down(sum, d, 32);
    if (!(t & 31))
        wave_sum[t >> 5] = sum;
    __syncthreads();
    sum = t < 8 ? wave_sum[t] : 0.f;
    if (t < 32) {
        for (int d = 4; d; d /= 2)
            sum += __shfl_down(sum, d, 32);
        if (!t)
            row_norms[row] = sqrtf(sum);
    }
}

template <int kRowTiles, int kOutTiles>
__global__ void router_wmma(Mat x, const uint16_t *weight, float *dots) {
    int lane = threadIdx.x & 31, lane_lo = lane & 15, k_half = lane >> 4;
    int out_start = blockIdx.x * (16 * kOutTiles);
    int row_start = blockIdx.y * (16 * kRowTiles);
    const uint16_t *wrow[kOutTiles];
    Float8 acc[kOutTiles][kRowTiles];
#pragma unroll
    for (int ot = 0; ot < kOutTiles; ++ot) {
        wrow[ot] = weight + size_t(out_start + ot * 16 + lane_lo) * 3072 + k_half * 4;
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt)
            acc[ot][rt] = Float8{};
    }
    const uint16_t *xrow[kRowTiles];
    bool row_valid[kRowTiles];
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        int r = row_start + rt * 16 + lane_lo;
        row_valid[rt] = r < x.rows;
        xrow[rt] = x.p + size_t(row_valid[rt] ? r : 0) * 3072 + k_half * 4;
    }
    for (int ks = 0; ks < 3072; ks += 16) {
        Bf16Frag a[kOutTiles];
#pragma unroll
        for (int ot = 0; ot < kOutTiles; ++ot)
            a[ot] = load_bf16_frag(wrow[ot] + ks);
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
            Bf16Frag b{};
            if (row_valid[rt])
                b = load_bf16_frag(xrow[rt] + ks);
#pragma unroll
            for (int ot = 0; ot < kOutTiles; ++ot)
                acc[ot][rt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[ot], b, acc[ot][rt]);
        }
    }
#pragma unroll
    for (int ot = 0; ot < kOutTiles; ++ot) {
        int o = out_start + ot * 16 + k_half * 8;
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
            int r = row_start + rt * 16 + lane_lo;
            if (r < x.rows) {
                float *dst = dots + size_t(r) * 512 + o;
                *reinterpret_cast<float4 *>(dst) = float4{acc[ot][rt][0], acc[ot][rt][1], acc[ot][rt][2], acc[ot][rt][3]};
                *reinterpret_cast<float4 *>(dst + 4) = float4{acc[ot][rt][4], acc[ot][rt][5], acc[ot][rt][6], acc[ot][rt][7]};
            }
        }
    }
}

__global__ void router_single(Mat x, const uint16_t *weight, float *scores) {
    int expert = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.y;
    float dot = 0;
    for (int c = lane; c < 3072; c += 32)
        dot += bf16_bits_to_f32(x.p[row * 3072 + c]) * bf16_bits_to_f32(weight[expert * 3072 + c]);
    for (int d = 16; d; d /= 2)
        dot += __shfl_down(dot, d, 32);
    if (!lane)
        scores[row * 512 + expert] = 1.f / (1.f + expf(-dot));
}
__global__ void router(Mat x, const uint16_t *weight, float *scores) {
    int expert = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.y * 4;
    float dot[4] = {};
    for (int c = lane; c < 3072; c += 32) {
        float w = bf16_bits_to_f32(weight[expert * 3072 + c]);
        for (int i = 0; i < 4; ++i)
            if (row + i < x.rows)
                dot[i] += bf16_bits_to_f32(x.p[(row + i) * 3072 + c]) * w;
    }
    for (int d = 16; d; d /= 2)
        for (int i = 0; i < 4; ++i)
            dot[i] += __shfl_down(dot[i], d, 32);
    if (!lane)
        for (int i = 0; i < 4; ++i)
            if (row + i < x.rows)
                scores[(row + i) * 512 + expert] = 1.f / (1.f + expf(-dot[i]));
}
__device__ bool route_better(float a, int ai, float b, int bi) {
    return a > b || (a == b && ai < bi);
}
template<bool Persistent = false>
__global__ void choose(const float *scores, const float *bias, Hy4Route *out, uint64_t *totals = nullptr) {
    __shared__ float values[2][256], weight_sum;
    __shared__ int ids[2][256];
    int t = threadIdx.x, row = blockIdx.x, lane = t % 32, wave = t / 32;
    scores += row * 512;
    float value = scores[t] + bias[t];
    int id = t;
    for (int width = 2; width <= 32; width *= 2)
        for (int step = width / 2; step; step /= 2) {
            float other = __shfl_xor(value, step, 32);
            int other_id = __shfl_xor(id, step, 32);
            bool keep_best = ((lane & step) == 0) == ((lane & width) == 0);
            if (route_better(value, id, other, other_id) != keep_best) {
                value = other;
                id = other_id;
            }
        }
    if (lane < 16) {
        values[0][wave * 16 + lane] = value;
        ids[0][wave * 16 + lane] = id;
    }
    __syncthreads();
    for (int round = 0; round < 4; ++round) {
        int from = round & 1, to = from ^ 1;
        if (t < (8 >> round)) {
            int left = t * 32, right = left + 16, i = 0, j = 0;
            for (int k = 0; k < 16; ++k) {
                bool take_left = j == 16 || (i < 16 && route_better(values[from][left + i], ids[from][left + i],
                                                                     values[from][right + j], ids[from][right + j]));
                int source = take_left ? left + i++ : right + j++;
                values[to][t * 16 + k] = values[from][source];
                ids[to][t * 16 + k] = ids[from][source];
            }
        }
        __syncthreads();
    }
    if (!t) {
        float sum = 1e-20f;
        for (int j = 0; j < 16; ++j)
            sum += scores[ids[0][j]];
        weight_sum = sum;
    }
    __syncthreads();
    if (t < 16) {
        int expert = ids[0][t], index = t;
        if constexpr (Persistent) {
            index = 0;
            for (int i = 0; i < 16; ++i)
                index += ids[0][i] < expert;
        }
        out[row * 16 + index] = {row, expert, scores[expert] / weight_sum * 3.998f};
    }
    if constexpr (Persistent) {
        if (!t)
            *totals += 16;
    }
}
__device__ __forceinline__ float sig_max_deriv(float d, float eps) {
    float a = fmaxf(0.f, fabsf(d) - eps);
    float s = 1.f / (1.f + expf(-a));
    return s * (1.f - s);
}
__global__ void choose_verified(Mat x, const uint16_t *weight, const float *dots, const float *bias,
                                const float *row_norms, const float *w_norms, Hy4Route *out,
                                int *fallback_rows, int *fallback_count) {
    __shared__ float values[2][256], weight_sum, exact_sig[64], exact_score[64], sorted_sig[16], wmin[16], min_top16_val;
    __shared__ int ids[2][256], exact_id[64], sorted_id[16], cand_ids[64], cand_count, row_bad;
    __shared__ uint8_t in_top16[512];
    int t = threadIdx.x, row = blockIdx.x, lane = t % 32, wave = t / 32;
    if (!t) {
        row_bad = 0;
        cand_count = 0;
    }
    in_top16[t] = 0;
    __syncthreads();
    float d = dots[size_t(row) * 512 + t];
    float b = bias[t];
    float xn = row_norms[row];
    float wn = w_norms[t];
    bool ok = isfinite(d) && isfinite(b) && isfinite(xn) && isfinite(wn);
    float s = ok ? (1.f / (1.f + expf(-d)) + b) : 0.f;
    float eps_dot = ok ? (1e-4f * xn * wn) : 0.f;
    float delta = ok ? (sig_max_deriv(d, eps_dot) * eps_dot * 1.01f + 2e-6f * (1.f + fabsf(s))) : 0.f;
    if (!ok || !isfinite(s) || !isfinite(delta))
        row_bad = 1;
    __syncthreads();
    if (row_bad) {
        if (!t)
            fallback_rows[atomicAdd(fallback_count, 1)] = row;
        return;
    }
    float value = s;
    int id = t;
    for (int width = 2; width <= 32; width *= 2)
        for (int step = width / 2; step; step /= 2) {
            float other = __shfl_xor(value, step, 32);
            int other_id = __shfl_xor(id, step, 32);
            bool keep_best = ((lane & step) == 0) == ((lane & width) == 0);
            if (route_better(value, id, other, other_id) != keep_best) {
                value = other;
                id = other_id;
            }
        }
    if (lane < 16) {
        values[0][wave * 16 + lane] = value;
        ids[0][wave * 16 + lane] = id;
    }
    __syncthreads();
    for (int round = 0; round < 4; ++round) {
        int from = round & 1, to = from ^ 1;
        if (t < (8 >> round)) {
            int left = t * 32, right = left + 16, i = 0, j = 0;
            for (int k = 0; k < 16; ++k) {
                bool take_left = j == 16 || (i < 16 && route_better(values[from][left + i], ids[from][left + i],
                                                                     values[from][right + j], ids[from][right + j]));
                int source = take_left ? left + i++ : right + j++;
                values[to][t * 16 + k] = values[from][source];
                ids[to][t * 16 + k] = ids[from][source];
            }
        }
        __syncthreads();
    }
    if (t < 16)
        in_top16[ids[0][t]] = 1;
    __syncthreads();
    float lo_cand = in_top16[t] ? (s - delta) : INFINITY;
    for (int d17 = 16; d17; d17 /= 2)
        lo_cand = fminf(lo_cand, __shfl_down(lo_cand, d17, 32));
    if (!lane)
        wmin[wave] = lo_cand;
    __syncthreads();
    if (!t) {
        float m = wmin[0];
        for (int w = 1; w < 16; ++w)
            m = fminf(m, wmin[w]);
        min_top16_val = m;
    }
    __syncthreads();
    if (!isfinite(min_top16_val)) {
        if (!t)
            fallback_rows[atomicAdd(fallback_count, 1)] = row;
        return;
    }
    if (in_top16[t] || (s + delta >= min_top16_val)) {
        int pos = atomicAdd(&cand_count, 1);
        if (pos < 64)
            cand_ids[pos] = t;
    }
    __syncthreads();
    int total = cand_count;
    if (total > 64) {
        if (!t)
            fallback_rows[atomicAdd(fallback_count, 1)] = row;
        return;
    }
    for (int idx = wave; idx < total; idx += 16) {
        int expert = cand_ids[idx];
        float dot = 0;
        for (int c = lane; c < 3072; c += 32) {
            float w = bf16_bits_to_f32(weight[expert * 3072 + c]);
            dot += bf16_bits_to_f32(x.p[size_t(row) * 3072 + c]) * w;
        }
        for (int step = 16; step; step /= 2)
            dot += __shfl_down(dot, step, 32);
        if (!lane) {
            float sig = 1.f / (1.f + expf(-dot));
            exact_sig[idx] = sig;
            exact_score[idx] = sig + bias[expert];
            exact_id[idx] = expert;
        }
    }
    __syncthreads();
    if (t < total) {
        int pos = 0;
        float my_score = exact_score[t];
        int my_id = exact_id[t];
        for (int j = 0; j < total; ++j)
            if (j != t && route_better(exact_score[j], exact_id[j], my_score, my_id))
                ++pos;
        if (pos < 16) {
            sorted_id[pos] = my_id;
            sorted_sig[pos] = exact_sig[t];
        }
    }
    __syncthreads();
    if (!t) {
        float sum = 1e-20f;
        for (int j = 0; j < 16; ++j)
            sum += sorted_sig[j];
        weight_sum = sum;
    }
    __syncthreads();
    if (t < 16)
        out[size_t(row) * 16 + t] = {row, sorted_id[t], sorted_sig[t] / weight_sum * 3.998f};
}
__global__ void router_choose_fallback(Mat x, const uint16_t *weight, const float *bias,
                                       const int *fallback_rows, const int *fallback_count, Hy4Route *out) {
    __shared__ float row_scores[512], values[2][256], weight_sum;
    __shared__ int ids[2][256];
    int nfb = *fallback_count;
    for (int idx = blockIdx.x; idx < nfb; idx += gridDim.x) {
        int row = fallback_rows[idx], t = threadIdx.x, lane = t % 32, wave = t / 32;
        for (int expert = wave; expert < 512; expert += 16) {
            float dot = 0;
            for (int c = lane; c < 3072; c += 32) {
                float w = bf16_bits_to_f32(weight[expert * 3072 + c]);
                dot += bf16_bits_to_f32(x.p[size_t(row) * 3072 + c]) * w;
            }
            for (int d = 16; d; d /= 2)
                dot += __shfl_down(dot, d, 32);
            if (!lane)
                row_scores[expert] = 1.f / (1.f + expf(-dot));
        }
        __syncthreads();
        float value = row_scores[t] + bias[t];
        int id = t;
        for (int width = 2; width <= 32; width *= 2)
            for (int step = width / 2; step; step /= 2) {
                float other = __shfl_xor(value, step, 32);
                int other_id = __shfl_xor(id, step, 32);
                bool keep_best = ((lane & step) == 0) == ((lane & width) == 0);
                if (route_better(value, id, other, other_id) != keep_best) {
                    value = other;
                    id = other_id;
                }
            }
        if (lane < 16) {
            values[0][wave * 16 + lane] = value;
            ids[0][wave * 16 + lane] = id;
        }
        __syncthreads();
        for (int round = 0; round < 4; ++round) {
            int from = round & 1, to = from ^ 1;
            if (t < (8 >> round)) {
                int left = t * 32, right = left + 16, i = 0, j = 0;
                for (int k = 0; k < 16; ++k) {
                    bool take_left = j == 16 || (i < 16 && route_better(values[from][left + i], ids[from][left + i],
                                                                         values[from][right + j], ids[from][right + j]));
                    int source = take_left ? left + i++ : right + j++;
                    values[to][t * 16 + k] = values[from][source];
                    ids[to][t * 16 + k] = ids[from][source];
                }
            }
            __syncthreads();
        }
        if (!t) {
            float sum = 1e-20f;
            for (int j = 0; j < 16; ++j)
                sum += row_scores[ids[0][j]];
            weight_sum = sum;
        }
        __syncthreads();
        if (t < 16)
            out[size_t(row) * 16 + t] = {row, ids[0][t], row_scores[ids[0][t]] / weight_sum * 3.998f};
        __syncthreads();
    }
}
__global__ void extract_hy4_routes(const Hy4Route *picks, int32_t *ids, float *weights, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const Hy4Route route = picks[i];
        unsigned order = 0;
        for (int k = 0; k < 16; ++k)
            order += __shfl(route.expert, k, 16) < route.expert;
        const int sorted = (i & ~15) + order;
        ids[sorted] = route.expert;
        weights[sorted] = route.weight;
    }
}
void wait_cpu(execution::CpuMoe &cpu, hipStream_t stream) {
    auto st = cpu.wait(stream);
    if (!st.ok())
        throw std::runtime_error(st.message());
}
__global__ void weighted(Mat x, const Hy4Route *route, const int *offsets, const int *inverse, Mat out,
                         float *out_f32 = nullptr) {
    int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
    for (int i = offsets[r]; i < offsets[r + 1]; ++i) {
        int j = inverse ? inverse[i] : i;
        float term = round_bf16(route[j].weight * bf16_bits_to_f32(x.p[j * 1536 + c]));
        sum = out_f32 ? (sum + term) : round_bf16(sum + term);
    }
    if (out_f32)
        out_f32[size_t(r) * 1536 + c] = sum;
    else
        out.p[r * 1536 + c] = f32_to_bf16_rne_device(sum);
}
__global__ void make_decode_plans(const Hy4Route *picks, Mat latent, const int *owners, uint8_t *packets,
                                  size_t stride, int first_group, bool scatter, uint64_t *totals) {
    int group = first_group + blockIdx.x;
    auto plan = reinterpret_cast<Hy4MoePlan *>(packets + blockIdx.x * stride);
    if (!threadIdx.x) {
        plan->partition(picks, latent.rows, owners, group);
        totals[group] += plan->count;
    }
    if (scatter && group != 0) {
        auto dst = reinterpret_cast<uint4 *>(plan + 1);
        auto src = reinterpret_cast<const uint4 *>(latent.p);
        for (int i = threadIdx.x; i < latent.rows * 1536 / 8; i += blockDim.x)
            dst[i] = src[i];
    }
}

__global__ void make_grouped_plans(const Hy4Route *picks, Mat latent, const int *owners, uint8_t *packets,
                                   size_t stride, int first_group, bool scatter, uint64_t *totals) {
    using Scan = rocprim::block_scan<unsigned, 512>;
    __shared__ typename Scan::storage_type scan;
    __shared__ unsigned masks[6][512];
    __shared__ int starts[512], row_counts[Hy4GroupedPlan::max_rows];
    const int t = threadIdx.x, group = first_group + blockIdx.x, rows = latent.rows;
    auto plan = reinterpret_cast<Hy4GroupedPlan *>(packets + blockIdx.x * stride);
    for (auto &word : masks)
        word[t] = 0;
    if (t < rows)
        row_counts[t] = 0;
    __syncthreads();
    for (int i = t; i < rows * 16; i += 512) {
        const int expert = picks[i].expert, row = i / 16;
        if (owners[expert] == group) {
            atomicOr(&masks[row / 32][expert], 1u << (row % 32));
            atomicAdd(&row_counts[row], 1);
        }
    }
    __syncthreads();
    if (t == 0) {
        int total = 0;
        for (int row = 0; row < rows; ++row) {
            plan->offsets[row] = total;
            total += row_counts[row];
        }
        plan->count = plan->offsets[rows] = total;
        totals[group] += total;
    }
    int count = 0;
    for (auto &word : masks)
        count += __popc(word[t]);
    const unsigned size = count + (((count + 15) / 16) << 16);
    unsigned prefix;
    Scan().exclusive_scan(size, prefix, 0u, scan);
    starts[t] = prefix & 65535;
    int batch = prefix >> 16;
    for (int i = 0; i < count; i += 16)
        plan->batches[batch++] = {starts[t] + i, min(16, count - i)};
    if (t == 511)
        plan->num_batches = batch;
    __syncthreads();
    for (int i = t; i < rows * 16; i += 512) {
        const auto route = picks[i];
        const int e = route.expert, row = route.row;
        if (owners[e] != group)
            continue;
        plan->place(route, picks + row * 16, owners, masks, starts[e]);
    }
    if (scatter && blockIdx.x != 0) {
        auto dst = reinterpret_cast<uint4 *>(plan + 1);
        auto src = reinterpret_cast<const uint4 *>(latent.p);
        for (int i = t; i < rows * 1536 / 8; i += 512)
            dst[i] = src[i];
    }
}

template<class Plan>
Mat decode_experts(Ops &op, int layer, Mat latent, const Plan *plan, hipStream_t stream, float *out_f32 = nullptr,
                   const int32_t *ids = nullptr, const int *owners = nullptr) {
    const int capacity = Hy4MoePlan::capacity(latent.rows);
    const int intermediate = op.gpu.expert_intermediate();
    Mat output = op.mat(latent.rows, 1536);
    auto codes = static_cast<int8_t *>(op.arena.next(size_t(capacity) * 2 * 1536));
    auto scales = static_cast<float *>(op.arena.next(size_t(capacity) * 2 * 12 * sizeof(float)));
    auto partial = static_cast<float *>(op.arena.next(size_t(capacity) * 2 * intermediate * sizeof(float)));
    Mat values = op.mat(capacity, 1536);
    auto matrices = op.gpu.matrices[op.rank] + (layer - 1) * 1536;
    if (op.gpu.expert_begin[op.rank])
        checked(hipEventRecord(op.gpu.expert_begin[op.rank], stream));
    const int *inverse = nullptr, *num_batches = nullptr;
    const Hy4ExpertBatch *batches = nullptr;
    if constexpr (std::is_same_v<Plan, Hy4GroupedPlan>) {
        inverse = plan->inverse;
        batches = plan->batches;
        num_batches = &plan->num_batches;
    }
    checked(shelf_hy4_expert_decode(latent.p, matrices, plan->routes, &plan->count, capacity, intermediate,
                                    codes, scales, partial, values.p, stream, batches, num_batches, false,
                                    op.gpu.nmajor));
    if (ids) {
        wait_cpu(*op.gpu.cpu_moe, stream);
        checked(shelf_hy4_combine_cpu(values.p, plan->routes, op.gpu.cpu_moe->weighted_picks(), plan->offsets,
                                      inverse, ids, owners, output.p, latent.rows, stream));
    } else {
        weighted<<<dim3(6, latent.rows), 256, 0, stream>>>(values, plan->routes, plan->offsets, inverse, output, out_f32);
        checked(hipGetLastError());
    }
    if (op.gpu.expert_end[op.rank])
        checked(hipEventRecord(op.gpu.expert_end[op.rank], stream));
    return output;
}

Mat start_shared_experts(Ops &op, const std::string &name, Mat x, bool record_done = true) {
    auto &gpu = op.gpu;
    int rank = op.rank;
    if (!op.capture)
        checked(hipEventSynchronize(gpu.local_done[rank]));
    gpu.record_event(gpu.local_ready[rank], rank, op.stream);
    checked(hipStreamWaitEvent(gpu.local_expert[rank], gpu.local_ready[rank], 0));
    Region region{op.arena.base, op.arena.size, op.arena.cursor};
    Ops shared_op(gpu, rank, region, gpu.local_expert[rank]);
    Mat shared = feedforward(shared_op, name, x);
    op.arena.cursor = region.peak;
    if (record_done)
        gpu.record_event(gpu.local_done[rank], rank, gpu.local_expert[rank]);
    return shared;
}

template<class Plan>
Mat decode_moe(Ops &op, int layer, const std::string &prefix, Mat x, Mat latent, const Hy4Route *picks) {
    auto &gpu = op.gpu;
    const int rank = op.rank;
    const int groups = gpu.tp_size == 1 ? gpu.ep_size : 1;
    const int moe_group = gpu.moe_group(rank);
    const bool use_cpu = (groups == 1 && gpu.tp_size == 1 && gpu.cpu_moe != nullptr);
    const int *layer_owners = gpu.moe_owners[rank] + (layer - 1) * 512;
    const int *plan_owners = layer_owners;
    int32_t *sorted_ids = nullptr;
    if (use_cpu) {
        const bool split_mode = x.rows > int(execution::CpuMoe::decode_rows);
        const int total_picks = x.rows * 16;
        auto *ids_dev = static_cast<int32_t *>(op.arena.next(size_t(total_picks) * sizeof(int32_t)));
        auto *weights_dev = static_cast<float *>(op.arena.next(size_t(total_picks) * sizeof(float)));
        sorted_ids = ids_dev;
        extract_hy4_routes<<<(total_picks + 255) / 256, 256, 0, op.stream>>>(picks, ids_dev, weights_dev,
                                                                             total_picks);
        checked(hipGetLastError());
        auto st = gpu.cpu_moe->publish(layer - 1, split_mode, x.rows, 16, 512, 1536, latent.p, 1536, ids_dev,
                                       weights_dev, layer_owners, op.stream);
        if (!st.ok())
            throw std::runtime_error(st.message());
        if (split_mode) {
            st = gpu.cpu_moe->split(layer_owners, 512, op.stream);
            if (!st.ok())
                throw std::runtime_error(st.message());
            plan_owners = gpu.cpu_moe->split_slots();
        }
    }
    const size_t stride = groups > 1 ? Plan::packet_bytes(x.rows) : sizeof(Plan);
    auto packets = static_cast<uint8_t *>(op.arena.next(groups * stride));
    if constexpr (std::is_same_v<Plan, Hy4GroupedPlan>)
        make_grouped_plans<<<groups, 512, 0, op.stream>>>(picks, latent, plan_owners,
                                                         packets, stride, moe_group, groups > 1, gpu.moe_counts[rank]);
    else
        make_decode_plans<<<groups, 128, 0, op.stream>>>(picks, latent, plan_owners,
                                                   packets, stride, moe_group, groups > 1,
                                                   gpu.moe_counts[rank]);
    checked(hipGetLastError());
    auto capture = op.capture;
    if (gpu.tp_size > 1) {
        const int shared_owner = shared_expert_owner_rank(layer, rank, gpu.tp_size);
        const bool owns_shared = rank == shared_owner;
        const bool overlap = graph_shared_overlap(owns_shared, capture != nullptr);
        Mat shared{};
        if (overlap)
            shared = start_shared_experts(op, prefix + "shared_experts", x);
        auto *result_f32 = static_cast<float *>(op.arena.next(size_t(x.rows) * 1536 * sizeof(float)));
        Mat result = decode_experts(op, layer, latent, reinterpret_cast<Plan *>(packets), op.stream, result_f32);
        if (overlap)
            checked(hipStreamWaitEvent(op.stream, gpu.local_done[rank], 0));
        else if (owns_shared)
            shared = feedforward(op, prefix + "shared_experts", x);
        else
            shared = op.mat(x.rows, 3072);
        uint16_t *shared_ptr = shared.p;
        gpu.moe_sum(result.p, result_f32, shared_ptr, x.rows, shared_owner, rank, capture);
        shared.p = shared_ptr;
        if (gpu.expert_begin[rank]) {
            checked(hipEventSynchronize(gpu.expert_end[rank]));
            float ms;
            checked(hipEventElapsedTime(&ms, gpu.expert_begin[rank], gpu.expert_end[rank]));
            gpu.expert_ms[rank] += ms;
        }
        return op.norm_sum(shared, op.linear(prefix + "routed_expert_up_proj", result),
                       prefix + "combine_output_norm.weight");
    }
    std::array<Plan *, 4> received{};
    std::array<Mat, 4> outputs{}, returns{};
    auto segment = capture && (groups > 1 || !op.batch_decode) ? &capture->plan.layers[layer - 1] : nullptr;
    for (int r = 1; r < groups; ++r) {
        auto &arena = gpu.workspace[r];
        arena.cursor = 0;
        received[r] = static_cast<Plan *>(arena.next(stride));
        if (capture) {
            peer_copy(received[r], packets + r * stride, stride, op.stream);
            returns[r] = op.mat(x.rows, 1536);
        } else
            gpu.transfer(received[r], r, packets + r * stride, rank, stride);
    }
    if (segment)
        capture->finish(segment->scatter);
    for (int r = 1; r < groups; ++r) {
        if (capture)
            capture->begin(r);
        checked(hipSetDevice(gpu.physical[r]));
        Ops remote(gpu, r);
        Mat input{reinterpret_cast<uint16_t *>(received[r] + 1), x.rows, 1536};
        outputs[r] = decode_experts(remote, layer, input, received[r], remote.stream);
        if (capture) {
            peer_copy(returns[r].p, outputs[r].p, outputs[r].bytes(), remote.stream);
            capture->finish(segment->expert[r]);
        }
    }
    checked(hipSetDevice(gpu.physical[rank]));
    auto local_stream = gpu.local_expert[rank];
    if (capture) {
        if (segment) capture->begin(rank);
        local_stream = op.stream;
    } else {
        checked(hipEventSynchronize(gpu.local_done[rank]));
        gpu.record_event(gpu.local_ready[rank], rank, op.stream);
        checked(hipStreamWaitEvent(local_stream, gpu.local_ready[rank], 0));
    }
    Mat result = decode_experts(op, layer, latent, reinterpret_cast<Plan *>(packets), local_stream, nullptr,
                                sorted_ids, plan_owners);
    if (!capture)
        gpu.record_event(gpu.local_done[rank], rank, local_stream);
    if (segment && op.batch_decode) {
        capture->finish(segment->local);
        capture->begin(rank);
    }
    Mat shared = feedforward(op, prefix + "shared_experts", x);
    if (segment) {
        capture->finish(segment->expert[rank]);
        capture->begin(rank);
    } else if (!capture)
        checked(hipStreamWaitEvent(op.stream, gpu.local_done[rank], 0));
    for (int r = 1; r < groups; ++r) {
        Mat local = returns[r];
        if (!capture) {
            local = op.mat(x.rows, 1536);
            gpu.transfer(local.p, rank, outputs[r].p, r, local.bytes());
        }
        op.add_into(result, local, result);
    }
    if (gpu.expert_begin[rank]) {
        for (int i = 0; i < groups; ++i) {
            int r = rank + i;
            checked(hipSetDevice(gpu.physical[r]));
            checked(hipEventSynchronize(gpu.expert_end[r]));
            float ms;
            checked(hipEventElapsedTime(&ms, gpu.expert_begin[r], gpu.expert_end[r]));
            gpu.expert_ms[r] += ms;
        }
        checked(hipSetDevice(gpu.physical[rank]));
    }
    return op.norm_sum(shared, op.linear(prefix + "routed_expert_up_proj", result),
                   prefix + "combine_output_norm.weight");
}
__global__ void pack_prefill(Mat latent, const Hy4Route *routes, const int *owners, int groups, unsigned peers,
                             PrefillRoutes *choices, uint4 *copy, uint64_t *totals) {
    int row = blockIdx.x, t = threadIdx.x;
    __shared__ int sorted_groups[16];
    if (t < 16) {
        auto route = routes[row * 16 + t];
        int order = 0;
        for (int j = 0; j < 16; ++j)
            order += __shfl(route.expert, j, 16) < route.expert;
        choices[row].choices[order] = {route.expert, route.weight};
        sorted_groups[order] = owners[route.expert];
    }
    __syncthreads();
    if (t < 16)
        for (int g = 0; g < groups; ++g) {
            unsigned mask = __ballot(sorted_groups[t] == g);
            if (t == 0) {
                choices[row].masks[g] = mask;
                unsigned count = __popc(mask);
                if (count)
                    atomicAdd(reinterpret_cast<unsigned long long *>(totals + g), count);
                if (peers & (1u << g)) {
                    unsigned absent = mask ? 0 : 3072;
                    unsigned saved = sizeof(PrefillRoutes) - sizeof(unsigned) - count * sizeof(PrefillRoutes::Choice);
                    atomicAdd(reinterpret_cast<unsigned long long *>(totals + 4 + g), saved + absent);
                    if (absent) atomicAdd(reinterpret_cast<unsigned long long *>(totals + 8 + g), absent);
                }
            }
        }
    if (copy) {
        auto src = reinterpret_cast<const uint4 *>(latent.p) + row * 192;
        for (int i = t; i < 192; i += blockDim.x)
            copy[row * 192 + i] = src[i];
    }
}
__global__ void copy_prefill(PrefillRoutes *dst, const PrefillRoutes *src, int group) {
    int row = blockIdx.x, t = threadIdx.x;
    unsigned mask = src[row].masks[group];
    if (!t) dst[row].masks[group] = mask;
    if (!mask) return;
    if (t < 16 && (mask & (1u << t)))
        dst[row].choices[t] = src[row].choices[t];
    auto input = reinterpret_cast<const uint4 *>(src + gridDim.x) + row * 192;
    auto output = reinterpret_cast<uint4 *>(dst + gridDim.x) + row * 192;
    for (int i = t; i < 192; i += blockDim.x)
        output[i] = input[i];
}
__global__ void count_prefill(const PrefillRoutes *choices, int size, int group, int *histogram) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size && (choices[i / 16].masks[group] & (1u << (i % 16))))
        atomicAdd(histogram + choices[i / 16].choices[i % 16].expert, 1);
}
template <int Cap>
__global__ void plan_prefill(int *histogram, Hy4ExpertBatch *batches, int *sizes) {
    using Scan = rocprim::block_scan<uint64_t, 512>;
    __shared__ typename Scan::storage_type storage;
    int expert = threadIdx.x, count = histogram[expert];
    uint64_t prefix;
    uint64_t value = uint64_t(uint32_t(count)) | (uint64_t(uint32_t((count + Cap - 1) / Cap)) << 32);
    Scan().exclusive_scan(value, prefix, uint64_t{0}, storage);
    int start = int(prefix & 0xffffffffu), batch = int(prefix >> 32);
    histogram[expert] = start;
    for (int i = 0; i < count; i += Cap)
        batches[batch++] = {start + i, min(Cap, count - i)};
    if (expert == 511) {
        sizes[0] = start + count;
        sizes[1] = batch;
    }
}
__global__ void scatter_prefill(const PrefillRoutes *choices, int size, int group, int *cursor,
                                Hy4Route *routes, int *inverse) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int j = -1;
    if (choices[i / 16].masks[group] & (1u << (i % 16))) {
        auto choice = choices[i / 16].choices[i % 16];
        int expert = choice.expert;
        j = atomicAdd(cursor + expert, 1);
        routes[j] = {i / 16, expert, choice.weight};
    }
    inverse[i] = j;
}
__global__ void __launch_bounds__(192) sum_prefill(Mat x, const Hy4Route *routes, const int *inverse, Mat out,
                                                   const PrefillRoutes *choices, int group, float *out_f32 = nullptr) {
    const int row = blockIdx.y;
    if (choices && !choices[row].masks[group])
        return;
    __shared__ int s_idx[16];
    __shared__ float s_w[16];
    const int tid = threadIdx.x;
    if (tid < 16) {
        const int j = inverse[size_t(row) * 16 + tid];
        s_idx[tid] = j;
        s_w[tid] = j >= 0 ? routes[j].weight : 0.f;
    }
    __syncthreads();
    const int c = tid * 8;
    float sum[8] = {};
    for (int i = 0; i < 16; ++i) {
        const int j = s_idx[i];
        if (j >= 0) {
            const float w = s_w[i];
            const uint4 raw = *reinterpret_cast<const uint4 *>(x.p + size_t(j) * 1536 + c);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float t0 = round_bf16(w * bf16_bits_to_f32(uint16_t(words[p] & 0xffffu)));
                const float t1 = round_bf16(w * bf16_bits_to_f32(uint16_t(words[p] >> 16)));
                sum[2 * p] = out_f32 ? (sum[2 * p] + t0) : round_bf16(sum[2 * p] + t0);
                sum[2 * p + 1] = out_f32 ? (sum[2 * p + 1] + t1) : round_bf16(sum[2 * p + 1] + t1);
            }
        }
    }
    if (out_f32) {
        float *dst = out_f32 + size_t(row) * 1536 + c;
        *reinterpret_cast<float4 *>(dst) = float4{sum[0], sum[1], sum[2], sum[3]};
        *reinterpret_cast<float4 *>(dst + 4) = float4{sum[4], sum[5], sum[6], sum[7]};
    } else {
        uint4 packed;
        packed.x = uint32_t(f32_to_bf16_rne_device(sum[0])) | (uint32_t(f32_to_bf16_rne_device(sum[1])) << 16);
        packed.y = uint32_t(f32_to_bf16_rne_device(sum[2])) | (uint32_t(f32_to_bf16_rne_device(sum[3])) << 16);
        packed.z = uint32_t(f32_to_bf16_rne_device(sum[4])) | (uint32_t(f32_to_bf16_rne_device(sum[5])) << 16);
        packed.w = uint32_t(f32_to_bf16_rne_device(sum[6])) | (uint32_t(f32_to_bf16_rne_device(sum[7])) << 16);
        *reinterpret_cast<uint4 *>(out.p + size_t(row) * 1536 + c) = packed;
    }
}
__global__ void __launch_bounds__(192) add_prefill(Mat sum, Mat partial, const PrefillRoutes *choices, int group) {
    const int row = blockIdx.y;
    if (!choices[row].masks[group])
        return;
    const size_t offset = size_t(row) * 1536 + threadIdx.x * 8;
    const uint4 a = *reinterpret_cast<const uint4 *>(sum.p + offset);
    const uint4 b = *reinterpret_cast<const uint4 *>(partial.p + offset);
    const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
    const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
    uint32_t out_w[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t lo = f32_to_bf16_rne_device(
            bf16_bits_to_f32(uint16_t(aw[p] & 0xffffu)) + bf16_bits_to_f32(uint16_t(bw[p] & 0xffffu)));
        const uint32_t hi = f32_to_bf16_rne_device(
            bf16_bits_to_f32(uint16_t(aw[p] >> 16)) + bf16_bits_to_f32(uint16_t(bw[p] >> 16)));
        out_w[p] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4 *>(sum.p + offset) = uint4{out_w[0], out_w[1], out_w[2], out_w[3]};
}
void prefill_experts(Ops &op, int layer, Mat latent, const PrefillRoutes *choices, Mat out,
                     bool sparse_output = false, float *out_f32 = nullptr) {
    const int group = op.gpu.moe_group(op.rank), capacity = latent.rows * 16;
    const int intermediate = op.gpu.expert_intermediate();
    const int cap = latent.rows <= 512 ? prefill_expert_cap_small : prefill_expert_cap_large;
    auto mark = op.arena.cursor;
    auto histogram = static_cast<int *>(op.arena.next(512 * sizeof(int)));
    auto sizes = static_cast<int *>(op.arena.next(2 * sizeof(int)));
    auto inverse = static_cast<int *>(op.arena.next(capacity * sizeof(int)));
    auto routes = static_cast<Hy4Route *>(op.arena.next(capacity * sizeof(Hy4Route)));
    auto batches = static_cast<Hy4ExpertBatch *>(op.arena.next((512 + capacity / cap) * sizeof(Hy4ExpertBatch)));
    checked(hipMemsetAsync(histogram, 0, 512 * sizeof(int), op.stream));
    int blocks = (capacity + 255) / 256;
    count_prefill<<<blocks, 256, 0, op.stream>>>(choices, capacity, group, histogram);
    checked(plan_expert_prefill(histogram, batches, sizes, cap, op.stream));
    scatter_prefill<<<blocks, 256, 0, op.stream>>>(choices, capacity, group, histogram, routes, inverse);
    checked(hipGetLastError());
    auto codes0 = static_cast<int8_t *>(op.arena.next(size_t(capacity) * 1536));
    auto scales0 = static_cast<float *>(op.arena.next(size_t(capacity) * 12 * sizeof(float)));
    auto codes1 = static_cast<int8_t *>(op.arena.next(size_t(capacity) * 1536));
    auto scales1 = static_cast<float *>(op.arena.next(size_t(capacity) * 12 * sizeof(float)));
    Mat values = op.mat(capacity, 1536);
    auto matrices = op.gpu.matrices[op.rank] + (layer - 1) * 1536;
    checked(shelf_hy4_expert_prefill(latent.p, matrices, routes, sizes, capacity, intermediate, codes0, scales0,
                                     codes1, scales1, values.p, op.stream, batches, sizes + 1, cap, op.gpu.nmajor));
    if (op.gpu.cpu_moe) {
        wait_cpu(*op.gpu.cpu_moe, op.stream);
        checked(shelf_hy4_combine_cpu(values.p, routes, op.gpu.cpu_moe->weighted_picks(), nullptr, inverse,
                                      nullptr, nullptr, out.p, latent.rows, op.stream));
    } else {
        sum_prefill<<<dim3(1, latent.rows), 192, 0, op.stream>>>(values, routes, inverse, out,
                                                                 sparse_output ? choices : nullptr, group, out_f32);
        checked(hipGetLastError());
    }
    op.arena.cursor = mark;
}
}
hipError_t plan_expert_prefill(int *histogram, Hy4ExpertBatch *batches, int *sizes, int cap, hipStream_t stream) {
    if (!histogram || !batches || !sizes)
        return hipErrorInvalidValue;
    if (cap == prefill_expert_cap_small)
        plan_prefill<prefill_expert_cap_small><<<1, 512, 0, stream>>>(histogram, batches, sizes);
    else if (cap == prefill_expert_cap_large)
        plan_prefill<prefill_expert_cap_large><<<1, 512, 0, stream>>>(histogram, batches, sizes);
    else
        return hipErrorInvalidValue;
    return hipGetLastError();
}

void peer_prefill_packet(void *dst, const void *src, int rows, int group, hipStream_t stream) {
    copy_prefill<<<rows, 128, 0, stream>>>(static_cast<PrefillRoutes *>(dst), static_cast<const PrefillRoutes *>(src), group);
    checked(hipGetLastError());
}
static Hy4ExpertProjection shared_projection(Ops &op, const std::string &name, int k, int n) {
    const auto *w = op.gpu.model.find(name + ".trellis", op.rank);
    const auto *shape = op.gpu.model.shape_of(name, op.rank);
    if (!w || !shape || *shape != std::array<int, 2>{k, n} ||
        w->spec.shape.size() != 3 || w->spec.shape[0] != size_t(k / 16) ||
        w->spec.shape[1] != size_t(n / 16) ||
        (w->spec.shape[2] != 48 && w->spec.shape[2] != 64 && w->spec.shape[2] != 80))
        return {};
    return {static_cast<const uint16_t *>(op.param(name + ".suh").p),
            static_cast<const uint16_t *>(op.param(name + ".svh").p), static_cast<const uint32_t *>(op.gpu.device(*w)),
            uint64_t(w->spec.shape[2] / 16), k, n};
}

Mat feedforward(Ops &op, const std::string &p, Mat x, bool clip) {
    if (!clip && x.rows <= 16 && x.cols == 3072 &&
        p.ends_with(".shared_experts")) {
        auto gate = shared_projection(op, p + ".gate_proj", 3072, 1536);
        auto up = shared_projection(op, p + ".up_proj", 3072, 1536);
        if (gate.trellis && up.trellis && gate.bits == up.bits) {
            Mat activation = op.mat(x.rows, 1536);
            size_t mark = op.arena.cursor;
            auto partial = static_cast<float *>(op.arena.next(size_t(2 * 8 * x.rows * 1536) * sizeof(float)));
            checked(shelf_hy4_shared_gate_up(x.p, gate, up, partial, activation.p, x.rows, op.stream));
            op.arena.cursor = mark;
            return op.linear(p + ".down_proj", activation);
        }
    }
    Mat gate = op.linear(p + ".gate_proj", x);
    Mat up = op.linear(p + ".up_proj", x);
    return op.linear(p + ".down_proj", op.swiglu(gate, up, clip));
}
static Mat prefill_moe(Ops &op, int layer, const std::string &p, Mat x, Mat latent, const Hy4Route *picks, Mat shared) {
    auto &gpu = op.gpu;
    int groups = gpu.tp_size == 1 ? gpu.ep_size : 1;
    const int moe_groups = gpu.tp_size == 4 ? 4 : gpu.ep_size;
    unsigned active = 0;
    if (groups > 1)
        for (int owner : gpu.model.owners[layer - 1])
            active |= 1u << owner;
    const int shared_owner = shared_expert_owner_rank(layer, op.rank, gpu.tp_size);
    const bool owns_shared = op.rank == shared_owner;
    const bool async_shared_bcast = gpu.tp_size > 1 && x.rows >= 256 && !op.capture && gpu.tp_eager_gpu_barrier;
    const bool early_async_bcast = async_shared_bcast && gpu.tp_size == 4;
    const bool overlap_shared =
        gpu.tp_size > 1 && graph_shared_overlap(owns_shared, op.capture != nullptr, async_shared_bcast);
    if (early_async_bcast) {
        if (!owns_shared)
            shared = op.mat(x.rows, 3072);
        gpu.tp_bcast_shared_async(shared.p, size_t(x.rows) * 3072u * sizeof(uint16_t), shared_owner, op.rank);
    } else if (overlap_shared) {
        shared = start_shared_experts(op, p + "shared_experts", x);
    }
    Mat result = op.mat(x.rows, 1536);
    if (gpu.tp_size > 1 && !owns_shared && !async_shared_bcast)
        shared = op.mat(x.rows, 3072);
    float *result_f32 =
        gpu.tp_size > 1 ? static_cast<float *>(op.arena.next(size_t(x.rows) * 1536 * sizeof(float))) : nullptr;
    auto mark = op.arena.cursor;
    const bool use_cpu = (groups == 1 && gpu.tp_size == 1 && gpu.cpu_moe != nullptr);
    const int *layer_owners = gpu.moe_owners[op.rank] + (layer - 1) * 512;
    for (int first = 0; first < x.rows; first += expert_tile_rows) {
        Mat tile = latent.row(first, std::min(expert_tile_rows, x.rows - first));
        const int *tile_owners = layer_owners;
        bool split_mode = false;
        if (use_cpu) {
            split_mode = tile.rows > int(execution::CpuMoe::decode_rows);
            const int total_picks = tile.rows * 16;
            auto *ids_dev = static_cast<int32_t *>(op.arena.next(size_t(total_picks) * sizeof(int32_t)));
            auto *weights_dev = static_cast<float *>(op.arena.next(size_t(total_picks) * sizeof(float)));
            extract_hy4_routes<<<(total_picks + 255) / 256, 256, 0, op.stream>>>(
                picks + first * 16, ids_dev, weights_dev, total_picks);
            checked(hipGetLastError());
            auto st = gpu.cpu_moe->publish(layer - 1, split_mode, tile.rows, 16, 512, 1536, tile.p, 1536,
                                           ids_dev, weights_dev, layer_owners, op.stream);
            if (!st.ok())
                throw std::runtime_error(st.message());
            if (split_mode) {
                st = gpu.cpu_moe->split(layer_owners, 512, op.stream);
                if (!st.ok())
                    throw std::runtime_error(st.message());
                tile_owners = gpu.cpu_moe->split_slots();
            }
        }
        size_t choice_bytes = tile.rows * sizeof(PrefillRoutes);
        size_t bytes = choice_bytes + (groups > 1 ? tile.bytes() : 0);
        auto packet = static_cast<uint8_t *>(op.arena.next(bytes));
        auto choices = reinterpret_cast<PrefillRoutes *>(packet);
        auto copy = groups > 1 ? reinterpret_cast<uint4 *>(packet + choice_bytes) : nullptr;
        pack_prefill<<<tile.rows, 128, 0, op.stream>>>(tile, picks + first * 16, tile_owners,
                                                      moe_groups, active & ~1u, choices, copy, gpu.moe_counts[op.rank]);
        checked(hipGetLastError());
        std::array<Mat, 4> remote{};
        std::array<bool, 4> peer_result{};
        for (int r = 1; r < groups; ++r) {
            if (!(active & (1u << r))) continue;
            peer_result[r] = gpu.push ? gpu.peer[r][0] : gpu.peer[0][r];
            bool direct = gpu.push && peer_result[r];
            Ops rank(gpu, r);
            rank.arena.cursor = 0;
            auto recv = static_cast<uint8_t *>(rank.arena.next(bytes));
            gpu.transfer(recv, r, packet, 0, bytes, tile.rows);
            Mat input{reinterpret_cast<uint16_t *>(recv + choice_bytes), tile.rows, tile.cols};
            if (gpu.expert_begin[r]) checked(hipEventRecord(gpu.expert_begin[r], rank.stream));
            remote[r] = direct ? op.mat(tile.rows, 1536) : rank.mat(tile.rows, 1536);
            prefill_experts(rank, layer, input, reinterpret_cast<PrefillRoutes *>(recv), remote[r], peer_result[r]);
            if (peer_result[r]) {
                checked(hipEventSynchronize(gpu.ready[r][0][0]));
                gpu.record_event(gpu.ready[r][0][0], r);
            }
            if (gpu.expert_end[r]) checked(hipEventRecord(gpu.expert_end[r], rank.stream));
        }
        checked(hipSetDevice(gpu.physical[op.rank]));
        if (gpu.expert_begin[op.rank]) checked(hipEventRecord(gpu.expert_begin[op.rank], op.stream));
        Mat sum = result.row(first, tile.rows);
        prefill_experts(op, layer, tile, choices, sum, false,
                        result_f32 ? result_f32 + size_t(first) * 1536 : nullptr);
        if (gpu.expert_end[op.rank]) checked(hipEventRecord(gpu.expert_end[op.rank], op.stream));
        for (int r = 1; r < groups; ++r) {
            if (!(active & (1u << r))) continue;
            if (peer_result[r]) {
                checked(hipStreamWaitEvent(op.stream, gpu.ready[r][0][0], 0));
                add_prefill<<<dim3(1, tile.rows), 192, 0, op.stream>>>(sum, remote[r], choices, r);
                checked(hipGetLastError());
                gpu.transfer_bytes[r][0] += sum.bytes();
                if (!gpu.push) {
                    checked(hipEventSynchronize(gpu.ack[0][r][0]));
                    gpu.record_event(gpu.ack[0][r][0], op.rank);
                    checked(hipSetDevice(gpu.physical[r]));
                    checked(hipStreamWaitEvent(gpu.compute[r], gpu.ack[0][r][0], 0));
                    checked(hipSetDevice(gpu.physical[0]));
                }
            } else {
                Mat local = op.mat(tile.rows, 1536);
                gpu.transfer(local.p, 0, remote[r].p, r, local.bytes());
                op.add_into(sum, local, sum);
            }
        }
        if (gpu.expert_begin[op.rank]) {
            for (int r = op.rank; r < op.rank + groups; ++r) {
                if (r != op.rank && !(active & (1u << r))) continue;
                checked(hipSetDevice(gpu.physical[r]));
                checked(hipEventSynchronize(gpu.expert_end[r]));
                float ms;
                checked(hipEventElapsedTime(&ms, gpu.expert_begin[r], gpu.expert_end[r]));
                gpu.expert_ms[r] += ms;
            }
            checked(hipSetDevice(gpu.physical[op.rank]));
        }
        op.arena.cursor = mark;
    }
    if (async_shared_bcast) {
        if (!early_async_bcast) {
            if (owns_shared)
                shared = start_shared_experts(op, p + "shared_experts", x, false);
            else
                shared = op.mat(x.rows, 3072);
            gpu.tp_bcast_shared_async(shared.p, size_t(x.rows) * 3072u * sizeof(uint16_t), shared_owner, op.rank);
        }
        gpu.tp_sum_f32(result.p, result_f32, op.rank, result.bytes(), nullptr);
        gpu.ep_reduce(result.p, op.rank, result.bytes(), nullptr);
        Mat routed_up = op.linear(p + "routed_expert_up_proj", result);
        checked(hipStreamWaitEvent(op.stream, gpu.local_done[shared_owner], 0));
        return op.norm_sum(shared, routed_up, p + "combine_output_norm.weight");
    }
    if (overlap_shared)
        checked(hipStreamWaitEvent(op.stream, gpu.local_done[op.rank], 0));
    else if (owns_shared)
        shared = feedforward(op, p + "shared_experts", x);
    if (gpu.tp_size > 1) {
        uint16_t *shared_ptr = shared.p;
        gpu.moe_sum(result.p, result_f32, shared_ptr, x.rows, shared_owner, op.rank, op.capture);
        shared.p = shared_ptr;
    }
    return op.norm_sum(shared, op.linear(p + "routed_expert_up_proj", result), p + "combine_output_norm.weight");
}

void route_select(Ops &op, Mat x, const uint16_t *weight, const float *bias, const float *w_norms, Hy4Route *picks,
                  bool exact_only) {
    auto mark = op.arena.cursor;
    if (!exact_only && x.rows >= 32 && w_norms) {
        auto dots = static_cast<float *>(op.arena.next(size_t(x.rows) * 512 * 4));
        auto row_norms = static_cast<float *>(op.arena.next(size_t(x.rows) * 4));
        auto fallback_rows = static_cast<int *>(op.arena.next(size_t(x.rows) * 4));
        auto fallback_count = static_cast<int *>(op.arena.next(4));
        router_row_norms<<<x.rows, 256, 0, op.stream>>>(x, row_norms, fallback_count);
        if (x.rows >= 256)
            router_wmma<4, 4><<<dim3(512 / 64, (x.rows + 63) / 64), 32, 0, op.stream>>>(x, weight, dots);
        else
            router_wmma<1, 1><<<dim3(512 / 16, (x.rows + 15) / 16), 32, 0, op.stream>>>(x, weight, dots);
        choose_verified<<<x.rows, 512, 0, op.stream>>>(x, weight, dots, bias, row_norms, w_norms, picks,
                                                        fallback_rows, fallback_count);
        router_choose_fallback<<<std::min(x.rows, 64), 512, 0, op.stream>>>(x, weight, bias, fallback_rows,
                                                                            fallback_count, picks);
        checked(hipGetLastError());
        op.arena.cursor = mark;
        return;
    }
    auto scores = static_cast<float *>(op.arena.next(size_t(x.rows) * 512 * 4));
    if (x.rows <= 16)
        router_single<<<dim3(128, x.rows), 128, 0, op.stream>>>(x, weight, scores);
    else
        router<<<dim3(128, (x.rows + 3) / 4), 128, 0, op.stream>>>(x, weight, scores);
    checked(hipGetLastError());
    choose<<<x.rows, 512, 0, op.stream>>>(scores, bias, picks);
    checked(hipGetLastError());
    op.arena.cursor = mark;
}

Mat moe(Ops &op, int layer, Mat x) {
    std::string p = "model.layers." + std::to_string(layer) + ".mlp.";
    Mat shared_prefill{};
    if (op.gpu.tp_size == 4 && x.rows >= 256 && !op.capture && op.gpu.tp_eager_gpu_barrier &&
        shared_expert_owned(layer, op.rank, op.gpu.tp_size))
        shared_prefill = start_shared_experts(op, p + "shared_experts", x, false);
    Mat latent = op.linear(p + "routed_expert_down_proj", x);
    if (op.gpu.persistent_moe && x.rows == 1 && x.cols == 3072 && op.gpu.ep_size == 1 && op.gpu.tp_size == 1 &&
        !op.gpu.expert_begin[op.rank]) {
        auto s = p + "shared_experts.";
        Hy4SharedExpert shared{shared_projection(op, s + "gate_proj", 3072, 1536),
                               shared_projection(op, s + "up_proj", 3072, 1536),
                               shared_projection(op, s + "down_proj", 1536, 3072)};
        if (shared.gate.trellis && shared.up.trellis && shared.down.trellis && shared.gate.bits == shared.up.bits) {
            Mat routed = op.mat(1, 1536), local = op.mat(1, 3072);
            const auto mark = op.arena.cursor;
            auto *work = static_cast<Hy4PersistentWork *>(op.arena.next(sizeof(Hy4PersistentWork)));
            auto *scores = static_cast<float *>(op.arena.next(512 * sizeof(float)));
            router_single<<<128, 128, 0, op.stream>>>(x, static_cast<const uint16_t *>(op.param(p + "gate.weight").p), scores);
            choose<true><<<1, 512, 0, op.stream>>>(scores, static_cast<const float *>(op.param(p + "gate.e_score_correction_bias").p),
                                                  work->routes, op.gpu.moe_counts[op.rank]);
            checked(hipGetLastError());
            auto segment = op.capture && !op.batch_decode ? &op.capture->plan.layers[layer - 1] : nullptr;
            if (segment) {
                op.capture->finish(segment->scatter);
                op.capture->begin(op.rank);
            }
            checked(persistent_experts(x.p, latent.p, op.gpu.matrices[op.rank] + (layer - 1) * 1536,
                                       shared, work, routed.p, local.p, op.stream));
            if (segment) {
                op.capture->finish(segment->expert[op.rank]);
                op.capture->begin(op.rank);
            }
            op.arena.cursor = mark;
            return op.norm_bias(op.linear(p + "routed_expert_up_proj", routed), local.p, p + "combine_output_norm.weight");
        }
    }
    auto picks = static_cast<Hy4Route *>(op.arena.next(size_t(x.rows) * 16 * sizeof(Hy4Route)));
    const float *w_norms = op.gpu.gate_expert_norms[op.rank] ? op.gpu.gate_expert_norms[op.rank] + (layer - 1) * 512 : nullptr;
    route_select(op, x, static_cast<const uint16_t *>(op.param(p + "gate.weight").p),
                 static_cast<const float *>(op.param(p + "gate.e_score_correction_bias").p),
                 w_norms, picks);
    if (op.batch_decode && x.rows > 1 && x.rows <= Hy4GroupedPlan::max_rows)
        return decode_moe<Hy4GroupedPlan>(op, layer, p, x, latent, picks);
    if (Hy4MoePlan::supports(x.rows))
        return decode_moe<Hy4MoePlan>(op, layer, p, x, latent, picks);
    return prefill_moe(op, layer, p, x, latent, picks, shared_prefill);
}
}
