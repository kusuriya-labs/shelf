#include <shelf/models/mistral5/mtp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace shelf::mistral5 {
namespace {

__device__ __forceinline__ float bf16_to_f32_mtp(bf16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ bf16_t f32_to_bf16_mtp(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

__device__ __forceinline__ float fp16_to_f32_mtp(fp16_t v) {
    return static_cast<float>(v.value);
}

__device__ __forceinline__ float sigmoid_mtp(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float wave32_sum_mtp(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ float block256_sum_mtp(float val, float* smem) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    val = wave32_sum_mtp(val);
    if (lane == 0u) smem[wid] = val;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0u) {
        total = lane < 8u ? smem[lane] : 0.0f;
        total = wave32_sum_mtp(total);
        if (lane == 0u) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ bool top2_better(float v_a, std::int32_t id_a,
                                            float v_b, std::int32_t id_b) {
    return (v_a > v_b) || (v_a == v_b && id_a < id_b);
}

__device__ __forceinline__ void top2_insert(
    float val, std::int32_t id,
    float& v0, std::int32_t& i0,
    float& v1, std::int32_t& i1) {
    if (id < 0) return;
    if (i0 < 0 || top2_better(val, id, v0, i0)) {
        if (id != i0) {
            v1 = v0;
            i1 = i0;
        }
        v0 = val;
        i0 = id;
    } else if (id != i0 && (i1 < 0 || top2_better(val, id, v1, i1))) {
        v1 = val;
        i1 = id;
    }
}

__global__ void __launch_bounds__(256) mistral5_wr_read_raw_kernel(
    const float* __restrict__ residual_streams,
    const float* __restrict__ read_logit,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * dim;
    if (idx >= total) return;
    const std::uint32_t row = static_cast<std::uint32_t>(idx / dim);
    const std::uint32_t d = static_cast<std::uint32_t>(idx % dim);
    const float* row_base = residual_streams + static_cast<std::size_t>(row) * num_streams * dim;
    float mix = 0.0f;
    if (num_streams > 1u && read_logit != nullptr) {
        for (std::uint32_t s = 0u; s < num_streams; ++s) {
            mix += sigmoid_mtp(read_logit[s]) * row_base[static_cast<std::size_t>(s) * dim + d];
        }
    } else {
        mix = row_base[d];
    }
    output[idx] = f32_to_bf16_mtp(mix);
}

template <bool kInt8Embed>
__global__ void __launch_bounds__(256) mistral5_mtp_embed_rmsnorm_concat_kernel(
    const bf16_t* __restrict__ emb_bf16,
    const std::int8_t* __restrict__ emb_codes,
    const fp16_t* __restrict__ emb_scales,
    const std::int32_t* __restrict__ token_ids,
    const bf16_t* __restrict__ h_prev,
    const bf16_t* __restrict__ norm_e_weight,
    const bf16_t* __restrict__ norm_h_weight,
    bf16_t* __restrict__ concat_out,
    std::uint32_t dim,
    float eps,
    std::uint32_t use_megatron_norm) {
    __shared__ float smem[8];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t tok = static_cast<std::uint32_t>(token_ids[row]);
    const std::uint32_t groups = dim / 32u;

    const bf16_t* e_bf16_row = !kInt8Embed ? (emb_bf16 + static_cast<std::size_t>(tok) * dim) : nullptr;
    const std::int8_t* e_code_row = kInt8Embed ? (emb_codes + static_cast<std::size_t>(tok) * dim) : nullptr;
    const fp16_t* e_scale_row = kInt8Embed ? (emb_scales + static_cast<std::size_t>(tok) * groups) : nullptr;
    const bf16_t* h_row = h_prev + static_cast<std::size_t>(row) * dim;
    bf16_t* out_e = concat_out + static_cast<std::size_t>(row) * 2u * dim;
    bf16_t* out_h = out_e + dim;

    auto load_emb = [&](std::uint32_t d) -> float {
        if constexpr (kInt8Embed) {
            return static_cast<float>(e_code_row[d]) * fp16_to_f32_mtp(e_scale_row[d >> 5u]);
        } else {
            return bf16_to_f32_mtp(e_bf16_row[d]);
        }
    };

    if (use_megatron_norm == 0u) {
        for (std::uint32_t d = tid; d < dim; d += 256u) {
            out_e[d] = f32_to_bf16_mtp(load_emb(d));
            out_h[d] = h_row[d];
        }
        return;
    }

    float sum_sq_e = 0.0f;
    float sum_sq_h = 0.0f;
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        const float ev = load_emb(d);
        const float hv = bf16_to_f32_mtp(h_row[d]);
        sum_sq_e += ev * ev;
        sum_sq_h += hv * hv;
    }
    const float inv_e = rsqrtf(block256_sum_mtp(sum_sq_e, smem) / static_cast<float>(dim) + eps);
    __syncthreads();
    const float inv_h = rsqrtf(block256_sum_mtp(sum_sq_h, smem) / static_cast<float>(dim) + eps);

    for (std::uint32_t d = tid; d < dim; d += 256u) {
        const float ev = load_emb(d);
        const float hv = bf16_to_f32_mtp(h_row[d]);
        out_e[d] = f32_to_bf16_mtp(ev * inv_e * bf16_to_f32_mtp(norm_e_weight[d]));
        out_h[d] = f32_to_bf16_mtp(hv * inv_h * bf16_to_f32_mtp(norm_h_weight[d]));
    }
}

__global__ void __launch_bounds__(256) mistral5_mtp_add_rmsnorm_bf16_kernel(
    const bf16_t* __restrict__ a,
    const bf16_t* __restrict__ b,
    const bf16_t* __restrict__ c,
    const bf16_t* __restrict__ norm_weight,
    bf16_t* __restrict__ residual_out,
    bf16_t* __restrict__ norm_out,
    std::uint32_t dim,
    float eps) {
    __shared__ float smem[8];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        float s = bf16_to_f32_mtp(a[base + d]) + bf16_to_f32_mtp(b[base + d]);
        if (c != nullptr) {
            s += bf16_to_f32_mtp(c[base + d]);
        }
        const bf16_t s_bf = f32_to_bf16_mtp(s);
        if (residual_out != nullptr) {
            residual_out[base + d] = s_bf;
        }
        const float sf = bf16_to_f32_mtp(s_bf);
        sum_sq += sf * sf;
    }
    const float inv_rms = rsqrtf(block256_sum_mtp(sum_sq, smem) / static_cast<float>(dim) + eps);
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        float sf = 0.0f;
        if (residual_out != nullptr) {
            sf = bf16_to_f32_mtp(residual_out[base + d]);
        } else {
            float s = bf16_to_f32_mtp(a[base + d]) + bf16_to_f32_mtp(b[base + d]);
            if (c != nullptr) {
                s += bf16_to_f32_mtp(c[base + d]);
            }
            sf = bf16_to_f32_mtp(f32_to_bf16_mtp(s));
        }
        norm_out[base + d] = f32_to_bf16_mtp(sf * inv_rms * bf16_to_f32_mtp(norm_weight[d]));
    }
}

__global__ void __launch_bounds__(256) mistral5_top2_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset) {
    __shared__ float s_v0[256];
    __shared__ std::int32_t s_i0[256];
    __shared__ float s_v1[256];
    __shared__ std::int32_t s_i1[256];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const float* src = logits + static_cast<std::size_t>(row) * local_vocab;

    float v0 = -3.402823466e+38f;
    std::int32_t i0 = -1;
    float v1 = -3.402823466e+38f;
    std::int32_t i1 = -1;

    for (std::uint32_t j = tid; j < local_vocab; j += 256u) {
        const float val = src[j];
        const std::int32_t gid = static_cast<std::int32_t>(vocab_offset + j);
        top2_insert(val, gid, v0, i0, v1, i1);
    }

    s_v0[tid] = v0;
    s_i0[tid] = i0;
    s_v1[tid] = v1;
    s_i1[tid] = i1;
    __syncthreads();

    for (std::uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float bv0 = s_v0[tid];
            std::int32_t bi0 = s_i0[tid];
            float bv1 = s_v1[tid];
            std::int32_t bi1 = s_i1[tid];
            top2_insert(s_v0[tid + stride], s_i0[tid + stride], bv0, bi0, bv1, bi1);
            top2_insert(s_v1[tid + stride], s_i1[tid + stride], bv0, bi0, bv1, bi1);
            s_v0[tid] = bv0;
            s_i0[tid] = bi0;
            s_v1[tid] = bv1;
            s_i1[tid] = bi1;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        out_vals[static_cast<std::size_t>(row) * 2u + 0u] = s_v0[0];
        out_vals[static_cast<std::size_t>(row) * 2u + 1u] = s_v1[0];
        out_ids[static_cast<std::size_t>(row) * 2u + 0u] = s_i0[0];
        out_ids[static_cast<std::size_t>(row) * 2u + 1u] = s_i1[0];
    }
}

__global__ void __launch_bounds__(256) mistral5_mtp_gather_rows_bf16_kernel(
    const bf16_t* __restrict__ src,
    const std::uint32_t* __restrict__ row_indices,
    bf16_t* __restrict__ dst,
    std::uint32_t dim) {
    const std::uint32_t lane_idx = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const std::uint32_t src_row = row_indices[lane_idx];
    dst[static_cast<std::size_t>(lane_idx) * dim + d] =
        src[static_cast<std::size_t>(src_row) * dim + d];
}

__global__ void __launch_bounds__(256) mistral5_mtp_gather_slot_prev_hidden_bf16_kernel(
    const bf16_t* __restrict__ slot_prev_hidden,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    bf16_t* __restrict__ dst,
    std::uint32_t dim) {
    const std::uint32_t lane_idx = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];
    const bf16_t* s_base = slot_prev_hidden + static_cast<std::size_t>(slot) * kGdpSnapshotSlots * dim;
    for (std::uint32_t t = 0u; t < r_count && t < kGdpSnapshotSlots; ++t) {
        dst[static_cast<std::size_t>(r_start + t) * dim + d] =
            s_base[static_cast<std::size_t>(t) * dim + d];
    }
    if (lane_idx == 0u) {
        const std::uint32_t n_rows = batch_desc->num_rows;
        for (std::uint32_t r = 0u; r < n_rows; ++r) {
            if (batch_desc->row_slot[r] == 0xffffffffu) {
                dst[static_cast<std::size_t>(r) * dim + d] = bf16_t{0u};
            }
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_mtp_scatter_slot_prev_hidden_bf16_kernel(
    const bf16_t* __restrict__ src,
    const std::uint32_t* __restrict__ lane_slots,
    const std::uint32_t* __restrict__ lane_row_starts,
    const std::uint32_t* __restrict__ lane_keep_counts,
    bf16_t* __restrict__ slot_prev_hidden,
    std::uint32_t dim) {
    const std::uint32_t lane_idx = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const std::uint32_t slot = lane_slots[lane_idx];
    const std::uint32_t r_start = lane_row_starts[lane_idx];
    const std::uint32_t keep = lane_keep_counts[lane_idx];
    bf16_t* dst_base = slot_prev_hidden + static_cast<std::size_t>(slot) * kGdpSnapshotSlots * dim;
    for (std::uint32_t t = 0u; t < keep && t < kGdpSnapshotSlots; ++t) {
        dst_base[static_cast<std::size_t>(t) * dim + d] =
            src[static_cast<std::size_t>(r_start + t) * dim + d];
    }
}

}  // namespace

DynKPlan plan_mistral5_dyn_k(
    std::span<const runtime::SpecSessionBudgetState> sessions,
    const DynKPolicyConfig& policy) {
    DynKPlan out{};
    out.per_session_k.assign(sessions.size(), 0u);
    if (sessions.empty() || policy.max_drafts == 0u) {
        return out;
    }
    const std::uint32_t cap = std::min(policy.max_drafts, kMistral5MaxMtpDepth);
    if (!policy.enabled) {
        std::fill(out.per_session_k.begin(), out.per_session_k.end(), cap);
        out.budget_plan.effective_budget =
            static_cast<std::uint32_t>(sessions.size()) * (cap + 1u);
        out.budget_plan.total_rows = out.budget_plan.effective_budget;
        out.budget_plan.speculating_sessions = static_cast<std::uint32_t>(sessions.size());
        return out;
    }

    std::vector<runtime::SpecBudgetSession> reqs(sessions.size());
    for (std::size_t i = 0u; i < sessions.size(); ++i) {
        const auto& s = sessions[i];
        std::uint32_t desired = cap;
        if (s.spec_rounds >= 2u) {
            if (s.acc_ema < static_cast<double>(policy.min_acc_ema_for_any_k)) {
                desired = 0u;
            } else if (s.acc_ema < static_cast<double>(policy.min_acc_ema_for_full_k)) {
                desired = std::min(cap, 1u);
            } else if (s.acc_ema < 0.65 && cap > 2u) {
                desired = 2u;
            }
        }
        reqs[i].desired_k = desired;
        reqs[i].min_useful_k = 1u;
        reqs[i].acc_ema = s.acc_ema;
        reqs[i].has_acc_sample = (s.spec_rounds > 0u);
        reqs[i].was_active = s.was_active;
        reqs[i].active_streak = s.active_streak;
        reqs[i].idle_streak = s.idle_streak;
        reqs[i].eligible = (desired > 0u);
        reqs[i].order_key = static_cast<std::uint64_t>(i);
    }

    runtime::SpecBudgetConfig bcfg{};
    bcfg.verify_row_budget = policy.verify_row_budget;
    bcfg.policy = policy.budget_policy;
    bcfg.engine = runtime::SpecEngineKind::Mtp;
    bcfg.auto_ar_fallback = true;

    out.ar_fallback = runtime::spec_auto_ar_fallback_triggered(
        static_cast<std::uint32_t>(sessions.size()),
        policy.verify_row_budget,
        runtime::SpecEngineKind::Mtp);
    out.budget_plan = runtime::allocate_spec_draft_budget(reqs, bcfg, out.per_session_k);
    for (std::uint32_t& k : out.per_session_k) {
        if (k > cap) k = cap;
    }
    return out;
}

bool should_early_stop_draft_margin(
    std::uint32_t completed_drafts,
    std::uint32_t planned_k,
    float top1_minus_top2_margin,
    const DynKPolicyConfig& policy) noexcept {
    if (!policy.enabled || completed_drafts == 0u || completed_drafts >= planned_k) {
        return false;
    }
    if (!std::isfinite(top1_minus_top2_margin)) {
        return true;
    }
    // Tighter confidence required for deeper drafts (depth 2 -> depth 3).
    const float scaled_thresh =
        policy.margin_stop_threshold * (1.0f + 0.25f * static_cast<float>(completed_drafts - 1u));
    return top1_minus_top2_margin < scaled_thresh;
}

void merge_tp_top2(
    std::span<const float> vals0,
    std::span<const std::int32_t> ids0,
    std::span<const float> vals1,
    std::span<const std::int32_t> ids1,
    float& out_v0,
    std::int32_t& out_id0,
    float& out_v1,
    std::int32_t& out_id1) noexcept {
    out_v0 = -std::numeric_limits<float>::infinity();
    out_id0 = -1;
    out_v1 = -std::numeric_limits<float>::infinity();
    out_id1 = -1;

    auto better = [](float va, std::int32_t ia, float vb, std::int32_t ib) {
        return (va > vb) || (va == vb && ia < ib);
    };
    auto insert = [&](float val, std::int32_t id) {
        if (id < 0) return;
        if (out_id0 < 0 || better(val, id, out_v0, out_id0)) {
            if (id != out_id0) {
                out_v1 = out_v0;
                out_id1 = out_id0;
            }
            out_v0 = val;
            out_id0 = id;
        } else if (id != out_id0 && (out_id1 < 0 || better(val, id, out_v1, out_id1))) {
            out_v1 = val;
            out_id1 = id;
        }
    };

    const std::size_t n = std::min({vals0.size(), ids0.size(), vals1.size(), ids1.size()});
    for (std::size_t r = 0u; r < n; ++r) {
        insert(vals0[r], ids0[r]);
        insert(vals1[r], ids1[r]);
    }
}

hipError_t launch_wr_read_raw(
    const float* residual_streams,
    const float* read_logit,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * dim;
    const std::uint32_t blocks = static_cast<std::uint32_t>((total + 255ull) / 256ull);
    hipLaunchKernelGGL(
        mistral5_wr_read_raw_kernel, dim3(blocks), dim3(256u), 0, stream,
        residual_streams, read_logit, output, rows, dim, num_streams);
    return hipGetLastError();
}

hipError_t launch_mtp_embed_rmsnorm_concat_bf16(
    const bf16_t* tok_embeddings,
    const std::int32_t* token_ids,
    const bf16_t* h_prev,
    const bf16_t* norm_e_weight,
    const bf16_t* norm_h_weight,
    bf16_t* concat_out,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    bool use_megatron_norm,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        (mistral5_mtp_embed_rmsnorm_concat_kernel<false>),
        dim3(rows), dim3(256u), 0, stream,
        tok_embeddings, nullptr, nullptr, token_ids, h_prev,
        norm_e_weight, norm_h_weight, concat_out, dim, eps,
        use_megatron_norm ? 1u : 0u);
    return hipGetLastError();
}

hipError_t launch_mtp_embed_rmsnorm_concat_int8_w32(
    const std::int8_t* embed_codes,
    const fp16_t* embed_scales,
    const std::int32_t* token_ids,
    const bf16_t* h_prev,
    const bf16_t* norm_e_weight,
    const bf16_t* norm_h_weight,
    bf16_t* concat_out,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    bool use_megatron_norm,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        (mistral5_mtp_embed_rmsnorm_concat_kernel<true>),
        dim3(rows), dim3(256u), 0, stream,
        nullptr, embed_codes, embed_scales, token_ids, h_prev,
        norm_e_weight, norm_h_weight, concat_out, dim, eps,
        use_megatron_norm ? 1u : 0u);
    return hipGetLastError();
}

hipError_t launch_mtp_add_rmsnorm_bf16(
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* c,
    const bf16_t* norm_weight,
    bf16_t* residual_out,
    bf16_t* norm_out,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_mtp_add_rmsnorm_bf16_kernel,
        dim3(rows), dim3(256u), 0, stream,
        a, b, c, norm_weight, residual_out, norm_out, dim, eps);
    return hipGetLastError();
}

hipError_t launch_top2_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    hipStream_t stream) {
    if (rows == 0u || local_vocab == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_top2_f32_kernel,
        dim3(rows), dim3(256u), 0, stream,
        logits, out_vals, out_ids, local_vocab, vocab_offset);
    return hipGetLastError();
}

hipError_t launch_mtp_gather_rows_bf16(
    const bf16_t* src,
    const std::uint32_t* row_indices,
    bf16_t* dst,
    std::uint32_t num_lanes,
    std::uint32_t dim,
    hipStream_t stream) {
    if (num_lanes == 0u || dim == 0u) return hipSuccess;
    const dim3 grid((dim + 255u) / 256u, num_lanes, 1u);
    hipLaunchKernelGGL(
        mistral5_mtp_gather_rows_bf16_kernel,
        grid, dim3(256u), 0u, stream,
        src, row_indices, dst, dim);
    return hipGetLastError();
}

hipError_t launch_mtp_gather_slot_prev_hidden_bf16(
    const bf16_t* slot_prev_hidden,
    const Mistral5BatchDescriptor* batch_desc,
    bf16_t* dst,
    std::uint32_t num_lanes,
    std::uint32_t dim,
    hipStream_t stream) {
    if (num_lanes == 0u || dim == 0u) return hipSuccess;
    const dim3 grid((dim + 255u) / 256u, num_lanes, 1u);
    hipLaunchKernelGGL(
        mistral5_mtp_gather_slot_prev_hidden_bf16_kernel,
        grid, dim3(256u), 0u, stream,
        slot_prev_hidden, batch_desc, dst, dim);
    return hipGetLastError();
}

hipError_t launch_mtp_scatter_slot_prev_hidden_bf16(
    const bf16_t* src,
    const std::uint32_t* lane_slots,
    const std::uint32_t* lane_row_starts,
    const std::uint32_t* lane_keep_counts,
    bf16_t* slot_prev_hidden,
    std::uint32_t num_lanes,
    std::uint32_t dim,
    hipStream_t stream) {
    if (num_lanes == 0u || dim == 0u) return hipSuccess;
    const dim3 grid((dim + 255u) / 256u, num_lanes, 1u);
    hipLaunchKernelGGL(
        mistral5_mtp_scatter_slot_prev_hidden_bf16_kernel,
        grid, dim3(256u), 0u, stream,
        src, lane_slots, lane_row_starts, lane_keep_counts, slot_prev_hidden, dim);
    return hipGetLastError();
}

}  // namespace shelf::mistral5
