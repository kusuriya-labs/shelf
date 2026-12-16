#pragma once

#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/runtime/program/device_program.h>
#include <shelf/kernels/optimized/sampling_limits.h>
#include <shelf/kernels/optimized/sampling_rng.h>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kMaxSamplingAttempts = 4096u;
inline constexpr uint32_t kSamplingNoneMode = 0u;
inline constexpr uint32_t kSamplingGreedyMode = 1u;
inline constexpr uint32_t kSamplingStochasticMode = 2u;

struct SamplingRowParams {
    uint32_t mode = kSamplingNoneMode;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t top_k = 0u;
    uint64_t seed = 0u;
    uint64_t sample_index = 0u;
    bool pre_filter_gumbel = false;
};

struct SamplingTopKView {
    const int32_t* ids = nullptr;
    const float* logits = nullptr;
    uint32_t count = 0;
};

__host__ __device__ __forceinline__ SamplingRowParams sampling_row_params(
    const ::shelf::runtime::DeviceSamplingParams& p) {
    SamplingRowParams r;
    r.mode = p.mode;
    r.temperature = p.temperature;
    r.top_p = p.top_p;
    r.min_p = p.min_p;
    r.top_k = p.top_k;
    r.seed = p.seed;
    r.sample_index = p.sample_index;
    r.pre_filter_gumbel = (p.reserved[0] & kSamplingPreFilterGumbelFlag) != 0u;
    return r;
}

__host__ __device__ __forceinline__ bool sampling_topk_path_enabled(
    const ::shelf::runtime::DeviceSamplingParams& p) {
    return (p.reserved[0] & kSamplingTopKPathFlag) != 0u;
}

__device__ __forceinline__ void sampling_report_error(uint32_t* error_word) {
    if (error_word == nullptr) return;
    atomicCAS(error_word, 0u,
              static_cast<uint32_t>(::shelf::runtime::ProgramStatus::DISPATCH_FAILED));
}

namespace sampling_detail {

constexpr uint32_t kNoToken = 0xFFFFFFFFu;
constexpr float kNegInf = -3.4e38f;

__device__ __forceinline__ bool argmax_better(
    float cv, uint32_t ct, float bv, uint32_t bt) {
    return cv > bv || (cv == bv && ct < bt);
}

__device__ __forceinline__ bool min_p_membership(float weight, float min_p) {
    return min_p <= 0.0f || weight >= min_p;
}

__device__ __forceinline__ void block_argmax(
    float& value, uint32_t& token, float* sv, uint32_t* st) {
    const uint32_t n = blockDim.x;
    sv[threadIdx.x] = value;
    st[threadIdx.x] = token;
    __syncthreads();
    for (uint32_t off = n >> 1u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off) {
            const float ov = sv[threadIdx.x + off];
            const uint32_t ot = st[threadIdx.x + off];
            if (argmax_better(ov, ot, sv[threadIdx.x], st[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                st[threadIdx.x] = ot;
            }
        }
        __syncthreads();
    }
    value = sv[0];
    token = st[0];
}

__device__ __forceinline__ float block_max(float value, float* sv) {
    const uint32_t n = blockDim.x;
    sv[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t off = n >> 1u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off) {
            const float ov = sv[threadIdx.x + off];
            if (ov > sv[threadIdx.x]) sv[threadIdx.x] = ov;
        }
        __syncthreads();
    }
    return sv[0];
}

__device__ __forceinline__ double block_sum_f64(double value, double* sd) {
    const uint32_t n = blockDim.x;
    sd[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t off = n >> 1u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off) sd[threadIdx.x] += sd[threadIdx.x + off];
        __syncthreads();
    }
    return sd[0];
}

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t value, uint32_t* su) {
    const uint32_t n = blockDim.x;
    su[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t off = n >> 1u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off) su[threadIdx.x] += su[threadIdx.x + off];
        __syncthreads();
    }
    return su[0];
}

__device__ __forceinline__ float kth_logit(
    const float* row, uint32_t vocab_size, uint32_t k, uint32_t* histogram) {
    __shared__ uint32_t selected;
    __shared__ uint32_t remaining;
    if (threadIdx.x == 0u) {
        selected = 0u;
        remaining = k;
    }
    uint32_t mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t bin = threadIdx.x; bin < 256u; bin += blockDim.x)
            histogram[bin] = 0u;
        __syncthreads();
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            const uint32_t bits = row[v] == 0.0f ? 0u : __float_as_uint(row[v]);
            const uint32_t key = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
            if ((key & mask) == selected)
                atomicAdd(histogram + ((key >> shift) & 255u), 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            for (int bin = 255; bin >= 0; --bin) {
                if (remaining <= histogram[bin]) {
                    selected |= static_cast<uint32_t>(bin) << shift;
                    break;
                }
                remaining -= histogram[bin];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    return __uint_as_float((selected & 0x80000000u) ? selected ^ 0x80000000u : ~selected);
}

}  // namespace sampling_detail

__device__ __forceinline__ void sampling_sample_row(
    const float* __restrict__ row,
    uint32_t vocab_size,
    const SamplingRowParams& params,
    int32_t* __restrict__ out_token,
    uint32_t* error_word,
    uint32_t* attempt_count = nullptr) {
    using namespace sampling_detail;

    __shared__ float s_val[1024];
    __shared__ uint32_t s_tok[1024];
    __shared__ double s_acc[1024];

    if (attempt_count != nullptr && threadIdx.x == 0u) *attempt_count = 0u;

    if (params.mode == kSamplingNoneMode) {
        if (threadIdx.x == 0u) *out_token = -1;
        __syncthreads();
        return;
    }

    if (params.mode == kSamplingGreedyMode) {
        float best_value = kNegInf;
        uint32_t best_token = kNoToken;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            const float val = row[v];
            if (argmax_better(val, v, best_value, best_token)) {
                best_value = val;
                best_token = v;
            }
        }
        block_argmax(best_value, best_token, s_val, s_tok);
        if (threadIdx.x == 0u) {
            *out_token = best_token == kNoToken ? -1 : static_cast<int32_t>(best_token);
        }
        __syncthreads();
        if (best_token == kNoToken) {
            sampling_report_error(error_word);
        }
        return;
    }

    if (vocab_size == 0u || !(params.temperature > 0.0f)) {
        sampling_report_error(error_word);
        if (threadIdx.x == 0u) *out_token = -1;
        __syncthreads();
        return;
    }

    const float temperature = params.temperature;
    const float* logits = row;

    float lmax = kNegInf;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        const float val = logits[v];
        if (val > lmax) lmax = val;
    }
    lmax = block_max(lmax, s_val);

    double z = 0.0;
    const bool truncated = params.top_p < 1.0f && params.top_k > 0u &&
                           params.top_k < vocab_size;
    const float cutoff = truncated ? kth_logit(logits, vocab_size, params.top_k, s_tok)
                                   : -INFINITY;
    uint32_t above = 0u;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        const float val = logits[v];
        if (!truncated || val > cutoff || isnan(val)) {
            z += static_cast<double>(::expf((val - lmax) / temperature));
            ++above;
        }
    }
    z = block_sum_f64(z, s_acc);
    if (truncated) {
        above = block_sum_u32(above, s_tok);
        __syncthreads();
        z += static_cast<double>(params.top_k - above) * ::expf((cutoff - lmax) / temperature);
    }
    const bool usable = isfinite(lmax) && isfinite(z) && z > 0.0;

    if (!usable) {
        sampling_report_error(error_word);
        if (threadIdx.x == 0u) *out_token = -1;
        __syncthreads();
        return;
    }

    if (params.pre_filter_gumbel) {
        uint32_t nan_count = 0u;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            if (isnan(logits[v])) nan_count = 1u;
        }
        nan_count = block_sum_u32(nan_count, s_tok);
        if (nan_count != 0u) {
            sampling_report_error(error_word);
            if (threadIdx.x == 0u) *out_token = -1;
            __syncthreads();
            return;
        }

        float k_cutoff = -INFINITY;
        uint32_t k_tie_max_tid = vocab_size;
        bool k_allow_eq = true;
        if (params.top_k > 0u && params.top_k < vocab_size) {
            k_cutoff = kth_logit(logits, vocab_size, params.top_k, s_tok);
            uint32_t above_k = 0u;
            uint32_t eq_k = 0u;
            for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
                const float val = logits[v];
                if (val > k_cutoff) ++above_k;
                else if (val == k_cutoff) ++eq_k;
            }
            above_k = block_sum_u32(above_k, s_tok);
            eq_k = block_sum_u32(eq_k, s_tok);
            if (above_k >= params.top_k) {
                k_allow_eq = false;
            } else if (above_k + eq_k > params.top_k) {
                const uint32_t quota = params.top_k - above_k;
                uint32_t lo = 0u;
                uint32_t hi = vocab_size - 1u;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    uint32_t cnt = 0u;
                    for (uint32_t v = threadIdx.x; v <= mid; v += blockDim.x) {
                        if (logits[v] == k_cutoff) ++cnt;
                    }
                    cnt = block_sum_u32(cnt, s_tok);
                    if (cnt >= quota) hi = mid;
                    else lo = mid + 1u;
                }
                k_tie_max_tid = lo;
            }
        }

        auto in_top_k = [&](float val, uint32_t v) -> bool {
            if (!isfinite(val)) return false;
            if (val > k_cutoff) return true;
            return k_allow_eq && val == k_cutoff && v <= k_tie_max_tid;
        };

        double z_k = 0.0;
        float neg_lmin = kNegInf;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            const float val = logits[v];
            if (in_top_k(val, v)) {
                z_k += static_cast<double>(::expf((val - lmax) / temperature));
                if (-val > neg_lmin) neg_lmin = -val;
            }
        }
        z_k = block_sum_f64(z_k, s_acc);
        const float lmin_k = -block_max(neg_lmin, s_val);
        if (!isfinite(z_k) || !(z_k > 0.0)) {
            sampling_report_error(error_word);
            if (threadIdx.x == 0u) *out_token = -1;
            __syncthreads();
            return;
        }

        float p_cutoff = -INFINITY;
        uint32_t p_tie_max_tid = vocab_size;
        bool p_allow_eq = true;
        if (params.top_p < 1.0f) {
            const double p_mass = static_cast<double>(params.top_p) * z_k;
            float lo = lmin_k;
            float hi = lmax;
            for (uint32_t it = 0u; it < 32u; ++it) {
                const float mid = lo + 0.5f * (hi - lo);
                if (mid == lo || mid == hi) break;
                double m_gt = 0.0;
                for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
                    const float val = logits[v];
                    if (in_top_k(val, v) && val > mid) {
                        m_gt += static_cast<double>(::expf((val - lmax) / temperature));
                    }
                }
                m_gt = block_sum_f64(m_gt, s_acc);
                if (m_gt < p_mass) hi = mid;
                else lo = mid;
            }
            p_cutoff = hi;
            double strict_mass = 0.0;
            uint32_t eq_p = 0u;
            for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
                const float val = logits[v];
                if (!in_top_k(val, v)) continue;
                if (val > p_cutoff) {
                    strict_mass += static_cast<double>(::expf((val - lmax) / temperature));
                } else if (val == p_cutoff) {
                    ++eq_p;
                }
            }
            strict_mass = block_sum_f64(strict_mass, s_acc);
            eq_p = block_sum_u32(eq_p, s_tok);
            const double rem = p_mass - strict_mass;
            const double w_eq = static_cast<double>(::expf((p_cutoff - lmax) / temperature));
            uint32_t p_quota = 0u;
            if (rem <= 0.0) {
                p_quota = strict_mass == 0.0 ? 1u : 0u;
            } else if (w_eq > 0.0) {
                const double rq = ::ceil(rem / w_eq);
                p_quota = rq >= static_cast<double>(eq_p) ? eq_p : static_cast<uint32_t>(rq);
                if (p_quota == 0u) p_quota = 1u;
            } else {
                p_quota = eq_p;
            }
            if (p_quota == 0u) {
                p_allow_eq = false;
            } else if (p_quota < eq_p) {
                uint32_t tlo = 0u;
                uint32_t thi = vocab_size - 1u;
                while (tlo < thi) {
                    const uint32_t tmid = tlo + ((thi - tlo) >> 1u);
                    uint32_t cnt = 0u;
                    for (uint32_t v = threadIdx.x; v <= tmid; v += blockDim.x) {
                        const float val = logits[v];
                        if (in_top_k(val, v) && val == p_cutoff) ++cnt;
                    }
                    cnt = block_sum_u32(cnt, s_tok);
                    if (cnt >= p_quota) thi = tmid;
                    else tlo = tmid + 1u;
                }
                p_tie_max_tid = tlo;
            }
        }

        float best_score = kNegInf;
        uint32_t best_token = kNoToken;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            const float val = logits[v];
            if (!in_top_k(val, v)) continue;
            const bool in_p = (val > p_cutoff) || (p_allow_eq && val == p_cutoff && v <= p_tie_max_tid);
            if (!in_p) continue;
            const float weight = ::expf((val - lmax) / temperature);
            if (!min_p_membership(weight, params.min_p)) continue;
            const float u = sampling_uniform(params.seed, params.sample_index, 0u, v);
            const float score = (val - lmax) / temperature + sampling_gumbel(u);
            if (argmax_better(score, v, best_score, best_token)) {
                best_score = score;
                best_token = v;
            }
        }
        block_argmax(best_score, best_token, s_val, s_tok);
        const int32_t pre_res = best_token == kNoToken ? -1 : static_cast<int32_t>(best_token);
        if (pre_res < 0) sampling_report_error(error_word);
        if (threadIdx.x == 0u) {
            *out_token = pre_res;
            if (attempt_count != nullptr) {
                *attempt_count = (pre_res < 0) ? kMaxSamplingAttempts : 1u;
            }
        }
        __syncthreads();
        return;
    }

    const double top_p_mass = static_cast<double>(params.top_p) * z;

    int32_t result = -1;
    uint32_t attempt = 0u;
    while (attempt < kMaxSamplingAttempts) {
        float best_score = kNegInf;
        uint32_t best_token = kNoToken;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            const float u =
                sampling_uniform(params.seed, params.sample_index, attempt, v);
            const float score =
                (logits[v] - lmax) / temperature + sampling_gumbel(u);
            if (argmax_better(score, v, best_score, best_token)) {
                best_score = score;
                best_token = v;
            }
        }
        block_argmax(best_score, best_token, s_val, s_tok);
        const uint32_t candidate = s_tok[0];
        __syncthreads();
        if (candidate == kNoToken) {
            ++attempt;
            continue;
        }
        const float candidate_logit = logits[candidate];
        const float candidate_weight =
            ::expf((candidate_logit - lmax) / temperature);

        uint32_t better_count = 0u;
        double better_mass = 0.0;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            const float val = logits[v];
            const bool better =
                (val > candidate_logit) || (val == candidate_logit && v < candidate);
            if (better) {
                ++better_count;
                better_mass +=
                    static_cast<double>(::expf((val - lmax) / temperature));
            }
        }
        better_count = block_sum_u32(better_count, s_tok);
        better_mass = block_sum_f64(better_mass, s_acc);

        const bool top_k_ok = (params.top_k == 0u) || (better_count < params.top_k);
        const bool top_p_ok =
            (params.top_p >= 1.0f) || (better_mass < top_p_mass);
        const bool min_p_ok = min_p_membership(candidate_weight, params.min_p);
        if (top_k_ok && top_p_ok && min_p_ok) {
            result = static_cast<int32_t>(candidate);
            break;
        }
        ++attempt;
    }

    if (result < 0) sampling_report_error(error_word);
    if (threadIdx.x == 0u) {
        *out_token = result;
        if (attempt_count != nullptr) {
            *attempt_count = (result < 0) ? kMaxSamplingAttempts : (attempt + 1u);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void sampling_topk_active_from_stats(
    uint32_t vocab_size,
    const SamplingRowParams& params,
    const SamplingTopKView& topk,
    float lmax,
    uint32_t nan_count,
    int32_t* __restrict__ out_token,
    uint32_t* error_word,
    uint32_t* attempt_count,
    uint32_t* active_count_out,
    float* __restrict__ s_val,
    uint32_t* __restrict__ s_tok,
    double* __restrict__ s_acc,
    uint32_t* __restrict__ s_active) {
    using namespace sampling_detail;

    const uint32_t count = topk.count;
    if (vocab_size == 0u || !(params.temperature > 0.0f) || topk.ids == nullptr ||
        topk.logits == nullptr || count == 0u || count > kSamplingMaxTopK) {
        sampling_report_error(error_word);
        if (threadIdx.x == 0u) *out_token = -1;
        __syncthreads();
        return;
    }

    const float temperature = params.temperature;

    bool usable = (isfinite(lmax) != 0) && lmax > kNegInf && nan_count == 0u;
    double z = 0.0;
    if (usable && params.top_p < 1.0f) {
        for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
            z += static_cast<double>(::expf((topk.logits[i] - lmax) / temperature));
        }
        z = block_sum_f64(z, s_acc);
        usable = (isfinite(z) != 0) && z > 0.0;
    }

    if (!usable) {
        sampling_report_error(error_word);
        if (threadIdx.x == 0u) *out_token = -1;
        __syncthreads();
        return;
    }

    const bool top_p_active = params.top_p < 1.0f;
    const bool min_p_active = params.min_p > 0.0f;
    const double top_p_mass = top_p_active ? static_cast<double>(params.top_p) * z : 0.0;
    if (threadIdx.x == 0u) {
        double prefix = 0.0;
        uint32_t active = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const float weight = ::expf((topk.logits[i] - lmax) / temperature);
            const bool take =
                (!top_p_active || prefix < top_p_mass) &&
                (!min_p_active || min_p_membership(weight, params.min_p));
            s_active[i] = take ? 1u : 0u;
            if (take) ++active;
            prefix += static_cast<double>(weight);
        }
        if (active_count_out != nullptr) *active_count_out = active;
    }
    __syncthreads();

    float best_score = kNegInf;
    uint32_t best_token = kNoToken;
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        if (s_active[i] == 0u) continue;
        const uint32_t token = static_cast<uint32_t>(topk.ids[i]);
        const float u = sampling_uniform(params.seed, params.sample_index, 0u, token);
        const float score =
            (topk.logits[i] - lmax) / temperature + sampling_gumbel(u);
        if (argmax_better(score, token, best_score, best_token)) {
            best_score = score;
            best_token = token;
        }
    }
    block_argmax(best_score, best_token, s_val, s_tok);

    const int32_t result =
        best_token == kNoToken ? -1 : static_cast<int32_t>(best_token);
    if (result < 0) sampling_report_error(error_word);
    if (threadIdx.x == 0u) {
        *out_token = result;
        if (attempt_count != nullptr) {
            *attempt_count = (result < 0) ? kMaxSamplingAttempts : 1u;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void sampling_topk_active_row(
    const float* __restrict__ row,
    uint32_t vocab_size,
    const SamplingRowParams& params,
    const SamplingTopKView& topk,
    int32_t* __restrict__ out_token,
    uint32_t* error_word,
    uint32_t* attempt_count = nullptr,
    uint32_t* active_count_out = nullptr) {
    using namespace sampling_detail;

    __shared__ float s_val[1024];
    __shared__ uint32_t s_tok[1024];
    __shared__ double s_acc[1024];
    __shared__ uint32_t s_active[kSamplingMaxTopK];

    if (attempt_count != nullptr && threadIdx.x == 0u) *attempt_count = 0u;

    if (params.mode == kSamplingNoneMode) {
        if (threadIdx.x == 0u) *out_token = -1;
        __syncthreads();
        return;
    }

    if (params.mode == kSamplingGreedyMode) {
        float best_value = kNegInf;
        uint32_t best_token = kNoToken;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            const float val = row[v];
            if (argmax_better(val, v, best_value, best_token)) {
                best_value = val;
                best_token = v;
            }
        }
        block_argmax(best_value, best_token, s_val, s_tok);
        if (threadIdx.x == 0u) {
            *out_token = best_token == kNoToken ? -1 : static_cast<int32_t>(best_token);
        }
        __syncthreads();
        if (best_token == kNoToken) {
            sampling_report_error(error_word);
        }
        return;
    }

    const uint32_t count = topk.count;
    if (vocab_size == 0u || !(params.temperature > 0.0f) || topk.ids == nullptr ||
        topk.logits == nullptr || count == 0u || count > kSamplingMaxTopK) {
        sampling_report_error(error_word);
        if (threadIdx.x == 0u) *out_token = -1;
        __syncthreads();
        return;
    }

    float lmax = kNegInf;
    uint32_t nan_count = 0u;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        const float val = row[v];
        if (val != val) nan_count = 1u;
        if (val > lmax) lmax = val;
    }
    lmax = block_max(lmax, s_val);
    nan_count = block_sum_u32(nan_count, s_tok);

    sampling_topk_active_from_stats(
        vocab_size, params, topk, lmax, nan_count, out_token, error_word,
        attempt_count, active_count_out, s_val, s_tok, s_acc, s_active);
}

__device__ __forceinline__ void sampling_topk_select_reference(
    const float* __restrict__ row,
    uint32_t vocab_size,
    uint32_t count,
    int32_t* __restrict__ ids,
    float* __restrict__ values) {
    using namespace sampling_detail;

    __shared__ float s_val[1024];
    __shared__ uint32_t s_tok[1024];
    __shared__ uint32_t s_taken[kSamplingMaxTopK];

    if (threadIdx.x == 0u) {
        for (uint32_t i = 0u; i < count; ++i) s_taken[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (uint32_t it = 0u; it < count; ++it) {
        float best_value = kNegInf;
        uint32_t best_token = kNoToken;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            bool taken = false;
            for (uint32_t t = 0u; t < it; ++t) {
                if (s_taken[t] == v) {
                    taken = true;
                    break;
                }
            }
            if (taken) continue;
            const float val = row[v];
            if (argmax_better(val, v, best_value, best_token)) {
                best_value = val;
                best_token = v;
            }
        }
        block_argmax(best_value, best_token, s_val, s_tok);
        if (threadIdx.x == 0u) {
            const uint32_t token = best_token == kNoToken ? 0u : best_token;
            s_taken[it] = token;
            ids[it] = static_cast<int32_t>(token);
            values[it] = best_token == kNoToken ? kNegInf : row[token];
        }
        __syncthreads();
    }
}

}  // namespace shelf::kernel
