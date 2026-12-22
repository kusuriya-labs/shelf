#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <shelf/kernels/optimized/sampling_common.h>
#include <shelf/kernels/types/program_status.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

using namespace ::shelf::kernel::detail;

namespace {

constexpr uint32_t kSelectorThreads = kDflash2SelectorThreads;
constexpr uint32_t kSelectorMaxTopK = kDflash2SelectorMaxTopK;

__global__ void tree_probabilities_kernel(
    const float* logits, const int32_t* ids, const float* top_logits,
    DFlash2TreeProbabilities* output, uint32_t vocab, uint32_t top_k) {
    __shared__ float partial[kSelectorThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const float* values = logits + static_cast<size_t>(row) * vocab;
    float maximum = -INFINITY;
    for (uint32_t i = tid; i < vocab; i += kSelectorThreads)
        maximum = fmaxf(maximum, values[i]);
    partial[tid] = maximum;
    __syncthreads();
    for (uint32_t step = kSelectorThreads / 2; step; step >>= 1) {
        if (tid < step) partial[tid] = fmaxf(partial[tid], partial[tid + step]);
        __syncthreads();
    }
    maximum = partial[0];
    float sum = 0.0f;
    for (uint32_t i = tid; i < vocab; i += kSelectorThreads)
        sum += expf(values[i] - maximum);
    __syncthreads();
    partial[tid] = sum;
    __syncthreads();
    for (uint32_t step = kSelectorThreads / 2; step; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        __syncthreads();
    }
    if (tid == 0) {
        float mass = 0.0f;
        for (uint32_t j = 0; j < kDflash2TreeRetained; ++j) {
            if (j >= top_k) {
                output[row].ids[j] = -1;
                output[row].probabilities[j] = 0.0f;
                continue;
            }
            output[row].ids[j] = ids[static_cast<size_t>(row) * top_k + j];
            const float p = expf(top_logits[static_cast<size_t>(row) * top_k + j] - maximum) / partial[0];
            output[row].probabilities[j] = p;
            mass += p;
        }
        output[row].residual = fmaxf(0.0f, 1.0f - mass);
    }
}

__device__ __forceinline__ bool selector_better(float sa, int32_t ta, float sb, int32_t tb) {
    if (sa > sb) return true;
    if (sa < sb) return false;
    return ta < tb;
}

__device__ __forceinline__ void report_invalid_binding(uint32_t* error_word) {
    if (error_word == nullptr) return;
    atomicCAS(error_word,
              static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
              static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
}

__device__ __forceinline__ void candidate_selector_body(
    const bf16* hidden_proj,
    const int32_t* topk_ids,
    const float* topk_logits,
    const bf16* predecessor_codebook,
    const int8_t* predecessor_codes,
    const fp16_t* predecessor_scales,
    const bf16* successor_codebook,
    const int8_t* successor_codes,
    const fp16_t* successor_scales,
    int32_t anchor_token,
    const int32_t* row_predecessors,
    int32_t* output_tokens,
    float* output_scores,
    uint32_t draft_rows,
    uint32_t rank,
    uint32_t top_k,
    uint32_t vocab_size,
    uint32_t* error_word,
    float* partial) {
    const uint32_t tid = threadIdx.x;
    const uint32_t per_candidate = kSelectorThreads / top_k;
    if (per_candidate == 0u) return;
    const uint32_t candidate = tid / per_candidate;
    const uint32_t lane = tid % per_candidate;
    const uint32_t scale_stride = rank >> 5;

    int32_t predecessor = anchor_token;
    for (uint32_t row = 0u; row < draft_rows; ++row) {
        if (row_predecessors != nullptr) predecessor = row_predecessors[row];
        const bool pred_valid =
            predecessor >= 0 && static_cast<uint32_t>(predecessor) < vocab_size;
        if (!pred_valid) {
            if (tid == 0u) {
                report_invalid_binding(error_word);
                output_tokens[row] = -1;
            }
            if (output_scores != nullptr && candidate < top_k && lane == 0u) {
                output_scores[static_cast<std::size_t>(row) * top_k + candidate] = -INFINITY;
            }
            __syncthreads();
            predecessor = -1;
            continue;
        }

        const bf16* hidden = hidden_proj + static_cast<std::size_t>(row) * rank;
        const std::size_t pred_offset = static_cast<std::size_t>(predecessor) * rank;
        const bf16* pred_row =
            predecessor_codebook != nullptr ? predecessor_codebook + pred_offset : nullptr;
        const int8_t* pred_codes_row =
            predecessor_codes != nullptr ? predecessor_codes + pred_offset : nullptr;
        const fp16_t* pred_scales_row =
            predecessor_scales != nullptr
                ? predecessor_scales + static_cast<std::size_t>(predecessor) * scale_stride
                : nullptr;

        float acc = 0.0f;
        if (candidate < top_k) {
            const int32_t token = topk_ids[static_cast<std::size_t>(row) * top_k + candidate];
            const bool token_valid =
                token >= 0 && static_cast<uint32_t>(token) < vocab_size;
            if (token_valid) {
                const std::size_t succ_offset = static_cast<std::size_t>(token) * rank;
                const bf16* succ_row =
                    successor_codebook != nullptr ? successor_codebook + succ_offset : nullptr;
                const int8_t* succ_codes_row =
                    successor_codes != nullptr ? successor_codes + succ_offset : nullptr;
                const fp16_t* succ_scales_row =
                    successor_scales != nullptr
                        ? successor_scales + static_cast<std::size_t>(token) * scale_stride
                        : nullptr;
                for (uint32_t d = lane; d < rank; d += per_candidate) {
                    const float pred_v = pred_codes_row != nullptr
                        ? static_cast<float>(pred_codes_row[d]) *
                              static_cast<float>(pred_scales_row[d >> 5].value)
                        : bf16_to_f32(pred_row[d]);
                    const float succ_v = succ_codes_row != nullptr
                        ? static_cast<float>(succ_codes_row[d]) *
                              static_cast<float>(succ_scales_row[d >> 5].value)
                        : bf16_to_f32(succ_row[d]);
                    acc += pred_v * bf16_to_f32(hidden[d]) * succ_v;
                }
            } else if (lane == 0u) {
                report_invalid_binding(error_word);
            }
        }
        partial[tid] = acc;
        __syncthreads();
        for (uint32_t step = per_candidate / 2u; step > 0u; step >>= 1u) {
            if (candidate < top_k && lane < step) {
                partial[tid] += partial[tid + step];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            int32_t best_token = -1;
            float best_score = -INFINITY;
            bool have = false;
            bool row_invalid = false;
            for (uint32_t j = 0u; j < top_k; ++j) {
                const int32_t token = topk_ids[static_cast<std::size_t>(row) * top_k + j];
                if (token < 0 || static_cast<uint32_t>(token) >= vocab_size) {
                    row_invalid = true;
                    report_invalid_binding(error_word);
                    if (output_scores != nullptr) {
                        output_scores[static_cast<std::size_t>(row) * top_k + j] = -INFINITY;
                    }
                    continue;
                }
                const float score =
                    topk_logits[static_cast<std::size_t>(row) * top_k + j] +
                    partial[j * per_candidate];
                if (output_scores != nullptr) {
                    output_scores[static_cast<std::size_t>(row) * top_k + j] = score;
                }
                if (!have || selector_better(score, token, best_score, best_token)) {
                    best_score = score;
                    best_token = token;
                    have = true;
                }
            }
            output_tokens[row] = (row_invalid || !have) ? -1 : best_token;
        }
        __syncthreads();
        predecessor = output_tokens[row];
        __syncthreads();
    }
}

__device__ __forceinline__ int32_t selector_pick_gumbel_row(
    const int32_t* row_topk_ids,
    const float* row_topk_logits,
    const float* partial,
    uint32_t per_candidate,
    float* row_output_scores,
    uint32_t top_k,
    uint32_t vocab_size,
    uint32_t* error_word,
    const DFlash2SelectorSamplingParams& sampling,
    uint64_t step_sidx,
    float* cand_scores,
    int32_t* cand_ids) {
    bool row_invalid = false;
    uint32_t valid_count = 0u;
    for (uint32_t j = 0u; j < top_k; ++j) {
        const int32_t token = row_topk_ids[j];
        if (token < 0 || static_cast<uint32_t>(token) >= vocab_size) {
            row_invalid = true;
            report_invalid_binding(error_word);
            if (row_output_scores != nullptr) row_output_scores[j] = -INFINITY;
            continue;
        }
        const float score = row_topk_logits[j] + partial[j * per_candidate];
        if (row_output_scores != nullptr) row_output_scores[j] = score;
        if (isnan(score) || score == INFINITY) row_invalid = true;
        if (isfinite(score)) {
            cand_scores[valid_count] = score;
            cand_ids[valid_count] = token;
            ++valid_count;
        }
    }
    if (row_invalid || valid_count == 0u) {
        report_invalid_binding(error_word);
        return -1;
    }
    if (sampling.coupling_mode == 1u && sampling.temperature > 0.0f) {
        for (uint32_t a = 1u; a < valid_count; ++a) {
            const float sv = cand_scores[a];
            const int32_t tv = cand_ids[a];
            uint32_t b = a;
            while (b > 0u && selector_better(sv, tv, cand_scores[b - 1u], cand_ids[b - 1u])) {
                cand_scores[b] = cand_scores[b - 1u];
                cand_ids[b] = cand_ids[b - 1u];
                --b;
            }
            cand_scores[b] = sv;
            cand_ids[b] = tv;
        }
        const uint32_t k_lim =
            (sampling.sampling_top_k > 0u && sampling.sampling_top_k < valid_count)
                ? sampling.sampling_top_k
                : valid_count;
        const float lmax = cand_scores[0];
        double z = 0.0;
        for (uint32_t j = 0u; j < k_lim; ++j) {
            z += ::expf((cand_scores[j] - lmax) / sampling.temperature);
        }
        const bool top_p_active = sampling.top_p > 0.0f && sampling.top_p < 1.0f;
        const bool min_p_active = sampling.min_p > 0.0f;
        const double top_p_mass = top_p_active ? sampling.top_p * z : 0.0;
        double prefix = 0.0;
        int32_t best_token = -1;
        float best_score = -INFINITY;
        bool have = false;
        for (uint32_t j = 0u; j < k_lim; ++j) {
            const float scaled = (cand_scores[j] - lmax) / sampling.temperature;
            const float w = ::expf(scaled);
            const bool take = (j == 0u) ||
                ((!top_p_active || prefix < top_p_mass) &&
                 (!min_p_active || w >= sampling.min_p));
            prefix += w;
            if (!take) continue;
            const int32_t tok = cand_ids[j];
            const float u = sampling_uniform(
                sampling.seed, step_sidx, 0u, static_cast<uint64_t>(static_cast<uint32_t>(tok)));
            const float gscore = scaled + sampling_gumbel(u);
            if (!have || selector_better(gscore, tok, best_score, best_token)) {
                best_score = gscore;
                best_token = tok;
                have = true;
            }
        }
        return have ? best_token : -1;
    }
    int32_t best_token = cand_ids[0];
    float best_score = cand_scores[0];
    for (uint32_t j = 1u; j < valid_count; ++j) {
        if (selector_better(cand_scores[j], cand_ids[j], best_score, best_token)) {
            best_score = cand_scores[j];
            best_token = cand_ids[j];
        }
    }
    return best_token;
}

struct AlignedSelectorArgs {
    const bf16* hidden_proj;
    const int32_t* topk_ids;
    const float* topk_logits;
    const void* pred_data;
    const fp16_t* pred_scales;
    const void* succ_data;
    const fp16_t* succ_scales;
    int32_t* output_tokens;
    float* output_scores;
    uint32_t* error_word;
    int32_t anchor_token;
    uint32_t draft_rows;
    uint32_t rank;
    uint32_t top_k;
    uint32_t vocab_size;
    DFlash2SelectorSamplingParams sampling;
};

template <bool kPredInt8, bool kSuccInt8>
__global__ void dflash2_candidate_selector_aligned_kernel(AlignedSelectorArgs args) {
    __shared__ float partial[kSelectorThreads];
    __shared__ float cand_scores[kSelectorMaxTopK];
    __shared__ int32_t cand_ids[kSelectorMaxTopK];

    const uint32_t tid = threadIdx.x;
    const uint32_t top_k = args.top_k;
    const uint32_t per_candidate = kSelectorThreads / top_k;
    if (per_candidate == 0u) return;
    const uint32_t candidate = tid / per_candidate;
    const uint32_t lane = tid % per_candidate;
    const uint32_t rank = args.rank;
    const uint32_t scale_stride = rank >> 5;
    const uint32_t vocab_size = args.vocab_size;

    int32_t predecessor = args.anchor_token;
    for (uint32_t row = 0u; row < args.draft_rows; ++row) {
        const bool pred_valid =
            predecessor >= 0 && static_cast<uint32_t>(predecessor) < vocab_size;
        if (!pred_valid) {
            if (tid == 0u) {
                report_invalid_binding(args.error_word);
                args.output_tokens[row] = -1;
            }
            if (args.output_scores != nullptr && candidate < top_k && lane == 0u) {
                args.output_scores[static_cast<std::size_t>(row) * top_k + candidate] = -INFINITY;
            }
            __syncthreads();
            predecessor = -1;
            continue;
        }

        const bf16* hidden = args.hidden_proj + static_cast<std::size_t>(row) * rank;
        const std::size_t pred_offset = static_cast<std::size_t>(predecessor) * rank;

        float acc = 0.0f;
        if (candidate < top_k) {
            const int32_t token = args.topk_ids[static_cast<std::size_t>(row) * top_k + candidate];
            const bool token_valid =
                token >= 0 && static_cast<uint32_t>(token) < vocab_size;
            if (token_valid) {
                const std::size_t succ_offset = static_cast<std::size_t>(token) * rank;
                for (uint32_t d = lane; d < rank; d += per_candidate) {
                    float pred_v;
                    if constexpr (kPredInt8) {
                        const auto* pc = static_cast<const int8_t*>(args.pred_data) + pred_offset;
                        const auto* ps = args.pred_scales +
                            static_cast<std::size_t>(predecessor) * scale_stride;
                        pred_v = static_cast<float>(pc[d]) * static_cast<float>(ps[d >> 5].value);
                    } else {
                        const auto* pb = static_cast<const bf16*>(args.pred_data) + pred_offset;
                        pred_v = bf16_to_f32(pb[d]);
                    }
                    float succ_v;
                    if constexpr (kSuccInt8) {
                        const auto* sc = static_cast<const int8_t*>(args.succ_data) + succ_offset;
                        const auto* ss = args.succ_scales +
                            static_cast<std::size_t>(token) * scale_stride;
                        succ_v = static_cast<float>(sc[d]) * static_cast<float>(ss[d >> 5].value);
                    } else {
                        const auto* sb = static_cast<const bf16*>(args.succ_data) + succ_offset;
                        succ_v = bf16_to_f32(sb[d]);
                    }
                    acc += pred_v * bf16_to_f32(hidden[d]) * succ_v;
                }
            } else if (lane == 0u) {
                report_invalid_binding(args.error_word);
            }
        }
        partial[tid] = acc;
        __syncthreads();
        for (uint32_t step = per_candidate / 2u; step > 0u; step >>= 1u) {
            if (candidate < top_k && lane < step) {
                partial[tid] += partial[tid + step];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            args.output_tokens[row] = selector_pick_gumbel_row(
                args.topk_ids + static_cast<std::size_t>(row) * top_k,
                args.topk_logits + static_cast<std::size_t>(row) * top_k,
                partial, per_candidate,
                args.output_scores != nullptr ? args.output_scores + static_cast<std::size_t>(row) * top_k : nullptr,
                top_k, vocab_size, args.error_word, args.sampling,
                args.sampling.sample_index + static_cast<uint64_t>(row),
                cand_scores, cand_ids);
        }
        __syncthreads();
        predecessor = args.output_tokens[row];
        __syncthreads();
    }
}

struct AdaptiveTreeKernelArgs {
    const bf16* hidden_proj;
    const int32_t* topk_ids;
    const float* topk_logits;
    const void* pred_data;
    const fp16_t* pred_scales;
    const void* succ_data;
    const fp16_t* succ_scales;
    int32_t* output_tokens;
    DFlash2AdaptiveTreeDeviceOut* tree_out;
    uint32_t* error_word;
    int32_t anchor_token;
    uint32_t draft_rows;
    uint32_t rank;
    uint32_t top_k;
    uint32_t vocab_size;
    uint32_t position;
    uint32_t max_nodes;
    uint32_t force_chain;
    float p_lock;
    float ext_gamma;
};

template <bool kPredInt8, bool kSuccInt8>
__device__ __forceinline__ void adaptive_score_row(
    const AdaptiveTreeKernelArgs& args,
    uint32_t row,
    int32_t predecessor,
    uint32_t tid,
    uint32_t candidate,
    uint32_t lane,
    uint32_t per_candidate,
    uint32_t scale_stride,
    float* partial,
    float* s_pred_h,
    float* cand_scores,
    int32_t* cand_ids,
    int32_t* out_ids,
    float* out_probs,
    uint32_t* out_valid) {
    const uint32_t top_k = args.top_k;
    const uint32_t rank = args.rank;
    const uint32_t vocab_size = args.vocab_size;
    const bool pred_valid =
        predecessor >= 0 && static_cast<uint32_t>(predecessor) < vocab_size;
    const bool use_lds_pred = pred_valid && (rank <= 1024u);
    const bf16* hidden = args.hidden_proj + static_cast<std::size_t>(row) * rank;
    const std::size_t pred_offset = pred_valid ? static_cast<std::size_t>(predecessor) * rank : 0u;
    if (use_lds_pred) {
        for (uint32_t d = tid; d < rank; d += kSelectorThreads) {
            float pred_v;
            if constexpr (kPredInt8) {
                const auto* pc = static_cast<const int8_t*>(args.pred_data) + pred_offset;
                const auto* ps = args.pred_scales +
                    static_cast<std::size_t>(predecessor) * scale_stride;
                pred_v = static_cast<float>(pc[d]) * static_cast<float>(ps[d >> 5].value);
            } else {
                const auto* pb = static_cast<const bf16*>(args.pred_data) + pred_offset;
                pred_v = bf16_to_f32(pb[d]);
            }
            s_pred_h[d] = pred_v * bf16_to_f32(hidden[d]);
        }
        __syncthreads();
    } else if (!pred_valid && tid == 0u) {
        report_invalid_binding(args.error_word);
    }

    float acc = 0.0f;
    if (pred_valid && candidate < top_k) {
        const int32_t token = args.topk_ids[static_cast<std::size_t>(row) * top_k + candidate];
        if (token >= 0 && static_cast<uint32_t>(token) < vocab_size) {
            const std::size_t succ_offset = static_cast<std::size_t>(token) * rank;
            if (use_lds_pred) {
                if constexpr (!kSuccInt8) {
                    const auto* sb = static_cast<const bf16*>(args.succ_data) + succ_offset;
                    const bool aligned16 =
                        ((rank & 7u) == 0u) && ((reinterpret_cast<std::uintptr_t>(sb) & 15u) == 0u);
                    if (aligned16) {
                        for (uint32_t d = lane * 8u; d < rank; d += per_candidate * 8u) {
                            const uint4 raw = *reinterpret_cast<const uint4*>(sb + d);
                            const float4 p0 = *reinterpret_cast<const float4*>(s_pred_h + d);
                            const float4 p1 = *reinterpret_cast<const float4*>(s_pred_h + d + 4u);
                            acc = fmaf(p0.x, __uint_as_float(raw.x << 16u), acc);
                            acc = fmaf(p0.y, __uint_as_float(raw.x & 0xFFFF0000u), acc);
                            acc = fmaf(p0.z, __uint_as_float(raw.y << 16u), acc);
                            acc = fmaf(p0.w, __uint_as_float(raw.y & 0xFFFF0000u), acc);
                            acc = fmaf(p1.x, __uint_as_float(raw.z << 16u), acc);
                            acc = fmaf(p1.y, __uint_as_float(raw.z & 0xFFFF0000u), acc);
                            acc = fmaf(p1.z, __uint_as_float(raw.w << 16u), acc);
                            acc = fmaf(p1.w, __uint_as_float(raw.w & 0xFFFF0000u), acc);
                        }
                    } else {
                        for (uint32_t d = lane; d < rank; d += per_candidate) {
                            acc = fmaf(s_pred_h[d], bf16_to_f32(sb[d]), acc);
                        }
                    }
                } else {
                    const auto* sc = static_cast<const int8_t*>(args.succ_data) + succ_offset;
                    const auto* ss = args.succ_scales +
                        static_cast<std::size_t>(token) * scale_stride;
                    for (uint32_t d = lane; d < rank; d += per_candidate) {
                        const float succ_v =
                            static_cast<float>(sc[d]) * static_cast<float>(ss[d >> 5].value);
                        acc = fmaf(s_pred_h[d], succ_v, acc);
                    }
                }
            } else {
                for (uint32_t d = lane; d < rank; d += per_candidate) {
                    float pred_v;
                    if constexpr (kPredInt8) {
                        const auto* pc = static_cast<const int8_t*>(args.pred_data) + pred_offset;
                        const auto* ps = args.pred_scales +
                            static_cast<std::size_t>(predecessor) * scale_stride;
                        pred_v = static_cast<float>(pc[d]) * static_cast<float>(ps[d >> 5].value);
                    } else {
                        const auto* pb = static_cast<const bf16*>(args.pred_data) + pred_offset;
                        pred_v = bf16_to_f32(pb[d]);
                    }
                    float succ_v;
                    if constexpr (kSuccInt8) {
                        const auto* sc = static_cast<const int8_t*>(args.succ_data) + succ_offset;
                        const auto* ss = args.succ_scales +
                            static_cast<std::size_t>(token) * scale_stride;
                        succ_v = static_cast<float>(sc[d]) * static_cast<float>(ss[d >> 5].value);
                    } else {
                        const auto* sb = static_cast<const bf16*>(args.succ_data) + succ_offset;
                        succ_v = bf16_to_f32(sb[d]);
                    }
                    acc = fmaf(pred_v * bf16_to_f32(hidden[d]), succ_v, acc);
                }
            }
        } else if (lane == 0u) {
            report_invalid_binding(args.error_word);
        }
    }
    if (per_candidate <= 32u) {
        for (uint32_t step = per_candidate >> 1u; step > 0u; step >>= 1u) {
            acc += __shfl_xor(acc, static_cast<int>(step), static_cast<int>(per_candidate));
        }
        if (candidate < top_k && lane == 0u) {
            partial[candidate * per_candidate] = acc;
        }
        __syncthreads();
    } else {
        partial[tid] = acc;
        __syncthreads();
        for (uint32_t step = per_candidate / 2u; step > 0u; step >>= 1u) {
            if (candidate < top_k && lane < step) {
                partial[tid] += partial[tid + step];
            }
            __syncthreads();
        }
    }
    if (tid == 0u) {
        uint32_t valid_count = 0u;
        if (pred_valid) {
            for (uint32_t j = 0u; j < top_k; ++j) {
                const int32_t token = args.topk_ids[static_cast<std::size_t>(row) * top_k + j];
                if (token < 0 || static_cast<uint32_t>(token) >= vocab_size) {
                    report_invalid_binding(args.error_word);
                    continue;
                }
                const float score =
                    args.topk_logits[static_cast<std::size_t>(row) * top_k + j] +
                    partial[j * per_candidate];
                if (!isfinite(score)) continue;
                bool dup = false;
                for (uint32_t k = 0u; k < valid_count; ++k) {
                    if (cand_ids[k] == token) {
                        if (score > cand_scores[k]) cand_scores[k] = score;
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    cand_scores[valid_count] = score;
                    cand_ids[valid_count] = token;
                    ++valid_count;
                }
            }
        }
        for (uint32_t a = 1u; a < valid_count; ++a) {
            const float sv = cand_scores[a];
            const int32_t tv = cand_ids[a];
            uint32_t b = a;
            while (b > 0u && selector_better(sv, tv, cand_scores[b - 1u], cand_ids[b - 1u])) {
                cand_scores[b] = cand_scores[b - 1u];
                cand_ids[b] = cand_ids[b - 1u];
                --b;
            }
            cand_scores[b] = sv;
            cand_ids[b] = tv;
        }
        float z = 0.0f;
        const float lmax = valid_count > 0u ? cand_scores[0] : 0.0f;
        for (uint32_t j = 0u; j < valid_count; ++j) {
            z += ::expf(cand_scores[j] - lmax);
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        const uint32_t keep = valid_count < kDflash2AdaptiveTreeRetained
            ? valid_count
            : kDflash2AdaptiveTreeRetained;
        for (uint32_t j = 0u; j < kDflash2AdaptiveTreeRetained; ++j) {
            if (j < keep) {
                out_ids[j] = cand_ids[j];
                out_probs[j] = ::expf(cand_scores[j] - lmax) * inv_z;
            } else {
                out_ids[j] = -1;
                out_probs[j] = 0.0f;
            }
        }
        *out_valid = keep;
    }
    __syncthreads();
}

template <bool kPredInt8, bool kSuccInt8>
__global__ void dflash2_adaptive_tree_builder_kernel(AdaptiveTreeKernelArgs args) {
    constexpr uint32_t kMaxNodes = kDflash2AdaptiveTreeMaxNodes;
    constexpr uint32_t kMaxDrafts = kDflash2AdaptiveTreeMaxNodes - 1u;
    constexpr uint32_t kRet = kDflash2AdaptiveTreeRetained;
    constexpr uint32_t kPoolCap = kMaxNodes * kRet;

    __shared__ float partial[kSelectorThreads];
    __shared__ alignas(16) float s_pred_h[1024u];
    __shared__ float cand_scores[kSelectorMaxTopK];
    __shared__ int32_t cand_ids[kSelectorMaxTopK];

    __shared__ int32_t prim_ids[kMaxDrafts][kRet];
    __shared__ float prim_probs[kMaxDrafts][kRet];
    __shared__ uint32_t prim_count[kMaxDrafts];

    __shared__ int32_t node_token[kMaxNodes];
    __shared__ int32_t node_parent[kMaxNodes];
    __shared__ uint32_t node_depth[kMaxNodes];
    __shared__ float node_reach[kMaxNodes];
    __shared__ uint8_t node_is_primary[kMaxNodes];
    __shared__ uint8_t node_ext_steps[kMaxNodes];

    __shared__ int32_t pool_parent[kPoolCap];
    __shared__ int32_t pool_token[kPoolCap];
    __shared__ uint32_t pool_depth[kPoolCap];
    __shared__ float pool_reach[kPoolCap];
    __shared__ uint8_t pool_is_primary[kPoolCap];
    __shared__ uint8_t pool_ext_steps[kPoolCap];
    __shared__ uint8_t pool_used[kPoolCap];

    __shared__ int32_t recomp_ids[kRet];
    __shared__ float recomp_probs[kRet];
    __shared__ uint32_t recomp_valid;
    __shared__ uint32_t recomp_active;
    __shared__ uint32_t recomp_row;
    __shared__ int32_t recomp_pred;
    __shared__ int32_t recomp_parent;
    __shared__ float recomp_reach;
    __shared__ uint32_t recomp_ext;

    __shared__ uint32_t order_old[kMaxNodes];
    __shared__ int32_t old_to_new[kMaxNodes];
    __shared__ uint32_t s_anc_path[kMaxNodes];
    __shared__ int32_t s_next_pred;
    __shared__ uint32_t s_use_chain;
    __shared__ uint32_t s_done_expanding;
    __shared__ uint32_t s_num_nodes;
    __shared__ uint32_t s_pool_size;

    const uint32_t tid = threadIdx.x;
    const uint32_t top_k = args.top_k;
    const uint32_t per_candidate = kSelectorThreads / top_k;
    if (per_candidate == 0u) return;
    const uint32_t candidate = tid / per_candidate;
    const uint32_t lane = tid % per_candidate;
    const uint32_t scale_stride = args.rank >> 5;
    const uint32_t draft_rows = args.draft_rows < kMaxDrafts ? args.draft_rows : kMaxDrafts;
    const uint32_t target_nodes_raw =
        args.max_nodes < (draft_rows + 1u) ? args.max_nodes : (draft_rows + 1u);
    const uint32_t target_nodes =
        target_nodes_raw < kMaxNodes ? target_nodes_raw : kMaxNodes;

    int32_t predecessor = args.anchor_token;
    float prod4 = 1.0f;
    bool any_invalid = false;
    for (uint32_t row = 0u; row < draft_rows; ++row) {
        adaptive_score_row<kPredInt8, kSuccInt8>(
            args, row, predecessor, tid, candidate, lane, per_candidate, scale_stride,
            partial, s_pred_h, cand_scores, cand_ids,
            prim_ids[row], prim_probs[row], &prim_count[row]);
        if (tid == 0u) {
            const int32_t best = prim_count[row] > 0u ? prim_ids[row][0] : -1;
            if (args.output_tokens != nullptr) {
                args.output_tokens[row] = best;
            }
            if (prim_count[row] == 0u) any_invalid = true;
            if (row < 4u) {
                prod4 *= (prim_count[row] > 0u) ? prim_probs[row][0] : 0.0f;
            }
            s_next_pred = best;
        }
        __syncthreads();
        predecessor = s_next_pred;
        __syncthreads();
    }

    if (tid == 0u) {
        const bool chain =
            (args.force_chain != 0u) ||
            (draft_rows < 4u) ||
            (target_nodes <= 2u) ||
            any_invalid ||
            (prod4 >= args.p_lock);
        s_use_chain = chain ? 1u : 0u;
    }
    __syncthreads();

    DFlash2AdaptiveTreeDeviceOut* out = args.tree_out;
    if (s_use_chain != 0u) {
        if (tid < target_nodes) {
            out->verify_tokens[tid] = (tid == 0u) ? args.anchor_token : prim_ids[tid - 1u][0];
            out->tree_parent[tid] = static_cast<int32_t>(tid) - 1;
            out->tree_depth[tid] = tid;
            out->tree_rope_positions[tid] = args.position + tid;
            out->tree_committed_end[tid] = args.position;
        }
        if (tid <= target_nodes) {
            out->tree_anc_offsets[tid] = (tid * (tid + 1u)) >> 1u;
        }
        const uint32_t total_anc = (target_nodes * (target_nodes + 1u)) >> 1u;
        if (tid < total_anc) {
            uint32_t r = 0u;
            while (((r + 1u) * (r + 2u)) >> 1u <= tid) {
                ++r;
            }
            const uint32_t k = tid - ((r * (r + 1u)) >> 1u);
            out->tree_anc_positions[tid] = args.position + k;
        }
        if (tid == 0u) {
            out->has_tree_mask = 0u;
            out->num_nodes = target_nodes;
            out->primary_chain_len = target_nodes > 0u ? (target_nodes - 1u) : 0u;
            out->reserved0 = 0u;
        }
        return;
    }

    if (tid == 0u) {
        node_token[0] = args.anchor_token;
        node_parent[0] = -1;
        node_depth[0] = 0u;
        node_reach[0] = 1.0f;
        node_is_primary[0] = 1u;
        node_ext_steps[0] = 0u;
        s_num_nodes = 1u;
        s_pool_size = 0u;
        s_done_expanding = 0u;
        const uint32_t c0 = prim_count[0];
        for (uint32_t j = 0u; j < c0 && s_pool_size < kPoolCap; ++j) {
            const uint32_t p = s_pool_size++;
            pool_parent[p] = 0;
            pool_token[p] = prim_ids[0][j];
            pool_depth[p] = 1u;
            pool_reach[p] = prim_probs[0][j];
            pool_is_primary[p] = (j == 0u) ? 1u : 0u;
            pool_ext_steps[p] = 0u;
            pool_used[p] = 0u;
        }
    }
    __syncthreads();

    for (uint32_t step = 1u; step < target_nodes; ++step) {
        if (tid == 0u) {
            uint32_t best_c = UINT32_MAX;
            float best_reach = -1.0f;
            for (uint32_t c = 0u; c < s_pool_size; ++c) {
                if (pool_used[c] != 0u) continue;
                const float r = pool_reach[c];
                bool better = false;
                if (best_c == UINT32_MAX || r > best_reach) {
                    better = true;
                } else if (r == best_reach) {
                    if (pool_is_primary[c] != pool_is_primary[best_c]) {
                        better = pool_is_primary[c] > pool_is_primary[best_c];
                    } else if (pool_depth[c] != pool_depth[best_c]) {
                        better = pool_depth[c] < pool_depth[best_c];
                    }
                }
                if (better) {
                    best_c = c;
                    best_reach = r;
                }
            }
            if (best_c == UINT32_MAX) {
                s_done_expanding = 1u;
                recomp_active = 0u;
            } else {
                pool_used[best_c] = 1u;
                const uint32_t nid = s_num_nodes++;
                node_token[nid] = pool_token[best_c];
                node_parent[nid] = pool_parent[best_c];
                node_depth[nid] = pool_depth[best_c];
                node_reach[nid] = pool_reach[best_c];
                node_is_primary[nid] = pool_is_primary[best_c];
                node_ext_steps[nid] = pool_ext_steps[best_c];

                const uint32_t next_row = node_depth[nid];
                recomp_active = 0u;
                if (next_row < draft_rows && step + 1u < target_nodes) {
                    if (node_is_primary[nid] != 0u) {
                        const uint32_t cn = prim_count[next_row];
                        for (uint32_t j = 0u; j < cn && s_pool_size < kPoolCap; ++j) {
                            const uint32_t p = s_pool_size++;
                            pool_parent[p] = static_cast<int32_t>(nid);
                            pool_token[p] = prim_ids[next_row][j];
                            pool_depth[p] = next_row + 1u;
                            pool_reach[p] = node_reach[nid] * prim_probs[next_row][j];
                            pool_is_primary[p] = (j == 0u) ? 1u : 0u;
                            pool_ext_steps[p] = 0u;
                            pool_used[p] = 0u;
                        }
                    } else if (node_depth[nid] <= 3u && node_ext_steps[nid] < 2u) {
                        recomp_active = 1u;
                        recomp_row = next_row;
                        recomp_pred = node_token[nid];
                        recomp_parent = static_cast<int32_t>(nid);
                        recomp_reach = node_reach[nid];
                        recomp_ext = static_cast<uint32_t>(node_ext_steps[nid]) + 1u;
                    }
                }
            }
        }
        __syncthreads();
        if (s_done_expanding != 0u) break;
        if (recomp_active != 0u) {
            adaptive_score_row<kPredInt8, kSuccInt8>(
                args, recomp_row, recomp_pred, tid, candidate, lane, per_candidate, scale_stride,
                partial, s_pred_h, cand_scores, cand_ids,
                recomp_ids, recomp_probs, &recomp_valid);
            if (tid == 0u) {
                const uint32_t push_n = recomp_valid < 2u ? recomp_valid : 2u;
                for (uint32_t j = 0u; j < push_n && s_pool_size < kPoolCap; ++j) {
                    const uint32_t p = s_pool_size++;
                    pool_parent[p] = recomp_parent;
                    pool_token[p] = recomp_ids[j];
                    pool_depth[p] = recomp_row + 1u;
                    pool_reach[p] = recomp_reach * recomp_probs[j] * args.ext_gamma;
                    pool_is_primary[p] = 0u;
                    pool_ext_steps[p] = static_cast<uint8_t>(recomp_ext);
                    pool_used[p] = 0u;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        const uint32_t n = s_num_nodes;
        uint32_t cursor = 0u;
        uint32_t prim_len = 0u;
        for (uint32_t u = 0u; u < n; ++u) {
            if (node_is_primary[u] != 0u) {
                order_old[cursor] = u;
                old_to_new[u] = static_cast<int32_t>(cursor);
                if (u > 0u) ++prim_len;
                ++cursor;
            }
        }
        for (uint32_t u = 0u; u < n; ++u) {
            if (node_is_primary[u] == 0u) {
                order_old[cursor] = u;
                old_to_new[u] = static_cast<int32_t>(cursor);
                ++cursor;
            }
        }
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t u = order_old[i];
            out->verify_tokens[i] = node_token[u];
            out->tree_parent[i] = (i == 0u) ? -1 : old_to_new[node_parent[u]];
            out->tree_depth[i] = node_depth[u];
            out->tree_rope_positions[i] = args.position + node_depth[u];
            out->tree_committed_end[i] = args.position;
        }
        uint32_t anc_cursor = 0u;
        out->tree_anc_offsets[0] = 0u;
        for (uint32_t r = 0u; r < n; ++r) {
            uint32_t plen = 0u;
            int32_t cur = static_cast<int32_t>(r);
            while (cur >= 0 && plen < kMaxNodes) {
                s_anc_path[plen++] = args.position + static_cast<uint32_t>(cur);
                cur = out->tree_parent[cur];
            }
            for (uint32_t k = 0u; k < plen; ++k) {
                out->tree_anc_positions[anc_cursor++] = s_anc_path[plen - 1u - k];
            }
            out->tree_anc_offsets[r + 1u] = anc_cursor;
        }
        out->has_tree_mask = (prim_len + 1u < n) ? 1u : 0u;
        out->num_nodes = n;
        out->primary_chain_len = prim_len;
        out->reserved0 = 0u;
    }
}

__global__ void dflash2_candidate_selector_kernel(
    const bf16* hidden_proj,
    const int32_t* topk_ids,
    const float* topk_logits,
    const bf16* predecessor_codebook,
    const int8_t* predecessor_codes,
    const fp16_t* predecessor_scales,
    const bf16* successor_codebook,
    const int8_t* successor_codes,
    const fp16_t* successor_scales,
    int32_t anchor_token,
    const int32_t* row_predecessors,
    int32_t* output_tokens,
    float* output_scores,
    uint32_t draft_rows,
    uint32_t rank,
    uint32_t top_k,
    uint32_t vocab_size,
    uint32_t* error_word) {
    __shared__ float partial[kSelectorThreads];
    candidate_selector_body(hidden_proj, topk_ids, topk_logits, predecessor_codebook,
                            predecessor_codes, predecessor_scales, successor_codebook,
                            successor_codes, successor_scales, anchor_token, row_predecessors,
                            output_tokens, output_scores, draft_rows, rank, top_k, vocab_size,
                            error_word, partial);
}

__global__ void dflash2_candidate_selector_parents_kernel(
    const bf16* hidden_proj,
    const int32_t* topk_ids,
    const float* topk_logits,
    const bf16* predecessor_codebook,
    const int8_t* predecessor_codes,
    const fp16_t* predecessor_scales,
    const bf16* successor_codebook,
    const int8_t* successor_codes,
    const fp16_t* successor_scales,
    const int32_t* row_predecessors,
    int32_t* output_tokens,
    float* output_scores,
    uint32_t rank,
    uint32_t top_k,
    uint32_t vocab_size,
    uint32_t* error_word) {
    __shared__ float partial[kSelectorThreads];
    const uint32_t row = blockIdx.x;
    candidate_selector_body(
        hidden_proj + static_cast<std::size_t>(row) * rank,
        topk_ids + static_cast<std::size_t>(row) * top_k,
        topk_logits + static_cast<std::size_t>(row) * top_k,
        predecessor_codebook, predecessor_codes, predecessor_scales,
        successor_codebook, successor_codes, successor_scales,
        0, row_predecessors + row,
        output_tokens + row,
        output_scores != nullptr ? output_scores + static_cast<std::size_t>(row) * top_k
                                 : nullptr,
        1u, rank, top_k, vocab_size, error_word, partial);
}

__global__ void dflash2_candidate_selector_requests_kernel(
    const bf16* hidden_proj,
    const int32_t* topk_ids,
    const float* topk_logits,
    const bf16* predecessor_codebook,
    const int8_t* predecessor_codes,
    const fp16_t* predecessor_scales,
    const bf16* successor_codebook,
    const int8_t* successor_codes,
    const fp16_t* successor_scales,
    const DFlash2RequestDescriptor* requests,
    float* output_scores,
    uint32_t first_draft_row,
    uint32_t compact_draft_rows,
    uint32_t rank,
    uint32_t top_k,
    uint32_t vocab_size,
    uint32_t* error_word) {
    __shared__ float partial[kSelectorThreads];
    const DFlash2RequestDescriptor& request = requests[blockIdx.x];
    const uint32_t row_base = compact_draft_rows != 0u
        ? (request.row_begin - blockIdx.x)
        : (request.row_begin + first_draft_row);
    candidate_selector_body(
        hidden_proj + static_cast<std::size_t>(row_base) * rank,
        topk_ids + static_cast<std::size_t>(row_base) * top_k,
        topk_logits + static_cast<std::size_t>(row_base) * top_k,
        predecessor_codebook, predecessor_codes, predecessor_scales,
        successor_codebook, successor_codes, successor_scales,
        request.anchor_token, nullptr,
        request.output_drafts,
        output_scores != nullptr
            ? output_scores + static_cast<std::size_t>(row_base) * top_k
            : nullptr,
        request.num_drafts, rank, top_k, vocab_size, error_word, partial);
}


__global__ void topk_probabilities_kernel(
    const int32_t* ids,
    const float* top_logits,
    const float* normalizers,
    DFlash2TreeProbabilities* output,
    uint32_t top_k) {
    if (threadIdx.x != 0u) return;
    const uint32_t row = blockIdx.x;
    const float maximum = normalizers[static_cast<std::size_t>(row) * 2u];
    const float denominator = normalizers[static_cast<std::size_t>(row) * 2u + 1u];
    float mass = 0.0f;
    for (uint32_t j = 0; j < kDflash2TreeRetained; ++j) {
        if (j >= top_k) {
            output[row].ids[j] = -1;
            output[row].probabilities[j] = 0.0f;
            continue;
        }
        output[row].ids[j] = ids[static_cast<std::size_t>(row) * top_k + j];
        const float p = denominator > 0.0f
            ? expf(top_logits[static_cast<std::size_t>(row) * top_k + j] - maximum) /
                  denominator
            : 0.0f;
        output[row].probabilities[j] = p;
        mass += p;
    }
    output[row].residual = fmaxf(0.0f, 1.0f - mass);
}

}  // namespace

hipError_t launch_dflash2_tree_probabilities(
    const float* logits, const int32_t* topk_ids, const float* topk_logits,
    DFlash2TreeProbabilities* output, uint32_t rows, uint32_t vocab,
    uint32_t top_k, hipStream_t stream) {
    if (!logits || !topk_ids || !topk_logits || !output || !vocab || !top_k)
        return hipErrorInvalidValue;
    if (!rows) return hipSuccess;
    tree_probabilities_kernel<<<rows, kSelectorThreads, 0, stream>>>(
        logits, topk_ids, topk_logits, output, vocab, top_k);
    return hipGetLastError();
}

hipError_t launch_dflash2_candidate_selector(
    const DFlash2CandidateSelectorArgs& args,
    hipStream_t stream) {
    if (args.hidden_proj == nullptr || args.topk_ids == nullptr ||
        args.topk_logits == nullptr) {
        return hipErrorInvalidValue;
    }
    const bool pred_bf16 = args.predecessor_codebook != nullptr &&
        args.predecessor_codes == nullptr && args.predecessor_scales == nullptr;
    const bool pred_int8 = args.predecessor_codebook == nullptr &&
        args.predecessor_codes != nullptr && args.predecessor_scales != nullptr;
    const bool succ_bf16 = args.successor_codebook != nullptr &&
        args.successor_codes == nullptr && args.successor_scales == nullptr;
    const bool succ_int8 = args.successor_codebook == nullptr &&
        args.successor_codes != nullptr && args.successor_scales != nullptr;
    if (!(pred_bf16 || pred_int8) || !(succ_bf16 || succ_int8)) {
        return hipErrorInvalidValue;
    }
    if (args.rank == 0u || args.top_k == 0u || args.top_k > kSelectorMaxTopK ||
        args.vocab_size == 0u) {
        return hipErrorInvalidValue;
    }
    if ((pred_int8 || succ_int8) && (args.rank % 32u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.top_k > kSelectorThreads || (kSelectorThreads % args.top_k) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.requests != nullptr) {
        if (args.row_predecessors != nullptr) return hipErrorInvalidValue;
        if (args.request_count == 0u) {
            return hipErrorInvalidValue;
        }
        dflash2_candidate_selector_requests_kernel<<<args.request_count, kSelectorThreads, 0,
                                                    stream>>>(
            reinterpret_cast<const bf16*>(args.hidden_proj), args.topk_ids, args.topk_logits,
            reinterpret_cast<const bf16*>(args.predecessor_codebook),
            args.predecessor_codes, args.predecessor_scales,
            reinterpret_cast<const bf16*>(args.successor_codebook),
            args.successor_codes, args.successor_scales, args.requests,
            args.output_scores, args.first_draft_row, args.compact_draft_rows ? 1u : 0u,
            args.rank, args.top_k, args.vocab_size, args.error_word);
        return hipGetLastError();
    }
    if (args.output_tokens == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.draft_rows == 0u) return hipSuccess;
    if (args.row_predecessors == nullptr && (args.anchor_token < 0 ||
        static_cast<uint32_t>(args.anchor_token) >= args.vocab_size)) {
        return hipErrorInvalidValue;
    }
    const bool gumbel_sampling =
        args.sampling.coupling_mode != 0u && args.sampling.temperature > 0.0f;
    if (gumbel_sampling && args.row_predecessors == nullptr) {
        AlignedSelectorArgs kargs{
            reinterpret_cast<const bf16*>(args.hidden_proj),
            args.topk_ids,
            args.topk_logits,
            pred_int8 ? static_cast<const void*>(args.predecessor_codes)
                      : static_cast<const void*>(args.predecessor_codebook),
            args.predecessor_scales,
            succ_int8 ? static_cast<const void*>(args.successor_codes)
                      : static_cast<const void*>(args.successor_codebook),
            args.successor_scales,
            args.output_tokens,
            args.output_scores,
            args.error_word,
            args.anchor_token,
            args.draft_rows,
            args.rank,
            args.top_k,
            args.vocab_size,
            args.sampling,
        };
        if (pred_int8 && succ_int8) {
            dflash2_candidate_selector_aligned_kernel<true, true><<<1u, kSelectorThreads, 0, stream>>>(kargs);
        } else if (pred_int8) {
            dflash2_candidate_selector_aligned_kernel<true, false><<<1u, kSelectorThreads, 0, stream>>>(kargs);
        } else if (succ_int8) {
            dflash2_candidate_selector_aligned_kernel<false, true><<<1u, kSelectorThreads, 0, stream>>>(kargs);
        } else {
            dflash2_candidate_selector_aligned_kernel<false, false><<<1u, kSelectorThreads, 0, stream>>>(kargs);
        }
        return hipGetLastError();
    }
    if (args.row_predecessors != nullptr) {
        dflash2_candidate_selector_parents_kernel<<<args.draft_rows, kSelectorThreads, 0,
                                                   stream>>>(
            reinterpret_cast<const bf16*>(args.hidden_proj), args.topk_ids, args.topk_logits,
            reinterpret_cast<const bf16*>(args.predecessor_codebook),
            args.predecessor_codes, args.predecessor_scales,
            reinterpret_cast<const bf16*>(args.successor_codebook),
            args.successor_codes, args.successor_scales, args.row_predecessors,
            args.output_tokens, args.output_scores, args.rank, args.top_k,
            args.vocab_size, args.error_word);
        return hipGetLastError();
    }
    dflash2_candidate_selector_kernel<<<1u, kSelectorThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(args.hidden_proj), args.topk_ids,
        args.topk_logits, reinterpret_cast<const bf16*>(args.predecessor_codebook),
        args.predecessor_codes, args.predecessor_scales,
        reinterpret_cast<const bf16*>(args.successor_codebook),
        args.successor_codes, args.successor_scales, args.anchor_token,
        args.row_predecessors, args.output_tokens, args.output_scores, args.draft_rows, args.rank,
        args.top_k, args.vocab_size, args.error_word);
    return hipGetLastError();
}

hipError_t launch_dflash2_topk_probabilities(
    const int32_t* topk_ids,
    const float* topk_logits,
    const float* normalizers,
    DFlash2TreeProbabilities* output,
    uint32_t rows,
    uint32_t top_k,
    hipStream_t stream) {
    if (topk_ids == nullptr || topk_logits == nullptr || normalizers == nullptr ||
        output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u) return hipSuccess;
    if (top_k == 0u) return hipErrorInvalidValue;
    topk_probabilities_kernel<<<rows, 1u, 0, stream>>>(
        topk_ids, topk_logits, normalizers, output, top_k);
    return hipGetLastError();
}

hipError_t launch_dflash2_adaptive_tree_builder(
    const DFlash2AdaptiveTreeArgs& args,
    hipStream_t stream) {
    if (args.hidden_proj == nullptr || args.topk_ids == nullptr ||
        args.topk_logits == nullptr || args.tree_out == nullptr) {
        return hipErrorInvalidValue;
    }
    const bool pred_bf16 = args.predecessor_codebook != nullptr &&
        args.predecessor_codes == nullptr && args.predecessor_scales == nullptr;
    const bool pred_int8 = args.predecessor_codebook == nullptr &&
        args.predecessor_codes != nullptr && args.predecessor_scales != nullptr;
    const bool succ_bf16 = args.successor_codebook != nullptr &&
        args.successor_codes == nullptr && args.successor_scales == nullptr;
    const bool succ_int8 = args.successor_codebook == nullptr &&
        args.successor_codes != nullptr && args.successor_scales != nullptr;
    if (!(pred_bf16 || pred_int8) || !(succ_bf16 || succ_int8)) {
        return hipErrorInvalidValue;
    }
    if (args.rank == 0u || args.top_k == 0u || args.top_k > kSelectorMaxTopK ||
        args.vocab_size == 0u || args.draft_rows == 0u ||
        args.draft_rows >= kDflash2AdaptiveTreeMaxNodes ||
        args.max_nodes < 2u || args.max_nodes > kDflash2AdaptiveTreeMaxNodes) {
        return hipErrorInvalidValue;
    }
    if ((pred_int8 || succ_int8) && (args.rank % 32u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.top_k > kSelectorThreads || (kSelectorThreads % args.top_k) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.anchor_token < 0 || static_cast<uint32_t>(args.anchor_token) >= args.vocab_size) {
        return hipErrorInvalidValue;
    }
    AdaptiveTreeKernelArgs kargs{
        reinterpret_cast<const bf16*>(args.hidden_proj),
        args.topk_ids,
        args.topk_logits,
        pred_int8 ? static_cast<const void*>(args.predecessor_codes)
                  : static_cast<const void*>(args.predecessor_codebook),
        args.predecessor_scales,
        succ_int8 ? static_cast<const void*>(args.successor_codes)
                  : static_cast<const void*>(args.successor_codebook),
        args.successor_scales,
        args.output_tokens,
        args.tree_out,
        args.error_word,
        args.anchor_token,
        args.draft_rows,
        args.rank,
        args.top_k,
        args.vocab_size,
        args.position,
        args.max_nodes,
        args.force_chain,
        args.p_lock,
        args.ext_gamma,
    };
    if (pred_int8 && succ_int8) {
        dflash2_adaptive_tree_builder_kernel<true, true><<<1u, kSelectorThreads, 0, stream>>>(kargs);
    } else if (pred_int8) {
        dflash2_adaptive_tree_builder_kernel<true, false><<<1u, kSelectorThreads, 0, stream>>>(kargs);
    } else if (succ_int8) {
        dflash2_adaptive_tree_builder_kernel<false, true><<<1u, kSelectorThreads, 0, stream>>>(kargs);
    } else {
        dflash2_adaptive_tree_builder_kernel<false, false><<<1u, kSelectorThreads, 0, stream>>>(kargs);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
