#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <shelf/kernels/optimized/sampling_common.h>
#include <shelf/runtime/program/device_program.h>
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

__device__ __forceinline__ const ::shelf::runtime::LogitBiasEntry* selector_find_bias(
    const ::shelf::runtime::LogitBiasEntry* entries,
    uint32_t count,
    uint32_t token) {
    if (entries == nullptr || count == 0u) return nullptr;
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (entries[mid].token_id < token) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < count && entries[lo].token_id == token) return entries + lo;
    return nullptr;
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

__device__ __forceinline__ int32_t selector_pick_aligned_row(
    const int32_t* row_topk_ids,
    const float* row_topk_logits,
    const float* partial,
    uint32_t per_candidate,
    const int32_t* prev_tokens,
    uint32_t prev_count,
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
        float score = row_topk_logits[j] + partial[j * per_candidate];
        if (sampling.penalty_align != 0u) {
            const uint32_t utok = static_cast<uint32_t>(token);
            const auto* bias = selector_find_bias(
                sampling.logit_bias_entries, sampling.logit_bias_count, utok);
            if (bias != nullptr) {
                if (bias->bias <= ::shelf::runtime::kLogitBiasHardBanThreshold ||
                    (isinf(bias->bias) && bias->bias < 0.0f)) {
                    score = -INFINITY;
                } else if (isfinite(score)) {
                    score += bias->bias;
                }
            }
            if (sampling.presence_penalty != 0.0f && isfinite(score)) {
                bool present = false;
                if (sampling.presence_bitset != nullptr &&
                    (utok >> 5u) < sampling.presence_vocab_words) {
                    present = (sampling.presence_bitset[utok >> 5u] &
                               (1u << (utok & 31u))) != 0u;
                }
                if (!present && prev_tokens != nullptr) {
                    for (uint32_t prev = 0u; prev < prev_count; ++prev) {
                        if (prev_tokens[prev] == token) {
                            present = true;
                            break;
                        }
                    }
                }
                if (present) score -= sampling.presence_penalty;
            }
        }
        if (row_output_scores != nullptr) row_output_scores[j] = score;
        if (isfinite(score)) {
            cand_scores[valid_count] = score;
            cand_ids[valid_count] = token;
            ++valid_count;
        }
    }
    if (row_invalid || valid_count == 0u) return -1;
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
        const float inv_temp = 1.0f / sampling.temperature;
        float z = 0.0f;
        for (uint32_t j = 0u; j < k_lim; ++j) {
            z += ::expf((cand_scores[j] - lmax) * inv_temp);
        }
        const bool top_p_active = sampling.top_p > 0.0f && sampling.top_p < 1.0f;
        const bool min_p_active = sampling.min_p > 0.0f;
        const float top_p_mass = top_p_active ? sampling.top_p * z : 0.0f;
        float prefix = 0.0f;
        int32_t best_token = -1;
        float best_score = -INFINITY;
        bool have = false;
        for (uint32_t j = 0u; j < k_lim; ++j) {
            const float scaled = (cand_scores[j] - lmax) * inv_temp;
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
            args.output_tokens[row] = selector_pick_aligned_row(
                args.topk_ids + static_cast<std::size_t>(row) * top_k,
                args.topk_logits + static_cast<std::size_t>(row) * top_k,
                partial, per_candidate,
                args.output_tokens, row,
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
    const bool aligned_sampling =
        args.sampling.coupling_mode != 0u || args.sampling.penalty_align != 0u;
    if (aligned_sampling && args.row_predecessors == nullptr) {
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

}  // namespace shelf::kernel
