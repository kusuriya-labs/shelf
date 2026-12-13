#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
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
