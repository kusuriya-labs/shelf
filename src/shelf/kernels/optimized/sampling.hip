#include <shelf/kernels/optimized/sampling.h>
#include <shelf/kernels/optimized/sampling_common.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cmath>

namespace shelf::kernel {
namespace {

constexpr uint32_t kThreads = 256u;
constexpr float kNegInf = -3.4e38f;
constexpr uint32_t kNoToken = 0xFFFFFFFFu;

__device__ __forceinline__
bool argmax_better(float cv, uint32_t ct, float bv, uint32_t bt) {
    return cv > bv || (cv == bv && ct < bt);
}

__device__ __forceinline__
void argmax_update(float cv, uint32_t ct, float& bv, uint32_t& bt) {
    if (argmax_better(cv, ct, bv, bt)) {
        bv = cv;
        bt = ct;
    }
}

__device__ __forceinline__
void argmax_reduce_block(float& best_value, uint32_t& best_token) {
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const float ov = __shfl_down(best_value, off, 32);
        const uint32_t ot = __shfl_down(best_token, off, 32);
        argmax_update(ov, ot, best_value, best_token);
    }
    __shared__ float s_vals[8];
    __shared__ uint32_t s_toks[8];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_vals[wave] = best_value;
        s_toks[wave] = best_token;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        const uint32_t i = threadIdx.x;
        best_value = i < 8u ? s_vals[i] : kNegInf;
        best_token = i < 8u ? s_toks[i] : kNoToken;
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_down(best_value, off, 32);
            const uint32_t ot = __shfl_down(best_token, off, 32);
            argmax_update(ov, ot, best_value, best_token);
        }
    }
}

__device__ __forceinline__ void argmax_single_body(
                                   const float* __restrict__ logits,
                                   const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
                                   int32_t* __restrict__ sampled_tokens,
                                   uint32_t vocab_size,
                                   uint32_t logits_row_stride,
                                   const uint32_t* __restrict__ output_rows) {
    const uint32_t slot = blockIdx.x;
    const uint32_t row = output_rows != nullptr ? output_rows[slot] : slot;
    __shared__ uint32_t do_sample;
    if (threadIdx.x == 0u) {
        do_sample = (sampling[slot].mode != 0u) ? 1u : 0u;
        if (do_sample == 0u) sampled_tokens[row] = -1;
    }
    __syncthreads();
    if (do_sample == 0u) return;
    float best_value = kNegInf;
    uint32_t best_token = kNoToken;
    const float* row_logits = logits + static_cast<size_t>(slot) * logits_row_stride;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        argmax_update(row_logits[v], v, best_value, best_token);
    }
    argmax_reduce_block(best_value, best_token);
    if (threadIdx.x == 0u)
        sampled_tokens[row] =
            best_token == kNoToken ? -1 : static_cast<int32_t>(best_token);
}

__global__ void argmax_single_impl(const float* __restrict__ logits,
                                   const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
                                   int32_t* __restrict__ sampled_tokens,
                                   uint32_t vocab_size,
                                   uint32_t logits_row_stride) {
    argmax_single_body(logits, sampling, sampled_tokens, vocab_size,
                       logits_row_stride, nullptr);
}

__global__ void argmax_stage1_impl(const float* __restrict__ logits,
                                   const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
                                   ArgMaxPair* __restrict__ partials,
                                   uint32_t vocab_size, uint32_t partitions,
                                   uint32_t logits_row_stride) {
    const uint32_t task = blockIdx.x;
    const uint32_t row = task / partitions;
    const uint32_t partition = task % partitions;
    if (sampling[row].mode == 0u) return;
    const uint32_t begin = static_cast<uint32_t>(
        (static_cast<uint64_t>(vocab_size) * partition) / partitions);
    const uint32_t end = static_cast<uint32_t>(
        (static_cast<uint64_t>(vocab_size) * (partition + 1u)) / partitions);
    float best_value = kNegInf;
    uint32_t best_token = kNoToken;
    const float* row_logits = logits + static_cast<size_t>(row) * logits_row_stride;
    for (uint32_t v = begin + threadIdx.x; v < end; v += blockDim.x) {
        argmax_update(row_logits[v], v, best_value, best_token);
    }
    argmax_reduce_block(best_value, best_token);
    if (threadIdx.x == 0u)
        partials[static_cast<size_t>(row) * partitions + partition] =
            ArgMaxPair{best_value, best_token};
}

__global__ void argmax_stage2_impl(const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
                                   int32_t* __restrict__ sampled_tokens,
                                   const ArgMaxPair* __restrict__ partials,
                                   uint32_t partitions) {
    const uint32_t row = blockIdx.x;
    __shared__ uint32_t do_sample;
    if (threadIdx.x == 0u) {
        do_sample = (sampling[row].mode != 0u) ? 1u : 0u;
        if (do_sample == 0u) sampled_tokens[row] = -1;
    }
    __syncthreads();
    if (do_sample == 0u) return;
    float best_value = kNegInf;
    uint32_t best_token = kNoToken;
    const ArgMaxPair* row_partials = partials + static_cast<size_t>(row) * partitions;
    for (uint32_t p = threadIdx.x; p < partitions; p += blockDim.x)
        argmax_update(row_partials[p].value, row_partials[p].token, best_value,
                      best_token);
    argmax_reduce_block(best_value, best_token);
    if (threadIdx.x == 0u) sampled_tokens[row] = static_cast<int32_t>(best_token);
}

__device__ __forceinline__
void top2_update(float c, uint32_t t, float& v1, uint32_t& t1, float& v2, uint32_t& t2) {
    if (argmax_better(c, t, v1, t1)) {
        v2 = v1;
        t2 = t1;
        v1 = c;
        t1 = t;
    } else if (t != t1 && argmax_better(c, t, v2, t2)) {
        v2 = c;
        t2 = t;
    }
}

__device__ __forceinline__
void top2_merge(float& v1, uint32_t& t1, float& v2, uint32_t& t2,
                float ov1, uint32_t ot1, float ov2, uint32_t ot2) {
    float wv1, wv2, lv1, lv2;
    uint32_t wt1, wt2, lt1, lt2;
    if (argmax_better(ov1, ot1, v1, t1)) {
        wv1 = ov1; wt1 = ot1; wv2 = ov2; wt2 = ot2;
        lv1 = v1; lt1 = t1; lv2 = v2; lt2 = t2;
    } else {
        wv1 = v1; wt1 = t1; wv2 = v2; wt2 = t2;
        lv1 = ov1; lt1 = ot1; lv2 = ov2; lt2 = ot2;
    }
    v1 = wv1;
    t1 = wt1;
    if (lt1 != wt1 && argmax_better(lv1, lt1, wv2, wt2)) {
        v2 = lv1;
        t2 = lt1;
    } else {
        v2 = wv2;
        t2 = wt2;
    }
    (void)lv2;
    (void)lt2;
}

__global__ void argmax_top2_impl(const float* __restrict__ logits,
                                 const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
                                 ArgMaxTop2* __restrict__ out,
                                 uint32_t vocab_size,
                                 uint32_t logits_row_stride) {
    const uint32_t row = blockIdx.x;
    __shared__ uint32_t do_sample;
    if (threadIdx.x == 0u) {
        do_sample = (sampling == nullptr || sampling[row].mode != 0u) ? 1u : 0u;
        if (do_sample == 0u) out[row] = ArgMaxTop2{};
    }
    __syncthreads();
    if (do_sample == 0u) return;
    float v1 = kNegInf, v2 = kNegInf;
    uint32_t t1 = kNoToken, t2 = kNoToken;
    const float* row_logits = logits + static_cast<size_t>(row) * logits_row_stride;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x)
        top2_update(row_logits[v], v, v1, t1, v2, t2);
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const float ov1 = __shfl_down(v1, off, 32);
        const uint32_t ot1 = __shfl_down(t1, off, 32);
        const float ov2 = __shfl_down(v2, off, 32);
        const uint32_t ot2 = __shfl_down(t2, off, 32);
        top2_merge(v1, t1, v2, t2, ov1, ot1, ov2, ot2);
    }
    __shared__ ArgMaxTop2 s[8];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s[wave] = ArgMaxTop2{v1, t1, v2, t2};
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float rv1 = kNegInf, rv2 = kNegInf;
        uint32_t rt1 = kNoToken, rt2 = kNoToken;
        for (uint32_t w = 0u; w < 8u; ++w)
            top2_merge(rv1, rt1, rv2, rt2, s[w].v1, s[w].t1, s[w].v2, s[w].t2);
        out[row] = ArgMaxTop2{rv1, rt1, rv2, rt2};
    }
}

__global__ void apply_token_bitmask_impl(
    float* logits, const ::shelf::runtime::DeviceSamplingParams* sampling,
    uint32_t vocab, uint32_t stride) {
    const uint32_t row = blockIdx.y;
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t* mask = sampling[row].token_bitmask;
    if (token < vocab && mask != nullptr && (mask[token >> 5] & (1u << (token & 31u))) == 0u) {
        logits[static_cast<size_t>(row) * stride + token] = -INFINITY;
    }
}

__global__ void apply_logit_bias_impl(
    float* __restrict__ logits,
    const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
    const ::shelf::runtime::LogitBiasEntry* __restrict__ entries,
    uint32_t entry_count,
    uint32_t vocab,
    uint32_t stride) {
    const uint32_t row = blockIdx.y;
    if (sampling[row].mode == 0u) return;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= entry_count) return;
    const ::shelf::runtime::LogitBiasEntry e = entries[idx];
    if (e.token_id >= vocab) return;
    float* slot = logits + static_cast<size_t>(row) * stride + e.token_id;
    if (std::isinf(e.bias) && e.bias < 0.0f) {
        *slot = -INFINITY;
    } else {
        *slot += e.bias;
    }
}

__global__ void mark_presence_tokens_impl(
    uint32_t* __restrict__ bitsets,
    const ::shelf::runtime::PresenceTokenUpdate* __restrict__ updates,
    uint32_t update_count,
    uint32_t vocab_words,
    uint32_t vocab_size) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= update_count) return;
    const uint32_t tok = updates[idx].token_id;
    if (tok >= vocab_size) return;
    const uint32_t slot = updates[idx].slot;
    atomicOr(bitsets + static_cast<size_t>(slot) * vocab_words + (tok >> 5),
             1u << (tok & 31u));
}

__global__ void apply_presence_penalty_impl(
    float* __restrict__ logits,
    const ::shelf::runtime::PresenceRow* __restrict__ sampling,
    const int32_t* __restrict__ token_ids,
    const uint32_t* __restrict__ output_rows,
    const int32_t* __restrict__ tree_row_parent,
    uint32_t vocab,
    uint32_t stride) {
    const uint32_t row = blockIdx.y;
    const float penalty = sampling[row].presence_penalty;
    const uint32_t* bitset = sampling[row].presence_bitset;
    if (penalty == 0.0f || bitset == nullptr) return;

    float* row_logits = logits + static_cast<size_t>(row) * stride;
    const uint32_t word_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t vocab_words = (vocab + 31u) >> 5;
    if (word_idx < vocab_words) {
        uint32_t word = bitset[word_idx];
        const uint32_t base_tok = word_idx << 5;
        while (word != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(word)) - 1);
            word &= (word - 1u);
            const uint32_t tok = base_tok | bit;
            if (tok < vocab) {
                row_logits[tok] -= penalty;
            }
        }
    }

    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const auto& params = sampling[row];
    if (params.presence_spec_step != 0u && token_ids != nullptr) {
        const int32_t root = static_cast<int32_t>(params.presence_row_begin);
        const int32_t last = tree_row_parent != nullptr
            ? static_cast<int32_t>(output_rows[row])
            : root + static_cast<int32_t>(params.presence_spec_step);
        for (int32_t node = last; node > root;) {
            const int32_t parent = tree_row_parent != nullptr ? tree_row_parent[node] : node - 1;
            const int32_t id = token_ids[node];
            if (id >= 0 && static_cast<uint32_t>(id) < vocab &&
                (bitset[id >> 5] & (1u << (id & 31))) == 0u) {
                int32_t ancestor = parent;
                while (ancestor > root && token_ids[ancestor] != id) {
                    ancestor = tree_row_parent != nullptr ? tree_row_parent[ancestor] : ancestor - 1;
                }
                if (ancestor <= root) row_logits[id] -= penalty;
            }
            node = parent;
        }
    }
    const uint32_t transient_n =
        params.transient_token_count < ::shelf::runtime::kMaxTransientPresenceTokens
            ? params.transient_token_count
            : ::shelf::runtime::kMaxTransientPresenceTokens;
    for (uint32_t t = 0u; t < transient_n; ++t) {
        const int32_t id = params.transient_tokens[t];
        if (id < 0 || static_cast<uint32_t>(id) >= vocab) continue;
        if ((bitset[id >> 5] & (1u << (id & 31))) != 0u) continue;
        bool dup = false;
        for (uint32_t prev = 0u; prev < t; ++prev) {
            if (params.transient_tokens[prev] == id) {
                dup = true;
                break;
            }
        }
        if (!dup) row_logits[id] -= penalty;
    }
}

__global__ void apply_ja_langmix_guard_impl(
    float* __restrict__ logits,
    const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
    const uint8_t* __restrict__ token_classes,
    uint32_t vocab_size,
    uint32_t logits_row_stride,
    float tau_hanzi,
    float delta_hanzi,
    float tau_other,
    float delta_other) {
    const uint32_t row = blockIdx.x;
    __shared__ uint32_t s_flags;
    __shared__ uint32_t s_suppress_mask;
    if (threadIdx.x == 0u) {
        s_flags = (sampling[row].mode != 0u) ? static_cast<uint32_t>(sampling[row].reserved[1]) : 0u;
    }
    __syncthreads();
    if ((s_flags & 1u) == 0u) return;

    float* row_logits = logits + static_cast<size_t>(row) * logits_row_stride;
    float top1_val = kNegInf;
    uint32_t top1_tok = kNoToken;
    float best_ja_val = kNegInf;
    float best_hanzi_val = kNegInf;
    float best_other_val = kNegInf;

    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        const float val = row_logits[v];
        argmax_update(val, v, top1_val, top1_tok);
        const uint8_t cls = token_classes[v] & 0x07u;
        if (cls == 1u) {
            if (val > best_ja_val) best_ja_val = val;
        } else if (cls == 2u) {
            if (val > best_hanzi_val) best_hanzi_val = val;
        } else if (cls == 3u || cls == 4u) {
            if (val > best_other_val) best_other_val = val;
        }
    }

    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const float ov = __shfl_down(top1_val, off, 32);
        const uint32_t ot = __shfl_down(top1_tok, off, 32);
        argmax_update(ov, ot, top1_val, top1_tok);
        const float oja = __shfl_down(best_ja_val, off, 32);
        if (oja > best_ja_val) best_ja_val = oja;
        const float ohz = __shfl_down(best_hanzi_val, off, 32);
        if (ohz > best_hanzi_val) best_hanzi_val = ohz;
        const float oot = __shfl_down(best_other_val, off, 32);
        if (oot > best_other_val) best_other_val = oot;
    }

    __shared__ float s_vals[8];
    __shared__ uint32_t s_toks[8];
    __shared__ float s_ja[8];
    __shared__ float s_hz[8];
    __shared__ float s_ot[8];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_vals[wave] = top1_val;
        s_toks[wave] = top1_tok;
        s_ja[wave] = best_ja_val;
        s_hz[wave] = best_hanzi_val;
        s_ot[wave] = best_other_val;
    }
    __syncthreads();

    if (threadIdx.x < 32u) {
        const uint32_t i = threadIdx.x;
        top1_val = i < 8u ? s_vals[i] : kNegInf;
        top1_tok = i < 8u ? s_toks[i] : kNoToken;
        best_ja_val = i < 8u ? s_ja[i] : kNegInf;
        best_hanzi_val = i < 8u ? s_hz[i] : kNegInf;
        best_other_val = i < 8u ? s_ot[i] : kNegInf;
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_down(top1_val, off, 32);
            const uint32_t ot = __shfl_down(top1_tok, off, 32);
            argmax_update(ov, ot, top1_val, top1_tok);
            const float oja = __shfl_down(best_ja_val, off, 32);
            if (oja > best_ja_val) best_ja_val = oja;
            const float ohz = __shfl_down(best_hanzi_val, off, 32);
            if (ohz > best_hanzi_val) best_hanzi_val = ohz;
            const float oot = __shfl_down(best_other_val, off, 32);
            if (oot > best_other_val) best_other_val = oot;
        }
        if (threadIdx.x == 0u) {
            uint32_t mask = 0u;
            if (top1_tok != kNoToken && std::isfinite(top1_val) && std::isfinite(best_ja_val) &&
                best_ja_val > -3.0e38f) {
                if (best_hanzi_val >= top1_val - 16.0f &&
                    best_ja_val >= top1_val - tau_hanzi && delta_hanzi > 0.0f) {
                    mask |= (1u << 2u);
                }
                if (best_other_val >= top1_val - 16.0f &&
                    best_ja_val >= top1_val - tau_other && delta_other > 0.0f) {
                    mask |= (1u << 3u) | (1u << 4u);
                }
            }
            s_suppress_mask = mask;
        }
    }
    __syncthreads();

    const uint32_t suppress_mask = s_suppress_mask;
    if (suppress_mask == 0u) return;

    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        const uint8_t cls = token_classes[v] & 0x07u;
        if ((suppress_mask & (1u << cls)) != 0u && row_logits[v] > -3.0e38f) {
            row_logits[v] -= (cls == 2u) ? delta_hanzi : delta_other;
        }
    }
}

}  // namespace

hipError_t launch_apply_token_bitmask_f32(
    float* logits, const ::shelf::runtime::DeviceSamplingParams* sampling,
    uint32_t outputs, uint32_t vocab_size, uint32_t row_stride, hipStream_t stream) {
    if (outputs == 0u) return hipSuccess;
    if (logits == nullptr || sampling == nullptr || vocab_size == 0u || row_stride < vocab_size)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(apply_token_bitmask_impl,
        dim3((vocab_size + kThreads - 1u) / kThreads, outputs), dim3(kThreads),
        0, stream, logits, sampling, vocab_size, row_stride);
    return hipGetLastError();
}

hipError_t launch_apply_logit_bias_f32(
    float* logits, const ::shelf::runtime::DeviceSamplingParams* sampling,
    const ::shelf::runtime::LogitBiasEntry* entries, uint32_t entry_count,
    uint32_t outputs, uint32_t vocab_size, uint32_t row_stride, hipStream_t stream) {
    if (outputs == 0u || entry_count == 0u) return hipSuccess;
    if (logits == nullptr || sampling == nullptr || entries == nullptr ||
        vocab_size == 0u || row_stride < vocab_size) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(apply_logit_bias_impl,
        dim3(1u + (entry_count - 1u) / kThreads, outputs), dim3(kThreads),
        0, stream, logits, sampling, entries, entry_count, vocab_size, row_stride);
    return hipGetLastError();
}

hipError_t launch_mark_presence_tokens(
    uint32_t* bitsets,
    const ::shelf::runtime::PresenceTokenUpdate* updates,
    uint32_t update_count,
    uint32_t vocab_words,
    uint32_t vocab_size,
    hipStream_t stream) {
    if (update_count == 0u) return hipSuccess;
    if (bitsets == nullptr || updates == nullptr || vocab_words == 0u || vocab_size == 0u) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(mark_presence_tokens_impl,
        dim3((update_count + kThreads - 1u) / kThreads), dim3(kThreads),
        0, stream, bitsets, updates, update_count, vocab_words, vocab_size);
    return hipGetLastError();
}

hipError_t launch_apply_presence_penalty_f32(
    const PresencePenaltyKernelArgs& args,
    hipStream_t stream) {
    if (args.outputs == 0u) return hipSuccess;
    if (args.logits == nullptr || args.sampling == nullptr ||
        (args.tree_row_parent != nullptr && args.output_rows == nullptr) ||
        args.vocab_size == 0u || args.logits_row_stride < args.vocab_size) {
        return hipErrorInvalidValue;
    }
    const uint32_t vocab_words = ::shelf::runtime::presence_bitset_words(args.vocab_size);
    hipLaunchKernelGGL(apply_presence_penalty_impl,
        dim3((vocab_words + kThreads - 1u) / kThreads, args.outputs), dim3(kThreads),
        0, stream, args.logits, args.sampling, args.token_ids, args.output_rows,
        args.tree_row_parent, args.vocab_size, args.logits_row_stride);
    return hipGetLastError();
}

hipError_t launch_apply_ja_langmix_guard_f32(
    const JaLangMixGuardKernelArgs& args,
    hipStream_t stream) {
    if (args.outputs == 0u) return hipSuccess;
    if (args.logits == nullptr || args.sampling == nullptr ||
        args.token_classes == nullptr || args.vocab_size == 0u ||
        args.logits_row_stride < args.vocab_size) {
        return hipErrorInvalidValue;
    }
    apply_ja_langmix_guard_impl<<<args.outputs, kThreads, 0, stream>>>(
        args.logits, args.sampling, args.token_classes, args.vocab_size,
        args.logits_row_stride, args.tau_hanzi, args.delta_hanzi,
        args.tau_other, args.delta_other);
    return hipGetLastError();
}

hipError_t launch_argmax_f32_top2(
    const float* logits,
    const ::shelf::runtime::DeviceSamplingParams* sampling,
    ArgMaxTop2* out,
    uint32_t outputs,
    uint32_t vocab_size,
    uint32_t logits_row_stride,
    hipStream_t stream) {
    if (outputs == 0u) return hipSuccess;
    if (vocab_size == 0u) return hipErrorInvalidValue;
    if (logits == nullptr || out == nullptr) return hipErrorInvalidValue;
    argmax_top2_impl<<<outputs, kThreads, 0, stream>>>(
        logits, sampling, out, vocab_size, logits_row_stride);
    return hipGetLastError();
}

hipError_t launch_argmax_f32_single(const ArgmaxF32Args& args,
                                            hipStream_t stream) {
    if (args.outputs == 0u) return hipSuccess;
    if (args.vocab_size == 0u) return hipErrorInvalidValue;
    if (args.logits == nullptr || args.sampling == nullptr ||
        args.sampled_tokens == nullptr)
        return hipErrorInvalidValue;
    argmax_single_impl<<<args.outputs, kThreads, 0, stream>>>(
        args.logits, args.sampling, args.sampled_tokens, args.vocab_size,
        args.logits_row_stride);
    return hipGetLastError();
}

hipError_t launch_argmax_f32_partitioned(
    const ArgmaxF32Args& args, ArgMaxPair* partials, uint32_t partial_capacity,
    uint32_t partitions, hipStream_t stream) {
    if (args.outputs == 0u) return hipSuccess;
    if (args.vocab_size == 0u || partitions == 0u) return hipErrorInvalidValue;
    if (args.logits == nullptr || args.sampling == nullptr ||
        args.sampled_tokens == nullptr || partials == nullptr)
        return hipErrorInvalidValue;
    if (static_cast<uint64_t>(args.outputs) * partitions > partial_capacity)
        return hipErrorInvalidValue;
    const uint32_t stage1_grid = args.outputs * partitions;
    argmax_stage1_impl<<<stage1_grid, kThreads, 0, stream>>>(
        args.logits, args.sampling, partials, args.vocab_size, partitions,
        args.logits_row_stride);
    argmax_stage2_impl<<<args.outputs, kThreads, 0, stream>>>(
        args.sampling, args.sampled_tokens, partials, partitions);
    return hipGetLastError();
}

}  // namespace shelf::kernel
