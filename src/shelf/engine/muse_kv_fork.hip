#include "compute_session_impl.h"

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/components/sampling/muse_reasoning_guard.h>
#include <shelf/components/spec/speculative_budget.h>
#include <shelf/engine/muse_kv_fork.h>
#include <shelf/models/muse_glimmer/kernels/nope_crystal_spike.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/runtime/dflash2/dflash2_adaptive_state.h>
#include <shelf/runtime/dflash2/dflash2_session_pool.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/spec/online_ngram.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_set>
#include <vector>

namespace shelf::engine {
namespace {

constexpr uint32_t kKvForkTopK = 8u;
constexpr uint32_t kKvForkMaxJudgeIds = 16u;
constexpr uint32_t kKvForkScratchMaxBranches = 8u;

struct TopKOut {
    float vals[kKvForkTopK];
    int32_t ids[kKvForkTopK];
};

struct JudgeRowOut {
    float yes_logits[kKvForkMaxJudgeIds];
    float no_logits[kKvForkMaxJudgeIds];
};

__device__ __forceinline__ float load_logit_val(const float* p, uint32_t idx) noexcept {
    return p[idx];
}

__device__ __forceinline__ float load_logit_val(const bf16_t* p, uint32_t idx) noexcept {
    return __bfloat162float(__ushort_as_bfloat16(p[idx].data));
}

template <typename T>
__global__ __launch_bounds__(256u)
void kv_fork_extract_topk_kernel(
    const T* logits,
    uint32_t vocab_size,
    TopKOut* out) {
    const uint32_t tid = threadIdx.x;
    float lv[kKvForkTopK];
    int32_t li[kKvForkTopK];
    #pragma unroll
    for (uint32_t k = 0u; k < kKvForkTopK; ++k) {
        lv[k] = -FLT_MAX;
        li[k] = -1;
    }

    for (uint32_t i = tid; i < vocab_size; i += 256u) {
        const float v = load_logit_val(logits, i);
        if (v > lv[kKvForkTopK - 1u]) {
            uint32_t pos = kKvForkTopK - 1u;
            while (pos > 0u && v > lv[pos - 1u]) {
                lv[pos] = lv[pos - 1u];
                li[pos] = li[pos - 1u];
                --pos;
            }
            lv[pos] = v;
            li[pos] = static_cast<int32_t>(i);
        }
    }

    __shared__ float s_vals[256u][kKvForkTopK];
    __shared__ int32_t s_ids[256u][kKvForkTopK];
    #pragma unroll
    for (uint32_t k = 0u; k < kKvForkTopK; ++k) {
        s_vals[tid][k] = lv[k];
        s_ids[tid][k] = li[k];
    }
    __syncthreads();

    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float mv[kKvForkTopK];
            int32_t mi[kKvForkTopK];
            uint32_t a = 0u;
            uint32_t b = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < kKvForkTopK; ++k) {
                const float va = s_vals[tid][a];
                const float vb = s_vals[tid + stride][b];
                if (va >= vb) {
                    mv[k] = va;
                    mi[k] = s_ids[tid][a];
                    ++a;
                } else {
                    mv[k] = vb;
                    mi[k] = s_ids[tid + stride][b];
                    ++b;
                }
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kKvForkTopK; ++k) {
                s_vals[tid][k] = mv[k];
                s_ids[tid][k] = mi[k];
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t k = 0u; k < kKvForkTopK; ++k) {
            out->vals[k] = s_vals[0][k];
            out->ids[k] = s_ids[0][k];
        }
    }
}

template <typename T>
__global__ __launch_bounds__(32u)
void kv_fork_gather_judge_logits_kernel(
    const T* logits,
    uint32_t row_stride,
    uint32_t vocab_size,
    uint32_t num_rows,
    const int32_t* yes_ids,
    uint32_t yes_count,
    const int32_t* no_ids,
    uint32_t no_count,
    JudgeRowOut* out_rows) {
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    if (row >= num_rows) return;
    const T* row_ptr = logits + static_cast<std::size_t>(row) * row_stride;
    if (t < yes_count && t < kKvForkMaxJudgeIds) {
        const int32_t id = yes_ids[t];
        out_rows[row].yes_logits[t] =
            (id >= 0 && static_cast<uint32_t>(id) < vocab_size)
                ? load_logit_val(row_ptr, static_cast<uint32_t>(id))
                : -1e9f;
    }
    if (t < no_count && t < kKvForkMaxJudgeIds) {
        const int32_t id = no_ids[t];
        out_rows[row].no_logits[t] =
            (id >= 0 && static_cast<uint32_t>(id) < vocab_size)
                ? load_logit_val(row_ptr, static_cast<uint32_t>(id))
                : -1e9f;
    }
}

float logsumexp_span(const float* vals, uint32_t count) noexcept {
    if (count == 0u) return -1e9f;
    float m = -FLT_MAX;
    for (uint32_t i = 0u; i < count; ++i) {
        if (vals[i] > m) m = vals[i];
    }
    if (m <= -1e8f) return -1e9f;
    float s = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        s += std::exp(vals[i] - m);
    }
    return m + std::log(std::max(s, 1e-12f));
}

bool is_stop_token(int32_t tok, const std::vector<int32_t>& stops) noexcept {
    for (int32_t s : stops) {
        if (s == tok) return true;
    }
    return tok == runtime::kMuseTokEot;
}

bool check_branch_repeat_kill(
    const std::vector<int32_t>& gen,
    uint32_t ngram,
    uint32_t hits_threshold,
    float max_unique_4gram_ratio,
    uint32_t& streak) noexcept {
    return muse_kv_fork_check_repeat_kill(
        gen, ngram, hits_threshold, max_unique_4gram_ratio, streak);
}

std::vector<int32_t> extract_user_channel_tokens(const std::vector<int32_t>& gen) {
    std::vector<int32_t> last_body;
    const std::size_t n = gen.size();
    std::size_t i = 0u;
    while (i + 2u < n) {
        if (gen[i] == runtime::kMuseTokSpaceTo &&
            gen[i + 1u] == runtime::kMuseTokEqUser &&
            gen[i + 2u] == runtime::kMuseTokMessage) {
            std::size_t j = i + 3u;
            while (j < n && gen[j] != runtime::kMuseTokEom && gen[j] != runtime::kMuseTokEot) {
                ++j;
            }
            last_body.assign(gen.begin() + static_cast<std::ptrdiff_t>(i + 3u),
                             gen.begin() + static_cast<std::ptrdiff_t>(j));
            i = j + 1u;
            continue;
        }
        ++i;
    }
    return last_body;
}

uint32_t count_self_channel_tokens(const std::vector<int32_t>& gen) noexcept {
    uint32_t total = 0u;
    const std::size_t n = gen.size();
    std::size_t i = 0u;
    while (i + 2u < n) {
        if (gen[i] == runtime::kMuseTokSpaceTo &&
            gen[i + 1u] == runtime::kMuseTokEqSelf &&
            gen[i + 2u] == runtime::kMuseTokMessage) {
            std::size_t j = i + 3u;
            while (j < n && gen[j] != runtime::kMuseTokEom && gen[j] != runtime::kMuseTokEot) {
                ++j;
            }
            total += static_cast<uint32_t>(j - (i + 3u));
            i = j + 1u;
            continue;
        }
        ++i;
    }
    return total;
}

struct ForkBranch {
    std::optional<state::PagedSequenceState> seq;
    runtime::MuseReasoningGuardRequestState guard{};
    std::vector<int32_t> generated;
    int32_t pending_token = -1;
    int32_t fork_token = -1;
    float fork_token_logit = 0.0f;
    uint32_t steps_since_fork = 0u;
    uint32_t repeat_streak = 0u;
    bool active = false;
    bool finished = false;
    bool killed = false;
    bool truncated = false;
    std::string finish_reason;
    float judge_score = 0.0f;
    float judge_logit_no = 0.0f;
    float judge_logit_yes = 0.0f;
    bool judged = false;
};

Result<state::PagedSequenceState> fork_sequence_cow_swa(
    const state::PagedSequenceState& src,
    state::SequenceSlotPool& slot_pool,
    state::StatePoolSet& state_pools,
    state::PagedKVPool& kv_pool,
    uint32_t max_seq_len,
    uint32_t shared_prefix_limit_tokens,
    hipStream_t stream) {
    auto dst_res = state::create_paged_sequence_state(
        slot_pool, state_pools, kv_pool, max_seq_len, stream);
    if (!dst_res.ok()) return dst_res.status();
    state::PagedSequenceState dst = dst_res.release();

    const uint32_t page_tokens = kv_pool.page_tokens();
    const uint32_t full_pages = src.position / page_tokens;
    const uint32_t rem = src.position % page_tokens;
    const uint32_t needed_pages = full_pages + (rem > 0u ? 1u : 0u);
    if (needed_pages > src.block_table.size()) {
        (void)state::release_paged_sequence_state(dst, stream);
        return Status::invalid_state("kv_fork: source block table shorter than position", __FILE__, __LINE__);
    }

    const uint32_t max_shared_pages = shared_prefix_limit_tokens / page_tokens;
    const uint32_t shared_pages = std::min(full_pages, max_shared_pages);

    std::vector<state::PageId> dst_pages;
    std::vector<uint8_t> owned_flags;
    std::vector<std::pair<state::PageId, state::PageId>> copy_pairs;
    dst_pages.reserve(needed_pages);
    owned_flags.reserve(needed_pages);

    for (uint32_t i = 0u; i < shared_pages; ++i) {
        dst_pages.push_back(src.block_table[i]);
        owned_flags.push_back(0u);
    }

    std::vector<state::PageId> allocated_owned;
    for (uint32_t i = shared_pages; i < needed_pages; ++i) {
        auto alloc_res = kv_pool.allocate();
        if (!alloc_res.ok()) {
            (void)kv_pool.release_many(allocated_owned);
            (void)state::release_paged_sequence_state(dst, stream);
            return alloc_res.status();
        }
        const state::PageId p = alloc_res.value();
        allocated_owned.push_back(p);
        dst_pages.push_back(p);
        owned_flags.push_back(1u);
        copy_pairs.emplace_back(p, src.block_table[i]);
    }

    Status st = dst.append_pages(dst_pages, owned_flags, stream);
    if (!st.ok()) {
        (void)kv_pool.release_many(allocated_owned);
        (void)state::release_paged_sequence_state(dst, stream);
        return st;
    }

    for (const auto& [dst_p, src_p] : copy_pairs) {
        st = kv_pool.copy_page_from(dst_p, kv_pool, src_p, stream);
        if (!st.ok()) {
            (void)state::release_paged_sequence_state(dst, stream);
            return st;
        }
    }

    dst.position = src.position;
    st = state_pools.copy_all_slots(dst.slot, state_pools, src.slot, stream);
    if (!st.ok()) {
        (void)state::release_paged_sequence_state(dst, stream);
        return st;
    }

    return dst;
}

}

Status ensure_muse_kv_fork_scratch(MuseKvForkScratch& scratch, int device) noexcept {
    if (scratch.initialized && scratch.device == device &&
        scratch.max_branches >= kKvForkScratchMaxBranches) {
        return Status::make_ok();
    }
    if (scratch.initialized) {
        const Status st = shutdown_muse_kv_fork_scratch(scratch);
        if (!st.ok()) return st;
    }
    auto dev_scope = gpu::ScopedDevice::create(device);
    if (!dev_scope.ok()) return dev_scope.status();

    const hipError_t e1 = hipMalloc(&scratch.d_topk, sizeof(TopKOut));
    const hipError_t e2 = (e1 == hipSuccess)
        ? hipMalloc(&scratch.d_yes_ids, kKvForkMaxJudgeIds * sizeof(int32_t))
        : e1;
    const hipError_t e3 = (e2 == hipSuccess)
        ? hipMalloc(&scratch.d_no_ids, kKvForkMaxJudgeIds * sizeof(int32_t))
        : e2;
    const hipError_t e4 = (e3 == hipSuccess)
        ? hipMalloc(&scratch.d_judge_out, kKvForkScratchMaxBranches * sizeof(JudgeRowOut))
        : e3;
    const hipError_t e5 = (e4 == hipSuccess)
        ? hipHostMalloc(&scratch.h_topk_pinned, sizeof(TopKOut), hipHostMallocDefault)
        : e4;
    const hipError_t e6 = (e5 == hipSuccess)
        ? hipHostMalloc(reinterpret_cast<void**>(&scratch.h_yes_ids_pinned),
                        kKvForkMaxJudgeIds * sizeof(int32_t), hipHostMallocDefault)
        : e5;
    const hipError_t e7 = (e6 == hipSuccess)
        ? hipHostMalloc(reinterpret_cast<void**>(&scratch.h_no_ids_pinned),
                        kKvForkMaxJudgeIds * sizeof(int32_t), hipHostMallocDefault)
        : e6;
    const hipError_t e8 = (e7 == hipSuccess)
        ? hipHostMalloc(&scratch.h_judge_out_pinned,
                        kKvForkScratchMaxBranches * sizeof(JudgeRowOut), hipHostMallocDefault)
        : e7;
    const hipError_t e9 = (e8 == hipSuccess)
        ? hipHostMalloc(reinterpret_cast<void**>(&scratch.h_sampled_pinned),
                        kKvForkScratchMaxBranches * sizeof(int32_t), hipHostMallocDefault)
        : e8;
    if (e9 != hipSuccess) {
        scratch.device = device;
        (void)shutdown_muse_kv_fork_scratch(scratch);
        return Status::hip_error("kv_fork scratch alloc", hipGetErrorString(e9), __FILE__, __LINE__);
    }
    scratch.device = device;
    scratch.max_branches = kKvForkScratchMaxBranches;
    scratch.initialized = true;
    return Status::make_ok();
}

Status shutdown_muse_kv_fork_scratch(MuseKvForkScratch& scratch) noexcept {
    Status first_error = Status::make_ok();
    auto note = [&](hipError_t err, const char* tag) noexcept {
        if (err != hipSuccess && first_error.ok()) {
            first_error = Status::hip_error(tag, hipGetErrorString(err), __FILE__, __LINE__);
        }
    };
    std::optional<gpu::ScopedDevice> dev_scope;
    if (scratch.device >= 0) {
        auto sc = gpu::ScopedDevice::create(scratch.device);
        if (sc.ok()) {
            dev_scope.emplace(sc.release());
        } else if (first_error.ok()) {
            first_error = sc.status();
        }
    }
    if (scratch.d_topk != nullptr) {
        note(hipFree(scratch.d_topk), "kv_fork hipFree d_topk");
        scratch.d_topk = nullptr;
    }
    if (scratch.d_yes_ids != nullptr) {
        note(hipFree(scratch.d_yes_ids), "kv_fork hipFree d_yes_ids");
        scratch.d_yes_ids = nullptr;
    }
    if (scratch.d_no_ids != nullptr) {
        note(hipFree(scratch.d_no_ids), "kv_fork hipFree d_no_ids");
        scratch.d_no_ids = nullptr;
    }
    if (scratch.d_judge_out != nullptr) {
        note(hipFree(scratch.d_judge_out), "kv_fork hipFree d_judge_out");
        scratch.d_judge_out = nullptr;
    }
    if (scratch.h_topk_pinned != nullptr) {
        note(hipHostFree(scratch.h_topk_pinned), "kv_fork hipHostFree h_topk_pinned");
        scratch.h_topk_pinned = nullptr;
    }
    if (scratch.h_yes_ids_pinned != nullptr) {
        note(hipHostFree(scratch.h_yes_ids_pinned), "kv_fork hipHostFree h_yes_ids_pinned");
        scratch.h_yes_ids_pinned = nullptr;
    }
    if (scratch.h_no_ids_pinned != nullptr) {
        note(hipHostFree(scratch.h_no_ids_pinned), "kv_fork hipHostFree h_no_ids_pinned");
        scratch.h_no_ids_pinned = nullptr;
    }
    if (scratch.h_judge_out_pinned != nullptr) {
        note(hipHostFree(scratch.h_judge_out_pinned), "kv_fork hipHostFree h_judge_out_pinned");
        scratch.h_judge_out_pinned = nullptr;
    }
    if (scratch.h_sampled_pinned != nullptr) {
        note(hipHostFree(scratch.h_sampled_pinned), "kv_fork hipHostFree h_sampled_pinned");
        scratch.h_sampled_pinned = nullptr;
    }
    scratch.device = -1;
    scratch.max_branches = 0u;
    scratch.initialized = false;
    return first_error;
}

Result<MuseKvForkResult> ComputeSession::run_muse_kv_fork(const MuseKvForkRequest& req) {
    if (!impl_ || impl_->shutdown_) {
        return Status::invalid_state("compute session is shut down", __FILE__, __LINE__);
    }
    runtime::TpCoordinator* tp = impl_->tp_coordinator_;
    const uint32_t tp_size = (tp != nullptr) ? static_cast<uint32_t>(tp->tp_size()) : 1u;
    if (tp_size > 2u) {
        return Status::unsupported("muse kv_fork supports TP=1 or TP=2", __FILE__, __LINE__);
    }
    if (req.input_ids.empty()) {
        return Status::invalid_argument("muse kv_fork: empty input_ids", __FILE__, __LINE__);
    }

    std::optional<gpu::ScopedDevice> dev_scope;
    if (tp != nullptr) {
        auto sc = gpu::ScopedDevice::create(tp->tp_rank_device(0u));
        if (!sc.ok()) return sc.status();
        dev_scope.emplace(sc.release());
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto& executor = impl_->executor();
    auto& kv_pool = impl_->kv_pool();
    auto& slot_pool = impl_->slot_pool();
    hipStream_t stream = impl_->stream();

    auto run_batch = [&](const scheduling::ScheduledBatch& sb) -> Result<runtime::BatchExecutionOutput> {
        if (tp != nullptr) {
            return tp->on_execute(sb);
        }
        runtime::ExecuteBatchOptions opts{};
        return runtime::execute_batch(executor, sb, stream, opts);
    };

    auto pause_resident = [&]() noexcept {
        if (tp != nullptr) {
            (void)tp->release_resident_decode();
        } else {
            (void)executor.release_resident_decode();
        }
    };

    auto release_branch_seq = [&](ForkBranch& b) noexcept {
        if (!b.seq.has_value() || !b.seq->is_allocated()) {
            b.seq.reset();
            return;
        }
        if (tp != nullptr && tp->has_sequence_registration(*b.seq)) {
            (void)tp->on_sequence_released(*b.seq);
        }
        (void)state::release_paged_sequence_state(*b.seq, stream);
        b.seq.reset();
    };

    const uint32_t max_seq_len = impl_->config_.max_seq_len;
    const uint32_t prompt_len = static_cast<uint32_t>(req.input_ids.size());
    if (prompt_len >= max_seq_len) {
        return Status::invalid_argument("muse kv_fork: prompt exceeds max_seq_len", __FILE__, __LINE__);
    }
    const uint32_t max_new = std::min<uint32_t>(
        std::max<uint32_t>(1u, req.max_new_tokens),
        max_seq_len - prompt_len);

    const uint32_t max_slots = std::max<uint32_t>(1u, executor.config.max_scheduled_requests);
    const uint32_t target_branches = req.config.asymmetric_crystal
        ? std::min<uint32_t>(2u, max_slots)
        : std::clamp<uint32_t>(req.config.max_branches, 1u, std::min<uint32_t>(8u, max_slots));

    std::unordered_set<int32_t> boundary_set(
        req.structural_boundary_ids.begin(), req.structural_boundary_ids.end());

    const int scratch_dev = (tp != nullptr)
        ? tp->tp_rank_device(0u)
        : (impl_->config_.devices.empty() ? 0 : impl_->config_.devices.front());
    if (!impl_->kv_fork_scratch_.initialized || impl_->kv_fork_scratch_.device != scratch_dev) {
        pause_resident();
        const Status sc_st = ensure_muse_kv_fork_scratch(impl_->kv_fork_scratch_, scratch_dev);
        if (!sc_st.ok()) return sc_st;
    }
    auto& scratch = impl_->kv_fork_scratch_;
    TopKOut* d_topk = static_cast<TopKOut*>(scratch.d_topk);
    int32_t* d_yes_ids = scratch.d_yes_ids;
    int32_t* d_no_ids = scratch.d_no_ids;
    JudgeRowOut* d_judge_out = static_cast<JudgeRowOut*>(scratch.d_judge_out);
    TopKOut* h_topk_pinned = static_cast<TopKOut*>(scratch.h_topk_pinned);
    int32_t* h_yes_ids_pinned = scratch.h_yes_ids_pinned;
    int32_t* h_no_ids_pinned = scratch.h_no_ids_pinned;
    JudgeRowOut* h_judge_out_pinned = static_cast<JudgeRowOut*>(scratch.h_judge_out_pinned);
    int32_t* h_sampled_pinned = scratch.h_sampled_pinned;
    std::vector<ForkBranch> branches;
    bool crystal_session_started = false;

    struct PostForkDFlashBranch {
        bool initialized = false;
        bool synced = false;
        uint32_t session_idx = UINT32_MAX;
        runtime::DFlash2SpecDecoder decoder{};
        runtime::DFlash2AdaptiveController controller{15u};
        runtime::OnlineNgramMatcher ngram{};
    };
    std::vector<PostForkDFlashBranch> pf_dflash;
    bool pf_dflash_setup_attempted = false;

    auto release_post_fork_dflash_branch = [&](PostForkDFlashBranch& pfb) noexcept {
        if (!pfb.initialized) return;
        (void)runtime::dflash2_spec_decoder_shutdown(pfb.decoder);
        if (req.dflash2.sessions != nullptr && pfb.session_idx != UINT32_MAX) {
            (void)req.dflash2.sessions->release(pfb.session_idx);
        }
        pfb.session_idx = UINT32_MAX;
        pfb.initialized = false;
        pfb.synced = false;
    };

    auto release_all_post_fork_dflash = [&]() noexcept {
        for (auto& pfb : pf_dflash) {
            release_post_fork_dflash_branch(pfb);
        }
        pf_dflash.clear();
    };

    auto cleanup = [&]() noexcept {
        pause_resident();
        release_all_post_fork_dflash();
        if (crystal_session_started) {
            muse_glimmer::muse_nope_crystal_end_session();
            crystal_session_started = false;
        }
        for (std::size_t idx = branches.size(); idx > 0u; --idx) {
            auto& b = branches[idx - 1u];
            b.guard.release_buffers();
            release_branch_seq(b);
        }
        (void)hipStreamSynchronize(stream);
    };

    auto extract_topk = [&](const gpu::Tensor& logits_tensor, TopKOut& out_host) -> Status {
        if (logits_tensor.ndim() < 2u || logits_tensor.dim(0) < 1u) {
            return Status::invalid_state("kv_fork: missing logits tensor", __FILE__, __LINE__);
        }
        const uint32_t vocab = static_cast<uint32_t>(logits_tensor.dim(1));
        const std::size_t elem_bytes = logits_tensor.element_size();
        if (elem_bytes == sizeof(float)) {
            hipLaunchKernelGGL(
                kv_fork_extract_topk_kernel<float>,
                dim3(1u), dim3(256u), 0, stream,
                logits_tensor.data<float>(), vocab, d_topk);
        } else if (elem_bytes == sizeof(bf16_t)) {
            hipLaunchKernelGGL(
                kv_fork_extract_topk_kernel<bf16_t>,
                dim3(1u), dim3(256u), 0, stream,
                logits_tensor.data<bf16_t>(), vocab, d_topk);
        } else {
            return Status::unsupported("kv_fork: unsupported logits element size", __FILE__, __LINE__);
        }
        if (hipMemcpyAsync(h_topk_pinned, d_topk, sizeof(TopKOut), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return Status::hip_error("kv_fork D2H topk", "failed", __FILE__, __LINE__);
        }
        out_host = *h_topk_pinned;
        return Status::make_ok();
    };

    branches.resize(1u);
    auto seq0_res = state::create_paged_sequence_state(
        slot_pool, executor.state_pools, kv_pool, max_seq_len, stream);
    if (!seq0_res.ok()) {
        cleanup();
        return seq0_res.status();
    }
    branches[0].seq.emplace(seq0_res.release());
    branches[0].active = true;
    if (tp != nullptr) {
        Status mst = tp->on_sequence_created(*branches[0].seq);
        if (!mst.ok()) {
            cleanup();
            return mst;
        }
    }

    runtime::MuseReasoningGuardConfig gcfg = runtime::muse_reasoning_guard_config();
    gcfg.stop_to_answer_enabled = true;
    gcfg.stop_min_answer_reserve = req.config.stop_answer_reserve;
    gcfg.rollback_enabled = false;
    const bool has_tools = runtime::detect_muse_prompt_has_tools(req.input_ids);
    branches[0].guard.reset_for_prompt(req.input_ids, max_new, has_tools, gcfg);

    const std::vector<int32_t>& stop_tokens = executor.config.stop_tokens;
    const uint32_t prefill_chunk = std::max<uint32_t>(
        1u, std::min<uint32_t>(executor.config.max_batch_rows, 2048u));

    auto resolve_branch_sampling = [&](uint32_t branch_idx, bool in_thinking, uint32_t steps_since_fork) -> scheduling::SamplingConfig {
        scheduling::SamplingConfig s{};
        float temp = std::max(0.0f, req.config.temperature);
        if (!in_thinking && req.config.post_thinking_temperature >= 0.0f) {
            temp = req.config.post_thinking_temperature;
        }
        if (!req.config.asymmetric_crystal && branch_idx > 0u && temp == 0.0f) {
            if (req.config.think_temp_ladder) {
                if (in_thinking && !req.config.branch_think_temps.empty()) {
                    const std::size_t ti = std::min<std::size_t>(
                        branch_idx, req.config.branch_think_temps.size() - 1u);
                    temp = std::max(0.0f, req.config.branch_think_temps[ti]);
                }
            } else if (steps_since_fork < req.config.diverge_steps &&
                       req.config.diverge_temp > 0.0f) {
                temp = req.config.diverge_temp;
            }
        }
        const bool stoch = temp > 0.0f;
        s.temperature = temp;
        if (stoch) {
            const bool legacy_diverge =
                !req.config.asymmetric_crystal && req.config.temperature <= 0.0f;
            s.top_p = legacy_diverge ? 0.95f : std::clamp(req.config.top_p, 1e-4f, 1.0f);
            s.top_k = (req.config.top_k > 0u) ? req.config.top_k : (legacy_diverge ? 40u : 0u);
        } else {
            s.top_p = 1.0f;
            s.top_k = 1u;
        }
        const uint64_t seed_off =
            (req.config.asymmetric_crystal && req.config.crystal_same_seed)
                ? 0ull
                : static_cast<uint64_t>(branch_idx) * 997ull;
        s.seed = req.config.seed + seed_off;
        return s;
    };

    MuseKvForkResult result{};
    runtime::PrefixCache* prefix_cache =
        impl_->prefix_cache_.has_value() ? &(*impl_->prefix_cache_) : nullptr;
    const uint32_t page_tokens = std::max<uint32_t>(1u, impl_->config_.page_tokens);
    std::vector<uint32_t> prefix_u32;
    if (prefix_cache != nullptr) {
        prefix_u32.resize(prompt_len);
        for (uint32_t i = 0u; i < prompt_len; ++i) {
            prefix_u32[i] = static_cast<uint32_t>(req.input_ids[i]);
        }
    }
    const uint32_t tail_position =
        (prefix_cache != nullptr && prompt_len > page_tokens)
            ? ((prompt_len - 1u) / page_tokens) * page_tokens
            : 0u;
    const uint32_t save_interval =
        (prefix_cache != nullptr) ? prefix_cache->save_interval() : 0u;

    const uint32_t gear_down_step =
        (req.config.crystal_fork_step > req.config.crystal_w_obs)
            ? (req.config.crystal_fork_step - req.config.crystal_w_obs)
            : 0u;
    const bool use_dflash_phase0 =
        req.config.asymmetric_crystal &&
        req.config.use_dflash2 &&
        req.dflash2.executor != nullptr &&
        req.dflash2.sessions != nullptr &&
        req.dflash2.step_workspace != nullptr &&
        gear_down_step > 32u &&
        max_new > 32u;

    if (use_dflash_phase0) {
        const auto td0 = std::chrono::steady_clock::now();
        auto sess_res = req.dflash2.sessions->acquire();
        if (!sess_res.ok()) {
            cleanup();
            return sess_res.status();
        }
        const uint32_t dflash_sess_idx = sess_res.value();
        runtime::DFlash2SessionSlot& dslot = req.dflash2.sessions->slot(dflash_sess_idx);

        uint32_t restored_tokens = 0u;
        if (prefix_cache != nullptr && prompt_len > 1u) {
            const runtime::PrefixHit hit = prefix_cache->lookup(prefix_u32, prompt_len - 1u);
            const bool ring_ready = hit.ring_covers_state();
            if (hit.hit() && ring_ready && hit.state_position > 0u &&
                hit.state_position < prompt_len) {
                pause_resident();
                runtime::SpecRingOut ring_out{};
                runtime::SpecRingOut* ring_out_ptr = nullptr;
                if (dslot.context.initialized) {
                    ring_out.k = dslot.context.k_ring.data<bf16_t>();
                    ring_out.v = dslot.context.v_ring.data<bf16_t>();
                    ring_out_ptr = &ring_out;
                }
                const auto restore_st = prefix_cache->try_restore(
                    hit.entry_id, *branches[0].seq, stream, ring_out_ptr);
                if (restore_st.ok() && restore_st.value()) {
                    if (ring_out_ptr != nullptr && dslot.context.initialized) {
                        dslot.context.length = ring_out.length;
                        dslot.context.next_position = ring_out.next_position;
                    }
                    restored_tokens = hit.state_position;
                    if (tp != nullptr) {
                        Status mst = tp->on_sequence_restored(*branches[0].seq);
                        if (!mst.ok()) {
                            (void)req.dflash2.sessions->release(dflash_sess_idx);
                            cleanup();
                            return mst;
                        }
                    }
                }
            }
        }
        result.restored_tokens = restored_tokens;

        runtime::DFlash2SpecDecoderConfig dcfg{};
        const uint32_t single_verify_budget = runtime::effective_dflash2_verify_budget(
            executor.verify_batch_row_budget(), executor.config.max_batch_rows,
            req.dflash2.spec_verify_budget);
        const uint32_t draft_cap = runtime::DFlash2AdaptiveController::verify_budget_draft_cap(
            1u, single_verify_budget);
        dcfg.num_drafts = std::min<uint32_t>(
            std::max<uint32_t>(1u, req.dflash2.num_drafts),
            std::max<uint32_t>(1u, draft_cap));
        dcfg.copy_drafts = std::min<uint32_t>(impl_->config_.hybrid_copy_drafts(), draft_cap);
        dcfg.tree = false;
        dcfg.adaptive_tree = false;
        dcfg.sampled_ids_only =
            impl_->config_.sampled_ids_only && !impl_->config_.require_exact_logits;
        dcfg.eos_tokens = stop_tokens;
        dcfg.host_token_ids = impl_->config_.dflash2_host_token_ids;

        auto dec_res = runtime::create_dflash2_spec_decoder(
            executor, *req.dflash2.executor, dslot.context, *branches[0].seq,
            impl_->gdn_pool(), impl_->arena(), dcfg, stream, req.dflash2.rank_bindings, tp,
            req.dflash2.step_workspace);
        if (!dec_res.ok()) {
            (void)req.dflash2.sessions->release(dflash_sess_idx);
            cleanup();
            return dec_res.status();
        }
        runtime::DFlash2SpecDecoder decoder = dec_res.release();
        auto release_dflash = [&]() noexcept {
            (void)runtime::dflash2_spec_decoder_shutdown(decoder);
            (void)req.dflash2.sessions->release(dflash_sess_idx);
        };

        runtime::dflash2_spec_decoder_set_sampling(
            decoder, resolve_branch_sampling(0u, branches[0].guard.in_thinking, 0u));

        uint32_t last_saved_pos = restored_tokens;
        std::function<void(uint32_t)> on_chunk_complete;
        if (prefix_cache != nullptr) {
            on_chunk_complete = [&](uint32_t offset) {
                if (offset <= restored_tokens || offset > prompt_len ||
                    offset != branches[0].seq->position ||
                    (offset % page_tokens) != 0u) {
                    return;
                }
                const bool at_tail = (tail_position != 0u && offset == tail_position);
                const bool at_end = (offset == prompt_len);
                const bool periodic = (save_interval != 0u && offset >= last_saved_pos + save_interval);
                if (!at_tail && !at_end && !periodic) {
                    return;
                }
                runtime::SpecRingRef ring{};
                const runtime::SpecRingRef* ring_ptr = nullptr;
                if (dslot.context.initialized) {
                    ring.k = dslot.context.k_ring.data<bf16_t>();
                    ring.v = dslot.context.v_ring.data<bf16_t>();
                    ring.length = dslot.context.length;
                    ring.next_position = dslot.context.next_position;
                    ring_ptr = &ring;
                }
                std::vector<uint32_t> saved_tokens(
                    prefix_u32.begin(),
                    prefix_u32.begin() + static_cast<std::ptrdiff_t>(offset));
                pause_resident();
                const Status sst = prefix_cache->save_input_boundary(
                    *branches[0].seq, saved_tokens, offset, stream, ring_ptr);
                if (sst.ok()) {
                    last_saved_pos = std::max(last_saved_pos, offset);
                }
            };
        }

        auto pref_res = runtime::dflash2_spec_prefill(
            decoder, req.input_ids.data(), prompt_len, restored_tokens, 0u,
            on_chunk_complete, 0u, tail_position);
        if (!pref_res.ok()) {
            release_dflash();
            cleanup();
            return pref_res.status();
        }

        int32_t pending = pref_res.value().pending_token;
        const bool pre_in_thinking = branches[0].guard.in_thinking;
        branches[0].generated.push_back(pending);
        branches[0].pending_token = pending;
        branches[0].guard.ingest_token(pending, 1u, runtime::kMuseSidecarActionContinue);
        if (branches[0].guard.in_thinking != pre_in_thinking) {
            runtime::dflash2_spec_decoder_set_sampling(
                decoder, resolve_branch_sampling(0u, branches[0].guard.in_thinking, 0u));
        }

        runtime::OnlineNgramMatcher ngram(impl_->config_.ngram);
        if (impl_->config_.ngram.enabled) {
            ngram.ingest_span(req.input_ids);
            ngram.ingest_timed(pending);
        }

        runtime::DFlash2AdaptiveController controller(dcfg.num_drafts);
        if (executor.config.custom_decode.dflash2_adaptive_profile != nullptr) {
            controller.set_cost_profile(*executor.config.custom_decode.dflash2_adaptive_profile);
        }

        const uint32_t eff_reserve = std::min<uint32_t>(
            gcfg.stop_min_answer_reserve, std::max<uint32_t>(32u, max_new / 4u));
        const uint32_t stop_at = (max_new > eff_reserve) ? (max_new - eff_reserve) : 0u;

        bool dflash_finished = is_stop_token(pending, stop_tokens);
        if (dflash_finished) {
            branches[0].active = false;
            branches[0].finished = true;
            branches[0].finish_reason = "stop";
        } else if (max_new <= 1u) {
            branches[0].active = false;
            branches[0].finished = true;
            branches[0].truncated = true;
            branches[0].finish_reason = "length";
            dflash_finished = true;
        }

        while (!dflash_finished && branches[0].generated.size() < max_new) {
            if (branches[0].guard.has_forced_tokens()) break;
            if (branches[0].guard.in_thinking &&
                branches[0].guard.think_steps >= gear_down_step) {
                break;
            }
            const uint32_t cur_gen = static_cast<uint32_t>(branches[0].generated.size());
            uint32_t step_rem = max_new - cur_gen;
            if (branches[0].guard.in_thinking) {
                if (cur_gen >= stop_at) break;
                step_rem = std::min<uint32_t>(step_rem, stop_at - cur_gen);
                if (gear_down_step > branches[0].guard.think_steps) {
                    step_rem = std::min<uint32_t>(
                        step_rem, gear_down_step - branches[0].guard.think_steps);
                }
            }
            if (step_rem == 0u) break;

            const uint32_t k = req.dflash2.adaptive
                ? controller.apply_batch_limit(1u, single_verify_budget)
                : std::min<uint32_t>(dcfg.num_drafts, draft_cap);
            const auto hits_before = ngram.stats().hits;
            decoder.presence_tokens = branches[0].generated.data();
            decoder.presence_token_count = cur_gen;
            auto step_res = runtime::dflash2_spec_step(
                decoder, pending, step_rem, 0u, nullptr, k, -1,
                impl_->config_.ngram.enabled ? &ngram : nullptr);
            if (!step_res.ok()) {
                release_dflash();
                cleanup();
                return step_res.status();
            }
            auto step = step_res.release();
            const bool used_copy = ngram.stats().hits != hits_before;
            if (used_copy) {
                ngram.record_outcome(step.num_accepted);
            }
            if (req.dflash2.adaptive) {
                controller.observe(step.num_accepted, step.num_drafts, used_copy, 1u, single_verify_budget);
            } else if (impl_->config_.ngram.enabled && !used_copy) {
                controller.observe_fixed(step.num_accepted, step.num_drafts);
            }
            const bool was_in_thinking = branches[0].guard.in_thinking;
            for (uint32_t i = 0u; i < step.emitted_count; ++i) {
                const int32_t tok = step.emitted[i];
                branches[0].generated.push_back(tok);
                if (impl_->config_.ngram.enabled) {
                    ngram.ingest_timed(tok);
                }
                branches[0].guard.ingest_token(
                    tok,
                    static_cast<uint32_t>(branches[0].generated.size()),
                    runtime::kMuseSidecarActionContinue);
            }
            if (was_in_thinking != branches[0].guard.in_thinking) {
                runtime::dflash2_spec_decoder_set_sampling(
                    decoder, resolve_branch_sampling(0u, branches[0].guard.in_thinking, 0u));
                if (req.dflash2.adaptive && was_in_thinking && !branches[0].guard.in_thinking) {
                    controller.on_phase_boundary();
                }
            }
            pending = step.pending_token;
            branches[0].pending_token = pending;
            if (step.finished || is_stop_token(pending, stop_tokens)) {
                branches[0].active = false;
                branches[0].finished = true;
                branches[0].finish_reason = "stop";
                dflash_finished = true;
            } else if (branches[0].generated.size() >= max_new ||
                       branches[0].seq->position + 1u >= max_seq_len) {
                branches[0].active = false;
                branches[0].finished = true;
                branches[0].truncated = true;
                branches[0].finish_reason = "length";
                dflash_finished = true;
            }
        }

        pause_resident();
        const hipError_t sync_err = hipStreamSynchronize(stream);
        release_dflash();
        if (sync_err != hipSuccess) {
            cleanup();
            return Status::hip_error("kv_fork dflash sync", hipGetErrorString(sync_err), __FILE__, __LINE__);
        }
        const auto td1 = std::chrono::steady_clock::now();
        result.dflash_used = true;
        result.dflash_tokens = static_cast<uint32_t>(branches[0].generated.size());
        result.dflash_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        if (branches[0].active) {
            result.dflash_gear_shifted = true;
            pause_resident();
            muse_glimmer::muse_nope_crystal_begin_session(
                branches[0].seq->slot, req.config.crystal_w_obs, tp_size);
            crystal_session_started = true;
        }
    } else {
        uint32_t restored_tokens = 0u;
        if (prefix_cache != nullptr && prompt_len > 1u) {
            const runtime::PrefixHit hit = prefix_cache->lookup(prefix_u32, prompt_len - 1u);
            if (hit.hit() && hit.state_position > 0u && hit.state_position < prompt_len) {
                pause_resident();
                const auto restore_st = prefix_cache->try_restore(
                    hit.entry_id, *branches[0].seq, stream, nullptr);
                if (restore_st.ok() && restore_st.value()) {
                    restored_tokens = hit.state_position;
                    if (tp != nullptr) {
                        Status mst = tp->on_sequence_restored(*branches[0].seq);
                        if (!mst.ok()) {
                            cleanup();
                            return mst;
                        }
                    }
                }
            }
        }
        result.restored_tokens = restored_tokens;

        if (req.config.asymmetric_crystal) {
            pause_resident();
            muse_glimmer::muse_nope_crystal_begin_session(
                branches[0].seq->slot, req.config.crystal_w_obs, tp_size);
            crystal_session_started = true;
        }

        TopKOut topk{};
        int32_t sampled_first_tok = -1;
        const auto pref_samp = resolve_branch_sampling(0u, branches[0].guard.in_thinking, 0u);
        const bool pref_stoch = req.config.asymmetric_crystal && pref_samp.temperature > 0.0f;
        uint32_t pref_off = restored_tokens;
        uint32_t last_saved_pos = restored_tokens;
        while (pref_off < prompt_len) {
            uint32_t chunk_end = std::min<uint32_t>(prompt_len, pref_off + prefill_chunk);
            if (prefix_cache != nullptr && tail_position > pref_off && tail_position < chunk_end) {
                chunk_end = tail_position;
            }
            const uint32_t take = chunk_end - pref_off;
            const bool is_last = (pref_off + take == prompt_len);
            Status rst = state::reserve_sequence_append(*branches[0].seq, take, stream);
            if (!rst.ok()) {
                cleanup();
                return rst;
            }
            scheduling::ScheduledRequest sr{};
            sr.sequence = &(*branches[0].seq);
            sr.handle = branches[0].seq->request_handle();
            sr.execution_class = runtime::ExecutionClass::PREFILL;
            sr.token_begin = 0u;
            sr.num_tokens = take;
            sr.prefix_tokens = branches[0].seq->position;
            sr.compute_logits = is_last;
            sr.sample = is_last && pref_stoch;
            sr.sampling = pref_samp;
            sr.sampling_index = 0u;
            sr.num_output_rows = 1u;

            scheduling::ScheduledBatch sb{};
            sb.token_ids = req.input_ids.data() + pref_off;
            sb.token_ids_location = scheduling::TokenIdsLocation::Host;
            sb.requests = std::span<const scheduling::ScheduledRequest>(&sr, 1u);
            sb.num_tokens = take;
            sb.num_requests = 1u;
            sb.num_prefill_requests = 1u;
            sb.sampled_ids_only = !is_last || pref_stoch;

            auto out_res = run_batch(sb);
            if (!out_res.ok()) {
                cleanup();
                return out_res.status();
            }
            if (is_last) {
                if (pref_stoch) {
                    if (hipMemcpyAsync(h_sampled_pinned,
                                       out_res.value().sampled_tokens.data<int32_t>(),
                                       sizeof(int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        cleanup();
                        return Status::hip_error("kv_fork D2H prefill sample", "failed", __FILE__, __LINE__);
                    }
                    sampled_first_tok = h_sampled_pinned[0];
                } else {
                    Status tst = extract_topk(out_res.value().logits, topk);
                    if (!tst.ok()) {
                        cleanup();
                        return tst;
                    }
                }
            }
            pref_off += take;
            if (prefix_cache != nullptr && pref_off == branches[0].seq->position &&
                (pref_off % page_tokens) == 0u) {
                const bool at_tail = (tail_position != 0u && pref_off == tail_position);
                const bool at_end = (pref_off == prompt_len);
                const bool periodic = (save_interval != 0u && pref_off >= last_saved_pos + save_interval);
                if (at_tail || at_end || periodic) {
                    std::vector<uint32_t> saved_tokens(
                        prefix_u32.begin(),
                        prefix_u32.begin() + static_cast<std::ptrdiff_t>(pref_off));
                    pause_resident();
                    const Status sst = prefix_cache->save_input_boundary(
                        *branches[0].seq, saved_tokens, pref_off, stream, nullptr);
                    if (sst.ok()) {
                        last_saved_pos = std::max(last_saved_pos, pref_off);
                    }
                }
            }
        }

        int32_t first_tok = pref_stoch ? sampled_first_tok : topk.ids[0];
        branches[0].generated.push_back(first_tok);
        branches[0].pending_token = first_tok;
        branches[0].guard.ingest_token(first_tok, 1u, runtime::kMuseSidecarActionContinue);
        if (is_stop_token(first_tok, stop_tokens)) {
            branches[0].active = false;
            branches[0].finished = true;
            branches[0].finish_reason = "stop";
        } else if (max_new <= 1u) {
            branches[0].active = false;
            branches[0].finished = true;
            branches[0].truncated = true;
            branches[0].finish_reason = "length";
        }
    }

    TopKOut topk{};

    bool forked = false;
    uint32_t fallback_wait = 0u;

    while (true) {
        std::vector<uint32_t> active_indices;
        active_indices.reserve(branches.size());
        for (uint32_t b = 0u; b < branches.size(); ++b) {
            if (branches[b].active) active_indices.push_back(b);
        }
        if (active_indices.empty()) break;

        if (!forked && active_indices.size() == 1u && target_branches > 1u) {
            ForkBranch& parent = branches[0];
            if (req.config.asymmetric_crystal &&
                !parent.guard.has_forced_tokens() &&
                parent.guard.in_thinking &&
                parent.guard.think_steps >= req.config.crystal_fork_step &&
                parent.generated.size() > req.config.crystal_w_keep + 128u) {
                const auto tf0 = std::chrono::steady_clock::now();
                pause_resident();
                (void)hipStreamSynchronize(stream);
                auto fst = fork_sequence_cow_swa(
                    *parent.seq, slot_pool, executor.state_pools, kv_pool,
                    max_seq_len, prompt_len, stream);
                if (!fst.ok()) {
                    cleanup();
                    return fst.status();
                }
                branches.resize(2u);
                ForkBranch& p_ref = branches[0];
                branches[1].seq.emplace(fst.release());
                if (tp != nullptr) {
                    Status mst = tp->fork_sequence_mirrors(*p_ref.seq, *branches[1].seq, prompt_len);
                    if (!mst.ok()) {
                        cleanup();
                        return mst;
                    }
                }
                branches[1].guard = p_ref.guard;
                branches[1].guard.anchor_swa_buf.clear();
                branches[1].generated = p_ref.generated;
                branches[1].pending_token = p_ref.pending_token;
                branches[1].active = true;
                branches[1].fork_token = p_ref.pending_token;
                p_ref.fork_token = p_ref.pending_token;
                muse_glimmer::muse_nope_crystal_arm_slot(
                    branches[1].seq->slot,
                    p_ref.seq->slot,
                    prompt_len,
                    req.config.crystal_keep_ratio,
                    req.config.crystal_w_keep,
                    req.config.crystal_mass_bias_scale);
                (void)hipStreamSynchronize(stream);
                const auto tf1 = std::chrono::steady_clock::now();
                forked = true;
                result.forked = true;
                result.fork_step = p_ref.guard.think_steps;
                result.fork_margin = 0.0f;
                result.fork_reason = "asymmetric_crystal_b2";
                result.fork_ms = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
                continue;
            }
            Status rst = state::reserve_sequence_append(*parent.seq, 1u, stream);
            if (!rst.ok()) {
                cleanup();
                return rst;
            }
            const bool forced_now = parent.guard.has_forced_tokens();
            const bool monitor_now = !req.config.asymmetric_crystal &&
                                     !forced_now && parent.guard.in_thinking &&
                                     parent.guard.think_steps <= req.config.max_fork_step + 64u;
            const int32_t input_tok = parent.pending_token;
            scheduling::ScheduledRequest sr{};
            sr.sequence = &(*parent.seq);
            sr.handle = parent.seq->request_handle();
            sr.execution_class = runtime::ExecutionClass::DECODE;
            sr.token_begin = 0u;
            sr.num_tokens = 1u;
            sr.prefix_tokens = parent.seq->position;
            sr.compute_logits = !forced_now;
            sr.sample = !forced_now && !monitor_now;
            sr.sampling = resolve_branch_sampling(0u, parent.guard.in_thinking, 0u);
            sr.sampling_index = parent.generated.size();
            sr.num_output_rows = 1u;

            scheduling::ScheduledBatch sb{};
            sb.token_ids = &input_tok;
            sb.token_ids_location = scheduling::TokenIdsLocation::Host;
            sb.requests = std::span<const scheduling::ScheduledRequest>(&sr, 1u);
            sb.num_tokens = 1u;
            sb.num_requests = 1u;
            sb.num_decode_requests = 1u;
            sb.sampled_ids_only = !monitor_now;

            auto out_res = run_batch(sb);
            if (!out_res.ok()) {
                cleanup();
                return out_res.status();
            }

            int32_t next_tok = -1;
            if (forced_now) {
                next_tok = parent.guard.pop_forced_token();
                parent.guard.on_forced_token_published(next_tok);
            } else if (monitor_now) {
                Status tst = extract_topk(out_res.value().logits, topk);
                if (!tst.ok()) {
                    cleanup();
                    return tst;
                }
                const float margin = topk.vals[0] - topk.vals[1];
                const bool at_boundary =
                    boundary_set.empty() || boundary_set.count(input_tok) > 0u;
                const uint32_t tsteps = parent.guard.think_steps;
                bool should_fork = false;
                std::string reason;
                if (tsteps >= req.config.min_fork_step && tsteps <= req.config.max_fork_step &&
                    at_boundary && margin <= req.config.margin_threshold) {
                    should_fork = true;
                    reason = "boundary_low_margin";
                } else if (req.config.fallback_fork_at_max_step && tsteps >= req.config.max_fork_step) {
                    ++fallback_wait;
                    if (at_boundary || fallback_wait >= 48u) {
                        should_fork = true;
                        reason = at_boundary ? "max_step_boundary_fallback" : "max_step_fallback";
                    }
                }

                if (should_fork) {
                    uint32_t valid_k = 1u;
                    for (uint32_t k = 1u; k < target_branches && k < kKvForkTopK; ++k) {
                        if (topk.ids[k] >= 0 &&
                            !is_stop_token(topk.ids[k], stop_tokens) &&
                            topk.ids[k] != runtime::kMuseTokEom &&
                            (topk.vals[0] - topk.vals[k]) <= req.config.spread_threshold) {
                            ++valid_k;
                        }
                    }
                    if (valid_k < 2u && target_branches >= 2u && topk.ids[1] >= 0) {
                        valid_k = 2u;
                    }
                    if (valid_k >= 2u) {
                        const auto tf0 = std::chrono::steady_clock::now();
                        std::vector<int32_t> chosen_toks;
                        std::vector<float> chosen_logits;
                        chosen_toks.push_back(topk.ids[0]);
                        chosen_logits.push_back(topk.vals[0]);
                        for (uint32_t k = 1u; k < kKvForkTopK && chosen_toks.size() < valid_k; ++k) {
                            const int32_t cand = topk.ids[k];
                            if (cand < 0 || is_stop_token(cand, stop_tokens) || cand == runtime::kMuseTokEom) {
                                continue;
                            }
                            if ((topk.vals[0] - topk.vals[k]) <= req.config.spread_threshold ||
                                chosen_toks.size() < 2u) {
                                chosen_toks.push_back(cand);
                                chosen_logits.push_back(topk.vals[k]);
                            }
                        }
                        if (chosen_toks.size() >= 2u) {
                            pause_resident();
                            (void)hipStreamSynchronize(stream);
                            branches.resize(chosen_toks.size());
                            ForkBranch& p_ref = branches[0];
                            p_ref.fork_token = chosen_toks[0];
                            p_ref.fork_token_logit = chosen_logits[0];
                            for (uint32_t b = 1u; b < chosen_toks.size(); ++b) {
                                auto fst = fork_sequence_cow_swa(
                                    *p_ref.seq, slot_pool, executor.state_pools, kv_pool,
                                    max_seq_len, p_ref.seq->position, stream);
                                if (!fst.ok()) {
                                    cleanup();
                                    return fst.status();
                                }
                                branches[b].seq.emplace(fst.release());
                                if (tp != nullptr) {
                                    Status mst = tp->fork_sequence_mirrors(
                                        *p_ref.seq, *branches[b].seq, p_ref.seq->position);
                                    if (!mst.ok()) {
                                        cleanup();
                                        return mst;
                                    }
                                }
                                branches[b].guard = p_ref.guard;
                                branches[b].guard.anchor_swa_buf.clear();
                                branches[b].generated = p_ref.generated;
                                branches[b].active = true;
                                branches[b].fork_token = chosen_toks[b];
                                branches[b].fork_token_logit = chosen_logits[b];
                                branches[b].pending_token = chosen_toks[b];
                                branches[b].generated.push_back(chosen_toks[b]);
                                branches[b].guard.ingest_token(
                                    chosen_toks[b],
                                    static_cast<uint32_t>(branches[b].generated.size()),
                                    runtime::kMuseSidecarActionContinue);
                            }
                            p_ref.pending_token = chosen_toks[0];
                            p_ref.generated.push_back(chosen_toks[0]);
                            p_ref.guard.ingest_token(
                                chosen_toks[0],
                                static_cast<uint32_t>(p_ref.generated.size()),
                                runtime::kMuseSidecarActionContinue);
                            if (is_stop_token(chosen_toks[0], stop_tokens)) {
                                p_ref.active = false;
                                p_ref.finished = true;
                                p_ref.finish_reason = "stop";
                            }
                            (void)hipStreamSynchronize(stream);
                            const auto tf1 = std::chrono::steady_clock::now();
                            forked = true;
                            result.forked = true;
                            result.fork_step = tsteps;
                            result.fork_margin = margin;
                            result.fork_reason = reason;
                            result.fork_ms = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
                            continue;
                        }
                    }
                }
                next_tok = topk.ids[0];
            } else {
                if (hipMemcpyAsync(h_sampled_pinned, out_res.value().sampled_tokens.data<int32_t>(),
                                   sizeof(int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    cleanup();
                    return Status::hip_error("kv_fork D2H sample", "failed", __FILE__, __LINE__);
                }
                next_tok = h_sampled_pinned[0];
            }

            parent.generated.push_back(next_tok);
            parent.pending_token = next_tok;
            if (!forced_now) {
                parent.guard.ingest_token(
                    next_tok,
                    static_cast<uint32_t>(parent.generated.size()),
                    runtime::kMuseSidecarActionContinue);
            }
            if (is_stop_token(next_tok, stop_tokens)) {
                parent.active = false;
                parent.finished = true;
                parent.finish_reason = "stop";
            } else if (parent.generated.size() >= max_new || parent.seq->position + 1u >= max_seq_len) {
                parent.active = false;
                parent.finished = true;
                parent.truncated = true;
                parent.finish_reason = "length";
            }
            continue;
        }

        const uint32_t B = static_cast<uint32_t>(active_indices.size());
        const bool need_direct_crystal = muse_glimmer::muse_nope_crystal_needs_direct_forward();

        const uint32_t eff_reserve_pf = std::min<uint32_t>(
            gcfg.stop_min_answer_reserve, std::max<uint32_t>(32u, max_new / 4u));
        const uint32_t stop_at_pf =
            (max_new > eff_reserve_pf) ? (max_new - eff_reserve_pf) : 0u;

        if (forked && !need_direct_crystal && !pf_dflash_setup_attempted &&
            req.config.use_dflash2 &&
            req.dflash2.executor != nullptr &&
            req.dflash2.sessions != nullptr &&
            req.dflash2.batch_context != nullptr &&
            req.dflash2.batch_context->initialized &&
            req.dflash2.sessions->num_free() >= branches.size()) {
            pf_dflash_setup_attempted = true;
            const uint32_t verify_budget_pf = std::min<uint32_t>(
                runtime::effective_dflash2_verify_budget(
                    executor.verify_batch_row_budget(), executor.config.max_batch_rows,
                    req.dflash2.spec_verify_budget),
                req.dflash2.batch_context->max_rows);
            const uint32_t single_cap_pf = std::max<uint32_t>(
                1u, runtime::DFlash2AdaptiveController::verify_budget_draft_cap(1u, verify_budget_pf));
            runtime::DFlash2SpecDecoderConfig pf_dcfg{};
            pf_dcfg.num_drafts = std::min<uint32_t>(
                std::max<uint32_t>(1u, req.dflash2.num_drafts), single_cap_pf);
            pf_dcfg.copy_drafts = std::min<uint32_t>(
                impl_->config_.hybrid_copy_drafts(), single_cap_pf);
            pf_dcfg.tree = false;
            pf_dcfg.adaptive_tree = false;
            pf_dcfg.sampled_ids_only =
                impl_->config_.sampled_ids_only && !impl_->config_.require_exact_logits;
            pf_dcfg.eos_tokens = stop_tokens;
            pf_dcfg.host_token_ids = impl_->config_.dflash2_host_token_ids;

            pf_dflash.resize(branches.size());
            bool all_ok = true;
            for (uint32_t b = 0u; b < branches.size(); ++b) {
                if (!branches[b].active || !branches[b].seq.has_value()) continue;
                auto sres = req.dflash2.sessions->acquire();
                if (!sres.ok()) {
                    all_ok = false;
                    break;
                }
                const uint32_t sidx = sres.value();
                runtime::DFlash2SessionSlot& dslot = req.dflash2.sessions->slot(sidx);
                auto dec_res = runtime::create_dflash2_spec_decoder(
                    executor, *req.dflash2.executor, dslot.context, *branches[b].seq,
                    impl_->gdn_pool(), impl_->arena(), pf_dcfg, stream,
                    req.dflash2.rank_bindings, tp, &dslot.workspace);
                if (!dec_res.ok()) {
                    (void)req.dflash2.sessions->release(sidx);
                    all_ok = false;
                    break;
                }
                pf_dflash[b].session_idx = sidx;
                pf_dflash[b].decoder = dec_res.release();
                pf_dflash[b].controller = runtime::DFlash2AdaptiveController(pf_dcfg.num_drafts);
                if (executor.config.custom_decode.dflash2_adaptive_profile != nullptr) {
                    pf_dflash[b].controller.set_cost_profile(
                        *executor.config.custom_decode.dflash2_adaptive_profile);
                }
                pf_dflash[b].ngram = runtime::OnlineNgramMatcher(impl_->config_.ngram);
                if (impl_->config_.ngram.enabled) {
                    pf_dflash[b].ngram.ingest_span(req.input_ids);
                    pf_dflash[b].ngram.ingest_span(branches[b].generated);
                }
                pf_dflash[b].initialized = true;
                pf_dflash[b].synced = false;
            }
            if (!all_ok) {
                release_all_post_fork_dflash();
            }
        }

        bool can_run_pf_dflash = forked && !need_direct_crystal && !pf_dflash.empty();
        if (can_run_pf_dflash) {
            for (uint32_t bidx : active_indices) {
                const ForkBranch& br = branches[bidx];
                if (bidx >= pf_dflash.size() || !pf_dflash[bidx].initialized) {
                    can_run_pf_dflash = false;
                    break;
                }
                if (br.guard.has_forced_tokens()) {
                    can_run_pf_dflash = false;
                    break;
                }
                const uint32_t cur_gen = static_cast<uint32_t>(br.generated.size());
                if (cur_gen >= max_new || br.seq->position + 1u >= max_seq_len) {
                    can_run_pf_dflash = false;
                    break;
                }
                if (br.guard.in_thinking && cur_gen >= stop_at_pf) {
                    can_run_pf_dflash = false;
                    break;
                }
            }
        }

        if (can_run_pf_dflash) {
            const uint32_t batch_verify_budget = std::min<uint32_t>(
                runtime::effective_dflash2_verify_budget(
                    executor.verify_batch_row_budget(), executor.config.max_batch_rows,
                    req.dflash2.spec_verify_budget),
                req.dflash2.batch_context->max_rows);
            const uint32_t batch_draft_cap =
                runtime::DFlash2AdaptiveController::verify_budget_draft_cap(B, batch_verify_budget);
            const uint32_t max_copy_w = std::min<uint32_t>(
                impl_->config_.hybrid_copy_drafts(), batch_draft_cap);

            std::vector<runtime::DFlash2SpecBatchSlot> bslots(B);
            std::vector<runtime::OnlineNgramProposal> ngram_props(B);
            std::vector<uint8_t> slot_was_sync(B, 0u);
            std::vector<uint8_t> slot_used_ngram(B, 0u);

            for (uint32_t i = 0u; i < B; ++i) {
                const uint32_t bidx = active_indices[i];
                ForkBranch& br = branches[bidx];
                PostForkDFlashBranch& pfb = pf_dflash[bidx];
                const uint32_t cur_gen = static_cast<uint32_t>(br.generated.size());
                uint32_t step_rem = max_new - cur_gen;
                if (br.guard.in_thinking && stop_at_pf > cur_gen) {
                    step_rem = std::min<uint32_t>(step_rem, stop_at_pf - cur_gen);
                }
                step_rem = std::max<uint32_t>(1u, step_rem);

                const auto samp = resolve_branch_sampling(
                    bidx, br.guard.in_thinking, br.steps_since_fork);
                runtime::dflash2_spec_decoder_set_sampling(pfb.decoder, samp);
                pfb.decoder.presence_tokens = br.generated.data();
                pfb.decoder.presence_token_count = cur_gen;

                auto& dslot = req.dflash2.sessions->slot(pfb.session_idx);
                const bool need_sync =
                    !pfb.synced || !dslot.context.initialized ||
                    dslot.context.length == 0u ||
                    dslot.context.next_position != br.seq->position;

                auto& sl = bslots[i];
                sl.decoder = &pfb.decoder;
                sl.anchor_token = br.pending_token;
                sl.remaining_tokens = step_rem;
                sl.page_tokens = 0u;
                sl.disable_tree = true;

                if (need_sync || batch_draft_cap == 0u || step_rem <= 1u) {
                    if (need_sync && dslot.context.initialized) {
                        Status rst = runtime::dflash2::dflash2_context_reset(
                            dslot.context, br.seq->position);
                        if (!rst.ok()) {
                            cleanup();
                            return rst;
                        }
                    }
                    sl.num_drafts = 0u;
                    sl.proposal_drafts = 0u;
                    sl.batch_anchor_only = true;
                    slot_was_sync[i] = 1u;
                } else {
                    const uint32_t k_lim = req.dflash2.adaptive
                        ? pfb.controller.apply_batch_limit(B, batch_verify_budget)
                        : std::min<uint32_t>(pfb.decoder.config.num_drafts, batch_draft_cap);
                    const uint32_t k = std::min<uint32_t>(
                        k_lim, std::min<uint32_t>(batch_draft_cap, step_rem - 1u));
                    bool used_ng = false;
                    if (impl_->config_.ngram.enabled && max_copy_w > 0u && k > 0u) {
                        const uint32_t copy_lim = std::min<uint32_t>(max_copy_w, step_rem - 1u);
                        if (copy_lim >= k) {
                            ngram_props[i] = pfb.ngram.propose_hybrid(
                                copy_lim, k,
                                pfb.controller.expected_rate(samp.temperature > 0.0f),
                                B, samp.temperature > 0.0f);
                            if (ngram_props[i].hit && ngram_props[i].count > 0u) {
                                const uint32_t ng_n = std::min<uint32_t>(
                                    ngram_props[i].count, copy_lim);
                                sl.precomputed_drafts = ngram_props[i].tokens.data();
                                sl.num_drafts = ng_n;
                                sl.proposal_drafts = ng_n;
                                sl.batch_anchor_only = false;
                                pfb.ngram.note_drafter_skipped();
                                used_ng = true;
                                slot_used_ngram[i] = 1u;
                            }
                        }
                    }
                    if (!used_ng) {
                        sl.num_drafts = k;
                        sl.proposal_drafts = k;
                        sl.batch_anchor_only = (k == 0u);
                    }
                }
            }

            auto bout_res = runtime::dflash2_spec_step_batch(
                *req.dflash2.batch_context,
                std::span<const runtime::DFlash2SpecBatchSlot>(bslots.data(), B),
                0u);
            if (!bout_res.ok()) {
                cleanup();
                return bout_res.status();
            }
            auto bout = bout_res.release();
            for (uint32_t i = 0u; i < B && i < bout.slots.size(); ++i) {
                const uint32_t bidx = active_indices[i];
                ForkBranch& br = branches[bidx];
                PostForkDFlashBranch& pfb = pf_dflash[bidx];
                const auto& st_out = bout.slots[i];
                pfb.synced = true;

                if (slot_used_ngram[i] != 0u) {
                    pfb.ngram.record_outcome(st_out.num_accepted);
                }
                if (slot_was_sync[i] == 0u && st_out.num_drafts > 0u) {
                    result.post_fork_dflash_rounds += 1u;
                    result.post_fork_dflash_drafted += st_out.num_drafts;
                    result.post_fork_dflash_accepted += st_out.num_accepted;
                    result.post_fork_dflash_tokens += st_out.emitted_count;
                    if (req.dflash2.adaptive) {
                        pfb.controller.observe(
                            st_out.num_accepted, st_out.num_drafts,
                            slot_used_ngram[i] != 0u, B, batch_verify_budget);
                    } else if (impl_->config_.ngram.enabled && slot_used_ngram[i] == 0u) {
                        pfb.controller.observe_fixed(st_out.num_accepted, st_out.num_drafts);
                    }
                }

                const bool was_in_thinking = br.guard.in_thinking;
                for (uint32_t j = 0u; j < st_out.emitted_count; ++j) {
                    const int32_t tok = st_out.emitted[j];
                    br.generated.push_back(tok);
                    br.steps_since_fork += 1u;
                    if (impl_->config_.ngram.enabled) {
                        pfb.ngram.ingest_timed(tok);
                    }
                    br.guard.ingest_token(
                        tok,
                        static_cast<uint32_t>(br.generated.size()),
                        runtime::kMuseSidecarActionContinue);
                }
                if (req.dflash2.adaptive && was_in_thinking && !br.guard.in_thinking) {
                    pfb.controller.on_phase_boundary();
                }
                br.pending_token = st_out.pending_token;

                if (st_out.finished || is_stop_token(br.pending_token, stop_tokens)) {
                    br.active = false;
                    br.finished = true;
                    br.finish_reason = "stop";
                    release_post_fork_dflash_branch(pfb);
                } else if (br.generated.size() >= max_new ||
                           br.seq->position + 1u >= max_seq_len) {
                    br.active = false;
                    br.finished = true;
                    br.truncated = true;
                    br.finish_reason = "length";
                    release_post_fork_dflash_branch(pfb);
                } else if (bidx > 0u && br.generated.size() >= 640u &&
                           check_branch_repeat_kill(
                               br.generated, req.config.repeat_ngram, req.config.repeat_hits,
                               req.config.repeat_max_unique_4gram_ratio, br.repeat_streak)) {
                    br.active = false;
                    br.finished = true;
                    br.killed = true;
                    br.truncated = true;
                    br.finish_reason = "killed";
                    release_post_fork_dflash_branch(pfb);
                    release_branch_seq(br);
                }
            }
            continue;
        }

        std::vector<int32_t> batch_tokens(B);
        std::vector<scheduling::ScheduledRequest> sreqs(B);
        std::vector<uint8_t> forced_flags(B, 0u);
        uint32_t sample_outputs = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            ForkBranch& br = branches[active_indices[i]];
            Status rst = state::reserve_sequence_append(*br.seq, 1u, stream);
            if (!rst.ok()) {
                cleanup();
                return rst;
            }
            const bool forced = br.guard.has_forced_tokens();
            forced_flags[i] = forced ? 1u : 0u;
            batch_tokens[i] = br.pending_token;
            auto& sr = sreqs[i];
            sr.sequence = &(*br.seq);
            sr.handle = br.seq->request_handle();
            sr.execution_class = runtime::ExecutionClass::DECODE;
            sr.token_begin = i;
            sr.num_tokens = 1u;
            sr.prefix_tokens = br.seq->position;
            sr.compute_logits = !forced;
            sr.sample = !forced;
            if (!forced) {
                sr.sampling = resolve_branch_sampling(
                    active_indices[i], br.guard.in_thinking, br.steps_since_fork);
                sr.sampling_index = br.generated.size();
                sr.num_output_rows = 1u;
                ++sample_outputs;
            } else {
                sr.num_output_rows = 1u;
            }
        }

        scheduling::ScheduledBatch sb{};
        sb.token_ids = batch_tokens.data();
        sb.token_ids_location = scheduling::TokenIdsLocation::Host;
        sb.requests = std::span<const scheduling::ScheduledRequest>(sreqs.data(), B);
        sb.num_tokens = B;
        sb.num_requests = B;
        sb.num_decode_requests = B;
        sb.sampled_ids_only = true;

        auto out_res = run_batch(sb);
        if (!out_res.ok()) {
            cleanup();
            return out_res.status();
        }

        std::vector<int32_t> sampled_host(sample_outputs, 0);
        if (sample_outputs > 0u) {
            int32_t* sample_dst = (sample_outputs <= kKvForkScratchMaxBranches)
                ? h_sampled_pinned
                : sampled_host.data();
            if (hipMemcpyAsync(sample_dst, out_res.value().sampled_tokens.data<int32_t>(),
                               static_cast<std::size_t>(sample_outputs) * sizeof(int32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                cleanup();
                return Status::hip_error("kv_fork batch D2H sample", "failed", __FILE__, __LINE__);
            }
            if (sample_dst == h_sampled_pinned) {
                std::copy_n(h_sampled_pinned, sample_outputs, sampled_host.begin());
            }
        }

        uint32_t s_cursor = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t bidx = active_indices[i];
            ForkBranch& br = branches[bidx];
            int32_t next_tok = -1;
            if (forced_flags[i] != 0u) {
                next_tok = br.guard.pop_forced_token();
                br.guard.on_forced_token_published(next_tok);
            } else {
                next_tok = sampled_host[s_cursor++];
            }
            br.generated.push_back(next_tok);
            br.pending_token = next_tok;
            br.steps_since_fork += 1u;
            if (bidx < pf_dflash.size() && pf_dflash[bidx].initialized) {
                pf_dflash[bidx].synced = false;
                if (impl_->config_.ngram.enabled) {
                    pf_dflash[bidx].ngram.ingest_timed(next_tok);
                }
            }
            if (forced_flags[i] == 0u) {
                br.guard.ingest_token(
                    next_tok,
                    static_cast<uint32_t>(br.generated.size()),
                    runtime::kMuseSidecarActionContinue);
            }
            if (is_stop_token(next_tok, stop_tokens)) {
                br.active = false;
                br.finished = true;
                br.finish_reason = "stop";
                if (bidx < pf_dflash.size()) release_post_fork_dflash_branch(pf_dflash[bidx]);
            } else if (br.generated.size() >= max_new || br.seq->position + 1u >= max_seq_len) {
                br.active = false;
                br.finished = true;
                br.truncated = true;
                br.finish_reason = "length";
                if (bidx < pf_dflash.size()) release_post_fork_dflash_branch(pf_dflash[bidx]);
            } else if (bidx > 0u && br.generated.size() >= 640u &&
                       check_branch_repeat_kill(
                           br.generated, req.config.repeat_ngram, req.config.repeat_hits,
                           req.config.repeat_max_unique_4gram_ratio, br.repeat_streak)) {
                br.active = false;
                br.finished = true;
                br.killed = true;
                br.truncated = true;
                br.finish_reason = "killed";
                if (bidx < pf_dflash.size()) release_post_fork_dflash_branch(pf_dflash[bidx]);
                release_branch_seq(br);
            }
        }
    }

    if (!pf_dflash.empty()) {
        pause_resident();
        (void)hipStreamSynchronize(stream);
        release_all_post_fork_dflash();
    }

    const uint32_t yes_count = static_cast<uint32_t>(
        std::min<std::size_t>(req.judge_yes_ids.size(), kKvForkMaxJudgeIds));
    const uint32_t no_count = static_cast<uint32_t>(
        std::min<std::size_t>(req.judge_no_ids.size(), kKvForkMaxJudgeIds));

    if (!req.judge_prompt_ids.empty() && yes_count > 0u && no_count > 0u && branches.size() >= 2u) {
        std::vector<uint32_t> judge_indices;
        std::vector<std::vector<int32_t>> judge_chunks;
        for (uint32_t b = 0u; b < branches.size(); ++b) {
            ForkBranch& br = branches[b];
            if (br.killed || !br.seq.has_value() || !br.seq->is_allocated()) continue;
            std::vector<int32_t> suffix;
            suffix.reserve(req.judge_prompt_ids.size() + 2u);
            if (!br.generated.empty() && br.generated.back() != runtime::kMuseTokEot) {
                suffix.push_back(br.generated.back());
            }
            suffix.insert(suffix.end(), req.judge_prompt_ids.begin(), req.judge_prompt_ids.end());
            if (br.seq->position + static_cast<uint32_t>(suffix.size()) < max_seq_len) {
                judge_indices.push_back(b);
                judge_chunks.push_back(std::move(suffix));
            }
        }

        if (!judge_indices.empty()) {
            const auto tj0 = std::chrono::steady_clock::now();
            const uint32_t J = static_cast<uint32_t>(judge_indices.size());
            std::vector<int32_t> flat_tokens;
            std::vector<scheduling::ScheduledRequest> jreqs(J);
            uint32_t tok_off = 0u;
            bool ok_reserve = true;
            for (uint32_t i = 0u; i < J; ++i) {
                ForkBranch& br = branches[judge_indices[i]];
                const uint32_t cnt = static_cast<uint32_t>(judge_chunks[i].size());
                Status rst = state::reserve_sequence_append(*br.seq, cnt, stream);
                if (!rst.ok()) {
                    ok_reserve = false;
                    break;
                }
                flat_tokens.insert(flat_tokens.end(), judge_chunks[i].begin(), judge_chunks[i].end());
                auto& sr = jreqs[i];
                sr.sequence = &(*br.seq);
                sr.handle = br.seq->request_handle();
                sr.execution_class = runtime::ExecutionClass::PREFILL;
                sr.token_begin = tok_off;
                sr.num_tokens = cnt;
                sr.prefix_tokens = br.seq->position;
                sr.compute_logits = true;
                sr.sample = false;
                sr.num_output_rows = 1u;
                tok_off += cnt;
            }
            if (ok_reserve && tok_off <= executor.config.max_batch_rows) {
                scheduling::ScheduledBatch jb{};
                jb.token_ids = flat_tokens.data();
                jb.token_ids_location = scheduling::TokenIdsLocation::Host;
                jb.requests = std::span<const scheduling::ScheduledRequest>(jreqs.data(), J);
                jb.num_tokens = tok_off;
                jb.num_requests = J;
                jb.num_prefill_requests = J;
                jb.sampled_ids_only = false;

                auto jout = run_batch(jb);
                if (jout.ok() && jout.value().logits.ndim() >= 2u && jout.value().logits.dim(0) >= J) {
                    const uint32_t vocab = static_cast<uint32_t>(jout.value().logits.dim(1));
                    const uint32_t stride = static_cast<uint32_t>(jout.value().logits.strides_data()[0]);
                    std::copy_n(req.judge_yes_ids.data(), yes_count, h_yes_ids_pinned);
                    std::copy_n(req.judge_no_ids.data(), no_count, h_no_ids_pinned);
                    if (hipMemcpyAsync(d_yes_ids, h_yes_ids_pinned, yes_count * sizeof(int32_t),
                                       hipMemcpyHostToDevice, stream) == hipSuccess &&
                        hipMemcpyAsync(d_no_ids, h_no_ids_pinned, no_count * sizeof(int32_t),
                                       hipMemcpyHostToDevice, stream) == hipSuccess) {
                        if (jout.value().logits.element_size() == sizeof(float)) {
                            hipLaunchKernelGGL(
                                kv_fork_gather_judge_logits_kernel<float>,
                                dim3(J), dim3(32u), 0, stream,
                                jout.value().logits.data<float>(), stride, vocab, J,
                                d_yes_ids, yes_count, d_no_ids, no_count, d_judge_out);
                        } else if (jout.value().logits.element_size() == sizeof(bf16_t)) {
                            hipLaunchKernelGGL(
                                kv_fork_gather_judge_logits_kernel<bf16_t>,
                                dim3(J), dim3(32u), 0, stream,
                                jout.value().logits.data<bf16_t>(), stride, vocab, J,
                                d_yes_ids, yes_count, d_no_ids, no_count, d_judge_out);
                        }
                        if (J <= kKvForkScratchMaxBranches &&
                            hipMemcpyAsync(h_judge_out_pinned, d_judge_out, J * sizeof(JudgeRowOut),
                                           hipMemcpyDeviceToHost, stream) == hipSuccess &&
                            hipStreamSynchronize(stream) == hipSuccess) {
                            for (uint32_t i = 0u; i < J; ++i) {
                                ForkBranch& br = branches[judge_indices[i]];
                                br.judge_logit_yes = logsumexp_span(h_judge_out_pinned[i].yes_logits, yes_count);
                                br.judge_logit_no = logsumexp_span(h_judge_out_pinned[i].no_logits, no_count);
                                br.judge_score = br.judge_logit_no - br.judge_logit_yes;
                                br.judged = true;
                            }
                        }
                    }
                }
            }
            const auto tj1 = std::chrono::steady_clock::now();
            result.judge_ms = std::chrono::duration<double, std::milli>(tj1 - tj0).count();
        }
    }

    result.branches.resize(branches.size());
    std::vector<std::vector<int32_t>> user_sigs(branches.size());
    for (uint32_t b = 0u; b < branches.size(); ++b) {
        const auto& src_b = branches[b];
        auto& dst_b = result.branches[b];
        dst_b.generated_ids = src_b.generated;
        dst_b.finish_reason = src_b.finish_reason;
        dst_b.killed = src_b.killed;
        dst_b.truncated = src_b.truncated;
        dst_b.fork_token = src_b.fork_token;
        dst_b.fork_token_logit = src_b.fork_token_logit;
        dst_b.judge_score = src_b.judge_score;
        dst_b.judge_logit_no = src_b.judge_logit_no;
        dst_b.judge_logit_yes = src_b.judge_logit_yes;
        dst_b.judged = src_b.judged;
        user_sigs[b] = extract_user_channel_tokens(src_b.generated);
        dst_b.user_tokens = static_cast<uint32_t>(user_sigs[b].size());
        dst_b.think_tokens = count_self_channel_tokens(src_b.generated);
    }

    std::vector<uint32_t> live_non_trunc;
    for (uint32_t b = 0u; b < result.branches.size(); ++b) {
        if (!result.branches[b].killed && !result.branches[b].truncated) {
            live_non_trunc.push_back(b);
        }
    }
    const auto& pool = !live_non_trunc.empty() ? live_non_trunc : std::vector<uint32_t>{0u};

    uint32_t best_cluster_count = 0u;
    std::vector<uint32_t> best_cluster_members;
    for (uint32_t a : pool) {
        if (user_sigs[a].empty()) continue;
        std::vector<uint32_t> members;
        for (uint32_t b : pool) {
            if (user_sigs[a] == user_sigs[b]) members.push_back(b);
        }
        if (members.size() > best_cluster_count) {
            best_cluster_count = static_cast<uint32_t>(members.size());
            best_cluster_members = std::move(members);
        }
    }

    auto pick_best_judge = [&](const std::vector<uint32_t>& cands) -> uint32_t {
        uint32_t best = cands[0];
        float best_sc = result.branches[best].judged ? result.branches[best].judge_score : -1e9f;
        for (uint32_t b : cands) {
            const float sc = result.branches[b].judged ? result.branches[b].judge_score : -1e9f;
            if (sc > best_sc) {
                best_sc = sc;
                best = b;
            }
        }
        return best;
    };

    if (branches.size() == 1u && result.dflash_used && !result.dflash_gear_shifted) {
        result.winner_index = 0u;
        result.selection_reason = "dflash2_fast_path";
    } else if (best_cluster_count * 2u > pool.size() && best_cluster_count >= 2u) {
        result.winner_index = pick_best_judge(best_cluster_members);
        result.selection_reason = "majority_cluster_plus_judge";
    } else {
        result.winner_index = pick_best_judge(pool);
        result.selection_reason = live_non_trunc.empty() ? "fallback_parent" : "reverse_judge_pass";
    }

    if (crystal_session_started) {
        const auto csnap = muse_glimmer::muse_nope_crystal_snapshot_control();
        result.crystal_kept_mass_ratio = csnap.last_kept_mass_ratio;
        result.crystal_dropped_count = csnap.last_dropped_count;
    }

    cleanup();
    const auto t_end = std::chrono::steady_clock::now();
    result.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}

bool muse_kv_fork_check_repeat_kill(
    const std::vector<int32_t>& gen,
    uint32_t ngram,
    uint32_t hits_threshold,
    float max_unique_4gram_ratio,
    uint32_t& streak) noexcept {
    const uint32_t ng = std::max<uint32_t>(8u, ngram);
    const uint32_t hits = std::max<uint32_t>(8u, hits_threshold);
    if (gen.size() < ng * 2u) return false;
    const std::size_t n = gen.size();
    const std::size_t win_begin = (n > 256u) ? (n - 256u) : 0u;
    const std::size_t search_end = n - ng;
    bool found = false;
    for (std::size_t k = win_begin; k + ng <= search_end; ++k) {
        bool eq = true;
        for (uint32_t j = 0u; j < ng; ++j) {
            if (gen[k + j] != gen[n - ng + j]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            found = true;
            break;
        }
    }
    streak = found ? (streak + 1u) : 0u;
    if (streak < hits) return false;

    const std::size_t u_len = std::min<std::size_t>(n, 192u);
    if (u_len < 8u) return true;
    const std::size_t u_begin = n - u_len;
    const std::size_t total_4g = u_len - 3u;
    std::unordered_set<uint64_t> seen;
    seen.reserve(total_4g * 2u);
    for (std::size_t i = u_begin; i + 4u <= n; ++i) {
        uint64_t h = 14695981039346656037ull;
        for (std::size_t j = 0u; j < 4u; ++j) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(gen[i + j]));
            h *= 1099511628211ull;
        }
        seen.insert(h);
    }
    const float unique_ratio = static_cast<float>(seen.size()) / static_cast<float>(total_4g);
    return unique_ratio < max_unique_4gram_ratio;
}

}
