#include "compute_session_impl.h"

#include <shelf/components/sampling/muse_reasoning_guard.h>
#include <shelf/engine/muse_kv_fork.h>
#include <shelf/models/muse_glimmer/kernels/nope_crystal_spike.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/runtime/executor.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

namespace shelf::engine {
namespace {

constexpr uint32_t kKvForkTopK = 8u;
constexpr uint32_t kKvForkMaxJudgeIds = 16u;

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
    uint32_t& streak) noexcept {
    const uint32_t ng = std::max<uint32_t>(4u, ngram);
    if (gen.size() < ng * 2u) return false;
    const std::size_t n = gen.size();
    const std::size_t win_begin = (n > 192u) ? (n - 192u) : 0u;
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
    return streak >= std::max<uint32_t>(2u, hits_threshold);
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

Result<MuseKvForkResult> ComputeSession::run_muse_kv_fork(const MuseKvForkRequest& req) {
    if (!impl_ || impl_->shutdown_) {
        return Status::invalid_state("compute session is shut down", __FILE__, __LINE__);
    }
    if (impl_->tp_group_ != nullptr) {
        return Status::unsupported("muse kv_fork requires single-device session", __FILE__, __LINE__);
    }
    if (req.input_ids.empty()) {
        return Status::invalid_argument("muse kv_fork: empty input_ids", __FILE__, __LINE__);
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto& executor = impl_->executor();
    auto& kv_pool = impl_->kv_pool();
    auto& slot_pool = impl_->slot_pool();
    hipStream_t stream = impl_->stream();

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

    TopKOut* d_topk = nullptr;
    int32_t* d_yes_ids = nullptr;
    int32_t* d_no_ids = nullptr;
    JudgeRowOut* d_judge_out = nullptr;
    std::vector<ForkBranch> branches;
    bool crystal_session_started = false;

    auto cleanup = [&]() noexcept {
        if (crystal_session_started) {
            muse_glimmer::muse_nope_crystal_end_session();
            crystal_session_started = false;
        }
        for (auto& b : branches) {
            b.guard.release_buffers();
            if (b.seq.has_value() && b.seq->is_allocated()) {
                (void)state::release_paged_sequence_state(*b.seq, stream);
            }
            b.seq.reset();
        }
        (void)hipStreamSynchronize(stream);
        if (d_topk != nullptr) (void)hipFree(d_topk);
        if (d_yes_ids != nullptr) (void)hipFree(d_yes_ids);
        if (d_no_ids != nullptr) (void)hipFree(d_no_ids);
        if (d_judge_out != nullptr) (void)hipFree(d_judge_out);
    };

    if (hipMalloc(&d_topk, sizeof(TopKOut)) != hipSuccess ||
        hipMalloc(&d_yes_ids, kKvForkMaxJudgeIds * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_no_ids, kKvForkMaxJudgeIds * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_judge_out, target_branches * sizeof(JudgeRowOut)) != hipSuccess) {
        cleanup();
        return Status::hip_error("kv_fork hipMalloc", "allocation failed", __FILE__, __LINE__);
    }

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
        if (hipMemcpyAsync(&out_host, d_topk, sizeof(TopKOut), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return Status::hip_error("kv_fork D2H topk", "failed", __FILE__, __LINE__);
        }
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
    if (req.config.asymmetric_crystal) {
        muse_glimmer::muse_nope_crystal_begin_session(
            branches[0].seq->slot, req.config.crystal_w_obs);
        crystal_session_started = true;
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

    TopKOut topk{};
    uint32_t pref_off = 0u;
    while (pref_off < prompt_len) {
        const uint32_t take = std::min<uint32_t>(prefill_chunk, prompt_len - pref_off);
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
        sr.sample = false;
        sr.num_output_rows = 1u;

        scheduling::ScheduledBatch sb{};
        sb.token_ids = req.input_ids.data() + pref_off;
        sb.token_ids_location = scheduling::TokenIdsLocation::Host;
        sb.requests = std::span<const scheduling::ScheduledRequest>(&sr, 1u);
        sb.num_tokens = take;
        sb.num_requests = 1u;
        sb.num_prefill_requests = 1u;
        sb.sampled_ids_only = !is_last;

        runtime::ExecuteBatchOptions opts{};
        auto out_res = runtime::execute_batch(executor, sb, stream, opts);
        if (!out_res.ok()) {
            cleanup();
            return out_res.status();
        }
        if (is_last) {
            Status tst = extract_topk(out_res.value().logits, topk);
            if (!tst.ok()) {
                cleanup();
                return tst;
            }
        }
        pref_off += take;
    }

    MuseKvForkResult result{};
    int32_t first_tok = topk.ids[0];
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
            sr.sampling.temperature = 0.0f;
            sr.sampling.top_p = 1.0f;
            sr.sampling.top_k = 1u;
            sr.sampling.seed = req.config.seed;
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

            runtime::ExecuteBatchOptions opts{};
            auto out_res = runtime::execute_batch(executor, sb, stream, opts);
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
                if (hipMemcpyAsync(&next_tok, out_res.value().sampled_tokens.data<int32_t>(),
                                   sizeof(int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    cleanup();
                    return Status::hip_error("kv_fork D2H sample", "failed", __FILE__, __LINE__);
                }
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
                float temp = 0.0f;
                if (!req.config.asymmetric_crystal && active_indices[i] > 0u) {
                    if (req.config.think_temp_ladder) {
                        if (br.guard.in_thinking && !req.config.branch_think_temps.empty()) {
                            const std::size_t ti = std::min<std::size_t>(
                                active_indices[i], req.config.branch_think_temps.size() - 1u);
                            temp = std::max(0.0f, req.config.branch_think_temps[ti]);
                        }
                    } else if (br.steps_since_fork < req.config.diverge_steps &&
                               req.config.diverge_temp > 0.0f) {
                        temp = req.config.diverge_temp;
                    }
                }
                const bool use_stoch = temp > 0.0f;
                sr.sampling.temperature = temp;
                sr.sampling.top_p = use_stoch ? 0.95f : 1.0f;
                sr.sampling.top_k = use_stoch ? 40u : 1u;
                sr.sampling.seed = req.config.seed + static_cast<uint64_t>(active_indices[i]) * 997u;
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

        runtime::ExecuteBatchOptions opts{};
        auto out_res = runtime::execute_batch(executor, sb, stream, opts);
        if (!out_res.ok()) {
            cleanup();
            return out_res.status();
        }

        std::vector<int32_t> sampled_host(sample_outputs, 0);
        if (sample_outputs > 0u) {
            if (hipMemcpyAsync(sampled_host.data(), out_res.value().sampled_tokens.data<int32_t>(),
                               static_cast<std::size_t>(sample_outputs) * sizeof(int32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                cleanup();
                return Status::hip_error("kv_fork batch D2H sample", "failed", __FILE__, __LINE__);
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
            } else if (br.generated.size() >= max_new || br.seq->position + 1u >= max_seq_len) {
                br.active = false;
                br.finished = true;
                br.truncated = true;
                br.finish_reason = "length";
            } else if (bidx > 0u && br.generated.size() >= 640u &&
                       check_branch_repeat_kill(
                           br.generated, req.config.repeat_ngram, req.config.repeat_hits, br.repeat_streak)) {
                br.active = false;
                br.finished = true;
                br.killed = true;
                br.truncated = true;
                br.finish_reason = "killed";
                (void)state::release_paged_sequence_state(*br.seq, stream);
                br.seq.reset();
            }
        }
    }

    const uint32_t yes_count = static_cast<uint32_t>(
        std::min<std::size_t>(req.judge_yes_ids.size(), kKvForkMaxJudgeIds));
    const uint32_t no_count = static_cast<uint32_t>(
        std::min<std::size_t>(req.judge_no_ids.size(), kKvForkMaxJudgeIds));

    if (!req.judge_prompt_ids.empty() && yes_count > 0u && no_count > 0u && branches.size() >= 1u) {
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

                runtime::ExecuteBatchOptions jopts{};
                auto jout = runtime::execute_batch(executor, jb, stream, jopts);
                if (jout.ok() && jout.value().logits.ndim() >= 2u && jout.value().logits.dim(0) >= J) {
                    const uint32_t vocab = static_cast<uint32_t>(jout.value().logits.dim(1));
                    const uint32_t stride = static_cast<uint32_t>(jout.value().logits.strides_data()[0]);
                    if (hipMemcpyAsync(d_yes_ids, req.judge_yes_ids.data(), yes_count * sizeof(int32_t),
                                       hipMemcpyHostToDevice, stream) == hipSuccess &&
                        hipMemcpyAsync(d_no_ids, req.judge_no_ids.data(), no_count * sizeof(int32_t),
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
                        std::vector<JudgeRowOut> h_judge(J);
                        if (hipMemcpyAsync(h_judge.data(), d_judge_out, J * sizeof(JudgeRowOut),
                                           hipMemcpyDeviceToHost, stream) == hipSuccess &&
                            hipStreamSynchronize(stream) == hipSuccess) {
                            for (uint32_t i = 0u; i < J; ++i) {
                                ForkBranch& br = branches[judge_indices[i]];
                                br.judge_logit_yes = logsumexp_span(h_judge[i].yes_logits, yes_count);
                                br.judge_logit_no = logsumexp_span(h_judge[i].no_logits, no_count);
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

    if (best_cluster_count * 2u > pool.size() && best_cluster_count >= 2u) {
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

}
