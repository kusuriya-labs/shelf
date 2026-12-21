#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/mistral5/residency.h>
#include <shelf/runtime/spec_sampling_coupling.h>

#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace shelf::mistral5 {

class RankBarrier {
public:
    explicit RankBarrier(std::uint32_t participants) noexcept : participants_(participants) {}

    bool arrive_and_wait();
    void abort();
    void reset();

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::uint32_t participants_ = 1u;
    std::uint32_t waiting_ = 0u;
    std::uint64_t generation_ = 0u;
    bool aborted_ = false;
};

constexpr bool needs_p2p_chunk_barrier(
    std::uint32_t tp_size, bool batched, bool host_reads_all_ranks) noexcept {
    return tp_size != 2u || !batched || !host_reads_all_ranks;
}

template<class Claim>
__host__ __device__ inline std::uint32_t p2p_direct_row(
    std::uint32_t block, std::uint32_t rows, Claim claim) {
    return rows == 1u ? block : claim(rows - 1u);
}

__host__ __device__ constexpr bool p2p_epoch_reached(std::uint32_t seen, std::uint32_t target) {
    return static_cast<std::int32_t>(seen - target) >= 0;
}

constexpr bool p2p_split_rows_valid(std::uint32_t rows) {
    return rows != 0u && rows <= kMistral5MaxBatchRows;
}

static_assert(2u * kMistral5MaxBatchRows <= kMistral5P2pMaxBarriers);
static_assert(kMistral5P2pRingSlots >= 4u && (kMistral5P2pRingSlots & (kMistral5P2pRingSlots - 1u)) == 0u);

struct P2pSplitToken {
    std::uint32_t slot = 0u;
    std::uint32_t barrier_id = 0u;
    std::uint32_t rows = 0u;
    std::uint64_t count = 0u;
    bool active = false;
};

class TpTeam {
public:
    explicit TpTeam(Residency& residency);
    ~TpTeam();

    TpTeam(const TpTeam&) = delete;
    TpTeam& operator=(const TpTeam&) = delete;

    Status run(const std::function<Status(std::uint32_t)>& fn);
    void reset_p2p_cursors(std::uint32_t rank, std::uint32_t rows = 1u, bool mtp = false) noexcept;
    void set_p2p_layer(std::uint32_t rank, std::uint32_t layer) noexcept {
        p2p_wait_[rank].layer = layer;
    }
    void abort_p2p_barriers() noexcept;
    bool p2p_aborted() const noexcept;
    Status finish_p2p_chunk(std::uint32_t rank);
    bool host_barrier_wait();

    Status all_reduce_bf16(std::uint32_t rank, bf16_t* data, std::uint64_t count);
    Status all_reduce_bf16_wr_fused_tp2(
        std::uint32_t rank,
        bf16_t* data,
        const bf16_t* extra_update,
        float* residual_streams,
        const float* write_logit,
        const float* retention_logit,
        float max_forget,
        const float* read1_logit,
        const bf16_t* norm1_weight,
        bf16_t* read1_out,
        const float* read2_logit,
        const bf16_t* norm2_weight,
        bf16_t* read2_out,
        std::uint32_t rows,
        std::uint32_t dim,
        std::uint32_t num_streams,
        float eps,
        const P2pSplitToken* pre_pushed_token = nullptr);
    Status all_reduce_bf16_mtp_add_rmsnorm_tp2(
        std::uint32_t rank,
        bf16_t* data,
        const bf16_t* residual_a,
        const bf16_t* extra_b,
        const bf16_t* norm_weight,
        bf16_t* residual_out,
        bf16_t* norm_out,
        std::uint32_t rows,
        std::uint32_t dim,
        float eps,
        const P2pSplitToken* pre_pushed_token = nullptr);
    Status p2p_push_moe_combine_tp2(
        std::uint32_t rank,
        const bf16_t* moe_w2_compact,
        const float* topk_weights,
        bf16_t* latent_acc,
        std::uint32_t rows,
        std::uint32_t topk,
        std::uint32_t latent_dim,
        P2pSplitToken& out_token);
    Status p2p_push_bf16_tp2(
        std::uint32_t rank,
        const bf16_t* data,
        std::uint64_t count,
        P2pSplitToken& out_token,
        std::uint32_t rows = 1u);
    Status p2p_acquire_reduce_rmsnorm_tp2(
        std::uint32_t rank,
        const P2pSplitToken& token,
        bf16_t* latent_acc,
        const bf16_t* norm_weight,
        bf16_t* normed_out,
        std::uint32_t rows,
        std::uint32_t latent_dim,
        float eps,
        const bf16_t* push_data = nullptr,
        std::uint32_t push_dim = 0u,
        P2pSplitToken* out_push_token = nullptr);
    Status all_gather_q_bf16(
        std::uint32_t rank,
        const bf16_t* local_q,
        bf16_t* full_q,
        std::uint32_t rows,
        std::uint32_t local_q_heads,
        std::uint32_t head_dim);
    Status all_gather_dcp_topk(
        std::uint32_t rank,
        const float* local_scores,
        const std::int32_t* local_pos,
        const std::uint32_t* local_counts,
        std::int32_t* owned_local_slots,
        std::uint32_t* owned_counts,
        std::uint32_t rows,
        std::uint32_t topk,
        bool allow_packed_u16f16 = false);
    Status reduce_scatter_dcp_lse(
        std::uint32_t rank,
        const float* partial_o_f32,
        const float* partial_lse_f32,
        bf16_t* out_local_bf16,
        std::uint32_t rows,
        std::uint32_t full_q_heads,
        std::uint32_t local_q_heads,
        std::uint32_t q_head_offset,
        std::uint32_t head_dim);
    Status all_reduce_argmax(
        std::uint32_t rank,
        float local_val,
        std::int32_t local_id,
        std::int32_t& out_global_id);

private:
    P2pWaitInfo wait_info(std::uint32_t rank, std::uint32_t site = __builtin_LINE()) const noexcept {
        auto info = p2p_wait_[rank];
        info.cursor = p2p_barrier_cursor_[rank];
        info.site = site;
        return info;
    }
    void worker_loop(std::uint32_t rank);
    void shutdown_workers();
    Status launch_p2p_barrier(std::uint32_t rank, std::uint32_t peer_mask,
                              std::uint32_t site = __builtin_LINE());
    std::uint32_t next_ring_slot(std::uint32_t rank) noexcept;

    Residency* residency_ = nullptr;
    std::uint32_t tp_size_ = 1u;
    RankBarrier barrier_;
    std::vector<std::thread> workers_;
    std::array<Status, kMaxTpRanks> rank_status_{
        Status::make_ok(), Status::make_ok(), Status::make_ok(), Status::make_ok()};
    std::array<P2pWaitInfo, kMaxTpRanks> p2p_wait_{};
    bool timeout_reported_ = false;
    std::array<std::uint32_t, kMaxTpRanks> p2p_barrier_cursor_{};
    std::array<std::uint32_t, kMaxTpRanks> p2p_ring_cursor_{};
    std::array<float, kMaxTpRanks> argmax_vals_{};
    std::array<std::int32_t, kMaxTpRanks> argmax_ids_{};

    std::mutex mu_;
    std::condition_variable ready_cv_;
    std::condition_variable done_cv_;
    std::uint64_t epoch_ = 0u;
    std::uint32_t remaining_ = 0u;
    bool stop_ = false;
    const std::function<Status(std::uint32_t)>* current_fn_ = nullptr;
};

bool probe_p2p_reduce(Residency& residency) noexcept;

hipError_t launch_gather_logits(
    float* dst, const float* src, std::uint32_t rows, std::uint32_t row_offset,
    std::uint32_t src_rows, std::uint32_t dst_rows, std::uint32_t vocab,
    std::uint32_t local_vocab, std::uint32_t vocab_offset, hipStream_t stream);

struct TopPDistributedRankView {
    int device_id = 0;
    hipStream_t stream = nullptr;
    const float* logits = nullptr;
    std::uint32_t local_vocab = 0u;
    std::uint32_t vocab_offset = 0u;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0u;
    void* host_staging = nullptr;
    std::size_t host_staging_bytes = 0u;
};

Status sample_rows_top_p_distributed(
    std::span<const TopPDistributedRankView> ranks,
    TpTeam* team,
    std::uint32_t rows,
    std::uint32_t vocab_size,
    std::span<const scheduling::SamplingConfig> samplings,
    std::span<const std::uint64_t> sample_indices,
    std::span<std::int32_t> out_tokens,
    std::span<const float> precomputed_lmax = {},
    std::span<const std::int32_t> precomputed_first_id = {});

// Single-GPU parity & microbenchmark entry point for packed (uint16+fp16, 4 B/entry)
// vs unpacked (int32+fp32, 8 B/entry) DCP Top-K staging + merge.
hipError_t launch_dcp_topk_merge_single_gpu_bench(
    const float* rank0_scores,
    const std::int32_t* rank0_pos,
    const std::uint32_t* rank0_counts,
    const float* rank1_scores,
    const std::int32_t* rank1_pos,
    const std::uint32_t* rank1_counts,
    void* staging_buf_a,
    void* staging_buf_b,
    std::int32_t* owned_local_slots,
    std::uint32_t* owned_counts,
    std::uint32_t self_rank,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t page_size,
    bool packed_u16f16,
    hipStream_t stream);

hipError_t launch_p2p_fusion_single_gpu_verify(
    const bf16_t* moe_w2_compact,
    const float* topk_weights,
    bf16_t* latent_acc,
    bf16_t* peer_latent_inbox,
    const bf16_t* latent_norm_w,
    bf16_t* latent_normed_out,
    const bf16_t* shared_out,
    const bf16_t* peer_shared_inbox,
    bf16_t* pushed_shared_out,
    const bf16_t* routed_out,
    float* residual_streams,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read1_logit,
    const bf16_t* norm1_weight,
    bf16_t* read1_out,
    const float* read2_logit,
    const bf16_t* norm2_weight,
    bf16_t* read2_out,
    const bf16_t* mtp_a,
    const bf16_t* mtp_norm_w,
    bf16_t* mtp_res_out,
    bf16_t* mtp_norm_out,
    std::uint32_t* epoch_buf,
    std::uint32_t* flag_buf,
    P2pAbort* abort_buf,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps,
    hipStream_t stream);

}  // namespace shelf::mistral5
