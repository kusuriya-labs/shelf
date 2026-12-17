#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/mistral5/residency.h>

#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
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

class TpTeam {
public:
    explicit TpTeam(Residency& residency);
    ~TpTeam();

    TpTeam(const TpTeam&) = delete;
    TpTeam& operator=(const TpTeam&) = delete;

    Status run(const std::function<Status(std::uint32_t)>& fn);
    void reset_p2p_cursors(std::uint32_t rank) noexcept;
    void abort_p2p_barriers() noexcept;
    Status finish_p2p_chunk(std::uint32_t rank);
    bool host_barrier_wait();

    Status all_reduce_bf16(std::uint32_t rank, bf16_t* data, std::uint64_t count);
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
        std::uint32_t topk);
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
    void worker_loop(std::uint32_t rank);
    void shutdown_workers();
    Status launch_p2p_barrier(std::uint32_t rank, std::uint32_t peer_mask);
    std::uint32_t next_ring_slot(std::uint32_t rank) noexcept;

    Residency* residency_ = nullptr;
    std::uint32_t tp_size_ = 1u;
    RankBarrier barrier_;
    std::vector<std::thread> workers_;
    std::array<Status, kMaxTpRanks> rank_status_{
        Status::make_ok(), Status::make_ok(), Status::make_ok(), Status::make_ok()};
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

}  // namespace shelf::mistral5
