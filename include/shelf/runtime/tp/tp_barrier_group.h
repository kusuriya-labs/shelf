#pragma once

#include <shelf/runtime/tp/tp_argmax.h>
#include <shelf/runtime/tp/tp_execution.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <vector>

namespace shelf::runtime {

class TpBarrierGroup final : public TpBarrierHook {
public:
    TpBarrierGroup(int rank_count, std::vector<int> devices, TpTransport* transport);
    ~TpBarrierGroup() override;

    Status initialize();
    Status shutdown();

    void abort(const Status& reason) noexcept override;
    bool aborted() const noexcept;
    Status abort_status() const noexcept;

    Result<bool> agree_on_megakernel(bool eligible, TpMegakernelPlan plan = {}) override;
    Result<bool> agree_on_continuous_graph(bool eligible) override;
    Status arrive(int rank, const TpSumTarget& target, hipStream_t stream,
                    bool peer_written) override;
    Result<bool> try_direct_sum(int rank, const TpSumTarget& target, hipStream_t stream,
                                bool peer_written) override;
    bool supports_combine_fusion() const noexcept override;
    bool supports_fused_moe_oneshot() const noexcept override;
    bool supports_fused_moe_twoshot() const noexcept override;
    bool supports_sp_prefill() const noexcept override;
    Status allgather_bf16(int rank, void* ptr, uint32_t rows, uint32_t split_row,
                          uint32_t features, uint32_t row_stride, hipStream_t stream) override;
    Status peer_write_target(int rank, std::size_t bytes, hipStream_t stream,
                             void*& peer_out) override;
    Status peer_write_target_graph(int rank, std::size_t bytes, uint32_t parity,
                                   void*& peer_out) override;
    Status reserve_argmax(std::size_t rows) override;
    bool supports_argmax_reduce() const noexcept override;
    Status argmax_reduce(int rank, const TpArgmaxInvocation& invocation) override;
    TpFineGrainedP2PView fine_grained_p2p_view(int rank) const noexcept override;
    Status reserve(std::size_t bytes) override;
    bool supports_graph_capture() const noexcept override;
    std::size_t graph_inbox_capacity() const noexcept override;
    uint32_t graph_max_barriers() const noexcept override;
    uint64_t graph_buffer_generation() const noexcept override;
    Status record_graph_sum(int rank, uint32_t barrier_idx, uint32_t parity,
                            const TpSumTarget& target, hipStream_t stream,
                            bool peer_written) override;
    Status record_graph_argmax(int rank, uint32_t barrier_idx,
                               const TpArgmaxInvocation& invocation) override;
    Status record_graph_barrier(int rank, uint32_t barrier_idx, hipStream_t stream) override;
    uint32_t rank_count() const noexcept override;

private:
    int rank_count_;
    std::vector<int> devices_;
    TpTransport* transport_;
    std::vector<hipEvent_t> ready_;
    std::vector<TpSumTarget> targets_;
    std::vector<hipStream_t> streams_;
    std::vector<char> peer_written_;
    std::vector<TpArgmaxInvocation> argmax_invocations_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    TpMegakernelPlan pending_plan_{};
    bool all_eligible_ = true;
    bool agreed_eligible_ = false;
    int arrived_ = 0;
    uint64_t open_barrier_ = 0;
    uint64_t completed_barriers_ = 0;
    bool aborted_ = false;
    std::atomic<bool> aborted_flag_{false};
    Status abort_status_;
};

}  // namespace shelf::runtime
