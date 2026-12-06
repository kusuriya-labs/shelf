#pragma once

#include <shelf/runtime/tp/tp_argmax.h>
#include <shelf/runtime/tp/tp_execution.h>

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

    Result<bool> agree_on_megakernel(bool eligible) override;
    Status arrive(int rank, const TpSumTarget& target, hipStream_t stream,
                    bool peer_written) override;
    bool supports_combine_fusion() const noexcept override;
    Status peer_write_target(int rank, std::size_t bytes, void*& peer_out) override;
    Status reserve_argmax(std::size_t rows) override;
    bool supports_argmax_reduce() const noexcept override;
    Status argmax_reduce(int rank, const TpArgmaxInvocation& invocation) override;
    TpFineGrainedP2PView fine_grained_p2p_view(int rank) const noexcept override;
    Status reserve(std::size_t bytes) override;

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
    bool all_eligible_ = true;
    bool agreed_eligible_ = false;
    int arrived_ = 0;
    uint64_t open_barrier_ = 0;
    uint64_t completed_barriers_ = 0;
    bool aborted_ = false;
    Status abort_status_;
};

}  // namespace shelf::runtime
