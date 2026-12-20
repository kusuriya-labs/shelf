#include <shelf/runtime/tp/tp_barrier_group.h>

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>

#include "tp_transport_internal.h"

#include <cstdio>
#include <cstdlib>

namespace shelf::runtime {

namespace {

bool tp_debug_enabled() {
    static const bool enabled = [] {
        const char* e = std::getenv("SHELF_TP_DEBUG");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

}  // namespace

TpBarrierGroup::TpBarrierGroup(int rank_count, std::vector<int> devices,
                               TpTransport* transport)
    : rank_count_(rank_count),
      devices_(std::move(devices)),
      transport_(transport),
      ready_(static_cast<std::size_t>(rank_count), nullptr),
      targets_(static_cast<std::size_t>(rank_count)),
      streams_(static_cast<std::size_t>(rank_count), nullptr),
      peer_written_(static_cast<std::size_t>(rank_count), 0),
      argmax_invocations_(static_cast<std::size_t>(rank_count)),
      abort_status_(Status::make_ok()) {}

TpBarrierGroup::~TpBarrierGroup() {
    (void)shutdown();
}

Status TpBarrierGroup::initialize() {
    if (rank_count_ < 2) {
        return Status::invalid_argument("tp barrier group requires at least 2 ranks",
                                        __FILE__, __LINE__);
    }
    if (static_cast<int>(devices_.size()) != rank_count_) {
        return Status::invalid_argument("tp barrier device count mismatch", __FILE__,
                                        __LINE__);
    }
    if (transport_ == nullptr) {
        return Status::invalid_argument("tp barrier group has no transport", __FILE__,
                                        __LINE__);
    }
    for (int r = 0; r < rank_count_; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[static_cast<std::size_t>(r)]);
        if (!scope.ok()) return scope.status();
        hipEvent_t event = nullptr;
        const hipError_t e = hipEventCreateWithFlags(&event, hipEventDisableTiming);
        if (e != hipSuccess) {
            return Status::hip_error("hipEventCreate tp ready", hipGetErrorString(e),
                                     __FILE__, __LINE__);
        }
        ready_[static_cast<std::size_t>(r)] = event;
    }
    return Status::make_ok();
}

Status TpBarrierGroup::shutdown() {
    Status first = Status::make_ok();
    for (std::size_t r = 0; r < ready_.size(); ++r) {
        if (ready_[r] == nullptr) continue;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (scope.ok()) {
            const auto err = hipEventDestroy(ready_[r]);
            if (err != hipSuccess && first.ok())
                first = Status::hip_error("tp barrier event release", hipGetErrorString(err), __FILE__, __LINE__);
        } else if (first.ok()) first = scope.status();
        ready_[r] = nullptr;
    }
    return first;
}

void TpBarrierGroup::abort(const Status& reason) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (aborted_) return;
    if (transport_ != nullptr) transport_->abort_graph_waits();
    aborted_ = true;
    aborted_flag_.store(true, std::memory_order_release);
    abort_status_ = reason;
    arrived_ = 0;
    cv_.notify_all();
}

bool TpBarrierGroup::aborted() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return aborted_ || (transport_ && transport_->graph_waits_aborted());
}

Status TpBarrierGroup::abort_status() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!aborted_ && transport_ && transport_->graph_waits_aborted())
        return Status::invalid_state("tp device barrier aborted", __FILE__, __LINE__);
    if (!aborted_) return Status::make_ok();
    return abort_status_;
}

Result<bool> TpBarrierGroup::agree_on_megakernel(bool eligible, TpMegakernelPlan plan) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) return abort_status_;
    const uint64_t epoch = open_barrier_;
    if (arrived_ == 0) pending_plan_ = plan;
    all_eligible_ = all_eligible_ && eligible && pending_plan_ == plan;
    if (++arrived_ == rank_count_) {
        agreed_eligible_ = all_eligible_;
        all_eligible_ = true;
        arrived_ = 0;
        completed_barriers_ = ++open_barrier_;
        cv_.notify_all();
    } else {
        cv_.wait(lock, [&] { return completed_barriers_ > epoch || aborted_; });
        if (aborted_) return abort_status_;
    }
    return agreed_eligible_;
}

Result<bool> TpBarrierGroup::agree_on_continuous_graph(bool eligible) {
    return agree_on_megakernel(eligible);
}

Status TpBarrierGroup::arrive(int rank, const TpSumTarget& target, hipStream_t stream,
                                bool peer_written) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp barrier rank out of range", __FILE__, __LINE__);
    }
    const std::size_t index = static_cast<std::size_t>(rank);
    if (tp_debug_enabled())
        std::fprintf(stderr, "ARRIVE_CPU rank=%d rows=%llu fusion=%d\n", rank,
                     static_cast<unsigned long long>(target.rows),
                     static_cast<int>(target.fusion));
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) return abort_status_;
    targets_[index] = target;
    streams_[index] = stream;
    peer_written_[index] = peer_written ? 1 : 0;
    const uint64_t seq = open_barrier_;
    ++arrived_;
    if (arrived_ == rank_count_) {
        bool all_targets_empty = true;
        for (const TpSumTarget& t : targets_) {
            if (tp_target_bytes(t) != 0) {
                all_targets_empty = false;
                break;
            }
        }
        Status st = Status::make_ok();
        if (!all_targets_empty) {
            bool peer_write_complete = true;
            for (char flag : peer_written_) {
                if (flag == 0) {
                    peer_write_complete = false;
                    break;
                }
            }
            TpSumInvocation invocation{targets_, streams_, ready_};
            invocation.peer_write_complete = peer_write_complete;
            invocation.peer_written = peer_written_;
            st = transport_->sum_hidden(invocation);
        }
        if (!st.ok()) {
            transport_->abort_graph_waits();
            aborted_ = true;
            aborted_flag_.store(true, std::memory_order_release);
            abort_status_ = st;
            arrived_ = 0;
            cv_.notify_all();
            return st;
        }
        if (transport_ != nullptr)
            for (int r = 0; r < rank_count_; ++r) transport_->advance_barrier(r);
        arrived_ = 0;
        ++open_barrier_;
        completed_barriers_ = open_barrier_;
        cv_.notify_all();
        return Status::make_ok();
    }
    cv_.wait(lock, [&] { return completed_barriers_ > seq || aborted_; });
    if (tp_debug_enabled())
        std::fprintf(stderr, "ARRIVE_CPU_DONE rank=%d aborted=%d\n", rank,
                     aborted_ ? 1 : 0);
    Status result = aborted_ ? abort_status_ : Status::make_ok();
    return result;
}

Result<bool> TpBarrierGroup::try_direct_sum(int rank, const TpSumTarget& target, hipStream_t stream,
                                            bool peer_written) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp barrier rank out of range", __FILE__, __LINE__);
    }
    if (aborted_flag_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(mutex_);
        return abort_status_;
    }
    if (transport_ == nullptr) return false;
    auto result = transport_->try_direct_sum(rank, target, stream, peer_written);
    if (!result.ok()) abort(result.status());
    return result;
}

Status TpBarrierGroup::reserve_argmax(std::size_t rows) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (aborted_) return abort_status_;
    return transport_->reserve_argmax(rows);
}

bool TpBarrierGroup::supports_argmax_reduce() const noexcept {
    return transport_ != nullptr && transport_->supports_argmax_reduce();
}

Status TpBarrierGroup::argmax_reduce(int rank, const TpArgmaxInvocation& invocation) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp argmax rank out of range", __FILE__, __LINE__);
    }
    if (!supports_argmax_reduce()) {
        return Status::unsupported("tp transport does not support argmax reduce", __FILE__,
                                   __LINE__);
    }
    const std::size_t index = static_cast<std::size_t>(rank);
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) return abort_status_;
    argmax_invocations_[index] = invocation;
    const uint64_t seq = open_barrier_;
    ++arrived_;
    if (arrived_ == rank_count_) {
        Status st = Status::make_ok();
        for (int r = 0; r < rank_count_; ++r) {
            const auto& lane = argmax_invocations_[r];
            if (lane.rows != invocation.rows || lane.out_ids == nullptr || lane.local_logits == nullptr ||
                lane.vocab != invocation.vocab || lane.local_cols != invocation.local_cols ||
                lane.row_stride < lane.vocab || lane.local_offset != static_cast<uint64_t>(r) * lane.local_cols ||
                static_cast<uint64_t>(lane.local_cols) * rank_count_ != lane.vocab) {
                st = Status::invalid_argument("inconsistent TP argmax shards", __FILE__, __LINE__);
                break;
            }
        }
        for (int r = 0; st.ok() && r < rank_count_; ++r)
            st = transport_->begin_argmax(r, argmax_invocations_[r]);
        for (int r = 0; st.ok() && r < rank_count_; ++r)
            st = transport_->finish_argmax(r, argmax_invocations_[r]);
        if (!st.ok()) {
            transport_->abort_graph_waits();
            aborted_ = true;
            aborted_flag_.store(true, std::memory_order_release);
            abort_status_ = st;
            arrived_ = 0;
            cv_.notify_all();
            return st;
        }
        arrived_ = 0;
        ++open_barrier_;
        completed_barriers_ = open_barrier_;
        cv_.notify_all();
        return Status::make_ok();
    }
    cv_.wait(lock, [&] { return completed_barriers_ > seq || aborted_; });
    if (aborted_) return abort_status_;
    return Status::make_ok();
}

Status TpBarrierGroup::reserve(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (aborted_) return abort_status_;
    if (transport_ == nullptr) {
        return Status::invalid_state("tp barrier group has no transport", __FILE__, __LINE__);
    }
    return transport_->reserve(bytes);
}

uint32_t TpBarrierGroup::rank_count() const noexcept {
    return rank_count_ > 0 ? static_cast<uint32_t>(rank_count_) : 0u;
}

bool TpBarrierGroup::supports_combine_fusion() const noexcept {
    return transport_ != nullptr && transport_->supports_combine_fusion();
}

bool TpBarrierGroup::supports_fused_moe_oneshot() const noexcept {
    return transport_ != nullptr && transport_->supports_fused_moe_oneshot();
}

bool TpBarrierGroup::supports_fused_moe_twoshot() const noexcept {
    return transport_ != nullptr && transport_->supports_fused_moe_twoshot();
}

bool TpBarrierGroup::supports_sp_prefill() const noexcept {
    return transport_ != nullptr && transport_->supports_sp_prefill();
}

Status TpBarrierGroup::allgather_bf16(int rank, void* ptr, uint32_t rows, uint32_t split_row,
                                      uint32_t features, uint32_t row_stride, hipStream_t stream) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp barrier rank out of range", __FILE__, __LINE__);
    }
    if (aborted_flag_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(mutex_);
        return abort_status_;
    }
    if (transport_ == nullptr) {
        return Status::invalid_state("tp barrier group has no transport", __FILE__, __LINE__);
    }
    Status st = transport_->allgather_bf16(rank, ptr, rows, split_row, features, row_stride, stream);
    if (!st.ok()) abort(st);
    return st;
}

Status TpBarrierGroup::peer_write_target(int rank, std::size_t bytes, hipStream_t stream,
                                         void*& peer_out) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp barrier rank out of range", __FILE__, __LINE__);
    }
    if (tp_debug_enabled())
        std::fprintf(stderr, "GROUP_PEER_WRITE_ENTER rank=%d bytes=%zu\n", rank, bytes);
    std::lock_guard<std::mutex> lock(mutex_);
    if (tp_debug_enabled())
        std::fprintf(stderr, "GROUP_PEER_WRITE_LOCKED rank=%d\n", rank);
    if (aborted_) return abort_status_;
    if (transport_ == nullptr) {
        return Status::invalid_state("tp barrier group has no transport", __FILE__, __LINE__);
    }
    return transport_->peer_write_target(rank, bytes, stream, peer_out);
}

Status TpBarrierGroup::peer_write_target_graph(int rank, std::size_t bytes, uint32_t parity,
                                               void*& peer_out) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp barrier rank out of range", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (aborted_) return abort_status_;
    if (transport_ == nullptr) {
        return Status::invalid_state("tp barrier group has no transport", __FILE__, __LINE__);
    }
    return transport_->peer_write_target_graph(rank, bytes, parity, peer_out);
}

TpFineGrainedP2PView TpBarrierGroup::fine_grained_p2p_view(int rank) const noexcept {
    if (rank < 0 || rank >= rank_count_ || transport_ == nullptr) return {};
    return transport_->fine_grained_p2p_view(rank);
}

bool TpBarrierGroup::supports_graph_capture() const noexcept {
    return transport_ != nullptr && transport_->supports_graph_capture();
}

std::size_t TpBarrierGroup::graph_inbox_capacity() const noexcept {
    return transport_ != nullptr ? transport_->inbox_capacity() : 0u;
}

uint32_t TpBarrierGroup::graph_max_barriers() const noexcept {
    return transport_ != nullptr ? transport_->graph_max_barriers() : 0u;
}

uint64_t TpBarrierGroup::graph_buffer_generation() const noexcept {
    return transport_ != nullptr ? transport_->graph_buffer_generation() : 0u;
}

Status TpBarrierGroup::record_graph_sum(int rank, uint32_t barrier_idx, uint32_t parity,
                                        const TpSumTarget& target, hipStream_t stream,
                                        bool peer_written) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp barrier rank out of range", __FILE__, __LINE__);
    }
    if (transport_ == nullptr) {
        return Status::invalid_state("tp barrier group has no transport", __FILE__, __LINE__);
    }
    return transport_->record_graph_sum(rank, barrier_idx, parity, target, stream, peer_written);
}

Status TpBarrierGroup::record_graph_argmax(int rank, uint32_t barrier_idx,
                                           const TpArgmaxInvocation& invocation) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp argmax rank out of range", __FILE__, __LINE__);
    }
    if (transport_ == nullptr) {
        return Status::invalid_state("tp barrier group has no transport", __FILE__, __LINE__);
    }
    return transport_->record_graph_argmax(rank, barrier_idx, invocation);
}

Status TpBarrierGroup::record_graph_barrier(int rank, uint32_t barrier_idx, hipStream_t stream) {
    if (rank < 0 || rank >= rank_count_) {
        return Status::invalid_argument("tp barrier rank out of range", __FILE__, __LINE__);
    }
    if (transport_ == nullptr) {
        return Status::invalid_state("tp barrier group has no transport", __FILE__, __LINE__);
    }
    return transport_->record_graph_barrier(rank, barrier_idx, stream);
}

}  // namespace shelf::runtime
