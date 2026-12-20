#pragma once

#include <shelf/core/gpu/debug_ring.h>
#include <shelf/runtime/tp/tp_argmax.h>
#include <shelf/runtime/tp/tp_execution.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace shelf::runtime {

struct TpSwitchTopology4 {
    bool symmetric = false;
    std::array<uint8_t, 4> intra{{1u, 0u, 3u, 2u}};
    std::array<uint8_t, 4> cross{{2u, 3u, 0u, 1u}};
    std::array<uint8_t, 4> diag{{3u, 2u, 1u, 0u}};
    std::array<uint8_t, 4> half_owner{{0u, 1u, 0u, 1u}};
    std::array<uint8_t, 4> quarter_owner{{0u, 2u, 1u, 3u}};
};

TpSwitchTopology4 resolve_pcie_switch_topology_4(
    const std::array<std::string, 4>& sysfs_paths) noexcept;

using TpPeerLinkMap = std::vector<std::vector<uint8_t>>;

bool tp_peer_link_map_all(const TpPeerLinkMap& map) noexcept;
bool tp_peer_link_map_none(const TpPeerLinkMap& map) noexcept;
std::size_t tp_peer_link_map_disabled(const TpPeerLinkMap& map) noexcept;
Result<TpPeerLinkMap> probe_tp_peer_links(const std::vector<int>& devices);

class HipPeerTpTransport final : public TpTransport {
public:
    static Result<std::unique_ptr<HipPeerTpTransport>> create(
        const std::vector<int>& devices, TpCombineBackend backend);
    static Result<std::unique_ptr<HipPeerTpTransport>> create(
        const std::vector<int>& devices, TpCombineBackend backend,
        const TpPeerLinkMap& links);
    ~HipPeerTpTransport() override;
    Status shutdown() override;

    const char* name() const noexcept override { return "hip-p2p"; }
    Status verify() override;
    Status sum_hidden(const TpSumInvocation& invocation) override;
    Result<bool> try_direct_sum(int rank, const TpSumTarget& target, hipStream_t stream,
                                bool peer_written) override;
    bool supports_combine_fusion() const noexcept override;
    bool supports_fused_moe_oneshot() const noexcept override;
    bool supports_fused_moe_twoshot() const noexcept override;
    bool supports_sp_prefill() const noexcept override;
    Status allgather_bf16(int rank, void* ptr, uint32_t rows, uint32_t split_row,
                          uint32_t features, uint32_t row_stride, hipStream_t stream) override;
    std::size_t inbox_capacity() const noexcept override;
    void advance_barrier(int rank) override;
    bool stream_signal_ready() const noexcept override;

    Status reserve(std::size_t bytes) override;
    Status peer_write_target(int rank, std::size_t bytes, hipStream_t stream,
                             void*& peer_out) override;
    Status peer_write_target_graph(int rank, std::size_t bytes, uint32_t parity,
                                   void*& peer_out) override;
    bool peer_writable(std::size_t from, std::size_t to) const noexcept override {
        return verified_ && from < peer_link_.size() && to < peer_link_[from].size() && peer_link_[from][to];
    }
    bool has_peer_links() const noexcept { return !tp_peer_link_map_none(peer_link_); }
    Status reserve_argmax(std::size_t rows) override;
    bool supports_argmax_reduce() const noexcept override;
    Status begin_argmax(int rank, const TpArgmaxInvocation& invocation) override;
    Status finish_argmax(int rank, const TpArgmaxInvocation& invocation) override;
    TpFineGrainedP2PView fine_grained_p2p_view(int rank) const noexcept override;
    bool supports_graph_capture() const noexcept override;
    uint32_t graph_max_barriers() const noexcept override;
    uint64_t graph_buffer_generation() const noexcept override;
    Status record_graph_sum(int rank, uint32_t barrier_idx, uint32_t parity,
                            const TpSumTarget& target, hipStream_t stream,
                            bool peer_written) override;
    Status record_graph_argmax(int rank, uint32_t barrier_idx,
                               const TpArgmaxInvocation& invocation) override;
    Status record_graph_barrier(int rank, uint32_t barrier_idx, hipStream_t stream) override;

private:
    HipPeerTpTransport(std::vector<int> devices, TpCombineBackend backend);

    Status enable_peer_access();
    Status ensure_fg_p2p_buffers();
    Status ensure_fg4_p2p_buffers();
    Status ensure_ti8_p2p_buffers();
    Status ensure_graph_sync_buffers();
    bool fg4_oneshot_ready() const noexcept;
    bool ti8_twoshot_ready() const noexcept;
    bool ti8_twoshot_eligible(const TpSumTarget& target, std::size_t bytes) const noexcept;
    bool pair_intra_ready() const noexcept;
    bool pair_intra_eligible(const TpSumTarget& target, std::size_t bytes) const noexcept;
    Status launch_fg4_oneshot(std::size_t rank, const TpSumTarget& target, hipStream_t stream);
    Status launch_twoshot_ti8_4_rank(std::size_t r, std::size_t parity, const TpSumTarget& target,
                                     std::size_t bytes, hipStream_t stream);
    Status launch_pair_intra_2_rank(std::size_t r, std::size_t parity, const TpSumTarget& target,
                                    std::size_t bytes, hipStream_t stream, bool peer_written);
    Status twoshot_ti8_sum_4(const TpSumInvocation& invocation, std::size_t bytes);
    void abort_graph_waits() noexcept override;
    bool graph_waits_aborted() const noexcept override;
    bool has_unique_devices() const noexcept;
    Status ensure_link_staging(std::size_t bytes, std::size_t rank_count);
    Status ensure_buffers(std::size_t bytes, std::size_t rank_count);
    Status signal_sum(const TpSumInvocation& invocation, std::size_t bytes);
    Status hier_sum_4(const TpSumInvocation& invocation, std::size_t bytes);
    Status launch_hier_sum_4_rank(std::size_t r, std::size_t parity, const TpSumTarget& target,
                                  void* intra_peer_target_ptr, std::size_t bytes,
                                  hipStream_t stream, bool use_gpu_sync);
    Status drain_consumed_for_rank(std::size_t r, std::size_t parity, hipStream_t stream);
    Status wait_hier_done_for_rank(std::size_t r, std::size_t parity, hipStream_t stream,
                                   uint32_t peer_mask);
    Status ensure_lm_buffers(std::size_t rows, std::size_t rank_count);
    Status enqueue_sum(const TpSumInvocation& invocation);
    shelf::gpu::DebugRingDevice debug_ring_view(std::size_t rank) const noexcept;
    void report_debug_rings() noexcept;

    std::vector<int> devices_;
    TpCombineBackend backend_ = TpCombineBackend::Event;
    std::vector<std::vector<std::array<hipEvent_t, 2>>> sent_;
    std::vector<std::vector<std::array<hipEvent_t, 2>>> consumed_;
    TpSwitchTopology4 hier_topo_{};
    std::vector<std::vector<std::array<char, 2>>> consumed_recorded_;
    std::vector<std::vector<std::array<void*, 2>>> inbox_;
    std::vector<std::array<void*, 2>> inbox_ptrs_dev_;
    std::atomic<std::size_t> inbox_bytes_{0};
    std::atomic<std::uint64_t> buffer_generation_{0};
    std::vector<std::uint64_t> barrier_seq_;
    enum class DirectPath { Fallback, OneShot, TwoShotTi8, PairIntra, Hierarchical, Pair };
    struct DirectShape {
        DirectPath path;
        uint64_t rows;
        uint32_t stride;
        uint32_t features;
        ValueDType dtype;
        TpCombineFusion fusion;
        bool moe_combine_active;
        uint32_t sp_split_row;
        bool operator==(const DirectShape&) const = default;
    };
    struct alignas(64) DirectVote {
        DirectShape shape[2]{};
        std::atomic<uint64_t> published{0};
    };
    std::array<DirectVote, 4> direct_votes_{};
    struct AllGatherVoteData {
        void* ptr = nullptr;
        uint32_t rows = 0u;
        uint32_t split_row = 0u;
        uint32_t features = 0u;
        uint32_t row_stride = 0u;
    };
    struct alignas(64) AllGatherVote {
        AllGatherVoteData data[2]{};
        std::atomic<uint64_t> published{0};
    };
    std::array<AllGatherVote, 2> ag_votes_{};
    std::array<uint32_t, 2> ag_seq_{{0u, 0u}};
    std::array<std::array<uint32_t, 2>, 4> hier_parity_epoch_{};
    std::array<std::array<uint8_t, 2>, 4> hier_parity_active_{};
    std::array<uint32_t*, 4> ti8_flags_{{nullptr, nullptr, nullptr, nullptr}};
    std::array<uint32_t*, 4> ti8_done_counter_{{nullptr, nullptr, nullptr, nullptr}};
    std::array<uint32_t, 4> ti8_seq_{{0u, 0u, 0u, 0u}};
    std::array<uint8_t, 4> ti8_prev_used_{{0u, 0u, 0u, 0u}};
    std::array<uint8_t, 4> ti8_last_parity_{{0u, 0u, 0u, 0u}};
    std::array<std::atomic<bool>, 2> has_pending_consumed_{{false, false}};
    std::vector<std::pair<int, void*>> retired_inbox_;
    std::array<void*, 2> fg_inbox_{{nullptr, nullptr}};
    std::array<uint32_t*, 2> fg_flags_{{nullptr, nullptr}};
    std::array<void*, 2> fg_mcu_aux_{{nullptr, nullptr}};
    std::array<void*, 4> fg4_inbox_{{nullptr, nullptr, nullptr, nullptr}};
    std::array<uint32_t*, 4> fg4_flags_{{nullptr, nullptr, nullptr, nullptr}};
    std::array<uint32_t*, 4> fg4_seq_{{nullptr, nullptr, nullptr, nullptr}};
    uint32_t* graph_sync_host_ = nullptr;
    std::vector<uint32_t*> graph_sync_dev_;
    std::vector<void*> probe_buffers_;
    std::vector<hipStream_t> probe_streams_;
    std::vector<hipEvent_t> probe_ready_;
    TpPeerLinkMap peer_link_;
    std::vector<void*> link_staging_;
    std::size_t link_staging_bytes_ = 0;
    std::vector<void*> lm_recv_;
    std::vector<void*> lm_host_;
    std::vector<hipEvent_t> lm_sent_;
    std::vector<hipEvent_t> lm_done_;
    std::size_t lm_rows_ = 0;
    bool lm_published_ = false;
    bool peer_access_enabled_ = false;
    bool verified_ = false;
    std::vector<std::unique_ptr<shelf::gpu::DebugRing>> debug_rings_;
    std::mutex mutex_;
};

class HostMediatedTpTransport final : public TpTransport {
public:
    explicit HostMediatedTpTransport(std::vector<int> devices);
    ~HostMediatedTpTransport() override;
    Status shutdown() override;

    const char* name() const noexcept override { return "host-mediated"; }
    Status sum_hidden(const TpSumInvocation& invocation) override;
    Status reserve(std::size_t bytes) override;

private:
    Status ensure_staging(std::size_t bytes, std::size_t count);

    std::vector<int> devices_;
    std::vector<void*> staging_;
    std::vector<float> accum_;
    std::size_t staging_bytes_ = 0;
};

struct TpTransportSelection {
    std::unique_ptr<TpTransport> transport;
    bool peer_access_available = false;
};

Result<TpTransportSelection> create_tp_transport(
    const std::vector<int>& devices,
    TpCombineBackend backend = TpCombineBackend::Event);
Result<TpTransportSelection> create_tp_transport(
    const std::vector<int>& devices,
    TpCombineBackend backend,
    const TpPeerLinkMap& links);

}  // namespace shelf::runtime
