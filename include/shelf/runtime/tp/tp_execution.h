#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/kernels/types/value_type.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

struct TpArgmaxInvocation;

enum class TpBarrierKind : uint8_t {
    None = 0,
    SumHidden = 1,
};

enum class TpCombineBackend : uint8_t {
    Event = 0,
    StreamSignal = 1,
};

enum class TpCombineFusion : uint8_t {
    None = 0,
    ResidualAdd = 1,
    HyperApply = 2,
    HyperApplyRmsNorm = 3,
};

struct TpProgramSegment {
    uint32_t dispatch_begin = 0;
    uint32_t dispatch_end = 0;
    uint32_t producer_end = 0;
    TpBarrierKind barrier_after = TpBarrierKind::None;
    ValueId combine_value{};
    uint32_t combine_local_cols = 0;
    TpCombineFusion fusion = TpCombineFusion::None;
    ValueId fusion_residual{};
    ValueId fusion_injection{};
    ValueId fusion_output{};
    uint32_t fusion_norm_dispatch = UINT32_MAX;
    uint32_t producer_moe_combine_dispatch = UINT32_MAX;
    uint32_t producer_moe_sigmoid_dispatch = UINT32_MAX;
    ValueId argmax_output{};
    uint32_t argmax_dispatch = UINT32_MAX;
    bool sp_in = false;
    bool sp_reduce_scatter = false;
    bool sp_exit_allgather = false;
    uint32_t sp_prefix_end = 0;
    ValueId sp_gather_value{};
};

struct TpExecutionSchedule {
    std::vector<TpProgramSegment> segments;
    bool sp_enabled = false;

    bool active() const noexcept { return !segments.empty(); }
};

inline uint32_t tp2_sp_split_row(uint32_t rows) noexcept {
    const uint32_t half = rows >> 1u;
    return half >= 16u ? (half & ~15u) : (half & ~1u);
}

Result<TpExecutionSchedule> build_tp_execution_schedule(
    const PrimitiveGraph& graph,
    const Program& program,
    std::uint32_t tp_size = 0u);

struct TpMoeCombineSource {
    bool active = false;
    bool include_experts = false;
    bool gate_sigmoid = false;
    bool gate_bf16 = false;
    const void* expert_output = nullptr;
    const float* sel_weight = nullptr;
    const int32_t* slot_row_of = nullptr;
    const void* shared_output = nullptr;
    const void* shared_gate_weight = nullptr;
    uint32_t top_k = 0;
    uint32_t expert_rows = 0;
    uint32_t expert_row_stride = 0;
    uint32_t shared_row_stride = 0;
    uint32_t shared_gate_row_stride = 0;
};

struct TpSumTarget {
    void* ptr = nullptr;
    uint64_t rows = 0;
    uint32_t row_stride = 0;
    uint32_t feature_count = 0;
    ValueDType dtype = ValueDType::BF16;
    TpCombineFusion fusion = TpCombineFusion::None;
    const void* residual = nullptr;
    const void* injection = nullptr;
    void* fusion_output = nullptr;
    uint32_t residual_row_stride = 0;
    uint32_t injection_row_stride = 0;
    uint32_t output_row_stride = 0;
    uint32_t hidden = 0;
    uint32_t hc = 0;
    const void* norm_weight = nullptr;
    void* norm_output = nullptr;
    uint32_t norm_output_row_stride = 0;
    float norm_eps = 1e-6f;
    uint32_t sp_split_row = 0u;
    TpMoeCombineSource moe_combine{};
};

bool tp_bf16_views_disjoint(const void* a, uint64_t a_rows, uint64_t a_stride,
                            const void* b, uint64_t b_rows, uint64_t b_stride) noexcept;
bool tp_norm_outputs_disjoint(const TpSumTarget& target) noexcept;
bool tp4_oneshot_target_eligible(const TpSumTarget& target) noexcept;
bool tp2_pair_moe_target_eligible(const TpSumTarget& target, std::size_t capacity) noexcept;
bool tp4_twoshot_target_eligible(const TpSumTarget& target, std::size_t capacity) noexcept;

struct TpFineGrainedP2PView {
    void* my_inbox = nullptr;
    void* peer_inbox = nullptr;
    uint32_t* my_flags = nullptr;
    uint32_t* peer_flags = nullptr;
    void* fg4_inbox[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* fg4_flags[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* fg4_seq = nullptr;
    uint32_t* fg4_aborted = nullptr;
    void* mcu_my_aux = nullptr;
    void* mcu_peer_aux = nullptr;
};

struct TpSumInvocation {
    std::span<TpSumTarget> targets;
    std::span<hipStream_t> streams;
    std::span<const hipEvent_t> ready;
    bool peer_write_complete = false;
    std::span<const char> peer_written{};
};

class TpTransport {
public:
    virtual ~TpTransport() = default;
    TpTransport(const TpTransport&) = delete;
    TpTransport& operator=(const TpTransport&) = delete;

    virtual const char* name() const noexcept = 0;

    virtual Status verify() { return Status::make_ok(); }
    virtual Status shutdown() { return Status::make_ok(); }

    virtual Status sum_hidden(const TpSumInvocation& invocation) = 0;

    virtual Result<bool> try_direct_sum(int rank, const TpSumTarget& target, hipStream_t stream,
                                        bool peer_written) {
        (void)rank;
        (void)target;
        (void)stream;
        (void)peer_written;
        return false;
    }

    virtual std::size_t inbox_capacity() const noexcept { return 0; }

    virtual void advance_barrier(int rank) { (void)rank; }

    virtual bool peer_writable(std::size_t, std::size_t) const noexcept { return false; }

    virtual bool stream_signal_ready() const noexcept { return false; }

    virtual Status sum_hidden_stream_signal(int rank, const TpSumTarget& target,
                                            hipStream_t stream, bool peer_written) {
        (void)rank;
        (void)target;
        (void)stream;
        (void)peer_written;
        return Status::unsupported("stream signal barrier is not supported", __FILE__,
                                   __LINE__);
    }

    virtual Status reserve(std::size_t bytes) {
        (void)bytes;
        return Status::make_ok();
    }

    virtual bool supports_combine_fusion() const noexcept { return false; }

    virtual bool supports_fused_moe_oneshot() const noexcept { return false; }

    virtual bool supports_fused_moe_twoshot() const noexcept { return false; }

    virtual bool supports_sp_prefill() const noexcept { return false; }

    virtual Status allgather_bf16(int rank, void* ptr, uint32_t rows, uint32_t split_row,
                                  uint32_t features, uint32_t row_stride, hipStream_t stream) {
        (void)rank;
        (void)ptr;
        (void)rows;
        (void)split_row;
        (void)features;
        (void)row_stride;
        (void)stream;
        return Status::unsupported("tp allgather is not supported", __FILE__, __LINE__);
    }

    virtual Status peer_write_target(int rank, std::size_t bytes, hipStream_t stream,
                                     void*& peer_out) {
        (void)rank;
        (void)bytes;
        (void)stream;
        peer_out = nullptr;
        return Status::make_ok();
    }

    virtual Status peer_write_target_graph(int rank, std::size_t bytes, uint32_t parity,
                                           void*& peer_out) {
        (void)rank;
        (void)bytes;
        (void)parity;
        peer_out = nullptr;
        return Status::make_ok();
    }

    virtual Status reserve_argmax(std::size_t) { return Status::make_ok(); }

    virtual bool supports_argmax_reduce() const noexcept { return false; }

    virtual Status begin_argmax(int rank, const TpArgmaxInvocation& invocation) {
        (void)rank;
        (void)invocation;
        return Status::unsupported("argmax reduce is not supported", __FILE__, __LINE__);
    }

    virtual Status finish_argmax(int rank, const TpArgmaxInvocation& invocation) {
        (void)rank;
        (void)invocation;
        return Status::unsupported("argmax reduce is not supported", __FILE__, __LINE__);
    }

    virtual TpFineGrainedP2PView fine_grained_p2p_view(int rank) const noexcept {
        (void)rank;
        return {};
    }

    virtual void abort_graph_waits() noexcept {}
    virtual bool graph_waits_aborted() const noexcept { return false; }

    virtual bool supports_graph_capture() const noexcept { return false; }

    virtual uint32_t graph_max_barriers() const noexcept { return 0u; }

    virtual uint64_t graph_buffer_generation() const noexcept { return 0u; }

    virtual Status record_graph_sum(int rank, uint32_t barrier_idx, uint32_t parity,
                                    const TpSumTarget& target, hipStream_t stream,
                                    bool peer_written) {
        (void)rank;
        (void)barrier_idx;
        (void)parity;
        (void)target;
        (void)stream;
        (void)peer_written;
        return Status::unsupported("graph sum is not supported", __FILE__, __LINE__);
    }

    virtual Status record_graph_argmax(int rank, uint32_t barrier_idx,
                                       const TpArgmaxInvocation& invocation) {
        (void)rank;
        (void)barrier_idx;
        (void)invocation;
        return Status::unsupported("graph argmax is not supported", __FILE__, __LINE__);
    }

    virtual Status record_graph_barrier(int rank, uint32_t barrier_idx, hipStream_t stream) {
        (void)rank;
        (void)barrier_idx;
        (void)stream;
        return Status::unsupported("graph barrier is not supported", __FILE__, __LINE__);
    }

protected:
    TpTransport() = default;
};

struct TpMegakernelPlan {
    uint32_t mcu_grid = 0u;
    uint32_t burst_steps = 0u;
    bool mcu_tail = false;
    bool ple_gather = false;

    bool operator==(const TpMegakernelPlan&) const = default;
};

class TpBarrierHook {
public:
    virtual ~TpBarrierHook() = default;
    virtual void abort(const Status&) noexcept {}

    virtual Result<bool> agree_on_megakernel(bool, TpMegakernelPlan = {}) { return false; }

    virtual Result<bool> agree_on_continuous_graph(bool) { return false; }

    virtual Status arrive(int rank, const TpSumTarget& target, hipStream_t stream,
                          bool peer_written) = 0;

    virtual Result<bool> try_direct_sum(int rank, const TpSumTarget& target, hipStream_t stream,
                                        bool peer_written) {
        (void)rank;
        (void)target;
        (void)stream;
        (void)peer_written;
        return false;
    }

    virtual bool supports_combine_fusion() const noexcept { return false; }

    virtual bool supports_fused_moe_oneshot() const noexcept { return false; }

    virtual bool supports_fused_moe_twoshot() const noexcept { return false; }

    virtual bool supports_sp_prefill() const noexcept { return false; }

    virtual Status allgather_bf16(int rank, void* ptr, uint32_t rows, uint32_t split_row,
                                  uint32_t features, uint32_t row_stride, hipStream_t stream) {
        (void)rank;
        (void)ptr;
        (void)rows;
        (void)split_row;
        (void)features;
        (void)row_stride;
        (void)stream;
        return Status::unsupported("tp allgather is not supported", __FILE__, __LINE__);
    }

    virtual Status reserve(std::size_t bytes) {
        (void)bytes;
        return Status::make_ok();
    }

    virtual Status peer_write_target(int rank, std::size_t bytes, hipStream_t stream,
                                     void*& peer_out) {
        (void)rank;
        (void)bytes;
        (void)stream;
        peer_out = nullptr;
        return Status::make_ok();
    }

    virtual Status peer_write_target_graph(int rank, std::size_t bytes, uint32_t parity,
                                           void*& peer_out) {
        (void)rank;
        (void)bytes;
        (void)parity;
        peer_out = nullptr;
        return Status::make_ok();
    }

    virtual Status reserve_argmax(std::size_t) { return Status::make_ok(); }

    virtual bool supports_argmax_reduce() const noexcept { return false; }

    virtual Status argmax_reduce(int rank, const TpArgmaxInvocation& invocation) {
        (void)rank;
        (void)invocation;
        return Status::unsupported("argmax reduce is not supported", __FILE__, __LINE__);
    }

    virtual TpFineGrainedP2PView fine_grained_p2p_view(int rank) const noexcept {
        (void)rank;
        return {};
    }

    virtual bool supports_graph_capture() const noexcept { return false; }

    virtual std::size_t graph_inbox_capacity() const noexcept { return 0u; }

    virtual uint32_t graph_max_barriers() const noexcept { return 0u; }

    virtual uint64_t graph_buffer_generation() const noexcept { return 0u; }

    virtual Status record_graph_sum(int rank, uint32_t barrier_idx, uint32_t parity,
                                    const TpSumTarget& target, hipStream_t stream,
                                    bool peer_written) {
        (void)rank;
        (void)barrier_idx;
        (void)parity;
        (void)target;
        (void)stream;
        (void)peer_written;
        return Status::unsupported("graph sum is not supported", __FILE__, __LINE__);
    }

    virtual Status record_graph_argmax(int rank, uint32_t barrier_idx,
                                       const TpArgmaxInvocation& invocation) {
        (void)rank;
        (void)barrier_idx;
        (void)invocation;
        return Status::unsupported("graph argmax is not supported", __FILE__, __LINE__);
    }

    virtual Status record_graph_barrier(int rank, uint32_t barrier_idx, hipStream_t stream) {
        (void)rank;
        (void)barrier_idx;
        (void)stream;
        return Status::unsupported("graph barrier is not supported", __FILE__, __LINE__);
    }

    virtual uint32_t rank_count() const noexcept { return 0u; }
};

}  // namespace shelf::runtime
