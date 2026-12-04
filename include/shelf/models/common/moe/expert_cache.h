#pragma once

#include <shelf/core/memory/tensor.h>
#include <shelf/core/pcie_budget.h>
#include <shelf/core/status.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace shelf {
namespace moe {

// One routed-expert weight plane: a contiguous per-expert batch in VRAM plus an optional
// pinned-host mirror for the experts kept off device.
struct ExpertPlane {
    const weights::MatrixWeight* vram = nullptr;
    const weights::MatrixWeight* host = nullptr;
};

struct ExpertLayer {
    std::vector<ExpertPlane> planes;
};

// What an expert cache needs from a model, independent of which family loaded it. A family
// fills this from its own weight structs; the cache addresses every plane as a batch of
// per-expert payloads. `host` stays null and `host_experts` stays zero when the model keeps
// every expert in VRAM.
struct ExpertResidency {
    std::vector<ExpertLayer> layers;
    std::uint32_t vram_experts = 0;
    std::uint32_t host_experts = 0;
    const gpu::Tensor* slot_map = nullptr;
    const gpu::Tensor* route_freq = nullptr;
};

// Frequency-driven residency for routed experts.
//
// The loader leaves `vram_experts` experts in VRAM and `host_experts` in pinned host
// memory. This cache swaps their contents between the two pools between steps. The
// grouped GEMM uses the slot map (>= 0 VRAM slot, -1 - slot host slot); the host plane
// is read over PCIe for misses, so the cache never runs a CPU matmul.
//
// A batch whose routes exceed layers * experts carries the whole pending swap plan in
// that step, so a re-placement finishes while prefill-class work still amortizes the
// PCIe traffic. Smaller steps drain the plan at `budget_` moves and within the PCIe
// share, which keeps swap latency off the decode critical path once the plan is empty.
class ExpertCache {
public:
    static std::unique_ptr<ExpertCache> create(const ExpertResidency& residency);

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ~ExpertCache();

    bool enabled() const noexcept { return residency_.host_experts != 0u; }

    Status step(hipStream_t stream);

    std::uint64_t routes() const noexcept { return routes_; }
    std::uint64_t hits() const noexcept { return hits_; }

private:
    explicit ExpertCache(const ExpertResidency& residency);

    struct Move {
        std::uint32_t layer = 0;
        std::uint32_t host_slot = 0;
        std::uint32_t vram_slot = 0;
        std::uint64_t score = 0;
    };

    Status swap_batch(const Move* moves, std::size_t count, hipStream_t stream);
    Status prepare_stage(std::size_t count);
    std::uint64_t swap_bytes() const;
    void plan();
    void log_oracle() const;

    ExpertResidency residency_;
    std::uint32_t layers_ = 0;
    std::uint32_t vram_experts_ = 0;
    std::uint32_t host_experts_ = 0;
    std::uint32_t experts_ = 0;
    std::uint32_t budget_ = 64;
    std::uint32_t min_gain_ = 150;
    std::uint32_t rebalance_steps_ = 4;
    std::uint32_t decay_at_ = 4096;
    std::uint32_t log_interval_ = 64;
    std::uint64_t rebalance_routes_ = 0;
    std::uint64_t next_rebalance_routes_ = 0;
    std::uint64_t last_plan_step_ = 0;
    shelf::PcieBudget pcie_{0.25, 25.0};
    bool oracle_ = false;

    std::vector<Move> pending_;
    std::size_t pending_head_ = 0;

    struct StagePlane {
        void* codes = nullptr;
        void* scales = nullptr;
        void* ref = nullptr;
    };
    std::vector<StagePlane> stage_;
    std::vector<std::vector<std::size_t>> stage_bytes_;
    std::size_t stage_count_ = 0;

    std::vector<std::uint32_t> freq_acc_;
    std::vector<std::uint32_t> step_freq_;
    std::vector<std::int32_t> map_host_;
    std::vector<std::int32_t> vram_expert_;
    std::vector<std::int32_t> host_expert_;

    std::uint64_t step_ = 0;
    std::uint64_t routes_ = 0;
    std::uint64_t hits_ = 0;
    std::uint64_t swaps_ = 0;
};

}  // namespace moe
}  // namespace shelf
