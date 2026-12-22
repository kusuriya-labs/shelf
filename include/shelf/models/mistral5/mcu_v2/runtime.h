#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/mcu_v2/abi.h>
#include <shelf/models/mistral5/kernels/mtp.h>
#include <shelf/models/mistral5/state/residency.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>
#include <shelf/components/spec/speculative_budget.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shelf::mistral5::mcu_v2 {

enum class M5PlanKind : std::uint32_t {
    Ar = 0u,
    SingleSlotMtp = 1u,
    BatchedMtp = 2u,
};

struct M5McuPlanKey {
    std::uint32_t rows = 0u;
    std::uint32_t num_lanes = 0u;
    bool batched = false;
    bool sparse_topk_active = false;
    bool dcp_packed_topk = false;
    std::uint32_t sampling_mode = kM5SamplingModeGreedy;
    std::uint32_t plan_kind = static_cast<std::uint32_t>(M5PlanKind::Ar);
    bool mtp_sparse_topk = false;
    bool use_top2_margin = false;
    std::uint32_t max_k = 0u;

    bool operator==(const M5McuPlanKey&) const noexcept = default;
};

struct M5McuPlanKeyHash {
    std::size_t operator()(const M5McuPlanKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.rows);
        h = (h * 1315423911ull) ^ static_cast<std::size_t>(k.num_lanes);
        h = (h * 1315423911ull) ^ static_cast<std::size_t>(k.sampling_mode);
        h = (h * 1315423911ull) ^ static_cast<std::size_t>(k.plan_kind);
        h = (h * 1315423911ull) ^ static_cast<std::size_t>(k.max_k);
        h = (h * 1315423911ull) ^ static_cast<std::size_t>(
            (k.batched ? 1u : 0u) |
            (k.sparse_topk_active ? 2u : 0u) |
            (k.dcp_packed_topk ? 4u : 0u) |
            (k.mtp_sparse_topk ? 8u : 0u) |
            (k.use_top2_margin ? 16u : 0u));
        return h;
    }
};

struct M5McuStats {
    std::uint64_t epochs = 0u;
    std::uint64_t burst_steps = 0u;
    std::uint64_t mtp_epochs = 0u;
    std::uint64_t mtp_rounds = 0u;
    std::uint64_t sampling_epochs = 0u;
    std::uint64_t kicks = 0u;
    std::uint64_t plan_builds = 0u;
    std::uint64_t plan_hits = 0u;
    std::uint64_t fallbacks = 0u;
    std::uint32_t active_variants = 0u;
    std::uint64_t vram_bytes_per_rank = 0u;
    bool shared_wgp = false;
};

struct M5HsacoSymbolEntry {
    std::uint32_t module_index = 0u;
    std::string mangled_name;
};

struct M5SingleMtpRecordedSubplans {
    std::array<std::vector<runtime::gpu_mcu::RecordedKernelLaunch>, 4u> draft0;
    std::array<std::vector<runtime::gpu_mcu::RecordedKernelLaunch>, 2u> draft_next;
    std::array<std::vector<runtime::gpu_mcu::RecordedKernelLaunch>, 3u> verify;
};

struct M5BatchMtpRecordedSubplans {
    std::vector<std::pair<std::uint32_t, std::vector<runtime::gpu_mcu::RecordedKernelLaunch>>> d1_buckets;
    std::array<std::vector<runtime::gpu_mcu::RecordedKernelLaunch>, 2u> draft_next;
    std::array<std::vector<runtime::gpu_mcu::RecordedKernelLaunch>, 3u> verify;
    std::vector<runtime::gpu_mcu::RecordedKernelLaunch> scatter_prev_hidden;
};

struct M5SingleMtpExecParams {
    Mistral5StepDescriptor init_step_desc{};
    std::uint32_t pending_cnt = 1u;
    std::int32_t pending_token = 0;
    std::uint32_t planned_k = 1u;
    std::uint32_t cur_seq = 0u;
    std::uint32_t committed_mtp_len = 0u;
    std::uint32_t stop_seq_limit = 0u;
    std::uint32_t max_remaining_tokens = 1u;
    std::uint32_t max_draft_cap = 3u;
    std::uint32_t verify_budget_cap = 0u;
    std::uint32_t dsa_topk = 0u;
    std::uint32_t mtp_dsa_topk = 0u;
    std::uint32_t burst_rounds_limit = 1u;
    bool gdp_enabled = true;
    bool ignore_eos = false;
    std::int32_t eos_token_id = 2;
    DynKPolicyConfig dyn_k_policy{};
    runtime::SpecSessionBudgetState budget_state{};
    std::uint32_t sampling_mode = kM5SamplingModeGreedy;
    M5GumbelDynParams gumbel_params{};
};

struct M5BatchMtpExecParams {
    Mistral5BatchDescriptor init_d1_desc{};
    std::uint32_t num_lanes = 1u;
    std::uint32_t planned_k = 1u;
    std::uint32_t burst_rounds_limit = 1u;
    std::uint32_t ignore_eos_mask = 0u;
    std::int32_t eos_token_id = 2;
    bool gdp_enabled = true;
    std::uint32_t max_batch_rows = kMistral5MaxBatchRows;
    std::uint32_t max_draft_cap = 3u;
    std::uint32_t verify_budget_cap = 0u;
    DynKPolicyConfig dyn_k_policy{};
    runtime::SpecSessionBudgetState lane0_budget_state{};
    std::array<std::uint32_t, kM5CtrlMaxLanes> lane_slot{};
    std::array<std::uint32_t, kM5CtrlMaxLanes> lane_seq_len{};
    std::array<std::uint32_t, kM5CtrlMaxLanes> lane_committed_mtp_len{};
    std::array<std::uint32_t, kM5CtrlMaxLanes> lane_seq_limit{};
    std::array<std::uint32_t, kM5CtrlMaxLanes> lane_max_remaining{};
    std::array<std::uint32_t, kM5CtrlMaxLanes> lane_gdp_ring_idx{};
    std::array<std::uint32_t, kM5CtrlMaxLanes> lane_pending_cnt{};
    std::array<std::int32_t, kM5CtrlMaxLanes> lane_pending_token{};
    std::uint32_t sampling_mode = kM5SamplingModeGreedy;
    M5GumbelDynParams gumbel_params{};
};

std::unordered_map<std::string, M5HsacoSymbolEntry> build_m5_hsaco_symbol_catalog();

class Mistral5McuV2Runtime {
public:
    static Result<std::unique_ptr<Mistral5McuV2Runtime>> create(const Residency& residency);
    ~Mistral5McuV2Runtime() noexcept;

    Mistral5McuV2Runtime(const Mistral5McuV2Runtime&) = delete;
    Mistral5McuV2Runtime& operator=(const Mistral5McuV2Runtime&) = delete;

    Status shutdown() noexcept;

    bool available() const noexcept;
    bool poisoned() const noexcept;
    bool safe_to_free() const noexcept;
    void invalidate_top_p_plans() noexcept;
    std::uint32_t configured_max_burst_steps() const noexcept;

    bool has_plan(std::uint32_t rank, const M5McuPlanKey& key) const noexcept;
    Status build_and_cache_plan(
        std::uint32_t rank,
        const M5McuPlanKey& key,
        const RankResidency& rr,
        const std::vector<runtime::gpu_mcu::RecordedKernelLaunch>& recorded,
        const std::vector<runtime::gpu_mcu::RecordedKernelLaunch>& top_p_prep_recorded = {},
        const float* top_p_full_logits = nullptr);

    Status build_and_cache_single_mtp_plan(
        std::uint32_t rank,
        const M5McuPlanKey& key,
        const RankResidency& rr,
        const M5SingleMtpRecordedSubplans& subplans);

    Status build_and_cache_batch_mtp_plan(
        std::uint32_t rank,
        const M5McuPlanKey& key,
        const RankResidency& rr,
        const M5BatchMtpRecordedSubplans& subplans);

    Status execute_single_slot(
        std::uint32_t rank,
        const M5McuPlanKey& key,
        const RankResidency& rr,
        const Mistral5StepDescriptor& init_desc,
        std::uint32_t dsa_topk,
        std::uint32_t burst_limit,
        bool ignore_eos,
        std::int32_t eos_token_id,
        bool sync_hip_stream,
        M5McuHostOutput& out_result,
        const M5GumbelDynParams* gumbel_params = nullptr);

    Status execute_batch(
        std::uint32_t rank,
        const M5McuPlanKey& key,
        const RankResidency& rr,
        const Mistral5BatchDescriptor& init_desc,
        std::uint32_t burst_limit,
        std::uint32_t ignore_eos_mask,
        std::int32_t eos_token_id,
        bool sync_hip_stream,
        M5McuHostOutput& out_result,
        const M5GumbelDynParams* gumbel_params = nullptr);

    Status execute_single_mtp(
        std::uint32_t rank,
        const M5McuPlanKey& key,
        const RankResidency& rr,
        const M5SingleMtpExecParams& params,
        bool sync_hip_stream,
        M5McuHostOutput& out_result);

    Status execute_batch_mtp(
        std::uint32_t rank,
        const M5McuPlanKey& key,
        const RankResidency& rr,
        const M5BatchMtpExecParams& params,
        bool sync_hip_stream,
        M5McuHostOutput& out_result);

    void record_fallback() noexcept;
    M5McuStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Mistral5McuV2Runtime(std::unique_ptr<Impl> impl);
};

bool resolve_mistral5_mcu_env_enabled(Mistral5McuMode mode = Mistral5McuMode::Auto) noexcept;

}
