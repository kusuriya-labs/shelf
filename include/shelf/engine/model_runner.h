#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/state/opaque_state_pool.h>
#include <shelf/models/model_runtime_info.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace shelf::engine {

struct MmPayloadHostData;

namespace tp {
class P2pRingGroup;
}

struct BatchSamplingView {
    const scheduling::SamplingConfig* per_seq_configs = nullptr;
    const std::uint32_t* const* per_seq_grammar_bitmasks = nullptr;
    const std::uint64_t* per_seq_rng_seeds = nullptr;
    std::uint32_t num_seqs = 0u;
    bool allow_fused_gpu_sampling = true;
};

struct StepBatch {
    const std::uint32_t* slot_ids = nullptr;
    const std::int32_t* token_ids = nullptr;
    const std::uint32_t* positions = nullptr;
    const std::uint32_t* seq_offsets = nullptr;
    std::uint32_t num_seqs = 0u;
    std::uint32_t total_tokens = 0u;
    bool is_decode_only = false;
    const BatchSamplingView* sampling = nullptr;
    const MmPayloadHostData* mm_payload = nullptr;
    const void* model_ext_options = nullptr;
};

struct TreeVerifySpec {
    const std::uint32_t* parent_indices = nullptr;
    std::uint32_t tree_nodes = 0u;
};

struct StepOutput {
    float* logits_device = nullptr;
    std::int32_t* sampled_tokens_host = nullptr;
    std::uint32_t num_output_rows = 0u;
    bool already_sampled = false;
};

struct CommitPlan {
    const std::uint32_t* slot_ids = nullptr;
    const std::uint32_t* accepted_draft_counts = nullptr;
    const std::uint32_t* new_seq_lengths = nullptr;
    std::uint32_t num_seqs = 0u;
};

struct RunnerCapabilities {
    bool supports_speculative_decode = false;
    bool supports_tree_verify = false;
    bool supports_fused_sampling = false;
    bool supports_prefix_state_snapshot = false;
    bool supports_multimodal = false;
    std::uint32_t max_tp_size = 1u;
};

struct RunnerOpenConfig {
    std::string model_dir;
    std::vector<int> devices = {0};
    std::uint32_t max_seq_len = 0u;
    std::uint32_t max_concurrent_requests = 4u;
    std::uint32_t page_tokens = 16u;
    std::size_t arena_bytes = 0u;
    std::string kv_cache_dtype = "auto";
    bool enable_prefix_cache = true;
    bool enable_mtp = false;
    std::uint32_t mtp_drafts = 0u;
    const void* ext_options = nullptr;
};

class IModelRunner {
 public:
    virtual ~IModelRunner() = default;

    virtual const models::ModelRuntimeInfo& runtime_info() const noexcept = 0;
    virtual RunnerCapabilities capabilities() const noexcept = 0;
    virtual std::vector<state::StateSlotSpec> state_specs() const = 0;

    virtual Status bind_resources(
        state::OpaqueStatePool* state_pool,
        tp::P2pRingGroup* p2p_ring,
        std::span<const int> devices) = 0;
    virtual Status shutdown() noexcept = 0;

    virtual Status forward_step(
        const StepBatch& batch,
        StepOutput& output) = 0;

    virtual Status draft_propose(
        const StepBatch& batch,
        std::uint32_t num_draft_tokens,
        std::int32_t* out_draft_tokens_host) {
        (void)batch;
        (void)num_draft_tokens;
        (void)out_draft_tokens_host;
        return Status::unsupported("IModelRunner: no built-in drafter", __FILE__, __LINE__);
    }

    virtual Status verify_batch(
        const StepBatch& batch,
        const TreeVerifySpec* tree,
        StepOutput& output) {
        (void)tree;
        return forward_step(batch, output);
    }

    virtual Status commit_or_rollback(const CommitPlan& plan) {
        (void)plan;
        return Status::make_ok();
    }

    virtual Status export_slot_state(
        std::uint32_t slot_id,
        std::vector<std::uint8_t>& out_blob) {
        (void)slot_id;
        out_blob.clear();
        return Status::make_ok();
    }

    virtual Status import_slot_state(
        std::uint32_t slot_id,
        std::span<const std::uint8_t> blob) {
        (void)slot_id;
        (void)blob;
        return Status::make_ok();
    }
};

}
