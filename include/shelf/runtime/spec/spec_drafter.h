#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/state_pool.h>
#include <shelf/runtime/dflash2/dflash2_spec_config.h>
#include <shelf/runtime/spec/online_ngram.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::runtime {
struct Executor;
namespace dflash2 {
struct DFlash2Executor;
struct DFlash2ContextState;
}
}

namespace shelf::runtime::spec {

enum class VerifyTopology : uint8_t {
    LinearChain = 0,
    TokenTree = 1,
};

struct TargetFeedbackRequirements {
    bool needs_normed_final_hidden = false;
    uint32_t normed_hidden_width = 0u;
    std::vector<uint32_t> layer_hidden_taps;
    bool needs_host_token_ids = false;
    bool supports_tp_sharded_propose = false;
};

struct TargetDrafterBinding {
    Executor* target_executor = nullptr;
    state::GdnStatePool* gdn_pool = nullptr;
    state::StatePoolSet* state_pools = nullptr;
    const weights::MatrixWeight* embed_tokens = nullptr;
    const weights::MatrixWeight* lm_head = nullptr;
    uint32_t hidden_size = 0u;
    uint32_t vocab_size = 0u;
    uint32_t num_layers = 0u;
    TpBatchHook* tp_hook = nullptr;
};

struct DraftProposal {
    VerifyTopology topology = VerifyTopology::LinearChain;
    uint32_t num_candidates = 0u;
    const int32_t* candidate_tokens_device = nullptr;
    const int32_t* candidate_tokens_host = nullptr;
    const int32_t* tree_parent_device = nullptr;
    const uint32_t* tree_offsets_device = nullptr;
};

struct VerifyFeedback {
    state::SequenceSlotId seq_slot = 0u;
    uint32_t accepted_count = 0u;
    int32_t bonus_token = -1;
    std::span<const int32_t> accepted_tokens_host;
    const void* normed_hidden_device = nullptr;
    std::span<const void* const> tap_hiddens_device;
};

class ISpecDrafter {
public:
    virtual ~ISpecDrafter() = default;

    virtual const char* name() const noexcept = 0;
    virtual TargetFeedbackRequirements requirements() const = 0;
    virtual uint64_t reserve_bytes(uint32_t max_concurrent_requests,
                                   uint32_t max_seq_len) const = 0;

    virtual Status initialize(gpu::GpuArena& arena,
                              hipStream_t stream,
                              const TargetDrafterBinding& target) = 0;

    virtual Status on_sequence_start(state::SequenceSlotId slot,
                                     std::span<const int32_t> prompt_tokens,
                                     hipStream_t stream) = 0;
    virtual Status on_prefix_restored(state::SequenceSlotId slot,
                                      uint32_t restored_position,
                                      const void* drafter_checkpoint,
                                      hipStream_t stream) = 0;

    virtual Result<DraftProposal> propose(state::SequenceSlotId slot,
                                          int32_t last_token,
                                          hipStream_t stream) = 0;

    virtual Status on_verify_accepted(const VerifyFeedback& feedback,
                                      hipStream_t stream) = 0;

    virtual Status on_sequence_finish(state::SequenceSlotId slot) noexcept = 0;
    virtual Status shutdown() noexcept = 0;
};

std::unique_ptr<ISpecDrafter> create_online_ngram_drafter(const OnlineNgramConfig& config);

std::unique_ptr<ISpecDrafter> create_dflash2_drafter(
    const DFlash2SpecDecoderConfig& config,
    std::vector<uint32_t> target_layer_taps,
    bool supports_tp_sharded_propose = false,
    dflash2::DFlash2Executor* draft_executor = nullptr,
    dflash2::DFlash2ContextState* context = nullptr);

}
