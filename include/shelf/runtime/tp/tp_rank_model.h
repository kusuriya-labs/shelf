#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/model_geometry.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/tp/tensor_parallel_context.h>
#include <shelf/weights/matrix_weight.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace shelf {
namespace runtime {

class TpRankModel {
public:
    TpRankModel(const TpRankModel&) = delete;
    TpRankModel& operator=(const TpRankModel&) = delete;
    virtual ~TpRankModel() = default;

    virtual const ModelGeometry& geometry() const = 0;
    virtual const TensorParallelContext& context() const = 0;
    virtual const KvGeometry& kv_geometry() const = 0;
    virtual const state::GdnStatePoolLayout& gdn_layout() const = 0;
    virtual const scheduling::StopTokens& stop_tokens() const = 0;

    virtual std::uint64_t weight_bytes() const = 0;
    virtual std::uint64_t host_pinned_bytes() const { return 0u; }
    virtual std::uint64_t host_offload_expert_bytes() const { return 0u; }
    virtual std::uint64_t host_ple_table_bytes() const { return 0u; }
    virtual std::size_t token_row_ffn_size() const = 0;
    virtual bool uses_exl3_linear() const = 0;
    virtual shelf::weights::Exl3LinearShape exl3_linear_shape() const { return {}; }
    virtual shelf::weights::Exl3LinearShape mtp_exl3_linear_shape() const { return {}; }
    virtual ::shelf::runtime::mtp::MtpDraftGeometry mtp_draft_geometry() const { return {}; }
    virtual shelf::Result<shelf::runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const shelf::runtime::mtp::MtpDrafterConfig& options) const {
        (void)options;
        return Status::unsupported("this rank has no MTP block", __FILE__, __LINE__);
    }
    virtual std::size_t prefix_capture_reserve_bytes(std::size_t) const { return 0u; }
    virtual std::size_t kv_aux_bytes_per_page(
        ::shelf::kernel::KVCacheDType, std::uint32_t) const noexcept {
        return 0u;
    }
    virtual std::size_t kv_aux_fixed_bytes(
        ::shelf::kernel::KVCacheDType, std::uint32_t, std::uint32_t) const noexcept {
        return 0u;
    }
    virtual bool uses_qsa_state() const { return false; }
    virtual std::size_t mtp_grouped_reserve_bytes(std::size_t, std::uint32_t) const { return 0u; }
    virtual std::uint32_t normed_token_hidden_width() const { return 0u; }

    // The neutral definition this rank compiles. One family producer feeds it, so the rank
    // runtime only forwards it to the shared compiler.
    virtual shelf::Result<ModelDefinition> build_model_definition(
        const ExecutorConfig& config) const = 0;

    virtual const shelf::weights::MatrixWeight* lm_head() const { return nullptr; }
    virtual const shelf::weights::MatrixWeight* embed_tokens() const { return nullptr; }
    virtual const shelf::weights::MatrixWeight* replicated_lm_head() const { return nullptr; }
    virtual const shelf::weights::MatrixWeight* replicated_embed_tokens() const { return nullptr; }
    virtual const shelf::weights::MatrixWeight* dflash_target_head() const { return nullptr; }
    virtual bool mtp_uses_per_rank_input() const { return false; }

protected:
    TpRankModel() = default;
};

}  // namespace runtime
}  // namespace shelf
