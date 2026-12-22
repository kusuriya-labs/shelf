#pragma once

#include <shelf/inference/scheduling/stop_tokens.h>

#include <algorithm>
#include <cstdint>

namespace shelf {
namespace runtime {

struct DFlash2SpecDecoderConfig {
    uint32_t num_drafts = 7u;
    bool tree = false;
    bool adaptive_tree = false;
    uint32_t tree_extra = 0u;
    uint32_t tree_budget = 0u;
    bool host_token_ids = false;
    bool serial_verify = false;
    ::shelf::scheduling::StopTokens eos_tokens;
    uint32_t copy_drafts = 0u;
    bool sampled_ids_only = false;

    uint32_t verify_drafts() const noexcept {
        return !tree && copy_drafts > num_drafts ? copy_drafts : num_drafts;
    }
    uint32_t history_rows() const noexcept {
        const uint32_t base = verify_drafts() + (tree ? 1u + tree_extra : 0u);
        return tree && tree_budget > base ? tree_budget : base;
    }

    uint32_t state_history_rows() const noexcept {
        return std::max({history_rows(), verify_drafts() + 1u, tree_budget});
    }

    uint32_t compact_log_rows() const noexcept;
};

struct GdnChainCommit {
    bool restore_anchor;
    uint32_t replay_rows;
};

constexpr GdnChainCommit gdn_chain_commit(bool deferred, uint32_t drafts, uint32_t accepted) {
    const bool partial = accepted < drafts;
    return {!deferred && partial, deferred || partial ? accepted + 1u : 0u};
}

}  // namespace runtime
}  // namespace shelf
