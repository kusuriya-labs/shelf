#pragma once

#include <shelf/inference/scheduling/stop_tokens.h>

#include <cstdint>

namespace shelf {
namespace runtime {

struct DFlash2SpecDecoderConfig {
    uint32_t num_drafts = 7u;
    bool tree = false;
    uint32_t tree_extra = 0u;
    uint32_t tree_budget = 0u;
    bool host_token_ids = false;
    bool serial_verify = false;
    ::shelf::scheduling::StopTokens eos_tokens;
    uint32_t copy_drafts = 0u;

    uint32_t verify_drafts() const noexcept {
        return !tree && copy_drafts > num_drafts ? copy_drafts : num_drafts;
    }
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
