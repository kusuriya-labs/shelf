#pragma once

#include <cstdint>
#include <vector>

namespace shelf::runtime {

struct SpecVerifyResult {
    uint32_t num_drafts = 0u;
    uint32_t num_accepted_drafts = 0u;
    uint32_t first_reject_index = 0xFFFFFFFFu;
    bool correction_valid = false;
    int32_t correction_token = -1;
    bool bonus_token_valid = false;
    int32_t bonus_token = -1;
    uint32_t num_emitted_tokens = 0u;
    std::vector<int32_t> emitted_tokens;
    uint32_t num_committed_target_tokens = 0u;
    uint32_t num_mtp_drafts = 0xFFFFFFFFu;
};

}
