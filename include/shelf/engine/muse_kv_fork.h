#pragma once

#include <shelf/core/status.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf::engine {

struct MuseKvForkConfig {
    uint32_t max_branches = 4u;
    uint32_t min_fork_step = 48u;
    uint32_t max_fork_step = 1024u;
    float margin_threshold = 0.90f;
    float spread_threshold = 5.0f;
    bool fallback_fork_at_max_step = true;
    uint32_t diverge_steps = 8u;
    float diverge_temp = 0.55f;
    bool think_temp_ladder = true;
    std::vector<float> branch_think_temps = {0.0f, 0.45f, 0.65f, 0.85f};
    uint32_t stop_answer_reserve = 1024u;
    bool asymmetric_crystal = false;
    uint32_t crystal_fork_step = 2400u;
    float crystal_keep_ratio = 0.10f;
    uint32_t crystal_w_keep = 192u;
    uint32_t crystal_w_obs = 64u;
    float crystal_mass_bias_scale = 1.0f;
    uint32_t repeat_ngram = 16u;
    uint32_t repeat_hits = 12u;
    uint64_t seed = 42u;
};

struct MuseKvForkRequest {
    std::vector<int32_t> input_ids;
    uint32_t max_new_tokens = 4096u;
    std::vector<int32_t> structural_boundary_ids;
    std::vector<int32_t> judge_prompt_ids;
    std::vector<int32_t> judge_yes_ids;
    std::vector<int32_t> judge_no_ids;
    MuseKvForkConfig config{};
};

struct MuseKvForkBranchResult {
    std::vector<int32_t> generated_ids;
    std::string finish_reason;
    bool killed = false;
    bool truncated = false;
    int32_t fork_token = -1;
    float fork_token_logit = 0.0f;
    float judge_score = 0.0f;
    float judge_logit_no = 0.0f;
    float judge_logit_yes = 0.0f;
    bool judged = false;
    uint32_t think_tokens = 0u;
    uint32_t user_tokens = 0u;
};

struct MuseKvForkResult {
    bool forked = false;
    uint32_t fork_step = 0u;
    float fork_margin = 0.0f;
    std::string fork_reason;
    double fork_ms = 0.0;
    double judge_ms = 0.0;
    double total_ms = 0.0;
    double crystal_kept_mass_ratio = 0.0;
    uint32_t crystal_dropped_count = 0u;
    uint32_t winner_index = 0u;
    std::string selection_reason;
    std::vector<MuseKvForkBranchResult> branches;
};

}
