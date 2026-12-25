#pragma once

#include <shelf/core/status.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf::runtime {
class DFlash2SessionPool;
struct DFlash2GdnRankBinding;
struct DFlash2SpecBatchContext;
struct DFlash2SpecWorkspace;
namespace dflash2 {
struct DFlash2Executor;
}
}

namespace shelf::engine {

struct MuseKvForkDFlash2Binding {
    runtime::dflash2::DFlash2Executor* executor = nullptr;
    runtime::DFlash2SessionPool* sessions = nullptr;
    runtime::DFlash2SpecBatchContext* batch_context = nullptr;
    runtime::DFlash2SpecWorkspace* step_workspace = nullptr;
    const std::vector<runtime::DFlash2GdnRankBinding>* rank_bindings = nullptr;
    uint32_t num_drafts = 15u;
    bool adaptive = true;
    uint32_t spec_verify_budget = 0u;
};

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
    bool use_dflash2 = true;
    uint32_t crystal_fork_step = 2400u;
    float crystal_keep_ratio = 0.10f;
    uint32_t crystal_w_keep = 192u;
    uint32_t crystal_w_obs = 64u;
    float crystal_mass_bias_scale = 1.0f;
    uint32_t repeat_ngram = 32u;
    uint32_t repeat_hits = 64u;
    float repeat_max_unique_4gram_ratio = 0.40f;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0u;
    float post_thinking_temperature = -1.0f;
    bool crystal_same_seed = false;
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
    MuseKvForkDFlash2Binding dflash2{};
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
    bool dflash_used = false;
    bool dflash_gear_shifted = false;
    uint32_t dflash_tokens = 0u;
    double dflash_ms = 0.0;
    uint32_t restored_tokens = 0u;
    uint32_t post_fork_dflash_rounds = 0u;
    uint32_t post_fork_dflash_accepted = 0u;
    uint32_t post_fork_dflash_drafted = 0u;
    uint32_t post_fork_dflash_tokens = 0u;
    uint32_t winner_index = 0u;
    std::string selection_reason;
    std::vector<MuseKvForkBranchResult> branches;
};

bool muse_kv_fork_check_repeat_kill(
    const std::vector<int32_t>& gen,
    uint32_t ngram,
    uint32_t hits_threshold,
    float max_unique_4gram_ratio,
    uint32_t& streak) noexcept;

}
