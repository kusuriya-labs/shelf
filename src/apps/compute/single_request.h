#pragma once

#include <shelf/engine/compute_session.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::app {

int run_single_shot(shelf::engine::ComputeSession& runtime,
                    const std::vector<int32_t>& prompt_ids,
                    unsigned long max_new_tokens,
                    const shelf::scheduling::SamplingConfig& sampling,
                    const std::string& kv_cache_dtype,
                    const std::string& dump_logits_path,
                    const shelf::scheduling::PostThinkingSampling& post_thinking = {});

int run_mtp_shot(shelf::engine::ComputeSession& runtime,
                 const std::vector<int32_t>& prompt_ids,
                 unsigned long max_new_tokens,
                 uint32_t mtp_drafts,
                 int mtp_stats,
                 const std::string& kv_cache_dtype,
                 const shelf::scheduling::SamplingConfig& sampling,
                 const shelf::scheduling::PostThinkingSampling& post_thinking = {});

int run_dflash2_shot(shelf::engine::ComputeSession& runtime,
                     const std::vector<int32_t>& prompt_ids,
                     unsigned long max_new_tokens,
                     const ::shelf::runtime::DFlash2Config& dflash_config,
                     const std::string& dflash2_model_dir,
                     unsigned long dflash2_drafts,
                     int dflash2_stats,
                     bool adaptive,
                     bool dflash2_tree,
                     unsigned long dflash2_tree_extra,
                     unsigned long dflash2_tree_budget,
                     const std::string& kv_cache_dtype,
                     const shelf::scheduling::SamplingConfig& sampling,
                     const shelf::scheduling::PostThinkingSampling& post_thinking = {});

}  // namespace shelf::app
