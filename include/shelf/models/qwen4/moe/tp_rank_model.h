#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/moe/model.h>
#include <shelf/models/tp_rank_model.h>

#include <cstdint>
#include <memory>
#include <string>

namespace shelf {
namespace qwen4 {
namespace moe {

// The Qwen4-MoE family's tensor parallel rank model. The rank runtime reaches it only
// through the shelf::models::TpRankModel interface and this builder.
Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_qwen4moe_tp_rank_model(
    const shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream);

// Loads the PLE table into the process-shared cache before the rank models are created.
void prefetch_ple_table(const std::string& model_dir);
void release_prefetched_ple_table();

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
