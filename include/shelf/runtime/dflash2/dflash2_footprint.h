#pragma once

#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/runtime/dflash2/dflash2_reserve.h>

#include <shelf/weights/matrix_weight.h>
#include <cstddef>
#include <cstdint>

namespace shelf {
namespace runtime {

using ::shelf::runtime::DFlash2Footprint;

std::size_t dflash2_coarse_head_bytes(const weights::MatrixWeight& head) noexcept;

std::size_t dflash2_codebook_bytes(const ::shelf::runtime::DFlash2Config& config,
                                   bool int8_w32) noexcept;

bool dflash2_prefill_rows(const ::shelf::runtime::DFlash2Config& config, uint32_t tp,
                          const char* value, uint32_t& rows) noexcept;

std::size_t dflash2_context_state_bytes(const ::shelf::runtime::DFlash2Config& config) noexcept;

std::size_t dflash2_spec_workspace_bytes(const DFlash2SpecDecoderConfig& config,
                                         const ::shelf::state::GdnStatePoolDeviceView& view,
                                         bool step_buffers = true,
                                         bool rec_snapshot = true) noexcept;

std::size_t dflash2_spec_workspace_bytes(const DFlash2SpecDecoderConfig& config,
                                         const ::shelf::state::GdnStatePool& pool,
                                         bool step_buffers = true,
                                         bool rec_snapshot = true) noexcept;

std::size_t dflash2_draft_scratch_bytes(const ::shelf::runtime::DFlash2Config& config,
                                        std::size_t rows,
                                        std::size_t lm_head_k,
                                        std::size_t prefill_rows = 0u,
                                        bool exl3_mul24_head = false,
                                        bool quantized_linear = true) noexcept;

std::size_t dflash2_batch_tree_metadata_bytes(std::size_t max_rows, uint32_t tree_budget) noexcept;

std::size_t dflash2_spec_batch_context_bytes(const ::shelf::state::GdnStatePoolDeviceView& view,
                                             std::size_t max_rows,
                                             uint32_t tree_budget = 0u) noexcept;

std::size_t dflash2_spec_batch_context_bytes(const ::shelf::state::GdnStatePool& pool,
                                             std::size_t max_rows,
                                             uint32_t tree_budget = 0u) noexcept;

DFlash2Footprint dflash2_footprint(const ::shelf::runtime::DFlash2Config& config,
                                   const DFlash2SpecDecoderConfig& spec_config,
                                   const ::shelf::state::GdnStatePoolDeviceView& view,
                                   std::size_t draft_weights_bytes,
                                   std::size_t lm_head_k,
                                   uint32_t sessions,
                                   std::size_t prefill_rows = 0u,
                                   bool exl3_mul24_head = false,
                                   bool quantized_linear = true,
                                   uint32_t max_concurrent_requests = 0u,
                                   const ExecutorPlan* target_plan = nullptr) noexcept;

DFlash2Footprint dflash2_footprint(const ::shelf::runtime::DFlash2Config& config,
                                   const DFlash2SpecDecoderConfig& spec_config,
                                   const ::shelf::state::GdnStatePool& pool,
                                   std::size_t draft_weights_bytes,
                                   std::size_t lm_head_k,
                                   uint32_t sessions,
                                   std::size_t prefill_rows = 0u,
                                   bool exl3_mul24_head = false,
                                   bool quantized_linear = true,
                                   uint32_t max_concurrent_requests = 0u,
                                   const ExecutorPlan* target_plan = nullptr) noexcept;

}  // namespace runtime
}  // namespace shelf
