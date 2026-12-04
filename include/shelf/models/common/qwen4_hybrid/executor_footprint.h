#pragma once

#include <shelf/models/common/qwen4_hybrid/config.h>

#include <cstddef>
#include <cstdint>

namespace shelf {
namespace qwen4_hybrid {

std::size_t mtp_grouped_executor_bytes(const Qwen4TextConfig& config,
                                       std::size_t max_batch_rows,
                                       std::uint32_t max_context_tokens,
                                       std::uint32_t local_experts = 0u) noexcept;

}
}
