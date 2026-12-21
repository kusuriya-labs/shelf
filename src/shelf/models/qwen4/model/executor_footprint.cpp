#include <shelf/models/qwen4/model/executor_footprint.h>

#include <shelf/kernels/types/grouped_row_shape.h>
#include <shelf/runtime/execution/moe_plan_scratch.h>

namespace shelf {
namespace qwen4 {

std::size_t mtp_grouped_executor_bytes(const Qwen4TextConfig& config,
                                       std::size_t max_batch_rows,
                                       std::uint32_t,
                                       std::uint32_t local_experts) noexcept {
    const std::uint32_t experts = local_experts != 0u
        ? local_experts
        : static_cast<std::uint32_t>(config.ffn.num_experts);
    const std::uint32_t top_k =
        static_cast<std::uint32_t>(config.ffn.num_experts_per_tok);
    const std::uint32_t inter =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size);
    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    if (experts == 0u || top_k == 0u || inter == 0u || hidden == 0u ||
        max_batch_rows == 0u) {
        return 0u;
    }
    const std::uint32_t tokens = static_cast<std::uint32_t>(max_batch_rows);
    const std::uint32_t group_rows = ::shelf::runtime::grouped_row_capacity(
        tokens, ::shelf::runtime::GroupedRowShape{experts, top_k});
    std::size_t total = static_cast<std::size_t>(group_rows) * inter * 2u * 2u;
    total += static_cast<std::size_t>(group_rows) * hidden * 2u;

    total += ::shelf::runtime::MoePlanScratch::make(tokens, experts, top_k).bytes();
    return total;
}

}
}
