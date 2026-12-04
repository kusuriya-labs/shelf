#include <shelf/runtime/executor_footprint.h>
#include <shelf/runtime/exl3_dense_workspace.h>

#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <shelf/kernels/optimized/radix_topn.h>
#include <shelf/kernels/optimized/sampling_limits.h>
#include <shelf/kernels/optimized/qsa.h>

#include <algorithm>

namespace shelf {
namespace runtime {

namespace {

constexpr std::size_t kAlignBytes = 256u;

constexpr std::size_t kProgramValuesPerFullRow = 44u;

constexpr std::size_t kScratchFloats = 3145728u;

std::size_t align_up(std::size_t bytes) noexcept {
    return ((bytes + kAlignBytes - 1u) / kAlignBytes) * kAlignBytes;
}

}  // namespace

std::size_t padded_row_count(std::uint32_t max_batch_rows) noexcept {
    std::size_t rows = max_batch_rows;
    auto bucket = ::shelf::runtime::resolve_row_bucket(max_batch_rows);
    if (bucket.ok()) {
        const std::uint32_t limit = ::shelf::runtime::row_bucket_limit(bucket.value());
        if (limit > rows) {
            rows = limit;
        }
    }
    return rows;
}

std::size_t executor_reserve_bytes(const shelf::qwen_hybrid::QwenHybridConfig& text_config,
                                          std::size_t ffn_intermediate_size,
                                          const ExecutorConfig& config,
                                          std::size_t tp_size,
                                          bool exl3_linear_workspace,
                                          bool qsa_workspace) noexcept {
    if (tp_size == 0u) {
        tp_size = 1u;
    }
    const std::size_t hidden = text_config.hidden_size != 0u ? text_config.hidden_size : 1u;
    const std::size_t vocab = text_config.vocab_size != 0u ? text_config.vocab_size : 1u;
    const std::size_t padded_vocab = ((vocab + 127u) / 128u) * 128u;
    const std::size_t logits_width = ((padded_vocab + 3u) / 4u) * 4u;
    const std::size_t rows = padded_row_count(config.max_batch_rows);
    const std::size_t requests =
        config.max_scheduled_requests != 0u ? config.max_scheduled_requests : 1u;

    std::size_t output_rows = config.max_scheduled_output_rows > requests
        ? config.max_scheduled_output_rows
        : requests;
    if (output_rows > config.max_batch_rows) {
        output_rows = config.max_batch_rows;
    }

    std::size_t total = 0u;

    const std::size_t intermediate = ffn_intermediate_size != 0u ? ffn_intermediate_size : hidden;
    const std::size_t full_span = hidden + intermediate;
    const std::size_t rank_span = hidden + intermediate / tp_size;
    const std::size_t values_per_row =
        std::max<std::size_t>(1u, kProgramValuesPerFullRow * rank_span / full_span);
    total += align_up(values_per_row * rows * hidden * sizeof(bf16_t));
    total += align_up(kScratchFloats * sizeof(float));
    total += align_up(::shelf::execution::kDecodeAttnPartialBytes);
    if (exl3_linear_workspace) {
        total += exl3_workspace_bytes(rows, config.exl3_linear_shape).total();
    }
    if (qsa_workspace) {
        total += ::shelf::kernel::qsa_select_workspace_bytes();
    }

    total += align_up(rows * sizeof(int32_t));
    total += align_up(output_rows * hidden * sizeof(bf16_t));
    total += align_up(output_rows * logits_width * sizeof(float));
    total += align_up(output_rows * sizeof(int32_t));

    total += align_up(output_rows * ::shelf::kernel::kSamplingMaxTopK * sizeof(int32_t));
    total += align_up(output_rows * ::shelf::kernel::kSamplingMaxTopK * sizeof(float));
    total += align_up(::shelf::kernel::dflash2_radix_topn_scratch_bytes(
        static_cast<std::uint32_t>(output_rows),
        ::shelf::kernel::dflash2_radix_default_partitions(static_cast<std::uint32_t>(vocab)),
        static_cast<std::uint32_t>(vocab)));
    total += align_up(output_rows * sizeof(std::uint32_t));

    const std::size_t taps = config.target_hidden_tap_count;
    total += align_up((1u + taps) * rows * hidden * sizeof(bf16_t));
    if (config.emit_normed_token_hidden) {
        const std::size_t normed_width =
            config.normed_token_hidden_width != 0u ? config.normed_token_hidden_width : hidden;
        total += align_up(rows * normed_width * sizeof(bf16_t));
    }
    if (config.external_hidden_input) {
        const std::size_t ext_width =
            config.external_hidden_width != 0u ? config.external_hidden_width : hidden;
        total += align_up(rows * ext_width * sizeof(bf16_t));
    }
    if (config.external_mask_bytes != 0u) {
        total += align_up(rows * config.external_mask_bytes);
    }

    const std::size_t out_cap = std::max(requests, rows);
    total += align_up(3u * rows * sizeof(std::uint32_t));
    total += align_up(requests * 3u * sizeof(::shelf::runtime::DeviceRequestDescriptor));
    total += align_up(out_cap * sizeof(std::uint32_t));
    total += align_up(out_cap * sizeof(::shelf::runtime::DeviceSamplingParams));
    total += align_up(3u * sizeof(::shelf::runtime::DeviceBatchContext));

    total += align_up(sizeof(std::uint32_t));
    if (config.loop_depth > 1u && config.loop_cd_alpha != 0.0f &&
        config.loop_gate == LoopGateMode::Think) {
        total += align_up(std::max<std::size_t>(requests, 64u) * sizeof(std::uint32_t));
        total += align_up(rows * sizeof(std::uint32_t));
    }
    const std::size_t rotary_dim = static_cast<std::size_t>(
        static_cast<double>(text_config.attention_head_dim) * text_config.partial_rotary_factor);
    total += align_up(std::max<std::size_t>(32u, rotary_dim / 2u) * sizeof(double));
    return total;
}

}  // namespace runtime
}  // namespace shelf
