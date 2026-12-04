#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/models/common/qwen4_hybrid/logical_names.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/weights/weight_loader.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shelf {
namespace qwen4_hybrid {

// The checkpoint-opening half of one rank load, which both contracts perform identically:
// ask for the logical tensor names this rank needs and open the quantized reader. The
// caller keeps the parsed config it already validated, and passes its own option struct's
// resolved fields so this header does not depend on either family's options type.
struct Qwen4RankReader {
    Qwen4RankReader(::shelf::quantization::bundle::QuantizedModelReader opened_reader,
                    std::vector<std::string> requested_names)
        : reader(std::move(opened_reader)), names(std::move(requested_names)) {}

    ::shelf::quantization::bundle::QuantizedModelReader reader;
    weights::WeightLoadOptions weight_options;
    std::vector<std::string> names;
};

struct Qwen4RankReaderRequest {
    bool load_mtp = false;
    bool mtp_only = false;
    bool mtp_split = false;
    bool verify_quantized_payload_crc = false;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    runtime::PipelineStage stage;
};

inline Result<Qwen4RankReader> open_qwen4_rank_reader(
    const std::string& model_dir, const Qwen4TextConfig& config,
    const weights::TensorPartitionPlan& plan, const Qwen4RankReaderRequest& request) {
    std::vector<std::string> names =
        rank_logical_names_for(config, request.load_mtp, request.mtp_only, request.stage,
                               request.ep_size, request.ep_rank, request.mtp_split);
    auto reader_result = qwen_hybrid::open_quantized_model_reader(
        model_dir, names, request.verify_quantized_payload_crc);
    if (!reader_result.ok()) return reader_result.status();
    Qwen4RankReader opened(reader_result.release(), std::move(names));
    opened.weight_options.partition_plan = &plan;
    return opened;
}

}  // namespace qwen4_hybrid
}  // namespace shelf
