#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/weights/weight_loader.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace shelf {
namespace qwen4 {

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
    bool verify_quantized_payload_crc = false;
};

inline Result<::shelf::quantization::bundle::QuantizedModelReader> open_qwen4_quantized_model_reader(
    const std::string& model_dir,
    const std::vector<std::string>& logical_names,
    bool verify_payload_crc) {
    namespace qqb = ::shelf::quantization::bundle;
    namespace qqm = ::shelf::quantization::manifest;
    const std::filesystem::path dir(model_dir);
    if (std::filesystem::exists(dir / qqm::kQuantizedMetadataFile)) {
        return qqb::QuantizedModelReader::open(model_dir, verify_payload_crc);
    }
    auto source = qqb::synthesize_hf_quantized_source(model_dir, logical_names, verify_payload_crc);
    if (!source.ok()) return source.status();
    return qqb::QuantizedModelReader::open_hf_source(source.release(), verify_payload_crc);
}

inline Result<Qwen4RankReader> open_qwen4_rank_reader(
    const std::string& model_dir, const Qwen4TextConfig& config,
    const weights::TensorPartitionPlan& plan, const Qwen4RankReaderRequest& request) {
    std::vector<std::string> names =
        rank_logical_names_for(config, request.load_mtp, request.mtp_only);
    auto reader_result = open_qwen4_quantized_model_reader(
        model_dir, names, request.verify_quantized_payload_crc);
    if (!reader_result.ok()) return reader_result.status();
    Qwen4RankReader opened(reader_result.release(), std::move(names));
    opened.weight_options.partition_plan = &plan;
    return opened;
}

}
}
