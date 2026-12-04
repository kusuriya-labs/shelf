#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/common/qwen_hybrid/layer_weights.h>
#include <shelf/models/common/qwen_hybrid/model_weights.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/weights/model_load_options.h>
#include <shelf/weights/weight_loader.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <string>
#include <vector>

namespace shelf {
namespace qwen_hybrid {

std::string layer_tensor_prefix(std::size_t layer);

std::vector<std::string> hf_quantized_body_names(const QwenHybridConfig& config);

std::vector<std::string> hf_quantized_layer_body_names(const QwenHybridConfig& config,
                                                       std::size_t layer);

std::vector<std::string> hf_layer_body_names(const std::string& prefix, bool is_gdn);

Result<shelf::quantization::bundle::QuantizedModelReader> open_quantized_model_reader(
    const std::string& model_dir,
    const std::vector<std::string>& logical_names,
    bool verify_payload_crc);

Status load_hybrid_model_level_quantized(
    const shelf::quantization::bundle::QuantizedModelReader& reader,
    const QwenHybridConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const ::shelf::weights::ModelLoadOptions& options,
    HybridModelLevelWeights& weights);

Status load_hybrid_layer_body_quantized(
    gpu::GpuArena& arena,
    hipStream_t stream,
    const shelf::quantization::bundle::QuantizedModelReader& reader,
    const QwenHybridConfig& config,
    std::size_t layer,
    const ::shelf::weights::ModelLoadOptions& options,
    HybridLayerWeights& w);

Status load_hybrid_layer_body_quantized_at(
    gpu::GpuArena& arena,
    hipStream_t stream,
    const shelf::quantization::bundle::QuantizedModelReader& reader,
    const std::string& prefix,
    bool is_gdn,
    const ::shelf::weights::ModelLoadOptions& options,
    HybridLayerWeights& w);

}  // namespace qwen_hybrid
}  // namespace shelf
