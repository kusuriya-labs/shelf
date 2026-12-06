#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/pinned_host_arena.h>
#include <shelf/weights/weight_store.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace shelf::weights {

class IQuantCodec {
public:
    virtual ~IQuantCodec() = default;

    virtual quantization::WeightFormat format() const noexcept = 0;

    virtual Result<MatrixWeight> load_matrix(
        const quantization::bundle::QuantizedTensorView& view,
        const PlacementPolicy& policy,
        gpu::GpuArena& arena,
        PinnedHostArena* host_arena,
        hipStream_t stream) const = 0;

    virtual Result<ExpertGroupWeights> load_expert_group(
        const std::vector<quantization::bundle::QuantizedTensorView>& primary_views,
        const std::vector<quantization::bundle::QuantizedTensorView>* fused_second_views,
        const ExpertGroupLoadRequest& req,
        gpu::GpuArena& arena,
        PinnedHostArena* host_arena,
        hipStream_t stream) const = 0;

    virtual FormatWorkspaceRequirement workspace_requirement(
        const MatrixWeight& weight,
        uint32_t max_batch_rows) const noexcept = 0;
};

const IQuantCodec& quant_codec_for(quantization::WeightFormat format) noexcept;

}
