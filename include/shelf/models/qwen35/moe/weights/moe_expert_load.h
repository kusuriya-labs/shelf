#pragma once
#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen35/moe/weights/moe_weight_plan.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/weights/pinned_host_arena.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

namespace shelf::qwen35::moe {

// GPU-resident rank-3 expert planes of one MoE layer. `experts` is the count that stayed in
// VRAM; the rest of the rank's local experts live in the matching host planes.
struct MoeExpertGroupWeights {
    ::shelf::weights::MatrixWeight w13;
    ::shelf::weights::MatrixWeight w2;
    ::shelf::weights::MatrixWeight gate;
    ::shelf::weights::MatrixWeight up;
};

// The pinned-host mirror of the experts that left VRAM. Each plane carries the same
// per-expert geometry and batch strides as its VRAM twin; only `experts` differs.
struct MoeExpertHostPlanes {
    ::shelf::weights::MatrixWeight w13;
    ::shelf::weights::MatrixWeight w2;
    ::shelf::weights::MatrixWeight gate;
    ::shelf::weights::MatrixWeight up;
};

// Loads one layer's routed experts as two rank-3 native SoA planes: the per-expert
// canonical payloads are aggregated on the host into w13 / w2, preshuffled to the
// MXFP4 native layout once per plane (batch = experts), and uploaded as one transfer
// per plane stream. rows / cols / k_padded and the row strides of the resulting
// MatrixWeight describe one expert; codes_batch_stride_bytes and
// scales_batch_stride_bytes separate experts.
Result<MoeExpertGroupWeights> load_moe_expert_group(
    const ::shelf::quantization::bundle::QuantizedModelReader& reader,
    const MoeExpertGroupPlan& plan,
    ::shelf::gpu::GpuArena& arena,
    hipStream_t stream);

// The same load with `host_experts` of the plan's experts placed in pinned host memory
// instead of VRAM. The plan must own at least one more expert than that. `host` receives
// the mirror planes and is left untouched when `host_experts` is zero.
Result<MoeExpertGroupWeights> load_moe_expert_group(
    const ::shelf::quantization::bundle::QuantizedModelReader& reader,
    const MoeExpertGroupPlan& plan,
    ::shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    ::shelf::weights::PinnedHostArena& host_arena,
    std::uint32_t host_experts,
    MoeExpertHostPlanes& host);

}  // namespace ::shelf::qwen35::moe
