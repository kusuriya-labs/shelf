#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/residency.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::mistral5 {

hipError_t launch_router_sigmoid_topk(
    const float* router_logits,
    const float* router_biases,
    std::int32_t* topk_ids,
    float* topk_weights,
    std::uint32_t rows,
    std::uint32_t num_experts,
    std::uint32_t topk,
    float routed_scale,
    RouterBiasSpace bias_space,
    hipStream_t stream);

hipError_t launch_moe_routed_mxfp4_forward(
    const Mxfp4DeviceExpertPlane& w1,
    const Mxfp4DeviceExpertPlane& w2,
    const bf16_t* latent_in,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    bf16_t* latent_acc,
    RankWorkspace& ws,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t local_expert_hidden,
    float clamp_scale,
    hipStream_t stream);

hipError_t launch_moe_routed_exl3_forward(
    const Exl3DeviceExpertPlane& w1,
    const Exl3DeviceExpertPlane& w2,
    const bf16_t* latent_in,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    bf16_t* latent_acc,
    RankWorkspace& ws,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t local_expert_hidden,
    float clamp_scale,
    hipStream_t stream);

}
