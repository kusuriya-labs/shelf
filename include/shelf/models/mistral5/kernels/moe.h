#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/state/residency.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

namespace shelf::mistral5 {

inline std::int32_t e8m0_exponent_for_peak_safe_host(float peak) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &peak, sizeof(bits));
    if (!(peak > 0.0f) || bits < 0x00800000u || bits >= 0x7f800000u) return -127;
    const std::int32_t e_field = static_cast<std::int32_t>((bits >> 23u) & 0xffu) - 127;
    const std::uint32_t unit_bits = static_cast<std::uint32_t>(e_field + 127) << 23u;
    float unit = 0.0f;
    std::memcpy(&unit, &unit_bits, sizeof(unit));
    std::int32_t e = (peak <= 1.75f * unit) ? (e_field - 8) : (e_field - 7);
    if (e < -127) e = -127;
    if (e > 127) e = 127;
    return e;
}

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

hipError_t launch_add_f32_to_bf16(
    bf16_t* dst,
    const float* src,
    std::size_t count,
    hipStream_t stream);

hipError_t launch_moe_record_routing_stats(
    const std::int32_t* topk_ids,
    const float* topk_weights,
    const std::int32_t* slot_map,
    std::uint64_t* profile_counts_dev,
    MoeRuntimeStats* stats_dev,
    std::uint32_t moe_layer_ordinal,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts,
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
    hipStream_t stream,
    std::uint32_t expert_offset = 0u,
    const std::int32_t* split_slots = nullptr,
    bool accumulate = false,
    const std::int32_t* slot_map = nullptr,
    bool select_cold = false);

hipError_t launch_moe_routed_exl3_mk_forward(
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
    bool skip_combine,
    hipStream_t stream);

hipError_t launch_moe_routed_exl3_mk_offload_forward(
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
    std::uint32_t expert_offset,
    const std::int32_t* slot_map,
    bool select_cold,
    bool accumulate,
    hipStream_t stream);

hipError_t launch_moe_routed_mxfp4_mk_forward(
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
    bool skip_combine,
    hipStream_t stream);

}
