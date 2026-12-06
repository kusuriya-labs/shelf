#pragma once

#include <shelf/kernels/fused/exl3/producer_rotate_rows.h>
#include <shelf/kernels/optimized/gdn/conv1d.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <hip/hip_runtime.h>

namespace shelf::kernel {

hipError_t launch_moe_hybrid_conv_silu(const GdnConv1dArgs&, bf16_t*, hipStream_t);
hipError_t launch_moe_hybrid_residual_norm(
    const bf16_t*, const bf16_t*, bf16_t*, const bf16_t*, bf16_t*, float, hipStream_t,
    uint32_t features = 2048u);
hipError_t launch_moe_hybrid_gdn_rotate(
    const Exl3GdnProducer&, const uint16_t*, int8_t*, float*, hipStream_t);
hipError_t launch_moe_hybrid_attn_rotate(
    const Exl3AttnProducer&, const uint16_t*, int8_t*, float*, hipStream_t);
hipError_t launch_moe_hybrid_norm_rotate(
    const PlamoExl3ProjectionGroup&, const bf16_t*, const bf16_t*, bf16_t*, float, hipStream_t);

struct MoeHybridAttnPrep {
    const bf16_t* query_gate;
    const bf16_t* key;
    const bf16_t* query_weight;
    const bf16_t* key_weight;
    bf16_t* query;
    bf16_t* gate;
    bf16_t* key_pool;
    bf16_t* value_pool;
    const double* query_freq;
    const double* key_freq;
    const uint32_t* query_positions;
    const uint32_t* key_positions;
    KvAppendCommonArgs kv;
    float query_eps;
    float key_eps;
    float query_factor;
    float key_factor;
    uint32_t q_heads = 16u;
    uint32_t kv_heads = 2u;
};

hipError_t launch_moe_hybrid_attn_prep(const MoeHybridAttnPrep&, hipStream_t);

}
