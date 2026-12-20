#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/weight_loader.h>

#include <hip/hip_runtime.h>

#include <string>
#include <vector>

namespace shelf::muse_glimmer {

struct LayerWeights {
    gpu::Tensor input_layernorm;
    shelf::weights::MatrixWeight q_proj;
    shelf::weights::MatrixWeight k_proj;
    shelf::weights::MatrixWeight v_proj;
    shelf::weights::MatrixWeight attn_gate_proj;
    shelf::weights::MatrixWeight o_proj;
    gpu::Tensor post_attention_layernorm;
    gpu::Tensor pre_feedforward_layernorm;
    shelf::weights::MatrixWeight mlp_gate_proj;
    shelf::weights::MatrixWeight mlp_up_proj;
    shelf::weights::MatrixWeight mlp_down_proj;
    gpu::Tensor post_feedforward_layernorm;
};

struct ModelWeights {
    shelf::weights::MatrixWeight embed_tokens;
    shelf::weights::MatrixWeight lm_head;
    bool lm_head_tied = false;
    gpu::Tensor final_norm;
    std::vector<LayerWeights> layers;
};

struct LoadOptions {
    bool verify_quantized_payload_crc = false;
    bool quantize_lm_head_int8_w32 = false;
};

Status validate_checkpoint(const shelf::weights::SafetensorsCollection& collection,
                           const Config& cfg);
Status validate_checkpoint_metadata(const std::string& dir, const Config& cfg);
Result<ModelWeights> load_weights(const std::string& dir,
                                  const Config& cfg,
                                  gpu::GpuArena& arena,
                                  hipStream_t stream,
                                  const LoadOptions& options = {});

}
