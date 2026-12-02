#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shelf::qwen35 {

struct LoopedAdapterMetadata {
    std::uint32_t version = 2;
    std::uint32_t core_start = 24;
    std::uint32_t core_end = 40;
    std::uint32_t t_max = 4;
    std::uint32_t entry_rank = 128;
    std::uint32_t mixer_rank = 128;
    std::uint32_t lora_rank = 16;
    float lora_alpha = 32.0f;
    std::uint32_t coda_lora_rank = 16;
    std::uint32_t coda_lora_layers = 12;
    bool per_pass_conditioning = true;
};

struct LoopedLoraPair {
    shelf::weights::MatrixWeight lora_a;
    shelf::weights::MatrixWeight lora_b;
    std::vector<gpu::Tensor> pass_gates;
    float coda_scale = 2.0f;
};

struct LoopedLayerLoraWeights {
    bool is_gdn = false;
    LoopedLoraPair attn_q;
    LoopedLoraPair attn_k;
    LoopedLoraPair attn_v;
    LoopedLoraPair attn_o;
    LoopedLoraPair gdn_qkv;
    LoopedLoraPair gdn_b;
    LoopedLoraPair gdn_a;
    LoopedLoraPair gdn_out;
    LoopedLoraPair mlp_up;
    LoopedLoraPair mlp_down;
};

struct LoopedCoreStepWeights {
    shelf::weights::MatrixWeight mix_a;
    shelf::weights::MatrixWeight mix_b;
    gpu::Tensor mix_norm;
    std::vector<gpu::Tensor> mix_gates;
    LoopedLayerLoraWeights lora;
};

struct LoopedAdapterWeights {
    LoopedAdapterMetadata meta;
    std::uint32_t loop_depth = 1;
    std::int32_t think_start_token_id = 248068;
    std::int32_t think_end_token_id = 248069;
    shelf::weights::MatrixWeight entry_a;
    shelf::weights::MatrixWeight entry_b;
    gpu::Tensor entry_norms;
    std::vector<gpu::Tensor> entry_gates;
    std::vector<LoopedCoreStepWeights> core_steps;
    std::vector<LoopedLayerLoraWeights> coda_layers;
    std::size_t allocated_bytes = 0;

    bool active() const noexcept { return loop_depth >= 2u && !core_steps.empty(); }
};

Result<std::pair<std::string, std::string>> resolve_looped_adapter_files(
    const std::string& path);

Result<LoopedAdapterMetadata> read_looped_adapter_metadata(
    const std::string& json_path);

std::pair<std::int32_t, std::int32_t> read_think_token_ids(
    const std::string& model_dir);

Result<LoopedAdapterWeights> load_looped_adapter_weights(
    const std::string& adapter_path,
    const Qwen35TextConfig& model_config,
    const std::string& model_dir,
    std::uint32_t loop_depth,
    gpu::GpuArena& arena,
    hipStream_t stream);

}
