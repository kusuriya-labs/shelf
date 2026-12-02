#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/looped_adapter_io.h>
#include <shelf/models/qwen4exp/model/qwen4exp_config.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shelf::qwen4exp {

using LoopedLoraPair = shelf::qwen_hybrid::LoopedLoraPair;

struct LoopedF32Matrix {
    gpu::Tensor values;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
};

using LoopedRouterLora = shelf::qwen_hybrid::LoopedLoraWeights<LoopedF32Matrix>;

struct Qwen4ExpLoopedAdapterMetadata {
    std::uint32_t version = 3;
    std::uint32_t core_start = 16;
    std::uint32_t core_end = 32;
    std::uint32_t t_max = 9;
    std::uint32_t num_passes = 2;
    std::uint32_t max_passes = 8;
    std::uint32_t hc_count = 4;
    std::uint32_t hidden_size = 2560;
    std::uint32_t entry_rank = 128;
    std::uint32_t mixer_rank = 128;
    std::uint32_t lora_rank = 16;
    float lora_alpha = 32.0f;
    std::uint32_t coda_lora_rank = 16;
    std::uint32_t coda_lora_layers = 8;
    std::uint32_t router_lora_rank = 16;
    std::uint32_t coda_router_lora_rank = 16;
    bool per_pass_conditioning = true;
    float loop_cd_omega = 0.0f;
    std::string loop_cd_ref = "prev";
    std::uint32_t num_tensors = 0;
};

struct Qwen4ExpLoopedLayerLoraWeights {
    bool is_gdn = false;
    LoopedLoraPair attn_q;
    LoopedLoraPair attn_k;
    LoopedLoraPair attn_v;
    LoopedLoraPair attn_o;
    LoopedLoraPair gdn_qkv;
    LoopedLoraPair gdn_z;
    LoopedLoraPair gdn_b;
    LoopedLoraPair gdn_a;
    LoopedLoraPair gdn_out;
    LoopedLoraPair shared_gate;
    LoopedLoraPair shared_up;
    LoopedLoraPair shared_down;
    LoopedRouterLora moe_router;
};

struct Qwen4ExpLoopedCoreStepWeights {
    LoopedF32Matrix mix_a;
    LoopedF32Matrix mix_b;
    gpu::Tensor mix_norm;
    std::vector<gpu::Tensor> mix_gates;
    Qwen4ExpLoopedLayerLoraWeights lora;
};

struct Qwen4ExpLoopedAdapterWeights {
    Qwen4ExpLoopedAdapterMetadata meta;
    std::uint32_t loop_depth = 1;
    std::int32_t think_start_token_id = 248068;
    std::int32_t think_end_token_id = 248069;
    LoopedF32Matrix entry_a;
    LoopedF32Matrix entry_b;
    gpu::Tensor entry_norms;
    std::vector<gpu::Tensor> entry_gates;
    std::vector<Qwen4ExpLoopedCoreStepWeights> core_steps;
    std::vector<Qwen4ExpLoopedLayerLoraWeights> coda_layers;
    std::vector<std::uint32_t> dflash_bridge_layers;
    std::size_t allocated_bytes = 0;

    bool active() const noexcept { return loop_depth >= 2u && !core_steps.empty(); }
};

Result<std::pair<std::string, std::string>> resolve_looped_adapter_files(
    const std::string& path);

Result<Qwen4ExpLoopedAdapterMetadata> read_looped_adapter_metadata(
    const std::string& json_path);

Result<Qwen4ExpLoopedAdapterWeights> load_looped_adapter_weights(
    const std::string& adapter_path,
    const Qwen4ExpTextConfig& model_config,
    const std::string& model_dir,
    std::uint32_t loop_depth,
    gpu::GpuArena& arena,
    hipStream_t stream);

}
