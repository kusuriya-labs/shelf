#pragma once
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/weight_loader.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <string>
#include <vector>

namespace shelf {
namespace runtime {
namespace dflash2 {

struct DFlash2LayerWeights {
    gpu::Tensor input_layernorm_weight;
    gpu::Tensor post_attention_layernorm_weight;

    shelf::weights::MatrixWeight attn_q_proj;
    shelf::weights::MatrixWeight attn_k_proj;
    shelf::weights::MatrixWeight attn_v_proj;
    shelf::weights::MatrixWeight attn_o_proj;
    gpu::Tensor attn_q_norm_weight;
    gpu::Tensor attn_k_norm_weight;

    shelf::weights::MatrixWeight mlp_gate_proj;
    shelf::weights::MatrixWeight mlp_up_proj;
    shelf::weights::MatrixWeight mlp_down_proj;

    gpu::Tensor attention_conv_base_kernel;
    shelf::weights::MatrixWeight attention_conv_kernel_projection;
    gpu::Tensor mlp_conv_base_kernel;
    shelf::weights::MatrixWeight mlp_conv_kernel_projection;
};

struct DFlash2SelectorWeights {
    shelf::weights::MatrixWeight hidden_projection;
    shelf::weights::MatrixWeight predecessor_codebook;
    shelf::weights::MatrixWeight successor_codebook;
};

inline void bind_dflash2_selector_codebooks(
    const DFlash2SelectorWeights& selector,
    shelf::kernel::DFlash2CandidateSelectorArgs& args) noexcept {
    if (selector.predecessor_codebook.encoding == shelf::weights::MatrixEncoding::Int8W32) {
        args.predecessor_codebook = nullptr;
        args.predecessor_codes = selector.predecessor_codebook.codes.data<int8_t>();
        args.predecessor_scales = selector.predecessor_codebook.scales.data<fp16_t>();
    } else {
        args.predecessor_codebook = selector.predecessor_codebook.bf16.data<bf16_t>();
        args.predecessor_codes = nullptr;
        args.predecessor_scales = nullptr;
    }
    if (selector.successor_codebook.encoding == shelf::weights::MatrixEncoding::Int8W32) {
        args.successor_codebook = nullptr;
        args.successor_codes = selector.successor_codebook.codes.data<int8_t>();
        args.successor_scales = selector.successor_codebook.scales.data<fp16_t>();
    } else {
        args.successor_codebook = selector.successor_codebook.bf16.data<bf16_t>();
        args.successor_codes = nullptr;
        args.successor_scales = nullptr;
    }
}

struct DFlash2Weights {
    bool present = false;

    gpu::Tensor shared_srd_tp_biased;
    gpu::Tensor hidden_norm_weight;
    gpu::Tensor final_norm_weight;

    shelf::weights::MatrixWeight fc;
    DFlash2SelectorWeights selector;
    std::vector<DFlash2LayerWeights> layers;
};

struct DFlash2ExpectedTensor {
    std::string name;
    std::vector<std::size_t> shape;
};

std::vector<DFlash2ExpectedTensor> dflash2_expected_tensors(const DFlash2Config& config);

Status validate_dflash2_tensor_contract(
    const std::string& model_dir,
    const DFlash2Config& config);

Result<shelf::weights::TensorPartitionPlan> build_dflash2_tp_partition_plan(
    const DFlash2Config& config,
    uint32_t tp_size,
    uint32_t tp_rank);

Result<DFlash2Weights> load_dflash2_weights(
    const std::string& model_dir,
    const DFlash2Config& config,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const shelf::weights::WeightLoadOptions& options = {},
    bool skip_selector = false);

}  // namespace dflash2
}  // namespace runtime
}  // namespace shelf
