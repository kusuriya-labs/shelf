#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace shelf::qwen_hybrid {

template <typename Matrix>
struct LoopedLoraWeights {
    Matrix lora_a;
    Matrix lora_b;
    std::vector<gpu::Tensor> pass_gates;
    float coda_scale = 2.0f;
};

using LoopedLoraPair = LoopedLoraWeights<shelf::weights::MatrixWeight>;

Result<std::pair<std::string, std::string>> resolve_looped_adapter_files(
    const std::string& path,
    const char* preferred_filename = nullptr);

std::pair<std::int32_t, std::int32_t> read_think_token_ids(
    const std::string& model_dir);

Result<std::vector<float>> read_looped_f32_vector(
    const shelf::io::SafetensorsReader& reader,
    const std::string& name,
    std::vector<std::size_t>& out_shape,
    std::initializer_list<std::size_t> expected,
    std::uint32_t min_slots = 0u);

Status upload_looped_f32_tensor(
    gpu::GpuArena& arena,
    hipStream_t stream,
    const std::vector<float>& host,
    const std::vector<std::size_t>& shape,
    gpu::Tensor& out,
    std::size_t& allocated_bytes);

Status upload_looped_bf16_matrix(
    gpu::GpuArena& arena,
    hipStream_t stream,
    const std::vector<float>& host_f32,
    std::uint32_t rows,
    std::uint32_t cols,
    shelf::weights::MatrixWeight& out,
    std::size_t& allocated_bytes);

Status load_looped_bf16_matrix(
    const shelf::io::SafetensorsReader& reader,
    const std::string& key,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    gpu::GpuArena& arena,
    hipStream_t stream,
    shelf::weights::MatrixWeight& out,
    std::size_t& allocated_bytes,
    float scale = 1.0f);

Status load_looped_pass_gates(
    const shelf::io::SafetensorsReader& reader,
    const std::string& prefix,
    std::uint32_t rank,
    float scale,
    std::uint32_t loop_depth,
    std::uint32_t t_max,
    gpu::GpuArena& arena,
    hipStream_t stream,
    std::vector<gpu::Tensor>& gates,
    std::size_t& allocated_bytes,
    std::uint32_t min_slots);

Status load_looped_lora_pair(
    const shelf::io::SafetensorsReader& reader,
    const std::string& prefix,
    std::uint32_t rank,
    std::uint32_t in_features,
    std::uint32_t out_features,
    float scale,
    std::uint32_t loop_depth,
    std::uint32_t t_max,
    bool has_pass_deltas,
    gpu::GpuArena& arena,
    hipStream_t stream,
    LoopedLoraPair& dst,
    std::size_t& allocated_bytes,
    std::uint32_t min_slots = 1u,
    bool scale_b_before_cast = false);

}
