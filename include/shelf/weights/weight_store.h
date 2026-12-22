#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/pinned_host_arena.h>
#include <shelf/weights/tensor_partition.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shelf::quantization::bundle {
class QuantizedModelReader;
}

namespace shelf::weights {

enum class PartitionAxis : uint8_t {
    Replicated = 0,
    RowParallel = 1,
    ColParallel = 2,
    VocabRowParallel = 3,
    QkvInterleavedCol = 4,
    GatedPairCol = 5,
};

struct ShardSpec {
    PartitionAxis axis = PartitionAxis::Replicated;
    uint32_t rank = 0;
    uint32_t world_size = 1;
    std::vector<uint32_t> group_sizes;
    bool exl3_mod4 = false;
    uint32_t pad_rows_align = 0u;
};

struct PlacementPolicy {
    ResidencyKind primary = ResidencyKind::DeviceVram;
    bool allow_pinned_host_fallback = false;
    bool allow_int8_w32_compress = false;
    bool preshuffle = true;
    bool repack_cpu_moe_nmajor = false;
};

struct MatrixLoadRequest {
    std::string logical_name;
    uint32_t expected_rows = 0;
    uint32_t expected_cols = 0;
    ShardSpec shard{};
    PlacementPolicy placement{};
};

struct ExpertGroupLoadRequest {
    std::string logical_prefix;
    std::vector<std::string> per_expert_names;
    std::vector<std::string> fused_second_expert_names;
    uint32_t total_experts = 0;
    uint32_t expert_begin = 0;
    uint32_t expert_count = 0;
    uint32_t rows_per_expert = 0;
    uint32_t cols_per_expert = 0;
    ShardSpec tp_shard{};
    uint32_t vram_expert_count = 0;
    PlacementPolicy vram_policy{};
    PlacementPolicy host_policy{};
};

struct ExpertGroupWeights {
    MatrixWeight vram_plane;
    std::optional<MatrixWeight> host_plane;
    std::optional<MatrixWeight> cpu_plane;
};

struct FormatWorkspaceRequirement {
    quantization::WeightFormat format = quantization::WeightFormat::Bf16;
    uint64_t max_k = 0;
    uint64_t max_n = 0;
    uint64_t staging_bytes = 0;
    uint64_t accum_bytes = 0;
};

struct TensorProbeInfo {
    quantization::WeightFormat format = quantization::WeightFormat::Bf16;
    std::vector<uint64_t> shape;
    uint64_t k_padded = 0;
    uint32_t exl3_ka = 0;
    bool exl3_half_rate = false;
};

class WeightStore {
public:
    WeightStore();
    ~WeightStore();
    WeightStore(WeightStore&&) noexcept;
    WeightStore& operator=(WeightStore&&) noexcept;
    WeightStore(const WeightStore&) = delete;
    WeightStore& operator=(const WeightStore&) = delete;

    static Result<WeightStore> open(const std::string& model_dir,
                                    bool verify_payload_crc = false);

    bool is_quantized() const noexcept;
    const std::string& model_dir() const noexcept;

    bool has_tensor(const std::string& logical_name) const;
    Result<quantization::WeightFormat> probe_format(const std::string& logical_name) const;
    Result<TensorProbeInfo> probe(const std::string& logical_name) const;

    Result<gpu::Tensor> load_vector(const std::string& logical_name,
                                    gpu::GpuArena& arena,
                                    hipStream_t stream,
                                    const ShardSpec& shard = {},
                                    bool preserve_f32 = false) const;

    Result<MatrixWeight> load_matrix(const MatrixLoadRequest& req,
                                     gpu::GpuArena& arena,
                                     PinnedHostArena* host_arena,
                                     hipStream_t stream) const;

    Result<ExpertGroupWeights> load_expert_group(const ExpertGroupLoadRequest& req,
                                                 gpu::GpuArena& arena,
                                                 PinnedHostArena* host_arena,
                                                 hipStream_t stream) const;

    static Result<ExpertGroupWeights> load_expert_group_from_reader(
        const quantization::bundle::QuantizedModelReader& reader,
        const ExpertGroupLoadRequest& req,
        gpu::GpuArena& arena,
        PinnedHostArena* host_arena,
        hipStream_t stream);

    static FormatWorkspaceRequirement workspace_requirement(
        const MatrixWeight& weight, uint32_t max_batch_rows) noexcept;

    static Result<TensorPartitionDesc> make_partition_desc(
        const ShardSpec& shard, uint64_t global_rows, uint64_t global_cols);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
