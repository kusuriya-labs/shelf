#pragma once

#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace shelf::mistral5 {

struct HostMatrix {
    std::uint32_t rows = 0u;
    std::uint32_t cols = 0u;
    io::SType dtype = io::SType::BF16;
    std::vector<std::uint8_t> bytes;
};

struct HostVector {
    std::uint32_t length = 0u;
    io::SType dtype = io::SType::F32;
    std::vector<std::uint8_t> bytes;
};

struct WideResidualConnectionHost {
    HostVector read_logit;
    HostVector write_logit;
    HostVector retention_logit;
};

struct GdpHostWeights {
    HostVector attention_norm;
    WideResidualConnectionHost connection;
    HostMatrix wq;
    HostMatrix wk;
    HostMatrix wv;
    HostMatrix wo;
    HostMatrix wo_gate;
    HostMatrix w_beta;
    HostMatrix w_decay;
    HostMatrix q_conv1d;
    HostMatrix k_conv1d;
    HostMatrix v_conv1d;
    HostVector a_log;
    HostVector dt_bias;
    HostVector o_norm;
};

struct DsaIndexerHostWeights {
    HostVector q_input_norm_weight;
    HostVector q_input_norm_bias;
    HostMatrix wq_b;
    HostMatrix wk;
    HostVector k_norm_weight;
    HostVector k_norm_bias;
    HostMatrix weights_proj;
};

struct SparseMqaHostWeights {
    HostVector attention_norm;
    WideResidualConnectionHost connection;
    HostMatrix wq;
    HostMatrix wk;
    HostMatrix wv;
    HostMatrix wo;
    bool has_indexer = false;
    DsaIndexerHostWeights indexer;
};

struct DenseFfnHostWeights {
    HostVector ffn_norm;
    WideResidualConnectionHost connection;
    HostMatrix w1;
    HostMatrix w2;
};

struct Mxfp4ExpertPlaneHost {
    std::uint32_t num_experts = 0u;
    std::uint32_t out_features = 0u;
    std::uint32_t in_features = 0u;
    std::vector<std::uint8_t> canonical_codes;
    std::vector<std::uint8_t> canonical_scales;
    quantization::mxfp4::Mxfp4NativeHost native;
};

struct RoutedExpertsHostPayload {
    RoutedExpertFormat format = RoutedExpertFormat::Mxfp4;
    Mxfp4ExpertPlaneHost w1_mxfp4;
    Mxfp4ExpertPlaneHost w2_mxfp4;
};

struct LatentMoeHostWeights {
    HostVector ffn_norm;
    WideResidualConnectionHost connection;
    bool has_shortcut = false;
    HostVector shortcut_reader_logit;
    HostVector shortcut_pre_norm;
    HostMatrix gate;
    HostVector router_biases;
    HostMatrix down_proj;
    HostVector latent_norm;
    HostMatrix up_proj;
    HostMatrix shared_w1;
    HostMatrix shared_w2;
    RoutedExpertsHostPayload routed;
};

struct BlockHostWeights {
    BlockSpec spec{};
    GdpHostWeights gdp;
    SparseMqaHostWeights attn;
    DenseFfnHostWeights dense_ffn;
    LatentMoeHostWeights moe;
};

struct CheckpointLoadStats {
    std::uint64_t qscale_tensors_validated = 0u;
    std::uint64_t mxfp4_expert_planes_loaded = 0u;
    std::uint64_t mxfp4_row_ref_exact_planes = 0u;
    std::uint64_t skipped_non_stage1_tensors = 0u;
};

struct RankCheckpoint {
    Mistral5Config config{};
    TpShardPlan tp{};
    HostMatrix tok_embeddings;
    HostVector final_norm;
    HostVector wide_readout_logit;
    HostMatrix output_weight;
    std::vector<BlockHostWeights> blocks;
    CheckpointLoadStats stats{};
};

struct LoadCheckpointOptions {
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    bool retain_canonical_mxfp4 = false;
    bool build_native_mxfp4 = true;
    bool validate_qscales = true;
    std::uint32_t num_threads = 0u;
};

class CheckpointIndex {
public:
    static Result<CheckpointIndex> open(const std::string& model_dir);

    bool has_tensor(const std::string& name) const;
    Result<io::StTensorSpec> tensor_spec(const std::string& name) const;
    Result<const void*> tensor_data(const std::string& name, std::size_t& out_bytes) const;
    std::size_t shard_count() const noexcept { return shards_.size(); }
    std::size_t tensor_count() const noexcept { return weight_map_.size(); }
    const std::unordered_map<std::string, std::size_t>& weight_map() const noexcept {
        return weight_map_;
    }

private:
    std::vector<io::SafetensorsReader> shards_;
    std::unordered_map<std::string, std::size_t> weight_map_;
};

Status validate_qscale_weight_spec(
    const CheckpointIndex& index,
    const std::string& weight_name,
    std::uint32_t out_features,
    std::uint32_t in_features,
    std::uint32_t block_size_in);

Result<RankCheckpoint> load_rank_checkpoint(
    const std::string& model_dir,
    const LoadCheckpointOptions& options = {});

}
