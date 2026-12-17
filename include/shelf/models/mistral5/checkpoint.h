#pragma once

#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/quantization/mxfp8/mxfp8.h>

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
    MatrixStorageFormat format = MatrixStorageFormat::Bf16;
    std::vector<std::uint8_t> bytes;

    // EXL3-INT8 payload (N-major [nt][kt][8*rate_x2] or 1D row-block packed).
    std::uint32_t exl3_ka = 0u;
    bool exl3_half = false;
    std::uint32_t exl3_padded_rows = 0u;
    std::uint32_t exl3_padded_cols = 0u;
    std::vector<std::uint16_t> exl3_trellis;
    std::vector<std::uint16_t> exl3_suh;
    std::vector<std::uint16_t> exl3_svh;
    std::vector<quantization::exl3::RateBlock> exl3_row_blocks;

    // INT8-W32 payload (row-major [rows][cols] signed int8 + [rows][cols/32] fp16 scales).
    std::vector<std::int8_t> int8_codes;
    std::vector<std::uint16_t> int8_scales;

    // OCP MXFP8 (1x32 UE8M0) GPU-native payload.
    quantization::mxfp8::Mxfp8NativeHost mxfp8;

    std::uint32_t exl3_rate_x2() const noexcept {
        return 2u * exl3_ka + (exl3_half ? 1u : 0u);
    }

    std::size_t device_bytes() const noexcept {
        if (format == MatrixStorageFormat::Exl3Int8) {
            return exl3_trellis.size() * sizeof(std::uint16_t) +
                   exl3_suh.size() * sizeof(std::uint16_t) +
                   exl3_svh.size() * sizeof(std::uint16_t) +
                   exl3_row_blocks.size() * sizeof(quantization::exl3::RateBlock);
        }
        if (format == MatrixStorageFormat::Int8W32) {
            return int8_codes.size() * sizeof(std::int8_t) +
                   int8_scales.size() * sizeof(std::uint16_t);
        }
        if (format == MatrixStorageFormat::Mxfp8G32) {
            return mxfp8.codes.size() + mxfp8.scales.size() +
                   (mxfp8.row_ref_exact ? mxfp8.row_ref.size() : 0u);
        }
        return bytes.size();
    }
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

struct Exl3ExpertPlaneHost {
    std::uint32_t num_experts = 0u;
    std::uint32_t out_features = 0u;
    std::uint32_t in_features = 0u;
    std::uint32_t padded_out = 0u;
    std::uint32_t padded_in = 0u;
    std::uint32_t ka = 0u;
    bool half = false;
    std::uint64_t trellis_batch_stride_bytes = 0u;
    std::uint64_t suh_batch_stride_bytes = 0u;
    std::uint64_t svh_batch_stride_bytes = 0u;
    // Canonical K-major [E][kt][nt][8*rate_x2] (or variable-offset packed when expert_rates non-empty).
    std::vector<std::uint16_t> trellis;
    std::vector<std::uint16_t> suh;
    std::vector<std::uint16_t> svh;
    std::vector<quantization::exl3::RateBlock> expert_rates;

    std::uint32_t rate_x2() const noexcept {
        return 2u * ka + (half ? 1u : 0u);
    }

    std::size_t device_bytes() const noexcept {
        return trellis.size() * sizeof(std::uint16_t) +
               suh.size() * sizeof(std::uint16_t) +
               svh.size() * sizeof(std::uint16_t) +
               expert_rates.size() * sizeof(quantization::exl3::RateBlock);
    }
};

struct RoutedExpertsHostPayload {
    RoutedExpertFormat format = RoutedExpertFormat::Mxfp4;
    Mxfp4ExpertPlaneHost w1_mxfp4;
    Mxfp4ExpertPlaneHost w2_mxfp4;
    Exl3ExpertPlaneHost w1_exl3;
    Exl3ExpertPlaneHost w2_exl3;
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

struct MtpLayerHostWeights {
    std::uint32_t layer_index = 0u;
    SparseMqaHostWeights attn;
    bool is_moe = false;
    bool has_shortcut = false;
    DenseFfnHostWeights dense_ffn;
    LatentMoeHostWeights moe;
};

struct MtpHostWeights {
    bool loaded = false;
    bool use_megatron_norm = true;
    HostVector norm_e;
    HostVector norm_h;
    HostMatrix linear;
    HostVector norm;
    std::vector<MtpLayerHostWeights> layers;
};

struct CheckpointLoadStats {
    std::uint64_t qscale_tensors_validated = 0u;
    std::uint64_t mxfp4_expert_planes_loaded = 0u;
    std::uint64_t mxfp4_row_ref_exact_planes = 0u;
    std::uint64_t exl3_linear_matrices_loaded = 0u;
    std::uint64_t exl3_expert_planes_loaded = 0u;
    std::uint64_t int8_w32_matrices_loaded = 0u;
    std::uint64_t mxfp8_matrices_loaded = 0u;
    std::uint64_t mxfp8_row_ref_exact_matrices = 0u;
    std::uint64_t bf16_matrices_loaded = 0u;
    std::uint64_t consumed_tensors = 0u;
    std::uint64_t unexpected_tensors = 0u;
    std::uint64_t skipped_non_stage1_tensors = 0u;
    bool mtp_loaded = false;
};

struct RankCheckpoint {
    Mistral5Config config{};
    TpShardPlan tp{};
    HostMatrix tok_embeddings;
    HostVector final_norm;
    HostVector wide_readout_logit;
    HostMatrix output_weight;
    std::vector<BlockHostWeights> blocks;
    MtpHostWeights mtp;
    CheckpointLoadStats stats{};
};

struct LoadCheckpointOptions {
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    bool retain_canonical_mxfp4 = false;
    bool build_native_mxfp4 = true;
    bool validate_qscales = true;
    bool load_mtp = true;
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto;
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
