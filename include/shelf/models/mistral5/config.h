#pragma once

#include <shelf/core/status.h>
#include <shelf/kernels/kv_types.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace shelf::mistral5 {

enum class MixerKind : std::uint8_t {
    None = 0u,
    Gdp = 1u,
    SparseMqa = 2u,
};

enum class FfnKind : std::uint8_t {
    None = 0u,
    Dense = 1u,
    LatentMoE = 2u,
    LatentShortcutMoE = 3u,
};

enum class RouterBiasSpace : std::uint8_t {
    Score = 0u,
    Logit = 1u,
};

enum class DsaSharingMode : std::uint8_t {
    Off = 0u,
    Full = 1u,
    Shared = 2u,
};

enum class RoutedExpertFormat : std::uint8_t {
    Mxfp4 = 0u,
    Exl3Int8 = 1u,
};

enum class MatrixStorageFormat : std::uint8_t {
    Bf16 = 0u,
    Exl3Int8 = 1u,
    Int8W32 = 2u,
    Mxfp8G32 = 3u,
};

enum class Mxfp8Mode : std::uint8_t {
    Auto = 0u,
    On = 1u,
    Off = 2u,
};

enum class GraphMode : std::uint8_t {
    Auto = 0u,
    On = 1u,
    Off = 2u,
};

enum class DcpMode : std::uint8_t {
    Auto = 0u,
    On = 1u,
    Off = 2u,
};

enum class DynKMode : std::uint8_t {
    Auto = 0u,
    On = 1u,
    Off = 2u,
};

enum class MkMode : std::uint8_t {
    Auto = 0u,
    On = 1u,
    Off = 2u,
};

enum class Mistral5McuMode : std::uint8_t {
    Off = 0u,
    On = 1u,
    Auto = 2u,
};

enum class KvCachePolicy : std::uint8_t {
    Auto = 0u,
    Fp8 = 1u,
    Bf16 = 2u,
    RotG4 = 3u,
};

struct KvCacheSpec {
    KvCachePolicy policy = KvCachePolicy::Auto;
    kernel::RotG4KVCacheFormat rotg4{};
    KvCachePolicy mtp_policy = KvCachePolicy::Auto;
    kernel::RotG4KVCacheFormat mtp_rotg4{};
};

struct ResolvedKvCacheFormat {
    kernel::KVCacheDType dtype = kernel::KVCacheDType::BF16;
    kernel::RotG4KVCacheFormat rotg4{};
};

inline constexpr std::uint32_t kDcpPageSize = 16u;
inline constexpr std::uint32_t kMistral5MaxMtpDepth = 3u;
inline constexpr std::uint32_t kGdpSnapshotSlots = 4u;
inline constexpr std::uint32_t kMaxTpRanks = 4u;
inline constexpr std::uint32_t kMistral5MaxSeqLenCap = 8388608u;

struct DcpPagePlan {
    bool enabled = false;
    std::uint32_t dcp_world = 1u;
    std::uint32_t dcp_rank = 0u;
    std::uint32_t page_size = kDcpPageSize;
    std::uint32_t global_max_seq_len = 0u;
    std::uint32_t local_max_seq_len = 0u;
    std::uint32_t local_max_pages = 0u;
};

constexpr bool resolve_dcp_enabled(DcpMode mode, std::uint32_t tp_size) noexcept {
    if (tp_size < 2u) return false;
    return mode != DcpMode::Off;
}

constexpr std::uint32_t dcp_page_owner(
    std::uint32_t global_pos,
    std::uint32_t dcp_world,
    std::uint32_t page_size = kDcpPageSize) noexcept {
    if (dcp_world <= 1u) return 0u;
    const std::uint32_t page_id = global_pos / page_size;
    return page_id % dcp_world;
}

constexpr std::uint32_t dcp_local_page_id(
    std::uint32_t global_pos,
    std::uint32_t dcp_world,
    std::uint32_t page_size = kDcpPageSize) noexcept {
    const std::uint32_t page_id = global_pos / page_size;
    return dcp_world <= 1u ? page_id : (page_id / dcp_world);
}

constexpr std::uint32_t dcp_local_slot(
    std::uint32_t global_pos,
    std::uint32_t dcp_world,
    std::uint32_t page_size = kDcpPageSize) noexcept {
    if (dcp_world <= 1u) return global_pos;
    const std::uint32_t page_id = global_pos / page_size;
    const std::uint32_t offset = global_pos % page_size;
    return (page_id / dcp_world) * page_size + offset;
}

constexpr std::uint32_t dcp_global_pos(
    std::uint32_t local_slot,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t page_size = kDcpPageSize) noexcept {
    if (dcp_world <= 1u) return local_slot;
    const std::uint32_t local_page = local_slot / page_size;
    const std::uint32_t offset = local_slot % page_size;
    return (local_page * dcp_world + dcp_rank) * page_size + offset;
}

constexpr std::uint32_t dcp_local_valid_len(
    std::uint32_t global_valid_len,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t page_size = kDcpPageSize) noexcept {
    if (dcp_world <= 1u || global_valid_len == 0u) return global_valid_len;
    const std::uint32_t last_pos = global_valid_len - 1u;
    const std::uint32_t global_page = last_pos / page_size;
    const std::uint32_t off = last_pos % page_size;
    const std::uint32_t full_cycles = global_page / dcp_world;
    const std::uint32_t rem_pages = global_page % dcp_world;
    if (dcp_rank < rem_pages) {
        return (full_cycles + 1u) * page_size;
    }
    if (dcp_rank == rem_pages) {
        return full_cycles * page_size + off + 1u;
    }
    return full_cycles * page_size;
}

constexpr std::uint32_t dcp_local_max_seq_len(
    std::uint32_t global_max_seq_len,
    std::uint32_t dcp_world,
    std::uint32_t page_size = kDcpPageSize) noexcept {
    if (dcp_world <= 1u || global_max_seq_len == 0u) return global_max_seq_len;
    const std::uint32_t total_pages = 1u + (global_max_seq_len - 1u) / page_size;
    const std::uint32_t local_pages = 1u + (total_pages - 1u) / dcp_world;
    return local_pages * page_size;
}

struct Exl3ProfileSummary {
    bool detected = false;
    float routed_w1_bpw = 0.0f;
    float routed_w2_bpw = 0.0f;
    float trunk_bpw = 0.0f;
    bool latent_bf16 = true;
    bool dsa_wq_b_bf16 = true;
    MatrixStorageFormat embed_format = MatrixStorageFormat::Bf16;
    MatrixStorageFormat lm_head_format = MatrixStorageFormat::Bf16;
    float lm_head_exl3_bpw = 0.0f;
};

struct DsaConfig {
    bool enabled = false;
    std::uint32_t topk = 2048u;
    std::uint32_t n_heads = 4u;
    std::uint32_t head_dim = 128u;
    std::uint32_t rope_head_dim = 0u;
    bool match_nope = true;
    bool ssmax_scaling = false;
    float norm_eps = 1e-6f;
    bool fp8_indexer = true;
    bool fp8_kv_cache = true;
    std::vector<DsaSharingMode> sharing;
};

struct MoeConfig {
    bool enabled = false;
    std::uint32_t num_experts = 0u;
    std::uint32_t num_experts_per_tok = 0u;
    float routed_scale = 1.0f;
    std::uint32_t expert_hidden_dim = 0u;
    std::uint32_t num_shared_experts = 0u;
    std::uint32_t expert_latent_dim = 0u;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = false;
    std::string experts_fake_quant;
    std::string renorm_strategy;
    bool use_load_balancing_bias = false;
    RouterBiasSpace router_bias_space = RouterBiasSpace::Score;
};

struct GdpConfig {
    bool enabled = false;
    std::uint32_t n_qk_heads = 0u;
    std::uint32_t n_v_heads = 0u;
    std::uint32_t qk_head_dim = 0u;
    std::uint32_t v_head_dim = 0u;
    std::uint32_t conv_kernel_size = 4u;
    std::string output_gate;
    std::string decay_activation;
    std::optional<float> decay_lower_bound;
    std::uint32_t num_householder = 1u;
};

struct WideResidualConfig {
    bool enabled = false;
    std::uint32_t num_residuals = 1u;
    bool wide_embedding = false;
    float write_init_scale = 0.01f;
    float retention_init = 0.999f;
    float max_forget = 0.1f;
};

struct QuantizationConfig {
    bool present = false;
    std::string qformat_weight;
    std::string qformat_act;
    std::string qscheme_weight;
    std::string qscheme_act;
    bool use_ue8m0_for_qscales = false;
    std::uint32_t block_size_out = 1u;
    std::uint32_t block_size_in = 32u;
    bool quantize_attn_projections = false;
    bool quantize_indexer_q_projection = false;
};

struct MtpConfig {
    bool enabled = false;
    std::uint32_t n_layers = 0u;
    std::uint32_t depth = 0u;
    std::string norm_strategy = "megatron";
    bool is_moe = false;
    bool shortcut_moe = false;
    DsaConfig dsa{};
};

struct BlockSpec {
    std::uint32_t block_index = 0u;
    std::uint32_t layer_index = 0u;
    std::optional<std::uint32_t> moe_sublayer_index;
    MixerKind mixer = MixerKind::None;
    FfnKind ffn = FfnKind::None;
    std::int32_t gdp_state_index = -1;
    std::int32_t attn_state_index = -1;
    bool has_dsa_indexer = false;
};

struct Mistral5Config {
    std::uint32_t dim = 0u;
    std::uint32_t n_layers = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t hidden_dim = 0u;
    std::uint32_t n_heads = 0u;
    std::uint32_t n_kv_heads = 0u;
    float norm_eps = 1e-5f;
    std::uint32_t vocab_size = 0u;
    std::uint32_t vision_layers = 0u;
    bool tied_embeddings = false;
    std::uint32_t max_position_embeddings = 0u;
    bool nope = true;
    std::string hybrid_layer_pattern;
    std::string layer_naming_convention;
    std::string ffn_type;
    float squared_relu_tanh_clamp_scale = 16.0f;
    bool unemb_logits_in_fp32 = true;
    bool pack_mxfp4_routed_experts = false;
    RoutedExpertFormat routed_expert_format = RoutedExpertFormat::Mxfp4;
    Exl3ProfileSummary exl3{};
    DsaConfig dsa{};
    MoeConfig moe{};
    GdpConfig gdp{};
    WideResidualConfig wide_residual{};
    QuantizationConfig quantization{};
    MtpConfig mtp{};
    std::vector<BlockSpec> blocks;
    std::uint32_t num_gdp_layers = 0u;
    std::uint32_t num_attn_layers = 0u;
    std::uint32_t num_dense_ffn_layers = 0u;
    std::uint32_t num_moe_layers = 0u;

    std::uint32_t num_streams() const noexcept {
        return wide_residual.enabled ? wide_residual.num_residuals : 1u;
    }
    std::uint32_t gdp_q_dim() const noexcept {
        return gdp.n_qk_heads * gdp.qk_head_dim;
    }
    std::uint32_t gdp_k_dim() const noexcept {
        return gdp.n_qk_heads * gdp.num_householder * gdp.qk_head_dim;
    }
    std::uint32_t gdp_v_dim() const noexcept {
        return gdp.n_v_heads * gdp.num_householder * gdp.v_head_dim;
    }
    std::uint32_t gdp_out_dim() const noexcept {
        return gdp.n_v_heads * gdp.v_head_dim;
    }
};

struct TpShardPlan {
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    std::uint32_t local_attn_heads = 0u;
    std::uint32_t attn_head_offset = 0u;
    std::uint32_t local_attn_kv_heads = 0u;
    bool replicate_kv = true;
    std::uint32_t local_gdp_qk_heads = 0u;
    std::uint32_t gdp_qk_head_offset = 0u;
    std::uint32_t local_gdp_v_heads = 0u;
    std::uint32_t gdp_v_head_offset = 0u;
    std::uint32_t local_dense_hidden = 0u;
    std::uint32_t dense_hidden_offset = 0u;
    std::uint32_t local_shared_hidden = 0u;
    std::uint32_t shared_hidden_offset = 0u;
    std::uint32_t local_expert_hidden = 0u;
    std::uint32_t expert_hidden_offset = 0u;
    std::uint32_t local_vocab_size = 0u;
    std::uint32_t vocab_offset = 0u;
};

Result<bool> probe_config(const std::string& model_dir);
Result<Mistral5Config> parse_config_json(const std::string& json_text);
Result<Mistral5Config> read_config(const std::string& model_dir);
Result<std::vector<BlockSpec>> parse_hybrid_layer_pattern(
    const std::string& pattern,
    bool shortcut_moe_pos1,
    const DsaConfig& dsa);
Result<TpShardPlan> plan_tp_sharding(
    const Mistral5Config& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank);
Result<DcpPagePlan> plan_dcp_sharding(
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    std::uint32_t max_seq_len,
    DcpMode dcp_mode = DcpMode::Auto,
    std::uint32_t page_size = kDcpPageSize);
Result<DcpMode> parse_dcp_mode(const std::string& text);
Result<Mxfp8Mode> parse_mxfp8_mode(const std::string& text);
Result<GraphMode> parse_graph_mode(const std::string& text);
Result<DynKMode> parse_dyn_k_mode(const std::string& text);
Result<MkMode> parse_mk_mode(const std::string& text);
Result<KvCacheSpec> parse_kv_cache_dtype(const std::string& text);
Status parse_mtp_kv_cache_dtype(const std::string& text, KvCacheSpec& spec);
Result<ResolvedKvCacheFormat> resolve_main_kv_format(
    const Mistral5Config& cfg,
    const KvCacheSpec& spec,
    bool force_bf16_kv = false);
Result<ResolvedKvCacheFormat> resolve_mtp_kv_format(
    const Mistral5Config& cfg,
    const KvCacheSpec& spec,
    bool force_bf16_kv,
    const ResolvedKvCacheFormat& main_fmt);
std::string format_kv_cache_dtype(const ResolvedKvCacheFormat& fmt);
std::uint32_t kv_cache_row_bytes(
    const ResolvedKvCacheFormat& fmt,
    std::uint32_t head_dim) noexcept;
bool resolve_mxfp8_enabled(Mxfp8Mode mode) noexcept;
bool resolve_graph_enabled(GraphMode mode, std::uint32_t tp_size, bool p2p_enabled) noexcept;
bool resolve_dyn_k_enabled(DynKMode mode) noexcept;
bool resolve_mk_enabled(MkMode mode) noexcept;
std::uint32_t resolve_mtp_drafts(std::int32_t requested, const Mistral5Config& cfg, bool mtp_loaded) noexcept;

}
