#pragma once

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/models/mistral5/state/checkpoint.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/state/graph.h>

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::uint32_t kP2pEpochWords = kMistral5P2pMaxBarriers + 1u;

struct P2pWaitInfo {
    std::uint64_t ticks;
    std::uint32_t rows;
    std::uint32_t layer;
    std::uint32_t cursor;
    std::uint32_t site;
    bool mtp;
};

struct P2pTimeout {
    P2pWaitInfo wait;
    std::uint32_t peer;
    std::uint32_t barrier;
    std::uint32_t expected;
    std::uint32_t observed;
};

struct P2pAbort {
    std::uint32_t flag;
    P2pTimeout records[kMaxTpRanks * kMistral5MaxBatchRows];
};

inline constexpr std::uint32_t kFp8KvRowBytes = 528u;
inline constexpr std::uint32_t kFp8KvGroupSize = 128u;
inline constexpr std::uint32_t kMaxLogitsChunkRows = 32u;
inline constexpr std::uint32_t kGdpWyChunkTokens = 16u;
inline constexpr std::uint32_t kDefaultMistral5MaxBatchRows = 1024u;
inline constexpr std::uint32_t kMqaSplitKMaxSlots = 256u;
inline constexpr std::uint32_t kDsaTopkMultiCtaMaxRows = 16u;
inline constexpr std::uint32_t kDsaTopkMultiCtaMaxSplits = 32u;
inline constexpr std::uint32_t kDsaTopkMultiCtaMaxSlotProduct = 256u;
inline constexpr std::uint32_t kDsaTopkMultiCtaCandCap = 8192u;
inline constexpr std::uint32_t kDsaTopkMultiCtaStateWords = 80u;
inline constexpr std::size_t kMistral5TopPScratchBytes = 512u * 1024u;
inline constexpr std::size_t kMistral5TopPHostStagingBytes = 160u * 1024u;

inline constexpr std::uint32_t moe_max_group_capacity(
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts) noexcept {
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * topk;
    if (total == 0u) return 0u;
    const std::uint64_t k_max = num_experts < total ? static_cast<std::uint64_t>(num_experts) : total;
    return static_cast<std::uint32_t>((15ull * k_max + total) / 16ull);
}

struct DeviceMatrix {
    void* data = nullptr;
    std::uint32_t rows = 0u;
    std::uint32_t cols = 0u;
    io::SType dtype = io::SType::BF16;
    MatrixStorageFormat format = MatrixStorageFormat::Bf16;
    std::size_t bytes = 0u;

    // EXL3-INT8 device pointers (N-major trellis or 1D row-block packed).
    std::uint32_t exl3_ka = 0u;
    bool exl3_half = false;
    std::uint32_t exl3_padded_rows = 0u;
    std::uint32_t exl3_padded_cols = 0u;
    std::uint16_t* exl3_trellis = nullptr;
    std::uint16_t* exl3_suh = nullptr;
    std::uint16_t* exl3_svh = nullptr;
    quantization::exl3::RateBlock* exl3_row_blocks = nullptr;

    // INT8-W32 device pointers.
    std::int8_t* int8_codes = nullptr;
    fp16_t* int8_scales = nullptr;

    // OCP MXFP8 (1x32 UE8M0) GPU-native device pointers.
    std::uint32_t mxfp8_padded_rows = 0u;
    std::uint32_t mxfp8_padded_cols = 0u;
    std::uint32_t mxfp8_scale_stride_bytes = 0u;
    bool mxfp8_row_ref_exact = false;
    std::uint8_t* mxfp8_codes = nullptr;
    std::uint8_t* mxfp8_scales = nullptr;
    std::uint8_t* mxfp8_row_ref = nullptr;
};

struct DeviceVector {
    void* data = nullptr;
    std::uint32_t length = 0u;
    io::SType dtype = io::SType::F32;
    std::size_t bytes = 0u;
};

struct WideResidualConnectionDevice {
    DeviceVector read_logit;
    DeviceVector write_logit;
    DeviceVector retention_logit;
};

struct GdpDeviceWeights {
    DeviceVector attention_norm;
    WideResidualConnectionDevice connection;
    DeviceMatrix wq;
    DeviceMatrix wk;
    DeviceMatrix wv;
    DeviceMatrix wo;
    DeviceMatrix wo_gate;
    DeviceMatrix w_beta;
    DeviceMatrix w_decay;
    DeviceMatrix q_conv1d;
    DeviceMatrix k_conv1d;
    DeviceMatrix v_conv1d;
    DeviceVector a_log;
    DeviceVector dt_bias;
    DeviceVector o_norm;
};

struct DsaIndexerDeviceWeights {
    DeviceVector q_input_norm_weight;
    DeviceVector q_input_norm_bias;
    DeviceMatrix wq_b;
    DeviceMatrix wk;
    DeviceVector k_norm_weight;
    DeviceVector k_norm_bias;
    DeviceMatrix weights_proj;
};

struct SparseMqaDeviceWeights {
    DeviceVector attention_norm;
    WideResidualConnectionDevice connection;
    DeviceMatrix wq;
    DeviceMatrix wk;
    DeviceMatrix wv;
    DeviceMatrix wo;
    bool has_indexer = false;
    DsaIndexerDeviceWeights indexer;
};

struct DenseFfnDeviceWeights {
    DeviceVector ffn_norm;
    WideResidualConnectionDevice connection;
    DeviceMatrix w1;
    DeviceMatrix w2;
};

struct Mxfp4DeviceExpertPlane {
    std::uint32_t num_experts = 0u;
    std::uint32_t out_features = 0u;
    std::uint32_t weight_rows = 0u;
    std::uint32_t padded_k = 0u;
    std::uint64_t codes_batch_stride_bytes = 0u;
    std::uint64_t scales_batch_stride_bytes = 0u;
    std::uint32_t scale_row_stride_bytes = 0u;
    bool row_ref_exact = false;
    std::uint8_t* codes = nullptr;
    std::uint8_t* scales = nullptr;
    std::uint8_t* row_ref = nullptr;
};

struct Exl3DeviceExpertPlane {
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
    std::uint16_t* trellis = nullptr;
    std::uint16_t* suh = nullptr;
    std::uint16_t* svh = nullptr;
    quantization::exl3::RateBlock* expert_rates = nullptr;
};

struct HostColdExl3Experts {
    std::uint32_t num_experts = 0u;
    std::vector<std::uint16_t> w1_trellis;
    std::vector<std::uint16_t> w1_suh;
    std::vector<std::uint16_t> w1_svh;
    std::vector<std::uint16_t> w2_trellis;
    std::vector<std::uint16_t> w2_suh;
    std::vector<std::uint16_t> w2_svh;
    void* kmajor_host = nullptr;
    void* kmajor_dev = nullptr;
    std::size_t kmajor_bytes = 0u;
    bool kmajor_registered = false;
};

struct MoeRuntimeStats {
    std::uint64_t dec_routes = 0u;
    std::uint64_t dec_hot_routes = 0u;
    std::uint64_t dec_weight_u64 = 0u;
    std::uint64_t dec_hot_weight_u64 = 0u;
    std::uint64_t dec_cold_unique = 0u;
    std::uint64_t dec_tokens = 0u;
    std::uint64_t dec_calls = 0u;
    std::uint64_t pf_routes = 0u;
    std::uint64_t pf_hot_routes = 0u;
    std::uint64_t pf_weight_u64 = 0u;
    std::uint64_t pf_hot_weight_u64 = 0u;
    std::uint64_t pf_cold_unique = 0u;
    std::uint64_t pf_tokens = 0u;
    std::uint64_t pf_calls = 0u;
};

struct RoutedExpertsDevicePayload {
    RoutedExpertFormat format = RoutedExpertFormat::Mxfp4;
    Mxfp4DeviceExpertPlane w1_mxfp4;
    Mxfp4DeviceExpertPlane w2_mxfp4;
    Exl3DeviceExpertPlane w1_exl3;
    Exl3DeviceExpertPlane w2_exl3;
    Exl3DeviceExpertPlane w1_exl3_cold_host;
    Exl3DeviceExpertPlane w2_exl3_cold_host;
    std::int32_t* slot_map_dev = nullptr;
    std::uint32_t moe_layer_ordinal = 0u;
    bool has_cpu_offload = false;
    bool has_cold_host_gpu = false;
    std::uint32_t cold_expert_offset = 0u;
    unsigned cpu_moe_job = 0u;
};

struct LatentMoeDeviceWeights {
    DeviceVector ffn_norm;
    WideResidualConnectionDevice connection;
    bool has_shortcut = false;
    DeviceVector shortcut_reader_logit;
    DeviceVector shortcut_pre_norm;
    DeviceMatrix gate;
    DeviceVector router_biases;
    DeviceMatrix down_proj;
    DeviceVector latent_norm;
    DeviceMatrix up_proj;
    DeviceMatrix shared_w1;
    DeviceMatrix shared_w2;
    RoutedExpertsDevicePayload routed;
};

struct BlockDeviceWeights {
    BlockSpec spec{};
    GdpDeviceWeights gdp;
    SparseMqaDeviceWeights attn;
    DenseFfnDeviceWeights dense_ffn;
    LatentMoeDeviceWeights moe;
};

struct MtpLayerDeviceWeights {
    std::uint32_t layer_index = 0u;
    SparseMqaDeviceWeights attn;
    bool is_moe = false;
    bool has_shortcut = false;
    DenseFfnDeviceWeights dense_ffn;
    LatentMoeDeviceWeights moe;
};

struct MtpDeviceWeights {
    bool loaded = false;
    bool use_megatron_norm = true;
    DeviceVector norm_e;
    DeviceVector norm_h;
    DeviceMatrix linear;
    DeviceVector norm;
    std::vector<MtpLayerDeviceWeights> layers;
};

struct RankDeviceWeights {
    DeviceMatrix tok_embeddings;
    DeviceVector final_norm;
    DeviceVector wide_readout_logit;
    DeviceMatrix output_weight;
    std::vector<BlockDeviceWeights> blocks;
    MtpDeviceWeights mtp;
    std::uint64_t total_weight_bytes = 0u;
    std::uint64_t mtp_weight_bytes = 0u;
};

struct RankStatePool {
    std::uint32_t max_seq_len = 0u;
    std::uint32_t local_max_seq_len = 0u;
    std::uint32_t max_slots = 1u;
    std::uint32_t total_local_pages = 0u;
    std::uint32_t max_local_pages_per_slot = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t mtp_seq_len = 0u;
    DcpPagePlan dcp{};
    ResolvedKvCacheFormat kv_format{};
    ResolvedKvCacheFormat mtp_kv_format{};
    bool fp8_kv_cache = false;
    bool fp8_indexer = false;
    bool mtp_fp8_kv_cache = false;
    bool mtp_fp8_indexer = false;
    std::uint32_t kv_row_bytes = 0u;
    std::uint32_t indexer_row_bytes = 0u;

    std::size_t gdp_ssm_slot_stride = 0u;
    std::size_t gdp_q_conv_slot_stride = 0u;
    std::size_t gdp_k_conv_slot_stride = 0u;
    std::size_t gdp_v_conv_slot_stride = 0u;

    std::vector<float*> gdp_ssm_states;
    std::vector<bf16_t*> gdp_q_conv_states;
    std::vector<bf16_t*> gdp_k_conv_states;
    std::vector<bf16_t*> gdp_v_conv_states;

    std::uint32_t gdp_snapshot_slots = 0u;
    std::vector<float*> gdp_ssm_snapshots;
    std::vector<bf16_t*> gdp_q_conv_snapshots;
    std::vector<bf16_t*> gdp_k_conv_snapshots;
    std::vector<bf16_t*> gdp_v_conv_snapshots;

    float** gdp_ssm_states_dev = nullptr;
    float** gdp_ssm_snapshots_dev = nullptr;
    bf16_t** gdp_q_conv_states_dev = nullptr;
    bf16_t** gdp_q_conv_snapshots_dev = nullptr;
    bf16_t** gdp_k_conv_states_dev = nullptr;
    bf16_t** gdp_k_conv_snapshots_dev = nullptr;
    bf16_t** gdp_v_conv_states_dev = nullptr;
    bf16_t** gdp_v_conv_snapshots_dev = nullptr;
    std::uint32_t* rollback_slots_dev = nullptr;
    std::uint32_t* rollback_snap_idx_dev = nullptr;
    std::uint32_t* keep_counts_dev = nullptr;
    std::int32_t* page_table_dev = nullptr;
    bf16_t* slot_mtp_prev_hidden = nullptr;

    std::vector<std::uint8_t*> mqa_kv_fp8;
    std::vector<bf16_t*> mqa_k_bf16;
    std::vector<bf16_t*> mqa_v_bf16;
    std::vector<std::uint8_t*> mqa_k_rotg4;
    std::vector<std::uint8_t*> mqa_v_rotg4;
    std::vector<std::uint16_t*> mqa_k_sink;
    std::vector<std::uint16_t*> mqa_v_sink;

    std::vector<std::uint8_t*> dsa_k_fp8;
    std::vector<float*> dsa_k_fp8_scales;
    std::vector<bf16_t*> dsa_k_bf16;

    std::vector<std::uint8_t*> mtp_mqa_kv_fp8;
    std::vector<bf16_t*> mtp_mqa_k_bf16;
    std::vector<bf16_t*> mtp_mqa_v_bf16;
    std::vector<std::uint8_t*> mtp_mqa_k_rotg4;
    std::vector<std::uint8_t*> mtp_mqa_v_rotg4;
    std::vector<std::uint16_t*> mtp_mqa_k_sink;
    std::vector<std::uint16_t*> mtp_mqa_v_sink;
    std::vector<std::uint8_t*> mtp_dsa_k_fp8;
    std::vector<float*> mtp_dsa_k_fp8_scales;
    std::vector<bf16_t*> mtp_dsa_k_bf16;
};

struct BatchArgmax {
    float values[kMistral5MaxBatchRows];
    std::int32_t ids[kMistral5MaxBatchRows];
};

static_assert(sizeof(BatchArgmax) == 2 * kMistral5MaxBatchRows * sizeof(float));

struct RankWorkspace {
    std::uint32_t max_batch_rows = 0u;
    std::uint32_t dsa_score_rows = 0u;
    std::uint32_t dsa_score_stride = 0u;
    std::uint32_t logits_max_rows = 0u;
    float* residual_streams = nullptr;
    bf16_t* mixer_in = nullptr;
    bf16_t* mixer_out = nullptr;
    bf16_t* ffn_in = nullptr;
    bf16_t* ffn_out = nullptr;
    bf16_t* shortcut_in = nullptr;

    bf16_t* gdp_q = nullptr;
    bf16_t* gdp_k = nullptr;
    bf16_t* gdp_v = nullptr;
    bf16_t* gdp_q_conv = nullptr;
    bf16_t* gdp_k_conv = nullptr;
    bf16_t* gdp_v_conv = nullptr;
    bf16_t* gdp_gate = nullptr;
    bf16_t* gdp_decay_logits = nullptr;
    bf16_t* gdp_beta_logits = nullptr;
    float* gdp_log_decay = nullptr;
    float* gdp_beta = nullptr;
    bf16_t* gdp_rec_out = nullptr;
    bf16_t* gdp_norm_out = nullptr;
    float* gdp_wy_workspace = nullptr;
    std::size_t gdp_wy_workspace_floats = 0u;

    bf16_t* attn_q = nullptr;
    bf16_t* attn_k = nullptr;
    bf16_t* attn_v = nullptr;
    bf16_t* attn_out = nullptr;
    bf16_t* dsa_q_normed = nullptr;
    bf16_t* dsa_q = nullptr;
    bf16_t* dsa_k = nullptr;
    bf16_t* dsa_k_normed = nullptr;
    bf16_t* dsa_weights = nullptr;
    std::uint8_t* dsa_q_fp8 = nullptr;
    float* dsa_q_wscale = nullptr;
    float* dsa_scores = nullptr;
    std::int32_t* dsa_topk_indices = nullptr;
    std::uint32_t* dsa_topk_counts = nullptr;
    std::uint32_t* dsa_topk_part_hist = nullptr;
    std::uint32_t* dsa_topk_state = nullptr;
    std::uint32_t* dsa_topk_cand_idx = nullptr;
    std::uint32_t* dsa_topk_cand_key = nullptr;
    std::uint32_t dsa_topk_cand_cap = 0u;

    // Decode Split-K FlashDecoding scratch buffers (allocated when head_dim==256 && n_heads==16).
    float* mqa_splitk_o = nullptr;
    float* mqa_splitk_lse = nullptr;
    std::uint32_t mqa_splitk_slots = 0u;

    // S3-F DCP scratch buffers (allocated when dcp.enabled == true).
    bf16_t* dcp_attn_q_full = nullptr;
    float* dcp_partial_o = nullptr;
    float* dcp_partial_lse = nullptr;
    float* dcp_local_topk_scores = nullptr;
    std::int32_t* dcp_local_topk_pos = nullptr;
    std::uint32_t* dcp_local_topk_counts = nullptr;
    std::int32_t* dcp_owned_local_slots = nullptr;
    std::uint32_t* dcp_owned_counts = nullptr;

    bf16_t* dense_mid = nullptr;
    bf16_t* shared_mid = nullptr;
    bf16_t* shared_out = nullptr;
    float* router_logits = nullptr;
    std::int32_t* topk_ids = nullptr;
    float* topk_weights = nullptr;
    bf16_t* latent_in = nullptr;
    bf16_t* latent_acc = nullptr;
    bf16_t* latent_normed = nullptr;
    bf16_t* routed_out = nullptr;

    std::uint32_t* moe_group_expert = nullptr;
    std::uint32_t* moe_group_rows = nullptr;
    std::uint32_t* moe_group_count = nullptr;
    std::uint32_t* moe_expert_group_begin = nullptr;
    std::int32_t* moe_w1_row_index = nullptr;
    std::int32_t* moe_token_slot_row = nullptr;
    std::uint32_t moe_group_capacity = 0u;

    std::uint8_t* mxfp4_act_codes = nullptr;
    float* mxfp4_act_scales = nullptr;
    std::uint8_t* exl3_moe_act_codes = nullptr;
    float* exl3_moe_act_scales = nullptr;
    std::uint32_t exl3_moe_max_k = 0u;
    bf16_t* moe_w1_out = nullptr;
    bf16_t* moe_w2_out = nullptr;
    std::uint32_t mxfp4_w1_code_stride = 0u;
    std::uint32_t mxfp4_w1_scale_stride = 0u;
    std::uint32_t mxfp4_w2_code_stride = 0u;
    std::uint32_t mxfp4_w2_scale_stride = 0u;

    std::int8_t* exl3_act_codes = nullptr;
    float* exl3_act_scales = nullptr;
    float* exl3_yprime = nullptr;
    std::int8_t* exl3_dense = nullptr;
    std::uint32_t* exl3_ctl = nullptr;
    std::uint32_t* exl3_decode_ctl = nullptr;
    std::uint32_t exl3_max_k = 0u;
    std::size_t exl3_yprime_floats = 0u;
    std::size_t exl3_dense_bytes = 0u;
    std::uint32_t exl3_ctl_words = 0u;
    std::uint32_t exl3_decode_ctl_words = 0u;

    std::uint8_t* mxfp8_act_codes = nullptr;
    std::uint8_t* mxfp8_act_scales = nullptr;
    std::uint32_t mxfp8_max_k = 0u;

    Mistral5StepDescriptor* step_desc = nullptr;
    Mistral5BatchDescriptor* batch_desc = nullptr;
    BatchArgmax* batch_argmax = nullptr;
    std::int32_t* token_ids = nullptr;
    bf16_t* final_hidden = nullptr;
    bf16_t* mtp_prev_hidden = nullptr;
    bf16_t* mtp_concat = nullptr;
    bf16_t* mtp_x = nullptr;
    bf16_t* mtp_residual = nullptr;
    bf16_t* mtp_hidden_out = nullptr;
    bf16_t* mtp_proposal_q = nullptr;
    Mistral5BatchDescriptor* mtp_proposal_desc = nullptr;
    float* logits_f32 = nullptr;
    bf16_t* tp_reduce_buf = nullptr;
    float* tp_argmax_vals = nullptr;
    std::int32_t* tp_argmax_ids = nullptr;
    float* mtp_top2_vals = nullptr;
    std::int32_t* mtp_top2_ids = nullptr;
    void* top_p_scratch = nullptr;
};

struct RankResidency {
    int device_id = 0;
    std::uint32_t tp_rank = 0u;
    TpShardPlan tp{};
    DcpPagePlan dcp{};
    std::unique_ptr<gpu::GpuArena> arena;
    hipStream_t stream = nullptr;
    hipStream_t aux_stream = nullptr;
    hipEvent_t aux_start_ev = nullptr;
    hipEvent_t aux_done_ev = nullptr;
    hipEvent_t descriptor_uploaded = nullptr;
    Mistral5StepDescriptor host_descriptor{};
    Mistral5BatchDescriptor host_batch_desc{};
    BatchArgmax host_batch_argmax{};
    std::vector<std::int32_t> host_page_table;
    P2pAbort* abort_device = nullptr;
    std::uint64_t barrier_timeout_ticks = 0u;
    RankDeviceWeights weights{};
    RankStatePool state{};
    RankWorkspace ws{};
    std::unique_ptr<execution::CpuMoe> cpu_moe;
    std::int32_t* moe_slot_map_dev = nullptr;
    std::vector<std::unique_ptr<HostColdExl3Experts>> host_cold_experts;
    std::uint64_t* moe_profile_counts_dev = nullptr;
    std::uint32_t moe_profile_layers = 0u;
    std::uint32_t moe_profile_experts = 0u;
    std::string moe_profile_dump_path;
    MoeRuntimeStats* moe_stats_dev = nullptr;
};

struct ResidencyOptions {
    std::vector<int> devices;
    std::uint32_t max_seq_len = 2048u;
    std::uint32_t max_batch_rows = kDefaultMistral5MaxBatchRows;
    std::uint32_t max_concurrent_requests = 1u;
    std::size_t arena_bytes_per_rank = 0u;
    bool force_bf16_kv = false;
    KvCacheSpec kv_cache_spec{};
    bool validate_qscales = true;
    bool enable_mtp = true;
    DcpMode dcp_mode = DcpMode::Auto;
    std::uint32_t dcp_page_size = kDcpPageSize;
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto;
    GraphMode graph_mode = GraphMode::Auto;
    MkMode mk_mode = MkMode::Auto;
    Mistral5McuMode mcu_mode = Mistral5McuMode::Auto;
    std::int32_t moe_vram_experts = -1;
    std::uint32_t moe_cpu_threads = 0u;
};

struct Residency {
    Mistral5Config config{};
    std::uint32_t tp_size = 1u;
    std::uint32_t max_concurrent_requests = 1u;
    std::uint32_t total_local_pages = 0u;
    bool dcp_enabled = false;
    std::uint32_t dcp_page_size = kDcpPageSize;
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto;
    bool mxfp8_enabled = false;
    GraphMode graph_mode = GraphMode::Auto;
    bool graph_enabled = false;
    MkMode mk_mode = MkMode::Auto;
    bool mk_enabled = false;
    Mistral5McuMode mcu_mode = Mistral5McuMode::Auto;
    bool mcu_enabled = false;
    bool moe_offload_enabled = false;
    int decode_split_mode = 1; // 0 = cpu, 1 = gpu
    const char* decode_split_reason = "default_gpu";
    std::uint32_t moe_hot_experts = 0u;
    bool mtp_loaded = false;
    Mistral5SwitchTopology4 switch_topology{};
    std::vector<RankResidency> ranks;
    bool p2p_enabled = false;
    P2pAbort* abort_host = nullptr;
    std::size_t p2p_comm_slot_elems = 0u;
    std::vector<bf16_t*> p2p_comm_bufs;
    std::vector<bf16_t*> p2p_hier_bufs;
    std::vector<std::uint32_t*> p2p_signal_flags;
    std::vector<std::uint32_t*> p2p_epoch_counters;
    std::vector<bf16_t*> host_reduce_staging;
    std::vector<void*> host_top_p_staging;
    float* top_p_logits_f32 = nullptr;
    std::uint32_t top_p_logits_rows = 0u;

    // S3-F DCP cross-rank staging buffers (allocated when dcp_enabled).
    std::size_t dcp_p2p_q_slot_elems = 0u;
    std::size_t dcp_p2p_o_slot_elems = 0u;
    std::size_t dcp_p2p_lse_slot_elems = 0u;
    std::size_t dcp_p2p_topk_slot_elems = 0u;
    std::size_t dcp_p2p_topk_rows_slot = 0u;
    std::uint32_t dcp_p2p_peer_slots = 1u;
    std::vector<bf16_t*> dcp_p2p_q_bufs;
    std::vector<float*> dcp_p2p_o_bufs;
    std::vector<float*> dcp_p2p_lse_bufs;
    std::vector<float*> dcp_p2p_topk_scores;
    std::vector<std::int32_t*> dcp_p2p_topk_pos;
    std::vector<std::uint32_t*> dcp_p2p_topk_counts;
    std::vector<bf16_t*> dcp_host_q_staging;
    std::vector<float*> dcp_host_o_staging;
    std::vector<float*> dcp_host_lse_staging;
    std::vector<float*> dcp_host_topk_scores;
    std::vector<std::int32_t*> dcp_host_topk_pos;
    std::vector<std::uint32_t*> dcp_host_topk_counts;
    std::vector<std::int32_t*> dcp_host_owned_slots;
    std::vector<std::uint32_t*> dcp_host_owned_counts;

    CheckpointLoadStats load_stats{};

    static Result<std::unique_ptr<Residency>> load(
        const std::string& model_dir,
        const ResidencyOptions& options);

    ~Residency();
    Status reset_state();
    Status reset_slot_state(std::uint32_t slot_id);
    Status shutdown() noexcept;
};

// 2 ランクで全ページを保持する場合も、各ランクの 8 ヘッドを同じページ順で集約する。
inline bool use_replicated_tp2_wmma(const Mistral5Config& cfg, const TpShardPlan& tp) noexcept {
    return tp.tp_size == 2u && cfg.n_heads == 16u && tp.local_attn_heads == 8u &&
           cfg.head_dim == 256u && tp.local_attn_kv_heads == 1u;
}

struct RankVramBreakdown {
    std::size_t weight_bytes = 0u;
    std::size_t mtp_weight_bytes = 0u;
    std::size_t gdp_state_bytes = 0u;
    std::size_t gdp_snapshot_ring_bytes = 0u;
    std::size_t kv_cache_bytes = 0u;
    std::size_t kv_sink_bytes = 0u;
    std::size_t dsa_indexer_bytes = 0u;
    std::size_t mtp_kv_dsa_bytes = 0u;
    std::size_t workspace_bytes = 0u;
    std::size_t communication_bytes = 0u;
    std::size_t total_bytes = 0u;
    double kv_dsa_bytes_per_token_per_rank = 0.0;
    bool dcp_enabled = false;
    std::uint32_t dcp_world = 1u;
    std::uint32_t local_max_seq_len = 0u;
    std::uint32_t num_concurrent_requests = 1u;
    bool mxfp8_enabled = false;
    std::size_t mxfp8_vram_saved_bytes = 0u;
};

inline constexpr std::size_t kMistral5AutoTrimHeadroomBytes = 1280ull * 1024ull * 1024ull;
inline constexpr std::size_t kMistral5MinP2pRuntimeHeadroomBytes = 768ull * 1024ull * 1024ull;
inline constexpr std::size_t kMistral5MinSingleGpuRuntimeHeadroomBytes = 256ull * 1024ull * 1024ull;

struct KvAutoTrimPlan {
    std::uint32_t total_local_pages = 0u;
    std::size_t arena_bytes = 0u;
    std::size_t communication_bytes = 0u;
    std::size_t runtime_headroom_bytes = 0u;
    bool fits = false;
};

KvAutoTrimPlan plan_rank_kv_pages_and_arena(
    const RankVramBreakdown& est_full,
    std::uint32_t max_slots,
    std::uint32_t per_slot_local_pages,
    std::size_t free_vram_bytes,
    std::uint32_t tp_size) noexcept;

std::uint32_t compute_dsa_score_rows(std::uint32_t max_batch_rows, std::uint32_t score_stride) noexcept;

RankVramBreakdown estimate_rank_vram_breakdown(
    const Mistral5Config& config,
    const TpShardPlan& tp,
    std::uint32_t max_seq_len,
    std::uint32_t max_batch_rows,
    bool force_bf16_kv,
    DcpMode dcp_mode = DcpMode::Auto,
    std::uint32_t num_concurrent_requests = 1u,
    bool include_mtp_kv = false,
    std::uint32_t dcp_page_size = kDcpPageSize,
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto,
    KvCacheSpec kv_cache_spec = {},
    std::int32_t moe_vram_experts_override = -1);

std::size_t estimate_rank_vram_bytes(
    const Mistral5Config& config,
    const TpShardPlan& tp,
    std::uint32_t max_seq_len,
    std::uint32_t max_batch_rows,
    bool force_bf16_kv,
    DcpMode dcp_mode = DcpMode::Auto,
    std::uint32_t num_concurrent_requests = 1u,
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto,
    KvCacheSpec kv_cache_spec = {});

}
