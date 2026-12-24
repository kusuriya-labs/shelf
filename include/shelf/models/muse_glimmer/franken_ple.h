#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/ple/table.h>
#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace shelf::muse_glimmer {

inline constexpr std::uint32_t kFrankenPleDim = 2048u;
inline constexpr std::uint32_t kFrankenHiddenDim = 6656u;
inline constexpr std::uint32_t kFrankenGateRank = 64u;
inline constexpr std::uint32_t kDeltaPleRank = 64u;
inline constexpr std::uint32_t kDeltaPleMaxRank = 512u;
inline constexpr std::uint32_t kDeltaPleMaxGateDim = 64u;
inline constexpr std::uint32_t kDeltaPleMaxAttrCands = 4u;
inline constexpr std::uint32_t kDeltaPleRecentEntCap = 16u;
inline constexpr std::uint32_t kDeltaPleMaxSlots = 65536u;
inline constexpr std::uint32_t kSemL2MaxQueryDim = 128u;
inline constexpr std::uint32_t kSemL2MaxRank = 256u;
inline constexpr std::uint32_t kSemL2MaxSteps = 8u;
inline constexpr std::uint32_t kSemL2MaxClusters = 256u;
inline constexpr std::uint32_t kFeedbackRingCap = 1024u;
inline constexpr std::uint32_t kMip2PresenceWords = 2048u;
inline constexpr std::uint32_t kShallowPleMaxDim = 2048u;
inline constexpr std::uint32_t kShallowPleMaxHeads = 16u;
inline constexpr std::uint32_t kShallowPleMaxGateDim = 128u;
inline constexpr std::uint32_t kShallowPleMaxConvWidth = 4u;
inline constexpr std::uint32_t kMip1PoolSlots = 16384u;

struct ShallowPleDeviceView {
    const bf16_t* e_conv = nullptr;
    const bf16_t* w_val = nullptr;
    const bf16_t* w_key = nullptr;
    const bf16_t* w_q = nullptr;
    std::uint32_t ple_dim = 0u;
    std::uint32_t gate_dim = 0u;
    std::uint32_t inject_layer = 1u;
    float alpha = 0.0f;
    float gate_scale = 1.0f;
    float gate_bias = 0.0f;
};

enum class FrankenPleMode : std::uint8_t {
    Off = 0u,
    RealHash = 1u,
    ShuffledHash = 2u,
};

struct FrankenPleConfig {
    FrankenPleMode mode = FrankenPleMode::Off;
    float alpha = 0.0f;
    std::uint64_t shuffle_seed = 0x5EED20261224ULL;
    bool abstain_gated = false;
    bool delta_ple_enabled = false;
    float delta_ple_alpha = 1.0f;
    bool semantic_l2_enabled = false;
    float semantic_l2_alpha = 2.5f;
    float semantic_l2_tau_sim = 0.0f;
    float semantic_l2_tau_margin = 0.0f;
    bool shallow_ple_enabled = false;
    bool shallow_ple_shuffled = false;
    float shallow_ple_alpha = 0.0f;
    std::uint64_t shallow_ple_shuffle_seed = 0x5EED20261224ULL;
};

struct FrankenPleStats {
    std::uint64_t l2_injections = 0u;
    std::uint64_t l2_skipped = 0u;
    std::uint64_t l1_lookups = 0u;
    std::uint64_t l1_hits = 0u;
    std::uint64_t sem_l2_lookups = 0u;
    std::uint64_t sem_l2_blocked_l1 = 0u;
    std::uint64_t sem_l2_blocked_unknown_entity = 0u;
    std::uint64_t sem_l2_dispatches = 0u;
    std::uint64_t feedback_events = 0u;
    std::uint64_t mip1_hits = 0u;
    std::uint64_t mip0_page_faults = 0u;
    std::uint64_t shallow_ple_injections = 0u;
};

struct alignas(8) FeedbackEntry {
    std::uint64_t key_or_entry = 0u;
    std::uint32_t kind = 0u;
    std::uint32_t pos = 0u;
};

struct alignas(8) DeltaPleSlot {
    std::uint64_t key_sig = 0u;
    float scale = 0.0f;
    std::int8_t val_i8[kDeltaPleRank]{};
};

class CausalUtf8SuffixBridge {
public:
    Status load_tokenizers(const std::string& muse_tokenizer_json,
                           const std::string& qwen4_tokenizer_json);
    void reset() noexcept;
    void push_muse_token(std::int32_t tok_id) noexcept;
    void resolve_qwen4_tail3(std::int32_t out_ids[3]) const noexcept;
    bool loaded() const noexcept { return loaded_; }
    std::size_t muse_vocab_size() const noexcept { return muse_offsets_.size() > 0u ? muse_offsets_.size() - 1u : 0u; }

private:
    bool loaded_ = false;
    std::vector<std::uint8_t> muse_blob_;
    std::vector<std::uint32_t> muse_offsets_;
    std::vector<std::uint8_t> muse_is_special_;
    std::array<std::unordered_map<std::string, std::int32_t>, 33u> qwen4_by_len_;
    std::uint32_t qwen4_max_len_ = 0u;
    std::int32_t qwen4_eos_id_ = 248044;
    std::array<std::uint8_t, 512u> ring_{};
    std::uint32_t ring_len_ = 0u;
};

class FrankenPleRuntime {
public:
    FrankenPleRuntime() = default;
    ~FrankenPleRuntime();

    FrankenPleRuntime(const FrankenPleRuntime&) = delete;
    FrankenPleRuntime& operator=(const FrankenPleRuntime&) = delete;

    Status load_qwen4_donor(const std::string& qwen4_model_dir,
                            const std::string& muse_model_dir);
    Status load_bridge_file(const std::string& sfple_path, int device_id);
    Status load_delta_ple_file(const std::string& sfdple_path, int device_id);
    Status load_muse_vocab(const std::string& muse_tokenizer_json);
    Status load_semantic_l2_file(const std::string& sfl2m_path, int device_id);
    Status load_shallow_ple_file(const std::string& sfmp_path, int device_id);

    void set_config(const FrankenPleConfig& cfg);
    FrankenPleConfig config() const;
    FrankenPleStats stats() const;
    void reset_stats();
    void reset_sequence();
    void push_token(std::int32_t muse_token_id);
    void seed_prompt_tokens(const std::int32_t* toks, std::uint32_t count, std::uint32_t slot = 0u);
    void sync_tokens_for_step(
        int device_id,
        const std::int32_t* h_toks,
        std::uint32_t rows,
        std::uint32_t first_pos,
        std::uint32_t slot = 0u);
    void sync_tokens_for_batch(
        int device_id,
        const std::int32_t* h_toks,
        const std::uint32_t* h_slots,
        const std::uint32_t* h_positions,
        std::uint32_t rows);

    bool prepare_step_for_mcu(
        int device_id,
        const std::int32_t* dev_token_ids,
        const std::uint32_t* dev_row_positions,
        const std::uint32_t* dev_rope_positions,
        std::uint32_t rows,
        std::uint32_t out_row_count,
        std::uint32_t num_requests,
        bool has_tree_mask,
        bool abstain_triggered,
        hipStream_t stream,
        const std::uint32_t* dev_row_sequence_slots = nullptr,
        const std::int32_t* dev_tree_row_parent = nullptr,
        const std::uint32_t* dev_tree_has_mask = nullptr);

    bool prepare_host_step_for_test(
        int device_id,
        const std::int32_t* h_toks,
        std::uint32_t rows,
        std::uint32_t first_pos,
        std::uint32_t out_row_count,
        std::uint32_t num_requests,
        const std::uint32_t* h_rope_positions,
        bool has_tree_mask,
        bool abstain_triggered,
        std::uint32_t slot = 0u,
        const std::int32_t* h_tree_row_parent = nullptr);

    bool prepare_host_batch_step_for_test(
        int device_id,
        const std::int32_t* h_toks,
        const std::uint32_t* h_slots,
        const std::uint32_t* h_positions,
        std::uint32_t rows,
        const std::uint32_t* h_out_slots,
        std::uint32_t out_row_count,
        bool abstain_triggered);

    bool has_staged_step(int device_id) const noexcept;
    bool has_prepared_step(int device_id) const noexcept;
    void clear_staged_step(int device_id) noexcept;
    std::uint64_t delta_num_slots() const noexcept;
    std::uint32_t delta_rank() const noexcept;
    std::uint32_t delta_gate_dim() const noexcept;
    std::uint32_t delta_way_count() const noexcept;
    bool delta_is_mmap() const noexcept;
    bool semantic_l2_loaded() const noexcept;
    std::uint32_t semantic_l2_num_entries() const noexcept;
    std::uint32_t semantic_l2_num_clusters() const noexcept;
    std::uint32_t semantic_l2_query_dim() const noexcept;
    bool contains_unknown_entity_for_test(const std::int32_t* toks, std::uint32_t count) const;
    std::vector<FeedbackEntry> drain_feedback(int device_id = -1);
    bool shallow_ple_loaded() const noexcept;
    bool shallow_ple_active() const noexcept {
        return shallow_active_flag_.load(std::memory_order_acquire);
    }
    std::uint32_t shallow_ple_inject_layer() const noexcept;
    std::uint64_t shallow_ple_num_slots() const noexcept;
    std::uint32_t shallow_ple_dim() const noexcept;
    bool shallow_ple_is_mmap() const noexcept;
    ShallowPleDeviceView prepare_shallow_ple_step(
        int device_id,
        const std::int32_t* h_toks,
        std::uint32_t rows,
        std::uint32_t first_pos,
        hipStream_t stream);
    ShallowPleDeviceView prepare_shallow_ple_for_mcu(
        int device_id,
        const std::int32_t* dev_token_ids,
        const std::uint32_t* dev_row_positions,
        std::uint32_t rows,
        std::uint32_t num_requests,
        hipStream_t stream);
    Status apply_shallow_ple_direct(
        bf16_t* hidden_device,
        std::uint32_t rows,
        int device_id,
        const std::int32_t* dev_token_ids,
        const std::uint32_t* dev_row_positions,
        std::uint32_t num_requests,
        hipStream_t stream);

    static std::uint32_t primary_chain_rows(
        const std::uint32_t* h_rope_positions,
        std::uint32_t rows,
        bool has_tree_mask) noexcept;

    bool fast_active() const noexcept {
        return active_flag_.load(std::memory_order_acquire);
    }

    Status apply_readout_injection(
        bf16_t* hidden_device,
        std::uint32_t rows,
        bool abstain_triggered,
        int device_id,
        hipStream_t stream,
        std::uint32_t out_row_count = 1u,
        const std::uint32_t* out_slots = nullptr,
        std::uint32_t num_requests = 1u);

    Status shutdown() noexcept;

private:
    static constexpr std::size_t kMaxDevices = 8u;
    static constexpr std::size_t kMaxSeqSlots = 64u;
    static constexpr std::uint32_t kMaxVerifyRows = 32u;

    struct CompletedEnt {
        std::uint64_t sig = 0u;
        std::uint32_t pos = 0u;
    };
    struct RecentEnt {
        std::uint64_t sig = 0u;
        std::uint32_t pos = 0u;
    };
    struct ChannelEvent {
        std::uint32_t pos = 0u;
        std::uint8_t state = 0u;
        std::uint8_t saw_assistant = 0u;
        std::uint8_t saw_eq_user = 0u;
        std::uint8_t is_user_turn = 0u;
    };
    struct SeqState {
        std::vector<std::int32_t> tok_history;
        std::vector<CompletedEnt> completed_ents;
        std::vector<RecentEnt> recent_ents;
        std::vector<ChannelEvent> channel_events;
        std::uint32_t seq_len = 0u;
        std::uint32_t last_tree_pos = 0u;
        std::uint32_t last_tree_rows = 0u;
        std::array<std::int32_t, kMaxVerifyRows> last_tree_toks{};
        std::array<std::int32_t, kMaxVerifyRows> last_tree_parent{};
    };
    struct DeltaDeviceState {
        bf16_t* d_delta_w_out = nullptr;
        std::size_t d_delta_w_out_elems = 0u;
        bf16_t* d_delta_w_gate = nullptr;
        std::size_t d_delta_w_gate_elems = 0u;
        float* d_delta_vec = nullptr;
        float* d_delta_key = nullptr;
        std::uint32_t* d_delta_meta = nullptr;
        std::uint32_t* d_mip2_presence = nullptr;
        bf16_t* d_sem_w_q = nullptr;
        std::size_t d_sem_w_q_elems = 0u;
        bf16_t* d_sem_w_out = nullptr;
        std::size_t d_sem_w_out_elems = 0u;
        std::int8_t* d_sem_centroids_i8 = nullptr;
        float* d_sem_centroids_sc = nullptr;
        std::uint32_t* d_sem_cluster_offsets = nullptr;
        std::int8_t* d_sem_keys_i8 = nullptr;
        float* d_sem_keys_sc = nullptr;
        std::uint32_t* d_sem_num_steps = nullptr;
        std::int32_t* d_sem_step_toks = nullptr;
        std::int8_t* d_sem_vals_i8 = nullptr;
        float* d_sem_vals_sc = nullptr;
        std::size_t d_sem_entries_cap = 0u;
        std::size_t d_sem_clusters_cap = 0u;
        std::uint32_t d_sem_rank_cap = 0u;
        std::uint32_t d_sem_qdim_cap = 0u;
        std::uint32_t d_sem_steps_cap = 0u;
        std::int32_t* d_sem_state = nullptr;
        FeedbackEntry* d_feedback_ring = nullptr;
        std::uint32_t* d_feedback_head = nullptr;
        bf16_t* d_shallow_w_val = nullptr;
        std::size_t d_shallow_w_val_elems = 0u;
        bf16_t* d_shallow_w_key = nullptr;
        std::size_t d_shallow_w_key_elems = 0u;
        bf16_t* d_shallow_w_q = nullptr;
        std::size_t d_shallow_w_q_elems = 0u;
        bf16_t* d_shallow_e_conv = nullptr;
        std::size_t d_shallow_e_conv_elems = 0u;
        std::uint8_t* d_mip1_pool = nullptr;
        std::size_t d_mip1_pool_bytes = 0u;
        std::vector<std::uint64_t> mip1_tags;
        std::vector<std::int32_t> shallow_tok_hist;
        std::vector<float> shallow_conv_ring;
        std::uint32_t shallow_seq_len = 0u;
        std::vector<bf16_t> h_shallow_e_conv;
        bool sem_reset_pending = true;
        bool staged_needs_sem_l2 = false;
        std::array<SeqState, kMaxSeqSlots> seq_states;
        std::uint32_t active_slot = 0u;
        std::vector<float> h_delta_stage;
        std::vector<float> h_delta_key_stage;
        std::array<std::uint32_t, static_cast<std::size_t>(kMaxVerifyRows) * 2u> h_delta_meta{};
        std::uint32_t staged_hit_mask = 0u;
        std::uint32_t staged_eval_rows = 0u;
        std::uint32_t staged_total_rows = 0u;
        bool staged_valid = false;
        bool staged_prepared = false;
        bool staged_needs_l2 = false;
    };

    void update_active_locked();
    void close_delta_mmap_locked() noexcept;
    void close_sem_mmap_locked() noexcept;
    void close_shallow_mmap_locked() noexcept;
    Status ensure_delta_device_locked(int device_id);
    Status ensure_sem_l2_device_locked(int device_id);
    Status ensure_shallow_device_locked(int device_id, std::uint32_t min_rows);
    void free_sem_l2_device_locked(DeltaDeviceState& ds, hipError_t& first) noexcept;
    void free_shallow_device_locked(DeltaDeviceState& ds, hipError_t& first) noexcept;
    bool delta_loaded_locked() const noexcept;
    bool sem_l2_loaded_locked() const noexcept;
    bool shallow_loaded_locked() const noexcept;
    void compute_shallow_e_conv_locked(
        DeltaDeviceState& ds,
        const std::int32_t* h_toks,
        std::uint32_t rows,
        std::uint32_t first_pos);
    bool detect_unknown_identifier_locked(const std::int32_t* toks, std::size_t count) const noexcept;
    void record_host_feedback_locked(std::uint64_t key_or_entry, std::uint32_t kind, std::uint32_t pos);
    void scan_recent_ents_locked(
        const std::int32_t* ptr_toks,
        std::uint32_t n_toks,
        std::uint32_t base_pos,
        std::vector<RecentEnt>& out_recent,
        const std::vector<ChannelEvent>* channels = nullptr,
        std::vector<CompletedEnt>* out_completed = nullptr) const;
    void sync_tokens_for_step_locked(
        int device_id,
        const std::int32_t* h_toks,
        std::uint32_t rows,
        std::uint32_t first_pos,
        std::uint32_t slot);
    void sync_tokens_for_batch_locked(
        int device_id,
        const std::int32_t* h_toks,
        const std::uint32_t* h_slots,
        const std::uint32_t* h_positions,
        std::uint32_t rows);
    std::uint32_t eval_delta_ple_locked(
        DeltaDeviceState& ds,
        std::uint32_t rows,
        std::uint32_t out_row_count,
        std::uint32_t& out_eval_rows,
        const std::uint32_t* out_slots = nullptr);
    std::uint32_t eval_delta_ple_tree_locked(
        DeltaDeviceState& ds,
        std::uint32_t slot,
        const std::int32_t* h_toks,
        const std::int32_t* h_tree_parent,
        std::uint32_t rows,
        std::uint32_t first_pos,
        std::uint32_t& out_eval_rows);
    void reconcile_last_tree_branch_locked(
        int device_id,
        std::uint32_t slot,
        std::uint32_t first_pos,
        std::int32_t cur_root_tok);
    static std::uint32_t compute_primary_chain_rows(
        const std::uint32_t* h_rope_positions,
        std::uint32_t rows,
        bool has_tree_mask) noexcept;
    static std::uint64_t splitmix64(std::uint64_t x) noexcept;
    static std::uint64_t hash_muse_ngram(const std::int32_t* toks, std::uint32_t n) noexcept;

    mutable std::mutex mu_;
    std::atomic<bool> active_flag_{false};
    std::atomic<bool> shallow_active_flag_{false};
    FrankenPleConfig cfg_{};
    FrankenPleStats stats_{};

    CausalUtf8SuffixBridge bridge_;
    std::shared_ptr<const ::shelf::qwen4::PleTable> donor_table_;

    std::vector<std::int32_t> muse_tok_history_;
    std::vector<CompletedEnt> delta_completed_ents_;
    std::vector<std::uint8_t> vocab_blob_;
    std::vector<std::uint32_t> vocab_offsets_;
    std::vector<std::uint8_t> vocab_is_special_;
    bool vocab_loaded_ = false;

    int device_id_ = -1;
    std::uint32_t inject_layer_ = 52u;
    float gate_bias_ = 0.0f;
    bool has_gate_ = false;
    bf16_t* d_w_val_ = nullptr;
    float* d_b_val_ = nullptr;
    bf16_t* d_gate_u_ = nullptr;
    bf16_t* d_gate_v_ = nullptr;
    bf16_t* d_ple_in_ = nullptr;
    std::array<bf16_t, kFrankenPleDim> h_ple_stage_{};

    std::vector<DeltaPleSlot> host_delta_slots_;
    std::vector<bf16_t> host_delta_w_out_;
    std::vector<bf16_t> host_delta_w_gate_;
    std::array<std::uint32_t, kMip2PresenceWords> host_mip2_presence_{};
    void* delta_mmap_ptr_ = nullptr;
    std::size_t delta_mmap_size_ = 0u;
    const std::uint8_t* delta_table_bytes_ = nullptr;
    std::uint64_t delta_num_slots_ = 0u;
    std::uint32_t delta_rank_ = kDeltaPleRank;
    std::uint32_t delta_gate_dim_ = 0u;
    std::uint32_t delta_way_count_ = 1u;
    std::uint32_t delta_slot_stride_ = 0u;
    float delta_gate_tau_ = 0.45f;
    bool delta_is_v2_ = false;

    void* sem_mmap_ptr_ = nullptr;
    std::size_t sem_mmap_size_ = 0u;
    std::uint32_t sem_query_dim_ = 0u;
    std::uint32_t sem_rank_ = 0u;
    std::uint32_t sem_num_clusters_ = 0u;
    std::uint32_t sem_num_entries_ = 0u;
    std::uint32_t sem_max_steps_ = 0u;
    float sem_tau_sim_ = 0.72f;
    float sem_tau_margin_ = 0.18f;
    std::vector<bf16_t> host_sem_w_q_;
    std::vector<bf16_t> host_sem_w_out_;
    std::vector<std::int8_t> host_sem_centroids_i8_;
    std::vector<float> host_sem_centroids_sc_;
    std::vector<std::uint32_t> host_sem_cluster_offsets_;
    std::vector<std::int8_t> host_sem_keys_i8_;
    std::vector<float> host_sem_keys_sc_;
    std::vector<std::uint32_t> host_sem_num_steps_;
    std::vector<std::int32_t> host_sem_step_toks_;
    std::vector<std::int8_t> host_sem_vals_i8_;
    std::vector<float> host_sem_vals_sc_;
    std::vector<FeedbackEntry> host_feedback_;

    void* shallow_mmap_ptr_ = nullptr;
    std::size_t shallow_mmap_size_ = 0u;
    const std::uint8_t* shallow_table_bytes_ = nullptr;
    std::uint64_t shallow_num_slots_ = 0u;
    std::uint32_t shallow_ple_dim_ = 0u;
    std::uint32_t shallow_num_heads_ = 0u;
    std::uint32_t shallow_head_dim_ = 0u;
    std::uint32_t shallow_gate_dim_ = 0u;
    std::uint32_t shallow_conv_width_ = 0u;
    std::uint32_t shallow_inject_layer_ = 1u;
    std::uint32_t shallow_slot_stride_ = 0u;
    float shallow_default_alpha_ = 0.0f;
    float shallow_gate_scale_ = 1.0f;
    float shallow_gate_bias_ = 0.0f;
    std::array<float, 16u> shallow_lloyd_lut_{};
    std::vector<bf16_t> host_shallow_w_val_;
    std::vector<bf16_t> host_shallow_w_key_;
    std::vector<bf16_t> host_shallow_w_q_;
    std::vector<float> host_shallow_conv_w_;

    std::array<DeltaDeviceState, kMaxDevices> delta_devs_{};
};

FrankenPleRuntime& global_muse_franken_ple();

}
