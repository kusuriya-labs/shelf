#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace shelf::muse_glimmer {

inline constexpr std::uint32_t kFrankenHiddenDim = 6656u;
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

struct FrankenPleConfig {
    bool shallow_ple_enabled = false;
    bool shallow_ple_shuffled = false;
    float shallow_ple_alpha = 0.0f;
    std::uint64_t shallow_ple_shuffle_seed = 0x5EED20261224ULL;
};

struct FrankenPleStats {
    std::uint64_t mip1_hits = 0u;
    std::uint64_t mip0_page_faults = 0u;
    std::uint64_t shallow_ple_injections = 0u;
};

class FrankenPleRuntime {
public:
    FrankenPleRuntime() = default;
    ~FrankenPleRuntime();

    FrankenPleRuntime(const FrankenPleRuntime&) = delete;
    FrankenPleRuntime& operator=(const FrankenPleRuntime&) = delete;

    Status load_shallow_ple_file(
        const std::string& sfmp_path,
        int device_id,
        std::uint32_t max_batch_rows = 8192u);
    Status ensure_shallow_device(int device_id, std::uint32_t max_batch_rows);

    void set_config(const FrankenPleConfig& cfg);
    FrankenPleConfig config() const;
    FrankenPleStats stats() const;
    void reset_stats();
    void reset_sequence();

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

    Status shutdown() noexcept;

private:
    static constexpr std::size_t kMaxDevices = 8u;
    static constexpr std::uint32_t kMaxVerifyRows = 32u;

    struct ShallowDeviceState {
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
        bf16_t* h_shallow_e_conv_pinned = nullptr;
        std::size_t h_shallow_e_conv_pinned_elems = 0u;
        std::int32_t* h_mcu_toks_pinned = nullptr;
        std::uint32_t h_mcu_toks_pinned_cap = 0u;
        std::uint32_t* h_mcu_pos_pinned = nullptr;
    };

    void update_active_locked();
    void close_shallow_mmap_locked() noexcept;
    Status ensure_shallow_device_locked(int device_id, std::uint32_t min_rows);
    void free_shallow_device_locked(ShallowDeviceState& ds, hipError_t& first) noexcept;
    bool shallow_loaded_locked() const noexcept;
    void compute_shallow_e_conv_locked(
        ShallowDeviceState& ds,
        const std::int32_t* h_toks,
        std::uint32_t rows,
        std::uint32_t first_pos);
    static std::uint64_t splitmix64(std::uint64_t x) noexcept;
    static std::uint64_t hash_muse_ngram(const std::int32_t* toks, std::uint32_t n) noexcept;

    mutable std::mutex mu_;
    std::atomic<bool> shallow_active_flag_{false};
    FrankenPleConfig cfg_{};
    FrankenPleStats stats_{};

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

    std::array<ShallowDeviceState, kMaxDevices> devs_{};
};

FrankenPleRuntime& global_muse_franken_ple();

}
