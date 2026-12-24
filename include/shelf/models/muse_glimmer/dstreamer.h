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

inline constexpr std::uint32_t kDStreamerMaxLayers = 4u;
inline constexpr std::uint32_t kDStreamerMaxDrafts = 15u;
inline constexpr std::uint32_t kDStreamerMaxRank = 32u;
inline constexpr std::uint32_t kDStreamerMaxSlots = 64u;
inline constexpr std::size_t kDStreamerMaxDevices = 8u;

struct DStreamerHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t num_layers;
    std::uint32_t max_draft_tokens;
    std::uint32_t lora_rank;
    std::uint32_t cond_rank;
    std::int32_t mask_token_id;
    float default_alpha;
    std::uint64_t reserved[3];
};
static_assert(sizeof(DStreamerHeader) == 64u);

struct DStreamerConfig {
    bool enabled = false;
    std::uint32_t draft_tokens = 7u;
    float alpha = 1.0f;
};

struct DStreamerDeviceView {
    const bf16_t* pos_emb = nullptr;
    const bf16_t* cond_a = nullptr;
    const bf16_t* cond_b = nullptr;
    const bf16_t* lora_a = nullptr;
    const bf16_t* lora_b = nullptr;
    bf16_t* anchor_hidden = nullptr;
    std::uint32_t num_layers = 0u;
    std::uint32_t max_draft_tokens = 0u;
    std::uint32_t lora_rank = 0u;
    std::uint32_t cond_rank = 0u;
    std::int32_t mask_token_id = 201818;
    float alpha = 1.0f;
};

struct DStreamerStats {
    bool loaded = false;
    bool active = false;
    std::uint32_t hidden_size = 0u;
    std::uint32_t num_layers = 0u;
    std::uint32_t max_draft_tokens = 0u;
    std::uint32_t draft_tokens = 0u;
    std::uint32_t lora_rank = 0u;
    std::uint32_t cond_rank = 0u;
    float alpha = 1.0f;
    std::uint64_t rounds = 0u;
    std::uint64_t proposed_tokens = 0u;
    std::uint64_t accepted_tokens = 0u;
    double total_draft_ms = 0.0;
    double total_verify_ms = 0.0;
};

class MuseDStreamerController {
public:
    MuseDStreamerController() = default;
    ~MuseDStreamerController() noexcept { (void)shutdown(); }

    bool fast_active() const noexcept {
        return active_flag_.load(std::memory_order_acquire);
    }

    Status load_file(const std::string& path, const std::vector<int>& device_ids);
    Status load_file_cpu_only(const std::string& path);

    void set_config(const DStreamerConfig& cfg);
    DStreamerConfig config() const;
    DStreamerDeviceView device_view(int device_id);
    DStreamerStats stats() const;
    void record_round_stats(
        std::uint32_t proposed,
        std::uint32_t accepted,
        double draft_ms,
        double verify_ms) noexcept;
    void reset_stats() noexcept;
    Status shutdown() noexcept;

private:
    struct DeviceBuffers {
        bf16_t* pos_emb = nullptr;
        bf16_t* cond_a = nullptr;
        bf16_t* cond_b = nullptr;
        bf16_t* lora_a = nullptr;
        bf16_t* lora_b = nullptr;
        bf16_t* anchor_hidden = nullptr;
        std::uint32_t alloc_hidden = 0u;
        std::uint32_t alloc_layers = 0u;
        std::uint32_t alloc_drafts = 0u;
        std::uint32_t alloc_lora_rank = 0u;
        std::uint32_t alloc_cond_rank = 0u;
    };

    Status upload_device_locked(int device_id);
    void update_active_locked() noexcept;

    mutable std::mutex mu_;
    std::atomic<bool> active_flag_{false};

    DStreamerConfig cfg_{};
    bool loaded_ = false;
    std::uint32_t hidden_size_ = 0u;
    std::uint32_t num_layers_ = 0u;
    std::uint32_t max_draft_tokens_ = 0u;
    std::uint32_t lora_rank_ = 0u;
    std::uint32_t cond_rank_ = 0u;
    std::int32_t mask_token_id_ = 201818;
    float default_alpha_ = 1.0f;

    std::vector<bf16_t> host_pos_emb_;
    std::vector<bf16_t> host_cond_a_;
    std::vector<bf16_t> host_cond_b_;
    std::vector<bf16_t> host_lora_a_;
    std::vector<bf16_t> host_lora_b_;
    std::array<DeviceBuffers, kDStreamerMaxDevices> devs_{};

    std::uint64_t rounds_ = 0u;
    std::uint64_t proposed_tokens_ = 0u;
    std::uint64_t accepted_tokens_ = 0u;
    double total_draft_ms_ = 0.0;
    double total_verify_ms_ = 0.0;
};

MuseDStreamerController& global_muse_dstreamer() noexcept;

}
