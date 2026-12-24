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

namespace shelf::runtime::dflash2 {

inline constexpr std::uint32_t kDFlash2OnlineLoraMaxRank = 64u;
inline constexpr std::size_t kDFlash2OnlineLoraMaxDevices = 8u;
inline constexpr std::uint32_t kDFlash2OnlineLoraCaptureCap = 256u;

struct DFlash2OnlineLoraHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t rank;
    std::uint32_t flags;
    float default_alpha;
    float reserved_f[3];
    std::uint64_t reserved_u[3];
};
static_assert(sizeof(DFlash2OnlineLoraHeader) == 64u);

struct DFlash2OnlineLoraConfig {
    bool enabled = false;
    float alpha = 1.0f;
    bool capture_backbone = false;
};

struct DFlash2OnlineLoraStats {
    bool loaded = false;
    bool active = false;
    std::uint32_t hidden_size = 0u;
    std::uint32_t rank = 0u;
    float alpha = 1.0f;
    std::uint64_t generation = 0u;
    std::uint64_t apply_calls = 0u;
    std::uint64_t apply_rows = 0u;
    std::uint64_t captured_rows = 0u;
};

struct DFlash2BackboneCaptureRow {
    std::uint32_t row_idx = 0u;
    std::uint32_t block_rows = 0u;
    std::vector<bf16_t> hidden;
};

class DFlash2OnlineLoraController {
public:
    DFlash2OnlineLoraController() = default;
    ~DFlash2OnlineLoraController() noexcept { (void)shutdown(); }

    bool fast_active() const noexcept {
        return active_flag_.load(std::memory_order_acquire);
    }

    bool capture_active() const noexcept {
        return capture_flag_.load(std::memory_order_acquire);
    }

    std::uint64_t graph_generation() const noexcept {
        return graph_gen_.load(std::memory_order_acquire);
    }

    Status load_file(const std::string& path, const std::vector<int>& device_ids);
    Status load_file_cpu_only(const std::string& path);

    void set_config(const DFlash2OnlineLoraConfig& cfg);
    DFlash2OnlineLoraConfig config() const;
    DFlash2OnlineLoraStats stats() const;
    void reset_stats() noexcept;

    Status apply_if_active(
        bf16_t* backbone_output,
        std::uint32_t rows,
        std::uint32_t hidden_size,
        hipStream_t stream);

    void capture_if_active(
        const bf16_t* backbone_output,
        std::uint32_t rows,
        std::uint32_t hidden_size,
        hipStream_t stream);

    std::vector<DFlash2BackboneCaptureRow> drain_captured();
    Status shutdown() noexcept;

private:
    struct DeviceBuffers {
        bf16_t* gate = nullptr;
        bf16_t* up = nullptr;
        bf16_t* down = nullptr;
        std::uint32_t alloc_hidden = 0u;
        std::uint32_t alloc_rank = 0u;
    };

    Status upload_device_locked(int device_id);
    void update_flags_locked() noexcept;

    mutable std::mutex mu_;
    std::atomic<bool> active_flag_{false};
    std::atomic<bool> capture_flag_{false};
    std::atomic<std::uint64_t> graph_gen_{0u};
    std::atomic<std::uint64_t> apply_calls_{0u};
    std::atomic<std::uint64_t> apply_rows_{0u};

    DFlash2OnlineLoraConfig cfg_{};
    bool loaded_ = false;
    std::uint32_t hidden_size_ = 0u;
    std::uint32_t rank_ = 0u;
    float default_alpha_ = 1.0f;
    std::vector<bf16_t> host_gate_;
    std::vector<bf16_t> host_up_;
    std::vector<bf16_t> host_down_;
    std::array<DeviceBuffers, kDFlash2OnlineLoraMaxDevices> devs_{};
    std::vector<DFlash2BackboneCaptureRow> captured_;
};

DFlash2OnlineLoraController& global_dflash2_online_lora() noexcept;

}
