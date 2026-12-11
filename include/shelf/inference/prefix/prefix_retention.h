#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace shelf {
namespace inference {
namespace prefix {

enum class PrefixCachePolicy : uint8_t {
    Geometric = 0,
    KeepAll = 1,
    TipOnly = 2,
};

inline constexpr uint32_t kDefaultPrefixSaveInterval = 16384u;
inline constexpr uint32_t kAutoCheckpointsMinTarget = 16u;
inline constexpr uint32_t kAutoCheckpointsFloor = 8u;
inline constexpr uint32_t kMaxPrefixCheckpoints = 65535u;
inline constexpr uint64_t kAutoHostRamCapBytes = 16ull * 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kAutoHostRamFallbackBytes = 16ull * 1024ull * 1024ull * 1024ull;

const char* prefix_cache_policy_name(PrefixCachePolicy policy) noexcept;
bool parse_prefix_cache_policy(std::string_view text, PrefixCachePolicy& out) noexcept;

void select_geometric_backoff(const std::vector<uint32_t>& positions,
                              uint32_t interval,
                              std::vector<uint32_t>& keep);

void select_retained_positions(PrefixCachePolicy policy,
                               const std::vector<uint32_t>& positions,
                               uint32_t interval,
                               std::vector<uint32_t>& keep);

uint32_t policy_held_checkpoints(PrefixCachePolicy policy,
                                 uint32_t max_seq_len,
                                 uint32_t interval);

enum class CheckpointAutoBound : uint8_t {
    Explicit = 0,
    Want = 1,
    MinTarget = 2,
    HostShare = 3,
    HostCap = 4,
    Floor = 5,
    HostRoom = 6,
};

const char* checkpoint_auto_bound_name(CheckpointAutoBound bound) noexcept;

struct CheckpointAutoRequest {
    PrefixCachePolicy policy = PrefixCachePolicy::Geometric;
    uint32_t requested_checkpoints = 0u;
    uint32_t max_concurrent_requests = 1u;
    uint32_t max_seq_len = 32768u;
    uint32_t save_interval = kDefaultPrefixSaveInterval;
    uint64_t slot_bytes = 0u;
    uint64_t available_host_ram_bytes = 0u;
};

struct CheckpointAutoPlan {
    uint32_t checkpoints = kAutoCheckpointsMinTarget;
    uint32_t held_per_seq = 1u;
    uint32_t want = kAutoCheckpointsMinTarget;
    uint32_t target = kAutoCheckpointsMinTarget;
    uint64_t slot_bytes = 0u;
    uint64_t host_bytes = 0u;
    uint64_t budget_bytes = 0u;
    bool is_auto = true;
    CheckpointAutoBound bound = CheckpointAutoBound::Want;
};

std::optional<uint64_t> parse_proc_meminfo_available_bytes(std::string_view meminfo) noexcept;
uint64_t query_available_host_ram_bytes() noexcept;

CheckpointAutoPlan resolve_prefix_cache_checkpoints(const CheckpointAutoRequest& req);

}
}
}
