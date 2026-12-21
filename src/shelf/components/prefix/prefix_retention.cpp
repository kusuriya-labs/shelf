#include <shelf/components/prefix/prefix_retention.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

namespace shelf {
namespace inference {
namespace prefix {

namespace {

std::optional<uint64_t> parse_meminfo_key_bytes(std::string_view meminfo,
                                                std::string_view key) noexcept {
    std::size_t pos = 0;
    while (pos < meminfo.size()) {
        const std::size_t nl = meminfo.find('\n', pos);
        const std::string_view line = meminfo.substr(
            pos, nl == std::string_view::npos ? meminfo.size() - pos : nl - pos);
        if (line.size() >= key.size() && line.compare(0, key.size(), key) == 0) {
            std::size_t cur = key.size();
            while (cur < line.size() && (line[cur] == ' ' || line[cur] == '\t')) ++cur;
            uint64_t kb = 0;
            const auto parsed =
                std::from_chars(line.data() + cur, line.data() + line.size(), kb);
            if (parsed.ec != std::errc{} || parsed.ptr == line.data() + cur) {
                return std::nullopt;
            }
            if (kb > std::numeric_limits<uint64_t>::max() / 1024ull) {
                return std::nullopt;
            }
            return kb * 1024ull;
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1u;
    }
    return std::nullopt;
}

}

const char* prefix_cache_policy_name(PrefixCachePolicy policy) noexcept {
    switch (policy) {
        case PrefixCachePolicy::Geometric: return "geometric";
        case PrefixCachePolicy::KeepAll: return "keep-all";
        case PrefixCachePolicy::TipOnly: return "tip-only";
    }
    return "geometric";
}

bool parse_prefix_cache_policy(std::string_view text, PrefixCachePolicy& out) noexcept {
    if (text == "geometric") {
        out = PrefixCachePolicy::Geometric;
        return true;
    }
    if (text == "keep-all") {
        out = PrefixCachePolicy::KeepAll;
        return true;
    }
    if (text == "tip-only") {
        out = PrefixCachePolicy::TipOnly;
        return true;
    }
    return false;
}

const char* checkpoint_auto_bound_name(CheckpointAutoBound bound) noexcept {
    switch (bound) {
        case CheckpointAutoBound::Explicit: return "explicit";
        case CheckpointAutoBound::Want: return "want";
        case CheckpointAutoBound::MinTarget: return "min-target";
        case CheckpointAutoBound::HostShare: return "host-ram-12.5%";
        case CheckpointAutoBound::HostCap: return "host-ram-16gib";
        case CheckpointAutoBound::Floor: return "floor";
        case CheckpointAutoBound::HostRoom: return "host-room";
    }
    return "want";
}

void select_geometric_backoff(const std::vector<uint32_t>& positions,
                              uint32_t interval,
                              std::vector<uint32_t>& keep) {
    keep.clear();
    if (positions.empty()) return;
    const uint64_t base = interval > 0u ? static_cast<uint64_t>(interval)
                                        : static_cast<uint64_t>(kDefaultPrefixSaveInterval);
    const uint64_t tip = static_cast<uint64_t>(positions.back());
    std::vector<uint8_t> mark(positions.size(), 0u);
    mark.back() = 1u;
    for (uint64_t scale = base;; scale *= 2u) {
        const uint64_t bucket = tip / scale;
        const uint64_t j_begin = bucket > 0u ? bucket - 1u : 0u;
        for (uint64_t j = j_begin; j <= bucket; ++j) {
            const uint64_t lo = j * scale;
            const uint64_t hi = (j + 1u) * scale;
            if (lo > std::numeric_limits<uint32_t>::max()) continue;
            const auto it = std::lower_bound(
                positions.begin(), positions.end(), static_cast<uint32_t>(lo));
            if (it != positions.end() && static_cast<uint64_t>(*it) < hi) {
                mark[static_cast<std::size_t>(it - positions.begin())] = 1u;
            }
        }
        if (bucket == 0u || scale > (std::numeric_limits<uint64_t>::max() / 4u)) break;
    }
    keep.reserve(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (mark[i] != 0u) keep.push_back(positions[i]);
    }
}

void select_retained_positions(PrefixCachePolicy policy,
                               const std::vector<uint32_t>& positions,
                               uint32_t interval,
                               std::vector<uint32_t>& keep) {
    keep.clear();
    if (positions.empty()) return;
    switch (policy) {
        case PrefixCachePolicy::Geometric:
            select_geometric_backoff(positions, interval, keep);
            return;
        case PrefixCachePolicy::KeepAll:
            keep = positions;
            return;
        case PrefixCachePolicy::TipOnly:
            keep.push_back(positions.back());
            return;
    }
}

uint32_t policy_held_checkpoints(PrefixCachePolicy policy,
                                 uint32_t max_seq_len,
                                 uint32_t interval) {
    if (policy == PrefixCachePolicy::TipOnly) return 1u;
    const uint32_t effective_interval =
        interval > 0u ? interval : kDefaultPrefixSaveInterval;
    if (max_seq_len < effective_interval) return 1u;
    if (policy == PrefixCachePolicy::KeepAll) {
        return interval > 0u ? std::max<uint32_t>(1u, max_seq_len / interval) : 1u;
    }
    const auto aligned_peak = [](uint32_t buckets) {
        return std::min(buckets, std::bit_width(buckets) + 1u);
    };
    const uint32_t aligned = aligned_peak(max_seq_len / effective_interval);
    if (effective_interval == 1u) return aligned;
    const uint32_t before_tip = (max_seq_len - 1u) / effective_interval;
    return std::max(aligned, aligned_peak(before_tip) + 1u);
}

std::optional<uint64_t> parse_proc_meminfo_available_bytes(
    std::string_view meminfo) noexcept {
    if (const auto avail = parse_meminfo_key_bytes(meminfo, "MemAvailable:")) {
        return avail;
    }
    if (const auto total = parse_meminfo_key_bytes(meminfo, "MemTotal:")) {
        return (*total / 4u) * 3u;
    }
    return std::nullopt;
}

uint64_t query_available_host_ram_bytes() noexcept {
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        char buf[4096];
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        ::close(fd);
        if (n > 0) {
            if (const auto parsed = parse_proc_meminfo_available_bytes(
                    std::string_view(buf, static_cast<std::size_t>(n)))) {
                return *parsed;
            }
        }
    }
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        const uint64_t total =
            static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
        return (total / 4u) * 3u;
    }
    return kAutoHostRamFallbackBytes;
}

CheckpointAutoPlan resolve_prefix_cache_checkpoints(const CheckpointAutoRequest& req) {
    CheckpointAutoPlan plan;
    const uint32_t seqs = std::max<uint32_t>(req.max_concurrent_requests, 1u);
    const uint32_t held =
        policy_held_checkpoints(req.policy, req.max_seq_len, req.save_interval);
    const uint64_t per_seq = static_cast<uint64_t>(held) + 1u;
    const uint64_t raw_want = static_cast<uint64_t>(seqs) * per_seq;
    const uint64_t clamped_want =
        std::min<uint64_t>(raw_want, kMaxPrefixCheckpoints);
    const uint64_t target =
        std::max<uint64_t>(kAutoCheckpointsMinTarget, clamped_want);

    plan.held_per_seq = held;
    plan.want = static_cast<uint32_t>(clamped_want);
    plan.target = static_cast<uint32_t>(target);
    plan.slot_bytes = req.slot_bytes;

    if (req.requested_checkpoints != 0u) {
        plan.is_auto = false;
        plan.checkpoints =
            std::min<uint32_t>(req.requested_checkpoints, kMaxPrefixCheckpoints);
        plan.host_bytes = req.slot_bytes * static_cast<uint64_t>(plan.checkpoints);
        plan.bound = CheckpointAutoBound::Explicit;
        return plan;
    }

    plan.is_auto = true;
    const uint64_t avail = req.available_host_ram_bytes > 0u
        ? req.available_host_ram_bytes
        : query_available_host_ram_bytes();
    const uint64_t share_bytes = avail / 8u;
    const bool hit_abs_cap = share_bytes > kAutoHostRamCapBytes;
    const uint64_t budget_bytes = std::min<uint64_t>(share_bytes, kAutoHostRamCapBytes);
    plan.budget_bytes = budget_bytes;

    if (req.slot_bytes == 0u) {
        plan.checkpoints = static_cast<uint32_t>(target);
        plan.host_bytes = 0u;
        plan.bound = raw_want < kAutoCheckpointsMinTarget
            ? CheckpointAutoBound::MinTarget
            : CheckpointAutoBound::Want;
        return plan;
    }

    const uint64_t budget_slots = budget_bytes / req.slot_bytes;
    const uint64_t headroom_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    const uint64_t room_bytes =
        avail > headroom_bytes ? (avail - headroom_bytes) / 2u : avail / 2u;
    const uint64_t room_slots = room_bytes / req.slot_bytes;

    uint64_t slots = target;
    CheckpointAutoBound bound = raw_want < kAutoCheckpointsMinTarget
        ? CheckpointAutoBound::MinTarget
        : CheckpointAutoBound::Want;

    if (budget_slots < target) {
        if (budget_slots >= kAutoCheckpointsFloor) {
            slots = budget_slots;
            bound = hit_abs_cap
                ? CheckpointAutoBound::HostCap
                : CheckpointAutoBound::HostShare;
        } else {
            const uint64_t floor_slots =
                std::min<uint64_t>(target, kAutoCheckpointsFloor);
            slots = floor_slots;
            bound = CheckpointAutoBound::Floor;
        }
    }

    if (slots > kAutoHostRamCapBytes / req.slot_bytes) {
        slots = kAutoHostRamCapBytes / req.slot_bytes;
        bound = CheckpointAutoBound::HostCap;
    }
    if (slots > room_slots) {
        slots = room_slots;
        bound = CheckpointAutoBound::HostRoom;
    }

    plan.checkpoints = static_cast<uint32_t>(slots);
    plan.host_bytes = req.slot_bytes * static_cast<uint64_t>(plan.checkpoints);
    plan.bound = bound;
    return plan;
}

}
}
}
