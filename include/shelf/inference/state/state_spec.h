#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace shelf::state {

enum class StateTrait : std::uint8_t {
    PagedToken = 0,
    FixedSlotRecurrent = 1,
};

inline constexpr std::uint32_t kStateIdKvCache = 0u;
inline constexpr std::uint32_t kStateIdGdn = 1u;
inline constexpr std::uint32_t kStateIdQsaKey = 2u;
inline constexpr std::uint32_t kStateIdPleConv = 3u;
inline constexpr std::uint32_t kStateIdLoopThink = 4u;
inline constexpr std::uint32_t kStateIdSwaRing = 5u;

struct StateSpec {
    std::uint32_t state_id = 0u;
    std::string debug_name;
    StateTrait trait = StateTrait::FixedSlotRecurrent;
    std::uint32_t num_layers = 0u;
    std::uint64_t bytes_per_page = 0u;
    std::uint32_t page_tokens = 0u;
    std::uint64_t bytes_per_sequence_slot = 0u;
    bool participates_in_prefix_cache = true;
    bool participates_in_spec_rollback = true;
    bool participates_in_kv_banker = false;
    std::shared_ptr<const void> typed_layout;
};

}
