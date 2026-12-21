#pragma once

#include <cstdint>
#include <type_traits>

namespace shelf::runtime {

struct PresenceRow {
    const uint32_t* presence_bitset = nullptr;
    float presence_penalty = 0.0f;
    uint32_t presence_row_begin = 0;
    uint32_t presence_spec_step = 0;
};

static_assert(std::is_trivially_copyable_v<PresenceRow>);

struct PresenceTokenUpdate {
    uint32_t slot = 0u;
    uint32_t token_id = 0u;
};

static_assert(std::is_trivially_copyable_v<PresenceTokenUpdate>);

struct LogitBiasEntry {
    uint32_t token_id = 0;
    float bias = 0.0f;
};

static_assert(sizeof(LogitBiasEntry) == 8);
static_assert(std::is_trivially_copyable_v<LogitBiasEntry>);

inline constexpr float kLogitBiasHardBanThreshold = -100.0f;

constexpr uint32_t presence_bitset_words(uint32_t vocab_size) noexcept {
    return vocab_size == 0u ? 0u : ((vocab_size - 1u) >> 5) + 1u;
}

}
