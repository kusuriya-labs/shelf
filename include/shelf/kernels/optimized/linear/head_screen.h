#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

enum class HeadScreenMode : uint8_t {
    Off = 0,
    Bit2 = 2,
    Bit3 = 3,
};

inline constexpr uint32_t kHeadScreenMaxRows = 64u;
inline constexpr uint32_t kHeadScreenMaxBlocks = 2048u;
inline constexpr uint32_t kHeadScreenMaxHot = 128u;
inline constexpr uint32_t kHeadScreenDefaultHot = 32u;
inline constexpr uint32_t kHeadScreenDraftMinHot = 8u;
inline constexpr uint32_t kHeadScreenDraftMaxHot = 64u;
inline constexpr uint32_t kHeadScreenDraftDefaultHot = 16u;

HeadScreenMode parse_head_screen_mode(const char* value, HeadScreenMode fallback) noexcept;
HeadScreenMode default_head_screen_mode() noexcept;
uint32_t default_head_screen_hot() noexcept;
HeadScreenMode default_draft_head_screen_mode() noexcept;
uint32_t default_draft_head_screen_hot() noexcept;
void release_head_screen_draft_cache() noexcept;

struct ScopedHeadScreenDraftOverride {
    explicit ScopedHeadScreenDraftOverride(bool active = true) noexcept;
    ~ScopedHeadScreenDraftOverride() noexcept;
    ScopedHeadScreenDraftOverride(const ScopedHeadScreenDraftOverride&) = delete;
    ScopedHeadScreenDraftOverride& operator=(const ScopedHeadScreenDraftOverride&) = delete;
    bool prev = false;
};

std::size_t head_screen_codes_bytes(uint32_t vocab, uint32_t hidden, HeadScreenMode mode) noexcept;
std::size_t head_screen_scales_bytes(uint32_t vocab, uint32_t hidden) noexcept;
std::size_t head_screen_table_bytes(uint32_t vocab, uint32_t hidden, HeadScreenMode mode) noexcept;
std::size_t head_screen_scratch_bytes(uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept;

hipError_t build_head_screen_exl3_mul24(
    const uint16_t* trellis,
    const uint16_t* svh,
    void* codes,
    uint16_t* scales,
    uint32_t vocab,
    uint32_t hidden,
    HeadScreenMode mode,
    hipStream_t stream);

struct HeadScreenArgs {
    const void* screen_codes;
    const uint16_t* screen_scales;
    const uint16_t* trellis;
    const uint16_t* svh;
    const int8_t* activations;
    const float* act_scales;
    float* logits;
    void* scratch;
    uint32_t rows;
    uint32_t vocab;
    uint32_t hidden;
    uint32_t code_stride;
    uint32_t scale_stride;
    uint32_t logits_stride;
    uint32_t hot;
    HeadScreenMode mode;
    bool mask_unselected_logits = false;
    bool is_draft = false;
};

hipError_t launch_head_screen_exl3_mul24(const HeadScreenArgs& args, hipStream_t stream);

}
