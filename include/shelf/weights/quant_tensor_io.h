#pragma once

#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace shelf::weights {

bool validate_safetensors_shard_filename(std::string_view shard) noexcept;

Status validate_exl3_mul1_bytes(io::SType dtype,
                                const void* data,
                                std::size_t bytes,
                                std::string_view tensor_label = {});

Status resolve_exl3_trellis_bits(const io::StTensorSpec& trellis_spec,
                                 std::uint32_t& out_bits,
                                 std::string_view tensor_label = {});

Status validate_exl3_slice_alignment(std::uint32_t expected_rows,
                                     std::uint32_t expected_cols,
                                     std::uint32_t row_offset,
                                     std::uint32_t row_count,
                                     std::uint32_t col_offset,
                                     std::uint32_t col_count,
                                     std::string_view tensor_label = {});

Status validate_int8_w32_specs(const io::StTensorSpec& code_spec,
                               const io::StTensorSpec& scale_spec,
                               std::size_t expected_rows,
                               std::size_t expected_cols,
                               std::string_view tensor_label = {});

std::size_t estimate_exl3_matrix_bytes(std::size_t rows, std::size_t cols, float bpw) noexcept;
std::size_t estimate_int8_w32_matrix_bytes(std::size_t rows, std::size_t cols) noexcept;
std::size_t estimate_mxfp8_matrix_bytes(std::size_t rows, std::size_t cols) noexcept;

struct KvAutoTrimResult {
    std::uint32_t total_local_pages = 0u;
    std::size_t arena_bytes = 0u;
    std::size_t runtime_headroom_bytes = 0u;
    std::size_t communication_bytes = 0u;
    bool fits = false;
};

template <class ArenaBytesFn>
inline KvAutoTrimResult plan_kv_auto_trim(
    std::uint32_t min_pages,
    std::uint32_t full_pages,
    std::size_t free_vram_bytes,
    std::size_t communication_bytes,
    std::size_t target_headroom_bytes,
    std::size_t runtime_headroom_bytes,
    ArenaBytesFn&& arena_bytes_for_pages) noexcept {
    KvAutoTrimResult plan{};
    if (min_pages == 0u || full_pages < min_pages) return plan;
    plan.runtime_headroom_bytes = runtime_headroom_bytes;
    plan.communication_bytes = communication_bytes;
    const std::size_t available =
        free_vram_bytes - std::min(free_vram_bytes, communication_bytes);
    std::uint32_t lo = min_pages;
    std::uint32_t hi = full_pages;
    while (lo < hi) {
        const std::uint32_t mid = hi - (hi - lo) / 2u;
        if (available >= target_headroom_bytes &&
            arena_bytes_for_pages(mid) <= available - target_headroom_bytes) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    plan.total_local_pages = lo;
    plan.arena_bytes = arena_bytes_for_pages(lo);
    plan.fits = available >= runtime_headroom_bytes &&
                plan.arena_bytes <= available - runtime_headroom_bytes;
    return plan;
}

}
