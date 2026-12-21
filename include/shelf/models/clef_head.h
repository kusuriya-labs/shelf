#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/clef/clef_types.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf::models {

struct ClefHeadReservePlan {
    bool enabled = false;
    std::uint32_t hidden_size = 0;
    std::uint32_t max_prompt_tokens = 0;
    std::uint32_t cache_pages = 0;
    std::size_t reserve_bytes = 0;
};

class ClefHeadSession {
 public:
    ~ClefHeadSession() noexcept;
    ClefHeadSession(const ClefHeadSession&) = delete;
    ClefHeadSession& operator=(const ClefHeadSession&) = delete;

    static Result<ClefHeadReservePlan> plan_reserve(
        const std::string& model_dir,
        std::uint32_t expected_hidden_size,
        std::uint32_t max_seq_len,
        bool prefix_cache_enabled,
        std::uint32_t page_tokens);

    static Result<std::unique_ptr<ClefHeadSession>> create(
        const std::string& model_dir,
        std::uint32_t expected_hidden_size,
        std::uint32_t max_prompt_tokens,
        std::uint32_t cache_pages,
        std::uint32_t page_tokens,
        gpu::GpuArena& arena,
        hipStream_t stream);

    [[nodiscard]] std::uint32_t max_prompt_tokens() const noexcept;
    [[nodiscard]] std::uint32_t hidden_size() const noexcept;
    [[nodiscard]] bool hidden_cache_enabled() const noexcept;
    [[nodiscard]] bf16_t* normalized_hidden_buffer() const noexcept;

    Status validate_request(
        const runtime::ClefDecideRequest& request,
        std::size_t vocab_size) const;

    bool lookup_cached_prefix(
        std::span<const std::int32_t> tokens,
        std::uint32_t page_tokens,
        std::uint32_t num_pages,
        std::vector<std::uint32_t>& out_slots);

    Status gather_cached_pages(
        std::span<const std::uint32_t> slots,
        hipStream_t stream);

    Status store_cached_pages(
        std::span<const std::int32_t> tokens,
        std::uint32_t page_tokens,
        std::uint32_t first_page,
        std::uint32_t page_count,
        hipStream_t stream);

    Status normalize_hidden_chunk(
        const bf16_t* raw_hidden,
        std::uint32_t dst_offset,
        std::uint32_t rows,
        hipStream_t stream);

    Result<std::vector<std::vector<float>>> forward_normalized(
        std::uint32_t seq_len,
        const runtime::ClefDecideRequest& request,
        const bf16_t* lm_head_weight,
        std::size_t vocab_size,
        hipStream_t stream,
        double* out_head_ms = nullptr);

 private:
    struct Impl;
    explicit ClefHeadSession(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}
