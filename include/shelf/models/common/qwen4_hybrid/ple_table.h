#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/models/common/qwen4_hybrid/config.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4_hybrid {

// Host-resident hashed n-gram embedding table of the Qwen4 family. The checkpoint stores
// one FP8 E4M3 row of `head_dim` values per hashed head and a single per-tensor BF16
// scale; rows are concatenated across all heads, padded to the configured divisor, and
// split into `split_ngram_parts` shards.
class PleTable {
 public:
    static Result<PleTable> load(const std::string& model_dir,
                                 const Qwen4TextConfig& config);
    static Result<std::shared_ptr<const PleTable>> load_shared(
        const std::string& model_dir, const Qwen4TextConfig& config);

    PleTable() = default;
    PleTable(PleTable&&) noexcept = default;
    PleTable& operator=(PleTable&&) noexcept = default;
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;
    ~PleTable() = default;

    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t row_width() const noexcept { return row_width_; }
    [[nodiscard]] std::uint32_t row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] std::uint32_t shard_count() const noexcept { return shard_count_; }
    [[nodiscard]] std::uint32_t shard_rows() const noexcept { return shard_rows_; }
    [[nodiscard]] std::uint64_t payload_bytes() const noexcept { return payload_bytes_; }
    [[nodiscard]] std::uint64_t host_bytes() const noexcept { return payload_bytes_; }
    [[nodiscard]] std::uint32_t head_count() const noexcept {
        return static_cast<std::uint32_t>(head_offsets_.size());
    }
    [[nodiscard]] const std::vector<std::int64_t>& head_offsets() const noexcept {
        return head_offsets_;
    }
    [[nodiscard]] const std::vector<std::int64_t>& head_vocab_sizes() const noexcept {
        return head_vocab_sizes_;
    }
    [[nodiscard]] const std::vector<std::int64_t>& layer_multipliers() const noexcept {
        return layer_multipliers_;
    }

    [[nodiscard]] const std::uint8_t* row_ptr(std::uint64_t row) const noexcept;

    // CPU reference decode of one row into `row_width` F32 values.
    Result<std::vector<float>> decode_row(std::uint64_t row) const;

    // Token history -> global table row ids. `history` carries the (ngram_size - 1)
    // context tokens followed by the current input; `out_len` says how many trailing
    // positions to return. The result is out_len * head_count row ids.
    Result<std::vector<std::uint64_t>> ngram_rows(
        const std::vector<std::int32_t>& history, std::size_t out_len) const;

    // CPU gather into F32 / BF16. One position is head_count * row_width values.
    Result<std::vector<float>> gather(const std::vector<std::int32_t>& history,
                                      std::size_t out_len) const;
    Result<std::vector<bf16_t>> gather_bf16(const std::vector<std::int32_t>& history,
                                            std::size_t out_len) const;

    Result<std::vector<bf16_t>> gather_bf16_batch(
        const std::vector<std::int32_t>& prefix_tail,
        std::span<const std::int32_t> tokens) const;
    Result<std::vector<bf16_t>> gather_bf16_stateless(
        const std::vector<std::int32_t>& prefix_tail,
        std::span<const std::int32_t> tokens) const;

 private:
    Status decode_row_into(std::uint64_t row, std::span<float> out) const;
    std::size_t head_for_row(std::uint64_t row) const noexcept;

    struct FreeDeleter {
        void operator()(void* p) const noexcept;
    };
    struct Shard {
        std::unique_ptr<std::uint8_t, FreeDeleter> data;
        std::size_t bytes = 0;
    };

    float fp8_scale_ = 1.0f;
    std::uint64_t rows_ = 0;
    std::uint32_t row_width_ = 0;
    std::uint32_t row_bytes_ = 0;
    std::uint32_t shard_count_ = 0;
    std::uint32_t shard_rows_ = 0;
    std::uint32_t ngram_size_ = 0;
    std::uint32_t heads_per_ngram_ = 0;
    std::int32_t eos_token_id_ = 0;
    std::uint64_t payload_bytes_ = 0;

    std::vector<Shard> shards_;
    std::vector<std::int64_t> head_offsets_;
    std::vector<std::int64_t> head_vocab_sizes_;
    std::vector<std::int64_t> layer_multipliers_;
};

}  // namespace qwen4_hybrid
}  // namespace shelf
