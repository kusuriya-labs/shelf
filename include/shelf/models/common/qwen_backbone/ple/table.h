#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/models/common/qwen_backbone/ple/geometry.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace shelf {
namespace qwen_backbone {

std::optional<std::uint64_t> parse_mem_available_bytes(std::string_view meminfo) noexcept;
bool should_prefault_ple_table(std::uint64_t table_bytes,
                               std::uint64_t mem_available_bytes) noexcept;
bool defer_ple_prefetch(const PleGeometry& geometry) noexcept;
bool ple_prefault_enabled() noexcept;
bool ple_gpu_gather_enabled() noexcept;

class PleTable {
public:
    enum class TableFormat : std::uint8_t {
        Fp8E4M3 = 1,
        Ngram = 3,
    };

    static Result<PleTable> load(const std::string& model_dir,
                                 const PleGeometry& geometry);

    static Result<std::shared_ptr<const PleTable>> load_shared(
        const std::string& model_dir, const PleGeometry& geometry);

    PleTable() = default;
    PleTable(PleTable&&) noexcept = default;
    PleTable& operator=(PleTable&&) noexcept = default;
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;
    ~PleTable() = default;

    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t row_width() const noexcept { return row_width_; }
    [[nodiscard]] std::uint32_t row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] TableFormat format() const noexcept { return format_; }
    [[nodiscard]] std::uint32_t shard_count() const noexcept { return shard_count_; }
    [[nodiscard]] std::uint32_t shard_rows() const noexcept { return shard_rows_; }
    [[nodiscard]] std::uint64_t payload_bytes() const noexcept { return payload_bytes_; }
    [[nodiscard]] std::uint64_t host_bytes() const noexcept;
    [[nodiscard]] std::size_t cached_blocks() const noexcept;
    [[nodiscard]] bool prefaulted() const noexcept { return prefaulted_; }
    [[nodiscard]] bool gpu_gather_ready() const noexcept { return gather_device_ >= 0; }
    [[nodiscard]] bool gpu_gather_portable() const noexcept { return gather_portable_; }
    [[nodiscard]] int gather_device() const noexcept { return gather_device_; }
    [[nodiscard]] bool gpu_gather_ready_for_device(int device) const noexcept {
        return gather_device_ >= 0 && device >= 0 &&
               (device == gather_device_ || gather_portable_);
    }
    struct GpuGatherDeviceView {
        const PleTable* table = nullptr;
        const void* ngram_heads = nullptr;
        const std::uint8_t* fp8_table = nullptr;
        const std::uint16_t* fp8_head_bias_f16 = nullptr;
        int device = -1;
    };
    Result<GpuGatherDeviceView> resolve_gpu_gather_view(int device) const;
    Status launch_gpu_gather_with_view(const GpuGatherDeviceView& view,
                                       const std::uint64_t* row_ids_device,
                                       bf16_t* output_device,
                                       std::uint32_t num_tokens,
                                       hipStream_t stream) const;
    [[nodiscard]] bool device_row_id_hash_supported() const noexcept;
    Status launch_gpu_fill_row_ids(const void* slices_device,
                                   std::uint32_t request_count,
                                   const std::int32_t* token_ids_device,
                                   std::uint64_t* out_row_ids_device,
                                   hipStream_t stream) const;
    [[nodiscard]] std::uint32_t history_tokens() const noexcept { return ngram_size_ - 1u; }
    [[nodiscard]] std::uint32_t ngram_size() const noexcept { return ngram_size_; }
    [[nodiscard]] std::uint32_t heads_per_ngram() const noexcept { return heads_per_ngram_; }
    [[nodiscard]] std::int32_t eos_token_id() const noexcept { return eos_token_id_; }
    [[nodiscard]] bool is_ngram4_vec16() const noexcept {
        return format_ == TableFormat::Ngram && ngram_ != nullptr &&
               ngram_->all_heads_4bit && (row_width_ & 31u) == 0u;
    }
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

    Result<std::vector<float>> decode_row(std::uint64_t row,
                                          bool include_head_bias = true) const;

    Result<std::vector<std::uint64_t>> ngram_rows(
        const std::vector<std::int32_t>& history, std::size_t out_len) const;

    Status fill_row_ids_into(const std::vector<std::int32_t>& prefix_tail,
                             std::span<const std::int32_t> tokens,
                             std::span<std::uint64_t> out_row_ids) const;

    Status launch_gpu_gather(const std::uint64_t* row_ids_device,
                             bf16_t* output_device,
                             std::uint32_t num_tokens,
                             hipStream_t stream) const;

    Result<std::vector<float>> gather(const std::vector<std::int32_t>& history,
                                      std::size_t out_len) const;

    Result<std::vector<bf16_t>> gather_bf16(const std::vector<std::int32_t>& history,
                                            std::size_t out_len) const;

    Status gather_bf16_into(const std::vector<std::int32_t>& history,
                            std::size_t out_len, std::span<bf16_t> out) const;

    Result<std::vector<bf16_t>> gather_bf16_stateless(
        const std::vector<std::int32_t>& prefix_tail,
        std::span<const std::int32_t> tokens) const;

    Result<std::vector<bf16_t>> gather_bf16_batch(
        const std::vector<std::int32_t>& prefix_tail,
        std::span<const std::int32_t> tokens) const;

    Status gather_bf16_batch_into(
        const std::vector<std::int32_t>& prefix_tail,
        std::span<const std::int32_t> tokens,
        std::span<bf16_t> out) const;

private:
    Status decode_row_into(std::uint64_t row, bool include_head_bias, std::span<float> out) const;
    struct PinnedHostMapping {
        void* host = nullptr;
        void* device = nullptr;
        std::size_t bytes = 0u;
        int owner_device = -1;
        bool registered = false;
        bool hip_malloc = false;
        bool portable = false;
        PinnedHostMapping() = default;
        ~PinnedHostMapping() noexcept;
        PinnedHostMapping(PinnedHostMapping&& other) noexcept;
        PinnedHostMapping& operator=(PinnedHostMapping&& other) noexcept;
        PinnedHostMapping(const PinnedHostMapping&) = delete;
        PinnedHostMapping& operator=(const PinnedHostMapping&) = delete;
        bool allocate(std::size_t payload) noexcept;
        bool map_shared_fd(int fd, std::size_t offset, std::size_t payload, bool writable) noexcept;
        bool register_mapped() noexcept;
        [[nodiscard]] void* current_device_pointer() const noexcept;
        void release() noexcept;
    };
    struct DeviceViewEntry {
        GpuGatherDeviceView view;
        PinnedHostMapping owned_heads;
    };
    struct DeviceViewCache {
        std::mutex mutex;
        std::unordered_map<int, DeviceViewEntry> entries;
    };
    struct NgramHead {
        std::unique_ptr<io::SafetensorsReader> reader;
        const std::uint8_t* codes = nullptr;
        const std::uint8_t* scales = nullptr;
        std::vector<std::uint16_t> codebook;
        std::size_t rows = 0;
        std::size_t width = 0;
        std::size_t scale_bytes = 0;
        std::size_t interleaved_stride = 0;
        unsigned bits = 0;
    };
    struct NgramBlock {
        std::uint64_t key = 0;
        std::vector<std::uint8_t> data;
    };
    struct NgramState {
        std::vector<NgramHead> heads;
        std::vector<NgramBlock> blocks;
        std::unordered_map<std::uint64_t, std::size_t> index;
        std::size_t capacity = 0;
        std::size_t next = 0;
        std::mutex mutex;
        PinnedHostMapping pinned_table;
        PinnedHostMapping pinned_heads;
        std::vector<std::size_t> head_offsets_bytes;
        bool all_heads_4bit = false;
    };
    std::shared_ptr<NgramState> ngram_;
    static Result<PleTable> load_ngram(const std::string& root,
                                       const PleGeometry& geometry);
    static Result<PleTable> load_index_shards(const std::string& model_dir,
                                              const PleGeometry& geometry);
    std::size_t head_for_row(std::uint64_t row) const noexcept;

    TableFormat format_ = TableFormat::Fp8E4M3;
    float fp8_scale_ = 1.0f;

    struct FreeDeleter {
        void operator()(void* p) const noexcept;
    };
    struct Shard {
        std::unique_ptr<std::uint8_t, FreeDeleter> data;
        std::size_t bytes = 0;
    };

    std::uint64_t rows_ = 0;
    std::uint32_t row_width_ = 0;
    std::uint32_t row_bytes_ = 0;
    std::uint32_t shard_count_ = 0;
    std::uint32_t shard_rows_ = 0;
    std::uint32_t ngram_size_ = 0;
    std::uint32_t heads_per_ngram_ = 0;
    std::int32_t eos_token_id_ = 0;
    std::uint64_t payload_bytes_ = 0;
    bool prefaulted_ = false;
    bool gather_portable_ = false;
    int gather_device_ = -1;
    std::shared_ptr<DeviceViewCache> device_views_;

    std::vector<Shard> shards_;
    PinnedHostMapping fp8_mapping_;
    PinnedHostMapping fp8_bias_mapping_;
    std::vector<std::uint16_t> head_bias_f16_;
    std::vector<std::int64_t> head_offsets_;
    std::vector<std::int64_t> head_vocab_sizes_;
    std::vector<std::int64_t> layer_multipliers_;
};

}
}
