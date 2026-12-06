#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/executor.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

namespace shelf {
namespace runtime {

using ::shelf::inference::prefix::PrefixKVConfig;
using ::shelf::inference::prefix::PrefixKVHit;
using ::shelf::inference::prefix::PrefixSequence;
using ::shelf::inference::prefix::PrefixSequenceSet;
using ::shelf::kernel::fp8e4m3_storage_t;

namespace {

std::size_t align_host(std::size_t bytes) {
    return (bytes + 255u) & ~static_cast<std::size_t>(255u);
}

std::size_t gdn_conv_slot_bytes(const GdnStatePool& pool) {
    const GdnStatePoolLayout& layout = pool.layout();
    return static_cast<std::size_t>(layout.num_gdn_states) * layout.conv_history *
           layout.conv_history_stride * sizeof(bf16_t);
}

std::size_t gdn_recurrent_slot_bytes(const GdnStatePool& pool) {
    const GdnStatePoolLayout& layout = pool.layout();
    return static_cast<std::size_t>(layout.num_gdn_states) * layout.num_v_heads *
           layout.head_k * layout.head_v * sizeof(::shelf::state::GdnStateScalar);
}

std::size_t qsa_pooled_slot_bytes(const ::shelf::state::QsaKeyStatePool& pool) {
    return static_cast<std::size_t>(pool.num_qsa_states()) * pool.max_blocks() *
           pool.head_dim() * sizeof(bf16_t);
}

std::size_t qsa_partial_slot_bytes(const ::shelf::state::QsaKeyStatePool& pool) {
    return static_cast<std::size_t>(pool.num_qsa_states()) * pool.compress_ratio() *
           pool.head_dim() * sizeof(bf16_t);
}

std::size_t qsa_count_slot_bytes(const ::shelf::state::QsaKeyStatePool& pool) {
    return static_cast<std::size_t>(pool.num_qsa_states()) * 2u * sizeof(uint32_t);
}

std::size_t ple_slot_bytes(const ::shelf::state::PleConvStatePool& pool) {
    return static_cast<std::size_t>(pool.num_ple_states()) *
           pool.layout().history * pool.channels() * sizeof(bf16_t);
}

struct HostRankRegion {
    std::size_t conv = 0;
    std::size_t rec = 0;
    std::size_t qsa_pooled = 0;
    std::size_t qsa_partial = 0;
    std::size_t qsa_counts = 0;
    std::size_t ple = 0;

    std::size_t conv_bytes = 0;
    std::size_t rec_bytes = 0;
    std::size_t qsa_pooled_bytes = 0;
    std::size_t qsa_partial_bytes = 0;
    std::size_t qsa_counts_bytes = 0;
    std::size_t ple_bytes = 0;
};

struct HostLayout {
    std::vector<HostRankRegion> ranks;
    std::size_t ring = 0;
    std::size_t ring_bytes = 0;
    std::size_t slot_bytes = 0;
};

struct PrefixRank {
    GdnStatePool* active = nullptr;
    std::optional<GdnStatePool> capture;
    hipStream_t stream = nullptr;
    int device = -1;
    ::shelf::state::QsaKeyStatePool* active_qsa = nullptr;
    std::optional<::shelf::state::QsaKeyStatePool> capture_qsa;
    ::shelf::state::PleConvStatePool* active_ple_conv = nullptr;
    std::optional<::shelf::state::PleConvStatePool> capture_ple_conv;
};

HostLayout make_host_layout(const std::vector<PrefixRank>& ranks,
                            std::size_t ring_bytes) {
    HostLayout layout;
    layout.ranks.resize(ranks.size());
    std::size_t offset = 0;
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        const PrefixRank& rank = ranks[r];
        HostRankRegion& region = layout.ranks[r];
        region.conv_bytes = gdn_conv_slot_bytes(*rank.active);
        region.rec_bytes = gdn_recurrent_slot_bytes(*rank.active);
        if (rank.active_qsa != nullptr) {
            region.qsa_pooled_bytes = qsa_pooled_slot_bytes(*rank.active_qsa);
            region.qsa_partial_bytes = qsa_partial_slot_bytes(*rank.active_qsa);
            region.qsa_counts_bytes = qsa_count_slot_bytes(*rank.active_qsa);
        }
        if (rank.active_ple_conv != nullptr) {
            region.ple_bytes = ple_slot_bytes(*rank.active_ple_conv);
        }
        region.conv = offset;
        offset += align_host(region.conv_bytes);
        region.rec = offset;
        offset += align_host(region.rec_bytes);
        region.qsa_pooled = offset;
        offset += align_host(region.qsa_pooled_bytes);
        region.qsa_partial = offset;
        offset += align_host(region.qsa_partial_bytes);
        region.qsa_counts = offset;
        offset += align_host(region.qsa_counts_bytes);
        region.ple = offset;
        offset += align_host(region.ple_bytes);
    }
    layout.ring = offset;
    offset += align_host(ring_bytes);
    layout.ring_bytes = ring_bytes;
    layout.slot_bytes = offset == 0u ? 1u : offset;
    return layout;
}

Result<PrefixRank> make_rank(gpu::GpuArena& arena, GdnStatePool& active,
                             ::shelf::state::QsaKeyStatePool* qsa,
                             ::shelf::state::PleConvStatePool* ple,
                             uint32_t capture_slots, hipStream_t stream,
                             int device) {
    if (qsa && (qsa->device_view().pooled_base == nullptr ||
                qsa->max_sequences() < active.max_sequences())) {
        return Status::invalid_argument("QSA keys required for all active slots", __FILE__, __LINE__);
    }
    PrefixRank rank;
    rank.active = &active;
    rank.active_qsa = qsa;
    rank.active_ple_conv = ple;
    rank.stream = stream;
    rank.device = device;
    if (capture_slots == 0u) return rank;
    auto capture = GdnStatePool::create(arena, capture_slots, active.layout());
    if (!capture.ok()) return capture.status();
    rank.capture.emplace(capture.release());
    if (qsa != nullptr) {
        auto pool = ::shelf::state::QsaKeyStatePool::create(
            arena, capture_slots, qsa->layout(), state::QsaPoolStorage::PrefixCapture);
        if (!pool.ok()) return pool.status();
        rank.capture_qsa.emplace(pool.release());
    }
    if (ple != nullptr) {
        auto pool = ::shelf::state::PleConvStatePool::create(arena, capture_slots,
                                                             ple->layout());
        if (!pool.ok()) return pool.status();
        rank.capture_ple_conv.emplace(pool.release());
    }
    return rank;
}

class HostCheckpointBlock {
 public:
    HostCheckpointBlock() = default;
    ~HostCheckpointBlock() { (void)shutdown(); }
    HostCheckpointBlock(const HostCheckpointBlock&) = delete;
    HostCheckpointBlock& operator=(const HostCheckpointBlock&) = delete;

    Status allocate(std::size_t bytes) {
        if (bytes == 0u) return Status::make_ok();
        void* base = nullptr;
        const hipError_t err = hipHostMalloc(&base, bytes, hipHostMallocDefault);
        if (err != hipSuccess || base == nullptr) {
            return Status::hip_error("prefix cache host checkpoint allocation",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        std::memset(base, 0, bytes);
        base_ = base;
        bytes_ = bytes;
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        if (base_ == nullptr) return Status::make_ok();
        void* base = base_;
        base_ = nullptr;
        bytes_ = 0;
        const hipError_t err = hipHostFree(base);
        if (err != hipSuccess) {
            return Status::hip_error("prefix cache host checkpoint release",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    std::byte* data() const noexcept { return static_cast<std::byte*>(base_); }

    std::size_t bytes() const noexcept { return bytes_; }

 private:
    void* base_ = nullptr;
    std::size_t bytes_ = 0;
};

Status gdn_slot_to_host(const GdnStatePool& pool, SequenceSlotId slot,
                        std::byte* base, const HostRankRegion& region,
                        hipStream_t stream) {
    const ::shelf::state::GdnStatePoolDeviceView view = pool.device_view();
    if (view.num_gdn_states == 0u) return Status::make_ok();
    const std::byte* conv = reinterpret_cast<const std::byte*>(view.conv_base) +
        static_cast<std::size_t>(slot) * view.conv_slot_stride * sizeof(bf16_t);
    hipError_t err = hipMemcpyAsync(base + region.conv, conv, region.conv_bytes,
                                    hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache GDN conv to host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    const std::byte* rec =
        reinterpret_cast<const std::byte*>(view.recurrent_base) +
        static_cast<std::size_t>(slot) * view.recurrent_slot_stride * sizeof(::shelf::state::GdnStateScalar);
    err = hipMemcpyAsync(base + region.rec, rec, region.rec_bytes,
                         hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache GDN recurrent to host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status gdn_slot_from_host(const GdnStatePool& pool, SequenceSlotId slot,
                          const std::byte* base, const HostRankRegion& region,
                          hipStream_t stream) {
    const ::shelf::state::GdnStatePoolDeviceView view = pool.device_view();
    if (view.num_gdn_states == 0u) return Status::make_ok();
    std::byte* conv = reinterpret_cast<std::byte*>(view.conv_base) +
        static_cast<std::size_t>(slot) * view.conv_slot_stride * sizeof(bf16_t);
    hipError_t err = hipMemcpyAsync(conv, base + region.conv, region.conv_bytes,
                                    hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache GDN conv from host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    std::byte* rec = reinterpret_cast<std::byte*>(view.recurrent_base) +
        static_cast<std::size_t>(slot) * view.recurrent_slot_stride * sizeof(::shelf::state::GdnStateScalar);
    err = hipMemcpyAsync(rec, base + region.rec, region.rec_bytes,
                         hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache GDN recurrent from host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

std::size_t qsa_pooled_row_bytes(const state::QsaKeyStatePoolDeviceView& view,
                                 uint32_t boundary) {
    const uint32_t blocks = std::min(view.max_blocks, boundary / view.compress_ratio);
    return static_cast<std::size_t>(blocks) * view.head_dim * sizeof(bf16_t);
}

hipError_t copy_qsa_rows(void* dst, const void* src,
                         const state::QsaKeyStatePoolDeviceView& view,
                         uint32_t boundary, hipMemcpyKind kind, hipStream_t stream) {
    const std::size_t width = qsa_pooled_row_bytes(view, boundary);
    if (width == 0u) return hipSuccess;
    const std::size_t pitch = view.pooled_layer_stride * sizeof(bf16_t);
    return hipMemcpy2DAsync(dst, pitch, src, pitch, width, view.num_qsa_states,
                            kind, stream);
}

Status qsa_slot_to_host(const state::QsaKeyStatePool& active, SequenceSlotId active_slot,
                        const state::QsaKeyStatePool& tail, SequenceSlotId tail_slot,
                        uint32_t boundary, std::byte* base, const HostRankRegion& region,
                        hipStream_t stream) {
    const auto keys = active.device_view();
    const auto* pooled = keys.pooled_base + active_slot * keys.pooled_slot_stride;
    hipError_t err = copy_qsa_rows(base + region.qsa_pooled, pooled, keys, boundary,
                                   hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache QSA pooled to host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    const auto view = tail.device_view();
    const std::byte* partial =
        reinterpret_cast<const std::byte*>(view.partial_base) +
        static_cast<std::size_t>(tail_slot) * view.partial_slot_stride * sizeof(bf16_t);
    err = hipMemcpyAsync(base + region.qsa_partial, partial,
                         region.qsa_partial_bytes, hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache QSA partial to host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    const std::byte* counts =
        reinterpret_cast<const std::byte*>(view.pool_count_base) +
        static_cast<std::size_t>(tail_slot) * view.count_slot_stride * sizeof(uint32_t);
    err = hipMemcpyAsync(base + region.qsa_counts, counts, region.qsa_counts_bytes,
                         hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache QSA counts to host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status qsa_slot_from_host(const state::QsaKeyStatePool& pool, SequenceSlotId slot,
                          uint32_t boundary, const std::byte* base,
                          const HostRankRegion& region, hipStream_t stream) {
    const auto view = pool.device_view();
    auto* pooled = view.pooled_base + slot * view.pooled_slot_stride;
    hipError_t err = copy_qsa_rows(pooled, base + region.qsa_pooled, view, boundary,
                                   hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache QSA pooled from host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    std::byte* partial = reinterpret_cast<std::byte*>(view.partial_base) +
        static_cast<std::size_t>(slot) * view.partial_slot_stride * sizeof(bf16_t);
    err = hipMemcpyAsync(partial, base + region.qsa_partial,
                         region.qsa_partial_bytes, hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache QSA partial from host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    std::byte* counts = reinterpret_cast<std::byte*>(view.pool_count_base) +
        static_cast<std::size_t>(slot) * view.count_slot_stride * sizeof(uint32_t);
    err = hipMemcpyAsync(counts, base + region.qsa_counts, region.qsa_counts_bytes,
                         hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache QSA counts from host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status ple_slot_to_host(const ::shelf::state::PleConvStatePool& pool,
                        SequenceSlotId slot, std::byte* base,
                        const HostRankRegion& region, hipStream_t stream) {
    const ::shelf::state::PleConvStatePoolDeviceView view = pool.device_view();
    const std::byte* from = reinterpret_cast<const std::byte*>(view.base) +
        static_cast<std::size_t>(slot) * view.slot_stride * sizeof(bf16_t);
    const hipError_t err = hipMemcpyAsync(base + region.ple, from, region.ple_bytes,
                                          hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache PLE conv to host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status ple_slot_from_host(const ::shelf::state::PleConvStatePool& pool,
                          SequenceSlotId slot, const std::byte* base,
                          const HostRankRegion& region, hipStream_t stream) {
    const ::shelf::state::PleConvStatePoolDeviceView view = pool.device_view();
    std::byte* to = reinterpret_cast<std::byte*>(view.base) +
        static_cast<std::size_t>(slot) * view.slot_stride * sizeof(bf16_t);
    const hipError_t err = hipMemcpyAsync(to, base + region.ple, region.ple_bytes,
                                          hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("prefix cache PLE conv from host",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

class PrefixSequenceAdapter final : public PrefixSequence {
 public:
    explicit PrefixSequenceAdapter(PagedSequenceState& state) : state_(state) {}

    PagedKVPool& kv_pool() override { return *state_.kv_pool(); }
    uint32_t position() const override { return state_.position; }
    std::span<const PageId> block_table() const override {
        return std::span<const PageId>(state_.block_table.data(),
                                       state_.block_table.size());
    }
    Status append_pages(std::span<const PageId> pages,
                        std::span<const uint8_t> owned,
                        hipStream_t stream) override {
        return state_.append_pages(pages, owned, stream);
    }
    Status commit_prefix(uint32_t tokens) override {
        return commit_sequence_append(state_, state_.request_handle(), tokens);
    }
    Status rollback_pages(uint32_t page_count, hipStream_t stream) override {
        return rollback_sequence_append(state_, page_count, stream);
    }

 private:
    PagedSequenceState& state_;
};

class PrefixSequenceSetAdapter final : public PrefixSequenceSet {
 public:
    PrefixSequenceSetAdapter(const PagedSequenceState& source, TpBatchHook* hook) {
        const uint32_t count = hook != nullptr ? hook->on_prefix_rank_count() : 1u;
        ranks_.reserve(count);
        for (uint32_t r = 0; r < count; ++r) {
            PagedSequenceState* seq = r == 0u
                ? const_cast<PagedSequenceState*>(&source)
                : hook->on_prefix_rank_sequence(source, r);
            if (seq == nullptr || !seq->is_usable()) {
                ranks_.clear();
                wrappers_.clear();
                return;
            }
            ranks_.push_back(seq);
            wrappers_.push_back(std::make_unique<PrefixSequenceAdapter>(*seq));
        }
    }

    uint32_t rank_count() const override {
        return static_cast<uint32_t>(ranks_.size());
    }

    PrefixSequence& rank(uint32_t index) override { return *wrappers_.at(index); }

    bool valid() const noexcept { return !ranks_.empty(); }

    bool has_unprotected_sink_page(uint32_t boundary) const {
        for (const auto* seq : ranks_) {
            const auto& pool = *seq->kv_pool();
            if (pool.sink_slots() == 0u) continue;
            const uint32_t protected_tokens = std::min<uint32_t>(boundary, pool.rotg4_format().sink_tokens);
            for (size_t i = 0; i < seq->block_table.size() && i * pool.page_tokens() < protected_tokens; ++i) {
                if (pool.page_sink_slot(seq->block_table[i]) == state::kInvalidSinkSlot) return true;
            }
        }
        return false;
    }

    SequenceSlotId state_slot(uint32_t index) const {
        return ranks_.at(index)->slot;
    }

 private:
    std::vector<PagedSequenceState*> ranks_;
    std::vector<std::unique_ptr<PrefixSequenceAdapter>> wrappers_;
};

class FamilyPrefixState {
 public:
    static Result<std::unique_ptr<FamilyPrefixState>> create(
        gpu::GpuArena& arena,
        GdnStatePool& active_state,
        ::shelf::state::QsaKeyStatePool* active_qsa,
        ::shelf::state::PleConvStatePool* active_ple_conv,
        const std::vector<PrefixCacheRankContext>& extra_ranks,
        const PrefixCacheConfig& config) {
        auto state = std::unique_ptr<FamilyPrefixState>(new FamilyPrefixState());
        state->checkpoints_ = config.checkpoints;
        state->capture_slots_ = config.capture_slots;
        {
            auto rank = make_rank(arena, active_state, active_qsa, active_ple_conv,
                                  config.capture_slots, nullptr, -1);
            if (!rank.ok()) return rank.status();
            state->ranks_.push_back(rank.release());
        }
        for (const PrefixCacheRankContext& ctx : extra_ranks) {
            if (ctx.active_state == nullptr || ctx.arena == nullptr ||
                ctx.stream == nullptr) {
                return Status::invalid_argument(
                    "prefix cache rank context is incomplete", __FILE__, __LINE__);
            }
            auto scope = shelf::gpu::ScopedDevice::create(ctx.device);
            if (!scope.ok()) return scope.status();
            auto rank = make_rank(*ctx.arena, *ctx.active_state, ctx.active_qsa,
                                  ctx.active_ple_conv, config.capture_slots,
                                  ctx.stream, ctx.device);
            if (!rank.ok()) return rank.status();
            state->ranks_.push_back(rank.release());
        }
        state->layout_ = make_host_layout(state->ranks_, config.spec_ring_bytes);
        const Status allocate_st =
            state->host_.allocate(state->layout_.slot_bytes * config.checkpoints);
        if (!allocate_st.ok()) return allocate_st;
        state->ring_length_.assign(config.checkpoints, 0u);
        state->ring_next_.assign(config.checkpoints, 0u);
        state->ring_saved_.assign(config.checkpoints, 0u);
        for (uint32_t i = config.capture_slots; i-- > 0;) {
            state->capture_free_.push_back(i);
        }
        for (uint32_t i = config.checkpoints; i-- > 0;) {
            state->check_free_.push_back(i);
        }
        return state;
    }

    Status shutdown() noexcept {
        Status first_error = host_.shutdown();
        ranks_.clear();
        if (!first_error.ok()) return first_error;
        return Status::make_ok();
    }

    Result<uint32_t> acquire_capture_slot() {
        if (capture_free_.empty()) {
            return Status::insufficient_memory("prefix capture slots exhausted",
                                               __FILE__, __LINE__);
        }
        const uint32_t slot = capture_free_.back();
        capture_free_.pop_back();
        return slot;
    }

    void release_capture_slot(uint32_t slot) {
        if (slot < capture_slots_) capture_free_.push_back(slot);
    }

    Result<uint32_t> acquire_checkpoint_slot() {
        if (check_free_.empty()) {
            return Status::insufficient_memory("prefix checkpoint slots exhausted",
                                               __FILE__, __LINE__);
        }
        const uint32_t slot = check_free_.back();
        check_free_.pop_back();
        return slot;
    }

    void release_checkpoint_slot(uint32_t slot) {
        if (slot >= checkpoints_) return;
        ring_length_[slot] = 0u;
        ring_next_[slot] = 0u;
        ring_saved_[slot] = 0u;
        check_free_.push_back(slot);
    }

    uint32_t ring_length(uint32_t slot) const noexcept {
        return slot < ring_length_.size() && ring_saved_[slot] != 0u
            ? ring_length_[slot]
            : 0u;
    }

    uint32_t ring_next(uint32_t slot) const noexcept {
        return slot < ring_next_.size() && ring_saved_[slot] != 0u
            ? ring_next_[slot]
            : 0u;
    }

    Status capture_gdn(uint32_t capture_slot, const PrefixSequenceSetAdapter& seqs,
                       hipStream_t stream) {
        for (uint32_t r = 0; r < ranks_.size(); ++r) {
            PrefixRank& rank = ranks_[r];
            hipStream_t use = stream;
            std::optional<gpu::ScopedDevice> scope;
            if (rank.device >= 0) {
                auto created = gpu::ScopedDevice::create(rank.device);
                if (!created.ok()) return created.status();
                scope.emplace(created.release());
                use = rank.stream;
            }
            if (!rank.capture.has_value()) {
                return Status::invalid_state("prefix capture pool missing", __FILE__,
                                             __LINE__);
            }
            Status st = rank.capture->copy_slot_from(capture_slot, *rank.active,
                                                     seqs.state_slot(r), use);
            if (!st.ok()) return st;
            if (rank.active_qsa != nullptr && rank.capture_qsa.has_value()) {
                st = rank.capture_qsa->copy_slot_from(capture_slot, *rank.active_qsa,
                                                      seqs.state_slot(r), use);
                if (!st.ok()) return st;
            }
            if (rank.active_ple_conv != nullptr &&
                rank.capture_ple_conv.has_value()) {
                st = rank.capture_ple_conv->copy_slot_from(
                    capture_slot, *rank.active_ple_conv, seqs.state_slot(r), use);
                if (!st.ok()) return st;
            }
        }
        return Status::make_ok();
    }

    Status save_active(uint32_t check_slot, const PrefixSequenceSetAdapter& seqs,
                       uint32_t boundary, hipStream_t stream) {
        std::byte* base = host_slot(check_slot);
        if (base == nullptr) {
            return Status::invalid_argument("prefix checkpoint slot out of range",
                                            __FILE__, __LINE__);
        }
        for (uint32_t r = 0; r < ranks_.size(); ++r) {
            PrefixRank& rank = ranks_[r];
            hipStream_t use = stream;
            std::optional<gpu::ScopedDevice> scope;
            if (rank.device >= 0) {
                auto created = gpu::ScopedDevice::create(rank.device);
                if (!created.ok()) return created.status();
                scope.emplace(created.release());
                use = rank.stream;
            }
            const HostRankRegion& region = layout_.ranks[r];
            Status st = gdn_slot_to_host(*rank.active, seqs.state_slot(r), base,
                                         region, use);
            if (!st.ok()) return st;
            if (rank.active_qsa != nullptr) {
                st = qsa_slot_to_host(*rank.active_qsa, seqs.state_slot(r), *rank.active_qsa,
                                      seqs.state_slot(r), boundary, base, region, use);
                if (!st.ok()) return st;
            }
            if (rank.active_ple_conv != nullptr) {
                st = ple_slot_to_host(*rank.active_ple_conv, seqs.state_slot(r),
                                      base, region, use);
                if (!st.ok()) return st;
            }
        }
        return Status::make_ok();
    }

    Status copy_capture(uint32_t check_slot, uint32_t capture_slot,
                        const PrefixSequenceSetAdapter& seqs, uint32_t boundary, hipStream_t stream) {
        std::byte* base = host_slot(check_slot);
        if (base == nullptr) {
            return Status::invalid_argument("prefix checkpoint slot out of range",
                                            __FILE__, __LINE__);
        }
        for (uint32_t r = 0; r < ranks_.size(); ++r) {
            PrefixRank& rank = ranks_[r];
            hipStream_t use = stream;
            std::optional<gpu::ScopedDevice> scope;
            if (rank.device >= 0) {
                auto created = gpu::ScopedDevice::create(rank.device);
                if (!created.ok()) return created.status();
                scope.emplace(created.release());
                use = rank.stream;
            }
            if (!rank.capture.has_value()) {
                return Status::invalid_state("prefix capture pool missing", __FILE__,
                                             __LINE__);
            }
            const HostRankRegion& region = layout_.ranks[r];
            Status st = gdn_slot_to_host(*rank.capture, capture_slot, base, region,
                                         use);
            if (!st.ok()) return st;
            if (rank.capture_qsa.has_value()) {
                st = qsa_slot_to_host(*rank.active_qsa, seqs.state_slot(r), *rank.capture_qsa,
                                      capture_slot, boundary, base, region, use);
                if (!st.ok()) return st;
            }
            if (rank.capture_ple_conv.has_value()) {
                st = ple_slot_to_host(*rank.capture_ple_conv, capture_slot, base,
                                      region, use);
                if (!st.ok()) return st;
            }
        }
        return Status::make_ok();
    }

    Status restore_active(uint32_t check_slot, const PrefixSequenceSetAdapter& seqs,
                          uint32_t boundary, hipStream_t stream) {
        const std::byte* base = host_slot(check_slot);
        if (base == nullptr) {
            return Status::invalid_argument("prefix checkpoint slot out of range",
                                            __FILE__, __LINE__);
        }
        for (uint32_t r = 0; r < ranks_.size(); ++r) {
            PrefixRank& rank = ranks_[r];
            hipStream_t use = stream;
            std::optional<gpu::ScopedDevice> scope;
            if (rank.device >= 0) {
                auto created = gpu::ScopedDevice::create(rank.device);
                if (!created.ok()) return created.status();
                scope.emplace(created.release());
                use = rank.stream;
            }
            const HostRankRegion& region = layout_.ranks[r];
            Status st = gdn_slot_from_host(*rank.active, seqs.state_slot(r), base,
                                           region, use);
            if (!st.ok()) return st;
            if (rank.active_qsa != nullptr) {
                st = qsa_slot_from_host(*rank.active_qsa, seqs.state_slot(r), boundary,
                                        base, region, use);
                if (!st.ok()) return st;
            }
            if (rank.active_ple_conv != nullptr) {
                st = ple_slot_from_host(*rank.active_ple_conv, seqs.state_slot(r),
                                        base, region, use);
                if (!st.ok()) return st;
            }
        }
        return Status::make_ok();
    }

    Status save_ring(uint32_t check_slot, const SpecRingRef& ring,
                     uint32_t position, hipStream_t stream) {
        std::byte* base = host_slot(check_slot);
        if (base == nullptr || layout_.ring_bytes == 0u || !ring.valid()) {
            return Status::invalid_argument("prefix ring slot unavailable", __FILE__,
                                            __LINE__);
        }
        ring_saved_[check_slot] = 0u;
        const uint32_t next = std::min(ring.next_position, position);
        const uint32_t length = std::min(ring.length, next);
        const std::size_t half = layout_.ring_bytes / 2u;
        hipError_t err = hipMemcpyAsync(base + layout_.ring, ring.k, half,
                                        hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("prefix ring save K", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = hipMemcpyAsync(base + layout_.ring + half, ring.v, half,
                             hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("prefix ring save V", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        ring_length_[check_slot] = length;
        ring_next_[check_slot] = next;
        ring_saved_[check_slot] = 1u;
        return Status::make_ok();
    }

    Status load_ring(uint32_t check_slot, SpecRingOut* ring, hipStream_t stream) {
        if (ring == nullptr || !ring->valid()) return Status::make_ok();
        ring->length = 0u;
        ring->next_position = 0u;
        if (check_slot >= ring_saved_.size() || ring_saved_[check_slot] == 0u ||
            layout_.ring_bytes == 0u) {
            return Status::make_ok();
        }
        const std::byte* base = host_slot(check_slot);
        if (base == nullptr) {
            return Status::invalid_argument("prefix checkpoint slot out of range",
                                            __FILE__, __LINE__);
        }
        const std::size_t half = layout_.ring_bytes / 2u;
        hipError_t err = hipMemcpyAsync(ring->k, base + layout_.ring, half,
                                        hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("prefix ring load K", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = hipMemcpyAsync(ring->v, base + layout_.ring + half, half,
                             hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("prefix ring load V", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        ring->length = ring_length_[check_slot];
        ring->next_position = ring_next_[check_slot];
        return Status::make_ok();
    }

    Status load_ring_from_slot(uint32_t check_slot, uint32_t ring_len,
                               uint32_t ring_next_pos, SpecRingOut* ring,
                               hipStream_t stream) {
        if (check_slot >= checkpoints_) {
            return Status::invalid_argument("prefix checkpoint slot out of range",
                                            __FILE__, __LINE__);
        }
        ring_length_[check_slot] = ring_len;
        ring_next_[check_slot] = ring_next_pos;
        ring_saved_[check_slot] = (ring_len != 0u || ring_next_pos != 0u) ? 1u : 0u;
        return load_ring(check_slot, ring, stream);
    }

    std::span<const std::byte> tier_slot_bytes(uint32_t slot, uint32_t boundary) {
        std::byte* ptr = host_slot(slot);
        if (ptr == nullptr) return {};
        for (std::size_t r = 0; r < ranks_.size(); ++r) {
            if (!ranks_[r].active_qsa) continue;
            const auto view = ranks_[r].active_qsa->device_view();
            const std::size_t width = qsa_pooled_row_bytes(view, boundary);
            const std::size_t pitch = view.pooled_layer_stride * sizeof(bf16_t);
            for (uint32_t layer = 0; layer < view.num_qsa_states; ++layer) {
                std::memset(ptr + layout_.ranks[r].qsa_pooled + layer * pitch + width,
                            0, pitch - width);
            }
        }
        return std::span<const std::byte>(ptr, layout_.slot_bytes);
    }

    std::span<std::byte> host_slot_bytes_mut(uint32_t slot) noexcept {
        std::byte* ptr = host_slot(slot);
        if (ptr == nullptr) return {};
        return std::span<std::byte>(ptr, layout_.slot_bytes);
    }

    std::size_t slot_bytes() const noexcept { return layout_.slot_bytes; }

    uint32_t capture_slots() const noexcept { return capture_slots_; }

    std::size_t rank_count() const noexcept { return ranks_.size(); }

    Status capture_pools(uint32_t rank, GdnStatePool*& gdn,
                         ::shelf::state::QsaKeyStatePool*& qsa,
                         ::shelf::state::PleConvStatePool*& ple) noexcept {
        if (rank >= ranks_.size()) {
            return Status::out_of_range("prefix rank index out of range", __FILE__,
                                        __LINE__);
        }
        PrefixRank& r = ranks_[rank];
        gdn = r.capture.has_value() ? &r.capture.value() : nullptr;
        qsa = r.capture_qsa.has_value() ? &r.capture_qsa.value() : nullptr;
        ple = r.capture_ple_conv.has_value() ? &r.capture_ple_conv.value() : nullptr;
        return Status::make_ok();
    }

    std::size_t host_bytes() const noexcept { return host_.bytes(); }

 private:
    FamilyPrefixState() = default;

    std::byte* host_slot(uint32_t slot) noexcept {
        if (slot >= checkpoints_ || layout_.slot_bytes == 0u) return nullptr;
        return host_.data() + static_cast<std::size_t>(slot) * layout_.slot_bytes;
    }

    const std::byte* host_slot(uint32_t slot) const noexcept {
        if (slot >= checkpoints_ || layout_.slot_bytes == 0u) return nullptr;
        return host_.data() + static_cast<std::size_t>(slot) * layout_.slot_bytes;
    }

    std::vector<PrefixRank> ranks_;
    HostLayout layout_;
    HostCheckpointBlock host_;
    uint32_t checkpoints_ = 0;
    uint32_t capture_slots_ = 0;
    std::vector<uint32_t> capture_free_;
    std::vector<uint32_t> check_free_;
    std::vector<uint32_t> ring_length_;
    std::vector<uint32_t> ring_next_;
    std::vector<uint8_t> ring_saved_;
};

PrefixCacheBytes prefix_cache_bytes(
    const PrefixCacheConfig& config,
    const GdnStatePoolLayout& layout,
    const ::shelf::state::QsaKeyStatePoolLayout* qsa,
    const ::shelf::state::PleConvStatePoolLayout* ple_conv) noexcept {
    PrefixCacheBytes bytes;
    if (config.capture_slots == 0u) return bytes;
    bytes.state_slot =
        static_cast<std::size_t>(layout.num_gdn_states) * layout.conv_history *
            layout.conv_history_stride * sizeof(bf16_t) +
        static_cast<std::size_t>(layout.num_gdn_states) * layout.num_v_heads *
            layout.head_k * layout.head_v * sizeof(::shelf::state::GdnStateScalar);
    bytes.state =
        bytes.state_slot * static_cast<std::size_t>(config.capture_slots);
    if (config.capture_slots != 0u && qsa != nullptr) {
        bytes.extra_state +=
            state::qsa_key_state_pool_bytes(config.capture_slots, *qsa,
                                            state::QsaPoolStorage::PrefixCapture).total();
    }
    if (config.capture_slots != 0u && ple_conv != nullptr) {
        bytes.extra_state +=
            ::shelf::state::ple_conv_state_pool_bytes(config.capture_slots,
                                                      *ple_conv);
    }
    return bytes;
}

PrefixCache::PrefixCache(PrefixCache&&) noexcept = default;
PrefixCache& PrefixCache::operator=(PrefixCache&& other) noexcept {
    if (this != &other) {
        (void)shutdown();
        std::destroy_at(this);
        std::construct_at(this, std::move(other));
    }
    return *this;
}
PrefixCache::~PrefixCache() = default;

Status PrefixCache::set_tp_hook(TpBatchHook* hook) noexcept {
    tp_hook_ = hook;
    return Status::make_ok();
}

Result<PrefixStateBindings> make_prefix_state_bindings(const Executor& executor) {
    PrefixStateBindings bindings{};
    bindings.execution_tag = kv_tier_execution_tag(executor.config);
    bindings.kv = executor.kv_pool;
    bindings.gdn = executor.gdn_state_pool;
    bindings.qsa = executor.qsa_state_pool.get();
    bindings.ple = executor.ple_conv_state_pool.get();
    bindings.model_uses_qsa = executor.uses_qsa_state;
    bindings.model_uses_ple_conv = executor.uses_ple_conv_state;
    bindings.needs_history_restore = executor.external_prefix_restore != nullptr;
    return bindings;
}

Status validate_prefix_state(const PrefixStateBindings& bindings) {
    if (bindings.kv == nullptr)
        return Status::invalid_state("prefix cache: KV pool missing", __FILE__, __LINE__);
    if (bindings.gdn == nullptr)
        return Status::invalid_state("prefix cache: GDN state pool missing", __FILE__, __LINE__);
    if (bindings.model_uses_qsa && bindings.qsa == nullptr)
        return Status::unsupported(
            "prefix cache: QSA state pool is required by the model but not bound",
            __FILE__, __LINE__);
    if (bindings.model_uses_ple_conv && bindings.ple == nullptr)
        return Status::unsupported(
            "prefix cache: PLE conv state pool is required by the model but not bound",
            __FILE__, __LINE__);
    if (bindings.model_uses_ple_conv && !bindings.needs_history_restore)
        return Status::unsupported(
            "prefix cache: PLE n-gram history restore hook is missing",
            __FILE__, __LINE__);
    return Status::make_ok();
}

Result<PrefixCache> PrefixCache::create(
    gpu::GpuArena& arena,
    const PrefixStateBindings& bindings,
    const PrefixCacheConfig& config,
    const std::vector<PrefixCacheRankContext>& extra_ranks) {
    Status valid = validate_prefix_state(bindings);
    if (!valid.ok()) return valid;
    PagedKVPool& active_kv_pool = *bindings.kv;
    if ((config.shared_kv_tier || !config.kv_tier_dir.empty()) && active_kv_pool.sink_slots() != 0u) {
        return Status::unsupported("kv-tier requires rotg4:s0 for RotG4 KV", __FILE__, __LINE__);
    }
    GdnStatePool& active_state_pool = *bindings.gdn;
    ::shelf::state::QsaKeyStatePool* active_qsa_pool = bindings.qsa;
    ::shelf::state::PleConvStatePool* active_ple_conv_pool = bindings.ple;
    if (config.checkpoints == 0u) {
        return Status::invalid_argument("prefix checkpoints must be > 0", __FILE__,
                                        __LINE__);
    }
    uint32_t reuse_slots = 0u;
    if (config.strategy == PrefixCacheStrategy::Slot) {
        reuse_slots = config.slot_count != 0u
            ? config.slot_count
            : config.checkpoints - 1u;
        if (reuse_slots == 0u || reuse_slots + 1u > config.checkpoints) {
            return Status::invalid_argument(
                "slot strategy needs slot_count + 1 checkpoints", __FILE__,
                __LINE__);
        }
    }
    auto state = FamilyPrefixState::create(arena, active_state_pool, active_qsa_pool,
                                           active_ple_conv_pool, extra_ranks, config);
    if (!state.ok()) return state.status();

    std::vector<PagedKVPool*> extra_kv;
    extra_kv.reserve(extra_ranks.size());
    for (const PrefixCacheRankContext& ctx : extra_ranks) {
        if (ctx.active_kv == nullptr) {
            return Status::invalid_argument("prefix rank KV pool is null", __FILE__,
                                            __LINE__);
        }
        extra_kv.push_back(ctx.active_kv);
    }
    PrefixKVConfig kv_config;
    kv_config.min_prefix_tokens = config.min_prefix_tokens;
    kv_config.entry_capacity = config.checkpoints;
    auto kv = PrefixKVStore::create(arena, active_kv_pool, extra_kv, kv_config);
    if (!kv.ok()) return kv.status();

    PrefixCache cache;
    cache.config_ = config;
    cache.page_tokens_ = active_kv_pool.page_tokens();
    cache.state_ = state.release();
    cache.kv_ = std::make_unique<PrefixKVStore>(kv.release());
    cache.aux_ = std::make_shared<AuxTable>();
    cache.captures_.resize(config.capture_slots);
    if (config.shared_kv_tier != nullptr || !config.kv_tier_dir.empty()) {
        if (!extra_ranks.empty()) {
            return Status::unsupported(
                "kv-tier offload only supports single-rank PrefixCache",
                __FILE__, __LINE__);
        }
        cache.kv_tier_state_tag_ = compute_kv_tier_state_tag(
            active_kv_pool, cache.state_->slot_bytes(), &bindings, config.spec_ring_bytes);
        auto ns = kv_tier_model_namespace(config.kv_tier_shared_namespace, cache.kv_tier_state_tag_,
                                          bindings.execution_tag, config.model_dir,
                                          config.loop_adapter, config.draft_model_dir);
        if (!ns.ok()) return ns.status();
        cache.config_.kv_tier_shared_namespace = ns.value();
        auto codec_res = ::shelf::state::ColdPageCodec::create(64u);
        if (!codec_res.ok()) return codec_res.status();
        cache.cold_codec_ = codec_res.release();
        if (config.shared_kv_tier != nullptr) {
            if (config.shared_kv_tier->page_tokens() != active_kv_pool.page_tokens() ||
                config.shared_kv_tier->config().page_size_bytes != active_kv_pool.bytes_per_page()) {
                return Status::invalid_argument(
                    "shared kv-tier adapter page geometry mismatch", __FILE__, __LINE__);
            }
            cache.kv_tier_ = config.shared_kv_tier;
        } else {
            KvTierAdapterConfig tier_cfg;
            tier_cfg.l3_dir = config.kv_tier_dir;
            tier_cfg.page_size_bytes = active_kv_pool.bytes_per_page();
            tier_cfg.l2_capacity_bytes = config.kv_tier_l2_bytes;
            tier_cfg.l3_capacity_bytes = config.kv_tier_l3_bytes;
            tier_cfg.two_hit_admission = config.kv_tier_two_hit_admission;
            tier_cfg.cleanup_l3_on_drop = config.kv_tier_cleanup_l3_on_drop;
            auto tier_res = KvTierAdapter::create(tier_cfg, active_kv_pool.page_tokens());
            if (!tier_res.ok()) return tier_res.status();
            cache.kv_tier_ = std::shared_ptr<KvTierAdapter>(tier_res.release());
        }
    }
    std::shared_ptr<SlotTable> slots;
    if (reuse_slots != 0u) {
        slots = std::make_shared<SlotTable>();
        slots->slots.resize(reuse_slots);
    }
    cache.slots_ = slots;
    FamilyPrefixState* state_ptr = cache.state_.get();
    std::shared_ptr<AuxTable> aux = cache.aux_;
    cache.kv_->set_evict_callback([state_ptr, aux, slots](uint64_t payload) {
        if (slots) {
            for (ReuseSlot& slot : slots->slots) {
                if (slot.payload == payload) {
                    slot.entry_id = 0;
                    slot.payload = 0;
                    break;
                }
            }
        }
        auto it = aux->slots.find(payload);
        if (it == aux->slots.end()) return;
        state_ptr->release_checkpoint_slot(it->second.check_slot);
        aux->slots.erase(it);
    });
    return cache;
}

Status PrefixCache::shutdown() noexcept {
    if (kv_) {
        kv_->set_evict_callback({});
        (void)kv_->shutdown();
    }
    Status first_error = Status::make_ok();
    if (state_) {
        const Status st = state_->shutdown();
        if (!st.ok() && first_error.ok()) first_error = st;
    }
    const Status codec_st = cold_codec_.shutdown();
    if (!codec_st.ok() && first_error.ok()) first_error = codec_st;
    kv_tier_.reset();
    tier_hits_.clear();
    kv_.reset();
    state_.reset();
    aux_.reset();
    return first_error;
}

PrefixCache::CaptureState* PrefixCache::resolve_capture(
    CaptureId capture,
    const PagedSequenceState* seq) {
    const uint32_t index = capture & 0xFFFFu;
    const uint32_t generation = capture >> 16;
    if (index >= captures_.size()) return nullptr;
    CaptureState& state = captures_[index];
    if (!state.active || state.generation != generation) return nullptr;
    if (seq != nullptr &&
        (state.seq_slot != seq->slot || state.seq_generation != seq->generation)) {
        return nullptr;
    }
    return &state;
}

Result<uint32_t> PrefixCache::acquire_state_slot(hipStream_t) {
    auto checkpoint = state_->acquire_checkpoint_slot();
    if (checkpoint.ok()) return checkpoint;
    auto evicted = kv_->evict_lru();
    if (!evicted.ok()) return checkpoint;
    return state_->acquire_checkpoint_slot();
}

PrefixHit PrefixCache::lookup(const std::vector<uint32_t>& tokens,
                             uint32_t max_position) {
    PrefixHit out;
    if (!kv_ || !state_ || !aux_) return out;
    const PrefixKVHit hit = kv_->lookup(tokens, max_position);
    out.match_tokens = hit.match_tokens;
    if (hit.hit()) {
        const auto it = aux_->slots.find(hit.payload);
        if (it != aux_->slots.end()) {
            out.entry_id = hit.entry_id;
            out.state_position = hit.position;
            out.match_tokens = hit.match_tokens;
            out.ring_length = state_->ring_length(it->second.check_slot);
            out.ring_next_position = state_->ring_next(it->second.check_slot);
            out.slot = it->second.reuse_slot;
        }
    }
    if (kv_tier_ != nullptr && tokens.size() >= page_tokens_) {
        const KvTierTenantScope scope{
            config_.kv_tier_tenant_id, config_.kv_tier_shared_namespace};
        auto tier_res = kv_tier_->lookup_prefix(
            scope, tokens, kv_tier_state_tag_, max_position);
        if (tier_res.ok()) {
            const KvTierPrefixHit& th = tier_res.value();
            const uint32_t tier_pos =
                static_cast<uint32_t>(th.matched_chunks * page_tokens_);
            if (th.has_state_hit && th.matched_chunks > 0u &&
                tier_pos >= config_.min_prefix_tokens &&
                (!out.hit() || tier_pos > out.state_position)) {
                constexpr uint64_t kTierEntryBit = 1ull << 63;
                const uint64_t tier_id = kTierEntryBit | (next_tier_entry_id_++);
                if (tier_hits_.size() >= 64u) {
                    tier_hits_.erase(tier_hits_.begin());
                }
                TierHitRecord rec;
                rec.entry_id = tier_id;
                rec.tokens.assign(tokens.begin(), tokens.begin() + tier_pos);
                rec.matched_pages = static_cast<uint32_t>(th.matched_chunks);
                rec.state_position = tier_pos;
                tier_hits_.push_back(std::move(rec));
                out.entry_id = tier_id;
                out.state_position = tier_pos;
                out.match_tokens = std::max(out.match_tokens, tier_pos);
                out.ring_length = 0u;
                out.ring_next_position = 0u;
                out.slot = kInvalidReuseSlot;
                ++stats_.tier_hits;
            }
        }
    }
    return out;
}

uint32_t PrefixCache::reserve_reuse_slot(uint64_t owner, const PrefixHit& hit) noexcept {
    if (!slots_ || slots_->slots.empty()) return kInvalidReuseSlot;
    std::vector<ReuseSlot>& slots = slots_->slots;
    for (uint32_t i = 0; i < slots.size(); ++i) {
        if (slots[i].reserved && slots[i].owner == owner) return i;
    }
    if (hit.hit() && hit.slot != kInvalidReuseSlot && hit.slot < slots.size() &&
        !slots[hit.slot].reserved) {
        ReuseSlot& slot = slots[hit.slot];
        slot.reserved = true;
        slot.owner = owner;
        slot.last_used = ++slots_->clock;
        return hit.slot;
    }
    uint32_t best = kInvalidReuseSlot;
    uint64_t best_used = 0;
    for (uint32_t i = 0; i < slots.size(); ++i) {
        if (slots[i].reserved) continue;
        if (best == kInvalidReuseSlot || slots[i].last_used < best_used) {
            best = i;
            best_used = slots[i].last_used;
        }
    }
    if (best == kInvalidReuseSlot) return kInvalidReuseSlot;
    slots[best].reserved = true;
    slots[best].owner = owner;
    slots[best].last_used = ++slots_->clock;
    return best;
}

void PrefixCache::release_reuse_slot(uint64_t owner) noexcept {
    if (!slots_) return;
    for (ReuseSlot& slot : slots_->slots) {
        if (slot.reserved && slot.owner == owner) {
            slot.reserved = false;
            slot.owner = 0;
        }
    }
}

Status PrefixCache::save_slot_boundary(uint64_t owner,
                                       const PagedSequenceState& seq,
                                       const std::vector<uint32_t>& tokens,
                                       uint32_t input_len,
                                       hipStream_t stream,
                                       const SpecRingRef* ring) {
    if (!slots_) return Status::make_ok();
    std::vector<ReuseSlot>& slots = slots_->slots;
    uint32_t index = kInvalidReuseSlot;
    for (uint32_t i = 0; i < slots.size(); ++i) {
        if (slots[i].reserved && slots[i].owner == owner) {
            index = i;
            break;
        }
    }
    if (index == kInvalidReuseSlot) return Status::make_ok();
    auto fail = [&](const Status& st) {
        slots[index].reserved = false;
        slots[index].owner = 0;
        return st;
    };
    if (!kv_ || !state_ || !aux_) {
        return fail(Status::invalid_state("prefix cache is not ready", __FILE__,
                                          __LINE__));
    }
    if (input_len != tokens.size()) {
        return fail(Status::invalid_argument("save position must equal token count",
                                             __FILE__, __LINE__));
    }
    if ((input_len / page_tokens_) * page_tokens_ != seq.position) {
        return fail(Status::invalid_argument(
            "slot save requires a page-aligned sequence position", __FILE__,
            __LINE__));
    }
    PrefixSequenceSetAdapter seqs(seq, tp_hook_);
    if (!seqs.valid() || seqs.rank_count() != state_->rank_count()) {
        return fail(Status::invalid_state("prefix cache rank sequence missing",
                                          __FILE__, __LINE__));
    }
    if (seqs.has_unprotected_sink_page(seq.position)) return fail(Status::make_ok());
    auto checkpoint = acquire_state_slot(stream);
    if (!checkpoint.ok()) return fail(checkpoint.status());
    const uint32_t check_slot = checkpoint.value();
    Status st = state_->save_active(check_slot, seqs, seq.position, stream);
    if (st.ok() && ring != nullptr && ring->valid()) {
        (void)state_->save_ring(check_slot, *ring, input_len, stream);
    }
    if (!st.ok()) {
        state_->release_checkpoint_slot(check_slot);
        return fail(st);
    }
    const uint64_t payload = aux_->next++;
    auto saved = kv_->save(seqs, tokens, input_len, payload, stream);
    if (!saved.ok()) {
        state_->release_checkpoint_slot(check_slot);
        if (saved.status().code() == Status::Code::out_of_range) {
            ++stats_.skipped_too_short;
            return fail(Status::make_ok());
        }
        return fail(saved.status());
    }
    aux_->slots.emplace(payload, AuxSlot{check_slot, index});
    ReuseSlot& slot = slots[index];
    const uint64_t old_entry = slot.entry_id;
    slot.entry_id = saved.value();
    slot.payload = payload;
    slot.last_used = ++slots_->clock;
    slot.reserved = false;
    slot.owner = 0;
    if (old_entry != 0u && old_entry != saved.value()) {
        (void)kv_->erase(old_entry);
    }
    if (kv_tier_ != nullptr) {
        const Status tier_st = offload_to_tier(seq, tokens, input_len, check_slot, stream);
        if (!tier_st.ok()) return tier_st;
    }
    ++stats_.saves;
    ++stats_.input_boundary_saves;
    return Status::make_ok();
}

Status PrefixCache::save_input_boundary(
    const PagedSequenceState& seq,
    const std::vector<uint32_t>& tokens,
    uint32_t input_len,
    hipStream_t stream,
    const SpecRingRef* ring) {
    if (!kv_ || !state_ || !aux_) {
        return Status::invalid_state("prefix cache is not ready", __FILE__, __LINE__);
    }
    if (input_len != tokens.size()) {
        return Status::invalid_argument("save position must equal token count",
                                        __FILE__, __LINE__);
    }
    if ((input_len / page_tokens_) * page_tokens_ != seq.position) {
        return Status::invalid_argument(
            "save_input_boundary requires a page-aligned sequence position",
            __FILE__, __LINE__);
    }
    PrefixSequenceSetAdapter seqs(seq, tp_hook_);
    if (!seqs.valid() || seqs.rank_count() != state_->rank_count()) {
        return Status::invalid_state("prefix cache rank sequence missing", __FILE__,
                                     __LINE__);
    }
    if (seqs.has_unprotected_sink_page(seq.position)) return Status::make_ok();
    auto checkpoint = acquire_state_slot(stream);
    if (!checkpoint.ok()) return checkpoint.status();
    const uint32_t check_slot = checkpoint.value();
    Status st = state_->save_active(check_slot, seqs, seq.position, stream);
    if (st.ok() && ring != nullptr && ring->valid()) {
        (void)state_->save_ring(check_slot, *ring, input_len, stream);
    }
    if (!st.ok()) {
        state_->release_checkpoint_slot(check_slot);
        return st;
    }
    const uint64_t payload = aux_->next++;
    auto saved = kv_->save(seqs, tokens, input_len, payload, stream);
    if (!saved.ok()) {
        state_->release_checkpoint_slot(check_slot);
        if (saved.status().code() == Status::Code::out_of_range) {
            ++stats_.skipped_too_short;
            return Status::make_ok();
        }
        return saved.status();
    }
    aux_->slots.emplace(payload, AuxSlot{check_slot});
    if (kv_tier_ != nullptr) {
        const Status tier_st = offload_to_tier(seq, tokens, input_len, check_slot, stream);
        if (!tier_st.ok()) return tier_st;
    }
    ++stats_.input_boundary_saves;
    ++stats_.saves;
    return Status::make_ok();
}

uint32_t PrefixCache::capture_slots() const noexcept {
    return state_ != nullptr ? state_->capture_slots() : 0u;
}

Status PrefixCache::capture_pools(
    uint32_t rank,
    GdnStatePool*& gdn,
    ::shelf::state::QsaKeyStatePool*& qsa,
    ::shelf::state::PleConvStatePool*& ple) noexcept {
    if (!state_) {
        return Status::invalid_state("prefix cache is not ready", __FILE__, __LINE__);
    }
    return state_->capture_pools(rank, gdn, qsa, ple);
}

Result<CaptureId> PrefixCache::acquire_prefill_capture(const PagedSequenceState& seq) {
    if (!state_) {
        return Status::invalid_state("prefix cache is not ready", __FILE__, __LINE__);
    }
    auto slot = state_->acquire_capture_slot();
    if (!slot.ok()) return slot.status();
    uint32_t index = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < static_cast<uint32_t>(captures_.size()); ++i) {
        if (!captures_[i].active) {
            index = i;
            break;
        }
    }
    if (index == 0xFFFFFFFFu) {
        state_->release_capture_slot(slot.value());
        return Status::insufficient_memory("no free capture slots", __FILE__,
                                           __LINE__);
    }
    CaptureState& state = captures_[index];
    state.generation = (state.generation % 0xFFFFu) + 1u;
    state.active = true;
    state.seq_slot = seq.slot;
    state.seq_generation = seq.generation;
    state.state_slot = slot.value();
    state.last_boundary = 0;
    ++stats_.captures_started;
    return static_cast<CaptureId>((state.generation << 16) | index);
}

Result<uint32_t> PrefixCache::capture_slot_for(CaptureId capture,
                                               const PagedSequenceState& seq) noexcept {
    CaptureState* state = resolve_capture(capture, &seq);
    if (state == nullptr) {
        return Status::invalid_argument("capture handle mismatch", __FILE__,
                                        __LINE__);
    }
    return state->state_slot;
}

void PrefixCache::reset_capture_boundary(CaptureId capture,
                                         const PagedSequenceState& seq) noexcept {
    CaptureState* state = resolve_capture(capture, &seq);
    if (state != nullptr) {
        state->last_boundary = 0u;
    }
}

Result<CaptureId> PrefixCache::begin_capture(const PagedSequenceState& seq, hipStream_t stream) {
    auto id_res = acquire_prefill_capture(seq);
    if (!id_res.ok()) return id_res.status();
    const CaptureId id = id_res.value();
    if (seq.position != 0u && seq.position % page_tokens_ == 0u) {
        auto st = capture_boundary(id, seq, stream);
        if (!st.ok()) {
            (void)cancel_capture(id);
            return st;
        }
    }
    return id;
}

Status PrefixCache::capture_boundary(
    CaptureId capture,
    const PagedSequenceState& seq,
    hipStream_t stream) {
    CaptureState* state = resolve_capture(capture, &seq);
    if (state == nullptr) {
        return Status::invalid_argument("capture handle mismatch", __FILE__,
                                        __LINE__);
    }
    const uint32_t boundary = (seq.position / page_tokens_) * page_tokens_;
    if (boundary <= state->last_boundary) return Status::make_ok();
    if (boundary != seq.position) {
        return Status::invalid_argument("capture requires the state at the page boundary",
                                        __FILE__, __LINE__);
    }
    PrefixSequenceSetAdapter seqs(seq, tp_hook_);
    if (!seqs.valid() || seqs.rank_count() != state_->rank_count()) {
        return Status::invalid_state("prefix cache rank sequence missing", __FILE__,
                                     __LINE__);
    }
    const Status st = state_->capture_gdn(state->state_slot, seqs, stream);
    if (!st.ok()) return st;
    state->last_boundary = boundary;
    return Status::make_ok();
}

Status PrefixCache::cancel_capture(CaptureId capture) {
    CaptureState* state = resolve_capture(capture, nullptr);
    if (state == nullptr) {
        return Status::invalid_argument("invalid capture handle", __FILE__,
                                        __LINE__);
    }
    state_->release_capture_slot(state->state_slot);
    state->active = false;
    ++stats_.captures_cancelled;
    return Status::make_ok();
}

Result<bool> PrefixCache::commit_captured_checkpoint(
    CaptureState& state,
    const PagedSequenceState& seq,
    std::span<const uint32_t> saved_tokens,
    uint32_t boundary,
    hipStream_t stream,
    const SpecRingRef* ring,
    bool ignore_short_prefix) {
    if (!kv_ || !state_ || !aux_) {
        return Status::invalid_state("prefix cache is not ready", __FILE__,
                                     __LINE__);
    }
    PrefixSequenceSetAdapter seqs(seq, tp_hook_);
    if (!seqs.valid() || seqs.rank_count() != state_->rank_count()) {
        return Status::invalid_state("prefix cache rank sequence missing", __FILE__,
                                     __LINE__);
    }
    if (seq.position < boundary) {
        return Status::invalid_argument("sequence no longer covers the captured boundary",
                                        __FILE__, __LINE__);
    }
    if (seqs.has_unprotected_sink_page(boundary)) {
        if (!ignore_short_prefix) {
            state_->release_capture_slot(state.state_slot);
            state.active = false;
            ++stats_.captures_cancelled;
        }
        return false;
    }
    auto checkpoint = acquire_state_slot(stream);
    if (!checkpoint.ok()) {
        return checkpoint.status();
    }
    const uint32_t check_slot = checkpoint.value();
    Status st = state_->copy_capture(check_slot, state.state_slot, seqs, boundary, stream);
    if (st.ok() && ring != nullptr && ring->valid()) {
        (void)state_->save_ring(check_slot, *ring, boundary, stream);
    }
    if (!st.ok()) {
        state_->release_checkpoint_slot(check_slot);
        return st;
    }
    const uint64_t payload = aux_->next++;
    auto saved = kv_->save(seqs, saved_tokens, boundary, payload, stream);
    if (!saved.ok()) {
        state_->release_checkpoint_slot(check_slot);
        if (ignore_short_prefix && saved.status().code() == Status::Code::out_of_range) {
            ++stats_.skipped_too_short;
            return false;
        }
        return saved.status();
    }
    aux_->slots.emplace(payload, AuxSlot{check_slot});
    if (kv_tier_ != nullptr) {
        const Status tier_st = offload_to_tier(seq, saved_tokens, boundary, check_slot, stream);
        if (!tier_st.ok()) return tier_st;
    }
    return true;
}

Status PrefixCache::save_captured_boundary(
    CaptureId capture,
    const PagedSequenceState& seq,
    const std::vector<uint32_t>& tokens,
    uint32_t boundary,
    hipStream_t stream,
    const SpecRingRef* ring) {
    CaptureState* state = resolve_capture(capture, &seq);
    if (state == nullptr) {
        return Status::invalid_argument("capture handle mismatch", __FILE__,
                                        __LINE__);
    }
    if (boundary == 0u || boundary % page_tokens_ != 0u ||
        tokens.size() < boundary || seq.position < boundary) {
        return Status::invalid_argument("invalid captured boundary position",
                                        __FILE__, __LINE__);
    }
    const std::span<const uint32_t> saved_tokens(tokens.data(), boundary);
    auto committed = commit_captured_checkpoint(*state, seq, saved_tokens, boundary,
                                                stream, ring, true);
    if (!committed.ok()) return committed.status();
    state->last_boundary = 0u;
    if (committed.value()) {
        ++stats_.input_boundary_saves;
        ++stats_.saves;
    }
    return Status::make_ok();
}

Status PrefixCache::save_output_tail(
    CaptureId capture,
    const PagedSequenceState& seq,
    const std::vector<uint32_t>& tokens,
    uint32_t position,
    hipStream_t stream,
    const SpecRingRef* ring) {
    CaptureState* state = resolve_capture(capture, &seq);
    if (state == nullptr) {
        return Status::invalid_argument("capture handle mismatch", __FILE__,
                                        __LINE__);
    }
    if (position != tokens.size()) {
        return Status::invalid_argument("save position must equal token count",
                                        __FILE__, __LINE__);
    }
    const uint32_t boundary = position - (position % page_tokens_);
    if (state->last_boundary != boundary) {
        return Status::invalid_argument("save position does not match capture boundary",
                                        __FILE__, __LINE__);
    }
    const std::span<const uint32_t> saved_tokens(tokens.data(), boundary);
    auto committed = commit_captured_checkpoint(*state, seq, saved_tokens, boundary,
                                                stream, ring, false);
    if (!committed.ok()) return committed.status();
    if (!committed.value()) return Status::make_ok();
    state_->release_capture_slot(state->state_slot);
    state->active = false;
    ++stats_.output_tail_saves;
    ++stats_.saves;
    return Status::make_ok();
}

Status PrefixCache::offload_to_tier(
    const PagedSequenceState& seq,
    std::span<const uint32_t> tokens,
    uint32_t position,
    uint32_t check_slot,
    hipStream_t stream) {
    if (kv_tier_ == nullptr || !state_) return Status::make_ok();
    const uint32_t num_pages = position / page_tokens_;
    if (num_pages == 0u) return Status::make_ok();
    const uint32_t boundary = num_pages * page_tokens_;
    if (tokens.size() < boundary || seq.block_table.size() < num_pages ||
        seq.kv_pool() == nullptr) {
        return Status::invalid_argument("invalid sequence state for kv-tier offload",
                                        __FILE__, __LINE__);
    }
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("kv-tier offload sync", hipGetErrorString(sync_err),
                                 __FILE__, __LINE__);
    }
    const KvTierTenantScope scope{
        config_.kv_tier_tenant_id, config_.kv_tier_shared_namespace};
    const std::span<const uint32_t> tok_span(tokens.data(), boundary);
    const std::span<const PageId> page_ids(seq.block_table.data(), num_pages);
    const Status st = kv_tier_->offload_checkpoint(
        scope, tok_span, kv_tier_state_tag_, *seq.kv_pool(), page_ids, cold_codec_,
        state_->tier_slot_bytes(check_slot, boundary), state_->ring_length(check_slot),
        state_->ring_next(check_slot), stream);
    if (!st.ok()) {
        // fail-open: L3 側の障害でホット側の保存済み推論を失敗扱いにしない。
        std::fprintf(stderr, "[prefix_cache] warning: kv-tier offload failed (continuing): %s\n",
                     st.message().c_str());
        return Status::make_ok();
    }
    ++stats_.tier_offloads;
    return Status::make_ok();
}

Status PrefixCache::restore_from_tier(
    uint64_t entry_id,
    PagedSequenceState& dst,
    hipStream_t stream,
    SpecRingOut* ring) {
    if (kv_tier_ == nullptr || !state_ || !kv_) {
        return Status::invalid_state("kv-tier restore unavailable", __FILE__, __LINE__);
    }
    auto hit_it = std::find_if(
        tier_hits_.begin(), tier_hits_.end(),
        [entry_id](const TierHitRecord& rec) { return rec.entry_id == entry_id; });
    if (hit_it == tier_hits_.end()) {
        return Status::invalid_argument("kv-tier entry not found", __FILE__, __LINE__);
    }
    const TierHitRecord rec = *hit_it;
    PrefixSequenceSetAdapter seqs(dst, tp_hook_);
    if (!seqs.valid() || seqs.rank_count() != 1u) {
        return Status::invalid_state("kv-tier restore requires single-rank sequence",
                                     __FILE__, __LINE__);
    }
    if (dst.position + rec.state_position > dst.max_seq_len) {
        return Status::out_of_range("kv-tier restore exceeds sequence max_seq_len",
                                    __FILE__, __LINE__);
    }
    PagedKVPool& kv_pool = seqs.rank(0u).kv_pool();
    std::vector<PageId> dst_pages;
    dst_pages.reserve(rec.matched_pages);
    for (uint32_t i = 0u; i < rec.matched_pages; ++i) {
        auto page_res = kv_pool.allocate();
        if (!page_res.ok()) {
            (void)kv_pool.release_many(dst_pages);
            return page_res.status();
        }
        dst_pages.push_back(page_res.release());
    }
    auto checkpoint = acquire_state_slot(stream);
    if (!checkpoint.ok()) {
        (void)kv_pool.release_many(dst_pages);
        return checkpoint.status();
    }
    const uint32_t check_slot = checkpoint.value();
    const KvTierTenantScope scope{
        config_.kv_tier_tenant_id, config_.kv_tier_shared_namespace};
    uint32_t ring_len = 0u;
    uint32_t ring_next = 0u;
    Status st = kv_tier_->restore_checkpoint(
        scope, rec.tokens, rec.matched_pages, kv_tier_state_tag_, kv_pool,
        dst_pages, cold_codec_, state_->host_slot_bytes_mut(check_slot),
        ring_len, ring_next, stream);
    if (!st.ok()) {
        state_->release_checkpoint_slot(check_slot);
        (void)kv_pool.release_many(dst_pages);
        return st;
    }
    st = state_->restore_active(check_slot, seqs, rec.state_position, stream);
    if (st.ok() && ring != nullptr && ring->valid()) {
        st = state_->load_ring_from_slot(check_slot, ring_len, ring_next, ring, stream);
    }
    const hipError_t sync_err = hipStreamSynchronize(stream);
    state_->release_checkpoint_slot(check_slot);
    if (!st.ok()) {
        (void)kv_pool.release_many(dst_pages);
        return st;
    }
    if (sync_err != hipSuccess) {
        (void)kv_pool.release_many(dst_pages);
        return Status::hip_error("kv-tier state restore sync",
                                 hipGetErrorString(sync_err), __FILE__, __LINE__);
    }
    const std::size_t old_blocks = dst.block_table.size();
    std::vector<uint8_t> owned(dst_pages.size(), 1u);
    st = seqs.rank(0u).append_pages(dst_pages, owned, stream);
    if (!st.ok()) {
        if (dst.block_table.size() == old_blocks) {
            (void)kv_pool.release_many(dst_pages);
        }
        return st;
    }
    st = seqs.rank(0u).commit_prefix(rec.state_position);
    if (!st.ok()) {
        (void)seqs.rank(0u).rollback_pages(0u, stream);
        return st;
    }
    tier_hits_.erase(std::remove_if(
        tier_hits_.begin(), tier_hits_.end(),
        [entry_id](const TierHitRecord& item) { return item.entry_id == entry_id; }),
        tier_hits_.end());
    ++stats_.restores;
    ++stats_.tier_restores;
    return Status::make_ok();
}

Status PrefixCache::restore(
    uint64_t entry_id,
    PagedSequenceState& dst,
    hipStream_t stream,
    SpecRingOut* ring) {
    if (!kv_ || !state_ || !aux_) {
        return Status::invalid_state("prefix cache is not ready", __FILE__, __LINE__);
    }
    constexpr uint64_t kTierEntryBit = 1ull << 63;
    if ((entry_id & kTierEntryBit) != 0u) {
        return restore_from_tier(entry_id, dst, stream, ring);
    }
    auto payload = kv_->payload_for(entry_id);
    if (!payload.ok()) return payload.status();
    auto position = kv_->position_for(entry_id);
    if (!position.ok()) return position.status();
    const auto it = aux_->slots.find(payload.value());
    if (it == aux_->slots.end()) {
        return Status::invalid_state("prefix aux slot missing", __FILE__, __LINE__);
    }
    PrefixSequenceSetAdapter seqs(dst, tp_hook_);
    if (!seqs.valid() || seqs.rank_count() != state_->rank_count()) {
        return Status::invalid_state("prefix cache rank sequence missing", __FILE__,
                                     __LINE__);
    }
    PrefixKVHit hit;
    hit.entry_id = entry_id;
    hit.position = position.value();
    hit.payload = payload.value();
    Status st = kv_->restore_pages(hit, seqs, stream);
    if (!st.ok()) return st;
    const AuxSlot slot = it->second;
    st = state_->restore_active(slot.check_slot, seqs, hit.position, stream);
    if (st.ok()) st = state_->load_ring(slot.check_slot, ring, stream);
    if (!st.ok()) {
        for (uint32_t r = 0; r < seqs.rank_count(); ++r) {
            (void)seqs.rank(r).rollback_pages(0u, stream);
        }
        return st;
    }
    for (uint32_t r = 0; r < seqs.rank_count(); ++r) {
        st = seqs.rank(r).commit_prefix(position.value());
        if (!st.ok()) {
            for (uint32_t j = 0; j < seqs.rank_count(); ++j) {
                (void)seqs.rank(j).rollback_pages(0u, stream);
            }
            return st;
        }
    }
    ++stats_.restores;
    return Status::make_ok();
}

PrefixCacheStats PrefixCache::stats() const noexcept {
    PrefixCacheStats out = stats_;
    if (kv_) {
        const auto kv_stats = kv_->stats();
        out.lookups = kv_stats.lookups;
        out.hits = kv_stats.hits;
        out.misses = kv_stats.misses;
        out.restores = kv_stats.restores;
        out.entries_evicted = kv_stats.entries_evicted;
        out.pages_evicted = kv_stats.pages_evicted;
        out.entries = kv_stats.entries;
        out.used_pages = kv_stats.hot_pages;
        out.radix_nodes = kv_stats.radix_nodes;
        out.skipped_too_short = kv_stats.skipped_too_short;
    }
    uint32_t active = 0;
    for (const CaptureState& capture : captures_) {
        if (capture.active) ++active;
    }
    out.captures_active = active;
    return out;
}

std::size_t PrefixCache::reserved_bytes() const noexcept {
    return state_ != nullptr ? state_->host_bytes() : 0u;
}

Result<std::size_t> PrefixCache::drain_tier_l2_to_l3() {
    if (kv_tier_ == nullptr) {
        return Status::unsupported("kv-tier is not active on this PrefixCache",
                                   __FILE__, __LINE__);
    }
    return kv_tier_->drain_l2_to_l3();
}

Status PrefixCache::evict_all_hot(hipStream_t stream) {
    if (!kv_) return Status::make_ok();
    while (kv_->evict_lru().ok()) {
    }
    (void)kv_->reclaim_pages(0u, 0x7FFFFFFFu);
    tier_hits_.clear();
    if (stream != nullptr) {
        const hipError_t err = hipStreamSynchronize(stream);
        if (err != hipSuccess) {
            return Status::hip_error("evict_all_hot sync", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Result<KvTierStats> PrefixCache::kv_tier_stats() const {
    if (kv_tier_ == nullptr) {
        return Status::unsupported("kv-tier is not active on this PrefixCache",
                                   __FILE__, __LINE__);
    }
    return kv_tier_->stats();
}

}  // namespace runtime
}  // namespace shelf
