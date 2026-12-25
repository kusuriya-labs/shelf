#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/executor.h>

#include <shelf/runtime/gdn_checkpoint.h>

#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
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

struct HostRankLayout {
    std::size_t offset = 0u;
    ::shelf::state::CheckpointBundle bundle_template;
};

struct HostLayout {
    std::vector<HostRankLayout> ranks;
    bool packed = false;
    std::size_t ring = 0u;
    std::size_t ring_bytes = 0u;
    std::size_t slot_bytes = 0u;
};

class GdnStagingBuffer {
 public:
    GdnStagingBuffer() = default;
    ~GdnStagingBuffer() { (void)shutdown(); }
    GdnStagingBuffer(const GdnStagingBuffer&) = delete;
    GdnStagingBuffer& operator=(const GdnStagingBuffer&) = delete;
    GdnStagingBuffer(GdnStagingBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0u)),
          ready_(std::exchange(other.ready_, nullptr)),
          ready_recorded_(std::exchange(other.ready_recorded_, false)),
          device_(std::exchange(other.device_, -1)) {}
    GdnStagingBuffer& operator=(GdnStagingBuffer&& other) noexcept {
        if (this != &other) {
            (void)shutdown();
            ptr_ = std::exchange(other.ptr_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0u);
            ready_ = std::exchange(other.ready_, nullptr);
            ready_recorded_ = std::exchange(other.ready_recorded_, false);
            device_ = std::exchange(other.device_, -1);
        }
        return *this;
    }

    Status acquire(std::size_t required_bytes, hipStream_t stream) {
        if (required_bytes == 0u) return Status::make_ok();
        if (ptr_ != nullptr && bytes_ >= required_bytes) {
            if (ready_recorded_ && ready_ != nullptr) {
                const hipError_t wait_err = hipStreamWaitEvent(stream, ready_, 0u);
                if (wait_err != hipSuccess) {
                    return Status::hip_error("GDN staging wait", hipGetErrorString(wait_err),
                                             __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        }
        if (ptr_ != nullptr) {
            Status st = shutdown();
            if (!st.ok()) return st;
        }
        int dev = -1;
        hipError_t err = hipGetDevice(&dev);
        if (err != hipSuccess) {
            return Status::hip_error("GDN staging device", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        void* ptr = nullptr;
        err = hipMalloc(&ptr, required_bytes);
        if (err != hipSuccess || ptr == nullptr) {
            return Status::hip_error("GDN staging alloc", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        hipEvent_t ev = nullptr;
        err = hipEventCreateWithFlags(&ev, hipEventDisableTiming);
        if (err != hipSuccess) {
            (void)hipFree(ptr);
            return Status::hip_error("GDN staging event", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        ptr_ = ptr;
        bytes_ = required_bytes;
        ready_ = ev;
        ready_recorded_ = false;
        device_ = dev;
        return Status::make_ok();
    }

    Status mark_used(hipStream_t stream) noexcept {
        if (ready_ == nullptr) return Status::make_ok();
        const hipError_t err = hipEventRecord(ready_, stream);
        if (err != hipSuccess) {
            const hipError_t sync = hipStreamSynchronize(stream);
            ready_recorded_ = false;
            if (sync != hipSuccess) {
                return Status::hip_error("GDN staging sync", hipGetErrorString(sync),
                                         __FILE__, __LINE__);
            }
            return Status::hip_error("GDN staging record", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        ready_recorded_ = true;
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        if (ptr_ == nullptr && ready_ == nullptr) return Status::make_ok();
        Status first_error = Status::make_ok();
        std::optional<gpu::ScopedDevice> scope;
        if (device_ >= 0) {
            auto created = gpu::ScopedDevice::create(device_);
            if (created.ok()) {
                scope.emplace(created.release());
            } else if (first_error.ok()) {
                first_error = created.status();
            }
        }
        if (ready_ != nullptr) {
            if (ready_recorded_) {
                const hipError_t sync = hipEventSynchronize(ready_);
                if (sync != hipSuccess && first_error.ok()) {
                    first_error = Status::hip_error("GDN staging wait shutdown",
                                                    hipGetErrorString(sync), __FILE__, __LINE__);
                }
            }
            const hipError_t err = hipEventDestroy(ready_);
            ready_ = nullptr;
            ready_recorded_ = false;
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("GDN staging event destroy",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (ptr_ != nullptr) {
            const hipError_t err = hipFree(ptr_);
            ptr_ = nullptr;
            bytes_ = 0u;
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("GDN staging free",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        device_ = -1;
        return first_error;
    }

    void* data() const noexcept { return ptr_; }

 private:
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0u;
    hipEvent_t ready_ = nullptr;
    bool ready_recorded_ = false;
    int device_ = -1;
};

struct PrefixRank {
    ::shelf::state::StatePoolSet owned_active;
    ::shelf::state::StatePoolSet* borrowed_active = nullptr;
    ::shelf::state::StatePoolSet capture;
    GdnStagingBuffer gdn_staging;
    hipStream_t stream = nullptr;
    int device = -1;

    ::shelf::state::StatePoolSet& active_pools() noexcept {
        return borrowed_active != nullptr ? *borrowed_active : owned_active;
    }

    const ::shelf::state::StatePoolSet& active_pools() const noexcept {
        return borrowed_active != nullptr ? *borrowed_active : owned_active;
    }
};

HostLayout make_host_layout(const std::vector<PrefixRank>& ranks,
                            std::size_t ring_bytes, bool packed) {
    HostLayout layout;
    layout.ranks.resize(ranks.size());
    std::size_t offset = 0u;
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        layout.ranks[r].offset = offset;
        layout.ranks[r].bundle_template = ranks[r].active_pools().make_checkpoint_layout(nullptr);
        auto& bundle = layout.ranks[r].bundle_template;
        if (packed) {
            bundle.total_bytes = 0;
            for (auto& entry : bundle.entries) {
                entry.offset = bundle.total_bytes;
                if (entry.state_id == state::kStateIdGdn) {
                    const auto* pool = ranks[r].active_pools().find(entry.state_id);
                    const auto& view = *static_cast<const state::GdnStatePoolDeviceView*>(pool->device_view_ptr());
                    entry.bytes = align_host(view.conv_slot_stride * sizeof(bf16_t)) +
                                  align_host(gdn_checkpoint_packed_bytes(view));
                    layout.packed = true;
                }
                bundle.total_bytes += align_host(entry.bytes);
            }
        }
        offset += align_host(bundle.total_bytes);
    }
    layout.ring = offset;
    offset += align_host(ring_bytes);
    layout.ring_bytes = ring_bytes;
    layout.slot_bytes = offset;
    return layout;
}

Result<PrefixRank> make_rank(gpu::GpuArena& arena,
                             ::shelf::state::StatePoolSet* provided_pools,
                             GdnStatePool* active_gdn,
                             ::shelf::state::QsaKeyStatePool* qsa,
                             ::shelf::state::PleConvStatePool* ple,
                             uint32_t capture_slots, hipStream_t stream,
                             int device) {
    PrefixRank rank;
    rank.stream = stream;
    rank.device = device;
    if (provided_pools != nullptr && !provided_pools->empty()) {
        rank.borrowed_active = provided_pools;
    } else {
        if (active_gdn != nullptr) {
            Status st = rank.owned_active.add_pool(::shelf::state::wrap_gdn_state_pool(*active_gdn));
            if (!st.ok()) return st;
        }
        if (qsa != nullptr) {
            Status st = rank.owned_active.add_pool(::shelf::state::wrap_qsa_state_pool(*qsa));
            if (!st.ok()) return st;
        }
        if (ple != nullptr) {
            Status st = rank.owned_active.add_pool(::shelf::state::wrap_ple_conv_state_pool(*ple));
            if (!st.ok()) return st;
        }
    }
    if (const auto* qp = rank.active_pools().find(::shelf::state::kStateIdQsaKey)) {
        const auto* qsa_pool =
            static_cast<const ::shelf::state::QsaKeyStatePool*>(qp->raw_pool_ptr());
        const auto* gp = rank.active_pools().find(::shelf::state::kStateIdGdn);
        const auto* gdn_pool = gp != nullptr
            ? static_cast<const GdnStatePool*>(gp->raw_pool_ptr())
            : nullptr;
        if (qsa_pool != nullptr &&
            (qsa_pool->device_view().pooled_base == nullptr ||
             (::shelf::state::qsa_index_has_scale(qsa_pool->device_view().index_dtype) &&
              qsa_pool->device_view().pooled_scales_base == nullptr) ||
             (gdn_pool != nullptr && qsa_pool->max_sequences() < gdn_pool->max_sequences()))) {
            return Status::invalid_argument("QSA keys required for all active slots", __FILE__, __LINE__);
        }
    }
    if (capture_slots != 0u) {
        auto cloned = rank.active_pools().create_capture_clone_set(arena, capture_slots);
        if (!cloned.ok()) return cloned.status();
        rank.capture = cloned.release();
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

}

class PrefixSequenceAdapter final : public PrefixSequence {
 public:
    explicit PrefixSequenceAdapter(PagedSequenceState& state, int device = -1,
                                   hipStream_t rank_stream = nullptr)
        : state_(state), device_(device), rank_stream_(rank_stream) {}

    PagedKVPool& kv_pool() override { return *state_.kv_pool(); }
    uint32_t position() const override { return state_.position; }
    std::span<const PageId> block_table() const override {
        return std::span<const PageId>(state_.block_table.data(),
                                       state_.block_table.size());
    }
    Status append_pages(std::span<const PageId> pages,
                        std::span<const uint8_t> owned,
                        hipStream_t stream) override {
        std::optional<gpu::ScopedDevice> scope;
        hipStream_t use = stream;
        if (device_ >= 0) {
            auto created = gpu::ScopedDevice::create(device_);
            if (!created.ok()) return created.status();
            scope.emplace(created.release());
            if (rank_stream_ != nullptr) use = rank_stream_;
        }
        return state_.append_pages(pages, owned, use);
    }
    Status commit_prefix(uint32_t tokens) override {
        return commit_sequence_append(state_, state_.request_handle(), tokens);
    }
    Status rollback_pages(uint32_t page_count, hipStream_t stream) override {
        std::optional<gpu::ScopedDevice> scope;
        hipStream_t use = stream;
        if (device_ >= 0) {
            auto created = gpu::ScopedDevice::create(device_);
            if (!created.ok()) return created.status();
            scope.emplace(created.release());
            if (rank_stream_ != nullptr) use = rank_stream_;
        }
        return rollback_sequence_append(state_, page_count, use);
    }

 private:
    PagedSequenceState& state_;
    int device_ = -1;
    hipStream_t rank_stream_ = nullptr;
};

class PrefixSequenceSetAdapter final : public PrefixSequenceSet {
 public:
    PrefixSequenceSetAdapter(const PagedSequenceState& source, TpBatchHook* hook,
                             std::span<const std::pair<int, hipStream_t>> rank_targets = {}) {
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
            const int dev = r < rank_targets.size() ? rank_targets[r].first : -1;
            const hipStream_t rstream = r < rank_targets.size() ? rank_targets[r].second : nullptr;
            ranks_.push_back(seq);
            wrappers_.push_back(std::make_unique<PrefixSequenceAdapter>(*seq, dev, rstream));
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
        const PrefixStateBindings& bindings,
        const std::vector<PrefixCacheRankContext>& extra_ranks,
        const PrefixCacheConfig& config,
        CheckpointAutoPlan& resolved_plan_out) {
        constexpr std::string_view format = "fp32";
        auto state = std::unique_ptr<FamilyPrefixState>(new FamilyPrefixState());
        state->capture_slots_ = config.capture_slots;
        state->ranks_.reserve(1u + extra_ranks.size());
        {
            auto rank = make_rank(arena, bindings.state_pools, bindings.gdn, bindings.qsa,
                                  bindings.ple, config.capture_slots, nullptr, -1);
            if (!rank.ok()) return rank.status();
            state->ranks_.push_back(rank.release());
        }
        for (const PrefixCacheRankContext& ctx : extra_ranks) {
            if ((ctx.state_pools == nullptr && ctx.active_state == nullptr) ||
                ctx.arena == nullptr || ctx.stream == nullptr) {
                return Status::invalid_argument(
                    "prefix cache rank context is incomplete", __FILE__, __LINE__);
            }
            auto scope = shelf::gpu::ScopedDevice::create(ctx.device);
            if (!scope.ok()) return scope.status();
            auto rank = make_rank(*ctx.arena, ctx.state_pools, ctx.active_state, ctx.active_qsa,
                                  ctx.active_ple_conv, config.capture_slots,
                                  ctx.stream, ctx.device);
            if (!rank.ok()) return rank.status();
            state->ranks_.push_back(rank.release());
        }
        state->exact_layout_ = make_host_layout(state->ranks_, config.spec_ring_bytes, false);
        state->layout_ = format == "int8"
            ? make_host_layout(state->ranks_, config.spec_ring_bytes, true) : state->exact_layout_;
        if (config.shared_kv_tier || !config.kv_tier_dir.empty()) {
            const auto bytes = bindings.kv->sink_plane_bytes();
            if (bytes > (SIZE_MAX - std::max(state->layout_.slot_bytes, state->exact_layout_.slot_bytes)) / 2u)
                return Status::overflow("kv-tier sink size", __FILE__, __LINE__);
            state->layout_.slot_bytes += 2u * bytes;
            state->exact_layout_.slot_bytes += 2u * bytes;
        }
        if (state->layout_.slot_bytes == 0u &&
            (config.shared_kv_tier || !config.kv_tier_dir.empty())) {
            state->layout_.slot_bytes = 1u;
            state->exact_layout_.slot_bytes = 1u;
        }
        CheckpointAutoRequest plan_req;
        plan_req.policy = config.policy;
        plan_req.requested_checkpoints = config.checkpoints;
        plan_req.max_concurrent_requests =
            config.auto_max_concurrent_requests != 0u ? config.auto_max_concurrent_requests : 1u;
        plan_req.max_seq_len = config.auto_max_seq_len;
        plan_req.save_interval = config.save_interval;
        plan_req.slot_bytes = state->layout_.slot_bytes;
        plan_req.available_host_ram_bytes = config.auto_available_host_ram_bytes;
        resolved_plan_out = resolve_prefix_cache_checkpoints(plan_req);
        const uint32_t checkpoints = resolved_plan_out.checkpoints;
        if (checkpoints == 0u ||
            state->layout_.slot_bytes > std::numeric_limits<std::size_t>::max() / checkpoints) {
            return Status::insufficient_memory("prefix checkpoint exceeds host memory budget",
                                               __FILE__, __LINE__);
        }
        state->checkpoints_ = checkpoints;
        const Status allocate_st =
            state->host_.allocate(state->layout_.slot_bytes * checkpoints);
        if (!allocate_st.ok()) return allocate_st;
        state->ring_length_.assign(checkpoints, 0u);
        state->ring_next_.assign(checkpoints, 0u);
        state->ring_saved_.assign(checkpoints, 0u);
        for (uint32_t i = config.capture_slots; i-- > 0;) {
            state->capture_free_.push_back(i);
        }
        for (uint32_t i = checkpoints; i-- > 0;) {
            state->check_free_.push_back(i);
        }
        return state;
    }

    Status shutdown() noexcept {
        Status first_error = Status::make_ok();
        for (auto& rank : ranks_) {
            const Status st = rank.gdn_staging.shutdown();
            if (!st.ok() && first_error.ok()) first_error = st;
        }
        const Status host_st = host_.shutdown();
        if (!host_st.ok() && first_error.ok()) first_error = host_st;
        ranks_.clear();
        return first_error;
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

    Status synchronize_ranks(hipStream_t stream) {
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
            if (use != nullptr) {
                const hipError_t err = hipStreamSynchronize(use);
                if (err != hipSuccess) {
                    return Status::hip_error("prefix checkpoint reuse sync",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
            }
        }
        return Status::make_ok();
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
            if (rank.active_pools().empty()) continue;
            if (rank.capture.empty()) {
                return Status::invalid_state("prefix capture pool missing", __FILE__, __LINE__);
            }
            Status st = rank.capture.copy_all_slots(
                capture_slot, rank.active_pools(), seqs.state_slot(r), use);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    }

    Status save_active(uint32_t check_slot, const PrefixSequenceSetAdapter& seqs,
                       uint32_t boundary, hipStream_t stream) {
        return transfer(seqs, boundary, stream, layout_, host_slot(check_slot), hipMemcpyDeviceToHost);
    }

    Status copy_capture(uint32_t check_slot, uint32_t capture_slot,
                        const PrefixSequenceSetAdapter& seqs, uint32_t boundary, hipStream_t stream) {
        return transfer(seqs, boundary, stream, layout_, host_slot(check_slot), hipMemcpyDeviceToHost, capture_slot);
    }

    Status restore_active(uint32_t check_slot, const PrefixSequenceSetAdapter& seqs,
                          uint32_t boundary, hipStream_t stream, std::byte* exact = nullptr) {
        std::byte* slot_ptr = host_slot(check_slot);
        if (check_slot >= checkpoints_) {
            return Status::invalid_argument("prefix checkpoint slot out of range",
                                            __FILE__, __LINE__);
        }
        if (exact && layout_.ring_bytes)
            std::memcpy(slot_ptr + layout_.ring, exact + exact_layout_.ring, layout_.ring_bytes);
        return transfer(seqs, boundary, stream, exact ? exact_layout_ : layout_,
                        exact ? exact : slot_ptr, hipMemcpyHostToDevice);
    }

    Status transfer(const PrefixSequenceSetAdapter& seqs, uint32_t boundary, hipStream_t stream,
                    const HostLayout& layout, std::byte* base, hipMemcpyKind direction,
                    std::optional<uint32_t> capture_slot = {}) {
        if (layout.slot_bytes == 0u) return Status::make_ok();
        if (!base) return Status::invalid_argument("invalid prefix checkpoint", __FILE__, __LINE__);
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
            if (rank.active_pools().empty()) continue;
            if (capture_slot && rank.capture.empty()) {
                return Status::invalid_state("prefix capture pool missing", __FILE__, __LINE__);
            }
            const uint32_t active_slot = seqs.state_slot(r);
            const uint32_t slot = capture_slot.value_or(active_slot);
            auto& pools = capture_slot ? rank.capture : rank.active_pools();
            const auto& shard = layout.ranks[r];
            for (const auto& entry : shard.bundle_template.entries) {
                auto* pool = pools.find(entry.state_id);
                if (!pool) return Status::invalid_state("prefix checkpoint pool missing", __FILE__, __LINE__);
                auto* slice = base + shard.offset + entry.offset;
                Status st = Status::make_ok();
                if (layout.packed && entry.state_id == state::kStateIdGdn) {
                    const auto& view = *static_cast<const state::GdnStatePoolDeviceView*>(pool->device_view_ptr());
                    const auto packed_bytes = gdn_checkpoint_packed_bytes(view);
                    st = rank.gdn_staging.acquire(packed_bytes, use);
                    if (st.ok()) {
                        st = transfer_gdn_checkpoint(view, slot, slice, direction, use, rank.gdn_staging.data());
                        const Status mark_st = rank.gdn_staging.mark_used(use);
                        if (st.ok() && !mark_st.ok()) st = mark_st;
                    }
                } else if (direction == hipMemcpyDeviceToHost) {
                    st = pool->capture_checkpoint_at_boundary(slot, rank.active_pools().find(entry.state_id),
                                                              active_slot, boundary, slice, use);
                } else {
                    st = pool->restore_checkpoint_at_boundary(slot, boundary, slice, use);
                }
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
            ::shelf::state::CheckpointBundle bundle = layout_.ranks[r].bundle_template;
            bundle.base = ptr + layout_.ranks[r].offset;
            ranks_[r].active_pools().normalize_checkpoints_for_tier(boundary, bundle);
        }
        return std::span<const std::byte>(ptr, layout_.slot_bytes);
    }

    std::span<std::byte> host_slot_bytes_mut(uint32_t slot) noexcept {
        std::byte* ptr = host_slot(slot);
        if (ptr == nullptr) return {};
        return std::span<std::byte>(ptr, layout_.slot_bytes);
    }

    KvTierStateFormat tier_format() const noexcept {
        return layout_.packed ? KvTierStateFormat::GdnInt8 : KvTierStateFormat::Fp32;
    }
    std::size_t exact_slot_bytes() const noexcept { return exact_layout_.slot_bytes; }

    uint32_t capture_slots() const noexcept { return capture_slots_; }

    std::size_t rank_count() const noexcept { return ranks_.size(); }

    std::vector<std::pair<int, hipStream_t>> rank_targets() const {
        std::vector<std::pair<int, hipStream_t>> out;
        out.reserve(ranks_.size());
        for (const PrefixRank& r : ranks_) out.emplace_back(r.device, r.stream);
        return out;
    }

    ::shelf::state::StatePoolSet* capture_state_pools(uint32_t rank) noexcept {
        if (rank >= ranks_.size()) return nullptr;
        return &ranks_[rank].capture;
    }

    Status capture_pools(uint32_t rank, GdnStatePool*& gdn,
                         ::shelf::state::QsaKeyStatePool*& qsa,
                         ::shelf::state::PleConvStatePool*& ple) noexcept {
        if (rank >= ranks_.size()) {
            return Status::out_of_range("prefix rank index out of range", __FILE__,
                                        __LINE__);
        }
        PrefixRank& r = ranks_[rank];
        auto* gp = r.capture.find(::shelf::state::kStateIdGdn);
        auto* qp = r.capture.find(::shelf::state::kStateIdQsaKey);
        auto* pp = r.capture.find(::shelf::state::kStateIdPleConv);
        gdn = gp != nullptr ? static_cast<GdnStatePool*>(gp->raw_pool_ptr()) : nullptr;
        qsa = qp != nullptr ? static_cast<::shelf::state::QsaKeyStatePool*>(qp->raw_pool_ptr()) : nullptr;
        ple = pp != nullptr ? static_cast<::shelf::state::PleConvStatePool*>(pp->raw_pool_ptr()) : nullptr;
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
    HostLayout exact_layout_;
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
    if (!executor.state_pools.empty()) {
        bindings.state_pools = const_cast<::shelf::state::StatePoolSet*>(&executor.state_pools);
    }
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
    PrefixCacheConfig resolved_config = config;
    if (config.checkpoints > inference::prefix::kMaxPrefixCheckpoints ||
        config.slot_count >= inference::prefix::kMaxPrefixCheckpoints) {
        return Status::invalid_argument("prefix checkpoint count out of range", __FILE__, __LINE__);
    }
    uint32_t reuse_slots = 0u;
    if (resolved_config.strategy == PrefixCacheStrategy::Slot) {
        resolved_config.policy = PrefixCachePolicy::KeepAll;
        if (resolved_config.slot_count != 0u) {
            reuse_slots = resolved_config.slot_count;
            if (resolved_config.checkpoints == 0u) {
                resolved_config.checkpoints = reuse_slots + 1u;
            }
        } else if (resolved_config.checkpoints >= 2u) {
            reuse_slots = resolved_config.checkpoints - 1u;
        }
        if (reuse_slots == 0u || reuse_slots + 1u > resolved_config.checkpoints) {
            return Status::invalid_argument(
                "slot strategy needs slot_count + 1 checkpoints", __FILE__,
                __LINE__);
        }
    }
    CheckpointAutoPlan resolved_plan;
    auto state = FamilyPrefixState::create(
        arena, bindings, extra_ranks, resolved_config, resolved_plan);
    if (!state.ok()) return state.status();
    resolved_config.checkpoints = resolved_plan.checkpoints;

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
    kv_config.min_prefix_tokens = resolved_config.min_prefix_tokens;
    kv_config.entry_capacity = resolved_plan.checkpoints;
    kv_config.policy = resolved_config.policy;
    kv_config.save_interval = resolved_config.save_interval;
    auto kv = PrefixKVStore::create(arena, active_kv_pool, extra_kv, kv_config);
    if (!kv.ok()) return kv.status();

    PrefixCache cache;
    cache.config_ = resolved_config;
    cache.resolved_plan_ = resolved_plan;
    cache.page_tokens_ = active_kv_pool.page_tokens();
    cache.state_ = state.release();
    cache.kv_ = std::make_unique<PrefixKVStore>(kv.release());
    cache.aux_ = std::make_shared<AuxTable>();
    cache.captures_.resize(resolved_config.capture_slots);
    const double slot_mib = static_cast<double>(resolved_plan.slot_bytes) / (1024.0 * 1024.0);
    const double host_gib = static_cast<double>(cache.state_->host_bytes()) /
        (1024.0 * 1024.0 * 1024.0);
    std::fprintf(
        stderr,
        "[prefix_cache] strategy=%s policy=%s checkpoints=%u (%s, want=%u, held_per_seq=%u, "
        "slot=%.1f MiB, host_ram=%.2f GiB, bound=%s) save_interval=%u\n",
        resolved_config.strategy == PrefixCacheStrategy::Slot ? "slot" : "radix",
        prefix_cache_policy_name(kv_config.policy),
        resolved_plan.checkpoints,
        resolved_plan.is_auto ? "auto" : "explicit",
        resolved_plan.want,
        resolved_plan.held_per_seq,
        slot_mib,
        host_gib,
        checkpoint_auto_bound_name(resolved_plan.bound),
        resolved_config.save_interval);
    std::fflush(stderr);
    if (config.shared_kv_tier != nullptr || !config.kv_tier_dir.empty()) {
        if (!extra_ranks.empty()) {
            return Status::unsupported(
                "kv-tier offload only supports single-rank PrefixCache",
                __FILE__, __LINE__);
        }
        cache.exact_tier_tag_ = compute_kv_tier_state_tag(
            active_kv_pool, cache.state_->exact_slot_bytes(), &bindings, config.spec_ring_bytes);
        cache.kv_tier_state_tag_ = cache.exact_tier_tag_;
        auto ns = kv_tier_model_namespace(config.kv_tier_shared_namespace, cache.kv_tier_state_tag_,
                                          bindings.execution_tag, config.model_dir,
                                          std::string{}, config.draft_model_dir);
        if (!ns.ok()) return ns.status();
        cache.exact_tier_namespace_ = ns.value();
        if (cache.state_->tier_format() == KvTierStateFormat::GdnInt8) {
            cache.kv_tier_state_tag_ ^= 0x47444e494e543802ull;
            ns = kv_tier_model_namespace(config.kv_tier_shared_namespace, cache.kv_tier_state_tag_,
                                         bindings.execution_tag, config.model_dir,
                                         std::string{}, config.draft_model_dir);
            if (!ns.ok()) return ns.status();
        }
        cache.config_.kv_tier_shared_namespace = ns.value();
        auto codec_res = state::ColdPageCodec::create(
            256u, state::ColdPageCodec::SinkStorage::Separate);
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

Result<uint32_t> PrefixCache::acquire_state_slot(hipStream_t stream) {
    auto checkpoint = state_->acquire_checkpoint_slot();
    if (checkpoint.ok()) return checkpoint;
    const Status sync_st = state_->synchronize_ranks(stream);
    if (!sync_st.ok()) return sync_st;
    auto evicted = kv_->evict_lru();
    if (!evicted.ok()) return checkpoint;
    return state_->acquire_checkpoint_slot();
}

Result<uint32_t> PrefixCache::acquire_state_slot_for_save(
    std::span<const uint32_t> tokens,
    uint32_t position,
    hipStream_t stream) {
    auto checkpoint = state_->acquire_checkpoint_slot();
    if (checkpoint.ok()) return checkpoint;
    const Status sync_st = state_->synchronize_ranks(stream);
    if (!sync_st.ok()) return sync_st;
    auto evicted = kv_->evict_for_save(tokens, position);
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
    const std::size_t max_aligned_tokens =
        (std::min<std::size_t>(tokens.size(), max_position) / page_tokens_) * page_tokens_;
    if (kv_tier_ != nullptr && max_aligned_tokens >= page_tokens_ &&
        (!out.hit() || out.state_position < max_aligned_tokens)) {
        const KvTierTenantScope scope{
            config_.kv_tier_tenant_id, config_.kv_tier_shared_namespace};
        std::vector<std::array<uint8_t, 32>> tier_keys;
        auto tier_res = kv_tier_->lookup_prefix(
            scope, tokens, kv_tier_state_tag_, max_position, &tier_keys);
        bool exact = false;
        if (state_->tier_format() == KvTierStateFormat::GdnInt8 &&
            (!tier_res.ok() || !tier_res.value().has_state_hit)) {
            std::vector<std::array<uint8_t, 32>> legacy_keys;
            auto legacy = kv_tier_->lookup_prefix({scope.tenant_id, exact_tier_namespace_},
                                                  tokens, exact_tier_tag_, max_position,
                                                  &legacy_keys);
            if (legacy.ok() && legacy.value().has_state_hit) {
                tier_res = std::move(legacy);
                tier_keys = std::move(legacy_keys);
                exact = true;
            }
        }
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
                rec.exact = exact;
                rec.tokens.assign(tokens.begin(), tokens.begin() + tier_pos);
                rec.chunk_keys = std::move(tier_keys);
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
    auto checkpoint = acquire_state_slot_for_save(tokens, input_len, stream);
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

::shelf::state::StatePoolSet* PrefixCache::capture_state_pools(uint32_t rank) noexcept {
    return state_ != nullptr ? state_->capture_state_pools(rank) : nullptr;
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
    auto checkpoint = acquire_state_slot_for_save(saved_tokens, boundary, stream);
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
    const std::span<const PageId> page_ids(seq.block_table.data(), num_pages);
    const auto sink_bytes = seq.kv_pool()->sink_plane_bytes();
    if (sink_bytes) {
        auto tail = state_->host_slot_bytes_mut(check_slot).last(2u * sink_bytes);
        auto* k = reinterpret_cast<uint8_t*>(tail.data());
        const Status saved = seq.kv_pool()->save_sink(
            page_ids, {k, sink_bytes}, {k + sink_bytes, sink_bytes}, stream);
        if (!saved.ok()) return saved;
    }
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("kv-tier offload sync", hipGetErrorString(sync_err),
                                 __FILE__, __LINE__);
    }
    const KvTierTenantScope scope{
        config_.kv_tier_tenant_id, config_.kv_tier_shared_namespace};
    const std::span<const uint32_t> tok_span(tokens.data(), boundary);
    const Status st = kv_tier_->offload_checkpoint(
        scope, tok_span, kv_tier_state_tag_, *seq.kv_pool(), page_ids, cold_codec_,
        state_->tier_slot_bytes(check_slot, boundary), state_->ring_length(check_slot),
        state_->ring_next(check_slot), stream, state_->tier_format());
    if (!st.ok()) {
        // fail-open: L3 側の障害でホット側の保存済み推論を失敗扱いにしない。
        std::fprintf(stderr, "[prefix_cache] warning: kv-tier offload failed (continuing): %s\n",
                     st.message().c_str());
        return Status::make_ok();
    }
    ++stats_.tier_offloads;
    return Status::make_ok();
}

Result<bool> PrefixCache::restore_from_tier(
    uint64_t entry_id,
    PagedSequenceState& dst,
    hipStream_t stream,
    SpecRingOut* ring,
    uint8_t* source_tier) {
    if (kv_tier_ == nullptr || !state_ || !kv_) {
        return Status::invalid_state("kv-tier restore unavailable", __FILE__, __LINE__);
    }
    auto hit_it = std::find_if(
        tier_hits_.begin(), tier_hits_.end(),
        [entry_id](const TierHitRecord& rec) { return rec.entry_id == entry_id; });
    if (hit_it == tier_hits_.end()) {
        return Status::invalid_argument("kv-tier entry not found", __FILE__, __LINE__);
    }
    const TierHitRecord rec = std::move(*hit_it);
    tier_hits_.erase(hit_it);
    const auto rank_targets = state_->rank_targets();
    PrefixSequenceSetAdapter seqs(dst, tp_hook_, rank_targets);
    if (!seqs.valid() || seqs.rank_count() != 1u) {
        return Status::invalid_state("kv-tier restore requires single-rank sequence",
                                     __FILE__, __LINE__);
    }
    if (dst.position + rec.state_position > dst.max_seq_len) {
        return Status::out_of_range("kv-tier restore exceeds sequence max_seq_len",
                                    __FILE__, __LINE__);
    }
    PagedKVPool& kv_pool = seqs.rank(0u).kv_pool();
    if (rec.matched_pages > kv_pool.num_free_pages()) {
        if (source_tier) *source_tier = 0u;
        return false;
    }
    std::vector<PageId> dst_pages;
    dst_pages.reserve(rec.matched_pages);
    if (kv_pool.is_tiered()) {
        const uint32_t vram_pages = kv_pool.vram_num_pages();
        const uint32_t sink_pages = std::min<uint32_t>(
            static_cast<uint32_t>((static_cast<uint64_t>(kv_pool.vram_sink_tokens()) + page_tokens_ - 1u) / page_tokens_),
            vram_pages / 4u);
        const uint32_t headroom = std::min<uint32_t>(512u, vram_pages / 8u);
        const uint32_t vram_budget = vram_pages > headroom ? vram_pages - headroom : vram_pages;
        const uint32_t want_vram = std::min<uint32_t>(rec.matched_pages, vram_budget);
        if (kv_pool.num_vram_free_pages() < want_vram) {
            auto demoted = kv_pool.demote_cached_vram_pages(
                want_vram - kv_pool.num_vram_free_pages(), stream);
            if (!demoted.ok()) return demoted.status();
        }
        const uint32_t vram_avail = kv_pool.num_vram_free_pages();
        const uint32_t keep_sink = std::min<uint32_t>(sink_pages, std::min<uint32_t>(rec.matched_pages, vram_avail));
        const uint32_t rem_vram = std::min<uint32_t>(
            vram_avail > keep_sink ? vram_avail - keep_sink : 0u,
            vram_budget > keep_sink ? vram_budget - keep_sink : 0u);
        const uint32_t keep_tail = std::min<uint32_t>(rec.matched_pages - keep_sink, rem_vram);
        const uint32_t middle_end = rec.matched_pages - keep_tail;
        for (uint32_t i = 0u; i < rec.matched_pages; ++i) {
            const bool prefer_host = (i >= keep_sink && i < middle_end);
            auto page_res = prefer_host ? kv_pool.allocate_host() : kv_pool.allocate();
            if (!page_res.ok() && prefer_host) {
                page_res = kv_pool.allocate();
            }
            if (!page_res.ok()) {
                (void)kv_pool.release_many(dst_pages);
                return page_res.status();
            }
            dst_pages.push_back(page_res.release());
        }
    } else {
        for (uint32_t i = 0u; i < rec.matched_pages; ++i) {
            auto page_res = kv_pool.allocate();
            if (!page_res.ok()) {
                (void)kv_pool.release_many(dst_pages);
                return page_res.status();
            }
            dst_pages.push_back(page_res.release());
        }
    }
    auto checkpoint = acquire_state_slot(stream);
    if (!checkpoint.ok()) {
        (void)kv_pool.release_many(dst_pages);
        return checkpoint.status();
    }
    const uint32_t check_slot = checkpoint.value();
    const KvTierTenantScope scope{config_.kv_tier_tenant_id,
        rec.exact ? exact_tier_namespace_ : config_.kv_tier_shared_namespace};
    HostCheckpointBlock legacy;
    auto bytes = state_->host_slot_bytes_mut(check_slot);
    uint32_t ring_len = 0u;
    uint32_t ring_next = 0u;
    Status st = Status::make_ok();
    if (rec.exact) {
        st = legacy.allocate(state_->exact_slot_bytes());
        bytes = {legacy.data(), legacy.bytes()};
    }
    if (st.ok()) st = kv_tier_->restore_checkpoint(
        scope, rec.tokens, rec.matched_pages, rec.exact ? exact_tier_tag_ : kv_tier_state_tag_, kv_pool,
        dst_pages, cold_codec_, bytes, ring_len, ring_next, stream,
        rec.exact ? KvTierStateFormat::Fp32 : state_->tier_format(), source_tier, rec.chunk_keys);
    const auto sink_bytes = kv_pool.sink_plane_bytes();
    if (st.ok() && sink_bytes) {
        for (std::size_t i = 0; i < dst_pages.size() && i * page_tokens_ < kv_pool.rotg4_format().sink_tokens; ++i) {
            st = kv_pool.ensure_sink_page(dst_pages[i], stream);
            if (!st.ok()) break;
        }
        if (st.ok()) {
            const auto tail = bytes.last(2u * sink_bytes);
            const auto* k = reinterpret_cast<const uint8_t*>(tail.data());
            st = kv_pool.load_sink(dst_pages, {k, sink_bytes}, {k + sink_bytes, sink_bytes}, stream);
        }
        if (!st.ok()) {
            const auto sync = hipStreamSynchronize(stream);
            if (sync != hipSuccess)
                st = Status::hip_error("kv-tier sink restore", hipGetErrorString(sync), __FILE__, __LINE__);
        }
    }
    if (!st.ok()) {
        state_->release_checkpoint_slot(check_slot);
        const Status released = kv_pool.release_many(dst_pages);
        const Status closed = legacy.shutdown();
        if (!released.ok()) return released;
        if (!closed.ok()) return closed;
        if (st.code() == Status::Code::out_of_range ||
            st.code() == Status::Code::insufficient_memory) {
            if (source_tier) *source_tier = 0u;
            return false;
        }
        return st;
    }
    st = state_->restore_active(check_slot, seqs, rec.state_position, stream, legacy.data());
    if (st.ok() && ring != nullptr && ring->valid()) {
        st = state_->load_ring_from_slot(check_slot, ring_len, ring_next, ring, stream);
    }
    const hipError_t sync_err = hipStreamSynchronize(stream);
    const Status legacy_st = legacy.shutdown();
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
    if (!legacy_st.ok()) {
        (void)kv_pool.release_many(dst_pages);
        return legacy_st;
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
    ++stats_.restores;
    ++stats_.tier_restores;
    return true;
}

Status PrefixCache::restore(
    uint64_t entry_id,
    PagedSequenceState& dst,
    hipStream_t stream,
    SpecRingOut* ring,
    uint8_t* source_tier) {
    auto restored = try_restore(entry_id, dst, stream, ring, source_tier);
    if (!restored.ok()) return restored.status();
    if (!restored.value())
        return Status::out_of_range("kv-tier checkpoint unavailable", __FILE__, __LINE__);
    return Status::make_ok();
}

Result<bool> PrefixCache::try_restore(
    uint64_t entry_id,
    PagedSequenceState& dst,
    hipStream_t stream,
    SpecRingOut* ring,
    uint8_t* source_tier) {
    if (!kv_ || !state_ || !aux_) {
        return Status::invalid_state("prefix cache is not ready", __FILE__, __LINE__);
    }
    constexpr uint64_t kTierEntryBit = 1ull << 63;
    if (source_tier) *source_tier = 1u;
    if ((entry_id & kTierEntryBit) != 0u) {
        return restore_from_tier(entry_id, dst, stream, ring, source_tier);
    }
    auto payload = kv_->payload_for(entry_id);
    if (!payload.ok()) return payload.status();
    auto position = kv_->position_for(entry_id);
    if (!position.ok()) return position.status();
    const auto it = aux_->slots.find(payload.value());
    if (it == aux_->slots.end()) {
        return Status::invalid_state("prefix aux slot missing", __FILE__, __LINE__);
    }
    const auto rank_targets = state_->rank_targets();
    PrefixSequenceSetAdapter seqs(dst, tp_hook_, rank_targets);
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
    return true;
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
        out.entries_pruned = kv_stats.entries_pruned;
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
