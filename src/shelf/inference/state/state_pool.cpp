#include <shelf/inference/state/state_pool.h>

#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/spec_state_history.h>
#include <shelf/inference/state/swa_ring_kv_pool.h>
#include <shelf/kernels/arch/qsa/qsa.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <utility>

namespace shelf::state {
namespace {

constexpr std::size_t align_256(std::size_t bytes) noexcept {
    return (bytes + 255u) & ~static_cast<std::size_t>(255u);
}

std::size_t qsa_pooled_row_bytes(const QsaKeyStatePoolDeviceView& view,
                                 std::uint32_t boundary) noexcept {
    if (view.compress_ratio == 0u) return 0u;
    const std::uint32_t blocks = std::min(view.max_blocks, boundary / view.compress_ratio);
    return static_cast<std::size_t>(blocks) * view.head_dim *
           qsa_index_elem_bytes(view.index_dtype);
}

std::size_t qsa_pooled_scale_row_bytes(const QsaKeyStatePoolDeviceView& view,
                                       std::uint32_t boundary) noexcept {
    if (view.compress_ratio == 0u || !qsa_index_has_scale(view.index_dtype)) return 0u;
    const std::uint32_t blocks = std::min(view.max_blocks, boundary / view.compress_ratio);
    return static_cast<std::size_t>(blocks) * sizeof(std::uint16_t);
}

hipError_t copy_qsa_rows(void* dst,
                         const void* src,
                         const QsaKeyStatePoolDeviceView& view,
                         std::uint32_t boundary,
                         hipMemcpyKind kind,
                         hipStream_t stream) {
    const std::size_t width = qsa_pooled_row_bytes(view, boundary);
    if (width == 0u) return hipSuccess;
    const std::size_t pitch =
        static_cast<std::size_t>(view.pooled_layer_stride) *
        qsa_index_elem_bytes(view.index_dtype);
    return hipMemcpy2DAsync(dst, pitch, src, pitch, width, view.num_qsa_states, kind, stream);
}

hipError_t copy_qsa_scale_rows(void* dst,
                               const void* src,
                               const QsaKeyStatePoolDeviceView& view,
                               std::uint32_t boundary,
                               hipMemcpyKind kind,
                               hipStream_t stream) {
    const std::size_t width = qsa_pooled_scale_row_bytes(view, boundary);
    if (width == 0u) return hipSuccess;
    const std::size_t pitch =
        static_cast<std::size_t>(view.scale_layer_stride()) * sizeof(std::uint16_t);
    return hipMemcpy2DAsync(dst, pitch, src, pitch, width, view.num_qsa_states, kind, stream);
}

class GdnSpecHistoryAdapter final : public ISpecStateHistory {
public:
    GdnSpecHistoryAdapter(const GdnStatePool* pool,
                          gpu::Tensor conv,
                          gpu::Tensor recurrent,
                          std::uint32_t rows,
                          std::size_t conv_state_bytes,
                          std::size_t recurrent_state_bytes)
        : pool_(pool),
          conv_(std::move(conv)),
          recurrent_(std::move(recurrent)),
          rows_(rows),
          conv_state_bytes_(conv_state_bytes),
          recurrent_state_bytes_(recurrent_state_bytes) {
        view_.conv_history = conv_.ndim() > 0 ? conv_.data<bf16_t>() : nullptr;
        view_.recurrent_history =
            recurrent_state_bytes_ != 0u && recurrent_.ndim() > 0
                ? recurrent_.data<GdnStateScalar>()
                : nullptr;
        view_.capture_rows = rows_;
        view_.conv_row_stride = conv_.ndim() >= 2 ? static_cast<std::uint64_t>(conv_.dim(1)) : 0u;
        view_.recurrent_row_stride =
            recurrent_state_bytes_ != 0u && recurrent_.ndim() >= 2
                ? static_cast<std::uint64_t>(recurrent_.dim(1))
                : 0u;
    }

    std::uint32_t state_id() const noexcept override { return kStateIdGdn; }
    std::uint32_t max_rows() const noexcept override { return rows_; }
    const void* device_view_ptr() const noexcept override { return &view_; }

    Status restore_row(SequenceSlotId dst_slot,
                       std::uint32_t row,
                       hipStream_t stream) override {
        if (pool_ == nullptr || row >= rows_) {
            return Status::invalid_argument("gdn spec history row out of range", __FILE__, __LINE__);
        }
        const GdnStatePoolDeviceView pv = pool_->device_view();
        if (pv.num_gdn_states == 0u) return Status::make_ok();
        if (dst_slot >= pv.max_sequences) {
            return Status::out_of_range("gdn spec history slot out of range", __FILE__, __LINE__);
        }
        if (conv_state_bytes_ != 0u && view_.conv_history != nullptr) {
            std::byte* dst_conv = reinterpret_cast<std::byte*>(pv.conv_base) +
                static_cast<std::size_t>(dst_slot) * pv.conv_slot_stride * sizeof(bf16_t);
            const std::byte* src_conv = reinterpret_cast<const std::byte*>(view_.conv_history) +
                static_cast<std::size_t>(row) * view_.conv_row_stride * sizeof(bf16_t);
            const hipError_t err = hipMemcpyAsync(
                dst_conv, src_conv, conv_state_bytes_, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error(
                    "gdn spec history restore conv", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (recurrent_state_bytes_ != 0u && view_.recurrent_history != nullptr) {
            std::byte* dst_rec = reinterpret_cast<std::byte*>(pv.recurrent_base) +
                static_cast<std::size_t>(dst_slot) * pv.recurrent_slot_stride * sizeof(GdnStateScalar);
            const std::byte* src_rec = reinterpret_cast<const std::byte*>(view_.recurrent_history) +
                static_cast<std::size_t>(row) * view_.recurrent_row_stride * sizeof(GdnStateScalar);
            const hipError_t err = hipMemcpyAsync(
                dst_rec, src_rec, recurrent_state_bytes_, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error(
                    "gdn spec history restore recurrent", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    }

    Status shutdown() noexcept override {
        conv_ = gpu::Tensor{};
        recurrent_ = gpu::Tensor{};
        view_ = {};
        rows_ = 0u;
        return Status::make_ok();
    }

private:
    const GdnStatePool* pool_ = nullptr;
    gpu::Tensor conv_;
    gpu::Tensor recurrent_;
    std::uint32_t rows_ = 0u;
    std::size_t conv_state_bytes_ = 0u;
    std::size_t recurrent_state_bytes_ = 0u;
    execution::GdnSpecHistoryDeviceView view_{};
};

class QsaSpecHistoryAdapter final : public ISpecStateHistory {
public:
    QsaSpecHistoryAdapter(const QsaKeyStatePool* pool,
                          execution::QsaSpecHistoryDeviceView view)
        : pool_(pool), view_(view) {}

    std::uint32_t state_id() const noexcept override { return kStateIdQsaKey; }
    std::uint32_t max_rows() const noexcept override { return view_.rows; }
    const void* device_view_ptr() const noexcept override { return &view_; }

    Status restore_row(SequenceSlotId dst_slot,
                       std::uint32_t row,
                       hipStream_t stream) override {
        if (pool_ == nullptr || view_.partial == nullptr || view_.counts == nullptr) {
            return Status::make_ok();
        }
        return restore_qsa_spec_state(*pool_, dst_slot, view_, row, stream);
    }

    Status shutdown() noexcept override {
        view_ = {};
        return Status::make_ok();
    }

private:
    const QsaKeyStatePool* pool_ = nullptr;
    execution::QsaSpecHistoryDeviceView view_{};
};

class PleConvSpecHistoryAdapter final : public ISpecStateHistory {
public:
    PleConvSpecHistoryAdapter(const PleConvStatePool* pool,
                              execution::PleConvSpecHistoryDeviceView view)
        : pool_(pool), view_(view) {}

    std::uint32_t state_id() const noexcept override { return kStateIdPleConv; }
    std::uint32_t max_rows() const noexcept override { return view_.rows; }
    const void* device_view_ptr() const noexcept override { return &view_; }

    Status restore_row(SequenceSlotId dst_slot,
                       std::uint32_t row,
                       hipStream_t stream) override {
        if (pool_ == nullptr || view_.store == nullptr) return Status::make_ok();
        return restore_ple_conv_spec_state(*pool_, dst_slot, view_, row, stream);
    }

    Status shutdown() noexcept override {
        view_ = {};
        return Status::make_ok();
    }

private:
    const PleConvStatePool* pool_ = nullptr;
    execution::PleConvSpecHistoryDeviceView view_{};
};

class PagedKVPoolAdapter final : public IStatePool {
public:
    explicit PagedKVPoolAdapter(PagedKVPool& pool) : pool_(&pool) {
        spec_.state_id = kStateIdKvCache;
        spec_.debug_name = "kv_cache";
        spec_.trait = StateTrait::PagedToken;
        spec_.num_layers = pool.num_attention_layers();
        spec_.bytes_per_page = pool.bytes_per_page();
        spec_.page_tokens = pool.page_tokens();
        spec_.participates_in_prefix_cache = true;
        spec_.participates_in_spec_rollback = true;
        spec_.participates_in_kv_banker = true;
        refresh_view();
    }

    const StateSpec& spec() const noexcept override { return spec_; }
    std::uint64_t arena_bytes() const noexcept override {
        return pool_ != nullptr ? pool_->reserved_bytes() : 0u;
    }
    std::uint64_t checkpoint_bytes() const noexcept override { return 0u; }

    const void* device_view_ptr() const noexcept override {
        if (pool_ == nullptr) return nullptr;
        if (pool_->dtype() == KVCacheDType::FP8_E4M3) return &fp8_view_;
        if (pool_->dtype() == KVCacheDType::ROTG4) return &rotg4_view_;
        if (pool_->dtype() == KVCacheDType::SR_KV) return &sr_kv_view_;
        return &bf16_view_;
    }

    void* raw_pool_ptr() noexcept override { return pool_; }
    const void* raw_pool_ptr() const noexcept override { return pool_; }

    Status initialize_sequence(SequenceSlotId, hipStream_t) override { return Status::make_ok(); }
    Status reset_sequence(SequenceSlotId, hipStream_t) override { return Status::make_ok(); }
    Status release_sequence(SequenceSlotId, hipStream_t) override { return Status::make_ok(); }
    Status copy_sequence_slot(SequenceSlotId, const IStatePool&, SequenceSlotId, hipStream_t) override {
        return Status::make_ok();
    }
    Status capture_checkpoint(SequenceSlotId, void*, hipStream_t) const override {
        return Status::make_ok();
    }
    Status restore_checkpoint(SequenceSlotId, const void*, hipStream_t) override {
        return Status::make_ok();
    }
    Result<std::unique_ptr<IStatePool>> create_capture_clone(gpu::GpuArena&, std::uint32_t) const override {
        return std::unique_ptr<IStatePool>{};
    }
    Result<std::unique_ptr<ISpecStateHistory>> create_spec_history(gpu::GpuArena&, std::uint32_t) const override {
        return std::unique_ptr<ISpecStateHistory>{};
    }
    Status shutdown() noexcept override {
        pool_ = nullptr;
        return Status::make_ok();
    }

private:
    void refresh_view() noexcept {
        if (pool_ == nullptr) return;
        if (pool_->dtype() == KVCacheDType::FP8_E4M3) {
            fp8_view_ = make_paged_kv_fp8_view(*pool_);
        } else if (pool_->dtype() == KVCacheDType::ROTG4) {
            rotg4_view_ = make_paged_kv_rotg4_view(*pool_);
        } else if (pool_->dtype() == KVCacheDType::SR_KV) {
            sr_kv_view_ = make_paged_kv_sr_kv_view(*pool_);
        } else {
            bf16_view_ = make_paged_kv_bf16_view(*pool_);
        }
    }

    PagedKVPool* pool_ = nullptr;
    StateSpec spec_{};
    PagedKVPoolBF16View bf16_view_{};
    PagedKVPoolFP8View fp8_view_{};
    PagedKVPoolRotG4View rotg4_view_{};
    PagedKVPoolSrKVView sr_kv_view_{};
};

class GdnStatePoolAdapter final : public IStatePool {
public:
    explicit GdnStatePoolAdapter(GdnStatePool& borrowed) : borrowed_(&borrowed) {
        init_meta();
    }

    explicit GdnStatePoolAdapter(GdnStatePool&& owned) : owned_(std::move(owned)) {
        borrowed_ = &(*owned_);
        init_meta();
    }

    const StateSpec& spec() const noexcept override { return spec_; }
    std::uint64_t arena_bytes() const noexcept override {
        return borrowed_ != nullptr ? borrowed_->reserved_bytes() : 0u;
    }
    std::uint64_t checkpoint_bytes() const noexcept override {
        return checkpoint_bytes_;
    }
    const void* device_view_ptr() const noexcept override {
        return borrowed_ != nullptr ? &view_cache_ : nullptr;
    }
    void* raw_pool_ptr() noexcept override { return borrowed_; }
    const void* raw_pool_ptr() const noexcept override { return borrowed_; }

    Status initialize_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->initialize(slot, stream);
    }

    Status reset_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->reset(slot, stream);
    }

    Status release_sequence(SequenceSlotId slot, hipStream_t) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->release(slot);
    }

    Status copy_sequence_slot(SequenceSlotId dst_slot,
                              const IStatePool& src,
                              SequenceSlotId src_slot,
                              hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        if (src.spec().state_id != kStateIdGdn || src.raw_pool_ptr() == nullptr) {
            return Status::invalid_argument("gdn copy source mismatch", __FILE__, __LINE__);
        }
        return borrowed_->copy_slot_from(
            dst_slot, *static_cast<const GdnStatePool*>(src.raw_pool_ptr()), src_slot, stream);
    }

    Status capture_checkpoint(SequenceSlotId src_slot,
                              void* dst_checkpoint_buf,
                              hipStream_t stream) const override {
        if (borrowed_ == nullptr || view_cache_.num_gdn_states == 0u) return Status::make_ok();
        if (dst_checkpoint_buf == nullptr) {
            return Status::invalid_argument("gdn capture checkpoint null buffer", __FILE__, __LINE__);
        }
        auto* dst = static_cast<std::byte*>(dst_checkpoint_buf);
        const std::byte* conv = reinterpret_cast<const std::byte*>(view_cache_.conv_base) +
            static_cast<std::size_t>(src_slot) * view_cache_.conv_slot_stride * sizeof(bf16_t);
        hipError_t err = hipMemcpyAsync(
            dst, conv, conv_bytes_, hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("gdn checkpoint conv D2H", hipGetErrorString(err), __FILE__, __LINE__);
        }
        const std::byte* rec = reinterpret_cast<const std::byte*>(view_cache_.recurrent_base) +
            static_cast<std::size_t>(src_slot) * view_cache_.recurrent_slot_stride * sizeof(GdnStateScalar);
        err = hipMemcpyAsync(
            dst + rec_offset_, rec, rec_bytes_, hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("gdn checkpoint recurrent D2H", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Status restore_checkpoint(SequenceSlotId dst_slot,
                              const void* src_checkpoint_buf,
                              hipStream_t stream) override {
        if (borrowed_ == nullptr || view_cache_.num_gdn_states == 0u) return Status::make_ok();
        if (src_checkpoint_buf == nullptr) {
            return Status::invalid_argument("gdn restore checkpoint null buffer", __FILE__, __LINE__);
        }
        const auto* src = static_cast<const std::byte*>(src_checkpoint_buf);
        std::byte* conv = reinterpret_cast<std::byte*>(view_cache_.conv_base) +
            static_cast<std::size_t>(dst_slot) * view_cache_.conv_slot_stride * sizeof(bf16_t);
        hipError_t err = hipMemcpyAsync(
            conv, src, conv_bytes_, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("gdn checkpoint conv H2D", hipGetErrorString(err), __FILE__, __LINE__);
        }
        std::byte* rec = reinterpret_cast<std::byte*>(view_cache_.recurrent_base) +
            static_cast<std::size_t>(dst_slot) * view_cache_.recurrent_slot_stride * sizeof(GdnStateScalar);
        err = hipMemcpyAsync(
            rec, src + rec_offset_, rec_bytes_, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("gdn checkpoint recurrent H2D", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Result<std::unique_ptr<IStatePool>> create_capture_clone(
        gpu::GpuArena& arena,
        std::uint32_t capture_slots) const override {
        if (borrowed_ == nullptr || capture_slots == 0u) return std::unique_ptr<IStatePool>{};
        auto clone = GdnStatePool::create(arena, capture_slots, borrowed_->layout());
        if (!clone.ok()) return clone.status();
        return std::unique_ptr<IStatePool>(std::make_unique<GdnStatePoolAdapter>(clone.release()));
    }

    Result<std::unique_ptr<ISpecStateHistory>> create_spec_history(
        gpu::GpuArena& arena,
        std::uint32_t max_verify_rows) const override {
        if (borrowed_ == nullptr || max_verify_rows == 0u || view_cache_.num_gdn_states == 0u) {
            return std::unique_ptr<ISpecStateHistory>{};
        }
        const std::size_t conv_count =
            static_cast<std::size_t>(max_verify_rows) * view_cache_.conv_slot_stride;
        auto conv_alloc = arena.allocate_aligned(conv_count * sizeof(bf16_t), 256u);
        if (!conv_alloc.ok()) return conv_alloc.status();
        auto conv_tensor = gpu::Tensor::create<bf16_t>(
            conv_alloc.value(), {max_verify_rows, view_cache_.conv_slot_stride},
            {view_cache_.conv_slot_stride, 1u});
        if (!conv_tensor.ok()) return conv_tensor.status();
        if (hipMemset(conv_tensor.value().data<bf16_t>(), 0, conv_count * sizeof(bf16_t)) != hipSuccess) {
            return Status::hip_error("gdn spec history conv zero", "hipMemset", __FILE__, __LINE__);
        }

        const std::size_t rec_count =
            static_cast<std::size_t>(max_verify_rows) * view_cache_.recurrent_slot_stride;
        auto rec_alloc = arena.allocate_aligned(rec_count * sizeof(GdnStateScalar), 256u);
        if (!rec_alloc.ok()) return rec_alloc.status();
        auto rec_tensor = gpu::Tensor::create<GdnStateScalar>(
            rec_alloc.value(), {max_verify_rows, view_cache_.recurrent_slot_stride},
            {view_cache_.recurrent_slot_stride, 1u});
        if (!rec_tensor.ok()) return rec_tensor.status();
        if (hipMemset(rec_tensor.value().data<GdnStateScalar>(), 0,
                      rec_count * sizeof(GdnStateScalar)) != hipSuccess) {
            return Status::hip_error("gdn spec history recurrent zero", "hipMemset", __FILE__, __LINE__);
        }

        return std::unique_ptr<ISpecStateHistory>(std::make_unique<GdnSpecHistoryAdapter>(
            borrowed_, conv_tensor.release(), rec_tensor.release(), max_verify_rows,
            conv_bytes_, rec_bytes_));
    }

    Status shutdown() noexcept override {
        owned_.reset();
        borrowed_ = nullptr;
        view_cache_ = {};
        return Status::make_ok();
    }

private:
    void init_meta() noexcept {
        if (borrowed_ == nullptr) return;
        view_cache_ = borrowed_->device_view();
        const GdnStatePoolLayout& layout = borrowed_->layout();
        conv_bytes_ = static_cast<std::size_t>(layout.num_gdn_states) * layout.conv_history *
            layout.conv_history_stride * sizeof(bf16_t);
        rec_bytes_ = static_cast<std::size_t>(layout.num_gdn_states) * layout.num_v_heads *
            layout.head_k * layout.head_v * sizeof(GdnStateScalar);
        rec_offset_ = align_256(conv_bytes_);
        checkpoint_bytes_ = layout.num_gdn_states == 0u ? 0u : rec_offset_ + align_256(rec_bytes_);
        spec_.state_id = kStateIdGdn;
        spec_.debug_name = "gdn";
        spec_.trait = StateTrait::FixedSlotRecurrent;
        spec_.num_layers = layout.num_gdn_states;
        spec_.bytes_per_sequence_slot = checkpoint_bytes_;
        spec_.participates_in_prefix_cache = true;
        spec_.participates_in_spec_rollback = layout.num_gdn_states != 0u;
        spec_.participates_in_kv_banker = false;
    }

    std::optional<GdnStatePool> owned_;
    GdnStatePool* borrowed_ = nullptr;
    StateSpec spec_{};
    GdnStatePoolDeviceView view_cache_{};
    std::size_t conv_bytes_ = 0u;
    std::size_t rec_bytes_ = 0u;
    std::size_t rec_offset_ = 0u;
    std::size_t checkpoint_bytes_ = 0u;
};

class QsaKeyStatePoolAdapter final : public IStatePool {
public:
    explicit QsaKeyStatePoolAdapter(QsaKeyStatePool& borrowed) : borrowed_(&borrowed) {
        init_meta();
    }

    explicit QsaKeyStatePoolAdapter(QsaKeyStatePool&& owned) : owned_(std::move(owned)) {
        borrowed_ = &(*owned_);
        init_meta();
    }

    const StateSpec& spec() const noexcept override { return spec_; }
    std::uint64_t arena_bytes() const noexcept override {
        return borrowed_ != nullptr ? borrowed_->reserved_bytes() : 0u;
    }
    std::uint64_t checkpoint_bytes() const noexcept override {
        return checkpoint_bytes_;
    }
    const void* device_view_ptr() const noexcept override {
        return borrowed_ != nullptr ? &view_cache_ : nullptr;
    }
    void* raw_pool_ptr() noexcept override { return borrowed_; }
    const void* raw_pool_ptr() const noexcept override { return borrowed_; }

    Status initialize_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->initialize(slot, stream);
    }

    Status reset_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->reset(slot, stream);
    }

    Status release_sequence(SequenceSlotId slot, hipStream_t) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->release(slot);
    }

    Status copy_sequence_slot(SequenceSlotId dst_slot,
                              const IStatePool& src,
                              SequenceSlotId src_slot,
                              hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        if (src.spec().state_id != kStateIdQsaKey || src.raw_pool_ptr() == nullptr) {
            return Status::invalid_argument("qsa copy source mismatch", __FILE__, __LINE__);
        }
        return borrowed_->copy_slot_from(
            dst_slot, *static_cast<const QsaKeyStatePool*>(src.raw_pool_ptr()), src_slot, stream);
    }

    Status capture_checkpoint(SequenceSlotId src_slot,
                              void* dst_checkpoint_buf,
                              hipStream_t stream) const override {
        return capture_checkpoint_at_boundary(
            src_slot, this, src_slot, 0xFFFFFFFFu, dst_checkpoint_buf, stream);
    }

    Status capture_checkpoint_at_boundary(SequenceSlotId src_slot,
                                          const IStatePool* active_pool,
                                          SequenceSlotId active_slot,
                                          std::uint32_t boundary,
                                          void* dst_checkpoint_buf,
                                          hipStream_t stream) const override {
        if (borrowed_ == nullptr || checkpoint_bytes_ == 0u) return Status::make_ok();
        if (dst_checkpoint_buf == nullptr) {
            return Status::invalid_argument("qsa capture checkpoint null buffer", __FILE__, __LINE__);
        }
        const QsaKeyStatePool* key_pool = borrowed_;
        SequenceSlotId key_slot = src_slot;
        if (active_pool != nullptr &&
            active_pool->spec().state_id == kStateIdQsaKey &&
            active_pool->raw_pool_ptr() != nullptr) {
            key_pool = static_cast<const QsaKeyStatePool*>(active_pool->raw_pool_ptr());
            key_slot = active_slot;
        }
        const QsaKeyStatePoolDeviceView keys = key_pool->device_view();
        if (src_slot >= view_cache_.max_sequences || key_slot >= keys.max_sequences ||
            keys.index_dtype != view_cache_.index_dtype || keys.head_dim != view_cache_.head_dim ||
            keys.max_blocks != view_cache_.max_blocks || keys.compress_ratio != view_cache_.compress_ratio ||
            keys.num_qsa_states != view_cache_.num_qsa_states) {
            return Status::invalid_argument("qsa capture checkpoint layout or slot mismatch", __FILE__, __LINE__);
        }
        if (keys.pooled_base == nullptr) {
            return Status::invalid_state("qsa capture checkpoint missing pooled keys", __FILE__, __LINE__);
        }
        auto* dst = static_cast<std::byte*>(dst_checkpoint_buf);
        const std::size_t elem_bytes = qsa_index_elem_bytes(keys.index_dtype);
        const std::byte* pooled =
            reinterpret_cast<const std::byte*>(keys.pooled_base) +
            static_cast<std::size_t>(key_slot) * keys.pooled_slot_stride * elem_bytes;
        hipError_t err = copy_qsa_rows(dst, pooled, keys, boundary, hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa checkpoint pooled D2H", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (pooled_scales_bytes_ != 0u) {
            if (keys.pooled_scales_base == nullptr) {
                return Status::invalid_state("qsa capture checkpoint missing pooled scales", __FILE__, __LINE__);
            }
            const std::uint16_t* scales =
                keys.pooled_scales_base +
                static_cast<std::size_t>(key_slot) * keys.scale_slot_stride();
            err = copy_qsa_scale_rows(dst + pooled_scales_offset_, scales, keys, boundary,
                                      hipMemcpyDeviceToHost, stream);
            if (err != hipSuccess) {
                return Status::hip_error("qsa checkpoint scales D2H", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        const std::byte* partial = reinterpret_cast<const std::byte*>(view_cache_.partial_base) +
            static_cast<std::size_t>(src_slot) * view_cache_.partial_slot_stride * sizeof(bf16_t);
        err = hipMemcpyAsync(
            dst + partial_offset_, partial, partial_bytes_, hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa checkpoint partial D2H", hipGetErrorString(err), __FILE__, __LINE__);
        }
        const std::byte* counts = reinterpret_cast<const std::byte*>(view_cache_.pool_count_base) +
            static_cast<std::size_t>(src_slot) * view_cache_.count_slot_stride * sizeof(std::uint32_t);
        err = hipMemcpyAsync(
            dst + counts_offset_, counts, counts_bytes_, hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa checkpoint counts D2H", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Status restore_checkpoint(SequenceSlotId dst_slot,
                              const void* src_checkpoint_buf,
                              hipStream_t stream) override {
        return restore_checkpoint_at_boundary(dst_slot, 0xFFFFFFFFu, src_checkpoint_buf, stream);
    }

    Status restore_checkpoint_at_boundary(SequenceSlotId dst_slot,
                                          std::uint32_t boundary,
                                          const void* src_checkpoint_buf,
                                          hipStream_t stream) override {
        if (borrowed_ == nullptr || checkpoint_bytes_ == 0u) return Status::make_ok();
        if (src_checkpoint_buf == nullptr) {
            return Status::invalid_argument("qsa restore checkpoint null buffer", __FILE__, __LINE__);
        }
        if (dst_slot >= view_cache_.max_sequences) {
            return Status::out_of_range("qsa restore checkpoint slot", __FILE__, __LINE__);
        }
        if (view_cache_.pooled_base == nullptr) {
            return Status::invalid_state("qsa restore checkpoint missing pooled keys", __FILE__, __LINE__);
        }
        const auto* src = static_cast<const std::byte*>(src_checkpoint_buf);
        const std::size_t elem_bytes = qsa_index_elem_bytes(view_cache_.index_dtype);
        std::byte* pooled =
            reinterpret_cast<std::byte*>(view_cache_.pooled_base) +
            static_cast<std::size_t>(dst_slot) * view_cache_.pooled_slot_stride * elem_bytes;
        hipError_t err = copy_qsa_rows(pooled, src, view_cache_, boundary, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa checkpoint pooled H2D", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (pooled_scales_bytes_ != 0u) {
            if (view_cache_.pooled_scales_base == nullptr) {
                return Status::invalid_state("qsa restore checkpoint missing pooled scales", __FILE__, __LINE__);
            }
            std::uint16_t* scales =
                view_cache_.pooled_scales_base +
                static_cast<std::size_t>(dst_slot) * view_cache_.scale_slot_stride();
            err = copy_qsa_scale_rows(scales, src + pooled_scales_offset_, view_cache_, boundary,
                                      hipMemcpyHostToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("qsa checkpoint scales H2D", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        std::byte* partial = reinterpret_cast<std::byte*>(view_cache_.partial_base) +
            static_cast<std::size_t>(dst_slot) * view_cache_.partial_slot_stride * sizeof(bf16_t);
        err = hipMemcpyAsync(
            partial, src + partial_offset_, partial_bytes_, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa checkpoint partial H2D", hipGetErrorString(err), __FILE__, __LINE__);
        }
        std::byte* counts = reinterpret_cast<std::byte*>(view_cache_.pool_count_base) +
            static_cast<std::size_t>(dst_slot) * view_cache_.count_slot_stride * sizeof(std::uint32_t);
        err = hipMemcpyAsync(
            counts, src + counts_offset_, counts_bytes_, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa checkpoint counts H2D", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (view_cache_.coarse_base != nullptr && view_cache_.max_coarse_blocks > 0u &&
            view_cache_.compress_ratio > 0u) {
            const uint32_t restored_blocks = std::min(
                view_cache_.max_blocks, boundary / view_cache_.compress_ratio);
            const uint32_t coarse_blocks = std::min(
                view_cache_.max_coarse_blocks, restored_blocks / kQsaCoarseGroup);
            if (coarse_blocks > 0u) {
                ::shelf::kernel::QsaCoarseRebuildArgs ra{};
                ra.pooled_base = view_cache_.pooled_base;
                ra.pooled_scales_base = view_cache_.pooled_scales_base;
                ra.coarse_base = view_cache_.coarse_base;
                ra.slot = dst_slot;
                ra.num_qsa_states = view_cache_.num_qsa_states;
                ra.coarse_blocks = coarse_blocks;
                ra.max_blocks = view_cache_.max_blocks;
                ra.max_coarse_blocks = view_cache_.max_coarse_blocks;
                ra.head_dim = view_cache_.head_dim;
                ra.index_dtype = static_cast<uint32_t>(view_cache_.index_dtype);
                ra.pooled_slot_stride = view_cache_.pooled_slot_stride;
                ra.pooled_layer_stride = view_cache_.pooled_layer_stride;
                ra.pooled_scale_slot_stride = view_cache_.scale_slot_stride();
                ra.pooled_scale_layer_stride = view_cache_.scale_layer_stride();
                ra.coarse_slot_stride = view_cache_.coarse_slot_stride;
                ra.coarse_layer_stride = view_cache_.coarse_layer_stride;
                err = ::shelf::kernel::launch_qsa_coarse_rebuild(ra, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("qsa checkpoint coarse rebuild",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
            }
        }
        return Status::make_ok();
    }

    void normalize_checkpoint_for_tier(std::uint32_t boundary,
                                       void* checkpoint_buf) const noexcept override {
        if (borrowed_ == nullptr || checkpoint_bytes_ == 0u || checkpoint_buf == nullptr) return;
        const std::size_t width = qsa_pooled_row_bytes(view_cache_, boundary);
        const std::size_t pitch =
            static_cast<std::size_t>(view_cache_.pooled_layer_stride) *
            qsa_index_elem_bytes(view_cache_.index_dtype);
        auto* dst = static_cast<std::byte*>(checkpoint_buf);
        if (width < pitch) {
            for (std::uint32_t layer = 0u; layer < view_cache_.num_qsa_states; ++layer) {
                std::memset(dst + static_cast<std::size_t>(layer) * pitch + width, 0, pitch - width);
            }
        }
        if (pooled_scales_bytes_ != 0u) {
            const std::size_t swidth = qsa_pooled_scale_row_bytes(view_cache_, boundary);
            const std::size_t spitch =
                static_cast<std::size_t>(view_cache_.scale_layer_stride()) *
                sizeof(std::uint16_t);
            if (swidth < spitch) {
                auto* sdst = dst + pooled_scales_offset_;
                for (std::uint32_t layer = 0u; layer < view_cache_.num_qsa_states; ++layer) {
                    std::memset(sdst + static_cast<std::size_t>(layer) * spitch + swidth, 0,
                                spitch - swidth);
                }
            }
        }
    }

    Result<std::unique_ptr<IStatePool>> create_capture_clone(
        gpu::GpuArena& arena,
        std::uint32_t capture_slots) const override {
        if (borrowed_ == nullptr || capture_slots == 0u) return std::unique_ptr<IStatePool>{};
        auto clone = QsaKeyStatePool::create(
            arena, capture_slots, borrowed_->layout(), QsaPoolStorage::PrefixCapture);
        if (!clone.ok()) return clone.status();
        return std::unique_ptr<IStatePool>(std::make_unique<QsaKeyStatePoolAdapter>(clone.release()));
    }

    Result<std::unique_ptr<ISpecStateHistory>> create_spec_history(
        gpu::GpuArena& arena,
        std::uint32_t max_verify_rows) const override {
        if (borrowed_ == nullptr || max_verify_rows == 0u) return std::unique_ptr<ISpecStateHistory>{};
        SpecStatePools pools{};
        pools.qsa = borrowed_;
        auto hist = create_spec_state_history(arena, pools, max_verify_rows);
        if (!hist.ok()) return hist.status();
        return std::unique_ptr<ISpecStateHistory>(
            std::make_unique<QsaSpecHistoryAdapter>(borrowed_, hist.value().qsa));
    }

    Status shutdown() noexcept override {
        owned_.reset();
        borrowed_ = nullptr;
        view_cache_ = {};
        return Status::make_ok();
    }

private:
    void init_meta() noexcept {
        if (borrowed_ == nullptr) return;
        view_cache_ = borrowed_->device_view();
        const std::size_t elem_bytes = qsa_index_elem_bytes(view_cache_.index_dtype);
        pooled_bytes_ = static_cast<std::size_t>(borrowed_->num_qsa_states()) *
            borrowed_->max_blocks() * borrowed_->head_dim() * elem_bytes;
        pooled_scales_bytes_ = qsa_index_has_scale(view_cache_.index_dtype)
            ? static_cast<std::size_t>(borrowed_->num_qsa_states()) *
                  borrowed_->max_blocks() * sizeof(std::uint16_t)
            : 0u;
        partial_bytes_ = static_cast<std::size_t>(borrowed_->num_qsa_states()) *
            borrowed_->compress_ratio() * borrowed_->head_dim() * sizeof(bf16_t);
        counts_bytes_ = static_cast<std::size_t>(borrowed_->num_qsa_states()) *
            2u * sizeof(std::uint32_t);
        pooled_scales_offset_ = align_256(pooled_bytes_);
        partial_offset_ = pooled_scales_offset_ + align_256(pooled_scales_bytes_);
        counts_offset_ = partial_offset_ + align_256(partial_bytes_);
        checkpoint_bytes_ = counts_offset_ + align_256(counts_bytes_);
        spec_.state_id = kStateIdQsaKey;
        spec_.debug_name = "qsa_key";
        spec_.trait = StateTrait::FixedSlotRecurrent;
        spec_.num_layers = borrowed_->num_qsa_states();
        spec_.bytes_per_sequence_slot = checkpoint_bytes_;
        spec_.participates_in_prefix_cache = true;
        spec_.participates_in_spec_rollback = true;
        spec_.participates_in_kv_banker = false;
    }

    std::optional<QsaKeyStatePool> owned_;
    QsaKeyStatePool* borrowed_ = nullptr;
    StateSpec spec_{};
    QsaKeyStatePoolDeviceView view_cache_{};
    std::size_t pooled_bytes_ = 0u;
    std::size_t pooled_scales_bytes_ = 0u;
    std::size_t partial_bytes_ = 0u;
    std::size_t counts_bytes_ = 0u;
    std::size_t pooled_scales_offset_ = 0u;
    std::size_t partial_offset_ = 0u;
    std::size_t counts_offset_ = 0u;
    std::size_t checkpoint_bytes_ = 0u;
};

class PleConvStatePoolAdapter final : public IStatePool {
public:
    explicit PleConvStatePoolAdapter(PleConvStatePool& borrowed) : borrowed_(&borrowed) {
        init_meta();
    }

    explicit PleConvStatePoolAdapter(PleConvStatePool&& owned) : owned_(std::move(owned)) {
        borrowed_ = &(*owned_);
        init_meta();
    }

    const StateSpec& spec() const noexcept override { return spec_; }
    std::uint64_t arena_bytes() const noexcept override {
        return borrowed_ != nullptr ? borrowed_->reserved_bytes() : 0u;
    }
    std::uint64_t checkpoint_bytes() const noexcept override {
        return checkpoint_bytes_;
    }
    const void* device_view_ptr() const noexcept override {
        return borrowed_ != nullptr ? &view_cache_ : nullptr;
    }
    void* raw_pool_ptr() noexcept override { return borrowed_; }
    const void* raw_pool_ptr() const noexcept override { return borrowed_; }

    Status initialize_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->initialize(slot, stream);
    }

    Status reset_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->reset(slot, stream);
    }

    Status release_sequence(SequenceSlotId slot, hipStream_t) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->release(slot);
    }

    Status copy_sequence_slot(SequenceSlotId dst_slot,
                              const IStatePool& src,
                              SequenceSlotId src_slot,
                              hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        if (src.spec().state_id != kStateIdPleConv || src.raw_pool_ptr() == nullptr) {
            return Status::invalid_argument("ple conv copy source mismatch", __FILE__, __LINE__);
        }
        return borrowed_->copy_slot_from(
            dst_slot, *static_cast<const PleConvStatePool*>(src.raw_pool_ptr()), src_slot, stream);
    }

    Status capture_checkpoint(SequenceSlotId src_slot,
                              void* dst_checkpoint_buf,
                              hipStream_t stream) const override {
        if (borrowed_ == nullptr || raw_bytes_ == 0u) return Status::make_ok();
        if (dst_checkpoint_buf == nullptr) {
            return Status::invalid_argument("ple capture checkpoint null buffer", __FILE__, __LINE__);
        }
        const std::byte* from = reinterpret_cast<const std::byte*>(view_cache_.base) +
            static_cast<std::size_t>(src_slot) * view_cache_.slot_stride * sizeof(bf16_t);
        const hipError_t err = hipMemcpyAsync(
            dst_checkpoint_buf, from, raw_bytes_, hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) {
            return Status::hip_error("ple checkpoint D2H", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Status restore_checkpoint(SequenceSlotId dst_slot,
                              const void* src_checkpoint_buf,
                              hipStream_t stream) override {
        if (borrowed_ == nullptr || raw_bytes_ == 0u) return Status::make_ok();
        if (src_checkpoint_buf == nullptr) {
            return Status::invalid_argument("ple restore checkpoint null buffer", __FILE__, __LINE__);
        }
        std::byte* to = reinterpret_cast<std::byte*>(view_cache_.base) +
            static_cast<std::size_t>(dst_slot) * view_cache_.slot_stride * sizeof(bf16_t);
        const hipError_t err = hipMemcpyAsync(
            to, src_checkpoint_buf, raw_bytes_, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("ple checkpoint H2D", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Result<std::unique_ptr<IStatePool>> create_capture_clone(
        gpu::GpuArena& arena,
        std::uint32_t capture_slots) const override {
        if (borrowed_ == nullptr || capture_slots == 0u) return std::unique_ptr<IStatePool>{};
        auto clone = PleConvStatePool::create(arena, capture_slots, borrowed_->layout());
        if (!clone.ok()) return clone.status();
        return std::unique_ptr<IStatePool>(std::make_unique<PleConvStatePoolAdapter>(clone.release()));
    }

    Result<std::unique_ptr<ISpecStateHistory>> create_spec_history(
        gpu::GpuArena& arena,
        std::uint32_t max_verify_rows) const override {
        if (borrowed_ == nullptr || max_verify_rows == 0u) return std::unique_ptr<ISpecStateHistory>{};
        SpecStatePools pools{};
        pools.ple = borrowed_;
        auto hist = create_spec_state_history(arena, pools, max_verify_rows);
        if (!hist.ok()) return hist.status();
        return std::unique_ptr<ISpecStateHistory>(
            std::make_unique<PleConvSpecHistoryAdapter>(borrowed_, hist.value().ple));
    }

    Status shutdown() noexcept override {
        owned_.reset();
        borrowed_ = nullptr;
        view_cache_ = {};
        return Status::make_ok();
    }

private:
    void init_meta() noexcept {
        if (borrowed_ == nullptr) return;
        view_cache_ = borrowed_->device_view();
        raw_bytes_ = static_cast<std::size_t>(borrowed_->num_ple_states()) *
            borrowed_->layout().history * borrowed_->channels() * sizeof(bf16_t);
        checkpoint_bytes_ = align_256(raw_bytes_);
        spec_.state_id = kStateIdPleConv;
        spec_.debug_name = "ple_conv";
        spec_.trait = StateTrait::FixedSlotRecurrent;
        spec_.num_layers = borrowed_->num_ple_states();
        spec_.bytes_per_sequence_slot = checkpoint_bytes_;
        spec_.participates_in_prefix_cache = true;
        spec_.participates_in_spec_rollback = true;
        spec_.participates_in_kv_banker = false;
    }

    std::optional<PleConvStatePool> owned_;
    PleConvStatePool* borrowed_ = nullptr;
    StateSpec spec_{};
    PleConvStatePoolDeviceView view_cache_{};
    std::size_t raw_bytes_ = 0u;
    std::size_t checkpoint_bytes_ = 0u;
};

class SwaRingCaptureProxyAdapter final : public IStatePool {
public:
    explicit SwaRingCaptureProxyAdapter(const StateSpec& spec, std::uint64_t checkpoint_bytes)
        : spec_(spec), checkpoint_bytes_(checkpoint_bytes) {}

    const StateSpec& spec() const noexcept override { return spec_; }
    std::uint64_t arena_bytes() const noexcept override { return 0u; }
    std::uint64_t checkpoint_bytes() const noexcept override { return checkpoint_bytes_; }
    const void* device_view_ptr() const noexcept override { return nullptr; }
    void* raw_pool_ptr() noexcept override { return nullptr; }
    const void* raw_pool_ptr() const noexcept override { return nullptr; }

    Status initialize_sequence(SequenceSlotId, hipStream_t) override { return Status::make_ok(); }
    Status reset_sequence(SequenceSlotId, hipStream_t) override { return Status::make_ok(); }
    Status release_sequence(SequenceSlotId, hipStream_t) override { return Status::make_ok(); }
    Status copy_sequence_slot(SequenceSlotId, const IStatePool&, SequenceSlotId, hipStream_t) override {
        return Status::make_ok();
    }

    Status capture_checkpoint(SequenceSlotId, void*, hipStream_t) const override {
        return Status::unsupported("swa ring capture proxy requires active pool", __FILE__, __LINE__);
    }

    Status capture_checkpoint_at_boundary(SequenceSlotId,
                                          const IStatePool* active_pool,
                                          SequenceSlotId active_slot,
                                          std::uint32_t boundary,
                                          void* dst_checkpoint_buf,
                                          hipStream_t stream) const override {
        if (active_pool == nullptr || active_pool->spec().state_id != kStateIdSwaRing ||
            active_pool->raw_pool_ptr() == nullptr) {
            return Status::invalid_state("swa ring capture proxy missing active pool", __FILE__, __LINE__);
        }
        return static_cast<const SwaRingKvPool*>(active_pool->raw_pool_ptr())
            ->capture_checkpoint_at_boundary(active_slot, boundary, dst_checkpoint_buf, stream);
    }

    Status restore_checkpoint(SequenceSlotId, const void*, hipStream_t) override {
        return Status::unsupported("swa ring capture proxy cannot restore", __FILE__, __LINE__);
    }

    Result<std::unique_ptr<IStatePool>> create_capture_clone(gpu::GpuArena&, std::uint32_t) const override {
        return std::unique_ptr<IStatePool>{};
    }

    Result<std::unique_ptr<ISpecStateHistory>> create_spec_history(gpu::GpuArena&, std::uint32_t) const override {
        return std::unique_ptr<ISpecStateHistory>{};
    }

    Status shutdown() noexcept override { return Status::make_ok(); }

private:
    StateSpec spec_{};
    std::uint64_t checkpoint_bytes_ = 0u;
};

class SwaRingKvPoolAdapter final : public IStatePool {
public:
    explicit SwaRingKvPoolAdapter(SwaRingKvPool& borrowed) : borrowed_(&borrowed) {
        init_meta();
    }

    const StateSpec& spec() const noexcept override { return spec_; }
    std::uint64_t arena_bytes() const noexcept override {
        return borrowed_ != nullptr ? borrowed_->reserved_bytes() : 0u;
    }
    std::uint64_t checkpoint_bytes() const noexcept override {
        return borrowed_ != nullptr ? borrowed_->checkpoint_bytes() : 0u;
    }
    const void* device_view_ptr() const noexcept override {
        return borrowed_ != nullptr ? &view_cache_ : nullptr;
    }
    void* raw_pool_ptr() noexcept override { return borrowed_; }
    const void* raw_pool_ptr() const noexcept override { return borrowed_; }

    Status initialize_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->initialize(slot, stream);
    }

    Status reset_sequence(SequenceSlotId slot, hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->reset(slot, stream);
    }

    Status release_sequence(SequenceSlotId slot, hipStream_t) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->release(slot);
    }

    Status copy_sequence_slot(SequenceSlotId dst_slot,
                              const IStatePool& src,
                              SequenceSlotId src_slot,
                              hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        if (src.spec().state_id != kStateIdSwaRing || src.raw_pool_ptr() == nullptr) {
            return Status::invalid_argument("swa ring copy source mismatch", __FILE__, __LINE__);
        }
        return borrowed_->copy_slot_from(
            dst_slot, *static_cast<const SwaRingKvPool*>(src.raw_pool_ptr()), src_slot, stream);
    }

    Status capture_checkpoint(SequenceSlotId src_slot,
                              void* dst_checkpoint_buf,
                              hipStream_t stream) const override {
        return capture_checkpoint_at_boundary(
            src_slot, this, src_slot, 0xFFFFFFFFu, dst_checkpoint_buf, stream);
    }

    Status capture_checkpoint_at_boundary(SequenceSlotId src_slot,
                                          const IStatePool* active_pool,
                                          SequenceSlotId active_slot,
                                          std::uint32_t boundary,
                                          void* dst_checkpoint_buf,
                                          hipStream_t stream) const override {
        const SwaRingKvPool* pool = borrowed_;
        SequenceSlotId slot = src_slot;
        if (active_pool != nullptr &&
            active_pool->spec().state_id == kStateIdSwaRing &&
            active_pool->raw_pool_ptr() != nullptr) {
            pool = static_cast<const SwaRingKvPool*>(active_pool->raw_pool_ptr());
            slot = active_slot;
        }
        if (pool == nullptr) return Status::make_ok();
        return pool->capture_checkpoint_at_boundary(slot, boundary, dst_checkpoint_buf, stream);
    }

    Status restore_checkpoint(SequenceSlotId dst_slot,
                              const void* src_checkpoint_buf,
                              hipStream_t stream) override {
        return restore_checkpoint_at_boundary(dst_slot, 0xFFFFFFFFu, src_checkpoint_buf, stream);
    }

    Status restore_checkpoint_at_boundary(SequenceSlotId dst_slot,
                                          std::uint32_t boundary,
                                          const void* src_checkpoint_buf,
                                          hipStream_t stream) override {
        if (borrowed_ == nullptr) return Status::make_ok();
        return borrowed_->restore_checkpoint_at_boundary(dst_slot, boundary, src_checkpoint_buf, stream);
    }

    void normalize_checkpoint_for_tier(std::uint32_t boundary,
                                       void* checkpoint_buf) const noexcept override {
        if (borrowed_ == nullptr) return;
        borrowed_->normalize_checkpoint_for_tier(boundary, checkpoint_buf);
    }

    Result<std::unique_ptr<IStatePool>> create_capture_clone(
        gpu::GpuArena&,
        std::uint32_t capture_slots) const override {
        if (borrowed_ == nullptr || capture_slots == 0u) return std::unique_ptr<IStatePool>{};
        return std::unique_ptr<IStatePool>(
            std::make_unique<SwaRingCaptureProxyAdapter>(spec_, borrowed_->checkpoint_bytes()));
    }

    Result<std::unique_ptr<ISpecStateHistory>> create_spec_history(
        gpu::GpuArena&,
        std::uint32_t) const override {
        return std::unique_ptr<ISpecStateHistory>{};
    }

    Status shutdown() noexcept override {
        borrowed_ = nullptr;
        view_cache_ = {};
        return Status::make_ok();
    }

private:
    void init_meta() noexcept {
        if (borrowed_ == nullptr) return;
        view_cache_ = borrowed_->device_view();
        spec_.state_id = kStateIdSwaRing;
        spec_.debug_name = "swa_ring";
        spec_.trait = StateTrait::FixedSlotRecurrent;
        spec_.num_layers = borrowed_->num_swa_layers();
        spec_.bytes_per_sequence_slot = borrowed_->checkpoint_bytes();
        spec_.participates_in_prefix_cache = true;
        spec_.participates_in_spec_rollback = false;
        spec_.participates_in_kv_banker = false;
    }

    SwaRingKvPool* borrowed_ = nullptr;
    StateSpec spec_{};
    SwaRingKvPoolDeviceView view_cache_{};
};

}

SpecStateHistorySet::~SpecStateHistorySet() noexcept {
    (void)shutdown();
}

Status SpecStateHistorySet::add(std::unique_ptr<ISpecStateHistory> history) {
    if (history == nullptr) return Status::make_ok();
    const std::uint32_t id = history->state_id();
    for (auto& existing : histories_) {
        if (existing != nullptr && existing->state_id() == id) {
            existing = std::move(history);
            return Status::make_ok();
        }
    }
    histories_.push_back(std::move(history));
    return Status::make_ok();
}

ISpecStateHistory* SpecStateHistorySet::find(std::uint32_t state_id) noexcept {
    for (auto& h : histories_) {
        if (h != nullptr && h->state_id() == state_id) return h.get();
    }
    return nullptr;
}

const ISpecStateHistory* SpecStateHistorySet::find(std::uint32_t state_id) const noexcept {
    for (const auto& h : histories_) {
        if (h != nullptr && h->state_id() == state_id) return h.get();
    }
    return nullptr;
}

void SpecStateHistorySet::populate_spec_history_views(kernel::StateViewTable& table) const noexcept {
    for (const auto& h : histories_) {
        if (h != nullptr) table.bind_spec_history_view(h->state_id(), h->device_view_ptr());
    }
}

Status SpecStateHistorySet::restore_all(SequenceSlotId dst_slot,
                                        std::uint32_t row,
                                        hipStream_t stream) {
    for (auto& h : histories_) {
        if (h == nullptr) continue;
        Status st = h->restore_row(dst_slot, row, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status SpecStateHistorySet::shutdown() noexcept {
    Status first = Status::make_ok();
    for (auto it = histories_.rbegin(); it != histories_.rend(); ++it) {
        if (*it != nullptr) {
            const Status st = (*it)->shutdown();
            if (!st.ok() && first.ok()) first = st;
        }
    }
    histories_.clear();
    return first;
}

StatePoolSet::~StatePoolSet() noexcept {
    (void)shutdown();
}

Status StatePoolSet::add_pool(std::unique_ptr<IStatePool> pool) {
    if (pool == nullptr) {
        return Status::invalid_argument("StatePoolSet::add_pool received null", __FILE__, __LINE__);
    }
    const std::uint32_t id = pool->spec().state_id;
    for (auto& existing : pools_) {
        if (existing != nullptr && existing->spec().state_id == id) {
            existing = std::move(pool);
            return Status::make_ok();
        }
    }
    pools_.push_back(std::move(pool));
    return Status::make_ok();
}

void StatePoolSet::remove_pool(std::uint32_t state_id) noexcept {
    pools_.erase(
        std::remove_if(pools_.begin(), pools_.end(), [&](const auto& p) {
            return p != nullptr && p->spec().state_id == state_id;
        }),
        pools_.end());
}

IStatePool* StatePoolSet::find(std::uint32_t state_id) noexcept {
    for (auto& p : pools_) {
        if (p != nullptr && p->spec().state_id == state_id) return p.get();
    }
    return nullptr;
}

const IStatePool* StatePoolSet::find(std::uint32_t state_id) const noexcept {
    for (const auto& p : pools_) {
        if (p != nullptr && p->spec().state_id == state_id) return p.get();
    }
    return nullptr;
}

Status StatePoolSet::initialize_all(SequenceSlotId slot, hipStream_t stream) {
    for (auto& p : pools_) {
        if (p == nullptr) continue;
        Status st = p->initialize_sequence(slot, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status StatePoolSet::reset_all(SequenceSlotId slot, hipStream_t stream) {
    for (auto& p : pools_) {
        if (p == nullptr) continue;
        Status st = p->reset_sequence(slot, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status StatePoolSet::reset_where(SequenceSlotId slot,
                                 StateTrait trait,
                                 bool exclude_primary_gdn,
                                 hipStream_t stream) {
    for (auto& p : pools_) {
        if (p == nullptr) continue;
        if (p->spec().trait != trait) continue;
        if (exclude_primary_gdn && p->spec().state_id == kStateIdGdn) continue;
        Status st = p->reset_sequence(slot, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status StatePoolSet::release_all(SequenceSlotId slot, hipStream_t stream) {
    Status first = Status::make_ok();
    for (auto it = pools_.rbegin(); it != pools_.rend(); ++it) {
        if (*it == nullptr) continue;
        const Status st = (*it)->release_sequence(slot, stream);
        if (!st.ok() && first.ok()) first = st;
    }
    return first;
}

Status StatePoolSet::copy_all_slots(SequenceSlotId dst_slot,
                                    const StatePoolSet& src,
                                    SequenceSlotId src_slot,
                                    hipStream_t stream) {
    for (auto& dst_pool : pools_) {
        if (dst_pool == nullptr) continue;
        const IStatePool* src_pool = src.find(dst_pool->spec().state_id);
        if (src_pool == nullptr) continue;
        Status st = dst_pool->copy_sequence_slot(dst_slot, *src_pool, src_slot, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

std::size_t StatePoolSet::checkpoint_bundle_bytes() const noexcept {
    std::size_t total = 0u;
    for (const auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        total += align_256(static_cast<std::size_t>(p->checkpoint_bytes()));
    }
    return total;
}

CheckpointBundle StatePoolSet::make_checkpoint_layout(std::byte* base) const {
    CheckpointBundle bundle;
    bundle.base = base;
    std::size_t offset = 0u;
    for (const auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        const std::size_t bytes = static_cast<std::size_t>(p->checkpoint_bytes());
        if (bytes == 0u) continue;
        bundle.entries.push_back(CheckpointEntry{
            .state_id = p->spec().state_id,
            .offset = offset,
            .bytes = bytes,
        });
        offset += align_256(bytes);
    }
    bundle.total_bytes = offset;
    return bundle;
}

Status StatePoolSet::capture_all_checkpoints(SequenceSlotId slot,
                                             const CheckpointBundle& dst,
                                             hipStream_t stream) const {
    for (const auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        std::size_t bytes = 0u;
        std::byte* slice = dst.slice(p->spec().state_id, &bytes);
        if (bytes == 0u) continue;
        Status st = p->capture_checkpoint(slot, slice, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status StatePoolSet::capture_all_checkpoints_at_boundary(SequenceSlotId slot,
                                                         const StatePoolSet* active_pools,
                                                         SequenceSlotId active_slot,
                                                         std::uint32_t boundary,
                                                         const CheckpointBundle& dst,
                                                         hipStream_t stream) const {
    for (const auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        std::size_t bytes = 0u;
        std::byte* slice = dst.slice(p->spec().state_id, &bytes);
        if (bytes == 0u) continue;
        const IStatePool* active_match =
            active_pools != nullptr ? active_pools->find(p->spec().state_id) : nullptr;
        Status st = p->capture_checkpoint_at_boundary(
            slot, active_match, active_slot, boundary, slice, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status StatePoolSet::restore_all_checkpoints(SequenceSlotId slot,
                                             const CheckpointBundle& src,
                                             hipStream_t stream) {
    for (auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        std::size_t bytes = 0u;
        const std::byte* slice = src.slice(p->spec().state_id, &bytes);
        if (bytes == 0u) continue;
        Status st = p->restore_checkpoint(slot, slice, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status StatePoolSet::restore_all_checkpoints_at_boundary(SequenceSlotId slot,
                                                         std::uint32_t boundary,
                                                         const CheckpointBundle& src,
                                                         hipStream_t stream) {
    for (auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        std::size_t bytes = 0u;
        const std::byte* slice = src.slice(p->spec().state_id, &bytes);
        if (bytes == 0u) continue;
        Status st = p->restore_checkpoint_at_boundary(slot, boundary, slice, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

void StatePoolSet::normalize_checkpoints_for_tier(std::uint32_t boundary,
                                                  const CheckpointBundle& bundle) const noexcept {
    for (const auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        std::size_t bytes = 0u;
        std::byte* slice = bundle.slice(p->spec().state_id, &bytes);
        if (bytes == 0u || slice == nullptr) continue;
        p->normalize_checkpoint_for_tier(boundary, slice);
    }
}

Result<StatePoolSet> StatePoolSet::create_capture_clone_set(gpu::GpuArena& arena,
                                                            std::uint32_t capture_slots) const {
    StatePoolSet out;
    if (capture_slots == 0u) return out;
    for (const auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_prefix_cache) continue;
        if (p->spec().trait != StateTrait::FixedSlotRecurrent) continue;
        auto cloned = p->create_capture_clone(arena, capture_slots);
        if (!cloned.ok()) return cloned.status();
        if (cloned.value() != nullptr) {
            Status st = out.add_pool(cloned.release());
            if (!st.ok()) return st;
        }
    }
    return out;
}

Result<SpecStateHistorySet> StatePoolSet::create_spec_histories(
    gpu::GpuArena& arena,
    std::uint32_t max_verify_rows) const {
    SpecStateHistorySet out;
    if (max_verify_rows == 0u) return out;
    for (const auto& p : pools_) {
        if (p == nullptr || !p->spec().participates_in_spec_rollback) continue;
        auto hist = p->create_spec_history(arena, max_verify_rows);
        if (!hist.ok()) return hist.status();
        if (hist.value() != nullptr) {
            Status st = out.add(hist.release());
            if (!st.ok()) return st;
        }
    }
    return out;
}

void StatePoolSet::populate_device_views(kernel::StateViewTable& table) const noexcept {
    for (const auto& p : pools_) {
        if (p != nullptr) table.bind_device_view(p->spec().state_id, p->device_view_ptr());
    }
}

void StatePoolSet::populate_prefix_capture_views(kernel::StateViewTable& table) const noexcept {
    for (const auto& p : pools_) {
        if (p != nullptr) table.bind_prefix_capture_view(p->spec().state_id, p->device_view_ptr());
    }
}

Status StatePoolSet::shutdown() noexcept {
    Status first = Status::make_ok();
    for (auto it = pools_.rbegin(); it != pools_.rend(); ++it) {
        if (*it != nullptr) {
            const Status st = (*it)->shutdown();
            if (!st.ok() && first.ok()) first = st;
        }
    }
    pools_.clear();
    return first;
}

std::unique_ptr<IStatePool> wrap_paged_kv_pool(PagedKVPool& pool) {
    return std::make_unique<PagedKVPoolAdapter>(pool);
}

std::unique_ptr<IStatePool> wrap_gdn_state_pool(GdnStatePool& pool) {
    return std::make_unique<GdnStatePoolAdapter>(pool);
}

std::unique_ptr<IStatePool> wrap_qsa_state_pool(QsaKeyStatePool& pool) {
    return std::make_unique<QsaKeyStatePoolAdapter>(pool);
}

std::unique_ptr<IStatePool> wrap_ple_conv_state_pool(PleConvStatePool& pool) {
    return std::make_unique<PleConvStatePoolAdapter>(pool);
}

std::unique_ptr<IStatePool> wrap_swa_ring_kv_pool(SwaRingKvPool& pool) {
    return std::make_unique<SwaRingKvPoolAdapter>(pool);
}

Result<std::unique_ptr<IStatePool>> create_state_pool(const StateSpec& spec,
                                                      gpu::GpuArena& arena,
                                                      std::uint32_t max_sequences) {
    if (spec.state_id == kStateIdGdn && spec.typed_layout != nullptr) {
        const auto* layout = static_cast<const GdnStatePoolLayout*>(spec.typed_layout.get());
        auto created = GdnStatePool::create(arena, max_sequences, *layout);
        if (!created.ok()) return created.status();
        return std::unique_ptr<IStatePool>(std::make_unique<GdnStatePoolAdapter>(created.release()));
    }
    if (spec.state_id == kStateIdQsaKey && spec.typed_layout != nullptr) {
        const auto* layout = static_cast<const QsaKeyStatePoolLayout*>(spec.typed_layout.get());
        auto created = QsaKeyStatePool::create(arena, max_sequences, *layout);
        if (!created.ok()) return created.status();
        return std::unique_ptr<IStatePool>(std::make_unique<QsaKeyStatePoolAdapter>(created.release()));
    }
    if (spec.state_id == kStateIdPleConv && spec.typed_layout != nullptr) {
        const auto* layout = static_cast<const PleConvStatePoolLayout*>(spec.typed_layout.get());
        auto created = PleConvStatePool::create(arena, max_sequences, *layout);
        if (!created.ok()) return created.status();
        return std::unique_ptr<IStatePool>(std::make_unique<PleConvStatePoolAdapter>(created.release()));
    }
    return Status::unsupported("unsupported StateSpec for create_state_pool", __FILE__, __LINE__);
}

}
