#include <shelf/runtime/local_runtime.h>

namespace shelf {
namespace runtime {

LocalRuntime::~LocalRuntime() noexcept {
    if (device_id_ >= 0) {
        auto scope = gpu::ScopedDevice::create(device_id_);
        (void)scope;
        (void)shutdown();
        return;
    }
    (void)shutdown();
}

void LocalRuntime::bind(int device_id, hipStream_t stream, gpu::GpuArena& arena) {
    device_id_ = device_id;
    stream_ = stream;
    arena_ = &arena;
}

Status LocalRuntime::create_state_pools(std::uint32_t max_sequences,
                                        std::uint32_t max_blocks_per_sequence,
                                        const state::GdnStatePoolLayout& gdn_layout) {
    if (arena_ == nullptr || stream_ == nullptr) {
        return Status::invalid_state("local runtime has no arena or stream", __FILE__,
                                     __LINE__);
    }
    if (sequence_pool_.has_value() || gdn_pool_.has_value()) {
        return Status::invalid_state("local runtime state pools already exist", __FILE__,
                                     __LINE__);
    }
    auto sequence =
        SequenceSlotPool::create(*arena_, max_sequences, max_blocks_per_sequence);
    if (!sequence.ok()) return sequence.status();
    sequence_pool_.emplace(sequence.release());
    auto gdn = GdnStatePool::create(*arena_, max_sequences, gdn_layout);
    if (!gdn.ok()) {
        sequence_pool_.reset();
        return gdn.status();
    }
    gdn_pool_.emplace(gdn.release());
    Status reg = state_pools_.add_pool(state::wrap_gdn_state_pool(*gdn_pool_));
    if (!reg.ok()) {
        gdn_pool_.reset();
        sequence_pool_.reset();
        return reg;
    }
    return Status::make_ok();
}

Status LocalRuntime::create_kv_pool(std::uint32_t physical_pages, std::uint32_t page_tokens,
                                    std::uint32_t num_attention_layers,
                                    std::uint32_t kv_heads, std::uint32_t head_dim,
                                    kernel::KVCacheDType dtype,
                                    kernel::RotG4KVCacheFormat rotg4_format,
                                    std::uint32_t host_pages,
                                    std::uint32_t far_lru_slots_per_layer,
                                    std::uint32_t vram_sink_tokens,
                                    kernel::SrKVCacheFormat sr_kv_format) {
    if (arena_ == nullptr) {
        return Status::invalid_state("local runtime has no arena", __FILE__, __LINE__);
    }
    state_pools_.remove_pool(state::kStateIdKvCache);
    kv_pool_.reset();
    auto result = PagedKVPool::create(*arena_, physical_pages, page_tokens,
                                      num_attention_layers, kv_heads, head_dim, dtype,
                                      rotg4_format, host_pages, far_lru_slots_per_layer,
                                      vram_sink_tokens, sr_kv_format);
    if (!result.ok()) return result.status();
    kv_pool_.emplace(result.release());
    Status reg = state_pools_.add_pool(state::wrap_paged_kv_pool(*kv_pool_));
    if (!reg.ok()) {
        kv_pool_.reset();
        return reg;
    }
    return Status::make_ok();
}

Status LocalRuntime::create_executor(ExecutorPlan&& plan) {
    if (executor_ready_) {
        return Status::invalid_state("local runtime executor already exists", __FILE__,
                                     __LINE__);
    }
    if (!sequence_pool_.has_value() || !gdn_pool_.has_value() || !kv_pool_.has_value()) {
        return Status::invalid_state("local runtime pools must exist before the executor",
                                     __FILE__, __LINE__);
    }
    auto created = create_executor_from_plan(std::move(plan), *sequence_pool_, *gdn_pool_,
                                            *kv_pool_, *arena_);
    if (!created.ok()) return created.status();
    executor_ = created.release();
    executor_ready_ = true;
    return Status::make_ok();
}

Status LocalRuntime::shutdown() noexcept {
    Status first = Status::make_ok();
    if (executor_ready_) {
        Status st = executor_shutdown(executor_);
        if (!st.ok() && first.ok()) first = st;
        executor_ready_ = false;
    }
    {
        const Status st = state_pools_.shutdown();
        if (!st.ok() && first.ok()) first = st;
    }
    kv_pool_.reset();
    gdn_pool_.reset();
    sequence_pool_.reset();
    plan_ = MemoryPlanReport{};
    return first;
}

}
}
