#include <shelf/inference/state/paged_sequence_state.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <vector>

namespace shelf {
namespace state {

Result<PagedSequenceState> create_paged_sequence_state(
    SequenceSlotPool& seq_pool,
    GdnStatePool& recurrent_pool,
    PagedKVPool& kv_pool,
    uint32_t max_seq_len,
    hipStream_t stream,
    uint32_t ring_blocks, uint32_t pinned_ring_blocks) {

    uint32_t page_tokens = kv_pool.page_tokens();
    if (page_tokens == 0) {
        return Status::invalid_argument("page_tokens must be > 0", __FILE__, __LINE__);
    }

    uint32_t required_blocks = max_seq_len / page_tokens + (max_seq_len % page_tokens != 0u);

    uint32_t max_blocks_per_seq = seq_pool.max_blocks_per_sequence();
    if (required_blocks > max_blocks_per_seq) {
        return Status::invalid_argument(
            "required_blocks exceeds max_blocks_per_sequence", __FILE__, __LINE__);
    }

    ring_blocks = std::min(ring_blocks, max_blocks_per_seq);
    if (ring_blocks && kv_pool.sink_slots()) {
        const uint32_t st = kv_pool.dtype() == KVCacheDType::SR_KV
            ? kv_pool.sr_kv_format().sink_tokens
            : kv_pool.rotg4_format().sink_tokens;
        const auto protected_blocks = 1u + (st - 1u) / page_tokens;
        pinned_ring_blocks = std::max(pinned_ring_blocks, std::min(protected_blocks, ring_blocks));
    }
    if (pinned_ring_blocks > ring_blocks ||
        (pinned_ring_blocks != 0u && pinned_ring_blocks == ring_blocks && ring_blocks < max_blocks_per_seq)) {
        return Status::invalid_argument("invalid pinned KV ring prefix", __FILE__, __LINE__);
    }
    if (ring_blocks > kv_pool.num_pages()) {
        return Status::invalid_argument("ring_blocks exceeds the KV pool", __FILE__, __LINE__);
    }
    PagedSequenceState state;
    state.block_table.reserve(max_blocks_per_seq);
    std::vector<PageId> ring;
    ring.reserve(ring_blocks);

    auto handle_result = seq_pool.allocate_handle();
    if (!handle_result.ok()) return handle_result.status();

    const ::shelf::runtime::RequestHandle handle = handle_result.value();

    auto rollback = [&](Status cause, bool initialized) {
        const auto sync = hipStreamSynchronize(stream);
        for (auto it = ring.rbegin(); it != ring.rend(); ++it) (void)kv_pool.release(*it);
        if (initialized) (void)recurrent_pool.release(handle.slot);
        (void)seq_pool.release_handle(handle);
        if (sync != hipSuccess) {
            return Status::hip_error("sequence rollback sync", hipGetErrorString(sync), __FILE__, __LINE__);
        }
        return cause;
    };

    auto clear_st = seq_pool.clear_slot(handle.slot, stream);
    if (!clear_st.ok()) {
        (void)seq_pool.release_handle(handle);
        return clear_st;
    }

    state.slot = handle.slot;
    state.generation = handle.generation;
    state.position = 0;
    state.max_seq_len = max_seq_len;
    state.max_blocks_ = max_blocks_per_seq;
    state.kv_pool_ = &kv_pool;
    state.seq_pool_ = &seq_pool;
    state.recurrent_pool_ = &recurrent_pool;
    state.poisoned_ = false;

    auto init_result = recurrent_pool.initialize(state.slot, stream);
    if (!init_result.ok()) return rollback(init_result, false);

    if (ring_blocks != 0u) {
        state.ring_blocks_ = ring_blocks;
        if (kv_pool.is_tiered() && kv_pool.num_vram_free_pages() < ring_blocks) {
            auto demoted = kv_pool.demote_cached_vram_pages(
                ring_blocks - kv_pool.num_vram_free_pages(), stream);
            if (!demoted.ok()) return rollback(demoted.status(), true);
        }
        for (uint32_t i = 0; i < ring_blocks; ++i) {
            auto page = kv_pool.allocate();
            if (!page.ok()) {
                return rollback(page.status(), true);
            }
            ring.push_back(page.value());
            if (kv_pool.sink_slots()) {
                const uint32_t st_tok = kv_pool.dtype() == KVCacheDType::SR_KV
                    ? kv_pool.sr_kv_format().sink_tokens
                    : kv_pool.rotg4_format().sink_tokens;
                const bool protect = static_cast<std::size_t>(i) * page_tokens < st_tok;
                const Status st = protect ? kv_pool.ensure_sink_page(page.value(), stream)
                                          : kv_pool.clear_sink_device_if_dirty(page.value(), stream);
                if (!st.ok()) return rollback(st, true);
            }
        }
        if (kv_pool.has_pending_host_epoch_updates()) {
            auto st = kv_pool.sync_host_page_epochs(stream);
            if (!st.ok()) return rollback(st, true);
        }
        state.block_table.resize(max_blocks_per_seq);
        for (uint32_t i = 0; i < max_blocks_per_seq; ++i) {
            const uint32_t index = i < ring_blocks ? i :
                pinned_ring_blocks + (i - pinned_ring_blocks) % (ring_blocks - pinned_ring_blocks);
            state.block_table[i] = ring[index];
        }
        auto device_table = seq_pool.device_block_table(state.slot);
        const hipError_t err = hipMemcpyAsync(
            device_table.data<uint32_t>(), state.block_table.data(),
            static_cast<std::size_t>(max_blocks_per_seq) * sizeof(uint32_t),
            hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return rollback(Status::hip_error("ring block table upload", hipGetErrorString(err),
                                              __FILE__, __LINE__), true);
        }
    }

    return state;
}

Result<PagedSequenceState> create_paged_sequence_state(
    SequenceSlotPool& seq_pool,
    StatePoolSet& state_pools,
    PagedKVPool& kv_pool,
    uint32_t max_seq_len,
    hipStream_t stream,
    uint32_t ring_blocks) {
    uint32_t page_tokens = kv_pool.page_tokens();
    if (page_tokens == 0) {
        return Status::invalid_argument("page_tokens must be > 0", __FILE__, __LINE__);
    }
    if (ring_blocks != 0u && kv_pool.sink_slots() != 0u) {
        return Status::unsupported("RotG4 Sink-16 requires non-ring KV pages", __FILE__, __LINE__);
    }
    uint32_t required_blocks = (max_seq_len + page_tokens - 1) / page_tokens;
    uint32_t max_blocks_per_seq = seq_pool.max_blocks_per_sequence();
    if (required_blocks > max_blocks_per_seq) {
        return Status::invalid_argument("required_blocks exceeds max_blocks_per_sequence", __FILE__, __LINE__);
    }
    auto handle_result = seq_pool.allocate_handle();
    if (!handle_result.ok()) return handle_result.status();
    const ::shelf::runtime::RequestHandle handle = handle_result.value();
    auto clear_st = seq_pool.clear_slot(handle.slot, stream);
    if (!clear_st.ok()) {
        (void)seq_pool.release_handle(handle);
        return clear_st;
    }
    PagedSequenceState state;
    state.slot = handle.slot;
    state.generation = handle.generation;
    state.position = 0;
    state.max_seq_len = max_seq_len;
    state.max_blocks_ = max_blocks_per_seq;
    state.kv_pool_ = &kv_pool;
    state.seq_pool_ = &seq_pool;
    state.state_pools_ = &state_pools;
    if (auto* gdn_iface = state_pools.find(kStateIdGdn); gdn_iface != nullptr) {
        state.recurrent_pool_ = static_cast<GdnStatePool*>(gdn_iface->raw_pool_ptr());
    }
    state.poisoned_ = false;
    state.block_table.reserve(max_blocks_per_seq);
    auto init_result = state_pools.initialize_all(state.slot, stream);
    if (!init_result.ok()) {
        (void)seq_pool.release_handle(handle);
        return init_result;
    }
    if (ring_blocks != 0u) {
        if (ring_blocks > max_blocks_per_seq) ring_blocks = max_blocks_per_seq;
        state.ring_blocks_ = ring_blocks;
        if (ring_blocks > kv_pool.num_pages()) {
            (void)state_pools.release_all(state.slot, stream);
            (void)seq_pool.release_handle(handle);
            return Status::invalid_argument("ring_blocks exceeds the KV pool", __FILE__, __LINE__);
        }
        if (kv_pool.is_tiered() && kv_pool.num_vram_free_pages() < ring_blocks) {
            auto demoted = kv_pool.demote_cached_vram_pages(
                ring_blocks - kv_pool.num_vram_free_pages(), stream);
            if (!demoted.ok()) {
                (void)state_pools.release_all(state.slot, stream);
                (void)seq_pool.release_handle(handle);
                return demoted.status();
            }
        }
        std::vector<PageId> ring;
        ring.reserve(ring_blocks);
        Status acquire = Status::make_ok();
        for (uint32_t i = 0; i < ring_blocks; ++i) {
            auto page = kv_pool.allocate();
            if (!page.ok()) { acquire = page.status(); break; }
            ring.push_back(page.value());
        }
        if (!acquire.ok()) {
            for (PageId page : ring) (void)kv_pool.release(page);
            (void)state_pools.release_all(state.slot, stream);
            (void)seq_pool.release_handle(handle);
            return acquire;
        }
        if (kv_pool.is_tiered()) {
            Status epoch_st = kv_pool.sync_host_page_epochs(stream);
            if (!epoch_st.ok()) {
                for (PageId page : ring) (void)kv_pool.release(page);
                (void)state_pools.release_all(state.slot, stream);
                (void)seq_pool.release_handle(handle);
                return epoch_st;
            }
        }
        state.block_table.resize(max_blocks_per_seq);
        for (uint32_t i = 0; i < max_blocks_per_seq; ++i) state.block_table[i] = ring[i % ring_blocks];
        auto device_table = seq_pool.device_block_table(state.slot);
        const hipError_t err = hipMemcpyAsync(
            device_table.data<uint32_t>(), state.block_table.data(),
            static_cast<std::size_t>(max_blocks_per_seq) * sizeof(uint32_t),
            hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            for (PageId page : ring) (void)kv_pool.release(page);
            (void)state_pools.release_all(state.slot, stream);
            (void)seq_pool.release_handle(handle);
            return Status::hip_error("ring block table upload", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return state;
}

Status release_paged_sequence_state(PagedSequenceState& seq, hipStream_t stream) {
    if (!seq.is_allocated()) {
        return Status::invalid_argument("sequence state is not allocated", __FILE__, __LINE__);
    }

    if (seq.slot == kInvalidSlot) {
        return Status::invalid_argument("slot is invalid", __FILE__, __LINE__);
    }

    if (seq.kv_pool_ == nullptr || seq.seq_pool_ == nullptr) {
        return Status::invalid_state("sequence pool ownership is invalid", __FILE__, __LINE__);
    }

    for (PageId page : seq.block_table) {
        if (page == kInvalidPageId) {
            return Status::invalid_argument("invalid page id", __FILE__, __LINE__);
        }
        if (page >= seq.kv_pool_->num_pages()) {
            return Status::invalid_argument("page id out of range", __FILE__, __LINE__);
        }
    }

    seq.mark_poisoned();
    hipError_t sync_error = hipStreamSynchronize(stream);
    if (sync_error != hipSuccess) {
        return Status::hip_error("hipStreamSynchronize(stream)", hipGetErrorString(sync_error), __FILE__, __LINE__);
    }

    const ::shelf::runtime::RequestHandle handle = seq.request_handle();

    std::vector<PageId> unique_pages(seq.block_table.begin(), seq.block_table.end());
    std::sort(unique_pages.begin(), unique_pages.end());
    unique_pages.erase(std::unique(unique_pages.begin(), unique_pages.end()),
                       unique_pages.end());
    auto release_pages = seq.kv_pool_->release_many(unique_pages);
    if (!release_pages.ok()) return release_pages;

    seq.block_table.clear();
    if (seq.state_pools_ != nullptr) {
        auto release_all = seq.state_pools_->release_all(seq.slot, stream);
        if (!release_all.ok()) return release_all;
        seq.state_pools_ = nullptr;
    } else if (seq.recurrent_pool_ != nullptr) {
        auto release_recurrent = seq.recurrent_pool_->release(seq.slot);
        if (!release_recurrent.ok()) return release_recurrent;
        seq.recurrent_pool_ = nullptr;
    }

    auto release_slot = seq.seq_pool_->release_handle(handle);
    if (!release_slot.ok()) return release_slot;

    seq.slot = kInvalidSlot;
    seq.generation = 0u;
    seq.position = 0;
    seq.max_seq_len = 0;
    seq.block_table.clear();
    seq.kv_pool_ = nullptr;
    seq.seq_pool_ = nullptr;
    seq.recurrent_pool_ = nullptr;
    seq.state_pools_ = nullptr;
    seq.max_blocks_ = 0;
    seq.ring_blocks_ = 0;
    seq.evict_cursor_ = 0;

    return Status::make_ok();
}

Status reserve_sequence_append(
    PagedSequenceState& seq,
    uint32_t token_count,
    hipStream_t stream) {
    if (!seq.is_usable()) {
        return Status::invalid_argument("sequence state is not usable", __FILE__, __LINE__);
    }

    if (token_count == 0) {
        return Status::make_ok();
    }

    if (token_count > seq.max_seq_len - seq.position) {
        return Status::out_of_range("token_count exceeds max_seq_len", __FILE__, __LINE__);
    }

    const uint32_t page_tokens = seq.kv_pool_->page_tokens();
    if (page_tokens == 0) {
        return Status::invalid_state("page_tokens must be > 0", __FILE__, __LINE__);
    }

    const uint32_t end_position = seq.position + token_count;
    const uint32_t required_blocks =
        1u + (end_position - 1u) / page_tokens;

    const std::size_t current_blocks = seq.block_table.size();
    if (required_blocks < current_blocks) {
        return Status::make_ok();
    }

    const uint32_t new_blocks = required_blocks - static_cast<uint32_t>(current_blocks);
    if (new_blocks == 0) {
        return Status::make_ok();
    }

    if (required_blocks > seq.max_blocks_) {
        return Status::out_of_range(
            "required_blocks exceeds max_blocks_per_sequence", __FILE__, __LINE__);
    }

    if (seq.kv_pool_->is_tiered() && !seq.is_ring()) {
        const uint32_t vram_pages = seq.kv_pool_->vram_num_pages();
        const uint32_t sink_pages = std::min<uint32_t>(
            static_cast<uint32_t>((static_cast<uint64_t>(seq.kv_pool_->vram_sink_tokens()) + page_tokens - 1u) / page_tokens),
            vram_pages / 4u);
        const uint32_t headroom = std::min<uint32_t>(512u, vram_pages / 8u);
        const uint32_t hot_recent =
            (vram_pages > sink_pages + headroom) ? (vram_pages - sink_pages - headroom) : 0u;
        const uint32_t cur_blocks = static_cast<uint32_t>(seq.block_table.size());
        uint32_t vram_free = seq.kv_pool_->num_vram_free_pages();
        if (vram_free < new_blocks) {
            auto demoted = seq.kv_pool_->demote_cached_vram_pages(new_blocks - vram_free, stream);
            if (!demoted.ok()) return demoted.status();
            vram_free = seq.kv_pool_->num_vram_free_pages();
        }
        uint32_t evict_end = 0u;
        if (required_blocks > sink_pages + hot_recent) {
            evict_end = std::min<uint32_t>(required_blocks - hot_recent, cur_blocks);
        }
        if (vram_free < new_blocks && cur_blocks > sink_pages + 1u) {
            const uint32_t shortage = new_blocks - vram_free;
            const uint32_t evict_start_cur = std::max<uint32_t>(seq.evict_cursor_, sink_pages);
            const uint32_t max_safe_end = cur_blocks - 1u;
            const uint32_t pressure_end = std::min<uint32_t>(evict_start_cur + shortage, max_safe_end);
            if (pressure_end > evict_end) {
                evict_end = pressure_end;
            }
        }
        const uint32_t evict_start = std::max<uint32_t>(seq.evict_cursor_, sink_pages);
        if (evict_start < evict_end) {
            std::vector<std::pair<PageId, PageId>> pairs;
            std::vector<uint32_t> indices;
            pairs.reserve(evict_end - evict_start);
            indices.reserve(evict_end - evict_start);
            uint32_t new_cursor = evict_start;
            bool cursor_blocked = false;
            for (uint32_t idx = evict_start; idx < evict_end; ++idx) {
                const PageId pg = seq.block_table[idx];
                if (pg >= vram_pages || seq.kv_pool_->page_sink_slot(pg) != kInvalidSinkSlot) {
                    if (!cursor_blocked) new_cursor = idx + 1u;
                    continue;
                }
                if (!seq.kv_pool_->is_evictable_vram(pg)) {
                    cursor_blocked = true;
                    continue;
                }
                auto host_res = seq.kv_pool_->allocate_host();
                if (!host_res.ok()) {
                    cursor_blocked = true;
                    break;
                }
                pairs.emplace_back(pg, host_res.release());
                indices.push_back(idx);
                if (!cursor_blocked) new_cursor = idx + 1u;
            }
            if (!pairs.empty()) {
                Status ev_st = seq.kv_pool_->evict_pages_to_host(pairs, stream);
                if (!ev_st.ok()) {
                    for (const auto& p : pairs) (void)seq.kv_pool_->release(p.second);
                    return ev_st;
                }
                for (std::size_t k = 0; k < pairs.size(); ++k) {
                    seq.block_table[indices[k]] = pairs[k].second;
                }
                const uint32_t dirty_lo = indices.front();
                const uint32_t dirty_hi = indices.back() + 1u;
                auto device_table = seq.seq_pool_->device_block_table(seq.slot);
                const hipError_t uerr = hipMemcpyAsync(
                    device_table.data<uint32_t>() + dirty_lo,
                    seq.block_table.data() + dirty_lo,
                    static_cast<std::size_t>(dirty_hi - dirty_lo) * sizeof(uint32_t),
                    hipMemcpyHostToDevice,
                    stream);
                if (uerr != hipSuccess) {
                    for (std::size_t k = 0; k < pairs.size(); ++k) {
                        seq.block_table[indices[k]] = pairs[k].first;
                        (void)seq.kv_pool_->release(pairs[k].second);
                    }
                    return Status::hip_error("reserve_sequence_append evict block table upload",
                                             hipGetErrorString(uerr), __FILE__, __LINE__);
                }
                for (const auto& p : pairs) {
                    if (seq.kv_pool_->cache_refs(p.first) != 0u) {
                        Status mig_st = seq.kv_pool_->migrate_active_cache_refs(p.first, p.second);
                        if (!mig_st.ok()) return mig_st;
                    }
                    (void)seq.kv_pool_->release(p.first);
                }
            }
            seq.evict_cursor_ = new_cursor;
        }
    }

    if (new_blocks > seq.kv_pool_->num_free_pages()) {
        return Status::insufficient_memory(
            "not enough free pages for chunk", __FILE__, __LINE__);
    }

    const std::size_t old_size = seq.block_table.size();
    for (uint32_t i = 0; i < new_blocks; ++i) {
        auto page_result = seq.kv_pool_->allocate();
        if (!page_result.ok()) {
            for (std::size_t j = old_size; j < seq.block_table.size(); ++j) {
                seq.kv_pool_->release(seq.block_table[j]);
            }
            seq.block_table.resize(old_size);
            return page_result.status();
        }
        seq.block_table.push_back(page_result.release());
    }
    if (seq.kv_pool_->dtype() == KVCacheDType::ROTG4 ||
        seq.kv_pool_->dtype() == KVCacheDType::SR_KV) {
        const uint32_t sink_tokens = seq.kv_pool_->dtype() == KVCacheDType::SR_KV
            ? seq.kv_pool_->sr_kv_format().sink_tokens
            : seq.kv_pool_->rotg4_format().sink_tokens;
        for (std::size_t idx = old_size; idx < seq.block_table.size(); ++idx) {
            const auto page = seq.block_table[idx];
            Status sink_st = idx * static_cast<std::size_t>(page_tokens) < sink_tokens
                ? seq.kv_pool_->ensure_sink_page(page, stream)
                : seq.kv_pool_->clear_sink_device_if_dirty(page, stream);
            if (!sink_st.ok()) {
                for (std::size_t j = old_size; j < seq.block_table.size(); ++j) {
                    seq.kv_pool_->release(seq.block_table[j]);
                }
                seq.block_table.resize(old_size);
                return sink_st;
            }
        }
    }
    auto device_table = seq.seq_pool_->device_block_table(seq.slot);
    hipError_t err = hipMemcpyAsync(
        device_table.data<uint32_t>() + old_size,
        seq.block_table.data() + old_size,
        new_blocks * sizeof(uint32_t),
        hipMemcpyHostToDevice,
        stream);
    if (err != hipSuccess) {
        for (std::size_t j = old_size; j < seq.block_table.size(); ++j) {
            seq.kv_pool_->release(seq.block_table[j]);
        }
        seq.block_table.resize(old_size);
        return Status::hip_error(
            "reserve_sequence_append hipMemcpyAsync",
            hipGetErrorString(err),
            __FILE__, __LINE__);
    }
    if (seq.kv_pool_->has_pending_host_epoch_updates()) {
        Status est = seq.kv_pool_->sync_host_page_epochs(stream);
        if (!est.ok()) {
            auto rb = rollback_sequence_append(seq, static_cast<uint32_t>(old_size), stream);
            return rb.ok() ? est : rb;
        }
    }

    return Status::make_ok();
}

Status rollback_sequence_append(
    PagedSequenceState& seq,
    uint32_t old_block_count,
    hipStream_t stream) {
    if (!seq.is_allocated()) {
        return Status::invalid_argument("sequence state is not allocated", __FILE__, __LINE__);
    }

    if (seq.seq_pool_ == nullptr || seq.kv_pool_ == nullptr) {
        return Status::invalid_state("sequence pool ownership is invalid", __FILE__, __LINE__);
    }

    if (old_block_count > seq.block_table.size()) {
        return Status::out_of_range("old_block_count exceeds block_table", __FILE__, __LINE__);
    }

    if (seq.is_ring()) {
        return Status::make_ok();
    }

    if (old_block_count == seq.block_table.size()) {
        return Status::make_ok();
    }

    const uint32_t new_block_count = static_cast<uint32_t>(seq.block_table.size());

    Status first_error = seq.seq_pool_->clear_blocks(
        seq.slot, old_block_count, new_block_count - old_block_count, stream);

    for (std::size_t i = old_block_count; i < seq.block_table.size(); ++i) {
        auto st = seq.kv_pool_->release(seq.block_table[i]);
        if (!st.ok() && first_error.ok()) {
            first_error = st;
        }
    }

    seq.block_table.resize(old_block_count);
    if (seq.evict_cursor_ > old_block_count) {
        seq.evict_cursor_ = old_block_count;
    }

    if (!first_error.ok()) {
        seq.mark_poisoned();
        return first_error;
    }

    return Status::make_ok();
}

Status import_sequence_block_table(
    PagedSequenceState& dst,
    const PagedSequenceState& src,
    hipStream_t stream) {
    if (!dst.is_allocated() || !src.is_allocated()) {
        return Status::invalid_argument("sequence state is not allocated", __FILE__, __LINE__);
    }
    if (dst.seq_pool_ == nullptr || dst.kv_pool_ == nullptr) {
        return Status::invalid_state("sequence pool ownership is invalid", __FILE__, __LINE__);
    }
    if (dst.block_table.size() > src.block_table.size()) {
        Status st = rollback_sequence_append(
            dst, static_cast<uint32_t>(src.block_table.size()), stream);
        if (!st.ok()) return st;
    }
    const std::size_t old_size = dst.block_table.size();
    std::vector<std::pair<PageId, PageId>> migrated_pairs;
    std::vector<uint32_t> migrated_indices;
    for (std::size_t i = 0; i < old_size; ++i) {
        if (dst.block_table[i] == src.block_table[i]) continue;
        if (dst.kv_pool_->is_tiered() &&
            dst.block_table[i] < dst.kv_pool_->vram_num_pages() &&
            src.block_table[i] >= dst.kv_pool_->vram_num_pages() &&
            src.block_table[i] < dst.kv_pool_->num_pages() &&
            dst.kv_pool_->is_evictable_vram(dst.block_table[i])) {
            Status adopt_st = dst.kv_pool_->adopt(src.block_table[i]);
            if (!adopt_st.ok()) {
                for (const auto& p : migrated_pairs) (void)dst.kv_pool_->release(p.second);
                return adopt_st;
            }
            migrated_pairs.emplace_back(dst.block_table[i], src.block_table[i]);
            migrated_indices.push_back(static_cast<uint32_t>(i));
            continue;
        }
        for (const auto& p : migrated_pairs) (void)dst.kv_pool_->release(p.second);
        return Status::invalid_state(
            "mirror block table diverged from source", __FILE__, __LINE__);
    }
    if (!migrated_pairs.empty()) {
        Status ev_st = dst.kv_pool_->evict_pages_to_host(migrated_pairs, stream);
        if (!ev_st.ok()) {
            for (const auto& p : migrated_pairs) (void)dst.kv_pool_->release(p.second);
            return ev_st;
        }
        for (std::size_t k = 0; k < migrated_pairs.size(); ++k) {
            dst.block_table[migrated_indices[k]] = migrated_pairs[k].second;
        }
        const uint32_t dirty_lo = migrated_indices.front();
        const uint32_t dirty_hi = migrated_indices.back() + 1u;
        auto device_table = dst.seq_pool_->device_block_table(dst.slot);
        const hipError_t uerr = hipMemcpyAsync(
            device_table.data<uint32_t>() + dirty_lo,
            dst.block_table.data() + dirty_lo,
            static_cast<std::size_t>(dirty_hi - dirty_lo) * sizeof(uint32_t),
            hipMemcpyHostToDevice, stream);
        if (uerr != hipSuccess) {
            for (std::size_t k = 0; k < migrated_pairs.size(); ++k) {
                dst.block_table[migrated_indices[k]] = migrated_pairs[k].first;
                (void)dst.kv_pool_->release(migrated_pairs[k].second);
            }
            return Status::hip_error("import_sequence_block_table evict upload",
                                     hipGetErrorString(uerr), __FILE__, __LINE__);
        }
        for (const auto& p : migrated_pairs) {
            if (dst.kv_pool_->cache_refs(p.first) != 0u) {
                Status mig_st = dst.kv_pool_->migrate_active_cache_refs(p.first, p.second);
                if (!mig_st.ok()) return mig_st;
            }
            (void)dst.kv_pool_->release(p.first);
        }
        dst.evict_cursor_ = src.evict_cursor_;
    }
    if (old_size == src.block_table.size()) {
        if (dst.kv_pool_->has_pending_host_epoch_updates()) {
            Status est = dst.kv_pool_->sync_host_page_epochs(stream);
            if (!est.ok()) return est;
        }
        return Status::make_ok();
    }

    for (std::size_t i = old_size; i < src.block_table.size(); ++i) {
        Status st = dst.kv_pool_->adopt(src.block_table[i]);
        if (!st.ok()) {
            for (std::size_t j = old_size; j < dst.block_table.size(); ++j) {
                (void)dst.kv_pool_->release(dst.block_table[j]);
            }
            dst.block_table.resize(old_size);
            return st;
        }
        dst.block_table.push_back(src.block_table[i]);
    }
    if (dst.kv_pool_->dtype() == KVCacheDType::ROTG4 ||
        dst.kv_pool_->dtype() == KVCacheDType::SR_KV) {
        const uint32_t sink_tokens = dst.kv_pool_->dtype() == KVCacheDType::SR_KV
            ? dst.kv_pool_->sr_kv_format().sink_tokens
            : dst.kv_pool_->rotg4_format().sink_tokens;
        const uint32_t pt = dst.kv_pool_->page_tokens();
        for (std::size_t i = old_size; i < dst.block_table.size(); ++i) {
            const auto page = dst.block_table[i];
            Status sink_st = i * static_cast<std::size_t>(pt) < sink_tokens
                ? dst.kv_pool_->ensure_sink_page(page, stream)
                : dst.kv_pool_->clear_sink_device_if_dirty(page, stream);
            if (!sink_st.ok()) {
                for (std::size_t j = old_size; j < dst.block_table.size(); ++j) {
                    (void)dst.kv_pool_->release(dst.block_table[j]);
                }
                dst.block_table.resize(old_size);
                return sink_st;
            }
        }
    }

    auto device_table = dst.seq_pool_->device_block_table(dst.slot);
    hipError_t err = hipMemcpyAsync(
        device_table.data<uint32_t>() + old_size,
        dst.block_table.data() + old_size,
        (dst.block_table.size() - old_size) * sizeof(uint32_t),
        hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        for (std::size_t j = old_size; j < dst.block_table.size(); ++j) {
            (void)dst.kv_pool_->release(dst.block_table[j]);
        }
        dst.block_table.resize(old_size);
        return Status::hip_error(
            "import_sequence_block_table hipMemcpyAsync", hipGetErrorString(err),
            __FILE__, __LINE__);
    }
    if (dst.kv_pool_->has_pending_host_epoch_updates()) {
        Status est = dst.kv_pool_->sync_host_page_epochs(stream);
        if (!est.ok()) {
            auto rb = rollback_sequence_append(dst, static_cast<uint32_t>(old_size), stream);
            return rb.ok() ? est : rb;
        }
    }
    return Status::make_ok();
}

Status validate_sequence_append_commit(
    const PagedSequenceState& seq,
    ::shelf::runtime::RequestHandle expected_handle,
    uint32_t committed_tokens) {

    if (!seq.is_usable()) {
        return Status::invalid_state("sequence state is not usable", __FILE__, __LINE__);
    }

    if (!::shelf::runtime::request_handle_equal(seq.request_handle(), expected_handle)) {
        return Status::invalid_state(
            "stale request handle during sequence commit", __FILE__, __LINE__);
    }

    if (committed_tokens == 0u) {
        return Status::invalid_argument(
            "committed_tokens must be > 0", __FILE__, __LINE__);
    }

    if (committed_tokens > seq.max_seq_len - seq.position) {
        return Status::out_of_range(
            "sequence commit exceeds max_seq_len", __FILE__, __LINE__);
    }

    return Status::make_ok();
}

Status PagedSequenceState::append_pages(
    std::span<const PageId> pages,
    std::span<const uint8_t> owned,
    hipStream_t stream) {
    if (!is_usable()) {
        return Status::invalid_argument("sequence state is not usable", __FILE__, __LINE__);
    }
    if (seq_pool_ == nullptr || kv_pool_ == nullptr) {
        return Status::invalid_state("sequence pool ownership is invalid", __FILE__,
                                     __LINE__);
    }
    if (pages.size() != owned.size()) {
        return Status::invalid_argument("append_pages size mismatch", __FILE__, __LINE__);
    }
    if (pages.size() > max_blocks_ - block_table.size()) {
        return Status::out_of_range("append_pages exceeds max_blocks", __FILE__,
                                    __LINE__);
    }
    const std::size_t old_size = block_table.size();
    const auto undo = [&]() {
        for (std::size_t j = old_size; j < block_table.size(); ++j) {
            if (!owned[j - old_size]) (void)kv_pool_->release(block_table[j]);
        }
        block_table.resize(old_size);
    };
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const PageId page = pages[i];
        if (page >= kv_pool_->num_pages()) {
            undo();
            return Status::invalid_argument("append_pages page out of range", __FILE__, __LINE__);
        }
        const Status st = owned[i] ? kv_pool_->clear_sink_device_if_dirty(page, stream)
                                   : kv_pool_->attach(page);
        if (!st.ok()) {
            undo();
            return st;
        }
        block_table.push_back(page);
    }
    if (kv_pool_->has_pending_host_epoch_updates()) {
        Status st = kv_pool_->sync_host_page_epochs(stream);
        if (!st.ok()) {
            undo();
            return st;
        }
    }
    auto device_table = seq_pool_->device_block_table(slot);
    const hipError_t err = hipMemcpyAsync(
        device_table.data<uint32_t>() + old_size,
        block_table.data() + old_size,
        pages.size() * sizeof(uint32_t),
        hipMemcpyHostToDevice,
        stream);
    if (err != hipSuccess) {
        undo();
        return Status::hip_error("append_pages hipMemcpyAsync", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (kv_pool_->is_tiered()) {
        const uint32_t vram_pages = kv_pool_->vram_num_pages();
        while (evict_cursor_ < block_table.size() && block_table[evict_cursor_] >= vram_pages) {
            ++evict_cursor_;
        }
    }
    return Status::make_ok();
}

Status commit_sequence_append(
    PagedSequenceState& seq,
    ::shelf::runtime::RequestHandle expected_handle,
    uint32_t committed_tokens) {
    auto st = validate_sequence_append_commit(seq, expected_handle, committed_tokens);
    if (!st.ok()) {
        return st;
    }

    seq.position += committed_tokens;

    return Status::make_ok();
}

void runtime_install_sequence_state(
    PagedSequenceState& dst,
    PagedSequenceState&& src) {
    if (dst.is_allocated()) {
        return;
    }
    dst.slot = std::exchange(src.slot, kInvalidSlot);
    dst.generation = std::exchange(src.generation, 0u);
    dst.position = std::exchange(src.position, 0);
    dst.max_seq_len = std::exchange(src.max_seq_len, 0);
    dst.block_table = std::move(src.block_table);
    dst.kv_pool_ = std::exchange(src.kv_pool_, nullptr);
    dst.seq_pool_ = std::exchange(src.seq_pool_, nullptr);
    dst.recurrent_pool_ = std::exchange(src.recurrent_pool_, nullptr);
    dst.state_pools_ = std::exchange(src.state_pools_, nullptr);
    dst.max_blocks_ = std::exchange(src.max_blocks_, 0);
    dst.ring_blocks_ = std::exchange(src.ring_blocks_, 0);
    dst.evict_cursor_ = std::exchange(src.evict_cursor_, 0);
    dst.poisoned_ = std::exchange(src.poisoned_, false);
}

}
}
