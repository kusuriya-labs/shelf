#include <shelf/models/mistral5/slot_pool.h>

#include <algorithm>
#include <numeric>

namespace shelf::mistral5 {

Status SlotPagePool::init(
    std::uint32_t max_slots,
    std::uint32_t max_seq_len,
    std::uint32_t page_size,
    std::uint32_t dcp_world,
    std::uint32_t total_local_pages_per_rank) {
    if (max_slots == 0u || max_slots > kMistral5MaxConcurrentRequests) {
        return Status::invalid_argument("mistral5: max_concurrent_requests must be in 1..16", __FILE__, __LINE__);
    }
    if (max_seq_len == 0u || page_size == 0u || (page_size & (page_size - 1u)) != 0u) {
        return Status::invalid_argument("mistral5: invalid slot pool sequence/page size", __FILE__, __LINE__);
    }
    if (dcp_world == 0u || dcp_world > kMaxTpRanks) {
        return Status::invalid_argument("mistral5: invalid slot pool dcp_world", __FILE__, __LINE__);
    }
    const std::uint32_t local_max_len = dcp_local_max_seq_len(max_seq_len, dcp_world, page_size);
    const std::uint32_t per_slot = std::max(1u, (local_max_len + page_size - 1u) / page_size);
    if (total_local_pages_per_rank < per_slot) {
        return Status::invalid_argument("mistral5: local page pool smaller than one full sequence", __FILE__, __LINE__);
    }
    max_slots_ = max_slots;
    max_seq_len_ = max_seq_len;
    page_size_ = page_size;
    dcp_world_ = dcp_world;
    total_local_pages_ = total_local_pages_per_rank;
    max_local_pages_per_slot_ = per_slot;
    slots_.assign(max_slots_, SlotState{});
    reset_all();
    return Status::make_ok();
}

void SlotPagePool::reset_all() {
    active_slots_ = 0u;
    for (auto& s : slots_) {
        s = SlotState{};
    }
    for (std::uint32_t r = 0u; r < kMaxTpRanks; ++r) {
        free_pages_[r].clear();
        used_local_pages_[r] = 0u;
        dirty_[r] = true;
        if (r < dcp_world_) {
            free_pages_[r].resize(total_local_pages_);
            for (std::uint32_t p = 0u; p < total_local_pages_; ++p) {
                free_pages_[r][p] = static_cast<std::int32_t>(total_local_pages_ - 1u - p);
            }
        }
    }
}

std::uint32_t SlotPagePool::needed_local_pages(std::uint32_t global_len, std::uint32_t rank) const noexcept {
    if (global_len == 0u) return 0u;
    const std::uint32_t local_valid = dcp_local_valid_len(global_len, rank, dcp_world_, page_size_);
    return (local_valid + page_size_ - 1u) / page_size_;
}

bool SlotPagePool::banker_safe_with_extra(
    std::uint32_t extra_prompt_len,
    std::uint32_t extra_max_new) const noexcept {
    std::array<std::uint32_t, kMaxTpRanks> reserved{};
    for (const auto& s : slots_) {
        if (!s.active) continue;
        const std::uint32_t base_len = std::max(s.seq_len, s.prompt_len);
        const std::uint32_t remaining_gen =
            s.max_new_tokens > s.generated_tokens ? (s.max_new_tokens - s.generated_tokens) : 0u;
        const std::uint32_t max_len = std::min(max_seq_len_, base_len + remaining_gen + kMistral5MaxMtpDepth);
        for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
            reserved[r] += std::max(
                static_cast<std::uint32_t>(s.local_pages[r].size()),
                needed_local_pages(max_len, r));
        }
    }
    if (extra_prompt_len > 0u) {
        const std::uint32_t max_len = std::min(max_seq_len_, extra_prompt_len + extra_max_new + kMistral5MaxMtpDepth);
        for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
            reserved[r] += needed_local_pages(max_len, r);
        }
    }
    for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
        if (reserved[r] > total_local_pages_) return false;
    }
    return true;
}

bool SlotPagePool::can_admit(std::uint32_t prompt_len, std::uint32_t max_new_tokens) const noexcept {
    if (active_slots_ >= max_slots_ || prompt_len == 0u || max_new_tokens == 0u) return false;
    if (prompt_len > max_seq_len_ || max_new_tokens > max_seq_len_ - prompt_len) return false;
    return banker_safe_with_extra(prompt_len, max_new_tokens);
}

Result<std::uint32_t> SlotPagePool::acquire_slot(std::uint32_t prompt_len, std::uint32_t max_new_tokens) {
    if (prompt_len == 0u || max_new_tokens == 0u ||
        prompt_len > max_seq_len_ || max_new_tokens > max_seq_len_ - prompt_len) {
        return Status::invalid_argument("mistral5: invalid prompt or max_new_tokens for slot", __FILE__, __LINE__);
    }
    if (!can_admit(prompt_len, max_new_tokens)) {
        return Status::insufficient_memory("mistral5: no free slot or page budget", __FILE__, __LINE__);
    }
    std::uint32_t chosen = max_slots_;
    for (std::uint32_t s = 0u; s < max_slots_; ++s) {
        if (!slots_[s].active) {
            chosen = s;
            break;
        }
    }
    if (chosen >= max_slots_) {
        return Status::insufficient_memory("mistral5: no free slot available", __FILE__, __LINE__);
    }
    auto& st = slots_[chosen];
    st = SlotState{};
    st.active = true;
    st.prompt_len = prompt_len;
    st.max_new_tokens = max_new_tokens;
    ++active_slots_;
    Status est = ensure_pages(chosen, prompt_len);
    if (!est.ok()) {
        (void)release_slot(chosen);
        return est;
    }
    return chosen;
}

Status SlotPagePool::ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len) {
    if (slot_id >= max_slots_ || !slots_[slot_id].active) {
        return Status::invalid_argument("mistral5: ensure_pages on inactive slot", __FILE__, __LINE__);
    }
    if (required_global_len > max_seq_len_) {
        return Status::invalid_argument("mistral5: sequence exceeds max_seq_len", __FILE__, __LINE__);
    }
    auto& st = slots_[slot_id];
    for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
        const std::uint32_t need = needed_local_pages(required_global_len, r);
        const std::uint32_t have = static_cast<std::uint32_t>(st.local_pages[r].size());
        if (need > have && (need - have) > free_pages_[r].size()) {
            return Status::insufficient_memory("mistral5: KV/DSA page pool exhausted", __FILE__, __LINE__);
        }
    }
    for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
        const std::uint32_t need = needed_local_pages(required_global_len, r);
        auto& tbl = st.local_pages[r];
        if (need > tbl.size()) {
            while (tbl.size() < need) {
                const std::int32_t page = free_pages_[r].back();
                free_pages_[r].pop_back();
                tbl.push_back(page);
                ++used_local_pages_[r];
            }
            dirty_[r] = true;
        }
    }
    return Status::make_ok();
}

Status SlotPagePool::release_slot(std::uint32_t slot_id) {
    if (slot_id >= max_slots_) {
        return Status::invalid_argument("mistral5: release_slot out of range", __FILE__, __LINE__);
    }
    auto& st = slots_[slot_id];
    if (!st.active) return Status::make_ok();
    for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
        auto& tbl = st.local_pages[r];
        while (!tbl.empty()) {
            free_pages_[r].push_back(tbl.back());
            tbl.pop_back();
            if (used_local_pages_[r] > 0u) --used_local_pages_[r];
        }
        dirty_[r] = true;
    }
    st = SlotState{};
    if (active_slots_ > 0u) --active_slots_;
    return Status::make_ok();
}

void SlotPagePool::fill_host_page_table(std::uint32_t rank, std::span<std::int32_t> out) const noexcept {
    if (rank >= dcp_world_) return;
    const std::size_t expected = static_cast<std::size_t>(max_slots_) * max_local_pages_per_slot_;
    if (out.size() < expected) return;
    std::fill(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(expected), -1);
    for (std::uint32_t s = 0u; s < max_slots_; ++s) {
        if (!slots_[s].active) continue;
        const auto& tbl = slots_[s].local_pages[rank];
        const std::size_t base = static_cast<std::size_t>(s) * max_local_pages_per_slot_;
        const std::size_t cnt = std::min<std::size_t>(tbl.size(), max_local_pages_per_slot_);
        for (std::size_t i = 0u; i < cnt; ++i) {
            out[base + i] = tbl[i];
        }
    }
}

SlotPoolStats SlotPagePool::stats() const noexcept {
    SlotPoolStats out{};
    out.page_tokens = page_size_;
    out.total_pages = total_local_pages_ * dcp_world_;
    std::uint32_t used = 0u;
    std::uint32_t committed_need = 0u;
    for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
        used += used_local_pages_[r];
    }
    for (const auto& s : slots_) {
        if (!s.active) continue;
        const std::uint32_t base_len = std::max(s.seq_len, s.prompt_len);
        const std::uint32_t rem =
            s.max_new_tokens > s.generated_tokens ? (s.max_new_tokens - s.generated_tokens) : 0u;
        const std::uint32_t max_len = std::min(max_seq_len_, base_len + rem);
        for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
            committed_need += needed_local_pages(max_len, r);
        }
    }
    out.used_pages = used;
    out.free_pages = out.total_pages > used ? (out.total_pages - used) : 0u;
    out.active_slots = active_slots_;
    out.max_slots = max_slots_;
    out.overcommit_pages = committed_need > out.total_pages ? (committed_need - out.total_pages) : 0u;
    out.banker_safe = banker_safe_with_extra(0u, 0u);
    return out;
}

}
