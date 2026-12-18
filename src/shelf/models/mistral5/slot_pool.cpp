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
    if (max_seq_len == 0u || max_seq_len > kMistral5MaxSeqLenCap || page_size > kMistral5MaxSeqLenCap || page_size == 0u || (page_size & (page_size - 1u)) != 0u) {
        return Status::invalid_argument("mistral5: invalid slot pool sequence/page size", __FILE__, __LINE__);
    }
    if (dcp_world != 1u && dcp_world != 2u && dcp_world != kMaxTpRanks) {
        return Status::invalid_argument("mistral5: invalid slot pool dcp_world", __FILE__, __LINE__);
    }
    const std::uint32_t local_max_len = dcp_local_max_seq_len(max_seq_len, dcp_world, page_size);
    const std::uint32_t per_slot = std::max(1u, (local_max_len + page_size - 1u) / page_size);
    if (total_local_pages_per_rank < per_slot || total_local_pages_per_rank > UINT32_MAX / page_size / dcp_world ||
        total_local_pages_per_rank > INT32_MAX) {
        return Status::invalid_argument("mistral5: invalid local page pool capacity", __FILE__, __LINE__);
    }
    clear_prefix_cache();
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
    clear_prefix_cache();
    evictions_ = 0;
    active_slots_ = 0u;
    active_pages_ = 0;
    for (auto& s : slots_) {
        s = SlotState{};
    }
    for (std::uint32_t r = 0u; r < kMaxTpRanks; ++r) {
        free_pages_[r].clear();
        used_local_pages_[r] = 0u;
        dirty_[r] = true;
        if (r < dcp_world_) {
            refs_[r].assign(total_local_pages_, 0);
            active_refs_[r].assign(total_local_pages_, 0);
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
        const std::uint32_t max_len = s.prompt_len + s.max_new_tokens;
        for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
            reserved[r] += std::max(
                static_cast<std::uint32_t>(s.local_pages[r].size()),
                needed_local_pages(max_len, r));
        }
    }
    if (extra_prompt_len > 0u) {
        const std::uint32_t max_len = extra_prompt_len + extra_max_new;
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
    if (prefix_config_.max_entries) return chosen;
    Status est = ensure_pages(chosen, prompt_len);
    if (!est.ok()) {
        (void)release_slot(chosen);
        return est;
    }
    return chosen;
}

Status SlotPagePool::ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len) {
    if (slot_id >= slots_.size() || !slots_[slot_id].active) {
        return Status::invalid_argument("mistral5: ensure_pages on inactive slot", __FILE__, __LINE__);
    }
    if (required_global_len > slots_[slot_id].prompt_len + slots_[slot_id].max_new_tokens) {
        return Status::invalid_argument("mistral5: sequence exceeds slot reservation", __FILE__, __LINE__);
    }
    auto& st = slots_[slot_id];
    for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
        const std::uint32_t need = needed_local_pages(required_global_len, r);
        const std::uint32_t have = static_cast<std::uint32_t>(st.local_pages[r].size());
        while (need > have && need - have > free_pages_[r].size() && !entries_.empty()) evict_lru();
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
                ++refs_[r][page];
                ++active_refs_[r][page];
                ++active_pages_;
                ++used_local_pages_[r];
            }
            dirty_[r] = true;
        }
    }
    return Status::make_ok();
}

Status SlotPagePool::release_slot(std::uint32_t slot_id) {
    if (slot_id >= slots_.size()) {
        return Status::invalid_argument("mistral5: release_slot out of range", __FILE__, __LINE__);
    }
    auto& st = slots_[slot_id];
    if (!st.active) return Status::make_ok();
    for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
        auto& tbl = st.local_pages[r];
        while (!tbl.empty()) {
            if (--active_refs_[r][tbl.back()] == 0) --active_pages_;
            drop_page(r, tbl.back());
            tbl.pop_back();
        }
        dirty_[r] = true;
    }
    st = SlotState{};
    if (active_slots_ > 0u) --active_slots_;
    return Status::make_ok();
}

void SlotPagePool::drop_page(std::uint32_t rank, std::int32_t page) {
    if (--refs_[rank][page] == 0) {
        free_pages_[rank].push_back(page);
        --used_local_pages_[rank];
    }
}

void SlotPagePool::configure_prefix_cache(RadixConfig config) {
    clear_prefix_cache();
    prefix_config_ = config;
    evictions_ = 0;
}

void SlotPagePool::clear_prefix_cache() {
    while (!entries_.empty()) evict_lru();
    clock_ = 0;
}

SlotPagePool::RadixNode* SlotPagePool::walk(std::span<const std::int32_t> tokens, bool insert) {
    auto* node = &root_;
    RadixNode* best = nullptr;
    while (!tokens.empty()) {
        auto it = std::find_if(node->children.begin(), node->children.end(), [&](const auto& child) {
            return child->edge.front() == tokens.front();
        });
        if (it == node->children.end()) {
            if (!insert) return best;
            auto child = std::make_unique<RadixNode>();
            child->parent = node;
            child->edge.assign(tokens.begin(), tokens.end());
            return node->children.emplace_back(std::move(child)).get();
        }
        auto& edge = (*it)->edge;
        const auto end = std::mismatch(edge.begin(), edge.end(), tokens.begin(), tokens.end()).first;
        const auto common = static_cast<std::size_t>(end - edge.begin());
        if (common < edge.size()) {
            if (!insert) return best;
            auto split = std::make_unique<RadixNode>();
            split->parent = node;
            split->edge.assign(edge.begin(), end);
            split->children.reserve(1);
            edge.erase(edge.begin(), end);
            (*it)->parent = split.get();
            split->children.push_back(std::move(*it));
            *it = std::move(split);
        }
        node = it->get();
        tokens = tokens.subspan(common);
        if (node->checkpoint) best = node;
    }
    return insert ? node : best;
}

void SlotPagePool::evict_lru(std::vector<std::byte>* reuse) {
    const auto it = std::min_element(entries_.begin(), entries_.end(), [](auto* a, auto* b) {
        return a->checkpoint->last_used < b->checkpoint->last_used;
    });
    auto* node = *it;
    entries_.erase(it);
    auto& entry = *node->checkpoint;
    for (std::uint32_t r = 0; r < dcp_world_; ++r) {
        for (auto page : entry.pages[r]) drop_page(r, page);
    }
    if (reuse && reuse->empty()) *reuse = std::move(entry.state);
    prefix_bytes_ -= entry.charge;
    ++evictions_;
    node->checkpoint.reset();
    while (node != &root_ && !node->checkpoint && node->children.empty()) {
        auto* parent = node->parent;
        std::erase_if(parent->children, [node](const auto& p) { return p.get() == node; });
        node = parent;
    }
}

const PrefixCheckpoint* SlotPagePool::attach_prefix(
    std::uint32_t id, std::span<const std::int32_t> prompt) {
    if (!prefix_config_.max_entries || id >= slots_.size() || prompt.empty()) return nullptr;
    auto& slot = slots_[id];
    if (!slot.active || slot.prompt_len != prompt.size() || slot.seq_len || !slot.local_pages[0].empty())
        return nullptr;
    auto* node = walk(prompt.first(prompt.size() - 1), false);
    if (!node) return nullptr;
    auto& entry = *node->checkpoint;
    entry.last_used = ++clock_;
    for (std::uint32_t r = 0; r < dcp_world_; ++r) {
        slot.local_pages[r] = entry.pages[r];
        for (auto page : slot.local_pages[r]) {
            ++refs_[r][page];
            if (++active_refs_[r][page] == 1) ++active_pages_;
        }
        dirty_[r] = true;
    }
    slot.restored_tokens = slot.seq_len = entry.position;
    return &entry;
}

static std::size_t checkpoint_charge(std::uint32_t position, std::uint32_t page_size, std::size_t bytes) {
    return bytes + sizeof(PrefixCheckpoint) + (position + position / page_size) * sizeof(std::int32_t);
}

bool SlotPagePool::reserve_prefix(std::span<const std::int32_t> tokens, std::size_t bytes,
                                  std::vector<std::byte>* reuse) {
    if (tokens.size() > max_seq_len_) return false;
    const auto position = static_cast<std::uint32_t>(tokens.size());
    if (!prefix_config_.max_entries || !position || position % page_size_ ||
        bytes > prefix_config_.host_bytes) return false;
    const auto charge = checkpoint_charge(position, page_size_, bytes);
    if (charge < bytes || charge > prefix_config_.host_bytes) return false;
    if (auto* existing = walk(tokens, false); existing && existing->checkpoint->position == position) {
        existing->checkpoint->last_used = ++clock_;
        return false;
    }
    while (entries_.size() >= prefix_config_.max_entries || prefix_bytes_ > prefix_config_.host_bytes - charge)
        evict_lru(reuse);
    if (reuse && reuse->size() != bytes) std::vector<std::byte>().swap(*reuse);
    return true;
}

void SlotPagePool::save_prefix(std::uint32_t id, std::span<const std::int32_t> tokens,
                               std::int32_t next_token, std::vector<std::byte> state) {
    if (id >= slots_.size() || !slots_[id].active || tokens.size() != slots_[id].seq_len) return;
    const auto position = static_cast<std::uint32_t>(tokens.size());
    const auto& slot = slots_[id];
    for (std::uint32_t r = 0; r < dcp_world_; ++r)
        if (needed_local_pages(position, r) > slot.local_pages[r].size()) return;
    if (!reserve_prefix(tokens, state.size())) return;
    auto* node = walk(tokens, true);
    auto entry = std::make_unique<PrefixCheckpoint>();
    entry->position = position;
    entry->next_token = next_token;
    entry->state = std::move(state);
    entry->last_used = ++clock_;
    entry->charge = checkpoint_charge(position, page_size_, entry->state.size());
    for (std::uint32_t r = 0; r < dcp_world_; ++r) {
        const auto& pages = slot.local_pages[r];
        entry->pages[r].assign(pages.begin(), pages.begin() + needed_local_pages(position, r));
    }
    entries_.push_back(node);
    for (std::uint32_t r = 0; r < dcp_world_; ++r)
        for (auto page : entry->pages[r]) ++refs_[r][page];
    prefix_bytes_ += entry->charge;
    node->checkpoint = std::move(entry);
}

Result<PageCopy> SlotPagePool::make_tail_writable(std::uint32_t id) {
    if (id >= slots_.size() || !slots_[id].active || !slots_[id].seq_len)
        return Status::invalid_state("mistral5: no prefix tail", __FILE__, __LINE__);
    auto& slot = slots_[id];
    const auto global = (slot.seq_len - 1) / page_size_;
    const auto r = global % dcp_world_;
    auto& pages = slot.local_pages[r];
    if (global / dcp_world_ >= pages.size())
        return Status::invalid_state("mistral5: missing prefix page", __FILE__, __LINE__);
    auto& page = pages[global / dcp_world_];
    while (refs_[r][page] > 1 && free_pages_[r].empty() && !entries_.empty()) evict_lru();
    if (refs_[r][page] == 1) return PageCopy{};
    if (free_pages_[r].empty())
        return Status::insufficient_memory("mistral5: prefix page copy", __FILE__, __LINE__);
    const PageCopy copy{r, page, free_pages_[r].back()};
    free_pages_[r].pop_back();
    if (--active_refs_[r][page] == 0) --active_pages_;
    drop_page(r, page);
    page = copy.dst;
    ++active_refs_[r][page];
    ++active_pages_;
    ++refs_[r][page];
    ++used_local_pages_[r];
    dirty_[r] = true;
    return copy;
}

void SlotPagePool::fill_host_page_table(std::uint32_t rank, std::span<std::int32_t> out) const noexcept {
    if (rank >= dcp_world_ || slots_.empty()) return;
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
        const std::uint32_t max_len = s.prompt_len + s.max_new_tokens;
        for (std::uint32_t r = 0u; r < dcp_world_; ++r) {
            committed_need += needed_local_pages(max_len, r);
        }
    }
    out.used_pages = used;
    out.cached_pages = used - active_pages_;
    out.free_pages = out.total_pages > used ? (out.total_pages - used) : 0u;
    out.active_slots = active_slots_;
    out.max_slots = max_slots_;
    out.overcommit_pages = committed_need > out.total_pages ? (committed_need - out.total_pages) : 0u;
    out.banker_safe = banker_safe_with_extra(0u, 0u);
    return out;
}

}
