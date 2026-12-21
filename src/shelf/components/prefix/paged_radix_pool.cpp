#include <shelf/components/prefix/paged_radix_pool.h>

#include <algorithm>
#include <climits>

namespace shelf::inference::prefix {

namespace {

std::uint32_t rr_local_valid_len(std::uint32_t global_valid_len,
                                 std::uint32_t rank,
                                 std::uint32_t world_size,
                                 std::uint32_t page_size) noexcept {
    if (world_size <= 1u || global_valid_len == 0u) return global_valid_len;
    const std::uint32_t last_pos = global_valid_len - 1u;
    const std::uint32_t global_page = last_pos / page_size;
    const std::uint32_t off = last_pos % page_size;
    const std::uint32_t full_cycles = global_page / world_size;
    const std::uint32_t rem_pages = global_page % world_size;
    if (rank < rem_pages) {
        return (full_cycles + 1u) * page_size;
    }
    if (rank == rem_pages) {
        return full_cycles * page_size + off + 1u;
    }
    return full_cycles * page_size;
}

std::uint32_t rr_local_max_seq_len(std::uint32_t global_max_seq_len,
                                   std::uint32_t world_size,
                                   std::uint32_t page_size) noexcept {
    if (world_size <= 1u || global_max_seq_len == 0u) return global_max_seq_len;
    const std::uint32_t total_pages = 1u + (global_max_seq_len - 1u) / page_size;
    const std::uint32_t local_pages = 1u + (total_pages - 1u) / world_size;
    return local_pages * page_size;
}

std::size_t checkpoint_charge(std::uint32_t position,
                              std::uint32_t page_size,
                              std::size_t bytes) noexcept {
    return bytes + sizeof(PagedRadixCheckpoint) +
           (static_cast<std::size_t>(position) + position / page_size) * sizeof(std::int32_t);
}

}

Status PagedRadixPool::init(const PagedRadixPoolConfig& config) {
    if (config.max_slots == 0u || config.max_slots > kPagedRadixMaxSlots) {
        return Status::invalid_argument("prefix radix pool: invalid max_slots", __FILE__, __LINE__);
    }
    if (config.max_seq_len == 0u || config.max_seq_len > config.max_seq_len_cap ||
        config.page_size == 0u || config.page_size > config.max_seq_len_cap ||
        (config.page_size & (config.page_size - 1u)) != 0u) {
        return Status::invalid_argument("prefix radix pool: invalid sequence or page size",
                                        __FILE__, __LINE__);
    }
    if (config.world_size != 1u && config.world_size != 2u &&
        config.world_size != kPagedRadixMaxRanks) {
        return Status::invalid_argument("prefix radix pool: invalid world_size",
                                        __FILE__, __LINE__);
    }
    const std::uint32_t local_max_len =
        config.distribution == PageDistributionMode::RoundRobinModulo
            ? rr_local_max_seq_len(config.max_seq_len, config.world_size, config.page_size)
            : config.max_seq_len;
    const std::uint32_t per_slot =
        std::max(1u, (local_max_len + config.page_size - 1u) / config.page_size);
    if (config.total_local_pages_per_rank < per_slot ||
        config.total_local_pages_per_rank > UINT32_MAX / config.page_size / config.world_size ||
        config.total_local_pages_per_rank > INT32_MAX) {
        return Status::invalid_argument("prefix radix pool: invalid local page pool capacity",
                                        __FILE__, __LINE__);
    }
    clear_prefix_cache();
    max_slots_ = config.max_slots;
    max_seq_len_ = config.max_seq_len;
    page_size_ = config.page_size;
    world_size_ = config.world_size;
    distribution_ = config.distribution;
    total_local_pages_ = config.total_local_pages_per_rank;
    max_local_pages_per_slot_ = per_slot;
    slots_.assign(max_slots_, PagedRadixSlot{});
    reset_all();
    return Status::make_ok();
}

void PagedRadixPool::reset_all() {
    clear_prefix_cache();
    evictions_ = 0u;
    active_slots_ = 0u;
    active_pages_ = 0u;
    for (auto& s : slots_) {
        s = PagedRadixSlot{};
    }
    for (std::uint32_t r = 0u; r < kPagedRadixMaxRanks; ++r) {
        free_pages_[r].clear();
        used_local_pages_[r] = 0u;
        dirty_[r] = true;
        if (r < world_size_) {
            refs_[r].assign(total_local_pages_, 0u);
            active_refs_[r].assign(total_local_pages_, 0u);
            free_pages_[r].resize(total_local_pages_);
            for (std::uint32_t p = 0u; p < total_local_pages_; ++p) {
                free_pages_[r][p] = static_cast<std::int32_t>(total_local_pages_ - 1u - p);
            }
        } else {
            refs_[r].clear();
            active_refs_[r].clear();
        }
    }
}

std::uint32_t PagedRadixPool::needed_local_pages(std::uint32_t global_len,
                                                 std::uint32_t rank) const noexcept {
    if (global_len == 0u) return 0u;
    const std::uint32_t local_valid =
        distribution_ == PageDistributionMode::RoundRobinModulo
            ? rr_local_valid_len(global_len, rank, world_size_, page_size_)
            : global_len;
    return (local_valid + page_size_ - 1u) / page_size_;
}

bool PagedRadixPool::banker_safe_with_extra(std::uint32_t extra_prompt_len,
                                            std::uint32_t extra_max_new) const noexcept {
    std::array<std::uint32_t, kPagedRadixMaxRanks> reserved{};
    for (const auto& s : slots_) {
        if (!s.active) continue;
        const std::uint32_t max_len = s.prompt_len + s.max_new_tokens;
        for (std::uint32_t r = 0u; r < world_size_; ++r) {
            reserved[r] += std::max(
                static_cast<std::uint32_t>(s.local_pages[r].size()),
                needed_local_pages(max_len, r));
        }
    }
    if (extra_prompt_len > 0u) {
        const std::uint32_t max_len = extra_prompt_len + extra_max_new;
        for (std::uint32_t r = 0u; r < world_size_; ++r) {
            reserved[r] += needed_local_pages(max_len, r);
        }
    }
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        if (reserved[r] > total_local_pages_) return false;
    }
    return true;
}

bool PagedRadixPool::can_admit(std::uint32_t prompt_len,
                               std::uint32_t max_new_tokens) const noexcept {
    if (active_slots_ >= max_slots_ || prompt_len == 0u || max_new_tokens == 0u) return false;
    if (prompt_len > max_seq_len_ || max_new_tokens > max_seq_len_ - prompt_len) return false;
    return banker_safe_with_extra(prompt_len, max_new_tokens);
}

Result<std::uint32_t> PagedRadixPool::acquire_slot(std::uint32_t prompt_len,
                                                   std::uint32_t max_new_tokens) {
    if (prompt_len == 0u || max_new_tokens == 0u ||
        prompt_len > max_seq_len_ || max_new_tokens > max_seq_len_ - prompt_len) {
        return Status::invalid_argument("prefix radix pool: invalid prompt or max_new_tokens",
                                        __FILE__, __LINE__);
    }
    if (!can_admit(prompt_len, max_new_tokens)) {
        return Status::insufficient_memory("prefix radix pool: no free slot or page budget",
                                           __FILE__, __LINE__);
    }
    std::uint32_t chosen = max_slots_;
    for (std::uint32_t s = 0u; s < max_slots_; ++s) {
        if (!slots_[s].active) {
            chosen = s;
            break;
        }
    }
    if (chosen >= max_slots_) {
        return Status::insufficient_memory("prefix radix pool: no free slot available",
                                           __FILE__, __LINE__);
    }
    auto& st = slots_[chosen];
    st = PagedRadixSlot{};
    st.active = true;
    st.prompt_len = prompt_len;
    st.max_new_tokens = max_new_tokens;
    ++active_slots_;
    if (prefix_config_.max_entries != 0u) return chosen;
    Status est = ensure_pages(chosen, prompt_len);
    if (!est.ok()) {
        (void)release_slot(chosen);
        return est;
    }
    return chosen;
}

Status PagedRadixPool::ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len) {
    if (slot_id >= slots_.size() || !slots_[slot_id].active) {
        return Status::invalid_argument("prefix radix pool: ensure_pages on inactive slot",
                                        __FILE__, __LINE__);
    }
    if (required_global_len > slots_[slot_id].prompt_len + slots_[slot_id].max_new_tokens) {
        return Status::invalid_argument("prefix radix pool: sequence exceeds slot reservation",
                                        __FILE__, __LINE__);
    }
    auto& st = slots_[slot_id];
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        const std::uint32_t need = needed_local_pages(required_global_len, r);
        const std::uint32_t have = static_cast<std::uint32_t>(st.local_pages[r].size());
        while (need > have && need - have > free_pages_[r].size() && !entries_.empty()) {
            evict_lru();
        }
        if (need > have && (need - have) > free_pages_[r].size()) {
            return Status::insufficient_memory("prefix radix pool: page pool exhausted",
                                               __FILE__, __LINE__);
        }
    }
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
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

Status PagedRadixPool::release_slot(std::uint32_t slot_id) {
    if (slot_id >= slots_.size()) {
        return Status::invalid_argument("prefix radix pool: release_slot out of range",
                                        __FILE__, __LINE__);
    }
    auto& st = slots_[slot_id];
    if (!st.active) return Status::make_ok();
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        auto& tbl = st.local_pages[r];
        while (!tbl.empty()) {
            if (--active_refs_[r][tbl.back()] == 0u) --active_pages_;
            drop_page(r, tbl.back());
            tbl.pop_back();
        }
        dirty_[r] = true;
    }
    st = PagedRadixSlot{};
    if (active_slots_ > 0u) --active_slots_;
    return Status::make_ok();
}

void PagedRadixPool::drop_page(std::uint32_t rank, std::int32_t page) {
    if (--refs_[rank][page] == 0u) {
        free_pages_[rank].push_back(page);
        --used_local_pages_[rank];
    }
}

void PagedRadixPool::configure_prefix_cache(PagedRadixCacheConfig config) {
    clear_prefix_cache();
    prefix_config_ = config;
    evictions_ = 0u;
}

void PagedRadixPool::clear_prefix_cache() {
    while (!entries_.empty()) evict_lru();
    clock_ = 0u;
}

PagedRadixPool::RadixNode* PagedRadixPool::walk(std::span<const std::int32_t> tokens, bool insert) {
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
            split->children.reserve(1u);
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

void PagedRadixPool::evict_node(std::vector<RadixNode*>::iterator it,
                                std::vector<std::byte>* reuse) {
    auto* node = *it;
    entries_.erase(it);
    auto& entry = *node->checkpoint;
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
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

void PagedRadixPool::evict_lru(std::vector<std::byte>* reuse) {
    const auto it = std::min_element(entries_.begin(), entries_.end(), [](auto* a, auto* b) {
        return a->checkpoint->last_used < b->checkpoint->last_used;
    });
    evict_node(it, reuse);
}

void PagedRadixPool::prune_branch(RadixNode* tip) {
    if (prefix_config_.policy == PrefixCachePolicy::KeepAll || tip == nullptr || !tip->checkpoint) {
        return;
    }
    std::vector<RadixNode*> chain;
    for (RadixNode* cur = tip; cur != nullptr && cur != &root_; cur = cur->parent) {
        if (cur->checkpoint) {
            chain.push_back(cur);
        }
        if (cur != tip && cur->children.size() > 1u) {
            break;
        }
    }
    if (chain.size() <= 1u) return;
    std::reverse(chain.begin(), chain.end());
    std::vector<uint32_t> positions;
    positions.reserve(chain.size());
    for (auto* n : chain) positions.push_back(n->checkpoint->position);
    std::vector<uint32_t> keep;
    select_retained_positions(prefix_config_.policy, positions,
                              std::max(1u, prefix_config_.save_interval), keep);
    for (auto* n : chain) {
        if (n == tip || n->children.size() > 1u) continue;
        const uint32_t pos = n->checkpoint->position;
        if (!std::binary_search(keep.begin(), keep.end(), pos)) {
            auto it = std::find(entries_.begin(), entries_.end(), n);
            if (it != entries_.end()) {
                evict_node(it);
            }
        }
    }
}

const PagedRadixCheckpoint* PagedRadixPool::attach_prefix(
    std::uint32_t slot_id, std::span<const std::int32_t> prompt) {
    if (prefix_config_.max_entries == 0u || slot_id >= slots_.size() || prompt.empty()) {
        return nullptr;
    }
    auto& slot = slots_[slot_id];
    if (!slot.active || slot.prompt_len != prompt.size() || slot.seq_len != 0u ||
        !slot.local_pages[0].empty()) {
        return nullptr;
    }
    auto* node = walk(prompt.first(prompt.size() - 1u), false);
    if (!node) return nullptr;
    auto& entry = *node->checkpoint;
    entry.last_used = ++clock_;
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        slot.local_pages[r] = entry.pages[r];
        for (auto page : slot.local_pages[r]) {
            ++refs_[r][page];
            if (++active_refs_[r][page] == 1u) ++active_pages_;
        }
        dirty_[r] = true;
    }
    slot.restored_tokens = slot.seq_len = entry.position;
    return &entry;
}

bool PagedRadixPool::reserve_prefix(std::span<const std::int32_t> tokens,
                                    std::size_t bytes,
                                    std::vector<std::byte>* reuse) {
    if (tokens.size() > max_seq_len_) return false;
    const auto position = static_cast<std::uint32_t>(tokens.size());
    if (prefix_config_.max_entries == 0u || position == 0u || position % page_size_ != 0u ||
        bytes > prefix_config_.host_bytes) {
        return false;
    }
    const auto charge = checkpoint_charge(position, page_size_, bytes);
    if (charge < bytes || charge > prefix_config_.host_bytes) return false;
    if (auto* existing = walk(tokens, false); existing && existing->checkpoint->position == position) {
        existing->checkpoint->last_used = ++clock_;
        return false;
    }
    while (entries_.size() >= prefix_config_.max_entries ||
           prefix_bytes_ > prefix_config_.host_bytes - charge) {
        evict_lru(reuse);
    }
    if (reuse && reuse->size() != bytes) std::vector<std::byte>().swap(*reuse);
    return true;
}

void PagedRadixPool::save_prefix(std::uint32_t slot_id,
                                 std::span<const std::int32_t> tokens,
                                 std::int32_t next_token,
                                 std::vector<std::byte> state) {
    if (slot_id >= slots_.size() || !slots_[slot_id].active ||
        tokens.size() != slots_[slot_id].seq_len) {
        return;
    }
    const auto position = static_cast<std::uint32_t>(tokens.size());
    const auto& slot = slots_[slot_id];
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        if (needed_local_pages(position, r) > slot.local_pages[r].size()) return;
    }
    if (!reserve_prefix(tokens, state.size())) return;
    auto* node = walk(tokens, true);
    auto entry = std::make_unique<PagedRadixCheckpoint>();
    entry->position = position;
    entry->next_token = next_token;
    entry->state = std::move(state);
    entry->last_used = ++clock_;
    entry->charge = checkpoint_charge(position, page_size_, entry->state.size());
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        const auto& pages = slot.local_pages[r];
        entry->pages[r].assign(pages.begin(), pages.begin() + needed_local_pages(position, r));
    }
    entries_.push_back(node);
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        for (auto page : entry->pages[r]) ++refs_[r][page];
    }
    prefix_bytes_ += entry->charge;
    node->checkpoint = std::move(entry);
    prune_branch(node);
}

Result<PagedRadixPageCopy> PagedRadixPool::make_tail_writable(std::uint32_t slot_id) {
    if (slot_id >= slots_.size() || !slots_[slot_id].active || slots_[slot_id].seq_len == 0u) {
        return Status::invalid_state("prefix radix pool: no prefix tail", __FILE__, __LINE__);
    }
    auto& slot = slots_[slot_id];
    const auto global = (slot.seq_len - 1u) / page_size_;
    const std::uint32_t r =
        distribution_ == PageDistributionMode::RoundRobinModulo ? (global % world_size_) : 0u;
    const std::uint32_t local_idx =
        distribution_ == PageDistributionMode::RoundRobinModulo ? (global / world_size_) : global;
    auto& pages = slot.local_pages[r];
    if (local_idx >= pages.size()) {
        return Status::invalid_state("prefix radix pool: missing prefix page", __FILE__, __LINE__);
    }
    auto& page = pages[local_idx];
    while (refs_[r][page] > 1u && free_pages_[r].empty() && !entries_.empty()) evict_lru();
    if (refs_[r][page] == 1u) return PagedRadixPageCopy{};
    if (free_pages_[r].empty()) {
        return Status::insufficient_memory("prefix radix pool: prefix page copy",
                                           __FILE__, __LINE__);
    }
    const PagedRadixPageCopy copy{r, page, free_pages_[r].back()};
    free_pages_[r].pop_back();
    if (--active_refs_[r][page] == 0u) --active_pages_;
    drop_page(r, page);
    page = copy.dst;
    ++active_refs_[r][page];
    ++active_pages_;
    ++refs_[r][page];
    ++used_local_pages_[r];
    dirty_[r] = true;
    return copy;
}

void PagedRadixPool::fill_host_page_table(std::uint32_t rank,
                                          std::span<std::int32_t> out) const noexcept {
    if (rank >= world_size_ || slots_.empty()) return;
    const std::size_t expected =
        static_cast<std::size_t>(max_slots_) * max_local_pages_per_slot_;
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

PagedRadixPoolStats PagedRadixPool::stats() const noexcept {
    PagedRadixPoolStats out{};
    out.page_tokens = page_size_;
    out.total_pages = total_local_pages_ * world_size_;
    std::uint32_t used = 0u;
    std::uint32_t committed_need = 0u;
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        used += used_local_pages_[r];
    }
    for (const auto& s : slots_) {
        if (!s.active) continue;
        const std::uint32_t max_len = s.prompt_len + s.max_new_tokens;
        for (std::uint32_t r = 0u; r < world_size_; ++r) {
            committed_need += needed_local_pages(max_len, r);
        }
    }
    out.used_pages = used;
    out.cached_pages = used >= active_pages_ ? (used - active_pages_) : 0u;
    out.free_pages = out.total_pages > used ? (out.total_pages - used) : 0u;
    out.active_slots = active_slots_;
    out.max_slots = max_slots_;
    out.overcommit_pages = committed_need > out.total_pages ? (committed_need - out.total_pages) : 0u;
    out.banker_safe = banker_safe_with_extra(0u, 0u);
    return out;
}

bool PagedRadixPool::verify_invariants() const noexcept {
    std::uint32_t counted_active_slots = 0u;
    std::uint32_t counted_active_pages = 0u;
    for (std::uint32_t r = 0u; r < world_size_; ++r) {
        if (refs_[r].size() != total_local_pages_ || active_refs_[r].size() != total_local_pages_) {
            return false;
        }
        if (free_pages_[r].size() + used_local_pages_[r] != total_local_pages_) {
            return false;
        }
        std::vector<std::uint32_t> expected_refs(total_local_pages_, 0u);
        std::vector<std::uint32_t> expected_active(total_local_pages_, 0u);
        for (const auto& s : slots_) {
            if (!s.active) continue;
            for (const std::int32_t p : s.local_pages[r]) {
                if (p < 0 || static_cast<std::uint32_t>(p) >= total_local_pages_) return false;
                ++expected_refs[p];
                ++expected_active[p];
            }
        }
        for (const auto* n : entries_) {
            if (!n || !n->checkpoint) return false;
            for (const std::int32_t p : n->checkpoint->pages[r]) {
                if (p < 0 || static_cast<std::uint32_t>(p) >= total_local_pages_) return false;
                ++expected_refs[p];
            }
        }
        std::uint32_t used_count = 0u;
        for (std::uint32_t p = 0u; p < total_local_pages_; ++p) {
            if (refs_[r][p] != expected_refs[p]) return false;
            if (active_refs_[r][p] != expected_active[p]) return false;
            if (refs_[r][p] > 0u) ++used_count;
            if (active_refs_[r][p] > 0u) ++counted_active_pages;
        }
        if (used_count != used_local_pages_[r]) return false;
    }
    for (const auto& s : slots_) {
        if (s.active) ++counted_active_slots;
    }
    return counted_active_slots == active_slots_ && counted_active_pages == active_pages_;
}

}
