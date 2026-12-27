#include <shelf/inference/prefix/prefix_kv_cache.h>

#include <algorithm>
#include <cstring>

namespace shelf {
namespace inference {
namespace prefix {

namespace {

using ::shelf::state::kInvalidPageId;

}  // namespace

Result<PrefixKVStore> PrefixKVStore::create(
    gpu::GpuArena& arena,
    PagedKVPool& kv0,
    const std::vector<PagedKVPool*>& extra_rank_kvs,
    const PrefixKVConfig& config) {
    (void)arena;
    const uint32_t page_tokens = kv0.page_tokens();
    if (page_tokens == 0u) {
        return Status::invalid_argument("page_tokens must be > 0", __FILE__, __LINE__);
    }
    if (config.min_prefix_tokens < 1u) {
        return Status::invalid_argument("min_prefix_tokens must be > 0", __FILE__,
                                        __LINE__);
    }
    PrefixKVStore store;
    store.kv0_ = &kv0;
    store.config_ = config;
    store.page_tokens_ = page_tokens;
    store.pools_.push_back(&kv0);
    for (PagedKVPool* pool : extra_rank_kvs) {
        if (pool == nullptr) {
            return Status::invalid_argument("rank KV pool is null", __FILE__, __LINE__);
        }
        if (pool->is_tiered() != kv0.is_tiered() || pool->page_tokens() != page_tokens) {
            return Status::invalid_argument("incompatible rank KV pool", __FILE__, __LINE__);
        }
        store.pools_.push_back(pool);
    }
    store.shard_hot_index_.resize(store.pools_.size());
    if (kv0.is_tiered()) {
        store.phys_head_.resize(store.pools_.size());
        store.logical_next_.resize(store.pools_.size());
        for (std::size_t r = 0; r < store.pools_.size(); ++r) {
            store.phys_head_[r].assign(store.pools_[r]->num_pages(), kInvalidPageId);
        }
    }
    store.nodes_.emplace_back();
    store.entries_.reserve(64);
    store.page_index_.reserve(kv0.num_pages());
    store.page_refcount_.reserve(kv0.num_pages());
    return store;
}

Result<PrefixKVStore> PrefixKVStore::create_detached(
    uint32_t page_tokens,
    const PrefixKVConfig& config) {
    if (page_tokens == 0u) {
        return Status::invalid_argument("page_tokens must be > 0", __FILE__, __LINE__);
    }
    if (config.min_prefix_tokens < 1u) {
        return Status::invalid_argument("min_prefix_tokens must be > 0", __FILE__,
                                        __LINE__);
    }
    PrefixKVStore store;
    store.kv0_ = nullptr;
    store.config_ = config;
    store.page_tokens_ = page_tokens;
    store.nodes_.emplace_back();
    store.entries_.reserve(64);
    return store;
}

PrefixKVStore::PrefixKVStore(PrefixKVStore&& other) noexcept
    : pools_(std::move(other.pools_)),
      shard_hot_index_(std::move(other.shard_hot_index_)),
      phys_head_(std::move(other.phys_head_)),
      logical_next_(std::move(other.logical_next_)),
      kv0_(std::exchange(other.kv0_, nullptr)),
      config_(other.config_),
      page_tokens_(other.page_tokens_),
      hot_pages_used_(other.hot_pages_used_),
      nodes_(std::move(other.nodes_)),
      node_free_(std::move(other.node_free_)),
      entries_(std::move(other.entries_)),
      page_index_(std::move(other.page_index_)),
      page_refcount_(std::move(other.page_refcount_)),
      page_free_(std::move(other.page_free_)),
      next_entry_id_(other.next_entry_id_),
      clock_(other.clock_),
      pinned_entry_id_(other.pinned_entry_id_),
      replaced_prompt_end_node_(std::exchange(other.replaced_prompt_end_node_, kInvalidNode)),
      evict_callback_(std::move(other.evict_callback_)),
      stats_(other.stats_) {
    if (std::exchange(other.pools_bound_, false)) bind_pools();
}

PrefixKVStore& PrefixKVStore::operator=(PrefixKVStore&& other) noexcept {
    if (this == &other) return *this;
    shutdown();
    pools_ = std::move(other.pools_);
    shard_hot_index_ = std::move(other.shard_hot_index_);
    phys_head_ = std::move(other.phys_head_);
    logical_next_ = std::move(other.logical_next_);
    kv0_ = std::exchange(other.kv0_, nullptr);
    config_ = other.config_;
    page_tokens_ = other.page_tokens_;
    hot_pages_used_ = other.hot_pages_used_;
    nodes_ = std::move(other.nodes_);
    node_free_ = std::move(other.node_free_);
    entries_ = std::move(other.entries_);
    page_index_ = std::move(other.page_index_);
    page_refcount_ = std::move(other.page_refcount_);
    page_free_ = std::move(other.page_free_);
    next_entry_id_ = other.next_entry_id_;
    clock_ = other.clock_;
    pinned_entry_id_ = other.pinned_entry_id_;
    replaced_prompt_end_node_ = std::exchange(other.replaced_prompt_end_node_, kInvalidNode);
    if (std::exchange(other.pools_bound_, false)) bind_pools();
    evict_callback_ = std::move(other.evict_callback_);
    stats_ = other.stats_;
    return *this;
}

PrefixKVStore::~PrefixKVStore() {
    (void)shutdown();
}

PagedKVPool* PrefixKVStore::pool_for_rank(uint32_t rank) const {
    if (rank >= pools_.size()) return nullptr;
    return pools_[rank];
}

void PrefixKVStore::bind_pools() {
    if (pools_bound_ || pools_.empty()) return;
    pools_bound_ = true;
    for (uint32_t rank = 0; rank < pools_.size(); ++rank) {
        PagedKVPool* pool = pools_[rank];
        pool->set_reclaimer([this, rank](uint32_t needed, ::shelf::state::KVReclaimTarget target) {
            return reclaim_pages(rank, needed, target).ok();
        }, this);
        if (!pool->is_tiered()) continue;
        pool->set_page_migrator([this, rank](PageId old_page, PageId new_page) {
            migrate_physical_page(rank, old_page, new_page);
        }, this);
    }
}

Status PrefixKVStore::shutdown() noexcept {
    while (!entries_.empty()) {
        remove_entry(entries_.back().id);
    }
    for (PageId page = 0; page < page_index_.size(); ++page) {
        if (page_index_[page] != kInvalidPageId) {
            release_hot_refs(page);
        }
    }
    if (pools_bound_) {
        for (PagedKVPool* pool : pools_) {
            pool->clear_reclaimer(this);
            pool->clear_page_migrator(this);
        }
        pools_bound_ = false;
    }
    pools_.clear();
    shard_hot_index_.clear();
    phys_head_.clear();
    logical_next_.clear();
    nodes_.clear();
    node_free_.clear();
    entries_.clear();
    page_index_.clear();
    page_refcount_.clear();
    page_free_.clear();
    pinned_entry_id_ = 0;
    replaced_prompt_end_node_ = kInvalidNode;
    return Status::make_ok();
}

bool PrefixKVStore::find_child(
    uint32_t node,
    std::span<const uint32_t> tokens,
    uint32_t query_pages,
    uint32_t consumed,
    uint32_t& child,
    uint32_t& matched_edge_pages) const {
    for (uint32_t candidate : nodes_[node].children) {
        const RadixNode& n = nodes_[candidate];
        const uint32_t edge_pages = static_cast<uint32_t>(n.edge_pages.size());
        const uint32_t limit = std::min(edge_pages, query_pages - consumed);
        uint32_t matched = 0;
        while (matched < limit) {
            const uint32_t offset = (consumed + matched) * page_tokens_;
            bool equal = true;
            for (uint32_t t = 0; t < page_tokens_; ++t) {
                if (n.edge_tokens[matched * page_tokens_ + t] != tokens[offset + t]) {
                    equal = false;
                    break;
                }
            }
            if (!equal) break;
            ++matched;
        }
        if (matched > 0) {
            child = candidate;
            matched_edge_pages = matched;
            return true;
        }
    }
    return false;
}

PrefixKVStore::WalkResult PrefixKVStore::walk(std::span<const uint32_t> tokens,
                                            uint32_t max_position) {
    WalkResult result;
    const uint32_t query_pages = static_cast<uint32_t>(tokens.size() / page_tokens_);
    nodes_[0].last_used = ++clock_;
    result.visited.push_back(0);
    uint32_t node = 0;
    uint32_t consumed = 0;
    while (consumed < query_pages) {
        uint32_t child = kInvalidNode;
        uint32_t matched_edge_pages = 0;
        if (!find_child(node, tokens, query_pages, consumed, child, matched_edge_pages)) {
            break;
        }
        const uint32_t edge_pages = static_cast<uint32_t>(nodes_[child].edge_pages.size());
        nodes_[child].last_used = ++clock_;
        result.visited.push_back(child);
        for (uint32_t i = 0; i < matched_edge_pages; ++i) {
            result.path.push_back(nodes_[child].edge_pages[i]);
        }
        consumed += matched_edge_pages;
        if (matched_edge_pages < edge_pages) break;
        node = child;
        if (nodes_[child].entry_id != 0) {
            const Entry* entry = find_entry(nodes_[child].entry_id);
            if (entry != nullptr && entry->position <= max_position) {
                result.entry_id = entry->id;
            }
        }
        if (static_cast<uint64_t>(consumed) * page_tokens_ > max_position) break;
    }
    result.matched_pages = consumed;
    return result;
}

uint32_t PrefixKVStore::alloc_node() {
    if (!node_free_.empty()) {
        const uint32_t node = node_free_.back();
        node_free_.pop_back();
        nodes_[node] = RadixNode{};
        return node;
    }
    nodes_.emplace_back();
    return static_cast<uint32_t>(nodes_.size() - 1);
}

void PrefixKVStore::remove_node(uint32_t node) {
    if (node == 0) return;
    if (replaced_prompt_end_node_ == node) replaced_prompt_end_node_ = kInvalidNode;
    const uint32_t parent = nodes_[node].parent;
    std::vector<uint32_t>& siblings = nodes_[parent].children;
    siblings.erase(std::remove(siblings.begin(), siblings.end(), node), siblings.end());
    nodes_[node] = RadixNode{};
    node_free_.push_back(node);
}

void PrefixKVStore::split_node(uint32_t child, uint32_t split_pages) {
    const uint32_t split = alloc_node();
    RadixNode& tail = nodes_[split];
    RadixNode& head = nodes_[child];
    tail.parent = child;
    tail.depth_pages = head.depth_pages + split_pages;
    tail.edge_tokens.assign(
        head.edge_tokens.begin() + split_pages * page_tokens_, head.edge_tokens.end());
    tail.edge_pages.assign(head.edge_pages.begin() + split_pages, head.edge_pages.end());
    tail.children = std::move(head.children);
    head.children.clear();
    for (uint32_t moved : tail.children) {
        nodes_[moved].parent = split;
    }
    tail.entry_id = head.entry_id;
    head.entry_id = 0;
    if (replaced_prompt_end_node_ == child) replaced_prompt_end_node_ = split;
    if (tail.entry_id != 0) {
        Entry* entry = find_entry(tail.entry_id);
        if (entry != nullptr) entry->node = split;
    }
    head.edge_tokens.resize(split_pages * page_tokens_);
    head.edge_pages.resize(split_pages);
    tail.last_used = head.last_used;
    head.children.push_back(split);
}

uint32_t PrefixKVStore::insert_path(
    std::span<const uint32_t> tokens,
    uint32_t page_count,
    const std::vector<PageId>& pages) {
    uint32_t node = 0;
    uint32_t consumed = 0;
    nodes_[0].last_used = ++clock_;
    while (consumed < page_count) {
        uint32_t child = kInvalidNode;
        uint32_t matched_edge_pages = 0;
        if (!find_child(node, tokens, page_count, consumed, child, matched_edge_pages)) {
            const uint32_t fresh = alloc_node();
            RadixNode& n = nodes_[fresh];
            n.parent = node;
            n.depth_pages = consumed;
            n.edge_tokens.assign(tokens.begin() + consumed * page_tokens_,
                                 tokens.begin() + page_count * page_tokens_);
            n.edge_pages.assign(pages.begin() + consumed, pages.begin() + page_count);
            n.last_used = ++clock_;
            nodes_[node].children.push_back(fresh);
            return fresh;
        }
        const uint32_t edge_pages = static_cast<uint32_t>(nodes_[child].edge_pages.size());
        nodes_[child].last_used = ++clock_;
        if (matched_edge_pages == edge_pages) {
            node = child;
            consumed += matched_edge_pages;
            continue;
        }
        const uint32_t divergence = consumed + matched_edge_pages;
        if (matched_edge_pages > 0) {
            split_node(child, matched_edge_pages);
        }
        if (divergence == page_count) {
            return child;
        }
        const uint32_t parent = matched_edge_pages > 0 ? child : node;
        const uint32_t fresh = alloc_node();
        RadixNode& n = nodes_[fresh];
        n.parent = parent;
        n.depth_pages = divergence;
        n.edge_tokens.assign(tokens.begin() + divergence * page_tokens_,
                             tokens.begin() + page_count * page_tokens_);
        n.edge_pages.assign(pages.begin() + divergence, pages.begin() + page_count);
        n.last_used = ++clock_;
        nodes_[parent].children.push_back(fresh);
        return fresh;
    }
    return node;
}

PrefixKVStore::Entry* PrefixKVStore::find_entry(uint64_t id) {
    for (Entry& entry : entries_) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

const PrefixKVStore::Entry* PrefixKVStore::find_entry(uint64_t id) const {
    for (const Entry& entry : entries_) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

PrefixKVStore::Entry* PrefixKVStore::find_lru_entry(bool skip_pinned) {
    Entry* best = nullptr;
    for (Entry& entry : entries_) {
        if (skip_pinned && is_pinned(entry.id)) continue;
        if (best == nullptr || entry.last_used < best->last_used) best = &entry;
    }
    return best;
}

std::vector<uint32_t> PrefixKVStore::compute_child_entry_counts() const {
    std::vector<uint32_t> counts(nodes_.size(), 0u);
    for (const Entry& entry : entries_) {
        uint32_t cur = entry.node;
        while (cur != 0u && cur < nodes_.size()) {
            cur = nodes_[cur].parent;
            if (cur == 0u || cur >= nodes_.size()) break;
            if (nodes_[cur].entry_id != 0u) {
                ++counts[cur];
                break;
            }
        }
    }
    return counts;
}

PrefixKVStore::Entry* PrefixKVStore::find_victim_entry(uint32_t prospective_parent) {
    if (entries_.empty()) return nullptr;
    if (config_.policy == PrefixCachePolicy::KeepAll) {
        Entry* lru = find_lru_entry(true);
        return lru != nullptr ? lru : find_lru_entry(false);
    }
    auto child_counts = compute_child_entry_counts();
    if (prospective_parent < child_counts.size()) ++child_counts[prospective_parent];
    Entry* best = nullptr;
    uint8_t best_tier = 4u;
    for (Entry& entry : entries_) {
        uint8_t tier = 3u;
        if (!is_pinned(entry.id)) {
            const uint32_t children =
                entry.node < child_counts.size() ? child_counts[entry.node] : 0u;
            if (children == 1u && !entry.prompt_end) {
                tier = 0u;
            } else if (children <= 1u) {
                tier = 1u;
            } else {
                tier = 2u;
            }
        }
        if (best == nullptr || tier < best_tier ||
            (tier == best_tier && entry.last_used < best->last_used)) {
            best = &entry;
            best_tier = tier;
        }
    }
    return best;
}

PrefixKVStore::Entry* PrefixKVStore::find_reclaim_victim(std::span<const uint8_t> eligible) {
    if (entries_.empty()) return nullptr;
    if (!eligible.empty()) {
        Entry* best = nullptr;
        for (Entry& entry : entries_) {
            if (!eligible[entry.node]) continue;
            if (!best || (is_pinned(best->id) && !is_pinned(entry.id)) ||
                (is_pinned(best->id) == is_pinned(entry.id) && entry.last_used < best->last_used)) {
                best = &entry;
            }
        }
        return best;
    }
    if (config_.policy == PrefixCachePolicy::KeepAll) {
        Entry* lru = find_lru_entry(true);
        return lru != nullptr ? lru : find_lru_entry(false);
    }
    const std::vector<uint32_t> child_counts = compute_child_entry_counts();
    Entry* best_tip = nullptr;
    for (Entry& entry : entries_) {
        if (is_pinned(entry.id)) continue;
        const uint32_t children =
            entry.node < child_counts.size() ? child_counts[entry.node] : 0u;
        if (children != 0u) continue;
        if (best_tip == nullptr || entry.last_used < best_tip->last_used) {
            best_tip = &entry;
        }
    }
    if (best_tip != nullptr) return best_tip;
    return find_victim_entry();
}

void PrefixKVStore::prune_chain(uint64_t tip_entry_id) {
    if (config_.policy == PrefixCachePolicy::KeepAll) return;
    const Entry* tip = find_entry(tip_entry_id);
    if (tip == nullptr) return;
    const std::vector<uint32_t> child_counts = compute_child_entry_counts();
    if (tip->node >= child_counts.size() || child_counts[tip->node] != 0u) return;

    std::vector<uint64_t> chain_ids;
    std::vector<uint32_t> chain_positions;
    uint32_t cur = tip->node;
    while (cur != 0u && cur < nodes_.size()) {
        if (child_counts[cur] >= 2u) break;
        if (nodes_[cur].entry_id != 0u) {
            const Entry* e = find_entry(nodes_[cur].entry_id);
            if (e != nullptr) {
                chain_ids.push_back(e->id);
                chain_positions.push_back(e->position);
            }
        }
        cur = nodes_[cur].parent;
    }
    if (chain_ids.size() <= 1u) return;
    std::reverse(chain_ids.begin(), chain_ids.end());
    std::reverse(chain_positions.begin(), chain_positions.end());

    std::vector<uint32_t> keep;
    select_retained_positions(config_.policy, chain_positions, config_.save_interval, keep);

    for (std::size_t i = 0; i + 1u < chain_ids.size(); ++i) {
        if (std::binary_search(keep.begin(), keep.end(), chain_positions[i])) {
            continue;
        }
        if (is_pinned(chain_ids[i])) continue;
        const Entry* e = find_entry(chain_ids[i]);
        if (e != nullptr && e->prompt_end) continue;
        remove_entry(chain_ids[i]);
        ++stats_.entries_pruned;
    }
}

void PrefixKVStore::update_pin() {
    if (config_.entry_capacity < 3u) {
        pinned_entry_id_ = 0;
        return;
    }
    uint64_t best = 0;
    uint64_t best_hits = 0;
    uint32_t best_position = 0;
    for (const Entry& entry : entries_) {
        if (entry.hits == 0) continue;
        const bool better = best == 0 || entry.hits > best_hits ||
            (entry.hits == best_hits && entry.position < best_position);
        if (!better) continue;
        best = entry.id;
        best_hits = entry.hits;
        best_position = entry.position;
    }
    pinned_entry_id_ = best;
}

void PrefixKVStore::remove_entry(uint64_t id) {
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].id != id) continue;
        Entry removed = std::move(entries_[i]);
        if (i + 1 != entries_.size()) entries_[i] = std::move(entries_.back());
        entries_.pop_back();
        if (pinned_entry_id_ == id) update_pin();
        if (removed.node < nodes_.size() && nodes_[removed.node].entry_id == id) {
            nodes_[removed.node].entry_id = 0;
        }
        for (PageId page : removed.pages) {
            if (page < page_refcount_.size() && page_refcount_[page] > 0) {
                --page_refcount_[page];
            }
        }
        if (evict_callback_ && removed.payload != 0) evict_callback_(removed.payload);
        return;
    }
}

void PrefixKVStore::link_phys_page(uint32_t rank, PageId phys_page, PageId logical_page) {
    if (rank >= phys_head_.size() || phys_page >= phys_head_[rank].size()) return;
    if (logical_next_[rank].size() <= logical_page) {
        logical_next_[rank].resize(static_cast<std::size_t>(logical_page) + 1u, kInvalidPageId);
    }
    logical_next_[rank][logical_page] = phys_head_[rank][phys_page];
    phys_head_[rank][phys_page] = logical_page;
}

void PrefixKVStore::unlink_phys_page(uint32_t rank, PageId phys_page, PageId logical_page) {
    if (rank >= phys_head_.size() || phys_page >= phys_head_[rank].size()) return;
    PageId* cur = &phys_head_[rank][phys_page];
    while (*cur != kInvalidPageId) {
        if (*cur == logical_page) {
            *cur = logical_next_[rank][logical_page];
            logical_next_[rank][logical_page] = kInvalidPageId;
            return;
        }
        cur = &logical_next_[rank][*cur];
    }
}

void PrefixKVStore::migrate_physical_page(uint32_t rank, PageId old_page, PageId new_page) {
    if (rank >= phys_head_.size() || old_page == new_page ||
        old_page >= phys_head_[rank].size() || new_page >= phys_head_[rank].size()) {
        return;
    }
    PageId head = phys_head_[rank][old_page];
    if (head == kInvalidPageId) return;
    phys_head_[rank][old_page] = kInvalidPageId;
    PageId tail = head;
    PageId cur = head;
    while (cur != kInvalidPageId) {
        if (rank == 0u) {
            if (cur < page_index_.size()) page_index_[cur] = new_page;
        } else if (rank < shard_hot_index_.size() && cur < shard_hot_index_[rank].size()) {
            shard_hot_index_[rank][cur] = new_page;
        }
        tail = cur;
        cur = logical_next_[rank][cur];
    }
    logical_next_[rank][tail] = phys_head_[rank][new_page];
    phys_head_[rank][new_page] = head;
}

Result<PageId> PrefixKVStore::alloc_hot_page(
    PageId pool_page,
    const std::vector<PageId>& shard_pages) {
    for (std::size_t r = 0; r < pools_.size(); ++r) {
        const PageId page = r == 0 ? pool_page : shard_pages[r - 1];
        const Status st = pools_[r]->retain_cache(page);
        if (!st.ok()) {
            for (std::size_t j = 0; j < r; ++j) {
                (void)pools_[j]->release_cache(j == 0 ? pool_page : shard_pages[j - 1]);
            }
            return st;
        }
    }
    PageId logical;
    if (!page_free_.empty()) {
        logical = page_free_.back();
        page_free_.pop_back();
    } else {
        logical = static_cast<PageId>(page_index_.size());
        page_index_.push_back(kInvalidPageId);
        page_refcount_.push_back(0);
        for (auto& index : shard_hot_index_) index.push_back(kInvalidPageId);
        for (auto& next : logical_next_) next.push_back(kInvalidPageId);
    }
    for (auto& index : shard_hot_index_) {
        if (index.size() <= logical) {
            index.resize(static_cast<std::size_t>(logical) + 1u, kInvalidPageId);
        }
    }
    for (std::size_t r = 1; r < pools_.size(); ++r) {
        shard_hot_index_[r][logical] = shard_pages[r - 1];
        link_phys_page(static_cast<uint32_t>(r), shard_pages[r - 1], logical);
    }
    page_index_[logical] = pool_page;
    link_phys_page(0u, pool_page, logical);
    page_refcount_[logical] = 0;
    ++hot_pages_used_;
    return logical;
}

void PrefixKVStore::release_hot_refs(PageId page) {
    if (page >= page_index_.size()) return;
    const PageId pool_page = page_index_[page];
    if (pool_page == kInvalidPageId) return;
    if (!pools_.empty()) {
        unlink_phys_page(0u, pool_page, page);
        (void)pools_[0]->release_cache(pool_page);
        for (std::size_t r = 1; r < pools_.size(); ++r) {
            if (page < shard_hot_index_[r].size() &&
                shard_hot_index_[r][page] != kInvalidPageId) {
                const PageId shard_pg = shard_hot_index_[r][page];
                unlink_phys_page(static_cast<uint32_t>(r), shard_pg, page);
                (void)pools_[r]->release_cache(shard_pg);
                shard_hot_index_[r][page] = kInvalidPageId;
            }
        }
    }
    if (hot_pages_used_ > 0) --hot_pages_used_;
}

void PrefixKVStore::release_page(PageId page) {
    if (page >= page_index_.size()) return;
    release_hot_refs(page);
    page_index_[page] = kInvalidPageId;
    page_refcount_[page] = 0;
    page_free_.push_back(page);
}

Status PrefixKVStore::prepare_save(
    PrefixSequenceSet& seqs,
    std::span<const uint32_t> tokens,
    uint32_t position,
    SavePlan& plan,
    hipStream_t stream) {
    (void)stream;
    if (static_cast<std::size_t>(position) != tokens.size()) {
        return Status::invalid_argument("save position must equal token count",
                                        __FILE__, __LINE__);
    }
    plan.page_count = position / page_tokens_;
    const PrefixSequence& rank0 = seqs.rank(0);
    if (rank0.block_table().size() < plan.page_count) {
        return Status::invalid_argument("sequence KV range shorter than save position",
                                        __FILE__, __LINE__);
    }
    if (position < config_.min_prefix_tokens || plan.page_count == 0u) {
        plan.too_short = true;
        return Status::make_ok();
    }
    plan.walk = walk(tokens, 0xFFFFFFFFu);
    plan.shared_pages = std::min(plan.walk.matched_pages, plan.page_count);
    plan.pages.assign(plan.walk.path.begin(),
                      plan.walk.path.begin() + plan.shared_pages);
    return Status::make_ok();
}

Status PrefixKVStore::fill_pages(SavePlan& plan, PrefixSequenceSet& seqs) {
    const uint32_t start = plan.shared_pages;
    std::vector<PageId> shard_pages(pools_.size() > 1 ? pools_.size() - 1 : 0,
                                    kInvalidPageId);
    for (uint32_t r = 1; r < seqs.rank_count(); ++r) {
        if (seqs.rank(r).block_table().size() < plan.page_count) {
            return Status::invalid_state("rank mirror block table too short", __FILE__,
                                         __LINE__);
        }
    }
    for (uint32_t i = start; i < plan.page_count; ++i) {
        for (uint32_t r = 1; r < seqs.rank_count(); ++r) {
            shard_pages[r - 1] = seqs.rank(r).block_table()[i];
        }
        auto page = alloc_hot_page(seqs.rank(0).block_table()[i], shard_pages);
        if (!page.ok()) {
            for (uint32_t j = start; j < i; ++j) release_page(plan.pages[j]);
            plan.pages.resize(start);
            return page.status();
        }
        plan.pages.push_back(page.release());
    }
    return Status::make_ok();
}

void PrefixKVStore::register_entry(SavePlan& plan, std::span<const uint32_t> tokens,
                                   uint64_t payload, bool prompt_end) {
    const uint32_t endpoint = insert_path(tokens, plan.page_count, plan.pages);
    if (replaced_prompt_end_node_ == endpoint) {
        prompt_end = true;
    }
    replaced_prompt_end_node_ = kInvalidNode;
    if (nodes_[endpoint].entry_id != 0) {
        const Entry* old = find_entry(nodes_[endpoint].entry_id);
        prompt_end = prompt_end || (old != nullptr && old->prompt_end);
        remove_entry(nodes_[endpoint].entry_id);
    }
    if (prompt_end) {
        for (uint32_t cur = nodes_[endpoint].parent; cur != 0u; cur = nodes_[cur].parent) {
            Entry* e = find_entry(nodes_[cur].entry_id);
            if (e != nullptr) e->prompt_end = false;
        }
    }
    Entry entry;
    entry.id = next_entry_id_++;
    entry.position = plan.page_count * page_tokens_;
    entry.node = endpoint;
    entry.payload = payload;
    entry.last_used = ++clock_;
    entry.prompt_end = prompt_end;
    entry.pages = plan.pages;
    for (PageId page : entry.pages) {
        if (page < page_refcount_.size()) ++page_refcount_[page];
    }
    const uint64_t id = entry.id;
    entries_.push_back(std::move(entry));
    nodes_[endpoint].entry_id = id;
    ++stats_.saves;
    prune_chain(id);
}

Result<uint64_t> PrefixKVStore::save(
    PrefixSequenceSet& seqs,
    std::span<const uint32_t> tokens,
    uint32_t position,
    uint64_t payload,
    hipStream_t stream,
    bool prompt_end) {
    bind_pools();
    if ((!pools_.empty() && seqs.rank_count() != pools_.size()) ||
        (pools_.empty() && seqs.rank_count() != 1u)) {
        return Status::invalid_argument("prefix sequence rank count mismatch", __FILE__,
                                        __LINE__);
    }
    SavePlan plan;
    Status st = prepare_save(seqs, tokens, position, plan, stream);
    if (!st.ok()) return st;
    if (plan.too_short) {
        ++stats_.skipped_too_short;
        return Status::out_of_range("prefix is shorter than min_prefix_tokens",
                                    __FILE__, __LINE__);
    }
    st = fill_pages(plan, seqs);
    if (!st.ok()) return st;
    const uint64_t saved_id = next_entry_id_;
    register_entry(plan, tokens, payload, prompt_end);
    return saved_id;
}

PrefixKVHit PrefixKVStore::lookup(std::span<const uint32_t> tokens,
                                uint32_t max_position) {
    bind_pools();
    ++stats_.lookups;
    const WalkResult result = walk(tokens, max_position);
    PrefixKVHit hit;
    hit.match_tokens = result.matched_pages * page_tokens_;
    if (result.entry_id != 0) {
        Entry* entry = find_entry(result.entry_id);
        if (entry != nullptr) {
            hit.entry_id = entry->id;
            hit.position = entry->position;
            hit.payload = entry->payload;
            entry->last_used = ++clock_;
            ++entry->hits;
            update_pin();
            ++stats_.hits;
            return hit;
        }
    }
    ++stats_.misses;
    return hit;
}

Status PrefixKVStore::restore_pages(
    const PrefixKVHit& hit,
    PrefixSequenceSet& seqs,
    hipStream_t stream) {
    bind_pools();
    Entry* entry = find_entry(hit.entry_id);
    if (entry == nullptr) {
        return Status::invalid_argument("prefix entry not found", __FILE__, __LINE__);
    }
    if (pools_.empty() || seqs.rank_count() != pools_.size()) {
        return Status::invalid_argument("prefix sequence rank count mismatch", __FILE__,
                                        __LINE__);
    }
    const uint32_t page_count = entry->position / page_tokens_;
    std::vector<std::vector<PageId>> pages(seqs.rank_count());
    std::vector<std::vector<uint8_t>> owned(seqs.rank_count());
    for (auto& list : pages) list.reserve(page_count);
    for (auto& list : owned) list.reserve(page_count);
    for (uint32_t i = 0; i < page_count; ++i) {
        const PageId cache_page = entry->pages[i];
        const PageId pool_page = page_index_[cache_page];
        if (pool_page == kInvalidPageId) {
            return Status::invalid_state("prefix page missing", __FILE__, __LINE__);
        }
        pages[0].push_back(pool_page);
        owned[0].push_back(0u);
        for (uint32_t r = 1; r < seqs.rank_count(); ++r) {
            if (cache_page >= shard_hot_index_[r].size() ||
                shard_hot_index_[r][cache_page] == kInvalidPageId) {
                return Status::invalid_state("prefix shard page missing", __FILE__,
                                             __LINE__);
            }
            pages[r].push_back(shard_hot_index_[r][cache_page]);
            owned[r].push_back(0u);
        }
    }
    for (uint32_t r = 0; r < seqs.rank_count(); ++r) {
        const Status st = seqs.rank(r).append_pages(pages[r], owned[r], stream);
        if (!st.ok()) {
            for (uint32_t j = 0; j < r; ++j) {
                (void)seqs.rank(j).rollback_pages(0u, stream);
            }
            return st;
        }
    }
    ++stats_.restores;
    return Status::make_ok();
}

Status PrefixKVStore::erase(uint64_t entry_id) {
    if (find_entry(entry_id) == nullptr) {
        return Status::invalid_argument("prefix entry not found", __FILE__, __LINE__);
    }
    remove_entry(entry_id);
    ++stats_.entries_evicted;
    return Status::make_ok();
}

Result<uint64_t> PrefixKVStore::payload_for(uint64_t entry_id) const {
    for (const Entry& entry : entries_) {
        if (entry.id == entry_id) return entry.payload;
    }
    return Status::invalid_argument("prefix entry not found", __FILE__, __LINE__);
}

Result<uint32_t> PrefixKVStore::position_for(uint64_t entry_id) const {
    for (const Entry& entry : entries_) {
        if (entry.id == entry_id) return entry.position;
    }
    return Status::invalid_argument("prefix entry not found", __FILE__, __LINE__);
}

Result<uint64_t> PrefixKVStore::evict_lru() {
    return evict_capacity_entry(kInvalidNode);
}

Result<uint64_t> PrefixKVStore::evict_capacity_entry(uint32_t prospective_parent) {
    Entry* victim = find_victim_entry(prospective_parent);
    if (victim == nullptr) {
        return Status::insufficient_memory("prefix cache has no entries to evict",
                                           __FILE__, __LINE__);
    }
    const uint64_t id = victim->id;
    remove_entry(id);
    ++stats_.entries_evicted;
    return id;
}

Result<uint64_t> PrefixKVStore::evict_for_save(std::span<const uint32_t> tokens,
                                               uint32_t position,
                                               bool prompt_end) {
    replaced_prompt_end_node_ = kInvalidNode;
    if (config_.policy != PrefixCachePolicy::KeepAll &&
        position >= config_.min_prefix_tokens &&
        tokens.size() >= position &&
        page_tokens_ > 0u) {
        const uint32_t query_pages = position / page_tokens_;
        uint32_t node = 0u;
        uint32_t consumed = 0u;
        bool extending_leaf = true;
        std::vector<uint64_t> ancestor_ids;
        std::vector<uint32_t> ancestor_positions;
        std::vector<uint32_t> ancestor_nodes;
        while (consumed < query_pages) {
            uint32_t child = kInvalidNode;
            uint32_t matched_edge_pages = 0u;
            if (!find_child(node, tokens, query_pages, consumed, child, matched_edge_pages)) {
                if (!nodes_[node].children.empty()) extending_leaf = false;
                break;
            }
            const uint32_t edge_pages =
                static_cast<uint32_t>(nodes_[child].edge_pages.size());
            consumed += matched_edge_pages;
            if (matched_edge_pages < edge_pages) {
                extending_leaf = false;
                break;
            }
            node = child;
            if (nodes_[child].entry_id != 0u) {
                const Entry* e = find_entry(nodes_[child].entry_id);
                if (e != nullptr) {
                    if (e->position == query_pages * page_tokens_) {
                        const uint64_t id = e->id;
                        const bool was_prompt_end = e->prompt_end;
                        remove_entry(id);
                        if (was_prompt_end) replaced_prompt_end_node_ = child;
                        return id;
                    }
                    ancestor_ids.push_back(e->id);
                    ancestor_positions.push_back(e->position);
                    ancestor_nodes.push_back(child);
                }
            }
        }
        if (extending_leaf && node != 0u && nodes_[node].children.empty() &&
            !ancestor_positions.empty()) {
            const std::vector<uint32_t> child_counts = compute_child_entry_counts();
            std::size_t first = ancestor_ids.size();
            while (first > 0u && child_counts[ancestor_nodes[first - 1u]] < 2u) --first;
            std::vector<uint32_t> tentative(ancestor_positions.begin() + first, ancestor_positions.end());
            tentative.push_back(position);
            std::vector<uint32_t> keep;
            select_retained_positions(config_.policy, tentative, config_.save_interval, keep);
            uint64_t victim_id = 0u;
            uint64_t victim_last_used = 0u;
            for (std::size_t i = first; i < ancestor_ids.size(); ++i) {
                if (std::binary_search(keep.begin(), keep.end(), ancestor_positions[i])) {
                    continue;
                }
                if (is_pinned(ancestor_ids[i])) continue;
                const Entry* e = find_entry(ancestor_ids[i]);
                if (e == nullptr) continue;
                if (e->prompt_end && !prompt_end) continue;
                if (victim_id == 0u || e->last_used < victim_last_used) {
                    victim_id = e->id;
                    victim_last_used = e->last_used;
                }
            }
            if (victim_id != 0u) {
                remove_entry(victim_id);
                ++stats_.entries_pruned;
                return victim_id;
            }
        }
        if (consumed < query_pages && !ancestor_nodes.empty()) {
            return evict_capacity_entry(ancestor_nodes.back());
        }
    }
    return evict_lru();
}

Result<uint64_t> PrefixKVStore::lru_entry_id() const {
    const Entry* lru = nullptr;
    for (const Entry& entry : entries_) {
        if (lru == nullptr || entry.last_used < lru->last_used) lru = &entry;
    }
    if (lru == nullptr) {
        return Status::insufficient_memory("prefix cache has no entries", __FILE__,
                                           __LINE__);
    }
    return lru->id;
}

std::vector<uint64_t> PrefixKVStore::lru_entry_ids() const {
    std::vector<const Entry*> ordered;
    ordered.reserve(entries_.size());
    for (const Entry& entry : entries_) ordered.push_back(&entry);
    std::sort(ordered.begin(), ordered.end(), [](const Entry* a, const Entry* b) {
        return a->last_used < b->last_used;
    });
    std::vector<uint64_t> ids;
    ids.reserve(ordered.size());
    for (const Entry* entry : ordered) ids.push_back(entry->id);
    return ids;
}

bool PrefixKVStore::evict_one_leaf(std::span<const uint8_t> eligible) {
    uint32_t best = kInvalidNode;
    uint64_t best_used = 0;
    for (uint32_t node = 1; node < static_cast<uint32_t>(nodes_.size()); ++node) {
        const RadixNode& n = nodes_[node];
        if (n.edge_pages.empty()) continue;
        if (!n.children.empty()) continue;
        if (n.entry_id != 0) continue;
        if (!eligible.empty() && !eligible[node]) continue;
        bool reclaimable = true;
        for (PageId page : n.edge_pages) {
            if (page < page_refcount_.size() && page_refcount_[page] != 0) {
                reclaimable = false;
                break;
            }
        }
        if (!reclaimable) continue;
        if (best == kInvalidNode || n.last_used < best_used) {
            best = node;
            best_used = n.last_used;
        }
    }
    if (best == kInvalidNode) return false;
    for (PageId page : nodes_[best].edge_pages) {
        release_page(page);
        ++stats_.pages_evicted;
    }
    remove_node(best);
    return true;
}

Status PrefixKVStore::reclaim_pages(uint32_t rank, uint32_t needed,
                                    ::shelf::state::KVReclaimTarget target) {
    PagedKVPool* pool = pool_for_rank(rank);
    if (pool == nullptr) {
        return Status::invalid_argument("prefix rank out of range", __FILE__, __LINE__);
    }
    auto available_for_target = [pool, target]() -> uint32_t {
        switch (target) {
            case ::shelf::state::KVReclaimTarget::Vram:
                return pool->num_vram_free_pages();
            case ::shelf::state::KVReclaimTarget::Sink:
                return pool->num_free_sink_slots();
            case ::shelf::state::KVReclaimTarget::Host:
                return pool->num_host_free_pages();
            case ::shelf::state::KVReclaimTarget::Any:
            default:
                return pool->num_truly_free_pages();
        }
    };
    if (available_for_target() >= needed) return Status::make_ok();
    std::vector<uint8_t> eligible;
    if (target != ::shelf::state::KVReclaimTarget::Any) {
        const auto& index = rank == 0u ? page_index_ : shard_hot_index_[rank];
        const bool host = target == ::shelf::state::KVReclaimTarget::Host;
        eligible.resize(nodes_.size(), 0u);
        std::vector<uint32_t> pending{0u};
        while (!pending.empty()) {
            const auto node = pending.back();
            pending.pop_back();
            const auto& n = nodes_[node];
            if (!eligible[node]) {
                for (PageId id : n.edge_pages) {
                    const auto page = index[id];
                    if (page == kInvalidPageId || pool->sequence_refs(page) != 0u) continue;
                    const bool match = target == ::shelf::state::KVReclaimTarget::Sink
                        ? pool->page_sink_slot(page) != ::shelf::state::kInvalidSinkSlot
                        : (page >= pool->vram_num_pages()) == host;
                    if (match) {
                        eligible[node] = 1u;
                        break;
                    }
                }
            }
            for (auto child : n.children) {
                eligible[child] = eligible[node];
                pending.push_back(child);
            }
        }
    }
    const uint32_t limit = static_cast<uint32_t>(entries_.size() + nodes_.size()) + 16u;
    for (uint32_t guard = 0;
         guard < limit && available_for_target() < needed; ++guard) {
        if (evict_one_leaf(eligible)) continue;
        Entry* victim = find_reclaim_victim(eligible);
        if (victim == nullptr) break;
        const uint64_t id = victim->id;
        remove_entry(id);
        ++stats_.entries_evicted;
    }
    if (available_for_target() < needed) {
        return Status::insufficient_memory("prefix cache cannot reclaim KV pages",
                                           __FILE__, __LINE__);
    }
    return Status::make_ok();
}

PrefixKVStats PrefixKVStore::stats() const noexcept {
    PrefixKVStats snapshot = stats_;
    snapshot.entries = static_cast<uint32_t>(entries_.size());
    snapshot.hot_pages = hot_pages_used_;
    uint32_t nodes = 0;
    for (const RadixNode& node : nodes_) {
        if (!node.edge_pages.empty()) ++nodes;
    }
    snapshot.radix_nodes = nodes;
    return snapshot;
}

}  // namespace prefix
}  // namespace inference
}  // namespace shelf
