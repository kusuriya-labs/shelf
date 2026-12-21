#include <shelf/models/mistral5/state/slot_pool.h>

namespace shelf::mistral5 {

Status SlotPagePool::init(
    std::uint32_t max_slots,
    std::uint32_t max_seq_len,
    std::uint32_t page_size,
    std::uint32_t dcp_world,
    std::uint32_t total_local_pages_per_rank) {
    inference::prefix::PagedRadixPoolConfig cfg{};
    cfg.max_slots = max_slots;
    cfg.max_seq_len = max_seq_len;
    cfg.max_seq_len_cap = kMistral5MaxSeqLenCap;
    cfg.page_size = page_size;
    cfg.world_size = dcp_world;
    cfg.total_local_pages_per_rank = total_local_pages_per_rank;
    cfg.distribution = inference::prefix::PageDistributionMode::RoundRobinModulo;
    Status st = pool_.init(cfg);
    if (!st.ok()) return st;
    slots_.assign(max_slots, SlotState{});
    return Status::make_ok();
}

void SlotPagePool::reset_all() {
    pool_.reset_all();
    for (auto& s : slots_) s = SlotState{};
}

void SlotPagePool::configure_prefix_cache(RadixConfig config) {
    prefix_config_ = config;
    inference::prefix::PagedRadixCacheConfig cfg{};
    cfg.max_entries = config.max_entries;
    cfg.save_interval = config.save_interval;
    cfg.host_bytes = config.host_bytes;
    cfg.policy = inference::prefix::PrefixCachePolicy::KeepAll;
    pool_.configure_prefix_cache(cfg);
}

void SlotPagePool::clear_prefix_cache() {
    pool_.clear_prefix_cache();
}

void SlotPagePool::sync_slot_from_pool(std::uint32_t slot_id) {
    if (slot_id >= slots_.size()) return;
    const auto& src = pool_.slot(slot_id);
    auto& dst = slots_[slot_id];
    dst.restored_tokens = src.restored_tokens;
    dst.active = src.active;
    dst.prompt_len = src.prompt_len;
    dst.seq_len = src.seq_len;
    dst.max_new_tokens = src.max_new_tokens;
    dst.local_pages = src.local_pages;
}

const PrefixCheckpoint* SlotPagePool::attach_prefix(
    std::uint32_t slot_id, std::span<const std::int32_t> prompt) {
    if (slot_id < slots_.size()) pool_.set_slot_seq_len(slot_id, slots_[slot_id].seq_len);
    const PrefixCheckpoint* hit = pool_.attach_prefix(slot_id, prompt);
    if (hit != nullptr) sync_slot_from_pool(slot_id);
    return hit;
}

bool SlotPagePool::reserve_prefix(std::span<const std::int32_t> tokens, std::size_t bytes,
                                  std::vector<std::byte>* reuse) {
    return pool_.reserve_prefix(tokens, bytes, reuse);
}

void SlotPagePool::save_prefix(std::uint32_t slot_id, std::span<const std::int32_t> tokens,
                               std::int32_t next_token, std::vector<std::byte> state) {
    if (slot_id < slots_.size()) pool_.set_slot_seq_len(slot_id, slots_[slot_id].seq_len);
    pool_.save_prefix(slot_id, tokens, next_token, std::move(state));
}

Result<PageCopy> SlotPagePool::make_tail_writable(std::uint32_t slot_id) {
    if (slot_id < slots_.size()) pool_.set_slot_seq_len(slot_id, slots_[slot_id].seq_len);
    auto res = pool_.make_tail_writable(slot_id);
    if (res.ok()) sync_slot_from_pool(slot_id);
    return res;
}

Result<std::uint32_t> SlotPagePool::acquire_slot(std::uint32_t prompt_len,
                                                 std::uint32_t max_new_tokens) {
    auto res = pool_.acquire_slot(prompt_len, max_new_tokens);
    if (!res.ok()) return res;
    const std::uint32_t id = res.value();
    slots_[id] = SlotState{};
    sync_slot_from_pool(id);
    return id;
}

Status SlotPagePool::ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len) {
    Status st = pool_.ensure_pages(slot_id, required_global_len);
    if (st.ok()) {
        const auto saved_seq = slots_[slot_id].seq_len;
        sync_slot_from_pool(slot_id);
        slots_[slot_id].seq_len = saved_seq;
    }
    return st;
}

Status SlotPagePool::release_slot(std::uint32_t slot_id) {
    Status st = pool_.release_slot(slot_id);
    if (st.ok() && slot_id < slots_.size()) {
        slots_[slot_id] = SlotState{};
    }
    return st;
}

}
