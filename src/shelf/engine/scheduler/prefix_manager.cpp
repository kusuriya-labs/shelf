#include <shelf/engine/scheduler/prefix_manager.h>

#include <cstring>
#include <utility>

namespace shelf::engine::scheduler {

Status PrefixManager::init(
    const inference::prefix::PagedRadixPoolConfig& pool_config,
    const inference::prefix::PagedRadixCacheConfig& cache_config) {
    Status st = pool_.init(pool_config);
    if (!st.ok()) {
        return st;
    }
    pool_.configure_prefix_cache(cache_config);
    initialized_ = true;
    return Status::make_ok();
}

void PrefixManager::reset_all() {
    if (initialized_) {
        pool_.reset_all();
    }
}

void PrefixManager::clear_cache() {
    if (initialized_) {
        pool_.clear_prefix_cache();
    }
}

bool PrefixManager::can_admit(
    std::uint32_t prompt_len,
    std::uint32_t max_new_tokens) const noexcept {
    return initialized_ && pool_.can_admit(prompt_len, max_new_tokens);
}

Result<std::uint32_t> PrefixManager::acquire_slot(
    std::uint32_t prompt_len,
    std::uint32_t max_new_tokens) {
    if (!initialized_) {
        return Status::invalid_state("PrefixManager is not initialized", __FILE__, __LINE__);
    }
    return pool_.acquire_slot(prompt_len, max_new_tokens);
}

Status PrefixManager::ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len) {
    if (!initialized_) {
        return Status::invalid_state("PrefixManager is not initialized", __FILE__, __LINE__);
    }
    return pool_.ensure_pages(slot_id, required_global_len);
}

Status PrefixManager::release_slot(std::uint32_t slot_id) {
    if (!initialized_) {
        return Status::invalid_state("PrefixManager is not initialized", __FILE__, __LINE__);
    }
    return pool_.release_slot(slot_id);
}

Result<PrefixRestoreResult> PrefixManager::restore_prefix_for_slot(
    std::uint32_t slot_id,
    std::span<const std::int32_t> prompt,
    IModelRunner& runner) {
    if (!initialized_) {
        return Status::invalid_state("PrefixManager is not initialized", __FILE__, __LINE__);
    }
    PrefixRestoreResult res{};
    const auto* cp = pool_.attach_prefix(slot_id, prompt);
    if (cp == nullptr) {
        return res;
    }
    if (!cp->state.empty()) {
        const auto* raw = reinterpret_cast<const std::uint8_t*>(cp->state.data());
        Status st = runner.import_slot_state(
            slot_id, std::span<const std::uint8_t>(raw, cp->state.size()));
        if (!st.ok()) {
            return st;
        }
    }
    res.restored_tokens = cp->position;
    res.next_token = cp->next_token;
    res.hit = true;
    return res;
}

Status PrefixManager::capture_prefix_for_slot(
    std::uint32_t slot_id,
    std::span<const std::int32_t> tokens,
    std::int32_t next_token,
    IModelRunner& runner) {
    if (!initialized_) {
        return Status::invalid_state("PrefixManager is not initialized", __FILE__, __LINE__);
    }
    if (tokens.empty()) {
        return Status::make_ok();
    }
    std::vector<std::uint8_t> exported;
    if (runner.capabilities().supports_prefix_state_snapshot) {
        Status st = runner.export_slot_state(slot_id, exported);
        if (!st.ok()) {
            return st;
        }
    }
    std::vector<std::byte> storage;
    if (!pool_.reserve_prefix(tokens, exported.size(), &storage)) {
        return Status::make_ok();
    }
    storage.resize(exported.size());
    if (!exported.empty()) {
        std::memcpy(storage.data(), exported.data(), exported.size());
    }
    pool_.save_prefix(slot_id, tokens, next_token, std::move(storage));
    return Status::make_ok();
}

Result<inference::prefix::PagedRadixPageCopy> PrefixManager::make_tail_writable(
    std::uint32_t slot_id) {
    if (!initialized_) {
        return Status::invalid_state("PrefixManager is not initialized", __FILE__, __LINE__);
    }
    return pool_.make_tail_writable(slot_id);
}

}
