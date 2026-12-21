#include <shelf/engine/scheduler/prefix_manager.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

using namespace shelf;
using namespace shelf::engine;
using namespace shelf::engine::scheduler;
using namespace shelf::inference::prefix;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <class T>
T take(Result<T> res) {
    require(res.ok(), res.status().message().c_str());
    return res.release();
}

class StateSnapshotRunner final : public IModelRunner {
 public:
    StateSnapshotRunner() {
        info_.vocab_size = 1024u;
        info_.page_size = 16u;
        caps_.supports_prefix_state_snapshot = true;
    }

    const models::ModelRuntimeInfo& runtime_info() const noexcept override { return info_; }
    RunnerCapabilities capabilities() const noexcept override { return caps_; }
    std::vector<state::StateSlotSpec> state_specs() const override { return {}; }
    Status bind_resources(state::OpaqueStatePool*, tp::P2pRingGroup*, std::span<const int>) override {
        return Status::make_ok();
    }
    Status shutdown() noexcept override { return Status::make_ok(); }
    Status forward_step(const StepBatch&, StepOutput&) override { return Status::make_ok(); }

    Status export_slot_state(std::uint32_t slot_id, std::vector<std::uint8_t>& out_blob) override {
        auto it = slot_blobs_.find(slot_id);
        if (it == slot_blobs_.end()) {
            out_blob.assign(16u, static_cast<std::uint8_t>(slot_id + 1u));
        } else {
            out_blob = it->second;
        }
        return Status::make_ok();
    }

    Status import_slot_state(std::uint32_t slot_id, std::span<const std::uint8_t> blob) override {
        slot_blobs_[slot_id].assign(blob.begin(), blob.end());
        return Status::make_ok();
    }

    void set_slot_marker(std::uint32_t slot_id, std::uint8_t marker) {
        slot_blobs_[slot_id].assign(16u, marker);
    }

    std::uint8_t get_slot_marker(std::uint32_t slot_id) const {
        auto it = slot_blobs_.find(slot_id);
        return (it != slot_blobs_.end() && !it->second.empty()) ? it->second[0] : 0u;
    }

 private:
    models::ModelRuntimeInfo info_{};
    RunnerCapabilities caps_{};
    std::map<std::uint32_t, std::vector<std::uint8_t>> slot_blobs_;
};

void test_prefix_manager_roundtrip() {
    PrefixManager mgr;
    PagedRadixPoolConfig pool_cfg{};
    pool_cfg.max_slots = 4u;
    pool_cfg.max_seq_len = 256u;
    pool_cfg.page_size = 16u;
    pool_cfg.world_size = 1u;
    pool_cfg.total_local_pages_per_rank = 32u;

    PagedRadixCacheConfig cache_cfg{};
    cache_cfg.max_entries = 8u;
    cache_cfg.host_bytes = 1024u * 1024u;
    cache_cfg.policy = PrefixCachePolicy::KeepAll;

    require(mgr.init(pool_cfg, cache_cfg).ok(), "init PrefixManager");
    require(mgr.initialized() && mgr.can_admit(32u, 16u), "can admit initial request");

    StateSnapshotRunner runner;
    const std::vector<std::int32_t> prompt_a = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    };

    const std::uint32_t slot0 = take(mgr.acquire_slot(32u, 16u));
    require(mgr.ensure_pages(slot0, 32u).ok(), "ensure pages slot0");
    const auto miss = take(mgr.restore_prefix_for_slot(slot0, prompt_a, runner));
    require(!miss.hit && miss.restored_tokens == 0u, "initial lookup misses");

    runner.set_slot_marker(slot0, 0xABu);
    mgr.set_slot_seq_len(slot0, 32u);
    require(mgr.capture_prefix_for_slot(slot0, prompt_a, 99, runner).ok(), "capture prefix slot0");
    require(mgr.prefix_entries() == 1u && mgr.verify_invariants(), "prefix entry recorded");
    require(mgr.release_slot(slot0).ok(), "release slot0");

    std::vector<std::int32_t> prompt_b = prompt_a;
    prompt_b.push_back(99);
    prompt_b.push_back(100);
    const std::uint32_t slot1 = take(mgr.acquire_slot(static_cast<std::uint32_t>(prompt_b.size()), 16u));
    const auto hit = take(mgr.restore_prefix_for_slot(slot1, prompt_b, runner));
    require(hit.hit && hit.restored_tokens == 32u && hit.next_token == 99, "prefix hit restored");
    require(runner.get_slot_marker(slot1) == 0xABu, "runner state blob imported into slot1");
    require(mgr.ensure_pages(slot1, static_cast<std::uint32_t>(prompt_b.size())).ok(), "ensure tail pages");
    require(mgr.make_tail_writable(slot1).ok(), "make_tail_writable");
    require(mgr.release_slot(slot1).ok(), "release slot1");
    require(mgr.verify_invariants(), "invariants hold after release");

    mgr.clear_cache();
    require(mgr.prefix_entries() == 0u && mgr.verify_invariants(), "cache cleared cleanly");
}

}

int main() try {
    test_prefix_manager_roundtrip();
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "test_prefix_manager_cpu failed: %s\n", error.what());
    return 1;
}
