#include <shelf/engine/scheduler/batch_scheduler.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

using namespace shelf;
using namespace shelf::engine;
using namespace shelf::engine::scheduler;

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

class EchoRunner final : public IModelRunner {
 public:
    EchoRunner() {
        info_.vocab_size = 256u;
        info_.page_size = 16u;
        info_.stop_tokens.push_back(99);
        caps_.supports_fused_sampling = true;
        caps_.supports_prefix_state_snapshot = true;
    }

    const models::ModelRuntimeInfo& runtime_info() const noexcept override { return info_; }
    RunnerCapabilities capabilities() const noexcept override { return caps_; }
    std::vector<state::StateSlotSpec> state_specs() const override { return {}; }
    Status bind_resources(state::OpaqueStatePool*, tp::P2pRingGroup*, std::span<const int>) override {
        return Status::make_ok();
    }
    Status shutdown() noexcept override { return Status::make_ok(); }

    Status forward_step(const StepBatch& batch, StepOutput& output) override {
        output.already_sampled = true;
        output.num_output_rows = batch.num_seqs;
        for (std::uint32_t i = 0u; i < batch.num_seqs; ++i) {
            const std::uint32_t last_idx = batch.seq_offsets[i + 1u] - 1u;
            const std::int32_t tok = batch.token_ids[last_idx];
            output.sampled_tokens_host[i] = tok + 1;
            slot_state_[batch.slot_ids[i]] = static_cast<std::uint8_t>((tok + 1) & 0xFF);
        }
        return Status::make_ok();
    }

    Status export_slot_state(std::uint32_t slot_id, std::vector<std::uint8_t>& out_blob) override {
        out_blob.assign(8u, slot_state_[slot_id]);
        return Status::make_ok();
    }

    Status import_slot_state(std::uint32_t slot_id, std::span<const std::uint8_t> blob) override {
        if (!blob.empty()) {
            slot_state_[slot_id] = blob[0];
        }
        return Status::make_ok();
    }

 private:
    models::ModelRuntimeInfo info_{};
    RunnerCapabilities caps_{};
    std::map<std::uint32_t, std::uint8_t> slot_state_;
};

void test_continuous_batching_and_prefix_reuse() {
    EchoRunner runner;
    BatchSchedulerConfig cfg{};
    cfg.max_concurrent_requests = 2u;
    cfg.max_seq_len = 128u;
    cfg.page_tokens = 16u;
    cfg.enable_prefix_cache = true;
    cfg.prefix_cache_config.max_entries = 8u;
    cfg.prefix_cache_config.policy = inference::prefix::PrefixCachePolicy::KeepAll;

    auto sched = take(BatchScheduler::create(runner, cfg));

    BatchRequest r1{};
    r1.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    r1.max_new_tokens = 3u;
    const auto id1 = take(sched->admit(std::move(r1)));

    BatchRequest r2{};
    r2.prompt_tokens = {98};
    r2.max_new_tokens = 5u;
    const auto id2 = take(sched->admit(std::move(r2)));

    std::vector<std::int32_t> out1;
    std::vector<std::int32_t> out2;
    BatchFinishReason reason1 = BatchFinishReason::None;
    BatchFinishReason reason2 = BatchFinishReason::None;

    while (sched->has_pending()) {
        const auto step = take(sched->step());
        for (const auto& ev : step.events) {
            if (ev.request_id == id1) {
                out1.push_back(ev.token);
                if (ev.finished) reason1 = ev.finish_reason;
            } else if (ev.request_id == id2) {
                out2.push_back(ev.token);
                if (ev.finished) reason2 = ev.finish_reason;
            }
        }
    }

    require(out1.size() == 3u && out1[0] == 17 && out1[1] == 18 && out1[2] == 19,
            "req1 generated 3 tokens");
    require(reason1 == BatchFinishReason::MaxNewTokens, "req1 hit max_new_tokens");
    require(out2.size() == 1u && out2[0] == 99 && reason2 == BatchFinishReason::Eos,
            "req2 hit EOS immediately");

    BatchRequest r3{};
    r3.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    r3.max_new_tokens = 2u;
    const auto id3 = take(sched->admit(std::move(r3)));
    std::vector<std::int32_t> out3;
    while (sched->has_pending()) {
        const auto step = take(sched->step());
        for (const auto& ev : step.events) {
            if (ev.request_id == id3) out3.push_back(ev.token);
        }
    }
    require(out3.size() == 2u && out3[0] == 18 && out3[1] == 19, "req3 reused prefix");
    require(sched->diagnostics().prefix_hits >= 1u, "prefix hit counter incremented");

    BatchRequest r4{};
    r4.prompt_tokens = {5, 6};
    r4.max_new_tokens = 4u;
    const auto id4 = take(sched->admit(std::move(r4)));
    require(sched->cancel(id4).ok() && !sched->has_pending(), "cancel queued request");
    require(sched->shutdown().ok(), "scheduler shutdown");
}

}

int main() try {
    test_continuous_batching_and_prefix_reuse();
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "test_batch_scheduler_cpu failed: %s\n", error.what());
    return 1;
}
