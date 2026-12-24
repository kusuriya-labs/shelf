#include <shelf/inference/execution/direct_ops.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL:%d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

struct DummyModelState {
    int* destroyed_counter = nullptr;
    int calls = 0;
    ~DummyModelState() {
        if (destroyed_counter != nullptr) ++(*destroyed_counter);
    }
};

shelf::Status dummy_direct_run(
    void* model_state,
    shelf::execution::HostExecutionContext&,
    hipStream_t) {
    auto* st = static_cast<DummyModelState*>(model_state);
    if (st != nullptr) ++st->calls;
    return shelf::Status::make_ok();
}

void test_direct_workspace_bump_and_scope() {
    alignas(256) uint8_t backing[4096]{};
    shelf::execution::DirectWorkspace ws(backing, sizeof(backing));
    CHECK(ws.used() == 0u);
    CHECK(ws.capacity() == sizeof(backing));
    CHECK(ws.remaining() == sizeof(backing));

    auto a = ws.alloc<float>(10u);
    CHECK(a.ok());
    CHECK(reinterpret_cast<uintptr_t>(a.value()) == reinterpret_cast<uintptr_t>(backing));
    CHECK(ws.used() == 40u);

    {
        shelf::execution::DirectWorkspace::Scope scope(ws);
        auto b = ws.alloc<uint8_t>(100u);
        CHECK(b.ok());
        CHECK(reinterpret_cast<uintptr_t>(b.value()) == reinterpret_cast<uintptr_t>(backing + 256u));
        CHECK(ws.used() == 356u);

        auto c = ws.alloc<float>(500u);
        CHECK(c.ok());
        CHECK(reinterpret_cast<uintptr_t>(c.value()) == reinterpret_cast<uintptr_t>(backing + 512u));
        CHECK(ws.used() == 2512u);

        auto oom = ws.alloc_bytes(4096u);
        CHECK(!oom.ok());
    }

    CHECK(ws.used() == 40u);
    auto d = ws.alloc<uint8_t>(100u);
    CHECK(d.ok());
    CHECK(reinterpret_cast<uintptr_t>(d.value()) == reinterpret_cast<uintptr_t>(backing + 256u));

    shelf::execution::DirectWorkspace null_ws(nullptr, 1024u);
    auto fail = null_ws.alloc_bytes(64u);
    CHECK(!fail.ok());
}

void test_direct_forward_hooks_lifecycle() {
    int destroyed = 0;
    {
        shelf::runtime::ExecutorConfig cfg{};
        CHECK(!cfg.direct_forward.active());

        auto state = std::make_shared<DummyModelState>();
        state->destroyed_counter = &destroyed;
        cfg.direct_forward.run = &dummy_direct_run;
        cfg.direct_forward.state = state;
        cfg.direct_forward.plan_spec.workspace_bytes = 65536u;
        cfg.direct_forward.plan_spec.needs_exl3_workspace = true;
        cfg.direct_forward.plan_spec.external_input_count = 1u;
        cfg.direct_forward.plan_spec.external_output_count = 4u;
        CHECK(cfg.direct_forward.active());

        shelf::runtime::ExecutorConfig copy = cfg;
        CHECK(copy.direct_forward.active());
        CHECK(copy.direct_forward.state.get() == state.get());

        shelf::execution::HostExecutionContext ctx{};
        shelf::Status st = copy.direct_forward.run(copy.direct_forward.state.get(), ctx, nullptr);
        CHECK(st.ok());
        CHECK(state->calls == 1);
        CHECK(destroyed == 0);
    }
    CHECK(destroyed == 1);
}

void test_direct_only_plan_executor() {
    shelf::runtime::ExecutorModelInput input{};
    input.model.geometry.hidden_size = 256u;
    input.model.geometry.vocab_size = 1024u;
    input.model.geometry.num_layers = 2u;

    shelf::runtime::ExecutorConfig config{};
    config.max_batch_rows = 16u;
    config.max_scheduled_requests = 4u;
    config.rope.rotary_dim = 64u;
    config.direct_forward.run = &dummy_direct_run;
    config.direct_forward.plan_spec.workspace_bytes = 32768u;
    config.direct_forward.plan_spec.external_input_count = 1u;
    config.direct_forward.plan_spec.external_output_count = 4u;
    config.direct_forward.plan_spec.needs_exl3_workspace = true;

    auto plan_res = shelf::runtime::plan_executor(std::move(input), 4u, config);
    CHECK(plan_res.ok());
    const auto& plan = plan_res.value();
    CHECK(plan.direct_only);
    CHECK(plan.direct_needs_exl3_workspace);
    CHECK(!plan.direct_needs_qsa_workspace);
    CHECK(plan.external_input_count == 1u);
    CHECK(plan.external_output_count == 4u);
    CHECK(plan.max_program_workspace_bytes == 32768u);
    CHECK(plan.max_staging_bytes == 0u);
    CHECK(plan.logits_width == 1024u);
    CHECK(plan.arena_bytes > 0u);
}

void test_prefix_capture_two_phase_helper() {
    shelf::execution::HostExecutionContext ctx{};
    shelf::runtime::DeviceRequestDescriptor orig_req{};
    shelf::runtime::DeviceRequestDescriptor p1_req{};
    shelf::runtime::DeviceRequestDescriptor p2_req{};
    ctx.device_requests = &orig_req;
    ctx.staged_requests = &orig_req;
    ctx.num_requests = 3u;
    ctx.staged_request_count = 3u;
    ctx.staged_verify_request_count = 1u;

    int call_order = 0;
    auto st0 = shelf::execution::direct_prefix_capture_two_phase(
        ctx,
        [&](shelf::execution::HostExecutionContext& c) {
            CHECK(c.device_requests == &orig_req);
            call_order = 1;
            return shelf::Status::make_ok();
        },
        [&](shelf::execution::HostExecutionContext&) {
            CHECK(false);
            return shelf::Status::make_ok();
        });
    CHECK(st0.ok());
    CHECK(call_order == 1);

    ctx.prefix_capture_count = 2u;
    ctx.prefix_capture_phase1_device_requests = &p1_req;
    ctx.prefix_capture_phase1_staged_requests = &p1_req;
    ctx.prefix_capture_phase2_device_requests = &p2_req;
    ctx.prefix_capture_phase2_staged_requests = &p2_req;
    ctx.prefix_capture_phase2_verify_count = 0u;

    std::vector<int> trace;
    auto st1 = shelf::execution::direct_prefix_capture_two_phase(
        ctx,
        [&](shelf::execution::HostExecutionContext& c) {
            if (c.device_requests == &p1_req) {
                trace.push_back(1);
                CHECK(c.num_requests == 3u);
            } else if (c.device_requests == &p2_req) {
                trace.push_back(3);
                CHECK(c.num_requests == 2u);
                CHECK(c.staged_verify_request_count == 0u);
            } else {
                CHECK(false);
            }
            return shelf::Status::make_ok();
        },
        [&](shelf::execution::HostExecutionContext&) {
            trace.push_back(2);
            return shelf::Status::make_ok();
        });
    CHECK(st1.ok());
    CHECK(trace.size() == 3u && trace[0] == 1 && trace[1] == 2 && trace[2] == 3);
    CHECK(ctx.device_requests == &orig_req);
    CHECK(ctx.staged_requests == &orig_req);
    CHECK(ctx.num_requests == 3u);
    CHECK(ctx.staged_request_count == 3u);
    CHECK(ctx.staged_verify_request_count == 1u);
}

struct MockVocabCombineBarrier final : shelf::runtime::TpBarrierHook {
    std::size_t inbox_cap = 0u;
    bool argmax_ok = true;
    int argmax_calls = 0;
    int graph_sum_calls = 0;
    struct SumCall {
        const void* ptr = nullptr;
        uint64_t rows = 0u;
        uint64_t features = 0u;
        uint64_t row_stride = 0u;
        shelf::runtime::ValueDType dtype = shelf::runtime::ValueDType::BF16;
    };
    std::vector<SumCall> sum_calls;

    shelf::Status arrive(int, const shelf::runtime::TpSumTarget& target, hipStream_t,
                         bool) override {
        const std::size_t elem =
            target.dtype == shelf::runtime::ValueDType::F32 ? sizeof(float) : sizeof(uint16_t);
        const std::size_t bytes =
            static_cast<std::size_t>(target.rows) * target.feature_count * elem;
        if (inbox_cap != 0u && bytes > inbox_cap) {
            return shelf::Status::unsupported("tp inbox is not reserved", __FILE__, __LINE__);
        }
        sum_calls.push_back(SumCall{
            target.ptr, target.rows, target.feature_count, target.row_stride, target.dtype});
        return shelf::Status::make_ok();
    }

    shelf::Status record_graph_sum(int, uint32_t, uint32_t,
                                   const shelf::runtime::TpSumTarget& target, hipStream_t,
                                   bool) override {
        ++graph_sum_calls;
        sum_calls.push_back(SumCall{
            target.ptr, target.rows, target.feature_count, target.row_stride, target.dtype});
        return shelf::Status::make_ok();
    }

    bool supports_argmax_reduce() const noexcept override { return argmax_ok; }

    shelf::Status argmax_reduce(int, const shelf::runtime::TpArgmaxInvocation&) override {
        ++argmax_calls;
        return shelf::Status::make_ok();
    }

    std::size_t graph_inbox_capacity() const noexcept override { return inbox_cap; }
};

void test_direct_tp_vocab_combine_chunking_and_argmax() {
    constexpr uint32_t kVocab = 248320u;
    constexpr uint32_t kLocalCols = kVocab / 2u;
    constexpr uint32_t kRows = 16u;
    constexpr std::size_t kInbox8MiB = 8u * 1024u * 1024u;

    std::vector<float> dummy_logits(1u, 0.0f);
    int32_t dummy_sampled = 0;

    {
        shelf::execution::HostExecutionContext ctx{};
        ctx.sampled_ids_only = false;
        MockVocabCombineBarrier barrier{};
        barrier.inbox_cap = kInbox8MiB;
        shelf::execution::DirectTpSession session{ctx, &barrier, 0, 0u, 0u, false};
        auto res = session.combine_vocab_logits_or_argmax(
            dummy_logits.data(), kRows, kVocab, kLocalCols, &dummy_sampled, nullptr);
        CHECK(res.ok());
        CHECK(!res.value());
        CHECK(barrier.argmax_calls == 0);
        CHECK(barrier.sum_calls.size() == 2u);
        CHECK(barrier.sum_calls[0].ptr == dummy_logits.data());
        CHECK(barrier.sum_calls[0].rows == 8u);
        CHECK(barrier.sum_calls[0].features == kVocab);
        CHECK(barrier.sum_calls[1].ptr == dummy_logits.data() + static_cast<std::size_t>(8u) * kVocab);
        CHECK(barrier.sum_calls[1].rows == 8u);
        CHECK(barrier.sum_calls[1].features == kVocab);
    }

    {
        shelf::execution::HostExecutionContext ctx{};
        ctx.sampled_ids_only = false;
        MockVocabCombineBarrier barrier{};
        barrier.inbox_cap = static_cast<std::size_t>(kRows) * kVocab * sizeof(float);
        shelf::execution::DirectTpSession session{ctx, &barrier, 0, 0u, 0u, false};
        auto res = session.combine_vocab_logits_or_argmax(
            dummy_logits.data(), kRows, kVocab, kLocalCols, &dummy_sampled, nullptr);
        CHECK(res.ok());
        CHECK(!res.value());
        CHECK(barrier.sum_calls.size() == 1u);
        CHECK(barrier.sum_calls[0].rows == kRows);
    }

    {
        shelf::execution::HostExecutionContext ctx{};
        shelf::runtime::DeviceRequestDescriptor req{};
        req.output_count = 1u;
        req.sampling.mode = 1u;
        req.sampling.temperature = 0.0f;
        req.sampling.top_p = 1.0f;
        req.sampling.min_p = 0.0f;
        req.sampling.top_k = 0;
        ctx.sampled_ids_only = true;
        ctx.actual_outputs = 1u;
        ctx.staged_requests = &req;
        ctx.staged_request_count = 1u;
        MockVocabCombineBarrier barrier{};
        barrier.inbox_cap = kInbox8MiB;
        shelf::execution::DirectTpSession session{ctx, &barrier, 0, 0u, 0u, false};
        auto res = session.combine_vocab_logits_or_argmax(
            dummy_logits.data(), kRows, kVocab, kLocalCols, &dummy_sampled, nullptr);
        CHECK(res.ok());
        CHECK(res.value());
        CHECK(barrier.argmax_calls == 1);
        CHECK(barrier.sum_calls.empty());
    }

    {
        const std::size_t row_bytes = static_cast<std::size_t>(kVocab) * sizeof(float);
        shelf::execution::HostExecutionContext ctx{};
        ctx.sampled_ids_only = false;
        MockVocabCombineBarrier barrier{};
        barrier.inbox_cap = row_bytes - 1u;
        shelf::execution::DirectTpSession session{ctx, &barrier, 0, 0u, 0u, false};
        auto res = session.combine_vocab_logits_or_argmax(
            dummy_logits.data(), 4u, kVocab, kLocalCols, &dummy_sampled, nullptr);
        CHECK(!res.ok());
        CHECK(res.status().code() == shelf::Status::Code::unsupported);
        CHECK(barrier.argmax_calls == 0);
        CHECK(barrier.sum_calls.empty());
    }

    {
        const std::size_t row_bytes = static_cast<std::size_t>(kVocab) * sizeof(float);
        shelf::execution::HostExecutionContext ctx{};
        ctx.sampled_ids_only = false;
        MockVocabCombineBarrier barrier{};
        barrier.inbox_cap = 3u * row_bytes;
        shelf::execution::DirectTpSession session{ctx, &barrier, 0, 0u, 0u, false};
        auto res = session.combine_vocab_logits_or_argmax(
            dummy_logits.data(), 10u, kVocab, kLocalCols, &dummy_sampled, nullptr);
        CHECK(res.ok());
        CHECK(!res.value());
        CHECK(barrier.sum_calls.size() == 4u);
        CHECK(barrier.sum_calls[0].rows == 3u);
        CHECK(barrier.sum_calls[0].ptr == dummy_logits.data());
        CHECK(barrier.sum_calls[1].rows == 3u);
        CHECK(barrier.sum_calls[1].ptr == dummy_logits.data() + static_cast<std::size_t>(3u) * kVocab);
        CHECK(barrier.sum_calls[2].rows == 3u);
        CHECK(barrier.sum_calls[2].ptr == dummy_logits.data() + static_cast<std::size_t>(6u) * kVocab);
        CHECK(barrier.sum_calls[3].rows == 1u);
        CHECK(barrier.sum_calls[3].ptr == dummy_logits.data() + static_cast<std::size_t>(9u) * kVocab);
    }

    {
        shelf::execution::HostExecutionContext ctx{};
        ctx.sampled_ids_only = false;
        ctx.capturing_graph = true;
        MockVocabCombineBarrier barrier{};
        barrier.inbox_cap = kInbox8MiB;
        shelf::execution::DirectTpSession session{ctx, &barrier, 0, 0u, 0u, false};
        auto res = session.combine_vocab_logits_or_argmax(
            dummy_logits.data(), kRows, kVocab, kLocalCols, &dummy_sampled, nullptr);
        CHECK(res.ok());
        CHECK(!res.value());
        CHECK(barrier.graph_sum_calls == 1);
        CHECK(barrier.sum_calls.size() == 1u);
        CHECK(barrier.sum_calls[0].rows == kRows);
    }

    {
        shelf::execution::HostExecutionContext ctx{};
        shelf::runtime::DeviceRequestDescriptor reqs[2]{};
        reqs[0].output_count = 1u;
        reqs[0].sampling.mode = 1u;
        reqs[0].sampling.temperature = 0.0f;
        reqs[0].sampling.top_p = 1.0f;
        reqs[0].sampling.min_p = 0.0f;
        reqs[0].sampling.top_k = 0;
        reqs[1].output_count = 1u;
        reqs[1].sampling.mode = 1u;
        reqs[1].sampling.temperature = 0.7f;
        reqs[1].sampling.top_p = 0.9f;
        reqs[1].sampling.min_p = 0.0f;
        reqs[1].sampling.top_k = 0;
        ctx.sampled_ids_only = true;
        ctx.actual_outputs = 2u;
        ctx.staged_requests = reqs;
        ctx.staged_request_count = 2u;
        MockVocabCombineBarrier barrier{};
        barrier.inbox_cap = kInbox8MiB;
        shelf::execution::DirectTpSession session{ctx, &barrier, 0, 0u, 0u, false};
        auto res = session.combine_vocab_logits_or_argmax(
            dummy_logits.data(), 2u, kVocab, kLocalCols, &dummy_sampled, nullptr);
        CHECK(res.ok());
        CHECK(!res.value());
        CHECK(barrier.argmax_calls == 0);
        CHECK(barrier.sum_calls.size() == 1u);
        CHECK(barrier.sum_calls[0].rows == 2u);
    }
}

}

int main() {
    test_direct_workspace_bump_and_scope();
    test_direct_forward_hooks_lifecycle();
    test_direct_only_plan_executor();
    test_prefix_capture_two_phase_helper();
    test_direct_tp_vocab_combine_chunking_and_argmax();
    std::printf("test_direct_forward_hooks_cpu: PASS\n");
    return 0;
}
