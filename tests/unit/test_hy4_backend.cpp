#include <shelf/models/hy4_flash/backend.h>

#include <cstdio>

namespace {

int failed = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failed;
    }
}

void test_shared_engram_failure() {
    shelf::hy4::Checkpoint model;
    model.ranks = 2;
    shelf::hy4::Residency gpu(model, 32, 2);
    gpu.ranks = 2;
    gpu.prefetch_shared_engram({1}, {});
    for (int rank : {1, 0}) {
        bool rejected = false;
        try {
            (void)gpu.take_shared_engram(rank, 3);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        expect(rejected, "missing Engram weights must fail on every consuming rank");
    }
    gpu.wait_shared_engram();
    for (const auto& rank : gpu.shared_engram_futures)
        for (const auto& group : rank) expect(!group.valid(), "all rank futures released after failure");
}

void test_hy4_backend_lifecycle() {
    shelf::hy4::Checkpoint model;
    model.tp = 1;
    shelf::hy4::Residency residency(model, 32, 2);

    shelf::hy4::Hy4BackendConfig bad_cfg;
    bad_cfg.chunk = 0;
    expect(!shelf::hy4::create_hy4_backend(residency, bad_cfg).ok(), "reject zero chunk");

    shelf::hy4::Hy4BackendConfig cfg;
    cfg.chunk = 16;
    cfg.draft_tokens = 4;
    cfg.prefill_decode_interval = 1;
    auto backend_res = shelf::hy4::create_hy4_backend(residency, cfg);
    expect(backend_res.ok(), "create_hy4_backend");
    if (!backend_res.ok()) return;
    auto backend = backend_res.release();

    const auto idle_diag = backend->diagnostics();
    expect(idle_diag.backend_name == "hy4_flash", "backend name");
    expect(idle_diag.active_requests == 0u, "initially idle");

    auto idle_step = backend->step();
    expect(idle_step.ok() && idle_step.value().idle && idle_step.value().events.empty(),
           "idle step returns idle");

    shelf::runtime::GenerationRequest invalid_empty;
    invalid_empty.max_new_tokens = 2u;
    expect(!backend->admit(std::move(invalid_empty)).ok(), "reject empty prompt");

    shelf::runtime::GenerationRequest invalid_range;
    invalid_range.prompt_tokens = {120832};
    invalid_range.max_new_tokens = 2u;
    expect(!backend->admit(std::move(invalid_range)).ok(), "reject out-of-range token");

    shelf::runtime::GenerationRequest req1;
    req1.prompt_tokens = {100, 101};
    req1.max_new_tokens = 4u;
    auto id1 = backend->admit(std::move(req1));
    expect(id1.ok(), "admit req1");

    shelf::runtime::GenerationRequest req2;
    req2.prompt_tokens = {200};
    req2.max_new_tokens = 3u;
    auto id2 = backend->admit(std::move(req2));
    expect(id2.ok(), "admit req2");

    expect(backend->diagnostics().active_requests == 2u, "2 active requests");

    expect(backend->cancel(id1.value()).ok(), "cancel req1");
    expect(backend->cancel(id2.value()).ok(), "cancel req2");
    auto step_res = backend->step();
    expect(step_res.ok(), "step after cancel");
    if (step_res.ok()) {
        expect(step_res.value().idle, "idle after cancelling all requests");
        expect(step_res.value().events.size() == 2u, "2 cancelled completion events");
        for (const auto& ev : step_res.value().events) {
            expect(ev.finished, "event finished");
            expect(ev.finish_reason == shelf::runtime::FinishReason::Cancelled,
                   "finish reason cancelled");
        }
    }

    expect(backend->shutdown().ok(), "shutdown");
    expect(backend->shutdown().ok(), "idempotent shutdown");
    shelf::runtime::GenerationRequest after_shutdown;
    after_shutdown.prompt_tokens = {10};
    after_shutdown.max_new_tokens = 1u;
    expect(!backend->admit(std::move(after_shutdown)).ok(), "admit after shutdown fails");
}

}

int main() {
    test_shared_engram_failure();
    std::array<std::array<bool, 4>, 4> peer{};
    peer[0][1] = peer[1][0] = true;
    expect(shelf::hy4::graph_topology(1, 2, true, true, peer), "ignore links outside active TP ranks");
    peer[1][0] = false;
    expect(!shelf::hy4::graph_topology(1, 2, true, true, peer), "reject one-way TP connectivity");
    test_hy4_backend_lifecycle();
    if (failed != 0) {
        std::fprintf(stderr, "test_hy4_backend: %d failures\n", failed);
        return 1;
    }
    std::printf("test_hy4_backend: PASS\n");
    return 0;
}
