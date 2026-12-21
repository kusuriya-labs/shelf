#include <shelf/engine/compute_session.h>
#include <shelf/engine/serve.h>
#include <shelf/core/memory/arena.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/qwen4/model/mcu_mtp_verify.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using shelf::Status;
using shelf::engine::ComputeConfig;
using shelf::engine::ComputeSession;
using shelf::engine::PoolUsage;
using shelf::engine::ServeConfig;
using shelf::engine::ServeController;
using shelf::engine::ServeEvent;
using shelf::engine::ServePrefillHooks;
using shelf::engine::ServeRequestSpec;
using shelf::engine::ServeSpecStats;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("PASS: %s\n", name);
    } else {
        ++g_fail;
        std::printf("FAIL: %s\n", name);
    }
}

bool check_zero_leaks(const ComputeSession& session, const char* tag) {
    const PoolUsage u = session.pool_usage();
    const bool ok = u.kv_used_pages == 0u && u.sequence_used_slots == 0u &&
                    u.gdn_used_slots == 0u;
    if (!ok) {
        std::fprintf(stderr, "LEAK [%s]: kv=%u seq=%u gdn=%u\n", tag,
                     u.kv_used_pages, u.sequence_used_slots, u.gdn_used_slots);
    }
    check(ok, tag);
    return ok;
}

std::string resolve_model_dir() {
    if (const char* env = std::getenv("SHELF_MODEL_DIR_QWEN4_35B");
        env != nullptr && env[0] != '\0' && std::filesystem::exists(env)) {
        return env;
    }
    if (const char* env = std::getenv("SHELF_MODEL_DIR_QWEN4EXP");
        env != nullptr && env[0] != '\0' && std::filesystem::exists(env)) {
        return env;
    }
    return {};
}

std::vector<int32_t> make_prompt(uint32_t len, int32_t seed) {
    std::vector<int32_t> ids;
    ids.reserve(len);
    const int32_t base[] = {
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645,
        198, 151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30
    };
    const std::size_t n = sizeof(base) / sizeof(base[0]);
    for (uint32_t i = 0u; i < len; ++i) {
        if (i < n) {
            ids.push_back(base[i]);
        } else {
            ids.push_back(static_cast<int32_t>(100 + ((i * 37u + static_cast<uint32_t>(seed)) % 12000u)));
        }
    }
    return ids;
}

struct RequestRun {
    bool done = false;
    bool error = false;
    std::string finish_reason;
    std::string error_message;
    std::vector<int32_t> streamed;
    std::vector<int32_t> done_tokens;
};

void collect_events(const std::vector<ServeEvent>& events,
                    std::unordered_map<int64_t, RequestRun>& runs) {
    for (const ServeEvent& ev : events) {
        auto& r = runs[ev.request_id];
        if (ev.kind == ServeEvent::Kind::Token) {
            r.streamed.push_back(ev.token_id);
        } else if (ev.kind == ServeEvent::Kind::Done) {
            r.done = true;
            r.finish_reason = ev.finish_reason;
            r.done_tokens = ev.generated_ids;
        } else if (ev.kind == ServeEvent::Kind::Error) {
            r.error = true;
            r.error_message = ev.message;
            std::fprintf(stderr, "EVENT_ERROR req=%lld msg=%s\n",
                         static_cast<long long>(ev.request_id), ev.message.c_str());
        }
    }
}

ComputeConfig make_qwen4_config(const std::string& model_dir, bool mtp_mode,
                                uint32_t max_seq_len, uint32_t max_conc,
                                uint32_t mtp_drafts = 2u) {
    shelf::models::ModelRuntimeRequest requested;
    requested.model_dir = model_dir;
    requested.max_seq_len = max_seq_len;
    requested.tensor_parallel = 1u;
    requested.mtp = mtp_mode;
    requested.mtp_drafts = mtp_mode ? mtp_drafts : 0u;
    auto resolved_res = shelf::models::resolve_model_options(requested);

    ComputeConfig cfg;
    cfg.model_dir = model_dir;
    cfg.requested = requested;
    if (resolved_res.ok()) {
        cfg.resolved = resolved_res.release();
        cfg.resolved_ready = true;
    }
    cfg.devices = {0};
    cfg.tp = 1u;
    cfg.max_seq_len = max_seq_len;
    cfg.max_concurrent_requests = max_conc;
    cfg.page_tokens = 16u;
    cfg.kv_cache_dtype = shelf::kernel::KVCacheDType::ROTG4;
    cfg.rotg4_kv_format = shelf::kernel::RotG4KVCacheFormat{};
    cfg.prefix_cache = true;
    cfg.sampled_ids_only = true;
    cfg.working_set_reserve_bytes = 0u;
    cfg.mtp = mtp_mode;
    cfg.mtp_serve = mtp_mode;
    cfg.mtp_drafts = mtp_mode ? mtp_drafts : 0u;
    cfg.mtp_window = 4096u;
    cfg.mtp_sink = 64u;
    cfg.max_num_batched_tokens = 256u;
    if (mtp_mode) {
        cfg.max_scheduled_output_rows = std::max<uint32_t>(max_conc * (mtp_drafts + 1u), 16u);
    }
    return cfg;
}

}

int main(int argc, char** argv) {
    const bool batch_mtp = argc == 2 && std::strcmp(argv[1], "--batch-mtp") == 0;
    setenv("SHELF_MCU_BATCH_MTP", batch_mtp ? "1" : "0", 1);
    setenv("SHELF_MCU_MTP", "2", 1);
    setenv("SHELF_MCU_BATCH_DECODE", "1", 1);
    setenv("SHELF_MCU_SHARED_WGP", "1", 1);
    setenv("SHELF_MCU_SERVE_MTP_BURST", "4", 1);

    const bool require_gpu = [] {
        const char* env = std::getenv("SHELF_REQUIRE_GPU");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
        std::printf("SKIP: no HIP GPU\n");
        return require_gpu ? 1 : 77;
    }
    const std::string model_dir = resolve_model_dir();
    if (model_dir.empty()) {
        std::printf("SKIP: Qwen4-35B model not found\n");
        return require_gpu ? 1 : 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::fprintf(stderr, "hipSetDevice(0) failed\n");
        return 1;
    }

    std::size_t free_bytes = 0u;
    std::size_t total_bytes = 0u;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
        std::fprintf(stderr, "hipMemGetInfo failed\n");
        return 1;
    }
    const std::size_t margin = 1200ull * 1024ull * 1024ull;
    const std::size_t arena_bytes = free_bytes > margin ? free_bytes - margin : free_bytes / 2u;

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed\n");
        return 1;
    }
    auto arena_res = shelf::gpu::GpuArena::create(0, arena_bytes);
    if (!arena_res.ok()) {
        std::fprintf(stderr, "GpuArena::create failed: %s\n", arena_res.status().message().c_str());
        (void)hipStreamDestroy(stream);
        return 1;
    }
    auto arena = std::make_unique<shelf::gpu::GpuArena>(arena_res.release());

    auto model_res = shelf::models::LoadedModel::load(model_dir, *arena, stream, false, true);
    if (!model_res.ok()) {
        std::fprintf(stderr, "LoadedModel::load failed: %s\n", model_res.status().message().c_str());
        (void)arena->shutdown();
        (void)hipStreamDestroy(stream);
        return 1;
    }
    auto loaded_model = std::make_unique<shelf::models::LoadedModel>(model_res.release());
    if (hipStreamSynchronize(stream) != hipSuccess) {
        std::fprintf(stderr, "weight sync failed\n");
        loaded_model.reset();
        (void)arena->shutdown();
        (void)hipStreamDestroy(stream);
        return 1;
    }
    const std::size_t weight_mark = arena->used();

    std::vector<int32_t> ref_c1_tokens;
    const std::vector<int32_t> prompt_a = make_prompt(128u, 1);
    const std::vector<int32_t> prompt_b = make_prompt(96u, 77);
    const std::vector<int32_t> prompt_long = make_prompt(2048u, 333);
    const std::vector<int32_t> prompt_think = {
        248045, 846, 198, 21483, 520, 2923, 539, 2923, 279, 2542, 314, 30308,
        14377, 220, 16, 61, 17, 478, 220, 17, 61, 17, 478, 2423, 478, 307, 61,
        17, 539, 35826, 321, 1179, 2873, 264, 2708, 61446, 1534, 15673, 440,
        264, 33625, 3010, 364, 307, 28, 16, 15, 13, 248046, 198, 248045, 74455,
        198, 248068, 198
    };

    {
        const uint64_t fsm_creates_before =
            shelf::runtime::gpu_mcu::GpuMcuFsm::aql_create_count();
        const uint64_t fsm_starts_before = shelf::qwen4::mcu_mtp_verify_fsm_start_count();
        ComputeConfig cfg = make_qwen4_config(model_dir, true, 4096u, 4u);
        auto sess_res = ComputeSession::create_borrowed(cfg, *loaded_model, *arena, stream);
        check(sess_res.ok(), "MTP ComputeSession::create_borrowed");
        if (!sess_res.ok()) {
            std::fprintf(stderr, "MTP session failed: %s\n", sess_res.status().message().c_str());
            loaded_model.reset();
            (void)arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }
        auto session = sess_res.release();
        check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
              "MCU MTP FSM is lazy (not resident before first c=1 decode)");
        check(shelf::runtime::gpu_mcu::GpuMcuFsm::aql_create_count() == fsm_creates_before + 1u,
              "Persistent FSM created once in init()");
        check(shelf::qwen4::mcu_mtp_verify_fsm_start_count() == fsm_starts_before,
              "Persistent FSM not started before first c=1 decode");

        ServeConfig scfg;
        scfg.mtp_enabled = true;
        scfg.mtp_drafts = 2u;
        auto ctrl_res = ServeController::create(*session, scfg);
        check(ctrl_res.ok(), "MTP ServeController::create");
        if (!ctrl_res.ok()) {
            std::fprintf(stderr, "ServeController::create failed: %s\n",
                         ctrl_res.status().message().c_str());
            (void)session->shutdown();
            loaded_model.reset();
            (void)arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }
        auto serve = ctrl_res.release();
        check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
              "Startup verify warmup leaves MCU MTP FSM idle");
        const auto initial = serve->spec_stats();
        check(initial.rounds == 0u && initial.accepted_drafts == 0u &&
                  initial.emitted_tokens == 0u && initial.serve_mcu_mtp_rounds == 0u &&
                  initial.serve_mcu_mtp_verify_rounds == 0u && initial.proposed_drafts == 0u,
              "Startup verify warmup leaves all request counters at zero");
        check_zero_leaks(*session, "Startup verify warmup: zero leaks (0,0,0)");
        ServePrefillHooks hooks{};

        {
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            ServeRequestSpec req;
            req.request_id = 1;
            req.input_ids = prompt_a;
            req.max_new_tokens = 48u;
            req.sampling.temperature = 0.0f;
            req.ignore_eos = true;
            auto adm = serve->admit(req, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 1: admit c=1 ignore_eos");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
            }
            const auto& r = runs[1];
            const ServeSpecStats st = serve->spec_stats();
            check(!r.error && r.done && r.finish_reason == "length" &&
                      r.done_tokens.size() == 48u && r.streamed == r.done_tokens,
                  "Scenario 1: c=1 ignore_eos completed 48 tokens cleanly");
            check(st.serve_mcu_mtp_rounds > 0u && st.serve_mcu_mtp_tokens > 0u,
                  "Scenario 1: serve_mcu_mtp_rounds > 0 and tokens > 0");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 1: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 1: zero leaks (0,0,0)");
            ref_c1_tokens = r.done_tokens;
        }

        {
            const uint64_t rounds_before = serve->spec_stats().serve_mcu_mtp_rounds;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            ServeRequestSpec req;
            req.request_id = 2;
            req.input_ids = prompt_b;
            req.max_new_tokens = 40u;
            req.sampling.temperature = 0.0f;
            req.ignore_eos = false;
            auto adm = serve->admit(req, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 2: admit c=1 EOS-enabled");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
            }
            const auto& r = runs[2];
            const ServeSpecStats st = serve->spec_stats();
            check(!r.error && r.done &&
                      (r.finish_reason == "stop" || r.finish_reason == "length") &&
                      !r.done_tokens.empty() && r.streamed == r.done_tokens,
                  "Scenario 2: c=1 EOS-enabled completed cleanly");
            check(st.serve_mcu_mtp_rounds > rounds_before,
                  "Scenario 2: serve_mcu_mtp_rounds advanced");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 2: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 2: zero leaks (0,0,0)");
        }

        {
            const uint64_t rounds_start = serve->spec_stats().serve_mcu_mtp_rounds;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            ServeRequestSpec req10;
            req10.request_id = 10;
            req10.input_ids = prompt_a;
            req10.max_new_tokens = 48u;
            req10.sampling.temperature = 0.0f;
            req10.ignore_eos = true;
            auto adm10 = serve->admit(req10, hooks, events);
            check(adm10.ok() && adm10.value().accepted, "Scenario 3: admit req 10 (c=1)");
            collect_events(events, runs);

            bool admitted_peers = false;
            uint64_t rounds_before_c4 = 0u;
            bool c1_resumed_after_c4 = false;
            uint64_t rounds_when_peers_done = 0u;
            uint64_t controllers_when_peers_done = 0u;
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                const uint64_t cur_auto = serve->spec_stats().serve_mcu_mtp_rounds;
                if (!admitted_peers && cur_auto > rounds_start && !runs[10].done) {
                    rounds_before_c4 = cur_auto;
                    check(shelf::qwen4::mcu_mtp_verify_resident_active(),
                          "Scenario 3: resident before prefill");
                    for (int64_t id = 11; id <= 13; ++id) {
                        ServeRequestSpec next;
                        next.request_id = id;
                        next.input_ids = make_prompt(64u, static_cast<int32_t>(id));
                        next.sampling.temperature = 0.0f;
                        next.max_new_tokens = 8u;
                        next.ignore_eos = true;
                        events.clear();
                        auto admitted = serve->admit(next, hooks, events);
                        check(admitted.ok() && admitted.value().accepted,
                              "Scenario 3: admit during generation (c=1 -> c=4)");
                        collect_events(events, runs);
                    }
                    check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                          "Scenario 3: released before prefill");
                    admitted_peers = true;
                }
                if (admitted_peers && runs[11].done && runs[12].done && runs[13].done && rounds_when_peers_done == 0u) {
                    rounds_when_peers_done = cur_auto;
                    controllers_when_peers_done = shelf::runtime::gpu_mcu::GpuMcuFsm::aql_create_count();
                }
                if (rounds_when_peers_done != 0u && cur_auto > rounds_when_peers_done) {
                    c1_resumed_after_c4 = true;
                }
            }
            if (batch_mtp) {
                check(controllers_when_peers_done > fsm_creates_before + 1u &&
                          shelf::runtime::gpu_mcu::GpuMcuFsm::aql_create_count() == controllers_when_peers_done,
                      "Scenario 3: batch MTP created and c=1 resumed without controller recreation");
            }
            check(admitted_peers && rounds_before_c4 > rounds_start,
                  "Scenario 3: c=1 fired before c=4 arrival");
            for (int64_t id = 10; id <= 13; ++id) {
                check(!runs[id].error && runs[id].done && runs[id].streamed == runs[id].done_tokens &&
                          runs[id].done_tokens.size() == (id == 10 ? 48u : 8u),
                      "Scenario 3: complete stream after c=1->c=4->c=1");
            }
            check(runs[10].done_tokens == ref_c1_tokens,
                  "Scenario 3: req 10 tokens exact match with pure c=1 reference");
            check(c1_resumed_after_c4,
                  "Scenario 3: autonomous rounds resumed after c=4");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 3: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 3: zero leaks (0,0,0)");
        }

        {
            const uint64_t rounds_before = serve->spec_stats().serve_mcu_mtp_rounds;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            ServeRequestSpec req20;
            req20.request_id = 20;
            req20.input_ids = prompt_a;
            req20.max_new_tokens = 96u;
            req20.sampling.temperature = 0.0f;
            req20.ignore_eos = true;
            auto adm20 = serve->admit(req20, hooks, events);
            check(adm20.ok() && adm20.value().accepted, "Scenario 4: admit req 20 for cancel");
            collect_events(events, runs);
            bool cancelled = false;
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                if (!cancelled && serve->spec_stats().serve_mcu_mtp_rounds > rounds_before &&
                    !runs[20].done) {
                    events.clear();
                    const bool ok = serve->cancel(20, events);
                    collect_events(events, runs);
                    check(ok, "Scenario 4: cancel returned true");
                    cancelled = true;
                }
            }
            check(cancelled && runs[20].done && runs[20].finish_reason == "cancelled",
                  "Scenario 4: mid-burst cancel produced cancelled Done event");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 4: MCU MTP FSM released on cancel");
            check_zero_leaks(*session, "Scenario 4: zero leaks (0,0,0)");
        }

        {
            const uint64_t rounds_before = serve->spec_stats().serve_mcu_mtp_rounds;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            ServeRequestSpec req30;
            req30.request_id = 30;
            req30.input_ids = prompt_think;
            req30.max_new_tokens = 48u;
            req30.sampling.temperature = 0.7f;
            req30.sampling.top_p = 0.95f;
            req30.sampling.top_k = 20u;
            req30.sampling.seed = 42u;
            req30.ignore_eos = true;
            auto adm30 = serve->admit(req30, hooks, events);
            check(adm30.ok() && adm30.value().accepted, "Scenario 5a: admit stochastic c=1");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
            }
            check(!runs[30].error && runs[30].done && runs[30].done_tokens.size() == 48u &&
                      runs[30].streamed == runs[30].done_tokens,
                  "Scenario 5a: stochastic request completed 48 tokens");
            check(serve->spec_stats().serve_mcu_mtp_rounds > rounds_before,
                  "Scenario 5a: stochastic request fired autonomous GPU-MCU MTP");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 5a: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 5a: zero leaks (0,0,0)");

            ServeRequestSpec req31 = req30;
            req31.request_id = 31;
            std::unordered_map<int64_t, RequestRun> runs_rep;
            events.clear();
            auto adm31 = serve->admit(req31, hooks, events);
            check(adm31.ok() && adm31.value().accepted, "Scenario 5b: admit stochastic repeat");
            collect_events(events, runs_rep);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs_rep);
            }
            check(!runs_rep[31].error && runs_rep[31].done &&
                      runs_rep[31].done_tokens == runs[30].done_tokens,
                  "Scenario 5b: fixed-seed stochastic GPU-MCU MTP is bit-reproducible");
            check_zero_leaks(*session, "Scenario 5b: zero leaks (0,0,0)");

            for (uint32_t k : {1u, 127u, 128u}) {
                std::vector<int32_t> previous;
                for (int rep = 0; rep < 2; ++rep) {
                    const int64_t id = 2000 + 2 * k + rep;
                    ServeRequestSpec req = req30;
                    req.request_id = id;
                    req.sampling.top_k = k;
                    req.max_new_tokens = 24u;
                    events.clear();
                    const auto before = serve->spec_stats().serve_mcu_mtp_rounds;
                    const auto admitted = serve->admit(req, hooks, events);
                    check(admitted.ok() && admitted.value().accepted, "admit top-k boundary");
                    collect_events(events, runs);
                    while (serve->busy()) {
                        events.clear();
                        serve->step(events);
                        collect_events(events, runs);
                    }
                    check(!runs[id].error && runs[id].done && runs[id].done_tokens.size() == 24u &&
                              serve->spec_stats().serve_mcu_mtp_rounds > before,
                          "top-k boundary completes on MCU");
                    if (rep) check(previous == runs[id].done_tokens, "reproducible top-k boundary");
                    previous = runs[id].done_tokens;
                    check_zero_leaks(*session, "top-k boundary: zero leaks");
                }
            }

            ServeRequestSpec req32 = req30;
            req32.request_id = 32;
            ServeRequestSpec peer33;
            peer33.request_id = 33;
            peer33.input_ids = prompt_a;
            peer33.max_new_tokens = 96u;
            peer33.sampling.temperature = 0.0f;
            peer33.ignore_eos = true;
            std::unordered_map<int64_t, RequestRun> runs_ref;
            events.clear();
            const auto a32 = serve->admit(req32, hooks, events);
            const auto a33 = serve->admit(peer33, hooks, events);
            check(a32.ok() && a32.value().accepted && a33.ok() && a33.value().accepted,
                  "Scenario 5c: admit stochastic c=2 regular MTP reference");
            collect_events(events, runs_ref);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs_ref);
                if (runs_ref[32].done && !runs_ref[33].done) {
                    events.clear();
                    (void)serve->cancel(33, events);
                    collect_events(events, runs_ref);
                }
            }
            std::size_t common_5c = 0u;
            while (common_5c < runs_ref[32].done_tokens.size() &&
                   common_5c < runs[30].done_tokens.size() &&
                   runs_ref[32].done_tokens[common_5c] == runs[30].done_tokens[common_5c]) {
                ++common_5c;
            }
            check(!runs_ref[32].error && runs_ref[32].done &&
                      runs_ref[32].done_tokens.size() == 48u && common_5c >= 2u,
                  "Scenario 5c: stochastic top_k=20 GPU-MCU MTP matches regular MTP initial stochastic prefix");
            check_zero_leaks(*session, "Scenario 5c: zero leaks (0,0,0)");

            const uint64_t rounds_full_before = serve->spec_stats().serve_mcu_mtp_rounds;
            ServeRequestSpec req34;
            req34.request_id = 34;
            req34.input_ids = prompt_b;
            req34.max_new_tokens = 32u;
            req34.sampling.temperature = 0.7f;
            req34.sampling.top_p = 0.95f;
            req34.sampling.top_k = 0u;
            req34.sampling.min_p = 0.05f;
            req34.sampling.seed = 99u;
            req34.ignore_eos = true;
            std::unordered_map<int64_t, RequestRun> runs_full;
            events.clear();
            auto adm34 = serve->admit(req34, hooks, events);
            check(adm34.ok() && adm34.value().accepted, "Scenario 5d: admit full-vocab stochastic");
            collect_events(events, runs_full);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs_full);
            }
            check(!runs_full[34].error && runs_full[34].done &&
                      runs_full[34].done_tokens.size() == 32u &&
                      serve->spec_stats().serve_mcu_mtp_rounds > rounds_full_before,
                  "Scenario 5d: full-vocab (top_k=0, top_p=0.95, min_p=0.05) fired GPU-MCU MTP");
            check_zero_leaks(*session, "Scenario 5d: zero leaks (0,0,0)");
        }

        {
            const uint64_t rounds_before = serve->spec_stats().serve_mcu_mtp_rounds;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            ServeRequestSpec req40;
            req40.request_id = 40;
            req40.input_ids = prompt_long;
            req40.max_new_tokens = 32u;
            req40.sampling.temperature = 0.0f;
            req40.ignore_eos = true;
            auto adm40 = serve->admit(req40, hooks, events);
            check(adm40.ok() && adm40.value().accepted, "Scenario 6: admit pp=2048 c=1");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
            }
            check(!runs[40].error && runs[40].done && runs[40].done_tokens.size() == 32u,
                  "Scenario 6: pp=2048 c=1 completed 32 tokens");
            check(serve->spec_stats().serve_mcu_mtp_rounds > rounds_before,
                  "Scenario 6: pp=2048 c=1 fired autonomous MCU MTP");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 6: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 6: zero leaks (0,0,0)");
        }

        for (uint32_t n : {1u, 2u, 3u, 8u, 11u}) {
            const auto before = serve->spec_stats().serve_mcu_mtp_rounds;
            ServeRequestSpec req;
            req.request_id = 50 + n;
            req.input_ids = prompt_a;
            req.max_new_tokens = n;
            req.ignore_eos = true;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto admitted = serve->admit(req, hooks, events);
            check(admitted.ok() && admitted.value().accepted, "Short generation admitted");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
            }
            const auto& r = runs[req.request_id];
            check(!r.error && r.done && r.streamed == r.done_tokens && r.streamed.size() == n &&
                      ref_c1_tokens.size() >= n &&
                      std::equal(r.streamed.begin(), r.streamed.end(), ref_c1_tokens.begin()),
                  "Short generation matches the reference prefix");
            check(serve->spec_stats().serve_mcu_mtp_rounds == before &&
                      !shelf::qwen4::mcu_mtp_verify_resident_active(), "No autonomous tail");
            check_zero_leaks(*session, "Short generation: zero leaks");
        }

        auto run_regular_ref = [&](int64_t req_id, int64_t peer_id,
                                   ServeRequestSpec spec) -> RequestRun {
            spec.request_id = req_id;
            ServeRequestSpec peer;
            peer.request_id = peer_id;
            peer.input_ids = prompt_b;
            peer.max_new_tokens = spec.max_new_tokens + 64u;
            peer.sampling.temperature = 0.0f;
            peer.ignore_eos = true;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto a0 = serve->admit(spec, hooks, events);
            const auto a1 = serve->admit(peer, hooks, events);
            check(a0.ok() && a0.value().accepted && a1.ok() && a1.value().accepted,
                  "Thinking reference c=2 admitted");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                if (runs[req_id].done && !runs[peer_id].done) {
                    events.clear();
                    (void)serve->cancel(peer_id, events);
                    collect_events(events, runs);
                }
            }
            return runs[req_id];
        };

        {
            ServeRequestSpec spec;
            spec.request_id = 68;
            spec.input_ids = prompt_think;
            spec.max_new_tokens = 64u;
            spec.sampling.temperature = 0.0f;
            spec.sampling.presence_penalty = 1.0f;
            spec.thinking.tokens = 32u;
            spec.thinking.close_token = 248069;
            spec.post_thinking.enabled = true;
            spec.post_thinking.close_token = 248069;
            spec.post_thinking.sampling.temperature = 0.0f;
            spec.post_thinking.sampling.presence_penalty = 0.0f;
            spec.ignore_eos = true;

            const RequestRun ref_pp = run_regular_ref(66, 67, spec);
            check(!ref_pp.error && ref_pp.done && ref_pp.done_tokens.size() == 64u,
                  "Scenario 7a: regular MTP greedy presence_penalty 1.0->0.0 reference completed");

            const auto before = serve->spec_stats().serve_mcu_mtp_rounds;
            uint64_t pp_rounds_think = 0u;
            uint64_t pp_rounds_answer = 0u;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto adm = serve->admit(spec, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 7a: greedy presence_penalty 1.0->0.0 admitted");
            collect_events(events, runs);
            while (serve->busy()) {
                const uint64_t r0 = serve->spec_stats().serve_mcu_mtp_rounds;
                const std::size_t emitted_before = runs[68].streamed.size();
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                const uint64_t dr = serve->spec_stats().serve_mcu_mtp_rounds - r0;
                if (emitted_before < 32u) pp_rounds_think += dr;
                else pp_rounds_answer += dr;
            }
            check(runs[68].done && !runs[68].error && runs[68].streamed.size() == 64u &&
                      runs[68].streamed == runs[68].done_tokens &&
                      runs[68].done_tokens == ref_pp.done_tokens &&
                      runs[68].streamed[32] == spec.thinking.close_token,
                  "Scenario 7a: greedy presence_penalty 1.0->0.0 exact parity with regular MTP");
            check(serve->spec_stats().serve_mcu_mtp_rounds > before &&
                      pp_rounds_think > 0u && pp_rounds_answer > 0u,
                  "Scenario 7a: GPU-MCU MTP fired with presence_penalty=1.0 (think) and 0.0 (answer)");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 7a: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 7a: presence_penalty zero leaks (0,0,0)");
        }

        {
            ServeRequestSpec chat_spec;
            chat_spec.request_id = 69;
            chat_spec.input_ids = prompt_think;
            chat_spec.max_new_tokens = 64u;
            chat_spec.sampling.temperature = 0.6f;
            chat_spec.sampling.top_p = 0.95f;
            chat_spec.sampling.top_k = 20u;
            chat_spec.sampling.presence_penalty = 1.0f;
            chat_spec.sampling.seed = 777u;
            chat_spec.thinking.tokens = 32u;
            chat_spec.thinking.close_token = 248069;
            chat_spec.post_thinking.enabled = true;
            chat_spec.post_thinking.close_token = 248069;
            chat_spec.post_thinking.sampling.temperature = 0.6f;
            chat_spec.post_thinking.sampling.top_p = 0.95f;
            chat_spec.post_thinking.sampling.top_k = 20u;
            chat_spec.post_thinking.sampling.presence_penalty = 0.0f;
            chat_spec.ignore_eos = true;

            const RequestRun ref_chat = run_regular_ref(64, 65, chat_spec);
            check(!ref_chat.error && ref_chat.done && ref_chat.done_tokens.size() == 64u,
                  "Scenario 7b: regular MTP chat-standard (temp=0.6 pp=1.0->0.0) reference completed");

            uint64_t chat_rounds_think = 0u;
            uint64_t chat_rounds_answer = 0u;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto adm = serve->admit(chat_spec, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 7b: chat-standard c=1 admitted");
            collect_events(events, runs);
            while (serve->busy()) {
                const uint64_t r0 = serve->spec_stats().serve_mcu_mtp_rounds;
                const std::size_t emitted_before = runs[69].streamed.size();
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                const uint64_t dr = serve->spec_stats().serve_mcu_mtp_rounds - r0;
                if (emitted_before < 32u) chat_rounds_think += dr;
                else chat_rounds_answer += dr;
            }
            ServeRequestSpec chat_rep = chat_spec;
            chat_rep.request_id = 169;
            std::unordered_map<int64_t, RequestRun> runs_rep;
            events.clear();
            const auto adm_rep = serve->admit(chat_rep, hooks, events);
            check(adm_rep.ok() && adm_rep.value().accepted, "Scenario 7b: chat-standard repeat admitted");
            collect_events(events, runs_rep);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs_rep);
            }
            std::size_t common_7b = 0u;
            while (common_7b < runs[69].done_tokens.size() &&
                   common_7b < ref_chat.done_tokens.size() &&
                   runs[69].done_tokens[common_7b] == ref_chat.done_tokens[common_7b]) {
                ++common_7b;
            }
            check(runs[69].done && !runs[69].error && runs[69].streamed.size() == 64u &&
                      runs[69].streamed == runs[69].done_tokens &&
                      runs_rep[169].done && runs_rep[169].done_tokens == runs[69].done_tokens &&
                      common_7b >= 8u &&
                      runs[69].streamed[32] == chat_spec.thinking.close_token,
                  "Scenario 7b: chat-standard temp=0.6 top_p=0.95 top_k=20 pp=1.0->0.0 bit-reproducible & prefix parity");
            check(chat_rounds_think > 0u && chat_rounds_answer > 0u,
                  "Scenario 7b: chat-standard fired GPU-MCU MTP in both thinking and answer phases");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 7b: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 7b: chat-standard zero leaks (0,0,0)");
        }

        std::vector<int32_t> ref_think_tokens;
        {
            const int32_t close_tok = 248069;
            ServeRequestSpec base_req;
            base_req.input_ids = prompt_think;
            base_req.max_new_tokens = 96u;
            base_req.sampling.temperature = 0.0f;
            base_req.ignore_eos = true;
            base_req.thinking.tokens = 64u;
            base_req.thinking.close_token = close_tok;

            const RequestRun ref_hard = run_regular_ref(70, 71, base_req);
            check(!ref_hard.error && ref_hard.done && ref_hard.done_tokens.size() == 96u,
                  "Scenario 8a: regular MTP hard-close thinking reference completed");
            ref_think_tokens = ref_hard.done_tokens;

            const uint64_t rounds_before = serve->spec_stats().serve_mcu_mtp_rounds;
            uint64_t rounds_during_think = 0u;
            uint64_t rounds_after_think = 0u;
            ServeRequestSpec c1_req = base_req;
            c1_req.request_id = 72;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto adm = serve->admit(c1_req, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 8a: admit c=1 hard-close thinking");
            collect_events(events, runs);
            while (serve->busy()) {
                const uint64_t r0 = serve->spec_stats().serve_mcu_mtp_rounds;
                const std::size_t emitted_before = runs[72].streamed.size();
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                const uint64_t dr = serve->spec_stats().serve_mcu_mtp_rounds - r0;
                if (emitted_before < 64u) rounds_during_think += dr;
                else rounds_after_think += dr;
            }
            const auto& r = runs[72];
            check(!r.error && r.done && r.finish_reason == ref_hard.finish_reason &&
                      r.streamed == r.done_tokens && r.done_tokens == ref_hard.done_tokens &&
                      r.done_tokens.size() > 64u && r.done_tokens[64u] == close_tok,
                  "Scenario 8a: c=1 hard-close thinking exact parity with regular MTP");
            check(serve->spec_stats().serve_mcu_mtp_rounds > rounds_before &&
                      rounds_during_think > 0u && rounds_after_think > 0u,
                  "Scenario 8a: GPU-MCU MTP fired in both thinking and answer phases");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 8a: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 8a: zero leaks (0,0,0)");
        }

        {
            const int32_t close_tok = 248069;
            ServeRequestSpec base_req;
            base_req.input_ids = prompt_think;
            base_req.max_new_tokens = 96u;
            base_req.sampling.temperature = 0.0f;
            base_req.ignore_eos = true;
            base_req.thinking.tokens = 64u;
            base_req.thinking.close_token = close_tok;
            base_req.thinking.soft_close_tokens = {198, close_tok};

            const RequestRun ref_soft = run_regular_ref(73, 74, base_req);
            check(!ref_soft.error && ref_soft.done && ref_soft.done_tokens.size() == 96u,
                  "Scenario 8b: regular MTP soft-close thinking reference completed");

            uint64_t rounds_during_think = 0u;
            uint64_t rounds_after_think = 0u;
            ServeRequestSpec c1_req = base_req;
            c1_req.request_id = 75;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto adm = serve->admit(c1_req, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 8b: admit c=1 soft-close thinking");
            collect_events(events, runs);
            while (serve->busy()) {
                const uint64_t r0 = serve->spec_stats().serve_mcu_mtp_rounds;
                const std::size_t emitted_before = runs[75].streamed.size();
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                const uint64_t dr = serve->spec_stats().serve_mcu_mtp_rounds - r0;
                if (emitted_before < 64u) rounds_during_think += dr;
                else rounds_after_think += dr;
            }
            const auto& r = runs[75];
            check(!r.error && r.done && r.finish_reason == ref_soft.finish_reason &&
                      r.streamed == r.done_tokens && r.done_tokens == ref_soft.done_tokens &&
                      r.done_tokens.size() > 65u && r.done_tokens[64u] == 198 &&
                      r.done_tokens[65u] == close_tok,
                  "Scenario 8b: c=1 soft-close thinking exact parity with regular MTP");
            check(rounds_during_think > 0u && rounds_after_think > 0u,
                  "Scenario 8b: GPU-MCU MTP fired in both thinking and answer phases");
            check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                  "Scenario 8b: MCU MTP FSM released on idle");
            check_zero_leaks(*session, "Scenario 8b: zero leaks (0,0,0)");
        }

        if (ref_think_tokens.size() >= 48u) {
            int32_t natural_close = -1;
            for (std::size_t idx = 14u; idx < 28u && natural_close < 0; ++idx) {
                const int32_t cand = ref_think_tokens[idx];
                const bool in_prompt =
                    std::find(prompt_think.begin(), prompt_think.end(), cand) != prompt_think.end();
                const bool earlier =
                    std::find(ref_think_tokens.begin(), ref_think_tokens.begin() + idx, cand) !=
                    ref_think_tokens.begin() + idx;
                if (!in_prompt && !earlier) natural_close = cand;
            }
            check(natural_close >= 0, "Scenario 8c: found unique natural close token in ref_think_tokens");
            if (natural_close >= 0) {
                ServeRequestSpec base_req;
                base_req.input_ids = prompt_think;
                base_req.max_new_tokens = 48u;
                base_req.sampling.temperature = 0.0f;
                base_req.ignore_eos = true;
                base_req.thinking.tokens = 36u;
                base_req.thinking.close_token = natural_close;
                base_req.post_thinking.enabled = true;
                base_req.post_thinking.close_token = natural_close;
                base_req.post_thinking.sampling.temperature = 0.0f;

                const RequestRun ref_nat = run_regular_ref(76, 77, base_req);
                check(!ref_nat.error && ref_nat.done && ref_nat.done_tokens.size() == 48u,
                      "Scenario 8c: regular MTP natural-close reference completed");

                ServeRequestSpec c1_req = base_req;
                c1_req.request_id = 78;
                std::unordered_map<int64_t, RequestRun> runs;
                std::vector<ServeEvent> events;
                const auto adm = serve->admit(c1_req, hooks, events);
                check(adm.ok() && adm.value().accepted, "Scenario 8c: admit c=1 natural-close thinking");
                collect_events(events, runs);
                bool saw_natural_close_resident = false;
                uint64_t rounds_before_close = serve->spec_stats().serve_mcu_mtp_rounds;
                uint64_t rounds_at_close = 0u;
                while (serve->busy()) {
                    events.clear();
                    serve->step(events);
                    collect_events(events, runs);
                    if (!saw_natural_close_resident &&
                        std::find(runs[78].streamed.begin(), runs[78].streamed.end(), natural_close) !=
                            runs[78].streamed.end()) {
                        check(runs[78].streamed.back() == natural_close,
                              "Scenario 8c: first burst containing the close ends at the close");
                        saw_natural_close_resident = shelf::qwen4::mcu_mtp_verify_resident_active();
                        rounds_at_close = serve->spec_stats().serve_mcu_mtp_rounds;
                    }
                }
                const auto& r = runs[78];
                check(!r.error && r.done && r.finish_reason == ref_nat.finish_reason &&
                          r.streamed == r.done_tokens && r.done_tokens == ref_nat.done_tokens,
                      "Scenario 8c: c=1 natural-close thinking exact parity with regular MTP");
                check(saw_natural_close_resident && rounds_at_close > rounds_before_close &&
                          serve->spec_stats().serve_mcu_mtp_rounds > rounds_at_close,
                      "Scenario 8c: natural close kept FSM resident and ran MCU in both phases");
                check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                      "Scenario 8c: MCU MTP FSM released on idle");
                check_zero_leaks(*session, "Scenario 8c: zero leaks (0,0,0)");
            }
        }

        {
            const uint64_t rounds_before = serve->spec_stats().serve_mcu_mtp_rounds;
            ServeRequestSpec req80;
            req80.request_id = 80;
            req80.input_ids = prompt_a;
            req80.max_new_tokens = 40u;
            req80.sampling.temperature = 0.6f;
            req80.sampling.top_p = 0.95f;
            req80.sampling.top_k = 20u;
            req80.sampling.seed = 101u;
            req80.ignore_eos = true;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto adm = serve->admit(req80, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 9a: admit stochastic c=1");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
            }
            check(!runs[80].error && runs[80].done && runs[80].done_tokens.size() == 40u &&
                      serve->spec_stats().serve_mcu_mtp_rounds > rounds_before,
                  "Scenario 9a: stochastic c=1 fired autonomous GPU-MCU MTP");
            check_zero_leaks(*session, "Scenario 9a: stochastic c=1 zero leaks (0,0,0)");
        }

        {
            const uint64_t rounds_before = serve->spec_stats().serve_mcu_mtp_rounds;
            const std::size_t mask_words = shelf::engine::token_mask_words(serve->vocab_size());
            std::vector<uint32_t> allow_all(mask_words, 0xFFFFFFFFu);
            ServeRequestSpec req83;
            req83.request_id = 83;
            req83.input_ids = prompt_b;
            req83.max_new_tokens = 16u;
            req83.sampling.temperature = 0.6f;
            req83.sampling.top_p = 0.95f;
            req83.sampling.top_k = 20u;
            req83.sampling.seed = 55u;
            req83.grammar = true;
            req83.has_token_bitmask = true;
            req83.token_bitmask = allow_all;
            req83.ignore_eos = false;
            std::unordered_map<int64_t, RequestRun> runs;
            std::vector<ServeEvent> events;
            const auto adm = serve->admit(req83, hooks, events);
            check(adm.ok() && adm.value().accepted, "Scenario 9d: admit xgrammar request");
            collect_events(events, runs);
            for (const auto& ev : events) {
                if (ev.kind == ServeEvent::Kind::Token && ev.need_mask) {
                    (void)serve->apply_token_mask(83, allow_all);
                }
            }
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
                for (const auto& ev : events) {
                    if (ev.kind == ServeEvent::Kind::Token && ev.need_mask) {
                        (void)serve->apply_token_mask(83, allow_all);
                    }
                }
            }
            check(!runs[83].error && runs[83].done && !runs[83].done_tokens.empty() &&
                      runs[83].done_tokens.size() <= 16u &&
                      serve->spec_stats().serve_mcu_mtp_rounds == rounds_before,
                  "Scenario 9d: xgrammar request safely falls back off GPU-MCU MTP");
            check_zero_leaks(*session, "Scenario 9d: xgrammar zero leaks (0,0,0)");
        }

        if (!batch_mtp) {
            check(shelf::runtime::gpu_mcu::GpuMcuFsm::aql_create_count() == fsm_creates_before + 1u,
                  "Zero HSA queue / HSACO recreations across all requests and transitions");
        }
        check(shelf::qwen4::mcu_mtp_verify_fsm_start_count() >= fsm_starts_before + 5u,
              "Persistent FSM performed multiple lightweight start/stop cycles");

        serve->write_final_stats();
        serve.reset();
        const Status shut = session->shutdown();
        check(shut.ok(), "MTP ComputeSession::shutdown");
    }

    check(arena->rewind(weight_mark, stream).ok(), "arena rewind before AR coexistence");

    {
        ComputeConfig ar_cfg = make_qwen4_config(model_dir, false, 2048u, 4u);
        auto sess_res = ComputeSession::create_borrowed(ar_cfg, *loaded_model, *arena, stream);
        check(sess_res.ok(), "Scenario 7: AR ComputeSession::create_borrowed");
        if (sess_res.ok()) {
            auto session = sess_res.release();
            ServeConfig scfg;
            scfg.mtp_enabled = false;
            auto ctrl_res = ServeController::create(*session, scfg);
            check(ctrl_res.ok(), "Scenario 7: AR ServeController::create");
            if (ctrl_res.ok()) {
                auto serve = ctrl_res.release();
                ServePrefillHooks hooks{};
                std::unordered_map<int64_t, RequestRun> runs;
                std::vector<ServeEvent> events;
                ServeRequestSpec r1;
                r1.request_id = 101;
                r1.input_ids = prompt_a;
                r1.max_new_tokens = 24u;
                r1.sampling.temperature = 0.0f;
                r1.ignore_eos = true;
                ServeRequestSpec r2;
                r2.request_id = 102;
                r2.input_ids = prompt_b;
                r2.max_new_tokens = 24u;
                r2.sampling.temperature = 0.0f;
                r2.ignore_eos = true;
                auto a1 = serve->admit(r1, hooks, events);
                auto a2 = serve->admit(r2, hooks, events);
                check(a1.ok() && a1.value().accepted && a2.ok() && a2.value().accepted,
                      "Scenario 7: admit AR pair with MCU MTP and batch decode");
                if (batch_mtp) {
                    for (int64_t id = 103; id <= 104; ++id) {
                        ServeRequestSpec next = r1;
                        next.request_id = id;
                        next.input_ids = make_prompt(128u, static_cast<int32_t>(id));
                        auto admitted = serve->admit(next, hooks, events);
                        check(admitted.ok() && admitted.value().accepted, "Scenario 7: admit AR c=4");
                    }
                }
                collect_events(events, runs);
                while (serve->busy()) {
                    events.clear();
                    serve->step(events);
                    collect_events(events, runs);
                }
                for (int64_t id = 101; id <= (batch_mtp ? 104 : 102); ++id) {
                    check(!runs[id].error && runs[id].done && runs[id].done_tokens.size() == 24u &&
                              runs[id].streamed == runs[id].done_tokens,
                          "Scenario 7: AR coexistence completed cleanly");
                }
                check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                      "Scenario 7: no resident MCU MTP FSM after AR coexistence");
                check_zero_leaks(*session, "Scenario 7: AR zero leaks (0,0,0)");
                serve.reset();
            }
            check(session->shutdown().ok(), "Scenario 7: AR ComputeSession::shutdown");
        }
    }

    check(arena->rewind(weight_mark, stream).ok(), "arena rewind before logit_bias fallback");

    {
        const std::string bias_path = "/tmp/shelf_test_a458_logit_bias.json";
        {
            std::ofstream bf(bias_path);
            bf << "{\"10\": -5.0}\n";
        }
        ComputeConfig bias_cfg = make_qwen4_config(model_dir, true, 2048u, 4u);
        bias_cfg.logit_bias_file = bias_path;
        auto sess_res = ComputeSession::create_borrowed(bias_cfg, *loaded_model, *arena, stream);
        std::filesystem::remove(bias_path);
        check(sess_res.ok(), "Scenario 9c: logit_bias ComputeSession::create_borrowed");
        if (sess_res.ok()) {
            auto session = sess_res.release();
            ServeConfig scfg;
            scfg.mtp_enabled = true;
            scfg.mtp_drafts = 2u;
            auto ctrl_res = ServeController::create(*session, scfg);
            check(ctrl_res.ok(), "Scenario 9c: logit_bias ServeController::create");
            if (ctrl_res.ok()) {
                auto serve = ctrl_res.release();
                ServePrefillHooks hooks{};
                std::unordered_map<int64_t, RequestRun> runs;
                std::vector<ServeEvent> events;
                ServeRequestSpec req82;
                req82.request_id = 82;
                req82.input_ids = prompt_b;
                req82.max_new_tokens = 24u;
                req82.sampling.temperature = 0.0f;
                req82.ignore_eos = true;
                const auto adm = serve->admit(req82, hooks, events);
                check(adm.ok() && adm.value().accepted, "Scenario 9c: admit logit_bias request");
                collect_events(events, runs);
                while (serve->busy()) {
                    events.clear();
                    serve->step(events);
                    collect_events(events, runs);
                }
                check(!runs[82].error && runs[82].done && runs[82].done_tokens.size() == 24u &&
                          serve->spec_stats().serve_mcu_mtp_rounds == 0u,
                      "Scenario 9c: logit_bias safely falls back to regular MTP");
                check_zero_leaks(*session, "Scenario 9c: logit_bias zero leaks (0,0,0)");
                serve.reset();
            }
            check(session->shutdown().ok(), "Scenario 9c: logit_bias ComputeSession::shutdown");
        }
    }

    check(arena->rewind(weight_mark, stream).ok(), "arena rewind before shadow n-gram session");

    {
        std::vector<int32_t> prompt_repeat;
        const int32_t header[] = {
            248045, 846, 198, 22493, 279, 2701, 4195, 290, 4682, 279, 1008, 3774, 25, 198
        };
        const int32_t snippet[] = {
            2821, 220, 16, 25, 220, 755, 220, 4189, 220, 61, 220, 220, 16, 15, 26, 198,
            2821, 220, 17, 25, 220, 755, 220, 4189, 220, 61, 220, 220, 17, 15, 26, 198,
            2821, 220, 18, 25, 220, 755, 220, 4189, 220, 61, 220, 220, 18, 15, 26, 198,
            2821, 220, 19, 25, 220, 755, 220, 4189, 220, 61, 220, 220, 19, 15, 26, 198
        };
        prompt_repeat.insert(prompt_repeat.end(), std::begin(header), std::end(header));
        for (int rep = 0; rep < 3; ++rep) {
            prompt_repeat.insert(prompt_repeat.end(), std::begin(snippet), std::end(snippet));
        }
        prompt_repeat.push_back(248046);
        prompt_repeat.push_back(198);
        prompt_repeat.push_back(248045);
        prompt_repeat.push_back(74455);
        prompt_repeat.push_back(198);

        std::vector<int32_t> ref_repeat_tokens;
        std::vector<int32_t> ref_switch_tokens;
        {
            ComputeConfig ng_ref_cfg = make_qwen4_config(model_dir, true, 4096u, 4u);
            ng_ref_cfg.ngram.enabled = false;
            ng_ref_cfg.prefix_cache = false;
            auto ref_sess_res = ComputeSession::create_borrowed(ng_ref_cfg, *loaded_model, *arena, stream);
            check(ref_sess_res.ok(), "Scenario 10a: no-ngram ComputeSession::create_borrowed");
            if (ref_sess_res.ok()) {
                auto ref_session = ref_sess_res.release();
                ServeConfig scfg;
                scfg.mtp_enabled = true;
                scfg.mtp_drafts = 2u;
                auto ref_ctrl_res = ServeController::create(*ref_session, scfg);
                check(ref_ctrl_res.ok(), "Scenario 10a: no-ngram ServeController::create");
                if (ref_ctrl_res.ok()) {
                    auto ref_serve = ref_ctrl_res.release();
                    ServePrefillHooks hooks{};

                    ServeRequestSpec ng_ref_req;
                    ng_ref_req.request_id = 200;
                    ng_ref_req.input_ids = prompt_repeat;
                    ng_ref_req.max_new_tokens = 96u;
                    ng_ref_req.sampling.temperature = 0.0f;
                    ng_ref_req.ignore_eos = true;

                    const auto st_ref_before = ref_serve->spec_stats();
                    std::unordered_map<int64_t, RequestRun> runs_ref;
                    std::vector<ServeEvent> events;
                    const auto adm_ref = ref_serve->admit(ng_ref_req, hooks, events);
                    check(adm_ref.ok() && adm_ref.value().accepted,
                          "Scenario 10a: admit c=1 no-ngram MCU reference");
                    collect_events(events, runs_ref);
                    while (ref_serve->busy()) {
                        events.clear();
                        ref_serve->step(events);
                        collect_events(events, runs_ref);
                    }
                    const auto st_ref_after = ref_serve->spec_stats();
                    const uint64_t ref_ng_hits =
                        (st_ref_after.serve_mcu_ngram_replace_hits - st_ref_before.serve_mcu_ngram_replace_hits) +
                        (st_ref_after.serve_mcu_ngram_extend_hits - st_ref_before.serve_mcu_ngram_extend_hits) +
                        (st_ref_after.serve_mcu_ngram_full_skip_hits - st_ref_before.serve_mcu_ngram_full_skip_hits);
                    check(!runs_ref[200].error && runs_ref[200].done &&
                              runs_ref[200].done_tokens.size() == 96u && ref_ng_hits == 0u,
                          "Scenario 10a: c=1 no-ngram MCU reference completed cleanly");
                    ref_repeat_tokens = runs_ref[200].done_tokens;

                    ServeRequestSpec switch_ref_req;
                    switch_ref_req.request_id = 206;
                    switch_ref_req.input_ids = prompt_a;
                    switch_ref_req.max_new_tokens = 48u;
                    switch_ref_req.sampling.temperature = 0.0f;
                    switch_ref_req.ignore_eos = true;
                    std::unordered_map<int64_t, RequestRun> runs_sw_ref;
                    events.clear();
                    const auto adm_sw_ref = ref_serve->admit(switch_ref_req, hooks, events);
                    check(adm_sw_ref.ok() && adm_sw_ref.value().accepted,
                          "Scenario 10c: admit clean no-ngram reference for switched prompt");
                    collect_events(events, runs_sw_ref);
                    while (ref_serve->busy()) {
                        events.clear();
                        ref_serve->step(events);
                        collect_events(events, runs_sw_ref);
                    }
                    check(!runs_sw_ref[206].error && runs_sw_ref[206].done &&
                              runs_sw_ref[206].done_tokens.size() == 48u,
                          "Scenario 10c: clean no-ngram reference completed cleanly");
                    ref_switch_tokens = runs_sw_ref[206].done_tokens;
                    check_zero_leaks(*ref_session, "Scenario 10a: no-ngram reference zero leaks (0,0,0)");
                    ref_serve.reset();
                }
                check(ref_session->shutdown().ok(), "Scenario 10a: no-ngram ComputeSession::shutdown");
            }
        }

        check(arena->rewind(weight_mark, stream).ok(), "arena rewind before Shadow N-gram enabled session");

        ComputeConfig ng_cfg = make_qwen4_config(model_dir, true, 4096u, 4u);
        ng_cfg.ngram.enabled = true;
        ng_cfg.prefix_cache = false;
        auto sess_res = ComputeSession::create_borrowed(ng_cfg, *loaded_model, *arena, stream);
        check(sess_res.ok(), "Scenario 10: Shadow N-gram ComputeSession::create_borrowed");
        if (sess_res.ok()) {
            auto session = sess_res.release();
            ServeConfig scfg;
            scfg.mtp_enabled = true;
            scfg.mtp_drafts = 2u;
            auto ctrl_res = ServeController::create(*session, scfg);
            check(ctrl_res.ok(), "Scenario 10: Shadow N-gram ServeController::create");
            if (ctrl_res.ok()) {
                auto serve = ctrl_res.release();
                ServePrefillHooks hooks{};

                ServeRequestSpec ng_req;
                ng_req.request_id = 201;
                ng_req.input_ids = prompt_repeat;
                ng_req.max_new_tokens = 96u;
                ng_req.sampling.temperature = 0.0f;
                ng_req.ignore_eos = true;
                const auto st_before = serve->spec_stats();
                std::unordered_map<int64_t, RequestRun> runs_ng;
                std::vector<ServeEvent> events;
                const auto adm_ng = serve->admit(ng_req, hooks, events);
                check(adm_ng.ok() && adm_ng.value().accepted,
                      "Scenario 10a: admit Shadow N-gram greedy c=1");
                collect_events(events, runs_ng);
                uint32_t bursts = 0u;
                while (serve->busy()) {
                    const auto before = serve->spec_stats();
                    events.clear();
                    serve->step(events);
                    const auto after = serve->spec_stats();
                    const auto rounds = after.serve_mcu_mtp_rounds - before.serve_mcu_mtp_rounds;
                    if (rounds > 0u) {
                        ++bursts;
                        check(after.proposed_drafts - before.proposed_drafts <= 2u * rounds,
                              "Scenario 10a: default Shadow stays within K=2 in each burst");
                    }
                    collect_events(events, runs_ng);
                }
                const auto st_after = serve->spec_stats();
                const uint64_t ng_hits =
                    (st_after.serve_mcu_ngram_replace_hits - st_before.serve_mcu_ngram_replace_hits) +
                    (st_after.serve_mcu_ngram_extend_hits - st_before.serve_mcu_ngram_extend_hits) +
                    (st_after.serve_mcu_ngram_full_skip_hits - st_before.serve_mcu_ngram_full_skip_hits);
                check(!runs_ng[201].error && runs_ng[201].done &&
                          runs_ng[201].done_tokens == ref_repeat_tokens &&
                          st_after.serve_mcu_mtp_rounds > st_before.serve_mcu_mtp_rounds,
                      "Scenario 10a: Shadow N-gram greedy exact parity with no-ngram MCU");
                check(bursts > 1u, "Scenario 10a: crossed autonomous burst boundary");
                check(ng_hits > 0u,
                      "Scenario 10a: Shadow N-gram fired (hits > 0) across persistent bursts");
                check_zero_leaks(*session, "Scenario 10a: Shadow N-gram zero leaks (0,0,0)");

                ServeRequestSpec cancel_req = ng_req;
                cancel_req.request_id = 202;
                std::unordered_map<int64_t, RequestRun> runs_cancel;
                events.clear();
                const auto adm_c = serve->admit(cancel_req, hooks, events);
                check(adm_c.ok() && adm_c.value().accepted,
                      "Scenario 10b: admit Shadow N-gram request for mid-burst cancel");
                collect_events(events, runs_cancel);
                bool cancelled_ng = false;
                const uint64_t r_before_c = serve->spec_stats().serve_mcu_mtp_rounds;
                while (serve->busy()) {
                    events.clear();
                    serve->step(events);
                    collect_events(events, runs_cancel);
                    if (!cancelled_ng && serve->spec_stats().serve_mcu_mtp_rounds > r_before_c &&
                        !runs_cancel[202].done) {
                        events.clear();
                        const bool ok = serve->cancel(202, events);
                        collect_events(events, runs_cancel);
                        check(ok, "Scenario 10b: mid-burst Shadow N-gram cancel returned true");
                        cancelled_ng = true;
                    }
                }
                check(cancelled_ng && runs_cancel[202].done &&
                          runs_cancel[202].finish_reason == "cancelled" &&
                          !shelf::qwen4::mcu_mtp_verify_resident_active(),
                      "Scenario 10b: Shadow N-gram mid-burst cancel cleaned up cleanly");
                check_zero_leaks(*session, "Scenario 10b: Shadow N-gram cancel zero leaks (0,0,0)");

                ServeRequestSpec switch_req;
                switch_req.request_id = 203;
                switch_req.input_ids = prompt_a;
                switch_req.max_new_tokens = 48u;
                switch_req.sampling.temperature = 0.0f;
                switch_req.ignore_eos = true;
                std::unordered_map<int64_t, RequestRun> runs_sw;
                events.clear();
                const auto adm_sw = serve->admit(switch_req, hooks, events);
                check(adm_sw.ok() && adm_sw.value().accepted,
                      "Scenario 10c: admit different prompt after Shadow N-gram");
                collect_events(events, runs_sw);
                while (serve->busy()) {
                    events.clear();
                    serve->step(events);
                    collect_events(events, runs_sw);
                }
                check(!runs_sw[203].error && runs_sw[203].done &&
                          runs_sw[203].done_tokens == ref_switch_tokens,
                      "Scenario 10c: request-switch resets persistent ring with exact parity");
                check_zero_leaks(*session, "Scenario 10c: request-switch zero leaks (0,0,0)");

                ServeRequestSpec stoch_ng;
                stoch_ng.request_id = 204;
                stoch_ng.input_ids = prompt_repeat;
                stoch_ng.max_new_tokens = 64u;
                stoch_ng.sampling.temperature = 0.6f;
                stoch_ng.sampling.top_p = 0.95f;
                stoch_ng.sampling.top_k = 20u;
                stoch_ng.sampling.presence_penalty = 1.5f;
                stoch_ng.sampling.seed = 1234u;
                stoch_ng.ignore_eos = true;
                auto run_once = [&](ServeRequestSpec req) -> RequestRun {
                    std::unordered_map<int64_t, RequestRun> rmap;
                    std::vector<ServeEvent> evs;
                    const auto a = serve->admit(req, hooks, evs);
                    check(a.ok() && a.value().accepted, "Scenario 10d: admit stochastic + Shadow N-gram");
                    collect_events(evs, rmap);
                    while (serve->busy()) {
                        evs.clear();
                        serve->step(evs);
                        collect_events(evs, rmap);
                    }
                    return rmap[req.request_id];
                };
                const RequestRun sng0 = run_once(stoch_ng);
                stoch_ng.request_id = 205;
                const RequestRun sng1 = run_once(stoch_ng);
                check(!sng0.error && sng0.done && sng0.done_tokens.size() == 64u &&
                          !sng1.error && sng1.done && sng1.done_tokens == sng0.done_tokens,
                      "Scenario 10d: stochastic Chat (temp=0.6 top_k=20 pp=1.5) + Shadow N-gram bit-reproducible");
                check_zero_leaks(*session, "Scenario 10d: stochastic + Shadow N-gram zero leaks (0,0,0)");

                if (batch_mtp) {
                    auto run_batch_ng = [&](uint32_t concurrency, int64_t base_id,
                                            const char* ng_env, const char* burst_env,
                                            bool use_repeat_prompt,
                                            uint64_t& out_ng_hits) -> std::vector<std::vector<int32_t>> {
                        if (ng_env != nullptr) setenv("SHELF_MCU_BATCH_MTP_NGRAM", ng_env, 1);
                        else unsetenv("SHELF_MCU_BATCH_MTP_NGRAM");
                        if (burst_env != nullptr) setenv("SHELF_MCU_BATCH_MTP_BURST", burst_env, 1);
                        else unsetenv("SHELF_MCU_BATCH_MTP_BURST");
                        const auto sb = serve->spec_stats();
                        std::unordered_map<int64_t, RequestRun> rmap;
                        std::vector<ServeEvent> evs;
                        for (uint32_t i = 0u; i < concurrency; ++i) {
                            ServeRequestSpec req;
                            req.request_id = base_id + static_cast<int64_t>(i);
                            req.input_ids = use_repeat_prompt ? prompt_repeat
                                                              : make_prompt(128u, static_cast<int32_t>(300 + i));
                            req.max_new_tokens = 64u;
                            req.sampling.temperature = 0.0f;
                            req.ignore_eos = true;
                            const auto adm = serve->admit(req, hooks, evs);
                            check(adm.ok() && adm.value().accepted, "Scenario 10e: admit batch shadow ngram req");
                        }
                        collect_events(evs, rmap);
                        while (serve->busy()) {
                            evs.clear();
                            serve->step(evs);
                            collect_events(evs, rmap);
                        }
                        const auto sa = serve->spec_stats();
                        out_ng_hits =
                            (sa.serve_mcu_ngram_replace_hits - sb.serve_mcu_ngram_replace_hits) +
                            (sa.serve_mcu_ngram_extend_hits - sb.serve_mcu_ngram_extend_hits) +
                            (sa.serve_mcu_ngram_full_skip_hits - sb.serve_mcu_ngram_full_skip_hits);
                        std::vector<std::vector<int32_t>> outs;
                        outs.reserve(concurrency);
                        for (uint32_t i = 0u; i < concurrency; ++i) {
                            const auto& rr = rmap[base_id + static_cast<int64_t>(i)];
                            check(!rr.error && rr.done && rr.done_tokens.size() == 64u &&
                                      rr.streamed == rr.done_tokens,
                                  "Scenario 10e: batch shadow ngram request completed cleanly");
                            outs.push_back(rr.done_tokens);
                        }
                        unsetenv("SHELF_MCU_BATCH_MTP_NGRAM");
                        unsetenv("SHELF_MCU_BATCH_MTP_BURST");
                        return outs;
                    };

                    uint64_t hits_c2_off = 0u, hits_c2_b1 = 0u, hits_c2_b8 = 0u;
                    const auto c2_off = run_batch_ng(2u, 220, "0", "8", true, hits_c2_off);
                    const auto c2_b1 = run_batch_ng(2u, 230, "1", "1", true, hits_c2_b1);
                    const auto c2_b8 = run_batch_ng(2u, 240, "1", "8", true, hits_c2_b8);
                    check(c2_b1 == c2_off && c2_b8 == c2_off,
                          "Scenario 10e: c=2 Batch MTP BURST=1/8 + Shadow N-gram exact parity with N-gram OFF");
                    if (c2_b1 != c2_off || c2_b8 != c2_off) {
                        for (size_t s = 0u; s < c2_off.size(); ++s) {
                            auto d1 = std::mismatch(c2_off[s].begin(), c2_off[s].end(), c2_b1[s].begin(), c2_b1[s].end());
                            auto d8 = std::mismatch(c2_off[s].begin(), c2_off[s].end(), c2_b8[s].begin(), c2_b8[s].end());
                            std::printf("Scenario 10e diag slot=%zu b1==b8:%d off_vs_b1_diff=%zu off_vs_b8_diff=%zu\n",
                                        s, int(c2_b1[s] == c2_b8[s]),
                                        static_cast<size_t>(d1.first - c2_off[s].begin()),
                                        static_cast<size_t>(d8.first - c2_off[s].begin()));
                        }
                    }
                    check(hits_c2_b8 > 0u,
                          "Scenario 10e: c=2 Batch MTP Shadow N-gram fired (hits > 0)");
                    check_zero_leaks(*session, "Scenario 10e: c=2 Batch MTP Shadow N-gram zero leaks (0,0,0)");

                    uint64_t hits_c4_off = 0u, hits_c4_b8 = 0u, hits_c4_sw = 0u;
                    const auto c4_off = run_batch_ng(4u, 250, "0", "8", true, hits_c4_off);
                    const auto c4_b8 = run_batch_ng(4u, 260, "1", "8", true, hits_c4_b8);
                    check(c4_b8 == c4_off && hits_c4_b8 > 0u,
                          "Scenario 10e: c=4 Batch MTP BURST=8 + Shadow N-gram exact parity and hits > 0");
                    const auto c4_sw = run_batch_ng(4u, 270, "1", "8", false, hits_c4_sw);
                    uint64_t hits_c4_sw_ref = 0u;
                    const auto c4_sw_ref = run_batch_ng(4u, 280, "0", "4", false, hits_c4_sw_ref);
                    check(c4_sw == c4_sw_ref,
                          "Scenario 10e: c=4 request-switch + BURST=8 vs BURST=4 exact parity");
                    check_zero_leaks(*session, "Scenario 10e: c=4 request-switch zero leaks (0,0,0)");

                    setenv("SHELF_MCU_BATCH_MTP_NGRAM", "1", 1);
                    setenv("SHELF_MCU_BATCH_MTP_BURST", "8", 1);
                    std::unordered_map<int64_t, RequestRun> runs_bc;
                    events.clear();
                    for (int64_t id = 290; id < 294; ++id) {
                        ServeRequestSpec req;
                        req.request_id = id;
                        req.input_ids = prompt_repeat;
                        req.max_new_tokens = 96u;
                        req.sampling.temperature = 0.0f;
                        req.ignore_eos = true;
                        const auto adm = serve->admit(req, hooks, events);
                        check(adm.ok() && adm.value().accepted, "Scenario 10f: admit c=4 mid-burst cancel");
                    }
                    collect_events(events, runs_bc);
                    bool did_cancel = false;
                    while (serve->busy()) {
                        events.clear();
                        serve->step(events);
                        collect_events(events, runs_bc);
                        if (!did_cancel && !runs_bc[291].done) {
                            events.clear();
                            const bool ok = serve->cancel(291, events);
                            collect_events(events, runs_bc);
                            check(ok, "Scenario 10f: c=4 mid-burst cancel returned true");
                            did_cancel = true;
                        }
                    }
                    unsetenv("SHELF_MCU_BATCH_MTP_NGRAM");
                    unsetenv("SHELF_MCU_BATCH_MTP_BURST");
                    check(did_cancel && runs_bc[291].done && runs_bc[291].finish_reason == "cancelled",
                          "Scenario 10f: cancelled slot terminated cleanly");
                    for (int64_t id : {290, 292, 293}) {
                        check(!runs_bc[id].error && runs_bc[id].done &&
                                  runs_bc[id].done_tokens.size() == 96u &&
                                  runs_bc[id].streamed == runs_bc[id].done_tokens,
                              "Scenario 10f: surviving c=4 slots finished cleanly after cancel");
                    }
                    check_zero_leaks(*session, "Scenario 10f: c=4 mid-burst cancel zero leaks (0,0,0)");
                }

                serve->write_final_stats();
                serve.reset();
            }
            check(session->shutdown().ok(), "Scenario 10: Shadow N-gram ComputeSession::shutdown");
        }
    }

    {
        const char* stress_env = std::getenv("SHELF_MCU_DRAIN_RESTART_STRESS_ITERS");
        const uint32_t stress_iters =
            (stress_env != nullptr && stress_env[0] != '\0')
                ? static_cast<uint32_t>(std::strtoul(stress_env, nullptr, 10))
                : 0u;
        if (stress_iters > 0u) {
            check(arena->rewind(weight_mark, stream).ok(),
                  "Scenario 10g: arena rewind before drain+restart stress");
            ComputeConfig st_cfg = make_qwen4_config(model_dir, true, 1024u, 16u);
            st_cfg.max_num_batched_tokens = 2048u;
            st_cfg.mtp_window = 512u;
            st_cfg.ngram.enabled = true;
            st_cfg.prefix_cache = false;
            auto sess_res = ComputeSession::create_borrowed(st_cfg, *loaded_model, *arena, stream);
            if (!sess_res.ok()) {
                std::fprintf(stderr, "Scenario 10g create_borrowed error: %s\n",
                             sess_res.status().message().c_str());
            }
            check(sess_res.ok(), "Scenario 10g: drain+restart stress ComputeSession::create_borrowed");
            if (sess_res.ok()) {
                auto session = sess_res.release();
                ServeConfig scfg;
                scfg.mtp_enabled = true;
                scfg.mtp_drafts = 2u;
                auto ctrl_res = ServeController::create(*session, scfg);
                check(ctrl_res.ok(), "Scenario 10g: drain+restart stress ServeController::create");
                if (ctrl_res.ok()) {
                    auto serve = ctrl_res.release();
                    ServePrefillHooks hooks{};
                    std::vector<int32_t> prompt_repeat;
                    const int32_t header[] = {
                        248045, 846, 198, 22493, 279, 2701, 4195, 290, 4682, 279, 1008, 3774, 25, 198
                    };
                    const int32_t snippet[] = {
                        2821, 220, 16, 25, 220, 755, 220, 4189, 220, 61, 220, 220, 16, 15, 26, 198,
                        2821, 220, 17, 25, 220, 755, 220, 4189, 220, 61, 220, 220, 17, 15, 26, 198
                    };
                    prompt_repeat.insert(prompt_repeat.end(), std::begin(header), std::end(header));
                    for (int rep = 0; rep < 3; ++rep) {
                        prompt_repeat.insert(prompt_repeat.end(), std::begin(snippet), std::end(snippet));
                    }
                    prompt_repeat.push_back(248046);
                    prompt_repeat.push_back(198);
                    prompt_repeat.push_back(248045);
                    prompt_repeat.push_back(74455);
                    prompt_repeat.push_back(198);

                    uint32_t total_transitions = 0u;
                    bool stress_ok = true;
                    int64_t next_stress_id = 10000;
                    for (uint32_t iter = 0u; iter < stress_iters && stress_ok; ++iter) {
                        const bool ngram_on = (iter & 1u) == 0u;
                        setenv("SHELF_MCU_BATCH_MTP_NGRAM", ngram_on ? "1" : "0", 1);
                        setenv("SHELF_MCU_BATCH_MTP_BURST", (iter % 3u == 0u) ? "8" : "4", 1);
                        std::unordered_map<int64_t, RequestRun> sruns;
                        std::vector<ServeEvent> events;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            ServeRequestSpec req;
                            req.request_id = next_stress_id++;
                            req.input_ids = ((i & 1u) == 0u)
                                ? prompt_repeat
                                : make_prompt(64u, static_cast<int32_t>(400 + iter * 17u + i));
                            req.max_new_tokens = (i < 10u) ? 5u : ((i < 14u) ? 10u : 15u);
                            req.sampling.temperature = 0.0f;
                            req.ignore_eos = true;
                            const auto adm = serve->admit(req, hooks, events);
                            if (!adm.ok() || !adm.value().accepted) {
                                stress_ok = false;
                                break;
                            }
                        }
                        collect_events(events, sruns);
                        while (serve->busy()) {
                            events.clear();
                            serve->step(events);
                            collect_events(events, sruns);
                        }
                        if (sruns.size() != 16u) stress_ok = false;
                        for (const auto& [rid, rr] : sruns) {
                            const auto lane = rid - (next_stress_id - 16);
                            const size_t expected = lane < 10 ? 5u : (lane < 14 ? 10u : 15u);
                            if (lane < 0 || lane >= 16 || rr.error || !rr.done ||
                                rr.streamed != rr.done_tokens || rr.done_tokens.size() != expected) {
                                std::fprintf(stderr,
                                             "Scenario 10g stress fail iter=%u req=%lld err=%d done=%d\n",
                                             iter, static_cast<long long>(rid),
                                             int(rr.error), int(rr.done));
                                stress_ok = false;
                            }
                        }
                        if (stress_ok) total_transitions += 3u;
                    }
                    unsetenv("SHELF_MCU_BATCH_MTP_NGRAM");
                    unsetenv("SHELF_MCU_BATCH_MTP_BURST");
                    std::printf("Scenario 10g drain-restart stress: iters=%u transitions=%u ok=%d\n",
                                stress_iters, total_transitions, int(stress_ok));
                    check(stress_ok && total_transitions >= stress_iters * 3u,
                          "Scenario 10g: c=16->c=6->c=2 drain+restart stress 0 timeouts");
                    check_zero_leaks(*session, "Scenario 10g: drain+restart stress zero leaks (0,0,0)");
                    serve->write_final_stats();
                    serve.reset();
                }
                check(session->shutdown().ok(), "Scenario 10g: drain+restart stress ComputeSession::shutdown");
            }
        }
    }

    if (!batch_mtp) {
        check(arena->rewind(weight_mark, stream).ok(), "arena rewind before Scenario 11 (K=4 MCU=0)");
        std::vector<int32_t> ref_k4_greedy;
        {
            setenv("SHELF_MCU_MTP", "0", 1);
            ComputeConfig k4_host_cfg = make_qwen4_config(model_dir, true, 2048u, 4u, 4u);
            auto sess_res = ComputeSession::create_borrowed(k4_host_cfg, *loaded_model, *arena, stream);
            check(sess_res.ok(), "Scenario 11: K=4 MCU=0 ComputeSession::create_borrowed");
            if (sess_res.ok()) {
                auto session = sess_res.release();
                ServeConfig scfg;
                scfg.mtp_enabled = true;
                scfg.mtp_drafts = 4u;
                auto ctrl_res = ServeController::create(*session, scfg);
                check(ctrl_res.ok(), "Scenario 11: K=4 MCU=0 ServeController::create");
                if (ctrl_res.ok()) {
                    auto serve = ctrl_res.release();
                    ServePrefillHooks hooks{};
                    std::unordered_map<int64_t, RequestRun> runs;
                    std::vector<ServeEvent> events;
                    ServeRequestSpec req;
                    req.request_id = 1100;
                    req.input_ids = prompt_think;
                    req.max_new_tokens = 48u;
                    req.sampling.temperature = 0.0f;
                    req.ignore_eos = true;
                    auto adm = serve->admit(req, hooks, events);
                    check(adm.ok() && adm.value().accepted, "Scenario 11: admit K=4 MCU=0 greedy");
                    collect_events(events, runs);
                    while (serve->busy()) {
                        events.clear();
                        serve->step(events);
                        collect_events(events, runs);
                    }
                    const auto& r = runs[1100];
                    const ServeSpecStats st = serve->spec_stats();
                    check(!r.error && r.done && r.done_tokens.size() == 48u &&
                              st.serve_mcu_mtp_rounds == 0u,
                          "Scenario 11: K=4 MCU=0 greedy completes cleanly with 0 MCU rounds");
                    ref_k4_greedy = r.done_tokens;
                    check_zero_leaks(*session, "Scenario 11: K=4 MCU=0 zero leaks (0,0,0)");
                    serve.reset();
                }
                check(session->shutdown().ok(), "Scenario 11: K=4 MCU=0 ComputeSession::shutdown");
            }
        }

        check(arena->rewind(weight_mark, stream).ok(), "arena rewind before Scenario 11 (K=4 MCU=2)");
        shelf::scheduling::SamplingConfig greedy_s{};
        greedy_s.temperature = 0.0f;
        shelf::scheduling::SamplingConfig think_s{};
        think_s.temperature = 1.0f;
        think_s.top_p = 0.95f;
        think_s.top_k = 20u;
        think_s.presence_penalty = 0.0f;
        think_s.seed = 42ull;
        shelf::scheduling::SamplingConfig nonthink_s{};
        nonthink_s.temperature = 0.7f;
        nonthink_s.top_p = 0.80f;
        nonthink_s.top_k = 20u;
        nonthink_s.presence_penalty = 1.5f;
        nonthink_s.seed = 42ull;
        {
            setenv("SHELF_MCU_MTP", "2", 1);
            ComputeConfig k4_mcu_cfg = make_qwen4_config(model_dir, true, 2048u, 4u, 4u);
            auto sess_res = ComputeSession::create_borrowed(k4_mcu_cfg, *loaded_model, *arena, stream);
            check(sess_res.ok(), "Scenario 11: K=4 MCU=2 ComputeSession::create_borrowed");
            if (sess_res.ok()) {
                auto session = sess_res.release();
                ServeConfig scfg;
                scfg.mtp_enabled = true;
                scfg.mtp_drafts = 4u;
                auto ctrl_res = ServeController::create(*session, scfg);
                check(ctrl_res.ok(), "Scenario 11: K=4 MCU=2 ServeController::create");
                if (ctrl_res.ok()) {
                    auto serve = ctrl_res.release();
                    check(!serve->mtp_c1_dyn_k_active(),
                          "Scenario 11: explicit K=4 keeps Dyn-K inactive");
                    ServePrefillHooks hooks{};
                    auto run_k4_req = [&](int64_t rid, const shelf::scheduling::SamplingConfig& samp,
                                          uint32_t expected_width = 0u) {
                        std::unordered_map<int64_t, RequestRun> runs;
                        std::vector<ServeEvent> events;
                        ServeRequestSpec req;
                        req.request_id = rid;
                        req.input_ids = prompt_think;
                        req.max_new_tokens = 48u;
                        req.sampling = samp;
                        req.ignore_eos = true;
                        auto adm = serve->admit(req, hooks, events);
                        check(adm.ok() && adm.value().accepted, "Scenario 11: admit K=4 MCU=2 request");
                        collect_events(events, runs);
                        bool saw_burst = false;
                        while (serve->busy()) {
                            const auto before = serve->spec_stats();
                            events.clear();
                            serve->step(events);
                            const auto after = serve->spec_stats();
                            const auto rounds = after.serve_mcu_mtp_rounds - before.serve_mcu_mtp_rounds;
                            if (expected_width && rounds) {
                                saw_burst = true;
                                check(after.proposed_drafts - before.proposed_drafts == expected_width * rounds,
                                      "Scenario 11: explicit K=4 preserves fixed draft width");
                            }
                            collect_events(events, runs);
                        }
                        if (expected_width) check(saw_burst, "Scenario 11: observed an autonomous burst");
                        return runs[rid];
                    };

                    const uint64_t r0 = serve->spec_stats().serve_mcu_mtp_rounds;
                    const auto g_out = run_k4_req(1101, greedy_s, 4u);
                    const uint64_t r1 = serve->spec_stats().serve_mcu_mtp_rounds;
                    check(!g_out.error && g_out.done && g_out.done_tokens == ref_k4_greedy && r1 > r0,
                          "Scenario 11: K=4 MCU=2 greedy matches MCU=0 bit-exact with mcu_auto_rounds > 0");
                    check_zero_leaks(*session, "Scenario 11: K=4 MCU=2 greedy zero leaks");

                    const auto t1 = run_k4_req(1102, think_s, 4u);
                    const uint64_t r2 = serve->spec_stats().serve_mcu_mtp_rounds;
                    const auto t2 = run_k4_req(1103, think_s, 4u);
                    const uint64_t r3 = serve->spec_stats().serve_mcu_mtp_rounds;
                    check(!t1.error && t1.done && t1.done_tokens.size() == 48u &&
                              t1.done_tokens == t2.done_tokens && r2 > r1 && r3 > r2,
                          "Scenario 11: K=4 MCU=2 Gumbel-Max Thinking (T=1.0, top_k=20) fixed-seed deterministic with mcu_auto_rounds > 0");
                    check_zero_leaks(*session, "Scenario 11: K=4 MCU=2 Thinking zero leaks");

                    const auto nt1 = run_k4_req(1104, nonthink_s, 4u);
                    const uint64_t r4 = serve->spec_stats().serve_mcu_mtp_rounds;
                    const auto nt2 = run_k4_req(1105, nonthink_s, 4u);
                    const uint64_t r5 = serve->spec_stats().serve_mcu_mtp_rounds;
                    check(!nt1.error && nt1.done && nt1.done_tokens.size() == 48u &&
                              nt1.done_tokens == nt2.done_tokens && r4 > r3 && r5 > r4,
                          "Scenario 11: K=4 MCU=2 Gumbel-Max Non-thinking (T=0.7, pp=1.5) fixed-seed deterministic with mcu_auto_rounds > 0");
                    check_zero_leaks(*session, "Scenario 11: K=4 MCU=2 Non-thinking zero leaks");
                    serve.reset();
                }
                check(session->shutdown().ok(), "Scenario 11: K=4 MCU=2 ComputeSession::shutdown");
            }
        }

        check(arena->rewind(weight_mark, stream).ok(), "arena rewind before Scenario 11 (C1 auto Dyn-K)");
        {
            setenv("SHELF_MCU_MTP", "2", 1);
            ComputeConfig dynk_cfg = make_qwen4_config(model_dir, true, 2048u, 4u, 2u);
            dynk_cfg.requested.mtp_drafts = 0u;
            dynk_cfg.resolved.mtp_drafts = 2u;
            dynk_cfg.mtp_drafts = 2u;
            dynk_cfg.mtp_drafts_explicit = false;
            dynk_cfg.max_scheduled_output_rows = std::max<uint32_t>(4u * 5u, 16u);
            auto sess_res = ComputeSession::create_borrowed(dynk_cfg, *loaded_model, *arena, stream);
            check(sess_res.ok(), "Scenario 11: C1 auto Dyn-K ComputeSession::create_borrowed");
            if (sess_res.ok()) {
                auto session = sess_res.release();
                ServeConfig scfg;
                scfg.mtp_enabled = true;
                scfg.mtp_drafts = 0u;
                auto ctrl_res = ServeController::create(*session, scfg);
                check(ctrl_res.ok(), "Scenario 11: C1 auto Dyn-K ServeController::create");
                if (ctrl_res.ok()) {
                    auto serve = ctrl_res.release();
                    check(serve->mtp_c1_dyn_k_active() && serve->mtp_c1_auto_drafts() == 4u,
                          "Scenario 11: C1 auto policy enables Dyn-K with auto drafts=4");
                    ServePrefillHooks hooks{};
                    auto run_dynk_req = [&](int64_t rid, const shelf::scheduling::SamplingConfig& samp,
                                            bool check_bounds = true) {
                        std::unordered_map<int64_t, RequestRun> runs;
                        std::vector<ServeEvent> events;
                        ServeRequestSpec req;
                        req.request_id = rid;
                        req.input_ids = prompt_think;
                        req.max_new_tokens = 48u;
                        req.sampling = samp;
                        req.ignore_eos = true;
                        auto adm = serve->admit(req, hooks, events);
                        check(adm.ok() && adm.value().accepted, "Scenario 11: admit C1 auto Dyn-K request");
                        collect_events(events, runs);
                        bool saw_burst = false;
                        while (serve->busy()) {
                            const auto before = serve->spec_stats();
                            events.clear();
                            serve->step(events);
                            const auto after = serve->spec_stats();
                            const auto rounds = after.serve_mcu_mtp_rounds - before.serve_mcu_mtp_rounds;
                            if (check_bounds && rounds) {
                                saw_burst = true;
                                const auto proposed = after.proposed_drafts - before.proposed_drafts;
                                check(proposed >= rounds && proposed <= 4u * rounds,
                                      "Scenario 11: auto Dyn-K proposed width stays within [1, 4]");
                            }
                            collect_events(events, runs);
                        }
                        if (check_bounds) check(saw_burst, "Scenario 11: auto Dyn-K observed an autonomous burst");
                        return runs[rid];
                    };

                    const uint64_t r5 = serve->spec_stats().serve_mcu_mtp_rounds;
                    const auto dg = run_dynk_req(1106, greedy_s);
                    const uint64_t r6 = serve->spec_stats().serve_mcu_mtp_rounds;
                    const auto dt = run_dynk_req(1107, think_s);
                    const uint64_t r7 = serve->spec_stats().serve_mcu_mtp_rounds;
                    const auto dt_repeat = run_dynk_req(1108, think_s);
                    const auto dn = run_dynk_req(1109, nonthink_s);
                    const auto dn_repeat = run_dynk_req(1110, nonthink_s);
                    check(!dt_repeat.error && dt_repeat.done && dt_repeat.done_tokens == dt.done_tokens &&
                              !dn.error && dn.done && dn.done_tokens.size() == 48u &&
                              !dn_repeat.error && dn_repeat.done && dn_repeat.done_tokens == dn.done_tokens,
                          "Scenario 11: Dyn-K fixed-seed replay with and without presence penalty");
                    check(!dg.error && dg.done && dg.done_tokens == ref_k4_greedy && r6 > r5 &&
                              !dt.error && dt.done && dt.done_tokens.size() == 48u && r7 > r6,
                          "Scenario 11: C1 auto Dyn-K greedy bit-exact and Thinking clean with mcu_auto_rounds > 0");
                    check_zero_leaks(*session, "Scenario 11: C1 auto Dyn-K zero leaks");
                    serve.reset();
                }
                check(session->shutdown().ok(), "Scenario 11: C1 auto Dyn-K ComputeSession::shutdown");
            }
        }
    }

    loaded_model.reset();
    (void)arena->shutdown();
    arena.reset();
    (void)hipStreamDestroy(stream);

    std::printf("SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
