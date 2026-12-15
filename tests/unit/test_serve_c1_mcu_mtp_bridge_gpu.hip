#include <shelf/engine/compute_session.h>
#include <shelf/engine/serve.h>
#include <shelf/core/memory/arena.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/qwen4/model/mcu_mtp_verify.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
                                uint32_t max_seq_len, uint32_t max_conc) {
    shelf::models::ModelRuntimeRequest requested;
    requested.model_dir = model_dir;
    requested.max_seq_len = max_seq_len;
    requested.tensor_parallel = 1u;
    requested.expert_parallel = 1u;
    requested.pipeline_parallel = 1u;
    requested.mtp = mtp_mode;
    requested.mtp_drafts = mtp_mode ? 2u : 0u;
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
    cfg.expert_parallel = 1u;
    cfg.pipeline_parallel = 1u;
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
    cfg.mtp_drafts = mtp_mode ? 2u : 0u;
    cfg.mtp_window = 4096u;
    cfg.mtp_sink = 64u;
    cfg.max_num_batched_tokens = 256u;
    if (mtp_mode) {
        cfg.max_scheduled_output_rows = std::max<uint32_t>(max_conc * 3u, 16u);
    }
    return cfg;
}

}

int main() {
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

    auto model_res = shelf::models::LoadedModel::load(model_dir, *arena, stream, false, true, "");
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

    {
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
                }
                if (rounds_when_peers_done != 0u && cur_auto > rounds_when_peers_done) {
                    c1_resumed_after_c4 = true;
                }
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
            req30.input_ids = prompt_b;
            req30.max_new_tokens = 12u;
            req30.sampling.temperature = 0.7f;
            req30.sampling.top_p = 0.9f;
            req30.sampling.top_k = 20u;
            req30.sampling.seed = 42u;
            req30.ignore_eos = true;
            auto adm30 = serve->admit(req30, hooks, events);
            check(adm30.ok() && adm30.value().accepted, "Scenario 5: admit stochastic fallback");
            collect_events(events, runs);
            while (serve->busy()) {
                events.clear();
                serve->step(events);
                collect_events(events, runs);
            }
            check(!runs[30].error && runs[30].done && runs[30].done_tokens.size() == 12u,
                  "Scenario 5: stochastic request completed 12 tokens");
            check(serve->spec_stats().serve_mcu_mtp_rounds == rounds_before,
                  "Scenario 5: stochastic request did not fire autonomous MCU MTP");
            check_zero_leaks(*session, "Scenario 5: zero leaks (0,0,0)");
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

        for (uint32_t n = 1u; n <= 3u; ++n) {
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
                      "Scenario 7: admit AR c=2 with SHELF_MCU_MTP=2 + SHELF_MCU_BATCH_DECODE=1");
                collect_events(events, runs);
                while (serve->busy()) {
                    events.clear();
                    serve->step(events);
                    collect_events(events, runs);
                }
                check(!runs[101].error && runs[101].done && runs[101].done_tokens.size() == 24u &&
                          !runs[102].error && runs[102].done && runs[102].done_tokens.size() == 24u,
                      "Scenario 7: AR c=2 coexistence completed cleanly");
                check(!shelf::qwen4::mcu_mtp_verify_resident_active(),
                      "Scenario 7: no resident MCU MTP FSM after AR coexistence");
                check_zero_leaks(*session, "Scenario 7: AR zero leaks (0,0,0)");
                serve.reset();
            }
            check(session->shutdown().ok(), "Scenario 7: AR ComputeSession::shutdown");
        }
    }

    loaded_model.reset();
    (void)arena->shutdown();
    arena.reset();
    (void)hipStreamDestroy(stream);

    std::printf("SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
