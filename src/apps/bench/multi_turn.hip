#include "kv_tier_common.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/auto_arena_budget.h>
#include <shelf/engine/compute_session.h>
#include <shelf/engine/serve.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_info.h>
#include <shelf/models/model_policy.h>
#include <shelf/runtime/kv_tier_adapter.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using shelf::Status;
using shelf::bench::MultiTurnBenchOptions;
using shelf::bench::MultiTurnBenchReport;
using shelf::bench::MultiTurnModeResult;
using shelf::engine::ArenaBudgetMode;
using shelf::engine::ComputeConfig;
using shelf::engine::ComputeSession;
using shelf::engine::RequestView;
using shelf::engine::ServeConfig;
using shelf::engine::ServeController;
using shelf::engine::ServeEvent;
using shelf::engine::ServePrefillHooks;
using shelf::engine::ServeRequestSpec;
using shelf::engine::ServeSpecStats;
using shelf::runtime::KvTierAdapter;
using shelf::runtime::KvTierAdapterConfig;
using shelf::runtime::KvTierStats;
using shelf::runtime::RequestState;
using shelf::runtime::SamplingConfig;

constexpr uint32_t kPageTokens = 16u;


struct TurnRecord {
    int session_id = 0;
    int turn_idx = 0;
    uint32_t prompt_tokens = 0u;
    uint32_t restored_tokens = 0u;
    uint32_t generated_tokens = 0u;
    double ttft_ms = 0.0;
    double e2e_ms = 0.0;
    double interactivity_tps = 0.0;
};

void mode_labels(const std::string& mode, std::string& label, std::string& short_label) {
    if (mode == "cache_off") {
        label = "Cache OFF";
        short_label = "OFF";
    } else if (mode == "l1_only") {
        label = "L1 VRAM のみ";
        short_label = "L1";
    } else if (mode == "l1_l2_ram") {
        label = "L1 + L2 RAM";
        short_label = "L1+L2";
    } else {
        label = "L1 + L2 RAM + L3 SSD";
        short_label = "L1+L2+L3";
    }
}

bool run_single_mode(const MultiTurnBenchOptions& opts,
                     const std::string& mode,
                     const std::vector<int32_t>& base_tokens,
                     const std::vector<int32_t>& suffix_tokens,
                     const std::vector<std::vector<int>>& waves,
                     const shelf::models::LoadedModel& loaded_model,
                     shelf::gpu::GpuArena& arena,
                     hipStream_t stream,
                     std::size_t weight_mark,
                     std::size_t kv_page_bytes,
                     bool sync_io,
                     uint64_t& observed_per_session_state_bytes,
                     uint32_t& resolved_mtp_drafts,
                     MultiTurnModeResult& out) {
    const bool use_prefix = (mode != "cache_off");
    const bool use_tier = (mode == "l1_l2_ram" || mode == "l1_l2_l3_ssd");
    const uint64_t effective_l3_bytes = (mode == "l1_l2_l3_ssd")
        ? (opts.l3_mib * 1024ull * 1024ull)
        : 4096ull;  // < 1 page => zero L3 spill for L1+L2 RAM-only mode

    const std::string mode_l3_dir = opts.l3_dir + "/" + mode;
    std::error_code ec;


    // Build disjoint session prefixes with a deterministic 16-token identity header.
    std::vector<std::vector<int32_t>> session_histories(static_cast<std::size_t>(opts.sessions));
    const std::size_t body_len = static_cast<std::size_t>(opts.prefix_tokens - 16);
    const std::size_t max_offset = base_tokens.size() > body_len
        ? (base_tokens.size() - body_len)
        : 1u;
    for (int s = 0; s < opts.sessions; ++s) {
        std::vector<int32_t> h;
        h.reserve(static_cast<std::size_t>(
            opts.prefix_tokens + opts.turns * (opts.turn_prompt_tokens + opts.turn_gen_tokens)));
        for (int j = 0; j < 16; ++j) {
            h.push_back(1200 + s * 97 + j * 13);
        }
        const std::size_t offset = (static_cast<std::size_t>(s) * 9216u) % max_offset;
        h.insert(h.end(),
                 base_tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                 base_tokens.begin() + static_cast<std::ptrdiff_t>(offset + body_len));
        session_histories[static_cast<std::size_t>(s)] = std::move(h);
    }

    const uint32_t max_seq_len = static_cast<uint32_t>(
        opts.prefix_tokens + opts.turns * (opts.turn_prompt_tokens + opts.turn_gen_tokens) + 256);

    shelf::models::ModelRuntimeRequest req;
    req.model_dir = opts.model_dir;
    req.max_seq_len = max_seq_len;
    req.tensor_parallel = 1u;
    req.expert_parallel = 1u;
    req.pipeline_parallel = 1u;
    req.mtp = opts.mtp;
    req.mtp_drafts = opts.mtp_drafts;
    auto resolved_res = shelf::models::resolve_model_options(req);
    if (!resolved_res.ok()) {
        std::fprintf(stderr, "[multi-turn] resolve_model_options failed: %s\n",
                     resolved_res.status().message().c_str());
        return false;
    }
    const auto resolved = resolved_res.release();

    ComputeConfig cfg;
    cfg.model_dir = opts.model_dir;
    cfg.requested = req;
    cfg.resolved = resolved;
    cfg.resolved_ready = true;
    cfg.devices = {opts.device};
    cfg.max_seq_len = max_seq_len;
    cfg.max_num_batched_tokens = 4096u;
    cfg.max_concurrent_requests = static_cast<uint32_t>(opts.max_conc);
    cfg.page_tokens = kPageTokens;
    cfg.sampled_ids_only = true;
    cfg.arena_mode = ArenaBudgetMode::Auto;
    cfg.working_set_reserve_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    cfg.private_target_weights = resolved.private_target_weights;
    cfg.private_target_lm_head = resolved.private_target_lm_head;
    cfg.kv_cache_dtype = opts.kv_dtype;
    cfg.rotg4_kv_format = opts.rotg4_format;
    cfg.kv_vram_tokens = opts.kv_vram_tokens;
    cfg.kv_vram_sink_tokens = opts.kv_vram_sink_tokens;
    cfg.kv_l2_cache = opts.kv_l2_cache;
    cfg.prefix_cache = use_prefix;
    cfg.prefix_cache_checkpoints = static_cast<uint32_t>(opts.l1_checkpoints);
    cfg.prefix_cache_policy = opts.prefix_cache_policy;
    cfg.prefix_cache_save_interval = 0u;
    cfg.mtp = opts.mtp;
    cfg.mtp_serve = opts.mtp;
    if (opts.mtp) {
        cfg.mtp_drafts = resolved.mtp_drafts;
        cfg.mtp_drafts_explicit = opts.mtp_drafts != 0u;
        resolved_mtp_drafts = cfg.mtp_drafts;
        const uint32_t verify_rows = cfg.mtp_drafts + 1u;
        const uint32_t batch_rows = std::max<uint32_t>(
            cfg.max_concurrent_requests * verify_rows,
            cfg.mtp_verify_extra_drafts() + 1u);
        if (cfg.max_num_batched_tokens < batch_rows) cfg.max_num_batched_tokens = batch_rows;
        cfg.max_scheduled_output_rows = batch_rows;
    }
    if (resolved.has_rope_profile) cfg.rope_profile = resolved.rope_profile;

    std::shared_ptr<KvTierAdapter> shared_tier;
    if (use_tier) {
        std::filesystem::create_directories(mode_l3_dir, ec);
        if (ec) {
            std::fprintf(stderr, "[multi-turn] failed to create L3 dir '%s': %s\n",
                         mode_l3_dir.c_str(), ec.message().c_str());
            return false;
        }
        const uint64_t l2_bytes = opts.l2_mib * 1024ull * 1024ull;
        const uint64_t staging_bytes = std::min<uint64_t>(l2_bytes, 1024ull * 1024ull * 1024ull);
        const uint64_t slab_bytes = (mode == "l1_l2_l3_ssd")
            ? std::min<uint64_t>(effective_l3_bytes, 2048ull * 1024ull * 1024ull)
            : 4096ull;

        KvTierAdapterConfig tc;
        tc.l3_dir = mode_l3_dir;
        tc.l3_sync_io = sync_io;
        tc.page_size_bytes = kv_page_bytes;
        tc.l1_capacity_bytes = 64ull * 1024ull * 1024ull;
        tc.l2_capacity_bytes = l2_bytes;
        tc.staging_pool_bytes = staging_bytes;
        tc.l3_capacity_bytes = effective_l3_bytes;
        tc.l3_slab_size_bytes = slab_bytes;
        tc.two_hit_admission = false;
        tc.enable_crc32 = true;
        tc.cleanup_l3_on_drop = true;
        auto tres = KvTierAdapter::create(tc, kPageTokens);
        if (!tres.ok()) {
            std::fprintf(stderr, "[multi-turn] KvTierAdapter::create failed: %s\n",
                         tres.status().message().c_str());
            return false;
        }
        shared_tier = std::shared_ptr<KvTierAdapter>(tres.release());
        cfg.shared_kv_tier = shared_tier;
    }

    auto sess_res = ComputeSession::create_borrowed(cfg, loaded_model, arena, stream);
    if (!sess_res.ok()) {
        std::fprintf(stderr, "[multi-turn] ComputeSession::create_borrowed failed: %s\n",
                     sess_res.status().message().c_str());
        if (shared_tier) (void)shared_tier->shutdown();
        (void)arena.rewind(weight_mark, stream);
        return false;
    }
    auto sess = sess_res.release();

    std::unique_ptr<ServeController> serve;
    if (opts.mtp) {
        ServeConfig scfg;
        scfg.mtp_enabled = true;
        scfg.mtp_drafts = opts.mtp_drafts;
        auto ctrl_res = ServeController::create(*sess, scfg);
        if (!ctrl_res.ok()) {
            std::fprintf(stderr, "[multi-turn] ServeController::create failed: %s\n",
                         ctrl_res.status().message().c_str());
            (void)sess->shutdown();
            sess.reset();
            if (shared_tier) (void)shared_tier->shutdown();
            (void)arena.rewind(weight_mark, stream);
            return false;
        }
        serve = ctrl_res.release();
    }

    if (use_prefix && sess->prefix_cache_checkpoints() > 0u &&
        sess->prefix_cache_host_bytes() > 0u) {
        observed_per_session_state_bytes =
            sess->prefix_cache_host_bytes() / sess->prefix_cache_checkpoints();
    } else if (observed_per_session_state_bytes == 0u) {
        const auto mdbg = sess->memory_debug();
        observed_per_session_state_bytes =
            mdbg.gdn_state_bytes / static_cast<uint64_t>(std::max(1, opts.max_conc));
    }

    auto cleanup_mode = [&]() -> bool {
        serve.reset();
        const Status closed = sess->shutdown();
        sess.reset();
        const bool tier_closed = !shared_tier || shared_tier->shutdown().ok();
        const Status rw = arena.rewind(weight_mark, stream);
        if (!rw.ok()) {
            std::fprintf(stderr, "[multi-turn] arena rewind failed: %s\n",
                         rw.message().c_str());
            return false;
        }
        return closed.ok() && tier_closed;
    };

    int64_t next_ext_id = 1;
    if (serve) {
        SamplingConfig sc{};
        sc.temperature = 0.0f;
        sc.seed = 1u;
        ServePrefillHooks hooks{};
        std::vector<ServeEvent> events;
        for (int i = 0; i < opts.max_conc; ++i) {
            ServeRequestSpec sreq;
            sreq.request_id = next_ext_id++;
            sreq.input_ids.assign(64u, 500 + i);
            sreq.max_new_tokens = 16u;
            sreq.sampling = sc;
            sreq.ignore_eos = true;
            events.clear();
            auto ar = serve->admit(sreq, hooks, events);
            if (!ar.ok() || !ar.value().accepted) {
                std::fprintf(stderr, "[multi-turn] MTP warmup admit failed: %s\n",
                             !ar.ok() ? ar.status().message().c_str()
                                      : ar.value().message.c_str());
                (void)cleanup_mode();
                return false;
            }
            for (const auto& ev : events) {
                if (ev.kind == ServeEvent::Kind::Error) {
                    std::fprintf(stderr, "[multi-turn] MTP warmup error: %s\n",
                                 ev.message.c_str());
                    (void)cleanup_mode();
                    return false;
                }
            }
        }
        while (serve->busy()) {
            events.clear();
            serve->step(events);
            for (const auto& ev : events) {
                if (ev.kind == ServeEvent::Kind::Error) {
                    std::fprintf(stderr, "[multi-turn] MTP warmup step error: %s\n",
                                 ev.message.c_str());
                    (void)cleanup_mode();
                    return false;
                }
            }
        }
        if (use_prefix && !sess->evict_hot_prefix_cache().ok()) {
            (void)cleanup_mode();
            return false;
        }
    } else {
        SamplingConfig sc{};
        sc.temperature = 0.0f;
        sc.seed = 1u;
        std::vector<uint64_t> wids;
        wids.reserve(static_cast<std::size_t>(opts.max_conc));
        for (int i = 0; i < opts.max_conc; ++i) {
            std::vector<int32_t> p(64u, 500 + i);
            auto r = sess->submit(p, 16u, sc);
            if (!r.ok()) {
                std::fprintf(stderr, "[multi-turn] warmup submit failed: %s\n",
                             r.status().message().c_str());
                (void)cleanup_mode();
                return false;
            }
            if (!sess->set_ignore_eos(r.value(), true).ok()) {
                (void)cleanup_mode();
                return false;
            }
            wids.push_back(r.value());
        }
        while (sess->has_pending()) {
            auto st = sess->step();
            if (!st.ok()) {
                std::fprintf(stderr, "[multi-turn] warmup step failed: %s\n",
                             st.status().message().c_str());
                (void)cleanup_mode();
                return false;
            }
            if (!sess->synchronize().ok()) {
                (void)cleanup_mode();
                return false;
            }
        }
        for (uint64_t id : wids) {
            if (!sess->retire(id).ok()) {
                (void)cleanup_mode();
                return false;
            }
        }
        if (use_prefix && !sess->evict_hot_prefix_cache().ok()) {
            (void)cleanup_mode();
            return false;
        }
    }

    std::vector<int> session_turn_count(static_cast<std::size_t>(opts.sessions), 0);
    std::vector<TurnRecord> records;
    records.reserve(static_cast<std::size_t>(opts.sessions * opts.turns));

    uint64_t total_gen_tokens = 0u;
    uint64_t total_prompt_tokens = 0u;
    uint64_t total_restored_tokens = 0u;
    int hits_l1 = 0;
    int hits_l2 = 0;
    int hits_l3 = 0;
    int misses = 0;

    const ServeSpecStats spec_before = serve ? serve->spec_stats() : ServeSpecStats{};
    const auto bench_t0 = std::chrono::steady_clock::now();

    for (std::size_t w = 0u; w < waves.size(); ++w) {
        const auto& wave_sids = waves[w];

        if (serve) {
            struct MtpInflight {
                int sid = 0;
                int turn = 0;
                int64_t ext_id = 0;
                uint32_t prompt_len = 0u;
                std::chrono::steady_clock::time_point t_sub;
                bool ttft_seen = false;
                bool done = false;
                double ttft_ms = 0.0;
                double e2e_ms = 0.0;
                uint32_t restored_tokens = 0u;
                uint8_t restore_tier = 0u;
                std::vector<int32_t> generated_ids;
            };
            std::vector<MtpInflight> batch;
            batch.reserve(wave_sids.size());
            const auto wave_t0 = std::chrono::steady_clock::now();
            ServePrefillHooks hooks{};
            std::vector<ServeEvent> events;

            auto handle_events = [&](const std::vector<ServeEvent>& evs) -> bool {
                const auto now = std::chrono::steady_clock::now();
                for (const auto& ev : evs) {
                    if (ev.kind == ServeEvent::Kind::Error) {
                        std::fprintf(stderr, "[multi-turn] wave %zu req %lld error: %s\n",
                                     w, static_cast<long long>(ev.request_id), ev.message.c_str());
                        return false;
                    }
                    for (auto& inf : batch) {
                        if (inf.ext_id != ev.request_id) continue;
                        if (ev.kind == ServeEvent::Kind::Token) {
                            if (!inf.ttft_seen) {
                                inf.ttft_seen = true;
                                inf.ttft_ms = std::chrono::duration<double, std::milli>(
                                    now - inf.t_sub).count();
                            }
                        } else if (ev.kind == ServeEvent::Kind::Done) {
                            if (!inf.ttft_seen) {
                                inf.ttft_seen = true;
                                inf.ttft_ms = std::chrono::duration<double, std::milli>(
                                    now - inf.t_sub).count();
                            }
                            inf.e2e_ms = std::chrono::duration<double, std::milli>(
                                now - inf.t_sub).count();
                            inf.restored_tokens = static_cast<uint32_t>(ev.restored_tokens);
                            inf.restore_tier = ev.restore_tier;
                            inf.generated_ids = ev.generated_ids;
                            inf.done = true;
                        }
                        break;
                    }
                }
                return true;
            };

            for (int sid : wave_sids) {
                const int tidx = session_turn_count[static_cast<std::size_t>(sid)]++;
                if (tidx > 0) {
                    auto& hist = session_histories[static_cast<std::size_t>(sid)];
                    for (int j = 0; j < opts.turn_prompt_tokens; ++j) {
                        const std::size_t idx =
                            (std::size_t(j) + std::size_t(sid) * 17u + std::size_t(tidx) * 31u) %
                            suffix_tokens.size();
                        hist.push_back(suffix_tokens[idx]);
                    }
                }
                const auto& prompt = session_histories[static_cast<std::size_t>(sid)];
                SamplingConfig sc{};
                sc.temperature = 0.0f;
                sc.top_p = 1.0f;
                sc.seed = 1u;

                const int64_t ext_id = next_ext_id++;
                batch.push_back(MtpInflight{
                    sid, tidx, ext_id, static_cast<uint32_t>(prompt.size()),
                    wave_t0, false, false, 0.0, 0.0, 0u, 0u, {}
                });

                ServeRequestSpec sreq;
                sreq.request_id = ext_id;
                sreq.input_ids = prompt;
                sreq.max_new_tokens = static_cast<uint32_t>(opts.turn_gen_tokens);
                sreq.sampling = sc;
                sreq.ignore_eos = true;

                events.clear();
                auto ar = serve->admit(sreq, hooks, events);
                if (!ar.ok() || !ar.value().accepted) {
                    std::fprintf(stderr, "[multi-turn] wave %zu sid %d MTP admit failed: %s\n",
                                 w, sid,
                                 !ar.ok() ? ar.status().message().c_str()
                                          : ar.value().message.c_str());
                    (void)cleanup_mode();
                    return false;
                }
                if (!handle_events(events)) {
                    (void)cleanup_mode();
                    return false;
                }
            }

            while (serve->busy()) {
                events.clear();
                serve->step(events);
                if (!handle_events(events)) {
                    (void)cleanup_mode();
                    return false;
                }
            }

            for (auto& inf : batch) {
                if (!inf.done || (inf.restored_tokens == 0u) != (inf.restore_tier == 0u) ||
                    inf.restore_tier > 3u ||
                    inf.generated_ids.size() != static_cast<std::size_t>(opts.turn_gen_tokens)) {
                    std::fprintf(stderr,
                                 "[multi-turn] wave %zu sid %d MTP incomplete: done=%d gen=%zu "
                                 "restored=%u tier=%u\n",
                                 w, inf.sid, static_cast<int>(inf.done), inf.generated_ids.size(),
                                 inf.restored_tokens, static_cast<unsigned>(inf.restore_tier));
                    (void)cleanup_mode();
                    return false;
                }
                session_histories[static_cast<std::size_t>(inf.sid)].insert(
                    session_histories[static_cast<std::size_t>(inf.sid)].end(),
                    inf.generated_ids.begin(), inf.generated_ids.end());

                if (inf.restore_tier == 1u) ++hits_l1;
                else if (inf.restore_tier == 2u) ++hits_l2;
                else if (inf.restore_tier == 3u) ++hits_l3;
                else ++misses;

                total_gen_tokens += inf.generated_ids.size();
                total_prompt_tokens += inf.prompt_len;
                total_restored_tokens += inf.restored_tokens;

                TurnRecord rec;
                rec.session_id = inf.sid;
                rec.turn_idx = inf.turn;
                rec.prompt_tokens = inf.prompt_len;
                rec.restored_tokens = inf.restored_tokens;
                rec.generated_tokens = static_cast<uint32_t>(inf.generated_ids.size());
                rec.ttft_ms = inf.ttft_ms;
                rec.e2e_ms = inf.e2e_ms;
                rec.interactivity_tps =
                    static_cast<double>(inf.generated_ids.size()) /
                    std::max(1e-6, inf.e2e_ms / 1000.0);
                records.push_back(std::move(rec));
            }
        } else {
            struct Inflight {
                int sid = 0;
                int turn = 0;
                uint64_t req_id = 0u;
                uint32_t prompt_len = 0u;
                std::chrono::steady_clock::time_point t_sub;
                bool ttft_seen = false;
                double ttft_ms = 0.0;
                double e2e_ms = 0.0;
            };
            std::vector<Inflight> batch;
            batch.reserve(wave_sids.size());

            for (int sid : wave_sids) {
                const int tidx = session_turn_count[static_cast<std::size_t>(sid)]++;
                if (tidx > 0) {
                    auto& hist = session_histories[static_cast<std::size_t>(sid)];
                    for (int j = 0; j < opts.turn_prompt_tokens; ++j) {
                        const std::size_t idx =
                            (std::size_t(j) + std::size_t(sid) * 17u + std::size_t(tidx) * 31u) %
                            suffix_tokens.size();
                        hist.push_back(suffix_tokens[idx]);
                    }
                }
                const auto& prompt = session_histories[static_cast<std::size_t>(sid)];
                SamplingConfig sc{};
                sc.temperature = 0.0f;
                sc.top_p = 1.0f;
                sc.seed = 1u;

                const auto t_sub = std::chrono::steady_clock::now();
                auto sub = sess->submit(prompt, static_cast<uint32_t>(opts.turn_gen_tokens), sc);
                if (!sub.ok()) {
                    std::fprintf(stderr, "[multi-turn] wave %zu sid %d submit failed: %s\n",
                                 w, sid, sub.status().message().c_str());
                    (void)cleanup_mode();
                    return false;
                }
                if (!sess->set_ignore_eos(sub.value(), true).ok()) {
                    (void)cleanup_mode();
                    return false;
                }

                batch.push_back(Inflight{
                    sid, tidx, sub.value(), static_cast<uint32_t>(prompt.size()),
                    t_sub, false, 0.0, 0.0
                });
            }

            while (sess->has_pending()) {
                auto st = sess->step();
                if (!st.ok()) {
                    std::fprintf(stderr, "[multi-turn] wave %zu step failed: %s\n",
                                 w, st.status().message().c_str());
                    (void)cleanup_mode();
                    return false;
                }
                if (!sess->synchronize().ok()) {
                    (void)cleanup_mode();
                    return false;
                }
                const auto now = std::chrono::steady_clock::now();

                for (auto& inf : batch) {
                    const RequestView v = sess->request(inf.req_id);
                    if (!v.found) continue;
                    if (!inf.ttft_seen && v.generated_size >= 1u) {
                        inf.ttft_seen = true;
                        inf.ttft_ms =
                            std::chrono::duration<double, std::milli>(now - inf.t_sub).count();
                    }
                    if (inf.e2e_ms == 0.0 && v.state == RequestState::Finished) {
                        inf.e2e_ms =
                            std::chrono::duration<double, std::milli>(now - inf.t_sub).count();
                    }
                }
            }

            const auto wave_end = std::chrono::steady_clock::now();
            for (auto& inf : batch) {
                const RequestView fv = sess->request(inf.req_id);
                if (!fv.found || fv.state != RequestState::Finished || fv.generated == nullptr) {
                    std::fprintf(stderr,
                                 "[multi-turn] wave %zu sid %d did not finish (found=%d state=%d "
                                 "reason=%d err=%s)\n",
                                 w, inf.sid, static_cast<int>(fv.found),
                                 static_cast<int>(fv.state), static_cast<int>(fv.finish_reason),
                                 fv.error_message != nullptr ? fv.error_message : "(none)");
                    (void)cleanup_mode();
                    return false;
                }
                if (!inf.ttft_seen) {
                    inf.ttft_ms =
                        std::chrono::duration<double, std::milli>(wave_end - inf.t_sub).count();
                }
                if (inf.e2e_ms == 0.0) {
                    inf.e2e_ms =
                        std::chrono::duration<double, std::milli>(wave_end - inf.t_sub).count();
                }
                const auto tier = fv.restore_tier;
                if ((fv.restored_tokens == 0u) != (tier == 0u) || tier > 3u ||
                    fv.generated_size != static_cast<std::size_t>(opts.turn_gen_tokens)) {
                    (void)cleanup_mode();
                    return false;
                }
                session_histories[static_cast<std::size_t>(inf.sid)].insert(
                    session_histories[static_cast<std::size_t>(inf.sid)].end(),
                    fv.generated, fv.generated + fv.generated_size);

                if (tier == 1u) ++hits_l1;
                else if (tier == 2u) ++hits_l2;
                else if (tier == 3u) ++hits_l3;
                else ++misses;

                total_gen_tokens += fv.generated_size;
                total_prompt_tokens += inf.prompt_len;
                total_restored_tokens += fv.restored_tokens;

                TurnRecord rec;
                rec.session_id = inf.sid;
                rec.turn_idx = inf.turn;
                rec.prompt_tokens = inf.prompt_len;
                rec.restored_tokens = fv.restored_tokens;
                rec.generated_tokens = static_cast<uint32_t>(fv.generated_size);
                rec.ttft_ms = inf.ttft_ms;
                rec.e2e_ms = inf.e2e_ms;
                rec.interactivity_tps =
                    static_cast<double>(fv.generated_size) / std::max(1e-6, inf.e2e_ms / 1000.0);
                records.push_back(std::move(rec));

                if (!sess->retire(inf.req_id).ok()) {
                    (void)cleanup_mode();
                    return false;
                }
            }
        }

        std::printf("  [%s] wave %zu/%zu: hits=(L1=%d L2=%d L3=%d miss=%d)\n",
                    mode.c_str(), w + 1u, waves.size(), hits_l1, hits_l2, hits_l3, misses);
        std::fflush(stdout);
    }

    const double total_wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - bench_t0).count();
    const ServeSpecStats spec_after = serve ? serve->spec_stats() : ServeSpecStats{};

    std::vector<double> ttfts;
    std::vector<double> interactivities;
    ttfts.reserve(records.size());
    interactivities.reserve(records.size());
    for (const auto& r : records) {
        ttfts.push_back(r.ttft_ms);
        interactivities.push_back(r.interactivity_tps);
    }

    const double total_turns_d = std::max(1.0, static_cast<double>(records.size()));
    const double total_throughput_tps =
        static_cast<double>(total_gen_tokens) / std::max(1e-6, total_wall_s);
    const double p90_interactivity_tps = shelf::bench::compute_percentile(interactivities, 10.0);
    const double p50_ttft_ms = shelf::bench::compute_percentile(ttfts, 50.0);
    const double p90_ttft_ms = shelf::bench::compute_percentile(ttfts, 90.0);

    KvTierStats kt_final{};
    if (shared_tier) {
        const auto stats = shared_tier->stats();
        if (!stats.ok() || stats.value().crc_failures || stats.value().active_leases) {
            (void)cleanup_mode();
            return false;
        }
        kt_final = stats.value();
    }
    const auto pfx_final = sess->prefix_cache_stats();
    if (use_prefix && !sess->evict_hot_prefix_cache().ok()) {
        (void)cleanup_mode();
        return false;
    }
    const auto pool_after = sess->pool_usage();
    if (pool_after.kv_used_pages != 0u || pool_after.sequence_used_slots != 0u ||
        pool_after.gdn_used_slots != 0u) {
        std::fprintf(stderr,
                     "[multi-turn] [%s] resource leak detected: kv_used_pages=%u seq_slots=%u gdn_slots=%u\n",
                     mode.c_str(), pool_after.kv_used_pages, pool_after.sequence_used_slots,
                     pool_after.gdn_used_slots);
        (void)cleanup_mode();
        return false;
    }

    out = MultiTurnModeResult{};
    out.id = mode;
    mode_labels(mode, out.label, out.short_label);
    out.total_wall_s = total_wall_s;
    out.total_turns = static_cast<uint64_t>(records.size());
    out.total_gen_tokens = total_gen_tokens;
    out.total_prompt_tokens = total_prompt_tokens;
    out.total_restored_tokens = total_restored_tokens;
    out.total_throughput_tps = total_throughput_tps;
    out.p90_interactivity_tps = p90_interactivity_tps;
    out.p50_ttft_ms = p50_ttft_ms;
    out.p90_ttft_ms = p90_ttft_ms;
    out.hit_rate_l1_pct = (static_cast<double>(hits_l1) / total_turns_d) * 100.0;
    out.hit_rate_l2_pct = (static_cast<double>(hits_l2) / total_turns_d) * 100.0;
    out.hit_rate_l3_pct = (static_cast<double>(hits_l3) / total_turns_d) * 100.0;
    out.hit_rate_total_pct =
        (static_cast<double>(hits_l1 + hits_l2 + hits_l3) / total_turns_d) * 100.0;
    out.recompute_avoided_pct = total_prompt_tokens > 0u
        ? (static_cast<double>(total_restored_tokens) /
           static_cast<double>(total_prompt_tokens)) * 100.0
        : 0.0;
    out.count_l1 = hits_l1;
    out.count_l2 = hits_l2;
    out.count_l3 = hits_l3;
    out.count_miss = misses;

    out.prefix_stats.hits = pfx_final.hits;
    out.prefix_stats.misses = pfx_final.misses;
    out.prefix_stats.restores = pfx_final.restores;
    out.prefix_stats.tier_offloads = pfx_final.tier_offloads;
    out.prefix_stats.tier_hits = pfx_final.tier_hits;
    out.prefix_stats.tier_restores = pfx_final.tier_restores;
    out.prefix_stats.entries_evicted = pfx_final.entries_evicted;

    out.kv_tier_stats.l2_hits = kt_final.l2_hits;
    out.kv_tier_stats.l3_hits = kt_final.l3_hits;
    out.kv_tier_stats.l2_evictions = kt_final.l2_evictions;
    out.kv_tier_stats.l3_bytes_written = kt_final.l3_bytes_written;
    out.kv_tier_stats.l3_bytes_read = kt_final.l3_bytes_read;
    out.kv_tier_stats.crc_failures = kt_final.crc_failures;
    out.kv_tier_stats.active_leases = kt_final.active_leases;

    if (opts.mtp) {
        out.mtp_rounds = spec_after.rounds - spec_before.rounds;
        out.mtp_lane_rounds = spec_after.lane_rounds - spec_before.lane_rounds;
        out.mtp_proposed_drafts = spec_after.proposed_drafts - spec_before.proposed_drafts;
        out.mtp_accepted_drafts = spec_after.accepted_drafts - spec_before.accepted_drafts;
        out.mtp_accept_rate = out.mtp_proposed_drafts > 0u
            ? static_cast<double>(out.mtp_accepted_drafts) /
                  static_cast<double>(out.mtp_proposed_drafts)
            : 0.0;
        out.mtp_mean_accept = out.mtp_lane_rounds > 0u
            ? static_cast<double>(out.mtp_accepted_drafts) /
                  static_cast<double>(out.mtp_lane_rounds)
            : 0.0;
    }

    if (opts.mtp) {
        std::printf("DONE [%s]: throughput=%.1f tok/s p90_inter=%.1f p50_ttft=%.1fms "
                    "p90_ttft=%.1fms hit=%.1f%% (L1=%.1f L2=%.1f L3=%.1f) "
                    "recompute_avoided=%.1f%% mtp_mean_accept=%.2f mtp_accept_rate=%.2f "
                    "crc=%llu leases=%llu\n",
                    mode.c_str(), total_throughput_tps, p90_interactivity_tps,
                    p50_ttft_ms, p90_ttft_ms, out.hit_rate_total_pct,
                    out.hit_rate_l1_pct, out.hit_rate_l2_pct, out.hit_rate_l3_pct,
                    out.recompute_avoided_pct, out.mtp_mean_accept, out.mtp_accept_rate,
                    static_cast<unsigned long long>(kt_final.crc_failures),
                    static_cast<unsigned long long>(kt_final.active_leases));
    } else {
        std::printf("DONE [%s]: throughput=%.1f tok/s p90_inter=%.1f p50_ttft=%.1fms "
                    "p90_ttft=%.1fms hit=%.1f%% (L1=%.1f L2=%.1f L3=%.1f) "
                    "recompute_avoided=%.1f%% crc=%llu leases=%llu\n",
                    mode.c_str(), total_throughput_tps, p90_interactivity_tps,
                    p50_ttft_ms, p90_ttft_ms, out.hit_rate_total_pct,
                    out.hit_rate_l1_pct, out.hit_rate_l2_pct, out.hit_rate_l3_pct,
                    out.recompute_avoided_pct,
                    static_cast<unsigned long long>(kt_final.crc_failures),
                    static_cast<unsigned long long>(kt_final.active_leases));
    }
    std::fflush(stdout);

    return cleanup_mode();
}

}  // namespace

int run_multi_turn(int argc, char** argv) {
    MultiTurnBenchOptions opts;
    bool help_requested = false;
    std::string err;
    if (!shelf::bench::parse_multi_turn_cli(argc, argv, opts, help_requested, err)) {
        std::fprintf(stderr, "error: %s\n\n%s", err.c_str(),
                     shelf::bench::multi_turn_usage_text().c_str());
        return 2;
    }
    if (help_requested) {
        std::printf("%s", shelf::bench::multi_turn_usage_text().c_str());
        return 0;
    }

    const std::vector<std::string> modes = shelf::bench::expand_multi_turn_modes(opts.mode);
    bool needs_tier = false;
    for (const auto& m : modes) {
        if (m == "l1_l2_ram" || m == "l1_l2_l3_ssd") needs_tier = true;
    }
    if (needs_tier && !KvTierAdapter::is_compiled_in()) {
        std::fprintf(stderr,
                     "error: shelf-bench multi-turn mode '%s' requires SHELF_ENABLE_KV_TIER=ON "
                     "(rebuild with -DSHELF_ENABLE_KV_TIER=ON -DSHELF_KV_TIER_DIR=<path>)\n",
                     opts.mode.c_str());
        return 1;
    }

    std::vector<int32_t> base_tokens;
    if (!shelf::bench::load_token_ids_file(opts.prompt_corpus, base_tokens, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    if (base_tokens.size() < static_cast<std::size_t>(opts.prefix_tokens)) {
        std::fprintf(stderr,
                     "error: --prompt-corpus has %zu tokens, need at least %d\n",
                     base_tokens.size(), opts.prefix_tokens);
        return 2;
    }

    std::vector<int32_t> suffix_tokens;
    if (!opts.suffix_corpus.empty()) {
        if (!shelf::bench::load_token_ids_file(opts.suffix_corpus, suffix_tokens, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 2;
        }
    } else {
        const std::size_t slice_len = std::min<std::size_t>(
            base_tokens.size(),
            static_cast<std::size_t>(std::max<int64_t>(int64_t(opts.turn_prompt_tokens) * 4, 256)));
        suffix_tokens.assign(
            base_tokens.end() - static_cast<std::ptrdiff_t>(slice_len),
            base_tokens.end());
    }

    const hipError_t dev_err = hipSetDevice(opts.device);
    if (dev_err != hipSuccess) {
        std::fprintf(stderr, "error: hipSetDevice(%d) failed: %s\n",
                     opts.device, hipGetErrorString(dev_err));
        return 1;
    }

    shelf::bench::BenchScratchDir scratch;
    if (!scratch.create(opts.l3_dir, err)) {
        std::fprintf(stderr, "error: L3 directory: %s\n", err.c_str());
        return 1;
    }
    opts.l3_dir = scratch.path;

    std::size_t free_bytes = 0u;
    std::size_t total_bytes = 0u;
    const hipError_t mem_err = hipMemGetInfo(&free_bytes, &total_bytes);
    if (mem_err != hipSuccess) {
        std::fprintf(stderr, "error: hipMemGetInfo failed: %s\n",
                     hipGetErrorString(mem_err));
        return 1;
    }
    auto cap_res = shelf::gpu::compute_auto_arena_capacity(free_bytes);
    if (!cap_res.ok()) {
        std::fprintf(stderr, "error: %s\n", cap_res.status().message().c_str());
        return 1;
    }
    const std::size_t arena_bytes = cap_res.value();

    hipStream_t stream = nullptr;
    const hipError_t st_err = hipStreamCreate(&stream);
    if (st_err != hipSuccess) {
        std::fprintf(stderr, "error: hipStreamCreate failed: %s\n",
                     hipGetErrorString(st_err));
        return 1;
    }
    std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&hipStreamDestroy)>
        stream_owner(stream, hipStreamDestroy);

    auto arena_res = shelf::gpu::GpuArena::create(opts.device, arena_bytes);
    if (!arena_res.ok()) {
        std::fprintf(stderr, "error: GpuArena::create failed: %s\n",
                     arena_res.status().message().c_str());
        return 1;
    }
    auto arena = std::make_unique<shelf::gpu::GpuArena>(arena_res.release());

    auto model_res = shelf::models::LoadedModel::load(
        opts.model_dir, *arena, stream, false, opts.mtp);
    if (!model_res.ok()) {
        std::fprintf(stderr, "error: LoadedModel::load failed: %s\n",
                     model_res.status().message().c_str());
        (void)arena->shutdown();
        return 1;
    }
    auto loaded_model = std::make_unique<shelf::models::LoadedModel>(model_res.release());
    if (hipStreamSynchronize(stream) != hipSuccess) {
        std::fprintf(stderr, "error: model weight sync failed\n");
        loaded_model.reset();
        (void)arena->shutdown();
        return 1;
    }
    const std::size_t weight_mark = arena->used();
    const auto cleanup_gpu = [&]() {
        loaded_model.reset();
        return arena->shutdown();
    };

    const auto model_info = shelf::models::make_model_info(*loaded_model);
    const auto invalid_token = [&](int32_t id) {
        return id < 0 || static_cast<uint64_t>(id) >= model_info.vocab_size;
    };
    if (std::any_of(base_tokens.begin(), base_tokens.end(), invalid_token) ||
        std::any_of(suffix_tokens.begin(), suffix_tokens.end(), invalid_token) ||
        (1200ull + uint64_t(opts.sessions - 1) * 97u + 15u * 13u >= model_info.vocab_size ||
         500ull + uint64_t(opts.max_conc - 1) >= model_info.vocab_size)) {
        std::fprintf(stderr, "error: benchmark token ID exceeds model vocabulary\n");
        cleanup_gpu();
        return 2;
    }
    const std::size_t kv_page_bytes = shelf::state::PagedKVPool::page_bytes(
        kPageTokens,
        static_cast<uint32_t>(model_info.attention_layers),
        static_cast<uint32_t>(model_info.num_key_value_heads),
        static_cast<uint32_t>(model_info.attention_head_dim),
        opts.kv_dtype,
        opts.rotg4_format);
    if (kv_page_bytes == 0u) {
        std::fprintf(stderr, "error: invalid KV page geometry for dtype '%s'\n",
                     opts.kv_cache_dtype.c_str());
        cleanup_gpu();
        return 1;
    }

    const auto waves = shelf::bench::build_multi_turn_wave_schedule(
        opts.sessions, opts.turns, opts.max_conc);

    MultiTurnBenchReport report;
    report.model_dir = opts.model_dir;
    report.kv_dtype = opts.kv_cache_dtype;
    report.prefix_cache_policy = opts.prefix_cache_policy_name;
    report.io_backend = shelf::bench::probe_io_uring_backend();
    report.mtp_enabled = opts.mtp;

    uint64_t per_session_state_bytes = 0u;
    uint32_t resolved_mtp_drafts = opts.mtp_drafts;
    report.modes.reserve(modes.size());
    for (const auto& mode : modes) {
        MultiTurnModeResult mres;
        if (!run_single_mode(opts, mode, base_tokens, suffix_tokens, waves,
                             *loaded_model, *arena, stream, weight_mark,
                             kv_page_bytes, report.io_backend == "o_direct_sync",
                             per_session_state_bytes, resolved_mtp_drafts, mres)) {
            cleanup_gpu();
            return 1;
        }
        report.modes.push_back(std::move(mres));
    }
    report.mtp_drafts = opts.mtp ? resolved_mtp_drafts : 0u;

    if (!cleanup_gpu().ok()) return 1;

    const uint64_t pages_per_session =
        static_cast<uint64_t>((opts.prefix_tokens + static_cast<int>(kPageTokens) - 1) /
                              static_cast<int>(kPageTokens));
    const uint64_t per_session_kv_bytes = pages_per_session * static_cast<uint64_t>(kv_page_bytes);
    const uint64_t per_session_total_bytes = per_session_kv_bytes + per_session_state_bytes;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double working_set_gib =
        (static_cast<double>(per_session_total_bytes) * static_cast<double>(opts.sessions)) / kGiB;
    const double vram_kv_budget_gib =
        (static_cast<double>(per_session_total_bytes) * static_cast<double>(opts.l1_checkpoints)) /
        kGiB;
    const double overflow_ratio = vram_kv_budget_gib > 0.0
        ? (working_set_gib / vram_kv_budget_gib)
        : 0.0;

    report.workload.sessions = opts.sessions;
    report.workload.turns_per_session = opts.turns;
    report.workload.think_time_s = 0.0;
    report.workload.prefix_tokens = opts.prefix_tokens;
    report.workload.turn_prompt_tokens = opts.turn_prompt_tokens;
    report.workload.turn_gen_tokens = opts.turn_gen_tokens;
    report.workload.max_conc = opts.max_conc;
    report.workload.l1_checkpoints = opts.l1_checkpoints;
    report.workload.l2_mib = opts.l2_mib;
    report.workload.l3_mib = opts.l3_mib;
    report.workload.kv_page_bytes = kv_page_bytes;
    report.workload.gdn_state_bytes = per_session_state_bytes;
    report.workload.working_set_gib = working_set_gib;
    report.workload.vram_kv_budget_gib = vram_kv_budget_gib;
    report.workload.overflow_ratio = overflow_ratio;

    if (!scratch.clean(err)) {
        std::fprintf(stderr, "error: L3 cleanup: %s\n", err.c_str());
        return 1;
    }
    const std::string json_text = shelf::bench::serialize_multi_turn_report_json(report);
    if (!shelf::bench::write_text_file_atomic(opts.out_path, json_text, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::printf("SAVED: %s\n", opts.out_path.c_str());
    return 0;
}
