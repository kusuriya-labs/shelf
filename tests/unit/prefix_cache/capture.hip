#include "fixture.h"

namespace prefix_cache_test {

void test_packed_rank_capture(Env& env) {
    namespace rt = shelf::runtime;
    struct Mirrors final : rt::TpBatchHook {
        PagedSequenceState* peer = nullptr;
        uint32_t on_prefix_rank_count() override { return 2; }
        PagedSequenceState* on_prefix_rank_sequence(const PagedSequenceState&, uint32_t) override {
            return peer;
        }
        shelf::Status on_sequence_created(const PagedSequenceState&) override { return shelf::Status::make_ok(); }
        shelf::Status on_sequence_released(const PagedSequenceState&) override { return shelf::Status::make_ok(); }
        shelf::Result<rt::BatchExecutionOutput> on_execute(const rt::ScheduledBatch& b) override {
            return on_execute(b, nullptr);
        }
        shelf::Result<rt::BatchExecutionOutput> on_execute(const rt::ScheduledBatch&,
                                                           const rt::ExecuteBatchOptions*) override {
            return shelf::Status::unsupported("no executor", __FILE__, __LINE__);
        }
    } hook;
    PrefixCacheConfig config;
    config.checkpoints = 1;
    config.capture_slots = 1;
    config.min_prefix_tokens = 4;
    PrefixStateBindings bindings{};
    bindings.kv = env.kv_bf16;
    bindings.gdn = env.gdn;
    hipStream_t other = nullptr;
    if (hipStreamCreate(&other) != hipSuccess) { check(false, "rank stream"); return; }
    rt::PrefixCacheRankContext rank{env.kv_fp8, env.gdn, env.arena, other, 0};
    const char* old = std::getenv("SHELF_GDN_PREFIX_STATE_DTYPE");
    const std::optional<std::string> previous = old ? std::optional<std::string>(old) : std::nullopt;
    setenv("SHELF_GDN_PREFIX_STATE_DTYPE", "invalid", 1);
    check(!PrefixCache::create(*env.arena, bindings, config, {rank}).ok(), "reject invalid GDN dtype");
    setenv("SHELF_GDN_PREFIX_STATE_DTYPE", "", 1);
    {
        auto single = PrefixCache::create(*env.arena, bindings, config);
        auto empty_env = PrefixCache::create(*env.arena, bindings, config, {rank});
        check(single.ok() && empty_env.ok() &&
              empty_env.value().reserved_bytes() == 2u * single.value().reserved_bytes(),
              "checkpoint includes state from both ranks");
        check(empty_env.ok() && empty_env.value().shutdown().ok(), "empty GDN dtype defaults to fp32");
    }
    setenv("SHELF_GDN_PREFIX_STATE_DTYPE", "int8", 1);
    auto cache = PrefixCache::create(*env.arena, bindings, config, {rank});
    if (previous) setenv("SHELF_GDN_PREFIX_STATE_DTYPE", previous->c_str(), 1);
    else unsetenv("SHELF_GDN_PREFIX_STATE_DTYPE");
    hipStream_t alt_stream = nullptr;
    if (hipStreamCreate(&alt_stream) != hipSuccess) {
        if (cache.ok()) (void)cache.value().shutdown();
        (void)hipStreamDestroy(other);
        check(false, "alt stream");
        return;
    }
    auto src = make_seq(env, *env.kv_bf16), mirror = make_seq(env, *env.kv_fp8);
    auto dst = make_seq(env, *env.kv_bf16), mirror_dst = make_seq(env, *env.kv_fp8);
    auto dst2 = make_seq(env, *env.kv_bf16), mirror_dst2 = make_seq(env, *env.kv_fp8);
    bool ok = cache.ok() && src && mirror && dst && mirror_dst && dst2 && mirror_dst2;
    const auto view = env.gdn->device_view();
    const auto n = view.recurrent_slot_stride;
    auto data = [&](uint32_t slot) { return view.recurrent_base + n * slot; };
    std::vector<float> a(n, 1.5f), b(n, -3.5f), result(n);
    const auto tokens = make_tokens(16, 9900);
    if (ok) {
        hook.peer = &*mirror;
        ok = cache.value().set_tp_hook(&hook).ok() &&
             append_tokens(*src, 16, env.stream) && append_tokens(*mirror, 16, env.stream) &&
             hipStreamSynchronize(env.stream) == hipSuccess &&
             hipMemcpy(data(src->slot), a.data(), n * 4, hipMemcpyHostToDevice) == hipSuccess &&
             hipMemcpy(data(mirror->slot), b.data(), n * 4, hipMemcpyHostToDevice) == hipSuccess;
    }
    if (ok) {
        auto capture = cache.value().begin_capture(*src, env.stream);
        ok = capture.ok() && cache.value().save_output_tail(capture.value(), *src, tokens, 16, env.stream).ok();
        hook.peer = &*mirror_dst;
        const auto hit = cache.value().lookup(tokens);
        ok = ok && hit.hit() && cache.value().restore(hit.entry_id, *dst, alt_stream).ok() &&
             hipStreamSynchronize(alt_stream) == hipSuccess && hipStreamSynchronize(other) == hipSuccess &&
             dst->position == 16 && mirror_dst->position == 16 &&
             hipMemcpy(result.data(), data(dst->slot), n * 4, hipMemcpyDeviceToHost) == hipSuccess && result == a &&
             hipMemcpy(result.data(), data(mirror_dst->slot), n * 4, hipMemcpyDeviceToHost) == hipSuccess && result == b;
        hook.peer = &*mirror_dst2;
        ok = ok && cache.value().restore(hit.entry_id, *dst2, env.stream).ok() &&
             hipStreamSynchronize(env.stream) == hipSuccess && hipStreamSynchronize(other) == hipSuccess &&
             dst2->position == 16 && mirror_dst2->position == 16 &&
             hipMemcpy(result.data(), data(dst2->slot), n * 4, hipMemcpyDeviceToHost) == hipSuccess && result == a &&
             hipMemcpy(result.data(), data(mirror_dst2->slot), n * 4, hipMemcpyDeviceToHost) == hipSuccess && result == b;
    }
    check(ok, "packed capture and restore keep distinct rank shards");
    free_seq(dst2, env.stream);
    free_seq(mirror_dst2, env.stream);
    free_seq(dst, env.stream);
    free_seq(mirror_dst, env.stream);
    free_seq(src, env.stream);
    free_seq(mirror, env.stream);
    if (cache.ok()) check(cache.value().shutdown().ok(), "packed rank cache shutdown");
    check(hipStreamDestroy(alt_stream) == hipSuccess, "packed rank alt stream shutdown");
    check(hipStreamDestroy(other) == hipSuccess, "packed rank stream shutdown");
}

void test_capture(Env& env) {
    PrefixCacheConfig config;
    config.checkpoints = 2;
    config.capture_slots = 2;
    config.min_prefix_tokens = 4;
    auto cache_opt = make_cache(env, *env.kv_bf16, config);
    check(cache_opt.has_value(), "capture cache create");
    if (!cache_opt.has_value()) return;
    PrefixCache& cache = *cache_opt;

    auto seq = make_seq(env, *env.kv_bf16);
    check(seq.has_value(), "capture seq");
    if (!seq.has_value()) return;

    const auto capture = cache.begin_capture(*seq);
    check(capture.ok() && capture.value() != shelf::runtime::kInvalidCapture,
          "capture begin");
    if (!capture.ok()) return;
    const shelf::runtime::CaptureId capture_id = capture.value();

    const struct {
        uint32_t delta;
        uint32_t state_tag;
    } steps[] = {
        {4, 11},
        {4, 12},
        {4, 13},
        {4, 14},
    };
    for (const auto& step : steps) {
        if (!append_tokens(*seq, step.delta, env.stream)) {
            check(false, "capture append");
            return;
        }
        if (!seed_state(*env.gdn, seq->slot, step.state_tag, env.stream)) {
            check(false, "capture seed state");
            return;
        }
        const shelf::Status st = cache.capture_boundary(capture_id, *seq, env.stream);
        if (!st.ok()) {
            check(false, "capture boundary");
            return;
        }
    }
    check(seq->position == 16, "capture position advance");

    const std::vector<uint32_t> tokens = make_tokens(16, 8000);
    check(seed_kv(*env.kv_bf16, *seq, 50, env.stream), "capture seed kv");
    check(cache.save_output_tail(capture_id, *seq, tokens, 16, env.stream).ok(),
          "capture save output tail");
    const PrefixCacheStats stats = cache.stats();
    check(stats.output_tail_saves == 1, "capture save counted");
    check(stats.captures_active == 0, "capture slot consumed by save");

    const PrefixHit hit = cache.lookup(tokens);
    check(hit.hit() && hit.state_position == 16, "capture lookup");

    auto dst = make_seq(env, *env.kv_bf16);
    check(dst.has_value(), "capture dst");
    if (!dst.has_value()) return;
    check(cache.restore(hit.entry_id, *dst, env.stream).ok(), "capture restore");
    if (hipStreamSynchronize(env.stream) != hipSuccess) {
        check(false, "capture restore sync");
        return;
    }
    check(dst->position == 16, "capture restore position");
    check(verify_state(*env.gdn, dst->slot, 14, env.stream),
          "capture rolling keeps latest boundary");
    check(verify_kv(*env.kv_bf16, *dst, 50, env.stream), "capture restore kv bytes");
    free_seq(dst, env.stream);

    const shelf::Status stale_st = cache.cancel_capture(capture_id);
    check(stale_st.code() == shelf::Status::Code::invalid_argument,
          "capture cancel after save rejected");

    const auto capture_h1 = cache.begin_capture(*seq);
    const auto capture_h2 = cache.begin_capture(*seq);
    check(capture_h1.ok() && capture_h2.ok(), "capture concurrent begins");
    const auto capture_h3 = cache.begin_capture(*seq);
    check(!capture_h3.ok(), "capture budget exhausted");
    check(cache.stats().captures_active == 2, "capture active gauge");
    if (capture_h1.ok()) {
        check(cache.cancel_capture(capture_h1.value()).ok(), "capture cancel one");
    }
    const auto capture_h4 = cache.begin_capture(*seq);
    check(capture_h4.ok(), "capture begin after cancel");
    if (capture_h1.ok()) {
        const shelf::Status again_st = cache.cancel_capture(capture_h1.value());
        check(again_st.code() == shelf::Status::Code::invalid_argument,
              "capture cancel stale rejected");
    }
    if (capture_h2.ok()) {
        check(cache.cancel_capture(capture_h2.value()).ok(), "capture cancel h2");
    }
    if (capture_h4.ok()) {
        check(cache.cancel_capture(capture_h4.value()).ok(), "capture cancel h4");
    }
    check(cache.stats().captures_active == 0, "capture active after cancels");

    auto seq_floor = make_seq(env, *env.kv_bf16);
    check(seq_floor.has_value(), "capture floor seq");
    if (!seq_floor.has_value()) return;
    check(append_tokens(*seq_floor, 16, env.stream), "capture floor append");
    const auto capture_floor = cache.acquire_prefill_capture(*seq_floor);
    check(capture_floor.ok(), "capture floor begin");
    if (!capture_floor.ok()) return;
    check(seed_state(*env.gdn, seq_floor->slot, 21, env.stream),
          "capture floor seed state");
    check(cache.capture_boundary(capture_floor.value(), *seq_floor, env.stream).ok(),
          "capture floor boundary");
    check(append_tokens(*seq_floor, 2, env.stream), "advance beyond captured page");
    const std::vector<uint32_t> tokens_floor = make_tokens(18, 9000);
    check(seed_kv(*env.kv_bf16, *seq_floor, 51, env.stream), "capture floor seed kv");
    check(cache.save_output_tail(
              capture_floor.value(), *seq_floor, tokens_floor, 18, env.stream).ok(),
          "capture floor save unaligned position");

    const PrefixHit hit_floor = cache.lookup(tokens_floor);
    check(hit_floor.hit() && hit_floor.state_position == 16,
          "capture floor position aligned down");

    auto dst_floor = make_seq(env, *env.kv_bf16);
    check(dst_floor.has_value(), "capture floor dst");
    if (!dst_floor.has_value()) return;
    check(cache.restore(hit_floor.entry_id, *dst_floor, env.stream).ok(),
          "capture floor restore");
    if (hipStreamSynchronize(env.stream) != hipSuccess) {
        check(false, "capture floor sync");
        return;
    }
    check(dst_floor->position == 16, "capture floor restore position");
    check(verify_state(*env.gdn, dst_floor->slot, 21, env.stream),
          "capture floor state bytes");
    check(verify_kv(*env.kv_bf16, *dst_floor, 51, env.stream),
          "capture floor kv bytes");
    free_seq(dst_floor, env.stream);

    const shelf::Status bad_input = cache.save_input_boundary(
        *seq, tokens_floor, 17, env.stream);
    check(bad_input.code() == shelf::Status::Code::invalid_argument,
          "save position mismatch rejected");

    const auto capture_bad = cache.begin_capture(*seq_floor);
    check(capture_bad.ok(), "capture bad handle begin");
    if (capture_bad.ok()) {
        check(!cache.capture_boundary(capture_bad.value(), *seq_floor, env.stream).ok(),
              "reject late capture after passing page boundary");
        const shelf::Status bad_tail = cache.save_output_tail(
            capture_bad.value(), *seq_floor, tokens_floor, 17, env.stream);
        check(bad_tail.code() == shelf::Status::Code::invalid_argument,
              "output tail position mismatch rejected");
        check(cache.cancel_capture(capture_bad.value()).ok(),
              "capture cancel after rejected save");
    }

    PrefixCacheConfig strict_config;
    strict_config.checkpoints = 1;
    strict_config.capture_slots = 1;
    strict_config.min_prefix_tokens = 64;
    auto strict_cache_opt = make_cache(env, *env.kv_bf16, strict_config);
    check(strict_cache_opt.has_value(), "capture strict cache create");
    if (!strict_cache_opt.has_value()) return;
    PrefixCache& strict_cache = *strict_cache_opt;

    auto seq_short = make_seq(env, *env.kv_bf16);
    check(seq_short.has_value(), "capture short seq");
    if (!seq_short.has_value()) return;
    check(append_tokens(*seq_short, 16, env.stream), "capture short append");
    const std::vector<uint32_t> tokens_short = make_tokens(16, 15000);
    check(seed_kv(*env.kv_bf16, *seq_short, 60, env.stream), "capture short seed kv");
    check(seed_state(*env.gdn, seq_short->slot, 60, env.stream),
          "capture short seed state");
    check(strict_cache.save_input_boundary(*seq_short, tokens_short, 16, env.stream).ok(),
          "capture short save skipped softly");
    const PrefixCacheStats strict_stats = strict_cache.stats();
    check(strict_stats.skipped_too_short == 1, "capture short skip counted");
    check(strict_stats.saves == 0 && strict_stats.entries == 0,
          "capture short stored nothing");
    check(!strict_cache.lookup(tokens_short).hit(), "capture short miss");

    free_seq(seq_short, env.stream);
    free_seq(seq_floor, env.stream);
    free_seq(seq, env.stream);
}

void test_captured_boundary(Env& env) {
    PrefixCacheConfig config;
    config.checkpoints = 4;
    config.capture_slots = 2;
    config.min_prefix_tokens = 8;
    auto cache_opt = make_cache(env, *env.kv_bf16, config);
    check(cache_opt.has_value(), "captured boundary cache create");
    if (!cache_opt.has_value()) return;
    PrefixCache& cache = *cache_opt;
    check(cache.capture_slots() == 2u, "capture_slots reports configured count");

    auto seq = make_seq(env, *env.kv_bf16);
    check(seq.has_value(), "captured boundary seq");
    if (!seq.has_value()) return;

    check(append_tokens(*seq, 12, env.stream), "captured boundary append");
    const std::vector<uint32_t> tokens = make_tokens(12, 17000);
    check(seed_kv(*env.kv_bf16, *seq, 71, env.stream), "captured boundary seed kv");
    check(seed_state(*env.gdn, seq->slot, 33, env.stream),
          "captured boundary seed state mid-prefill");

    auto cap_res = cache.acquire_prefill_capture(*seq);
    check(cap_res.ok(), "acquire_prefill_capture succeeds");
    if (!cap_res.ok()) {
        free_seq(seq, env.stream);
        return;
    }
    const auto cap_id = cap_res.value();
    auto slot_res = cache.capture_slot_for(cap_id, *seq);
    check(slot_res.ok(), "capture_slot_for resolves slot");
    if (!slot_res.ok()) {
        (void)cache.cancel_capture(cap_id);
        free_seq(seq, env.stream);
        return;
    }

    shelf::state::GdnStatePool* cap_gdn = nullptr;
    shelf::state::QsaKeyStatePool* cap_qsa = nullptr;
    shelf::state::PleConvStatePool* cap_ple = nullptr;
    check(cache.capture_pools(0, cap_gdn, cap_qsa, cap_ple).ok() && cap_gdn != nullptr,
          "capture_pools exposes gdn capture pool");
    check(cap_gdn->copy_slot_from(slot_res.value(), *env.gdn, seq->slot, env.stream).ok(),
          "copy state snapshot to capture slot");
    check(seed_state(*env.gdn, seq->slot, 99, env.stream),
          "advance active state past tail boundary");

    check(cache.save_captured_boundary(cap_id, *seq, tokens, 8u, env.stream).ok(),
          "save_captured_boundary saves tail checkpoint");
    check(cache.stats().input_boundary_saves == 1u && cache.stats().captures_active == 1u,
          "save_captured_boundary counts input save and retains active capture");

    const PrefixHit hit = cache.lookup(tokens);
    check(hit.hit() && hit.state_position == 8u,
          "captured boundary lookup hits aligned tail");

    auto dst = make_seq(env, *env.kv_bf16);
    check(dst.has_value(), "captured boundary dst");
    if (dst.has_value()) {
        check(cache.restore(hit.entry_id, *dst, env.stream).ok(),
              "captured boundary restore");
        check(hipStreamSynchronize(env.stream) == hipSuccess,
              "captured boundary sync");
        check(dst->position == 8u, "captured boundary restored position");
        check(verify_state(*env.gdn, dst->slot, 33, env.stream),
              "captured boundary restored exact pre-tail gdn state");
        check(verify_kv(*env.kv_bf16, *dst, 71, env.stream),
              "captured boundary restored kv pages");
        free_seq(dst, env.stream);
    }

    check(cache.cancel_capture(cap_id).ok() && cache.stats().captures_active == 0u,
          "captured boundary cancel frees capture slot");
    free_seq(seq, env.stream);
}

}
