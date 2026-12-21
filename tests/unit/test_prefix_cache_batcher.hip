#include "support/model_executor.h"
#include <shelf/core/gpu/cleanup.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

#include "support/qwen35_tp_fixture.h"

namespace fs = std::filesystem;
using namespace shelf;

using ::shelf::runtime::Executor;
using ::shelf::runtime::ExecutorConfig;
using shelf::state::GdnStatePool;
using shelf::state::GdnStatePoolLayout;
using shelf::kernel::KVCacheDType;
using shelf::state::PagedKVPool;
using shelf::qwen35::Qwen35LoadOptions;
using shelf::qwen35::Qwen35Model;
using shelf::qwen35::Qwen35TextConfig;
using shelf::state::SequenceSlotPool;
using shelf_test::create_model_executor;
using ::shelf::runtime::executor_shutdown;
using shelf::runtime::ContinuousBatcher;
using shelf::runtime::ContinuousBatcherConfig;
using shelf::runtime::PrefixCache;
using shelf::runtime::PrefixCacheConfig;
using shelf::runtime::PrefixCacheStats;
using shelf::runtime::RuntimeRequest;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static uint32_t count_attention_layers(const Qwen35TextConfig& tc) {
    uint32_t n = 0;
    for (int lt : tc.layer_types) {
        if (lt == 1) ++n;
    }
    return n;
}

struct RunOutcome {
    bool ok = false;
    std::string error;
    std::vector<int32_t> tokens;
    uint32_t restored = 0;
    uint32_t steps = 0;
};

static void run_request(ContinuousBatcher& batcher,
                        const std::vector<int32_t>& prompt,
                        uint32_t max_new_tokens,
                        RunOutcome& out) {
    out = RunOutcome{};
    auto id_result = batcher.submit(prompt, max_new_tokens);
    if (!id_result.ok()) {
        out.error = "submit: " + id_result.status().message();
        return;
    }
    const uint64_t id = id_result.value();
    uint32_t guard = 0;
    while (batcher.has_pending()) {
        auto step = batcher.step();
        if (!step.ok()) {
            out.error = "step: " + step.status().message();
            return;
        }
        if (!step.value().executed) {
            out.error = "step did not execute while requests pending";
            return;
        }
        if (++guard > 4096u) {
            out.error = "step guard exceeded";
            return;
        }
    }
    const RuntimeRequest* request = batcher.request(id);
    if (request == nullptr) {
        out.error = "finished request not found";
        return;
    }
    out.tokens = request->generated;
    out.restored = request->restored_tokens;
    out.steps = guard;
    out.ok = true;
}

static void print_tokens(const char* tag, const std::vector<int32_t>& tokens) {
    std::printf("%s:", tag);
    for (int32_t token : tokens) std::printf(" %d", token);
    std::printf("\n");
}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count < 1) {
        std::printf("SKIP: prefix cache batcher test requires 1 GPU\n");
        return 77;
    }

    std::error_code ec;
    const fs::path dir =
        fs::temp_directory_path(ec) / ("qwen35_prefix_batcher_" + std::to_string(::getpid()));
    fs::remove_all(dir, ec);
    const Status fixture = tp_fixture::build_fixture(dir);
    if (!fixture.ok()) {
        std::printf("FAIL fixture: %s\n", fixture.message().c_str());
        fs::remove_all(dir, ec);
        return 1;
    }

    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL hipSetDevice\n");
        fs::remove_all(dir, ec);
        return 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL hipStreamCreate\n");
        fs::remove_all(dir, ec);
        return 1;
    }

    const uint32_t page_tokens = 16;
    const uint32_t max_seq_len = 2560;
    const uint32_t max_batch_rows = 2560;
    const uint32_t max_scheduled_requests = 4;

    auto arena_result = gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("FAIL arena: %s\n", arena_result.status().message().c_str());
        fs::remove_all(dir, ec);
        return 1;
    }
    gpu::GpuArena arena = arena_result.release();

    Qwen35LoadOptions load_options;
    auto model_result = Qwen35Model::load_from_safetensors(dir.string(), arena, stream, load_options);
    if (!model_result.ok()) {
        std::printf("FAIL model load: %s\n", model_result.status().message().c_str());
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return 1;
    }
    Qwen35Model model = model_result.release();

    const uint32_t max_blocks =
        ceil_div_u32(max_seq_len + 1u, page_tokens) + 1u;
    const uint32_t kv_pages =
        (ceil_div_u32(max_seq_len + 1u, page_tokens) + 1u) * 4u;

    auto seq_result =
        SequenceSlotPool::create(arena, max_scheduled_requests, max_blocks);
    if (!seq_result.ok()) {
        std::printf("FAIL sequence pool: %s\n", seq_result.status().message().c_str());
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return 1;
    }
    SequenceSlotPool seq_pool = seq_result.release();

    auto gdn_layout = qwen35::make_qwen35_gdn_state_layout(model.text_config());
    auto gdn_result =
        GdnStatePool::create(arena, max_scheduled_requests, gdn_layout);
    if (!gdn_result.ok()) {
        std::printf("FAIL gdn pool: %s\n", gdn_result.status().message().c_str());
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return 1;
    }
    GdnStatePool gdn_pool = gdn_result.release();

    auto kv_result = PagedKVPool::create(
        arena, kv_pages, page_tokens, count_attention_layers(model.text_config()),
        static_cast<uint32_t>(model.text_config().num_key_value_heads),
        static_cast<uint32_t>(model.text_config().attention_head_dim),
        KVCacheDType::BF16);
    if (!kv_result.ok()) {
        std::printf("FAIL kv pool: %s\n", kv_result.status().message().c_str());
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return 1;
    }
    PagedKVPool kv_pool = kv_result.release();

    ExecutorConfig exec_config;
    exec_config.max_batch_rows = max_batch_rows;
    exec_config.max_scheduled_requests = max_scheduled_requests;
    auto exec_result =
        create_model_executor(model, seq_pool, gdn_pool, kv_pool, arena, exec_config);
    if (!exec_result.ok()) {
        std::printf("FAIL executor: %s\n", exec_result.status().message().c_str());
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return 1;
    }
    Executor executor = exec_result.release();

    ContinuousBatcherConfig batcher_config;
    batcher_config.max_num_batched_tokens = max_batch_rows;
    batcher_config.max_scheduled_requests = max_scheduled_requests;
    batcher_config.max_seq_len = max_seq_len;
    batcher_config.page_tokens = page_tokens;
    batcher_config.eos_token_ids = model.text_config().stop_tokens;

    PrefixCacheConfig prefix_config;
    prefix_config.capture_slots = max_scheduled_requests;
    auto bindings = shelf::runtime::make_prefix_state_bindings(executor);
    check(bindings.ok(), "prefix state bindings");
    if (!bindings.ok()) {
        executor_shutdown(executor);
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return g_fail == 0 ? 0 : 1;
    }
    auto cache_result = PrefixCache::create(arena, bindings.value(), prefix_config);
    check(cache_result.ok(), "prefix cache create");
    if (!cache_result.ok()) {
        std::printf("cache create: %s\n", cache_result.status().message().c_str());
        executor_shutdown(executor);
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return g_fail == 0 ? 0 : 1;
    }
    PrefixCache cache = cache_result.release();

    ContinuousBatcher batcher(executor, seq_pool, gdn_pool, kv_pool, batcher_config,
                              stream);
    batcher.set_prefix_cache(&cache);

    std::vector<int32_t> prompt100;
    prompt100.reserve(100);
    for (int i = 0; i < 100; ++i) {
        prompt100.push_back(static_cast<int32_t>((i * 37 + 11) % 128));
    }
    std::vector<int32_t> prompt112 = prompt100;
    prompt112.reserve(112);
    for (int i = 0; i < 12; ++i) {
        prompt112.push_back(static_cast<int32_t>(((100 + i) * 53) % 128));
    }

    RunOutcome first;
    run_request(batcher, prompt100, 8, first);
    check(first.ok, "first run: " + first.error);
    const PrefixCacheStats stats_first = cache.stats();
    check(stats_first.lookups == 1, "first run performs one lookup");
    check(stats_first.misses == 1 && stats_first.hits == 0, "first run is a miss");
    check(stats_first.restores == 0, "first run does not restore");
    check(first.restored == 0, "first run restored_tokens is zero");
    check(stats_first.captures_active == 0, "first run leaves no active capture");

    RunOutcome second;
    run_request(batcher, prompt100, 8, second);
    check(second.ok, "second run: " + second.error);
    const PrefixCacheStats stats_second = cache.stats();
    check(stats_second.hits == 1, "second run hits the cache");
    check(stats_second.restores == 1, "second run restores once");
    check(second.restored == 96, "second run restored_tokens is 96");
    check(!first.tokens.empty() && second.tokens == first.tokens,
          "second run regenerates the same tokens");
    check(stats_second.captures_active == 0, "second run leaves no active capture");
    print_tokens("first", first.tokens);
    print_tokens("second", second.tokens);

    RunOutcome extension;
    run_request(batcher, prompt112, 8, extension);
    check(extension.ok, "extension run: " + extension.error);
    const PrefixCacheStats stats_extension = cache.stats();
    check(stats_extension.hits == 2, "extension run hits the cache");
    check(stats_extension.restores == 2, "extension run restores once more");
    check(extension.restored == 96, "extension run restored_tokens is 96");
    check(stats_extension.captures_active == 0, "extension run leaves no active capture");
    print_tokens("extension", extension.tokens);

    batcher.set_prefix_cache(nullptr);

    RunOutcome disabled_same;
    run_request(batcher, prompt100, 8, disabled_same);
    check(disabled_same.ok, "disabled run: " + disabled_same.error);
    check(disabled_same.restored == 0, "disabled run restores nothing");
    check(!first.tokens.empty() && disabled_same.tokens == first.tokens,
          "disabled run regenerates the same tokens");

    RunOutcome disabled_extension;
    run_request(batcher, prompt112, 8, disabled_extension);
    check(disabled_extension.ok, "disabled extension run: " + disabled_extension.error);
    check(disabled_extension.restored == 0, "disabled extension run restores nothing");
    check(!extension.tokens.empty() &&
              disabled_extension.tokens == extension.tokens,
          "disabled extension run regenerates the same tokens");
    print_tokens("disabled extension", disabled_extension.tokens);

    const PrefixCacheStats stats_final = cache.stats();
    check(stats_final.lookups == 3, "detached batcher performs no further lookups");
    check(stats_final.captures_active == 0, "no capture leaks after all runs");

    batcher.set_prefix_cache(&cache);
    std::vector<int32_t> seed(97, 17);
    RunOutcome seeded;
    run_request(batcher, seed, 1, seeded);
    check(seeded.ok && seeded.restored == 0, "共有する接頭辞を登録する");
    auto branch = seed;
    branch.resize(96);
    branch.resize(117, 3);
    RunOutcome cold, repeated, promoted;
    run_request(batcher, branch, 1, cold);
    run_request(batcher, branch, 1, repeated);
    run_request(batcher, branch, 1, promoted);
    check(cold.ok && cold.restored == 96 && cold.steps == 1,
          "初見の枝も共有接頭辞から一度の prefill で完了し末尾境界を保存する");
    check(repeated.ok && repeated.restored == 112 && repeated.steps == 1,
          "同じ枝の再利用で直ちに末尾境界 112 から復元する");
    check(promoted.ok && promoted.restored == 112 && promoted.steps == 1,
          "保存した枝の末尾から復元する");
    check(cold.tokens.size() == 1 && cold.tokens == repeated.tokens &&
              cold.tokens == promoted.tokens,
          "分割の有無と復元位置によらず生成結果が一致する");

    auto make_prompt = [](uint32_t len, uint32_t seed_val) {
        std::vector<int32_t> p;
        p.reserve(len);
        for (uint32_t i = 0; i < len; ++i) {
            p.push_back(static_cast<int32_t>((i * 41u + seed_val) % 128u));
        }
        return p;
    };

    for (const uint32_t len : {2033u, 2047u, 2048u, 2049u}) {
        const std::vector<int32_t> prompt = make_prompt(len, len * 13u + 7u);
        batcher.set_prefix_cache(nullptr);
        RunOutcome baseline;
        run_request(batcher, prompt, 4, baseline);

        batcher.set_prefix_cache(&cache);
        RunOutcome first_run, repeat_run;
        run_request(batcher, prompt, 4, first_run);
        run_request(batcher, prompt, 4, repeat_run);

        const uint32_t expected_tail = ((len - 1u) / page_tokens) * page_tokens;
        check(first_run.ok && first_run.restored == 0 && first_run.steps == 4,
              "boundary prompt prefill completes without tail chunk split (len=" +
                  std::to_string(len) + ")");
        check(repeat_run.ok && repeat_run.restored == expected_tail &&
                  repeat_run.steps == 4,
              "boundary prompt repeat restores exact tail (len=" +
                  std::to_string(len) + ")");
        check(baseline.ok && first_run.tokens == baseline.tokens &&
                  repeat_run.tokens == baseline.tokens,
              "boundary prompt tokens match uncached baseline (len=" +
                  std::to_string(len) + ")");
    }

    {
        const std::vector<int32_t> base2048 = make_prompt(2048u, 5555u);
        std::vector<int32_t> turn2 = base2048;
        for (int i = 0; i < 19; ++i) {
            turn2.push_back(static_cast<int32_t>((i * 19 + 5) % 128));
        }
        batcher.set_prefix_cache(nullptr);
        RunOutcome uncached_t1, uncached_t2;
        run_request(batcher, base2048, 8, uncached_t1);
        std::vector<int32_t> turn2_full = base2048;
        turn2_full.insert(turn2_full.end(), uncached_t1.tokens.begin(),
                          uncached_t1.tokens.end());
        for (int i = 0; i < 19; ++i) {
            turn2_full.push_back(static_cast<int32_t>((i * 19 + 5) % 128));
        }
        run_request(batcher, turn2_full, 8, uncached_t2);

        batcher.set_prefix_cache(&cache);
        RunOutcome cached_t1, cached_t2;
        run_request(batcher, base2048, 8, cached_t1);
        run_request(batcher, turn2_full, 8, cached_t2);
        check(cached_t1.ok && cached_t1.steps == 8 && cached_t1.tokens == uncached_t1.tokens,
              "2048 multi-turn turn1 executes in single prefill and matches baseline");
        check(cached_t2.ok && cached_t2.restored == 2048u &&
                  cached_t2.tokens == uncached_t2.tokens,
              "2048 multi-turn turn2 restores 2048 and matches baseline");

        batcher.set_prefix_cache(nullptr);
        const std::vector<int32_t> dec_prompt = make_prompt(10u, 901u);
        const std::vector<int32_t> mix_prompt = make_prompt(2048u, 902u);
        RunOutcome mix_uncached;
        run_request(batcher, mix_prompt, 1, mix_uncached);

        batcher.set_prefix_cache(&cache);
        auto dec_id = batcher.submit(dec_prompt, 4);
        check(dec_id.ok() && batcher.step().ok(), "mixed decode request starts decoding");
        auto mix_id = batcher.submit(mix_prompt, 1);
        check(mix_id.ok(), "mixed prefill request submits alongside decode");
        uint32_t guard = 0u;
        while (batcher.has_pending() && ++guard < 32u) {
            check(batcher.step().ok(), "mixed batch step executes");
        }
        const RuntimeRequest* dec_done = batcher.request(dec_id.value());
        const RuntimeRequest* mix_done = batcher.request(mix_id.value());
        check(dec_done != nullptr && dec_done->generated.size() == 4u &&
                  mix_done != nullptr && mix_done->generated == mix_uncached.tokens,
              "mixed decode+prefill with inline capture matches uncached greedy output");

        RunOutcome mix_repeat;
        run_request(batcher, mix_prompt, 1, mix_repeat);
        check(mix_repeat.ok && mix_repeat.restored == 2032u &&
                  mix_repeat.tokens == mix_uncached.tokens,
              "mixed batch inline-captured prompt restores 2032 identically");
    }

    (void)batcher.cancel_all();

    {
        const std::vector<std::vector<int32_t>> multi_prompts = {
            make_prompt(83u, 1101u),
            make_prompt(101u, 1201u),
            make_prompt(9u, 1301u),
        };
        std::vector<RunOutcome> multi_ref(multi_prompts.size());
        batcher.set_prefix_cache(nullptr);
        for (std::size_t k = 0; k < multi_prompts.size(); ++k) {
            run_request(batcher, multi_prompts[k], 4, multi_ref[k]);
            check(multi_ref[k].ok, "multi-prefill baseline ok");
        }

        batcher.set_prefix_cache(&cache);
        for (int epoch = 0; epoch < 2; ++epoch) {
            std::vector<uint64_t> ids;
            for (const auto& p : multi_prompts) {
                auto id_res = batcher.submit(p, 4);
                check(id_res.ok(), "multi-prefill submit");
                if (id_res.ok()) ids.push_back(id_res.value());
            }
            uint32_t guard = 0u;
            while (batcher.has_pending() && ++guard < 64u) {
                check(batcher.step().ok(), "multi-prefill step");
            }
            for (std::size_t k = 0; k < ids.size(); ++k) {
                const RuntimeRequest* r = batcher.request(ids[k]);
                const uint32_t exp_restored =
                    epoch == 0 ? 0u : ((multi_prompts[k].size() - 1u) / page_tokens) * page_tokens;
                check(r != nullptr && r->restored_tokens == exp_restored &&
                          r->generated == multi_ref[k].tokens,
                      "multi-prefill concurrent epoch=" + std::to_string(epoch) +
                          " req=" + std::to_string(k));
            }
        }
    }

    (void)batcher.cancel_all();

    {
        ContinuousBatcherConfig retry_cfg = batcher_config;
        retry_cfg.max_num_batched_tokens = 113u;
        PrefixCacheConfig retry_pfx_cfg;
        retry_pfx_cfg.capture_slots = max_scheduled_requests;
        auto retry_cache_res = PrefixCache::create(arena, bindings.value(), retry_pfx_cfg);
        check(retry_cache_res.ok(), "retry checkpoint cache create");
        if (retry_cache_res.ok()) {
            PrefixCache retry_cache = retry_cache_res.release();
            ContinuousBatcher retry_batcher(executor, seq_pool, gdn_pool, kv_pool,
                                            retry_cfg, stream);
            retry_batcher.set_prefix_cache(&retry_cache);

            auto ready = retry_batcher.submit(std::vector<int32_t>(6u, 15), 10u);
            check(ready.ok() && retry_batcher.set_ignore_eos(ready.value(), true).ok() &&
                      retry_batcher.step().ok(),
                  "retry test ready request starts decoding");
            check(retry_batcher.set_token_bitmask(ready.value(), nullptr, true).ok(),
                  "pause ready request for fault injection");

            const std::vector<int32_t> p113(113u, 19);
            auto req = retry_batcher.submit(p113, 1u);
            check(req.ok(), "submit 113-token request");

            const uint32_t captures_before = retry_cache.stats().captures_active;
            const bool prev_ready = executor.program_set_ready;
            const bool prev_direct = executor.direct_only;
            executor.program_set_ready = false;
            executor.direct_only = false;
            auto failed = retry_batcher.step();
            executor.program_set_ready = prev_ready;
            executor.direct_only = prev_direct;
            const RuntimeRequest* r = retry_batcher.request(req.value());
            check(!failed.ok() && r != nullptr && r->sequence.position == 0u &&
                      r->prefix_tail_captured_pos == 0u && r->prefix_capture == 0u &&
                      retry_cache.stats().captures_active == captures_before,
                  "pre-GPU step failure rolls back captured marker and capture handle");

            check(retry_batcher.set_token_bitmask(ready.value(), nullptr, false).ok(),
                  "unpause ready request");
            auto retry_step = retry_batcher.step();
            check(retry_step.ok(), "retry chunked prefill at 112 succeeds");
            r = retry_batcher.request(req.value());
            const std::vector<uint32_t> u113(p113.begin(), p113.end());
            auto hit112 = retry_cache.lookup(u113, 112u);
            check(r != nullptr && r->sequence.position == 112u &&
                      hit112.state_position == 112u,
                  "retry chunk saves boundary 112");

            if (r != nullptr && hit112.hit()) {
                auto dst_res = shelf::state::create_paged_sequence_state(
                    seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
                check(dst_res.ok(), "allocate restore verification sequence");
                if (dst_res.ok()) {
                    auto dst = dst_res.release();
                    check(retry_cache.restore(hit112.entry_id, dst, stream).ok(),
                          "restore boundary 112 checkpoint");
                    auto gv = gdn_pool.device_view();
                    auto fetch = [&](auto* base, uint64_t stride, uint32_t slot) {
                        std::vector<unsigned char> bytes(stride * sizeof(*base));
                        check(hipMemcpyWithStream(bytes.data(), base + stride * slot,
                                                  bytes.size(), hipMemcpyDeviceToHost,
                                                  stream) == hipSuccess,
                              "copy gdn state for comparison");
                        return bytes;
                    };
                    const auto conv_live =
                        fetch(gv.conv_base, gv.conv_slot_stride, r->sequence.slot);
                    const auto conv_rest =
                        fetch(gv.conv_base, gv.conv_slot_stride, dst.slot);
                    const auto rec_live =
                        fetch(gv.recurrent_base, gv.recurrent_slot_stride, r->sequence.slot);
                    const auto rec_rest =
                        fetch(gv.recurrent_base, gv.recurrent_slot_stride, dst.slot);
                    check(conv_live == conv_rest && rec_live == rec_rest,
                          "retry boundary 112 checkpoint matches live GDN state");
                    (void)shelf::state::release_paged_sequence_state(dst, stream);
                }
            }
            (void)retry_batcher.cancel_all();
            check(retry_cache.stats().captures_active == 0u,
                  "retry batcher cancel releases captures");
            (void)retry_cache.shutdown();
        }
    }

    {
        PrefixCacheConfig sat_cfg;
        sat_cfg.capture_slots = 1u;
        auto sat_cache_res = PrefixCache::create(arena, bindings.value(), sat_cfg);
        check(sat_cache_res.ok(), "saturation cache create");
        if (sat_cache_res.ok()) {
            PrefixCache sat_cache = sat_cache_res.release();
            ContinuousBatcherConfig sat_batcher_cfg = batcher_config;
            sat_batcher_cfg.max_num_batched_tokens = 128u;
            ContinuousBatcher sat_batcher(executor, seq_pool, gdn_pool, kv_pool,
                                          sat_batcher_cfg, stream);
            sat_batcher.set_prefix_cache(&sat_cache);

            const std::vector<int32_t> blocker = make_prompt(67u, 1401u);
            const std::vector<int32_t> contender = make_prompt(105u, 1501u);
            auto first = sat_batcher.submit(blocker, 2u);
            check(first.ok() && sat_batcher.set_ignore_eos(first.value(), true).ok(),
                  "configure slot blocker");
            auto s1 = sat_batcher.step();
            check(s1.ok() && sat_cache.stats().captures_active == 1u,
                  "occupy single capture slot");
            auto second = sat_batcher.submit(contender, 1u);
            check(second.ok(), "submit contender while capture slots exhausted");
            while (sat_batcher.has_pending()) {
                check(sat_batcher.step().ok(), "saturation batcher step");
            }
            RunOutcome contender_repeat;
            run_request(sat_batcher, contender, 1u, contender_repeat);
            check(contender_repeat.ok && contender_repeat.restored == 96u,
                  "contender tail survives capture slot exhaustion");
            (void)sat_batcher.cancel_all();
            (void)sat_cache.shutdown();
        }
    }

    {
        ContinuousBatcher failed_batch(executor, seq_pool, gdn_pool, kv_pool, batcher_config, stream);
        auto id = failed_batch.submit({1, 2, 3}, 2);
        check(id.ok(), "submit eager failure case");
        auto* staging = executor.host_status_staging;
        executor.host_status_staging = nullptr;
        auto step = failed_batch.step();
        executor.host_status_staging = staging;
        check(!step.ok() && step.status().message().find("host status staging") != std::string::npos &&
              failed_batch.request(id.value())->finish_reason == runtime::FinishReason::Error &&
              !failed_batch.has_pending() && failed_batch.retire(id.value()).ok(),
              "late eager failure isolates the sequence before it can run again");
    }

    executor_shutdown(executor);
    const Status cache_shutdown = cache.shutdown();
    check(cache_shutdown.ok(), "prefix cache shutdown");
    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    (void)arena.shutdown();
    fs::remove_all(dir, ec);

    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
