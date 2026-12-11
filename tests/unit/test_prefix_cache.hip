#include "prefix_cache/fixture.h"

using namespace prefix_cache_test;

int main() {
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }

    auto arena_result = shelf::gpu::GpuArena::create(0, 128ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("SKIP: arena (%s)\n", arena_result.status().message().c_str());
        return 77;
    }
    shelf::gpu::GpuArena arena = arena_result.release();

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL: hipStreamCreate\n");
        return 1;
    }

    auto kv_bf16_result = PagedKVPool::create(
        arena, 64, kPageTokens, kAttnLayers, kKvHeads, kHeadDim,
        KVCacheDType::BF16);
    auto kv_fp8_result = PagedKVPool::create(
        arena, 64, kPageTokens, kAttnLayers, kKvHeads, kHeadDim,
        KVCacheDType::FP8_E4M3);
    auto kv_rotg4_result = PagedKVPool::create(
        arena, 72, kPageTokens, kAttnLayers, kKvHeads, 256,
        KVCacheDType::ROTG4,
        shelf::kernel::RotG4KVCacheFormat{4, 4, 16});
    auto gdn_result = GdnStatePool::create(
        arena, 12, GdnStatePoolLayout::make(2, 8, 3, 2, 4, 4));
    auto slots_result = SequenceSlotPool::create(arena, 12, 64);

    if (!kv_bf16_result.ok() || !kv_fp8_result.ok() || !kv_rotg4_result.ok() || !gdn_result.ok() ||
        !slots_result.ok()) {
        std::printf("FAIL: pool create\n");
        (void)hipStreamDestroy(stream);
        return 1;
    }

    PagedKVPool kv_bf16 = kv_bf16_result.release();
    PagedKVPool kv_fp8 = kv_fp8_result.release();
    PagedKVPool kv_rotg4 = kv_rotg4_result.release();
    GdnStatePool gdn = gdn_result.release();
    SequenceSlotPool slots = slots_result.release();

    Env env;
    env.arena = &arena;
    env.kv_bf16 = &kv_bf16;
    env.kv_fp8 = &kv_fp8;
    env.kv_rotg4 = &kv_rotg4;
    env.gdn = &gdn;
    env.slots = &slots;
    env.stream = stream;

    auto empty_result = GdnStatePool::create(arena, 12, GdnStatePoolLayout{});
    check(empty_result.ok(), "empty GDN pool create");
    if (empty_result.ok()) {
        GdnStatePool empty = empty_result.release();
        check(empty.reserved_bytes() == 0, "empty GDN pool allocates no state");
        check(empty.initialize(0, stream).ok(), "empty GDN slot initialize");
        check(!empty.initialize(0, stream).ok(), "empty GDN rejects duplicate initialize");
        check(empty.reset(0, stream).ok(), "empty GDN slot reset");
        check(empty.copy_slot_from(1, empty, 0, stream).ok(), "empty GDN slot copy");
        check(empty.release(0).ok() && empty.num_used_slots() == 0,
              "empty GDN slot release");
        Env empty_env = env;
        empty_env.gdn = &empty;
        {
            auto stateless = make_cache(empty_env, *env.kv_bf16, PrefixCacheConfig{});
            check(stateless && stateless->checkpoints_auto() && stateless->reserved_bytes() == 0u,
                  "attention-only auto cache needs no pinned host state");
        }
        test_roundtrip(empty_env, *env.kv_bf16, 80);
    }

    const char* only = std::getenv("SHELF_PFX_TEST");
    auto run = [&](const char* name, void (*fn)(Env&)) {
        if (only == nullptr || std::strcmp(only, name) == 0) fn(env);
    };
    run("radix", test_radix);
    run("share", test_refcount_share);
    run("rule", test_hit_rule);
    run("roundtrip-bf16", +[](Env& e) { test_roundtrip(e, *e.kv_bf16, 77); });
    run("roundtrip-fp8", +[](Env& e) { test_roundtrip(e, *e.kv_fp8, 78); });
    run("rotg4-mirror-rollback", test_rotg4_mirror_rollback);
    run("roundtrip-rotg4", +[](Env& e) { test_roundtrip(e, *e.kv_rotg4, 79); });
    run("capture", test_capture);
    run("packed-ranks", test_packed_rank_capture);
    run("captured-boundary", test_captured_boundary);
    run("eviction", test_eviction);
    run("pin", test_pin);
    run("qsa-ple", test_qsa_ple);
    run("slot", test_slot);
    run("geometric-retention", test_geometric_retention);
    run("auto-checkpoints", test_auto_checkpoints);
    run("seq-ring", test_sequence_ring_rewind);
    run("ring", test_spec_ring);
    run("tier-formats", test_tier_formats);

    const shelf::Status arena_release = arena.shutdown();
    check(arena_release.ok(), "arena shutdown");

    if (hipStreamDestroy(stream) != hipSuccess) {
        std::printf("FAIL: hipStreamDestroy\n");
        ++result.failed;
    }

    std::printf("passed=%d failed=%d\n", result.passed, result.failed);
    return result.failed == 0 ? 0 : 1;
}
