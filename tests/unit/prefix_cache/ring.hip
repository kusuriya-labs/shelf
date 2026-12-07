#include "fixture.h"

namespace prefix_cache_test {

void test_sequence_ring_rewind(Env& env) {
    constexpr uint32_t kRingBlocks = 5;
    auto created = create_paged_sequence_state(
        *env.slots, *env.gdn, *env.kv_bf16, kMaxSeqLen, env.stream, kRingBlocks);
    check(created.ok(), "seq ring create");
    if (!created.ok()) return;
    PagedSequenceState seq = created.release();

    const uint32_t logical_blocks = env.slots->max_blocks_per_sequence();
    check(seq.is_ring(), "seq ring flag");
    check(seq.block_table.size() == logical_blocks, "seq ring logical table");

    std::vector<PageId> unique = seq.block_table;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    check(unique.size() == kRingBlocks, "seq ring physical pages");

    const uint32_t free_before = env.kv_bf16->num_free_pages();
    check(commit_sequence_append(seq, seq.request_handle(), 8).ok(),
          "seq ring commit");
    check(rollback_sequence_append(seq, 2, env.stream).ok(),
          "seq ring rollback");
    check(seq.block_table.size() == logical_blocks,
          "seq ring rollback keeps table");
    check(env.kv_bf16->num_free_pages() == free_before,
          "seq ring rollback keeps pages");

    check(release_paged_sequence_state(seq, env.stream).ok(),
          "seq ring release");
    check(env.kv_bf16->num_free_pages() == free_before + kRingBlocks,
          "seq ring release returns pages");
}

void test_spec_ring(Env& env) {
    constexpr uint32_t kRingBytes = 64;
    PrefixCacheConfig config;
    config.checkpoints = 1;
    config.min_prefix_tokens = 4;
    config.spec_ring_bytes = 2 * kRingBytes;
    auto cache_opt = make_cache(env, *env.kv_bf16, config);
    check(cache_opt.has_value(), "spec ring cache create");
    if (!cache_opt.has_value()) return;
    PrefixCache& cache = *cache_opt;

    bf16_t* ring_k = nullptr;
    bf16_t* ring_v = nullptr;
    if (hipMalloc(&ring_k, kRingBytes) != hipSuccess ||
        hipMalloc(&ring_v, kRingBytes) != hipSuccess) {
        check(false, "spec ring hipMalloc");
        return;
    }
    std::vector<uint8_t> host_k(kRingBytes);
    std::vector<uint8_t> host_v(kRingBytes);
    for (uint32_t i = 0; i < kRingBytes; ++i) {
        host_k[i] = static_cast<uint8_t>(i * 3u + 7u);
        host_v[i] = static_cast<uint8_t>(i * 5u + 11u);
    }
    if (hipMemcpy(ring_k, host_k.data(), kRingBytes, hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemcpy(ring_v, host_v.data(), kRingBytes, hipMemcpyHostToDevice) !=
            hipSuccess) {
        check(false, "spec ring seed memcpy");
        shelf::gpu::discard_cleanup_result(hipFree(ring_k));
        shelf::gpu::discard_cleanup_result(hipFree(ring_v));
        return;
    }

    auto seq = make_seq(env, *env.kv_bf16);
    check(seq.has_value(), "spec ring seq");
    if (!seq.has_value()) {
        shelf::gpu::discard_cleanup_result(hipFree(ring_k));
        shelf::gpu::discard_cleanup_result(hipFree(ring_v));
        return;
    }
    check(append_tokens(*seq, 8, env.stream), "spec ring append");
    const std::vector<uint32_t> tokens = make_tokens(8, 40000);
    check(seed_kv(*env.kv_bf16, *seq, 90, env.stream), "spec ring seed kv");
    check(seed_state(*env.gdn, seq->slot, 90, env.stream), "spec ring seed state");

    shelf::runtime::SpecRingRef ring_ref;
    ring_ref.k = ring_k;
    ring_ref.v = ring_v;
    ring_ref.length = 8;
    ring_ref.next_position = 8;
    check(cache.save_input_boundary(*seq, tokens, 8, env.stream, &ring_ref).ok(),
          "spec ring save with ring");

    const PrefixHit hit = cache.lookup(tokens);
    check(hit.hit() && hit.state_position == 8, "spec ring hit");

    bf16_t* out_k = nullptr;
    bf16_t* out_v = nullptr;
    if (hipMalloc(&out_k, kRingBytes) != hipSuccess ||
        hipMalloc(&out_v, kRingBytes) != hipSuccess) {
        check(false, "spec ring out hipMalloc");
        shelf::gpu::discard_cleanup_result(hipFree(ring_k));
        shelf::gpu::discard_cleanup_result(hipFree(ring_v));
        return;
    }
    shelf::runtime::SpecRingOut ring_out;
    ring_out.k = out_k;
    ring_out.v = out_v;

    auto dst = make_seq(env, *env.kv_bf16);
    check(dst.has_value(), "spec ring dst");
    if (!dst.has_value()) {
        shelf::gpu::discard_cleanup_result(hipFree(ring_k));
        shelf::gpu::discard_cleanup_result(hipFree(ring_v));
        shelf::gpu::discard_cleanup_result(hipFree(out_k));
        shelf::gpu::discard_cleanup_result(hipFree(out_v));
        return;
    }
    check(cache.restore(hit.entry_id, *dst, env.stream, &ring_out).ok(),
          "spec ring restore");
    if (hipStreamSynchronize(env.stream) != hipSuccess) {
        check(false, "spec ring restore sync");
        shelf::gpu::discard_cleanup_result(hipFree(ring_k));
        shelf::gpu::discard_cleanup_result(hipFree(ring_v));
        shelf::gpu::discard_cleanup_result(hipFree(out_k));
        shelf::gpu::discard_cleanup_result(hipFree(out_v));
        return;
    }
    check(dst->position == 8, "spec ring restore position");
    check(verify_kv(*env.kv_bf16, *dst, 90, env.stream), "spec ring restore kv");
    check(verify_state(*env.gdn, dst->slot, 90, env.stream), "spec ring restore state");
    check(ring_out.length == 8 && ring_out.next_position == 8, "spec ring meta");

    std::vector<uint8_t> back_k(kRingBytes);
    std::vector<uint8_t> back_v(kRingBytes);
    check(hipMemcpy(back_k.data(), out_k, kRingBytes, hipMemcpyDeviceToHost) ==
              hipSuccess,
          "spec ring copy back k");
    check(hipMemcpy(back_v.data(), out_v, kRingBytes, hipMemcpyDeviceToHost) ==
              hipSuccess,
          "spec ring copy back v");
    check(back_k == host_k, "spec ring k bytes roundtrip");
    check(back_v == host_v, "spec ring v bytes roundtrip");

    free_seq(dst, env.stream);
    free_seq(seq, env.stream);
    shelf::gpu::discard_cleanup_result(hipFree(ring_k));
    shelf::gpu::discard_cleanup_result(hipFree(ring_v));
    shelf::gpu::discard_cleanup_result(hipFree(out_k));
    shelf::gpu::discard_cleanup_result(hipFree(out_v));
}

}
