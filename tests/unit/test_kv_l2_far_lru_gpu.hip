#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/kernels/fused/detail/rotg4_far_lru_device.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

using namespace shelf;
using namespace shelf::state;

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

__global__ void far_lru_test_step_a2_kernel(
    RotG4FarLruDeviceView lru,
    uint32_t layer,
    uint32_t total_lookups) {
    __shared__ uint32_t lds_buf[2048];
    __shared__ uint32_t lds_meta[256];
    const uint32_t cta = blockIdx.x;
    const uint32_t grid = gridDim.x;
    const uint32_t tid = threadIdx.x;
    if (cta == 0u && tid == 0u) {
        lru.miss_count[0] = 0u;
        lru.layer_tick[layer] = lru.layer_tick[layer] + 1u;
    }
    __syncthreads();
    if (grid == 1u) {
        shelf::kernel::detail::rotg4_far_lru_step_a2(
            lru, layer, total_lookups, cta, grid, tid, lds_buf, lds_meta);
    }
}

__global__ void far_lru_test_step_b_kernel(
    RotG4FarLruDeviceView lru,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t host_num_pages,
    uint32_t page_tokens,
    uint32_t kv_heads,
    uint32_t k_slot_bytes,
    uint32_t layer) {
    shelf::kernel::detail::rotg4_far_lru_step_b(
        lru, k_host_pool, v_host_pool, host_num_pages, page_tokens, kv_heads, k_slot_bytes,
        layer, blockIdx.x, gridDim.x, threadIdx.x);
}

void test_paged_kv_pool_host_epoch_and_evict() {
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kVramPages = 4u;
    constexpr uint32_t kHostPages = 257u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 256u;
    const kernel::RotG4KVCacheFormat fmt{4u, 4u, 16u};

    auto arena_res = gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
    check(arena_res.ok(), "GpuArena::create");
    if (!arena_res.ok()) return;
    gpu::GpuArena arena = std::move(arena_res.value());

    auto pool_res = PagedKVPool::create(
        arena, kVramPages, kPageTokens, kLayers, kKvHeads, kHeadDim,
        kernel::KVCacheDType::ROTG4, fmt, kHostPages, 16u, 0u);
    check(pool_res.ok(), "PagedKVPool::create tiered");
    if (!pool_res.ok()) return;
    PagedKVPool pool = std::move(pool_res.value());

    check(pool.is_tiered(), "pool.is_tiered");
    check(pool.vram_num_pages() == kVramPages, "vram_num_pages");
    check(pool.host_num_pages() == kHostPages, "host_num_pages");
    check(pool.num_pages() == kVramPages + kHostPages, "total num_pages");
    check(pool.d_host_page_epoch() != nullptr, "d_host_page_epoch non-null");
    check(pool.has_far_lru(), "pool.has_far_lru");

    auto read_device_epochs = [&]() -> std::vector<uint32_t> {
        std::vector<uint32_t> out(kHostPages, 0u);
        check(pool.sync_host_page_epochs(nullptr).ok(), "sync_host_page_epochs");
        check(hipDeviceSynchronize() == hipSuccess, "hipDeviceSynchronize");
        check(hipMemcpy(out.data(), pool.d_host_page_epoch(),
                        kHostPages * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
              "memcpy device epochs");
        return out;
    };

    const auto init_ep = read_device_epochs();
    for (uint32_t i = 0u; i < kHostPages; ++i) {
        check(init_ep[i] == 1u && pool.host_page_epoch(kVramPages + i) == 1u,
              "initial host_page_epoch == 1");
    }

    std::vector<PageId> pages;
    for (uint32_t i = 0u; i < kHostPages; ++i) {
        auto page = pool.allocate_host();
        check(page.ok(), "allocate epoch batch");
        if (!page.ok()) return;
        pages.push_back(page.value());
    }
    for (PageId page : pages) check(pool.release(page).ok(), "release epoch batch");
    const auto batch_epochs = read_device_epochs();
    for (auto epoch : batch_epochs) check(epoch == 3u, "epoch batch boundary");

    auto h0_res = pool.allocate_host();
    check(h0_res.ok(), "allocate_host h0");
    const uint32_t h0 = h0_res.value();
    check(h0 >= kVramPages && h0 < kVramPages + kHostPages, "h0 is host page");
    const uint32_t h0_local = h0 - kVramPages;
    const uint32_t ep_after_alloc = pool.host_page_epoch(h0);
    check(ep_after_alloc == 4u, "epoch incremented on allocate_host");
    check(read_device_epochs()[h0_local] == ep_after_alloc, "gpu epoch synced after alloc");

    check(pool.retain_cache(h0).ok(), "retain_cache h0");
    check(pool.attach(h0).ok(), "attach h0");
    check(pool.host_page_epoch(h0) == ep_after_alloc,
          "epoch unchanged on retain_cache/attach (prefix share)");

    check(pool.release(h0).ok(), "release h0 (still retained)");
    check(pool.host_page_epoch(h0) == ep_after_alloc, "epoch unchanged while still retained");
    check(pool.release(h0).ok(), "release h0 second ref");
    check(pool.host_page_epoch(h0) == ep_after_alloc, "epoch unchanged while cache ref held");
    check(pool.release_cache(h0).ok(), "release_cache h0 -> free");
    const uint32_t ep_after_free = pool.host_page_epoch(h0);
    check(ep_after_free == ep_after_alloc + 1u, "epoch incremented when host page freed");
    check(read_device_epochs()[h0_local] == ep_after_free, "gpu epoch synced after free");

    auto v0_res = pool.allocate();
    check(v0_res.ok() && v0_res.value() < kVramPages, "allocate vram page v0");
    const uint32_t v0 = v0_res.value();
    const size_t k_page_bytes = static_cast<size_t>(kPageTokens) * kKvHeads * 136u;
    const size_t v_page_bytes = static_cast<size_t>(kPageTokens) * kKvHeads * 136u;
    std::vector<uint8_t> k_pat(k_page_bytes), v_pat(v_page_bytes);
    for (size_t i = 0; i < k_page_bytes; ++i) {
        k_pat[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        v_pat[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
    }
    for (uint32_t l = 0u; l < kLayers; ++l) {
        const size_t v_off =
            (static_cast<size_t>(l) * kVramPages + v0) * k_page_bytes;
        check(hipMemcpy(pool.k_pool().data<uint8_t>() + v_off,
                        k_pat.data(), k_page_bytes, hipMemcpyHostToDevice) == hipSuccess,
              "write vram k pattern");
        check(hipMemcpy(pool.v_pool().data<uint8_t>() + v_off,
                        v_pat.data(), v_page_bytes, hipMemcpyHostToDevice) == hipSuccess,
              "write vram v pattern");
    }

    auto h1_res = pool.allocate_host();
    check(h1_res.ok(), "allocate_host h1 for eviction target");
    const uint32_t h1 = h1_res.value();
    const uint32_t h1_local = h1 - kVramPages;
    const uint32_t ep_before_evict = pool.host_page_epoch(h1);
    const std::pair<PageId, PageId> pairs[1] = {{v0, h1}};
    check(pool.evict_pages_to_host(pairs, nullptr).ok(), "evict_pages_to_host");
    check(pool.host_page_epoch(h1) == ep_before_evict + 1u,
          "epoch incremented on evict_pages_to_host");
    check(read_device_epochs()[h1_local] == ep_before_evict + 1u,
          "gpu epoch synced after evict");

    std::vector<uint8_t> kh_read(k_page_bytes), vh_read(v_page_bytes);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        const size_t h_off =
            (static_cast<size_t>(l) * kHostPages + h1_local) * k_page_bytes;
        check(hipMemcpy(kh_read.data(), pool.k_host_pool_dev() + h_off,
                        k_page_bytes, hipMemcpyDeviceToHost) == hipSuccess,
              "read evicted K");
        check(hipMemcpy(vh_read.data(), pool.v_host_pool_dev() + h_off,
                        v_page_bytes, hipMemcpyDeviceToHost) == hipSuccess,
              "read evicted V");
        check(std::memcmp(kh_read.data(), k_pat.data(), k_page_bytes) == 0,
              "evicted K bytes bit-exact");
        check(std::memcmp(vh_read.data(), v_pat.data(), v_page_bytes) == 0,
              "evicted V bytes bit-exact");
    }
    check(pool.release(v0).ok(), "release v0");
    check(pool.release(h1).ok(), "release h1");
}

void test_far_lru_gpu_kernel_semantics() {
    constexpr uint32_t kLayers = 1u;
    constexpr uint32_t kVramPages = 2u;
    constexpr uint32_t kHostPages = 8u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 256u;
    constexpr uint32_t kKSlotBytes = 136u;
    constexpr uint32_t kBlkBytes = 4u * kKvHeads * kKSlotBytes;
    const kernel::RotG4KVCacheFormat fmt{4u, 4u, 16u};

    auto arena_res = gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
    check(arena_res.ok(), "GpuArena::create for far-lru");
    if (!arena_res.ok()) return;
    gpu::GpuArena arena = std::move(arena_res.value());

    auto pool_res = PagedKVPool::create(
        arena, kVramPages, kPageTokens, kLayers, kKvHeads, kHeadDim,
        kernel::KVCacheDType::ROTG4, fmt, kHostPages, 8u, 0u);
    check(pool_res.ok(), "PagedKVPool::create 1-set (8-way) far-lru");
    if (!pool_res.ok()) return;
    PagedKVPool pool = std::move(pool_res.value());
    const RotG4FarLruDeviceView lru = pool.far_lru_view();
    check(lru.num_sets == 1u && lru.slots_per_layer == 8u, "1 set, 8 ways");

    const uint32_t total_blks = kHostPages * (kPageTokens / 4u);
    std::vector<uint8_t> hk_host(static_cast<size_t>(total_blks) * kBlkBytes);
    std::vector<uint8_t> hv_host(static_cast<size_t>(total_blks) * kBlkBytes);
    for (uint32_t blk = 0u; blk < total_blks; ++blk) {
        for (uint32_t i = 0u; i < kBlkBytes; ++i) {
            hk_host[static_cast<size_t>(blk) * kBlkBytes + i] =
                static_cast<uint8_t>((blk * 19u + i * 3u + 1u) & 0xFFu);
            hv_host[static_cast<size_t>(blk) * kBlkBytes + i] =
                static_cast<uint8_t>((blk * 29u + i * 5u + 2u) & 0xFFu);
        }
    }
    check(hipMemcpy(pool.k_host_pool_dev(), hk_host.data(), hk_host.size(),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload host K blocks");
    check(hipMemcpy(pool.v_host_pool_dev(), hv_host.data(), hv_host.size(),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload host V blocks");

    auto run_step = [&](const std::vector<uint64_t>& tags,
                        const std::vector<uint16_t>& sets,
                        std::vector<int32_t>& slot_map_out) {
        const uint32_t n = static_cast<uint32_t>(tags.size());
        slot_map_out.assign(n, -1);
        check(hipMemcpy(lru.lookup_tag, tags.data(), n * sizeof(uint64_t), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "upload lookup_tag");
        check(hipMemcpy(lru.lookup_set, sets.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "upload lookup_set");
        check(hipMemcpy(lru.slot_map, slot_map_out.data(), n * sizeof(int32_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "init slot_map");
        hipLaunchKernelGGL(far_lru_test_step_a2_kernel, dim3(1), dim3(256), 0, nullptr, lru, 0u, n);
        hipLaunchKernelGGL(far_lru_test_step_b_kernel, dim3(8), dim3(256), 0, nullptr,
                           lru, pool.k_host_pool_dev(), pool.v_host_pool_dev(),
                           kHostPages, kPageTokens, kKvHeads, kKSlotBytes, 0u);
        check(hipDeviceSynchronize() == hipSuccess, "sync far_lru kernels");
        check(hipMemcpy(slot_map_out.data(), lru.slot_map, n * sizeof(int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "download slot_map");
    };

    {
        std::vector<uint64_t> tags(12u);
        std::vector<uint16_t> sets(12u, 0u);
        for (uint32_t i = 0u; i < 12u; ++i) {
            tags[i] = (1ull << 32u) | static_cast<uint64_t>(i);
        }
        std::vector<int32_t> sm;
        run_step(tags, sets, sm);

        uint32_t cached = 0u, fallback = 0u;
        uint32_t used_mask = 0u;
        std::vector<uint8_t> k_buf(kBlkBytes), v_buf(kBlkBytes);
        for (uint32_t i = 0u; i < 12u; ++i) {
            if (sm[i] >= 0) {
                ++cached;
                check(sm[i] < 8, "slot in [0, 8)");
                check((used_mask & (1u << sm[i])) == 0u,
                      "step_pin_mask guarantees distinct slots within same step");
                used_mask |= (1u << sm[i]);
                check(hipMemcpy(k_buf.data(), lru.k_cache + static_cast<size_t>(sm[i]) * kBlkBytes,
                                kBlkBytes, hipMemcpyDeviceToHost) == hipSuccess,
                      "read cached K");
                check(hipMemcpy(v_buf.data(), lru.v_cache + static_cast<size_t>(sm[i]) * kBlkBytes,
                                kBlkBytes, hipMemcpyDeviceToHost) == hipSuccess,
                      "read cached V");
                check(std::memcmp(k_buf.data(), hk_host.data() + static_cast<size_t>(i) * kBlkBytes,
                                  kBlkBytes) == 0,
                      "cached K bit-exact");
                check(std::memcmp(v_buf.data(), hv_host.data() + static_cast<size_t>(i) * kBlkBytes,
                                  kBlkBytes) == 0,
                      "cached V bit-exact");
            } else {
                ++fallback;
            }
        }
        check(cached == 8u && fallback == 4u,
              "12-way collision in 8-way set -> 8 cached + 4 zero-copy fallback");
        const auto st_res = pool.read_far_lru_stats();
        check(st_res.ok(), "read_far_lru_stats 1");
        if (st_res.ok()) {
            const FarLruStats& st = st_res.value();
            check(st.hits == 0u && st.misses == 8u && st.overflow_fallbacks == 4u &&
                      st.total_lookups == 12u,
                  "stats after 12-way collision step");
        }
    }

    {
        std::vector<uint64_t> tags;
        std::vector<uint16_t> sets;
        for (uint32_t row = 0u; row < 3u; ++row) {
            for (uint32_t blk = 0u; blk < 8u; ++blk) {
                tags.push_back((1ull << 32u) | static_cast<uint64_t>(blk));
                sets.push_back(0u);
            }
        }
        std::vector<int32_t> sm;
        run_step(tags, sets, sm);
        for (uint32_t i = 0u; i < 24u; ++i) {
            check(sm[i] >= 0 && sm[i] == sm[i % 8u], "repeated 3-row hit returns identical slot");
        }
        const auto st_res = pool.read_far_lru_stats();
        check(st_res.ok(), "read_far_lru_stats 2");
        if (st_res.ok()) {
            const FarLruStats& st = st_res.value();
            check(st.hits == 24u && st.misses == 8u && st.overflow_fallbacks == 4u,
                  "100% hit rate on repeated 3-row access");
        }
    }

    {
        for (uint32_t i = 0u; i < kBlkBytes; ++i) {
            hk_host[i] = static_cast<uint8_t>((i * 11u + 99u) & 0xFFu);
            hv_host[i] = static_cast<uint8_t>((i * 17u + 77u) & 0xFFu);
        }
        check(hipMemcpy(pool.k_host_pool_dev(), hk_host.data(), kBlkBytes, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "update host K blk 0");
        check(hipMemcpy(pool.v_host_pool_dev(), hv_host.data(), kBlkBytes, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "update host V blk 0");
        std::vector<uint64_t> tags = {(2ull << 32u) | 0ull};
        std::vector<uint16_t> sets = {0u};
        std::vector<int32_t> sm;
        run_step(tags, sets, sm);
        check(sm[0] >= 0 && sm[0] < 8, "epoch-bumped block allocated");
        const auto st_res = pool.read_far_lru_stats();
        check(st_res.ok(), "read_far_lru_stats 3");
        if (st_res.ok()) {
            const FarLruStats& st = st_res.value();
            check(st.misses == 9u && st.hits == 24u, "epoch bump caused cache miss (no stale hit)");
        }
        std::vector<uint8_t> k_buf(kBlkBytes), v_buf(kBlkBytes);
        check(hipMemcpy(k_buf.data(), lru.k_cache + static_cast<size_t>(sm[0]) * kBlkBytes,
                        kBlkBytes, hipMemcpyDeviceToHost) == hipSuccess,
              "read refreshed K");
        check(hipMemcpy(v_buf.data(), lru.v_cache + static_cast<size_t>(sm[0]) * kBlkBytes,
                        kBlkBytes, hipMemcpyDeviceToHost) == hipSuccess,
              "read refreshed V");
        check(std::memcmp(k_buf.data(), hk_host.data(), kBlkBytes) == 0,
              "refreshed K matches new epoch bytes");
        check(std::memcmp(v_buf.data(), hv_host.data(), kBlkBytes) == 0,
              "refreshed V matches new epoch bytes");
    }

    {
        auto p2_res = PagedKVPool::create(
            arena, kVramPages, kPageTokens, kLayers, kKvHeads, kHeadDim,
            kernel::KVCacheDType::ROTG4, fmt, kHostPages, 128u, 0u);
        check(p2_res.ok(), "PagedKVPool::create 16-set far-lru");
        if (!p2_res.ok()) return;
        PagedKVPool p2 = std::move(p2_res.value());
        const RotG4FarLruDeviceView lru2 = p2.far_lru_view();
        check(lru2.num_sets == 16u && lru2.slots_per_layer == 128u, "16 sets, 128 slots/layer");
        check(hipMemcpy(p2.k_host_pool_dev(), hk_host.data(), hk_host.size(),
                        hipMemcpyHostToDevice) == hipSuccess,
              "p2 upload K");
        check(hipMemcpy(p2.v_host_pool_dev(), hv_host.data(), hv_host.size(),
                        hipMemcpyHostToDevice) == hipSuccess,
              "p2 upload V");

        auto run_p2 = [&](const std::vector<uint64_t>& tags,
                          const std::vector<uint16_t>& sets,
                          std::vector<int32_t>& sm) {
            const uint32_t n = static_cast<uint32_t>(tags.size());
            sm.assign(n, -1);
            check(hipMemcpy(lru2.lookup_tag, tags.data(), n * sizeof(uint64_t),
                            hipMemcpyHostToDevice) == hipSuccess, "p2 upload tag");
            check(hipMemcpy(lru2.lookup_set, sets.data(), n * sizeof(uint16_t),
                            hipMemcpyHostToDevice) == hipSuccess, "p2 upload set");
            check(hipMemcpy(lru2.slot_map, sm.data(), n * sizeof(int32_t),
                            hipMemcpyHostToDevice) == hipSuccess, "p2 init slot_map");
            hipLaunchKernelGGL(far_lru_test_step_a2_kernel, dim3(1), dim3(256), 0, nullptr,
                               lru2, 0u, n);
            hipLaunchKernelGGL(far_lru_test_step_b_kernel, dim3(8), dim3(256), 0, nullptr,
                               lru2, p2.k_host_pool_dev(), p2.v_host_pool_dev(),
                               kHostPages, kPageTokens, kKvHeads, kKSlotBytes, 0u);
            check(hipDeviceSynchronize() == hipSuccess, "p2 sync");
            check(hipMemcpy(sm.data(), lru2.slot_map, n * sizeof(int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "p2 download slot_map");
        };

        std::vector<uint64_t> t1(8u);
        std::vector<uint16_t> s1(8u, 3u);
        for (uint32_t i = 0u; i < 8u; ++i) t1[i] = (1ull << 32u) | static_cast<uint64_t>(i);
        std::vector<int32_t> sm1;
        run_p2(t1, s1, sm1);

        std::vector<uint64_t> t2(7u);
        std::vector<uint16_t> s2(7u, 3u);
        for (uint32_t i = 0u; i < 7u; ++i) t2[i] = (1ull << 32u) | static_cast<uint64_t>(i);
        std::vector<int32_t> sm2;
        run_p2(t2, s2, sm2);

        std::vector<uint64_t> t3 = {(1ull << 32u) | 8ull};
        std::vector<uint16_t> s3 = {3u};
        std::vector<int32_t> sm3;
        run_p2(t3, s3, sm3);
        check(sm3[0] == sm1[7], "LRU evicts oldest untouched block (block 7)");

        std::vector<int32_t> sm4;
        run_p2(t2, s2, sm4);
        const auto st2_res = p2.read_far_lru_stats();
        check(st2_res.ok(), "read_far_lru_stats 4");
        if (st2_res.ok()) {
            const FarLruStats& st2 = st2_res.value();
            check(st2.hits == 14u && st2.misses == 9u && st2.overflow_fallbacks == 0u,
                  "blocks 0..6 all remain cached after LRU eviction of block 7");
        }
    }
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "No HIP device available\n");
        return 77;
    }
    test_paged_kv_pool_host_epoch_and_evict();
    test_far_lru_gpu_kernel_semantics();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_kv_l2_far_lru_gpu: %d failures\n", g_failed);
        return 1;
    }
    std::printf("test_kv_l2_far_lru_gpu: PASS\n");
    return 0;
}
