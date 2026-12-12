#include <shelf/core/memory/arena.h>
#include <shelf/inference/state/cold_page_codec.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/kernels/kv_types.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using shelf::gpu::GpuArena;
using shelf::kernel::KVCacheDType;
using shelf::kernel::RotG4KVCacheFormat;
using shelf::state::ColdPageCodec;
using shelf::state::PageId;
using shelf::state::PagedKVPool;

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

void fill_bytes(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (std::size_t i = 0; i < buf.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        buf[i] = static_cast<uint8_t>(x & 0xffu);
    }
}

bool test_roundtrip_dtype(
    GpuArena& arena,
    hipStream_t stream,
    KVCacheDType dtype,
    RotG4KVCacheFormat fmt,
    const char* label) {
    constexpr uint32_t kNumPages = 24u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kLayers = 4u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 256u;

    auto pool_res = PagedKVPool::create(
        arena, kNumPages, kPageTokens, kLayers, kKvHeads, kHeadDim, dtype, fmt);
    if (!pool_res.ok()) {
        std::printf("FAIL %s: pool create: %s\n", label, pool_res.status().message().c_str());
        return false;
    }
    PagedKVPool pool = pool_res.release();

    const std::vector<PageId> src_pages = {21u, 3u, 15u, 0u, 18u, 7u, 12u, 5u, 19u, 9u};
    const std::vector<PageId> dst_pages = {1u, 14u, 6u, 22u, 4u, 17u, 10u, 23u, 2u, 11u};

    const std::size_t k_page_bytes =
        dtype == KVCacheDType::ROTG4
            ? static_cast<std::size_t>(kPageTokens) * kKvHeads *
                  shelf::kernel::rotg4_k_slot_bytes(fmt)
            : static_cast<std::size_t>(kPageTokens) * kKvHeads * kHeadDim *
                  (dtype == KVCacheDType::BF16 ? 2u : 1u);
    const std::size_t v_page_bytes =
        dtype == KVCacheDType::ROTG4
            ? static_cast<std::size_t>(kPageTokens) * kKvHeads *
                  shelf::kernel::rotg4_v_slot_bytes(fmt)
            : k_page_bytes;
    const std::size_t scale_page_bytes =
        dtype == KVCacheDType::FP8_E4M3
            ? static_cast<std::size_t>(kPageTokens) * kKvHeads * sizeof(float)
            : 0u;

    std::vector<uint8_t> ref_k(src_pages.size() * kLayers * k_page_bytes);
    std::vector<uint8_t> ref_v(src_pages.size() * kLayers * v_page_bytes);
    std::vector<uint8_t> ref_ks(src_pages.size() * kLayers * scale_page_bytes);
    std::vector<uint8_t> ref_vs(src_pages.size() * kLayers * scale_page_bytes);
    fill_bytes(ref_k, 100u + static_cast<uint64_t>(dtype));
    fill_bytes(ref_v, 200u + static_cast<uint64_t>(dtype));
    fill_bytes(ref_ks, 300u + static_cast<uint64_t>(dtype));
    fill_bytes(ref_vs, 400u + static_cast<uint64_t>(dtype));

    for (std::size_t p = 0; p < src_pages.size(); ++p) {
        const PageId pid = src_pages[p];
        for (uint32_t l = 0; l < kLayers; ++l) {
            const std::size_t idx = p * kLayers + l;
            auto k_view = pool.k_view(l, pid);
            auto v_view = pool.v_view(l, pid);
            if (hipMemcpyAsync(k_view.data<void>(), ref_k.data() + idx * k_page_bytes,
                               k_page_bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(v_view.data<void>(), ref_v.data() + idx * v_page_bytes,
                               v_page_bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            if (scale_page_bytes != 0u) {
                const std::size_t scale_off =
                    (static_cast<std::size_t>(l) * kNumPages + pid) *
                    (static_cast<std::size_t>(kPageTokens) * kKvHeads);
                if (hipMemcpyAsync(pool.k_scale_pool().data<float>() + scale_off,
                                   ref_ks.data() + idx * scale_page_bytes,
                                   scale_page_bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemcpyAsync(pool.v_scale_pool().data<float>() + scale_off,
                                   ref_vs.data() + idx * scale_page_bytes,
                                   scale_page_bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return false;
                }
            }
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return false;

    auto codec_res = ColdPageCodec::create(4u);
    if (!codec_res.ok()) return false;
    ColdPageCodec codec = codec_res.release();

    const std::size_t page_bytes = ColdPageCodec::packed_page_bytes(pool);
    std::vector<uint8_t> host_packed(src_pages.size() * page_bytes, 0u);
    if (!codec.pack_pages_to_host(pool, src_pages, host_packed.data(),
                                  host_packed.size(), stream).ok()) {
        (void)codec.shutdown();
        return false;
    }
    if (!codec.unpack_pages_from_host(pool, dst_pages, host_packed.data(),
                                      host_packed.size(), stream).ok()) {
        (void)codec.shutdown();
        return false;
    }
    void* pinned_packed = nullptr;
    if (hipHostMalloc(&pinned_packed, src_pages.size() * page_bytes, hipHostMallocDefault) != hipSuccess ||
        pinned_packed == nullptr) {
        (void)codec.shutdown();
        return false;
    }
    std::memset(pinned_packed, 0, src_pages.size() * page_bytes);
    bool async_ok = true;
    for (std::size_t off = 0u; off < src_pages.size(); off += 4u) {
        const std::size_t n = std::min<std::size_t>(4u, src_pages.size() - off);
        if (!codec.pack_pages_to_host_async(
                pool, std::span<const PageId>(src_pages.data() + off, n),
                static_cast<uint8_t*>(pinned_packed) + off * page_bytes,
                n * page_bytes, stream).ok()) {
            async_ok = false;
            break;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) async_ok = false;
    if (async_ok && std::memcmp(pinned_packed, host_packed.data(), host_packed.size()) != 0) {
        async_ok = false;
    }
    if (async_ok) {
        for (std::size_t off = 0u; off < dst_pages.size(); off += 4u) {
            const std::size_t n = std::min<std::size_t>(4u, dst_pages.size() - off);
            if (!codec.unpack_pages_from_host_async(
                    pool, std::span<const PageId>(dst_pages.data() + off, n),
                    static_cast<const uint8_t*>(pinned_packed) + off * page_bytes,
                    n * page_bytes, stream).ok()) {
                async_ok = false;
                break;
            }
        }
        if (hipStreamSynchronize(stream) != hipSuccess) async_ok = false;
    }
    (void)hipHostFree(pinned_packed);
    if (!async_ok) {
        (void)codec.shutdown();
        return false;
    }
    if (dtype == KVCacheDType::ROTG4 && fmt.sink_tokens != 0u) {
        if (!pool.adopt(src_pages.back()).ok() ||
            !pool.ensure_sink_page(src_pages.back(), stream).ok()) return false;
        const auto pack = codec.pack_pages_to_host(pool, src_pages, host_packed.data(),
                                                   host_packed.size(), stream);
        const auto unpack = codec.unpack_pages_from_host(pool, src_pages, host_packed.data(),
                                                         host_packed.size(), stream);
        if (pack.code() != shelf::Status::Code::unsupported ||
            unpack.code() != shelf::Status::Code::unsupported) return false;
    }
    if (!codec.shutdown().ok()) return false;
    if (codec.pack_pages_to_host(pool, src_pages, host_packed.data(),
                                 host_packed.size(), stream).code() !=
            shelf::Status::Code::invalid_state ||
        codec.unpack_pages_from_host(pool, dst_pages, host_packed.data(),
                                     host_packed.size(), stream).code() !=
            shelf::Status::Code::invalid_state) return false;

    std::vector<uint8_t> got_k(k_page_bytes);
    std::vector<uint8_t> got_v(v_page_bytes);
    std::vector<uint8_t> got_ks(scale_page_bytes);
    std::vector<uint8_t> got_vs(scale_page_bytes);

    for (std::size_t p = 0; p < dst_pages.size(); ++p) {
        const PageId pid = dst_pages[p];
        for (uint32_t l = 0; l < kLayers; ++l) {
            const std::size_t idx = p * kLayers + l;
            auto k_view = pool.k_view(l, pid);
            auto v_view = pool.v_view(l, pid);
            if (hipMemcpy(got_k.data(), k_view.data<void>(), k_page_bytes,
                          hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(got_v.data(), v_view.data<void>(), v_page_bytes,
                          hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
            if (std::memcmp(got_k.data(), ref_k.data() + idx * k_page_bytes, k_page_bytes) != 0 ||
                std::memcmp(got_v.data(), ref_v.data() + idx * v_page_bytes, v_page_bytes) != 0) {
                std::printf("FAIL %s: K/V mismatch at p=%zu l=%u\n", label, p, l);
                return false;
            }
            if (scale_page_bytes != 0u) {
                const std::size_t scale_off =
                    (static_cast<std::size_t>(l) * kNumPages + pid) *
                    (static_cast<std::size_t>(kPageTokens) * kKvHeads);
                if (hipMemcpy(got_ks.data(), pool.k_scale_pool().data<float>() + scale_off,
                              scale_page_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(got_vs.data(), pool.v_scale_pool().data<float>() + scale_off,
                              scale_page_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    return false;
                }
                if (std::memcmp(got_ks.data(), ref_ks.data() + idx * scale_page_bytes,
                                scale_page_bytes) != 0 ||
                    std::memcmp(got_vs.data(), ref_vs.data() + idx * scale_page_bytes,
                                scale_page_bytes) != 0) {
                    std::printf("FAIL %s: scale mismatch at p=%zu l=%u\n", label, p, l);
                    return false;
                }
            }
        }
    }
    return true;
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    auto arena_res = GpuArena::create(0, 128ull * 1024ull * 1024ull);
    if (!arena_res.ok()) {
        (void)hipStreamDestroy(stream);
        return 1;
    }
    GpuArena arena = arena_res.release();

    check(test_roundtrip_dtype(arena, stream, KVCacheDType::BF16, {}, "bf16"),
          "cold_page_codec_bf16");
    check(test_roundtrip_dtype(arena, stream, KVCacheDType::FP8_E4M3, {}, "fp8"),
          "cold_page_codec_fp8");
    RotG4KVCacheFormat rg4{4, 4, 16};
    check(test_roundtrip_dtype(arena, stream, KVCacheDType::ROTG4, rg4, "rotg4_k4v4"),
          "cold_page_codec_rotg4_k4v4");
    RotG4KVCacheFormat rg5{5, 4, 16};
    check(test_roundtrip_dtype(arena, stream, KVCacheDType::ROTG4, rg5, "rotg4_k5v4"),
          "cold_page_codec_rotg4_k5v4");

    (void)arena.shutdown();
    (void)hipStreamDestroy(stream);
    std::printf("test_cold_page_codec: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
