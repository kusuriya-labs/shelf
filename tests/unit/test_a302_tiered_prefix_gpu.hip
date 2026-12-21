#include <shelf/core/memory/arena.h>
#include <shelf/inference/prefix/prefix_kv_cache.h>
#include <shelf/inference/state/cold_page_codec.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/attention/paged_verify.h>
#include <shelf/runtime/kv_tier_adapter.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/prefix_cache.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using shelf::Status;
using shelf::gpu::GpuArena;
using shelf::inference::prefix::PrefixKVConfig;
using shelf::inference::prefix::PrefixKVHit;
using shelf::inference::prefix::PrefixKVStore;
using shelf::inference::prefix::PrefixSequence;
using shelf::inference::prefix::PrefixSequenceSet;
using shelf::kernel::KVCacheDType;
using shelf::kernel::RotG4KVCacheFormat;
using shelf::runtime::KvTierAdapter;
using shelf::runtime::PrefixCache;
using shelf::runtime::PrefixCacheConfig;
using shelf::runtime::PrefixHit;
using shelf::runtime::PrefixStateBindings;
using shelf::state::ColdPageCodec;
using shelf::state::GdnStatePool;
using shelf::state::GdnStatePoolLayout;
using shelf::state::PageId;
using shelf::state::PagedKVPool;
using shelf::state::PagedSequenceState;
using shelf::state::SequenceSlotPool;
using shelf::state::commit_sequence_append;
using shelf::state::create_paged_sequence_state;
using shelf::state::release_paged_sequence_state;
using shelf::state::reserve_sequence_append;
using shelf::state::rollback_sequence_append;

constexpr uint32_t kPageTokens = 16u;
constexpr uint32_t kLayers = 2u;
constexpr uint32_t kKvHeads = 2u;
constexpr uint32_t kHeadDim = 256u;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void fill_pattern(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (std::size_t i = 0; i < buf.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        buf[i] = static_cast<uint8_t>(x & 0xffu);
    }
}

bool write_pages_pattern(
    PagedKVPool& pool,
    ColdPageCodec& codec,
    std::span<const PageId> pages,
    uint64_t seed,
    std::vector<uint8_t>& expected_packed,
    hipStream_t stream) {
    const std::size_t page_bytes = ColdPageCodec::packed_page_bytes(pool);
    expected_packed.resize(pages.size() * page_bytes);
    fill_pattern(expected_packed, seed);
    return codec.unpack_pages_from_host(
        pool, pages, expected_packed.data(), expected_packed.size(), stream).ok();
}

bool verify_pages_pattern(
    const PagedKVPool& pool,
    ColdPageCodec& codec,
    std::span<const PageId> pages,
    const std::vector<uint8_t>& expected_packed,
    hipStream_t stream) {
    const std::size_t page_bytes = ColdPageCodec::packed_page_bytes(pool);
    if (expected_packed.size() != pages.size() * page_bytes) return false;
    std::vector<uint8_t> actual(expected_packed.size(), 0u);
    if (!codec.pack_pages_to_host(pool, pages, actual.data(), actual.size(), stream).ok()) {
        return false;
    }
    return std::memcmp(actual.data(), expected_packed.data(), expected_packed.size()) == 0;
}

std::vector<uint32_t> make_tokens(uint32_t count, uint32_t base) {
    std::vector<uint32_t> out(count);
    for (uint32_t i = 0; i < count; ++i) out[i] = base + i;
    return out;
}

void test_verify_tiers(GpuArena& arena, PagedKVPool& pool, ColdPageCodec& codec, hipStream_t stream) {
    using namespace shelf::kernel;
    const auto view = shelf::state::make_paged_kv_rotg4_view(pool);
    const PageId ids[] = {0u, 1u, 14u};
    const auto bytes = ColdPageCodec::packed_page_bytes(pool);
    std::vector<uint8_t> packed(3u * bytes, 0x33u);
    std::fill_n(packed.begin(), bytes, 0x25u);
    check(codec.unpack_pages_from_host(pool, ids, packed.data(), packed.size(), stream).ok(),
          "seed duplicate VRAM and host pages for verify");
    constexpr unsigned heads = 24u, splits = 2u, width = heads * 256u;
    auto scratch = arena.allocate_aligned(
        paged_verify_workspace_bytes(16u, heads, splits, KVCacheDType::ROTG4), 256u);
    auto query = arena.allocate_aligned(16u * width * sizeof(shelf::bf16_t), 256u);
    auto out = arena.allocate_aligned(16u * width * sizeof(float), 256u);
    auto meta = arena.allocate_aligned(34u * sizeof(uint32_t), 256u);
    if (!scratch.ok() || !query.ok() || !out.ok() || !meta.ok()) {
        check(false, "allocate verify workspace");
        return;
    }
    auto* partials = static_cast<float*>(scratch.value().data());
    auto* indices = static_cast<uint32_t*>(meta.value().data());
    PagedAttentionCommonArgs a{};
    a.q = static_cast<const shelf::bf16_t*>(query.value().data());
    a.output = out.value().data();
    a.output_dtype = PagedAttentionOutputDType::F32;
    a.q_row_stride = a.output_row_stride = width;
    a.row_sequence_slots = indices;
    a.row_positions = indices + 16;
    a.block_tables = indices + 32;
    a.block_table_stride = 2;
    a.max_sequences = 1;
    a.layer = 1;
    a.page_tokens = 16u;
    a.num_attention_layers = 2u;
    a.q_heads = heads;
    a.kv_heads = 2;
    a.head_dim = 256u;
    a.scale = 0.0625f;
    check(hipMemsetAsync(query.value().data(), 0x3c, 16u * width * sizeof(shelf::bf16_t), stream) == hipSuccess,
          "initialize verify queries");
    for (auto rows : {8u, 16u}) {
        a.rows = rows;
        std::vector<float> reference(rows * width), actual(rows * width);
        for (bool tiered : {false, true}) {
            uint32_t table[34]{};
            for (unsigned i = 0; i < rows; ++i) table[16u + i] = 16u + i;
            table[33] = tiered ? 14u : 1u;
            a.num_pages = tiered ? pool.num_pages() : pool.vram_num_pages();
            PagedVerifyCache cache{};
            cache.k = view.k_pool;
            cache.v = view.v_pool;
            cache.format = pool.rotg4_format();
            if (tiered) {
                cache.k_host = view.k_host_pool;
                cache.v_host = view.v_host_pool;
                cache.vram_pages = pool.vram_num_pages();
                cache.host_pages = pool.host_num_pages();
            }
            auto& result = tiered ? actual : reference;
            check(hipMemcpyAsync(indices, table, sizeof(table), hipMemcpyHostToDevice, stream) == hipSuccess &&
                  launch_paged_verify_split(a, KVCacheDType::ROTG4, cache, partials, splits, stream) == hipSuccess &&
                  launch_paged_verify_reduce(a, KVCacheDType::ROTG4, partials, splits, stream) == hipSuccess &&
                  hipMemcpyAsync(result.data(), a.output, result.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream) == hipSuccess &&
                  hipStreamSynchronize(stream) == hipSuccess, "mixed verify execution");
        }
        check(reference == actual &&
              std::any_of(actual.begin(), actual.end(), [](float v) { return v != 0.f; }) &&
              std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); }),
              "mixed and full-VRAM verify agree on layer 1");
    }
}

void test_cold_page_codec_mixed_tiered(GpuArena& arena, hipStream_t stream) {
    const RotG4KVCacheFormat fmt{4u, 4u, 16u};
    auto pool_res = PagedKVPool::create(
        arena, 12u, kPageTokens, kLayers, kKvHeads, kHeadDim,
        KVCacheDType::ROTG4, fmt, 16u, 256u, 32u);
    check(pool_res.ok(), "codec mixed tiered pool create");
    if (!pool_res.ok()) return;
    PagedKVPool pool = pool_res.release();

    auto codec_res = ColdPageCodec::create(8u);
    check(codec_res.ok(), "codec create");
    if (!codec_res.ok()) return;
    ColdPageCodec codec = codec_res.release();

    test_verify_tiers(arena, pool, codec, stream);
    const std::vector<PageId> src_pages = {1u, 14u, 5u, 22u, 11u, 12u, 0u, 27u};
    const std::vector<PageId> dst_pages = {13u, 2u, 25u, 6u, 19u, 3u, 20u, 8u};
    std::vector<uint8_t> expected;
    check(write_pages_pattern(pool, codec, src_pages, 1001u, expected, stream),
          "codec mixed write source pages");

    std::vector<uint8_t> packed(expected.size(), 0u);
    check(codec.pack_pages_to_host(pool, src_pages, packed.data(), packed.size(), stream).ok(),
          "codec mixed pack_pages_to_host");
    check(std::memcmp(packed.data(), expected.data(), expected.size()) == 0,
          "codec mixed pack bytes match written bytes");

    check(codec.unpack_pages_from_host(pool, dst_pages, packed.data(), packed.size(), stream).ok(),
          "codec mixed unpack_pages_from_host");
    check(verify_pages_pattern(pool, codec, dst_pages, expected, stream),
          "codec mixed unpack roundtrip matches bit-for-bit across VRAM and Host L2");

    void* pinned = nullptr;
    check(hipHostMalloc(&pinned, packed.size(), hipHostMallocDefault) == hipSuccess && pinned != nullptr,
          "codec mixed pinned staging alloc");
    if (pinned != nullptr) {
        std::memset(pinned, 0, packed.size());
        check(codec.pack_pages_to_host_async(pool, src_pages, pinned, packed.size(), stream).ok(),
              "codec mixed pack_pages_to_host_async");
        check(hipStreamSynchronize(stream) == hipSuccess, "codec mixed async pack sync");
        check(std::memcmp(pinned, expected.data(), expected.size()) == 0,
              "codec mixed async pack matches expected");
        const std::vector<PageId> dst_pages2 = {26u, 9u, 15u, 4u, 21u, 7u, 16u, 10u};
        check(codec.unpack_pages_from_host_async(pool, dst_pages2, pinned, packed.size(), stream).ok(),
              "codec mixed unpack_pages_from_host_async");
        check(hipStreamSynchronize(stream) == hipSuccess, "codec mixed async unpack sync");
        check(verify_pages_pattern(pool, codec, dst_pages2, expected, stream),
              "codec mixed async unpack matches bit-for-bit");
        (void)hipHostFree(pinned);
    }

    (void)codec.shutdown();
}

void test_tiered_prefix_migration_demotion_branching_rollback(
    GpuArena& arena, hipStream_t stream) {
    const RotG4KVCacheFormat fmt{4u, 4u, 16u};
    auto kv_res = PagedKVPool::create(
        arena, 12u, kPageTokens, kLayers, kKvHeads, kHeadDim,
        KVCacheDType::ROTG4, fmt, 32u, 256u, 32u);
    auto gdn_res = GdnStatePool::create(
        arena, 8u, GdnStatePoolLayout::make(2u, 8u, 3u, 2u, 4u, 4u));
    auto slots_res = SequenceSlotPool::create(arena, 8u, 64u);
    auto codec_res = ColdPageCodec::create(16u, ColdPageCodec::SinkStorage::Separate);
    check(kv_res.ok() && gdn_res.ok() && slots_res.ok() && codec_res.ok(),
          "tiered prefix pools create");
    if (!kv_res.ok() || !gdn_res.ok() || !slots_res.ok() || !codec_res.ok()) return;

    PagedKVPool kv = kv_res.release();
    GdnStatePool gdn = gdn_res.release();
    SequenceSlotPool slots = slots_res.release();
    ColdPageCodec codec = codec_res.release();

    PrefixStateBindings bindings;
    bindings.kv = &kv;
    bindings.gdn = &gdn;

    PrefixCacheConfig cfg;
    cfg.checkpoints = 8u;
    cfg.min_prefix_tokens = 32u;
    cfg.save_interval = 64u;
    auto cache_res = PrefixCache::create(arena, bindings, cfg);
    check(cache_res.ok(), "PrefixCache create on tiered KV pool");
    if (!cache_res.ok()) {
        (void)codec.shutdown();
        return;
    }
    PrefixCache cache = cache_res.release();

    auto seq_a_res = create_paged_sequence_state(slots, gdn, kv, 512u, stream);
    check(seq_a_res.ok(), "allocate seq_a");
    if (!seq_a_res.ok()) {
        (void)cache.shutdown();
        (void)codec.shutdown();
        return;
    }
    PagedSequenceState seq_a = seq_a_res.release();

    auto owned = kv.allocate();
    if (owned.ok()) {
        const PageId ids[] = {owned.value(), kv.num_pages()};
        const uint8_t ownership[] = {1u, 1u};
        check(!seq_a.append_pages(ids, ownership, stream).ok() && seq_a.block_table.empty() &&
              kv.sequence_refs(ids[0]) == 1u, "failed append preserves caller ownership");
        check(kv.release(ids[0]).ok(), "caller releases failed append once");
    } else {
        check(false, "allocate owned page");
    }
    auto sink = kv.allocate();
    auto v0 = kv.allocate();
    auto h0 = kv.allocate_host();
    auto v1 = kv.allocate();
    check(sink.ok() && v0.ok() && h0.ok() && v1.ok(), "allocate mixed tree pages");
    if (sink.ok() && v0.ok() && h0.ok() && v1.ok()) {
        const PageId ids[] = {sink.value(), v0.value(), h0.value(), v1.value()};
        const uint8_t ownership[] = {1u, 1u, 1u, 1u};
        check(kv.ensure_sink_page(ids[0], stream).ok(), "protect mixed tree prefix");
        check(seq_a.append_pages(ids, ownership, stream).ok(), "append mixed tree pages");
        std::vector<uint8_t> expected;
        check(write_pages_pattern(kv, codec, ids, 197u, expected, stream), "seed tree KV bytes");
        const auto view = shelf::state::make_paged_kv_rotg4_view(kv);
        const size_t stride = view.k_bytes_per_page + view.v_bytes_per_page;
        const uint32_t rows[] = {0u, 3u};
        check(shelf::runtime::gather_spec_kv_path(seq_a, 14u, rows, stream).code() ==
                  Status::Code::unsupported, "nonlinear gather cannot replace a protected row");
        for (uint32_t page : {1u, 2u}) {
            check(shelf::runtime::gather_spec_kv_path(
                      seq_a, page * kPageTokens + 14u, rows, stream).ok(), "gather across tier boundary");
            for (uint32_t layer = 0u; layer < kLayers; ++layer) {
                auto* dst = expected.data() + (page * kLayers + layer) * stride;
                auto* src = dst + kLayers * stride;
                const size_t kb = view.k_bytes_per_token, vb = view.v_bytes_per_token;
                std::memcpy(dst + 15u * kb, src + kb, kb);
                std::memcpy(dst + view.k_bytes_per_page + 15u * vb, src + view.k_bytes_per_page + vb, vb);
            }
            check(!kv.has_pending_host_epoch_updates() &&
                  verify_pages_pattern(kv, codec, ids, expected, stream), "tree gather bytes and epochs");
        }
        check(rollback_sequence_append(seq_a, 0u, stream).ok(), "rollback mixed tree pages");
    }
    const uint32_t prefix_pages = 8u;
    const uint32_t prefix_tokens = prefix_pages * kPageTokens;
    check(reserve_sequence_append(seq_a, prefix_tokens, stream).ok(), "reserve seq_a prefix");
    std::vector<uint8_t> prefix_bytes;
    check(write_pages_pattern(kv, codec, seq_a.block_table, 2026u, prefix_bytes, stream),
          "write seq_a prefix bytes");
    check(commit_sequence_append(seq_a, seq_a.request_handle(), prefix_tokens).ok(),
          "commit seq_a prefix");

    const auto tokens_a_full = make_tokens(320u, 100u);
    const std::vector<uint32_t> tokens_a_prefix(
        tokens_a_full.begin(), tokens_a_full.begin() + prefix_tokens);
    check(cache.save_input_boundary(seq_a, tokens_a_prefix, prefix_tokens, stream).ok(),
          "save_input_boundary on VRAM prefix pages");
    check(kv.has_page_migrator(), "PrefixCache registers page_migrator on tiered KV pool");

    bool all_initial_vram = true;
    for (PageId p : seq_a.block_table) {
        if (p >= kv.vram_num_pages()) all_initial_vram = false;
    }
    check(all_initial_vram, "initial 8 prefix pages live in VRAM");

    check(reserve_sequence_append(seq_a, 160u, stream).ok(),
          "grow seq_a beyond VRAM cap to trigger active cached-page eviction");
    check(commit_sequence_append(seq_a, seq_a.request_handle(), 160u).ok(),
          "commit seq_a grown tokens");

    uint32_t host_count_in_prefix = 0u;
    for (uint32_t i = 0u; i < prefix_pages; ++i) {
        if (seq_a.block_table[i] >= kv.vram_num_pages()) ++host_count_in_prefix;
    }
    check(host_count_in_prefix > 0u,
          "active VRAM->Host eviction migrated cached prefix pages to Host L2");
    check(verify_pages_pattern(
              kv, codec, std::span<const PageId>(seq_a.block_table.data(), prefix_pages),
              prefix_bytes, stream),
          "migrated seq_a prefix bytes remain bit-for-bit intact");

    auto seq_b_res = create_paged_sequence_state(slots, gdn, kv, 512u, stream);
    check(seq_b_res.ok(), "allocate seq_b");
    PagedSequenceState seq_b = seq_b_res.release();
    const PrefixHit hit_b = cache.lookup(tokens_a_full);
    check(hit_b.hit() && hit_b.state_position == prefix_tokens,
          "PrefixCache still hits after active VRAM->Host migration");
    check(cache.restore(hit_b.entry_id, seq_b, stream).ok(),
          "restore seq_b from migrated PrefixCache entry");
    check(seq_b.block_table.size() == prefix_pages, "seq_b restored exact page count");
    check(verify_pages_pattern(kv, codec, seq_b.block_table, prefix_bytes, stream),
          "seq_b restored pages match original bytes bit-for-bit");

    const uint32_t old_blocks_b = static_cast<uint32_t>(seq_b.block_table.size());
    check(reserve_sequence_append(seq_b, 48u, stream).ok(),
          "speculative reserve on shared prefix seq_b");
    bool shared_pages_unchanged = true;
    for (uint32_t i = 0u; i < prefix_pages; ++i) {
        if (seq_a.block_table[i] != seq_b.block_table[i]) shared_pages_unchanged = false;
    }
    check(shared_pages_unchanged,
          "shared prefix pages (seq_refs > 1) stay aligned across concurrent sequences");
    check(rollback_sequence_append(seq_b, old_blocks_b, stream).ok(),
          "speculative rollback on seq_b succeeds cleanly");
    check(seq_b.block_table.size() == old_blocks_b, "seq_b block_table restored after rollback");

    check(release_paged_sequence_state(seq_a, stream).ok(), "release seq_a");
    check(release_paged_sequence_state(seq_b, stream).ok(), "release seq_b");

    auto seq_c_res = create_paged_sequence_state(slots, gdn, kv, 512u, stream);
    check(seq_c_res.ok(), "allocate seq_c");
    PagedSequenceState seq_c = seq_c_res.release();
    check(reserve_sequence_append(seq_c, 160u, stream).ok(),
          "new unrelated seq_c triggers demote_cached_vram_pages");
    check(commit_sequence_append(seq_c, seq_c.request_handle(), 160u).ok(),
          "commit seq_c");

    const PrefixHit hit_after_demote = cache.lookup(tokens_a_full);
    check(hit_after_demote.hit() && hit_after_demote.state_position == prefix_tokens,
          "PrefixCache entry survives idle VRAM demotion to Host L2");

    auto seq_d_res = create_paged_sequence_state(slots, gdn, kv, 512u, stream);
    check(seq_d_res.ok(), "allocate seq_d");
    PagedSequenceState seq_d = seq_d_res.release();
    check(cache.restore(hit_after_demote.entry_id, seq_d, stream).ok(),
          "restore seq_d after idle demotion");
    check(verify_pages_pattern(kv, codec, seq_d.block_table, prefix_bytes, stream),
          "seq_d restored bytes match bit-for-bit after idle demotion");

    check(release_paged_sequence_state(seq_c, stream).ok(), "release seq_c");
    check(release_paged_sequence_state(seq_d, stream).ok(), "release seq_d");

    auto ring_res = create_paged_sequence_state(slots, gdn, kv, 256u, stream, 10u);
    check(ring_res.ok(), "ring sequence allocation demotes cached VRAM pages instead of OOM");
    if (ring_res.ok()) {
        PagedSequenceState ring_seq = ring_res.release();
        check(release_paged_sequence_state(ring_seq, stream).ok(), "release ring_seq");
    }

    check(cache.shutdown().ok(), "PrefixCache shutdown");
    check(!kv.has_page_migrator(), "PrefixCache shutdown clears page_migrator");
    check(kv.num_used_pages() == 0u, "all KV pages released (leases=0)");
    (void)codec.shutdown();
}

class MockRankSeq final : public PrefixSequence {
 public:
    explicit MockRankSeq(PagedKVPool& pool) : pool_(pool) {}
    PagedKVPool& kv_pool() override { return pool_; }
    uint32_t position() const override { return pos_; }
    std::span<const PageId> block_table() const override { return pages_; }
    Status append_pages(std::span<const PageId> p, std::span<const uint8_t> owned, hipStream_t) override {
        for (std::size_t i = 0; i < p.size(); ++i) {
            if (i >= owned.size() || owned[i] == 0u) {
                Status st = pool_.attach(p[i]);
                if (!st.ok()) return st;
            }
            pages_.push_back(p[i]);
        }
        return Status::make_ok();
    }
    Status commit_prefix(uint32_t tokens) override {
        pos_ = tokens;
        return Status::make_ok();
    }
    Status rollback_pages(uint32_t page_count, hipStream_t) override {
        if (page_count < pages_.size()) pages_.resize(page_count);
        return Status::make_ok();
    }
    std::vector<PageId> pages_;
    uint32_t pos_ = 0u;
 private:
    PagedKVPool& pool_;
};

class MockRankSet final : public PrefixSequenceSet {
 public:
    explicit MockRankSet(std::vector<MockRankSeq*> seqs) : seqs_(std::move(seqs)) {}
    uint32_t rank_count() const noexcept override { return static_cast<uint32_t>(seqs_.size()); }
    PrefixSequence& rank(uint32_t r) override { return *seqs_[r]; }
 private:
    std::vector<MockRankSeq*> seqs_;
};

void test_host_reclaim_and_multirank_migration(GpuArena& arena, hipStream_t stream) {
    const RotG4KVCacheFormat fmt{4u, 4u, 16u};
    auto p0_res = PagedKVPool::create(
        arena, 8u, kPageTokens, kLayers, kKvHeads, kHeadDim,
        KVCacheDType::ROTG4, fmt, 4u, 128u, 16u);
    auto p1_res = PagedKVPool::create(
        arena, 8u, kPageTokens, kLayers, kKvHeads, kHeadDim,
        KVCacheDType::ROTG4, fmt, 4u, 128u, 16u);
    check(p0_res.ok() && p1_res.ok(), "2-rank tiered KV pools create");
    if (!p0_res.ok() || !p1_res.ok()) return;
    PagedKVPool p0 = p0_res.release();
    PagedKVPool p1 = p1_res.release();

    PrefixKVConfig kv_cfg;
    kv_cfg.min_prefix_tokens = 16u;
    auto store_res = PrefixKVStore::create(arena, p0, {&p1}, kv_cfg);
    check(store_res.ok(), "PrefixKVStore::create with 2 tiered pools");
    if (!store_res.ok()) return;
    PrefixKVStore store = store_res.release();

    MockRankSeq s0(p0), s1(p1);
    for (uint32_t i = 0; i < 4u; ++i) {
        auto h0 = p0.allocate_host();
        auto h1 = p1.allocate_host();
        check(h0.ok() && h1.ok(), "allocate all 4 host pages on both ranks");
        if (!h0.ok() || !h1.ok()) return;
        s0.pages_.push_back(h0.value());
        s1.pages_.push_back(h1.value());
    }
    s0.pos_ = 64u;
    s1.pos_ = 64u;
    MockRankSet set({&s0, &s1});
    const auto toks = make_tokens(64u, 500u);
    auto ins = store.save(set, toks, 64u, 1u, stream);
    check(ins.ok(), "save 2-rank host-resident prefix");

    check(p0.release_many(s0.pages_).ok() && p1.release_many(s1.pages_).ok(),
          "release active seq refs so host pages become cached-only");
    check(p0.num_host_free_pages() == 0u && p0.num_vram_free_pages() == 8u,
          "rank 0 host free == 0 while VRAM free == 8");

    auto extra_h0 = p0.allocate_host();
    check(extra_h0.ok(),
          "allocate_host reclaims cached Host page via KVReclaimTarget::Host even when VRAM has free pages");
    if (extra_h0.ok()) check(p0.release(extra_h0.value()).ok(), "release reclaimed host page");

    s0.pages_.clear();
    s1.pages_.clear();
    for (uint32_t i = 0; i < 2u; ++i) {
        auto v0 = p0.allocate();
        auto v1 = p1.allocate();
        check(v0.ok() && v1.ok(), "allocate VRAM pages for 2-rank migration test");
        if (!v0.ok() || !v1.ok()) return;
        s0.pages_.push_back(v0.value());
        s1.pages_.push_back(v1.value());
    }
    s0.pos_ = 32u;
    s1.pos_ = 32u;
    const auto toks2 = make_tokens(32u, 900u);
    auto ins2 = store.save(set, toks2, 32u, 2u, stream);
    check(ins2.ok(), "save 2-rank VRAM prefix");

    check(!store.reclaim_pages(0u, 5u, shelf::state::KVReclaimTarget::Host).ok() &&
          store.lookup(toks2).hit(), "host pressure preserves unrelated VRAM entries");
    auto h0 = p0.allocate_host();
    auto h1 = p1.allocate_host();
    check(h0.ok() && h1.ok(), "allocate target host pages on both ranks");
    if (h0.ok() && h1.ok()) {
        std::pair<PageId, PageId> pair0{s0.pages_[0], h0.value()};
        std::pair<PageId, PageId> pair1{s1.pages_[0], h1.value()};
        check(p0.evict_pages_to_host(std::span<const std::pair<PageId, PageId>>(&pair0, 1u), stream).ok(),
              "rank 0 evict_pages_to_host");
        check(p1.evict_pages_to_host(std::span<const std::pair<PageId, PageId>>(&pair1, 1u), stream).ok(),
              "rank 1 evict_pages_to_host");
        check(p0.migrate_active_cache_refs(s0.pages_[0], h0.value()).ok(),
              "rank 0 migrate_active_cache_refs");
        check(p1.migrate_active_cache_refs(s1.pages_[0], h1.value()).ok(),
              "rank 1 migrate_active_cache_refs");
        check(p0.release(s0.pages_[0]).ok() && p1.release(s1.pages_[0]).ok(),
              "release old VRAM pages");
        s0.pages_[0] = h0.value();
        s1.pages_[0] = h1.value();
    }

    MockRankSeq dst0(p0), dst1(p1);
    MockRankSet dst_set({&dst0, &dst1});
    const PrefixKVHit hit2 = store.lookup(toks2);
    check(hit2.hit(), "2-rank lookup hits after both ranks migrated page 0");
    check(store.restore_pages(hit2, dst_set, stream).ok(), "2-rank restore_pages succeeds");
    check(dst0.pages_.size() == 2u && dst1.pages_.size() == 2u &&
          dst0.pages_[0] == s0.pages_[0] && dst1.pages_[0] == s1.pages_[0],
          "2-rank restore returns migrated Host page IDs on both ranks");

    check(p0.release_many(s0.pages_).ok() && p1.release_many(s1.pages_).ok(), "release src");
    check(p0.release_many(dst0.pages_).ok() && p1.release_many(dst1.pages_).ok(), "release dst");
    check(!store.reclaim_pages(0u, 5u, shelf::state::KVReclaimTarget::Host).ok(),
          "impossible host reclamation fails");
    check(store.shutdown().ok(), "2-rank store shutdown");
    check(p0.num_used_pages() == 0u && p1.num_used_pages() == 0u,
          "2-rank pools have zero leaked pages after shutdown");
}

void test_tiered_kv_tier_l2_l3_roundtrip(GpuArena& arena, hipStream_t stream) {
    if (!KvTierAdapter::is_compiled_in()) {
        return;
    }
    const std::string l3_dir =
        "/tmp/shelf-a302-unit-l3-" + std::to_string(static_cast<unsigned long>(getpid()));
    const std::string model_dir = l3_dir + "/model";
    std::error_code ec;
    std::filesystem::remove_all(l3_dir, ec);
    std::filesystem::create_directories(model_dir, ec);
    {
        std::ofstream f(model_dir + "/config.json");
        f << "{}";
    }

    const RotG4KVCacheFormat fmt{4u, 4u, 16u};
    auto kv_res = PagedKVPool::create(
        arena, 12u, kPageTokens, kLayers, kKvHeads, kHeadDim,
        KVCacheDType::ROTG4, fmt, 32u, 256u, 32u);
    auto gdn_res = GdnStatePool::create(
        arena, 8u, GdnStatePoolLayout::make(2u, 8u, 3u, 2u, 4u, 4u));
    auto slots_res = SequenceSlotPool::create(arena, 8u, 64u);
    auto codec_res = ColdPageCodec::create(16u, ColdPageCodec::SinkStorage::Separate);
    check(kv_res.ok() && gdn_res.ok() && slots_res.ok() && codec_res.ok(),
          "L2/L3 tiered pools create");
    if (!kv_res.ok() || !gdn_res.ok() || !slots_res.ok() || !codec_res.ok()) {
        std::filesystem::remove_all(l3_dir, ec);
        return;
    }
    PagedKVPool kv = kv_res.release();
    GdnStatePool gdn = gdn_res.release();
    SequenceSlotPool slots = slots_res.release();
    ColdPageCodec codec = codec_res.release();

    PrefixStateBindings bindings;
    bindings.kv = &kv;
    bindings.gdn = &gdn;

    PrefixCacheConfig cfg;
    cfg.checkpoints = 4u;
    cfg.min_prefix_tokens = 32u;
    cfg.kv_tier_dir = l3_dir + "/tier";
    cfg.model_dir = model_dir;
    cfg.kv_tier_l2_bytes = 64ull * 1024ull * 1024ull;
    cfg.kv_tier_l3_bytes = 256ull * 1024ull * 1024ull;
    cfg.kv_tier_cleanup_l3_on_drop = true;

    auto cache_res = PrefixCache::create(arena, bindings, cfg);
    check(cache_res.ok(), "PrefixCache create with kv-tier L2/L3 on tiered KV pool");
    if (!cache_res.ok()) {
        (void)codec.shutdown();
        std::filesystem::remove_all(l3_dir, ec);
        return;
    }
    PrefixCache cache = cache_res.release();

    auto seq_res = create_paged_sequence_state(slots, gdn, kv, 512u, stream);
    check(seq_res.ok(), "L2/L3 allocate source seq");
    PagedSequenceState seq = seq_res.release();

    const uint32_t num_pages = 16u;
    const uint32_t num_tokens = num_pages * kPageTokens;
    check(reserve_sequence_append(seq, num_tokens, stream).ok(),
          "L2/L3 reserve 16 pages (> 12 VRAM cap)");
    std::vector<uint8_t> expected_bytes;
    check(write_pages_pattern(kv, codec, seq.block_table, 7777u, expected_bytes, stream),
          "L2/L3 write mixed VRAM + Host L2 bytes");
    std::vector<uint8_t> keys(kv.sink_plane_bytes()), values(keys.size());
    fill_pattern(keys, 1547u);
    fill_pattern(values, 2477u);
    check(kv.load_sink(seq.block_table, keys, values, stream).ok(), "seed protected KV");
    check(commit_sequence_append(seq, seq.request_handle(), num_tokens).ok(),
          "L2/L3 commit 16 pages");

    const auto tokens = make_tokens(num_tokens, 3000u);
    const auto lookup_tokens = make_tokens(num_tokens + 16u, 3000u);
    check(cache.save_input_boundary(seq, tokens, num_tokens, stream).ok(),
          "L2/L3 save_input_boundary offloads mixed VRAM + Host L2 pages");
    check(release_paged_sequence_state(seq, stream).ok(), "L2/L3 release source seq");

    check(cache.evict_all_hot(stream).ok(), "L2/L3 evict_all_hot");
    for (const auto* plane : {&kv.k_sink_pool(), &kv.v_sink_pool()})
        check(hipMemsetAsync(plane->data<void>(), 0, plane->dim(0) * sizeof(uint16_t), stream) == hipSuccess,
              "clear released sink slots");
    auto drained = cache.drain_tier_l2_to_l3();
    check(drained.ok(), "L2/L3 drain_tier_l2_to_l3");

    const PrefixHit tier_hit = cache.lookup(lookup_tokens);
    check(tier_hit.hit() && tier_hit.state_position == num_tokens,
          "L2/L3 lookup hits L3 SSD");

    auto dst_res = create_paged_sequence_state(slots, gdn, kv, 512u, stream);
    check(dst_res.ok(), "L2/L3 allocate dst seq");
    PagedSequenceState dst = dst_res.release();
    uint8_t source_tier = 0u;
    auto restored = cache.try_restore(tier_hit.entry_id, dst, stream, nullptr, &source_tier);
    check(restored.ok() && restored.value(), "L2/L3 restore from tier succeeds");
    check(source_tier == 3u, "L2/L3 restore reports L3 source tier");
    check(dst.block_table.size() == num_pages, "L2/L3 restored 16 pages");

    uint32_t dst_vram = 0u;
    uint32_t dst_host = 0u;
    for (PageId p : dst.block_table) {
        if (p < kv.vram_num_pages()) ++dst_vram;
        else ++dst_host;
    }
    check(dst_vram > 0u && dst_host > 0u,
          "L2/L3 tiered restore places Sink/Tail in VRAM and Middle directly in Host L2");
    check(verify_pages_pattern(kv, codec, dst.block_table, expected_bytes, stream),
          "L2/L3 restored bytes match original bit-for-bit");

    std::vector<uint8_t> got_keys(keys.size()), got_values(values.size());
    check(kv.save_sink(dst.block_table, got_keys, got_values, stream).ok() &&
          hipStreamSynchronize(stream) == hipSuccess && keys == got_keys && values == got_values,
          "L3 restores FP16 sink K/V across all layers");
    check(release_paged_sequence_state(dst, stream).ok(), "L2/L3 release dst seq");
    auto tier_stats = cache.kv_tier_stats();
    check(tier_stats.ok() && tier_stats.value().active_leases == 0u,
          "L2/L3 active_leases == 0 after restore and release");

    check(cache.shutdown().ok(), "L2/L3 PrefixCache shutdown");
    check(kv.num_used_pages() == 0u, "L2/L3 zero leaked KV pages");
    (void)codec.shutdown();
    std::filesystem::remove_all(l3_dir, ec);
}

}

int main() {
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    auto arena_res = GpuArena::create(0, 128ull * 1024ull * 1024ull);
    if (!arena_res.ok()) {
        std::printf("SKIP: arena (%s)\n", arena_res.status().message().c_str());
        return 77;
    }
    GpuArena arena = arena_res.release();

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipStreamCreate\n");
        return 1;
    }

    test_cold_page_codec_mixed_tiered(arena, stream);
    test_tiered_prefix_migration_demotion_branching_rollback(arena, stream);
    test_host_reclaim_and_multirank_migration(arena, stream);
    test_tiered_kv_tier_l2_l3_roundtrip(arena, stream);

    check(arena.shutdown().ok(), "arena shutdown");
    (void)hipStreamDestroy(stream);

    std::printf("test_a302_tiered_prefix_gpu: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
