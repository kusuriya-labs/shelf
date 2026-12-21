#include <shelf/runtime/prefix_cache.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/kernels/fused/moe/persistent_m1.h>
#include <shelf/runtime/tp/sequence_mirrors.h>
#include <shelf/models/qwen4/exp/tp_rank_model.h>
#include "support/qwen4_config_fixture.h"
#include "support/temp_dir.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <sys/mman.h>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(std::is_same_v<shelf::state::PageId, shelf::state::PageId>);
static_assert(std::is_same_v<shelf::state::SequenceSlotId, shelf::state::SequenceSlotId>);
static_assert(shelf::state::PageId{42} == 42);
static_assert(shelf::state::SequenceSlotId{7} == 7);
static_assert(std::is_unsigned_v<shelf::state::PageId>);
static_assert(std::is_unsigned_v<shelf::state::SequenceSlotId>);
static_assert(shelf::state::kInvalidPageId == std::numeric_limits<shelf::state::PageId>::max());
static_assert(shelf::state::kInvalidSlot == std::numeric_limits<shelf::state::SequenceSlotId>::max());
static_assert(shelf::state::kInvalidPageId != 0);
static_assert(shelf::state::kInvalidSlot != 0);

namespace {
using namespace shelf;
using namespace shelf::state;
using namespace shelf::inference::prefix;
using gpu::GpuArena;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class T> T take(Result<T> result) {
    require(result.ok(), result.status().message().c_str());
    return result.release();
}

std::map<void*, size_t> allocations;
bool fail_sync = false, fail_copy_back = false;
bool fail_device = false, fail_upload = false, defer_transfers = false;
int unmap_failures = 0, release_failures = 0, free_failures = 0;
int unmaps = 0, releases = 0, frees = 0;
void* memset_destination;
size_t memset_bytes;
std::vector<std::function<void()>> queue;
std::map<hipEvent_t, std::size_t> event_marks;
uintptr_t next_event_id = 1u;
const void* pack_kernel = nullptr;

void flush_queue_prefix(std::size_t count) {
    const std::size_t n = std::min(count, queue.size());
    for (std::size_t i = 0u; i < n; ++i) queue[i]();
    queue.erase(queue.begin(), queue.begin() + static_cast<std::ptrdiff_t>(n));
    for (auto& [ev, mark] : event_marks) {
        mark = mark > n ? mark - n : 0u;
    }
}

void flush_queue() {
    flush_queue_prefix(queue.size());
}

void test_arena() {
    auto src = take(GpuArena::create(0, 1024));
    take(src.allocate_aligned(256, 256));
    auto dst = take(GpuArena::create(0, 512));
    dst = std::move(src);
    require(src.is_shutdown() && dst.used() == 256, "move live allocation");
    take(dst.allocate_aligned(128, 128));
    require(dst.shutdown().ok(), "ordinary shutdown");
    GpuArena closed(std::move(dst));
    require(closed.is_shutdown() && !closed.allocate_aligned(1, 1).ok(), "move closed arena");

    setenv("SHELF_ARENA_VMM", "1", 1);
    auto vmm = take(GpuArena::create(0, 512ull << 20));
    take(vmm.allocate_aligned(256ull << 20, 1));
    take(vmm.allocate_aligned(256ull << 20, 1));
    fail_device = true;
    require(!vmm.shutdown().ok() && unmaps == 0, "failed device switch keeps ownership");
    fail_device = false;
    unmap_failures = release_failures = free_failures = 1;
    auto first = vmm.shutdown();
    require(!first.ok() && first.message().find("hipMemUnmap") != std::string::npos &&
            unmaps == 2 && releases == 1 && frees == 0, "first failure and independent cleanup");
    auto second = vmm.shutdown();
    require(!second.ok() && second.message().find("hipMemAddressFree") != std::string::npos &&
            unmaps == 3 && releases == 3 && frees == 1, "retry only unfinished operations");
    require(vmm.shutdown().ok() && frees == 2 && releases == 3 && unmaps == 3, "retry VA free");
    unsetenv("SHELF_ARENA_VMM");
}

void test_layout() {
    auto arena = take(GpuArena::create(0, 52ull << 30));
    const auto layout = GdnStatePoolLayout::make(1, 8, 1, 1, 65536, 65536);
    auto gdn = take(GdnStatePool::create(arena, 2, layout));
    auto view = gdn.device_view();
    const uint64_t stride = uint64_t{1} << 32;
    auto* second = view.recurrent_base + stride;
    require(view.recurrent_slot_stride == stride && gdn.initialize(1, nullptr).ok() &&
            memset_destination == second && memset_bytes == stride * sizeof(GdnStateScalar),
            "wide initialization stride");
    require(gdn.reset(1, nullptr).ok() && memset_destination == second &&
            gdn.gdn_state(1, 0).recurrent_state.data<GdnStateScalar>() == second,
            "wide reset and tensor view");
    auto bad_layout = layout;
    bad_layout.num_gdn_states = UINT32_MAX;
    require(GdnStatePool::create(arena, 2, bad_layout).status().code() == Status::Code::overflow,
            "GDN allocation overflow before allocation");
    require(SequenceSlotPool::create(arena, 2, (1u << 31) + 1).status().code() == Status::Code::overflow,
            "block table device index overflow");
    auto slots = take(SequenceSlotPool::create(arena, 2, 1u << 31));
    const auto slot = take(slots.allocate_slot());
    auto row = slots.device_block_table(slot);
    require(slots.clear_blocks(slot, (1u << 31) - 1, 1, nullptr).ok() &&
            memset_destination == row.data<uint32_t>() + ((1u << 31) - 1), "last valid block index");
    require(slots.set_block(slot, (1u << 31) - 1, 17, nullptr).ok() &&
            row.data<uint32_t>()[(1u << 31) - 1] == 17, "wide single-block update");
    for (auto dtype : {KVCacheDType::BF16, KVCacheDType::FP8_E4M3, KVCacheDType::ROTG4}) {
        auto kv = PagedKVPool::create(arena, 1u << 24, 2, 2, 1, 256, dtype);
        require(kv.status().code() == Status::Code::overflow, "layer stride overflow");
    }
    auto sink = PagedKVPool::create(arena, 64, 16, 1, 20000, 256, KVCacheDType::ROTG4);
    require(sink.status().code() == Status::Code::overflow, "sink stride overflow");
}

void test_ring_and_release() {
    auto arena = take(GpuArena::create(0, 4u << 20));
    auto kv = take(PagedKVPool::create(arena, 2, 1, 1, 1, 1));
    auto slots = take(SequenceSlotPool::create(arena, 1, 3));
    auto gdn = take(GdnStatePool::create(arena, 1, {}));
    auto ring = [&](uint32_t size) { return create_paged_sequence_state(slots, gdn, kv, 3, nullptr, size); };
    require(!ring(3).ok(), "oversized ring");
    const auto held = take(kv.allocate());
    require(!kv.has_shared_pages() && kv.attach(held).ok() && kv.has_shared_pages() &&
            kv.sequence_refs(held) == 2 && kv.release(held).ok() && !kv.has_shared_pages(),
            "physical sharing follows sequence ownership");
    require(!ring(2).ok() && kv.num_truly_free_pages() == 1 && gdn.num_used_slots() == 0 &&
            slots.num_used_slots() == 0, "partial ring allocation rollback");
    require(kv.release(held).ok(), "release held page");
    fail_upload = true;
    require(!ring(2).ok() && kv.num_truly_free_pages() == 2 && gdn.num_used_slots() == 0 &&
            slots.num_used_slots() == 0, "upload failure rollback");
    auto seq = take(ring(2));
    fail_sync = true;
    require(!release_paged_sequence_state(seq, nullptr).ok() && !seq.is_usable() &&
            slots.num_used_slots() == 1 && gdn.num_used_slots() == 1 &&
            kv.num_truly_free_pages() == 0, "failed drain retains all owners for retry");
    require(seq.slot == 0 && release_paged_sequence_state(seq, nullptr).ok(), "reacquire same ring slot");

    auto large = take(PagedKVPool::create(arena, 65536, 1, 1, 1, 1));
    std::vector<PageId> pages;
    for (size_t i = 0; i < large.num_pages(); ++i) pages.push_back(take(large.allocate()));
    std::sort(pages.begin(), pages.end());
    require(!large.release_many({pages[1], pages[0], pages[1]}).ok() &&
            !large.release_many({pages[1], pages[1]}).ok() && large.num_truly_free_pages() == 0,
            "duplicate releases are atomic");
    require(large.release_many(pages).ok() && large.num_truly_free_pages() == pages.size(),
            "release sorted long context");
}

class SampleBatch final : public runtime::TpBatchHook {
public:
    explicit SampleBatch(gpu::Tensor storage) : sampled(std::move(storage)) {}
    Status on_sequence_created(const PagedSequenceState&) override { return Status::make_ok(); }
    Status on_sequence_released(const PagedSequenceState&) override {
        ++release_calls;
        if (std::exchange(fail_release, false)) return Status::invalid_state("mirror release", __FILE__, __LINE__);
        return Status::make_ok();
    }
    Result<runtime::BatchExecutionOutput> on_execute(const scheduling::ScheduledBatch& batch) override {
        runtime::BatchExecutionOutput out;
        for (const auto& req : batch.requests) {
            auto st = reserve_sequence_append(*req.sequence, req.num_tokens, nullptr);
            if (!st.ok()) return st;
            st = commit_sequence_append(*req.sequence, req.handle, req.num_tokens);
            if (!st.ok()) return st;
            sampled.data<int32_t>()[out.num_outputs++] = req.sequence->slot == invalid_slot ? -1 : 5;
        }
        out.sampled_tokens = sampled;
        return out;
    }
    Result<runtime::BatchExecutionOutput> on_execute(const scheduling::ScheduledBatch& batch,
                                                       const runtime::ExecuteBatchOptions*) override {
        return on_execute(batch);
    }
    gpu::Tensor sampled;
    uint32_t invalid_slot = kInvalidSlot;
    bool fail_release = false;
    int release_calls = 0;
};

void test_tables() {
    shelf_test::ScopedTempDir temp_dir("shelf-rank-models-");
    require(temp_dir.ok(), "model test directory");
    const std::filesystem::path& root = temp_dir.path();
    require(shelf_test::write_text_file(root / "config.json", shelf_test::make_qwen4_35b_config_json()),
            "write qwen4 config");
    auto make_vocab = [&](const char* name, int size) {
        const auto dir = root / name;
        require(shelf_test::write_text_file(dir / "config.json", nlohmann::json{{"vocab_size", size}}.dump()),
                "write vocab config");
        require(shelf_test::write_text_file(dir / "tokenizer.json", R"({"model":{"type":"BPE","vocab":{"one":0}}})"),
                "write tokenizer");
        return take(runtime::acquire_ja_langmix_tables(dir.string(), {0}));
    };
    auto a = make_vocab("first", 3);
    auto b = make_vocab("second", 5);
    {
        runtime::ScopedJaLangMixTables bind(a);
        auto* first = runtime::ja_langmix_device_classes_for_device(0);
        require(first && runtime::ja_langmix_device_vocab_size() == 3, "first model table");
        {
            runtime::ScopedJaLangMixTables other(b);
            require(first != runtime::ja_langmix_device_classes_for_device(0) &&
                    runtime::ja_langmix_device_vocab_size() == 5, "different model on the same device");
            a.reset();
        }
        require(first == runtime::ja_langmix_device_classes_for_device(0), "outer session retains its table");
    }
}

void test_registration_rollback() {
    auto arena = take(GpuArena::create(0, 4u << 20));
    auto kv = take(PagedKVPool::create(arena, 16, 1, 1, 1, 1));
    auto slots0 = take(SequenceSlotPool::create(arena, 1, 4));
    auto slots1 = take(SequenceSlotPool::create(arena, 1, 4));
    auto slots2 = take(SequenceSlotPool::create(arena, 1, 4));
    auto slots3 = take(SequenceSlotPool::create(arena, 1, 4));
    auto g0 = take(GdnStatePool::create(arena, 1, {}));
    auto g1 = take(GdnStatePool::create(arena, 1, {}));
    auto g2 = take(GdnStatePool::create(arena, 1, {}));
    auto g3 = take(GdnStatePool::create(arena, 1, {}));
    auto leader = take(create_paged_sequence_state(slots0, g0, kv, 4, nullptr));
    auto busy = take(slots2.allocate_handle());
    SampleBatch child({});
    runtime::MirrorRankPools ranks[] = {{0, nullptr, slots0, g0, kv, &child},
                                        {0, nullptr, slots1, g1, kv, &child},
                                        {0, nullptr, slots2, g2, kv},
                                        {0, nullptr, slots3, g3, kv}};
    runtime::SequenceMirrorMap mirrors;
    child.fail_release = true;
    require(!runtime::register_sequence_mirrors(mirrors, ranks, leader).ok() && mirrors.size() == 1 &&
            slots1.num_used_slots() == 1 && child.release_calls == 2, "partial rollback retains failed child");
    require(runtime::release_sequence_mirrors(mirrors, ranks, leader).ok() && mirrors.empty() &&
            slots1.num_used_slots() == 0 && child.release_calls == 3, "retry releases remaining child and mirror");
    require(slots2.release_handle(busy).ok(), "release unavailable rank");
    leader.has_multimodal = true;
    leader.mrope_delta = -2;
    require(runtime::register_sequence_mirrors(mirrors, ranks, leader).ok(), "register again using original handle");
    auto& states = mirrors.at(runtime::request_handle_key(leader.request_handle())).states;
    for (const auto& replica : states) {
        require(replica.has_multimodal && replica.mrope_delta == -2, "multimodal metadata on every TP rank");
    }
    require(states.size() == 3 && states[0].generation != leader.generation, "independent mirror generation");
    require(runtime::release_sequence_mirrors(mirrors, ranks, leader).ok() &&
            release_paged_sequence_state(leader, nullptr).ok(), "all registration resources released");
}

void test_batch_cleanup() {
    auto arena = take(GpuArena::create(0, 4u << 20));
    auto kv = take(PagedKVPool::create(arena, 16, 1, 1, 1, 1));
    auto slots = take(SequenceSlotPool::create(arena, 2, 8));
    auto gdn = take(GdnStatePool::create(arena, 2, {}));
    auto backing = take(arena.allocate_aligned(8, 128));
    SampleBatch hook(take(gpu::Tensor::create<int32_t>(backing, {2}, {1})));
    runtime::Executor executor;
    int32_t staging[2];
    executor.host_sampled_staging = staging;
    executor.host_sampled_staging_bytes = sizeof(staging);
    runtime::ContinuousBatcherConfig config;
    config.max_num_batched_tokens = config.max_seq_len = 8;
    config.max_scheduled_requests = 2;
    config.page_tokens = 1;
    runtime::ContinuousBatcher batcher(executor, slots, gdn, kv, config, nullptr);
    batcher.set_tp_batch_hook(&hook);
    auto first = take(batcher.submit({1}, 3));
    auto second = take(batcher.submit({2}, 3));
    fail_copy_back = true;
    require(!batcher.step().ok(), "copy failure propagates");
    for (auto id : {first, second}) {
        require(batcher.request(id)->finish_reason == runtime::FinishReason::Error &&
                batcher.retire(id).ok(), "uncommitted output quarantined");
    }
    first = take(batcher.submit({1}, 3));
    second = take(batcher.submit({2}, 3));
    take(batcher.step());
    hook.invalid_slot = batcher.request(second)->sequence.slot;
    require(!batcher.step().ok() && batcher.request(first)->generated_tokens == 2 &&
            batcher.request(first)->state == runtime::RequestState::Active &&
            batcher.request(second)->finish_reason == runtime::FinishReason::Error,
            "commit error preserves completed requests and isolates the remainder");
    require(batcher.retire(second).ok(), "retire isolated request");
    hook.fail_release = true;
    require(!batcher.cancel(first).ok() && !batcher.retire(first).ok(), "mirror failure prevents retirement");
    fail_sync = true;
    require(!batcher.cancel(first).ok() && !batcher.retire(first).ok() && slots.num_used_slots() == 1,
            "local drain failure preserves the slot and claim");
    int releases = hook.release_calls;
    require(batcher.cancel(first).ok() && batcher.retire(first).ok() && releases == hook.release_calls &&
            kv.num_used_pages() == 0 && slots.num_used_slots() == 0 && gdn.num_used_slots() == 0,
            "cleanup retry releases only remaining resources");
    executor.host_sampled_staging = nullptr;
}

class OnePage : public PrefixSequence, public PrefixSequenceSet {
 public:
    explicit OnePage(PagedKVPool& pool) : pool_(pool), page_(take(pool.allocate())) {}
    uint32_t rank_count() const override { return 1; }
    PrefixSequence& rank(uint32_t) override { return *this; }
    PagedKVPool& kv_pool() override { return pool_; }
    uint32_t position() const override { return 1; }
    std::span<const PageId> block_table() const override { return {&page_, 1}; }
    Status append_pages(std::span<const PageId>, std::span<const uint8_t>, hipStream_t) override { std::abort(); }
    Status commit_prefix(uint32_t) override { std::abort(); }
    Status rollback_pages(uint32_t, hipStream_t) override { std::abort(); }
    PagedKVPool& pool_;
    PageId page_;
};

void test_prefix() {
    auto arena = take(GpuArena::create(0, 1u << 20));
    auto a = take(PagedKVPool::create(arena, 1, 1, 1, 1, 1));
    auto b = take(PagedKVPool::create(arena, 1, 1, 1, 1, 1));
    const std::vector<uint32_t> tokens{42};
    {
        auto original = take(PrefixKVStore::create(arena, a, {}, {1, 2}));
        OnePage seq(a);
        take(original.save(seq, tokens, 1, 17, nullptr));
        require(a.release(seq.page_).ok(), "cache owns page");
        PrefixKVStore moved(std::move(original));
        auto target = take(PrefixKVStore::create(arena, b, {}, {1, 2}));
        target = std::move(moved);
        require(target.lookup(tokens).hit(), "moved prefix");
        auto reclaimed = take(a.allocate());
        require(!target.lookup(tokens).hit() && a.release(reclaimed).ok(), "moved reclaimer releases page");
    }
    auto gdn = take(GdnStatePool::create(arena, 1, {}));
    auto slots = take(SequenceSlotPool::create(arena, 1, 1));
    runtime::PrefixCacheConfig cfg;
    cfg.min_prefix_tokens = 1;
    auto populated = [&](PagedKVPool& pool) {
        auto cache = take(runtime::PrefixCache::create(arena, {&pool, &gdn}, cfg));
        auto seq = take(create_paged_sequence_state(slots, gdn, pool, 1, nullptr, 1));
        seq.position = 1;
        require(cache.save_input_boundary(seq, tokens, 1, nullptr).ok() && cache.lookup(tokens).hit(),
                "populated cache");
        require(release_paged_sequence_state(seq, nullptr).ok(), "release cached sequence");
        return cache;
    };
    auto dst = populated(a);
    auto src = populated(b);
    dst = std::move(src);
    require(a.num_truly_free_pages() == 1 && dst.lookup(tokens).hit(), "replace populated prefix cache");
    require(dst.shutdown().ok() && b.num_truly_free_pages() == 1, "release moved cache");
}

void test_shared_tier() {
    if (!runtime::KvTierAdapter::is_compiled_in()) return;
    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_prefix_models_");
    require(temp_dir.ok(), "tier fixture directory");
    const fs::path& root = temp_dir.path();
    fs::create_directory(root / "a");
    fs::create_directory(root / "b");
    std::ofstream(root / "a/model.safetensors") << "model A";
    std::ofstream(root / "b/model.safetensors") << "model B";
    auto arena = take(GpuArena::create(0, 1u << 20));
    auto kv = take(PagedKVPool::create(arena, 2, 16, 1, 1, 256));
    auto gdn = take(GdnStatePool::create(arena, 1, {}));
    auto slots = take(SequenceSlotPool::create(arena, 1, 1));
    runtime::KvTierAdapterConfig tier;
    tier.l3_dir = (root / "cache").string();
    tier.page_size_bytes = kv.bytes_per_page();
    tier.l1_capacity_bytes = tier.l2_capacity_bytes = tier.staging_pool_bytes = 4u << 20;
    tier.l3_capacity_bytes = 64u << 20;
    tier.l3_slab_size_bytes = 32u << 20;
    tier.two_hit_admission = false;
    tier.cleanup_l3_on_drop = true;
    runtime::PrefixCacheConfig config;
    config.shared_kv_tier = take(runtime::KvTierAdapter::create(tier, 16));
    config.min_prefix_tokens = 16;
    auto open = [&](const char* model) {
        config.model_dir = (root / model).string();
        return take(runtime::PrefixCache::create(arena, {&kv, &gdn}, config));
    };
    const std::vector<uint32_t> tokens(16, 42);
    {
        auto warm = open("a");
        auto seq = take(create_paged_sequence_state(slots, gdn, kv, 16, nullptr, 1));
        seq.position = 16;
        require(warm.save_input_boundary(seq, tokens, 16, nullptr).ok(), "write tier checkpoint");
        require(release_paged_sequence_state(seq, nullptr).ok(), "release warm sequence");
    }
    require(open("a").lookup(tokens).hit(), "reuse identical model in a fresh cache");
    require(!open("b").lookup(tokens).hit(), "different model misses shared checkpoint");
    config.spec_ring_bytes = 1;
    require(!open("a").lookup(tokens).hit(), "changed state layout misses shared checkpoint");
    config.shared_kv_tier.reset();
}

void test_codec() {
    auto arena = take(GpuArena::create(0, 4096));
    auto kv = take(PagedKVPool::create(arena, 4, 1, 1, 1, 1));
    auto codec = take(ColdPageCodec::create(1));
    auto* keys = kv.k_pool().data<bf16_t>();
    auto* values = kv.v_pool().data<bf16_t>();
    const uint16_t key = 0x3f80, value = 0x4040;
    std::memcpy(keys + 2, &key, sizeof(key));
    std::memcpy(values + 2, &value, sizeof(value));
    uint32_t packed{};
    const PageId pages[]{2, 3};
    defer_transfers = true;
    require(codec.pack_pages_device(kv, {pages, 1}, &packed, nullptr).ok(), "enqueue pack");
    require(codec.unpack_pages_device(kv, {pages + 1, 1}, &packed, nullptr).ok(), "enqueue unpack");
    require(codec.shutdown().ok(), "finish transfers");
    defer_transfers = false;
    require(std::memcmp(keys + 3, &key, sizeof(key)) == 0 &&
            std::memcmp(values + 3, &value, sizeof(value)) == 0,
            "successive transfers preserve source and destination page IDs");
}
}

extern "C" {
hipError_t hipDeviceGetPCIBusId(char*, int, int) { return hipErrorInvalidDevice; }
hipError_t hipGetDeviceCount(int* count) { *count = 1; return fail_device ? hipErrorUnknown : hipSuccess; }
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_t* props, int) {
    std::strcpy(props->gcnArchName, "gfx1201");
    return hipSuccess;
}
hipError_t hipGetDevice(int* device) { *device = 0; return hipSuccess; }
hipError_t hipMalloc(void** ptr, size_t bytes) {
    *ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (*ptr == MAP_FAILED) return hipErrorOutOfMemory;
    allocations[*ptr] = bytes;
    return hipSuccess;
}
hipError_t hipFree(void* ptr) {
    require(allocations.contains(ptr), "free known allocation");
    munmap(ptr, allocations.at(ptr));
    allocations.erase(ptr);
    return hipSuccess;
}
hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned) { return hipMalloc(ptr, bytes); }
hipError_t hipHostFree(void* ptr) { return hipFree(ptr); }
hipError_t hipMemsetAsync(void* ptr, int value, size_t bytes, hipStream_t) {
    memset_destination = ptr;
    memset_bytes = bytes;
    if (bytes < 4096) std::memset(ptr, value, bytes);
    return hipSuccess;
}
hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    if (kind == hipMemcpyDeviceToHost && std::exchange(fail_copy_back, false)) return hipErrorUnknown;
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
    if (std::exchange(fail_upload, false)) return hipErrorUnknown;
    if (defer_transfers) queue.emplace_back([=] { std::memcpy(dst, src, bytes); });
    else std::memcpy(dst, src, bytes);
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) {
    if (std::exchange(fail_sync, false)) return hipErrorUnknown;
    flush_queue();
    return hipSuccess;
}
hipError_t hipDeviceGetAttribute(int* out, hipDeviceAttribute_t, int) { *out = 1; return hipSuccess; }
hipError_t hipMemGetAllocationGranularity(size_t* out, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) {
    *out = 4096;
    return hipSuccess;
}
hipError_t hipMemAddressReserve(void** p, size_t n, size_t, void*, unsigned long long) { return hipMalloc(p, n); }
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* h, size_t, const hipMemAllocationProp*, unsigned long long) {
    *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(1);
    return hipSuccess;
}
hipError_t hipMemMap(void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) { return hipSuccess; }
hipError_t hipMemSetAccess(void*, size_t, const hipMemAccessDesc*, size_t) { return hipSuccess; }
hipError_t hipMemUnmap(void*, size_t) {
    ++unmaps;
    return unmap_failures-- > 0 ? hipErrorUnknown : hipSuccess;
}
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t) {
    ++releases;
    return release_failures-- > 0 ? hipErrorUnknown : hipSuccess;
}
hipError_t hipMemAddressFree(void* ptr, size_t) {
    ++frees;
    return free_failures-- > 0 ? hipErrorUnknown : hipFree(ptr);
}
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned) {
    *event = reinterpret_cast<hipEvent_t>(next_event_id++);
    event_marks[*event] = 0u;
    return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t event, hipStream_t) {
    require(event_marks.contains(event), "record known event");
    require(event_marks[event] == 0u, "previous event completed");
    event_marks[event] = queue.size();
    return hipSuccess;
}
hipError_t hipEventSynchronize(hipEvent_t event) {
    require(event_marks.contains(event), "sync known event");
    flush_queue_prefix(event_marks[event]);
    event_marks[event] = 0u;
    return hipSuccess;
}
hipError_t hipEventDestroy(hipEvent_t event) {
    event_marks.erase(event);
    return hipSuccess;
}
hipError_t __hipPushCallConfiguration(dim3, dim3, size_t, hipStream_t) { return hipSuccess; }
hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, hipStream_t* stream) {
    *grid = dim3(1);
    *block = dim3(256);
    *shared = 0;
    *stream = nullptr;
    return hipSuccess;
}
hipError_t hipLaunchKernel(const void* kernel, dim3, dim3, void** args, size_t, hipStream_t) {
    if (!pack_kernel) pack_kernel = kernel;
    const bool pack = kernel == pack_kernel;
    auto* packed = *static_cast<uint8_t**>(args[0]);
    auto* keys = *static_cast<uint8_t**>(args[1]);
    auto* values = *static_cast<uint8_t**>(args[2]);
    const auto* ids = *static_cast<const uint32_t**>(args[5]);
    const auto k_bytes = *static_cast<const uint32_t*>(args[7]);
    const auto v_bytes = *static_cast<const uint32_t*>(args[8]);
    queue.emplace_back([=] {
        auto* k = keys + *ids * k_bytes;
        auto* v = values + *ids * v_bytes;
        if (pack) {
            std::memcpy(packed, k, k_bytes);
            std::memcpy(packed + k_bytes, v, v_bytes);
        } else {
            std::memcpy(k, packed, k_bytes);
            std::memcpy(v, packed + k_bytes, v_bytes);
        }
    });
    if (!defer_transfers) flush_queue();
    return hipSuccess;
}
hipError_t hipGetLastError() { return hipSuccess; }
}

int main() try {
    unsetenv("SHELF_ARENA_VMM");
    bool launched = true;
    require(kernel::try_launch_moe_b1_persistent_m1({}, nullptr, launched) == hipSuccess && !launched,
            "non-cooperative device selects split MoE");
    test_arena();
    test_layout();
    test_ring_and_release();
    test_batch_cleanup();
    test_registration_rollback();
    test_tables();
    test_prefix();
    test_codec();
    test_shared_tier();
    require(allocations.empty(), "all test allocations released");
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
