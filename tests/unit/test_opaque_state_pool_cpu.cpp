#include <shelf/core/memory/arena.h>
#include <shelf/inference/state/opaque_state_pool.h>
#include <shelf/models/qwen35/state/gdn_slot_view.h>
#include <shelf/models/qwen4/state/gdn_slot_view.h>
#include <shelf/models/qwen4/state/ple_conv_slot_view.h>
#include <shelf/models/qwen4/state/qsa_slot_view.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <sys/mman.h>
#include <utility>
#include <vector>

namespace {

using namespace shelf;
using namespace shelf::state;
using gpu::GpuArena;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class T>
T take(Result<T> result) {
    require(result.ok(), result.status().message().c_str());
    return result.release();
}

std::map<void*, std::size_t> allocations;

void test_layout_validation() {
    const StateSlotSpec good[] = {
        {.channel_id = 1u, .bytes_per_slot = 300u, .alignment = 256u,
         .lifetime = StateLifetime::PerSequenceFixed, .prefix_cache_serializable = true},
        {.channel_id = 70u, .bytes_per_slot = 128u, .alignment = 512u,
         .lifetime = StateLifetime::PerSequenceFixed, .prefix_cache_serializable = false},
        {.channel_id = 3u, .bytes_per_slot = 64u, .alignment = 256u,
         .lifetime = StateLifetime::PerSequencePaged, .prefix_cache_serializable = true},
    };

    auto bad_max = OpaqueStatePool::compute_layout(good, 0u);
    require(bad_max.status().code() == Status::Code::invalid_argument, "reject zero max_sequences");

    const StateSlotSpec dup[] = {good[0], good[0]};
    auto bad_dup = OpaqueStatePool::compute_layout(dup, 4u);
    require(bad_dup.status().code() == Status::Code::invalid_argument, "reject duplicate channel_id");

    const StateSlotSpec bad_align[] = {
        {.channel_id = 1u, .bytes_per_slot = 64u, .alignment = 192u},
    };
    require(OpaqueStatePool::compute_layout(bad_align, 2u).status().code() ==
                Status::Code::invalid_argument,
            "reject non-power-of-two alignment");

    const StateSlotSpec overflow_spec[] = {
        {.channel_id = 1u, .bytes_per_slot = std::numeric_limits<std::uint64_t>::max() / 2u,
         .alignment = 256u},
    };
    require(OpaqueStatePool::compute_layout(overflow_spec, 4u).status().code() ==
                Status::Code::overflow,
            "reject slot total overflow");

    const auto layout = take(OpaqueStatePool::compute_layout(good, 4u));
    require(layout.channels.size() == 3u, "three channel entries");
    require(layout.max_alignment == 512u, "max alignment propagated");
    require(layout.channels[0].slot_stride_bytes == 512u, "aligned slot stride ch0");
    require(layout.channels[1].channel_offset_bytes % 512u == 0u, "512B aligned ch1");
    require(layout.channels[0].export_offset_bytes == 0u, "export offset ch0");
    require(layout.channels[2].export_offset_bytes == 512u, "export offset ch2 skips non-serializable");
    require(layout.prefix_cache_export_bytes == 768u, "aligned prefix export bytes");
    require(layout.total_bytes % 512u == 0u, "aligned pool total bytes");
}

void test_pool_lifecycle_and_transfers() {
    auto arena = take(GpuArena::create(0, 8u << 20));
    const StateSlotSpec specs[] = {
        {.channel_id = 1u, .bytes_per_slot = 512u, .alignment = 256u,
         .lifetime = StateLifetime::PerSequenceFixed, .prefix_cache_serializable = true},
        {.channel_id = 2u, .bytes_per_slot = 256u, .alignment = 256u,
         .lifetime = StateLifetime::PerSequenceFixed, .prefix_cache_serializable = false},
        {.channel_id = 96u, .bytes_per_slot = 384u, .alignment = 256u,
         .lifetime = StateLifetime::PerSequenceFixed, .prefix_cache_serializable = true},
    };

    auto pool = take(OpaqueStatePool::create(arena, specs, 4u));
    require(!pool.is_shutdown() && pool.max_sequences() == 4u && pool.num_used_slots() == 0u,
            "initial pool counters");
    require(!pool.slot_handle(1u, 0u).valid(), "unallocated slot handle invalid");
    require(pool.allocate(4u).code() == Status::Code::out_of_range, "allocate out of range");

    require(pool.allocate(0u).ok(), "allocate slot 0");
    require(pool.allocate(0u).code() == Status::Code::invalid_state, "double allocate rejected");
    require(pool.allocate(1u).ok(), "allocate slot 1");
    require(pool.num_used_slots() == 2u && pool.num_free_slots() == 2u, "used/free slot counts");

    const auto h0_ch1 = pool.slot_handle(1u, 0u);
    const auto h0_ch2 = pool.slot_handle(2u, 0u);
    const auto h0_ch96 = pool.slot_handle(96u, 0u);
    const auto h1_ch1 = pool.slot_handle(1u, 1u);
    const auto h1_ch2 = pool.slot_handle(2u, 1u);
    const auto h1_ch96 = pool.slot_handle(96u, 1u);
    require(h0_ch1.valid() && h0_ch2.valid() && h0_ch96.valid() && h1_ch1.valid(),
            "allocated handles valid");
    require(!pool.slot_handle(999u, 0u).valid(), "unknown channel returns invalid handle");
    require(reinterpret_cast<std::uintptr_t>(h0_ch1.device_ptr) % 256u == 0u, "slot aligned 256B");
    require(h0_ch1.device_ptr != h1_ch1.device_ptr, "distinct slot addresses");

    std::memset(h0_ch1.device_ptr, 0x3Au, h0_ch1.bytes);
    std::memset(h0_ch2.device_ptr, 0x5Bu, h0_ch2.bytes);
    std::memset(h0_ch96.device_ptr, 0x7Cu, h0_ch96.bytes);

    require(pool.copy_slot(1u, 0u, nullptr).ok(), "copy_slot 0 -> 1");
    require(std::memcmp(h0_ch1.device_ptr, h1_ch1.device_ptr, h0_ch1.bytes) == 0, "copied ch1");
    require(std::memcmp(h0_ch2.device_ptr, h1_ch2.device_ptr, h0_ch2.bytes) == 0, "copied ch2");
    require(std::memcmp(h0_ch96.device_ptr, h1_ch96.device_ptr, h0_ch96.bytes) == 0, "copied ch96");

    std::vector<std::uint8_t> host_buf(pool.prefix_cache_export_bytes(), 0u);
    require(pool.export_slot_to_host(0u, host_buf.data(), host_buf.size() - 1u, nullptr).code() ==
                Status::Code::invalid_argument,
            "reject short export buffer");
    require(pool.export_slot_to_host(0u, host_buf.data(), host_buf.size(), nullptr).ok(),
            "export slot 0");

    require(pool.reset_slot(1u, nullptr).ok(), "reset slot 1");
    for (std::size_t i = 0u; i < h1_ch1.bytes; ++i) {
        require(static_cast<const std::uint8_t*>(h1_ch1.device_ptr)[i] == 0u, "ch1 zeroed");
    }
    std::memset(h1_ch2.device_ptr, 0xEEu, h1_ch2.bytes);

    require(pool.import_slot_from_host(1u, host_buf.data(), host_buf.size(), nullptr).ok(),
            "import slot 1");
    require(std::memcmp(h0_ch1.device_ptr, h1_ch1.device_ptr, h0_ch1.bytes) == 0,
            "imported serializable ch1");
    require(std::memcmp(h0_ch96.device_ptr, h1_ch96.device_ptr, h0_ch96.bytes) == 0,
            "imported serializable ch96");
    require(static_cast<const std::uint8_t*>(h1_ch2.device_ptr)[0] == 0xEEu,
            "non-serializable ch2 preserved on import");

    std::memset(h0_ch1.device_ptr, 0x99u, 64u);
    require(pool.copy_slot_range(1u, 1u, 128u, 0u, 0u, 64u, nullptr).ok(), "copy_slot_range");
    require(std::memcmp(static_cast<const std::uint8_t*>(h1_ch1.device_ptr) + 128u,
                        h0_ch1.device_ptr, 64u) == 0,
            "copy_slot_range bytes match");
    require(pool.copy_slot_range(1u, 1u, 500u, 0u, 0u, 64u, nullptr).code() ==
                Status::Code::out_of_range,
            "copy_slot_range bounds checked");

    require(pool.reset_channel_slot(1u, 1u, nullptr).ok(), "reset_channel_slot");
    require(static_cast<const std::uint8_t*>(h1_ch1.device_ptr)[128u] == 0u, "ch1 reset");
    require(static_cast<const std::uint8_t*>(h1_ch96.device_ptr)[0] == 0x7Cu, "ch96 untouched");

    OpaqueStatePool moved = std::move(pool);
    require(pool.is_shutdown() && !moved.is_shutdown(), "move transfers live state");
    require(moved.release(0u).ok() && moved.release(1u).ok(), "release slots");
    require(moved.release(0u).code() == Status::Code::invalid_state, "double release rejected");
    require(moved.num_used_slots() == 0u, "all slots released");
    require(moved.shutdown().ok() && moved.is_shutdown(), "deterministic shutdown");
    require(moved.allocate(0u).code() == Status::Code::invalid_state,
            "allocate after shutdown rejected");
    require(arena.shutdown().ok(), "arena shutdown");
}

void test_model_slot_views() {
    auto arena = take(GpuArena::create(0, 16u << 20));
    const auto q35_gdn_layout = qwen35::GdnSlotLayout::make(2u, 12u, 4u, 4u, 16u, 16u);
    const auto q4_gdn_layout = qwen4::GdnSlotLayout::make(3u, 10u, 4u, 4u, 16u, 16u);
    const auto q4_qsa_int8_layout = qwen4::QsaSlotLayout{
        .num_qsa_states = 2u,
        .head_dim = 64u,
        .compress_ratio = 8u,
        .max_blocks = 32u,
        .coarse_group = 16u,
        .index_dtype = qwen4::QsaSlotIndexDType::INT8_SCALED,
        .include_pooled_index = true,
    };
    const auto q4_qsa_prefix_layout = qwen4::QsaSlotLayout{
        .num_qsa_states = 2u,
        .head_dim = 64u,
        .compress_ratio = 8u,
        .max_blocks = 32u,
        .coarse_group = 0u,
        .index_dtype = qwen4::QsaSlotIndexDType::BF16,
        .include_pooled_index = false,
    };
    const auto q4_ple_layout = qwen4::PleConvSlotLayout::make(2u, 128u);

    const StateSlotSpec specs[] = {
        q35_gdn_layout.make_slot_spec(1u, true),
        q4_gdn_layout.make_slot_spec(2u, true),
        q4_qsa_int8_layout.make_slot_spec(3u, true),
        q4_qsa_prefix_layout.make_slot_spec(4u, true),
        q4_ple_layout.make_slot_spec(5u, true),
    };

    auto pool = take(OpaqueStatePool::create(arena, specs, 2u));
    require(pool.allocate(0u).ok() && pool.allocate(1u).ok(), "allocate view slots");
    require(pool.reset_slot(0u, nullptr).ok(), "reset view slot 0");

    const auto q35_view = qwen35::GdnSlotView::from_handle(pool.slot_handle(1u, 0u), q35_gdn_layout);
    require(q35_view.valid() && q35_view.conv_dim_padded == 16u, "qwen35 GdnSlotView valid");
    require(reinterpret_cast<std::uintptr_t>(q35_view.conv_base) % 256u == 0u &&
                reinterpret_cast<std::uintptr_t>(q35_view.recurrent_base) % 256u == 0u,
            "qwen35 subplanes aligned");
    require(reinterpret_cast<const std::byte*>(q35_view.recurrent_base) >=
                reinterpret_cast<const std::byte*>(q35_view.conv_base) + q35_gdn_layout.conv_bytes(),
            "qwen35 conv and recurrent non-overlapping");

    const auto q4_gdn = qwen4::GdnSlotView::from_handle(pool.slot_handle(2u, 0u), q4_gdn_layout);
    require(q4_gdn.valid() && q4_gdn.recurrent_layer_ptr(2u) > q4_gdn.recurrent_layer_ptr(0u),
            "qwen4 GdnSlotView layer pointers");

    const auto q4_qsa = qwen4::QsaSlotView::from_handle(pool.slot_handle(3u, 0u), q4_qsa_int8_layout);
    require(q4_qsa.valid() && q4_qsa.pooled_base != nullptr &&
                q4_qsa.pooled_scales_base != nullptr && q4_qsa.coarse_base != nullptr &&
                q4_qsa.partial_base != nullptr && q4_qsa.pool_count_base != nullptr &&
                q4_qsa.partial_count_base == q4_qsa.pool_count_base + 1u,
            "qwen4 QsaSlotView int8 planes");

    const auto q4_qsa_prefix =
        qwen4::QsaSlotView::from_handle(pool.slot_handle(4u, 0u), q4_qsa_prefix_layout);
    require(q4_qsa_prefix.valid() && q4_qsa_prefix.pooled_base == nullptr &&
                q4_qsa_prefix.pooled_scales_base == nullptr && q4_qsa_prefix.coarse_base == nullptr &&
                q4_qsa_prefix.partial_base != nullptr,
            "qwen4 QsaSlotView prefix-capture planes");

    const auto q4_ple = qwen4::PleConvSlotView::from_handle(pool.slot_handle(5u, 0u), q4_ple_layout);
    require(q4_ple.valid() && q4_ple.history == qwen4::kPleConvSlotHistory &&
                q4_ple.layer_ptr(1u) == q4_ple.base + q4_ple.layer_stride,
            "qwen4 PleConvSlotView");

    q4_gdn.recurrent_layer_ptr(1u)[0] = 42.5f;
    q4_qsa.pool_count_base[0] = 7u;
    require(pool.copy_slot(1u, 0u, nullptr).ok(), "copy typed slot views");
    const auto q4_gdn_copy = qwen4::GdnSlotView::from_handle(pool.slot_handle(2u, 1u), q4_gdn_layout);
    const auto q4_qsa_copy = qwen4::QsaSlotView::from_handle(pool.slot_handle(3u, 1u), q4_qsa_int8_layout);
    require(q4_gdn_copy.recurrent_layer_ptr(1u)[0] == 42.5f && q4_qsa_copy.pool_count_base[0] == 7u,
            "copied typed slot contents match");

    require(pool.shutdown().ok(), "shutdown view pool");
    require(arena.shutdown().ok(), "shutdown view arena");
}

}

extern "C" {
hipError_t hipGetDeviceCount(int* count) {
    *count = 1;
    return hipSuccess;
}
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_t* props, int) {
    std::strcpy(props->gcnArchName, "gfx1201");
    return hipSuccess;
}
hipError_t hipGetDevice(int* device) {
    *device = 0;
    return hipSuccess;
}
hipError_t hipSetDevice(int) {
    return hipSuccess;
}
hipError_t hipDeviceGetAttribute(int* out, hipDeviceAttribute_t, int) {
    *out = 1;
    return hipSuccess;
}
hipError_t hipMalloc(void** ptr, std::size_t bytes) {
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
hipError_t hipMemsetAsync(void* ptr, int value, std::size_t bytes, hipStream_t) {
    std::memset(ptr, value, bytes);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, std::size_t bytes, hipMemcpyKind, hipStream_t) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}
}

int main() try {
    unsetenv("SHELF_ARENA_VMM");
    test_layout_validation();
    test_pool_lifecycle_and_transfers();
    test_model_slot_views();
    require(allocations.empty(), "all test allocations released");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "test_opaque_state_pool_cpu failed: %s\n", error.what());
    return 1;
}
