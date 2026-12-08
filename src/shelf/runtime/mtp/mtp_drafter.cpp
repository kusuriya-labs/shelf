#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/ple_prefetch_worker.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/kernels/fused/mtp_batch_ops.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/runtime/gdn_state_layout.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/runtime/spec_decode.h>
#include <shelf/runtime/spec_verify_options.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/runtime/kv_pages.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace shelf::runtime::mtp {

bool mtp_coarse_head_enabled() noexcept {
    if (::shelf::kernel::default_head_screen_mode() == ::shelf::kernel::HeadScreenMode::Off) {
        return false;
    }
    const char* value = std::getenv("SHELF_MTP_COARSE_HEAD");
    if (value == nullptr || value[0] == '\0') return true;
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "no") != 0;
}

kernel::KVCacheDType mtp_drafter_kv_dtype(
    kernel::KVCacheDType target_kv_dtype) noexcept {
    const char* env = std::getenv("SHELF_MTP_KV_DTYPE");
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "bf16") == 0) return kernel::KVCacheDType::BF16;
        if (std::strcmp(env, "fp8") == 0) return kernel::KVCacheDType::FP8_E4M3;
        if (std::strcmp(env, "rotg4") == 0) return kernel::KVCacheDType::ROTG4;
    }
    if (target_kv_dtype == kernel::KVCacheDType::ROTG4) {
        return kernel::KVCacheDType::FP8_E4M3;
    }
    return target_kv_dtype;
}

namespace {

constexpr uint32_t kMtpKvLayers = 1u;


bool mtp_wavefront_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SHELF_MTP_WAVEFRONT");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

bool mtp_fused_verify_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SHELF_MTP_FUSED_VERIFY");
        return value == nullptr || (value[0] != '\0' && value[0] != '0');
    }();
    return enabled;
}

uint32_t mtp_head_screen_hot() noexcept {
    const char* value = std::getenv("SHELF_MTP_COARSE_HEAD_KEEP");
    if (value == nullptr || value[0] == '\0') return ::shelf::kernel::default_head_screen_hot();
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (*value < '0' || *value > '9' || *end != '\0') return ::shelf::kernel::default_head_screen_hot();
    return parsed > ::shelf::kernel::kHeadScreenMaxHot
        ? ::shelf::kernel::kHeadScreenMaxHot
        : static_cast<uint32_t>(parsed);
}

bool mtp_adaptive_k_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("SHELF_MTP_ADAPTIVE_K");
        if (value == nullptr || value[0] == '\0') return true;
        return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
               std::strcmp(value, "no") != 0;
    }();
    return enabled;
}

bool mtp_draft0_graph_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("SHELF_MTP_DRAFT0_GRAPH");
        if (value == nullptr || value[0] == '\0') return true;
        return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
               std::strcmp(value, "no") != 0;
    }();
    return enabled;
}

hipError_t alloc_mapped_pinned_int32(std::size_t elems, int32_t*& host_out, int32_t*& dev_out) {
    host_out = nullptr;
    dev_out = nullptr;
    const std::size_t bytes = elems * sizeof(int32_t);
    hipError_t err = hipHostMalloc(
        reinterpret_cast<void**>(&host_out), bytes,
        hipHostMallocMapped | hipHostMallocCoherent);
    if (err != hipSuccess) {
        err = hipHostMalloc(
            reinterpret_cast<void**>(&host_out), bytes, hipHostMallocMapped);
    }
    if (err == hipSuccess) {
        void* dev_ptr = nullptr;
        if (hipHostGetDevicePointer(&dev_ptr, host_out, 0u) == hipSuccess && dev_ptr != nullptr) {
            dev_out = static_cast<int32_t*>(dev_ptr);
        }
        return hipSuccess;
    }
    return hipHostMalloc(reinterpret_cast<void**>(&host_out), bytes, hipHostMallocDefault);
}

uint32_t mtp_adaptive_threshold_env(const char* name, uint32_t fallback) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (*value < '0' || *value > '9' || *end != '\0' || parsed == 0ul ||
        parsed > UINT32_MAX) return fallback;
    return static_cast<uint32_t>(parsed);
}

struct DraftPipelineGuard {
    Executor& executor;
    hipStream_t stream;
    bool completed = false;

    ~DraftPipelineGuard() {
        if (!completed) {
            (void)hipStreamSynchronize(stream);
            executor.active_submission_id = 0u;
        }
    }
};

Status ensure_pinned_mask_staging(uint8_t* (&slots)[2], std::size_t& capacity,
                                  std::size_t required) {
    if (required == 0u || capacity >= required) return Status::make_ok();
    const std::size_t alloc_bytes = ((required + 4095u) / 4096u) * 4096u;
    uint8_t* next[2] = {nullptr, nullptr};
    for (int s = 0; s < 2; ++s) {
        const hipError_t err = hipHostMalloc(
            reinterpret_cast<void**>(&next[s]), alloc_bytes, hipHostMallocDefault);
        if (err != hipSuccess) {
            for (int k = 0; k < s; ++k) (void)hipHostFree(next[k]);
            return Status::hip_error("hipHostMalloc mtp mask staging",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (slots[s] != nullptr) (void)hipHostFree(slots[s]);
        slots[s] = next[s];
    }
    capacity = alloc_bytes;
    return Status::make_ok();
}

void free_pinned_mask_staging(uint8_t* (&slots)[2], std::size_t& capacity) noexcept {
    for (int s = 0; s < 2; ++s) {
        if (slots[s] != nullptr) {
            (void)hipHostFree(slots[s]);
            slots[s] = nullptr;
        }
    }
    capacity = 0u;
}


state::GdnStatePoolLayout mtp_draft_gdn_layout(const MtpDraftGeometry& geometry) {
    const uint32_t kh = geometry.linear_num_key_heads != 0u
        ? geometry.linear_num_key_heads : 16u;
    const uint32_t vh = geometry.linear_num_value_heads != 0u
        ? geometry.linear_num_value_heads : 16u;
    const uint32_t khd = geometry.linear_key_head_dim != 0u
        ? geometry.linear_key_head_dim : 128u;
    const uint32_t vhd = geometry.linear_value_head_dim != 0u
        ? geometry.linear_value_head_dim : 128u;
    uint32_t kern = geometry.linear_conv_kernel_dim != 0u
        ? geometry.linear_conv_kernel_dim : 4u;
    if (kern == 0u) kern = 4u;
    return state::GdnStatePoolLayout::make(
        1u, 2u * kh * khd + vh * vhd, kern - 1u, vh, khd, vhd);
}

runtime::ModelGeometry mtp_executor_geometry(const MtpDraftGeometry& geometry) {
    runtime::ModelGeometry out;
    out.hidden_size = geometry.hidden_size;
    out.vocab_size = geometry.vocab_size;
    out.num_layers = geometry.num_hidden_layers;
    return out;
}

Executor& draft_executor(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? drafter.shared_draft->executor
                                           : drafter.executor;
}

const Executor& draft_executor(const MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? drafter.shared_draft->executor
                                           : drafter.executor;
}

state::SequenceSlotPool& draft_slot_pool(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->slot_pool
                                           : *drafter.slot_pool;
}

state::GdnStatePool& draft_gdn_pool(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->gdn_pool
                                           : *drafter.gdn_pool;
}

state::PagedKVPool& draft_kv_pool(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->kv_pool
                                           : *drafter.kv_pool;
}

const state::PagedKVPool& draft_kv_pool(const MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->kv_pool
                                           : *drafter.kv_pool;
}

const gpu::Tensor& drafter_hidden_output(const MtpDrafter& drafter) {
    const Executor& executor = draft_executor(drafter);
    return drafter.wide_hidden ? executor.normed_token_hidden : executor.token_hidden;
}


bool mtp_top2_enabled() {
    static const bool enabled = std::getenv("SHELF_MTP_TOP2") != nullptr;
    return enabled;
}

void log_top2(const gpu::Tensor& logits, uint32_t row, const char* tag,
              uint32_t position, uint32_t slot) {
    if (!mtp_top2_enabled() || logits.ndim() < 2 || row >= logits.dim(0)) return;
    const std::size_t vocab = logits.dim(1);
    std::vector<float> values(vocab);
    const float* src = logits.data<float>() + static_cast<std::size_t>(row) *
                                                   logits.strides_data()[0];
    if (hipMemcpy(values.data(), src, vocab * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
        return;
    int32_t first = -1;
    int32_t second = -1;
    float top1 = -INFINITY;
    float top2 = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        const float v = values[i];
        if (v > top1) {
            top2 = top1;
            second = first;
            top1 = v;
            first = static_cast<int32_t>(i);
        } else if (v > top2) {
            top2 = v;
            second = static_cast<int32_t>(i);
        }
    }
    std::fprintf(stderr,
                 "MTP_TOP2 tag=%s slot=%u pos=%u top1=%d %.6f top2=%d %.6f "
                 "margin=%.6f\n",
                 tag, slot, position, first, top1, second, top2, top1 - top2);
}

Result<int32_t> copy_sampled_token(const gpu::Tensor& sampled, hipStream_t stream) {
    int32_t token = -1;
    const hipError_t err =
        hipMemcpyAsync(&token, sampled.data<int32_t>(), sizeof(int32_t),
                       hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("mtp sampled token copy", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("mtp sampled token sync", hipGetErrorString(hipGetLastError()),
                                 __FILE__, __LINE__);
    }
    return token;
}

Status copy_hidden_to_input(MtpDrafter& drafter, const gpu::Tensor& source,
                            uint32_t source_row_offset, uint32_t rows,
                            hipStream_t stream, uint32_t dst_row = 0u) {
    if (rows == 0u) return Status::make_ok();
    const std::size_t hidden = drafter.hidden_width;
    void* dst = draft_executor(drafter).input_hidden.data<void>();
    if (dst == nullptr) {
        return Status::invalid_state("mtp drafter has no hidden input buffer", __FILE__,
                                     __LINE__);
    }
    const std::size_t offset =
        static_cast<std::size_t>(source_row_offset) * hidden * sizeof(bf16_t);
    void* dst_ptr = static_cast<std::uint8_t*>(dst) +
                    static_cast<std::size_t>(dst_row) * hidden * sizeof(bf16_t);
    const hipError_t err = hipMemcpyAsync(
        dst_ptr, static_cast<const std::uint8_t*>(source.data<void>()) + offset,
        static_cast<std::size_t>(rows) * hidden * sizeof(bf16_t),
        hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("mtp hidden input copy", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status copy_hidden_to_peer_inputs(MtpDrafter& drafter, const gpu::Tensor& source,
                                  uint32_t source_row_offset, uint32_t rows,
                                  hipStream_t stream, uint32_t dst_row) {
    if (rows == 0u || drafter.peers.empty()) return Status::make_ok();
    if (source.ndim() == 0) {
        return Status::invalid_state("mtp peer hidden source is empty", __FILE__, __LINE__);
    }
    const std::size_t hidden = drafter.hidden_width;
    const std::size_t offset =
        static_cast<std::size_t>(source_row_offset) * hidden * sizeof(bf16_t);
    const std::size_t bytes = static_cast<std::size_t>(rows) * hidden * sizeof(bf16_t);
    std::vector<bf16_t> host(bytes / sizeof(bf16_t));
    auto source_scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
    if (!source_scope.ok()) return source_scope.status();
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("mtp peer hidden sync", hipGetErrorString(sync_err),
                                 __FILE__, __LINE__);
    }
    const hipError_t read_err = hipMemcpy(
        host.data(), static_cast<const std::uint8_t*>(source.data<void>()) + offset,
        bytes, hipMemcpyDeviceToHost);
    if (read_err != hipSuccess) {
        return Status::hip_error("mtp peer hidden read", hipGetErrorString(read_err),
                                 __FILE__, __LINE__);
    }
    for (const MtpDraftPeer& peer : drafter.peers) {
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        void* dst = peer.executor->input_hidden.data<void>();
        if (dst == nullptr) {
            return Status::invalid_state("mtp peer has no hidden input buffer", __FILE__,
                                         __LINE__);
        }
        void* dst_ptr = static_cast<std::uint8_t*>(dst) +
                        static_cast<std::size_t>(dst_row) * hidden * sizeof(bf16_t);
        const hipError_t err =
            hipMemcpy(dst_ptr, host.data(), bytes, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return Status::hip_error("mtp peer hidden input copy", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    (void)stream;
    return Status::make_ok();
}

Status copy_hidden_to_all(MtpDrafter& drafter, const gpu::Tensor& source,
                          uint32_t source_row_offset, uint32_t rows,
                          hipStream_t stream, uint32_t dst_row = 0u) {
    Status st = copy_hidden_to_input(drafter, source, source_row_offset, rows, stream,
                                     dst_row);
    if (!st.ok()) return st;
    return copy_hidden_to_peer_inputs(drafter, source, source_row_offset, rows, stream,
                                      dst_row);
}

Status cache_target_hidden(MtpDrafter& drafter, const Executor& target,
                           uint32_t row_base, uint32_t rows, uint32_t dst_row,
                           hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (drafter.hidden_cache.ndim() == 0) {
        return Status::invalid_state("mtp drafter has no hidden cache", __FILE__,
                                     __LINE__);
    }
    if (rows > drafter.hidden_cache.dim(0) ||
        dst_row > drafter.hidden_cache.dim(0) - rows) {
        return Status::out_of_range("mtp hidden cache rows exceeded", __FILE__, __LINE__);
    }
    auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
    if (!scope.ok()) return scope.status();
    const std::size_t width = drafter.hidden_width;
    const hipError_t err = hipMemcpyAsync(
        static_cast<std::uint8_t*>(drafter.hidden_cache.data<void>()) +
            static_cast<std::size_t>(dst_row) * width * sizeof(bf16_t),
        static_cast<const std::uint8_t*>(target.normed_token_hidden.data<void>()) +
            static_cast<std::size_t>(row_base) * width * sizeof(bf16_t),
        static_cast<std::size_t>(rows) * width * sizeof(bf16_t),
        hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("mtp hidden cache copy", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status rewind_one_sequence(state::PagedSequenceState& sequence, uint32_t position,
                           uint32_t required_blocks, hipStream_t stream) {
    if (required_blocks < sequence.block_table.size()) {
        Status st = rollback_sequence_append(sequence, required_blocks, stream);
        if (!st.ok()) return st;
    }
    sequence.position = position;
    return Status::make_ok();
}

Status rewind_sequences(MtpDrafter& drafter, uint32_t position,
                        uint32_t required_blocks, hipStream_t stream) {
    Status st = rewind_one_sequence(*drafter.sequence, position, required_blocks, stream);
    if (!st.ok()) return st;
    for (const MtpDraftPeer& peer : drafter.peers) {
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = rewind_one_sequence(*peer.sequence, position, required_blocks, peer.stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}  // namespace

uint64_t mtp_prefix_key(const std::vector<uint32_t>& tokens, uint32_t position) {
    uint64_t hash = 1469598103934665603ull;
    const uint32_t count = std::min<uint32_t>(position,
                                              static_cast<uint32_t>(tokens.size()));
    for (uint32_t i = 0u; i < count; ++i) {
        hash ^= static_cast<uint64_t>(tokens[i]);
        hash *= 1099511628211ull;
    }
    hash ^= static_cast<uint64_t>(position);
    hash *= 1099511628211ull;
    return hash;
}

namespace {

constexpr kernel::RotG4KVCacheFormat kMtpDraftRotG4Format{4u, 4u, 0u};

struct MtpRingPageLayout {
    std::size_t k_bytes = 0u;
    std::size_t v_bytes = 0u;
    std::size_t scale_bytes = 0u;
    std::size_t scale_elems = 0u;
    std::size_t k_total = 0u;
    std::size_t v_total = 0u;
};

MtpRingPageLayout mtp_ring_page_layout(const state::PagedKVPool& pool) {
    MtpRingPageLayout layout{};
    const std::size_t elems =
        static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads() * pool.head_dim();
    if (pool.dtype() == kernel::KVCacheDType::FP8_E4M3) {
        layout.k_bytes = elems * sizeof(kernel::fp8e4m3_storage_t);
        layout.v_bytes = elems * sizeof(kernel::fp8e4m3_storage_t);
        layout.scale_elems = static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads();
        layout.scale_bytes = layout.scale_elems * sizeof(float);
    } else if (pool.dtype() == kernel::KVCacheDType::ROTG4) {
        layout.k_bytes = static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads() *
                         kernel::rotg4_k_slot_bytes(pool.rotg4_format());
        layout.v_bytes = static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads() *
                         kernel::rotg4_v_slot_bytes(pool.rotg4_format());
    } else {
        layout.k_bytes = elems * sizeof(bf16_t);
        layout.v_bytes = elems * sizeof(bf16_t);
    }
    layout.k_total = layout.k_bytes + layout.scale_bytes;
    layout.v_total = layout.v_bytes + layout.scale_bytes;
    return layout;
}

Status save_mtp_ring(const MtpDrafter& drafter, std::vector<uint8_t>& k,
                     std::vector<uint8_t>& v, hipStream_t stream) {
    if (drafter.ring_pages == 0u || drafter.sequence == nullptr) {
        return Status::unsupported("mtp prefix snapshot needs a ring sequence",
                                   __FILE__, __LINE__);
    }
    const state::PagedKVPool& pool = draft_kv_pool(drafter);
    if (pool.dtype() == kernel::KVCacheDType::ROTG4 && pool.sink_slots() != 0u) {
        return Status::unsupported("mtp prefix snapshot does not support rotg4 sink slots",
                                   __FILE__, __LINE__);
    }
    if (drafter.sequence->block_table.size() < drafter.ring_pages) {
        return Status::invalid_state("mtp ring block table is too short", __FILE__,
                                     __LINE__);
    }
    const MtpRingPageLayout layout = mtp_ring_page_layout(pool);
    k.resize(layout.k_total * drafter.ring_pages);
    v.resize(layout.v_total * drafter.ring_pages);
    const hipError_t sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess) {
        return Status::hip_error("mtp prefix ring sync", hipGetErrorString(sync),
                                 __FILE__, __LINE__);
    }
    for (uint32_t i = 0u; i < drafter.ring_pages; ++i) {
        const state::PageId page = drafter.sequence->block_table[i];
        const auto kv = pool.k_view(0u, page);
        const auto vv = pool.v_view(0u, page);
        uint8_t* kdst = k.data() + static_cast<std::size_t>(i) * layout.k_total;
        uint8_t* vdst = v.data() + static_cast<std::size_t>(i) * layout.v_total;
        const hipError_t kerr = hipMemcpy(kdst, kv.data<void>(), layout.k_bytes,
                                          hipMemcpyDeviceToHost);
        if (kerr != hipSuccess) {
            return Status::hip_error("mtp prefix ring K", hipGetErrorString(kerr),
                                     __FILE__, __LINE__);
        }
        const hipError_t verr = hipMemcpy(vdst, vv.data<void>(), layout.v_bytes,
                                          hipMemcpyDeviceToHost);
        if (verr != hipSuccess) {
            return Status::hip_error("mtp prefix ring V", hipGetErrorString(verr),
                                     __FILE__, __LINE__);
        }
        if (layout.scale_bytes != 0u) {
            const std::size_t scale_off = static_cast<std::size_t>(page) * layout.scale_elems;
            const hipError_t kserr = hipMemcpy(
                kdst + layout.k_bytes, pool.k_scale_pool().data<float>() + scale_off,
                layout.scale_bytes, hipMemcpyDeviceToHost);
            if (kserr != hipSuccess) {
                return Status::hip_error("mtp prefix ring K scale", hipGetErrorString(kserr),
                                         __FILE__, __LINE__);
            }
            const hipError_t vserr = hipMemcpy(
                vdst + layout.v_bytes, pool.v_scale_pool().data<float>() + scale_off,
                layout.scale_bytes, hipMemcpyDeviceToHost);
            if (vserr != hipSuccess) {
                return Status::hip_error("mtp prefix ring V scale", hipGetErrorString(vserr),
                                         __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

Status load_mtp_ring(const MtpDrafter& drafter, const std::vector<uint8_t>& k,
                     const std::vector<uint8_t>& v, hipStream_t stream) {
    if (drafter.ring_pages == 0u || drafter.sequence == nullptr) {
        return Status::unsupported("mtp prefix snapshot needs a ring sequence",
                                   __FILE__, __LINE__);
    }
    const state::PagedKVPool& pool = draft_kv_pool(drafter);
    if (pool.dtype() == kernel::KVCacheDType::ROTG4 && pool.sink_slots() != 0u) {
        return Status::unsupported("mtp prefix snapshot does not support rotg4 sink slots",
                                   __FILE__, __LINE__);
    }
    if (drafter.sequence->block_table.size() < drafter.ring_pages)
        return Status::invalid_state("mtp ring block table is too short", __FILE__, __LINE__);
    const MtpRingPageLayout layout = mtp_ring_page_layout(pool);
    if (k.size() != layout.k_total * drafter.ring_pages ||
        v.size() != layout.v_total * drafter.ring_pages) {
        return Status::invalid_argument("mtp prefix ring size mismatch", __FILE__,
                                        __LINE__);
    }
    const hipError_t sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess)
        return Status::hip_error("mtp prefix restore sync", hipGetErrorString(sync), __FILE__, __LINE__);
    for (uint32_t i = 0u; i < drafter.ring_pages; ++i) {
        const state::PageId page = drafter.sequence->block_table[i];
        const auto kv = pool.k_view(0u, page);
        const auto vv = pool.v_view(0u, page);
        const uint8_t* ksrc = k.data() + static_cast<std::size_t>(i) * layout.k_total;
        const uint8_t* vsrc = v.data() + static_cast<std::size_t>(i) * layout.v_total;
        const hipError_t kerr = hipMemcpy(kv.data<void>(), ksrc, layout.k_bytes,
                                          hipMemcpyHostToDevice);
        if (kerr != hipSuccess) {
            return Status::hip_error("mtp prefix restore K", hipGetErrorString(kerr),
                                     __FILE__, __LINE__);
        }
        const hipError_t verr = hipMemcpy(vv.data<void>(), vsrc, layout.v_bytes,
                                          hipMemcpyHostToDevice);
        if (verr != hipSuccess) {
            return Status::hip_error("mtp prefix restore V", hipGetErrorString(verr),
                                     __FILE__, __LINE__);
        }
        if (layout.scale_bytes != 0u) {
            const std::size_t scale_off = static_cast<std::size_t>(page) * layout.scale_elems;
            const hipError_t kserr = hipMemcpy(
                pool.k_scale_pool().data<float>() + scale_off, ksrc + layout.k_bytes,
                layout.scale_bytes, hipMemcpyHostToDevice);
            if (kserr != hipSuccess) {
                return Status::hip_error("mtp prefix restore K scale", hipGetErrorString(kserr),
                                         __FILE__, __LINE__);
            }
            const hipError_t vserr = hipMemcpy(
                pool.v_scale_pool().data<float>() + scale_off, vsrc + layout.v_bytes,
                layout.scale_bytes, hipMemcpyHostToDevice);
            if (vserr != hipSuccess) {
                return Status::hip_error("mtp prefix restore V scale", hipGetErrorString(vserr),
                                         __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

}  // namespace

Result<MtpDraftSnapshot> mtp_save_draft_snapshot(const MtpDrafter& drafter,
                                                 uint32_t prefix_position,
                                                 hipStream_t stream) {
    if (!drafter.initialized || drafter.sequence == nullptr) {
        return Status::invalid_state("mtp snapshot: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    MtpDraftSnapshot snapshot;
    snapshot.prefix_position = prefix_position;
    snapshot.mtp_position = drafter.sequence->position;
    snapshot.kv_valid_from = drafter.kv_valid_from;
    snapshot.sink_valid = drafter.sink_valid;
    snapshot.needs_block_align = drafter.needs_block_align;
    snapshot.last_position = drafter.last_position;
    snapshot.last_tokens = drafter.last_tokens;
    snapshot.sample_index = drafter.sample_index;
    if (drafter.hidden_cache.ndim() != 0u && !drafter.last_tokens.empty()) {
        if (drafter.last_tokens.size() > drafter.hidden_cache.dim(0))
            return Status::invalid_state("mtp snapshot hidden rows out of range", __FILE__, __LINE__);
        const std::size_t bytes =
            snapshot.last_tokens.size() * drafter.hidden_width * sizeof(bf16_t);
        snapshot.hidden.resize(bytes);
        auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
        if (!scope.ok()) return scope.status();
        hipError_t copy = hipMemcpyAsync(snapshot.hidden.data(),
                                          drafter.hidden_cache.data<void>(), bytes,
                                          hipMemcpyDeviceToHost, stream);
        if (copy == hipSuccess) copy = hipStreamSynchronize(stream);
        if (copy != hipSuccess) {
            return Status::hip_error("mtp snapshot hidden", hipGetErrorString(copy),
                                     __FILE__, __LINE__);
        }
    }
    snapshot.ring_k.resize(1u + drafter.peers.size());
    snapshot.ring_v.resize(1u + drafter.peers.size());
    Status st = save_mtp_ring(drafter, snapshot.ring_k[0], snapshot.ring_v[0], stream);
    if (!st.ok()) return st;
    for (std::size_t r = 0u; r < drafter.peers.size(); ++r) {
        const MtpDraftPeer& peer = drafter.peers[r];
        if (peer.owner == nullptr) {
            return Status::invalid_state("mtp snapshot peer is incomplete", __FILE__,
                                         __LINE__);
        }
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = save_mtp_ring(*peer.owner, snapshot.ring_k[r + 1u],
                           snapshot.ring_v[r + 1u], peer.stream);
        if (!st.ok()) return st;
    }
    return snapshot;
}

Status mtp_restore_draft_snapshot(MtpDrafter& drafter,
                                  const MtpDraftSnapshot& snapshot,
                                  hipStream_t stream) {
    if (!drafter.initialized || drafter.sequence == nullptr) {
        return Status::invalid_state("mtp restore: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    if (snapshot.ring_k.size() != 1u + drafter.peers.size() ||
        snapshot.ring_v.size() != snapshot.ring_k.size()) {
        return Status::invalid_argument("mtp restore rank count mismatch", __FILE__,
                                        __LINE__);
    }
    if (!snapshot.hidden.empty()) {
        const std::size_t bytes =
            snapshot.last_tokens.size() * drafter.hidden_width * sizeof(bf16_t);
        if (snapshot.hidden.size() != bytes || drafter.hidden_cache.ndim() == 0u ||
            snapshot.last_tokens.size() > drafter.hidden_cache.dim(0)) {
            return Status::invalid_argument("mtp restore hidden size mismatch", __FILE__,
                                            __LINE__);
        }
        auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
        if (!scope.ok()) return scope.status();
        hipError_t copy = hipMemcpyAsync(drafter.hidden_cache.data<void>(),
                                          snapshot.hidden.data(), bytes,
                                          hipMemcpyHostToDevice, stream);
        if (copy == hipSuccess) copy = hipStreamSynchronize(stream);
        if (copy != hipSuccess) {
            return Status::hip_error("mtp restore hidden", hipGetErrorString(copy),
                                     __FILE__, __LINE__);
        }
    }
    Status st = load_mtp_ring(drafter, snapshot.ring_k[0], snapshot.ring_v[0], stream);
    if (!st.ok()) return st;
    for (std::size_t r = 0u; r < drafter.peers.size(); ++r) {
        const MtpDraftPeer& peer = drafter.peers[r];
        if (peer.owner == nullptr) {
            return Status::invalid_state("mtp restore peer is incomplete", __FILE__,
                                         __LINE__);
        }
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = load_mtp_ring(*peer.owner, snapshot.ring_k[r + 1u],
                           snapshot.ring_v[r + 1u], peer.stream);
        if (!st.ok()) return st;
    }
    auto restore_position = [&](MtpDrafter& rank) {
        rank.sequence->position = snapshot.mtp_position;
        rank.last_position = snapshot.last_position;
        rank.last_hidden_offset = 0u;
        rank.last_tokens = snapshot.last_tokens;
        rank.sample_index = snapshot.sample_index;
        rank.kv_valid_from = snapshot.kv_valid_from;
        rank.sink_valid = snapshot.sink_valid;
        rank.needs_block_align = snapshot.needs_block_align;
    };
    restore_position(drafter);
    for (const MtpDraftPeer& peer : drafter.peers) restore_position(*peer.owner);
    return Status::make_ok();
}

namespace {

constexpr uint32_t kDraftWindowBlockTokens = 4u;

bool draft_ring_enabled() noexcept {
    const char* env = std::getenv("SHELF_MTP_RING");
    return env == nullptr || (env[0] != '\0' && std::strcmp(env, "0") != 0);
}

uint32_t draft_ring_pages(const MtpDrafterConfig& options) noexcept {
    if (!draft_ring_enabled()) return 0u;
    if (options.window_tokens == 0u || options.page_tokens == 0u) return 0u;
    const uint64_t tokens = static_cast<uint64_t>(options.sink_tokens) +
                            options.window_tokens + options.verify_drafts() + 1u;
    const uint64_t ring64 = static_cast<uint64_t>(spec_pages_for_tokens(
                                static_cast<uint32_t>(tokens), options.page_tokens)) + 1u;
    const uint32_t logical =
        ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    return ring64 < logical ? static_cast<uint32_t>(ring64) : logical;
}

uint32_t draft_mask_bytes(uint32_t max_seq_len) noexcept {
    const uint32_t blocks =
        (max_seq_len + 1u + kDraftWindowBlockTokens - 1u) / kDraftWindowBlockTokens;
    return ((blocks + 7u) / 8u + 3u) & ~3u;
}

void fill_draft_window_mask_rows(std::uint8_t* dst_rows,
                                 uint32_t bytes,
                                 uint32_t sink_tokens,
                                 uint32_t window_tokens,
                                 uint32_t prefix,
                                 uint32_t rows,
                                 uint32_t kv_valid_from = 0u,
                                 bool sink_valid = true) {
    const uint32_t sink_blocks =
        sink_valid ? (sink_tokens + kDraftWindowBlockTokens - 1u) / kDraftWindowBlockTokens : 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t position = prefix + r;
        uint32_t first_token =
            position + 1u > window_tokens ? position + 1u - window_tokens : 0u;
        if (kv_valid_from > first_token) first_token = kv_valid_from;
        if (first_token > position) first_token = position;
        const uint32_t first_block = first_token / kDraftWindowBlockTokens;
        const uint32_t last_block = position / kDraftWindowBlockTokens;
        std::uint8_t* row = dst_rows + static_cast<std::size_t>(r) * bytes;
        for (uint32_t b = 0u; b < sink_blocks; ++b) {
            const uint32_t byte = b >> 3u;
            if (byte < bytes) row[byte] |= static_cast<std::uint8_t>(1u << (b & 7u));
        }
        for (uint32_t b = first_block; b <= last_block; ++b) {
            const uint32_t byte = b >> 3u;
            if (byte < bytes) row[byte] |= static_cast<std::uint8_t>(1u << (b & 7u));
        }
    }
}

bool draft_window_mask_is_all_ones(const MtpDrafter& drafter,
                                   uint32_t prefix,
                                   uint32_t rows) noexcept {
    if (drafter.window_tokens == 0u) return true;
    return drafter.kv_valid_from == 0u && drafter.sink_valid &&
           prefix + rows <= drafter.window_tokens;
}

Status upload_window_mask(MtpDrafter& drafter, std::span<const uint8_t> host,
                          hipStream_t stream, bool sync_stream = true) {
    auto upload = [&](Executor& executor, hipStream_t dst_stream) -> Status {
        void* dst = executor.input_mask.data<void>();
        if (dst == nullptr)
            return Status::invalid_state("mtp window mask buffer is missing", __FILE__, __LINE__);
        hipError_t err = hipMemcpyAsync(dst, host.data(), host.size(), hipMemcpyHostToDevice,
                                        dst_stream);
        if (err == hipSuccess && sync_stream) err = hipStreamSynchronize(dst_stream);
        if (err != hipSuccess)
            return Status::hip_error("mtp window mask upload", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        return Status::make_ok();
    };
    Status st = upload(draft_executor(drafter), stream);
    if (!st.ok()) return st;
    for (const MtpDraftPeer& peer : drafter.peers) {
        auto scope = gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = upload(*peer.executor, peer.stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status fill_draft_window_mask(MtpDrafter& drafter, uint32_t prefix,
                              uint32_t rows, hipStream_t stream,
                              uint32_t staging_slot = 0u) {
    if (drafter.mask_bytes == 0u || drafter.window_tokens == 0u) return Status::make_ok();
    void* dst = draft_executor(drafter).input_mask.data<void>();
    if (dst == nullptr || rows == 0u) return Status::make_ok();
    const uint32_t bytes = drafter.mask_bytes;
    const std::size_t total_bytes = static_cast<std::size_t>(rows) * bytes;
    if (drafter.peers.empty()) {
        auto& slots = drafter.shared_draft != nullptr
            ? drafter.shared_draft->mask_staging_pinned
            : drafter.mask_staging_pinned;
        auto& capacity = drafter.shared_draft != nullptr
            ? drafter.shared_draft->mask_staging_bytes
            : drafter.mask_staging_bytes;
        Status alloc = ensure_pinned_mask_staging(slots, capacity, total_bytes);
        if (!alloc.ok()) return alloc;
        uint8_t* pinned = slots[staging_slot & 1u];
        std::memset(pinned, 0, total_bytes);
        fill_draft_window_mask_rows(pinned, bytes, drafter.sink_tokens,
                                    drafter.window_tokens, prefix, rows,
                                    drafter.kv_valid_from, drafter.sink_valid);
        return upload_window_mask(drafter, {pinned, total_bytes}, stream, false);
    }
    std::vector<std::uint8_t> host(total_bytes, 0u);
    fill_draft_window_mask_rows(host.data(), bytes, drafter.sink_tokens,
                                drafter.window_tokens, prefix, rows,
                                drafter.kv_valid_from, drafter.sink_valid);
    return upload_window_mask(drafter, host, stream, true);
}

Result<PendingBatch> submit_mtp_forward_tokens(
    MtpDrafter& drafter,
    const int32_t* token_ptr,
    uint32_t rows,
    ::shelf::runtime::TokenIdsLocation token_location,
    uint32_t prefix,
    bool compute_logits,
    hipStream_t stream,
    uint32_t staging_slot) {
    if (rows == 0u) {
        return Status::invalid_argument("mtp forward has no tokens", __FILE__, __LINE__);
    }
    if (prefix != drafter.sequence->position) {
        if (drafter.window_tokens == 0u || drafter.ring_pages == 0u) {
            return Status::invalid_state("mtp sequence position diverged from prefix",
                                         __FILE__, __LINE__);
        }
        drafter.sequence->position = prefix;
    }
    const ::shelf::runtime::ExecutionClass execution_class =
        rows == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                   : ::shelf::runtime::ExecutionClass::PREFILL;
    std::vector<ScheduledRequest> requests;
    ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
        *drafter.sequence, requests, token_ptr, rows, prefix, 1u, compute_logits,
        true, execution_class, false, nullptr, 0u, token_location);
    const bool all_ones = draft_window_mask_is_all_ones(drafter, prefix, rows);
    if (!all_ones) {
        Status mask = fill_draft_window_mask(drafter, prefix, rows, stream, staging_slot);
        if (!mask.ok()) return mask;
    }
    ::shelf::runtime::ExecuteBatchOptions options;
    options.use_verify_graph = compute_logits && rows <= 64u;
    options.mask_all_ones = all_ones;
    options.staging_slot = staging_slot & 1u;
    options.require_exact_logits = !compute_logits;
    return submit_batch(draft_executor(drafter), batch, stream, options);
}

Result<BatchExecutionOutput> run_mtp_forward_tokens(
    MtpDrafter& drafter,
    const int32_t* token_ptr,
    uint32_t rows,
    ::shelf::runtime::TokenIdsLocation token_location,
    uint32_t prefix,
    bool compute_logits,
    hipStream_t stream) {
    if (drafter.peers.empty()) {
        auto pending = submit_mtp_forward_tokens(
            drafter, token_ptr, rows, token_location, prefix, compute_logits, stream, 0u);
        if (!pending.ok()) return pending.status();
        return complete_batch(draft_executor(drafter), std::move(pending.value()), stream);
    }
    if (rows == 0u) {
        return Status::invalid_argument("mtp forward has no tokens", __FILE__, __LINE__);
    }
    if (prefix != drafter.sequence->position) {
        if (drafter.window_tokens == 0u || drafter.ring_pages == 0u) {
            return Status::invalid_state("mtp sequence position diverged from prefix",
                                         __FILE__, __LINE__);
        }
        drafter.sequence->position = prefix;
        for (const MtpDraftPeer& peer : drafter.peers) peer.sequence->position = prefix;
    }
    const ::shelf::runtime::ExecutionClass execution_class =
        rows == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                   : ::shelf::runtime::ExecutionClass::PREFILL;
    std::vector<ScheduledRequest> requests;
    ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
        *drafter.sequence, requests, token_ptr, rows, prefix, 1u, compute_logits,
        true, execution_class, false, nullptr, 0u, token_location);
    if (drafter.window_tokens != 0u) {
        Status mask = fill_draft_window_mask(drafter, prefix, rows, stream);
        if (!mask.ok()) return mask;
    }
    ::shelf::runtime::ExecuteBatchOptions options;
    options.use_verify_graph = compute_logits && rows <= 64u;
    options.mask_all_ones = drafter.window_tokens == 0u;
    if (drafter.tp_hook == nullptr) {
        return Status::invalid_state("mtp peers need a tp coordinator", __FILE__,
                                     __LINE__);
    }
    std::vector<::shelf::runtime::TpAuxRank> aux;
    aux.reserve(1u + drafter.peers.size());
    aux.push_back(::shelf::runtime::TpAuxRank{
        &draft_executor(drafter), {drafter.sequence.get()}});
    for (const MtpDraftPeer& peer : drafter.peers) {
        aux.push_back(::shelf::runtime::TpAuxRank{peer.executor, {peer.sequence}});
    }
    return ::shelf::runtime::detail::execute_aux_ranks(
        *drafter.tp_hook, batch, aux, options);
}

Result<BatchExecutionOutput> run_mtp_forward(MtpDrafter& drafter,
                                             std::vector<int32_t>& tokens,
                                             uint32_t prefix,
                                             bool compute_logits,
                                             hipStream_t stream) {
    return run_mtp_forward_tokens(
        drafter, tokens.data(), static_cast<uint32_t>(tokens.size()),
        ::shelf::runtime::TokenIdsLocation::Host, prefix, compute_logits, stream);
}

MtpGdnRankState rank0_state_view(const MtpDrafter& drafter) {
    MtpGdnRankState state;
    state.pool = drafter.target_pool;
    state.stream = drafter.target_stream;
    state.device = drafter.target_device;
    state.history = drafter.gdn_history;
    state.compact_delta = drafter.compact_delta;
    state.compact_k = drafter.compact_k;
    state.compact_a = drafter.compact_a;
    state.compact_delta_layer_stride = drafter.compact_delta_layer_stride;
    state.compact_k_layer_stride = drafter.compact_k_layer_stride;
    state.compact_a_layer_stride = drafter.compact_a_layer_stride;
    state.commit_request = drafter.commit_request;
    state.commit_request_host = drafter.commit_request_host;
    state.commit_request_pinned = drafter.commit_request_pinned;
    state.gdn_key_heads = drafter.gdn_key_heads;
    state.target = drafter.target_executor;
    state.spec_pools = drafter.spec_pools;
    state.spec_state = drafter.spec_state;
    return state;
}

std::vector<MtpGdnRankState> all_rank_states(const MtpDrafter& drafter) {
    std::vector<MtpGdnRankState> states;
    states.reserve(1u + drafter.extra_ranks.size());
    states.push_back(rank0_state_view(drafter));
    for (const MtpGdnRankState& state : drafter.extra_ranks) states.push_back(state);
    return states;
}

ExecuteBatchOptions verify_options_for(const MtpGdnRankState& state, uint32_t rows) {
    SpecVerifyStateView view;
    view.gdn_history = gdn_spec_history_view(state.history, rows);
    view.gdn_compact = make_gdn_compact_view(
        state.compact_delta, state.compact_k, state.compact_a,
        state.compact_delta_layer_stride, state.compact_k_layer_stride,
        state.compact_a_layer_stride, 1u);
    view.qsa_history = state.spec_state.qsa;
    view.ple_history = state.spec_state.ple;
    return make_verify_options(view, true);
}

std::vector<ExecuteBatchOptions> build_verify_options(const MtpDrafter& drafter,
                                                      uint32_t rows) {
    std::vector<MtpGdnRankState> states = all_rank_states(drafter);
    std::vector<ExecuteBatchOptions> options;
    options.reserve(states.size());
    for (const MtpGdnRankState& state : states) {
        options.push_back(verify_options_for(state, rows));
    }
    return options;
}

Result<BatchExecutionOutput> run_target(MtpDrafter& drafter,
                                        Executor& target,
                                        state::PagedSequenceState& sequence,
                                        std::vector<int32_t>& tokens,
                                        uint32_t prefix,
                                        bool compute_logits,
                                        bool sample,
                                        uint32_t output_rows,
                                        ::shelf::runtime::ExecutionClass execution_class,
                                        bool speculative_verify,
                                        const SamplingConfig& sampling,
                                        uint64_t sampling_index,
                                        const std::vector<ExecuteBatchOptions>* per_rank,
                                        hipStream_t stream) {
    if (tokens.empty()) {
        return Status::invalid_argument("target forward has no tokens", __FILE__, __LINE__);
    }
    if (prefix != sequence.position) {
        return Status::invalid_state("target sequence position diverged from prefix",
                                     __FILE__, __LINE__);
    }
    std::vector<ScheduledRequest> requests;
    ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
        sequence, requests, tokens.data(), static_cast<uint32_t>(tokens.size()), prefix,
        output_rows, compute_logits, sample, execution_class, speculative_verify,
        compute_logits ? &sampling : nullptr, sampling_index);
    if (drafter.tp_hook != nullptr) {
        if (per_rank != nullptr && !per_rank->empty()) {
            return drafter.tp_hook->on_execute(batch, per_rank->data());
        }
        return drafter.tp_hook->on_execute(batch);
    }
    if (per_rank != nullptr && !per_rank->empty()) {
        return execute_batch(target, batch, stream, (*per_rank)[0]);
    }
    return execute_batch(target, batch, stream);
}

::shelf::state::SpecStatePools make_spec_pools(Executor* target) noexcept {
    ::shelf::state::SpecStatePools pools{};
    if (target != nullptr) {
        pools.qsa = target->qsa_state_pool.get();
        pools.ple = target->ple_conv_state_pool.get();
    }
    return pools;
}

Status restore_rank_spec_state_batch(
    const MtpGdnRankState& state,
    std::span<const std::pair<state::SequenceSlotId, uint32_t>> entries) {
    if (entries.empty()) return Status::make_ok();
    if (state.spec_pools.qsa == nullptr && state.spec_pools.ple == nullptr) {
        return Status::make_ok();
    }
    auto scope = shelf::gpu::ScopedDevice::create(state.device);
    if (!scope.ok()) return scope.status();

    ::shelf::kernel::MtpRestoreSpecStateBatchArgs base{};
    const bool has_qsa =
        state.spec_pools.qsa != nullptr &&
        state.spec_state.qsa.partial != nullptr &&
        state.spec_state.qsa.counts != nullptr &&
        state.spec_state.qsa.partial_state_stride != 0u &&
        state.spec_state.qsa.count_state_stride != 0u;
    if (has_qsa) {
        const auto view = state.spec_pools.qsa->device_view();
        for (const auto& [slot, row] : entries) {
            if (row >= state.spec_state.qsa.rows) {
                return Status::out_of_range("restore_qsa_spec_state: row out of range",
                                            __FILE__, __LINE__);
            }
            if (slot >= view.max_sequences) {
                return Status::out_of_range("restore_qsa_spec_state: slot out of range",
                                            __FILE__, __LINE__);
            }
        }
        base.qsa_partial_base = reinterpret_cast<uint16_t*>(view.partial_base);
        base.qsa_hist_partial = reinterpret_cast<const uint16_t*>(state.spec_state.qsa.partial);
        base.qsa_pool_count_base = view.pool_count_base;
        base.qsa_partial_count_base = view.partial_count_base;
        base.qsa_hist_counts = state.spec_state.qsa.counts;
        base.qsa_num_states = view.num_qsa_states;
        base.qsa_partial_elems = view.compress_ratio * view.head_dim;
        base.qsa_partial_slot_stride = view.partial_slot_stride;
        base.qsa_partial_layer_stride = view.partial_layer_stride;
        base.qsa_hist_partial_state_stride = state.spec_state.qsa.partial_state_stride;
        base.qsa_count_slot_stride = view.count_slot_stride;
        base.qsa_count_layer_stride = view.count_layer_stride;
        base.qsa_hist_count_state_stride = state.spec_state.qsa.count_state_stride;
    }

    const bool has_ple =
        state.spec_pools.ple != nullptr &&
        state.spec_state.ple.store != nullptr &&
        state.spec_state.ple.state_stride != 0u;
    if (has_ple) {
        const auto view = state.spec_pools.ple->device_view();
        for (const auto& [slot, row] : entries) {
            if (row >= state.spec_state.ple.rows) {
                return Status::out_of_range("restore_ple_conv_spec_state: row out of range",
                                            __FILE__, __LINE__);
            }
            if (slot >= view.max_sequences) {
                return Status::out_of_range("restore_ple_conv_spec_state: slot out of range",
                                            __FILE__, __LINE__);
            }
        }
        base.ple_base = reinterpret_cast<uint16_t*>(view.base);
        base.ple_hist_store = reinterpret_cast<const uint16_t*>(state.spec_state.ple.store);
        base.ple_num_states = state.spec_pools.ple->num_ple_states();
        base.ple_history_elems =
            static_cast<uint32_t>(view.history_stride * ::shelf::kernel::kPleConvHistory);
        base.ple_slot_stride = view.slot_stride;
        base.ple_layer_stride = view.layer_stride;
        base.ple_hist_state_stride = state.spec_state.ple.state_stride;
    }

    if (base.qsa_num_states == 0u && base.ple_num_states == 0u) {
        return Status::make_ok();
    }

    for (std::size_t offset = 0u; offset < entries.size();
         offset += ::shelf::kernel::kMtpBatchOpMaxEntries) {
        ::shelf::kernel::MtpRestoreSpecStateBatchArgs args = base;
        const std::size_t chunk_len = std::min<std::size_t>(
            ::shelf::kernel::kMtpBatchOpMaxEntries, entries.size() - offset);
        args.count = static_cast<uint32_t>(chunk_len);
        for (std::size_t j = 0u; j < chunk_len; ++j) {
            args.slots[j] = entries[offset + j].first;
            args.rows[j] = entries[offset + j].second;
        }
        Status st = ::shelf::kernel::launch_mtp_restore_spec_state_batch(args, state.stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status restore_rank_spec_state(const MtpGdnRankState& state, SequenceSlotId slot, uint32_t row) {
    const std::pair<state::SequenceSlotId, uint32_t> entry{slot, row};
    return restore_rank_spec_state_batch(
        state, std::span<const std::pair<state::SequenceSlotId, uint32_t>>(&entry, 1u));
}

std::size_t mtp_draft_gdn_pool_bytes(const MtpDraftGeometry& geometry,
                                     std::uint32_t max_requests) noexcept {
    const state::GdnStatePoolLayout draft_gdn = mtp_draft_gdn_layout(geometry);
    return static_cast<std::size_t>(max_requests) *
        static_cast<std::size_t>(draft_gdn.num_gdn_states) *
        (static_cast<std::size_t>(draft_gdn.conv_history_stride) * draft_gdn.conv_history *
             sizeof(bf16_t) +
         static_cast<std::size_t>(draft_gdn.num_v_heads) * draft_gdn.head_k * draft_gdn.head_v *
             sizeof(::shelf::state::GdnStateScalar));
}

std::size_t mtp_wide_workspace_extra_bytes(bool wide_hidden,
                                           std::uint32_t effective_hidden_width,
                                           std::size_t hidden_size,
                                           std::uint32_t rows) noexcept {
    if (!wide_hidden || effective_hidden_width <= hidden_size) return 0u;
    return 16ull * static_cast<std::size_t>(rows) *
        static_cast<std::size_t>(effective_hidden_width - hidden_size) * sizeof(bf16_t);
}

}  // namespace

std::size_t mtp_drafter_reserve_bytes(const MtpDraftGeometry& geometry,
                                      const MtpDrafterConfig& options,
                                      std::size_t token_row_intermediate,
                                      std::size_t grouped_executor_bytes,
                                      bool exl3_linear_workspace,
                                      const shelf::weights::Exl3LinearShape&
                                          exl3_linear_shape,
                                      const state::GdnStatePoolLayout* target_gdn,
                                      std::uint32_t hidden_width,
                                      bool wide_hidden,
                                      std::size_t extra_spec_bytes) noexcept {
    if (options.max_seq_len == 0u || options.page_tokens == 0u) {
        return 0u;
    }
    const uint32_t kv_heads = options.local_kv_heads != 0u
        ? options.local_kv_heads : geometry.num_key_value_heads;
    const uint32_t full_pages =
        ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    const uint32_t ring = draft_ring_pages(options);
    const uint32_t pages = ring != 0u ? ring : full_pages;
    const std::size_t kv = state::PagedKVPool::page_bytes(
        options.page_tokens, kMtpKvLayers, kv_heads, geometry.attention_head_dim,
        options.kv_dtype, kMtpDraftRotG4Format) * static_cast<std::size_t>(pages);
    const std::size_t slot_pool =
        ((static_cast<std::size_t>(full_pages) * sizeof(std::uint32_t) + 255u) / 256u) * 256u;

    const state::GdnStatePoolLayout draft_gdn = mtp_draft_gdn_layout(geometry);
    const std::size_t gdn_pool = mtp_draft_gdn_pool_bytes(geometry, 1u);

    const std::uint32_t effective_hidden_width =
        hidden_width != 0u ? hidden_width : static_cast<std::uint32_t>(geometry.hidden_size);
    const std::size_t wide_extra = mtp_wide_workspace_extra_bytes(
        wide_hidden, effective_hidden_width, geometry.hidden_size, mtp_drafter_rows(options));
    ExecutorConfig executor_config;
    executor_config.max_batch_rows = mtp_drafter_rows(options);
    executor_config.max_scheduled_requests = 1u;
    executor_config.max_scheduled_output_rows = 1u;
    executor_config.external_hidden_input = true;
    executor_config.external_hidden_width = effective_hidden_width;
    executor_config.external_mask_bytes = draft_mask_bytes(options.max_seq_len);
    executor_config.exl3_linear_shape = exl3_linear_shape;
    executor_config.emit_normed_token_hidden = wide_hidden;
    executor_config.normed_token_hidden_width = effective_hidden_width;
    executor_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(geometry.attention_head_dim) * geometry.partial_rotary_factor);
    const std::size_t executor = executor_reserve_bytes(
        mtp_executor_geometry(geometry), token_row_intermediate, executor_config, 1u,
        exl3_linear_workspace) + grouped_executor_bytes;

    const std::size_t hidden_cache =
        static_cast<std::size_t>(options.verify_drafts() + 1u) * effective_hidden_width * sizeof(bf16_t);
    const state::GdnStatePoolLayout gdn =
        target_gdn != nullptr ? *target_gdn : draft_gdn;
    std::size_t history = 0u;
    std::size_t compact = 0u;
    if (options.allocate_spec_buffers && !options.serial_verify) {
        history = static_cast<std::size_t>(options.verify_drafts()) * gdn.num_gdn_states *
            gdn.conv_history_stride * gdn.conv_history * sizeof(bf16_t);
        const std::uint64_t log_rows = static_cast<std::uint64_t>(options.verify_drafts()) + 1u;
        const std::uint64_t vdim =
            static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_v;
        const std::uint64_t qkdim =
            static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_k;
        compact = static_cast<std::size_t>(gdn.num_gdn_states) * log_rows *
            (vdim + qkdim + gdn.num_v_heads) * sizeof(float);
    }
    constexpr std::size_t kMargin = 64ull * 1024ull * 1024ull;
    return kv + slot_pool + gdn_pool + executor + wide_extra + hidden_cache + history +
           compact + extra_spec_bytes + kMargin;
}

std::size_t mtp_shared_draft_reserve_bytes(
    const MtpDraftGeometry& geometry,
    const MtpDrafterConfig& options,
    std::size_t token_row_intermediate,
    std::size_t grouped_executor_bytes,
    bool exl3_linear_workspace,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape,
    std::uint32_t max_requests,
    std::uint32_t hidden_width,
    bool wide_hidden) noexcept {
    if (options.max_seq_len == 0u || options.page_tokens == 0u ||
        max_requests == 0u) {
        return 0u;
    }
    const uint32_t kv_heads = options.local_kv_heads != 0u
        ? options.local_kv_heads : geometry.num_key_value_heads;
    const uint32_t full_pages =
        ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    const uint32_t ring = draft_ring_pages(options);
    const uint32_t pages = ring != 0u ? ring : full_pages;
    const uint32_t ring_scale = ring != 0u ? max_requests + 1u : max_requests;
    const std::size_t kv = state::PagedKVPool::page_bytes(
        options.page_tokens, kMtpKvLayers, kv_heads, geometry.attention_head_dim,
        options.kv_dtype, kMtpDraftRotG4Format) * static_cast<std::size_t>(pages) *
        static_cast<std::size_t>(ring_scale);
    const std::size_t slot_pool =
        ((static_cast<std::size_t>(max_requests) * full_pages * sizeof(std::uint32_t) +
          255u) /
         256u) *
        256u;
    const std::size_t gdn_pool = mtp_draft_gdn_pool_bytes(geometry, max_requests);

    const std::uint32_t effective_hidden_width =
        hidden_width != 0u ? hidden_width : static_cast<std::uint32_t>(geometry.hidden_size);
    ExecutorConfig executor_config;
    const uint32_t batch_rows = max_requests * (options.verify_drafts() + 1u);
    executor_config.max_batch_rows =
        options.max_batch_rows > batch_rows ? options.max_batch_rows : batch_rows;
    executor_config.max_scheduled_requests = max_requests;
    executor_config.max_scheduled_output_rows = max_requests;
    executor_config.external_hidden_input = true;
    executor_config.external_hidden_width = effective_hidden_width;
    executor_config.external_mask_bytes = draft_mask_bytes(options.max_seq_len);
    executor_config.exl3_linear_shape = exl3_linear_shape;
    executor_config.emit_normed_token_hidden = wide_hidden;
    executor_config.normed_token_hidden_width = effective_hidden_width;
    executor_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(geometry.attention_head_dim) * geometry.partial_rotary_factor);
    const std::size_t executor = executor_reserve_bytes(
        mtp_executor_geometry(geometry), token_row_intermediate, executor_config, max_requests,
        exl3_linear_workspace) + grouped_executor_bytes;
    const std::size_t wide_extra = mtp_wide_workspace_extra_bytes(
        wide_hidden, effective_hidden_width, geometry.hidden_size,
        executor_config.max_batch_rows);
    const std::size_t hidden_cache =
        static_cast<std::size_t>(max_requests) * (options.verify_drafts() + 1u) *
        effective_hidden_width * sizeof(bf16_t);

    constexpr std::size_t kMargin = 64ull * 1024ull * 1024ull;
    return kv + slot_pool + gdn_pool + executor + wide_extra + hidden_cache + kMargin;
}

namespace {

Result<bool> split_draft_ranks(const Executor* target,
                               const std::vector<MtpGdnRankBinding>* ranks,
                               TpBatchHook* hook) {
    if (target == nullptr)
        return Status::invalid_argument("mtp target is missing", __FILE__, __LINE__);
    if (ranks == nullptr || ranks->empty()) return false;
    const bool split = ranks->front().mtp_input != nullptr;
    for (const MtpGdnRankBinding& rank : *ranks) {
        if (rank.pool == nullptr || rank.arena == nullptr ||
            (rank.mtp_input != nullptr) != split ||
            (split && (hook == nullptr || target->config.tp == nullptr ||
                       rank.executor == nullptr || rank.executor->config.tp == nullptr))) {
            return Status::invalid_argument("incomplete mtp rank binding", __FILE__, __LINE__);
        }
    }
    return split;
}

uint32_t target_gdn_key_heads(const Executor* target, uint32_t fallback) {
    if (target != nullptr && target->config.tp != nullptr &&
        target->config.tp->local_gdn_key_heads != 0u)
        return target->config.tp->local_gdn_key_heads;
    return fallback;
}

Result<Executor> create_draft_executor(
    const MtpDrafterInput& input, const MtpDraftGeometry& geometry,
    const MtpDrafterConfig& options, uint32_t max_requests,
    state::SequenceSlotPool& slot_pool, state::GdnStatePool& gdn_pool,
    state::PagedKVPool& kv_pool, gpu::GpuArena& arena, const TensorParallelContext* tp,
    TpBatchHook* tp_hook, uint32_t tp_rank,
    const Executor* target) {
    ModelDefinition definition;
    auto& model_input = definition.input;
    model_input.model.geometry.hidden_size = geometry.hidden_size;
    model_input.model.geometry.vocab_size = geometry.vocab_size;
    model_input.model.geometry.num_layers = static_cast<std::uint32_t>(
        geometry.num_hidden_layers);
    model_input.model.embed_tokens = input.embed_tokens;
    model_input.lowered = input.lowered;
    ExecutorConfig& executor_config = definition.config;
    const uint32_t batch_rows = max_requests * (options.verify_drafts() + 1u);
    executor_config.max_batch_rows =
        options.max_batch_rows > batch_rows ? options.max_batch_rows : batch_rows;
    executor_config.max_scheduled_requests = max_requests;
    executor_config.max_scheduled_output_rows = max_requests;
    executor_config.tp = tp;
    executor_config.external_hidden_input = true;
    executor_config.external_hidden_width =
        input.hidden_width != 0u
            ? input.hidden_width
            : static_cast<std::uint32_t>(input.geometry.hidden_size);
    executor_config.external_mask_bytes = draft_mask_bytes(options.max_seq_len);
    executor_config.exl3_linear_shape = input.exl3_linear_shape;
    executor_config.emit_normed_token_hidden = input.wide_hidden;
    executor_config.normed_token_hidden_width = executor_config.external_hidden_width;
    executor_config.rope_profile = options.rope_profile;
    executor_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(geometry.attention_head_dim) *
        geometry.partial_rotary_factor);
    executor_config.rope.legacy_theta = geometry.rope_theta;
    executor_config.kv.head_dim = static_cast<std::uint32_t>(
        geometry.attention_head_dim);
    executor_config.kv.kv_heads = static_cast<std::uint32_t>(
        geometry.num_key_value_heads);
    executor_config.kv.num_attention_layers = kMtpKvLayers;
    executor_config.gdn_key_heads = geometry.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(geometry.linear_num_key_heads) : 16u;
    executor_config.backend = ::shelf::runtime::DecodeBackend::Hip;
    executor_config.disable_head_screen = true;
    auto executor = create_executor(std::move(definition), slot_pool,
                                    gdn_pool, kv_pool, arena);
    if (!executor.ok()) return executor.status();

    if (tp != nullptr) {
        Status attached = tp_hook->attach_aux_executor(executor.value(), tp_rank);
        if (!attached.ok()) {
            (void)executor_shutdown(executor.value());
            return attached;
        }
    } else if (target != nullptr && target->head_screen_source != nullptr && mtp_coarse_head_enabled() &&
               tp_hook == nullptr && input.coarse_lm_head != nullptr &&
               !input.coarse_lm_head->partition && input.coarse_lm_head->codes.ndim() != 0u &&
               input.coarse_lm_head->codes.data() == target->head_screen_source) {
        auto& draft = executor.value();
        draft.head_screen_codes = target->head_screen_codes;
        draft.head_screen_scales = target->head_screen_scales;
        draft.head_screen_source = target->head_screen_source;
        draft.head_screen_mode = target->head_screen_mode;
        draft.head_screen_hot = std::min(mtp_head_screen_hot(), static_cast<uint32_t>(geometry.vocab_size / 128u));
    }
    return executor;
}

Result<std::unique_ptr<MtpDrafter>> create_mtp_rank(
    const MtpDrafterInput& input,
    Executor* target,
    const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const MtpDrafterConfig& options,
    const std::vector<MtpGdnRankBinding>* extra_ranks,
    TpBatchHook* tp_hook,
    MtpDraftShared* shared_draft, bool split, uint32_t tp_rank,
    bool allow_coarse_head) {

    if (input.geometry.hidden_size == 0u || input.embed_tokens == nullptr) {
        return Status::invalid_argument("mtp drafter input is incomplete", __FILE__,
                                        __LINE__);
    }
    if (input.lowered.graph.external_inputs.size() != 2u &&
        input.lowered.graph.external_inputs.size() != 3u) {
        return Status::invalid_argument(
            "the drafter graph takes a token id, the previous hidden and an optional "
            "window mask",
            __FILE__, __LINE__);
    }
    if (options.num_drafts == 0u || options.verify_drafts() > kMtpMaxDrafts) {
        return Status::invalid_argument("mtp num_drafts is out of range", __FILE__,
                                        __LINE__);
    }
    if (options.max_seq_len == 0u) {
        return Status::invalid_argument("mtp max_seq_len must be positive", __FILE__,
                                        __LINE__);
    }
    if (options.page_tokens == 0u) {
        return Status::invalid_argument("mtp page_tokens must be positive", __FILE__,
                                        __LINE__);
    }
    if (options.max_batch_rows == 0u) {
        return Status::invalid_argument("mtp max_batch_rows must be positive", __FILE__,
                                        __LINE__);
    }

    std::unique_ptr<MtpDrafter> drafter(new MtpDrafter());
    drafter->target_executor = target;
    drafter->geometry = input.geometry;
    if (options.local_kv_heads != 0u)
        drafter->geometry.num_key_value_heads = options.local_kv_heads;
    drafter->max_seq_len = options.max_seq_len;
    drafter->num_drafts = options.num_drafts;
    drafter->verify_capacity = options.verify_drafts();
    drafter->hidden_width = input.hidden_width != 0u
        ? input.hidden_width
        : static_cast<std::uint32_t>(input.geometry.hidden_size);
    drafter->wide_hidden = input.wide_hidden;
    drafter->target_pool = &target_gdn_pool;
    drafter->target_stream = stream;
    drafter->serial_verify =
        options.serial_verify || ((target->qsa_state_pool != nullptr || target->ple_conv_state_pool != nullptr) &&
        !mtp_fused_verify_enabled());
    const hipError_t device_err = hipGetDevice(&drafter->target_device);
    if (device_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(device_err), __FILE__,
                                 __LINE__);
    }
    drafter->tp_hook = tp_hook;
    drafter->shared_draft = shared_draft;
    drafter->window_tokens = options.window_tokens;
    drafter->sink_tokens = options.sink_tokens;
    drafter->mask_bytes = draft_mask_bytes(options.max_seq_len);
    drafter->ring_pages = draft_ring_pages(options);

    const uint32_t pages =
        ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    const uint32_t ring_pages = draft_ring_pages(options);
    if (shared_draft == nullptr) {
        auto slot_pool = state::SequenceSlotPool::create(arena, 1u, pages);
        if (!slot_pool.ok()) return slot_pool.status();
        drafter->slot_pool =
            std::make_unique<state::SequenceSlotPool>(slot_pool.release());

        const state::GdnStatePoolLayout gdn_layout =
            mtp_draft_gdn_layout(drafter->geometry);
        auto gdn_pool = state::GdnStatePool::create(arena, 1u, gdn_layout);
        if (!gdn_pool.ok()) return gdn_pool.status();
        drafter->gdn_pool = std::make_unique<state::GdnStatePool>(gdn_pool.release());

        auto kv_pool = state::PagedKVPool::create(
            arena, ring_pages != 0u ? ring_pages : pages, options.page_tokens,
            kMtpKvLayers, static_cast<uint32_t>(drafter->geometry.num_key_value_heads),
            static_cast<uint32_t>(drafter->geometry.attention_head_dim), options.kv_dtype,
            kMtpDraftRotG4Format);
        if (!kv_pool.ok()) return kv_pool.status();
        drafter->kv_pool = std::make_unique<state::PagedKVPool>(kv_pool.release());
    }

    auto sequence = state::create_paged_sequence_state(
        draft_slot_pool(*drafter), draft_gdn_pool(*drafter), draft_kv_pool(*drafter),
        options.max_seq_len, stream, ring_pages);
    if (!sequence.ok()) return sequence.status();
    drafter->sequence =
        std::make_unique<state::PagedSequenceState>(sequence.release());

    if (shared_draft == nullptr) {
        auto executor = create_draft_executor(input, drafter->geometry, options, 1u,
            *drafter->slot_pool, *drafter->gdn_pool, *drafter->kv_pool, arena,
            split ? target->config.tp : nullptr, tp_hook, tp_rank,
            !split && allow_coarse_head ? target : nullptr);
        if (!executor.ok()) {
            Status st = state::release_paged_sequence_state(*drafter->sequence, stream);
            (void)st;
            return executor.status();
        }
        drafter->executor = executor.release();
    }

    auto fail_with_sequence = [&](const Status& status) {
        (void)mtp_drafter_shutdown(*drafter, stream);
        return status;
    };
    {
        const std::uint32_t cache_rows = options.verify_drafts() + 1u;
        auto cache = arena.allocate_aligned(
            static_cast<std::size_t>(cache_rows) * drafter->hidden_width *
                sizeof(bf16_t),
            256u);
        if (!cache.ok()) return fail_with_sequence(cache.status());
        auto view = cache.release();
        auto tensor = gpu::Tensor::create<bf16_t>(
            view, {cache_rows, static_cast<std::size_t>(drafter->hidden_width)},
            {static_cast<std::size_t>(drafter->hidden_width), 1u});
        if (!tensor.ok()) return fail_with_sequence(tensor.status());
        drafter->hidden_cache = tensor.release();
    }

    drafter->spec_pools = make_spec_pools(target);
    if (options.allocate_spec_buffers && !drafter->serial_verify) {
        auto spec_st = ::shelf::state::create_spec_state_history(
            arena, drafter->spec_pools, options.verify_drafts() + 1u, false);
        if (!spec_st.ok()) return fail_with_sequence(spec_st.status());
        drafter->spec_state = spec_st.release();
    }

    const GdnStatePoolDeviceView pool = target_gdn_pool.device_view();
    if (options.allocate_spec_buffers && !drafter->serial_verify) {
        auto history = create_gdn_spec_history(arena, target_gdn_pool,
                                               options.verify_drafts(), false);
        if (!history.ok()) return fail_with_sequence(history.status());
        drafter->gdn_history = history.release();

        const std::uint64_t log_rows = static_cast<std::uint64_t>(options.verify_drafts()) + 1u;
        const std::uint64_t vdim =
            static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_v;
        const std::uint64_t qkdim =
            static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_k;
        drafter->compact_delta_layer_stride = log_rows * vdim;
        drafter->compact_k_layer_stride = log_rows * qkdim;
        drafter->compact_a_layer_stride = log_rows * pool.num_v_heads;
        const std::size_t delta_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
            drafter->compact_delta_layer_stride * sizeof(float);
        const std::size_t k_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
            drafter->compact_k_layer_stride * sizeof(float);
        const std::size_t a_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
            drafter->compact_a_layer_stride * sizeof(float);
        {
            auto view = arena.allocate_aligned(delta_bytes, 256u);
            if (!view.ok()) return fail_with_sequence(view.status());
            drafter->compact_delta = static_cast<float*>(view.release().data());
        }
        {
            auto view = arena.allocate_aligned(k_bytes, 256u);
            if (!view.ok()) return fail_with_sequence(view.status());
            drafter->compact_k = static_cast<float*>(view.release().data());
        }
        {
            auto view = arena.allocate_aligned(a_bytes, 256u);
            if (!view.ok()) return fail_with_sequence(view.status());
            drafter->compact_a = static_cast<float*>(view.release().data());
        }
    }
    {
        auto view = arena.allocate_aligned(
            sizeof(::shelf::runtime::DeviceRequestDescriptor), 256u);
        if (!view.ok()) return fail_with_sequence(view.status());
        drafter->commit_request =
            static_cast<::shelf::runtime::DeviceRequestDescriptor*>(view.release().data());
    }
    {
        auto view = arena.allocate_aligned(kMtpMaxDrafts * sizeof(int32_t), 256u);
        if (!view.ok()) return fail_with_sequence(view.status());
        drafter->draft_proposals_device = static_cast<int32_t*>(view.release().data());
    }
    {
        auto view = arena.allocate_aligned(sizeof(int32_t), 256u);
        if (!view.ok()) return fail_with_sequence(view.status());
        drafter->draft_step_tokens_device = static_cast<int32_t*>(view.release().data());
    }
    {
        hipError_t err = hipHostMalloc(
            reinterpret_cast<void**>(&drafter->commit_request_pinned),
            sizeof(::shelf::runtime::DeviceRequestDescriptor), hipHostMallocDefault);
        if (err != hipSuccess) {
            return fail_with_sequence(Status::hip_error(
                "hipHostMalloc mtp commit request", hipGetErrorString(err), __FILE__, __LINE__));
        }
        *drafter->commit_request_pinned = ::shelf::runtime::DeviceRequestDescriptor{};
    }
    if (shared_draft == nullptr && tp_rank == 0u) {
        hipError_t err = alloc_mapped_pinned_int32(
            kMtpMaxDrafts, drafter->proposals_pinned, drafter->proposals_pinned_device);
        if (err != hipSuccess) {
            return fail_with_sequence(Status::hip_error(
                "hipHostMalloc mtp proposals", hipGetErrorString(err), __FILE__, __LINE__));
        }
    }
    drafter->commit_request_host.row_begin = 0u;
    drafter->commit_request_host.row_count = 0u;
    drafter->gdn_key_heads = target_gdn_key_heads(target,
        input.geometry.linear_num_key_heads != 0u ? input.geometry.linear_num_key_heads : 16u);

    if (extra_ranks != nullptr && !drafter->serial_verify) {
        for (const MtpGdnRankBinding& binding : *extra_ranks) {
            if (binding.pool == nullptr || binding.arena == nullptr) {
                return fail_with_sequence(Status::invalid_argument(
                    "mtp extra rank binding is incomplete", __FILE__, __LINE__));
            }
            auto scope = shelf::gpu::ScopedDevice::create(binding.device);
            if (!scope.ok()) return fail_with_sequence(scope.status());
            MtpGdnRankState state;
            state.pool = binding.pool;
            state.stream = binding.stream;
            state.device = binding.device;
            state.target = binding.executor;
            state.spec_pools = make_spec_pools(binding.executor);
            state.gdn_key_heads = target_gdn_key_heads(binding.executor, drafter->gdn_key_heads);
            if (options.allocate_spec_buffers) {
                auto spec_st = ::shelf::state::create_spec_state_history(
                    *binding.arena, state.spec_pools, options.verify_drafts() + 1u, false);
                if (!spec_st.ok()) return fail_with_sequence(spec_st.status());
                state.spec_state = spec_st.release();
            }
            const auto pool = binding.pool->device_view();
            if (!options.allocate_spec_buffers) {
                auto request = binding.arena->allocate_aligned(
                    sizeof(::shelf::runtime::DeviceRequestDescriptor), 256u);
                if (!request.ok()) return fail_with_sequence(request.status());
                state.commit_request = static_cast<::shelf::runtime::DeviceRequestDescriptor*>(
                    request.release().data());
                hipError_t perr = hipHostMalloc(
                    reinterpret_cast<void**>(&state.commit_request_pinned),
                    sizeof(::shelf::runtime::DeviceRequestDescriptor), hipHostMallocDefault);
                if (perr != hipSuccess) {
                    return fail_with_sequence(Status::hip_error(
                        "hipHostMalloc mtp rank commit request", hipGetErrorString(perr),
                        __FILE__, __LINE__));
                }
                *state.commit_request_pinned = ::shelf::runtime::DeviceRequestDescriptor{};
                state.commit_request_host.row_begin = 0u;
                state.commit_request_host.row_count = 0u;
                drafter->extra_ranks.push_back(std::move(state));
                continue;
            }
            auto history = create_gdn_spec_history(*binding.arena, *binding.pool,
                                                   options.verify_drafts(), false);
            if (!history.ok()) return fail_with_sequence(history.status());
            state.history = history.release();
            const std::uint64_t log_rows = static_cast<std::uint64_t>(options.verify_drafts()) + 1u;
            const std::uint64_t vdim =
                static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_v;
            const std::uint64_t qkdim =
                static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_k;
            state.compact_delta_layer_stride = log_rows * vdim;
            state.compact_k_layer_stride = log_rows * qkdim;
            state.compact_a_layer_stride = log_rows * pool.num_v_heads;
            const std::size_t delta_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
                state.compact_delta_layer_stride * sizeof(float);
            const std::size_t k_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
                state.compact_k_layer_stride * sizeof(float);
            const std::size_t a_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
                state.compact_a_layer_stride * sizeof(float);
            auto delta = binding.arena->allocate_aligned(delta_bytes, 256u);
            if (!delta.ok()) return fail_with_sequence(delta.status());
            state.compact_delta = static_cast<float*>(delta.release().data());
            auto kb = binding.arena->allocate_aligned(k_bytes, 256u);
            if (!kb.ok()) return fail_with_sequence(kb.status());
            state.compact_k = static_cast<float*>(kb.release().data());
            auto ab = binding.arena->allocate_aligned(a_bytes, 256u);
            if (!ab.ok()) return fail_with_sequence(ab.status());
            state.compact_a = static_cast<float*>(ab.release().data());
            auto request = binding.arena->allocate_aligned(
                sizeof(::shelf::runtime::DeviceRequestDescriptor), 256u);
            if (!request.ok()) return fail_with_sequence(request.status());
            state.commit_request =
                static_cast<::shelf::runtime::DeviceRequestDescriptor*>(request.release().data());
            hipError_t perr = hipHostMalloc(
                reinterpret_cast<void**>(&state.commit_request_pinned),
                sizeof(::shelf::runtime::DeviceRequestDescriptor), hipHostMallocDefault);
            if (perr != hipSuccess) {
                return fail_with_sequence(Status::hip_error(
                    "hipHostMalloc mtp rank commit request", hipGetErrorString(perr),
                    __FILE__, __LINE__));
            }
            *state.commit_request_pinned = ::shelf::runtime::DeviceRequestDescriptor{};
            state.commit_request_host.row_begin = 0u;
            state.commit_request_host.row_count = 0u;
            drafter->extra_ranks.push_back(std::move(state));
        }
    }

    drafter->last_tokens.reserve(options.verify_drafts() + 1u);
    drafter->initialized = true;
    return drafter;
}

Result<std::unique_ptr<MtpDrafter>> create_mtp_slot(
    const MtpDrafterInput& input, Executor* target, const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena, hipStream_t stream, const MtpDrafterConfig& options,
    const std::vector<MtpGdnRankBinding>* extra_ranks, TpBatchHook* tp_hook, bool split,
    MtpDraftShared* shared, std::span<const std::unique_ptr<MtpDraftShared>> peer_shared,
    bool allow_coarse_head = false) {
    auto leader = create_mtp_rank(input, target, target_gdn_pool, arena, stream, options,
                                  extra_ranks, tp_hook, shared, split, 0u,
                                  allow_coarse_head);
    if (!leader.ok() || !split) return leader;
    for (size_t i = 0; i < extra_ranks->size(); ++i) {
        const auto& binding = (*extra_ranks)[i];
        auto create_peer = [&]() -> Result<std::unique_ptr<MtpDrafter>> {
            auto scope = gpu::ScopedDevice::create(binding.device);
            if (!scope.ok()) return scope.status();
            auto local = options;
            local.allocate_spec_buffers = false;
            local.local_kv_heads = binding.local_kv_heads;
            return create_mtp_rank(*binding.mtp_input, binding.executor, *binding.pool,
                                   *binding.arena, binding.stream, local, nullptr, tp_hook,
                                   peer_shared.empty() ? nullptr : peer_shared[i].get(),
                                   true, binding.tp_rank, false);
        };
        auto peer = create_peer();
        if (!peer.ok()) {
            (void)mtp_drafter_shutdown(*leader.value(), stream);
            return peer.status();
        }
        auto owner = peer.release();
        leader.value()->peers.push_back({&draft_executor(*owner), owner->sequence.get(),
                                         binding.stream, binding.device, std::move(owner)});
    }
    return leader;
}

}

Result<std::unique_ptr<MtpDrafter>> create_mtp_drafter(
    const MtpDrafterInput& input, Executor* target, const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena, hipStream_t stream, const MtpDrafterConfig& options,
    const std::vector<MtpGdnRankBinding>* extra_ranks, TpBatchHook* tp_hook,
    MtpDraftShared* shared_draft) {
    auto split = split_draft_ranks(target, extra_ranks, tp_hook);
    if (!split.ok()) return split.status();
    return create_mtp_slot(input, target, target_gdn_pool, arena, stream, options,
                           extra_ranks, tp_hook, split.value(), shared_draft, {},
                           !split.value() && shared_draft == nullptr);
}

Status mtp_drafter_shutdown(MtpDrafter& drafter, hipStream_t stream) noexcept {
    if (drafter.target_device < 0 && !drafter.sequence) return Status::make_ok();
    auto scope = gpu::ScopedDevice::create(drafter.target_device);
    if (!scope.ok()) return scope.status();
    Status first_error = Status::make_ok();
    for (auto& peer : drafter.peers) {
        Status st = mtp_drafter_shutdown(*peer.owner, peer.stream);
        if (first_error.ok() && !st.ok()) first_error = st;
    }
    drafter.peers.clear();
    if (drafter.sequence != nullptr) {
        Status st = state::release_paged_sequence_state(*drafter.sequence,
                                                        stream);
        if (first_error.ok() && !st.ok()) first_error = st;
        drafter.sequence.reset();
    }
    Status st = shutdown_gdn_spec_history(drafter.gdn_history);
    if (first_error.ok() && !st.ok()) first_error = st;
    if (drafter.shared_draft == nullptr) {
        st = executor_shutdown(drafter.executor);
        if (first_error.ok() && !st.ok()) first_error = st;
        drafter.kv_pool.reset();
        drafter.gdn_pool.reset();
        drafter.slot_pool.reset();
    }
    drafter.shared_draft = nullptr;
    drafter.hidden_cache = gpu::Tensor{};
    drafter.compact_delta = nullptr;
    drafter.compact_k = nullptr;
    drafter.compact_a = nullptr;
    drafter.commit_request = nullptr;
    if (drafter.commit_request_pinned != nullptr) {
        (void)hipHostFree(drafter.commit_request_pinned);
        drafter.commit_request_pinned = nullptr;
    }
    if (drafter.proposals_pinned != nullptr) {
        (void)hipHostFree(drafter.proposals_pinned);
        drafter.proposals_pinned = nullptr;
        drafter.proposals_pinned_device = nullptr;
    }
    free_pinned_mask_staging(drafter.mask_staging_pinned, drafter.mask_staging_bytes);
    drafter.draft_proposals_device = nullptr;
    drafter.draft_step_tokens_device = nullptr;
    drafter.spec_pools = {};
    drafter.spec_state = {};
    for (auto& rank : drafter.extra_ranks) {
        if (rank.commit_request_pinned != nullptr) {
            (void)hipHostFree(rank.commit_request_pinned);
            rank.commit_request_pinned = nullptr;
        }
    }
    drafter.extra_ranks.clear();
    drafter.initialized = false;
    return first_error;
}

Status mtp_drafter_reset_sequence(MtpDrafter& drafter, hipStream_t stream) noexcept {
    if (!drafter.initialized) {
        return Status::invalid_state("mtp reset: drafter is not initialized", __FILE__,
                                     __LINE__);
    }
    auto reset_one = [](MtpDrafter& target, hipStream_t target_stream) -> Status {
        if (target.sequence != nullptr) {
            Status st = state::release_paged_sequence_state(*target.sequence, target_stream);
            if (!st.ok()) return st;
            target.sequence.reset();
        }
        auto sequence = state::create_paged_sequence_state(
            draft_slot_pool(target), draft_gdn_pool(target), draft_kv_pool(target),
            target.max_seq_len, target_stream, target.ring_pages);
        if (!sequence.ok()) return sequence.status();
        target.sequence =
            std::make_unique<state::PagedSequenceState>(sequence.release());
        target.last_tokens.clear();
        target.last_position = 0u;
        target.last_hidden_offset = 0u;
        target.kv_valid_from = 0u;
        target.sink_valid = true;
        target.needs_block_align = false;
        target.sample_index = 0u;
        target.timing = MtpTiming{};
        return Status::make_ok();
    };
    Status st = reset_one(drafter, stream);
    if (!st.ok()) return st;
    for (MtpDraftPeer& peer : drafter.peers) {
        if (peer.owner == nullptr) continue;
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = reset_one(*peer.owner, peer.stream);
        peer.sequence = peer.owner->sequence.get();
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

// The draft attention only reads the attention sink and the last window of the prompt, so
// the MTP block's K/V for the middle of a long prompt is never read. Skip those chunks.
bool mtp_prefill_needed(const MtpDrafter& drafter, uint32_t chunk_begin, uint32_t chunk_end,
                        uint32_t prompt_count) {
    if (drafter.window_tokens == 0u || drafter.ring_pages == 0u) return true;
    const uint32_t window_begin =
        prompt_count > drafter.window_tokens ? prompt_count - drafter.window_tokens : 0u;
    return chunk_begin < drafter.sink_tokens || chunk_end > window_begin;
}

Result<MtpPrefillOutput> mtp_spec_prefill(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    const int32_t* prompt_tokens,
    uint32_t prompt_count,
    const SamplingConfig& sampling,
    const MtpPrefillProgress* progress,
    const MtpPrefillBoundary* boundary,
    uint32_t start_position,
    uint32_t checkpoint_position) {

    if (!drafter.initialized) {
        return Status::invalid_state("mtp_spec_prefill: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    if (prompt_tokens == nullptr || prompt_count == 0u) {
        return Status::invalid_argument("mtp_spec_prefill: empty prompt", __FILE__,
                                        __LINE__);
    }
    if (prompt_count >= drafter.max_seq_len) {
        return Status::out_of_range("mtp_spec_prefill: prompt leaves no room", __FILE__,
                                    __LINE__);
    }
    if (start_position >= prompt_count) {
        return Status::invalid_argument("mtp_spec_prefill: empty suffix", __FILE__,
                                        __LINE__);
    }
    if (target_sequence.position != start_position) {
        return Status::invalid_state("mtp_spec_prefill: target position is not the start",
                                     __FILE__, __LINE__);
    }
    if (start_position == 0u && drafter.sequence->position != 0u) {
        return Status::invalid_state("mtp_spec_prefill: drafter sequence is not empty",
                                     __FILE__, __LINE__);
    }

    const hipStream_t stream = drafter.target_stream;
    if (start_position > 0u && drafter.sequence->position + 1u == start_position) {
        std::vector<int32_t> seed_token{prompt_tokens[start_position]};
        Status copy = copy_hidden_to_all(drafter, drafter.hidden_cache, 0u, 1u, stream);
        if (!copy.ok()) return copy;
        auto seeded = run_mtp_forward(drafter, seed_token, start_position - 1u, false,
                                      stream);
        if (!seeded.ok()) return seeded.status();
    }
    if (drafter.sequence->position != start_position) {
        return Status::invalid_state(
            ("mtp_spec_prefill: drafter position is not the start (" +
             std::to_string(drafter.sequence->position) + " != " +
             std::to_string(start_position) + ")")
                .c_str(),
            __FILE__, __LINE__);
    }
    const uint32_t chunk_limit =
        target.config.max_batch_rows != 0u ? target.config.max_batch_rows : prompt_count;
    const uint32_t mtp_limit = draft_executor(drafter).config.max_batch_rows;
    drafter.sampling = sampling;
    int32_t pending = -1;
    std::vector<int32_t> chunk_tokens;
    std::vector<int32_t> mtp_tokens;
    const auto prefill_started = std::chrono::steady_clock::now();
    auto report_progress = [&](uint32_t processed_tokens) {
        if (progress == nullptr || progress->report == nullptr) return;
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - prefill_started)
                                      .count();
        progress->report(progress->context, processed_tokens, elapsed_ms);
    };
    auto save_boundary = [&](uint32_t position) -> Status {
        if (boundary == nullptr || boundary->save == nullptr) return Status::make_ok();
        return boundary->save(boundary->context, position, stream);
    };

    std::optional<PlePrefetchWorker> ple_worker;
    std::vector<bf16_t> ple_buf;
    bool ple_used = false;
    const uint32_t ple_ranks = drafter.tp_hook != nullptr
        ? drafter.tp_hook->on_prefix_rank_count()
        : 1u;
    if (ple_prefetch_enabled() && target.external_input_stateless && target.external_prefix_restore) {
        ple_worker.emplace(target.external_input_stateless);
    }
    auto chunk_end_for = [&](uint32_t pos) -> uint32_t {
        uint32_t next = std::min(prompt_count, pos + chunk_limit);
        if (checkpoint_position > pos && checkpoint_position < next)
            next = checkpoint_position;
        return next;
    };

    for (uint32_t begin = start_position; begin < prompt_count;) {
        if (progress != nullptr && progress->should_stop != nullptr &&
            progress->should_stop(progress->stop_context)) {
            return Status::invalid_state("mtp prefill cancelled", __FILE__, __LINE__);
        }
        const uint32_t end = chunk_end_for(begin);
        const uint32_t rows = end - begin;
        const bool final_chunk = end == prompt_count;
        chunk_tokens.assign(prompt_tokens + begin, prompt_tokens + end);

        std::vector<ExecuteBatchOptions> per_rank_options;
        const std::vector<ExecuteBatchOptions>* options_ptr = nullptr;
        if (ple_worker.has_value()) {
            const std::vector<PlePrefetchKey> cur_keys{PlePrefetchKey{0u, begin, end}};
            Status ple_err = Status::make_ok();
            const bool taken = ple_worker->try_take(cur_keys, ple_buf, ple_err);
            if (!ple_err.ok()) return ple_err;
            if (end < prompt_count) {
                const uint32_t next_end = chunk_end_for(end);
                ple_worker->submit(
                    {PlePrefetchKey{0u, end, next_end}},
                    {PlePrefetchWorker::make_item(prompt_tokens, end, next_end, target.external_input_history_tokens)});
            }
            if (taken) {
                if (ple_buf.size() != static_cast<std::size_t>(rows) * target.model.geometry.hidden_size)
                    return Status::invalid_state("invalid PLE prefetch width", __FILE__, __LINE__);
                per_rank_options.resize(std::max(1u, ple_ranks));
                for (auto& opt : per_rank_options) {
                    opt.prepared_external_input = ple_buf.data();
                    opt.prepared_external_input_rows = rows;
                }
                options_ptr = &per_rank_options;
                ple_used = true;
            }
        }
        auto target_output = run_target(
            drafter, target, target_sequence, chunk_tokens, begin, final_chunk,
            final_chunk, 1u, ::shelf::runtime::ExecutionClass::PREFILL, false, sampling,
            drafter.sample_index, options_ptr, stream);
        if (!target_output.ok()) return target_output.status();
        if (final_chunk) {
            auto sampled = copy_sampled_token(target_output.value().sampled_tokens, stream);
            if (!sampled.ok()) return sampled.status();
            pending = sampled.value();
            drafter.sample_index += 1u;
            const uint32_t last_row = end - 1u;
            const uint32_t build_end = rows > 1u ? last_row : begin;
            for (uint32_t mtp_begin = begin; mtp_begin < build_end; mtp_begin += mtp_limit) {
                const uint32_t mtp_end = std::min(build_end, mtp_begin + mtp_limit);
                if (!mtp_prefill_needed(drafter, mtp_begin, mtp_end, prompt_count)) continue;
                const uint32_t mtp_rows = mtp_end - mtp_begin;
                mtp_tokens.resize(mtp_rows);
                for (uint32_t i = 0u; i < mtp_rows; ++i) {
                    mtp_tokens[i] = prompt_tokens[mtp_begin + i + 1u];
                }
                Status copy = copy_hidden_to_all(
                    drafter, target.normed_token_hidden, mtp_begin - begin, mtp_rows, stream);
                if (!copy.ok()) return copy;
                auto mtp_output = run_mtp_forward(drafter, mtp_tokens, mtp_begin, false,
                                                  stream);
                if (!mtp_output.ok()) return mtp_output.status();
            }
            Status cache = cache_target_hidden(drafter, target, last_row - begin, 1u, 0u,
                                               stream);
            if (!cache.ok()) return cache;
            drafter.last_tokens.assign(1u, prompt_tokens[last_row]);
            drafter.last_position = last_row;
            drafter.last_hidden_offset = 0u;
            Status saved = save_boundary(end);
            if (!saved.ok()) return saved;
            report_progress(end);
            begin = end;
            continue;
        }

        for (uint32_t mtp_begin = begin; mtp_begin < end; mtp_begin += mtp_limit) {
            const uint32_t mtp_end = std::min(end, mtp_begin + mtp_limit);
            if (!mtp_prefill_needed(drafter, mtp_begin, mtp_end, prompt_count)) continue;
            const uint32_t mtp_rows = mtp_end - mtp_begin;
            mtp_tokens.resize(mtp_rows);
            for (uint32_t i = 0u; i < mtp_rows; ++i) {
                mtp_tokens[i] = prompt_tokens[mtp_begin + i + 1u];
            }
            Status copy = copy_hidden_to_all(
                drafter, target.normed_token_hidden, mtp_begin - begin, mtp_rows, stream);
            if (!copy.ok()) return copy;
            auto mtp_output = run_mtp_forward(drafter, mtp_tokens, mtp_begin, false,
                                              stream);
            if (!mtp_output.ok()) return mtp_output.status();
        }
        Status saved = save_boundary(end);
        if (!saved.ok()) return saved;
        report_progress(end);
        begin = end;
    }

    if (ple_used) {
        const std::span<const int32_t> full_tokens(prompt_tokens, prompt_count);
        Status restored = Status::make_ok();
        if (drafter.tp_hook != nullptr) {
            restored = drafter.tp_hook->on_prefix_restored(target_sequence, full_tokens);
        } else if (target.external_prefix_restore) {
            restored = target.external_prefix_restore(target_sequence.slot, full_tokens);
        }
        if (!restored.ok()) return restored;
    }

    MtpPrefillOutput output;
    output.pending_token = pending;
    return output;
}

namespace {

Result<MtpIterationOutput> mtp_decode_only(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    hipStream_t stream, bool ignore_eos = false) {
    (void)remaining_tokens;
    const uint32_t position = sequence.position;
    std::vector<int32_t> tokens{pending_token};
    auto executed = run_target(
        drafter, target, sequence, tokens, position, true, true, 1u,
        ::shelf::runtime::ExecutionClass::DECODE, false, drafter.sampling,
        drafter.sample_index, nullptr, stream);
    if (!executed.ok()) return executed.status();
    drafter.sample_index += 1u;
    auto sampled = copy_sampled_token(executed.value().sampled_tokens, stream);
    if (!sampled.ok()) return sampled.status();
    Status cache = cache_target_hidden(drafter, target, 0u, 1u, 0u, stream);
    if (!cache.ok()) return cache;
    drafter.last_tokens.assign(1u, pending_token);
    drafter.last_position = position;
    drafter.last_hidden_offset = 0u;
    MtpIterationOutput output;
    output.emitted[0] = sampled.value();
    output.emitted_count = 1u;
    output.pending_token = sampled.value();
    output.finished = !ignore_eos && shelf::scheduling::is_stop_token(target.config.stop_tokens,
                                                 sampled.value());
    return output;
}

Result<MtpIterationOutput> mtp_verify_serial(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    const MtpDraftResult& plan,
    hipStream_t stream, int32_t stop_after_token) {
    const uint32_t drafts = plan.drafts;
    std::vector<int32_t> verify_tokens(drafts + 1u);
    verify_tokens[0] = pending_token;
    for (uint32_t i = 0u; i < drafts; ++i) verify_tokens[i + 1u] = plan.proposals[i];

    MtpIterationOutput output;
    output.pending_token = pending_token;
    uint32_t accepted = 0u;
    uint32_t emitted = 0u;
    uint32_t committed = 0u;
    int32_t pending = pending_token;
    bool finished = false;
    for (uint32_t i = 0u; i <= drafts; ++i) {
        std::vector<int32_t> row{verify_tokens[i]};
        auto step = run_target(
            drafter, target, sequence, row, plan.position + i, true, true, 1u,
            ::shelf::runtime::ExecutionClass::DECODE, false, drafter.sampling,
            drafter.sample_index + i, nullptr, stream);
        if (!step.ok()) return step.status();
        Status cache = cache_target_hidden(drafter, target, 0u, 1u, i, stream);
        if (!cache.ok()) return cache;
        auto sampled = copy_sampled_token(step.value().sampled_tokens, stream);
        if (!sampled.ok()) return sampled.status();
        log_top2(step.value().logits, 0u, "safe", plan.position + i, 0u);
        committed = i + 1u;
        bool keep_verifying = false;
        if (i == drafts) {
            accepted = drafts;
            output.emitted[emitted++] = sampled.value();
            pending = sampled.value();
        } else if (spec_accept_serial_draft(sampled.value(), plan.proposals[i], stop_after_token)) {
            accepted = i + 1u;
            output.emitted[emitted++] = plan.proposals[i];
            pending = plan.proposals[i];
            keep_verifying = true;
        } else {
            output.emitted[emitted++] = sampled.value();
            pending = sampled.value();
        }
        finished = shelf::scheduling::is_stop_token(target.config.stop_tokens,
                                              output.emitted[emitted - 1u]);
        if (!keep_verifying || finished || emitted >= remaining_tokens) break;
    }
    output.emitted_count = emitted;
    output.num_accepted = accepted;
    output.pending_token = pending;
    output.finished = finished;
    drafter.sample_index += committed;
    drafter.last_tokens.assign(verify_tokens.begin(), verify_tokens.begin() + committed);
    drafter.last_position = plan.position;
    drafter.last_hidden_offset = 0u;
    sequence.position = plan.position + committed;
    return output;
}

Result<MtpIterationOutput> accept_verified(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& sequence,
    uint32_t position,
    const int32_t* proposals,
    uint32_t drafts,
    const std::vector<int32_t>& verify_tokens,
    const int32_t* sampled,
    uint32_t remaining_tokens,
    std::vector<MtpGdnRankState>& request_ranks,
    const std::vector<MtpGdnRankState>& log_ranks,
    uint32_t row_base,
    hipStream_t stream, bool ignore_eos = false, int32_t stop_after_token = -1) {
    const auto stop_tokens = ignore_eos ? shelf::scheduling::StopTokens{} : target.config.stop_tokens;
    SpecVerifyResult accepted_result;
    Status accepted = spec_greedy_accept(proposals, drafts, sampled, true, accepted_result);
    if (!accepted.ok()) return accepted;
    spec_truncate_after_token(accepted_result, stop_after_token);
    // Cut at the first stop token before the state commit, so rows past it are not committed.
    const bool stopped = spec_bound_result(accepted_result, remaining_tokens,
        stop_tokens);
    const uint32_t accepted_drafts = accepted_result.num_accepted_drafts;
    MtpIterationOutput output;
    output.finished = stopped;
    output.num_accepted = accepted_drafts;
    output.emitted_count = std::min(
        static_cast<uint32_t>(accepted_result.emitted_tokens.size()), remaining_tokens);
    for (uint32_t i = 0u; i < output.emitted_count; ++i) {
        output.emitted[i] = accepted_result.emitted_tokens[i];
    }
    output.pending_token = accepted_result.correction_valid
        ? accepted_result.correction_token
        : accepted_result.bonus_token;

    const uint32_t page_tokens = sequence.kv_pool()->page_tokens();
    if (page_tokens == 0u) {
        return Status::invalid_state("mtp accept: page_tokens is zero", __FILE__, __LINE__);
    }
    const uint32_t committed = accepted_drafts + 1u;
    const auto restore_started = std::chrono::steady_clock::now();
    if (accepted_drafts < drafts) {
        for (std::size_t ri = 0u; ri < request_ranks.size(); ++ri) {
            MtpGdnRankState& state = request_ranks[ri];
            auto scope = shelf::gpu::ScopedDevice::create(state.device);
            if (!scope.ok()) return scope.status();
            if (state.pool != nullptr && state.pool->num_gdn_states() > 0u) {
                Status conv = restore_gdn_spec_conv(*state.pool, sequence.slot,
                                                    log_ranks[ri].history,
                                                    row_base + accepted_drafts, state.stream);
                if (!conv.ok()) return conv;
            }
            Status spec_st = restore_rank_spec_state(
                log_ranks[ri], sequence.slot, row_base + accepted_drafts + 1u);
            if (!spec_st.ok()) return spec_st;
        }
    }
    const auto restore_done = std::chrono::steady_clock::now();
    for (std::size_t ri = 0u; ri < request_ranks.size(); ++ri) {
        MtpGdnRankState& state = request_ranks[ri];
        if (state.pool == nullptr || state.pool->num_gdn_states() == 0u) continue;
        auto scope = shelf::gpu::ScopedDevice::create(state.device);
        if (!scope.ok()) return scope.status();
        ::shelf::runtime::DeviceRequestDescriptor& request =
            state.commit_request_pinned != nullptr
                ? *state.commit_request_pinned
                : (ri == 0u ? drafter.commit_request_host
                            : drafter.extra_ranks[ri - 1u].commit_request_host);
        request.request_handle = sequence.request_handle();
        request.row_begin = row_base;
        request.row_count = 0u;
        hipError_t upload = hipMemcpyAsync(state.commit_request, &request,
                                           sizeof(request), hipMemcpyHostToDevice,
                                           state.stream);
        if (upload != hipSuccess) {
            return Status::hip_error("mtp commit request upload",
                                     hipGetErrorString(upload), __FILE__, __LINE__);
        }
        GdnCompactLogDeviceView compact = make_gdn_compact_view(
            log_ranks[ri].compact_delta, log_ranks[ri].compact_k,
            log_ranks[ri].compact_a, log_ranks[ri].compact_delta_layer_stride,
            log_ranks[ri].compact_k_layer_stride, log_ranks[ri].compact_a_layer_stride);
        Status st = commit_gdn_compact_log(
            *state.pool, sequence.slot, compact, state.commit_request, committed,
            state.gdn_key_heads, state.stream, nullptr, 0u, true);
        if (!st.ok()) return st;
    }
    const auto compact_done = std::chrono::steady_clock::now();
    Status cache = cache_target_hidden(drafter, target, row_base, committed, 0u, stream);
    if (!cache.ok()) return cache;
    if (accepted_drafts == drafts) {
        drafter.last_tokens = verify_tokens;
        drafter.last_position = position;
        drafter.last_hidden_offset = 0u;
        Status rollback = spec_trim_kv_to_position(sequence, page_tokens, stream);
        if (!rollback.ok()) return rollback;
        drafter.timing.full_accepts += 1u;
    } else {
        sequence.position = position + committed;
        Status rollback = spec_trim_kv_to_position(sequence, page_tokens, stream);
        if (!rollback.ok()) return rollback;
        drafter.last_tokens.assign(verify_tokens.begin(),
                                   verify_tokens.begin() + committed);
        drafter.last_position = position;
        drafter.last_hidden_offset = 0u;
        drafter.timing.partial_accepts += 1u;
        drafter.timing.gdn_restores += 1u;
        drafter.timing.gdn_restore_ms +=
            std::chrono::duration<double, std::milli>(restore_done - restore_started).count();
    }
    drafter.timing.compact_replay_ms +=
        std::chrono::duration<double, std::milli>(compact_done - restore_done).count();

    for (uint32_t i = 0u; i < output.emitted_count; ++i) {
        if (shelf::scheduling::is_stop_token(stop_tokens,
                                       output.emitted[i])) {
            output.emitted_count = i + 1u;
            output.finished = true;
            break;
        }
    }
    if (shelf::scheduling::is_stop_token(stop_tokens,
                                   output.pending_token)) {
        output.finished = true;
    }
    return output;
}

}  // namespace

static void capture_mtp_draft_boundary(MtpDrafter& drafter, MtpBoundaryCapture* boundary,
                                       uint32_t position, uint32_t page_tokens, hipStream_t stream) {
    if (!boundary || !boundary->capture || !page_tokens || position % page_tokens) return;
    auto snapshot = mtp_save_draft_snapshot(drafter, position, stream);
    if (snapshot.ok()) boundary->capture(boundary->context, position, snapshot.value());
}

Result<MtpDraftResult> mtp_draft(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens, uint32_t page_tokens, MtpBoundaryCapture* boundary,
    const int32_t* precomputed_drafts, uint32_t precomputed_count) {
    (void)target;
    if (!drafter.initialized) {
        return Status::invalid_state("mtp_draft: drafter is not initialized", __FILE__,
                                     __LINE__);
    }
    if (remaining_tokens == 0u) {
        return Status::invalid_argument("mtp_draft: remaining_tokens is zero", __FILE__,
                                        __LINE__);
    }
    if (target_sequence.position != drafter.last_position + drafter.last_tokens.size()) {
        return Status::invalid_state("mtp_draft: target sequence diverged from drafter",
                                     __FILE__, __LINE__);
    }

    const hipStream_t stream = drafter.target_stream;
    const uint32_t position = target_sequence.position;
    const uint32_t room = position < drafter.max_seq_len
        ? drafter.max_seq_len - position
        : 0u;
    const uint32_t target_drafts =
        precomputed_drafts != nullptr && precomputed_count != 0u
            ? std::min(precomputed_count, drafter.verify_capacity)
            : drafter.num_drafts;
    uint32_t drafts = std::min(target_drafts, remaining_tokens - 1u);
    if (room < 2u) drafts = 0u;
    else drafts = std::min(drafts, room - 1u);

    if (page_tokens && boundary)
        drafts = std::min(drafts, page_tokens - position % page_tokens - 1u);

    MtpDraftResult result;
    result.position = position;
    result.drafts = drafts;
    if (drafts == 0u) {
        result.decode_only = true;
        return result;
    }

    const uint32_t prefix_rows = target_sequence.position - drafter.last_position;
    if (prefix_rows == 0u || prefix_rows > drafter.last_tokens.size()) {
        return Status::invalid_state("mtp_draft: invalid target prefix", __FILE__,
                                     __LINE__);
    }
    const uint32_t required_rewind = spec_pages_for_tokens(drafter.last_position,
                                                  drafter.sequence->kv_pool()->page_tokens());
    Status rewind = rewind_sequences(drafter, drafter.last_position,
                                     required_rewind, stream);
    if (!rewind.ok()) return rewind;

    std::vector<int32_t> first_pass(prefix_rows);
    for (uint32_t i = 0u; i + 1u < prefix_rows; ++i) {
        first_pass[i] = drafter.last_tokens[i + 1u];
    }
    first_pass[prefix_rows - 1u] = pending_token;
    Status copy = copy_hidden_to_all(drafter, drafter.hidden_cache, 0u, prefix_rows,
                                       stream);
    if (!copy.ok()) return copy;
    if (precomputed_drafts != nullptr) {
        auto first = run_mtp_forward(drafter, first_pass, drafter.last_position, false,
                                     stream);
        if (!first.ok()) return first.status();
        std::copy_n(precomputed_drafts, drafts, result.proposals.begin());
    } else if (drafter.peers.empty() && !draft_executor(drafter).cpu_moe &&
               drafter.draft_step_tokens_device != nullptr &&
               drafter.proposals_pinned != nullptr &&
               !(boundary != nullptr && boundary->capture != nullptr &&
                 page_tokens != 0u && position % page_tokens == 0u)) {
        Executor& exec = draft_executor(drafter);
        int32_t* step_dev = drafter.draft_step_tokens_device;
        int32_t* pinned = drafter.proposals_pinned;
        auto check_async_slot0 = [&]() -> Status {
            const auto* host_status =
                static_cast<const uint32_t*>(exec.host_status_staging);
            if (host_status != nullptr &&
                host_status[0] !=
                    static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE)) {
                return Status::invalid_state(
                    "mtp pipelined draft batch did not complete", __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
        auto first_pending = submit_mtp_forward_tokens(
            drafter, first_pass.data(), prefix_rows,
            ::shelf::runtime::TokenIdsLocation::Host, drafter.last_position, true,
            stream, 0u);
        if (!first_pending.ok()) {
            (void)hipStreamSynchronize(stream);
            return first_pending.status();
        }
        DraftPipelineGuard pipeline{exec, stream};
        const int32_t* d0_sampled =
            first_pending.value().output.sampled_tokens.data<int32_t>();
        if (drafts == 1u) {
            hipError_t err = hipMemcpyAsync(
                pinned, d0_sampled, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp draft pinned proposal d2h",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            auto completed = complete_batch(exec, std::move(first_pending.value()), stream);
            if (!completed.ok()) return completed.status();
            result.proposals[0] = pinned[0];
        } else {
            int32_t* pinned_dev = drafter.proposals_pinned_device;
            const bool fused_handoff =
                pinned_dev != nullptr && exec.input_hidden.data<void>() != nullptr;
            if (fused_handoff) {
                ::shelf::kernel::MtpDepthHandoffArgs h{};
                h.sampled_in = d0_sampled;
                h.step_tokens_out = step_dev;
                h.proposals_out = pinned_dev;
                h.hidden_src = static_cast<const uint8_t*>(
                    drafter_hidden_output(drafter).data<void>());
                h.hidden_dst = static_cast<uint8_t*>(exec.input_hidden.data<void>());
                h.count = 1u;
                h.row_bytes = static_cast<uint32_t>(drafter.hidden_width * sizeof(bf16_t));
                h.src_rows[0] = drafter.wide_hidden ? prefix_rows - 1u : 0u;
                Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                if (!hst.ok()) return hst;
            } else {
                hipError_t err = hipMemcpyAsync(
                    pinned, d0_sampled, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp draft pinned proposal d2h",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                err = hipMemcpyAsync(step_dev, d0_sampled, sizeof(int32_t),
                                     hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp draft device step token copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                copy = copy_hidden_to_input(drafter, drafter_hidden_output(drafter),
                                            drafter.wide_hidden ? prefix_rows - 1u : 0u,
                                            1u, stream);
                if (!copy.ok()) return copy;
            }
            Status rel0 = release_pending_batch_async(exec, std::move(first_pending.value()));
            if (!rel0.ok()) return rel0;
            bool slot0_unverified = true;
            for (uint32_t i = 1u; i < drafts; ++i) {
                const uint32_t slot_idx = i & 1u;
                auto step_pending = submit_mtp_forward_tokens(
                    drafter, step_dev, 1u, ::shelf::runtime::TokenIdsLocation::Device,
                    position + i - 1u, true, stream, slot_idx);
                if (!step_pending.ok()) return step_pending.status();
                const int32_t* di_sampled =
                    step_pending.value().output.sampled_tokens.data<int32_t>();
                const bool sync_now = (i + 1u == drafts) || (slot_idx == 1u);
                if (i + 1u < drafts) {
                    if (fused_handoff) {
                        ::shelf::kernel::MtpDepthHandoffArgs h{};
                        h.sampled_in = di_sampled;
                        h.step_tokens_out = step_dev;
                        h.proposals_out = pinned_dev + i;
                        h.hidden_src = static_cast<const uint8_t*>(
                            drafter_hidden_output(drafter).data<void>());
                        h.hidden_dst = static_cast<uint8_t*>(exec.input_hidden.data<void>());
                        h.count = 1u;
                        h.row_bytes =
                            static_cast<uint32_t>(drafter.hidden_width * sizeof(bf16_t));
                        h.src_rows[0] = 0u;
                        Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                        if (!hst.ok()) return hst;
                    } else {
                        hipError_t err = hipMemcpyAsync(
                            pinned + i, di_sampled, sizeof(int32_t),
                            hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                        err = hipMemcpyAsync(step_dev, di_sampled, sizeof(int32_t),
                                             hipMemcpyDeviceToDevice, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp draft device step token copy",
                                                     hipGetErrorString(err), __FILE__,
                                                     __LINE__);
                        }
                        copy = copy_hidden_to_input(drafter, drafter_hidden_output(drafter),
                                                    0u, 1u, stream);
                        if (!copy.ok()) return copy;
                    }
                }
                if (sync_now) {
                    if (i + 1u == drafts) {
                        hipError_t err = hipMemcpyAsync(
                            pinned + i, di_sampled, sizeof(int32_t),
                            hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                    }
                    auto completed =
                        complete_batch(exec, std::move(step_pending.value()), stream);
                    if (!completed.ok()) return completed.status();
                    if (slot0_unverified) {
                        Status st = check_async_slot0();
                        if (!st.ok()) return st;
                        slot0_unverified = false;
                    }
                } else {
                    Status rel = release_pending_batch_async(exec, std::move(step_pending.value()));
                    if (!rel.ok()) return rel;
                    slot0_unverified = true;
                }
            }
            std::copy_n(pinned, drafts, result.proposals.begin());
        }
        pipeline.completed = true;
    } else if (drafts > 1u && drafter.peers.empty() &&
               drafter.draft_proposals_device != nullptr &&
               drafter.draft_step_tokens_device != nullptr) {
        auto first = run_mtp_forward(drafter, first_pass, drafter.last_position, true,
                                     stream);
        if (!first.ok()) return first.status();
        int32_t* prop_dev = drafter.draft_proposals_device;
        int32_t* step_dev = drafter.draft_step_tokens_device;
        hipError_t err = hipMemcpyAsync(
            prop_dev, first.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
            hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("mtp draft device proposal copy",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipMemcpyAsync(
            step_dev, first.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
            hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("mtp draft device step token copy",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter),
                                  drafter.wide_hidden ? prefix_rows - 1u : 0u, 1u, stream);
        if (!copy.ok()) return copy;
        capture_mtp_draft_boundary(drafter, boundary, position, page_tokens, stream);
        for (uint32_t i = 1u; i < drafts; ++i) {
            auto step = run_mtp_forward_tokens(
                drafter, step_dev, 1u, ::shelf::runtime::TokenIdsLocation::Device,
                position + i - 1u, true, stream);
            if (!step.ok()) return step.status();
            err = hipMemcpyAsync(
                prop_dev + i, step.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp draft device proposal copy",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            if (i + 1u < drafts) {
                err = hipMemcpyAsync(
                    step_dev, step.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
                    hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp draft device step token copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter), 0u, 1u,
                                          stream);
                if (!copy.ok()) return copy;
            }
        }
        err = hipMemcpy(result.proposals.data(), prop_dev,
                        static_cast<std::size_t>(drafts) * sizeof(int32_t),
                        hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return Status::hip_error("mtp draft proposals d2h", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    } else {
        auto first = run_mtp_forward(drafter, first_pass, drafter.last_position, true,
                                     stream);
        if (!first.ok()) return first.status();
        auto first_sampled = copy_sampled_token(first.value().sampled_tokens, stream);
        if (!first_sampled.ok()) return first_sampled.status();

        result.proposals[0] = first_sampled.value();
        copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter),
                                  drafter.wide_hidden ? prefix_rows - 1u : 0u, 1u, stream);
        if (!copy.ok()) return copy;
        capture_mtp_draft_boundary(drafter, boundary, position, page_tokens, stream);
        for (uint32_t i = 1u; i < drafts; ++i) {
            std::vector<int32_t> step_tokens{result.proposals[i - 1u]};
            auto step = run_mtp_forward(drafter, step_tokens, position + i - 1u, true,
                                        stream);
            if (!step.ok()) return step.status();
            auto sampled = copy_sampled_token(step.value().sampled_tokens, stream);
            if (!sampled.ok()) return sampled.status();
            result.proposals[i] = sampled.value();
            if (i + 1u < drafts) {
                copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter), 0u, 1u,
                                          stream);
                if (!copy.ok()) return copy;
            }
        }
    }

    return result;
}

static uint32_t mtp_copy_limit(const MtpDrafter& drafter, const Executor& target,
                               uint32_t position, uint32_t remaining, uint32_t page_tokens,
                               uint32_t max_rows = 0u) noexcept {
    if (remaining <= 1u || position + 1u >= drafter.max_seq_len) return 0u;
    uint32_t limit = std::min({drafter.verify_capacity, remaining - 1u,
                               drafter.max_seq_len - position - 1u, 15u});
    if (target.config.max_scheduled_output_rows > 0u) {
        limit = std::min(limit, target.config.max_scheduled_output_rows - 1u);
    }
    if (target.config.max_batch_rows > 0u) {
        limit = std::min(limit, target.config.max_batch_rows - 1u);
    }
    if (max_rows > 0u) {
        limit = std::min(limit, max_rows - 1u);
    }
    if (page_tokens != 0u) {
        limit = std::min(limit, page_tokens - position % page_tokens - 1u);
    }
    return limit;
}

static void extend_mtp_draft_from(const OnlineNgramHybridPrep& prep, OnlineNgramMatcher* matcher,
                                  const MtpDrafter& drafter, const Executor& target,
                                  MtpDraftResult& plan, uint32_t remaining, uint32_t page_tokens,
                                  uint32_t max_rows = 0u) {
    if (matcher == nullptr || plan.drafts == 0u || prep.skip_drafter) return;
    const uint32_t limit =
        mtp_copy_limit(drafter, target, plan.position, remaining, page_tokens, max_rows);
    if (limit < plan.drafts) return;
    plan.drafts = matcher->extend_draft_from(prep, std::span(plan.proposals).first(limit),
                                             plan.drafts, drafter.sampling.temperature != 0.0f);
}

Result<MtpIterationOutput> mtp_spec_step(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    const int32_t* precomputed_drafts,
    int32_t stop_after_token, OnlineNgramMatcher* matcher) {
    if (shelf::scheduling::is_stop_token(target.config.stop_tokens, pending_token)) {
        MtpIterationOutput stopped;
        stopped.pending_token = pending_token;
        stopped.finished = true;
        return stopped;
    }
    const auto started = std::chrono::steady_clock::now();
    OnlineNgramHybridPrep copy_prep{};
    const int32_t* active_precomputed = precomputed_drafts;
    uint32_t precomputed_count = 0u;
    if (active_precomputed == nullptr && matcher != nullptr) {
        const uint32_t limit =
            mtp_copy_limit(drafter, target, target_sequence.position, remaining_tokens, 0u);
        const uint32_t neural_k = std::min(drafter.num_drafts, limit);
        if (neural_k != 0u) {
            copy_prep = matcher->prepare_hybrid_copy(
                limit, neural_k, drafter.sampling.temperature != 0.0f);
            if (copy_prep.skip_drafter) {
                active_precomputed = copy_prep.direct.tokens.data();
                precomputed_count = copy_prep.direct.count;
                matcher->note_drafter_skipped();
            }
        }
    }
    auto draft = mtp_draft(drafter, target, target_sequence, pending_token,
                           remaining_tokens, 0u, nullptr, active_precomputed, precomputed_count);
    if (!draft.ok()) return draft.status();
    MtpDraftResult& plan = draft.value();
    if (precomputed_drafts == nullptr) {
        extend_mtp_draft_from(copy_prep, matcher, drafter, target, plan, remaining_tokens, 0u);
    }
    const hipStream_t stream = drafter.target_stream;
    if (plan.decode_only) {
        auto output = mtp_decode_only(drafter, target, target_sequence, pending_token,
                                      remaining_tokens, stream);
        if (output.ok()) {
            drafter.timing.rounds += 1u;
            drafter.timing.generated_tokens += output.value().emitted_count;
            drafter.timing.verify_rows += 1u;
            drafter.timing.round_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
        }
        return output;
    }

    const auto draft_done = std::chrono::steady_clock::now();
    if (drafter.serial_verify) {
        auto output = mtp_verify_serial(drafter, target, target_sequence, pending_token,
                                        remaining_tokens, plan, stream, stop_after_token);
        if (!output.ok()) return output.status();
        drafter.timing.rounds += 1u;
        drafter.timing.accepted_drafts += output.value().num_accepted;
        drafter.timing.generated_tokens += output.value().emitted_count;
        drafter.timing.verify_rows += static_cast<uint32_t>(drafter.last_tokens.size());
        if (output.value().num_accepted == plan.drafts)
            drafter.timing.full_accepts += 1u;
        else
            drafter.timing.partial_accepts += 1u;
        const auto finished_at = std::chrono::steady_clock::now();
        drafter.timing.draft_ms +=
            std::chrono::duration<double, std::milli>(draft_done - started).count();
        drafter.timing.verify_ms += std::chrono::duration<double, std::milli>(
            finished_at - draft_done).count();
        drafter.timing.round_ms += std::chrono::duration<double, std::milli>(
            finished_at - started).count();
        return output;
    }
    std::vector<MtpGdnRankState> rank_states = all_rank_states(drafter);
    std::vector<int32_t> verify_tokens(plan.drafts + 1u);
    verify_tokens[0] = pending_token;
    for (uint32_t i = 0u; i < plan.drafts; ++i) {
        verify_tokens[i + 1u] = plan.proposals[i];
    }
    std::vector<ExecuteBatchOptions> verify_options =
        build_verify_options(drafter, plan.drafts);
    const uint32_t verify_count = plan.drafts + 1u;
    std::vector<int32_t> sampled_buf;
    const int32_t* sampled_ptr = nullptr;
    if (drafter.tp_hook == nullptr && target.host_sampled_staging != nullptr &&
        target.host_sampled_staging_bytes >=
            static_cast<std::size_t>(verify_count) * sizeof(int32_t)) {
        if (plan.position != target_sequence.position) {
            return Status::invalid_state("target sequence position diverged from prefix",
                                         __FILE__, __LINE__);
        }
        std::vector<ScheduledRequest> requests;
        ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
            target_sequence, requests, verify_tokens.data(), verify_count, plan.position,
            verify_count, true, true,
            verify_count == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                               : ::shelf::runtime::ExecutionClass::SPEC_VERIFY,
            true, &drafter.sampling, drafter.sample_index);
        auto pending = submit_batch(target, batch, stream, verify_options[0]);
        if (!pending.ok()) return pending.status();
        auto* host_sampled = static_cast<int32_t*>(target.host_sampled_staging);
        auto verified = complete_batch_with_samples(
            target, std::move(pending.value()), stream, verify_count);
        if (!verified.ok()) return verified.status();
        sampled_ptr = host_sampled;
    } else {
        auto verified = run_target(
            drafter, target, target_sequence, verify_tokens, plan.position, true, true,
            verify_count,
            verify_count == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                               : ::shelf::runtime::ExecutionClass::SPEC_VERIFY,
            true, drafter.sampling, drafter.sample_index, &verify_options, stream);
        if (!verified.ok()) return verified.status();
        sampled_buf.assign(verify_count, -1);
        const hipError_t copy_err = hipMemcpy(
            sampled_buf.data(), verified.value().sampled_tokens.data<int32_t>(),
            sampled_buf.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
        if (copy_err != hipSuccess) {
            return Status::hip_error("mtp verify sample copy", hipGetErrorString(copy_err),
                                     __FILE__, __LINE__);
        }
        sampled_ptr = sampled_buf.data();
    }
    drafter.sample_index += static_cast<uint64_t>(verify_count);
    if (sampled_ptr[0] < 0) {
        return Status::invalid_state("mtp verify produced no sampled token", __FILE__,
                                     __LINE__);
    }
    const auto verify_done = std::chrono::steady_clock::now();
    auto output = accept_verified(
        drafter, target, target_sequence, plan.position, plan.proposals.data(),
        plan.drafts, verify_tokens, sampled_ptr, remaining_tokens, rank_states,
        rank_states, 0u, stream, false, stop_after_token);
    if (!output.ok()) return output.status();

    drafter.timing.rounds += 1u;
    drafter.timing.accepted_drafts += output.value().num_accepted;
    drafter.timing.generated_tokens += output.value().emitted_count;
    drafter.timing.verify_rows += plan.drafts + 1u;
    const auto finished_at = std::chrono::steady_clock::now();
    drafter.timing.draft_ms +=
        std::chrono::duration<double, std::milli>(draft_done - started).count();
    drafter.timing.verify_ms +=
        std::chrono::duration<double, std::milli>(verify_done - draft_done).count();
    drafter.timing.round_ms +=
        std::chrono::duration<double, std::milli>(finished_at - started).count();
    return output;
}

std::size_t mtp_batch_rank_state_reserve_bytes(
    const state::GdnStatePoolLayout& gdn, std::uint32_t spec_rows) noexcept {
    if (spec_rows == 0u) {
        return 0u;
    }
    const std::uint64_t rows = spec_rows;
    const std::size_t history = static_cast<std::size_t>(rows) * gdn.num_gdn_states *
        gdn.conv_history_stride * gdn.conv_history * sizeof(bf16_t);
    const std::uint64_t vdim = static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_v;
    const std::uint64_t qkdim = static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_k;
    const std::size_t compact = static_cast<std::size_t>(gdn.num_gdn_states) * rows *
        (vdim + qkdim + gdn.num_v_heads) * sizeof(float);
    return history + compact;
}

Result<MtpSpecBatchContext> create_mtp_spec_batch_context(
    Executor& target,
    const MtpDrafterInput& input,
    const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const MtpDrafterConfig& options,
    uint32_t max_requests,
    const std::vector<MtpGdnRankBinding>* extra_ranks,
    TpBatchHook* tp_hook) {
    if (max_requests == 0u) {
        return Status::invalid_argument("mtp batch context needs a positive slot count",
                                        __FILE__, __LINE__);
    }
    if (options.max_batch_rows < options.verify_drafts() + 1u) {
        return Status::invalid_argument("mtp batch rows are below one verify round",
                                        __FILE__, __LINE__);
    }
    MtpSpecBatchContext context;
    context.target = &target;
    const std::uint32_t spec_rows = mtp_spec_rows(max_requests, options.num_drafts, options.copy_drafts);
    context.max_rows = spec_rows;
    context.max_requests = max_requests;
    context.num_drafts = options.num_drafts;

    MtpDrafterConfig per_request = options;
    per_request.allocate_spec_buffers = false;
    const bool share_draft =
        target.qsa_state_pool != nullptr || target.ple_conv_state_pool != nullptr;

    auto make_shared = [&](const MtpDrafterInput& rank_input, gpu::GpuArena& rank_arena,
                           uint32_t local_kv_heads,
                           uint32_t tp_rank, const TensorParallelContext* tp)
        -> Result<std::unique_ptr<MtpDraftShared>> {
        auto shared = std::make_unique<MtpDraftShared>();
        shared->geometry = rank_input.geometry;
        if (local_kv_heads != 0u)
            shared->geometry.num_key_value_heads = local_kv_heads;
        const uint32_t pages =
            ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
        const uint32_t ring_pages = draft_ring_pages(options);
        auto slot_pool =
            state::SequenceSlotPool::create(rank_arena, max_requests, pages);
        if (!slot_pool.ok()) return slot_pool.status();
        shared->slot_pool =
            std::make_unique<state::SequenceSlotPool>(slot_pool.release());
        const state::GdnStatePoolLayout gdn_layout =
            mtp_draft_gdn_layout(shared->geometry);
        auto gdn_pool = state::GdnStatePool::create(rank_arena, max_requests, gdn_layout);
        if (!gdn_pool.ok()) return gdn_pool.status();
        shared->gdn_pool = std::make_unique<state::GdnStatePool>(gdn_pool.release());
        const uint32_t ring_scale = ring_pages != 0u ? max_requests + 1u : max_requests;
        auto kv_pool = state::PagedKVPool::create(
            rank_arena, (ring_pages != 0u ? ring_pages : pages) * ring_scale,
            options.page_tokens, kMtpKvLayers,
            static_cast<uint32_t>(shared->geometry.num_key_value_heads),
            static_cast<uint32_t>(shared->geometry.attention_head_dim), options.kv_dtype,
            kMtpDraftRotG4Format);
        if (!kv_pool.ok()) return kv_pool.status();
        shared->kv_pool = std::make_unique<state::PagedKVPool>(kv_pool.release());

        auto executor = create_draft_executor(rank_input, shared->geometry, options,
            max_requests, *shared->slot_pool, *shared->gdn_pool, *shared->kv_pool,
            rank_arena, tp, tp_hook, tp_rank,
            (tp == nullptr && tp_rank == 0u) ? &target : nullptr);
        if (!executor.ok()) return executor.status();
        shared->executor = executor.release();
        if (tp_rank == 0u) {
            const std::size_t prop_bytes =
                static_cast<std::size_t>(max_requests) * kMtpMaxDrafts * sizeof(int32_t);
            auto prop_view = rank_arena.allocate_aligned(prop_bytes, 256u);
            if (!prop_view.ok()) return prop_view.status();
            shared->draft_proposals_device = static_cast<int32_t*>(prop_view.release().data());
            const std::size_t step_bytes =
                static_cast<std::size_t>(max_requests) * sizeof(int32_t);
            auto step_view = rank_arena.allocate_aligned(step_bytes, 256u);
            if (!step_view.ok()) return step_view.status();
            shared->draft_step_tokens_device =
                static_cast<int32_t*>(step_view.release().data());
            shared->draft_proposals_stride = max_requests;
            const std::size_t prop_elems =
                static_cast<std::size_t>(max_requests) * kMtpMaxDrafts;
            hipError_t perr = alloc_mapped_pinned_int32(
                prop_elems, shared->proposals_pinned, shared->proposals_pinned_device);
            if (perr != hipSuccess) {
                (void)executor_shutdown(shared->executor);
                return Status::hip_error("hipHostMalloc mtp shared proposals",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
            shared->proposals_pinned_elems = prop_elems;
        }
        shared->initialized = true;
        return shared;
    };

    auto split_result = split_draft_ranks(&target, extra_ranks, tp_hook);
    if (!split_result.ok()) return split_result.status();
    const bool split = split_result.value();
    if (share_draft || split) {
        auto shared = make_shared(input, arena, options.local_kv_heads, 0u,
                                  split ? target.config.tp : nullptr);
        if (!shared.ok()) return shared.status();
        context.shared_draft = shared.release();
    }
    if (extra_ranks != nullptr) {
        for (const MtpGdnRankBinding& binding : *extra_ranks) {
            if (binding.mtp_input == nullptr) continue;
            auto peer_scope = shelf::gpu::ScopedDevice::create(binding.device);
            if (!peer_scope.ok()) {
                (void)shutdown_mtp_spec_batch_context(context);
                return peer_scope.status();
            }
            auto peer_shared = make_shared(*binding.mtp_input, *binding.arena,
                                           binding.local_kv_heads, binding.tp_rank,
                                           binding.executor->config.tp);
            if (!peer_shared.ok()) {
                (void)shutdown_mtp_spec_batch_context(context);
                return peer_shared.status();
            }
            context.peer_shared_drafts.push_back(peer_shared.release());
        }
    }
    context.drafters.reserve(max_requests);
    for (uint32_t i = 0u; i < max_requests; ++i) {
        const bool build_coarse = !split && context.shared_draft == nullptr && i == 0u;
        auto drafter = create_mtp_slot(input, &target, target_gdn_pool, arena, stream,
            per_request, extra_ranks, tp_hook, split, context.shared_draft.get(),
            context.peer_shared_drafts, build_coarse);
        if (!drafter.ok()) {
            (void)shutdown_mtp_spec_batch_context(context);
            return drafter.status();
        }
        if (!split && context.shared_draft == nullptr && i > 0u &&
            context.drafters[0]->executor.head_screen_source != nullptr) {
            Executor& dst_ex = drafter.value()->executor;
            const Executor& src_ex = context.drafters[0]->executor;
            dst_ex.head_screen_codes = src_ex.head_screen_codes;
            dst_ex.head_screen_scales = src_ex.head_screen_scales;
            dst_ex.head_screen_source = src_ex.head_screen_source;
            dst_ex.head_screen_mode = src_ex.head_screen_mode;
            dst_ex.head_screen_hot = src_ex.head_screen_hot;
        }
        context.drafters.push_back(std::move(drafter.value()));
    }

    int rank0_device = 0;
    const hipError_t rank0_device_err = hipGetDevice(&rank0_device);
    if (rank0_device_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(rank0_device_err),
                                 __FILE__, __LINE__);
    }
    if (context.shared_draft != nullptr && !mtp_fused_verify_enabled()) {
        MtpGdnRankState rank0;
        rank0.pool = &target_gdn_pool;
        rank0.stream = stream;
        rank0.device = rank0_device;
        rank0.target = &target;
        context.ranks.push_back(std::move(rank0));
        context.initialized = true;
        return context;
    }
    auto make_rank = [&](const state::GdnStatePool& pool, gpu::GpuArena& rank_arena,
                         hipStream_t rank_stream, int device,
                         Executor* executor) -> Result<MtpGdnRankState> {
        MtpGdnRankState state;
        state.pool = &pool;
        state.stream = rank_stream;
        state.device = device;
        state.target = executor;
        state.spec_pools = make_spec_pools(executor);
        auto spec_st = ::shelf::state::create_spec_state_history(
            rank_arena, state.spec_pools, spec_rows, false);
        if (!spec_st.ok()) return spec_st.status();
        state.spec_state = spec_st.release();
        auto history = create_gdn_spec_history(rank_arena, pool, spec_rows, false);
        if (!history.ok()) return history.status();
        state.history = history.release();
        const auto view = pool.device_view();
        const std::uint64_t rows = spec_rows;
        const std::uint64_t vdim = static_cast<std::uint64_t>(view.num_v_heads) * view.head_v;
        const std::uint64_t qkdim = static_cast<std::uint64_t>(view.num_v_heads) * view.head_k;
        state.compact_delta_layer_stride = rows * vdim;
        state.compact_k_layer_stride = rows * qkdim;
        state.compact_a_layer_stride = rows * view.num_v_heads;
        const std::size_t delta_bytes = static_cast<std::size_t>(view.num_gdn_states) *
            state.compact_delta_layer_stride * sizeof(float);
        const std::size_t k_bytes = static_cast<std::size_t>(view.num_gdn_states) *
            state.compact_k_layer_stride * sizeof(float);
        const std::size_t a_bytes = static_cast<std::size_t>(view.num_gdn_states) *
            state.compact_a_layer_stride * sizeof(float);
        auto delta = rank_arena.allocate_aligned(delta_bytes, 256u);
        if (!delta.ok()) return delta.status();
        state.compact_delta = static_cast<float*>(delta.release().data());
        auto kb = rank_arena.allocate_aligned(k_bytes, 256u);
        if (!kb.ok()) return kb.status();
        state.compact_k = static_cast<float*>(kb.release().data());
        auto ab = rank_arena.allocate_aligned(a_bytes, 256u);
        if (!ab.ok()) return ab.status();
        state.compact_a = static_cast<float*>(ab.release().data());
        state.gdn_key_heads = target_gdn_key_heads(
            executor,
            input.geometry.linear_num_key_heads != 0u
                ? input.geometry.linear_num_key_heads
                : 16u);
        return state;
    };

    auto rank0 = make_rank(target_gdn_pool, arena, stream, rank0_device, &target);
    if (!rank0.ok()) {
        (void)shutdown_mtp_spec_batch_context(context);
        return rank0.status();
    }
    context.ranks.push_back(std::move(rank0.value()));
    if (extra_ranks != nullptr) {
        for (const MtpGdnRankBinding& binding : *extra_ranks) {
            if (binding.pool == nullptr || binding.arena == nullptr) {
                (void)shutdown_mtp_spec_batch_context(context);
                return Status::invalid_argument("mtp batch rank binding is incomplete",
                                                __FILE__, __LINE__);
            }
            auto state = make_rank(*binding.pool, *binding.arena, binding.stream,
                                   binding.device, binding.executor);
            if (!state.ok()) {
                (void)shutdown_mtp_spec_batch_context(context);
                return state.status();
            }
            context.ranks.push_back(std::move(state.value()));
        }
    }
    context.initialized = true;
    return context;
}

Status shutdown_mtp_spec_batch_context(MtpSpecBatchContext& context) noexcept {
    Status first_error = Status::make_ok();
    for (MtpGdnRankState& rank : context.ranks) {
        Status st = shutdown_gdn_spec_history(rank.history);
        if (first_error.ok() && !st.ok()) first_error = st;
        rank.compact_delta = nullptr;
        rank.compact_k = nullptr;
        rank.compact_a = nullptr;
    }
    context.ranks.clear();
    for (std::size_t i = context.drafters.size(); i-- > 0u;) {
        if (context.drafters[i] == nullptr) continue;
        Status st = mtp_drafter_shutdown(*context.drafters[i], context.drafters[i]->target_stream);
        if (first_error.ok() && !st.ok()) first_error = st;
        context.drafters[i].reset();
    }
    auto release_shared = [&](std::unique_ptr<MtpDraftShared>& shared) {
        if (shared == nullptr) return;
        if (shared->proposals_pinned != nullptr) {
            (void)hipHostFree(shared->proposals_pinned);
            shared->proposals_pinned = nullptr;
            shared->proposals_pinned_device = nullptr;
            shared->proposals_pinned_elems = 0u;
        }
        free_pinned_mask_staging(shared->mask_staging_pinned, shared->mask_staging_bytes);
        auto scope = gpu::ScopedDevice::create(shared->executor.input_hidden.physical_device());
        Status st = scope.ok() ? executor_shutdown(shared->executor) : scope.status();
        if (first_error.ok() && !st.ok()) first_error = st;
        shared.reset();
    };
    for (auto& shared : context.peer_shared_drafts) release_shared(shared);
    context.peer_shared_drafts.clear();
    release_shared(context.shared_draft);
    context.initialized = false;
    return first_error;
}

static uint32_t available_drafts(MtpDrafter& drafter, const MtpSpecBatchSlot& slot) {
    const uint32_t cap =
        slot.precomputed_drafts != nullptr ? drafter.verify_capacity : drafter.num_drafts;
    const uint32_t requested = slot.use_slot_drafts
        ? std::min(slot.num_drafts, cap) : cap;
    if (!drafter.needs_block_align || requested == 0u) return requested;
    if (drafter.window_tokens == 0u || drafter.ring_pages == 0u ||
        drafter.last_position % kDraftWindowBlockTokens != 0u) return 0u;
    drafter.kv_valid_from = drafter.last_position;
    drafter.needs_block_align = false;
    return requested;
}

static void record_decode_gap(MtpDrafter& drafter, uint32_t position) {
    drafter.kv_valid_from = position;
    drafter.needs_block_align = true;
    if (drafter.sequence->position < drafter.sink_tokens) drafter.sink_valid = false;
}

Status mtp_draft_batch(
    MtpSpecBatchContext& context,
    std::span<const MtpSpecBatchSlot> slots,
    std::vector<MtpDraftResult>& plans,
    std::vector<char>& stopped,
    uint32_t& draft_forwards) {
    if (context.shared_draft == nullptr) {
        return Status::invalid_state("mtp batch draft needs a shared executor", __FILE__,
                                     __LINE__);
    }
    const std::size_t count = slots.size();
    plans.assign(count, MtpDraftResult{});
    stopped.assign(count, 0);
    Executor& executor = context.shared_draft->executor;
    const hipStream_t stream = context.ranks.empty() ? nullptr
                                                     : context.ranks.front().stream;
    auto& sc = context.scratch;
    auto& first_tokens = sc.draft_first_tokens;
    auto& prefix_rows = sc.draft_prefix_rows;
    auto& first_prefix = sc.draft_first_prefix;
    auto& row_begin = sc.draft_row_begin;
    auto& active = sc.draft_active;
    auto& tokens = sc.draft_tokens;
    auto& row_counts = sc.draft_row_counts;
    auto& prefixes = sc.draft_prefixes;
    auto& first_hidden_copies = sc.draft_hidden_copies;
    if (first_tokens.size() < count) first_tokens.resize(count);
    prefix_rows.assign(count, 0u);
    first_prefix.assign(count, 0u);
    row_begin.assign(count, 0u);
    active.clear();
    tokens.clear();
    row_counts.clear();
    prefixes.clear();
    first_hidden_copies.clear();
    uint32_t max_drafts = 0u;
    const bool batch_first_hidden =
        context.peer_shared_drafts.empty() && executor.input_hidden.data<void>() != nullptr;

    for (std::size_t i = 0u; i < count; ++i) {
        const MtpSpecBatchSlot& slot = slots[i];
        MtpDrafter& drafter = *slot.drafter;
        if (!slot.ignore_eos && shelf::scheduling::is_stop_token(
                                   context.target->config.stop_tokens,
                                   slot.pending_token)) {
            stopped[i] = 1;
            plans[i].decode_only = true;
            continue;
        }
        const uint32_t position = slot.sequence->position;
        if (position != drafter.last_position + drafter.last_tokens.size()) {
            return Status::invalid_state("mtp draft: target sequence diverged from drafter",
                                         __FILE__, __LINE__);
        }
        const uint32_t room = position < drafter.max_seq_len
            ? drafter.max_seq_len - position
            : 0u;
        const uint32_t requested_drafts = available_drafts(drafter, slot);
        uint32_t drafts = std::min(requested_drafts, slot.remaining_tokens - 1u);
        if (room < 2u) drafts = 0u;
        else drafts = std::min(drafts, room - 1u);
        if (slot.page_tokens != 0u) {
            const uint32_t to_boundary =
                slot.page_tokens - position % slot.page_tokens - 1u;
            drafts = std::min(drafts, to_boundary);
        }
        plans[i].position = position;
        plans[i].drafts = drafts;
        if (drafts == 0u) {
            plans[i].decode_only = true;
            continue;
        }
        const uint32_t rows = position - drafter.last_position;
        if (rows == 0u || rows > drafter.last_tokens.size()) {
            return Status::invalid_state("mtp draft: invalid target prefix", __FILE__,
                                         __LINE__);
        }
        const uint32_t required_rewind = spec_pages_for_tokens(
            drafter.last_position, drafter.sequence->kv_pool()->page_tokens());
        Status rewind = rewind_sequences(drafter, drafter.last_position,
                                         required_rewind, stream);
        if (!rewind.ok()) return rewind;
        prefix_rows[i] = rows;
        first_prefix[i] = drafter.last_position;
        first_tokens[i].resize(rows);
        for (uint32_t r = 0u; r + 1u < rows; ++r)
            first_tokens[i][r] = drafter.last_tokens[r + 1u];
        first_tokens[i][rows - 1u] = slot.pending_token;
        active.push_back(i);
        if (drafts > max_drafts) max_drafts = drafts;
    }
    if (active.empty()) return Status::make_ok();

    if (active.size() > 1u) {
        std::sort(active.begin(), active.end(), [&](std::size_t a, std::size_t b) {
            if (prefix_rows[a] != prefix_rows[b]) return prefix_rows[a] > prefix_rows[b];
            return a < b;
        });
    }

    bool all_precomputed = true;
    bool any_precomputed = false;
    bool uniform_drafts = true;
    bool any_boundary_due = false;
    uint32_t token_offset = 0u;
    for (std::size_t i : active) {
        const MtpSpecBatchSlot& slot = slots[i];
        MtpDrafter& drafter = *slot.drafter;
        const uint32_t rows = prefix_rows[i];
        row_begin[i] = token_offset;
        token_offset += rows;
        if (slot.precomputed_drafts == nullptr) all_precomputed = false;
        else any_precomputed = true;
        if (plans[i].drafts != max_drafts) uniform_drafts = false;
        if (slot.boundary_capture != nullptr &&
            slot.boundary_capture->capture != nullptr &&
            slot.page_tokens != 0u &&
            plans[i].position % slot.page_tokens == 0u) {
            any_boundary_due = true;
        }
        tokens.insert(tokens.end(), first_tokens[i].begin(), first_tokens[i].end());
        row_counts.push_back(rows);
        prefixes.push_back(first_prefix[i]);
        if (batch_first_hidden && drafter.peers.empty()) {
            const std::size_t row_bytes = drafter.hidden_width * sizeof(bf16_t);
            first_hidden_copies.push_back(DeviceCopyRange{
                static_cast<uint8_t*>(executor.input_hidden.data<void>()) +
                    static_cast<std::size_t>(row_begin[i]) * row_bytes,
                drafter.hidden_cache.data<void>(),
                static_cast<std::size_t>(rows) * row_bytes,
            });
        } else {
            Status copy = copy_hidden_to_all(drafter, drafter.hidden_cache, 0u, rows,
                                               stream, row_begin[i]);
            if (!copy.ok()) return copy;
        }
    }
    if (!first_hidden_copies.empty()) {
        Status copy = copy_device_ranges_batch(
            first_hidden_copies.data(), static_cast<uint32_t>(first_hidden_copies.size()), stream);
        if (!copy.ok()) return copy;
    }

    auto build_depth_batch = [&](const std::vector<std::size_t>& depth_active,
                                 const int32_t* token_ptr,
                                 uint32_t token_count,
                                 ::shelf::runtime::TokenIdsLocation token_location,
                                 const std::vector<uint32_t>& depth_row_counts,
                                 const std::vector<uint32_t>& depth_prefixes,
                                 bool force_prefill,
                                 bool compute_logits,
                                 uint32_t staging_slot,
                                 std::vector<ScheduledRequest>& requests,
                                 ScheduledBatch& batch,
                                 ::shelf::runtime::ExecuteBatchOptions& options) -> Status {
        requests.clear();
        requests.reserve(depth_active.size());
        uint32_t token_begin = 0u;
        for (std::size_t b = 0u; b < depth_active.size(); ++b) {
            const std::size_t i = depth_active[b];
            ScheduledRequest req;
            req.sequence = slots[i].drafter->sequence.get();
            req.handle = slots[i].drafter->sequence->request_handle();
            req.execution_class = !force_prefill && depth_row_counts[b] == 1u
                ? ::shelf::runtime::ExecutionClass::DECODE
                : ::shelf::runtime::ExecutionClass::PREFILL;
            req.token_begin = token_begin;
            req.num_tokens = depth_row_counts[b];
            req.prefix_tokens = depth_prefixes[b];
            req.compute_logits = compute_logits;
            req.sample = compute_logits;
            req.num_output_rows = 1u;
            requests.push_back(req);
            token_begin += depth_row_counts[b];
        }
        batch = ScheduledBatch{};
        batch.token_ids = token_ptr;
        batch.token_ids_location = token_location;
        batch.requests = requests;
        batch.num_tokens = token_count;
        batch.num_requests = static_cast<uint32_t>(requests.size());
        batch.num_decode_requests = 0u;
        batch.num_prefill_requests = 0u;
        for (const auto& req : requests) {
            if (req.execution_class == ::shelf::runtime::ExecutionClass::DECODE)
                ++batch.num_decode_requests;
            else
                ++batch.num_prefill_requests;
        }
        batch.num_verify_requests = 0u;
        bool all_ones = true;
        if (context.peer_shared_drafts.empty()) {
            for (std::size_t b = 0u; b < depth_active.size(); ++b) {
                if (!draft_window_mask_is_all_ones(
                        *slots[depth_active[b]].drafter, depth_prefixes[b],
                        depth_row_counts[b])) {
                    all_ones = false;
                    break;
                }
            }
        } else {
            for (std::size_t i : depth_active) {
                if (slots[i].drafter->window_tokens != 0u) {
                    all_ones = false;
                    break;
                }
            }
        }
        if (!all_ones && token_count != 0u) {
            const uint32_t mask_bytes = context.drafters.empty() ? 0u : context.drafters.front()->mask_bytes;
            void* dst = executor.input_mask.data<void>();
            if (dst != nullptr && mask_bytes != 0u) {
                const std::size_t total_bytes =
                    static_cast<std::size_t>(token_count) * mask_bytes;
                auto fill_into = [&](std::uint8_t* buffer) {
                    std::memset(buffer, 0, total_bytes);
                    uint32_t row_off = 0u;
                    for (std::size_t b = 0u; b < depth_active.size(); ++b) {
                        const MtpDrafter& d = *slots[depth_active[b]].drafter;
                        if (d.window_tokens == 0u) {
                            std::memset(
                                buffer + static_cast<std::size_t>(row_off) * mask_bytes,
                                0xFF, static_cast<std::size_t>(depth_row_counts[b]) * mask_bytes);
                        } else {
                            fill_draft_window_mask_rows(
                                buffer + static_cast<std::size_t>(row_off) * mask_bytes,
                                mask_bytes, d.sink_tokens, d.window_tokens, depth_prefixes[b],
                                depth_row_counts[b], d.kv_valid_from, d.sink_valid);
                        }
                        row_off += depth_row_counts[b];
                    }
                };
                if (context.peer_shared_drafts.empty()) {
                    Status alloc = ensure_pinned_mask_staging(
                        context.shared_draft->mask_staging_pinned,
                        context.shared_draft->mask_staging_bytes, total_bytes);
                    if (!alloc.ok()) return alloc;
                    uint8_t* pinned =
                        context.shared_draft->mask_staging_pinned[staging_slot & 1u];
                    fill_into(pinned);
                    Status st = upload_window_mask(
                        *slots[depth_active.front()].drafter, {pinned, total_bytes}, stream, false);
                    if (!st.ok()) return st;
                } else {
                    std::vector<std::uint8_t> host(total_bytes, 0u);
                    fill_into(host.data());
                    Status st = upload_window_mask(
                        *slots[depth_active.front()].drafter, host, stream, true);
                    if (!st.ok()) return st;
                }
            }
        }
        const bool allow_graph =
            !force_prefill || depth_active.size() <= 4u || mtp_draft0_graph_enabled();
        options = ::shelf::runtime::ExecuteBatchOptions{};
        options.use_verify_graph =
            compute_logits && allow_graph && token_count <= 64u && depth_active.size() <= 16u;
        options.mask_all_ones = all_ones;
        options.staging_slot = staging_slot & 1u;
        options.require_exact_logits = !compute_logits;
        return Status::make_ok();
    };
    auto submit_depth = [&](const std::vector<std::size_t>& depth_active,
                            const int32_t* token_ptr,
                            uint32_t token_count,
                            ::shelf::runtime::TokenIdsLocation token_location,
                            const std::vector<uint32_t>& depth_row_counts,
                            const std::vector<uint32_t>& depth_prefixes,
                            bool force_prefill,
                            bool compute_logits,
                            uint32_t staging_slot) -> Result<PendingBatch> {
        ScheduledBatch batch;
        ::shelf::runtime::ExecuteBatchOptions options;
        Status built = build_depth_batch(depth_active, token_ptr, token_count, token_location,
                                         depth_row_counts, depth_prefixes, force_prefill,
                                         compute_logits, staging_slot, sc.draft_requests,
                                         batch, options);
        if (!built.ok()) return built;
        return submit_batch(executor, batch, stream, options);
    };
    auto execute_depth = [&](const std::vector<std::size_t>& depth_active,
                             const int32_t* token_ptr,
                             uint32_t token_count,
                             ::shelf::runtime::TokenIdsLocation token_location,
                             const std::vector<uint32_t>& depth_row_counts,
                             const std::vector<uint32_t>& depth_prefixes,
                             bool force_prefill,
                             bool compute_logits = true)
        -> Result<BatchExecutionOutput> {
        ScheduledBatch batch;
        ::shelf::runtime::ExecuteBatchOptions options;
        Status built = build_depth_batch(depth_active, token_ptr, token_count, token_location,
                                         depth_row_counts, depth_prefixes, force_prefill,
                                         compute_logits, 0u, sc.draft_requests, batch, options);
        if (!built.ok()) return built;
        if (context.peer_shared_drafts.empty()) {
            return execute_batch(executor, batch, stream, options);
        }
        auto* hook = context.drafters.empty()
            ? nullptr
            : context.drafters.front()->tp_hook;
        if (hook == nullptr) {
            return Status::invalid_state("mtp batch peers need a tp coordinator",
                                         __FILE__, __LINE__);
        }
        std::vector<::shelf::runtime::TpAuxRank> aux;
        aux.reserve(1u + context.peer_shared_drafts.size());
        ::shelf::runtime::TpAuxRank leader;
        leader.executor = &executor;
        leader.sequences.reserve(depth_active.size());
        for (std::size_t i : depth_active)
            leader.sequences.push_back(slots[i].drafter->sequence.get());
        aux.push_back(std::move(leader));
        for (std::size_t r = 0u; r < context.peer_shared_drafts.size(); ++r) {
            ::shelf::runtime::TpAuxRank peer;
            peer.executor = &context.peer_shared_drafts[r]->executor;
            peer.sequences.reserve(depth_active.size());
            for (std::size_t i : depth_active) {
                const MtpDrafter& leader_drafter = *slots[i].drafter;
                peer.sequences.push_back(leader_drafter.peers[r].sequence);
            }
            aux.push_back(std::move(peer));
        }
        return ::shelf::runtime::detail::execute_aux_ranks(*hook, batch, aux, options);
    };
    auto copy_sampled_host = [](const gpu::Tensor& tensor, std::size_t n)
        -> Result<std::vector<int32_t>> {
        std::vector<int32_t> sampled(n, -1);
        const hipError_t err = hipMemcpy(
            sampled.data(), tensor.data<int32_t>(), n * sizeof(int32_t),
            hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return Status::hip_error("mtp batch draft sample copy",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return sampled;
    };

    const bool all_single_row = std::all_of(
        row_counts.begin(), row_counts.end(), [](uint32_t r) { return r == 1u; });
    const bool device_pipeline =
        !all_precomputed && !any_precomputed && uniform_drafts &&
        context.peer_shared_drafts.empty() &&
        context.shared_draft->draft_proposals_device != nullptr &&
        context.shared_draft->draft_step_tokens_device != nullptr &&
        max_drafts > 0u;
    if (device_pipeline && !executor.cpu_moe && !any_boundary_due &&
        context.shared_draft->proposals_pinned != nullptr) {
        int32_t* step_dev = context.shared_draft->draft_step_tokens_device;
        int32_t* pinned = context.shared_draft->proposals_pinned;
        const uint32_t stride = context.shared_draft->draft_proposals_stride;
        const std::size_t active_bytes = active.size() * sizeof(int32_t);
        auto check_async_slot0 = [&]() -> Status {
            const auto* host_status =
                static_cast<const uint32_t*>(executor.host_status_staging);
            if (host_status != nullptr &&
                host_status[0] !=
                    static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE)) {
                return Status::invalid_state(
                    "mtp pipelined batch draft did not complete", __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
        auto first_pending = submit_depth(
            active, tokens.data(), static_cast<uint32_t>(tokens.size()),
            ::shelf::runtime::TokenIdsLocation::Host, row_counts, prefixes,
            !all_single_row, true, 0u);
        if (!first_pending.ok()) {
            (void)hipStreamSynchronize(stream);
            return first_pending.status();
        }
        DraftPipelineGuard pipeline{executor, stream};
        ++draft_forwards;
        const int32_t* d0_sampled =
            first_pending.value().output.sampled_tokens.data<int32_t>();
        if (max_drafts == 1u) {
            hipError_t err = hipMemcpyAsync(
                pinned, d0_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft pinned proposal d2h",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            auto completed = complete_batch(executor, std::move(first_pending.value()), stream);
            if (!completed.ok()) return completed.status();
            for (std::size_t b = 0u; b < active.size(); ++b) {
                plans[active[b]].proposals[0] = pinned[b];
            }
        } else {
            int32_t* pinned_dev = context.shared_draft->proposals_pinned_device;
            const bool fused_handoff =
                pinned_dev != nullptr &&
                executor.input_hidden.data<void>() != nullptr &&
                active.size() <= ::shelf::kernel::kMtpBatchOpMaxEntries;
            const uint32_t row_bytes = static_cast<uint32_t>(
                slots[active[0]].drafter->hidden_width * sizeof(bf16_t));
            if (fused_handoff) {
                ::shelf::kernel::MtpDepthHandoffArgs h{};
                h.sampled_in = d0_sampled;
                h.step_tokens_out = step_dev;
                h.proposals_out = pinned_dev;
                h.hidden_src = static_cast<const uint8_t*>(
                    executor.normed_token_hidden.data<void>());
                h.hidden_dst = static_cast<uint8_t*>(executor.input_hidden.data<void>());
                h.count = static_cast<uint32_t>(active.size());
                h.row_bytes = row_bytes;
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    const std::size_t i = active[b];
                    h.src_rows[b] = row_begin[i] + prefix_rows[i] - 1u;
                }
                Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                if (!hst.ok()) return hst;
            } else {
                hipError_t err = hipMemcpyAsync(
                    pinned, d0_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch draft pinned proposal d2h",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                err = hipMemcpyAsync(step_dev, d0_sampled, active_bytes,
                                     hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch draft step token copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                if (executor.input_hidden.data<void>() != nullptr && !active.empty()) {
                    sc.copy_ranges.clear();
                    auto* dst_base = static_cast<uint8_t*>(executor.input_hidden.data<void>());
                    const auto* src_base =
                        static_cast<const uint8_t*>(executor.normed_token_hidden.data<void>());
                    for (std::size_t b = 0u; b < active.size(); ++b) {
                        const std::size_t i = active[b];
                        const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                        sc.copy_ranges.push_back(DeviceCopyRange{
                            dst_base + b * row_bytes,
                            src_base + static_cast<std::size_t>(source_row) * row_bytes,
                            row_bytes,
                        });
                    }
                    Status copy = copy_device_ranges_batch(
                        sc.copy_ranges.data(), static_cast<uint32_t>(sc.copy_ranges.size()),
                        stream);
                    if (!copy.ok()) return copy;
                } else {
                    for (std::size_t b = 0u; b < active.size(); ++b) {
                        const std::size_t i = active[b];
                        const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                        Status copy = copy_hidden_to_input(
                            *slots[i].drafter, executor.normed_token_hidden, source_row, 1u,
                            stream, static_cast<uint32_t>(b));
                        if (!copy.ok()) return copy;
                    }
                }
            }
            Status rel0 = release_pending_batch_async(executor, std::move(first_pending.value()));
            if (!rel0.ok()) return rel0;
            bool slot0_unverified = true;
            row_counts.assign(active.size(), 1u);
            for (uint32_t depth = 1u; depth < max_drafts; ++depth) {
                const uint32_t slot_idx = depth & 1u;
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    prefixes[b] = plans[active[b]].position + depth - 1u;
                }
                auto depth_pending = submit_depth(
                    active, step_dev, static_cast<uint32_t>(active.size()),
                    ::shelf::runtime::TokenIdsLocation::Device, row_counts, prefixes,
                    false, true, slot_idx);
                if (!depth_pending.ok()) return depth_pending.status();
                ++draft_forwards;
                const int32_t* dd_sampled =
                    depth_pending.value().output.sampled_tokens.data<int32_t>();
                const bool sync_now = (depth + 1u == max_drafts) || (slot_idx == 1u);
                if (depth + 1u < max_drafts) {
                    if (fused_handoff) {
                        ::shelf::kernel::MtpDepthHandoffArgs h{};
                        h.sampled_in = dd_sampled;
                        h.step_tokens_out = step_dev;
                        h.proposals_out =
                            pinned_dev + static_cast<std::size_t>(depth) * stride;
                        h.hidden_src = static_cast<const uint8_t*>(
                            executor.normed_token_hidden.data<void>());
                        h.hidden_dst = static_cast<uint8_t*>(executor.input_hidden.data<void>());
                        h.count = static_cast<uint32_t>(active.size());
                        h.row_bytes = row_bytes;
                        for (std::size_t b = 0u; b < active.size(); ++b) {
                            h.src_rows[b] = static_cast<uint32_t>(b);
                        }
                        Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                        if (!hst.ok()) return hst;
                    } else {
                        hipError_t err = hipMemcpyAsync(
                            pinned + static_cast<std::size_t>(depth) * stride,
                            dd_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp batch draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                        err = hipMemcpyAsync(step_dev, dd_sampled, active_bytes,
                                             hipMemcpyDeviceToDevice, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp batch draft step token copy",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                        if (executor.input_hidden.data<void>() != nullptr && !active.empty()) {
                            const std::size_t total_copy_bytes =
                                active.size() * row_bytes;
                            err = hipMemcpyAsync(
                                executor.input_hidden.data<void>(),
                                executor.normed_token_hidden.data<void>(),
                                total_copy_bytes, hipMemcpyDeviceToDevice, stream);
                            if (err != hipSuccess) {
                                return Status::hip_error("mtp batch draft hidden copy",
                                                         hipGetErrorString(err), __FILE__,
                                                         __LINE__);
                            }
                        } else {
                            for (std::size_t b = 0u; b < active.size(); ++b) {
                                const std::size_t i = active[b];
                                Status copy = copy_hidden_to_input(
                                    *slots[i].drafter, executor.normed_token_hidden,
                                    static_cast<uint32_t>(b), 1u, stream,
                                    static_cast<uint32_t>(b));
                                if (!copy.ok()) return copy;
                            }
                        }
                    }
                }
                if (sync_now) {
                    if (depth + 1u == max_drafts) {
                        hipError_t err = hipMemcpyAsync(
                            pinned + static_cast<std::size_t>(depth) * stride,
                            dd_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp batch draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                    }
                    auto completed =
                        complete_batch(executor, std::move(depth_pending.value()), stream);
                    if (!completed.ok()) return completed.status();
                    if (slot0_unverified) {
                        Status st = check_async_slot0();
                        if (!st.ok()) return st;
                        slot0_unverified = false;
                    }
                } else {
                    Status rel = release_pending_batch_async(executor, std::move(depth_pending.value()));
                    if (!rel.ok()) return rel;
                    slot0_unverified = true;
                }
            }
            for (uint32_t depth = 0u; depth < max_drafts; ++depth) {
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    plans[active[b]].proposals[depth] =
                        pinned[static_cast<std::size_t>(depth) * stride + b];
                }
            }
        }
        pipeline.completed = true;
        return Status::make_ok();
    }
    auto first = execute_depth(
        active, tokens.data(), static_cast<uint32_t>(tokens.size()),
        ::shelf::runtime::TokenIdsLocation::Host, row_counts, prefixes, !all_single_row,
        !all_precomputed);
    if (!first.ok()) return first.status();
    ++draft_forwards;
    if (device_pipeline) {
        int32_t* prop_dev = context.shared_draft->draft_proposals_device;
        int32_t* step_dev = context.shared_draft->draft_step_tokens_device;
        const uint32_t stride = context.shared_draft->draft_proposals_stride;
        const std::size_t active_bytes = active.size() * sizeof(int32_t);
        if (max_drafts == 1u) {
            auto sampled = copy_sampled_host(first.value().sampled_tokens, active.size());
            if (!sampled.ok()) return sampled.status();
            for (std::size_t b = 0u; b < active.size(); ++b) {
                plans[active[b]].proposals[0] = sampled.value()[b];
            }
            for (std::size_t i = 0u; i < count; ++i) {
                if (!stopped[i] && !plans[i].decode_only)
                    capture_mtp_draft_boundary(*slots[i].drafter, slots[i].boundary_capture,
                                               plans[i].position, slots[i].page_tokens, stream);
            }
        } else {
            hipError_t err = hipMemcpyAsync(
                prop_dev, first.value().sampled_tokens.data<int32_t>(), active_bytes,
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft device proposal copy",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                step_dev, first.value().sampled_tokens.data<int32_t>(), active_bytes,
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft step token copy",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            for (std::size_t b = 0u; b < active.size(); ++b) {
                const std::size_t i = active[b];
                const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                Status copy = copy_hidden_to_all(
                    *slots[i].drafter, executor.normed_token_hidden, source_row, 1u, stream,
                    static_cast<uint32_t>(b));
                if (!copy.ok()) return copy;
            }
            for (std::size_t i = 0u; i < count; ++i) {
                if (!stopped[i] && !plans[i].decode_only)
                    capture_mtp_draft_boundary(*slots[i].drafter, slots[i].boundary_capture,
                                               plans[i].position, slots[i].page_tokens, stream);
            }
            row_counts.assign(active.size(), 1u);
            for (uint32_t depth = 1u; depth < max_drafts; ++depth) {
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    prefixes[b] = plans[active[b]].position + depth - 1u;
                }
                auto sampled = execute_depth(
                    active, step_dev, static_cast<uint32_t>(active.size()),
                    ::shelf::runtime::TokenIdsLocation::Device, row_counts, prefixes, false);
                if (!sampled.ok()) return sampled.status();
                ++draft_forwards;
                err = hipMemcpyAsync(
                    prop_dev + static_cast<std::size_t>(depth) * stride,
                    sampled.value().sampled_tokens.data<int32_t>(), active_bytes,
                    hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch draft device proposal copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                if (depth + 1u < max_drafts) {
                    err = hipMemcpyAsync(
                        step_dev, sampled.value().sampled_tokens.data<int32_t>(), active_bytes,
                        hipMemcpyDeviceToDevice, stream);
                    if (err != hipSuccess) {
                        return Status::hip_error("mtp batch draft step token copy",
                                                 hipGetErrorString(err), __FILE__, __LINE__);
                    }
                    for (std::size_t b = 0u; b < active.size(); ++b) {
                        const std::size_t i = active[b];
                        Status copy = copy_hidden_to_all(
                            *slots[i].drafter, executor.normed_token_hidden,
                            static_cast<uint32_t>(b), 1u, stream,
                            static_cast<uint32_t>(b));
                        if (!copy.ok()) return copy;
                    }
                }
            }
            const std::size_t total_elems =
                static_cast<std::size_t>(max_drafts - 1u) * stride + active.size();
            std::vector<int32_t> host_proposals(total_elems, -1);
            err = hipMemcpy(host_proposals.data(), prop_dev,
                            total_elems * sizeof(int32_t), hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft proposals d2h",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            for (uint32_t depth = 0u; depth < max_drafts; ++depth) {
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    plans[active[b]].proposals[depth] =
                        host_proposals[static_cast<std::size_t>(depth) * stride + b];
                }
            }
        }
    } else {
        std::vector<int32_t> first_sampled;
        if (!all_precomputed) {
            auto sampled = copy_sampled_host(first.value().sampled_tokens, active.size());
            if (!sampled.ok()) return sampled.status();
            first_sampled = sampled.release();
        }
        for (std::size_t b = 0u; b < active.size(); ++b) {
            const std::size_t i = active[b];
            if (slots[i].precomputed_drafts != nullptr) {
                std::copy_n(slots[i].precomputed_drafts, plans[i].drafts,
                            plans[i].proposals.begin());
                continue;
            }
            plans[i].proposals[0] = first_sampled[b];
            if (1u < plans[i].drafts) {
                const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                Status copy = copy_hidden_to_all(
                    *slots[i].drafter, executor.normed_token_hidden, source_row, 1u, stream,
                    static_cast<uint32_t>(i));
                if (!copy.ok()) return copy;
            }
        }
        for (std::size_t i = 0u; i < count; ++i) {
            if (!stopped[i] && !plans[i].decode_only)
                capture_mtp_draft_boundary(*slots[i].drafter, slots[i].boundary_capture,
                                           plans[i].position, slots[i].page_tokens, stream);
        }
        for (uint32_t depth = 1u; depth < max_drafts; ++depth) {
            active.clear();
            tokens.clear();
            row_counts.clear();
            prefixes.clear();
            for (std::size_t i = 0u; i < count; ++i) {
                if (plans[i].decode_only || slots[i].precomputed_drafts != nullptr ||
                    depth >= plans[i].drafts) {
                    continue;
                }
                active.push_back(i);
                tokens.push_back(plans[i].proposals[depth - 1u]);
                row_counts.push_back(1u);
                prefixes.push_back(plans[i].position + depth - 1u);
            }
            if (active.empty()) break;
            for (std::size_t b = 0u; b < active.size(); ++b) {
                const std::size_t i = active[b];
                if (i == b) continue;
                Status compact = copy_hidden_to_all(
                    *slots[i].drafter, executor.input_hidden, static_cast<uint32_t>(i), 1u,
                    stream, static_cast<uint32_t>(b));
                if (!compact.ok()) return compact;
            }
            auto sampled_out = execute_depth(
                active, tokens.data(), static_cast<uint32_t>(tokens.size()),
                ::shelf::runtime::TokenIdsLocation::Host, row_counts, prefixes, false);
            if (!sampled_out.ok()) return sampled_out.status();
            ++draft_forwards;
            auto sampled = copy_sampled_host(sampled_out.value().sampled_tokens, active.size());
            if (!sampled.ok()) return sampled.status();
            for (std::size_t b = 0u; b < active.size(); ++b) {
                const std::size_t i = active[b];
                plans[i].proposals[depth] = sampled.value()[b];
                if (depth + 1u < plans[i].drafts) {
                    Status copy = copy_hidden_to_all(
                        *slots[i].drafter, executor.normed_token_hidden,
                        static_cast<uint32_t>(b), 1u, stream, static_cast<uint32_t>(i));
                    if (!copy.ok()) return copy;
                }
            }
        }
    }
    return Status::make_ok();
}

Result<MtpSpecBatchOutput> mtp_verify_wavefront(
    MtpSpecBatchContext& context,
    std::span<const MtpSpecBatchSlot> slots) {
    const std::size_t count = slots.size();
    MtpSpecBatchOutput out;
    out.slots.resize(count);
    std::vector<MtpDraftResult> plans(count);
    std::vector<std::vector<int32_t>> verify_tokens(count);
    std::vector<MtpIterationOutput> results(count);
    std::vector<uint32_t> accepted(count, 0u);
    std::vector<uint32_t> committed(count, 0u);
    std::vector<char> active(count, 0);
    std::vector<char> stopped(count, 0);
    uint32_t max_drafts = 0u;

    for (std::size_t i = 0u; i < count; ++i) {
        if (slots[i].drafter == nullptr || slots[i].sequence == nullptr) {
            return Status::invalid_argument("mtp batch: slot is incomplete", __FILE__,
                                            __LINE__);
        }
    }
    uint32_t draft_forwards = 0u;
    OnlineNgramHybridPrep copy_prep{};
    MtpSpecBatchSlot hybrid_slot{};
    std::span<const MtpSpecBatchSlot> draft_slots = slots;
    if (count == 1u && slots[0].matcher != nullptr && slots[0].precomputed_drafts == nullptr &&
        (slots[0].ignore_eos ||
         !shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                           slots[0].pending_token))) {
        const uint32_t limit = mtp_copy_limit(*slots[0].drafter, *context.target,
                                              slots[0].sequence->position,
                                              slots[0].remaining_tokens, slots[0].page_tokens,
                                              context.max_rows);
        const uint32_t neural_k = std::min(available_drafts(*slots[0].drafter, slots[0]), limit);
        if (neural_k != 0u) {
            copy_prep = slots[0].matcher->prepare_hybrid_copy(
                limit, neural_k, slots[0].drafter->sampling.temperature != 0.0f);
            if (copy_prep.skip_drafter) {
                hybrid_slot = slots[0];
                hybrid_slot.precomputed_drafts = copy_prep.direct.tokens.data();
                hybrid_slot.num_drafts = copy_prep.direct.count;
                hybrid_slot.use_slot_drafts = true;
                draft_slots = std::span<const MtpSpecBatchSlot>(&hybrid_slot, 1u);
                slots[0].matcher->note_drafter_skipped();
            }
        }
    }
    Status drafted = mtp_draft_batch(context, draft_slots, plans, stopped, draft_forwards);
    if (!drafted.ok()) return drafted;
    if (count == 1u && slots[0].precomputed_drafts == nullptr) {
        extend_mtp_draft_from(copy_prep, slots[0].matcher, *slots[0].drafter, *context.target,
                              plans[0], slots[0].remaining_tokens, slots[0].page_tokens,
                              context.max_rows);
    }
    for (std::size_t i = 0u; i < count; ++i) {
        const MtpSpecBatchSlot& slot = slots[i];
        results[i].pending_token = slot.pending_token;
        if (stopped[i] != 0) {
            results[i].finished = true;
            continue;
        }
        if (plans[i].decode_only) {
            verify_tokens[i].assign(1u, slot.pending_token);
        } else {
            verify_tokens[i].resize(plans[i].drafts + 1u);
            verify_tokens[i][0] = slot.pending_token;
            for (uint32_t d = 0u; d < plans[i].drafts; ++d)
                verify_tokens[i][d + 1u] = plans[i].proposals[d];
        }
        if (plans[i].drafts > max_drafts) max_drafts = plans[i].drafts;
        active[i] = 1;
    }

    const hipStream_t stream = context.ranks.empty() ? nullptr
                                                     : context.ranks.front().stream;
    const auto started = std::chrono::steady_clock::now();
    const std::size_t kWavefrontChunk = mtp_wavefront_enabled() ? 4u : 1u;
    for (uint32_t depth = 0u; depth <= max_drafts; ++depth) {
        std::vector<std::size_t> depth_slots;
        for (std::size_t i = 0u; i < count; ++i) {
            if (active[i] != 0 && depth <= plans[i].drafts) depth_slots.push_back(i);
        }
        for (std::size_t begin = 0u; begin < depth_slots.size();
             begin += kWavefrontChunk) {
            const std::size_t end = std::min(begin + kWavefrontChunk, depth_slots.size());
            std::vector<int32_t> token_ids;
            std::vector<ScheduledRequest> requests;
            for (std::size_t k = begin; k < end; ++k) {
                const std::size_t i = depth_slots[k];
                ScheduledRequest req;
                req.sequence = slots[i].sequence;
                req.handle = slots[i].sequence->request_handle();
                req.execution_class = ::shelf::runtime::ExecutionClass::DECODE;
                req.token_begin = static_cast<uint32_t>(token_ids.size());
                req.num_tokens = 1u;
                req.prefix_tokens = plans[i].position + depth;
                req.compute_logits = true;
                req.sample = true;
                req.num_output_rows = 1u;
                req.sampling = slots[i].drafter->sampling;
                req.sampling_index = slots[i].drafter->sample_index + depth;
                token_ids.push_back(verify_tokens[i][depth]);
                requests.push_back(req);
            }

            ScheduledBatch batch;
            batch.token_ids = token_ids.data();
            batch.token_ids_location = ::shelf::runtime::TokenIdsLocation::Host;
            batch.requests = requests;
            batch.num_tokens = static_cast<uint32_t>(token_ids.size());
            batch.num_requests = static_cast<uint32_t>(requests.size());
            batch.num_decode_requests = batch.num_requests;
            batch.num_verify_requests = 0u;
            batch.num_prefill_requests = 0u;
            batch.speculative_verify = false;

            MtpDrafter& leader = *slots[depth_slots[begin]].drafter;
            auto executed = leader.tp_hook != nullptr
                ? leader.tp_hook->on_execute(batch)
                : execute_batch(*context.target, batch, stream);
            if (!executed.ok()) return executed.status();
            const BatchExecutionOutput output = executed.release();
            if (output.num_outputs < requests.size()) {
                return Status::invalid_state("mtp wavefront output rows mismatch",
                                             __FILE__, __LINE__);
            }
            std::vector<int32_t> sampled(requests.size(), -1);
            const hipError_t copy = hipMemcpy(
                sampled.data(), output.sampled_tokens.data<int32_t>(),
                sampled.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
            if (copy != hipSuccess) {
                return Status::hip_error("mtp wavefront sample copy",
                                         hipGetErrorString(copy), __FILE__, __LINE__);
            }
            for (std::size_t b = 0u; b < requests.size(); ++b) {
                const std::size_t i = depth_slots[begin + b];
                log_top2(output.logits, static_cast<uint32_t>(b), "safe",
                         plans[i].position + depth, static_cast<uint32_t>(i));
            }
            ++out.verify_chunks;
            for (std::size_t b = 0u; b < requests.size(); ++b) {
                const std::size_t i = depth_slots[begin + b];
                MtpDrafter& drafter = *slots[i].drafter;
                Status cache = cache_target_hidden(drafter, *context.target, b, 1u, depth,
                                                   stream);
                if (!cache.ok()) return cache;
                committed[i] = depth + 1u;
                bool keep_verifying = false;
                if (depth == plans[i].drafts) {
                    accepted[i] = plans[i].drafts;
                    results[i].emitted[results[i].emitted_count++] = sampled[b];
                    results[i].pending_token = sampled[b];
                } else if (spec_accept_serial_draft(sampled[b], plans[i].proposals[depth], slots[i].stop_after_token)) {
                    accepted[i] = depth + 1u;
                    results[i].emitted[results[i].emitted_count++] =
                        plans[i].proposals[depth];
                    results[i].pending_token = plans[i].proposals[depth];
                    keep_verifying = true;
                } else {
                    results[i].emitted[results[i].emitted_count++] = sampled[b];
                    results[i].pending_token = sampled[b];
                }
                results[i].finished = !slots[i].ignore_eos && shelf::scheduling::is_stop_token(
                    context.target->config.stop_tokens,
                    results[i].emitted[results[i].emitted_count - 1u]);
                if (!keep_verifying || results[i].finished ||
                    results[i].emitted_count >= slots[i].remaining_tokens) {
                    active[i] = 0;
                }
            }
        }
    }

    for (std::size_t i = 0u; i < count; ++i) {
        MtpDrafter& drafter = *slots[i].drafter;
        results[i].num_accepted = accepted[i];
        if (stopped[i] == 0) {
            drafter.sample_index += committed[i];
            drafter.last_tokens.assign(verify_tokens[i].begin(),
                                       verify_tokens[i].begin() + committed[i]);
            drafter.last_position = plans[i].position;
            drafter.last_hidden_offset = 0u;
            if (plans[i].decode_only) record_decode_gap(drafter, plans[i].position);
            slots[i].sequence->position = plans[i].position + committed[i];
            drafter.timing.rounds += 1u;
            drafter.timing.accepted_drafts += accepted[i];
            drafter.timing.generated_tokens += results[i].emitted_count;
            drafter.timing.verify_rows += committed[i];
            if (accepted[i] == plans[i].drafts)
                drafter.timing.full_accepts += 1u;
            else
                drafter.timing.partial_accepts += 1u;
        }
        out.slots[i] = results[i];
        out.total_rows += committed[i];
    }
    out.rounds = 1u;
    out.draft_forwards = draft_forwards;
    out.round_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - started)
                       .count();
    return out;
}

Result<MtpSpecBatchOutput> mtp_spec_step_batch(
    MtpSpecBatchContext& context,
    std::span<const MtpSpecBatchSlot> slots) {
    if (!context.initialized || context.target == nullptr) {
        return Status::invalid_state("mtp batch: context is not initialized", __FILE__,
                                     __LINE__);
    }
    if (slots.empty()) {
        return Status::invalid_argument("mtp batch: no slots", __FILE__, __LINE__);
    }
    if (slots.size() > context.max_requests) {
        return Status::out_of_range("mtp batch: more slots than the context holds",
                                    __FILE__, __LINE__);
    }
    for (const auto& slot : slots) {
        if (slot.drafter == nullptr || slot.sequence == nullptr || slot.remaining_tokens == 0u) {
            return Status::invalid_argument("mtp batch: no runnable request in slot", __FILE__, __LINE__);
        }
    }
    if (slots.front().drafter->serial_verify) {
        return mtp_verify_wavefront(context, slots);
    }
    const auto started = std::chrono::steady_clock::now();
    MtpSpecBatchOutput out;
    out.slots.resize(slots.size());
    auto& sc = context.scratch;
    auto& drafts = sc.drafts;
    auto& stopped_slot = sc.stopped_slot;
    auto& batch_stopped = sc.batch_stopped;
    drafts.assign(slots.size(), MtpDraftResult{});
    stopped_slot.assign(slots.size(), 0);
    batch_stopped.assign(slots.size(), 0);
    uint32_t total_rows = 0u;
    uint32_t draft_forwards = 0u;
    const auto& target_config = context.target->config;
    const uint32_t verify_row_budget = context.target->verify_batch_row_budget();
    const std::size_t chunk_max_requests = verify_row_budget != 0u
        ? kernel::GdnCommitBatch::capacity : ::shelf::kernel::kGdnRecurrenceVerifyMaxRequests;
    const uint32_t kernel_max_rows = verify_row_budget != 0u
        ? verify_row_budget : ::shelf::kernel::kGdnRecurrenceVerifyBatchRows;
    const uint32_t chunk_max_rows = std::min({kernel_max_rows, context.max_rows,
        target_config.max_batch_rows, target_config.max_scheduled_output_rows});
    auto snap_multi_copy_count = [](uint32_t count, uint32_t base_k) noexcept -> uint32_t {
        if (count <= base_k) return count;
        if (count >= 15u) return 15u;
        if (count >= 7u && 7u >= base_k) return 7u;
        return base_k;
    };
    if (context.shared_draft != nullptr) {
        auto& copy_preps = sc.copy_preps;
        auto& hybrid_slots = sc.hybrid_slots;
        auto& base_drafts = sc.base_drafts;
        copy_preps.assign(slots.size(), OnlineNgramHybridPrep{});
        base_drafts.assign(slots.size(), 0u);
        std::span<const MtpSpecBatchSlot> draft_slots = slots;
        bool all_skip_applied = false;
        if (slots.size() == 1u) {
            if (slots[0].matcher != nullptr && slots[0].precomputed_drafts == nullptr &&
                (slots[0].ignore_eos ||
                 !shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                                   slots[0].pending_token))) {
                const uint32_t limit = mtp_copy_limit(*slots[0].drafter, *context.target,
                                                      slots[0].sequence->position,
                                                      slots[0].remaining_tokens,
                                                      slots[0].page_tokens, context.max_rows);
                const uint32_t neural_k =
                    std::min(available_drafts(*slots[0].drafter, slots[0]), limit);
                if (neural_k != 0u) {
                    copy_preps[0] = slots[0].matcher->prepare_hybrid_copy(
                        limit, neural_k, slots[0].drafter->sampling.temperature != 0.0f);
                    if (copy_preps[0].skip_drafter) {
                        hybrid_slots.assign(1u, slots[0]);
                        hybrid_slots[0].precomputed_drafts = copy_preps[0].direct.tokens.data();
                        hybrid_slots[0].num_drafts = copy_preps[0].direct.count;
                        hybrid_slots[0].use_slot_drafts = true;
                        draft_slots = hybrid_slots;
                        slots[0].matcher->note_drafter_skipped();
                        all_skip_applied = true;
                    }
                }
            }
        } else if (slots.size() <= 4u) {
            uint32_t active_draft_slots = 0u;
            uint32_t skip_slots = 0u;
            bool all_have_matcher = true;
            for (std::size_t i = 0u; i < slots.size(); ++i) {
                const MtpSpecBatchSlot& slot = slots[i];
                if (!slot.ignore_eos &&
                    shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                                     slot.pending_token)) {
                    continue;
                }
                const uint32_t position = slot.sequence->position;
                const uint32_t room = position < slot.drafter->max_seq_len
                    ? slot.drafter->max_seq_len - position
                    : 0u;
                uint32_t d = std::min(available_drafts(*slot.drafter, slot),
                                      slot.remaining_tokens - 1u);
                if (room < 2u) d = 0u;
                else d = std::min(d, room - 1u);
                if (slot.page_tokens != 0u) {
                    d = std::min(d, slot.page_tokens - position % slot.page_tokens - 1u);
                }
                base_drafts[i] = d;
                if (d > 0u) {
                    ++active_draft_slots;
                    if (slot.matcher == nullptr || slot.precomputed_drafts != nullptr) {
                        all_have_matcher = false;
                    }
                }
            }
            if (active_draft_slots > 0u && all_have_matcher) {
                const uint32_t uniform_cap =
                    chunk_max_rows >= active_draft_slots * 2u
                        ? chunk_max_rows / active_draft_slots - 1u
                        : 0u;
                uint32_t skip_total_rows = 0u;
                for (std::size_t i = 0u; i < slots.size(); ++i) {
                    if (base_drafts[i] == 0u) continue;
                    const uint32_t single_limit = mtp_copy_limit(
                        *slots[i].drafter, *context.target, slots[i].sequence->position,
                        slots[i].remaining_tokens, slots[i].page_tokens, context.max_rows);
                    const uint32_t max_k = uniform_cap > base_drafts[i]
                        ? std::min(single_limit, uniform_cap)
                        : std::min(single_limit, base_drafts[i]);
                    const uint32_t neural_k = std::min(base_drafts[i], max_k);
                    if (neural_k != base_drafts[i]) continue;
                    copy_preps[i] = slots[i].matcher->prepare_hybrid_copy(
                        max_k, neural_k, slots[i].drafter->sampling.temperature != 0.0f);
                    if (!copy_preps[i].skip_drafter) continue;
                    ++skip_slots;
                    const uint32_t snapped = uniform_cap > base_drafts[i]
                        ? snap_multi_copy_count(copy_preps[i].direct.count, neural_k)
                        : neural_k;
                    slots[i].matcher->trim_hybrid_copy(copy_preps[i], snapped);
                    skip_total_rows += snapped + 1u;
                }
                if (skip_slots == active_draft_slots && skip_total_rows <= chunk_max_rows) {
                    hybrid_slots.assign(slots.begin(), slots.end());
                    for (std::size_t i = 0u; i < slots.size(); ++i) {
                        if (copy_preps[i].skip_drafter) {
                            hybrid_slots[i].precomputed_drafts = copy_preps[i].direct.tokens.data();
                            hybrid_slots[i].num_drafts = copy_preps[i].direct.count;
                            hybrid_slots[i].use_slot_drafts = true;
                            slots[i].matcher->note_drafter_skipped();
                        }
                    }
                    draft_slots = hybrid_slots;
                    all_skip_applied = true;
                }
            }
        }
        Status drafted = mtp_draft_batch(context, draft_slots, drafts, batch_stopped,
                                         draft_forwards);
        if (!drafted.ok()) return drafted;
        if (slots.size() == 1u) {
            if (slots[0].precomputed_drafts == nullptr) {
                extend_mtp_draft_from(copy_preps[0], slots[0].matcher, *slots[0].drafter,
                                      *context.target, drafts[0], slots[0].remaining_tokens,
                                      slots[0].page_tokens, context.max_rows);
            }
        } else if (!all_skip_applied && slots.size() <= 4u) {
            for (std::size_t i = 0u; i < slots.size(); ++i) {
                if (batch_stopped[i] != 0 || drafts[i].decode_only ||
                    !copy_preps[i].skip_drafter) {
                    continue;
                }
                const uint32_t orig_drafts = drafts[i].drafts;
                if (orig_drafts > 0u && orig_drafts <= copy_preps[i].direct.count) {
                    slots[i].matcher->trim_hybrid_copy(copy_preps[i], orig_drafts);
                    std::copy_n(copy_preps[i].direct.tokens.begin(), orig_drafts,
                                drafts[i].proposals.begin());
                }
            }
        }
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            if (batch_stopped[i] != 0) {
                stopped_slot[i] = 1;
                out.slots[i].pending_token = slots[i].pending_token;
                out.slots[i].finished = true;
                continue;
            }
            if (!drafts[i].decode_only) total_rows += drafts[i].drafts + 1u;
        }
    } else {
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            const MtpSpecBatchSlot& slot = slots[i];
            if (slot.drafter == nullptr || slot.sequence == nullptr) {
                return Status::invalid_argument("mtp batch: slot is incomplete",
                                                __FILE__, __LINE__);
            }
            if (!slot.ignore_eos && shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                           slot.pending_token)) {
                stopped_slot[i] = 1;
                drafts[i].decode_only = true;
                out.slots[i].pending_token = slot.pending_token;
                out.slots[i].finished = true;
                continue;
            }
            const uint32_t saved_drafts = slot.drafter->num_drafts;
            const uint32_t effective = available_drafts(*slot.drafter, slot);
            if (effective == 0u) {
                drafts[i].position = slot.sequence->position;
                drafts[i].decode_only = true;
                continue;
            }
            OnlineNgramHybridPrep copy_prep{};
            const int32_t* active_precomputed = slot.precomputed_drafts;
            uint32_t precomputed_count = 0u;
            if (slots.size() == 1u && active_precomputed == nullptr && slot.matcher != nullptr) {
                const uint32_t limit = mtp_copy_limit(*slot.drafter, *context.target,
                                                      slot.sequence->position,
                                                      slot.remaining_tokens, slot.page_tokens,
                                                      context.max_rows);
                const uint32_t neural_k = std::min(effective, limit);
                if (neural_k != 0u) {
                    copy_prep = slot.matcher->prepare_hybrid_copy(
                        limit, neural_k, slot.drafter->sampling.temperature != 0.0f);
                    if (copy_prep.skip_drafter) {
                        active_precomputed = copy_prep.direct.tokens.data();
                        precomputed_count = copy_prep.direct.count;
                        slot.matcher->note_drafter_skipped();
                    }
                }
            }
            slot.drafter->num_drafts = effective;
            auto draft = mtp_draft(*slot.drafter, *context.target, *slot.sequence,
                                   slot.pending_token, slot.remaining_tokens, slot.page_tokens,
                                   slot.boundary_capture, active_precomputed, precomputed_count);
            slot.drafter->num_drafts = saved_drafts;
            if (!draft.ok()) return draft.status();
            drafts[i] = draft.value();
            if (active_precomputed == nullptr) draft_forwards += drafts[i].drafts;
            if (slots.size() == 1u && slot.precomputed_drafts == nullptr) {
                extend_mtp_draft_from(copy_prep, slot.matcher, *slot.drafter, *context.target,
                                      drafts[i], slot.remaining_tokens, slot.page_tokens,
                                      context.max_rows);
            }
            if (!drafts[i].decode_only) total_rows += drafts[i].drafts + 1u;
        }
    }
    if (total_rows > context.max_rows) {
        return Status::out_of_range("mtp batch: rows exceed the context capacity",
                                    __FILE__, __LINE__);
    }
    const hipStream_t stream = context.ranks.empty() ? nullptr
                                                     : context.ranks.front().stream;
    auto& pending = sc.pending;
    auto& decode_candidates = sc.decode_candidates;
    pending.clear();
    decode_candidates.clear();
    for (std::size_t i = 0u; i < slots.size(); ++i) {
        if (stopped_slot[i] != 0) continue;
        if (!drafts[i].decode_only) pending.push_back(i);
        else decode_candidates.push_back(i);
    }

    auto& chunk = sc.chunk;
    auto& chunk_row_begin = sc.chunk_row_begin;
    auto& token_ids = sc.token_ids;
    auto& requests = sc.requests;
    auto& sampled = sc.sampled;
    auto& options = sc.verify_options;
    auto& chunk_outs = sc.chunk_outs;
    auto& chunk_accepted = sc.chunk_accepted;
    auto& chunk_committed = sc.chunk_committed;
    auto& chunk_drafts = sc.chunk_drafts;
    auto& conv_entries = sc.conv_entries;
    auto& spec_entries = sc.spec_entries;
    auto& cache_copies = sc.copy_ranges;
    std::size_t cursor = 0u;
    std::size_t decode_cursor = 0u;
    while (cursor < pending.size()) {
        chunk.clear();
        chunk_row_begin.clear();
        uint32_t chunk_rows = 0u;
        while (cursor < pending.size() && chunk.size() < chunk_max_requests) {
            const std::size_t i = pending[cursor];
            const uint32_t rows = drafts[i].drafts + 1u;
            if (!chunk.empty() && chunk_rows + rows > chunk_max_rows) {
                break;
            }
            chunk.push_back(i);
            chunk_row_begin.push_back(chunk_rows);
            chunk_rows += rows;
            ++cursor;
        }
        while (decode_cursor < decode_candidates.size() &&
               chunk.size() < chunk_max_requests &&
               chunk_rows + 1u <= chunk_max_rows &&
               total_rows + 1u <= context.max_rows) {
            const std::size_t i = decode_candidates[decode_cursor++];
            chunk.push_back(i);
            chunk_row_begin.push_back(chunk_rows);
            chunk_rows += 1u;
            total_rows += 1u;
        }
        if (chunk.empty()) {
            return Status::invalid_state("mtp batch verify chunk is empty", __FILE__,
                                         __LINE__);
        }
        token_ids.clear();
        token_ids.reserve(chunk_rows);
        requests.clear();
        requests.reserve(chunk.size());
        for (std::size_t c = 0u; c < chunk.size(); ++c) {
            const std::size_t i = chunk[c];
            const MtpSpecBatchSlot& slot = slots[i];
            const uint32_t slot_drafts = drafts[i].decode_only ? 0u : drafts[i].drafts;
            token_ids.push_back(slot.pending_token);
            for (uint32_t j = 0u; j < slot_drafts; ++j) {
                token_ids.push_back(drafts[i].proposals[j]);
            }
            ScheduledRequest req;
            req.sequence = slot.sequence;
            req.handle = slot.sequence->request_handle();
            req.execution_class = ::shelf::runtime::ExecutionClass::SPEC_VERIFY;
            req.token_begin = chunk_row_begin[c];
            req.num_tokens = slot_drafts + 1u;
            req.prefix_tokens = drafts[i].position;
            req.compute_logits = true;
            req.sample = true;
            req.num_output_rows = slot_drafts + 1u;
            req.sampling = slot.drafter->sampling;
            req.sampling_index = slot.drafter->sample_index;
            requests.push_back(req);
        }

        ScheduledBatch batch;
        batch.token_ids = token_ids.data();
        batch.token_ids_location = ::shelf::runtime::TokenIdsLocation::Host;
        batch.requests = requests;
        batch.num_tokens = chunk_rows;
        batch.num_requests = static_cast<uint32_t>(requests.size());
        batch.num_decode_requests = 0u;
        batch.num_verify_requests = static_cast<uint32_t>(requests.size());
        batch.num_prefill_requests = 0u;
        batch.speculative_verify = true;

        options.resize(context.ranks.size());
        for (std::size_t r = 0u; r < options.size(); ++r) {
            const MtpGdnRankState& rank = context.ranks[r];
            SpecVerifyStateView view;
            view.gdn_history = gdn_spec_history_view(rank.history, chunk_rows);
            view.gdn_compact = make_gdn_compact_view(
                rank.compact_delta, rank.compact_k, rank.compact_a,
                rank.compact_delta_layer_stride, rank.compact_k_layer_stride,
                rank.compact_a_layer_stride, 1u);
            view.qsa_history = rank.spec_state.qsa;
            view.ple_history = rank.spec_state.ple;
            options[r] = make_verify_options(view, true);
        }
        MtpDrafter& leader = *slots[chunk.front()].drafter;
        BatchExecutionOutput output;
        const int32_t* sampled_ptr = nullptr;
        if (leader.tp_hook == nullptr && context.target->host_sampled_staging != nullptr &&
            context.target->host_sampled_staging_bytes >=
                static_cast<std::size_t>(chunk_rows) * sizeof(int32_t)) {
            auto submitted = submit_batch(*context.target, batch, stream, options[0]);
            if (!submitted.ok()) return submitted.status();
            auto* host_sampled =
                static_cast<int32_t*>(context.target->host_sampled_staging);
            auto completed = complete_batch_with_samples(
                *context.target, std::move(submitted.value()), stream, chunk_rows);
            if (!completed.ok()) return completed.status();
            output = completed.release();
            sampled_ptr = host_sampled;
        } else {
            auto executed = leader.tp_hook != nullptr
                ? leader.tp_hook->on_execute(batch, options.data())
                : execute_batch(*context.target, batch, stream, options[0]);
            if (!executed.ok()) return executed.status();
            output = executed.release();
            sampled.assign(chunk_rows, -1);
            const hipError_t err = hipMemcpy(
                sampled.data(), output.sampled_tokens.data<int32_t>(),
                static_cast<std::size_t>(chunk_rows) * sizeof(int32_t),
                hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch sample copy", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            sampled_ptr = sampled.data();
        }
        ++out.verify_chunks;
        if (output.num_outputs < chunk_rows) {
            return Status::invalid_state("mtp batch verify output rows mismatch", __FILE__,
                                         __LINE__);
        }
        for (std::size_t c = 0u; c < chunk.size(); ++c) {
            const std::size_t i = chunk[c];
            const uint32_t slot_drafts = drafts[i].decode_only ? 0u : drafts[i].drafts;
            for (uint32_t r = 0u; r <= slot_drafts; ++r) {
                log_top2(output.logits, chunk_row_begin[c] + r, "fused",
                         drafts[i].position + r, static_cast<uint32_t>(i));
                if (mtp_top2_enabled()) {
                    std::fprintf(stderr,
                                 "MTP_SAMPLED slot=%u pos=%u token=%d\n",
                                 static_cast<uint32_t>(i), drafts[i].position + r,
                                 sampled_ptr[chunk_row_begin[c] + r]);
                }
            }
        }

        const std::size_t cn = chunk.size();
        chunk_outs.resize(cn);
        chunk_accepted.assign(cn, 0u);
        chunk_committed.assign(cn, 0u);
        chunk_drafts.assign(cn, 0u);
        kernel::GdnCommitBatch commits{};
        commits.count = static_cast<uint32_t>(cn);
        for (std::size_t c = 0u; c < cn; ++c) {
            const std::size_t i = chunk[c];
            const MtpSpecBatchSlot& slot = slots[i];
            const auto stop_tokens =
                slot.ignore_eos ? shelf::scheduling::StopTokens{} : context.target->config.stop_tokens;
            if (drafts[i].decode_only) {
                chunk_drafts[c] = 0u;
                chunk_accepted[c] = 0u;
                chunk_committed[c] = 1u;
                const int32_t tok = sampled_ptr[chunk_row_begin[c]];
                MtpIterationOutput slot_out;
                slot_out.emitted[0] = tok;
                slot_out.emitted_count = 1u;
                slot_out.pending_token = tok;
                slot_out.num_accepted = 0u;
                slot_out.finished = !slot.ignore_eos &&
                    shelf::scheduling::is_stop_token(context.target->config.stop_tokens, tok);
                chunk_outs[c] = slot_out;
            } else {
                SpecVerifyResult accepted_result;
                Status accepted = spec_greedy_accept(
                    drafts[i].proposals.data(), drafts[i].drafts,
                    sampled_ptr + chunk_row_begin[c], true, accepted_result);
                if (!accepted.ok()) return accepted;
                spec_truncate_after_token(accepted_result, slot.stop_after_token);
                const bool stopped = spec_bound_result(
                    accepted_result, slot.remaining_tokens, stop_tokens);
                const uint32_t accepted_drafts = accepted_result.num_accepted_drafts;
                chunk_drafts[c] = drafts[i].drafts;
                chunk_accepted[c] = accepted_drafts;
                chunk_committed[c] = accepted_drafts + 1u;
                MtpIterationOutput slot_out;
                slot_out.finished = stopped;
                slot_out.num_accepted = accepted_drafts;
                slot_out.emitted_count = std::min(
                    static_cast<uint32_t>(accepted_result.emitted_tokens.size()),
                    slot.remaining_tokens);
                for (uint32_t j = 0u; j < slot_out.emitted_count; ++j) {
                    slot_out.emitted[j] = accepted_result.emitted_tokens[j];
                }
                slot_out.pending_token = accepted_result.correction_valid
                    ? accepted_result.correction_token
                    : accepted_result.bonus_token;
                for (uint32_t j = 0u; j < slot_out.emitted_count; ++j) {
                    if (shelf::scheduling::is_stop_token(stop_tokens, slot_out.emitted[j])) {
                        slot_out.emitted_count = j + 1u;
                        slot_out.finished = true;
                        break;
                    }
                }
                if (shelf::scheduling::is_stop_token(stop_tokens, slot_out.pending_token)) {
                    slot_out.finished = true;
                }
                chunk_outs[c] = slot_out;
            }
            commits.entries[c] = {slot.sequence->slot, chunk_row_begin[c], chunk_committed[c]};
        }

        const auto restore_started = std::chrono::steady_clock::now();
        for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
            MtpGdnRankState& rank = context.ranks[ri];
            auto scope = shelf::gpu::ScopedDevice::create(rank.device);
            if (!scope.ok()) return scope.status();
            conv_entries.clear();
            spec_entries.clear();
            for (std::size_t c = 0u; c < cn; ++c) {
                if (chunk_accepted[c] >= chunk_drafts[c]) continue;
                const MtpSpecBatchSlot& slot = slots[chunk[c]];
                if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                    conv_entries.push_back(GdnConvRestoreEntry{
                        slot.sequence->slot,
                        chunk_row_begin[c] + chunk_accepted[c],
                    });
                }
                spec_entries.emplace_back(
                    slot.sequence->slot,
                    chunk_row_begin[c] + chunk_accepted[c] + 1u);
            }
            if (!conv_entries.empty()) {
                Status conv = restore_gdn_spec_conv_batch(
                    *rank.pool, rank.history, conv_entries.data(),
                    static_cast<uint32_t>(conv_entries.size()), rank.stream);
                if (!conv.ok()) return conv;
            }
            if (!spec_entries.empty()) {
                Status spec_st = restore_rank_spec_state_batch(rank, spec_entries);
                if (!spec_st.ok()) return spec_st;
            }
        }
        const auto restore_done = std::chrono::steady_clock::now();
        for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
            MtpGdnRankState& rank = context.ranks[ri];
            if (rank.pool == nullptr || rank.pool->num_gdn_states() == 0u) {
                continue;
            }
            auto scope = shelf::gpu::ScopedDevice::create(rank.device);
            if (!scope.ok()) return scope.status();
            GdnCompactLogDeviceView compact = make_gdn_compact_view(
                rank.compact_delta, rank.compact_k, rank.compact_a,
                rank.compact_delta_layer_stride, rank.compact_k_layer_stride,
                rank.compact_a_layer_stride);
            Status st = commit_gdn_compact_log_batch(
                *rank.pool, compact, commits, rank.gdn_key_heads, rank.stream, true);
            if (!st.ok()) return st;
        }
        const auto compact_done = std::chrono::steady_clock::now();
        const double restore_ms =
            std::chrono::duration<double, std::milli>(restore_done - restore_started).count();
        const double compact_ms =
            std::chrono::duration<double, std::milli>(compact_done - restore_done).count();

        cache_copies.clear();
        const int target_dev = slots[chunk[0]].drafter->target_device;
        bool batch_cache_ok = context.target->normed_token_hidden.data<void>() != nullptr;
        for (std::size_t c = 0u; c < cn && batch_cache_ok; ++c) {
            const MtpDrafter& d = *slots[chunk[c]].drafter;
            if (d.target_device != target_dev || d.hidden_cache.ndim() == 0 ||
                chunk_committed[c] > d.hidden_cache.dim(0)) {
                batch_cache_ok = false;
            }
        }
        if (batch_cache_ok) {
            auto scope = shelf::gpu::ScopedDevice::create(target_dev);
            if (!scope.ok()) return scope.status();
            const auto* src_base =
                static_cast<const uint8_t*>(context.target->normed_token_hidden.data<void>());
            for (std::size_t c = 0u; c < cn; ++c) {
                MtpDrafter& drafter = *slots[chunk[c]].drafter;
                const std::size_t row_bytes = drafter.hidden_width * sizeof(bf16_t);
                cache_copies.push_back(DeviceCopyRange{
                    drafter.hidden_cache.data<void>(),
                    src_base + static_cast<std::size_t>(chunk_row_begin[c]) * row_bytes,
                    static_cast<std::size_t>(chunk_committed[c]) * row_bytes,
                });
            }
            Status copy = copy_device_ranges_batch(
                cache_copies.data(), static_cast<uint32_t>(cache_copies.size()), stream);
            if (!copy.ok()) return copy;
        }
        for (std::size_t c = 0u; c < cn; ++c) {
            const std::size_t i = chunk[c];
            const MtpSpecBatchSlot& slot = slots[i];
            MtpDrafter& drafter = *slot.drafter;
            const uint32_t page_tokens = slot.sequence->kv_pool()->page_tokens();
            if (page_tokens == 0u) {
                return Status::invalid_state("mtp accept: page_tokens is zero", __FILE__, __LINE__);
            }
            if (!batch_cache_ok) {
                Status cache = cache_target_hidden(
                    drafter, *context.target, chunk_row_begin[c], chunk_committed[c], 0u, stream);
                if (!cache.ok()) return cache;
            }
            if (drafts[i].decode_only) {
                drafter.sample_index += 1u;
                drafter.last_tokens.assign(1u, slot.pending_token);
                drafter.last_position = drafts[i].position;
                drafter.last_hidden_offset = 0u;
                record_decode_gap(drafter, drafts[i].position);
                Status rollback = spec_trim_kv_to_position(*slot.sequence, page_tokens, stream);
                if (!rollback.ok()) return rollback;
                drafter.timing.rounds += 1u;
                drafter.timing.generated_tokens += 1u;
                drafter.timing.verify_rows += 1u;
            } else {
                drafter.sample_index += static_cast<uint64_t>(drafts[i].drafts) + 1u;
                drafter.last_tokens.resize(chunk_committed[c]);
                drafter.last_tokens[0] = slot.pending_token;
                for (uint32_t j = 0u; j < chunk_accepted[c]; ++j) {
                    drafter.last_tokens[j + 1u] = drafts[i].proposals[j];
                }
                drafter.last_position = drafts[i].position;
                drafter.last_hidden_offset = 0u;
                if (chunk_accepted[c] == chunk_drafts[c]) {
                    Status rollback = spec_trim_kv_to_position(*slot.sequence, page_tokens, stream);
                    if (!rollback.ok()) return rollback;
                    drafter.timing.full_accepts += 1u;
                } else {
                    slot.sequence->position = drafts[i].position + chunk_committed[c];
                    Status rollback = spec_trim_kv_to_position(*slot.sequence, page_tokens, stream);
                    if (!rollback.ok()) return rollback;
                    drafter.timing.partial_accepts += 1u;
                    drafter.timing.gdn_restores += 1u;
                    drafter.timing.gdn_restore_ms += restore_ms;
                }
                drafter.timing.compact_replay_ms += compact_ms;
            }
            out.slots[i] = chunk_outs[c];
        }
    }

    std::vector<std::size_t> decode_pending;
    decode_pending.reserve(decode_candidates.size() - decode_cursor);
    for (std::size_t idx = decode_cursor; idx < decode_candidates.size(); ++idx) {
        decode_pending.push_back(decode_candidates[idx]);
    }
    if (!decode_pending.empty()) {
        uint32_t decode_cap = context.target->config.max_batch_rows;
        if (context.target->config.max_scheduled_requests != 0u) {
            decode_cap = std::min(decode_cap, context.target->config.max_scheduled_requests);
        }
        if (context.target->config.max_scheduled_output_rows != 0u) {
            decode_cap = std::min(decode_cap, context.target->config.max_scheduled_output_rows);
        }
        if (decode_cap == 0u) decode_cap = 1u;
        for (std::size_t begin = 0u; begin < decode_pending.size(); begin += decode_cap) {
            const std::size_t end =
                std::min(begin + static_cast<std::size_t>(decode_cap), decode_pending.size());
            const uint32_t n = static_cast<uint32_t>(end - begin);
            token_ids.clear();
            token_ids.reserve(n);
            requests.clear();
            requests.reserve(n);
            std::vector<uint32_t> positions(n, 0u);
            for (uint32_t b = 0u; b < n; ++b) {
                const MtpSpecBatchSlot& slot = slots[decode_pending[begin + b]];
                positions[b] = slot.sequence->position;
                token_ids.push_back(slot.pending_token);
                ScheduledRequest req;
                req.sequence = slot.sequence;
                req.handle = slot.sequence->request_handle();
                req.execution_class = ::shelf::runtime::ExecutionClass::DECODE;
                req.token_begin = b;
                req.num_tokens = 1u;
                req.prefix_tokens = positions[b];
                req.compute_logits = true;
                req.sample = true;
                req.num_output_rows = 1u;
                req.sampling = slot.drafter->sampling;
                req.sampling_index = slot.drafter->sample_index;
                requests.push_back(req);
            }
            ScheduledBatch batch;
            batch.token_ids = token_ids.data();
            batch.token_ids_location = ::shelf::runtime::TokenIdsLocation::Host;
            batch.requests = requests;
            batch.num_tokens = n;
            batch.num_requests = n;
            batch.num_decode_requests = n;
            batch.num_verify_requests = 0u;
            batch.num_prefill_requests = 0u;
            batch.speculative_verify = false;

            MtpDrafter& leader = *slots[decode_pending[begin]].drafter;
            BatchExecutionOutput dec_output;
            const int32_t* dec_sampled = nullptr;
            if (leader.tp_hook == nullptr && context.target->host_sampled_staging != nullptr &&
                context.target->host_sampled_staging_bytes >=
                    static_cast<std::size_t>(n) * sizeof(int32_t)) {
                auto submitted = submit_batch(*context.target, batch, stream);
                if (!submitted.ok()) return submitted.status();
                auto* host_sampled =
                    static_cast<int32_t*>(context.target->host_sampled_staging);
                auto completed = complete_batch_with_samples(
                    *context.target, std::move(submitted.value()), stream, n);
                if (!completed.ok()) return completed.status();
                dec_output = completed.release();
                dec_sampled = host_sampled;
            } else {
                auto executed = leader.tp_hook != nullptr
                    ? leader.tp_hook->on_execute(batch)
                    : execute_batch(*context.target, batch, stream);
                if (!executed.ok()) return executed.status();
                dec_output = executed.release();
                sampled.assign(n, -1);
                const hipError_t err = hipMemcpy(
                    sampled.data(), dec_output.sampled_tokens.data<int32_t>(),
                    static_cast<std::size_t>(n) * sizeof(int32_t),
                    hipMemcpyDeviceToHost);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch decode sample copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                dec_sampled = sampled.data();
            }
            if (dec_output.num_outputs < n) {
                return Status::invalid_state("mtp batch decode output rows mismatch",
                                             __FILE__, __LINE__);
            }
            ++out.verify_chunks;
            total_rows += n;
            for (uint32_t b = 0u; b < n; ++b) {
                const std::size_t i = decode_pending[begin + b];
                const MtpSpecBatchSlot& slot = slots[i];
                MtpDrafter& drafter = *slot.drafter;
                const uint32_t pos = positions[b];
                Status cache = cache_target_hidden(drafter, *context.target, b, 1u, 0u, stream);
                if (!cache.ok()) return cache;
                drafter.sample_index += 1u;
                drafter.last_tokens.assign(1u, slot.pending_token);
                drafter.last_position = pos;
                drafter.last_hidden_offset = 0u;
                record_decode_gap(drafter, pos);
                drafter.timing.rounds += 1u;
                drafter.timing.generated_tokens += 1u;
                drafter.timing.verify_rows += 1u;
                MtpIterationOutput slot_out;
                slot_out.emitted[0] = dec_sampled[b];
                slot_out.emitted_count = 1u;
                slot_out.pending_token = dec_sampled[b];
                slot_out.finished =
                    !slot.ignore_eos &&
                    shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                                     dec_sampled[b]);
                out.slots[i] = slot_out;
            }
        }
    }
    out.total_rows = total_rows;
    out.draft_forwards = draft_forwards;
    out.rounds = 1u;
    out.round_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return out;
}

Status mtp_warmup_draft_from_hidden(
    MtpDrafter& drafter,
    const gpu::Tensor& target_hidden,
    uint32_t target_row_begin,
    const int32_t* prompt_tokens,
    uint32_t prompt_begin,
    uint32_t prompt_end,
    uint32_t prompt_count,
    hipStream_t stream) {
    if (!drafter.initialized) {
        return Status::invalid_state("mtp warmup: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    if (prompt_end > prompt_begin && (prompt_tokens == nullptr || prompt_end >= prompt_count ||
        target_hidden.ndim() == 0u || target_row_begin > target_hidden.dim(0) ||
        prompt_end - prompt_begin > target_hidden.dim(0) - target_row_begin)) {
        return Status::invalid_argument("mtp warmup range exceeds prompt or hidden rows", __FILE__, __LINE__);
    }
    if (prompt_begin >= prompt_end) {
        return Status::make_ok();
    }
    const uint32_t mtp_limit = draft_executor(drafter).config.max_batch_rows;
    if (mtp_limit == 0u) {
        return Status::invalid_state("mtp warmup: zero draft batch rows",
                                     __FILE__, __LINE__);
    }
    std::vector<int32_t> mtp_tokens;
    for (uint32_t mtp_begin = prompt_begin; mtp_begin < prompt_end; mtp_begin += mtp_limit) {
        const uint32_t mtp_end = std::min(prompt_end, mtp_begin + mtp_limit);
        if (!mtp_prefill_needed(drafter, mtp_begin, mtp_end, prompt_count)) continue;
        const uint32_t mtp_rows = mtp_end - mtp_begin;
        mtp_tokens.resize(mtp_rows);
        for (uint32_t i = 0u; i < mtp_rows; ++i) {
            mtp_tokens[i] = prompt_tokens[mtp_begin + i + 1u];
        }
        Status copy = copy_hidden_to_all(
            drafter, target_hidden, target_row_begin + (mtp_begin - prompt_begin),
            mtp_rows, stream);
        if (!copy.ok()) return copy;
        auto mtp_output = run_mtp_forward(drafter, mtp_tokens, mtp_begin, false, stream);
        if (!mtp_output.ok()) return mtp_output.status();
    }
    return Status::make_ok();
}

Status mtp_cache_target_hidden(
    MtpDrafter& drafter,
    const Executor& target,
    uint32_t row_base,
    uint32_t rows,
    uint32_t dst_row,
    hipStream_t stream) {
    return cache_target_hidden(drafter, target, row_base, rows, dst_row, stream);
}

uint32_t mtp_adaptive_drafts_for_batch(
    uint32_t configured_drafts,
    uint32_t active_requests,
    uint32_t k1_min,
    uint32_t ar_min) noexcept {
    if (configured_drafts == 0u || active_requests == 0u) return configured_drafts;
    if (ar_min != 0u && active_requests >= ar_min) return 0u;
    if (k1_min != 0u && active_requests >= k1_min) {
        return std::min(configured_drafts, 1u);
    }
    return configured_drafts;
}

uint32_t mtp_adaptive_drafts(
    uint32_t configured_drafts,
    uint32_t active_requests, bool wide_verify) noexcept {
    if (!mtp_adaptive_k_enabled()) return configured_drafts;
    static const uint32_t k1_min = mtp_adaptive_threshold_env("SHELF_MTP_ADAPTIVE_K1_MIN", 0u);
    static const uint32_t ar_min = mtp_adaptive_threshold_env("SHELF_MTP_ADAPTIVE_AR_MIN", 0u);
    return mtp_adaptive_drafts_for_batch(configured_drafts, active_requests,
        k1_min ? k1_min : (wide_verify ? 17u : 3u), ar_min ? ar_min : (wide_verify ? 33u : 7u));
}

}  // namespace shelf::runtime::mtp

namespace shelf::runtime::detail {

ScheduledBatch make_single_request_batch(
    state::PagedSequenceState& sequence,
    std::vector<ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t prefix_tokens,
    uint32_t num_output_rows,
    bool compute_logits,
    bool sample,
    ::shelf::runtime::ExecutionClass execution_class,
    bool speculative_verify,
    const SamplingConfig* sampling,
    uint64_t sampling_index,
    ::shelf::runtime::TokenIdsLocation token_location) {
    ScheduledRequest request;
    request.sequence = &sequence;
    request.handle = sequence.request_handle();
    request.execution_class = execution_class;
    request.token_begin = 0u;
    request.num_tokens = num_tokens;
    request.prefix_tokens = prefix_tokens;
    request.compute_logits = compute_logits;
    request.sample = compute_logits && sample;
    request.num_output_rows = num_output_rows;
    if (sampling != nullptr) {
        request.sampling = *sampling;
        request.sampling_index = sampling_index;
    }
    requests.clear();
    requests.push_back(request);

    ScheduledBatch batch;
    batch.token_ids = tokens;
    batch.token_ids_location = token_location;
    batch.requests = requests;
    batch.num_tokens = num_tokens;
    batch.num_requests = 1u;
    batch.num_decode_requests =
        execution_class == ::shelf::runtime::ExecutionClass::DECODE ? 1u : 0u;
    batch.num_verify_requests =
        execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY ? 1u : 0u;
    batch.num_prefill_requests =
        execution_class == ::shelf::runtime::ExecutionClass::PREFILL ? 1u : 0u;
    batch.speculative_verify = speculative_verify;
    return batch;
}

Result<BatchExecutionOutput> execute_aux_ranks(
    TpBatchHook& hook,
    const ScheduledBatch& batch,
    std::span<const TpAuxRank> aux,
    const ExecuteBatchOptions& options) {
    std::vector<ExecuteBatchOptions> per_rank(aux.size(), options);
    return hook.on_execute_aux(batch, aux, per_rank.data());
}

}  // namespace shelf::runtime::detail
