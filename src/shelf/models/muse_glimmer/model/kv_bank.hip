#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>

#include <algorithm>
#include <cstring>

namespace shelf::muse_glimmer {

namespace {

__global__ __launch_bounds__(256)
void muse_kv_bank_build_step_kernel(
    const std::uint32_t* row_slots,
    const std::uint32_t* src_block_tables,
    std::uint32_t src_stride,
    std::uint32_t max_sequences,
    const std::uint32_t* bank_pages,
    std::uint32_t num_bank_pages,
    std::uint32_t* dst_block_tables,
    std::uint32_t dst_stride,
    const std::uint32_t* src_positions,
    std::uint32_t* dst_positions,
    std::uint32_t num_rows,
    std::uint32_t pos_offset) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t slot = (row_slots != nullptr) ? row_slots[0] : 0u;
    if (slot < max_sequences && dst_block_tables != nullptr && src_block_tables != nullptr) {
        std::uint32_t* dst_row =
            dst_block_tables + static_cast<std::size_t>(slot) * dst_stride;
        const std::uint32_t* src_row =
            src_block_tables + static_cast<std::size_t>(slot) * src_stride;
        for (std::uint32_t i = tid; i < num_bank_pages && i < dst_stride; i += blockDim.x) {
            dst_row[i] = bank_pages[i];
        }
        const std::uint32_t tail_cap =
            (dst_stride > num_bank_pages) ? (dst_stride - num_bank_pages) : 0u;
        const std::uint32_t copy_n = (src_stride < tail_cap) ? src_stride : tail_cap;
        for (std::uint32_t i = tid; i < copy_n; i += blockDim.x) {
            dst_row[num_bank_pages + i] = src_row[i];
        }
    }
    if (dst_positions != nullptr && src_positions != nullptr) {
        for (std::uint32_t r = tid; r < num_rows; r += blockDim.x) {
            dst_positions[r] = src_positions[r] + pos_offset;
        }
    }
}

__global__ __launch_bounds__(256)
void muse_kv_bank_copy_qsa_keys_kernel(
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    const std::int8_t* bank_k_i8,
    const float* bank_k_scale,
    std::uint32_t num_bank_blocks,
    std::int8_t* dst_k_i8,
    float* dst_k_scale,
    std::uint32_t max_sequences,
    std::uint32_t max_blocks) {
    if (row_positions == nullptr || row_positions[0] != 0u) return;
    const std::uint32_t slot = (row_slots != nullptr) ? row_slots[0] : 0u;
    if (slot >= max_sequences) return;
    const std::uint32_t gl = blockIdx.x;
    if (gl >= kMuseQsaGlobalLayers) return;
    const std::uint32_t nblk = (num_bank_blocks < max_blocks) ? num_bank_blocks : max_blocks;
    const std::size_t dst_base =
        (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + gl) * max_blocks;
    const std::size_t src_base = static_cast<std::size_t>(gl) * num_bank_blocks;
    const std::uint32_t tid = threadIdx.x;
    for (std::uint32_t b = tid; b < nblk; b += blockDim.x) {
        dst_k_scale[dst_base + b] = bank_k_scale[src_base + b];
    }
    const std::size_t total_i8 = static_cast<std::size_t>(nblk) * kMuseQsaHeadDim;
    const std::int8_t* s_ptr = bank_k_i8 + src_base * kMuseQsaHeadDim;
    std::int8_t* d_ptr = dst_k_i8 + dst_base * kMuseQsaHeadDim;
    for (std::size_t i = tid; i < total_i8; i += blockDim.x) {
        d_ptr[i] = s_ptr[i];
    }
}

}

void MuseKvBankRuntime::arm_capture(std::uint32_t start_page, std::uint32_t num_pages, bool append) {
    std::lock_guard<std::mutex> lk(mu_);
    capture_start_page_ = start_page;
    capture_num_pages_ = num_pages;
    capture_append_ = append;
    capture_armed_ = (num_pages > 0u);
    capture_flag_.store(capture_armed_, std::memory_order_release);
}

void MuseKvBankRuntime::disarm_capture() {
    std::lock_guard<std::mutex> lk(mu_);
    capture_armed_ = false;
    capture_flag_.store(false, std::memory_order_release);
}

bool MuseKvBankRuntime::set_tombstone(std::uint64_t chunk_id, bool tombstone) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& c : chunks_) {
        if (c.chunk_id == chunk_id) {
            c.tombstone = tombstone;
            return true;
        }
    }
    return false;
}

Status MuseKvBankRuntime::add_host_chunk_for_test(MuseKvBankChunk chunk, std::uint64_t& out_chunk_id) {
    if (chunk.num_pages == 0u || chunk.num_layers == 0u) {
        return Status::invalid_argument("kv_bank: empty test chunk", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lk(mu_);
    chunk.chunk_id = next_chunk_id_++;
    out_chunk_id = chunk.chunk_id;
    last_captured_chunk_id_ = chunk.chunk_id;
    captures_completed_ += 1u;
    chunks_.push_back(std::move(chunk));
    return Status::make_ok();
}

Status MuseKvBankRuntime::release_device_scratch_locked() noexcept {
    Status first = Status::make_ok();
    auto free_ptr = [&](void* ptr) {
        if (ptr == nullptr) return;
        const hipError_t err = hipFree(ptr);
        if (err != hipSuccess && first.ok()) {
            first = Status::hip_error("kv_bank hipFree", hipGetErrorString(err), __FILE__, __LINE__);
        }
    };
    if (mounted_device_ >= 0) {
        (void)hipSetDevice(mounted_device_);
    }
    free_ptr(scratch_.d_bank_pages);
    free_ptr(scratch_.d_block_tables);
    free_ptr(scratch_.d_shifted_pos);
    free_ptr(scratch_.d_qsa_k_i8);
    free_ptr(scratch_.d_qsa_k_scale);
    scratch_ = DeviceScratch{};
    return first;
}

Status MuseKvBankRuntime::maybe_capture_prefill(
    const ::shelf::runtime::HostExecutionContext& ctx,
    int device_id,
    hipStream_t stream) {
    if (!capture_armed()) return Status::make_ok();
    std::lock_guard<std::mutex> lk(mu_);
    if (!capture_armed_) return Status::make_ok();
    if (ctx.num_requests != 1u || ctx.actual_rows <= 1u ||
        ctx.row_sequence_slots == nullptr || ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }
    if (ctx.model_state.kv_dtype != static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::ROTG4)) {
        capture_armed_ = false;
        capture_flag_.store(false, std::memory_order_release);
        return Status::unsupported("kv_bank: only RotG4 KV capture is supported", __FILE__, __LINE__);
    }
    const auto& rkv = ctx.model_state.kv_rotg4;
    if (rkv.num_attention_layers == 0u || rkv.page_tokens == 0u ||
        rkv.k_bytes_per_page == 0u || rkv.v_bytes_per_page == 0u) {
        return Status::invalid_state("kv_bank: invalid RotG4 KV view", __FILE__, __LINE__);
    }
    const std::uint32_t stride = ctx.model_state.block_table.block_table_stride;
    if (capture_start_page_ >= stride ||
        capture_num_pages_ == 0u ||
        capture_start_page_ + capture_num_pages_ > stride) {
        capture_armed_ = false;
        capture_flag_.store(false, std::memory_order_release);
        return Status::invalid_argument("kv_bank: capture page range exceeds stride", __FILE__, __LINE__);
    }

    if (hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("kv_bank capture sync", "hipStreamSynchronize failed", __FILE__, __LINE__);
    }

    std::uint32_t slot = 0u;
    if (hipMemcpy(&slot, ctx.row_sequence_slots, sizeof(slot), hipMemcpyDeviceToHost) != hipSuccess) {
        return Status::hip_error("kv_bank capture slot", "hipMemcpy failed", __FILE__, __LINE__);
    }
    if (slot >= ctx.model_state.block_table.max_sequences) {
        return Status::invalid_state("kv_bank: sequence slot out of range", __FILE__, __LINE__);
    }

    std::vector<std::uint32_t> src_pages(capture_num_pages_, 0u);
    const std::uint32_t* bt_row =
        ctx.model_state.block_table.block_tables + static_cast<std::size_t>(slot) * stride +
        capture_start_page_;
    if (hipMemcpy(src_pages.data(), bt_row,
                  static_cast<std::size_t>(capture_num_pages_) * sizeof(std::uint32_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        return Status::hip_error("kv_bank capture block_table", "hipMemcpy failed", __FILE__, __LINE__);
    }

    MuseKvBankChunk chunk{};
    chunk.chunk_id = next_chunk_id_++;
    chunk.num_pages = capture_num_pages_;
    chunk.page_tokens = rkv.page_tokens;
    chunk.num_layers = rkv.num_attention_layers;
    chunk.kv_heads = rkv.kv_heads;
    chunk.head_dim = rkv.head_dim;
    chunk.k_bytes_per_page = rkv.k_bytes_per_page;
    chunk.v_bytes_per_page = rkv.v_bytes_per_page;
    chunk.dtype = ::shelf::kernel::KVCacheDType::ROTG4;
    chunk.rotg4_format = rkv.format;

    const std::size_t k_layer_stride = static_cast<std::size_t>(rkv.k_bytes_per_layer);
    const std::size_t v_layer_stride = static_cast<std::size_t>(rkv.v_bytes_per_layer);
    const std::size_t k_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.k_bytes_per_page;
    const std::size_t v_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.v_bytes_per_page;

    chunk.k_bytes.resize(static_cast<std::size_t>(chunk.num_layers) * chunk.num_pages * chunk.k_bytes_per_page);
    chunk.v_bytes.resize(static_cast<std::size_t>(chunk.num_layers) * chunk.num_pages * chunk.v_bytes_per_page);

    for (std::uint32_t l = 0u; l < chunk.num_layers; ++l) {
        for (std::uint32_t p = 0u; p < chunk.num_pages; ++p) {
            const std::uint32_t phys = src_pages[p];
            if (phys >= rkv.num_pages) {
                capture_armed_ = false;
                capture_flag_.store(false, std::memory_order_release);
                return Status::invalid_state("kv_bank: captured page out of range", __FILE__, __LINE__);
            }
            const bool is_host = (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr &&
                                  phys >= rkv.vram_num_pages);
            const std::uint32_t lp = is_host ? (phys - rkv.vram_num_pages) : phys;
            const std::uint8_t* src_k = is_host
                ? (rkv.k_host_pool + static_cast<std::size_t>(l) * k_host_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.k_bytes_per_page)
                : (rkv.k_pool + static_cast<std::size_t>(l) * k_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.k_bytes_per_page);
            const std::uint8_t* src_v = is_host
                ? (rkv.v_host_pool + static_cast<std::size_t>(l) * v_host_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.v_bytes_per_page)
                : (rkv.v_pool + static_cast<std::size_t>(l) * v_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.v_bytes_per_page);
            std::uint8_t* dst_k = chunk.k_bytes.data() +
                (static_cast<std::size_t>(l) * chunk.num_pages + p) * chunk.k_bytes_per_page;
            std::uint8_t* dst_v = chunk.v_bytes.data() +
                (static_cast<std::size_t>(l) * chunk.num_pages + p) * chunk.v_bytes_per_page;
            if (hipMemcpy(dst_k, src_k, chunk.k_bytes_per_page, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(dst_v, src_v, chunk.v_bytes_per_page, hipMemcpyDeviceToHost) != hipSuccess) {
                return Status::hip_error("kv_bank capture page D2H", "hipMemcpy failed", __FILE__, __LINE__);
            }
        }
    }

    if (global_muse_qsa_sidecar().fast_active()) {
        const MuseQsaDeviceView qv = global_muse_qsa_sidecar().device_view(device_id);
        const std::uint32_t blk_start = capture_start_page_ * 4u;
        const std::uint32_t blk_count = capture_num_pages_ * 4u;
        if (qv.k_cache_i8 != nullptr && qv.k_cache_scale != nullptr &&
            slot < qv.max_sequences && blk_start + blk_count <= qv.max_blocks) {
            chunk.has_qsa = true;
            chunk.qsa_k_i8.resize(
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count * kMuseQsaHeadDim);
            chunk.qsa_k_scale.resize(
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count);
            for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
                const std::size_t src_base =
                    (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + gl) * qv.max_blocks +
                    blk_start;
                const std::size_t dst_base = static_cast<std::size_t>(gl) * blk_count;
                if (hipMemcpy(chunk.qsa_k_i8.data() + dst_base * kMuseQsaHeadDim,
                              qv.k_cache_i8 + src_base * kMuseQsaHeadDim,
                              static_cast<std::size_t>(blk_count) * kMuseQsaHeadDim * sizeof(std::int8_t),
                              hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(chunk.qsa_k_scale.data() + dst_base,
                              qv.k_cache_scale + src_base,
                              static_cast<std::size_t>(blk_count) * sizeof(float),
                              hipMemcpyDeviceToHost) != hipSuccess) {
                    return Status::hip_error("kv_bank capture QSA D2H", "hipMemcpy failed", __FILE__, __LINE__);
                }
            }
        }
    }

    if (!capture_append_) {
        chunks_.clear();
    }
    last_captured_chunk_id_ = chunk.chunk_id;
    captures_completed_ += 1u;
    chunks_.push_back(std::move(chunk));
    capture_armed_ = false;
    capture_flag_.store(false, std::memory_order_release);
    return Status::make_ok();
}

Status MuseKvBankRuntime::mount(
    ::shelf::state::PagedKVPool& kv_pool,
    int device_id,
    hipStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!mounted_pages_.empty()) {
        auto* prev_pool = (mounted_pool_ != nullptr) ? mounted_pool_ : &kv_pool;
        const Status ust = prev_pool->release_many(mounted_pages_);
        mounted_pages_.clear();
        mounted_pool_ = nullptr;
        mount_flag_.store(false, std::memory_order_release);
        mounted_tokens_.store(0u, std::memory_order_release);
        if (!ust.ok()) return ust;
    }

    std::uint32_t total_pages = 0u;
    bool all_have_qsa = true;
    const MuseKvBankChunk* first_live = nullptr;
    for (const auto& c : chunks_) {
        if (c.tombstone || c.num_pages == 0u) continue;
        if (first_live == nullptr) first_live = &c;
        total_pages += c.num_pages;
        if (!c.has_qsa) all_have_qsa = false;
    }
    if (total_pages == 0u || first_live == nullptr) {
        mounted_qsa_blocks_ = 0u;
        scratch_.qsa_uploaded = false;
        return Status::make_ok();
    }

    if (kv_pool.dtype() != ::shelf::kernel::KVCacheDType::ROTG4 ||
        kv_pool.num_attention_layers() != first_live->num_layers ||
        kv_pool.page_tokens() != first_live->page_tokens) {
        return Status::invalid_argument("kv_bank: mount pool layout mismatch", __FILE__, __LINE__);
    }
    if (device_id >= 0 && hipSetDevice(device_id) != hipSuccess) {
        return Status::hip_error("kv_bank mount hipSetDevice", "failed", __FILE__, __LINE__);
    }

    std::vector<::shelf::state::PageId> alloc_pages;
    alloc_pages.reserve(total_pages);
    for (std::uint32_t i = 0u; i < total_pages; ++i) {
        auto res = kv_pool.allocate();
        if (!res.ok()) {
            (void)kv_pool.release_many(alloc_pages);
            return res.status();
        }
        alloc_pages.push_back(res.value());
    }

    const auto rkv = ::shelf::state::make_paged_kv_rotg4_view(kv_pool);
    const std::size_t k_layer_stride = static_cast<std::size_t>(rkv.k_bytes_per_layer);
    const std::size_t v_layer_stride = static_cast<std::size_t>(rkv.v_bytes_per_layer);
    const std::size_t k_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.k_bytes_per_page;
    const std::size_t v_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.v_bytes_per_page;

    std::uint32_t page_cursor = 0u;
    for (const auto& c : chunks_) {
        if (c.tombstone || c.num_pages == 0u) continue;
        for (std::uint32_t p = 0u; p < c.num_pages; ++p) {
            const std::uint32_t dst_page = alloc_pages[page_cursor + p];
            const Status cst = kv_pool.clear_sink_device_if_dirty(dst_page, stream);
            if (!cst.ok()) {
                (void)kv_pool.release_many(alloc_pages);
                return cst;
            }
            const bool is_host = (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr &&
                                  dst_page >= rkv.vram_num_pages);
            const std::uint32_t lp = is_host ? (dst_page - rkv.vram_num_pages) : dst_page;
            for (std::uint32_t l = 0u; l < c.num_layers; ++l) {
                std::uint8_t* dst_k = is_host
                    ? (rkv.k_host_pool + static_cast<std::size_t>(l) * k_host_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.k_bytes_per_page)
                    : (rkv.k_pool + static_cast<std::size_t>(l) * k_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.k_bytes_per_page);
                std::uint8_t* dst_v = is_host
                    ? (rkv.v_host_pool + static_cast<std::size_t>(l) * v_host_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.v_bytes_per_page)
                    : (rkv.v_pool + static_cast<std::size_t>(l) * v_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.v_bytes_per_page);
                const std::uint8_t* src_k = c.k_bytes.data() +
                    (static_cast<std::size_t>(l) * c.num_pages + p) * c.k_bytes_per_page;
                const std::uint8_t* src_v = c.v_bytes.data() +
                    (static_cast<std::size_t>(l) * c.num_pages + p) * c.v_bytes_per_page;
                if (hipMemcpyAsync(dst_k, src_k, c.k_bytes_per_page, hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemcpyAsync(dst_v, src_v, c.v_bytes_per_page, hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)kv_pool.release_many(alloc_pages);
                    return Status::hip_error("kv_bank mount page H2D", "hipMemcpyAsync failed", __FILE__, __LINE__);
                }
            }
        }
        page_cursor += c.num_pages;
    }

    if (mounted_device_ != device_id) {
        (void)release_device_scratch_locked();
        mounted_device_ = device_id;
    }
    if (scratch_.bank_pages_cap < total_pages) {
        if (scratch_.d_bank_pages != nullptr) (void)hipFree(scratch_.d_bank_pages);
        scratch_.d_bank_pages = nullptr;
        scratch_.bank_pages_cap = 0u;
        if (hipMalloc(&scratch_.d_bank_pages,
                      static_cast<std::size_t>(total_pages) * sizeof(std::uint32_t)) != hipSuccess) {
            (void)kv_pool.release_many(alloc_pages);
            return Status::hip_error("kv_bank alloc d_bank_pages", "hipMalloc failed", __FILE__, __LINE__);
        }
        scratch_.bank_pages_cap = total_pages;
    }
    if (hipMemcpyAsync(scratch_.d_bank_pages, alloc_pages.data(),
                       static_cast<std::size_t>(total_pages) * sizeof(std::uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)kv_pool.release_many(alloc_pages);
        return Status::hip_error("kv_bank upload d_bank_pages", "hipMemcpyAsync failed", __FILE__, __LINE__);
    }

    mounted_qsa_blocks_ = 0u;
    scratch_.qsa_uploaded = false;
    if (all_have_qsa) {
        const std::uint32_t total_qsa_blocks = total_pages * 4u;
        if (scratch_.qsa_blocks_cap < total_qsa_blocks) {
            if (scratch_.d_qsa_k_i8 != nullptr) (void)hipFree(scratch_.d_qsa_k_i8);
            if (scratch_.d_qsa_k_scale != nullptr) (void)hipFree(scratch_.d_qsa_k_scale);
            scratch_.d_qsa_k_i8 = nullptr;
            scratch_.d_qsa_k_scale = nullptr;
            scratch_.qsa_blocks_cap = 0u;
            const std::size_t i8_bytes =
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * kMuseQsaHeadDim;
            const std::size_t sc_bytes =
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * sizeof(float);
            if (hipMalloc(&scratch_.d_qsa_k_i8, i8_bytes) != hipSuccess ||
                hipMalloc(&scratch_.d_qsa_k_scale, sc_bytes) != hipSuccess) {
                (void)kv_pool.release_many(alloc_pages);
                return Status::hip_error("kv_bank alloc QSA scratch", "hipMalloc failed", __FILE__, __LINE__);
            }
            scratch_.qsa_blocks_cap = total_qsa_blocks;
        }
        std::vector<std::int8_t> merged_i8(
            static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * kMuseQsaHeadDim);
        std::vector<float> merged_sc(
            static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks);
        std::uint32_t blk_cursor = 0u;
        for (const auto& c : chunks_) {
            if (c.tombstone || c.num_pages == 0u) continue;
            const std::uint32_t cb = c.num_pages * 4u;
            for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
                std::memcpy(
                    merged_i8.data() + (static_cast<std::size_t>(gl) * total_qsa_blocks + blk_cursor) * kMuseQsaHeadDim,
                    c.qsa_k_i8.data() + static_cast<std::size_t>(gl) * cb * kMuseQsaHeadDim,
                    static_cast<std::size_t>(cb) * kMuseQsaHeadDim);
                std::memcpy(
                    merged_sc.data() + static_cast<std::size_t>(gl) * total_qsa_blocks + blk_cursor,
                    c.qsa_k_scale.data() + static_cast<std::size_t>(gl) * cb,
                    static_cast<std::size_t>(cb) * sizeof(float));
            }
            blk_cursor += cb;
        }
        if (hipMemcpyAsync(scratch_.d_qsa_k_i8, merged_i8.data(), merged_i8.size(),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_qsa_k_scale, merged_sc.data(), merged_sc.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)kv_pool.release_many(alloc_pages);
            return Status::hip_error("kv_bank upload QSA keys", "hipMemcpyAsync failed", __FILE__, __LINE__);
        }
        mounted_qsa_blocks_ = total_qsa_blocks;
        scratch_.qsa_uploaded = true;
    }

    if (hipStreamSynchronize(stream) != hipSuccess) {
        (void)kv_pool.release_many(alloc_pages);
        return Status::hip_error("kv_bank mount sync", "hipStreamSynchronize failed", __FILE__, __LINE__);
    }

    mounted_pages_ = std::move(alloc_pages);
    mounted_pool_ = &kv_pool;
    mounted_tokens_.store(total_pages * first_live->page_tokens, std::memory_order_release);
    mount_flag_.store(true, std::memory_order_release);
    return Status::make_ok();
}

Status MuseKvBankRuntime::unmount(::shelf::state::PagedKVPool* kv_pool) {
    std::lock_guard<std::mutex> lk(mu_);
    Status st = Status::make_ok();
    auto* target_pool = (kv_pool != nullptr) ? kv_pool : mounted_pool_;
    if (!mounted_pages_.empty() && target_pool != nullptr) {
        st = target_pool->release_many(mounted_pages_);
    }
    mounted_pages_.clear();
    mounted_pool_ = nullptr;
    mounted_qsa_blocks_ = 0u;
    scratch_.qsa_uploaded = false;
    mount_flag_.store(false, std::memory_order_release);
    mounted_tokens_.store(0u, std::memory_order_release);
    return st;
}

Status MuseKvBankRuntime::clear(::shelf::state::PagedKVPool* kv_pool) {
    Status first = unmount(kv_pool);
    std::lock_guard<std::mutex> lk(mu_);
    capture_armed_ = false;
    capture_flag_.store(false, std::memory_order_release);
    chunks_.clear();
    const Status sst = release_device_scratch_locked();
    if (first.ok() && !sst.ok()) first = sst;
    return first;
}

Status MuseKvBankRuntime::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    Status first = Status::make_ok();
    if (!mounted_pages_.empty() && mounted_pool_ != nullptr) {
        first = mounted_pool_->release_many(mounted_pages_);
    }
    mounted_pages_.clear();
    mounted_pool_ = nullptr;
    mounted_qsa_blocks_ = 0u;
    mount_flag_.store(false, std::memory_order_release);
    mounted_tokens_.store(0u, std::memory_order_release);
    capture_armed_ = false;
    capture_flag_.store(false, std::memory_order_release);
    chunks_.clear();
    const Status sst = release_device_scratch_locked();
    if (first.ok() && !sst.ok()) first = sst;
    return first;
}

Status MuseKvBankRuntime::prepare_step_view(
    const ::shelf::runtime::HostExecutionContext& ctx,
    int device_id,
    bool build_shifted_positions,
    hipStream_t stream,
    MuseKvBankStepView& out_view) {
    out_view = MuseKvBankStepView{};
    if (!mount_active()) return Status::make_ok();
    std::lock_guard<std::mutex> lk(mu_);
    if (mounted_pages_.empty() || ctx.num_requests != 1u ||
        ctx.actual_rows == 0u || ctx.row_sequence_slots == nullptr ||
        ctx.row_positions == nullptr || ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }
    if (mounted_device_ >= 0 && device_id >= 0 && mounted_device_ != device_id) {
        return Status::make_ok();
    }

    const std::uint32_t m_pages = static_cast<std::uint32_t>(mounted_pages_.size());
    const std::uint32_t orig_stride = ctx.model_state.block_table.block_table_stride;
    const std::uint32_t max_seq = std::max<std::uint32_t>(1u, ctx.model_state.block_table.max_sequences);
    const std::uint32_t dst_stride = orig_stride + m_pages;
    if (scratch_.bt_max_seq < max_seq || scratch_.bt_stride < dst_stride) {
        if (scratch_.d_block_tables != nullptr) (void)hipFree(scratch_.d_block_tables);
        scratch_.d_block_tables = nullptr;
        scratch_.bt_max_seq = 0u;
        scratch_.bt_stride = 0u;
        const std::size_t bytes =
            static_cast<std::size_t>(max_seq) * dst_stride * sizeof(std::uint32_t);
        if (hipMalloc(&scratch_.d_block_tables, bytes) != hipSuccess) {
            return Status::hip_error("kv_bank alloc d_block_tables", "hipMalloc failed", __FILE__, __LINE__);
        }
        scratch_.bt_max_seq = max_seq;
        scratch_.bt_stride = dst_stride;
    }

    if (build_shifted_positions && scratch_.pos_cap < ctx.actual_rows) {
        if (scratch_.d_shifted_pos != nullptr) (void)hipFree(scratch_.d_shifted_pos);
        scratch_.d_shifted_pos = nullptr;
        scratch_.pos_cap = 0u;
        if (hipMalloc(&scratch_.d_shifted_pos,
                      static_cast<std::size_t>(ctx.actual_rows) * sizeof(std::uint32_t)) != hipSuccess) {
            return Status::hip_error("kv_bank alloc d_shifted_pos", "hipMalloc failed", __FILE__, __LINE__);
        }
        scratch_.pos_cap = ctx.actual_rows;
    }

    const std::uint32_t pos_offset = mounted_tokens_.load(std::memory_order_acquire);
    hipLaunchKernelGGL(
        muse_kv_bank_build_step_kernel,
        dim3(1u), dim3(256u), 0u, stream,
        ctx.row_sequence_slots,
        ctx.model_state.block_table.block_tables,
        orig_stride,
        max_seq,
        scratch_.d_bank_pages,
        m_pages,
        scratch_.d_block_tables,
        scratch_.bt_stride,
        build_shifted_positions ? ctx.row_positions : nullptr,
        build_shifted_positions ? scratch_.d_shifted_pos : nullptr,
        ctx.actual_rows,
        pos_offset);
    if (hipGetLastError() != hipSuccess) {
        return Status::hip_error("kv_bank build_step kernel", "launch failed", __FILE__, __LINE__);
    }

    if (build_shifted_positions && scratch_.qsa_uploaded && mounted_qsa_blocks_ > 0u &&
        global_muse_qsa_sidecar().fast_active()) {
        const std::uint32_t max_seq_len = std::max<std::uint32_t>(4096u, scratch_.bt_stride * 16u);
        const Status qst = global_muse_qsa_sidecar().ensure_device_ready(device_id, max_seq, max_seq_len);
        if (!qst.ok()) return qst;
        const MuseQsaDeviceView qv = global_muse_qsa_sidecar().device_view(device_id);
        if (qv.k_cache_i8 != nullptr && qv.k_cache_scale != nullptr &&
            mounted_qsa_blocks_ <= qv.max_blocks) {
            hipLaunchKernelGGL(
                muse_kv_bank_copy_qsa_keys_kernel,
                dim3(kMuseQsaGlobalLayers), dim3(256u), 0u, stream,
                ctx.row_sequence_slots,
                ctx.row_positions,
                scratch_.d_qsa_k_i8,
                scratch_.d_qsa_k_scale,
                mounted_qsa_blocks_,
                qv.k_cache_i8,
                qv.k_cache_scale,
                qv.max_sequences,
                qv.max_blocks);
            if (hipGetLastError() != hipSuccess) {
                return Status::hip_error("kv_bank copy_qsa kernel", "launch failed", __FILE__, __LINE__);
            }
        }
    }

    out_view.active = true;
    out_view.table.block_tables = scratch_.d_block_tables;
    out_view.table.max_sequences = max_seq;
    out_view.table.block_table_stride = scratch_.bt_stride;
    out_view.shifted_positions = build_shifted_positions ? scratch_.d_shifted_pos : nullptr;
    out_view.pos_offset = pos_offset;
    out_view.bank_pages = m_pages;
    return Status::make_ok();
}

MuseKvBankSnapshot MuseKvBankRuntime::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    MuseKvBankSnapshot s{};
    s.capture_armed = capture_armed_;
    s.mounted = !mounted_pages_.empty();
    s.total_chunks = static_cast<std::uint32_t>(chunks_.size());
    std::uint32_t live = 0u;
    for (const auto& c : chunks_) {
        if (!c.tombstone && c.num_pages > 0u) ++live;
    }
    s.live_chunks = live;
    s.mounted_pages = static_cast<std::uint32_t>(mounted_pages_.size());
    s.mounted_tokens = mounted_tokens_.load(std::memory_order_acquire);
    s.last_captured_chunk_id = last_captured_chunk_id_;
    s.captures_completed = captures_completed_;
    return s;
}

MuseKvBankRuntime& global_muse_kv_bank() noexcept {
    static MuseKvBankRuntime instance;
    return instance;
}

}
