#include <shelf/inference/state/swa_ring_kv_pool.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>

namespace shelf {
namespace state {
namespace {

constexpr std::size_t align_up_256(std::size_t bytes) noexcept {
    return (bytes + kSwaRingKvPoolAlignment - 1u) & ~(kSwaRingKvPoolAlignment - 1u);
}

void add_aligned(std::size_t& total, std::size_t bytes) noexcept {
    if (bytes == 0u) return;
    total = align_up_256(total) + bytes;
}

void resolve_window_pages(
    uint32_t boundary,
    uint32_t sliding_window,
    uint32_t page_tokens,
    uint32_t ring_pages,
    uint32_t checkpoint_pages,
    uint32_t& lp_begin_out,
    uint32_t& num_live_out) noexcept {
    if (boundary == 0u) {
        lp_begin_out = 0u;
        num_live_out = 0u;
        return;
    }
    if (boundary == 0xFFFFFFFFu) {
        lp_begin_out = 0u;
        num_live_out = std::min(checkpoint_pages, ring_pages);
        return;
    }
    const uint32_t win_begin = boundary > sliding_window ? (boundary - sliding_window) : 0u;
    const uint32_t lp_begin = win_begin / page_tokens;
    const uint32_t lp_end = (boundary + page_tokens - 1u) / page_tokens;
    const uint32_t span = lp_end > lp_begin ? (lp_end - lp_begin) : 0u;
    lp_begin_out = lp_begin;
    num_live_out = std::min(std::min(span, checkpoint_pages), ring_pages);
}

Status transfer_ring_plane_2d(
    std::byte* dev_base,
    std::byte* host_base,
    uint32_t slot,
    uint32_t ring_pages,
    uint32_t total_pages,
    uint32_t checkpoint_pages,
    uint32_t num_layers,
    std::size_t bytes_per_page,
    uint32_t lp_begin,
    uint32_t num_live,
    hipMemcpyKind kind,
    hipStream_t stream) {
    if (num_live == 0u || bytes_per_page == 0u || num_layers == 0u) {
        return Status::make_ok();
    }
    const std::size_t dev_pitch = static_cast<std::size_t>(total_pages) * bytes_per_page;
    const std::size_t host_pitch = static_cast<std::size_t>(checkpoint_pages) * bytes_per_page;
    const std::size_t slot_off = static_cast<std::size_t>(slot) * ring_pages * bytes_per_page;
    const uint32_t start_ring = lp_begin % ring_pages;
    const uint32_t first_chunk = std::min(num_live, ring_pages - start_ring);
    const uint32_t second_chunk = num_live - first_chunk;

    auto copy_chunk = [&](uint32_t dev_ring_off, uint32_t host_page_off, uint32_t count) -> Status {
        if (count == 0u) return Status::make_ok();
        std::byte* dev_ptr = dev_base + slot_off + static_cast<std::size_t>(dev_ring_off) * bytes_per_page;
        std::byte* host_ptr = host_base + static_cast<std::size_t>(host_page_off) * bytes_per_page;
        const std::size_t width = static_cast<std::size_t>(count) * bytes_per_page;
        hipError_t err = hipSuccess;
        if (kind == hipMemcpyDeviceToHost) {
            err = hipMemcpy2DAsync(host_ptr, host_pitch, dev_ptr, dev_pitch, width, num_layers, kind, stream);
        } else {
            err = hipMemcpy2DAsync(dev_ptr, dev_pitch, host_ptr, host_pitch, width, num_layers, kind, stream);
        }
        if (err != hipSuccess) {
            return Status::hip_error("swa ring checkpoint transfer", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    Status st = copy_chunk(start_ring, 0u, first_chunk);
    if (!st.ok()) return st;
    return copy_chunk(0u, first_chunk, second_chunk);
}

Status transfer_sink_plane_2d(
    std::byte* dev_base,
    std::byte* host_base,
    uint32_t slot,
    uint32_t sink_slots,
    uint32_t num_layers,
    std::size_t bytes_per_slot,
    hipMemcpyKind kind,
    hipStream_t stream) {
    if (bytes_per_slot == 0u || sink_slots == 0u || num_layers == 0u) {
        return Status::make_ok();
    }
    const std::size_t dev_pitch = static_cast<std::size_t>(sink_slots) * bytes_per_slot;
    const std::size_t host_pitch = bytes_per_slot;
    std::byte* dev_ptr = dev_base + static_cast<std::size_t>(slot) * bytes_per_slot;
    hipError_t err = hipSuccess;
    if (kind == hipMemcpyDeviceToHost) {
        err = hipMemcpy2DAsync(host_base, host_pitch, dev_ptr, dev_pitch, bytes_per_slot, num_layers, kind, stream);
    } else {
        err = hipMemcpy2DAsync(dev_ptr, dev_pitch, host_base, host_pitch, bytes_per_slot, num_layers, kind, stream);
    }
    if (err != hipSuccess) {
        return Status::hip_error("swa ring sink checkpoint transfer", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}

uint32_t swa_ring_kv_pages(
    uint32_t sliding_window,
    uint32_t max_batch_rows,
    uint32_t page_tokens) noexcept {
    if (sliding_window == 0u || page_tokens == 0u) return 0u;
    const uint64_t batch_span = std::max<uint64_t>(max_batch_rows, 64u);
    const uint64_t total_tokens = static_cast<uint64_t>(sliding_window) + batch_span + page_tokens;
    const uint64_t pages = (total_tokens + page_tokens - 1u) / page_tokens + 2u;
    return static_cast<uint32_t>(std::min<uint64_t>(pages, UINT32_MAX));
}

uint32_t swa_ring_kv_checkpoint_pages(
    uint32_t sliding_window,
    uint32_t page_tokens) noexcept {
    if (sliding_window == 0u || page_tokens == 0u) return 0u;
    return (sliding_window + page_tokens - 1u) / page_tokens + 1u;
}

SwaRingKvPoolLayout SwaRingKvPoolLayout::make(
    uint32_t num_swa_layers,
    uint32_t sliding_window,
    uint32_t max_batch_rows,
    uint32_t page_tokens,
    uint32_t kv_heads,
    uint32_t head_dim,
    KVCacheDType dtype,
    RotG4KVCacheFormat rotg4_format) noexcept {
    SwaRingKvPoolLayout l{};
    l.num_swa_layers = num_swa_layers;
    l.sliding_window = sliding_window;
    l.ring_pages = swa_ring_kv_pages(sliding_window, max_batch_rows, page_tokens);
    l.page_tokens = page_tokens;
    l.kv_heads = kv_heads;
    l.head_dim = head_dim;
    l.dtype = dtype;
    l.rotg4_format = rotg4_format;
    return l;
}

std::size_t SwaRingKvPoolBytes::total_aligned() const noexcept {
    std::size_t total = 0u;
    add_aligned(total, k_pool);
    add_aligned(total, v_pool);
    add_aligned(total, k_scales);
    add_aligned(total, v_scales);
    add_aligned(total, k_sink);
    add_aligned(total, v_sink);
    add_aligned(total, page_sink_ids);
    add_aligned(total, block_table);
    return total;
}

SwaRingKvPoolBytes swa_ring_kv_pool_bytes(
    uint32_t max_sequences,
    uint32_t block_table_stride,
    const SwaRingKvPoolLayout& layout) noexcept {
    SwaRingKvPoolBytes out{};
    if (max_sequences == 0u || layout.num_swa_layers == 0u || layout.ring_pages == 0u ||
        layout.page_tokens == 0u || layout.kv_heads == 0u || layout.head_dim == 0u) {
        return out;
    }
    const std::size_t total_pages = static_cast<std::size_t>(max_sequences) * layout.ring_pages;
    const std::size_t slots =
        static_cast<std::size_t>(layout.num_swa_layers) * total_pages * layout.page_tokens * layout.kv_heads;
    if (layout.dtype == KVCacheDType::ROTG4) {
        out.k_pool = slots * ::shelf::kernel::rotg4_k_slot_bytes(layout.rotg4_format, layout.head_dim);
        out.v_pool = slots * ::shelf::kernel::rotg4_v_slot_bytes(layout.rotg4_format, layout.head_dim);
        if (::shelf::kernel::rotg4_format_valid(layout.rotg4_format)) {
            const uint32_t sink_toks = std::min<uint32_t>(layout.page_tokens, layout.rotg4_format.sink_tokens);
            const std::size_t sink_bytes =
                static_cast<std::size_t>(layout.num_swa_layers) * max_sequences * sink_toks *
                layout.kv_heads * layout.head_dim * sizeof(uint16_t);
            out.k_sink = sink_bytes;
            out.v_sink = sink_bytes;
            out.page_sink_ids = total_pages * sizeof(uint32_t);
        }
    } else if (layout.dtype == KVCacheDType::FP8_E4M3) {
        const std::size_t data_bytes = slots * layout.head_dim * sizeof(fp8e4m3_storage_t);
        const std::size_t scale_bytes = slots * sizeof(float);
        out.k_pool = data_bytes;
        out.v_pool = data_bytes;
        out.k_scales = scale_bytes;
        out.v_scales = scale_bytes;
    } else {
        const std::size_t data_bytes = slots * layout.head_dim * sizeof(bf16_t);
        out.k_pool = data_bytes;
        out.v_pool = data_bytes;
    }
    if (block_table_stride > 0u) {
        out.block_table = static_cast<std::size_t>(max_sequences) * block_table_stride * sizeof(uint32_t);
    }
    return out;
}

Result<SwaRingKvPool> SwaRingKvPool::create(
    gpu::GpuArena& arena,
    uint32_t max_sequences,
    uint32_t block_table_stride,
    const SwaRingKvPoolLayout& layout) {
    if (max_sequences == 0u || block_table_stride == 0u ||
        layout.num_swa_layers == 0u || layout.sliding_window == 0u ||
        layout.ring_pages == 0u || layout.page_tokens == 0u ||
        layout.kv_heads == 0u || layout.head_dim == 0u) {
        return Status::invalid_argument("SwaRingKvPool: invalid geometry", __FILE__, __LINE__);
    }
    if (layout.dtype != KVCacheDType::BF16 &&
        layout.dtype != KVCacheDType::FP8_E4M3 &&
        layout.dtype != KVCacheDType::ROTG4) {
        return Status::invalid_argument("SwaRingKvPool: unsupported KV dtype", __FILE__, __LINE__);
    }
    if (layout.dtype == KVCacheDType::ROTG4 &&
        (!::shelf::kernel::rotg4_head_dim_supported(layout.head_dim) ||
         !::shelf::kernel::rotg4_format_valid(layout.rotg4_format))) {
        return Status::invalid_argument("SwaRingKvPool: invalid RotG4 format or head_dim", __FILE__, __LINE__);
    }

    const uint64_t total_pages_64 = static_cast<uint64_t>(max_sequences) * layout.ring_pages;
    if (total_pages_64 > UINT32_MAX) {
        return Status::overflow("SwaRingKvPool: total pages overflow", __FILE__, __LINE__);
    }
    const uint32_t total_pages = static_cast<uint32_t>(total_pages_64);
    const uint64_t elems_per_token = static_cast<uint64_t>(layout.kv_heads) * layout.head_dim;
    const uint64_t elems_per_page = static_cast<uint64_t>(layout.page_tokens) * elems_per_token;
    const uint64_t elems_per_layer = static_cast<uint64_t>(total_pages) * elems_per_page;
    if (elems_per_layer > UINT32_MAX) {
        return Status::overflow("SwaRingKvPool: layer stride exceeds uint32", __FILE__, __LINE__);
    }

    const SwaRingKvPoolBytes bytes = swa_ring_kv_pool_bytes(max_sequences, block_table_stride, layout);

    SwaRingKvPool pool;
    pool.max_sequences_ = max_sequences;
    pool.block_table_stride_ = block_table_stride;
    pool.total_pages_ = total_pages;
    pool.checkpoint_pages_ = swa_ring_kv_checkpoint_pages(layout.sliding_window, layout.page_tokens);
    pool.layout_ = layout;

    const std::size_t pool_elems =
        static_cast<std::size_t>(layout.num_swa_layers) * total_pages * layout.page_tokens *
        layout.kv_heads * layout.head_dim;
    const std::size_t scale_elems =
        static_cast<std::size_t>(layout.num_swa_layers) * total_pages * layout.page_tokens * layout.kv_heads;

    if (layout.dtype == KVCacheDType::ROTG4) {
        auto k_alloc = arena.allocate_aligned(bytes.k_pool, kSwaRingKvPoolAlignment);
        if (!k_alloc.ok()) return k_alloc.status();
        auto k_tensor = gpu::Tensor::create<uint8_t>(k_alloc.release(), {bytes.k_pool}, {1});
        if (!k_tensor.ok()) return k_tensor.status();
        pool.k_pool_ = k_tensor.release();

        auto v_alloc = arena.allocate_aligned(bytes.v_pool, kSwaRingKvPoolAlignment);
        if (!v_alloc.ok()) return v_alloc.status();
        auto v_tensor = gpu::Tensor::create<uint8_t>(v_alloc.release(), {bytes.v_pool}, {1});
        if (!v_tensor.ok()) return v_tensor.status();
        pool.v_pool_ = v_tensor.release();

        const uint32_t s_toks = std::min<uint32_t>(layout.page_tokens, layout.rotg4_format.sink_tokens);
        const std::size_t sink_elems =
            static_cast<std::size_t>(layout.num_swa_layers) * max_sequences * s_toks *
            layout.kv_heads * layout.head_dim;
        auto ks_alloc = arena.allocate_aligned(bytes.k_sink, kSwaRingKvPoolAlignment);
        if (!ks_alloc.ok()) return ks_alloc.status();
        auto ks_tensor = gpu::Tensor::create<uint16_t>(ks_alloc.release(), {sink_elems}, {1});
        if (!ks_tensor.ok()) return ks_tensor.status();
        pool.k_sink_pool_ = ks_tensor.release();

        auto vs_alloc = arena.allocate_aligned(bytes.v_sink, kSwaRingKvPoolAlignment);
        if (!vs_alloc.ok()) return vs_alloc.status();
        auto vs_tensor = gpu::Tensor::create<uint16_t>(vs_alloc.release(), {sink_elems}, {1});
        if (!vs_tensor.ok()) return vs_tensor.status();
        pool.v_sink_pool_ = vs_tensor.release();

        auto pid_alloc = arena.allocate_aligned(bytes.page_sink_ids, kSwaRingKvPoolAlignment);
        if (!pid_alloc.ok()) return pid_alloc.status();
        auto pid_tensor = gpu::Tensor::create<uint32_t>(pid_alloc.release(), {total_pages}, {1});
        if (!pid_tensor.ok()) return pid_tensor.status();
        pool.d_page_sink_id_ = pid_tensor.release();

        std::vector<uint32_t> host_sink_ids(total_pages, kInvalidSinkSlot);
        for (uint32_t s = 0u; s < max_sequences; ++s) {
            host_sink_ids[static_cast<std::size_t>(s) * layout.ring_pages] = s;
        }
        const hipError_t sid_err = hipMemcpy(
            pool.d_page_sink_id_.data<uint32_t>(),
            host_sink_ids.data(),
            bytes.page_sink_ids,
            hipMemcpyHostToDevice);
        if (sid_err != hipSuccess) {
            return Status::hip_error("SwaRingKvPool: init sink ids", hipGetErrorString(sid_err), __FILE__, __LINE__);
        }
        pool.sink_slots_ = max_sequences;
        pool.sink_slot_tokens_ = s_toks;
    } else if (layout.dtype == KVCacheDType::FP8_E4M3) {
        auto k_alloc = arena.allocate_aligned(bytes.k_pool, kSwaRingKvPoolAlignment);
        if (!k_alloc.ok()) return k_alloc.status();
        auto k_tensor = gpu::Tensor::create<fp8e4m3_storage_t>(k_alloc.release(), {pool_elems}, {1});
        if (!k_tensor.ok()) return k_tensor.status();
        pool.k_pool_ = k_tensor.release();

        auto v_alloc = arena.allocate_aligned(bytes.v_pool, kSwaRingKvPoolAlignment);
        if (!v_alloc.ok()) return v_alloc.status();
        auto v_tensor = gpu::Tensor::create<fp8e4m3_storage_t>(v_alloc.release(), {pool_elems}, {1});
        if (!v_tensor.ok()) return v_tensor.status();
        pool.v_pool_ = v_tensor.release();

        auto ks_alloc = arena.allocate_aligned(bytes.k_scales, kSwaRingKvPoolAlignment);
        if (!ks_alloc.ok()) return ks_alloc.status();
        auto ks_tensor = gpu::Tensor::create<float>(ks_alloc.release(), {scale_elems}, {1});
        if (!ks_tensor.ok()) return ks_tensor.status();
        pool.k_scale_pool_ = ks_tensor.release();

        auto vs_alloc = arena.allocate_aligned(bytes.v_scales, kSwaRingKvPoolAlignment);
        if (!vs_alloc.ok()) return vs_alloc.status();
        auto vs_tensor = gpu::Tensor::create<float>(vs_alloc.release(), {scale_elems}, {1});
        if (!vs_tensor.ok()) return vs_tensor.status();
        pool.v_scale_pool_ = vs_tensor.release();
    } else {
        auto k_alloc = arena.allocate_aligned(bytes.k_pool, kSwaRingKvPoolAlignment);
        if (!k_alloc.ok()) return k_alloc.status();
        auto k_tensor = gpu::Tensor::create<bf16_t>(k_alloc.release(), {pool_elems}, {1});
        if (!k_tensor.ok()) return k_tensor.status();
        pool.k_pool_ = k_tensor.release();

        auto v_alloc = arena.allocate_aligned(bytes.v_pool, kSwaRingKvPoolAlignment);
        if (!v_alloc.ok()) return v_alloc.status();
        auto v_tensor = gpu::Tensor::create<bf16_t>(v_alloc.release(), {pool_elems}, {1});
        if (!v_tensor.ok()) return v_tensor.status();
        pool.v_pool_ = v_tensor.release();
    }

    auto bt_alloc = arena.allocate_aligned(bytes.block_table, kSwaRingKvPoolAlignment);
    if (!bt_alloc.ok()) return bt_alloc.status();
    auto bt_tensor = gpu::Tensor::create<uint32_t>(
        bt_alloc.release(),
        {static_cast<std::size_t>(max_sequences) * block_table_stride},
        {1});
    if (!bt_tensor.ok()) return bt_tensor.status();
    pool.block_tables_ = bt_tensor.release();

    std::vector<uint32_t> host_bt(static_cast<std::size_t>(max_sequences) * block_table_stride);
    for (uint32_t s = 0u; s < max_sequences; ++s) {
        const uint32_t base = s * layout.ring_pages;
        uint32_t* row = host_bt.data() + static_cast<std::size_t>(s) * block_table_stride;
        for (uint32_t lp = 0u; lp < block_table_stride; ++lp) {
            row[lp] = base + (lp % layout.ring_pages);
        }
    }
    const hipError_t bt_err = hipMemcpy(
        pool.block_tables_.data<uint32_t>(),
        host_bt.data(),
        bytes.block_table,
        hipMemcpyHostToDevice);
    if (bt_err != hipSuccess) {
        return Status::hip_error("SwaRingKvPool: init ring block tables", hipGetErrorString(bt_err), __FILE__, __LINE__);
    }

    pool.reserved_bytes_ = bytes.total_aligned();

    pool.view_.dtype = layout.dtype;
    pool.view_.max_sequences = max_sequences;
    pool.view_.ring_pages = layout.ring_pages;
    pool.view_.sliding_window = layout.sliding_window;
    pool.view_.num_swa_layers = layout.num_swa_layers;
    pool.view_.block_table = SequenceBlockTableDeviceView{
        .block_tables = pool.block_tables_.data<uint32_t>(),
        .max_sequences = max_sequences,
        .block_table_stride = block_table_stride,
    };

    if (layout.dtype == KVCacheDType::ROTG4) {
        PagedKVPoolRotG4View rv{};
        rv.k_pool = pool.k_pool_.data<uint8_t>();
        rv.v_pool = pool.v_pool_.data<uint8_t>();
        rv.k_sink_pool = pool.k_sink_pool_.data<uint16_t>();
        rv.v_sink_pool = pool.v_sink_pool_.data<uint16_t>();
        rv.page_sink_ids = pool.d_page_sink_id_.data<uint32_t>();
        rv.page_tokens = layout.page_tokens;
        rv.num_pages = total_pages;
        rv.vram_num_pages = total_pages;
        rv.host_num_pages = 0u;
        rv.num_attention_layers = layout.num_swa_layers;
        rv.kv_heads = layout.kv_heads;
        rv.head_dim = layout.head_dim;
        rv.format = layout.rotg4_format;
        rv.k_slot_bytes = ::shelf::kernel::rotg4_k_slot_bytes(rv.format, rv.head_dim);
        rv.v_slot_bytes = ::shelf::kernel::rotg4_v_slot_bytes(rv.format, rv.head_dim);
        rv.k_bytes_per_token = rv.kv_heads * rv.k_slot_bytes;
        rv.v_bytes_per_token = rv.kv_heads * rv.v_slot_bytes;
        rv.k_bytes_per_page = rv.page_tokens * rv.k_bytes_per_token;
        rv.v_bytes_per_page = rv.page_tokens * rv.v_bytes_per_token;
        rv.k_bytes_per_layer = rv.vram_num_pages * rv.k_bytes_per_page;
        rv.v_bytes_per_layer = rv.vram_num_pages * rv.v_bytes_per_page;
        rv.sink_slots = pool.sink_slots_;
        rv.sink_slot_tokens = pool.sink_slot_tokens_;
        const uint32_t sink_elems_tok = rv.kv_heads * rv.head_dim;
        rv.sink_elems_per_slot = rv.sink_slot_tokens * sink_elems_tok;
        rv.sink_elems_per_layer = rv.sink_slots * rv.sink_elems_per_slot;
        pool.view_.kv_rotg4 = rv;

        pool.k_bytes_per_page_ = rv.k_bytes_per_page;
        pool.v_bytes_per_page_ = rv.v_bytes_per_page;
        pool.sink_bytes_per_slot_ = static_cast<std::size_t>(rv.sink_elems_per_slot) * sizeof(uint16_t);
        const std::size_t ckpt_k_bytes =
            static_cast<std::size_t>(layout.num_swa_layers) * pool.checkpoint_pages_ * pool.k_bytes_per_page_;
        const std::size_t ckpt_v_bytes =
            static_cast<std::size_t>(layout.num_swa_layers) * pool.checkpoint_pages_ * pool.v_bytes_per_page_;
        const std::size_t ckpt_sink_bytes =
            static_cast<std::size_t>(layout.num_swa_layers) * pool.sink_bytes_per_slot_;
        pool.ckpt_k_offset_ = 0u;
        pool.ckpt_v_offset_ = align_up_256(ckpt_k_bytes);
        pool.ckpt_ksink_offset_ = pool.ckpt_v_offset_ + align_up_256(ckpt_v_bytes);
        pool.ckpt_vsink_offset_ = pool.ckpt_ksink_offset_ + align_up_256(ckpt_sink_bytes);
        pool.checkpoint_bytes_ = pool.ckpt_vsink_offset_ + align_up_256(ckpt_sink_bytes);
    } else if (layout.dtype == KVCacheDType::FP8_E4M3) {
        PagedKVPoolFP8View fv{};
        fv.k_pool = pool.k_pool_.data<fp8e4m3_storage_t>();
        fv.v_pool = pool.v_pool_.data<fp8e4m3_storage_t>();
        fv.k_scale_pool = pool.k_scale_pool_.data<float>();
        fv.v_scale_pool = pool.v_scale_pool_.data<float>();
        fv.page_tokens = layout.page_tokens;
        fv.num_pages = total_pages;
        fv.num_attention_layers = layout.num_swa_layers;
        fv.kv_heads = layout.kv_heads;
        fv.head_dim = layout.head_dim;
        fv.elems_per_token = static_cast<uint32_t>(elems_per_token);
        fv.elems_per_page = static_cast<uint32_t>(elems_per_page);
        fv.elems_per_layer = static_cast<uint32_t>(elems_per_layer);
        pool.view_.kv_fp8 = fv;

        pool.k_bytes_per_page_ = static_cast<std::size_t>(elems_per_page) * sizeof(fp8e4m3_storage_t);
        pool.v_bytes_per_page_ = pool.k_bytes_per_page_;
        pool.scale_bytes_per_page_ = static_cast<std::size_t>(layout.page_tokens) * layout.kv_heads * sizeof(float);
        const std::size_t ckpt_kv_bytes =
            static_cast<std::size_t>(layout.num_swa_layers) * pool.checkpoint_pages_ * pool.k_bytes_per_page_;
        const std::size_t ckpt_s_bytes =
            static_cast<std::size_t>(layout.num_swa_layers) * pool.checkpoint_pages_ * pool.scale_bytes_per_page_;
        pool.ckpt_k_offset_ = 0u;
        pool.ckpt_v_offset_ = align_up_256(ckpt_kv_bytes);
        pool.ckpt_ks_offset_ = pool.ckpt_v_offset_ + align_up_256(ckpt_kv_bytes);
        pool.ckpt_vs_offset_ = pool.ckpt_ks_offset_ + align_up_256(ckpt_s_bytes);
        pool.checkpoint_bytes_ = pool.ckpt_vs_offset_ + align_up_256(ckpt_s_bytes);
    } else {
        PagedKVPoolBF16View bv{};
        bv.k_pool = pool.k_pool_.data<bf16_t>();
        bv.v_pool = pool.v_pool_.data<bf16_t>();
        bv.page_tokens = layout.page_tokens;
        bv.num_pages = total_pages;
        bv.num_attention_layers = layout.num_swa_layers;
        bv.kv_heads = layout.kv_heads;
        bv.head_dim = layout.head_dim;
        bv.elems_per_token = static_cast<uint32_t>(elems_per_token);
        bv.elems_per_page = static_cast<uint32_t>(elems_per_page);
        bv.elems_per_layer = static_cast<uint32_t>(elems_per_layer);
        pool.view_.kv_bf16 = bv;

        pool.k_bytes_per_page_ = static_cast<std::size_t>(elems_per_page) * sizeof(bf16_t);
        pool.v_bytes_per_page_ = pool.k_bytes_per_page_;
        const std::size_t ckpt_kv_bytes =
            static_cast<std::size_t>(layout.num_swa_layers) * pool.checkpoint_pages_ * pool.k_bytes_per_page_;
        pool.ckpt_k_offset_ = 0u;
        pool.ckpt_v_offset_ = align_up_256(ckpt_kv_bytes);
        pool.checkpoint_bytes_ = pool.ckpt_v_offset_ + align_up_256(ckpt_kv_bytes);
    }

    return pool;
}

Status SwaRingKvPool::initialize(SequenceSlotId slot, hipStream_t) {
    if (slot >= max_sequences_) {
        return Status::out_of_range("SwaRingKvPool::initialize slot out of range", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status SwaRingKvPool::reset(SequenceSlotId slot, hipStream_t) {
    if (slot >= max_sequences_) {
        return Status::out_of_range("SwaRingKvPool::reset slot out of range", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status SwaRingKvPool::release(SequenceSlotId slot) {
    if (slot >= max_sequences_) {
        return Status::out_of_range("SwaRingKvPool::release slot out of range", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status SwaRingKvPool::copy_slot_from(
    SequenceSlotId dst_slot,
    const SwaRingKvPool& src,
    SequenceSlotId src_slot,
    hipStream_t stream) {
    if (dst_slot >= max_sequences_ || src_slot >= src.max_sequences_) {
        return Status::out_of_range("SwaRingKvPool::copy_slot_from slot out of range", __FILE__, __LINE__);
    }
    if (layout_.dtype != src.layout_.dtype ||
        layout_.num_swa_layers != src.layout_.num_swa_layers ||
        layout_.ring_pages != src.layout_.ring_pages ||
        k_bytes_per_page_ != src.k_bytes_per_page_ ||
        v_bytes_per_page_ != src.v_bytes_per_page_) {
        return Status::invalid_argument("SwaRingKvPool::copy_slot_from layout mismatch", __FILE__, __LINE__);
    }
    auto copy_plane = [&](std::byte* dst_base, const std::byte* src_base, std::size_t bpp) -> Status {
        const std::size_t width = static_cast<std::size_t>(layout_.ring_pages) * bpp;
        const std::size_t dst_pitch = static_cast<std::size_t>(total_pages_) * bpp;
        const std::size_t src_pitch = static_cast<std::size_t>(src.total_pages_) * bpp;
        const hipError_t err = hipMemcpy2DAsync(
            dst_base + static_cast<std::size_t>(dst_slot) * width, dst_pitch,
            src_base + static_cast<std::size_t>(src_slot) * width, src_pitch,
            width, layout_.num_swa_layers, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("SwaRingKvPool::copy_slot_from", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };
    Status st = copy_plane(
        static_cast<std::byte*>(k_pool_.data<void>()),
        static_cast<const std::byte*>(src.k_pool_.data<void>()),
        k_bytes_per_page_);
    if (!st.ok()) return st;
    st = copy_plane(
        static_cast<std::byte*>(v_pool_.data<void>()),
        static_cast<const std::byte*>(src.v_pool_.data<void>()),
        v_bytes_per_page_);
    if (!st.ok()) return st;
    if (layout_.dtype == KVCacheDType::FP8_E4M3) {
        st = copy_plane(
            static_cast<std::byte*>(k_scale_pool_.data<void>()),
            static_cast<const std::byte*>(src.k_scale_pool_.data<void>()),
            scale_bytes_per_page_);
        if (!st.ok()) return st;
        st = copy_plane(
            static_cast<std::byte*>(v_scale_pool_.data<void>()),
            static_cast<const std::byte*>(src.v_scale_pool_.data<void>()),
            scale_bytes_per_page_);
        if (!st.ok()) return st;
    } else if (layout_.dtype == KVCacheDType::ROTG4 && sink_bytes_per_slot_ > 0u) {
        const std::size_t dst_pitch = static_cast<std::size_t>(sink_slots_) * sink_bytes_per_slot_;
        const std::size_t src_pitch = static_cast<std::size_t>(src.sink_slots_) * src.sink_bytes_per_slot_;
        hipError_t err = hipMemcpy2DAsync(
            static_cast<std::byte*>(k_sink_pool_.data<void>()) + static_cast<std::size_t>(dst_slot) * sink_bytes_per_slot_,
            dst_pitch,
            static_cast<const std::byte*>(src.k_sink_pool_.data<void>()) + static_cast<std::size_t>(src_slot) * sink_bytes_per_slot_,
            src_pitch,
            sink_bytes_per_slot_, layout_.num_swa_layers, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("SwaRingKvPool::copy_slot_from K sink", hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipMemcpy2DAsync(
            static_cast<std::byte*>(v_sink_pool_.data<void>()) + static_cast<std::size_t>(dst_slot) * sink_bytes_per_slot_,
            dst_pitch,
            static_cast<const std::byte*>(src.v_sink_pool_.data<void>()) + static_cast<std::size_t>(src_slot) * sink_bytes_per_slot_,
            src_pitch,
            sink_bytes_per_slot_, layout_.num_swa_layers, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("SwaRingKvPool::copy_slot_from V sink", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status SwaRingKvPool::gather_kv_positions(
    SequenceSlotId slot,
    uint32_t position,
    std::span<const uint32_t> rows,
    hipStream_t stream) {
    if (slot >= max_sequences_) {
        return Status::out_of_range("SwaRingKvPool::gather_kv_positions slot out of range", __FILE__, __LINE__);
    }
    const uint32_t pt = layout_.page_tokens;
    const uint32_t rp = layout_.ring_pages;
    const std::size_t k_bpt = k_bytes_per_page_ / pt;
    const std::size_t v_bpt = v_bytes_per_page_ / pt;
    const std::size_t s_bpt = scale_bytes_per_page_ / pt;
    const std::size_t k_pitch = static_cast<std::size_t>(total_pages_) * k_bytes_per_page_;
    const std::size_t v_pitch = static_cast<std::size_t>(total_pages_) * v_bytes_per_page_;
    const std::size_t s_pitch = static_cast<std::size_t>(total_pages_) * scale_bytes_per_page_;
    auto* k_base = static_cast<std::byte*>(k_pool_.data<void>());
    auto* v_base = static_cast<std::byte*>(v_pool_.data<void>());
    auto* ks_base = layout_.dtype == KVCacheDType::FP8_E4M3 ? static_cast<std::byte*>(k_scale_pool_.data<void>()) : nullptr;
    auto* vs_base = layout_.dtype == KVCacheDType::FP8_E4M3 ? static_cast<std::byte*>(v_scale_pool_.data<void>()) : nullptr;

    for (uint32_t dst_row = 0u; dst_row < rows.size(); ++dst_row) {
        const uint32_t src_row = rows[dst_row];
        if (src_row == dst_row) continue;
        if (src_row > UINT32_MAX - position || dst_row > UINT32_MAX - position) {
            return Status::out_of_range("SwaRingKvPool::gather_kv_positions overflow", __FILE__, __LINE__);
        }
        const uint32_t src_pos = position + src_row;
        const uint32_t dst_pos = position + dst_row;
        const std::size_t src_page = static_cast<std::size_t>(slot) * rp + (src_pos / pt) % rp;
        const std::size_t dst_page = static_cast<std::size_t>(slot) * rp + (dst_pos / pt) % rp;
        const std::size_t src_tok = src_page * pt + (src_pos % pt);
        const std::size_t dst_tok = dst_page * pt + (dst_pos % pt);

        hipError_t err = hipMemcpy2DAsync(
            k_base + dst_tok * k_bpt, k_pitch,
            k_base + src_tok * k_bpt, k_pitch,
            k_bpt, layout_.num_swa_layers, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("SwaRingKvPool::gather K", hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipMemcpy2DAsync(
            v_base + dst_tok * v_bpt, v_pitch,
            v_base + src_tok * v_bpt, v_pitch,
            v_bpt, layout_.num_swa_layers, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("SwaRingKvPool::gather V", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (layout_.dtype == KVCacheDType::FP8_E4M3) {
            err = hipMemcpy2DAsync(
                ks_base + dst_tok * s_bpt, s_pitch,
                ks_base + src_tok * s_bpt, s_pitch,
                s_bpt, layout_.num_swa_layers, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("SwaRingKvPool::gather K scale", hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpy2DAsync(
                vs_base + dst_tok * s_bpt, s_pitch,
                vs_base + src_tok * s_bpt, s_pitch,
                s_bpt, layout_.num_swa_layers, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("SwaRingKvPool::gather V scale", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

Status SwaRingKvPool::capture_checkpoint_at_boundary(
    SequenceSlotId slot,
    uint32_t boundary,
    void* dst_checkpoint_buf,
    hipStream_t stream) const {
    if (checkpoint_bytes_ == 0u) return Status::make_ok();
    if (slot >= max_sequences_) {
        return Status::out_of_range("SwaRingKvPool capture slot out of range", __FILE__, __LINE__);
    }
    if (dst_checkpoint_buf == nullptr) {
        return Status::invalid_argument("SwaRingKvPool capture null buffer", __FILE__, __LINE__);
    }
    uint32_t lp_begin = 0u;
    uint32_t num_live = 0u;
    resolve_window_pages(
        boundary, layout_.sliding_window, layout_.page_tokens,
        layout_.ring_pages, checkpoint_pages_, lp_begin, num_live);
    if (num_live == 0u) return Status::make_ok();

    auto* dst = static_cast<std::byte*>(dst_checkpoint_buf);
    Status st = transfer_ring_plane_2d(
        const_cast<std::byte*>(static_cast<const std::byte*>(k_pool_.data<void>())),
        dst + ckpt_k_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
        layout_.num_swa_layers, k_bytes_per_page_, lp_begin, num_live, hipMemcpyDeviceToHost, stream);
    if (!st.ok()) return st;
    st = transfer_ring_plane_2d(
        const_cast<std::byte*>(static_cast<const std::byte*>(v_pool_.data<void>())),
        dst + ckpt_v_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
        layout_.num_swa_layers, v_bytes_per_page_, lp_begin, num_live, hipMemcpyDeviceToHost, stream);
    if (!st.ok()) return st;

    if (layout_.dtype == KVCacheDType::FP8_E4M3) {
        st = transfer_ring_plane_2d(
            const_cast<std::byte*>(static_cast<const std::byte*>(k_scale_pool_.data<void>())),
            dst + ckpt_ks_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
            layout_.num_swa_layers, scale_bytes_per_page_, lp_begin, num_live, hipMemcpyDeviceToHost, stream);
        if (!st.ok()) return st;
        st = transfer_ring_plane_2d(
            const_cast<std::byte*>(static_cast<const std::byte*>(v_scale_pool_.data<void>())),
            dst + ckpt_vs_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
            layout_.num_swa_layers, scale_bytes_per_page_, lp_begin, num_live, hipMemcpyDeviceToHost, stream);
        if (!st.ok()) return st;
    } else if (layout_.dtype == KVCacheDType::ROTG4 && lp_begin == 0u && sink_bytes_per_slot_ > 0u) {
        st = transfer_sink_plane_2d(
            const_cast<std::byte*>(static_cast<const std::byte*>(k_sink_pool_.data<void>())),
            dst + ckpt_ksink_offset_, slot, sink_slots_, layout_.num_swa_layers,
            sink_bytes_per_slot_, hipMemcpyDeviceToHost, stream);
        if (!st.ok()) return st;
        st = transfer_sink_plane_2d(
            const_cast<std::byte*>(static_cast<const std::byte*>(v_sink_pool_.data<void>())),
            dst + ckpt_vsink_offset_, slot, sink_slots_, layout_.num_swa_layers,
            sink_bytes_per_slot_, hipMemcpyDeviceToHost, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status SwaRingKvPool::restore_checkpoint_at_boundary(
    SequenceSlotId slot,
    uint32_t boundary,
    const void* src_checkpoint_buf,
    hipStream_t stream) {
    if (checkpoint_bytes_ == 0u) return Status::make_ok();
    if (slot >= max_sequences_) {
        return Status::out_of_range("SwaRingKvPool restore slot out of range", __FILE__, __LINE__);
    }
    if (src_checkpoint_buf == nullptr) {
        return Status::invalid_argument("SwaRingKvPool restore null buffer", __FILE__, __LINE__);
    }
    uint32_t lp_begin = 0u;
    uint32_t num_live = 0u;
    resolve_window_pages(
        boundary, layout_.sliding_window, layout_.page_tokens,
        layout_.ring_pages, checkpoint_pages_, lp_begin, num_live);
    if (num_live == 0u) return Status::make_ok();

    auto* src = const_cast<std::byte*>(static_cast<const std::byte*>(src_checkpoint_buf));
    Status st = transfer_ring_plane_2d(
        static_cast<std::byte*>(k_pool_.data<void>()),
        src + ckpt_k_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
        layout_.num_swa_layers, k_bytes_per_page_, lp_begin, num_live, hipMemcpyHostToDevice, stream);
    if (!st.ok()) return st;
    st = transfer_ring_plane_2d(
        static_cast<std::byte*>(v_pool_.data<void>()),
        src + ckpt_v_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
        layout_.num_swa_layers, v_bytes_per_page_, lp_begin, num_live, hipMemcpyHostToDevice, stream);
    if (!st.ok()) return st;

    if (layout_.dtype == KVCacheDType::FP8_E4M3) {
        st = transfer_ring_plane_2d(
            static_cast<std::byte*>(k_scale_pool_.data<void>()),
            src + ckpt_ks_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
            layout_.num_swa_layers, scale_bytes_per_page_, lp_begin, num_live, hipMemcpyHostToDevice, stream);
        if (!st.ok()) return st;
        st = transfer_ring_plane_2d(
            static_cast<std::byte*>(v_scale_pool_.data<void>()),
            src + ckpt_vs_offset_, slot, layout_.ring_pages, total_pages_, checkpoint_pages_,
            layout_.num_swa_layers, scale_bytes_per_page_, lp_begin, num_live, hipMemcpyHostToDevice, stream);
        if (!st.ok()) return st;
    } else if (layout_.dtype == KVCacheDType::ROTG4 && lp_begin == 0u && sink_bytes_per_slot_ > 0u) {
        st = transfer_sink_plane_2d(
            static_cast<std::byte*>(k_sink_pool_.data<void>()),
            src + ckpt_ksink_offset_, slot, sink_slots_, layout_.num_swa_layers,
            sink_bytes_per_slot_, hipMemcpyHostToDevice, stream);
        if (!st.ok()) return st;
        st = transfer_sink_plane_2d(
            static_cast<std::byte*>(v_sink_pool_.data<void>()),
            src + ckpt_vsink_offset_, slot, sink_slots_, layout_.num_swa_layers,
            sink_bytes_per_slot_, hipMemcpyHostToDevice, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

void SwaRingKvPool::normalize_checkpoint_for_tier(
    uint32_t boundary,
    void* checkpoint_buf) const noexcept {
    if (checkpoint_bytes_ == 0u || checkpoint_buf == nullptr) return;
    uint32_t lp_begin = 0u;
    uint32_t num_live = 0u;
    resolve_window_pages(
        boundary, layout_.sliding_window, layout_.page_tokens,
        layout_.ring_pages, checkpoint_pages_, lp_begin, num_live);
    auto* base = static_cast<std::byte*>(checkpoint_buf);
    auto zero_tail = [&](std::size_t offset, std::size_t bpp) {
        if (num_live >= checkpoint_pages_ || bpp == 0u) return;
        const std::size_t live_bytes = static_cast<std::size_t>(num_live) * bpp;
        const std::size_t pitch = static_cast<std::size_t>(checkpoint_pages_) * bpp;
        for (uint32_t l = 0u; l < layout_.num_swa_layers; ++l) {
            std::memset(base + offset + static_cast<std::size_t>(l) * pitch + live_bytes, 0, pitch - live_bytes);
        }
    };
    zero_tail(ckpt_k_offset_, k_bytes_per_page_);
    zero_tail(ckpt_v_offset_, v_bytes_per_page_);
    if (layout_.dtype == KVCacheDType::FP8_E4M3) {
        zero_tail(ckpt_ks_offset_, scale_bytes_per_page_);
        zero_tail(ckpt_vs_offset_, scale_bytes_per_page_);
    } else if (layout_.dtype == KVCacheDType::ROTG4 && sink_bytes_per_slot_ > 0u &&
               (lp_begin != 0u || num_live == 0u)) {
        const std::size_t sink_total = static_cast<std::size_t>(layout_.num_swa_layers) * sink_bytes_per_slot_;
        std::memset(base + ckpt_ksink_offset_, 0, sink_total);
        std::memset(base + ckpt_vsink_offset_, 0, sink_total);
    }
}

}
}
