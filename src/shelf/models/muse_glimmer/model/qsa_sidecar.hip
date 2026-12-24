#include <shelf/models/muse_glimmer/qsa_sidecar.h>

#include <shelf/core/gpu/scoped_device.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace shelf::muse_glimmer {
namespace {

struct SfqsaHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t num_global_layers;
    std::uint32_t hidden_size;
    std::uint32_t q_heads;
    std::uint32_t k_heads;
    std::uint32_t head_dim;
    std::uint32_t compress_ratio;
    std::uint32_t sink_blocks;
    std::uint32_t local_blocks;
    std::uint32_t budget_blocks;
    std::uint32_t reserved[4];
};
static_assert(sizeof(SfqsaHeader) == 64u);

__device__ __forceinline__ float bf16_to_f32_qsa(bf16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v.data));
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_hbar_kernel(
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    std::uint32_t hidden_size,
    float eps,
    std::uint32_t rows,
    bf16_t* out_norm_h) {
    const std::uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const std::uint32_t tid = threadIdx.x;
    const bf16_t* src = token_hidden + static_cast<std::size_t>(r) * hidden_size;
    bf16_t* dst = out_norm_h + static_cast<std::size_t>(r) * hidden_size;
    __shared__ float s_red[256];

    float acc = 0.0f;
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_to_f32_qsa(src[d]);
        acc += v * v;
    }
    s_red[tid] = acc;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(hidden_size) + eps);
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_to_f32_qsa(src[d]) * inv_rms * (1.0f + bf16_to_f32_qsa(input_layernorm[d]));
        dst[d] = bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
    }
}

__global__ __launch_bounds__(128u)
void muse_qsa_prefill_k_blocks_kernel(
    const bf16_t* norm_h,
    const bf16_t* w_k_layer,
    const float* k_ln_layer,
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    std::uint32_t rows,
    std::uint32_t global_layer_idx,
    std::uint32_t max_sequences,
    std::uint32_t max_blocks,
    std::int8_t* k_cache_i8,
    float* k_cache_scale,
    float* k_partial) {
    const std::uint32_t b_idx = blockIdx.x;
    const std::uint32_t r0 = b_idx * kMuseQsaCompressRatio;
    if (r0 >= rows) return;
    const std::uint32_t d = threadIdx.x;
    if (d >= kMuseQsaHeadDim) return;

    const std::uint32_t slot = row_slots[r0];
    const std::uint32_t pos0 = row_positions[r0];
    if (slot >= max_sequences) return;

    bool full_aligned_block =
        ((pos0 & 3u) == 0u) && (r0 + 3u < rows) &&
        (row_slots[r0 + 1u] == slot) && (row_slots[r0 + 2u] == slot) && (row_slots[r0 + 3u] == slot) &&
        (row_positions[r0 + 1u] == pos0 + 1u) && (row_positions[r0 + 2u] == pos0 + 2u) &&
        (row_positions[r0 + 3u] == pos0 + 3u);

    const bf16_t* wk_row = w_k_layer + static_cast<std::size_t>(d) * kMuseQsaHiddenSize;
    __shared__ float s_val[128];
    __shared__ float s_red[128];

    if (full_aligned_block) {
        const std::uint32_t blk = pos0 >> 2u;
        if (blk >= max_blocks) return;
        const bf16_t* h0 = norm_h + static_cast<std::size_t>(r0 + 0u) * kMuseQsaHiddenSize;
        const bf16_t* h1 = norm_h + static_cast<std::size_t>(r0 + 1u) * kMuseQsaHiddenSize;
        const bf16_t* h2 = norm_h + static_cast<std::size_t>(r0 + 2u) * kMuseQsaHiddenSize;
        const bf16_t* h3 = norm_h + static_cast<std::size_t>(r0 + 3u) * kMuseQsaHiddenSize;
        float dot = 0.0f;
        for (std::uint32_t k = 0u; k < kMuseQsaHiddenSize; ++k) {
            const float hv = 0.25f * (bf16_to_f32_qsa(h0[k]) + bf16_to_f32_qsa(h1[k]) +
                                      bf16_to_f32_qsa(h2[k]) + bf16_to_f32_qsa(h3[k]));
            dot += hv * bf16_to_f32_qsa(wk_row[k]);
        }
        s_val[d] = dot;
        s_red[d] = dot * dot;
        __syncthreads();
        for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
            if (d < off) s_red[d] += s_red[d + off];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_red[0] * (1.0f / 128.0f) + 1e-5f);
        const float kn = s_val[d] * inv_rms * k_ln_layer[d];
        s_val[d] = kn;
        s_red[d] = fabsf(kn);
        __syncthreads();
        for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
            if (d < off) s_red[d] = fmaxf(s_red[d], s_red[d + off]);
            __syncthreads();
        }
        const float sc = fmaxf(s_red[0] / 127.0f, 1e-8f);
        const std::size_t base_blk =
            (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + global_layer_idx) * max_blocks + blk;
        if (d == 0u) k_cache_scale[base_blk] = sc;
        k_cache_i8[base_blk * kMuseQsaHeadDim + d] = static_cast<std::int8_t>(static_cast<int>(
            rintf(fmaxf(-127.0f, fminf(127.0f, s_val[d] / sc)))));
        return;
    }

    const std::uint32_t r_end = min(rows, r0 + kMuseQsaCompressRatio);
    for (std::uint32_t r = r0; r < r_end; ++r) {
        const std::uint32_t sl = row_slots[r];
        const std::uint32_t pos = row_positions[r];
        if (sl >= max_sequences) continue;
        const bf16_t* hr = norm_h + static_cast<std::size_t>(r) * kMuseQsaHiddenSize;
        float dot = 0.0f;
        for (std::uint32_t k = 0u; k < kMuseQsaHiddenSize; ++k) {
            dot += bf16_to_f32_qsa(hr[k]) * bf16_to_f32_qsa(wk_row[k]);
        }
        float* part = k_partial +
            (static_cast<std::size_t>(sl) * kMuseQsaGlobalLayers + global_layer_idx) * kMuseQsaHeadDim;
        const std::uint32_t sub = pos & 3u;
        const float acc = (sub == 0u) ? dot : (part[d] + dot);
        part[d] = acc;
        if (sub == 3u) {
            const std::uint32_t blk = pos >> 2u;
            if (blk < max_blocks) {
                const float avg = acc * 0.25f;
                s_val[d] = avg;
                s_red[d] = avg * avg;
                __syncthreads();
                for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
                    if (d < off) s_red[d] += s_red[d + off];
                    __syncthreads();
                }
                const float inv_rms = rsqrtf(s_red[0] * (1.0f / 128.0f) + 1e-5f);
                const float kn = s_val[d] * inv_rms * k_ln_layer[d];
                s_val[d] = kn;
                s_red[d] = fabsf(kn);
                __syncthreads();
                for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
                    if (d < off) s_red[d] = fmaxf(s_red[d], s_red[d + off]);
                    __syncthreads();
                }
                const float sc = fmaxf(s_red[0] / 127.0f, 1e-8f);
                const std::size_t base_blk =
                    (static_cast<std::size_t>(sl) * kMuseQsaGlobalLayers + global_layer_idx) * max_blocks + blk;
                if (d == 0u) k_cache_scale[base_blk] = sc;
                k_cache_i8[base_blk * kMuseQsaHeadDim + d] = static_cast<std::int8_t>(static_cast<int>(
                    rintf(fmaxf(-127.0f, fminf(127.0f, s_val[d] / sc)))));
                __syncthreads();
            }
        }
    }
}

}

MuseQsaSidecarRuntime::~MuseQsaSidecarRuntime() {
    (void)shutdown();
}

void MuseQsaSidecarRuntime::update_flags_locked() {
    const bool loaded = !host_w_q_.empty() && !host_w_k_.empty();
    loaded_flag_.store(loaded, std::memory_order_release);
    active_flag_.store(loaded && cfg_.enabled, std::memory_order_release);
}

Status MuseQsaSidecarRuntime::load_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("qsa_sidecar: cannot open .sfqsa file", __FILE__, __LINE__);
    }
    SfqsaHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "SFQSA001", 8u) != 0 || hdr.version != 1u ||
        hdr.num_global_layers != kMuseQsaGlobalLayers ||
        hdr.hidden_size != kMuseQsaHiddenSize ||
        hdr.q_heads != kMuseQsaQHeads ||
        hdr.k_heads != 1u ||
        hdr.head_dim != kMuseQsaHeadDim ||
        hdr.compress_ratio != kMuseQsaCompressRatio) {
        return Status::invalid_argument("qsa_sidecar: invalid .sfqsa header", __FILE__, __LINE__);
    }

    const std::size_t wq_layer = static_cast<std::size_t>(kMuseQsaQHeads) * kMuseQsaHeadDim * kMuseQsaHiddenSize;
    const std::size_t wk_layer = static_cast<std::size_t>(kMuseQsaHeadDim) * kMuseQsaHiddenSize;

    std::vector<bf16_t> wq(kMuseQsaGlobalLayers * wq_layer);
    std::vector<bf16_t> wk(kMuseQsaGlobalLayers * wk_layer);
    std::vector<float> qln(kMuseQsaGlobalLayers * kMuseQsaHeadDim);
    std::vector<float> kln(kMuseQsaGlobalLayers * kMuseQsaHeadDim);
    std::vector<float> hsc(kMuseQsaGlobalLayers * kMuseQsaQHeads);
    std::vector<float> hbi(kMuseQsaGlobalLayers * kMuseQsaQHeads);

    for (std::uint32_t g = 0u; g < kMuseQsaGlobalLayers; ++g) {
        ifs.read(reinterpret_cast<char*>(wq.data() + g * wq_layer), static_cast<std::streamsize>(wq_layer * sizeof(bf16_t)));
        ifs.read(reinterpret_cast<char*>(wk.data() + g * wk_layer), static_cast<std::streamsize>(wk_layer * sizeof(bf16_t)));
        ifs.read(reinterpret_cast<char*>(qln.data() + g * kMuseQsaHeadDim), static_cast<std::streamsize>(kMuseQsaHeadDim * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(kln.data() + g * kMuseQsaHeadDim), static_cast<std::streamsize>(kMuseQsaHeadDim * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(hsc.data() + g * kMuseQsaQHeads), static_cast<std::streamsize>(kMuseQsaQHeads * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(hbi.data() + g * kMuseQsaQHeads), static_cast<std::streamsize>(kMuseQsaQHeads * sizeof(float)));
        if (!ifs) {
            return Status::invalid_argument("qsa_sidecar: truncated .sfqsa body", __FILE__, __LINE__);
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    host_w_q_ = std::move(wq);
    host_w_k_ = std::move(wk);
    host_q_ln_ = std::move(qln);
    host_k_ln_ = std::move(kln);
    host_head_scale_ = std::move(hsc);
    host_head_bias_ = std::move(hbi);
    loaded_path_ = path;
    cfg_.sink_blocks = hdr.sink_blocks;
    cfg_.local_blocks = hdr.local_blocks;
    cfg_.budget_blocks = hdr.budget_blocks;
    if (device_id_ >= 0) {
        auto dev_guard = gpu::ScopedDevice::create(device_id_);
        if (dev_guard.ok() && d_w_q_ != nullptr) {
            (void)hipMemcpy(d_w_q_, host_w_q_.data(), host_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_w_k_, host_w_k_.data(), host_w_k_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_q_ln_, host_q_ln_.data(), host_q_ln_.size() * sizeof(float), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_k_ln_, host_k_ln_.data(), host_k_ln_.size() * sizeof(float), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_head_scale_, host_head_scale_.data(), host_head_scale_.size() * sizeof(float), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_head_bias_, host_head_bias_.data(), host_head_bias_.size() * sizeof(float), hipMemcpyHostToDevice);
        }
    }
    update_flags_locked();
    return Status::make_ok();
}

void MuseQsaSidecarRuntime::set_config(const MuseQsaConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    cfg_.sink_blocks = std::max(1u, std::min(cfg_.sink_blocks, 64u));
    cfg_.local_blocks = std::max(16u, std::min(cfg_.local_blocks, 512u));
    cfg_.budget_blocks = std::max(32u, std::min(cfg_.budget_blocks, 2048u));
    cfg_.fallback_mass_th = std::max(0.0f, std::min(cfg_.fallback_mass_th, 1.0f));
    update_flags_locked();
}

MuseQsaConfig MuseQsaSidecarRuntime::config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_;
}

Status MuseQsaSidecarRuntime::ensure_device_ready(
    int device_id, std::uint32_t max_sequences, std::uint32_t max_seq_len) {
    std::lock_guard<std::mutex> lk(mu_);
    if (host_w_q_.empty()) {
        return Status::invalid_state("qsa_sidecar: weights not loaded", __FILE__, __LINE__);
    }
    const std::uint32_t req_blocks = std::min(
        kMuseQsaMaxScoreBlocks,
        std::max<std::uint32_t>(1024u, (max_seq_len + kMuseQsaCompressRatio - 1u) / kMuseQsaCompressRatio));
    const std::uint32_t req_seq = std::max<std::uint32_t>(1u, max_sequences);
    if (device_id_ == device_id && d_w_q_ != nullptr &&
        alloc_max_seq_ >= req_seq && alloc_max_blocks_ >= req_blocks) {
        return Status::make_ok();
    }

    const int prev_dev = device_id_;
    auto free_all = [&]() {
        if (prev_dev >= 0) {
            auto g = gpu::ScopedDevice::create(prev_dev);
            (void)g;
            if (d_w_q_) { (void)hipFree(d_w_q_); d_w_q_ = nullptr; }
            if (d_w_k_) { (void)hipFree(d_w_k_); d_w_k_ = nullptr; }
            if (d_q_ln_) { (void)hipFree(d_q_ln_); d_q_ln_ = nullptr; }
            if (d_k_ln_) { (void)hipFree(d_k_ln_); d_k_ln_ = nullptr; }
            if (d_head_scale_) { (void)hipFree(d_head_scale_); d_head_scale_ = nullptr; }
            if (d_head_bias_) { (void)hipFree(d_head_bias_); d_head_bias_ = nullptr; }
            if (d_k_cache_i8_) { (void)hipFree(d_k_cache_i8_); d_k_cache_i8_ = nullptr; }
            if (d_k_cache_scale_) { (void)hipFree(d_k_cache_scale_); d_k_cache_scale_ = nullptr; }
            if (d_k_partial_) { (void)hipFree(d_k_partial_); d_k_partial_ = nullptr; }
            if (d_q_scratch_) { (void)hipFree(d_q_scratch_); d_q_scratch_ = nullptr; }
            if (d_score_scratch_) { (void)hipFree(d_score_scratch_); d_score_scratch_ = nullptr; }
            if (d_cta_sum_scratch_) { (void)hipFree(d_cta_sum_scratch_); d_cta_sum_scratch_ = nullptr; }
            if (d_sel_pages_) { (void)hipFree(d_sel_pages_); d_sel_pages_ = nullptr; }
            if (d_sel_page_counts_) { (void)hipFree(d_sel_page_counts_); d_sel_page_counts_ = nullptr; }
            if (d_fallback_flags_) { (void)hipFree(d_fallback_flags_); d_fallback_flags_ = nullptr; }
            if (d_stats_) { (void)hipFree(d_stats_); d_stats_ = nullptr; }
            if (d_prefill_norm_) { (void)hipFree(d_prefill_norm_); d_prefill_norm_ = nullptr; }
        }
        device_id_ = -1;
        alloc_max_seq_ = 0u;
        alloc_max_blocks_ = 0u;
        alloc_prefill_rows_ = 0u;
    };
    free_all();

    auto dev_guard = gpu::ScopedDevice::create(device_id);
    if (!dev_guard.ok()) return dev_guard.status();
    auto alloc_ok = [&](void** ptr, std::size_t bytes) -> bool {
        return hipMalloc(ptr, bytes) == hipSuccess;
    };
    const std::size_t k_blocks_total = static_cast<std::size_t>(req_seq) * kMuseQsaGlobalLayers * req_blocks;
    const bool ok =
        alloc_ok(reinterpret_cast<void**>(&d_w_q_), host_w_q_.size() * sizeof(bf16_t)) &&
        alloc_ok(reinterpret_cast<void**>(&d_w_k_), host_w_k_.size() * sizeof(bf16_t)) &&
        alloc_ok(reinterpret_cast<void**>(&d_q_ln_), host_q_ln_.size() * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_k_ln_), host_k_ln_.size() * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_head_scale_), host_head_scale_.size() * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_head_bias_), host_head_bias_.size() * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_k_cache_i8_), k_blocks_total * kMuseQsaHeadDim) &&
        alloc_ok(reinterpret_cast<void**>(&d_k_cache_scale_), k_blocks_total * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_k_partial_), static_cast<std::size_t>(req_seq) * kMuseQsaGlobalLayers * kMuseQsaHeadDim * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_q_scratch_), static_cast<std::size_t>(kMuseQsaQHeads + 1u) * kMuseQsaHeadDim * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_score_scratch_), static_cast<std::size_t>(req_blocks) * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_cta_sum_scratch_), static_cast<std::size_t>(kMuseQsaMaxCtas * 2u) * sizeof(float)) &&
        alloc_ok(reinterpret_cast<void**>(&d_sel_pages_), static_cast<std::size_t>(kMuseQsaGlobalLayers) * kMuseQsaMaxSelPages * sizeof(std::uint32_t)) &&
        alloc_ok(reinterpret_cast<void**>(&d_sel_page_counts_), kMuseQsaGlobalLayers * sizeof(std::uint32_t)) &&
        alloc_ok(reinterpret_cast<void**>(&d_fallback_flags_), kMuseQsaGlobalLayers * sizeof(std::uint32_t)) &&
        alloc_ok(reinterpret_cast<void**>(&d_stats_), 4u * sizeof(std::uint64_t)) &&
        alloc_ok(reinterpret_cast<void**>(&d_prefill_norm_), static_cast<std::size_t>(4096u) * kMuseQsaHiddenSize * sizeof(bf16_t));

    if (!ok) {
        device_id_ = device_id;
        free_all();
        return Status::hip_error("qsa_sidecar: device alloc failed", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }

    const bool cp_ok =
        hipMemcpy(d_w_q_, host_w_q_.data(), host_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_w_k_, host_w_k_.data(), host_w_k_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_q_ln_, host_q_ln_.data(), host_q_ln_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_k_ln_, host_k_ln_.data(), host_k_ln_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_head_scale_, host_head_scale_.data(), host_head_scale_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_head_bias_, host_head_bias_.data(), host_head_bias_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemset(d_k_partial_, 0, static_cast<std::size_t>(req_seq) * kMuseQsaGlobalLayers * kMuseQsaHeadDim * sizeof(float)) == hipSuccess &&
        hipMemset(d_sel_page_counts_, 0, kMuseQsaGlobalLayers * sizeof(std::uint32_t)) == hipSuccess &&
        hipMemset(d_fallback_flags_, 0, kMuseQsaGlobalLayers * sizeof(std::uint32_t)) == hipSuccess &&
        hipMemset(d_stats_, 0, 4u * sizeof(std::uint64_t)) == hipSuccess;

    if (!cp_ok) {
        device_id_ = device_id;
        free_all();
        return Status::hip_error("qsa_sidecar: device upload failed", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }

    device_id_ = device_id;
    alloc_max_seq_ = req_seq;
    alloc_max_blocks_ = req_blocks;
    alloc_prefill_rows_ = 4096u;
    return Status::make_ok();
}

MuseQsaDeviceView MuseQsaSidecarRuntime::device_view() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    MuseQsaDeviceView v{};
    if (!active_flag_.load(std::memory_order_acquire) || d_w_q_ == nullptr) return v;
    v.w_q = d_w_q_;
    v.w_k = d_w_k_;
    v.q_ln = d_q_ln_;
    v.k_ln = d_k_ln_;
    v.head_scale = d_head_scale_;
    v.head_bias = d_head_bias_;
    v.k_cache_i8 = d_k_cache_i8_;
    v.k_cache_scale = d_k_cache_scale_;
    v.k_partial = d_k_partial_;
    v.q_scratch = d_q_scratch_;
    v.score_scratch = d_score_scratch_;
    v.cta_sum_scratch = d_cta_sum_scratch_;
    v.sel_pages = d_sel_pages_;
    v.sel_page_counts = d_sel_page_counts_;
    v.fallback_flags = d_fallback_flags_;
    v.stats = d_stats_;
    v.max_sequences = alloc_max_seq_;
    v.max_blocks = alloc_max_blocks_;
    v.sink_blocks = cfg_.sink_blocks;
    v.local_blocks = cfg_.local_blocks;
    v.budget_blocks = cfg_.budget_blocks;
    v.min_sparse_tokens = cfg_.min_sparse_tokens;
    v.fallback_mass_th = cfg_.fallback_mass_th;
    v.force_full_ga = cfg_.force_full_ga ? 1u : 0u;
    return v;
}

Status MuseQsaSidecarRuntime::reset_sequence(std::uint32_t slot, hipStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (d_k_partial_ == nullptr || slot >= alloc_max_seq_) return Status::make_ok();
    const std::size_t off = static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers * kMuseQsaHeadDim;
    const hipError_t err = hipMemsetAsync(
        d_k_partial_ + off, 0, kMuseQsaGlobalLayers * kMuseQsaHeadDim * sizeof(float), stream);
    if (err != hipSuccess) {
        return Status::hip_error("qsa_sidecar reset_sequence", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status MuseQsaSidecarRuntime::reset_stats(hipStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (d_stats_ == nullptr) return Status::make_ok();
    const hipError_t err = hipMemsetAsync(d_stats_, 0, 4u * sizeof(std::uint64_t), stream);
    if (err != hipSuccess) {
        return Status::hip_error("qsa_sidecar reset_stats", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<MuseQsaStats> MuseQsaSidecarRuntime::read_stats(hipStream_t stream) const {
    std::lock_guard<std::mutex> lk(mu_);
    MuseQsaStats out{};
    if (d_stats_ == nullptr) return out;
    std::uint64_t h[4]{};
    hipError_t err = hipMemcpyAsync(h, d_stats_, sizeof(h), hipMemcpyDeviceToHost, stream);
    if (err == hipSuccess) err = hipStreamSynchronize(stream);
    if (err != hipSuccess) {
        return Status::hip_error("qsa_sidecar read_stats", hipGetErrorString(err), __FILE__, __LINE__);
    }
    out.layer_evals = h[0];
    out.sparse_hits = h[1];
    out.ga_rollbacks = h[2];
    out.selected_pages_sum = h[3];
    return out;
}

Status MuseQsaSidecarRuntime::update_prefill_k_cache(
    std::uint32_t global_layer_idx,
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    float rms_norm_eps,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!fast_active() || global_layer_idx >= kMuseQsaGlobalLayers || ctx.actual_rows == 0u) {
        return Status::make_ok();
    }
    MuseQsaDeviceView v = device_view();
    if (v.w_k == nullptr || ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr) {
        return Status::make_ok();
    }
    const std::uint32_t rows = ctx.actual_rows;
    bf16_t* d_norm = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (rows > alloc_prefill_rows_ || d_prefill_norm_ == nullptr) {
            if (d_prefill_norm_ != nullptr) {
                (void)hipFree(d_prefill_norm_);
                d_prefill_norm_ = nullptr;
                alloc_prefill_rows_ = 0u;
            }
            const std::uint32_t new_cap = std::max(rows, 4096u);
            const hipError_t aerr = hipMalloc(
                &d_prefill_norm_, static_cast<std::size_t>(new_cap) * kMuseQsaHiddenSize * sizeof(bf16_t));
            if (aerr != hipSuccess) {
                return Status::hip_error("qsa_sidecar prefill norm alloc", hipGetErrorString(aerr), __FILE__, __LINE__);
            }
            alloc_prefill_rows_ = new_cap;
        }
        d_norm = d_prefill_norm_;
    }
    muse_qsa_prefill_hbar_kernel<<<dim3(rows), dim3(256u), 0u, stream>>>(
        token_hidden, input_layernorm, kMuseQsaHiddenSize, rms_norm_eps, rows, d_norm);
    const std::uint32_t nblk = (rows + kMuseQsaCompressRatio - 1u) / kMuseQsaCompressRatio;
    const std::size_t wk_off = static_cast<std::size_t>(global_layer_idx) * kMuseQsaHeadDim * kMuseQsaHiddenSize;
    muse_qsa_prefill_k_blocks_kernel<<<dim3(nblk), dim3(128u), 0u, stream>>>(
        d_norm, v.w_k + wk_off, v.k_ln + global_layer_idx * kMuseQsaHeadDim,
        ctx.row_sequence_slots, ctx.row_positions, rows, global_layer_idx,
        v.max_sequences, v.max_blocks, v.k_cache_i8, v.k_cache_scale, v.k_partial);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("qsa_sidecar prefill k_cache", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status MuseQsaSidecarRuntime::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    hipError_t first_err = hipSuccess;
    auto free_ptr = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t e = hipFree(p);
            if (first_err == hipSuccess && e != hipSuccess) first_err = e;
            p = nullptr;
        }
    };
    if (device_id_ >= 0) {
        auto g = gpu::ScopedDevice::create(device_id_);
        (void)g;
        free_ptr(d_w_q_);
        free_ptr(d_w_k_);
        free_ptr(d_q_ln_);
        free_ptr(d_k_ln_);
        free_ptr(d_head_scale_);
        free_ptr(d_head_bias_);
        free_ptr(d_k_cache_i8_);
        free_ptr(d_k_cache_scale_);
        free_ptr(d_k_partial_);
        free_ptr(d_q_scratch_);
        free_ptr(d_score_scratch_);
        free_ptr(d_cta_sum_scratch_);
        free_ptr(d_sel_pages_);
        free_ptr(d_sel_page_counts_);
        free_ptr(d_fallback_flags_);
        free_ptr(d_stats_);
        free_ptr(d_prefill_norm_);
    }
    device_id_ = -1;
    alloc_max_seq_ = 0u;
    alloc_max_blocks_ = 0u;
    alloc_prefill_rows_ = 0u;
    active_flag_.store(false, std::memory_order_release);
    if (first_err != hipSuccess) {
        return Status::hip_error("qsa_sidecar shutdown", hipGetErrorString(first_err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

MuseQsaSidecarRuntime& global_muse_qsa_sidecar() {
    static MuseQsaSidecarRuntime instance;
    return instance;
}

}
