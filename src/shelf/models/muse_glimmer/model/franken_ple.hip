#include <shelf/models/muse_glimmer/franken_ple.h>

#include <shelf/core/gpu/scoped_device.h>

#include <hip/hip_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace shelf::muse_glimmer {
namespace {

struct SfmpHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t ple_dim;
    std::uint32_t num_heads;
    std::uint32_t gate_dim;
    std::uint32_t conv_width;
    std::uint64_t num_slots;
    std::uint64_t table_offset;
    std::uint32_t inject_layer;
    float default_alpha;
    float gate_scale;
    float gate_bias;
};
static_assert(sizeof(SfmpHeader) == 64u);

__host__ __device__ __forceinline__ float bf16_to_f32_ple(bf16_t v) noexcept {
    std::uint32_t u = static_cast<std::uint32_t>(v.data) << 16u;
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

__host__ __device__ __forceinline__ bf16_t f32_to_bf16_ple(float f) noexcept {
    std::uint32_t u = 0u;
#ifdef __HIP_DEVICE_COMPILE__
    u = __float_as_uint(f);
#else
    std::memcpy(&u, &f, sizeof(float));
#endif
    const std::uint32_t rb = 0x7FFFu + ((u >> 16u) & 1u);
    return bf16_t{static_cast<std::uint16_t>((u + rb) >> 16u)};
}

__global__ __launch_bounds__(256u)
void muse_shallow_ple_direct_kernel(
    bf16_t* hidden,
    const bf16_t* e_conv,
    const bf16_t* w_val,
    const bf16_t* w_key,
    const bf16_t* w_q,
    std::uint32_t ple_dim,
    std::uint32_t gate_dim,
    float alpha,
    float gate_scale,
    float gate_bias) {
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    if (ple_dim == 0u || ple_dim > kShallowPleMaxDim || gate_dim > kShallowPleMaxGateDim) return;
    bf16_t* h_row = hidden + static_cast<std::size_t>(m) * kFrankenHiddenDim;
    const bf16_t* e_row = e_conv + static_cast<std::size_t>(m) * ple_dim;

    __shared__ float s_e[kShallowPleMaxDim];
    __shared__ float s_q[kShallowPleMaxGateDim];
    __shared__ float s_k[kShallowPleMaxGateDim];
    __shared__ float s_red[256];
    __shared__ float s_rms_h;
    __shared__ float s_gate;
    __shared__ float s_eff;

    for (std::uint32_t j = tid; j < ple_dim; j += 256u) {
        s_e[j] = bf16_to_f32_ple(e_row[j]);
    }
    float h_ss = 0.0f;
    for (std::uint32_t i = tid; i < kFrankenHiddenDim; i += 256u) {
        const float hv = bf16_to_f32_ple(h_row[i]);
        h_ss += hv * hv;
    }
    s_red[tid] = h_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        s_rms_h = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
    }
    __syncthreads();

    if (gate_dim > 0u && w_q != nullptr && w_key != nullptr) {
        const float inv_h = 1.0f / s_rms_h;
        if (tid < gate_dim) {
            const bf16_t* qrow = w_q + static_cast<std::size_t>(tid) * kFrankenHiddenDim;
            float qacc = 0.0f;
            for (std::uint32_t i = 0u; i < kFrankenHiddenDim; ++i) {
                qacc += (bf16_to_f32_ple(h_row[i]) * inv_h) * bf16_to_f32_ple(qrow[i]);
            }
            s_q[tid] = qacc;
        }
        if (tid >= 128u && tid < 128u + gate_dim) {
            const std::uint32_t g = tid - 128u;
            const bf16_t* krow = w_key + static_cast<std::size_t>(g) * ple_dim;
            float kacc = 0.0f;
            for (std::uint32_t j = 0u; j < ple_dim; ++j) {
                kacc += s_e[j] * bf16_to_f32_ple(krow[j]);
            }
            s_k[g] = kacc;
        }
        __syncthreads();
        if (tid == 0u) {
            float qn = 0.0f;
            float kn = 0.0f;
            float dot = 0.0f;
            for (std::uint32_t g = 0u; g < gate_dim; ++g) {
                qn += s_q[g] * s_q[g];
                kn += s_k[g] * s_k[g];
                dot += s_q[g] * s_k[g];
            }
            const float cos_s = dot * rsqrtf(qn + 1e-8f) * rsqrtf(kn + 1e-8f);
            const float logit = fmaxf(-20.0f, fminf(20.0f, cos_s * gate_scale + gate_bias));
            s_gate = 1.0f / (1.0f + expf(-logit));
        }
    } else if (tid == 0u) {
        s_gate = 1.0f;
    }
    __syncthreads();

    float d_ss = 0.0f;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_val + static_cast<std::size_t>(o) * ple_dim;
        float acc = 0.0f;
        for (std::uint32_t j = 0u; j < ple_dim; j += 4u) {
            acc += bf16_to_f32_ple(wrow[j + 0u]) * s_e[j + 0u];
            acc += bf16_to_f32_ple(wrow[j + 1u]) * s_e[j + 1u];
            acc += bf16_to_f32_ple(wrow[j + 2u]) * s_e[j + 2u];
            acc += bf16_to_f32_ple(wrow[j + 3u]) * s_e[j + 3u];
        }
        d_ss += acc * acc;
    }
    s_red[tid] = d_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        const float rms_d = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
        s_eff = alpha * s_gate * (s_rms_h / fmaxf(rms_d, 1e-6f));
    }
    __syncthreads();

    const float eff = s_eff;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_val + static_cast<std::size_t>(o) * ple_dim;
        float acc = 0.0f;
        for (std::uint32_t j = 0u; j < ple_dim; j += 4u) {
            acc += bf16_to_f32_ple(wrow[j + 0u]) * s_e[j + 0u];
            acc += bf16_to_f32_ple(wrow[j + 1u]) * s_e[j + 1u];
            acc += bf16_to_f32_ple(wrow[j + 2u]) * s_e[j + 2u];
            acc += bf16_to_f32_ple(wrow[j + 3u]) * s_e[j + 3u];
        }
        const float out = bf16_to_f32_ple(h_row[o]) + eff * acc;
        h_row[o] = f32_to_bf16_ple(out);
    }
}

}

FrankenPleRuntime::~FrankenPleRuntime() {
    (void)shutdown();
}

std::uint64_t FrankenPleRuntime::splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

std::uint64_t FrankenPleRuntime::hash_muse_ngram(const std::int32_t* toks, std::uint32_t n) noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL ^ (static_cast<std::uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
    for (std::uint32_t i = 0u; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[i]));
        h = splitmix64(h);
    }
    return h == 0u ? 1u : h;
}

bool FrankenPleRuntime::shallow_loaded_locked() const noexcept {
    return shallow_table_bytes_ != nullptr && shallow_num_slots_ > 0u &&
           shallow_ple_dim_ > 0u && !host_shallow_w_val_.empty();
}

void FrankenPleRuntime::close_shallow_mmap_locked() noexcept {
    if (shallow_mmap_ptr_ != nullptr && shallow_mmap_size_ > 0u) {
        (void)::munmap(shallow_mmap_ptr_, shallow_mmap_size_);
    }
    shallow_mmap_ptr_ = nullptr;
    shallow_mmap_size_ = 0u;
    shallow_table_bytes_ = nullptr;
}

void FrankenPleRuntime::update_active_locked() {
    const float sh_alpha = (cfg_.shallow_ple_alpha > 0.0f) ? cfg_.shallow_ple_alpha : shallow_default_alpha_;
    const bool sh_ok = (cfg_.shallow_ple_enabled && sh_alpha != 0.0f && shallow_loaded_locked());
    shallow_active_flag_.store(sh_ok, std::memory_order_release);
}

void FrankenPleRuntime::free_shallow_device_locked(ShallowDeviceState& ds, hipError_t& first) noexcept {
    auto fp = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t e = hipFree(p);
            if (first == hipSuccess && e != hipSuccess) first = e;
            p = nullptr;
        }
    };
    fp(ds.d_shallow_w_val);
    fp(ds.d_shallow_w_key);
    fp(ds.d_shallow_w_q);
    fp(ds.d_shallow_e_conv);
    fp(ds.d_mip1_pool);
    auto fph = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t e = hipHostFree(p);
            if (first == hipSuccess && e != hipSuccess) first = e;
            p = nullptr;
        }
    };
    fph(ds.h_shallow_e_conv_pinned);
    fph(ds.h_mcu_toks_pinned);
    fph(ds.h_mcu_pos_pinned);
    ds.d_shallow_w_val_elems = 0u;
    ds.d_shallow_w_key_elems = 0u;
    ds.d_shallow_w_q_elems = 0u;
    ds.d_shallow_e_conv_elems = 0u;
    ds.h_shallow_e_conv_pinned_elems = 0u;
    ds.h_mcu_toks_pinned_cap = 0u;
    ds.d_mip1_pool_bytes = 0u;
    ds.mip1_tags.clear();
}

Status FrankenPleRuntime::ensure_shallow_device(int device_id, std::uint32_t max_batch_rows) {
    std::lock_guard<std::mutex> lk(mu_);
    return ensure_shallow_device_locked(device_id, max_batch_rows);
}

Status FrankenPleRuntime::ensure_shallow_device_locked(int device_id, std::uint32_t min_rows) {
    if (!shallow_loaded_locked()) return Status::make_ok();
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::invalid_argument("franken_ple: invalid device_id", __FILE__, __LINE__);
    }
    auto& ds = devs_[static_cast<std::size_t>(device_id)];
    const std::uint32_t need_rows = std::max<std::uint32_t>(min_rows, kMaxVerifyRows);
    const std::size_t need_e = static_cast<std::size_t>(need_rows) * shallow_ple_dim_;
    const bool w_ok =
        ds.d_shallow_w_val != nullptr && ds.d_shallow_w_val_elems == host_shallow_w_val_.size() &&
        (host_shallow_w_key_.empty() || (ds.d_shallow_w_key != nullptr && ds.d_shallow_w_key_elems == host_shallow_w_key_.size())) &&
        (host_shallow_w_q_.empty() || (ds.d_shallow_w_q != nullptr && ds.d_shallow_w_q_elems == host_shallow_w_q_.size())) &&
        ds.d_mip1_pool != nullptr &&
        ds.h_mcu_pos_pinned != nullptr;
    const bool e_ok =
        (ds.d_shallow_e_conv != nullptr && ds.d_shallow_e_conv_elems >= need_e) &&
        (ds.h_shallow_e_conv_pinned != nullptr && ds.h_shallow_e_conv_pinned_elems >= need_e) &&
        (ds.h_mcu_toks_pinned != nullptr && ds.h_mcu_toks_pinned_cap >= need_rows);
    if (w_ok && e_ok) return Status::make_ok();

    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return dg.status();
    if (!w_ok) {
        if (ds.d_shallow_w_val != nullptr || ds.d_shallow_e_conv != nullptr || ds.d_mip1_pool != nullptr) {
            (void)hipDeviceSynchronize();
        }
        hipError_t fe = hipSuccess;
        free_shallow_device_locked(ds, fe);
    } else if (!e_ok) {
        if (ds.d_shallow_e_conv != nullptr || ds.h_shallow_e_conv_pinned != nullptr || ds.h_mcu_toks_pinned != nullptr) {
            (void)hipDeviceSynchronize();
        }
        if (ds.d_shallow_e_conv != nullptr) {
            (void)hipFree(ds.d_shallow_e_conv);
            ds.d_shallow_e_conv = nullptr;
            ds.d_shallow_e_conv_elems = 0u;
        }
        if (ds.h_shallow_e_conv_pinned != nullptr) {
            (void)hipHostFree(ds.h_shallow_e_conv_pinned);
            ds.h_shallow_e_conv_pinned = nullptr;
            ds.h_shallow_e_conv_pinned_elems = 0u;
        }
        if (ds.h_mcu_toks_pinned != nullptr) {
            (void)hipHostFree(ds.h_mcu_toks_pinned);
            ds.h_mcu_toks_pinned = nullptr;
            ds.h_mcu_toks_pinned_cap = 0u;
        }
    }

    const std::size_t pool_bytes = static_cast<std::size_t>(kMip1PoolSlots) * shallow_slot_stride_;
    bool ok = true;
    if (ds.d_shallow_w_val == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_w_val, host_shallow_w_val_.size() * sizeof(bf16_t)) == hipSuccess) &&
             (hipMemcpy(ds.d_shallow_w_val, host_shallow_w_val_.data(),
                        host_shallow_w_val_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
        if (ok) ds.d_shallow_w_val_elems = host_shallow_w_val_.size();
    }
    if (ok && !host_shallow_w_key_.empty() && ds.d_shallow_w_key == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_w_key, host_shallow_w_key_.size() * sizeof(bf16_t)) == hipSuccess) &&
             (hipMemcpy(ds.d_shallow_w_key, host_shallow_w_key_.data(),
                        host_shallow_w_key_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
        if (ok) ds.d_shallow_w_key_elems = host_shallow_w_key_.size();
    }
    if (ok && !host_shallow_w_q_.empty() && ds.d_shallow_w_q == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_w_q, host_shallow_w_q_.size() * sizeof(bf16_t)) == hipSuccess) &&
             (hipMemcpy(ds.d_shallow_w_q, host_shallow_w_q_.data(),
                        host_shallow_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
        if (ok) ds.d_shallow_w_q_elems = host_shallow_w_q_.size();
    }
    if (ok && ds.d_mip1_pool == nullptr) {
        ok = ok && (hipMalloc(&ds.d_mip1_pool, pool_bytes) == hipSuccess) &&
             (hipMemset(ds.d_mip1_pool, 0, pool_bytes) == hipSuccess);
        if (ok) {
            ds.d_mip1_pool_bytes = pool_bytes;
            ds.mip1_tags.assign(kMip1PoolSlots, UINT64_MAX);
        }
    }
    if (ok && ds.d_shallow_e_conv == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_e_conv, need_e * sizeof(bf16_t)) == hipSuccess);
        if (ok) ds.d_shallow_e_conv_elems = need_e;
    }
    if (ok && ds.h_shallow_e_conv_pinned == nullptr) {
        ok = ok && (hipHostMalloc(reinterpret_cast<void**>(&ds.h_shallow_e_conv_pinned),
                                  need_e * sizeof(bf16_t), hipHostMallocDefault) == hipSuccess);
        if (ok) ds.h_shallow_e_conv_pinned_elems = need_e;
    }
    if (ok && ds.h_mcu_toks_pinned == nullptr) {
        ok = ok && (hipHostMalloc(reinterpret_cast<void**>(&ds.h_mcu_toks_pinned),
                                  static_cast<std::size_t>(need_rows) * sizeof(std::int32_t), hipHostMallocDefault) == hipSuccess);
        if (ok) ds.h_mcu_toks_pinned_cap = need_rows;
    }
    if (ok && ds.h_mcu_pos_pinned == nullptr) {
        ok = ok && (hipHostMalloc(reinterpret_cast<void**>(&ds.h_mcu_pos_pinned),
                                  sizeof(std::uint32_t), hipHostMallocDefault) == hipSuccess);
    }
    if (!ok) {
        hipError_t fe = hipSuccess;
        free_shallow_device_locked(ds, fe);
        return Status::hip_error("franken_ple: shallow_ple upload failed", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

void FrankenPleRuntime::compute_shallow_e_conv_locked(
    ShallowDeviceState& ds,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos) {
    const std::uint32_t pdim = shallow_ple_dim_;
    const std::uint32_t nheads = shallow_num_heads_;
    const std::uint32_t hdim = shallow_head_dim_;
    const std::uint32_t cw = std::max<std::uint32_t>(1u, std::min<std::uint32_t>(shallow_conv_width_, kShallowPleMaxConvWidth));
    if (first_pos == 0u) {
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.assign(static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim, 0.0f);
        ds.shallow_seq_len = 0u;
    } else if (first_pos < ds.shallow_seq_len) {
        const std::uint32_t back = ds.shallow_seq_len - first_pos;
        if (back >= ds.shallow_tok_hist.size()) {
            ds.shallow_tok_hist.clear();
        } else {
            ds.shallow_tok_hist.resize(ds.shallow_tok_hist.size() - back);
        }
        ds.shallow_conv_ring.assign(static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim, 0.0f);
        ds.shallow_seq_len = first_pos;
    }
    if (ds.shallow_conv_ring.size() != static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim) {
        ds.shallow_conv_ring.assign(static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim, 0.0f);
    }
    if (ds.mip1_tags.size() != kMip1PoolSlots) {
        ds.mip1_tags.assign(kMip1PoolSlots, UINT64_MAX);
    }
    if (ds.h_shallow_e_conv_pinned == nullptr ||
        ds.h_shallow_e_conv_pinned_elems < static_cast<std::size_t>(rows) * pdim) {
        return;
    }
    std::vector<float> cur_raw(pdim, 0.0f);

    for (std::uint32_t r = 0u; r < rows; ++r) {
        const std::int32_t tok_id = h_toks[r];
        ds.shallow_tok_hist.push_back(tok_id);
        if (ds.shallow_tok_hist.size() > 64u) {
            ds.shallow_tok_hist.erase(ds.shallow_tok_hist.begin(), ds.shallow_tok_hist.end() - 64u);
        }
        const std::size_t hlen = ds.shallow_tok_hist.size();
        for (std::uint32_t hd = 0u; hd < nheads; ++hd) {
            std::uint32_t gram = 1u;
            if (hd >= 2u && hd <= 4u) gram = 2u;
            else if (hd >= 5u) gram = 3u;
            const std::uint32_t eff_g = static_cast<std::uint32_t>(std::min<std::size_t>(gram, hlen));
            const std::uint64_t nh = hash_muse_ngram(&ds.shallow_tok_hist[hlen - eff_g], eff_g);
            const std::uint64_t salt = (static_cast<std::uint64_t>(hd) + 1u) * 0x9E3779B97F4A7C15ULL;
            std::uint64_t slot = splitmix64(nh ^ salt) % shallow_num_slots_;
            if (cfg_.shallow_ple_shuffled) {
                slot = splitmix64(slot ^ cfg_.shallow_ple_shuffle_seed ^ (salt * 3u)) % shallow_num_slots_;
            }
            const std::size_t pool_idx = static_cast<std::size_t>(slot % kMip1PoolSlots);
            if (ds.mip1_tags[pool_idx] == slot) {
                stats_.mip1_hits += 1u;
            } else {
                stats_.mip0_page_faults += 1u;
                ds.mip1_tags[pool_idx] = slot;
            }
            const std::uint8_t* sptr =
                shallow_table_bytes_ + static_cast<std::size_t>(slot) * shallow_slot_stride_;
            float sc = 0.0f;
            std::memcpy(&sc, sptr, sizeof(float));
            const std::uint8_t* q4 = sptr + 4u;
            float* dst_h = cur_raw.data() + static_cast<std::size_t>(hd) * hdim;
            const std::uint32_t pairs = hdim >> 1u;
            for (std::uint32_t pi = 0u; pi < pairs; ++pi) {
                const std::uint8_t b = q4[pi];
                dst_h[pi * 2u + 0u] = shallow_lloyd_lut_[b & 0x0Fu] * sc;
                dst_h[pi * 2u + 1u] = shallow_lloyd_lut_[(b >> 4u) & 0x0Fu] * sc;
            }
        }
        for (std::uint32_t k = cw - 1u; k > 0u; --k) {
            std::memcpy(
                ds.shallow_conv_ring.data() + static_cast<std::size_t>(k) * pdim,
                ds.shallow_conv_ring.data() + static_cast<std::size_t>(k - 1u) * pdim,
                pdim * sizeof(float));
        }
        std::memcpy(ds.shallow_conv_ring.data(), cur_raw.data(), pdim * sizeof(float));
        bf16_t* out_row = ds.h_shallow_e_conv_pinned + static_cast<std::size_t>(r) * pdim;
        for (std::uint32_t j = 0u; j < pdim; ++j) {
            float acc = 0.0f;
            for (std::uint32_t k = 0u; k < cw; ++k) {
                acc += host_shallow_conv_w_[static_cast<std::size_t>(k) * pdim + j] *
                       ds.shallow_conv_ring[static_cast<std::size_t>(k) * pdim + j];
            }
            out_row[j] = f32_to_bf16_ple(acc);
        }
    }
    ds.shallow_seq_len = first_pos + rows;
}

Status FrankenPleRuntime::load_shallow_ple_file(
    const std::string& sfmp_path,
    int device_id,
    std::uint32_t max_batch_rows) {
    const int fd = ::open(sfmp_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::invalid_argument("franken_ple: cannot open .sfmp file", __FILE__, __LINE__);
    }
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(sizeof(SfmpHeader))) {
        ::close(fd);
        return Status::invalid_argument("franken_ple: invalid .sfmp file size", __FILE__, __LINE__);
    }
    const std::size_t file_size = static_cast<std::size_t>(st_buf.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return Status::invalid_argument("franken_ple: mmap failed for SFMP0001", __FILE__, __LINE__);
    }
    (void)::madvise(mapped, file_size, MADV_RANDOM);
    SfmpHeader hdr{};
    std::memcpy(&hdr, mapped, sizeof(hdr));
    if (std::memcmp(hdr.magic, "SFMP0001", 8u) != 0 || hdr.version != 1u ||
        hdr.hidden_size != kFrankenHiddenDim ||
        hdr.ple_dim == 0u || hdr.ple_dim > kShallowPleMaxDim || (hdr.ple_dim % 4u) != 0u ||
        hdr.num_heads == 0u || hdr.num_heads > kShallowPleMaxHeads || (hdr.ple_dim % hdr.num_heads) != 0u ||
        hdr.gate_dim > kShallowPleMaxGateDim ||
        hdr.conv_width == 0u || hdr.conv_width > kShallowPleMaxConvWidth ||
        hdr.inject_layer > 3u || hdr.num_slots == 0u) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: invalid SFMP0001 header", __FILE__, __LINE__);
    }
    const std::uint32_t head_dim = hdr.ple_dim / hdr.num_heads;
    if ((head_dim % 2u) != 0u) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: head_dim must be even", __FILE__, __LINE__);
    }
    const std::uint32_t raw_stride = 4u + (head_dim >> 1u);
    const std::uint32_t slot_stride = (raw_stride + 7u) & ~7u;
    const std::size_t wv_elems = static_cast<std::size_t>(kFrankenHiddenDim) * hdr.ple_dim;
    const std::size_t wk_elems = static_cast<std::size_t>(hdr.gate_dim) * hdr.ple_dim;
    const std::size_t wq_elems = static_cast<std::size_t>(hdr.gate_dim) * kFrankenHiddenDim;
    const std::size_t cw_elems = static_cast<std::size_t>(hdr.conv_width) * hdr.ple_dim;
    const std::size_t meta_bytes =
        sizeof(SfmpHeader) +
        wv_elems * sizeof(bf16_t) +
        wk_elems * sizeof(bf16_t) +
        wq_elems * sizeof(bf16_t) +
        cw_elems * sizeof(float) +
        16u * sizeof(float);
    const std::uint64_t tbl_bytes = hdr.num_slots * static_cast<std::uint64_t>(slot_stride);
    if (hdr.table_offset < meta_bytes ||
        hdr.table_offset > file_size ||
        tbl_bytes > file_size - hdr.table_offset) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: truncated SFMP0001 payload", __FILE__, __LINE__);
    }

    const auto* cur = static_cast<const std::uint8_t*>(mapped) + sizeof(SfmpHeader);
    auto take = [&](auto& vec, std::size_t cnt) {
        vec.resize(cnt);
        const std::size_t nb = cnt * sizeof(vec[0]);
        if (nb > 0u) std::memcpy(vec.data(), cur, nb);
        cur += nb;
    };
    std::vector<bf16_t> wv, wk, wq;
    std::vector<float> cw;
    std::array<float, 16u> lut{};
    take(wv, wv_elems);
    take(wk, wk_elems);
    take(wq, wq_elems);
    take(cw, cw_elems);
    std::memcpy(lut.data(), cur, 16u * sizeof(float));

    std::lock_guard<std::mutex> lk(mu_);
    close_shallow_mmap_locked();
    shallow_mmap_ptr_ = mapped;
    shallow_mmap_size_ = file_size;
    shallow_table_bytes_ = static_cast<const std::uint8_t*>(mapped) + hdr.table_offset;
    shallow_num_slots_ = hdr.num_slots;
    shallow_ple_dim_ = hdr.ple_dim;
    shallow_num_heads_ = hdr.num_heads;
    shallow_head_dim_ = head_dim;
    shallow_gate_dim_ = hdr.gate_dim;
    shallow_conv_width_ = hdr.conv_width;
    shallow_inject_layer_ = hdr.inject_layer;
    shallow_slot_stride_ = slot_stride;
    shallow_default_alpha_ = hdr.default_alpha;
    shallow_gate_scale_ = hdr.gate_scale;
    shallow_gate_bias_ = hdr.gate_bias;
    shallow_lloyd_lut_ = lut;
    host_shallow_w_val_ = std::move(wv);
    host_shallow_w_key_ = std::move(wk);
    host_shallow_w_q_ = std::move(wq);
    host_shallow_conv_w_ = std::move(cw);
    if (cfg_.shallow_ple_alpha == 0.0f) {
        cfg_.shallow_ple_alpha = hdr.default_alpha;
    }

    const std::uint32_t prealloc_rows = std::max<std::uint32_t>(max_batch_rows, kMaxVerifyRows);
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = devs_[d];
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.clear();
        ds.shallow_seq_len = 0u;
        ds.mip1_tags.assign(kMip1PoolSlots, UINT64_MAX);
        if (ds.d_shallow_w_val != nullptr) {
            Status st = ensure_shallow_device_locked(static_cast<int>(d), prealloc_rows);
            if (!st.ok()) return st;
            auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
            if (dg.ok()) {
                (void)hipMemcpy(ds.d_shallow_w_val, host_shallow_w_val_.data(),
                                host_shallow_w_val_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                if (!host_shallow_w_key_.empty() && ds.d_shallow_w_key != nullptr) {
                    (void)hipMemcpy(ds.d_shallow_w_key, host_shallow_w_key_.data(),
                                    host_shallow_w_key_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                }
                if (!host_shallow_w_q_.empty() && ds.d_shallow_w_q != nullptr) {
                    (void)hipMemcpy(ds.d_shallow_w_q, host_shallow_w_q_.data(),
                                    host_shallow_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                }
            }
        }
    }
    if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
        auto& ds = devs_[static_cast<std::size_t>(device_id)];
        if (ds.d_shallow_w_val == nullptr) {
            Status st = ensure_shallow_device_locked(device_id, prealloc_rows);
            if (!st.ok()) return st;
        }
    }
    update_active_locked();
    return Status::make_ok();
}

void FrankenPleRuntime::set_config(const FrankenPleConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    update_active_locked();
}

FrankenPleConfig FrankenPleRuntime::config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_;
}

FrankenPleStats FrankenPleRuntime::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

void FrankenPleRuntime::reset_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    stats_ = FrankenPleStats{};
}

void FrankenPleRuntime::reset_sequence() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& ds : devs_) {
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.clear();
        ds.shallow_seq_len = 0u;
    }
}

bool FrankenPleRuntime::shallow_ple_loaded() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_loaded_locked();
}

std::uint32_t FrankenPleRuntime::shallow_ple_inject_layer() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_inject_layer_;
}

std::uint64_t FrankenPleRuntime::shallow_ple_num_slots() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_num_slots_;
}

std::uint32_t FrankenPleRuntime::shallow_ple_dim() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_ple_dim_;
}

bool FrankenPleRuntime::shallow_ple_is_mmap() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_mmap_ptr_ != nullptr;
}

ShallowPleDeviceView FrankenPleRuntime::prepare_shallow_ple_step(
    int device_id,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos,
    hipStream_t stream) {
    ShallowPleDeviceView view{};
    if (!shallow_ple_active() || h_toks == nullptr || rows == 0u ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return view;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.shallow_ple_enabled || !shallow_loaded_locked()) return view;
    const float eff_alpha = (cfg_.shallow_ple_alpha > 0.0f) ? cfg_.shallow_ple_alpha : shallow_default_alpha_;
    if (eff_alpha == 0.0f) return view;
    auto& ds = devs_[static_cast<std::size_t>(device_id)];
    const std::size_t need_elems = static_cast<std::size_t>(rows) * shallow_ple_dim_;
    if (ds.d_shallow_w_val == nullptr || ds.d_shallow_e_conv == nullptr ||
        ds.h_shallow_e_conv_pinned == nullptr ||
        ds.d_shallow_e_conv_elems < need_elems ||
        ds.h_shallow_e_conv_pinned_elems < need_elems) {
        return view;
    }
    compute_shallow_e_conv_locked(ds, h_toks, rows, first_pos);
    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return view;
    const std::size_t bytes = need_elems * sizeof(bf16_t);
    if (hipMemcpyAsync(ds.d_shallow_e_conv, ds.h_shallow_e_conv_pinned, bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
        return view;
    }
    stats_.shallow_ple_injections += rows;
    view.e_conv = ds.d_shallow_e_conv;
    view.w_val = ds.d_shallow_w_val;
    view.w_key = ds.d_shallow_w_key;
    view.w_q = ds.d_shallow_w_q;
    view.ple_dim = shallow_ple_dim_;
    view.gate_dim = shallow_gate_dim_;
    view.inject_layer = shallow_inject_layer_;
    view.alpha = eff_alpha;
    view.gate_scale = shallow_gate_scale_;
    view.gate_bias = shallow_gate_bias_;
    return view;
}

ShallowPleDeviceView FrankenPleRuntime::prepare_shallow_ple_for_mcu(
    int device_id,
    const std::int32_t* dev_token_ids,
    const std::uint32_t* dev_row_positions,
    std::uint32_t rows,
    std::uint32_t num_requests,
    hipStream_t stream) {
    ShallowPleDeviceView empty{};
    if (!shallow_ple_active() || dev_token_ids == nullptr || dev_row_positions == nullptr ||
        rows == 0u || rows > kMaxVerifyRows || num_requests > 1u ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return empty;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone) {
        return empty;
    }
    std::int32_t* h_toks = nullptr;
    std::uint32_t* h_pos = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto& ds = devs_[static_cast<std::size_t>(device_id)];
        h_toks = ds.h_mcu_toks_pinned;
        h_pos = ds.h_mcu_pos_pinned;
    }
    if (h_toks == nullptr || h_pos == nullptr) return empty;
    if (hipMemcpyAsync(h_toks, dev_token_ids, rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_pos, dev_row_positions, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return empty;
    }
    return prepare_shallow_ple_step(device_id, h_toks, rows, *h_pos, stream);
}

Status FrankenPleRuntime::apply_shallow_ple_direct(
    bf16_t* hidden_device,
    std::uint32_t rows,
    int device_id,
    const std::int32_t* dev_token_ids,
    const std::uint32_t* dev_row_positions,
    std::uint32_t num_requests,
    hipStream_t stream) {
    if (!shallow_ple_active() || hidden_device == nullptr || dev_token_ids == nullptr ||
        dev_row_positions == nullptr || rows == 0u || num_requests > 1u) {
        return Status::make_ok();
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone) {
        return Status::make_ok();
    }
    std::int32_t* h_toks = nullptr;
    std::uint32_t* h_pos = nullptr;
    std::uint32_t h_cap = 0u;
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::make_ok();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto& ds = devs_[static_cast<std::size_t>(device_id)];
        h_toks = ds.h_mcu_toks_pinned;
        h_pos = ds.h_mcu_pos_pinned;
        h_cap = ds.h_mcu_toks_pinned_cap;
    }
    if (h_toks == nullptr || h_pos == nullptr || rows > h_cap) {
        return Status::make_ok();
    }
    if (hipMemcpyAsync(h_toks, dev_token_ids, rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_pos, dev_row_positions, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("shallow_ple d2h", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    const ShallowPleDeviceView spv =
        prepare_shallow_ple_step(device_id, h_toks, rows, *h_pos, stream);
    if (spv.e_conv == nullptr || spv.w_val == nullptr || spv.alpha == 0.0f) {
        return Status::make_ok();
    }
    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return dg.status();
    muse_shallow_ple_direct_kernel<<<dim3(rows), dim3(256u), 0u, stream>>>(
        hidden_device,
        spv.e_conv,
        spv.w_val,
        spv.w_key,
        spv.w_q,
        spv.ple_dim,
        spv.gate_dim,
        spv.alpha,
        spv.gate_scale,
        spv.gate_bias);
    const hipError_t ke = hipGetLastError();
    if (ke != hipSuccess) {
        return Status::hip_error("shallow_ple direct kernel", hipGetErrorString(ke), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status FrankenPleRuntime::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    hipError_t first = hipSuccess;
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = devs_[d];
        if (ds.d_shallow_w_val != nullptr || ds.d_mip1_pool != nullptr ||
            ds.d_shallow_w_key != nullptr || ds.d_shallow_w_q != nullptr ||
            ds.d_shallow_e_conv != nullptr) {
            auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
            (void)dg;
            free_shallow_device_locked(ds, first);
        }
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.clear();
        ds.shallow_seq_len = 0u;
    }
    close_shallow_mmap_locked();
    host_shallow_w_val_.clear();
    host_shallow_w_key_.clear();
    host_shallow_w_q_.clear();
    host_shallow_conv_w_.clear();
    shallow_num_slots_ = 0u;
    shallow_ple_dim_ = 0u;
    shallow_num_heads_ = 0u;
    shallow_head_dim_ = 0u;
    shallow_gate_dim_ = 0u;
    shallow_conv_width_ = 0u;
    shallow_slot_stride_ = 0u;
    shallow_active_flag_.store(false, std::memory_order_release);
    if (first != hipSuccess) {
        return Status::hip_error("franken_ple shutdown", hipGetErrorString(first), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

FrankenPleRuntime& global_muse_franken_ple() {
    static FrankenPleRuntime instance;
    return instance;
}

}
