#include <shelf/runtime/dflash2/dflash2_online_lora.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace shelf::runtime::dflash2 {
namespace {

constexpr const char kSfdlMagic[8] = {'S', 'F', 'D', 'L', '0', '0', '0', '1'};

__device__ __forceinline__ float bf16_to_f32_d(bf16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ bf16_t f32_to_bf16_d(float v) {
    std::uint32_t bits = __float_as_uint(v);
    bits += 0x7FFFu + ((bits >> 16u) & 1u);
    bf16_t out{};
    out.data = static_cast<std::uint16_t>(bits >> 16u);
    return out;
}

__global__ __launch_bounds__(256, 4) void dflash2_apply_swiglu_lora_kernel(
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ w_gate,
    const bf16_t* __restrict__ w_up,
    const bf16_t* __restrict__ w_down,
    std::uint32_t rows,
    std::uint32_t hidden_size,
    std::uint32_t rank,
    float alpha) {
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t warp = tid >> 5u;

    __shared__ float s_reduce[8];
    __shared__ float s_coeff[kDFlash2OnlineLoraMaxRank];

    bf16_t* row_ptr = hidden + static_cast<std::size_t>(row) * hidden_size;

    for (std::uint32_t r = 0u; r < rank; ++r) {
        const bf16_t* g_ptr = w_gate + static_cast<std::size_t>(r) * hidden_size;
        const bf16_t* u_ptr = w_up + static_cast<std::size_t>(r) * hidden_size;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (std::uint32_t c = tid; c < hidden_size; c += 256u) {
            const float x = bf16_to_f32_d(row_ptr[c]);
            acc_g += x * bf16_to_f32_d(g_ptr[c]);
            acc_u += x * bf16_to_f32_d(u_ptr[c]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_down(acc_g, off, 32);
            acc_u += __shfl_down(acc_u, off, 32);
        }
        if (lane == 0u) s_reduce[warp] = acc_g;
        __syncthreads();
        float tot_g = 0.0f;
        if (warp == 0u) {
            float v = (lane < 8u) ? s_reduce[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
            if (lane == 0u) s_reduce[0] = v;
        }
        __syncthreads();
        tot_g = s_reduce[0];
        if (lane == 0u) s_reduce[warp] = acc_u;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < 8u) ? s_reduce[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
            if (lane == 0u) {
                const float sg = tot_g / (1.0f + __expf(-tot_g));
                s_coeff[r] = sg * v * alpha;
            }
        }
        __syncthreads();
    }

    for (std::uint32_t c = tid; c < hidden_size; c += 256u) {
        float acc = bf16_to_f32_d(row_ptr[c]);
        for (std::uint32_t r = 0u; r < rank; ++r) {
            acc += s_coeff[r] * bf16_to_f32_d(w_down[static_cast<std::size_t>(r) * hidden_size + c]);
        }
        row_ptr[c] = f32_to_bf16_d(acc);
    }
}

Status parse_sfdl_file(
    const std::string& path,
    std::uint32_t& out_hidden,
    std::uint32_t& out_rank,
    float& out_alpha,
    std::vector<bf16_t>& out_gate,
    std::vector<bf16_t>& out_up,
    std::vector<bf16_t>& out_down) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("dflash2_online_lora: failed to open file", __FILE__, __LINE__);
    }
    DFlash2OnlineLoraHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return Status::invalid_argument("dflash2_online_lora: truncated header", __FILE__, __LINE__);
    }
    if (std::memcmp(hdr.magic, kSfdlMagic, 8u) != 0 || hdr.version != 1u ||
        hdr.hidden_size == 0u || hdr.hidden_size > 16384u ||
        hdr.rank == 0u || hdr.rank > kDFlash2OnlineLoraMaxRank ||
        !std::isfinite(hdr.default_alpha)) {
        return Status::invalid_argument("dflash2_online_lora: invalid header", __FILE__, __LINE__);
    }
    const std::size_t elems = static_cast<std::size_t>(hdr.rank) * hdr.hidden_size;
    std::vector<bf16_t> g(elems), u(elems), d(elems);
    const std::streamsize bytes = static_cast<std::streamsize>(elems * sizeof(bf16_t));
    if (!ifs.read(reinterpret_cast<char*>(g.data()), bytes) ||
        !ifs.read(reinterpret_cast<char*>(u.data()), bytes) ||
        !ifs.read(reinterpret_cast<char*>(d.data()), bytes)) {
        return Status::invalid_argument("dflash2_online_lora: truncated payload", __FILE__, __LINE__);
    }
    out_hidden = hdr.hidden_size;
    out_rank = hdr.rank;
    out_alpha = hdr.default_alpha;
    out_gate = std::move(g);
    out_up = std::move(u);
    out_down = std::move(d);
    return Status::make_ok();
}

}

void DFlash2OnlineLoraController::update_flags_locked() noexcept {
    const bool act = cfg_.enabled && loaded_ && rank_ > 0u && hidden_size_ > 0u &&
                     std::isfinite(cfg_.alpha) && cfg_.alpha != 0.0f;
    const bool prev = active_flag_.exchange(act, std::memory_order_acq_rel);
    capture_flag_.store(cfg_.capture_backbone, std::memory_order_release);
    if (prev != act) {
        graph_gen_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

Status DFlash2OnlineLoraController::upload_device_locked(int device_id) {
    if (!loaded_ || device_id < 0 ||
        static_cast<std::size_t>(device_id) >= kDFlash2OnlineLoraMaxDevices) {
        return Status::invalid_argument("dflash2_online_lora: invalid device_id", __FILE__, __LINE__);
    }
    auto& slot = devs_[static_cast<std::size_t>(device_id)];
    const std::size_t bytes = host_gate_.size() * sizeof(bf16_t);
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    if (hipSetDevice(device_id) != hipSuccess) {
        return Status::hip_error("hipSetDevice(dflash2_online_lora)", "set device failed",
                                 __FILE__, __LINE__);
    }
    const bool same_shape = (slot.gate != nullptr && slot.up != nullptr && slot.down != nullptr &&
                             slot.alloc_hidden == hidden_size_ && slot.alloc_rank == rank_);
    hipError_t err = hipSuccess;
    if (!same_shape) {
        if (slot.gate != nullptr) { (void)hipFree(slot.gate); slot.gate = nullptr; }
        if (slot.up != nullptr) { (void)hipFree(slot.up); slot.up = nullptr; }
        if (slot.down != nullptr) { (void)hipFree(slot.down); slot.down = nullptr; }
        slot.alloc_hidden = 0u;
        slot.alloc_rank = 0u;
        err = hipMalloc(reinterpret_cast<void**>(&slot.gate), bytes);
        if (err == hipSuccess) err = hipMalloc(reinterpret_cast<void**>(&slot.up), bytes);
        if (err == hipSuccess) err = hipMalloc(reinterpret_cast<void**>(&slot.down), bytes);
        if (err != hipSuccess) {
            if (slot.gate != nullptr) { (void)hipFree(slot.gate); slot.gate = nullptr; }
            if (slot.up != nullptr) { (void)hipFree(slot.up); slot.up = nullptr; }
            if (slot.down != nullptr) { (void)hipFree(slot.down); slot.down = nullptr; }
            if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
            return Status::hip_error("hipMalloc(dflash2_online_lora)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        slot.alloc_hidden = hidden_size_;
        slot.alloc_rank = rank_;
        graph_gen_.fetch_add(1u, std::memory_order_acq_rel);
    }
    err = hipMemcpy(slot.gate, host_gate_.data(), bytes, hipMemcpyHostToDevice);
    if (err == hipSuccess) err = hipMemcpy(slot.up, host_up_.data(), bytes, hipMemcpyHostToDevice);
    if (err == hipSuccess) err = hipMemcpy(slot.down, host_down_.data(), bytes, hipMemcpyHostToDevice);
    if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    if (err != hipSuccess) {
        return Status::hip_error("hipMemcpy(dflash2_online_lora)", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status DFlash2OnlineLoraController::load_file_cpu_only(const std::string& path) {
    std::uint32_t h = 0u, r = 0u;
    float a = 1.0f;
    std::vector<bf16_t> g, u, d;
    const Status pst = parse_sfdl_file(path, h, r, a, g, u, d);
    if (!pst.ok()) return pst;
    std::lock_guard<std::mutex> lock(mu_);
    hidden_size_ = h;
    rank_ = r;
    default_alpha_ = a;
    if (cfg_.alpha == 1.0f && a != 0.0f) cfg_.alpha = a;
    host_gate_ = std::move(g);
    host_up_ = std::move(u);
    host_down_ = std::move(d);
    loaded_ = true;
    update_flags_locked();
    return Status::make_ok();
}

Status DFlash2OnlineLoraController::load_file(
    const std::string& path,
    const std::vector<int>& device_ids) {
    std::uint32_t h = 0u, r = 0u;
    float a = 1.0f;
    std::vector<bf16_t> g, u, d;
    const Status pst = parse_sfdl_file(path, h, r, a, g, u, d);
    if (!pst.ok()) return pst;
    std::lock_guard<std::mutex> lock(mu_);
    hidden_size_ = h;
    rank_ = r;
    default_alpha_ = a;
    if (cfg_.alpha == 1.0f && a != 0.0f) cfg_.alpha = a;
    host_gate_ = std::move(g);
    host_up_ = std::move(u);
    host_down_ = std::move(d);
    loaded_ = true;
    for (int dev : device_ids) {
        if (dev < 0) continue;
        const Status ust = upload_device_locked(dev);
        if (!ust.ok()) return ust;
    }
    update_flags_locked();
    return Status::make_ok();
}

void DFlash2OnlineLoraController::set_config(const DFlash2OnlineLoraConfig& cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    const float prev_alpha = cfg_.alpha;
    cfg_ = cfg;
    if (!std::isfinite(cfg_.alpha)) cfg_.alpha = 1.0f;
    cfg_.alpha = std::clamp(cfg_.alpha, -4.0f, 4.0f);
    if (prev_alpha != cfg_.alpha) {
        graph_gen_.fetch_add(1u, std::memory_order_acq_rel);
    }
    update_flags_locked();
}

DFlash2OnlineLoraConfig DFlash2OnlineLoraController::config() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_;
}

DFlash2OnlineLoraStats DFlash2OnlineLoraController::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    DFlash2OnlineLoraStats s{};
    s.loaded = loaded_;
    s.active = active_flag_.load(std::memory_order_acquire);
    s.hidden_size = hidden_size_;
    s.rank = rank_;
    s.alpha = cfg_.alpha;
    s.generation = graph_gen_.load(std::memory_order_acquire);
    s.apply_calls = apply_calls_.load(std::memory_order_relaxed);
    s.apply_rows = apply_rows_.load(std::memory_order_relaxed);
    s.captured_rows = captured_.size();
    return s;
}

void DFlash2OnlineLoraController::reset_stats() noexcept {
    apply_calls_.store(0u, std::memory_order_relaxed);
    apply_rows_.store(0u, std::memory_order_relaxed);
}

Status DFlash2OnlineLoraController::apply_if_active(
    bf16_t* backbone_output,
    std::uint32_t rows,
    std::uint32_t hidden_size,
    hipStream_t stream) {
    if (!fast_active() || backbone_output == nullptr || rows == 0u) {
        return Status::make_ok();
    }
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 ||
        static_cast<std::size_t>(dev) >= kDFlash2OnlineLoraMaxDevices) {
        return Status::make_ok();
    }
    const bf16_t* wg = nullptr;
    const bf16_t* wu = nullptr;
    const bf16_t* wd = nullptr;
    std::uint32_t rank = 0u;
    float alpha = 0.0f;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!cfg_.enabled || !loaded_ || hidden_size != hidden_size_ || rank_ == 0u) {
            return Status::make_ok();
        }
        auto& slot = devs_[static_cast<std::size_t>(dev)];
        if (slot.gate == nullptr || slot.up == nullptr || slot.down == nullptr) {
            const Status ust = upload_device_locked(dev);
            if (!ust.ok()) return ust;
        }
        wg = slot.gate;
        wu = slot.up;
        wd = slot.down;
        rank = rank_;
        alpha = cfg_.alpha;
    }
    if (wg == nullptr || wu == nullptr || wd == nullptr || rank == 0u || alpha == 0.0f) {
        return Status::make_ok();
    }
    dflash2_apply_swiglu_lora_kernel<<<rows, 256u, 0u, stream>>>(
        backbone_output, wg, wu, wd, rows, hidden_size, rank, alpha);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("dflash2_apply_swiglu_lora_kernel", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    apply_calls_.fetch_add(1u, std::memory_order_relaxed);
    apply_rows_.fetch_add(rows, std::memory_order_relaxed);
    return Status::make_ok();
}

void DFlash2OnlineLoraController::capture_if_active(
    const bf16_t* backbone_output,
    std::uint32_t rows,
    std::uint32_t hidden_size,
    hipStream_t stream) {
    if (!capture_active() || backbone_output == nullptr || rows < 2u || hidden_size == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (!cfg_.capture_backbone || captured_.size() >= kDFlash2OnlineLoraCaptureCap) {
        return;
    }
    const std::uint32_t take = std::min<std::uint32_t>(
        rows - 1u, static_cast<std::uint32_t>(kDFlash2OnlineLoraCaptureCap - captured_.size()));
    std::vector<bf16_t> tmp(static_cast<std::size_t>(take) * hidden_size);
    if (hipMemcpyAsync(tmp.data(), backbone_output + hidden_size,
                       tmp.size() * sizeof(bf16_t), hipMemcpyDeviceToHost, stream) != hipSuccess) {
        return;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return;
    for (std::uint32_t r = 0u; r < take; ++r) {
        DFlash2BackboneCaptureRow row{};
        row.row_idx = r;
        row.block_rows = rows;
        row.hidden.assign(tmp.begin() + static_cast<std::ptrdiff_t>(r) * hidden_size,
                          tmp.begin() + static_cast<std::ptrdiff_t>(r + 1u) * hidden_size);
        captured_.push_back(std::move(row));
    }
}

std::vector<DFlash2BackboneCaptureRow> DFlash2OnlineLoraController::drain_captured() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<DFlash2BackboneCaptureRow> out;
    out.swap(captured_);
    return out;
}

Status DFlash2OnlineLoraController::shutdown() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    Status first = Status::make_ok();
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    for (std::size_t d = 0u; d < kDFlash2OnlineLoraMaxDevices; ++d) {
        auto& slot = devs_[d];
        if (slot.gate == nullptr && slot.up == nullptr && slot.down == nullptr) continue;
        (void)hipSetDevice(static_cast<int>(d));
        if (slot.gate != nullptr) {
            if (hipFree(slot.gate) != hipSuccess && first.ok()) {
                first = Status::hip_error("hipFree(dflash2 lora gate)", "free failed", __FILE__, __LINE__);
            }
            slot.gate = nullptr;
        }
        if (slot.up != nullptr) {
            if (hipFree(slot.up) != hipSuccess && first.ok()) {
                first = Status::hip_error("hipFree(dflash2 lora up)", "free failed", __FILE__, __LINE__);
            }
            slot.up = nullptr;
        }
        if (slot.down != nullptr) {
            if (hipFree(slot.down) != hipSuccess && first.ok()) {
                first = Status::hip_error("hipFree(dflash2 lora down)", "free failed", __FILE__, __LINE__);
            }
            slot.down = nullptr;
        }
        slot.alloc_hidden = 0u;
        slot.alloc_rank = 0u;
    }
    if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    loaded_ = false;
    hidden_size_ = 0u;
    rank_ = 0u;
    cfg_ = DFlash2OnlineLoraConfig{};
    host_gate_.clear();
    host_up_.clear();
    host_down_.clear();
    captured_.clear();
    update_flags_locked();
    return first;
}

DFlash2OnlineLoraController& global_dflash2_online_lora() noexcept {
    static DFlash2OnlineLoraController instance;
    return instance;
}

}
