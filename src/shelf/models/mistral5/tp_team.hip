#include <shelf/models/mistral5/tp_team.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace shelf::mistral5 {
namespace {

__device__ __forceinline__ float bf16_to_f32_tp(bf16_t v) {
    return __uint_as_float(static_cast<std::uint32_t>(v.data) << 16u);
}

__device__ __forceinline__ bf16_t f32_to_bf16_tp(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

__global__ void __launch_bounds__(256) mistral5_tp_reduce2_bf16_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    bf16_t* __restrict__ out,
    std::uint64_t count) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = f32_to_bf16_tp(bf16_to_f32_tp(p0[i]) + bf16_to_f32_tp(p1[i]));
}

__global__ void __launch_bounds__(256) mistral5_tp_reduce4_bf16_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    const bf16_t* __restrict__ p2,
    const bf16_t* __restrict__ p3,
    bf16_t* __restrict__ out,
    std::uint64_t count) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float s = bf16_to_f32_tp(p0[i]) + bf16_to_f32_tp(p1[i]) +
                    bf16_to_f32_tp(p2[i]) + bf16_to_f32_tp(p3[i]);
    out[i] = f32_to_bf16_tp(s);
}

float host_bf16_to_f32(bf16_t v) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    float f = 0.0f;
    __builtin_memcpy(&f, &bits, sizeof(float));
    return f;
}

bf16_t host_f32_to_bf16(float x) noexcept {
    std::uint32_t bits = 0u;
    __builtin_memcpy(&bits, &x, sizeof(float));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

}

bool RankBarrier::arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mu_);
    if (aborted_) return false;
    const std::uint64_t gen = generation_;
    if (++waiting_ == participants_) {
        waiting_ = 0u;
        ++generation_;
        cv_.notify_all();
        return true;
    }
    cv_.wait(lk, [&]() { return aborted_ || generation_ != gen; });
    return !aborted_;
}

void RankBarrier::abort() {
    std::lock_guard<std::mutex> lk(mu_);
    aborted_ = true;
    cv_.notify_all();
}

void RankBarrier::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    waiting_ = 0u;
    ++generation_;
    aborted_ = false;
}

TpTeam::TpTeam(Residency& residency)
    : residency_(&residency),
      tp_size_(residency.tp_size),
      barrier_(residency.tp_size) {
    if (tp_size_ > 1u) {
        workers_.reserve(tp_size_ - 1u);
        try {
            for (std::uint32_t r = 1u; r < tp_size_; ++r) {
                workers_.emplace_back([this, r]() { worker_loop(r); });
            }
        } catch (...) {
            shutdown_workers();
            throw;
        }
    }
}

TpTeam::~TpTeam() {
    shutdown_workers();
}

void TpTeam::shutdown_workers() {
    if (workers_.empty()) return;
    barrier_.abort();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    ready_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void TpTeam::worker_loop(std::uint32_t rank) {
    std::uint64_t seen = 0u;
    while (true) {
        std::unique_lock<std::mutex> lk(mu_);
        ready_cv_.wait(lk, [&]() { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_;
        const auto* fn = current_fn_;
        lk.unlock();

        const hipError_t err = hipSetDevice(residency_->ranks[rank].device_id);
        Status st = err == hipSuccess
            ? (*fn)(rank)
            : Status::hip_error("mistral5: worker hipSetDevice failed",
                                hipGetErrorString(err), __FILE__, __LINE__);
        rank_status_[rank] = st;
        if (!st.ok()) {
            barrier_.abort();
        }

        lk.lock();
        if (--remaining_ == 0u) {
            done_cv_.notify_one();
        }
    }
}

Status TpTeam::run(const std::function<Status(std::uint32_t)>& fn) {
    if (tp_size_ <= 1u) {
        const hipError_t err = hipSetDevice(residency_->ranks[0].device_id);
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: hipSetDevice failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return fn(0u);
    }

    barrier_.reset();
    for (std::uint32_t r = 0u; r < tp_size_; ++r) {
        rank_status_[r] = Status::make_ok();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        current_fn_ = &fn;
        remaining_ = tp_size_ - 1u;
        ++epoch_;
    }
    ready_cv_.notify_all();

    const hipError_t err = hipSetDevice(residency_->ranks[0].device_id);
    Status st0 = err == hipSuccess
        ? fn(0u)
        : Status::hip_error("mistral5: rank 0 hipSetDevice failed",
                            hipGetErrorString(err), __FILE__, __LINE__);
    rank_status_[0] = st0;
    if (!st0.ok()) {
        barrier_.abort();
    }

    {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return remaining_ == 0u; });
        current_fn_ = nullptr;
    }

    for (std::uint32_t r = 0u; r < tp_size_; ++r) {
        if (!rank_status_[r].ok()) return rank_status_[r];
    }
    return Status::make_ok();
}

Status TpTeam::all_reduce_bf16(std::uint32_t rank, bf16_t* data, std::uint64_t count) {
    if (tp_size_ <= 1u || count == 0u) return Status::make_ok();
    RankResidency& rr = residency_->ranks[rank];
    if (count > static_cast<std::uint64_t>(rr.ws.max_batch_rows) *
                    std::max(residency_->config.dim, residency_->config.moe.expert_latent_dim)) {
        return Status::invalid_argument("mistral5: reduce exceeds staging capacity", __FILE__, __LINE__);
    }
    if (residency_->p2p_enabled) {
        bf16_t* local_p2p = residency_->p2p_comm_bufs[rank];
        const hipError_t cpy_in = hipMemcpyAsync(
            local_p2p, data, count * sizeof(bf16_t), hipMemcpyDeviceToDevice, rr.stream);
        if (cpy_in != hipSuccess) {
            return Status::hip_error("mistral5: all_reduce P2P stage D2D failed",
                                     hipGetErrorString(cpy_in), __FILE__, __LINE__);
        }
        const hipError_t s1 = hipStreamSynchronize(rr.stream);
        if (s1 != hipSuccess) {
            return Status::hip_error("mistral5: all_reduce pre-sync failed",
                                     hipGetErrorString(s1), __FILE__, __LINE__);
        }
        peer_ptrs_[rank] = local_p2p;
        if (!barrier_.arrive_and_wait()) {
            return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
        }
        const std::uint32_t blocks = static_cast<std::uint32_t>((count + 255u) / 256u);
        if (tp_size_ == 2u) {
            hipLaunchKernelGGL(
                mistral5_tp_reduce2_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                peer_ptrs_[0], peer_ptrs_[1], data, count);
        } else {
            hipLaunchKernelGGL(
                mistral5_tp_reduce4_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                peer_ptrs_[0], peer_ptrs_[1], peer_ptrs_[2], peer_ptrs_[3],
                data, count);
        }
        const hipError_t kerr = hipGetLastError();
        if (kerr != hipSuccess) {
            return Status::hip_error("mistral5: P2P reduce kernel failed",
                                     hipGetErrorString(kerr), __FILE__, __LINE__);
        }
        const hipError_t s2 = hipStreamSynchronize(rr.stream);
        if (s2 != hipSuccess) {
            return Status::hip_error("mistral5: all_reduce post-reduce sync failed",
                                     hipGetErrorString(s2), __FILE__, __LINE__);
        }
        if (!barrier_.arrive_and_wait()) {
            return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    bf16_t* hbuf = residency_->host_reduce_staging[rank];
    const hipError_t d2h = hipMemcpyAsync(
        hbuf, data, count * sizeof(bf16_t), hipMemcpyDeviceToHost, rr.stream);
    if (d2h != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce D2H failed",
                                 hipGetErrorString(d2h), __FILE__, __LINE__);
    }
    const hipError_t s1 = hipStreamSynchronize(rr.stream);
    if (s1 != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce host sync failed",
                                 hipGetErrorString(s1), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
    }
    if (rank == 0u) {
        bf16_t* dst = residency_->host_reduce_staging[0];
        for (std::uint64_t i = 0u; i < count; ++i) {
            float sum = 0.0f;
            for (std::uint32_t r = 0u; r < tp_size_; ++r) {
                sum += host_bf16_to_f32(residency_->host_reduce_staging[r][i]);
            }
            dst[i] = host_f32_to_bf16(sum);
        }
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
    }
    const hipError_t h2d = hipMemcpyAsync(
        data, residency_->host_reduce_staging[0], count * sizeof(bf16_t),
        hipMemcpyHostToDevice, rr.stream);
    if (h2d != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce H2D failed",
                                 hipGetErrorString(h2d), __FILE__, __LINE__);
    }
    const hipError_t s2 = hipStreamSynchronize(rr.stream);
    if (s2 != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce post-H2D sync failed",
                                 hipGetErrorString(s2), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::all_reduce_argmax(
    std::uint32_t rank,
    float local_val,
    std::int32_t local_id,
    std::int32_t& out_global_id) {
    if (tp_size_ <= 1u) {
        out_global_id = local_id;
        return Status::make_ok();
    }
    argmax_vals_[rank] = local_val;
    argmax_ids_[rank] = local_id;
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    float best_v = argmax_vals_[0];
    std::int32_t best_id = argmax_ids_[0];
    for (std::uint32_t r = 1u; r < tp_size_; ++r) {
        if (argmax_vals_[r] > best_v ||
            (argmax_vals_[r] == best_v && argmax_ids_[r] < best_id)) {
            best_v = argmax_vals_[r];
            best_id = argmax_ids_[r];
        }
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    out_global_id = best_id;
    return Status::make_ok();
}

bool probe_p2p_reduce(Residency& residency) noexcept {
    const std::uint32_t tp = residency.tp_size;
    if (tp != 2u && tp != 4u) return false;
    if (residency.p2p_comm_bufs.size() < tp || residency.ranks.size() < tp) return false;
    constexpr std::uint32_t kProbeCount = 32u;
    if (static_cast<std::uint64_t>(residency.ranks[0].ws.max_batch_rows) *
            std::max(residency.config.dim, residency.config.moe.expert_latent_dim) < kProbeCount) return false;
    std::array<bf16_t, kProbeCount> init_vals{};
    for (std::uint32_t i = 0u; i < kProbeCount; ++i) {
        init_vals[i] = host_f32_to_bf16(1.0f);
    }
    for (std::uint32_t r = 0u; r < tp; ++r) {
        if (residency.p2p_comm_bufs[r] == nullptr || residency.ranks[r].ws.tp_reduce_buf == nullptr) {
            return false;
        }
        if (hipSetDevice(residency.ranks[r].device_id) != hipSuccess) return false;
        if (hipMemcpyAsync(
                residency.p2p_comm_bufs[r], init_vals.data(),
                kProbeCount * sizeof(bf16_t), hipMemcpyHostToDevice,
                residency.ranks[r].stream) != hipSuccess ||
            hipStreamSynchronize(residency.ranks[r].stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }
    const float expected = static_cast<float>(tp);
    for (std::uint32_t r = 0u; r < tp; ++r) {
        auto& rr = residency.ranks[r];
        if (hipSetDevice(rr.device_id) != hipSuccess) return false;
        if (tp == 2u) {
            hipLaunchKernelGGL(
                mistral5_tp_reduce2_bf16_kernel, dim3(1u), dim3(256u), 0u, rr.stream,
                residency.p2p_comm_bufs[0], residency.p2p_comm_bufs[1],
                rr.ws.tp_reduce_buf, static_cast<std::uint64_t>(kProbeCount));
        } else {
            hipLaunchKernelGGL(
                mistral5_tp_reduce4_bf16_kernel, dim3(1u), dim3(256u), 0u, rr.stream,
                residency.p2p_comm_bufs[0], residency.p2p_comm_bufs[1],
                residency.p2p_comm_bufs[2], residency.p2p_comm_bufs[3],
                rr.ws.tp_reduce_buf, static_cast<std::uint64_t>(kProbeCount));
        }
        std::array<bf16_t, kProbeCount> out_vals{};
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(
                out_vals.data(), rr.ws.tp_reduce_buf,
                kProbeCount * sizeof(bf16_t), hipMemcpyDeviceToHost,
                rr.stream) != hipSuccess ||
            hipStreamSynchronize(rr.stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        for (std::uint32_t i = 0u; i < kProbeCount; ++i) {
            if (host_bf16_to_f32(out_vals[i]) != expected) {
                return false;
            }
        }
    }
    return true;
}

}
