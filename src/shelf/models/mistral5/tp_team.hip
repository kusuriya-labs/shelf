#include <shelf/models/mistral5/tp_team.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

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

__global__ void __launch_bounds__(256) mistral5_tp_allgather_q2_bf16_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    bf16_t* __restrict__ full_q,
    std::uint32_t rows,
    std::uint32_t local_q_heads,
    std::uint32_t head_dim) {
    const std::uint32_t local_row_elems = local_q_heads * head_dim;
    const std::uint32_t full_row_elems = 2u * local_row_elems;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * full_row_elems;
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::uint32_t row = static_cast<std::uint32_t>(i / full_row_elems);
    const std::uint32_t rem = static_cast<std::uint32_t>(i - static_cast<std::uint64_t>(row) * full_row_elems);
    const std::uint32_t src_rank = rem / local_row_elems;
    const std::uint32_t off = rem - src_rank * local_row_elems;
    const bf16_t* src = (src_rank == 0u) ? p0 : p1;
    full_q[i] = src[static_cast<std::size_t>(row) * local_row_elems + off];
}

__global__ void __launch_bounds__(256) mistral5_tp_allgather_q4_bf16_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    const bf16_t* __restrict__ p2,
    const bf16_t* __restrict__ p3,
    bf16_t* __restrict__ full_q,
    std::uint32_t rows,
    std::uint32_t local_q_heads,
    std::uint32_t head_dim) {
    const std::uint32_t local_row_elems = local_q_heads * head_dim;
    const std::uint32_t full_row_elems = 4u * local_row_elems;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * full_row_elems;
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::uint32_t row = static_cast<std::uint32_t>(i / full_row_elems);
    const std::uint32_t rem = static_cast<std::uint32_t>(i - static_cast<std::uint64_t>(row) * full_row_elems);
    const std::uint32_t src_rank = rem / local_row_elems;
    const std::uint32_t off = rem - src_rank * local_row_elems;
    const bf16_t* src = (src_rank == 0u) ? p0 : ((src_rank == 1u) ? p1 : ((src_rank == 2u) ? p2 : p3));
    full_q[i] = src[static_cast<std::size_t>(row) * local_row_elems + off];
}

__global__ void __launch_bounds__(256) mistral5_dcp_lse_reduce2_kernel(
    const float* __restrict__ o0,
    const float* __restrict__ lse0,
    const float* __restrict__ o1,
    const float* __restrict__ lse1,
    bf16_t* __restrict__ out_bf16,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t head_dim) {
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * local_q_heads * head_dim;
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint32_t d = static_cast<std::uint32_t>(idx % head_dim);
    const std::uint32_t rem = static_cast<std::uint32_t>(idx / head_dim);
    const std::uint32_t lqh = rem % local_q_heads;
    const std::uint32_t row = rem / local_q_heads;
    const std::uint32_t gqh = q_head_offset + lqh;
    const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;
    const std::size_t o_idx = lse_idx * head_dim + d;

    const float m0 = lse0[lse_idx];
    const float m1 = lse1[lse_idx];
    const float mg = fmaxf(m0, m1);
    if (!isfinite(mg)) {
        out_bf16[idx] = f32_to_bf16_tp(0.0f);
        return;
    }
    const float w0 = isfinite(m0) ? expf(m0 - mg) : 0.0f;
    const float w1 = isfinite(m1) ? expf(m1 - mg) : 0.0f;
    const float denom = w0 + w1;
    const float val = denom > 0.0f ? ((w0 * o0[o_idx] + w1 * o1[o_idx]) / denom) : 0.0f;
    out_bf16[idx] = f32_to_bf16_tp(val);
}

__global__ void __launch_bounds__(256) mistral5_dcp_lse_reduce4_kernel(
    const float* __restrict__ o0,
    const float* __restrict__ lse0,
    const float* __restrict__ o1,
    const float* __restrict__ lse1,
    const float* __restrict__ o2,
    const float* __restrict__ lse2,
    const float* __restrict__ o3,
    const float* __restrict__ lse3,
    bf16_t* __restrict__ out_bf16,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t head_dim) {
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * local_q_heads * head_dim;
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint32_t d = static_cast<std::uint32_t>(idx % head_dim);
    const std::uint32_t rem = static_cast<std::uint32_t>(idx / head_dim);
    const std::uint32_t lqh = rem % local_q_heads;
    const std::uint32_t row = rem / local_q_heads;
    const std::uint32_t gqh = q_head_offset + lqh;
    const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;
    const std::size_t o_idx = lse_idx * head_dim + d;

    const float m0 = lse0[lse_idx];
    const float m1 = lse1[lse_idx];
    const float m2 = lse2[lse_idx];
    const float m3 = lse3[lse_idx];
    const float mg = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    if (!isfinite(mg)) {
        out_bf16[idx] = f32_to_bf16_tp(0.0f);
        return;
    }
    const float w0 = isfinite(m0) ? expf(m0 - mg) : 0.0f;
    const float w1 = isfinite(m1) ? expf(m1 - mg) : 0.0f;
    const float w2 = isfinite(m2) ? expf(m2 - mg) : 0.0f;
    const float w3 = isfinite(m3) ? expf(m3 - mg) : 0.0f;
    const float denom = w0 + w1 + w2 + w3;
    const float num = w0 * o0[o_idx] + w1 * o1[o_idx] + w2 * o2[o_idx] + w3 * o3[o_idx];
    out_bf16[idx] = f32_to_bf16_tp(denom > 0.0f ? (num / denom) : 0.0f);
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

Status TpTeam::all_gather_q_bf16(
    std::uint32_t rank,
    const bf16_t* local_q,
    bf16_t* full_q,
    std::uint32_t rows,
    std::uint32_t local_q_heads,
    std::uint32_t head_dim) {
    if (rows == 0u || local_q_heads == 0u || head_dim == 0u) return Status::make_ok();
    const std::size_t local_row_elems = static_cast<std::size_t>(local_q_heads) * head_dim;
    const std::size_t local_elems = static_cast<std::size_t>(rows) * local_row_elems;
    RankResidency& rr = residency_->ranks[rank];
    if (tp_size_ <= 1u) {
        const hipError_t cpy = hipMemcpyAsync(
            full_q, local_q, local_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, rr.stream);
        if (cpy != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q single-rank copy failed",
                                     hipGetErrorString(cpy), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    if (residency_->p2p_enabled && residency_->dcp_p2p_q_bufs.size() >= tp_size_) {
        bf16_t* p2p_q = residency_->dcp_p2p_q_bufs[rank];
        const hipError_t cpy_in = hipMemcpyAsync(
            p2p_q, local_q, local_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, rr.stream);
        if (cpy_in != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q P2P stage D2D failed",
                                     hipGetErrorString(cpy_in), __FILE__, __LINE__);
        }
        if (hipStreamSynchronize(rr.stream) != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q pre-sync failed",
                                     hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
        }
        if (!barrier_.arrive_and_wait()) {
            return Status::invalid_state("mistral5: all_gather_q aborted", __FILE__, __LINE__);
        }
        const std::uint64_t total_elems = static_cast<std::uint64_t>(tp_size_) * local_elems;
        const std::uint32_t blocks = static_cast<std::uint32_t>((total_elems + 255u) / 256u);
        if (tp_size_ == 2u) {
            hipLaunchKernelGGL(
                mistral5_tp_allgather_q2_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                residency_->dcp_p2p_q_bufs[0], residency_->dcp_p2p_q_bufs[1],
                full_q, rows, local_q_heads, head_dim);
        } else {
            hipLaunchKernelGGL(
                mistral5_tp_allgather_q4_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                residency_->dcp_p2p_q_bufs[0], residency_->dcp_p2p_q_bufs[1],
                residency_->dcp_p2p_q_bufs[2], residency_->dcp_p2p_q_bufs[3],
                full_q, rows, local_q_heads, head_dim);
        }
        const hipError_t kerr = hipGetLastError();
        if (kerr != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q kernel failed",
                                     hipGetErrorString(kerr), __FILE__, __LINE__);
        }
        if (hipStreamSynchronize(rr.stream) != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q post-sync failed",
                                     hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
        }
        if (!barrier_.arrive_and_wait()) {
            return Status::invalid_state("mistral5: all_gather_q aborted", __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    bf16_t* hbuf = residency_->dcp_host_q_staging[rank];
    const hipError_t d2h = hipMemcpyAsync(
        hbuf, local_q, local_elems * sizeof(bf16_t), hipMemcpyDeviceToHost, rr.stream);
    if (d2h != hipSuccess || hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: all_gather_q D2H failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_gather_q aborted", __FILE__, __LINE__);
    }
    const std::size_t full_row_elems = static_cast<std::size_t>(tp_size_) * local_row_elems;
    std::vector<bf16_t> gathered(static_cast<std::size_t>(rows) * full_row_elems);
    for (std::uint32_t row = 0u; row < rows; ++row) {
        for (std::uint32_t src = 0u; src < tp_size_; ++src) {
            std::memcpy(
                gathered.data() + static_cast<std::size_t>(row) * full_row_elems + src * local_row_elems,
                residency_->dcp_host_q_staging[src] + static_cast<std::size_t>(row) * local_row_elems,
                local_row_elems * sizeof(bf16_t));
        }
    }
    const hipError_t h2d = hipMemcpyAsync(
        full_q, gathered.data(), gathered.size() * sizeof(bf16_t), hipMemcpyHostToDevice, rr.stream);
    if (h2d != hipSuccess || hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: all_gather_q H2D failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_gather_q aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::all_gather_dcp_topk(
    std::uint32_t rank,
    const float* local_scores,
    const std::int32_t* local_pos,
    const std::uint32_t* local_counts,
    std::int32_t* owned_local_slots,
    std::uint32_t* owned_counts,
    std::uint32_t rows,
    std::uint32_t topk) {
    if (rows == 0u || topk == 0u) return Status::make_ok();
    RankResidency& rr = residency_->ranks[rank];
    const std::size_t elems = static_cast<std::size_t>(rows) * topk;

    if (hipMemcpyAsync(residency_->dcp_host_topk_scores[rank], local_scores,
                       elems * sizeof(float), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipMemcpyAsync(residency_->dcp_host_topk_pos[rank], local_pos,
                       elems * sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipMemcpyAsync(residency_->dcp_host_topk_counts[rank], local_counts,
                       rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_topk D2H failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_topk aborted", __FILE__, __LINE__);
    }

    if (rank == 0u) {
        const std::uint32_t dcp_world = tp_size_;
        const std::uint32_t page_size = residency_->dcp_page_size;
        std::vector<std::pair<float, std::int32_t>> cand;
        cand.reserve(static_cast<std::size_t>(dcp_world) * topk);
        for (std::uint32_t row = 0u; row < rows; ++row) {
            cand.clear();
            for (std::uint32_t r = 0u; r < dcp_world; ++r) {
                const std::uint32_t cnt = std::min(residency_->dcp_host_topk_counts[r][row], topk);
                const float* rs = residency_->dcp_host_topk_scores[r] + static_cast<std::size_t>(row) * topk;
                const std::int32_t* rp = residency_->dcp_host_topk_pos[r] + static_cast<std::size_t>(row) * topk;
                for (std::uint32_t i = 0u; i < cnt; ++i) {
                    const float sc = std::isnan(rs[i]) ? -std::numeric_limits<float>::infinity() : rs[i];
                    cand.emplace_back(sc, rp[i]);
                }
            }
            const std::uint32_t keep = static_cast<std::uint32_t>(std::min<std::size_t>(cand.size(), topk));
            auto cmp = [](const std::pair<float, std::int32_t>& a,
                          const std::pair<float, std::int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            if (cand.size() > keep) {
                std::nth_element(cand.begin(), cand.begin() + keep, cand.end(), cmp);
                cand.resize(keep);
            }
            std::array<std::uint32_t, kMaxTpRanks> rank_cnt{};
            for (std::uint32_t i = 0u; i < keep; ++i) {
                const std::uint32_t gpos = static_cast<std::uint32_t>(cand[i].second);
                const std::uint32_t owner = dcp_page_owner(gpos, dcp_world, page_size);
                const std::uint32_t lslot = dcp_local_slot(gpos, dcp_world, page_size);
                residency_->dcp_host_owned_slots[owner][static_cast<std::size_t>(row) * topk + rank_cnt[owner]] =
                    static_cast<std::int32_t>(lslot);
                ++rank_cnt[owner];
            }
            for (std::uint32_t r = 0u; r < dcp_world; ++r) {
                residency_->dcp_host_owned_counts[r][row] = rank_cnt[r];
            }
        }
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_topk aborted", __FILE__, __LINE__);
    }

    if (hipMemcpyAsync(owned_local_slots, residency_->dcp_host_owned_slots[rank],
                       elems * sizeof(std::int32_t), hipMemcpyHostToDevice, rr.stream) != hipSuccess ||
        hipMemcpyAsync(owned_counts, residency_->dcp_host_owned_counts[rank],
                       rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_topk H2D failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_topk aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::reduce_scatter_dcp_lse(
    std::uint32_t rank,
    const float* partial_o_f32,
    const float* partial_lse_f32,
    bf16_t* out_local_bf16,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t head_dim) {
    if (rows == 0u || local_q_heads == 0u || head_dim == 0u) return Status::make_ok();
    RankResidency& rr = residency_->ranks[rank];
    const std::size_t full_o_elems = static_cast<std::size_t>(rows) * full_q_heads * head_dim;
    const std::size_t full_lse_elems = static_cast<std::size_t>(rows) * full_q_heads;

    if (residency_->p2p_enabled && residency_->dcp_p2p_o_bufs.size() >= tp_size_) {
        if (hipMemcpyAsync(residency_->dcp_p2p_o_bufs[rank], partial_o_f32,
                           full_o_elems * sizeof(float), hipMemcpyDeviceToDevice, rr.stream) != hipSuccess ||
            hipMemcpyAsync(residency_->dcp_p2p_lse_bufs[rank], partial_lse_f32,
                           full_lse_elems * sizeof(float), hipMemcpyDeviceToDevice, rr.stream) != hipSuccess ||
            hipStreamSynchronize(rr.stream) != hipSuccess) {
            return Status::hip_error("mistral5: dcp_lse P2P stage failed",
                                     hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
        }
        if (!barrier_.arrive_and_wait()) {
            return Status::invalid_state("mistral5: dcp_lse aborted", __FILE__, __LINE__);
        }
        const std::uint64_t out_elems = static_cast<std::uint64_t>(rows) * local_q_heads * head_dim;
        const std::uint32_t blocks = static_cast<std::uint32_t>((out_elems + 255u) / 256u);
        if (tp_size_ == 2u) {
            hipLaunchKernelGGL(
                mistral5_dcp_lse_reduce2_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                residency_->dcp_p2p_o_bufs[0], residency_->dcp_p2p_lse_bufs[0],
                residency_->dcp_p2p_o_bufs[1], residency_->dcp_p2p_lse_bufs[1],
                out_local_bf16, rows, full_q_heads, local_q_heads, q_head_offset, head_dim);
        } else {
            hipLaunchKernelGGL(
                mistral5_dcp_lse_reduce4_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                residency_->dcp_p2p_o_bufs[0], residency_->dcp_p2p_lse_bufs[0],
                residency_->dcp_p2p_o_bufs[1], residency_->dcp_p2p_lse_bufs[1],
                residency_->dcp_p2p_o_bufs[2], residency_->dcp_p2p_lse_bufs[2],
                residency_->dcp_p2p_o_bufs[3], residency_->dcp_p2p_lse_bufs[3],
                out_local_bf16, rows, full_q_heads, local_q_heads, q_head_offset, head_dim);
        }
        if (hipGetLastError() != hipSuccess || hipStreamSynchronize(rr.stream) != hipSuccess) {
            return Status::hip_error("mistral5: dcp_lse P2P kernel failed",
                                     hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
        }
        if (!barrier_.arrive_and_wait()) {
            return Status::invalid_state("mistral5: dcp_lse aborted", __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    if (hipMemcpyAsync(residency_->dcp_host_o_staging[rank], partial_o_f32,
                       full_o_elems * sizeof(float), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipMemcpyAsync(residency_->dcp_host_lse_staging[rank], partial_lse_f32,
                       full_lse_elems * sizeof(float), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_lse D2H failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_lse aborted", __FILE__, __LINE__);
    }

    std::vector<bf16_t> merged(static_cast<std::size_t>(rows) * local_q_heads * head_dim);
    for (std::uint32_t row = 0u; row < rows; ++row) {
        for (std::uint32_t lqh = 0u; lqh < local_q_heads; ++lqh) {
            const std::uint32_t gqh = q_head_offset + lqh;
            const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;
            float mg = -std::numeric_limits<float>::infinity();
            for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                const float mp = residency_->dcp_host_lse_staging[p][lse_idx];
                if (mp > mg) mg = mp;
            }
            bf16_t* dst = merged.data() + (static_cast<std::size_t>(row) * local_q_heads + lqh) * head_dim;
            if (!std::isfinite(mg)) {
                for (std::uint32_t d = 0u; d < head_dim; ++d) dst[d] = host_f32_to_bf16(0.0f);
                continue;
            }
            std::array<float, kMaxTpRanks> w{};
            float denom = 0.0f;
            for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                const float mp = residency_->dcp_host_lse_staging[p][lse_idx];
                w[p] = std::isfinite(mp) ? std::exp(mp - mg) : 0.0f;
                denom += w[p];
            }
            const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
            const std::size_t o_base = lse_idx * head_dim;
            for (std::uint32_t d = 0u; d < head_dim; ++d) {
                float acc = 0.0f;
                for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                    acc += w[p] * residency_->dcp_host_o_staging[p][o_base + d];
                }
                dst[d] = host_f32_to_bf16(acc * inv_denom);
            }
        }
    }
    if (hipMemcpyAsync(out_local_bf16, merged.data(), merged.size() * sizeof(bf16_t),
                       hipMemcpyHostToDevice, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_lse H2D failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_lse aborted", __FILE__, __LINE__);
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
