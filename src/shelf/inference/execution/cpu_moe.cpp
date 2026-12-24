#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <system_error>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/kernels/fused/moe/router.h>

namespace shelf::execution {
namespace {
using Clock = std::chrono::steady_clock;

Status checked(hipError_t e, const char* operation) {
    return e == hipSuccess ? Status::make_ok()
                           : Status::hip_error(operation, hipGetErrorString(e), __FILE__, __LINE__);
}

uint32_t load(const uint32_t& v) { return __atomic_load_n(&v, __ATOMIC_ACQUIRE); }
void store(uint32_t& v, uint32_t x) { __atomic_store_n(&v, x, __ATOMIC_RELEASE); }

size_t align(size_t x) { return (x + 63) & ~size_t(63); }

}

CpuMoe::CpuMoe(unsigned threads, std::vector<int> pinned_cpus, int coord_cpu)
    : engine_(threads, std::move(pinned_cpus)), coord_cpu_(coord_cpu) {
    const char* penv = std::getenv("SHELF_CPU_MOE_PROFILE");
    profile_ = (penv && std::strcmp(penv, "1") == 0);
    set_split_policy(0.25f, 32u);
}
void CpuMoe::warm_up() {
    engine_.warm_up();
    if (coordinator_.joinable()) {
        while (!coord_ready_.load(std::memory_order_acquire))
            _mm_pause();
    }
}
CpuMoe::~CpuMoe() { (void)shutdown(); }

void CpuMoe::set_split_policy(float gpu_share, unsigned gpu_min_rows) {
    gpu_share_ = std::clamp(gpu_share, 0.f, 1.f);
    gpu_min_rows_ = std::max(gpu_min_rows, 1u);
}

Status CpuMoe::shutdown() {
    auto drained = Status::make_ok();
    if (coordinator_.joinable()) {
        // 再生中の Graph や一部だけ投入された層が mapped 領域を使い終えるまで応答を続ける。
        drained = checked(hipDeviceSynchronize(), "CPU MoE shutdown synchronize");
        stop_.store(true, std::memory_order_release);
        coordinator_.join();
    }
    if (calls_) {
        const double eff_gbps = cpu_ms_ > 1e-6 ? (double(weight_bytes_) / 1e9) / (cpu_ms_ * 1e-3) : 0.0;
        std::fprintf(stderr,
                     "CPU_MOE_PROFILE isa=%s threads=%u coord_cpu=%d layers=%llu cold_routes=%llu cpu_ms=%.3f "
                     "gap_ms=%.3f gpu_overlap_ms=%.3f gpu_wait_ms=%.3f gpu_serial_ms=%.3f cpu_experts=%llu "
                     "gpu_experts=%llu weight_mb=%.2f eff_gbps=%.2f gpu_share=%.3f\n",
                     engine_.isa_name(), engine_.threads(), coord_cpu_, calls_, cold_routes_, cpu_ms_, gap_ms_,
                     bell_ ? bell_->overlap_ticks * 1e-5 : 0., bell_ ? bell_->wait_ticks * 1e-5 : 0.,
                     bell_ ? bell_->serial_ticks * 1e-5 : 0., cpu_experts_, gpu_experts_,
                     double(weight_bytes_) / (1024.0 * 1024.0), eff_gbps, gpu_share_);
        calls_ = cold_routes_ = cpu_experts_ = gpu_experts_ = weight_bytes_ = 0;
        cpu_ms_ = gap_ms_ = 0;
    }
    auto st = checked(buffer_ ? hipHostFree(buffer_) : hipSuccess, "CPU MoE doorbell release");
    buffer_ = nullptr;
    bell_ = nullptr;
    weighted_picks_ = nullptr;
    auto released = checked(counter_ ? hipFree(counter_) : hipSuccess, "CPU MoE device release");
    counter_ = nullptr;
    device_slots_ = nullptr;
    if (!drained.ok()) return drained;
    if (!st.ok()) return st;
    return released.ok() ? status() : released;
}

Status CpuMoe::initialize(unsigned hidden, unsigned pick_rows, unsigned pick_count) {
    if (!hidden || hidden % 128 || buffer_ || pick_rows > max_rows ||
        pick_count > kernel::kMoeRouterMaxTopK || bool(pick_rows) != bool(pick_count))
        return Status::invalid_argument("CPU MoE initialization", __FILE__, __LINE__);
    constexpr size_t experts = kernel::kMoeRouterMaxExperts;
    const size_t elems = size_t(max_rows) * hidden, picks = size_t(max_rows) * kernel::kMoeRouterMaxTopK;
    const size_t offsets[] = {align(sizeof(kernel::CpuMoeBell)), align(elems * 2), align(picks * 4),
                              align(picks * 4), align(experts * 4), align(experts * 4), align(elems * 4)};
    size_t bytes = size_t(pick_rows) * pick_count * hidden * sizeof(uint16_t);
    for (size_t o : offsets)
        bytes += o;
    auto st = checked(hipHostMalloc(&buffer_, bytes, hipHostMallocMapped | hipHostMallocCoherent),
                      "CPU MoE doorbell");
    if (!st.ok())
        return st;
    std::memset(buffer_, 0, bytes);
    auto* p = static_cast<char*>(buffer_);
    bell_ = reinterpret_cast<kernel::CpuMoeBell*>(p);
    input_ = reinterpret_cast<uint16_t*>(p += offsets[0]);
    ids_ = reinterpret_cast<int32_t*>(p += offsets[1]);
    weights_ = reinterpret_cast<float*>(p += offsets[2]);
    slots_ = reinterpret_cast<int32_t*>(p += offsets[3]);
    take_ = reinterpret_cast<int32_t*>(p += offsets[4]);
    output_ = reinterpret_cast<float*>(p += offsets[5]);
    pick_rows_ = pick_rows;
    pick_count_ = pick_count;
    if (pick_rows)
        weighted_picks_ = reinterpret_cast<uint16_t*>(p + offsets[6]);
    void* device = nullptr;
    st = checked(hipMalloc(&device, 64 + experts * 4), "CPU MoE device state");
    if (!st.ok())
        return st;
    counter_ = static_cast<uint32_t*>(device);
    device_slots_ = reinterpret_cast<int32_t*>(static_cast<char*>(device) + 64);
    st = checked(hipMemset(device, 0, 64 + experts * 4), "CPU MoE device state");
    if (!st.ok())
        return st;
    hidden_ = hidden;
    // ワーカーが確保失敗を通知する経路では、新たな文字列を確保しない。
    error_ = Status::insufficient_memory("CPU MoE workspace", __FILE__, __LINE__);
    failed_.store(false, std::memory_order_relaxed);
    job_count_.store(0, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_relaxed);
    try {
        coordinator_ = std::thread([this] { worker_loop(); });
    } catch (const std::system_error& error) {
        return Status::invalid_state(error.what(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<unsigned> CpuMoe::job(const runtime::WeightSlot& gate, const runtime::WeightSlot& up,
                             const runtime::WeightSlot& down) {
    if (gate.cols != hidden_ || !gate.experts || gate.experts > kernel::kMoeRouterMaxExperts ||
        up.experts != gate.experts || down.experts != gate.experts)
        return Status::invalid_argument("CPU MoE job geometry", __FILE__, __LINE__);
    const unsigned count = job_count_.load(std::memory_order_acquire);
    for (unsigned i = 0; i < count; ++i)
        if (jobs_[i].planes.gate.tiles == gate.payload.exl3.codes)
            return i;
    if (count == max_jobs)
        return Status::invalid_state("CPU MoE job table is full", __FILE__, __LINE__);
    auto matrix = [](const runtime::WeightSlot& w) -> cpu_moe::Matrix {
        return {static_cast<const uint16_t*>(w.payload.exl3.codes),
                static_cast<const uint16_t*>(w.payload.exl3.suh),
                static_cast<const uint16_t*>(w.payload.exl3.svh),
                w.rows,
                w.cols,
                w.payload.exl3.ka};
    };
    jobs_[count] = {{matrix(gate), matrix(up), matrix(down)}, gate.experts, 0.f};
    job_count_.store(count + 1, std::memory_order_release);
    return count;
}

Result<unsigned> CpuMoe::job(const cpu_moe::Expert& planes, unsigned host_slots, float swiglu_limit) {
    if (planes.gate.k != hidden_ || !host_slots || host_slots > kernel::kMoeRouterMaxExperts ||
        !planes.gate.tiles || !planes.up.tiles || !planes.down.tiles)
        return Status::invalid_argument("CPU MoE job geometry", __FILE__, __LINE__);
    const unsigned count = job_count_.load(std::memory_order_acquire);
    for (unsigned i = 0; i < count; ++i)
        if (jobs_[i].planes.gate.tiles == planes.gate.tiles)
            return i;
    if (count == max_jobs)
        return Status::invalid_state("CPU MoE job table is full", __FILE__, __LINE__);
    jobs_[count] = {planes, host_slots, swiglu_limit, false, 0.f};
    job_count_.store(count + 1, std::memory_order_release);
    return count;
}

Result<unsigned> CpuMoe::job_two_matrix(const cpu_moe::Matrix& w1, const cpu_moe::Matrix& w2,
                                        unsigned host_slots, float clamp_scale) {
    if (w1.k != hidden_ || !host_slots || host_slots > kernel::kMoeRouterMaxExperts ||
        !w1.tiles || !w2.tiles || !(clamp_scale > 0.f))
        return Status::invalid_argument("CPU MoE 2-matrix job geometry", __FILE__, __LINE__);
    const unsigned count = job_count_.load(std::memory_order_acquire);
    for (unsigned i = 0; i < count; ++i)
        if (jobs_[i].two_matrix && jobs_[i].planes.gate.tiles == w1.tiles)
            return i;
    if (count == max_jobs)
        return Status::invalid_state("CPU MoE job table is full", __FILE__, __LINE__);
    jobs_[count] = {{w1, cpu_moe::Matrix{}, w2}, host_slots, 0.f, true, clamp_scale};
    job_count_.store(count + 1, std::memory_order_release);
    return count;
}

Status CpuMoe::status() const {
    return failed_.load(std::memory_order_acquire) ? error_ : Status::make_ok();
}

Status CpuMoe::publish(unsigned job, bool split, unsigned tokens, unsigned top_k, unsigned experts,
                       unsigned hidden, const void* input, unsigned stride, const int32_t* ids,
                       const float* weights, const int32_t* slots, hipStream_t stream) {
    auto st = status();
    if (!st.ok())
        return st;
    if (!bell_ || job >= job_count_.load(std::memory_order_acquire) || !tokens || tokens > max_rows ||
        (weighted_picks_ && (tokens > pick_rows_ || top_k != pick_count_)) ||
        hidden != hidden_ || !top_k || top_k > kernel::kMoeRouterMaxTopK || !experts ||
        experts > kernel::kMoeRouterMaxExperts)
        return Status::invalid_state("CPU MoE publish shape", __FILE__, __LINE__);
    kernel::CpuMoePublishArgs a{bell_,   counter_, input_, static_cast<const uint16_t*>(input),
                                stride,  hidden,   tokens, ids_,
                                ids,     weights_, weights, top_k,
                                slots_,  slots,    experts, job,
                                split ? 1u : 0u};
    return checked(kernel::launch_cpu_moe_publish(a, stream), "CPU MoE publish");
}

Status CpuMoe::split(const uint32_t* miss_slot, uint32_t* miss_rows, const uint32_t* miss_count,
                     const int32_t* slots, unsigned experts, hipStream_t stream) {
    return checked(kernel::launch_cpu_moe_split(bell_, take_, miss_slot, miss_rows, miss_count, slots,
                                                device_slots_, experts, stream),
                   "CPU MoE split");
}

Status CpuMoe::split(const int32_t* slots, unsigned experts, hipStream_t stream) {
    uint32_t* zero = counter_ + 1;
    return checked(kernel::launch_cpu_moe_split(bell_, take_, zero, zero, zero, slots,
                                                device_slots_, experts, stream),
                   "CPU MoE split");
}

Status CpuMoe::wait(hipStream_t stream) {
    return checked(kernel::launch_cpu_moe_wait(bell_, stream), "CPU MoE wait");
}

Status CpuMoe::drain(hipStream_t stream) {
    // GPU の書き込みが終わった時点の request だけを待つ。GPU エラーなら新しい通知は待たない。
    auto st = checked(hipStreamSynchronize(stream), "CPU MoE stream drain");
    if (!st.ok()) return st;
    const uint32_t ticket = load(bell_->request);
    while (load(bell_->done) != ticket)
        std::this_thread::yield();
    return status();
}

void CpuMoe::worker_loop() {
    if (coord_cpu_ >= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(coord_cpu_, &mask);
        pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
    }
    coord_ready_.store(true, std::memory_order_release);
    uint32_t seen = 0;  // initialize が設定した初期値。起床時には最初の要求が届いている場合がある。
    auto idle_since = Clock::now();
    auto last_done = Clock::time_point{};
    for (;;) {
        const uint32_t ticket = load(bell_->request);
        if (ticket != seen) {
            seen = ticket;
            if (profile_ && last_done != Clock::time_point{}) {
                const double gap = std::chrono::duration<double, std::milli>(Clock::now() - last_done).count();
                if (gap < 50)
                    gap_ms_ += gap;
            }
            if (!failed_.load(std::memory_order_relaxed)) {
                try {
                    auto st = serve(ticket);
                    if (!st.ok()) {
                        error_ = std::move(st);
                        failed_.store(true, std::memory_order_release);
                    }
                } catch (const std::bad_alloc&) {
                    failed_.store(true, std::memory_order_release);
                }
                if (failed_.load(std::memory_order_relaxed))
                    std::fprintf(stderr, "CPU MoE: %s\n", error_.message().c_str());
            }
            // 再生中の後続層は止められない。故障したエンジンを再使用せず、待機中の GPU に応答する。
            if (failed_.load(std::memory_order_relaxed)) {
                const unsigned tokens = std::min(bell_->tokens, max_rows);
                std::fill_n(output_, size_t(tokens) * hidden_, 0.f);
                if (weighted_picks_)
                    std::fill_n(weighted_picks_, size_t(std::min(tokens, pick_rows_)) * pick_count_ * hidden_, 0);
                if (load(bell_->split) != ticket) {
                    std::fill_n(take_, kernel::kMoeRouterMaxExperts, 0);
                    store(bell_->split, ticket);
                }
            }
            store(bell_->done, ticket);
            idle_since = last_done = Clock::now();
            continue;
        }
        if (stop_.load(std::memory_order_acquire) && load(bell_->request) == seen)
            return;
        // decode の層間・トークン間は数百 µs 以内なのでスピンで受け、無負荷が 5 ms 続いたら低頻度ポーリングへ落とす。
        if (Clock::now() - idle_since < std::chrono::milliseconds(5)) {
            for (int s = 0; s < 64; ++s)
                _mm_pause();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }
}

unsigned CpuMoe::plan_split(unsigned host_slots) {
    rows_.assign(host_slots, 0);
    for (const auto& r : routes_)
        ++rows_[r.expert];
    order_.clear();
    unsigned unique = 0;
    for (unsigned s = 0; s < host_slots; ++s) {
        unique += rows_[s] != 0;
        if (rows_[s] >= gpu_min_rows_)
            order_.push_back(s);
    }
    std::sort(order_.begin(), order_.end(),
              [&](unsigned a, unsigned b) { return rows_[a] != rows_[b] ? rows_[a] > rows_[b] : a < b; });
    order_.resize(std::min<size_t>(order_.size(), size_t(gpu_share_ * float(unique))));
    std::fill_n(take_, host_slots, 0);
    for (unsigned s : order_)
        take_[s] = 1;
    cpu_routes_.clear();
    for (const auto& r : routes_)
        if (!take_[r.expert])
            cpu_routes_.push_back(r);
    return order_.size();
}

Status CpuMoe::serve(uint32_t ticket) {
    const auto start = profile_ ? Clock::now() : Clock::time_point{};
    const unsigned job = bell_->job, tokens = bell_->tokens, top_k = bell_->top_k, experts = bell_->experts;
    const bool split = bell_->split_mode != 0;
    if (job >= job_count_.load(std::memory_order_acquire) || !tokens || tokens > max_rows || !top_k ||
        top_k > kernel::kMoeRouterMaxTopK || !experts || experts > kernel::kMoeRouterMaxExperts)
        return Status::invalid_state("CPU MoE doorbell request", __FILE__, __LINE__);
    const Job& j = jobs_[job];
    routes_.clear();
    for (unsigned i = 0; i < tokens * top_k; ++i) {
        const int32_t id = ids_[i];
        if (id < 0 || unsigned(id) >= experts)
            return Status::invalid_state("CPU MoE router ID", __FILE__, __LINE__);
        const int32_t slot = slots_[id];
        if (slot < 0) {
            const auto cold = unsigned(-1 - slot);
            if (cold >= j.host_slots)
                return Status::invalid_state("CPU MoE host slot", __FILE__, __LINE__);
            routes_.push_back({cold, i / top_k, weights_[i], i % top_k});
        }
    }
    std::sort(routes_.begin(), routes_.end(), [](const auto& a, const auto& b) {
        return a.expert != b.expert ? a.expert < b.expert : a.token < b.token;
    });
    unsigned gpu = 0;
    const auto* routes = &routes_;
    if (split) {
        gpu = plan_split(j.host_slots);
        routes = &cpu_routes_;
    }
    store(bell_->split, ticket);
    auto st = j.two_matrix
                  ? engine_.run_two_matrix(j.planes.gate, j.planes.down, j.host_slots, routes->data(),
                                           routes->size(), input_, tokens, output_, j.clamp_scale,
                                           weighted_picks_, top_k)
                  : engine_.run(j.planes, j.host_slots, routes->data(), routes->size(), input_, tokens,
                                output_, j.swiglu_limit, weighted_picks_, top_k);
    if (profile_ && st.ok()) {
        ++calls_;
        cold_routes_ += routes->size();
        gpu_experts_ += gpu;
        unsigned long long uniq = 0;
        for (size_t i = 0; i < routes->size(); ++i)
            uniq += i == 0 || (*routes)[i - 1].expert != (*routes)[i].expert;
        cpu_experts_ += uniq;
        auto mbytes = [](const cpu_moe::Matrix& m) -> unsigned long long {
            if (!m.tiles) return 0;
            const unsigned r = m.rate_x2 ? m.rate_x2 : m.bits * 2u;
            return (unsigned long long)(m.n) * m.k * r / 16ULL + (unsigned long long)(m.k + m.n) * 2ULL;
        };
        const unsigned long long per_exp = mbytes(j.planes.gate) + (j.two_matrix ? 0ULL : mbytes(j.planes.up)) + mbytes(j.planes.down);
        weight_bytes_ += uniq * per_exp;
        cpu_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    return st;
}
}
