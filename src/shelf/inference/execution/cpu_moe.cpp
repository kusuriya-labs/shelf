#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/kernels/fused/moe/router.h>

namespace shelf::execution {
namespace {
Status checked(hipError_t e, const char* operation) {
    return e == hipSuccess ? Status::make_ok()
                           : Status::hip_error(operation, hipGetErrorString(e), __FILE__, __LINE__);
}
}
CpuMoe::CpuMoe(unsigned threads) : engine_(threads) {
    const char* setting = std::getenv("SHELF_MOE_CPU_PROFILE");
    profile_ = setting && std::strcmp(setting, "1") == 0;
}
CpuMoe::~CpuMoe() { (void)shutdown(); }

void CpuMoe::wait_for_job() {
    while (job_.load(std::memory_order_acquire) == Job::Running)
        job_.wait(Job::Running);
}

Status CpuMoe::shutdown() {
    if (coordinator_.joinable()) {
        wait_for_job();
        job_.store(Job::Stop, std::memory_order_release);
        job_.notify_one();
        coordinator_.join();
    }
    auto st = checked(ready_ ? hipEventDestroy(ready_) : hipSuccess, "CPU MoE event release");
    ready_ = nullptr;
    if (gpu_done_) {
        auto s = checked(hipEventDestroy(gpu_done_), "CPU MoE profile event release");
        if (st.ok())
            st = s;
        gpu_done_ = nullptr;
    }
    if (calls_) {
        std::fprintf(stderr,
                     "CPU_MOE_PROFILE layers=%llu cold_routes=%llu cpu_ms=%.3f gpu_window_ms=%.3f "
                     "overlap_lower_ms=%.3f\n",
                     calls_, cold_routes_, cpu_ms_, gpu_ms_, overlap_ms_);
        calls_ = cold_routes_ = 0;
        cpu_ms_ = gpu_ms_ = overlap_ms_ = 0;
    }
    auto released = checked(buffer_ ? hipHostFree(buffer_) : hipSuccess, "CPU MoE staging release");
    buffer_ = nullptr;
    capacity_ = 0;
    return st.ok() ? released : st;
}

Status CpuMoe::initialize(unsigned hidden) {
    const size_t bytes = size_t(max_rows) * hidden * 6 + max_rows * kernel::kMoeRouterMaxTopK * 8 +
                         kernel::kMoeRouterMaxExperts * 4;
    auto st = checked(hipHostMalloc(&buffer_, bytes, hipHostMallocMapped), "CPU MoE staging");
    if (!st.ok())
        return st;
    st = checked(hipEventCreateWithFlags(&ready_, profile_ ? hipEventDefault : hipEventDisableTiming),
                 "CPU MoE route event");
    if (!st.ok())
        return st;
    if (profile_) {
        st = checked(hipEventCreate(&gpu_done_), "CPU MoE profile event");
        if (!st.ok())
            return st;
    }
    int device = 0;
    st = checked(hipGetDevice(&device), "CPU MoE coordinator device");
    if (!st.ok())
        return st;
    coordinator_ = std::thread([this, device] { worker_loop(device); });
    capacity_ = bytes;
    return Status::make_ok();
}

Status CpuMoe::begin(unsigned tokens, unsigned top_k, unsigned experts, unsigned hidden, const void* input,
                     unsigned stride, const int32_t* ids, const float* weights, const int32_t* slots,
                     hipStream_t stream) {
    wait_for_job();
    collected_ = false;
    tokens_ = tokens;
    top_k_ = top_k;
    experts_ = experts;
    hidden_ = hidden;
    const size_t elems = size_t(tokens) * hidden, picks = size_t(tokens) * top_k;
    const size_t bytes = elems * 6 + picks * 8 + size_t(experts) * 4;
    if (capacity_ < bytes)
        return Status::invalid_state("CPU MoE staging capacity", __FILE__, __LINE__);
    input_ = static_cast<uint16_t*>(buffer_);
    ids_ = reinterpret_cast<int32_t*>(input_ + elems);
    weights_ = reinterpret_cast<float*>(ids_ + picks);
    slots_ = reinterpret_cast<int32_t*>(weights_ + picks);
    output_ = reinterpret_cast<float*>(slots_ + experts);
    hipError_t e = hipMemcpy2DAsync(input_, hidden * 2, input, stride * 2, hidden * 2, tokens,
                                    hipMemcpyDeviceToHost, stream);
    if (e == hipSuccess)
        e = hipMemcpyAsync(ids_, ids, picks * 4, hipMemcpyDeviceToHost, stream);
    if (e == hipSuccess)
        e = hipMemcpyAsync(weights_, weights, picks * 4, hipMemcpyDeviceToHost, stream);
    if (e == hipSuccess)
        e = hipMemcpyAsync(slots_, slots, experts * 4, hipMemcpyDeviceToHost, stream);
    if (profile_)
        window_start_ = std::chrono::steady_clock::now();
    if (e == hipSuccess)
        e = hipEventRecord(ready_, stream);
    if (profile_ && e == hipSuccess)
        e = hipEventSynchronize(ready_);
    return checked(e, "CPU MoE input transfer");
}

void CpuMoe::submit(const runtime::WeightSlot& gate, const runtime::WeightSlot& up,
                    const runtime::WeightSlot& down) {
    auto matrix = [](const runtime::WeightSlot& w) -> cpu_moe::Matrix {
        return {static_cast<const uint16_t*>(w.codes),
                static_cast<const uint16_t*>(w.exl3_suh),
                static_cast<const uint16_t*>(w.exl3_svh),
                w.rows,
                w.cols,
                w.exl3_ka};
    };
    planes_ = {matrix(gate), matrix(up), matrix(down)};
    host_slots_ = gate.experts;
    job_.store(Job::Running, std::memory_order_release);
    job_.notify_one();
}

void CpuMoe::worker_loop(int device) {
    const auto bound = checked(hipSetDevice(device), "CPU MoE coordinator device");
    for (;;) {
        const auto state = job_.load(std::memory_order_acquire);
        if (state == Job::Stop)
            return;
        if (state != Job::Running) {
            job_.wait(state);
            continue;
        }
        try {
            job_status_ = bound.ok() ? collect(host_slots_) : bound;
            if (job_status_.ok()) {
                const auto start =
                    profile_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                job_status_ = engine_.run(planes_, host_slots_, routes_.data(), routes_.size(), input_,
                                          tokens_, output_);
                if (profile_)
                    job_cpu_ms_ =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                            .count();
            }
        } catch (const std::bad_alloc&) {
            job_status_ = Status::insufficient_memory("CPU MoE workspace", __FILE__, __LINE__);
        }
        job_.store(Job::Done, std::memory_order_release);
        job_.notify_one();
    }
}

Status CpuMoe::collect(unsigned host_slots) {
    if (collected_)
        return Status::make_ok();
    auto st = checked(hipEventSynchronize(ready_), "CPU MoE route completion");
    if (!st.ok())
        return st;
    routes_.clear();
    for (unsigned i = 0; i < tokens_ * top_k_; ++i) {
        int32_t id = ids_[i];
        if (id < 0 || static_cast<unsigned>(id) >= experts_)
            return Status::invalid_state("CPU MoE router ID", __FILE__, __LINE__);
        int32_t slot = slots_[id];
        if (slot < 0) {
            auto cold = static_cast<unsigned>(-1 - slot);
            if (cold >= host_slots)
                return Status::invalid_state("CPU MoE host slot", __FILE__, __LINE__);
            routes_.push_back({cold, i / top_k_, weights_[i]});
        }
    }
    std::sort(routes_.begin(), routes_.end(),
              [](const auto& a, const auto& b) { return a.expert < b.expert; });
    collected_ = true;
    return Status::make_ok();
}

Result<bool> CpuMoe::prefer_cpu(unsigned host_slots, unsigned bits) {
    auto st = collect(host_slots);
    if (!st.ok())
        return st;
    unsigned unique = 0;
    for (size_t i = 0; i < routes_.size(); ++i)
        unique += i == 0 || routes_[i - 1].expert != routes_[i].expert;
    return unique && routes_.size() < unique * (bits == 4 ? 24u : 16u);
}

Status CpuMoe::finish(hipStream_t stream) {
    using Clock = std::chrono::steady_clock;
    if (profile_) {
        auto st = checked(hipEventRecord(gpu_done_, stream), "CPU MoE GPU window");
        if (!st.ok())
            return st;
    }
    wait_for_job();
    if (!job_status_.ok())
        return job_status_;
    if (profile_) {
        const double cpu = job_cpu_ms_;
        auto st = checked(hipEventSynchronize(gpu_done_), "CPU MoE profile completion");
        if (!st.ok())
            return st;
        const double wall = std::chrono::duration<double, std::milli>(Clock::now() - window_start_).count();
        float gpu = 0;
        st = checked(hipEventElapsedTime(&gpu, ready_, gpu_done_), "CPU MoE profile elapsed");
        if (!st.ok())
            return st;
        ++calls_;
        cold_routes_ += routes_.size();
        cpu_ms_ += cpu;
        gpu_ms_ += gpu;
        overlap_ms_ += std::clamp(cpu + gpu - wall, 0., std::min(cpu, double(gpu)));
    }
    return Status::make_ok();
}
}
