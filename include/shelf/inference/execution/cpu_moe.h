#pragma once

#include <atomic>
#include <chrono>
#include <hip/hip_runtime.h>
#include <shelf/core/status.h>
#include <shelf/kernels/cpu/moe.h>
#include <shelf/runtime/program/program.h>
#include <thread>
#include <vector>

namespace shelf::execution {

class CpuMoe {
  public:
    explicit CpuMoe(unsigned threads);
    ~CpuMoe();
    static constexpr unsigned max_rows = 32;
    Status initialize(unsigned hidden);
    Status shutdown();
    Status begin(unsigned tokens, unsigned top_k, unsigned experts, unsigned hidden, const void* input,
                 unsigned stride, const int32_t* ids, const float* weights, const int32_t* slots,
                 hipStream_t stream);
    Result<bool> prefer_cpu(unsigned host_slots, unsigned bits);
    void submit(const runtime::WeightSlot& gate, const runtime::WeightSlot& up,
                const runtime::WeightSlot& down);
    Status finish(hipStream_t stream);
    float* output() const { return output_; }

  private:
    enum class Job { Idle, Running, Done, Stop };
    void worker_loop(int device);
    void wait_for_job();
    Status collect(unsigned host_slots);
    std::atomic<Job> job_{Job::Idle};
    std::thread coordinator_;
    unsigned host_slots_{};
    Status job_status_ = Status::make_ok();
    double job_cpu_ms_{};
    cpu_moe::Engine engine_;
    bool collected_ = false;
    cpu_moe::Expert planes_{};
    std::vector<cpu_moe::Route> routes_;
    hipEvent_t ready_{}, gpu_done_{};
    bool profile_{};
    unsigned long long calls_{}, cold_routes_{};
    double cpu_ms_{}, gpu_ms_{}, overlap_ms_{};
    std::chrono::steady_clock::time_point window_start_;

    void* buffer_{};
    size_t capacity_{};
    unsigned tokens_{}, top_k_{}, experts_{}, hidden_{};
    uint16_t* input_{};
    int32_t* ids_{};
    float* weights_{};
    int32_t* slots_{};
    float* output_{};
};

}
