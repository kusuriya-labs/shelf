#pragma once

#include <array>
#include <atomic>
#include <hip/hip_runtime.h>
#include <shelf/core/status.h>
#include <shelf/kernels/cpu/moe.h>
#include <shelf/kernels/fused/moe/cpu_doorbell.h>
#include <shelf/runtime/execution/weight_table.h>
#include <thread>
#include <vector>

namespace shelf::execution {

// GPU と CPU の受け渡しは mapped-pinned の Doorbell だけで行う。層ごとのホスト同期・
// hipMemcpy・hipEvent を持たないため、decode / verify の HIP Graph にそのまま入る。
// コーディネータスレッドは request をスピン待ちして CPU 側コールド expert を計算し、done を書く。
// split モード（prefill）では、ルート数の多いホスト expert を GPU のゼロコピー経路へ回し、
// 残りを CPU が並行して処理する。
class CpuMoe {
  public:
    explicit CpuMoe(unsigned threads, std::vector<int> pinned_cpus = {}, int coord_cpu = -1);
    ~CpuMoe();
    static constexpr unsigned max_rows = 4096;
    static constexpr unsigned decode_rows = 8;
    static constexpr unsigned max_jobs = 512;
    Status initialize(unsigned hidden, unsigned pick_rows = 0, unsigned pick_count = 0);
    Status shutdown();
    void warm_up();
    const char* isa_name() const { return engine_.isa_name(); }
    Result<unsigned> job(const runtime::WeightSlot& gate, const runtime::WeightSlot& up,
                         const runtime::WeightSlot& down);
    Result<unsigned> job(const cpu_moe::Expert& planes, unsigned host_slots, float swiglu_limit = 0.f);
    Result<unsigned> job_two_matrix(const cpu_moe::Matrix& w1, const cpu_moe::Matrix& w2,
                                    unsigned host_slots, float clamp_scale = 16.f);
    Status publish(unsigned job, bool split, unsigned tokens, unsigned top_k, unsigned experts,
                   unsigned hidden, const void* input, unsigned stride, const int32_t* ids,
                   const float* weights, const int32_t* slots, hipStream_t stream);
    Status split(const uint32_t* miss_slot, uint32_t* miss_rows, const uint32_t* miss_count,
                 const int32_t* slots, unsigned experts, hipStream_t stream);
    Status split(const int32_t* slots, unsigned experts, hipStream_t stream);
    Status wait(hipStream_t stream);
    Status drain(hipStream_t stream);
    Status status() const;
    float* output() const { return output_; }
    const uint16_t* weighted_picks() const { return weighted_picks_; }
    const int32_t* split_slots() const { return device_slots_; }
    // GPU へ回すホスト expert の上限（コールド expert 数に対する比率）と、GPU へ回す最小ルート数。
    void set_split_policy(float gpu_share, unsigned gpu_min_rows);

  private:
    struct Job {
        cpu_moe::Expert planes{};
        unsigned host_slots = 0;
        float swiglu_limit = 0.f;
        bool two_matrix = false;
        float clamp_scale = 0.f;
    };
    void worker_loop();
    Status serve(uint32_t ticket);
    unsigned plan_split(unsigned host_slots);

    cpu_moe::Engine engine_;
    int coord_cpu_ = -1;
    std::atomic<bool> coord_ready_{false};
    std::thread coordinator_;
    std::atomic<bool> stop_{false};
    std::array<Job, max_jobs> jobs_{};
    std::atomic<unsigned> job_count_{0};
    mutable std::atomic<bool> failed_{false};
    Status error_ = Status::make_ok();
    std::vector<cpu_moe::Route> routes_, cpu_routes_;
    std::vector<unsigned> rows_, order_;
    float gpu_share_ = 0.25f;
    unsigned gpu_min_rows_ = 32;
    bool profile_{};
    unsigned long long calls_{}, cold_routes_{}, gpu_experts_{}, cpu_experts_{}, weight_bytes_{};
    double cpu_ms_{}, gap_ms_{};

    void* buffer_{};
    uint32_t* counter_{};
    int32_t* device_slots_{};
    unsigned hidden_{};
    kernel::CpuMoeBell* bell_{};
    uint16_t* input_{};
    int32_t* ids_{};
    float* weights_{};
    int32_t* slots_{};
    int32_t* take_{};
    float* output_{};
    uint16_t* weighted_picks_{};
    unsigned pick_rows_{}, pick_count_{};
};

}
