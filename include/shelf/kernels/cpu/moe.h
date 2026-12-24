#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include <shelf/core/status.h>

namespace shelf::cpu_moe {

struct Matrix {
    const std::uint16_t* tiles;
    const std::uint16_t* suh;
    const std::uint16_t* svh;
    unsigned n;
    unsigned k;
    unsigned bits;
    unsigned rate_x2 = 0;
};

struct Expert {
    Matrix gate;
    Matrix up;
    Matrix down;
};

struct Route {
    unsigned expert;
    unsigned token;
    float weight;
    unsigned pick = 0;
};


// Runtime CPUID check for full AVX-512 ISA required by CPU MoE (F/BW/DQ/VL/VNNI/VBMI).
bool has_avx512_isa();

struct DecodeSplitConfig {
    const char* decode_split_env = nullptr; // SHELF_MISTRAL5_DECODE_SPLIT
    const char* cpu_moe_isa_env = nullptr;  // SHELF_CPU_MOE_ISA
    bool has_avx512 = false;
    unsigned phys_cores = 0;                // detected physical cores (0 if unknown)
    bool topology_ok = true;
    bool contention_detected = false;
};

struct DecodeSplitDecision {
    int mode = 1;               // 0 = cpu, 1 = gpu
    bool explicit_mode = false;
    bool warn_env = false;      // true if auto ON with <12 physical cores or unknown topology
    const char* reason = "default_gpu";
};

// Single source of truth for resolving DECODE_SPLIT mode (0=cpu, 1=gpu).
DecodeSplitDecision resolve_decode_split_mode(const DecodeSplitConfig& cfg);

struct PhysicalCoreInfo {
    int primary_cpu = -1;
    std::vector<int> siblings;
};

struct CpuTopology {
    std::vector<int> allowed_cpus;
    std::vector<PhysicalCoreInfo> physical_cores;
    std::vector<std::vector<PhysicalCoreInfo>> l3_domains;
};

CpuTopology detect_cpu_topology();

struct CpuBusySample {
    bool ok = false;
    double max_busy_pct = 0.0;
    int busiest_cpu = -1;
};

CpuBusySample measure_cpus_busy_pct(const std::vector<int>& cpus, unsigned sample_ms = 100);

class Engine {
  public:
    explicit Engine(unsigned threads, std::vector<int> pinned_cpus = {});
    ~Engine();
    unsigned threads() const;
    void warm_up();
    const char* isa_name() const;
    // routes は expert 昇順であること。同一 expert の全ルートを 1 バッチとして重みを 1 回だけ読む。
    Status run(const Expert& planes, unsigned expert_count, const Route* routes, unsigned count,
               const std::uint16_t* input, unsigned tokens, float* output, float swiglu_limit = 0.f,
               std::uint16_t* weighted_picks = nullptr, unsigned top_k = 0);
    Status run_two_matrix(const Matrix& w1, const Matrix& w2, unsigned expert_count, const Route* routes,
                          unsigned count, const std::uint16_t* input, unsigned tokens, float* output,
                          float clamp_scale = 16.f, std::uint16_t* weighted_picks = nullptr, unsigned top_k = 0);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
