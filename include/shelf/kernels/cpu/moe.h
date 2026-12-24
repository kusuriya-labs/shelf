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
