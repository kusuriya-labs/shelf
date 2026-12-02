#pragma once

#include <cstdint>
#include <memory>
#include <shelf/core/status.h>

namespace shelf::cpu_moe {

struct Matrix {
    const std::uint16_t* tiles;
    const std::uint16_t* suh;
    const std::uint16_t* svh;
    unsigned n;
    unsigned k;
    unsigned bits;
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
};

class Engine {
  public:
    explicit Engine(unsigned threads);
    ~Engine();
    Status run(const Expert& planes, unsigned expert_count, const Route* routes, unsigned count,
               const std::uint16_t* input, unsigned tokens, float* output);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
