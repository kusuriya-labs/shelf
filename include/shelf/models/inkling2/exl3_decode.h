#pragma once

#include <shelf/models/inkling2/decode_ops.h>

#include <array>
#include <cstdint>

namespace shelf::inkling2::exl3_decode {

inline constexpr int max_tasks = 8;

// One 4 bpw mul24 projection of a single token. expert, when set, is a device-side expert id that
// selects the plane at base + id * stride (strides in elements of the pointed type).
struct Task {
    const bf16_t* x;
    const std::uint16_t *suh, *svh;
    const std::uint32_t* trellis;
    const int* expert;
    std::uint64_t trellis_stride, suh_stride, svh_stride;
    float* partial;
    float* out;
    int n, k, splits;
    float cap;
};

struct Tasks {
    std::array<Task, max_tasks> item;
    int count = 0;
    void add(const Task& task) { item[count++] = task; }
};

// Rotate, quantize and multiply in one launch; every block rotates only its own K split.
// k_major selects the expert (canonical K-tile) layout, otherwise the dense N-major layout.
hipError_t gemm(const Tasks& tasks, bool k_major, hipStream_t stream);
// Sum of the K splits, output rotation, BF16 rounding (or soft cap) into task.out.
hipError_t project(const Tasks& tasks, hipStream_t stream);
// Same, followed by the short convolution of the attention output; writes the single task's out.
hipError_t project_conv(const Tasks& tasks, decode_ops::Conv conv, hipStream_t stream);
// Gate/up rows alternate. active[slot][pair] = routing weight * SwiGLU(gate, up).
hipError_t project_swiglu(const Tasks& tasks, const float* routes, bf16_t* active, float gate_cap, float up_cap,
                          hipStream_t stream);
// Sums the top-k expert outputs in slot order, applies the MLP short convolution and the residual.
hipError_t project_combine(const Tasks& tasks, decode_ops::ExpertTail tail, hipStream_t stream);

}
