#include "shelf/kernels/fused/qwen4_35b/detail/common_device.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using namespace shelf::kernel;

template <bool kEp2>
__global__ void group_routes(Qwen4_35bVerifyCtrl* ctrl, uint32_t rows, uint32_t begin) {
    __shared__ Qwen4VerifyRoutes routes;
    group_verify_routes<kEp2>(*ctrl, routes, rows, begin, kEp2 ? kE / 2u : kE, threadIdx.x);
}

void check_hip(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

bool check_routes(Qwen4_35bVerifyCtrl* device, uint32_t rows, uint32_t begin,
                  bool ep2, uint32_t row_step) {
    Qwen4_35bVerifyCtrl expected{};
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t k = 0; k < kTopK; ++k) {
            expected.sel_expert[m][k] = (m * row_step + k) % kE;
        }
    }
    check_hip(hipMemcpy(device, &expected, sizeof(expected), hipMemcpyHostToDevice));
    if (ep2) group_routes<true><<<1u, kThreads>>>(device, rows, begin);
    else group_routes<false><<<1u, kThreads>>>(device, rows, begin);

    std::array<int, kE> rank;
    rank.fill(-1);
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t k = 0; k < kTopK; ++k) {
            const uint32_t eid = static_cast<uint32_t>(expected.sel_expert[m][k]) - begin;
            if (ep2 && eid >= kE / 2u) continue;
            if (rank[eid] < 0) {
                rank[eid] = static_cast<int>(expected.unique_count++);
                expected.unique_expert_id[rank[eid]] = static_cast<int32_t>(eid);
            }
            const uint32_t pos = expected.unique_pair_count[rank[eid]]++;
            expected.unique_pair_m[rank[eid]][pos] = static_cast<uint8_t>(m);
            expected.unique_pair_k[rank[eid]][pos] = static_cast<uint8_t>(k);
        }
    }
    Qwen4_35bVerifyCtrl actual{};
    check_hip(hipMemcpy(&actual, device, sizeof(actual), hipMemcpyDeviceToHost));
    return std::memcmp(&expected, &actual, sizeof(expected)) == 0;
}

}

int main() {
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && devices == 0)) return 77;
    check_hip(status);
    Qwen4_35bVerifyCtrl* device = nullptr;
    check_hip(hipMalloc(&device, sizeof(*device)));
    for (uint32_t rows = 1; rows <= kQwen4_35bVerifyMaxM; ++rows) {
        for (uint32_t row_step : {0u, 8u, 67u}) {
            for (uint32_t shard : {0u, 1u, 2u}) {
                const uint32_t begin = shard == 2u ? kE / 2u : 0u;
                if (!check_routes(device, rows, begin, shard != 0u, row_step)) {
                    std::fprintf(stderr, "rows=%u step=%u shard=%u\n", rows, row_step, shard);
                    return 1;
                }
            }
        }
    }
    check_hip(hipFree(device));
    return 0;
}
