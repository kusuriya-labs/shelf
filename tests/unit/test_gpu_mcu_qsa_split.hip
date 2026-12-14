#define SHELF_GPU_MCU_HSACO 1
#include <shelf/quantization/codec/e4m3_detail.h>
#include <hip/hip_fp8.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
#include "shelf/kernels/fused/qwen4_35b/detail/common_device.h"
#include "shelf/kernels/fused/qwen4_35b/detail/mcu_qsa_batch.h"
#include "support/test_harness.h"

#include <algorithm>
#include <array>
#include <vector>

namespace {

using namespace shelf::kernel;
constexpr uint32_t kCap = kQwen4_35bIdxTopK + 1u;
constexpr uint32_t kGuard = 0xdeadbeefu;

__global__ __launch_bounds__(256) void select_blocks(uint32_t* out, uint32_t visible, uint32_t limit) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < visible; i += blockDim.x) out[kCap + 2u + i] = i;
    __syncthreads();
    qsa_cta_local_topk_fast<true>(out + kCap + 2u, visible, visible, limit, kQwen4_35bIdxTopK,
                       out + 1u, out, s, tid);
}

namespace mcu = shelf::runtime::gpu_mcu;

void check_residency(shelf_test::TestContext& ctx, mcu::GpuMcuWorkerImage image,
                     std::initializer_list<const char*> names) {
    hipModule_t module = nullptr;
    if (!ctx.check(hipModuleLoadData(&module, image.data) == hipSuccess, "load embedded worker")) return;
    for (const char* name : names) {
        hipFunction_t kernel = nullptr;
        if (!ctx.check(hipModuleGetFunction(&kernel, module, name) == hipSuccess, "find worker")) continue;
        int blocks = 0;
        const auto rc = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kThreads, 0u);
        std::printf("%s blocks_per_wgp=%d grid=%u\n", name, blocks, kGrid);
        ctx.check(rc == hipSuccess && blocks > 0 && 31u * static_cast<uint32_t>(blocks) >= kGrid,
                  "grid fits the worker partition");
    }
    ctx.check(hipModuleUnload(module) == hipSuccess, "unload embedded worker");
}

bool check_splits(uint32_t batch, uint32_t grid) {
    const uint32_t groups = batch * 2u;
    std::vector<uint32_t> next(groups);
    std::vector<unsigned> fixed(groups * kQwen4_35bAttnSplits);
    for (uint32_t cta = 0; cta < grid; ++cta) {
        const auto r = qsa_phys_split(groups, cta, grid);
        if (r.group >= groups || r.split != next[r.group]++ ||
            r.splits != grid / groups + (r.group < grid % groups) || r.split >= r.splits)
            return false;
        for (uint32_t sp = r.split; sp < kQwen4_35bAttnSplits; sp += r.splits) {
            ++fixed[r.group * kQwen4_35bAttnSplits + sp];
        }
    }
    if (!std::all_of(fixed.begin(), fixed.end(), [](unsigned n) { return n == 1u; })) return false;
    for (uint32_t g = 0; g < groups; ++g) {
        if (next[g] != grid / groups + (g < grid % groups)) return false;
    }
    return true;
}

}

int main() {
    static_assert(kGrid == kQwen4_35bGrid && kQwen4_35bAttnSplits == 64u && kCap == 513u);
    shelf_test::TestContext ctx;
    for (uint32_t batch = 1u; batch <= kQwen4_35bVerifyQsaTileM; ++batch)
        for (uint32_t grid : {124u, kGrid})
            ctx.check(check_splits(batch, grid), "each attention partial has one writer");
    for (uint32_t splits = 1; splits <= kGrid; ++splits) {
        for (uint32_t n = 0; n <= kCap; ++n) {
            uint32_t next = 0;
            for (uint32_t vs = 0; vs < splits; ++vs) {
                const uint32_t begin = vs * n / splits;
                const uint32_t end = (vs + 1u) * n / splits;
                if (begin != next || end < begin || end > n) return 1;
                next = end;
            }
            if (next != n) return 1;
        }
    }
    for (uint32_t start : {0u, 2048u, 8192u, 1048572u}) {
        for (uint32_t tail = 0u; tail <= 5u; ++tail)
            ctx.check(mcu_qsa_cells(start + tail, start, 4u) == std::min(tail, 4u), "last block");
        if (start) ctx.check(mcu_qsa_cells(start - 1u, start, 4u) == 0u, "invisible block");
    }
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    check_residency(ctx, mcu::gpu_mcu_qwen4_verify_image(),
                    {mcu::kGpuMcuQwen4VerifyRotG4G124Symbol, mcu::kGpuMcuQwen4VerifyBf16G124Symbol,
                     mcu::kGpuMcuQwen4VerifyFp8G124Symbol});
    check_residency(ctx, mcu::gpu_mcu_qwen4_mtp_draft_image(), {mcu::kGpuMcuQwen4MtpDraftFp8Symbol});
    uint32_t* dev = nullptr;
    std::array<uint32_t, kCap + 2u> out{};
    if (hipMalloc(&dev, sizeof(out) + 2048u * sizeof(uint32_t)) != hipSuccess) return 1;
    for (uint32_t visible : {513u, 514u, 1025u, 2048u}) {
        for (uint32_t extra : {0u, 1u}) {
            out.fill(kGuard);
            if (!ctx.check(hipMemcpy(dev, out.data(), sizeof(out), hipMemcpyHostToDevice) == hipSuccess,
                           "initialize selection")) break;
            select_blocks<<<1, 256>>>(dev, visible, visible + extra);
            if (!ctx.check(hipMemcpy(out.data(), dev, sizeof(out), hipMemcpyDeviceToHost) == hipSuccess,
                           "copy selection")) break;
            ctx.check(out[0] == kQwen4_35bIdxTopK + extra, "selected count");
            for (uint32_t j = 0; j < kQwen4_35bIdxTopK; ++j)
                ctx.check(out[1u + j] == visible - kQwen4_35bIdxTopK + j, "selected block");
            ctx.check(out[kCap] == (extra ? visible : kGuard), "optional partial block");
            ctx.check(out[kCap + 1u] == kGuard, "selection guard intact");
        }
    }
    ctx.check(hipFree(dev) == hipSuccess, "free selection");
    return ctx.finish("test_gpu_mcu_qsa_split");
}
