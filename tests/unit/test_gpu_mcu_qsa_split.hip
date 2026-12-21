#define SHELF_GPU_MCU_HSACO 1
#include <shelf/quantization/codec/e4m3_detail.h>
#include <hip/hip_fp8.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/models/qwen4/model/mcu_worker_images.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include "shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
#include "shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_qsa_batch.h"
#include "support/test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

__global__ __launch_bounds__(256) void select_blocks_pattern(
    uint32_t* out, uint32_t visible, uint32_t limit, uint32_t mode) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < visible; i += blockDim.x) {
        uint32_t v = i;
        if (mode == 1u) {
            v = (i + kQwen4_35bIdxTopK >= visible) ? 0x01000000u : 0x00000010u;
        } else if (mode == 2u) {
            v = 0u;
        } else if (mode == 3u) {
            v = (i + kQwen4_35bIdxTopK >= visible) ? (0x01000000u + (i & 0xFFu)) : 0x00FFFFFFu;
        }
        out[kCap + 2u + i] = v;
    }
    __syncthreads();
    qsa_cta_local_topk_fast<true>(out + kCap + 2u, visible, visible, limit, kQwen4_35bIdxTopK,
                       out + 1u, out, s, tid);
}

__global__ __launch_bounds__(256) void mtp_step5_rope_kv_barrier_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint8_t* __restrict__ fp8_k_out,
    uint8_t* __restrict__ fp8_v_out,
    float* __restrict__ k_scale_out,
    float* __restrict__ v_scale_out,
    uint32_t total_heads) {
    __shared__ float red[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t grid = gridDim.x;
    for (uint32_t idx = blockIdx.x; idx < total_heads; idx += grid) {
        const float normed = k_in[idx * 256u + tid];
        red[tid] = normed;
        __syncthreads();
        float y = normed;
        if (tid < 64u) {
            const uint32_t pi = tid < 32u ? tid : (tid - 32u);
            const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
            const float c = rope_cos[pi];
            const float sn = rope_sin[pi];
            y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(red[partner], sn))
                          : __fmaf_rn(normed, c, __fmul_rn(red[partner], sn));
        }
        __syncthreads();
        const float kf = y;
        const float vf = v_in[idx * 256u + tid];
        float km = fabsf(kf);
        float vm = fabsf(vf);
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            km = fmaxf(km, __shfl_xor(km, off, 32));
            vm = fmaxf(vm, __shfl_xor(vm, off, 32));
        }
        if (lane == 0u) {
            red[warp] = km;
            red[8u + warp] = vm;
        }
        __syncthreads();
        if (warp == 0u) {
            float bkm = (lane < 8u) ? red[lane] : 0.0f;
            float bvm = (lane < 8u) ? red[8u + lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                bkm = fmaxf(bkm, __shfl_xor(bkm, off, 32));
                bvm = fmaxf(bvm, __shfl_xor(bvm, off, 32));
            }
            if (lane == 0u) {
                red[0] = fmaxf(bkm / 448.0f, 1e-6f);
                red[1] = fmaxf(bvm / 448.0f, 1e-6f);
            }
        }
        __syncthreads();
        const float k_sc = red[0];
        const float v_sc = red[1];
        const __hip_fp8_e4m3 kq(kf / k_sc);
        const __hip_fp8_e4m3 vq(vf / v_sc);
        fp8_k_out[idx * 256u + tid] = kq.__x;
        fp8_v_out[idx * 256u + tid] = vq.__x;
        if (tid == 0u) {
            k_scale_out[idx] = k_sc;
            v_scale_out[idx] = v_sc;
        }
        if (idx + grid < total_heads) {
            __syncthreads();
        }
    }
}

void test_mtp_step5_rope_kv_barrier_determinism(shelf_test::TestContext& ctx) {
    constexpr uint32_t kTotalHeads = 256u;
    constexpr uint32_t kElems = kTotalHeads * 256u;
    std::vector<float> h_k(kElems), h_v(kElems), h_cos(32u), h_sin(32u);
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float theta = 0.07f * static_cast<float>(i + 1u);
        h_cos[i] = std::cos(theta);
        h_sin[i] = std::sin(theta);
    }
    for (uint32_t h = 0u; h < kTotalHeads; ++h) {
        for (uint32_t d = 0u; d < 256u; ++d) {
            const float sign = ((h + d) & 1u) ? -1.0f : 1.0f;
            h_k[h * 256u + d] = sign * (0.25f + static_cast<float>((h * 13u + d * 7u) % 97u) * 0.11f);
            h_v[h * 256u + d] = -sign * (0.50f + static_cast<float>((h * 19u + d * 5u) % 89u) * 0.13f);
        }
    }
    std::vector<float> ref_k_sc(kTotalHeads), ref_v_sc(kTotalHeads);
    for (uint32_t h = 0u; h < kTotalHeads; ++h) {
        float km = 0.0f, vm = 0.0f;
        for (uint32_t d = 0u; d < 256u; ++d) {
            float y = h_k[h * 256u + d];
            if (d < 64u) {
                const uint32_t pi = d < 32u ? d : (d - 32u);
                const uint32_t partner = d < 32u ? (d + 32u) : (d - 32u);
                const float p = h_k[h * 256u + partner];
                y = d < 32u ? std::fma(y, h_cos[pi], -(p * h_sin[pi]))
                            : std::fma(y, h_cos[pi], (p * h_sin[pi]));
            }
            km = std::max(km, std::fabs(y));
            vm = std::max(vm, std::fabs(h_v[h * 256u + d]));
        }
        ref_k_sc[h] = std::max(km / 448.0f, 1e-6f);
        ref_v_sc[h] = std::max(vm / 448.0f, 1e-6f);
    }
    float *d_k = nullptr, *d_v = nullptr, *d_cos = nullptr, *d_sin = nullptr;
    float *d_ksc = nullptr, *d_vsc = nullptr;
    uint8_t *d_fk = nullptr, *d_fv = nullptr;
    auto release = [&] {
        for (void* ptr : std::array<void*, 8>{d_k, d_v, d_cos, d_sin, d_ksc, d_vsc, d_fk, d_fv}) {
            if (ptr) ctx.check(hipFree(ptr) == hipSuccess, "free step5 buffer");
        }
    };
    if (!ctx.check(hipMalloc(&d_k, kElems * sizeof(float)) == hipSuccess &&
                   hipMalloc(&d_v, kElems * sizeof(float)) == hipSuccess &&
                   hipMalloc(&d_cos, 32u * sizeof(float)) == hipSuccess &&
                   hipMalloc(&d_sin, 32u * sizeof(float)) == hipSuccess &&
                   hipMalloc(&d_ksc, kTotalHeads * sizeof(float)) == hipSuccess &&
                   hipMalloc(&d_vsc, kTotalHeads * sizeof(float)) == hipSuccess &&
                   hipMalloc(&d_fk, kElems) == hipSuccess &&
                   hipMalloc(&d_fv, kElems) == hipSuccess,
                   "alloc step5 rope kv barrier buffers") ||
        !ctx.check(hipMemcpy(d_k, h_k.data(), kElems * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_v, h_v.data(), kElems * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_cos, h_cos.data(), 32u * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_sin, h_sin.data(), 32u * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                   "upload step5 inputs")) {
        release();
        return;
    }
    std::vector<uint8_t> first_fk(kElems), cur_fk(kElems), first_fv(kElems), cur_fv(kElems);
    std::vector<float> cur_ksc(kTotalHeads), cur_vsc(kTotalHeads);
    bool all_ok = true;
    for (uint32_t rep = 0u; rep < 64u; ++rep) {
        mtp_step5_rope_kv_barrier_kernel<<<128u, 256u>>>(
            d_k, d_v, d_cos, d_sin, d_fk, d_fv, d_ksc, d_vsc, kTotalHeads);
        if (!ctx.check(hipGetLastError() == hipSuccess &&
                   hipMemcpy(cur_fk.data(), d_fk, kElems, hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(cur_fv.data(), d_fv, kElems, hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(cur_ksc.data(), d_ksc, kTotalHeads * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(cur_vsc.data(), d_vsc, kTotalHeads * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                   "launch step5 and read back FP8 values and scales")) {
            all_ok = false;
            break;
        }
        if (rep == 0u) {
            first_fk = cur_fk;
            first_fv = cur_fv;
        } else if (cur_fk != first_fk || cur_fv != first_fv) {
            all_ok = false;
            break;
        }
        for (uint32_t h = 0u; h < kTotalHeads; ++h) {
            if (!std::isfinite(cur_ksc[h]) || !std::isfinite(cur_vsc[h]) ||
                std::fabs(cur_ksc[h] - ref_k_sc[h]) > 1e-5f ||
                std::fabs(cur_vsc[h] - ref_v_sc[h]) > 1e-5f) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) break;
    }
    ctx.check(all_ok, "mtp step5 RoPE + FP8 KV append LDS barrier 64-rep bit-exact and matches CPU ref");
    release();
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
    check_residency(ctx, shelf::qwen4::gpu_mcu_qwen4_verify_image(),
                    {mcu::kGpuMcuQwen4VerifyRotG4Symbol, mcu::kGpuMcuQwen4VerifyBf16Symbol,
                     mcu::kGpuMcuQwen4VerifyFp8Symbol, mcu::kGpuMcuQwen4VerifyRotG4M5Symbol,
                     mcu::kGpuMcuQwen4VerifyBf16M5Symbol, mcu::kGpuMcuQwen4VerifyFp8M5Symbol});
    check_residency(ctx, shelf::qwen4::gpu_mcu_qwen4_mtp_draft_image(), {mcu::kGpuMcuQwen4MtpDraftFp8Symbol});
    uint32_t* dev = nullptr;
    std::array<uint32_t, kCap + 2u> out{};
    if (hipMalloc(&dev, sizeof(out) + 4096u * sizeof(uint32_t)) != hipSuccess) return 1;
    for (uint32_t visible : {513u, 514u, 1025u, 2048u, 2049u, 4096u}) {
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
    for (uint32_t mode : {1u, 2u, 3u}) {
        const uint32_t visible = 4096u;
        out.fill(kGuard);
        if (!ctx.check(hipMemcpy(dev, out.data(), sizeof(out), hipMemcpyHostToDevice) == hipSuccess,
                       "initialize pattern selection")) break;
        select_blocks_pattern<<<1, 256>>>(dev, visible, visible, mode);
        if (!ctx.check(hipMemcpy(out.data(), dev, sizeof(out), hipMemcpyDeviceToHost) == hipSuccess,
                       "copy pattern selection")) break;
        ctx.check(out[0] == kQwen4_35bIdxTopK, "pattern selected count");
        for (uint32_t j = 0; j < kQwen4_35bIdxTopK; ++j) {
            const uint32_t expected = (mode == 2u) ? j : (visible - kQwen4_35bIdxTopK + j);
            ctx.check(out[1u + j] == expected, "pattern selected block");
        }
        ctx.check(out[kCap + 1u] == kGuard, "pattern selection guard intact");
    }
    ctx.check(hipFree(dev) == hipSuccess, "free selection");
    test_mtp_step5_rope_kv_barrier_determinism(ctx);
    return ctx.finish("test_gpu_mcu_qsa_split");
}
