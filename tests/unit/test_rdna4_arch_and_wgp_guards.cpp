#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>

#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/models/qwen4/kernels/qwen4_flashnext/megakernel.h>
#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include <shelf/models/qwen4/model/mcu_batch_decode.h>
#include <shelf/models/qwen4/model/mcu_batch_mtp.h>
#include <shelf/models/qwen4/model/mcu_mtp_verify.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" hipError_t hipDeviceGetPCIBusId(char*, int, int) {
    return hipErrorInvalidDevice;
}

extern "C" hipError_t hipGetDevice(int* device) {
    *device = 0;
    return hipSuccess;
}

extern "C" hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_t* prop, int device) {
    *prop = {};
    std::strcpy(prop->gcnArchName, device == 0 ? "gfx1200:sramecc-:xnack-" : "gfx1201");
    prop->multiProcessorCount = device == 0 ? 16 : 32;
    prop->warpSize = 32;
    prop->cooperativeLaunch = 1;
    return hipSuccess;
}

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

hipDeviceProp_t make_prop(const char* arch, int wgps, int warp_size, int coop) {
    hipDeviceProp_t p{};
    if (arch != nullptr) {
        std::strncpy(p.gcnArchName, arch, sizeof(p.gcnArchName) - 1u);
    }
    p.multiProcessorCount = wgps;
    p.warpSize = warp_size;
    p.cooperativeLaunch = coop;
    return p;
}

void test_rdna4_arch_names() {
    using shelf::gpu::is_rdna4_arch_name;

    check(is_rdna4_arch_name("gfx1200"), "accepts gfx1200");
    check(is_rdna4_arch_name("gfx1201"), "accepts gfx1201");
    check(is_rdna4_arch_name("gfx1200:sramecc-:xnack-"), "accepts gfx1200 with features");
    check(is_rdna4_arch_name("gfx1201:sramecc-"), "accepts gfx1201 with sramecc suffix");
    check(is_rdna4_arch_name("gfx1200:xnack+"), "accepts gfx1200 with xnack suffix");
    check(is_rdna4_arch_name("gfx1201:sramecc+:xnack-"), "accepts gfx1201 with dual suffix");

    check(!is_rdna4_arch_name("gfx1100"), "rejects gfx1100");
    check(!is_rdna4_arch_name("gfx1030"), "rejects gfx1030");
    check(!is_rdna4_arch_name("gfx90a"), "rejects gfx90a");
    check(!is_rdna4_arch_name("gfx1202"), "rejects gfx1202");
    check(!is_rdna4_arch_name("gfx12010"), "rejects gfx12010");
    check(!is_rdna4_arch_name("gfx120"), "rejects truncated gfx120");
    check(!is_rdna4_arch_name("gfx1200x"), "rejects gfx1200x");
    check(!is_rdna4_arch_name(":gfx1201"), "rejects leading colon");
    check(!is_rdna4_arch_name(""), "rejects empty string");
    check(!is_rdna4_arch_name(nullptr), "rejects nullptr");
}

void test_gpu_mcu_wgp_guards() {
    using namespace shelf::runtime::gpu_mcu;

    const hipDeviceProp_t rx9060xt = make_prop("gfx1200:sramecc-:xnack-", 16, 32, 1);
    const hipDeviceProp_t rx9070 = make_prop("gfx1201:sramecc-:xnack-", 28, 32, 1);
    const hipDeviceProp_t r9700 = make_prop("gfx1201", 32, 32, 1);
    const hipDeviceProp_t r9700_feat = make_prop("gfx1201:sramecc-:xnack-", 32, 32, 1);
    const hipDeviceProp_t gfx1200_32 = make_prop("gfx1200", 32, 32, 1);
    const hipDeviceProp_t rdna3_32 = make_prop("gfx1100", 32, 32, 1);
    const hipDeviceProp_t bad_warp = make_prop("gfx1201", 32, 64, 1);

    check(!gpu_mcu_device_props_supported(rx9060xt), "GPU-MCU rejects 16-WGP gfx1200");
    check(!gpu_mcu_device_props_supported(rx9070), "GPU-MCU rejects 28-WGP gfx1201");
    check(gpu_mcu_device_props_supported(r9700), "GPU-MCU accepts 32-WGP gfx1201");
    check(gpu_mcu_device_props_supported(r9700_feat), "GPU-MCU accepts 32-WGP gfx1201 with features");
    check(gpu_mcu_device_props_supported(gfx1200_32), "GPU-MCU accepts hypothetical 32-WGP gfx1200");
    check(!gpu_mcu_device_props_supported(rdna3_32), "GPU-MCU rejects non-RDNA4");
    check(!gpu_mcu_device_props_supported(bad_warp), "GPU-MCU rejects wave64");

    const GpuMcuSharedWgpKernelResource fsm{256u, 96u, 8192u, 4u};
    const GpuMcuSharedWgpKernelResource worker5{256u, 120u, 16384u, 5u};
    const GpuMcuSharedWgpKernelResource worker4{256u, 120u, 16384u, 4u};

    const auto cap16 = gpu_mcu_compute_shared_wgp_capacity(16u, 1u, fsm, worker5, 128u);
    check(!cap16.safe_for_shared_wgp, "shared WGP capacity rejects 16 WGP for 128 CTAs");
    check(cap16.total_coop_capacity == 0u, "shared WGP capacity is zero on 16 WGP");

    const auto cap28 = gpu_mcu_compute_shared_wgp_capacity(28u, 1u, fsm, worker5, 128u);
    check(!cap28.safe_for_shared_wgp, "shared WGP capacity rejects 28 WGP for 128 CTAs");
    check(cap28.total_coop_capacity == 0u, "shared WGP capacity is zero on 28 WGP");

    const auto cap32 = gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, worker5, 128u);
    check(cap32.safe_for_shared_wgp, "shared WGP capacity accepts 32 WGP for 128 CTAs");
    check(cap32.total_coop_capacity >= 128u, "shared WGP capacity >= 128 on 32 WGP");

    const auto cap32_w4_127 = gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, worker4, 127u);
    const auto cap32_w4_128 = gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, worker4, 128u);
    check(cap32_w4_127.safe_for_shared_wgp, "shared WGP capacity accepts 127 CTAs at 4 blocks/WGP");
    check(!cap32_w4_128.safe_for_shared_wgp, "shared WGP capacity rejects 128 CTAs at 4 blocks/WGP");
}

void test_16_wgp_fallback() {
    using namespace shelf::runtime::gpu_mcu;
    using namespace shelf::kernel;
    check(!gpu_mcu_device_supported(0) && gpu_mcu_device_supported(1), "per-device MCU guard");
    check(!GpuMcuCuPartition::create(0, 1u, false).ok(), "reject isolated MCU partition");
    check(!GpuMcuCuPartition::create(0, 1u, true).ok(), "reject shared MCU partition");
    check(!qwen4_35b_megakernel_supported(), "disable Qwen4 decode");
    check(!qwen4_35b_verify_megakernel_supported(), "disable Qwen4 verify");
    check(!qwen4_flashnext_megakernel_supported(), "disable Flash-Next decode");
    check(!qwen4_flashnext_verify_megakernel_supported(), "disable Flash-Next verify");
    setenv("SHELF_MCU_MTP", "2", 1);
    setenv("SHELF_MCU_BATCH_DECODE", "1", 1);
    setenv("SHELF_MCU_BATCH_MTP", "1", 1);
    check(shelf::qwen4::mcu_mtp_verify_enabled(), "MTP opt-in");
    check(shelf::qwen4::mcu_batch_mtp_backend() == nullptr,
          "batch MTP falls back on 16-WGP gfx1200 even under explicit opt-in");
    shelf::scheduling::ScheduledRequest requests[2]{};
    shelf::execution::HostExecutionContext ctx{};
    ctx.scheduled_requests = requests;
    ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = 2u;
    ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::BF16);
    check(!shelf::qwen4::mcu_batch_decode_eligible(ctx), "do not suppress HIP Graph on 16 WGP");
    for (const char* shared : {"0", "1"}) {
        setenv("SHELF_MCU_SHARED_WGP", shared, 1);
        void* runtime = nullptr;
        check(shelf::qwen4::warmup_qwen4_35b_mcu_mtp_verify(0, runtime).ok() && runtime == nullptr,
              "MTP falls back without creating resident workers");
        check(shelf::qwen4::warmup_qwen4_35b_mcu_batch_decode(0, runtime).ok() && runtime == nullptr,
              "batch decode falls back without creating resident workers");
    }
    // Verify unified SHELF_MCU=auto and SHELF_MCU=1 also fall back safely on 16-WGP gfx1200.
    unsetenv("SHELF_MCU_MTP");
    unsetenv("SHELF_MCU_BATCH_DECODE");
    unsetenv("SHELF_MCU_BATCH_MTP");
    unsetenv("SHELF_MCU_SHARED_WGP");
    for (const char* master : {"auto", "1"}) {
        setenv("SHELF_MCU", master, 1);
        check(shelf::qwen4::mcu_batch_mtp_backend() == nullptr,
              "batch MTP falls back on 16-WGP gfx1200 under SHELF_MCU=auto/1");
        check(!shelf::qwen4::mcu_batch_decode_eligible(ctx),
              "batch decode falls back on 16-WGP gfx1200 under SHELF_MCU=auto/1");
        void* runtime = nullptr;
        check(shelf::qwen4::warmup_qwen4_35b_mcu_mtp_verify(0, runtime).ok() && runtime == nullptr,
              "MTP falls back on 16-WGP gfx1200 under SHELF_MCU=auto/1");
        check(shelf::qwen4::warmup_qwen4_35b_mcu_batch_decode(0, runtime).ok() && runtime == nullptr,
              "batch decode warmup falls back on 16-WGP gfx1200 under SHELF_MCU=auto/1");
    }
    unsetenv("SHELF_MCU");
}

void test_cooperative_grid_fits() {
    using shelf::gpu::cooperative_grid_fits;

    const hipDeviceProp_t rx9060xt = make_prop("gfx1200", 16, 32, 1);
    const hipDeviceProp_t rx9070 = make_prop("gfx1201", 28, 32, 1);
    const hipDeviceProp_t r9700 = make_prop("gfx1201", 32, 32, 1);
    const hipDeviceProp_t no_coop = make_prop("gfx1200", 16, 32, 0);
    const hipDeviceProp_t zero_mp = make_prop("gfx1200", 0, 32, 1);

    check(cooperative_grid_fits(rx9060xt, 8, 128u) &&
          !shelf::gpu::supports_128_cta_megakernel(rx9060xt), "occupancy cannot override 16-WGP guard");
    check(shelf::gpu::supports_128_cta_megakernel(r9700), "allow 32-WGP RDNA4");
    check(!cooperative_grid_fits(rx9060xt, 4, 128u), "16 WGP x 4 blocks cannot fit 128-CTA megakernel");
    check(!cooperative_grid_fits(rx9060xt, 6, 128u), "16 WGP x 6 blocks cannot fit 128-CTA megakernel");
    check(!cooperative_grid_fits(rx9070, 4, 128u), "28 WGP x 4 blocks cannot fit 128-CTA megakernel");
    check(cooperative_grid_fits(rx9070, 5, 128u), "28 WGP x 5 blocks fits 128-CTA megakernel");
    check(cooperative_grid_fits(r9700, 4, 128u), "32 WGP x 4 blocks fits 128-CTA megakernel");
    check(!cooperative_grid_fits(r9700, 3, 128u), "32 WGP x 3 blocks cannot fit 128-CTA megakernel");

    check(!cooperative_grid_fits(rx9060xt, 3, 64u), "16 WGP x 3 blocks cannot fit 64-CTA kernel");
    check(cooperative_grid_fits(rx9060xt, 4, 64u), "16 WGP x 4 blocks fits 64-CTA kernel");
    check(cooperative_grid_fits(rx9070, 3, 64u), "28 WGP x 3 blocks fits 64-CTA kernel");
    check(cooperative_grid_fits(r9700, 2, 64u), "32 WGP x 2 blocks fits 64-CTA kernel");

    check(!cooperative_grid_fits(no_coop, 4, 64u), "rejects device without cooperativeLaunch");
    check(!cooperative_grid_fits(zero_mp, 4, 64u), "rejects device with 0 multiProcessorCount");
    check(!cooperative_grid_fits(r9700, 0, 64u), "rejects 0 blocks_per_mp");
    check(!cooperative_grid_fits(r9700, -1, 64u), "rejects negative blocks_per_mp");
    check(!cooperative_grid_fits(r9700, 4, 0u), "rejects 0 grid_blocks");
}

}

int main() {
    test_rdna4_arch_names();
    test_gpu_mcu_wgp_guards();
    test_cooperative_grid_fits();
    test_16_wgp_fallback();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_rdna4_arch_and_wgp_guards");
    return 0;
}
