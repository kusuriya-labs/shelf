#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include "detail/verify_body.h"

namespace shelf::kernel {
namespace {

using namespace flashnext_detail;

template <KVCacheDType kKvDType, uint32_t kTpSize = 4u>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu((kKvDType == KVCacheDType::ROTG4 && kTpSize >= 2u) ? 8 : 9, 12)))
void qwen4_flashnext_verify_megakernel_kernel(Qwen4FlashNextMegakernelArgs in_args) {
    qwen4_flashnext_verify_body<kKvDType, kTpSize>(in_args);
}

template <KVCacheDType kKvDType, uint32_t kTpSize>
bool verify_variant_fits(int num_wgps) {
    int blocks = 0;
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(
               &blocks,
               qwen4_flashnext_verify_megakernel_kernel<kKvDType, kTpSize>,
               kThreads, 0) == hipSuccess &&
           blocks > 0 &&
           static_cast<uint64_t>(blocks) * static_cast<uint64_t>(num_wgps) >= kGrid;
}

template <uint32_t kTpSize>
hipError_t launch_verify_tp(const Qwen4FlashNextMegakernelArgs& args, hipStream_t stream) {
    void* kernel_args[] = {const_cast<Qwen4FlashNextMegakernelArgs*>(&args)};
    if (args.kv_dtype == KVCacheDType::ROTG4) {
        return hipLaunchCooperativeKernel(
            qwen4_flashnext_verify_megakernel_kernel<KVCacheDType::ROTG4, kTpSize>,
            dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u), kernel_args, 0, stream);
    }
    if (args.kv_dtype == KVCacheDType::FP8_E4M3) {
        return hipLaunchCooperativeKernel(
            qwen4_flashnext_verify_megakernel_kernel<KVCacheDType::FP8_E4M3, kTpSize>,
            dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u), kernel_args, 0, stream);
    }
    return hipLaunchCooperativeKernel(
        qwen4_flashnext_verify_megakernel_kernel<KVCacheDType::BF16, kTpSize>,
        dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u), kernel_args, 0, stream);
}

}

bool qwen4_flashnext_verify_megakernel_supported() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    const bool ok =
        hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        ::shelf::gpu::supports_128_cta_megakernel(prop) &&
        prop.multiProcessorCount > 0 &&
        verify_variant_fits<KVCacheDType::BF16, 1u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::ROTG4, 1u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::FP8_E4M3, 1u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::BF16, 2u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::ROTG4, 2u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::FP8_E4M3, 2u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::BF16, 4u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::ROTG4, 4u>(prop.multiProcessorCount) &&
        verify_variant_fits<KVCacheDType::FP8_E4M3, 4u>(prop.multiProcessorCount);
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

hipError_t launch_qwen4_flashnext_verify_megakernel(const Qwen4FlashNextMegakernelArgs& args,
                                                    hipStream_t stream) {
    if (!valid_flashnext_launch(args) ||
        args.layer_count == 0u || args.layer_count > kQwen4FlashNextLayers ||
        args.layers == nullptr || args.weights == nullptr || args.params == nullptr ||
        args.token_ids == nullptr || args.final_hidden_out == nullptr ||
        args.ctrl == nullptr || args.verify_ctrl == nullptr || args.scratch == nullptr ||
        args.rows < 2u || args.rows > kQwen4FlashNextVerifyMaxM) {
        return hipErrorInvalidValue;
    }
    if (!qwen4_flashnext_verify_megakernel_supported()) return hipErrorNotSupported;
    if (args.tp_size == 4u) return launch_verify_tp<4u>(args, stream);
    if (args.tp_size == 2u) return launch_verify_tp<2u>(args, stream);
    return launch_verify_tp<1u>(args, stream);
}

}
