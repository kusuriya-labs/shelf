#pragma once

#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/core/status.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/generated/verified_control_plane.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

namespace shelf::runtime::gpu_mcu {

inline constexpr uint32_t kGpuMcuCusPerWgp = verified::kVerifiedGpuMcuCusPerWgp;
inline constexpr uint32_t kGpuMcuRequiredWgps = verified::kVerifiedR9700TotalWgps;
inline constexpr uint32_t kGpuMcuDefaultCtasPerWgp =
    verified::kVerifiedR9700DefaultMaxCoopPerWgp;
inline constexpr uint32_t kGpuMcuR9700SimdsPerWgp = 4u;
inline constexpr uint32_t kGpuMcuR9700WaveSize = 32u;
inline constexpr uint32_t kGpuMcuR9700MaxWavesPerSimd = 16u;
inline constexpr uint32_t kGpuMcuR9700VgprsPerSimd = 1536u;
inline constexpr uint32_t kGpuMcuR9700VgprGranule = 24u;
inline constexpr uint32_t kGpuMcuR9700LdsPerWgpBytes =
    verified::kVerifiedR9700LdsBudgetBytes;
inline constexpr uint32_t kGpuMcuR9700LdsGranuleBytes = 1024u;

inline constexpr uint32_t kGpuMcuDefaultFsmDynamicLdsBytes = 2048u;

inline constexpr uint32_t gpu_mcu_shared_wgp_grid(
    uint32_t total_wgps,
    uint32_t ctas_per_wgp = kGpuMcuDefaultCtasPerWgp) noexcept {
    return total_wgps * ctas_per_wgp;
}

inline constexpr uint32_t gpu_mcu_isolated_wgp_grid(
    uint32_t total_wgps,
    uint32_t control_wgps = 1u,
    uint32_t ctas_per_wgp = kGpuMcuDefaultCtasPerWgp) noexcept {
    return total_wgps > control_wgps ? (total_wgps - control_wgps) * ctas_per_wgp : 0u;
}

inline bool gpu_mcu_device_props_supported(const hipDeviceProp_t& prop) noexcept {
    return prop.multiProcessorCount == static_cast<int>(kGpuMcuRequiredWgps) &&
           prop.warpSize == static_cast<int>(kGpuMcuR9700WaveSize) &&
           ::shelf::gpu::is_rdna4_arch_name(prop.gcnArchName);
}

bool gpu_mcu_device_supported(int device) noexcept;

struct GpuMcuWorkerImage;

struct GpuMcuSharedWgpKernelResource {
    uint32_t threads_per_block = 256u;
    uint32_t vgpr_count = 0u;
    uint32_t lds_bytes = 0u;
    uint32_t max_blocks_per_wgp = 0u;
};

struct GpuMcuSharedWgpCapacity {
    uint32_t total_wgps = 0u;
    uint32_t mcu_wgps = 0u;
    uint32_t exclusive_worker_wgps = 0u;
    uint32_t worker_blocks_per_exclusive_wgp = 0u;
    uint32_t shared_wgp_worker_blocks = 0u;
    uint32_t total_coop_capacity = 0u;
    bool safe_for_shared_wgp = false;
};

bool gpu_mcu_shared_wgp_env_enabled() noexcept;

bool gpu_mcu_coop_image_fits(
    int device, const GpuMcuWorkerImage& image,
    std::span<const char* const> symbols, uint32_t req_blocks,
    const GpuMcuSharedWgpKernelResource* shared_fsm,
    uint32_t control_wgps = 1u);

bool gpu_mcu_coop_image_fits(
    int device, const GpuMcuWorkerImage& image,
    std::initializer_list<const char*> symbols, uint32_t req_blocks,
    const GpuMcuSharedWgpKernelResource* shared_fsm);

GpuMcuSharedWgpCapacity gpu_mcu_compute_shared_wgp_capacity(
    uint32_t total_wgps,
    uint32_t mcu_wgps,
    const GpuMcuSharedWgpKernelResource& mcu_res,
    const GpuMcuSharedWgpKernelResource& worker_res,
    uint32_t req_blocks) noexcept;

Result<GpuMcuSharedWgpKernelResource> gpu_mcu_query_hsaco_kernel_resource(
    hipModule_t module,
    const char* symbol,
    uint32_t threads_per_block,
    uint32_t dynamic_lds_bytes = 0u);

Result<GpuMcuSharedWgpKernelResource> gpu_mcu_query_fsm_kernel_resource(
    uint32_t dynamic_lds_bytes = 0u);

struct GpuMcuMaskSemantics {
    uint32_t reported_multi_processor_count = 0;
    uint32_t hip_mask_unit_count = 0;
    uint32_t hsa_compute_unit_count = 0;
    bool full_mask_readback_exact = false;
    bool single_bit_readback_exact = false;
    bool unpaired_bits_readback_exact = false;
};

Result<GpuMcuMaskSemantics> gpu_mcu_probe_mask_semantics(int device);

class GpuMcuCuPartition {
public:
    GpuMcuCuPartition() = default;
    ~GpuMcuCuPartition() noexcept { (void)shutdown(); }

    GpuMcuCuPartition(const GpuMcuCuPartition&) = delete;
    GpuMcuCuPartition& operator=(const GpuMcuCuPartition&) = delete;

    GpuMcuCuPartition(GpuMcuCuPartition&& other) noexcept { move_from(other); }
    GpuMcuCuPartition& operator=(GpuMcuCuPartition&& other) noexcept {
        if (this != &other) {
            (void)shutdown();
            move_from(other);
        }
        return *this;
    }

    static Result<GpuMcuCuPartition> create(
        int device,
        uint32_t control_wgps = 1u,
        bool shared_wgp = false);

    bool valid() const noexcept { return control_stream_ != nullptr; }
    int device() const noexcept { return device_; }

    hipStream_t control_stream() const noexcept { return control_stream_; }
    hipStream_t worker_stream() const noexcept { return worker_stream_; }

    const std::vector<uint32_t>& hip_control_mask() const noexcept {
        return hip_control_mask_;
    }
    const std::vector<uint32_t>& hip_worker_mask() const noexcept {
        return hip_worker_mask_;
    }
    AqlCuMaskView hip_control_mask_view() const noexcept {
        return AqlCuMaskView{hip_control_mask_.data(), hip_mask_bit_count_};
    }
    AqlCuMaskView hip_worker_mask_view() const noexcept {
        return AqlCuMaskView{hip_worker_mask_.data(), hip_mask_bit_count_};
    }

    const std::vector<uint32_t>& hsa_control_cu_mask() const noexcept {
        return hsa_control_cu_mask_;
    }
    const std::vector<uint32_t>& hsa_worker_cu_mask() const noexcept {
        return hsa_worker_cu_mask_;
    }
    AqlCuMaskView hsa_control_cu_mask_view() const noexcept {
        return AqlCuMaskView{hsa_control_cu_mask_.data(), hsa_cu_bit_count_};
    }
    AqlCuMaskView hsa_worker_cu_mask_view() const noexcept {
        return AqlCuMaskView{hsa_worker_cu_mask_.data(), hsa_cu_bit_count_};
    }

    uint32_t hip_mask_unit_count() const noexcept { return hip_mask_unit_count_; }
    uint32_t hip_mask_bit_count() const noexcept { return hip_mask_bit_count_; }
    uint32_t hsa_cu_count() const noexcept { return hsa_cu_count_; }
    uint32_t hsa_cu_bit_count() const noexcept { return hsa_cu_bit_count_; }

    uint32_t control_wgp_count() const noexcept { return control_wgp_count_; }
    uint32_t worker_wgp_count() const noexcept { return worker_wgp_count_; }
    uint32_t exclusive_worker_wgp_count() const noexcept {
        return exclusive_worker_wgp_count_;
    }
    uint32_t control_cu_count() const noexcept { return control_cu_count_; }
    uint32_t worker_cu_count() const noexcept { return worker_cu_count_; }
    bool shared_wgp() const noexcept { return shared_wgp_; }

    Status shutdown() noexcept;

private:
    void move_from(GpuMcuCuPartition& other) noexcept;

    int device_ = -1;
    uint32_t hip_mask_unit_count_ = 0;
    uint32_t hip_mask_bit_count_ = 0;
    uint32_t hsa_cu_count_ = 0;
    uint32_t hsa_cu_bit_count_ = 0;
    uint32_t control_wgp_count_ = 0;
    uint32_t worker_wgp_count_ = 0;
    uint32_t exclusive_worker_wgp_count_ = 0;
    uint32_t control_cu_count_ = 0;
    uint32_t worker_cu_count_ = 0;
    bool shared_wgp_ = false;
    std::vector<uint32_t> hip_control_mask_;
    std::vector<uint32_t> hip_worker_mask_;
    std::vector<uint32_t> hsa_control_cu_mask_;
    std::vector<uint32_t> hsa_worker_cu_mask_;
    hipStream_t control_stream_ = nullptr;
    hipStream_t worker_stream_ = nullptr;
};

}
