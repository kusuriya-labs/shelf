#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

namespace shelf::runtime::gpu_mcu {

namespace {

void set_bit(std::vector<uint32_t>& words, uint32_t index) {
    words[index / 32u] |= (1u << (index % 32u));
}

uint32_t count_bits(const std::vector<uint32_t>& words) {
    uint32_t count = 0;
    for (uint32_t word : words) {
        count += static_cast<uint32_t>(__builtin_popcount(word));
    }
    return count;
}

Status readback_stream_mask(hipStream_t stream, std::vector<uint32_t>& out) {
    if (hipExtStreamGetCUMask(stream, static_cast<uint32_t>(out.size()),
                              out.data()) != hipSuccess) {
        return Status::hip_error("hipExtStreamGetCUMask", "readback failed",
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status readback_exact(uint32_t bit_count,
                      const std::vector<uint32_t>& mask,
                      bool& exact) {
    hipStream_t stream = nullptr;
    if (hipExtStreamCreateWithCUMask(&stream, bit_count, mask.data()) != hipSuccess) {
        return Status::hip_error("hipExtStreamCreateWithCUMask", "create failed",
                                 __FILE__, __LINE__);
    }
    std::vector<uint32_t> actual(mask.size(), 0u);
    const Status s = readback_stream_mask(stream, actual);
    (void)hipStreamDestroy(stream);
    if (!s.ok()) return s;
    exact = (actual == mask);
    return Status::make_ok();
}

uint32_t align_up_u32(uint32_t v, uint32_t g) noexcept {
    if (g <= 1u) return v;
    return ((v + g - 1u) / g) * g;
}

}

bool gpu_mcu_device_supported(int device) noexcept {
    static std::atomic<int> cached[16]{};
    if (device < 0 || device >= 16) return false;
    const int prev = cached[device].load(std::memory_order_relaxed);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
    const bool ok = gpu_mcu_device_props_supported(prop);
    cached[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

bool gpu_mcu_shared_wgp_env_enabled() noexcept {
    return mcu_shared_wgp_resolved_enabled();
}

GpuMcuSharedWgpCapacity gpu_mcu_compute_shared_wgp_capacity(
    uint32_t total_wgps,
    uint32_t mcu_wgps,
    const GpuMcuSharedWgpKernelResource& mcu_res,
    const GpuMcuSharedWgpKernelResource& worker_res,
    uint32_t req_blocks) noexcept {
    GpuMcuSharedWgpCapacity out{};
    out.total_wgps = total_wgps;
    out.mcu_wgps = mcu_wgps;
    const auto valid = [](const GpuMcuSharedWgpKernelResource& r) {
        return r.threads_per_block == 256u && r.vgpr_count > 0u && r.vgpr_count <= 256u &&
               r.lds_bytes <= kGpuMcuR9700LdsPerWgpBytes && r.max_blocks_per_wgp > 0u;
    };
    if (total_wgps != kGpuMcuRequiredWgps || mcu_wgps != 1u || !valid(mcu_res) || !valid(worker_res)) {
        return out;
    }

    constexpr uint32_t waves = 256u / kGpuMcuR9700WaveSize / kGpuMcuR9700SimdsPerWgp;
    const auto vgprs = [](const GpuMcuSharedWgpKernelResource& r) {
        return waves * align_up_u32(r.vgpr_count, kGpuMcuR9700VgprGranule);
    };
    const uint32_t worker_lds = align_up_u32(worker_res.lds_bytes, kGpuMcuR9700LdsGranuleBytes);
    const uint32_t mcu_lds = align_up_u32(mcu_res.lds_bytes, kGpuMcuR9700LdsGranuleBytes);
    const auto capacity = [&](uint32_t used_waves, uint32_t used_vgprs,
                              uint32_t used_lds, uint32_t limit) {
        const uint32_t by_wave = (kGpuMcuR9700MaxWavesPerSimd - used_waves) / waves;
        const uint32_t by_vgpr = (kGpuMcuR9700VgprsPerSimd - used_vgprs) / vgprs(worker_res);
        const uint32_t by_lds = worker_lds == 0u ? by_wave :
            (kGpuMcuR9700LdsPerWgpBytes - used_lds) / worker_lds;
        return std::min({limit, worker_res.max_blocks_per_wgp, by_wave, by_vgpr, by_lds});
    };
    out.exclusive_worker_wgps = total_wgps - mcu_wgps;
    out.worker_blocks_per_exclusive_wgp = capacity(0u, 0u, 0u, 5u);
    out.shared_wgp_worker_blocks = capacity(waves, vgprs(mcu_res), mcu_lds, 3u);
    out.total_coop_capacity = out.exclusive_worker_wgps * out.worker_blocks_per_exclusive_wgp +
                              mcu_wgps * out.shared_wgp_worker_blocks;
    out.safe_for_shared_wgp = out.shared_wgp_worker_blocks > 0u && req_blocks > 0u &&
                              req_blocks <= out.total_coop_capacity;
    return out;
}

bool gpu_mcu_coop_image_fits(
    int device, const GpuMcuWorkerImage& image,
    std::span<const char* const> symbols, uint32_t req_blocks,
    const GpuMcuSharedWgpKernelResource* shared_fsm,
    uint32_t control_wgps) {
    hipDeviceProp_t prop{};
    int current = -1;
    if (!image.data || !image.bytes || symbols.empty() || !req_blocks || !control_wgps ||
        hipGetDevice(&current) != hipSuccess || current != device ||
        hipGetDeviceProperties(&prop, device) != hipSuccess ||
        !gpu_mcu_device_props_supported(prop)) return false;
    const uint32_t total_wgps = static_cast<uint32_t>(prop.multiProcessorCount);
    if (total_wgps <= control_wgps) return false;
    hipModule_t mod = nullptr;
    if (hipModuleLoadData(&mod, image.data) != hipSuccess) return false;
    const bool fits = std::all_of(symbols.begin(), symbols.end(), [&](const char* sym) {
        auto worker = gpu_mcu_query_hsaco_kernel_resource(mod, sym, 256u);
        if (!worker.ok()) return false;
        if (!shared_fsm) {
            return req_blocks <= (total_wgps - control_wgps) * worker.value().max_blocks_per_wgp;
        }
        return gpu_mcu_compute_shared_wgp_capacity(
            total_wgps, control_wgps, *shared_fsm, worker.value(), req_blocks).safe_for_shared_wgp;
    });
    return hipModuleUnload(mod) == hipSuccess && fits;
}

bool gpu_mcu_coop_image_fits(
    int device, const GpuMcuWorkerImage& image,
    std::initializer_list<const char*> symbols, uint32_t req_blocks,
    const GpuMcuSharedWgpKernelResource* shared_fsm) {
    return gpu_mcu_coop_image_fits(
        device, image, std::span<const char* const>(symbols.begin(), symbols.size()),
        req_blocks, shared_fsm, 1u);
}

Result<GpuMcuSharedWgpKernelResource> gpu_mcu_query_hsaco_kernel_resource(
    hipModule_t module,
    const char* symbol,
    uint32_t threads_per_block,
    uint32_t dynamic_lds_bytes) {
    if (module == nullptr || symbol == nullptr || threads_per_block == 0u) {
        return Status::invalid_argument("invalid kernel resource query arguments",
                                        __FILE__, __LINE__);
    }
    hipFunction_t fn = nullptr;
    if (hipModuleGetFunction(&fn, module, symbol) != hipSuccess) {
        return Status::hip_error("hipModuleGetFunction", "symbol lookup failed",
                                 __FILE__, __LINE__);
    }
    int num_regs = 0;
    int static_lds = 0;
    int max_blocks = 0;
    if (hipFuncGetAttribute(&num_regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, fn) != hipSuccess ||
        hipFuncGetAttribute(&static_lds, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) != hipSuccess ||
        hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks, fn, static_cast<int>(threads_per_block),
            static_cast<std::size_t>(dynamic_lds_bytes)) != hipSuccess) {
        return Status::hip_error("hipFuncGetAttribute/Occupancy", "query failed",
                                 __FILE__, __LINE__);
    }
    if (num_regs <= 0 || num_regs > 256 || static_lds < 0 || max_blocks <= 0 ||
        static_cast<uint64_t>(static_lds) + dynamic_lds_bytes > kGpuMcuR9700LdsPerWgpBytes) {
        return Status::invalid_state("invalid kernel resource attribute", __FILE__, __LINE__);
    }
    GpuMcuSharedWgpKernelResource out{};
    out.threads_per_block = threads_per_block;
    out.vgpr_count = static_cast<uint32_t>(num_regs);
    out.lds_bytes = static_cast<uint32_t>(static_lds) + dynamic_lds_bytes;
    out.max_blocks_per_wgp = static_cast<uint32_t>(max_blocks);
    return out;
}

Result<GpuMcuSharedWgpKernelResource> gpu_mcu_query_fsm_kernel_resource(
    uint32_t dynamic_lds_bytes) {
    const GpuMcuWorkerImage img = gpu_mcu_fsm_kernel_image();
    if (img.data == nullptr || img.bytes == 0u) {
        return Status::invalid_state("missing embedded micro_fsm HSACO", __FILE__, __LINE__);
    }
    hipModule_t mod = nullptr;
    if (hipModuleLoadData(&mod, img.data) != hipSuccess) {
        return Status::hip_error("hipModuleLoadData(micro_fsm)", "load failed",
                                 __FILE__, __LINE__);
    }
    auto res = gpu_mcu_query_hsaco_kernel_resource(
        mod, kGpuMcuFsmKernelSymbol, 256u, dynamic_lds_bytes);
    const hipError_t uerr = hipModuleUnload(mod);
    if (!res.ok()) return res.status();
    if (uerr != hipSuccess) {
        return Status::hip_error("hipModuleUnload(micro_fsm)", "unload failed",
                                 __FILE__, __LINE__);
    }
    return res;
}

Result<GpuMcuMaskSemantics> gpu_mcu_probe_mask_semantics(int device) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        return Status::hip_error("hipGetDeviceProperties", "query failed",
                                 __FILE__, __LINE__);
    }
    GpuMcuMaskSemantics out{};
    out.reported_multi_processor_count = static_cast<uint32_t>(prop.multiProcessorCount);
    if (out.reported_multi_processor_count == 0u) {
        return Status::invalid_state("device reports zero scheduling units",
                                     __FILE__, __LINE__);
    }

    auto cu_count = gpu_mcu_hsa_compute_unit_count(device);
    if (!cu_count.ok()) return cu_count.status();
    out.hsa_compute_unit_count = cu_count.value();

    const uint32_t units = out.reported_multi_processor_count;
    const uint32_t words = (units + 31u) / 32u;
    out.hip_mask_unit_count = units;

    std::vector<uint32_t> full(words, 0u);
    for (uint32_t i = 0; i < units; ++i) set_bit(full, i);
    if (const Status s = readback_exact(words, full, out.full_mask_readback_exact);
        !s.ok()) {
        return s;
    }

    std::vector<uint32_t> single(words, 0u);
    set_bit(single, 0);
    if (const Status s = readback_exact(words, single, out.single_bit_readback_exact);
        !s.ok()) {
        return s;
    }

    std::vector<uint32_t> unpaired(words, 0u);
    set_bit(unpaired, 0);
    set_bit(unpaired, units - 1u);
    if (const Status s =
            readback_exact(words, unpaired, out.unpaired_bits_readback_exact);
        !s.ok()) {
        return s;
    }
    return out;
}

void GpuMcuCuPartition::move_from(GpuMcuCuPartition& other) noexcept {
    device_ = other.device_;
    hip_mask_unit_count_ = other.hip_mask_unit_count_;
    hip_mask_bit_count_ = other.hip_mask_bit_count_;
    hsa_cu_count_ = other.hsa_cu_count_;
    hsa_cu_bit_count_ = other.hsa_cu_bit_count_;
    control_wgp_count_ = other.control_wgp_count_;
    worker_wgp_count_ = other.worker_wgp_count_;
    exclusive_worker_wgp_count_ = other.exclusive_worker_wgp_count_;
    control_cu_count_ = other.control_cu_count_;
    worker_cu_count_ = other.worker_cu_count_;
    shared_wgp_ = other.shared_wgp_;
    hip_control_mask_ = std::move(other.hip_control_mask_);
    hip_worker_mask_ = std::move(other.hip_worker_mask_);
    hsa_control_cu_mask_ = std::move(other.hsa_control_cu_mask_);
    hsa_worker_cu_mask_ = std::move(other.hsa_worker_cu_mask_);
    control_stream_ = other.control_stream_;
    worker_stream_ = other.worker_stream_;
    other.device_ = -1;
    other.shared_wgp_ = false;
    other.control_stream_ = nullptr;
    other.worker_stream_ = nullptr;
}

Status GpuMcuCuPartition::shutdown() noexcept {
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    if (control_stream_ != nullptr) {
        if (hipStreamDestroy(control_stream_) != hipSuccess) {
            note(Status::hip_error("hipStreamDestroy(control)", "destroy failed",
                                   __FILE__, __LINE__));
        }
        control_stream_ = nullptr;
    }
    if (worker_stream_ != nullptr) {
        if (hipStreamDestroy(worker_stream_) != hipSuccess) {
            note(Status::hip_error("hipStreamDestroy(worker)", "destroy failed",
                                   __FILE__, __LINE__));
        }
        worker_stream_ = nullptr;
    }
    hip_control_mask_.clear();
    hip_worker_mask_.clear();
    hsa_control_cu_mask_.clear();
    hsa_worker_cu_mask_.clear();
    shared_wgp_ = false;
    return first;
}

Result<GpuMcuCuPartition> GpuMcuCuPartition::create(
    int device,
    uint32_t control_wgps,
    bool shared_wgp) {
    if (device < 0) {
        return Status::invalid_argument("device must be >= 0", __FILE__, __LINE__);
    }
    if (control_wgps == 0u) {
        return Status::invalid_argument("control WGP count must be nonzero",
                                        __FILE__, __LINE__);
    }

    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        return Status::hip_error("hipGetDeviceProperties", "query failed",
                                 __FILE__, __LINE__);
    }
    if (!gpu_mcu_device_props_supported(prop)) {
        return Status::unsupported("GPU-MCU requires a 32-WGP RDNA4 GPU",
                                   __FILE__, __LINE__);
    }
    const uint32_t units = static_cast<uint32_t>(prop.multiProcessorCount);
    if (units <= control_wgps) {
        return Status::invalid_argument("control WGP must leave worker WGPs",
                                        __FILE__, __LINE__);
    }

    auto cu_count_res = gpu_mcu_hsa_compute_unit_count(device);
    if (!cu_count_res.ok()) return cu_count_res.status();
    const uint32_t cu_count = cu_count_res.value();
    if (cu_count != units * kGpuMcuCusPerWgp) {
        return Status::invalid_state(
            "HSA CU count does not equal 2x the HIP scheduling units",
            __FILE__, __LINE__);
    }

    const uint32_t hip_words = (units + 31u) / 32u;
    std::vector<uint32_t> hip_control(hip_words, 0u);
    std::vector<uint32_t> hip_worker(hip_words, 0u);
    for (uint32_t unit = 0; unit < units; ++unit) {
        if (unit < control_wgps) set_bit(hip_control, unit);
        if (shared_wgp || unit >= control_wgps) set_bit(hip_worker, unit);
    }

    const uint32_t cu_words = (cu_count + 31u) / 32u;
    std::vector<uint32_t> hsa_control(cu_words, 0u);
    std::vector<uint32_t> hsa_worker(cu_words, 0u);
    const uint32_t control_cus = control_wgps * kGpuMcuCusPerWgp;
    for (uint32_t cu = 0; cu < cu_count; ++cu) {
        if (cu < control_cus) set_bit(hsa_control, cu);
        if (shared_wgp || cu >= control_cus) set_bit(hsa_worker, cu);
    }

    const uint32_t expected_worker_wgps = shared_wgp ? units : (units - control_wgps);
    const uint32_t expected_worker_cus = shared_wgp ? cu_count : (cu_count - control_cus);
    if (count_bits(hip_control) != control_wgps ||
        count_bits(hip_worker) != expected_worker_wgps) {
        return Status::invalid_state("invalid HIP mask construction", __FILE__, __LINE__);
    }
    if (count_bits(hsa_control) != control_cus ||
        count_bits(hsa_worker) != expected_worker_cus) {
        return Status::invalid_state("invalid HSA CU mask construction", __FILE__,
                                     __LINE__);
    }
    if (!shared_wgp) {
        for (uint32_t i = 0; i < hip_words; ++i) {
            if ((hip_control[i] & hip_worker[i]) != 0u) {
                return Status::invalid_state("HIP control and worker masks overlap",
                                             __FILE__, __LINE__);
            }
        }
        for (uint32_t i = 0; i < cu_words; ++i) {
            if ((hsa_control[i] & hsa_worker[i]) != 0u) {
                return Status::invalid_state("HSA control and worker CU masks overlap",
                                             __FILE__, __LINE__);
            }
        }
    } else {
        for (uint32_t i = 0; i < hip_words; ++i) {
            if ((hip_control[i] & hip_worker[i]) != hip_control[i]) {
                return Status::invalid_state("shared WGP worker HIP mask must cover control",
                                             __FILE__, __LINE__);
            }
        }
        for (uint32_t i = 0; i < cu_words; ++i) {
            if ((hsa_control[i] & hsa_worker[i]) != hsa_control[i]) {
                return Status::invalid_state("shared WGP worker HSA mask must cover control",
                                             __FILE__, __LINE__);
            }
        }
    }
    if (!aql_cu_mask_is_wgp_paired(hsa_control.data(), cu_count) ||
        !aql_cu_mask_is_wgp_paired(hsa_worker.data(), cu_count)) {
        return Status::invalid_state("HSA CU mask violates WGP pairwise enable",
                                     __FILE__, __LINE__);
    }

    GpuMcuCuPartition out;
    out.device_ = device;
    out.hip_mask_unit_count_ = units;
    out.hip_mask_bit_count_ = hip_words * 32u;
    out.hsa_cu_count_ = cu_count;
    out.hsa_cu_bit_count_ = cu_words * 32u;
    out.control_wgp_count_ = control_wgps;
    out.worker_wgp_count_ = expected_worker_wgps;
    out.exclusive_worker_wgp_count_ = units - control_wgps;
    out.control_cu_count_ = control_cus;
    out.worker_cu_count_ = expected_worker_cus;
    out.shared_wgp_ = shared_wgp;
    out.hip_control_mask_ = std::move(hip_control);
    out.hip_worker_mask_ = std::move(hip_worker);
    out.hsa_control_cu_mask_ = std::move(hsa_control);
    out.hsa_worker_cu_mask_ = std::move(hsa_worker);

    auto fail = [&](Status s) -> Result<GpuMcuCuPartition> {
        (void)out.shutdown();
        return s;
    };

    if (hipExtStreamCreateWithCUMask(&out.control_stream_, out.hip_mask_bit_count_,
                                     out.hip_control_mask_.data()) != hipSuccess) {
        return fail(Status::hip_error("hipExtStreamCreateWithCUMask(control)",
                                      "create failed", __FILE__, __LINE__));
    }
    if (hipExtStreamCreateWithCUMask(&out.worker_stream_, out.hip_mask_bit_count_,
                                     out.hip_worker_mask_.data()) != hipSuccess) {
        return fail(Status::hip_error("hipExtStreamCreateWithCUMask(worker)",
                                      "create failed", __FILE__, __LINE__));
    }

    std::vector<uint32_t> actual(hip_words, 0u);
    if (const Status s = readback_stream_mask(out.control_stream_, actual); !s.ok()) {
        return fail(s);
    }
    if (actual != out.hip_control_mask_) {
        return fail(Status::invalid_state("control stream mask readback mismatch",
                                          __FILE__, __LINE__));
    }
    std::fill(actual.begin(), actual.end(), 0u);
    if (const Status s = readback_stream_mask(out.worker_stream_, actual); !s.ok()) {
        return fail(s);
    }
    if (actual != out.hip_worker_mask_) {
        return fail(Status::invalid_state("worker stream mask readback mismatch",
                                          __FILE__, __LINE__));
    }
    return out;
}

}
