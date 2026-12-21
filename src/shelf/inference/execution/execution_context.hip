#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/weight_slot_validation.h>
#include <shelf/core/gpu/cleanup.h>

#include <atomic>
#include <vector>

namespace shelf::execution {

namespace {

std::atomic<int> g_workspace_poison_7f_mode{-1};

}

void set_workspace_poison_7f_for_testing(bool enabled) noexcept {
    g_workspace_poison_7f_mode.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool workspace_poison_7f_enabled() noexcept {
    return g_workspace_poison_7f_mode.load(std::memory_order_relaxed) > 0;
}

Status upload_host_weight_table(
    const ::shelf::runtime::WeightTableView& weights,
    ::shelf::runtime::WeightSlot** out,
    hipStream_t stream) {
    if (out == nullptr) {
        return Status::invalid_argument("weight table out is null", __FILE__, __LINE__);
    }
    *out = nullptr;
    std::vector<::shelf::runtime::WeightSlot> host(weights.count);
    for (size_t i = 0; i < weights.count; ++i) {
        auto s = weights.at(i);
        Status vst = validate_host_weight_slot(s, i);
        if (!vst.ok()) return vst;
        host[i] = s;
    }
    ::shelf::runtime::WeightSlot* dev = nullptr;
    hipError_t err = hipMalloc(
        reinterpret_cast<void**>(&dev), sizeof(::shelf::runtime::WeightSlot) * host.size());
    if (err != hipSuccess) {
        return Status::hip_error(
            "hipMalloc weight table", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = hipMemcpyAsync(
        dev, host.data(), sizeof(::shelf::runtime::WeightSlot) * host.size(),
        hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        shelf::gpu::discard_cleanup_result(hipFree(dev));
        return Status::hip_error(
            "hipMemcpy weight table", hipGetErrorString(err), __FILE__, __LINE__);
    }
    *out = dev;
    return Status::make_ok();
}

Status upload_host_parameter_table(
    const ::shelf::runtime::StaticParameterTableView& params,
    ::shelf::runtime::StaticParameterSlot** out,
    hipStream_t stream) {
    if (out == nullptr) {
        return Status::invalid_argument("parameter table out is null", __FILE__, __LINE__);
    }
    *out = nullptr;
    std::vector<::shelf::runtime::StaticParameterSlot> host(params.count);
    for (size_t i = 0; i < params.count; ++i) {
        host[i] = params.slots[i];
    }
    ::shelf::runtime::StaticParameterSlot* dev = nullptr;
    const size_t bytes = sizeof(::shelf::runtime::StaticParameterSlot) * host.size();
    hipError_t err = hipMalloc(reinterpret_cast<void**>(&dev), bytes);
    if (err != hipSuccess) {
        return Status::hip_error(
            "hipMalloc parameter table", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = hipMemcpyAsync(dev, host.data(), bytes, hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        shelf::gpu::discard_cleanup_result(hipFree(dev));
        return Status::hip_error(
            "hipMemcpy parameter table", hipGetErrorString(err), __FILE__, __LINE__);
    }
    *out = dev;
    return Status::make_ok();
}

}
