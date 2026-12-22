#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/size_format.h>
#include <shelf/core/status.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/device_allocation_view.h>
#include <cstring>
#include <iostream>

namespace shelf {
namespace gpu {

Result<GpuArena> GpuArena::create(int physical_device, std::size_t capacity_bytes) {
    if (physical_device < 0) {
        return Status::invalid_argument("invalid device", __FILE__, __LINE__);
    }

    if (capacity_bytes == 0) {
        return Status::invalid_argument("capacity must be non-zero", __FILE__, __LINE__);
    }

    auto dev_result = ScopedDevice::create(physical_device);
    if (!dev_result.ok()) {
        return dev_result.status();
    }

    GpuArena arena;
    arena.device_ = physical_device;
    arena.capacity_ = capacity_bytes;
    arena.offset_ = 0;

    const hipError_t e = hipMalloc(&arena.base_, capacity_bytes);
    if (e != hipSuccess || arena.base_ == nullptr) {
        return Status::insufficient_memory(
            std::string("hipMalloc failed: ") + hipGetErrorString(e), __FILE__, __LINE__);
    }
    arena.committed_bytes_ = capacity_bytes;
    return arena;
}

Status GpuArena::shutdown() {
    shutdown_ = true;
    if (!base_) return Status::make_ok();
    auto device = ScopedDevice::create(device_);
    if (!device.ok()) return device.status();

    const auto err = hipFree(base_);
    if (err != hipSuccess) return Status::hip_error("hipFree", hipGetErrorString(err), __FILE__, __LINE__);

    device_ = -1;
    base_ = nullptr;
    capacity_ = 0;
    offset_ = 0;
    committed_bytes_ = 0;
    return Status::make_ok();
}

void GpuArena::release_noexcept() {
    auto error = shutdown();
    if (!error.ok()) std::cerr << "arena cleanup: " << error.message() << std::endl;
}

GpuArena::~GpuArena() noexcept {
    release_noexcept();
}

GpuArena::GpuArena(GpuArena&& other) noexcept
    : GpuArena() {
    *this = std::move(other);
}

GpuArena& GpuArena::operator=(GpuArena&& other) noexcept {
    if (this != &other) {
        std::swap(device_, other.device_);
        std::swap(base_, other.base_);
        std::swap(capacity_, other.capacity_);
        std::swap(offset_, other.offset_);
        std::swap(shutdown_, other.shutdown_);
        std::swap(committed_bytes_, other.committed_bytes_);
        other.release_noexcept();
    }
    return *this;
}

Result<DeviceAllocationView> GpuArena::allocate_aligned(std::size_t bytes, std::size_t alignment) {
    if (shutdown_) {
        return Status::invalid_state("arena shutdown", __FILE__, __LINE__);
    }

    if (device_ < 0) {
        return Status::invalid_state("arena moved from", __FILE__, __LINE__);
    }

    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return Status::invalid_argument("alignment must be power of 2", __FILE__, __LINE__);
    }

    if (bytes == 0) {
        return DeviceAllocationView(nullptr, 0, device_);
    }

    std::size_t aligned_offset;
    auto align_status = checked_align_offset_from_base(
        base_, offset_, alignment, capacity_, aligned_offset, __FILE__, __LINE__);
    if (!align_status.ok()) {
        return align_status;
    }

    if (bytes > capacity_ - aligned_offset) {
        return Status::insufficient_memory(
            "arena capacity exceeded: capacity " + gpu::format_gib(capacity_) +
                " used " + gpu::format_gib(offset_) +
                " requested " + gpu::format_gib(bytes),
            __FILE__, __LINE__);
    }

    offset_ = aligned_offset + bytes;
    void* aligned_ptr = reinterpret_cast<void*>(reinterpret_cast<char*>(base_) + aligned_offset);
    return DeviceAllocationView(aligned_ptr, bytes, device_);
}

Status GpuArena::rewind(std::size_t new_offset, hipStream_t stream) {
    if (shutdown_) {
        return Status::invalid_state("arena shutdown", __FILE__, __LINE__);
    }
    if (device_ < 0 || base_ == nullptr) {
        return Status::invalid_state("arena moved from", __FILE__, __LINE__);
    }
    if (new_offset > offset_) {
        return Status::out_of_range("rewind offset exceeds used bytes", __FILE__, __LINE__);
    }
    const std::size_t bytes = offset_ - new_offset;
    if (bytes > 0u) {
        auto dev_result = ScopedDevice::create(device_);
        if (!dev_result.ok()) {
            return dev_result.status();
        }
        hipError_t err = hipDeviceSynchronize();
        if (err != hipSuccess) {
            return Status::hip_error("hipDeviceSynchronize", hipGetErrorString(err), __FILE__, __LINE__);
        }
        void* dst = static_cast<char*>(base_) + new_offset;
        err = hipMemsetAsync(dst, 0, bytes, stream);
        if (err != hipSuccess) {
            return Status::hip_error("hipMemsetAsync", hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipStreamSynchronize(stream);
        if (err != hipSuccess) {
            return Status::hip_error("hipStreamSynchronize", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    offset_ = new_offset;
    return Status::make_ok();
}

Result<ArenaSet> ArenaSet::create(
    const std::vector<int>& devices,
    std::size_t capacity_bytes) {
    if (devices.empty()) {
        return Status::invalid_argument("devices must not be empty", __FILE__, __LINE__);
    }

    for (std::size_t i = 0; i < devices.size(); ++i) {
        for (std::size_t j = i + 1; j < devices.size(); ++j) {
            if (devices[i] == devices[j]) {
                return Status::invalid_argument("duplicate device in ArenaSet", __FILE__, __LINE__);
            }
        }
    }

    ArenaSet set;
    set.arenas_.reserve(devices.size());

    for (int device : devices) {
        auto arena_result = GpuArena::create(device, capacity_bytes);
        if (!arena_result.ok()) {
            return arena_result.status();
        }

        set.arenas_.push_back(DeviceArena{
            .physical_device = device,
            .arena = arena_result.release(),
        });
    }

    return set;
}

Result<GpuArena*> ArenaSet::for_device(int physical_device) noexcept {
    for (auto& da : arenas_) {
        if (da.physical_device == physical_device) {
            return &da.arena;
        }
    }
    return Status::out_of_range("device not in ArenaSet", __FILE__, __LINE__);
}

Status ArenaSet::shutdown() {
    if (shutdown_) {
        return Status::make_ok();
    }

    Status first_error = Status::make_ok();

    for (auto& da : arenas_) {
        Status err = da.arena.shutdown();
        if (!first_error.ok()) {
            continue;
        }
        if (!err.ok()) {
            first_error = err;
        }
    }

    shutdown_ = first_error.ok();

    return first_error;
}

DeviceAllocationView GpuArena::make_view(void* data, std::size_t bytes, int physical_device) noexcept {
    return DeviceAllocationView(data, bytes, physical_device);
}

Result<DeviceAllocationView> GpuArena::used_prefix_view() const {
    if (shutdown_ || device_ < 0) {
        return Status::invalid_state("arena shutdown", __FILE__, __LINE__);
    }
    if (base_ == nullptr) {
        return Status::invalid_state("arena has no allocation", __FILE__, __LINE__);
    }
    if (offset_ == 0) {
        return Status::invalid_state("arena used prefix is empty", __FILE__, __LINE__);
    }
    return DeviceAllocationView(base_, offset_, device_);
}

} // namespace gpu
} // namespace shelf
