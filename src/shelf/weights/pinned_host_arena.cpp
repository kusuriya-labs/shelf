#include <shelf/weights/pinned_host_arena.h>

#include <shelf/core/gpu/cleanup.h>

#include <hip/hip_runtime.h>

#include <vector>
#include <sys/mman.h>
#include <cstring>
#include <cerrno>

namespace shelf::weights {

struct PinnedHostArena::State {
    struct Block {
        void* ptr;
        std::size_t mapped;
        void release() {
            if (mapped) {
                shelf::gpu::discard_cleanup_result(hipHostUnregister(ptr));
                munmap(ptr, mapped);
            } else {
                shelf::gpu::discard_cleanup_result(hipHostFree(ptr));
            }
        }
    };
    std::vector<Block> blocks;
    std::size_t used = 0u;

    ~State() noexcept {
        for (auto& block : blocks) block.release();
    }
};

PinnedHostArena::PinnedHostArena() : state_(std::make_shared<State>()) {}

Status PinnedHostArena::allocate(std::size_t bytes, void** out, bool small_pages) {
    if (out == nullptr) {
        return Status::invalid_argument("pinned host allocate needs an out pointer", __FILE__,
                                        __LINE__);
    }
    *out = nullptr;
    if (bytes == 0u) {
        return Status::invalid_argument("pinned host allocate needs bytes", __FILE__,
                                        __LINE__);
    }
    void* ptr = nullptr;
    hipError_t err;
    if (small_pages) {
        ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) return Status::insufficient_memory(std::strerror(errno), __FILE__, __LINE__);
        if (madvise(ptr, bytes, MADV_NOHUGEPAGE) != 0) {
            auto status = Status::invalid_state(std::strerror(errno), __FILE__, __LINE__);
            munmap(ptr, bytes);
            return status;
        }
        err = hipHostRegister(ptr, bytes, hipHostRegisterMapped | hipHostRegisterPortable);
        if (err != hipSuccess && err != hipErrorOutOfMemory) {
            (void)hipGetLastError();
            err = hipHostRegister(ptr, bytes, hipHostRegisterMapped);
        }
        if (err != hipSuccess) munmap(ptr, bytes);
    } else {
        err = hipHostMalloc(&ptr, bytes, hipHostMallocMapped | hipHostMallocPortable);
        if (err != hipSuccess && err != hipErrorOutOfMemory) {
            (void)hipGetLastError();
            ptr = nullptr;
            err = hipHostMalloc(&ptr, bytes, hipHostMallocMapped);
        }
    }
    if (err != hipSuccess) {
        return Status::hip_error("hipHostMalloc", hipGetErrorString(err), __FILE__, __LINE__);
    }
    void* dev_ptr = nullptr;
    const hipError_t dev_err = hipHostGetDevicePointer(&dev_ptr, ptr, 0);
    if (dev_err != hipSuccess || dev_ptr == nullptr || dev_ptr != ptr) {
        if (small_pages) {
            shelf::gpu::discard_cleanup_result(hipHostUnregister(ptr));
            munmap(ptr, bytes);
        } else {
            shelf::gpu::discard_cleanup_result(hipHostFree(ptr));
        }
        if (dev_err != hipSuccess) {
            return Status::hip_error("hipHostGetDevicePointer", hipGetErrorString(dev_err),
                                     __FILE__, __LINE__);
        }
        return Status::unsupported("pinned host allocation is not unified with device pointer",
                                   __FILE__, __LINE__);
    }
    state_->blocks.push_back({ptr, small_pages ? bytes : 0});
    state_->used += bytes;
    *out = ptr;
    return Status::make_ok();
}

void PinnedHostArena::release() noexcept {
    for (auto& block : state_->blocks) block.release();
    state_->blocks.clear();
    state_->used = 0u;
}

std::size_t PinnedHostArena::used() const noexcept { return state_->used; }

bool PinnedHostArena::empty() const noexcept { return state_->blocks.empty(); }

}  // namespace shelf::weights
