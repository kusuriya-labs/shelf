#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf {
namespace qwen4_hybrid {

// Arena allocation and host-to-device helpers the Qwen4 loaders use while assembling one
// weight plane. They are arena-only: no stream, pool or owner is created here.

inline constexpr std::uint64_t kQwen4TensorAlignment = 256u;

inline gpu::Tensor qwen4_alloc_u8(std::uint64_t bytes,
                                  const std::vector<std::size_t>& shape,
                                  const std::vector<std::size_t>& strides,
                                  gpu::GpuArena& arena) {
    auto view =
        arena.allocate_aligned(static_cast<std::size_t>(bytes), kQwen4TensorAlignment);
    if (!view.ok()) return {};
    auto tensor = gpu::Tensor::create<std::uint8_t>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

inline gpu::Tensor qwen4_alloc_u16(std::uint64_t bytes,
                                   const std::vector<std::size_t>& shape,
                                   const std::vector<std::size_t>& strides,
                                   gpu::GpuArena& arena) {
    auto view =
        arena.allocate_aligned(static_cast<std::size_t>(bytes), kQwen4TensorAlignment);
    if (!view.ok()) return {};
    auto tensor = gpu::Tensor::create<std::uint16_t>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

inline gpu::Tensor qwen4_alloc_i32(std::uint64_t count,
                                   const std::vector<std::size_t>& shape,
                                   const std::vector<std::size_t>& strides,
                                   gpu::GpuArena& arena) {
    auto view = arena.allocate_aligned(
        static_cast<std::size_t>(count * sizeof(std::int32_t)), kQwen4TensorAlignment);
    if (!view.ok()) return {};
    auto tensor = gpu::Tensor::create<std::int32_t>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

inline gpu::Tensor qwen4_alloc_f32(const std::vector<std::size_t>& shape,
                                   const std::vector<std::size_t>& strides,
                                   gpu::GpuArena& arena) {
    std::size_t count = 1;
    for (const std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(float), kQwen4TensorAlignment);
    if (!view.ok()) return {};
    auto tensor = gpu::Tensor::create<float>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

inline Status qwen4_copy_async(void* dst, const void* src, std::size_t bytes,
                               hipStream_t stream, const char* what) {
    const hipError_t error =
        hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
    if (error != hipSuccess) {
        return Status::hip_error(what, hipGetErrorString(error), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

inline Status qwen4_copy_from_staging(void* dst, const void* src, std::size_t bytes,
                                      hipStream_t stream, const char* what) {
    Status st = qwen4_copy_async(dst, src, bytes, stream, what);
    if (!st.ok()) return st;
    const hipError_t error = hipStreamSynchronize(stream);
    if (error != hipSuccess) {
        return Status::hip_error(what, hipGetErrorString(error), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace qwen4_hybrid
}  // namespace shelf
