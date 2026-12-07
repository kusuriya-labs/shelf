#include <shelf/runtime/gdn_checkpoint.h>

#include <limits>
#include <type_traits>

namespace shelf::runtime {
namespace {

static_assert(std::is_same_v<state::GdnStateScalar, float>);

template<bool Pack>
__global__ void gdn_checkpoint_kernel(float* state, float* maxima, int8_t* codes,
                                      std::size_t rows, unsigned width) {
    const unsigned lane = threadIdx.x % 32;
    const std::size_t row = std::size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    state += row * width;
    codes += row * width;
    if constexpr (Pack) {
        float peak = 0;
        for (unsigned col = lane; col < width; col += 32) {
            const float x = state[col];
            if (isfinite(x)) peak = fmaxf(peak, fabsf(x));
        }
        for (unsigned step = 16; step; step /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, step, 32));
        if (lane == 0) maxima[row] = peak;
        for (unsigned col = lane; col < width; col += 32) {
            const float x = state[col];
            codes[col] = peak > 0 && isfinite(x)
                ? static_cast<int8_t>(rintf((x / peak) * 127.0f)) : 0;
        }
    } else {
        const float peak = maxima[row];
        for (unsigned col = lane; col < width; col += 32)
            state[col] = peak * (static_cast<float>(codes[col]) / 127.0f);
    }
}

}

Status transfer_gdn_checkpoint(const state::GdnStatePoolDeviceView& view,
                               state::SequenceSlotId slot, std::byte* host,
                               hipMemcpyKind direction, hipStream_t stream,
                               void* staging) {
    if (!host || slot >= view.max_sequences ||
        (direction != hipMemcpyDeviceToHost && direction != hipMemcpyHostToDevice))
        return Status::invalid_argument("invalid GDN checkpoint transfer", __FILE__, __LINE__);
    if (!view.num_gdn_states || !view.recurrent_slot_stride) return Status::make_ok();
    if (!view.head_v || view.recurrent_slot_stride % view.head_v != 0u || !view.recurrent_base)
        return Status::invalid_argument("invalid GDN checkpoint geometry", __FILE__, __LINE__);
    const auto conv_bytes = view.conv_slot_stride * sizeof(bf16_t);
    if (conv_bytes != 0u && !view.conv_base)
        return Status::invalid_argument("missing GDN conv buffer", __FILE__, __LINE__);
    const bool save = direction == hipMemcpyDeviceToHost;
    const auto rows = view.recurrent_slot_stride / view.head_v;
    const auto bytes = gdn_checkpoint_packed_bytes(view);
    const auto block_count = (rows + 3u) / 4u;
    if (block_count > std::numeric_limits<unsigned>::max())
        return Status::invalid_argument("GDN checkpoint row count overflow", __FILE__, __LINE__);
    auto* conv = view.conv_base + slot * view.conv_slot_stride;
    auto* recurrent = view.recurrent_base + slot * view.recurrent_slot_stride;
    auto* packed_host = host + ((conv_bytes + 255u) & ~std::size_t(255u));
    float* maxima = static_cast<float*>(staging);
    const bool owned_staging = maxima == nullptr;
    hipError_t err = hipSuccess;
    if (owned_staging) {
        err = hipMallocAsync(&maxima, bytes, stream);
        if (err != hipSuccess)
            return Status::hip_error("GDN checkpoint staging", hipGetErrorString(err), __FILE__, __LINE__);
    }
    auto* codes = reinterpret_cast<int8_t*>(maxima + rows);
    const auto blocks = static_cast<unsigned>(block_count);
    if (save) {
        gdn_checkpoint_kernel<true><<<blocks, 128, 0, stream>>>(recurrent, maxima, codes, rows, view.head_v);
        err = hipGetLastError();
        if (err == hipSuccess) err = hipMemcpyAsync(packed_host, maxima, bytes, direction, stream);
        if (err == hipSuccess && conv_bytes != 0u) err = hipMemcpyAsync(host, conv, conv_bytes, direction, stream);
    } else {
        err = hipMemcpyAsync(maxima, packed_host, bytes, direction, stream);
        if (err == hipSuccess) {
            gdn_checkpoint_kernel<false><<<blocks, 128, 0, stream>>>(recurrent, maxima, codes, rows, view.head_v);
            err = hipGetLastError();
        }
        if (err == hipSuccess && conv_bytes != 0u) err = hipMemcpyAsync(conv, host, conv_bytes, direction, stream);
    }
    if (owned_staging) {
        const auto free_err = hipFreeAsync(maxima, stream);
        if (err == hipSuccess) err = free_err;
    }
    if (err != hipSuccess)
        return Status::hip_error("GDN checkpoint transfer", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

}
