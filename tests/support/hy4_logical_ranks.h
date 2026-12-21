#pragma once

#include <shelf/models/hy4_flash/kernels/ops.h>
#include <cstdlib>

namespace shelf::hy4 {
inline void logical_head_ranks(Residency &gpu, int ranks) {
    gpu.ranks = ranks;
    for (int r = 1; r < ranks; ++r) {
        gpu.physical[r] = 0;
        constexpr size_t work = 512 << 20, bytes = work;
        auto result = gpu::GpuArena::create(0, bytes);
        if (!result.ok())
            throw std::runtime_error(result.status().message());
        gpu.arenas.push_back(result.release());
        auto memory = gpu.arenas.back().allocate_aligned(bytes, 256);
        if (!memory.ok())
            throw std::runtime_error(memory.status().message());
        Region buffer{static_cast<uint8_t *>(memory.value().data()), bytes};
        gpu.workspace[r] = {static_cast<uint8_t *>(buffer.next(work)), work};
        checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
    }
    const auto transport = std::getenv("SHELF_HY4_TP_TRANSPORT");
    const bool host = transport && std::string_view(transport) == "host";
    for (int r = 0; r < ranks; ++r)
        for (int other = 0; other < ranks; ++other)
            if (other != r) {
                gpu.peer[r][other] = !host;
            }
}
}
