#include <shelf/models/hy4_flash/kernels/ops.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

using namespace shelf::hy4;


namespace {
void check_probe_fallback(int source, int destination) {
    constexpr size_t probe_bytes = 4096;
    for (const char *mode : {"push", "peer"}) {
        for (bool corrupt : {false, true}) {
            setenv("SHELF_HY4_TP_TRANSPORT", mode, 1);
            Checkpoint model;
            Residency gpu(model, 64);
            gpu.ranks = gpu.tp_size = 2;
            gpu.physical[0] = source;
            gpu.physical[1] = destination;
            for (int r = 0; r < 2; ++r) {
                checked(hipSetDevice(gpu.physical[r]));
                const size_t total = probe_bytes;
                auto arena = shelf::gpu::GpuArena::create(gpu.physical[r], total);
                if (!arena.ok())
                    throw std::runtime_error(arena.status().message());
                gpu.arenas.push_back(arena.release());
                auto memory = gpu.arenas.back().allocate_aligned(total, 256);
                if (!memory.ok())
                    throw std::runtime_error(memory.status().message());
                auto *base = static_cast<uint8_t *>(memory.value().data());
                gpu.workspace[r] = {base, probe_bytes};
                checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
            }
            const bool host_reduce = gpu.configure_transports(
                corrupt ? static_cast<Residency::PeerProbe>(
                              [](void *dst, int dst_rank, const void *src, int src_rank, size_t n, hipStream_t stream,
                                 bool) -> bool {
                                  if (src_rank == 0 && dst_rank == 1)
                                      return hipMemsetAsync(dst, 0x5a, n, stream) == hipSuccess;
                                  peer_copy(dst, src, n, stream);
                                  return true;
                              })
                        : static_cast<Residency::PeerProbe>(
                              [](void *dst, int dst_rank, const void *src, int src_rank, size_t n, hipStream_t stream,
                                 bool) -> bool {
                                  if (src_rank == 0 && dst_rank == 1)
                                      return false;
                                  peer_copy(dst, src, n, stream);
                                  return true;
                              }));
            unsetenv("SHELF_HY4_TP_TRANSPORT");
            const bool forward_peer = gpu.push ? gpu.peer[0][1] : gpu.peer[1][0];
            const bool reverse_peer = gpu.push ? gpu.peer[1][0] : gpu.peer[0][1];
            if (!host_reduce || forward_peer || !reverse_peer)
                throw std::runtime_error("プローブ失敗時の方向別 host フォールバック状態が不正です");
            gpu.shutdown();
            std::fprintf(stderr, "probe fallback mode=%s corrupt=%d pass\n", mode, int(corrupt));
        }
    }
}
}

int main() {
    try {
        int count = 0;
        auto status = hipGetDeviceCount(&count);
        if (status == hipErrorNoDevice || (status == hipSuccess && count == 0))
            return 77;
        checked(status);
        for (int source = 0; source < count; ++source)
            for (int destination = 0; destination < count; ++destination)
                if (source != destination || count == 1) {
                    std::fprintf(stderr, "peer 転送 GPU %d → GPU %d\n", source, destination);
                    if (source == 0)
                        check_probe_fallback(source, destination);
                }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
