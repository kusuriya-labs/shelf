#include "inkling2_gpu/fixture.h"
#include <shelf/core/gpu/gfx_arch.h>

int main(int argc, char** argv) {
    using namespace inkling2_gpu_test;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        const bool real = argc == 3 && std::string_view(argv[1]) == "real";
        const bool exl = argc == 3 && std::string_view(argv[1]) == "exl3";
        check(argc == 2 || real || exl, "missing checkpoint path");
        const char* dir = real ? std::getenv(argv[2]) : exl ? argv[2] : argv[1];
        if (real && (!dir || !*dir)) {
            std::puts("Set SHELF_INKLING2_MODEL_DIR to run the real-checkpoint test");
            return 77;
        }
        int count = 0;
        hip(hipGetDeviceCount(&count));
        check(count == 1, "run with exactly one broker-assigned GPU");
        hipDeviceProp_t props{};
        hip(hipGetDeviceProperties(&props, 0));
        check(shelf::gpu::is_rdna4_arch_name(props.gcnArchName), "requires RDNA4 (gfx1201/gfx1200)");
        std::printf("device: %s (%s)\n", props.name, props.gcnArchName);
        const std::size_t mib = 1024 * 1024;
        auto arena = require(shelf::gpu::GpuArena::create(0, (real ? 19456 : exl ? 128 : 64) * mib));
        if (real || exl) real_end_to_end(dir, arena, exl || std::string_view(argv[2]) == "SHELF_INKLING2_EXL3_DIR", exl);
        else {
            const auto host = require(HostCheckpoint::open(dir));
            kernels(host, arena);
            batched_kernels(host);
            end_to_end(dir, host, arena);
        }
        check(arena.shutdown());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
