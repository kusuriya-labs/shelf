#include <shelf/runtime/local_runtime.h>

#include <cstdio>

int main() {
    auto result = shelf::gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
    if (!result.ok()) {
        std::fprintf(stderr, "arena: %s\n", result.status().message().c_str());
        return 1;
    }
    auto arena = result.release();
    hipStream_t stream = nullptr;
    bool ok = hipStreamCreate(&stream) == hipSuccess;
    if (ok) {
        shelf::runtime::LocalRuntime local;
        local.bind(0, stream, arena);
        for (const auto pages : {1u << 30u, 1u << 17u}) {
            const auto status = local.create_kv_pool(
                pages, 16u, 1u, 1u, 16u, shelf::kernel::KVCacheDType::BF16, {});
            if (status.ok() || local.kv_pool_ready() || local.executor_ready()) ok = false;
            if (pages == (1u << 17u) && status.code() != shelf::Status::Code::insufficient_memory)
                ok = false;
        }
        if (!local.shutdown().ok()) ok = false;
        if (!local.shutdown().ok()) ok = false;
        if (hipStreamDestroy(stream) != hipSuccess) ok = false;
    }
    if (!arena.shutdown().ok()) ok = false;
    std::printf("test_local_runtime_kv_failure: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
