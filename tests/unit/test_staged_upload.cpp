#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/staged_upload.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace shelf;

static int g_fail = 0;

static thread_local bool refuse_pinning, fail_record, fail_event_wait, fail_stream_wait, fail_device_wait;
static thread_local int host_frees;

extern "C" hipError_t __real_hipHostMalloc(void**, size_t, unsigned);
extern "C" hipError_t __wrap_hipHostMalloc(void** ptr, size_t bytes, unsigned flags) {
    return refuse_pinning ? hipErrorMemoryAllocation : __real_hipHostMalloc(ptr, bytes, flags);
}
extern "C" hipError_t __real_hipHostFree(void*);
extern "C" hipError_t __wrap_hipHostFree(void* ptr) {
    ++host_frees;
    return __real_hipHostFree(ptr);
}
extern "C" hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
extern "C" hipError_t __wrap_hipEventRecord(hipEvent_t event, hipStream_t stream) {
    return fail_record ? hipErrorInvalidResourceHandle : __real_hipEventRecord(event, stream);
}
extern "C" hipError_t __real_hipEventSynchronize(hipEvent_t);
extern "C" hipError_t __wrap_hipEventSynchronize(hipEvent_t event) {
    return fail_event_wait ? hipErrorNotReady : __real_hipEventSynchronize(event);
}
extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    return fail_stream_wait ? hipErrorNotReady : __real_hipStreamSynchronize(stream);
}
extern "C" hipError_t __real_hipDeviceSynchronize();
extern "C" hipError_t __wrap_hipDeviceSynchronize() {
    return fail_device_wait ? hipErrorNotReady : __real_hipDeviceSynchronize();
}

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL: %s\n", msg.c_str());
    }
}

static std::vector<std::uint8_t> make_pattern(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint8_t> out(n);
    std::uint32_t x = seed ^ 0x9e3779b9u;
    for (std::size_t i = 0u; i < n; ++i) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        out[i] = static_cast<std::uint8_t>(x & 0xffu);
    }
    return out;
}

static bool verify_device_bytes(const void* dev, const void* expected, std::size_t bytes,
                                hipStream_t stream) {
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    std::vector<std::uint8_t> got(bytes, 0u);
    if (bytes > 0u && hipMemcpy(got.data(), dev, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }
    return std::memcmp(got.data(), expected, bytes) == 0;
}

static void test_edge_and_errors(void* dev, hipStream_t stream) {
    gpu::StagedH2DUploader up(64u * 1024u);
    check(up.upload(nullptr, nullptr, 0u, stream).ok(), "zero-byte 1d null");
    check(up.upload(dev, nullptr, 0u, stream).ok(), "zero-byte 1d");
    check(up.upload_2d(nullptr, 0u, nullptr, 0u, 0u, 4u, stream).ok(), "zero-width 2d");
    check(up.upload_2d(nullptr, 16u, nullptr, 16u, 16u, 0u, stream).ok(), "zero-height 2d");
    check(!up.upload(nullptr, dev, 16u, stream).ok(), "null dst rejected");
    check(!up.upload(dev, nullptr, 16u, stream).ok(), "null src rejected");
    const std::uint8_t dummy[16] = {};
    check(!up.upload_2d(dev, 8u, dummy, 16u, 16u, 1u, stream).ok(), "dst_pitch < width rejected");
    check(!up.upload_2d(dev, 16u, dummy, 8u, 16u, 1u, stream).ok(), "src_pitch < width rejected");
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    for (const std::size_t width : {16u, 65537u}) {
        check(up.upload_2d(dev, max, dummy, width, width, 2, stream).code() == Status::Code::overflow,
              "destination pitch span overflow");
        check(up.upload_2d(dev, width, dummy, max / 2 + 1, width, 3, stream).code() == Status::Code::overflow,
              "source row offset overflow");
    }
    check(up.upload_2d(dev, 16, dummy, 16, 16, max, stream).code() == Status::Code::overflow,
          "contiguous span overflow");
    check(up.shutdown().ok(), "edge shutdown ok");
    check(up.shutdown().ok(), "edge shutdown idempotent");
}

static void test_1d_sizes_and_multichunk(void* dev, std::size_t dev_bytes, hipStream_t stream) {
    gpu::StagedH2DUploader up(64u * 1024u);
    const std::size_t sizes[] = {1u, 7u, 137u, 4097u, 65536u, 65537u, 229383u};
    for (std::size_t idx = 0u; idx < std::size(sizes); ++idx) {
        const std::size_t n = sizes[idx];
        check(n <= dev_bytes, "size fits dev buffer");
        const auto src = make_pattern(n + 13u, static_cast<std::uint32_t>(100u + idx));
        const std::size_t unaligned = 13u;
        check(hipMemsetAsync(dev, 0x5a, n, stream) == hipSuccess, "memset before 1d");
        check(up.upload(dev, src.data() + unaligned, n, stream).ok(),
              "1d upload size=" + std::to_string(n));
        check(verify_device_bytes(dev, src.data() + unaligned, n, stream),
              "1d verify size=" + std::to_string(n));
    }
    check(up.drain().ok(), "1d drain ok");
    check(up.shutdown().ok(), "1d shutdown ok");
}

static void test_2d_strided_and_wide(void* dev, std::size_t dev_bytes, hipStream_t stream) {
    gpu::StagedH2DUploader up(16u * 1024u);

    {
        const std::size_t width = 300u;
        const std::size_t height = 200u;
        const std::size_t src_pitch = 416u;
        const std::size_t dst_pitch = 384u;
        check(dst_pitch * height <= dev_bytes, "2d strided fits dev");
        const auto src = make_pattern(src_pitch * height, 700u);
        check(hipMemsetAsync(dev, 0x33, dst_pitch * height, stream) == hipSuccess,
              "memset before 2d");
        check(up.upload_2d(dev, dst_pitch, src.data(), src_pitch, width, height, stream).ok(),
              "2d multi-chunk upload");
        check(hipStreamSynchronize(stream) == hipSuccess, "2d sync");
        std::vector<std::uint8_t> got(dst_pitch * height, 0u);
        check(hipMemcpy(got.data(), dev, got.size(), hipMemcpyDeviceToHost) == hipSuccess,
              "2d d2h");
        bool exact = true;
        for (std::size_t r = 0u; r < height && exact; ++r) {
            if (std::memcmp(got.data() + r * dst_pitch, src.data() + r * src_pitch, width) != 0) {
                exact = false;
            }
            for (std::size_t c = width; c < dst_pitch && exact; ++c) {
                if (got[r * dst_pitch + c] != 0x33u) exact = false;
            }
        }
        check(exact, "2d multi-chunk exact and pitch padding untouched");
    }

    {
        const std::size_t width = 20u * 1024u + 17u;
        const std::size_t height = 4u;
        const std::size_t src_pitch = width + 31u;
        const std::size_t dst_pitch = width + 63u;
        check(dst_pitch * height <= dev_bytes, "2d wide fits dev");
        const auto src = make_pattern(src_pitch * height, 800u);
        check(hipMemsetAsync(dev, 0x22, dst_pitch * height, stream) == hipSuccess,
              "memset before 2d wide");
        check(up.upload_2d(dev, dst_pitch, src.data(), src_pitch, width, height, stream).ok(),
              "2d wide-row upload");
        check(hipStreamSynchronize(stream) == hipSuccess, "2d wide sync");
        std::vector<std::uint8_t> got(dst_pitch * height, 0u);
        check(hipMemcpy(got.data(), dev, got.size(), hipMemcpyDeviceToHost) == hipSuccess,
              "2d wide d2h");
        bool exact = true;
        for (std::size_t r = 0u; r < height && exact; ++r) {
            if (std::memcmp(got.data() + r * dst_pitch, src.data() + r * src_pitch, width) != 0) {
                exact = false;
            }
        }
        check(exact, "2d wide-row exact");
    }

    {
        const std::size_t width = 1024u;
        const std::size_t height = 40u;
        const auto src = make_pattern(width * height, 900u);
        check(up.upload_2d(dev, width, src.data(), width, width, height, stream).ok(),
              "2d contiguous fast path");
        check(verify_device_bytes(dev, src.data(), width * height, stream),
              "2d contiguous verify");
    }

    check(up.shutdown().ok(), "2d shutdown ok");
}

static void test_readonly_mmap_and_scopes(void* dev, std::size_t dev_bytes, hipStream_t stream) {
    const std::size_t file_bytes = 256u * 1024u;
    check(file_bytes <= dev_bytes, "mmap fits dev");
    const auto payload = make_pattern(file_bytes, 12345u);
    const fs::path path =
        fs::temp_directory_path() / ("shelf_test_staged_ro_" + std::to_string(getpid()) + ".bin");
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    check(fd >= 0, "open temp file");
    void* mapped = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    check(mapped != MAP_FAILED, "PROT_READ mmap");

    if (mapped != MAP_FAILED) {
        const auto* ro = static_cast<const std::uint8_t*>(mapped);
        check(gpu::current_staged_uploader() == nullptr, "no active uploader initially");
        check(gpu::staged_upload_h2d(dev, ro + 37u, 150000u, stream).ok(),
              "one-shot ro mmap 1d");
        check(verify_device_bytes(dev, payload.data() + 37u, 150000u, stream),
              "one-shot ro mmap 1d verify");

        {
            gpu::ScopedStagedH2DUploader outer(32u * 1024u);
            auto* outer_ptr = gpu::current_staged_uploader();
            check(outer_ptr != nullptr, "outer scope active");
            {
                gpu::ScopedStagedH2DUploader inner(16u * 1024u);
                check(gpu::current_staged_uploader() == outer_ptr, "nested scope reuses outer");
                check(gpu::staged_upload_h2d(dev, ro, file_bytes, stream).ok(),
                      "scoped ro mmap 1d");
                check(verify_device_bytes(dev, payload.data(), file_bytes, stream),
                      "scoped ro mmap 1d verify");
                check(inner.shutdown().ok(), "inner shutdown ok");
            }
            check(gpu::current_staged_uploader() == outer_ptr, "outer still active after inner");

            gpu::StagedH2DUploader alternate(4096);
            {
                gpu::ScopedStagedH2DUploader nested(alternate);
                check(gpu::current_staged_uploader() == &alternate, "external scope selects uploader");
            }
            check(gpu::current_staged_uploader() == outer_ptr, "restore outer uploader");

            hipStream_t stream2 = nullptr;
            check(hipStreamCreate(&stream2) == hipSuccess, "create second stream");
            const std::size_t width = 512u;
            const std::size_t height = 100u;
            const std::size_t src_pitch = 1024u;
            const std::size_t dst_pitch = 640u;
            check(gpu::staged_upload_h2d_2d(dev, dst_pitch, ro + 128u, src_pitch, width, height,
                                            stream2)
                      .ok(),
                  "scoped ro mmap 2d on second stream");
            check(hipStreamSynchronize(stream2) == hipSuccess, "sync second stream");
            std::vector<std::uint8_t> got(dst_pitch * height, 0u);
            check(hipMemcpy(got.data(), dev, got.size(), hipMemcpyDeviceToHost) == hipSuccess,
                  "ro mmap 2d d2h");
            bool exact = true;
            for (std::size_t r = 0u; r < height && exact; ++r) {
                if (std::memcmp(got.data() + r * dst_pitch, payload.data() + 128u + r * src_pitch,
                                width) != 0) {
                    exact = false;
                }
            }
            check(exact, "ro mmap 2d exact");
            check(outer.shutdown().ok(), "outer shutdown ok");
            gpu::discard_cleanup_result(hipStreamDestroy(stream2));
        }
        check(gpu::current_staged_uploader() == nullptr, "uploader cleared after outer scope");

        {
            gpu::StagedH2DUploader ephemeral_upload(32u * 1024u);
            hipStream_t ephemeral = nullptr;
            check(hipStreamCreate(&ephemeral) == hipSuccess, "create ephemeral stream");
            check(ephemeral_upload.upload(dev, ro, 12345u, ephemeral).ok(), "upload on ephemeral stream");
            check(hipStreamDestroy(ephemeral) == hipSuccess, "destroy ephemeral stream");
            check(ephemeral_upload.shutdown().ok(), "shutdown after stream destroyed");
            check(verify_device_bytes(dev, payload.data(), 12345u, stream), "upload after stream destroy");
        }

        {
            gpu::StagedH2DUploader alternate(4096);
            gpu::ScopedStagedH2DUploader outer;
            gpu::ScopedStagedH2DUploader inner(alternate);
            check(outer.shutdown().ok(), "close shadowed scope");
            check(gpu::current_staged_uploader() == &alternate, "inner remains bound");
            check(inner.shutdown().ok(), "close inner");
            check(!gpu::current_staged_uploader(), "closed outer stays unbound");
        }

        ::munmap(mapped, file_bytes);
    }

    std::error_code ec;
    fs::remove(path, ec);
}

static void test_failed_fences(void* dev, hipStream_t stream) {
    const auto data = make_pattern(8192, 42);
    for (bool record_error : {false, true}) {
        gpu::StagedH2DUploader up(4096);
        fail_record = record_error;
        check(up.upload(dev, data.data(), 4096, stream).ok() == !record_error, "event record result");
        fail_record = false;
        const int before = host_frees;
        fail_event_wait = fail_device_wait = true;
        check(!up.shutdown().ok() && host_frees == before, "retain slot on failed fence");
        fail_event_wait = fail_device_wait = false;
        check(up.shutdown().ok() && host_frees == before + 1, "release slot after retry");
        check(verify_device_bytes(dev, data.data(), 4096, stream), "retried transfer exact");
    }
    refuse_pinning = true;
    gpu::StagedH2DUploader up(127);
    check(up.upload(dev, data.data(), data.size(), stream).ok(), "pageable multi-chunk upload");
    check(verify_device_bytes(dev, data.data(), data.size(), stream), "pageable exact");
    const auto pitched = make_pattern(256 * 32, 45);
    for (const std::size_t width : {32u, 150u}) {
        check(up.upload_2d(dev, width, pitched.data(), 256, width, 32, stream).ok(), "pageable 2d");
        std::vector<std::uint8_t> expected(width * 32);
        for (std::size_t row = 0; row < 32; ++row)
            std::memcpy(expected.data() + row * width, pitched.data() + row * 256, width);
        check(verify_device_bytes(dev, expected.data(), expected.size(), stream), "pageable 2d exact");
    }
    fail_stream_wait = true;
    check(!up.upload(dev, data.data(), 1, stream).ok(), "pageable stream error");
    fail_stream_wait = false;
    fail_device_wait = true;
    check(!up.upload(dev, data.data(), 1, stream).ok(), "pageable slot held after failed wait");
    fail_device_wait = false;
    check(up.shutdown().ok(), "pageable retry");
    refuse_pinning = false;
}

static void test_two_devices() {
    gpu::StagedH2DUploader up(4096);
    void* buffers[2]{};
    hipStream_t streams[2]{};
    const auto data = make_pattern(32768, 17);
    for (int d : {0, 1}) {
        check(hipSetDevice(d) == hipSuccess, "select device");
        check(hipMalloc(&buffers[d], data.size()) == hipSuccess, "allocate device buffer");
        check(hipStreamCreateWithFlags(&streams[d], hipStreamNonBlocking) == hipSuccess, "create stream");
    }
    for (int d : {0, 1, 0, 1}) {
        check(hipSetDevice(d) == hipSuccess, "change current device");
        check(up.upload(buffers[d], data.data(), 8193, nullptr).ok(), "default stream after switch");
        check(up.upload(static_cast<std::byte*>(buffers[1 - d]) + 8193, data.data() + 8193,
                        8193, streams[1 - d]).ok(), "explicit stream on another device");
        int current = -1;
        check(hipGetDevice(&current) == hipSuccess && current == d, "caller device restored");
    }

    bool success[2]{};
    auto worker = [&](int d) {
        gpu::ScopedStagedH2DUploader scope(up);
        success[d] = hipSetDevice(d) == hipSuccess &&
            gpu::current_staged_uploader() == &up &&
            gpu::staged_upload_h2d(static_cast<std::byte*>(buffers[d]) + 16386,
                                   data.data() + 16386, data.size() - 16386, streams[d]).ok();
    };
    std::thread first(worker, 0), second(worker, 1);
    first.join();
    second.join();
    check(success[0] && success[1], "parallel shared uploader");
    check(up.shutdown().ok(), "two-device shutdown");
    for (int d : {0, 1}) {
        check(hipSetDevice(d) == hipSuccess, "select verification device");
        check(verify_device_bytes(buffers[d], data.data(), data.size(), streams[d]), "two-device bytes");
        check(hipStreamDestroy(streams[d]) == hipSuccess, "destroy stream");
        check(hipFree(buffers[d]) == hipSuccess, "free device buffer");
    }
}

int main(int argc, char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        return 77;
    }

    if (argc == 2 && std::strcmp(argv[1], "--two-devices") == 0) {
        if (count < 2) return 77;
        test_two_devices();
        return g_fail ? 1 : 0;
    }

    const std::size_t dev_bytes = 512u * 1024u;
    void* dev = nullptr;
    if (hipMalloc(&dev, dev_bytes) != hipSuccess) return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        gpu::discard_cleanup_result(hipFree(dev));
        return 1;
    }

    test_edge_and_errors(dev, stream);
    test_failed_fences(dev, stream);
    test_1d_sizes_and_multichunk(dev, dev_bytes, stream);
    test_2d_strided_and_wide(dev, dev_bytes, stream);
    test_readonly_mmap_and_scopes(dev, dev_bytes, stream);

    gpu::discard_cleanup_result(hipStreamSynchronize(stream));
    gpu::discard_cleanup_result(hipStreamDestroy(stream));
    gpu::discard_cleanup_result(hipFree(dev));

    if (g_fail != 0) {
        std::printf("test_staged_upload failed: %d errors\n", g_fail);
        return 1;
    }
    std::printf("all staged_upload checks passed\n");
    return 0;
}
