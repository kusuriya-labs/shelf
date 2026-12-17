#include "qwen4_megakernel/fixture.h"
#include "cvec_fixture.h"

#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

namespace qwen4_megakernel_test {

void run_single(hipStream_t stream) {
    test_eligibility_contract();

    test_contract_fallbacks_result_and_vram_cleanup(stream);
    test_wide_hidden_and_tap_rejection(stream);
    test_invalid_token_id_bounds(stream);
    test_int8_w32_embed_tokens_megakernel(stream);
    test_hybrid_hc_bf16_int8_w32_megakernel(stream);
    test_qsa_long_context_rope_and_over_512_blocks(stream);
    test_qsa_compacted_rotg4_long_context_parity(stream, 4u);
    test_qsa_compacted_rotg4_long_context_parity(stream, 5u);

    run_parity_suite("EXL3-4.0bpw + BF16-KV", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, true, stream);
    run_parity_suite("EXL3-4.0bpw + BF16-KV + eps=1e-4", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, false, stream,
                     false, 1.0f, false, 1e-4f);
    run_parity_suite("EXL3-mixed-grouped + BF16-KV", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, false, stream, true, 1.0f, false);
    run_parity_suite("QSA-rope-factor-1.15 + alt-rope-pos + BF16-KV", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, false, stream, false, 1.15f, true);
    run_parity_suite("EXL3-3.5bpw + ROTG4-k4v4", 3u, true,
                     shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, false, stream);
    run_parity_suite("EXL3-3.5bpw + ROTG4-k5v4", 3u, true,
                     shelf::kernel::KVCacheDType::ROTG4, {5u, 4u, 16u}, false, stream);


    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 2u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 3u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 4u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 7u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + ROTG4-k4v4", 3u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_verify_parity_suite("Verify hybrid BF16+Int8W32 HC + BF16-KV", 3u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream, true, 4u);
    run_verify_parity_suite("Verify hybrid HC + ROTG4-k4v4", 5u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, true);
    run_verify_parity_suite("Verify page-boundary pos=14..17 + BF16-KV", 4u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream, false, 13u);
    run_verify_parity_suite("Verify EXL3-4.0bpw + taps[19,23,27,31,35] + BF16-KV", 8u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream, false, 4u,
                            {19u, 23u, 27u, 31u, 35u});
    run_verify_parity_suite("Verify EXL3-4.0bpw + taps[19,23,27,31,35] + ROTG4-k4v4", 7u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, false, 13u,
                            {19u, 23u, 27u, 31u, 35u});
    run_verify_parity_suite("Verify EXL3-4.0bpw + taps[19,23,27,31,35] + ROTG4-k4v4", 8u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, false, 4u,
                            {19u, 23u, 27u, 31u, 35u});
    for (uint32_t rows : {9u, 15u, 16u}) {
        run_verify_parity_suite("Verify hybrid HC + BF16-KV", rows,
                                shelf::kernel::KVCacheDType::BF16, {}, stream, true);
    }
    run_verify_parity_suite("Verify EXL3-4.0bpw + ROTG4-k4v4", 16u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    test_verify_qsa_batch_size_invariance(stream);
}

void run_cvec_decode(hipStream_t stream) {
    const auto path = cvec_test::write_gguf({{"direction.1", 1}, {"direction.39", 30}}, true);
    if (!context.check(!path.empty(), "write control vectors")) return;
    unsetenv("SHELF_CVEC_SCALE");
    unsetenv("SHELF_CVEC_LAYERS");
    check(setenv("SHELF_CVEC_GGUF", path.c_str(), 1) == 0, "select control vectors");
    const auto& table = shelf::cvec::host_table();
    check(std::remove(path.c_str()) == 0, "remove control vectors");
    unsetenv("SHELF_CVEC_GGUF");
    for (uint32_t layer : {1u, 39u}) {
        if (!context.check(table.covers_for_hidden(layer, 2048u), "load F16 and BF16 layers")) return;
        const auto* v = table.dirs.data() + layer * 2048u;
        check(table.scales[layer] == 1.0f && v[0] == 1.0f &&
              std::all_of(v + 1, v + 2048, [](float x) { return x == 0.0f; }), "unit direction");
    }
    run_parity_suite("cvec BF16-KV", 4u, false, shelf::kernel::KVCacheDType::BF16, {},
                     false, stream, false, 1.0f, false, 1e-6f, true);
    run_parity_suite("cvec RotG4", 3u, true, shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u},
                     false, stream, false, 1.0f, false, 1e-6f, true);
}

void run_multi_verify(hipStream_t stream) {
    auto result = create_test_arena(0, 6ull << 30);
    if (!context.check(result.ok(), "multi_verify arena create")) return;
    auto arena = result.release();
    for (uint32_t bits : {5u, 6u}) {
        for (uint32_t rows : {17u, 33u}) {
            run_multi_verify_parity_suite(arena, bits == 5u ? "Verify EXL3-5bpw" : "Verify EXL3-6bpw",
                                          8u, rows, shelf::kernel::KVCacheDType::ROTG4,
                                          {4u, 4u, 16u}, stream, {}, false, bits);
        }
    }
    for (uint32_t rows : {17u, 31u, 33u, 63u}) {
        run_multi_verify_parity_suite(arena, "Ragged MultiVerify EXL3-4.0bpw + ROTG4-k4v4",
                                      8u, rows, shelf::kernel::KVCacheDType::ROTG4,
                                      {4u, 4u, 16u}, stream);
    }
    run_multi_verify_parity_suite(arena, "MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 8u, 24u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_multi_verify_parity_suite(arena, "MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 4u, 32u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    run_multi_verify_parity_suite(arena, "MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 16u, 48u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    for (uint32_t rows : {17u, 48u, 49u, 64u}) {
        run_multi_verify_parity_suite(arena, "MultiVerify hybrid HC + ROTG4-k4v4", 16u, rows,
                                      shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, {}, true);
    }
    run_multi_verify_parity_suite(arena, "MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 8u, 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    run_multi_verify_parity_suite(arena, "MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 16u, 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    check(arena.shutdown().ok(), "multi verify arena shutdown");
}

void run_batch(hipStream_t stream) {
    auto result = create_test_arena(0, 11ull << 30);
    if (!context.check(result.ok(), "batch arena create")) return;
    auto arena = result.release();
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-4.0bpw + BF16-KV", 2u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-4.0bpw + BF16-KV", 4u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-4.0bpw + BF16-KV", 6u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-4.0bpw + BF16-KV", 16u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 4u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 8u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 16u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 24u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 48u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite(arena, "BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    check(arena.shutdown().ok(), "batch decode arena shutdown");
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse>512 ROTG4-k4v4", 16u, 16u,
                                                 shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse>512 BF16-KV", 8u, 2u,
                                                 shelf::kernel::KVCacheDType::BF16, {}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse boundaries BF16-KV", 7u, 2u,
                                                 shelf::kernel::KVCacheDType::BF16, {}, stream, true);
}

struct Suite {
    const char* name;
    void (*run)(hipStream_t);
};

constexpr Suite suites[] = {
    {"tp", test_verify_tp2_ep2_allreduce_f32_precision},
    {"tp4", test_tp4_allreduce_f32_precision_and_p2p},
    {"single", run_single},
    {"cvec_decode", run_cvec_decode},
    {"multi_verify", run_multi_verify},
    {"batch", run_batch},
};

int run_isolated(char* executable, const Suite& suite) {
    char* args[] = {executable, const_cast<char*>(suite.name), nullptr};
    pid_t pid;
    const int error = posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, args, environ);
    if (error != 0) {
        std::fprintf(stderr, "Cannot launch %s: %s\n", suite.name, std::strerror(error));
        return 1;
    }
    int status = 0;
    pid_t done;
    do {
        done = waitpid(pid, &status, 0);
    } while (done < 0 && errno == EINTR);
    if (done != pid || !WIFEXITED(status)) {
        std::fprintf(stderr, "Abnormal termination of %s (status=%d)\n", suite.name, status);
        return 1;
    }
    return WEXITSTATUS(status);
}

}

int main(int argc, char** argv) {
    using namespace qwen4_megakernel_test;
    if (argc == 1) {
        int result = 0;
        for (const auto& suite : suites) {
            const int rc = run_isolated(argv[0], suite);
            if (rc == 77 && result == 0) return 77;
            if (rc != 0) result = 1;
        }
        return result;
    }
    if (argc != 2) return 1;
    const auto* suite = std::find_if(std::begin(suites), std::end(suites),
        [&](const Suite& s) { return std::strcmp(s.name, argv[1]) == 0; });
    if (suite == std::end(suites)) return 1;
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
    std::printf("=== Qwen4-35B-A3B Megakernel (%s) ===\n", suite->name);
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    check(hipSetDevice(0) == hipSuccess, "hipSetDevice(0)");
    check(shelf::kernel::qwen4_35b_megakernel_supported(),
          "qwen4_35b_megakernel_supported on gfx1201");

    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "hipStreamCreateWithFlags");

    suite->run(stream);

    check(hipStreamDestroy(stream) == hipSuccess, "hipStreamDestroy");
    std::printf("%s (failures=%d)\n", context.failed == 0 ? "PASS" : "FAIL", context.failed);
    return context.failed == 0 ? 0 : 1;
}
