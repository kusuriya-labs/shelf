#include "qwen4_megakernel/fixture.h"

int main() {
    using namespace qwen4_megakernel_test;
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
    std::printf("=== Qwen4-35B-A3B B=1 Decode Megakernel (GPU Parity & Launch Reduction) ===\n");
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

    for (uint32_t bits : {5u, 6u}) {
        for (uint32_t rows : {17u, 33u}) {
            run_multi_verify_parity_suite(bits == 5u ? "Verify EXL3-5bpw" : "Verify EXL3-6bpw",
                                          8u, rows, shelf::kernel::KVCacheDType::ROTG4,
                                          {4u, 4u, 16u}, stream, {}, false, bits);
        }
    }
    for (uint32_t rows : {17u, 31u, 33u, 63u}) {
        run_multi_verify_parity_suite("Ragged MultiVerify EXL3-4.0bpw + ROTG4-k4v4",
                                      8u, rows, shelf::kernel::KVCacheDType::ROTG4,
                                      {4u, 4u, 16u}, stream);
    }
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 8u, 24u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 4u, 32u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 16u, 48u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    for (uint32_t rows : {17u, 48u, 49u, 64u}) {
        run_multi_verify_parity_suite("MultiVerify hybrid HC + ROTG4-k4v4", 16u, rows,
                                      shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, {}, true);
    }
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 8u, 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 16u, 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    test_verify_tp2_ep2_allreduce_f32_precision(stream);

    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 2u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 4u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 6u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 16u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 4u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 8u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 16u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 24u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 48u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse>512 ROTG4-k4v4", 16u, 16u,
                                                 shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse>512 BF16-KV", 8u, 2u,
                                                 shelf::kernel::KVCacheDType::BF16, {}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse boundaries BF16-KV", 7u, 2u,
                                                 shelf::kernel::KVCacheDType::BF16, {}, stream, true);

    check(hipStreamDestroy(stream) == hipSuccess, "hipStreamDestroy");
    std::printf("%s (failures=%d)\n", context.failed == 0 ? "PASS" : "FAIL", context.failed);
    return context.failed == 0 ? 0 : 1;
}
