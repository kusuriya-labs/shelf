#include "exl3_mul24/fixture.h"

int main(int argc, char** argv) {
    using namespace exl3_mul24_test;
    if (argc == 4 && std::strcmp(argv[1], "--checkpoint") == 0)
        return checkpoint_gemm(argv[2], argv[3]) ? 0 : 1;
    if (argc != 1) return 1;
    bool ok = true;
    if (std::getenv("EXL3_BENCH")) {
        for (uint32_t rows : {1u, 4u, 16u, 64u, 256u, 600u}) { bench_case(rows, 17408, 5120, 4); }
        bench_case(1, 5120, 17408, 4); bench_case(600, 5120, 17408, 4); bench_case(1, 12288, 5120, 4); bench_case(1, 248320, 5120, 6);
        return 0;
    }
    ok &= super64_tail_parity();
    ok &= row_parity(4u);
    ok &= row_parity(6u);
    ok &= row_parity(4u, 5120u, 17408u);
    ok &= row_parity(4u, 17408u, 5120u);
    ok &= row_parity(4u, 17408u, 5120u, 16u);
    ok &= head_row_parity();
    for (uint32_t rows : {1u, 5u, 16u, 17u, 33u, 70u}) ok &= run_case(rows, 256, 256, 4, 1234u + rows);
    ok &= test_8a8_rb32_and_super64_gemmd(129, 384, 512, 400, 918, 0, true);
    ok &= run_case(19, 384, 256, 0, 917u, 2, false, true);
    for (uint32_t rate : {5u, 7u, 9u}) {
        ok &= run_case(1, 128, 256, rate / 2u, rate, 2, true);
        ok &= run_case(19, 128, 256, rate / 2u, rate, 1, true);
        ok &= test_8a8_rb32_and_super64_gemmd(129, 256, 512, 272, rate, rate);
    }
    for (uint32_t bits = 1; bits <= 8; ++bits) ok &= run_case(19, 128, 256, bits, 77u + bits);
    ok &= run_case(40, 384, 640, 6, 99u);
    // More flagged rows than slots (rows / 8 rounded up to 16): the surplus rows stay on the row-scale path.
    ok &= run_case(100, 128, 768, 4, 98u);
    // Full-row CTAs and the swizzled grid: 1024 rows is a multiple of the 128-row CTA, 129 is not.
    ok &= run_case(128, 128, 256, 4, 200u);
    ok &= run_case(129, 128, 256, 4, 201u);
    ok &= run_case(1024, 128, 256, 4, 202u);
    // Mid-size batches (17..64 rows) run K-split too: MT = 2, 3 and 4 row tiles, with even / uneven / tail splits.
    ok &= run_case(17, 256, 1024, 4, 11u, 3u);
    ok &= run_case(17, 384, 640, 3, 21u, 3u);
    ok &= run_case(24, 384, 640, 3, 22u, 4u);
    ok &= run_case(31, 384, 640, 3, 23u, 5u);
    ok &= run_case(32, 384, 640, 3, 12u, 5u);
    ok &= three_bit_mt2_bf16_parity(17408u, 5120u, 3001u);
    ok &= three_bit_mt2_bf16_parity(5120u, 17408u, 3002u);
    ok &= three_bit_mt2_bf16_parity(12288u, 5120u, 3003u);
    ok &= three_bit_mt2_bf16_parity(5120u, 6144u, 3004u);
    ok &= three_bit_mt2_bf16_parity(6144u, 5120u, 3005u);
    ok &= three_bit_mt2_bf16_parity(1024u, 5120u, 3006u);
    ok &= three_bit_mt2_bf16_parity(5120u, 5120u, 3007u);
    ok &= run_case(33, 256, 1024, 4, 13u, 4u);
    ok &= run_case(48, 384, 896, 5, 14u, 7u);
    ok &= run_case(49, 256, 1280, 4, 15u, 5u);
    ok &= run_case(64, 384, 1024, 6, 16u, 2u);
    ok &= mid_row_splits_constant(4u, 17408u, 5120u);
    ok &= mid_row_splits_constant(4u, 5120u, 17408u);
    ok &= mid_row_splits_constant(4u, 5120u, 5120u);
    // split-K (decode-sized rows only): even and uneven splits, including a split that owns a short tail.
    ok &= run_case(1, 256, 256, 4, 5u, 2u);
    ok &= run_case(7, 384, 640, 4, 6u, 3u);
    ok &= run_case(16, 256, 1024, 6, 7u, 8u);
    ok &= run_case(5, 128, 896, 5, 8u, 4u);
    ok &= rowprepare_deterministic(1024u, 5120u, 3u);
    ok &= rowprepare_deterministic(512u, 5120u, 16u);
    ok &= rowprepare_deterministic(8192u, 640u, 5u);
    ok &= rowprepare_deterministic(4099u, 640u, 16u);
    ok &= rowprepare_deterministic(1025u, 640u, 1u);
    ok &= test_fused_rotate_quantize_rowscale(64u, 5120u, 301u);
    ok &= test_fused_rotate_quantize_rowscale(64u, 17408u, 302u);
    ok &= test_fused_attn_gdn_rotate_quantize_rowscale(64u, 4096u, 303u);
    ok &= test_8a8_rb32_and_super64_gemmd(129u, 256u, 512u, 256u, 401u);
    ok &= test_8a8_rb32_and_super64_gemmd(255u, 512u, 256u, 528u, 402u);
    for (uint32_t rate : {10u, 12u}) {
        ok &= test_8a8_rb32_and_super64_gemmd(64u, 512u, 256u, 512u, 404u, rate);
        ok &= test_8a8_rb32_and_super64_gemmd(65u, 512u, 256u, 514u, 405u, rate);
        ok &= test_8a8_rb32_and_super64_gemmd(65u, 640u, 256u, 640u, 406u, rate);
        ok &= test_8a8_rb32_and_super64_gemmd(129u, 384u, 640u, 384u, 403u, rate);
    }
    ok &= test_prefill_producers_exact();
    std::printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
