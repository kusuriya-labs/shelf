// P1-2: the mul24 prefill backend choice is a pure host function and can be tested
// without a GPU workload.

#include <shelf/inference/execution/exl3_dispatch_decision.h>
#include <shelf/kernels/optimized/linear/exl3_family/types.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/runtime/execution/weight_table.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_failures = 0;

void check(const char* name, bool ok) {
    if (!ok) {
        std::printf("FAIL %s\n", name);
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool narrow_rates = argc == 2 && std::strcmp(argv[1], "rb32_4bpw") == 0;
    const bool wide_rates = !narrow_rates;
    if (argc == 2) setenv("SHELF_EXL3_PREFILL_MODE", argv[1], 1);
    else unsetenv("SHELF_EXL3_PREFILL_MODE");
    using shelf::execution::exl3_mul24_use_dense;

    // Existing condition: dense_ok && rows >= min && rows*4 <= rowsum_bytes.
    check("dense not ok", !exl3_mul24_use_dense(false, 2048u, 256u, 1ull << 20));
    check("below min rows", !exl3_mul24_use_dense(true, 255u, 256u, 1ull << 20));
    check("rowsum too small", !exl3_mul24_use_dense(true, 2048u, 256u, 2048ull * 4ull - 1ull));
    check("rowsum exact", exl3_mul24_use_dense(true, 2048u, 256u, 2048ull * 4ull));
    check("min row exact", exl3_mul24_use_dense(true, 256u, 256u, 1ull << 20));
    check("decode rows", !exl3_mul24_use_dense(true, 16u, 256u, 1ull << 20));
    check("dense disabled", !exl3_mul24_use_dense(true, 2048u, 0xFFFFFFFFu, 1ull << 20));

    using shelf::execution::exl3_grouped_projection_bits_match;
    check("same 3 bpw beyond 16 rows", !exl3_grouped_projection_bits_match(3u, 3u, 64u));
    check("same 4 bpw", exl3_grouped_projection_bits_match(4u, 4u, 64u));
    check("3 bpw groups at 16 rows", exl3_grouped_projection_bits_match(3u, 3u, 16u));
    check("3 bpw groups beyond 16 rows", !exl3_grouped_projection_bits_match(3u, 3u, 17u));
    check("mixed 3/4 at 1 row", exl3_grouped_projection_bits_match(3u, 4u, 1u));
    check("mixed 4/3 at 16 rows", exl3_grouped_projection_bits_match(4u, 3u, 16u));
    check("mixed 3/4 beyond 16 rows", !exl3_grouped_projection_bits_match(3u, 4u, 17u));
    check("mixed 3/5 rejected", !exl3_grouped_projection_bits_match(3u, 5u, 1u));
    check("mixed 4/8 rejected", !exl3_grouped_projection_bits_match(4u, 8u, 1u));
    check("same 5 bpw", exl3_grouped_projection_bits_match(5u, 5u, 64u));
    check("same 6 bpw", exl3_grouped_projection_bits_match(6u, 6u, 64u));

    {
        using shelf::execution::exl3_prefill_rb32_weight_ok;
        uint32_t dummy_codes = 0u;
        uint16_t dummy_scale = 0u;
        shelf::runtime::WeightSlot w{};
        w.format = shelf::quantization::WeightFormat::Exl3Mul24;
        w.payload.exl3.codes = &dummy_codes;
        w.payload.exl3.suh = &dummy_scale;
        w.payload.exl3.svh = &dummy_scale;
        w.experts = 1u;
        w.rows = 1024u;
        w.cols = 2048u;
        w.k_padded = 2048u;

        w.payload.exl3.ka = 4u;
        check("rb32 4bpw accepted", exl3_prefill_rb32_weight_ok(w));
        w.payload.exl3.ka = 5u;
        check("rb32 5bpw mode", exl3_prefill_rb32_weight_ok(w) == wide_rates);
        w.payload.exl3.ka = 6u;
        check("rb32 6bpw mode", exl3_prefill_rb32_weight_ok(w) == wide_rates);
        w.payload.exl3.ka = 3u;
        check("rb32 3bpw rejected", !exl3_prefill_rb32_weight_ok(w));
        w.payload.exl3.half_rate = true;
        check("rb32 half_rate accepted", exl3_prefill_rb32_weight_ok(w));
        w.payload.exl3.half_rate = false;
        w.payload.exl3.ka = 0u;
        w.payload.exl3.rate_blocks = &dummy_codes;
        check("rb32 rate_blocks accepted", exl3_prefill_rb32_weight_ok(w));
        w.payload.exl3.rate_blocks = nullptr;
        w.payload.exl3.ka = 5u;
        w.rows = 192u;
        check("rb32 unaligned rows rejected", !exl3_prefill_rb32_weight_ok(w));
        w.rows = 1024u;
        w.experts = 8u;
        check("rb32 grouped experts rejected", !exl3_prefill_rb32_weight_ok(w));
    }

    // The decision struct keeps the independent axes and has no fallback by default.
    shelf::execution::Exl3DispatchDecision d;
    check("default direct", d.backend == shelf::kernel::exl3_detail::Exl3Backend::Direct);
    check("default no reason", d.fallback_reason == nullptr);
    check("default mul24", d.codebook == shelf::kernel::Exl3Codebook::Mul24);
    check("default decode", d.phase == shelf::kernel::Exl3Phase::Decode);

    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d FAILURES\n", g_failures);
    return 1;
}
