#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/kernels/optimized/linear/bf16.h>

#include <cstdio>
#include <optional>

namespace {

int passed = 0;
int failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        passed++;
    } else {
        failed++;
        std::printf("FAIL: %s\n", name);
    }
}

using shelf::kernel::Bf16GemmConfig;
using shelf::kernel::Bf16GemmConfigId;
using shelf::kernel::Fp8FinegrainedGemmConfig;
using shelf::kernel::Fp8FinegrainedGemmConfigId;
using shelf::kernel::Mxfp4GemmConfig;
using shelf::kernel::Mxfp4GemmConfigId;
using shelf::execution::Bf16GemmSelectorInput;
using shelf::execution::Fp8FinegrainedGemmSelectorInput;
using shelf::execution::Mxfp4GemmSelectorInput;
using shelf::execution::select_bf16_gemm_config;
using shelf::execution::select_fp8_finegrained_gemm_config;
using shelf::execution::select_mxfp4_gemm_config;

std::optional<Bf16GemmConfig> sel_bf16(uint32_t rows, uint32_t out_features, uint32_t k,
                                       uint32_t stride, bool weight_aligned, bool input_aligned,
                                       bool allow_exact_rows, bool allow_dot2_rows = false) {
    Bf16GemmSelectorInput in;
    in.rows = rows;
    in.out_features = out_features;
    in.k = k;
    in.input_row_stride = stride != 0u ? stride : k;
    in.weight_aligned16 = weight_aligned;
    in.input_aligned16 = input_aligned;
    in.allow_exact_rows = allow_exact_rows;
    in.allow_dot2_rows = allow_dot2_rows;
    return select_bf16_gemm_config(in);
}

std::optional<Fp8FinegrainedGemmConfig> sel_fp8(uint32_t rows, uint32_t out_features, uint32_t k,
                                             uint32_t k_padded) {
    return select_fp8_finegrained_gemm_config(
        Fp8FinegrainedGemmSelectorInput{rows, out_features, k, k_padded});
}

bool is_fp8(const std::optional<Fp8FinegrainedGemmConfig>& c, Fp8FinegrainedGemmConfigId id) {
    return c.has_value() && c->id == id;
}

bool is_fp8_mb(const std::optional<Fp8FinegrainedGemmConfig>& c, uint8_t split_mb) {
    return c.has_value() && c->id == Fp8FinegrainedGemmConfigId::SplitK &&
           c->split_mb == split_mb;
}

std::optional<Mxfp4GemmConfig> sel_mxfp4(uint32_t rows, uint32_t out_features, uint32_t k,
                                        uint32_t k_padded) {
    return select_mxfp4_gemm_config(
        Mxfp4GemmSelectorInput{rows, out_features, k, k_padded});
}

bool is_mxfp4(const std::optional<Mxfp4GemmConfig>& c, Mxfp4GemmConfigId id) {
    return c.has_value() && c->id == id;
}

bool is_mxfp4_mb(const std::optional<Mxfp4GemmConfig>& c, uint8_t split_mb) {
    return c.has_value() && c->id == Mxfp4GemmConfigId::SplitK &&
           c->split_mb == split_mb;
}

bool is_bf16(const std::optional<Bf16GemmConfig>& c, Bf16GemmConfigId id,
             uint8_t exact_rows) {
    if (!c.has_value() || c->id != id) return false;
    if (id == Bf16GemmConfigId::ExactRows || id == Bf16GemmConfigId::ExactRowsDot2 ||
        id == Bf16GemmConfigId::SmallRows)
        return c->exact_rows == exact_rows;
    return true;
}

bool is_smallm(const std::optional<Bf16GemmConfig>& c, uint8_t out_tiles, uint8_t k_waves,
               uint8_t k_parts) {
    return c.has_value() && c->id == Bf16GemmConfigId::WmmaSmallM &&
           c->out_tiles == out_tiles && c->k_waves == k_waves && c->k_parts == k_parts;
}

void test_bf16() {
    check(!sel_bf16(1, 123, 456, 456, true, true, true).has_value(),
          "bf16 unknown geometry -> no config");
    check(!sel_bf16(0, 1024, 2560, 2560, true, true, true).has_value(),
          "bf16 rows=0 -> no config");

    check(is_bf16(sel_bf16(1, 1024, 2560, 2560, true, true, true),
                  Bf16GemmConfigId::ExactRows, 1u),
          "bf16 rows=1 aligned -> ExactRows(1)");
    check(is_bf16(sel_bf16(1, 1024, 2560, 2560, false, true, true),
                  Bf16GemmConfigId::Wmma, 0u),
          "bf16 rows=1 weight unaligned -> Wmma");
    check(is_bf16(sel_bf16(1, 1024, 2560, 2560, true, true, false),
                  Bf16GemmConfigId::Wmma, 0u),
          "bf16 rows=1 without allow_exact_rows -> Wmma");

    bool exact_ok = true;
    for (uint32_t rows = 2u; rows <= shelf::kernel::kBf16GemmExactRowsKernelMax; ++rows) {
        exact_ok = exact_ok &&
                   is_bf16(sel_bf16(rows, 1024, 2560, 2560, true, true, true),
                           Bf16GemmConfigId::ExactRows, static_cast<uint8_t>(rows));
    }
    check(exact_ok, "bf16 rows 2..exact kernel max aligned -> ExactRows(rows)");

    bool dot2_ok = true;
    for (uint32_t rows = 2u; rows <= shelf::kernel::kBf16GemmExactRowsKernelMax; ++rows) {
        dot2_ok = dot2_ok &&
                  is_bf16(sel_bf16(rows, 1024, 2560, 2560, true, true, true, true),
                          Bf16GemmConfigId::ExactRowsDot2, static_cast<uint8_t>(rows));
    }
    check(dot2_ok, "bf16 allow_dot2_rows rows 2..exact kernel max -> ExactRowsDot2(rows)");

    check(is_bf16(sel_bf16(16, 48, 5120, 5120, true, true, true),
                  Bf16GemmConfigId::ExactRows, 16u),
          "bf16 narrow out stays ExactRows (SmallRows is opt-in only)");
    check(is_smallm(sel_bf16(shelf::kernel::kBf16GemmExactRowsKernelMax + 1u, 1024, 2560, 2560,
                             true, true, true),
                    1u, 8u, 8u),
          "bf16 rows past the exact kernel max -> WmmaSmallM narrow");
    check(is_bf16(sel_bf16(20u, 320, 10240, 10240, true, true, true),
                  Bf16GemmConfigId::ExactRows, 20u),
          "bf16 narrow out rows past the exact kernel max -> chunked ExactRows");
    check(is_bf16(sel_bf16(shelf::kernel::kBf16GemmExactRowsMax, 320, 10240, 10240,
                           true, true, true),
                  Bf16GemmConfigId::ExactRows,
                  static_cast<uint8_t>(shelf::kernel::kBf16GemmExactRowsMax)),
          "bf16 narrow out at the exact rows max -> ExactRows(max)");
    check(is_smallm(sel_bf16(20u, 1024, 2560, 2560, true, true, true), 1u, 8u, 8u),
          "bf16 out<=2048 rows past the exact kernel max -> WmmaSmallM 1x8");
    check(is_smallm(sel_bf16(32u, 5120, 5120, 5120, true, true, true), 1u, 4u, 4u),
          "bf16 mid out rows 32 -> WmmaSmallM 1x4");
    check(is_smallm(sel_bf16(64u, 17408, 5120, 5120, true, true, true), 2u, 4u, 4u),
          "bf16 wide out rows 64 -> WmmaSmallM 2x4");
    check(is_smallm(sel_bf16(40u, 48, 5120, 5120, true, true, true), 1u, 8u, 8u),
          "bf16 small out rows 40 -> WmmaSmallM instead of WmmaKPartition");
    check(is_bf16(sel_bf16(17u, 1024, 2560, 2560, false, true, true),
                  Bf16GemmConfigId::Wmma, 0u),
          "bf16 rows 17 weight unaligned -> Wmma");
    check(is_bf16(sel_bf16(17u, 1024, 2560, 2559, true, true, true),
                  Bf16GemmConfigId::Wmma, 0u),
          "bf16 rows 17 row stride unaligned -> Wmma");
    check(is_smallm(sel_bf16(20u, 1024, 2560, 2560, true, true, false), 1u, 8u, 8u),
          "bf16 rows past the exact kernel max without exact rows -> WmmaSmallM");
    check(is_smallm(sel_bf16(128u, 17408, 5120, 5120, true, true, true), 1u, 4u, 4u),
          "bf16 rows 128 wide out -> WmmaSmallM 1x4");
    check(is_smallm(sel_bf16(65u, 17408, 5120, 5120, true, true, true), 1u, 4u, 4u),
          "bf16 rows 65 wide out -> WmmaSmallM 1x4");
    check(is_bf16(sel_bf16(8, 1024, 2560, 2560, false, true, true),
                  Bf16GemmConfigId::Wmma, 0u),
          "bf16 weight unaligned -> Wmma");
    check(is_bf16(sel_bf16(8, 1024, 2560, 2559, true, true, true),
                  Bf16GemmConfigId::Wmma, 0u),
          "bf16 row stride unaligned -> Wmma");
    check(is_smallm(sel_bf16(65, 1024, 2560, 2560, true, true, true), 1u, 4u, 8u),
          "bf16 rows=65 narrow out -> WmmaSmallM 1x4 over 8 K parts");
    const uint32_t invariant_shapes[][2] = {{1024, 2560}, {1024, 5120}, {48, 5120},
                                            {5120, 6144}, {8192, 4096}, {12288, 5120}};
    bool parts_ok = true;
    for (const auto& shape : invariant_shapes) {
        const auto first = sel_bf16(shelf::kernel::kBf16GemmSmallMMinRows, shape[0], shape[1],
                                    shape[1], true, true, true);
        for (uint32_t rows = shelf::kernel::kBf16GemmSmallMMinRows;
             rows <= shelf::kernel::kBf16GemmSmallMMaxRows; ++rows) {
            const auto c = sel_bf16(rows, shape[0], shape[1], shape[1], true, true, true);
            parts_ok = parts_ok && first.has_value() && c.has_value() &&
                       c->id == Bf16GemmConfigId::WmmaSmallM &&
                       c->k_parts == first->k_parts && c->k_parts % c->k_waves == 0u;
        }
    }
    check(parts_ok, "bf16 WmmaSmallM k_parts depends on out_features only across rows 17..128");
    check(is_bf16(sel_bf16(129, 1024, 2560, 2560, true, true, true),
                  Bf16GemmConfigId::WmmaWide, 0u),
          "bf16 rows=129 -> WmmaWide");

    check(is_bf16(sel_bf16(2, 32, 2560, 2560, true, true, false),
                  Bf16GemmConfigId::WmmaKPartition, 0u),
          "bf16 small output geometry -> WmmaKPartition");
    check(is_bf16(sel_bf16(129, 1024, 2560, 2560, true, true, false),
                  Bf16GemmConfigId::WmmaWide, 0u),
          "bf16 large rows -> WmmaWide");
    check(is_bf16(sel_bf16(2, 1024, 2560, 2560, true, true, false),
                  Bf16GemmConfigId::Wmma, 0u),
          "bf16 default geometry -> Wmma");
}

void test_bf16_wmma_tail_grid() {
    const uint32_t rows_list[] = {512u, 513u, 520u, 529u, 545u, 575u, 576u, 577u, 1023u};
    const uint32_t expected_grid_y[] = {8u, 9u, 9u, 9u, 9u, 9u, 9u, 10u, 16u};
    for (uint32_t i = 0; i < 9u; ++i) {
        const uint32_t rows = rows_list[i];
        char label[128];
        std::snprintf(label, sizeof(label), "bf16 wide tail rows=%u grid_y=%u", rows,
                      expected_grid_y[i]);
        const auto cfg = sel_bf16(rows, 512, 16, 16, true, true, false);
        check(cfg.has_value() && cfg->id == Bf16GemmConfigId::WmmaWide &&
                  shelf::kernel::bf16_wmma_grid_y(
                      rows, shelf::kernel::kBf16WmmaWideRowTiles) == expected_grid_y[i],
              label);
    }
}

void test_fp8() {
    check(!sel_fp8(100, 999, 8888, 8896).has_value(),
          "fp8 unknown geometry -> no config");
    check(!sel_fp8(0, 1024, 2560, 2560).has_value(),
          "fp8 rows=0 -> no config");
    check(!sel_fp8(1, 1024, 2560, 2561).has_value(),
          "fp8 k_padded not a multiple of 128 -> no config");

    check(is_fp8(sel_fp8(1, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::SplitK),
          "fp8 rows=1 small out -> SplitK");
    check(is_fp8(sel_fp8(16, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::SplitK),
          "fp8 rows=16 small out -> SplitK");
    check(is_fp8(sel_fp8(17, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::SplitK),
          "fp8 rows=17 small out -> SplitK");
    check(is_fp8(sel_fp8(64, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::SplitK),
          "fp8 rows=64 small out -> SplitK");
    check(is_fp8_mb(sel_fp8(64, 1024, 2560, 2560), 2u),
          "fp8 rows=64 out=1024 -> split MB2");
    check(is_fp8_mb(sel_fp8(64, 48, 5120, 5120), 1u),
          "fp8 rows=64 narrow out -> split MB1");
    check(is_fp8_mb(sel_fp8(32, 1024, 2560, 2560), 1u),
          "fp8 rows=32 -> split MB1");
    check(is_fp8(sel_fp8(128, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::RowBlock4),
          "fp8 rows=128 -> RowBlock4");
    check(is_fp8(sel_fp8(256, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::RowBlock4),
          "fp8 rows=256 -> RowBlock4");
    check(is_fp8(sel_fp8(512, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::Prefill2D),
          "fp8 2d rows=512 out=1024 -> Prefill2D");
    check(is_fp8(sel_fp8(511, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::RowBlock4),
          "fp8 rows=511 < 2d threshold -> RowBlock4");
    check(is_fp8(sel_fp8(512, 32, 2560, 2560), Fp8FinegrainedGemmConfigId::RowBlock1),
          "fp8 small out_features -> RowBlock1");
    check(is_fp8(sel_fp8(1, 17408, 5120, 5120), Fp8FinegrainedGemmConfigId::RowBlock1),
          "fp8 wide out has enough waves -> RowBlock1");
    check(is_fp8(sel_fp8(65, 1024, 2560, 2560), Fp8FinegrainedGemmConfigId::RowBlock4),
          "fp8 rows past the split limit -> RowBlock4");
    check(is_fp8(sel_fp8(32, 5120, 5120, 5120), Fp8FinegrainedGemmConfigId::RowBlock1),
          "fp8 32 rows medium out -> RowBlock1");
    check(is_fp8(sel_fp8(64, 6144, 5120, 5120), Fp8FinegrainedGemmConfigId::RowBlock1),
          "fp8 64 rows medium out -> RowBlock1");
    check(is_fp8(sel_fp8(32, 10240, 5120, 5120), Fp8FinegrainedGemmConfigId::RowBlock2),
          "fp8 32 rows wide out -> RowBlock2");
    check(is_fp8(sel_fp8(64, 8704, 5120, 5120), Fp8FinegrainedGemmConfigId::RowBlock4),
          "fp8 64 rows wide out -> RowBlock4");
}

void test_9b_shapes() {
    const uint32_t shapes[][2] = {
        {12288u, 4096u},
        {4096u, 12288u},
        {8192u, 4096u},
        {4096u, 4096u},
        {32u, 4096u},
        {1024u, 4096u},
        {248320u, 4096u},
    };
    char name[96];
    for (const auto& s : shapes) {
        for (uint32_t rows : {1u, 8u, 256u}) {
            std::snprintf(name, sizeof(name), "9b bf16 %ux%u rows=%u -> config",
                          s[0], s[1], rows);
            check(sel_bf16(rows, s[0], s[1], s[1], true, true, false).has_value(), name);
        }
    }
    check(sel_bf16(1, 12289, 4096, 4096, true, true, false).has_value(),
          "bf16 aligned k with arbitrary out_features supported");
    check(!sel_bf16(1, 12288, 4095, 4095, true, true, false).has_value(),
          "bf16 unaligned k rejected");
    check(sel_fp8(1, 12288, 4096, 4096).has_value(),
          "fp8 aligned 12288x4096 supported by constraints");
}

void test_tp2_shapes() {
    check(sel_bf16(1, 24, 5120, 5120, true, true, false).has_value(),
          "tp2 bf16 24x5120 rows=1 -> config");
    check(sel_bf16(1, 8704, 5120, 5120, true, true, false).has_value(),
          "tp2 bf16 8704x5120 supported by constraints");

    check(sel_bf16(1, 124160, 5120, 5120, true, true, false).has_value(),
          "vocab parallel bf16 124160x5120 rows=1 -> config");
    check(sel_bf16(5, 124160, 5120, 5120, true, true, false).has_value(),
          "vocab parallel bf16 124160x5120 rows=5 -> config");
    check(sel_bf16(1, 248320, 5120, 5120, true, true, false).has_value(),
          "replicated bf16 248320x5120 rows=1 -> config");
    check(sel_fp8(1, 124160, 5120, 5120).has_value(),
          "fp8 aligned 124160x5120 supported by constraints");

    const uint32_t tp2_mxfp4_shapes[][2] = {
        {8704u, 5120u}, {5120u, 8704u}, {3072u, 5120u}, {5120u, 5120u},
        {6144u, 5120u}, {512u, 5120u}, {5120u, 3072u}, {24u, 5120u},
    };
    char mxfp4_name[96];
    for (const auto& s : tp2_mxfp4_shapes) {
        std::snprintf(mxfp4_name, sizeof(mxfp4_name),
                      "tp2 mxfp4 %ux%u rows=1 -> config", s[0], s[1]);
        check(sel_mxfp4(1, s[0], s[1], s[1]).has_value(), mxfp4_name);
        std::snprintf(mxfp4_name, sizeof(mxfp4_name),
                      "tp2 mxfp4 %ux%u rows=256 -> config", s[0], s[1]);
        check(sel_mxfp4(256, s[0], s[1], s[1]).has_value(), mxfp4_name);
    }
    check(!sel_mxfp4(1, 999, 5120, 5120).has_value(),
          "unknown mxfp4 shape still rejected");

    const uint32_t tp2_shapes[][2] = {
        {8704u, 5120u}, {5120u, 8704u}, {3072u, 5120u},
        {512u, 5120u},   {5120u, 3072u}, {5120u, 5120u}, {24u, 5120u},
    };
    char name[96];
    for (const auto& s : tp2_shapes) {
        std::snprintf(name, sizeof(name), "tp2 fp8 %ux%u rows=1 -> config", s[0], s[1]);
        check(sel_fp8(1, s[0], s[1], s[1]).has_value(), name);
        std::snprintf(name, sizeof(name), "tp2 fp8 %ux%u rows=5 -> config", s[0], s[1]);
        check(sel_fp8(5, s[0], s[1], s[1]).has_value(), name);
    }

    check(!sel_fp8(1, 999, 5120, 5120).has_value(), "unknown fp8 shape still rejected");
    check(sel_fp8(1, 24, 5120, 5120).has_value(), "tp2 fp8 24x5120 rows=1 -> config");
    check(!sel_fp8(1, 24, 5120, 5184).has_value(), "fp8 k_padded misaligned rejected");

    const uint32_t tp2_bf16_drafter[][2] = {
        {8192u, 5120u}, {5120u, 8192u}, {5120u, 2560u}, {2560u, 10240u},
    };
    for (const auto& s : tp2_bf16_drafter) {
        std::snprintf(name, sizeof(name), "tp2 bf16 drafter %ux%u rows=1 -> config",
                      s[0], s[1]);
        check(sel_bf16(1, s[0], s[1], s[1], true, true, false).has_value(), name);
        std::snprintf(name, sizeof(name), "tp2 bf16 drafter %ux%u rows=256 -> config",
                      s[0], s[1]);
        check(sel_bf16(256, s[0], s[1], s[1], true, true, false).has_value(), name);
    }
    check(!sel_bf16(256, 999, 5124, 5124, true, true, false).has_value(),
          "unaligned k bf16 shape rejected");
}

void test_qsa_indexer_shapes() {
    check(sel_bf16(1, 512, 5120, 5120, true, true, true).has_value(),
          "qsa indexer q_proj bf16 512x5120 rows=1 -> config");
    check(sel_bf16(2048, 512, 5120, 5120, true, true, true).has_value(),
          "qsa indexer q_proj bf16 512x5120 rows=2048 -> config");
    check(sel_bf16(1, 128, 5120, 5120, true, true, true).has_value(),
          "qsa indexer k_proj bf16 128x5120 rows=1 -> config");
    check(sel_bf16(2048, 128, 5120, 5120, true, true, true).has_value(),
          "qsa indexer k_proj bf16 128x5120 rows=2048 -> config");
    check(sel_fp8(1, 512, 5120, 5120).has_value(),
          "qsa indexer q_proj fp8 512x5120 still enabled");
    check(sel_fp8(1, 128, 5120, 5120).has_value(),
          "fp8 aligned 128x5120 supported by constraints");
}

void test_moe_tp2_shapes() {
    using shelf::execution::linear_shape_supported;
    using shelf::execution::LinearComputeFamily;
    check(linear_shape_supported(LinearComputeFamily::Bf16, 2048u, 2048u),
          "moe tp2 bf16 2048x2048 (in_proj_z, out_proj, o_proj)");
    check(linear_shape_supported(LinearComputeFamily::Bf16, 2048u, 256u),
          "moe tp2 bf16 2048x256 (shared expert down)");
    check(linear_shape_supported(LinearComputeFamily::Bf16, 16u, 2048u),
          "moe tp2 bf16 16x2048 (GDN in_proj_a, in_proj_b)");
    check(linear_shape_supported(LinearComputeFamily::Bf16, 256u, 2048u),
          "moe tp2 bf16 256x2048 (k_proj, shared gate and up)");
    check(linear_shape_supported(LinearComputeFamily::Bf16, 4096u, 2048u),
          "moe tp2 bf16 4096x2048 (in_proj_qkv, q_proj)");
    check(linear_shape_supported(LinearComputeFamily::Bf16, 2048u, 1024u),
          "bf16 aligned 2048x1024 supported by constraints");
    check(!linear_shape_supported(LinearComputeFamily::Bf16, 2048u, 1020u),
          "bf16 k not multiple of 16 rejected");
}

void test_mxfp4() {
    check(!sel_mxfp4(1, 123, 456, 512).has_value(),
          "mxfp4 unknown geometry -> no config");
    check(is_mxfp4(sel_mxfp4(1, 5120, 5120, 5120), Mxfp4GemmConfigId::Gemv),
          "mxfp4 rows=1 fits L3 -> Gemv");
    check(is_mxfp4(sel_mxfp4(4, 17408, 5120, 5120), Mxfp4GemmConfigId::Gemv),
          "mxfp4 rows=4 widest allowlisted shape -> Gemv");
    check(is_mxfp4(sel_mxfp4(5, 5120, 5120, 5120), Mxfp4GemmConfigId::RowBlock1),
          "mxfp4 rows=5 wide -> RowBlock1");
    check(is_mxfp4(sel_mxfp4(8, 512, 5120, 5120), Mxfp4GemmConfigId::Gemv),
          "mxfp4 rows=8 narrow out -> Gemv");
    check(is_mxfp4(sel_mxfp4(8, 2560, 640, 640), Mxfp4GemmConfigId::Gemv),
          "mxfp4 rows=8 out=2560 -> Gemv");
    check(is_mxfp4(sel_mxfp4(8, 3072, 5120, 5120), Mxfp4GemmConfigId::RowBlock1),
          "mxfp4 rows=8 out=3072 -> RowBlock1");
    check(is_mxfp4(sel_mxfp4(9, 512, 5120, 5120), Mxfp4GemmConfigId::SplitK),
          "mxfp4 rows=9 narrow out -> SplitK");
    check(is_mxfp4(sel_mxfp4(1, 48, 5120, 5120), Mxfp4GemmConfigId::Gemv),
          "mxfp4 rows=1 narrow out -> Gemv");
    check(is_mxfp4(sel_mxfp4(64, 48, 5120, 5120), Mxfp4GemmConfigId::SplitK),
          "mxfp4 rows=64 narrow out -> SplitK");
    check(is_mxfp4(sel_mxfp4(64, 640, 2560, 2560), Mxfp4GemmConfigId::SplitK),
          "mxfp4 rows=64 640x2560 -> SplitK");
    check(is_mxfp4_mb(sel_mxfp4(64, 1024, 5120, 5120), 2u),
          "mxfp4 rows=64 out=1024 -> split MB2");
    check(is_mxfp4_mb(sel_mxfp4(64, 48, 5120, 5120), 1u),
          "mxfp4 rows=64 narrow out -> split MB1");
    check(is_mxfp4_mb(sel_mxfp4(32, 1024, 5120, 5120), 1u),
          "mxfp4 rows=32 -> split MB1");
    check(is_mxfp4_mb(sel_mxfp4(64, 640, 2560, 2560), 1u),
          "mxfp4 rows=64 640x2560 -> split MB1");
    check(is_mxfp4(sel_mxfp4(1, 1024, 5120, 5120), Mxfp4GemmConfigId::Gemv),
          "mxfp4 rows=1 1024x5120 -> Gemv");
    check(is_mxfp4(sel_mxfp4(1, 2560, 640, 640), Mxfp4GemmConfigId::Gemv),
          "mxfp4 short K rows=1 -> Gemv");
    check(is_mxfp4(sel_mxfp4(64, 2560, 640, 640), Mxfp4GemmConfigId::RowBlock2),
          "mxfp4 short K rows=64 -> RowBlock2");
    check(is_mxfp4(sel_mxfp4(32, 6144, 5120, 5120), Mxfp4GemmConfigId::RowBlock1),
          "mxfp4 32 rows medium out -> RowBlock1");
    check(is_mxfp4(sel_mxfp4(32, 10240, 5120, 5120), Mxfp4GemmConfigId::RowBlock2),
          "mxfp4 32 rows wide out -> RowBlock2");
    check(is_mxfp4(sel_mxfp4(64, 10240, 5120, 5120), Mxfp4GemmConfigId::RowBlock2),
          "mxfp4 64 rows wide out -> RowBlock2");
    check(is_mxfp4(sel_mxfp4(193, 10240, 5120, 5120), Mxfp4GemmConfigId::RowBlock4),
          "mxfp4 rows past 192 -> RowBlock4");
}

void test_qwen4exp_tp2_shapes() {
    // Qwen3.8-Flash-Next (Qwen4Exp) at tp_size 2: the GDN value width halves from
    // 6144 to 3072, so in_proj_z becomes 3072x2560. It was missing from the
    // allowlist and fell back to the correctness interpreter.
    using shelf::execution::linear_shape_supported;
    using shelf::execution::LinearComputeFamily;
    check(linear_shape_supported(LinearComputeFamily::Bf16, 3072u, 2560u),
          "qwen4exp tp2 bf16 3072x2560 (in_proj_z)");
    check(linear_shape_supported(LinearComputeFamily::Bf16, 6144u, 2560u),
          "qwen4exp tp1 bf16 6144x2560 (in_proj_z)");
    check(sel_bf16(1, 3072, 2560, 2560, true, true, true).has_value(),
          "qwen4exp tp2 bf16 3072x2560 rows=1 -> config");
    for (uint32_t rows : {8u, 512u, 4096u}) {
        check(sel_bf16(rows, 3072, 2560, 2560, true, true, false).has_value(),
              "qwen4exp tp2 bf16 3072x2560 prefill -> config");
    }
    check(linear_shape_supported(LinearComputeFamily::Bf16, 3073u, 2560u),
          "bf16 arbitrary out_features with aligned k supported");
    check(!linear_shape_supported(LinearComputeFamily::Fp8FinegrainedW8A8, 3073u, 2560u),
          "fp8 unaligned out_features rejected");
    check(!linear_shape_supported(LinearComputeFamily::Mxfp4W4A8, 3072u, 64u),
          "mxfp4 k < 128 rejected");
}

void test_qwen4_35b_hyper_shapes() {
    using shelf::execution::linear_shape_supported;
    using shelf::execution::LinearComputeFamily;
    struct Shape { uint32_t out_f; uint32_t k; };
    for (const auto [out_f, k] : {Shape{256u, 8192u}, Shape{8192u, 256u}, Shape{4u, 8192u}}) {
        check(linear_shape_supported(LinearComputeFamily::Bf16, out_f, k),
              "qwen4-35b hyper bf16 shape supported");
        for (uint32_t rows : {1u, 4u, 8u, 32u, 512u, 2048u, 4096u}) {
            check(sel_bf16(rows, out_f, k, k, true, true, true).has_value(),
                  "qwen4-35b hyper bf16 config selected");
        }
    }
}

}  // namespace

int main() {
    test_bf16();
    test_bf16_wmma_tail_grid();
    test_fp8();
    test_mxfp4();
    test_9b_shapes();
    test_tp2_shapes();
    test_qsa_indexer_shapes();
    test_moe_tp2_shapes();
    test_qwen4exp_tp2_shapes();
    test_qwen4_35b_hyper_shapes();

    std::printf("\nResults: %d passed, %d failed\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
