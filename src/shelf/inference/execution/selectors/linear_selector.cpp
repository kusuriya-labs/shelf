#include <shelf/inference/execution/selectors/linear_selector.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace shelf::execution {

namespace {

void linear_debug_miss(LinearComputeFamily family, uint32_t out_features, uint32_t k,
                       uint32_t rows) {
    static const bool linear_debug = []() {
        const char* e = std::getenv("SHELF_LINEAR_DEBUG");
        return e != nullptr && e[0] != '\0';
    }();
    if (linear_debug) {
        std::fprintf(stderr, "LINEAR_SELECT_MISS family=%u out=%u k=%u rows=%u\n",
                     static_cast<unsigned>(family), out_features, k, rows);
    }
}

std::optional<shelf::kernel::Fp8FinegrainedGemmConfig> fp8_finegrained_splitk_config(
    uint32_t rows, uint32_t out_features, uint32_t k_padded) {
    using Id = shelf::kernel::Fp8FinegrainedGemmConfigId;
    if (rows == 0u || rows > shelf::kernel::kFp8FinegrainedGemmSplitKMaxRows ||
        out_features == 0u || (k_padded & 127u) != 0u)
        return std::nullopt;
    const uint8_t split_mb = (rows > 32u && out_features >= 1024u) ? 2u : 1u;
    const uint32_t tiles = (out_features + 15u) / 16u;
    const uint32_t row_tile = shelf::kernel::kFp8FinegrainedGemmRowTile * split_mb;
    const uint32_t row_blocks = (rows + row_tile - 1u) / row_tile;
    const uint32_t base_waves = tiles * row_blocks;
    if (base_waves >= shelf::kernel::kFp8FinegrainedGemmWaveSlots)
        return std::nullopt;
    const uint32_t groups = k_padded / 128u;
    const uint32_t max_split = std::min(
        shelf::kernel::kFp8FinegrainedGemmSplitKMaxWays,
        groups / shelf::kernel::kFp8FinegrainedGemmSplitKMinGroups);
    uint32_t split =
        (shelf::kernel::kFp8FinegrainedGemmWaveSlots + base_waves - 1u) / base_waves;
    split = std::min(split, max_split);
    if (split < 2u) return std::nullopt;
    uint32_t chosen = 2u;
    while (chosen < split && chosen < max_split) chosen <<= 1u;
    if (chosen > max_split) {
        chosen = 2u;
        while (chosen * 2u <= max_split) chosen <<= 1u;
    }
    return shelf::kernel::Fp8FinegrainedGemmConfig{
        Id::SplitK, static_cast<uint8_t>(chosen), split_mb};
}

shelf::kernel::Fp8FinegrainedGemmConfig fp8_finegrained_row_block_config(uint32_t rows, uint32_t out_features) {
    using Id = shelf::kernel::Fp8FinegrainedGemmConfigId;
    if (rows >= 4u * shelf::kernel::kFp8FinegrainedGemmRowTile &&
        out_features >= shelf::kernel::kBlockScaledGemmRowBlockMinOutFeatures)
        return shelf::kernel::Fp8FinegrainedGemmConfig{Id::RowBlock4};
    if (rows > shelf::kernel::kFp8FinegrainedGemmRowTile &&
        out_features >= shelf::kernel::kBlockScaledGemmRowBlockMinOutFeatures)
        return shelf::kernel::Fp8FinegrainedGemmConfig{Id::RowBlock2};
    return shelf::kernel::Fp8FinegrainedGemmConfig{Id::RowBlock1};
}

}

bool linear_shape_supported(
    LinearComputeFamily family,
    uint32_t out_features,
    uint32_t k) {
    if (out_features == 0u || k == 0u) {
        return false;
    }
    switch (family) {
        case LinearComputeFamily::Bf16:
            return (k & 15u) == 0u;
        case LinearComputeFamily::Fp8FinegrainedW8A8:
            return (out_features & 7u) == 0u && k >= 128u && (k & 127u) == 0u;
        case LinearComputeFamily::Mxfp4W4A8:
            return (out_features & 7u) == 0u && k >= 128u && (k & 127u) == 0u;
    }
    return false;
}

std::optional<shelf::kernel::Bf16GemmConfig>
select_bf16_gemm_config(const Bf16GemmSelectorInput& input) {
    using Id = shelf::kernel::Bf16GemmConfigId;
    if (input.rows == 0u)
        return std::nullopt;
    if (!linear_shape_supported(LinearComputeFamily::Bf16, input.out_features, input.k)) {
        linear_debug_miss(LinearComputeFamily::Bf16, input.out_features, input.k, input.rows);
        return std::nullopt;
    }

    const bool k_aligned = (input.k & (shelf::kernel::kBf16GemmExactKAlignment - 1u)) == 0u;
    if (input.allow_exact_rows && input.rows == 1u && k_aligned && input.weight_aligned16 &&
        input.input_aligned16)
        return shelf::kernel::Bf16GemmConfig{Id::ExactRows, 1u};

    if (input.allow_exact_rows
        && input.rows >= 2u
        && input.rows <= shelf::kernel::kBf16GemmExactRowsKernelMax
        && k_aligned
        && input.weight_aligned16
        && input.input_aligned16
        && (input.input_row_stride & (shelf::kernel::kBf16GemmExactRowStrideAlignment - 1u)) == 0u) {
        if (input.allow_dot2_rows)
            return shelf::kernel::Bf16GemmConfig{Id::ExactRowsDot2,
                                              static_cast<uint8_t>(input.rows)};
        return shelf::kernel::Bf16GemmConfig{Id::ExactRows, static_cast<uint8_t>(input.rows)};
    }

    const bool exact_narrow_chunks =
        input.allow_exact_rows &&
        input.out_features > shelf::kernel::kBf16GemmSplitKMaxOutFeatures &&
        input.out_features <= shelf::kernel::kBf16GemmExactRowsChunkNarrowMaxOutFeatures;
    if (!exact_narrow_chunks) {
        if (shelf::kernel::bf16_smallm_eligible(
                input.rows, input.out_features, input.k, input.input_row_stride,
                input.weight_aligned16, input.input_aligned16))
            return shelf::kernel::bf16_smallm_config(input.rows, input.out_features);
    }
    if (input.out_features <= shelf::kernel::kBf16GemmSplitKMaxOutFeatures)
        return shelf::kernel::Bf16GemmConfig{Id::WmmaKPartition, 0u};
    if (input.allow_exact_rows
        && input.rows > shelf::kernel::kBf16GemmExactRowsKernelMax
        && input.rows <= shelf::kernel::kBf16GemmExactRowsMax
        && input.out_features <= shelf::kernel::kBf16GemmExactRowsChunkNarrowMaxOutFeatures
        && k_aligned
        && input.weight_aligned16
        && input.input_aligned16
        && (input.input_row_stride & (shelf::kernel::kBf16GemmExactRowStrideAlignment - 1u)) == 0u) {
        if (input.allow_dot2_rows)
            return shelf::kernel::Bf16GemmConfig{Id::ExactRowsDot2,
                                              static_cast<uint8_t>(input.rows)};
        return shelf::kernel::Bf16GemmConfig{Id::ExactRows, static_cast<uint8_t>(input.rows)};
    }
    if (input.rows >= shelf::kernel::kBf16GemmWideMinRows)
        return shelf::kernel::Bf16GemmConfig{Id::WmmaWide, 0u};
    return shelf::kernel::Bf16GemmConfig{Id::Wmma, 0u};
}

std::optional<shelf::kernel::Fp8FinegrainedGemmConfig>
select_fp8_finegrained_gemm_config(const Fp8FinegrainedGemmSelectorInput& input) {
    if (input.rows == 0u)
        return std::nullopt;
    if ((input.k_padded & 127u) != 0u)
        return std::nullopt;
    if (!linear_shape_supported(LinearComputeFamily::Fp8FinegrainedW8A8, input.out_features, input.k)) {
        linear_debug_miss(LinearComputeFamily::Fp8FinegrainedW8A8, input.out_features, input.k, input.rows);
        return std::nullopt;
    }
    const bool use_2d =
        (input.k_padded % shelf::kernel::kFp8FinegrainedGemmPrefill2dKChunk) == 0u &&
        (input.rows % shelf::kernel::kBlockScaledGemmPrefill2dRowsPerBlock) == 0u &&
        (input.out_features % shelf::kernel::kFp8FinegrainedGemmPrefill2dOutBlock) == 0u &&
        input.rows >= shelf::kernel::kBlockScaledGemmPrefill2dMinRows &&
        input.out_features >= shelf::kernel::kBlockScaledGemmPrefill2dMinOutFeatures;
    if (use_2d)
        return shelf::kernel::Fp8FinegrainedGemmConfig{shelf::kernel::Fp8FinegrainedGemmConfigId::Prefill2D};
    const bool split_allowed =
        input.rows <= shelf::kernel::kFp8FinegrainedGemmRowTile ||
        input.out_features <= 1024u;
    if (split_allowed) {
        if (const auto split =
                fp8_finegrained_splitk_config(input.rows, input.out_features, input.k_padded))
            return split;
    }
    if (input.rows > shelf::kernel::kFp8FinegrainedGemmRowTile &&
        input.rows <= shelf::kernel::kFp8FinegrainedGemmSplitKMaxRows) {
        constexpr uint32_t row_block1_limit = 8192u;
        if (input.out_features <= row_block1_limit)
            return shelf::kernel::Fp8FinegrainedGemmConfig{
                shelf::kernel::Fp8FinegrainedGemmConfigId::RowBlock1};
        return shelf::kernel::Fp8FinegrainedGemmConfig{
            input.rows <= 32u ? shelf::kernel::Fp8FinegrainedGemmConfigId::RowBlock2
                              : shelf::kernel::Fp8FinegrainedGemmConfigId::RowBlock4};
    }
    return fp8_finegrained_row_block_config(input.rows, input.out_features);
}

std::optional<shelf::kernel::Mxfp4GemmConfig>
select_mxfp4_gemm_config(const Mxfp4GemmSelectorInput& input) {
    using Id = shelf::kernel::Mxfp4GemmConfigId;
    if (input.rows == 0u)
        return std::nullopt;
    if ((input.k_padded & 127u) != 0u)
        return std::nullopt;
    if (!linear_shape_supported(LinearComputeFamily::Mxfp4W4A8, input.out_features, input.k)) {
        linear_debug_miss(LinearComputeFamily::Mxfp4W4A8, input.out_features, input.k, input.rows);
        return std::nullopt;
    }
    const bool tile_aligned = (input.out_features & 15u) == 0u;
    const uint64_t weight_bytes =
        static_cast<uint64_t>(input.out_features) * input.k_padded / 2u;
    const bool gemv_rows =
        input.rows <= shelf::kernel::kMxfp4GemmGemvMaxRows &&
        (input.rows <= shelf::kernel::kMxfp4GemmGemvWideMaxRows ||
         input.out_features <= shelf::kernel::kMxfp4GemmGemvNarrowMaxOutFeatures);
    if (gemv_rows && weight_bytes <= shelf::kernel::kMxfp4GemmGemvMaxWeightBytes)
        return shelf::kernel::Mxfp4GemmConfig{Id::Gemv, 0u};
    const bool prefill2d =
        input.rows >= shelf::kernel::kMxfp4GemmPrefill2dMinRows &&
        (input.rows % shelf::kernel::kMxfp4GemmPrefill2dRowsPerBlock) == 0u &&
        (input.k_padded % shelf::kernel::kMxfp4GemmPrefill2dKChunk) == 0u &&
        (input.out_features % shelf::kernel::kMxfp4GemmPrefill2dOutBlock) == 0u &&
        input.out_features >= shelf::kernel::kMxfp4GemmPrefill2dOutBlock;
    if (prefill2d && (input.rows >= 1024u ||
                      static_cast<uint64_t>(input.out_features) * input.k_padded >=
                          shelf::kernel::kMxfp4GemmPrefill2dMinWeights)) {
        return shelf::kernel::Mxfp4GemmConfig{Id::Prefill2D, 0u};
    }
    const bool splitk_narrow =
        (input.rows <= shelf::kernel::kMxfp4GemmSplitKMaxRows &&
         input.out_features <= 1024u &&
         input.k_padded >= shelf::kernel::kMxfp4GemmSplitKMinKPadded) ||
        (input.rows <= 32u && input.out_features <= 2560u &&
         input.k_padded < shelf::kernel::kMxfp4GemmSplitKMinKPadded);
    if (tile_aligned && splitk_narrow) {
        const uint8_t split_mb =
            (input.rows > 32u && input.out_features >= 1024u) ? 2u : 1u;
        return shelf::kernel::Mxfp4GemmConfig{
            Id::SplitK, static_cast<uint8_t>(shelf::kernel::kMxfp4GemmSplitKWays),
            split_mb};
    }
    if (input.rows <= shelf::kernel::kMxfp4GemmRowBlock1MaxRows)
        return shelf::kernel::Mxfp4GemmConfig{Id::RowBlock1, 0u};
    if (input.rows <= 32u &&
        input.out_features <= shelf::kernel::kMxfp4GemmRowBlock1MaxOutFeatures)
        return shelf::kernel::Mxfp4GemmConfig{Id::RowBlock1, 0u};
    if (input.rows <= shelf::kernel::kMxfp4GemmRowBlock2MaxRows)
        return shelf::kernel::Mxfp4GemmConfig{Id::RowBlock2, 0u};
    return shelf::kernel::Mxfp4GemmConfig{Id::RowBlock4, 0u};
}

}
