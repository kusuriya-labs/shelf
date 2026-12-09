#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <algorithm>
#include <cstdlib>

namespace shelf::kernel {

namespace {
constexpr uint32_t kOutBlockBase = kExl3W16A16OutBlock;
constexpr uint32_t kRowTile = kExl3W16A16RowTile;
}

hipError_t launch_gemm_exl3_int8_grouped(const Exl3GroupedArgs& args,
                                           hipStream_t stream) {
    if (args.trellis == nullptr || args.suh == nullptr || args.svh == nullptr ||
        args.input == nullptr || args.output == nullptr || args.group_expert == nullptr ||
        args.group_rows == nullptr || args.group_count == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.out_features == 0u || (args.out_features % kOutBlockBase) != 0u ||
        args.k == 0u || (args.k % 128u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.expert_rates) {
        if (args.ka || args.half || args.trellis_batch_stride) return hipErrorInvalidValue;
    } else if (args.ka > 8u || args.half > 1u ||
               !quantization::exl3::exl3_valid_rate_x2(2u * args.ka + args.half)) {
        return hipErrorInvalidValue;
    }
    if (args.input_row_stride < args.k || args.output_row_stride < args.out_features ||
        args.group_capacity == 0u || args.group_capacity > 65535u) {
        return hipErrorInvalidValue;
    }

    Exl3GemmArgs dense;
    dense.trellis = args.trellis;
    dense.nmajor = args.nmajor;
    dense.suh = args.suh;
    dense.svh = args.svh;
    dense.input = args.input;
    dense.output = args.output;
    dense.rows = kRowTile;
    dense.out_features = args.out_features;
    dense.k = args.k;
    dense.input_row_stride = args.input_row_stride;
    dense.output_row_stride = args.output_row_stride;
    dense.output_dtype = args.output_dtype;
    dense.ka = args.ka;
    dense.expert_rates = args.expert_rates;
    dense.half = args.half;
    static const uint32_t fuse_override = [] {
        const char* e = std::getenv("SHELF_EXL3_GROUPED_FUSE");
        if (e == nullptr) return 0u;
        const auto value = std::strtoul(e, nullptr, 10);
        return static_cast<uint32_t>(std::clamp<unsigned long>(
            value, 1u, exl3_detail::GroupedContract::kMaxFusedGroups));
    }();
    static const uint32_t ntiles_override = [] {
        const char* e = std::getenv("SHELF_EXL3_GROUPED_NTILES");
        return e != nullptr ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 0u;
    }();
    dense.n_tiles = ntiles_override;
    uint32_t auto_fuse = kExl3GroupedFuse;
    if (args.pre_rotated_codes != nullptr) {
        if (args.avg_expert_rows >= 192u) {
            auto_fuse = kExl3GroupedPrefillFuse;
        } else if (args.avg_expert_rows >= 28u) {
            auto_fuse = 6u;
        } else if (args.avg_expert_rows >= 16u) {
            auto_fuse = 4u;
        }
    }
    const uint32_t target_fuse = fuse_override != 0u ? fuse_override : auto_fuse;
    dense.groups = (args.expert_group_begin != nullptr && target_fuse > 1u) ? target_fuse : 1u;
    dense.group_expert = args.group_expert;
    dense.group_rows = args.group_rows;
    dense.group_count = args.group_count;
    dense.expert_group_begin = args.expert_group_begin;
    dense.row_token = args.row_token;
    dense.group_row_base = args.group_row_base;
    dense.pre_rotated_codes = args.pre_rotated_codes;
    dense.pre_rotated_scales = args.pre_rotated_scales;
    dense.trellis_batch_stride = args.trellis_batch_stride;
    dense.suh_batch_stride = args.suh_batch_stride;
    dense.svh_batch_stride = args.svh_batch_stride;
    dense.exl3_mod4_packed = args.exl3_mod4_packed;

    const bool mod4_col =
        ::shelf::quantization::exl3::exl3_mod4_axis(dense.exl3_mod4_packed) ==
        ::shelf::quantization::exl3::kExl3Mod4AxisColN;
    const bool use_wide_prerot =
        dense.pre_rotated_codes != nullptr && dense.groups >= 4u && dense.n_tiles == 0u;
    const uint32_t n_tiles = mod4_col
        ? 1u
        : (dense.n_tiles != 0u
               ? dense.n_tiles
               : (use_wide_prerot || dense.rows < 4u ||
                          dense.out_features % (kOutBlockBase * 2u) != 0u ||
                          dense.out_features < kOutBlockBase * 8u
                      ? 1u
                      : 2u));
    if (n_tiles > 2u || (args.out_features % (kOutBlockBase * n_tiles)) != 0u) return hipErrorInvalidValue;
    return launch_exl3_mul24_grouped(dense, n_tiles,
                                     args.out_features / (kOutBlockBase * n_tiles),
                                     args.group_capacity, stream);
}

}
