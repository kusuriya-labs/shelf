#include <shelf/quantization/weight_format.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/quant_codec.h>
#include <shelf/weights/weight_store.h>

#include <array>
#include <cstdio>
#include <cstring>

namespace {

int failed = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failed;
    }
}

void test_format_traits_and_codecs() {
    using shelf::quantization::ActivationFormat;
    using shelf::quantization::ComputePolicy;
    using shelf::quantization::WeightFormat;
    using shelf::quantization::format_traits;
    using shelf::quantization::is_compute_policy_compatible;
    using shelf::quantization::is_valid_weight_format;
    using shelf::quantization::resolve_compute_policy;
    using shelf::quantization::weight_format_name;
    using shelf::weights::MatrixWeight;
    using shelf::weights::WeightStore;
    using shelf::weights::quant_codec_for;
    using shelf::weights::to_matrix_encoding;
    using shelf::weights::to_weight_format;

    constexpr std::array<WeightFormat, 7> kAllFormats = {
        WeightFormat::Bf16,
        WeightFormat::Fp8Block128,
        WeightFormat::Fp8PerChannel,
        WeightFormat::Mxfp4G32,
        WeightFormat::Exl3Mul24,
        WeightFormat::Int8W32,
        WeightFormat::Srd,
    };

    for (const WeightFormat fmt : kAllFormats) {
        expect(is_valid_weight_format(fmt), "valid weight format");
        expect(std::strlen(weight_format_name(fmt)) > 0u, "non-empty format name");

        const auto& traits = format_traits(fmt);
        expect(traits.format == fmt, "traits format roundtrip");
        expect(traits.k_alignment > 0u && traits.n_alignment > 0u, "positive alignments");
        expect(resolve_compute_policy(fmt, ComputePolicy::Default) == traits.default_compute,
               "default compute policy resolves");
        expect(is_compute_policy_compatible(fmt, ComputePolicy::Default),
               "default compute policy compatible");
        expect(is_compute_policy_compatible(fmt, traits.default_compute),
               "explicit default compute policy compatible");

        const auto enc = to_matrix_encoding(fmt);
        expect(to_weight_format(enc) == fmt, "MatrixEncoding roundtrip");

        const auto& codec = quant_codec_for(fmt);
        expect(codec.format() == fmt, "quant_codec_for returns matching codec");

        MatrixWeight w;
        w.encoding = enc;
        w.rows = 256u;
        w.cols = 512u;
        w.k_padded = 512u;
        const auto req_store = WeightStore::workspace_requirement(w, 8u);
        const auto req_codec = codec.workspace_requirement(w, 8u);
        expect(req_store.format == fmt && req_codec.format == fmt, "workspace format matches");
        expect(req_store.max_k == req_codec.max_k && req_store.max_k == 512u, "workspace max_k");
        expect(req_store.max_n == req_codec.max_n && req_store.max_n == 256u, "workspace max_n");
        expect(req_store.staging_bytes == req_codec.staging_bytes, "workspace staging_bytes match");
        expect(req_store.accum_bytes == req_codec.accum_bytes, "workspace accum_bytes match");
    }

    expect(format_traits(WeightFormat::Fp8Block128).required_activation ==
               ActivationFormat::Fp8Block128, "fp8 block activation");
    expect(format_traits(WeightFormat::Fp8PerChannel).required_activation ==
               ActivationFormat::Fp8PerToken, "fp8 per-channel activation");
    expect(format_traits(WeightFormat::Mxfp4G32).required_activation ==
               ActivationFormat::Mxfp4RowRef, "mxfp4 activation");
    expect(format_traits(WeightFormat::Exl3Mul24).required_activation ==
               ActivationFormat::Exl3RotatedInt8, "exl3 activation");
    expect(format_traits(WeightFormat::Exl3Mul24).supports_cpu_moe_repack,
           "exl3 supports cpu moe repack");
    expect(!is_valid_weight_format(static_cast<WeightFormat>(99u)), "invalid format rejected");
}

void test_partition_descriptors() {
    using shelf::weights::PartitionAxis;
    using shelf::weights::ShardSpec;
    using shelf::weights::WeightStore;

    ShardSpec rep{};
    auto rep_res = WeightStore::make_partition_desc(rep, 256u, 512u);
    expect(rep_res.ok() && rep_res.value().ranges.empty(), "replicated partition");

    ShardSpec col{PartitionAxis::ColParallel, 1u, 2u, {}};
    auto col_res = WeightStore::make_partition_desc(col, 256u, 512u);
    expect(col_res.ok() && col_res.value().axis == 0 &&
               col_res.value().ranges.size() == 1u &&
               col_res.value().ranges[0].global_offset == 128u &&
               col_res.value().ranges[0].extent == 128u,
           "col parallel partition");

    ShardSpec row{PartitionAxis::RowParallel, 1u, 4u, {}};
    auto row_res = WeightStore::make_partition_desc(row, 256u, 512u);
    expect(row_res.ok() && row_res.value().axis == 1 &&
               row_res.value().ranges.size() == 1u &&
               row_res.value().ranges[0].global_offset == 128u &&
               row_res.value().ranges[0].extent == 128u,
           "row parallel partition");

    ShardSpec vocab{PartitionAxis::VocabRowParallel, 1u, 3u, {}};
    auto vocab_res = WeightStore::make_partition_desc(vocab, 10u, 128u);
    expect(vocab_res.ok() && vocab_res.value().ranges.size() == 1u &&
               vocab_res.value().ranges[0].global_offset == 4u &&
               vocab_res.value().ranges[0].extent == 3u,
           "vocab row parallel uneven partition");

    ShardSpec qkv{PartitionAxis::QkvInterleavedCol, 1u, 2u, {128u, 64u, 64u}};
    auto qkv_res = WeightStore::make_partition_desc(qkv, 256u, 512u);
    expect(qkv_res.ok() && qkv_res.value().ranges.size() == 3u,
           "qkv interleaved col partition");

    ShardSpec gated{PartitionAxis::GatedPairCol, 0u, 2u, {}};
    auto gated_res = WeightStore::make_partition_desc(gated, 256u, 512u);
    expect(gated_res.ok() && gated_res.value().ranges.size() == 2u,
           "gated pair col partition");

    ShardSpec bad_rank{PartitionAxis::ColParallel, 2u, 2u, {}};
    expect(!WeightStore::make_partition_desc(bad_rank, 256u, 512u).ok(),
           "out of range rank rejected");
}

}

int main() {
    test_format_traits_and_codecs();
    test_partition_descriptors();
    if (failed != 0) {
        std::fprintf(stderr, "test_quant_codecs: %d failures\n", failed);
        return 1;
    }
    std::printf("test_quant_codecs: PASS\n");
    return 0;
}
