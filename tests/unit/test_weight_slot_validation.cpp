#include <shelf/inference/execution/weight_slot_validation.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/models/common/weight_slot.h>
#include <shelf/runtime/execution/weight_table.h>
#include <shelf/weights/matrix_weight.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

namespace RT = ::shelf::runtime;
namespace Q = ::shelf::quantization::mxfp4;
namespace MW = ::shelf::weights;
namespace Quant = ::shelf::quantization;

alignas(64) unsigned char g_backing[64];
const void* g_ptr = g_backing;

RT::WeightSlot mxfp4_slot(uint32_t rows, uint32_t cols, uint32_t k_padded,
                          uint32_t experts, uint64_t codes_batch,
                          uint64_t scales_batch) {
    RT::WeightSlot s{};
    s.rows = rows;
    s.cols = cols;
    s.k_padded = k_padded;
    s.format = Quant::WeightFormat::Mxfp4G32;
    s.compute = Quant::ComputePolicy::W4A8AccumF32;
    s.payload.block.codes = g_ptr;
    s.payload.block.scales = g_ptr;
    s.payload.block.row_ref = g_ptr;
    s.payload.block.codes_row_stride_bytes = (k_padded / 32u) * Q::mxfp4_native_block_bytes;
    s.payload.block.scale_row_stride_bytes = k_padded / 32u;
    s.payload.block.weight_scale_group = 32u;
    s.payload.block.preshuffled = true;
    s.experts = experts;
    s.payload.block.codes_batch_stride_bytes = codes_batch;
    s.payload.block.scales_batch_stride_bytes = scales_batch;
    return s;
}

RT::WeightSlot exl3_slot() {
    RT::WeightSlot s{};
    s.rows = 128u;
    s.cols = 128u;
    s.k_padded = 128u;
    s.format = Quant::WeightFormat::Exl3Mul24;
    s.compute = Quant::ComputePolicy::Int8AccumI32;
    s.payload.exl3.codes = g_ptr;
    s.payload.exl3.suh = g_ptr;
    s.payload.exl3.svh = g_ptr;
    s.payload.exl3.marker = g_ptr;
    s.payload.exl3.ka = 4u;
    s.payload.exl3.half_rate = 0u;
    s.payload.exl3.codes_row_stride_bytes = 8u * 64u * 2u;
    return s;
}

MW::MatrixWeight mxfp4_matrix(uint32_t rows, uint32_t cols, uint32_t k_padded,
                              uint32_t experts) {
    MW::MatrixWeight w{};
    w.encoding = MW::MatrixEncoding::Mxfp4;
    shelf::weights::apply_default_compute_spec(w);
    w.rows = rows;
    w.cols = cols;
    w.k_padded = k_padded;
    w.codes_row_stride_bytes = (k_padded / 32u) * Q::mxfp4_native_block_bytes;
    w.scale_row_stride_bytes = k_padded / 32u;
    w.weight_scale_group = 32u;
    w.preshuffled = true;
    w.experts = experts;
    if (experts > 1u) {
        w.codes_batch_stride_bytes = Q::mxfp4_native_codes_batch_stride_bytes(rows, k_padded);
        w.scales_batch_stride_bytes = Q::mxfp4_native_scale_batch_stride_bytes(rows, k_padded);
    }
    return w;
}

}

int main() {
    const uint32_t experts = 8u;
    const uint32_t rows = 1024u;
    const uint32_t cols = 2048u;
    const uint32_t kp = 2048u;
    const uint64_t codes_batch = Q::mxfp4_native_codes_batch_stride_bytes(rows, kp);
    const uint64_t scales_batch = Q::mxfp4_native_scale_batch_stride_bytes(rows, kp);

    auto ok_slot = [&](const RT::WeightSlot& s, const char* what) {
        auto st = shelf::execution::validate_host_weight_slot(s, 0);
        check(st.ok(), what);
        if (!st.ok()) std::printf("     %s\n", st.message().c_str());
    };
    auto rejected = [&](const RT::WeightSlot& s, const char* what) {
        check(!shelf::execution::validate_host_weight_slot(s, 0).ok(), what);
    };

    RT::WeightSlot dense_bf16{};
    dense_bf16.rows = 512;
    dense_bf16.cols = 2048;
    dense_bf16.format = Quant::WeightFormat::Bf16;
    dense_bf16.payload.bf16.data = g_ptr;
    dense_bf16.payload.bf16.bytes = static_cast<uint64_t>(dense_bf16.rows) * dense_bf16.cols * 2u;
    ok_slot(dense_bf16, "dense bf16 slot accepted");

    ok_slot(mxfp4_slot(1024, 2048, 2048, 1u, 0, 0), "dense mxfp4 slot accepted");
    ok_slot(exl3_slot(), "exl3 slot accepted");
    {
        RT::WeightSlot s = exl3_slot();
        s.payload.exl3.suh = nullptr;
        rejected(s, "exl3 slot without suh rejected");
        s = exl3_slot();
        s.payload.exl3.ka = 9u;
        rejected(s, "exl3 slot with a bad bit rate rejected");
        s = exl3_slot();
        s.payload.exl3.codes_row_stride_bytes = 7u;
        rejected(s, "exl3 slot with a bad trellis stride rejected");
        s = exl3_slot();
        s.cols = 64u;
        s.k_padded = 64u;
        rejected(s, "exl3 slot with a non-128 shape rejected");
        s = exl3_slot();
        s.payload.exl3.ka = 0u;
        s.payload.exl3.rate_blocks = nullptr;
        rejected(s, "exl3 slot with zero bit rate and no rate_blocks rejected");
    }

    ok_slot(mxfp4_slot(rows, cols, kp, experts,
                       codes_batch, scales_batch),
          "rank-3 w13 expert plane slot accepted");
    ok_slot(mxfp4_slot(rows, cols, kp, experts,
                       codes_batch, scales_batch),
          "rank-3 w2 expert plane slot accepted");

    rejected(mxfp4_slot(rows, cols, kp, 0u, codes_batch,
                        scales_batch),
             "experts 0 rejected");
    rejected(mxfp4_slot(rows, cols, kp, experts, 0, scales_batch),
             "rank-3 with zero codes batch stride rejected");
    rejected(mxfp4_slot(rows, cols, kp, experts, codes_batch, 0),
             "rank-3 with zero scales batch stride rejected");
    rejected(mxfp4_slot(rows, cols, kp, experts, codes_batch + 1,
                        scales_batch),
             "rank-3 with tampered codes batch stride rejected");
    rejected(mxfp4_slot(rows, cols, kp, experts, codes_batch,
                        scales_batch + 1),
             "rank-3 with tampered scales batch stride rejected");
    rejected(mxfp4_slot(rows - 1u, cols, kp, experts,
                        Q::mxfp4_native_codes_batch_stride_bytes(rows - 1u, kp),
                        Q::mxfp4_native_scale_batch_stride_bytes(rows - 1u, kp)),
             "rank-3 with output rows not a multiple of 16 rejected");
    rejected(mxfp4_slot(rows, cols, kp + 64u, experts,
                        Q::mxfp4_native_codes_batch_stride_bytes(rows, kp + 64u),
                        Q::mxfp4_native_scale_batch_stride_bytes(rows, kp + 64u)),
             "rank-3 with k_padded not a multiple of 128 rejected");

    {
        RT::WeightSlot plain{};
        plain.format = Quant::WeightFormat::Bf16;
        plain.payload.bf16.data = g_ptr;
        plain.rows = rows;
        plain.k_padded = plain.cols = cols;
        plain.experts = experts;
        plain.payload.bf16.bytes = static_cast<uint64_t>(experts) * rows * cols * 2;
        check(shelf::execution::validate_host_weight_slot(plain, 0).ok(), "contiguous BF16 experts");
        plain.payload.bf16.bytes -= 2;
        rejected(plain, "truncated BF16 experts");
    }

    {
        const MW::MatrixWeight w = mxfp4_matrix(rows, cols, kp, experts);
        const RT::WeightSlot s = shelf::models::make_weight_slot(w);
        check(s.experts == experts, "make_weight_slot carries the expert count");
        check(s.payload.block.codes_batch_stride_bytes == w.codes_batch_stride_bytes,
              "make_weight_slot carries the codes batch stride");
        check(s.payload.block.scales_batch_stride_bytes == w.scales_batch_stride_bytes,
              "make_weight_slot carries the scales batch stride");
        check(s.payload.block.codes_row_stride_bytes == w.codes_row_stride_bytes &&
                  s.payload.block.scale_row_stride_bytes == w.scale_row_stride_bytes,
              "make_weight_slot keeps one expert's row strides");
    }
    {
        const MW::MatrixWeight w = mxfp4_matrix(5120, 2048, 2048, 1u);
        const RT::WeightSlot s = shelf::models::make_weight_slot(w);
        check(s.experts == 1u, "a dense weight slot has one expert");
        check(s.payload.block.codes_batch_stride_bytes == 0u &&
                  s.payload.block.scales_batch_stride_bytes == 0u,
              "a dense weight slot has no batch stride");
    }

    {
        auto int8_slot = [&](uint32_t c) {
            RT::WeightSlot s{};
            s.rows = 64;
            s.cols = c;
            s.k_padded = c;
            s.format = Quant::WeightFormat::Int8W32;
            s.payload.block.codes = g_ptr;
            s.payload.block.scales = g_ptr;
            s.payload.block.codes_row_stride_bytes = c;
            s.payload.block.scale_row_stride_bytes = (c / 32u) * 2u;
            return s;
        };
        ok_slot(int8_slot(96u), "int8_w32 slot with 32-aligned cols != 128 accepted");
        ok_slot(int8_slot(2048u), "int8_w32 slot with 2048 cols accepted");
        RT::WeightSlot bad = int8_slot(95u);
        rejected(bad, "int8_w32 slot with non-32-aligned cols rejected");
        bad = int8_slot(96u);
        bad.payload.block.scales = nullptr;
        rejected(bad, "int8_w32 slot without scales rejected");
        bad = int8_slot(96u);
        bad.payload.block.scale_row_stride_bytes = 2u;
        rejected(bad, "int8_w32 slot with bad scale stride rejected");
    }
    {
        RT::WeightSlot ks{};
        ks.rows = 128u;
        ks.cols = 128u;
        ks.k_padded = 128u;
        ks.format = Quant::WeightFormat::Srd;
        ks.compute = Quant::ComputePolicy::Int8AccumI32;
        ks.payload.srd.codes = g_ptr;
        ks.payload.srd.scales = g_ptr;
        ks.payload.srd.tp_biased = g_ptr;
        ks.payload.srd.dense_rows = 0u;
        ks.payload.srd.had_k = 64u;
        ks.payload.srd.had_n = 16u;
        ks.payload.srd.dmode = 0u;
        ok_slot(ks, "srd slot accepted");
        RT::WeightSlot ks_nohad = ks;
        ks_nohad.cols = 96u;
        ks_nohad.k_padded = 96u;
        ks_nohad.payload.srd.had_k = 1u;
        ok_slot(ks_nohad, "srd slot with cols=96 had_k=1 accepted");
        RT::WeightSlot bad_ks = ks;
        bad_ks.payload.srd.tp_biased = nullptr;
        rejected(bad_ks, "srd slot without tp_biased rejected");
        bad_ks = ks;
        bad_ks.payload.srd.dmode = 2u;
        rejected(bad_ks, "srd slot with invalid dmode rejected");
    }

    if (g_fail != 0) {
        std::printf("FAILED %d checks\n", g_fail);
        return 1;
    }
    std::printf("all weight slot validation checks passed\n");
    return 0;
}
