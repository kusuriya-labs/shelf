#include <shelf/models/common/weight_slot.h>

namespace shelf {
namespace models {

namespace RT = ::shelf::runtime;
namespace W = ::shelf::weights;
namespace Q = ::shelf::quantization;

RT::WeightSlot make_weight_slot(const W::MatrixWeight& w) {
    RT::WeightSlot s{};
    s.format = w.format();
    s.compute = w.compute_policy();
    s.prefill_w8a8 = w.prefill_w8a8;
    s.residency = w.effective_residency();
    s.rows = w.rows;
    s.cols = w.cols;
    s.k_padded = w.k_padded;
    s.experts = w.experts != 0u ? w.experts : 1u;
    if (w.partition.has_value() && w.partition->axis == 0) {
        s.vocab_offset = w.partition->ranges.empty()
                             ? static_cast<uint32_t>(w.partition->index) * w.rows
                             : static_cast<uint32_t>(w.partition->ranges.front().global_offset);
        s.vocab_sharded = true;
    }
    if (s.format == Q::WeightFormat::Bf16) {
        s.payload.bf16 = W::Bf16PayloadView{
            W::matrix_payload(w),
            static_cast<uint64_t>(s.experts) * w.rows * w.cols * sizeof(uint16_t),
        };
        return s;
    }
    if (s.format == Q::WeightFormat::Exl3Mul24) {
        W::Exl3PayloadView exl3{};
        if (w.host_resident) {
            exl3.codes = w.host_codes;
            exl3.suh = w.host_exl3_suh;
            exl3.svh = w.host_exl3_svh;
            exl3.marker = w.host_exl3_marker;
        } else {
            exl3.codes = w.codes.ndim() != 0 ? w.codes.data<void>() : nullptr;
            exl3.suh = w.exl3_suh.ndim() != 0 ? w.exl3_suh.data<void>() : nullptr;
            exl3.svh = w.exl3_svh.ndim() != 0 ? w.exl3_svh.data<void>() : nullptr;
            exl3.marker = w.exl3_marker.ndim() != 0 ? w.exl3_marker.data<void>() : nullptr;
        }
        exl3.rate_blocks =
            w.exl3_rate_blocks.ndim() != 0 ? w.exl3_rate_blocks.data<void>() : nullptr;
        exl3.codes_row_stride_bytes = w.codes_row_stride_bytes;
        exl3.codes_batch_stride_bytes = w.codes_batch_stride_bytes;
        exl3.suh_batch_stride_bytes = w.exl3_suh_batch_stride_bytes;
        exl3.svh_batch_stride_bytes = w.exl3_svh_batch_stride_bytes;
        exl3.marker_batch_stride_bytes = w.exl3_marker_batch_stride_bytes;
        exl3.ka = w.exl3_ka;
        exl3.half_rate = w.exl3_half;
        exl3.cpu_nmajor = w.cpu_moe_nmajor;
        exl3.exl3_mod4_packed = w.exl3_mod4_packed;
        s.payload.exl3 = exl3;
        return s;
    }
    if (s.format == Q::WeightFormat::Srd) {
        W::SrdPayloadView srd{};
        srd.codes = w.codes.ndim() != 0 ? w.codes.data<void>() : nullptr;
        srd.dense_codes = w.srd_dense_codes.ndim() != 0 ? w.srd_dense_codes.data<void>() : nullptr;
        srd.scales = w.scales.ndim() != 0 ? w.scales.data<void>() : nullptr;
        srd.su = w.srd_su.ndim() != 0 ? w.srd_su.data<void>() : nullptr;
        srd.sv = w.srd_sv.ndim() != 0 ? w.srd_sv.data<void>() : nullptr;
        srd.act_mu = w.srd_act_mu.ndim() != 0 ? w.srd_act_mu.data<void>() : nullptr;
        srd.mean_bias = w.srd_mean_bias.ndim() != 0 ? w.srd_mean_bias.data<void>() : nullptr;
        srd.row_perm = w.srd_row_perm.ndim() != 0 ? w.srd_row_perm.data<void>() : nullptr;
        srd.tp_biased = w.srd_tp_biased.ndim() != 0 ? w.srd_tp_biased.data<void>() : nullptr;
        srd.dense_rows = w.srd_dense_rows;
        srd.had_k = w.srd_had_k;
        srd.had_n = w.srd_had_n;
        srd.dmode = w.srd_dmode;
        srd.trellis_version = w.srd_trellis_version;
        srd.base_bits = w.srd_base_bits;
        srd.mid_rows = w.srd_mid_rows;
        srd.base_rows = w.srd_base_rows;
        srd.two_pass_h128 = w.srd_two_pass_h128;
        s.payload.srd = srd;
        return s;
    }
    W::BlockQuantPayloadView block{};
    if (w.host_resident) {
        block.codes = w.host_codes;
        block.scales = w.host_scales;
        block.row_ref = w.host_row_ref;
    } else {
        block.codes = w.codes.ndim() != 0 ? w.codes.data<void>() : nullptr;
        block.scales = w.scales.ndim() != 0 ? w.scales.data<void>() : nullptr;
        block.row_ref = w.row_ref.ndim() != 0 ? w.row_ref.data<void>() : nullptr;
    }
    block.codes_row_stride_bytes = w.codes_row_stride_bytes;
    block.scale_row_stride_bytes = w.scale_row_stride_bytes;
    block.storage_scale_stride_bytes = w.storage_scale_stride_bytes;
    block.codes_batch_stride_bytes = w.codes_batch_stride_bytes;
    block.scales_batch_stride_bytes = w.scales_batch_stride_bytes;
    block.weight_scale_group = w.weight_scale_group;
    block.preshuffled = w.preshuffled;
    block.row_ref_exact = w.row_ref_exact;
    s.payload.block = block;
    return s;
}

}
}
