#include <shelf/runtime/dflash2/proposal_shard.h>

#include <shelf/kernels/dflash2/proposal_stats.h>
#include <shelf/kernels/dflash2/topk.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/head_screen.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace shelf::runtime::dflash2 {

namespace {

template <typename T>
Status allocate_contiguous(
    gpu::GpuArena& arena,
    const std::vector<std::size_t>& shape,
    gpu::Tensor& out) {
    std::size_t count = 1;
    for (std::size_t d : shape) {
        if (d == 0u) {
            return Status::invalid_argument("proposal shard shape has a zero dim", __FILE__,
                                            __LINE__);
        }
        if (std::numeric_limits<std::size_t>::max() / count < d) {
            return Status::invalid_argument("proposal shard element count overflow",
                                            __FILE__, __LINE__);
        }
        count *= d;
    }
    auto view = arena.allocate_aligned(count * sizeof(T), 128);
    if (!view.ok()) return view.status();
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto result = gpu::Tensor::create<T>(backing, shape, strides);
    if (!result.ok()) return result.status();
    out = result.release();
    return Status::make_ok();
}

bool exl3_head_layout_valid(const shelf::weights::MatrixWeight& head) {
    using shelf::weights::MatrixEncoding;
    if (head.encoding != MatrixEncoding::Exl3) return true;
    if (head.preshuffled || head.codes.ndim() == 0 || head.exl3_suh.ndim() == 0 ||
        head.exl3_svh.ndim() == 0) {
        return false;
    }
    if (head.k_padded != head.cols || (head.rows % 128u) != 0u ||
        (head.cols % 128u) != 0u) {
        return false;
    }
    if ((!head.exl3_rate_blocks.ndim() && head.exl3_ka < 1u) || head.exl3_ka > 8u ||
        (head.exl3_half && (head.exl3_ka < 2u || head.exl3_ka > 4u))) {
        return false;
    }
    return head.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
}

constexpr bool topk_reference_enabled() noexcept { return false; }

bool proposal_shard_use_head_screen(
    const ProposalShardBuffers& buffers,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden) noexcept {
    const void* hs_codes = buffers.shared_head_screen_codes != nullptr
        ? buffers.shared_head_screen_codes
        : (buffers.head_screen_codes.ndim() != 0u ? buffers.head_screen_codes.data<void>() : nullptr);
    const uint16_t* hs_scales = buffers.shared_head_screen_scales != nullptr
        ? buffers.shared_head_screen_scales
        : (buffers.head_screen_scales.ndim() != 0u ? buffers.head_screen_scales.data<uint16_t>() : nullptr);
    if (hs_codes == nullptr || hs_scales == nullptr ||
        buffers.head_screen_mode == shelf::kernel::HeadScreenMode::Off ||
        rows == 0u || rows > shelf::kernel::kHeadScreenMaxRows) {
        return false;
    }
    const std::size_t accum_bytes = buffers.exl3_accum.ndim() != 0u
        ? buffers.exl3_accum.allocation_bytes()
        : 0u;
    const uint32_t hot = std::min(buffers.head_screen_hot, vocab / 128u);
    const std::size_t required =
        shelf::kernel::head_screen_scratch_bytes(rows, vocab, hidden, hot);
    return required != 0u && accum_bytes >= required;
}

Status proposal_shard_exl3(
    const shelf::weights::MatrixWeight& head,
    const ProposalShardBuffers& buffers,
    const bf16_t* hidden,
    uint32_t hidden_stride,
    uint32_t rows,
    hipStream_t stream,
    bool allow_head_screen) {
    if (!exl3_head_layout_valid(head)) {
        return Status::invalid_argument("proposal shard exl3 head layout is invalid",
                                        __FILE__, __LINE__);
    }
    if (head.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1) {
        if (!buffers.exl3_mul24 || buffers.exl3_codes.ndim() == 0 ||
            buffers.exl3_scales.ndim() == 0 || buffers.exl3_accum.ndim() == 0) {
            return Status::invalid_argument("proposal shard exl3 int8 workspace is missing",
                                            __FILE__, __LINE__);
        }
        const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(
            head.k_padded, buffers.max_rows);
        if (layout.k_padded != head.k_padded) {
            return Status::invalid_state("proposal shard activation k mismatch", __FILE__,
                                         __LINE__);
        }
        auto* codes = buffers.exl3_codes.data<int8_t>();
        auto* scales = buffers.exl3_scales.data<float>();
        auto* accum = buffers.exl3_accum.data<float>();
        hipError_t err = shelf::kernel::launch_exl3_mul24_rotate_quantize(
            hidden, hidden_stride, head.exl3_suh.data<uint16_t>(), codes, scales, rows,
            head.cols, layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream);
        if (err == hipSuccess && allow_head_screen &&
            proposal_shard_use_head_screen(buffers, rows, head.rows, head.cols)) {
            const void* hs_codes = buffers.shared_head_screen_codes != nullptr
                ? buffers.shared_head_screen_codes
                : buffers.head_screen_codes.data<void>();
            const uint16_t* hs_scales = buffers.shared_head_screen_scales != nullptr
                ? buffers.shared_head_screen_scales
                : buffers.head_screen_scales.data<uint16_t>();
            const uint32_t hot = std::min(buffers.head_screen_hot, head.rows / 128u);
            shelf::kernel::HeadScreenArgs args{
                hs_codes,
                hs_scales,
                head.codes.data<uint16_t>(),
                head.exl3_svh.data<uint16_t>(),
                codes,
                scales,
                buffers.logits.data<float>(),
                accum,
                rows,
                head.rows,
                head.cols,
                layout.code_row_stride_bytes,
                layout.scale_row_stride_bytes / 4u,
                buffers.local_vocab,
                hot,
                buffers.head_screen_mode,
                false};
            err = shelf::kernel::launch_head_screen_exl3_mul24(args, stream);
            if (err != hipSuccess) {
                return Status::hip_error("proposal shard head screen launch",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
        if (err == hipSuccess) {
            err = shelf::kernel::launch_exl3_mul24_gemm(
                codes, scales, layout.code_row_stride_bytes, layout.scale_row_stride_bytes,
                head.codes.data<uint16_t>(), head.exl3_ka, accum, rows, head.rows,
                head.cols, 1u, stream, nullptr, head.exl3_half,
                head.exl3_rate_blocks.ndim() ? head.exl3_rate_blocks.data<::shelf::quantization::exl3::RateBlock>() : nullptr);
        }
        if (err == hipSuccess) {
            err = shelf::kernel::launch_exl3_mul24_rotate_out(
                accum, head.exl3_svh.data<uint16_t>(), buffers.logits.data<float>(),
                shelf::kernel::Exl3OutputDType::F32, rows, head.rows, buffers.local_vocab,
                1u, stream);
        }
        if (err != hipSuccess) {
            return Status::hip_error("proposal shard exl3 int8 launch",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    return Status::unsupported("proposal shard exl3 format unsupported", __FILE__, __LINE__);
}

}  // namespace

namespace {

constexpr std::size_t kProposalAlign = 128u;

std::size_t align_proposal(std::size_t bytes) noexcept {
    return ((bytes + kProposalAlign - 1u) / kProposalAlign) * kProposalAlign;
}

}  // namespace

bool proposal_shard_coarse_head_eligible(
    const shelf::weights::MatrixWeight& head) noexcept {
    using shelf::weights::MatrixEncoding;
    if (head.encoding != MatrixEncoding::Exl3 ||
        head.quant_spec != shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1 ||
        head.exl3_rate_blocks.ndim() != 0u || head.exl3_ka != 6u || head.exl3_half ||
        head.preshuffled || head.k_padded != head.cols || head.cols == 0u ||
        (head.cols % 128u) != 0u || head.rows == 0u || (head.rows % 128u) != 0u ||
        (head.rows / 128u) > shelf::kernel::kHeadScreenMaxBlocks ||
        head.codes.ndim() == 0u || head.exl3_svh.ndim() == 0u) {
        return false;
    }
    return shelf::kernel::head_screen_table_bytes(
               head.rows, head.cols, shelf::kernel::default_head_screen_mode()) != 0u;
}

std::size_t proposal_shard_bytes(
    const shelf::weights::MatrixWeight& head,
    uint32_t max_rows,
    uint32_t local_vocab,
    uint32_t top_k,
    bool enable_coarse_head) noexcept {
    if (max_rows == 0u || local_vocab == 0u || top_k == 0u) return 0u;
    const std::size_t rows = max_rows;
    std::size_t bytes = align_proposal(rows * local_vocab * sizeof(float));
    bytes += align_proposal(rows * top_k * sizeof(int32_t));
    bytes += align_proposal(rows * top_k * sizeof(float));
    bytes += align_proposal(
        rows * shelf::kernel::kDflash2TopKScratchPerRow * sizeof(int32_t));
    bytes += align_proposal(
        rows * shelf::kernel::kDflash2TopKScratchPerRow * sizeof(float));
    bytes += align_proposal(rows * 2u * sizeof(float));
    if (head.encoding == shelf::weights::MatrixEncoding::Exl3 &&
        head.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1) {
        const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(
            head.k_padded, max_rows);
        bytes += align_proposal(static_cast<std::size_t>(layout.codes_bytes()));
        bytes += align_proposal(static_cast<std::size_t>(layout.scales_bytes()));
        bytes += align_proposal(rows * local_vocab * sizeof(float));
        if (enable_coarse_head && proposal_shard_coarse_head_eligible(head)) {
            const auto mode = shelf::kernel::default_head_screen_mode();
            const std::size_t codes_bytes =
                shelf::kernel::head_screen_codes_bytes(local_vocab, head.cols, mode);
            const std::size_t scales_bytes =
                shelf::kernel::head_screen_scales_bytes(local_vocab, head.cols);
            if (codes_bytes != 0u && scales_bytes != 0u) {
                bytes += align_proposal(codes_bytes) + align_proposal(scales_bytes);
            }
        }
    }
    return bytes;
}

std::size_t proposal_peer_bytes(
    uint32_t max_rows,
    uint32_t hidden_stride) noexcept {
    if (max_rows == 0u || hidden_stride == 0u) return 0u;
    return align_proposal(static_cast<std::size_t>(max_rows) * hidden_stride *
                          sizeof(bf16_t));
}

std::size_t proposal_leader_bytes(
    uint32_t ranks,
    uint32_t max_rows,
    uint32_t top_k) noexcept {
    if (ranks == 0u || max_rows == 0u || top_k == 0u) return 0u;
    const std::size_t stride = static_cast<std::size_t>(max_rows) * top_k;
    std::size_t bytes = align_proposal(ranks * stride * sizeof(int32_t));
    bytes += align_proposal(ranks * stride * sizeof(float));
    bytes += align_proposal(ranks * static_cast<std::size_t>(max_rows) * 2u * sizeof(float));
    return bytes;
}

Result<ProposalShardBuffers> create_proposal_shard_buffers(
    gpu::GpuArena& arena,
    const shelf::weights::MatrixWeight& head,
    uint32_t max_rows,
    uint32_t local_vocab,
    uint32_t top_k,
    bool enable_coarse_head,
    hipStream_t init_stream,
    const void* shared_head_screen_codes,
    const uint16_t* shared_head_screen_scales,
    shelf::kernel::HeadScreenMode shared_head_screen_mode,
    uint32_t shared_head_screen_hot) {
    using shelf::weights::MatrixEncoding;
    if (max_rows == 0u || local_vocab == 0u || top_k == 0u ||
        top_k > shelf::kernel::kDflash2TopKMaxK) {
        return Status::invalid_argument("proposal shard geometry is invalid", __FILE__,
                                        __LINE__);
    }
    if (head.rows != local_vocab || head.cols == 0u) {
        return Status::invalid_argument("proposal shard head does not match the shard",
                                        __FILE__, __LINE__);
    }
    if (head.encoding != MatrixEncoding::Int8W32 && head.encoding != MatrixEncoding::Exl3 &&
        head.encoding != MatrixEncoding::Bf16) {
        return Status::unsupported("proposal shard head encoding is unsupported", __FILE__,
                                   __LINE__);
    }
    if (head.encoding == MatrixEncoding::Exl3 && !exl3_head_layout_valid(head)) {
        return Status::invalid_argument("proposal shard exl3 head layout is invalid",
                                        __FILE__, __LINE__);
    }

    ProposalShardBuffers buffers;
    buffers.max_rows = max_rows;
    buffers.local_vocab = local_vocab;
    buffers.top_k = top_k;
    Status st = allocate_contiguous<float>(arena, {max_rows, local_vocab}, buffers.logits);
    if (!st.ok()) return st;
    st = allocate_contiguous<int32_t>(arena, {max_rows, top_k}, buffers.topk_ids);
    if (!st.ok()) return st;
    st = allocate_contiguous<float>(arena, {max_rows, top_k}, buffers.topk_logits);
    if (!st.ok()) return st;
    st = allocate_contiguous<int32_t>(
        arena, {max_rows, shelf::kernel::kDflash2TopKScratchPerRow}, buffers.scratch_ids);
    if (!st.ok()) return st;
    st = allocate_contiguous<float>(
        arena, {max_rows, shelf::kernel::kDflash2TopKScratchPerRow}, buffers.scratch_logits);
    if (!st.ok()) return st;
    st = allocate_contiguous<float>(arena, {max_rows, 2u}, buffers.stats);
    if (!st.ok()) return st;

    if (head.encoding == MatrixEncoding::Exl3 &&
        head.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1) {
        const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(
            head.k_padded, max_rows);
        if (layout.k_padded != head.k_padded) {
            return Status::invalid_argument("proposal shard activation k is not supported",
                                            __FILE__, __LINE__);
        }
        st = allocate_contiguous<int8_t>(arena, {layout.codes_bytes()}, buffers.exl3_codes);
        if (!st.ok()) return st;
        st = allocate_contiguous<float>(
            arena, {layout.scales_bytes() / sizeof(float)}, buffers.exl3_scales);
        if (!st.ok()) return st;
        st = allocate_contiguous<float>(arena, {max_rows, local_vocab}, buffers.exl3_accum);
        if (!st.ok()) return st;
        buffers.exl3_mul24 = true;
        if (enable_coarse_head && proposal_shard_coarse_head_eligible(head)) {
            if (shared_head_screen_codes != nullptr && shared_head_screen_scales != nullptr &&
                shared_head_screen_mode != shelf::kernel::HeadScreenMode::Off) {
                buffers.shared_head_screen_codes = shared_head_screen_codes;
                buffers.shared_head_screen_scales = shared_head_screen_scales;
                buffers.head_screen_mode = shared_head_screen_mode;
                const uint32_t hot = shared_head_screen_hot != 0u
                    ? shared_head_screen_hot
                    : shelf::kernel::default_head_screen_hot();
                buffers.head_screen_hot = std::min(hot, local_vocab / 128u);
            } else {
            const auto mode = shelf::kernel::default_head_screen_mode();
            const std::size_t codes_bytes =
                shelf::kernel::head_screen_codes_bytes(local_vocab, head.cols, mode);
            const std::size_t scales_bytes =
                shelf::kernel::head_screen_scales_bytes(local_vocab, head.cols);
            if (mode != shelf::kernel::HeadScreenMode::Off &&
                codes_bytes != 0u && scales_bytes != 0u) {
                const std::size_t checkpoint = arena.used();
                Status hs = allocate_contiguous<uint32_t>(
                    arena, {codes_bytes / sizeof(uint32_t)}, buffers.head_screen_codes);
                if (hs.ok()) {
                    hs = allocate_contiguous<uint16_t>(
                        arena, {scales_bytes / sizeof(uint16_t)}, buffers.head_screen_scales);
                }
                if (hs.ok()) {
                    hipError_t err = shelf::kernel::build_head_screen_exl3_mul24(
                        head.codes.data<uint16_t>(), head.exl3_svh.data<uint16_t>(),
                        buffers.head_screen_codes.data<void>(),
                        buffers.head_screen_scales.data<uint16_t>(),
                        local_vocab, head.cols, mode, init_stream);
                    if (err == hipSuccess) err = hipStreamSynchronize(init_stream);
                    if (err != hipSuccess) {
                        return Status::hip_error("build proposal shard head screen",
                                                 hipGetErrorString(err), __FILE__, __LINE__);
                    }
                    buffers.head_screen_mode = mode;
                    buffers.head_screen_hot =
                        std::min(shelf::kernel::default_head_screen_hot(), local_vocab / 128u);
                } else {
                    buffers.head_screen_codes = gpu::Tensor{};
                    buffers.head_screen_scales = gpu::Tensor{};
                    const Status rw = arena.rewind(checkpoint, init_stream);
                    if (!rw.ok()) return rw;
                }
            }
            }
        }
    }
    return buffers;
}

namespace {

Status proposal_shard_finish(
    const ProposalShardBuffers& buffers,
    uint32_t rows,
    uint32_t vocab_offset,
    hipStream_t stream,
    bool compute_normalizers,
    uint32_t valid_local_vocab) {
    const uint32_t eff_vocab =
        (valid_local_vocab != 0u && valid_local_vocab < buffers.local_vocab)
            ? valid_local_vocab
            : buffers.local_vocab;
    const bool use_reference =
        topk_reference_enabled() || buffers.top_k != shelf::kernel::kDflash2TopKMaxK;
    hipError_t err = use_reference
        ? shelf::kernel::launch_dflash2_topk_f32(
              buffers.logits.data<float>(), rows, eff_vocab, buffers.local_vocab,
              buffers.top_k, buffers.topk_ids.data<int32_t>(),
              buffers.topk_logits.data<float>(), buffers.scratch_ids.data<int32_t>(),
              buffers.scratch_logits.data<float>(), static_cast<int32_t>(vocab_offset), stream)
        : shelf::kernel::launch_dflash2_topk_f32_optimized(
              buffers.logits.data<float>(), rows, eff_vocab, buffers.local_vocab,
              buffers.top_k, buffers.topk_ids.data<int32_t>(),
              buffers.topk_logits.data<float>(), buffers.scratch_ids.data<int32_t>(),
              buffers.scratch_logits.data<float>(), static_cast<int32_t>(vocab_offset),
              shelf::kernel::dflash2_topk_default_plan(), stream);
    if (err != hipSuccess) {
        return Status::hip_error("proposal shard topk launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (compute_normalizers) {
        err = shelf::kernel::launch_dflash2_row_logsumexp(
            buffers.logits.data<float>(), rows, eff_vocab, buffers.local_vocab,
            buffers.stats.data<float>(), stream);
        if (err != hipSuccess) {
            return Status::hip_error("proposal shard logsumexp launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

}  // namespace

Status proposal_shard_compute(
    const shelf::weights::MatrixWeight& head,
    const ProposalShardBuffers& buffers,
    const bf16_t* hidden,
    uint32_t hidden_stride,
    uint32_t rows,
    uint32_t vocab_offset,
    hipStream_t stream,
    bool compute_normalizers,
    bool allow_head_screen,
    uint32_t valid_local_vocab) {
    using shelf::weights::MatrixEncoding;
    if (hidden == nullptr) {
        return Status::invalid_argument("proposal shard hidden is null", __FILE__, __LINE__);
    }
    if (rows == 0u || rows > buffers.max_rows) {
        return Status::invalid_argument("proposal shard rows out of range", __FILE__,
                                        __LINE__);
    }
    if (head.encoding != MatrixEncoding::Int8W32 && head.encoding != MatrixEncoding::Exl3 &&
        head.encoding != MatrixEncoding::Bf16) {
        return Status::unsupported("proposal shard head encoding is unsupported", __FILE__,
                                   __LINE__);
    }
    if (head.rows != buffers.local_vocab || head.cols == 0u ||
        hidden_stride < head.cols) {
        return Status::invalid_argument("proposal shard head geometry mismatch", __FILE__,
                                        __LINE__);
    }
    if (head.encoding == MatrixEncoding::Exl3) {
        Status st = proposal_shard_exl3(head, buffers, hidden, hidden_stride, rows, stream,
                                        allow_head_screen && !compute_normalizers);
        if (!st.ok()) return st;
        return proposal_shard_finish(buffers, rows, vocab_offset, stream, compute_normalizers,
                                     valid_local_vocab);
    }
    if (head.encoding == MatrixEncoding::Bf16) {
        const void* weight = head.bf16.ndim() != 0u ? head.bf16.data<void>() : nullptr;
        if (weight == nullptr) {
            return Status::invalid_argument("proposal shard head payload missing", __FILE__,
                                            __LINE__);
        }
        shelf::kernel::Bf16GemmConfig config;
        if (rows <= shelf::kernel::kBf16GemmExactRowsKernelMax) {
            config.id = shelf::kernel::Bf16GemmConfigId::ExactRows;
            config.exact_rows = static_cast<std::uint8_t>(rows);
        } else {
            const bool small_m = shelf::kernel::bf16_smallm_eligible(
                rows, head.rows, head.cols, hidden_stride,
                (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u,
                (reinterpret_cast<std::uintptr_t>(hidden) & 15u) == 0u);
            config = small_m ? shelf::kernel::bf16_smallm_config(rows, head.rows)
                             : shelf::kernel::Bf16GemmConfig{
                                   shelf::kernel::Bf16GemmConfigId::Wmma, 0u};
        }
        const hipError_t herr = shelf::kernel::launch_gemm_bf16(
            config, static_cast<const bf16_t*>(weight), hidden, buffers.logits.data<float>(),
            shelf::kernel::Bf16GemmOutputDType::F32, rows, head.rows, head.cols,
            hidden_stride, buffers.local_vocab, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("proposal shard bf16 launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
        return proposal_shard_finish(buffers, rows, vocab_offset, stream, compute_normalizers,
                                     valid_local_vocab);
    }
    if (head.codes.ndim() == 0 || head.scales.ndim() == 0) {
        return Status::invalid_argument("proposal shard head payload missing", __FILE__,
                                        __LINE__);
    }
    hipError_t err = shelf::kernel::launch_lm_head_int8_w32(
        hidden, hidden_stride, head.codes.data<uint8_t>(), head.scales.data<shelf::fp16_t>(),
        buffers.logits.data<float>(), buffers.local_vocab, rows, buffers.local_vocab,
        head.cols, stream);
    if (err != hipSuccess) {
        return Status::hip_error("proposal shard lm_head launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return proposal_shard_finish(buffers, rows, vocab_offset, stream, compute_normalizers,
                                 valid_local_vocab);
}

Status proposal_merge_candidates(
    const int32_t* candidate_ids,
    const float* candidate_logits,
    uint32_t ranks,
    uint32_t rank_stride,
    uint32_t rows,
    uint32_t k,
    int32_t* out_ids,
    float* out_logits,
    hipStream_t stream) {
    const hipError_t err = shelf::kernel::launch_dflash2_merge_ranked_topk(
        candidate_ids, candidate_logits, ranks, rank_stride, rows, k, out_ids, out_logits,
        stream);
    if (err != hipSuccess) {
        return Status::hip_error("proposal merge topk launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status proposal_combine_denominators(
    const float* rank_stats,
    uint32_t ranks,
    uint32_t rank_stride,
    uint32_t rows,
    float* out,
    hipStream_t stream) {
    const hipError_t err = shelf::kernel::launch_dflash2_combine_denominators(
        rank_stats, ranks, rank_stride, rows, out, stream);
    if (err != hipSuccess) {
        return Status::hip_error("proposal denominator launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace shelf::runtime::dflash2
