#include <shelf/models/common/direct_ops.h>

#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/embedding.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/kernels/optimized/linear/fp8_ptpc.h>
#include <shelf/kernels/optimized/linear/srd.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/kernels/optimized/sampling.h>
#include <shelf/kernels/optimized/sampling_rng.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace shelf::models {

namespace {

uint32_t align_up(uint32_t v, uint32_t align) noexcept {
    return (v + align - 1u) & ~(align - 1u);
}

std::size_t align_up_sz(std::size_t v, std::size_t align) noexcept {
    return (v + align - 1u) & ~(align - 1u);
}

Status hip_status(hipError_t err, const char* what, const char* file, int line) {
    if (err == hipSuccess) {
        return Status::make_ok();
    }
    return Status::hip_error(what, hipGetErrorString(err), file, line);
}

kernel::Bf16GemmConfig choose_bf16_config(uint32_t rows, uint32_t out_features, uint32_t k,
                                          uint32_t input_row_stride, bool weight_aligned16,
                                          bool input_aligned16) noexcept {
    using Id = kernel::Bf16GemmConfigId;
    const bool k_aligned = (k & (kernel::kBf16GemmExactKAlignment - 1u)) == 0u;
    if (rows == 1u && k_aligned && weight_aligned16 && input_aligned16) {
        return kernel::Bf16GemmConfig{Id::ExactRows, 1u};
    }
    if (rows >= 2u && rows <= kernel::kBf16GemmExactRowsKernelMax && k_aligned &&
        weight_aligned16 && input_aligned16 &&
        (input_row_stride & (kernel::kBf16GemmExactRowStrideAlignment - 1u)) == 0u) {
        return kernel::Bf16GemmConfig{Id::ExactRows, static_cast<uint8_t>(rows)};
    }
    const bool exact_narrow_chunks =
        out_features > kernel::kBf16GemmSplitKMaxOutFeatures &&
        out_features <= kernel::kBf16GemmExactRowsChunkNarrowMaxOutFeatures;
    if (!exact_narrow_chunks &&
        kernel::bf16_smallm_eligible(rows, out_features, k, input_row_stride, weight_aligned16,
                                     input_aligned16)) {
        return kernel::bf16_smallm_config(rows, out_features);
    }
    if (out_features <= kernel::kBf16GemmSplitKMaxOutFeatures) {
        return kernel::Bf16GemmConfig{Id::WmmaKPartition, 0u};
    }
    if (rows > kernel::kBf16GemmExactRowsKernelMax && rows <= kernel::kBf16GemmExactRowsMax &&
        out_features <= kernel::kBf16GemmExactRowsChunkNarrowMaxOutFeatures && k_aligned &&
        weight_aligned16 && input_aligned16 &&
        (input_row_stride & (kernel::kBf16GemmExactRowStrideAlignment - 1u)) == 0u) {
        return kernel::Bf16GemmConfig{Id::ExactRows, static_cast<uint8_t>(rows)};
    }
    if (rows >= kernel::kBf16GemmWideMinRows) {
        return kernel::Bf16GemmConfig{Id::WmmaWide, 0u};
    }
    return kernel::Bf16GemmConfig{Id::Wmma, 0u};
}

kernel::Fp8FinegrainedGemmConfig choose_fp8_config(uint32_t rows, uint32_t out_features,
                                                   uint32_t k_padded) noexcept {
    using Id = kernel::Fp8FinegrainedGemmConfigId;
    if ((k_padded % kernel::kFp8FinegrainedGemmPrefill2dKChunk) == 0u &&
        (rows % kernel::kBlockScaledGemmPrefill2dRowsPerBlock) == 0u &&
        (out_features % kernel::kFp8FinegrainedGemmPrefill2dOutBlock) == 0u &&
        rows >= kernel::kBlockScaledGemmPrefill2dMinRows &&
        out_features >= kernel::kBlockScaledGemmPrefill2dMinOutFeatures) {
        return kernel::Fp8FinegrainedGemmConfig{Id::Prefill2D};
    }
    if (rows <= kernel::kFp8FinegrainedGemmRowTile || out_features <= 1024u) {
        const uint8_t split_mb = (rows > 32u && out_features >= 1024u) ? 2u : 1u;
        const uint32_t tiles = (out_features + 15u) / 16u;
        const uint32_t row_tile = kernel::kFp8FinegrainedGemmRowTile * split_mb;
        const uint32_t row_blocks = (rows + row_tile - 1u) / row_tile;
        const uint32_t base_waves = tiles * row_blocks;
        const uint32_t groups = k_padded / 128u;
        const uint32_t max_split = std::min(kernel::kFp8FinegrainedGemmSplitKMaxWays,
                                            groups / kernel::kFp8FinegrainedGemmSplitKMinGroups);
        if (base_waves < kernel::kFp8FinegrainedGemmWaveSlots && max_split >= 2u) {
            uint32_t split =
                (kernel::kFp8FinegrainedGemmWaveSlots + base_waves - 1u) / base_waves;
            split = std::min(split, max_split);
            if (split >= 2u) {
                uint32_t chosen = 2u;
                while (chosen < split && chosen < max_split) {
                    chosen <<= 1u;
                }
                if (chosen > max_split) {
                    chosen = 2u;
                    while (chosen * 2u <= max_split) {
                        chosen <<= 1u;
                    }
                }
                return kernel::Fp8FinegrainedGemmConfig{Id::SplitK, static_cast<uint8_t>(chosen),
                                                        split_mb};
            }
        }
    }
    if (rows > kernel::kFp8FinegrainedGemmRowTile &&
        rows <= kernel::kFp8FinegrainedGemmSplitKMaxRows) {
        if (out_features <= 8192u) {
            return kernel::Fp8FinegrainedGemmConfig{Id::RowBlock1};
        }
        return kernel::Fp8FinegrainedGemmConfig{rows <= 32u ? Id::RowBlock2 : Id::RowBlock4};
    }
    if (rows >= 4u * kernel::kFp8FinegrainedGemmRowTile &&
        out_features >= kernel::kBlockScaledGemmRowBlockMinOutFeatures) {
        return kernel::Fp8FinegrainedGemmConfig{Id::RowBlock4};
    }
    if (rows > kernel::kFp8FinegrainedGemmRowTile &&
        out_features >= kernel::kBlockScaledGemmRowBlockMinOutFeatures) {
        return kernel::Fp8FinegrainedGemmConfig{Id::RowBlock2};
    }
    return kernel::Fp8FinegrainedGemmConfig{Id::RowBlock1};
}

kernel::Mxfp4GemmConfig choose_mxfp4_config(uint32_t rows, uint32_t out_features,
                                            uint32_t k_padded) noexcept {
    using Id = kernel::Mxfp4GemmConfigId;
    const uint64_t weight_bytes = static_cast<uint64_t>(out_features) * k_padded / 2u;
    const bool gemv_rows =
        rows <= kernel::kMxfp4GemmGemvMaxRows &&
        (rows <= kernel::kMxfp4GemmGemvWideMaxRows ||
         out_features <= kernel::kMxfp4GemmGemvNarrowMaxOutFeatures);
    if (gemv_rows && weight_bytes <= kernel::kMxfp4GemmGemvMaxWeightBytes) {
        return kernel::Mxfp4GemmConfig{Id::Gemv, 0u};
    }
    const bool prefill2d =
        rows >= kernel::kMxfp4GemmPrefill2dMinRows &&
        (rows % kernel::kMxfp4GemmPrefill2dRowsPerBlock) == 0u &&
        (k_padded % kernel::kMxfp4GemmPrefill2dKChunk) == 0u &&
        (out_features % kernel::kMxfp4GemmPrefill2dOutBlock) == 0u &&
        out_features >= kernel::kMxfp4GemmPrefill2dOutBlock;
    if (prefill2d &&
        (rows >= 1024u ||
         static_cast<uint64_t>(out_features) * k_padded >=
             kernel::kMxfp4GemmPrefill2dMinWeights)) {
        return kernel::Mxfp4GemmConfig{Id::Prefill2D, 0u};
    }
    if ((out_features & 15u) == 0u &&
        ((rows <= kernel::kMxfp4GemmSplitKMaxRows && out_features <= 1024u &&
          k_padded >= kernel::kMxfp4GemmSplitKMinKPadded) ||
         (rows <= 32u && out_features <= 2560u &&
          k_padded < kernel::kMxfp4GemmSplitKMinKPadded))) {
        const uint8_t split_mb = (rows > 32u && out_features >= 1024u) ? 2u : 1u;
        return kernel::Mxfp4GemmConfig{Id::SplitK,
                                       static_cast<uint8_t>(kernel::kMxfp4GemmSplitKWays),
                                       split_mb};
    }
    if (rows <= kernel::kMxfp4GemmRowBlock1MaxRows) {
        return kernel::Mxfp4GemmConfig{Id::RowBlock1, 0u};
    }
    if (rows <= 32u && out_features <= kernel::kMxfp4GemmRowBlock1MaxOutFeatures) {
        return kernel::Mxfp4GemmConfig{Id::RowBlock1, 0u};
    }
    if (rows <= kernel::kMxfp4GemmRowBlock2MaxRows) {
        return kernel::Mxfp4GemmConfig{Id::RowBlock2, 0u};
    }
    return kernel::Mxfp4GemmConfig{Id::RowBlock4, 0u};
}

int32_t select_token_host(const float* logits, uint32_t vocab_size,
                          const scheduling::SamplingConfig& cfg, uint64_t seed,
                          uint64_t draw_index) {
    if (vocab_size == 0u) {
        return 0;
    }
    if (cfg.temperature <= 0.0f) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_id = static_cast<int32_t>(i);
            }
        }
        return best_id;
    }
    float lmax = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > lmax) {
            lmax = logits[i];
        }
    }
    if (!std::isfinite(lmax)) {
        return 0;
    }
    std::vector<uint32_t> order(vocab_size);
    std::iota(order.begin(), order.end(), 0u);
    const bool need_sort = (cfg.top_k > 0u && cfg.top_k < vocab_size) ||
                           (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
    if (need_sort) {
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        });
    }
    uint32_t limit = vocab_size;
    if (cfg.top_k > 0u && cfg.top_k < limit) {
        limit = cfg.top_k;
    }
    const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
    double z = 0.0;
    std::vector<double> probs(limit);
    for (uint32_t i = 0u; i < limit; ++i) {
        const float lv = logits[order[i]];
        const double w = std::isfinite(lv) ? std::exp(static_cast<double>(lv - lmax) * inv_t) : 0.0;
        probs[i] = w;
        z += w;
    }
    const double top_p_mass =
        (cfg.top_p > 0.0f && cfg.top_p < 1.0f) ? static_cast<double>(cfg.top_p) * z : z;
    double prefix = 0.0;
    float best_score = -std::numeric_limits<float>::infinity();
    int32_t best_id = static_cast<int32_t>(order[0]);
    for (uint32_t i = 0u; i < limit; ++i) {
        const double w = probs[i];
        const bool pass_min_p = cfg.min_p <= 0.0f || static_cast<float>(w) >= cfg.min_p;
        const bool take = (i == 0u) || ((prefix < top_p_mass) && pass_min_p);
        if (take) {
            const uint32_t tok = order[i];
            const float u = kernel::sampling_uniform(seed, draw_index, 0u, tok);
            const float score = ((logits[tok] - lmax) / cfg.temperature) +
                                kernel::sampling_gumbel(u);
            if (score > best_score || (score == best_score && static_cast<int32_t>(tok) < best_id)) {
                best_score = score;
                best_id = static_cast<int32_t>(tok);
            }
        }
        prefix += w;
    }
    return best_id;
}

}

Status DirectLinearWorkspace::init(gpu::GpuArena& arena, uint32_t max_rows_cap,
                                   uint32_t max_k_cap, uint32_t max_n_cap,
                                   std::size_t extra_accum_bytes,
                                   std::size_t attn_partial_bytes) {
    max_rows = std::max(max_rows_cap, 1u);
    max_k = align_up(std::max(max_k_cap, 128u), 128u);
    max_n = std::max(max_n_cap, 128u);

    const uint32_t padded_rows = align_up(max_rows, 16u);
    const std::size_t code_bytes = static_cast<std::size_t>(padded_rows) * max_k;
    const std::size_t scale_elems = static_cast<std::size_t>(padded_rows) * (max_k / 128u);
    const std::size_t min_accum_bytes =
        std::max<std::size_t>(
            std::max<std::size_t>(extra_accum_bytes, 4ull * 1024ull * 1024ull),
            static_cast<std::size_t>(std::min(max_rows, 64u)) * max_n * 8u * sizeof(float));
    const std::size_t accum_bytes = align_up_sz(min_accum_bytes, 256u);
    const std::size_t partial_bytes =
        align_up_sz(std::max<std::size_t>(attn_partial_bytes, 4ull * 1024ull * 1024ull), 256u);

    auto r_codes = direct_alloc_1d<uint8_t>(arena, code_bytes, 256u);
    if (!r_codes.ok()) {
        return r_codes.status();
    }
    act_codes = r_codes.release();

    auto r_scales = direct_alloc_1d<float>(arena, scale_elems, 256u);
    if (!r_scales.ok()) {
        return r_scales.status();
    }
    act_scales = r_scales.release();

    auto r_accum = direct_alloc_1d<uint8_t>(arena, accum_bytes, 256u);
    if (!r_accum.ok()) {
        return r_accum.status();
    }
    exl3_accum = r_accum.release();

    auto r_partials = direct_alloc_1d<uint8_t>(arena, partial_bytes, 256u);
    if (!r_partials.ok()) {
        return r_partials.status();
    }
    attn_partials = r_partials.release();

    auto r_err = direct_alloc_1d<uint32_t>(arena, 4u, 64u);
    if (!r_err.ok()) {
        return r_err.status();
    }
    error_word = r_err.release();

    auto r_samp = direct_alloc_1d<int32_t>(arena, max_rows, 64u);
    if (!r_samp.ok()) {
        return r_samp.status();
    }
    sampled_tokens = r_samp.release();

    return hip_status(hipMemset(error_word.data<uint32_t>(), 0, error_word.allocation_bytes()),
                      "direct_ops: clear error_word", __FILE__, __LINE__);
}

void DirectLinearWorkspace::reset() noexcept {
    act_codes = {};
    act_scales = {};
    exl3_accum = {};
    attn_partials = {};
    error_word = {};
    sampled_tokens = {};
    max_rows = 0u;
    max_k = 0u;
    max_n = 0u;
}

Status DirectSlotTable::init(gpu::GpuArena& arena, uint32_t max_seqs_cap,
                             uint32_t max_seq_len_cap, uint32_t max_batch_tokens_cap,
                             uint32_t page_tokens_val) {
    if (max_seqs_cap == 0u || max_seq_len_cap == 0u || max_batch_tokens_cap == 0u ||
        page_tokens_val == 0u) {
        return Status::invalid_argument("direct_ops: invalid slot table dimensions", __FILE__,
                                        __LINE__);
    }
    max_seqs = max_seqs_cap;
    max_seq_len = max_seq_len_cap;
    max_batch_tokens = max_batch_tokens_cap;
    page_tokens = page_tokens_val;
    block_table_stride = (max_seq_len + page_tokens - 1u) / page_tokens;

    slot_pages.assign(max_seqs, {});
    host_block_tables.assign(static_cast<std::size_t>(max_seqs) * block_table_stride,
                             state::kInvalidPageId);
    host_row_slots.resize(max_batch_tokens, 0u);
    host_row_positions.resize(max_batch_tokens, 0u);
    host_token_ids.resize(max_batch_tokens, 0);
    host_output_rows.resize(max_seqs, 0u);
    host_draw_indices.resize(max_seqs, 0u);
    host_sampling.resize(max_seqs);
    host_requests.resize(max_seqs);
    last_max_request_rows = 0u;

    auto r_bt = direct_alloc_1d<uint32_t>(
        arena, static_cast<std::size_t>(max_seqs) * block_table_stride, 256u);
    if (!r_bt.ok()) {
        return r_bt.status();
    }
    dev_block_tables = r_bt.release();

    auto r_rs = direct_alloc_1d<uint32_t>(arena, max_batch_tokens, 64u);
    if (!r_rs.ok()) {
        return r_rs.status();
    }
    dev_row_slots = r_rs.release();

    auto r_rp = direct_alloc_1d<uint32_t>(arena, max_batch_tokens, 64u);
    if (!r_rp.ok()) {
        return r_rp.status();
    }
    dev_row_positions = r_rp.release();

    auto r_tok = direct_alloc_1d<int32_t>(arena, max_batch_tokens, 64u);
    if (!r_tok.ok()) {
        return r_tok.status();
    }
    dev_token_ids = r_tok.release();

    auto r_out = direct_alloc_1d<uint32_t>(arena, max_seqs, 64u);
    if (!r_out.ok()) {
        return r_out.status();
    }
    dev_output_rows = r_out.release();

    auto r_samp = direct_alloc_1d<uint8_t>(
        arena, static_cast<std::size_t>(max_seqs) * sizeof(runtime::DeviceSamplingParams), 64u);
    if (!r_samp.ok()) {
        return r_samp.status();
    }
    dev_sampling = r_samp.release();

    auto r_req = direct_alloc_1d<uint8_t>(
        arena, static_cast<std::size_t>(max_seqs) * sizeof(runtime::DeviceRequestDescriptor), 64u);
    if (!r_req.ok()) {
        return r_req.status();
    }
    dev_requests = r_req.release();

    auto r_ctx =
        direct_alloc_1d<uint8_t>(arena, sizeof(runtime::DeviceBatchContext), 64u);
    if (!r_ctx.ok()) {
        return r_ctx.status();
    }
    dev_batch_ctx = r_ctx.release();

    return Status::make_ok();
}

Status DirectSlotTable::prepare_batch(const engine::StepBatch& batch, state::PagedKVPool& kv_pool,
                                      hipStream_t stream) {
    if (batch.num_seqs == 0u || batch.total_tokens == 0u) {
        return Status::invalid_argument("direct_ops: empty batch", __FILE__, __LINE__);
    }
    if (batch.num_seqs > max_seqs || batch.total_tokens > max_batch_tokens) {
        return Status::invalid_argument("direct_ops: batch exceeds capacity", __FILE__, __LINE__);
    }
    if (batch.slot_ids == nullptr || batch.token_ids == nullptr || batch.positions == nullptr ||
        batch.seq_offsets == nullptr) {
        return Status::invalid_argument("direct_ops: null batch pointers", __FILE__, __LINE__);
    }
    if (batch.seq_offsets[0] != 0u || batch.seq_offsets[batch.num_seqs] != batch.total_tokens) {
        return Status::invalid_argument("direct_ops: invalid seq_offsets", __FILE__, __LINE__);
    }

    last_max_request_rows = 0u;
    for (uint32_t s = 0u; s < batch.num_seqs; ++s) {
        const uint32_t slot = batch.slot_ids[s];
        if (slot >= max_seqs) {
            return Status::invalid_argument("direct_ops: slot_id out of range", __FILE__,
                                            __LINE__);
        }
        const uint32_t begin = batch.seq_offsets[s];
        const uint32_t end = batch.seq_offsets[s + 1u];
        if (end <= begin || end > batch.total_tokens) {
            return Status::invalid_argument("direct_ops: invalid sequence row span", __FILE__,
                                            __LINE__);
        }
        uint32_t max_pos = 0u;
        for (uint32_t r = begin; r < end; ++r) {
            host_row_slots[r] = slot;
            host_row_positions[r] = batch.positions[r];
            host_token_ids[r] = batch.token_ids[r];
            if (batch.positions[r] > max_pos) {
                max_pos = batch.positions[r];
            }
        }
        if (max_pos >= max_seq_len) {
            return Status::invalid_argument("direct_ops: position exceeds max_seq_len", __FILE__,
                                            __LINE__);
        }
        const uint32_t needed_pages = (max_pos + page_tokens) / page_tokens;
        auto& pages = slot_pages[slot];
        while (pages.size() < needed_pages) {
            auto alloc = kv_pool.allocate();
            if (!alloc.ok()) {
                return alloc.status();
            }
            const state::PageId pid = alloc.value();
            const std::size_t idx =
                static_cast<std::size_t>(slot) * block_table_stride + pages.size();
            pages.push_back(pid);
            host_block_tables[idx] = pid;
        }
        host_output_rows[s] = end - 1u;

        runtime::DeviceSamplingParams sp{};
        sp.mode = static_cast<uint8_t>(scheduling::SamplingMode::Greedy);
        if (batch.sampling != nullptr && batch.sampling->per_seq_configs != nullptr &&
            s < batch.sampling->num_seqs) {
            const auto& sc = batch.sampling->per_seq_configs[s];
            sp.temperature = sc.temperature;
            sp.top_p = sc.top_p;
            sp.min_p = sc.min_p;
            sp.top_k = sc.top_k;
            sp.seed = (batch.sampling->per_seq_rng_seeds != nullptr)
                          ? batch.sampling->per_seq_rng_seeds[s]
                          : sc.seed;
            sp.mode = sc.temperature > 0.0f
                          ? static_cast<uint8_t>(scheduling::SamplingMode::Stochastic)
                          : static_cast<uint8_t>(scheduling::SamplingMode::Greedy);
        }
        host_draw_indices[s] = max_pos;
        host_sampling[s] = sp;

        const uint32_t row_count = end - begin;
        if (row_count > last_max_request_rows) {
            last_max_request_rows = row_count;
        }
        runtime::DeviceRequestDescriptor rd{};
        rd.request_handle.slot = slot;
        rd.request_handle.generation = 1u;
        rd.row_begin = begin;
        rd.row_count = row_count;
        rd.prefix_length = batch.positions[begin];
        rd.sequence_length = max_pos + 1u;
        rd.output_index = s;
        rd.execution_class = batch.is_decode_only ? runtime::ExecutionClass::DECODE
                                                  : runtime::ExecutionClass::PREFILL;
        rd.compute_logits = 1u;
        rd.output_count = 1u;
        rd.sampling = sp;
        host_requests[s] = rd;
    }

    host_batch_ctx = runtime::DeviceBatchContext{};
    host_batch_ctx.actual_rows = batch.total_tokens;
    host_batch_ctx.num_requests = batch.num_seqs;
    host_batch_ctx.num_outputs = batch.num_seqs;
    host_batch_ctx.num_decode_requests = batch.is_decode_only ? batch.num_seqs : 0u;
    host_batch_ctx.num_prefill_requests = batch.is_decode_only ? 0u : batch.num_seqs;
    host_batch_ctx.token_ids = dev_token_ids.data<int32_t>();
    host_batch_ctx.requests =
        reinterpret_cast<const runtime::DeviceRequestDescriptor*>(dev_requests.data<uint8_t>());
    host_batch_ctx.row_sequence_slots = dev_row_slots.data<uint32_t>();
    host_batch_ctx.row_positions = dev_row_positions.data<uint32_t>();
    host_batch_ctx.output_rows = dev_output_rows.data<uint32_t>();
    host_batch_ctx.output_sampling_params =
        reinterpret_cast<runtime::DeviceSamplingParams*>(dev_sampling.data<uint8_t>());

    Status st = hip_status(
        hipMemcpyAsync(dev_block_tables.data<uint32_t>(), host_block_tables.data(),
                       host_block_tables.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream),
        "direct_ops: copy block_tables", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_status(
        hipMemcpyAsync(dev_row_slots.data<uint32_t>(), host_row_slots.data(),
                       static_cast<std::size_t>(batch.total_tokens) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream),
        "direct_ops: copy row_slots", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_status(
        hipMemcpyAsync(dev_row_positions.data<uint32_t>(), host_row_positions.data(),
                       static_cast<std::size_t>(batch.total_tokens) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream),
        "direct_ops: copy row_positions", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_status(
        hipMemcpyAsync(dev_token_ids.data<int32_t>(), host_token_ids.data(),
                       static_cast<std::size_t>(batch.total_tokens) * sizeof(int32_t),
                       hipMemcpyHostToDevice, stream),
        "direct_ops: copy token_ids", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_status(
        hipMemcpyAsync(dev_output_rows.data<uint32_t>(), host_output_rows.data(),
                       static_cast<std::size_t>(batch.num_seqs) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream),
        "direct_ops: copy output_rows", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_status(
        hipMemcpyAsync(dev_sampling.data<uint8_t>(), host_sampling.data(),
                       static_cast<std::size_t>(batch.num_seqs) *
                           sizeof(runtime::DeviceSamplingParams),
                       hipMemcpyHostToDevice, stream),
        "direct_ops: copy sampling", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_status(
        hipMemcpyAsync(dev_requests.data<uint8_t>(), host_requests.data(),
                       static_cast<std::size_t>(batch.num_seqs) *
                           sizeof(runtime::DeviceRequestDescriptor),
                       hipMemcpyHostToDevice, stream),
        "direct_ops: copy requests", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    return hip_status(
        hipMemcpyAsync(dev_batch_ctx.data<uint8_t>(), &host_batch_ctx, sizeof(host_batch_ctx),
                       hipMemcpyHostToDevice, stream),
        "direct_ops: copy batch_ctx", __FILE__, __LINE__);
}

Status DirectSlotTable::commit_or_rollback(const engine::CommitPlan& plan,
                                           state::PagedKVPool& kv_pool) {
    if (plan.num_seqs == 0u) {
        return Status::make_ok();
    }
    if (plan.slot_ids == nullptr || plan.new_seq_lengths == nullptr) {
        return Status::invalid_argument("direct_ops: null commit plan pointers", __FILE__,
                                        __LINE__);
    }
    for (uint32_t i = 0u; i < plan.num_seqs; ++i) {
        const uint32_t slot = plan.slot_ids[i];
        if (slot >= max_seqs) {
            return Status::invalid_argument("direct_ops: commit slot_id out of range", __FILE__,
                                            __LINE__);
        }
        const uint32_t new_len = plan.new_seq_lengths[i];
        const uint32_t keep_pages =
            new_len == 0u ? 0u : (new_len + page_tokens - 1u) / page_tokens;
        auto& pages = slot_pages[slot];
        while (pages.size() > keep_pages) {
            const state::PageId pid = pages.back();
            pages.pop_back();
            host_block_tables[static_cast<std::size_t>(slot) * block_table_stride + pages.size()] =
                state::kInvalidPageId;
            Status st = kv_pool.release(pid);
            if (!st.ok()) {
                return st;
            }
        }
    }
    return Status::make_ok();
}

void DirectSlotTable::release_all(state::PagedKVPool& kv_pool) noexcept {
    for (uint32_t s = 0u; s < slot_pages.size(); ++s) {
        for (state::PageId pid : slot_pages[s]) {
            (void)kv_pool.release(pid);
        }
        slot_pages[s].clear();
    }
    std::fill(host_block_tables.begin(), host_block_tables.end(), state::kInvalidPageId);
}

void DirectSlotTable::reset() noexcept {
    slot_pages.clear();
    host_block_tables.clear();
    host_row_slots.clear();
    host_row_positions.clear();
    host_token_ids.clear();
    host_output_rows.clear();
    host_draw_indices.clear();
    host_sampling.clear();
    host_requests.clear();
    last_max_request_rows = 0u;
    dev_block_tables = {};
    dev_row_slots = {};
    dev_row_positions = {};
    dev_token_ids = {};
    dev_output_rows = {};
    dev_sampling = {};
    dev_requests = {};
    dev_batch_ctx = {};
    max_seqs = 0u;
    max_seq_len = 0u;
    max_batch_tokens = 0u;
    block_table_stride = 0u;
}

state::SequenceBlockTableDeviceView DirectSlotTable::block_table_view() const noexcept {
    state::SequenceBlockTableDeviceView v{};
    v.block_tables = dev_block_tables.data<uint32_t>();
    v.block_table_stride = block_table_stride;
    v.max_sequences = max_seqs;
    return v;
}

const runtime::DeviceBatchContext* DirectSlotTable::device_batch_ctx() const noexcept {
    return reinterpret_cast<const runtime::DeviceBatchContext*>(dev_batch_ctx.data());
}

Status direct_init_rope_table_default(double* inv_freq_device, uint32_t head_dim, double theta,
                                      bool f32_freq, hipStream_t stream) {
    const uint32_t half = head_dim / 2u;
    if (f32_freq) {
        return hip_status(
            kernel::launch_rope_inv_freq_f32_init(inv_freq_device, half,
                                                  static_cast<float>(theta), 1.0f, 0u, 32.0f,
                                                  1.0f, false, stream),
            "direct_ops: rope_inv_freq_f32_init", __FILE__, __LINE__);
    }
    return hip_status(
        kernel::launch_rope_inv_freq_init(inv_freq_device, half, static_cast<float>(theta),
                                          stream),
        "direct_ops: rope_inv_freq_init", __FILE__, __LINE__);
}

Status direct_init_rope_table_yarn(double* inv_freq_device, uint32_t head_dim, double theta,
                                   double factor, uint32_t original_max_pos, double beta_fast,
                                   double beta_slow, bool truncate, bool f32_freq,
                                   hipStream_t stream) {
    const uint32_t half = head_dim / 2u;
    if (f32_freq) {
        return hip_status(
            kernel::launch_rope_inv_freq_f32_init(
                inv_freq_device, half, static_cast<float>(theta), static_cast<float>(factor),
                original_max_pos, static_cast<float>(beta_fast), static_cast<float>(beta_slow),
                factor > 1.0, stream),
            "direct_ops: rope_inv_freq_f32_yarn_init", __FILE__, __LINE__);
    }
    return hip_status(
        kernel::launch_rope_inv_freq_yarn_init(
            inv_freq_device, half, static_cast<float>(theta), static_cast<float>(factor),
            original_max_pos, static_cast<float>(beta_fast), static_cast<float>(beta_slow),
            truncate, stream),
        "direct_ops: rope_inv_freq_yarn_init", __FILE__, __LINE__);
}

Status direct_embedding(const weights::MatrixWeight& embed, const int32_t* token_ids,
                        bf16_t* output, uint32_t rows, uint32_t hidden_size,
                        uint32_t output_row_stride, uint32_t* error_word, hipStream_t stream) {
    if (embed.encoding == weights::MatrixEncoding::Int8W32) {
        const int8_t* codes = static_cast<const int8_t*>(
            embed.host_resident ? embed.host_codes : embed.codes.data());
        const fp16_t* scales = static_cast<const fp16_t*>(
            embed.host_resident ? embed.host_scales : embed.scales.data());
        return hip_status(
            kernel::launch_embedding_int8_w32(codes, scales, token_ids, output, rows, embed.rows,
                                              hidden_size, output_row_stride, error_word, stream),
            "direct_ops: embedding_int8_w32", __FILE__, __LINE__);
    }
    if (embed.encoding == weights::MatrixEncoding::Bf16) {
        const bf16_t* table = static_cast<const bf16_t*>(weights::matrix_payload(embed));
        return hip_status(
            kernel::launch_embedding_bf16(table, token_ids, output, rows, embed.rows, hidden_size,
                                          output_row_stride, error_word, stream),
            "direct_ops: embedding_bf16", __FILE__, __LINE__);
    }
    return Status::unsupported("direct_ops: unsupported embedding encoding", __FILE__, __LINE__);
}

Status direct_linear(const weights::MatrixWeight& w, const bf16_t* input, void* output,
                     bool output_f32, uint32_t rows, uint32_t input_row_stride,
                     uint32_t output_row_stride, DirectLinearWorkspace& ws, hipStream_t stream) {
    const uint32_t n = w.rows;
    const uint32_t k = w.cols;
    const uint32_t k_padded = w.k_padded != 0u ? w.k_padded : k;

    switch (w.encoding) {
        case weights::MatrixEncoding::Bf16: {
            const bf16_t* weight_ptr = static_cast<const bf16_t*>(weights::matrix_payload(w));
            const bool w_aligned = (reinterpret_cast<uintptr_t>(weight_ptr) & 15u) == 0u;
            const bool i_aligned = (reinterpret_cast<uintptr_t>(input) & 15u) == 0u;
            const auto cfg =
                choose_bf16_config(rows, n, k, input_row_stride, w_aligned, i_aligned);
            const auto out_dt =
                output_f32 ? kernel::Bf16GemmOutputDType::F32 : kernel::Bf16GemmOutputDType::BF16;
            return hip_status(
                kernel::launch_gemm_bf16(cfg, weight_ptr, input, output, out_dt, rows, n, k,
                                         input_row_stride, output_row_stride, stream),
                "direct_ops: gemm_bf16", __FILE__, __LINE__);
        }
        case weights::MatrixEncoding::Fp8Finegrained: {
            const uint32_t code_stride = k_padded;
            const uint32_t scale_stride = (k_padded / 128u) * static_cast<uint32_t>(sizeof(float));
            Status st = hip_status(
                kernel::launch_activation_quantize_fp8_finegrained(
                    input, ws.act_codes.data<uint8_t>(), ws.act_scales.data<float>(), rows, k,
                    k_padded, input_row_stride, code_stride, scale_stride, stream),
                "direct_ops: quantize_fp8_finegrained", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }
            const auto cfg = choose_fp8_config(rows, n, k_padded);
            const auto out_dt = output_f32 ? kernel::Fp8FinegrainedGemmOutputDType::F32
                                           : kernel::Fp8FinegrainedGemmOutputDType::BF16;
            return hip_status(
                kernel::launch_gemm_fp8_finegrained_w8a8_wmma_auto(
                    cfg, w.codes.data<uint8_t>(), w.scales.data<float>(),
                    reinterpret_cast<const int8_t*>(ws.act_codes.data<uint8_t>()),
                    ws.act_scales.data<float>(), output, out_dt, rows, n, k_padded,
                    w.scale_row_stride_bytes, code_stride, scale_stride, output_row_stride, stream,
                    w.weight_scale_group != 0u ? w.weight_scale_group : 128u),
                "direct_ops: gemm_fp8_finegrained", __FILE__, __LINE__);
        }
        case weights::MatrixEncoding::Fp8PerChannel: {
            const uint32_t padded_rows = align_up(rows, 16u);
            const uint32_t code_stride = k_padded;
            const uint32_t scale_stride = static_cast<uint32_t>(sizeof(float));
            Status st = hip_status(
                kernel::launch_activation_quantize_fp8_pertoken(
                    input, ws.act_codes.data<uint8_t>(), ws.act_scales.data<float>(), rows,
                    padded_rows, ws.max_rows, k, input_row_stride, code_stride, scale_stride,
                    stream),
                "direct_ops: quantize_fp8_pertoken", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }
            const auto out_dt = output_f32 ? kernel::Fp8PertokenGemmOutputDType::F32
                                           : kernel::Fp8PertokenGemmOutputDType::BF16;
            return hip_status(
                kernel::launch_gemm_fp8_ptpc(
                    w.codes.data<uint8_t>(), w.scales.data<float>(), ws.act_codes.data<uint8_t>(),
                    ws.act_scales.data<float>(), output, out_dt, rows, n, k_padded, code_stride,
                    scale_stride, output_row_stride, stream),
                "direct_ops: gemm_fp8_ptpc", __FILE__, __LINE__);
        }
        case weights::MatrixEncoding::Mxfp4: {
            const uint32_t code_stride = k_padded;
            const uint32_t scale_stride = (k_padded / 128u) * static_cast<uint32_t>(sizeof(float));
            Status st = hip_status(
                kernel::launch_activation_quantize_mxfp4_rowref(
                    input, ws.act_codes.data<uint8_t>(), ws.act_scales.data<float>(), rows, k,
                    k_padded, input_row_stride, code_stride, scale_stride, nullptr, stream),
                "direct_ops: quantize_mxfp4", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }
            const auto cfg = choose_mxfp4_config(rows, n, k_padded);
            const auto out_dt = output_f32 ? kernel::Mxfp4GemmOutputDType::F32
                                           : kernel::Mxfp4GemmOutputDType::BF16;
            const uint8_t* row_ref =
                (kernel::mxfp4_gemm_folds_row_ref(cfg.id) && w.row_ref.ndim() > 0u)
                    ? w.row_ref.data<uint8_t>()
                    : nullptr;
            return hip_status(
                kernel::launch_gemm_mxfp4_w4a8_auto(
                    cfg, w.codes.data<uint8_t>(), w.scales.data<uint8_t>(), row_ref,
                    reinterpret_cast<const int8_t*>(ws.act_codes.data<uint8_t>()),
                    ws.act_scales.data<float>(), output, out_dt, rows, n, k_padded,
                    w.scale_row_stride_bytes, code_stride, scale_stride, output_row_stride,
                    stream),
                "direct_ops: gemm_mxfp4", __FILE__, __LINE__);
        }
        case weights::MatrixEncoding::Exl3: {
            const uint32_t code_stride = k_padded;
            const uint32_t scale_stride = (k_padded / 128u) * static_cast<uint32_t>(sizeof(float));
            Status st = hip_status(
                kernel::launch_exl3_mul24_rotate_quantize(
                    input, input_row_stride, w.exl3_suh.data<uint16_t>(),
                    reinterpret_cast<int8_t*>(ws.act_codes.data<uint8_t>()),
                    ws.act_scales.data<float>(), rows, k_padded, code_stride, scale_stride,
                    stream),
                "direct_ops: exl3_rotate_quantize", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }
            const uint32_t scratch_rows = static_cast<uint32_t>(
                std::min<uint64_t>(
                    ws.exl3_accum.allocation_bytes() / (static_cast<uint64_t>(n) * 4ull),
                    UINT32_MAX));
            const uint32_t splits =
                kernel::exl3_mul24_gemm_splits(rows, n, k_padded, scratch_rows, w.exl3_ka);
            const auto* rate_blocks =
                w.exl3_rate_blocks.ndim() > 0u
                    ? reinterpret_cast<const quantization::exl3::RateBlock*>(
                          w.exl3_rate_blocks.data())
                    : nullptr;
            st = hip_status(
                kernel::launch_exl3_mul24_gemm(
                    reinterpret_cast<const int8_t*>(ws.act_codes.data<uint8_t>()),
                    ws.act_scales.data<float>(), code_stride, scale_stride,
                    w.codes.data<uint16_t>(), w.exl3_ka,
                    reinterpret_cast<float*>(ws.exl3_accum.data<uint8_t>()), rows, n, k_padded,
                    splits, stream, nullptr, w.exl3_half, rate_blocks),
                "direct_ops: exl3_gemm", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }
            const auto out_dt =
                output_f32 ? kernel::Exl3OutputDType::F32 : kernel::Exl3OutputDType::BF16;
            return hip_status(
                kernel::launch_exl3_mul24_rotate_out(
                    reinterpret_cast<const float*>(ws.exl3_accum.data<uint8_t>()),
                    w.exl3_svh.data<uint16_t>(), output, out_dt, rows, n, output_row_stride,
                    splits, stream),
                "direct_ops: exl3_rotate_out", __FILE__, __LINE__);
        }
        case weights::MatrixEncoding::Int8W32: {
            if (output_f32 && rows <= 16u) {
                return hip_status(
                    kernel::launch_lm_head_int8_w32(
                        input, input_row_stride, w.codes.data<uint8_t>(), w.scales.data<fp16_t>(),
                        static_cast<float*>(output), output_row_stride, rows, n, k, stream),
                    "direct_ops: lm_head_int8_w32", __FILE__, __LINE__);
            }
            const auto out_dt = output_f32 ? kernel::Int8W32GemmOutputDType::F32
                                           : kernel::Int8W32GemmOutputDType::BF16;
            return hip_status(
                kernel::launch_linear_int8_w32(input, input_row_stride, w.codes.data<uint8_t>(),
                                               w.scales.data<fp16_t>(), output, output_row_stride,
                                               out_dt, rows, n, k, stream, w.prefill_w8a8),
                "direct_ops: linear_int8_w32", __FILE__, __LINE__);
        }
        case weights::MatrixEncoding::Srd: {
            const bool need_tmp = w.srd_had_n > 16u || w.srd_trellis_version == 3u;
            const uint64_t max_rows_xrot = ws.act_codes.allocation_bytes() / k_padded;
            const uint64_t max_rows_scale = ws.act_scales.allocation_bytes() / sizeof(float);
            uint64_t chunk64 = std::min<uint64_t>(rows, std::min(max_rows_xrot, max_rows_scale));
            if (need_tmp) {
                const uint64_t max_rows_tmp =
                    ws.exl3_accum.allocation_bytes() / (static_cast<uint64_t>(n) * sizeof(float));
                chunk64 = std::min(chunk64, max_rows_tmp);
            }
            if (chunk64 == 0u) {
                return Status::insufficient_memory(
                    "direct_ops: srd workspace smaller than one row", __FILE__, __LINE__);
            }
            const uint32_t chunk = static_cast<uint32_t>(chunk64);
            const uint64_t out_elem_bytes = output_f32 ? sizeof(float) : sizeof(bf16_t);
            for (uint32_t r0 = 0u; r0 < rows; r0 += chunk) {
                const uint32_t cur = std::min(chunk, rows - r0);
                kernel::SrdLinearParams params{};
                params.input = input + static_cast<uint64_t>(r0) * input_row_stride;
                params.codes = w.codes.ndim() != 0 ? w.codes.data<void>() : nullptr;
                params.dense_codes =
                    w.srd_dense_codes.ndim() != 0 ? w.srd_dense_codes.data<void>() : nullptr;
                params.scales = w.scales.ndim() != 0 ? w.scales.data<uint16_t>() : nullptr;
                params.su = w.srd_su.ndim() != 0 ? w.srd_su.data<uint16_t>() : nullptr;
                params.sv = w.srd_sv.ndim() != 0 ? w.srd_sv.data<uint16_t>() : nullptr;
                params.act_mu = w.srd_act_mu.ndim() != 0 ? w.srd_act_mu.data<float>() : nullptr;
                params.mean_bias = w.srd_mean_bias.ndim() != 0 ? w.srd_mean_bias.data<float>() : nullptr;
                params.row_perm =
                    w.srd_row_perm.ndim() != 0 ? w.srd_row_perm.data<int32_t>() : nullptr;
                params.tp_biased =
                    w.srd_tp_biased.ndim() != 0 ? w.srd_tp_biased.data<int32_t>() : nullptr;
                params.output = static_cast<uint8_t*>(output) +
                                static_cast<uint64_t>(r0) * output_row_stride * out_elem_bytes;
                params.x_q_scratch = reinterpret_cast<int8_t*>(ws.act_codes.data<uint8_t>());
                params.scale_a_scratch = ws.act_scales.data<float>();
                params.tmp_accum_scratch =
                    need_tmp ? reinterpret_cast<float*>(ws.exl3_accum.data<uint8_t>()) : nullptr;
                params.gemmd_ctl_scratch =
                    need_tmp ? nullptr : reinterpret_cast<uint32_t*>(ws.exl3_accum.data<uint8_t>());
                params.gemmd_ctl_scratch_bytes = need_tmp ? 0u : ws.exl3_accum.allocation_bytes();
                params.rows = cur;
                params.out_features = n;
                params.in_features = k_padded;
                params.dense_rows = w.srd_dense_rows;
                params.had_k = w.srd_had_k;
                params.had_n = w.srd_had_n;
                params.dmode = w.srd_dmode;
                params.trellis_version = w.srd_trellis_version;
                params.trellis_base_bits = w.srd_base_bits;
                params.trellis_mid_rows = w.srd_mid_rows;
                params.trellis_base_rows = w.srd_base_rows;
                params.two_pass_h128 = w.srd_two_pass_h128;
                params.input_row_stride = input_row_stride;
                params.output_row_stride = output_row_stride;
                params.output_dtype =
                    output_f32 ? kernel::SrdOutputDType::F32 : kernel::SrdOutputDType::BF16;
                Status st = hip_status(kernel::launch_linear_srd(params, stream),
                                       "direct_ops: linear_srd", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }
            return Status::make_ok();
        }
    }
    return Status::unsupported("direct_ops: unsupported linear encoding", __FILE__, __LINE__);
}

Status direct_kv_append(const state::PagedKVPool& kv_pool, uint32_t layer, const bf16_t* k,
                        uint32_t k_stride, const bf16_t* v, uint32_t v_stride,
                        const DirectSlotTable& slots, uint32_t rows, hipStream_t stream) {
    kernel::KvAppendCommonArgs common{};
    common.k_input = k;
    common.v_input = v;
    common.k_row_stride = k_stride;
    common.v_row_stride = v_stride;
    common.row_sequence_slots = slots.dev_row_slots.data<uint32_t>();
    common.row_positions = slots.dev_row_positions.data<uint32_t>();
    common.block_tables = slots.dev_block_tables.data<uint32_t>();
    common.block_table_stride = slots.block_table_stride;
    common.max_sequences = slots.max_seqs;
    common.rows = rows;
    common.layer = layer;
    common.page_tokens = kv_pool.page_tokens();
    common.num_pages = kv_pool.num_pages();
    common.num_attention_layers = kv_pool.num_attention_layers();
    common.kv_heads = kv_pool.kv_heads();
    common.head_dim = kv_pool.head_dim();
    common.elems_per_token = kv_pool.kv_heads() * kv_pool.head_dim();
    common.elems_per_page = common.page_tokens * common.elems_per_token;
    common.elems_per_layer = common.num_pages * common.elems_per_page;

    if (kv_pool.dtype() == kernel::KVCacheDType::BF16) {
        return hip_status(
            kernel::launch_kv_append_bf16(common, kv_pool.k_pool().data<bf16_t>(),
                                          kv_pool.v_pool().data<bf16_t>(), stream),
            "direct_ops: kv_append_bf16", __FILE__, __LINE__);
    }
    if (kv_pool.dtype() == kernel::KVCacheDType::FP8_E4M3) {
        return hip_status(
            kernel::launch_kv_append_fp8_e4m3(
                common, kv_pool.k_pool().data<kernel::fp8e4m3_storage_t>(),
                kv_pool.v_pool().data<kernel::fp8e4m3_storage_t>(),
                kv_pool.k_scale_pool().data<float>(), kv_pool.v_scale_pool().data<float>(),
                stream),
            "direct_ops: kv_append_fp8", __FILE__, __LINE__);
    }
    return Status::unsupported("direct_ops: unsupported KV dtype for append", __FILE__, __LINE__);
}

Status direct_paged_attention(const state::PagedKVPool& kv_pool, uint32_t layer, const bf16_t* q,
                              uint32_t q_stride, void* output, uint32_t out_stride,
                              bool output_f32, uint32_t q_heads, float scale,
                              uint32_t sliding_window, const DirectSlotTable& slots,
                              uint32_t rows, bool is_decode_only, DirectLinearWorkspace& ws,
                              hipStream_t stream,
                              const uint8_t* block_mask, uint32_t mask_stride,
                              uint32_t mask_blocks, uint32_t mask_block_shift) {
    kernel::PagedAttentionCommonArgs common{};
    common.q = q;
    common.output = output;
    common.output_dtype = output_f32 ? kernel::PagedAttentionOutputDType::F32
                                     : kernel::PagedAttentionOutputDType::BF16;
    common.q_row_stride = q_stride;
    common.output_row_stride = out_stride;
    common.row_sequence_slots = slots.dev_row_slots.data<uint32_t>();
    common.row_positions = slots.dev_row_positions.data<uint32_t>();
    common.block_tables = slots.dev_block_tables.data<uint32_t>();
    common.block_table_stride = slots.block_table_stride;
    common.max_sequences = slots.max_seqs;
    common.rows = rows;
    common.layer = layer;
    common.page_tokens = kv_pool.page_tokens();
    common.num_pages = kv_pool.num_pages();
    common.num_attention_layers = kv_pool.num_attention_layers();
    common.q_heads = q_heads;
    common.kv_heads = kv_pool.kv_heads();
    common.head_dim = kv_pool.head_dim();
    common.elems_per_token = kv_pool.kv_heads() * kv_pool.head_dim();
    common.elems_per_page = common.page_tokens * common.elems_per_token;
    common.elems_per_layer = common.num_pages * common.elems_per_page;
    common.scale = scale;
    common.block_mask = block_mask;
    common.mask_stride = mask_stride;
    common.mask_blocks = mask_blocks;
    common.mask_block_shift = mask_block_shift;
    common.sliding_window = sliding_window;

    const bool has_mask = block_mask != nullptr;
    const bool can_tiled_prefill =
        !is_decode_only && !has_mask && sliding_window == 0u && rows >= 64u &&
        (common.head_dim == 128u || common.head_dim == 256u);

    if (kv_pool.dtype() == kernel::KVCacheDType::BF16) {
        const bf16_t* k_pool = kv_pool.k_pool().data<bf16_t>();
        const bf16_t* v_pool = kv_pool.v_pool().data<bf16_t>();
        if (can_tiled_prefill) {
            return hip_status(
                kernel::launch_attention_paged_prefill_bf16(common, k_pool, v_pool, stream),
                "direct_ops: attention_paged_prefill_bf16", __FILE__, __LINE__);
        }
        if (is_decode_only && !has_mask && sliding_window == 0u && rows <= 4u &&
            kernel::paged_attention_bf16_split_supports(q_heads / common.kv_heads,
                                                        common.head_dim)) {
            constexpr uint32_t kSplits = 4u;
            const std::size_t need_bytes =
                static_cast<std::size_t>(rows) * q_heads * kSplits * (common.head_dim + 2u) *
                sizeof(float);
            if (ws.attn_partials.allocation_bytes() >= need_bytes) {
                float* partials = reinterpret_cast<float*>(ws.attn_partials.data<uint8_t>());
                Status st = hip_status(
                    kernel::launch_attention_paged_bf16_split(common, k_pool, v_pool, partials,
                                                              kSplits, stream),
                    "direct_ops: attention_paged_bf16_split", __FILE__, __LINE__);
                if (!st.ok()) {
                    return st;
                }
                return hip_status(
                    kernel::launch_attention_paged_bf16_split_reduce(common, partials, kSplits,
                                                                     stream),
                    "direct_ops: attention_paged_bf16_split_reduce", __FILE__, __LINE__);
            }
        }
        return hip_status(kernel::launch_attention_paged_bf16(common, k_pool, v_pool, stream),
                          "direct_ops: attention_paged_bf16", __FILE__, __LINE__);
    }
    if (kv_pool.dtype() == kernel::KVCacheDType::FP8_E4M3) {
        const auto* k_pool = kv_pool.k_pool().data<kernel::fp8e4m3_storage_t>();
        const auto* v_pool = kv_pool.v_pool().data<kernel::fp8e4m3_storage_t>();
        const float* k_scale = kv_pool.k_scale_pool().data<float>();
        const float* v_scale = kv_pool.v_scale_pool().data<float>();
        if (can_tiled_prefill) {
            return hip_status(
                kernel::launch_attention_paged_prefill_fp8_e4m3(common, k_pool, v_pool, k_scale,
                                                                v_scale, stream),
                "direct_ops: attention_paged_prefill_fp8", __FILE__, __LINE__);
        }
        return hip_status(
            kernel::launch_attention_paged_fp8_e4m3(common, k_pool, v_pool, k_scale, v_scale,
                                                    stream),
            "direct_ops: attention_paged_fp8", __FILE__, __LINE__);
    }
    return Status::unsupported("direct_ops: unsupported KV dtype for attention", __FILE__,
                               __LINE__);
}

Status direct_select_tokens(const float* logits_device, uint32_t num_outputs, uint32_t vocab_size,
                            uint32_t logits_row_stride, const engine::StepBatch& batch,
                            const DirectSlotTable& slots, DirectLinearWorkspace& ws,
                            engine::StepOutput& output, hipStream_t stream) {
    output.num_output_rows = num_outputs;
    output.already_sampled = false;
    if (output.logits_device != nullptr && output.logits_device != logits_device) {
        Status st = hip_status(
            hipMemcpyAsync(output.logits_device, logits_device,
                           static_cast<std::size_t>(num_outputs) * vocab_size * sizeof(float),
                           hipMemcpyDeviceToDevice, stream),
            "direct_ops: copy logits", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
    }
    if (output.sampled_tokens_host == nullptr) {
        return hip_status(hipStreamSynchronize(stream), "direct_ops: sync logits", __FILE__,
                          __LINE__);
    }

    bool all_greedy = true;
    if (batch.sampling != nullptr && batch.sampling->per_seq_configs != nullptr) {
        for (uint32_t i = 0u; i < num_outputs && i < batch.sampling->num_seqs; ++i) {
            if (batch.sampling->per_seq_configs[i].temperature > 0.0f) {
                all_greedy = false;
                break;
            }
        }
    }

    if (all_greedy) {
        kernel::ArgmaxF32Args args{};
        args.logits = logits_device;
        args.sampling =
            reinterpret_cast<const runtime::DeviceSamplingParams*>(slots.dev_sampling.data());
        args.sampled_tokens = ws.sampled_tokens.data<int32_t>();
        args.outputs = num_outputs;
        args.vocab_size = vocab_size;
        args.logits_row_stride = logits_row_stride;
        Status st = hip_status(kernel::launch_argmax_f32_single(args, stream),
                               "direct_ops: argmax", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        st = hip_status(
            hipMemcpyAsync(output.sampled_tokens_host, ws.sampled_tokens.data<int32_t>(),
                           static_cast<std::size_t>(num_outputs) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream),
            "direct_ops: copy sampled tokens", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        st = hip_status(hipStreamSynchronize(stream), "direct_ops: sync sampled tokens", __FILE__,
                        __LINE__);
        if (!st.ok()) {
            return st;
        }
        output.already_sampled = true;
        return Status::make_ok();
    }

    std::vector<float> host_logits(static_cast<std::size_t>(num_outputs) * logits_row_stride);
    Status st = hip_status(
        hipMemcpyAsync(host_logits.data(), logits_device,
                       host_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream),
        "direct_ops: copy logits for sampling", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_status(hipStreamSynchronize(stream), "direct_ops: sync logits for sampling",
                    __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    for (uint32_t i = 0u; i < num_outputs; ++i) {
        const auto& sc = (batch.sampling != nullptr && batch.sampling->per_seq_configs != nullptr &&
                          i < batch.sampling->num_seqs)
                             ? batch.sampling->per_seq_configs[i]
                             : scheduling::SamplingConfig{};
        const uint64_t seed =
            (batch.sampling != nullptr && batch.sampling->per_seq_rng_seeds != nullptr &&
             i < batch.sampling->num_seqs)
                ? batch.sampling->per_seq_rng_seeds[i]
                : sc.seed;
        const uint64_t draw_idx = slots.host_draw_indices[i];
        output.sampled_tokens_host[i] = select_token_host(
            host_logits.data() + static_cast<std::size_t>(i) * logits_row_stride, vocab_size, sc,
            seed, draw_idx);
    }
    output.already_sampled = true;
    return Status::make_ok();
}

kernel::KVCacheDType parse_kv_cache_dtype(const std::string& name) {
    if (name == "fp8" || name == "fp8_e4m3") {
        return kernel::KVCacheDType::FP8_E4M3;
    }
    return kernel::KVCacheDType::BF16;
}

Result<std::unique_ptr<state::PagedKVPool>> direct_create_kv_pool(
    gpu::GpuArena& arena, uint32_t num_pages, uint32_t page_tokens,
    uint32_t num_attention_layers, uint32_t kv_heads, uint32_t head_dim,
    kernel::KVCacheDType dtype) {
    auto res = state::PagedKVPool::create(arena, num_pages, page_tokens, num_attention_layers,
                                          kv_heads, head_dim, dtype);
    if (!res.ok()) {
        return res.status();
    }
    return std::make_unique<state::PagedKVPool>(res.release());
}

}
