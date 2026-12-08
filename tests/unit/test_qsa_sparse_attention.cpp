#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/attention/rotg4.h>
#include <shelf/kernels/fused/kv_append_rotg4.h>
#include <shelf/kernels/optimized/attention/qsa_sparse.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    } else {
        std::fprintf(stderr, "ok: %s\n", what);
    }
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16u;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

std::vector<shelf::bf16_t> random_bf16(std::size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<shelf::bf16_t> out(count);
    for (auto& value : out) value.data = shelf::f32_to_bf16_rne(dist(rng));
    return out;
}

constexpr std::uint32_t kKvHeads = 4u;
constexpr std::uint32_t kHeadDim = 256u;
constexpr std::uint32_t kPageTokens = 16u;
constexpr std::uint32_t kNumPages = 8u;
constexpr std::uint32_t kRatio = 4u;
constexpr std::uint32_t kMaskShift = 2u;
constexpr std::uint32_t kMaskBlocks = 32u;
constexpr std::uint32_t kMaskStride = kMaskBlocks / 8u;
constexpr std::uint32_t kRows = 4u;
constexpr std::uint32_t kMaxSequences = 2u;
constexpr std::uint32_t kBlockTableStride = 8u;
constexpr std::uint32_t kLayers = 2u;

const std::uint32_t kPositions[kRows] = {63u, 10u, 41u, 20u};
const std::uint32_t kSlots[kRows] = {0u, 1u, 0u, 7u};
const std::uint32_t kBlockTables[kMaxSequences * kBlockTableStride] = {
    0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
    7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u,
};

std::uint8_t mask_byte(std::uint32_t row, std::uint32_t block) {
    const std::uint32_t row_blocks[kRows][8] = {
        {0u, 1u, 5u, 8u, 15u, 0xFFu, 0xFFu, 0xFFu},
        {0u, 2u, 3u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu},
        {1u, 9u, 10u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu},
        {4u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu},
    };
    std::uint8_t bits = 0u;
    for (std::uint32_t i = 0; i < 8u; ++i) {
        const std::uint32_t b = row_blocks[row][i];
        if (b >= 32u || (b >> 3u) != block) continue;
        bits = static_cast<std::uint8_t>(bits | (1u << (b & 7u)));
    }
    return bits;
}

std::uint32_t mask_bit(const std::vector<std::uint8_t>& mask, std::uint32_t row,
                       std::uint32_t block) {
    const std::size_t byte = static_cast<std::size_t>(row) * kMaskStride + (block >> 3u);
    return (mask[byte] >> (block & 7u)) & 1u;
}

void build_dense_from_mask(const std::vector<std::uint8_t>& mask,
                           std::uint32_t rows, std::uint32_t mask_stride,
                           std::uint32_t mask_blocks, std::uint32_t dense_stride,
                           std::vector<std::int32_t>& dense_blocks,
                           std::vector<std::uint32_t>& dense_counts) {
    dense_blocks.assign(static_cast<std::size_t>(rows) * dense_stride, -1);
    dense_counts.assign(rows, 0u);
    for (std::uint32_t row = 0u; row < rows; ++row) {
        std::uint32_t cnt = 0u;
        for (std::uint32_t b = 0u; b < mask_blocks; ++b) {
            const std::size_t byte = static_cast<std::size_t>(row) * mask_stride + (b >> 3u);
            if (((mask[byte] >> (b & 7u)) & 1u) != 0u && cnt < dense_stride) {
                dense_blocks[static_cast<std::size_t>(row) * dense_stride + cnt++] =
                    static_cast<std::int32_t>(b);
            }
        }
        dense_counts[row] = cnt;
    }
}

std::vector<float> reference_attention(const std::vector<shelf::bf16_t>& q,
                                       const std::vector<shelf::bf16_t>& k_pool,
                                       const std::vector<shelf::bf16_t>& v_pool,
                                       const std::vector<std::uint8_t>& mask,
                                       std::uint32_t q_heads) {
    const std::uint32_t elems_per_token = kKvHeads * kHeadDim;
    const std::uint32_t elems_per_page = kPageTokens * elems_per_token;
    const std::uint32_t elems_per_layer = kNumPages * elems_per_page;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    std::vector<float> out(static_cast<std::size_t>(kRows) * q_heads * kHeadDim, 0.0f);

    for (std::uint32_t row = 0; row < kRows; ++row) {
        if (kSlots[row] >= kMaxSequences) continue;
        std::vector<std::uint32_t> keys;
        for (std::uint32_t t = 0; t <= kPositions[row]; ++t) {
            if (mask_bit(mask, row, t >> kMaskShift)) keys.push_back(t);
        }
        for (std::uint32_t head = 0; head < q_heads; ++head) {
            const std::uint32_t kv_head = head / (q_heads / kKvHeads);
            std::vector<float> scores(keys.size());
            float max_score = -INFINITY;
            for (std::size_t i = 0; i < keys.size(); ++i) {
                const std::uint32_t token = keys[i];
                const std::uint32_t phys =
                    kBlockTables[kSlots[row] * kBlockTableStride + token / kPageTokens];
                const std::uint64_t base =
                    static_cast<std::uint64_t>(kLayers - 1u) * elems_per_layer +
                    static_cast<std::uint64_t>(phys) * elems_per_page +
                    static_cast<std::uint64_t>(token % kPageTokens) * elems_per_token +
                    static_cast<std::uint64_t>(kv_head) * kHeadDim;
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                    dot += bf16_to_float(q[(static_cast<std::size_t>(row) * q_heads + head) *
                                               kHeadDim + d].data) *
                           bf16_to_float(k_pool[base + d].data);
                }
                scores[i] = dot * scale;
                max_score = std::fmax(max_score, scores[i]);
            }
            float sum = 0.0f;
            for (std::size_t i = 0; i < keys.size(); ++i)
                sum += std::exp(scores[i] - max_score);
            for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                float acc = 0.0f;
                for (std::size_t i = 0; i < keys.size(); ++i) {
                    const std::uint32_t token = keys[i];
                    const std::uint32_t phys =
                        kBlockTables[kSlots[row] * kBlockTableStride + token / kPageTokens];
                    const std::uint64_t base =
                        static_cast<std::uint64_t>(kLayers - 1u) * elems_per_layer +
                        static_cast<std::uint64_t>(phys) * elems_per_page +
                        static_cast<std::uint64_t>(token % kPageTokens) * elems_per_token +
                        static_cast<std::uint64_t>(kv_head) * kHeadDim;
                    acc += std::exp(scores[i] - max_score) * bf16_to_float(v_pool[base + d].data);
                }
                out[(static_cast<std::size_t>(row) * q_heads + head) * kHeadDim + d] =
                    sum > 0.0f ? acc / sum : 0.0f;
            }
        }
    }
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        if (!std::isfinite(diff)) return INFINITY;
        worst = std::max(worst, diff);
    }
    return worst;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace

void run(std::uint32_t q_heads) {
    const std::uint32_t elems_per_token = kKvHeads * kHeadDim;
    const std::uint32_t elems_per_page = kPageTokens * elems_per_token;
    const std::uint32_t elems_per_layer = kNumPages * elems_per_page;

    std::mt19937 rng(20261116u);
    const std::vector<shelf::bf16_t> q = random_bf16(
        static_cast<std::size_t>(kRows) * q_heads * kHeadDim, rng);
    const std::vector<shelf::bf16_t> k_pool =
        random_bf16(static_cast<std::size_t>(kLayers) * elems_per_layer, rng);
    const std::vector<shelf::bf16_t> v_pool =
        random_bf16(static_cast<std::size_t>(kLayers) * elems_per_layer, rng);

    std::vector<std::uint8_t> mask(static_cast<std::size_t>(kRows) * kMaskStride, 0u);
    for (std::uint32_t row = 0; row < kRows; ++row)
        for (std::uint32_t b = 0; b < kMaskStride; ++b)
            mask[static_cast<std::size_t>(row) * kMaskStride + b] = mask_byte(row, b);

    const std::vector<float> want = reference_attention(q, k_pool, v_pool, mask, q_heads);

    shelf::bf16_t* d_q = nullptr;
    shelf::bf16_t* d_k = nullptr;
    shelf::bf16_t* d_v = nullptr;
    std::uint8_t* d_mask = nullptr;
    std::uint32_t* d_positions = nullptr;
    std::uint32_t* d_slots = nullptr;
    std::uint32_t* d_tables = nullptr;
    float* d_out = nullptr;
    float* d_partials = nullptr;
    hipStream_t stream = nullptr;

    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc q");
    check(hipMalloc(&d_k, k_pool.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc k");
    check(hipMalloc(&d_v, v_pool.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc v");
    check(hipMalloc(&d_mask, mask.size()) == hipSuccess, "malloc mask");
    check(hipMalloc(&d_positions, sizeof(kPositions)) == hipSuccess, "malloc positions");
    check(hipMalloc(&d_slots, sizeof(kSlots)) == hipSuccess, "malloc slots");
    check(hipMalloc(&d_tables, sizeof(kBlockTables)) == hipSuccess, "malloc tables");
    check(hipMalloc(&d_out, want.size() * sizeof(float)) == hipSuccess, "malloc out");
    check(hipMalloc(&d_partials, 4u * 1024u * 1024u) == hipSuccess, "malloc partials");
    check(hipStreamCreate(&stream) == hipSuccess, "stream");

    check(hipMemcpyAsync(d_q, q.data(), q.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice,
                         stream) == hipSuccess, "copy q");
    check(hipMemcpyAsync(d_k, k_pool.data(), k_pool.size() * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice, stream) == hipSuccess, "copy k");
    check(hipMemcpyAsync(d_v, v_pool.data(), v_pool.size() * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice, stream) == hipSuccess, "copy v");
    check(hipMemcpyAsync(d_mask, mask.data(), mask.size(), hipMemcpyHostToDevice, stream) ==
              hipSuccess, "copy mask");
    check(hipMemcpyAsync(d_positions, kPositions, sizeof(kPositions), hipMemcpyHostToDevice,
                         stream) == hipSuccess, "copy positions");
    check(hipMemcpyAsync(d_slots, kSlots, sizeof(kSlots), hipMemcpyHostToDevice, stream) ==
              hipSuccess, "copy slots");
    check(hipMemcpyAsync(d_tables, kBlockTables, sizeof(kBlockTables), hipMemcpyHostToDevice,
                         stream) == hipSuccess, "copy tables");

    shelf::kernel::PagedAttentionCommonArgs args{};
    args.q = d_q;
    args.output = d_out;
    args.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
    args.q_row_stride = q_heads * kHeadDim;
    args.output_row_stride = q_heads * kHeadDim;
    args.row_sequence_slots = d_slots;
    args.row_positions = d_positions;
    args.block_tables = d_tables;
    args.block_table_stride = kBlockTableStride;
    args.max_sequences = kMaxSequences;
    args.rows = kRows;
    args.layer = kLayers - 1u;
    args.page_tokens = kPageTokens;
    args.num_pages = kNumPages;
    args.num_attention_layers = kLayers;
    args.q_heads = q_heads;
    args.kv_heads = kKvHeads;
    args.head_dim = kHeadDim;
    args.elems_per_token = elems_per_token;
    args.elems_per_page = elems_per_page;
    args.elems_per_layer = elems_per_layer;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    args.block_mask = d_mask;
    args.mask_stride = kMaskStride;
    args.mask_blocks = kMaskBlocks;
    args.mask_block_shift = kMaskShift;

    std::vector<float> got(want.size(), 0.0f);

    {
        check(hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess,
              "clear out");
        check(shelf::kernel::launch_qsa_sparse_attention(args, d_k, d_v, nullptr, 1u, stream, q_heads / kKvHeads) ==
                  hipSuccess,
              "launch single");
        check(hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess, "copy out");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync single");
        const float diff = max_abs_diff(got, want);
        check(diff < 2.0e-2f, "single split matches the reference");
        std::fprintf(stderr, "single split max abs diff %.6f\n", diff);
        check(got[(static_cast<std::size_t>(3u) * q_heads) * kHeadDim] == 0.0f,
              "invalid slot row stays zero");
    }

    {
        check(hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess,
              "clear out wmma");
        check(shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  args, d_k, d_v, stream, q_heads / kKvHeads) == hipSuccess,
              "launch wmma bf16");
        check(hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess,
              "copy out wmma");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync wmma");
        const float diff = max_abs_diff(got, want);
        const double cos = cosine_similarity(got, want);
        check(diff < 2.0e-2f && cos >= 0.9999, "wmma bf16 matches the reference");
        check(got[(static_cast<std::size_t>(3u) * q_heads) * kHeadDim] == 0.0f,
              "wmma bf16 invalid slot row stays zero");
    }

    {
        auto empty = args;
        empty.mask_blocks = 0u;
        empty.mask_stride = 0u;
        check(shelf::kernel::launch_qsa_sparse_attention(
                  empty, d_k, d_v, nullptr, 1u, stream, q_heads / kKvHeads) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess &&
              std::all_of(got.begin(), got.end(), [](float x) { return x == 0.0f; }),
              "empty bitmap covers no blocks");
    }

    {
        constexpr std::uint32_t kDenseStride = 36u;
        std::vector<std::int32_t> h_dense_blocks;
        std::vector<std::uint32_t> h_dense_counts;
        build_dense_from_mask(mask, kRows, kMaskStride, kMaskBlocks, kDenseStride,
                              h_dense_blocks, h_dense_counts);
        std::int32_t* d_dense_blocks = nullptr;
        std::uint32_t* d_dense_counts = nullptr;
        check(hipMalloc(&d_dense_blocks, h_dense_blocks.size() * sizeof(std::int32_t)) == hipSuccess &&
              hipMalloc(&d_dense_counts, h_dense_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMemcpyAsync(d_dense_blocks, h_dense_blocks.data(),
                             h_dense_blocks.size() * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_dense_counts, h_dense_counts.data(),
                             h_dense_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess,
              "stage bf16 dense block table");
        auto dense_args = args;
        dense_args.block_mask = nullptr;
        const shelf::kernel::QsaSparseDenseBlocks dense{d_dense_blocks, d_dense_counts, kDenseStride};
        check(hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  dense_args, d_k, d_v, stream, q_heads / kKvHeads, dense) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "launch wmma bf16 dense-only");
        check(max_abs_diff(got, want) < 2.0e-2f && cosine_similarity(got, want) >= 0.9999,
              "wmma bf16 dense-only matches the reference");
        check(hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_attention(
                  dense_args, d_k, d_v, nullptr, 1u, stream, q_heads / kKvHeads, dense) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "launch single bf16 dense-only");
        check(max_abs_diff(got, want) < 2.0e-2f,
              "single split bf16 dense-only matches the reference");
        dense_args.mask_blocks = 0u;
        check(shelf::kernel::launch_qsa_sparse_attention(
                  dense_args, d_k, d_v, d_partials, 8u, stream, q_heads / kKvHeads, dense) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_reduce(
                  dense_args, d_partials, 8u, stream, q_heads / kKvHeads) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess && max_abs_diff(got, want) < 2.0e-2f,
              "split dense-only attention needs no bitmap geometry");
        dense_args.mask_blocks = 1u;
        auto limited_mask = mask;
        for (std::uint32_t row = 0; row < kRows; ++row) {
            auto first = limited_mask.begin() + row * kMaskStride;
            *first &= 1u;
            std::fill(first + 1, first + kMaskStride, 0u);
        }
        const auto limited_ref = reference_attention(q, k_pool, v_pool, limited_mask, q_heads);
        check(shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  dense_args, d_k, d_v, stream, q_heads / kKvHeads, dense) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess &&
              max_abs_diff(got, limited_ref) < 2.0e-2f,
              "dense WMMA respects the declared block limit");
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_blocks));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_counts));
    }

    {
        const std::uint32_t splits = 8u;
        check(shelf::kernel::qsa_sparse_partial_bytes(kRows, kKvHeads, splits, q_heads / kKvHeads) <=
                  4u * 1024u * 1024u,
              "partial workspace fits the test buffer");
        check(hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess,
              "clear out split");
        check(hipMemsetAsync(d_partials, 0, 4u * 1024u * 1024u, stream) == hipSuccess,
              "clear partials");
        check(shelf::kernel::launch_qsa_sparse_attention(args, d_k, d_v, d_partials, splits,
                                                         stream, q_heads / kKvHeads) ==
                  hipSuccess,
              "launch split");
        check(shelf::kernel::launch_qsa_sparse_reduce(args, d_partials, splits, stream, q_heads / kKvHeads) ==
                  hipSuccess,
              "launch reduce");
        check(hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess, "copy out split");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync split");
        const float diff = max_abs_diff(got, want);
        check(diff < 3.0e-2f, "split attention matches the reference");
        std::fprintf(stderr, "split attention max abs diff %.6f\n", diff);
    }

    // 最終ブロックに無効トークンがあるケース (visible = 1, 2, 3)。
    // 未使用スロットの K/V を NaN で埋めても、出力が NaN に汚染されないことを確認する。
    {
        const std::uint32_t short_positions[kRows] = {1u, 2u, 3u, 0u};
        check(hipMemcpyAsync(d_positions, short_positions, sizeof(short_positions),
                             hipMemcpyHostToDevice, stream) == hipSuccess,
              "copy short positions");
        std::vector<shelf::bf16_t> nan_k = k_pool;
        std::vector<shelf::bf16_t> nan_v = v_pool;
        const std::uint32_t nan_bits = 0x7FC0u;
        for (std::size_t i = 0; i < nan_k.size(); ++i) {
            nan_k[i].data = static_cast<unsigned short>(nan_bits);
            nan_v[i].data = static_cast<unsigned short>(nan_bits);
        }
        // visible トークンだけ元の値に戻す (行 0..2、block 0、各ページ先頭)。
        for (std::uint32_t row = 0; row < 3u; ++row) {
            const std::uint32_t phys = kBlockTables[kSlots[row] * kBlockTableStride];
            for (std::uint32_t t = 0; t <= short_positions[row]; ++t) {
                const std::size_t base =
                    static_cast<std::size_t>(kLayers - 1u) * elems_per_layer +
                    static_cast<std::size_t>(phys) * elems_per_page + t * elems_per_token;
                for (std::size_t e = 0; e < elems_per_token; ++e) {
                    nan_k[base + e] = k_pool[base + e];
                    nan_v[base + e] = v_pool[base + e];
                }
            }
        }
        check(hipMemcpyAsync(d_k, nan_k.data(), nan_k.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "copy nan k");
        check(hipMemcpyAsync(d_v, nan_v.data(), nan_v.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "copy nan v");
        check(hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess,
              "clear out short");
        check(shelf::kernel::launch_qsa_sparse_attention(args, d_k, d_v, nullptr, 1u,
                                                         stream, q_heads / kKvHeads) ==
                  hipSuccess,
              "launch short block");
        check(hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess, "copy short out");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync short");
        bool finite = true;
        for (std::uint32_t row = 0; row < 3u; ++row) {
            for (std::uint32_t h = 0; h < q_heads * kHeadDim; ++h) {
                const float value = got[static_cast<std::size_t>(row) * q_heads * kHeadDim + h];
                if (!std::isfinite(value)) finite = false;
            }
        }
        check(finite, "partial final block does not leak NaN");
        check(hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess,
              "clear out short wmma");
        check(shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  args, d_k, d_v, stream, q_heads / kKvHeads) == hipSuccess,
              "launch short block wmma");
        check(hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess,
              "copy short out wmma");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync short wmma");
        bool finite_wmma = true;
        for (std::uint32_t row = 0; row < 3u; ++row) {
            for (std::uint32_t h = 0; h < q_heads * kHeadDim; ++h) {
                const float value = got[static_cast<std::size_t>(row) * q_heads * kHeadDim + h];
                if (!std::isfinite(value)) finite_wmma = false;
            }
        }
        check(finite_wmma, "wmma partial final block does not leak NaN");
        // 元のデータに戻す。
        check(hipMemcpyAsync(d_positions, kPositions, sizeof(kPositions),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "restore positions");
        check(hipMemcpyAsync(d_k, k_pool.data(), k_pool.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "restore k");
        check(hipMemcpyAsync(d_v, v_pool.data(), v_pool.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "restore v");
    }

    {
        const std::uint32_t positions[] = {0u, 2u, 2u};
        const std::uint32_t slots[] = {0u, 0u, 0u};
        auto partial = args;
        partial.rows = 3u;
        auto values = v_pool;
        const size_t base = (kLayers - 1u) * elems_per_layer;
        values[base + elems_per_token].data = 0x7fc0u;
        values[base + elems_per_token + 1u].data = 0x7f80u;
        check(hipMemcpyAsync(d_positions, positions, sizeof(positions), hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_slots, slots, sizeof(slots), hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_v, values.data(), values.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "stage nonfinite V");
        check(shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  partial, d_k, d_v, stream, q_heads / kKvHeads) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess, "read masked nonfinite V");
        const size_t stride = q_heads * kHeadDim;
        check(got[0] == bf16_to_float(v_pool[base].data) &&
              got[1] == bf16_to_float(v_pool[base + 1u].data), "future nonfinite V is invisible");
        check(std::isnan(got[stride]) && std::isinf(got[stride + 1u]), "visible nonfinite V is preserved");
        check(std::all_of(got.begin() + 2u * stride, got.begin() + 3u * stride,
                          [](float x) { return x == 0.0f; }), "empty row stays zero");
        constexpr std::uint32_t kDenseStride = 36u;
        std::vector<std::int32_t> h_dense_blocks;
        std::vector<std::uint32_t> h_dense_counts;
        build_dense_from_mask(mask, kRows, kMaskStride, kMaskBlocks, kDenseStride,
                              h_dense_blocks, h_dense_counts);
        std::int32_t* d_dense_blocks = nullptr;
        std::uint32_t* d_dense_counts = nullptr;
        auto partial_dense = partial;
        partial_dense.block_mask = nullptr;
        check(hipMalloc(&d_dense_blocks, h_dense_blocks.size() * sizeof(std::int32_t)) == hipSuccess &&
              hipMalloc(&d_dense_counts, h_dense_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMemcpyAsync(d_dense_blocks, h_dense_blocks.data(),
                             h_dense_blocks.size() * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_dense_counts, h_dense_counts.data(),
                             h_dense_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  partial_dense, d_k, d_v, stream, q_heads / kKvHeads,
                  shelf::kernel::QsaSparseDenseBlocks{d_dense_blocks, d_dense_counts, kDenseStride}) ==
                  hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "read masked nonfinite V dense-only");
        check(got[0] == bf16_to_float(v_pool[base].data) &&
              got[1] == bf16_to_float(v_pool[base + 1u].data),
              "future nonfinite V is invisible in dense-only mode");
        check(std::isnan(got[stride]) && std::isinf(got[stride + 1u]),
              "visible nonfinite V is preserved in dense-only mode");
        check(std::all_of(got.begin() + 2u * stride, got.begin() + 3u * stride,
                          [](float x) { return x == 0.0f; }),
              "empty row stays zero in dense-only mode");
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_blocks));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_counts));
        check(hipMemcpyAsync(d_positions, kPositions, sizeof(kPositions), hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_slots, kSlots, sizeof(kSlots), hipMemcpyHostToDevice, stream) == hipSuccess,
              "restore row metadata");
    }

    {
        std::vector<std::uint8_t> keys(k_pool.size()), values(v_pool.size());
        std::vector<shelf::bf16_t> decoded_k(keys.size()), decoded_v(values.size());
        std::vector<float> scales(keys.size() / kHeadDim);
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = 0.25f * (1u + i % 5u);
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = k_pool[i].data & 0x8000u ? 0xb8u : 0x38u;
            values[i] = v_pool[i].data & 0x8000u ? 0xb8u : 0x38u;
            const float scale = scales[i / kHeadDim];
            decoded_k[i].data = shelf::f32_to_bf16_rne(keys[i] == 0x38u ? scale : -scale);
            decoded_v[i].data = shelf::f32_to_bf16_rne(values[i] == 0x38u ? scale : -scale);
        }
        const auto expected = reference_attention(q, decoded_k, decoded_v, mask, q_heads);
        check(hipMemcpyAsync(d_k, keys.data(), keys.size(), hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_v, values.data(), values.size(), hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_partials, scales.data(), scales.size() * sizeof(float),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "stage scaled FP8 KV");
        check(shelf::kernel::launch_qsa_sparse_prefill_wmma_fp8(
                  args, reinterpret_cast<const std::uint8_t*>(d_k),
                  reinterpret_cast<const std::uint8_t*>(d_v), d_partials, d_partials,
                  stream, q_heads / kKvHeads) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess, "read scaled FP8 attention");
        check(cosine_similarity(expected, got) >= 0.9999 && max_abs_diff(expected, got) < 0.02f,
              "scaled FP8 WMMA matches the CPU reference");
        constexpr std::uint32_t kDenseStride = 36u;
        std::vector<std::int32_t> h_dense_blocks;
        std::vector<std::uint32_t> h_dense_counts;
        build_dense_from_mask(mask, kRows, kMaskStride, kMaskBlocks, kDenseStride,
                              h_dense_blocks, h_dense_counts);
        std::int32_t* d_dense_blocks = nullptr;
        std::uint32_t* d_dense_counts = nullptr;
        auto fp8_dense = args;
        fp8_dense.block_mask = nullptr;
        check(hipMalloc(&d_dense_blocks, h_dense_blocks.size() * sizeof(std::int32_t)) == hipSuccess &&
              hipMalloc(&d_dense_counts, h_dense_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMemcpyAsync(d_dense_blocks, h_dense_blocks.data(),
                             h_dense_blocks.size() * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_dense_counts, h_dense_counts.data(),
                             h_dense_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemsetAsync(d_out, 0, got.size() * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_prefill_wmma_fp8(
                  fp8_dense, reinterpret_cast<const std::uint8_t*>(d_k),
                  reinterpret_cast<const std::uint8_t*>(d_v), d_partials, d_partials,
                  stream, q_heads / kKvHeads,
                  shelf::kernel::QsaSparseDenseBlocks{d_dense_blocks, d_dense_counts, kDenseStride}) ==
                  hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "read scaled FP8 attention dense-only");
        check(cosine_similarity(expected, got) >= 0.9999 && max_abs_diff(expected, got) < 0.02f,
              "scaled FP8 WMMA dense-only matches the CPU reference");
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_blocks));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_counts));
    }

    check(shelf::kernel::launch_qsa_sparse_attention_fp8(
              args, reinterpret_cast<const std::uint8_t*>(d_k),
              reinterpret_cast<const std::uint8_t*>(d_v), nullptr, nullptr,
              nullptr, 1u, stream, q_heads / kKvHeads) == hipErrorInvalidValue,
          "fp8 sparse rejects null scales");

    check(shelf::kernel::qsa_sparse_splits(1u, kKvHeads, 4u * 1024u * 1024u) > 1u,
          "decode-sized rows split the block list");
    check(shelf::kernel::qsa_sparse_splits(256u, kKvHeads, 4u * 1024u * 1024u) == 1u,
          "prefill-sized rows do not split");
    check(shelf::kernel::qsa_sparse_splits(1u, kKvHeads, 1u) == 1u,
          "workspace limit reduces splits");

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_k));
    shelf::gpu::discard_cleanup_result(hipFree(d_v));
    shelf::gpu::discard_cleanup_result(hipFree(d_mask));
    shelf::gpu::discard_cleanup_result(hipFree(d_positions));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_tables));
    shelf::gpu::discard_cleanup_result(hipFree(d_out));
    shelf::gpu::discard_cleanup_result(hipFree(d_partials));

    std::printf("qsa sparse attention q_per_kv=%u: %d failures\n",
                q_heads / kKvHeads, failures);
}

void run_rotg4(std::uint32_t q_heads, std::uint8_t k_bits,
               std::uint32_t sink_slot_tokens = kPageTokens) {
    const shelf::kernel::RotG4KVCacheFormat format{k_bits, 4u, 16u};
    const std::uint32_t elems_per_token = kKvHeads * kHeadDim;
    const std::uint32_t k_slot_bytes = shelf::kernel::rotg4_k_slot_bytes(format);
    const std::uint32_t v_slot_bytes = shelf::kernel::rotg4_v_slot_bytes(format);
    const std::uint64_t vecs_per_layer =
        static_cast<std::uint64_t>(kNumPages) * kPageTokens * kKvHeads;
    const std::uint32_t sink_slots = kMaxSequences;
    const std::uint64_t sink_elems_total =
        static_cast<std::uint64_t>(kLayers) * sink_slots * sink_slot_tokens * elems_per_token;

    std::mt19937 rng(20261206u + k_bits);
    const std::vector<shelf::bf16_t> q = random_bf16(
        static_cast<std::size_t>(kRows) * q_heads * kHeadDim, rng);
    const std::uint32_t append_rows = kMaxSequences * 64u;
    const std::vector<shelf::bf16_t> k_in = random_bf16(
        static_cast<std::size_t>(append_rows) * elems_per_token, rng);
    const std::vector<shelf::bf16_t> v_in = random_bf16(
        static_cast<std::size_t>(append_rows) * elems_per_token, rng);

    std::vector<std::uint32_t> append_slots(append_rows);
    std::vector<std::uint32_t> append_positions(append_rows);
    for (std::uint32_t s = 0; s < kMaxSequences; ++s) {
        for (std::uint32_t t = 0; t < 64u; ++t) {
            append_slots[s * 64u + t] = s;
            append_positions[s * 64u + t] = t;
        }
    }

    std::vector<std::uint32_t> page_sink_ids(kNumPages, 0xFFFFFFFFu);
    page_sink_ids[0u] = 0u;
    page_sink_ids[7u] = 1u;

    std::vector<std::uint8_t> mask(static_cast<std::size_t>(kRows) * kMaskStride, 0u);
    for (std::uint32_t row = 0; row < kRows; ++row)
        for (std::uint32_t b = 0; b < kMaskStride; ++b)
            mask[static_cast<std::size_t>(row) * kMaskStride + b] = mask_byte(row, b);

    shelf::bf16_t *d_q = nullptr, *d_kin = nullptr, *d_vin = nullptr;
    std::uint8_t *d_kpool = nullptr, *d_vpool = nullptr, *d_mask = nullptr;
    std::uint16_t *d_ksink = nullptr, *d_vsink = nullptr;
    std::uint32_t *d_positions = nullptr, *d_slots = nullptr, *d_tables = nullptr;
    std::uint32_t *d_app_pos = nullptr, *d_app_slots = nullptr, *d_sink_ids = nullptr;
    float *d_out = nullptr, *d_ref = nullptr, *d_partials = nullptr;
    hipStream_t stream = nullptr;

    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess, "rotg4 malloc q");
    check(hipMalloc(&d_kin, k_in.size() * sizeof(shelf::bf16_t)) == hipSuccess, "rotg4 malloc kin");
    check(hipMalloc(&d_vin, v_in.size() * sizeof(shelf::bf16_t)) == hipSuccess, "rotg4 malloc vin");
    check(hipMalloc(&d_kpool, kLayers * vecs_per_layer * k_slot_bytes) == hipSuccess, "rotg4 malloc kpool");
    check(hipMalloc(&d_vpool, kLayers * vecs_per_layer * v_slot_bytes) == hipSuccess, "rotg4 malloc vpool");
    check(hipMalloc(&d_ksink, sink_elems_total * sizeof(std::uint16_t)) == hipSuccess, "rotg4 malloc ksink");
    check(hipMalloc(&d_vsink, sink_elems_total * sizeof(std::uint16_t)) == hipSuccess, "rotg4 malloc vsink");
    check(hipMalloc(&d_mask, mask.size()) == hipSuccess, "rotg4 malloc mask");
    check(hipMalloc(&d_positions, sizeof(kPositions)) == hipSuccess, "rotg4 malloc pos");
    check(hipMalloc(&d_slots, sizeof(kSlots)) == hipSuccess, "rotg4 malloc slots");
    check(hipMalloc(&d_tables, sizeof(kBlockTables)) == hipSuccess, "rotg4 malloc tables");
    check(hipMalloc(&d_app_pos, append_rows * sizeof(std::uint32_t)) == hipSuccess, "rotg4 malloc apos");
    check(hipMalloc(&d_app_slots, append_rows * sizeof(std::uint32_t)) == hipSuccess, "rotg4 malloc aslots");
    check(hipMalloc(&d_sink_ids, page_sink_ids.size() * sizeof(std::uint32_t)) == hipSuccess, "rotg4 malloc sinkids");
    const std::size_t out_elems = static_cast<std::size_t>(kRows) * q_heads * kHeadDim;
    check(hipMalloc(&d_out, out_elems * sizeof(float)) == hipSuccess, "rotg4 malloc out");
    check(hipMalloc(&d_ref, out_elems * sizeof(float)) == hipSuccess, "rotg4 malloc ref");
    check(hipMalloc(&d_partials, 8u * 1024u * 1024u) == hipSuccess, "rotg4 malloc partials");
    check(hipStreamCreate(&stream) == hipSuccess, "rotg4 stream");

    check(hipMemcpyAsync(d_q, q.data(), q.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy q");
    check(hipMemcpyAsync(d_kin, k_in.data(), k_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy kin");
    check(hipMemcpyAsync(d_vin, v_in.data(), v_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy vin");
    check(hipMemsetAsync(d_kpool, 0, kLayers * vecs_per_layer * k_slot_bytes, stream) == hipSuccess, "rotg4 clear kp");
    check(hipMemsetAsync(d_vpool, 0, kLayers * vecs_per_layer * v_slot_bytes, stream) == hipSuccess, "rotg4 clear vp");
    check(hipMemsetAsync(d_ksink, 0, sink_elems_total * sizeof(std::uint16_t), stream) == hipSuccess, "rotg4 clear ks");
    check(hipMemsetAsync(d_vsink, 0, sink_elems_total * sizeof(std::uint16_t), stream) == hipSuccess, "rotg4 clear vs");
    check(hipMemcpyAsync(d_mask, mask.data(), mask.size(), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy mask");
    check(hipMemcpyAsync(d_positions, kPositions, sizeof(kPositions), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy pos");
    check(hipMemcpyAsync(d_slots, kSlots, sizeof(kSlots), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy slots");
    check(hipMemcpyAsync(d_tables, kBlockTables, sizeof(kBlockTables), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy tables");
    check(hipMemcpyAsync(d_app_pos, append_positions.data(), append_rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy apos");
    check(hipMemcpyAsync(d_app_slots, append_slots.data(), append_rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy aslots");
    check(hipMemcpyAsync(d_sink_ids, page_sink_ids.data(), page_sink_ids.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "rotg4 copy sinkids");

    shelf::kernel::KvAppendCommonArgs app{};
    app.k_input = d_kin;
    app.v_input = d_vin;
    app.k_row_stride = elems_per_token;
    app.v_row_stride = elems_per_token;
    app.row_sequence_slots = d_app_slots;
    app.row_positions = d_app_pos;
    app.block_tables = d_tables;
    app.block_table_stride = kBlockTableStride;
    app.max_sequences = kMaxSequences;
    app.rows = append_rows;
    app.layer = kLayers - 1u;
    app.page_tokens = kPageTokens;
    app.num_pages = kNumPages;
    app.num_attention_layers = kLayers;
    app.kv_heads = kKvHeads;
    app.head_dim = kHeadDim;
    app.elems_per_token = elems_per_token;
    app.elems_per_page = kPageTokens * elems_per_token;
    app.elems_per_layer = kNumPages * app.elems_per_page;
    check(shelf::kernel::launch_kv_append_rotg4(
              app, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              sink_slots, sink_slot_tokens, format, stream) == hipSuccess,
          "rotg4 kv append");

    shelf::kernel::PagedAttentionCommonArgs args{};
    args.q = d_q;
    args.output = d_ref;
    args.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
    args.q_row_stride = q_heads * kHeadDim;
    args.output_row_stride = q_heads * kHeadDim;
    args.row_sequence_slots = d_slots;
    args.row_positions = d_positions;
    args.block_tables = d_tables;
    args.block_table_stride = kBlockTableStride;
    args.max_sequences = kMaxSequences;
    args.rows = kRows;
    args.layer = kLayers - 1u;
    args.page_tokens = kPageTokens;
    args.num_pages = kNumPages;
    args.num_attention_layers = kLayers;
    args.q_heads = q_heads;
    args.kv_heads = kKvHeads;
    args.head_dim = kHeadDim;
    args.elems_per_token = elems_per_token;
    args.elems_per_page = app.elems_per_page;
    args.elems_per_layer = app.elems_per_layer;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    args.block_mask = d_mask;
    args.mask_stride = kMaskStride;
    args.mask_blocks = kMaskBlocks;
    args.mask_block_shift = kMaskShift;

    std::vector<float> ref(out_elems, 0.0f);
    std::vector<float> got(out_elems, 0.0f);

    check(hipMemsetAsync(d_ref, 0, out_elems * sizeof(float), stream) == hipSuccess, "rotg4 clear ref");
    check(hipMemsetAsync(d_partials, 0, 8u * 1024u * 1024u, stream) == hipSuccess, "rotg4 clear part");
    check(shelf::kernel::launch_attention_paged_rotg4_qsa_split(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              sink_slots, sink_slot_tokens, format, d_partials, 8u, stream) == hipSuccess,
          "rotg4 baseline split");
    check(shelf::kernel::launch_attention_paged_rotg4_reduce(
              args, d_partials, 8u, stream) == hipSuccess,
          "rotg4 baseline reduce");
    check(hipMemcpyAsync(ref.data(), d_ref, out_elems * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess,
          "rotg4 copy ref");
    check(hipStreamSynchronize(stream) == hipSuccess, "rotg4 sync ref");

    args.output = d_out;
    check(hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess, "rotg4 clear out1");
    check(shelf::kernel::launch_qsa_sparse_attention_rotg4(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              sink_slots, sink_slot_tokens, format, nullptr, 1u, stream,
              q_heads / kKvHeads) == hipSuccess,
          "rotg4 sparse single");
    check(hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess,
          "rotg4 copy out1");
    check(hipStreamSynchronize(stream) == hipSuccess, "rotg4 sync out1");
    const float diff1 = max_abs_diff(got, ref);
    check(diff1 < 5.0e-3f, "rotg4 qsa sparse single matches paged rotg4 qsa");
    check(got[static_cast<std::size_t>(3u) * q_heads * kHeadDim] == 0.0f,
          "rotg4 invalid slot row stays zero");

    check(hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess, "rotg4 clear out8");
    check(hipMemsetAsync(d_partials, 0, 8u * 1024u * 1024u, stream) == hipSuccess, "rotg4 clear part8");
    check(shelf::kernel::launch_qsa_sparse_attention_rotg4(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              sink_slots, sink_slot_tokens, format, d_partials, 8u, stream,
              q_heads / kKvHeads) == hipSuccess,
          "rotg4 sparse split");
    check(shelf::kernel::launch_qsa_sparse_reduce(
              args, d_partials, 8u, stream, q_heads / kKvHeads) == hipSuccess,
          "rotg4 sparse reduce");
    check(hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess,
          "rotg4 copy out8");
    check(hipStreamSynchronize(stream) == hipSuccess, "rotg4 sync out8");
    const float diff8 = max_abs_diff(got, ref);
    check(diff8 < 5.0e-3f, "rotg4 qsa sparse split matches paged rotg4 qsa");

    check(hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess, "rotg4 clear outw");
    check(shelf::kernel::launch_qsa_sparse_prefill_wmma_rotg4(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              sink_slots, sink_slot_tokens, format, stream,
              q_heads / kKvHeads) == hipSuccess,
          "rotg4 sparse wmma");
    check(hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess,
          "rotg4 copy outw");
    check(hipStreamSynchronize(stream) == hipSuccess, "rotg4 sync outw");
    const float diffw = max_abs_diff(got, ref);
    const double cosw = cosine_similarity(got, ref);
    check(diffw < 5.0e-3f && cosw >= 0.9999, "rotg4 qsa sparse wmma matches paged rotg4 qsa");
    check(got[static_cast<std::size_t>(3u) * q_heads * kHeadDim] == 0.0f,
          "rotg4 wmma invalid slot row stays zero");
    {
        constexpr std::uint32_t kDenseStride = 36u;
        std::vector<std::int32_t> h_dense_blocks;
        std::vector<std::uint32_t> h_dense_counts;
        build_dense_from_mask(mask, kRows, kMaskStride, kMaskBlocks, kDenseStride,
                              h_dense_blocks, h_dense_counts);
        std::int32_t* d_dense_blocks = nullptr;
        std::uint32_t* d_dense_counts = nullptr;
        auto dense_args = args;
        dense_args.block_mask = nullptr;
        check(hipMalloc(&d_dense_blocks, h_dense_blocks.size() * sizeof(std::int32_t)) == hipSuccess &&
              hipMalloc(&d_dense_counts, h_dense_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMemcpyAsync(d_dense_blocks, h_dense_blocks.data(),
                             h_dense_blocks.size() * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_dense_counts, h_dense_counts.data(),
                             h_dense_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess,
              "rotg4 stage dense");
        const shelf::kernel::QsaSparseDenseBlocks dview{d_dense_blocks, d_dense_counts, kDenseStride};
        check(shelf::kernel::launch_qsa_sparse_prefill_wmma_rotg4(
                  dense_args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
                  sink_slots, sink_slot_tokens, format, stream,
                  q_heads / kKvHeads, dview) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "rotg4 sparse wmma dense-only");
        const float diff_d = max_abs_diff(got, ref);
        const double cos_d = cosine_similarity(got, ref);
        check(diff_d < 5.0e-3f && cos_d >= 0.9999,
              "rotg4 qsa sparse wmma dense-only matches paged rotg4 qsa");
        check(got[static_cast<std::size_t>(3u) * q_heads * kHeadDim] == 0.0f,
              "rotg4 wmma dense-only invalid slot row stays zero");
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_blocks));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_counts));
    }
    if (q_heads == 32u) {
        auto large_q = q;
        large_q[0].data = shelf::f32_to_bf16_rne(0x1p24f);
        check(hipMemcpyAsync(d_q, large_q.data(), q.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_attention_rotg4(
                  args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
                  sink_slots, sink_slot_tokens, format, nullptr, 1u, stream,
                  q_heads / kKvHeads) == hipSuccess &&
              hipMemcpyAsync(ref.data(), d_out, out_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_prefill_wmma_rotg4(
                  args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
                  sink_slots, sink_slot_tokens, format, stream, q_heads / kKvHeads) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess &&
              max_abs_diff(got, ref) < 5.0e-3f,
              "rotated Q outside FP16 range matches FP32 attention");
    }
    std::fprintf(stderr, "qsa sparse rotg4 k%u q_per_kv=%u diff1=%.6f diff8=%.6f diffw=%.6f cosw=%.7f\n",
                 static_cast<unsigned>(k_bits), q_heads / kKvHeads, diff1, diff8, diffw, cosw);

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_kin));
    shelf::gpu::discard_cleanup_result(hipFree(d_vin));
    shelf::gpu::discard_cleanup_result(hipFree(d_kpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_vpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_ksink));
    shelf::gpu::discard_cleanup_result(hipFree(d_vsink));
    shelf::gpu::discard_cleanup_result(hipFree(d_mask));
    shelf::gpu::discard_cleanup_result(hipFree(d_positions));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_tables));
    shelf::gpu::discard_cleanup_result(hipFree(d_app_pos));
    shelf::gpu::discard_cleanup_result(hipFree(d_app_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_sink_ids));
    shelf::gpu::discard_cleanup_result(hipFree(d_out));
    shelf::gpu::discard_cleanup_result(hipFree(d_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_partials));
}

void run_rotg4_long_context(std::uint32_t ctx_tokens) {
    constexpr std::uint32_t kLongKvHeads = 2u;
    constexpr std::uint32_t kLongQHeads = 16u;
    constexpr std::uint32_t kLongRows = 67u;
    constexpr std::uint32_t kLongMaxSeq = 1u;
    constexpr std::uint32_t kSelectedBlocks = 512u;
    const shelf::kernel::RotG4KVCacheFormat format{4u, 4u, 16u};
    const std::uint32_t num_pages = (ctx_tokens + kPageTokens - 1u) / kPageTokens;
    const std::uint32_t total_blocks = (ctx_tokens + kRatio - 1u) / kRatio;
    const std::uint32_t mask_blocks = ((total_blocks + 31u) / 32u) * 32u;
    const std::uint32_t mask_stride = mask_blocks / 8u;
    const std::uint32_t elems_per_token = kLongKvHeads * kHeadDim;
    const std::uint32_t elems_per_page = kPageTokens * elems_per_token;
    const std::uint32_t elems_per_layer = num_pages * elems_per_page;
    const std::uint32_t k_slot_bytes = shelf::kernel::rotg4_k_slot_bytes(format);
    const std::uint32_t v_slot_bytes = shelf::kernel::rotg4_v_slot_bytes(format);
    const std::uint64_t vecs_per_layer =
        static_cast<std::uint64_t>(num_pages) * kPageTokens * kLongKvHeads;

    std::mt19937 rng(20261207u + ctx_tokens);
    const std::vector<shelf::bf16_t> q = random_bf16(
        static_cast<std::size_t>(kLongRows) * kLongQHeads * kHeadDim, rng);

    std::vector<std::uint32_t> block_table(num_pages);
    for (std::uint32_t p = 0u; p < num_pages; ++p) block_table[p] = num_pages - 1u - p;
    std::vector<std::uint32_t> page_sink_ids(num_pages, 0xFFFFFFFFu);
    page_sink_ids[block_table[0u]] = 0u;

    std::vector<std::uint32_t> positions(kLongRows);
    std::vector<std::uint32_t> slots(kLongRows, 0u);
    for (std::uint32_t r = 0u; r < kLongRows; ++r) {
        if (r == 0u) positions[r] = 1u;
        else if (r == 1u) positions[r] = 3u;
        else if (r == 2u) positions[r] = 15u;
        else if (r == 3u) positions[r] = 2047u;
        else if (r == kLongRows - 2u) {
            positions[r] = ctx_tokens - 1u;
            slots[r] = 5u;
        } else if (r == kLongRows - 1u) {
            positions[r] = ctx_tokens - 2u;
        } else {
            positions[r] = ctx_tokens - kLongRows + r;
        }
    }

    std::vector<std::uint8_t> mask(static_cast<std::size_t>(kLongRows) * mask_stride, 0u);
    std::vector<std::uint32_t> active_tokens;
    std::vector<std::uint8_t> token_mark(ctx_tokens, 0u);
    for (std::uint32_t r = 0u; r < kLongRows; ++r) {
        if (slots[r] >= kLongMaxSeq) continue;
        const std::uint32_t vis_blocks = (positions[r] + kRatio) / kRatio;
        const std::uint32_t step = std::max(1u, vis_blocks / kSelectedBlocks);
        const std::uint32_t shift = (r / 4u) * 3u + (r % 4u);
        std::uint32_t marked = 0u;
        auto mark_blk = [&](std::uint32_t b) {
            if (b >= total_blocks) return;
            const std::size_t idx = static_cast<std::size_t>(r) * mask_stride + (b >> 3u);
            const std::uint8_t bit = static_cast<std::uint8_t>(1u << (b & 7u));
            if ((mask[idx] & bit) == 0u) {
                mask[idx] |= bit;
                ++marked;
                for (std::uint32_t c = 0u; c < kRatio; ++c) {
                    const std::uint32_t tk = b * kRatio + c;
                    if (tk < ctx_tokens && token_mark[tk] == 0u) {
                        token_mark[tk] = 1u;
                        active_tokens.push_back(tk);
                    }
                }
            }
        };
        mark_blk(0u);
        if (vis_blocks > 0u) mark_blk(vis_blocks - 1u);
        for (std::uint32_t b = 0u; b < vis_blocks && marked < kSelectedBlocks; b += step) {
            const std::uint32_t cand = (b + (b % 5u == 0u ? 0u : shift)) % vis_blocks;
            mark_blk(cand);
        }
    }

    const std::uint32_t append_rows = static_cast<std::uint32_t>(active_tokens.size());
    const std::vector<shelf::bf16_t> k_in = random_bf16(
        static_cast<std::size_t>(append_rows) * elems_per_token, rng);
    const std::vector<shelf::bf16_t> v_in = random_bf16(
        static_cast<std::size_t>(append_rows) * elems_per_token, rng);
    std::vector<std::uint32_t> append_slots(append_rows, 0u);

    const std::size_t out_elems = static_cast<std::size_t>(kLongRows) * kLongQHeads * kHeadDim;
    const std::size_t sink_elems = static_cast<std::size_t>(kPageTokens) * elems_per_token;

    shelf::bf16_t *d_q = nullptr, *d_kin = nullptr, *d_vin = nullptr;
    std::uint8_t *d_kpool = nullptr, *d_vpool = nullptr, *d_mask = nullptr;
    std::uint16_t *d_ksink = nullptr, *d_vsink = nullptr;
    std::uint32_t *d_pos = nullptr, *d_slots = nullptr, *d_tables = nullptr;
    std::uint32_t *d_apos = nullptr, *d_aslots = nullptr, *d_sink_ids = nullptr;
    float *d_out = nullptr, *d_ref = nullptr, *d_partials = nullptr;
    hipStream_t stream = nullptr;

    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess, "long malloc q");
    check(hipMalloc(&d_kin, k_in.size() * sizeof(shelf::bf16_t)) == hipSuccess, "long malloc kin");
    check(hipMalloc(&d_vin, v_in.size() * sizeof(shelf::bf16_t)) == hipSuccess, "long malloc vin");
    check(hipMalloc(&d_kpool, vecs_per_layer * k_slot_bytes) == hipSuccess, "long malloc kpool");
    check(hipMalloc(&d_vpool, vecs_per_layer * v_slot_bytes) == hipSuccess, "long malloc vpool");
    check(hipMalloc(&d_ksink, sink_elems * sizeof(std::uint16_t)) == hipSuccess, "long malloc ksink");
    check(hipMalloc(&d_vsink, sink_elems * sizeof(std::uint16_t)) == hipSuccess, "long malloc vsink");
    check(hipMalloc(&d_mask, mask.size()) == hipSuccess, "long malloc mask");
    check(hipMalloc(&d_pos, positions.size() * sizeof(std::uint32_t)) == hipSuccess, "long malloc pos");
    check(hipMalloc(&d_slots, slots.size() * sizeof(std::uint32_t)) == hipSuccess, "long malloc slots");
    check(hipMalloc(&d_tables, block_table.size() * sizeof(std::uint32_t)) == hipSuccess, "long malloc tables");
    check(hipMalloc(&d_apos, active_tokens.size() * sizeof(std::uint32_t)) == hipSuccess, "long malloc apos");
    check(hipMalloc(&d_aslots, append_slots.size() * sizeof(std::uint32_t)) == hipSuccess, "long malloc aslots");
    check(hipMalloc(&d_sink_ids, page_sink_ids.size() * sizeof(std::uint32_t)) == hipSuccess, "long malloc sinkids");
    check(hipMalloc(&d_out, out_elems * sizeof(float)) == hipSuccess, "long malloc out");
    check(hipMalloc(&d_ref, out_elems * sizeof(float)) == hipSuccess, "long malloc ref");
    const std::uint32_t ref_splits = 4u;
    const std::size_t ref_part_bytes =
        static_cast<std::size_t>(kLongRows) * kLongQHeads * ref_splits *
        (2u + kHeadDim) * sizeof(float);
    check(hipMalloc(&d_partials, ref_part_bytes) == hipSuccess, "long malloc partials");
    check(hipStreamCreate(&stream) == hipSuccess, "long stream");

    check(hipMemcpyAsync(d_q, q.data(), q.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy q");
    check(hipMemcpyAsync(d_kin, k_in.data(), k_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy kin");
    check(hipMemcpyAsync(d_vin, v_in.data(), v_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy vin");
    check(hipMemsetAsync(d_kpool, 0, vecs_per_layer * k_slot_bytes, stream) == hipSuccess, "long clear kp");
    check(hipMemsetAsync(d_vpool, 0, vecs_per_layer * v_slot_bytes, stream) == hipSuccess, "long clear vp");
    check(hipMemsetAsync(d_ksink, 0, sink_elems * sizeof(std::uint16_t), stream) == hipSuccess, "long clear ks");
    check(hipMemsetAsync(d_vsink, 0, sink_elems * sizeof(std::uint16_t), stream) == hipSuccess, "long clear vs");
    check(hipMemcpyAsync(d_mask, mask.data(), mask.size(), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy mask");
    check(hipMemcpyAsync(d_pos, positions.data(), positions.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy pos");
    check(hipMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy slots");
    check(hipMemcpyAsync(d_tables, block_table.data(), block_table.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy tables");
    check(hipMemcpyAsync(d_apos, active_tokens.data(), active_tokens.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy apos");
    check(hipMemcpyAsync(d_aslots, append_slots.data(), append_slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy aslots");
    check(hipMemcpyAsync(d_sink_ids, page_sink_ids.data(), page_sink_ids.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess, "long copy sinkids");

    shelf::kernel::KvAppendCommonArgs app{};
    app.k_input = d_kin;
    app.v_input = d_vin;
    app.k_row_stride = elems_per_token;
    app.v_row_stride = elems_per_token;
    app.row_sequence_slots = d_aslots;
    app.row_positions = d_apos;
    app.block_tables = d_tables;
    app.block_table_stride = num_pages;
    app.max_sequences = kLongMaxSeq;
    app.rows = append_rows;
    app.layer = 0u;
    app.page_tokens = kPageTokens;
    app.num_pages = num_pages;
    app.num_attention_layers = 1u;
    app.kv_heads = kLongKvHeads;
    app.head_dim = kHeadDim;
    app.elems_per_token = elems_per_token;
    app.elems_per_page = elems_per_page;
    app.elems_per_layer = elems_per_layer;
    check(shelf::kernel::launch_kv_append_rotg4(
              app, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, stream) == hipSuccess,
          "long rotg4 kv append");

    shelf::kernel::PagedAttentionCommonArgs args{};
    args.q = d_q;
    args.output = d_ref;
    args.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
    args.q_row_stride = kLongQHeads * kHeadDim;
    args.output_row_stride = kLongQHeads * kHeadDim;
    args.row_sequence_slots = d_slots;
    args.row_positions = d_pos;
    args.block_tables = d_tables;
    args.block_table_stride = num_pages;
    args.max_sequences = kLongMaxSeq;
    args.rows = kLongRows;
    args.layer = 0u;
    args.page_tokens = kPageTokens;
    args.num_pages = num_pages;
    args.num_attention_layers = 1u;
    args.q_heads = kLongQHeads;
    args.kv_heads = kLongKvHeads;
    args.head_dim = kHeadDim;
    args.elems_per_token = elems_per_token;
    args.elems_per_page = elems_per_page;
    args.elems_per_layer = elems_per_layer;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    args.block_mask = d_mask;
    args.mask_stride = mask_stride;
    args.mask_blocks = mask_blocks;
    args.mask_block_shift = kMaskShift;

    std::vector<float> ref(out_elems, 0.0f);
    std::vector<float> got(out_elems, 0.0f);

    check(hipMemsetAsync(d_ref, 0, out_elems * sizeof(float), stream) == hipSuccess, "long clear ref");
    check(hipMemsetAsync(d_partials, 0, ref_part_bytes, stream) == hipSuccess, "long clear part");
    check(shelf::kernel::launch_attention_paged_rotg4_qsa_split(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, d_partials, ref_splits, stream) == hipSuccess,
          "long ref split");
    check(shelf::kernel::launch_attention_paged_rotg4_reduce(
              args, d_partials, ref_splits, stream) == hipSuccess,
          "long ref reduce");
    check(hipMemcpyAsync(ref.data(), d_ref, out_elems * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess,
          "long copy ref");

    args.output = d_out;
    check(hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess, "long clear out");
    check(shelf::kernel::launch_qsa_sparse_attention_rotg4(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, nullptr, 1u, stream,
              kLongQHeads / kLongKvHeads) == hipSuccess,
          "long sparse wmma auto launch");
    check(hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess,
          "long copy out");
    check(hipStreamSynchronize(stream) == hipSuccess, "long sync");

    bool finite = true;
    for (float v : got) {
        if (!std::isfinite(v)) {
            finite = false;
            break;
        }
    }
    const float diff = max_abs_diff(got, ref);
    const double cos = cosine_similarity(got, ref);
    bool invalid_zero = true;
    const std::size_t inv_base =
        static_cast<std::size_t>(kLongRows - 2u) * kLongQHeads * kHeadDim;
    for (std::size_t i = 0u; i < kLongQHeads * kHeadDim; ++i) {
        if (got[inv_base + i] != 0.0f) {
            invalid_zero = false;
            break;
        }
    }
    std::fprintf(stderr, "long ctx=%u rotg4 wmma cos=%.7f max_abs=%.6f\n",
                 ctx_tokens, cos, diff);
    check(finite, "long ctx rotg4 wmma all finite");
    check(invalid_zero, "long ctx rotg4 wmma invalid slot stays zero");
    check(cos >= 0.9999 && diff < 5.0e-3f, "long ctx rotg4 wmma matches reference");

    constexpr uint32_t striped_splits = 3u;
    check(shelf::kernel::launch_qsa_sparse_attention_rotg4(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, d_partials, striped_splits, stream,
              kLongQHeads / kLongKvHeads) == hipSuccess, "long striped bitmap launch");
    check(shelf::kernel::launch_qsa_sparse_reduce(
              args, d_partials, striped_splits, stream, kLongQHeads / kLongKvHeads) == hipSuccess,
          "long striped bitmap reduce");
    check(hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess, "long striped bitmap readback");
    const float striped_diff = max_abs_diff(got, ref);
    std::fprintf(stderr, "long ctx=%u striped max_abs=%.7f\n", ctx_tokens, striped_diff);
    check(cosine_similarity(got, ref) >= 0.9999 && striped_diff < 5.0e-3f,
          "striped bitmap matches paged attention");

    {
        constexpr std::uint32_t kDenseStride = 516u;
        std::vector<std::int32_t> h_dense_blocks;
        std::vector<std::uint32_t> h_dense_counts;
        build_dense_from_mask(mask, kLongRows, mask_stride, mask_blocks, kDenseStride,
                              h_dense_blocks, h_dense_counts);
        std::int32_t* d_dense_blocks = nullptr;
        std::uint32_t* d_dense_counts = nullptr;
        auto dense_args = args;
        dense_args.block_mask = nullptr;
        check(hipMalloc(&d_dense_blocks, h_dense_blocks.size() * sizeof(std::int32_t)) == hipSuccess &&
              hipMalloc(&d_dense_counts, h_dense_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMemcpyAsync(d_dense_blocks, h_dense_blocks.data(),
                             h_dense_blocks.size() * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_dense_counts, h_dense_counts.data(),
                             h_dense_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_attention_rotg4(
                  dense_args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
                  1u, kPageTokens, format, nullptr, 1u, stream,
                  kLongQHeads / kLongKvHeads,
                  shelf::kernel::QsaSparseDenseBlocks{d_dense_blocks, d_dense_counts, kDenseStride}) ==
                  hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "long sparse wmma dense-only launch");
        const float diff_d = max_abs_diff(got, ref);
        const double cos_d = cosine_similarity(got, ref);
        check(cos_d >= 0.9999 && diff_d < 5.0e-3f,
              "long ctx rotg4 wmma dense-only matches reference");

        const std::uint64_t u_bytes =
            shelf::kernel::qsa_sparse_union8_scratch_bytes(kLongRows, kLongKvHeads);
        const std::uint64_t qr_bytes =
            shelf::kernel::qsa_sparse_union8_q_rot_bytes(kLongRows, kLongQHeads);
        void* d_u_scratch = nullptr;
        void* d_qr_scratch = nullptr;
        check(hipMalloc(&d_u_scratch, u_bytes) == hipSuccess &&
              hipMalloc(&d_qr_scratch, qr_bytes) == hipSuccess &&
              hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_attention_rotg4(
                  dense_args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
                  1u, kPageTokens, format, nullptr, 1u, stream,
                  kLongQHeads / kLongKvHeads,
                  shelf::kernel::QsaSparseDenseBlocks{
                      d_dense_blocks, d_dense_counts, kDenseStride,
                      d_u_scratch, u_bytes, d_qr_scratch, qr_bytes}) == hipSuccess &&
              hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "long sparse union8 rotg4 launch");
        const float diff_u = max_abs_diff(got, ref);
        const double cos_u = cosine_similarity(got, ref);
        bool union8_inv_zero = true;
        for (std::size_t i = 0u; i < kLongQHeads * kHeadDim; ++i) {
            if (got[inv_base + i] != 0.0f) {
                union8_inv_zero = false;
                break;
            }
        }
        std::fprintf(stderr, "long ctx=%u rotg4 union8 cos=%.7f max_abs=%.6f\n",
                     ctx_tokens, cos_u, diff_u);
        check(union8_inv_zero, "long ctx rotg4 union8 invalid slot stays zero");
        check(cos_u >= 0.9999 && diff_u < 5.0e-3f,
              "long ctx rotg4 union8 matches reference");
        shelf::gpu::discard_cleanup_result(hipFree(d_u_scratch));
        shelf::gpu::discard_cleanup_result(hipFree(d_qr_scratch));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_blocks));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_counts));
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_kin));
    shelf::gpu::discard_cleanup_result(hipFree(d_vin));
    shelf::gpu::discard_cleanup_result(hipFree(d_kpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_vpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_ksink));
    shelf::gpu::discard_cleanup_result(hipFree(d_vsink));
    shelf::gpu::discard_cleanup_result(hipFree(d_mask));
    shelf::gpu::discard_cleanup_result(hipFree(d_pos));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_tables));
    shelf::gpu::discard_cleanup_result(hipFree(d_apos));
    shelf::gpu::discard_cleanup_result(hipFree(d_aslots));
    shelf::gpu::discard_cleanup_result(hipFree(d_sink_ids));
    shelf::gpu::discard_cleanup_result(hipFree(d_out));
    shelf::gpu::discard_cleanup_result(hipFree(d_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_partials));
}

void run_dense_262145_boundary() {
    constexpr std::uint32_t kBoundaryBlocks = 262145u;
    constexpr std::uint32_t kCtxTokens = kBoundaryBlocks * kRatio;
    constexpr std::uint32_t kBdyPages = (kCtxTokens + kPageTokens - 1u) / kPageTokens;
    constexpr std::uint32_t kPhysPages = 8u;
    constexpr std::uint32_t kBdyKvHeads = 2u;
    constexpr std::uint32_t kBdyQHeads = 16u;
    constexpr std::uint32_t kBdyRows = 2u;
    constexpr std::uint32_t kDenseStride = 16u;
    const std::uint32_t elems_per_token = kBdyKvHeads * kHeadDim;
    const std::uint32_t elems_per_page = kPageTokens * elems_per_token;
    const std::uint32_t elems_per_layer = kPhysPages * elems_per_page;

    std::mt19937 rng(20261208u);
    const std::vector<shelf::bf16_t> q = random_bf16(
        static_cast<std::size_t>(kBdyRows) * kBdyQHeads * kHeadDim, rng);
    const std::vector<shelf::bf16_t> k_pool = random_bf16(elems_per_layer, rng);
    const std::vector<shelf::bf16_t> v_pool = random_bf16(elems_per_layer, rng);

    std::vector<std::uint32_t> block_table(kBdyPages, 0u);
    block_table[0u] = 1u;
    block_table[16384u] = 2u;
    block_table[kBdyPages - 1u] = 3u;

    const std::uint32_t positions[kBdyRows] = {kCtxTokens - 3u, kCtxTokens - 1u};
    const std::uint32_t slots[kBdyRows] = {0u, 0u};
    std::vector<std::int32_t> h_dense(kBdyRows * kDenseStride, -1);
    h_dense[0] = 0;
    h_dense[1] = 65536;
    h_dense[2] = static_cast<std::int32_t>(kBoundaryBlocks - 1u);
    h_dense[kDenseStride + 0] = 0;
    h_dense[kDenseStride + 1] = 65536;
    h_dense[kDenseStride + 2] = static_cast<std::int32_t>(kBoundaryBlocks - 1u);
    const std::uint32_t h_counts[kBdyRows] = {3u, 3u};

    shelf::bf16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    std::uint32_t *d_pos = nullptr, *d_slots = nullptr, *d_tables = nullptr, *d_counts = nullptr;
    std::int32_t* d_dense = nullptr;
    float *d_out_wmma = nullptr, *d_out_ref = nullptr;
    hipStream_t stream = nullptr;
    const std::size_t out_elems = static_cast<std::size_t>(kBdyRows) * kBdyQHeads * kHeadDim;
    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_k, k_pool.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_v, v_pool.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_pos, sizeof(positions)) == hipSuccess &&
          hipMalloc(&d_slots, sizeof(slots)) == hipSuccess &&
          hipMalloc(&d_tables, block_table.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_dense, h_dense.size() * sizeof(std::int32_t)) == hipSuccess &&
          hipMalloc(&d_counts, sizeof(h_counts)) == hipSuccess &&
          hipMalloc(&d_out_wmma, out_elems * sizeof(float)) == hipSuccess &&
          hipMalloc(&d_out_ref, out_elems * sizeof(float)) == hipSuccess &&
          hipStreamCreate(&stream) == hipSuccess,
          "262145 boundary alloc");

    check(hipMemcpyAsync(d_q, q.data(), q.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_k, k_pool.data(), k_pool.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_v, v_pool.data(), v_pool.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_pos, positions, sizeof(positions), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_slots, slots, sizeof(slots), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_tables, block_table.data(), block_table.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_dense, h_dense.data(), h_dense.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_counts, h_counts, sizeof(h_counts), hipMemcpyHostToDevice, stream) == hipSuccess,
          "262145 boundary copy");

    shelf::kernel::PagedAttentionCommonArgs args{};
    args.q = d_q;
    args.output = d_out_wmma;
    args.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
    args.q_row_stride = kBdyQHeads * kHeadDim;
    args.output_row_stride = kBdyQHeads * kHeadDim;
    args.row_sequence_slots = d_slots;
    args.row_positions = d_pos;
    args.block_tables = d_tables;
    args.block_table_stride = kBdyPages;
    args.max_sequences = 1u;
    args.rows = kBdyRows;
    args.layer = 0u;
    args.page_tokens = kPageTokens;
    args.num_pages = kPhysPages;
    args.num_attention_layers = 1u;
    args.q_heads = kBdyQHeads;
    args.kv_heads = kBdyKvHeads;
    args.head_dim = kHeadDim;
    args.elems_per_token = elems_per_token;
    args.elems_per_page = elems_per_page;
    args.elems_per_layer = elems_per_layer;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    args.block_mask = nullptr;
    args.mask_stride = 0u;
    args.mask_blocks = kBoundaryBlocks;
    args.mask_block_shift = kMaskShift;

    const shelf::kernel::QsaSparseDenseBlocks dense{d_dense, d_counts, kDenseStride};
    std::vector<float> got_wmma(out_elems, 0.0f);
    std::vector<float> got_ref(out_elems, 0.0f);
    check(hipMemsetAsync(d_out_wmma, 0, out_elems * sizeof(float), stream) == hipSuccess &&
          shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
              args, d_k, d_v, stream, kBdyQHeads / kBdyKvHeads, dense) == hipSuccess &&
          hipMemcpyAsync(got_wmma.data(), d_out_wmma, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess,
          "262145 boundary wmma launch");
    args.output = d_out_ref;
    check(hipMemsetAsync(d_out_ref, 0, out_elems * sizeof(float), stream) == hipSuccess &&
          shelf::kernel::launch_qsa_sparse_attention(
              args, d_k, d_v, nullptr, 1u, stream, kBdyQHeads / kBdyKvHeads, dense) == hipSuccess &&
          hipMemcpyAsync(got_ref.data(), d_out_ref, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess,
          "262145 boundary ref launch");
    const float diff = max_abs_diff(got_wmma, got_ref);
    const double cos = cosine_similarity(got_wmma, got_ref);
    check(cos >= 0.9999 && diff < 2.0e-2f, "262145 block boundary dense wmma matches scalar ref");

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_k));
    shelf::gpu::discard_cleanup_result(hipFree(d_v));
    shelf::gpu::discard_cleanup_result(hipFree(d_pos));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_tables));
    shelf::gpu::discard_cleanup_result(hipFree(d_dense));
    shelf::gpu::discard_cleanup_result(hipFree(d_counts));
    shelf::gpu::discard_cleanup_result(hipFree(d_out_wmma));
    shelf::gpu::discard_cleanup_result(hipFree(d_out_ref));
}

void run_union8_bf16_and_fp8(std::uint32_t q_per_kv) {
    constexpr std::uint32_t kUKvHeads = 2u;
    const std::uint32_t q_heads = kUKvHeads * q_per_kv;
    constexpr std::uint32_t kURows = 73u;
    constexpr std::uint32_t kUMaxSeq = 2u;
    constexpr std::uint32_t kUPages = 64u;
    constexpr std::uint32_t kUBlocks = kUPages * (kPageTokens / kRatio);
    constexpr std::uint32_t kUDenseStride = 48u;
    const std::uint32_t elems_per_token = kUKvHeads * kHeadDim;
    const std::uint32_t elems_per_page = kPageTokens * elems_per_token;
    const std::uint32_t elems_per_layer = kUPages * elems_per_page;

    std::mt19937 rng(20261209u + q_per_kv);
    const std::vector<shelf::bf16_t> q =
        random_bf16(static_cast<std::size_t>(kURows) * q_heads * kHeadDim, rng);
    const std::vector<shelf::bf16_t> k_pool = random_bf16(elems_per_layer, rng);
    const std::vector<shelf::bf16_t> v_pool = random_bf16(elems_per_layer, rng);

    std::vector<std::uint32_t> block_tables(kUMaxSeq * kUPages, 0u);
    for (std::uint32_t p = 0u; p < kUPages; ++p) {
        block_tables[p] = p;
        block_tables[kUPages + p] = kUPages - 1u - p;
    }

    std::vector<std::uint32_t> positions(kURows, 0u);
    std::vector<std::uint32_t> slots(kURows, 0u);
    std::vector<std::int32_t> h_dense(static_cast<std::size_t>(kURows) * kUDenseStride, -1);
    std::vector<std::uint32_t> h_counts(kURows, 0u);
    for (std::uint32_t r = 0u; r < kURows; ++r) {
        if (r == 5u) {
            slots[r] = 99u;
            positions[r] = 120u;
            continue;
        }
        if (r == 11u) {
            slots[r] = 0u;
            positions[r] = 63u;
            h_counts[r] = 0u;
            continue;
        }
        slots[r] = r >= 37u ? 1u : 0u;
        const std::uint32_t cluster = r % 4u;
        const std::uint32_t tail_mod = r % 4u;
        const std::uint32_t max_blk = 20u + cluster * 40u + (r % 16u);
        const std::uint32_t clamped_blk = std::min(max_blk, kUBlocks - 1u);
        positions[r] = clamped_blk * kRatio + tail_mod;
        std::uint32_t cnt = 0u;
        const std::uint32_t base = cluster * 32u;
        for (std::uint32_t j = 0u; j < 20u && cnt < kUDenseStride - 2u; ++j) {
            const std::uint32_t b = base + j * 2u;
            if (b < clamped_blk) {
                h_dense[static_cast<std::size_t>(r) * kUDenseStride + cnt++] =
                    static_cast<std::int32_t>(b);
            }
        }
        if ((r % 3u) != 0u && clamped_blk > 0u) {
            h_dense[static_cast<std::size_t>(r) * kUDenseStride + cnt++] =
                static_cast<std::int32_t>(clamped_blk);
        }
        h_counts[r] = cnt;
    }

    const std::size_t out_elems = static_cast<std::size_t>(kURows) * q_heads * kHeadDim;
    const std::uint64_t u_bytes =
        shelf::kernel::qsa_sparse_union8_scratch_bytes(kURows, kUKvHeads);

    shelf::bf16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    std::uint32_t *d_pos = nullptr, *d_slots = nullptr, *d_tables = nullptr, *d_counts = nullptr;
    std::int32_t* d_dense = nullptr;
    float *d_out = nullptr, *d_ref = nullptr;
    void* d_u_scratch = nullptr;
    hipStream_t stream = nullptr;

    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_k, k_pool.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_v, v_pool.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_pos, positions.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_slots, slots.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_tables, block_tables.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_dense, h_dense.size() * sizeof(std::int32_t)) == hipSuccess &&
          hipMalloc(&d_counts, h_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_out, out_elems * sizeof(float)) == hipSuccess &&
          hipMalloc(&d_ref, out_elems * sizeof(float)) == hipSuccess &&
          hipMalloc(&d_u_scratch, u_bytes) == hipSuccess &&
          hipStreamCreate(&stream) == hipSuccess,
          "union8 bf16 alloc");
    check(hipMemcpyAsync(d_q, q.data(), q.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_k, k_pool.data(), k_pool.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_v, v_pool.data(), v_pool.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_pos, positions.data(), positions.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_tables, block_tables.data(), block_tables.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_dense, h_dense.data(), h_dense.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_counts, h_counts.data(), h_counts.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess,
          "union8 bf16 copy");

    shelf::kernel::PagedAttentionCommonArgs args{};
    args.q = d_q;
    args.output = d_ref;
    args.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
    args.q_row_stride = q_heads * kHeadDim;
    args.output_row_stride = q_heads * kHeadDim;
    args.row_sequence_slots = d_slots;
    args.row_positions = d_pos;
    args.block_tables = d_tables;
    args.block_table_stride = kUPages;
    args.max_sequences = kUMaxSeq;
    args.rows = kURows;
    args.layer = 0u;
    args.page_tokens = kPageTokens;
    args.num_pages = kUPages;
    args.num_attention_layers = 1u;
    args.q_heads = q_heads;
    args.kv_heads = kUKvHeads;
    args.head_dim = kHeadDim;
    args.elems_per_token = elems_per_token;
    args.elems_per_page = elems_per_page;
    args.elems_per_layer = elems_per_layer;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    args.block_mask = nullptr;
    args.mask_stride = 0u;
    args.mask_blocks = kUBlocks;
    args.mask_block_shift = kMaskShift;

    std::vector<float> ref(out_elems, 0.0f);
    std::vector<float> got(out_elems, 0.0f);
    const shelf::kernel::QsaSparseDenseBlocks dense_ref{d_dense, d_counts, kUDenseStride};
    const shelf::kernel::QsaSparseDenseBlocks dense_u8{
        d_dense, d_counts, kUDenseStride, d_u_scratch, u_bytes};

    check(hipMemsetAsync(d_ref, 0, out_elems * sizeof(float), stream) == hipSuccess &&
          shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
              args, d_k, d_v, stream, q_per_kv, dense_ref) == hipSuccess &&
          hipMemcpyAsync(ref.data(), d_ref, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess,
          "union8 bf16 ref launch");
    args.output = d_out;
    check(hipMemsetAsync(d_out, 0, out_elems * sizeof(float), stream) == hipSuccess &&
          shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
              args, d_k, d_v, stream, q_per_kv, dense_u8) == hipSuccess &&
          hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess,
          "union8 bf16 launch");

    const float diff = max_abs_diff(got, ref);
    const double cos = cosine_similarity(got, ref);
    std::fprintf(stderr, "union8 bf16 q_per_kv=%u cos=%.7f max_abs=%.6f\n",
                 q_per_kv, cos, diff);
    check(cos >= 0.9999 && diff < 2.0e-2f, "union8 bf16 matches 1-wave32 ref");
    const std::size_t row_stride = static_cast<std::size_t>(q_heads) * kHeadDim;
    check(std::all_of(got.begin() + 5u * row_stride, got.begin() + 6u * row_stride,
                      [](float x) { return x == 0.0f; }),
          "union8 bf16 invalid slot stays zero");
    check(std::all_of(got.begin() + 11u * row_stride, got.begin() + 12u * row_stride,
                      [](float x) { return x == 0.0f; }),
          "union8 bf16 empty row stays zero");

    {
        std::vector<std::uint8_t> keys(k_pool.size()), values(v_pool.size());
        for (std::size_t i = 0; i < keys.size(); ++i) {
            keys[i] = k_pool[i].data & 0x8000u ? 0xB8u : 0x38u;
            values[i] = v_pool[i].data & 0x8000u ? 0xB8u : 0x38u;
        }
        std::vector<float> scales(keys.size() / kHeadDim);
        for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = 0.25f * (1u + i % 5u);
        float* d_scales = nullptr;
        check(hipMalloc(&d_scales, scales.size() * sizeof(float)) == hipSuccess &&
              hipMemcpyAsync(d_scales, scales.data(), scales.size() * sizeof(float),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_k, keys.data(), keys.size(), hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_v, values.data(), values.size(), hipMemcpyHostToDevice, stream) == hipSuccess,
              "stage scaled FP8 union inputs");
        for (bool use_union : {false, true}) {
            args.output = use_union ? d_out : d_ref;
            auto& result = use_union ? got : ref;
            check(shelf::kernel::launch_qsa_sparse_prefill_wmma_fp8(
                      args, reinterpret_cast<const std::uint8_t*>(d_k),
                      reinterpret_cast<const std::uint8_t*>(d_v), d_scales, d_scales,
                      stream, q_per_kv, use_union ? dense_u8 : dense_ref) == hipSuccess &&
                  hipMemcpyAsync(result.data(), args.output, result.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream) == hipSuccess &&
                  hipStreamSynchronize(stream) == hipSuccess, "read scaled FP8 union comparison");
        }
        check(cosine_similarity(got, ref) >= 0.9999 && max_abs_diff(got, ref) < 0.02f,
              "scaled FP8 union matches row-wise attention");
        shelf::gpu::discard_cleanup_result(hipFree(d_scales));
        check(hipMemcpyAsync(d_k, k_pool.data(), k_pool.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "restore BF16 keys");
    }

    {
        auto nf_v = v_pool;
        nf_v[elems_per_token].data = 0x7FC0u;
        nf_v[elems_per_token + 1u].data = 0x7F80u;
        auto nf_pos = positions;
        auto nf_slots = slots;
        auto nf_dense = h_dense;
        auto nf_counts = h_counts;
        for (std::uint32_t r = 0u; r < 16u; ++r) {
            nf_slots[r] = 0u;
            nf_pos[r] = (r == 0u) ? 0u : 2u;
            nf_dense[static_cast<std::size_t>(r) * kUDenseStride] = 0;
            nf_counts[r] = 1u;
        }
        auto nf_args = args;
        nf_args.rows = 16u;
        const std::size_t nf_elems = static_cast<std::size_t>(16u) * row_stride;
        std::vector<float> nf_got(nf_elems, 0.0f);
        check(hipMemcpyAsync(d_v, nf_v.data(), nf_v.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_pos, nf_pos.data(), nf_pos.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_slots, nf_slots.data(), nf_slots.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_dense, nf_dense.data(), nf_dense.size() * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_counts, nf_counts.data(), nf_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemsetAsync(d_out, 0, nf_elems * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  nf_args, d_k, d_v, stream, q_per_kv, dense_u8) == hipSuccess &&
              hipMemcpyAsync(nf_got.data(), d_out, nf_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "union8 bf16 nonfinite causal isolation launch");
        check(std::isfinite(nf_got[0]) && std::isfinite(nf_got[1]) &&
                  nf_got[0] == bf16_to_float(v_pool[0].data) &&
                  nf_got[1] == bf16_to_float(v_pool[1].data),
              "union8 bf16 future nonfinite V does not leak across shared tile");
        check(std::isnan(nf_got[row_stride]) && std::isinf(nf_got[row_stride + 1u]),
              "union8 bf16 visible nonfinite V is preserved");
    }

    if (q_per_kv == 8u) {
        constexpr std::uint32_t kOvRows = 16u;
        constexpr std::uint32_t kOvPages = 700u;
        constexpr std::uint32_t kOvBlocks = kOvPages * (kPageTokens / kRatio);
        constexpr std::uint32_t kOvStride = 320u;
        std::vector<std::uint32_t> ov_bt(kOvPages, 0u);
        for (std::uint32_t p = 0u; p < kOvPages; ++p) ov_bt[p] = p % kUPages;
        std::vector<std::uint32_t> ov_pos(kOvRows, kOvBlocks * kRatio - 1u);
        std::vector<std::uint32_t> ov_slots(kOvRows, 0u);
        std::vector<std::int32_t> ov_dense(static_cast<std::size_t>(kOvRows) * kOvStride, -1);
        std::vector<std::uint32_t> ov_counts(kOvRows, kOvStride);
        for (std::uint32_t r = 0u; r < kOvRows; ++r) {
            const std::uint32_t base = (r % 8u) * kOvStride;
            for (std::uint32_t j = 0u; j < kOvStride; ++j) {
                ov_dense[static_cast<std::size_t>(r) * kOvStride + j] =
                    static_cast<std::int32_t>(base + j);
            }
        }
        std::uint32_t *d_ov_bt = nullptr, *d_ov_pos = nullptr, *d_ov_slots = nullptr, *d_ov_cnt = nullptr;
        std::int32_t* d_ov_dense = nullptr;
        const std::size_t ov_out_elems = static_cast<std::size_t>(kOvRows) * row_stride;
        std::vector<float> ov_ref(ov_out_elems, 0.0f);
        std::vector<float> ov_got(ov_out_elems, 0.0f);
        check(hipMalloc(&d_ov_bt, ov_bt.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMalloc(&d_ov_pos, ov_pos.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMalloc(&d_ov_slots, ov_slots.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMalloc(&d_ov_dense, ov_dense.size() * sizeof(std::int32_t)) == hipSuccess &&
              hipMalloc(&d_ov_cnt, ov_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
              hipMemcpyAsync(d_v, v_pool.data(), v_pool.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_ov_bt, ov_bt.data(), ov_bt.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_ov_pos, ov_pos.data(), ov_pos.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_ov_slots, ov_slots.data(), ov_slots.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_ov_dense, ov_dense.data(), ov_dense.size() * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_ov_cnt, ov_counts.data(), ov_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess,
              "union8 overflow stage");
        auto ov_args = args;
        ov_args.rows = kOvRows;
        ov_args.row_positions = d_ov_pos;
        ov_args.row_sequence_slots = d_ov_slots;
        ov_args.block_tables = d_ov_bt;
        ov_args.block_table_stride = kOvPages;
        ov_args.mask_blocks = kOvBlocks;
        ov_args.output = d_ref;
        check(shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  ov_args, d_k, d_v, stream, q_per_kv,
                  shelf::kernel::QsaSparseDenseBlocks{d_ov_dense, d_ov_cnt, kOvStride}) ==
                  hipSuccess &&
              hipMemcpyAsync(ov_ref.data(), d_ref, ov_out_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess,
              "union8 overflow ref");
        ov_args.output = d_out;
        check(hipMemsetAsync(d_out, 0, ov_out_elems * sizeof(float), stream) == hipSuccess &&
              shelf::kernel::launch_qsa_sparse_prefill_wmma_bf16(
                  ov_args, d_k, d_v, stream, q_per_kv,
                  shelf::kernel::QsaSparseDenseBlocks{
                      d_ov_dense, d_ov_cnt, kOvStride, d_u_scratch, u_bytes}) == hipSuccess &&
              hipMemcpyAsync(ov_got.data(), d_out, ov_out_elems * sizeof(float),
                             hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess,
              "union8 overflow launch");
        check(cosine_similarity(ov_got, ov_ref) >= 0.9999 &&
                  max_abs_diff(ov_got, ov_ref) < 2.0e-2f,
              "union8 overflow tile matches the row-wise WMMA fallback");
        shelf::gpu::discard_cleanup_result(hipFree(d_ov_bt));
        shelf::gpu::discard_cleanup_result(hipFree(d_ov_pos));
        shelf::gpu::discard_cleanup_result(hipFree(d_ov_slots));
        shelf::gpu::discard_cleanup_result(hipFree(d_ov_dense));
        shelf::gpu::discard_cleanup_result(hipFree(d_ov_cnt));
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_k));
    shelf::gpu::discard_cleanup_result(hipFree(d_v));
    shelf::gpu::discard_cleanup_result(hipFree(d_pos));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_tables));
    shelf::gpu::discard_cleanup_result(hipFree(d_dense));
    shelf::gpu::discard_cleanup_result(hipFree(d_counts));
    shelf::gpu::discard_cleanup_result(hipFree(d_out));
    shelf::gpu::discard_cleanup_result(hipFree(d_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_u_scratch));
}

void run_union8_rotg4(std::uint32_t q_per_kv, std::uint8_t k_bits) {
    constexpr std::uint32_t kUKvHeads = 2u;
    const std::uint32_t q_heads = kUKvHeads * q_per_kv;
    constexpr std::uint32_t kURows = 67u;
    constexpr std::uint32_t kUMaxSeq = 2u;
    constexpr std::uint32_t kUPages = 32u;
    constexpr std::uint32_t kUTokensPerSeq = kUPages * kPageTokens;
    constexpr std::uint32_t kUBlocks = kUTokensPerSeq / kRatio;
    constexpr std::uint32_t kUDenseStride = 48u;
    const shelf::kernel::RotG4KVCacheFormat format{k_bits, 4u, 16u};
    const std::uint32_t elems_per_token = kUKvHeads * kHeadDim;
    const std::uint32_t elems_per_page = kPageTokens * elems_per_token;
    const std::uint32_t elems_per_layer = kUPages * elems_per_page;
    const std::uint32_t k_slot_bytes = shelf::kernel::rotg4_k_slot_bytes(format);
    const std::uint32_t v_slot_bytes = shelf::kernel::rotg4_v_slot_bytes(format);
    const std::uint64_t vecs_per_layer =
        static_cast<std::uint64_t>(kUPages) * kPageTokens * kUKvHeads;

    std::mt19937 rng(20261210u + q_per_kv * 17u + k_bits);
    std::vector<shelf::bf16_t> q =
        random_bf16(static_cast<std::size_t>(kURows) * q_heads * kHeadDim, rng);
    q[3u * q_heads * kHeadDim].data = shelf::f32_to_bf16_rne(0x1p24f);
    const std::vector<shelf::bf16_t> k_in =
        random_bf16(static_cast<std::size_t>(kUTokensPerSeq) * elems_per_token, rng);
    const std::vector<shelf::bf16_t> v_in =
        random_bf16(static_cast<std::size_t>(kUTokensPerSeq) * elems_per_token, rng);

    std::vector<std::uint32_t> block_tables(kUMaxSeq * kUPages, 0u);
    for (std::uint32_t p = 0u; p < kUPages; ++p) {
        block_tables[p] = p;
        block_tables[kUPages + p] = kUPages - 1u - p;
    }
    std::vector<std::uint32_t> page_sink_ids(kUPages, 0xFFFFFFFFu);
    page_sink_ids[0u] = 0u;

    std::vector<std::uint32_t> app_pos(kUTokensPerSeq);
    std::vector<std::uint32_t> app_slots(kUTokensPerSeq, 0u);
    for (std::uint32_t t = 0u; t < kUTokensPerSeq; ++t) app_pos[t] = t;

    std::vector<std::uint32_t> positions(kURows, 0u);
    std::vector<std::uint32_t> slots(kURows, 0u);
    std::vector<std::int32_t> h_dense(static_cast<std::size_t>(kURows) * kUDenseStride, -1);
    std::vector<std::uint32_t> h_counts(kURows, 0u);
    for (std::uint32_t r = 0u; r < kURows; ++r) {
        if (r == kURows - 2u) {
            slots[r] = 7u;
            positions[r] = kUTokensPerSeq - 1u;
            continue;
        }
        slots[r] = (r >= 37u) ? 1u : 0u;
        const std::uint32_t max_blk = std::min(16u + (r % 4u) * 24u + (r % 8u), kUBlocks - 1u);
        positions[r] = max_blk * kRatio + (r % 4u);
        std::uint32_t cnt = 0u;
        h_dense[static_cast<std::size_t>(r) * kUDenseStride + cnt++] = 0;
        h_dense[static_cast<std::size_t>(r) * kUDenseStride + cnt++] = 1;
        for (std::uint32_t b = 4u + (r % 3u); b < max_blk && cnt < kUDenseStride - 2u; b += 5u) {
            h_dense[static_cast<std::size_t>(r) * kUDenseStride + cnt++] =
                static_cast<std::int32_t>(b);
        }
        h_dense[static_cast<std::size_t>(r) * kUDenseStride + cnt++] =
            static_cast<std::int32_t>(max_blk);
        h_counts[r] = cnt;
    }

    const std::size_t out_elems = static_cast<std::size_t>(kURows) * q_heads * kHeadDim;
    const std::uint64_t u_bytes =
        shelf::kernel::qsa_sparse_union8_scratch_bytes(kURows, kUKvHeads);
    const std::uint64_t qr_bytes =
        shelf::kernel::qsa_sparse_union8_q_rot_bytes(kURows, q_heads);

    shelf::bf16_t *d_q = nullptr, *d_kin = nullptr, *d_vin = nullptr;
    std::uint8_t *d_kpool = nullptr, *d_vpool = nullptr;
    std::uint16_t *d_ksink = nullptr, *d_vsink = nullptr;
    std::uint32_t *d_pos = nullptr, *d_slots = nullptr, *d_tables = nullptr;
    std::uint32_t *d_apos = nullptr, *d_aslots = nullptr, *d_sink_ids = nullptr, *d_counts = nullptr;
    std::int32_t* d_dense = nullptr;
    float *d_out = nullptr, *d_ref = nullptr;
    void *d_u_scratch = nullptr, *d_qr_scratch = nullptr;
    hipStream_t stream = nullptr;

    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_kin, k_in.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_vin, v_in.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_kpool, vecs_per_layer * k_slot_bytes) == hipSuccess &&
          hipMalloc(&d_vpool, vecs_per_layer * v_slot_bytes) == hipSuccess &&
          hipMalloc(&d_ksink, kPageTokens * elems_per_token * sizeof(std::uint16_t)) == hipSuccess &&
          hipMalloc(&d_vsink, kPageTokens * elems_per_token * sizeof(std::uint16_t)) == hipSuccess &&
          hipMalloc(&d_pos, positions.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_slots, slots.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_tables, block_tables.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_apos, app_pos.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_aslots, app_slots.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_sink_ids, page_sink_ids.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_dense, h_dense.size() * sizeof(std::int32_t)) == hipSuccess &&
          hipMalloc(&d_counts, h_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_out, out_elems * sizeof(float)) == hipSuccess &&
          hipMalloc(&d_ref, out_elems * sizeof(float)) == hipSuccess &&
          hipMalloc(&d_u_scratch, u_bytes + qr_bytes) == hipSuccess &&
          hipMalloc(&d_qr_scratch, qr_bytes) == hipSuccess &&
          hipStreamCreate(&stream) == hipSuccess,
          "union8 rotg4 alloc");

    check(hipMemcpyAsync(d_q, q.data(), q.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_kin, k_in.data(), k_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_vin, v_in.data(), v_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_pos, positions.data(), positions.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_tables, block_tables.data(), block_tables.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_apos, app_pos.data(), app_pos.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_aslots, app_slots.data(), app_slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_sink_ids, page_sink_ids.data(), page_sink_ids.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_dense, h_dense.data(), h_dense.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_counts, h_counts.data(), h_counts.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess,
          "union8 rotg4 copy");

    shelf::kernel::KvAppendCommonArgs app{};
    app.k_input = d_kin;
    app.v_input = d_vin;
    app.k_row_stride = elems_per_token;
    app.v_row_stride = elems_per_token;
    app.row_sequence_slots = d_aslots;
    app.row_positions = d_apos;
    app.block_tables = d_tables;
    app.block_table_stride = kUPages;
    app.max_sequences = kUMaxSeq;
    app.rows = kUTokensPerSeq;
    app.layer = 0u;
    app.page_tokens = kPageTokens;
    app.num_pages = kUPages;
    app.num_attention_layers = 1u;
    app.kv_heads = kUKvHeads;
    app.head_dim = kHeadDim;
    app.elems_per_token = elems_per_token;
    app.elems_per_page = elems_per_page;
    app.elems_per_layer = elems_per_layer;
    check(shelf::kernel::launch_kv_append_rotg4(
              app, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, stream) == hipSuccess,
          "union8 rotg4 kv append");

    shelf::kernel::PagedAttentionCommonArgs args{};
    args.q = d_q;
    args.output = d_ref;
    args.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
    args.q_row_stride = q_heads * kHeadDim;
    args.output_row_stride = q_heads * kHeadDim;
    args.row_sequence_slots = d_slots;
    args.row_positions = d_pos;
    args.block_tables = d_tables;
    args.block_table_stride = kUPages;
    args.max_sequences = kUMaxSeq;
    args.rows = kURows;
    args.layer = 0u;
    args.page_tokens = kPageTokens;
    args.num_pages = kUPages;
    args.num_attention_layers = 1u;
    args.q_heads = q_heads;
    args.kv_heads = kUKvHeads;
    args.head_dim = kHeadDim;
    args.elems_per_token = elems_per_token;
    args.elems_per_page = elems_per_page;
    args.elems_per_layer = elems_per_layer;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    args.block_mask = nullptr;
    args.mask_stride = 0u;
    args.mask_blocks = kUBlocks;
    args.mask_block_shift = kMaskShift;

    std::vector<float> ref(out_elems, 0.0f);
    std::vector<float> got(out_elems, 0.0f);
    check(hipMemsetAsync(d_ref, 0, out_elems * sizeof(float), stream) == hipSuccess &&
          shelf::kernel::launch_qsa_sparse_prefill_wmma_rotg4(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, stream, q_per_kv,
              shelf::kernel::QsaSparseDenseBlocks{d_dense, d_counts, kUDenseStride}) == hipSuccess &&
          hipMemcpyAsync(ref.data(), d_ref, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess,
          "union8 rotg4 ref");
    args.output = d_out;
    const auto launch = [&](shelf::kernel::QsaSparseDenseBlocks workspace) {
        return shelf::kernel::launch_qsa_sparse_prefill_wmma_rotg4(
            args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
            1u, kPageTokens, format, stream, q_per_kv, workspace);
    };
    hipGraph_t graph = nullptr;
    hipGraphExec_t executable = nullptr;
    const shelf::kernel::QsaSparseDenseBlocks separate{
        d_dense, d_counts, kUDenseStride, d_u_scratch, u_bytes, d_qr_scratch, qr_bytes};
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess &&
          launch(separate) == hipSuccess && hipStreamEndCapture(stream, &graph) == hipSuccess &&
          hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0) == hipSuccess &&
          hipGraphLaunch(executable, stream) == hipSuccess &&
          hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess, "replay captured rotg4 attention");
    check(cosine_similarity(got, ref) >= 0.9999 && max_abs_diff(got, ref) < 5.0e-3f,
          "captured rotg4 union matches row-wise attention");
    if (executable) shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(executable));
    if (graph) shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));

    if (k_bits == 5u) {
        for (const auto capacity : {u_bytes - 1u, u_bytes, u_bytes + qr_bytes}) {
            auto shared = separate;
            shared.union_scratch_bytes = capacity;
            shared.q_rot_scratch = d_u_scratch;
            check(hipMemsetAsync(d_out, 0xff, out_elems * sizeof(float), stream) == hipSuccess &&
                  launch(shared) == hipSuccess &&
                  hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                                 hipMemcpyDeviceToHost, stream) == hipSuccess &&
                  hipStreamSynchronize(stream) == hipSuccess &&
                  cosine_similarity(got, ref) >= 0.9999 && max_abs_diff(got, ref) < 5.0e-3f,
                  "rotg4 overlapping workspaces respect capacity and preserve output");
        }
    }

    if (q_per_kv == 8u) {
        args.rows = 16u;
        for (std::uint32_t r = 0u; r < args.rows; ++r) {
            slots[r] = 0u;
            positions[r] = 31u;
            h_counts[r] = 4u;
            for (std::uint32_t b = 0u; b < 4u; ++b)
                h_dense[static_cast<std::size_t>(r) * kUDenseStride + b] = 2u * b + (r & 1u);
        }
        check(hipMemcpyAsync(d_pos, positions.data(), args.rows * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_slots, slots.data(), args.rows * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_counts, h_counts.data(), args.rows * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess &&
              hipMemcpyAsync(d_dense, h_dense.data(), args.rows * kUDenseStride * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess,
              "stage interleaved initial blocks");
        const std::size_t count = static_cast<std::size_t>(args.rows) * args.output_row_stride;
        for (bool use_union : {false, true}) {
            args.output = use_union ? d_out : d_ref;
            auto& result = use_union ? got : ref;
            result.resize(count);
            check(launch(use_union ? separate : shelf::kernel::QsaSparseDenseBlocks{
                      d_dense, d_counts, kUDenseStride}) == hipSuccess &&
                  hipMemcpyAsync(result.data(), args.output, count * sizeof(float),
                                 hipMemcpyDeviceToHost, stream) == hipSuccess &&
                  hipStreamSynchronize(stream) == hipSuccess, "read interleaved softmax output");
        }
        const std::size_t first = 8u * args.output_row_stride;
        bool close = true;
        for (std::size_t i = first; i < count; ++i)
            close &= std::abs(got[i] - ref[i]) < 2.0e-6f;
        check(close, "interleaved rows use their own initial softmax maximum");
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_kin));
    shelf::gpu::discard_cleanup_result(hipFree(d_vin));
    shelf::gpu::discard_cleanup_result(hipFree(d_kpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_vpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_ksink));
    shelf::gpu::discard_cleanup_result(hipFree(d_vsink));
    shelf::gpu::discard_cleanup_result(hipFree(d_pos));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_tables));
    shelf::gpu::discard_cleanup_result(hipFree(d_apos));
    shelf::gpu::discard_cleanup_result(hipFree(d_aslots));
    shelf::gpu::discard_cleanup_result(hipFree(d_sink_ids));
    shelf::gpu::discard_cleanup_result(hipFree(d_dense));
    shelf::gpu::discard_cleanup_result(hipFree(d_counts));
    shelf::gpu::discard_cleanup_result(hipFree(d_out));
    shelf::gpu::discard_cleanup_result(hipFree(d_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_u_scratch));
    shelf::gpu::discard_cleanup_result(hipFree(d_qr_scratch));
}

void run_union8_rotg4_large_and_long() {
    constexpr std::uint32_t kUKvHeads = 1u;
    constexpr std::uint32_t kQPerKv = 8u;
    constexpr std::uint32_t kQHeads = kUKvHeads * kQPerKv;
    constexpr std::uint32_t kURows = 27u;
    constexpr std::uint32_t kPhysPages = 512u;
    constexpr std::uint32_t kLogicalPages = 8192u;
    constexpr std::uint32_t kLogicalBlocks = kLogicalPages * (kPageTokens / kRatio);
    constexpr std::uint32_t kPhysTokens = kPhysPages * kPageTokens;
    constexpr std::uint32_t kDenseStride = 320u;
    const std::uint32_t elems_per_token = kUKvHeads * kHeadDim;
    const std::uint32_t elems_per_page = kPageTokens * elems_per_token;
    const std::uint32_t elems_per_layer = kPhysPages * elems_per_page;
    const shelf::kernel::RotG4KVCacheFormat format{4u, 4u, 16u};
    const std::uint32_t k_slot_bytes = shelf::kernel::rotg4_k_slot_bytes(format);
    const std::uint32_t v_slot_bytes = shelf::kernel::rotg4_v_slot_bytes(format);
    const std::size_t vecs_per_layer =
        static_cast<std::size_t>(kPhysPages) * kPageTokens * kUKvHeads;

    std::mt19937 rng(20261215u);
    const std::vector<shelf::bf16_t> q =
        random_bf16(static_cast<std::size_t>(kURows) * kQHeads * kHeadDim, rng);
    std::vector<shelf::bf16_t> k_in =
        random_bf16(static_cast<std::size_t>(kPhysTokens) * elems_per_token, rng);
    std::vector<shelf::bf16_t> v_in =
        random_bf16(static_cast<std::size_t>(kPhysTokens) * elems_per_token, rng);
    for (std::uint32_t t = 64u; t < 128u; t += 4u) {
        const std::size_t base = static_cast<std::size_t>(t) * elems_per_token;
        k_in[base].data = shelf::f32_to_bf16_rne(24.0f);
        v_in[base + 1u].data = shelf::f32_to_bf16_rne(-24.0f);
    }

    std::vector<std::uint32_t> block_tables(kLogicalPages, 0u);
    for (std::uint32_t p = 0u; p < kLogicalPages; ++p) block_tables[p] = p % kPhysPages;
    std::vector<std::uint32_t> app_pos(kPhysTokens, 0u);
    std::vector<std::uint32_t> app_slots(kPhysTokens, 0u);
    for (std::uint32_t t = 0u; t < kPhysTokens; ++t) app_pos[t] = t;
    std::vector<std::uint32_t> page_sink_ids(kPhysPages, 0xFFFFFFFFu);
    page_sink_ids[0] = 0u;

    std::vector<std::uint32_t> positions(kURows, 0u);
    std::vector<std::uint32_t> slots(kURows, 0u);
    std::vector<std::int32_t> h_dense(static_cast<std::size_t>(kURows) * kDenseStride, -1);
    std::vector<std::uint32_t> h_counts(kURows, 0u);

    for (std::uint32_t r = 0u; r < 16u; ++r) {
        positions[r] = r < 8u ? 16383u : 131071u;
        std::uint32_t cnt = 0u;
        for (std::uint32_t s = 0u; s < 8u; ++s) {
            h_dense[static_cast<std::size_t>(r) * kDenseStride + cnt++] = static_cast<std::int32_t>(s);
        }
        const std::uint32_t start = (r < 8u ? 8u : 24000u) + (r % 8u) * 255u;
        for (std::uint32_t j = 0u; j < 255u; ++j) {
            h_dense[static_cast<std::size_t>(r) * kDenseStride + cnt++] =
                static_cast<std::int32_t>(start + j);
        }
        if (r == 15u) h_dense[static_cast<std::size_t>(r) * kDenseStride + cnt++] = 30000;
        h_counts[r] = cnt;
    }
    for (std::uint32_t r = 16u; r < 24u; ++r) {
        positions[r] = (r == 16u) ? 511u : (r == 17u ? 16381u : 131069u);
        std::uint32_t cnt = 0u;
        for (std::uint32_t j = 0u; j < 32u; ++j) {
            h_dense[static_cast<std::size_t>(r) * kDenseStride + cnt++] =
                static_cast<std::int32_t>(j * 3u + (r - 16u));
        }
        const auto last_block = static_cast<std::int32_t>(positions[r] / kRatio);
        h_dense[static_cast<std::size_t>(r) * kDenseStride + cnt++] = last_block;
        h_dense[static_cast<std::size_t>(r) * kDenseStride + cnt++] = last_block + 1;
        h_counts[r] = cnt;
    }

    const std::size_t out_elems = static_cast<std::size_t>(kURows) * kQHeads * kHeadDim;
    const std::uint64_t u_bytes =
        shelf::kernel::qsa_sparse_union8_scratch_bytes(kURows, kUKvHeads);
    const std::uint64_t qr_bytes =
        shelf::kernel::qsa_sparse_union8_q_rot_bytes(kURows, kQHeads);

    shelf::bf16_t *d_q = nullptr, *d_kin = nullptr, *d_vin = nullptr;
    std::uint8_t *d_kpool = nullptr, *d_vpool = nullptr;
    std::uint16_t *d_ksink = nullptr, *d_vsink = nullptr;
    std::uint32_t *d_pos = nullptr, *d_slots = nullptr, *d_tables = nullptr;
    std::uint32_t *d_apos = nullptr, *d_aslots = nullptr, *d_sink_ids = nullptr, *d_counts = nullptr;
    std::int32_t* d_dense = nullptr;
    float *d_out = nullptr, *d_ref = nullptr;
    void *d_u_scratch = nullptr, *d_qr_scratch = nullptr;
    hipStream_t stream = nullptr;

    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_kin, k_in.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_vin, v_in.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
          hipMalloc(&d_kpool, vecs_per_layer * k_slot_bytes) == hipSuccess &&
          hipMalloc(&d_vpool, vecs_per_layer * v_slot_bytes) == hipSuccess &&
          hipMalloc(&d_ksink, kPageTokens * elems_per_token * sizeof(std::uint16_t)) == hipSuccess &&
          hipMalloc(&d_vsink, kPageTokens * elems_per_token * sizeof(std::uint16_t)) == hipSuccess &&
          hipMalloc(&d_pos, positions.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_slots, slots.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_tables, block_tables.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_apos, app_pos.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_aslots, app_slots.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_sink_ids, page_sink_ids.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_dense, h_dense.size() * sizeof(std::int32_t)) == hipSuccess &&
          hipMalloc(&d_counts, h_counts.size() * sizeof(std::uint32_t)) == hipSuccess &&
          hipMalloc(&d_out, out_elems * sizeof(float)) == hipSuccess &&
          hipMalloc(&d_ref, out_elems * sizeof(float)) == hipSuccess &&
          hipMalloc(&d_u_scratch, u_bytes) == hipSuccess &&
          hipMalloc(&d_qr_scratch, qr_bytes) == hipSuccess &&
          hipStreamCreate(&stream) == hipSuccess,
          "union8 rotg4 large/long alloc");

    check(hipMemcpyAsync(d_q, q.data(), q.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_kin, k_in.data(), k_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_vin, v_in.data(), v_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_pos, positions.data(), positions.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_tables, block_tables.data(), block_tables.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_apos, app_pos.data(), app_pos.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_aslots, app_slots.data(), app_slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_sink_ids, page_sink_ids.data(), page_sink_ids.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_dense, h_dense.data(), h_dense.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream) == hipSuccess &&
          hipMemcpyAsync(d_counts, h_counts.data(), h_counts.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream) == hipSuccess,
          "union8 rotg4 large/long copy");

    shelf::kernel::KvAppendCommonArgs app{};
    app.k_input = d_kin;
    app.v_input = d_vin;
    app.k_row_stride = elems_per_token;
    app.v_row_stride = elems_per_token;
    app.row_sequence_slots = d_aslots;
    app.row_positions = d_apos;
    app.block_tables = d_tables;
    app.block_table_stride = kLogicalPages;
    app.max_sequences = 1u;
    app.rows = kPhysTokens;
    app.layer = 0u;
    app.page_tokens = kPageTokens;
    app.num_pages = kPhysPages;
    app.num_attention_layers = 1u;
    app.kv_heads = kUKvHeads;
    app.head_dim = kHeadDim;
    app.elems_per_token = elems_per_token;
    app.elems_per_page = elems_per_page;
    app.elems_per_layer = elems_per_layer;
    check(shelf::kernel::launch_kv_append_rotg4(
              app, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, stream) == hipSuccess,
          "union8 rotg4 large/long kv append");

    shelf::kernel::PagedAttentionCommonArgs args{};
    args.q = d_q;
    args.output = d_ref;
    args.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
    args.q_row_stride = kQHeads * kHeadDim;
    args.output_row_stride = kQHeads * kHeadDim;
    args.row_sequence_slots = d_slots;
    args.row_positions = d_pos;
    args.block_tables = d_tables;
    args.block_table_stride = kLogicalPages;
    args.max_sequences = 1u;
    args.rows = kURows;
    args.layer = 0u;
    args.page_tokens = kPageTokens;
    args.num_pages = kPhysPages;
    args.num_attention_layers = 1u;
    args.q_heads = kQHeads;
    args.kv_heads = kUKvHeads;
    args.head_dim = kHeadDim;
    args.elems_per_token = elems_per_token;
    args.elems_per_page = elems_per_page;
    args.elems_per_layer = elems_per_layer;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    args.block_mask = nullptr;
    args.mask_stride = 0u;
    args.mask_blocks = kLogicalBlocks;
    args.mask_block_shift = kMaskShift;

    std::vector<float> ref(out_elems, 0.0f);
    std::vector<float> got(out_elems, 0.0f);
    std::vector<std::int32_t> tile_lens(4u, -2);
    check(hipMemsetAsync(d_ref, 0, out_elems * sizeof(float), stream) == hipSuccess &&
          shelf::kernel::launch_qsa_sparse_prefill_wmma_rotg4(
              args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
              1u, kPageTokens, format, stream, kQPerKv,
              shelf::kernel::QsaSparseDenseBlocks{d_dense, d_counts, kDenseStride}) == hipSuccess &&
          hipMemcpyAsync(ref.data(), d_ref, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost, stream) == hipSuccess,
          "union8 rotg4 large/long ref");

    args.output = d_out;
    const shelf::kernel::QsaSparseDenseBlocks dense{
        d_dense, d_counts, kDenseStride, d_u_scratch, u_bytes, d_qr_scratch, qr_bytes};
    auto run_union = [&]() {
        return hipMemsetAsync(d_out, 0xff, out_elems * sizeof(float), stream) == hipSuccess &&
               shelf::kernel::launch_qsa_sparse_prefill_wmma_rotg4(
                   args, d_kpool, d_vpool, d_ksink, d_vsink, d_sink_ids,
                   1u, kPageTokens, format, stream, kQPerKv, dense) == hipSuccess &&
               hipMemcpyAsync(got.data(), d_out, out_elems * sizeof(float),
                              hipMemcpyDeviceToHost, stream) == hipSuccess &&
               hipMemcpyAsync(tile_lens.data(), d_u_scratch, tile_lens.size() * sizeof(std::int32_t),
                              hipMemcpyDeviceToHost, stream) == hipSuccess &&
               hipStreamSynchronize(stream) == hipSuccess;
    };
    check(run_union(), "union8 rotg4 large/long union");
    check(tile_lens[0] == 2048 && tile_lens[1] == -1 && tile_lens[2] > 0 && tile_lens[3] == 0,
          "union8 rotg4 capacity, overflow, partial block and empty tail");
    check(cosine_similarity(got, ref) >= 0.9999 && max_abs_diff(got, ref) < 5.0e-3f,
          "union8 rotg4 large/long parity matches row-wise ref");
    const auto row_width = kQHeads * kHeadDim;
    check(std::equal(got.begin() + 8u * row_width, got.begin() + 16u * row_width,
                     ref.begin() + 8u * row_width), "union8 rotg4 overflow matches row-wise fallback exactly");
    check(std::all_of(got.begin() + 24u * row_width, got.end(), [](float x) { return x == 0.0f; }),
          "empty union8 tile clears every live output");
    const auto first = got;
    check(run_union() && std::memcmp(first.data(), got.data(), out_elems * sizeof(float)) == 0,
          "union8 rotg4 rerun is bitwise deterministic");

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_kin));
    shelf::gpu::discard_cleanup_result(hipFree(d_vin));
    shelf::gpu::discard_cleanup_result(hipFree(d_kpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_vpool));
    shelf::gpu::discard_cleanup_result(hipFree(d_ksink));
    shelf::gpu::discard_cleanup_result(hipFree(d_vsink));
    shelf::gpu::discard_cleanup_result(hipFree(d_pos));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_tables));
    shelf::gpu::discard_cleanup_result(hipFree(d_apos));
    shelf::gpu::discard_cleanup_result(hipFree(d_aslots));
    shelf::gpu::discard_cleanup_result(hipFree(d_sink_ids));
    shelf::gpu::discard_cleanup_result(hipFree(d_dense));
    shelf::gpu::discard_cleanup_result(hipFree(d_counts));
    shelf::gpu::discard_cleanup_result(hipFree(d_out));
    shelf::gpu::discard_cleanup_result(hipFree(d_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_u_scratch));
    shelf::gpu::discard_cleanup_result(hipFree(d_qr_scratch));
}

int main() {
    run(24u);
    run(32u);
    run(48u);
    run_rotg4(24u, 4u, 3u);
    run_rotg4(32u, 4u);
    run_rotg4(48u, 4u);
    run_rotg4(32u, 5u);
    run_rotg4_long_context(16384u);
    run_rotg4_long_context(32771u);
    run_rotg4_long_context(131072u);
    run_dense_262145_boundary();
    run_union8_bf16_and_fp8(6u);
    run_union8_bf16_and_fp8(8u);
    run_union8_rotg4(6u, 4u);
    run_union8_rotg4(8u, 4u);
    run_union8_rotg4(8u, 5u);
    run_union8_rotg4_large_and_long();
    return failures == 0 ? 0 : 1;
}
