#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/qsa.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    } else {
        std::fprintf(stderr, "ok: %s\n", what.c_str());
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

std::vector<std::int32_t> reference_select(const std::vector<float>& scores,
                                           std::uint32_t visible, std::uint32_t top_k) {
    std::vector<std::uint32_t> order(visible);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    const std::uint32_t take = std::min<std::uint32_t>(visible, top_k);
    std::vector<std::int32_t> selected(take);
    for (std::uint32_t i = 0; i < take; ++i) selected[i] = static_cast<std::int32_t>(order[i]);
    return selected;
}

std::vector<std::int32_t> selected_row(const std::vector<std::int32_t>& values,
                                       std::uint32_t row, std::uint32_t top_k) {
    std::vector<std::int32_t> out;
    for (std::uint32_t i = 0; i < top_k; ++i) {
        const std::int32_t value = values[static_cast<std::size_t>(row) * top_k + i];
        if (value >= 0) out.push_back(value);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::uint32_t mask_bit(const std::vector<std::uint8_t>& mask, std::uint32_t row_stride_bytes,
                       std::uint32_t row, std::uint32_t block) {
    const std::size_t byte = static_cast<std::size_t>(row) * row_stride_bytes + (block >> 3u);
    return (mask[byte] >> (block & 7u)) & 1u;
}

struct Scenario {
    const char* label;
    std::uint32_t blocks;
    std::uint32_t compress;
    std::uint32_t heads;
    std::uint32_t top_k;
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> row_slots;
    std::uint32_t max_sequences;
};

std::vector<float> reference_scores(const std::vector<shelf::bf16_t>& q,
                                    const std::vector<shelf::bf16_t>& pooled,
                                    const Scenario& s, std::uint32_t row,
                                    std::uint32_t visible) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(shelf::kernel::kQsaHeadDim));
    std::vector<float> scores(visible, 0.0f);
    for (std::uint32_t block = 0; block < visible; ++block) {
        const shelf::bf16_t* key =
            &pooled[static_cast<std::size_t>(s.row_slots[row]) * 2u * s.blocks *
                        shelf::kernel::kQsaHeadDim +
                    static_cast<std::size_t>(1u) * s.blocks * shelf::kernel::kQsaHeadDim +
                    static_cast<std::size_t>(block) * shelf::kernel::kQsaHeadDim];
        float total = 0.0f;
        for (std::uint32_t head = 0; head < s.heads; ++head) {
            const shelf::bf16_t* query =
                &q[static_cast<std::size_t>(row) * s.heads * shelf::kernel::kQsaHeadDim +
                   static_cast<std::size_t>(head) * shelf::kernel::kQsaHeadDim];
            float dot = 0.0f;
            for (std::uint32_t d = 0; d < shelf::kernel::kQsaHeadDim; ++d) {
                dot += bf16_to_float(query[d].data) * bf16_to_float(key[d].data);
            }
            total += std::max(dot, 0.0f);
        }
        scores[block] = total * scale;
    }
    return scores;
}

void run_scenario(const Scenario& s, bool split = false, std::uint32_t tiles = 1u) {
    constexpr std::uint32_t kHeadDim = shelf::kernel::kQsaHeadDim;
    constexpr std::uint32_t kStates = 2u;
    constexpr std::uint32_t kPooledState = 1u;
    const std::uint32_t rows = static_cast<std::uint32_t>(s.positions.size());
    const std::uint32_t mask_row_bytes = ((s.blocks + 31u) / 32u) * 4u;
    std::uint32_t half = shelf::kernel::kQsaSelectChunk;
    while (half < s.top_k) half <<= 1u;
    const std::uint32_t state_count = half * 2u;
    const std::string label = std::string(s.label) + (split ? " [split]" : "");

    std::mt19937 rng(20261106u);
    const auto q = random_bf16(rows * s.heads * kHeadDim, rng);
    const auto pooled = random_bf16(s.max_sequences * kStates * s.blocks * kHeadDim, rng);

    void* d_q = nullptr;
    void* d_pooled = nullptr;
    void* d_positions = nullptr;
    void* d_slots = nullptr;
    void* d_selected = nullptr;
    void* d_mask = nullptr;
    void* d_scores = nullptr;
    void* d_state_scores = nullptr;
    void* d_state_indices = nullptr;
    void* d_dense_blocks = nullptr;
    void* d_dense_counts = nullptr;
    const std::uint32_t dense_stride = ((s.top_k + 1u) + 3u) & ~3u;
    bool ok = hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_pooled, pooled.size() * sizeof(shelf::bf16_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_positions, s.positions.size() * sizeof(std::uint32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_slots, s.row_slots.size() * sizeof(std::uint32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_selected, rows * s.top_k * sizeof(std::int32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_mask, rows * mask_row_bytes) == hipSuccess;
    if (split) {
        const std::uint32_t score_stride =
            tiles == 1u ? std::max(s.blocks, shelf::kernel::kQsaScoreBlockTile)
                        : shelf::kernel::kQsaScoreBlockTile;
        ok = ok && hipMalloc(&d_scores,
                             static_cast<std::size_t>(rows) *
                                 score_stride * sizeof(float)) == hipSuccess;
        ok = ok && hipMalloc(&d_state_scores,
                             static_cast<std::size_t>(rows) * state_count * sizeof(float)) == hipSuccess;
        ok = ok && hipMalloc(&d_state_indices,
                             static_cast<std::size_t>(rows) * state_count * sizeof(std::int32_t)) == hipSuccess;
        ok = ok && hipMalloc(&d_dense_blocks,
                             static_cast<std::size_t>(rows) * dense_stride * sizeof(std::int32_t)) ==
                       hipSuccess;
        ok = ok && hipMalloc(&d_dense_counts, rows * sizeof(std::uint32_t)) == hipSuccess;
    }
    ok = ok && hipMemcpy(d_q, q.data(), q.size() * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemcpy(d_pooled, pooled.data(), pooled.size() * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemcpy(d_positions, s.positions.data(), s.positions.size() * sizeof(std::uint32_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemcpy(d_slots, s.row_slots.data(),
                         s.row_slots.size() * sizeof(std::uint32_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemset(d_mask, 0, rows * mask_row_bytes) == hipSuccess;
    check(ok, label + ": device setup");
    if (!ok) {
        shelf::gpu::discard_cleanup_result(hipFree(d_q));
        shelf::gpu::discard_cleanup_result(hipFree(d_pooled));
        shelf::gpu::discard_cleanup_result(hipFree(d_positions));
        shelf::gpu::discard_cleanup_result(hipFree(d_slots));
        shelf::gpu::discard_cleanup_result(hipFree(d_selected));
        shelf::gpu::discard_cleanup_result(hipFree(d_mask));
        shelf::gpu::discard_cleanup_result(hipFree(d_scores));
        shelf::gpu::discard_cleanup_result(hipFree(d_state_scores));
        shelf::gpu::discard_cleanup_result(hipFree(d_state_indices));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_blocks));
        shelf::gpu::discard_cleanup_result(hipFree(d_dense_counts));
        return;
    }

    shelf::kernel::QsaSelectBatchArgs args;
    args.q = static_cast<const shelf::bf16_t*>(d_q);
    args.pooled_base = static_cast<const shelf::bf16_t*>(d_pooled);
    args.selected = static_cast<std::int32_t*>(d_selected);
    args.block_mask = static_cast<std::uint8_t*>(d_mask);
    args.row_sequence_slots = static_cast<const std::uint32_t*>(d_slots);
    args.positions = static_cast<const std::uint32_t*>(d_positions);
    args.rows = rows;
    args.blocks = s.blocks;
    args.n_heads = s.heads;
    args.head_dim = kHeadDim;
    args.compress_ratio = s.compress;
    args.state_index = kPooledState;
    args.max_sequences = s.max_sequences;
    args.top_k = s.top_k;
    args.q_row_stride = s.heads * kHeadDim;
    args.selected_row_stride = s.top_k;
    args.mask_row_bytes = mask_row_bytes;
    args.pooled_slot_stride = static_cast<std::uint64_t>(kStates) * s.blocks * kHeadDim;
    args.pooled_layer_stride = static_cast<std::uint64_t>(s.blocks) * kHeadDim;
    args.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    auto run_kernel = [&]() -> hipError_t {
        if (!split) return shelf::kernel::launch_qsa_select_batch(args, nullptr);
        if (s.heads != 4u) return hipErrorInvalidValue;
        shelf::kernel::QsaScoreArgs sa;
        sa.q = static_cast<const shelf::bf16_t*>(d_q);
        sa.pooled_base = static_cast<const shelf::bf16_t*>(d_pooled);
        sa.scores = static_cast<float*>(d_scores);
        sa.row_sequence_slots = static_cast<const std::uint32_t*>(d_slots);
        sa.rows = rows;
        sa.row_begin = 0u;
        sa.block_begin = 0u;
        sa.blocks = s.blocks;
        const std::uint32_t score_stride =
            tiles == 1u ? std::max(s.blocks, shelf::kernel::kQsaScoreBlockTile)
                        : shelf::kernel::kQsaScoreBlockTile;
        sa.score_row_stride = score_stride;
        sa.n_heads = s.heads;
        sa.head_dim = kHeadDim;
        sa.compress_ratio = s.compress;
        sa.state_index = kPooledState;
        sa.max_sequences = s.max_sequences;
        sa.q_row_stride = s.heads * kHeadDim;
        sa.pooled_slot_stride = static_cast<std::uint64_t>(kStates) * s.blocks * kHeadDim;
        sa.pooled_layer_stride = static_cast<std::uint64_t>(s.blocks) * kHeadDim;
        sa.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        shelf::kernel::QsaTopkArgs ta;
        ta.scores = static_cast<const float*>(d_scores);
        ta.state_scores = static_cast<float*>(d_state_scores);
        ta.state_indices = static_cast<std::int32_t*>(d_state_indices);
        ta.block_mask = static_cast<std::uint8_t*>(d_mask);
        ta.selected = static_cast<std::int32_t*>(d_selected);
        ta.positions = static_cast<const std::uint32_t*>(d_positions);
        ta.rows = rows;
        ta.block_begin = 0u;
        ta.block_count = s.blocks;
        ta.score_row_stride = score_stride;
        ta.blocks = s.blocks;
        ta.compress_ratio = s.compress;
        ta.top_k = s.top_k;
        ta.mask_row_bytes = mask_row_bytes;
        ta.selected_row_stride = s.top_k;
        ta.dense_blocks = static_cast<std::int32_t*>(d_dense_blocks);
        ta.dense_counts = static_cast<std::uint32_t*>(d_dense_counts);
        ta.dense_row_stride = dense_stride;
        ta.first = 1u;
        ta.last = 1u;
        if (tiles == 1u) {
            sa.block_begin = 0u;
            sa.blocks = s.blocks;
            hipError_t error = shelf::kernel::launch_qsa_score_wmma(sa, nullptr);
            if (error != hipSuccess) return error;
            return shelf::kernel::launch_qsa_topk_single_pass(ta, nullptr);
        }
        const std::uint32_t tile_blocks = (s.blocks + tiles - 1u) / tiles;
        for (std::uint32_t begin = 0u; begin < s.blocks; begin += tile_blocks) {
            const std::uint32_t count = std::min(tile_blocks, s.blocks - begin);
            sa.block_begin = begin;
            sa.blocks = count;
            hipError_t error = shelf::kernel::launch_qsa_score_wmma(sa, nullptr);
            if (error != hipSuccess) return error;
            ta.block_begin = begin;
            ta.block_count = count;
            ta.first = begin == 0u ? 1u : 0u;
            ta.last = begin + count >= s.blocks ? 1u : 0u;
            error = shelf::kernel::launch_qsa_topk(ta, nullptr);
            if (error != hipSuccess) return error;
        }
        return hipSuccess;
    };
    check(run_kernel() == hipSuccess, label + ": select launch");
    check(hipDeviceSynchronize() == hipSuccess, label + ": select sync");

    std::vector<std::int32_t> got_selected(rows * s.top_k, -2);
    std::vector<std::uint8_t> got_mask(rows * mask_row_bytes, 0u);
    std::vector<std::int32_t> got_dense(static_cast<std::size_t>(rows) * dense_stride, -2);
    std::vector<std::uint32_t> got_dense_counts(rows, 0u);
    ok = hipMemcpy(got_selected.data(), d_selected, got_selected.size() * sizeof(std::int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
    ok = ok && hipMemcpy(got_mask.data(), d_mask, got_mask.size(),
                         hipMemcpyDeviceToHost) == hipSuccess;
    if (split) {
        ok = ok && hipMemcpy(got_dense.data(), d_dense_blocks,
                             got_dense.size() * sizeof(std::int32_t),
                             hipMemcpyDeviceToHost) == hipSuccess;
        ok = ok && hipMemcpy(got_dense_counts.data(), d_dense_counts,
                             got_dense_counts.size() * sizeof(std::uint32_t),
                             hipMemcpyDeviceToHost) == hipSuccess;
    }
    check(ok, label + ": read back");

    for (std::uint32_t row = 0; row < rows; ++row) {
        const std::uint32_t visible =
            std::min<std::uint32_t>(s.blocks, (s.positions[row] + 1u) / s.compress);
        if (s.row_slots[row] >= s.max_sequences) {
            check(std::all_of(got_selected.begin() + row * s.top_k,
                              got_selected.begin() + (row + 1u) * s.top_k,
                              [](std::int32_t v) { return v == -1; }),
                  label + ": row " + std::to_string(row) +
                      " with an invalid slot selects nothing");
            bool clear = true;
            for (std::uint32_t b = 0; b < mask_row_bytes * 8u; ++b) {
                if (mask_bit(got_mask, mask_row_bytes, row, b) != 0u) clear = false;
            }
            check(clear, label + ": row " + std::to_string(row) +
                             " with an invalid slot leaves the bitmap clear");
            continue;
        }
        const auto scores = reference_scores(q, pooled, s, row, visible);
        auto want = reference_select(scores, visible, s.top_k);
        std::sort(want.begin(), want.end());
        const auto got = selected_row(got_selected, row, s.top_k);
        check(got == want, label + ": row " + std::to_string(row) +
                               " visible " + std::to_string(visible) +
                               " matches the CPU reference top-k");

        const std::uint32_t take = std::min<std::uint32_t>(visible, s.top_k);
        std::uint32_t padding = 0u;
        for (std::uint32_t i = 0; i < s.top_k; ++i) {
            if (got_selected[row * s.top_k + i] == -1) ++padding;
        }
        check(padding == s.top_k - take,
              label + ": row " + std::to_string(row) +
                  " pads unused entries with -1");

        const std::uint32_t tail = (s.positions[row] + 1u) / s.compress;
        std::vector<std::int32_t> visible_blocks = want;
        if (tail < s.blocks) visible_blocks.push_back(static_cast<std::int32_t>(tail));
        std::sort(visible_blocks.begin(), visible_blocks.end());
        bool mask_matches = true;
        std::uint32_t set_bits = 0u;
        for (std::uint32_t b = 0; b < mask_row_bytes * 8u; ++b) {
            const bool in_range = b < s.blocks;
            const bool bit = mask_bit(got_mask, mask_row_bytes, row, b) != 0u;
            const bool expected =
                in_range && std::binary_search(visible_blocks.begin(), visible_blocks.end(),
                                               static_cast<std::int32_t>(b));
            if (bit != expected) mask_matches = false;
            if (bit) ++set_bits;
        }
        check(mask_matches, label + ": row " + std::to_string(row) +
                                " bitmap marks the selection, the partial tail block and "
                                "nothing past the last block");
        check(set_bits == static_cast<std::uint32_t>(visible_blocks.size()),
              label + ": row " + std::to_string(row) +
                  " bitmap bit count matches the selection plus the tail block");
        if (split) {
            std::vector<std::int32_t> expected_dense = want;
            if (tail < s.blocks && ((s.positions[row] + 1u) % s.compress) != 0u) {
                expected_dense.push_back(static_cast<std::int32_t>(tail));
            }
            std::sort(expected_dense.begin(), expected_dense.end());
            const std::uint32_t dc = got_dense_counts[row];
            bool dense_ok = (dc == static_cast<std::uint32_t>(expected_dense.size()));
            if (dense_ok) {
                std::vector<std::int32_t> row_dense(
                    got_dense.begin() + static_cast<std::size_t>(row) * dense_stride,
                    got_dense.begin() + static_cast<std::size_t>(row) * dense_stride + dc);
                dense_ok = (row_dense == expected_dense);
            }
            check(dense_ok, label + ": row " + std::to_string(row) +
                                " dense block table matches expected blocks");
        }
    }

    if (split && tiles == 1u) {
        shelf::kernel::QsaTopkArgs dense_only{};
        dense_only.scores = static_cast<const float*>(d_scores);
        dense_only.block_mask = nullptr;
        dense_only.selected = nullptr;
        dense_only.dense_blocks = static_cast<std::int32_t*>(d_dense_blocks);
        dense_only.dense_counts = static_cast<std::uint32_t*>(d_dense_counts);
        dense_only.dense_row_stride = dense_stride;
        dense_only.positions = static_cast<const std::uint32_t*>(d_positions);
        dense_only.rows = rows;
        dense_only.block_begin = 0u;
        dense_only.block_count = s.blocks;
        dense_only.score_row_stride = std::max(s.blocks, shelf::kernel::kQsaScoreBlockTile);
        dense_only.blocks = s.blocks;
        dense_only.compress_ratio = s.compress;
        dense_only.top_k = s.top_k;
        dense_only.first = 1u;
        dense_only.last = 1u;
        bool dense_only_ok =
            hipMemset(d_dense_blocks, 0xFF,
                      static_cast<std::size_t>(rows) * dense_stride * sizeof(std::int32_t)) ==
                hipSuccess &&
            hipMemset(d_dense_counts, 0, rows * sizeof(std::uint32_t)) == hipSuccess &&
            shelf::kernel::launch_qsa_topk_single_pass(dense_only, nullptr) == hipSuccess &&
            hipDeviceSynchronize() == hipSuccess;
        std::vector<std::int32_t> got_dense2(got_dense.size(), -2);
        std::vector<std::uint32_t> got_counts2(rows, 0u);
        dense_only_ok =
            dense_only_ok &&
            hipMemcpy(got_dense2.data(), d_dense_blocks, got_dense2.size() * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(got_counts2.data(), d_dense_counts, got_counts2.size() * sizeof(std::uint32_t),
                      hipMemcpyDeviceToHost) == hipSuccess;
        if (dense_only_ok) {
            for (std::uint32_t row = 0u; row < rows; ++row) {
                if (s.row_slots[row] >= s.max_sequences) continue;
                if (got_counts2[row] != got_dense_counts[row]) {
                    dense_only_ok = false;
                    break;
                }
                const std::size_t off = static_cast<std::size_t>(row) * dense_stride;
                for (std::uint32_t i = 0u; i < got_counts2[row]; ++i) {
                    if (got_dense2[off + i] != got_dense[off + i]) {
                        dense_only_ok = false;
                        break;
                    }
                }
            }
        }
        check(dense_only_ok, label + ": single-pass dense-only mode matches");

        if (s.blocks > 1056u) {
            constexpr std::uint32_t kCapBytes = 132u;
            constexpr std::uint32_t kGuardBytes = 16u;
            constexpr std::uint32_t kPaddedRow = kCapBytes + kGuardBytes;
            void* d_cap_mask = nullptr;
            bool cap_ok =
                hipMalloc(&d_cap_mask, static_cast<std::size_t>(rows) * kPaddedRow) == hipSuccess &&
                hipMemset(d_cap_mask, 0xA5, static_cast<std::size_t>(rows) * kPaddedRow) ==
                    hipSuccess &&
                hipMemset(d_dense_blocks, 0xFF,
                          static_cast<std::size_t>(rows) * dense_stride * sizeof(std::int32_t)) ==
                    hipSuccess &&
                hipMemset(d_dense_counts, 0, rows * sizeof(std::uint32_t)) == hipSuccess;
            if (cap_ok) {
                shelf::kernel::QsaTopkArgs cap_args = dense_only;
                cap_args.block_mask = static_cast<std::uint8_t*>(d_cap_mask);
                cap_args.mask_row_bytes = kCapBytes;
                for (std::uint32_t r = 0u; r < rows && cap_ok; ++r) {
                    shelf::kernel::QsaTopkArgs one = cap_args;
                    one.scores = static_cast<const float*>(d_scores) +
                        static_cast<std::uint64_t>(r) * cap_args.score_row_stride;
                    one.block_mask = static_cast<std::uint8_t*>(d_cap_mask) +
                        static_cast<std::size_t>(r) * kPaddedRow;
                    one.dense_blocks = static_cast<std::int32_t*>(d_dense_blocks) +
                        static_cast<std::size_t>(r) * dense_stride;
                    one.dense_counts = static_cast<std::uint32_t*>(d_dense_counts) + r;
                    one.positions = static_cast<const std::uint32_t*>(d_positions) + r;
                    one.rows = 1u;
                    cap_ok = shelf::kernel::launch_qsa_topk_single_pass(one, nullptr) == hipSuccess;
                }
                cap_ok = cap_ok && hipDeviceSynchronize() == hipSuccess;
            }
            std::vector<std::uint8_t> got_cap(static_cast<std::size_t>(rows) * kPaddedRow, 0u);
            std::vector<std::int32_t> got_cap_dense(got_dense.size(), -2);
            std::vector<std::uint32_t> got_cap_counts(rows, 0u);
            cap_ok = cap_ok &&
                hipMemcpy(got_cap.data(), d_cap_mask, got_cap.size(), hipMemcpyDeviceToHost) ==
                    hipSuccess &&
                hipMemcpy(got_cap_dense.data(), d_dense_blocks,
                          got_cap_dense.size() * sizeof(std::int32_t),
                          hipMemcpyDeviceToHost) == hipSuccess &&
                hipMemcpy(got_cap_counts.data(), d_dense_counts,
                          got_cap_counts.size() * sizeof(std::uint32_t),
                          hipMemcpyDeviceToHost) == hipSuccess;
            if (cap_ok) {
                for (std::uint32_t r = 0u; r < rows && cap_ok; ++r) {
                    if (s.row_slots[r] >= s.max_sequences) continue;
                    for (std::uint32_t b = 0u; b < kCapBytes; ++b) {
                        if (got_cap[static_cast<std::size_t>(r) * kPaddedRow + b] !=
                            got_mask[static_cast<std::size_t>(r) * mask_row_bytes + b]) {
                            cap_ok = false;
                            break;
                        }
                    }
                    for (std::uint32_t g = 0u; g < kGuardBytes && cap_ok; ++g) {
                        if (got_cap[static_cast<std::size_t>(r) * kPaddedRow + kCapBytes + g] !=
                            0xA5u) {
                            cap_ok = false;
                            break;
                        }
                    }
                    if (got_cap_counts[r] != got_dense_counts[r]) cap_ok = false;
                    const std::size_t off = static_cast<std::size_t>(r) * dense_stride;
                    for (std::uint32_t i = 0u; i < got_cap_counts[r] && cap_ok; ++i) {
                        if (got_cap_dense[off + i] != got_dense[off + i]) cap_ok = false;
                    }
                }
            }
            auto fallback = args;
            fallback.selected = static_cast<std::int32_t*>(d_dense_blocks);
            fallback.selected_row_stride = dense_stride;
            fallback.dense_counts = static_cast<std::uint32_t*>(d_dense_counts);
            fallback.block_mask = static_cast<std::uint8_t*>(d_cap_mask);
            fallback.mask_row_bytes = kCapBytes;
            std::vector<std::uint8_t> fallback_reference(got_mask.size());
            bool restored = cap_ok &&
                shelf::kernel::launch_qsa_select_batch(args, nullptr) == hipSuccess &&
                hipMemcpy(fallback_reference.data(), d_mask, fallback_reference.size(),
                          hipMemcpyDeviceToHost) == hipSuccess &&
                shelf::kernel::launch_qsa_select_batch(fallback, nullptr) == hipSuccess &&
                shelf::kernel::launch_qsa_expand_mask(
                    static_cast<std::uint32_t*>(d_mask), mask_row_bytes / 4u, rows,
                    fallback.selected, fallback.dense_counts, dense_stride, nullptr) == hipSuccess;
            std::vector<std::uint8_t> restored_mask(got_mask.size());
            restored = restored && hipMemcpy(restored_mask.data(), d_mask, restored_mask.size(),
                                            hipMemcpyDeviceToHost) == hipSuccess;
            for (std::uint32_t r = 0u; restored && r < rows; ++r) {
                const auto off = static_cast<std::size_t>(r) * mask_row_bytes;
                const auto visible = std::min(s.blocks, s.positions[r] / s.compress + 1u);
                for (std::uint32_t block = 0u; block < visible; ++block) {
                    if (block * s.compress > s.positions[r]) break;
                    const auto byte = off + block / 8u;
                    if (((fallback_reference[byte] ^ restored_mask[byte]) & (1u << (block % 8u))) != 0u) {
                        restored = false;
                        break;
                    }
                }
            }
            check(restored, label + ": fallback dense list reconstructs visible tree mask");
            if (d_cap_mask != nullptr) (void)hipFree(d_cap_mask);
            check(cap_ok, label + ": capped block_mask + dense writes stay in-bounds and match");
        }
    }

    if (split && tiles > 1u) {
        shelf::kernel::QsaScoreArgs sa{};
        sa.q = static_cast<const shelf::bf16_t*>(d_q);
        sa.pooled_base = static_cast<const shelf::bf16_t*>(d_pooled);
        sa.scores = static_cast<float*>(d_scores);
        sa.row_sequence_slots = static_cast<const std::uint32_t*>(d_slots);
        sa.rows = rows;
        sa.row_begin = 0u;
        sa.score_row_stride = shelf::kernel::kQsaScoreBlockTile;
        sa.n_heads = s.heads;
        sa.head_dim = kHeadDim;
        sa.compress_ratio = s.compress;
        sa.state_index = kPooledState;
        sa.max_sequences = s.max_sequences;
        sa.q_row_stride = s.heads * kHeadDim;
        sa.pooled_slot_stride = static_cast<std::uint64_t>(kStates) * s.blocks * kHeadDim;
        sa.pooled_layer_stride = static_cast<std::uint64_t>(s.blocks) * kHeadDim;
        sa.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        shelf::kernel::QsaTopkArgs ta{};
        ta.scores = static_cast<const float*>(d_scores);
        ta.state_scores = static_cast<float*>(d_state_scores);
        ta.state_indices = static_cast<std::int32_t*>(d_state_indices);
        ta.block_mask = nullptr;
        ta.selected = nullptr;
        ta.dense_blocks = static_cast<std::int32_t*>(d_dense_blocks);
        ta.dense_counts = static_cast<std::uint32_t*>(d_dense_counts);
        ta.dense_row_stride = dense_stride;
        ta.positions = static_cast<const std::uint32_t*>(d_positions);
        ta.rows = rows;
        ta.score_row_stride = shelf::kernel::kQsaScoreBlockTile;
        ta.blocks = s.blocks;
        ta.compress_ratio = s.compress;
        ta.top_k = s.top_k;
        bool mw_dense_ok =
            hipMemset(d_dense_blocks, 0xFF,
                      static_cast<std::size_t>(rows) * dense_stride * sizeof(std::int32_t)) ==
                hipSuccess &&
            hipMemset(d_dense_counts, 0, rows * sizeof(std::uint32_t)) == hipSuccess;
        const std::uint32_t tile_blocks = (s.blocks + tiles - 1u) / tiles;
        for (std::uint32_t begin = 0u; begin < s.blocks && mw_dense_ok; begin += tile_blocks) {
            const std::uint32_t count = std::min(tile_blocks, s.blocks - begin);
            sa.block_begin = begin;
            sa.blocks = count;
            ta.block_begin = begin;
            ta.block_count = count;
            ta.first = begin == 0u ? 1u : 0u;
            ta.last = begin + count >= s.blocks ? 1u : 0u;
            mw_dense_ok = shelf::kernel::launch_qsa_score_wmma(sa, nullptr) == hipSuccess &&
                          shelf::kernel::launch_qsa_topk(ta, nullptr) == hipSuccess;
        }
        mw_dense_ok = mw_dense_ok && hipDeviceSynchronize() == hipSuccess;
        std::vector<std::int32_t> got_mw_dense(got_dense.size(), -2);
        std::vector<std::uint32_t> got_mw_counts(rows, 0u);
        mw_dense_ok = mw_dense_ok &&
            hipMemcpy(got_mw_dense.data(), d_dense_blocks,
                      got_mw_dense.size() * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(got_mw_counts.data(), d_dense_counts,
                      got_mw_counts.size() * sizeof(std::uint32_t),
                      hipMemcpyDeviceToHost) == hipSuccess;
        if (mw_dense_ok) {
            for (std::uint32_t r = 0u; r < rows && mw_dense_ok; ++r) {
                if (s.row_slots[r] >= s.max_sequences) continue;
                if (got_mw_counts[r] != got_dense_counts[r]) {
                    mw_dense_ok = false;
                    break;
                }
                const std::size_t off = static_cast<std::size_t>(r) * dense_stride;
                for (std::uint32_t i = 0u; i < got_mw_counts[r]; ++i) {
                    if (got_mw_dense[off + i] != got_dense[off + i]) {
                        mw_dense_ok = false;
                        break;
                    }
                }
            }
        }
        check(mw_dense_ok, label + ": multi-window dense-only mode matches");
    }

    {
        std::vector<shelf::bf16_t> zero_q(q.size(), shelf::bf16_t{0});
        ok = hipMemcpy(d_q, zero_q.data(), zero_q.size() * sizeof(shelf::bf16_t),
                       hipMemcpyHostToDevice) == hipSuccess;
        ok = ok && hipMemset(d_mask, 0, rows * mask_row_bytes) == hipSuccess;
        ok = ok && run_kernel() == hipSuccess;
        ok = ok && hipDeviceSynchronize() == hipSuccess;
        ok = ok && hipMemcpy(got_selected.data(), d_selected,
                             got_selected.size() * sizeof(std::int32_t),
                             hipMemcpyDeviceToHost) == hipSuccess;
        ok = ok && hipMemcpy(got_mask.data(), d_mask, got_mask.size(),
                             hipMemcpyDeviceToHost) == hipSuccess;
        bool tie_ok = ok;
        bool tie_mask_ok = ok;
        for (std::uint32_t row = 0; row < rows; ++row) {
            if (s.row_slots[row] >= s.max_sequences) continue;
            const std::uint32_t visible =
                std::min<std::uint32_t>(s.blocks, (s.positions[row] + 1u) / s.compress);
            const std::uint32_t take = std::min<std::uint32_t>(visible, s.top_k);
            const std::uint32_t tail = (s.positions[row] + 1u) / s.compress;
            for (std::uint32_t i = 0; i < s.top_k; ++i) {
                const std::int32_t value = got_selected[row * s.top_k + i];
                const bool expected = i < take && value == static_cast<std::int32_t>(i);
                const bool past = i >= take && value == -1;
                if (!expected && !past) tie_ok = false;
            }
            for (std::uint32_t b = 0; b < s.blocks; ++b) {
                const bool expected = b < take || (tail < s.blocks && b == tail);
                if ((mask_bit(got_mask, mask_row_bytes, row, b) != 0u) != expected)
                    tie_mask_ok = false;
            }
        }
        check(tie_ok, label + ": equal scores keep the smaller block indices");
        check(tie_mask_ok, label + ": equal scores mark the leading blocks");
    }

    (void)hipFree(d_q);
    (void)hipFree(d_pooled);
    (void)hipFree(d_positions);
    (void)hipFree(d_slots);
    (void)hipFree(d_selected);
    (void)hipFree(d_mask);
    (void)hipFree(d_scores);
    (void)hipFree(d_state_scores);
    (void)hipFree(d_state_indices);
    (void)hipFree(d_dense_blocks);
    (void)hipFree(d_dense_counts);
}

}  // namespace

struct RequestSpec {
    std::uint32_t row_begin;
    std::uint32_t row_count;
    std::uint32_t sequence_length;
    std::uint32_t slot;
};

void run_multi_request_compare(const std::string& label, std::uint32_t pool_blocks,
                               const std::vector<RequestSpec>& requests,
                               bool tie_blocks = false, std::uint32_t top_k = 8u) {
    constexpr std::uint32_t kHeadDim = shelf::kernel::kQsaHeadDim;
    constexpr std::uint32_t kStates = 2u;
    constexpr std::uint32_t kPooledState = 1u;
    constexpr std::uint32_t kHeads = 4u;
    constexpr std::uint32_t kCompress = 4u;
    constexpr std::uint32_t kScoreStride = shelf::kernel::kQsaScoreBlockTile;

    const std::uint32_t rows = requests.back().row_begin + requests.back().row_count;
    std::uint32_t max_slots = 1u;
    for (const auto& r : requests) max_slots = std::max(max_slots, r.slot + 1u);
    const std::uint32_t mask_row_bytes = ((pool_blocks + 31u) / 32u) * 4u;
    std::uint32_t half = shelf::kernel::kQsaSelectChunk;
    while (half < top_k) half <<= 1u;
    const std::uint32_t state_count = half * 2u;

    std::mt19937 rng(20261121u);
    auto q = random_bf16(rows * kHeads * kHeadDim, rng);
    auto pooled = random_bf16(max_slots * kStates * pool_blocks * kHeadDim, rng);
    if (tie_blocks && pool_blocks >= 3u) {
        for (std::uint32_t d = 0; d < kHeadDim; ++d) {
            const std::size_t base = (std::size_t(kPooledState) * pool_blocks) * kHeadDim + d;
            pooled[base + kHeadDim] = pooled[base];
            pooled[base + 2u * kHeadDim] = pooled[base];
        }
    }
    std::vector<std::uint32_t> slots(rows, 0u);
    std::vector<std::uint32_t> positions(rows, 0u);
    for (const auto& r : requests) {
        for (std::uint32_t i = 0u; i < r.row_count; ++i) {
            slots[r.row_begin + i] = r.slot;
            positions[r.row_begin + i] = r.sequence_length - r.row_count + i;
        }
    }

    void* d_q = nullptr;
    void* d_pooled = nullptr;
    void* d_slots = nullptr;
    void* d_positions = nullptr;
    void* d_scores_legacy = nullptr;
    void* d_scores_batched = nullptr;
    void* d_state_scores_legacy = nullptr;
    void* d_state_indices_legacy = nullptr;
    void* d_state_scores_batched = nullptr;
    void* d_state_indices_batched = nullptr;
    void* d_selected_legacy = nullptr;
    void* d_selected_batched = nullptr;
    void* d_mask_legacy = nullptr;
    void* d_mask_batched = nullptr;
    shelf::runtime::DeviceRequestDescriptor* d_requests = nullptr;
    const std::size_t scores_bytes =
        static_cast<std::size_t>(rows) * kScoreStride * sizeof(float);
    bool ok = hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_pooled, pooled.size() * sizeof(shelf::bf16_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_slots, slots.size() * sizeof(std::uint32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_positions, positions.size() * sizeof(std::uint32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_scores_legacy, scores_bytes) == hipSuccess;
    ok = ok && hipMalloc(&d_scores_batched, scores_bytes) == hipSuccess;
    ok = ok && hipMalloc(&d_state_scores_legacy,
                         std::size_t(rows) * state_count * sizeof(float)) == hipSuccess;
    ok = ok && hipMalloc(&d_state_scores_batched,
                         std::size_t(rows) * state_count * sizeof(float)) == hipSuccess;
    ok = ok && hipMalloc(&d_state_indices_legacy,
                         std::size_t(rows) * state_count * sizeof(std::int32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_state_indices_batched,
                         std::size_t(rows) * state_count * sizeof(std::int32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_selected_legacy,
                         std::size_t(rows) * top_k * sizeof(std::int32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_selected_batched,
                         std::size_t(rows) * top_k * sizeof(std::int32_t)) == hipSuccess;
    ok = ok && hipMalloc(&d_mask_legacy, std::size_t(rows) * mask_row_bytes) == hipSuccess;
    ok = ok && hipMalloc(&d_mask_batched, std::size_t(rows) * mask_row_bytes) == hipSuccess;
    ok = ok && hipHostMalloc(reinterpret_cast<void**>(&d_requests),
                             std::max<std::size_t>(requests.size(), 1u) *
                                 sizeof(shelf::runtime::DeviceRequestDescriptor)) == hipSuccess;
    ok = ok && hipMemcpy(d_q, q.data(), q.size() * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemcpy(d_pooled, pooled.data(), pooled.size() * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemcpy(d_slots, slots.data(), slots.size() * sizeof(std::uint32_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemcpy(d_positions, positions.data(),
                         positions.size() * sizeof(std::uint32_t),
                         hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemset(d_scores_legacy, 0, scores_bytes) == hipSuccess;
    ok = ok && hipMemset(d_scores_batched, 0, scores_bytes) == hipSuccess;
    ok = ok && hipMemset(d_mask_legacy, 0, std::size_t(rows) * mask_row_bytes) == hipSuccess;
    ok = ok && hipMemset(d_mask_batched, 0, std::size_t(rows) * mask_row_bytes) == hipSuccess;
    for (std::size_t i = 0u; i < requests.size(); ++i) {
        shelf::runtime::DeviceRequestDescriptor desc{};
        desc.request_handle.slot = requests[i].slot;
        desc.row_begin = requests[i].row_begin;
        desc.row_count = requests[i].row_count;
        desc.sequence_length = requests[i].sequence_length;
        d_requests[i] = desc;
    }
    check(ok, label + ": device setup");
    if (!ok) {
        shelf::gpu::discard_cleanup_result(hipFree(d_q));
        shelf::gpu::discard_cleanup_result(hipFree(d_pooled));
        shelf::gpu::discard_cleanup_result(hipFree(d_slots));
        shelf::gpu::discard_cleanup_result(hipFree(d_positions));
        shelf::gpu::discard_cleanup_result(hipFree(d_scores_legacy));
        shelf::gpu::discard_cleanup_result(hipFree(d_scores_batched));
        shelf::gpu::discard_cleanup_result(hipFree(d_state_scores_legacy));
        shelf::gpu::discard_cleanup_result(hipFree(d_state_scores_batched));
        shelf::gpu::discard_cleanup_result(hipFree(d_state_indices_legacy));
        shelf::gpu::discard_cleanup_result(hipFree(d_state_indices_batched));
        shelf::gpu::discard_cleanup_result(hipFree(d_selected_legacy));
        shelf::gpu::discard_cleanup_result(hipFree(d_selected_batched));
        shelf::gpu::discard_cleanup_result(hipFree(d_mask_legacy));
        shelf::gpu::discard_cleanup_result(hipFree(d_mask_batched));
        shelf::gpu::discard_cleanup_result(hipHostFree(d_requests));
        return;
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const std::uint64_t slot_stride =
        static_cast<std::uint64_t>(kStates) * pool_blocks * kHeadDim;
    const std::uint64_t layer_stride = static_cast<std::uint64_t>(pool_blocks) * kHeadDim;
    const std::uint32_t block_tile =
        rows < 64u ? 64u : (rows < 256u ? 256u : shelf::kernel::kQsaScoreBlocksPerCta);

    auto fill_common = [&](shelf::kernel::QsaSelectBatchArgs& args) {
        args.q = static_cast<const shelf::bf16_t*>(d_q);
        args.pooled_base = static_cast<const shelf::bf16_t*>(d_pooled);
        args.block_mask = static_cast<std::uint8_t*>(d_mask_legacy);
        args.row_sequence_slots = static_cast<const std::uint32_t*>(d_slots);
        args.positions = static_cast<const std::uint32_t*>(d_positions);
        args.rows = rows;
        args.blocks = pool_blocks;
        args.n_heads = kHeads;
        args.head_dim = kHeadDim;
        args.compress_ratio = kCompress;
        args.state_index = kPooledState;
        args.max_sequences = max_slots;
        args.top_k = top_k;
        args.q_row_stride = kHeads * kHeadDim;
        args.selected_row_stride = top_k;
        args.mask_row_bytes = mask_row_bytes;
        args.pooled_slot_stride = slot_stride;
        args.pooled_layer_stride = layer_stride;
        args.scale = scale;
    };
    shelf::kernel::QsaSelectBatchArgs common;
    fill_common(common);

    std::uint32_t max_blocks = 0u;
    for (const auto& r : requests) {
        max_blocks = std::max(max_blocks, std::min(pool_blocks, r.sequence_length / kCompress));
    }

    bool launch_ok = true;
    for (std::uint32_t bt = 0u; bt < max_blocks;
         bt += shelf::kernel::kQsaScoreBlockTile) {
        const std::uint32_t tile_blocks =
            std::min(shelf::kernel::kQsaScoreBlockTile, max_blocks - bt);
        std::uint32_t max_row_groups = 0u;
        std::uint32_t max_block_tiles = 0u;
        for (const auto& r : requests) {
            const std::uint32_t rblocks = std::min(pool_blocks, r.sequence_length / kCompress);
            if (rblocks <= bt) continue;
            max_row_groups = std::max(
                max_row_groups,
                (r.row_count + shelf::kernel::kQsaScoreRowsPerCta - 1u) /
                    shelf::kernel::kQsaScoreRowsPerCta);
            const std::uint32_t here = std::min(tile_blocks, rblocks - bt);
            max_block_tiles = std::max(max_block_tiles, (here + block_tile - 1u) / block_tile);
        }
        if (max_block_tiles != 0u) {
            for (const auto& r : requests) {
                const std::uint32_t rblocks =
                    std::min(pool_blocks, r.sequence_length / kCompress);
                if (rblocks <= bt) continue;
                shelf::kernel::QsaScoreArgs sa{};
                sa.q = common.q + static_cast<std::uint64_t>(r.row_begin) *
                                      common.q_row_stride;
                sa.pooled_base = common.pooled_base;
                sa.scores = static_cast<float*>(d_scores_legacy);
                sa.row_sequence_slots = common.row_sequence_slots + r.row_begin;
                sa.rows = r.row_count;
                sa.row_begin = r.row_begin;
                sa.block_begin = bt;
                sa.blocks = std::min(tile_blocks, rblocks - bt);
                sa.block_tile = block_tile;
                sa.score_row_stride = kScoreStride;
                sa.n_heads = kHeads;
                sa.head_dim = kHeadDim;
                sa.compress_ratio = kCompress;
                sa.state_index = kPooledState;
                sa.max_sequences = max_slots;
                sa.q_row_stride = common.q_row_stride;
                sa.pooled_slot_stride = slot_stride;
                sa.pooled_layer_stride = layer_stride;
                sa.scale = scale;
                launch_ok = launch_ok &&
                    shelf::kernel::launch_qsa_score_wmma(sa, nullptr) == hipSuccess;
            }
            shelf::kernel::QsaScoreBatchedArgs ba{};
            ba.q = common.q;
            ba.pooled_base = common.pooled_base;
            ba.scores = static_cast<float*>(d_scores_batched);
            ba.row_sequence_slots = common.row_sequence_slots;
            ba.requests = d_requests;
            ba.request_count = static_cast<std::uint32_t>(requests.size());
            ba.row_tile_begin = 0u;
            ba.row_tile_rows = rows;
            ba.block_begin = bt;
            ba.block_count = tile_blocks;
            ba.block_tile = block_tile;
            ba.max_row_groups = max_row_groups;
            ba.max_block_tiles = max_block_tiles;
            ba.max_blocks = pool_blocks;
            ba.score_row_stride = kScoreStride;
            ba.n_heads = kHeads;
            ba.head_dim = kHeadDim;
            ba.compress_ratio = kCompress;
            ba.state_index = kPooledState;
            ba.max_sequences = max_slots;
            ba.q_row_stride = common.q_row_stride;
            ba.pooled_slot_stride = slot_stride;
            ba.pooled_layer_stride = layer_stride;
            ba.scale = scale;
            launch_ok = launch_ok &&
                shelf::kernel::launch_qsa_score_wmma_batched(ba, nullptr) == hipSuccess;
        }
        for (int variant = 0; variant < 2; ++variant) {
            shelf::kernel::QsaTopkArgs ta{};
            ta.scores = static_cast<const float*>(variant == 0 ? d_scores_legacy
                                                               : d_scores_batched);
            ta.state_scores = static_cast<float*>(variant == 0 ? d_state_scores_legacy
                                                               : d_state_scores_batched);
            ta.state_indices = static_cast<std::int32_t*>(variant == 0 ? d_state_indices_legacy
                                                                       : d_state_indices_batched);
            ta.block_mask = static_cast<std::uint8_t*>(variant == 0 ? d_mask_legacy
                                                                    : d_mask_batched);
            ta.selected = static_cast<std::int32_t*>(variant == 0 ? d_selected_legacy
                                                                  : d_selected_batched);
            ta.positions = common.positions;
            ta.rows = rows;
            ta.block_begin = bt;
            ta.block_count = tile_blocks;
            ta.score_row_stride = kScoreStride;
            ta.blocks = pool_blocks;
            ta.compress_ratio = kCompress;
            ta.top_k = top_k;
            ta.mask_row_bytes = mask_row_bytes;
            ta.selected_row_stride = top_k;
            ta.first = bt == 0u ? 1u : 0u;
            ta.last = bt + tile_blocks >= max_blocks ? 1u : 0u;
            launch_ok = launch_ok &&
                shelf::kernel::launch_qsa_topk(ta, nullptr) == hipSuccess;
        }
    }
    check(launch_ok && hipDeviceSynchronize() == hipSuccess, label + ": launch");
    if (!launch_ok) return;

    std::vector<float> scores_legacy(static_cast<std::size_t>(rows) * kScoreStride);
    std::vector<float> scores_batched(static_cast<std::size_t>(rows) * kScoreStride);
    std::vector<std::int32_t> selected_legacy(static_cast<std::size_t>(rows) * top_k);
    std::vector<std::int32_t> selected_batched(static_cast<std::size_t>(rows) * top_k);
    std::vector<std::uint8_t> mask_legacy(static_cast<std::size_t>(rows) * mask_row_bytes);
    std::vector<std::uint8_t> mask_batched(static_cast<std::size_t>(rows) * mask_row_bytes);
    ok = hipMemcpy(scores_legacy.data(), d_scores_legacy, scores_bytes, hipMemcpyDeviceToHost) == hipSuccess;
    ok = ok && hipMemcpy(scores_batched.data(), d_scores_batched, scores_bytes,
                         hipMemcpyDeviceToHost) == hipSuccess;
    ok = ok && hipMemcpy(selected_legacy.data(), d_selected_legacy,
                         selected_legacy.size() * sizeof(std::int32_t),
                         hipMemcpyDeviceToHost) == hipSuccess;
    ok = ok && hipMemcpy(selected_batched.data(), d_selected_batched,
                         selected_batched.size() * sizeof(std::int32_t),
                         hipMemcpyDeviceToHost) == hipSuccess;
    ok = ok && hipMemcpy(mask_legacy.data(), d_mask_legacy, mask_legacy.size(),
                         hipMemcpyDeviceToHost) == hipSuccess;
    ok = ok && hipMemcpy(mask_batched.data(), d_mask_batched, mask_batched.size(),
                         hipMemcpyDeviceToHost) == hipSuccess;
    check(ok, label + ": read back");
    if (ok) {
        check(scores_legacy == scores_batched, label + ": batched scores are bit identical");
        check(selected_legacy == selected_batched, label + ": batched top-k matches");
        check(mask_legacy == mask_batched, label + ": batched mask matches");
    }

    shelf::gpu::discard_cleanup_result(hipFree(d_q));
    shelf::gpu::discard_cleanup_result(hipFree(d_pooled));
    shelf::gpu::discard_cleanup_result(hipFree(d_slots));
    shelf::gpu::discard_cleanup_result(hipFree(d_positions));
    shelf::gpu::discard_cleanup_result(hipFree(d_scores_legacy));
    shelf::gpu::discard_cleanup_result(hipFree(d_scores_batched));
    shelf::gpu::discard_cleanup_result(hipFree(d_state_scores_legacy));
    shelf::gpu::discard_cleanup_result(hipFree(d_state_scores_batched));
    shelf::gpu::discard_cleanup_result(hipFree(d_state_indices_legacy));
    shelf::gpu::discard_cleanup_result(hipFree(d_state_indices_batched));
    shelf::gpu::discard_cleanup_result(hipFree(d_selected_legacy));
    shelf::gpu::discard_cleanup_result(hipFree(d_selected_batched));
    shelf::gpu::discard_cleanup_result(hipFree(d_mask_legacy));
    shelf::gpu::discard_cleanup_result(hipFree(d_mask_batched));
    shelf::gpu::discard_cleanup_result(hipHostFree(d_requests));
}

int main() {
    constexpr std::uint32_t kChunk = shelf::kernel::kQsaSelectChunk;

    run_scenario({.label = "blocks 200 / compress 4 / top-k 131",
                  .blocks = 200u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = kChunk * 2u + 3u,
                  .positions = {0u, 3u, 7u, 23u, 799u, 799u},
                  .row_slots = {0u, 1u, 2u, 0u, 1u, 3u},
                  .max_sequences = 3u});

    run_scenario({.label = "blocks 600 / compress 4 / production top-k 512",
                  .blocks = 600u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {251u, 255u, 259u, 511u, 515u, 519u, 2043u, 2047u, 2051u, 2399u,
                                3u, 7u},
                  .row_slots = {0u, 1u, 2u, 0u, 1u, 2u, 0u, 1u, 2u, 0u, 1u, 12u},
                  .max_sequences = 3u});

    run_scenario({.label = "blocks 96 / compress 1",
                  .blocks = 96u,
                  .compress = 1u,
                  .heads = 4u,
                  .top_k = 40u,
                  .positions = {0u, 38u, 39u, 40u, 62u, 63u, 64u, 95u, 200u},
                  .row_slots = {0u, 1u, 2u, 0u, 1u, 2u, 0u, 1u, 2u},
                  .max_sequences = 3u});

    run_scenario({.label = "blocks 130 / compress 2 / 8 heads",
                  .blocks = 130u,
                  .compress = 2u,
                  .heads = 8u,
                  .top_k = 64u,
                  .positions = {1u, 77u, 79u, 81u, 127u, 129u, 131u, 259u},
                  .row_slots = {0u, 1u, 2u, 0u, 1u, 2u, 0u, 1u},
                  .max_sequences = 3u});

    run_scenario({.label = "blocks 600 / compress 4 / split score+topk",
                  .blocks = 600u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 131u,
                  .positions = {251u, 255u, 259u, 511u, 515u, 519u, 2043u, 2047u,
                                2051u},
                  .row_slots = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 1u, 0u},
                  .max_sequences = 2u},
                 true);

    run_scenario({.label = "blocks 8 / compress 4 / split no visible block",
                  .blocks = 8u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 40u,
                  .positions = {0u, 1u, 2u, 2u},
                  .row_slots = {0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true);

    run_scenario({.label = "blocks 8192 / compress 4 / split full block tile",
                  .blocks = 8192u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {32767u, 32768u, 4u, 40u},
                  .row_slots = {0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true);

    run_scenario({.label = "blocks 12000 / compress 4 / split 2 tiles",
                  .blocks = 12000u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {47996u, 47999u, 47991u, 47987u},
                  .row_slots = {0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 2u);

    run_scenario({.label = "blocks 16384 / compress 4 / split 2 tiles / top_k 512",
                  .blocks = 16384u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {65535u, 65532u, 2047u, 4096u, 40u},
                  .row_slots = {0u, 0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 2u);

    run_scenario({.label = "blocks 20000 / compress 4 / split 5 tiles / top_k 512",
                  .blocks = 20000u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {79999u, 79996u, 80000u, 12345u, 0u},
                  .row_slots = {0u, 0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 5u);

    run_scenario({.label = "blocks 12000 / compress 4 / split 3 tiles",
                  .blocks = 12000u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 131u,
                  .positions = {47996u, 47999u, 47991u, 47987u},
                  .row_slots = {0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 3u);

    run_scenario({.label = "blocks 4096 / compress 4 / single-pass 16Ki / top_k 512",
                  .blocks = 4096u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {0u, 3u, 2047u, 2051u, 16380u, 16383u},
                  .row_slots = {0u, 0u, 0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 1u);

    run_scenario({.label = "blocks 8192 / compress 4 / single-pass 32Ki / top_k 512",
                  .blocks = 8192u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {0u, 3u, 2047u, 2051u, 32764u, 32767u},
                  .row_slots = {0u, 0u, 0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 1u);

    run_scenario({.label = "blocks 32768 / compress 4 / single-pass 128Ki / top_k 512",
                  .blocks = 32768u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {0u, 3u, 2047u, 2051u, 65535u, 131068u, 131071u},
                  .row_slots = {0u, 0u, 0u, 0u, 0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 1u);

    run_scenario({.label = "single-pass 1M boundary and unaligned score stride",
                  .blocks = 262145u,
                  .compress = 4u,
                  .heads = 4u,
                  .top_k = 512u,
                  .positions = {131074u, 1048578u, 1048579u},
                  .row_slots = {0u, 0u, 0u},
                  .max_sequences = 1u},
                 true, 1u);

    run_multi_request_compare(
        "mixed short decode and long prefill at mask boundaries", 2048u,
        {{0u, 1u, 4095u, 0u}, {1u, 255u, 4225u, 1u}}, false, 512u);
    run_scenario({.label = "short mask boundary across sequences",
                  .blocks = 2048u, .compress = 4u, .heads = 4u, .top_k = 512u,
                  .positions = {4094u, 4095u, 4096u, 4223u, 4224u},
                  .row_slots = {0u, 1u, 0u, 1u, 0u}, .max_sequences = 2u}, true);

    run_multi_request_compare(
        "multi request / different lengths", 256u,
        {{0u, 2u, 40u, 0u}, {2u, 5u, 300u, 1u}, {7u, 9u, 900u, 2u}, {16u, 1u, 8u, 0u}});
    run_multi_request_compare(
        "multi request / equal scores", 64u,
        {{0u, 3u, 128u, 0u}, {3u, 2u, 256u, 1u}}, true);
    run_multi_request_compare(
        "multi request / 8191 blocks", 8191u,
        {{0u, 2u, 32763u, 0u}, {2u, 3u, 32u, 1u}});
    run_multi_request_compare(
        "multi request / 8192 blocks", 8192u,
        {{0u, 2u, 32767u, 0u}, {2u, 3u, 32u, 1u}});
    run_multi_request_compare(
        "multi request / 8193 blocks", 8193u,
        {{0u, 2u, 32771u, 0u}, {2u, 3u, 32u, 1u}});

    std::printf("%s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
