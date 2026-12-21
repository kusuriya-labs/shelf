#include <shelf/core/memory/arena.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/state_pool.h>
#include <shelf/kernels/arch/qsa/qsa_key_cache.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/runtime/batch/device_batch_context.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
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

shelf::bf16_t to_bf16(float value) {
    return shelf::bf16_t{shelf::f32_to_bf16_rne(value)};
}

std::vector<shelf::bf16_t> random_bf16(std::size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<shelf::bf16_t> out(count);
    for (auto& value : out) value.data = shelf::f32_to_bf16_rne(dist(rng));
    return out;
}

}  // namespace

int main() {
    constexpr std::uint32_t kSequences = 3;
    constexpr std::uint32_t kStates = 1;
    constexpr std::uint32_t kHeadDim = 128;
    constexpr std::uint32_t kCompress = 4;
    constexpr std::uint32_t kBlocks = 4;
    constexpr std::uint32_t kRows = 16;
    constexpr std::uint32_t kIndexHeads = 4;
    constexpr std::uint32_t kSelected = 2;

    auto arena = shelf::gpu::GpuArena::create(0, 32ull * 1024ull * 1024ull);
    check(arena.ok(), "arena create");
    if (!arena.ok()) return 1;

    auto pool_result = shelf::state::QsaKeyStatePool::create(
        arena.value(), kSequences,
        shelf::state::QsaKeyStatePoolLayout::make(
            kStates, kHeadDim, kCompress, kBlocks, shelf::state::QsaIndexDType::BF16));
    check(pool_result.ok(), "qsa state pool create");
    if (!pool_result.ok()) {
        std::fprintf(stderr, "%s\n", pool_result.status().message().c_str());
        return 1;
    }
    auto pool = std::move(pool_result.value());
    check(pool.initialize(0, nullptr).ok(), "initialize slot 0");
    check(pool.initialize(1, nullptr).ok(), "initialize slot 1");
    check(pool.initialize(2, nullptr).ok(), "initialize slot 2");
    check(!pool.initialize(1, nullptr).ok(), "double initialize rejected");

    std::mt19937 rng(20261105u);
    const auto raw = random_bf16(kRows * kHeadDim, rng);
    const auto norm_weight = random_bf16(kHeadDim, rng);

    std::vector<std::uint32_t> positions(kRows);
    for (std::uint32_t i = 0; i < 10u; ++i) positions[i] = i;
    for (std::uint32_t i = 0; i < 6u; ++i) positions[10u + i] = i;

    std::vector<shelf::runtime::DeviceRequestDescriptor> requests(2);
    requests[0].request_handle.slot = 0u;
    requests[0].row_begin = 0u;
    requests[0].row_count = 10u;
    requests[1].request_handle.slot = 1u;
    requests[1].row_begin = 10u;
    requests[1].row_count = 6u;

    void* d_raw = nullptr;
    void* d_weight = nullptr;
    void* d_positions = nullptr;
    void* d_requests = nullptr;
    check(hipMalloc(&d_raw, raw.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "malloc raw");
    check(hipMalloc(&d_weight, norm_weight.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "malloc weight");
    check(hipMalloc(&d_positions, positions.size() * sizeof(std::uint32_t)) == hipSuccess,
          "malloc positions");
    check(hipMalloc(&d_requests, requests.size() * sizeof(requests[0])) == hipSuccess,
          "malloc requests");
    check(hipMemcpy(d_raw, raw.data(), raw.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy raw");
    check(hipMemcpy(d_weight, norm_weight.data(),
                    norm_weight.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy weight");
    check(hipMemcpy(d_positions, positions.data(),
                    positions.size() * sizeof(std::uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy positions");
    check(hipMemcpy(d_requests, requests.data(),
                    requests.size() * sizeof(requests[0]),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy requests");

    const auto view = pool.device_view();
    shelf::kernel::QsaKeyCacheBatchArgs cache_args;
    cache_args.raw_keys = static_cast<const shelf::bf16_t*>(d_raw);
    cache_args.norm_weight = static_cast<const shelf::bf16_t*>(d_weight);
    cache_args.positions = static_cast<const std::uint32_t*>(d_positions);
    cache_args.requests =
        static_cast<const shelf::runtime::DeviceRequestDescriptor*>(d_requests);
    cache_args.pooled_base = view.pooled_base;
    cache_args.partial_base = view.partial_base;
    cache_args.pool_count_base = view.pool_count_base;
    cache_args.partial_count_base = view.partial_count_base;
    cache_args.num_requests = 2u;
    cache_args.actual_rows = kRows;
    cache_args.max_sequences = view.max_sequences;
    cache_args.state_index = 0u;
    cache_args.max_blocks = view.max_blocks;
    cache_args.head_dim = view.head_dim;
    cache_args.compress_ratio = view.compress_ratio;
    cache_args.rotary_dim = 64u;
    cache_args.raw_row_stride = kHeadDim;
    cache_args.pooled_slot_stride = view.pooled_slot_stride;
    cache_args.pooled_layer_stride = view.pooled_layer_stride;
    cache_args.partial_slot_stride = view.partial_slot_stride;
    cache_args.partial_layer_stride = view.partial_layer_stride;
    cache_args.count_slot_stride = view.count_slot_stride;
    cache_args.count_layer_stride = view.count_layer_stride;
    cache_args.theta = 10000000.0f;
    cache_args.position_scale = 2.0f;
    check(shelf::kernel::launch_qsa_key_cache_batch(cache_args, nullptr) == hipSuccess,
          "key cache batch launch");
    check(hipDeviceSynchronize() == hipSuccess, "key cache sync");

    std::vector<shelf::bf16_t> want_pooled(kSequences * kBlocks * kHeadDim,
                                           shelf::bf16_t{0});
    std::vector<shelf::bf16_t> want_partial(kSequences * kCompress * kHeadDim,
                                            shelf::bf16_t{0});
    std::vector<std::uint32_t> want_pool_count(kSequences, 0u);
    std::vector<std::uint32_t> want_partial_count(kSequences, 0u);
    for (const auto& request : requests) {
        const std::uint32_t slot = request.request_handle.slot;
        for (std::uint32_t t = 0; t < request.row_count; ++t) {
            const std::uint32_t row = request.row_begin + t;
            for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                want_partial[(slot * kCompress + want_partial_count[slot]) * kHeadDim + d] =
                    raw[row * kHeadDim + d];
            }
            ++want_partial_count[slot];
            if (want_partial_count[slot] == kCompress) {
                float mean[kHeadDim];
                float square = 0.0f;
                for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                    float sum = 0.0f;
                    for (std::uint32_t i = 0; i < kCompress; ++i) {
                        sum += bf16_to_float(
                            want_partial[(slot * kCompress + i) * kHeadDim + d].data);
                    }
                    mean[d] = sum / static_cast<float>(kCompress);
                    square += mean[d] * mean[d];
                }
                const float inv = 1.0f / std::sqrt(square / kHeadDim + 1e-6f);
                float normed[kHeadDim];
                for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                    normed[d] = mean[d] * inv *
                                (1.0f + bf16_to_float(norm_weight[d].data));
                }
                const std::uint32_t position = positions[row];
                const std::uint32_t start = position - (kCompress - 1u);
                for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                    float value = normed[d];
                    if (d < 32u) {
                        const float angle =
                            (static_cast<float>(start) / 2.0f) *
                            std::pow(10000000.0f, -2.0f * d / 64.0f);
                        value = normed[d] * std::cos(angle) -
                                normed[d + 32u] * std::sin(angle);
                    } else if (d < 64u) {
                        const std::uint32_t i = d - 32u;
                        const float angle =
                            (static_cast<float>(start) / 2.0f) *
                            std::pow(10000000.0f, -2.0f * i / 64.0f);
                        value = normed[d] * std::cos(angle) +
                                normed[i] * std::sin(angle);
                    }
                    want_pooled[(slot * kBlocks + want_pool_count[slot]) * kHeadDim + d] =
                        to_bf16(value);
                }
                ++want_pool_count[slot];
                want_partial_count[slot] = 0;
            }
        }
    }

    auto read_slot = [&](std::uint32_t slot, std::vector<shelf::bf16_t>& pooled,
                         std::vector<shelf::bf16_t>& partial,
                         std::uint32_t& pool_count, std::uint32_t& partial_count) {
        auto state = pool.qsa_state(slot, 0u);
        pooled.resize(kBlocks * kHeadDim);
        partial.resize(kCompress * kHeadDim);
        (void)hipMemcpy(pooled.data(), state.pooled.data<shelf::bf16_t>(),
                        pooled.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(partial.data(), state.partial.data<shelf::bf16_t>(),
                        partial.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(&pool_count, state.pool_count.data<std::uint32_t>(),
                        sizeof(pool_count), hipMemcpyDeviceToHost);
        (void)hipMemcpy(&partial_count, state.partial_count.data<std::uint32_t>(),
                        sizeof(partial_count), hipMemcpyDeviceToHost);
    };

    for (std::uint32_t slot = 0; slot < 2u; ++slot) {
        std::vector<shelf::bf16_t> got_pooled;
        std::vector<shelf::bf16_t> got_partial;
        std::uint32_t got_pool_count = 0;
        std::uint32_t got_partial_count = 0;
        read_slot(slot, got_pooled, got_partial, got_pool_count, got_partial_count);
        check(got_pool_count == want_pool_count[slot], "pooled block count");
        check(got_partial_count == want_partial_count[slot], "partial key count");
        double max_pooled = 0.0;
        for (std::uint32_t b = 0; b < got_pool_count; ++b) {
            for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                const std::size_t i = (slot * kBlocks + b) * kHeadDim + d;
                max_pooled = std::max<double>(
                    max_pooled,
                    std::fabs(static_cast<double>(bf16_to_float(got_pooled[b * kHeadDim + d].data)) -
                              bf16_to_float(want_pooled[i].data)));
            }
        }
        double max_partial = 0.0;
        for (std::uint32_t t = 0; t < got_partial_count; ++t) {
            for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                const std::size_t i = (slot * kCompress + t) * kHeadDim + d;
                max_partial = std::max<double>(
                    max_partial,
                    std::fabs(static_cast<double>(bf16_to_float(got_partial[t * kHeadDim + d].data)) -
                              bf16_to_float(want_partial[i].data)));
            }
        }
        std::fprintf(stderr, "slot %u pooled max_abs=%g partial max_abs=%g\n", slot,
                     max_pooled, max_partial);
        check(max_pooled <= 3.0e-2, "pooled key matches CPU reference");
        check(max_partial == 0.0, "partial key matches CPU reference");
    }

    check(pool.copy_slot_from(2u, pool, 0u, nullptr).ok(), "copy slot 0 to slot 2");
    check(hipDeviceSynchronize() == hipSuccess, "copy sync");
    {
        std::vector<shelf::bf16_t> a_pooled;
        std::vector<shelf::bf16_t> a_partial;
        std::vector<shelf::bf16_t> b_pooled;
        std::vector<shelf::bf16_t> b_partial;
        std::uint32_t a_pc = 0, a_qc = 0, b_pc = 0, b_qc = 0;
        read_slot(0u, a_pooled, a_partial, a_pc, a_qc);
        read_slot(2u, b_pooled, b_partial, b_pc, b_qc);
        check(a_pc == b_pc && a_qc == b_qc &&
                  std::memcmp(a_pooled.data(), b_pooled.data(),
                              a_pooled.size() * sizeof(shelf::bf16_t)) == 0 &&
                  std::memcmp(a_partial.data(), b_partial.data(),
                              a_partial.size() * sizeof(shelf::bf16_t)) == 0,
              "slot copy reproduces pooled, partial and counts");
    }

    const auto q = random_bf16(kRows * kIndexHeads * kHeadDim, rng);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const std::uint32_t mask_row_bytes = ((kBlocks + 31u) / 32u) * 4u;

    void* d_q = nullptr;
    void* d_selected = nullptr;
    void* d_mask = nullptr;
    check(hipMalloc(&d_q, q.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc q");
    check(hipMalloc(&d_selected, kRows * kSelected * sizeof(std::int32_t)) == hipSuccess,
          "malloc selected");
    check(hipMalloc(&d_mask, kRows * mask_row_bytes) == hipSuccess, "malloc block mask");
    check(hipMemcpy(d_q, q.data(), q.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy q");

    std::vector<std::uint32_t> row_slots(kRows);
    for (std::uint32_t i = 0; i < 10u; ++i) row_slots[i] = 0u;
    for (std::uint32_t i = 10u; i < kRows; ++i) row_slots[i] = 1u;
    void* d_slots = nullptr;
    check(hipMalloc(&d_slots, row_slots.size() * sizeof(std::uint32_t)) == hipSuccess,
          "malloc row slots");
    check(hipMemcpy(d_slots, row_slots.data(), row_slots.size() * sizeof(std::uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy row slots");

    shelf::kernel::QsaSelectBatchArgs select_args;
    select_args.q = static_cast<const shelf::bf16_t*>(d_q);
    select_args.pooled_base = view.pooled_base;
    select_args.selected = static_cast<std::int32_t*>(d_selected);
    select_args.block_mask = static_cast<std::uint8_t*>(d_mask);
    select_args.row_sequence_slots = static_cast<const std::uint32_t*>(d_slots);
    select_args.positions = static_cast<const std::uint32_t*>(d_positions);
    select_args.rows = kRows;
    select_args.blocks = kBlocks;
    select_args.n_heads = kIndexHeads;
    select_args.head_dim = kHeadDim;
    select_args.compress_ratio = kCompress;
    select_args.state_index = 0u;
    select_args.max_sequences = view.max_sequences;
    select_args.top_k = kSelected;
    select_args.q_row_stride = kIndexHeads * kHeadDim;
    select_args.selected_row_stride = kSelected;
    select_args.mask_row_bytes = mask_row_bytes;
    select_args.pooled_slot_stride = view.pooled_slot_stride;
    select_args.pooled_layer_stride = view.pooled_layer_stride;
    select_args.scale = scale;
    check(shelf::kernel::launch_qsa_select_batch(select_args, nullptr) == hipSuccess,
          "select batch launch");
    check(hipDeviceSynchronize() == hipSuccess, "select sync");

    std::vector<std::int32_t> got_selected(kRows * kSelected, -2);
    (void)hipMemcpy(got_selected.data(), d_selected,
                    got_selected.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost);
    std::vector<std::uint8_t> got_mask(kRows * mask_row_bytes, 0u);
    (void)hipMemcpy(got_mask.data(), d_mask, got_mask.size(), hipMemcpyDeviceToHost);

    bool selected_ok = true;
    bool mask_ok = true;
    for (std::uint32_t row = 0; row < kRows; ++row) {
        const std::uint32_t slot = row_slots[row];
        const std::uint32_t visible = std::min((positions[row] + 1u) / kCompress, kBlocks);
        std::vector<float> scores(visible, 0.0f);
        for (std::uint32_t b = 0; b < visible; ++b) {
            float total = 0.0f;
            for (std::uint32_t h = 0; h < kIndexHeads; ++h) {
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                    dot += bf16_to_float(q[(row * kIndexHeads + h) * kHeadDim + d].data) *
                           bf16_to_float(
                               want_pooled[(slot * kBlocks + b) * kHeadDim + d].data);
                }
                total += std::max(dot, 0.0f);
            }
            scores[b] = total * scale;
        }
        std::vector<std::uint32_t> order(visible);
        for (std::uint32_t b = 0; b < visible; ++b) order[b] = b;
        std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
            if (scores[a] != scores[b]) return scores[a] > scores[b];
            return a < b;
        });
        const std::uint32_t take = std::min(visible, kSelected);
        std::vector<std::int32_t> want;
        for (std::uint32_t j = 0; j < take; ++j) want.push_back(static_cast<std::int32_t>(order[j]));
        std::vector<std::int32_t> got;
        for (std::uint32_t j = 0; j < kSelected; ++j) {
            const std::int32_t value = got_selected[row * kSelected + j];
            if (j >= take) {
                if (value != -1) selected_ok = false;
            } else if (value >= 0) {
                got.push_back(value);
            }
        }
        std::sort(got.begin(), got.end());
        std::sort(want.begin(), want.end());
        if (got != want) selected_ok = false;

        const std::uint32_t tail = (positions[row] + 1u) / kCompress;
        std::vector<std::int32_t> marked = want;
        if (tail < kBlocks) marked.push_back(static_cast<std::int32_t>(tail));
        std::sort(marked.begin(), marked.end());
        for (std::uint32_t b = 0; b < kBlocks; ++b) {
            const bool expected =
                std::binary_search(marked.begin(), marked.end(), static_cast<std::int32_t>(b));
            const std::size_t byte = static_cast<std::size_t>(row) * mask_row_bytes +
                                     (b >> 3u);
            const bool set = ((got_mask[byte] >> (b & 7u)) & 1u) != 0u;
            if (set != expected) mask_ok = false;
        }
    }
    check(selected_ok, "select matches the pooled keys of each sequence slot");
    check(mask_ok, "block mask marks the selection and the partial tail block");

    for (const auto cmp_dt : {shelf::state::QsaIndexDType::INT8_SCALED,
                              shelf::state::QsaIndexDType::BF16}) {
        constexpr std::uint32_t kCmpRows = 40u;
        constexpr std::uint32_t kCmpBlocks = 16u;
        auto serial_pool = shelf::state::QsaKeyStatePool::create(
            arena.value(), 2u,
            shelf::state::QsaKeyStatePoolLayout::make(1u, kHeadDim, kCompress, kCmpBlocks, cmp_dt));
        auto blocks_pool = shelf::state::QsaKeyStatePool::create(
            arena.value(), 2u,
            shelf::state::QsaKeyStatePoolLayout::make(1u, kHeadDim, kCompress, kCmpBlocks, cmp_dt));
        check(serial_pool.ok() && blocks_pool.ok(), "comparison pools create");
        if (serial_pool.ok() && blocks_pool.ok()) {
            check(serial_pool.value().initialize(0u, nullptr).ok(), "serial pool init");
            check(blocks_pool.value().initialize(0u, nullptr).ok(), "blocks pool init");

            const auto cmp_raw = random_bf16(kCmpRows * kHeadDim, rng);
            std::vector<std::uint32_t> cmp_positions(kCmpRows);
            for (std::uint32_t i = 0; i < kCmpRows; ++i) cmp_positions[i] = i;

            void* d_cmp_raw = nullptr;
            void* d_cmp_positions = nullptr;
            void* d_cmp_request = nullptr;
            check(hipMalloc(&d_cmp_raw, cmp_raw.size() * sizeof(shelf::bf16_t)) == hipSuccess,
                  "cmp malloc raw");
            check(hipMalloc(&d_cmp_positions,
                            cmp_positions.size() * sizeof(std::uint32_t)) == hipSuccess,
                  "cmp malloc positions");
            check(hipMalloc(&d_cmp_request,
                            sizeof(shelf::runtime::DeviceRequestDescriptor)) == hipSuccess,
                  "cmp malloc request");
            check(hipMemcpy(d_cmp_raw, cmp_raw.data(),
                            cmp_raw.size() * sizeof(shelf::bf16_t),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "cmp copy raw");
            check(hipMemcpy(d_cmp_positions, cmp_positions.data(),
                            cmp_positions.size() * sizeof(std::uint32_t),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "cmp copy positions");

            const auto serial_view = serial_pool.value().device_view();
            const auto blocks_view = blocks_pool.value().device_view();
            auto make_args = [&](const shelf::state::QsaKeyStatePoolDeviceView& v) {
                shelf::kernel::QsaKeyCacheBatchArgs a;
                a.raw_keys = static_cast<const shelf::bf16_t*>(d_cmp_raw);
                a.norm_weight = static_cast<const shelf::bf16_t*>(d_weight);
                a.positions = static_cast<const std::uint32_t*>(d_cmp_positions);
                a.requests = static_cast<const shelf::runtime::DeviceRequestDescriptor*>(
                    d_cmp_request);
                a.pooled_base = v.pooled_base;
                a.pooled_scales_base = v.pooled_scales_base;
                a.partial_base = v.partial_base;
                a.pool_count_base = v.pool_count_base;
                a.partial_count_base = v.partial_count_base;
                a.num_requests = 1u;
                a.actual_rows = kCmpRows;
                a.max_sequences = v.max_sequences;
                a.state_index = 0u;
                a.max_blocks = v.max_blocks;
                a.head_dim = v.head_dim;
                a.compress_ratio = v.compress_ratio;
                a.rotary_dim = 64u;
                a.raw_row_stride = kHeadDim;
                a.pooled_slot_stride = v.pooled_slot_stride;
                a.pooled_layer_stride = v.pooled_layer_stride;
                a.pooled_scale_slot_stride = v.scale_slot_stride();
                a.pooled_scale_layer_stride = v.scale_layer_stride();
                a.partial_slot_stride = v.partial_slot_stride;
                a.partial_layer_stride = v.partial_layer_stride;
                a.count_slot_stride = v.count_slot_stride;
                a.count_layer_stride = v.count_layer_stride;
                a.index_dtype = static_cast<std::uint32_t>(v.index_dtype);
                a.theta = 10000000.0f;
                a.position_scale = 2.0f;
                return a;
            };
            auto serial_args = make_args(serial_view);
            auto blocks_args = make_args(blocks_view);

            auto read_cmp = [&](shelf::state::QsaKeyStatePool& p,
                                std::vector<std::uint8_t>& pooled,
                                std::vector<std::uint16_t>& scales,
                                std::vector<shelf::bf16_t>& partial, std::uint32_t& pool_count,
                                std::uint32_t& partial_count) {
                auto state = p.qsa_state(0u, 0u);
                const std::size_t elem_bytes = shelf::state::qsa_index_elem_bytes(cmp_dt);
                pooled.resize(static_cast<std::size_t>(kCmpBlocks) * kHeadDim * elem_bytes);
                const void* psrc = cmp_dt == shelf::state::QsaIndexDType::BF16
                    ? static_cast<const void*>(state.pooled.data<shelf::bf16_t>())
                    : static_cast<const void*>(state.pooled.data<std::uint8_t>());
                (void)hipMemcpy(pooled.data(), psrc, pooled.size(), hipMemcpyDeviceToHost);
                if (shelf::state::qsa_index_has_scale(cmp_dt)) {
                    scales.resize(kCmpBlocks);
                    (void)hipMemcpy(scales.data(), state.pooled_scales.data<std::uint16_t>(),
                                    scales.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost);
                } else {
                    scales.clear();
                }
                partial.resize(kCompress * kHeadDim);
                (void)hipMemcpy(partial.data(), state.partial.data<shelf::bf16_t>(),
                                partial.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
                (void)hipMemcpy(&pool_count, state.pool_count.data<std::uint32_t>(),
                                sizeof(pool_count), hipMemcpyDeviceToHost);
                (void)hipMemcpy(&partial_count, state.partial_count.data<std::uint32_t>(),
                                sizeof(partial_count), hipMemcpyDeviceToHost);
            };
            std::vector<std::uint8_t> a_pooled, b_pooled;
            std::vector<std::uint16_t> a_scales, b_scales;
            std::vector<shelf::bf16_t> a_partial, b_partial;
            std::uint32_t a_pool_count = 0, a_partial_count = 0;
            std::uint32_t b_pool_count = 0, b_partial_count = 0;

            const std::uint32_t chunks[][2] = {
                {0u, 2u},  {2u, 1u},  {3u, 4u},  {7u, 4u},
                {11u, 9u}, {20u, 1u}, {21u, 11u}, {32u, 8u}};
            bool launched = true;
            bool chunk_match = true;
            for (const auto& chunk : chunks) {
                shelf::runtime::DeviceRequestDescriptor descriptor{};
                descriptor.request_handle.slot = 0u;
                descriptor.row_begin = chunk[0];
                descriptor.row_count = chunk[1];
                launched = launched &&
                           hipMemcpy(d_cmp_request, &descriptor, sizeof(descriptor),
                                     hipMemcpyHostToDevice) == hipSuccess;
                launched = launched &&
                           shelf::kernel::launch_qsa_key_cache_batch(serial_args, nullptr) ==
                               hipSuccess;
                launched = launched &&
                           shelf::kernel::launch_qsa_key_cache_blocks(blocks_args, nullptr) ==
                               hipSuccess;
                launched = launched && hipDeviceSynchronize() == hipSuccess;
                if (!launched) break;
                read_cmp(serial_pool.value(), a_pooled, a_scales, a_partial, a_pool_count,
                         a_partial_count);
                read_cmp(blocks_pool.value(), b_pooled, b_scales, b_partial, b_pool_count,
                         b_partial_count);
                chunk_match = chunk_match && a_pool_count == b_pool_count &&
                              a_partial_count == b_partial_count &&
                              a_pooled == b_pooled && a_scales == b_scales &&
                              std::memcmp(a_partial.data(), b_partial.data(),
                                          a_partial.size() * sizeof(shelf::bf16_t)) == 0;
            }
            check(launched, "serial and block key cache launches");
            check(chunk_match, "block cache matches the serial path after every chunk");

            read_cmp(serial_pool.value(), a_pooled, a_scales, a_partial, a_pool_count, a_partial_count);
            read_cmp(blocks_pool.value(), b_pooled, b_scales, b_partial, b_pool_count, b_partial_count);
            check(a_pool_count == b_pool_count, "block cache produces the same block count");
            check(a_partial_count == b_partial_count, "block cache produces the same partial count");
            check(a_pooled == b_pooled && a_scales == b_scales,
                  "block cache reproduces pooled keys and scales");
            check(std::memcmp(a_partial.data(), b_partial.data(),
                              a_partial.size() * sizeof(shelf::bf16_t)) == 0,
                  "block cache reproduces partial keys");

            (void)hipFree(d_cmp_raw);
            (void)hipFree(d_cmp_positions);
            (void)hipFree(d_cmp_request);
        }
    }

    {
        constexpr std::uint32_t kQSeqs = 2u;
        constexpr std::uint32_t kQStates = 2u;
        constexpr std::uint32_t kQBlocks = 64u;
        constexpr std::uint32_t kQRows = kQBlocks * kCompress;
        constexpr std::uint32_t kQQueryRows = 16u;

        const auto invalid_layout = shelf::state::QsaKeyStatePoolLayout::make(
            kQStates, kHeadDim, kCompress, kQBlocks,
            static_cast<shelf::state::QsaIndexDType>(2u));
        check(!shelf::state::QsaKeyStatePool::create(arena.value(), kQSeqs, invalid_layout).ok(),
              "invalid QsaIndexDType enum rejected");

        const auto bf16_layout = shelf::state::QsaKeyStatePoolLayout::make(
            kQStates, kHeadDim, kCompress, kQBlocks, shelf::state::QsaIndexDType::BF16);
        const auto int8_layout = shelf::state::QsaKeyStatePoolLayout::make(
            kQStates, kHeadDim, kCompress, kQBlocks, shelf::state::QsaIndexDType::INT8_SCALED);
        const auto bf16_bytes = shelf::state::qsa_key_state_pool_bytes(kQSeqs, bf16_layout);
        const auto int8_bytes = shelf::state::qsa_key_state_pool_bytes(kQSeqs, int8_layout);
        check(int8_bytes.pooled == bf16_bytes.pooled / 2u && int8_bytes.pooled_scales > 0u &&
                  bf16_bytes.pooled_scales == 0u,
              "int8 pooled bytes halved with scales");

        auto p_bf16_chk = shelf::state::QsaKeyStatePool::create(arena.value(), kQSeqs, bf16_layout);
        auto p_int8_chk = shelf::state::QsaKeyStatePool::create(arena.value(), kQSeqs, int8_layout);
        check(p_bf16_chk.ok() && p_int8_chk.ok(), "dtype mismatch pools create");
        if (p_bf16_chk.ok() && p_int8_chk.ok()) {
            check(!p_int8_chk.value().copy_slot_from(0u, p_bf16_chk.value(), 0u, nullptr).ok(),
                  "copy_slot_from rejects dtype mismatch");
        }

        auto q_raw = random_bf16(kQRows * kHeadDim, rng);
        std::fill_n(q_raw.begin(), kCompress * kHeadDim, shelf::bf16_t{});
        q_raw[kCompress * kHeadDim].data = 0x7fc0u;
        q_raw[(kQRows - kCompress) * kHeadDim].data = 0x7f80u;
        const auto q_queries = random_bf16(kQQueryRows * kIndexHeads * kHeadDim, rng);
        std::vector<std::uint32_t> q_pos(kQRows);
        for (std::uint32_t i = 0u; i < kQRows; ++i) q_pos[i] = i;
        std::vector<std::uint32_t> q_query_slots(kQQueryRows, 0u);
        shelf::runtime::DeviceRequestDescriptor q_req{};
        q_req.request_handle.slot = 0u;
        q_req.row_begin = 0u;
        q_req.row_count = kQRows;
        q_req.sequence_length = kQRows;

        void* d_qraw = nullptr;
        void* d_qq = nullptr;
        void* d_qpos = nullptr;
        void* d_qslots = nullptr;
        void* d_qreq = nullptr;
        void* d_scores_cmp = nullptr;
        check(hipMalloc(&d_qraw, q_raw.size() * sizeof(shelf::bf16_t)) == hipSuccess, "qtest malloc raw");
        check(hipMalloc(&d_qq, q_queries.size() * sizeof(shelf::bf16_t)) == hipSuccess, "qtest malloc q");
        check(hipMalloc(&d_qpos, q_pos.size() * sizeof(std::uint32_t)) == hipSuccess, "qtest malloc pos");
        check(hipMalloc(&d_qslots, q_query_slots.size() * sizeof(std::uint32_t)) == hipSuccess, "qtest malloc slots");
        check(hipMalloc(&d_qreq, sizeof(q_req)) == hipSuccess, "qtest malloc req");
        check(hipMalloc(&d_scores_cmp, kQQueryRows * kQBlocks * sizeof(float)) == hipSuccess, "qtest malloc scores");
        (void)hipMemcpy(d_qraw, q_raw.data(), q_raw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_qq, q_queries.data(), q_queries.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_qpos, q_pos.data(), q_pos.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_qslots, q_query_slots.data(), q_query_slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_qreq, &q_req, sizeof(q_req), hipMemcpyHostToDevice);

        auto run_score_for_dtype = [&](shelf::state::QsaIndexDType dt,
                                       std::vector<float>& out_scores) -> bool {
            const auto layout = shelf::state::QsaKeyStatePoolLayout::make(
                kQStates, kHeadDim, kCompress, kQBlocks, dt);
            auto pr = shelf::state::QsaKeyStatePool::create(arena.value(), kQSeqs, layout);
            if (!pr.ok()) return false;
            auto p = pr.release();
            if (!p.initialize(0u, nullptr).ok() || !p.initialize(1u, nullptr).ok()) return false;
            const auto bv = p.device_view();
            shelf::kernel::QsaKeyCacheBatchArgs ka{};
            ka.raw_keys = static_cast<const shelf::bf16_t*>(d_qraw);
            ka.norm_weight = static_cast<const shelf::bf16_t*>(d_weight);
            ka.positions = static_cast<const std::uint32_t*>(d_qpos);
            ka.requests = static_cast<const shelf::runtime::DeviceRequestDescriptor*>(d_qreq);
            ka.pooled_base = bv.pooled_base;
            ka.pooled_scales_base = bv.pooled_scales_base;
            ka.partial_base = bv.partial_base;
            ka.pool_count_base = bv.pool_count_base;
            ka.partial_count_base = bv.partial_count_base;
            ka.num_requests = 1u;
            ka.actual_rows = kQRows;
            ka.max_sequences = bv.max_sequences;
            ka.state_index = 1u;
            ka.max_blocks = bv.max_blocks;
            ka.head_dim = bv.head_dim;
            ka.compress_ratio = bv.compress_ratio;
            ka.rotary_dim = 64u;
            ka.raw_row_stride = kHeadDim;
            ka.pooled_slot_stride = bv.pooled_slot_stride;
            ka.pooled_layer_stride = bv.pooled_layer_stride;
            ka.pooled_scale_slot_stride = bv.scale_slot_stride();
            ka.pooled_scale_layer_stride = bv.scale_layer_stride();
            ka.partial_slot_stride = bv.partial_slot_stride;
            ka.partial_layer_stride = bv.partial_layer_stride;
            ka.count_slot_stride = bv.count_slot_stride;
            ka.count_layer_stride = bv.count_layer_stride;
            ka.index_dtype = static_cast<std::uint32_t>(bv.index_dtype);
            ka.theta = 10000000.0f;
            ka.position_scale = 1.0f;
            if (shelf::kernel::launch_qsa_key_cache_blocks(ka, nullptr) != hipSuccess) return false;
            if (dt == shelf::state::QsaIndexDType::INT8_SCALED) {
                const auto layer = p.qsa_state(0u, ka.state_index);
                for (const auto block : {0u, 1u, kQBlocks - 1u}) {
                    std::vector<std::uint8_t> codes(kHeadDim);
                    std::uint16_t scale = 0u;
                    if (hipMemcpy(codes.data(), layer.pooled.data<std::uint8_t>() + block * kHeadDim,
                                  codes.size(), hipMemcpyDeviceToHost) != hipSuccess ||
                        hipMemcpy(&scale, layer.pooled_scales.data<std::uint16_t>() + block,
                                  sizeof(scale), hipMemcpyDeviceToHost) != hipSuccess) return false;
                    check(scale == 0x3c00u && std::all_of(codes.begin(), codes.end(),
                          [](auto code) { return code == 0u; }), "zero and nonfinite pooled blocks");
                }
            }

            auto adapter = shelf::state::wrap_qsa_state_pool(p);
            std::vector<std::byte> ckpt(adapter->spec().bytes_per_sequence_slot);
            if (!adapter->capture_checkpoint(0u, ckpt.data(), nullptr).ok()) return false;
            if (!adapter->restore_checkpoint(1u, ckpt.data(), nullptr).ok()) return false;

            shelf::kernel::QsaScoreArgs sa{};
            sa.q = static_cast<const shelf::bf16_t*>(d_qq);
            sa.pooled_base = bv.pooled_base;
            sa.pooled_scales_base = bv.pooled_scales_base;
            sa.scores = static_cast<float*>(d_scores_cmp);
            sa.row_sequence_slots = static_cast<const std::uint32_t*>(d_qslots);
            sa.rows = kQQueryRows;
            sa.row_begin = 0u;
            sa.block_begin = 0u;
            sa.blocks = kQBlocks;
            sa.block_tile = 64u;
            sa.score_row_stride = kQBlocks;
            sa.n_heads = kIndexHeads;
            sa.head_dim = kHeadDim;
            sa.compress_ratio = kCompress;
            sa.state_index = 1u;
            sa.max_sequences = bv.max_sequences;
            sa.q_row_stride = kIndexHeads * kHeadDim;
            sa.pooled_slot_stride = bv.pooled_slot_stride;
            sa.pooled_layer_stride = bv.pooled_layer_stride;
            sa.pooled_scale_slot_stride = bv.scale_slot_stride();
            sa.pooled_scale_layer_stride = bv.scale_layer_stride();
            sa.index_dtype = static_cast<std::uint32_t>(bv.index_dtype);
            sa.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
            if (shelf::kernel::launch_qsa_score_wmma(sa, nullptr) != hipSuccess) return false;
            if (hipDeviceSynchronize() != hipSuccess) return false;

            out_scores.resize(kQQueryRows * kQBlocks);
            (void)hipMemcpy(out_scores.data(), d_scores_cmp, out_scores.size() * sizeof(float), hipMemcpyDeviceToHost);

            std::vector<std::uint32_t> slot1(kQQueryRows, 1u);
            (void)hipMemcpy(d_qslots, slot1.data(), slot1.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice);
            if (shelf::kernel::launch_qsa_score_wmma(sa, nullptr) != hipSuccess) return false;
            if (hipDeviceSynchronize() != hipSuccess) return false;
            std::vector<float> restored_scores(kQQueryRows * kQBlocks);
            (void)hipMemcpy(restored_scores.data(), d_scores_cmp, restored_scores.size() * sizeof(float), hipMemcpyDeviceToHost);
            (void)hipMemcpy(d_qslots, q_query_slots.data(), q_query_slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice);
            return restored_scores == out_scores;
        };

        std::vector<float> ref_scores, int8_scores;
        check(run_score_for_dtype(shelf::state::QsaIndexDType::BF16, ref_scores),
              "qtest bf16 reference score & checkpoint");
        check(run_score_for_dtype(shelf::state::QsaIndexDType::INT8_SCALED, int8_scores),
              "qtest int8 score & checkpoint");
        double sum_ref = 0.0, sum_q = 0.0;
        for (std::size_t i = 0u; i < ref_scores.size(); ++i) {
            sum_ref += ref_scores[i];
            sum_q += int8_scores[i];
        }
        const double mean_ref = sum_ref / static_cast<double>(ref_scores.size());
        const double mean_q = sum_q / static_cast<double>(int8_scores.size());
        double cov = 0.0, vref = 0.0, vq = 0.0;
        for (std::size_t i = 0u; i < ref_scores.size(); ++i) {
            const double a = ref_scores[i] - mean_ref;
            const double b = int8_scores[i] - mean_q;
            cov += a * b;
            vref += a * a;
            vq += b * b;
        }
        const double corr = cov / std::sqrt(vref * vq);
        std::fprintf(stderr, "qtest int8 pearson=%.6f\n", corr);
        check(corr >= 0.999, "qtest int8 score correlation >= 0.999");

        (void)hipFree(d_qraw);
        (void)hipFree(d_qq);
        (void)hipFree(d_qpos);
        (void)hipFree(d_qslots);
        (void)hipFree(d_qreq);
        (void)hipFree(d_scores_cmp);
    }


    check(pool.release(0u).ok(), "release slot 0");
    check(pool.release(1u).ok(), "release slot 1");
    check(pool.release(2u).ok(), "release slot 2");

    (void)hipFree(d_raw);
    (void)hipFree(d_weight);
    (void)hipFree(d_positions);
    (void)hipFree(d_requests);
    (void)hipFree(d_q);
    (void)hipFree(d_slots);
    (void)hipFree(d_selected);
    (void)hipFree(d_mask);

    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAILURES=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
