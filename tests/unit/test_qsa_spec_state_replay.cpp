#include <shelf/core/memory/arena.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/spec_state_history.h>
#include <shelf/kernels/arch/qsa/qsa_key_cache.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/runtime/batch/device_batch_context.h>

#include <hip/hip_runtime.h>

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

std::vector<shelf::bf16_t> random_bf16(std::size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<shelf::bf16_t> out(count);
    for (auto& value : out) value.data = shelf::f32_to_bf16_rne(dist(rng));
    return out;
}

}  // namespace

int main() {
    constexpr std::uint32_t kSequences = 2;
    constexpr std::uint32_t kStates = 1;
    constexpr std::uint32_t kHeadDim = 128;
    constexpr std::uint32_t kCompress = 4;
    constexpr std::uint32_t kBlocks = 8;
    constexpr std::uint32_t kRows = 8;

    auto arena = shelf::gpu::GpuArena::create(0, 32ull * 1024ull * 1024ull);
    check(arena.ok(), "arena create");
    if (!arena.ok()) return 1;

    auto pool_result = shelf::state::QsaKeyStatePool::create(
        arena.value(), kSequences,
        shelf::state::QsaKeyStatePoolLayout::make(kStates, kHeadDim, kCompress, kBlocks));
    check(pool_result.ok(), "pool create");
    if (!pool_result.ok()) return 1;
    auto pool = std::move(pool_result.value());
    check(pool.initialize(0u, nullptr).ok(), "init slot 0");
    check(pool.initialize(1u, nullptr).ok(), "init slot 1");

    std::mt19937 rng(20261116u);
    const auto raw = random_bf16(kRows * kHeadDim, rng);
    const auto weight = random_bf16(kHeadDim, rng);
    std::vector<std::uint32_t> positions(kRows);
    for (std::uint32_t i = 0; i < kRows; ++i) positions[i] = i;

    shelf::bf16_t* d_raw = nullptr;
    shelf::bf16_t* d_weight = nullptr;
    std::uint32_t* d_positions = nullptr;
    shelf::runtime::DeviceRequestDescriptor* d_request = nullptr;
    shelf::bf16_t* d_journal = nullptr;
    std::int32_t* d_row_map = nullptr;
    std::uint32_t* d_selected_positions = nullptr;
    std::vector<shelf::bf16_t> selected_raw;
    std::vector<std::uint32_t> selected_positions;
    const std::uint32_t selected_rows[] = {0u, 2u, 5u};
    for (std::uint32_t row : selected_rows) {
        for (std::uint32_t d = 0; d < kHeadDim; ++d)
            selected_raw.push_back(raw[static_cast<std::size_t>(row) * kHeadDim + d]);
        selected_positions.push_back(positions[row]);
    }

    check(hipMalloc(&d_raw, raw.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc raw");
    check(hipMalloc(&d_weight, weight.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "malloc weight");
    check(hipMalloc(&d_positions, positions.size() * sizeof(std::uint32_t)) == hipSuccess,
          "malloc positions");
    check(hipMalloc(&d_request, sizeof(*d_request)) == hipSuccess, "malloc request");
    check(hipMalloc(&d_journal, raw.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "malloc journal");
    check(hipMalloc(&d_row_map, 3u * sizeof(std::int32_t)) == hipSuccess, "malloc row map");
    check(hipMalloc(&d_selected_positions, 3u * sizeof(std::uint32_t)) == hipSuccess,
          "malloc selected positions");
    check(hipMemcpy(d_raw, raw.data(), raw.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "copy raw");
    check(hipMemcpy(d_weight, weight.data(), weight.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "copy weight");
    check(hipMemcpy(d_positions, positions.data(), positions.size() * sizeof(std::uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess, "copy positions");
    check(hipMemcpy(d_row_map, selected_rows, sizeof(selected_rows),
                    hipMemcpyHostToDevice) == hipSuccess, "copy row map");
    check(hipMemcpy(d_selected_positions, selected_positions.data(),
                    selected_positions.size() * sizeof(std::uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess, "copy selected positions");
    const auto view = pool.device_view();

    auto base_args = [&]() {
        shelf::kernel::QsaKeyCacheBatchArgs args;
        args.norm_weight = static_cast<const shelf::bf16_t*>(d_weight);
        args.pooled_base = view.pooled_base;
        args.pooled_scales_base = view.pooled_scales_base;
        args.partial_base = view.partial_base;
        args.pool_count_base = view.pool_count_base;
        args.partial_count_base = view.partial_count_base;
        args.max_sequences = view.max_sequences;
        args.state_index = 0u;
        args.max_blocks = view.max_blocks;
        args.head_dim = view.head_dim;
        args.compress_ratio = view.compress_ratio;
        args.rotary_dim = 64u;
        args.raw_row_stride = kHeadDim;
        args.pooled_slot_stride = view.pooled_slot_stride;
        args.pooled_layer_stride = view.pooled_layer_stride;
        args.pooled_scale_slot_stride = view.scale_slot_stride();
        args.pooled_scale_layer_stride = view.scale_layer_stride();
        args.partial_slot_stride = view.partial_slot_stride;
        args.partial_layer_stride = view.partial_layer_stride;
        args.count_slot_stride = view.count_slot_stride;
        args.count_layer_stride = view.count_layer_stride;
        args.index_dtype = static_cast<std::uint32_t>(view.index_dtype);
        args.theta = 10000000.0f;
        args.position_scale = 2.0f;
        return args;
    };

    {
        shelf::runtime::DeviceRequestDescriptor descriptor{};
        descriptor.request_handle.slot = 0u;
        descriptor.row_begin = 0u;
        descriptor.row_count = kRows;
        check(hipMemcpy(d_request, &descriptor, sizeof(descriptor),
                        hipMemcpyHostToDevice) == hipSuccess, "copy request");
        auto args = base_args();
        args.raw_keys = static_cast<const shelf::bf16_t*>(d_raw);
        args.positions = static_cast<const std::uint32_t*>(d_positions);
        args.requests = d_request;
        args.key_journal = d_journal;
        args.journal_rows = kRows;
        args.num_requests = 1u;
        args.actual_rows = kRows;
        check(shelf::kernel::launch_qsa_key_cache_batch(args, nullptr) == hipSuccess,
              "journal run launch");
        check(hipDeviceSynchronize() == hipSuccess, "journal run sync");
        std::vector<shelf::bf16_t> journal(raw.size());
        check(hipMemcpy(journal.data(), d_journal, journal.size() * sizeof(shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy journal");
        check(std::memcmp(journal.data(), raw.data(), raw.size() * sizeof(shelf::bf16_t)) == 0,
              "journal records the normed key of every row");
    }

    auto read_state = [&](shelf::state::QsaKeyStatePool& p, std::uint32_t slot,
                          std::vector<std::uint8_t>& pooled,
                          std::vector<std::uint16_t>& scales,
                          std::vector<shelf::bf16_t>& partial, std::uint32_t& pool_count,
                          std::uint32_t& partial_count) {
        auto state = p.qsa_state(slot, 0u);
        const auto dtype = p.layout().index_dtype;
        const std::size_t elem_bytes = shelf::state::qsa_index_elem_bytes(dtype);
        pooled.resize(static_cast<std::size_t>(kBlocks) * kHeadDim * elem_bytes);
        const void* pooled_src = dtype == shelf::state::QsaIndexDType::BF16
                                     ? static_cast<const void*>(state.pooled.data<shelf::bf16_t>())
                                     : static_cast<const void*>(state.pooled.data<std::uint8_t>());
        (void)hipMemcpy(pooled.data(), pooled_src, pooled.size(), hipMemcpyDeviceToHost);
        if (shelf::state::qsa_index_has_scale(dtype)) {
            scales.resize(kBlocks);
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

    check(pool.reset(0u, nullptr).ok() && pool.reset(1u, nullptr).ok(), "reset slots");
    {
        auto args = base_args();
        args.raw_keys = d_journal;
        args.positions = d_selected_positions;
        args.raw_row_map = d_row_map;
        args.requests = nullptr;
        args.num_requests = 1u;
        args.replay_slot = 0u;
        args.replay_rows = 3u;
        args.actual_rows = 3u;
        check(shelf::kernel::launch_qsa_key_cache_batch(args, nullptr) == hipSuccess,
              "replay launch");
    }
    {
        auto args = base_args();
        args.raw_keys = static_cast<const shelf::bf16_t*>(d_raw) + 0u;
        std::vector<shelf::bf16_t> compact(selected_raw);
        shelf::bf16_t* d_compact = nullptr;
        std::uint32_t* d_compact_positions = nullptr;
        check(hipMalloc(&d_compact, compact.size() * sizeof(shelf::bf16_t)) == hipSuccess,
              "malloc compact raw");
        check(hipMalloc(&d_compact_positions, selected_positions.size() * sizeof(std::uint32_t)) ==
                  hipSuccess, "malloc compact positions");
        check(hipMemcpy(d_compact, compact.data(), compact.size() * sizeof(shelf::bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess, "copy compact raw");
        check(hipMemcpy(d_compact_positions, selected_positions.data(),
                        selected_positions.size() * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice) == hipSuccess, "copy compact positions");
        shelf::runtime::DeviceRequestDescriptor descriptor{};
        descriptor.request_handle.slot = 1u;
        descriptor.row_begin = 0u;
        descriptor.row_count = 3u;
        check(hipMemcpy(d_request, &descriptor, sizeof(descriptor),
                        hipMemcpyHostToDevice) == hipSuccess, "copy direct request");
        args.raw_keys = d_compact;
        args.positions = d_compact_positions;
        args.requests = d_request;
        args.num_requests = 1u;
        args.actual_rows = 3u;
        check(shelf::kernel::launch_qsa_key_cache_batch(args, nullptr) == hipSuccess,
              "direct launch");
        check(hipDeviceSynchronize() == hipSuccess, "direct sync");
        (void)hipFree(d_compact);
        (void)hipFree(d_compact_positions);
    }

    std::vector<std::uint8_t> replay_pooled, direct_pooled;
    std::vector<std::uint16_t> replay_scales, direct_scales;
    std::vector<shelf::bf16_t> replay_partial, direct_partial;
    std::uint32_t replay_pool = 0u, replay_partial_count = 0u;
    std::uint32_t direct_pool = 0u, direct_partial_count = 0u;
    read_state(pool, 0u, replay_pooled, replay_scales, replay_partial, replay_pool, replay_partial_count);
    read_state(pool, 1u, direct_pooled, direct_scales, direct_partial, direct_pool, direct_partial_count);
    check(replay_pool == direct_pool, "replay block count matches the direct run");
    check(replay_partial_count == direct_partial_count,
          "replay partial count matches the direct run");
    check(replay_pooled == direct_pooled && replay_scales == direct_scales,
          "replay pooled keys match the direct run");
    check(std::memcmp(replay_partial.data(), direct_partial.data(),
                      replay_partial.size() * sizeof(shelf::bf16_t)) == 0,
          "replay partial keys match the direct run");

    {
        using namespace shelf::kernel;
        constexpr uint32_t heads = 4u;
        constexpr uint32_t width = heads * kHeadDim;
        constexpr uint32_t qk_stride = width + kHeadDim;
        shelf::bf16_t* d_qk = nullptr;
        shelf::bf16_t* d_q_ref = nullptr;
        shelf::bf16_t* d_q_fused = nullptr;
        check(hipMalloc(&d_qk, 2u * qk_stride * sizeof(shelf::bf16_t)) == hipSuccess, "malloc qk");
        check(hipMalloc(&d_q_ref, 2u * width * sizeof(shelf::bf16_t)) == hipSuccess, "malloc q_ref");
        check(hipMalloc(&d_q_fused, 2u * width * sizeof(shelf::bf16_t)) == hipSuccess, "malloc q_fused");

        auto qk_host = random_bf16(2u * qk_stride, rng);
        qk_host[0].data = shelf::f32_to_bf16_rne(1.0e25f);
        qk_host[1].data = shelf::f32_to_bf16_rne(-2.5e24f);
        qk_host[qk_stride + 5].data = shelf::f32_to_bf16_rne(3.0e30f);
        check(hipMemcpy(d_qk, qk_host.data(), qk_host.size() * sizeof(shelf::bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess, "copy qk");

        for (uint32_t cr : {4u, 2u, 1u}) {
            auto cr_pool_res = shelf::state::QsaKeyStatePool::create(
                arena.value(), kSequences,
                shelf::state::QsaKeyStatePoolLayout::make(kStates, kHeadDim, cr, kBlocks));
            check(cr_pool_res.ok(), "cr pool create");
            auto cr_pool = std::move(cr_pool_res.value());
            check(cr_pool.initialize(0u, nullptr).ok() && cr_pool.initialize(1u, nullptr).ok(),
                  "cr pool init");
            const auto cr_view = cr_pool.device_view();

            const uint32_t prefill_rows = cr > 1u ? cr - 1u : 0u;
            if (prefill_rows > 0u) {
                for (uint32_t slot : {0u, 1u}) {
                    shelf::runtime::DeviceRequestDescriptor desc{};
                    desc.request_handle.slot = slot;
                    desc.row_count = prefill_rows;
                    check(hipMemcpy(d_request, &desc, sizeof(desc), hipMemcpyHostToDevice) == hipSuccess,
                          "copy prefill desc");
                    QsaKeyCacheBatchArgs pargs;
                    pargs.raw_keys = d_raw;
                    pargs.norm_weight = d_weight;
                    pargs.positions = d_positions;
                    pargs.requests = d_request;
                    pargs.pooled_base = cr_view.pooled_base;
                    pargs.pooled_scales_base = cr_view.pooled_scales_base;
                    pargs.partial_base = cr_view.partial_base;
                    pargs.pool_count_base = cr_view.pool_count_base;
                    pargs.partial_count_base = cr_view.partial_count_base;
                    pargs.num_requests = 1u;
                    pargs.actual_rows = prefill_rows;
                    pargs.max_sequences = cr_view.max_sequences;
                    pargs.state_index = 0u;
                    pargs.max_blocks = cr_view.max_blocks;
                    pargs.head_dim = cr_view.head_dim;
                    pargs.compress_ratio = cr_view.compress_ratio;
                    pargs.rotary_dim = 64u;
                    pargs.raw_row_stride = kHeadDim;
                    pargs.pooled_slot_stride = cr_view.pooled_slot_stride;
                    pargs.pooled_layer_stride = cr_view.pooled_layer_stride;
                    pargs.pooled_scale_slot_stride = cr_view.scale_slot_stride();
                    pargs.pooled_scale_layer_stride = cr_view.scale_layer_stride();
                    pargs.partial_slot_stride = cr_view.partial_slot_stride;
                    pargs.partial_layer_stride = cr_view.partial_layer_stride;
                    pargs.count_slot_stride = cr_view.count_slot_stride;
                    pargs.count_layer_stride = cr_view.count_layer_stride;
                    pargs.index_dtype = static_cast<std::uint32_t>(cr_view.index_dtype);
                    pargs.theta = 10000000.0f;
                    pargs.position_scale = 2.0f;
                    check(launch_qsa_key_cache_batch(pargs, nullptr) == hipSuccess, "cr prefill");
                }
            }

            check(launch_rmsnorm(d_qk, RmsNormDataType::BF16, d_weight, RmsNormDataType::BF16,
                                 RmsNormWeightLayout::PER_GROUP, RmsNormWeightMode::ONE_PLUS,
                                 d_q_ref, RmsNormDataType::BF16, 1u, width, kHeadDim,
                                 qk_stride, width, 1e-6f, nullptr) == hipSuccess,
                  "ref Q rmsnorm");
            QsaRopeArgs rope{};
            rope.x = d_q_ref;
            rope.positions = d_positions + prefill_rows;
            rope.rows = 1u;
            rope.heads = heads;
            rope.head_dim = kHeadDim;
            rope.rotary_dim = 64u;
            rope.position_scale = 2.0f;
            check(launch_qsa_rope(rope, nullptr) == hipSuccess, "ref Q rope");

            const shelf::bf16_t* k_view = d_qk + width;
            shelf::runtime::DeviceRequestDescriptor desc{};
            desc.request_handle.slot = 1u;
            desc.row_count = 1u;
            check(hipMemcpy(d_request, &desc, sizeof(desc), hipMemcpyHostToDevice) == hipSuccess,
                  "ref slot desc");
            QsaKeyCacheBatchArgs kargs;
            kargs.raw_keys = k_view;
            kargs.norm_weight = d_weight;
            kargs.positions = d_positions + prefill_rows;
            kargs.requests = d_request;
            kargs.pooled_base = cr_view.pooled_base;
            kargs.pooled_scales_base = cr_view.pooled_scales_base;
            kargs.partial_base = cr_view.partial_base;
            kargs.pool_count_base = cr_view.pool_count_base;
            kargs.partial_count_base = cr_view.partial_count_base;
            kargs.num_requests = 1u;
            kargs.actual_rows = 1u;
            kargs.max_sequences = cr_view.max_sequences;
            kargs.state_index = 0u;
            kargs.max_blocks = cr_view.max_blocks;
            kargs.head_dim = cr_view.head_dim;
            kargs.compress_ratio = cr_view.compress_ratio;
            kargs.rotary_dim = 64u;
            kargs.raw_row_stride = qk_stride;
            kargs.pooled_slot_stride = cr_view.pooled_slot_stride;
            kargs.pooled_layer_stride = cr_view.pooled_layer_stride;
            kargs.pooled_scale_slot_stride = cr_view.scale_slot_stride();
            kargs.pooled_scale_layer_stride = cr_view.scale_layer_stride();
            kargs.partial_slot_stride = cr_view.partial_slot_stride;
            kargs.partial_layer_stride = cr_view.partial_layer_stride;
            kargs.count_slot_stride = cr_view.count_slot_stride;
            kargs.count_layer_stride = cr_view.count_layer_stride;
            kargs.index_dtype = static_cast<std::uint32_t>(cr_view.index_dtype);
            kargs.theta = 10000000.0f;
            kargs.position_scale = 2.0f;
            check(launch_qsa_key_cache_batch(kargs, nullptr) == hipSuccess, "ref K cache");

            desc.request_handle.slot = 0u;
            check(hipMemcpy(d_request, &desc, sizeof(desc), hipMemcpyHostToDevice) == hipSuccess,
                  "fused slot desc");
            const QsaDecodePrep prep{d_qk, d_weight, d_q_fused, qk_stride, width, 1e-6f};
            check(launch_qsa_decode_prep(kargs, prep, nullptr) == hipSuccess, "fused decode prep");
            check(hipDeviceSynchronize() == hipSuccess, "fused decode prep sync");

            std::vector<shelf::bf16_t> q_ref_h(width), q_fused_h(width);
            check(hipMemcpy(q_ref_h.data(), d_q_ref, width * sizeof(shelf::bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "d2h q_ref");
            check(hipMemcpy(q_fused_h.data(), d_q_fused, width * sizeof(shelf::bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "d2h q_fused");
            check(std::memcmp(q_ref_h.data(), q_fused_h.data(), width * sizeof(shelf::bf16_t)) == 0,
                  "fused decode prep Q matches standalone RMSNorm + RoPE bit-for-bit");

            const std::size_t cr_elem_bytes =
                shelf::state::qsa_index_elem_bytes(cr_view.index_dtype);
            std::vector<std::uint8_t> cr_pooled_0(kBlocks * kHeadDim * cr_elem_bytes);
            std::vector<std::uint8_t> cr_pooled_1(kBlocks * kHeadDim * cr_elem_bytes);
            std::vector<std::uint16_t> cr_scales_0(kBlocks), cr_scales_1(kBlocks);
            std::vector<shelf::bf16_t> cr_partial_0(cr * kHeadDim);
            std::vector<shelf::bf16_t> cr_partial_1(cr * kHeadDim);
            uint32_t pc0 = 0u, qc0 = 0u, pc1 = 0u, qc1 = 0u;
            auto s0 = cr_pool.qsa_state(0u, 0u);
            auto s1 = cr_pool.qsa_state(1u, 0u);
            const void* p0_src = cr_view.index_dtype == shelf::state::QsaIndexDType::BF16
                ? static_cast<const void*>(s0.pooled.data<shelf::bf16_t>())
                : static_cast<const void*>(s0.pooled.data<std::uint8_t>());
            const void* p1_src = cr_view.index_dtype == shelf::state::QsaIndexDType::BF16
                ? static_cast<const void*>(s1.pooled.data<shelf::bf16_t>())
                : static_cast<const void*>(s1.pooled.data<std::uint8_t>());
            (void)hipMemcpy(cr_pooled_0.data(), p0_src, cr_pooled_0.size(), hipMemcpyDeviceToHost);
            (void)hipMemcpy(cr_partial_0.data(), s0.partial.data<shelf::bf16_t>(), cr_partial_0.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&pc0, s0.pool_count.data<uint32_t>(), sizeof(pc0), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&qc0, s0.partial_count.data<uint32_t>(), sizeof(qc0), hipMemcpyDeviceToHost);
            (void)hipMemcpy(cr_pooled_1.data(), p1_src, cr_pooled_1.size(), hipMemcpyDeviceToHost);
            (void)hipMemcpy(cr_partial_1.data(), s1.partial.data<shelf::bf16_t>(), cr_partial_1.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&pc1, s1.pool_count.data<uint32_t>(), sizeof(pc1), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&qc1, s1.partial_count.data<uint32_t>(), sizeof(qc1), hipMemcpyDeviceToHost);
            bool scales_match = true;
            if (shelf::state::qsa_index_has_scale(cr_view.index_dtype)) {
                (void)hipMemcpy(cr_scales_0.data(), s0.pooled_scales.data<std::uint16_t>(),
                                cr_scales_0.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost);
                (void)hipMemcpy(cr_scales_1.data(), s1.pooled_scales.data<std::uint16_t>(),
                                cr_scales_1.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost);
                scales_match = cr_scales_0[0] == cr_scales_1[0];
            }
            check(pc0 == 1u && pc0 == pc1 && qc0 == 0u && qc1 == 0u,
                  "fused decode prep completes compressed block");
            check(scales_match &&
                      std::memcmp(cr_pooled_0.data(), cr_pooled_1.data(), kHeadDim * cr_elem_bytes) == 0 &&
                      std::memcmp(cr_partial_0.data(), cr_partial_1.data(), cr * kHeadDim * sizeof(shelf::bf16_t)) == 0,
                  "fused decode prep K state matches raw K cache bit-for-bit");
        }

        (void)hipFree(d_qk);
        (void)hipFree(d_q_ref);
        (void)hipFree(d_q_fused);
    }

    {
        constexpr std::uint32_t kHistoryRows = 4u;
        auto history_result = shelf::state::create_spec_state_history(
            arena.value(),
            shelf::state::SpecStatePools{&pool, nullptr}, kHistoryRows);
        check(history_result.ok(), "spec history create");
        if (history_result.ok()) {
            auto history = history_result.release();
            check(history.qsa.rows == kHistoryRows, "history rows");
            check(history.qsa.partial_state_stride ==
                      static_cast<std::uint64_t>(kHistoryRows) * kCompress * kHeadDim,
                  "history partial stride");
            check(history.qsa.journal_state_stride ==
                      static_cast<std::uint64_t>(kHistoryRows) * kHeadDim,
                  "history journal stride");
            check(history.ple.store == nullptr, "history has no PLE without a PLE pool");
            std::vector<shelf::bf16_t> pattern(static_cast<std::size_t>(kHistoryRows) *
                                               kCompress * kHeadDim);
            for (std::size_t i = 0; i < pattern.size(); ++i)
                pattern[i].data = static_cast<std::uint16_t>(i & 0x3FFFu);
            check(pool.reset(0u, nullptr).ok(), "reset verify slot");
            shelf::runtime::DeviceRequestDescriptor verify{};
            verify.request_handle.slot = 0u;
            verify.row_count = kRows;
            check(hipMemcpy(d_request, &verify, sizeof(verify), hipMemcpyHostToDevice) == hipSuccess,
                  "set verify descriptor");
            auto args = base_args();
            args.raw_keys = d_raw;
            args.positions = d_positions;
            args.requests = d_request;
            args.num_requests = 1u;
            args.actual_rows = kRows;
            check(shelf::kernel::launch_qsa_key_cache_batch(args, nullptr) == hipSuccess,
                  "complete two blocks during verify");
            read_state(pool, 0u, replay_pooled, replay_scales, replay_partial, replay_pool, replay_partial_count);
            check(replay_pool == 2u && replay_partial_count == 0u, "verify block counts");
            const std::uint32_t counts[2] = {1u, 2u};
            const std::uint32_t row = 2u;
            check(hipMemcpy(history.qsa.partial + static_cast<std::size_t>(row) * kCompress *
                                                     kHeadDim,
                            pattern.data() + static_cast<std::size_t>(row) * kCompress *
                                                 kHeadDim,
                            static_cast<std::size_t>(kCompress) * kHeadDim *
                                sizeof(shelf::bf16_t),
                            hipMemcpyHostToDevice) == hipSuccess, "fill history partial");
            check(hipMemcpy(history.qsa.counts + static_cast<std::size_t>(row) * 2u, counts,
                            sizeof(counts), hipMemcpyHostToDevice) == hipSuccess,
                  "fill history counts");
            check(shelf::state::restore_spec_state(
                      shelf::state::SpecStatePools{&pool, nullptr}, 0u, history, row,
                      nullptr).ok(), "restore row");
            check(hipDeviceSynchronize() == hipSuccess, "restore sync");
            std::vector<std::uint8_t> restored_pooled;
            std::vector<std::uint16_t> restored_scales;
            std::vector<shelf::bf16_t> restored_partial;
            std::uint32_t restored_pool = 0u, restored_partial_count = 0u;
            read_state(pool, 0u, restored_pooled, restored_scales, restored_partial, restored_pool,
                       restored_partial_count);
            check(restored_pool == 1u && restored_partial_count == 2u,
                  "restore reproduces the counts");
            check(std::memcmp(restored_partial.data(),
                              pattern.data() + static_cast<std::size_t>(row) * kCompress *
                                                   kHeadDim,
                              static_cast<std::size_t>(kCompress) * kHeadDim *
                                  sizeof(shelf::bf16_t)) == 0,
                  "restore reproduces the partial block");
            args.raw_keys = d_journal;
            args.positions = d_selected_positions;
            args.raw_row_map = d_row_map;
            args.requests = nullptr;
            args.replay_slot = 0u;
            args.replay_rows = 3u;
            args.actual_rows = 3u;
            check(shelf::kernel::launch_qsa_key_cache_batch(args, nullptr) == hipSuccess,
                  "replay past the committed prefix");
            read_state(pool, 0u, restored_pooled, restored_scales, restored_partial, restored_pool,
                       restored_partial_count);
            const auto block_bytes =
                kHeadDim * shelf::state::qsa_index_elem_bytes(pool.layout().index_dtype);
            check(restored_pool == 2u && restored_partial_count == 1u &&
                  std::memcmp(restored_pooled.data(), replay_pooled.data(), block_bytes) == 0 &&
                  std::memcmp(restored_pooled.data() + block_bytes, replay_pooled.data() + block_bytes,
                              block_bytes) != 0, "replay overwrites only the rejected block");
            check(!shelf::state::restore_spec_state(
                       shelf::state::SpecStatePools{&pool, nullptr}, 0u, history,
                       kHistoryRows, nullptr).ok(),
                  "restore rejects an out-of-range row");
        }
    }

    (void)hipFree(d_raw);
    (void)hipFree(d_weight);
    (void)hipFree(d_positions);
    (void)hipFree(d_request);
    (void)hipFree(d_journal);
    (void)hipFree(d_row_map);
    (void)hipFree(d_selected_positions);

    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAILURES=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
